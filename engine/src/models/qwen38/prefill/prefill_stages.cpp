// Shared per-layer stage runners used by both the chunk-major (prefill_run.cpp) and layer-major
// (prefill_layer_major.cpp) prompt walks.
#include "prefill_parts.hpp"

namespace strata::prefill {

StateCopier::~StateCopier() {
    (void) finish();
    const core::OnDevice on_device(device_);
    for (Slot& slot : slots_) {
        if (slot.memory)
            strata::core::release_host(slot.memory);
        if (slot.filled)
            (void) gpu::destroy_event(slot.filled);
    }
}

void StateCopier::prepare(std::function<bool()> size) {
    failed_ = false;
    sizing_.push_back(std::async(std::launch::async, [size = std::move(size)] {
        try {
            return size();
        } catch (const std::bad_alloc&) {
            return false;
        }
    }));
}

bool StateCopier::copy(std::vector<uint8_t>& to, size_t offset, const void* from, size_t bytes, cudaStream_t stream) {
    failed_ = !queue_copy(to, offset, from, bytes, stream) || failed_;
    return !failed_;
}

bool StateCopier::queue_copy(std::vector<uint8_t>& to, size_t offset, const void* from, size_t bytes,
                             cudaStream_t stream) {
    if (bytes == 0)
        return true;
    Slot& slot = slots_[next_];
    next_ = (next_ + 1) % slots_.size();
    if (slot.emptied.valid() && !slot.emptied.get())
        return false;
    if (slot.bytes < bytes) {
        if (slot.memory)
            strata::core::release_host(slot.memory);
        slot.memory = nullptr;
        slot.bytes = 0;
        if (strata::core::allocate_host(&slot.memory, bytes, cudaHostAllocDefault,
                                        {"other", "Device allocations", "Transfer buffers"}) != cudaSuccess)
            return false;
        slot.bytes = bytes;
    }
    if ((slot.filled == nullptr &&
         gpu::create_event_with_flags(&slot.filled, cudaEventDisableTiming) != cudaSuccess) ||
        gpu::copy_async(slot.memory, from, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        gpu::record_event(slot.filled, stream) != cudaSuccess)
        return false;
    slot.emptied = worker_.submit(std::packaged_task<bool()>([this, &slot, &to, offset, bytes] {
        const core::OnDevice on_device(device_);
        if (gpu::synchronize_event(slot.filled) != cudaSuccess || !take_sizes() || to.size() < offset + bytes)
            return false;
        std::memcpy(to.data() + offset, slot.memory, bytes);
        return true;
    }));
    return true;
}

bool StateCopier::finish() {
    for (Slot& slot : slots_)
        if (slot.emptied.valid())
            failed_ = !slot.emptied.get() || failed_;
    failed_ = !take_sizes() || failed_;
    return !failed_;
}

/// Waits until the vectors have their sizes (on the worker's thread, or while it has no jobs).
bool StateCopier::take_sizes() {
    bool ok = true;
    for (std::future<bool>& done : sizing_)
        ok = done.get() && ok;
    sizing_.clear();
    return ok;
}

bool Prefill::Impl::copy_state_to(const PointCopy& copy, const std::vector<StateRegion>& state) {
    size_t offset = copy.offset;
    for (const auto& [from, bytes] : state) {
        if (!state_copier->copy(*copy.to, offset, from, bytes, cs))
            return false;
        core::count_gpu_traffic(device, 0, bytes);
        offset += bytes;
    }
    return true;
}

bool Prefill::Impl::advance_with_copies(int64_t T, const PointCopies& copies, const std::vector<StateRegion>& state,
                                        const std::function<bool(int64_t first, int64_t count)>& advance,
                                        std::string& err) {
    int64_t at = 0;
    for (const PointCopy& point : copies) {
        if (point.rows > at && !advance(at, point.rows - at))
            return false;
        at = std::max(at, point.rows);
        if (!copy_state_to(point, state)) {
            err = "prefill: a restore point's copy of the running state failed";
            return false;
        }
    }
    return at >= T || advance(at, T - at);
}

bool Prefill::Impl::run_ple_block(const strata::kernels::PleWeights& pw, float* ple_hist, void* ple_scratch,
                                  int64_t T, bool ple_batch, const PointCopies& copies, PfTimer& pt, double& ms_ple,
                                  std::string& err) {
    Prefill::Impl& m = *this;
    const core::ModelGeometry& g = *m.g;
    const ModelSizes& z = m.sizes;
    const int64_t N = z.N;
    const int64_t D = z.D;
    const cudaStream_t cs = m.cs;
    pt.mark(kPfPle, cs);
    const auto tp = Clock::now();
    const size_t hist_bytes = (size_t) strata::kernels::NG_HIST * g.hc_dim() * sizeof(float);
    const bool ok = advance_with_copies(T, copies, {{ple_hist, hist_bytes}}, [&](int64_t first, int64_t count) {
        if (ple_batch) {
            // The whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
            // projections as GEMMs, the rest with the per-token kernels' arithmetic (native_ple_postops_batch).
            const int64_t HD = g.hc_dim();
            const uint64_t per_token =
                (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (bf16x2(m.f16_io) ? 4 : 2) + 4096;
            const int64_t SB = std::min<int64_t>(count, (int64_t) (m.region_bytes / per_token));
            for (int64_t s0 = first; s0 < first + count; s0 += SB) {
                const int64_t nb = std::min(SB, first + count - s0);
                uint8_t* q = m.region;
                auto carve_f = [&](size_t nn) {
                    float* p = (float*) q;
                    q += (nn * 4 + 255) & ~(size_t) 255;
                    return p;
                };
                float* key = carve_f((size_t) nb * HD);
                float* qn = carve_f((size_t) nb * HD);
                float* gated = carve_f((size_t) nb * HD);
                float* val = carve_f((size_t) nb * N);
                float* gate = carve_f((size_t) nb * 4);
                uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
                uint16_t* e16_lo = bf16x2(m.f16_io) ? (uint16_t*) carve_f((size_t) nb * N / 2) : nullptr;
                const float* emb = m.ple_emb + s0 * N;
                if (pw.key_bf16 != nullptr) {
                    to_bf16(emb, e16, nb * N, cs, e16_lo);
                    m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                    if (e16_lo)
                        m.gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, N, 0, 1.0f);
                } else {
                    to_f16(emb, e16, nb * N, cs);
                    m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                    to_bf16(emb, e16, nb * N, cs, e16_lo);
                }
                m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
                if (e16_lo)
                    m.gemm.bf16(e16_lo, pw.value_bf16, val, nb, N, N, 0, 1.0f);
                try {
                    strata::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ple_hist, pw, qn, gated, gate,
                                                              (int) nb, cs);
                } catch (const std::exception& e) {
                    err = std::string("prefill PLE: ") + e.what();
                    return false;
                }
            }
        } else {
            for (int64_t t = first; t < first + count; ++t) {
                strata::kernels::PleOut po;
                po.normalized = m.ple_norm;
                po.result = m.R + t * D;
                try {
                    strata::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ple_hist, pw, po, ple_scratch, cs);
                } catch (const std::exception& e) {
                    err = std::string("prefill PLE: ") + e.what();
                    return false;
                }
                strata::kernels::ple_history_advance(ple_hist, m.ple_norm, cs);
            }
        }
        return true;
    }, err);
    ms_ple += ms_since(tp);
    return ok;
}

/// Writes `bo` (null: nothing) to the narrow residual `rows` and starts the read of `half` of the layer `v`.
bool Prefill::Impl::write_read_narrow(uint16_t* rows, const float* bo, const core::LayerView& v, int half, int64_t T,
                                      std::string& err) {
    const core::WeightRef* norm = need(v, half == 0 ? "hc_attn_norm.weight" : "hc_ffn_norm.weight", err);
    const core::WeightRef* inject = need(v, half == 0 ? "hc_attn_inject.weight" : "hc_ffn_inject.weight", err);
    if (!norm || !inject)
        return false;
    if (inject->kind != core::WeightKind::Bf16InF32 || inject->q8_scale || (uintptr_t) inject->data % 16 != 0 ||
        (uintptr_t) norm->data % 16 != 0) {
        err = "prefill: the inject rows of a layer are not BF16 (STRATA_PF_NARROW_RESIDUAL=0 reads them)";
        return false;
    }
    gr_write_read_narrow(rows, bo, inj, (const float*) norm->data, (const uint16_t*) inject->data, EPS, grs, xn16, T,
                         cs);
    return true;
}

bool Prefill::Impl::run_hc_read(const core::LayerView& v, int64_t layer, int half, int64_t T, bool& normed,
                                const HcReadOpts& opts, PfTimer& pt, std::string& err) {
    Prefill::Impl& m = *this;
    const core::ModelGeometry& g = *m.g;
    const ModelSizes& z = m.sizes;
    const int64_t D = z.D;
    const int64_t LR = z.LR;
    const cudaStream_t cs = m.cs;
    if (!g.has_hyper_connections()) {
        pt.mark(kPfHc, cs);
        return m.read_plain_residual(layer, half, T, cs, err);
    }
    const int64_t ldx = opts.ldx > 0 ? opts.ldx : D;
    const int64_t ldx_arg = ldx != D ? ldx : 0;
    const bool xf16 = opts.xf16;
    const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
    const std::string sn = std::string(pre) + "norm.weight";
    const std::string sd = std::string(pre) + "down.weight";
    const std::string su = std::string(pre) + "up.weight";
    const std::string si = std::string(pre) + "inject.weight";
    const core::WeightRef* wn = need(v, sn.c_str(), err);
    const core::WeightRef* wd = need(v, sd.c_str(), err);
    const core::WeightRef* wu = need(v, su.c_str(), err);
    const core::WeightRef* wi = need(v, si.c_str(), err);
    if (!wn || !wd || !wu || !wi)
        return false;
    // STRATA_HC_Q8 without a bf16 copy: this path's GEMMs read bf16, so the matrices are dequantized per half.
    core::WeightRef wd_q8, wu_q8;
    if (!wd->data && wd->hc_q8 && !wu->data && wu->hc_q8) {
        wd_q8 = *wd;
        wu_q8 = *wu;
        wd_q8.data = core::NativeDense::hc_bf16_view(*wd, cs, 0, 0);
        wu_q8.data = core::NativeDense::hc_bf16_view(*wu, cs, 1, 0);
        if (!wd_q8.data || !wu_q8.data) {
            err = "prefill: the Q8_0 hyper-connection projections could not be dequantized";
            return false;
        }
        wd = &wd_q8;
        wu = &wu_q8;
    }
    pt.mark(kPfHc, cs);
    if (opts.narrow && !normed && !m.write_read_narrow(opts.narrow, nullptr, v, half, T, err))
        return false;
    if (opts.narrow) {
    } else if (gr_unfused())
        gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, cs, m.xn16_lo, xf16);
    else if (!normed)
        gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, cs, m.xn16_lo, ldx, xf16);
    normed = false;
    if (opts.detail_marks)
        pt.mark(kPfHcDown, cs);
    bool hdown = false;
    if (wd->q8_scale == nullptr && ldx != D) {
        // STRATA_HCD_EXACT: the exact-order down kernel when hipBLASLt would take 1176 / 1177.
        hdown = wd->kind == core::WeightKind::Bf16InF32 && wd->data && wd->ne0 == D && wd->ne1 == LR &&
                m.gemm.bf16_hcd_exact(m.xn16, ldx, (const uint16_t*) wd->data, m.lo, T, LR, D);
    }
    if (!hdown && !bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo, ldx_arg, cs, xf16))
        return false;
    gr_silu(m.lo, m.lo16, T, cs, m.lo16_lo);
    if (opts.detail_marks)
        pt.mark(kPfHcUp, cs);
    bool upmixed = false;
    if (opts.allow_upmix && wu->q8_scale == nullptr && wu->kind == core::WeightKind::Bf16InF32 && wu->data &&
        wu->ne0 == LR && wu->ne1 == D) {
        const uint16_t* w_up = (const uint16_t*) wu->data;
        const float* w_norm = (const float*) wn->data;
        // (the attention half reads only the 16-bit rows)
        upmixed = opts.narrow ? gr_upmix(m.lo16, w_up, opts.narrow, m.grs, w_norm, half == 0 ? nullptr : m.mixed,
                                         m.mixed_bf, m.mixed_h, T, cs)
                              : gr_upmix(m.lo16, w_up, m.R, m.grs, w_norm, m.mixed, m.mixed_bf, m.mixed_h, T, cs);
    }
    if (opts.narrow && !upmixed) {
        err = "prefill: " + v.name(su.c_str()) + " has no kernel for BF16 residual rows (STRATA_PF_NARROW_RESIDUAL=0)";
        return false;
    }
    if (!upmixed && (size_t) (T * D) > m.gated_room) {
        err = "prefill: no room for " + v.name(su.c_str()) +
              "'s output, which gr_upmix keeps in registers (STRATA_PF_TILES=0)";
        return false;
    }
    if (!upmixed && !bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo, 0, cs))
        return false;
    if (opts.detail_marks)
        pt.mark(kPfHcInj, cs);
    if (!opts.narrow && !bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err, 0, m.xn16_lo, ldx_arg, cs, xf16))
        return false;
    if (opts.detail_marks)
        pt.mark(kPfHcMix, cs);
    if (upmixed) {
    } else if (gr_unfused()) {
        gr_mix(m.xn, m.gated, m.mixed, m.mixed_bf, T, cs, m.mixed_h, m.mixed_bf_lo);
    } else {
        gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, cs, m.mixed_h, m.mixed_bf_lo);
    }
    if (wd_q8.data) {
        core::NativeDense::hc_bf16_release(cs, 0, 0);
        core::NativeDense::hc_bf16_release(cs, 1, 0);
    }
    return true;
}

bool Prefill::Impl::run_gdn_layer(const core::LayerView& v, float* state, int64_t T, int64_t ld_y,
                                  const PointCopies& copies, PfTimer& pt, std::string& err) {
    Prefill::Impl& m = *this;
    const core::ModelGeometry& g = *m.g;
    const int64_t HV = m.sizes.HV;
    const cudaStream_t cs = m.cs;
    const core::WeightRef* wqkv = need(v, "attn_qkv.weight", err);
    const core::WeightRef* wg = need(v, "attn_gate.weight", err);
    const core::WeightRef* wo = need(v, "ssm_out.weight", err);
    const core::WeightRef* wa = need(v, "ssm_alpha.weight", err);
    const core::WeightRef* wb = need(v, "ssm_beta.weight", err);
    const core::WeightRef* wc = need(v, "ssm_conv1d.weight", err);
    const core::WeightRef* wnm = need(v, "ssm_norm.weight", err);
    const core::WeightRef* wdt = need(v, "ssm_dt.bias", err);
    const core::WeightRef* wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa)
        return false;
    pt.mark(kPfGdn, cs);
    const uint64_t conv_at = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    float* conv = state + conv_at;
    if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err))
        return false;
    if (!native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err))
        return false;
    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV, m.mixed_bf_lo))
        return false;
    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo))
        return false;
    pt.mark(kPfGdnConv, cs);
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, cs);
    const int64_t C = g.ssm_conv_channels, ZV = m.sizes.ZV, ld_out = ld_y > 0 ? ld_y : ZV;
    const size_t state_bytes = (size_t) (conv_at + (uint64_t) C * (g.ssm_d_conv - 1)) * sizeof(float);
    const bool advanced = advance_with_copies(T, copies, {{state, state_bytes}}, [&](int64_t t0, int64_t n) {
        const float *qkv = m.qkv + t0 * C, *gate = m.gate + t0 * HV, *beta = m.beta + t0 * HV, *out_z = m.z + t0 * ZV;
        float *h = m.hbuf, *y = m.y + t0 * ZV;   // (h is done with before the next part)
        uint16_t* y_h = m.y_h + t0 * ld_out;
        pt.mark(kPfGdnConv, cs);
        const bool fused_gdn = gdn_conv_recurrence_fused(conv, qkv, (const float*) wc->data, h, state, gate, beta,
                                                         out_z, (const float*) wnm->data, EPS, EPS, g.gdn_out_gate(), y,
                                                         y_h, n, cs, ld_y);
        if (!fused_gdn)
            gdn_conv(conv, qkv, (const float*) wc->data, h, n, EPS, cs);
        pt.mark(kPfGdnRec, cs);
        if (!fused_gdn)
            gdn_recurrence(state, h, gate, beta, out_z, (const float*) wnm->data, EPS, g.gdn_out_gate(), y, y_h, n, cs,
                           ld_y);
        return true;
    }, err);
    if (!advanced)
        return false;
    pt.mark(kPfGdnOut, cs);
    if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err, 0, ld_y))
        return false;
    return true;
}

bool Prefill::Impl::run_qsa_layer(const core::LayerView& v, const core::QsaState& st,
                                  const strata::kernels::QsaShapes& s, int64_t layer, int64_t p0, int64_t T,
                                  const QsaStageOpts& opts, const PointCopies& tails, PfTimer& pt,
                                  std::string& err) {
    Prefill::Impl& m = *this;
    const ModelSizes& z = m.sizes;
    const int64_t ZV = z.ZV;
    const int kNHead = z.kNHead;
    const int kNKv = z.kNKv;
    const int kHeadDim = z.kHeadDim;
    const int kQW = z.kQW;
    const int kKvW = z.kKvW;
    const int kIdxQHeads = z.kIdxQHeads;
    const int kIdxK = z.kIdxK;
    const int kIdxQW = z.kIdxQW;
    const cudaStream_t cs = m.cs;
    const bool ix = strata::kernels::qsa_has_indexer(s);
    const core::WeightRef* wq = need(v, "attn_q.weight", err);
    const core::WeightRef* wk = need(v, "attn_k.weight", err);
    const core::WeightRef* wv = need(v, "attn_v.weight", err);
    const core::WeightRef* wo = need(v, "attn_output.weight", err);
    const core::WeightRef* wik = ix ? need(v, "indexer.k_proj.weight", err) : nullptr;
    const core::WeightRef* wiq = ix ? need(v, "indexer.q_proj.weight", err) : nullptr;
    const core::WeightRef* wqn = need(v, "attn_q_norm.weight", err);
    const core::WeightRef* wkn = need(v, "attn_k_norm.weight", err);
    const core::WeightRef* wiqn = ix ? need(v, "indexer.q_norm.weight", err) : nullptr;
    const core::WeightRef* wikn = ix ? need(v, "indexer.k_norm.weight", err) : nullptr;
    if (!wq || !wk || !wv || !wo || !wqn || !wkn || (ix && (!wik || !wiq || !wiqn || !wikn)))
        return false;
    pt.mark(kPfQsa, cs);
    if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T, v.name("attn_k.weight"), err))
        return false;
    if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T, v.name("attn_v.weight"), err))
        return false;
    if (!native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, v.name("attn_q.weight"), err))
        return false;
    if (opts.detail_marks)
        pt.mark(kPfQsaIdxG, cs);
    if (ix && !bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err, 0,
                         m.mixed_bf_lo))
        return false;
    if (ix && !bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err, 0,
                         m.mixed_bf_lo))
        return false;
    if (opts.detail_marks)
        pt.mark(kPfQsaPrep, cs);
    if (qsa_fuse_nr()) {
        rms_rope_rows(m.Kc, kKvW, kHeadDim, m.Kc, kKvW, (const float*) wkn->data, T, kNKv, kHeadDim, EPS, p0,
                      strata::kernels::rope_scaling(), cs);
    } else {
        rms_rows(m.Kc, (const float*) wkn->data, T * kNKv, kHeadDim, kHeadDim, EPS, cs);
        rope(m.Kc, T, kNKv, kHeadDim, kKvW, p0, strata::kernels::rope_scaling(), cs);
    }
    const bool staged = st.kv_mode == 1;
    if (staged) {
        pt.mark(kPfKvStage, cs);
        if (opts.kv_pending != nullptr && *opts.kv_pending == opts.kv_qsa_index) {
            if (gpu::queue_wait_for_event(cs, m.kv_ready, 0) != cudaSuccess) {
                err = "prefill: waiting for KV prefetch";
                return false;
            }
            *opts.kv_pending = -1;
        } else {
            strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host, core::qsa_kv_format(st),
                                                (p0 + s.page_size - 1) / s.page_size, s, cs);
        }
        pt.mark(kPfQsa, cs);
        if (opts.pf_step)
            opts.pf_step("reading the prompt (batched, step sync): the K/V staged from RAM at layer", layer);
    }
#if defined(STRATA_USE_HIP)
    static const bool kv_host_dma = strata::settings().is_on("kv-host-dma", false);
#else
    constexpr bool kv_host_dma = false;
#endif
    const bool host_by_dma = staged && kv_host_dma;
    const strata::kernels::KvHostPools* host_w = host_by_dma ? nullptr : &st.host;
    if (st.kv_hybrid) {
        strata::kernels::fwht256_inplace_cuda(m.Vc, T * kNKv, cs);
        const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host);
        const strata::kernels::KvHostPools hv = strata::kernels::kv_hybrid_v_half(st.host);
        const strata::kernels::KvHostPools sk = strata::kernels::kv_hybrid_k_half(m.stage);
        const strata::kernels::KvHostPools sv = strata::kernels::kv_hybrid_v_half(m.stage);
        const bool mirror = st.host.present();
        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr, st.k_q, st.k_q, st.k_scale,
                  st.k_scale, cs, mirror ? &hk : nullptr, staged ? &sk : nullptr, st.units);
        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, cs,
                                      mirror ? &hv : nullptr, staged ? &sv : nullptr, st.units);
    } else {
        if (st.kv_rot) {
            strata::kernels::fwht256_inplace_cuda(m.Kc, T * kNKv, cs);
            strata::kernels::fwht256_inplace_cuda(m.Vc, T * kNKv, cs);
        }
        if (st.kv_q4) {
            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, cs, host_w,
                                          staged ? &m.stage : nullptr, st.units);
        } else {
            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, cs, host_w,
                      staged ? &m.stage : nullptr, st.units);
        }
        if (host_by_dma) {
            strata::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table), st.host, core::qsa_kv_format(st),
                                                p0 / s.page_size, (p0 + T + s.page_size - 1) / s.page_size, s, cs);
        }
    }
    if (staged && opts.pf_step)
        opts.pf_step("reading the prompt (batched, step sync): the K/V append at layer", layer);
    if (qsa_fuse_nr()) {
        rms_rope_rows(m.Qf, kNHead * 2 * kHeadDim, 2 * kHeadDim, m.q, kQW, (const float*) wqn->data, T, kNHead,
                      kHeadDim, EPS, p0, strata::kernels::rope_scaling(), cs);
    } else {
        split_q(m.Qf, m.q, T, cs);
        rms_rows(m.q, (const float*) wqn->data, T * kNHead, kHeadDim, kHeadDim, EPS, cs);
        rope(m.q, T, kNHead, kHeadDim, kQW, p0, strata::kernels::rope_scaling(), cs);
    }
    if (st.kv_rot)
        strata::kernels::fwht256_inplace_cuda(m.q, T * kNHead, cs);
    if (!ix) {
    } else if (qsa_fuse_nr()) {
        rms_rope_rows(m.q_idx, kIdxQW, kIdxK, m.q_idx, kIdxQW, (const float*) wiqn->data, T, kIdxQHeads, kIdxK, EPS,
                      p0, strata::kernels::rope_scaling(), cs);
    } else {
        rms_rows(m.q_idx, (const float*) wiqn->data, T * kIdxQHeads, kIdxK, kIdxK, EPS, cs);
        rope(m.q_idx, T, kIdxQHeads, kIdxK, kIdxQW, p0, strata::kernels::rope_scaling(), cs);
    }
    const strata::kernels::QsaIndexerBuffers ib = core::qsa_indexer_buffers(st);
    pt.mark(kPfQsaIdx, cs);
    try {
        static const bool per_token = strata::settings().is_on("indexer-per-token", false);
        const auto append = [&](int64_t t0, int64_t n) {
            if (!ix)
                return true;
            if (!per_token) {
                strata::kernels::native_qsa_indexer_append_batch(m.idx_raw + t0 * kIdxK, n, p0 + t0, 0,
                                                                 (const float*) wikn->data, EPS, ib, s,
                                                                 st.max_cells, strata::kernels::rope_scaling(), cs);
            }
            for (int64_t t = t0; per_token && t < t0 + n; ++t) {
                const int32_t* step_t = m.steps_dev + t * strata::kernels::kStepCount;
                strata::kernels::native_qsa_indexer_append(m.idx_raw + t * kIdxK, step_t + strata::kernels::kStepPos, 0,
                                                           (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                           strata::kernels::rope_scaling(), cs);
            }
            return true;
        };
        if (!advance_with_copies(T, tails, get_indexer_state(st, s), append, err))
            return false;
    } catch (const std::exception& e) {
        err = std::string("prefill indexer: ") + e.what();
        return false;
    }
    pt.mark(kPfQsaSel, cs);
    bool sel_ok = true;
    const int32_t* sel = core::select_cells(s, m.sel_ids, [&] {
        static const bool tp_on = strata::kernels::qsa_two_pass_on();
        static const bool tp_check = tp_on && strata::kernels::qsa_two_pass_check_on();
        static const int64_t tp_min = strata::kernels::qsa_two_pass_min_blocks();
        const uint64_t tp_bytes = (uint64_t) m.T * ZV * sizeof(float);
        const int64_t tp_nbid =
            T > 0 ? (int64_t) m.steps_host[(size_t) ((T - 1) * strata::kernels::kStepCount + strata::kernels::kStepNBid)]
                  : 0;
        const bool tp_ok = opts.allow_two_pass && tp_on && tp_nbid + 1 >= tp_min &&
                           strata::kernels::qsa_two_pass_keys(st.idx_pooled, tp_nbid, m.sel_batch, m.max_blocks,
                                                              m.attn, tp_bytes, cs, st.units);
        static const bool old_sel = strata::settings().is_on("select-old", false);
        for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
            const int64_t nb = std::min(m.sel_batch, T - t0);
            const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
            const int64_t active =
                (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                 strata::kernels::kStepNBid)] +
                1;
            const bool tp_call =
                tp_ok && !old_sel && active >= tp_min &&
                strata::kernels::qsa_block_scores_two_pass(st.idx_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW, steps0,
                                                           nb, m.sel_batch, m.max_blocks, s, m.sel_scores, m.attn,
                                                           tp_bytes, cs, active, st.units);
            if (!tp_call &&
                (old_sel ||
                 !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW, steps0, nb,
                                                       m.max_blocks, s, m.sel_scores, cs, active, st.units))) {
                strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW, steps0, nb,
                                                  m.max_blocks, s, m.sel_scores, cs, active, st.units);
            }
            strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s, m.sel_ids + t0 * m.cap,
                                            cs, active);
            if (tp_call && tp_check) {
                static float* own_sc = nullptr;
                static int32_t* own_ids = nullptr;
                static size_t own_sc_n = 0;
                static size_t own_ids_n = 0;
                const size_t want_sc = (size_t) m.sel_batch * (size_t) m.max_blocks;
                const size_t want_ids = (size_t) m.sel_batch * (size_t) m.cap;
                const uint64_t at =
                    (strata::kernels::qsa_two_pass_scratch_bytes(m.sel_batch, m.max_blocks) + 255u) & ~uint64_t(255u);
                const uint64_t at_ids = at + (((uint64_t) want_sc * 4u + 255u) & ~uint64_t(255u));
                float* ref_sc = nullptr;
                int32_t* ref_ids = nullptr;
                if (at_ids + (uint64_t) want_ids * 4u <= tp_bytes) {
                    ref_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(m.attn) + at);
                    ref_ids = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(m.attn) + at_ids);
                } else {
                    if (want_sc > own_sc_n || want_ids > own_ids_n) {
                        gpu::synchronize_stream(cs);
                        strata::core::release_device(own_sc);
                        strata::core::release_device(own_ids);
                        own_sc = nullptr;
                        own_ids = nullptr;
                        own_sc_n = 0;
                        own_ids_n = 0;
                        if (strata::core::allocate_device((void**) &own_sc, want_sc * 4,
                                                          {"other", "Device allocations", "Prompt processing"}) !=
                                cudaSuccess ||
                            strata::core::allocate_device((void**) &own_ids, want_ids * 4,
                                                          {"other", "Device allocations", "Prompt processing"}) !=
                                cudaSuccess) {
                            err = "STRATA_SELECT_TWO_PASS_CHECK: no room for its buffers";
                            sel_ok = false;
                            return;
                        }
                        own_sc_n = want_sc;
                        own_ids_n = want_ids;
                    }
                    ref_sc = own_sc;
                    ref_ids = own_ids;
                }
                if (!strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW, steps0, nb,
                                                          m.max_blocks, s, ref_sc, cs, active)) {
                    err = "STRATA_SELECT_TWO_PASS_CHECK: the tensor-core scorer did not run";
                    sel_ok = false;
                    return;
                }
                strata::kernels::qsa_block_topk(ref_sc, steps0, nb, m.max_blocks, m.cap, s, ref_ids, cs, active);
                strata::kernels::qsa_two_pass_check(m.sel_scores, m.sel_ids + t0 * m.cap, ref_sc, ref_ids, steps0, nb,
                                                    m.sel_batch, m.max_blocks, m.cap, m.attn, cs);
            }
        }
    });
    if (!sel_ok)
        return false;
    const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table) : core::qsa_attn_pools(st);
    pt.mark(kPfQsaAttn, cs);
    static const bool old_attn = strata::settings().is_on("prompt-attn-old", false);
    const int64_t ld_a = opts.ld_a;
    const bool gated = !old_attn && !st.kv_rot && !st.kv_hybrid && qsa_fuse_gate() &&
                       strata::kernels::qsa_prompt_attn_batch_gated(m.q, pools, sel, m.steps_dev, m.cap, s, m.Qf,
                                                                    m.attn_h, ld_a > 0 ? ld_a : ZV, T, cs);
    if (opts.log_fusion_once) {
        static bool told = false;
        if (!told) {
            told = true;
            std::fprintf(stderr,
                         "strata prefill: QSA layers: norm + rope in one pass %s, attention gate in the attention "
                         "epilogue %s\n",
                         qsa_fuse_nr() ? "on" : "off", gated ? "on" : "off");
        }
    }
    if (!gated &&
        (old_attn || !strata::kernels::qsa_prompt_attn_batch(m.q, pools, sel, m.steps_dev, m.cap, s, m.attn, T, cs,
                                                             m.attn_h, (uint64_t) T * ZV * sizeof(uint16_t)))) {
        for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
            const int64_t nb = std::min(m.attn_batch, T - t0);
            const int32_t* ids = strata::kernels::get_selection_row(sel, t0, m.cap);
            strata::kernels::qsa_decode_attn_batch(m.q + t0 * kQW, pools, ids,
                                                   m.steps_dev + t0 * strata::kernels::kStepCount, m.cap, s,
                                                   m.attn_scratch, m.attn + t0 * kQW, nb, cs);
        }
    }
    if (st.kv_rot || st.kv_hybrid)
        strata::kernels::fwht256_inplace_cuda(m.attn, T * kNHead, cs);
    pt.mark(kPfQsa, cs);
    if (!gated)
        gate_attn(m.attn, m.Qf, m.attn_h, T, cs, ld_a);
    if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err, 0, ld_a))
        return false;
    return true;
}

bool Prefill::Impl::run_shared_expert(const core::LayerView& v, const core::WeightRef* wgi,
                                      const core::WeightRef* wsg, const core::WeightRef* wsu,
                                      const core::WeightRef* wsd, int64_t T, std::string& err) {
    Prefill::Impl& m = *this;
    const int64_t N = m.sizes.N;
    const cudaStream_t cs = m.cs;
    if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err))
        return false;
    if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err))
        return false;
    swiglu_pair(m.sgate, m.sup, m.sh_h, T, cs);
    if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err))
        return false;
    if (wgi->kind != core::WeightKind::Bf16InF32) {
        err = "prefill: shared gate is not BF16";
        return false;
    }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
    if (m.mixed_bf_lo)
        m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, N, 0, 1.0f);
    return true;
}

}  // namespace strata::prefill
