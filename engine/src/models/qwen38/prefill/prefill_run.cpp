// The chunk-major prompt walk (Prefill::run_impl: one chunk through every layer at a time) and Prefill::run, which
// chooses between it and the layer-major walk.
#include "prefill_parts.hpp"

namespace strata::prefill {
namespace {
// STRATA_PREFILL_STREAM_AHEAD=0 keeps the previous routed-only upload schedule (A/B).
inline bool stream_ahead_enabled() {
    static const bool on = strata::settings().is_on("prefill-stream-ahead", true);
    return on;
}
// On a layer split every stage may have the pool (set_cpu_pool), and the stages read different chunks at the same time:
// one stage at a time takes it for a chunk, the other reads its chunk with the GPU alone.
std::atomic<bool> g_cpu_pool_busy{false};
// STRATA_PREFILL_CPU_SHARE_BATCH: a slot is decoding beside this read (Prefill::set_share_blocked): the pool is its windows'
std::atomic<bool> g_share_blocked{false};
// rows [r0, r0 + nr) of piece i of a T-row chunk in P pieces (the same split on both sides of a hand-off)
static void handoff_piece(int64_t T, int P, int i, int64_t& r0, int64_t& nr) {
    const int64_t per = (T + P - 1) / P;
    r0 = std::min<int64_t>(T, (int64_t) i * per);
    nr = std::min<int64_t>(T, r0 + per) - r0;
}
// STRATA_HANDOFF_PIPE: the next stage's chunks run on one thread of the stage's own, started once and pinned once
// (std::async started a thread per chunk: ~1 ms from the hand-off to the next stage's first call, measured with nsys).
// The futures are the same (run_impl's result, or what it threw), so the chain's waits do not change.
// (STRATA_HANDOFF_PIPE_WORKER=0: a thread per chunk again, for an A/B of the two halves.)
static bool handoff_pipe_worker() {
    static const bool v = strata::settings().is_on("handoff-pipe-worker", true);
    return handoff_pipe_pieces() > 0 && v;
}
// S23 (opt-in STRATA_HC_UPMIX=1): the hyper-connection read's up projection and gr_mix_r as one kernel (gr_upmix: gfx11,
// and CUDA sm_80+ on chunks of 33+ tokens - there, with CUDA 13.3 on an RTX 5090, cuBLAS's up GEMM sums K in the fused
// kernel's order and the read is the default pair's bits: gr_upmix_parity, STRATA_HC_UPMIX_CHECK);
// STRATA_HC_UPMIX_CHECK=N also runs the default pair on the first N reads and reports the difference of `mixed`
static int64_t pf_switch_min_t() {   // S23: STRATA_PF_SWITCH_MIN_T=N - the rounding-level prompt switches only on chunks of
    // N or more tokens (shorter prompts keep the default numerics, and their outputs; the switches pay on long ones)
    static const int64_t v = (int64_t) strata::settings().i64_or("pf-switch-min-t", 0);
    return v;
}
// STRATA_PF_DM16 (gfx11, the F16 fused expert kernels): the down rows go to the combine as FP16 instead of FP32 (half the bytes written and read)
inline bool pf_dm16() {
    static const bool on = strata::settings().is_on("pf-dm16", false);
    return on;
}
inline bool hc_upmix() {
    static const bool v = strata::settings().is_on("hc-upmix", false);
    return v;
}
// CUDA: the fused read only on chunks of 33+ tokens - below that cuBLAS's up GEMM takes another kernel, rounding-level
// apart, so short chunks keep the default pair
inline int64_t hc_upmix_min_t() {
#if defined(__HIPCC__)
    return 0;
#else
    return 33;
#endif
}
// S23 (opt-in STRATA_CVEC_FUSE=1): a steered layer's FFN write + control vector + the next half's norm in one pass
// over R (gr_write_cvec_norm_rs; bitwise the gr_write + cvec_apply + gr_norm_rs it replaces)
inline bool cvec_fuse() {
    static const bool v = strata::settings().is_on("cvec-fuse", false);
    return v;
}
// one MMQ product range: experts [a, b) of the layer's order, and its relative bounds' offset in the bounds table
struct MoeRange { int32_t a, b, rel; };

// ---- KVA (STRATA_KVA, research): the capture and oracle taps of the late layers' block inputs ---------------
//
// A capture run writes, for every layer at or after the split and every chunk, the chunk's multi-stream residual
// R [T, hc*n_embd] as it ENTERS the layer - exactly the vector a projector would have to produce.  One file per
// layer (`L<layer>.bin`), rows in position order, bf16 (fp32 with STRATA_KVA_CAPTURE_FP32, for parity runs): a
// reader seeks straight to a position.  The oracle mode replays such a file in place of a projector, which is how
// the state-only path is checked against the full one before any weights are fitted.
struct KvaTap {
    std::string dir;
    bool fp32 = false;
    std::vector<std::FILE*> f;      // one per layer, opened on first use
    std::vector<int64_t> next_pos;  // where the next record must start (0: nothing written yet)
    std::vector<float> host;        // one chunk's rows, fp32
    std::vector<uint16_t> bf;       // their bf16 image
    std::string err;

    bool open(const std::string& d, bool is_fp32) {
        dir = d;
        fp32 = is_fp32;
        f.assign(128, nullptr);
        next_pos.assign(128, 0);
        return true;
    }
    void close() {
        for (std::FILE*& p : f) { if (p != nullptr) std::fclose(p); p = nullptr; }
    }
    /// A new cold read starts: a capture file holds one prompt's rows, so every layer starts over.
    void begin_prompt() {
        close();
        if (next_pos.empty()) next_pos.assign(f.size(), 0);
        for (int64_t& p : next_pos) p = 0;
    }
    std::string path(int64_t layer) const { return dir + "/L" + std::to_string((long long) layer) + ".bin"; }

    /// The chunk's rows of `layer` from the device residual `R` - a capture.
    bool write(int64_t layer, const float* R, int64_t T, int64_t p0, int64_t D, cudaStream_t cs) {
        if (layer < 0 || layer >= (int64_t) f.size()) { err = "kva capture: layer out of range"; return false; }
        if (next_pos[(size_t) layer] != p0) {
            err = "kva capture: layer " + std::to_string((long long) layer) + " expects position " +
                  std::to_string((long long) next_pos[(size_t) layer]) + ", got " + std::to_string((long long) p0) +
                  " (a capture needs one cold, in-order read)";
            return false;
        }
        host.resize((size_t) T * D);
        if (gpu::copy_async(host.data(), R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            gpu::synchronize_stream(cs) != cudaSuccess) {
            err = "kva capture: the residual copy failed";
            return false;
        }
        std::FILE*& p = f[(size_t) layer];
        if (p == nullptr) {
            p = std::fopen(path(layer).c_str(), "wb");
            if (p == nullptr) { err = "kva capture: cannot write " + path(layer); return false; }
        }
        if (fp32) {
            std::fwrite(host.data(), 4, (size_t) T * D, p);
        } else {
            bf.resize((size_t) T * D);
            for (size_t i = 0; i < bf.size(); ++i) {   // round to nearest even, as STRATA_PREFILL_DUMP_R_ALL does
                uint32_t u;
                std::memcpy(&u, &host[i], 4);
                u += 0x7fffu + ((u >> 16) & 1u);
                bf[i] = (uint16_t) (u >> 16);
            }
            std::fwrite(bf.data(), 2, bf.size(), p);
        }
        std::fflush(p);
        next_pos[(size_t) layer] = p0 + T;
        return true;
    }

    /// The chunk's rows of `layer` into the device residual `R` - an oracle replay.
    bool read(int64_t layer, float* R, int64_t T, int64_t p0, int64_t D, cudaStream_t cs) {
        if (layer < 0 || layer >= (int64_t) f.size()) { err = "kva oracle: layer out of range"; return false; }
        std::FILE*& p = f[(size_t) layer];
        if (p == nullptr) {
            p = std::fopen(path(layer).c_str(), "rb");
            if (p == nullptr) { err = "kva oracle: cannot read " + path(layer); return false; }
        }
        const int64_t n = T * D;
        const int64_t esz = fp32 ? 4 : 2;
        const long long off = (long long) ((int64_t) p0 * D * esz);
#if defined(_WIN32)
        const bool seek_ok = _fseeki64(p, off, SEEK_SET) == 0;
#else
        const bool seek_ok = fseeko(p, (off_t) off, SEEK_SET) == 0;
#endif
        if (!seek_ok) { err = "kva oracle: cannot seek " + path(layer); return false; }
        host.resize((size_t) n);
        if (fp32) {
            const size_t got = std::fread(host.data(), 4, (size_t) n, p);
            if (got != (size_t) n) {
                err = "kva oracle: short read of " + path(layer) + " at position " + std::to_string((long long) p0) +
                      ": wanted " + std::to_string((long long) n) + " values, got " + std::to_string((long long) got);
                return false;
            }
        } else {
            bf.resize((size_t) n);
            const size_t got = std::fread(bf.data(), 2, (size_t) n, p);
            if (got != (size_t) n) {
                err = "kva oracle: short read of " + path(layer) + " at position " + std::to_string((long long) p0) +
                      ": wanted " + std::to_string((long long) n) + " values, got " + std::to_string((long long) got);
                return false;
            }
            for (size_t i = 0; i < bf.size(); ++i) {   // bf16 -> fp32: the top half, exactly
                const uint32_t u = (uint32_t) bf[i] << 16;
                std::memcpy(&host[i], &u, 4);
            }
        }
        if (gpu::copy_async(R, host.data(), (size_t) n * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            err = "kva oracle: the upload failed";
            return false;
        }
        return true;
    }
};
}  // namespace

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    // force_chunk is for this run only: taken before any early return can leave it to the next one
    const int64_t forced = hand_in_ == nullptr ? std::exchange(force_chunk_, 0) : 0;
    const bool forced_planned = force_planned_;
    Impl& m = *impl_;
    const ModelSizes& z = m.sizes;   // (its C is the chunk below, not the GDN's channels)
    const int64_t N = z.N, HC = z.HC, D = z.D, LR = z.LR, K = z.K, ZV = z.ZV, HV = z.HV;
    const int kFF = z.kFF, kFF2 = z.kFF2, kNHead = z.kNHead, kNKv = z.kNKv, kHeadDim = z.kHeadDim, kQW = z.kQW,
              kKvW = z.kKvW, kIdxQHeads = z.kIdxQHeads, kIdxK = z.kIdxK, kIdxQW = z.kIdxQW;
    const core::OnDevice on_device(m.device);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    const auto t_start = Clock::now();
    const int64_t LB = stage_lb_, LE = stage_le_;
    // STRATA_KVA: the approximate-prefix plan of this run, if it qualifies (a cold read of one long prompt, one
    // stage, no capture).  Positions [0, kva_frontier) are approximated in the layers at and after the split.
    const KvaConfig& kva = kva_config();
    const KvaEngine& kva_eng = kva_engine();
    const int64_t kva_suffix = kva.effective_suffix();
    bool kva_routine = false;
    const char* kva_why_not = kva.decline(kva_eng, pos0, n, LB, LE < 0 ? -1 : LE, (int64_t) g.n_layers,
                                          embd_rows != nullptr, &kva_routine,
                                          g.n_layers != 48 || g.n_expert != 512);
    if (kva_why_not == nullptr && (g.n_layers != 48 || g.n_expert != 512)) {
        // STRATA_KVA_ANY_MODEL=1 (research): allowed on a shape KVA was not measured on, with a warning once
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "strata prefill: WARNING: STRATA_KVA_ANY_MODEL=1: KVA was only measured on Qwen3.8-Flash-Next "
                                 "(48 layers, 512 experts); this model has %lld layers and %lld experts\n",
                         (long long) g.n_layers, (long long) g.n_expert);
    }
    const bool kva_run = kva_why_not == nullptr;
    const int64_t kva_split = std::min<int64_t>(std::max<int64_t>(kva.split, 1), g.n_layers);
    const int64_t kva_frontier = std::max<int64_t>(0, n - kva_suffix);
    static KvaTap kva_capture;   // process-wide: one cold read at a time, so the per-layer position is enough
    static KvaTap kva_oracle;
    int64_t kva_positions = 0, kva_chunks = 0;   // what actually took the approximate path (diagnostics)
    kva_floor_ = 0;   // this run's: raised below as chunks are approximated
    if (kva.capture && kva_capture.f.empty()) kva_capture.open(kva.capture_dir, kva.capture_fp32);
    if (kva.capture && pos0 == 0 && hand_in_ == nullptr) kva_capture.begin_prompt();   // one prompt per capture
    if (kva_run && kva.mode == KvaConfig::Mode::Oracle && kva_oracle.f.empty())
        kva_oracle.open(kva.oracle_dir, kva.oracle_fp32);
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    double host_sync_ms = 0, host_chunk_ms = 0, host_setup_ms = 0;   // STRATA_PREFILL_TIMING: the host's share
    strata::kernels::QsaShapes s = strata::kernels::qsa_shapes(g);
    // read once (STRATA_KV_PREFETCH=1/0: the next streamed layer's KV prefix is staged on its own stream)
    static const bool kv_prefetch_on = strata::settings().is_on("kv-prefetch", false);
    const bool kv_prefetch = kv_prefetch_on;
    if (kv_prefetch) {
        if ((!m.kv_copy && gpu::create_stream_with_flags(&m.kv_copy, cudaStreamNonBlocking) != cudaSuccess) ||
            (!m.kv_released && gpu::create_event_with_flags(&m.kv_released, cudaEventDisableTiming) != cudaSuccess) ||
            (!m.kv_ready && gpu::create_event_with_flags(&m.kv_ready, cudaEventDisableTiming) != cudaSuccess)) {
            err = "prefill: KV prefetch stream/events";
            return false;
        }
    }
    // An early return must drain DMA before the caller refills the borrowed expert slots.
    struct KvDrain {
        cudaStream_t stream;
        ~KvDrain() { if (stream) gpu::synchronize_stream(stream); }
    } kv_drain{kv_prefetch ? m.kv_copy : nullptr};
    KvDrain ple_drain{m.ple_copy};   // STRATA_PLE_COPY_STREAM: no upload left in flight from a buffer the next run refills
    int64_t kv_prefetches = 0;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    // the chunk this prompt is read in: the buffers' size, or with --prefill-pipe on a layer split the one that keeps
    // every stage busy (pipeline_chunk: 1 evens today's chunk count out, a number > 1 is the rig's b/a). Only the first
    // stage chooses: a later one is handed one chunk at a time. A run the engine forced (force_chunk: one part of a
    // segment it planned on its whole length) reads in that chunk and keeps the segment's planned flag.
    if (forced > m.T) {
        err = "prefill: a forced chunk of " + std::to_string((long long) forced) + " tokens is larger than the buffers' " +
              std::to_string((long long) m.T);
        return false;
    }
    const int64_t planned_C = forced > 0 ? 0 : plan_chunk(n);
    const int64_t C = forced > 0 ? forced : planned_C > 0 ? planned_C : m.T;
    if (planned_C > 0 && C < std::min(n, m.T)) log_plan(n, C, stage_count());
    // a read the pipe chunked takes no CPU share: its chunks overlap on the stages by design, and which stage won the
    // pool would decide which experts the CPU computed (other bits) - timing, where the chunks are a function of n
    const bool pipe_chunked = hand_in_ == nullptr ? (forced > 0 ? forced_planned : planned_C > 0 && C < std::min(n, m.T))
                                                  : pipe_chunked_;
    PfTimer pt;
    const cudaStream_t cs = (cudaStream_t) m.cs;
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, (int64_t) mmq_ids_rows(z, (size_t) m.T), m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    const bool ple_on = ss.ple.ready() && LB <= 1 && 1 < LE;
    // the PLE block batched over the chunk: the pinned postops and a BF16 or GGUF-native key (else token by token);
    // STRATA_PLE_BATCH=0 keeps the per-token block (the A/B)
    const bool ple_batch_env = ple_batch_enabled();
    const bool ple_batch = ple_on && ple_batch_env && strata::kernels::ple_native_postops_enabled() &&
                           (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * g.hc_dim() + N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    const int32_t prev0[2] = {prev[0], prev[1]};
    auto ple_gather = [&m, &ss, tokens, n, prev0, C](int64_t c0, int buf, std::string& e) -> bool {
        const int64_t T = std::min(C, n - c0);
        auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            strata::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts,
                                        m.ple_rows[buf].data() + t * strata::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        // STRATA_PLE_COMPACT=1: the raw rows (1,440 bytes a token instead of 10,240 floats' bytes) into the same pinned
        // buffer; ple_land uploads them and dequantizes on the device
        if (ple_compact_on() && m.ple_pageable[buf].empty() && m.ple_raw_dev != nullptr &&
            ss.ple.table->gather_raw_iq4nl(m.ple_rows[buf].data(), (size_t) T, (uint8_t*) m.ple_emb_host[buf])) {
            m.ple_compact[buf] = true;
            return true;
        }
        m.ple_compact[buf] = false;
        return ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;

    if (hand_in_ == nullptr) stopped_at_ = -1;
    for (int64_t c0 = 0; c0 < n; c0 += C) {
        if (should_stop && should_stop()) { err = "cancelled"; return false; }
        // the first stage: end the run before this chunk (every chunk before it is handed on; the caller's drain
        // waits for the later stages to read them)
        if (c0 > 0 && hand_in_ == nullptr && stop_at_chunk && stop_at_chunk()) {
            stopped_at_ = c0;
            break;
        }
        if (strata::settings().int_or("trace", 0) > 0) {
            static Clock::time_point t0;   // process-wide: the stages run on different threads
            static bool set = false;
            if (!set) { t0 = Clock::now(); set = true; }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::fprintf(stderr, "strata trace: prompt chunk %lld of %lld stage [%lld,%lld) %.1f ms\n", (long long) c0,
                         (long long) n, (long long) stage_lb_, (long long) stage_le_, ms);
            std::fflush(stderr);
        }
        const int64_t T = std::min(C, n - c0), p0 = pos0 + c0;
        // STRATA_KVA: this chunk is approximated in the layers at and after the split when its last position is
        // before the request's full-computation suffix; a chunk in the suffix runs the ordinary path everywhere.
        const bool kva_approx = kva_run && (p0 + T <= kva_frontier);
        if (kva_approx) {
            kva_positions += T;
            ++kva_chunks;
            kva_floor_ = p0 + T;   // the chunks are a prefix of the run: this is the first position with real rows
        }
        core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);   // #251
        ++stats_.chunks;
        pt.mark(kPfStart, cs);
        const auto tsetup = Clock::now();
        // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
        // previous stage handed on
        if (hand_in_ != nullptr)
            core::count_gpu_traffic(m.device, (uint64_t) T * D * 4, 0);
        if (hand_in_ != nullptr && hand_ev_ != nullptr) {
            // STRATA_HANDOFF_PIPE: each piece's upload waits on the GPU for its download on the stage before.  The
            // stage before split the chunk it handed on (n rows); one chunk here is all of it, otherwise (a smaller
            // chunk here) every piece is waited for before the one copy.
            const auto* ev = static_cast<const cudaEvent_t*>(hand_ev_);
            const bool whole = c0 == 0 && T == n;
            bool ok = true;
            for (int i = 0; ok && i < hand_pieces_; ++i) {
                int64_t r0 = 0, nr = 0;
                handoff_piece(n, hand_pieces_, i, r0, nr);
                ok = gpu::queue_wait_for_event(m.cs, ev[i], 0) == cudaSuccess;
                if (ok && whole && nr > 0)
                    ok = gpu::copy_async(m.R + (size_t) r0 * D, hand_in_ + (size_t) r0 * D, (size_t) nr * D * 4,
                                         cudaMemcpyHostToDevice, m.cs) == cudaSuccess;
            }
            if (ok && !whole)
                ok = gpu::copy_async(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice,
                                     m.cs) == cudaSuccess;
            if (!ok) {
                err = std::string("prefill: the layer split's hand-off upload failed (STRATA_HANDOFF_PIPE): ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        } else if (hand_in_ != nullptr) {
            if (gpu::copy_async(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice, m.cs) !=
                cudaSuccess) {
                err = "prefill: the layer split's hand-off upload failed";
                return false;
            }
        }
        // C-4: the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
        // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
        bool batched = hand_in_ == nullptr && m.tok_dev != nullptr;
        const core::NativeEmbed* nemb = core::native_embed();
        const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
        if (batched && nemb == nullptr &&
            (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
             (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
            batched = false;
        for (int64_t t = 0; batched && t < T; ++t) {
            const int64_t tok = tokens[c0 + t];
            if ((embd_rows && embd_rows[p0 + t]) || tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
            else m.tok_host[(size_t) t] = (int32_t) tok;
        }
        if (batched) {
            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, m.cs)) {
                err = "prefill: the token id upload failed";
                return false;
            }
            if (nemb) {
                nemb->gather_dev(m.tok_dev, T, m.emb, m.cs);
            } else {
                const auto* codes = (const uint8_t*) wemb->data;
                const auto* scales = (const float*) (codes + wemb->codes_bytes);
                const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                       : nullptr;
                strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                      wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                      (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                      (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, m.cs);
            }
        }
        for (int64_t t = 0; hand_in_ == nullptr && !batched && t < T;) {
            const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
            if (row) {
                // #1996: the picture's rows live in the caller's (pageable) memory.  A run of consecutive rows is
                // gathered into one pinned slot and goes up as one copy; the slot is guarded by its event.
                const int64_t row_bytes = N * 4, run_max = std::max<int64_t>(1, (4 << 20) / row_bytes);
                int64_t t1 = t + 1;
                while (t1 < T && t1 - t < run_max && embd_rows[p0 + t1]) ++t1;
                void* stage = m.up_ring.acquire((size_t) ((t1 - t) * row_bytes));
                cudaError_t e = cudaSuccess;
                if (stage != nullptr) {
                    for (int64_t r = t; r < t1; ++r)
                        std::memcpy((char*) stage + (size_t) ((r - t) * row_bytes), embd_rows[p0 + r], (size_t) row_bytes);
                    e = m.up_ring.submit(m.emb + t * N, stage, (size_t) ((t1 - t) * row_bytes), m.cs);
                } else {   // no pinned RAM: row by row from the caller's memory, each waited for
                    for (int64_t r = t; r < t1 && e == cudaSuccess; ++r)
                        e = core::PinnedRing::direct(m.emb + r * N, embd_rows[p0 + r], (size_t) row_bytes, m.cs);
                }
                if (e != cudaSuccess) {
                    err = "prefill: the image embedding upload failed";
                    return false;
                }
                t = t1;
            } else {
                if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) return false;
                ++t;
            }
        }
        if (hand_in_ == nullptr) gr_broadcast(m.emb, m.R, T, m.cs);
        // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
        // were read ahead during the previous chunk; the first chunk's are read beside layer 0 - they are needed from
        // layer 1 on, and gathering them here first left the GPU idle for the whole read (~0.4 s of a 32K prompt)
        if (ple_on && !ple_next.valid())
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c0, b = ple_buf] {
                strata::aux_cpus::pin_current_thread();
                return ple_gather(c0, b, ple_next_err);
            });
        bool ple_pending = ple_on;
        // the chunk's rows onto the device just before layer 1 reads them, and the next chunk's gather started
        auto ple_land = [&]() -> bool {
            if (!ple_pending) return true;
            ple_pending = false;
            const auto tp = Clock::now();
            if (!ple_next.get()) {
                err = ple_next_err;
                return false;
            }
            // #1996: the pageable fallback (no RAM to pin) goes up through a pinned slot; the pinned buffers as before
            const size_t raw_bytes = (size_t) T * strata::kernels::PLE_N_HEADS * strata::kernels::get_ple_row_bytes(g);
            // STRATA_PLE_COPY_STREAM: the raw rows go up on their own stream once the previous chunk's dequant has read
            // the buffer (ple_raw_free), and the compute stream waits for them (ple_copied) only at the dequant - the
            // DMA overlaps layer 0 instead of idling the compute queue.  ple_copied still marks that buffer's upload
            // done, on whichever stream ran it, for the host-side reuse guard below.
            const bool ple_side = m.ple_compact[ple_buf] && m.ple_copy != nullptr;
            const cudaStream_t ple_up = ple_side ? m.ple_copy : m.cs;
            if ((ple_side && gpu::queue_wait_for_event(m.ple_copy, m.ple_raw_free, 0) != cudaSuccess) ||
                (m.ple_compact[ple_buf]
                     ? gpu::copy_async(m.ple_raw_dev, m.ple_emb_host[ple_buf], raw_bytes, cudaMemcpyHostToDevice, ple_up)
                     : m.ple_pageable[ple_buf].empty()
                     ? gpu::copy_async(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, cudaMemcpyHostToDevice, m.cs)
                     : m.up_ring.h2d(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, m.cs)) !=
                    cudaSuccess ||
                gpu::record_event(m.ple_copied[ple_buf], ple_up) != cudaSuccess ||
                (ple_side && gpu::queue_wait_for_event(m.cs, m.ple_copied[ple_buf], 0) != cudaSuccess)) {
                err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            core::count_gpu_traffic(m.device, m.ple_compact[ple_buf] ? raw_bytes : (size_t) T * N * 4, 0);
            if (m.ple_compact[ple_buf]) {
                strata::kernels::ple_iq4nl_dequant(m.ple_raw_dev, T * strata::kernels::PLE_N_HEADS, m.ple_emb, m.cs);
                if (ple_side && gpu::record_event(m.ple_raw_free, m.cs) != cudaSuccess) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            if (c0 + C < n) {
                // the other buffer's upload (a chunk ago) is done before the SSD thread refills it
                if (gpu::synchronize_event(m.ple_copied[ple_buf ^ 1]) != cudaSuccess) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = c0 + C, b = ple_buf ^ 1] {
                    strata::aux_cpus::pin_current_thread();
                    return ple_gather(c1, b, ple_next_err);
                });
            }
            ple_buf ^= 1;
            stats_.ms_ple += ms_since(tp);
            return true;
        };
        for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
        // ---- the QSA step records of every position in the chunk
        for (int64_t t = 0; t < T; ++t) strata::kernels::qsa_step_fill(m.steps_host.data() + t * strata::kernels::kStepCount, p0 + t, s);
        if (!m.steps_up.upload(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount, m.cs)) {
            err = "prefill: the QSA step records' upload failed";
            return false;
        }

        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < LB; ++l) (core::is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        int64_t kv_pending = -1;
        auto kv_prefetch_after = [&](int64_t layer, int64_t ordinal) -> bool {
            if (!kv_prefetch || p0 <= 0) return true;
            if (kv_pending >= 0) return true;   // one staging pool: the pending prefetch has not been consumed yet
            for (int64_t l = layer; l < LE; ++l) {
                if (!core::is_qsa_layer(g, l)) continue;
                const core::QsaState& state = ss.qsa_states[ordinal];
                if (state.kv_mode != 1) { ++ordinal; continue; }
                // Reuse one KV pool only after its last attention reader completes. The next layer's
                // [0, p0) host prefix is immutable throughout this chunk; its new rows are appended later.
                if (gpu::record_event(m.kv_released, cs) != cudaSuccess ||
                    gpu::queue_wait_for_event(m.kv_copy, m.kv_released, 0) != cudaSuccess) {
                    err = "prefill: releasing KV staging pool";
                    return false;
                }
                strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), state.host,
                    core::qsa_kv_format(state), (p0 + s.page_size - 1) / s.page_size, s, m.kv_copy);
                if (cudaPeekAtLastError() != cudaSuccess ||
                    gpu::record_event(m.kv_ready, m.kv_copy) != cudaSuccess) {
                    err = "prefill: enqueueing KV prefetch";
                    return false;
                }
                kv_pending = ordinal;
                ++kv_prefetches;
                break;
            }
            return true;
        };
        if (!kv_prefetch_after(LB, qsa_index)) return false;
        // step 3: this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
        // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
        // `used` event recorded), so the copy stream never waits on an event that is not queued yet
        const strata::kernels::cpu::ExpertLayout& lay0 = strata::kernels::cpu::expert_layout();
        const bool stream_all = m.ring > STAGE && T >= stream_all_min() && m.src != nullptr;
        // the CPU share: this chunk takes the pool if no other stage of a layer split has it now (released at the end
        // of the chunk, after the last layer's CPU thread is joined)
        struct PoolHold {
            bool held = false;
            ~PoolHold() { if (held) g_cpu_pool_busy.store(false, std::memory_order_release); }
        } pool_hold;
        if (cpu_pool_ != nullptr && cpu_share_on() && !stream_all && !pipe_chunked &&
            !g_share_blocked.load(std::memory_order_acquire)) {
            bool expect = false;
            pool_hold.held = g_cpu_pool_busy.compare_exchange_strong(expect, true, std::memory_order_acq_rel);
        }
        // Tells whether this stage computes expert e of layer l without copying it in (it is in the cache)
        auto holds = [&](int64_t l, int32_t e) {
            return m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
        };
        // STRATA_PREFILL_ROUTE_USE (debug): per layer of the chunk, the experts it routes to, those of them the stage
        // lacks, and all it lacks (what a stream of every expert copies); printed when the chunk ends
        static const bool route_use = strata::settings().is_on("prefill-route-use", false);
        std::vector<std::array<int64_t, 3>> use_of(route_use ? (size_t) (LE - LB) : 0);
        auto note_route_use = [&](int64_t l, const int32_t* ids) {
            if (!route_use)
                return;
            std::vector<char> hit((size_t) m.g->n_expert, 0);
            for (int64_t i = 0; i < T * K; ++i)
                if (ids[i] >= 0 && ids[i] < m.g->n_expert)
                    hit[(size_t) ids[i]] = 1;
            std::array<int64_t, 3>& u = use_of[(size_t) (l - LB)];
            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                const bool lacks = !holds(l, e);
                u[0] += hit[(size_t) e];
                u[1] += hit[(size_t) e] && lacks;
                u[2] += lacks;
            }
        };
        struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; };
        std::vector<StreamEntry> seq;
        std::vector<size_t> seq_start;
        size_t issued = 0, consumed = 0;
        if (stream_all) {
            seq_start.assign((size_t) g.n_layers + 1, 0);
            std::vector<Stager::Job> js;
            // STRATA_KVA: a layer that will not run its MoE half must not queue expert transfers either - the
            // transfer plan is where the avoidable cost lives (the research handoff's "expert transfers must be
            // skipped too").  `kva_skips_layer` is the one place the two conditions meet.
            auto kva_skips_layer = [&](int64_t l) {
                return kva_approx && l >= kva_split &&
                       (kva.only == KvaConfig::Only::All ||
                        (kva.only == KvaConfig::Only::Gdn) == !core::is_qsa_layer(g, l));
            };
            for (int64_t l = LB; l < LE; ++l) {
                seq_start[(size_t) l] = seq.size();
                if (kva_skips_layer(l)) continue;   // no transfer for a layer whose MoE half is skipped
                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                    if (holds(l, e))
                        continue;
                    const bool pinned = !m.src->transient(l, e) && m.src->pinned(l, e);   // DMA'd in place
                    const uint8_t* b = pinned ? m.src->blob_stable(l, e) : nullptr;
                    const int job = pinned ? -1 : m.stage_job(js, l, e, (size_t) lay0.blob_bytes(l), false);
                    if (pinned ? !b : job < 0) {
                        err = "prefill: expert source has no blob";
                        return false;
                    }
                    seq.push_back({(int32_t) l, e, b, job});
                }
            }
            for (int64_t l = LE; l <= g.n_layers; ++l)
                seq_start[(size_t) l] = seq.size();
            m.stager->start(std::move(js));
        }
        Stager::Done chunk_stager_done{stream_all ? m.stager.get() : nullptr};
        auto issue_until = [&](size_t limit) {
            limit = std::min(limit, seq.size());
            while (issued < limit) {
                const StreamEntry& en = seq[issued];
                const int sl = (int) (issued % (size_t) m.ring);
                const auto th = Clock::now();
                if (m.upload_to_slot(sl, en.blob, en.job, (size_t) lay0.blob_bytes(en.l)))
                    ++stats_.experts_dma;
                stats_.ms_experts_host += ms_since(th);
                ++stats_.experts_streamed;
                ++issued;
            }
        };
        // D-5: the stream is issued by its own host thread, so the thread launching the layers' kernels never waits
        // behind a host copy of an unpinned blob (that wait left the GPU idle: the 'wait copy' / 'dequant' time of the
        // i-quant prompts).  The same copies in the same order into the same slots, and a slot is refilled only once
        // the compute stream has recorded that it is done with it: the same results.  STRATA_PREFILL_ISSUER=0: inline.
        static const bool issuer_on = strata::settings().is_on("prefill-issuer", true);
        static const int copy_event_every = [] {
            return strata::prefill::copy_event_every_from(
                strata::settings().int_or("prefill-copy-event-every", 1));
        }();
        static const bool copy_wait_dedupe = strata::settings().is_on("prefill-copy-wait-dedupe", false);
        // STRATA_PREFILL_ROUTED_STREAM (routed_stream.hpp; =0 off, =1 on, unset on except on the fused ring): the
        // issuer keeps at most a few copies queued ahead of the link (STRATA_PREFILL_ROUTED_STREAM_DEPTH, default 16),
        // each layer's routing is published once its router has run (host grouping below), and an entry not yet issued
        // that no token of the chunk routes to is dropped.  Routed entries are copied as below, into the same slots:
        // the same bits.  The threaded issuer only, and not with STRATA_PREFILL_COPY_EVENT_EVERY > 1 or
        // STRATA_PREFILL_COPY_WAIT_DEDUPE=1, whose copy records the routed walk does not write
        // (routed_stream::eligible); off, nothing here runs and the loop below is the walk.  A layer on the fused
        // kernels groups on the GPU, so publishing its routing costs a download of its ids.  The default leaves out
        // the fused ring (fused_ring()), though not a fused layer outside it, except where it was measured
        // (fused::skip_default).
        // Declared before the issuer thread, so they outlive it on every return (IssuerJoin joins it first).
        static const int rs_set = strata::settings().tri("prefill-routed-stream");
        const bool rs_want = rs_set >= 0 ? rs_set != 0 : !fused_ring() || fused::skip_default(N, kFF);
        static const int rs_depth = routed_stream::clamp_depth(
            strata::settings().int_or("prefill-routed-stream-depth", routed_stream::kDefaultDepth));
        const bool rs_on = rs_want && routed_stream::eligible(
            stream_all, issuer_on, copy_event_every, copy_wait_dedupe);
        routed_stream::RouteGate rs_gate;
        size_t rs_dropped = 0;
        // per entry: the routed walk copied it (written before a_issued passes it); the fused layers wait on the last
        // one copied of a batch
        std::vector<char> rs_copied(rs_on ? seq.size() : 0, 0);
        if (rs_on) {
            rs_gate.reset(g.n_layers, (int32_t) m.g->n_expert);
            if (static bool said = false; !said) {
                said = true;
                std::fprintf(stderr, "strata: a streamed prompt chunk skips the experts no token routes to (at most "
                                     "%d copies queued ahead of the link; STRATA_PREFILL_ROUTED_STREAM=0 turns it "
                                     "off)\n", rs_depth);
            }
        } else if (rs_set == 1 && stream_all) {
            if (static bool said_off = false; !said_off) {
                said_off = true;
                std::fprintf(stderr, "strata: STRATA_PREFILL_ROUTED_STREAM=1 is not used: %s\n",
                             routed_stream::held_off(issuer_on, copy_event_every, copy_wait_dedupe));
            }
        }
        std::atomic<size_t> a_issued{0}, a_consumed{0};
        std::atomic<bool> a_stop{false};
        double iss_ms = 0;
        int64_t iss_streamed = 0, iss_dma = 0;
        std::thread issuer;
        struct IssuerJoin {
            std::atomic<bool>* stop;
            std::thread* t;
            ~IssuerJoin() { if (t->joinable()) { stop->store(true); t->join(); } }
        } issuer_join{&a_stop, &issuer};
        const bool threaded_issue = stream_all && issuer_on;
        // Opt-in, the threaded issuer only: under WDDM every cudaEventRecord and cross-stream wait is a
        // submission of its own (~80 / ~45 us each on a 6900 XT under Windows 11, ~3 / ~0 us on Linux), and the
        // streamed walk paid one record and one wait per expert although a group gathers after ONE wait on its last
        // copy and is released by ONE event.  STRATA_PREFILL_COPY_EVENT_EVERY=N records the copied event every N-th
        // entry (and before the issuer waits, and on the last), and the consumer waits on the first recorded entry at or
        // after the one it needs (the copy stream is in order).  STRATA_PREFILL_COPY_WAIT_DEDUPE=1 skips the copy
        // stream's wait on a slot's release event when the previous slot was released by the same event (one flush).
        // The same copies into the same slots: the same bytes.
        const bool sparse_copied = threaded_issue && copy_event_every > 1;
        if (threaded_issue && (sparse_copied || copy_wait_dedupe)) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "strata: prompt copies: a copied event every %d streamed experts "
                                     "(STRATA_PREFILL_COPY_EVENT_EVERY), %s (STRATA_PREFILL_COPY_WAIT_DEDUPE)\n",
                             copy_event_every, copy_wait_dedupe ? "one wait per release event" : "a wait per slot");
            }
        }
        std::vector<std::atomic<int64_t>> rec_of(sparse_copied ? (size_t) m.ring : 0);   // the entry a slot's event marks
        for (auto& r : rec_of) r.store(-1, std::memory_order_relaxed);
        std::atomic<size_t> a_rec{0};   // 1 + the last entry whose copied event is recorded
        int64_t iss_waits = 0, iss_dedup = 0;
        if (threaded_issue) {
            issuer = std::thread([&] {
                strata::platform::name_this_thread("strata-issue");
                strata::aux_cpus::pin_current_thread();
                const core::OnDevice od(m.device);
                if (rs_on) {
                    auto ops = routed_stream::make_ops(
                        [&] { return a_consumed.load(std::memory_order_acquire); },
                        [&] { return a_stop.load(std::memory_order_acquire); },
                        [&](int sl) { return gpu::query_event(m.copied[sl]) != cudaErrorNotReady; },
                        [](const StreamEntry& en) { return en.job < 0; },
                        [&](size_t idx, int sl) {
                            const StreamEntry& en = seq[idx];
                            rs_copied[idx] = 1;
                            const auto th = Clock::now();
                            if (m.upload_to_slot(sl, en.blob, en.job, (size_t) lay0.blob_bytes(en.l)))
                                ++iss_dma;
                            iss_ms += ms_since(th);
                            ++iss_streamed;
                        },
                        [] { std::this_thread::yield(); });
                    rs_dropped = routed_stream::issue_walk(seq, (size_t) m.ring, rs_depth, rs_gate, a_issued, ops).dropped;
                    return;
                }
                int64_t last_rec = -1;   // sparse_copied: the last entry whose copied event is recorded
                int prev_rel = -1;       // dedupe: the release event the copy stream waited on for the previous entry
                auto record = [&](size_t i) {
                    gpu::record_event(m.copied[i % (size_t) m.ring], m.copy);
                    rec_of[i % (size_t) m.ring].store((int64_t) i, std::memory_order_release);
                    a_rec.store(i + 1, std::memory_order_release);
                    last_rec = (int64_t) i;
                };
                // before the issuer waits: what it issued is covered, so no consumer waits on an entry with no event
                auto cover = [&](size_t idx) { if (sparse_copied && idx > 0 && last_rec < (int64_t) idx - 1) record(idx - 1); };
                for (size_t idx = 0; idx < seq.size(); ++idx) {
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        cover(idx);
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                    const StreamEntry& en = seq[idx];
                    const int sl = (int) (idx % (size_t) m.ring);
                    const auto th = Clock::now();
                    if (m.stage_live[sl]) {
                        // Both this slot and the previous one must have been released in THIS walk (idx - 1 >= ring: the
                        // previous slot's event of an earlier walk could be re-recorded by this walk's first flush), and
                        // the ring must be longer than one MMQ group (a flush of a whole ring would re-record the event
                        // after the previous slot's wait).  Then the same event means the same flush, and the wait for
                        // the previous slot already covers this one.
                        const int rel = m.used_of[sl];
                        if (copy_wait_dedupe && strata::prefill::copy_wait_dedupe_ok(idx, m.ring, MMQ_GROUP, rel, prev_rel)) {
                            ++iss_dedup;
                        } else {
                            gpu::queue_wait_for_event(m.copy, m.used[rel], 0);
                            ++iss_waits;
                        }
                        prev_rel = rel;
                    } else {
                        prev_rel = -1;
                    }
                    if (en.job >= 0)
                        cover(idx);   // the stager may make the issuer wait
                    if (m.upload_expert(sl, en.blob, en.job, (size_t) lay0.blob_bytes(en.l)))
                        ++iss_dma;
                    if (!sparse_copied) gpu::record_event(m.copied[sl], m.copy);
                    else if (strata::prefill::copy_event_due(idx, seq.size(), copy_event_every)) record(idx);
                    m.stage_live[sl] = true;
                    iss_ms += ms_since(th);
                    ++iss_streamed;
                    a_issued.store(idx + 1, std::memory_order_release);
                }
            });
        } else if (stream_all) {
            issue_until((size_t) m.ring);   // layer 0's first experts, behind the embedding and the PLE
        }
        // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
        auto wait_issued = [&](size_t k) {
            if (!threaded_issue) return;
            while (a_issued.load(std::memory_order_acquire) <= k) std::this_thread::yield();
        };
        // the compute stream waits for entry k's copy: on its slot's event (`slot`, as before this switch existed), or
        // (sparse_copied) on the first recorded entry at or after it.  That event's slot cannot be re-recorded before k
        // is given back (the issuer stays a ring ahead).
        auto wait_copied = [&](size_t k, size_t slot) {
            if (!sparse_copied) {
                gpu::queue_wait_for_event(m.cs, m.copied[slot], 0);
                return;
            }
            while (a_rec.load(std::memory_order_acquire) <= k) std::this_thread::yield();
            const size_t hi = a_rec.load(std::memory_order_acquire);
            // (hi - 1 is always recorded, so the last entry is only the fallback that covers k all the same)
            const size_t r = strata::prefill::copy_event_entry(k, hi, [&](size_t e) {
                return rec_of[e % (size_t) m.ring].load(std::memory_order_acquire) == (int64_t) e;
            });
            gpu::queue_wait_for_event(m.cs, m.copied[r % (size_t) m.ring], 0);
        };
        auto give_back = [&](size_t upto) {
            if (threaded_issue) a_consumed.store(upto, std::memory_order_release);
            else issue_until(upto + (size_t) m.ring);
        };
        host_setup_ms += ms_since(tsetup);
        bool normed = false;   // F-2: the previous half's write already normed R for this half (grs, xn16)
        // #579 #613 (opt-in diagnosis, STRATA_PF_STEP_SYNC=1): the compute and copy streams are waited for after each
        // step named below, a step that took over 250 ms is logged, and a stall's report names the step it is in.
        // Slower (a sync per step); the bytes are the same.
        static const bool step_sync = strata::settings().is_on("pf-step-sync", false);
        auto pf_step = [&](const char* what, int64_t layer) {
            if (!step_sync) return;
            core::progress_at(what, layer, p0);
            const auto ts = Clock::now();
            const cudaError_t a = gpu::synchronize_stream(m.cs), b = gpu::synchronize_stream(m.copy);
            const double ms = ms_since(ts);
            if (ms > 250.0 || a != cudaSuccess || b != cudaSuccess)
                std::fprintf(stderr, "strata pf-step: chunk from token %lld, layer %lld: %s took %.0f ms (%s / %s)\n",
                             (long long) p0, (long long) layer, what, ms, cudaGetErrorString(a), cudaGetErrorString(b));
        };
        for (int64_t l = LB; l < LE; ++l) {
            core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
            if (l > LB) pf_step("reading the prompt (batched, step sync): the experts and the rest of layer", l - 1);
            core::progress_at("reading the prompt (batched): layer", l, p0);   // #251: a stall names layer and chunk
            const core::LayerView v(*m.wt, l);
            // STRATA_KVA: `kva_layer` means this layer's output has no consumer left for this chunk, so only its
            // state advances; `kva_subst` means the block input itself is replayed from a capture (oracle mode).
            const bool kva_layer = kva_approx && l >= kva_split &&
                                   (kva.only == KvaConfig::Only::All ||
                                    (kva.only == KvaConfig::Only::Gdn) == !core::is_qsa_layer(g, l));
            // STRATA_KVA_SKIP=moe: the layer's attention half (GDN or QSA, outputs included) runs in full and only the MoE
            // half is skipped; `kva_state_only` is the default form, where only the state advances
            const bool kva_moe_only = kva_layer && kva.skip == KvaConfig::Skip::Moe;
            const bool kva_state_only = kva_layer && !kva_moe_only;
            const bool kva_subst = kva_layer && kva.mode == KvaConfig::Mode::Oracle;
            const bool kva_cap_layer = kva.capture && LB == 0 && (LE < 0 || LE == g.n_layers) && l >= kva_split;
            if (l == std::max<int64_t>(LB, 1)) {   // the PLE rows, read from layer 1 on (a wait for the SSD read of the first chunk lands on "ple")
                pt.mark(kPfPle, cs);
                if (!ple_land()) return false;
            }
            // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
            if (l == 1 && ple_on && ple_batch) {
                // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
                // projections as GEMMs (a token at a time they re-read ~52 MB of BF16 key per token on the IQ
                // files), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                const strata::kernels::PleWeights& pw = ss.ple.w;
                const int64_t HD = g.hc_dim();
                const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (bf16x2(m.f16_io) ? 4 : 2) + 4096;
                const int64_t SB = std::min<int64_t>(T, (int64_t) (m.region_bytes / per_token));
                for (int64_t s0 = 0; s0 < T; s0 += SB) {
                    const int64_t nb = std::min(SB, T - s0);
                    uint8_t* q = m.region;
                    auto carve_f = [&](size_t n) { float* p = (float*) q; q += (n * 4 + 255) & ~(size_t) 255; return p; };
                    float* key = carve_f((size_t) nb * HD);
                    float* qn = carve_f((size_t) nb * HD);
                    float* gated = carve_f((size_t) nb * HD);
                    float* val = carve_f((size_t) nb * N);
                    float* gate = carve_f((size_t) nb * 4);
                    uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
                    uint16_t* e16_lo = bf16x2(m.f16_io) ? (uint16_t*) carve_f((size_t) nb * N / 2) : nullptr;
                    const float* emb = m.ple_emb + s0 * N;
                    if (pw.key_bf16 != nullptr) {
                        to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                        m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                        if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, N, 0, 1.0f);
                    } else {
                        to_f16(emb, e16, nb * N, m.cs);
                        m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                        to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                    }
                    m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
                    if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb, N, N, 0, 1.0f);
                    try {
                        strata::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ss.ple.hist, pw, qn, gated,
                                                                  gate, (int) nb, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                }
                stats_.ms_ple += ms_since(tp);
            } else if (l == 1 && ple_on) {
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                for (int64_t t = 0; t < T; ++t) {
                    strata::kernels::PleOut po;
                    po.normalized = m.ple_norm;
                    po.result = m.R + t * D;
                    try {
                        strata::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ss.ple.hist, ss.ple.w, po,
                                                   ss.ple.scratch, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    strata::kernels::ple_history_advance(ss.ple.hist, m.ple_norm, m.cs);
                }
                stats_.ms_ple += ms_since(tp);
            }
            // STRATA_KVA: the capture and the oracle hook the residual ENTERING the layer - the vector a projector
            // has to produce for it.  A capture run is an ordinary full read; the oracle replaces the input.
            if (kva_cap_layer && !kva_capture.write(l, m.R, T, p0, D, cs)) { err = kva_capture.err; return false; }
            if (kva_subst) {
                if (!kva_oracle.read(l, m.R, T, p0, D, cs)) { err = kva_oracle.err; return false; }
                normed = false;   // the previous half's norm of R is stale once the input is replaced
            }
            for (int half = 0; half < 2; ++half) {
                if (kva_moe_only && half == 1) {
                    // KVA moe-skip: the attention half wrote its output into R; this layer's MoE half has no consumer
                    // left for an approximated chunk, so it (and its expert transfers) is skipped.  R is not normed for
                    // it (the write after the attention half normed it with this layer's FFN weights).
                    normed = false;
                    consumed = std::max(consumed, seq_start[(size_t) l + 1]);
                    give_back(consumed);
                    break;
                }
                // ---- the hyper-connection read of this half
                const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                  su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                      *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                if (!wn || !wd || !wu || !wi) return false;
                // STRATA_HC_Q8 without a bf16 copy: this path's GEMMs read bf16, so the matrices are dequantized per half
                core::WeightRef wd_q8, wu_q8;
                if (!wd->data && wd->hc_q8 && !wu->data && wu->hc_q8) {
                    wd_q8 = *wd; wu_q8 = *wu;
                    wd_q8.data = core::NativeDense::hc_bf16_view(*wd, m.cs, 0, 0);
                    wu_q8.data = core::NativeDense::hc_bf16_view(*wu, m.cs, 1, 0);
                    if (!wd_q8.data || !wu_q8.data) { err = "prefill: the Q8_0 hyper-connection projections could not be dequantized"; return false; }
                    wd = &wd_q8; wu = &wu_q8;
                }
                pt.mark(kPfHc, cs);
                // the xn16 token stride of this chunk (the writers of both halves and of the fused write-backs use it)
                const int64_t ldx = hc_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) && !gr_unfused() &&
                                            !m.xn16_lo ? D + XN_PAD : D;
                const bool xf16 = m.xn_f16 && !m.xn16_lo && ldx == D;   // xn16 holds FP16 (its writers and readers below)
                if (gr_unfused()) gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, m.cs, m.xn16_lo, xf16);
                else if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                normed = false;
                pt.mark(kPfHcDown, cs);   // STRATA_PREFILL_TIMING: the hyper-connection read's parts on their own lines (norm stays on "hc read")
                bool hcd = false;
                bool hdown = false;
                if (wd->q8_scale == nullptr && ldx != D && !pf_hcdown()) {   // not with STRATA_HC_REQ8's int8 rows   // STRATA_HCD_EXACT: the exact-order down kernel when hipBLASLt would take 1176 / 1177
                    hdown = wd->kind == core::WeightKind::Bf16InF32 && wd->data && wd->ne0 == D && wd->ne1 == LR &&
                            m.gemm.bf16_hcd_exact(m.xn16, ldx, (const uint16_t*) wd->data, m.lo, T, LR, D);
                } else if (wd->q8_scale == nullptr && ldx != D) {
                    if (wd->kind != core::WeightKind::Bf16InF32 || !wd->data || wd->ne0 != D || wd->ne1 != LR ||
                        wi->kind != core::WeightKind::Bf16InF32 || !wi->data || wi->ne0 != D || wi->ne1 != HC ||
                        !strata_pf_hcdown_bf16(m.xn16, ldx, (const uint16_t*) wd->data, (const uint16_t*) wi->data, LR,
                                               HC, m.lo, m.inj, T, D, m.cs)) {
                        err = "prefill: STRATA_PF_HCDOWN could not run the hyper-connection projections";
                        return false;
                    }
                    hcd = true;
                }
                if (!hcd && !hdown && !bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                gr_silu(m.lo, m.lo16, T, m.cs, m.lo16_lo);
                pt.mark(kPfHcUp, cs);
                bool upmixed = false;
                if (wu->q8_scale == nullptr && hc_upmix() && T >= std::max(pf_switch_min_t(), hc_upmix_min_t()) && !gr_unfused() && !m.lo16_lo && !m.mixed_bf_lo &&
                    wu->kind == core::WeightKind::Bf16InF32 && wu->data && wu->ne0 == LR && wu->ne1 == D) {
                    static int checks = strata::settings().int_or("hc-upmix-check", 0);
                    if (checks > 0) {   // the default pair first, kept for the comparison
                        --checks;
                        if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err)) return false;
                        gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h);
                        std::vector<float> ref((size_t) T * N), got((size_t) T * N);
                        gpu::copy_async(ref.data(), m.mixed, ref.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
                        gpu::copy_async(got.data(), m.mixed, got.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        gpu::synchronize_stream(m.cs);
                        double e2 = 0, r2 = 0, emax = 0;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            const double dd = (double) got[i] - ref[i];
                            e2 += dd * dd; r2 += (double) ref[i] * ref[i]; emax = std::max(emax, std::fabs(dd));
                        }
                        std::fprintf(stderr, "strata: STRATA_HC_UPMIX_CHECK layer %lld half %d T %lld: mixed rel RMS %.3e, "
                                     "max |diff| %.3e (%s)\n", (long long) l, half, (long long) T,
                                     std::sqrt(e2 / std::max(r2, 1e-30)), emax, upmixed ? "upmix" : "upmix refused");
                    } else {
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
                    }
                }
                if (!upmixed && !bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo, 0, m.cs)) return false;
                pt.mark(kPfHcInj, cs);
                if (!hcd && !bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                pt.mark(kPfHcMix, cs);
                if (upmixed) {
                } else if (gr_unfused()) {
                    gr_mix(m.xn, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h, m.mixed_bf_lo);
                } else {
                    gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h,
                             m.mixed_bf_lo);
                }

                if (wd_q8.data) {   // the HC GEMMs that read the scratch are enqueued: the next user waits for them
                    core::NativeDense::hc_bf16_release(m.cs, 0, 0);
                    core::NativeDense::hc_bf16_release(m.cs, 1, 0);
                }
                if (half == 0 && !core::is_qsa_layer(g, l)) {
                    // ======================= GDN =======================
                    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                          *wsa = need(v, "ssm_a", err);
                    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                    pt.mark(kPfGdn, cs);
                    float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
                    // KVA: the gate projection feeds only the output normalization, which a state-only layer skips
                    // (STRATA_KVA_GDN_NORM=1 keeps the full recurrence as the A/B control for the state-only one)
                    static const bool kva_gdn_norm = strata::settings().is_on("kva-gdn-norm", false);
                    if ((!kva_state_only || kva_gdn_norm) &&
                        !native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err)) return false;
                    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                    pt.mark(kPfGdnConv, cs);   // "gdn" is the projections in; the rest on their own lines
                    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
                    const int64_t ld_y = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    bool fused_gdn = false;
#if defined(STRATA_USE_HIP)
                    // gfx12, STRATA_GDN_CHUNKED=1: conv and recurrence together, the conv output as FP16 (their time then shows in "gdn conv+gates")
                    if (!kva_state_only)
                        fused_gdn = gdn_conv_recurrence_fused(conv, m.qkv, (const float*) wc->data, m.hbuf, state, m.gate, m.beta, m.z,
                                                              (const float*) wnm->data, EPS, EPS, m.y, m.y_h, T, m.cs, ld_y);
#endif
                    if (!fused_gdn) gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, m.cs);
                    pt.mark(kPfGdnRec, cs);
                    if (fused_gdn) {
                    } else if (kva_state_only && !kva_gdn_norm)   // KVA: the recurrence without the output normalization
                        gdn_recurrence_state_only(state, m.hbuf, m.gate, m.beta, m.y, T, m.cs);
                    else
                        gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, m.cs,
                                       ld_y);
                    pt.mark(kPfGdnOut, cs);
                    if (!kva_state_only)   // KVA: the out projection feeds only the residual write and the MoE half
                        if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err, 0, ld_y)) return false;
                    ++gdn_index;
                    if (kva_state_only) {
                        // the layer consumed no expert: its stream entries must still be released, or the issuer
                        // thread fills the ring and the next fully computed layer waits for a copy that never comes
                        consumed = std::max(consumed, seq_start[(size_t) l + 1]);
                        give_back(consumed);
                        break;   // state advanced: no gated residual write, no MoE half of this layer
                    }
                } else if (half == 0) {
                    // ======================= QSA =======================
                    const core::QsaState& st = ss.qsa_states[qsa_index];
                    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                          *wik = need(v, "indexer.k_proj.weight", err),
                                          *wiq = need(v, "indexer.q_proj.weight", err),
                                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                          *wiqn = need(v, "indexer.q_norm.weight", err),
                                          *wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                    pt.mark(kPfQsa, cs);
                    if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T, v.name("attn_k.weight"), err)) return false;
                    if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T, v.name("attn_v.weight"), err)) return false;
                    // KVA: the query projections have no consumer when only the KV/indexer state advances
                    if (!kva_state_only && !native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, v.name("attn_q.weight"), err)) return false;
                    pt.mark(kPfQsaIdxG, cs);   // STRATA_PREFILL_TIMING: "qsa proj" is the k, v and q projections
                    if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    if (!kva_state_only && !bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    pt.mark(kPfQsaPrep, cs);
                    if (qsa_fuse_nr()) {
                        rms_rope_rows(m.Kc, kKvW, kHeadDim, m.Kc, kKvW, (const float*) wkn->data, T, kNKv, kHeadDim, EPS, p0, strata::kernels::rope_scaling(), m.cs);
                    } else {
                        rms_rows(m.Kc, (const float*) wkn->data, T * 2, 256, 256, EPS, m.cs);
                        rope(m.Kc, T, kNKv, kHeadDim, kKvW, p0, strata::kernels::rope_scaling(), m.cs);
                    }
                    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
                    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
                    const bool staged = st.kv_mode == 1;
                    if (staged) {
                        pt.mark(kPfKvStage, cs);
                        if (kv_pending == qsa_index) {
                            if (gpu::queue_wait_for_event(cs, m.kv_ready, 0) != cudaSuccess) {
                                err = "prefill: waiting for KV prefetch";
                                return false;
                            }
                            kv_pending = -1;
                        } else strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                                            core::qsa_kv_format(st),
                                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
                        pt.mark(kPfQsa, cs);
                        pf_step("reading the prompt (batched, step sync): the K/V staged from RAM at layer", l);
                    }
                    // #579 #613 (HIP, opt-in A/B, STRATA_KV_HOST_DMA=1): the append writes the staging pool and the
                    // resident slots only, and one DMA copies the chunk's blocks from the staging pool to the host copy
                    // - no kernel writes host memory over PCIe.  The bytes every reader sees are the same (the staged
                    // first block is complete; past the chunk's last cell nothing is read until a later append writes
                    // it).  CUDA: never.
#if defined(STRATA_USE_HIP)
                    static const bool kv_host_dma = strata::settings().is_on("kv-host-dma", false);
#else
                    constexpr bool kv_host_dma = false;
#endif
                    const bool host_by_dma = staged && kv_host_dma;
                    const strata::kernels::KvHostPools* host_w = host_by_dma ? nullptr : &st.host;
                    if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
                        // streamed: each half writes its part of the host copy and of the staging pool
                        strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                                           hv = strata::kernels::kv_hybrid_v_half(st.host),
                                                           sk = strata::kernels::kv_hybrid_k_half(m.stage),
                                                           sv = strata::kernels::kv_hybrid_v_half(m.stage);
                        const bool mirror = st.host.present();
                        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, mirror ? &hk : nullptr,
                                  staged ? &sk : nullptr, st.units);
                        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                                      mirror ? &hv : nullptr, staged ? &sv : nullptr, st.units);
                    } else {
                        if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
                            strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
                            strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        }
                        if (st.kv_q4)
                            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                                          host_w, staged ? &m.stage : nullptr, st.units);
                        else
                            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                                      host_w, staged ? &m.stage : nullptr, st.units);
                        if (host_by_dma)
                            strata::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table), st.host,
                                                                core::qsa_kv_format(st), p0 / s.page_size,
                                                                (p0 + T + s.page_size - 1) / s.page_size, s, m.cs);
                    }
                    if (staged) pf_step("reading the prompt (batched, step sync): the K/V append at layer", l);
                    if (qsa_fuse_nr()) {
                        rms_rope_rows(m.Qf, kNHead * 2 * kHeadDim, 2 * kHeadDim, m.q, kQW, (const float*) wqn->data, T, kNHead, kHeadDim, EPS, p0, strata::kernels::rope_scaling(), m.cs);
                    } else {
                        split_q(m.Qf, m.q, T, m.cs);
                        rms_rows(m.q, (const float*) wqn->data, T * kNHead, kHeadDim, kHeadDim, EPS, m.cs);
                        rope(m.q, T, kNHead, kHeadDim, kQW, p0, strata::kernels::rope_scaling(), m.cs);
                    }
                    if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(m.q, T * kNHead, m.cs);
                    if (qsa_fuse_nr()) {
                        rms_rope_rows(m.q_idx, kIdxQW, kIdxK, m.q_idx, kIdxQW, (const float*) wiqn->data, T, kIdxQHeads, kIdxK, EPS, p0, strata::kernels::rope_scaling(), m.cs);
                    } else {
                        rms_rows(m.q_idx, (const float*) wiqn->data, T * 4, 128, 128, EPS, m.cs);
                        rope(m.q_idx, T, kIdxQHeads, kIdxK, kIdxQW, p0, strata::kernels::rope_scaling(), m.cs);
                    }
                    // the indexer appends, token by token; then scores + selection for many queries at once:
                    // a query reads completed blocks (final once completed) and `dead` for its own tail block
                    const strata::kernels::QsaIndexerBuffers ib = core::qsa_indexer_buffers(st);
                    pt.mark(kPfQsaIdx, cs);
                    // C-2: the chunk's appends in three launches instead of one per token (the same end state:
                    // the queries below read it only after the whole chunk is appended). STRATA_INDEXER_PER_TOKEN=1: the old
                    try {
                        static const bool per_token = strata::settings().is_on("indexer-per-token", false);
                        if (!per_token) {
                            strata::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                                             EPS, ib, s, st.max_cells,
                                                                             strata::kernels::rope_scaling(), m.cs);
                        }
                        for (int64_t t = 0; per_token && t < T; ++t) {
                            const int32_t* step_t = m.steps_dev + t * strata::kernels::kStepCount;
                            strata::kernels::native_qsa_indexer_append(m.idx_raw + t * 128, step_t + strata::kernels::kStepPos, 0,
                                                                       (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                                       strata::kernels::rope_scaling(), m.cs);
                        }
                    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                    // KVA: the KV pages and the indexer's keys/pool are complete for this chunk.  Nothing that
                    // reads them (query side, selection, attention, output projection, the MoE half) has a
                    // consumer left, so the layer ends here.
                    if (kva_state_only) {
                        ++qsa_index;
                        if (!kv_prefetch_after(l + 1, qsa_index)) return false;
                        // no expert is consumed here: release the stream entries so the issuer cannot stall
                        consumed = std::max(consumed, seq_start[(size_t) l + 1]);
                        give_back(consumed);
                        break;
                    }
                    pt.mark(kPfQsaSel, cs);
                    // STRATA_SELECT_TWO_PASS=1 (qsa_two_pass.hpp): the tensor-core scorer's calls whose last query has
                    // STRATA_SELECT_TWO_PASS_MIN blocks or more score every block in single-pass TF32 and again in 3xTF32
                    // only where the error bound reaches the cut-off; qsa_block_topk below returns the same cells.  Its
                    // scratch is m.attn, which the attention below writes and nothing reads before; the key norms are
                    // this layer's and chunk's (the indexer appends above are complete)
                    static const bool tp_on = strata::kernels::qsa_two_pass_on();
                    static const bool tp_check = tp_on && strata::kernels::qsa_two_pass_check_on();
                    static const int64_t tp_min = strata::kernels::qsa_two_pass_min_blocks();
                    const uint64_t tp_bytes = (uint64_t) m.T * ZV * sizeof(float);
                    const int64_t tp_nbid = T > 0 ? (int64_t) m.steps_host[(size_t) ((T - 1) * strata::kernels::kStepCount +
                                                                                    strata::kernels::kStepNBid)] : 0;
                    const bool tp_ok = tp_on && tp_nbid + 1 >= tp_min &&
                                       strata::kernels::qsa_two_pass_keys(st.idx_pooled, tp_nbid, m.sel_batch, m.max_blocks,
                                                                          m.attn, tp_bytes, m.cs, st.units);
                    for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                        const int64_t nb = std::min(m.sel_batch, T - t0);
                        const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                        // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
                        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                                strata::kernels::kStepNBid)] + 1;
                        // the scores on tensor cores (3xTF32: FP32-level, not bitwise), below sm_80 the FP32 tiled kernel with STRATA_SELECT_SIMT=1;
                        // STRATA_SELECT_OLD=1: the warp kernel
                        static const bool old_sel = strata::settings().is_on("select-old", false);
                        bool tp_call = false;
                        tp_call = tp_ok && !old_sel && active >= tp_min &&
                                  strata::kernels::qsa_block_scores_two_pass(st.idx_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW,
                                                                             steps0, nb, m.sel_batch, m.max_blocks, s,
                                                                             m.sel_scores, m.attn, tp_bytes, m.cs, active,
                                                                             st.units);
                        if (!tp_call && (old_sel || !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW,
                                                                             steps0, nb, m.max_blocks, s, m.sel_scores,
                                                                             m.cs, active, st.units)))
                            strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs, active, st.units);
                        strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                        m.sel_ids + t0 * m.cap, m.cs, active);
                        // STRATA_SELECT_TWO_PASS_CHECK=1 (diagnostic, one GPU): today's scores and ids for the same
                        // queries, compared with the two-pass ones (counts at the prompt's end).  Their buffers are the
                        // rest of m.attn past the two-pass scratch when it is large enough (the attention below writes
                        // m.attn after the comparison), else buffers of their own
                        if (tp_call && tp_check) {
                            static float* own_sc = nullptr;
                            static int32_t* own_ids = nullptr;
                            static size_t own_sc_n = 0, own_ids_n = 0;
                            const size_t want_sc = (size_t) m.sel_batch * (size_t) m.max_blocks, want_ids = (size_t) m.sel_batch * (size_t) m.cap;
                            const uint64_t at = (strata::kernels::qsa_two_pass_scratch_bytes(m.sel_batch, m.max_blocks) + 255u) & ~uint64_t(255u);
                            const uint64_t at_ids = at + (((uint64_t) want_sc * 4u + 255u) & ~uint64_t(255u));
                            float* ref_sc = nullptr;
                            int32_t* ref_ids = nullptr;
                            if (at_ids + (uint64_t) want_ids * 4u <= tp_bytes) {
                                ref_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(m.attn) + at);
                                ref_ids = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(m.attn) + at_ids);
                            } else {
                                if (want_sc > own_sc_n || want_ids > own_ids_n) {
                                    gpu::synchronize_stream(m.cs);
                                    strata::core::release_device(own_sc);
                                    strata::core::release_device(own_ids);
                                    own_sc = nullptr;
                                    own_ids = nullptr;
                                    own_sc_n = own_ids_n = 0;
                                    if (strata::core::allocate_device((void**) &own_sc, want_sc * 4,
                                            {"other", "Device allocations", "Prompt processing"}) != cudaSuccess ||
                                        strata::core::allocate_device((void**) &own_ids, want_ids * 4,
                                            {"other", "Device allocations", "Prompt processing"}) != cudaSuccess) {
                                        err = "STRATA_SELECT_TWO_PASS_CHECK: no room for its buffers";
                                        return false;
                                    }
                                    own_sc_n = want_sc;
                                    own_ids_n = want_ids;
                                }
                                ref_sc = own_sc;
                                ref_ids = own_ids;
                            }
                            if (!strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW, steps0, nb,
                                                                      m.max_blocks, s, ref_sc, m.cs, active)) {
                                err = "STRATA_SELECT_TWO_PASS_CHECK: the tensor-core scorer did not run";
                                return false;
                            }
                            strata::kernels::qsa_block_topk(ref_sc, steps0, nb, m.max_blocks, m.cap, s, ref_ids, m.cs, active);
                            strata::kernels::qsa_two_pass_check(m.sel_scores, m.sel_ids + t0 * m.cap, ref_sc, ref_ids, steps0, nb,
                                                                m.sel_batch, m.max_blocks, m.cap, m.attn, m.cs);
                        }
                    }
                    // STRATA_SEL_OVERLAP (debug, D-1's question): how much do neighbouring queries' selections share?
                    // Per tile of 16 queries: the union of their selected cells against the sum of their widths.
                    if (static const bool ovl = strata::settings().is_on("sel-overlap", false); ovl &&
                        qsa_index == 0) {
                        std::vector<int32_t> ids((size_t) (T * m.cap));
                        gpu::copy_async(ids.data(), m.sel_ids, ids.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        gpu::synchronize_stream(m.cs);
                        double sum_w = 0, sum_u = 0;
                        for (int64_t t0 = 0; t0 + 16 <= T; t0 += 16) {
                            std::vector<int32_t> u;
                            for (int64_t t = t0; t < t0 + 16; ++t) {
                                const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                                sum_w += (double) w;
                                u.insert(u.end(), ids.begin() + t * m.cap, ids.begin() + t * m.cap + w);
                            }
                            std::sort(u.begin(), u.end());
                            sum_u += (double) (std::unique(u.begin(), u.end()) - u.begin());
                        }
                        std::fprintf(stderr, "strata prefill: selection overlap at %lld: 16-query tiles read %.1f%% of the "
                                             "cells one query at a time does\n", (long long) p0, sum_w > 0 ? 100.0 * sum_u / sum_w : 0.0);
                    }
                    // STRATA_IDX_FP16_CHECK: would FP16 pooled indexer keys select the same cells? (the KV-streaming
                    // design's last question). Every query is selected again from the pooled keys and `dead` rounded
                    // to fp16 (exactly what an fp16 store reads back); the agreement with the fp32 selection is
                    // printed cumulatively after each chunk's last QSA layer. Debug: syncs per layer.
                    if (static const bool f16chk = strata::settings().is_on("idx-fp16-check", false); f16chk) {
                        static float *pooled16 = nullptr, *dead16 = nullptr;
                        static int32_t* ids16 = nullptr;
                        static double shared = 0, cells = 0;
                        static long long queries = 0, same = 0, sel_queries = 0;
                        const int64_t rows = st.idx_pooled_rows;
                        if (pooled16 == nullptr &&
                            (strata::core::allocate_device((void**) &pooled16, (size_t) rows * s.idx_dim * 4,
                                {"other", "Device allocations", "Prompt processing"}) != cudaSuccess ||
                             strata::core::allocate_device((void**) &dead16, (size_t) s.idx_dim * 4,
                                 {"other", "Device allocations", "Prompt processing"}) != cudaSuccess ||
                             strata::core::allocate_device((void**) &ids16, (size_t) (m.T * m.cap) * 4,
                                 {"other", "Device allocations", "Prompt processing"}) != cudaSuccess)) {
                            err = "STRATA_IDX_FP16_CHECK: no room for its buffers";
                            return false;
                        }
                        round_f16(st.idx_pooled, pooled16, rows * s.idx_dim, m.cs);
                        round_f16(st.idx_dead, dead16, s.idx_dim, m.cs);
                        for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                            const int64_t nb = std::min(m.sel_batch, T - t0);
                            const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                            strata::kernels::qsa_block_scores(pooled16, dead16, m.q_idx + t0 * kIdxQW, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs);
                            strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                            ids16 + t0 * m.cap, m.cs);
                        }
                        std::vector<int32_t> a((size_t) (T * m.cap)), b((size_t) (T * m.cap));
                        gpu::copy_async(a.data(), m.sel_ids, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        gpu::copy_async(b.data(), ids16, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        gpu::synchronize_stream(m.cs);
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                            const int32_t *x = a.data() + t * m.cap, *y = b.data() + t * m.cap;
                            int64_t i = 0, j = 0, c = 0;
                            while (i < w && j < w) {
                                if (x[i] == y[j]) { ++c; ++i; ++j; } else if (x[i] < y[j]) ++i; else ++j;
                            }
                            ++queries;
                            same += c == w;
                            if (p0 + t + 1 > m.cap) { ++sel_queries; shared += (double) c; cells += (double) w; }
                        }
                        if (qsa_index + 1 == g.n_qsa_layers())
                            std::fprintf(stderr, "strata prefill: FP16 indexer keys: %lld of %lld selections identical; "
                                                 "where the selection is sparse, %.4f%% of cells shared (%lld queries)\n",
                                         same, queries, cells > 0 ? 100.0 * shared / cells : 100.0, sel_queries);
                    }
                    // STRATA_QSA_DUMP=<file>: append every QSA layer's selected cells for the prompt's last
                    // STRATA_QSA_DUMP_LAST (4096) positions - records of int32 {qsa layer, pos0, T, cap} + T*cap cells,
                    // for tools/qsa_locality.py (how local the sparse attention's reads are: the KV-streaming question).
                    // STRATA_QSA_DUMP_LAYER=i: QSA layer i only; STRATA_QSA_DUMP_STEPS=1: each record then ends with the
                    // T * kStepCount steps too (tests/cuda/pa_bench.cpp replays such a record)
                    if (static const char* dump = strata::settings().text("qsa-dump"); dump != nullptr) {
                        static const long long last = strata::settings().i64_or("qsa-dump-last", 4096);
                        static const int only = strata::settings().int_or("qsa-dump-layer", -1);
                        if (p0 + T > pos0 + n - last && (only < 0 || only == (int) qsa_index)) {
                            std::vector<int32_t> h((size_t) (T * m.cap));
                            gpu::copy_async(h.data(), m.sel_ids, h.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                            gpu::synchronize_stream(m.cs);
                            if (std::FILE* f = std::fopen(dump, "ab")) {
                                const int32_t hdr[4] = {(int32_t) qsa_index, (int32_t) p0, (int32_t) T, (int32_t) m.cap};
                                std::fwrite(hdr, 4, 4, f);
                                std::fwrite(h.data(), 4, h.size(), f);
                                if (strata::settings().is_on("qsa-dump-steps", false)) {
                                    std::vector<int32_t> sv((size_t) (T * strata::kernels::kStepCount));
                                    gpu::copy(sv.data(), m.steps_dev, sv.size() * 4, cudaMemcpyDeviceToHost);
                                    std::fwrite(sv.data(), 4, sv.size(), f);
                                }
                                std::fclose(f);
                            }
                        }
                    }
                    const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table)
                                                                       : core::qsa_attn_pools(st);
                    pt.mark(kPfQsaAttn, cs);
                    // perf-review D-1: the whole chunk on tensor cores, one block per (query, KV head), FP32-level
                    // accuracy but not bitwise (qsa_prompt_attn.hpp). Q4_0 KV, or STRATA_PROMPT_ATTN_OLD=1: the
                    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
                    // V dequantized from its q4_0 blocks to fp16 at gather)
                    static const bool old_attn = strata::settings().is_on("prompt-attn-old", false);
                    const int64_t ld_a = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    const bool gated = !old_attn && !st.kv_rot && !st.kv_hybrid && qsa_fuse_gate() &&
                                       strata::kernels::qsa_prompt_attn_batch_gated(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.Qf,
                                                                                    m.attn_h, ld_a > 0 ? ld_a : ZV, T, m.cs);
                    {
                        static bool told = false;   // once: which of the two fusions this run took
                        if (!told) {
                            told = true;
                            std::fprintf(stderr, "strata prefill: QSA layers: norm + rope in one pass %s, attention gate in the attention epilogue %s\n",
                                         qsa_fuse_nr() ? "on" : "off", gated ? "on" : "off");
                        }
                    }
                    // STRATA_PATTN_SM60=1 (qsa_pattn.hpp, sm_6x, int8 K/V): the decode kernels' output bit for bit from a
                    // score kernel and a value kernel that merges as it folds (no partials, no merge kernel), ~100
                    // queries a batch in the same scratch; any refusal or launch failure runs the loop below
                    if (!gated && (old_attn || !strata::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                                        m.attn, T, m.cs)))
                        if (!(strata::kernels::pattn_mode() != 0 &&
                              strata::kernels::qsa_pattn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.attn_scratch,
                                                               (uint64_t) m.attn_batch *
                                                                   strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s),
                                                               m.attn, T, m.cs)))
                        for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                            const int64_t nb = std::min(m.attn_batch, T - t0);
                            strata::kernels::qsa_decode_attn_batch(m.q + t0 * kQW, pools, m.sel_ids + t0 * m.cap,
                                                                   m.steps_dev + t0 * strata::kernels::kStepCount, m.cap,
                                                                   s, m.attn_scratch, m.attn + t0 * kQW, nb, m.cs);
                        }
                    if (st.kv_rot || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(m.attn, T * kNHead, m.cs);
                    pt.mark(kPfQsa, cs);
                    if (!gated) gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs, ld_a);
                    if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err, 0, ld_a)) return false;
                    ++qsa_index;
                    if (!kv_prefetch_after(l + 1, qsa_index)) return false;
                } else {
                    // ======================= MoE =======================
                    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                                          *wsu = need(v, "ffn_up_shexp.weight", err),
                                          *wsd = need(v, "ffn_down_shexp.weight", err);
                    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                    pt.mark(kPfRouter, cs);
                    if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                    route(m.logits, m.ids, m.w, T, m.g->n_expert, m.cs);
                    // RESEARCH HOOK (141-research, opt-in, never on by default): STRATA_DBG_FEAT=<file> dumps, per MoE layer and chunk,
                    // the routed ids + weights (and for the layers in STRATA_DBG_FEAT_LAYERS the router-input hidden state, bf16);
                    // STRATA_DBG_ROUTE_OVERRIDE=<file> replaces the routing of the layers listed in that file with the file's ids + weights.
                    {
                        static const char* feat_path = strata::settings().text("dbg-feat");
                        static const char* ovr_path = strata::settings().text("dbg-route-override");
                        if (feat_path != nullptr || ovr_path != nullptr) {
                            static std::FILE* ff = feat_path ? std::fopen(feat_path, "wb") : nullptr;
                            static std::vector<bool> featl = [] {
                                std::vector<bool> r(64, false);
                                const char* e = strata::settings().text("dbg-feat-layers");
                                std::string s = e ? e : "3,4,15,16,27,28,39,40";
                                size_t i = 0;
                                while (i < s.size()) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size(); int v = std::atoi(s.substr(i, j - i).c_str()); if (v >= 0 && v < 64) r[(size_t) v] = true; i = j + 1; }
                                return r;
                            }();
                            static int64_t posl[64] = {};
                            struct Ovr { std::vector<int32_t> ids; std::vector<float> w; };
                            static std::map<std::pair<int32_t, int32_t>, Ovr> ovr = [K] {
                                std::map<std::pair<int32_t, int32_t>, Ovr> mp;
                                const char* p = strata::settings().text("dbg-route-override");
                                std::FILE* f = p ? std::fopen(p, "rb") : nullptr;
                                if (f == nullptr) return mp;
                                int32_t h[3];
                                while (std::fread(h, 4, 3, f) == 3) {
                                    Ovr o; o.ids.resize((size_t) h[2] * K); o.w.resize((size_t) h[2] * K);
                                    if (std::fread(o.ids.data(), 4, o.ids.size(), f) != o.ids.size()) break;
                                    if (std::fread(o.w.data(), 4, o.w.size(), f) != o.w.size()) break;
                                    mp[{h[0], h[1]}] = std::move(o);
                                }
                                std::fclose(f);
                                std::fprintf(stderr, "route override: %zu records\n", mp.size());
                                return mp;
                            }();
                            const int32_t pos = (int32_t) posl[l & 63];
                            posl[l & 63] += T;
                            gpu::synchronize_stream((cudaStream_t) m.cs);
                            if (ff != nullptr) {
                                std::vector<int32_t> hid((size_t) T * K); std::vector<float> hw((size_t) T * K);
                                gpu::copy(hid.data(), m.ids, hid.size() * 4, cudaMemcpyDeviceToHost);
                                gpu::copy(hw.data(), m.w, hw.size() * 4, cudaMemcpyDeviceToHost);
                                std::vector<uint16_t> ids16(hid.size()), w16(hw.size());
                                for (size_t i = 0; i < hid.size(); ++i) { ids16[i] = (uint16_t) hid[i]; w16[i] = (uint16_t) (((*(const uint32_t*) &hw[i]) + 0x8000u) >> 16); }
                                const int32_t hd[4] = {(int32_t) l, pos, (int32_t) T, featl[(size_t) (l & 63)] ? 1 : 0};
                                std::fwrite(hd, 4, 4, ff);
                                std::fwrite(ids16.data(), 2, ids16.size(), ff);
                                std::fwrite(w16.data(), 2, w16.size(), ff);   // bf16 weights
                                if (hd[3]) {
                                    std::vector<uint16_t> hx((size_t) T * N);
                                    gpu::copy(hx.data(), m.mixed_bf, hx.size() * 2, cudaMemcpyDeviceToHost);
                                    std::fwrite(hx.data(), 2, hx.size(), ff);
                                }
                            }
                            auto it = ovr.find({(int32_t) l, pos});
                            if (it != ovr.end() && (int64_t) it->second.ids.size() == T * K) {
                                gpu::copy(m.ids, it->second.ids.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice);
                                gpu::copy(m.w, it->second.w.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice);
                            }
                        }
                    }
                    // the shared expert and its scalar gate
                    auto shared_expert = [&]() -> bool {
                        if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
                        if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
                        swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
                        if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
                        if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                        m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                        if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, N, 0, 1.0f);
                        return true;
                    };
                    // Only the router needs to finish before readback. Queue the shared expert afterwards
                    // so it can overlap CPU grouping and the routed-only path's initial expert uploads.
                    const bool defer_shared = !stream_all && stream_ahead_enabled();
                    if (!defer_shared && !shared_expert()) return false;
                    // #136: STRATA_PF_FUSED=1 - the Q2_0 pack's experts on the fused int8 kernels (moe_fused.hpp),
                    // grouped on the GPU: no host sync.  Only where every expert's place is known before the routing -
                    // the streamed walk, in which every non-resident expert of the layer comes through the ring in id
                    // order - and where the MMQ buffers exist: they hold the fused path's own (the per-token int8
                    // activations in Xq, the int8 H in H, the grouping tables in GU).  Chunks below stream_all_min()
                    // keep MMQ; without the variable nothing here runs.  A native pack's layer takes the native kernels
                    // (moe_fused_iq.hpp) where they cover its two formats, else MMQ (or the FP16 path: IQ1_M).
                    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
                    // APR (prism.hadamard): folded gate/up take H (s * x), folded down H (s * h), on the FP16 and MMQ
                    // paths and on the multi-GPU prompt paths (the peer, the layer split's helper: MMQ); the fused
                    // kernels do not rotate (and have no trellis types), so a folded layer takes MMQ instead
                    const bool had_gu = lay.native && lay.fmt[(size_t) l].had_gu;
                    const bool had_d = lay.native && lay.fmt[(size_t) l].had_d;
                    const bool use_mmq = mmq_plan().any && mmq_plan().layer[(size_t) l];
                    // STRATA_EXPERT_NIBBLE=1: a layer whose gate/up experts are 4-bit codes in their slots is gathered
                    // for MMQ as the GGUF blocks rebuilt from them (core::nibble::gather_gguf); every other expert path
                    // reads GGUF blocks in the slot, so it stops there instead (never a wrong answer)
#if STRATA_EXPERT_NIBBLE_BUILT   // every guard of this switch is compiled out of the other builds
                    const core::nibble::LayerVram& nib_l = core::nibble::layer(l);
#endif
                    const int had_block = lay.native ? lay.fmt[(size_t) l].had_block : 0;
                    const float* had_sx = had_gu ? m.had_sx[(size_t) l] : nullptr;   // resolved in init
                    const float* had_sh = had_d ? m.had_sh[(size_t) l] : nullptr;
                    const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
                    const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                    // --peer-device: MMQ only, as fused_ring() sized the ring and the buffers for it
                    const bool no_peer = !core::peer_portable();
                    const bool fused_only = mmq_plan().any && mmq_plan().fo[(size_t) l];
                    const bool fused_nat = (use_mmq || fused_only) && stream_all && no_peer && lay.native && !had_gu && !had_d &&
                                           fused::native_supported(mmq_gt, mmq_dt, N, kFF);
                    const bool fused_l = (use_mmq && stream_all && no_peer && !lay.native && fused::enabled(N, kFF)) ||
                                         fused_nat;
                    bool dm16_used = false;   // STRATA_PF_DM16: this layer's down rows are FP16 (fused::dm_f16_used() after the experts)
                    if (m.group_cap > 0 && (fused_l || !use_mmq)) {   // GU / H / Hq are one group's size
                        err = "prefill: STRATA_PF_GROUP_SCRATCH needs MMQ on every layer (a layer took the fused or FP16 path)";
                        return false;
                    }
                    // #583 / #954: the fused layout's GU/H/Xq hold the grouping tables and the int8 rows, sized for
                    // stream_all_min() - 1 tokens of MMQ's rows, so a layer that takes MMQ or the FP16 path at the FULL
                    // chunk would write T*K rows into a (stream_all_min() - 1)*K-row buffer: an illegal access, or a kernel
                    // that never returns (the first ck() to see it is `prefill mmq: iota`, one prompt later).  fused_layout()
                    // and fused_ring() keep the shrink and this decision in step; this is the backstop for anything that
                    // drifts: a clear error, never a hang.
                    // STRATA_DBG_FORCE_SLOW_LAYER=1 (a test of the backstop): layer 0 counts as one the fused path does not take
                    static const bool force_slow = strata::settings().is_on("dbg-force-slow-layer", false);
                    if ((!fused_l || (force_slow && l == 0)) && m.fused_bufs && T >= stream_all_min()) {
                        err = "prefill: the fused layout's MoE buffers are too small for layer " + std::to_string(l) +
                              "'s expert path at a chunk of " + std::to_string(T) + " tokens";
                        return false;
                    }
                    size_t n_order = 0;                   // the routed experts (the debug report; unknown when fused)
                    // set_cpu_pool: this layer's CPU experts (rows [T * K - rows_cpu, T * K) of Dm), computed on a thread
                    // that reads on_cpu: declared first, so the future (which waits for the thread) goes first
                    std::vector<char> on_cpu;
                    std::vector<const uint8_t*> cpu_blob;   // the CPU experts' blobs, taken on this thread (the source is not thread-safe)
                    double cpu_ms = 0;                    // the thread's time (the measured share)
                    double cpu_start_ms = 0;              // of cpu_ms, the input's download and conversion
                    core::cpu_share::Pick pick;           // the `cost` rule's pick, and the times it predicts
                    std::future<bool> cpu_fut;
                    bool cpu_x_async = false;             // cpu_x is downloaded on cpu_x_stream (cpu_x_done)
                    int64_t rows_cpu = 0, n_cpu = 0, n_stream = 0, cpu_at = 0;   // cpu_at: the CPU's first row of Dm
                    bool cpu_arm = true;                  // auto: this layer may share (false: the arm without)
                    int cpu_set = -1;                     // auto: the wall events' set, -1 when not measured
                    bool cpu_cold = false;                // auto: one-time costs in the window (no reading)
#if STRATA_EXPERT_NIBBLE_BUILT
                    if (fused_l && nib_l.on) core::nibble::fatal(l, "the prompt path's fused experts", "they read GGUF blocks");
#endif
                    if (fused_l) {
                        // this path groups on the GPU, so on_routes, route_use and the routed walk's skipping cost a
                        // download of the ids that only they make
                        if (on_routes || route_use || rs_on) {
                            if (m.up_ring.d2h_sync(m.ids_host.data(), m.ids, (size_t) T * K * 4, m.cs) !=
                                cudaSuccess) {
                                err = "prefill: the routed ids' download failed";
                                return false;
                            }
                            if (on_routes)
                                on_routes(l, m.ids_host.data(), T * K);
                            note_route_use(l, m.ids_host.data());
                            if (rs_on) {
                                std::fill(m.cnt.begin(), m.cnt.end(), 0);
                                for (int64_t i = 0; i < T * K; ++i)
                                    if (m.ids_host[(size_t) i] >= 0 && m.ids_host[(size_t) i] < m.g->n_expert)
                                        ++m.cnt[(size_t) m.ids_host[(size_t) i]];
                                rs_gate.publish(l, m.cnt.data());
                            }
                        }
                        if (static bool said = false; !said) {
                            said = true;
                            std::fprintf(stderr, "strata: prompt experts on the fused int8 kernels (STRATA_PF_FUSED=1, "
                                                 "#136)\n");
                        }
                        pt.mark(kPfGather, cs);
                        // the layer's input to int8 once per token; the rows of each expert from the router's ids
                        if (fused_nat) fused::quantize_act_native(m.mixed, T, N, m.Xq, m.cs);
                        else fused::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        fused::group(m.ids, T * K, (int) K, (int) m.g->n_expert, m.GU, m.slot_dev, m.src_dev, m.cs);
                        // launches over the experts in id order, each at most kMaxBatch experts (STRATA_PF_BATCH: below)
                        // of which at most a third of the ring streamed: the next batch's blobs arrive while one computes.
                        // An expert the routing did not pick has no tiles; its ring slot is given back with its batch.
                        const size_t per = (size_t) std::max(1, m.ring / 3);
                        size_t k = seq_start[(size_t) l];
                        const size_t kend = seq_start[(size_t) l + 1];
                        // STRATA_PF_BATCH=N (opt-in): experts per launch (the same rows, so the same bits; a launch is one
                        // persistent grid, so fewer launches leave fewer grid tails) - at most kMaxBatch, or up to
                        // kBatchRoom in a WideBatch on the native NT = 256 kernels (STRATA_PF_FUSED_NT=256 or _F16=1) or
                        // the warp-specialized kernel (STRATA_PF_FUSED_WS=1)
                        static const int pf_batch = [] {
                            const int n = strata::settings().int_or("pf-batch", 0);
                            return n > 0 ? std::min(n, fused::kBatchRoom) : fused::kMaxBatch;
                        }();
                        const bool wide = fused_nat && pf_batch > fused::kMaxBatch && fused::native_wide(N, kFF);
                        const int per_launch = wide ? pf_batch : std::min(pf_batch, fused::kMaxBatch);
                        for (int32_t e = 0; e < m.g->n_expert;) {
                            fused::Batch b;
                            std::optional<fused::WideBatch> wb;   // wide: the launch's pointers (b keeps e0 / e1)
                            if (wide) wb.emplace();
                            const uint8_t** blob = wb ? wb->blob : b.blob;
                            b.e0 = e;
                            const size_t k0 = k;
                            for (; e < m.g->n_expert && e - b.e0 < per_launch; ++e) {
                                if (k < kend && seq[k].e == e) {
                                    if (k - k0 == per) break;
                                    blob[e - b.e0] = m.stage_dev[k % (size_t) m.ring];
                                    ++k;
                                } else {                  // not streamed: resident (the walk streams all others)
                                    blob[e - b.e0] = m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]);
                                    // counted whether routed or not (the routing stays on the GPU): at a streamed
                                    // chunk's size (>= 1024 tokens x 10 of 512) nearly every expert is routed
                                    ++stats_.experts_resident;
                                }
                            }
                            b.e1 = e;
                            if (k > k0) {
                                // one copy stream, in order: the batch's last blob copied covers the others (the routed
                                // walk drops some; no token reads their slots)
                                pt.mark(kPfWaitCopy, cs);
                                wait_issued(k - 1);
                                size_t last = k;
                                while (last > k0 && rs_on && !rs_copied[last - 1])
                                    --last;
                                if (last > k0)
                                    wait_copied(last - 1, (last - 1) % (size_t) m.ring);
                            }
                            pt.mark(kPfGemmGU, cs);
                            if (fused_nat) {
                                fused::want_dm_f16(pf_dm16() && rows_cpu == 0 && ((reinterpret_cast<uintptr_t>(m.shared) | reinterpret_cast<uintptr_t>(m.bo)) & 15) == 0);
                                const auto& f = lay.fmt[(size_t) l];
                                const fused::NativeGeom ng{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off,
                                                           f.n_embd, f.n_ff};
                                if (wb) {
                                    wb->e0 = b.e0;
                                    wb->e1 = b.e1;
                                    fused::experts_native(*wb, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev,
                                                          m.H, m.Dm, m.cs);
                                } else {
                                    fused::experts_native(b, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H,
                                                          m.Dm, m.cs);
                                }
                                dm16_used = fused::dm_f16_used();
                            } else {
                                fused::experts(b, N, kFF, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm,
                                               m.cs);
                            }
                            for (size_t kk = k0; kk < k; ++kk) {
                                gpu::record_event(m.used[kk % (size_t) m.ring], m.cs);
                                m.used_of[kk % (size_t) m.ring] = (int) (kk % (size_t) m.ring);
                            }
                            if (k > k0) {
                                consumed = k;
                                give_back(consumed);
                            }
                        }
                    } else {
                        // group the (token, k) pairs by expert on the host
                        pt.mark(kPfHostGroup, cs);
                        // (the sync below also orders this layer's writes of slot/src/bounds after the previous
                        // layer's kernels that read them)
                        const bool grp_mapped = m.grp_host != nullptr;
                        int32_t* ids_h = grp_mapped ? m.grp_host : m.ids_host.data();
                        int32_t* slot_h = grp_mapped ? m.grp_host + m.grp_tk : m.slot_host.data();
                        int32_t* src_h = grp_mapped ? m.grp_host + 2 * m.grp_tk : m.src_host.data();
                        if (grp_mapped) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
                        else if (m.up_ring.d2h_sync(m.ids_host.data(), m.ids, (size_t) T * K * 4, m.cs) != cudaSuccess) {
                            err = "prefill: the routed ids' download failed";   // #1996
                            return false;
                        }
                        bool cpu_maybe = pool_hold.held && !stream_all && m.src != nullptr && !m.cpu_dead &&
                                         lay.native && !lay.fmt.empty();
                        // The share's two pinned buffers are small (~50 MB) but are had mid-request, when the host may have
                        // nothing left (0.1.41 report: tight RAM, chats failing).  A buffer that cannot be had ends the share
                        // for this engine - the GPU takes every expert, as with STRATA_PREFILL_CPU_SHARE=0 - instead of
                        // failing the request.
                        auto cpu_share_off = [&](const char* what) {
                            m.cpu_dead = true;
                            cpu_maybe = false;
                            std::fprintf(stderr, "prefill: the CPU share is off for this run: the host could not give %s "
                                                 "(RAM is short); the GPU streams every expert\n", what);
                        };
                        // auto shares only while the layers that share cost less per non-resident expert than their
                        // neighbours that do not.  #1282 (RX 7900 GRE + 5700X3D): every share lost, auto's 0.47 by
                        // 4.5%, the host's issue time per streamed expert rising 107 -> 200 us with the CPU busy -
                        // a cost g / (c + g) cannot see, as both sides are measured with the share on.  The first
                        // eligible layers alternate, without first, until CPU_MIN_RATIOS ratios are in; then the
                        // cheaper arm, and every CPU_PROBE-th layer the other one (a prime: the probes move across
                        // the layers from one chunk to the next), so both stay measured.
                        if (cpu_maybe && cpu_share_env() < 0.0) {
                            constexpr int64_t CPU_PROBE = 29;
                            constexpr int CPU_MIN_RATIOS = 3;
                            const int64_t i = m.cpu_layers++;
                            cpu_arm = m.cpu_nratio < CPU_MIN_RATIOS ? (i & 1) != 0 : (i % CPU_PROBE == 0) != m.cpu_gate;
                            if (m.cpu_first_l < 0) m.cpu_first_l = l;
                            cpu_cold = l == m.cpu_first_l;
                            if (m.cpu_wall[0] == nullptr)
                                for (cudaEvent_t& e : m.cpu_wall) gpu::create_event(&e);
                            cpu_set = (int) (i & 1);
                            gpu::record_event(m.cpu_wall[2 * cpu_set], m.cs);
                        }
                        if (cpu_maybe && (cpu_arm || share_by_cost())) {   // the cost rule's arm without shares too
                            const size_t want = (size_t) T * N;
                            cpu_cold = cpu_cold || m.cpu_x_n < want;
                            if (!Impl::pin_floats(m.cpu_x, m.cpu_x_n, want))
                                cpu_share_off("the activation buffer");
                            if (cpu_maybe) {
                                cpu_x_async = m.cpu_x_stream != nullptr;
                                const cudaStream_t xs = cpu_x_async ? m.cpu_x_stream : m.cs;
                                if (cpu_x_async) {
                                    gpu::record_event(m.cpu_x_ready, m.cs);
                                    gpu::queue_wait_for_event(xs, m.cpu_x_ready);
                                }
                                gpu::copy_async(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, xs);
                                if (cpu_x_async)
                                    gpu::record_event(m.cpu_x_done, xs);
                                core::count_gpu_traffic(m.device, 0, want * sizeof(float));
                            }
                        }
                        // #579: a stall here is the GPU (this layer's attention and router, or the previous layer's
                        // work), not the host: the watchdog's report says so (only its text changes)
                        core::progress_at("reading the prompt (batched): waiting for the GPU (attention, router) at layer",
                                          l, p0);
                        gpu::synchronize_stream(m.cs);
                        core::progress_at("reading the prompt (batched): layer", l, p0);
                        if (on_routes)
                            on_routes(l, ids_h, T * K);
                        note_route_use(l, ids_h);
                        if (cpu_maybe) {   // the rows buffer, once, at its largest
                            const size_t cap = (size_t) share_rows_cap(T, K, m.g->n_expert) * N;
                            if (!Impl::pin_floats(m.cpu_rows, m.cpu_rows_n, cap))
                                cpu_share_off("the rows buffer");
                        }
                        if (m.cpu_pend) {   // the measured share: the last CPU-sharing layer's GPU time is final now
                            m.cpu_pend = false;
                            float g_ms = 0;
                            if (gpu::get_elapsed_time(&g_ms, m.cpu_ev[0], m.cpu_ev[1]) == cudaSuccess) {
                                constexpr double a = 0.25;
                                const double c = m.pend_cpu_ms / (double) m.pend_n_cpu, g = g_ms / (double) m.pend_n_gpu;
                                m.cpu_c_ms = m.cpu_c_ms > 0 ? m.cpu_c_ms + a * (c - m.cpu_c_ms) : c;
                                m.cpu_g_ms = m.cpu_g_ms > 0 ? m.cpu_g_ms + a * (g - m.cpu_g_ms) : g;
                                m.cpu_share_now = std::clamp(m.cpu_g_ms / (m.cpu_c_ms + m.cpu_g_ms), 0.05, 0.9);
                                m.prices.add(m.pend_tokens, m.pend_n_cpu, m.pend_rows, m.pend_start_ms, m.pend_cpu_ms,
                                             m.pend_n_gpu, m.pend_blob, g_ms, m.pend_pick);
                                // debug: STRATA_DBG_CPU_SHARE=1 prints each reading
                                if (static const bool dbg = strata::settings().is_on("dbg-cpu-share", false); dbg)
                                    std::fprintf(stderr, "cpu share: %lld tokens, CPU %lld experts %lld rows %.2f ms "
                                                 "(%.2f before the first), GPU %lld copied %.2f ms\n",
                                                 (long long) m.pend_tokens, (long long) m.pend_n_cpu,
                                                 (long long) m.pend_rows, m.pend_cpu_ms, m.pend_start_ms,
                                                 (long long) m.pend_n_gpu, g_ms);
                            }
                        }
                        if (m.pend_wall) {   // the last eligible layer's wall, and its ratio to the one before it
                            float w_ms = 0;
                            if (gpu::get_elapsed_time(&w_ms, m.cpu_wall[2 * m.pend_set], m.cpu_wall[2 * m.pend_set + 1]) == cudaSuccess) {
                                const double w = w_ms / (double) m.pend_wall_n;
                                if (m.last_arm != 0 && m.last_arm != m.pend_wall && m.pend_l > m.last_l) {   // same chunk
                                    std::rotate(m.cpu_ratio, m.cpu_ratio + 1, m.cpu_ratio + Impl::CPU_RATIOS);
                                    m.cpu_ratio[Impl::CPU_RATIOS - 1] = m.pend_wall == 2 ? w / m.last_w : m.last_w / w;
                                    m.cpu_nratio = std::min(m.cpu_nratio + 1, Impl::CPU_RATIOS);
                                    double v[Impl::CPU_RATIOS];
                                    std::copy(m.cpu_ratio + Impl::CPU_RATIOS - m.cpu_nratio, m.cpu_ratio + Impl::CPU_RATIOS, v);
                                    std::nth_element(v, v + m.cpu_nratio / 2, v + m.cpu_nratio);   // even: the upper one
                                    m.cpu_gate = v[m.cpu_nratio / 2] < 1.0;
                                }
                                // debug: STRATA_DBG_CPU_GATE=1 prints each reading and what the next layers do
                                if (static const bool dbg =
                                        strata::settings().is_on("dbg-cpu-gate", false); dbg)
                                    std::fprintf(stderr, "cpu gate: layer %d %s, %lld non-resident, %.2f ms (%.4f a expert) -> %s\n",
                                                 m.pend_l, m.pend_wall == 2 ? "shared" : "not shared", (long long) m.pend_wall_n,
                                                 w_ms, w, m.cpu_gate ? "share" : "do not share");
                                m.last_arm = m.pend_wall;
                                m.last_l = m.pend_l;
                                m.last_w = w;
                            }
                            m.pend_wall = 0;
                        }
                        pt.fold();
                        if (defer_shared) {
                            pt.mark(kPfRouter, cs);   // keep the existing router+shared timing attribution
                            if (!shared_expert()) return false;
                            pt.mark(kPfHostGroup, cs);
                        }
                        std::fill(m.cnt.begin(), m.cnt.end(), 0);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
                            ++m.cnt[(size_t) e];
                        }
                        // STRATA_PREFILL_ROUTED_STREAM: this layer's routing to the issuer (it drops the unrouted entries
                        // it has not issued yet; the walk below gives every unrouted entry back without reading it)
                        if (rs_on) rs_gate.publish(l, m.cnt.data());
                        if (cpu_maybe) {
                            std::vector<std::pair<int32_t, int32_t>> cand;   // (tokens, expert)
                            int64_t nstream = 0;
                            const bool by_cost = share_by_cost() && m.prices.is_known();
                            const int nt = cpu_share_nt(by_cost);
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0))
                                    continue;
                                ++nstream;
                                // a blob the CPU reads from RAM: page-locked, or any other that is not assembled into a
                                // short-lived buffer (the arena's unpinned part, the mapped experts.bin's pages)
                                if (c <= nt && (m.src->pinned(l, e) || !m.src->transient(l, e)))
                                    cand.emplace_back(c, e);
                            }
                            std::sort(cand.begin(), cand.end());
                            const double share = cpu_share_env() >= 0.0 ? cpu_share_env()
                                                 : cpu_arm || by_cost ? m.cpu_share_now : 0.0;
                            // the count rule's candidates, for the gate's arm without the cost rule (share_by_cost)
                            const int nt_count = cpu_share_nt(false);
                            const size_t n_count = !by_cost ? cand.size() : (size_t) (std::partition_point(
                                cand.begin(), cand.end(), [nt_count](const auto& c) { return c.first <= nt_count; }) -
                                cand.begin());
                            size_t take = std::min(n_count, (size_t) std::llround(share * (double) nstream));
                            if (by_cost && cpu_arm) {
                                std::vector<int32_t> tokens(cand.size());
                                for (size_t i = 0; i < cand.size(); ++i)
                                    tokens[i] = cand[i].first;
                                pick = core::cpu_share::count_cpu_experts(tokens.data(), tokens.size(), nstream,
                                                                          m.prices.get(T, (double) lay.blob_bytes(l)));
                                take = pick.experts;
                            }
                            n_stream = nstream;
                            // The CPU thread touches no ExpertSource (its blob() counts reads without a lock, and its
                            // calls race with this thread's own blob_stable()/pinned() ones): the pointers are taken
                            // here, and an expert without a stable blob stays on the GPU.
                            for (size_t i = 0; i < cand.size() && n_cpu < (int64_t) take; ++i) {
                                if (rows_cpu + cand[i].first > kShareRowsMax)
                                    break;
                                const int32_t e = cand[i].second;
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (b == nullptr) continue;
                                if (on_cpu.empty()) {
                                    on_cpu.assign((size_t) m.g->n_expert, 0);
                                    cpu_blob.assign((size_t) m.g->n_expert, nullptr);
                                }
                                on_cpu[(size_t) e] = 1;
                                cpu_blob[(size_t) e] = b;
                                rows_cpu += cand[i].first;
                                ++n_cpu;
                            }
                        }
                        // the GPU's rows first, then the CPU's block
                        const int64_t rows_local = T * K - rows_cpu;
                        {
                            int32_t r = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                if (on_cpu.empty() || !on_cpu[(size_t) e]) {
                                    m.off[(size_t) e] = r;
                                    r += m.cnt[(size_t) e];
                                }
                            for (int32_t e = 0; e < m.g->n_expert && !on_cpu.empty(); ++e)
                                if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            m.off[(size_t) m.g->n_expert] = r;
                        }
                        cpu_at = rows_local;   // the CPU's first row
                        std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            const int32_t p = fill[(size_t) e]++;
                            slot_h[(size_t) i] = p;
                            src_h[(size_t) p] = (int32_t) (i / K);
                        }
                        // the experts, in id order: resident ones from VRAM, the others through the staging ring
                        std::vector<int32_t> order;
                        for (int32_t e = 0; e < m.g->n_expert; ++e)
                            if (m.cnt[(size_t) e] > 0 && (on_cpu.empty() || !on_cpu[(size_t) e]))
                                order.push_back(e);
                        // Aurora (STRATA_MMQ_RESIDENT_SORT_NE=1, opt-in): a layer whose experts are ALL resident and
                        // run through MMQ groups takes them in row-count order, so each 16-expert group's max_rows
                        // (its padded tile rows) is close to its experts' own; slot/src/off are rebuilt coherently
                        // before the upload, the routed ids, weights and the within-expert row order stay as they are.
                        // STRATA_MMQ_GROUP_SORT=1 (opt-in, exact): the same order for the full groups only, where each
                        // tile is one block's whole K (MmqPlan::group_sort); the partial group keeps its ID order and bits.
                        // STRATA_MMQ_RESIDENT_SORT_NE=1 takes precedence (it sorts the partial group too).
                        const bool sort_all = detail::mmq_resident_sort_requested();
                        const bool sort_full = !sort_all && use_mmq && mmq_plan().group_sort[(size_t) l] &&
                                               order.size() >= (size_t) MMQ_GROUP;
                        if (detail::mmq_resident_sort_eligible(sort_all || sort_full, use_mmq, lay.native,
                                m.cache != nullptr, m.host_res ? m.host_res + (size_t) l * m.g->n_expert : nullptr,
                                m.g->n_expert, stream_all, !stream_all || seq_start[(size_t) l] == seq_start[(size_t) l + 1]))
                            detail::mmq_resident_sort_rows(ids_h, T * K, (int32_t) K, m.cnt, m.off, order, slot_h, src_h,
                                                           detail::mmq_resident_sort_span(order.size(), MMQ_GROUP, sort_full));
                        if (grp_mapped) {
                            copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
                            copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
                        } else {
                            if (m.up_ring.h2d(m.slot_dev, m.slot_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess ||   // #1996
                                m.up_ring.h2d(m.src_dev, m.src_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess) {
                                err = "prefill: the routing tables' upload failed";
                                return false;
                            }
                        }
                        // Diagnostics: STRATA_DUMP_MOE_INPUT=path, STRATA_DUMP_MOE_LAYER=l - the first chunk's MoE input
                        // of layer l ({T, N, K} int64, T x N floats, T x K expert ids) for testing products on real rows
                        static const char* dump_moe = strata::settings().text("dump-moe-input");
                        static bool dumped_moe = false;
                        if (dump_moe && !dumped_moe && l == strata::settings().int_or("dump-moe-layer", 0)) {
                            dumped_moe = true;
                            std::vector<float> x((size_t) (T * N));
                            gpu::copy_async(x.data(), m.mixed, x.size() * sizeof(float), cudaMemcpyDeviceToHost, m.cs);
                            gpu::synchronize_stream(m.cs);
                            if (std::FILE* f = std::fopen(dump_moe, "wb")) {
                                const int64_t hdr[3] = {(int64_t) T, (int64_t) N, (int64_t) K};
                                std::fwrite(hdr, sizeof hdr, 1, f);
                                std::fwrite(x.data(), sizeof(float), x.size(), f);
                                std::fwrite(ids_h, sizeof(int32_t), (size_t) (T * K), f);
                                std::fclose(f);
                            }
                        }
                        n_order = order.size();
                        // set_cpu_pool: the CPU's experts on a thread while this one streams and runs the GPU's; their
                        // unweighted rows land in Dm's row order, so the combine weights them as any other row
                        if (rows_cpu > 0) {
                            const size_t want = (size_t) rows_cpu * N;
                            cpu_cold = cpu_cold || m.cpu_rows_n < want;
                            if (!Impl::pin_floats(m.cpu_rows, m.cpu_rows_n, m.cpu_rows_n >= want ? want : 2 * want)) {
                                err = "prefill: cannot allocate the CPU experts' rows";
                                return false;
                            }
                            // this fork (NVFP4): row_sd 1 for the CPU's rows, which carry s_down already
                            if (!m.pin_ones(std::max<size_t>((size_t) rows_cpu, m.cpu_rows_n / N))) {
                                err = "prefill: cannot allocate the CPU experts' row scales";
                                return false;
                            }
                            const int64_t r0c = cpu_at;
                            const strata::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
                            if (cpu_share_env() < 0.0) {
                                if (m.cpu_ev[0] == nullptr) { gpu::create_event(&m.cpu_ev[0]); gpu::create_event(&m.cpu_ev[1]); }
                                gpu::record_event(m.cpu_ev[0], m.cs);
                            }
                            cpu_fut = std::async(std::launch::async,
                                [&m, &on_cpu, &cpu_blob, &cf, &cpu_ms, &cpu_start_ms, src_h, l, T, r0c, N,
                                 cpu_x_async, this]() -> bool {
                                const auto t0 = std::chrono::steady_clock::now();
                                constexpr size_t AB = strata::kernels::cpu::kNativeActBytes;
                                // a Q2_0 layer (gate/up on the pool's Q2_0 kernels): ActQ activations, as decode's
                                const bool q2 = strata::kernels::cpu::q2_native_kernels(cf.gu_type);
                                if (q2 && m.cpu_actq.size() < (size_t) T) m.cpu_actq.resize((size_t) T);
                                if (!q2 && m.cpu_nact.size() < (size_t) T * AB) m.cpu_nact.resize((size_t) T * AB);
                                std::vector<char> need((size_t) T, 0);
                                std::vector<int32_t> need_toks;   // the tokens the CPU's experts read
                                for (int32_t e = 0; e < m.g->n_expert; ++e)
                                    if (on_cpu[(size_t) e])
                                        for (int32_t r = 0; r < m.cnt[(size_t) e]; ++r) {
                                            const int32_t t = src_h[(size_t) m.off[(size_t) e] + (size_t) r];
                                            if (!need[(size_t) t]) {
                                                need[(size_t) t] = 1;
                                                need_toks.push_back(t);
                                            }
                                        }
                                if (cpu_x_async) {
                                    const core::OnDevice od(m.device);
                                    gpu::synchronize_event(m.cpu_x_done);
                                }
                                // the tokens' activations in the pool's formats, in tasks of 32 tokens
                                struct Quant {
                                    const std::vector<int32_t>* toks;
                                    Impl* m;
                                    const strata::kernels::cpu::NativeFmt* cf;
                                    bool q2;
                                    int64_t n_embd;
                                } quant{&need_toks, &m, &cf, q2, N};
                                constexpr int kQuantTokens = 32;
                                cpu_pool_->run_range((int) ((need_toks.size() + kQuantTokens - 1) / kQuantTokens),
                                    [](void* vq, int task) {
                                        const Quant& q = *static_cast<const Quant*>(vq);
                                        const size_t i1 = std::min(q.toks->size(), (size_t) (task + 1) * kQuantTokens);
                                        for (size_t i = (size_t) task * kQuantTokens; i < i1; ++i) {
                                            const size_t t = (size_t) (*q.toks)[i];
                                            const float* x = q.m->cpu_x + t * q.n_embd;
                                            if (q.q2)
                                                strata::kernels::cpu::act_quant_any(x, (int) q.n_embd,
                                                                                    q.m->cpu_actq[t]);
                                            else
                                                strata::kernels::cpu::native_quant_act(*q.cf, x,
                                                                                       q.m->cpu_nact.data() + t * AB);
                                        }
                                    }, &quant);
                                cpu_start_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t0).count();
                                m.cpu_jobs.clear();
                                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                    if (!on_cpu[(size_t) e]) continue;
                                    // jobs of at most MAXT tokens (cpu_share_nt) that share the expert's blob
                                    for (int r0 = 0; r0 < m.cnt[(size_t) e]; r0 += strata::kernels::cpu::MAXT) {
                                        strata::kernels::cpu::ExpertJobMulti j;
                                        j.blob = cpu_blob[(size_t) e];
                                        j.nt = std::min<int>(strata::kernels::cpu::MAXT, m.cnt[(size_t) e] - r0);
                                        for (int r = 0; r < j.nt; ++r) {
                                            const int64_t p = (int64_t) m.off[(size_t) e] + r0 + r;
                                            if (q2) j.act[r] = &m.cpu_actq[(size_t) src_h[(size_t) p]];
                                            else j.nact[r] = m.cpu_nact.data() + (size_t) src_h[(size_t) p] * AB;
                                            j.out[r] = m.cpu_rows + (size_t) (p - r0c) * N;
                                        }
                                        m.cpu_jobs.push_back(j);
                                    }
                                }
                                cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
                                cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                                return true;
                            });
                        }
                        // pf_wmma: this layer's groups on the FP16 tensor-core tiles (single GPU, native pack, Q2_0 / IQ4_NL down)
                        const bool wmma_l = use_mmq && pf_wmma() && !fused_l && lay.native &&
                                            (mmq_dt == 42 || mmq_dt == 20) && !lay.fmt[(size_t) l].tail_off &&
                                            strata::kernels::iq_row_bytes(mmq_gt, N) > 0;
                        if (use_mmq && mmq_plan().wmma_only[(size_t) l] && !wmma_l) {
                            err = "prefill: an IQ1_M layer in the MMQ grouping needs the WMMA tiles, which this chunk cannot take";
                            return false;
                        }
                        const size_t mmq_gub = use_mmq ? mmq::matrix_bytes(mmq_gt, kFF2, N) : 0;
                        const size_t mmq_db = use_mmq ? mmq::matrix_bytes(mmq_dt, N, kFF) : 0;
                        bool ws_layer = false;   // STRATA_MMQ_WS: this layer's products weight-stationary (below)
                        ws::Layer wl;
                        pt.mark(kPfGather, cs);
                        // the routed experts' input: `mixed`, or (APR) its rotated copy, which the peer / the layer
                        // split's helper also take (one rotation for both cards; `mixed` itself feeds the shared expert)
                        const float* xsrc = m.mixed;
                        if (use_mmq) {
                            // step 2b: the layer's activations as q8_1 rows in expert order, straight from `mixed` (APR:
                            // from its rotated copy `Xr`): each token quantized once and written to its K rows
                            // (slot_dev, the inverse of src_dev).
                            // NVFP4 w4a4 activations carry a per-row scale (Xscale): that mode keeps the gather.
                            if (wmma_l) {   // FP16 rows (pf_wmma); APR: Hadamard-folded gate/up take H, rotated in fp16 storage as the FP16 path does
                                gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                                if (had_gu) strata::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                            } else {
                                if (had_gu) {
                                    strata::kernels::hadamard_rows(m.mixed, m.Xr, T, N, had_block, had_sx, m.cs);
                                    xsrc = m.Xr;
                                }
                                if (mmq::fp4_activations(mmq_gt))
                                    mmq::quantize(xsrc, m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs, m.Xscale);
                                else
                                    mmq::quantize_scatter(xsrc, m.slot_dev, m.src_dev, m.Xq, mmq_gt, N, N, T, (int) K, m.cs);
                            }
                            // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
                            // reads the group's own quantized H)
                            const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                            m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                            for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
                            m.bounds_host[n] = (int32_t) rows_local;
                            for (size_t g = 0; g < ng; ++g)
                                for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                    m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                                        m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
                            // STRATA_PF_GROUP_SCRATCH: a group whose rows pass the scratch's cap runs as sub-ranges of
                            // its experts, each with its own relative bounds (appended); every expert fits alone
                            m.sub_first.assign(ng, -1);
                            m.sub.clear();
                            if (m.group_cap > 0) {
                                for (size_t g = 0; g < ng; ++g) {
                                    const size_t j0 = g * MMQ_GROUP, j1 = std::min(n, j0 + MMQ_GROUP);
                                    if (m.bounds_host[j1] - m.bounds_host[j0] <= m.group_cap) continue;
                                    m.sub_first[g] = (int32_t) m.sub.size();
                                    for (size_t a = j0; a < j1;) {
                                        size_t b = a + 1;
                                        while (b < j1 && m.bounds_host[b + 1] - m.bounds_host[a] <= m.group_cap) ++b;
                                        const int32_t rel = (int32_t) m.bounds_host.size();
                                        for (size_t i = a; i <= b; ++i) m.bounds_host.push_back(m.bounds_host[i] - m.bounds_host[a]);
                                        m.sub.push_back({(int32_t) a, (int32_t) b, rel});
                                        a = b;
                                    }
                                }
                                if (m.bounds_host.size() > bounds_ints(m.g->n_expert)) {
                                    err = "prefill: STRATA_PF_GROUP_SCRATCH's bounds table overflowed";
                                    return false;
                                }
                            }
                            if (grp_mapped) {
                                int32_t* bh = m.grp_host + 3 * m.grp_tk;
                                std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
                                copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
                            } else {
                                if (m.up_ring.h2d(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4, m.cs) != cudaSuccess) {   // #1996
                                    err = "prefill: the group bounds' upload failed";
                                    return false;
                                }
                            }
                            // STRATA_MMQ_WS=1 (moe_ws.hpp, GP100): a layer whose routed experts are ALL resident, on this
                            // GPU alone (no peer, CPU or streamed share), runs gate/up and down as one weight-stationary
                            // launch each, with ONE swiglu_quant over all its rows in between, instead of a gate/up,
                            // swiglu and down MMQ launch per 16-expert group - the same GU, H and Dm bits.  The experts
                            // are read where they lie in the expert cache (offsets from its base).  Only where both
                            // products beat the per-group MMQ at this layer's rows per expert, H can be q8_1 in one pass
                            // (no Hadamard, NVFP4 or FP4 rows; not STRATA_DBG_NAN, which reads H in floats), and not the
                            // fused layout (its Hq holds stream_all_min() - 1 tokens' rows).
                            static const bool ws_dbg = strata::settings().is_on("dbg-nan", false);
                            const double ws_u = n > 0 ? (double) rows_local / (double) n : 0.0;
                            if (ws::mode() != 0 && m.xoff_dev != nullptr && m.ws_chunks != nullptr && n > 0 && !ws_dbg &&
                                lay.native && m.cache != nullptr && m.host_res != nullptr && !wmma_l &&
                                !mmq_plan().direct[(size_t) l] && lay.fmt[(size_t) l].up_off == mmq_gub / 2 &&
                                rows_cpu == 0 && rows_local == T * K && !m.fused_bufs && m.group_cap == 0 &&
                                (!stream_all || seq_start[(size_t) l] == seq_start[(size_t) l + 1]) && !had_gu && !had_d &&
                                !lay.fmt[(size_t) l].tail_off && !mmq::fp4_activations(mmq_gt) &&
                                !mmq::fp4_activations(mmq_dt) && mmq::swiglu_quant_ok(mmq_dt) &&
                                ws::supported(mmq_gt, mmq_dt) && ws::faster(mmq_gt, ws_u) && ws::faster(mmq_dt, ws_u)) {
                                const uint8_t* ip_base = m.cache->device_slot(0);
                                m.xoff_host.assign(n, -1);
                                bool all = true;   // every expert resident
                                uint64_t at = 0;   // their offsets' low bits
                                for (size_t j = 0; j < n && all; ++j) {
                                    const int32_t s = m.host_res[(size_t) l * m.g->n_expert + order[j]];
                                    if (s < 0) { all = false; break; }
                                    m.xoff_host[j] = (int64_t) (m.cache->device_slot(s) - ip_base);
                                    at |= (uint64_t) m.xoff_host[j];
                                }
                                ws_layer = all && ((uint64_t) (uintptr_t) ip_base | at | lay.fmt[(size_t) l].down_off) % ws::kAlign == 0;
                                if (ws_layer) {
                                    if (static bool said_ws = false; !said_ws) {
                                        said_ws = true;
                                        std::fprintf(stderr, "strata prefill: a resident layer's experts weight-stationary, one "
                                                             "launch per product (STRATA_MMQ_WS=1)\n");
                                    }
                                    // the offsets after the bounds in the mapped table, the chunks after them (16-byte
                                    // aligned); or the host copies through pinned slots
                                    const size_t xo = 3 * m.grp_tk + bounds_ints(m.g->n_expert);
                                    ws::Chunk* ch = nullptr;
                                    if (grp_mapped) {
                                        int32_t* xh = m.grp_host + xo;
                                        std::memcpy(xh, m.xoff_host.data(), n * sizeof(int64_t));
                                        copy_i32((int32_t*) m.xoff_dev, m.grp_dev + xo, (int64_t) (2 * n), m.cs);
                                        ch = (ws::Chunk*) (m.grp_host + (xo + 2 * m.g->n_expert + 3) / 4 * 4);
                                    } else {
                                        m.ws_chunks_host.resize(ws::max_chunks(T * K, m.g->n_expert));
                                        ch = m.ws_chunks_host.data();
                                    }
                                    wl.nchunks = (int64_t) ws::chunks(order.data(), n, m.cnt.data(), m.bounds_host.data(), ch);
                                    if (grp_mapped) {
                                        copy_i32((int32_t*) m.ws_chunks, m.grp_dev + ((int32_t*) ch - m.grp_host), 4 * wl.nchunks, m.cs);
                                    } else if (m.up_ring.h2d(m.xoff_dev, m.xoff_host.data(), n * sizeof(int64_t), m.cs) != cudaSuccess ||
                                               m.up_ring.h2d(m.ws_chunks, ch, (size_t) wl.nchunks * sizeof(ws::Chunk), m.cs) != cudaSuccess) {
                                        err = "prefill: the weight-stationary tables' upload failed";
                                        return false;
                                    }
                                    wl.gu_type = mmq_gt; wl.d_type = mmq_dt; wl.w = ip_base; wl.xoff = m.xoff_dev;
                                    wl.down_off = (int64_t) lay.fmt[(size_t) l].down_off; wl.chunks = m.ws_chunks;
                                    wl.rows = T * K; wl.n = (int) n; wl.xq = m.Xq; wl.gu = m.GU; wl.hq = m.Hq; wl.dm = m.Dm;
                                }
                            }
                        } else {
                            gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                            // APR: Hadamard-folded gate/up take H (s * x); Xs is this layer's private gathered copy
                            // (rotated in fp16 storage, fp32 arithmetic: see the down projection's note below)
                            if (had_gu) strata::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                        }
                        // STRATA_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        static const bool group_env = strata::settings().is_on("prefill-group-gather", true);
                        const bool group_gather = group_env && stream_all && use_mmq && lay.native &&
                                                  MMQ_GROUP <= mmq::kGatherGroupMax;
                        // The staged walk (a short prompt) groups too, resident and staged experts alike: its ring is
                        // then STAGE_GRP slots, two groups, and it stages no further ahead than the open group allows,
                        // so a group's staged slots stay unread-over until its flush (one wait on the last copy, one
                        // event releasing them all, as in the streamed walk).
                        const bool group_resident = group_env && !stream_all && use_mmq && lay.native &&
                                                    MMQ_GROUP <= mmq::kGatherGroupMax;
                        const bool gg_now = group_gather || group_resident;
                        const int stage_n = group_resident ? STAGE_GRP : STAGE;
                        // Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
                        int stage_next = 0;
                        std::vector<int> stage_of(order.size(), -1);
                        // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
                        std::vector<int> job_of(order.size(), -1);
                        if (!stream_all) {
                            std::vector<Stager::Job> js;
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                                if (m.src->pinned(l, e)) continue;
                                if ((job_of[j] = m.stage_job(js, l, e, (size_t) lay.blob_bytes(l), false)) < 0) {
                                    err = "prefill: expert source has no blob";
                                    return false;
                                }
                            }
                            if (m.warmer) {
                                std::vector<int64_t> cur;
                                for (size_t j = 0; j < order.size(); ++j)
                                    if (job_of[j] >= 0) cur.push_back(order[j]);
                                m.warm_prev[(size_t) l] = cur;
                                m.warmer->submit(l, std::move(cur));
                                if (l + 1 < m.g->n_layers) {
                                    std::vector<int64_t> nxt;
                                    for (int64_t e : m.warm_prev[(size_t) (l + 1)]) {
                                        if (m.host_res && m.cache && m.host_res[(size_t) (l + 1) * m.g->n_expert + e] >= 0)
                                            continue;
                                        if (m.src->pinned(l + 1, (int32_t) e)) continue;
                                        nxt.push_back(e);
                                    }
                                    m.warmer->submit(l + 1, std::move(nxt));
                                }
                            }
                            m.stager->start(std::move(js));
                        }
                        Stager::Done stager_done{stream_all ? nullptr : m.stager.get()};
                        auto stage_one = [&](size_t j) -> bool {
                            const int32_t e = order[j];
                            const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                            if (resident) return true;
                            const int sl = stage_next;
                            stage_next = (stage_next + 1) % stage_n;
                            const auto th = Clock::now();
                            const bool pinned = m.src->pinned(l, e);   // pinned: never transient
                            const uint8_t* b = pinned ? m.src->blob_stable(l, e) : nullptr;
                            if (pinned && !b) { err = "prefill: expert source has no blob"; return false; }
                            if (m.upload_to_slot(sl, b, pinned ? -1 : job_of[j], (size_t) lay.blob_bytes(l)))
                                ++stats_.experts_dma;
                            stage_of[j] = sl;
                            stats_.ms_experts_host += ms_since(th);
                            ++stats_.experts_streamed;
                            return true;
                        };
                        // In the streamed walk an MMQ group is gathered in ONE launch, after ONE wait on its last
                        // streamed copy (the copy stream is in order), and its ring slots are released by ONE event.  A
                        // wait and a record per expert put ~10 us of GPU bubble each on the compute stream under WDDM
                        // (226 ms of a 32K prompt on an NVFP4 pack).  The same bytes into the same group slots.  A ring
                        // entry the routing skipped inside an open group first gathers what the group holds so far
                        // (`flush`), so no more than a group's entries are ever held back from the issuer.
                        // STRATA_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        mmq::GatherGroup gg;
                        int gg_slots[MMQ_GROUP];
                        size_t gg_ents[MMQ_GROUP];   // the streamed walk: their entries (wait_copied)
                        int gg_nslots = 0;   // ring slots gathered by the next flush
                        size_t cur_entry = 0;   // the streamed walk: the entry compute() is given
                        // STRATA_MMQ_DIRECT=1: a resident expert with guard room in its slot is not gathered - the
                        // group's pointer tables give MMQ each expert's own address (group position q), the others are
                        // gathered at compact positions c = 0..ns-1 of the group buffers, as before (same bytes)
                        const bool direct = use_mmq && lay.native && m.cache && mmq_plan().direct[(size_t) l] && !wmma_l;
                        mmq::WeightTab tgu, td;
                        mmq::GuardTab gd;
                        int ns = 0;
                        // `zero`: the MMQ tail zeroed after the gathered experts (the group's last flush); a direct
                        // group's tail is zeroed by prep_group
                        auto flush = [&](size_t zero) {
                            if (gg.n <= gg.first) return;
                            const auto& f = lay.fmt[(size_t) l];
                            if (gg_nslots > 0) {   // the copies land in order: the last one covers the others
                                pt.mark(kPfWaitCopy, cs);
                                wait_copied(gg_ents[gg_nslots - 1], (size_t) gg_slots[gg_nslots - 1]);
                                pt.mark(kPfDequant, cs);
                            }
#if STRATA_EXPERT_NIBBLE_BUILT
                            if (nib_l.on) {   // the GGUF blocks rebuilt from the 4-bit slots: the bytes the copy gives
                                if (const int rc = core::nibble::gather_gguf(nib_l, gg.blob, gg.first, gg.n, m.grp_gu, mmq_gub,
                                                                             m.grp_d, mmq_db, zero, m.cs); rc != 0)
                                    core::nibble::fatal(l, "the prompt path's group gather", cudaGetErrorString((cudaError_t) rc));
                            } else
#endif
                            // NVFP4: each expert's scales go next to its group slot in the same launch
                            if (!mmq::gather_native_group(gg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                                          m.grp_d, mmq_db, m.cs, f.tail_off,
                                                          f.tail_off ? m.grp_tail : nullptr, zero)) {
                                for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
                                    const uint8_t* b = gg.blob[i];
                                    mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                                       m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs,
                                                       f.tail_off ? b + f.tail_off : nullptr,
                                                       f.tail_off ? m.grp_tail + i * 4 : nullptr, i + 1 == gg.n ? zero : 0);
                                }
                            }
                            if (gg_nslots > 0) {
                                const int rel = gg_slots[gg_nslots - 1];
                                gpu::record_event(m.used[rel], m.cs);
                                for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                            }
                            gg_nslots = 0;
                            gg.first = gg.n;
                        };
                        // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
                        // expert) is released once the blob is read; `cslot`: the expert-cache slot the blob is in (-1:
                        // a ring slot or the peer's), which STRATA_MMQ_DIRECT reads in place
                        auto compute = [&](size_t j, const uint8_t* blob_dev, int slot, int32_t cslot) -> bool {
                            const int32_t e = order[j];
#if STRATA_EXPERT_NIBBLE_BUILT
                            if (nib_l.on && (!use_mmq || direct || wmma_l || cslot < 0 || !lay.native ||
                                             mmq_gub != (size_t) core::nibble::kRows * nib_l.raw_gu_row ||
                                             mmq_db != nib_l.down_bytes))
                                core::nibble::fatal(l, "the prompt path",
                                                    !use_mmq ? "no MMQ for the layer (the FP16 path dequantizes GGUF blocks)"
                                                    : direct ? "STRATA_MMQ_DIRECT reads the slots in place"
                                                    : wmma_l ? "the WMMA tiles read GGUF blocks"
                                                    : cslot < 0 ? "an expert not in this GPU's slots (streamed or the peer's)"
                                                                : "the MMQ group buffers are not the blob's [gate | up] and down");
#endif
                            pt.mark(kPfDequant, cs);
                            if (use_mmq) {
                                // gather the expert into its group slot (GGUF blocks, unchanged or converted)
                                const size_t q = j % MMQ_GROUP;
                                // the group's last expert also zeroes the MMQ tail after its slot (see MMQ_TAIL)
                                const bool last_of_group = q + 1 == MMQ_GROUP || j + 1 == order.size();
                                if (direct) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    uint8_t* gp = cslot >= 0 && ((uintptr_t) blob_dev | (uintptr_t) f.down_off) % 16 == 0
                                                      ? m.cache->slot_tail(cslot, f.bytes, mmq_plan().d_over[(size_t) l])
                                                      : nullptr;
                                    if (gp) {   // read in its slot: the guard after the blob is zeroed at the group end
                                        tgu.p[q] = blob_dev;
                                        td.p[q] = blob_dev + f.down_off;
                                        gd.p[gd.n++] = gp;
                                        ++stats_.experts_direct;
                                    } else {
                                        const int c = ns++;
                                        tgu.p[q] = m.grp_gu + (size_t) c * mmq_gub;
                                        td.p[q] = m.grp_d + (size_t) c * mmq_db;
                                        if (gg_now) {
                                            gg.blob[c] = blob_dev;
                                            gg.n = c + 1;
                                            if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                        } else {
                                            mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                               mmq_db, m.grp_gu + (size_t) c * mmq_gub,
                                                               m.grp_d + (size_t) c * mmq_db, m.cs);
                                        }
                                    }
                                    if (slot >= 0 && !gg_now) { gpu::record_event(m.used[slot], m.cs); m.used_of[slot] = slot; }
                                    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                    if (gg_now) {   // also when the last entry was direct (a no-op without gathers)
                                        flush(0);
                                        gg = mmq::GatherGroup{};
                                    }
                                } else {
                                if (gg_now) {
                                    gg.blob[q] = blob_dev;
                                    gg.n = (int) q + 1;
                                    if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                    if (!last_of_group) return true;
                                    flush(MMQ_TAIL);
                                    gg = mmq::GatherGroup{};
                                } else if (lay.native) {
                                    const auto& f = lay.fmt[(size_t) l];
#if STRATA_EXPERT_NIBBLE_BUILT
                                    if (nib_l.on) {   // as the group gather (flush), one expert at its group position q
                                        const uint8_t* one[mmq::kGatherGroupMax] = {};
                                        one[q] = blob_dev;
                                        if (const int rc = core::nibble::gather_gguf(nib_l, one, (int) q, (int) q + 1, m.grp_gu,
                                                                                     mmq_gub, m.grp_d, mmq_db,
                                                                                     last_of_group ? MMQ_TAIL : 0, m.cs); rc != 0)
                                            core::nibble::fatal(l, "the prompt path's gather", cudaGetErrorString((cudaError_t) rc));
                                    } else
#endif
                                    // NVFP4: this expert's scales go next to its group slot in the same launch
                                    mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                       mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs,
                                                       f.tail_off ? blob_dev + f.tail_off : nullptr,
                                                       f.tail_off ? m.grp_tail + q * 4 : nullptr, last_of_group ? MMQ_TAIL : 0);
                                } else {
                                    mmq::gather_strata_q2(blob_dev, N, kFF, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db,
                                                          m.cs);
                                    if (last_of_group) {
                                        gpu::set_bytes_async(m.grp_gu + (size_t) (q + 1) * mmq_gub, 0, MMQ_TAIL, m.cs);
                                        gpu::set_bytes_async(m.grp_d + (size_t) (q + 1) * mmq_db, 0, MMQ_TAIL, m.cs);
                                    }
                                }
                                if (slot >= 0 && !gg_now) { gpu::record_event(m.used[slot], m.cs); m.used_of[slot] = slot; }
                                if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                }
                                // the group's products: gate/up, swiglu, the group's H to q8_1, down
                                const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
                                const int ngx = (int) (q + 1);
                                if (m.group_cap > 0) {
                                    // STRATA_PF_GROUP_SCRATCH: GU / H / Hq hold this range's rows only (the same
                                    // products: gate/up writes its absolute rows at GU - ra; SwiGLU, the q8_1 copy and
                                    // down read them from 0)
                                    const MoeRange whole{(int32_t) j0, (int32_t) (j + 1), (int32_t) (n + 1 + g * (MMQ_GROUP + 1))};
                                    const int32_t s0 = m.sub_first[g];
                                    const size_t ns = s0 < 0 ? 1 : (size_t) [&] { size_t c = 0; while (s0 + c < m.sub.size() && (size_t) m.sub[s0 + c].a < j + 1) ++c; return c; }();
                                    for (size_t si = 0; si < ns; ++si) {
                                        const MoeRange rg = s0 < 0 ? whole : MoeRange{m.sub[s0 + si].a, m.sub[s0 + si].b, m.sub[s0 + si].rel};
                                        const int64_t ra = m.bounds_host[rg.a], nra = m.bounds_host[rg.b] - ra;
                                        if (nra <= 0) continue;
                                        if (nra > m.group_cap) {
                                            err = "prefill: STRATA_PF_GROUP_SCRATCH: a range of " + std::to_string(nra) +
                                                  " rows passes the scratch's " + std::to_string(m.group_cap);
                                            return false;
                                        }
                                        const int nx = rg.b - rg.a;
                                        const size_t eo = (size_t) (rg.a - (int32_t) j0);   // the range's first slot in the group
                                        int64_t maxr = 0;
                                        for (int32_t i = rg.a; i < rg.b; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[(size_t) i]]);
                                        pt.mark(kPfGemmGU, cs);
                                        mmq::Product gu;
                                        gu.w = m.grp_gu + eo * mmq_gub; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                        gu.n = nx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + rg.a; gu.ids = m.ids_identity;
                                        gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU - ra * kFF2; gu.ld_dst = kFF2;
                                        gu.y_scale = mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr;
                                        m.mmq_ctx->run(gu, m.cs);
                                        if (lay.native && lay.fmt[(size_t) l].tail_off)
                                            mmq::swiglu_scaled(m.GU, m.H, nra, kFF, m.bounds_dev + rg.a, nx, m.grp_tail + eo * 4, ra, m.cs);
                                        else
                                            mmq::swiglu(m.GU, m.H, nra, kFF, !lay.native, m.cs);
                                        if (had_d)   // per row, as the whole group's path
                                            strata::kernels::hadamard_rows(m.H, m.H, nra, kFF, had_block, had_sh, m.cs);
                                        pt.mark(kPfGemmD, cs);
                                        mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, kFF, kFF, nra, m.cs, m.Hscale);
                                        mmq::Product dn;
                                        dn.w = m.grp_d + eo * mmq_db; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                        dn.n = nx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + rg.rel;
                                        dn.ids = m.ids_identity; dn.total_rows = nra; dn.max_rows = maxr; dn.dst = m.Dm + ra * N;
                                        dn.ld_dst = N;
                                        dn.y_scale = mmq::fp4_activations(mmq_dt) ? m.Hscale : nullptr;
                                        m.mmq_ctx->run(dn, m.cs);
                                        if (lay.native && lay.fmt[(size_t) l].tail_off)
                                            mmq::down_row_scales(m.row_sd + ra, dn.bounds, nx, m.grp_tail + eo * 4, nra, m.cs);
                                    }
                                    return true;
                                }
                                const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
                                int64_t maxr = 0;
                                for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                                pt.mark(kPfGemmGU, cs);
                                if (wmma_l) {   // pf_wmma: gate/up, SwiGLU to FP16, down - the group in 2 tile launches
                                    const int32_t* dnb = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                    const bool ok1 = strata::kernels::gemm_iq_f16_grouped(
                                        mmq_gt, m.grp_gu, mmq_gub, kFF2, (int) N, m.Xs, (int) N, m.bounds_dev + j0, ngx,
                                        (int) maxr, m.GU, kFF2, m.cs);
                                    swiglu_split_f16(m.GU + r0 * kFF2, m.Hh + r0 * kFF, nr, kFF, !lay.native, m.cs);
                                    if (had_d)   // APR: folded down weights take H (s * h), rotated in fp16 storage as the FP16 path does
                                        strata::kernels::hadamard_rows_f16(m.Hh + r0 * kFF, nr, kFF, had_block, had_sh, m.cs);
                                    pt.mark(kPfGemmD, cs);
                                    const bool ok2 = strata::kernels::gemm_iq_f16_grouped(
                                        mmq_dt, m.grp_d, mmq_db, (int) N, kFF, m.Hh + r0 * kFF, kFF, dnb, ngx, (int) maxr,
                                        m.Dm + r0 * N, (int) N, m.cs);
                                    if (!ok1 || !ok2) { err = "prefill: the WMMA expert tiles could not launch"; return false; }
                                    return true;
                                }
                                if (direct) {
                                    // one launch: the direct experts' guards (their down over-read) and the zeroed tail
                                    // after the last gathered expert (see MMQ_TAIL)
                                    mmq::prep_group(gd, mmq_plan().d_over[(size_t) l],
                                                    ns ? m.grp_gu + (size_t) ns * mmq_gub : nullptr,
                                                    ns ? m.grp_d + (size_t) ns * mmq_db : nullptr, MMQ_TAIL, m.cs);
                                }
                                mmq::Product gu;
                                gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
                                gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU; gu.ld_dst = kFF2;
                                gu.y_scale = mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr;
                                if (direct) gu.tab = &tgu;
                                m.mmq_ctx->run(gu, m.cs);
                                if (lay.native && lay.fmt[(size_t) l].tail_off)   // gate/up scales applied as read
                                    mmq::swiglu_scaled(m.GU + r0 * kFF2, m.H + r0 * kFF, nr, kFF, m.bounds_dev + j0, ngx,
                                                       m.grp_tail, r0, m.cs);
                                else
                                    mmq::swiglu(m.GU + r0 * kFF2, m.H + r0 * kFF, nr, kFF, !lay.native, m.cs);
                                if (had_d)
                                    strata::kernels::hadamard_rows(m.H + r0 * kFF, m.H + r0 * kFF, nr, kFF, had_block, had_sh, m.cs);
                                pt.mark(kPfGemmD, cs);
                                mmq::quantize(m.H + r0 * kFF, nullptr, m.Hq, mmq_dt, kFF, kFF, nr, m.cs, m.Hscale);
                                mmq::Product dn;
                                dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * N;
                                dn.ld_dst = N;
                                dn.y_scale = mmq::fp4_activations(mmq_dt) ? m.Hscale : nullptr;
                                if (direct) dn.tab = &td;
                                m.mmq_ctx->run(dn, m.cs);
                                if (lay.native && lay.fmt[(size_t) l].tail_off)   // s_down: applied by the combine
                                    mmq::down_row_scales(m.row_sd + r0, dn.bounds, ngx, m.grp_tail, nr, m.cs);
                                if (direct) {
                                    tgu = mmq::WeightTab{};
                                    td = mmq::WeightTab{};
                                    gd = mmq::GuardTab{};
                                    ns = 0;
                                }
                                return true;
                            }
                            const int q = (int) (j % DQ);
                            if (lay.native) {
                                // plan v0.3 P6: a native pack's layer, dequantized by llama.cpp's own formulas
                                const auto& f = lay.fmt[(size_t) l];
                                strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                                   m.dq_gu[q], m.cs,
                                                                   f.tail_off ? (const float*) (blob_dev + f.tail_off) : nullptr);
                                strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs,
                                                                f.tail_off ? (const float*) (blob_dev + f.tail_off) + 2 : nullptr);
                            } else {
                                blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
                            }
                            if (slot >= 0) { gpu::record_event(m.used[slot], m.cs); m.used_of[slot] = slot; }
                            const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
                            pt.mark(kPfGemmGU, cs);
                            m.gemm.f16(m.Xs + o0 * N, m.dq_gu[q], m.GU + o0 * kFF2, ne, kFF2, N);
                            swiglu_interleaved(m.GU + o0 * kFF2, m.Hh + o0 * kFF, ne, m.cs);
                            // APR, deliberately in place on the fp16 H: hadamard_rows_f16 reads fp16, runs the
                            // butterflies in fp32 and rounds once on the store, so against an fp32 rotation the only
                            // extra error is the one fp16 rounding of the SwiGLU output before it (~2^-11 relative per
                            // value; the GEMM reads fp16 either way).  An fp32 rotation would need a T*K*640 float
                            // buffer (~200 MiB at an 8k chunk) or a fused SwiGLU + rotation kernel, for the fallback
                            // of types and builds without MMQ (the MMQ path rotates fp32 H).  native_expert_parity
                            // bounds the fp16 rotation against the float one at relative L1 error < 2e-3.  The
                            // gate/up input (Xs above) is handled the same way.
                            if (had_d) strata::kernels::hadamard_rows_f16(m.Hh + o0 * kFF, ne, kFF, had_block, had_sh, m.cs);
                            pt.mark(kPfGemmD, cs);
                            m.gemm.f16(m.Hh + o0 * kFF, m.dq_d[q], m.Dm + o0 * N, ne, N, kFF);
                            return true;
                        };
                        if (ws_layer) {
                            // STRATA_MMQ_WS: the layer's gate/up in one launch, H of all its rows in one pass, its down
                            // in one launch (no expert of the layer is staged or streamed: nothing to wait for or give
                            // back beyond what the walk would)
                            stats_.experts_resident += (int64_t) order.size();
                            pt.mark(kPfGemmGU, cs);
                            if (!ws::gate_up(wl, m.cs)) {   // the layer was taken because ws::faster said so
                                err = "prefill: the weight-stationary gate/up declined a layer it was picked for";
                                return false;
                            }
                            mmq::swiglu_quant(m.GU, m.Hq, T * K, !lay.native, m.cs);
                            pt.mark(kPfGemmD, cs);
                            ws::down(wl, m.cs);
                            if (stream_all && group_gather) give_back(consumed);
                        } else if (!stream_all) {
                            size_t staged = 0;
                            size_t pending = 0;
                            const bool stream_ahead = stream_ahead_enabled();
                            const size_t lookahead = group_resident ? (size_t) (STAGE_GRP - MMQ_GROUP - 1) : STAGE - 1;
                            for (size_t j = 0; j < order.size(); ++j) {
                                // Resident experts occupy no staging slot. Keep STAGE actual transfers ahead,
                                // rather than STAGE positions in the mixed resident/streamed order.
                                while (staged < order.size() && (stream_ahead ? pending < STAGE : staged <= j + lookahead)) {
                                    if (!stage_one(staged)) return false;
                                    if (stage_of[staged] >= 0) ++pending;
                                    ++staged;
                                }
                                const int32_t e = order[j];
                                if (stage_of[j] < 0) {
                                    ++stats_.experts_resident;
                                    if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1,
                                                 m.host_res[(size_t) l * m.g->n_expert + e])) return false;
                                } else {
                                    if (!group_resident) {   // grouped: the flush waits once, on the group's last copy
                                        pt.mark(kPfWaitCopy, cs);
                                        gpu::queue_wait_for_event(m.cs, m.copied[stage_of[j]], 0);
                                    }
                                    if (!compute(j, m.stage_dev[stage_of[j]], stage_of[j], -1)) return false;
                                    --pending;   // compute recorded the slot's release event before any reuse
                                }
                            }
                        } else {
                            // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
                            // pick only gives its slot back
                            size_t k = seq_start[(size_t) l];
                            const size_t kend = seq_start[(size_t) l + 1];
                            auto release_to = [&](int32_t e_stop) {
                                while (k < kend && seq[k].e < e_stop) {
                                    if (gg_nslots > 0) flush(0);   // the open group's slots get their event first
                                    const int sl = (int) (k % (size_t) m.ring);
                                    gpu::record_event(m.used[sl], m.cs);
                                    m.used_of[sl] = sl;
                                    consumed = ++k;
                                    give_back(consumed);
                                }
                            };
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                release_to(e);
                                if (k < kend && seq[k].e == e) {
                                    const int sl = (int) (k % (size_t) m.ring);
                                    wait_issued(k);
                                    if (!group_gather) {
                                        pt.mark(kPfWaitCopy, cs);
                                        wait_copied(k, (size_t) sl);
                                    }
                                    cur_entry = k;
                                    if (!compute(j, m.stage_dev[sl], sl, -1)) return false;
                                    consumed = ++k;
                                    if (!group_gather || gg_nslots == 0) give_back(consumed);   // its group was gathered
                                } else {
                                    const int32_t slot = m.host_res && m.cache ? m.host_res[(size_t) l * m.g->n_expert + e] : -1;
                                    const uint8_t* bp = slot >= 0 ? m.cache->device_slot(slot) : nullptr;
                                    if (bp == nullptr) {
                                        err = "prefill: an expert is neither resident nor streamed";
                                        return false;
                                    }
                                    ++stats_.experts_resident;
                                    if (!compute(j, bp, -1, slot)) return false;
                                    if (group_gather && gg_nslots == 0) give_back(consumed);
                                }
                            }
                            release_to(m.g->n_expert);
                        }
                    }
                    pt.mark(kPfCombine, cs);
                    // no CPU thread waited for cpu_x's download: `mixed` is rewritten by the next layer
                    if (cpu_x_async && !cpu_fut.valid())
                        gpu::queue_wait_for_event(m.cs, m.cpu_x_done);
                    if (cpu_fut.valid()) {   // set_cpu_pool: the CPU's rows into Dm's tail, row_sd 1 (s_down is in them)
                        if (cpu_share_env() < 0.0)   // after the GPU's expert work
                            gpu::record_event(m.cpu_ev[1], m.cs);
                        if (!cpu_fut.get()) { err = "prefill: a CPU expert has no blob"; return false; }
                        if (cpu_share_env() < 0.0 && n_stream > n_cpu) {
                            m.cpu_pend = true;
                            m.pend_cpu_ms = cpu_ms;
                            m.pend_n_cpu = n_cpu;
                            m.pend_n_gpu = n_stream - n_cpu;
                            m.pend_rows = rows_cpu;
                            m.pend_tokens = T;
                            m.pend_start_ms = cpu_start_ms;
                            m.pend_blob = (double) lay.blob_bytes(l);
                            // a pick that missing blobs or the rows cap cut short predicted another split: no miss
                            m.pend_pick = n_cpu == (int64_t) pick.experts ? pick : core::cpu_share::Pick{};
                        }
                        stats_.cpu_share = cpu_share_env() >= 0.0 ? cpu_share_env() : m.cpu_share_now;
                        const int64_t r0c = cpu_at;
                        gpu::copy_async(m.Dm + (size_t) r0c * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                                        cudaMemcpyHostToDevice, m.cs);
                        core::count_gpu_traffic(m.device, (uint64_t) rows_cpu * N * 4, 0);
                        if (use_mmq && !fused_l && lay.native && lay.fmt[(size_t) l].tail_off)
                            gpu::copy_async(m.row_sd + r0c, m.cpu_ones, (size_t) rows_cpu * sizeof(float),
                                            cudaMemcpyHostToDevice, m.cs);
                        stats_.experts_cpu += n_cpu;
                    }
                    // no reading from a layer the share could not change (nothing taken) or with one-time costs
                    if (cpu_set >= 0 && n_stream > 0 && (!cpu_arm || n_cpu > 0) && !cpu_cold) {
                        gpu::record_event(m.cpu_wall[2 * cpu_set + 1], m.cs);
                        m.pend_wall = cpu_arm ? 2 : 1;
                        m.pend_set = cpu_set;
                        m.pend_l = (int) l;
                        m.pend_wall_n = n_stream;
                    }
                    if (dm16_used && rows_cpu == 0)
                        moe_combine16(reinterpret_cast<const uint16_t*>(m.Dm), m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs);
                    else
                        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs,
                                    use_mmq && !fused_l && lay.native && lay.fmt[(size_t) l].tail_off ? m.row_sd : nullptr);
                    // debug: STRATA_DBG_NAN=1 reports the first layer of a chunk whose MoE produced non-finite values
                    if (static const bool dbg = strata::settings().is_on("dbg-nan", false); dbg) {
                        gpu::synchronize_stream(m.cs);
                        auto bad = [&](const float* d, int64_t n) {
                            std::vector<float> h((size_t) n);
                            gpu::copy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
                            int64_t c = 0;
                            for (float v : h) c += !std::isfinite(v);
                            return c;
                        };
                        // (fused: GU and H hold the grouping tables and int8 rows, not floats)
                        // (the CPU's rows, the last rows_cpu of GU and H, are never written by the GPU: not checked)
                        const int64_t gpu_rows = T * K - rows_cpu;
                        const int64_t bgu = fused_l || m.group_cap > 0 ? 0 : bad(m.GU, gpu_rows * kFF2), bdm = bad(m.Dm, T * K * N),
                                      bbo = bad(m.bo, T * N), bsh = bad(m.shared, T * N), bsg = bad(m.sg, T), bw = bad(m.w, T * K);
                        const int64_t bh = m.H && !fused_l && m.group_cap == 0 ? bad(m.H, gpu_rows * kFF) : -1;   // (group scratch: the last range's rows)
                        static int64_t reported = -1;
                        if ((bgu || bdm || bbo || bsh || bsg || bw || bh > 0) && reported != stats_.chunks) {
                            reported = stats_.chunks;
                            std::fprintf(stderr, "strata dbg: layer %lld (mmq %d, types %d/%d, %zu experts): non-finite GU %lld "
                                         "H %lld Dm %lld bo %lld of T %lld\n", (long long) l, (int) use_mmq, mmq_gt, mmq_dt,
                                         n_order, (long long) bgu, (long long) bh, (long long) bdm, (long long) bbo,
                                         (long long) T);
                            std::fprintf(stderr, "strata dbg: layer %lld: non-finite shared %lld sg %lld w %lld\n", (long long) l, (long long) bsh, (long long) bsg, (long long) bw);
                        }
                    }
                }
                pt.mark(kPfHcWrite, cs);   // the write-back (and the next half's norm) on its own line; it used to be charged to the phase before
                // ---- the hyper-connection write of this half; F-2: fused with the next half's norm when nothing else
                // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
                // control vector)
                const int64_t nl = half == 0 ? l : l + 1;
                const bool steered = half == 1 && strata::kernels::cvec().covers(l);
                const float *cv_dir = nullptr, *cv_s = nullptr;
                const int* cv_on = nullptr;
                const bool cv_fused = steered && cvec_fuse() && !gr_unfused() && nl < LE && !(nl == 1 && ple_on) &&
                                      strata::kernels::cvec().n_embd == N && strata::kernels::cvec().hc == HC &&
                                      strata::kernels::cvec_tables(&cv_dir, &cv_s, &cv_on);
                const bool fuse = !gr_unfused() && nl < LE && !(half == 1 && nl == 1 && ple_on) && (!steered || cv_fused);
                const core::WeightRef* wnn = nullptr;
                if (fuse) {
                    const core::LayerView vn(*m.wt, nl);
                    wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                    if (!wnn) return false;
                }
                if (wnn && cv_fused) {
                    // STRATA_CVEC_FUSE_CHECK=N: on the first N fused writes, also run the three-kernel path on a copy
                    // of R and report whether R, the row scales and the BF16 image are bit-identical
                    static int checks = strata::settings().int_or("cvec-fuse-check", 0);
                    if (checks > 0) {
                        --checks;
                        float *Rc = nullptr, *rc = nullptr;
                        uint16_t* xc = nullptr;
                        strata::core::allocate_device(&Rc, (size_t) T * D * 4,
                            {"other", "Device allocations", "Prompt processing"}); strata::core::allocate_device(&rc,
                                (size_t) T * HC * 4, {"other", "Device allocations", "Prompt processing"});
                        strata::core::allocate_device(&xc, (size_t) T * D * 2,
                            {"other", "Device allocations", "Prompt processing"});
                        gpu::copy_async(Rc, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, m.cs);
                        gr_write(Rc, m.bo, m.inj, HC, T, m.cs);
                        strata::kernels::cvec_apply(Rc, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                        gr_norm_rs(Rc, (const float*) wnn->data, EPS, rc, xc, T, m.cs, nullptr, D, xf16);
                        gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, cv_dir + l * N, cv_s + l, cv_on,
                                              strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs,
                                              m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                        std::vector<float> a((size_t) T * D), b((size_t) T * D), ra((size_t) T * HC), rb((size_t) T * HC);
                        std::vector<uint16_t> xa((size_t) T * D), xb((size_t) T * D);
                        gpu::copy_async(a.data(), m.R, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        gpu::copy_async(b.data(), Rc, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        gpu::copy_async(ra.data(), m.grs, ra.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        gpu::copy_async(rb.data(), rc, rb.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        gpu::copy_async(xa.data(), m.xn16, xa.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        gpu::copy_async(xb.data(), xc, xb.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        gpu::synchronize_stream(m.cs);
                        strata::core::release_device(Rc); strata::core::release_device(rc);
                            strata::core::release_device(xc);
                        std::fprintf(stderr, "strata: STRATA_CVEC_FUSE_CHECK layer %lld T %lld: R %s, rs %s, xn16 %s\n",
                                     (long long) l, (long long) T,
                                     std::memcmp(a.data(), b.data(), a.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(ra.data(), rb.data(), ra.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(xa.data(), xb.data(), xa.size() * 2) ? "DIFFERS" : "identical");
                    } else
                    gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, cv_dir + l * N, cv_s + l, cv_on,
                                          strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs, m.xn16,
                                          T, m.cs, m.xn16_lo, ldx, xf16);
                    normed = true;
                } else if (wnn) {
                    gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs,
                                     m.xn16_lo, ldx, xf16);
                    normed = true;
                } else {
                    gr_write(m.R, m.bo, m.inj, HC, T, m.cs);
                }
                if (steered && !cv_fused)   // --control-vector-scaled
                    strata::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
            }
        }
        if (!ple_land()) return false;   // a stage that ends before layer 1: the rows land anyway, the next gather starts
        if (issuer.joinable()) {
            issuer.join();
            stats_.ms_experts_host += iss_ms;
            stats_.experts_streamed += iss_streamed;
            stats_.experts_dma += iss_dma;
            if (rs_on && strata::settings().int_or("trace", 0) > 0) {
                std::fprintf(stderr, "strata trace: routed stream: chunk from token %lld (%lld tokens): %lld of %zu ring entries "
                                     "copied, %zu dropped (no token routes to them), depth %d\n", (long long) p0, (long long) T,
                             (long long) iss_streamed, seq.size(), rs_dropped, rs_depth);
                std::fflush(stderr);
            }
            if (copy_wait_dedupe && pt.on)
                std::fprintf(stderr, "strata prefill copies: %lld slot waits, %lld skipped as the same release event\n",
                             (long long) iss_waits, (long long) iss_dedup);
        }
        if (route_use) {
            std::string per_layer;
            double routed_mib = 0, lacking_mib = 0;
            for (int64_t l = LB; l < LE; ++l) {
                const std::array<int64_t, 3>& u = use_of[(size_t) (l - LB)];
                per_layer += " " + std::to_string(u[0]) + "/" + std::to_string(u[1]) + "/" + std::to_string(u[2]);
                const double expert_mib = (double) lay0.blob_bytes(l) / (1 << 20);
                routed_mib += (double) u[1] * expert_mib;
                lacking_mib += (double) u[2] * expert_mib;
            }
            std::fprintf(stderr, "strata prefill route use: chunk from token %lld, %lld tokens, layers %lld-%lld, "
                                 "%.0f MiB of lacked experts routed, %.0f MiB lacked in all; per layer "
                                 "routed/lacked of them/lacked:%s\n",
                         (long long) p0, (long long) T, (long long) LB, (long long) LE - 1, routed_mib, lacking_mib,
                         per_layer.c_str());
        }
        stats_.tokens += T;
        core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
        pt.mark(kPfStart, cs);
        if (next_ != nullptr) {
            // The current hand-off slot was used two chunks ago.
            float* h = m.hand[hand_buf_];
            core::count_gpu_traffic(m.device, 0, (uint64_t) T * D * 4);
            const int hp = m.hand_pieces;
            if (hp > 0) {
                // STRATA_HANDOFF_PIPE: the pieces' downloads stay queued; the host waits for the chunk's work only (the
                // state on_stage_chunk saves, the error check), the next stage's uploads wait on the pieces' events
                bool ok = gpu::record_event(m.hand_done[hand_buf_], m.cs) == cudaSuccess;
                for (int i = 0; ok && i < hp; ++i) {
                    int64_t r0 = 0, nr = 0;
                    handoff_piece(T, hp, i, r0, nr);
                    if (nr > 0)
                        ok = gpu::copy_async(h + (size_t) r0 * D, m.R + (size_t) r0 * D, (size_t) nr * D * 4,
                                             cudaMemcpyDeviceToHost, m.cs) == cudaSuccess;
                    ok = ok && gpu::record_event(m.hand_ev[hand_buf_][i], m.cs) == cudaSuccess;
                }
                if (!ok || gpu::synchronize_event(m.hand_done[hand_buf_]) != cudaSuccess) {
                    err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else if (gpu::copy_async(h, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                       gpu::synchronize_stream(m.cs) != cudaSuccess) {
                err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            // Wait only for the DIRECT successor's previous chunk. That successor
            // may already have forwarded its older chunk to later GPUs.
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
            next_err_.clear();
            next_->hand_in_ = h;
            next_->hand_ev_ = hp > 0 ? static_cast<const void*>(m.hand_ev[hand_buf_]) : nullptr;
            next_->hand_pieces_ = hp;
            next_->pipe_chunked_ = pipe_chunked;
            if (handoff_pipe_worker()) {
                if (!m.hand_worker) m.hand_worker = std::make_unique<HandWorker>();
                next_run_ = m.hand_worker->submit(std::packaged_task<bool()>([this, tokens, c0, T, p0] {
                    const bool r = next_->run_impl(tokens + c0, T, p0, next_err_);
                    (void) cudaGetLastError();   // clear what a thread's end cleared (std::async)
                    return r;
                }));
            } else
            next_run_ = std::async(std::launch::async, [this, tokens, c0, T, p0] {
                strata::aux_cpus::pin_current_thread();
                return next_->run_impl(tokens + c0, T, p0, next_err_);
            });
            hand_buf_ ^= 1;
            continue;   // the last stage reports the chunk (on_chunk)
        }
        // debug: the final residuals, every 64th
        if (const char* dump = strata::settings().text("prefill-dump-r")) {
            gpu::synchronize_stream(m.cs);                                  // position (A/B quality of this path)
            if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                std::vector<float> row((size_t) D);
                for (int64_t t = (64 - p0 % 64) % 64; t < T; t += 64) {
                    gpu::copy(row.data(), m.R + t * D, (size_t) D * 4, cudaMemcpyDeviceToHost);
                    const int64_t pos = p0 + t;
                    std::fwrite(&pos, sizeof pos, 1, f);
                    std::fwrite(row.data(), 4, row.size(), f);
                }
                std::fclose(f);
            }
        }
        if (const char* dump = strata::settings().text("prefill-dump-r-all")) {
            // S25 (draft-layer distillation data, opt-in): every position's final multi-stream residual as BF16
            // (round-to-nearest-even), rows in position order, appended across chunks and requests: [n][hc*n_embd]
            gpu::synchronize_stream(m.cs);
            if (std::FILE* f = std::fopen(dump, "ab")) {
                constexpr int64_t kRows = 512;
                std::vector<float> rows((size_t) (kRows * D));
                std::vector<uint16_t> out((size_t) (kRows * D));
                for (int64_t t0 = 0; t0 < T; t0 += kRows) {
                    const int64_t nr = std::min<int64_t>(kRows, T - t0);
                    gpu::copy(rows.data(), m.R + t0 * D, (size_t) (nr * D) * 4, cudaMemcpyDeviceToHost);
                    for (int64_t i = 0; i < nr * D; ++i) {
                        uint32_t u;
                        std::memcpy(&u, &rows[(size_t) i], 4);
                        u += 0x7fffu + ((u >> 16) & 1u);
                        out[(size_t) i] = (uint16_t) (u >> 16);
                    }
                    std::fwrite(out.data(), 2, (size_t) (nr * D), f);
                }
                std::fclose(f);
            }
        }
        if (on_chunk || on_stage_chunk) {
            const auto toc = Clock::now();
            if (gpu::synchronize_stream(m.cs) != cudaSuccess) {
                err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            const auto toc2 = Clock::now();
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
            host_sync_ms += std::chrono::duration<double, std::milli>(toc2 - toc).count();
            host_chunk_ms += ms_since(toc2);
        }
    }
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (strata::settings().is_on("dbg-nan", false)) {   // debug: the state the prompt leaves for the token path
        gpu::synchronize_stream(m.cs);
        auto bad = [&](const float* d, int64_t n) {
            std::vector<float> h((size_t) n);
            gpu::copy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
            int64_t c = 0;
            double mx = 0;
            for (float v : h) { c += !std::isfinite(v); if (std::isfinite(v)) mx = std::max(mx, (double) std::fabs(v)); }
            std::fprintf(stderr, " %lld non-finite (max |x| %.3g)", (long long) c, mx);
        };
        const int64_t last = (n - 1) % C;
        std::fprintf(stderr, "strata dbg: prompt end: last residual row");
        bad(m.R + last * D, D);
        if (ss.ple.ready()) { std::fprintf(stderr, "; PLE history"); bad(ss.ple.hist, strata::kernels::NG_HIST * g.hc_dim()); }
        std::fprintf(stderr, "; GDN state 0");
        bad(ss.gdn_state, 64 * 1024);
        std::fprintf(stderr, "\n");
    }
    if (gpu::synchronize_stream(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // (PR #121) an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = gpu::synchronize_stream(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    if (kv_prefetch) {
        if (const cudaError_t cst = gpu::synchronize_stream(m.kv_copy); cst != cudaSuccess) {
            err = std::string("prefill: KV prefetch stream: ") + cudaGetErrorString(cst);
            return false;
        }
        std::fprintf(stderr, "strata KV prefetch: %lld layer prefixes, single existing staging pool\n",
                     (long long) kv_prefetches);
    }
    stats_.ms_total += ms_since(t_start);
    if (strata::kernels::qsa_two_pass_on()) {   // STRATA_SELECT_TWO_PASS: what the two-pass scorer did in this prompt
        namespace tp = strata::kernels::two_pass;
        unsigned long long c[tp::kStatCount] = {};
        if (strata::kernels::qsa_two_pass_stats(c, true, m.cs) && c[tp::kStCalls] > 0) {
            const unsigned long long sparse = c[tp::kStQueries], kept = sparse - c[tp::kStFull];
            std::fprintf(stderr, "strata prefill: two-pass QSA select: %llu calls, %llu queries (%llu blocks) in single-pass TF32, "
                                 "%llu blocks again in 3xTF32 (%.1f per query, max %llu), %llu queries flagged (%llu "
                                 "16-query tiles in full), %llu selecting every cell; candidates %.0f per query (max %llu)\n",
                         c[tp::kStCalls], sparse, c[tp::kStBlocks], c[tp::kStBand], kept ? (double) c[tp::kStBand] / kept : 0.0,
                         c[tp::kStBandMax], c[tp::kStFull], c[tp::kStFullTiles], c[tp::kStIdentity],
                         kept ? (double) c[tp::kStCand] / kept : 0.0, c[tp::kStCandMax]);
            if (c[tp::kChkQueries] > 0) {
                const uint32_t rb = (uint32_t) c[tp::kChkRatioMax];
                float ratio = 0.0f;
                std::memcpy(&ratio, &rb, 4);
                std::fprintf(stderr, "strata prefill: two-pass check: %llu queries, %llu with ids not the 3xTF32 scorer's (%llu ids); "
                                     "scored again: %llu of %llu blocks not the 3xTF32 score bit for bit; kept: %llu of %llu "
                                     "single-pass scores outside the bound, the largest |S1 - S3| / bound %.4g\n",
                             c[tp::kChkQueries], c[tp::kChkIdQueries], c[tp::kChkIdEntries], c[tp::kChkRescoredDiff],
                             c[tp::kChkRescored], c[tp::kChkKeptOut], c[tp::kChkKept], (double) ratio);
            }
        }
    }
    {
        static const bool f16_range = strata::settings().is_on("f16-range", false);
        float xm = 0.0f, wy[2] = {0.0f, 0.0f}; unsigned long long xo = 0, wyo[2] = {0, 0};
        if (f16_range && f16_range_read(xm, xo, true) && gemm_f16_range_read(wy, wyo, true))
            std::fprintf(stderr, "strata f16 range: %lld tokens: activation images max |x| %.1f (%llu beyond 65504 or NaN), "
                                 "BF16 weights max |w| %.3f (%llu), FP16 GEMM outputs max |y| %.1f (%llu not finite)\n",
                         (long long) n, xm, xo, wy[0], wyo[0], wy[1], wyo[1]);
    }
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double v : pt.ms) total += v;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "strata prefill timing: %lld tokens, GPU timeline %.0f ms, wall %.0f ms, host staging %.0f ms:%s\n",
                     (long long) n, total, ms_since(t_start), stats_.ms_experts_host, line.c_str());
        std::fprintf(stderr, "strata prefill timing: host: chunk setup (PLE rows, the expert stream plan) %.0f ms, "
                             "waiting for each chunk %.0f ms, after each chunk (the draft layer, progress) %.0f ms, "
                             "PLE %.0f ms\n", host_setup_ms, host_sync_ms, host_chunk_ms, stats_.ms_ple);
    }
    if (kva_run || kva.capture) {
        const char* mode = kva.skip == KvaConfig::Skip::Moe ? "moe-skip"
                         : kva.mode == KvaConfig::Mode::Oracle ? "oracle"
                         : kva.mode == KvaConfig::Mode::Linear ? "linear" : "identity";
        const char* only = kva.only == KvaConfig::Only::Gdn ? ", gdn layers only"
                         : kva.only == KvaConfig::Only::Qsa ? ", qsa layers only" : "";
        std::fprintf(stderr, "strata prefill: KVA %s: split %lld, suffix %lld, approximated %lld of %lld positions "
                             "in %lld of %lld chunks, mode %s%s%s\n",
                     kva_run ? "on" : "off (capture)", (long long) kva_split, (long long) kva_suffix,
                     (long long) kva_positions, (long long) n, (long long) kva_chunks,
                     (long long) (n > 0 && m.T > 0 ? (n + m.T - 1) / m.T : 0), mode, only,
                     kva.capture ? ", capturing the late layers' inputs" : "");
        if (kva_positions > 0) {
            // What a later turn does with this state (serve): it continues from the live session or a checkpoint of
            // it and reads only the new tokens, exactly, over the cells this read left; nothing is approximated twice.
            // The answer quality of those turns is that of this read.  STRATA_KVA=0 reads exactly.
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "strata prefill: KVA: the late layers (%lld and up) hold approximated cells for "
                                     "the first %lld positions of this prompt; a follow-up turn that continues from "
                                     "this state reads its new tokens exactly on top of them (nothing is approximated "
                                     "twice); STRATA_KVA=0 reads every prompt exactly\n",
                             (long long) kva_split, (long long) kva_positions);
        }
    } else if (kva.on && (kva.explicit_on || (n >= kva.min_prompt && !kva_routine && kva_eng.blocked.empty()))) {
        // KVA-8 (observability): a run that was configured for KVA but fell back completely must say so and why,
        // or an operator cannot tell it apart from a run where the feature was never asked for.  (KVA only runs
        // when STRATA_KVA=1 asked for it, so every reason is worth a line.)
        if (kva_why_not == kKvaShapeReason)
            std::fprintf(stderr, "strata prefill: KVA configured but NOT applied: this model's shape (%lld layers, %lld experts) "
                                 "is not one KVA was measured on (STRATA_KVA_ANY_MODEL=1 allows it)\n",
                         (long long) g.n_layers, (long long) g.n_expert);
        else
            std::fprintf(stderr, "strata prefill: KVA configured but NOT applied: %s (prompt %lld positions, "
                                 "min_prompt %lld, suffix %lld, split %lld)\n",
                         kva_why_not != nullptr ? kva_why_not : "not applicable", (long long) n, (long long) kva.min_prompt,
                         (long long) kva_suffix, (long long) kva_split);
    }
    // debug: the GDN states as the prompt path leaves them
    if (strata::settings().is_on("state-hash-gdn", false)) {
        gpu::synchronize_stream(m.cs);
        std::vector<uint8_t> b((size_t) gdn_floats * 4);
        std::string line;
        char h[8];
        for (int64_t i = 0; i < ss.gdn_alloc; ++i) {
            gpu::copy(b.data(), ss.gdn_state + (size_t) i * gdn_floats, b.size(), cudaMemcpyDeviceToHost);
            uint64_t x = 1469598103934665603ull;
            for (uint8_t c : b) x = (x ^ c) * 1099511628211ull;
            std::snprintf(h, sizeof(h), "%04llx ", (unsigned long long) (x & 0xffff));
            line += h;
        }
        std::fprintf(stderr, "strata prefill: GDN_HASH %s\n", line.c_str());
    }
    return true;
}

bool Prefill::drain_pipeline(std::string& err) {
    bool ok = true;

    if (next_run_.valid()) {
        if (!next_run_.get()) {
            err = next_err_;
            ok = false;
        }
    }

    if (next_ != nullptr) {
        std::string tail_err;
        if (!next_->drain_pipeline(tail_err)) {
            if (ok) err = tail_err;
            ok = false;
        }
    }

    return ok;
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void) strata::kernels::qsa_two_pass_on();   // HIP: a set STRATA_SELECT_TWO_PASS says once it is not used
#endif
    if (hand_in_ == nullptr && is_layer_major_on()) {
        const bool by_default = !lm_env_explicit();
        for (Prefill* p = this; p != nullptr; p = p->next_) p->lm_by_default_ = by_default;
        std::string why;
        if (by_default) {
            static bool noted = false;
            if (!noted) {
                noted = true;
                std::fprintf(stderr, "strata prefill: layer-major prefill is on for this layer split (each layer's experts are read once per "
                                     "super-chunk of up to %lld tokens, not once per chunk; STRATA_PREFILL_LAYER_MAJOR=0 or STRATA_DEFAULTS=026 "
                                     "turns it off)\n", (long long) kLmDefaultOnTokens);
            }
        }
        if (lm_prepare_chain(n, why) > 0) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
            // STRATA_SELECT_TWO_PASS is in run_impl's selection only, not in this walk: say so once
            static strata::kernels::two_pass::RequestStatus tp_status(
                strata::settings().is_on("select-two-pass", false));
            (void) tp_status.on("the layer-major prompt path");
#endif
            bool ok = run_layer_major(tokens, n, pos0, err);
            std::string drain_err;   // a layer split: the later stages' last super-chunk
            if (!drain_pipeline(drain_err) && ok) {
                ok = false;
                err = drain_err;
            }
            for (Prefill* p = this; p != nullptr; p = p->next_) p->lm_mid_ = false;
            lm_release_chain();
            return ok;
        }
        static std::string said;   // once per reason (a short prompt is the common one; not worth a line when nobody asked for the walk)
        if (why != said && !(by_default && why == "a short prompt")) {
            said = why;
            std::fprintf(stderr, "strata prefill: layer-major off for this prompt: %s\n", why.c_str());
        }
    }
    const bool body_ok = run_impl(tokens, n, pos0, err);

    std::string drain_err;
    const bool drain_ok = drain_pipeline(drain_err);

    if (!body_ok) return false;
    if (!drain_ok) {
        err = drain_err;
        return false;
    }
    // STRATA_MMQ_DIRECT=1 with STRATA_MMQ_DIRECT_LOG=1 (a check, not a default): each stage's totals so far - how many
    // resident experts its prompt MMQ read in their slots, of all its resident and streamed ones
    if (mmq::direct_mode() == 1) {
        static const bool log = strata::settings().is_on("mmq-direct-log", false);
        for (const Prefill* p = this; log && p != nullptr; p = p->next_)
            std::fprintf(stderr, "strata prefill: layers %lld..%lld: %lld of %lld resident experts read in place, %lld "
                                 "streamed (STRATA_MMQ_DIRECT, totals)\n", (long long) p->stage_lb_,
                         (long long) p->stage_le_, (long long) p->stats_.experts_direct,
                         (long long) p->stats_.experts_resident, (long long) p->stats_.experts_streamed);
    }
    return true;
}
}  // namespace strata::prefill
