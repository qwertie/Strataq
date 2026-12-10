// src/models/qwen38/model_split.cpp - Model::load's phases for a layer split across GPUs: the spill walk, the later
// stages and their weights, the search for the cut points, the stages' expert caches and the start check.
#include "model_load.hpp"

#include "strata/base/gpu/on_device.hpp"
#include "strata/base/gpu/runtime_calls.hpp"
#include "strata/base/settings.hpp"
#include "strata/common/experts/expert_profile.hpp"
#include "strata/common/experts/layer_split.hpp"
#include "strata/common/experts/split_rules.hpp"
#include "strata/common/experts/split_walk.hpp"
#include "strata/common/kernels/cpu/expert_layout.hpp"
#include "strata/common/kernels/mrope.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/models/qwen38/kernels/cvec.hpp"
#include "strata/models/qwen38/stage_reserve.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <set>
#include <string>
#include <vector>

namespace strata::qwen38 {
namespace {
/// How many cache slots a prompt-path loan leaves behind, in Model::load's checks of a layer split's start.
constexpr int64_t kLendKeep = 128;
}  // namespace

int Model::plan_split_spill(LoadState& ls) {
    // ---- THE LAYER SPLIT'S SPILL WALK (include/strata/common/experts/split_walk.hpp), EARLY.  When a card in the split is short (two 8 GB cards, which a copy of the dense set
    // beside its session, head, drafter, a working cache and the prompt buffers would not fit), the split is chosen here, before anything is loaded, from what each card has free once
    // its fixed costs are paid, so every layer gets the same cache bytes on every card; it then runs as an explicit split.  The dense set's size is estimated from the pack (the native
    // projections at the ratio the IQ3_S pack has).  Never reached by cards with room; STRATA_SPLIT_EARLY_OFF=1 or STRATA_SPILL_OFF=1 leaves the split to the search.
    if (multi_gpu && split_auto && !split_devs.empty() && !strata::settings().is_on("spill-off", false) &&
        !strata::settings().is_on("split-early-off", false) && spill_discrete_gpu()) {
        namespace sw = strata::program::split_walk;
        sw::Model wm;
        uint64_t pool_est = 0;
        std::string perr;
        if (strata::core::WeightTable::pool_bytes(o.pack, pool_est, perr, ls.skip.empty() ? nullptr : &ls.skip)) {
            wm.dense_mib = (int64_t) ((pool_est + (o.native_dense_gguf.empty() ? 0 : pool_est * 138 / 100)) >> 20);
            std::vector<int> devs{primary_device};
            devs.insert(devs.end(), split_devs.begin(), split_devs.end());
            const int nd = (int) devs.size();
            wm.session_mib = (int64_t) (strata::core::session_bytes(g, o.max_context, K, 0, (g.n_layers + nd - 1) / nd) >> 20);
            if (!o.native_head_gguf.empty()) wm.head_mib = 410;   // the Q5_K head of this model family (0.41 GiB); the exact figure is read once the head loads
            wm.drafter_mib = !o.mtp.empty() ? strata::program::stage_reserve::kDrafterMib : 0;
            wm.slot_mib = 3;
            const int64_t later_reserve = (o.vram_reserve_later_mib >= 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib) + strata::program::stage_reserve::kWindowMib;
            wm.reserve_mib = later_reserve;
            std::vector<int64_t> free_mib((size_t) nd, 0), room_mib((size_t) nd, 0);
            bool short_any = false;
            int short_dev = 0;
            int64_t short_free = 0;
            for (int i = 0; i < nd; ++i) {
                const strata::core::OnDevice on_e(devs[(size_t) i]);
                size_t fb_e = 0, tb_e = 0;
                if (cudaMemGetInfo(&fb_e, &tb_e) != cudaSuccess) { (void) cudaGetLastError(); fb_e = 0; }
                free_mib[(size_t) i] = (int64_t) (fb_e >> 20);
                const bool last_e = i + 1 == nd;
                if (!short_any && sw::trim_needed(free_mib[(size_t) i], wm, last_e)) { short_any = true; short_dev = devs[(size_t) i]; short_free = free_mib[(size_t) i]; }
                room_mib[(size_t) i] = free_mib[(size_t) i] - sw::kContextMib - (i == 0 ? (int64_t) o.vram_reserve_mib : later_reserve) - sw::kStageLateAllocMib -
                                       (last_e ? wm.head_mib + wm.drafter_mib : 0);
            }
            // FEWER CARDS (step 6): when even the whole walk (the drafter and the head moved off) does not pay for every layer on these cards, the card with the least room is left
            // out, one at a time, said plainly; with only CUDA0 left the start is the single card's, with its own walk and the rest of the experts in RAM.
            const int64_t per_layer_f = (wm.dense_mib + (int64_t) (strata::core::session_bytes(g, o.max_context, K, 0, g.n_layers) >> 20)) / std::max<int64_t>(g.n_layers, 1);
            auto base_room_of = [&](int i) {
                return free_mib[(size_t) i] - sw::kContextMib - (i == 0 ? (int64_t) o.vram_reserve_mib : later_reserve) - sw::kStageLateAllocMib;
            };
            while (short_any && devs.size() >= 2) {
                const int ndl = (int) devs.size();
                std::vector<int64_t> base_room((size_t) ndl);
                int64_t sum_room = 0;
                for (int i = 0; i < ndl; ++i) { base_room[(size_t) i] = base_room_of(i); sum_room += base_room[(size_t) i]; }
                if (sw::split_feasible(base_room.data(), ndl, g.n_layers, per_layer_f, wm.head_mib + wm.drafter_mib)) break;
                int worst = 1;
                for (int i = 2; i < ndl; ++i) if (base_room[(size_t) i] < base_room[(size_t) worst]) worst = i;
                std::fprintf(stderr, "strata generate: short of GPU memory: even with the drafter and the head moved off, %d cards with %.2f GiB of room in all cannot hold the %lld layers "
                                     "(%.2f GiB): the layer split runs without CUDA%d\n", ndl, (double) sum_room / 1024.0, (long long) g.n_layers,
                             (double) (per_layer_f * g.n_layers) / 1024.0, devs[(size_t) worst]);
                devs.erase(devs.begin() + worst);
                free_mib.erase(free_mib.begin() + worst);
            }
            if (short_any && devs.size() == 1) {
                std::fprintf(stderr, "strata generate: short of GPU memory: no other card has room, so the model runs on CUDA%d alone with the experts that do not fit in RAM\n", devs[0]);
                multi_gpu = false;
                split_auto = false;
                split_devs.clear();
                split_at.clear();
                o.layer_split.clear();
                short_any = false;
            }
            if (short_any) {
                const int nd = (int) devs.size();
                split_devs.assign(devs.begin() + 1, devs.end());
                // each remaining card's room; the last carries the head, and the drafter unless the room does not pay for it (the drafter step drops it then)
                room_mib.assign((size_t) nd, 0);
                int64_t sum_room = 0;
                for (int i = 0; i < nd; ++i) { room_mib[(size_t) i] = base_room_of(i); sum_room += room_mib[(size_t) i]; }
                room_mib[(size_t) nd - 1] -= wm.head_mib + (sum_room - wm.head_mib >= per_layer_f * g.n_layers + wm.drafter_mib ? wm.drafter_mib : 0);
                std::vector<int64_t> share((size_t) nd, 0);
                sw::proportional_layers(room_mib.data(), nd, g.n_layers, share.data());
                bool share_ok = true;
                for (const int64_t s : share) share_ok = share_ok && s >= 2;
                if (share_ok) {
                    std::vector<int64_t> at;
                    std::string ks;
                    int64_t run = 0;
                    for (int i = 0; i + 1 < nd; ++i) { run += share[(size_t) i]; at.push_back(run); ks += (ks.empty() ? "" : ",") + std::to_string(run); }
                    std::fprintf(stderr, "strata generate: short of GPU memory: CUDA%d has %.2f GiB free and a layer split card needs about %.2f GiB beside a full copy of the dense weights "
                                         "(%.2f GiB): the split is chosen from what each card has free (--layer-split %s)\n",
                                 short_dev, (double) short_free / 1024.0,
                                 (double) sw::untrimmed_need_mib(wm, true) / 1024.0, (double) wm.dense_mib / 1024.0, ks.c_str());
                    split_at = at;
                    split_auto = false;
                    o.layer_split = ks;
                }
            }
        }
    }
    return 0;
}

int Model::skip_split_if_fits(LoadState& ls) {
    // ---- --split-skip-if-fits: before any later stage loads, does CUDA0 alone hold every profiled pair?  What it
    // still has to allocate on one GPU is every layer's dense weights, the whole session (the KV of every layer), the
    // drafter and the head (kDrafterMib below), the verify windows and the reserve; the prompt path borrows from the
    // cache.  If the profile's pairs fit in what is left, a split would only add the hand-offs: run on CUDA0 alone.
    if (multi_gpu && split_auto && o.split_skip_if_fits) {
        std::vector<std::pair<int32_t, int32_t>> prof;
        int64_t pslots = 0;
        std::string perr;
        std::vector<uint64_t> layer_bytes;
        if (!get_layer_bytes(wt, layer_bytes, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        if (remote_caches || o.expert_profile.empty() ||
            !strata::core::read_expert_profile(o.expert_profile, g.n_layers, g.n_expert, prof, pslots, perr)) {
            std::fprintf(stderr, "strata generate: --split-skip-if-fits: %s; the split stays\n",
                         remote_caches ? "remote expert caches are in use"
                                       : perr.empty() ? "no expert profile" : perr.c_str());
        } else {
            const auto& lay = strata::kernels::cpu::expert_layout();
            int64_t pairs_bytes = 0;
            for (const auto& pr : prof)
                pairs_bytes += native_pack ? strata::core::ExpertCache::slot_stride(
                                                 (int64_t) nib::slot_bytes(pr.first), ls.slot_guard)
                                           : (int64_t) lay.max_blob;
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            const int64_t session = (int64_t) strata::core::session_bytes(g, o.max_context, K, 0, g.n_layers);
            const int64_t held_back = session + (int64_t) std::accumulate(layer_bytes.begin(), layer_bytes.end(), (uint64_t) 0) +
                                      (((int64_t) o.vram_reserve_mib + 1000 + 96) << 20);   // + drafter/head, windows
            const int64_t room = (int64_t) fb - held_back;
            cudaDeviceProp dp{};
            cudaGetDeviceProperties(&dp, 0);
            if (pairs_bytes <= room) {
                std::fprintf(stderr, "strata generate: layer split skipped (--split-skip-if-fits): CUDA0 (%s) holds all "
                                     "%zu profiled pairs (%.2f GiB) with the session (%.2f GiB, %lld-token context), "
                                     "the drafter and the reserve: %.2f GiB free, %.2f GiB to spare - one GPU\n",
                             dp.name, prof.size(), (double) pairs_bytes / 1073741824.0, (double) session / 1073741824.0,
                             (long long) o.max_context, (double) fb / 1073741824.0,
                             (double) (room - pairs_bytes) / 1073741824.0);
                multi_gpu = false;
                split_auto = false;
                split_devs.clear();
                split_at.clear();
                o.layer_split.clear();
            } else {
                std::fprintf(stderr, "strata generate: --split-skip-if-fits: CUDA0 (%s) would hold only %.2f of the "
                                     "profile's %.2f GiB (%.2f GiB free, %.2f GiB for the session, drafter and "
                                     "reserve): the split stays\n", dp.name,
                             (double) std::max<int64_t>(room, 0) / 1073741824.0, (double) pairs_bytes / 1073741824.0,
                             (double) fb / 1073741824.0, (double) held_back / 1073741824.0);
            }
        }
    }
    strata::core::Verifier::set_commit_async(!multi_gpu);   // see Verifier::set_commit_async
    return 0;
}

int Model::create_stages(LoadState& ls) {
    // ---- layer split across GPUs: each later stage's own copy of the dense weights, its session and (the last) the
    // head, made on its device before the host arena is mapped (as the drafter below, for the same WDDM reason)
    ls.wide_skip = card_skip;
    for (const std::string& n : get_layer_names(0, g.n_layers))
        ls.wide_skip.insert(n);
    for (size_t i = 0; multi_gpu && i < split_devs.size(); ++i) {
        stages.push_back(std::make_unique<GpuStage>());
        GpuStage& st = *stages.back();
        st.dev = split_devs[i];
        double free_gib = 0;   // A stage may use CUDA0; the preflight otherwise treats it as a helper GPU.
        if (st.dev != primary_device && !strata::core::RemoteExperts::preflight(st.dev, free_gib, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        const strata::core::OnDevice on(st.dev);
        // an explicit split's stage loads its weights here, `auto`'s after the split search (late_weights)
        if (!ls.late_weights &&
            !load_stage_weights(st, split_at[i], i + 1 < split_at.size() ? split_at[i + 1] : g.n_layers, ls.wide_skip))
            return 1;
        // THE SESSION AND THE HEAD WAIT FOR THE SPLIT SEARCH.  `session_bytes` prices a stage's session by its
        // LAYER RANGE (the carve - every stage used to hold all 48 layers' state whatever it ran), so the
        // sessions are allocated after the search below has set `st.lb`/`st.le`; the last stage's head follows.
        if (gpu::create_stream_with_flags(&st.stream, cudaStreamNonBlocking) != cudaSuccess ||
            gpu::create_stream_with_flags(&st.adapt_stream, cudaStreamNonBlocking) != cudaSuccess ||
            gpu::create_event_with_flags(&st.adapt_ev, cudaEventDisableTiming) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: layer split, CUDA%d: its streams failed\n", st.dev);
            return 1;
        }
        // a control vector (the speed projection): its tables on this device too - the stage's layers apply it here
        if (!strata::kernels::cvec_replicate(err)) {
            std::fprintf(stderr, "strata generate: layer split, CUDA%d: %s\n", st.dev, err.c_str());
            return 1;
        }
        // --vision: this device's image-position table (the identity until a picture request), read by every rope
        // kernel its stage runs - set before any of its graphs is captured
        if (o.vision) {
            if (strata::core::allocate_device(&st.mrope, mrope_host.size() * sizeof(int32_t),
                {"other", "Device allocations", "Model working buffers"}) != cudaSuccess ||
                gpu::copy(st.mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                std::fprintf(stderr, "strata generate: layer split, CUDA%d: the image position table failed\n", st.dev);
                return 1;
            }
            strata::kernels::mrope_table_set(st.mrope);
        }
        // its own PCIe share of the missed experts (the same rule as CUDA0's above: its link is probed).  A given
        // --pcie-frac is every stage's share and skips these probes (pcie_given); there is no per-stage setting yet.
        st.pcie_frac = o.pcie_frac;
        if (!pcie_given && native_pack) {
            std::string bursts;
            const double bw = probe_pcie_h2d_gbps(&bursts);
            if (bw > 0.0) st.pcie_frac = pcie_frac_for_gbps(bw, 0.55);
            st.link_gbps = bw;
            std::fprintf(stderr, "strata generate: layer split: CUDA%d PCIe probe %.1f GB/s (best of %s) -> pcie_frac "
                                 "%.2f\n", st.dev, bw, bursts.c_str(), st.pcie_frac);
        }
        if (!ls.late_weights) {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "strata generate: layer split: CUDA%d holds its weights; %.2f GiB free (its session "
                                 "follows the split search)\n", st.dev, (double) fb / 1073741824.0);
        }
    }
    last_st = stages.empty() ? nullptr : stages.back().get();
    return 0;
}

int Model::place_layer_split(LoadState& ls) {
    // ---- layer split across GPUs: "auto" places the split points by a cost model of one decode window, measured on
    // the 5080 + 3090 rig:
    //   - every layer costs its GPU a time inversely proportional to SMs x clock (0.33 ms on an RTX 5080, 0.50 on a
    //     3090: the per-layer round trip and kernels, not the bytes - both cards have ~950 GB/s);
    //   - an expert no cache holds costs ~190 ms per unit of routed mass: the CPU pool in decode and the PCIe stream
    //     in prompts (fitted: the sweep's best K, 26-28, is where one more layer on the faster card stops paying
    //     for the ~0.1% of the mass it pushes out of its cache);
    //     SCALED PER STAGE BY ITS PROBED LINK against the 20 GB/s x16 reference (pcie_frac_for_gbps' rule): the
    //     prompt path fetches a missed expert over ITS stage's link, so a stage on a narrow link pays
    //     proportionally more per missed unit.  Without this the search is blind to asymmetric cards:
    //     2026-10-04, 2x 4090 D with CUDA1 on a physical x1 link (1.6 GB/s), auto chose K=22 and read prompts
    //     at ~350 tok/s; with the scale (x12 on CUDA1) it chooses the fit-in-cache boundary K=38: ~1400 tok/s.
    //     With every scale 1.0 the objective is the formula the 190 ms was fitted with (unchanged).
    //   - which experts a cache holds: its layers' profiled pairs, hottest first, until its free VRAM (less the
    //     reserve, the prompt path's buffers and, on a later GPU, 1 GiB for its windows and the drafter) is used;
    //     the routed mass a cache holds follows the COVERAGE CURVE below, not the (r+1)^-1.2 this used to use.
    // Up to 4 GPUs every placement is tried; beyond, the layers are shared in proportion to speed.
    // A FOUR-WAY PLACEMENT USED TO BE THE PROPORTIONAL GUESS AND NOTHING ELSE.  That formula reads only
    // `layer_ms`, so on four GPUs the free VRAM a placement leaves for expert caches - the whole point of
    // the search - never entered it.  It does now; see the ns == 4 branch below.
    // STRATA_SPLIT_MISS_MS tunes the miss cost (a slower CPU: higher).
    // The prompt path's buffers: this estimate stands in for buffers that cannot be priced exactly yet because the
    // sessions do not exist.  `plan_lend` uses the exact `Prefill::bytes_needed` as soon as it can.
    // (#340: the estimate predates the streamed ring: from 1024-token chunks the prompt path also holds a ring of
    // whole expert blobs, which a split sizes at 96 (Prefill::set_ring_override below) and books here - without it
    // a split filled the cards and the draft head no longer fit)
    const int64_t split_ring_mib =
        (multi_gpu && o.prefill_chunk >= strata::prefill::Prefill::stream_all_min_tokens())
            ? (int64_t) ((96ull * (uint64_t) strata::kernels::cpu::expert_layout().max_blob + (1ull << 20) - 1) >> 20)
            : 0;
    if (split_ring_mib > 0) strata::prefill::Prefill::set_ring_override(96);
    split_pf_mib = o.prefill_chunk > 0 ? 160 + (o.prefill_chunk * 680) / 1024 + split_ring_mib : 0;
    // ---- WHAT A STAGE RESERVES, AND ON WHICH STAGE.  The flat 1 GiB this used to withhold from EVERY stage
    // after the first was booked "for its windows and the drafter", but the windows measure 75 MiB ("window up
    // to 6 tokens, 74.1 MiB of device buffers", on every boot) and the drafter is loaded on ONE stage - the
    // last one, which is also the only one that holds the head.  On the two identical 8 GB cards that GiB was
    // the entire difference between CUDA0's cache and CUDA1's: 814 slots against 188, 2026-09-30.  Both of
    // those allocations are already made before a stage's cache is sized, so what has to be held back here is
    // the windows and - only on the stage that carries them - the drafter and the head.
    // (the arithmetic is models/qwen38/stage_reserve.hpp's: 96 MiB for the verify windows - 75 MiB measured, rounded
    // up - and 1000 MiB for the MTP drafter and the head on the last stage only; pinned by
    // tests/program/stage_reserve_test.cpp)
    // ---- `--layer-split auto`: the cards' layer weights (and a later card's model-wide tensors) load after this search,
    // so they are not in `cudaMemGetInfo` yet and are priced from the pack for each candidate range [lb, le): each
    // layer's arena and native projections as load_card_layers allocates them (get_layer_bytes), a later card's
    // model-wide arena by `pool_bytes`, every allocation rounded to its granule.  Priced as the full copy and without the
    // projections, a small card was over-credited and `auto` gave it layers it could not hold: P40 24 GB + RTX 3070
    // 8 GB picked K=2 where K=16 is right (#1238, #880).
    if (multi_gpu && split_auto) {
        uint64_t native_wide = 0;
        if (!get_layer_bytes(wt, ls.cuda0_layer_bytes, err) ||
            !get_layer_bytes(strata::core::WeightTable(), ls.stage_layer_bytes, err) ||
            !strata::core::WeightTable::pool_bytes(o.pack, ls.stage_wide_bytes, err, &ls.wide_skip) ||
            (!o.native_dense_gguf.empty() && !strata::core::NativeDense::weight_bytes_for(
                 o.native_dense_gguf, wt, o.native_ple_key, 0, 0, native_wide, err))) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        ls.stage_wide_bytes = strata::core::NativeDense::get_device_bytes(ls.stage_wide_bytes) + native_wide;
    }
    if (multi_gpu && split_auto) {
        const auto& lay = strata::kernels::cpu::expert_layout();
        const int ns = (int) stages.size() + 1;
        std::vector<int64_t> cap((size_t) ns);
        // what stage i has left for experts if it runs [lb, le): its room, minus its session and (a later stage) its weights
        auto stage_left = [&](int i, int64_t lb, int64_t le) -> int64_t {
            return cap[(size_t) i] - (int64_t) strata::core::session_bytes(g, o.max_context, K, lb, le) -
                   (int64_t) ls.carve_bytes(i, lb, le);
        };
        std::vector<double> layer_ms((size_t) ns);
        for (int i = 0; i < ns; ++i) {
            const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
            cap[(size_t) i] = get_stage_room(i == 0 ? -1 : dev, i > 0, i + 1 == ns, true);
            int sms = 0, khz = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            if (cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev) != cudaSuccess || khz <= 0) khz = 1800000;
            cudaGetLastError();
            double speed = std::max(1.0, (double) sms * (double) khz / 1e6);   // SMs x GHz
            // STRATA_SPLIT_SPEED_SCALE="1,0.55": each stage's speed times this factor (a test seam: an unequal pair, e.g. the
            // 4060 Ti + 3060 of #2644, on two equal cards); unset = nothing changes.
            if (const char* sc = strata::settings().text("split-speed-scale")) {
                const char* p = sc;
                for (int k = 0; k < i && p != nullptr; ++k) { p = std::strchr(p, ','); if (p) ++p; }
                const double f = p != nullptr ? std::atof(p) : 0.0;
                if (f > 0.0) speed = std::max(1.0, speed * f);
            }
            layer_ms[(size_t) i] = strata::program::split_rules::get_layer_ms(speed);
            std::fprintf(stderr, "strata generate: layer split auto: CUDA%d %d SMs at %.2f GHz -> %.2f ms per layer, "
                                 "%.2f GiB free before its session carve\n", dev, sms, khz / 1e6, layer_ms[(size_t) i],
                         (double) cap[(size_t) i] / 1073741824.0);
        }
        // The per-stage link, measured here (the stage-setup probes are skipped when --pcie-frac is given, and the
        // search needs the reading either way).
        std::vector<double> link_gbps((size_t) ns, -1.0);
        for (int i = 0; i < ns; ++i) {
            const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
            const strata::core::OnDevice on(dev);
            std::string bursts;
            link_gbps[(size_t) i] = native_pack ? probe_pcie_h2d_gbps(&bursts) : -1.0;
        }
        // #2007: relative to the fastest stage's link and only from a 4x gap on (split_rules::link_miss_scale): a
        // symmetric rig, or a moderate gap, keeps the fitted formula.  STRATA_SPLIT_LINK_ABS=1: 0.1.41's 20 GB/s rule.
        // STRATA_SPLIT_UNIFORM=1: no per-link scaling at all (the pre-0.1.41 uniform miss cost), for A/B on links
        // where any scaling moves auto off the balanced placement.
        static const bool link_abs = strata::settings().is_on("split-link-abs", false);
        static const bool split_uniform = strata::settings().is_on("split-uniform", false);
        std::vector<double> link_scale = strata::program::split_rules::link_miss_scale(link_gbps);
        for (int i = 0; i < ns; ++i) {
            const double bw = link_gbps[(size_t) i];
            if (split_uniform) link_scale[(size_t) i] = 1.0;
            else if (link_abs) link_scale[(size_t) i] = bw > 0.0 ? std::clamp(20.0 / bw, 1.0, 64.0) : 1.0;
            std::fprintf(stderr, "strata generate: layer split auto: CUDA%d link %.1f GB/s -> miss cost x%.2f\n",
                         i == 0 ? 0 : stages[(size_t) i - 1]->dev, bw, link_scale[(size_t) i]);
        }
        const double miss_ms = strata::settings().double_or("split-miss-ms", 190.0);
        // the profile's routed mass by rank (layer_split.cpp): up to 3 GPUs the 0.1.39 curve (r+1)^-1.2, so 2- and 3-GPU
        // placements do not move; the coverage curve was fitted on a 4-way rig.  STRATA_SPLIT_COVER_B asks for the
        // coverage curve at any GPU count, with that exponent (a model whose routing is sharper or flatter).
        strata::core::SplitProblem problem;
        problem.n_layers = g.n_layers;
        problem.prompt_price = get_prompt_price();
        for (int i = 0; i < ns; ++i)
            problem.cards.push_back({layer_ms[(size_t) i], link_scale[(size_t) i], link_gbps[(size_t) i]});
        for (const auto& pr : profile)
            problem.ranked_layers.push_back(pr.first);
        problem.expert_bytes = [&](int64_t l) -> int64_t {
            return native_pack ? strata::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(l), ls.slot_guard)
                               : (int64_t) lay.max_blob;
        };
        problem.room = stage_left;
        problem.miss_ms = miss_ms;
        problem.cover_b = strata::settings().double_or("split-cover-b", 3.0);
        problem.coverage_curve = ns >= 4 || strata::settings().text("split-cover-b") != nullptr;
        problem.near_tie_pct = strata::settings().double_or("split-near-tie-pct", 4.0);
        const int64_t kAutoLendPct = get_auto_lend_pct();
        // ---- LAYER SPLIT STARTABILITY GATE (LAYER 1).  The search must not price placements only by decode time:
        // a split is usable only if the prompt path can start, which requires (serve, `fits_one` 5625-5636 + own_fits
        // 5855-5869): every participant must lend a chunk, or else afford its own prompt buffers with the serve-time
        // 512 MiB headroom.  Here we check it for the last-resort chunk (512 tokens, bottom of kStepChunks 5849),
        // which is necessary and sufficient by monotonicity (both the slot test and `bytes_needed` grow with c).
        //
        // chunk_bytes uses a no-alloc fake SessionState.  qsa_state_init is NOT used: with base=nullptr it would
        // cudaMemcpy a null page table and kv_stream_reset a null map (CUDA "invalid argument") on a streamed
        // state.  bytes_needed only reads max_cells and kv_mode/n_pages/kv_int8/kv_q4/kv_hybrid, so we set those
        // fields directly, replicating kv_plan's arithmetic (layer.cpp:634) with the public getters.
        auto chunk_bytes = [&](int64_t lb, int64_t c) -> uint64_t {
            strata::core::qsa_set_kv_resident(o.kv_resident);
            const strata::kernels::QsaShapes s = strata::kernels::qsa_shapes(g);
            const int64_t pages = (o.max_context + s.page_size - 1) / s.page_size;
            int mode = 0;
            const int64_t kv_res = strata::core::qsa_kv_resident();
            if (kv_res > 0) {
                const int64_t r = (std::max(kv_res, strata::core::qsa_kv_resident_min()) + s.page_size - 1) / s.page_size;
                if (r < pages) mode = 1;
            }
            const bool q4 = strata::core::qsa_kv_q4();
            const bool hyb = strata::core::qsa_kv_hybrid();
            const bool i8 = strata::core::qsa_kv_int8() && !q4;
            std::vector<strata::core::QsaState> qs((size_t) g.n_qsa_layers());
            for (int64_t j = 0; j < g.n_qsa_layers(); ++j) {
                qs[(size_t) j].max_cells = o.max_context;
                qs[(size_t) j].kv_mode = mode;
                qs[(size_t) j].n_pages = pages;
                qs[(size_t) j].kv_int8 = i8;
                qs[(size_t) j].kv_q4 = q4;
                qs[(size_t) j].kv_hybrid = hyb;
            }
            strata::core::SessionState ss{};
            ss.max_cells = o.max_context;
            ss.qsa_states = qs.data();
            const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
            ss.qsa_ord0 = (int) (lb / I);
            // no_ring: serve sizes the streamed ring to what the rig affords (scan's ring_room), so the gate's
            // discriminator is the MOE set against each cache's slots - the ring is a separate budget, not a
            // reason a stage cannot lend.  bytes_needed's default ring (384 slots) would inflate a 2-layer
            // stage's need past its cache and reject a split serve accepts.
            return strata::prefill::Prefill::bytes_needed_no_ring(g, ss, c);
        };
        auto can_start = [&](const std::vector<strata::core::SplitFill>& parts) -> bool {
            const int64_t kMaxBlob = (int64_t) nibble_max_slot_bytes();   // max_blob (or a larger 4-bit slot)
            auto slots_est_of = [&](int i, uint64_t cn) -> int64_t {
                if (parts[i].held <= 0) return -1;
                const uint64_t avg = (parts[i].used > 0)
                    ? (uint64_t) parts[i].used / (uint64_t) parts[i].held : (uint64_t) kMaxBlob;
                return (int64_t) ((cn + avg - 1) / avg);
            };
            auto fit_one = [&](int i, int64_t c) -> bool {   // mirrors fits_one (5820-5824)
                const int64_t k = slots_est_of(i, chunk_bytes(parts[i].lb, c));
                return k > 0 && k + kLendKeep <= parts[i].held;
            };
            auto all_fit = [&](int64_t c) -> bool {
                for (int i = 0; i < ns; ++i) if (!fit_one(i, c)) return false;
                return true;
            };
            // the chunk serve picks: the largest the WHOLE rig can lend (scan(nullptr), 5876-5895).  A stage
            // whose cache is smaller than its layers' chunk (CUDA1's 512 slots for one layer) lends nothing, so
            // the search finds 0 and the loan is off - the host then has to afford its own buffers.
            int64_t chunk = 0;
            for (int64_t c = o.prefill_chunk; c >= 256; c /= 2)
                if (all_fit(c)) {
                    chunk = c;
                    break;
                }
            auto room_mib = [&](int i) -> int64_t { return (int64_t) ((parts[i].room - parts[i].used) >> 20); };
            static const bool gate_dbg = strata::settings().is_on("layer-split-gate", false);
            if (gate_dbg) {
                std::fprintf(stderr, "gate: K=%lld chunk=%lld", (long long) (ns == 2 ? parts[1].lb : 0), (long long) chunk);
                for (int i = 0; i < ns; ++i) {
                    const uint64_t cn = chunk_bytes(parts[i].lb, chunk > 0 ? chunk : 256);
                    std::fprintf(stderr, " | CUDA%d lb=%lld cnt=%lld used=%lldMiB cap=%lldMiB room=%lldMiB need=%lldMiB slots=%lld",
                                 i == 0 ? 0 : (int) stages[(size_t) i - 1]->dev, (long long) parts[i].lb,
                                 (long long) parts[i].held, (long long) (parts[i].used >> 20),
                                 (long long) (parts[i].room >> 20), (long long) room_mib(i),
                                 (long long) (cn >> 20), (long long) slots_est_of(i, cn));
                }
                std::fprintf(stderr, "\n");
            }
            if (chunk == 0) {   // no loan: every participant must afford its own buffers (serve 5960-5975)
                for (int i = 0; i < ns; ++i)
                    if (room_mib(i) < (int64_t) (chunk_bytes(parts[i].lb, 256) >> 20) + 1536) return false;
                return true;
            }
            for (int i = 0; i < ns; ++i) {
                const uint64_t cn = chunk_bytes(parts[i].lb, chunk);
                const int64_t k = slots_est_of(i, cn);
                const bool lends = k > 0 && k + kLendKeep <= parts[i].held && k * 100 <= kAutoLendPct * parts[i].held;
                if (lends) continue;
                if (room_mib(i) >= (int64_t) (cn >> 20) + 1536) continue;   // affords its own buffers
                return false;
            }
            return true;
        };
        auto split_diagnosis = [&](const std::vector<int64_t>& at) {
            const int64_t c = 512;
            for (int i = 0; i < ns; ++i) {
                const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
                const int64_t lb = i == 0 ? 0 : at[(size_t) i - 1];
                const int64_t le = i + 1 < ns ? at[(size_t) i] : g.n_layers;
                const uint64_t cn = chunk_bytes(lb, c);
                const int64_t room_mib = (int64_t) (stage_left(i, lb, le) >> 20);
                std::fprintf(stderr, "strata generate:   CUDA%d: a 512-token prompt needs %lld MiB of its own buffers "
                                     "(+512 MiB headroom); %lld MiB is left for them after its session and cache\n",
                             dev, (long long) (cn >> 20), (long long) room_mib);
            }
            std::fprintf(stderr, "strata generate: to make room: a smaller --max-context, --prefill 512, a smaller "
                                 "--vram-reserve-mib, an explicit --layer-split, or close other programs using the GPU\n");
        };
        problem.can_start = can_start;
        problem.prompt_bytes = [&](int, int64_t lb, int64_t c) { return (int64_t) chunk_bytes(lb, c); };
        if (strata::core::session_pool_state()) {
            // the paged engine (strata-qwen4) carves a card's session for a page pool: it needs a GDN and a QSA layer
            const int64_t qi = std::max<int64_t>(g.qsa_interval, 1);
            problem.can_run = [qi](int64_t lb, int64_t le) {
                const int64_t qsa = le / qi - lb / qi;
                return qsa != 0 && qsa != le - lb;
            };
        }
        const char* const log_prefix = "strata generate: layer split auto: ";
        // THE LAYER SPLIT'S SPILL WALK, STEP 2: THE KV WINDOW DOWN.  No placement can start the prompt path with the window asked for: the sessions of the cards are smaller with a
        // smaller one (the rest of the K/V streams from pinned RAM), so the search runs again at 20480, 8192, 4096 cells a layer (the engine's smallest) and keeps the first window
        // that has a startable placement.  The context and the number of requests are not touched.  Never reached by a start that has a placement.
        const bool kv_walk = !strata::settings().is_on("spill-off", false) && spill_discrete_gpu();
        problem.choose_unchecked = !kv_walk;
        strata::core::SplitPlan plan = strata::core::plan_layer_split(problem, log_prefix);
        if (plan.cuts.empty() && kv_walk) {
            const int64_t kv_asked = o.kv_resident;
            for (int64_t w; plan.cuts.empty() &&
                            (w = strata::program::split_walk::next_kv_window(o.kv_resident, o.max_context, strata::core::qsa_kv_resident_min())) > 0;) {
                o.kv_resident = w;
                strata::core::qsa_set_kv_resident(w);
                plan = strata::core::plan_layer_split(problem, log_prefix);
                if (!plan.cuts.empty())
                    std::fprintf(stderr, "strata generate: short of GPU memory: the KV window is %lld cells a layer in VRAM instead of %s, the rest is read from RAM: the context "
                                         "(%lld tokens) is unchanged\n", (long long) w,
                                 kv_asked > 0 ? std::to_string((long long) kv_asked).c_str() : "the whole context", (long long) o.max_context);
            }
            if (plan.cuts.empty()) {
                o.kv_resident = kv_asked;
                strata::core::qsa_set_kv_resident(kv_asked);
                problem.choose_unchecked = true;
                plan = strata::core::plan_layer_split(problem, log_prefix);
            }
        }
        if (plan.start_unchecked && !plan.cuts.empty()) split_diagnosis(plan.cuts);
        if (plan.cuts.empty()) {
            std::fprintf(stderr, "strata generate: --layer-split auto: no valid split for %d GPUs (this model has %lld layers)\n",
                         ns, (long long) g.n_layers);
            return 2;
        }
        split_at = plan.cuts;
        strata::core::print_layer_split(plan, profile.size(), log_prefix);
    }
    for (size_t i = 0; i < split_at.size(); ++i)
        if (split_at[i] >= g.n_layers) {
            std::fprintf(stderr, "strata generate: --layer-split: layer %lld is past the last (%lld)\n",
                         (long long) split_at[i], (long long) (g.n_layers - 1));
            return 2;
        }
    // the whole ranking, hottest first, before each stage takes its own layers' share: the resident RAM copy ranks
    // the experts no GPU holds over ALL the layers (with CUDA0's share alone, a copy that did not fit kept only layers
    // 0..K-1's experts and read every later layer's from the files)
    if (multi_gpu) {
        profile_all = profile;
        std::vector<std::pair<int32_t, int32_t>> mine;
        for (const auto& pr : profile) {
            const int st = stage_of(pr.first);
            (st == 0 ? mine : stages[(size_t) st - 1]->profile).push_back(pr);
        }
        profile.swap(mine);
        for (size_t i = 0; i < stages.size(); ++i) {
            stages[i]->lb = split_at[i];
            stages[i]->le = i + 1 < stages.size() ? split_at[i + 1] : g.n_layers;
        }
    }
    return 0;
}

int Model::load_late_weights(LoadState& ls) {
    // ---- `--layer-split auto`: THE CARDS' WEIGHTS, NOW THAT THE SPLIT IS KNOWN.  Each card loads the dense weights of
    // the layers it runs and nothing else; the search priced them from the pack (carve_bytes).  A split that
    // --split-skip-if-fits turned down leaves CUDA0 every layer.
    if (ls.late_weights)
        for (size_t i = 0; i <= stages.size(); ++i) {
            GpuStage* st = i == 0 ? nullptr : stages[i - 1].get();
            const int dev = st != nullptr ? st->dev : primary_device;
            const int64_t lb = st != nullptr ? st->lb : 0, le = st != nullptr ? st->le : split_at.empty() ? g.n_layers : split_at[0];
            const strata::core::OnDevice on(dev);
            size_t before = 0, total_b = 0;   // what this card's load really costs, against what the search priced
            cudaMemGetInfo(&before, &total_b);
            if (st != nullptr ? !load_stage_weights(*st, lb, le, ls.wide_skip)
                              : !load_card_layers(wt, native_dense, layer_arenas, lb, le, err)) {
                if (st == nullptr) std::fprintf(stderr, "strata generate: layer split, CUDA0 weights: %s\n", err.c_str());
                return 1;
            }
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            if (multi_gpu) {
                // under-pricing is what put layers on a card that could not hold them (#1238); a little over-pricing is
                // by design (a granule per matrix runs ~0.8% high).  Past 5% the pricing has drifted from the loading.
                const uint64_t took = before > fb ? (uint64_t) (before - fb) : 0;
                const uint64_t priced = ls.carve_bytes((int) i, lb, le);
                if (priced < took || priced - took > took / 20)
                    std::fprintf(stderr, "strata generate: layer split, CUDA%d: WARNING the split search priced this "
                                         "card's weights at %llu MiB, it took %llu MiB\n", dev,
                                 (unsigned long long) (priced >> 20), (unsigned long long) (took >> 20));
            }
            std::fprintf(stderr, "strata generate: layer split: CUDA%d holds its weights; %.2f GiB free (its session "
                                 "follows)\n", dev, (double) fb / 1073741824.0);
        }
    return 0;
}

int Model::open_stage_caches(LoadState& ls) {
    nib_st.reserve(stages.size());   // (a stage's fill holds a reference to its entry)

    for (auto& stp : stages) {
        GpuStage& st = *stp;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // the drafter and the head are already allocated by now (they load above, before this), so what is left
        // to hold back is the windows - and `free_b` has already lost the drafter.
        int64_t room = open_stage_pages ? 0 : get_stage_room(st.dev, true, false);
        // THE LAYER SPLIT'S SPILL WALK, STEP 5: THE OUTPUT HEAD ON THE HOST, LAST.  The card that holds the head (the last stage) has no room for a working cache beside it: the head
        // (0.41 GiB) moves to mapped pinned host memory and every logits row reads it over PCIe (decode is slower, the start works).  Only a card that would otherwise refuse.
        if (!open_stage_pages && &st == last_st && st.head.loaded() && !st.head.on_host() && !o.vram_reserve_given &&
            !strata::settings().is_on("head-host-off", false) &&
            !strata::settings().is_on("spill-off", false) &&
            spill_discrete_gpu() &&
            room < strata::program::split_walk::kWorkingCacheSlots * (int64_t) lay.max_blob) {
            std::string herr;
            const uint64_t head_mib = st.head.weight_bytes() >> 20;
            if (st.head.to_host(herr)) {
                room = std::max<int64_t>(get_stage_room(st.dev, true, false), 0);
                std::fprintf(stderr, "strata generate: short of GPU memory: CUDA%d: the cache would have no room, so the output head (%llu MiB) moves to pinned host memory and is read over "
                                     "PCIe for every logits row: decode is slower; the room for experts is now %.2f GiB\n",
                             st.dev, (unsigned long long) head_mib, (double) room / 1073741824.0);
            } else {
                std::fprintf(stderr, "strata generate: short of GPU memory: CUDA%d: the output head stays in VRAM (%s)\n", st.dev,
                             herr.empty() ? "type or build not movable" : herr.c_str());
            }
        }
        const strata::core::OnDevice on(st.dev);
        if (!open_stage_pages) {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "strata generate: layer split, CUDA%d: %.2f GiB free of %.2f, room for experts %.2f GiB\n",
                         st.dev, (double) fb / 1073741824.0, (double) tb / 1073741824.0, (double) room / 1073741824.0);
        }
        std::vector<int64_t> sized;
        int64_t used = 0;
        for (const auto& pr : st.profile) {
            const int64_t b = native_pack ? strata::core::ExpertCache::slot_stride(
                                               (int64_t) nib::slot_bytes(pr.first), ls.slot_guard)
                                          : (int64_t) lay.max_blob;
            if (used + b > room) break;
            used += b;
            sized.push_back((int64_t) nib::slot_bytes(pr.first));
        }
        // #841: a stage's cache can fail to open with the VRAM free (the card's allocation is also charged to the
        // Windows commit, or the free figure ran high): it is tried again with 90% of the slots, up to 3 times, each
        // try said.  Nothing changes when the first open works.
        st.cache.set_slot_guard(ls.slot_guard);   // STRATA_MMQ_DIRECT: the stages' prompt MMQ reads their own slots
        // (with open_stage_pages `sized` is empty: the hook opened the cache, or `err` says why not)
        bool stage_open = open_stage_pages && open_stage_pages(st, err);
        for (int attempt = 0; !sized.empty(); ++attempt) {
            stage_open = native_pack ? st.cache.open_sized(sized, g.n_layers, g.n_expert, err)
                                     : st.cache.open((int64_t) sized.size(), g.n_layers, g.n_expert, (int64_t) lay.max_blob, err);
            if (stage_open || attempt >= 3) break;
            (void) cudaGetLastError();
            const size_t keep = sized.size() * 9 / 10;
            std::fprintf(stderr, "strata generate: layer split, CUDA%d expert cache: %s; trying %zu of %zu slots "
                                 "(try %d of 3)\n", st.dev, err.c_str(), keep, sized.size(), attempt + 1);
            if (keep == 0) break;
            st.cache.close();
            sized.resize(keep);
        }
        if (!stage_open) {
            std::fprintf(stderr, "strata generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                         sized.empty() && !open_stage_pages ? "no room" : err.c_str());
            return 1;
        }
        if (!open_stage_pages) {
            int64_t filled = 0;
            strata::core::NibbleCache& nib_c = nib_st.emplace_back();   // STRATA_EXPERT_NIBBLE: this stage's converted slots
            if (nib::any_on()) {
                int64_t conv = 0;
                for (const auto& pr : st.profile) conv += nib::layer(pr.first).on ? 1 : 0;
                if (conv > 0 && !nib_c.begin(st.cache, conv, err)) {
                    std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA%d: %s\n", st.dev, err.c_str());
                    return 1;
                }
            }
            for (const auto& pr : st.profile) {
                if (filled >= st.cache.slots()) break;
                const int32_t slot = st.cache.admit(pr.first, pr.second);
                if (slot == strata::core::kNotResident) break;
                const uint8_t* b = srcp->blob_stable(pr.first, pr.second);
                const bool nib_pair = nib_c.active() && nib::layer(pr.first).on;   // STRATA_EXPERT_NIBBLE
                if (b == nullptr || !(nib_pair ? nib_c.add(pr.first, pr.second, slot, b, err)
                                               : st.cache.fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(pr.first)))) {
                    std::fprintf(stderr, "strata generate: layer split, CUDA%d profile fill failed at pair %lld: %s\n",
                                 st.dev, (long long) filled, err.c_str());
                    return 1;
                }
                ++filled;
            }
            if (nib_c.active() && !nib_c.finish(err)) {
                std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA%d: %s\n", st.dev, err.c_str());
                return 1;
            }
            // (STRATA_EXPERT_NIBBLE: a converted slot holds 4-bit codes, not the blob's bytes - the 4-bit check below is its check)
            if (filled == 0 || (!nib::layer(st.profile[0].first).on &&
                                !st.cache.verify_slot(st.cache.slot_of(st.profile[0].first, st.profile[0].second),
                                                      srcp->blob_stable(st.profile[0].first, st.profile[0].second), err,
                                                      (int64_t) lay.blob_bytes(st.profile[0].first)))) {
                std::fprintf(stderr, "strata generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                             filled == 0 ? "nothing filled" : err.c_str());
                return 1;
            }
            if (nib_c.active() && nib_c.n > 0) {   // STRATA_EXPERT_NIBBLE: as CUDA0's above
                size_t c = 0;
                while (c < st.profile.size() && !nib::layer(st.profile[c].first).on) ++c;
                const auto& pc = st.profile[c];
                if (!nib_c.check(pc.first, pc.second, srcp->blob_stable(pc.first, pc.second), err)) {
                    std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA%d: %s\n", st.dev, err.c_str());
                    return 1;
                }
                std::set<int32_t> ls;
                for (const auto& pr : nib_c.pairs) ls.insert(pr.first);
                std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA%d: %lld slots of %zu layers transcoded to "
                                     "4-bit codes (%.2f s; every item round-tripped, every slot's GGUF blocks rebuilt and "
                                     "compared, slot hashes recorded); layer %d expert %d read back\n", st.dev,
                             (long long) nib_c.n, ls.size(), nib_c.seconds, (int) pc.first, (int) pc.second);
            }
            std::fprintf(stderr, "strata generate: layer split: CUDA%d runs layers %lld-%lld, expert cache %lld slots "
                                 "(%.2f GiB), %lld of its %zu profiled pairs; slot 0 verified\n",
                         st.dev, (long long) st.lb, (long long) (st.le - 1),
                         (long long) st.cache.slots(), st.cache.gib(),
                         (long long) filled, st.profile.size());
        }
    }
    if (multi_gpu)
        std::fprintf(stderr, "strata generate: layer split: CUDA0 runs layers 0-%lld\n", (long long) (split_at[0] - 1));
    return 0;
}

int Model::probe_split_start(LoadState&) {
    // ---- LAYER 2: exact startability probe on the live free figures.  Every session, cache and batch slot is
    // carved by now, so `cudaMemGetInfo` reads what serve's own_fits (5855-5869) will read.  Run serve's own
    // predicates on the chosen split: every participant must lend a 512-token chunk, or afford its own buffers
    // with the 512 MiB headroom.  Serve's live checks stay as the guard; this is the pre-flight confirmation.
    // STRATA_LAYER_SPLIT_PROBE=0 skips it.
    static const bool split_probe = strata::settings().is_on("layer-split-probe", true);
    if (multi_gpu && split_auto && split_probe && !split_at.empty()) {
        const int ns = (int) stages.size() + 1;
        const int64_t kPct = get_auto_lend_pct();
        const int64_t c = 512;
        bool probe_ok = true;
        int probe_dev = 0;
        int64_t probe_need = 0, probe_fb = 0, probe_slots = 0, probe_est = 0;
        for (int i = 0; i < ns; ++i) {
            const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
            const strata::core::OnDevice on(dev);
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            const strata::core::ExpertCache& xc = i == 0 ? xcache : stages[(size_t) i - 1]->cache;
            const uint64_t cn = strata::prefill::Prefill::bytes_needed(g, i == 0 ? ss : stages[(size_t) i - 1]->ss, c);
            const int64_t slots = xc.slots();
            const uint64_t avg = slots > 0 ? xc.bytes() / (uint64_t) slots
                                           : (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
            const int64_t slots_est = (int64_t) (((cn + 255) / 256 * 256 + avg - 1) / avg);
            const bool lends = slots > 0 && slots_est > 0 && slots_est + kLendKeep <= slots && slots_est * 100 <= kPct * slots;
            if (lends) continue;
            if ((int64_t) cn + (512ll << 20) > (int64_t) fb) {
                probe_ok = false; probe_dev = dev; probe_need = (int64_t) cn; probe_fb = (int64_t) fb;
                probe_slots = slots; probe_est = slots_est;
                break;
            }
        }
        if (probe_ok) {
            std::fprintf(stderr, "strata generate: layer split auto: L2 probe: the split is startable on the live free figures\n");
        } else {
            std::fprintf(stderr, "strata generate: layer split auto: L2 probe: CUDA%d cannot start the prompt path: "
                                 "a 512-token chunk needs %lld MiB of its own buffers (+512 MiB headroom) with %lld MiB "
                                 "free, and its %lld-slot cache cannot lend it (needs %lld slots)\n",
                         probe_dev, (long long) (probe_need >> 20), (long long) (probe_fb >> 20),
                         (long long) probe_slots, (long long) probe_est);
            std::fprintf(stderr, "strata generate: to make room: a smaller --max-context, --prefill 512, a smaller "
                                 "--vram-reserve-mib, an explicit --layer-split, or close other programs using the GPU\n");
        }
    }
    return 0;
}

bool Model::load_stage_weights(GpuStage& st, int64_t lb, int64_t le, const std::set<std::string>& wide_skip) {
    uint64_t pool_s = 0;
    void* arena_s = nullptr;
    if (!strata::core::WeightTable::pool_bytes(o.pack, pool_s, err, &wide_skip)) {
        std::fprintf(stderr, "strata generate: %s\n", err.c_str());
        return false;
    }
    if (strata::core::allocate_device(&arena_s, pool_s,
        {"weights", "Device allocations", "Dense weight arena"}) != cudaSuccess ||
        !st.wt.load(o.pack, arena_s, pool_s, err, &wide_skip) ||
        !load_card_layers(st.wt, st.dense, st.layer_arenas, lb, le, err)) {
        cudaGetLastError();
        size_t free_b = 0, total_b = 0;   // #486: what that card had free
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "strata generate: layer split, CUDA%d weights: %s (%llu MiB of %llu MiB free on that "
                             "card)\n", st.dev, err.empty() ? "the weight arena does not fit" : err.c_str(),
                     (unsigned long long) (free_b >> 20), (unsigned long long) (total_b >> 20));
        {   // #3797: every card of the run, and who else is on it
            std::vector<int> report_devs;
            int cur = 0;
            if (cudaGetDevice(&cur) == cudaSuccess) report_devs.push_back(cur); else (void) cudaGetLastError();
            for (const int d : split_devs) report_devs.push_back(d);
            print_startup_gpu_report(report_devs);
        }
        return false;
    }
    std::fprintf(stderr, "strata generate: layer split: CUDA%d loads the dense weights of layers %lld-%lld only\n",
                 st.dev, (long long) lb, (long long) le - 1);
    return true;
}

int64_t Model::get_stage_room(int dev, bool later, bool drafter, bool search) const {
    const strata::core::OnDevice on(dev);
    size_t fb = 0, tb = 0;
    if (const cudaError_t e = cudaMemGetInfo(&fb, &tb); e != cudaSuccess)
        std::fprintf(stderr, "strata generate: layer split: CUDA%d free memory: %s\n", dev < 0 ? 0 : dev,
                     cudaGetErrorString(e));
    // strata-qwen4 lends each prompt its buffers from the card's page pool (paged_model.cpp), so its cards keep no
    // reserve for them
    const int64_t pf = search ? 0 : split_pf_mib;
    // what a later stage allocates after its cache and nothing prices (cuBLAS, the modules and the MMQ pool the prompt path warms up, ~250 MiB measured): the single card prices
    // it (kLateAllocMib, #4474); a stage did not, and two 16 GB cards ended a start with 131 MiB free and ran out of memory in the first long prompt.  Not under STRATA_DEFAULTS=026.
    const int64_t late_alloc = later && !strata::defaults_026() ? strata::program::split_walk::kStageLateAllocMib : 0;
    const int64_t base_reserve =
        (later && o.vram_reserve_later_mib >= 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib) + late_alloc;
    strata::program::stage_reserve::Inputs rin;
    rin.base_reserve_mib = base_reserve;
    rin.prompt_buffers_mib = pf;
    rin.later = later;
    rin.drafter = drafter;
    return strata::program::stage_reserve::room_bytes((int64_t) fb, rin);
}

}  // namespace strata::qwen38
