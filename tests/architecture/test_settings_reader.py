"""Checks that engine code reads and changes settings only through strata::settings() (docs/ARCHITECTURE.md, "One
settings reader"): no getenv, no environment writes and no readers of the old env.hpp in src/ or include/.

    python -m pytest tests/architecture
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CPP_SUFFIXES = {".cpp", ".cc", ".c", ".hpp", ".h", ".inc", ".inl", ".cu", ".cuh"}
# Calls that read or change the environment directly, and the readers and writers of the old env.hpp
ENV_CALL = re.compile(r"(?<![\w.>])(?:std::|::)?(?:strata::platform::)?"
                      r"(getenv|secure_getenv|_dupenv_s|_putenv_s|_putenv|"
                      r"putenv|setenv|unsetenv|env_text|is_env_on|is_env_off|env_int|env_i64|env_double|env_tri|"
                      r"set_env|unset_env)\s*\(")
COMMENT_OR_STRING = re.compile(
    r'R"(?P<delimiter>[^\s()\\]{0,16})\(.*?\)(?P=delimiter)"|'
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|(?<!\w)(?:u8|[uUL])?\'(?:\\.|[^\'\\\n])*\'', re.DOTALL)
# The reader itself
READER = {"include/strata/base/settings.hpp", "include/strata/base/platform/env.hpp"}
# Tests, parity and bench programs have their own knobs; src/split/ is sFNX, a separate third-party program
EXEMPT_NAME = re.compile(r"_(test|parity|bench|screen)\.(cpp|cu)$")
EXEMPT_FOLDERS = ("src/split/",)
# Files still to convert in step D-3 (docs/REFACTOR_PLAN.md#d-3-one-settings-reader). Remove each once it is.
NOT_YET_CONVERTED = {
    # src/base, src/common, src/core, src/models/common
    "include/strata/base/gpu/dma_batch.hpp",
    "include/strata/base/gpu/emulate.hpp",
    "include/strata/base/gpu/pin_budget.hpp",
    "include/strata/base/gpu/pinned_ring.hpp",
    "include/strata/base/gpu/sm120_series.hpp",
    "include/strata/base/gpu/sm75_series.hpp",
    "include/strata/base/platform/commit.hpp",
    "include/strata/base/platform/os.hpp",
    "include/strata/common/experts/uma_cache.hpp",
    "include/strata/common/kernels/coupled_draft.hpp",
    "include/strata/common/kernels/expert_nibble.hpp",
    "include/strata/common/kernels/fuse_decode.hpp",
    "include/strata/common/kernels/spec_prob.hpp",
    "include/strata/common/serve/gpu_fatal.hpp",
    "include/strata/common/spec/window_planner.hpp",
    "include/strata/common/spec/window_rule.hpp",
    "include/strata/common/state/restore_points.hpp",
    "include/strata/core/amd_community.hpp",
    "include/strata/core/defaults_026.hpp",
    "include/strata/core/dispatch_stats.hpp",
    "include/strata/core/gfx12_extra.hpp",
    "include/strata/core/run_manifest.hpp",
    "src/base/gpu/device.cu",
    "src/base/gpu/pinned.cu",
    "src/base/gpu/vmm.cpp",
    "src/base/platform/direct_file.cpp",
    "src/base/platform/io_priority.cpp",
    "src/base/platform/memory.cpp",
    "src/common/experts/ram_tier.cpp",
    "src/common/kernels/cpu/expert.cpp",
    "src/common/kernels/cpu/expert_layout.cpp",
    "src/common/kernels/cpu/iq_avx1.cpp",
    "src/common/kernels/cpu/iq_avx2.cpp",
    "src/common/kernels/cpu/iq_avx512.cpp",
    "src/common/kernels/cpu/native_expert.cpp",
    "src/common/kernels/cpu/nvfp4_avx2.cpp",
    "src/common/kernels/cpu/nvfp4_avx512.cpp",
    "src/common/kernels/cpu/pool.cpp",
    "src/common/kernels/cpu/q2_avx1.cpp",
    "src/common/kernels/cpu/q2_avx2.cpp",
    "src/common/kernels/cpu/tq_cpu.cpp",
    "src/common/kernels/cuda/dequant_bf16.cu",
    "src/common/kernels/cuda/elementwise.cu",
    "src/common/kernels/cuda/iq_kernels.cu",
    "src/common/kernels/cuda/native_bf16.cu",
    "src/common/kernels/cuda/native_mmvq.cu",
    "src/common/kernels/cuda/q8_sm60.cuh",
    "src/common/kernels/cuda/quantize_act.cu",
    "src/common/kernels/cuda/router_top10.cu",
    "src/common/kernels/cuda/sampler.cu",
    "src/common/kernels/cuda/window_ops.cu",
    "src/common/kernels/prefill/gemm.cu",
    "src/common/kernels/prefill/mmq_kq_loader.cpp",
    "src/common/kernels/prefill/moe_f16_common.cuh",
    "src/common/kernels/prefill/moe_fused.cu",
    "src/common/kernels/prefill/moe_fused_iq.cu",
    "src/common/kernels/prefill/moe_iq4_w4a8.cu",
    "src/common/kernels/prefill/moe_mmq.cu",
    "src/common/kernels/prefill/wmma_gemm.cu",
    "src/common/serve/paged_start.cpp",
    "src/common/state/conversation_file.cpp",
    "src/core/arch_defaults.cpp",
    "src/core/expert_cache.cpp",
    "src/core/expert_source.cpp",
    "src/core/nv_defaults.cpp",
    "src/core/peer_experts.cpp",
    "src/core/remote_experts.cpp",
    "src/models/common/kernels/cuda/s2_expert_grouped.cu",
    # Qwen3.8
    "include/strata/models/qwen38/dflash2.hpp",
    "include/strata/models/qwen38/options.hpp",
    "include/strata/models/qwen38/prefill/kva.hpp",
    "src/models/qwen38/conversation_copy.hpp",
    "src/models/qwen38/conversation_snapshot.cpp",
    "src/models/qwen38/conversation_state.cpp",
    "src/models/qwen38/dflash2.cpp",
    "src/models/qwen38/kernels/cuda/dflash2.cu",
    "src/models/qwen38/kernels/cuda/fused_gr.cu",
    "src/models/qwen38/kernels/cuda/gr.cu",
    "src/models/qwen38/kernels/cuda/kv_q8.cu",
    "src/models/qwen38/kernels/cuda/native_rope.cu",
    "src/models/qwen38/kernels/cuda/qsa_decode_attn.cu",
    "src/models/qwen38/kernels/cuda/qsa_pattn.cu",
    "src/models/qwen38/kernels/cuda/qsa_prompt_attn.cu",
    "src/models/qwen38/kernels/cuda/qsa_select.cu",
    "src/models/qwen38/kernels/cuda/shared_expert.cu",
    "src/models/qwen38/kernels/cuda/verify_kernels.cu",
    "src/models/qwen38/kernels/ngram.cpp",
    "src/models/qwen38/layer.cpp",
    "src/models/qwen38/model.cpp",
    "src/models/qwen38/mtp.cpp",
    "src/models/qwen38/native_dense.cpp",
    "src/models/qwen38/native_head.cpp",
    "src/models/qwen38/options.cpp",
    "src/models/qwen38/paged_model.cpp",
    "src/models/qwen38/prefill/gdn_chunk.cu",
    "src/models/qwen38/prefill/gdn_harness.cu",
    "src/models/qwen38/prefill/kernels.cu",
    "src/models/qwen38/prefill/mmq_resident_sort.hpp",
    "src/models/qwen38/prefill/moe_ws.cu",
    "src/models/qwen38/prefill/prefill.cpp",
    "src/models/qwen38/session.cpp",
    "src/models/qwen38/session_identity.cpp",
    "src/models/qwen38/verify.cpp",
    # DeepSeek V4.1
    "src/models/deepseekv41/ds4_checkpoints.cu",
    "src/models/deepseekv41/ds4_cpu_lane.cu",
    "src/models/deepseekv41/ds4_engram_io.hpp",
    "src/models/deepseekv41/ds4_experts_rule.hpp",
    "src/models/deepseekv41/ds4_gg_cpu.cpp",
    "src/models/deepseekv41/ds4_gguf.cu",
    "src/models/deepseekv41/ds4_gguf_cpu.cpp",
    "src/models/deepseekv41/ds4_iq.cu",
    "src/models/deepseekv41/ds4_iq_hip.inc",
    "src/models/deepseekv41/ds4_iq_hip_r.inc",
    "src/models/deepseekv41/ds4_kernels.cu",
    "src/models/deepseekv41/ds4_launch.h",
    "src/models/deepseekv41/ds4_load.cu",
    "src/models/deepseekv41/ds4_model.cu",
    "src/models/deepseekv41/ds4_model_impl.hpp",
    "src/models/deepseekv41/ds4_pool.hpp",
    "src/models/deepseekv41/ds4_prefill.cu",
    "src/models/deepseekv41/ds4_tq.cu",
    "src/models/deepseekv41/ds4_verify.cu",
    "src/models/deepseekv41/vendor/exl3.cu",
    "src/models/deepseekv41/vendor/exl3_cpu.cpp",
    # Qwen3.6
    "src/models/qwen36/q36_engine.cu",
}


def test_settings_are_read_through_the_reader():
    problems = [f"{rel}: {call}" for rel, call in find_env_calls() if rel not in NOT_YET_CONVERTED]
    assert not problems, "read settings with strata::settings() (include/strata/base/settings.hpp):\n" + "\n".join(
        problems)


def test_not_yet_converted_files_still_need_it():
    assert not NOT_YET_CONVERTED - {rel for rel, call in find_env_calls()}, "remove these from NOT_YET_CONVERTED"


def test_rule_catches_calls():
    found = lambda text: [m.group(1) for m in ENV_CALL.finditer(COMMENT_OR_STRING.sub(" ", text))]
    assert found('const char* v = std::getenv("X");') == ["getenv"]
    assert found('if (strata::platform::is_env_on("X")) set_env("Y", "1");') == ["is_env_on", "set_env"]
    assert found('settings().is_on("X", false); s.text("getenv(");  // getenv("X")') == []
    assert found("my_getenv(x); obj.setenv(x);") == []
    assert found('auto s = R"tag("getenv(x))tag"; getenv("X");') == ["getenv"]
    assert found('char c = \'"\'; getenv("X");') == ["getenv"]
    assert found('get/* separate tokens */env("X");') == []
    assert found("int n = 1'000; getenv(x); int m = 2'000;") == ["getenv"]


def find_env_calls():
    """Yields (file relative to the repository, call) for each direct environment call outside the exemptions."""
    for top in ("src", "include"):
        for path in sorted((ROOT / top).rglob("*")):
            rel = path.relative_to(ROOT).as_posix()
            if (path.suffix not in CPP_SUFFIXES or rel in READER or EXEMPT_NAME.search(rel)
                    or rel.startswith(EXEMPT_FOLDERS)):
                continue
            text = COMMENT_OR_STRING.sub(" ", path.read_text(encoding="utf-8", errors="replace"))
            for call in sorted({m.group(1) for m in ENV_CALL.finditer(text)}):
                yield rel, call
