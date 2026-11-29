"""Checks that shared and model code makes the GPU runtime's copies, waits, events and streams through the stand-ins
of include/strata/base/gpu/runtime_calls.hpp (docs/ARCHITECTURE.md, "Rules for new code"), so that a tool watching
those calls sees all of them.

    python -m pytest tests/architecture
"""
from __future__ import annotations

import re

from cpp_sources import iter_cpp_code, strip_comments_and_strings

LAYERS = ("src/common", "src/models", "include/strata/common", "include/strata/models")
# Direct runtime calls (CUDA or HIP spelling) that have a stand-in
RAW_CALL = re.compile(r"(?<![\w.>])(?:::)?((?:cuda|hip)(?:Memcpy\w*|Memset\w*|(?:Device|Stream|Event)Synchronize|"
                      r"StreamWaitEvent|(?:Event|Stream)Query|(?:Event|Stream)(?:Create\w*|Destroy)|EventRecord|"
                      r"EventElapsedTime))\s*\(")
# Tests, parity and bench programs are not the engine: what they wait for is their own
TEST_PROGRAM = re.compile(r"_(test|parity|bench|screen|harness|hash)\.(cpp|cu)$")
EXEMPT_FILES = {
    "src/models/qwen36/q36ref.cu": "strata-q36ref, Qwen3.6's reference program",
    "src/models/deepseekv41/sampler_stat.inc": "ds4_sampler_stat's statistics harness",
    "src/models/deepseekv41/sampler_stat_main.cu": "ds4_sampler_stat's statistics harness",
    "include/strata/models/deepseekv41/hip_or_cuda.h": "the runtime the DeepSeek tests use, mapped onto CUDA",
    # llama.cpp's MMQ units, built on ggml's headers: HIP builds compile moe_mmq.cu with ggml's mapping of the CUDA
    # names (ggml-cuda/vendors/hip.h), not hip_compat, and that mapping lacks names runtime_calls.hpp uses
    # (cudaMemcpy2D, cudaEventCreate, ...); the CUDA-only w4a4 unit's target has ggml's include path, not Strata's
    "src/common/kernels/prefill/moe_mmq.cu": "built on ggml's HIP mapping, where runtime_calls.hpp does not compile",
    "src/common/kernels/prefill/mmq_nvfp4_w4a4.cu": "built on ggml's include path only",
}


def test_runtime_calls_go_through_the_stand_ins():
    problems = [f"{rel}: {call}" for rel, call in find_raw_calls()]
    assert not problems, "call strata::gpu's stand-in (include/strata/base/gpu/runtime_calls.hpp):\n" + "\n".join(
        problems)


def test_exempt_files_exist():
    missing = set(EXEMPT_FILES) - {rel for rel, code in iter_cpp_code(*LAYERS)}
    assert not missing, f"remove these from EXEMPT_FILES: {sorted(missing)}"


def test_rule_catches_calls():
    found = lambda text: [m.group(1) for m in RAW_CALL.finditer(strip_comments_and_strings(text))]
    assert found("CK(cudaMemcpyAsync(d, s, n, k, st)); ::cudaStreamSynchronize(st);") == [
        "cudaMemcpyAsync", "cudaStreamSynchronize"]
    assert found("hipStreamCreateWithPriority(&s, f, p); hipMemcpyFromSymbol(&v, HIP_SYMBOL(g), 4);") == [
        "hipStreamCreateWithPriority", "hipMemcpyFromSymbol"]
    assert found("gpu::copy_async(d, s, n, k, st); cudaGraphLaunch(g, st); cudaMalloc(&p, n);") == []
    assert found('// cudaMemcpy(d, s, n, k)\nerr = "cudaEventRecord(";  my_cudaMemset(p); obj.cudaMemset(p);') == []


def find_raw_calls():
    """Yields (file relative to the repository, call) for each direct runtime call outside the exemptions."""
    for rel, code in iter_cpp_code(*LAYERS):
        if TEST_PROGRAM.search(rel) or rel in EXEMPT_FILES:
            continue
        for call in sorted({m.group(1) for m in RAW_CALL.finditer(code)}):
            yield rel, call
