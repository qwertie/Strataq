# src/common/kernels/

Device and CPU kernels that work for any model, with their parity tests and benches beside them. Headers:
`engine/include/strata/common/kernels/`.

- `cuda/`: the GPU kernels for decode (GEMVs, dequantizers, activation quantization, rope, the sampler, the MoE
  router, elementwise operations).
- `cpu/`: the CPU expert kernels (AVX1, AVX2, AVX-512), the expert layout and the CPU expert pool.
- `prefill/`: the prompt path's GEMMs (cuBLAS, hipBLASLt, rocBLAS, RDNA3 WMMA) and its expert products, including
  llama.cpp's MMQ (built on ggml's headers, so exempt from the `gpu::` stand-in rule:
  `tools/source-rules/gpu-calls.test.ts`).

Kernels take the model's sizes as arguments. A few keep a compiled maximum instead, such as the CPU expert path's
widths in `cpu/expert.hpp`, sized by the largest compiled model shape; `expert_layout_load` checks a loaded model
against them.
