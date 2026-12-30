# Basalt-Ampere, MIT

Parts of the GPU kernels are adapted from [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere), the RTX 30 series
fork of [Basalt](https://github.com/jesdga95/basalt):

- `src/common/kernels/cuda/native_q8_0_mma.cu`: Q8_0 products on int8 tensor cores with masked operands, whose sums
  replay the plain kernel's order.
- `src/common/kernels/cuda/q8_0_screen.cu`: the 2-bit copy of an output layer, its fit and its scoring.
- `src/common/kernels/cuda/whole_row_experts.cu`: grouped experts that load whole rows of weights at once.
- `src/models/qwen38/kernels/cuda/qsa_prompt_union.cuh`: the prompt attention in which eight neighbouring queries
  read their cells once, which Basalt adapted from ninfer (Apache-2.0, `third_party/ninfer/NOTICE.md`).
- `src/models/qwen38/prefill/gdn_prompt.cu`: a prompt's delta-net layers in steps of 16 tokens on the tensor cores, which
  Basalt adapted from Infernix (Apache-2.0) and ninfer (Apache-2.0, `third_party/ninfer/NOTICE.md`).
- `src/models/qwen38/prefill/narrow_residual.cu`: the hyper-connection write and read of BF16 residual rows, whose form is
  ninfer's (Apache-2.0).
- `src/common/kernels/prefill/moe_mxfp4_i8.cu`: a prompt's MXFP4 experts on int8 tensor cores, read where they are.

MIT License

Copyright (c) 2026 Jesús Gulfo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
