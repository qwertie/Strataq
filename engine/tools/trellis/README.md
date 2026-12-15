# Trellis encoder (research)

An encoder for the trellis expert formats that Strata decodes: TQ2_T, TQK6 and TQK7 (from agentionai's llama.cpp
fork), and two experimental lower rates written for the DeepSeek-V4.1-Flash compression plan, K5 (22 bytes per 128
weights, 1.375 bpw) and K4 (18 bytes, 1.125 bpw). K5 and K4 come in two versions:

- TQK5X / TQK4X (ids 224 / 225, version 2) use a computed codebook: two LCG words per state, masked into four fp16
  (`engine/src/common/kernels/cpu/tq_computed.hpp`). It needs no table lookups in a GEMV. On real DeepSeek expert
  tensors it costs 0.02 to 0.04 dB against the table (K5 7.07 against 7.10 dB, K4 5.61 against 5.63).
- TQK5T / TQK4T (226 / 227, version 1) use the fork's hashed point table, as the fork's own types do.

The engine decodes all of them on the CPU (`engine/include/strata/common/kernels/cpu/tq_cpu.hpp`) and in DeepSeek's
GPU kernels (`engine/src/models/deepseekv41/ds4_tq.cu`).

`tqenc_test.cpp` checks the encoder bit for bit against the decoder and its scalar, AVX2 and AVX-512 kernels.
`tqenc_hip.cpp` runs the same search on a GPU (HIP, gfx1201) with bit-identical blocks, about 20 M weights/s on one
R9700.

Build and test in `engine/` (Linux x86-64, g++ with AVX2; the GPU part needs ROCm):

    sh tools/trellis/build.sh test && build-tqenc/tqenc_test          # --quick skips the quality table
    sh tools/trellis/build.sh hip  && HIP_VISIBLE_DEVICES=3 build-tqenc/tqenc_hip_test

`build.sh hip` compiles `tqenc.cpp` with g++ on purpose: under hipcc, `ggml-common-tq.h` turns its codebook into a
`__device__` variable and the host side reads zeros. `build.sh lib` builds `libtqenc.so` with the C API; its Python
wrapper was removed with Strata's Python programs.

## Format facts the encoder relies on (checked against the decoder, not the comments)

* A block is `{fp16 d; 4K bytes}` for 128 weights: 32 steps, step t gives weights 4t..4t+3.
* State of step t: 15 bits. TQK: the 16-bit window of the stream at bit `(31 - t) K` (LSB first, circular modulo
  32 K bits), masked to 15 bits. TQ2_T: `(qs[(t+31)%32] << 8 | qs[t]) & 0x7fff`.
* Weights of a step: `x = state * 0x9e3779b1`, the two codebook points `lut[x >> 21]` and `lut[(x >> 10) & 2047]`,
  times d. The decoder's table is `round(fp16 * 8192)`; the encoder uses that table, so its reconstruction is the
  decoder's, bit for bit.
* A legal stream is any byte string (every state is a window of the same circular stream); tail-biting only matters
  to the search.
* K5 and K4 are the TQK rule with K = 5 and 4. Nothing else changes (hash, codebook, mask, bit order, scale),
  except that the X versions take a state's weights from the computed codebook instead of the hash and `lut`.
