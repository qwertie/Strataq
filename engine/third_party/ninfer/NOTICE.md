# ninfer, Apache License 2.0

`engine/src/models/qwen38/kernels/cuda/qsa_prompt_union.cuh`, and in `engine/src/models/qwen38/prefill/` the pipeline of
`gdn_prompt.cu` and the kernel form of `narrow_residual.cu`, are adapted from
[ninfer](https://github.com/Neroued/ninfer) by Neroued and the ninfer contributors, through
[Basalt-Ampere](../basalt-ampere/NOTICE.md), which ported it first:

- `src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/block_union.cu`: eight neighbouring queries walk the union of the
  4-cell blocks they selected.
- Its staging and softmax helpers (`sparse_gqa/tile.cuh`, `cache.cuh`, `compact.cuh`).

Changed: the walk's arithmetic (Basalt-Ampere's for int8 K/V on cards before compute capability 9.0, and one for FP16
K/V like it), K/V in the page pool's units, and what happens to queries whose union is too wide.

The license is in [LICENSE](LICENSE).
