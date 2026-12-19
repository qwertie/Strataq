# third_party/strata-ggml: the ggml sources Strata's engine builds, frozen

Strata's engines build **ggml-base** and **ggml-cpu** (CPU expert pool, activation quantizers, start-up checks, the
DeepSeek CPU lane) and, on CUDA and HIP, **llama.cpp's ggml-cuda MMQ kernels** (the prompt path's expert products:
`strata_mmq`, `libstrata_kq`). This folder holds exactly those sources, copied from llama.cpp, so an engine build
needs no network and no llama.cpp download.

pin: f863e4313525bee97d44bd79749cb347f129d511

Upstream: https://github.com/ggml-org/llama.cpp (the `ggml/` folder at that commit: llama.cpp's build `b13524`,
Sat Dec 19 2026). Licence: MIT, Copyright (c) 2023-2026 The ggml authors, in `LICENSE` beside this file (a copy of
llama.cpp's `LICENSE`). The same pin is in `third_party/ggml/VERSION.txt` and in `third_party/llama.cpp.commit`, which
the picture reader's llama.cpp download follows; `tools/source-rules/vendored-ggml.test.ts` compares the three.

**ggml-cuda is kept at an older commit**, `3cf03257f219afbe7334045ff7c6a06ac68c627d` (Sun Sep 20 2026), the pin of
the whole folder until December 2026. See "The MMQ kernels stay at 3cf03257" below.

The tree keeps llama.cpp's layout (`ggml/include`, `ggml/src/...`), so `third_party/strata-ggml` can stand in for a
llama.cpp checkout: the CMake files take `${root}/ggml` and nothing else. `-DSTRATA_GGML_DIR=<llama.cpp checkout>`
still builds from such a checkout instead of this folder. A CUDA build (or a HIP build with `STRATA_PREFILL_MMQ`)
then compiles that checkout's ggml-cuda too, which works only with the MMQ interface of `3cf03257`.

## What is here and what is not

- **Here, at the pin:** ggml-base (`ggml.c`, `ggml.cpp`, `ggml-alloc.c`, `ggml-backend.cpp`, `ggml-backend-meta.cpp`,
  `ggml-opt.cpp`, `ggml-threading.*`, `ggml-quants.*`, `gguf.cpp`, the headers) and ggml-cpu for x86 and Arm
  (`ggml-cpu/*`, `ggml-cpu/amx`, `ggml-cpu/tiled`, `ggml-cpu/arch/{x86,arm}`).
- **Here, at `3cf03257`:** from ggml-cuda only what MMQ compiles: `common.cuh`, `mma.cuh`, `mmq*.cuh`,
  `quantize.cu/.cuh`, `vecdotq.cuh`, `vendors/{cuda,hip}.h` and the MMQ instances for the formats Strata ships (Q2_0,
  IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS, Q8_0, Q5_0, Q4_K, Q5_K, Q5_1, Q6_K).
- **Not here:** every other backend (CUDA's other kernels, HIP, Metal, SYCL, Vulkan, ...), the backend registry
  (`ggml-backend-reg.cpp`), other CPU architectures (PowerPC, s390x, RISC-V, LoongArch, Wasm), KleidiAI, llamafile,
  the CPU feature probe for dynamic backends, tests, examples. Options for them (`GGML_CPU_KLEIDIAI`,
  `GGML_LLAMAFILE`, `GGML_BACKEND_DL`, `GGML_CPU_ALL_VARIANTS`) are not supported by this tree.
- **llama.cpp itself** (the picture reader's mtmd) is not here: `strata-vision` is built from a llama.cpp download at
  the same pin (`Build-engine`, `tools/vision`).

## The MMQ kernels stay at 3cf03257

Between `3cf03257` and the pin llama.cpp rewrote MMQ's scheduler and its interface: the expert groups of a MoE
product are passed as a list of column tiles (`ggml_cuda_mm_id_tile_spec`) instead of `expert_bounds`, the caller
picks the tile width (`J_best`), the tile configurations take the activations' precision, and the quantizers take the
activations' type. Strata's prompt path is written against the old interface in four places: the call site
(`src/common/kernels/prefill/moe_mmq.cu`), the pointer-table copy of the scheduler (`moe_mmq_tab.cuh`), the W4A8
kernel that gives MMQ's bits (`moe_iq4_w4a8.cu`) and the trellis patches of `ggml-cuda-tq/`. Moving them changes the
NVIDIA prompt path's results and speed, so it is a project of its own, with its own measurements.

Until then the files of `ggml/src/ggml-cuda/` are `3cf03257`'s, byte for byte (`kept` in the manifest), compiled
against the pin's headers (`ggml/include`, `ggml/src/ggml-impl.h`, `ggml/src/ggml-common.h`). They needed no edit for
that. HIP release builds do not compile them (`STRATA_PREFILL_MMQ` is off).

## Strata edits (every file that differs from its llama.cpp commit is listed as `edited` in the manifest below)

1. `ggml/CMakeLists.txt` and `ggml/src/CMakeLists.txt`: trimmed to build ggml-base and the CPU backend only (the
   `ggml` umbrella library, the other backends' options and `ggml_add_backend` calls, the all-variants CPU build,
   tests, examples, install rules and the CMake package are removed; the options and flags that ggml-base and ggml-cpu
   read are unchanged).

2. **The trellis (Gyro) MMQ types: `ggml/src/ggml-cuda-tq/`.** Patched copies of headers of this tree, as plain
   files. The pristine files in `ggml/src/ggml-cuda/` and `ggml/include/` are NOT edited: the regular formats'
   instances, `libstrata_kq` and the W4A4 unit are compiled from the pristine headers, and only the trellis build sees
   these. `strata_mmq` puts this folder (and its `include/`) first on its include path, and compiles `quantize.cu`
   and the six trellis instances from it.
   - `patched` (the counterpart plus added lines): `include/ggml.h` (six enumerators `GGML_TYPE_TQ2_T = 144`,
     `TQK6 = 145`, `TQK7 = 146`, `TQP5 = 147`, `TQP6 = 148`, `TQP7 = 149`, and `GGML_TYPE_COUNT` raised from 144 to
     150: see the note below), `mmq.cuh` (the six types routed like IQ2_XS: `case` labels in the tile-size, vec-dot
     and write-back selectors, the `ggml_cuda_mmq_load_tiles_tq` loader entry, six `extern DECL_MMQ_CASE` lines),
     `mmq-load-tiles.cuh` (`#include "tq-mmq-tiles.cuh"` at the end),
     `mmq-config-{ampere,cdna,gcn,pascal-dp4a,pascal-older,rdna2,rdna3-5,rdna3,rdna4}.cuh` (every
     `CASE(GGML_TYPE_IQ2_XS, ...)` line gets a copy per trellis type; `mmq-config-blackwell.cuh` has no IQ2_XS case
     and is not copied).
   - `copy` (verbatim): `quantize.cu`, `quantize.cuh`, `mmq-vec-dot.cuh` (they include `mmq.cuh` by name) and, in
     `include/`, `ggml-alloc.h`, `ggml-backend.h`, `ggml-cpp.h`, `ggml-cpu.h`, `ggml-cuda.h`, `ggml-opt.h`, `gguf.h`
     (they include `ggml.h` by name). A quoted include resolves next to the including file first, so each of them has
     to sit beside the patched header it includes, or the pristine one comes in a second time.
   - `added`: `tq.cuh` and `tq-mmq-tiles.cuh` (from the agentionai fork, MIT; `tq.cuh` includes
     `third_party/ggml/ggml-common-tq.h` and `src/kernels/cuda/tq_lut_i8.cuh` by relative path) and
     `template-instances/mmq-instance-{tq2_t,tqk6,tqk7,tqp5,tqp6,tqp7}.cu`.

   **The type ids.** The trellis ids 144-149 are the fork's, and Gyro's files carry them. llama.cpp's own types
   stopped at 43 until `dc93509ad` (Dec 14 2026) added `GGML_TYPE_PTQ1_0 = 143`, which made `GGML_TYPE_COUNT` 144:
   the same number as `GGML_TYPE_TQ2_T`. MMQ marks "no tile configuration" with `GGML_TYPE_COUNT`, so the patched
   `ggml.h` raises the count to 150 for the trellis build. A llama.cpp type numbered 144 or above would collide with
   Gyro's files themselves; look for one before the next pin move.

   The scheduler region of the pristine `mmq.cuh` (`mul_mat_q_process_tile` to `DECL_MMQ_CASE`) is what
   `src/common/kernels/prefill/moe_mmq_tab.cuh` mirrors; it is unedited, so STRATA_MMQ_TAB needs no fingerprint of it
   for this tree.

3. **The quant header has Strata's name.** `strata-quant-common.h` is one line that includes
   `third_party/ggml/ggml-common.h` (llama.cpp's `ggml/src/ggml-common.h` at the pin with one Strata edit:
   `GGML_COMMON_IMPL_METAL` also opens `iq1s_grid`). `ggml/src/ggml-common.h` of this tree stays llama.cpp's own.

## Updating

There is no routine update: the pins are the commits the packs, the tests and the release builds were checked
against. To move the pin of ggml-base and ggml-cpu: copy the listed `upstream` files from the new commit (and any file
its `ggml/src/CMakeLists.txt` or `ggml-cpu/CMakeLists.txt` newly names), redo the trim of the two `edited` CMake files,
copy `ggml/include/*.h` into `ggml-cuda-tq/include/` and patch its `ggml.h` again, update
`third_party/ggml/ggml-common.h`, `third_party/ggml/VERSION.txt` and `third_party/llama.cpp.commit`, and rewrite the
manifest (`sha256sum`). Then run the CPU checks, build CUDA and HIP, and compare the engines' answers
(`docs/DEVELOPING.md`). `tools/source-rules/vendored-ggml.test.ts` (part of `ctest` and of the source rules) fails
when a file here differs from its manifest line.

## Manifest

Each line: the kind, the file's SHA-256, the SHA-256 of the file it comes from, and the path.

- `upstream`: llama.cpp's file at the pin. `edited`: that file with a Strata edit.
- `kept`: llama.cpp's file at `3cf03257` (the second hash is that commit's file).
- `copy`, `patched`: a copy of the file of the same name in `ggml/src/ggml-cuda/` or `ggml/include/` of this tree,
  verbatim or with added lines (the second hash is that file's). `added`: no counterpart.

<!-- vendored-files:begin -->
```
# kind sha256 counterpart-sha256 path (relative to third_party/strata-ggml)
edited 58f7215aadd0fa1eaa30694b08fe6bf0a673d536a70e327e1208d98c7a64e063 d088c9b7dd32c2ebcaa4a69647e0c0e4c95e5ed2b8619081cd62f6330bb88c5e ggml/CMakeLists.txt
upstream 2ce33f6d3ec3587f985c853e7b36d1e44560fb495724502508e6936df46b1029 2ce33f6d3ec3587f985c853e7b36d1e44560fb495724502508e6936df46b1029 ggml/cmake/common.cmake
upstream d759012aa9a7ec0bc9b23a690d17bb42d56d839b2131d7ac3e65d45f764eac84 d759012aa9a7ec0bc9b23a690d17bb42d56d839b2131d7ac3e65d45f764eac84 ggml/include/ggml-alloc.h
upstream 9c6ae50c00c698b4433166dc2e938863c84245a57ab2db4c99601466d8b80482 9c6ae50c00c698b4433166dc2e938863c84245a57ab2db4c99601466d8b80482 ggml/include/ggml-backend.h
upstream bc15ba002c68685df23faae42df0d2b3d58032011f88b649021ab92485862c72 bc15ba002c68685df23faae42df0d2b3d58032011f88b649021ab92485862c72 ggml/include/ggml-cpp.h
upstream 316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e 316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e ggml/include/ggml-cpu.h
upstream 9cbfcea49f6da4d07f41dc22fa8dbf870825faaa2a68e34e65fe30ea6c41e042 9cbfcea49f6da4d07f41dc22fa8dbf870825faaa2a68e34e65fe30ea6c41e042 ggml/include/ggml-cuda.h
upstream 3586de1bc8a934b5c72339e2b6937b0641e8f149b512231e666f67de0736eea2 3586de1bc8a934b5c72339e2b6937b0641e8f149b512231e666f67de0736eea2 ggml/include/ggml-opt.h
upstream 08e576b8622d7b44f1c790ff0b64caa986c557e977c350a9e9df999ecd1ac159 08e576b8622d7b44f1c790ff0b64caa986c557e977c350a9e9df999ecd1ac159 ggml/include/ggml.h
upstream 108cb431b4e2c04e1ff1f1f21a8588a019da7d1f24ceca610d0d1ff0e24769fa 108cb431b4e2c04e1ff1f1f21a8588a019da7d1f24ceca610d0d1ff0e24769fa ggml/include/gguf.h
edited eb3fada415b6915331c0ac1e3078660de818616c9bb603e823483497ffad7bf1 60ab4946e57a46c121522dcd2cd5800217448fac5594d0ee0c1f045e0c307157 ggml/src/CMakeLists.txt
upstream 6bfd2babe2efe0ec67a3b5ac9baf99317c4430b1e83f2b989b0b39b31d3ecbdb 6bfd2babe2efe0ec67a3b5ac9baf99317c4430b1e83f2b989b0b39b31d3ecbdb ggml/src/ggml-alloc.c
upstream 559808cf0ebe3a29ad5e08c9dac6ea458d90261cc4bb9f02294fa7071c61648f 559808cf0ebe3a29ad5e08c9dac6ea458d90261cc4bb9f02294fa7071c61648f ggml/src/ggml-backend-impl.h
upstream 2ef07b6cb83b948a580c0949e765fd6400813687396bdaae4d8f1f31b3b316ae 2ef07b6cb83b948a580c0949e765fd6400813687396bdaae4d8f1f31b3b316ae ggml/src/ggml-backend-meta.cpp
upstream 2873cd0b70031ddbcf8ddf221dcde88d82fa855159b004f65e1636a8433861bb 2873cd0b70031ddbcf8ddf221dcde88d82fa855159b004f65e1636a8433861bb ggml/src/ggml-backend.cpp
upstream ff5e1db99778d9d418d88a289e25390dd125429e98c96bc92abf06503518a89d ff5e1db99778d9d418d88a289e25390dd125429e98c96bc92abf06503518a89d ggml/src/ggml-common.h
upstream b7890f7da9d88b4fecd9257b6e2157266551e0b5c9375edf7a10d6c84c57ede7 b7890f7da9d88b4fecd9257b6e2157266551e0b5c9375edf7a10d6c84c57ede7 ggml/src/ggml-cpu/CMakeLists.txt
upstream b6b653944b52deee542f96453a8b59a3703f97e03a03bf26f813eec8249e341e b6b653944b52deee542f96453a8b59a3703f97e03a03bf26f813eec8249e341e ggml/src/ggml-cpu/amx/amx.cpp
upstream 9d098ceee6a8114d4a660ff269064a27aa25b8a4f205d1e6984d17bec5104f0d 9d098ceee6a8114d4a660ff269064a27aa25b8a4f205d1e6984d17bec5104f0d ggml/src/ggml-cpu/amx/amx.h
upstream c694f6bb066a820b717f986914b0d112dca0d8d3a1e239e958fce30c864751c3 c694f6bb066a820b717f986914b0d112dca0d8d3a1e239e958fce30c864751c3 ggml/src/ggml-cpu/amx/common.h
upstream 0f95c80e0300eca3b3a3df07272042fee708425e19cd5f2c4cba7b253b26d226 0f95c80e0300eca3b3a3df07272042fee708425e19cd5f2c4cba7b253b26d226 ggml/src/ggml-cpu/amx/mmq.cpp
upstream bd33d0713b12daf9eedea1619dd715619baaa36b98c44ec754d532909d80933a bd33d0713b12daf9eedea1619dd715619baaa36b98c44ec754d532909d80933a ggml/src/ggml-cpu/amx/mmq.h
upstream 9f304612d19623aa83a61237da9d48e7bc530a0b25ed10fc6b0a6730bfa671c5 9f304612d19623aa83a61237da9d48e7bc530a0b25ed10fc6b0a6730bfa671c5 ggml/src/ggml-cpu/arch-fallback.h
upstream 676ea3fcf6ba8e7890a4de6e7fd60be9c428b10d543bd242a86728d3f273a37e 676ea3fcf6ba8e7890a4de6e7fd60be9c428b10d543bd242a86728d3f273a37e ggml/src/ggml-cpu/arch/arm/quants.c
upstream 0c4c9abe28a618ec3a729602034de3b86cdb7013b64f9fe713cf6da6a6f92808 0c4c9abe28a618ec3a729602034de3b86cdb7013b64f9fe713cf6da6a6f92808 ggml/src/ggml-cpu/arch/arm/repack.cpp
upstream f9ea484711512d9e04d30424593c532a9653af2168e54cdbd67bd1d568876cb6 f9ea484711512d9e04d30424593c532a9653af2168e54cdbd67bd1d568876cb6 ggml/src/ggml-cpu/arch/x86/quants.c
upstream af1230aadef2ed607c80fb64d960f539cf552714b2df28ef2ae95f5c6621dd56 af1230aadef2ed607c80fb64d960f539cf552714b2df28ef2ae95f5c6621dd56 ggml/src/ggml-cpu/arch/x86/repack.cpp
upstream 2df261aadce36a20f5e3bf6961d4ca27b8c2d461afc41488361ee6ad09c1730d 2df261aadce36a20f5e3bf6961d4ca27b8c2d461afc41488361ee6ad09c1730d ggml/src/ggml-cpu/binary-ops.cpp
upstream 5915519c4e2227db28239b2a5d3b8a5f9022730cc0ddb7880b24748ee78cd1f9 5915519c4e2227db28239b2a5d3b8a5f9022730cc0ddb7880b24748ee78cd1f9 ggml/src/ggml-cpu/binary-ops.h
upstream c36807121bb1452dfb1ab39a7b366bd49f454c49b43b1df4b7c54f038c824d49 c36807121bb1452dfb1ab39a7b366bd49f454c49b43b1df4b7c54f038c824d49 ggml/src/ggml-cpu/cmake/FindSIMD.cmake
upstream 930571eeed494c868a3b8feee79d6364278f22ac27d2586c9278663c393d5c21 930571eeed494c868a3b8feee79d6364278f22ac27d2586c9278663c393d5c21 ggml/src/ggml-cpu/common.h
upstream eb686732b5a50618c52679fc61651b3f6291b823a9f9cfa736ae290ba05c733e eb686732b5a50618c52679fc61651b3f6291b823a9f9cfa736ae290ba05c733e ggml/src/ggml-cpu/ggml-cpu-impl.h
upstream 8917010135e312504f834b590e324f79edd5ebdcafe1db761a022841c4e310e0 8917010135e312504f834b590e324f79edd5ebdcafe1db761a022841c4e310e0 ggml/src/ggml-cpu/ggml-cpu.c
upstream 1c014abae3d5c968acce9acc45c97038f64731db1b4a3a2217edf078d7df395e 1c014abae3d5c968acce9acc45c97038f64731db1b4a3a2217edf078d7df395e ggml/src/ggml-cpu/ggml-cpu.cpp
upstream e5cf5c8327f99ccb58461d8416e27bc38da01d9bd450e48f3df69bd34a81a47c e5cf5c8327f99ccb58461d8416e27bc38da01d9bd450e48f3df69bd34a81a47c ggml/src/ggml-cpu/hbm.cpp
upstream 340c84ac6a1c83d2218a15d6d71c1efb6ba1a5517162c2fde4baa0a9204af26b 340c84ac6a1c83d2218a15d6d71c1efb6ba1a5517162c2fde4baa0a9204af26b ggml/src/ggml-cpu/hbm.h
upstream 32189d9b1242cc2dd504a983cedcf8845ec1567526062ded2ff61e88f439b7a8 32189d9b1242cc2dd504a983cedcf8845ec1567526062ded2ff61e88f439b7a8 ggml/src/ggml-cpu/ops.cpp
upstream 4d59072371cfb04fe4d4081add65ec65c33677a9046000e47cea2f71a5083de5 4d59072371cfb04fe4d4081add65ec65c33677a9046000e47cea2f71a5083de5 ggml/src/ggml-cpu/ops.h
upstream 81089f7cb6d4dc0ef84f65e590da0065074a69545a4c3f0bcc9c52fb9a85c8ef 81089f7cb6d4dc0ef84f65e590da0065074a69545a4c3f0bcc9c52fb9a85c8ef ggml/src/ggml-cpu/quants.c
upstream 4fef37606456eafea46d0fde8aa79d4ed38b0619316e9b61c0fa1eef87a935c5 4fef37606456eafea46d0fde8aa79d4ed38b0619316e9b61c0fa1eef87a935c5 ggml/src/ggml-cpu/quants.h
upstream 7eab913f56d2aee7b424c7c47cf0d9eebf8f25b4866429b1e8f3ff4c7ca8f503 7eab913f56d2aee7b424c7c47cf0d9eebf8f25b4866429b1e8f3ff4c7ca8f503 ggml/src/ggml-cpu/repack.cpp
upstream d392cb13586c8c9177f6a0f75a75936882d09b9a70e6d989cedb3dd79f3c752a d392cb13586c8c9177f6a0f75a75936882d09b9a70e6d989cedb3dd79f3c752a ggml/src/ggml-cpu/repack.h
upstream 28750362e3aeb0e3d41263525fb5133dfa5f8d098d3a91b1ad6bf2dad7724e0f 28750362e3aeb0e3d41263525fb5133dfa5f8d098d3a91b1ad6bf2dad7724e0f ggml/src/ggml-cpu/simd-gemm.h
upstream 2faed5b0ec44ad4f05187db1fa2f67c4d6aecd9416897c81e6d7d419dca8f074 2faed5b0ec44ad4f05187db1fa2f67c4d6aecd9416897c81e6d7d419dca8f074 ggml/src/ggml-cpu/simd-mappings.h
upstream 26109b99d76339e1c58885f5d4af8e68dc864aa0c52611aed50cdd5244e20832 26109b99d76339e1c58885f5d4af8e68dc864aa0c52611aed50cdd5244e20832 ggml/src/ggml-cpu/tiled/tiled-kernel.cpp
upstream 0d729f5a6b4cd1584bd181fbc882e39f64fd41bf66ac1a9c009025d2b09ff23e 0d729f5a6b4cd1584bd181fbc882e39f64fd41bf66ac1a9c009025d2b09ff23e ggml/src/ggml-cpu/tiled/tiled-kernel.h
upstream ac4f0eec5770c277f04c3ec6232b33bc9fcddaaf3643ad682ed5c78c779b6c9d ac4f0eec5770c277f04c3ec6232b33bc9fcddaaf3643ad682ed5c78c779b6c9d ggml/src/ggml-cpu/tiled/tiled.cpp
upstream 684aaa5320e20eadfc799c8ce04c52bf7c0d32b323f395de59ce469bda254a72 684aaa5320e20eadfc799c8ce04c52bf7c0d32b323f395de59ce469bda254a72 ggml/src/ggml-cpu/tiled/tiled.h
upstream a85bd3ff50c91cb67d14221988544664dfe5975db0811b330dc4a2f385239de4 a85bd3ff50c91cb67d14221988544664dfe5975db0811b330dc4a2f385239de4 ggml/src/ggml-cpu/traits.cpp
upstream 26e1b41879091a663325848aa82a4023b459fd1e688b3b0e2a9bde3e72a3a764 26e1b41879091a663325848aa82a4023b459fd1e688b3b0e2a9bde3e72a3a764 ggml/src/ggml-cpu/traits.h
upstream 57a73a81b91473945040054a03bd921f1f77656d217e205cf8fd7f1e0acae7ad 57a73a81b91473945040054a03bd921f1f77656d217e205cf8fd7f1e0acae7ad ggml/src/ggml-cpu/unary-ops.cpp
upstream 280b7979055079d43bdde7790a7290bf04f75640481c59abc2364c46d6ac6d8e 280b7979055079d43bdde7790a7290bf04f75640481c59abc2364c46d6ac6d8e ggml/src/ggml-cpu/unary-ops.h
upstream feab63f2326348c89c6e9f2ad7b52e2f4012836b8c243d33bb01d10d4ac95b43 feab63f2326348c89c6e9f2ad7b52e2f4012836b8c243d33bb01d10d4ac95b43 ggml/src/ggml-cpu/vec.cpp
upstream c2b092e75ee0f94583c15b99cfd717abe36f10949214a1bf9c42a67e2c5e0057 c2b092e75ee0f94583c15b99cfd717abe36f10949214a1bf9c42a67e2c5e0057 ggml/src/ggml-cpu/vec.h
copy d759012aa9a7ec0bc9b23a690d17bb42d56d839b2131d7ac3e65d45f764eac84 d759012aa9a7ec0bc9b23a690d17bb42d56d839b2131d7ac3e65d45f764eac84 ggml/src/ggml-cuda-tq/include/ggml-alloc.h
copy 9c6ae50c00c698b4433166dc2e938863c84245a57ab2db4c99601466d8b80482 9c6ae50c00c698b4433166dc2e938863c84245a57ab2db4c99601466d8b80482 ggml/src/ggml-cuda-tq/include/ggml-backend.h
copy bc15ba002c68685df23faae42df0d2b3d58032011f88b649021ab92485862c72 bc15ba002c68685df23faae42df0d2b3d58032011f88b649021ab92485862c72 ggml/src/ggml-cuda-tq/include/ggml-cpp.h
copy 316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e 316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e ggml/src/ggml-cuda-tq/include/ggml-cpu.h
copy 9cbfcea49f6da4d07f41dc22fa8dbf870825faaa2a68e34e65fe30ea6c41e042 9cbfcea49f6da4d07f41dc22fa8dbf870825faaa2a68e34e65fe30ea6c41e042 ggml/src/ggml-cuda-tq/include/ggml-cuda.h
copy 3586de1bc8a934b5c72339e2b6937b0641e8f149b512231e666f67de0736eea2 3586de1bc8a934b5c72339e2b6937b0641e8f149b512231e666f67de0736eea2 ggml/src/ggml-cuda-tq/include/ggml-opt.h
patched 6e4c059cdc38efe14264bd37c32d47f8a5038af89fedbd183df28893743a3233 08e576b8622d7b44f1c790ff0b64caa986c557e977c350a9e9df999ecd1ac159 ggml/src/ggml-cuda-tq/include/ggml.h
copy 108cb431b4e2c04e1ff1f1f21a8588a019da7d1f24ceca610d0d1ff0e24769fa 108cb431b4e2c04e1ff1f1f21a8588a019da7d1f24ceca610d0d1ff0e24769fa ggml/src/ggml-cuda-tq/include/gguf.h
patched fc146a6d1287b6c9e01fe0e390c6fbabe0aa7a0f062380f4c26fd86873f2b03b 6de9336a6c2f65c0ad83cbe9303dcd03e8cbb6185d15346133a31421000f6408 ggml/src/ggml-cuda-tq/mmq-config-ampere.cuh
patched 744096c6086128407a2b8c4ad5994f5ed9a98c7977dca311e1cf8b5fe8836611 314eeb8453834723d5224012f692f70673f86ecc42d2b6d6f2005a0fad124dbc ggml/src/ggml-cuda-tq/mmq-config-cdna.cuh
patched 19c90807abaee501309ee99ae6a91d1880aa20e713165014d5ba8d5482866504 f669a723fc19d1e650de33a2852a10472a5773b0c8a3cd5b96662bc4fe6ebfe3 ggml/src/ggml-cuda-tq/mmq-config-gcn.cuh
patched f85e84fa318a00ed80e9cd58ef8a5f7b65855ebabc47bec36b32ab6ba72b5402 67a93b6d26d3e16e77fd285dd77e7cca7848fb0b0d68897c2ff1e8cc47102263 ggml/src/ggml-cuda-tq/mmq-config-pascal-dp4a.cuh
patched 6932666648bc61aa9047369d31d38434c0ff6d951859b1fc6caeaab7dc135eaa 48bae44f1f0e667fa02fb898859eb18c03961bdbadf53c1e22d98801ed70affe ggml/src/ggml-cuda-tq/mmq-config-pascal-older.cuh
patched 9a3bb03a0d3fa790c2efc8200ff621f2535b35dc75483a3d9c936e376ae2cb81 758be2a33b89018841f432c15cd63009ad212d71eae888a04b4535cb64941aa7 ggml/src/ggml-cuda-tq/mmq-config-rdna2.cuh
patched 42623e781e48459e4a13a50fa2fae32f04177bcfd5e0a15b32aa2d5a5693cf37 5243cb07aded29b0bd3254cf9f9856989f53b133a73874388282a35c3990f0cd ggml/src/ggml-cuda-tq/mmq-config-rdna3-5.cuh
patched 88494e82362ce340727a24ff6dc170535c16d338fe610f58d9728ed3901cb46a a1ac4f4fa799f2fb200ead23f3403bb0f729d41109b8967c6d76216768aae0cf ggml/src/ggml-cuda-tq/mmq-config-rdna3.cuh
patched 7b4c9f77993100968543353b1421d62d2e992cd0789508844075501420725de6 e40c9c5fe85607db07ae351dd6ca13c92caaa238e2a62d5134877d9fbcb5c645 ggml/src/ggml-cuda-tq/mmq-config-rdna4.cuh
patched 6a63ae04f6ca11e81be323ae3e7c94e5cbc84ce4a4cbb1933b1a20af3d279a94 f1adb201fa40087e294c40887e62f583f6a7adf40ddca542a735774742e0ae2c ggml/src/ggml-cuda-tq/mmq-load-tiles.cuh
copy 58e87f162ec6e4bd5d23e99aeac76f3dd0e13a6cdfe01165cae806b51fe9ae65 58e87f162ec6e4bd5d23e99aeac76f3dd0e13a6cdfe01165cae806b51fe9ae65 ggml/src/ggml-cuda-tq/mmq-vec-dot.cuh
patched 50e8bb69b1317a5131ae1df3ef22c7ae4587330855e0f09d7194a97913013899 50db23f5055af6e28c142fcb4c7fb16c51f7137184ebf8c0ca113ed88906851b ggml/src/ggml-cuda-tq/mmq.cuh
copy 71cd7baab62ee1f457d23ae648c381d18b9b1327ec34832f31463b14b81895b3 71cd7baab62ee1f457d23ae648c381d18b9b1327ec34832f31463b14b81895b3 ggml/src/ggml-cuda-tq/quantize.cu
copy 112e190a096e1fa68d4c72ca2a450cb202586e3f2919c884f3e3316a8d5c57cd 112e190a096e1fa68d4c72ca2a450cb202586e3f2919c884f3e3316a8d5c57cd ggml/src/ggml-cuda-tq/quantize.cuh
added 1a851ed61d5e619420666ee5ef5c32e447695dff8b3c30aa05393631680eb61f - ggml/src/ggml-cuda-tq/template-instances/mmq-instance-tq2_t.cu
added da4d342b1b6fa65e0a3d685f90dc875dfdf5ca798572b43b8e6da306a54f1bcf - ggml/src/ggml-cuda-tq/template-instances/mmq-instance-tqk6.cu
added dff4b5f84e5aee59a68d2a544bbd9e0828b9c3387c7dac82a7702eb09189d20a - ggml/src/ggml-cuda-tq/template-instances/mmq-instance-tqk7.cu
added 09775a8eb31d2dde633e299a529ee8b251dd2d3ce35555a871319edadb3cdc06 - ggml/src/ggml-cuda-tq/template-instances/mmq-instance-tqp5.cu
added 1a7e4a27d956b8d7993a76c356ef2b821c3c833af4c86a0ecc970760784d2b0d - ggml/src/ggml-cuda-tq/template-instances/mmq-instance-tqp6.cu
added f9e10a95c8994ea04d62ac60455d6237d5e7aa2ec2f9b6398b97bc22b7925431 - ggml/src/ggml-cuda-tq/template-instances/mmq-instance-tqp7.cu
added 99bb5bd4bf662e99ff42b5bdbef0ea184b4372ce665b15a59d5af2f4958e7c74 - ggml/src/ggml-cuda-tq/tq-mmq-tiles.cuh
added c47bed99071a3d50c29abee685f2f84a38e6ee29069d325866e19b5aeb288c56 - ggml/src/ggml-cuda-tq/tq.cuh
kept a210a71f965419ab55cce071b900df118c2520c1566ea5e068d8be07805644a2 a210a71f965419ab55cce071b900df118c2520c1566ea5e068d8be07805644a2 ggml/src/ggml-cuda/common.cuh
kept c7e0f3332da182e203b4b953f9fa8535ffca3767d2b7d4d7dbf7ce486262d1af c7e0f3332da182e203b4b953f9fa8535ffca3767d2b7d4d7dbf7ce486262d1af ggml/src/ggml-cuda/mma.cuh
kept 6de9336a6c2f65c0ad83cbe9303dcd03e8cbb6185d15346133a31421000f6408 6de9336a6c2f65c0ad83cbe9303dcd03e8cbb6185d15346133a31421000f6408 ggml/src/ggml-cuda/mmq-config-ampere.cuh
kept 8bec1e65a3a2a58fab1f406225f6ba2f1a4c38a19793dfa255baff69bc044d70 8bec1e65a3a2a58fab1f406225f6ba2f1a4c38a19793dfa255baff69bc044d70 ggml/src/ggml-cuda/mmq-config-blackwell.cuh
kept 314eeb8453834723d5224012f692f70673f86ecc42d2b6d6f2005a0fad124dbc 314eeb8453834723d5224012f692f70673f86ecc42d2b6d6f2005a0fad124dbc ggml/src/ggml-cuda/mmq-config-cdna.cuh
kept f669a723fc19d1e650de33a2852a10472a5773b0c8a3cd5b96662bc4fe6ebfe3 f669a723fc19d1e650de33a2852a10472a5773b0c8a3cd5b96662bc4fe6ebfe3 ggml/src/ggml-cuda/mmq-config-gcn.cuh
kept 67a93b6d26d3e16e77fd285dd77e7cca7848fb0b0d68897c2ff1e8cc47102263 67a93b6d26d3e16e77fd285dd77e7cca7848fb0b0d68897c2ff1e8cc47102263 ggml/src/ggml-cuda/mmq-config-pascal-dp4a.cuh
kept 48bae44f1f0e667fa02fb898859eb18c03961bdbadf53c1e22d98801ed70affe 48bae44f1f0e667fa02fb898859eb18c03961bdbadf53c1e22d98801ed70affe ggml/src/ggml-cuda/mmq-config-pascal-older.cuh
kept 758be2a33b89018841f432c15cd63009ad212d71eae888a04b4535cb64941aa7 758be2a33b89018841f432c15cd63009ad212d71eae888a04b4535cb64941aa7 ggml/src/ggml-cuda/mmq-config-rdna2.cuh
kept 5243cb07aded29b0bd3254cf9f9856989f53b133a73874388282a35c3990f0cd 5243cb07aded29b0bd3254cf9f9856989f53b133a73874388282a35c3990f0cd ggml/src/ggml-cuda/mmq-config-rdna3-5.cuh
kept a1ac4f4fa799f2fb200ead23f3403bb0f729d41109b8967c6d76216768aae0cf a1ac4f4fa799f2fb200ead23f3403bb0f729d41109b8967c6d76216768aae0cf ggml/src/ggml-cuda/mmq-config-rdna3.cuh
kept e40c9c5fe85607db07ae351dd6ca13c92caaa238e2a62d5134877d9fbcb5c645 e40c9c5fe85607db07ae351dd6ca13c92caaa238e2a62d5134877d9fbcb5c645 ggml/src/ggml-cuda/mmq-config-rdna4.cuh
kept f1adb201fa40087e294c40887e62f583f6a7adf40ddca542a735774742e0ae2c f1adb201fa40087e294c40887e62f583f6a7adf40ddca542a735774742e0ae2c ggml/src/ggml-cuda/mmq-load-tiles.cuh
kept 58e87f162ec6e4bd5d23e99aeac76f3dd0e13a6cdfe01165cae806b51fe9ae65 58e87f162ec6e4bd5d23e99aeac76f3dd0e13a6cdfe01165cae806b51fe9ae65 ggml/src/ggml-cuda/mmq-vec-dot.cuh
kept 50db23f5055af6e28c142fcb4c7fb16c51f7137184ebf8c0ca113ed88906851b 50db23f5055af6e28c142fcb4c7fb16c51f7137184ebf8c0ca113ed88906851b ggml/src/ggml-cuda/mmq.cuh
kept 71cd7baab62ee1f457d23ae648c381d18b9b1327ec34832f31463b14b81895b3 71cd7baab62ee1f457d23ae648c381d18b9b1327ec34832f31463b14b81895b3 ggml/src/ggml-cuda/quantize.cu
kept 112e190a096e1fa68d4c72ca2a450cb202586e3f2919c884f3e3316a8d5c57cd 112e190a096e1fa68d4c72ca2a450cb202586e3f2919c884f3e3316a8d5c57cd ggml/src/ggml-cuda/quantize.cuh
kept 8a841418b1b818a13f739759ea0d36ed778e1b6343aee85fdc58d341b169bd55 8a841418b1b818a13f739759ea0d36ed778e1b6343aee85fdc58d341b169bd55 ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_s.cu
kept 549d0c56b4b7ffccf262a611e28d257ce8e7ee94ce7ac814259c427eaeb10fe8 549d0c56b4b7ffccf262a611e28d257ce8e7ee94ce7ac814259c427eaeb10fe8 ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_xs.cu
kept 7fa1a4a0aaec59e2e27eb40a13078be685952e446c5c9fb0840a47d0e28a17bf 7fa1a4a0aaec59e2e27eb40a13078be685952e446c5c9fb0840a47d0e28a17bf ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_xxs.cu
kept 8167508364494a8f51f736186c5294585a26302cb034e051b8b80acf1db18850 8167508364494a8f51f736186c5294585a26302cb034e051b8b80acf1db18850 ggml/src/ggml-cuda/template-instances/mmq-instance-iq3_s.cu
kept 13af5ff17c13dbbe712a6f400b83b69da77792969162c6f345491392d36c1d51 13af5ff17c13dbbe712a6f400b83b69da77792969162c6f345491392d36c1d51 ggml/src/ggml-cuda/template-instances/mmq-instance-iq3_xxs.cu
kept a03418c7c0607a3ce3707129dd7e0fcd18d36f241c55289a274fac66f1548f93 a03418c7c0607a3ce3707129dd7e0fcd18d36f241c55289a274fac66f1548f93 ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_nl.cu
kept c4f568105a3ff273287b04c58879ea455efd5fa05aa72da9ef0efeb7ab9de520 c4f568105a3ff273287b04c58879ea455efd5fa05aa72da9ef0efeb7ab9de520 ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_xs.cu
kept 41253e37b9d032e78135d8bcee4544de82e07002530f7045eccf782727c8a784 41253e37b9d032e78135d8bcee4544de82e07002530f7045eccf782727c8a784 ggml/src/ggml-cuda/template-instances/mmq-instance-q2_0.cu
kept 2ab47361d40a9ece25406c20693424a466c93bcb5cdb5c06cee8f9d03a806beb 2ab47361d40a9ece25406c20693424a466c93bcb5cdb5c06cee8f9d03a806beb ggml/src/ggml-cuda/template-instances/mmq-instance-q4_k.cu
kept 34a443ed0e68b1ad614eb251758d0f43f003ce8d10e7833f9f58a46677d336db 34a443ed0e68b1ad614eb251758d0f43f003ce8d10e7833f9f58a46677d336db ggml/src/ggml-cuda/template-instances/mmq-instance-q5_0.cu
kept a1312dd1316cd75b4a18e2c4a4c34d54ddfcd92b7fc1e45d4daee101e8d69f00 a1312dd1316cd75b4a18e2c4a4c34d54ddfcd92b7fc1e45d4daee101e8d69f00 ggml/src/ggml-cuda/template-instances/mmq-instance-q5_1.cu
kept c98bbe1dd91e03362f4136357c6f4e4e2c5328902fdc6fd857d0f608386ffb2e c98bbe1dd91e03362f4136357c6f4e4e2c5328902fdc6fd857d0f608386ffb2e ggml/src/ggml-cuda/template-instances/mmq-instance-q5_k.cu
kept 989943d6501a74927d079eacca793e94a1233863196c94dd20e459017ed76fc2 989943d6501a74927d079eacca793e94a1233863196c94dd20e459017ed76fc2 ggml/src/ggml-cuda/template-instances/mmq-instance-q6_k.cu
kept b38f4de9a3563debaf4796d6772e1ed72ce6944c2b8b03f9c26bf19191addee7 b38f4de9a3563debaf4796d6772e1ed72ce6944c2b8b03f9c26bf19191addee7 ggml/src/ggml-cuda/template-instances/mmq-instance-q8_0.cu
kept a7fd4281ad9f0a6d9373c776325411d2522e0b62ffae2c16e91e667a1af251fe a7fd4281ad9f0a6d9373c776325411d2522e0b62ffae2c16e91e667a1af251fe ggml/src/ggml-cuda/vecdotq.cuh
kept e7847065d5d741f892d2f1f7aaaa8f418a41e3b983d1e6f09010055d4d1c38d1 e7847065d5d741f892d2f1f7aaaa8f418a41e3b983d1e6f09010055d4d1c38d1 ggml/src/ggml-cuda/vendors/cuda.h
kept 087f721fcab92e4b716b2469398a0177cf81cecb1fb6172dfcb909949b867aa5 087f721fcab92e4b716b2469398a0177cf81cecb1fb6172dfcb909949b867aa5 ggml/src/ggml-cuda/vendors/hip.h
upstream 61cbc03968188c6e04ea15d1630710597b6a633455a3487919496a7c7655c126 61cbc03968188c6e04ea15d1630710597b6a633455a3487919496a7c7655c126 ggml/src/ggml-impl.h
upstream e35fd27856e37f3611d3bc6f17ee963be51bfe92bec96fad0a9fa2c7ebbe9c46 e35fd27856e37f3611d3bc6f17ee963be51bfe92bec96fad0a9fa2c7ebbe9c46 ggml/src/ggml-opt.cpp
upstream dcaf2b907467d7a156b6bd4404cfff2a81a7ad1b59ce00cead1aaa7673a6715d dcaf2b907467d7a156b6bd4404cfff2a81a7ad1b59ce00cead1aaa7673a6715d ggml/src/ggml-quants.c
upstream 6cff1dde8ca75dfae9718b4ca577eb835a9e9df41b0f9ac3b6bb7333445eb037 6cff1dde8ca75dfae9718b4ca577eb835a9e9df41b0f9ac3b6bb7333445eb037 ggml/src/ggml-quants.h
upstream 13a18d885393722b7c9f42d4cf8575a4d41699926d656f78a867fa4fac9dad20 13a18d885393722b7c9f42d4cf8575a4d41699926d656f78a867fa4fac9dad20 ggml/src/ggml-threading.cpp
upstream 9652729043ed91482392c1aa08af5d813190d0ace2e7982d2539d28240ab8d8b 9652729043ed91482392c1aa08af5d813190d0ace2e7982d2539d28240ab8d8b ggml/src/ggml-threading.h
upstream b7653a79f78ea69f92ca4439326a9ebf728bf142475f4362e089937db3e786a0 b7653a79f78ea69f92ca4439326a9ebf728bf142475f4362e089937db3e786a0 ggml/src/ggml-version.h.in
upstream 3ece987f3793ff6099e5f2fc6e2316a15313c50b51c698b1b869249a83bad2dc 3ece987f3793ff6099e5f2fc6e2316a15313c50b51c698b1b869249a83bad2dc ggml/src/ggml.c
upstream 64e6b5c8d716ae8697e45481a7153540be01f721be2dc7e753aa47b36a69c753 64e6b5c8d716ae8697e45481a7153540be01f721be2dc7e753aa47b36a69c753 ggml/src/ggml.cpp
upstream 9f6d50f5815670760de66b5cdb21451b46eec6febee15abc7a99c871e2900273 9f6d50f5815670760de66b5cdb21451b46eec6febee15abc7a99c871e2900273 ggml/src/gguf.cpp
added ed65cc1c5cb970c4e9f98f45276734ce673719268f91c939af52ba609c0e1ba4 - strata-quant-common.h
```
<!-- vendored-files:end -->
