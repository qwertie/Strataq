# Whole-model answers by where the experts run

`tools/model_parity.py` checks two things about the paged engines (`strata-q38` for Qwen3.8, `strata-ds41` for
DeepSeek V4.1):

- Do the experts computed on the CPU give essentially the same answers as the experts computed on the GPU?
- Did a change to the engine move the answers? A refactor that should change nothing must give bitwise the same
  numbers as before.

The files in this folder are the snapshots it compares with: one folder per model pack, one file per run that was
kept, named by date and commit.

## Run it

```sh
python tools/model_parity.py run --config strata-iq3_s.json --out results/parity/q38
python tools/model_parity.py run --config strata-ds41.json --out results/parity/ds41 --noise-env STRATA_DS4_ATTN_SPLIT=1
python tools/model_parity.py compare results/parity/q38.json.gz     # again, against the newest snapshot
```

`--config` is a run config (`strata-<model>.json`, as setup writes it; a snapshot's `meta` holds the engine arguments
and environment it was made with); arguments after `--` go to the engine last. The run starts the engine once (twice
with `--noise-env`), takes about 2.5 minutes for Qwen3.8 and 5 minutes for DeepSeek with `--noise-env` on the Strix
Halo, and ends with a table and PASS or FAIL against the pack's newest snapshot. Add `--exact` when the change should
change nothing: then only bitwise equal numbers pass. Compare runs made with the same engine arguments: the rows a
step runs, for example, change the order of the sums. `--save` keeps the run as the pack's newest snapshot.
`tools/measure_rows.py --parity` runs the same check during its warm-up, before it measures speed.

## How it works

Every setup gets the same tokens: a short prompt and a fixed answer of 128 tokens (the snapshot's, or the engine's own
greedy answer when there is no snapshot). The engine is made to feed that answer token by token whatever it would
have picked (teacher forcing, the request key `force=`). At each position it reports the 20 most likely next tokens,
the forced token's log probability and a hash of all the logits. So every setup is scored on the same positions, and
one different expert sum cannot make the rest of the answer go elsewhere.

First a probe at the engine's own placement records which experts the answer reaches (`EXPERT_RECORD`). Then each
setup places them (`EXPERT_PLACE`; [contracts/requests.md](../../contracts/requests.md)) and runs again:

| Setup | Experts the answer reaches |
|---|---|
| `gpu` | all on the GPU, and no others (any a run reaches outside them are added, and the run is repeated) |
| `noise` | the same, the forced tokens read up to 4 a step: only the order of the sums can change |
| `pair` | the same, two conversations in each step (the engine needs `--concurrent 2` or more) |
| `mix80` | 80% on the GPU, 20% on the CPU, chosen at random by the seed; about 1 layer in 10 wholly on the GPU |
| `mix20` | the other 20% on the GPU, 80% on the CPU; those layers wholly on the CPU |
| `cpu` | none on the GPU |
| `noise_env` | with `--noise-env`: `gpu` in a second start with a setting that changes only the order of the sums |

The route prior and the tail skip are off during the check, since they make the routing depend on where the experts
are. The table gives, for each setup, how many layers had all their experts on one side, so you can see whether the
edge cases (a layer with no CPU expert, a layer with no GPU expert) were run.

Each setup is compared with `gpu` of the same run and with the same setup of the snapshot: the share of positions
where the most likely token is the same (top-1), the KL divergence of the next-token distribution (mean and maximum
over the positions; from the 20 listed tokens, the rest counted as one), and whether every logits hash is the same. A
setup passes when it is bitwise the snapshot's, or (without `--exact`) when its mean KL from the snapshot is at most
twice the snapshot's own `cpu`-against-`gpu` KL.

If a setup's requested GPU placement did not fit in either run, it is reported as not comparable. The other setups
are still checked. A snapshot's optional `noise_env` setup is skipped when the new run did not request it.

A position's logits depend only on the tokens up to it, so `--tokens N` runs a short check of the snapshot's first N
positions and compares with those.

## Measured

On the Strix Halo (Radeon 8060S, Windows, HIP), 2026-11-28, 128 forced tokens, seed 1:

Each setup against `gpu` of the same run: top-1 agreement, mean KL, max KL. In brackets: the layers whose reached
experts were all on the GPU / all on the CPU.

| Setup | Qwen3.8 IQ3_S (`--gpu-mib 55800`) | DeepSeek V4.1 IST-DAS 2.00 bpw (`--gpu-mib 57000`, 5 experts a token) |
|---|---|---|
| experts reached | 9,603 | 4,777 |
| `noise` | 99.2%, 9.9e-4, 1.1e-2 | bitwise the same as `gpu` |
| `pair` | 99.2%, 8.0e-4, 1.1e-2 | bitwise the same as `gpu` |
| `noise_env` (`STRATA_DS4_ATTN_SPLIT=1`) | - | 94.5%, 1.2e-2, 0.16 |
| `mix80` | 99.2%, 1.6e-3, 1.2e-2 (5 / 0) | 96.9%, 2.3e-2, 0.30 (4 / 0) |
| `mix20` | 98.4%, 1.6e-3, 1.9e-2 (0 / 5) | 95.3%, 2.7e-2, 0.75 (0 / 4) |
| `cpu` | 98.4%, 1.6e-3, 1.9e-2 | 91.4%, 3.3e-2, 0.85 |
| decode tok/s, `gpu` / `cpu` | 27.4 / 9.9 | 20.0 / 8.7 |

So running experts on the CPU moves the answers about 1.6 times as much as reordering the GPU's sums does for
Qwen3.8, and about 2.7 times for DeepSeek, whose answers move much more under either. DeepSeek's GPU path gives
bitwise the same numbers however the rows are grouped, so only its own setting gives it a noise baseline.

- **Repeat run.** A second start of the same build gave bitwise the same numbers in every setup,
  for both models.
- **D-5's change** (the shared CPU-expert lane, `d934f799d`..`dccebeb03`), measured with the build before it
  (`ac090f35f` with these checks added): DeepSeek is bitwise the same in every setup. Qwen3.8 is bitwise the same
  wherever every expert is on the GPU; with experts on the CPU it moved by about as much as CPU against GPU does
  (`cpu`: 99.2% top-1, mean KL 1.8e-3, max 1.6e-2 against today's `cpu`; `mix80` 1.4e-3, `mix20` 1.8e-3).
- **Small machines**, simulated with caps, 16 tokens (the snapshot's first 16 positions): Qwen3.8 with
  `--gpu-mib 5632 --ram-mib 10240` and DeepSeek with `--gpu-mib 7680` start and run the check. But 16 tokens reach
  6,155 Qwen3.8 experts and 2,598 DeepSeek experts, and those GPUs hold about 1,075 and 280 of them, so no setup but
  `cpu` can be placed as on the big machine. Those are reported as not comparable. `cpu` was bitwise the same as the
  snapshot's first 16 positions for both models, so a small machine can check a refactor through `cpu` alone.

## Planned: every expert on the GPU, on a small machine

This is a design, not built yet. Nothing in it is measured.

The goal is a setup, `gpu_stream`, in which the GPU's kernels compute every routed expert, also on a GPU too small to
hold them. A small machine could then compare its GPU's answers with a big machine's `gpu` snapshot. The experts stay
where the engine puts them (`EXPERT_PLACE default`), so the adaptive tier still swaps them by popularity. An expert
that is not in VRAM is read by the GPU from host memory.

**What the engines can do today** (2026-11-28, read from the code):

- **Qwen3.8** has a PCIe share (`--pcie-frac`, `--pcie-mode`). The host plans each verify window's layer
  (`expert_pool_dispatch`, `src/core/expert_source.cpp`), and up to `pcie_frac` of the misses go to the GPU. The GPU
  computes them with the same grouped kernel as its VRAM experts (`native_expert_grouped`, `Verifier::run`'s
  `grouped`), into the same rows, before the same combine. So it should give the same bits as a VRAM expert.
  Three things keep it from taking every miss:
  1. On an integrated GPU (the Strix Halo) the GPU plans its own experts, and that plan has no PCIe share
     (`start_lane`, `set_gpu_plan`).
  2. At most 16 experts a layer and window (`kStagingBlobs`), also in `direct` mode, which needs no staging. A short
     prompt is read in windows of `--rows` tokens, and 8 tokens can route to up to 80 experts in a layer.
  3. Only experts in pinned host memory can go (`ExpertSource::pinned`). Those read from the model's files (the RAM
     tier is full) stay on the CPU. Windows lets a program pin only about half of the RAM.
- **DeepSeek V4.1** has no such path at decode. A pick whose address in the layer's table is 0 is skipped by the GPU
  and computed by the CPU lane (`route_publish_kernel`, `ds4_kernels.cu`). The prompt path streams experts through
  VRAM, but only for prompts of 96 tokens or more, and with other kernels than decode's.
  The GPU kernels take an expert from whatever address the table holds (`set_expert_addresses`, `ds4_load.cu`), and
  the combine adds every pick in order, with 0 for a CPU pick. So if `PagedDeepSeek::publish_residency` put the host
  address of an expert in pinned RAM into the table, the GPU would compute it with the same kernels and in the same
  order as a VRAM expert, and should give the same bits. Experts that are not pinned cannot go that way: the GPU
  picks the address itself, with no host step in which to copy them.

**Proposed design:**

1. One setting for both engines, read at start: `STRATA_GPU_EXPERTS_ONLY=1`. Each engine turns it into its own
   switches. Qwen3.8: the host's plan also on an integrated GPU, the share 1 (`--pcie-frac 1`, the PCIe balance and
   the share's refinement off), `direct` mode with room for every expert of a window. DeepSeek: the host addresses
   of the pinned experts in the decode table.
2. `EXPERT_RECORD stop` also says how many experts the CPU computed since the start
   (`PagedModel::get_cpu_experts`), so the tool can check that it was none.
3. The experts the answer reaches must be in VRAM or in pinned RAM. On a small machine the RAM tier holds the
   popular experts, not the ones the check needs. `EXPERT_PLACE` would get a second list, `ram=`, for the experts
   the RAM tier must hold. 16 tokens reach about 6,200 Qwen3.8 experts and 2,600 DeepSeek experts.
4. `tools/model_parity.py --gpu-stream` starts the engine a second time with the setting and runs `gpu_stream`. On
   the big machine it should be bitwise the same as `gpu`; on a small machine it is compared with the snapshot's
   `gpu`.

Steps 1 and 2 use paths that exist. The DeepSeek part of step 1 and the `ram=` list are new data paths. A copy of
experts that are not pinned into a pinned bounce buffer would work for Qwen3.8's host plan, but not for DeepSeek's
decode without a new host step in each layer.

## Snapshots

The snapshots are gzipped JSON, about 140 to 160 KB each. Each holds the prompt, the forced answer, the engine and its
arguments, the seed, and each setup's rows (the forced token's log probability, the hash, the 20 tokens and their log
probabilities), its decode speed and how many experts it ran on each side.
