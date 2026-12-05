# Whole-model answers by where the experts run

> `terminal/tools/model_parity.py`, the tool this page describes, was Python and was removed with the Python
> programs; it is not ported to the TypeScript app yet. The snapshots here are what a port compares against.

`terminal/tools/model_parity.py` checks two things about the paged engines (`strata-q38` for Qwen3.8, `strata-ds41` for
DeepSeek V4.1):

- Do the experts computed on the CPU give essentially the same answers as the experts computed on the GPU?
- Did a change to the engine move the answers? A refactor that should change nothing must give bitwise the same
  numbers as before.

The files in this folder are the snapshots it compares with: one folder per model pack, one file per run that was
kept, named by date and commit.

## Run it

```sh
python terminal/tools/model_parity.py run --config strata-iq3_s.json --out results/parity/q38
python terminal/tools/model_parity.py run --config strata-ds41.json --out results/parity/ds41 --noise-env STRATA_DS4_ATTN_SPLIT=1
python terminal/tools/model_parity.py compare results/parity/q38.json.gz     # again, against the newest snapshot
```

`--config` is a run config (`strata-<model>.json`, as setup writes it; a snapshot's `meta` holds the engine arguments
and environment it was made with); arguments after `--` go to the engine last. Each of `--noise-env` and `--gpu-stream`
adds an engine start. Without `--gpu-stream`, a run takes about 2.5 minutes for Qwen3.8 and 5 minutes for DeepSeek
with `--noise-env` on the Strix Halo, and ends with a table and PASS or FAIL against the pack's newest snapshot.
Add `--exact` when the change should change nothing: then only bitwise equal numbers pass. Compare runs made with
the same engine arguments: the rows a step runs, for example, change the order of the sums. `--save` keeps the run
as the pack's newest snapshot.
`terminal/tools/measure_rows.py --parity` runs the same check during its warm-up, before it measures speed.

## How it works

Every setup gets the same tokens: a short prompt and a fixed answer of 128 tokens (the snapshot's, or the engine's own
greedy answer when there is no snapshot). The engine is made to feed that answer token by token whatever it would
have picked (teacher forcing, the request key `force=`). At each position it reports the 20 most likely next tokens,
the forced token's log probability and a hash of all the logits. So every setup is scored on the same positions, and
one different expert sum cannot make the rest of the answer go elsewhere.

First a probe at the engine's own placement records which experts the answer reaches (`EXPERT_RECORD`). Then each
setup places them (`EXPERT_PLACE`; [contracts/requests.md](../../docs/contracts/requests.md)) and runs again:

| Setup | Experts the answer reaches |
|---|---|
| `gpu` | all on the GPU, and no others (any a run reaches outside them are added, and the run is repeated) |
| `noise` | the same, the forced tokens read up to 4 a step: only the order of the sums can change |
| `pair` | the same, two conversations in each step (the engine needs `--concurrent 2` or more) |
| `mix80` | 80% on the GPU, 20% on the CPU, chosen at random by the seed; about 1 layer in 10 wholly on the GPU |
| `mix20` | the other 20% on the GPU, 80% on the CPU; those layers wholly on the CPU |
| `cpu` | none on the GPU |
| `noise_env` | with `--noise-env`: `gpu` in a second start with a setting that changes only the order of the sums |
| `gpu_stream` | with `--gpu-stream`: normal GPU placement, RAM copies for missing experts; all computed on the GPU |

The route prior and the tail skip are off during the check, since they make the routing depend on where the experts
are. The table gives, for each setup, how many layers had all their experts on one side, so you can see whether the
edge cases (a layer with no CPU expert, a layer with no GPU expert) were run.

Each setup is compared with `gpu` of the same run and with the same setup of the snapshot: the share of positions
where the most likely token is the same (top-1), the KL divergence of the next-token distribution (mean and maximum
over the positions; from the 20 listed tokens, the rest counted as one), and whether every logits hash is the same. A
setup passes when it is bitwise the snapshot's, or (without `--exact`) when its mean KL from the snapshot is at most
twice the snapshot's own `cpu`-against-`gpu` KL.

If a setup's requested GPU placement did not fit in either run, or `gpu_stream` used the CPU, it is reported as not
comparable. The other setups are still checked. A snapshot's optional `noise_env` or `gpu_stream` setup is skipped
when the new run did not request it.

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

DeepSeek's noise floor is high because the model itself rounds coarsely, as DeepSeek's reference
(`inference/model.py`) does: the attention output `o` is rounded to FP8 per 32 values, the window's KV rows are kept
in FP8 and the compressed KV rows in FP4. A small change in the order of the sums can move a value across one of these
roundings, and the next layers carry that step on. So judge a CPU-against-GPU difference for DeepSeek against
`noise_env`, not against zero.

- **The CPU rounds per 32** (`2edae7a38` DeepSeek, `137185291` Qwen3.8; 2026-11-29, the packs' snapshots of that
  date): the CPU's experts round their activations as the GPU does. Against `gpu` of the same run: DeepSeek `cpu`
  94.5%, 3.1e-2, 0.44; `mix80` 93.8%, 2.1e-2, 0.55; `mix20` 95.3%, 1.7e-2, 0.21. Qwen3.8 `cpu` 97.7%, 1.3e-3,
  9.5e-3; `mix80` 97.7%, 2.5e-3, 9.5e-2; `mix20` 97.7%, 1.6e-3, 2.2e-2. Every setup with all its experts on the GPU
  stayed bitwise the older snapshot's. One expert now differs between the two sides by about 1e-7 of its output,
  so what remains is mostly the order of the sums, which `noise_env` and `noise` show these models amplify.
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
  snapshot's first 16 positions for both models. Since 4a03828d6, `--gpu-stream` checks a small machine's GPU too
  ([below](#a-small-machine-every-expert-on-the-gpu)).

## A small machine: every expert on the GPU

On a GPU too small for the experts an answer reaches, `--gpu-stream` still has the GPU compute every one of them, so
that a small machine can compare its GPU's answers with a big machine's `gpu` snapshot:

```sh
python terminal/tools/model_parity.py run --config strata-iq3_s.json --out results/parity/q38-small --tokens 16 --gpu-stream
```

The run adds an engine start with the setting `gpu-experts-only` (`--gpu-experts-only`). The engine then
lets the GPUs read missing experts from copies in the RAM pool's page-locked memory. They use the same kernels and
order of sums as for their own experts. The check tests whether this gives the same bits as experts in VRAM. An expert
in neither pool is left to the CPU, as is one in RAM that the engine could not page-lock. The adaptive tier still
moves experts into the GPU's pool by popularity.

The `gpu_stream` setup asks the RAM's pool to hold every expert the answer reaches (`EXPERT_PLACE ram=`), those the
GPUs lack first, and runs the answer. If the CPU computed any (`EXPERT_RECORD`'s `cpu_computed`), it adds newly reached
experts and repeats, at most eight runs. It stops earlier if the RAM list did not fit or no new experts were reached.
It is compared with the snapshot's `gpu_stream` when present, otherwise its `gpu`.

A partial RAM list is enough if every expert still runs on a GPU. If any run on the CPU, the setup is reported as
not comparable. The machine needs page-locked RAM for the experts the GPUs lack, besides the engine's other memory.
In the 16-token checks below, the full list takes about 13 GB for Qwen3.8 IQ3_S and about 22 GB for DeepSeek V4.1
IST-DAS 2.00 bpw. While the list holds the RAM's pool, a paused conversation goes to the SSD so it does not push
the experts out.

Measured on the Strix Halo (Radeon 8060S, Windows, HIP), 2026-11-28 and 29, with memory caps to simulate small
machines:

- **Small machine, 16 tokens.** Qwen3.8 IQ3_S with `--gpu-mib 5632 --ram-mib 14336` and DeepSeek V4.1 IST-DAS
  2.00 bpw with `--gpu-mib 7680 --ram-mib 24576`: `gpu_stream` is bitwise the snapshot's `gpu` for both. Decode
  tok/s, `gpu_stream` / `cpu` of the same run: Qwen3.8 27.6 / 14.3, DeepSeek 20.0 / 9.3.
- **Big machine, 128 tokens.** Qwen3.8 (`--gpu-mib 55800 --ram-mib 14472`): `gpu_stream` is bitwise its `gpu`; the
  RAM's pool held 7,151 of the 9,603 experts and the CPU computed none. DeepSeek
  (`--gpu-mib 57000 --ram-mib 36864`): not comparable, as the RAM's pool held 4,403 of the 4,777 experts and the CPU
  computed 2 that neither pool held when they were needed (mean KL 9e-5 from `gpu`).
- **The setting off.** Every other setup is bitwise the snapshot's with `--exact`, for both models. Serving is as
  before: in paired starts of 4a03828d6 and its parent, 4 prompts of 256 greedy tokens each, the answers were the
  same tokens and the decode speed was within the starts' noise. Qwen3.8 at `--gpu-mib 55800`: 1.000 times the parent's
  (median of 5 pairs), at `--gpu-mib 30000` 0.993. DeepSeek: 0.996 (mean of 4 pairs, the pairs 0.93 to 1.04).

The `gpu_stream` and `cpu` speeds are of single parity runs, so they only show the order of magnitude. On
the Strix Halo the GPU's memory and the RAM are the same chips. A separate card reads the RAM's pool over PCIe;
that case was not measured.

## Snapshots

The snapshots are gzipped JSON, about 140 to 160 KB each. Each holds the prompt, the forced answer, the engine and its
arguments, the seed, and each setup's rows (the forced token's log probability, the hash, the 20 tokens and their log
probabilities), its decode speed and how many experts it ran on each side.
