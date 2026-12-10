# Engine notes: DeepSeek on strata-ds41

Part of [ENGINE_NOTES.md](ENGINE_NOTES.md), which lists all the parts.

## DeepSeek paged stages: dense weights and expert hops

`strata-ds41` uses the shared paged engine's cut planner, conversation transfer and expert placement.
A cut may cross the initial dense-weight ranges. On separate GPUs, DeepSeek reloads each moved
layer's dense tensors and verify scratch on its new owner before freeing the previous copy. The
output head and DSpark stay on the last stage. Reloads print
`dense layer L migrated: gpuA -> gpuB (N bytes)`; weights and scratch remain outside the page pools.
A failed layer reload retains that layer's old copy. Extra temporary room for one layer is needed.
Two stages on one GPU reuse the same allocations and transfer their accounting.
`strata-qwen4` does the same for Qwen: a card loads the dense weights of the layers it gains before it
frees those of the layers it gives away, and prints
`gpuN holds the dense weights of layers A-B (N loaded, N freed)`. A failed load leaves the card as it
was. A move therefore needs free room on the receiving card for the moved layers' dense weights.

The shared expert placement selects at most one holder for each layer's lent experts. DeepSeek's CPU
lane sends that holder the selected activation rows in one batch, runs its existing expert matrix
kernels on a separate stream and private scratch, and returns the rows before publishing the primary's
response. CPU entries retain their original order in the weighted sum. The chunked prompt path still
streams nonlocal experts; hops apply to window decoding. `--remote-experts on` forces eligible hops;
`auto` compares the measured link with a startup calibration of a CPU expert from RAM; `off` disables
lending. Separate GPUs are required. Same-GPU forced hops remain refused because a waiting verify
kernel and hop kernels can stall the GPU and reset its driver. There is no safe same-GPU test override.
Cross-card token identity and speed still need a check on an NVIDIA PC with two cards; no speed gain is claimed.

Local check (2026-11-04, Radeon 8060S, Windows HIP, two stages on one GPU): with 240 fixed GPU
experts, drafting and adaptive placement off, 2 GiB per GPU pool, 1 GiB requested RAM pool and
`DS4_COMMIT_CAP_GB=24`, a 96-token story at cut 10 moved to cut 20 after token 24 when the first
pool halved. Restoring the pool after token 48 succeeded. All 96 tokens matched the fixed-cut-20
run and a one-stage reference with a 4 GiB GPU pool. A separate cut-20 run with the pool halved but no cut change also matched all 96 tokens.
A stress run shrinking that pool to a quarter moved 20 -> 11 -> 20, but its answer diverged at
output token 71. During the moved cut it held about 69 MB fewer GPU expert bytes; a change of
CPU/GPU arithmetic is a possible cause, not a confirmed diagnosis. Separate-card migration,
hop correctness and speed remain unmeasured here. A check on two NVIDIA cards should start at cut 10
and halve the pool to exercise a move without that expert shortfall.


## DeepSeek realistic GPU and RAM pools, 4 November 2026

Windows HIP gfx1151, Ryzen AI MAX+ 395 / Radeon 8060S, IST-DAS 2.00 bpw, five experts per token,
524,288 configured context, greedy 256-token answers. Requested new pools were 60 GiB GPU / 20 GiB RAM;
the allocator capped the GPU pool to 51.49 GiB without DSpark and 49.99 GiB with it. Available pools
were filled before READY and stable through warm-up. Old cache budgets match the actual allocations.

| Engine | DSpark | Chats | Total tok/s | Mean each | Kept/offered | GPU experts | RAM experts/slots |
|---|---|---:|---:|---:|---:|---|---|
| Old | Off | 1 | 5.24 | 5.24 | 0/0 | 6266 | 2090 |
| Old | On | 1 | 7.25 | 7.25 | 710/761 | 5259 + 384 draft | 2090 |
| New | Off | 1 | 6.82 | 6.82 | 0/0 | 6308 | 2431 |
| New | Off | 2 | 9.19 | 4.60 | 0/0 | 6308 | 2431 |
| New | Off | 3 | 9.96 | 3.32 | 0/0 | 6308 | 2431 |
| New | Off | 4 | 9.44 | 2.36 | 0/0 | 6308 | 2431 |
| New | On | 1 | 11.16 | 11.16 | 691/746 | 5277 + 384 draft | 2417–2425 |
| New | On | 2 | 7.52 | 3.76 | 0/0 | 5277 + 384 draft | 2395–2414 |
| New | On | 3 | 7.65 | 2.55 | 0/0 | 5277 + 384 draft | 2381–2386 |
| New | On | 4 | 8.96 | 2.24 | 0/0 | 5277 + 384 draft | 2371–2372 |

Rates pool at least two measured rounds; concurrent timing starts after the final admission.
GPU counts exclude the separate drafter count shown; RAM counts use each engine's own cache representation.
The owner reports 96–99 °C under load, quiet fan; clocks were not logged per timed round. Thermal variation
and different greedy answers limit comparisons. Some seasons/story answers also change within each engine.
No production optimization was applied. A restarted new-off segment preserves completed samples.
Exact flags, misses, reads, memory minimums, identity checks and validation are in the
[full report](../benchmarks/bespoke/2026-11-04-ds41-realistic/README.md). Port 8080 and the user's server were
untouched.

## DeepSeek's CPU lane during decode (6 December 2026)

`STRATA_DS4_LANE_PROF=1` adds the CPU lane's time a token by part to the request-end "decode counters" line: waiting
for the experts' bytes (fetch), quantizing their inputs, the gate/up and the down jobs, and the rate those jobs read
the weights at. On the Ryzen AI Max+ 395 (Windows, HIP), IST-DAS 2.00 bpw, `--gpu-mib 57000 --ram-mib 36864` (the RAM
pool got 29.5 GiB), greedy 128-token answers at 13-16 tok/s: 24-51 experts a token ran on the CPU; fetch took 9-29 ms
a token, nearly all of it SSD reads of the 27-76 MB of experts that neither pool held; the jobs took 5-11 ms at
37-45 GB/s, about what the Q8F rows reach alone; quantizing took under 0.1 ms. So the lane waits mostly for the SSD.

Two changes that leave every bit as it was (`npm run parity -- --exact`, all setups) made the lane's wait shorter:
each SSD read's bytes are copied out of the staging buffer while the later reads of a batch are still running
(fetch a megabyte 5-9% shorter), and on the one-token path the GPU computes its own experts' down rows before it waits
for the CPU lane (the time a token outside fetch and Engram reads 0.4 ms shorter in 7 of 8 paired prompts). Together,
3 starts of the same 6 prompts in a mirrored order: 14.30 against 13.88 tok/s (+3%), some of it from SSD slow spells
that fell unevenly on the arms; the time a token outside fetch and Engram reads was 0.47 ms shorter. Rows a job
(32, 64, 128) and computing the experts in RAM while the others are read made no difference beyond the spread.
