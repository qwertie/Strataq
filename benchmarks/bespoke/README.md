# Bespoke benchmark results

Raw results and short reports from measurement runs made by hand or with scripts of their own, one folder per run,
named by date. The standard benchmark (`Run-benchmark.cmd`) writes its results to `benchmarks/<YYYY-MM>/` instead.
These stay as they were written: each states the Strata version, hardware and method of its own day, and none is a
statement about a later release. Current numbers are in the [README](../../README.md) and
[ENGINE_NOTES.md](../../docs/ENGINE_NOTES.md). Some reports name Python tools (`tools/measure_rows.py`, `strata`)
that Strataq no longer has; they are in the git history.


## 2026-12

| Folder | What | Files |
| --- | --- | ---: |
| [2026-12-28-mistral-two-gpus](2026-12-28-mistral-two-gpus/) | Two GPUs for Mistral 5 Nano: lent experts or split layers, 28 December 2026 | 4 |
| [2026-12-28-strataq-strata-llama](2026-12-28-strataq-strata-llama/) | Strataq, Strata and llama.cpp on Mistral 5 Nano, 28 December 2026 | 12 |
| [2026-12-29-strataq-basalt](2026-12-29-strataq-basalt/) | Strataq and Basalt-Ampere on Qwen4-35B-A3B and Mistral 5 Nano, 29 December 2026 | 5 |

## 2026-11

| Folder | What | Files |
| --- | --- | ---: |
| [2026-11-03-q38-realistic](2026-11-03-q38-realistic/) | Qwen3.8 IQ3_S with all experts on the GPU | 13 |
| [2026-11-04-ds41-realistic](2026-11-04-ds41-realistic/) | DeepSeek realistic pools, 4 November 2026 | 4 |
| [2026-11-05-ds41-drafting](2026-11-05-ds41-drafting/) | DeepSeek batched DSpark drafting, 5 November 2026 | 4 |
| [2026-11-05-old-local-vs-new](2026-11-05-old-local-vs-new/) | Old local versus new engines, 5 November 2026 | 7 |
| [2026-11-25-q38-rows](2026-11-25-q38-rows/) | Qwen3.8 conversations at once and rows per step, 25 November 2026 | 7 |
| [2026-11-26-ds41-old-vs-new](2026-11-26-ds41-old-vs-new/) | DeepSeek old versus new engine, 26 November 2026 | 11 |

## undated

| Folder | What | Files |
| --- | --- | ---: |
| [ds41-groups-20261104](ds41-groups-20261104/) | DeepSeek shared pipeline groups, 4 November 2026 | 54 |
