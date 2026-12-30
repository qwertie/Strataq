# Two GPUs for Mistral 5 Nano: lent experts or split layers, 28 December 2026

How qwertie's layer split (e780e99dd) and this fork's own ways to use a second card compare, before and after they were
merged. The PC, model and method are those of
[the comparison with Strata and llama.cpp](../2026-12-28-strataq-strata-llama/) (greedy answers,
`--draft-rule speculative`). The results and what follows from them are in
[ENGINE_NOTES_RTX_3000.md](../../../docs/ENGINE_NOTES_RTX_3000.md#lent-experts-or-split-layers).

- `old` is commit 373080ea2, `new` the merge. `lent` is `--layer-split auto`, `split` adds `--remote-experts off`, and
  `cut9` is `--layer-split 9`.
- `round-1.json` has one start of each. Its `new-split` still used the planner that Qwen and DeepSeek use (14 layers on
  the RTX 3060).
- `rounds-2-3.json` has two more starts of four of them. Its `new-split` fills the cards in order (8 layers).

The programs' paths are left out of the results.
