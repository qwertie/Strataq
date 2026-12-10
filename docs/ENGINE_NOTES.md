# Engine and server notes

> Parts of this page describe the Python programs (`terminal/`), which Strataq has replaced with the TypeScript app
> in `app/`. The engine parts still apply.

Settings and measurements written for this fork: the engine options, the API request monitor, the memory panel
and the page-pool engines (`strata-qwen4`, `strata-ds41`, `strata-q36`). How the code is laid out is in
[ARCHITECTURE.md](ARCHITECTURE.md); the memory manager's steps are in [MEMORY_MANAGER_PLAN.md](MEMORY_MANAGER_PLAN.md).

## Where things are

Read only the part you need.

- [settings, request monitor and memory panel](ENGINE_NOTES_SETTINGS.md): Engine options (and their older names), the API request monitor, the memory panel.
- [Qwen on strata-qwen4](ENGINE_NOTES_QWEN.md): Rows per step, benchmark budgets, short prompts, pictures, and Qwen4-35B-A3B speed and memory.
- [the page-pool engines (shared by Qwen and DeepSeek)](ENGINE_NOTES_PAGE_POOL.md): How the page-pool engines work, their quantization coverage, and guessing a layer's experts early.
- [DeepSeek on strata-ds41](ENGINE_NOTES_DEEPSEEK.md): DeepSeek paged stages, realistic GPU and RAM pools, the CPU lane during decode.
- [RTX 3000 cards (3080 + 3060)](ENGINE_NOTES_RTX_3000.md): An RTX 3080 and an RTX 3060 on one PC, reading a prompt on it, the GPU's own plan, and upstream's defaults on RTX 3000 cards.
- [per-architecture GPU observations](gpu/README.md): One file per GPU architecture ([gfx1151](gpu/gfx1151.md), [sm_86](gpu/sm_86.md)) with standard hardware/transfer context, ceilings, measurements, and tried-and-dropped findings.

| Section | File |
|---|---|
| Engine options with an older name | [ENGINE_NOTES_SETTINGS.md](ENGINE_NOTES_SETTINGS.md#engine-options-with-an-older-name) |
| API request monitor | [ENGINE_NOTES_SETTINGS.md](ENGINE_NOTES_SETTINGS.md#api-request-monitor) |
| The memory panel | [ENGINE_NOTES_SETTINGS.md](ENGINE_NOTES_SETTINGS.md#the-memory-panel) |
| Rows per step, lookahead and conversations at once (strata-qwen4) | [ENGINE_NOTES_QWEN.md](ENGINE_NOTES_QWEN.md#rows-per-step-lookahead-and-conversations-at-once-strata-qwen4) |
| Qwen page-pool benchmark budgets | [ENGINE_NOTES_QWEN.md](ENGINE_NOTES_QWEN.md#qwen-page-pool-benchmark-budgets) |
| Short prompts in the full-residency follow-up | [ENGINE_NOTES_QWEN.md](ENGINE_NOTES_QWEN.md#short-prompts-in-the-full-residency-follow-up) |
| Pictures in the page-pool engines | [ENGINE_NOTES_QWEN.md](ENGINE_NOTES_QWEN.md#pictures-in-the-page-pool-engines) |
| The page-pool engines | [ENGINE_NOTES_PAGE_POOL.md](ENGINE_NOTES_PAGE_POOL.md#the-page-pool-engines) |
| Quantization coverage of the page-pool engines (4 November 2026) | [ENGINE_NOTES_PAGE_POOL.md](ENGINE_NOTES_PAGE_POOL.md#quantization-coverage-of-the-page-pool-engines-4-november-2026) |
| DeepSeek paged stages: dense weights and expert hops | [ENGINE_NOTES_DEEPSEEK.md](ENGINE_NOTES_DEEPSEEK.md#deepseek-paged-stages-dense-weights-and-expert-hops) |
| DeepSeek realistic GPU and RAM pools, 4 November 2026 | [ENGINE_NOTES_DEEPSEEK.md](ENGINE_NOTES_DEEPSEEK.md#deepseek-realistic-gpu-and-ram-pools-4-november-2026) |
| DeepSeek's CPU lane during decode (6 December 2026) | [ENGINE_NOTES_DEEPSEEK.md](ENGINE_NOTES_DEEPSEEK.md#deepseeks-cpu-lane-during-decode-6-december-2026) |
| Guessing a layer's experts early (7 December 2026) | [ENGINE_NOTES_PAGE_POOL.md](ENGINE_NOTES_PAGE_POOL.md#guessing-a-layers-experts-early-7-december-2026) |
| Qwen4-35B-A3B on strata-qwen4: speed and memory (7 December 2026) | [ENGINE_NOTES_QWEN.md](ENGINE_NOTES_QWEN.md#qwen4-35b-a3b-on-strata-qwen4-speed-and-memory-7-december-2026) |
| An RTX 3080 and an RTX 3060 on one PC (4 December 2026) | [ENGINE_NOTES_RTX_3000.md](ENGINE_NOTES_RTX_3000.md#an-rtx-3080-and-an-rtx-3060-on-one-pc-4-december-2026) |
| Reading a prompt on that PC (7 December 2026) | [ENGINE_NOTES_RTX_3000.md](ENGINE_NOTES_RTX_3000.md#reading-a-prompt-on-that-pc-7-december-2026) |
| The GPU's own plan on one card (7 December 2026) | [ENGINE_NOTES_RTX_3000.md](ENGINE_NOTES_RTX_3000.md#the-gpus-own-plan-on-one-card-7-december-2026) |
| RTX 3000 cards against upstream's defaults (7 December 2026) | [ENGINE_NOTES_RTX_3000.md](ENGINE_NOTES_RTX_3000.md#rtx-3000-cards-against-upstreams-defaults-7-december-2026) |
