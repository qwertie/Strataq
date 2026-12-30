# Engine and server notes

Settings, behaviour and measurements of this fork's engines and server, one page per subject. Read only the part you
need. Where code goes is in [ARCHITECTURE.md](ARCHITECTURE.md); the memory manager's design and steps are in
[MEMORY_MANAGER_PLAN.md](MEMORY_MANAGER_PLAN.md); when the engine ends is in [CLOSING.md](CLOSING.md).

- [ENGINE_NOTES_SETTINGS.md](ENGINE_NOTES_SETTINGS.md): engine options and their older names, the API request
  monitor, and the memory panel (GPU pool growth on a Strix Halo, the VRAM reserve, the start-up fill and the adaptive
  tier).
  - [Engine options with an older name](ENGINE_NOTES_SETTINGS.md#engine-options-with-an-older-name)
  - [API request monitor](ENGINE_NOTES_SETTINGS.md#api-request-monitor)
  - [The memory panel](ENGINE_NOTES_SETTINGS.md#the-memory-panel)
- [ENGINE_NOTES_PAGE_POOL.md](ENGINE_NOTES_PAGE_POOL.md): what `strata-qwen4` and `strata-ds41` share: batch groups,
  drafting and draft acceptance, quantization coverage, guessing experts early.
  - [The page-pool engines](ENGINE_NOTES_PAGE_POOL.md#the-page-pool-engines)
  - [Quantization coverage (4 November 2026)](ENGINE_NOTES_PAGE_POOL.md#quantization-coverage-of-the-page-pool-engines-4-november-2026)
  - [Guessing a layer's experts early (7 December 2026)](ENGINE_NOTES_PAGE_POOL.md#guessing-a-layers-experts-early-7-december-2026)
- [ENGINE_NOTES_QWEN.md](ENGINE_NOTES_QWEN.md): Qwen on `strata-qwen4`.
  - [Rows per step, lookahead and conversations at once](ENGINE_NOTES_QWEN.md#rows-per-step-lookahead-and-conversations-at-once-strata-qwen4)
  - [Qwen page-pool benchmark budgets](ENGINE_NOTES_QWEN.md#qwen-page-pool-benchmark-budgets)
  - [Short prompts in the full-residency follow-up](ENGINE_NOTES_QWEN.md#short-prompts-in-the-full-residency-follow-up)
  - [Pictures in the page-pool engines](ENGINE_NOTES_QWEN.md#pictures-in-the-page-pool-engines)
  - [Qwen4-35B-A3B: speed and memory (7 December 2026)](ENGINE_NOTES_QWEN.md#qwen4-35b-a3b-on-strata-qwen4-speed-and-memory-7-december-2026)
  - [Qwen4-35B-A3B: how it fits, checks and known gaps](ENGINE_NOTES_QWEN.md#qwen4-35b-a3b-on-strata-qwen4-how-it-fits-checks-and-known-gaps)
- [ENGINE_NOTES_DEEPSEEK.md](ENGINE_NOTES_DEEPSEEK.md): DeepSeek on `strata-ds41`.
  - [Paged stages: dense weights and expert hops](ENGINE_NOTES_DEEPSEEK.md#deepseek-paged-stages-dense-weights-and-expert-hops)
  - [Realistic GPU and RAM pools (4 November 2026)](ENGINE_NOTES_DEEPSEEK.md#deepseek-realistic-gpu-and-ram-pools-4-november-2026)
  - [The CPU lane during decode (6 December 2026)](ENGINE_NOTES_DEEPSEEK.md#deepseeks-cpu-lane-during-decode-6-december-2026)
- [ENGINE_NOTES_RTX_3000.md](ENGINE_NOTES_RTX_3000.md): an RTX 3080 and an RTX 3060 on one PC.
  - [The two cards on one PC (4 December 2026)](ENGINE_NOTES_RTX_3000.md#an-rtx-3080-and-an-rtx-3060-on-one-pc-4-december-2026)
  - [Reading a prompt on that PC (7 December 2026)](ENGINE_NOTES_RTX_3000.md#reading-a-prompt-on-that-pc-7-december-2026)
  - [The GPU's own plan on one card (7 December 2026)](ENGINE_NOTES_RTX_3000.md#the-gpus-own-plan-on-one-card-7-december-2026)
  - [Against upstream's defaults (7 December 2026)](ENGINE_NOTES_RTX_3000.md#rtx-3000-cards-against-upstreams-defaults-7-december-2026)
  - [Mistral 5 Nano on that PC (27 and 28 December 2026)](ENGINE_NOTES_RTX_3000.md#mistral-5-nano-on-that-pc-27-and-28-december-2026)
- [gpu/README.md](gpu/README.md): one page per GPU architecture, with its hardware and transfer context, ceilings,
  measurements and what was tried and dropped: [gfx1151](gpu/gfx1151.md) (Strix Halo), [sm_86](gpu/sm_86.md)
  (RTX 3080 + 3060).
