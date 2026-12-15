# src/common/spec/

Speculative decoding, model-neutral: the decode step, drafting (the drafters' interface and the suffix-lookup
drafter), choosing what a verify window holds, accepting and rolling back. Headers:
`engine/include/strata/common/spec/`.

`step.hpp` is the paged engine's decode step for both families: several conversations' rows in one pass through the
model, with the rows left over shared among their guesses (`share_guess_rows`: the extra rows go to the highest
priority and rotate between equals). Design: [MEMORY_MANAGER_PLAN.md](../../../../docs/MEMORY_MANAGER_PLAN.md#the-step)
("The step" and "How rows are shared").

Qwen3.6's `strata-q36` does not use this folder: its MTP steps keep their own loop.
