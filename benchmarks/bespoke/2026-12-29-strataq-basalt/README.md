# Strataq as fast as Basalt-Ampere, 29 December 2026

[Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) is another engine that grew out of Strata, tuned for RTX 30
series cards. At the start of this day it wrote Qwen4-35B-A3B's answers 1.5 to 1.9 times as fast as Strataq on one PC.
Strataq now writes and reads about as fast as Basalt, and faster where a text repeats itself.

The PC has an RTX 3080 (20 GB, PCIe 4.0 x16), an RTX 3060 (12 GB, PCIe 3.0 x4), a Ryzen 9 5900XT and 48 GB of RAM at
2133 MT/s. It runs NixOS with driver 620.73.04. Both cards were used.

## Writing

Tokens per second, for the three answers of Basalt's own benchmark: a chat answer of about 600 words and an essay (both
at temperature 0.6), and a JSON list of 200 objects (greedy). Averages, with the range in brackets. "Before" ran with
the PC's settings of that day (for Qwen4 `--layer-split 11 --lookahead 3 --draft-confidence-pct 75`), "now" with
`--layer-split auto` and the defaults.

| | Chat | JSON list | Essay |
| --- | ---: | ---: | ---: |
| **Qwen4-35B-A3B Q6_K**: Strataq before (1fd56b82c) | 113 (112-115) | 158 (153-162) | 95 (86-103) |
| Strataq now | 170 (163-178) | 493 (481-504) | 148 (145-153) |
| Basalt-Ampere v0.11.0-ampere.4 | 177 | 307 | 142 |
| **Mistral 5 Nano MXFP4**: Strataq before (1fd56b82c) | 70 (70-70) | 141 (141-142) | 72 (71-73) |
| Strataq now | 84 (77-89) | 364 (352-377) | 88 (88-89) |
| Basalt-Ampere v0.11.0-ampere.4 | 69 | 262 | 83 |

## Reading

Tokens per second to the first token of the answer, English documents. "First" is the first such prompt after a start.

| Tokens | 1,500-2,100 | 6,100-7,100 | 11,700-13,500 |
| --- | ---: | ---: | ---: |
| **Qwen4-35B-A3B**: Strataq before (3c2f41380) | 655-1,075 | 1,847-2,071 | 2,198-2,369 |
| Strataq now, first | 2,087, 2,130 | 4,768, 4,660 | 5,540, 5,365 |
| Strataq now, after it | 1,404-1,817 | 5,366-5,487 | 6,162-6,388 |
| Basalt-Ampere (one prompt each) | 1,254 | 5,374 | 6,145 |
| **Mistral 5 Nano**: Strataq before (3c2f41380) | 689-1,086 | 1,078-1,244 | 1,125-1,240 |
| Strataq now | 1,188-1,364 | 3,049-3,481 | 3,503-3,646 |

## Are the answers as good?

`score-texts.ts` asks both engines about real documents and code of 1,100 to 12,600 tokens, makes them give the true
answer, and measures how likely it was to them. Over 38 questions the scores of the engine before (release 0.3.0-rc1)
and now differ by 0.0004 ± 0.0026, where 1.89 is the score for going on with a text and 0.02 the one for repeating a
part of it. So no loss is visible. That was Qwen4 on the RTX 3080 alone; an earlier build scored the same on both cards.
Guesses are off in this test. Mistral's prompts were checked in another way
([notes](../../../docs/ENGINE_NOTES_RTX_3000.md)).

## What to keep in mind

- **Basalt's numbers are few.** They come from the logs of one run an answer and one prompt a size, made the night
  before. The converted models were gone, so it could not run again beside Strataq. Its prompts were other texts.
- **The two do not run quite the same model.** Basalt's file has another drafter for each model, one layer of Qwen4's
  experts converted again, and int8 instead of FP16 for the conversation's memory.
- **The PC was not quiet.** The desktop, and at times a browser, used the 3080. The CPU's boost was capped at 4.4 GHz
  for Strataq's later runs and at 4.8 for Basalt's. Runs hours apart differed by up to 15%.
- **The JSON list flatters both.** Both engines guess how a list goes on, numbers included. The chat answer and the
  essay say more about everyday use.
- Not measured: other cards, AMD, Qwen3.8 and Qwen3.6 with the new code.

## What made the difference

The details, with what was tried and dropped, are in
[ENGINE_NOTES_RTX_3000.md](../../../docs/ENGINE_NOTES_RTX_3000.md) and [sm_86.md](../../../docs/gpu/sm_86.md).

- **Both cards at once.** For Qwen4, the 3080 runs every layer and the 3060 computes experts beside it. Before, each ran
  some of the layers, and they took turns.
- **Kernels that wait less for memory.** Experts are loaded in whole rows, and dense weights are multiplied on tensor
  cores.
- **Guesses.** How many to check follows from measured times. Text that repeats itself is guessed from the text, up to
  16 tokens a step.
- **Reading.** Each expert is copied once a prompt, not once a piece, and neighbouring tokens read what they attend to
  together.

## Run it

`WORK` and `CHECKOUT` stand for this PC's folders in `results.json`. `scores.json` has the scores by question.

```sh
cd benchmarks/bespoke/2026-12-29-strataq-basalt
node --experimental-transform-types run.ts --config my-model.json --out /tmp/speed --read 1600,6400,12600
node --experimental-transform-types score-texts.ts --config my-model.json --out /tmp/new.json
node --experimental-transform-types score-texts.ts --compare /tmp/old.json,/tmp/new.json
```
