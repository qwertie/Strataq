# Strataq, Strata and llama.cpp on the same models, 28 December 2026

With Mistral 5 Nano on two unequal cards, Strataq wrote answers 1.4 times as fast as Strata and 2.1 times as fast as
llama.cpp, all with greedy answers and once warmed up. Qwen4-35B-A3B is prepared but **not measured yet**.

The PC has an RTX 3080 (20 GB, PCIe 4.0 x16), an RTX 3060 (12 GB, PCIe 3.0 x4), a Ryzen 9 5900XT and 48 GB of RAM at
2133 MT/s. It runs NixOS with driver 620.73.04.

## Results: Mistral 5 Nano

Medians of three starts, with the range of the starts in brackets. All 12 starts worked.

| | Strataq | Strata | llama.cpp | Strataq, everyday |
| --- | ---: | ---: | ---: | ---: |
| **Answers, tok/s (all four)** | **79.1** (75.2-81.4) | **56.1** (53.9-60.6) | **37.8** (37.5-38.0) | 86.8 (85.9-92.9) |
| Seasons (an explanation) | 82.7 (79.4-91.4) | 60.5 (57.2-61.6) | 37.8 (36.6-38.9) | 89.9 (87.5-97.8) |
| Pac-Man (HTML and JS) | 74.5 (71.2-81.4) | 54.9 (51.1-57.5) | 35.7 (35.5-36.0) | 81.5 (74.4-89.3) |
| Sprites (SVG) | 73.9 (73.4-74.8) | 51.3 (50.7-60.3) | 40.2 (37.9-42.4) | 85.5 (79.9-88.7) |
| Parser (C++) | 81.4 (77.0-85.5) | 58.7 (57.5-63.5) | 37.9 (36.3-39.2) | 96.9 (96.5-101.1) |
| **Reading real text, 10,456 tokens, tok/s** | **1,136** (1,120-1,166) | **476** (464-483) | **280** (275-280) | 1,133 (1,126-1,138) |
| Reading a word list, 4,259 tokens | 1,523 (1,502-1,548) | 561 (557-574) | 346 (340-347) | 1,547 (1,528-1,583) |
| Reading a word list, 14,064 tokens | 1,775 (1,729-1,808) | 1,349 (1,227-1,373) | 492 (489-492) | 1,744 (1,733-1,774) |
| First word after a short prompt (33-63 tokens), s | 0.5 (0.4-0.6) | 0.5 (0.4-0.6) | 0.6-0.9 or 4.8-6.1 | 0.5 (0.4-0.6) |
| First word after the real text, s | 9.2 (9.0-9.3) | 22.0 (21.6-22.5) | 37.3 (37.3-38.0) | 9.2 (9.2-9.3) |

"All four" is the tokens of a start's four answers by the time they took. "First word after a short prompt" covers all
12 short prompts of a program. llama.cpp was quick after Pac-Man and Sprites, and slow after Seasons and Parser.

**"Strataq, everyday" is not a like-for-like entry.** It samples at temperature 0.7 with the draft rule `typical`, the
defaults of new model configurations. That rule keeps more of the drafter's guesses than the model itself would have
written. Its other settings are the tuned ones of the first column, not the defaults. Compare the first three columns
with each other, and read the fourth as what a Strataq user with these settings sees.

What to keep in mind:

- **Strataq was tuned for this very PC and model**, on 27 and 28 December. The others got half an hour between them (see
  Tuning).
- **These are speeds of warmed-up servers, which matters most for Strataq.** With a shorter warm-up and no wait for its
  experts, a trial start of Strataq wrote 59 tok/s, where one of Strata wrote 56 (see Tuning).
- **This PC's RAM is small for llama.cpp.** It wants all 45 GiB of experts in RAM, and its log says that they don't fit,
  so it may read some from the SSD again. Strataq used 30 GiB of RAM for experts and Strata 35. How llama.cpp does with
  more RAM was not measured.
- **This is not the Strata that people install.** Its shipped engine can't read this file (see below).
- The answers' texts differ between the programs, so the drafters had different luck. The prompts were the same, to the
  token. No answer ended early.
- It is one PC, one model file and one conversation at a time.

## What is compared

| | Mistral 5 Nano, MXFP4_MOE (F32 copy) | Qwen4-35B-A3B, Q6_K-Paired |
| --- | --- | --- |
| Strataq | `strata-nemochonk` of `373080ea2` | `strata-qwen4` |
| Strata | engine 0.1.96 of commit `464a7bde8`, built from source | release 0.2.44 with its `strata-q4-lite` 0.1.94 |
| llama.cpp | release b13743 | release b13743 |

- **Strata and Mistral.** The Mistral engine that Strata ships refuses this file: `unsupported gguf dtype 39`, which is
  MXFP4. Its launcher refuses it too. Strata's source has a second program (`nc_main.cpp`) that reads the file, so this
  comparison builds that one. A Strata user does not get this program.
- **Strata and Qwen4.** Strata does not publish this fine-tune. It runs it as a custom build of the closest size that it
  does publish, another Q6_K fine-tune. Its setup writes only the first card, the RTX 3060, even with `--gpus 0,1`.
  `prepare.sh` gives it both, split as Strata's `layer_split: auto` chooses.
- **The Qwen4 drafter differs.** Strata takes the one inside the model file (Q4_0). Strataq can't read that one, so it
  and llama.cpp use the separate Q8_0 file. Compare how many guesses each keeps before you explain a difference by
  speed.

## Method

- Every program gets both cards, 32,768 tokens of context, one conversation at a time and the model's own drafter (a
  small helper that guesses the next tokens, which the model then checks).
- Greedy answers (temperature 0), except in the everyday entry, and without the presence penalty that Strataq would
  otherwise add for Qwen4.
- With greedy answers, Strataq accepts a guess only if the model would have written the same token. Its settings that
  skip work (`HACKS_OFF`) are off, in the everyday entry too.
- Each program starts three times. The order changes every round, so that none always runs first or on hot cards.
- Each start: a warm-up that is not counted (a long real text to read and a 512-token answer), a 512-token answer to
  each of the four standard prompts, then two word lists and one real text to read. Strataq answers before it has loaded
  all its experts, so its warm-up begins only when they are loaded, 24 to 32 seconds after it is ready.
- Every counted prompt begins with its round and name, so that a server cannot reuse an earlier one. In a round, all
  programs get the same prompts.
- Speeds come from the client's clock, the same way for all three. Prompt speed is the tokens read by the time to the
  first token. Answer speed is the tokens after the first by the time they took. The programs' own figures are saved
  too, but they count differently: Strataq's prompt speed counts reused tokens as read.
- In the results files, `WORK` and `CHECKOUT` stand for the folders of this PC.
- Thinking is off for Qwen4. Mistral's template has no "off", so it gets its lowest level, `low`.
- The summary warns when the programs did not get the same prompt, reused one, ended an answer early or failed.

## Run it

Stop or unload every other model first. Before each start, `compare.ts` checks the PC. It stops if other programs hold
more than 5 GB of a card (this PC's desktop alone uses about 3 GB), leave less than 34 GiB of RAM free or use its port
(8099). Ctrl+C stops the run and its server. The results so far are kept.

```sh
cd benchmarks/bespoke/2026-12-28-strataq-strata-llama
./prepare.sh programs                                    # done on this PC on 28 December 2026
./prepare.sh strata-nc                                   # done
./prepare.sh strata-profile                              # done
./prepare.sh strata-qwen4                                # done, 30 GB of converted files
node --experimental-transform-types compare.ts           # starts nothing: says what is ready
node --experimental-transform-types compare.ts --run     # measures, and writes results-<time>.json here
node --experimental-transform-types --test compare.test.ts
```

`--only mistral/strataq,mistral/llama.cpp` runs some arms, `--strataq-engine DIR` another Strataq build, `--rounds N`
more or fewer starts. Node must be version 24 or newer. Mistral's 12 starts took 31 minutes, with
`--strataq-engine` naming the folder of the Nix build of `373080ea2`.

## Tuning

Before the run, each program's settings were tried on two other prompts (384 tokens each) and a word list. One start
each (two for the share 0.9), so differences of a few percent mean nothing. The figures are in `trials/tuning-*.json`;
the first two files had a shorter warm-up, a 512-token answer.
The prompts were "Tell the history of the bicycle for a general reader, in several paragraphs." and "Write a Python
module that parses INI files without the standard library, with tests.", then `getLongPrompt(5000)`.

| llama.cpp | Answers, tok/s | Word list, tok/s |
| --- | ---: | ---: |
| `--moe-cache-fit` alone (its automatic choice) | 20 | 438 |
| ... with `--moe-cache-cpu-share` 0.5 / 0.8 / **0.9** / 0.97 / 1 | 27 / 37 / **37-38** / 33 / 25 | 431-471 |
| ... with 0.95 and `-t 8` | 34 | 459 |
| Without the expert cache (its `--fit` chooses what the cards hold) | 25 | 139 |
| Without it, `-ub 2048` | 24 | 299 |

| Strata | Answers, tok/s | Word list, tok/s |
| --- | ---: | ---: |
| **The settings of its `docs/NEMOCHONK.md` for two cards** | **59** | 692 |
| `--mtp-depth 3` | 57 | 653 |
| `--promote 16` | 58 | 692 |

Strata also got a file of popular experts, learned from one 1,500-token answer (`prepare.sh strata-profile`), because
its own published speeds used one. As a server it never saves that file itself. Strataq ran with the settings of
[ENGINE_NOTES_RTX_3000.md](../../../docs/ENGINE_NOTES_RTX_3000.md) and `--ssd-pause-mib 0`, which is not in those notes.
On the same prompts it wrote 78 tok/s, and 92 as the everyday entry (`trials/tuning-3.json`).

**Strataq was slower in the first trials** (`trials/trial-2.json`, `trials/tuning-2.json`): 46 to 72 tok/s an answer.
Strataq answers while it still loads experts, which took 37 to 39 seconds there. By its log, that ended during the first
counted answer, but later answers were slow too, so the loading does not explain it all. Three things changed after
that: `compare.ts` waits until `GET /api/memory` says that the experts are loaded, every program reads a long real text
first, and Strataq got `--ssd-pause-mib 0`. How much each of them brought was not measured. The first start of trial 1
failed, because the model configuration did not name the driver's folder.

## Before Qwen4 is measured

1. **Put its tuned settings in `arms.ts`**, and give llama.cpp the same trial of `--moe-cache-cpu-share` as above.
2. **Let Strataq use its packs.** It keeps a small folder, `strataq-packs`, beside each model. If this checkout wants a
   newer kind than the one there, the user who runs this must be able to write there.

## Not covered

Several conversations at once, pictures, contexts over 32,768 tokens, one card alone, and the quality of the answers.
Whether the three programs load Qwen4 on these cards is not known yet.
