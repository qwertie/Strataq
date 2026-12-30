# Engine notes: RTX 3000 cards (3080 + 3060)

> **Current state:** Summary of `sm_86` (RTX 3080 20 GB + RTX 3060 12 GB on PCIe 3.0 x4) findings on `strata-qwen4`:
> on unequal pairs, size the narrower-link card's layer split so its layers fit completely in its VRAM (8 layers on the
> 3060 beat `auto`'s 4 layers by ~15% decode); single-batch CPU pool (`pool-dep`) + coarse clock cut CPU expert time
> from 0.094 → 0.079 ms/expert; GPU-side expert planning (`--gpu-expert-plan`) is enabled by default on single cards.
> With Qwen4-35B-A3B and Mistral 5 Nano the 3080 runs every layer and the 3060 lends it experts, which is faster than
> any layer split.  Mistral 5 Nano reads a prompt of 12,000 tokens at 3,700 tok/s on the pair
> ([how](#reading-prompts)).

Part of [ENGINE_NOTES.md](ENGINE_NOTES.md), which lists all the parts.

## An RTX 3080 and an RTX 3060 on one PC (4 December 2026)

The PC has an RTX 3080 20 GB on PCIe 3.0 x16 and an RTX 3060 12 GB on a PCIe 3.0 x4 slot behind the chipset (2.8 GB/s
measured), a Ryzen 5 5600G, 46 GB of RAM and a WD SN570 SSD on PCIe 3.0 x4 (2.6 GB/s for random 2 MB reads). It runs
Linux with driver 595.112. The model is Qwen3.8 on strata-qwen4, with greedy answers.

**The layer split.** Both cards, IQ3_S, 400-token answers, one or two starts per value:

| Layers on the 3060 | Decode tok/s | 37K-token prompt tok/s |
| --- | ---: | ---: |
| 4 (what `auto` chose) | 32.7, 30.0 | 1,273, 1,203 |
| 8 | 35.2, 36.7 | 1,346, 1,288 |
| 10 | 36.2 | 1,268 |
| 12 | 31.5 | 1,115 |
| 16 | 30.8 | 1,078 |

With 4 layers, the 3060 used only 3.7 of the 10.4 GiB it had free. Up to 10 layers it holds every expert of its layers,
so its narrow link carries only the hand-off. From 12 layers on, it misses experts and reads them over that link. The
best split gives the card on the narrow link as many layers as it can hold every expert of: 8 layers decoded about 15%
faster here than `auto`. On an unequal pair, try a few splits once, with long prompts as well as short ones.

**Where the SSD speed matters.** The 3080 alone, with 11.5 GB free. The experts that neither the card nor RAM holds are
read from the SSD, for every prompt and less often while the answer is written.

- **IQ3_S:** 13 to 16 GiB of its experts were on the SSD only. An 8.6K-token prompt read about 24 GB from the SSD and ran
  at 740 to 930 tok/s, so prompts are limited by the SSD. Answers read about 2.5 MB a token and decoded at 21 tok/s; the
  SSD costs about 2% of that.
- **Q2_0:** it fits in VRAM and RAM. The same prompt read under 1 GB (the lookup table) and ran at 1,300 to 1,370 tok/s.
  Answers decoded at 38.7 tok/s.

**Where the CPU lane's time goes (7 December 2026).** IQ3_S on strata-qwen4, the 3080 alone and the 8-layer split, the
app's A/B prompts. The setting `lane-timeline=FILE` writes one line per CPU-lane request: when each step started and
ended, and each pool thread's first task, last task and busy time. A request with CPU work had 3.4 experts (5.3
token rows, 7.0 MB). With the changes below it takes a median of about 250 µs, 220 of them in the pool; the GPU's work
between two requests takes a median of 270 µs.

- The pool ran a layer as two batches (gate and up rows, then down rows) with a wait and a one-thread quantization
  between them. Its 6 threads were busy for 81-89% of a batch; most of the rest was the end of each batch, while some
  threads had nothing left to take. One batch per layer (`pool-dep`, as upstream Strata does since 0.1.63) keeps them
  busy for 97%: 0.093 → 0.083 ms an expert.
- On this PC the kernel's clock source is the HPET, so each `std::chrono::steady_clock::now()` is a 1.6 µs system call
  (a coarse clock reads in 6.5 ns). The lane's path read it about 20 times a layer. Diagnostics, timeouts and the
  page pool's recency stamps now use a coarse clock, and unused timers are gone. An expert use in the RAM page pool
  searched its trees from the root six times (2.4 µs a use); it now keeps where the expert's entries are and starts
  from the page the RAM pool knows (1.5 µs a use).
- What is left: the kernels themselves (busy 0.079 ms an expert, 26 GB/s; kq_cpu_bench predicts about the same for
  this mix of 1-, 2- and 3-token experts), about 30 µs a layer of serial work on the lane (planning, quantizing the
  inputs, building the jobs, adding the rows) and 7 precise clock reads a layer for the statistics.
- Tried and dropped: SMT siblings as extra pool workers (`--pool-cores 1-5,7-11`) made decode about 40% slower; 36 or
  12 tasks a phase instead of 18 were slower; huge pages for the experts' memory gave 0.5-1% in kq_cpu_bench.

A/B, base 12f9f8c12 against the change, A B B A, three chat answers per start:

| Setup | CPU ms an expert | Decode tok/s (median of 6) |
| --- | ---: | ---: |
| 3080 alone, first A/B | 0.094 → 0.079 | 61.2 → 63.2 |
| 3080 alone, second A/B | 0.094, 0.107 → 0.095, 0.081 | 58.4 → 63.8 |
| 8-layer split, first A/B | 0.097 → 0.083 | 61.3 → 59.8 |
| 8-layer split, second A/B | 0.097 → 0.085 | 57.7 → 60.7 |

Decode moves 5-10% between starts on this PC, so only the CPU time an expert is clear in two rounds. The first A/B's
build had the one-batch layer and the clock changes but not the page pool's; parity `--exact` against 12f9f8c12
passes for `cpu`, `mix20` and `gpu_stream`.

**The lane's leftovers (7 December 2026, later).** Same PC, pack and prompts, against 5e93a3852. Each change keeps
every bit (parity `--exact`: `cpu`, `mix20`, `gpu_stream`).

- The 9 layers whose down rows are Q2_0 still ran as two batches, with the pool's threads busy for 85-88% of each.
  They now run as one batch too: pool time an expert at those layers 89.7 → 70.7 µs with the 3080 alone, 95.0 → 74.0
  µs with the 8-layer split (lane timeline, one start each; the clock change below was in the same build).
- The GPU host thread waits for each layer's answer on the lane's SMT sibling and read the precise clock once every
  1024 pauses: 100,000-190,000 system calls a second (counted with an `LD_PRELOAD` clock_gettime counter). The token
  path's timers now read the time stamp counter (`fast_now_ns`, Linux x86 only). CPU ms an expert 0.080 → 0.077
  alone and 0.084 → 0.081 split (A B B A, profile totals); the lane's serial steps got faster too (planning 12.0 →
  10.7 µs, input quantization 5.8 → 4.3, adding the rows 4.8 → 3.3, medians alone).
- The lane's thread had no current GPU, so each request's `cudaGetDevice` took ~8 µs (3.9 µs in a test program, 0.024
  after `cudaSetDevice`). The lane now sets its GPU when it starts: planning 10.7 → 1.6 µs a request alone (the split
  switched devices already and stays at 6 µs).
- Left as they are, each under ~1% of a ~650 µs layer (a request and the GPU's work after it): quantizing the inputs
  (4.3 µs), adding the rows (3.3 µs) and the RAM page pool's expert use (`blob()` takes 1.8 µs an expert, ~5 experts a
  request).
- Seen but not changed: with the 8-layer split about 20% of lane requests spend over 0.5 ms building their jobs (under
  1% with the 3080 alone). That start drops the experts the GPU evicts (`--copy-back auto` chose it: copying back 3.3
  GB/s against the SSD's 3.5), so these are probably reads from the SSD (not confirmed).

## Reading a prompt on that PC (7 December 2026)

The same PC, Qwen3.8 IQ3_S, the benchmark's standard settings. "Split" is both cards with `--layer-split auto`, which
put layers 33-47 on the 3060. Speeds are tok/s of one prompt read after a warm-up read, one engine start per value; the
same setting differed by up to 10% between two starts. "Word list" is the benchmark's 14,336-token prompt, "prose"
16,384 tokens of an English document.

**The two cards now work at the same time.** The engine read a prompt in one call per chunk, and each call waited for
both cards. So the 3080 began its second chunk only when the 3060 had finished the first. Now a split reads the whole
prompt in one call when no other conversation is writing an answer, and the 3080 reads the second chunk while the 3060
reads the first. Word list on the split: 864 before, 1,031 and 1,038 after. A stop in the middle of such a read now
keeps every chunk that both cards have read: the 3080 saves its part of the conversation's state at the end of each
chunk, and the stop keeps a restore point there. The word list's 17,261-token version, stopped 7, 9 and 10 seconds into
its read and then sent again: before, 0 tokens were reused (13.4-14.1 s to read it again); now 8,192, 16,384 and 16,384
(9.9, 3.3 and 3.7 s). With the CPU share off, the rows read after such a restore were the same bits as those of a read
that was not stopped. The saves cost no measurable time (word list, A B B A, three reads each: 1,316-1,352 tok/s with
them, 1,318-1,351 without).

**How many experts a chunk uses.** `STRATA_PREFILL_ROUTE_USE=1` prints it for each chunk. Measured on four prompts
(the word list, prose, 16,384 tokens of C++ and of TypeScript), with the chunk set by `--prefill-chunk`. The share of a
layer's 512 experts that at least one token of the chunk uses:

| Chunk (tokens) | Mean | Word list / prose / C++ / TypeScript | Layers, lowest to highest |
| ---: | ---: | --- | --- |
| 256 | 48% | 24 / 52 / 55 / 56 | 34-62 |
| 512 | 57% | 29 / 62 / 66 / 67 | 43-68 |
| 1,024 | 66% | 34 / 70 / 75 / 77 | 53-73 |
| 2,048 | 73% | 39 / 78 / 83 / 85 | 62-80 |
| 4,096 | 79% | 44 / 84 / 88 / 91 | 70-86 |
| 8,192 | 86% | 52 / 89 / 93 / 95 | 79-92 |

If tokens chose experts at random, a chunk of 256 tokens would already use 99% of them. So a chunk that copies only the
experts it uses moves much less: per chunk, on the split's 3060 (its layers' missing experts), 4.7 instead of 8.7 GiB
at 1,024 tokens, 7.2 instead of 9.8 GiB at 4,096 and 9.5 instead of 11.3 GiB at 8,192.

**Copying only the experts a chunk uses.** From 1,024 tokens (3,072 on one card, where the CPU takes part of a shorter
chunk) the engine copied every expert the card lacks, in a fixed order, while the layers run. The routed stream copies
in the same order but skips an expert once the layer's routing shows no token uses it. It is now on by default
(`STRATA_PREFILL_ROUTED_STREAM=0` turns it off). Word list / prose:

| Chunk (tokens) | Split, all copied | Split, routed stream | 3080 alone, all copied | 3080 alone, routed stream |
| ---: | --- | --- | --- | --- |
| 1,024 | 309 / 305 | 790 / 491 | (CPU share) | (CPU share) |
| 2,048 | 544 / 550 | 1,166 / 756 | (CPU share) | (CPU share) |
| 4,096 | 782 / 878 | 1,350 / 1,042 | 1,022 / 1,023 | 1,205 / 1,057 |
| 8,192 | 1,024 / 1,145 | 1,296 / 1,203 | 1,356 / 1,443 | 1,551 / 1,469 |

The answers are the same bits: the prompt's final rows (`STRATA_PREFILL_DUMP_R`) were equal with the routed stream on
and off, on the split at 2,048, 4,096 and 8,192 tokens and on the 3080 alone at 2,048 with the CPU share off. Q2_0 on
the 3080 alone, 8,192-token chunks: 1,822 / 1,699 before, 2,113 / 1,788 after, the same bits. With 1,024 tokens on the
split, the routed stream copied 49% (word list) and 58% (prose) of the experts the 3080's stage lacks, where the chunks
used 39% and 51%: the rest were copied before their layer's routing was known.

**The fused expert kernels skip too.** `STRATA_PF_FUSED=1` runs these packs' experts on the fused kernels, which
group the tokens on the GPU, so the routed stream could not see which experts a chunk uses and copied them all. Now,
with `STRATA_PREFILL_ROUTED_STREAM=1`, each layer's ids are downloaded once its router has run, and the experts no
token uses are skipped as on the MMQ path; the answers are the same bits as without the skipping (prose prompt, final
rows). Word list / prose, two reads after a warm-up, CPU share off, tok/s:

| Setup | MMQ (2 starts) | Fused, every expert copied | Fused, skipping |
| --- | --- | --- | --- |
| Split | 1,292-1,255 / 1,123-1,176 | 1,077-1,085 / 1,109-1,182 | 1,365-1,402 / 1,166-1,245 |
| 3080 alone | 1,512-1,587 / 1,363-1,492 | 1,393-1,407 / 1,346-1,481 | 1,518-1,667 / 1,370-1,538 |

So the fused kernels with the skipping are now the default on cards of compute capability 8.6 (RTX 30 series) for
these packs' formats; `STRATA_PF_FUSED=0` keeps MMQ. Defaults (CPU share on) against `STRATA_PF_FUSED=0`, A B B A,
prose prompts and the word list, two reads each: split +15% at 517 tokens, +9% at 2,053, +2% at 4,102, 0 to +5% at
8,197, word list +8%, 16K prose +4%; the 3080 alone +1% to +4% at every size, never slower. The answers change a
little: the final rows of the 16K prose prompt differ from MMQ's by 5.6% (RMS), where the CPU share moves a 2K prompt's
by 4.3%.

**What the two defaults do to the answers** (8 December 2026). `npm run parity` feeds a short question and checks
the answer, so only the question runs on the prompt path. Its new `--prompt-file` asks a long one instead: here prose
of 1,144 and 4,453 tokens, with the same forced answer of 128 tokens in every run, scored in the `cpu` setup (every
expert of the answer on the CPU, so the decode is the same and only the prompt path differs). Mean KL of the next-token
distribution against the first run, top-1 agreement in brackets:

| Change | 1,144 tokens | 4,453 tokens |
| --- | --- | --- |
| 3080 alone, CPU share off: `STRATA_PF_FUSED=0` against the default | 1.7e-3 (98.4%) | 1.5e-3 (98.4%) |
| the same, the default again (noise) | 6.5e-4 (97.7%) | 6.2e-4 (99.2%) |
| 3080 alone, defaults: `STRATA_PF_FUSED=0` | 1.2e-3 (99.2%) | 1.3e-3 (99.2%) |
| the same, the default again (noise) | 1.3e-3 (97.7%) | 7.9e-4 (98.4%) |
| Split (auto): `STRATA_SPLIT_CPU_SHARE=0` | 1.4e-3 (100%) | 6.3e-4 (99.2%) |
| the same, the default again (noise) | 1.4e-3 (100%) | 8.0e-4 (100%) |

Two starts of the same build do not give the same bits even with the CPU share off, so each change is compared with
the noise of a second start. The fused kernels move the answers about 2.5 times as much as that noise, less than the
mean KL of about 0.004 below 1,024 tokens accepted for the CPU share on one card; so they stay the default. The CPU
share on a split moved them no more than the noise did.

Below 1,024 tokens a chunk still waits for each layer's routing and then copies the experts it uses. The 2x gap
noted here before (the 3080 alone at 512 tokens: 301 against 604 tok/s) was mostly the CPU share, which only that path
has, and the routed stream being off. Like for like (CPU share off, 3080 alone, prose and C++, 512 tokens, three reads
after a warm-up, one start each): waiting for the routing 218-236 tok/s, routed stream 172-199, every expert copied
148-153; at 256 tokens all three about 140. With 510 tokens the routed stream copied 12,690 of the 18,355 experts the
3080 lacks, where the chunk used about 54% of them (`STRATA_TRACE=1`, `STRATA_PREFILL_ROUTE_USE=1`): before a layer's
routing is known it copies that layer's experts in id order, and a fifth of what it copies is never used. That is the
extra 0.36 s of waiting for copies in its 2.5 s (`STRATA_PREFILL_TIMING`). Fewer copies queued ahead do not help:
`STRATA_PREFILL_ROUTED_STREAM_DEPTH=4` copied as many and read 141-166 tok/s, `=1` 121-137. Copying the likeliest
experts first would need the walk to take a layer's experts out of id order; that was not done.

**Even chunks on a layer split.** `--prefill-pipe 1`, now the default on a layer split, reads a prompt in as many chunks
as before but of equal size, so that neither card waits long for the other: the word list in two chunks of 7,168
tokens instead of 8,192 and 6,144. With the routed stream on, two starts each in the order off, on, on, off, the word
list's second read in each start: auto split 1,302 and 1,308 tok/s off, 1,324 and 1,332 on; the 3060 first with 8
layers (`--layer-split 8`, the split the notes above found best) 1,562 and 1,564 off, 1,568 and 1,576 on. The prose
prompt's last chunk is 10 tokens, so it is read as before. `--prefill-pipe 0` turns it off.

**The CPU share on a layer split.** On one card the idle CPU computes some of the experts a short chunk lacks, so
fewer are copied over PCIe. A layer split never gave its cards the CPU, so `STRATA_PREFILL_CPU_SHARE=auto` did nothing
there. Now every card of a split has it, one card at a time. Auto split, prose prompts, tok/s of two reads after a
warm-up, CPU share off (one start) and `auto` (two starts):

| Prompt (tokens) | 37 | 133 | 517 | 1,029 | 2,053 | 3,077 |
| --- | --- | --- | --- | --- | --- | --- |
| Off | 17-24 | 98-110 | 215-218 | 317-325 | 479-482 | 614-615 |
| Auto | 17-24 | 147-182 | 377-406 | 504-571 | 653-666 | 688-719 |

So the share is now on by default on a layer split of two cards (CUDA only), as on one card:
`STRATA_SPLIT_CPU_SHARE=0` or `STRATA_PREFILL_CPU_SHARE=0` turns it off. Three or more cards were not measured and
keep it off.

Three parts of upstream's share (431a26db1) came across too: the CPU's copy of the layer's input goes over its own
stream, so the GPU's wait for the routing no longer waits for it; the activations are converted on all pool threads;
and the pinned buffers are taken when the prompt path starts, not in the first prompt. Two starts each, A B B A, the
same prompts: on the split +3% to +6% at 517 to 3,077 tokens, on the 3080 alone +2% to +4%.

`STRATA_PREFILL_CPU_SHARE_NT=N` (upstream 16c3fa0cd, off by default) lets the CPU take experts that up to N of a
chunk's tokens use, not only up to 8. N=32 against the default, the same runs: on the split up to 10% faster but within
the spread between starts, on the 3080 alone no change. It stays off.

**Which experts the CPU takes** (8 December 2026). The share used to give the CPU only experts that at most 8 of a
chunk's tokens use. On the 3060 alone that left the CPU idle most of the time: at 1,031 tokens it computed 4,700
experts (about 3 tokens each) in 0.8 s while the GPU waited 7.5 s for 9,500 copies over its x4 link; at 264 tokens
0.9 s against 3.0 s; on the 3080 alone 0.6 s against 1.5 s. Measured on this PC (IQ3_S, experts of about 2.2 MB, 5
AVX2 workers; a least-squares fit over 466 layers, r² 0.99), the CPU takes 0.03-0.05 ms per expert plus 0.024 ms per
token it computes, and the GPU 0.8 ms per expert it copies on the 3060 (2.8 GB/s) and 0.23-0.33 ms on the 3080.
So an expert that 20 tokens use still costs the CPU less than the 3060's link. All on the CPU
(`STRATA_PREFILL_CPU_SHARE=1`, `STRATA_PREFILL_CPU_SHARE_NT=256`, 3060 alone): 264 tokens in 3.5-3.8 s (the old share:
4.4-5.0 s), 1,031 in 10.5-10.7 s (8.5 s).

Now the CPU takes the experts with the fewest tokens first until its predicted time reaches the GPU's for the rest
(`strata/common/experts/cpu_share_rule.hpp`). The prices are learned while the prompt is read, from the layers the CPU
took part in: the CPU's time per expert and per token, its time to fetch and convert the layer's input, and the GPU's
time beside its copies. A copy is priced at the link speed probed at start, and each token row the CPU sends back is
priced the same way. A CPU that ends late holds the layer up, so the CPU stops short by how far its predictions
missed so far. With nothing else changed the CPU then ended about 10 ms a layer after the 3080's GPU (at 14 GiB,
3,072 tokens) and the on/off check flipped sharing off for most of some prompts, because on that link the CPU saves
about what it costs. So under the new rule the check now weighs it against the old rule, not against none. At
1,031 tokens on the 3060 the CPU now works 3.6 s and the GPU 4.2 s. The 8-token limit no longer applies
(`STRATA_PREFILL_CPU_SHARE_NT` still sets one); the share still stops at 3,072-token chunks (not measured above).
`STRATA_PREFILL_CPU_SHARE_RULE=count` brings back the old rule. A B B A, two reads each after a warm-up read of the
word list and a 10-second pause after each read, prose, tok/s (the machine was busier during the 3060 and split runs
than in earlier ones, so compare within a row pair):

| Setup | Rule | 264 | 1,031 | 3,072 |
| --- | --- | --- | --- | --- |
| 3060 alone | old | 44.1-58.9 | 101.9-112.8 | 189.5-222.8 |
| 3060 alone | new | 69.9-83.4 | 160.4-165.7 | 245.5-289.8 |
| 3080 alone, `--gpu-mib 14336` | old | 154.5-167.1 | 382.2-386.0 | 712.1-741.3 |
| 3080 alone, `--gpu-mib 14336` | new | 154.3-165.3 | 379.2-389.7 | 714.8-733.6 |
| Split, auto | old | 219.4-270.0 | 579.1-659.3 | 884.2-977.6 |
| Split, auto | new | 249.3-294.7 | 628.1-670.9 | 935.2-1,021.0 |

8,192-token prompts do not use the share (an earlier build: the same speed both ways). Decode, the old app's standard
benchmark, on the 3080 at 14 GiB in the order old, new, new, old: 45.0-54.9 against 47.5-52.4 tok/s; one start each
on the 3060 alone, 18.8-18.9 against 18.7-19.4, and on the split, 66.2-71.4 against 66.0-70.6 (an earlier build of the
rule; decode does not run it). Mean KL of the next token against the share off after a 1K prompt (128 forced tokens):
on the 3060 alone 1.24e-3 against the old rule's 1.52e-3, on the 3080 at 14 GiB 1.01e-3 against 1.27e-3; two starts
of one build differ by 0.93e-3 to 1.71e-3. Top-1 agreement was 99.2-100% throughout.

**The share on a Strix Halo** (9 December 2026). Ryzen AI Max+ 395 (gfx1151), Windows, IQ3_S, `--gpu-mib 14336`
and a 24 GiB RAM pool, so the GPU held about 5,000 of the 24,576 experts and the RAM about 12,300 (the rest read from
the SSD). One engine start per column, A B C C B A, the second read after a warm-up read and a 30-second pause,
seconds: A is the share off with `--prefill-stream-min 128` (which sent every chunk of 128 tokens or more down the
stream of every expert, where the share does not run), B the old rule and C the new one, both at the default
stream threshold.

| Tokens | A, share off | B, old rule | C, new rule |
| ---: | --- | --- | --- |
| 264 | 8.2-9.7 | 3.7 | 3.2 |
| 1,031 | 10.0 (one start 26.8, cause not found) | 7.3-7.6 | 7.1-8.0 |
| 3,072 | 14.0-14.9 | 12.1-12.7 | 12.4 |
| 8,192 | 23.7-24.7 | 24.7-25.1 | 24.8-26.4 |

So the share is now on by default on every AMD card, as on NVIDIA's (`amd_prefill_share_default`; gfx12 keeps its
own limit). Like everywhere, it arms only when the card lacks experts.

**The automatic layer cut for prompts** (8 December 2026). With the 3060 first, `--layer-split auto` wants 2 layers
on it for decode; a card with fewer than 3 is searched again (#1616), first with each card owning at least its share
of the layers by its room for experts (#2644): 17 on the 3060. Prompts read faster with fewer. `--layer-split K` (K
layers on the 3060), prose of 1,031 and 4,104 tokens and the word list, one read each after a warm-up read of the word
list, two starts each, tok/s; decode is the median of three 256-token chats per start:

| Layers on the 3060 | 1,031 | 4,104 | 14,334 | Decode |
| ---: | --- | --- | --- | --- |
| 4 | 227-233 | 891-926 | 1,428-1,500 | 44.7 |
| 6 | 231-237 | 970-979 | 1,566-1,648 | 47.5 |
| 8 | 278-279 | 986-996 | 1,606-1,629 | 50.5 |
| 10 | 239 | 977 | 1,610 | 52.2 |
| 12 | 230-239 | 961-968 | 1,616-1,617 | 52.1 |
| 14 | 233-234 | 905-906 | 1,561-1,577 | 53.2 |
| 17 (the old auto) | 223-224 | 787-788 | 1,332-1,333 | 47.4 |

(The 1,031-token read came right after the warm-up read, while the experts that read's buffers evicted were being
copied back; one start with 10 layers ended there with "verify batch: timed out at layer 0".) The retry now shares
the layers by a prompt's cost instead (`split_rules::get_prompt_chunk_ms`, `find_prompt_stages`): per card, a chunk of
1,024 tokens takes max(compute, copies) on its layers. Compute is the card's decode-layer time (its SMs x clock)
times a factor measured on the 3080; copies are 66% (what such a chunk uses) of the bytes of its layers' experts that
its pool cannot hold while the prompt path borrows its buffers, over the host link the engine probes at start. A chunk
goes through the cards in turn, so the cut with the least sum wins; it is written for any number of cards, but only
two were measured. The 66% and the factor are Qwen3.8's (`qwen38::kPromptPrice`); DeepSeek V4.1 has not measured
them, so its automatic cut still shares the layers by room. On this PC a 3060 layer costs 22 ms while the card holds all its experts and 224 ms beyond (its x4
link), a 3080 layer 47 ms (its copies), so the 3060 gets the 11 layers it can hold. Auto (11) against the old auto
(17), A B B A, two reads each: 1,031 tokens 234-250 against 209-235 tok/s (+7%), 4,104 tokens 978-1,040 against
786-818 (+26%), the word list 1,610-1,635 against 1,323-1,339 (+22%); decode 49.3-63.0 against 44.7-60.3 per chat.

**Slow reads after a start.** One engine start, the word list read 4 times, 3 starts: the first read took 12.6 s each
time, every later read 11.0-11.2 s; no read stood out. In other runs single chunks took 4 to 17 s longer, all of it
"host staging" (`STRATA_PREFILL_TIMING`): the RAM's page pool takes experts only while the engine serves, so an expert
neither it nor a card holds is read from the SSD. Reading the same 14K-token prompt 8 times in one start read about
1 GB from the disks each time (`/proc/diskstats`; 1 MB in 10 s with the engine idle), and each read was a little slower
than the one before (11.07 to 11.81 s). Why the pool does not keep those experts: below.

**Why the experts are read from the SSD again** (8 December 2026). The RAM pool's counters (`EXPERT_TRAFFIC`'s
`ssd_bytes`), printed after each request by a temporary line, IQ3_S, 32 GiB RAM pool, one start each:

| Setup | Read | From the SSD a read |
| --- | --- | --- |
| 3060 alone | prose, 270 / 1,037 / 3,078 tokens | 3.6-5.1 / 4.7-5.2 / 12.5-13.2 GB |
| 3060 first with 8 layers, then the 3080 | the word list, 4 times | 10.3-11.0 GB |

Most of it comes from the OS's file cache (the disks read about 1 GB a read, as above); `ssd_bytes` counts what the
engine asks the file for. Two things add up:

- The prompt path borrows its buffers from the pools (5.69 GiB of VRAM for 8,192-token chunks on the split), and the
  cards' experts that leave for them are not in RAM: the RAM pool leaves the GPUs' experts to them, and the copy back
  to RAM moved none in these runs ("0 copied back to RAM" in the lend's line; why was not found). So the chunks read
  them from the SSD, and afterwards the cards' refill reads them once more.
- The RAM pool takes experts only between requests: `fill_round` runs when the engine is idle and after the GPUs'
  own refill. Prompts read back to back leave it no time, so the experts it lacks stay missing (on the 3060 alone
  4,730 after the first read, 5,841 after eight more), and an expert the prompt path reads from the SSD goes to a
  staging buffer, not into the pool. On the 3060 alone the pool could not hold them all anyway (32.5 GiB for about
  35 GiB of experts the card lacks).

Keeping each expert the prompt path reads from the SSD in a free page of the RAM pool (`RamExperts::copy_blobs`, no
expert giving way) was tried, A B B A: the 3060 alone read the same bytes and at the same speed (no free pages); the
split read the word list 1-5% faster per start (1,655 against 1,601 tok/s on average, within the spread between
starts) but still read 4-11 GB a read from the file, as the RAM pool's own lend then evicts what it kept. It was not
kept. Copying the lent experts back into RAM, or letting the RAM pool hold the experts the cards lend out, would be
the fix; it was not done.

**Where a short prompt's time goes** (8 December 2026). Prose, two reads of each size after a warm-up read of the word
list, defaults (CPU share on), `STRATA_PREFILL_TIMING=1`, seconds of the whole request and, in brackets, the prompt
path's own wait for expert copies:

| Tokens | 3080 alone | 3060 alone | 3060 alone, CPU share off | Split, auto (17 on the 3060) |
| ---: | --- | --- | --- | --- |
| 264 | 1.4-1.7 (0.23-0.30) | 5.2-6.7 (2.7-3.2) | 9.5-10.7 | 2.3-3.9 (0.02-0.08) |
| 1,031 | 2.3 (0.69-0.70) | 9.0-9.1 (6.4) | 14.2 | 2.1 (0.09-0.29) |
| 3,072 | 3.6-3.8 (1.8) | 15.8-15.9 (12.1) | 15.8 | 4.4-4.6 (0.65-1.39) |

The 3060 alone waits for its link: 6.4 s at 1,031 tokens is 18 GB at 2.8 GB/s, about three quarters of the 66% of
the ~37 GB of experts it lacks that such a chunk uses; the CPU computes the rest. The 3080 alone waits 0.7 s (9.4 GB
at 13.4 GB/s), and below 3,072 tokens its GPU also stands idle while the host hands over each layer's copies
(0.33-0.50 s of "gather"). So both cards are limited by the copies, as the bytes and the link speeds predict, and the
expert maths is not the limit. Outside the prompt path a request spends about 0.12 s before the read (taking up the
conversation) and 0.06-0.09 s on the turn's last 6 tokens, which are read through the decode windows
(`--short-read`) after a restore point. The split's slow first short read comes after the long warm-up read: that
read's buffers evicted about 2,500 experts, and their refill from the SSD runs during the next reads (one 264-token
read took 12.8 s).

The CPU share copied the whole of each layer's input to RAM, though its experts read only some of the tokens. The GPU
now gathering only those tokens' rows into mapped RAM (after the routing) was measured A B B A at 264 to 3,072
tokens: the 3060 alone and the 3080 alone within 0.5% and 1%, the split with 10 layers on the 3060 0-3% faster, within
the spread between starts. The copy runs in the other direction of the link than the experts, so it was not in the
way. It was not kept.

**One path for the copies: a design** (not built). The routed stream copies a layer's experts in expert-id order before
the layer's routing is known, and the walk computes them in the same order; at 512 tokens it copied 69% of what the card
lacks where the chunk used 54%. Copying the likeliest experts first would copy fewer unused ones, but the walk's order
of the products would change, and with it the bits. A way that keeps the bits: keep each expert's ring slot (its
position in id order, `k % ring`) and the walk's order, and change only the order in which the issuer fills the slots,
by the experts' routing frequency in the profile or in the previous chunk. The walk then waits for each slot's own copy
event, as now; an expert copied late only delays its own turn. This needs a ring that holds one layer's lacked experts
beyond the copies in flight (on the 3080 alone about 360 experts, 0.65 GB; `ring_slots` allows up to 512 within its byte
budget), so that the issuer can fill any slot of the current layer. What it could save: the unused copies before the
routing, at most the 15 points between 69% and 54% at 512 tokens, about 0.1 s of the 3080's 2.5 s at that size, less
where chunks use more of their experts (79% at 4,096 tokens). Below 3,072 tokens on one card the CPU share's staged walk
runs instead, which waits for the routing and copies only the used experts; so the gain is limited to a split's chunks
of 1,024 to 3,072 tokens and one card's above that.

## The GPU's own plan on one card (7 December 2026)

Since 2026-12-04 one card can plan for itself which missing experts it reads over PCIe, instead of waiting in each
layer for the CPU's plan (`gpu-expert-plan`). Measured with Qwen3.8 IQ3_S, `STRATA_GPU_EXPERT_PLAN=0` against the
default, standard benchmark settings:

| Setup | GPU plan | CPU plan | Rounds |
|---|---|---|---|
| RTX 3080 alone (nixos) | decode 45.9, prompt 1,300 tok/s | 46.5, 1,293 | 2 |
| RTX 3060 alone (nixos) | decode 18.9, prompt 366 | 17.2 (-8.8%), 367 | 2 |
| Strix Halo, all experts on the GPU (`--gpu-mib 55800`) | decode 46.8, prompt 8K 714 | 46.3, 724 | 2 |
| Strix Halo, half the experts (`--gpu-mib 29700`) | ms a token per chat: 25.4-35.1 | 24.7-30.0, faster in 6 of 6 | 4 |

So the GPU's plan stays the default on a discrete card, and an integrated GPU now has the CPU plan by default
(`is_gpu_plan_chosen`). On the Strix Halo with half the experts, the CPU's plan sent many more experts to the GPU's
pool (10,600-24,000 a chat against 1,300-2,000).

## RTX 3000 cards against upstream's defaults (7 December 2026)

Upstream Strata turns on about 17 switches by default on sm_86 cards; Strataq turns on 7. Each missing one that
Strataq has was tried on the nixos PC's RTX 3080 + RTX 3060 split (Qwen3.8 IQ3_S, 2 rounds, decode 54.8 and prompt
888 tok/s without them). None was faster, so none became a default:

| Switch | Decode | Prompt | Answers |
|---|---|---|---|
| `STRATA_EXP_MODE=8` | 52.1 | 883 | same |
| `STRATA_LFUSE=1` | 54.4 | 879 | same |
| `STRATA_GDN_TC=1` + `STRATA_GDN_CONVL2=2` | 51.8 | 892 | changed |
| `DEQUANT_SIDE`, `PLE_COMPACT`, `PLE_COPY_STREAM`, `HC_UPMIX` together | 52.9 | 883 | changed |
| `STRATA_ADAPT_OVERLAP=off` (Strataq's own, for contrast) | 46.8 (-14.5%) | 886 | same |

- **Fused prompt kernels** (`pf-fused`), each card alone: 1K prompts 365 -> 387 tok/s on the 3080 and 89 -> 93 on the
  3060, 4K to 16K within 1%; per layer they are 1.4x faster than MMQ at 2K-token chunks, so the expert math is not
  what limits long prompts. They are now an sm_86 default. On the Strix Halo they never run for IQ3_S: its experts
  take the dequantize + GEMM path at 1K and 8K alike.
- **Upstream's one-token CPU rows** (`cpu-iq-all-exact1`, ggml's AVX2 dot with Q8_K activations), on the Ryzen 5 5600G
  of that PC: 2-31% faster per expert than the Q8F rows in the micro-bench, but decode on the 3060 alone 19.13 ->
  19.14 tok/s and on the 3080 alone within noise (4 rounds each). Not taken; the branch `exact1-experiment` was deleted.
- **CPU prompt share** on one card, on against off: 3080 158/124 tok/s at 264 tokens, 443/291 at 1K, 666/561 at 2K;
  3060 45/26, 113/63, 172/123. It stays on. Short prompts on one card stay slow even so (1K tokens: 2.8 s on the 3080,
  9 s on the 3060); the cause is not known yet.

## Mistral 5 Nano on that PC (27 and 28 December 2026)

The PC now has a Ryzen 9 5900XT, whose RAM was read at 28 GB/s by 8 threads, and the RTX 3080 is on PCIe 4.0 x16
(24 GB/s measured). The driver is 620.73.04.

### The real model on both cards

`Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE-F32` (its dense weights loaded as 8 bits) with its drafter. Eight chats,
300-token answers at temperature 1, one start each,
`--layer-split auto --draft-rule speculative --ram-mib 30720 --vram-reserve-mib 1024`. The desktop was in use and took
3 GB of the 3080. Before is commit dd6ecb895:

| Chat (tokens of its prompt) | Answer tok/s, before | Now | Experts a step on the CPU, before | Now |
| --- | ---: | ---: | ---: | ---: |
| Code (38, the first after the start) | 54 | 61 | 215 | 135 |
| A recipe (29) | 56 | 65 | 160 | 80 |
| A document (4,366) | 64 | 74 | 94 | 62 |
| German (33) | 57 | 67 | 103 | 43 |
| A story (32) | 60 | 77 | 83 | 40 |
| C++ file (1,766) | 61 | 76 | 118 | 85 |
| Tips (32) | 61 | 72 | 143 | 63 |
| TypeScript file (2,297) | 69 | 82 | 91 | 64 |
| **All** | **60** | **71** | | |

A second run of five of the chats gave 75 tok/s. Repeated runs differ by some 5%, as the answers do. Prompts of 1,766
to 4,366 tokens were read at 1,060 to 1,250 tok/s before and now. What changed:

- **Which experts the cards hold.** A real text uses its experts in bursts, which the stand-in below does not. So the
  counts of their uses now halve every 16 steps instead of 197, the pools change every step, and an expert may take the
  place of one of another layer (`choose_swaps_across_layers`).
- **Waits for copies.** The guess of the drafter was copied to RAM behind the experts that were leaving the 3080, which
  took 2 ms a step; the GPU now writes it to RAM itself. The CPU waited 6 ms for an expert that had just left the 3060,
  about every fifth step; experts that will soon leave are now copied to RAM ahead (`copy_back_ahead`). And the two
  cards' experts move in one batch, where the second batch used to wait for the first.
- **Moving experts while the drafter guesses** (`PagedModelFacts::adapts_while_guessing`), as the CPU is free then.
- **`--draft-rule speculative`**, which this model ignored: the drafter now draws its guesses, and they are judged with
  the chances it gave them. That kept 45% of the guesses instead of 42%, with answers drawn from the same distribution.

Of a 27 ms step, 21 to 22 ms check the guesses, 2.5 ms make them and 2.5 ms move experts, partly at the same time. In
most layers the 3080 sets the pace, most of all with its dense weights. In about a quarter of them it waits for the CPU,
which reads each missing expert from RAM (0.12 ms). **This PC's RAM runs at 2133 MT/s though its modules are made for
3200**: their profile (XMP) is off in the BIOS. What it would bring was not measured.

### Guesses from the text and by cost

Since 29 December a step can check up to 16 rows of guesses that a lookup made from the text itself, and the planner
sizes the drafter's windows by measured step times
([ENGINE_NOTES_PAGE_POOL.md](ENGINE_NOTES_PAGE_POOL.md#drafting)). Both cards, prompts of Basalt-Ampere's benchmark: a
chat and an essay at temperature 0.6, and a JSON array of 200 objects, greedy. Ranges in tok/s:

| | Answers of each | Chat | JSON | Essay |
| --- | ---: | ---: | ---: | ---: |
| Mistral 5 Nano, before (4dd31c2ac) | 2 | 72-85 | 149 | 79-81 |
| Mistral 5 Nano, now | 2 | 75-76 | 345-351 | 82-84 |
| Qwen4-35B-A3B Q6_K, before, `--lookahead 7 --draft-confidence-pct 75` | 4 | 161-169 | 321-335 | 126-142 |
| Qwen4-35B-A3B Q6_K, now, `--lookahead 7 --draft-confidence-pct 0` | 4 | 151-177 | 418-486 | 129-147 |

- **Only repetitive text got clearly faster.** In the JSON answers, 99% of Qwen4's guesses and 98% of Mistral's were
  kept, in windows of 14 and 12 rows on average. Chats and essays are level: their speeds differ more from one answer to
  the next than between the builds. The PC was also in use during the later Qwen4 runs, whose steps took 10% longer.
- **Sizing by cost is worth about 2% over the best fixed limits**, by replaying recorded guesses at measured step times
  (Qwen4: 175 against 171 tok/s in chats, 144 against 142 in essays). Both drafters are too sure of themselves: of
  guesses with a probability of 0.5 to 0.7, a third was kept at temperature 0.6.
- **Pausing a drafter that does not seem to pay was dropped.** It gained nothing in the replay, and in one of four starts
  the slow first steps kept Qwen4's drafter off for 500 steps (117 instead of 185 tok/s).

### Lent experts or split layers

There are two ways to use the second card. With **lent experts**, the 3080 runs every layer, and the 3060 computes the
popular experts that it holds at the same time. With **split layers**, each card runs a part of the layers, and they
take turns. Lent experts are faster here, so `--layer-split auto` uses them where the cards can (`take_lenders`).
`--remote-experts off` splits the layers instead.

Measured on 28 December with the real model, greedy answers, `--draft-rule speculative --ram-mib 30720
--vram-reserve-mib 1024 --ssd-pause-mib 0`, each start warmed up with a long text. "Answers" are four of 512 tokens,
"reading" is a text of 10,456 tokens. Medians and ranges in tok/s
([raw data](../benchmarks/bespoke/2026-12-28-mistral-two-gpus/)):

| | Starts | Answers | Reading |
| --- | ---: | ---: | ---: |
| Lent experts, 373080ea2 | 3 | 84.0 (78.5-84.1) | 1,190 (1,177-1,212) |
| Lent experts, now | 3 | 85.5 (84.2-86.2) | 1,211 (1,210-1,213) |
| Split layers, 373080ea2 (8 layers on the 3060) | 3 | 68.3 (66.8-68.7) | 987 (925-990) |
| Split layers, now (8 layers) | 2 | 67.7 (66.6-68.9) | 984 (979-989) |
| Split layers, with the other engines' planner (14 layers) | 1 | 54.1 | 540 |
| `--layer-split 9`, 373080ea2 | 1 | 70.2 | 998 |
| `--layer-split 9`, now | 1 | 70.8 | 1,006 |

- **How the layers are split changed, not how fast that is.** "Now" is qwertie's layer split, whose cut can move while
  the engine runs. It replaced the one of 373080ea2.
- **Where to cut.** The planner that Qwen and DeepSeek use gave the 3060 14 layers, more than it can hold every expert
  of. So this model fills the cards in order instead: each card but the last gets as many layers as it can hold every
  expert of (`LayerSizes::fills_cards_in_order`). Nobody measured that rule with Qwen or DeepSeek, but Qwen3.8 was also
  faster with 8 or 10 layers on the 3060 than with more (above).

### Reading prompts

Since 29 December a prompt of up to 20,480 tokens goes through each layer as a whole, 2,048 tokens at a time, before
the next layer's turn (`src/models/nemochonk/prompt.cpp`). Before, every 2,048 tokens went through the whole model, and
each time the 3080 copied the experts again that only the RAM has. This is how Basalt-Ampere reads prompts. Real text,
both cards, `--max-context 16384 --ram-mib 30720 --vram-reserve-mib 1024`, two starts each, three prompts of each length
a start. The time runs from the request to the first token of the answer:

| Tokens | Before (3c2f41380), s | tok/s | Now, s | tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 300-360 | 1.01-1.25 | 240-360 | 0.85-1.15 | 280-430 |
| 1,460-1,750 | 1.65-2.43 | 720-1,030 | 1.10-1.32 | 1,300-1,540 |
| 6,120-6,270 | 4.75-6.01 | 1,040-1,290 | 1.73-1.96 | 3,210-3,560 |
| 11,700-12,100 | 9.67-10.92 | 1,110-1,220 | 3.11-3.33 | 3,630-3,760 |

The 3080 alone and 30 GB of RAM have no room for some 8% of the experts. That way 12,000 tokens were read in 4.1 s
instead of 13.0, and 6,000 in 3.1 instead of 6.5 (one start each). The CPU computes those experts from the SSD, and now reads each
once a prompt instead of once for every 2,048 tokens.

What an 11,800-token prompt cost the 3080, from a timeline of its kernels and copies (CUPTI, one read each):

| | Before (3c2f41380), ms | Now, ms |
| --- | ---: | ---: |
| Copies of experts from RAM | 5,470 (123 GB) | 1,090 (26 GB) |
| Routed experts, their copies within the GPU included | 1,620 | 830 |
| Recurrent layers' scan (`gdp_scan`) | 1,060 | 410 |
| Attention over the cells found (`attend`) | 710 | 130 |
| Dense products (cuBLAS), unpacking their weights included | 1,010 | 1,130 |
| Some kernel runs | 5,120 of 9,810 | 3,100 of 3,150 |

- **The copies now run beside the kernels.** Before, the 3080 waited for them almost half of the time. Now it computes
  for 98% of a long read. For 1,700 tokens the copies are still what takes the time: 21 GB at 23 GB/s.
- **The experts** in the 3080's memory are read where they are, by Basalt-Ampere's int8 kernel (`moe_mxfp4_i8.cu`), which
  does the arithmetic of llama.cpp's. They used to be copied into a buffer first.
- **The scan** updates a state three times a token, one after the other. Its kernel left most of the GPU idle. It now
  uses four times as many blocks and no barrier between the updates.
- **The attention** now multiplies on tensor cores and reads the next cells meanwhile.
- **Restore points** no longer end a read. The one near a prompt's end cost another copy of most experts, so the engine
  mostly left it out on this PC. It is now always kept.

About 0.2 s of each time before was no reading at all: with `--ssd-pause-mib 0` the engine wrote the
conversation before it to the SSD, only to delete it (`move_to_ssd`).

**Memory.** What a read keeps of each token between two layers takes 54 KB, 0.6 GiB for 12,000 tokens. It is borrowed
from the 3080's pool while the prompt is read. About 190 experts leave the pool for it, and are back about 0.2 s after
the read. Prompts of up to 2,048 tokens borrow nothing. The buffers in RAM through which the cards and the CPU exchange
a prompt grew by about 0.5 GB.

**Do the answers change?** Prompts of 300 to 12,000 tokens, each followed by the next 64 tokens of the same text
(448 positions in all): the next token's probabilities moved by a mean KL divergence of 1.5e-3 and 1.7e-3 between the
new engine and two starts of the old one, and by 1.5e-3 between those two, whose cards held other experts. The likeliest
token was the same at 435 of the positions, and at 432 between the old starts. Answers are written as fast as before:
82 / 353-378 / 86-90 tok/s for the chat, the JSON list and the essay, against 82-83 / 372-377 / 89 (two starts each).

**What was not done.** The 3060 is idle for more than half of a long read. Over its slow link it could fetch and compute
about 20 of a layer's 230 experts in RAM meanwhile, but the buffers for that would take 64 experts' places from its pool.
Prompts of a few hundred tokens still cost nearly a second, as they need most experts too. Only this pair of cards was
measured. AMD cards keep the old way through each layer for their experts, and nobody has compiled this for them.

### A stand-in of random weights

**These numbers are not the real model's.** They were measured with a stand-in of random weights, which
`engine/tests/nemochonk/make_synthetic_model.cpp` writes: the real model's 40 layers, sizes and formats (MXFP4 experts,
Q8_0 dense weights), and some experts more popular than others. Its answers mean nothing, its drafter never guesses
right, and how often a real text needs a missing expert may differ. One start each, a 1,000-token prompt twice,
200-token answers, no drafter, `--ram-mib 28000 --concurrent 1`:

| | Prompt tok/s, first and second | Answer tok/s, first and second |
| --- | ---: | ---: |
| v0.3.0 (becb4ce80) on the 3080, with a workaround so that it starts | 71, 108 | 21, 31 |
| Now, on the 3080 | 391, 1,019 | 34, 66 |
| Now, on both cards (`--layer-split auto`) | 1,137, 1,427 | 60, 73 |

A 4,000-token prompt after these read at 1,425 tok/s on the 3080 and 1,873 on both. The first request is slower because
the cards still learn which experts are popular.

Where the time went, and what changed:

- **Prompts.** For every 128 tokens, the GPU read each missing expert over PCIe again. Now each expert that a chunk uses
  is copied once (`prefill::StagedReluExperts`) and multiplied with all its tokens by llama.cpp's MMQ kernels.
- **Missing experts in an answer.** The GPU stopped to read them over PCIe. But this model's routed experts take their
  input from before the layer's mixer, so the CPU now computes them while the GPU runs the mixer and the shared expert.
- **The second card.** With the layers split, the cards wait for each other: with layers 0-8 on the 3060
  (`--layer-split 9`), a step took 15.9 ms (commit dd6ecb895). With `--layer-split auto` the 3080 runs every layer,
  and the 3060 computes the popular experts it holds (`LentExperts`) at the same time: 13.9 ms. Only 3 KB a token go
  over its slow link for each layer. Qwen4-35B-A3B [does the same](#qwen4-35b-a3b-on-that-pc-29-december-2026).
  Qwen3.8 and DeepSeek lend experts too, but between cards that split the layers, and theirs do not follow the use
  (`PagedModelFacts::adapts_lent_experts`): nobody has measured that.
- **Learning the popular experts.** A prompt's experts now count like an answer's, and the pools take in up to 64
  experts a round instead of 8 (`choose_adaption`). How fast the counts fade was chosen anew with the real model.

**What is left** of a step of one token on the 3080, by kernel: about 7 ms are the dense weights, 4.4 GB that are read
for every token at some 660 GB/s, close to what the card's memory can do. Only the drafter gets around that, since a
step reads them once for all of its tokens. Checking three guesses, a step took 22 ms on both cards, making the guesses
included. So 100 tok/s need 2.2 tokens a step: 1.2 of 3 guesses right. The commit that added the drafter counted 39 to
44% right in three chats on a Strix Halo.

## Qwen4-35B-A3B on that PC (29 December 2026)

Qwen4-35B-A3B Unbound Q6_K, 27 GB of experts, with `--lookahead 7 --draft-rule speculative --max-context 16384`. As
with [Mistral 5 Nano](#lent-experts-or-split-layers), there are two ways to use the second card, and lending is the
faster one: the 3080 runs every layer, and the 3060 computes the experts that it holds at the same time.
`--layer-split auto` now does that (`take_lenders` in `qwen38/paged_model.cpp`). `--remote-experts off` or
`--layer-split N` split the layers.

Only this model on this pair of cards was measured, so `auto` still splits the layers in the other cases:

- The model is not Qwen4-35B-A3B, or its experts are in a format that a lender cannot compute.
- The cards together have room for every expert. Then no expert waits for the CPU, and lending was not measured.
- RAM has no room for copies of the experts that one card alone would lack. It reads those from RAM for a prompt.
- No card has room for all layers, or no other card has room for experts.
- The cards are AMD's.

`--remote-experts on` lends in the second, third and last case too. The fastest card with enough free memory runs the
layers, even when another has more memory. `--gpu-mib` lists the cards by their numbers, as the Memory panel does.

The time to check a window of guesses, by its rows, and the answers' speed for a conversation, a long JSON list and an
essay (the prompts and temperatures of Basalt-Ampere's benchmark). Two starts each, their mean:

| | 1 row, ms | 2 | 4 | 8 | Conversation, tok/s | List | Essay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3080 alone | 10.0 | 12.2 | 15.8 | 23.6 | 136 | 273 | 130 |
| `--layer-split 11` | 10.6 | 12.4 | 16.4 | 26.5 | 138 | 237 | 120 |
| 3060 lends experts | 9.5 | 11.0 | 14.1 | 21.8 | 157 | 287 | 134 |

Reading a prompt is faster too, as the 3080 reads it alone, with the experts it lacks from RAM. `npm run ab`, two
starts each, before the kernels of the same day were merged (newer numbers:
[Reading a prompt with Qwen4-35B-A3B](#reading-a-prompt-with-qwen4-35b-a3b-29-december-2026)):

| Prompt | `--layer-split auto --remote-experts off` | 3060 lends experts |
| --- | ---: | ---: |
| 600 tokens | 614 tok/s | 701 tok/s |
| 4,000 tokens | 1,489 tok/s | 2,542 tok/s |
| 14,336 tokens | 2,062 tok/s | 2,993 tok/s |

**Do the answers change?** Each lent expert gives bitwise the result the 3080 would give (`lent_window_test`). Only
the order in which a token's experts are added up differs. With 16 forced tokens and 40% of the used experts lent, the
next tokens' probabilities moved by a mean KL divergence of 0.002 to 0.003 (two builds) against the 3080 computing all
of them. Computing them on the CPU moved them by 0.01 to 0.04. Greedy answers of two starts differ in any case, with
one card or two, because which experts a GPU holds depends on what it did before.

An expert must be on one card only, or its result would be added twice. The pools leave out what another card holds
(`ExpertPages::Hooks::is_elsewhere`), and the tables that the GPUs read give each expert to one of them
(`share_experts`). `--check-lent-experts 1` counts both while the engine runs. After two prompts of 11,282 and 13,782
tokens and an answer of 3,480, no expert was on both cards and none of 1.6 million uses was added twice.

What else made the steps faster, on one card too:

- **Moving experts** between RAM and the GPU stopped the answer for 1 to 4 ms a step on average. It now happens while
  the drafter guesses and the next step runs (`PagedModelFacts::adapts_beside_guessing`): 0.04 to 0.3 ms.
- **One step of 1.4 s after each prompt** waited for the pages that the prompt had borrowed (`fill_experts`).
- **Reading the CPU's answer** took the 3080 70 us a layer at 8 rows, even when the CPU had nothing to compute
  (`lane_wait_add_kernel` read the same marks over PCIe for every 4 numbers). That was 2.8 ms of a window.

What was tried and dropped:

- **Giving the 3080 back its most used lent experts.** The 3060 computes 10 to 37% of the experts, by text. Taking all
  of them back made a window of 8 rows 2 ms slower, as the 3080 then does all the work. Limits of 15 to 30% for the
  3060 made it at most 0.5 ms faster and the moves 0.4 ms slower.
- **Sending the 3060 less.** Its inputs now go as 8-bit blocks, 2.3 KB a token instead of 8. That did not show in the
  step times.
- **More experts side by side on the 3060** (14 instead of 6): no difference.

**What is left.** The 3080 still waits about 50 us a layer for the 3060, most in the layers whose experts are Q8_0.
The output layer takes 1.5 ms at 8 rows; Basalt-Ampere also splits that between the cards. Qwen3.8 was not measured
with a lender, so it still splits its layers. Nobody has compiled or measured this on AMD cards.

## Reading a prompt with Qwen4-35B-A3B (29 December 2026)

The same PC and model (Q6_K, FP16 K/V, the 3080 on PCIe 4.0 x16). The 3080 reads prompts alone; the 3060 holds experts
for the answers. The aim was Basalt-Ampere's speed (int8 K/V by its memory use). Tokens per second until the first token
of the answer: English text, each prompt a new conversation, two starts (now: three) of three prompts per size. "Before" is the
engine at 3291682f0, "first round" the one at 33f96a259, whose changes this section lists first;
[the second round](#second-round-one-chunk-and-kernels-for-it) follows. Basalt's numbers are one prompt each, from its
server's log, of another text, and count its own time:

| Prompt (tokens) | Before | First round | Now | 3080 alone, now (one start) | Basalt-Ampere |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,670-2,080 | 648-1,107 | 1,508-2,129 | 1,227-2,201 | 1,535-2,143 | 1,254 (1,601 tokens) |
| 6,850-7,110 | 2,075-2,221 | 3,952-4,538 | 4,827-5,769 | 4,700-5,496 | 5,374 (6,375) |
| 12,950-13,500 | 2,395-2,458 | 4,415-4,520 | 4,535-6,516 | 5,574-6,222 | 6,145 (12,661) |

The first prompt of each size after a start is the slowest: its n-gram rows still come from the SSD. The later ones are
read at 5,466-5,769 and 6,298-6,516 tok/s, a little faster than Basalt reads them. Answers are written as fast as before (two
starts of two rounds each: 163-191 tok/s for the conversation, 492-497 for the list, 142-154 for the essay).

**The first round.** An 8,192-token chunk took 2.3 s of the GPU before and took 1.5 after it. What changed:

- **Prompt attention** took 36% of a chunk. Its kernel for FP16 K/V, the default, read the selected cells again for
  every token. But neighbouring tokens select mostly the same cells. So eight of them now read the union of their cells
  once (`qsa_prompt_union.cuh`, from Basalt-Ampere and ninfer; FP16 K/V are new here): 840 -> 90 ms a chunk. In
  `qsa_prompt_attn_parity`, with made-up selections, 2,048 tokens take 12 times less at 2,100 cells of context and 5
  times less at 13,000. The int8 kernel gained 3.4 and 1.3 times. `--prompt-attn-union 0` turns it off. Qwen3.8 has 12
  query heads per K/V head, for which there is no such kernel.
- **The tail's own chunk.** A chat's prompt asks for a restore point about 500 tokens before its end, and the read
  stopped there. Those 500 tokens then copied most of the missing experts again: 0.6 to 0.75 s. Now the chunk goes on,
  and each layer copies its running state as it passes the point (`Prefill::points`), on one CUDA card.
- **Copies of the running state**, 118 MB a point, are made beside the GPU's work (`StateCopier`), as is the copy that a
  cancelled read goes back to. That was 0.2 to 0.3 s a prompt.
- **Making room.** A new conversation first pauses the last one, which can move an older one to the SSD. The read waited
  for that file's checksum and flush, 0.3 to 0.4 s. A thread now does them (`PauseFileWriter`).
- **N-gram rows** are read from the SSD as soon as the prompt is known, and ahead of the next chunk (`RowReadAhead`).
  The second chunk of a new text waited 210 ms for its own.
- **Short chunks copy experts sooner.** From 1,024 tokens on, the experts are copied while the layers run, on a card
  with a fast link and a model with 256 experts a layer (`few_experts_share_limit`). Up to 3,072 tokens, each layer
  waited for its routing, so that the CPU could take a share. 1,670 to 2,080 tokens: 1.02 -> 0.88 s.
  `--prefill-cpu-share-max 3072` brings the share back.
- **The hyper-connection read** does two steps in one kernel (`hc-upmix`, now an sm_86 default): 26 ms a chunk.

**What it does to the answers.** `npm run parity --prompt-file` on the 3080 alone: English text, 128 forced tokens,
scored with every expert of the answer on the CPU, so that only the prompt path differs. Mean KL divergence of the next
token's distribution from the engine before these changes (3c2f41380), top-1 agreement in brackets:

| | About 4,300 tokens | About 7,300 tokens |
| --- | --- | --- |
| The old engine, started again | 0 (the same bits) | 0 (the same bits) |
| The old engine with `--prefill-chunk 3072` | 4.8e-3 (98.4%) | 6.3e-3 (96.9%) |
| The new engine | 3.8e-3 (99.2%) | 6.7e-3 (96.9%) |
| The new engine, `--prompt-attn-union 0` | 1.6e-3 (99.2%) | 7.5e-3 (95.3%) |

**`npm run parity` answers FAIL for the new engine at both sizes.** Its limit is twice the old engine's own difference
between experts on the CPU and on the GPU: 2.8e-3 and 5.9e-3 here. The old engine with another chunk size fails too, and
that only changes how rounding falls: the changes move the answers about as far. At 1,100 tokens the new engine passes
with 3.2e-3 (98.4%), limit 6.8e-3. Two starts of the old engine differ by 2.6e-3 there, as the CPU's share of the
experts depended on timing.

**Are they worse?** No loss is visible. `score-texts.ts` in
[benchmarks/bespoke/2026-12-29-strataq-basalt](../benchmarks/bespoke/2026-12-29-strataq-basalt/) measures how likely the
true words of real texts are to an engine after prompts of 1,100 to 12,600 tokens. Over 38 questions, release 0.3.0-rc1
and the engine after the second round (below) differ by 0.0004 ± 0.0026, with a score of 1.89 for going on with a text.

An answer after a restore point inside a chunk was compared with the one after a whole read: the first tokens'
probabilities agree as well as those of two whole reads.

**What did not help:**

- **Own kernels for the prompt's Q6_K and Q8_0 experts**, in tiles of 128 weight rows by 64 tokens that read the weights
  in place. For 8,192 tokens, MMQ's products take 9.5 ms a layer and copying the weights together 2.3. The tiles took
  10.1 to 12.5 ms on int8 tensor cores and 10.7 in FP16. Basalt-Ampere uses MMQ for these formats too.
- **2 MiB pages** for the copies of the running state (`MADV_HUGEPAGE`) made a copy of 236 MiB take 32 instead of 125 ms
  alone. In the engine, whose RAM pool is page-locked, Linux sometimes took 0.4 to 7 s to free such pages.
- **`STRATA_GDN_CONVL2=2`**: 6 ms a chunk. **`STRATA_MMQ_DIRECT=1`** does nothing in a build without `STRATA_MMQ_TAB`,
  which was not built.
- **Sums in FP16** in the new attention kernel, as Basalt-Ampere has them, were no faster and had 2 to 10 times the
  error.

**Faster, but not the default:**

- `STRATA_GDN_TC=1` and `--prefill-chunk 16384`: the second round has better forms of both.

### Second round: one chunk, and kernels for it

Basalt's log answered the open question first: for its prompts of 6,375 and 12,661 tokens the RTX 3080 read every layer
and computed every expert ("prompt split: off", and its RTX 3060 helps only in chunks of up to 2,559 tokens). It read each
prompt in one chunk. The rest was its kernels. Milliseconds of the 3080 for one chunk of 12,950 tokens
(`STRATA_PREFILL_TIMING=1`):

| | Before | Now | What changed |
| --- | ---: | ---: | --- |
| Recurrence, with its convolution and norm | 308 | 92 | `gdn_prompt.cu`, from Basalt-Ampere |
| Hyper-connections: write | 206 | 94 | `narrow_residual.cu`, from Basalt-Ampere |
| Hyper-connections: read | 266 | 191 | the same |
| Experts, with grouping, copying and adding up | 790 | 560 | `moe_f16_tiles.cu` |
| Everything else (dense products, attention, routing) | 770 | 788 | - |
| The whole chunk | 2,340 | 1,725 | |

- **One chunk for up to 16,384 tokens** (`get_prompt_ceiling`). Each chunk copies the missing experts to the 3080 again.
  The larger buffers borrow more of the experts' memory, so the answer starts slower, but only by 0.07 s: with the
  kernels of that moment, reading 12,630 to 12,950 tokens and writing 300 took 4.40 s in one chunk and 4.67 in two (two
  starts of three prompts). With everything below it takes 4.23 s, and took 5.07 before this round (one start).
- **The recurrence** takes 16 tokens a step on the tensor cores, in one kernel with the convolution. It reads q, k and
  the state in FP16; Basalt has BF16, 8 times as coarse. The largest error against FP64 is 9e-4 of the largest value,
  at 2,000 and at 8,192 tokens (`gdn_harness`, path `fused`); the FP32 kernels have 2e-4. `STRATA_GDN_FUSED=0` turns it off.
- **The residual between the layers is BF16**, the type the model was published in, instead of FP32. Memory bandwidth
  limits its reads and writes, and this halves the bytes. `STRATA_PF_NARROW_RESIDUAL=0` turns it off.
- **The experts** no longer take MMQ from 1,024 tokens on. A block of threads multiplies 256 rows of weights by up to 128
  tokens of an expert, in FP16, reads the expert where it lies, and applies the SwiGLU before it writes anything. A layer
  of 12,950 tokens takes 11.0 ms (Q6_K) and 10.6 (Q8_0); MMQ took 17 with its copying and rounding. Basalt's kernel for
  Q8_0 experts took 11.9 there; its Q6_K experts take MMQ. `STRATA_PF_TILES=0` goes back to MMQ.
- **Smaller buffers**, as those kernels need less than MMQ: 2.8 GiB borrowed for 13,000 tokens instead of 3.4, 1.7 for
  7,000 instead of 2.0.

These are on by default only for Qwen4-35B-A3B on compute capability 8.6, the only case that was measured.

**What it does to the answers.** Eight real texts were cut off after 1,100 to 12,600 tokens, and the engine scored how
each really goes on ("continue", 200 tokens) and a passage it had to repeat ("copy", 150). Lower is better:

| Mean negative log probability | Continue | Copy |
| --- | ---: | ---: |
| The release before all of this, two starts | 1.885, 1.884 | 0.023, 0.023 |
| After the first round, two starts | 1.882, 1.881 | 0.025, 0.024 |
| Now, four starts | 1.881-1.885 | 0.024 |

The differences are as large as those between two starts.

**What did not help or explains little:**

- **`--kv int8`**, which Basalt ran with, makes prompt attention 147 instead of 187 ms a chunk: 0 to 2% of the speed. The
  default stays FP16.
- **Int8 tensor cores for the dense Q8_0 products.** Basalt's kernel took 2.2 ms for 2048 -> 4096 at 12,800 tokens, as
  long as the FP16 product here (2.3).
- **The first form of the expert kernel**, 128 rows of weights a block, took 13 ms a layer. A test for short tiles between
  the products cost a third of the speed of the present one; it is now made once a step.
- **Smaller launches for the experts** (`STRATA_PF_BATCH=64`, 32): no difference.

**What is left.** At 7,000 tokens, copying experts over PCIe keeps the link busy for about 800 of 1,030 ms, so faster
kernels gain little there. Of a 13,000-token chunk, the experts and the dense products take a quarter each. Outside the GPU,
a new conversation first pauses the last one: about 220 ms for 13,000 tokens on the way to the SSD, of which 60 ms copy
the restore points and 155 the pages (one thread, through a pageable buffer). Nobody has compiled the AMD builds.

## Dense products on tensor cores (29 December 2026)

A decode window multiplies about 2 GB of dense Q8_0 weights for Qwen4-35B, and 4.4 GB for Mistral 5 Nano. The plain
kernel reads them at 650-700 GB/s for one token, about what the 3080's memory can do. But it reads each token's
activations again for every weight row, so at 8 tokens it fell to about 330 GB/s. `native_q8_0_mma.cu` computes the
integer dots of 16 rows and 8 tokens at once on tensor cores and adds the terms in the plain kernel's order, so every
output keeps its bits. Milliseconds for the Q8_0 products of a window (`q8_gemv_bench --model qwen4` or `mistral5`,
weights cold; `STRATA_Q8_MMA=0` gives "before"):

| Tokens | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B, RTX 3080, before | 3.45 | 3.67 | 4.00 | 4.12 | 4.69 | 5.32 | 5.90 | 6.49 |
| Qwen4-35B, RTX 3080, now | 3.44 | 3.64 | 3.79 | 3.83 | 4.05 | 4.12 | 4.20 | 4.33 |
| Mistral 5 Nano, RTX 3080, before | 6.92 | 7.07 | 7.35 | 7.62 | 8.68 | 9.95 | 11.12 | 12.45 |
| Mistral 5 Nano, RTX 3080, now | 6.91 | 7.07 | 7.28 | 7.42 | 7.94 | 8.20 | 8.28 | 8.45 |
| Qwen4-35B, RTX 3060, before | 6.63 | 6.98 | 7.81 | 8.15 | 9.46 | 10.80 | 12.10 | 13.62 |
| Qwen4-35B, RTX 3060, now | - | - | 7.33 | 7.47 | 7.79 | 7.91 | - | 8.26 |

16 tokens in one launch took about 5.9 ms for Qwen4-35B, against 13.2 as two launches of the plain kernel (a prototype
of the same kernel). On the same shapes, Basalt-Ampere's `native_mmvq` took 4.9 ms for 8 tokens and 8.2 for 16. Its
`dense_tc`, which by its code it picks for this model's projections, took 4.25 and 8.65, and rounds differently.

Other kernels of the same window, 8 tokens, on the RTX 3080:

| | Before | Now |
| --- | ---: | ---: |
| Hyper-connection read of Qwen4-35B, Q8_0 (`gr_q8_mma_parity --bench`) | 37.7 µs | 24.0 µs |
| The same for 3 tokens (still the plain kernels) | 21.0 µs | 19.9 µs |
| BF16 router, 2048 -> 256 | 12.9-13.6 µs | 8.2 µs |
| BF16 gate of one row | 7.7-8.1 µs | 3.9 µs |
| Shared expert's gate and up products, in one launch instead of two | 11.5 µs | 7.7 µs |
| Draft head, 106,299 rows, one token | 324 µs | 105 µs |

The draft head is the only one that is not bit for bit the same. Its rows are scored from a 2-bit copy (65 MiB), and
those within 5 logits of the best are computed exactly. That changes only what the drafter proposes.

**On the engine.** Qwen4-35B Q6_K on the 3080 alone, `--lookahead=7 --hc-q8=1 --adapt-swaps=46 --adapt-every=1
--vram-reserve-mib=544`, two starts of two rounds each. A window of 8 took 25.6-25.9 ms to check instead of 29.1-29.8,
and a draft 0.41 ms instead of 0.64:

| tok/s | Before (just before 8d7f532f4) | Now |
| --- | ---: | ---: |
| Explanation (`conv`) | 112-122 | 124-133 |
| JSON list (`struct`) | 207-216 | 243-256 |

Windows of 1 to 3 tokens took as long to check as before: there the weights' bytes are the limit. A chat gains from
the cheaper drafts.

Mistral 5 Nano on both cards at its default lookahead: no change (77-80 tok/s for `conv`, 148-150 for `struct`), as its
windows are narrow. With `--lookahead=7`, two starts each, `struct` went from 120 to 126-127 tok/s and `conv` stayed at
62-63.

**The same answers.** With every expert on the GPU, `npm run parity --exact` finds all logits identical to the
old engine's (`gpu`, `noise`, `pair`; 96 tokens). The setups with experts on the CPU differ from start to start, with the
old engine too, so they show nothing either way; one start of the new engine matched the old one's `cpu` bit for bit.

**What did not help.** Copying more weight blocks ahead (4, 6 or 8 steps instead of 2) was slower for whole windows.
The tensor cores are not faster than the plain kernel for 2 tokens, nor for 512 output rows. The hyper-connection read
on tensor cores loses below 4 tokens on the 3080 and below 6 on the 3060, because it takes a third launch.
