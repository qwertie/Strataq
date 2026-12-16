# Engine requests and command replies

An engine advertises `requests` on its `READY` line. The app then uses this
protocol for every generation, including when only one request is running.
There is no solo request, client-selected execution slot, admission handoff,
or promotion between generation modes.

Engine failure diagnostics printed to standard error contain `error:`. Progress and help text do not.
Recoverable fallbacks use `warning:`. Request and command refusals keep their `ERR` or `SERR` protocol replies
and also print an `error:` line to standard error. The app recognizes `error:` and the word `fatal`, ignoring case.
It retains startup errors and fatal diagnostics when later output would hide them. It also shows marked errors on
the Models tab while the engine keeps running. For older engines without markers, it can still use the last log
line after exit code 1 or 2.

```text
RUN <request-id> <max-new> [key=value ...] <token,token,...>
RUNI <request-id> <max-new> [key=value ...] <picture-file> <token,token,...>
CANCEL <request-id>
ASK <command-id> <command>
```

IDs contain letters, digits, underscores and hyphens. The app assigns IDs per
engine process. A generation keeps its identity if it resumes after preemption.
Sampling options and picture files have the same meanings as before.

Generation events are complete lines prefixed with `R <request-id>`:

```text
R r1 STARTED
R r1 PP <read> <total> <milliseconds> <tokens-per-second>
R r1 T <token-id>
R r1 LP <logprob> [<token-id>:<logprob> ...]
R r1 DONE <produced> <prompt-tokens> <prompt-ms> <decode-ms> <finish> [statistics ...]
R r1 ERR <reason>
```

A request with `logprobs=K` (and optionally `allowed=<id,id,...>`) gets an `LP` line right after each `T` line:
the token's log probability, then the K most likely tokens' (or the allowed ids'), from the logits before
penalties and temperature.

A request may ask the paged engines to keep restore points: the engine's state at prompt positions where a later
prompt is likely to leave this one, so that it goes back there instead of reading from further back.
`marks=<pos>,...` (the start of the last user turn), `tail=<pos>` (a point near the prompt's end) and `shared=<pos>`
(the end of a prefix that other conversations share, such as the system prompt and its tools, retained longer
than ordinary points). The server places them for every chat request (`app/src/chat/restore-points.ts`). The engine
keeps a few points per conversation. By default, it evicts the least recently used ordinary point first
(`engine/include/strata/common/state/restore_points.hpp`).
Other engines ignore these keys, as every engine ignores keys it does not know.

For checks that compare a model's answers between builds or settings (`app/scripts/model-parity.ts`), the paged engine
also takes `force=<id,id,...>`: the answer is made of those tokens whatever the model picks (teacher forcing). Each
`LP` line then gives the forced token's log probability and ends with ` h=` and a hash of the row's logits, which
checks bitwise equality (subject to hash collisions). The request reads its whole prompt (it does not continue a cached
conversation) and the drafter guesses nothing; `force_rows=N` feeds the forced tokens N at a time. Two commands
place the experts between requests:

```text
ASK c1 EXPERT_RECORD start                -> C c1 RECORDING
ASK c2 EXPERT_RECORD stop                 -> C c2 RECORDED gpu=<l:e,...> cpu=<l:e,...> cpu_computed=<n>
ASK c3 EXPERT_PLACE gpu=0:5,0:17,3:2      -> C c3 PLACED <listed on the GPUs> <listed for them> 0 0
ASK c4 EXPERT_PLACE ram=0:5,4:1           -> C c4 PLACED 0 0 <listed in the RAM's pool> <listed for it>
ASK c5 EXPERT_PLACE default               -> C c5 PLACED 0 0 0 0
```

`RECORDED` lists the experts routed since the record started (by the decode steps, and by prompt reads that route
the same way), split by whether a GPU holds them now, and `cpu_computed` says how many experts the CPU computed
meanwhile (each once a step). `EXPERT_PLACE gpu=` puts the listed experts (`layer:*`: all of the layer's) on the GPUs
(as many as fit) and no others (none for an empty list), and keeps them there: the adaptive tier moves none until a
placement without `gpu=` puts back the usual experts. `ram=` does the same for the RAM's pool, and the experts the GPUs
evict are then not copied to it; a placement without `ram=` puts back its usual experts. Both lists may be given, with
a space between. The reply comes once the pools hold them.

With the setting `gpu-experts-only`, the GPUs compute every routed expert their pools lack from its copy in the RAM's
pool, which is page-locked, with the kernels of their own experts; only an expert in neither pool is computed by the
CPU (`cpu_computed`).

`STARTED` means the engine has admitted the request. Queue deadlines remain
active until then. `DONE` supplies the engine's existing statistics, including
its optional model-specific tail. A `preempted` completion preserves output:
The app resubmits the same identity with the accepted output appended to its
prompt and the remaining output allowance. It combines the segment statistics.
Cancellation targets that identity, including while it waits for admission.
An unknown or already-completed cancellation has no effect.

Every line of an ASK reply is prefixed with `C <command-id>`. The command's
existing end marker still ends the reply:

```text
ASK c1 CHANGE_SETTINGS rows=4
C c1 MEMORY ...
C c1 SETTINGS rows=4 ...
C c1 END_MEMORY
```

The app routes each identity to its own queue. A generation does not hold a
command lock. A timed-out command's late reply is discarded, so it cannot be
mistaken for a later command's answer. Process exit wakes all queues; requests
from a previous process cannot write into its successor.

The paged engine chooses execution placement and admission priority. Its
`request_capacity` is a scheduling capacity, not a set of empty conversations.
`request_queue=1` tells the app to let the engine queue and preempt requests.
Conversation state and working buffers are created on demand. No extra state
is reserved for a distinguished request. Cached contexts have independent
`conversation<N>` addresses for inspection.

The paged command loop runs between decode steps, so settings can change while
one or several requests are generating. Commands still wait for a model
operation that is in progress. During prefill, the paged engine services
`LIST_CONVERSATIONS`, `GET_CONTEXT_WINDOWS` and `GET_MEMORY_USE` between prompt
chunks, without admitting queued generation or settings changes. Single-GPU
Qwen4 and Qwen3.8 also check for these queries between layers when at least
500 ms have passed since the last report. During a chunk, their `PP` and
`STATS` token counts estimate progress from the fraction of layers processed.
Context queries show only completed chunks. Context reads allow
up to five minutes for a reply, since an individual GPU chunk can exceed the
ordinary query deadline. Command identities keep late replies isolated if an
operation still outlasts its caller's timeout.

Queued settings make prefill yield at its next completed chunk. The engine
returns `DONE ... preempted`, retaining the processed prefix, and handles the
settings through its ordinary command loop. The app resubmits the same request
identity and combines its statistics, as with other scheduler preemptions.

The older Qwen3.8, Qwen3.6, DeepSeek and SYCL handlers use the shared transport
adapter. It chooses their internal placement, frames their events, and combines
their admission and completion statistics into one DONE. Their `GEN`, `BGEN`,
`BADM`, `BT` and `BDONE` details stay inside the adapter. Sequential engines can
still finish an operation before servicing another command; this protocol does
not make an old model implementation concurrent or add live settings support.

## Live statistics

The paged engine writes one untagged `STATS` line a second, unasked, from its
own thread, so the lines keep coming during a long prompt chunk. The rest of
the line is one JSON object:

```text
STATS {"seconds":12.004,"gpus":[{"id":"gpu0","to_gpu":81920,"from_gpu":4096,"experts":12}],"decode":{"steps":310,"rows":806,"conversations":620,"routed_rows":806,"routings":425568,"experts":382900,"cpu_experts":0,"guesses":496,"kept":278,"guess_room":1240},"prefill":{"tokens":40960,"ms":38211.500}}
```

`seconds` is the time since the engine became ready. Each of `gpus` is one card
(`id` as in `GET_MEMORY_USE`). `to_gpu` and `from_gpu` are the bytes that moved
from host memory to the card and back since the engine started: copies, and the card's reads
and writes of host memory in place. `experts` is how many experts were among the
bytes sent to the card; an expert sent again counts again, and one split over
several cards counts once, on the card that gets its first part. Older engines
leave it out. They are totals, so the difference between
two lines over the difference of their `seconds` is the rate, even when a line
is late.

`decode` and `prefill` are totals too. `decode.steps` counts the decode steps
(one pass through the model each) and `rows` the rows they ran: a row is one
token of a conversation, or one guessed token checked. `conversations` counts the
conversations each completed step ran rows for, counting each conversation once
per step. `conversations / steps` is the average number writing together.
Paused or cancelled conversations and those with no room for a token do not count.
Steps that fail before finishing are excluded from these totals, except that
`routings` and `experts` may hold part of one. The GPU counts those two: `routings`
counts each row's trip to each expert, including each layer's shared expert (stored
with the dense weights), and `experts` the experts those trips reached, each once
per layer and pass of a pipeline group, so rows of a group that share an expert
count it once. Prompt reads and drafter layers are not counted. `routed_rows`
equals `rows`; older engines counted routing only while some experts were outside
VRAM, and only those steps' rows. `cpu_experts` is the experts the CPU
computed in the steps, counted the same way. `guesses` is the guessed tokens
checked (from the drafter and suffix lookup) and `kept` those the model kept.
`guess_room` sums the guess row allowance for the conversation-steps counted in
`conversations`: each one's share of spare rows, capped by the lookahead and its
remaining output tokens after its own next token, or zero when drafting is off. This is an upper bound
before draft source limits, confidence cuts, cooling and memory constraints.
Dividing by `conversations` gives the average allowance per conversation per step,
not a maximum for every conversation or the current settings.
`prefill.tokens` is the prompt
tokens read and `prefill.ms` the time spent reading them, without the turns the
prompt gives to conversations that decode meanwhile. Readers ignore keys they do not know, so that more statistics can be
added.

While conversations decode, the paged engine also writes untagged `BSTAT` and `PSTAT` lines, about once a second and
once more when the last conversation stops decoding. Each covers the time since the one before:

```text
BSTAT <windows> <rows> <conversations> <ms>
PSTAT <stages> <us> <us of stage 0> ... <us of the last stage>
```

A window is one pass of rows through the model: a decode step, or one pipeline group of a step on a layer split.
`BSTAT` gives the windows, the rows they ran (guesses included), their conversations (each window's, summed), and the
ms from the first window's start to the last one's end. `PSTAT` comes only from a layer split whose steps run pipeline
groups (two or more conversations at once): for each card, in layer order, the µs between a group's launch on it and
the poll that found it done, out of the sample's `us`. Both are counted on the host: `PSTAT`'s times include the poll's
delay and are not GPU use.

On a layer split, the engine's stderr says before `READY` where the layers are, in the older engines' words, which the
server reads from its log (`CUDA<n>`: the engine's device number, also on HIP):

```text
strata serve: layer split: layers 0-19 (CUDA0), 20-39 (CUDA1), one hand-off per window
```

## Status

The paged engines say what they are loading on untagged `STATUS` lines, for the page to show in place of a fixed
sentence. The text is in plain words; a line with no text says the engine has finished.

```text
STATUS Reading the model's weights
STATUS Setting up the memory pools
READY 262144 stop conversations memory preempt settings requests
STATUS Loading the experts in the background: 42%
STATUS
```

Lines come before `READY` (the start) and after it (the experts, which fill the pools while the engine already
serves). `READY` ends a status sent before it. Progress lines come at most four times a second. `strata-q36` sends
none. An app that does not know `STATUS` lines writes them to the engine's log before `READY` and skips them after it,
like any untagged line it does not know.

The percentage estimates progress against the experts that fit when `READY` is sent; requests can change what
fits while loading continues. It stays below 100 until the status clears. If loading fails or the engine stops,
it may exit without a final `STATUS`; the app clears the status when the engine exits.

The app refuses an engine that does not advertise `requests`.

Build `request_protocol_driver` and `request_test` to exercise the shared C++
transport without loading a model.
Run `npm test` in `app/` (`tests/engine.test.ts`). Set `STRATAQ_PROTOCOL_DRIVER` to
the executable's full path when the build is outside `build` or `build-hip-win`.
These checks cover concurrent generations, preemption continuation, cancellation,
live settings and refusals.
They do not establish model-backed GPU correctness.
