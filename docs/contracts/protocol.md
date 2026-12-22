# The engine protocol

The server starts an engine program and talks to it over its standard input and output, one message a line:

- **Commands** are words: `<command> <id> [name=value ...]`. No value holds a space.
- **Replies** are JSON objects. Their field names are those of `app/src/base/engine-types.ts`, so the app parses them
  with `JSON.parse` and nothing else.

```text
generate r1 max_new=200 temperature=0.7 tokens=9707,11,1879
{"id":"r1","tokens":[15,16]}
{"id":"r1","done":{"produced":2,"promptTokens":3,"promptMs":41.2,"decodeMs":60.1,"finish":"stop","reused":0}}
memory c2
{"id":"c2","ageMs":0,"done":{"memories":[...],"settings":{...}}}
set c3 rows=4
{"id":"c3","error":"--rows must be 1 to 16"}
```

The app chooses the ids (letters, digits, `_` and `-`). **Every command gets exactly one line with `done` or `error`**,
which ends it. Only `generate` gets lines before that one. `cancel` and `quit` get none of their own.

## Who answers, and how fast

An engine program has three threads that matter here:

1. The **model thread** runs the model. It takes commands between two steps, so it can be busy for many seconds: a
   prompt chunk of 8192 tokens is one step.
2. The **input thread** reads commands. It notes a `generate` or `cancel` at once.
3. The **status thread** writes the `status` line. It never waits for the model thread.

What this guarantees, whatever the model thread does:

- A `status` line comes every 500 ms, from the start of the program to its end, also while the model loads.
- A command shows up in a `status` line at once (at most 50 ms after the line before): a `generate` in `requests`, any
  other in `waiting`.
- `memory` and `context` are answered within about 100 ms. The model thread answers them if it can in that time.
  If not, the status thread answers from the report the model thread published last (before each prompt chunk, say),
  and `ageMs` says how old it is.
- `cancel` ends a request that generates after the current step. One that reads its prompt ends within a few layers
  of the model, and keeps the prompt chunks read before.
- `set` waits for the current step. While a prompt is read, that is the prompt chunk. Qwen models on one card give up a
  chunk less than half read and read it again after the change; other models finish theirs, which can take a minute
  where the experts come from the SSD.

## Start

```text
{"status":{"seconds":0.5,"doing":"Reading the model's weights"}}
{"ready":{"maxContext":262144,"info":{"engine":"0.2.60","kv":"fp8","slots":4}}}
```

`doing` is what the engine is doing besides its requests, in plain words. It is left out when there is nothing to say.
After `ready` it says that the experts still load, which the paged engines do while they already serve.
`info` holds facts for people and for `/health`-like checks; the app relies only on `save_on_shutdown` and `slots`.
The app refuses an engine that prints `READY`, as those older than this protocol did.

## Status

```text
{"status":{"seconds":12.004,"stepMs":430,"waiting":1,
  "requests":[{"id":"r1","state":"reading","read":40960,"total":100000,"reused":8192},{"id":"r2","state":"waiting"}],
  "gpus":[{"id":"gpu0","to_gpu":81920,"from_gpu":4096,"experts":12}],
  "decode":{"steps":310,"rows":806,"conversations":620,"routings":425568,"experts":382900,"cpu_experts":0,
            "guesses":496,"kept":278,"guess_room":1240},
  "prefill":{"tokens":40960,"ms":38211.5}}}
```

(It is one line; it is broken here to fit.) `seconds` is the time since the program started. `stepMs` is how
long ago the model thread last got further (began a step, or finished a layer of a prompt chunk); it is left out while
that thread has nothing to do, and a number that keeps growing for minutes means that it is stuck. `waiting` counts the
commands that wait for the model thread. `requests` lists the unfinished ones: `waiting`, `reading` (with the prompt
tokens in the model, those of them that a kept conversation spared (`reused`), and the prompt's length) or `generating`.
Within a chunk, `read` is estimated from the layers that the GPU has finished.

`gpus`, `decode` and `prefill` are totals since the start, so the difference between two lines over the difference of
their `seconds` is a rate, even when a line is late.

- `to_gpu` and `from_gpu` are the bytes that moved from host memory to the card and back: copies, and the card's
  reads and writes of host memory in place. `experts` is how many experts were among the bytes sent. An expert sent
  again counts again, and one split over several cards counts once, on the card that gets its first part.
- `decode.steps` counts the decode steps (one pass through the model each) and `rows` the rows they ran: a row is one
  token of a conversation, or one guessed token checked. `conversations` counts the conversations that each completed
  step ran rows for, so `conversations / steps` is the average number writing together. Steps that fail are left out.
- `routings` counts each row's trip to each expert, including each layer's shared expert, and `experts` the experts
  those trips reached, each once per layer and pass of a pipeline group. The GPU counts both. Prompt reads and drafter
  layers are not counted. `cpu_experts` is the experts the CPU computed in the steps.
- `guesses` is the guessed tokens checked (from the drafter and suffix lookup) and `kept` those the model kept.
  `guess_room` sums the guess rows that each conversation could have used in each step: its share of the spare rows,
  capped by the lookahead and the tokens it may still write.
- `prefill.tokens` is the prompt tokens read and `prefill.ms` the time spent reading them, without the turns that the
  prompt gives to conversations that decode meanwhile.

## Commands

### `generate <id> max_new=<n> [option=value ...] [pictures=<file>] tokens=<id,id,...>`

Continues the prompt `tokens`. The engine queues requests, places them and pauses conversations itself; the app sends
them without a limit of its own. Events, in order:

- `{"id":"r1","tokens":[15,16]}` after each step that wrote something. With `logprobs=K`, the line also has
  `logprobs`: per token, `[<log probability>, [<token>, <log probability>], ...]` for the token written and then the K
  most likely ones (or the ids of `allowed=<id,id,...>`), from the logits before penalties and temperature. A log
  probability is `null` when the logits were lost.
- `done`, with the statistics. `finish` is `stop`, `length`, `cancel`, `nonfinite` or `preempted`.

A `preempted` generation gave way to one of higher `priority` or to a settings change. The app sends it again under the
same id, with the tokens written so far appended to the prompt, and adds up the statistics.

The options are the sampling ones (`temperature`, `top_p`, `top_k`, `min_p`, `seed`, `penalty_*`), `priority`, `spec`
and the drafter's cuts, and restore points: `marks=<pos>,...` (the start of the last user turn), `tail=<pos>` (a point
near the prompt's end) and `shared=<pos>` (the end of a start that other conversations share, such as the system
prompt and its tools). At a restore point the engine keeps its state, so that a later prompt that leaves this one there
is not read again from further back. The server places them for every chat request (`app/src/chat/restore-points.ts`);
the engine keeps a few per conversation and gives up the least recently used one first
(`engine/include/strata/common/state/restore_points.hpp`). An engine ignores options it does not know.

For checks that compare a model's answers between builds or settings (`app/scripts/model-parity.ts`),
`force=<id,id,...>` makes the answer those tokens, whatever the model picks. Each entry of `logprobs` then belongs to
the forced token, and `hashes` has a hash of each row's logits, to check bitwise equality. The request reads its whole
prompt and the drafter guesses nothing; `force_rows=N` feeds the forced tokens N at a time.

### `cancel <id>`

Cancels a generation, also one that still waits. Its `done` then says `cancel`. Unknown ids are ignored.

### `memory <id>` and `set <id> <setting>=<value> ...`

Both are answered with the memory report ([memory.md](memory.md)); `set` first changes live settings, all or (with an
`error`) none.

### `context <id> conversations=<id,id,...>`

Answered with `{"conversation3":[9707,11],"parked7":null}`: the tokens each one holds, `null` for one that is gone. The
memory report lists the conversations.

### `record_experts <id> on|off` and `place_experts <id> [gpu=<list>] [ram=<list>]`

For checks that place the experts between requests. A list is `layer:expert,...`, where `layer:*` is all of a layer.

`record_experts off` is answered with `{"gpu":["0:5"],"cpu":[],"cpuComputed":0}`: the experts routed since the record
started, split by whether a GPU holds them now, and how many experts the CPU computed meanwhile (each once a step).
`place_experts gpu=` puts the listed experts on the GPUs (as many as fit) and no others, and keeps them there: the
adaptive tier moves none until a placement without `gpu=` puts back the usual experts. `ram=` does the same for the
RAM's pool, and the experts that the GPUs evict are then not copied to it. It is answered, once the pools hold them,
with `{"gpu":2,"gpuListed":2,"ram":0,"ramListed":0}`.

### `quit`

Ends every request, saves the conversations if `save-on-shutdown` is on, and ends the program. The end of standard
input does the same.

## Errors

A line on standard error that says why something failed contains `error:`; recoverable fallbacks say `warning:`. The
app shows marked errors on the Models page while the engine keeps running, and keeps those of a failed start. A refused
command is only a warning there, as whoever sent it gets the `error` line. After a
fatal GPU error the engine ends at once with exit code 3 (`engine/include/strata/common/serve/gpu_fatal.hpp`).

Requests of a program that has ended cannot write into its successor, as every program gets its ids anew.

## Tests

`protocol_test` (ctest) and `app/tests/engine.test.ts` run the protocol without a model: the second one starts
`protocol_driver`, which `STRATAQ_PROTOCOL_DRIVER` names when it is not in one of the usual build folders.
