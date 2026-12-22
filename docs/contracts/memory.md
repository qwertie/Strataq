# The memory report

`memory` and `set` ([protocol.md](protocol.md)) are both answered with it. The engine makes it in
`engine/src/common/serve/memory_report.cpp`; its type in the app is `MemoryReport` in `app/src/base/engine-types.ts`,
which describes every field.

`memories` has an entry for each GPU, the RAM and the SSD, with its sizes and what may be set there.
`settings` names each setting that can change while the engine runs as the settings list does
([settings.md](settings.md)): its flag without `--`, such as `rows`, `max-context-live` or `draft-rule`. Its value is
the one that `set` and the flag take: words such as `on`, `off` and `auto` for the settings that take words, and
`"gpu-mib":"18000,10000"` with one size in MiB per card, in the order of the cards' entries. `set` takes the same
names, or an alias the list registers for one (such as `prefill` for `prefill-chunk`). Figures that are not settings
have `_` in their names (`context_capacity`, `weights_mib`, `rows_capacity`: the most `rows` the engine's steps can
take) or are one word (`slots`).
For an adjustable pool, `poolOffset` gives the bytes before it on the bar, so category names do not determine the
divider's position.

A memory's `uses` are its totals by category, and its `blocks` say what they are made of:

```json
{"category":"drafter","pool":"Device allocations","label":"Drafter","bytes":1048576}
```

Blocks are disjoint totals, grouped by matching labels. Backing allocations for a
page pool are excluded when its blocks are reported. Page padding belongs to the
block, and unused pool space is reported separately. Experts retain their layer
and size class; conversation blocks retain their conversation and state labels.
When a pool starts inside its backing allocation for alignment, prefix and suffix
bytes are reported separately as `Alignment padding`.

The GPU and pinned-host allocators retain allocation lifetimes through
`base/gpu/managed_memory.hpp` and the shared `MemoryManager`. Page pools use the
same label type. Engines name significant allocations at their allocation sites.
The shared paged engine combines these records with each page pool's block report.
Adding a category or sublabel requires no app changes.

The web panel and desktop app share the same renderer. Bars show category totals;
the app retains block labels in the API but does not show them in the bars yet.
`other` is Strata's own miscellaneous allocations. `other_apps` is memory outside
the engine's accounted use. The app estimates other programs' use from total,
free and accounted bytes. Where Windows provides the engine's dedicated usage,
unclassified runtime bytes remain under Strata's Other.

A GPU that uses the system RAM (an APU such as Strix Halo) has two parts. Its
dedicated memory is the share of the RAM the BIOS gives it; Windows does not count
that share as RAM. Beyond it, the GPU may borrow RAM that Windows also counts as
its own, and the GPU's driver counts both parts as GPU memory. On Windows, the
engine reads the share the display driver states, so the GPU's `total`
is the dedicated memory alone and `shared` is the rest of the driver's size:
the RAM the GPU may borrow. `free` stays what the driver has free across both
parts. Where Windows' D3DKMT statistics answer, `extra` also has `in_share`
(what the engine holds in the dedicated memory), `share_free` (what is free
there after all programs' use) and `borrowed` (what the engine holds in RAM
the GPU maps, including the RAM's page-locked `mapped`). The panel's bar spans the
dedicated memory only, with the engine's uses scaled to `in_share`; what the GPU
borrows beyond `mapped` is drawn on the RAM's bar. Its heading names both parts,
such as "64.0 GiB + 43.6 GiB shared". On the test PC (Radeon 8060S, 128 GB
installed), the driver states 64.0 GiB, HIP counts 107.6 GiB and Windows sees
63.6 GiB of RAM. Where the share is not known (on Linux, which has no such
reading yet, and on a discrete GPU), `total` is the driver's size and no `shared`
is sent.

On a GPU of the paged engines, the card's entry of `gpu-mib` (live, and as the flag `--gpu-mib`)
is the card's pool together with the dense weights of its layers and, while the drafter
is on, the drafter's dense weights (`settingWeights` in the report). The pool uses the
setting minus those weights. The model-wide tensors, such as the embedding, are
outside the setting, like the reserve. With `--layer-split auto`, a change of a card's size runs the layer split's
planner again. A split given as numbers stays at its current cut. When a change moves the layer cut, the moved
layers' weights take their bytes from the pool of the card that gains them (whole
chunks, at least as many) and give them back to the pool of the card that loses them
(at most as many), and turning the drafter on or off trades its weights against the
pool in the same way. So a card's setting stays within one chunk (256 MiB) of where it
was set. The panel's divider still marks the end of the pool. A change that lists a card's
size as the report gives it leaves that card's pool as it is, so dragging one card's divider sends every card's
size.

A pool's size is a setting, not a measurement: `gpu-mib` and `ram-mib` give the sizes asked for, at the start or by
the latest change, and the sizes the pools got where none was asked for. `gpu_mib_actual` and `ram_mib_actual` give
what the pools hold now. A size larger than the memory has room for gets that room, with a shortfall that says so,
and stays the setting. A size too small for what the pool must hold is refused.

Pool growth is limited by actual allocation capacity and configured pool limits.
There is no automatic Windows commit reserve. The operating system and allocator
can still refuse an allocation, which is reported through the existing refusal
or shortfall response.

Manual RAM resizing uses available physical RAM and remaining commit capacity.
The headroom used to choose an automatic startup size does not limit manual changes.
A settings change may preempt a request; the app then sends the rest of it again under the same id.

Blocks may have an identity `group` and the `ids` of their members. Members within one block have
identical allocated sizes (`bytes / member count`). A group and member ID
identify the same logical content across memories, independently of display
labels. Page pools use expert category and layer as the group, and the expert
index as the member ID. Readers that do not need residency can ignore these
optional fields.

The app's Memory panel uses them to show the RAM's experts that a GPU also holds
as "Experts also in VRAM". Those copies still count as allocated RAM. SSD experts
mean experts held in neither VRAM nor RAM, rather than the size of the complete
model files on disk.

`conversations` lists the conversations the engine holds. `lastTokensAt` (Unix seconds) is the last time prompt or
generated tokens reached that logical conversation. Pausing, copying and restoring preserve
it. Missing times are unknown, including files written before this field
was recorded. `pauseDirectory` is the engine's folder for its automatic SSD pause
files.

Paged engines report three distinct token settings. `tokens-max` is the combined
logical token allowance for conversations resident on the GPUs; a conversation
split across GPUs counts once. GPU state that moves to RAM or SSD returns its
allowance. Physical KV padding and speculative claims do not increase the
displayed conversation counts. Admission and decode growth both enforce the
allowance, pausing idle caches first and then the lowest-priority running request
when needed. Equal priorities keep older requests running first.

`max-context-live` is the per-conversation token limit, and `context_capacity` is the
capacity loaded into the model. The latter also advertises that `max-context-live` may
change live. Both `max-context-live` and `tokens-max` may change with `set`,
but a proposed `max-context-live` above either `tokens-max` or `context_capacity` is
rejected before settings change. At start, a larger `--max-context-live` acts as the smaller of the two, and the
engine says so. `--max-context` still sets loaded capacity.
The memory table shows each conversation's limit beside its token count and
the shared GPU budget beside the combined count in its footer.

`vram-conversations` limits the number of GPU-resident conversations, including
idle caches and their fixed regions. Its default leaves one cached place beyond decode concurrency. Qwen gets
one further place when every participating card has at least 10 GiB VRAM.
With decode concurrency one, these defaults are two and three; with the default concurrency, three, it is four.
DeepSeek keeps the smaller default to leave more space for experts. Explicit settings are preserved. The residency
limit must be at least
`concurrent` and at most the engine's `slots`; conflicting edits are rejected.
`--vram-conversations` saves its default. The engine
enforces the limit before allocating or restoring fixed state, reclaiming idle
caches first. Lowering the limit can pause the lowest-priority running requests.
Layer-split state counts as one conversation across all cards. Empty fixed
regions count too, and are released when their place is needed.

The existing `conversation_bytes` reports fixed pool state per conversation,
before the growing KV cache. The UI displays this beside the residency control.
For Qwen this includes only live recurrent state. Rewind checkpoints are
allocated individually in RAM as they are captured; evicting a checkpoint frees
its payload. DeepSeek already keeps its ring and compressor checkpoints in RAM.
Both families report host checkpoint storage under the RAM category `Checkpoints`,
labelled by conversation. Active checkpoint heap storage is outside the adjustable
RAM page pool. Paused host payloads count against the RAM pause allowance.

`conversation-idle-seconds` defaults to 66.
Every completed prompt-processing chunk and decode step updates `last_tokens_at`.
When an allocation needs pages, idle conversations at least this old may move to
RAM or SSD before experts are displaced. Blocked expert refill can reclaim those
same idle conversations. Age alone does not evict anything. The prompt reader
and decoding requests are excluded, and queued GPU state writes drain before
copying or releasing pages. A zero age makes all idle caches eligible immediately.
The hard count limit may reclaim newer conversations when necessary.

`decode-share-percent` (default 50) and `prompt-turn-ms` (default 0) decide how a prompt read shares the GPU
with conversations that decode. The read goes in turns of whole chunks, each at least `prompt-turn-ms` long (0: one
chunk); after each turn but the last, the decoding conversations take steps for `decode-share-percent` of the turn's
time. 0 percent makes them wait for the whole prompt. It is the old
engine's `STRATA_BATCH_DECODE_SHARE` in percent. Commands are handled
between chunks, and [protocol.md](protocol.md#who-answers-and-how-fast) says which ones sooner.

A paged engine whose prompt path borrows its buffers from the pools reports the largest prompt chunk as
`prefill-chunk` (which every engine also takes as `prefill`), and the largest chunk the prompt
path's own buffers hold now as `prefill_chunk_capacity`. Each prompt is read in the largest chunk up to the setting
whose buffers the pools can lend then. `set` takes 256 or more (or the capacity when it is smaller) and
applies from the next prompt. A value above the capacity grows those buffers (page-locked RAM and GPU memory outside
the pools; DeepSeek takes at most 32,768 tokens); when they cannot grow, the setting becomes the capacity and the
answer says why as a shortfall. A lower value frees nothing. A saved default writes `--prefill-chunk` over a
`--prefill` the model configuration has.

`save-on-shutdown` (`on` or `off`, default off; `save_on_shutdown` in the `ready` line's `info`) makes the
engine, when its command loop ends (`quit` or the end of standard input), pause its conversations in VRAM and move those
paused in RAM to the SSD, highest ranked first, within `ssd-pause-mib`. It keeps the files instead of deleting
them, for the next start's adoption.

A paged engine on more than one GPU reports `batch-groups` (default 1; 0 is `auto`),
`batch_groups_now` (the groups its steps run now) and `pipeline_stages` (0 when DeepSeek has a drafter loaded, even
if switched off; it runs one group). `set` takes a whole number from 0 to 2147483647 for `batch-groups`,
applied from the next step, as a change to `concurrent` is; an engine on one GPU refuses it. Qwen sizes a layer
split's hand-offs for groups at every start, so that they can be turned on later.

RAM checkpoints are serialized inside the shared pause-file host header, so SSD pauses retain them. Disk-paused payloads
are released from RAM after writing and read back on resume. Qwen uses layout identity 4; files
from its former GPU-checkpoint layout are rejected without changing them. DeepSeek's
existing host-state file layout is unchanged.

The report may include `MEMORY_DETAIL <key> <percent-encoded-value>` lines.
The app exposes these as the `details` dictionary. The paged engines supply
`drafter_label`, `drafter_details`, `suffix_label` and `kv_quantization` for
settings help. While enabled, drafter cost includes allocations in the GPUs'
`drafter` category (weights, working buffers and snapshots) and any separately
managed prediction experts. It excludes host copies and conversation pages in
the shared pool. While off, it reports known reloadable weights and prediction
experts; if these sizes are unknown (Qwen's MTP), the label says the size is
known once it is on. Retained snapshots alone do not establish that size.
Without a drafter, `drafter_label` says none is loaded and
the panel shows it as an option that cannot be chosen. Older engines omit
these fields, so readers must allow missing discovery and cost information.

Paged engines report the draft acceptance rule as `draft-rule`: `exact`, `speculative`, `typical`,
`lower-temperature` or `top-<N>` (N from 1 to 99). `set draft-rule=<rule>` takes the same text and
applies from the next step. It decides which drafted tokens a sampled request keeps. `strata-qwen4` starts
with `exact`, `strata-ds41` with `speculative`.

Paged engines report `has_drafter`, `suffix-draft` and `lookup-chain` alongside
`drafter` (`off`, `on` or `auto`, as `copy-back`) and `drafter_loaded` (whether
the drafter is loaded now, which `auto` changes). They also report the model's
weights in its layers, without the drafter's and those kept outside the layers
(the embedding, DeepSeek's engram rows): `weights_mib`, its routed experts'
part `expert_weights_mib`, `experts_per_token` and `experts_per_layer`.
`EXPERT_FILL loaded=<0|1> pending=<n>` says whether the start-up fill of the
expert pools has ended. The latter two settings accept the corresponding numeric startup
values in `set`. The UI selects suffix drafting with a minimum
three-token match and no lookup chain. It requires greedy sampling. Planner
changes apply to the next request; an existing request retains its planner.
The paged engine creates conversation state on admission and reports occupied
`conversation<N>` addresses. Execution placement and request identity are separate;
there is no reserved `main` conversation.

The Tuning page's live settings stage edits until they are applied.
Memory dividers still apply when released. Context fill counts GPU-resident tokens
across conversations against `tokens-max`, including idle contexts still held.
The Activity page's table of the conversations in memory selects the one to inspect.
