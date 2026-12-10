# Engine notes: settings, request monitor and memory panel

Part of [ENGINE_NOTES.md](ENGINE_NOTES.md), which lists all the parts.

## Engine options with an older name

Engines built from `engine/src/` accept both names below wherever they support the setting. Use the first name;
the older name is deprecated. Aliases do not add settings to engines that lack them. Installed older engines
may accept only their original names. Launchers keep those spellings for compatibility.

| Option | Older name, still taken |
| --- | --- |
| `--model GGUF` (the model's file, shard 1) | `--native` (the Qwen engines) |
| `--vram-reserve-mib N` | `--reserve-mib` (the DeepSeek engines) |
| `--eos-ids LIST` | `--eos` (the DeepSeek engines) |
| `--batch N` | `--slots` |
| `--max-new N` | `--n` (strata-q36) |
| `--max-context N` | `--ctx` (strata-q36) |
| `--prefill N` | `--chunk` (strata-q36) |

Some options look alike but are different settings. Qwen's `--gpu` hides the other cards from the engine; DeepSeek's
`--gpus` picks cards among all of them. Qwen's `--pool-workers` counts the threads beside the engine's own; DeepSeek's
`--cpu-threads` counts that one too. Qwen3.8's `--prefill` takes `auto` and `auto:N`; Qwen3.6 takes `auto` or a number.
EOS lists use comma-separated token IDs. DeepSeek's `--prefill-chunk 0` means
windows of 16 tokens.

## API request monitor

Off by default, because it keeps prompts and answers in memory. Turn it on with `"api_monitor": true` or
`terminal/strata_server/server.py --api-monitor`; otherwise its endpoints answer 404. `/api-monitor` shows the model state, load and unload
controls, active and queued requests, request bodies, output, separate reasoning and response bodies, with load, queue,
first-token and decode timings. `GET /api/requests` returns summaries and `GET /api/requests?id=<id>` one request. The
monitor keeps the newest 100 requests in memory until restart, 262,144 characters per field, with visible truncation flags.
Headers are not recorded. Treat the history as sensitive when Strata is reachable from a network, and set an API key.

A `/v1/chat/completions` request whose client asks for `logprobs` also keeps the numbers of the entries its answer
carried, for up to 32,768 tokens, then sets `logprobs_truncated`. It keeps ids, and logprobs rounded to steps of
1/2048 (about 4 decimals; -32 and below are kept as -32): 112 bytes a token at 20 alternatives. All requests together
keep at most 32 MiB of them; past that the oldest requests' are dropped first, and their tab says so.
`GET /api/requests?id=<id>` says how many tokens it kept (`logprobs_tokens`); `&logprobs=1` adds them as the API's
entries (`logprobs`: `content` and `reasoning_content`). The request's **Probabilities** tab shows the answer with each
token tinted by the probability the model gave it; hover a token, or focus it and move with the arrow keys, to see
that probability and the likeliest tokens at its place. Other requests have no probabilities: the server does no
extra work for them.

Its **Context in VRAM** panel shows the conversations the engine holds, as the engine lists them when **Refresh** is
pressed. The list next to the views names each one and says where it is (VRAM, or RAM or disk for a parked one), its
size and how its first user message begins. A session's size is the tokens it holds of the most it can hold
(`--max-context`), and the memory those tokens take of what the session is allocated; a parked conversation's is its
tokens and its snapshot in RAM or on disk. Pick one, and its tokens are read from the engine then. The
panel opens on the session a request used last.

The words below — session, slot, parked — are the **per-session engines'**
([ARCHITECTURE.md](ARCHITECTURE.md#the-command-loops)); the paged engines (`strata-qwen4`, `strata-ds41`)
hold conversations in page pools instead, and list them as paused.

- **Session** (or **Solo session** with `"parallel"`, `--batch`): the engine's own session. A request that is alone
  runs there, and with `--batch` every request is read there before it is copied into its slot.
- **Slot N**: a batch slot's session, idle or decoding. Qwen3.6-35B-A3B's engine has no session of its own: a request
  that is alone runs in one of the slots' sessions.
- **Parked conversation N of M**: a conversation the engine set aside in RAM (DeepSeek V4.1: in RAM or in its folder on
  disk) when another one took its session, so that its next request does not read it again. The first one listed is the
  next to be evicted. The list shows its size.

**Plain text** shows the tokens as text. **Colored tokens** gives each token its own background. The colour comes from
the token's id, so the same token always has the same colour. Hover a token to see its position and id. It shows 8,000
tokens at a time, starting with the newest; **Earlier** and **Later** move between pages. The colours come from a fixed
palette of 4,096 per theme, sampled evenly over every colour that keeps a contrast of at least 7:1 with the text (OKLab
lightness 0.68-0.93 in the light theme, 0.25-0.47 in the dark one), so muted colours, which take up less of that space,
come up less often. **Save .txt** saves the text. Tick **with token ids** next to it, and the ids follow the text as
32-bit little-endian numbers: a line gives their count N, and they are the file's last 4 × N bytes.

The engine answers between requests, and with `--batch` also between the windows of slots that decode. While a request
has the engine to itself (without `--batch`, or a request alone on the solo path) the panel waits up to a few seconds,
then shows the list it read last, and the tokens it read last if they are the same conversation's, with the time they
were read. It needs an engine that lists its conversations (its `READY` line ends in `conversations`); with an older
engine the panel says so.

With `--batch`, Qwen3.8-Flash-Next's original engine keeps its own session next to the slots, so `--batch 2` holds
three sessions, each allocated for the whole context. The engine's log gives 2.88 GiB per slot session at a 204,800-token context with
`--kv int8` (on a Radeon 8060S, Strix Halo); its own session is allocated the same way and is not in that figure.

`GET /api/context` returns `{"available", "loaded", "max_context", "busy", "error", "at", "entries": [{"id", "name",
"kind", "slot", "where", "state", "count", "capacity", "bytes", "used", "preview"}]}`: `id` is the engine's (`main`,
`slot<b>`, `parked<serial>`); `kind` is `session` or `parked`; `where` is `vram`, `ram` or `disk`; `state` is `holding`,
`decoding`, `reading` (a prompt read that gave way to a shorter one and goes on later), `empty` or `parked`; `count` and
`capacity` are the tokens held and the most it can hold; `bytes` is its physical size and `used` what its tokens take of
it (for a session, the size a session sized for just those tokens would have; both 0 where the engine does not know
them, as for DeepSeek V4.1's session); `preview` is the start of the first user message (empty when there is none);
`last_used` is when a request last used a slot (Unix time). `at` is when the list was read; `busy` says a request had the engine's turn, so the list is the
one read last. `available` is `false` with `"reason": "engine"` for an engine without the commands. `GET
/api/context?id=<id>` returns that conversation's `tokens` and `pieces` (each token's text; joined, they give the whole
text), 404 when the engine no longer holds it, and 503 while a request has the engine's turn and they were not read
before. When the monitor is on, the main page's Sampling panel and Monitor tab link to `/api-monitor`.

The engine's commands, one line each on its stdin (include/strata/common/state/token_listing.hpp):

- `LIST_CONVERSATIONS [<marker> <n>]` answers `CONVERSATION <id> <place> <state> <tokens> <capacity> <bytes> <used>
  [<preview>]` for each conversation it holds (place `vram`, `ram` or `disk`), then `END_CONVERSATIONS`. With a
  marker (comma-separated token ids) and a count, the preview is the first n tokens after the first place the
  conversation holds the marker; the server passes the chat template's user-turn header (`<|im_start|>user` and a newline,
  or `<｜User｜>` for DeepSeek V4.1). Without them there are no previews.
- `GET_CONTEXT_WINDOWS <id> [<id> ...]` answers `CONTEXT_WINDOW <id> <n> <id,id,...>` for each id, or `CONTEXT_WINDOW
  <id> gone` when the engine no longer holds it, then `END_CONTEXT_WINDOWS`.

Token ids are left out when there are none. Neither command changes anything.

## The memory panel

The Monitor tab's Memory card shows, for each memory (each GPU, the system RAM, the SSD), what the engine holds there:
weights, experts, conversations, paused conversations, the drafter, and what is free. It reads `GET /v1/memory` every
3 seconds and changes nothing (the first step, M0, of [MEMORY_MANAGER_PLAN.md](MEMORY_MANAGER_PLAN.md)).

On a PC whose graphics memory is the system RAM (Strix Halo), the BIOS divides the memory: a share for the GPU, which
the operating system does not count as RAM, and the rest. Once the share is full, the GPU borrows the operating
system's RAM (Windows' "shared GPU memory", Linux's GTT). The panel draws it that way: the GPU's bar is the BIOS share,
and what the GPU borrows is one striped segment, "GPU (borrowed from RAM)", in the RAM's bar. The engine cannot tell
which of its allocations landed in the share, so its uses in the GPU's bar are drawn scaled down to what it holds
there (the legend keeps the engine's own numbers).
The share and the borrowed part come from DXGI and the `GPU Process Memory` performance counters on Windows (what Task
Manager shows as dedicated and shared GPU memory, for the engine's process), and from the amdgpu driver's
`mem_info_vram_*` and `mem_info_gtt_*` files on Linux (the whole device; Linux has no per-process split). Elsewhere
the GPU keeps the size the runtime reports.

`GET /v1/memory` returns `{"available", "loaded", "machine": {"ram_total", "ram_free", "gpus"}, "busy", "error", "at",
"memories": [{"id", "name", "total", "free", "unified", "uses": {<use>: bytes}, "paused_count", "paused_budget",
"other"}], "settings": {<key>: number}}`; the page-pool engines' GPUs also have `kept_free` (the reserve) and
`dedicated_room` (the space left below the measured dedicated-memory limit after all programs' current use) in bytes,
from their `MEMORY` lines' `kept_free=<B>` and `dedicated_room=<B>` (`null` when the line has none).
`dedicated_room` is absent until a growth finds the limit; zero means no room remains.
On Windows, the `ram` memory also has `commit_room`: what Windows can still promise programs (its commit limit, the RAM
plus the page file, less what all programs have committed). Programs often commit memory they have not used yet, so
this can be far below the free RAM. The RAM pool can grow by the smaller of these two values, less up to 1 GiB kept
free and rounded down to whole pool chunks. The Memory panel explains when commit room is the smaller limit.
To get more, close programs or set a larger page file. A page file that Windows manages grows by itself, but only
while its drive has free space, so freeing disk space sometimes helps too.
`machine` is the server's own reading of the RAM and of the GPUs
(the hardware sampler of `GET /metrics`). The engine's `ram` gets the machine's size and free RAM; `other` is what is in
use in a memory beyond the uses the engine names (other programs, buffers the engine does not count). A value the engine
does not know is `null` or left out of `uses`. `busy` and `available` mean what they mean for `GET /api/context`.
For a GPU whose memory is the system RAM, where the division can be read: `total` and `free` are the BIOS share's,
`runtime_total` and `runtime_free` are what the runtime reported, `in_share` is what the engine holds in the share
(on Linux, estimated as the engine's uses, at most what the share holds), `borrowed` is what is held beyond it in RAM
and `borrow_limit` the most that may be, `borrowed_by` says whose: `engine` (Windows) or `device` (every program,
Linux). The RAM's `gpu_borrowed` is the sum of the GPUs' `borrowed`, and its `other` leaves it out. RAM that the engine
page-locks for the GPU to read (strata-qwen4's RAM pool, the RAM's `mapped`) is counted by Windows as the GPU's shared
use and by Linux in the GTT; it is drawn once, as the engine's RAM, and taken off `borrowed`. On the Strix Halo (a
63.8 GiB share, Windows 11) strata-qwen4 at start held 58.3 GiB in the share and Windows counted 22.1 GiB of
shared use, of which 20.9 GiB was its page-locked RAM pool.

How much of the BIOS share a program can really use is not a figure Windows reports. It depends on the size of the
pieces it takes and on the other programs. The owner's test program on the Strix Halo (Windows 11, a 63.83 GiB share,
2026-11-21, two rounds each) mapped pieces into one HIP virtual range and stopped at the first spill. It held
54.50 GiB in dedicated memory in pieces of 256 MiB, in 2.8-2.9 s. It held 58.06-58.08 GiB
(3.56 more) in pieces of 256 MiB and then of 16 MiB once one landed in shared memory, in 3.1 s; in pieces of 16 MiB
only it held the same but took 4.7-9.9 s. Using 256 then 8 MiB pieces held 0.23 GiB more, but 8 MiB pieces as a
program's first allocation looked shared when they were not. So the new engines (strata-qwen4, strata-ds41) find out
each time a GPU pool grows, at start too: they take its 256 MiB chunks one at a time, each first as one piece. When Windows puts that piece in shared
memory, which is slower (with the pool's top there, strata-ds41 read 4K to 32K prompts 21-24% slower), it goes back
and the chunk is made of 16 MiB pieces instead. The growth stops at the first chunk with a piece in shared memory,
and that chunk goes back. After every growth that stays in dedicated memory, whether it stopped at the end or reached
its size just before it, the pool gives back chunks of that growth until the room the model leaves free
(`--vram-reserve-mib`) is free in dedicated memory. The Memory panel says how much fits in dedicated memory and asks
whether to take the rest as shared memory; yes sends the same size with `shared_memory=on`. That growth first fills
the reserve with temporary 16 MiB placeholders (rounded up, or as much as fits), so that its chunks leave that
room alone, and gives the placeholders back when it ends. A size past what the GPU has room for is not refused: the
pool grows as far as it can, and the change says so ("the GPU has room for 58.45 GiB of pool"). A GPU pool's size
does not weigh Windows' commit charge, though on the Strix Halo GPU allocations are charged to it (strata-qwen4 on
the Strix Halo, 2026-11-22: free commit fell from 71.9 to 1.0 GiB while the engine took 43.8 GiB of dedicated memory,
4.1 GiB of shared memory and a 4 GiB RAM pool); only the RAM pool is capped by free commit.
A GPU's `largest` estimates the pool size that fits in dedicated memory, using the last measured edge (before that,
the share's size), current use and the reserve. The panel shows a larger size in red but still sends it.
`pool_shared` is the part of the pool in shared memory. Prompt buffers are lent below the first shared chunk.
A shrink frees the top chunks first. If another program frees memory between growths, dedicated chunks can follow
shared ones; the pool does not reorder them. `dedicated_full` says
that the last growth stopped where the dedicated memory ended. Linux and discrete GPUs have no such check: their pools
grow until the runtime has no more.

The new engines leave `--vram-reserve-mib` free on each GPU for other programs. The default is 256 MiB, one pool
chunk, less than the old engines' 700 (strata-dsv41's 600, which it calls `--reserve-mib`; the new engines take both
names). The old engines allocated prompt buffers after the expert cache; the new engines lend them from their pools.
The old engine's Windows paging at 323 MiB free on a 20 GB card (#1376) does not establish a safe reserve for the new
engines, and a discrete card under Windows is not measured yet.

Measured on the Strix Halo (strata-qwen4, IQ3_S, Windows, the GPU also drawing the desktop, the pool grown to the end of
dedicated memory, three greedy 256-token answers per run, 2026-11-22): with reserves of 700, 512, 256 and 128 MiB
(2-3 alternating runs each), decode was 37.8-38.7 tok/s at every reserve, and none of the engine's memory moved to
shared memory (its shared use stayed at 4.11 GiB). Each 256 MiB less reserve gave the pool one more chunk (56,031 MiB
at 700 and 512, 56,286 at 256, 56,541 at 128). During the first answer the engine's own dedicated use grew by about
95 MiB outside the pools, at every reserve, so at 128 MiB the free dedicated memory fell to 102 MiB. The desktop's
responsiveness at so little free memory was not measured, which is why the default is 256 and not 128.

At start, strata-qwen4's pools also leave room for what it allocates after them: 256 MiB
a card (352 on a later card of a layer split), what the old engine measured after its expert cache (#4474), and the
drafter's head. The Memory panel changes the reserve while the engine runs ("Reserve free VRAM",
`vram-reserve-mib`). A change counts from the next growth: in the largest size the panel offers, and in what a growth
gives back or holds to keep it free in dedicated memory. Saved as the default, it counts from the next start. It does
not resize a pool by itself. The GPU's bar shows the reserve as "Kept free for other programs", at the start of the free
memory (no more than is free and usable). After a growth found where the dedicated memory ends, the free memory past
that end shows as "Not usable as dedicated memory", at the end of the free memory. The engine finds the end with D3DKMT
statistics and the bar's free memory comes from the performance counters, which count other programs about 0.58 GiB
higher on the Strix Halo (2026-11-22, strata-qwen4), so the engine says how much dedicated memory is still usable
(`dedicated_room`) and the panel draws the rest of the free memory as unusable: 0.58 GiB there, where 63.23 of the
63.83 GiB share was the most ever in use.

The engine's command (include/strata/common/serve/memory_report.hpp; the engine's `READY` line says `memory`):

- `GET_MEMORY_USE` answers `MEMORY <id> [total=<B>] [shared=<B>] [free=<B>] [unified=1] [<use>=<B> ...]
  [paused_count=<n>] [paused_budget=<B>] [name=<device name>]` for each memory (`shared`: see
  [contracts/memory.md](contracts/memory.md)), then `SETTINGS [context=<tokens>] [concurrent=<n>]
  [lookahead=<n>]` and `END_MEMORY`. `id` is `gpu<N>`, `ram` or `ssd`; sizes are in bytes. The uses are `weights`,
  `experts`, `conversations` (the sessions of the conversations the engine runs, each allocated for its whole context),
  `paused` (parked conversations, from `LIST_CONVERSATIONS`), `drafter`, `scratch` and `engram`.
- `CHANGE_SETTINGS <name>=<value> ...` (strata-qwen4, whose `READY` says `settings`) changes settings while the engine
  runs and answers as `GET_MEMORY_USE` does, or `ERR <why>` with nothing changed. When a memory had less to give than
  the engine expected, the answer has a `SHORTFALL <what>` line before `END_MEMORY` and shows the sizes reached; the
  server's `POST /v1/memory` returns it as `"shortfall"`, and the panel says it. strata-qwen4's `ram` line has
  `mapped=<B>`: its page-locked RAM pool, which the GPU reads in place.
- The page-pool engines (strata-qwen4 and strata-ds41) also send `EXPERT_FILL loaded=<0|1> pending=<n>` before
  `SETTINGS`. The server's `GET /v1/memory` returns it as `"expert_fill": {"loaded", "pending"}`.

How the page-pool engines start: they say `READY` as soon as the dense weights are loaded, so the server takes
requests at once. Their expert pools start empty. A start-up fill loads experts between and during requests, in the
order of the expert profile. The GPUs' pools come first. Then the RAM's pool takes the experts no GPU holds. An
expert that is in no pool yet is read from the SSD. The fill takes only free pages, and it ends for good when the
pools are full or hold every expert. There is no setting for this. `loaded` turns to 1 when the start-up fill ends,
and stays 1. `pending` counts the experts the fill still wants. Strata's speed tools wait for `loaded` before they
time anything (at most 30 minutes); an engine without `EXPERT_FILL` counts as loaded.

After the start-up fill, the profile is only the first guess of how popular each expert is. Only the adaptive tier
moves experts onto a GPU, by how often the conversations route to them. On Qwen, prompts count too: an expert that
every token of a prompt chunk routes to counts like 5 routings while decoding. DeepSeek counts only decoding. The tier
puts an expert into free pages while a pool has some. Only a full pool trades a little-used expert for one used more
(by at least `--adapt-min-gain` routings). The tier runs after every decode step while a card's pool has more than
1 GiB free beyond the room kept for `--tokens-min`, and after every `--adapt-every` steps otherwise. It moves at most
`--adapt-swaps` experts each time. The pages a conversation gives up, a grown pool and a moved layer cut are filled
this way too. The tier moves an expert only onto the card that runs its layer, so after the start-up fill no card
loads experts of another card's layers (`--remote-experts`).

strata-qwen4 can keep what it counted for the next start. With `--expert-profile-save FILE`, when the engine stops
cleanly it adds the routings it counted (without the tier's fading) to the counts already in FILE, ranks every expert
by its share of its layer's sum, and writes FILE as a profile for `--expert-profile`, with the counts after the
ranking. A short session therefore adds to a long history instead of replacing it. It writes nothing while some layer
has fewer than 8 routings an expert in all. The host counts only the layers of a card that lacks some of its experts:
a card that holds all of them picks them on the GPU, so a model that fits on its GPU learns little. The app passes
`--expert-profile-save` with the pack's `expert-profile.bin`, and starts the model from that file once it exists (else
from the checkout's `data/expert-profile.bin` for Flash-Next). Saving is on by default; `--save-expert-profile 0`
leaves the file unchanged. Standard benchmarks disable saving. DeepSeek keeps its own counts in its pack's
`expert-profile.bin`.

With `--adapt-overlap on` ("Move experts while decoding"), the tier's copies run while the next decode steps run.
Until a copy has ended, a step reads neither the expert being copied in nor the one whose pages it takes from the
GPU's pool, but from RAM, as for any expert the pool lacks. `off` waits for each swap's copies. When the pool holds
every expert, nothing moves and the setting changes nothing. On a Radeon 8060S (Ryzen AI Max+ 395, Windows), 4 rounds
of paired starts with the start order balanced, 256-token story and code answers: Qwen3.8 IQ3_S with
`--gpu-mib 30000` decoded 7.9% faster with it (14 of 16 answers faster), and 4.8% with `--gpu-experts-only` (13 of
16). DeepSeek V4.1 with `--gpu-mib 40000` was 1.3% slower (6 of 16): its moves took about 2% of decode, and hiding
the moving experts lowered the GPU's hit rate from 71.4% to 70.4%. So `strata-qwen4` starts with it on and
`strata-ds41` with it off.

Measured on the Strix Halo (Windows, 2026-11-09), old start against new:

| | Qwen3.8 IQ3_S, 48 GiB GPU pool, 5 GiB RAM pool | DeepSeek V4.1 2.00 bpw, 60 GiB GPU, 20 GiB RAM |
|---|---|---|
| `READY`, old | 38.4 s, everything loaded | 57.7 s, everything loaded |
| `READY`, new | 9.4-10.1 s | 13.9-18.1 s |
| Fully loaded, new, no requests meanwhile | 41.0-43.6 s | 70.1-71.1 s |
| Fully loaded, new, three requests meanwhile | 75.4-75.5 s | 111.0 s |
| Answering while it fills (160 tokens each) | 7.3, 14.6, 17.1 tok/s | 4.3, 5.7, 11.0 tok/s |
| Answering once loaded, old / new | 38-59 / 38-59 tok/s | 9.0-11.6 / 7.6-13.2 tok/s |
| A 14,192-token prompt once loaded, old / new | 845 / 847-849 tok/s | not measured |

Once loaded, Qwen's greedy answers matched the old start's when no request ran during the fill. With requests during
the fill, and on DeepSeek, the answers parted after 15 to 19 tokens. The likely cause, not confirmed, is a slightly
different set of experts on the GPU. With requests during the fill, the experts they read from the SSD stay in the
RAM's pool, so it held copies of GPU experts afterwards: 2,489 of its 2,489 on Qwen, 1,297 of 2,424 on DeepSeek.
Without requests it held none. DeepSeek's fill ends about 12 s later than its old start's `READY`.

What each engine says:

| | Qwen3.8 | Qwen3.6 | DeepSeek V4.1 |
|---|---|---|---|
| GPU | the weights (the pack's arena on the first card, the native projections and head), the expert cache, the sessions, the MTP drafter | the weights, the routed experts, the MTP block's experts (drafter), the sessions | the weights, the experts, the DSpark blocks' experts (drafter), the caches (conversations), the scratch |
| RAM | the expert arena, the K/V streamed to RAM, the parked conversations and their budget | the experts of the hybrid mode | the experts copied into RAM and the RAM store; the CPU lane's experts when they are not read from the files; the parked conversations |
| SSD | (nothing) | (nothing) | the CPU lane's experts read from the model's files, the Engram table, the parked conversations and the slot folder's cap |
| Settings | context, conversations at once (`--batch`), lookahead (the verify window less one: the `spec` of its `INFO` line - 1) | context, conversations at once, lookahead (`--mtp`) | context, lookahead (`--dspark-block`, or 0 without DSpark) |
