# Engine notes: settings, request monitor and memory panel

Part of [ENGINE_NOTES.md](ENGINE_NOTES.md), which lists all the parts.

## Engine options with an older name

Older names of settings and engine options (`--slots` for `--batch`, `--reserve-mib` for `--vram-reserve-mib`,
`--native` for `--model`, ...) are aliases in `kAliases` in `engine/src/common/settings_list.cpp`; the start resolves
them to the primary name. Aliases add no setting to an engine that lacks it.

Some options look alike but are different settings. Qwen's `--gpu` hides the other cards from the engine; DeepSeek's
`--gpus` picks cards among all of them. Qwen's `--pool-workers` counts workers beside the calling thread;
DeepSeek's `--cpu-threads` includes that thread.

## API request monitor

The page's API Monitor tab (`app/src/ui/tabs/api-monitor/`) shows the requests the server got: the request body, the
prompt, reasoning, output and tool calls, with their timings. The server (`app/src/server/api-monitor.ts`) keeps the
newest 100 requests in memory until it restarts, each text cut at 256 Ki characters (`MONITOR_TEXT_LIMIT`).
`GET /api/requests` lists them; `GET /api/requests/<id>` gives one. Treat the history as sensitive when the server is
reachable from a network.

When the client asks for `logprobs`, the record keeps each answer token's probability and its alternatives, for up to
32,768 tokens. The request's **Probabilities** tab tints each token by its probability; hovering shows the likeliest
tokens at its place. Other requests keep none.

### Context in VRAM

This panel lists the conversations the engine holds, when **Refresh** is pressed: where each is (`vram`, `ram` or
`disk`), its state, its tokens of the most it can hold, its size and when it was last used. Picking one reads its
tokens from the engine. **Show tokens** colours each token by its id (8,000 a page); **Save .txt** saves the text.
`GET /api/context` lists the conversations; `GET /api/context/<id>` gives one's `tokens`, `text` and `pieces` (each
token's text), or 404 when the engine no longer holds it.

The engine's commands `LIST_CONVERSATIONS` and `GET_CONTEXT_WINDOWS` are described in
`engine/include/strata/common/state/token_listing.hpp`. The paged engines name their conversations
`conversation<N>` and `parked<serial>`. Qwen3.6's per-session loop
([ARCHITECTURE.md](ARCHITECTURE.md#the-command-loops)) uses `main` for its single session or `slot<b>` when it has
several. It parks no conversations.

## The memory panel

The Monitor tab's Memory card shows, for each memory (each GPU, the system RAM, the SSD), what the engine holds there
and what is free. It reads `GET /api/memory` every 3 seconds; dragging a pool's divider sends `POST /api/memory`,
which changes the engine's live settings. The engine's report, its lines and how a GPU that shares the system RAM
(Strix Halo) is drawn: [contracts/memory.md](contracts/memory.md).

### How a GPU pool grows on a Strix Halo under Windows

How much of the BIOS share a program can really use is not a figure Windows reports. It depends on the size of the
pieces it takes and on the other programs. The owner's test program on the Strix Halo (Windows 11, a 63.83 GiB share,
2026-11-21, two rounds each) mapped pieces into one HIP virtual range and stopped at the first spill:

- pieces of 256 MiB: 54.50 GiB in dedicated memory, in 2.8-2.9 s;
- 256 MiB, then 16 MiB once one landed in shared memory: 58.06-58.08 GiB, in 3.1 s;
- 16 MiB only: the same, in 4.7-9.9 s;
- 256 then 8 MiB: 0.23 GiB more, but 8 MiB pieces as a program's first allocation looked shared when they were not.

So the paged engines (`strata-qwen4`, `strata-ds41`) find the edge each time a GPU pool grows, at start too
(`take_chunk_in_pieces` in `engine/include/strata/common/serve/chunk_pieces.hpp`). They take the pool's 256 MiB
chunks one at a time, each first as one piece. When that piece lands in shared memory, which is slower (with the pool's
top there, `strata-ds41` read 4K to 32K prompts 21-24% slower), it goes back and the chunk is made of 16 MiB pieces.
The growth stops at the first chunk with a piece in shared memory, and that chunk goes back. After a growth that stays
in dedicated memory, the pool gives back chunks until `--vram-reserve-mib` is free in dedicated memory.

The Memory panel then asks whether to take the rest as shared memory; yes sends the same size with
`shared_memory=on`. That growth first fills the reserve with temporary 16 MiB placeholders, so that its chunks leave
that room alone, and frees them when it ends. A size past what the GPU has room for is not refused: the pool grows as
far as it can, and the answer says so ("the GPU has room for ..."). A shrink frees the top chunks first. If another
program frees memory between growths, dedicated chunks can follow shared ones; the pool does not reorder them. Linux
and discrete GPUs have no such check: their pools grow until the runtime has no more.

The engine finds the edge with D3DKMT statistics. The performance counters count other programs about 0.58 GiB higher
on the Strix Halo (2026-11-22, `strata-qwen4`), so the engine reports what dedicated memory is still usable
(`dedicated_room`) instead of leaving the panel to work it out; there, 63.23 of the 63.83 GiB share was the most ever
in use.

On Windows the RAM pool can grow by the smaller of the free RAM and the commit room (what Windows can still promise
programs: RAM plus page file, less what all programs have committed), less 1 GiB kept free (`kRamReserveBytes`).
Programs often commit memory they have not used, so commit room can be far below the free RAM. A GPU pool's size does
not weigh the commit charge, though on the Strix Halo GPU allocations are charged to it: with `strata-qwen4`
(2026-11-22) free commit fell from 71.9 to 1.0 GiB while the engine took 43.8 GiB of dedicated memory, 4.1 GiB of
shared memory and a 4 GiB RAM pool.

### The VRAM reserve

The paged engines leave `--vram-reserve-mib` free on each GPU for other programs. The default is 256 MiB, one pool
chunk, less than the old engines' 700 (`strata-dsv41`'s 600). The old engine's Windows paging at 323 MiB free on a
20 GB card (#1376) does not establish a safe reserve for the paged engines, and a discrete card under Windows is not
measured yet.

Measured on the Strix Halo (`strata-qwen4`, IQ3_S, Windows, the GPU also drawing the desktop, the pool grown to the
end of dedicated memory, three greedy 256-token answers per run, 2026-11-22): with reserves of 700, 512, 256 and
128 MiB (2-3 alternating runs each), decode was 37.8-38.7 tok/s at every reserve, and none of the engine's memory moved
to shared memory. Each 256 MiB less reserve gave the pool one more chunk (56,031 MiB at 700 and 512, 56,286 at 256,
56,541 at 128). During the first answer the engine's own dedicated use grew by about 95 MiB outside the pools, so at
128 MiB the free dedicated memory fell to 102 MiB. The desktop's responsiveness at so little free memory was not
measured, which is why the default is 256 and not 128.

At start, `strata-qwen4`'s pools also leave room for what it allocates after them: 256 MiB a card (352 on a later card
of a layer split) and the drafter's head (`get_gpu_keep` in `engine/src/models/qwen38/paged_model.cpp`). A change
of the reserve while the engine runs counts from the next growth; it does not resize a pool by itself.

### The start-up fill and the adaptive tier

The paged engines say `READY` as soon as the dense weights are loaded, so the server takes requests at once. Their
expert pools start empty. A start-up fill loads experts between and during requests, in the order of the expert
profile: the GPUs' pools first, then the RAM's pool takes the experts no GPU holds. An expert in no pool yet is read
from the SSD. The fill takes only free pages, and it ends for good when the pools are full or hold every expert. The
report's `EXPERT_FILL loaded` turns to 1 then. The app's speed tools (`npm run ab`, `Run-benchmark`, `npm run parity`)
wait for it before they time anything (`Engine.waitForExperts`, at most 30 minutes).

After the fill, only the adaptive tier moves experts onto a GPU, by how often the conversations route to them. On
Qwen, prompts count too: an expert that every token of a prompt chunk routes to counts like 5 routings while decoding
(`kPromptRoutings`). DeepSeek counts only decoding. The tier puts an expert into free pages while a pool has some; only
a full pool trades a little-used expert for one used more (by at least `--adapt-min-gain` routings). It runs after
every decode step while a card's pool has more than 1 GiB free beyond the room kept for `--tokens-min`, and after
every `--adapt-every` steps otherwise, moving at most `--adapt-swaps` experts each time. The pages a conversation gives
up, a grown pool and a moved layer cut are filled this way too. The tier moves an expert only onto the card that runs
its layer (`--remote-experts`).

`strata-qwen4` keeps what it counted for the next start. With `--expert-profile-save FILE`, when the engine stops
cleanly it adds the routings it counted to the counts already in FILE, ranks every expert by its share of its layer's
sum, and writes FILE as a profile for `--expert-profile`. A short session therefore adds to a long history. It writes
nothing while some layer has fewer than 8 routings an expert in all. It counts only the layers of a card that lacks
some of its experts, so a model that fits on its GPU learns little. The app passes `--expert-profile-save` with the
pack's `expert-profile.bin` (`app/src/packs/packs.ts`). `--save-expert-profile 0` leaves the file unchanged; the
standard benchmark sets it.

With `--adapt-overlap on` ("Move experts while decoding"), the tier's copies run while the next decode steps run.
Until a copy has ended, a step reads neither the expert being copied in nor the one whose pages it takes from the
GPU's pool, but from RAM. On a Radeon 8060S (Ryzen AI Max+ 395, Windows), 4 rounds of paired starts with the start
order balanced, 256-token story and code answers: Qwen3.8 IQ3_S with `--gpu-mib 30000` decoded 7.9% faster with it
(14 of 16 answers faster), and 4.8% with `--gpu-experts-only` (13 of 16). DeepSeek V4.1 with `--gpu-mib 40000` was
1.3% slower (6 of 16): its moves took about 2% of decode, and hiding the moving experts lowered the GPU's hit rate
from 71.4% to 70.4%. So `strata-qwen4` starts with it on and `strata-ds41` with it off.

Measured on the Strix Halo (Windows, 2026-11-09), the old engines' start (everything loaded before `READY`) against
the start-up fill:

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
Without requests it held none.
