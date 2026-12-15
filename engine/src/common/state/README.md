# src/common/state/

Per-conversation state: the state descriptor, the page pool, pausing to RAM or the SSD, conversation files. Headers:
`engine/include/strata/common/state/`.

Still Qwen3.8's, in `engine/src/models/qwen38/`: the snapshot code (`conversation_snapshot`, `conversation_state`),
until step A5 of [REFACTOR_PLAN.md](../../../../docs/REFACTOR_PLAN.md) makes it model-neutral.

## The state descriptor (`state_layout.hpp`)

A model describes the memory one conversation keeps as a `StateLayout`: a list of `StateRegion`s, each one buffer.
A model split across cards describes one layout per card.

| `RegionKind` | Size at N tokens | Examples |
|---|---|---|
| `fixed` | `unit_bytes` | a GDN/SSM recurrent state, a conv history, the last hidden row, DeepSeek's window ring |
| `per_token` | `rows` x N x `unit_bytes` | K or V (`rows` = KV heads, head-major) |
| `per_block` | `rows` x (N / `block`) x `unit_bytes` | DeepSeek's compressed K/V and index keys, Qwen3.8's pooled index keys |

The shared calls (`bytes_for`, `alloc_state`, `copy_state`, `clear_fixed_state`) work from the description alone.
A packed host image (`get_host_image`) is what pausing a conversation to RAM or a file needs.

How the engines map onto it:

- **Qwen3.6** (`engine/src/models/qwen36/q36_engine.cu`): its sessions are allocated for the whole context, and it
  allocates, copies and clears them with the shared calls.
- **Qwen3.8** (`engine/src/models/qwen38/conversation_state.cpp`): `describe_running_state` lists the `fixed`
  regions a session owns (the GDN rows, the PLE history, and per QSA layer the indexer tail, dead row and block
  position); `conversation_unpaged_save` and `conversation_running_save` copy them to host memory with `copy_state`.
  `describe_conversation` gives the page pool each QSA layer as a `per_block` region whose blocks hold the K/V cells
  and the pooled index key.
- **DeepSeek V4.1** (`engine/src/models/deepseekv41/conversation_layout.cpp`): `describe_conversation` gives a card's
  layers' window rings and partial groups as `fixed` regions, and per KV source the compressed rows and index keys as
  `per_block` regions with `block` = the source's ratio.

## The page pool (`page_pool.hpp`)

The design: [MEMORY_MANAGER_PLAN.md](../../../../docs/MEMORY_MANAGER_PLAN.md#one-page-pool-per-memory). What the
plan does not say:

- How regions map onto pages: a `fixed` region is one block of whole pages, so the kernels see one buffer. A growing
  region takes blocks of `choose_block_pages` pages, with all its rows in each block. `truncate_conversation` keeps
  a conversation's fixed pages, so their addresses, which captured graphs hold, stay the same.
- The allocator, the clock and the page copy are hooks, so the pool calls no GPU runtime and its tests run on host
  memory. The pool is not thread-safe: the engine's step loop is its only caller.
- `ConversationBlockTables` keeps the device table through which kernels find a conversation's blocks (DeepSeek: an
  entry per block; Qwen3.8: per K/V unit, `engine/include/strata/models/qwen38/kernels/kv_units.hpp`).
  Its test needs a GPU.
- `pool_copy` pauses and resumes a conversation, from one pool to another or to a file on the SSD. A pause file's
  name carries its engine's process id and the file's creation time. A starting engine finds orphaned files with
  `find_stale_pause_files` and adopts compatible conversations; incompatible or damaged files stay untouched.
- `pause_file` stores a paused conversation in one file, for SSD pauses and named sessions. A model's host-side
  state goes in its header, packed with `state_bytes.hpp`.
