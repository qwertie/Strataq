# Harness work: decisions and open questions

A log of design calls made while building agent harnesses (December 2026), for review. Newest
entries last within each step.

## `AgentHarness` (commit 70abf49)

- `AgentSession.run` gets the **whole history** on every turn, not just the new message, so
  retry, rewind and harness switching need no extra API. Harnesses that keep their own session
  look only at what they haven't seen.
- `makeApiHarness` caches the exact wire messages of each assistant turn per session and
  forgets entries whose turns left the history, so rewind/retry need no invalidation calls.
- Tool calls are reported (`tool_start`) as soon as they stream, so their cards keep their place
  among interleaved text. A call from a response that **fails** partway is withdrawn
  (`tool_discard`), because Retry redoes the response from scratch.

## Pre-step: faithful transcript, abort reasons

- **No hidden steering.** The answer to a non-blocking `ask_user` question used to be injected
  into the model's history without appearing in the transcript. It is now queued as a visible
  **Send soon** message (or sent at once if the agent is idle). `AgentSession.steer` was removed
  again: delivering a message *inside* a running turn would need the transcript to split the
  turn, which no harness needs yet. Send soon = interrupt at the next safe point + new turn, for
  every harness. Revisit if Claude Code/Codex native steering proves clearly better.
- **Abort reasons reach the agent.** `ArcViewModel` aborts runs with `Error` reasons ("the user
  stopped the agent", "the user interrupted to send a new message"); harnesses use the reason's
  message. Tools that were requested but not run get the result `Not run: <reason>.`
- **Stop/Interrupt keeps requested calls.** If a response is stopped after it finished
  requesting a tool call (our providers report a call only once its arguments are complete), the
  call stays in the transcript and history with a `Not run: …` result.

## Model selection

- `ModelInfo` = `{ id, name?, isDefault?, efforts?, capabilities? }`. Effort levels are listed per
  model (absent = unknown, so the generic list is offered; empty = no effort picker). `EffortLevel`
  grew `minimal`, `xhigh` and `max`. No generic option descriptors (fast mode, 1M context, service
  tier) yet; they can be added to `ModelInfo` later without breaking anything.
- Providers take `models: [...] | 'fetch'`. Fetching `/models` is **opt-in**, so nothing makes
  surprise network calls; by default the list is just `model`. A failed fetch leaves the list
  empty (picker hidden, provider default used).
- The controller lists models once in `init()`. `controller.model` is the choice or else the
  default; it is captured at send time like effort, stored on every turn (`ChatTurn.model`) and
  on the thread (`ThreadMeta.model`/`effort`), and restored when the thread is selected (only if
  the model is still offered). New conversations keep the current choice.
- `setModel` clears the effort if the new model doesn't accept it (T3 does the same).
- The handoff divider compares each user turn's model with the previous user turn's, so it
  appears exactly when a message is sent with a different model. Turns without a recorded model
  (older threads) never show one.
- Title generation still uses the harness's default model.
- Backward compatibility: the only consumer is Strataq (`app/src/ui/tabs/chat/ChatTab.tsx`),
  which uses `new ChatController({ provider, plugins, ... })` and `makeOpenAIProvider`; both
  still work. It could pass `models` to get the picker.

## Switching harnesses mid-conversation

- `ChatControllerOptions.harness` became `harnesses` (first = default); `provider` is still
  shorthand and is prepended as an API harness. `AgentHarness` gained an optional display `name`.
- A choice is (harness id, model id). `controller.models` lists every harness's models tagged with
  `harnessId`; `setModel(model, harnessId?)` switches. A harness that lists no models still
  appears in the picker once (its default model). The picker groups models by harness when there
  are several.
- Each thread has **one session per harness** (key = harness + thread), opened lazily, so a
  thread that goes A → B → A resumes A's own session (for the API harness: its wire cache).
- Seeding the new harness needs nothing special: every run already gets the whole history. The
  API harness leaves out reasoning from turns another harness wrote (it would be meaningless or
  rejected), and the UI strikes through such reasoning's label with the tooltip "This isn't
  visible to the agent" (relative to the harness currently chosen).
- Turns and threads now record `harness` too; the handoff divider compares (harness, model) and
  names the harness when it changed ("Thinker → Mock", "Claude Code · Opus → Codex · GPT").
- **Open question:** the Anthropic API never shows a model its reasoning from earlier turns (the
  provider drops it, and the API strips old thinking anyway). Strictly, that reasoning is also
  invisible to the agent. Marking it would need a capability flag such as
  `ProviderCapabilities.seesPastReasoning`; not done.
- **Open question:** two API harnesses get their id from `provider.id` ('openai' / 'anthropic'),
  so two OpenAI-compatible providers need distinct `id`s; the controller throws on duplicates.

## The backend and its clients

- **Engine and view model.** `LocalEngine` keeps conversations and runs agents; `ArcViewModel` is what
  one page shows of them. `RemoteEngine` is the same interface over a socket to a `LocalEngine` that
  a backend serves (`serveEngine`). So an app can have its engine in the page, in its own process (a
  terminal app) or in a backend, and nothing above the engine changes.
- **A run lives in the backend**, so it goes on when the page closes. Tools run there too; a page has
  the same plugins only to draw their cards and settings.
- **What goes over the wire.** `rpc.ts` has calls (with cancellation) and events, on a named channel
  of one WebSocket (terminals use another). The library depends on no WebSocket package: `serve` takes
  any socket with `send`, `close` and `addEventListener`. A client mirrors all metadata, but gets
  turns only of conversations that it loaded. A turn in progress is sent as what changed since the
  client's last version, at most every 50 ms.
- **Losing the connection.** The client reconnects, takes over the backend's state and loads the
  windows it shows again. Calls made meanwhile wait; those cut off fail, and a prompt that may not
  have arrived goes back in the prompt area.
- **New chats** stay in the client's memory until their prompt is started, as nothing should be left
  of ones that aren't used.

## Several machines

- **No named configurations.** Where a conversation runs and is stored is one machine: the backend it
  was started on. Where its tools work is a property of each folder. Copies elsewhere are optional.
  Every combination follows from these.
- **A folder's name can include its machine** (`folder-ref.ts`): `C:\project @ Desktop`. So everything
  that keeps or passes on a working folder works for other machines without a second field, and the
  user can type it. Only `makeRoutedWorkspace` and the harnesses take it apart.
- **Open folders.** Each tool call of a folder workspace names an open folder first, so an agent must
  open a new tree (`openFolder`) before using it, and the sidebar can show where it works. The user
  chooses the first folder. The scripts' helpers and the file tools enforce this; it is for clarity,
  not safety, as scripts still have `fs`.
- **`run` works on one machine per call**, by default the working folder's. Files get from one machine
  to another with `copy`, a tool rather than a helper in scripts: a script is a process of its own on
  one machine, so it would need a way to call the backend. The model sees only a count and size.
- **Claude Code's and Codex's own tools** only reach the machine that they run on. If the working folder is
  elsewhere, they start in the default folder and the system prompt sends them to the chat's tools.
- **Trust.** A backend trusts devices that the user paired with a code (8 digits, one device, 5 minutes, 5
  wrong tries). Only hashes of their tokens are stored. Another machine's backend is such a device.
- **A machine has one name everywhere**, which it tells when it is paired, so folder names mean the same on
  all machines.
- **Reaching a machine through another.** A backend passes on a client's connection to a machine that it
  is paired with, so a page needs only one address, and tokens stay with the backends.
- **Not done:** one list with the conversations of several machines (the demo switches between them),
  and terminals on other machines except through their own backends.

## Mirroring

- `makeMirror` keeps copies of conversations on machines that the user chose, when they change (once the
  agent stops) and every five minutes. Any copy can be continued.
- It remembers the version (a hash of the shared metadata) on which two machines last agreed. If one
  side changed since, the other takes it over. If both did, the other machine's version becomes a
  conversation of its own, with a note where they part. Only turns that differ are sent.
- Deleting a copy leaves the others alone, and it comes back only if the conversation goes on.
- While a copy is stored, no run can start in the conversation (`ActiveConversation.hold`).
- Subagents of a version that was split off stay with the original conversation.
- Harness sessions, follow-ups and drafts stay with their machine. The first prompt on another machine
  starts a session there with a transcript.

## Claude Code and Codex adapters

- **Optional peers:** `@anthropic-ai/claude-agent-sdk` and `@modelcontextprotocol/sdk`, both
  imported lazily, so `agentic-react-chat/backend` loads without them (Codex needs no package).
- **The chat's tools.** Claude Code gets them as an in-process MCP server (`arc`, raw JSON Schema via
  `McpServer.server.setRequestHandler`, no zod); Codex gets them as `dynamicTools` (needs
  `experimentalApi`), which a resumed thread keeps. The chat's own tools are allowed in `canUseTool`
  without asking (using `allowedTools` made the SDK warn that it shadows `canUseTool`).
- **Sessions.** Claude Code: one long-lived `query()` process per conversation in streaming-input
  mode, so later messages reuse it; model changes use `setModel`, effort changes use
  `applyFlagSettings`. Codex: one `codex app-server` process per harness, one Codex thread per
  conversation; model and effort go on each `turn/start`.
- **Resuming.** `ThreadMeta.sessions` keeps the id of each harness's session, its folder (Claude Code
  finds a session only from there) and the last turn it saw. After a restart, the session is resumed
  if the conversation still has that turn at the same place. If the harness can't resume it, a new
  session gets the transcript. Codex refuses to resume a thread that another Codex process has open,
  so the backend waits for Codex to exit when it closes.
- **Catching up (`planHarnessInput`).** Each session remembers the turn ids it has seen. If they
  are a prefix of the history, it sends only the new user messages, preceded by a plain-text
  transcript of any turns another harness did in between. Otherwise (first run, rewind, retry)
  it starts a new session and sends the whole transcript.
- **Permission prompts** use `askUser` with `source: 'harness'` and `detail` (the command);
  `QuestionCard` draws them with a dashed warning border and a "Permission" badge. Options:
  Allow / Allow for this session / Deny; typing a reply denies with that reason (Claude Code
  passes the reason to the model; Codex's decline has no reason field).
- **Steps.** Both adapters report `step_end` only when no tool is running, so Send soon never cuts
  a parallel tool short. Tools still running when a turn ends get a `Not run: <reason>` result.
- **Smoke tests** (2026-12-14, real CLIs): Claude Code 0.3.346 SDK with `haiku` and Codex
  0.177.3 with `gpt-6-luna` both listed models, called the chat's `probe` tool, ran their own
  tools (Bash) and continued the session for a second message. On 2026-12-25, Claude Code 2.1.354
  (`haiku`) and Codex 0.179.0 also resumed their sessions after a restart of the backend, with the
  chat's `run` tool, and compacted them on `/compact`.
- **Open:** title generation skips Claude Code/Codex (no `generateText`; the controller uses
  another harness that has one, or none).
  `item/tool/requestUserInput`, MCP elicitations and Codex's `turn/steer` are not handled.
  Codex "decline" vs "cancel" semantics are unverified.

## Subagents

- **Events.** Every `AgentEvent` may carry `agentId`; `agent_start` (with `parentToolCallId`,
  `name`, `model`) and `agent_end` (`done`/`stopped`/`failed`) bracket a subagent. The controller
  nests a subagent's events into `ToolCallRecord.agent` (a `SubagentRecord` holding its own
  `ChatTurn`) of the call that started it, so the main history stays as it was: the main agent
  sees only the call's result (the report). The UI draws the nested turn under the tool card,
  with a tooltip saying only the report reaches the agent.
- **Stopping.** `AgentSession.stopAgent(agentId)` stops one subagent (Stop button on its view).
  The prompt area's Stop asks "Also stop N running subagent(s)?" first when any run. **Interrupt**
  (a `FollowupInterrupt` abort reason, which survives the WebSocket) lets subagents finish: the
  main agent stops after the step that spawned them.
- **API harness:** `makeApiHarness(provider, { subagents: true })` offers a `spawn_agent` tool
  (`name`, `task`). The subagent is a fresh session with the same provider, model, system prompt
  and tools (but no `spawn_agent`, so no nesting) and an abort controller of its own; its text
  is the report. Its questions and HTML output still attach to the main turn.
- **Claude Code:** Task/Agent subagents come from `task_started` (which links the task id to the
  tool call) and messages with `parent_tool_use_id`; `forwardSubagentText: true` streams their
  text. `stopAgent` calls `Query.stopTask`. Claude Code's interrupt stops subagents too, so there
  Interrupt can't spare them. Subagents of subagents aren't shown (their parent call isn't in
  the main turn).
- **Codex:** done later (see "Codex subagents" below).

## Fixes from the second review (Codex GPT-6.1 Sol, high)

- The host routes a session's tool calls to the browser of its **current** run (they were bound
  to the run that opened the session), refuses a second run of a conversation that is running,
  numbers browser calls uniquely across connections, and closes a connection that sends a
  malformed or unknown message instead of throwing.
- The browser sends replies (tool results, answers, aborts) only over the connection that
  carried the run, so an old "Allow" can't answer a newer permission request after a
  reconnect; a run whose signal is already aborted doesn't start.
- Claude Code and Codex replan from the whole history whenever they start a new process or
  thread (e.g. Codex restarted), and a Claude Code query that failed
  is closed and replaced. A missing `codex` executable is reported ("Codex failed to start")
  instead of crashing the process.
- `send` with only a `harness` override uses that harness's default model (not the chosen
  model of another harness), and the answer to a non-blocking question runs with its own
  thread's harness, model and effort, not those of the selected conversation.

## Fixes from the third review (subagents)

- **Stop after Interrupt.** An Interrupt aborts the run but spares subagents; a later Stop can't
  re-abort that signal, so `stop()` now also stops each running subagent through `stopAgent` and
  marks the run as stopped, so the queued follow-up is not sent.
- **Cancellation reaches subagents' tools and questions.** `ToolExecutionContext.askUser` takes
  an optional `signal` (default: the run's), and `makeChildContext` copies a context with a
  subagent's own signal for both. Over the WebSocket, every browser call (tool or question)
  gets its own signal: the host sends `cancelCall` when the call's context aborts, and tool
  calls carry the subagent's `turnId`.
- **Claude Code background subagents** (`run_in_background`): checked against the real CLI
  (Haiku): the Agent call returns "Async agent launched" at once, the turn's `result` arrives
  while the subagent works, then Claude Code continues on its own with another reply and
  `result`. The adapter keeps the run going until background subagents finish and that last
  `result` arrives (so the UI shows the agent as busy, and Stop can stop them). Only Agent/Task
  calls become subagents: Claude Code also reports long-running Bash commands as tasks.
- A failed `setModel`/`applyFlagSettings` now replaces the Claude Code query like any other
  failure. A finished subagent's (and the main turn's) tool cards that never got a result end
  with "Ended without a result." The prompt area's Stop confirmation resets when the conversation
  changes or the run ends.

## Subagents as conversations, and turns the agent starts on its own

- **Bug.** The Claude Code adapter read Claude Code's messages only during a run, up to the next
  `result`. When a background subagent finished, Claude Code started a turn on its own; its
  messages waited unread, so every later run showed the previous reply (off by one). SendMessage
  resumes weren't recognized, and subagents' text (sent whole in `assistant` messages, not
  streamed) was dropped.
- **Subagents are conversations.** A subagent's conversation is a thread like any other, with
  `ThreadMeta.parentId` and `ThreadMeta.agent` (id, name, status). Its id derives from the
  parent's id and the agent id, so SendMessage resumes add runs to the same conversation (a user
  turn with the prompt, then an assistant turn). `SubagentRecord` on a tool call only links to
  it. `ChatController.threads` leaves these threads out (`getSubagents`).
- **UI.** Every subagent, foreground or background, is a chip under its tool card; Open shows its
  conversation read-only in a right-panel tab. The selected conversation lists its subagents as
  indented rows in `ThreadList`; clicking one selects the parent and opens that tab. Asked
  whether a subagent row should open in the right panel or as the main conversation:
  > OK
  (the right panel). Asked whether foreground subagents should still show inline:
  > if it's simpler, omit this (foreground => sidebar too)
- **Between runs.** `AgentSessionOptions.onEvent` gets subagents' events between runs, and
  `onWake` gets turns the agent starts on its own. The notice that woke it is shown as a user turn
  with `sender: 'harness'`, since the model sees it. A wake makes the conversation busy like a
  send (messages sent meanwhile queue), and a wake that arrives while busy runs after the current
  turn. The Claude adapter reads each process's messages for its whole life (`startMessagePump`),
  and a run ends at its own `result`, so the prompt area is free while background subagents work.
- **Notice text.** Claude Code doesn't emit the text it injects; the adapter uses a
  `task-notification` user message if one comes, or else `Background agent "<name>" <status>:
  <summary>` from `task_notification`.
- **Remote.** The host sends `sessionEvent` and `wake` to the browser of the session's latest run,
  or keeps them until the session's next run if that browser left. **Limitation:** a wake
  delivered that way is shown after that run's turn, though Claude Code did it earlier.
- Smoke test (2026-12-15, real CLI, Haiku): a background subagent's reply, the self-started turn
  and a SendMessage resume all landed in the right places.

## Codex subagents

- **What Codex sends** (probed 2026-12-15, Codex 0.177.3, `multi_agent` and `multi_agent_v2`
  alike): a spawn is a `subAgentActivity` item (`kind: started`, id = the spawn call,
  `agentThreadId`, `agentPath` like `/root/pong`, `model`) on the parent thread. The subagent is a
  Codex thread of its own, whose `turn/started`, items, `turn/completed` and requests (approvals,
  dynamic tool calls) carry its `threadId`. Input sent to it later is `kind: interacted`, followed
  by a new turn of its thread; `wait` and the other collab tools are `collabAgentToolCall` items.
  Subagents always run asynchronously, and when one finishes after the parent's turn, Codex
  doesn't start a parent turn on its own (so there is no wake), it only adds a `subAgentActivity`
  `kind: completed` item to the parent.
- **Mapping.** Spawn and input calls become `spawn_agent` / `send_input` tool cards, and each turn
  of the subagent's thread is a run (`agent_start` with `background: true`, `agent_end` from the
  turn's status) started by the latest such call, so follow-ups add to the same conversation.
  Subagents' events go into the run while one is going and to `onEvent` between runs. Their
  approvals and chat-tool calls use the latest run's context (as with Claude Code). `stopAgent`
  interrupts the subagent's turn.
- **Limitations.** The prompt a subagent got isn't available (not in notifications,
  `thread/read` or `thread/turns/list`), so its conversation starts with its reply. Subagents of
  subagents get no handler: their requests are refused.

## Billing: subscriptions vs. API keys

- **How the CLIs are billed.** Both harnesses drive the user's own CLI, which uses its own sign-in
  (Claude Pro/Max, a ChatGPT plan) unless a key overrides it: `ANTHROPIC_API_KEY` or
  `ANTHROPIC_AUTH_TOKEN` (also from `settings.json`'s `env` or `apiKeyHelper`) for Claude Code,
  an API-key sign-in for Codex. T3 Code works the same way and, rather than enforcing a mode,
  shows which one is in use.
- **`AgentHarness.getBilling`** reports `subscription`, `metered` (API key or cloud), `unmetered`
  (e.g. local inference, set with `makeApiHarness`'s `billing` option), `signedOut` or `unknown`.
  Claude Code's comes from the account in its `initialize` reply (shared with `listModels`, one
  probe); Codex's from `account/read`. The model picker shows it above the lists.
- **`requireSubscription`** (both CLI harnesses) hides the key variables from the CLI and refuses
  to start a session unless the account is a subscription. The check is needed because a key can
  come from places other than the environment. T3 has no such option: a desktop app's user owns
  its environment, and T3 only strips keys for the Codex runtime it manages itself.

## Changing the working folder mid-conversation

Changing folders used to start a new Claude Code process or Codex thread, which lost the prompt
cache, the reasoning and full tool output, and killed running subagents. Now both keep their
sessions:

- **Codex** passes `cwd` on every `turn/start`, which moves the thread for that turn and later
  ones.
- **Claude Code** can't move a running process, so `applyFlagSettings` adds the folder to
  `permissions.additionalDirectories` (keeping the permissions from `sdkOptions.settings`, since
  the call replaces the whole `permissions` value). Relative paths still resolve against the
  starting folder, and the new folder's `CLAUDE.md` and skills aren't loaded
  (`register_repo_root` takes only subfolders of folders the session already has).
- **`ChatController`** tells the agent, visibly: the first user message after a change starts
  with "Please start working in this folder instead: <folder>". This also tells API harnesses,
  whose model otherwise never learns of the change.

Not built, for when a harness must restart to change folders: harnesses would declare that as a
static fact in browser-safe shared code (not a server query), and sending a message in a new
folder would ask first, e.g. in a `QuestionCard`: "Claude Code does not support changing folders
mid-conversation, so changing it will restart it and rebuild the conversation, which stops 2
running sub-agents. [Switch and send] [Soft folder change and send] [Cancel]". Checking at send
time, not when the folder is picked, avoids a race with subagents the agent starts in between.
The prompt area's folder, context and attachment widgets would also take per-harness facts (e.g.
attachment limits) from that shared code, with one shared component drawing them.

## Terminals, the BottomTray and signing in

- **Design.** `TerminalBackend` (level 1, `src/terminals/`) opens terminals by id.
  `makeRemoteTerminals` connects to `makeTerminalHost` (node-pty, as T3 Code uses) over a
  WebSocket, and `TerminalView` draws a terminal with xterm.js. The host keeps each shell and its
  recent output while no browser is attached. Its messages name the attachment (`open`) they're
  for, so React's quick detach and reattach in StrictMode can't double the replay.
- **Sign-in.** `AgentHarness.signInCommand` (`claude auth login`, `codex login`). The model picker
  offers "Sign in" when the billing is `signedOut` or `metered`; it opens a terminal tab that types
  the command, and the picker checks the billing again whenever it opens.
- Asked whether "Fork conversation" should be interactive in the right panel, and when:
  > Interactive, later commit
- Asked where terminals live (both the BottomTray and right-panel tabs, the tray spanning only the
  chat column):
  > Both, and my thinking was that the terminal would consume only space that the conversation
  > now occupies, not also right-sidebar space
- Asked about lifetime (per conversation, starting in its working folder, kept by the server
  across reloads, vs. global): per conversation.

## Tool results that would fill the context window

- **One choke point.** Every harness runs the chat's tools through `executeToolCall`, which now
  shortens each result with `limitToolResult` (`harnesses/tool-result-limit.ts`): it keeps the
  start (2/3) and end (1/3) of the text, cut at line ends, and the first pictures that fit in half
  the budget, and says in the text what it left out and how to see it (ask for less at a time).
  The shortened text is what the transcript stores and shows, so the conversation still shows what
  the model sees. The API harness preserves `truncated` for the tool card's "Truncated" badge;
  native harnesses rebuild results from SDK events, which do not preserve that flag.
- **Budgets.** A result may take at most 25K tokens, however big the window: a user who enlarges
  the window shouldn't see it fill faster. Claude Code limits its file reads and MCP results to
  25K tokens (Bash output to 30K characters); Codex limits shell and MCP output to 10K tokens.
  That's all Claude Code and Codex get, since they don't tell ARC the window. `makeApiHarness` knows
  it from `AgentRunRequest.maxContext` (the model's `ProviderCapabilities.maxContext`, which
  `TurnRunner` passes, including over the remote protocol): a result may take no more than an
  eighth of a window smaller than 200K tokens, nor more than its share of what is left after room
  for the next response, split among the step's remaining calls. `spawn_agent` reports get the same
  budget. The room kept for the response is `maxTokens` (4096 when unset), but at most half the
  window, so that a `maxTokens` as big as the window can't squeeze every result to nothing.
  Omission notices count toward the result budget; if even the notice cannot fit, it is shortened
  or omitted too, while the API harness still marks the result `truncated`.
- **Estimates.** Tokens are guessed at three characters each (code and JSON run denser than
  prose's four) and 1600 per picture. The context in use is the provider's last reported prompt
  plus output, plus estimates of the messages added since. (Anthropic's `input_tokens` excludes
  cache reads, so this undercounts if prompt caching is ever turned on.)
- **Limits of the guarantee.** Three characters per token and 1600 per picture are estimates,
  not upper bounds. Message framing costs tokens too. Native harnesses control their own built-in
  tools; ARC limits the tools registered by the chat. The fixed cap used without context usage
  cannot ensure that a series of results fits in the remaining window. These limits reduce the
  risk of context overflow but do not guarantee that every provider request fits.
- **Not built:** saving the full output somewhere the agent can page through it (as Claude Code
  does), since not every chat has a workspace.

## Compaction

Claude Code and Codex compact their own conversations. `makeApiHarness` does it for inference APIs
(`harnesses/compaction.ts`):

- **When:** before a request, once the context leaves less room than a response plus an eighth of the
  window (so any one tool result still fits); or after the server says that a request was too long,
  as ARC may not know the window, or misjudge tokens; or when the user sends `/compact`, which every
  harness supports (`AgentRunRequest.compact`).
- **How:** the request for a summary is the last request plus one message, so a server with a prefix
  cache (e.g. Strata's) has little new to read. If it wouldn't fit, long messages are cut in their
  middle, and then the oldest are left out.
- **What stays:** the system prompt, the summary, and the user's latest messages. These come before
  the summary if the agent was already working on them, so that it doesn't start over, and after it
  otherwise. The transcript keeps everything and shows the summary where it was made.
  `getTurnsSinceSummary` rebuilds the same messages from it later.
- **Not used:** Anthropic's compaction on demand (beta). Its advantage over a summary of our own is
  keeping recent turns with their thinking, but we replace the whole history and don't send thinking
  back. OpenAI's needs the Responses API, and its result is encrypted, so the transcript couldn't
  show what the model sees.

## Workspace tools: `run`, `write`, `edit`

The workspace plugins used to offer `read_files` (whole files as JSON, the cheapest call and the
one most likely to flood the context), `write_files`, `list_files` and `run_js`. Now they offer:

- **`run`** runs code; the code goes in an argument named after its language (`js`, `ts`, or one a
  host adds with `runLanguages`, e.g. `py`). JavaScript gets helpers predefined by one JS source
  (`plugins/workspace-helpers.ts`) that runs in both Node and QuickJS over three file operations
  each runtime supplies: `ls`, `lsRec` (skipping `node_modules` and dot-names by default), `read`
  (lines numbered `N<tab>text`, stopping at 32768 chars), `text`, `find` (rg-style, 50 matches),
  `write` and `edit`. Cut output ends with a line starting with ✂ that gives the call to continue;
  file content can't fake it, since content lines start with a line number (or a path). A program
  that is one expression shows its value; statements `return` one or use `console.log`. The client
  puts the helpers in front of the code, so servers' `/run-script` routes didn't change; TypeScript
  is stripped inside the script (`node:module`'s `stripTypeScriptTypes`).
- **Imports (Node).** The code always runs as a real ES module, loaded from a `data:` URL: its
  leading `import`s stay at the top and the rest becomes the body of its default export, an async
  function. (A `Function` body can't see a module's names, and the server writes the script to a
  temp folder, so neither hoisting imports nor running the script as a module would have found the
  project's files.) A resolve hook (`module.registerHooks`, Node 22.15+) resolves the module's
  imports as if it were a file in the working folder, so built-ins, project files (`.ts` too, which
  Node strips) and the project's packages all work, and a missing local `.js` file falls back to
  the `.ts` one, as in TypeScript's NodeNext style. Module code is strict. QuickJS keeps compiling
  a `Function` and refuses `import`.
- **`write {path, content}`** and **`edit {path, old, new, all?}`** take literal text in flat string
  arguments: XML-style tool-call formats (Qwen and DeepSeek on Strataq) send those raw, while
  nested arguments are always JSON-escaped.

The common moves (list, search, read a range, tail) take 9–16 tokens to call, as in a shell, and
users can read them as code. Without a JS runner, a workspace can only write files.

- Asked whether the API should stop a 250K-token tool result: no, OpenAI-style and Anthropic APIs
  reject an oversized prompt but never shorten results; the agent loop must. Asked for a pit of
  success for reading files:
  > We're going to run in environments that don't have shells. And I don't like shells anyway
  > because end users are less likely to understand what the shell commands mean than code. I want
  > ARC to be a small library, but I want agents to minimize token spend.
- On the helper API:
  > rename files => filesIn; if you are thinking that it should scan the folder tree greedily, add
  > args for what to skip (node_modules and dot-folders is an ok default) and whether to recurse at
  > all [...] read should have an arg for total length limit so if there are many long lines it
  > stops reading early; default 32 KB with an unmistakeable cutoff marker

  and later "filesIn => ls, filesInRec => lsRec".
- On the tool name: `run {"js": ...}` (the key names the language) instead of `run_js {"code": ...}`,
  and "if we call it run, ARC should offer a hook for adding non-JS run languages".
