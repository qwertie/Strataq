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
- **Abort reasons reach the agent.** `ChatController` aborts runs with `Error` reasons ("the user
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

## Claude Code and Codex adapters, browser-to-Node link

- **Layout.** `agentic-react-chat/harness-node` (Node only) has `makeClaudeCodeHarness`,
  `makeCodexHarness` and `makeHarnessHost`. The browser side, `makeRemoteHarnesses`, is in the
  main package. They speak JSON messages over **one WebSocket** (`harnesses/remote-protocol.ts`).
  The library depends on no WebSocket package: the host takes any socket with `send`, `close` and
  `addEventListener` (browser `WebSocket` and the `ws` package's both qualify), so the app picks
  its server and does authentication. The README warns that `serve` does no authentication.
- **Optional peers:** `@anthropic-ai/claude-agent-sdk` and `@modelcontextprotocol/sdk`, both
  imported lazily, so `harness-node` loads without them (Codex needs no package).
- **Tools stay in the browser.** The host turns the chat's tool specs into proxy tools that ask
  the browser to run the real `ToolDefinition` with the real run context, and forwards `askUser`
  the same way. Claude Code gets them as an in-process MCP server (`arc`, raw JSON Schema via
  `McpServer.server.setRequestHandler`, no zod); Codex gets them as `dynamicTools` (needs
  `experimentalApi`). The chat's own tools are allowed in `canUseTool` without asking (using
  `allowedTools` made the SDK warn that it shadows `canUseTool`).
- **Sessions.** Claude Code: one long-lived `query()` process per conversation in streaming-input
  mode, so later messages reuse it; model changes use `setModel`, effort changes use
  `applyFlagSettings`. Codex: one `codex app-server` process per harness, one Codex thread per
  conversation; model and effort go on each `turn/start`. Host sessions outlive a browser
  connection, so a reloaded page continues them (in-memory only: a host restart starts over).
- **Catching up (`planHarnessInput`).** Each session remembers the turn ids it has seen. If they
  are a prefix of the history, it sends only the new user messages, preceded by a plain-text
  transcript of any turns another harness did in between. Otherwise (first run, rewind, retry,
  changed working folder) it starts a new session and sends the whole transcript. No resume
  state is persisted (e.g. Claude session ids), since the history can always reseed a session.
- **Permission prompts** use `askUser` with `source: 'harness'` and `detail` (the command);
  `QuestionCard` draws them with a dashed warning border and a "Permission" badge. Options:
  Allow / Allow for this session / Deny; typing a reply denies with that reason (Claude Code
  passes the reason to the model; Codex's decline has no reason field).
- **Steps.** Both adapters report `step_end` only when no tool is running, so Send soon never cuts
  a parallel tool short. Tools still running when a turn ends get a `Not run: <reason>` result.
- **Subagent messages** (Claude Code messages with `parent_tool_use_id`) are skipped until subagent support lands.
- **Smoke tests** (2026-12-14, real CLIs): Claude Code 0.3.346 SDK with `haiku` and Codex
  0.177.3 with `gpt-6-luna` both listed models, called the chat's `probe` tool, ran their own
  tools (Bash) and continued the session for a second message.
- **Open:** title generation skips Claude Code/Codex (no `generateText`; the controller uses
  another harness that has one, or none). Codex's process isn't stopped by `host.close()`.
  `item/tool/requestUserInput`, MCP elicitations and Codex's `turn/steer` are not handled.
  Codex "decline" vs "cancel" semantics are unverified. Strataq's server would need to host the
  harnesses to use them.

## Subagents

- **Events.** Every `AgentEvent` may carry `agentId`; `agent_start` (with `parentToolCallId`,
  `name`, `model`) and `agent_end` (`done`/`stopped`/`failed`) bracket a subagent. The controller
  nests a subagent's events into `ToolCallRecord.agent` (a `SubagentRecord` holding its own
  `ChatTurn`) of the call that started it, so the main history stays as it was: the main agent
  sees only the call's result (the report). The UI draws the nested turn under the tool card,
  with a tooltip saying only the report reaches the agent.
- **Stopping.** `AgentSession.stopAgent(agentId)` stops one subagent (Stop button on its view).
  The composer's Stop asks "Also stop N running subagent(s)?" first when any run. **Interrupt**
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
- **Codex:** not done. Its subagents are separate Codex threads (`collabAgentToolCall`,
  `subAgentActivity`) whose notifications would need routing to the parent turn.

## Fixes from the second review (Codex GPT-6.1 Sol, high)

- The host routes a session's tool calls to the browser of its **current** run (they were bound
  to the run that opened the session), refuses a second run of a conversation that is running,
  numbers browser calls uniquely across connections, and closes a connection that sends a
  malformed or unknown message instead of throwing.
- The browser sends replies (tool results, answers, aborts) only over the connection that
  carried the run, so an old "Allow" can't answer a newer permission request after a
  reconnect; a run whose signal is already aborted doesn't start.
- Claude Code and Codex replan from the whole history whenever they start a new process or
  thread (the working folder changed, or Codex restarted), and a Claude Code query that failed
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
  with "Ended without a result." The composer's Stop confirmation resets when the conversation
  changes or the run ends.
