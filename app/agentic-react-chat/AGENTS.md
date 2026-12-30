# agentic-react-chat

This repo holds ARC (short for agentic-react-chat), a modular, stylable, reactive React library for
building agentic chat interfaces:
`AgentChat`, `LeftSidebar`, `ThreadList`, `SettingsToolbar`, `ConversationArea`, `ThreadTranscript`, `BlockList`,
`MarkdownView`, `PromptArea`, `ModelPicker`, `QuestionCard`,
`RightSidebar`, `FreshRightSidebarMenu`, `ChatToolbar`, `BottomTray`, `HtmlSidebar`, `FileEditorTab`,
`SearchTab`, `ContextMeter`, `SplitPane`, `OverhangSplitPane`, `Draggable`, `Toggle`, `InfoTip`,
`Tabs`, `TerminalView`, `PaneGroup`, `ArcViewModel` (with `ThreadViewModel`, `ThreadPanes`),
`LocalEngine` (with `ThreadCatalog`, `ModelCatalog`, `ActiveConversation`, `TurnRunner`), terminals (`makeRemoteTerminals`, `makeTerminalHost`),
inference provider plugins (OpenAI & Anthropic built in), tool and workspace plugins (browser
QuickJS/IndexedDB sandbox and remote/desktop workspace), output plugins, transcript decorators
(e.g. the repeat detector and `makeHousekeepingPlugin`), adornments, and pluggable
storage and translation.

## Architecture & Conventions

- **No CSS imported from JS entry points.** Consumers import `'agentic-react-chat/chat.css'` once so
  Node, SSR, and vitest can load the library without a CSS bundler.
- **Explicit `.js` extensions** on all relative imports (enforced by `tsconfig.build.json` with
  `moduleResolution: "nodenext"`).
- **Built on [Hydral](https://github.com/loycnet/hydral)** (`@loyc/hydral` and its heads, from npm;
  the user's checkout is `D:\hydral`): components render widgets from
  its registries (`c.Div`, `m.Span`, `m.Button`, `e.TextArea`...) so that ARC runs on every head,
  React Native included; HTML elements appear only inside `<c.Html>` (enforced by
  `src/tests/head-neutral.test.ts`). See `docs/hydral-port.md`. Apps insert their own elements
  through slots (`ChatConfig`'s `slots`, `components/slot-names.ts`).
- **Pluggable reactivity** via `ReactivityAdapter` + `reactive()` + `makeReactiveState`/`box` +
  `holders`, with zero hard state-library dependencies and optional `./legend` and `./mobx`
  subpaths. State lives in boxes that `reactive()` components track, so view models never notify
  listeners.
- **CSS-variable theming** via `.arc-*` classes and `--arc-*` variables (`ChatColors & ChatMetrics`),
  plus append-by-default `className` and typed `parts` style overrides.
- **Factory naming:** Prefer `make*` over `create*` (e.g., `makeOpenAIProvider`, `makeQuestionPlugin`).
- **Append-only conversation history** for inference providers to preserve local KV-cache prefix reuse.
- **Annotations & notes stored out-of-band** from LLM message history.
- **The conversation shows what the model sees.** Everything sent to the model appears in the
  transcript (no hidden injected messages), and anything shown that the model can't see (e.g.
  reasoning by an earlier model after a handoff) is marked with the tooltip "This isn't visible to
  the agent".
- **Engine and view model:** an `ArcEngine` keeps the conversations and runs their agents; an
  `ArcViewModel` holds what one viewer sees (navigation, panes, unsent prompts). They meet only through
  the `ArcEngine` interface, whose data can cross a socket.
- **Harnesses:** `LocalEngine`'s `TurnRunner` runs turns through an `AgentHarness` (`makeApiHarness` for
  inference APIs; Claude Code / Codex adapters in `./backend`). Design decisions and open
  questions for the harness work are logged in `docs/harness-notes.md`.

## Code levels

Code is split into four levels, from general to specific. Lower levels never import higher ones:

1. **General-purpose** code that knows nothing about chat: `reactivity.ts`, `selection.ts`,
   `words.ts`, `adapters/`, `layout/`, `widgets/`, `styles.ts`, `translation*.ts`, `socket.ts`, `rpc.ts`,
   `folder-ref.ts`, `terminals/`, `harnesses/async-queue.ts`, `providers/sse.ts`.
2. **Chat foundations** that any chat app could use: `types.ts`, `theme.ts`, `config.tsx`,
   `store/`, `providers/`, `harnesses/` (the API harness).
3. **Modules**: special-purpose but designed to be combined freely: `core/`, `plugins/`,
   `output/`, `backend/`, and the components except those below.
4. **Assembled UI**: `AgentChat` and the screens only it shows (e.g. `SettingsView`), plus the
   homepage in `site/` and the demo app in `demo/`. Modularity is optional here.

Design new code for the lowest level it can reasonably go in, and consider splitting a feature
across levels: e.g. `ArcViewModel` (3) supports conversation types, while the Settings
conversation exists only in `AgentChat` (4). This makes code more reusable, keeps lower levels
easy to understand, and makes higher levels simpler. Brand-new code may start higher than it
needs to if you're unsure how to generalize it; then add a comment like
`// TODO: generalize this and move it to layout/`.

## The Programming Process (TPP)

Follow the skill `the-programming-process`
([SKILL.md](.agents/skills/the-programming-process/SKILL.md)) on every task that writes code,
unless asked to "bypass" it or to "prototype". It covers planning, tests, the second pass (another
agent reviews the code; `SKILL.second-pass.md` tells it how) and commit messages
(`SKILL.commit-messages.md`). By default, commit after completing a feature or bug fix, and offer
to push it. If your tool does not list the skill, find it with a Grep for `^description:` in
`.agents/skills`.

## The demo app: backend and frontend

`demo/` is an app for showcasing, testing and debugging the library (level 4), started with
`demo/Run-demo.cmd` or `demo/Run-demo.sh`. It has two sides that meet only over HTTP and
WebSocket:

- **`demo/server/`** (Node; `tsx` runs it from source): the library's `makeBackend`, which runs the
  agents (Claude Code, Codex and inference APIs) and keeps conversations in `demo/data/`, plus the
  demo's settings; it also serves the page with Vite's dev middleware.
- **`demo/web/`** (browser): the page, an `AgentChat` on a `RemoteEngine` (`connectEngine`).

Neither side imports the other: shared message shapes come from the library (e.g.
`core/engine-protocol.ts`) or from `demo/shared/`, which holds only types and constants.
Keep backend modules free of demo-specific state (take options instead) so that other servers,
such as Strataq's, can reuse them. Put anything that any app could use in the library instead,
at the lowest level that fits.

## Directives

### Prime directives

- Goals: succinct, elegant code that stays small when compiled or minified, uses system resources
  efficiently at run time, communicates intent clearly, is flexible and extensible, and above all is
  convenient for developers to use. When you see a more well-rounded solution, suggest it. Assume
  until version 1.0.0 that this project has no users: anything may change to serve these goals, and
  no back-compat code is needed.
- Concise, elegant, reusable and reused code are crucial. Follow generalized DRY; factor repeated
  patterns cleanly. Do not add large ancillary code blocks for special cases without approval.
- Care about Separation of Concerns and Information Hiding.
- Keep diffs clean and focused.
- NEVER USE `as any`. DO NOT USE `: any`. AVOID `as unknown as`.

### Style directives

- Put high-level code first and callers before callees (helper functions at bottom).
  - Put nested functions at the bottom of the outer function or block.
- Renaming something? If the file has that name, rename it too.
- Wrap code before column 120 and comments before column 100.
- Naming:
  - Use verb phrases for functions (`findFoo()`, not `fooLookup()`), and `make*` for factories.
  - Affixes: `xIfY()`, `tryX()`, `maybeX()`, `xCore()`.
  - Use `is`/`are`/`get` prefix on getters; React components and fast property-like queries can use nouns.
  - Indicate whether transforms are in-place (`reverse()` vs `getReversed()`).
- Avoid one-liner loops/flow: spread `if (x) continue` and `for (const x of list) write(x)` over two lines.
- Prefer nesting over early exit where clear.

### Other

- Prefix temporary debug console logs with `???`.
- Unless you're on a dedicated worktree, other agents may be working in the same tree, so prefer
  not to stash, and never switch branches unless the user asks.

## Releasing

1. `git pull`, then check that `npm test`, `npm run typecheck`, `npm run build` and
   `npm run testpack` all pass.
2. Bump with `npm version <minor|patch> --no-git-tag-version` (while 0.x: minor for new
   features, patch for fixes only).
3. Commit `package.json` and `package-lock.json` as `⬤ Version X.Y.Z` (see the TPP skill's
   `SKILL.commit-messages.md`).
4. Publish with `npm run safePublish`. npm 2FA uses a security key in the browser, which an
   agent's non-interactive shell can't complete: after testpack passes, ask the user to run
   `npm publish` (and `npm login` first if `npm whoami` fails) in their own terminal.
5. Confirm with `npm view agentic-react-chat dist-tags`, then tag the release commit
   `vX.Y.Z` and push: `git push origin main vX.Y.Z`.
