# agentic-react-chat

A modular, stylable, reactive React library for building agentic chat interfaces — supporting both
in-browser sandboxed execution (IndexedDB virtual workspace + lazy QuickJS WASM) and desktop/server
workspaces (real folders + real Node.js execution).

**[Home page and live demo](https://qwertie.github.io/agentic-react-chat/)**: chat with a small
model that runs entirely in your browser.

![agentic-react-chat with a conversation list, a chat and an HTML preview](docs/images/chat-screenshot.png)

## Features

- **Pit-of-success `<AgentChat>` shell** composed from standalone, reusable widgets:
  `LeftSidebar` (`ThreadList` and `SettingsToolbar`), `ConversationArea`, `ThreadTranscript` (a
  `BlockList`), `MarkdownView`, `PromptArea`, `FollowupQueue`,
  `ContextMeter`, `QuestionCard`, `ToolCallCard`, `RightSidebar`, `HtmlSidebar`, `FileEditorTab`,
  `SearchTab`, `WorkspaceFilesPanel`, `SplitPane`, `OverhangSplitPane`, and `Draggable`.
- **Pluggable inference providers** with **OpenAI** (`makeOpenAIProvider`) and **Anthropic**
  (`makeAnthropicProvider`) built in, preserving strict append-only multi-turn conversation history
  for local KV-cache prefix reuse.
- **Replaceable engine and view models:** a `LocalEngine` keeps the conversations and runs their
  agents, with a `SettingsStore` (whose `SettingsStorage` is pluggable), `ModelCatalog`,
  `ThreadCatalog` and `TurnRunner`, and an `ActiveConversation` per conversation whose agent is at
  work. An `ArcViewModel` shows them, with a `ThreadViewModel` per conversation in use (transcript
  window, unsent prompt, annotations, panes). Each part can be subclassed or replaced through `ArcViewModelOptions.make`, and `hooks` follow
  conversations as they progress. State lives in reactive boxes (`makeReactiveState`), so
  components re-render without listeners.
- **Unlimited panes:** each conversation's `ThreadPanes` holds panes of any kind (files, HTML
  previews, terminals, subagents, or your own via `AgentChat.paneKinds`) in any placement;
  `AgentChat` shows `'right'` and `'bottom'`, and `PaneGroup` shows any placement anywhere.
- **Resumable conversations:** follow-ups and unsent prompts are stored with the conversation, so
  they survive Stop and restarts, and a run cut off by closing the app can be resumed.
- **Pluggable agent harnesses:** `LocalEngine` runs turns through `AgentHarness`es;
  `makeApiHarness(provider)` (used when you pass `provider`) runs the tool loop for an inference
  API, and other harnesses can run their own loop and tools. Pass several `harnesses` to let the
  user switch between them (and their models) mid-conversation. Subagents (Claude Code's, Codex's, or
  the API harness's `spawn_agent` with `makeApiHarness(provider, { subagents: true })`) appear under
  the tool call that started them, each with its own Stop button.
- **Pluggable tool & workspace modes:**
  - **Token-thrifty file tools:** workspaces give the agent three tools: `run`, which runs code
    with predefined helpers (`ls`, `lsRec`, `read`, `text`, `find`, `write`, `edit`) whose output
    is small by default and ends with a ✂ line saying how to see more, plus `write` and `edit` for
    literal file content. A host can add more `run` languages (e.g. `py`) with `runLanguages`.
  - **Web mode (`agentic-react-chat/web-sandbox`):** `makeBrowserWorkspacePlugin` gives IndexedDB
    file storage (upload/download outside LLM context + storage quota estimate) and runs `run`'s
    JavaScript in a lazy-loaded QuickJS WASM sandbox (`fs`, `fetchProxy`, timeout).
  - **App/server mode:** `makeRemoteWorkspacePlugin` wires the same tools to a backend server (which
    runs `run`'s JavaScript or TypeScript in Node) and adds a per-thread working-folder combo box +
    OS folder picker + file context actions.
  - **Interactive questions:** `makeQuestionPlugin` adds `ask_user` with timeouts and non-blocking
    `async: true` mode so the agent can keep working while awaiting an answer.
  - **HTML preview & MCP bridge:** `makeHtmlPreviewPlugin` (`display_html` + `display_inline_html`)
    and `makeMcpToolPlugin`.
- **Follow-ups while the agent works:** messages sent mid-run wait in a `FollowupQueue` pinned
  above the prompt area, each with Edit, Send soon and Interrupt. Queued ones go together when the
  agent stops; Send soon ones go after the current tool results, or mid-response at a finished
  thought or newline once the response is 10 s old (`followupDelayMs`, `isFollowupPoint`); the
  Followup behavior setting (`followupMode`) picks what Send does while the agent works.
- **Two-part system prompt:** Library native tool/callout guidance + user prompt (blank by default),
  both customizable.
- **Fast streaming Markdown AST (`marked`):** Sealed paragraphs render once inside `React.memo`;
  only the trailing block is re-lexed and re-rendered as Markdown, every 500 ms by default and
  right after each newline, while newer text fades in as plain text every 100 ms
  (`streamRenderIntervalMs`, `streamSpanIntervalMs`). Pluggable renderers for
  parsed Markdown tables, headings, code, clickable file/symbol links, and built-in callouts
  (`> [!TIP]`, `> [!WARNING]`, `<details>`). For sortable, resizable tables, pass
  `markdownRenderers={{ table: t => <MarkdownTable table={t} /> }}` and also import
  `'datatable-tree/datatable.css'`.
- **Adornments & post-processing:** 55 px left margin with wrapping hidden-context token bars and
  translucent hover controls (collapse to single ellipsis line, shrink/normal/large text, highlight
  swatches), right-margin notes-to-self (`⛛` -> `✓`), and whole-thread repeated-phrase detection.
- **Focus-aware `OverhangSplitPane`:** Middle chat and right tabbed panel each keep a preferred
  quasi-minimum width, overhanging on narrow windows and surfacing on click without resizing.
- **Any Hydral head:** components render Hydral widgets (`c.Div`, `m.Button`, `e.TextArea`...)
  rather than HTML elements, and HTML-only features (iframes, terminals, floats) sit in `c.Html`
  with fallbacks for other heads. Slots (`ChatConfig`'s `slots`, `<Slot>`) let apps insert their
  own elements in about two dozen places, in `AgentChat` or in views assembled from its parts.
- **Pluggable reactivity, theming, storage, tab bars, and translation:** Works with plain React,
  Legend-State (`agentic-react-chat/legend`), or MobX (`agentic-react-chat/mobx`), through
  Hydral's reactivity adapter (`setReactivityAdapter`); CSS-variable
  themes (`lightTheme`, `darkTheme`, `autoTheme`); windowed `ThreadStore` with search and rewind;
  `t()` asks the translators you install with `setTranslators()` (any translation system, such as
  Strataq's `t` or `makeTranslator()` over a `TranslationMap`; shared with Hydral), and `setLanguage()` tells plugins
  the user's language.

## Quick start

ARC renders through the widgets of [Hydral](https://github.com/loycnet/hydral), so that it can
run on any of its heads (HTML in browsers, React Native, a text terminal...): install a head once at
startup with `initUi`. ARC installs Hydral's `simpleReactivityAdapter` unless the app installs another
adapter, such as MobX's.

```tsx
import 'agentic-react-chat/chat.css';
import { initUi } from '@loyc/hydral/react';
import { htmlHead } from '@loyc/hydral-html';
import {
    AgentChat, autoTheme, makeOpenAIProvider, makeQuestionPlugin, makeHtmlPreviewPlugin,
} from 'agentic-react-chat';
import { makeBrowserWorkspacePlugin } from 'agentic-react-chat/web-sandbox';

const provider = makeOpenAIProvider({
    baseUrl: 'http://127.0.0.1:8080/v1',
    model: 'my-model',
    // Optional: models offered in the PromptArea's model picker, or 'fetch' to ask the server
    models: ['my-model', { id: 'my-big-model', name: 'Big', efforts: ['low', 'high'] }],
});

initUi({ heads: htmlHead });

export function App() {
    return (
        <AgentChat
            provider={provider}
            theme={autoTheme}
            plugins={[
                makeBrowserWorkspacePlugin({ fetchProxy: '/api/fetch' }),
                makeQuestionPlugin(),
                makeHtmlPreviewPlugin(),
            ]}
        />
    );
}
```

### React Native and terminals

React Native can't read `chat.css`, so on `@loyc/hydral-native`'s head, install
`makeChatStyleSheet()`, the same layout and colors in Hydral's style language, as a theme:

```tsx
import { initUi, installTheme } from '@loyc/hydral/react';
import { nativeHead } from '@loyc/hydral-native';
import { AgentChat, darkTheme, makeChatStyleSheet } from 'agentic-react-chat';

initUi({ heads: nativeHead });
installTheme(makeChatStyleSheet(darkTheme)); // lightTheme by default

export function App() {
    return <AgentChat provider={provider} />;
}
```

For a terminal, use `tuiHead` from `@loyc/hydral-tui` in the same way, with
`makeChatStyleSheet(darkTheme, { isTerminal: true })`. The terminal head draws SVG with terminal
characters; for icons made of text instead, use `<ChatConfig icons={textIcons}>`.

Pass `lightTheme`, `darkTheme` or your own `ChatTheme`, not `autoTheme`, whose `light-dark()` colors
need CSS. HTML-only features (previews in iframes, terminals, text selection notes) show fallbacks,
margin notes go under their paragraph, a tap stands in for hovering (e.g. to show a block's
buttons), and a long press opens the thread list's context menu.

Custom themes on native and terminal heads can use # codes, `rgb()` and `hsl()`. To use named CSS
colors other than `black`, `white` and `transparent`, import `'@loyc/hydral/css/namedColors'` once.

## A backend for conversations and agents

By default the page itself runs the agents and keeps the conversations, so closing it stops them.
Instead, a backend can do both: `makeBackend` (Node) keeps conversations in a folder and runs their
agents, and any number of pages and devices can connect to it with `connectEngine`, follow the same
conversations and reconnect after losing the connection.

`agentic-react-chat/backend` also wraps the Claude Code and Codex agents, which must be installed
and signed in on the backend's machine. Claude Code needs the optional peer dependencies
`@anthropic-ai/claude-agent-sdk` and `@modelcontextprotocol/sdk`; Codex needs only the `codex` CLI.
Both go on with their own sessions after the backend restarts.

```ts
// Node server (here with the `ws` package)
import { WebSocketServer } from 'ws';
import { makeQuestionPlugin } from 'agentic-react-chat';
import { makeBackend, makeClaudeCodeHarness, makeCodexHarness } from 'agentic-react-chat/backend';

const backend = makeBackend({
    dataDir: './data',
    defaultFolder: '/my/project',
    harnesses: [makeClaudeCodeHarness(), makeCodexHarness()],
    plugins: [makeQuestionPlugin()],
});
new WebSocketServer({ host: '127.0.0.1', port: 8787 }).on('connection', socket => backend.serve(socket));
```

```tsx
// Browser
const engine = await connectEngine({ url: 'ws://127.0.0.1:8787' });
// The agents have their plugins on the server; the page's show what those did
const plugins = [makeRemoteWorkspacePlugin({ transport: engine.workspace }), makeQuestionPlugin()];
<AgentChat engine={engine} plugins={plugins} terminals={engine.terminals} />;
```

A device can use the backend once it is paired: settings (Machines) show a code on a device that
already can, or call `backend.makePairingCode()`. On the new device, `pairDevice({ url }, code, name)`
gets a token to save and pass to `connectEngine({ url, token })`. To skip this for your app's own page
on the same computer, use `backend.serve(socket, { isTrusted: true })`, after checking the request's
address, `Host` and `Origin` (see `isFromLocalPage` in `demo/server/demo-server.ts`).

> [!WARNING]
> A paired or trusted device can run any command on the backend's machine. Codes and tokens cross the
> network as they are, so use `wss://` or a private network such as a VPN beyond your own computer.

### Several machines

Backends can use each other. After you add a machine in the settings (or with `backend.machines.add`),

- a working folder can be on it: type it as `C:\project @ Desktop`. Agents can also open folders there
  themselves (`openFolder`), run code in them, and copy files between the machines (`copy`) without
  passing them through the model's context;
- `engine.connectMachine(name)` connects a page to its backend through this one;
- it can keep copies of this machine's conversations, which can be continued on either.

To free disk space, you can delete the `work.*.gz` files (tool output and reasoning) in the folders
of old conversations; the conversations still work, and the agent is told what it lost.

The model picker shows how the chosen harness is billed (`AgentHarness.getBilling`): a
subscription such as Claude Max, an API key, or free local inference. `requireSubscription: true`
makes the Claude Code and Codex harnesses refuse to bill an API key.

## Terminals

Give `AgentChat` a `terminals` backend, and the user can open a terminal below the conversation
(the BottomTray) or in a right-panel tab; the model picker then also offers to sign in to Claude
Code or Codex in one. The page shows them with xterm.js (the optional peer dependencies
`@xterm/xterm` and `@xterm/addon-fit`; import `'@xterm/xterm/css/xterm.css'` too), and a backend runs
their shells with the optional peer dependency `node-pty`. Without a backend, serve
`makeTerminalHost` from a Node server and use `makeRemoteTerminals({ url })`.

## Subpath exports

| Import path | Purpose |
|---|---|
| `agentic-react-chat` | Core view models, UI components, providers, stores, theming, reactivity, i18n |
| `agentic-react-chat/chat.css` | Default greenfield stylesheet (`.arc-*`, `--arc-*`) |
| `agentic-react-chat/web-sandbox` | `makeBrowserWorkspacePlugin` (IndexedDB VFS + lazy QuickJS worker) |
| `agentic-react-chat/legend` | `legendReactivityAdapter` for `@legendapp/state` |
| `agentic-react-chat/mobx` | `mobxReactivityAdapter` for `mobx` + `mobx-react-lite` |
| `agentic-react-chat/backend` | Node only: `makeBackend`, Claude Code and Codex harnesses, `makeTerminalHost`, `makeFileStore` |

## Developing

```bash
npm install
npm test
npm run typecheck
npm run build
npm run testpack
```

The homepage and live demo live in `site/` (Vite; deployed to GitHub Pages by
`.github/workflows/pages.yml`). It imports the library from `src/`, so install both:

```bash
npm install && cd site && npm install && npm run dev
```

For trying the library with Claude Code, Codex or your own model on your computer, run the demo
app with `demo/Run-demo.cmd` (Windows) or `demo/Run-demo.sh`: a small Node server that hosts the
agents and keeps conversations in files, and a page that live-reloads as you change `src/`. See
[demo/README.md](demo/README.md).
