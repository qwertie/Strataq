# agentic-react-chat

A modular, stylable, reactive React library for building agentic chat interfaces — supporting both
in-browser sandboxed execution (IndexedDB virtual workspace + lazy QuickJS WASM) and desktop/server
workspaces (real folders + real Node.js execution).

**[Home page and live demo](https://qwertie.github.io/agentic-react-chat/)**: chat with a small
model that runs entirely in your browser.

![agentic-react-chat with a conversation list, a chat and an HTML preview](docs/images/chat-screenshot.png)

## Features

- **Pit-of-success `<AgentChat>` shell** composed from standalone, reusable widgets:
  `ThreadList`, `ThreadTranscript` (a `BlockList`), `MarkdownView`, `Composer`, `FollowupQueue`,
  `ContextMeter`, `QuestionCard`, `ToolCallCard`, `RightPanel`, `HtmlSidebar`, `FileEditorTab`,
  `SearchTab`, `WorkspaceFilesPanel`, `SplitPane`, `OverhangSplitPane`, and `Draggable`.
- **Pluggable inference providers** with **OpenAI** (`makeOpenAIProvider`) and **Anthropic**
  (`makeAnthropicProvider`) built in, preserving strict append-only multi-turn conversation history
  for local KV-cache prefix reuse.
- **Replaceable view models:** `ArcViewModel` holds the app's parts: `SettingsStore` (with a
  pluggable `SettingsStorage`), `ModelCatalog`, `ConversationCatalog` and `TurnRunner`, a
  `ThreadViewModel` per conversation in use (transcript window, unsent prompt, annotations, panes,
  model and folder) and an `ActiveConversation` per conversation whose agent is at work. Each part
  can be subclassed or replaced through `ArcViewModelOptions.make`, and `hooks` follow
  conversations as they progress. State lives in reactive boxes (`makeReactiveState`), so
  components re-render without listeners.
- **Unlimited panes:** each conversation's `ThreadPanes` holds panes of any kind (files, HTML
  previews, terminals, subagents, or your own via `AgentChat.paneKinds`) in any placement;
  `AgentChat` shows `'right'` and `'bottom'`, and `PaneGroup` shows any placement anywhere.
- **Resumable conversations:** follow-ups and unsent prompts are stored with the conversation, so
  they survive Stop and restarts, and a run cut off by closing the app can be resumed.
- **Pluggable agent harnesses:** `ArcViewModel` runs turns through `AgentHarness`es;
  `makeApiHarness(provider)` (used when you pass `provider`) runs the tool loop for an inference
  API, and other harnesses can run their own loop and tools. Pass several `harnesses` to let the
  user switch between them (and their models) mid-conversation. Subagents (Claude Code's, Codex's, or
  the API harness's `spawn_agent` with `makeApiHarness(provider, { subagents: true })`) appear under
  the tool call that started them, each with its own Stop button.
- **Pluggable tool & workspace modes:**
  - **Web mode (`agentic-react-chat/web-sandbox`):** `makeBrowserWorkspacePlugin` gives IndexedDB
    file storage (upload/download outside LLM context + storage quota estimate), multi-file
    `read_files`/`write_files`, and a lazy-loaded QuickJS WASM sandbox (`fs`, `fetchProxy`, timeout).
  - **App/server mode:** `makeRemoteWorkspacePlugin` wires the same tools to a backend server and
    adds a per-thread working-folder combo box + OS folder picker + file context actions.
  - **Interactive questions:** `makeQuestionPlugin` adds `ask_user` with timeouts and non-blocking
    `async: true` mode so the agent can keep working while awaiting an answer.
  - **HTML preview & MCP bridge:** `makeHtmlPreviewPlugin` (`display_html` + `display_inline_html`)
    and `makeMcpToolPlugin`.
- **Follow-ups while the agent works:** messages sent mid-run wait in a `FollowupQueue` pinned
  above the composer, each with Edit, Send soon and Interrupt. Queued ones go together when the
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
- **Pluggable reactivity, theming, storage, tab bars, and translation:** Works with plain React,
  Legend-State (`agentic-react-chat/legend`), or MobX (`agentic-react-chat/mobx`); CSS-variable
  themes (`lightTheme`, `darkTheme`, `autoTheme`); windowed `ThreadStore` with search and rewind;
  Strataq-compatible `t()` / `setTranslator()`.

## Quick start

```tsx
import 'agentic-react-chat/chat.css';
import {
    AgentChat, autoTheme, makeOpenAIProvider, makeQuestionPlugin, makeHtmlPreviewPlugin,
} from 'agentic-react-chat';
import { makeBrowserWorkspacePlugin } from 'agentic-react-chat/web-sandbox';

const provider = makeOpenAIProvider({
    baseUrl: 'http://127.0.0.1:8080/v1',
    model: 'my-model',
    // Optional: models offered in the Composer's model picker, or 'fetch' to ask the server
    models: ['my-model', { id: 'my-big-model', name: 'Big', efforts: ['low', 'high'] }],
});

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

## Claude Code and Codex

`agentic-react-chat/harness-node` wraps the Claude Code and Codex agents (which must be installed
and signed in on the server) as harnesses that run on a Node server, while the chat and its tools
stay in the browser. Claude Code needs the optional peer dependencies
`@anthropic-ai/claude-agent-sdk` and `@modelcontextprotocol/sdk`; Codex needs only the `codex` CLI.

```ts
// Node server (here with the `ws` package)
import { WebSocketServer } from 'ws';
import { makeClaudeCodeHarness, makeCodexHarness, makeHarnessHost } from 'agentic-react-chat/harness-node';

const host = makeHarnessHost([makeClaudeCodeHarness(), makeCodexHarness()]);
new WebSocketServer({ host: '127.0.0.1', port: 8787 }).on('connection', socket => host.serve(socket));
```

```tsx
// Browser
const harnesses = makeRemoteHarnesses({
    url: 'ws://127.0.0.1:8787',
    harnesses: [{ id: 'claude-code', name: 'Claude Code' }, { id: 'codex', name: 'Codex' }],
});
<AgentChat provider={provider} harnesses={harnesses} />;
```

> [!WARNING]
> A harness host runs agents that can execute commands on its machine, and `serve` does no
> authentication. Listen only on localhost, or check a token or the `Origin` header before passing
> a connection to `serve`.

The model picker shows how the chosen harness is billed (`AgentHarness.getBilling`): a
subscription such as Claude Max, an API key, or free local inference. `requireSubscription: true`
makes the Claude Code and Codex harnesses refuse to bill an API key.

## Terminals

Give `AgentChat` a `terminals` backend, and the user can open a terminal below the conversation
(the BottomTray) or in a right-panel tab; the model picker then also offers to sign in to Claude
Code or Codex in one. `makeTerminalHost` runs shells on a Node server (with the optional peer
dependency `node-pty`), and the page shows them with xterm.js (the optional peer dependencies
`@xterm/xterm` and `@xterm/addon-fit`):

```ts
// Node server: same as the harness host, and with the same warning
const terminals = makeTerminalHost({ cwd: '/my/project' });
new WebSocketServer({ host: '127.0.0.1', port: 8788 }).on('connection', socket => terminals.serve(socket));
```

```tsx
// Browser
import '@xterm/xterm/css/xterm.css';
<AgentChat harnesses={harnesses} terminals={makeRemoteTerminals({ url: 'ws://127.0.0.1:8788' })} />;
```

## Storing conversations on a server

Conversations are kept in the browser's IndexedDB by default. To keep them on a server instead,
give `AgentChat` a `makeRemoteStore`, and serve its requests from any `ThreadStore` on the server,
such as `makeFileStore`, which keeps one folder of JSON files per conversation:

```ts
// Node server (here with Express)
import { makeFileStore } from 'agentic-react-chat/harness-node';
import { serveThreadStore } from 'agentic-react-chat';

const store = makeFileStore('./conversations');
app.post('/store', express.json({ limit: '50mb' }), async (req, res) => {
    try {
        res.json(await serveThreadStore(store, req.body));
    } catch (error) {
        res.status(400).send(String(error));
    }
});
```

```tsx
// Browser
<AgentChat provider={provider} store={makeRemoteStore({ url: 'http://127.0.0.1:8787/store' })} />;
```

`serveThreadStore` does no authentication either: check a token before calling it.

## Subpath exports

| Import path | Purpose |
|---|---|
| `agentic-react-chat` | Core view models, UI components, providers, stores, theming, reactivity, i18n |
| `agentic-react-chat/chat.css` | Default greenfield stylesheet (`.arc-*`, `--arc-*`) |
| `agentic-react-chat/web-sandbox` | `makeBrowserWorkspacePlugin` (IndexedDB VFS + lazy QuickJS worker) |
| `agentic-react-chat/legend` | `legendReactivityAdapter` for `@legendapp/state` |
| `agentic-react-chat/mobx` | `mobxReactivityAdapter` for `mobx` + `mobx-react` |
| `agentic-react-chat/harness-node` | Node only: Claude Code and Codex harnesses, `makeHarnessHost`, `makeTerminalHost`, `makeFileStore` |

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
