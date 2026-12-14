# agentic-react-chat

A modular, stylable, reactive React library for building agentic chat interfaces — supporting both
in-browser sandboxed execution (IndexedDB virtual workspace + lazy QuickJS WASM) and desktop/server
workspaces (real folders + real Node.js execution).

## Features

- **Pit-of-success `<AgentChat>` shell** composed from standalone, reusable widgets:
  `ThreadList`, `MessageList`, `MarkdownView`, `Composer`, `FollowupQueue`, `ContextMeter`,
  `QuestionCard`, `ToolCallCard`, `RightPanel`, `HtmlSidebar`, `FileEditorTab`, `SearchTab`,
  `WorkspaceFilesPanel`, `SplitPane`, `OverhangSplitPane`, and `Draggable`.
- **Pluggable inference providers** with **OpenAI** (`makeOpenAIProvider`) and **Anthropic**
  (`makeAnthropicProvider`) built in, preserving strict append-only multi-turn conversation history
  for local KV-cache prefix reuse.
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

## Subpath exports

| Import path | Purpose |
|---|---|
| `agentic-react-chat` | Core controller, UI components, providers, stores, theming, reactivity, i18n |
| `agentic-react-chat/chat.css` | Default greenfield stylesheet (`.arc-*`, `--arc-*`) |
| `agentic-react-chat/web-sandbox` | `makeBrowserWorkspacePlugin` (IndexedDB VFS + lazy QuickJS worker) |
| `agentic-react-chat/legend` | `legendReactivityAdapter` for `@legendapp/state` |
| `agentic-react-chat/mobx` | `mobxReactivityAdapter` for `mobx` + `mobx-react` |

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
