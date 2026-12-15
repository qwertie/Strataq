# agentic-react-chat

This repo holds a modular, stylable, reactive React library for building agentic chat interfaces:
`AgentChat`, `ThreadList`, `MessageList`, `MarkdownView`, `Composer`, `QuestionCard`, `RightPanel`,
`HtmlSidebar`, `FileEditorTab`, `SearchTab`, `ContextMeter`, `SplitPane`, `OverhangSplitPane`,
`Draggable`, `ChatController`, inference provider plugins (OpenAI & Anthropic built in), tool and
workspace plugins (browser QuickJS/IndexedDB sandbox and remote/desktop workspace), output plugins,
adornments, and pluggable storage and translation.

## Architecture & Conventions

- **No CSS imported from JS entry points.** Consumers import `'agentic-react-chat/chat.css'` once so
  Node, SSR, and vitest can load the library without a CSS bundler.
- **Explicit `.js` extensions** on all relative imports (enforced by `tsconfig.build.json` with
  `moduleResolution: "nodenext"`).
- **Pluggable reactivity** via `ReactivityAdapter` + `reactive()` + `Watchable` + `holders`, with
  zero hard state-library dependencies and optional `./legend` and `./mobx` subpaths.
- **CSS-variable theming** via `.arc-*` classes and `--arc-*` variables (`ChatColors & ChatMetrics`),
  plus append-by-default `className` and typed `parts` style overrides.
- **Factory naming:** Prefer `make*` over `create*` (e.g., `makeOpenAIProvider`, `makeQuestionPlugin`).
- **Append-only conversation history** for inference providers to preserve local KV-cache prefix reuse.
- **Annotations & notes stored out-of-band** from LLM message history.
- **The conversation shows what the model sees.** Everything sent to the model appears in the
  transcript (no hidden injected messages), and anything shown that the model can't see (e.g.
  reasoning by an earlier model after a handoff) is marked with the tooltip "This isn't visible to
  the agent".
- **Harnesses:** `ChatController` runs turns through an `AgentHarness` (`makeApiHarness` for
  inference APIs; Claude Code / Codex adapters in `./harness-node`). Design decisions and open
  questions for the harness work are logged in `docs/harness-notes.md`.

## The Programming Process (TPP)

FOLLOW THIS PROCESS for all coding unless asked to "bypass" it or "prototype".

### Planning phase

Gather info as usual. When not asked to plan, do some planning anyway:

- After researching, if the user's request still seems ambiguous/confusing/vague, STOP and ask user
  to clarify.
- Look for multiple ways to fulfill the user's request; if no single approach is clearly best,
  outline options and ask for guidance.
- Write out a plan, including tests to be written, and confirm before major unexpected changes.

### Testing

Do TDD with vitest tests (can skip for cosmetic changes & pure refactors):

- Make helper functions to avoid code duplication or verbose tests.
- Bug fix tests are named `Bug_YYYY_MM_X` or `Regression_YYYY_MM_X`.
- Verify that new tests fail unless already sure.
- Keep `npm test`, `npm run typecheck`, `npm run build`, and `npm run testpack` green.

### Implementation phase

- "When in Rome": mimic existing patterns.
- Reuse shared functions/types (`reactive`, `makePartProps`, `t`, `Watchable`, `holders`).
- Do not make major assumptions without confirmation.

### Second pass

Use a subagent to review each completed series of changes with minimal initial context, checking:
1. Conciseness / DRY / avoiding repetition.
2. Prime and style directives below.
3. Naming accuracy and bugs.
4. Doc comments on exported symbols; delete redundant implementation comments ("when in doubt, delete").

### Debugging

- Run tests and fix problems.
- Prefix temporary debug console logs with `???`.

## Directives

### Prime directives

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

### Commit messages

- Subject line <= 79 chars: `<area>: <action-phrase summary>`.
- Wrap commit body lines at <= 79 characters.
- Describe *the goal* and *the reasons why*, using action phrases.
- When the user's prompt lists the changes to make, start the body from the user's own wording
  (nearly verbatim, recast as changes made, e.g. "should live inside" -> "now lives inside"), and
  add at least one internal symbol or file to each bullet to show what was edited. Write the
  subject line yourself.
- Release commits are the exception: subject `⬤ Version X.Y.Z`, body summarizing what's new.

## Releasing

1. `git pull`, then check that `npm test`, `npm run typecheck`, `npm run build` and
   `npm run testpack` all pass.
2. Bump with `npm version <minor|patch> --no-git-tag-version` (while 0.x: minor for new
   features, patch for fixes only).
3. Commit `package.json` and `package-lock.json` as `⬤ Version X.Y.Z` (see Commit messages).
4. Publish with `npm run safePublish`. npm 2FA uses a security key in the browser, which an
   agent's non-interactive shell can't complete: after testpack passes, ask the user to run
   `npm publish` (and `npm login` first if `npm whoami` fails) in their own terminal.
5. Confirm with `npm view agentic-react-chat dist-tags`, then tag the release commit
   `vX.Y.Z` and push: `git push origin main vX.Y.Z`.
