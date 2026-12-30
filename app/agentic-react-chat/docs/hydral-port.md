# Moving ARC onto Hydral

ARC renders through the widget registries of `@loyc/hydral/react` (`e` editors, `c` containers, `m`
misc, `s` SVG), so that it runs on every Hydral head: `@loyc/hydral-html` in browsers,
`@loyc/hydral-native` in React Native, `@loyc/hydral-tui` in terminals, and others. Apps call
`initUi({ heads: htmlHead })` (from `@loyc/hydral/react` and `@loyc/hydral-html`) once at startup; the tests do it in `src/tests/setup.ts`.

ARC depends on `@loyc/hydral` and `@loyc/hydral-html`. The other heads are devDependencies: the homepage's
demo (`site/`) shows ARC on all of them, and `src/tests/native/` and `src/tests/terminal/` test it on
`@loyc/hydral-native` and `@loyc/hydral-tui`. The demos resolve them from the root's `node_modules`, so
that there is one copy of `@loyc/hydral`, whose registries are global. Hydral's user guides are in
`manual/docs/guides/`, especially `head-neutral.md` and `styling.md`; design notes are in `docs/design/`
(<https://github.com/loycnet/hydral>, or `D:\hydral`).

## Rules for components

- **No HTML elements outside `<c.Html>`.** `src/tests/head-neutral.test.ts` enforces it: it lists
  the files not yet converted (`NOT_YET_HEAD_NEUTRAL`); remove a file from the list once it passes.
  - `<div>` → `<c.Div>` (keeps CSS in control of layout; `c.FlexRow`/`c.FlexCol` only where their
    default `gap: 8` and centered rows are wanted), `<span>`, `<b>`, `<code>` → `<m.Span>` (with
    `class="b"` etc.; see `spanTagSheet` in Hydral's `@loyc/hydral/src/react/text.ts`), `<button>` →
    `<m.Button>`, inputs → `e.TextBox`/`e.TextArea`/`e.CheckBox`/`e.Select`... with holders
    (`useHeldState`, `holdValue`, or a `{ get, set }` object).
  - SVG: `m.Svg` with `s.Path`, `s.Line`, `s.Rect`... instead of `<svg>`, `<path>`.
  - Prefer Hydral's widgets over ARC's own where they do the same job: `c.SplitPane`,
    `m.Draggable`, `c.Tabs`/`m.TabStrip`, `m.InfoTip`, `e.Switch`, `c.Popup`, `m.Menu`,
    `m.MenuButton`, `m.ContextMenu`, `c.Modal`, `c.Scroller`, `c.Expander`, `e.ListBox`. Keep
    ARC's exported component names and props working (e.g. as thin wrappers), since apps use them.
  - Keep ARC's class names (`className="arc-..."`), so that `chat.css` keeps styling the HTML head.
    `chat.css` resets the HTML head's own look of ARC's buttons and flex boxes (the block after
    `.arc-shell *`); check that what you convert still looks the same.
  - Props every widget takes: `className`, `class`, `style` (Hydral's style language), `id`,
    `title`, `role`, `aria-*`, and the events of `ElementEventProps` (`onClick`, `onPointerDown`,
    `onKeyDown`, `onFocus`...; their event objects follow the DOM's). Head-specific attributes go
    in the head's escape hatch, e.g. `htmlDiv={{ ref, 'data-note-id': id, tabIndex: 0 }}` on
    `c.Div`, `htmlButton={...}` on `m.Button`, `htmlSpan` on `m.Span`; import their types with
    `import type {} from '@loyc/hydral-html'` where TypeScript needs them.
- **HTML-only features go in `<c.Html fallback={...}>`.** Its children (which may be HTML
  elements) render on heads that render HTML; other heads show `fallback`. Examples: an `<iframe>`
  preview (fallback: a link or a note that previews need a browser), the xterm terminal, floats
  (a margin note floats right on HTML; on React Native it goes under its paragraph, right-aligned),
  `<table>` (fallback: rows of `c.FlexRow`), `<a href>`, `<img>`, `<details>`. A function or
  component whose name ends with `Html` may render HTML elements too, by convention only inside
  `<c.Html>`. `isHtmlHead()` from `@loyc/hydral/react` tells code outside JSX which kind of head
  is installed.
- **DOM APIs** (`document`, `window`, `getSelection`, `ResizeObserver`, element refs) work only on
  HTML heads. Use them only in effects and event handlers, guarded where a native head would reach
  them (`typeof document !== 'undefined'`, or a null ref), so that a native head degrades rather
  than crashes. Text selection features (notes and highlights from a selection) may be HTML-only.
- **Scrolling:** a `c.Div` that `chat.css` makes scroll (`overflow: auto`) can't scroll on
  other heads; use `ScrollArea` (`layout/ScrollArea.tsx`), a `c.Div` on HTML heads and a vertical
  `c.Scroller` elsewhere.
- **Slots.** Render the `<Slot name="..." context={...}/>` elements declared for your components in
  `src/components/slot-names.ts`, where the comment there says (from `../config.js`).
- Translation (`t`) and reactivity (`reactive`, `box`, `makeReactiveState`) come from Hydral
  through `src/translation.ts` and `src/reactivity.ts`; keep importing them from there.
  Whole heads register translations of their own phrases, which `t` asks after the app's
  translators. An English-only app should pass `language: 'en'` to `initUi`; otherwise these
  phrases follow the user's language even where the app has no translations of its other text.

## Styling on heads without CSS

`chat.css` styles only heads that render HTML. On other heads, such as React Native's, apps install
`makeChatStyleSheet(theme?)` (`src/chat-sheet.ts`) with `installTheme`: the parts of
`chat.css` that matter for layout and legibility, in Hydral's style language, selecting widgets by
the same `arc-*` classes. When you add or change a class in `chat.css` that affects layout (rows
versus columns, sizes, padding) or legibility (colors, font sizes), make the same change there.
Things to know about that language (see `D:\hydral\docs\design\css-engine.md`):

- A `c.Div` is a block, a column whose children stretch and whose text flows as one paragraph; a
  CSS flex row needs `display: 'flex', flexDirection: 'row'` (the sheet's `row` mixin).
- No `calc()`, `light-dark()`, floats, pseudo-elements or attribute selectors.
  Font sizes relative to the theme's are `em`s. A number in `lineHeight` multiplies the font size.
- Colors can be # codes, `rgb()`, `hsl()`, `color-mix()` or numbers `0xTTRRGGBB` (the top byte is
  transparency, so 0 is opaque). Named colors other than `black`, `white` and `transparent` need
  `import '@loyc/hydral/css/namedColors'` on native and terminal heads.
- In a terminal, 10px is a column and 20px a row, so a border or padding can cost a whole row.
  `makeChatStyleSheet(theme, { isTerminal: true })` adds the rules that differ there.
- Items don't shrink unless told to (`flexShrink: 0` is the initial value, as in Yoga).

`src/tests/native/` renders `AgentChat` on `@loyc/hydral-native`'s head with react-native-web in
jsdom (the vitest project `native` in `vitest.config.ts`, which exists only where
`@loyc/hydral-native` and `react-native-web` are installed, so `npm run testpack` skips it). jsdom
can't lay anything out, so to see the layout, render the same tree in a browser through Vite with
the aliases of that project (`react-native` → `react-native-web`), or run it on an Android
emulator (see Hydral's `CONTRIBUTING.md`).

`src/tests/terminal/` does the same on `@loyc/hydral-tui`'s head (the vitest project `terminal`), whose
`renderForTest` gives the screen as text. That head draws SVG with terminal characters; apps can
give ARC `textIcons` for icons made of text instead. Containers and SVG can flow inside `m.Span`.

ARC's reactivity needs an adapter that tracks boxes, unlike Hydral's default. So `src/reactivity.ts`
installs `simpleReactivityAdapter` when ARC loads, unless the app has installed one, and one that the
app installs later, e.g. with `initUi({ reactivity })`, replaces it.

## Process

- Follow AGENTS.md (code levels, style) and the TPP skill's testing rules. Keep `npm test`,
  `npm run typecheck` in the root green; vitest with at most 6 workers
  (`npx vitest --watch=false --maxWorkers=6`).
- Tests that query the DOM (roles, labels, classes, text) should keep passing; update a test only
  when the markup legitimately changed (e.g. a wrapper element), not to hide a regression.
- Several agents convert different files of this tree at once. Edit only your files, plus
  `chat.css`, `index.ts` and tests as needed (with small, targeted edits, never rewriting whole
  shared files); type errors in other agents' files are theirs.
