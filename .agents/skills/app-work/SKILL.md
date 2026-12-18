---
name: app-work
description: >-
  Read before changing the TypeScript server, React page, Tauri desktop window or chat library in `app/`.
---

# Working on the app

The app is the server (TypeScript that Node.js 24 runs straight from its `.ts` files, with the options that
`npm run ts -- file.ts` in `app/` passes), the page (React, built by Vite) and the desktop window (`app/desktop`, Tauri
and a little Rust), which shows the server's page. Where new code goes:
[ARCHITECTURE.md](../../../docs/ARCHITECTURE.md), "The app's layers".

## Before you change code

- The server talks to the engine over its standard input and output (`docs/contracts/`). A change to that protocol,
  or to the engine settings the app passes, reaches the engine too: read the [engine-work](../engine-work/SKILL.md)
  skill as well. When a server and its engine end, and how that is tested: [CLOSING.md](../../../docs/CLOSING.md).
  An app that needs a new engine feature raises the app contract number (`APP_CONTRACT` in `app/src/base/engines.ts`),
  so that it never takes engine packages that lack the feature (ARCHITECTURE.md, "Rules for new code").
- Text on the page goes through `t('English text')` (`app/src/base/translation.ts` says how), and its translations
  are in `app/src/ui/locales/*.json`. `npm run i18n` in `app/` lists the texts that lack a translation, and fails when
  a `t()` call cannot be translated. Translate the texts you add or change: `npm run i18n -- --todo de` gives German's
  missing entries as JSON to fill in, and so on for each language.
- The Models tab's downloads (the models with their add-ons, at pinned Hugging Face files) are listed in
  `data/downloadable-models.json`.
- Releases, installers and the engine packages the app downloads: [ci/README.md](../../../ci/README.md).

## Check a change

In `app/`:

- `npm test` (vitest). Like `npm run typecheck` and `npm run build`, it first builds the chat library if it is out
  of date. The tokenizer, template and engine tests use a model pack and the engine's
  `request_protocol_driver` where they find them, and are skipped otherwise.
- `npm run typecheck`. It also checks the types of the source rules in `tools/source-rules/`.
- `npm run build` builds the page. `npm run dev` serves it with live reload, recompiles the chat library when its
  source changes, and sends API calls to a server started with `npm start`.
- `npm run desktop` builds the desktop window with Rust's `cargo`. The checkout's launchers build the chat library, the
  page and the window when their sources are newer than the last build (`app/scripts/build-if-stale.ts`).

## The chat library: `app/agentic-react-chat`

The Chat tab is built on agentic-react-chat, a library with its own repository
(https://github.com/qwertie/agentic-react-chat). Strataq holds a copy of it as a git subrepo: ordinary files in
`app/agentic-react-chat`, plus `.gitrepo`, which records the library commit the copy matches. Fix the library in place.
Change the library only for something any app using it would want: a bug fix, or a
feature or look that is not Strataq's alone. Make a change only Strataq needs in Strataq's code, such as a CSS rule in
`app/src/ui/`.

- The app uses the library compiled, like a package, but built from the subrepo rather than downloaded.
  `app/scripts/build-if-stale.ts` compiles the entry points the app imports (`app/tsconfig.chat-library.json`) into
  the library's `dist/` folder (not committed) with the app's TypeScript, when the source is newer than `dist/`. So a
  library edit or a `git subrepo pull` reaches the app on the next `npm test`, `npm run typecheck`, `npm run build`
  or launch, or a moment later under `npm run dev`.
- `app/tsconfig.json`'s `paths` name the built entry points' `.d.ts` files, and `app/vite.config.ts` turns them
  into aliases of the `.js` files. A new entry point the app imports goes in `paths` and in
  `tsconfig.chat-library.json`. Do not make the library an npm dependency (`file:`): npm would then install its
  developer packages too, hundreds of megabytes.
- The library's packages come from `app/node_modules`. When its `package.json` gains or changes a dependency, make
  the same change to `app/package.json`'s `devDependencies`.
- The library has its own rules: read `app/agentic-react-chat/AGENTS.md` before changing it. Its tests run in its
  folder (`npm ci`, then `npm test`); the app's `npm test` leaves them out. Delete `app/agentic-react-chat/node_modules`
  afterwards: while it exists, the app loads a second React from it and its UI tests fail.

### Committing and pushing a library change

Run the git commands from Strataq's checkout root. `git subrepo` needs a clean index and working tree.

1. Commit the changes inside `app/agentic-react-chat` on their own: such a commit touches nothing outside that folder.
   It becomes a commit of the library, so write its message for the library's readers, in the library's style.
2. Commit the Strataq side (the code that uses the change, `app/package.json`) in a separate commit.
3. Push the library commits to the library's checkout beside Strataq's main checkout (`../agentic-react-chat` from
   it), if that folder exists on this machine:

   ```sh
   git subrepo push app/agentic-react-chat
   ```

   `.gitrepo` names `../agentic-react-chat` as the remote. From a worktree that is not beside it, add
   `--remote="<absolute path of the library's checkout>"`. Leave out `--update` so `.gitrepo` keeps its relative path.
   A push with new library commits adds a commit to Strataq that updates `.gitrepo`.
   - Refused because the library has commits Strataq lacks: take them first with `git subrepo pull
     app/agentic-react-chat` (same `--remote`), check the app again, then push.
   - Refused because the library's checkout has uncommitted changes: stop and tell the user.
   - Refused as "refusing to update checked out branch": in the receiving library checkout, set
     `git config receive.denyCurrentBranch updateInstead`, then retry. This updates its files when a push arrives
     and refuses the push if its tracked files or index have uncommitted changes.
   - No library checkout on this machine: leave the commits in Strataq and tell the user they are not pushed. Push to
     GitHub only when the user asks.

`git subrepo` is a separate tool (https://github.com/ingydotnet/git-subrepo). If `git subrepo --version` fails, ask
the user to install it. Keep the history containing subrepo clone, push and pull commits when merging branches;
do not rebase or squash it. `.gitrepo` names earlier Strataq commits by hash.
