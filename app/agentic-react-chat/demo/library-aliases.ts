import { fileURLToPath } from 'node:url';

const librarySrc = fileURLToPath(new URL('../src/', import.meta.url));

/** Points Vite and vitest at the library's source, as `tsconfig.json`'s `paths` do for `tsc` and
 *  `tsx`. */
export const libraryAliases = [
    { find: /^agentic-react-chat\/chat\.css$/, replacement: `${librarySrc}chat.css` },
    { find: /^agentic-react-chat\/harness-node$/, replacement: `${librarySrc}harness-node/index.ts` },
    { find: /^agentic-react-chat$/, replacement: `${librarySrc}index.ts` },
];
