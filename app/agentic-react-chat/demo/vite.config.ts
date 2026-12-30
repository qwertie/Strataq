import { fileURLToPath } from 'node:url';

import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

import { libraryAliases } from './library-aliases.js';

// The demo server runs this in middleware mode. Like site/, the page imports the library straight
// from ../src (always current, no build) and gets React from the repo root's node_modules.
export default defineConfig({
    root: getPath('web'),
    plugins: [react()],
    resolve: { alias: libraryAliases },
    // Not all of `demo`, as its `data` folder holds keys and tokens
    server: { fs: { allow: ['web', 'shared', 'node_modules', '../src', '../node_modules'].map(getPath) } },
});

function getPath(relative: string): string {
    return fileURLToPath(new URL(relative, import.meta.url));
}
