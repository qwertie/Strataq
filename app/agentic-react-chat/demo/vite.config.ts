import { fileURLToPath } from 'node:url';

import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

import { libraryAliases } from './library-aliases.js';

// The demo server runs this in middleware mode. Like site/, the page imports the library straight
// from ../src (always current, no build) and gets React from the repo root's node_modules.
export default defineConfig({
    root: fileURLToPath(new URL('web/', import.meta.url)),
    plugins: [react()],
    resolve: { alias: libraryAliases },
    server: { fs: { allow: [fileURLToPath(new URL('..', import.meta.url))] } },
});
