import { fileURLToPath } from 'node:url';

import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

import { reactNativeWebAliases, webFirstExtensions } from './react-native-web.js';

const librarySrc = fileURLToPath(new URL('../src/', import.meta.url));

// The site imports the library straight from ../src (always current, no prebuild) and resolves
// React and the library's own dependencies from the repo root's node_modules, so there is one React.
export default defineConfig({
    base: '/agentic-react-chat/',
    plugins: [react()],
    resolve: {
        alias: [
            { find: /^agentic-react-chat\/chat\.css$/, replacement: `${librarySrc}chat.css` },
            { find: /^agentic-react-chat$/, replacement: `${librarySrc}index.ts` },
            ...reactNativeWebAliases,
        ],
        extensions: webFirstExtensions,
    },
    worker: { format: 'es' },
    server: { fs: { allow: ['..'] } },
});
