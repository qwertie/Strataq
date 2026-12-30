import { fileURLToPath } from 'node:url';

import { defineConfig } from 'vitest/config';

import { reactNativeWebAliases, webFirstExtensions } from './react-native-web.js';

export default defineConfig({
    test: {
        environment: 'jsdom',
        include: ['src/**/*.test.{ts,tsx}'],
        setupFiles: ['../src/tests/setup.ts'],
        // Vite must resolve these packages' own imports of react-native with the aliases below
        server: { deps: { inline: ['@loyc/hydral-native', 'react-native-svg'] } },
    },
    resolve: {
        alias: [
            { find: /^agentic-react-chat$/, replacement: fileURLToPath(new URL('../src/index.ts', import.meta.url)) },
            ...reactNativeWebAliases,
        ],
        extensions: webFirstExtensions,
    },
    server: { fs: { allow: ['..'] } },
});
