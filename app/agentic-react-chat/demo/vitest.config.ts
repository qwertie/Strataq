import { defineConfig } from 'vitest/config';

import { libraryAliases } from './library-aliases.js';

export default defineConfig({
    test: {
        environment: 'node',
        include: ['server/**/*.test.ts', 'web/**/*.test.tsx'],
        setupFiles: ['web/test-setup.ts'],
    },
    resolve: { alias: libraryAliases },
});
