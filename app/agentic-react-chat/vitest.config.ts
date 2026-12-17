import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { defineConfig } from 'vitest/config';

const entryPoint = fileURLToPath(new URL('src/index.ts', import.meta.url));
const alias = existsSync(entryPoint)
    ? {
        'agentic-react-chat/web-sandbox': fileURLToPath(new URL('src/plugins/browser-workspace.ts', import.meta.url)),
        'agentic-react-chat/legend': fileURLToPath(new URL('src/adapters/legend-adapter.ts', import.meta.url)),
        'agentic-react-chat/mobx': fileURLToPath(new URL('src/adapters/mobx-adapter.ts', import.meta.url)),
        'agentic-react-chat': fileURLToPath(new URL('src/index.ts', import.meta.url)),
    }
    : {};

export default defineConfig({
    test: {
        environment: 'jsdom',
        include: ['src/**/*.test.{ts,tsx}'],
    },
    resolve: { alias },
});
