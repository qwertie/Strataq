import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

import { configDefaults, defineConfig, type TestProjectInlineConfiguration } from 'vitest/config';

const entryPoint = fileURLToPath(new URL('src/index.ts', import.meta.url));
const alias = existsSync(entryPoint)
    ? {
        'agentic-react-chat/web-sandbox': fileURLToPath(new URL('src/plugins/browser-workspace.ts', import.meta.url)),
        'agentic-react-chat/legend': fileURLToPath(new URL('src/adapters/legend-adapter.ts', import.meta.url)),
        'agentic-react-chat/mobx': fileURLToPath(new URL('src/adapters/mobx-adapter.ts', import.meta.url)),
        'agentic-react-chat': fileURLToPath(new URL('src/index.ts', import.meta.url)),
    }
    : {};
const nativeTests = 'src/tests/native/**/*.test.{ts,tsx}';
const terminalTests = 'src/tests/terminal/**/*.test.{ts,tsx}';

export default defineConfig({
    test: {
        projects: [
            {
                extends: true,
                test: {
                    name: 'html',
                    environment: 'jsdom',
                    include: ['src/**/*.test.{ts,tsx}'],
                    exclude: [...configDefaults.exclude, nativeTests, terminalTests],
                    setupFiles: ['src/tests/setup.ts'],
                },
            },
            ...makeNativeProjectIfInstalled(),
            ...makeTerminalProjectIfInstalled(),
        ],
    },
    resolve: { alias },
});

/** The React Native head's tests, which run with react-native-web in jsdom, as in Hydral. They
 *  need the devDependencies `@loyc/hydral-native` and `react-native-web`, which `npm run testpack`
 *  leaves out, so the project exists only where they are installed. */
function makeNativeProjectIfInstalled(): TestProjectInlineConfiguration[] {
    if (!areInstalled('@loyc/hydral-native', 'react-native-web')) {
        return [];
    }
    return [{
        extends: true,
        resolve: {
            // react-native-svg's web components import resolveAssetUri without a platform suffix.
            extensions: ['.web.js', '.mjs', '.js', '.mts', '.ts', '.jsx', '.tsx', '.json'],
            alias: [
                { find: /^react-native$/, replacement: 'react-native-web' },
                { find: /^react-native-svg$/, replacement: 'react-native-svg/lib/module/elements.web.js' },
            ],
        },
        test: {
            name: 'native',
            environment: 'jsdom',
            include: [nativeTests],
            setupFiles: ['src/tests/native/setup.ts'],
            // Vite must resolve these packages' own imports of react-native with the aliases above.
            server: { deps: { inline: ['@loyc/hydral-native', 'react-native-svg'] } },
        },
    }];
}

/** The terminal head's tests, which need the devDependency `@loyc/hydral-tui`. */
function makeTerminalProjectIfInstalled(): TestProjectInlineConfiguration[] {
    return areInstalled('@loyc/hydral-tui') ? [{
        extends: true,
        test: {
            name: 'terminal',
            environment: 'node',
            include: [terminalTests],
            setupFiles: ['src/tests/terminal/setup.ts'],
        },
    }] : [];
}

function areInstalled(...packages: string[]): boolean {
    const require = createRequire(import.meta.url);
    try {
        packages.forEach(name => require.resolve(name));
        return true;
    } catch {
        return false;
    }
}
