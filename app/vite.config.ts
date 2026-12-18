import react from '@vitejs/plugin-react';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import { configDefaults } from 'vitest/config';

import { findFile, serveFile } from './src/server/http.ts';

/** The checkout's benchmark results, which the benchmarks page reads. */
const BENCHMARKS_FOLDER = fileURLToPath(new URL('../benchmarks', import.meta.url));

// `npm run dev` serves the UI with live reload and sends API calls to a server started with `npm start`
export default defineConfig({
    plugins: [react(), serveBenchmarks()],
    resolve: {
        dedupe: ['react', 'react-dom', '@legendapp/state'],
        alias: findPathAliases(),
    },
    // The chat library (a git subrepo in `agentic-react-chat/`) runs its own tests with its own packages
    test: { exclude: [...configDefaults.exclude, 'agentic-react-chat/**'] },
    // Relative asset paths let the built benchmarks page work from any folder of a static host, e.g. GitHub Pages
    base: './',
    server: {
        proxy: Object.fromEntries(['/api', '/v1', '/health'].map(p => [p, 'http://127.0.0.1:8080'])),
    },
    build: {
        outDir: 'dist', chunkSizeWarningLimit: 2000,
        rollupOptions: { input: Object.fromEntries(['index', 'benchmarks'].map(name =>
            [name, fileURLToPath(new URL(`${name}.html`, import.meta.url))])) },
    },
});

/** Maps tsconfig.json's exact import paths (the built chat library's types) to the matching files for Vite. */
function findPathAliases() {
    const tsconfig: { compilerOptions: { paths: Record<string, string[]> } } =
        JSON.parse(readFileSync(new URL('tsconfig.json', import.meta.url), 'utf8'));
    return Object.entries(tsconfig.compilerOptions.paths).map(([name, [file]]) => ({
        find: new RegExp(`^${name.replaceAll('.', '\\.')}$`),
        replacement: fileURLToPath(new URL(file.replace(/\.d\.ts$/, '.js'), import.meta.url)),
    }));
}

/** Serves the benchmark results at `/benchmarks/` in `npm run dev`, as the Strataq server does. */
function serveBenchmarks(): Plugin {
    return {
        name: 'strataq-benchmarks',
        configureServer(server) {
            server.middlewares.use((req, res, next) => {
                const path = req.url?.match(/^\/benchmarks\/([^?#]*)/)?.[1];
                if (path === undefined)
                    next();
                else if (!serveFile(res, findFile(BENCHMARKS_FOLDER, path)))
                    res.writeHead(404).end();
            });
        },
    };
}
