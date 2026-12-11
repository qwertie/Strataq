import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';

import { findFile, serveFile } from './src/server/http.ts';

/** The checkout's benchmark results, which the benchmarks page reads. */
const BENCHMARKS_FOLDER = fileURLToPath(new URL('../benchmarks', import.meta.url));

// `npm run dev` serves the UI with live reload and sends API calls to a server started with `npm start`
export default defineConfig({
    plugins: [react(), serveBenchmarks()],
    resolve: {
        // Ensure linked local packages (e.g. file:D:/agentic-react-chat) share one React and Legend-State instance
        dedupe: ['react', 'react-dom', '@legendapp/state'],
        alias: {
            react: fileURLToPath(new URL('node_modules/react', import.meta.url)),
            'react-dom': fileURLToPath(new URL('node_modules/react-dom', import.meta.url)),
            '@legendapp/state': fileURLToPath(new URL('node_modules/@legendapp/state', import.meta.url)),
        },
    },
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
