/**
 *  `npm run dev`: serves the page with live reload (Vite), and recompiles the chat library whenever its source
 *  changes, so that an edit of the library reaches the page a moment later.
 *
 *      node scripts/dev.ts
 */
import { spawn } from 'node:child_process';
import { existsSync, watch } from 'node:fs';
import path from 'node:path';

import { buildLibraryIfStale, copyLibraryCss, LIBRARY, TSC } from './build-if-stale.ts';

buildLibraryIfStale();
const compiler = spawn(process.execPath, [TSC, '-p', LIBRARY.tsconfig, '--watch', '--preserveWatchOutput'],
    { stdio: 'inherit' });
const vite = spawn(process.execPath,
    [path.resolve(import.meta.dirname, '../node_modules/vite/bin/vite.js'), ...process.argv.slice(2)],
    { stdio: 'inherit' });
process.on('exit', () => {
    compiler.kill();
    vite.kill();
});
process.once('SIGINT', () => process.exit(130));
process.once('SIGTERM', () => process.exit(143));
vite.on('exit', code => process.exit(code ?? 1));
// Watch the folder so an editor can replace the CSS file without detaching the watcher from it.
watch(path.dirname(LIBRARY.css), (_event, filename) => {
    if (filename === path.basename(LIBRARY.css) && existsSync(LIBRARY.css))
        copyLibraryCss();
});
