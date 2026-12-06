/**
 *  Builds the page (`vite build` into dist/) when its sources are newer than the last build, or there is none, so
 *  that the launchers (Run-on-Windows.cmd, Run-on-Linux.sh, Run-benchmark.*) show the checkout's current page after
 *  an update. With --desktop (Run-on-Windows.cmd, Run-on-Linux.sh), it also rebuilds the desktop app
 *  (`npm run desktop`) when its sources are newer than its program; only a desktop app that has been built once is
 *  kept up to date this way.
 *
 *      node scripts/build-if-stale.ts [--desktop]
 */
import { spawnSync } from 'node:child_process';
import { existsSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';

import { build } from 'vite';

/** The app folder, which holds the page's sources and dist/. */
const APP = path.resolve(import.meta.dirname, '..');
/** The files and folders the page is built from, and the pages a build makes. */
const PAGE = { sources: ['src', 'index.html', 'benchmarks.html', 'vite.config.ts', 'package-lock.json'],
    outputs: ['dist/index.html', 'dist/benchmarks.html'] };
/** The same for the desktop app (app/desktop, built with cargo). */
const DESKTOP = { sources: ['src', 'build.rs', 'Cargo.toml', 'Cargo.lock', 'tauri.conf.json', 'capabilities', 'icons',
    'loading'].map(s => `desktop/${s}`),
    outputs: [`desktop/target/release/strataq${process.platform === 'win32' ? '.exe' : ''}`] };

if (isStale(PAGE)) {
    console.log('Building Strataq\'s page...');
    await build({ root: APP, logLevel: 'warn' });
}
if (process.argv.includes('--desktop') && existsSync(path.join(APP, DESKTOP.outputs[0])) && isStale(DESKTOP)) {
    console.log('Updating Strataq\'s desktop app; this takes a few minutes...');
    const cargo = spawnSync('cargo', ['build', '--release', '--manifest-path', path.join(APP, 'desktop', 'Cargo.toml')],
        { stdio: 'inherit' });
    // (the older program still runs, so a failed update need not stop Strataq from starting)
    if (cargo.status !== 0)
        console.log(cargo.error ? `The desktop app was not updated: cargo did not start (${cargo.error.message}).`
            : 'The desktop app was not updated; the messages above say why. Close it if it is open, and try again.');
}

/** Tells whether a source of `parts` is newer than its oldest output, or an output is missing. */
function isStale(parts: { sources: string[]; outputs: string[] }): boolean {
    const built = Math.min(...parts.outputs.map(o => getNewestTime(path.join(APP, o))));
    return Math.max(...parts.sources.map(s => getNewestTime(path.join(APP, s)))) > built;
}

/** Gets the latest modification time of a file, or of the files in a folder and its subfolders (0 if absent). */
function getNewestTime(file: string): number {
    if (!existsSync(file))
        return 0;
    const stats = statSync(file);
    if (!stats.isDirectory())
        return stats.mtimeMs;
    return Math.max(0, ...readdirSync(file).map(name => getNewestTime(path.join(file, name))));
}
