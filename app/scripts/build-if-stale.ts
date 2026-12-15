/**
 *  Builds the page (`vite build` into dist/) when its sources are newer than the last build, or there is none, so
 *  that the checkout's launchers (through prepare.cmd or prepare.sh) show its current page after an update. With
 *  --desktop (Run-on-Windows.cmd, Run-on-Linux.sh), it also builds the desktop app (`npm run desktop`) when there is
 *  none or its sources are newer than its program, and fails if there is still none.
 *
 *      node scripts/build-if-stale.ts [--desktop]
 */
import { spawnSync } from 'node:child_process';
import { existsSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';

import { build } from 'vite';

/** The app folder, which holds the page's sources and dist/. */
const APP = path.resolve(import.meta.dirname, '..');
/** The files and folders the page is built from (with the chat library's source), and the pages a build makes. */
const PAGE = { sources: ['src', 'agentic-react-chat/src', 'index.html', 'benchmarks.html', 'vite.config.ts',
    'tsconfig.json', 'package-lock.json'],
    outputs: ['dist/index.html', 'dist/benchmarks.html'] };
/** The same for the desktop app (app/desktop, built with cargo). */
const DESKTOP = { sources: ['src', 'build.rs', 'Cargo.toml', 'Cargo.lock', 'tauri.conf.json', 'capabilities', 'icons',
    'loading'].map(s => `desktop/${s}`),
    outputs: [`desktop/target/release/strataq${process.platform === 'win32' ? '.exe' : ''}`] };

if (isStale(PAGE)) {
    console.log('Building Strataq\'s page...');
    await build({ root: APP, logLevel: 'warn' });
}
if (process.argv.includes('--desktop') && isStale(DESKTOP)) {
    const isFirstBuild = !existsSync(path.join(APP, DESKTOP.outputs[0]));
    console.log(`${isFirstBuild ? 'Building' : 'Updating'} Strataq's desktop app; this takes a few minutes...`);
    const cargo = spawnSync('cargo', ['build', '--release', '--manifest-path', path.join(APP, 'desktop', 'Cargo.toml')],
        { stdio: 'inherit' });
    if (cargo.status !== 0) {
        console.log(`The desktop app was not ${isFirstBuild ? 'built' : 'updated'}: ${cargo.error
            ? `cargo did not start (${cargo.error.message}). It needs Rust: https://rustup.rs`
            : `the messages above say why.${isFirstBuild ? '' : ' Close it if it is open, and try again.'}`}`);
        // (an older program still runs, so only a failed first build stops Strataq from starting)
        if (isFirstBuild) {
            console.log('Run-WebUI-on-Windows.cmd (or ./Run-WebUI-on-Linux.sh) starts Strataq in your browser '
                + 'instead.');
            process.exit(1);
        }
    }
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
