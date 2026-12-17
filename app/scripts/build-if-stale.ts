/**
 *  Builds the chat library (agentic-react-chat/dist, which the page imports through tsconfig.json's `paths`) and
 *  then the page (`vite build` into dist/), each when its sources are newer than its last build, or there is none,
 *  so that the checkout's launchers (through prepare.cmd or prepare.sh) show its current page after an update. With
 *  --desktop (Run-on-Windows.cmd, Run-on-Linux.sh), it also builds the desktop app (`npm run desktop`) when there is
 *  none or its sources are newer than its program, and fails if there is still none. With --library-only (npm's
 *  prebuild, pretypecheck and pretest), it builds only the chat library.
 *
 *      npm run ts -- scripts/build-if-stale.ts [--desktop | --library-only]
 */
import { spawnSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';

import { build } from 'vite';

/** The app folder, which holds the page's sources and dist/. */
const APP = path.resolve(import.meta.dirname, '..');
/** The chat library (a git subrepo): the parts the app imports, compiled into its dist/ folder with the app's
 *  TypeScript and packages, as tsconfig.chat-library.json says. */
export const LIBRARY = {
    sources: ['agentic-react-chat/src', 'agentic-react-chat/tsconfig.json', 'agentic-react-chat/tsconfig.build.json',
        'tsconfig.chat-library.json'],
    outputs: ['agentic-react-chat/dist/index.js', 'agentic-react-chat/dist/chat.css'],
    tsconfig: path.join(APP, 'tsconfig.chat-library.json'),
    /** Its style sheet, which is copied into dist/ as it is. */
    css: path.join(APP, 'agentic-react-chat', 'src', 'chat.css'),
    builtCss: path.join(APP, 'agentic-react-chat', 'dist', 'chat.css') };
/** The TypeScript compiler. */
export const TSC = path.join(APP, 'node_modules', 'typescript', 'bin', 'tsc');
/** The files and folders the page is built from (with the built chat library), and the pages a build makes. */
const PAGE = { sources: ['src', 'agentic-react-chat/dist', 'index.html', 'benchmarks.html', 'vite.config.ts',
    'tsconfig.json', 'package-lock.json'],
    outputs: ['dist/index.html', 'dist/benchmarks.html'] };
/** The same for the desktop app (app/desktop, built with cargo). */
const DESKTOP = { sources: ['src', 'build.rs', 'Cargo.toml', 'Cargo.lock', 'tauri.conf.json', 'capabilities', 'icons',
    'loading'].map(s => `desktop/${s}`),
    outputs: [`desktop/target/release/strataq${process.platform === 'win32' ? '.exe' : ''}`] };

if (import.meta.main)
    await buildIfStale();

async function buildIfStale() {
    buildLibraryIfStale();
    if (process.argv.includes('--library-only'))
        return;
    if (isStale(PAGE)) {
        console.log('Building Strataq\'s page...');
        await build({ root: APP, logLevel: 'warn' });
    }
    if (process.argv.includes('--desktop') && isStale(DESKTOP)) {
        const isFirstBuild = !existsSync(path.join(APP, DESKTOP.outputs[0]));
        console.log(`${isFirstBuild ? 'Building' : 'Updating'} Strataq's desktop app; this takes a few minutes...`);
        const cargo = spawnSync('cargo',
            ['build', '--release', '--manifest-path', path.join(APP, 'desktop', 'Cargo.toml')], { stdio: 'inherit' });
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
}

/** Compiles the chat library into its dist/ folder if it is out of date (emptying it first, so that no output of
 *  a deleted source stays). */
export function buildLibraryIfStale() {
    if (!isStale(LIBRARY))
        return;
    console.log('Building the chat library...');
    rmSync(path.dirname(LIBRARY.builtCss), { recursive: true, force: true });
    const tsc = spawnSync(process.execPath, [TSC, '-p', LIBRARY.tsconfig], { stdio: 'inherit' });
    if (tsc.status !== 0) {
        console.log('The chat library was not built: the messages above say why.');
        process.exit(1);
    }
    copyLibraryCss();
}

/** Copies the chat library's style sheet into its dist/ folder, stamped with the current time (unlike
 *  copyFileSync on Windows), so that the copy is not older than its source. */
export function copyLibraryCss() {
    writeFileSync(LIBRARY.builtCss, readFileSync(LIBRARY.css));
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
