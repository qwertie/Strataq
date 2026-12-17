/** Checks literal commands that start Node.js on one of Strataq's `.ts` files for
 *  `--experimental-transform-types`, without which Node refuses enums and constructor parameter properties. It looks
 *  at the launchers, scripts, workflows, NSIS and CMake files, docs and comments: a command is the word `node` (or
 *  `node.exe`, or CMake's `${STRATA_NODE}`), then options, then a file whose name ends in `.ts`, on one line after
 *  joining lines that end in a continuation (`\`, `^` or a backtick). A Rust file that names a `.ts` file must pass the
 *  option too. Commands assembled in code, including calls with `process.execPath`, are not checked; they should
 *  use TYPESCRIPT_NODE_FLAGS (app/src/base/node-flags.ts). */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';

import { expectNone, listFiles, ROOT } from './cpp-sources.ts';

const FLAG = '--experimental-transform-types';
/** Folders of other projects, whose files are not Strataq's. */
const OTHER_PROJECTS = ['engine/third_party/', 'app/agentic-react-chat/'];
/** Files that hold no command or that are too large to search for nothing. */
const SKIPPED_SUFFIXES = /\.(png|jpe?g|gif|ico|icns|bin|gguf|gz|zip|woff2?|ttf|lock)$|package-lock\.json$/;
/** Matches a `.ts` argument, including a quoted path with spaces. */
const TS_FILE = /"[^"\r\n]*\.ts"|'[^'\r\n]*\.ts'|[^\s"'`]*\.ts(?=$|[\s"'`])/;
/** Matches a command that starts Node on a `.ts` file; group 1 holds the options before the file. */
const NODE_ON_TS = new RegExp(
    /(?<![\w.$-])(?:node(?:\.exe)?|\$\{STRATA_NODE\})["']?((?:\s+-\S+)*)\s+/.source + `(?:${TS_FILE.source})`, 'g');
/** Matches the end of a line that continues on the next one (sh, cmd, PowerShell), with the next line's indent. */
const CONTINUATION = /[\\^`]\r?\n[\s*]*/g;

test('Node runs Strataq\'s TypeScript with --experimental-transform-types', () => {
    const problems = getTextFiles().flatMap(({ rel, text }) => {
        if (rel.endsWith('.rs'))
            return /\.ts"/.test(text) && !text.includes(FLAG) ? [`${rel}: starts Node on a .ts file`] : [];
        return Array.from(text.replace(CONTINUATION, ' ').matchAll(NODE_ON_TS))
            .filter(m => !m[1].split(/\s+/).includes(FLAG)).map(m => `${rel}: ${m[0].trim()}`);
    });
    expectNone(problems, `put ${FLAG} --disable-warning=ExperimentalWarning before the .ts file (in app/, `
        + '`npm run ts -- file.ts` does; TypeScript code spreads TYPESCRIPT_NODE_FLAGS from app/src/base/node-flags.ts)');
});

test('the command matcher handles quoted paths and requires a .ts extension', () => {
    for (const file of ['file.ts', '"folder with spaces/file.ts"', "'folder with spaces/file.ts'"])
        assert.equal(Array.from(`node ${file}`.matchAll(NODE_ON_TS)).length, 1, file);
    for (const file of ['file.ts.js', '"folder with spaces/file.ts.js"'])
        assert.equal(Array.from(`node ${file}`.matchAll(NODE_ON_TS)).length, 0, file);
});

/** Gets Strataq's own files (not other projects') that may hold a command, with their text. */
function getTextFiles(): { rel: string; text: string }[] {
    return listFiles('.').filter(rel => !OTHER_PROJECTS.some(folder => rel.startsWith(folder)))
        .filter(rel => !SKIPPED_SUFFIXES.test(rel))
        .map(rel => ({ rel, text: readFileSync(path.join(ROOT, rel), 'utf8') }));
}
