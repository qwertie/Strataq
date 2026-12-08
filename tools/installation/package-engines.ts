/**
 *  Packs an engine build folder into the engine package that Strataq downloads from a GitHub release
 *  (app/src/downloads/engine-releases.ts):
 *
 *      node tools/installation/package-engines.ts <build folder> <release>
 *
 *  for example `node tools/installation/package-engines.ts engine/build/cuda-release v0.4.0` after
 *  `STRATAQ_PORTABLE=ON Build-engine.cmd` (tools/installation/README.md). It writes
 *  `tools/installation/out/strataq-engines-<release>-<windows|linux>-<cuda|hip>.<zip|tar.gz>`, which holds the
 *  build's programs, the shared libraries beside them, its `tuning` folder (AMD) and a manifest (ENGINE_MANIFEST) that says which card
 *  the programs are for.
 */
import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';

import { ENGINE_MANIFEST, type EngineManifest } from '../../app/src/base/engines.ts';
import { getBuildRuntime } from '../../app/src/engine/builds.ts';

/** The programs an engine package holds, without `.exe`. */
const PROGRAMS = ['strata-qwen4', 'strata-ds41', 'strata-q36', 'strata-vision', 'strata-vision-hip', 'strata-device'];

const [buildFolder, release] = process.argv.slice(2);
if (!buildFolder || !release) {
    console.error('Usage: node tools/installation/package-engines.ts <build folder> <release>');
    process.exit(1);
}
const windows = process.platform === 'win32';
const backend: EngineManifest['backend'] = getBuildRuntime(
    readFileSync(path.join(buildFolder, 'CMakeCache.txt'), 'utf8')).backend ?? 'cuda';
const name = `strataq-engines-${release}-${windows ? 'windows' : 'linux'}-${backend}`;
const out = path.join(import.meta.dirname, 'out');
const contents = path.join(out, name);
rmSync(contents, { recursive: true, force: true });
mkdirSync(contents, { recursive: true });

const files = readdirSync(buildFolder).filter(f => PROGRAMS.some(p => f === p + (windows ? '.exe' : ''))
    || /\.(dll|so)$|\.so\.\d/.test(f));
if (!files.some(f => f.startsWith('strata-qwen4')))
    throw new Error(`${buildFolder} holds no strata-qwen4: build the engines first.`);
for (const file of [...files, ...existsSync(path.join(buildFolder, 'tuning')) ? ['tuning'] : []])
    cpSync(path.join(buildFolder, file), path.join(contents, file), { recursive: true });
writeFileSync(path.join(contents, ENGINE_MANIFEST), JSON.stringify({ release, backend } satisfies EngineManifest));

// Windows' own tar writes zip files; GNU tar from Git for Windows would take "C:" for another computer's name
const archive = path.join(out, `${name}.${windows ? 'zip' : 'tar.gz'}`);
rmSync(archive, { force: true });
execFileSync(windows ? path.join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'tar.exe') : 'tar',
    [windows ? '-acf' : '-czf', archive, '-C', contents, '.'], { stdio: 'inherit' });
console.log(`${archive}: ${files.length} files`);
