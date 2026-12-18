/**
 *  Gathers what Strataq's installer installs beside the desktop window's program into
 *  `ci/installer-packaging/out/installer`, in the layout of a source checkout, so that the app finds its files the same
 *  way in both (STRATAQ_FOLDER):
 *
 *      app/src, app/dist       the server (TypeScript, which Node.js 24 runs as it is) and the built page
 *      app/node_modules        the server's packages (no developer packages)
 *      app/node/node[.exe]     the Node.js that runs the server: the one running this script
 *      data/, benchmarks/      the data files model configurations use, and the benchmark results the page shows
 *                              (not benchmarks/bespoke)
 *
 *  On Windows it also writes the Windows installer's script, `ci/installer-packaging/out/installer.nsi`
 *  (installer-template.ts). Run it with Node.js 24, from the checkout:
 *
 *      node --experimental-transform-types --disable-warning=ExperimentalWarning \
 *          ci/installer-packaging/gather-installer-files.ts
 *
 *  then build the installer with Tauri as ci/installer-packaging/README.md says. It builds the page first.
 */
import { execSync } from 'node:child_process';
import { copyFileSync, cpSync, mkdirSync, rmSync } from 'node:fs';
import path from 'node:path';

import { writeInstallerTemplate } from './installer-template.ts';

const checkout = path.resolve(import.meta.dirname, '../..');
const app = path.join(checkout, 'app');
const out = path.join(import.meta.dirname, 'out', 'installer');
const outApp = path.join(out, 'app');

execSync('npm run build', { cwd: app, stdio: 'inherit' });
rmSync(out, { recursive: true, force: true });
mkdirSync(outApp, { recursive: true });
// (.npmrc carries legacy-peer-deps, without which `npm ci` refuses holders' old React peer)
for (const item of ['src', 'dist', 'package.json', 'package-lock.json', '.npmrc'])
    cpSync(path.join(app, item), path.join(outApp, item), { recursive: true });
// (benchmarks/bespoke holds the results of one-off measurement runs, which the benchmarks page does not show)
const bespoke = path.join(checkout, 'benchmarks', 'bespoke');
for (const item of ['data', 'benchmarks', 'LICENSE', 'CREDITS.md'])
    cpSync(path.join(checkout, item), path.join(out, item), { recursive: true, filter: from => from !== bespoke });
execSync('npm ci --omit=dev', { cwd: outApp, stdio: 'inherit' });
mkdirSync(path.join(outApp, 'node'));
copyFileSync(process.execPath, path.join(outApp, 'node', path.basename(process.execPath)));
await writeInstallerTemplate(path.join(import.meta.dirname, 'out', 'installer.nsi'));
console.log(`The installer's files are in ${out}.`);
