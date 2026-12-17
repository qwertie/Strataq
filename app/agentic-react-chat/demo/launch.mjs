// Installs the packages of the library and the demo when missing or stale, then starts the demo
// server and opens it in the browser. Run-demo.cmd and Run-demo.sh call this; arguments go to the
// server (see server/main.ts).
import { spawnSync } from 'node:child_process';
import { statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const demoDir = fileURLToPath(new URL('.', import.meta.url));
for (const dir of [path.dirname(demoDir), demoDir]) {
    if (isInstallStale(dir)) {
        run(['ci'], dir);
    }
}
run(['start', '--', '--open', ...process.argv.slice(2)], demoDir);

/** Checks whether `dir`'s packages are missing or older than its package-lock.json. */
function isInstallStale(dir) {
    const installed = getModifiedTime(path.join(dir, 'node_modules', '.package-lock.json'));
    return installed === undefined || getModifiedTime(path.join(dir, 'package-lock.json')) > installed;
}

function getModifiedTime(file) {
    return statSync(file, { throwIfNoEntry: false })?.mtimeMs;
}

function run(npmArgs, cwd) {
    // npm is a .cmd file on Windows, which only a shell can start, so quote paths with spaces
    const isWindows = process.platform === 'win32';
    const args = isWindows ? npmArgs.map(arg => `"${arg}"`) : npmArgs;
    const result = spawnSync('npm', args, { cwd, stdio: 'inherit', shell: isWindows });
    if (result.error) {
        console.error(result.error.message);
    }
    if (result.status !== 0) {
        process.exit(result.status ?? 1);
    }
}
