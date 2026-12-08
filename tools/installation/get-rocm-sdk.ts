/**
 *  Downloads AMD's ROCm SDK from AMD's stable wheel index and unpacks it into one folder that Build-engine.cmd and
 *  Build-engine.sh build against, without Python or pip:
 *
 *      node tools/installation/get-rocm-sdk.ts <new folder> [<chip> ...]
 *
 *  for example `node tools/installation/get-rocm-sdk.ts .rocm-sdk gfx1151`, then build with ROCM_PATH set to the
 *  folder's `_rocm_sdk_devel`, which it prints. It takes the version and the wheel files (zip files) that
 *  data/rocm-wheels.json pins, the ones the release's AMD engines are built against: the compiler and runtime (core),
 *  the headers and tools (devel), the math libraries (libraries) and, for each chip named, the libraries' kernels for
 *  it (device-<chip>). Building needs no chip's kernels; running a program on this PC (the GPU tests, an A/B run) needs
 *  its card's. It checks each file's sha256 and lays the folder out as
 *  `pip install "rocm[libraries,devel,device-<chip>]"` and `rocm-sdk init` would in a Python environment's
 *  site-packages, so the version is in the name of its `rocm_sdk_core-<version>.dist-info` folder. Windows' own tar
 *  unpacks the zip files; Linux needs `unzip`.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
    closeSync, createReadStream, createWriteStream, existsSync, linkSync, mkdirSync, openSync, readdirSync,
    readFileSync, readSync, realpathSync, rmSync, statSync, symlinkSync,
} from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import type { ReadableStream } from 'node:stream/web';

/** The contents of data/rocm-wheels.json. */
interface RocmWheels {
    version: string;
    /** The wheel index, whose `rocm-sdk-<package>/` folders hold the wheels */
    index: string;
    /** The wheels' sizes and hashes by package (core, devel, libraries, device-<chip>) and platform tag */
    wheels: Record<string, Record<string, { size: number; sha256: string }>>;
}

/** A file link of the SDK: `dest` is to be a hard link to `target`, a path relative to `dest`'s folder. */
interface Link {
    dest: string;
    target: string;
}

const [folder, ...chips] = process.argv.slice(2);
if (!folder) {
    console.error('Usage: node tools/installation/get-rocm-sdk.ts <new folder> [<chip, e.g. gfx1151> ...]');
    process.exit(1);
}
const pins: RocmWheels = JSON.parse(
    readFileSync(path.join(import.meta.dirname, '../../data/rocm-wheels.json'), 'utf8'));
const platform = process.platform === 'win32' ? 'win_amd64' : 'linux_x86_64';
const packages = ['core', 'devel', 'libraries', ...chips.map(chip => `device-${chip}`)];
const missing = packages.filter(p => !pins.wheels[p]?.[platform]);
if (missing.length)
    throw new Error(`data/rocm-wheels.json has no ${platform} wheel of ${missing.join(', ')}.`);
if (existsSync(folder) && readdirSync(folder).length)
    throw new Error(`${folder} is not empty. Name a new folder, or delete this one first.`);
mkdirSync(folder, { recursive: true });

console.log(`Downloading ROCm ${pins.version} (${packages.join(', ')})`);
const wheels = await Promise.all(packages.map(downloadWheel));
for (const wheel of wheels) {
    unzip(wheel, folder);
    rmSync(wheel);
}
// The devel wheel holds a tar file of links to the other packages' files and of the files only it has
const develTar = path.join(folder, 'rocm_sdk_devel', '_devel.tar');
await unpackTar(develTar, folder);
rmSync(develTar);
const devel = path.join(folder, '_rocm_sdk_devel');
const deviceLinks = path.join(folder, '_rocm_sdk_libraries', '.devel_links');
for (const manifest of existsSync(deviceLinks) ? readdirSync(deviceLinks) : []) {
    const links: { relpath: string; target: string }[] = JSON.parse(
        readFileSync(path.join(deviceLinks, manifest), 'utf8')).links;
    makeLinks(links.map(l => ({ dest: path.join(devel, l.relpath), target: l.target })));
}
console.log(`ROCm ${pins.version} is in ${folder}. Build against it with ROCM_PATH=${path.resolve(devel)}`);

/** Downloads one package's wheel into the folder, checks its sha256 and returns its path. */
async function downloadWheel(name: string): Promise<string> {
    const file = `rocm_sdk_${name.replaceAll('-', '_')}-${pins.version}-py3-none-${platform}.whl`;
    const url = `${pins.index}rocm-sdk-${name}/${file}`;
    const response = await fetch(url);
    if (!response.ok || !response.body)
        throw new Error(`${url}: ${response.status} ${response.statusText}`);
    const hash = createHash('sha256');
    const wheel = path.join(folder, file);
    await pipeline(Readable.fromWeb(response.body as ReadableStream<Uint8Array>), async function* (chunks) {
        for await (const chunk of chunks) {
            hash.update(chunk);
            yield chunk;
        }
    }, createWriteStream(wheel));
    const sha256 = hash.digest('hex');
    if (sha256 !== pins.wheels[name][platform].sha256)
        throw new Error(`${url} has sha256 ${sha256}, not the ${pins.wheels[name][platform].sha256} that `
            + 'data/rocm-wheels.json pins.');
    return wheel;
}

/** Unpacks a zip file into a folder with Windows' own tar (GNU tar from Git for Windows reads no zip) or unzip. */
function unzip(archive: string, to: string) {
    if (process.platform === 'win32')
        execFileSync(path.join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'tar.exe'),
            ['-xf', archive, '-C', to]);
    else
        execFileSync('unzip', ['-q', '-o', archive, '-d', to]);
}

/** Unpacks a tar file (POSIX pax format, as Python writes it) into a folder, turning its links into hard links (files)
 *  and junctions or symbolic links (folders), as `rocm-sdk init` does: Windows makes symbolic links only for
 *  administrators and developers, and on Linux some of the SDK's programs would find their own folder through a link
 *  in the wrong package. */
async function unpackTar(archive: string, to: string) {
    const fd = openSync(archive, 'r');
    const header = Buffer.alloc(512);
    const links: Link[] = [];
    // The pax header of the next entry: its path and link target when they do not fit in the ustar header
    let pax: Record<string, string> = {};
    for (let at = 0; readSync(fd, header, 0, 512, at) === 512 && header[0] !== 0;) {
        const field = (start: number, length: number) => header.toString('utf8', start, start + length)
            .replace(/\0.*$/s, '');
        const size = parseInt(field(124, 12).trim() || '0', 8);
        const type = field(156, 1);
        const start = at + 512;
        at = start + Math.ceil(size / 512) * 512;
        if (type === 'x') {
            const records = Buffer.alloc(size);
            readSync(fd, records, 0, size, start);
            pax = Object.fromEntries([...records.toString('utf8').matchAll(/^\d+ ([^=]+)=(.*)$/gm)]
                .map(m => [m[1], m[2]]));
            continue;
        }
        const name = pax.path ?? [field(345, 155), field(0, 100)].filter(Boolean).join('/');
        const dest = path.join(to, name);
        if (type === '2')
            links.push({ dest, target: pax.linkpath ?? field(157, 100) });
        else if (type === '5')
            mkdirSync(dest, { recursive: true });
        else if (type === '0' || type === '') {
            mkdirSync(path.dirname(dest), { recursive: true });
            const mode = parseInt(field(100, 8).trim() || '644', 8);
            await pipeline(size ? createReadStream('', { fd, start, end: start + size - 1, autoClose: false })
                : Readable.from([]), createWriteStream(dest, { mode }));
        }
        pax = {};
    }
    closeSync(fd);
    makeLinks(links);
}

/** Makes the links: a hard link to a file target, a junction (Windows) or symbolic link to a folder. A target may be
 *  another of the links, so each pass makes those whose targets exist. Links whose targets never appear are left
 *  out: on Linux some point into a package the build does not need (the profiler's) or to files no package has,
 *  which pip's install leaves dangling. */
function makeLinks(links: readonly Link[]) {
    let pending = links.map(l => ({ ...l, target: l.target.replaceAll('\\', '/') }));
    while (pending.length) {
        const left = pending.filter(({ dest, target }) => {
            mkdirSync(path.dirname(dest), { recursive: true });
            // (resolved from the real folder, as the system would, in case the path goes through a folder link)
            const full = path.resolve(realpathSync(path.dirname(dest)), target);
            if (!existsSync(full))
                return true;
            rmSync(dest, { force: true });
            if (statSync(full).isDirectory())
                symlinkSync(process.platform === 'win32' ? full : target, dest, 'junction');
            else
                linkSync(full, dest);
            return false;
        });
        if (left.length === pending.length) {
            console.log(`Left out ${left.length} links to files that no downloaded package has.`);
            return;
        }
        pending = left;
    }
}
