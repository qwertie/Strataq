/**
 *  Makes "hollow" copies of downloads of the catalog (data/downloadable-models.json), to check that Strataq's pack
 *  builder and an engine take every pack of a model without downloading hundreds of GB. Each file of a pack gets its
 *  real name, size and header (metadata and tensor list, read from Hugging Face by byte ranges at the file's pinned
 *  commit), and zeros where the tensors' data would be, in a sparse file that takes disk space only for the header.
 *  The engine reads the zeros as weights, so its answers are nonsense, but loading a pack and answering exercises
 *  every tensor type and layout in it.
 *
 *      node scripts/hollow-download.ts <family> <pack...|--all> --to DIR [--addons pictures,drafter]
 *          [--exe FILE [--lib-dir DIR] [--logs DIR] [-- engine arguments]]
 *
 *  The files go where the Models tab's downloads put them: DIR/<family>/<pack>, and the add-ons that --addons names
 *  (none by default) in DIR/<family>/<family>-shared. It refuses a folder whose file system has no sparse files, and
 *  never replaces a file that is there already (delete old hollow files first).
 *
 *  With --exe, it runs each pack through that engine program, one pack at a time: makes the pack hollow, loads it as
 *  the server does (making the engine's pack beside it and starting the engine), waits for the experts, asks for a
 *  short answer (8 tokens), records PASS if tokens came back or FAIL with the error, unloads it, and deletes the
 *  hollow files and the engine's pack before the next pack. It prints a table of the results at the end and exits
 *  with 1 if any pack failed. --lib-dir (repeatable) puts a folder of the engine's libraries on PATH (Windows) or
 *  LD_LIBRARY_PATH, before the ROCm folder that the build's CMakeCache.txt names, if any. The engine's logs go in
 *  --logs (default: ./hollow-logs). Arguments after `--` go to the engine (default: --max-context 8192), with
 *  --save-on-shutdown off.
 *
 *  HF_TOKEN, if set, is sent for gated repositories.
 */
import { readFileSync } from 'node:fs';
import { mkdir, rm, rmdir, statfs } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';

import { getArg, setArg, type ModelConfig } from '../src/base/model-configs.ts';
import { planDownloads, readCatalog } from '../src/downloads/catalog.ts';
import type { NewDownload } from '../src/downloads/queue.ts';
import { fetchBytes, retryRequest } from '../src/downloads/transfer.ts';
import { getBuildRuntime } from '../src/engine/builds.ts';
import { getPackFolder } from '../src/packs/packs.ts';
import { LoadedModel } from '../src/server/model.ts';
import { getCheckoutEngineFolders } from '../src/server/user-folders.ts';
import { generateAnswer, getGreedyKeys } from './common/engine-runs.ts';
import { checkSparseFiles, makeHollowGguf } from './hollow/files.ts';

/** The catalog of downloads. */
const CATALOG = path.resolve(import.meta.dirname, '../../data/downloadable-models.json');
/** What the engine is asked, and the most tokens of its answer. */
const PROMPT = 'Say OK.', ANSWER_TOKENS = 8;
/** The engine's conversation limit unless the engine arguments set one: small, as one short answer needs little. */
const MAX_CONTEXT = '8192';

/** How a pack's run through the engine went: `error` is undefined if it passed, else why it failed. */
type RunResult = { pack: string; error?: string };

async function main() {
    const dash = process.argv.indexOf('--', 2);
    const { values: o, positionals: [familyId, ...packIds] } = parseArgs({
        args: process.argv.slice(2, dash < 0 ? undefined : dash), allowPositionals: true,
        options: {
            all: { type: 'boolean', default: false },
            to: { type: 'string' },
            addons: { type: 'string', default: '' },
            exe: { type: 'string' },
            'lib-dir': { type: 'string', multiple: true, default: [] },
            logs: { type: 'string', default: path.resolve('hollow-logs') },
        },
    });
    const engineArgs = dash < 0 ? [] : process.argv.slice(dash + 1);
    if (!familyId || !o.to || o.all === packIds.length > 0) {
        // The usage is this file's first comment
        console.log(readFileSync(import.meta.filename, 'utf8').split('*/')[0]
            .replace(/^\/\*\*\n|^ \*(?: {1,2})?/gm, ''));
        process.exit(1);
    }
    const catalog = await readCatalog(CATALOG);
    const family = catalog.families.find(f => f.id === familyId);
    if (!family)
        throw new Error(`The catalog has no family "${familyId}": ${catalog.families.map(f => f.id).join(', ')}`);
    const to = path.resolve(o.to);
    const addons = o.addons.split(',').filter(Boolean).map(kind => {
        const addon = family.addons.find(a => a.kind === kind);
        if (!addon)
            throw new Error(`${family.title} has no ${kind} add-on: ${family.addons.map(a => a.kind).join(', ')}`);
        return addon.kind;
    });
    await mkdir(to, { recursive: true });
    await checkSparseFiles(to);
    const results: RunResult[] = [];
    let shared: NewDownload[] = [];
    for (const pack of o.all ? family.packs.map(p => p.id) : packIds) {
        const [download, ...addonDownloads] = planDownloads(catalog, { family: family.id, pack, addons }, to);
        shared = addonDownloads;
        console.log(`\n${download.title}: ${await getFreeGB(to)} GB free`);
        for (const d of [download, ...addonDownloads])
            await makeHollow(d);
        console.log(`  hollow in ${download.folder}: ${await getFreeGB(to)} GB free`);
        if (!o.exe)
            continue;
        const error = await runPack(download.modelFile!, path.resolve(o.exe), o['lib-dir'], engineArgs, o.logs);
        results.push({ pack, error });
        console.log(error ? `  FAIL: ${error}` : '  PASS');
        await deleteHollow(download);
        console.log(`  deleted: ${await getFreeGB(to)} GB free`);
    }
    if (!o.exe)
        return;
    for (const d of shared)
        await deleteHollow(d);
    console.log(`\n${family.title} with ${o.exe}:`);
    for (const { pack, error } of results)
        console.log(`  ${pack.padEnd(12)} ${error ? `FAIL  ${error.split('\n')[0]}` : 'PASS'}`);
    process.exitCode = results.some(r => r.error) ? 1 : 0;
}

/** Makes the hollow copies of the files of `download`, each read at its link. */
async function makeHollow(download: NewDownload) {
    for (const item of download.items) {
        if (!('link' in item) || !/\.gguf$/i.test(item.file))
            throw new Error(`${item.file}: only GGUF files can be made hollow`);
        const { url, size } = item.link;
        await mkdir(path.dirname(item.file), { recursive: true });
        const header = await makeHollowGguf(item.file, size,
            length => retryRequest(() => fetchBytes(url, 0, length)));
        console.log(`  ${path.basename(item.file)}: ${(size / 1e9).toFixed(1)} GB, header ${header} bytes`);
    }
}

/** Deletes the hollow copies of the files of `download`, the engine's pack of its model if it has one, and their
 *  folders if nothing else is in them. */
async function deleteHollow(download: NewDownload) {
    for (const item of download.items)
        await rm(item.file, { force: true });
    const enginePack = download.modelFile && getPackFolder(download.modelFile);
    if (enginePack)
        await rm(enginePack, { recursive: true, force: true });
    for (const folder of [...enginePack ? [path.dirname(enginePack)] : [], download.folder])
        await rmdir(folder).catch(() => {});
}

/** Loads the model whose first file is `modelFile` with the engine program `exe`, waits for its experts, asks for a
 *  short answer and unloads it. Gets undefined if tokens came back, else why not. */
async function runPack(modelFile: string, exe: string, libDirs: string[], engineArgs: string[], logs: string)
    : Promise<string | undefined> {
    let args = setArg(engineArgs, '--save-on-shutdown', 'off');
    if (getArg(args, '--max-context') === undefined)
        args = setArg(args, '--max-context', MAX_CONTEXT);
    const build = readBuildRuntime(exe);
    const config: ModelConfig = { model: modelFile, exe, args, lib_dirs: [...libDirs, ...build.libDirs],
        ...build.backend && { backend: build.backend } };
    const name = `hollow-${path.basename(path.dirname(modelFile))}`;
    let model: LoadedModel | undefined;
    await mkdir(logs, { recursive: true });
    try {
        model = await LoadedModel.load({ name, file: path.join(logs, `${name}.json`), config }, logs,
            getCheckoutEngineFolders(), line => console.log(`  ${line}`));
        console.log(`  waited ${(await model.engine.waitForExperts()).toFixed(1)} s for the experts`);
        const { text, stats } = await generateAnswer(model, PROMPT, ANSWER_TOKENS, getGreedyKeys(model));
        console.log(`  answer: ${JSON.stringify(text)} (${stats.produced} tokens)`);
        return stats.produced ? undefined : 'no tokens came back';
    } catch (e) {
        return (e as Error).message;
    } finally {
        await model?.unload();
    }
}

/** Gets what the engine program `exe` needs at run time from its build's CMakeCache.txt, if it is in a build
 *  folder. */
function readBuildRuntime(exe: string): ReturnType<typeof getBuildRuntime> {
    try {
        return getBuildRuntime(readFileSync(path.join(path.dirname(exe), 'CMakeCache.txt'), 'utf8'));
    } catch {
        return { libDirs: [] };
    }
}

/** Gets the free space of the drive of `folder`, in GB. */
async function getFreeGB(folder: string): Promise<string> {
    const disk = await statfs(folder);
    return (disk.bavail * disk.bsize / 1e9).toFixed(1);
}

void main();
