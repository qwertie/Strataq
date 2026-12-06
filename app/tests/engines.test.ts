import { mkdir, mkdtemp, rm, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { getEngine, getPackArch } from '../src/base/engines.ts';
import { findEngineBuild, getBuildRuntime } from '../src/engine/builds.ts';
import { parseSettingsListing } from '../src/engine/engine-help.ts';
import { findPackArch, findPackGguf, getEngineCommand } from '../src/engine/launch.ts';

describe('getEngine', () => {
    it('picks the engine of the preset\'s arch, else of the family its engine program\'s name implies', () => {
        expect(getEngine({ arch: 'qwen35moe' }).name).toBe('strata-q36');
        expect(getEngine({ arch: 'deepseek41' }).name).toBe('strata-ds41');
        expect(getEngine({ exe: './engine-dsv41/strata-dsv41.exe' }).name).toBe('strata-ds41');
        expect(getEngine({ exe: './build/strata-q36.exe' }).name).toBe('strata-q36');
        expect(getEngine({ exe: './build/strata-q36.exe', arch: 'qwen4exp' }).name).toBe('strata-q38');
        expect(getEngine({}).name).toBe('strata-q38');
    });
});

describe('with a temporary folder', () => {
    let folder: string;
    beforeEach(async () => {
        folder = await mkdtemp(path.join(tmpdir(), 'strataq-engines-'));
    });
    afterEach(async () => {
        await rm(folder, { recursive: true, force: true });
    });

    it('tells a pack\'s model from the files in it', async () => {
        expect(getPackArch(['dense.bin', 'index.txt', 'native_experts.txt', 'tokenizer'])).toBe('qwen4exp');
        expect(getPackArch(['ds4.txt', 'engram.bin', 'tensors.txt', 'tokenizer'])).toBe('deepseek41');
        expect(getPackArch(['tokenizer'])).toBeUndefined();

        await makeFiles(folder, ['packs/ds/ds4.txt', 'packs/ds/tensors.txt', 'packs/other/readme.txt']);
        const entry = (pack?: string) => ({ name: 'p', file: path.join(folder, 'strata-p.json'),
            preset: { args: pack ? ['--pack', pack] : [] } });
        expect(await findPackArch(entry('packs/ds'))).toBe('deepseek41');
        expect(await findPackArch(entry('packs/other'))).toBeNull();
        expect(await findPackArch(entry('packs/missing'))).toBeNull();
        expect(await findPackArch(entry())).toBeUndefined();
    });

    it('finds the GGUF file a pack was made from, by its name and size', async () => {
        const shard = 'Test-00001-of-00002.gguf';
        await mkdir(path.join(folder, 'data/packs/q'), { recursive: true });
        await writeFile(path.join(folder, 'data/packs/q/conversions.json'),
            JSON.stringify({ source_shards: [{ name: shard, size: 4 }, { name: 'Test-00002.gguf', size: 9 }] }));
        await mkdir(path.join(folder, 'data/models/other'), { recursive: true });
        await writeFile(path.join(folder, `data/models/other/${shard}`), 'too long');   // (another size)
        const entry = { name: 'p', file: path.join(folder, 'strata-p.json'),
            preset: { args: ['--pack', 'data/packs/q'] } };
        expect(await findPackGguf(entry)).toBeUndefined();
        await mkdir(path.join(folder, 'data/models/Q'), { recursive: true });
        await writeFile(path.join(folder, `data/models/Q/${shard}`), 'GGUF');
        expect(await findPackGguf(entry)).toBe(path.join(folder, `data/models/Q/${shard}`));
    });

    it('finds the newest build of an engine in the checkout\'s build folders', async () => {
        const exe = process.platform === 'win32' ? '.exe' : '';
        const copies = ['build-hip-win', 'engine/build/hip-release', 'engine/build-cuda/Release', 'other']
            .map(f => `${f}/strata-q38${exe}`);
        await makeFiles(folder, copies);
        expect(findEngineBuild('strata-ds41', folder)).toBeUndefined();
        for (const [i, file] of copies.entries()) {
            const time = new Date(Date.UTC(2026, 0, 1 + (i === 2 ? 9 : i)));
            await utimes(path.join(folder, file), time, time);
        }
        // "other" is not a build folder, so its newer copy does not count
        await utimes(path.join(folder, copies[3]), new Date(2027, 0), new Date(2027, 0));
        expect(findEngineBuild('strata-q38', folder)?.exe).toBe(path.join(folder, copies[2]));
        await utimes(path.join(folder, copies[1]), new Date(2026, 5), new Date(2026, 5));
        expect(findEngineBuild('strata-q38', folder)).toMatchObject({ exe: path.join(folder, copies[1]),
            libDirs: [] });
    });

    it('takes a HIP build\'s backend and ROCm library folder from its CMakeCache.txt', async () => {
        const lib = process.platform === 'win32' ? 'bin' : 'lib';
        const hip = (compiler: string) =>
            getBuildRuntime(`STRATA_ENABLE_HIP:BOOL=ON\nCMAKE_HIP_COMPILER:STRING=${compiler}\n`);
        expect(hip('C:/sdk/_rocm_sdk_devel/lib/llvm/bin/clang++.exe'))
            .toEqual({ backend: 'hip', libDirs: [path.join('C:/sdk/_rocm_sdk_devel', lib)] });
        expect(hip('/opt/rocm/llvm/bin/clang++')).toEqual({ backend: 'hip', libDirs: [path.join('/opt/rocm', lib)] });
        expect(hip('C:/Program Files/AMD/ROCm/6.2/bin/clang++.exe').libDirs)
            .toEqual([path.join('C:/Program Files/AMD/ROCm/6.2', lib)]);
        expect(getBuildRuntime('STRATA_ENABLE_HIP:BOOL=OFF\nSTRATA_ENABLE_CUDA:BOOL=ON\n')).toEqual({ libDirs: [] });
        expect(getBuildRuntime('')).toEqual({ libDirs: [] });
    });

    it('starts a preset\'s own engine program when it names one', () => {
        const command = getEngineCommand({ name: 'p', file: path.join(folder, 'strata-p.json'),
            preset: { exe: 'bin/strata-q38.exe', lib_dirs: ['rocm'] } }, folder);
        expect(command.exe).toBe(path.join(folder, 'bin/strata-q38.exe'));
        expect(Object.values(command.env).some(v => v?.startsWith(path.join(folder, 'rocm')))).toBe(true);
    });

    it('gives DeepSeek\'s engine a value after --vision', () => {
        const args = ['--vision', '--max-context', '8192'];
        const start = (arch: string) => getEngineCommand({ name: 'p', file: path.join(folder, 'strata-p.json'),
            preset: { exe: 'e.exe', arch, args } }, folder).args;
        expect(start('deepseek41')).toEqual(['--vision', 'on', '--max-context', '8192']);
        expect(start('qwen38')).toEqual(args);
        args.splice(1, 0, 'off');
        expect(start('deepseek41')).toEqual(['--vision', 'off', '--max-context', '8192']);
    });
});

/** Creates empty files, and their folders, under `root`. */
async function makeFiles(root: string, files: string[]) {
    for (const file of files) {
        await mkdir(path.dirname(path.join(root, file)), { recursive: true });
        await writeFile(path.join(root, file), '');
    }
}

describe('parseSettingsListing', () => {
    it('reads the engine\'s settings, one per tab-separated line, and skips other lines', () => {
        const text = 'ds4-async-t\tint\tdefault\t0\tSets the largest window. Default 8.\r\n'
            + 'rows\tint\tdefault\t1\tSets the rows.\nstrata-ds41: a warning\n'
            + 'x\tcolour\tdefault\t0\tan unknown kind\n'
            + 'x\tint\tdefault\t2\tan invalid live flag\n'
            + '\tint\tdefault\t0\tan empty name\n';
        expect(parseSettingsListing(text)).toEqual([
            { name: 'ds4-async-t', kind: 'int', status: 'default', live: false,
                doc: 'Sets the largest window. Default 8.' },
            { name: 'rows', kind: 'int', status: 'default', live: true, doc: 'Sets the rows.' },
        ]);
    });
});
