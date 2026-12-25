import { mkdir, mkdtemp, rm, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { APP_CONTRACT, ENGINE_MANIFEST, findEngineOfProgram, getEngine, getPackArch, getRenamedProgram,
    isReplacedProgram, type EngineManifest } from '../src/base/engines.ts';
import { type ModelConfig } from '../src/base/model-configs.ts';
import { findEngineBuild, getBuildRuntime, type EngineFolders } from '../src/engine/builds.ts';
import { parseSettingsListing } from '../src/engine/engine-help.ts';
import { findPackArch, findPackGguf, findUtilProgram, getEngineCommand, getMigratedConfig }
    from '../src/engine/launch.ts';
import { findMissingBuildTools } from '../src/server/build-window.ts';

const checkResult = vi.hoisted(() => {
    const result: { error: Error | null; stdout: string; stderr: string } = { error: null, stdout: '', stderr: '' };
    return result;
});

vi.mock('node:child_process', async importOriginal => {
    const original = await importOriginal<typeof import('node:child_process')>();
    return { ...original, execFile: vi.fn((_exe: string, _args: string[], _options: object,
        callback: (error: Error | null, stdout: string, stderr: string) => void) => {
        callback(checkResult.error, checkResult.stdout, checkResult.stderr);
        return new original.ChildProcess();
    }) };
});

describe('findMissingBuildTools', () => {
    beforeEach(() => Object.assign(checkResult, { error: null, stdout: '', stderr: '' }));

    it('accepts a successful check', async () => {
        checkResult.stdout = 'Everything needed to build is here.\n';
        expect(await findMissingBuildTools('checkout')).toBeUndefined();
    });

    it('keeps missing tools from a check that exits with failure', async () => {
        checkResult.error = new Error('Exit code 1');
        checkResult.stdout = 'Missing [cuda] Install CUDA.\r\nMissing [vs] Install C++ tools.\r\n';
        expect(await findMissingBuildTools('checkout'))
            .toMatchObject({ missing: ['Install CUDA.', 'Install C++ tools.'] });
    });

    it('reports a failed check instead of treating it as ready to build', async () => {
        checkResult.error = new Error('Exit code 1');
        checkResult.stderr = 'The build script could not be opened.';
        await expect(findMissingBuildTools('checkout')).rejects.toThrow(checkResult.stderr);
        checkResult.stderr = '';
        await expect(findMissingBuildTools('checkout')).rejects.toThrow('Exit code 1');
    });
});

describe('getEngine', () => {
    it('picks the engine by the configured arch, else the family implied by the program name', () => {
        expect(getEngine({ arch: 'qwen35moe' }).name).toBe('strata-qwen4');
        expect(getEngine({ arch: 'qwen35moe', exe: 'C:\\q36\\strata-q36.exe' }).name).toBe('strata-qwen4');
        expect(getEngine({ arch: 'qwen35moe', exe: './build/strata-qwen4-base.exe' }).name).toBe('strata-qwen4');
        expect(getEngine({ arch: 'deepseek41' }).name).toBe('strata-ds41');
        expect(getEngine({ exe: './engine-dsv41/strata-dsv41.exe' }).name).toBe('strata-ds41');
        expect(getEngine({ exe: './build/strata-q36.exe' }).name).toBe('strata-qwen4');
        expect(getEngine({ exe: './build/strata-q36.exe', arch: 'qwen4exp' }).name).toBe('strata-qwen4');
        expect(getEngine({ arch: 'nemochonk' }).name).toBe('strata-nemochonk');
        expect(getEngine({ exe: './build/strata-nemochonk.exe' }).name).toBe('strata-nemochonk');
        expect(getEngine({ arch: 'muse-glimmer' }).name).toBe('strata-glimmer');
        expect(getEngine({ exe: './build/strata-glimmer.exe' }).name).toBe('strata-glimmer');
        expect(getEngine({}).name).toBe('strata-qwen4');
        expect(getEngine({ exe: './build/strata-q38.exe' }).name).toBe('strata-qwen4');
    });

    it('knows engine programs by their former names too', () => {
        expect(findEngineOfProgram('C:\\x\\strata-q38.exe')?.name).toBe('strata-qwen4');
        expect(findEngineOfProgram('/x/strata-ds41')?.name).toBe('strata-ds41');
        expect(findEngineOfProgram('/x/strata-q38-old')).toBeUndefined();
        expect(getRenamedProgram('C:\\strata-q38\\strata-q38.exe')).toBe('C:\\strata-q38\\strata-qwen4.exe');
        expect(getRenamedProgram('/x/strata-q38')).toBe('/x/strata-qwen4');
        expect(getRenamedProgram('/x/strata-ds41')).toBe('/x/strata-ds41');
        expect(getRenamedProgram('/strata-q38/custom.exe')).toBe('/strata-q38/custom.exe');
        expect(getRenamedProgram('strata-q38.EXE')).toBe('strata-qwen4.EXE');
        expect(findEngineOfProgram('/strata-q38/custom.exe')).toBeUndefined();
        expect(findEngineOfProgram('/x/strata-q36.exe')?.name).toBe('strata-qwen4');
        expect(isReplacedProgram('/x/strata-q36.exe') && !isReplacedProgram('/x/strata-q38.exe')).toBe(true);
        expect(getRenamedProgram('/x/strata-q36.exe')).toBe('/x/strata-q36.exe');
        // Windows file names ignore case
        expect(isReplacedProgram('C:\\X\\STRATA-Q36.EXE') && isReplacedProgram('C:\\x\\Strata-Q36.exe')).toBe(true);
        expect(getRenamedProgram('C:\\x\\Strata-Q38.exe')).toBe('C:\\x\\strata-qwen4.exe');
    });
});

describe('getMigratedConfig', () => {
    it("runs a strata-q36 configuration's model on strata-qwen4, without the options strata-qwen4 does not take", () => {
        const old: ModelConfig = { exe: 'C:\\q36\\Strata-Q36.exe', arch: 'qwen35moe', args: ['--model', 'M.gguf',
            '--max-context', '8192', '--no-graph', '--mtp', '4', '--expert-vram', '20'] };
        expect(getMigratedConfig(old)).toEqual({ arch: 'qwen35moe', model: 'M.gguf',
            args: ['--model', 'M.gguf', '--max-context', '8192'] });
        expect(getMigratedConfig({ ...old, model: 'N.gguf' }).model).toBe('N.gguf');
        const current: ModelConfig = { exe: './strata-qwen4.exe', args: ['--mtp', 'dir'] };
        expect(getMigratedConfig(current)).toBe(current);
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
            config: { args: pack ? ['--pack', pack] : [] } });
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
            config: { args: ['--pack', 'data/packs/q'] } };
        expect(await findPackGguf(entry)).toBeUndefined();
        await mkdir(path.join(folder, 'data/models/Q'), { recursive: true });
        await writeFile(path.join(folder, `data/models/Q/${shard}`), 'GGUF');
        expect(await findPackGguf(entry)).toBe(path.join(folder, `data/models/Q/${shard}`));
    });

    it('finds the newest build of an engine in the checkout\'s build folders', async () => {
        const exe = process.platform === 'win32' ? '.exe' : '';
        const copies = ['build-hip-win', 'engine/build/hip-release', 'engine/build-cuda/Release', 'other']
            .map(f => `${f}/strata-qwen4${exe}`);
        await makeFiles(folder, copies);
        expect(findBuild('strata-ds41')).toBeUndefined();
        for (const [i, file] of copies.entries()) {
            const time = new Date(Date.UTC(2026, 0, 1 + (i === 2 ? 9 : i)));
            await utimes(path.join(folder, file), time, time);
        }
        // "other" is not a build folder, so its newer copy does not count
        await utimes(path.join(folder, copies[3]), new Date(2027, 0), new Date(2027, 0));
        expect(findBuild('strata-qwen4')?.exe).toBe(path.join(folder, copies[2]));
        await utimes(path.join(folder, copies[1]), new Date(2026, 5), new Date(2026, 5));
        expect(findBuild('strata-qwen4')).toMatchObject({ exe: path.join(folder, copies[1]),
            libDirs: [] });
    });

    it('finds downloaded engines without a checkout and compares them with local builds', async () => {
        const exe = `strata-qwen4${process.platform === 'win32' ? '.exe' : ''}`;
        const downloaded = path.join(folder, 'downloads', 'package', exe);
        const local = path.join(folder, 'engine', 'build', 'cuda-release', exe);
        await makeFiles(folder, [path.relative(folder, downloaded), path.relative(folder, local),
            'engine/src/common/a.cpp']);
        await writeManifest(path.dirname(downloaded), { release: 'v2', backend: 'cuda', appContract: APP_CONTRACT });
        await utimes(downloaded, new Date(2026, 1), new Date(2026, 1));
        await utimes(local, new Date(2026, 0), new Date(2026, 0));
        expect(findEngineBuild('strata-qwen4', { downloads: path.join(folder, 'downloads'),
            gpuLibraries: path.join(folder, 'gpu-libraries') }))
            .toEqual({ exe: downloaded, builtAt: new Date(2026, 1).getTime(), libDirs: [] });
        expect(findBuild('strata-qwen4')).toEqual({ exe: downloaded,
            builtAt: new Date(2026, 1).getTime(), libDirs: [] });
        await utimes(local, new Date(2099, 0), new Date(2099, 0));
        expect(findBuild('strata-qwen4')?.exe).toBe(local);
    });

    it('ignores a downloaded package that does not fit the app', async () => {
        const exe = `strata-qwen4${process.platform === 'win32' ? '.exe' : ''}`;
        await makeFiles(folder, [`downloads/package/${exe}`]);
        for (const appContract of [undefined, APP_CONTRACT + 1]) {
            await writeManifest(path.join(folder, 'downloads/package'),
                { release: 'v2', backend: 'cuda', appContract });
            expect(findBuild('strata-qwen4')).toBeUndefined();
        }
        await writeManifest(path.join(folder, 'downloads/package'),
            { release: 'v2', backend: 'cuda', appContract: APP_CONTRACT });
        expect(findBuild('strata-qwen4')?.exe).toBe(path.join(folder, 'downloads/package', exe));
    });

    it('uses an older utility when the newest package lacks GPU libraries', async () => {
        const exe = `strataq-util${process.platform === 'win32' ? '.exe' : ''}`;
        const older = `engine/build/cuda-release/${exe}`, newer = `downloads/package/${exe}`;
        await makeFiles(folder, [older, newer]);
        await writeManifest(path.join(folder, 'downloads/package'), {
            release: 'test', backend: 'cuda', appContract: APP_CONTRACT, gpuLibraries: [{ vendor: 'cuda',
                version: '99.0', names: ['strataq-test-missing-library'], libDir: '', archives: [] }],
        });
        await utimes(path.join(folder, older), new Date(2026, 0), new Date(2026, 0));
        await utimes(path.join(folder, newer), new Date(2026, 1), new Date(2026, 1));
        expect(findBuild('strataq-util')?.missingLibraries).toBeTruthy();
        expect(findUtilProgram(getFolders())?.exe).toBe(path.join(folder, older));
        await rm(path.join(folder, older));
        expect(findUtilProgram(getFolders())).toBeUndefined();
    });

    it('says when the checkout\'s engine source changed after the build', async () => {
        const exe = `engine/build/cuda-release/strata-qwen4${process.platform === 'win32' ? '.exe' : ''}`;
        await makeFiles(folder, [exe, 'engine/src/common/a.cpp']);
        await utimes(path.join(folder, exe), new Date(2026, 0), new Date(2026, 0));
        expect(findBuild('strata-qwen4')?.isOlderThanSource).toBe(true);
        await utimes(path.join(folder, exe), new Date(2099, 0), new Date(2099, 0));
        expect(findBuild('strata-qwen4')?.isOlderThanSource).toBeUndefined();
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

    it('starts a model configuration\'s own engine program when it names one', () => {
        const command = getEngineCommand({ name: 'p', file: path.join(folder, 'strata-p.json'),
            config: { exe: 'bin/strata-qwen4.exe', lib_dirs: ['rocm'] } }, folder, getFolders());
        expect(command.exe).toBe(path.join(folder, 'bin/strata-qwen4.exe'));
        expect(Object.values(command.env).some(v => v?.startsWith(path.join(folder, 'rocm')))).toBe(true);
    });

    it('starts the renamed engine if built when the model configuration names the old program', async () => {
        const exe = process.platform === 'win32' ? '.exe' : '';
        const getExe = (config: ModelConfig) => getEngineCommand({ name: 'p', file: path.join(folder, 'strata-p.json'),
            config }, folder, getFolders()).exe;
        await mkdir(path.join(folder, 'bin'));
        await writeFile(path.join(folder, 'bin', `strata-q38${exe}`), '');
        expect(getExe({ exe: `bin/strata-q38${exe}` })).toBe(path.join(folder, 'bin', `strata-q38${exe}`));
        await writeFile(path.join(folder, 'bin', `strata-qwen4${exe}`), '');
        expect(getExe({ exe: `bin/strata-q38${exe}` })).toBe(path.join(folder, 'bin', `strata-qwen4${exe}`));
    });

    it('starts the newest strata-qwen4 build when the model configuration names strata-q36, which it replaced',
        async () => {
            const exe = process.platform === 'win32' ? '.exe' : '';
            const build = path.join(folder, 'engine', 'build', 'cuda-release', `strata-qwen4${exe}`);
            await mkdir(path.dirname(build), { recursive: true });
            await writeFile(build, '');
            await writeFile(path.join(folder, `strata-q36${exe}`), '');
            const command = getEngineCommand({ name: 'p', file: path.join(folder, 'p.json'),
                config: { exe: `strata-q36${exe}`, arch: 'qwen35moe' } }, folder, getFolders());
            expect(command.exe).toBe(build);
        });

    it('gives DeepSeek\'s engine a value after --vision', () => {
        const args = ['--vision', '--max-context', '8192'];
        expect(getArgs({ arch: 'deepseek41', args })).toEqual(['--vision', 'on', '--max-context', '8192']);
        expect(getArgs({ arch: 'qwen38', args })).toEqual(args);
        args.splice(1, 0, 'off');
        expect(getArgs({ arch: 'deepseek41', args })).toEqual(['--vision', 'off', '--max-context', '8192']);
    });

    it('splits layers over GPUs as the configured layer_split says, unless its args decide', () => {
        const split: ModelConfig = { gpu: [0, 1], layer_split: '8' };
        expect(getArgs(split)).toEqual(['--layer-split', '8']);
        expect(getArgs({ gpu: '0, 1,2', layer_split: [24, 36] })).toEqual(['--layer-split', '24,36']);
        expect(getArgs({ gpu: '0,1' })).toEqual(['--layer-split', 'auto']);
        expect(getArgs({ gpu: [0, 1], layer_split: 'Auto' })).toEqual(['--layer-split', 'auto']);
        expect(getArgs({ gpu: [0, 1], layer_split: ' +8 ' })).toEqual(['--layer-split', '8']);
        expect(getArgs({ gpu: 1, layer_split: '8' })).toEqual([]);
        expect(getArgs({ ...split, args: ['--layer-split', '12'] })).toEqual(['--layer-split', '12']);
        expect(getArgs({ ...split, args: ['--peer-device', '1'] })).toEqual(['--peer-device', '1']);
        for (const bad of ['24,16', '1', 'x', [24, 12]])
            expect(() => getArgs({ gpu: [0, 1, 2], layer_split: bad })).toThrow(/rising number/);
        for (const bad of [[], '1', '8.5', '9007199254740993'])
            expect(() => getArgs({ gpu: [0, 1], layer_split: bad })).toThrow(/rising number/);
    });

    it('lets the model configuration\'s "parallel" requests decode together, unless its args set the batch', () => {
        expect(getArgs({ parallel: 4 })).toEqual(['--batch', '4']);
        expect(getArgs({ parallel: 1 })).toEqual([]);
        expect(getArgs({ parallel: 2.5 })).toEqual([]);
        expect(getArgs({ parallel: 4, args: ['--slots', '2'] })).toEqual(['--slots', '2']);
        expect(getArgs({ parallel: 4, gpu: [0, 1], args: ['--batch', '2'] }))
            .toEqual(['--batch', '2', '--layer-split', 'auto']);
    });

    it('starts without the drafter when the model configuration\'s "mtp" or "drafting" turns it off', () => {
        const args = ['--mtp', 'mtp.gguf', '--drafter', 'auto', '--lookup-chain', '3'];
        expect(getArgs({ args })).toEqual(args);
        expect(getArgs({ args, mtp: false })).toEqual(['--drafter', 'off', '--lookup-chain', '3']);
        expect(getArgs({ args, drafting: 'off' }))
            .toEqual(['--drafter', 'off', '--lookup-chain', '3', '--lookahead', '0']);
        expect(getArgs({ args: ['--spec-min-p', '0.1'], mtp: false, arch: 'deepseek41' }))
            .toEqual(['--drafter', 'off', '--lookahead', '0', '--dspark', 'none']);
    });

    /** Gets the engine folders of a checkout in the temporary folder. */
    function getFolders(): EngineFolders {
        return { checkout: folder, downloads: path.join(folder, 'downloads'),
            gpuLibraries: path.join(folder, 'gpu-libraries') };
    }

    /** Finds the newest build of `program` in the temporary folder's checkout. */
    function findBuild(program: string) {
        return findEngineBuild(program, getFolders());
    }

    /** Gets the arguments the engine of `config`, with a program of its own in the temporary folder, starts with. */
    function getArgs(config: ModelConfig): string[] {
        return getEngineCommand({ name: 'p', file: path.join(folder, 'strata-p.json'),
            config: { exe: 'e.exe', ...config } }, folder, getFolders()).args;
    }
});

/** Creates empty files, and their folders, under `root`. */
async function makeFiles(root: string, files: string[]) {
    for (const file of files) {
        await mkdir(path.dirname(path.join(root, file)), { recursive: true });
        await writeFile(path.join(root, file), '');
    }
}

/** Writes the manifest of an engine package into its folder `folder`. */
async function writeManifest(folder: string, manifest: EngineManifest) {
    await writeFile(path.join(folder, ENGINE_MANIFEST), JSON.stringify(manifest));
}

describe('parseSettingsListing', () => {
    it('reads the engine\'s settings, one per tab-separated line, and skips other lines', () => {
        const text = 'ds4-async-t\tint\tdefault\t0\tSets the largest window. Default 8.\t8\r\n'
            + 'rows\tint\tdefault\t1\tSets the rows.\nstrata-ds41: a warning\n'
            + 'pause-dir\ttext\tdefault\t0\tSets the folder.\t\n'
            + 'x\tcolour\tdefault\t0\tan unknown kind\n'
            + 'x\tint\tdefault\t2\tan invalid live flag\n'
            + '\tint\tdefault\t0\tan empty name\n';
        expect(parseSettingsListing(text)).toEqual([
            { name: 'ds4-async-t', kind: 'int', status: 'default', live: false,
                doc: 'Sets the largest window. Default 8.', default: '8' },
            { name: 'rows', kind: 'int', status: 'default', live: true, doc: 'Sets the rows.' },
            { name: 'pause-dir', kind: 'text', status: 'default', live: false, doc: 'Sets the folder.' },
        ]);
    });
});
