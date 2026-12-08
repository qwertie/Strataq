import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

import {
    getArg, getModelConfigFileName, getModelConfigWithEnv, getNewModelConfigName, setArg,
} from '../src/base/model-configs.ts';
import { ModelConfigStore } from '../src/server/model-config-store.ts';

describe('getArg and setArg', () => {
    it('read and replace a flag in place', () => {
        const args = ['--pack', 'P', '--rows', '4', '--vision'];
        expect(getArg(args, '--rows')).toBe('4');
        expect(getArg(args, '--vision')).toBe(true);
        expect(getArg(args, '--gpu-mib')).toBeUndefined();
        expect(setArg(args, '--rows', '6')).toEqual(['--pack', 'P', '--rows', '6', '--vision']);
        expect(setArg(args, '--rows', undefined)).toEqual(['--pack', 'P', '--vision']);
    });

    it('keeps a saved compatibility switch separate from the next option', () => {
        const args = ['--prefill-head-alias', '--rows', '4'];
        expect(getArg(args, '--rows')).toBe('4');
        expect(setArg(args, '--prefill-head-alias', undefined)).toEqual(['--rows', '4']);
    });

    it('reads inline values without consuming the next argument', () => {
        const args = ['--pf-fused=0', '--rows=4', '--vision', 'off'];
        expect(getArg(args, '--pf-fused')).toBe('0');
        expect(getArg(args, '--rows')).toBe('4');
        expect(getArg(args, '--vision')).toBe('off');
        expect(setArg(args, '--pf-fused', '1')).toEqual(['--pf-fused', '1', '--rows', '4', '--vision', 'off']);
    });

    it('treat --route-tail-skip R as --expert-skip-hack -R', () => {
        const args = ['--route-tail-skip', '7', '--rows', '4'];
        expect(getArg(args, '--expert-skip-hack')).toBe('-7');
        expect(setArg(args, '--expert-skip-hack', '2')).toEqual(['--expert-skip-hack', '2', '--rows', '4']);
        expect(setArg(args, '--expert-skip-hack', undefined)).toEqual(['--rows', '4']);
        // with both spellings, the later one is what the engine takes, and setting the flag removes both
        const both = ['--expert-skip-hack', '0', '--route-tail-skip', '7'];
        expect(getArg(both, '--expert-skip-hack')).toBe('-7');
        expect(setArg(both, '--expert-skip-hack', '3')).toEqual(['--expert-skip-hack', '3']);
    });
});

describe('getNewModelConfigName', () => {
    it('names a model configuration after its pack folder, as a valid model configuration name not yet taken', () => {
        expect(getNewModelConfigName('../Strata-data/packs/iq3_s', [])).toBe('iq3_s');
        expect(getNewModelConfigName('C:\\packs\\deepseek-v4.1-flash-ist-das-2.00bpw\\', [])).toBe(
            'deepseek-v4.1-flash-ist-das-2.00bpw');
        expect(getNewModelConfigName('/m/iq3_s', ['iq3_s', 'iq3_s-2'])).toBe('iq3_s-3');
        const odd = getNewModelConfigName('/m/.my pack (new)', []);
        expect(odd).toBe('my-pack-new-');
        expect(getModelConfigFileName(odd)).toBe('my-pack-new-.json');
        expect(getNewModelConfigName('/', [])).toBe('model');
        expect(getNewModelConfigName('/m/MCP.gguf', ['MCP-2'])).toBe('MCP-3');
    });
});

describe('getModelConfigWithEnv', () => {
    it('preserves explicit inline settings unless the environment overrides them', () => {
        const config = { args: ['--pf-fused=0', '--rows', '4'] };
        const env = { STRATA_PF_FUSED: '1' };
        expect(getModelConfigWithEnv(config, env, false).args).toEqual(config.args);
        expect(getModelConfigWithEnv(config, env, true).args).toEqual(['--pf-fused', '1', '--rows', '4']);
        expect(config.args).toEqual(['--pf-fused=0', '--rows', '4']);
    });

    it('gives engine settings as flags and keeps the variables of other programs', () => {
        const config = { args: ['--rows', '4', '--pf-fused', '0'], env: { HSA_X: '1' } };
        const env = { STRATA_PF_FUSED: '1', STRATA_PREFILL_STREAM_MIN: '128', STRATA_ROWS: '', ROCBLAS_Y: '2' };
        // without overriding, a flag in args wins, as in the engines
        expect(getModelConfigWithEnv(config, env, false)).toEqual({ args: ['--rows', '4', '--pf-fused', '0',
            '--prefill-stream-min', '128'], env: { HSA_X: '1', ROCBLAS_Y: '2' } });
        // overriding, the variable wins and an empty one removes the flag
        expect(getModelConfigWithEnv(config, env, true)).toEqual({ args: ['--pf-fused', '1', '--prefill-stream-min',
            '128'], env: { HSA_X: '1', ROCBLAS_Y: '2' } });
        expect(getModelConfigWithEnv({ args: [] }, { STRATA_HIP_WMMA: '1' }, false).env).toBeUndefined();
    });
});

describe('ModelConfigStore', () => {
    it('reads the settings in a model configuration\'s env as flags and saves it without them', async () => {
        const folder = await mkdtemp(path.join(tmpdir(), 'strataq-test-')), file = path.join(folder, 'p.json');
        try {
            const env = { STRATA_PF_GEMM: '1' };
            await writeFile(file, JSON.stringify({ arch: 'qwen4exp', args: ['--rows', '8'], env }));
            const store = new ModelConfigStore(folder), { config } = await store.get('p');
            expect(config.args).toEqual(['--rows', '8', '--pf-gemm', '1']);
            expect(config.env).toBeUndefined();
            await store.save('p', { ...config, env: { STRATA_PA_FAST: '1' } }, 'p');
            expect(JSON.parse(await readFile(file, 'utf8'))).toEqual({ arch: 'qwen4exp',
                args: ['--rows', '8', '--pf-gemm', '1', '--pa-fast', '1'] });
        } finally {
            await rm(folder, { recursive: true, force: true });
        }
    });
});
