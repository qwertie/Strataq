import { describe, expect, it } from 'vitest';

import { getArg, getNewPresetName, getPresetFileName, setArg } from '../src/base/presets.ts';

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

describe('getNewPresetName', () => {
    it('names a preset after its pack folder, as a valid preset name not yet taken', () => {
        expect(getNewPresetName('../Strata-data/packs/iq3_s', [])).toBe('iq3_s');
        expect(getNewPresetName('C:\\packs\\deepseek-v4.1-flash-ist-das-2.00bpw\\', [])).toBe(
            'deepseek-v4.1-flash-ist-das-2.00bpw');
        expect(getNewPresetName('/m/iq3_s', ['iq3_s', 'iq3_s-2'])).toBe('iq3_s-3');
        const odd = getNewPresetName('/m/.my pack (new)', []);
        expect(odd).toBe('my-pack-new-');
        expect(getPresetFileName(odd)).toBe('strata-my-pack-new-.json');
        expect(getNewPresetName('/', [])).toBe('model');
    });
});
