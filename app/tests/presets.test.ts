import { describe, expect, it } from 'vitest';

import { getArg, setArg } from '../src/base/presets.ts';

describe('getArg and setArg', () => {
    it('read and replace a flag in place', () => {
        const args = ['--pack', 'P', '--rows', '4', '--vision'];
        expect(getArg(args, '--rows')).toBe('4');
        expect(getArg(args, '--vision')).toBe(true);
        expect(getArg(args, '--gpu-mib')).toBeUndefined();
        expect(setArg(args, '--rows', '6')).toEqual(['--pack', 'P', '--rows', '6', '--vision']);
        expect(setArg(args, '--rows', undefined)).toEqual(['--pack', 'P', '--vision']);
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
