import { afterEach, describe, expect, it, vi } from 'vitest';

import { isDesktopApp, pickPath } from '../src/ui/common/desktop.ts';

describe('desktop', () => {
    afterEach(() => vi.unstubAllGlobals());

    it('knows a browser from the desktop app', () => {
        expect(isDesktopApp()).toBe(false);
        vi.stubGlobal('__TAURI_INTERNALS__', { invoke: vi.fn() });
        expect(isDesktopApp()).toBe(true);
    });

    it.each([
        ['folder', 'packs/iq3_s', 'C:\\model configurations', 'C:\\model configurations/packs/iq3_s', true],
        ['file', 'D:\\engines\\strata-qwen4.exe', 'C:\\model configurations', 'D:\\engines\\strata-qwen4.exe', false],
        ['file', '/opt/strata/log.txt', '/home/me', '/opt/strata/log.txt', false],
        ['folder', '', '/home/me', '/home/me', true],
        ['folder', undefined, undefined, undefined, true],
    ] as const)('opens the %s dialog for %j in %j at %j', async (kind, current, folder, start, directory) => {
        const invoke = vi.fn(async () => 'C:\\picked');
        vi.stubGlobal('__TAURI_INTERNALS__', { invoke });
        expect(await pickPath(kind, current, folder)).toBe('C:\\picked');
        expect(invoke).toHaveBeenCalledWith('plugin:dialog|open', { options: { directory, defaultPath: start } });
    });

    it('returns nothing when the user cancels', async () => {
        vi.stubGlobal('__TAURI_INTERNALS__', { invoke: async () => null });
        expect(await pickPath('file', 'x', 'y')).toBeUndefined();
    });
});
