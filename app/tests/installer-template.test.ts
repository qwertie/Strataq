import { describe, expect, it, vi } from 'vitest';

import { patchInstallFolder, writeInstallerTemplate } from '../../ci/installer-packaging/installer-template.ts';

describe('patchInstallFolder', () => {
    const line = 'StrCpy $INSTDIR "$LOCALAPPDATA\\${PRODUCTNAME}"';

    it('moves a per-user installation into Programs and leaves the other folders alone', () => {
        const template = `!else if "\${INSTALLMODE}" == "currentUser"\n      ${line}\n    !endif\n`
            + '    RmDir /r "$LOCALAPPDATA\\${BUNDLEID}"\n';
        expect(patchInstallFolder(template)).toBe(template.replace(line,
            'StrCpy $INSTDIR "$LOCALAPPDATA\\Programs\\${PRODUCTNAME}"'));
    });

    it('fails unless Tauri\'s script chooses the folder exactly once', () => {
        expect(() => patchInstallFolder('StrCpy $INSTDIR "$LOCALAPPDATA\\Apps\\${PRODUCTNAME}"'))
            .toThrow('has 0 lines');
        expect(() => patchInstallFolder(`${line}\n${line}\n`)).toThrow('has 2 lines');
    });
});

describe('writeInstallerTemplate', () => {
    it('does not fetch a Windows template for Linux installers', async () => {
        const fetch = vi.fn();
        vi.stubGlobal('fetch', fetch);
        vi.stubGlobal('process', { ...process, platform: 'linux' });
        try {
            await writeInstallerTemplate('unused');
            expect(fetch).not.toHaveBeenCalled();
        } finally {
            vi.unstubAllGlobals();
        }
    });
});
