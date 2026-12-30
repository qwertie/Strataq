// @vitest-environment node
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';

import { makeNodeWorkspace } from '../backend/index.js';
import { describeWorkingFolder, getFolders, makeFolderNote } from '../core/folders.js';
import { formatFolder, isPathInside, isSameFolder, makeFolderName, parseFolder } from '../folder-ref.js';
import { makeRemoteWorkspacePlugin } from '../plugins/remote-workspace.js';
import { makeRoutedWorkspace } from '../plugins/rpc-workspace.js';
import type { OpenFolder, ToolExecutionContext } from '../types.js';

const tempDirs: string[] = [];
afterEach(async () => {
    await Promise.all(tempDirs.splice(0).map(dir => rm(dir, { recursive: true, force: true })));
});

describe('folder references', () => {
    it('splits a folder from its machine', () => {
        expect(parseFolder('C:\\a b\\c @ My PC')).toEqual({ path: 'C:\\a b\\c', machine: 'My PC' });
        for (const path of ['/home/me@work/x', '/a/b @ c/d', '/a', '']) {
            expect(parseFolder(path)).toEqual({ path });
        }
        expect(formatFolder({ path: '/a', machine: 'B' })).toBe('/a @ B');
    });

    it('compares folders and names them', () => {
        expect(isSameFolder('C:\\Dev\\x\\', 'c:/dev/x')).toBe(true);
        expect(isSameFolder('/Dev', '/dev')).toBe(false);
        expect(isSameFolder('/dev', '/dev @ B')).toBe(false);
        expect(makeFolderName('C:\\dev\\app\\')).toBe('app');
        expect(makeFolderName('/dev/app @ B', ['B-app'])).toBe('B-app2');
        expect(makeFolderName('/')).toBe('folder');
    });

    it('Bug_2026_12_windows_drive_relative_paths_cannot_escape', () => {
        expect(isPathInside('C:/dev/app', 'C:../secret')).toBe(false);
        expect(isPathInside('C:/dev/app', 'D:secret')).toBe(false);
    });

    it('Bug_2026_12_unc_folder_case_is_ignored', () => {
        expect(isSameFolder('//SERVER/Share/App', '//server/share/app/')).toBe(true);
        expect(isPathInside('//SERVER/Share/App', '//server/share/app/file')).toBe(true);
    });

    it('tells whether a path stays inside', () => {
        const inside = ['a', './a/../b', 'C:\\Dev\\x\\y.ts', 'c:/dev/x', '.'];
        const outside = ['..', 'a/../../b', 'C:/dev/xy', 'C:/dev/x/../y', 'C:/dev/x/..', '/etc'];
        expect(inside.filter(path => !isPathInside('C:/dev/x', path))).toEqual([]);
        expect(outside.filter(path => isPathInside('C:/dev/x', path))).toEqual([]);
        expect(isPathInside('', '/etc')).toBe(false);
    });
});

describe('what the agent hears of folders', () => {
    it('names the working folder, and says when it changed', () => {
        const [folder] = getFolders(undefined, 'C:\\dev\\app @ Server');
        expect(describeWorkingFolder(folder)).toBe('Your working folder is C:\\dev\\app on the machine Server; '
            + 'call it \'Server-app\' when calling tools, e.g. read(\'Server-app\', \'file name\').');
        const prompt = { id: 'u', role: 'user' as const, parts: [], createdAt: 0, workingFolder: '/a' };
        expect(makeFolderNote([], folder)).toBeUndefined();
        expect(makeFolderNote([prompt], getFolders(undefined, '/a')[0])).toBeUndefined();
        expect(makeFolderNote([prompt], getFolders(undefined, '/b')[0]))
            .toMatch(/^Your working folder changed to \/b;/);
    });
});

describe('folder tools', () => {
    it('opens, uses and closes folders, also on another machine', async () => {
        const { call, here, there, folders } = await startTools();
        expect(await call('write', { folder: 'b', path: 'x.txt', content: 'hi' }))
            .toMatchObject({ ok: false, text: expect.stringContaining('"b" is not an open folder') });
        expect(await call('openFolder', { folder: join(there, 'nope'), machine: 'B', shortcut: 'b' }))
            .toMatchObject({ ok: false, text: expect.stringContaining('There is no folder') });
        expect((await call('openFolder', { folder: there, machine: 'B', shortcut: 'b' })).ok).toBe(true);
        expect(folders().map(item => item.folder)).toEqual([here, `${there} @ B`]);
        expect((await call('write', { folder: 'b', path: 'x.txt', content: 'hi' })).ok).toBe(true);
        expect(await readFile(join(there, 'x.txt'), 'utf8')).toBe('hi');
        expect((await call('write', { folder: [there, 'B'], path: 'y.txt', content: 'yo' })).ok).toBe(true);
        expect((await call('write', { folder: 'b', path: '../z.txt', content: '' })).text).toContain('outside');

        expect((await call('run', { js: 'text(\'b\', \'x.txt\')', machine: 'B' })).text).toBe('hi');
        expect((await call('run', { js: 'text(\'b\', \'x.txt\')' })).text).toContain('\'b\' is not an open folder');
        expect((await call('closeFolder', { folder: 'b' })).ok).toBe(true);
        expect((await call('run', { js: '1', machine: 'B' })).text).toContain('No folder on B is open');
        expect((await call('closeFolder', { folder: folders()[0].name })).ok).toBe(false);
    }, 20_000);

    it('copies files and folders between machines, without showing them to the agent', async () => {
        const { call, here, there, folders } = await startTools();
        await call('openFolder', { folder: there, machine: 'B', shortcut: 'b' });
        const big = Buffer.alloc(3 << 20, 'abc\0');
        await mkdir(join(here, 'src', '.deep'), { recursive: true });
        await writeFile(join(here, 'src', 'big.bin'), big);
        await writeFile(join(here, 'src', '.deep', 'empty'), '');
        await mkdir(join(there, 'copy'));
        await writeFile(join(there, 'copy', 'big.bin'), 'old');
        const name = folders()[0].name;

        expect(await call('copy', { fromFolder: name, fromPath: 'src', toFolder: 'b', toPath: 'copy' }))
            .toEqual({ ok: true, text: 'Copied 2 files, 3.1 MB.' });
        expect((await readFile(join(there, 'copy', 'big.bin'))).equals(big)).toBe(true);
        expect(await readdir(join(there, 'copy', '.deep'))).toEqual(['empty']);
        expect(await call('copy', { fromFolder: 'b', fromPath: 'copy/big.bin', toFolder: name, toPath: 'back.bin' }))
            .toEqual({ ok: true, text: 'Copied 1 file, 3.1 MB.' });
        expect((await readFile(join(here, 'back.bin'))).equals(big)).toBe(true);
        expect((await readdir(here)).sort()).toEqual(['back.bin', 'src']);
        expect(await call('copy', { fromFolder: 'b', fromPath: 'nope', toFolder: name, toPath: 'x' }))
            .toEqual({ ok: false, text: 'nope: not found' });
    });
});

/** Makes the tools of a conversation in the folder `here`, with a machine B that has `there`. */
async function startTools() {
    const [here, there] = [await makeTempDir(), await makeTempDir()];
    const workspace = makeNodeWorkspace({ defaultFolder: here });
    const plugin = makeRemoteWorkspacePlugin({
        machines: { ownName: 'A', list: () => ['B'] },
        transport: makeRoutedWorkspace(machine => {
            if (machine !== undefined && machine !== 'B') {
                throw new Error(`There is no machine "${machine}".`);
            }
            return workspace;
        }),
    });
    let opened: readonly OpenFolder[] = [];
    const ctx: ToolExecutionContext = {
        threadId: 't', turnId: 'u', workingFolder: here,
        get folders() {
            return getFolders({ openFolders: [...opened] }, here);
        },
        setOpenFolders(folders) {
            opened = folders;
        },
        signal: new AbortController().signal, workspace: plugin.workspace, openPane() {},
        emitHtmlLink: link => ({ id: 'l', ...link }), emitInlineHtml: html => ({ id: 'h', html }),
        askUser: async input => ({ id: 'q', createdAt: 0, status: 'cancelled', ...input }),
    };
    return {
        here,
        there,
        folders: () => ctx.folders,
        call(name: string, args: Record<string, unknown>) {
            return plugin.tools.find(tool => tool.name === name)!.execute(args, ctx);
        },
    };
}

async function makeTempDir(): Promise<string> {
    const dir = await mkdtemp(join(tmpdir(), 'arc-folders-'));
    tempDirs.push(dir);
    return dir;
}
