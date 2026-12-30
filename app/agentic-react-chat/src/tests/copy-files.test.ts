// @vitest-environment node
import { mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, expect, it } from 'vitest';

import { makeNodeWorkspace } from '../backend/node-workspace.js';
import { copyFiles } from '../plugins/copy-files.js';

const dirs: string[] = [];
afterEach(async () => {
    for (const dir of dirs.splice(0)) {
        await rm(dir, { recursive: true, force: true });
    }
});

it('Bug_2026_12_concurrent_copies_have_separate_staging_files', async () => {
    const { folder, copy } = await setup();
    const a = Buffer.alloc(2 << 20, 'a');
    const b = Buffer.alloc(3 << 20, 'b');
    await writeFile(join(folder, 'a'), a);
    await writeFile(join(folder, 'b'), b);
    await Promise.all([copy('a'), copy('b')]);
    const result = await readFile(join(folder, 'target'));
    expect(result.equals(a) || result.equals(b)).toBe(true);
    expect((await readdir(folder)).sort()).toEqual(['a', 'b', 'target']);
});

it('Bug_2026_12_cancelled_copy_keeps_destination_and_removes_partial', async () => {
    const { folder, workspace, copy } = await setup();
    await writeFile(join(folder, 'a'), Buffer.alloc(2 << 20, 'a'));
    await writeFile(join(folder, 'target'), 'original');
    const controller = new AbortController();
    const read = workspace.readChunk!;
    workspace.readChunk = async (...args) => {
        const data = await read(...args);
        controller.abort();
        return data;
    };
    await expect(copy('a', controller.signal)).rejects.toThrow('Cancelled');
    expect(await readFile(join(folder, 'target'), 'utf8')).toBe('original');
    expect((await readdir(folder)).sort()).toEqual(['a', 'target']);
});

it('Bug_2026_12_shrinking_source_does_not_replace_destination', async () => {
    const { folder, workspace, copy } = await setup();
    await writeFile(join(folder, 'a'), Buffer.alloc(2 << 20, 'a'));
    await writeFile(join(folder, 'target'), 'original');
    const read = workspace.readChunk!;
    workspace.readChunk = async (...args) => {
        const data = await read(...args);
        await writeFile(join(folder, 'a'), 'short');
        return data;
    };
    await expect(copy('a')).rejects.toThrow('changed');
    expect(await readFile(join(folder, 'target'), 'utf8')).toBe('original');
    expect((await readdir(folder)).sort()).toEqual(['a', 'target']);
});

async function setup() {
    const folder = await mkdtemp(join(tmpdir(), 'arc-copy-'));
    dirs.push(folder);
    const workspace = makeNodeWorkspace({ defaultFolder: folder });
    return {
        folder, workspace,
        copy: (path: string, signal = new AbortController().signal) => copyFiles(workspace,
            { folder, path }, { folder, path: 'target' }, signal),
    };
}
