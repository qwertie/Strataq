/** Checks the ggml sources vendored in engine/third_party/strata-ggml against the manifest in its UPSTREAM.md, so
 *  that an edit to a vendored file (or a new file) cannot go in without a line that says what it is, and checks that
 *  the three files naming the llama.cpp pin agree. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';

import { expectNone, listFiles, ROOT } from './cpp-sources.ts';

const THIRD_PARTY = 'engine/third_party';
const VENDORED = `${THIRD_PARTY}/strata-ggml`;
/** The folder of VENDORED that holds the trellis (Gyro) copies of ggml-cuda's and ggml's headers. */
const TRELLIS = 'ggml/src/ggml-cuda-tq';
/** The files of VENDORED that its manifest does not list. */
const UNLISTED = new Set(['LICENSE', 'UPSTREAM.md']);

test('the vendored ggml files are the ones UPSTREAM.md lists, unchanged', () => {
    const manifest = readManifest();
    const files = listFiles(VENDORED).map(rel => rel.slice(VENDORED.length + 1)).filter(rel => !UNLISTED.has(rel));
    const problems = files.flatMap(rel => {
        const row = manifest.get(rel);
        if (!row)
            return [`${rel}: not in the manifest`];
        if (row.sha256 !== hashFile(rel))
            return [`${rel}: differs from the manifest's hash`];
        const counterpart = findCounterpart(rel, row.kind);
        if (counterpart && row.counterpartSha256 !== hashFile(counterpart))
            return [`${rel}: ${counterpart} changed since this ${row.kind} was made`];
        return row.kind === 'copy' && row.counterpartSha256 !== row.sha256 ? [`${rel}: a copy that differs`] : [];
    });
    const missing = [...manifest.keys()].filter(rel => !files.includes(rel)).map(rel => `${rel}: listed, not there`);
    expectNone([...problems, ...missing], `${VENDORED}/UPSTREAM.md's manifest does not match the folder; describe `
        + 'the change there ("Strata edits") and correct its manifest line');
});

test('the files that name the llama.cpp pin agree', () => {
    const pinInNotes = /^pin: ([0-9a-f]{40})$/m.exec(readText(`${VENDORED}/UPSTREAM.md`))?.[1];
    assert.ok(pinInNotes, `${VENDORED}/UPSTREAM.md has no "pin: <commit>" line`);
    assert.equal(readText(`${THIRD_PARTY}/ggml/VERSION.txt`).split(' ')[0], pinInNotes, 'ggml/VERSION.txt');
    assert.equal(readText(`${THIRD_PARTY}/llama.cpp.commit`).trim(), pinInNotes, 'llama.cpp.commit');
});

/** One manifest line: what the file is, its hash, and the hash of the file it was copied or patched from. */
interface ManifestRow {
    kind: string;
    sha256: string;
    counterpartSha256: string;
}

/** Gets the manifest's rows by path (from VENDORED). */
function readManifest(): Map<string, ManifestRow> {
    const block = /<!-- vendored-files:begin -->\n```\n(.*?)```\n<!-- vendored-files:end -->/s
        .exec(readText(`${VENDORED}/UPSTREAM.md`))?.[1];
    assert.ok(block, `${VENDORED}/UPSTREAM.md has no manifest block`);
    const rows = block.split('\n').filter(line => line && !line.startsWith('#')).map(line => line.split(' '));
    return new Map(rows.map(([kind, sha256, counterpartSha256, rel]) => [rel, { kind, sha256, counterpartSha256 }]));
}

/** Gets the file of VENDORED that a `copy` or `patched` file was made from; nothing for the other kinds, whose
 *  second hash is a llama.cpp file's, which only a llama.cpp checkout could confirm. */
function findCounterpart(rel: string, kind: string): string | undefined {
    if (kind !== 'copy' && kind !== 'patched')
        return undefined;
    return rel.startsWith(`${TRELLIS}/include/`) ? rel.replace(`${TRELLIS}/include/`, 'ggml/include/')
        : rel.replace(`${TRELLIS}/`, 'ggml/src/ggml-cuda/');
}

function hashFile(relToVendored: string): string {
    return createHash('sha256').update(readFileSync(path.join(ROOT, VENDORED, relToVendored))).digest('hex');
}

function readText(rel: string): string {
    return readFileSync(path.join(ROOT, rel), 'utf8');
}
