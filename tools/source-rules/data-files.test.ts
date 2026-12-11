/** Checks that every file in data/ is used: the installer copies all of data/ into every installed copy
 *  (ci/installer-packaging/gather-installer-files.ts), so a file that nothing names only takes room. A file counts as
 *  named when its name appears in a file outside data/ (code joins the data folder and the name; docs and engine
 *  hints give its path, which holds the name). */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';

import { expectNone, listFiles, ROOT } from './cpp-sources.ts';

/** Files that code finds without naming them, each with who finds it. */
const FOUND_INDIRECTLY = new Set([
    // engine/src/models/qwen38/mtp.cpp's draft_head_hint suggests data/draft_vocab_<subset>.bin
    'data/draft_vocab_cyrillic.bin',
]);

test('every file in data/ is named outside it', () => {
    const others = listFiles('.').filter(rel => !rel.startsWith('data/'))
        .map(rel => readFileSync(path.join(ROOT, rel), 'latin1'));
    const unnamed = listFiles('data').filter(rel => !FOUND_INDIRECTLY.has(rel))
        .filter(rel => !others.some(text => text.includes(path.posix.basename(rel))));
    expectNone(unnamed, 'nothing outside data/ names these files: delete them, or if code finds them without '
        + 'naming them, add them to FOUND_INDIRECTLY in tools/source-rules/data-files.test.ts');
});
