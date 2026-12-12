/** Failure diagnostics must identify themselves, so the app can distinguish them from progress and usage text. */
import assert from 'node:assert/strict';
import test from 'node:test';

import { expectNone, readCppFiles, stripComments, TEST_PROGRAM } from './cpp-sources.ts';

test('engine diagnostics before a failure contain an error marker', () => {
    const problems = readCppFiles('engine/src', 'engine/include')
        .filter(f => !TEST_PROGRAM.test(f.rel) && !/_(dump|harness)\.(cpp|cu)$/.test(f.rel))
        .flatMap(f => findUnmarkedErrors(f.text).map(format => `${f.rel}: ${format}`));
    expectNone(problems, 'label failure diagnostics with error: (leave progress and usage text unmarked)');
});

test('the diagnostic rule distinguishes failures from help, warnings and successful returns', () => {
    assert.deepEqual(findUnmarkedErrors('fprintf(stderr, "bad %s\\n", name.c_str()); return 2;'), ['bad %s\\n']);
    assert.deepEqual(findUnmarkedErrors('std::fprintf(stderr, "%s\\n", err.c_str()); std::exit(1);'), ['%s\\n']);
    assert.deepEqual(findUnmarkedErrors('say("initial residency failed\\n"); return 1;'),
        ['initial residency failed\\n']);
    assert.deepEqual(findUnmarkedErrors('fprintf(stderr, "cannot continue\\n"); fflush(stderr); std::abort();'),
        ['cannot continue\\n']);
    assert.deepEqual(findUnmarkedErrors('fprintf(stderr, "bad shape\\n"); return cudaErrorInvalidValue;'),
        ['bad shape\\n']);
    assert.deepEqual(findUnmarkedErrors('fprintf(stderr, "error: bad shape\\n"); return false;'), []);
    assert.deepEqual(findUnmarkedErrors('fprintf(stderr, "warning: optional path unavailable\\n"); return false;'), []);
    assert.deepEqual(findUnmarkedErrors('fprintf(stderr, "usage: engine [options]\\n"); return 0;'), []);
    assert.deepEqual(findUnmarkedErrors('fprintf(stderr, "finished\\n"); std::exit(0);'), []);
    assert.deepEqual(findUnmarkedErrors('// fprintf(stderr, "bad\\n"); return 2;'), []);
    assert.deepEqual(findUnmarkedErrors('fprintf(stderr, "unknown option\\n"); print_usage(); return 2;'),
        ['unknown option\\n']);
});

/** Checks the unambiguous case: a stderr diagnostic followed by a failed return, exit or abort. */
function findUnmarkedErrors(text: string): string[] {
    const source = stripComments(text).replace(/\\\r?\n/g, ' ');
    const call = new RegExp(String.raw`(?:\bfprintf\s*\(\s*stderr\s*,|\bsay\s*\(|\bperror\s*\()` +
        String.raw`\s*((?:"(?:\\.|[^"\\])*"\s*)+)[\s\S]*?\)\s*;`, 'g');
    const failure = new RegExp(String.raw`^\s*(?:(?:print_usage|usage)\([^;]*\);\s*)?` +
        String.raw`(?:(?:std::)?fflush\(stderr\);\s*)?` +
        String.raw`(?:return\s+(?:[12]|false|-1|cudaError\w+)\s*;|` +
        String.raw`(?:std::)?(?:(?:exit|_Exit)\s*\(\s*(?!0\s*\))|abort\s*\())`);
    return Array.from(source.matchAll(call)).flatMap(match => {
        const format = match[1].replace(/"\s*"/g, '').trim().slice(1, -1);
        return failure.test(source.slice(match.index + match[0].length))
            && !/\b(error|warning|note|usage):/i.test(match[0]) ? [format] : [];
    });
}
