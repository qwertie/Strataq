/** Checks that the engine's C++ in the new layout (docs/ARCHITECTURE.md, "The C++ layers") includes only the layers
 *  below it. A file's layer comes from its folder under `engine/src/` or `engine/include/strata/`, and its includes
 *  are its `#include "strata/..."` lines (not the includes relative to the file). Includes of the old folders that
 *  the refactor is still emptying (OLD_FOLDERS) are allowed until they are gone. */
import assert from 'node:assert/strict';
import test from 'node:test';

import { expectNone, readCppFiles, stripComments } from './cpp-sources.ts';

/** The new folders (relative to `src/` or `include/strata/`) by layer. Files in one folder, including its
 *  subfolders, may include each other; folders in one layer may not, except as SAME_LAYER_USES allows. A new model
 *  family is added here. */
const LAYERS = new Map([['base', 0], ['base/gpu', 0], ['base/platform', 0], ['common', 1], ['models/common', 2],
    ['models/deepseekv41', 3], ['models/qwen36', 3], ['models/qwen38', 3], ['program', 4]]);
/** The folders of one layer that a folder of that layer may include, by the including folder. */
const SAME_LAYER_USES = new Map([['base/gpu', ['base', 'base/platform']], ['base/platform', ['base']]]);
/** Folders that the refactor empties and deletes (docs/ARCHITECTURE.md, "Old folders"). */
const OLD_FOLDERS = ['core'];
/** Headers still in an old folder whose new place is decided (docs/UPSTREAM_PORTING.md, "Path map"), with that
 *  place: an include of one is checked as an include of its new place. */
const MOVING_HEADERS = new Map([['core/geometry.hpp', 'models/common/geometry.hpp']]);
/** Files (relative to `src/` or `include/strata/`) that still include a higher layer, with the reason. Remove an
 *  entry once its file no longer does. */
const KNOWN_UPWARD_INCLUDES = new Map([
    ['common/artifact/gguf_reader.hpp', "reads a model file's shape into core/geometry.hpp's ModelGeometry"],
    ['common/kernels/cpu/expert.hpp', 'sizes the CPU experts by the compiled geometry (STRATA_GEOMETRY)'],
    ['common/kernels/cpu/native_expert.hpp', "sizes the CPU pool's activations by the compiled geometry"],
    ['common/kernels/prefill/moe_fused.hpp', 'sizes the fused prompt experts by the compiled geometry'],
]);
/** Matches an include of a Strata header; group 1 is its path under `include/strata/`. */
const STRATA_INCLUDE = /^\s*#\s*include\s*"strata\/([^"]+)"/gm;
/** The two roots under which a path is named as an include names it. */
const ROOTS = ['engine/src/', 'engine/include/strata/'];

/** Each include the layers do not allow: the file (from the checkout's root), its path as an include names it, and
 *  what is wrong. */
const problems = readCppFiles(...ROOTS.flatMap(root => ['base', 'common', 'models', 'program'].map(f => root + f)))
    .flatMap(f => {
        const own = f.rel.slice(ROOTS.find(root => f.rel.startsWith(root))!.length);
        return Array.from(stripComments(f.text).matchAll(STRATA_INCLUDE), m => findProblem(own, m[1]))
            .filter(problem => problem !== undefined).map(problem => ({ rel: f.rel, own, problem }));
    });

test('C++ includes follow the layers', () => {
    expectNone(problems.filter(p => !KNOWN_UPWARD_INCLUDES.has(p.own)).map(p => `${p.rel}: ${p.problem}`),
        'move the code to the layer it needs, or include only lower layers (docs/ARCHITECTURE.md)');
});

test('the known upward includes are still there', () => {
    const upward = new Set(problems.map(p => p.own));
    expectNone([...KNOWN_UPWARD_INCLUDES.keys()].filter(own => !upward.has(own)),
        'remove these from KNOWN_UPWARD_INCLUDES');
});

test('the old core folder includes no model family', () => {
    const families = readCppFiles('engine/src/core', 'engine/include/strata/core').flatMap(f =>
        Array.from(stripComments(f.text).matchAll(STRATA_INCLUDE), m => m[1])
            .filter(target => target.startsWith('models/') && !target.startsWith('models/common/'))
            .map(target => `${f.rel}: includes strata/${target}`));
    expectNone(families, 'keep the shared expert store independent of the families\' headers');
});

test('the layer rule catches what it should', () => {
    const allowed = [['models/qwen38/session.cpp', 'models/common/geometry.hpp'],
        ['models/qwen38/session.cpp', 'core/layer.hpp'], ['program/generate.cpp', 'models/qwen36/engine.hpp'],
        ['base/gpu/device.cu', 'base/hash.hpp'], ['base/platform/numa.cpp', 'base/settings.hpp'],
        ['base/gpu/device.cu', 'base/platform/numa.hpp'], ['common/state/pool.cpp', 'common/spec/draft.hpp'],
        ['models/qwen38/session.cpp', 'core/geometry.hpp']];
    const refused = [['common/state/pool.cpp', 'models/qwen38/session.hpp'],
        ['base/gpu/device.cu', 'common/state/pool.hpp'], ['models/qwen36/engine.cu', 'models/qwen38/session.hpp'],
        ['base/hash.hpp', 'base/platform/numa.hpp'], ['base/platform/numa.cpp', 'base/gpu/device.hpp'],
        ['common/state/pool.cpp', 'nonexistent/x.hpp'], ['models/newfamily/engine.cu', 'common/state/pool.hpp'],
        ['common/kernels/cpu/expert.hpp', 'core/geometry.hpp']];
    for (const [own, target] of allowed)
        assert.equal(findProblem(own, target), undefined, `${own} -> ${target}`);
    for (const [own, target] of refused)
        assert.notEqual(findProblem(own, target), undefined, `${own} -> ${target}`);
});

/** Gets what is wrong with file `own` including `target` (both relative to `src/` or `include/strata/`), or
 *  undefined if the layers allow it. */
function findProblem(own: string, target: string): string | undefined {
    const ownFolder = findFolder(own), targetFolder = findFolder(MOVING_HEADERS.get(target) ?? target);
    if (ownFolder === undefined)
        return 'is in no folder of LAYERS';
    if (targetFolder === undefined)
        return OLD_FOLDERS.includes(target.split('/')[0]) ? undefined
            : `includes strata/${target}, which is in no folder of LAYERS`;
    const ownLayer = LAYERS.get(ownFolder)!, targetLayer = LAYERS.get(targetFolder)!;
    if (targetLayer > ownLayer)
        return `includes strata/${target} from a higher layer`;
    if (targetLayer === ownLayer && targetFolder !== ownFolder
        && !SAME_LAYER_USES.get(ownFolder)?.includes(targetFolder))
        return `includes strata/${target}, which ${ownFolder}/ may not use`;
    return undefined;
}

/** Gets the longest LAYERS folder that holds `path` (relative to `src/` or `include/strata/`), or undefined for an
 *  old folder. */
function findFolder(path: string): string | undefined {
    return [...LAYERS.keys()].filter(folder => path.startsWith(folder + '/')).sort((a, b) => b.length - a.length)[0];
}
