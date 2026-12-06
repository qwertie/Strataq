/** Checks that shared and model code makes the GPU runtime's copies, waits, events and streams through the stand-ins
 *  of engine/include/strata/base/gpu/runtime_calls.hpp (docs/ARCHITECTURE.md, "Rules for new code"), so that a tool
 *  watching those calls sees all of them. */
import assert from 'node:assert/strict';
import test from 'node:test';

import { expectNone, readCppFiles, stripCommentsAndLiterals, TEST_PROGRAM } from './cpp-sources.ts';

const LAYERS = ['engine/src/common', 'engine/src/models', 'engine/include/strata/common',
    'engine/include/strata/models'];
/** Matches a direct runtime call, in its CUDA or HIP spelling, that has a stand-in; group 1 is the function. */
const RAW_CALL = new RegExp(String.raw`(?<![\w.>])(?:::)?((?:cuda|hip)(?:Memcpy\w*|Memset\w*|` +
    String.raw`(?:Device|Stream|Event)Synchronize|StreamWaitEvent|(?:Event|Stream)Query|` +
    String.raw`(?:Event|Stream)(?:Create\w*|Destroy)|EventRecord|EventElapsedTime))\s*\(`, 'g');
/** Matches the source of a harness or hash program, which, like a test program, is not an engine. */
const HARNESS_PROGRAM = /_(harness|hash)\.(cpp|cu)$/;
/** The files that may make raw calls, with the reason. */
const EXEMPT_FILES = new Map([
    ['engine/src/models/deepseekv41/sampler_stat.inc', "ds4_sampler_stat's statistics harness"],
    ['engine/src/models/deepseekv41/sampler_stat_main.cu', "ds4_sampler_stat's statistics harness"],
    ['engine/include/strata/models/deepseekv41/hip_or_cuda.h', 'the runtime the DeepSeek tests use, mapped onto CUDA'],
    // llama.cpp's MMQ units, built on ggml's headers: HIP builds compile moe_mmq.cu with ggml's mapping of the CUDA
    // names (ggml-cuda/vendors/hip.h), not hip_compat, and that mapping lacks names runtime_calls.hpp uses
    // (cudaMemcpy2D, cudaEventCreate, ...); the CUDA-only w4a4 unit's target has ggml's include path, not Strata's
    ['engine/src/common/kernels/prefill/moe_mmq.cu', "built on ggml's HIP mapping, where runtime_calls.hpp fails"],
    ['engine/src/common/kernels/prefill/mmq_nvfp4_w4a4.cu', "built on ggml's include path only"],
]);

const files = readCppFiles(...LAYERS);

test('runtime calls go through the stand-ins', () => {
    const problems = files.filter(f => !TEST_PROGRAM.test(f.rel) && !HARNESS_PROGRAM.test(f.rel) &&
        !EXEMPT_FILES.has(f.rel)).flatMap(f => findRawCalls(f.text).map(call => `${f.rel}: ${call}`));
    expectNone(problems, "call strata::gpu's stand-in (engine/include/strata/base/gpu/runtime_calls.hpp)");
});

test('exempt files exist', () => {
    const present = new Set(files.map(f => f.rel));
    expectNone([...EXEMPT_FILES.keys()].filter(rel => !present.has(rel)), 'remove these from EXEMPT_FILES');
});

test('the rule finds raw calls, and only those', () => {
    assert.deepEqual(findRawCalls('CK(cudaMemcpyAsync(d, s, n, k, st)); ::cudaStreamSynchronize(st);'),
        ['cudaMemcpyAsync', 'cudaStreamSynchronize']);
    assert.deepEqual(findRawCalls('hipStreamCreateWithPriority(&s, f, p); hipMemcpyFromSymbol(&v, HIP_SYMBOL(g), 4);'),
        ['hipStreamCreateWithPriority', 'hipMemcpyFromSymbol']);
    assert.deepEqual(findRawCalls('gpu::copy_async(d, s, n, k, st); cudaGraphLaunch(g, st); cudaMalloc(&p, n);'), []);
    assert.deepEqual(findRawCalls(
        '// cudaMemcpy(d, s, n, k)\nerr = "cudaEventRecord(";  my_cudaMemset(p); obj.cudaMemset(p);'), []);
});

/** Gets the runtime functions that C++ text `text` calls directly, in order, outside comments and literals. */
function findRawCalls(text: string): string[] {
    return Array.from(stripCommentsAndLiterals(text).matchAll(RAW_CALL), m => m[1]);
}
