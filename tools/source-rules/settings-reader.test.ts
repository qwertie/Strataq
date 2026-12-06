/** Checks that engine code reads and changes settings only through strata::settings() (docs/ARCHITECTURE.md, "One
 *  settings reader"): no getenv, no environment writes and no readers of the old env.hpp in engine/src/ or
 *  engine/include/. */
import assert from 'node:assert/strict';
import test from 'node:test';

import { expectNone, readCppFiles, stripCommentsAndLiterals, TEST_PROGRAM } from './cpp-sources.ts';

/** Matches a call that reads or changes the environment directly, or one of the old env.hpp's readers and writers;
 *  group 1 is the function. */
const ENV_CALL = new RegExp(String.raw`(?<![\w.>])(?:std::|::)?(?:strata::platform::)?` +
    String.raw`(getenv|secure_getenv|_dupenv_s|_putenv_s|_putenv|putenv|setenv|unsetenv|env_text|is_env_on|` +
    String.raw`is_env_off|env_int|env_i64|env_double|env_tri|set_env|unset_env)\s*\(`, 'g');
/** The settings reader, the one file that reads the environment. */
const READER = 'engine/include/strata/base/settings.hpp';

test('settings are read through the reader', () => {
    const problems = readCppFiles('engine/src', 'engine/include')
        .filter(f => f.rel !== READER && !TEST_PROGRAM.test(f.rel))
        .flatMap(f => findEnvCalls(f.text).map(call => `${f.rel}: ${call}`));
    expectNone(problems, 'read settings with strata::settings() (engine/include/strata/base/settings.hpp)');
});

test('the rule finds environment calls, and only those', () => {
    assert.deepEqual(findEnvCalls('const char* v = std::getenv("X");'), ['getenv']);
    assert.deepEqual(findEnvCalls('if (strata::platform::is_env_on("X")) set_env("Y", "1");'),
        ['is_env_on', 'set_env']);
    assert.deepEqual(findEnvCalls('settings().is_on("X", false); s.text("getenv(");  // getenv("X")'), []);
    assert.deepEqual(findEnvCalls('my_getenv(x); obj.setenv(x);'), []);
    assert.deepEqual(findEnvCalls('auto s = R"tag("getenv(x))tag"; getenv("X");'), ['getenv']);
    assert.deepEqual(findEnvCalls('char c = \'"\'; getenv("X");'), ['getenv']);
    assert.deepEqual(findEnvCalls('get/* separate tokens */env("X");'), []);
    assert.deepEqual(findEnvCalls("int n = 1'000; getenv(x); int m = 2'000;"), ['getenv']);
});

/** Gets the environment functions that C++ text `text` calls, in order, outside comments and literals. */
function findEnvCalls(text: string): string[] {
    return Array.from(stripCommentsAndLiterals(text).matchAll(ENV_CALL), m => m[1]);
}
