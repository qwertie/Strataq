import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import { afterEach, describe, expect, it } from 'vitest';

import { getFolders } from '../core/folders.js';
import { buildSystemPrompt } from '../core/system-prompt.js';
import { makeBrowserWorkspacePlugin } from '../plugins/browser-workspace.js';
import { makeRemoteWorkspacePlugin, type RemoteScriptInput } from '../plugins/remote-workspace.js';
import { makeRunTool, type RunLanguage } from '../plugins/run-tools.js';
import { applyEdit, makeHelperScript } from '../plugins/workspace-helpers.js';
import type { ToolDefinition, ToolExecutionContext, WorkspaceTools } from '../types.js';

const FILES: Record<string, string> = {
    'README.md': '# Demo\n',
    'src/a.ts': 'export const a = 1;\nconst b = 2;\nexport function makeA() {\n    return a;\n}\n',
    'src/deep/b.ts': 'import { makeA } from "./a.js";\nmakeA();\n',
    'node_modules/x/index.js': 'makeA();\n',
    '.git/config': 'makeA\n',
};

let folder: string | undefined;

afterEach(() => {
    if (folder) {
        rmSync(folder, { recursive: true, force: true });
        folder = undefined;
    }
});

describe('workspace helpers in Node', () => {
    it('shows the value of a program that is one expression, in compact form', () => {
        expect(runNode('ls()')).toBe('.git/\nREADME.md  7\nnode_modules/\nsrc/\n');
        expect(runNode("ls('src')")).toBe('src/a.ts  75\nsrc/deep/\n');
        expect(runNode('1 + 1;')).toBe('2\n');
    });

    it('Regression_2026_12_root_path: keeps filesystem roots absolute', () => {
        expect(runNode(`const path = await import('node:path');
            const root = path.parse(process.cwd()).root;
            const normalize = value => value.replace(/\\\\/g, '/').replace(/\\/+$/, '');
            const actual = ls(root).map(entry => normalize(entry.path)).sort();
            const expected = fs.readdirSync(root).map(name => normalize(path.join(root, name))).sort();
            return JSON.stringify(actual) === JSON.stringify(expected);`)).toBe('true\n');
    });

    it('scans a tree, skipping node_modules and dot-names unless told otherwise', () => {
        expect(runNode('lsRec()')).toBe('README.md  7\nsrc/a.ts  75\nsrc/deep/b.ts  41\n');
        expect(runNode("lsRec('.', {maxDepth: 1, skip: []}).map(e => e.path).join(' ')"))
            .toBe('.git/ README.md node_modules/ src/\n');
    });

    it('reads numbered lines, ranges, the last lines, and binary files', () => {
        expect(runNode("read('src/deep/b.ts')"))
            .toBe('src/deep/b.ts (2 lines)\n1\timport { makeA } from "./a.js";\n2\tmakeA();\n');
        expect(runNode("read('src/a.ts', 2, 3)"))
            .toBe('src/a.ts: lines 2-3 of 5\n2\tconst b = 2;\n3\texport function makeA() {\n');
        expect(runNode("read('src/a.ts', -1)")).toBe('src/a.ts: lines 5-5 of 5\n5\t}\n');
        expect(runNode("read('pic.bin')", { 'pic.bin': 'PNG\0\0data' })).toBe('pic.bin: binary, 9\n');
    });

    it('stops reading at maxLength with a ✂ line that says how to continue', () => {
        const out = runNode("read('long.txt', 1, undefined, {maxLength: 40})", {
            'long.txt': 'abcdefgh\n'.repeat(20),
        });
        expect(out).toBe('long.txt (20 lines)\n1\tabcdefgh\n2\tabcdefg\n'
            + "✂ cut at 40 chars, in line 2 of 20. Continue: read('long.txt', 2)\n");
    });

    it('Regression_2026_12_read_continuation: expands the limit for a single long line', () => {
        const files = { 'long.txt': 'x'.repeat(50_000) + 'END' };
        const output = runNode("read('long.txt')", files);
        const continuation = output.match(/Continue: (.+)/)?.[1];
        expect(continuation).toBeDefined();
        expect(runNode(continuation!, files)).toContain('END\n');
    });

    it('Regression_2026_12_find_continuation: gives an executable call preserving the search options', () => {
        const files = { '.hidden.txt': 'needle'.repeat(30) + 'END' };
        const output = runNode("find('needle', '.', 0, {skip: [], maxLength: 40})", files);
        const continuation = output.match(/Continue: (.+)/)?.[1];
        expect(continuation).toBeDefined();
        expect(runNode(continuation!, files)).toContain('.hidden.txt');
    });

    it('Regression_2026_12_find_paths: bounds the predefined paths listing too', () => {
        const output = runNode("find('makeA', '.', 0, {maxLength: 20}).paths");
        expect(output).toContain('\n✂ cut at 20 chars');
        const continuation = output.match(/Continue: (.+)/)?.[1];
        expect(continuation).toMatch(/\.paths$/);
        expect(runNode(continuation!)).toContain('src/deep/b.ts');
    });

    it('finds matches with context, grouped by file, and lists the files that match', () => {
        expect(runNode("find('makeA', 'src', 1)")).toBe([
            'src/a.ts', '2-const b = 2;', '3:export function makeA() {', '4-    return a;',
            'src/deep/b.ts', '1:import { makeA } from "./a.js";', '2:makeA();', '',
        ].join('\n'));
        expect(runNode('find(/make/).paths')).toBe('["src/a.ts","src/deep/b.ts"]\n');
        expect(runNode("find('makeA', '.', 0, {maxMatches: 1})")).toBe('src/a.ts\n3:export function makeA() {\n'
            + '✂ stopped after 1 matches (3 in 2 files). '
            + 'Continue: find(\'makeA\', \'.\', 0, {"maxMatches": 4, "maxLength": 32768})\n');
    });

    it('runs statements, returning a value or printing listings compactly', () => {
        expect(runNode("const n = JSON.parse(text('data.json')).n;\nreturn n * 2", { 'data.json': '{"n":21}' }))
            .toBe('42\n');
        expect(runNode("console.log('files:', lsRec('src'))")).toBe('files: src/a.ts  75\nsrc/deep/b.ts  41\n');
    });

    it('writes and edits files, refusing an ambiguous edit', () => {
        expect(runNode("write('out/n.txt', 'one one')")).toBe('wrote out/n.txt\n');
        expect(readFileSync(path.join(folder!, 'out/n.txt'), 'utf8')).toBe('one one');
        expect(runNode("edit('out/n.txt', 'one', 'two', {all: true})")).toBe('edited out/n.txt (2 replacements)\n');
        expect(() => runNode("edit('src/a.ts', 'a', 'z')")).toThrow(/the old text occurs \d+ times/);
    });

    it('ends with exit code 1 and a one-line error', () => {
        expect(() => runNode("read('missing.ts')")).toThrow('Error: missing.ts: not found');
    });

    it('runs TypeScript', () => {
        expect(runNode('const n: number = 21;\nreturn n * 2', {}, true)).toBe('42\n');
        expect(runNode("import type { X } from './nowhere.ts';\nconst x: X = 1;\nreturn x", {}, true)).toBe('1\n');
    });

    it('imports built-ins, and files and packages of the working folder', () => {
        expect(runNode("import { basename } from 'node:path';\nbasename('a/b.txt')")).toBe('b.txt\n');
        const files = {
            'lib/util.ts': 'export const twice = (n: number): number => n * 2;\n',
            'lib/index.ts': "export { twice } from './util.js';\n",
            'node_modules/esm-only/package.json': '{"type":"module","exports":{"import":"./main.js"}}',
            'node_modules/esm-only/main.js': "export const hi = 'hi';\n",
        };
        const code = "import { twice } from './lib/index.ts';\nimport { hi } from 'esm-only';\nreturn hi + twice(21)";
        expect(runNode(code, files)).toBe('hi42\n');
    });

    it('Regression_2026_12_import_comments: separates declarations from dynamic imports', () => {
        expect(runNode("import ('node:path').then(m => m.basename('a/b.txt'))")).toBe('b.txt\n');
        expect(runNode("import { /* a; b */ basename } from 'node:path';\nbasename('a/b.txt')"))
            .toBe('b.txt\n');
        expect(runNode("import data from './data.json' with {\n type: 'json'\n};\ndata.n",
            { 'data.json': '{"n":42}' })).toBe('42\n');
    });

    it('Regression_2026_12_import_retry: evaluates dependencies and user code only once', () => {
        const files = {
            'once.mjs': "import fs from 'node:fs'; fs.appendFileSync('calls.txt', 'x'); export const n = 21;",
        };
        expect(runNode("import { n } from './once.mjs';\nfs.appendFileSync('body.txt', 'x'); return n * 2", files))
            .toBe('42\n');
        expect(readFileSync(path.join(folder!, 'calls.txt'), 'utf8')).toBe('x');
        expect(readFileSync(path.join(folder!, 'body.txt'), 'utf8')).toBe('x');
        expect(() => runNode("import './fails.mjs';\n42", {
            'fails.mjs': "import fs from 'node:fs'; fs.appendFileSync('failures.txt', 'x'); throw SyntaxError('stop');",
        })).toThrow('SyntaxError: stop');
        expect(readFileSync(path.join(folder!, 'failures.txt'), 'utf8')).toBe('x');
    });

    it('Regression_2026_12_import_fallback: preserves errors for an existing .js directory', () => {
        expect(() => runNode("import { n } from './lib.js';\nn", {
            'lib.js/index.mjs': 'export const n = 1;',
            'lib.ts': 'export const n = 42;',
        })).toThrow('Directory import');
    });

    it('filters experimental warnings while preserving other warnings', () => {
        expect(runNode(`process.on('warning', warning => console.log(warning.name));
            process.emitWarning('visible', 'Warning');
            process.emitWarning('hidden', { type: 'ExperimentalWarning' });
            process.emitWarning(Object.assign(new Error('hidden'), { name: 'ExperimentalWarning' }));`))
            .toBe('Warning\n');
    });

    it("edits like applyEdit, which the edit tool uses", () => {
        const cases: [string, string, string, boolean][] = [
            ['a b a', 'b', 'c', false], ['a b a', 'a', 'c', false], ['a b a', 'a', '$&', true],
            ['abc', 'x', 'y', false],
        ];
        const results = cases.map(([content, old, replacement, all]) => {
            try {
                return applyEdit(content, old, replacement, all).text;
            } catch (error) {
                return String(error).replace(/^Error: /, '').split(';')[0];
            }
        });
        const files = Object.fromEntries(cases.map(([content], i) => [`c${i}.txt`, content]));
        const script = `JSON.stringify(${JSON.stringify(cases)}.map(([, old, replacement, all], i) => {
            try { edit('c' + i + '.txt', old, replacement, {all}); return text('c' + i + '.txt'); }
            catch (error) { return error.message.replace(/^c\\d\\.txt: /, '').split(';')[0]; }
        }))`;
        expect(JSON.parse(runNode(script, files))).toEqual(results);
        expect(results).toEqual(['a c a', 'the old text occurs 2 times', '$& b $&', 'the old text was not found']);
    });
});

describe('workspace helpers with folders', () => {
    const run = (code: string, files?: Record<string, string>) => runNode(code, files, false,
        folder => ({ app: folder, src: path.join(folder, 'src') }));

    it('takes the name or path of an open folder first', () => {
        expect(run("ls('src')")).toBe('a.ts  75\ndeep/\n');
        expect(run("read('src', 'a.ts', -1)")).toBe('a.ts: lines 5-5 of 5\n5\t}\n');
        expect(run(`text(${JSON.stringify(path.join(folder!, 'src'))}, 'a.ts').length`)).toBe('75\n');
        expect(run("find('src', 'makeA').paths")).toBe('["a.ts","deep/b.ts"]\n');
        expect(run("write('src', 'n.txt', 'one'); edit('src', 'n.txt', 'one', 'two'); return text('app', 'src/n.txt')"))
            .toBe('two\n');
    });

    it('names the folder in the call that continues', () => {
        expect(run("const cut = read('src', 'long.txt', 1, undefined, {maxLength: 40}); ls('app'); return cut",
            { 'src/long.txt': 'abcdefgh\n'.repeat(20) })).toContain("Continue: read('src', 'long.txt', 2)");
        expect(run("const list = lsRec('src', '.', {maxLength: 10}); ls('app'); return list"))
            .toContain("Continue: lsRec('src', '.',");
    });

    it('refuses folders that aren\'t open and paths outside them', () => {
        expect(() => run("ls('other')")).toThrow("'other' is not an open folder");
        expect(() => run("read('src', '../README.md')")).toThrow("../README.md: outside the folder 'src'");
        expect(run("text('app', 'src/../README.md')")).toBe('# Demo\n\n');
    });
});

describe('workspace helpers in the browser sandbox', () => {
    it('lists, reads, finds and edits like Node, and knows binary files', async () => {
        Object.defineProperty(globalThis, 'indexedDB', { value: undefined, configurable: true, writable: true });
        const plugin = makeBrowserWorkspacePlugin();
        const workspace = plugin.workspace!;
        await workspace.writeFiles(Object.entries(FILES).map(([path, content]) => ({ path, content })));
        await workspace.writeFiles([{ path: 'pic.png', content: 'iVBORw0KGgo=', encoding: 'base64' }]);
        const run = (js: string) => findTool(plugin.tools, 'run').execute({ js }, makeContext(workspace));

        expect((await run('ls()')).text).toBe('.git/\nREADME.md  7\nnode_modules/\npic.png  8\nsrc/');
        expect((await run('lsRec()')).text).toBe('README.md  7\npic.png  8\nsrc/a.ts  75\nsrc/deep/b.ts  41');
        expect((await run("read('src/a.ts', -1)")).text).toBe('src/a.ts: lines 5-5 of 5\n5\t}');
        expect((await run("read('pic.png')")).text).toBe('pic.png: binary, 8');
        expect((await run("write('unicode.txt', 'é😀'); return ls().find(e => e.path === 'unicode.txt').size"))
            .text).toBe('6');
        expect((await run("find('makeA', 'src').paths")).text).toBe('["src/a.ts","src/deep/b.ts"]');
        expect((await run("edit('src/a.ts', 'const b', 'const c')")).text).toBe('edited src/a.ts (1 replacement)');
        expect((await workspace.readFiles(['src/a.ts']))['src/a.ts'].content).toContain('const c = 2;');
        expect(await run("read('nope')")).toMatchObject({ ok: false, text: 'Error: nope: not found' });
        expect(await run("import x from 'y';\nx")).toMatchObject({ ok: false,
            text: 'Error: import is not available in this sandbox' });
        expect(await run("/* comment */ import x from 'y';\nx")).toMatchObject({ ok: false,
            text: 'Error: import is not available in this sandbox' });
        expect((await run('/* comment */ 21 * 2')).text).toBe('42');
    }, 20_000);
});

describe('the run, write and edit tools', () => {
    it('sends Node the helper script, which takes TypeScript as JavaScript', async () => {
        const inputs: RemoteScriptInput[] = [];
        const plugin = makeRemoteWorkspacePlugin({
            transport: { runScript: async input => (inputs.push(input), { ok: true, stdout: 'ok' }) },
        });
        const ctx = makeContext(plugin.workspace!, '/repo');
        const args = { ts: 'const n: number = 1', timeout_ms: 5000 };
        const result = await findTool(plugin.tools, 'run').execute(args, ctx);

        expect(result).toMatchObject({ ok: true, text: 'ok' });
        expect(inputs[0]).toMatchObject({ language: 'js', timeoutMs: 5000, workingFolder: '/repo' });
        expect(inputs[0].code).toBe(makeHelperScript('const n: number = 1', 'node', true, { repo: '/repo' }));
        expect(plugin.tools.map(tool => tool.name)).toEqual(['write', 'edit', 'openFolder', 'closeFolder', 'run']);
    });

    it('takes more languages and asks for exactly one', async () => {
        const py: RunLanguage = { description: 'Python', run: async code => ({ ok: true, text: `py:${code}` }) };
        const plugin = makeRemoteWorkspacePlugin({ transport: {}, runLanguages: { py } });
        const run = findTool(plugin.tools, 'run');
        const ctx = makeContext(plugin.workspace!);

        expect(Object.keys(run.parameters.properties as object)).toEqual(['js', 'ts', 'py', 'timeout_ms']);
        expect(await run.execute({ py: 'print(1)' }, ctx)).toEqual({ ok: true, text: 'py:print(1)' });
        expect(await run.execute({ js: '1', py: '2' }, ctx)).toMatchObject({ ok: false,
            text: 'Pass the code in exactly one of: js, ts, py.' });
        expect(await makeRunTool({ py }).execute({ py: '  ' }, ctx))
            .toMatchObject({ ok: false, text: 'The code is empty.' });
    });

    it('Regression_2026_12_run_prompt: describes helpers only for the built-in runners', () => {
        const js: RunLanguage = { description: 'Custom JavaScript', run: async () => ({ ok: true, text: '' }) };
        const browser = makeBrowserWorkspacePlugin({ runLanguages: { js } });
        const remote = makeRemoteWorkspacePlugin({ transport: {}, runLanguages: { js } });
        expect(browser.systemPromptFragment).not.toContain('helpers');
        expect(buildSystemPrompt(undefined, [remote])).toContain('For `run` with `ts`:');
    });

    it('writes and edits files through the workspace', async () => {
        const files = new Map([['a.ts', 'let x = 1; let y = 1;']]);
        const plugin = makeRemoteWorkspacePlugin({
            transport: {
                readFiles: async paths => Object.fromEntries(paths.map(p => [p, files.has(p)
                    ? { content: files.get(p)! } : { content: '', error: 'not found' }])),
                writeFiles: async items => Object.fromEntries(items.map(item => (files.set(item.path, item.content),
                    [item.path, { ok: true }]))),
            },
        });
        const ctx = makeContext(plugin.workspace!);
        const edit = findTool(plugin.tools, 'edit');

        expect(await findTool(plugin.tools, 'write').execute({ folder: 'workspace', path: 'b.ts', content: 'hi' }, ctx))
            .toEqual({ ok: true, text: 'wrote b.ts' });
        const first = { folder: 'workspace', path: 'a.ts', old: '= 1', new: '= 2' };
        expect(await edit.execute(first, ctx)).toEqual({ ok: false,
            text: 'a.ts: the old text occurs 2 times; add context or pass all: true' });
        expect(await edit.execute(
            { folder: 'workspace', path: 'a.ts', old: '= 1', new: '= 2', all: true }, ctx))
            .toEqual({ ok: true, text: 'edited a.ts (2 replacements)' });
        expect(files.get('a.ts')).toBe('let x = 2; let y = 2;');
        expect(await edit.execute({ folder: 'workspace', path: 'c.ts', old: 'a', new: 'b' }, ctx))
            .toEqual({ ok: false, text: 'c.ts: not found' });
    });

    it('Regression_2026_12_file_args: rejects missing text instead of erasing file content', async () => {
        const plugin = makeBrowserWorkspacePlugin({ enableJsRunner: false });
        const workspace = plugin.workspace!;
        await workspace.writeFiles([{ path: 'a.txt', content: 'keep' }]);
        const ctx = makeContext(workspace);
        expect(await findTool(plugin.tools, 'write').execute({ path: 'a.txt' }, ctx))
            .toMatchObject({ ok: false });
        expect(await findTool(plugin.tools, 'edit').execute({ path: 'a.txt', old: 'keep' }, ctx))
            .toMatchObject({ ok: false });
        expect((await workspace.readFiles(['a.txt']))['a.txt'].content).toBe('keep');
    });
});

/** Runs `code` with the helpers in Node, in a folder holding `FILES` and `extraFiles`, returning
 *  its output or throwing its error output. */
function runNode(
    code: string, extraFiles: Record<string, string> = {}, typescript = false,
    folders?: (folder: string) => Record<string, string>,
): string {
    folder ??= mkdtempSync(path.join(tmpdir(), 'arc-helpers-'));
    for (const [file, content] of Object.entries({ ...FILES, ...extraFiles })) {
        mkdirSync(path.dirname(path.join(folder, file)), { recursive: true });
        writeFileSync(path.join(folder, file), content);
    }
    const script = `${folder}-script.mjs`;
    writeFileSync(script, makeHelperScript(code, 'node', typescript, folders?.(folder)));
    const run = spawnSync(process.execPath, [script], { cwd: folder, encoding: 'utf8' });
    rmSync(script);
    if (run.status !== 0) {
        throw new Error(run.stderr);
    }
    return run.stdout;
}

function makeContext(workspace: WorkspaceTools, workingFolder?: string): ToolExecutionContext {
    return {
        threadId: 't', turnId: 'u', workingFolder, folders: getFolders(undefined, workingFolder),
        setOpenFolders: () => {}, workspace, signal: new AbortController().signal,
        openPane: () => {},
        emitHtmlLink: link => ({ id: 'l', ...link }),
        emitInlineHtml: (html, title) => ({ id: 'h', html, title }),
        askUser: async input => ({ id: 'q', createdAt: 0, status: 'cancelled', ...input }),
    };
}

function findTool(tools: readonly ToolDefinition[], name: string): ToolDefinition {
    const tool = tools.find(item => item.name === name);
    if (!tool) {
        throw new Error(`No tool ${name}`);
    }
    return tool;
}
