// The helpers that the `run` tool's JavaScript gets (`ls`, `read`, `find`...): one JS source that
// runs both in Node (remote workspaces) and in QuickJS (the browser workspace), on top of a few
// file operations (`__io`) that each runtime supplies. Their output is small by default, so that a
// careless call can't flood the agent's context window.

/** Makes what the agent learns about the helpers; each workspace adds a sentence about its runtime.
 *  With `hasFolders`, they take the name of an open folder first (see `makeHelperScript`). */
export function makeHelpersPrompt(hasFolders: boolean): string {
    const f = hasFolders ? 'folder, ' : '';
    return HELPERS_PROMPT.replaceAll('FOLDER, ', f);
}

const HELPERS_PROMPT = [
    'Read and search files with code, using the `run` tool; these helpers are predefined:',
    '- `ls(FOLDER, path?, {maxLength?})`: the entries of a directory with sizes.',
    '  `lsRec(FOLDER, path?, {skip?, maxDepth?, maxLength?})`: the tree,',
    '  skipping node_modules and names starting with "." unless `skip` says otherwise.',
    '- `read(FOLDER, path, from?, to?, {maxLength?})`: lines as "<number><tab><text>";',
    '  a negative `from` gives the last lines.',
    '  `text(FOLDER, path)`: the raw content, for code to process.',
    '- `find(FOLDER, pattern, where?, context?, {skip?, maxMatches?, maxLength?})`: matching lines',
    '  (a string matches literally), at most 50 by default; `.paths` lists all the files that match.',
    '- `write(FOLDER, path, content)`, `edit(FOLDER, path, old, new, {all?})`: changes made by code.',
    'Listings, numbered reads and search results stop at 32768 characters; a line starting with ✂ says what was',
    'left out and how to see it. A program that is one expression shows its value; otherwise',
    '`return` a value or use `console.log`. Prefer single quotes in code. To write literal file',
    'content, use the `write` and `edit` tools instead of code.',
].join('\n');

/** Where helper scripts run: Node (as an ES module) or the browser workspace's QuickJS. */
export type HelperRuntime = 'node' | 'quickjs';

/** Makes the script that runs `code` (TypeScript if `typescript`, which needs Node 22.13 or
 *  later) with the helpers in `runtime`. The script prints the value of `code` if it is one
 *  expression; in Node, an error ends it with exit code 1 and a one-line message.
 *
 *  In Node, `code` runs as an ES module whose imports resolve as if it were a file in the working
 *  folder (which needs Node 22.15 or later), and a missing local `.js` file falls back to the
 *  `.ts` one, as TypeScript's NodeNext resolution allows.
 *
 *  With `folders`, the paths of the open folders by name, the helpers take a name first, and refuse
 *  paths outside that folder. */
export function makeHelperScript(
    code: string, runtime: HelperRuntime, typescript = false, folders?: Readonly<Record<string, string>>,
): string {
    const source = JSON.stringify(code);
    const setup = `const __arcFolders = ${JSON.stringify(folders)};`;
    return runtime === 'node'
        ? `${NODE_IO}\n${NODE_IMPORT}\n${setup}\n${PRELUDE}\n`
            + `try {\n    await __arcRun(${source}, (imports, body) => __arcImport(imports, body, ${typescript}));\n`
            + '} catch (error) {\n'
            + '    console.error(error instanceof Error ? error.name + \': \' + error.message : String(error));\n'
            + '    process.exitCode = 1;\n}\n'
        : `${QUICKJS_IO}\n${setup}\n${PRELUDE}\n__arcRun(${source}, __arcImport);\n`;
}

/** Replaces `old` with `replacement` in `content`, which must hold `old` exactly once unless
 *  `all`. The prelude's `edit` works the same way. */
export function applyEdit(
    content: string,
    old: string,
    replacement: string,
    all = false,
): { text: string; count: number } {
    if (!old) {
        throw new Error('the old text is empty');
    }
    const count = content.split(old).length - 1;
    if (count === 0) {
        throw new Error('the old text was not found');
    }
    if (count > 1 && !all) {
        throw new Error(`the old text occurs ${count} times; add context or pass all: true`);
    }
    return { text: content.split(old).join(replacement), count };
}

// `__io` in Node: `stat` gives undefined for a missing path, and `read` gives `{ size }` alone for
// a binary file (one with a NUL byte near its start).
const NODE_IO = String.raw`import * as fs from 'node:fs';
import * as nodeModule from 'node:module';
import * as nodePath from 'node:path';
import { pathToFileURL } from 'node:url';
const __io = {
    // Gives undefined for a path outside the folder
    resolve(folder, path) {
        const full = nodePath.resolve(folder, path);
        const relative = nodePath.relative(folder, full);
        return /^\.\.($|[\\/])/.test(relative) || nodePath.isAbsolute(relative) ? undefined : full;
    },
    stat(path) {
        try {
            const stats = fs.statSync(path);
            return { isFolder: stats.isDirectory(), size: stats.size };
        } catch {
            return undefined;
        }
    },
    read(path) {
        const bytes = fs.readFileSync(path);
        return bytes.subarray(0, 8000).includes(0) ? { size: bytes.length } : { text: bytes.toString('utf8') };
    },
    write(path, text) {
        fs.mkdirSync(nodePath.dirname(path), { recursive: true });
        fs.writeFileSync(path, text);
    },
    list(folder) {
        return fs.readdirSync(folder, { withFileTypes: true }).map(item => item.isDirectory()
            ? { name: item.name, isFolder: true }
            : { name: item.name, isFolder: false, size: __io.stat(nodePath.join(folder, item.name))?.size ?? 0 });
    },
};
globalThis.fs = fs;`;

// `__arcImport(imports, body, typescript)` in Node: loads a module made of `imports` and a default
// export, an async function with `body`. A resolve hook makes the module's imports resolve from the
// working folder. Experimental features' warnings are left out of the output.
const NODE_IMPORT = String.raw`const __arcFolderURL = pathToFileURL(process.cwd() + '/').href;
const __arcEmitWarning = process.emitWarning;
process.emitWarning = (warning, ...rest) => {
    const type = typeof rest[0] === 'string' ? rest[0] : rest[0]?.type;
    if ((warning?.name ?? type) !== 'ExperimentalWarning') {
        __arcEmitWarning.call(process, warning, ...rest);
    }
};
nodeModule.registerHooks?.({
    resolve(specifier, context, nextResolve) {
        const parentURL = context.parentURL?.startsWith('data:') ? __arcFolderURL : context.parentURL;
        try {
            return nextResolve(specifier, { ...context, parentURL });
        } catch (error) {
            const isLocalJs = error.code === 'ERR_MODULE_NOT_FOUND'
                && /^\.\.?\//.test(specifier) && specifier.endsWith('.js')
                && !parentURL?.includes('/node_modules/');
            if (!isLocalJs) {
                throw error;
            }
            return nextResolve(specifier.slice(0, -3) + '.ts', { ...context, parentURL });
        }
    },
});
async function __arcImport(imports, body, typescript) {
    let source = imports + '\nexport default async function () {\n' + body + '\n}';
    if (typescript) {
        if (!nodeModule.stripTypeScriptTypes) {
            throw new Error('TypeScript needs Node 22.13 or later; use js instead');
        }
        source = nodeModule.stripTypeScriptTypes(source, { mode: 'transform' });
    }
    const url = 'data:text/javascript,' + encodeURIComponent(source);
    return (await import(url)).default;
}`;

// `__io` in QuickJS, from the workspace's `fs` (whose `readdirSync` lists every file below a
// folder) and `__hostStat`.
const QUICKJS_IO = String.raw`const __io = {
    stat(path) {
        const stats = __hostStat(path);
        return stats === undefined ? undefined : JSON.parse(stats);
    },
    read(path) {
        const stats = __io.stat(path);
        return stats.binary ? { size: stats.size } : { text: fs.readFileSync(path) };
    },
    write(path, text) {
        fs.writeFileSync(path, text);
    },
    list(folder) {
        const items = new Map();
        for (const below of fs.readdirSync(folder === '.' ? '' : folder)) {
            const slash = below.indexOf('/');
            const name = slash < 0 ? below : below.slice(0, slash);
            if (!items.has(name)) {
                const path = folder === '.' ? name : folder + '/' + name;
                items.set(name, slash < 0
                    ? { name, isFolder: false, size: __io.stat(path).size }
                    : { name, isFolder: true });
            }
        }
        return [...items.values()];
    },
};
function __arcImport(imports, body) {
    if (imports) {
        throw new Error('import is not available in this sandbox');
    }
    return new Function('return async function () {\n' + body + '\n}')();
}`;

// The helpers, and `__arcRun(code, compile)`, which splits the leading imports from `code` and
// asks `compile` for an async function with the rest as its body, first as one expression whose
// value it prints, then as statements. A syntax error prevents module evaluation; imported
// dependencies are cached if evaluation itself fails, so retrying doesn't evaluate them twice.
// Listings and matches are arrays whose own `toString` gives their compact text, which `console`
// methods also use.
const PRELUDE = String.raw`const __arcRun = (() => {
    const MAX_LENGTH = 32768;
    const MAX_MATCHES = 50;
    const DEFAULT_SKIP = ['node_modules', /^\./];

    for (const name of ['log', 'info', 'warn', 'error']) {
        const original = console[name];
        console[name] = (...args) => original.apply(console, args.map(showArg));
    }
    /** The open folder that the running helper works in, if there are several. */
    let current;
    for (const [name, helper] of Object.entries({ ls, lsRec, read, text, find, write, edit })) {
        globalThis[name] = __arcFolders
            ? (folder, ...args) => runInFolder(findFolder(folder), () => helper(...args))
            : helper;
    }
    // The import declarations at the start of code, with the comments around them; not import(...),
    // whose "(" can't come before the specifier
    const FILLER = /(?:\s|\/\/[^\n]*|\/\*[\s\S]*?\*\/)*/.source;
    const CLAUSE = /import(?=[\s{*'"])(?:\/\*[\s\S]*?\*\/|[^;'"(])*?/.source;
    const SPECIFIER = /(['"])[^'"\n]*\1(?:\s*with\s*\{[^}]*\})?\s*;?/.source;
    const LEADING_IMPORTS = new RegExp('^(?:' + FILLER + CLAUSE + SPECIFIER + ')*');
    return async (code, compile) => {
        const imports = LEADING_IMPORTS.exec(code)[0];
        const body = code.slice(imports.length);
        let run;
        try {
            run = await compile(imports, 'return (\n' + body.replace(/;\s*$/, '') + '\n);');
        } catch {
            run = await compile(imports, body);
        }
        const value = await run();
        if (value !== undefined) {
            console.log(show(value));
        }
    };

    function findFolder(given) {
        const wanted = Array.isArray(given) ? given[0] : given;
        const match = Object.entries(__arcFolders)
            .find(([name, path]) => name === wanted || cleanPath(path) === cleanPath(wanted));
        if (!match) {
            throw new Error(quote(given) + ' is not an open folder. Give the name of one first: '
                + Object.keys(__arcFolders).map(quote).join(', ') + '. The openFolder tool opens others.');
        }
        return { name: match[0], path: match[1] };
    }

    function runInFolder(folder, action) {
        const previous = current;
        current = folder;
        try {
            return action();
        } finally {
            current = previous;
        }
    }

    function locate(path) {
        const full = current ? __io.resolve(current.path, path) : path;
        if (full === undefined) {
            throw new Error(path + ': outside the folder ' + quote(current.name)
                + '. Open the folder it is in with the openFolder tool.');
        }
        return full;
    }

    function ls(folder = '.', limits = {}) {
        const base = cleanPath(folder);
        const entries = listFolder(base).map(item => makeEntry(base, item));
        return makeShowable(entries, formatEntries, limits.maxLength,
            max => makeCall('ls', [base, {maxLength: max}]));
    }

    function lsRec(folder = '.', options = {}) {
        const entries = [];
        walk(cleanPath(folder), options.skip || DEFAULT_SKIP, options.maxDepth || Infinity, 1, entries);
        return makeShowable(entries, formatEntries, options.maxLength,
            max => makeCall('lsRec', [folder, {...options, maxLength: max}]));
    }

    function read(path, from, to, limits = {}) {
        const file = readFile(path);
        if (file.text === undefined) {
            return path + ': binary, ' + formatSize(file.size);
        }
        const lines = splitLines(file.text);
        const count = lines.length;
        const first = from === undefined ? 1 : from < 0 ? Math.max(1, count + from + 1) : Math.max(1, from);
        const last = to === undefined ? count : Math.min(to, count);
        if (first > last) {
            return path + ' has ' + count + ' lines';
        }
        const max = limits.maxLength || MAX_LENGTH;
        let out = first === 1 && last === count
            ? path + ' (' + count + ' lines)'
            : path + ': lines ' + first + '-' + last + ' of ' + count;
        for (let n = first; n <= last; n++) {
            const line = '\n' + n + '\t' + lines[n - 1];
            if (out.length + line.length > max) {
                const nextLimit = Math.max(MAX_LENGTH, max * 2);
                const args = nextLimit > MAX_LENGTH ? [path, n, to, {maxLength: nextLimit}]
                    : to === undefined ? [path, n] : [path, n, to];
                const call = makeCall('read', args);
                return out + line.slice(0, Math.max(0, max - out.length)) + '\n✂ cut at ' + max
                    + ' chars, in line ' + n + ' of ' + count + '. Continue: ' + call;
            }
            out += line;
        }
        return out;
    }

    function text(path) {
        const file = readFile(path);
        if (file.text === undefined) {
            throw new Error(path + ': binary');
        }
        return file.text;
    }

    function find(pattern, where = '.', context = 0, options = {}) {
        const isMatch = typeof pattern === 'string'
            ? line => line.includes(pattern)
            : line => {
                pattern.lastIndex = 0;
                return pattern.test(line);
            };
        const maxMatches = options.maxMatches || MAX_MATCHES;
        const matches = [];
        const paths = new Set();
        let total = 0;
        for (const path of findFiles(where, options.skip || DEFAULT_SKIP)) {
            const file = readFile(path);
            const lines = file.text === undefined ? [] : splitLines(file.text);
            lines.forEach((line, i) => {
                if (isMatch(line)) {
                    total++;
                    paths.add(path);
                    if (matches.length < maxMatches) {
                        const before = lines.slice(Math.max(0, i - context), i);
                        const after = lines.slice(i + 1, i + 1 + context);
                        matches.push({ path, line: i + 1, text: line, before, after });
                    }
                }
            });
        }
        const continueWith = max => makeCall('find', [pattern, where, context, {...options,
            maxMatches: total > matches.length ? maxMatches * 4 : maxMatches, maxLength: max}]);
        Object.defineProperty(matches, 'paths', {
            value: makeShowable([...paths], JSON.stringify, options.maxLength, max => continueWith(max) + '.paths'),
        });
        const note = total > matches.length
            ? '✂ stopped after ' + matches.length + ' matches (' + total + ' in ' + paths.size + ' files). '
                + 'Continue: ' + continueWith(options.maxLength || MAX_LENGTH)
            : undefined;
        return makeShowable(matches, formatMatches, options.maxLength, continueWith, note);
    }

    function write(path, content) {
        __io.write(locate(cleanPath(path)), String(content));
        return 'wrote ' + path;
    }

    function edit(path, old, replacement, options = {}) {
        const content = text(path);
        if (!old) {
            throw new Error(path + ': the old text is empty');
        }
        const count = content.split(old).length - 1;
        if (count === 0) {
            throw new Error(path + ': the old text was not found');
        }
        if (count > 1 && !options.all) {
            throw new Error(path + ': the old text occurs ' + count + ' times; add context or pass {all: true}');
        }
        __io.write(locate(cleanPath(path)), content.split(old).join(replacement));
        return 'edited ' + path + ' (' + count + (count === 1 ? ' replacement)' : ' replacements)');
    }

    function walk(folder, skip, maxDepth, depth, entries) {
        for (const item of listFolder(folder)) {
            if (skip.some(rule => (typeof rule === 'string' ? rule === item.name : rule.test(item.name)))) {
                continue;
            }
            if (item.isFolder && depth < maxDepth) {
                walk(joinPath(folder, item.name), skip, maxDepth, depth + 1, entries);
            } else {
                entries.push(makeEntry(folder, item));
            }
        }
    }

    function findFiles(where, skip) {
        const files = [];
        for (const path of [].concat(where)) {
            const clean = cleanPath(path);
            if (statPath(clean).isFolder) {
                const entries = [];
                walk(clean, skip, Infinity, 1, entries);
                files.push(...entries.map(entry => entry.path));
            } else {
                files.push(clean);
            }
        }
        return files;
    }

    function readFile(path) {
        const clean = cleanPath(path);
        if (statPath(clean).isFolder) {
            throw new Error(path + ': is a folder');
        }
        return __io.read(locate(clean));
    }

    function listFolder(folder) {
        if (!statPath(folder).isFolder) {
            throw new Error(folder + ': not a folder');
        }
        return __io.list(locate(folder)).sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    }

    function statPath(path) {
        const stats = __io.stat(locate(path));
        if (!stats) {
            throw new Error(path + ': not found');
        }
        return stats;
    }

    function makeEntry(folder, item) {
        const path = joinPath(folder, item.name);
        return item.isFolder ? { path: path + '/', isFolder: true } : { path, isFolder: false, size: item.size };
    }

    function makeShowable(value, format, maxLength, continueWith, note) {
        const folder = current;
        Object.defineProperty(value, 'toString', {
            value: () => runInFolder(folder, () => (
                limitText(format(value), maxLength || MAX_LENGTH, continueWith) + (note ? '\n' + note : '')
            )),
        });
        return value;
    }

    function limitText(text, max, continueWith) {
        if (text.length <= max) {
            return text;
        }
        const end = text.lastIndexOf('\n', max);
        const kept = text.slice(0, end > 0 ? end : max);
        return kept + '\n✂ cut at ' + max + ' chars (' + kept.split('\n').length + ' of ' + text.split('\n').length
            + ' lines). Continue: ' + continueWith(max * 2);
    }

    function formatEntries(entries) {
        return entries.map(entry => (entry.isFolder ? entry.path : entry.path + '  ' + formatSize(entry.size)))
            .join('\n') || '(empty)';
    }

    function formatMatches(matches) {
        const byPath = new Map();
        for (const match of matches) {
            const lines = byPath.get(match.path) || new Map();
            byPath.set(match.path, lines);
            match.before.forEach((line, k) => addLine(lines, match.line - match.before.length + k, '-' + line));
            lines.set(match.line, match.line + ':' + match.text);
            match.after.forEach((line, k) => addLine(lines, match.line + 1 + k, '-' + line));
        }
        const out = [];
        for (const [path, lines] of byPath) {
            out.push(path);
            let previous;
            for (const n of [...lines.keys()].sort((a, b) => a - b)) {
                if (previous !== undefined && n > previous + 1) {
                    out.push('--');
                }
                out.push(lines.get(n));
                previous = n;
            }
        }
        return out.join('\n') || '(no matches)';
    }

    function addLine(lines, n, marked) {
        if (!lines.has(n)) {
            lines.set(n, n + marked);
        }
    }

    function splitLines(content) {
        const lines = content.split('\n');
        if (lines[lines.length - 1] === '') {
            lines.pop();
        }
        return lines.map(line => (line.endsWith('\r') ? line.slice(0, -1) : line));
    }

    function cleanPath(path) {
        const clean = String(path).replace(/\\/g, '/').replace(/^(\.\/)+/, '');
        return /^\/+$/.test(clean) ? '/' : /^[a-z]:\/+$/i.test(clean) ? clean.slice(0, 2) + '/'
            : clean.replace(/\/+$/, '') || '.';
    }

    function joinPath(folder, name) {
        return folder === '.' ? name : folder + (folder.endsWith('/') ? '' : '/') + name;
    }

    function formatSize(size) {
        return size < 1000 ? String(size)
            : size < 1e6 ? (size / 1024).toFixed(size < 10240 ? 1 : 0) + 'K'
            : (size / 1048576).toFixed(1) + 'M';
    }

    function quote(value) {
        if (Array.isArray(value)) {
            return '[' + value.map(quote).join(', ') + ']';
        }
        if (value instanceof RegExp) {
            return String(value);
        }
        if (value !== null && typeof value === 'object') {
            return '{' + Object.entries(value).map(([key, item]) => JSON.stringify(key) + ': ' + quote(item))
                .join(', ') + '}';
        }
        return typeof value === 'string' ? "'" + JSON.stringify(value).slice(1, -1).replace(/'/g, "\\'") + "'"
            : String(value);
    }

    function makeCall(name, args) {
        return name + '(' + (current ? [current.name, ...args] : args).map(quote).join(', ') + ')';
    }

    function show(value) {
        const shown = showArg(value);
        if (typeof shown === 'string') {
            return shown;
        }
        try {
            return JSON.stringify(value) ?? String(value);
        } catch {
            return String(value);
        }
    }

    function showArg(value) {
        return value !== null && typeof value === 'object' && Object.prototype.hasOwnProperty.call(value, 'toString')
            ? String(value)
            : value;
    }
})();`;
