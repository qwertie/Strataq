/** Reads the engine's C++ sources for the source rules (the `*.test.ts` files beside this one), which look for calls
 *  and names in the code, and helps those rules report what they find. */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';

/** The checkout's root folder, which the paths the rules print are relative to. */
export const ROOT = path.resolve(import.meta.dirname, '../..');
/** Matches the source of a test, parity, bench or screen program. Such a program is not an engine: it may keep its
 *  own knobs and make its own runtime calls. */
export const TEST_PROGRAM = /_(test|parity|bench|screen)\.(cpp|cu)$/;

const CPP_SUFFIXES = new Set(['.cpp', '.cc', '.c', '.hpp', '.h', '.inc', '.inl', '.cu', '.cuh']);
/** Matches a raw string, a comment, a string or a character literal. A quote right after a letter or digit is a digit
 *  separator (`1'000`), not the start of a character literal. */
const COMMENT_OR_LITERAL = new RegExp(String.raw`R"(?<delimiter>[^\s()\\]{0,16})\(.*?\)\k<delimiter>"|` +
    String.raw`//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|(?<!\w)(?:u8|[uUL])?'(?:\\.|[^'\\\n])*'`, 'gs');

/** One C++ file of the checkout. */
export interface CppFile {
    /** The path from ROOT, with `/` between folders, as the rules print it. */
    rel: string;
    text: string;
}

/** Gets each C++ file under `folders` (paths from ROOT) that git tracks or would add (a new file it does not
 *  ignore), in path order. */
export function readCppFiles(...folders: string[]): CppFile[] {
    return listFiles(...folders).filter(rel => CPP_SUFFIXES.has(path.extname(rel)))
        .map(rel => ({ rel, text: readFileSync(path.join(ROOT, rel), 'utf8') }));
}

/** Gets C++ text with each comment and literal replaced by a space, so that a search finds only code. */
export function stripCommentsAndLiterals(text: string): string {
    return text.replace(COMMENT_OR_LITERAL, ' ');
}

/** Gets C++ text with each comment replaced by a space, keeping the literals. */
export function stripComments(text: string): string {
    return text.replace(COMMENT_OR_LITERAL, m => m.startsWith('//') || m.startsWith('/*') ? ' ' : m);
}

/** Gets what each ordinary string literal of C++ text holds between its quotes, escapes as written. Raw strings and
 *  literals inside comments are left out. */
export function findStrings(text: string): string[] {
    return Array.from(text.matchAll(COMMENT_OR_LITERAL), m => m[0]).filter(m => m.startsWith('"'))
        .map(m => m.slice(1, -1));
}

/** Gets the files under `folders` (paths from ROOT) that git tracks or would add and that exist, in path order. */
export function listFiles(...folders: string[]): string[] {
    const listing = execFileSync('git', ['ls-files', '--cached', '--others', '--exclude-standard', '--', ...folders],
        { cwd: ROOT, encoding: 'utf8', maxBuffer: 256 << 20 });
    return listing.split('\n').filter(rel => rel && existsSync(path.join(ROOT, rel))).sort();
}

/** Fails with `advice` followed by one line per problem when `problems` is not empty. */
export function expectNone(problems: Iterable<string>, advice: string): void {
    const list = [...new Set(problems)].sort();
    assert.ok(list.length === 0, `${advice}:\n${list.join('\n')}`);
}
