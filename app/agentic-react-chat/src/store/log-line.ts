import type { ChatTurn, TurnPart } from '../types.js';
import { hasStrings, isRecord } from './json-file.js';
import { areOptionalPictures } from './picture-files.js';
import type { JsonPath } from './stored-strings.js';

export type TurnFields = Omit<ChatTurn, 'parts'>;

/** Where a string is that a line has only the start of: its place in the part, and its place in a
 *  piece of the work file. */
export type WorkRef = [path: JsonPath, piece: number, start: number, length: number, bytes: number];

/** Where a piece of the work file is. `hash` (of the decompressed text) tells whether it is still
 *  there: a work file may be deleted and then written again. */
export type Piece = [offset: number, bytes: number, chars: number, hash: string];

/** A line of a turns file. Each says what it is about (`n` is the number of a turn in the
 *  conversation), so that if some are damaged, the others still make sense. */
export type LogLine =
    /** Sets the fields of a turn. `from` is set where the turn starts, or continues in a new file,
     *  and is the number of its first part there. */
    | { turn: TurnFields; n: number; from?: number }
    /** Adds or replaces part `i`. */
    | { part: TurnPart; n: number; i: number; work?: WorkRef[] }
    /** Removes the parts from number `length` on. */
    | { length: number; n: number }
    /** Tells where piece `index` of the work file is. */
    | { piece: Piece; index: number };

/** More turns, parts or pieces than this can only be a damaged number, which would make the reader
 *  add as many substitutes for what is missing. */
const MAX_INDEX = 99_999;

/** Checks the parts of a line that would cause errors if they were missing. */
export function isLogLine(line: unknown): line is LogLine {
    if (!isRecord(line)) {
        return false;
    }
    if ('piece' in line) {
        return isIndex(line.index) && Array.isArray(line.piece) && line.piece.length === 4
            && line.piece.slice(0, 3).every(isSize);
    }
    return isIndex(line.n) && ('turn' in line ? isTurnFields(line.turn) && isOptionalIndex(line.from)
        : 'part' in line ? isIndex(line.i) && isTurnPart(line.part) && (line.work === undefined || isWork(line.work))
        : isIndex(line.length));
}

export function isTurnPart(part: unknown): part is TurnPart {
    return isRecord(part) && typeof part.kind === 'string' && Object.hasOwn(PART_CHECKS, part.kind)
        && PART_CHECKS[part.kind as TurnPart['kind']](part);
}

/** Whether `value` can be the number of a turn, a part, a piece or a file. */
export function isIndex(value: unknown): value is number {
    return isSize(value) && value <= MAX_INDEX;
}

export function isOptionalIndex(value: unknown): value is number | undefined {
    return value === undefined || isIndex(value);
}

/** Whether `value` can be a number of bytes or characters. */
export function isSize(value: unknown): value is number {
    return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

const PART_CHECKS: Record<TurnPart['kind'], (part: Record<string, unknown>) => boolean> = {
    text: part => hasStrings(part, 'text'),
    reasoning: part => hasStrings(part, 'text'),
    tool: ({ call }) => hasStrings(call, 'id', 'name') && isRecord(call.arguments)
        && (call.result === undefined
            || (hasStrings(call.result, 'text') && areOptionalPictures(call.result.pictures))),
    question: ({ question }) => hasStrings(question, 'id', 'question', 'status'),
    'html-link': ({ link }) => hasStrings(link, 'id', 'path'),
    'inline-html': ({ html }) => hasStrings(html, 'id', 'html'),
    compaction: () => true,
};

function isTurnFields(turn: unknown): turn is TurnFields {
    return hasStrings(turn, 'id') && (turn.role === 'user' || turn.role === 'assistant')
        && typeof turn.createdAt === 'number' && areOptionalPictures(turn.pictures);
}

function isWork(work: unknown): work is WorkRef[] {
    return Array.isArray(work) && work.every(ref => Array.isArray(ref) && ref.length === 5
        && Array.isArray(ref[0]) && isIndex(ref[1]) && ref.slice(2).every(isSize));
}
