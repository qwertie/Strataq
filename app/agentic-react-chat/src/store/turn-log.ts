import { t } from '../translation.js';
import type { ChatTurn, ImageAttachment, TurnPart } from '../types.js';
import { decodeText, encodeText, gunzip, gzip, hashText } from './encoding.js';
import { getDamagedNames, isRecord, readJsonFile, tryParseJson, writeJsonFile } from './json-file.js';
import {
    isIndex, isLogLine, isOptionalIndex, isSize, isTurnPart, type LogLine, type Piece, type TurnFields, type WorkRef,
} from './log-line.js';
import { isLostPicture, loadPictures, savePictures } from './picture-files.js';
import { concatBytes, type StoreFiles } from './store-files.js';
import { formatSize, mapStrings } from './stored-strings.js';

// A conversation's turns are stored in its folder as
//   turns.1.jsonl    one JSON `LogLine` per line, usually one for each finished part of a turn.
//   work.1.gz        "busywork": the long strings of tool calls and reasoning, of which the lines
//                    keep only the start. It consists of pieces that are compressed separately.
//   pending.json     what isn't in those files yet (`Pending`), rewritten on each save.
//   pictures/        see `savePictures`.
// The turns and work files are only appended to (except by a rewind). A compaction starts new ones
// (turns.2.jsonl...), so that older ones can be deleted without losing what the agent has in
// context. Work files can be deleted too: the agent is then told what it lost.

/** Longest string of a tool call or reasoning that is kept whole in the turns file. */
const MAX_INLINE_BYTES = 255;
/** How much of a longer string the turns file keeps. */
const HEAD_BYTES = 200;
/** Busywork is compressed once there is this much, as short texts compress badly by themselves,
 *  or this much at the end of a turn. */
const PIECE_CHARS = 65536;
const MIN_PIECE_CHARS = 8192;

/** Stands for a part that couldn't be read. */
const LOST_PART: TurnPart = { kind: 'text', text: '⚠ *This part of the conversation could not be read.*' };
/** How many damaged lines of a file a problem's description lists. */
const MAX_LISTED_LINES = 10;

/** The contents of `pending.json`. */
interface Pending {
    /** The number and size of the turns file when this was written. If the file has grown since (as
     *  the app crashed in between), its lines are newer than `parts`. */
    segment: number;
    size: number;
    /** The next piece of the work file, uncompressed, and its number. */
    work: string;
    piece: number;
    /** The parts of turn `n`, in progress, from number `from` on, which may still change. */
    n?: number;
    from?: number;
    parts?: readonly TurnPart[];
}

interface Entry {
    turn: ChatTurn;
    /** Its number in the conversation. */
    n: number;
    /** The number of the first part of `turn`, if a deleted turns file had the ones before. */
    base: number;
    /** How many of its parts the turns files have, and how many of those are up to date there; newer
     *  versions of the others are in `pending.json`. */
    logged: number;
    settled: number;
    /** Where its first and last lines are. */
    start: Position;
    end: Position;
    /** The last line that removed parts, which older pending parts mustn't bring back. */
    partsCut?: Position;
    /** Whether `turn` has its long strings and pictures. */
    isComplete: boolean;
    /** The strings to load from the work files, by index of their part. */
    work: Map<number, { segment: number; refs: WorkRef[] }>;
}

interface Position {
    segment: number;
    offset: number;
}

/** The turns of a conversation, as stored in the files of its folder. */
export class TurnLog {
    private readonly entries: Entry[] = [];
    /** The number of the turns file in use, and its size with `lines`. */
    private segment = 1;
    private size = 0;
    /** The pieces of each work file, by its number, and where the turns file mentions them. Lost
     *  ones are left out of the arrays. */
    private readonly pieces = new Map<number, { piece: Piece; offset: number }[]>();
    /** Lines to append to the turns file. */
    private lines: Uint8Array[] = [];
    /** The next piece of the work file, and its number. */
    private work = '';
    private piece = 0;
    /** The turn whose last parts are in `pending.json`. */
    private unfinished: Entry | undefined;
    private readonly foundProblems = new Set<string>();
    /** The turns files whose last line was incomplete. */
    private readonly cutSegments = new Set<number>();

    private constructor(private readonly files: StoreFiles, public folder: string) {}

    /** Reads the turns in `folder`, which needn't exist, and as many as possible if its files are
     *  damaged (see `problems`). */
    static async open(files: StoreFiles, folder: string): Promise<TurnLog> {
        const log = new TurnLog(files, folder);
        const names = await files.list(folder);
        const segments = names.flatMap(name => /^turns\.(\d+)\.jsonl$/.exec(name)?.[1] ?? []).map(Number);
        for (const [i, segment] of segments.sort((a, b) => a - b).entries()) {
            for (let missing = segments[i - 1] + 1; missing < segment; missing++) {
                log.foundProblems.add(t('{file} is missing', { file: `turns.${missing}.jsonl` }));
            }
            await log.readSegment(segment);
        }
        const { size } = log;
        log.piece = log.getPieces().length;
        const pending = await readJsonFile(files, folder, 'pending.json', isPending);
        if (pending) {
            await log.readPending(pending);
        }
        if (pending?.segment === log.segment && pending.size === size) {
            // What was being added when the app crashed is in `pending`, or a slightly older version
            log.cutSegments.delete(log.segment);
        }
        for (const segment of log.cutSegments) {
            log.foundProblems.add(t('The last line of {file} was incomplete, so it was removed', {
                file: `turns.${segment}.jsonl`,
            }));
        }
        for (const file of getDamagedNames(await files.list(folder))) {
            log.foundProblems.add(t("{file} can't be read, so it was renamed to {file}.damaged", { file }));
        }
        return log;
    }

    /** Tells what is wrong with the files, as far as they were read. */
    get problems(): readonly string[] {
        return [...this.foundProblems];
    }

    get length(): number {
        return this.entries.length;
    }

    /** The turns with their text, but not all of their tool calls and reasoning (see `load`). */
    get outlines(): readonly ChatTurn[] {
        return this.entries.map(entry => entry.turn);
    }

    /** Loads the turns from index `start` to `end`. */
    async load(start = 0, end = this.entries.length): Promise<ChatTurn[]> {
        const entries = this.entries.slice(start, end);
        await this.complete(entries);
        return entries.map(entry => mapStrings(entry.turn, text => text));
    }

    /** Adds or updates turns. If it fails, the log must be opened again. */
    async save(turns: readonly ChatTurn[]): Promise<void> {
        for (const turn of mapStrings(turns, text => text)) {
            let entry = this.entries.find(item => item.turn.id === turn.id);
            if (entry) {
                await this.complete([entry]);
            }
            if (this.unfinished && this.unfinished !== entry) {
                // Only one turn can be in `pending.json`
                await this.logTurn(this.unfinished, this.unfinished.turn, true);
            }
            if (!entry) {
                const n = (this.entries.at(-1)?.n ?? -1) + 1;
                entry = this.addEntry(getFields(turn), n, 0, { segment: this.segment, offset: this.size }, true);
                await this.addTurnLine(entry, 0);
            }
            await this.logTurn(entry, turn, turn.role === 'user' || turn.completedAt !== undefined);
        }
        if (!this.unfinished && this.work.length >= MIN_PIECE_CHARS) {
            await this.writePiece();
        }
        await this.writeLines();
        await this.writePending();
    }

    /** Removes the turn at `index` and those after it. If it fails, the log must be opened again. */
    async truncate(index: number): Promise<void> {
        // Turns start in order unless the lines that started some are damaged
        const cut = this.entries.slice(index).map(entry => entry.start)
            .reduce((first, start) => (isBefore(start, first) ? start : first));
        const kept = this.entries.slice(0, index);
        // Lines about the turns kept may be after the cut, e.g. how a background subagent ended
        const changed = kept.filter(entry => !isBefore(entry.end, cut));
        await this.complete(changed);
        if (cut.segment < this.segment) {
            this.work = '';
        }
        for (; this.segment > cut.segment; this.segment--) {
            await this.files.remove(this.getPath('turns'));
            await this.files.remove(this.getPath('work'));
            this.pieces.delete(this.segment);
        }
        await this.files.truncate(this.getPath('turns'), cut.offset);
        this.size = cut.offset;
        this.unfinished = undefined;
        this.entries.length = index;
        this.getPieces().forEach((item, i) => {
            if (item.offset >= cut.offset) {
                item.offset = this.addLine({ piece: item.piece, index: i });
            }
        });
        if (!this.work) {
            this.piece = this.getPieces().length;
        }
        for (const entry of changed) {
            const { turn } = entry;
            const hasStart = isBefore(entry.start, cut);
            await this.addTurnLine(entry, hasStart ? undefined : entry.base);
            entry.start = hasStart ? entry.start : entry.end;
            // The surviving lines may describe a longer, older version of this turn
            this.addLineAbout(entry, { length: entry.base, n: entry.n });
            entry.turn = { ...turn, parts: [] };
            entry.logged = entry.settled = 0;
            await this.logTurn(entry, turn, true);
        }
        await this.writeLines();
        await this.writePending();
    }

    /** Adds lines that make the stored version of `entry` into `turn`, except for its last parts if
     *  they may still change and `isFinished` isn't set. */
    private async logTurn(entry: Entry, turn: ChatTurn, isFinished: boolean): Promise<void> {
        const old = entry.turn;
        const { parts } = turn;
        const finished = isFinished ? parts.length : countFinishedParts(parts);
        entry.turn = { ...turn };
        if (!isSame(getFields(turn), getFields(old))) {
            await this.addTurnLine(entry);
        }
        if (parts.length < Math.max(entry.logged, old.parts.length)) {
            this.addLineAbout(entry, { length: entry.base + parts.length, n: entry.n });
            entry.logged = parts.length;
        }
        for (let i = 0; i < finished; i++) {
            if (i >= entry.settled || !isSame(old.parts[i], parts[i])) {
                await this.addPart(entry, i);
            }
        }
        entry.settled = finished;
        if (finished < parts.length) {
            this.unfinished = entry;
        } else if (this.unfinished === entry) {
            this.unfinished = undefined;
        }
    }

    private async addPart(entry: Entry, i: number): Promise<void> {
        const isNew = i >= entry.logged;
        if (isNew && entry.turn.parts[i].kind === 'compaction') {
            await this.writePiece();
            await this.writeLines();
            this.segment++;
            this.size = 0;
            this.piece = 0;
            await this.addTurnLine(entry, entry.base + i);
        }
        const part = await this.savePictures(entry.turn.parts[i]);
        const work: WorkRef[] = [];
        const outline = part.kind !== 'tool' && part.kind !== 'reasoning' ? part : mapStrings(part, (text, path) => {
            const bytes = encodeText(text);
            if (bytes.length <= MAX_INLINE_BYTES) {
                return text;
            }
            work.push([path, this.piece, this.work.length, text.length, bytes.length]);
            this.work += `${text}\n`;
            let end = HEAD_BYTES;
            while ((bytes[end] & 0xc0) === 0x80) {
                end--;
            }
            return decodeText(bytes.subarray(0, end));
        });
        this.addLineAbout(entry, { part: outline, n: entry.n, i: entry.base + i, ...work.length > 0 && { work } });
        entry.logged = Math.max(entry.logged, i + 1);
        if (this.work.length >= PIECE_CHARS) {
            await this.writePiece();
        }
    }

    /** Adds a line with the fields of the turn of `entry`. */
    private async addTurnLine(entry: Entry, from?: number): Promise<void> {
        this.addLineAbout(entry, { turn: await this.savePictures(getFields(entry.turn)), n: entry.n, from });
    }

    private addLineAbout(entry: Entry, line: LogLine): void {
        entry.end = { segment: this.segment, offset: this.addLine(line) };
    }

    /** Adds a line to the turns file (see `writeLines`), returning where it starts. */
    private addLine(line: LogLine): number {
        const offset = this.size;
        const bytes = encodeText(`${JSON.stringify(line)}\n`);
        this.lines.push(bytes);
        this.size += bytes.length;
        return offset;
    }

    private async writeLines(): Promise<void> {
        if (this.lines.length > 0) {
            await this.files.append(this.getPath('turns'), concatBytes(this.lines));
            this.lines = [];
        }
    }

    /** Compresses the busywork so far and appends it to the work file. */
    private async writePiece(): Promise<void> {
        if (this.work) {
            const bytes = await gzip(this.work);
            const start = await this.files.append(this.getPath('work'), bytes);
            const piece: Piece = [start, bytes.length, this.work.length, hashText(this.work)];
            this.getPieces()[this.piece] = { piece, offset: this.addLine({ piece, index: this.piece }) };
            this.work = '';
            this.piece++;
        }
    }

    private async writePending(): Promise<void> {
        const { segment, size, work, piece, unfinished } = this;
        if (!work && !unfinished) {
            await this.files.remove(`${this.folder}/pending.json`);
            return;
        }
        const pending: Pending = { segment, size, work, piece, ...unfinished && {
            n: unfinished.n,
            from: unfinished.base + unfinished.settled,
            parts: await this.savePictures(unfinished.turn.parts.slice(unfinished.settled)),
        } };
        await writeJsonFile(this.files, this.folder, 'pending.json', pending);
    }

    private async readSegment(segment: number): Promise<void> {
        this.segment = segment;
        const bytes = await this.files.read(this.getPath('turns')) ?? new Uint8Array();
        const damaged: number[] = [];
        let start = 0;
        for (let number = 1; start < bytes.length; number++) {
            const newline = bytes.indexOf(10, start);
            const end = newline < 0 ? bytes.length : newline;
            const line = tryParseJson(bytes.subarray(start, end));
            const isRead = isLogLine(line);
            if (isRead) {
                this.readLine(line, { segment, offset: start });
            }
            if (newline < 0) {
                if (!isRead) {
                    // The app crashed while it wrote the last line
                    this.cutSegments.add(segment);
                    await this.files.truncate(this.getPath('turns'), start);
                    break;
                }
                await this.files.append(this.getPath('turns'), encodeText('\n'));
            } else if (!isRead && decodeText(bytes.subarray(start, end)).trim()) {
                damaged.push(number);
            }
            start = end + 1;
        }
        this.size = start;
        if (damaged.length > 0) {
            const more = damaged.length > MAX_LISTED_LINES ? '…' : '';
            const lines = damaged.slice(0, MAX_LISTED_LINES).join(', ') + more;
            this.foundProblems.add(t("{n} line(s) of {file} can't be read: {lines}", {
                n: damaged.length, file: `turns.${segment}.jsonl`, lines,
            }));
        }
    }

    /** Applies `line` to the turns read so far. */
    private readLine(line: LogLine, position: Position): void {
        if ('piece' in line) {
            this.getPieces()[line.index] = { piece: line.piece, offset: position.offset };
            return;
        }
        const entry = this.findEntry(line, position);
        if (!entry) {
            return;
        }
        const { parts } = entry.turn;
        entry.end = position;
        if ('turn' in line) {
            entry.turn = { ...line.turn, parts };
        } else if ('length' in line) {
            entry.partsCut = position;
            entry.turn = { ...entry.turn, parts: parts.slice(0, Math.max(0, line.length - entry.base)) };
            entry.logged = entry.settled = entry.turn.parts.length;
            forgetWorkFrom(entry, entry.logged);
        } else {
            this.readPart(entry, line.i - entry.base, line.part, line.work);
        }
    }

    private readPart(entry: Entry, i: number, part: TurnPart, refs: WorkRef[] | undefined): void {
        const pieces = this.getPieces();
        for (const [, piece] of refs ?? []) {
            // So that the number isn't used again if the line about the piece is lost
            pieces.length = Math.max(pieces.length, piece + 1);
        }
        if (i >= 0) {
            const { parts } = entry.turn;
            entry.turn = { ...entry.turn, parts: [...padParts(parts, i), part, ...parts.slice(i + 1)] };
            entry.logged = entry.settled = entry.turn.parts.length;
            entry.work.delete(i);
            if (refs) {
                entry.work.set(i, { segment: this.segment, refs });
            }
        }
    }

    /** Finds the turn that `line` is about, or adds it. */
    private findEntry(line: Exclude<LogLine, { piece: Piece }>, position: Position): Entry | undefined {
        const { n } = line;
        const entry = this.entries.findLast(item => item.n === n);
        if (entry) {
            return entry;
        }
        if ('turn' in line && line.from !== undefined) {
            return this.addEntry(line.turn, n, line.from, position, false);
        }
        if (n < (this.entries[0]?.n ?? 0)) {
            // It changes a turn whose file was deleted
            return undefined;
        }
        // The line that starts the turn is damaged. A later one may have its fields
        const previous = this.entries.findLast(item => item.n < n)?.turn;
        const isReply = previous?.role === 'user' || ('part' in line && line.part.kind !== 'text');
        const turn: TurnFields = {
            id: `recovered-${n}`, role: isReply ? 'assistant' : 'user', createdAt: previous?.createdAt ?? 0,
        };
        return this.addEntry(turn, n, 0, position, false);
    }

    private async readPending(pending: Pending): Promise<void> {
        const isCurrent = pending.segment === this.segment && pending.size === this.size;
        const pieces = this.getPieces();
        if (pending.segment === this.segment && !pieces[pending.piece]) {
            this.work = pending.work;
            this.piece = pending.piece;
        }
        const entry = this.entries.find(item => item.n === pending.n);
        if (entry && pending.from !== undefined && pending.parts
            && (!entry.partsCut || isBefore(entry.partsCut, { segment: pending.segment, offset: pending.size }))) {
            const from = Math.max(isCurrent ? 0 : entry.logged, pending.from - entry.base);
            const parts = [
                ...padParts(entry.turn.parts, from), ...pending.parts.slice(from + entry.base - pending.from),
            ];
            entry.turn = { ...entry.turn, parts };
            forgetWorkFrom(entry, from);
            entry.logged = Math.max(entry.logged, Math.min(from, parts.length));
            entry.settled = Math.min(from, parts.length);
            this.unfinished = parts.length > entry.settled ? entry : undefined;
        }
        if (!isCurrent) {
            // Lines added since may refer to later busywork, which was lost and mustn't be confused
            // with what is added from now on
            await this.writePiece();
            await this.writeLines();
            this.piece = Math.max(this.piece, pieces.length);
        }
    }

    /** Loads the long strings and the pictures of `entries`, if they aren't loaded yet. */
    private async complete(entries: readonly Entry[]): Promise<void> {
        const pieces = new Map<string, Promise<string | undefined>>();
        for (const entry of entries) {
            if (entry.isComplete) {
                continue;
            }
            const parts = [...entry.turn.parts];
            for (const [i, { segment, refs }] of entry.work) {
                const texts = new Map<string, string | number>();
                for (const [path, piece, start, length, bytes] of refs) {
                    const key = `${segment}/${piece}`;
                    pieces.set(key, pieces.get(key) ?? this.readPiece(segment, piece));
                    const text = (await pieces.get(key))?.slice(start, start + length);
                    texts.set(path.join('\n'), text?.length === length ? text : bytes);
                }
                parts[i] = restoreStrings(parts[i], texts);
            }
            const turn = await loadPictures(this.files, this.pictureFolder, { ...entry.turn, parts });
            entry.turn = dropLostPictures(turn);
            entry.work.clear();
            entry.isComplete = true;
        }
    }

    /** Reads a piece of a work file, unless it was deleted. */
    private async readPiece(segment: number, index: number): Promise<string | undefined> {
        const pieces = this.pieces.get(segment) ?? [];
        if (!pieces[index]) {
            return segment === this.segment && index === this.piece ? this.work : undefined;
        }
        const [offset, bytes, chars, hash] = pieces[index].piece;
        const data = await this.files.read(this.getPath('work', segment), offset, offset + bytes);
        const text = data?.length === bytes ? await gunzip(data).catch(() => undefined) : undefined;
        if (text?.length === chars && hashText(text) === hash) {
            return text;
        }
        // If the file was deleted and then written again, a later piece took the place of this one
        if (data && !pieces.some((item, i) => i > index && item.piece[0] <= offset)) {
            this.foundProblems.add(t("Part of {file} can't be read", { file: `work.${segment}.gz` }));
        }
        return undefined;
    }

    private addEntry(turn: TurnFields, n: number, base: number, start: Position, isComplete: boolean): Entry {
        const entry: Entry = {
            turn: { ...turn, parts: [] }, n, base, logged: 0, settled: 0, start, end: start, isComplete,
            work: new Map(),
        };
        this.entries.splice(this.entries.findLastIndex(item => item.n < n) + 1, 0, entry);
        return entry;
    }

    private savePictures<T>(value: T): Promise<T> {
        return savePictures(this.files, this.pictureFolder, value);
    }

    private get pictureFolder(): string {
        return `${this.folder}/pictures`;
    }

    private getPieces() {
        const pieces = this.pieces.get(this.segment) ?? [];
        this.pieces.set(this.segment, pieces);
        return pieces;
    }

    private getPath(kind: 'turns' | 'work', segment = this.segment): string {
        return `${this.folder}/${kind}.${segment}.${kind === 'turns' ? 'jsonl' : 'gz'}`;
    }
}

function isPending(value: unknown): value is Pending {
    return isRecord(value) && isIndex(value.segment) && isSize(value.size) && isIndex(value.piece)
        && typeof value.work === 'string' && isOptionalIndex(value.n) && isOptionalIndex(value.from)
        && (value.parts === undefined || (Array.isArray(value.parts) && value.parts.every(isTurnPart)));
}

function isBefore(a: Position, b: Position): boolean {
    return a.segment < b.segment || (a.segment === b.segment && a.offset < b.offset);
}

/** Gets the first `length` of `parts`, with substitutes for those that are missing. */
function padParts(parts: readonly TurnPart[], length: number): TurnPart[] {
    return Array.from({ length }, (_, i) => parts[i] ?? LOST_PART);
}

/** Discards busywork references for parts replaced or removed while replaying the log. */
function forgetWorkFrom(entry: Entry, from: number): void {
    for (const i of entry.work.keys()) {
        if (i >= from) {
            entry.work.delete(i);
        }
    }
}

/** Counts the parts of a turn in progress before the first that may still change: a tool call or
 *  compaction that is running, or the last text. */
function countFinishedParts(parts: readonly TurnPart[]): number {
    const index = parts.findIndex((part, i) => (part.kind === 'tool'
        ? part.call.running
        : part.kind === 'compaction' ? part.running : (part.kind === 'text' || part.kind === 'reasoning') && i === parts.length - 1));
    return index < 0 ? parts.length : index;
}

/** Whether two values would be stored the same way. */
function isSame(a: unknown, b: unknown): boolean {
    return a === b || JSON.stringify(a) === JSON.stringify(b);
}

function getFields({ parts: _parts, ...fields }: ChatTurn): TurnFields {
    return fields;
}

/** Copies `part` with the strings at the paths in `texts` (joined by newlines), or with a remark of
 *  how much is lost where `texts` has a number of bytes instead. */
function restoreStrings(part: TurnPart, texts: ReadonlyMap<string, string | number>): TurnPart {
    let note: string | undefined;
    const restored = mapStrings(part, (head, path) => {
        const text = texts.get(path.join('\n')) ?? head;
        if (typeof text === 'string') {
            return text;
        }
        const lost = text - encodeText(head).length;
        if (path.join() === 'call,result,text') {
            note = `${formatSize(lost)} that the tool originally returned was deleted from your context.`;
            return head;
        }
        return `${head}…\n✂ ${formatSize(lost)} was deleted from your context.`;
    });
    return note ? addResultNote(restored, note) : restored;
}

/** Copies `turn` without the pictures whose files were deleted, telling the agent about those that
 *  a tool returned. */
function dropLostPictures(turn: ChatTurn): ChatTurn {
    const isKept = (picture: ImageAttachment) => !isLostPicture(picture.url);
    const parts = turn.parts.map(part => {
        const result = part.kind === 'tool' ? part.call.result : undefined;
        const pictures = result?.pictures?.filter(isKept);
        const lost = (result?.pictures?.length ?? 0) - (pictures?.length ?? 0);
        return part.kind === 'tool' && result && lost > 0
            ? addResultNote({ ...part, call: { ...part.call, result: { ...result, pictures } } },
                `${lost} picture(s) that the tool originally returned were deleted from your context.`)
            : part;
    });
    return { ...turn, parts, ...turn.pictures && { pictures: turn.pictures.filter(isKept) } };
}

function addResultNote(part: TurnPart, note: string): TurnPart {
    const result = part.kind === 'tool' ? part.call.result : undefined;
    const notes = [result?.note, note].filter(Boolean).join(' ');
    return part.kind === 'tool' && result
        ? { ...part, call: { ...part.call, result: { ...result, note: notes } } }
        : part;
}
