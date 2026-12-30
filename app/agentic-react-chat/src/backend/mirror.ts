import { readFileSync } from 'node:fs';
import path from 'node:path';

import { getMirrorSetting } from '../core/backend-protocol.js';
import type { LocalEngine } from '../core/LocalEngine.js';
import { isEmptyThread } from '../core/ThreadCatalog.js';
import { makeId } from '../core/turn-recording.js';
import { formatFolder, parseFolder } from '../folder-ref.js';
import type { RpcMethods } from '../rpc.js';
import { hashText } from '../store/encoding.js';
import { makeDiskFiles } from '../store/file-store.js';
import { t } from '../translation.js';
import type { ChatTurn, ThreadAnnotations, ThreadMeta } from '../types.js';
import type { Machines } from './machines.js';

// Mirroring keeps copies of this machine's conversations on others. Any copy can be continued:
// if only one changed since the machines last agreed, the other takes over the changes; if both did,
// the other machine's becomes a conversation of its own. Deleting a copy doesn't delete the others.

/** How soon after a change a conversation is copied. */
const DELAY_MS = 2000;
/** How often all conversations are compared, in case a machine wasn't connected. */
const FULL_SYNC_MS = 5 * 60_000;
const CHANGED = 'The conversation changed while it was copied.';

/** Options for `makeMirror`. */
export interface MirrorOptions {
    engine: LocalEngine;
    machines: Machines;
    ownName: string;
    /** JSON file that keeps what the machines last agreed on. */
    file: string;
}

/** Copies this machine's conversations to others, and takes copies from them. */
export interface Mirror {
    /** What other machines call (`Machines.call`). */
    methods: RpcMethods;
    /** Compares all conversations with those of the machines that mirror them. */
    syncAll(): Promise<void>;
    close(): void;
}

/** The state of a conversation, or the parts of it that another machine lacks. */
interface Copy {
    /** Its shared metadata, whose folders all name their machine. */
    meta: ThreadMeta;
    /** The hashes of all turns, in order. */
    hashes: string[];
    turns: ChatTurn[];
    annotations: ThreadAnnotations;
}

export function makeMirror({ engine, machines, ownName, file }: MirrorOptions): Mirror {
    const { catalog } = engine;
    const files = makeDiskFiles(path.dirname(file));
    /** The version of each conversation when it was last the same on a machine, by machine. */
    const agreed = load(file);
    const timers = new Map<string, ReturnType<typeof setTimeout>>();
    /** The current versions, as far as they are known: getting one takes reading the conversation. */
    const versions = new Map<string, string>();
    /** Tells whether something changed while a version was found. */
    let changeCount = 0;
    /** The latest work, so that everything happens in turn. */
    let work = Promise.resolve();
    let saving = Promise.resolve();
    const unsubscribe = engine.subscribe(event => {
        if ('threadId' in event) {
            versions.delete(event.threadId);
            changeCount++;
        }
        if (event.kind === 'thread' || event.kind === 'annotations' || (event.kind === 'activity' && !event.activity)) {
            syncSoon(event.threadId);
        } else if (event.kind === 'setting' && listMachines().some(name => getMirrorSetting(name) === event.key)) {
            void syncAll();
        }
    });
    const fullTimer = setInterval(() => void syncAll(), FULL_SYNC_MS);
    fullTimer.unref();
    const methods: RpcMethods = {
        'mirror.getVersions': async (ids: readonly string[]) => {
            await engine.loadThreads();
            const found: Record<string, string> = {};
            for (const id of ids) {
                const meta = catalog.getMeta(id);
                if (meta) {
                    found[id] = await getVersion(meta);
                }
            }
            return found;
        },
        'mirror.getHashes': async (id: string) => (await loadTurns(id)).map(hashTurn),
        'mirror.read': readCopy,
        'mirror.store': storeCopy,
    };
    return {
        methods,
        syncAll,
        close() {
            unsubscribe();
            clearInterval(fullTimer);
            for (const timer of timers.values()) {
                clearTimeout(timer);
            }
        },
    };

    function saveAgreement(): Promise<void> {
        const write = saving.then(() => files.write(
            path.basename(file), new TextEncoder().encode(JSON.stringify(agreed)),
        ));
        saving = write.catch(() => undefined);
        return write;
    }

    function listMachines(): string[] {
        return machines.list().map(machine => machine.name)
            .filter(name => engine.settings.get(getMirrorSetting(name), false));
    }

    function syncSoon(id: string): void {
        clearTimeout(timers.get(id));
        if (listMachines().length > 0) {
            timers.set(id, setTimeout(() => {
                timers.delete(id);
                void sync([id]);
            }, DELAY_MS));
        }
    }

    async function syncAll(): Promise<void> {
        if (listMachines().length > 0) {
            await engine.loadThreads();
            // Subagents' conversations are stored under their parents', so those come first
            const metas = [...catalog.allMetas].sort((a, b) => Number(!!a.parentId) - Number(!!b.parentId));
            await sync(metas.map(meta => meta.id));
        }
    }

    function sync(ids: readonly string[]): Promise<void> {
        work = work.then(async () => {
            for (const machine of listMachines()) {
                try {
                    const theirs = await machines.call<Record<string, string>>(machine, 'mirror.getVersions', [ids]);
                    for (const id of ids) {
                        await syncWith(machine, id, theirs[id]);
                    }
                } catch (error) {
                    // Later changes and `syncAll` try again
                    console.warn(`Conversations weren't mirrored to ${machine}.`, error);
                }
            }
            await saveAgreement();
        }).catch(error => console.warn('Mirroring failed.', error));
        return work;
    }

    async function syncWith(machine: string, id: string, theirs: string | undefined): Promise<void> {
        const meta = catalog.getMeta(id);
        if (!meta || isEmptyThread(meta) || isBusy(id)) {
            return;
        }
        const own = await getVersion(meta);
        const lastVersions = agreed[machine] ??= {};
        const last = lastVersions[id];
        if (own !== theirs && own === last) {
            // If theirs is gone, the user deleted it
            if (theirs !== undefined) {
                const known = (await loadTurns(id)).map(hashTurn);
                const copy = await machines.call<Copy>(machine, 'mirror.read', [id, known]);
                lastVersions[id] = await storeCopy(copy, own, machine);
            }
        } else if (own !== theirs) {
            const known = theirs === undefined ? [] : await machines.call<string[]>(machine, 'mirror.getHashes', [id]);
            const copy = await readCopy(id, known);
            lastVersions[id] = await machines.call<string>(machine, 'mirror.store', [copy, last, ownName]);
        } else {
            lastVersions[id] = own;
        }
    }

    /** Gets a conversation, with only those turns whose hashes aren't in `known`. */
    async function readCopy(id: string, known: readonly string[]): Promise<Copy> {
        checkIdle(id);
        const meta = catalog.getMeta(id);
        if (!meta) {
            throw new Error(`There is no conversation ${id}.`);
        }
        const turns = await loadTurns(id);
        const hashes = turns.map(hashTurn);
        const annotations = await loadSharedAnnotations(id);
        if (catalog.getMeta(id) !== meta) {
            throw new Error(CHANGED);
        }
        return {
            meta: getShared(meta), hashes, turns: turns.filter((_, i) => !known.includes(hashes[i])), annotations,
        };
    }

    /** Stores a copy made on the machine `from` in place of this one's, which becomes another
     *  conversation unless its version is `last`. Returns the version. If this is cut short, nothing is
     *  lost: `from` still has all of the copy, and doesn't count it as agreed on. */
    function storeCopy(copy: Copy, last: string | undefined, from: string): Promise<string> {
        const parentId = catalog.getMeta(copy.meta.id)?.parentId ?? copy.meta.parentId;
        return engine.getConversation(parentId ?? copy.meta.id).hold(() => storeCopyCore(copy, last, from));
    }

    async function storeCopyCore(copy: Copy, last: string | undefined, from: string): Promise<string> {
        const { id } = copy.meta;
        const { store } = catalog;
        const own = catalog.getMeta(id);
        const ownTurns = own ? await loadTurns(id) : [];
        const known = new Map([...ownTurns, ...copy.turns].map(turn => [hashTurn(turn), turn]));
        const turns = copy.hashes.map(hash => known.get(hash));
        if (!turns.every(turn => turn !== undefined)) {
            throw new Error(CHANGED);
        }
        const version = getCopyVersion(copy);
        const ownVersion = own && await getVersion(own);
        if (own && ownVersion !== last && ownVersion !== version) {
            await splitOff(own, ownTurns, turns, from);
        }
        const firstChange = ownTurns.findIndex((turn, i) => turn.id !== turns[i]?.id);
        if (!own) {
            await store.saveThreadMeta(getLocal(copy.meta));
        }
        if (firstChange >= 0) {
            const turnId = ownTurns[firstChange].id;
            await store.truncateFrom(id, turnId);
            engine.emit({ kind: 'turnsRemoved', threadId: id, turnId });
        }
        const kept = new Set((firstChange < 0 ? ownTurns : ownTurns.slice(0, firstChange)).map(hashTurn));
        const changed = turns.filter(turn => !kept.has(hashTurn(turn)));
        await store.saveTurns(id, changed);
        const { draft } = await store.loadAnnotations(id);
        await engine.saveAnnotations(id, { ...copy.annotations, draft }, methods);
        // The local fields may have changed meanwhile, e.g. as the user sent a message
        const current = catalog.getMeta(id);
        const local = Object.fromEntries(LOCAL_FIELDS.map(key => [key, current?.[key]]));
        await catalog.add({ ...local, ...getLocal(copy.meta) });
        for (const turn of changed) {
            engine.emit({ kind: 'turn', threadId: id, turn });
        }
        (agreed[from] ??= {})[id] = version;
        await saveAgreement();
        return version;
    }

    /** Copies this machine's version of a conversation to a new one, with a note that tells why. */
    async function splitOff(
        meta: ThreadMeta, turns: readonly ChatTurn[], others: readonly ChatTurn[], from: string,
    ): Promise<void> {
        const id = makeId('thr');
        const sharedCount = turns.findIndex((turn, i) => turn.id !== others[i]?.id);
        const note: ChatTurn = {
            id: makeId('turn'),
            role: 'user',
            sender: 'harness',
            parts: [{ kind: 'text', text: t('This conversation was continued on {own} and {other} separately. This is '
                + 'the version of {own}, which differs after turn {count}; the other one is a separate conversation.',
            { own: ownName, other: from, count: sharedCount < 0 ? turns.length : sharedCount }) }],
            createdAt: Date.now(),
        };
        const title = t('{title} (from {machine})', { title: meta.title, machine: ownName });
        const split: ThreadMeta = { ...meta, id, title, titleManual: true, turnCount: turns.length + 1 };
        await catalog.store.saveThreadMeta(split);
        await catalog.store.saveTurns(id, [...turns, note]);
        await catalog.store.saveAnnotations(id, await catalog.store.loadAnnotations(meta.id));
        await catalog.add(split);
    }

    function loadTurns(id: string): Promise<ChatTurn[]> {
        return catalog.store.loadAllTurns(id);
    }

    function checkIdle(id: string): void {
        if (isBusy(id)) {
            throw new Error('The agent is running in this conversation.');
        }
    }

    function isBusy(id: string): boolean {
        const parentId = catalog.getMeta(id)?.parentId;
        return !!engine.getActivity(parentId ?? id)?.isBusy;
    }

    async function getVersion(meta: ThreadMeta): Promise<string> {
        const known = versions.get(meta.id);
        if (known !== undefined) {
            return known;
        }
        const count = changeCount;
        const version = getCopyVersion({
            meta: getShared(meta), hashes: (await loadTurns(meta.id)).map(hashTurn),
            annotations: await loadSharedAnnotations(meta.id), turns: [],
        });
        // During a run, turns are stored a while after their events
        if (changeCount === count && !isBusy(meta.id)) {
            versions.set(meta.id, version);
        }
        return version;
    }

    async function loadSharedAnnotations(id: string): Promise<ThreadAnnotations> {
        const { draft: _draft, ...shared } = await catalog.store.loadAnnotations(id);
        return shared;
    }

    /** Gets the shared metadata, with this machine's name on its folders. */
    function getShared(meta: ThreadMeta): ThreadMeta {
        return mapFolders(pickShared(meta), folder => ({ ...folder, machine: folder.machine ?? ownName }));
    }

    /** Reverses `getShared` for a copy from another machine. */
    function getLocal(meta: ThreadMeta): ThreadMeta {
        return mapFolders(meta, ({ path: folder, machine }) => (
            { path: folder, machine: machine === ownName ? undefined : machine }
        ));
    }
}

/** Metadata that belongs to each machine, or that each finds out by itself. */
const LOCAL_FIELDS = [
    'sessions', 'followups', 'running', 'unread', 'draftPreview', 'snoozedUntil', 'lastKnownBranch', 'usedFolders',
] as const;

/** Leaves out what belongs to each machine, or that each finds out by itself. */
function pickShared(meta: ThreadMeta): ThreadMeta {
    const shared = { ...meta };
    for (const key of LOCAL_FIELDS) {
        delete shared[key];
    }
    return shared;
}

function mapFolders(meta: ThreadMeta, change: (folder: ReturnType<typeof parseFolder>) => typeof folder): ThreadMeta {
    const changeName = (folder: string) => formatFolder(change(parseFolder(folder)));
    return {
        ...meta,
        ...meta.workingFolder && { workingFolder: changeName(meta.workingFolder) },
        ...meta.openFolders && {
            openFolders: meta.openFolders.map(({ folder, name }) => ({ folder: changeName(folder), name })),
        },
    };
}

function getCopyVersion(copy: Copy): string {
    const fields = Object.entries(copy.meta).filter(([, value]) => value !== undefined);
    return hashText(JSON.stringify([fields.sort(([a], [b]) => (a < b ? -1 : 1)), copy.hashes, copy.annotations]));
}

function hashTurn(turn: ChatTurn): string {
    return hashText(JSON.stringify(turn));
}

function load(file: string): Record<string, Record<string, string>> {
    try {
        return JSON.parse(readFileSync(file, 'utf8')) as Record<string, Record<string, string>>;
    } catch {
        // Then changed copies count as changed on both sides
        return {};
    }
}
