import { makeReactiveState } from '../reactivity.js';
import { makeMemoryStore, makeUnlistedOverlay } from '../store/memory-store.js';
import type { SettingsStore } from '../store/settings-store.js';
import { sortAndFilterThreads } from '../store/thread-data.js';
import type { ThreadMeta, ThreadSearchHit, ThreadStore, WorkspaceTools } from '../types.js';
import { findFolderIconUrl } from './folder-icon.js';

/** The type of conversations whose meta has no `type`: a chat with the agent. */
export const DEFAULT_THREAD_TYPE = 'chat';

/** Fields to change in a `ThreadMeta`, or a function of it that gets them (`undefined` changes
 *  nothing). */
export type ThreadMetaChange =
    | Partial<Omit<ThreadMeta, 'id'>>
    | ((meta: ThreadMeta) => Partial<Omit<ThreadMeta, 'id'>> | undefined);

/** The stored conversations' metadata: the list of conversations (without subagents'), search,
 *  and changes to metadata. Changes to one conversation's metadata are written in order, and
 *  `getMeta` sees each change as soon as it is written. */
export class ThreadCatalog {
    /** The store, in which conversations opened with `addUnlisted`, and new ones that are still empty,
     *  stay in memory. */
    readonly store: ThreadStore;
    /** Called with metadata that was added or changed, except of conversations only kept in memory. */
    onChange: ((meta: ThreadMeta) => void) | undefined;
    private readonly memory = makeMemoryStore();
    protected readonly state = makeReactiveState({
        /** The listed conversations, including empty ones. */
        stored: [] as readonly ThreadMeta[],
        threads: [] as readonly ThreadMeta[],
        metas: {} as Readonly<Record<string, ThreadMeta>>,
        searchQuery: '',
        searchHits: [] as readonly ThreadSearchHit[],
        folderIcons: {} as Readonly<Record<string, string>>,
    });
    /** The conversations kept in memory. */
    private readonly unlistedIds = new Set<string>();
    /** Those of `unlistedIds` that will be stored once they aren't empty. */
    private readonly newIds = new Set<string>();
    /** New conversations being stored, which the store may not list yet. */
    private readonly startedIds = new Set<string>();
    private readonly writes = new Map<string, Promise<void>>();
    /** Conversations being deleted, which `refresh` leaves out. */
    private readonly deletingIds = new Set<string>();
    /** The number of `patch`es of each conversation that haven't been written yet. */
    private readonly pendingPatches = new Map<string, number>();
    /** Folders whose icons were looked for. */
    private readonly iconLookups = new Set<string>();

    constructor(
        protected readonly permanentStore: ThreadStore,
        protected readonly settings: SettingsStore,
        protected readonly workspace?: WorkspaceTools,
    ) {
        this.store = makeUnlistedOverlay(permanentStore, this.unlistedIds, this.memory);
    }

    /** The listed conversations, without subagents' (see `getSubagents`) and empty chats
     *  (`isEmptyThread`), in the store's order. A new chat joins the list once its prompt is
     *  started, and leaves it if the prompt is cleared before anything is sent. */
    get threads(): readonly ThreadMeta[] {
        return this.state.threads;
    }

    get searchQuery(): string {
        return this.state.searchQuery;
    }

    /** Conversations matching `searchQuery`, most relevant first. */
    get searchHits(): readonly ThreadSearchHit[] {
        return this.state.searchHits;
    }

    /** Whether `threads` and `searchHits` include archived conversations. */
    get showArchived(): boolean {
        return this.settings.get('showArchived', false);
    }

    /** The metadata of all known conversations, including subagents' and unlisted ones. */
    get allMetas(): readonly ThreadMeta[] {
        return Object.values(this.state.metas);
    }

    /** Gets the metadata of a known conversation: a listed one, a subagent's, or one loaded by
     *  `fetchMeta`. */
    getMeta(id: string): ThreadMeta | undefined {
        return this.state.metas[id];
    }

    /** Gets the metadata of conversation `id` from the store. */
    async fetchMeta(id: string): Promise<ThreadMeta | undefined> {
        const meta = await this.store.getThreadMeta(id);
        if (meta) {
            this.remember(meta);
        }
        return meta;
    }

    /** Whether conversation `id` was added with `addUnlisted`. */
    isUnlisted(id: string): boolean {
        return this.unlistedIds.has(id) && !this.newIds.has(id);
    }

    /** Gets the subagents' conversations of `parentId`, oldest first. */
    getSubagents(parentId: string): readonly ThreadMeta[] {
        return Object.values(this.state.metas)
            .filter(meta => meta.parentId === parentId)
            .sort((a, b) => a.createdAt - b.createdAt);
    }

    /** Lists the stored conversations again. */
    async refresh(): Promise<void> {
        const stored = await this.store.listThreads({ includeArchived: this.showArchived });
        const missing = [...this.startedIds].filter(id => !stored.some(meta => meta.id === id));
        const listed = sortAndFilterThreads([...stored, ...missing.flatMap(id => this.state.metas[id] ?? [])], true);
        const threads = listed.filter(meta => !this.deletingIds.has(meta.id)).map(meta => {
            // Metadata in memory is newer than the store's while changes to it are unwritten, and a
            // subagent's always is (it is written when its run ends)
            const known = this.state.metas[meta.id];
            return known && (this.pendingPatches.has(meta.id) || meta.parentId !== undefined) ? known : meta;
        });
        const metas = { ...this.state.metas };
        for (const meta of threads) {
            metas[meta.id] = meta;
        }
        this.state.metas = metas;
        this.setStored(threads.filter(thread => thread.parentId === undefined));
    }

    /** Adds a new conversation. While it is empty (`isEmptyThread`), it is only kept in memory, so
     *  that nothing is left of one that isn't used, e.g. when its browser tab is closed. */
    async create(meta: ThreadMeta): Promise<void> {
        this.unlistedIds.add(meta.id);
        this.newIds.add(meta.id);
        this.remember(meta);
        await this.memory.saveThreadMeta(meta);
        await this.storeIfStarted(meta.id);
    }

    /** Adds a conversation, e.g. one that a viewer elsewhere made, and saves it. */
    async add(meta: ThreadMeta): Promise<void> {
        this.remember(meta);
        await this.enqueueWrite(meta.id, () => this.store.saveThreadMeta(meta));
        await this.refresh();
    }

    /** Keeps conversation `meta` in memory and out of `threads`, e.g. a settings page. */
    async addUnlisted(meta: ThreadMeta): Promise<void> {
        this.unlistedIds.add(meta.id);
        this.remember(meta);
        await this.enqueueWrite(meta.id, () => this.store.saveThreadMeta(meta));
    }

    /** Changes the metadata of conversation `id` after its earlier changes, then lists the
     *  conversations again; returns whether it changed. */
    async update(id: string, change: ThreadMetaChange): Promise<boolean> {
        const isChanged = await this.patch(id, change);
        if (isChanged) {
            await this.refresh();
        }
        return isChanged;
    }

    /** Like `update`, but without listing the conversations again, for changes that don't affect
     *  their order, e.g. a draft's preview. */
    async patch(id: string, change: ThreadMetaChange): Promise<boolean> {
        // Changes apply in memory at once, so that `getMeta` never goes back to an earlier state
        const local = this.state.metas[id];
        const localChanges = local && resolveChange(local, change);
        if (local && localChanges) {
            this.remember({ ...local, ...localChanges });
            void this.storeIfStarted(id).catch(() => undefined);
        }
        let isChanged = false;
        this.pendingPatches.set(id, (this.pendingPatches.get(id) ?? 0) + 1);
        try {
            await this.enqueueWrite(id, async () => {
                // A deleted conversation is forgotten at once, so it mustn't come back here
                const meta = this.deletingIds.has(id) ? undefined : await this.store.getThreadMeta(id);
                const changes = meta && resolveChange(meta, change);
                if (meta && changes) {
                    const next = { ...meta, ...changes };
                    await this.store.saveThreadMeta(next);
                    isChanged = true;
                    if (this.pendingPatches.get(id) === 1 && !this.deletingIds.has(id)) {
                        this.remember(next);
                    }
                }
            });
        } finally {
            const pending = (this.pendingPatches.get(id) ?? 1) - 1;
            if (pending > 0) {
                this.pendingPatches.set(id, pending);
            } else {
                this.pendingPatches.delete(id);
            }
        }
        return isChanged;
    }

    /** Sets a subagent's metadata at once and saves it after the conversation's earlier writes. */
    setSubagentMeta(meta: ThreadMeta): void {
        this.remember(meta);
        void this.enqueueWrite(meta.id, () => this.store.saveThreadMeta(meta)).catch(() => undefined);
    }

    /** Runs `write` after the earlier writes of conversation `id`, so that they don't interleave. */
    async enqueueWrite(id: string, write: () => Promise<void>): Promise<void> {
        const previous = this.writes.get(id);
        const current = previous ? previous.catch(() => undefined).then(write) : write();
        this.writes.set(id, current);
        try {
            await current;
        } finally {
            if (this.writes.get(id) === current) {
                this.writes.delete(id);
            }
        }
    }

    /** Waits for the writes of conversation `id` (all conversations if `undefined`). */
    async settleWrites(id?: string): Promise<void> {
        await Promise.allSettled(id === undefined ? [...this.writes.values()] : [this.writes.get(id)]);
    }

    /** Deletes conversation `id` and its subagents' conversations. */
    async delete(id: string): Promise<void> {
        // Gone from memory at once, so that nothing selects or changes it while it is deleted
        const subagents = this.getSubagents(id);
        const ids = [id, ...subagents.map(meta => meta.id)];
        const metas = { ...this.state.metas };
        for (const gone of ids) {
            delete metas[gone];
            this.deletingIds.add(gone);
        }
        this.state.metas = metas;
        this.setStored(this.state.stored.filter(thread => thread.id !== id));
        try {
            await this.settleWrites(id);
            await this.store.deleteThread(id);
            for (const subagent of subagents) {
                await this.enqueueWrite(subagent.id, () => this.store.deleteThread(subagent.id));
            }
        } finally {
            for (const gone of ids) {
                this.deletingIds.delete(gone);
            }
            this.unlistedIds.delete(id);
            this.newIds.delete(id);
        }
        await this.refresh();
    }

    async rename(id: string, title: string): Promise<void> {
        const trimmed = title.trim();
        if (trimmed) {
            await this.update(id, { title: trimmed, titleManual: true });
        }
    }

    async setSettled(id: string, settled: boolean): Promise<void> {
        await this.update(id, { settled });
    }

    async setArchived(id: string, archived: boolean): Promise<void> {
        await this.update(id, { archived });
    }

    /** Searches the stored conversations and updates `searchHits`. */
    async setSearchQuery(query: string): Promise<void> {
        this.state.searchQuery = query;
        await this.search();
    }

    /** Sets whether `threads` and `searchHits` include archived conversations. */
    async setShowArchived(show: boolean): Promise<void> {
        this.settings.set('showArchived', show);
        await this.refresh();
        await this.search();
    }

    /** Asks the workspace for the git branch of the working folder of conversation `id`, and keeps
     *  it in the conversation's `lastKnownBranch`. Does nothing if the workspace can't tell. */
    async refreshBranch(id: string): Promise<void> {
        const meta = this.getMeta(id);
        const getBranch = this.workspace?.getBranch?.bind(this.workspace);
        if (meta && getBranch) {
            try {
                const folder = meta.workingFolder;
                const branch = await getBranch(folder);
                await this.update(id, current => (
                    current.workingFolder === folder && current.lastKnownBranch !== branch
                        ? { lastKnownBranch: branch } : undefined
                ));
            } catch {
                // The branch is a nicety, e.g. for a tooltip, so failures to find it are ignored
            }
        }
    }

    /** Gets the URL of the icon of working folder `folder` (its favicon, as a data URL), or
     *  `undefined` if it has none or none is known yet. The first call for a folder looks for one. */
    getFolderIconUrl(folder: string): string | undefined {
        const workspace = this.workspace;
        if (!this.iconLookups.has(folder) && workspace?.mode === 'folder') {
            this.iconLookups.add(folder);
            // Later, as this may be called while rendering
            void Promise.resolve().then(() => findFolderIconUrl(workspace, folder)).then(url => {
                if (url) {
                    this.state.folderIcons = { ...this.state.folderIcons, [folder]: url };
                }
            }, () => {
                // The icon is a nicety, so failures to find it are ignored
            });
        }
        return this.state.folderIcons[folder];
    }

    /** Lists distinct folders from the current and earlier turns of all stored conversations,
     *  plus `extra`. */
    async listWorkingFolders(extra: readonly (string | undefined)[] = []): Promise<string[]> {
        const threads = await this.store.listThreads({ includeArchived: true });
        const folders = new Set(extra);
        for (const thread of threads) {
            folders.add(thread.workingFolder);
            for (const folder of thread.usedFolders ?? []) {
                folders.add(folder);
            }
            if (!thread.usedFolders) {
                for (const turn of await this.store.loadAllTurns(thread.id)) {
                    folders.add(turn.workingFolder);
                }
            }
        }
        return [...folders].filter((folder): folder is string => Boolean(folder));
    }

    /** Whether conversation `id` is only kept in memory. */
    protected isInMemory(id: string): boolean {
        return this.unlistedIds.has(id);
    }

    /** Removes conversation `id` from memory. */
    protected forget(id: string): void {
        const { [id]: _meta, ...metas } = this.state.metas;
        this.state.metas = metas;
    }

    /** Stores the conversation `id` if it is new, even if it is still empty. */
    async storeNow(id: string): Promise<void> {
        await this.storeIfStarted(id, true);
    }

    /** Moves the new conversation `id` from memory to the store unless it is still empty. */
    private async storeIfStarted(id: string, isStarted = false): Promise<void> {
        const meta = this.state.metas[id];
        if (!meta || !this.newIds.has(id) || (isEmptyThread(meta) && !isStarted)) {
            // It may be on its way to the store
            await this.settleWrites(id);
            return;
        }
        this.startedIds.add(id);
        this.newIds.delete(id);
        this.unlistedIds.delete(id);
        this.setStored(sortAndFilterThreads([...this.state.stored, meta], true));
        this.onChange?.(meta);
        try {
            await Promise.all([
                this.enqueueWrite(id, () => this.permanentStore.saveThreadMeta(meta)),
                this.enqueueWrite(getAnnotationsKey(id), async () => {
                    await this.permanentStore.saveAnnotations(id, await this.memory.loadAnnotations(id));
                }),
            ]);
            await this.refresh();
        } finally {
            this.startedIds.delete(id);
        }
    }

    protected remember(meta: ThreadMeta): void {
        this.state.metas = { ...this.state.metas, [meta.id]: meta };
        if (this.state.stored.some(thread => thread.id === meta.id)) {
            this.setStored(this.state.stored.map(thread => (thread.id === meta.id ? meta : thread)));
        }
        if (!this.unlistedIds.has(meta.id)) {
            this.onChange?.(meta);
        }
    }

    protected setStored(stored: readonly ThreadMeta[]): void {
        this.state.stored = stored;
        this.state.threads = stored.filter(meta => !isEmptyThread(meta));
    }

    private async search(): Promise<void> {
        const query = this.state.searchQuery;
        const show = this.showArchived;
        const hits = query.trim() ? await this.store.searchThreads(query, { includeArchived: show }) : [];
        if (this.state.searchQuery === query && this.showArchived === show) {
            this.state.searchHits = hits;
        }
    }
}

/** Gets the key under which the writes of a conversation's annotations are ordered (see
 *  `ThreadCatalog.enqueueWrite`). */
export function getAnnotationsKey(threadId: string): string {
    return `annotations:${threadId}`;
}

/** Whether conversation `meta` is a chat that has nothing yet (no turns, unsent prompt, follow-ups
 *  or run) and that the user didn't archive. */
export function isEmptyThread(meta: ThreadMeta): boolean {
    return meta.turnCount === 0 && !meta.draftPreview && !meta.followups?.length && !meta.running && !meta.archived
        && (meta.type ?? DEFAULT_THREAD_TYPE) === DEFAULT_THREAD_TYPE && meta.parentId === undefined;
}

function resolveChange(meta: ThreadMeta, change: ThreadMetaChange): Partial<Omit<ThreadMeta, 'id'>> | undefined {
    return typeof change === 'function' ? change(meta) : change;
}
