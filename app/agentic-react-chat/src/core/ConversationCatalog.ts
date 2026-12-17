import { makeReactiveState } from '../reactivity.js';
import { makeUnlistedOverlay } from '../store/memory-store.js';
import type { SettingsStore } from '../store/settings-store.js';
import type { ThreadMeta, ThreadSearchHit, ThreadStore, WorkspaceAdapter } from '../types.js';
import { findFolderIconUrl } from './folder-icon.js';

/** Fields to change in a `ThreadMeta`, or a function of it that gets them (`undefined` changes
 *  nothing). */
export type ThreadMetaChange =
    | Partial<Omit<ThreadMeta, 'id'>>
    | ((meta: ThreadMeta) => Partial<Omit<ThreadMeta, 'id'>> | undefined);

/** The stored conversations' metadata: the list of conversations (without subagents'), search,
 *  and changes to metadata. Changes to one conversation's metadata are written in order, and
 *  `getMeta` sees each change as soon as it is written. */
export class ConversationCatalog {
    /** The store, in which conversations opened with `addUnlisted` stay in memory. */
    readonly store: ThreadStore;
    protected readonly state = makeReactiveState({
        threads: [] as readonly ThreadMeta[],
        metas: {} as Readonly<Record<string, ThreadMeta>>,
        searchQuery: '',
        searchHits: [] as readonly ThreadSearchHit[],
        folderIcons: {} as Readonly<Record<string, string>>,
    });
    private readonly unlistedIds = new Set<string>();
    private readonly writes = new Map<string, Promise<void>>();
    /** Conversations being deleted, which `refresh` leaves out. */
    private readonly deletingIds = new Set<string>();
    /** The number of `patch`es of each conversation that haven't been written yet. */
    private readonly pendingPatches = new Map<string, number>();
    /** Folders whose icons were looked for. */
    private readonly iconLookups = new Set<string>();

    protected readonly settings: SettingsStore;
    protected readonly workspace: WorkspaceAdapter | undefined;

    constructor(store: ThreadStore, settings: SettingsStore, workspace?: WorkspaceAdapter) {
        this.settings = settings;
        this.workspace = workspace;
        this.store = makeUnlistedOverlay(store, this.unlistedIds);
    }

    /** The listed conversations, without subagents' (see `getSubagents`), in the store's order. */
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

    /** Whether `ThreadList` groups conversations under their working folders. */
    get groupByFolder(): boolean {
        return this.settings.get('groupByFolder', false);
    }

    setGroupByFolder(enabled: boolean): void {
        this.settings.set('groupByFolder', enabled);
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
        return this.unlistedIds.has(id);
    }

    /** Gets the subagents' conversations of `parentId`, oldest first. */
    getSubagents(parentId: string): readonly ThreadMeta[] {
        return Object.values(this.state.metas)
            .filter(meta => meta.parentId === parentId)
            .sort((a, b) => a.createdAt - b.createdAt);
    }

    /** Lists the stored conversations again. */
    async refresh(): Promise<void> {
        const listed = await this.store.listThreads({ includeArchived: this.showArchived });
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
        this.state.threads = threads.filter(thread => thread.parentId === undefined);
    }

    /** Saves a new conversation's metadata and lists it (unless it is unlisted). */
    async create(meta: ThreadMeta): Promise<void> {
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
        }
        let isChanged = false;
        this.pendingPatches.set(id, (this.pendingPatches.get(id) ?? 0) + 1);
        try {
            await this.enqueueWrite(id, async () => {
                const meta = await this.store.getThreadMeta(id);
                const changes = meta && resolveChange(meta, change);
                if (meta && changes) {
                    const next = { ...meta, ...changes };
                    await this.store.saveThreadMeta(next);
                    isChanged = true;
                    if (this.pendingPatches.get(id) === 1) {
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
        this.state.threads = this.state.threads.filter(thread => thread.id !== id);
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

    private remember(meta: ThreadMeta): void {
        this.state.metas = { ...this.state.metas, [meta.id]: meta };
        if (this.state.threads.some(thread => thread.id === meta.id)) {
            this.state.threads = this.state.threads.map(thread => (thread.id === meta.id ? meta : thread));
        }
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

function resolveChange(meta: ThreadMeta, change: ThreadMetaChange): Partial<Omit<ThreadMeta, 'id'>> | undefined {
    return typeof change === 'function' ? change(meta) : change;
}
