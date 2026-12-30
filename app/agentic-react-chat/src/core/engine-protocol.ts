import type {
    ChatTurn, HarnessBilling, ModelInfo, ProviderCapabilities, QueuedFollowup, RunSettings, ThreadAnnotations,
    ThreadMeta, ThreadSearchHit, ThreadWindow, TurnPart,
} from '../types.js';
import type { SettingValue } from '../store/settings-store.js';
import type { EngineEvent, FollowupMode, ThreadActivity, UserMessage } from './ArcEngine.js';

// What `RemoteEngine` and `serveEngine` say to each other through `rpc.ts`.

/** The methods that `serveEngine` serves. */
export interface EngineMethods {
    /** Starts sending events, and gives the state that they change. */
    init(): Promise<EngineSnapshot>;
    loadWindow(id: string, options: { limit: number; beforeIndex?: number }): Promise<ThreadWindow>;
    loadAllTurns(id: string): Promise<ChatTurn[]>;
    searchThreads(query: string, options?: { includeArchived?: boolean }): Promise<ThreadSearchHit[]>;
    loadAnnotations(id: string): Promise<ThreadAnnotations>;
    saveAnnotations(id: string, annotations: ThreadAnnotations): Promise<void>;
    /** Adds a conversation. */
    addThread(meta: ThreadMeta): Promise<void>;
    /** Changes metadata; fields that are `null` are removed. */
    patchThread(id: string, changes: Record<string, unknown>): Promise<void>;
    deleteThread(id: string): Promise<void>;
    setShown(id: string | undefined): void;
    setSetting(key: string, value: SettingValue): void;
    listModels(harnessId: string): Promise<readonly ModelInfo[]>;
    getBilling(harnessId: string, fresh?: boolean): Promise<HarnessBilling | undefined>;

    // These return once the message is saved or the agent runs, not when it stops
    send(id: string, message: UserMessage, settings: RunSettings, mode: FollowupMode): Promise<void>;
    resume(id: string, settings: RunSettings): Promise<void>;
    retry(id: string, turnId: string, settings: RunSettings): Promise<void>;

    rewind(id: string, turnId: string): Promise<ChatTurn | undefined>;
    stop(id: string): void;
    stopAgent(id: string, agentId: string): void;
    answerQuestion(id: string, questionId: string, answer: string, selectedOptions?: string[]): Promise<void>;
    setFollowupSoon(id: string, followupId: string, soon: boolean): void;
    interruptWithFollowup(id: string, followupId: string): void;
    removeFollowup(id: string, followupId: string): Promise<QueuedFollowup | undefined>;
}

/** The state of an engine when a client connects. */
export interface EngineSnapshot {
    settings: Readonly<Record<string, SettingValue>>;
    autoTitleEnabled: boolean;
    harnesses: readonly HarnessInfo[];
    /** The metadata of all conversations, including archived ones and those of subagents. */
    threads: readonly ThreadMeta[];
    activities: Readonly<Record<string, ThreadActivity>>;
}

/** What a client needs to know of an `AgentHarness`. */
export interface HarnessInfo {
    id: string;
    name?: string;
    icon?: string;
    signInCommand?: string;
    capabilities?: ProviderCapabilities;
}

/** The events that `serveEngine` sends: the engine's, with only the changes of turns, and what other
 *  clients changed. */
export type ServedEvent =
    | Exclude<EngineEvent, { kind: 'turn' | 'harnesses' | 'reconnected' }>
    /** A turn that the client doesn't have yet. */
    | { kind: 'turn'; threadId: string; turn: ChatTurn; isOld?: boolean }
    | { kind: 'turnChange'; threadId: string; turnId: string; change: TurnChange; isOld?: boolean }
    | { kind: 'harnesses'; harnesses: readonly HarnessInfo[] };

/** What changed in a turn. */
export interface TurnChange {
    /** The turn's other fields, if any of them changed. */
    fields?: Omit<ChatTurn, 'parts'>;
    /** How many parts stay, except that `append` is added to the text of the last of them. */
    keep: number;
    append?: string;
    /** The parts after those. */
    parts: readonly TurnPart[];
}

/** Finds how `next` differs from `old`, an earlier version of it whose unchanged parts are the same
 *  objects. */
export function getTurnChange(old: ChatTurn, next: ChatTurn): TurnChange {
    const { parts, ...fields } = next;
    const { parts: oldParts, ...oldFields } = old;
    const isSameFields = JSON.stringify(fields) === JSON.stringify(oldFields);
    const firstChange = parts.findIndex((part, i) => part !== oldParts[i]);
    const keep = firstChange < 0 ? parts.length : firstChange;
    const [before, after] = [oldParts[keep], parts[keep]];
    const append = before && after && 'text' in before && 'text' in after && before.kind === after.kind
        && before.at === after.at && after.text.startsWith(before.text)
        ? after.text.slice(before.text.length)
        : undefined;
    return {
        ...!isSameFields && { fields },
        ...append === undefined ? { keep, parts: parts.slice(keep) }
            : { keep: keep + 1, append, parts: parts.slice(keep + 1) },
    };
}

/** Reverses `getTurnChange`. */
export function applyTurnChange(old: ChatTurn, { fields, keep, append, parts }: TurnChange): ChatTurn {
    const kept = old.parts.slice(0, keep);
    const last = kept.at(-1);
    if (append !== undefined && last && 'text' in last) {
        kept[keep - 1] = { ...last, text: last.text + append };
    }
    return { ...fields ?? old, parts: [...kept, ...parts] };
}
