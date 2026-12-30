import type { SettingsStore, SettingValue } from '../store/settings-store.js';
import type {
    ChatTurn, ImageAttachment, Pane, QueuedFollowup, RunSettings, ThreadAnnotations, ThreadMeta, ThreadWindow,
} from '../types.js';
import type { ModelCatalog } from './ModelCatalog.js';
import type { ThreadCatalog } from './ThreadCatalog.js';

/** How a message sent while the agent works is delivered: when the agent stops (`'queue'`),
 *  at the next safe point (`'soon'`), or at once, interrupting tool calls (`'now'`). */
export type FollowupMode = 'queue' | 'soon' | 'now';

/** What an agent is doing in a conversation. */
export interface ThreadActivity {
    /** Whether the agent is running (or about to). */
    readonly isBusy: boolean;
    /** Whether a tool (other than a subagent) runs in the current turn. */
    readonly isToolRunning: boolean;
    /** Whether a question of the agent awaits an answer. */
    readonly hasPendingQuestion: boolean;
}

/** What an `ArcEngine` tells those who show its conversations. */
export type EngineEvent =
    /** A turn was added or changed. `isOld` says that it isn't one of the latest, so a viewer that
     *  doesn't show it can ignore it. */
    | { kind: 'turn'; threadId: string; turn: ChatTurn; isOld?: boolean }
    /** The turn `turnId` and all later ones were removed. */
    | { kind: 'turnsRemoved'; threadId: string; turnId: string }
    | { kind: 'threadDeleted'; threadId: string }
    /** Metadata was added or changed. */
    | { kind: 'thread'; threadId: string; meta: ThreadMeta }
    /** What the agent is doing changed (`ArcEngine.getActivity`). */
    | { kind: 'activity'; threadId: string; activity?: ThreadActivity }
    /** Another viewer (`source`) changed the annotations. */
    | { kind: 'annotations'; threadId: string; annotations: ThreadAnnotations; source?: object }
    /** A setting was set. */
    | { kind: 'setting'; key: string; value: SettingValue }
    /** `ModelCatalog.setHarnesses` was called. */
    | { kind: 'harnesses' }
    /** A tool wants to show something beside the conversation. */
    | { kind: 'openPane'; threadId: string; pane: Pane }
    /** Events may have been missed, as the connection to a backend was lost for a while. */
    | { kind: 'reconnected' };

/** Keeps conversations and runs their agents, for any number of viewers such as an `ArcViewModel`.
 *  `LocalEngine` does this itself; `RemoteEngine` has a backend do it. */
export interface ArcEngine {
    readonly settings: SettingsStore;
    readonly models: ModelCatalog;
    /** The conversations' metadata. Changes to it are shown at once and saved. */
    readonly catalog: ThreadCatalog;
    /** Whether conversations are named by the model after their first prompt. */
    readonly autoTitleEnabled: boolean;
    /** Loads the settings, models and list of conversations. */
    init(): Promise<void>;
    /** Ends what runs in this process, after saving it. */
    dispose(): Promise<void>;
    /** Calls `listener` with each event until the returned function is called. */
    subscribe(listener: (event: EngineEvent) => void): () => void;
    /** What the agent of a conversation is doing (reactive), if anything. */
    getActivity(threadId: string): ThreadActivity | undefined;
    /** Loads turns, including one in progress. */
    loadWindow(threadId: string, options: { limit: number; beforeIndex?: number }): Promise<ThreadWindow>;
    /** Tells which conversation `viewer` shows, so that it isn't marked unread. */
    setShown(viewer: object, threadId: string | undefined): void;

    /** Sends a message and runs the agent, or queues the message if the agent is busy. Resolves when
     *  the agent stops, or once it runs if that is elsewhere. */
    send(threadId: string, message: UserMessage, settings: RunSettings, mode: FollowupMode): Promise<void>;
    /** Delivers the queued follow-ups, or else continues a run that was cut off. */
    resume(threadId: string, settings: RunSettings): Promise<void>;
    /** Runs the agent again after `turnId`, the last turn, which failed. Replaces the turn if it
     *  produced nothing; otherwise keeps its partial output and continues after it. */
    retry(threadId: string, turnId: string, settings: RunSettings): Promise<void>;
    /** Removes the turns from `turnId` on, returning that turn, unless the agent is busy. */
    rewind(threadId: string, turnId: string): Promise<ChatTurn | undefined>;
    /** Stops the agent and its running subagents, leaving follow-ups queued. */
    stop(threadId: string): void;
    /** Stops one running subagent (`SubagentRecord.id`). */
    stopAgent(threadId: string, agentId: string): void;
    /** Submits the user's answer to a pending question of the agent. */
    answerQuestion(threadId: string, questionId: string, answer: string, selectedOptions?: string[]): Promise<void>;
    /** Marks a queued follow-up for delivery at the next safe point (at once if the agent is
     *  idle), or back to waiting until the agent stops. */
    setFollowupSoon(threadId: string, followupId: string, soon: boolean): void;
    /** Delivers a queued follow-up at once, cutting short the response or tool calls in progress. */
    interruptWithFollowup(threadId: string, followupId: string): void;
    /** Removes a queued follow-up and returns it, e.g. to edit it. */
    removeFollowup(threadId: string, followupId: string): Promise<QueuedFollowup | undefined>;
    /** Deletes a conversation with its subagents' conversations, unless its agent is busy. */
    deleteThread(threadId: string): Promise<void>;
}

/** What the user sends. */
export interface UserMessage {
    text: string;
    pictures?: ImageAttachment[];
}
