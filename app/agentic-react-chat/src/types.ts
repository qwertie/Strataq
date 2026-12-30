import type { ReactNode } from 'react';

import type { SettingsStore } from './store/settings-store.js';

/** Effort level sent with a prompt; `undefined` lets the model use its default. */
export type EffortLevel = 'none' | 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max';

/** Image attached to a user turn or returned by a tool. */
export interface ImageAttachment {
    /** Data URL (`data:image/...;base64,...`) or remote URL. */
    url: string;
    name?: string;
    mimeType?: string;
}

/** Result of a single tool invocation. */
export interface ToolCallResult {
    ok: boolean;
    /** Text representation sent back to the model and shown in the tool card. */
    text: string;
    /** Tells the agent something about the result that isn't the tool's output, e.g. that part of it
     *  was deleted. */
    note?: string;
    /** Optional images returned by the tool. */
    pictures?: ImageAttachment[];
    /** Execution duration in milliseconds. */
    ms?: number;
    /** Estimated tokens hidden inside this tool call (arguments + result). */
    estimatedTokens?: number;
    /** True if the result was truncated before sending to the model. */
    truncated?: boolean;
    /** Optional structured payload for custom output renderers. */
    data?: unknown;
}

/** One tool call made by the assistant during a turn. */
export interface ToolCallRecord {
    id: string;
    name: string;
    arguments: Record<string, unknown>;
    result?: ToolCallResult;
    /** Set while the tool is still running. */
    running?: boolean;
    /** The subagent this call started or resumed, if any. */
    agent?: SubagentRecord;
}

/** A run of a subagent, started (or resumed) by a tool call. The subagent's conversation is a
 *  thread of its own; only what the harness reports back (e.g. the call's result) reaches the
 *  agent. */
export interface SubagentRecord {
    /** The harness's id of the subagent, the same for each of its runs. */
    id: string;
    /** `ThreadMeta.id` of the subagent's conversation. */
    threadId: string;
    name?: string;
    model?: string;
    status: SubagentStatus;
    /** The call returned at once while the subagent works in the background. */
    background?: boolean;
}

/** Where a subagent is in its life; only `running` ones can be stopped. */
export type SubagentStatus = 'running' | 'done' | 'stopped' | 'failed';

/** Durable reference to a workspace HTML file displayed in the right sidebar. */
export interface HtmlFileLink {
    id: string;
    path: string;
    title?: string;
    workspaceMode: 'browser' | 'folder';
    workingFolder?: string;
}

/** Inline HTML block emitted inside a message. */
export interface InlineHtmlBlock {
    id: string;
    html: string;
    title?: string;
}

/** Interactive question posed by the agent via `ask_user`. */
export interface QuestionRecord {
    id: string;
    question: string;
    /** Who asks: the model (default), or the harness, e.g. for permission to run a tool. */
    source?: 'agent' | 'harness';
    /** Details shown as code, e.g. the command the harness wants to run. */
    detail?: string;
    options?: string[];
    /** Options whose choice removes the card once answered, when the rest of the transcript
     *  already shows the outcome (e.g. "Allow" on a permission request beside its tool call). */
    hideIfChosen?: string[];
    allowFreeText?: boolean;
    allowMultiple?: boolean;
    /** Non-blocking mode: agent kept working while awaiting an answer. */
    async?: boolean;
    createdAt: number;
    /** Unix ms when the question expires, if a timeout was configured. */
    expiresAt?: number;
    status: 'pending' | 'answered' | 'timed_out' | 'cancelled';
    answer?: string;
    selectedOptions?: string[];
    answeredAt?: number;
}

/** Measured token & speed statistics for one model response or, on a `ChatTurn`, for all the
 *  responses of the turn: the turn's tokens and times are totals while its prompt and cache
 *  sizes are the last response's. */
export interface TurnMetrics {
    promptTokens?: number;
    outputTokens?: number;
    cachedTokens?: number;
    tokensPerSecond?: number;
    promptMs?: number;
    decodeMs?: number;
    /** On a `ChatTurn`, the context size after it: the last response's prompt plus output. */
    contextTokens?: number;
}

/** A block of a turn: a stretch of text (Markdown) or reasoning, a tool call with its result, a
 *  question of the agent, or HTML that a tool emitted. */
export type TurnPart = (
    | { kind: 'text' | 'reasoning'; text: string }
    | { kind: 'tool'; call: ToolCallRecord }
    | { kind: 'question'; question: QuestionRecord }
    | { kind: 'html-link'; link: HtmlFileLink }
    | { kind: 'inline-html'; html: InlineHtmlBlock }
    /** Here the agent replaced what it had in context by a summary, which some harnesses don't
     *  reveal. `running` while the summary is being written. */
    | { kind: 'compaction'; summary?: string; running?: boolean }
) & {
    /** Unix ms when the part began. */
    at?: number;
};

/** One turn in a conversation (a user prompt or an assistant response). */
export interface ChatTurn {
    id: string;
    role: 'user' | 'assistant';
    /** Who wrote a user turn: the user (default), or the harness, e.g. a notice that a background
     *  subagent finished, which woke the agent. */
    sender?: 'user' | 'harness';
    /** What the turn consists of, in order; replaced (not changed in place) as it grows. A user
     *  turn has one text part. `turns.ts` has helpers to read it, e.g. `getTurnText`. */
    parts: readonly TurnPart[];
    /** Pictures sent by the user. */
    pictures?: ImageAttachment[];
    /** `AgentHarness.id`, model and effort level captured when this turn was submitted. */
    harness?: string;
    model?: string;
    effort?: EffortLevel;
    /** Working folder captured when this turn was submitted. */
    workingFolder?: string;
    /** Unix ms when the turn started / completed. */
    createdAt: number;
    completedAt?: number;
    /** Token & speed measurements once complete. */
    metrics?: TurnMetrics;
    /** Non-fatal server/tool notice. */
    notice?: string;
    /** Error message if generation failed. */
    error?: string;
}

/** Text size modifier applied by the user to a block. */
export type TextSizeLevel = 'sm' | 'md' | 'lg';

/** Out-of-band user styling on a rendered block (never sent to the LLM). */
export interface BlockAnnotation {
    collapsed?: boolean;
    size?: TextSizeLevel;
    /** Highlight color key or CSS color string. */
    highlight?: string;
    /** Wraps long lines of preformatted text (offered for tool calls). */
    wordWrap?: boolean;
}

/** User note-to-self placed in the right margin of a paragraph/block. */
export interface MarginNote {
    id: string;
    turnId: string;
    blockKey: string;
    text: string;
    copiedToChat?: boolean;
    createdAt: number;
}

/** All user annotations & margin notes for a thread, stored out-of-band from LLM history. */
export interface ThreadAnnotations {
    /** Unsent prompt stored alongside this conversation. */
    draft?: { text: string; pictures: ImageAttachment[] };
    /** Keyed by `${turnId}:${blockKey}`. */
    blocks: Record<string, BlockAnnotation>;
    notes: MarginNote[];
}

/** Summary metadata for a thread shown in the sidebar. */
export interface ThreadMeta {
    id: string;
    title: string;
    /** Picks the view that shows the conversation, e.g. in `AgentChat.conversationViews`
     *  (default `'chat'`). */
    type?: string;
    /** True once the user manually renamed the thread (prevents auto-title overwrite). */
    titleManual?: boolean;
    createdAt: number;
    updatedAt: number;
    /** Settled threads sort to the bottom of the active list. */
    settled?: boolean;
    archived?: boolean;
    /** Folders used by submitted turns, when indexed by the recording client. */
    usedFolders?: string[];
    /** The folder that the agent works in, chosen by the user. It may be on another machine (see
     *  `parseFolder`). */
    workingFolder?: string;
    /** Other folders that the agent opened for its tools (see `ToolExecutionContext.folders`). */
    openFolders?: OpenFolder[];
    /** The git branch checked out in `workingFolder` when it was last looked up (see
     *  `ThreadCatalog.refreshBranch`). */
    lastKnownBranch?: string;
    /** Harness, model and effort of the latest prompt, restored when the thread is selected. */
    harness?: string;
    model?: string;
    effort?: EffortLevel;
    /** Tokens in the agent's context window after its latest response, if known. */
    contextTokens?: number;
    /** Number of turns currently stored in the thread. */
    turnCount: number;
    /** Cached snippet of recent text for fast preview. */
    preview?: string;
    /** Set when a run finishes while the conversation isn't open, until it is opened. */
    unread?: boolean;
    /** When a snoozed conversation wakes up (ms since the epoch). */
    snoozedUntil?: number;
    /** The conversation whose agent started this one, a subagent's. `ThreadCatalog.threads`
     *  leaves such threads out (see `ThreadCatalog.getSubagents`). */
    parentId?: string;
    /** The subagent whose conversation this is, and the status of its latest run. */
    agent?: Pick<SubagentRecord, 'id' | 'name' | 'model' | 'status'>;
    /** First line of the unsent prompt, if any (the prompt itself is `ThreadAnnotations.draft`). */
    draftPreview?: string;
    /** Messages sent while the agent worked, awaiting delivery. They survive Stop and restarts. */
    followups?: QueuedFollowup[];
    /** The sessions that harnesses such as Claude Code keep of this conversation, by harness id. */
    sessions?: Record<string, SavedSession>;
    /** True while the agent runs. If it is still set when nothing runs, the app closed during the
     *  run, so the conversation can be resumed (`ThreadViewModel.isResumable`). */
    running?: boolean;
}

/** What it takes to go on with a session that a harness keeps outside ARC, after a restart. */
export interface SavedSession {
    /** The harness's own id of the session. */
    id: string;
    /** The folder it was started in. */
    cwd: string;
    /** How many turns of the conversation it has seen, and the last of those. If the conversation
     *  differs, e.g. as it was rewound, the session doesn't fit it anymore. */
    turnCount: number;
    lastTurnId: string;
}

/** A folder that an agent's tools may use. */
export interface OpenFolder {
    /** Its path, and its machine if that isn't the agent's (see `parseFolder`). */
    folder: string;
    /** What the agent calls it. */
    name: string;
}

/** How a prompt runs: which harness, model and effort level, in which folder. */
export interface RunSettings {
    /** `AgentHarness.id`. */
    harness?: string;
    model?: string;
    effort?: EffortLevel;
    workingFolder?: string;
    temperature?: number;
    maxTokens?: number;
}

/** A message sent while the agent was working, waiting to be delivered. */
export interface QueuedFollowup {
    id: string;
    text: string;
    pictures?: ImageAttachment[];
    /** Delivered at the next safe point instead of when the agent stops. */
    soon: boolean;
    /** The settings captured when it was sent. */
    settings: RunSettings;
}

/** What a conversation is doing, shown in `ThreadList`: `working` while the agent runs,
 *  `waiting` while it waits for a tool, `question` while a question awaits the user's answer,
 *  and `done` while it is `unread`. */
export type ThreadStatus = 'working' | 'waiting' | 'question' | 'done';

/** Partial slice of turns delivered by `ThreadStore.loadWindow`. */
export interface ThreadWindow {
    turns: ChatTurn[];
    totalTurns: number;
    /** Zero-based index of `turns[0]` in the full thread. */
    startIndex: number;
    hasEarlier: boolean;
    /** Set if some of the conversation's stored data couldn't be read. */
    damage?: ThreadDamage;
}

/** What is wrong with the stored data of a conversation. */
export interface ThreadDamage {
    /** The folder that has the conversation's files, if known. */
    folder?: string;
    problems: readonly string[];
}

/** Search result returned by `ThreadStore.searchThreads`. */
export interface ThreadSearchHit {
    threadId: string;
    /** How many paragraphs (counting the title as one) contain every word of the query. */
    matchCount: number;
    /** Text around the first, second and last matching paragraphs in the turns. */
    snippets: string[];
}

/** Pluggable persistence backend for threads, turns, and out-of-band annotations. */
export interface ThreadStore {
    listThreads(options?: { includeArchived?: boolean }): Promise<ThreadMeta[]>;
    getThreadMeta(threadId: string): Promise<ThreadMeta | undefined>;
    saveThreadMeta(meta: ThreadMeta): Promise<void>;
    deleteThread(threadId: string): Promise<void>;
    /** Loads a trailing or earlier window of turns so initial render stays fast. */
    loadWindow(threadId: string, options: { limit: number; beforeIndex?: number }): Promise<ThreadWindow>;
    /** Loads all turns of a thread (used when building full LLM context). */
    loadAllTurns(threadId: string): Promise<ChatTurn[]>;
    /** Saves (inserts or updates) turns in a thread. */
    saveTurns(threadId: string, turns: readonly ChatTurn[]): Promise<void>;
    /** Truncates a thread starting at `turnId` (inclusive), used by rewind. */
    truncateFrom(threadId: string, turnId: string): Promise<ChatTurn | undefined>;
    /** Searches across entire stored conversations to filter the thread list, returning hits in
     *  order of relevance (see `searchThreadList`). */
    searchThreads(query: string, options?: { includeArchived?: boolean }): Promise<ThreadSearchHit[]>;
    loadAnnotations(threadId: string): Promise<ThreadAnnotations>;
    saveAnnotations(threadId: string, annotations: ThreadAnnotations): Promise<void>;
}

/** Capabilities reported by an inference provider to guide UI defaults. */
export interface ProviderCapabilities {
    supportsVision?: boolean;
    /** Reason vision is disabled, shown as tooltip when `supportsVision === false`. */
    visionDisabledReason?: string;
    maxContext?: number;
    /** Concurrent conversations; >1 enables auto-title by default when `autoTitle='auto'`. */
    maxConcurrency?: number;
    modelName?: string;
}

/** A model offered by an `InferenceProvider` or `AgentHarness`. */
export interface ModelInfo {
    id: string;
    /** Display name (default: `id`). */
    name?: string;
    /** The model used when none is chosen. */
    isDefault?: boolean;
    /** Effort levels the model accepts, lowest first (default: unknown, so all are offered). */
    efforts?: readonly EffortLevel[];
    /** Effort level used when none is sent (default: unknown). */
    defaultEffort?: EffortLevel;
    /** Overrides the provider's capabilities for this model. */
    capabilities?: ProviderCapabilities;
}

/** Wire-level message passed to an `InferenceProvider` (strictly append-only). */
export interface ProviderMessage {
    role: 'system' | 'user' | 'assistant' | 'tool';
    content: string;
    pictures?: ImageAttachment[];
    reasoning?: string;
    toolCalls?: { id: string; name: string; arguments: Record<string, unknown> }[];
    toolCallId?: string;
    /** `ToolCallResult.note`, which providers keep apart from `content` if they can. */
    note?: string;
}

/** Tool schema passed to an `InferenceProvider`. */
export interface ProviderToolSpec {
    name: string;
    description: string;
    parameters: Record<string, unknown>;
}

/** Parameters for one streaming completion call. */
export interface InferenceRequest {
    messages: ProviderMessage[];
    tools?: ProviderToolSpec[];
    /** A `ModelInfo.id` from `listModels` (default: the provider's own model). */
    model?: string;
    effort?: EffortLevel;
    temperature?: number;
    maxTokens?: number;
    signal?: AbortSignal;
}

/** Streaming events yielded by an `InferenceProvider`. */
export type InferenceEvent =
    | { kind: 'content'; text: string }
    | { kind: 'reasoning'; text: string }
    /** Ends a stretch of reasoning (a finished thought), when the provider can tell. */
    | { kind: 'reasoning_end' }
    | { kind: 'tool_call'; id: string; name: string; arguments: Record<string, unknown> }
    | { kind: 'done'; metrics: TurnMetrics; finish: 'stop' | 'length' | 'tool_calls' | 'cancel' };

/** Pluggable LLM server connector (OpenAI and Anthropic built in). */
export interface InferenceProvider {
    readonly id: string;
    /** Static or dynamic getter for model capabilities (vision, maxContext, concurrency). */
    getCapabilities?(): ProviderCapabilities;
    /** Lists the models `InferenceRequest.model` may name. */
    listModels?(signal?: AbortSignal): Promise<readonly ModelInfo[]>;
    streamChat(request: InferenceRequest): AsyncIterable<InferenceEvent>;
}

/** Runs agent turns for an `ArcViewModel`: an inference API wrapped by `makeApiHarness`, or an
 *  agent harness such as Claude Code or Codex that runs its own loop. */
export interface AgentHarness {
    /** Unique among the harnesses of an `ArcViewModel`. */
    readonly id: string;
    /** Display name (default: `id`). */
    readonly name?: string;
    /** Icon in the model picker: an image URL, or SVG markup (`<svg ...>`, inserted as HTML, so
     *  only from a trusted source) that may use `currentColor`, e.g. `CODEX_ICON`. */
    readonly icon?: string;
    /** A command that signs the user in to the harness in a terminal, e.g. `claude auth login`,
     *  which the model picker offers when `getBilling` says the user isn't using a subscription. */
    readonly signInCommand?: string;
    /** Static or dynamic getter for model capabilities (vision, maxContext, concurrency). */
    getCapabilities?(): ProviderCapabilities;
    /** Lists the models `AgentRunRequest.model` may name. */
    listModels?(signal?: AbortSignal): Promise<readonly ModelInfo[]>;
    /** Tells who pays for the harness's inference, e.g. whether Claude Code uses a subscription or
     *  an API key. It may be cached; `fresh` checks again (e.g. after the user signs in). */
    getBilling?(fresh?: boolean): Promise<HarnessBilling>;
    /** Starts the harness's state for one conversation; called before its first run. */
    openSession(options: AgentSessionOptions): AgentSession;
    /** Completes a prompt without tools or history, e.g. to title a conversation. */
    generateText?(request: TextRequest): Promise<string>;
    /** Ends the processes that the harness's sessions share. Using it again starts them again. */
    dispose?(): Promise<void>;
}

/** Who pays for a harness's inference (`AgentHarness.getBilling`). */
export interface HarnessBilling {
    /** `subscription`: a plan with usage limits (e.g. Claude Max, ChatGPT Plus); `metered`: paid per
     *  token (an API key, or a cloud such as Amazon Bedrock); `unmetered`: free to use, e.g. local
     *  inference; `signedOut`: the harness needs the user to sign in. */
    kind: 'subscription' | 'metered' | 'unmetered' | 'signedOut' | 'unknown';
    /** E.g. "Claude Max" or "API key (ANTHROPIC_API_KEY)". */
    label?: string;
    /** The signed-in account, e.g. an email address. */
    account?: string;
}

/** Setup for one conversation's `AgentSession`. */
export interface AgentSessionOptions {
    threadId: string;
    systemPrompt: string;
    /** Tools from `ToolPlugin`s, which the harness calls with `AgentRunRequest.context`. */
    tools: readonly ToolDefinition[];
    /** The harness's session of this conversation, if it saved one before (`onSave`). */
    saved?: SavedSession;
    /** Called when the harness's own session starts and with each turn that it sees. */
    onSave?(saved: SavedSession): void;
    /** Receives the events of subagents (with `agentId`) that arrive between runs, e.g. from a
     *  background subagent. */
    onEvent?(event: AgentEvent): void;
    /** Called when the agent starts a turn on its own, e.g. after a background subagent finished. */
    onWake?(wake: AgentWake): void;
}

/** A turn the agent started on its own (see `AgentSessionOptions.onWake`). */
export interface AgentWake {
    /** What woke the agent, which it sees as a message from the harness (`ChatTurn.sender`). */
    notice?: string;
    /** Streams the turn, which is buffered until this is called. `turnIds` names the turns added for
     *  it: the notice's, if any, then the assistant turn (`context.turnId`). */
    run(context: ToolExecutionContext, turnIds: readonly string[]): AsyncIterable<AgentEvent>;
}

/** One conversation as seen by an `AgentHarness`. */
export interface AgentSession {
    /** Runs one agent turn, from the user's message until the agent stops. Aborting the run's
     *  signal with a `FollowupInterrupt` lets running subagents finish first. */
    run(request: AgentRunRequest): AsyncIterable<AgentEvent>;
    /** Stops one running subagent, even one working in the background between runs. */
    stopAgent?(agentId: string): void;
    close?(): void | Promise<void>;
}

/** Parameters for one agent turn. */
export interface AgentRunRequest extends Pick<InferenceRequest, 'model' | 'effort' | 'temperature' | 'maxTokens'> {
    /** The whole conversation, ending with the new user turns. */
    history: readonly ChatTurn[];
    /** The model's context window in tokens, if known, for deciding when to compact and how long tool
     *  results may be. */
    maxContext?: number;
    /** Just compacts the conversation, as the user asked; `history` ends with the agent's turn. */
    compact?: boolean;
    /** Context for tool calls; its `signal` stops the run and its `turnId` names the assistant
     *  turn being filled. */
    context: ToolExecutionContext;
}

/** Events yielded by `AgentSession.run`. */
export type AgentEvent = AgentEventBody & {
    /** The subagent (see `agent_start`) the event is about; absent for the main agent. */
    agentId?: string;
};

type AgentEventBody =
    | Extract<InferenceEvent, { kind: 'content' | 'reasoning' | 'reasoning_end' }>
    | { kind: 'tool_start'; id: string; name: string; arguments: Record<string, unknown> }
    | { kind: 'tool_end'; id: string; result: ToolCallResult }
    /** Withdraws a started tool call that will never run because its response broke off. */
    | { kind: 'tool_discard'; id: string }
    | { kind: 'metrics'; metrics: TurnMetrics }
    /** The harness replaced what the agent had in context by a summary (absent if it is secret), or
     *  begins to (`running`). */
    | { kind: 'compaction'; summary?: string; running?: boolean }
    /** Ends a step of the turn (a model call and its tool calls), a safe point to interrupt. */
    | { kind: 'step_end' }
    /** Non-fatal notice shown on the turn. */
    | { kind: 'notice'; text: string }
    /** Starts a run of the subagent `agentId` (again, if it ran before), from the tool call
     *  `parentToolCallId`. `prompt` is what the subagent was asked; `background` says the call
     *  returns at once. */
    | {
        kind: 'agent_start';
        parentToolCallId: string;
        name?: string;
        model?: string;
        prompt?: string;
        background?: boolean;
    }
    | { kind: 'agent_end'; status: Exclude<SubagentStatus, 'running'> };

/** Parameters for `AgentHarness.generateText`. */
export interface TextRequest {
    system: string;
    prompt: string;
    maxTokens?: number;
    signal?: AbortSignal;
}

/** Two-part system prompt: library's tool guidance + optional user prompt (blank by default). */
export interface SystemPromptConfig {
    /** Replaces or transforms the library's auto-assembled native tool prompt. */
    native?: string | ((toolFragments: readonly string[]) => string);
    /** User-supplied instructions appended after the native prompt (default: ''). */
    user?: string;
}

/** Context passed into `ToolDefinition.execute`. */
export interface ToolExecutionContext {
    threadId: string;
    turnId: string;
    workingFolder?: string;
    /** The folders that tools may use: the working folder, then those that the agent opened. */
    readonly folders: readonly OpenFolder[];
    /** Replaces the folders that the agent opened. */
    setOpenFolders(folders: readonly OpenFolder[]): void;
    signal: AbortSignal;
    workspace?: WorkspaceTools;
    /** Opens or focuses a pane beside the conversation (e.g. an HTML preview or a file editor). */
    openPane(pane: Pane): void;
    /** Emits a durable HTML file link onto the current assistant turn. */
    emitHtmlLink(link: Omit<HtmlFileLink, 'id'>): HtmlFileLink;
    /** Emits an inline HTML block onto the current assistant turn. */
    emitInlineHtml(html: string, title?: string): InlineHtmlBlock;
    /** Poses a question to the user; resolves immediately when `async: true`. Aborting `signal`
     *  (default: the run's) cancels it. */
    askUser(input: Omit<QuestionRecord, 'id' | 'createdAt' | 'status'>, signal?: AbortSignal): Promise<QuestionRecord>;
}

/** One callable tool contributed by a `ToolPlugin`. */
export interface ToolDefinition {
    name: string;
    description: string;
    /** JSON Schema object for tool parameters. */
    parameters: Record<string, unknown>;
    execute(args: Record<string, unknown>, ctx: ToolExecutionContext): Promise<ToolCallResult>;
    /** Optional custom renderer for this tool's card in the transcript. */
    renderCard?(record: ToolCallRecord): ReactNode;
}

/** What the system prompt of a conversation may depend on. */
export interface SystemPromptContext {
    workspace?: WorkspaceTools;
    /** `ToolExecutionContext.folders` as the session starts. */
    folders?: readonly OpenFolder[];
}

/** Composable plugin providing tools, native system-prompt guidance, and optionally a workspace. */
export interface ToolPlugin {
    readonly id: string;
    tools: readonly ToolDefinition[];
    /** Guidance merged into the library's native system prompt. */
    systemPromptFragment?: string | ((ctx: SystemPromptContext) => string);
    workspace?: WorkspaceTools;
    /** Decorates the transcripts of conversations (see `TranscriptDecorator`). */
    decorateTranscript?: TranscriptDecorator['decorateTranscript'];
    /** Draws the plugin's settings in the General tab of `SettingsView`. */
    renderSettings?(settings: SettingsStore): ReactNode;
    dispose?(): void | Promise<void>;
}

/** File entry listed in a workspace. */
export interface WorkspaceFileEntry {
    path: string;
    size: number;
    mimeType?: string;
    updatedAt?: number;
    isDirectory?: boolean;
}

/** Approximate browser or workspace storage statistics. */
export interface StorageInfo {
    usedBytes: number;
    /** Approximate remaining quota if reported by the environment. */
    freeBytes?: number;
    quotaBytes?: number;
    approximate?: boolean;
}

/** Search match inside the active workspace (for symbol / filename lookup). */
export interface WorkspaceSearchHit {
    path: string;
    line: number;
    column?: number;
    preview: string;
}

/** Context-menu action for files in the right sidebar (e.g. Open in VS Code, Reveal in Explorer). */
export interface FileContextAction {
    id: string;
    label: string;
    /** Return false to hide or disable for a given path. */
    isAvailable?(path: string, workingFolder?: string): boolean;
    run(path: string, workingFolder?: string): void | Promise<void>;
}

/** Abstraction over either browser storage (Web mode) or a real folder (App mode). */
export interface WorkspaceTools {
    readonly mode: 'browser' | 'folder';
    /** True when the user can choose different working folders per thread. */
    readonly supportsFolders?: boolean;
    listFiles(prefix?: string, workingFolder?: string): Promise<WorkspaceFileEntry[]>;
    readFiles(
        paths: readonly string[],
        workingFolder?: string,
    ): Promise<Record<string, { content: string; encoding?: 'utf8' | 'base64'; error?: string }>>;
    writeFiles(
        files: readonly { path: string; content: string; encoding?: 'utf8' | 'base64' }[],
        workingFolder?: string,
    ): Promise<Record<string, { ok: boolean; error?: string }>>;
    deleteFile?(path: string, workingFolder?: string): Promise<void>;
    uploadFiles?(files: readonly File[], workingFolder?: string): Promise<WorkspaceFileEntry[]>;
    downloadFile?(path: string, workingFolder?: string): Promise<Blob>;
    getStorageInfo?(): Promise<StorageInfo>;
    /** Resolves a workspace HTML file and its relative assets to renderable HTML or a URL. */
    resolveHtmlPreview?(path: string, workingFolder?: string): Promise<{ html?: string; url?: string; error?: string }>;
    /** Searches files/symbols in the workspace for the right-hand Search tab. */
    searchWorkspace?(query: string, workingFolder?: string): Promise<WorkspaceSearchHit[]>;
    /** Gets the git branch checked out in `workingFolder`, or `undefined` if it isn't in a
     *  repository or has no branch checked out. */
    getBranch?(workingFolder?: string): Promise<string | undefined>;
    /** Opens an OS folder picker (e.g. Tauri `pickPath`), returning the chosen path. */
    pickFolder?(current?: string): Promise<string | undefined>;
    /** Host-provided context menu actions for files (e.g. Open in VS Code, Reveal in Explorer). */
    fileContextActions?: readonly FileContextAction[];
}

/** Parsed Markdown table passed to a pluggable table renderer (e.g. `datatable-tree`). */
export interface ParsedMarkdownTable {
    headers: { raw: string; content: ReactNode }[];
    align: ('left' | 'center' | 'right' | null)[];
    rows: { raw: string; content: ReactNode }[][];
}

/** Callout block kinds supported by the built-in quasi-markdown plugin. */
export type CalloutKind = 'tip' | 'warning' | 'note' | 'important' | 'caution' | 'details';

/** Pluggable renderers for specific Markdown AST nodes. */
export interface MarkdownRenderers {
    table?(table: ParsedMarkdownTable, fallback: () => ReactNode): ReactNode;
    heading?(props: { depth: number; text: string; children: ReactNode }, fallback: () => ReactNode): ReactNode;
    code?(props: { code: string; lang?: string }, fallback: () => ReactNode): ReactNode;
    codespan?(
        props: { text: string; onClickSymbol?: (symbol: string) => void; onClickPath?: (path: string) => void },
        fallback: () => ReactNode,
    ): ReactNode;
    link?(props: { href: string; title?: string; children: ReactNode }, fallback: () => ReactNode): ReactNode;
    callout?(
        props: { kind: CalloutKind; title?: string; defaultOpen: boolean; children: ReactNode },
        fallback: () => ReactNode,
    ): ReactNode;
    inlineHtml?(props: { html: string }, fallback: () => ReactNode): ReactNode;
}

/** A mark on a range of a turn's text (`getTurnText`), which `MarkdownView` draws over
 *  exactly that range of the Markdown, e.g. a highlight of a repeated phrase, or a footnote after
 *  a sentence. Overlapping decorations nest, so a later one is drawn inside an earlier one. */
export interface TextDecoration {
    /** Identifies it for `TranscriptDecorationContext.reveal`; drawn as `data-decoration-id`. */
    id?: string;
    /** The range, as offsets in the turn's text. It must not be empty. */
    start: number;
    end: number;
    className?: string;
    title?: string;
    /** Drawn instead of the text in the range. The last overlapping replacement wins. */
    replacement?: ReactNode;
    /** Drawn right after the range, e.g. a footnote marker. */
    after?: ReactNode;
    /** Makes the range clickable, e.g. to scroll to what it refers to. */
    onClick?(): void;
}

/** What a `TranscriptDecorator` decorates, and what its decorations can do. */
export interface TranscriptDecorationContext {
    threadId: string;
    /** The loaded turns: the last ones of the conversation, unless all are loaded. */
    turns: readonly ChatTurn[];
    /** The index of `turns[0]` in the whole conversation. */
    firstTurnIndex: number;
    /** Whether earlier turns can be loaded (`loadEarlierTurns`). */
    hasEarlierTurns: boolean;
    /** Whether the last turn is still being written. */
    isStreaming: boolean;
    settings: SettingsStore;
    /** Scrolls the transcript to the decoration of turn `turnId` whose `id` is `decorationId`. */
    reveal(turnId: string, decorationId: string): void;
    loadEarlierTurns(): Promise<void>;
    /** Sends a message to the agent, queued as a follow-up while it works. */
    send(text: string): void;
}

/** Decorates the text of a conversation's turns, e.g. to mark repeated text. Its decorations
 *  are drawn by `ThreadTranscript`, which calls it whenever it renders, so it should keep what it
 *  found and return the same decoration objects while they don't change, so that the paragraphs
 *  they're in needn't render again. */
export interface TranscriptDecorator {
    readonly id: string;
    /** Gets the decorations of each turn, by turn id. */
    decorateTranscript(ctx: TranscriptDecorationContext): ReadonlyMap<string, readonly TextDecoration[]>;
}

/** Pluggable output renderer for non-text message parts or custom blocks. */
export interface OutputPlugin {
    readonly id: string;
    renderTurnExtras?(turn: ChatTurn, ctx: {
        openHtmlLink(link: HtmlFileLink): void;
        onAnswerQuestion(questionId: string, answer: string, selectedOptions?: string[]): void;
    }): ReactNode;
}

/** Where a `Pane` goes in the layout. `AgentChat` shows `'right'` panes in its right sidebar and
 *  `'bottom'` panes in its bottom tray; other layouts can put any other placements anywhere. */
export type PanePlacement = string | 'right' | 'bottom';

/** Something shown in a pane beside a conversation, e.g. a file, an HTML preview, a terminal or a
 *  subagent's conversation. `kind` picks what draws it (`AgentChat.paneKinds`), and `data` is
 *  whatever that needs, e.g. `FilePaneData`. */
export interface Pane<D = unknown> {
    id: string;
    kind: string;
    title: string;
    /** Default `'right'`. */
    placement?: PanePlacement;
    data?: D;
}

/** Props passed to a custom `renderPaneTabs` tab-bar renderer. */
export interface PaneTabBarProps {
    panes: readonly Pane[];
    activePaneId: string | undefined;
    onSelect(paneId: string): void;
    onClose(paneId: string): void;
}

/** Context-window fill metrics shown in the prompt area's `ContextMeter`. */
export interface ContextUsage {
    usedTokens: number;
    maxTokens?: number;
}

export type { PartStyle } from './styles.js';
