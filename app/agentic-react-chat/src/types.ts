import type { CSSProperties, ReactNode } from 'react';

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
    /** The subagent this call started, if any. */
    agent?: SubagentRecord;
}

/** A subagent started by a tool call. Only the call's result (its report) reaches the agent. */
export interface SubagentRecord {
    id: string;
    name?: string;
    model?: string;
    status: SubagentStatus;
    /** What the subagent did, shown under the tool call. */
    turn: ChatTurn;
}

/** Where a subagent is in its life; only `running` ones can be stopped. */
export type SubagentStatus = 'running' | 'done' | 'stopped' | 'failed';

/** Durable reference to a workspace HTML file displayed in the right panel. */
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

/** Measured token & speed statistics for an assistant response. */
export interface TurnMetrics {
    promptTokens?: number;
    outputTokens?: number;
    cachedTokens?: number;
    tokensPerSecond?: number;
    promptMs?: number;
    decodeMs?: number;
}

/** Position of streamed text or a generated item within an assistant turn. */
export type TurnPart = (
    | { kind: 'content' | 'reasoning'; start: number; end: number }
    | { kind: 'toolCalls' | 'questions' | 'htmlLinks' | 'inlineHtml'; index: number }
) & {
    /** Unix ms when the part began. */
    at?: number;
};

/** One turn in a conversation (a user prompt or an assistant response). */
export interface ChatTurn {
    id: string;
    role: 'user' | 'assistant';
    /** Display order for turns recorded by timeline-aware clients. */
    parts?: TurnPart[];
    /** Raw text or Markdown content. */
    content: string;
    /** Reasoning / thinking text streamed by the model. */
    reasoning?: string;
    /** Pictures sent by the user or emitted by the assistant. */
    pictures?: ImageAttachment[];
    /** Tool calls made during this assistant turn (and their results). */
    toolCalls?: ToolCallRecord[];
    /** Questions posed by the agent during this turn. */
    questions?: QuestionRecord[];
    /** Durable HTML sidebar links emitted during this turn. */
    htmlLinks?: HtmlFileLink[];
    /** Inline HTML blocks emitted during this turn. */
    inlineHtml?: InlineHtmlBlock[];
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
    /** Non-fatal server/tool notice (e.g. tool-round limit). */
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
    /** Unsent composer contents stored alongside this conversation. */
    draft?: { text: string; pictures: ImageAttachment[] };
    /** Keyed by `${turnId}:${blockKey}`. */
    blocks: Record<string, BlockAnnotation>;
    notes: MarginNote[];
}

/** Summary metadata for a thread shown in the sidebar. */
export interface ThreadMeta {
    id: string;
    title: string;
    /** True once the user manually renamed the thread (prevents auto-title overwrite). */
    titleManual?: boolean;
    createdAt: number;
    updatedAt: number;
    /** Settled threads sort to the bottom of the active list. */
    settled?: boolean;
    archived?: boolean;
    /** Folders used by submitted turns, when indexed by the recording client. */
    usedFolders?: string[];
    /** Active working folder remembered for this thread. */
    workingFolder?: string;
    /** Harness, model and effort of the latest prompt, restored when the thread is selected. */
    harness?: string;
    model?: string;
    effort?: EffortLevel;
    /** Number of turns currently stored in the thread. */
    turnCount: number;
    /** Cached snippet of recent text for fast preview. */
    preview?: string;
}

/** Partial slice of turns delivered by `ThreadStore.loadWindow`. */
export interface ThreadWindow {
    turns: ChatTurn[];
    totalTurns: number;
    /** Zero-based index of `turns[0]` in the full thread. */
    startIndex: number;
    hasEarlier: boolean;
}

/** Search result returned by `ThreadStore.searchThreads`. */
export interface ThreadSearchHit {
    threadId: string;
    matchCount: number;
    snippet: string;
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
    /** Searches across entire stored conversations to filter the thread list. */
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

/** Runs agent turns for `ChatController`: an inference API wrapped by `makeApiHarness`, or an
 *  agent harness such as Claude Code or Codex that runs its own loop. */
export interface AgentHarness {
    /** Unique among the harnesses of a `ChatController`. */
    readonly id: string;
    /** Display name (default: `id`). */
    readonly name?: string;
    /** Static or dynamic getter for model capabilities (vision, maxContext, concurrency). */
    getCapabilities?(): ProviderCapabilities;
    /** Lists the models `AgentRunRequest.model` may name. */
    listModels?(signal?: AbortSignal): Promise<readonly ModelInfo[]>;
    /** Starts the harness's state for one conversation; called before its first run. */
    openSession(options: AgentSessionOptions): AgentSession;
    /** Completes a prompt without tools or history, e.g. to title a conversation. */
    generateText?(request: TextRequest): Promise<string>;
}

/** Setup for one conversation's `AgentSession`. */
export interface AgentSessionOptions {
    threadId: string;
    systemPrompt: string;
    /** Tools from `ToolPlugin`s, which the harness calls with `AgentRunRequest.context`. */
    tools: readonly ToolDefinition[];
}

/** One conversation as seen by an `AgentHarness`. */
export interface AgentSession {
    /** Runs one agent turn, from the user's message until the agent stops. Aborting the run's
     *  signal with a `FollowupInterrupt` lets running subagents finish first. */
    run(request: AgentRunRequest): AsyncIterable<AgentEvent>;
    /** Stops one subagent of the run in progress. */
    stopAgent?(agentId: string): void;
    close?(): void | Promise<void>;
}

/** Parameters for one agent turn. */
export interface AgentRunRequest extends Pick<InferenceRequest, 'model' | 'effort' | 'temperature' | 'maxTokens'> {
    /** The whole conversation, ending with the new user turns. */
    history: readonly ChatTurn[];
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
    /** Ends a step of the turn (a model call and its tool calls), a safe point to interrupt. */
    | { kind: 'step_end' }
    /** Non-fatal notice shown on the turn, e.g. the tool-round limit. */
    | { kind: 'notice'; text: string }
    /** Starts the subagent `agentId`, under the tool call that started it. */
    | { kind: 'agent_start'; parentToolCallId: string; name?: string; model?: string }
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
    signal: AbortSignal;
    workspace?: WorkspaceAdapter;
    /** Opens or focuses a tab in the right panel (e.g. HTML preview or file editor). */
    openPanelTab(tab: PanelTab): void;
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

/** Composable plugin providing tools, native system-prompt guidance, and optionally a workspace. */
export interface ToolPlugin {
    readonly id: string;
    tools: readonly ToolDefinition[];
    /** Guidance merged into the library's native system prompt. */
    systemPromptFragment?: string | ((ctx: { workspace?: WorkspaceAdapter }) => string);
    workspace?: WorkspaceAdapter;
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

/** Context-menu action for files in the right panel (e.g. Open in VS Code, Reveal in Explorer). */
export interface FileContextAction {
    id: string;
    label: string;
    /** Return false to hide or disable for a given path. */
    isAvailable?(path: string, workingFolder?: string): boolean;
    run(path: string, workingFolder?: string): void | Promise<void>;
}

/** Abstraction over either browser storage (Web mode) or a real folder (App mode). */
export interface WorkspaceAdapter {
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

/** Span inside plain text marked by a `TextPostProcessor` (e.g. repeated phrase). */
export interface PostProcessSpan {
    start: number;
    end: number;
    className: string;
    title?: string;
    kind: string;
}

/** Post-processor that inspects completed assistant text blocks and returns highlight spans. */
export interface TextPostProcessor {
    readonly id: string;
    process(ctx: {
        turnId: string;
        turnIndex: number;
        blockKey: string;
        text: string;
        priorAssistantTurns: readonly { id: string; index: number; content: string }[];
    }): PostProcessSpan[];
}

/** Pluggable output renderer for non-text message parts or custom blocks. */
export interface OutputPlugin {
    readonly id: string;
    renderTurnExtras?(turn: ChatTurn, ctx: {
        openHtmlLink(link: HtmlFileLink): void;
        onAnswerQuestion(questionId: string, answer: string, selectedOptions?: string[]): void;
    }): ReactNode;
}

/** Tab shown inside the right panel. */
export interface PanelTab {
    id: string;
    kind: 'html' | 'file' | 'search' | 'workspace-files' | string;
    title: string;
    /** Optional path, query, or plugin-specific payload. */
    path?: string;
    line?: number;
    query?: string;
    workingFolder?: string;
    data?: unknown;
}

/** Props passed to a custom `renderPanelTabs` tab-bar renderer. */
export interface PanelTabBarProps {
    tabs: readonly PanelTab[];
    activeTabId: string | undefined;
    onSelect(tabId: string): void;
    onClose(tabId: string): void;
}

/** Context-window fill metrics shown in the composer's `ContextMeter`. */
export interface ContextUsage {
    usedTokens: number;
    maxTokens?: number;
}

/** Style & class override for a named component part (appends `className` by default). */
export interface PartStyle {
    className?: string;
    style?: CSSProperties;
    /** Set true to replace the library's default structural class instead of appending. */
    replaceClass?: boolean;
}
