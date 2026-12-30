import type { ArcViewModel } from '../core/ArcViewModel.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import type { ChatTurn, MarginNote, ThreadMeta } from '../types.js';

// The slots where ARC's components show an app's own elements (`ChatConfigValue.slots`), and
// the context each gives its contents. Contents must render on every head the app uses: e.g.
// `m.Span` rather than `<span>` (see Hydral's readme).
declare module '../config.js' {
    interface SlotContexts {
        /** In `LeftSidebar`, above the thread list. */
        'sidebar.top': { vm: ArcViewModel };
        /** In `LeftSidebar`, below the thread list and above its toolbar. */
        'sidebar.bottom': { vm: ArcViewModel };
        /** In `ThreadList`, at the end of each thread's row. */
        'threadList.item': { meta: ThreadMeta };
        /** In `SettingsToolbar`, after its buttons. */
        'settingsToolbar.items': { vm: ArcViewModel };
        /** In `ChatToolbar`, before and after its buttons. */
        'chatToolbar.start': { thread: ThreadViewModel };
        'chatToolbar.end': { thread: ThreadViewModel };
        /** In `ThreadTranscript`, above the first turn and below the last. */
        'transcript.top': { thread: ThreadViewModel };
        'transcript.bottom': { thread: ThreadViewModel };
        /** In `ThreadTranscript`, in a conversation with no turns, after its `emptyState`. */
        'transcript.empty': { thread: ThreadViewModel };
        /** After the user's message in a turn. */
        'turn.user': { turn: ChatTurn };
        /** After the agent's reply in a turn. */
        'turn.agent': { turn: ChatTurn };
        /** In the header of each `ToolCallCard`, after the tool's name. */
        'toolCall.header': { toolName: string };
        /** At the bottom of each `QuestionCard`. */
        'question.footer': {};
        /** Among the buttons of each margin note (`MarginNotes`). */
        'note.actions': { note: MarginNote };
        /** Among the buttons that `BlockGutter` shows beside a hovered block. */
        'gutter.buttons': {};
        /** In `PromptArea`, above the text box, and at the start and end of its toolbar. */
        'prompt.above': { thread: ThreadViewModel };
        'prompt.toolbar.start': { thread: ThreadViewModel };
        'prompt.toolbar.end': { thread: ThreadViewModel };
        /** At the bottom of `ModelPicker`'s menu. */
        'modelPicker.footer': { thread: ThreadViewModel };
        /** In `RightSidebar`, above its panes. */
        'rightSidebar.top': { thread: ThreadViewModel };
        /** At the end of `FreshRightSidebarMenu`'s list of things to open. */
        'rightSidebarMenu.items': { thread: ThreadViewModel };
        /** In `BottomTray`'s toolbar. */
        'bottomTray.toolbar': { thread: ThreadViewModel };
        /** At the top of `SettingsView`. */
        'settings.top': { vm: ArcViewModel };
    }
}

export {};
