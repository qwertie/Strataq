import type { StyleProperties, StyleSheet } from '@loyc/hydral/css';

import { lightTheme, themeToCssVars, type ChatTheme } from './theme.js';

/** Makes a style sheet in Hydral's style language that lays out and colors ARC's components on
 *  heads that cannot read `chat.css`, such as React Native's (`@loyc/hydral-native`) and the
 *  terminal's (`@loyc/hydral-tui`):
 *  `installTheme(makeChatStyleSheet())` once at startup, after `initUi({ heads: nativeHead })`.
 *  It translates the parts of `chat.css` that matter for layout and legibility, selecting ARC's
 *  widgets by their `arc-*` classes, and leaves out floats, pseudo-elements and animations.
 *  `theme` supplies the default `--arc-*` properties; a `ChatTheme` passed to `AgentChat` or
 *  `ChatConfig` still overrides them, but
 *  `autoTheme` doesn't work there, since these heads have no `light-dark()`. It styles only
 *  what is inside an `arc-shell` (e.g. `AgentChat`): its rules are nested in the shell's.
 *  `isTerminal` fits it to a terminal, whose smallest length is a character. */
export function makeChatStyleSheet(theme: ChatTheme = lightTheme, { isTerminal = false } = {}): StyleSheet {
    const { colorScheme: _, ...vars } = themeToCssVars({ ...lightTheme, ...theme });
    return {
        '.arc-shell': {
            ...vars,
            '--arc-right-gutter-width': '40px',
            // Hydral's own widgets (text boxes, menus, pop-ups...) in ARC's colors
            '--h-text': v('text'), '--h-muted': v('text-muted'), '--h-line': v('border-strong'),
            '--h-field': v('surface'), '--h-accent': v('accent'), '--h-accent-text': v('accent-text'),
            '--h-error': v('danger'), '--h-warning': v('warning'), '--h-background': v('bg'),
            ...row, alignItems: 'stretch', flex: '1 1 0', overflow: 'hidden',
            backgroundColor: v('bg'), color: v('text'), fontSize: v('font-size'), lineHeight: 1.5,
            ...nestInShell(getComponentRules()),
            ...isTerminal && nestInShell(getTerminalRules(), '&.arc-shell'),
        },
    };
}

/** The rules for ARC's components, which `makeChatStyleSheet` nests in the shell's rule. */
function getComponentRules(): StyleSheet {
    return {
        // The head's containers have their own color and size; ARC's inherit them, except where the
        // rules below, which come later with the same specificity, say otherwise
        'Div, FlexRow, FlexCol': { color: 'inherit', fontSize: 'inherit' },
        'Popup': { backgroundColor: v('surface-elevated'), borderColor: v('border-strong') },
        'Menu .arc-danger': { color: v('danger') },

        // Buttons
        '.arc-icon-btn': {
            extends: [plainButton], width: 28, height: 28, borderRadius: v('radius-sm'), color: v('text-muted'),
            '&:disabled': { opacity: 0.4 },
        },
        '.arc-btn': {
            extends: [plainButton], columnGap: 5, padding: '5px 11px', border: `1px solid ${v('border-strong')}`,
            borderRadius: v('radius-sm'), backgroundColor: v('surface'), color: v('text'), fontSize: '0.93em',
            whiteSpace: 'nowrap', '&:disabled': { opacity: 0.45 },
        },
        '.arc-btn-primary': { backgroundColor: v('accent'), borderColor: v('accent'), color: v('accent-text') },
        '.arc-btn-danger': { backgroundColor: v('danger'), borderColor: v('danger'), color: '#ffffff' },
        '.arc-sidebar-toggle-anchor': { position: 'absolute', top: 8, left: 8, zIndex: 20 },

        // Split panes
        '.arc-split-primary, .arc-overhang-pane': { ...column, minWidth: 0, overflow: 'hidden' },
        '.arc-overhang-pane': { backgroundColor: v('bg') },
        '.arc-overhang-divider.arc-closed': { display: 'none' },

        // LeftSidebar: search, ThreadList and SettingsToolbar
        '.arc-left-sidebar': {
            ...column, flex: '1 1 0', backgroundColor: v('surface'), borderRight: `1px solid ${v('border')}`,
        },
        '.arc-left-sidebar-head': {
            ...row, columnGap: 6, padding: '8px 8px 8px 40px', borderBottom: `1px solid ${v('border')}`,
        },
        '.arc-thread-search': {
            flex: '1 1 0', '& frame': { borderColor: v('border'), backgroundColor: v('surface-subtle') },
        },
        '.arc-thread-items': { padding: 6, '& content': { rowGap: 2 } },
        '.arc-thread-tree': { ...column, flex: '1 0 auto', rowGap: 2 },
        '.arc-thread-tree-row': { ...row, minWidth: 0 },
        '.arc-thread-push-down': { marginTop: 'auto' },
        '.arc-thread-item, .arc-thread-divider, .arc-thread-folder': { flex: '1 1 auto', minWidth: 0 },
        '.arc-thread-item': {
            ...column, rowGap: 2, padding: '7px 9px', border: '1px solid transparent', borderRadius: v('radius-sm'),
        },
        '.arc-thread-item.arc-active': { backgroundColor: v('accent-soft'), borderColor: v('accent-soft') },
        '.arc-thread-item.arc-settled': { opacity: 0.72 },
        '.arc-thread-item.arc-compact': { paddingTop: 3, paddingBottom: 3 },
        '.arc-thread-item.arc-thread-subagent': { fontSize: '0.9em' },
        // The status sits in the top right corner, beside the first line
        '.arc-thread-corner': { position: 'absolute', top: 7, right: 9 },
        '.arc-thread-item > .arc-thread-path, .arc-thread-item > .arc-thread-title': { marginRight: 64 },
        '.arc-thread-title': { extends: [ellipsis], fontSize: '0.93em', fontWeight: 500 },
        '.arc-thread-item.arc-compact .arc-thread-title': { fontWeight: 400 },
        '.arc-thread-path, .arc-thread-meta': {
            ...row, columnGap: 4, minWidth: 0, fontSize: '0.79em', color: v('text-muted'),
        },
        '.arc-thread-path-text, .arc-thread-meta > Span': { extends: [ellipsis], flexShrink: 1, minWidth: 0 },
        '.arc-thread-snippet': { extends: [ellipsis], fontSize: '0.79em', color: v('text-muted') },
        '.arc-thread-meta > .arc-thread-harness': {
            flexShrink: 0, marginLeft: 'auto', paddingLeft: 3, paddingRight: 3, borderRadius: 8,
            backgroundColor: v('surface-subtle'),
        },
        '.arc-thread-status, .arc-thread-hotkey': { fontSize: '0.79em', fontWeight: 500, color: v('text-muted') },
        '.arc-thread-status.arc-working': { color: v('accent') },
        '.arc-thread-status.arc-waiting': { color: v('text') },
        '.arc-thread-status.arc-question': { color: v('question') },
        '.arc-thread-status.arc-done': { color: v('ok') },
        '.arc-thread-status.arc-woke': { color: v('warning') },
        // Buttons that appear while the row is hovered or focused (a long press opens the context menu)
        '.arc-thread-action, .arc-thread-folder-new': { display: 'none' },
        '.arc-thread-folder': {
            extends: [plainButton], justifyContent: 'flex-start', columnGap: 6, padding: '4px 9px',
            borderRadius: v('radius-sm'), color: v('text-muted'),
        },
        '.arc-thread-folder-row': { ...row, flex: '1 1 auto', minWidth: 0 },
        '.arc-thread-folder > .arc-thread-meta': { marginLeft: 'auto' },
        '.arc-folder-icon': { width: 16, height: 16, borderRadius: 4 },
        '.arc-folder-monogram': {
            backgroundColor: 'hsl(var(--arc-folder-hue) 45% 40%)', color: '#ffffff', fontSize: 9, fontWeight: 700,
            lineHeight: '16px', textAlign: 'center',
        },
        '.arc-thread-divider': {
            extends: [plainButton], justifyContent: 'flex-start', columnGap: 4, margin: '6px 0 4px',
            padding: '1px 4px', fontSize: '0.75em', fontWeight: 600, color: v('text-muted'),
        },
        '.arc-thread-divider-count': { fontWeight: 400 },
        '.arc-settings-toolbar': {
            ...row, columnGap: 6, padding: '6px 10px', borderTop: `1px solid ${v('border')}`, fontSize: '0.86em',
            color: v('text-muted'),
        },
        '.arc-settings-toolbar .arc-back-btn': { marginLeft: 'auto' },

        // SettingsView
        '.arc-settings': { padding: 16, '& content': { rowGap: 10 } },
        '.arc-conversation-area.arc-sidebar-closed .arc-settings': { paddingTop: 40 },
        '.arc-settings-head': { ...row, justifyContent: 'space-between', marginBottom: 4 },
        '.arc-settings-title': { fontSize: '1.14em', fontWeight: 600 },
        '.arc-settings-panel': { ...column, rowGap: 14 },
        '.arc-settings-subtitle': { ...row, columnGap: 6, marginTop: 4, fontWeight: 600 },
        '.arc-setting': { ...row, justifyContent: 'space-between', columnGap: 16 },
        '.arc-setting-text': { ...column, rowGap: 2, flexShrink: 1, minWidth: 0 },
        '.arc-setting-label': { ...row, columnGap: 6, fontWeight: 500 },
        '.arc-setting-description': { fontSize: '0.86em', color: v('text-muted') },
        '.arc-setting-hint': { fontSize: '0.86em', color: v('warning') },
        '.arc-setting-controls': { ...row, columnGap: 8, marginLeft: 'auto', flexShrink: 0 },
        '.arc-setting-input': { width: 'min(260px, 45vw)' },

        // ConversationArea and ThreadTranscript
        '.arc-conversation-area': { ...column, flex: '1 1 0', minWidth: 0 },
        '.arc-block-list': { flex: '1 1 0', minHeight: 0 },
        '.arc-block-list-scroller': { '& content': { rowGap: 6, paddingRight: 4 } },
        '.arc-conversation-area.arc-sidebar-closed .arc-thread-transcript': { paddingTop: 40 },
        '.arc-chat-toolbar, .arc-chat-toolbar-buttons': { ...row },
        '.arc-chat-toolbar': { paddingLeft: v('gutter-width') },
        '.arc-empty-state': {
            margin: 'auto', padding: 24, maxWidth: 420, textAlign: 'center', color: v('text-muted'),
        },
        '.arc-load-earlier': { alignSelf: 'center', marginBottom: 4 },
        '.arc-list-block-content': { ...column, minWidth: 0, rowGap: 6 },
        '.arc-turn': { ...column, alignItems: 'stretch', gap: 6 },
        '.arc-turn-user': { alignItems: 'flex-end', paddingLeft: v('gutter-width'), paddingRight: 10 },
        '.arc-user-bubble': {
            maxWidth: '82%', padding: '10px 14px', border: `1px solid ${v('border')}`, borderRadius: v('radius'),
            backgroundColor: v('user-bg'), color: v('user-text'),
        },
        '.arc-user-actions, .arc-turn-footer': {
            ...row, columnGap: 6, fontSize: '0.79em', color: v('text-muted'),
        },
        '.arc-turn-footer': { flexWrap: 'wrap', columnGap: 10, paddingLeft: v('gutter-width') },
        '.arc-handoff, .arc-subagent-header': {
            ...row, columnGap: 8, fontSize: '0.85em', color: v('text-muted'),
        },
        '.arc-handoff': { paddingLeft: v('gutter-width') },
        '.arc-subagent': {
            ...row, columnGap: 8, marginLeft: v('gutter-width'), padding: '4px 0 4px 12px',
            borderLeft: `2px solid ${v('border-strong')}`,
        },
        '.arc-subagent-header': { flex: '1 1 0' },
        '.arc-subagent-name': { fontWeight: 600 },
        '.arc-reasoning': {
            padding: '6px 10px', borderLeft: `2px solid ${v('border-strong')}`, backgroundColor: v('surface-subtle'),
            fontSize: '0.9em', color: v('text-muted'),
        },
        '.arc-error': {
            marginLeft: v('gutter-width'), padding: '8px 10px', border: `1px solid ${v('danger')}`,
            borderRadius: v('radius-sm'), color: v('danger'),
        },
        '.arc-damage-notice': { flexShrink: 0, margin: '8px 10px' },
        '.arc-turn-error': { ...row, columnGap: 10 },

        // BlockGutter: a block between its gutter (bars and buttons) and its note gutter
        '.arc-block': { gap: 0, alignItems: 'flex-start', minWidth: 0 },
        '.arc-gutter': { width: v('gutter-width'), minHeight: 22, paddingLeft: 2, paddingRight: 4 },
        '.arc-token-bars': { gap: 1 },
        '.arc-gutter-controls': { position: 'absolute', top: 2, left: 22, gap: 2 },
        '.arc-gutter-btn': {
            extends: [plainButton], width: 18, height: 18, border: '1px solid rgba(128, 128, 128, 0.25)',
            borderRadius: 3, color: v('text-muted'),
        },
        '.arc-style-popover': {
            position: 'absolute', top: 24, left: 0, zIndex: 30, gap: 6, padding: 8, minWidth: 180,
            border: `1px solid ${v('border-strong')}`, borderRadius: v('radius-sm'),
            backgroundColor: v('surface-elevated'), boxShadow: '0 8px 24px rgba(0, 0, 0, 0.18)',
        },
        '.arc-style-section': { gap: 4, flexWrap: 'wrap' },
        '.arc-style-size-btn, .arc-style-menu-item': {
            extends: [plainButton], padding: '4px 8px', borderRadius: 4, fontSize: '0.86em',
        },
        '.arc-style-swatch': { extends: [plainButton], width: 22, height: 22, borderRadius: 11 },
        '.arc-block-body': { flex: '1 1 0', minWidth: 0, padding: '1px 4px', borderRadius: v('radius-sm') },
        '.arc-block-body.arc-size-sm': { fontSize: '0.84em' },
        '.arc-block-body.arc-size-lg': { fontSize: '1.18em' },
        '.arc-collapsed-line, .arc-block-header': { color: v('text-muted'), lineHeight: '22px' },
        '.arc-note-gutter': { width: 24, minHeight: 26 },
        '.arc-add-margin-note': { width: 24, height: 24 },
        // Margin notes go under their block's text, at the right (see NotesBelow)
        '.arc-notes-below': { gap: 0, marginTop: 4 },
        '.arc-margin-notes': { gap: 6, width: v('note-margin-width'), maxWidth: '80%' },
        '.arc-margin-note': {
            gap: 4, padding: '6px 8px', border: `1px solid ${v('border')}`, borderLeftWidth: 3,
            borderLeftColor: v('accent'), borderRadius: v('radius-sm'), backgroundColor: v('surface'),
            fontSize: '0.86em',
        },
        '.arc-margin-note-input': {
            extends: [plainField],
            '& input': { padding: 0, minHeight: 0, fontSize: 'inherit', color: v('text') },
        },
        '.arc-margin-note-actions': { justifyContent: 'flex-end', gap: 4 },
        '.arc-note-btn': { extends: [plainButton], padding: '2px 6px', borderRadius: 4, color: v('text-muted') },

        // MarkdownView
        '.arc-md-p': { marginBottom: '0.55em' },
        '.arc-md-h1': { fontSize: '2em', fontWeight: 700, margin: '0.67em 0' },
        '.arc-md-h2': { fontSize: '1.5em', fontWeight: 700, margin: '0.83em 0' },
        '.arc-md-h3': { fontSize: '1.17em', fontWeight: 700, margin: '1em 0' },
        '.arc-md-h4, .arc-md-h5, .arc-md-h6': { fontWeight: 700, margin: '1em 0' },
        '.arc-md-ul, .arc-md-ol': { margin: '0.5em 0', paddingLeft: 24 },
        '.arc-md-li': { ...row, alignItems: 'flex-start', columnGap: 6 },
        '.arc-md-li > Div': { flex: '1 1 0', minWidth: 0 },
        '.arc-md-blockquote': {
            margin: '0.5em 0', paddingLeft: 12, borderLeft: `3px solid ${v('border-strong')}`, color: v('text-muted'),
        },
        '.arc-md-hr': { margin: '0.5em 0' },
        '.arc-pre': {
            margin: '4px 0', padding: '10px 12px', border: `1px solid ${v('border')}`, borderRadius: v('radius-sm'),
            backgroundColor: v('code-bg'), fontSize: '0.9em',
        },
        '.arc-codespan': { backgroundColor: v('code-bg'), fontSize: '0.9em' },
        '.arc-md-clickable-code, .arc-path-link, .arc-md-link': { color: v('accent') },
        '.arc-plain-table-row': { gap: 0, alignItems: 'stretch' },
        '.arc-plain-table-cell': { flex: '1 1 0', padding: '6px 10px', border: `1px solid ${v('border')}` },
        '.arc-plain-table-head': { backgroundColor: v('surface-subtle'), fontWeight: 600 },
        '.arc-callout': {
            margin: '4px 0', padding: '8px 12px', borderLeft: `3px solid ${v('accent')}`,
            borderRadius: v('radius-sm'), backgroundColor: v('accent-soft'),
        },
        '.arc-callout-title': { fontWeight: 600 },

        // ToolCallCard and QuestionCard
        '.arc-tool-summary': { gap: 8, minWidth: 0, lineHeight: '22px' },
        '.arc-tool-summary > .arc-icon': { color: v('accent') },
        '.arc-tool-name': { fontWeight: 600, color: v('text') },
        '.arc-tool-status-ok': { color: v('ok') },
        '.arc-tool-status-error': { color: v('danger') },
        '.arc-tool-status-running, .arc-tool-status-pending, .arc-tool-duration, .arc-tool-truncated': {
            color: v('text-muted'),
        },
        '.arc-tool-snippet': { extends: [ellipsis], flexShrink: 1, minWidth: 0 },
        '.arc-tool-note': { marginTop: 4, fontStyle: 'italic', color: v('text-muted') },
        '.arc-tool-section-label': { marginTop: 6, fontStyle: 'italic', color: v('text-muted') },
        '.arc-question-card': {
            gap: 8, marginLeft: v('gutter-width'), padding: '12px 14px', border: `1px solid ${v('border-strong')}`,
            borderLeftWidth: 3, borderLeftColor: v('accent'), borderRadius: v('radius'),
            backgroundColor: v('surface-elevated'),
        },
        '.arc-question-harness': { borderLeftColor: v('warning') },
        '.arc-question-header': { flexWrap: 'wrap', justifyContent: 'space-between', gap: 4 },
        '.arc-question-prompt': { fontWeight: 500 },
        '.arc-question-badges': { flexWrap: 'wrap', gap: 6, fontSize: '0.86em', color: v('text-muted') },
        '.arc-question-source': {
            paddingLeft: 7, paddingRight: 7, borderRadius: 999,
            backgroundColor: v('warning-bg'), color: v('warning'),
        },
        '.arc-question-form': { gap: 8 },
        '.arc-question-options': { flexWrap: 'wrap', gap: 6 },
        '.arc-question-option.arc-question-option-selected': {
            borderColor: v('accent'), backgroundColor: v('accent-soft'), color: v('accent'),
        },
        '.arc-question-reply': { flexWrap: 'wrap', gap: 6, alignItems: 'stretch' },
        '.arc-question-input': { flex: '1 1 160px', '& frame': { minHeight: 36, borderColor: v('border-strong') } },
        '.arc-question-settled': { flexWrap: 'wrap', gap: 8, fontSize: '0.93em' },
        '.arc-question-status-label': { color: v('text-muted') },
        '.arc-question-answer': { paddingLeft: 8, paddingRight: 8, backgroundColor: v('accent-soft') },

        // PromptArea, pinned under the transcript
        '.arc-prompt-area-dock': { marginLeft: 8, marginRight: 8, marginBottom: 8 },
        '.arc-prompt-area': {
            ...column, rowGap: 6, padding: '10px 14px 12px', border: `1px solid ${v('border')}`, borderRadius: 18,
            backgroundColor: v('surface-elevated'),
        },
        '.arc-prompt-area-input': {
            extends: [plainField],
            '& input': { minHeight: 65, maxHeight: '40vh', padding: '8px 10px', fontSize: 'inherit', color: v('text') },
        },
        '.arc-prompt-area-toolbar': { ...row, flexWrap: 'wrap', gap: 8 },
        '.arc-toolbar-spacer': { marginLeft: 'auto' },
        '.arc-stop-confirm': { ...row, columnGap: 6 },
        '.arc-context-meter': { ...row, columnGap: 5, fontSize: '0.82em', color: v('text-muted') },
        '.arc-pictures-row': { ...row, flexWrap: 'wrap', gap: 6 },
        '.arc-select': {
            extends: [plainButton, plainField], height: 28, paddingLeft: 6, paddingRight: 6,
            border: `1px solid ${v('border-strong')}`, borderRadius: v('radius-sm'), backgroundColor: v('bg'),
            color: v('text'), fontSize: '0.89em',
        },
        '.arc-model-popup': {
            ...column, position: 'absolute', bottom: '100%', right: 0, zIndex: 3, marginBottom: 4, maxHeight: '50vh',
            border: `1px solid ${v('border-strong')}`, borderRadius: v('radius-sm'),
            backgroundColor: v('surface-elevated'), boxShadow: '0 8px 24px rgba(0, 0, 0, 0.18)',
        },
        '.arc-model-popup-billing': {
            padding: '4px 8px', borderBottom: `1px solid ${v('border')}`, fontSize: '0.82em', color: v('text-muted'),
        },
        '.arc-model-popup-lists': { ...row, alignItems: 'flex-end', minHeight: 0 },
        '.arc-model-popup-list': { ...column, padding: 4, borderLeft: `1px solid ${v('border')}` },
        '.arc-model-popup-harnesses': { width: 36, borderLeftWidth: 0 },
        '.arc-model-popup-models': { width: 160, flexShrink: 1 },
        '.arc-model-popup-efforts': { width: 96 },
        '.arc-model-popup-option': { extends: [ellipsis], padding: '4px 8px', borderRadius: v('radius-sm') },
        '.arc-model-popup-option.arc-selected': { backgroundColor: v('accent-soft'), color: v('accent') },
        '.arc-harness-icon': { width: 20, height: 20 },
        '.arc-harness-initials': {
            borderRadius: 10, backgroundColor: v('surface-subtle'), fontSize: 10, fontWeight: 700, lineHeight: '20px',
            textAlign: 'center',
        },
        '.arc-followups': { gap: 6, marginBottom: 6 },

        // RightSidebar and its panes
        '.arc-right-sidebar, .arc-pane-group, .arc-pane-group-body, .arc-subagent-tab': {
            ...column, flex: '1 1 0', minWidth: 0, minHeight: 0,
        },
        '.arc-right-sidebar': { backgroundColor: v('surface') },
        '.arc-pane-group-head': {
            ...row, backgroundColor: v('surface-subtle'), borderBottom: `1px solid ${v('border')}`,
        },
        '.arc-pane-group-head > .arc-tab-bar': { flex: '1 1 0', minWidth: 0, borderBottomWidth: 0 },
        '.arc-tab-bar': { '& tab:selected': { backgroundColor: v('surface'), color: v('text') } },
        '.arc-file-editor': { ...column, flex: '1 1 0' },
        '.arc-file-editor-head, .arc-subagent-tab-header': {
            ...row, columnGap: 6, padding: '6px 10px', borderBottom: `1px solid ${v('border')}`,
        },
        '.arc-fresh-sidebar-menu': { ...column, rowGap: 12, padding: 12 },
        '.arc-fresh-sidebar-menu-heading': { fontSize: '0.79em', fontWeight: 600, color: v('text-muted') },
        '.arc-fresh-sidebar-menu-item': {
            extends: [plainButton], justifyContent: 'flex-start', columnGap: 10, padding: '6px 8px',
            borderRadius: v('radius-sm'),
        },
    };
}

/** What differs in a terminal, where a row of text is 20px tall and a column 10px wide: frames that
 *  would take whole rows and columns give way to backgrounds, which also show the focus. */
function getTerminalRules(): StyleSheet {
    return {
        'Button': { outline: 'none' },
        '.arc-icon-btn, .arc-gutter-btn, .arc-note-btn, .arc-add-margin-note': {
            width: 30, height: 20, borderWidth: 0,
        },
        '.arc-btn, .arc-select': {
            height: 20, padding: '0 10px', borderWidth: 0, backgroundColor: v('surface-subtle'),
        },
        '.arc-btn-primary': { backgroundColor: v('accent') },
        '.arc-btn-danger': { backgroundColor: v('danger') },
        '.arc-btn:disabled': { backgroundColor: v('surface-subtle'), color: v('text-muted') },
        'Button:focus': { backgroundColor: v('accent'), color: v('accent-text') },
        '.arc-btn-primary:focus': { backgroundColor: v('text'), color: v('bg') },

        // The separator is a line already
        '.arc-left-sidebar': { borderRightWidth: 0 },
        '.arc-thread-items': { padding: 0, '& content': { rowGap: 20 } },
        '.arc-thread-item': { padding: '0 10px', borderWidth: 0 },
        '.arc-thread-item:focus': { textDecorationLine: 'underline' },
        '.arc-thread-corner': { top: 0, right: 10 },

        // The head gives code a background of its own
        '.arc-pre Span': { backgroundColor: 'transparent', color: 'inherit' },
        '.arc-prompt-area': { padding: '0 10px' },
        '.arc-prompt-area-input': { '& input': { padding: 0, minHeight: 40 } },
    };
}

const row: StyleProperties = { display: 'flex', flexDirection: 'row', alignItems: 'center' };
const column: StyleProperties = { display: 'flex', flexDirection: 'column' };
/** Removes the head's look from ARC's buttons, which `chat.css` styles by their classes alone.
 *  A pressed button is tinted to give feedback on touch screens too. */
const plainButton: StyleProperties = {
    flexDirection: 'row', alignItems: 'center', justifyContent: 'center', minHeight: 0, padding: 0, borderWidth: 0,
    borderRadius: 0, backgroundColor: 'transparent', boxShadow: 'none', color: 'inherit', fontSize: 'inherit',
    '&:pressed': { backgroundColor: v('surface-subtle') },
};
/** Removes the frame that the head draws around an editor's control, for ARC's editors, which
 *  `chat.css` styles as a whole by their classes. */
const plainField: StyleProperties = {
    '& frame': { minHeight: 0, borderWidth: 0, backgroundColor: 'transparent', boxShadow: 'none' },
};
const ellipsis: StyleProperties = { whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' };

/** Nests the rules of `sheet` in a rule for the shell (`shell` selects it), which puts them inside it and
 *  makes each selector more specific than the head's own rules for the same widgets. */
function nestInShell(sheet: StyleSheet, shell: `&${string}` = '&'): Record<`&${string}`, StyleProperties> {
    return Object.fromEntries(Object.entries(sheet).map(([selector, rule]) =>
        [selector.split(',').map(part => `${shell} ${part.trim()}`).join(', '), rule]));
}

/** Refers to the `--arc-` custom property `name`. */
function v(name: string): string {
    return `var(--arc-${name})`;
}
