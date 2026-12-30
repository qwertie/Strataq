import type { StyleSheet } from '@loyc/hydral/css';
import type { Head } from '@loyc/hydral/react';
import { makeChatStyleSheet } from 'agentic-react-chat';

/** Styles ARC and the demo's own views on a head that can't read chat.css and demo.css. The colors
 *  come from the demo's `ChatTheme`, which `ChatConfig` gives the shell. */
export function installChatStyles(head: Head, options?: { isTerminal: boolean }) {
    head.installTheme!(makeChatStyleSheet(undefined, options));
    head.installTheme!(makeDemoSheet(options?.isTerminal));
}

const row = { display: 'flex', flexDirection: 'row', alignItems: 'center' } as const;
const column = { display: 'flex', flexDirection: 'column' } as const;

/** The parts of demo.css and site.css that matter for layout and legibility. */
function makeDemoSheet(isTerminal = false): StyleSheet {
    // Frames and vertical padding would take whole rows of a terminal
    const button = {
        ...isTerminal ? { height: 20, padding: '0 10px', borderWidth: 0 }
            : { padding: '5px 10px', border: '1px solid var(--arc-border-strong)' },
        borderRadius: 'var(--arc-radius-sm)', backgroundColor: 'var(--arc-surface-subtle)', color: 'var(--arc-text)',
    } as const;
    const barPadding = isTerminal ? '0 10px' : '10px 20px';
    return {
        '.arc-shell .demo-gate': { ...column, alignItems: 'center', rowGap: 10 },
        '.arc-shell .demo-gate Heading': {
            margin: 0, borderWidth: 0, color: 'var(--arc-text)', fontSize: '1.25em', fontWeight: 600,
        },
        '.arc-shell .demo-gate .progress': { ...column, alignSelf: 'stretch', rowGap: 6 },
        '.arc-shell .demo-btn, .arc-shell .demo-gate .btn': button,
        '.arc-shell .demo-btn-primary, .arc-shell .demo-gate .btn-primary': {
            backgroundColor: 'var(--arc-accent)', borderColor: 'var(--arc-accent)', color: 'var(--arc-accent-text)',
        },
        '.arc-shell .demo-btn:disabled': isTerminal
            ? { backgroundColor: 'var(--arc-surface-subtle)', color: 'var(--arc-text-muted)' } : { opacity: 0.45 },
        '.arc-shell .demo-error': { color: 'var(--arc-danger)' },

        '.arc-shell.demo-view': { ...column, alignItems: 'stretch' },

        '.arc-shell .demo-wizard-head': {
            ...row, columnGap: 16, padding: barPadding, borderBottom: '1px solid var(--arc-border)',
            backgroundColor: 'var(--arc-surface)',
        },
        '.arc-shell .demo-wizard-title': {
            flex: '1 1 0', minWidth: 0, overflow: 'hidden', fontWeight: 600, textOverflow: 'ellipsis',
            whiteSpace: 'nowrap',
        },
        '.arc-shell .demo-wizard-step': { color: 'var(--arc-text-muted)' },
        '.arc-shell .demo-wizard-nav': { ...row, justifyContent: 'flex-end', columnGap: 10, marginBottom: 6 },

        '.arc-shell .demo-shop-sign': {
            ...column, alignItems: 'center', padding: '20px 20px', backgroundColor: '#fffaf3', color: '#1f1a17',
        },
        '.arc-shell .demo-shop-name': { color: '#1f1a17', fontSize: '1.3em', fontWeight: 700 },
        '.arc-shell .demo-shop-chat': { alignSelf: 'center', margin: 20 },
        '.arc-shell .demo-service-chat': { ...column, flex: '1 1 0', minHeight: 0 },
        '.arc-shell .demo-talk-banner': {
            ...row, columnGap: 10, padding: barPadding, backgroundColor: '#9d2a9b', color: '#ffffff',
        },
        '.arc-shell .demo-talk-text': { ...column, flex: '1 1 0', color: '#ffffff' },
        '.arc-shell .demo-talk-title': { color: '#ffffff', fontWeight: 700 },
        '.arc-shell .demo-talk-close': { ...button, color: 'var(--arc-text)' },
        '.arc-shell .demo-simple-prompt': { ...row, columnGap: 10, padding: 10 },
        '.arc-shell .demo-simple-prompt > TextBox': { flex: '1 1 0' },

        '.arc-shell .demo-project-bar': {
            ...row, flexWrap: 'wrap', gap: isTerminal ? '0 10px' : 10, padding: barPadding,
            borderBottom: '1px solid var(--arc-border)',
            backgroundColor: 'var(--arc-surface)',
        },
        '.arc-shell .demo-project, .arc-shell .demo-dock-item': { ...button, borderColor: 'var(--arc-border)' },
        '.arc-shell .demo-project.is-current, .arc-shell .demo-dock-item.is-current': {
            borderColor: 'var(--project-color)', backgroundColor: 'var(--arc-accent-soft)', color: 'var(--arc-accent)',
        },
        // The phone frame is too narrow for conversations beside the chat
        '.arc-shell .demo-projects-main': {
            ...row, ...!isTerminal && { flexDirection: 'column-reverse' }, alignItems: 'stretch', flex: '1 1 0',
            minHeight: 0,
        },
        '.arc-shell .demo-projects-chat': { ...column, flex: '1 1 0', minWidth: 0 },
        '.arc-shell .demo-dock': {
            padding: 10,
            ...isTerminal ? { flex: '0 0 250px', borderLeft: '1px solid var(--arc-border)' }
                : { flex: '0 0 150px', borderBottom: '1px solid var(--arc-border)' },
        },
        '.arc-shell .demo-dock content': { rowGap: isTerminal ? 20 : 6 },
        '.arc-shell .demo-dock-item': {
            ...row, alignSelf: 'stretch', justifyContent: 'flex-start', columnGap: 10,
            ...isTerminal && { height: 'auto' },
        },
        '.arc-shell .demo-dock-icon': { color: 'var(--project-color)', fontWeight: 700 },
        '.arc-shell .demo-dock-text': { ...column, flex: '1 1 0', minWidth: 0 },
        '.arc-shell .demo-dock-title': { overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' },
        '.arc-shell .demo-dock-preview': {
            overflow: 'hidden', color: 'var(--arc-text-muted)', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
        },
        '.arc-shell .demo-dock-empty': { color: 'var(--arc-text-muted)' },

        '.arc-shell .demo-egg-heading': { ...row, columnGap: 6 },
    };
}
