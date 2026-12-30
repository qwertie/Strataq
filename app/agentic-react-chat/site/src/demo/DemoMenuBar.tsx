import { c, m, useHeldState, type MenuItem } from '@loyc/hydral/react';
import { reactive, type ArcViewModel } from 'agentic-react-chat';

import { MODES, PLATFORMS, THEMES, VIEWS, WIDGET_SETS, type DemoSettings } from './demo-settings.js';

/** A menu bar for the demo's window, made of Hydral's `m.MenuButton`s, so that it changes with
 *  the widget set too (demo.css flattens their buttons in each set's own way). */
export const DemoMenuBar = reactive(function DemoMenuBar(p: {
    vm: ArcViewModel;
    settings: DemoSettings;
    onChange(change: Partial<DemoSettings>): void;
    onLoadModel(): void;
}) {
    const aboutOpen = useHeldState(false);
    const thread = p.vm.active;
    const menus: readonly { label: string; items: readonly MenuItem[] }[] = [
        {
            label: 'Chat',
            items: [
                { label: 'New chat', run: () => void p.vm.newThread() },
                { label: 'Delete chat', disabled: !thread, run: () => thread && void p.vm.deleteThread(thread.id) },
                '-',
                { label: 'Load the model', run: p.onLoadModel },
            ],
        },
        {
            label: 'View',
            items: VIEWS.map(view => chooser(view.label, p.settings.view === view.id, { view: view.id })),
        },
        {
            label: 'Widgets',
            items: PLATFORMS.flatMap(({ id }, i) => [
                ...i > 0 ? ['-' as const] : [],
                ...WIDGET_SETS.filter(set => set.platform === id)
                    .map(set => chooser(set.label, p.settings.widgets === set.id, { widgets: set.id })),
            ]),
        },
        {
            label: 'Theme',
            items: [
                ...MODES.map(mode => chooser(mode.label, p.settings.mode === mode.id, { mode: mode.id })),
                '-',
                ...THEMES.map(theme => chooser(theme.label, p.settings.theme === theme.id, { theme: theme.id })),
                '-',
                chooser('Margin notes', p.settings.allowNotes, { allowNotes: !p.settings.allowNotes }),
                chooser('Easter eggs', p.settings.easterEggs, { easterEggs: !p.settings.easterEggs }),
            ],
        },
        { label: 'Help', items: [{ label: 'About this demo', run: () => aboutOpen.set(true) }] },
    ];
    return (
        <nav className="demo-menubar" aria-label="Demo menu">
            {menus.map(menu => (
                <m.MenuButton key={menu.label} className="demo-menu-btn" items={menu.items}>{menu.label}</m.MenuButton>
            ))}
            <c.Modal open={aboutOpen} title="About this demo" closeOnBackdropClick
                buttons={[{ label: 'OK', primary: true }]}>
                <c.Div className="demo-about">
                    One agentic-react-chat view model, rendered four ways: the stock AgentChat, a wizard,
                    a support chat on a shop's homepage, and a project dashboard with a custom thread
                    list. Every view is made of the library's parts and renders through Hydral widgets,
                    so swapping the widget set changes all of them at once, even into React Native
                    components or a text terminal.
                </c.Div>
            </c.Modal>
        </nav>
    );

    /** A check item that applies `change`. */
    function chooser(label: string, checked: boolean, change: Partial<DemoSettings>): MenuItem {
        return { label, checked: { get: () => checked }, run: () => p.onChange(change) };
    }
});
