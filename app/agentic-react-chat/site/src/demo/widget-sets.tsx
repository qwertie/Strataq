import {
    initUi, m, type ButtonProps, type InfoTipProps, type ModalProps, type PopupProps, type Head,
    type SwitchProps, type TextAreaProps, type TextBoxProps,
} from '@loyc/hydral/react';
import { Button, CheckBox, htmlHead, InfoTip, Modal, Popup, TextArea, TextBox } from '@loyc/hydral-html';
import type { ChatTheme } from 'agentic-react-chat';
import { useEffect, useState, type ReactNode } from 'react';

import { getWidgetSet, type WidgetSetId } from './demo-settings.js';
import { InnerHeadContext, makeSplitHead } from './split-head.js';

/** Installs the widgets of set `wanted` in Hydral's registries, which every ARC component
 *  renders through, as soon as they're loaded (all but HTML and Retro 95 load on demand), and returns
 *  the set installed and any loading error. It installs them while rendering, so components
 *  rendered next use them. The view must remount when the set changes (e.g. by its `key`), since React
 *  keeps the components it already made. */
export function useWidgetSet(wanted: WidgetSetId): { set: WidgetSetId; error?: string } {
    const [, setLoadCount] = useState(0);
    const [error, setError] = useState<string>();
    const installed = isLoaded(wanted) ? wanted : 'html';
    if (installed !== installedSet) {
        initUi({ heads: getHeads(installed) });
        installedSet = installed;
    }
    useEffect(() => {
        let isCurrent = true;
        if (!isLoaded(wanted)) {
            setError(undefined);
            load(wanted).then(() => {
                if (isCurrent) {
                    setLoadCount(count => count + 1);
                }
            }, (reason: unknown) => {
                if (isCurrent) {
                    setError(reason instanceof Error ? reason.message : String(reason));
                }
            });
        }
        return () => {
            isCurrent = false;
        };
    }, [wanted]);
    return { set: installed, error: installed === wanted ? undefined : error };
}

/** Whether set `id` renders ARC as HTML, which chat.css and demo.css can style. */
export function isHtmlSet(id: WidgetSetId): boolean {
    return getWidgetSet(id).platform === 'browser';
}

/** Wraps the chat in a 3D stage or terminal when needed, and selects the inner head for native
 *  and terminal widgets. HTML sets inherit the enclosing window's head selection. */
export function WidgetStage(p: { set: WidgetSetId; theme: ChatTheme; children: ReactNode }) {
    const Stage3d = html3d?.Stage3d;
    const Terminal = terminal?.Terminal;
    if (p.set === '3d' && Stage3d) {
        return (
            <Stage3d mode={p.theme.colorScheme === 'dark' ? 'dark' : 'light'} fallback="auto" parallaxStrength={0}
                bezel={false} showLightFixtures={false} containerDefaults={STAGE_CONTAINERS} className="demo-stage">
                {p.children}
            </Stage3d>
        );
    }
    const content = isHtmlSet(p.set) ? p.children
        : <InnerHeadContext.Provider value={true}>{p.children}</InnerHeadContext.Provider>;
    return p.set === 'terminal' && Terminal ? <Terminal theme={p.theme}>{content}</Terminal> : content;
}

/** Supplies MUI's theme and head to the demo's whole window, including its menu bar. The page's
 *  controls sit outside this wrapper so they keep the HTML head; other sets need no wrapper. */
export function WidgetTheme(p: { set: WidgetSetId; theme: ChatTheme; children: ReactNode }) {
    const MuiTheme = mui?.MuiTheme;
    return p.set === 'mui' && MuiTheme ? (
        <MuiTheme theme={p.theme}>
            <InnerHeadContext.Provider value={true}>{p.children}</InnerHeadContext.Provider>
        </MuiTheme>
    ) : p.children;
}

// "Retro 95": a partial head that replaces a few registry entries with bevelled, gray versions
// of the HTML head's widgets. Every widget that renders one of these entries changes too: e.g.
// `m.MenuButton` renders `m.Button`, and `m.Menu` and ARC's drop-downs render `c.Popup`. ARC's
// chat.css resets the HTML head's own look of ARC's buttons, so these add class names (styled in
// demo.css) rather than a Hydral theme.

function RetroButton(p: ButtonProps) {
    return <Button {...p} className={joinClasses(p.className, 'w95-btn')} />;
}

function RetroTextBox<T = string>(p: TextBoxProps<T>): ReactNode {
    return <TextBox {...p} className={joinClasses(p.className, 'w95-field')} />;
}

function RetroTextArea<T = string>(p: TextAreaProps<T>): ReactNode {
    return <TextArea {...p} className={joinClasses(p.className, 'w95-field')} />;
}

/** Switches become check boxes, as nobody had switches in 1995. */
function RetroSwitch(p: SwitchProps) {
    return <CheckBox {...p} className={joinClasses(p.className, 'w95-check')} />;
}

function RetroInfoTip(p: InfoTipProps) {
    return <InfoTip {...p} className={joinClasses(p.className, 'w95-infotip')}
        icon={p.icon ?? <m.Span className="w95-infotip-icon">?</m.Span>} />;
}

function RetroPopup(p: PopupProps) {
    return <Popup {...p} className={joinClasses(p.className, 'w95-popup')} />;
}

function RetroModal(p: ModalProps) {
    return <Modal {...p} className={joinClasses(p.className, 'w95-modal')} />;
}

const retroHead: Head = {
    e: { TextBox: RetroTextBox, TextArea: RetroTextArea, Switch: RetroSwitch },
    c: { Popup: RetroPopup, Modal: RetroModal },
    m: { Button: RetroButton, InfoTip: RetroInfoTip },
};

// The sets loaded on demand
let html3d: typeof import('@loyc/hydral-html-3d') | undefined;
let mui: typeof import('./mui-widgets.js') | undefined;
let native: typeof import('./native-widgets.js') | undefined;
let terminal: typeof import('./terminal-widgets.js') | undefined;
let installedSet: WidgetSetId | undefined;

function isLoaded(id: WidgetSetId): boolean {
    return id === '3d' ? Boolean(html3d)
        : id === 'mui' ? Boolean(mui)
        : id === 'native' ? Boolean(native)
        : id === 'terminal' ? Boolean(terminal)
        : true;
}

async function load(id: WidgetSetId) {
    if (id === '3d') {
        html3d = await import('@loyc/hydral-html-3d');
    } else if (id === 'mui') {
        mui = await import('./mui-widgets.js');
    } else if (id === 'native') {
        native = await import('./native-widgets.js');
    } else if (id === 'terminal') {
        terminal = await import('./terminal-widgets.js');
    }
}

/** Gets the heads to install for set `id`, keeping page controls on HTML when heads need
 *  separate scopes. */
function getHeads(id: WidgetSetId): Head | readonly Head[] {
    return id === 'retro' ? [htmlHead, retroHead]
        : id === '3d' && html3d ? html3d.html3dHead
        : id === 'mui' && mui ? makeSplitHead(htmlHead, mui.htmlMuiHead)
        : id === 'native' && native ? makeSplitHead(htmlHead, native.head)
        : id === 'terminal' && terminal ? makeSplitHead(htmlHead, terminal.head)
        : htmlHead;
}

/** Lit backdrops for the stage's scrolling areas only, so that the chat's panes stay flat. */
const STAGE_CONTAINERS = { splitPane: false, groupBox: false, listBox: false } as const;

function joinClasses(...names: (string | undefined)[]): string {
    return names.filter(Boolean).join(' ');
}
