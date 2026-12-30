import { c, m, s } from '@loyc/hydral/react';
import { getTurnText } from 'agentic-react-chat';
import type {
    ChatConfigValue, ChatTurn, SlotContexts, Slots, TextDecoration, TranscriptDecorator,
} from 'agentic-react-chat';
import { useId, type ReactNode } from 'react';

/** Easter eggs at every extension point of ARC's `ChatConfig`: its slots, icons, harness icons,
 *  Markdown renderers, output plugins and transcript decorators. Each egg's tooltip explains the
 *  extension point that put it there. Every view of the demo gets them from this one value, as
 *  each view is made of ARC's components, which all read the ambient `ChatConfig`. `asText` is for a
 *  head that can't draw SVG. */
export function makeEasterEggConfig(asText = false): ChatConfigValue {
    return {
        slots: Object.fromEntries(Object.entries(SLOT_PLACES).map(([name, place]) =>
            [name, makeEgg(`slots['${name}']`, `a place for an app's own elements ${place}`)])) as Slots,
        icons: {
            newChat: makeEgg('icons.newChat', 'the icon of the buttons that start a conversation'),
            settings: makeEgg('icons.settings', 'the icon of the button that opens the settings'),
            rightSidebar: makeEgg('icons.rightSidebar', 'the icon of the button that shows or hides the right sidebar'),
        },
        harnessIcons: {
            transformers: makeEgg('harnessIcons',
                'a set of icons that show, in the list of conversations, which agent harness runs each one'),
        },
        markdownRenderers: {
            heading: (_props, fallback) => (
                <c.Div className="demo-egg-heading">
                    {fallback()}
                    {makeEgg('markdownRenderers.heading', 'a function that replaces or adds to how headings are drawn')}
                </c.Div>
            ),
            code: (_props, fallback) => (
                <c.Div className="demo-egg-code">
                    {fallback()}
                    {makeEgg('markdownRenderers.code', 'a function that replaces or adds to how code blocks are drawn')}
                </c.Div>
            ),
        },
        outputPlugins: [{
            id: 'easter-eggs',
            renderTurnExtras: turn => turn.role === 'assistant' && makeEgg('outputPlugins',
                "a list of plugins that can each add content to a message, based on the message's data "
                + '(with renderTurnExtras)'),
        }],
        decorators: [makeFirstWordDecorator(makeEgg('decorators',
            'a list of plugins that can highlight parts of the text of a conversation, or insert elements in it'))],
    };

    /** `purpose` completes the sentence "This demonstrates the extension point X, which is...". */
    function makeEgg(field: string, purpose: string): ReactNode {
        return <Egg name={`ChatConfig.${field}`} purpose={purpose} asText={asText} />;
    }
}

/** A small decorated egg, drawn with Hydral's SVG registry so that it renders on any head. Its
 *  pattern and colors come from `name`, so each extension point has its own egg. */
export function Egg(p: { name: string; purpose: string; size?: number; asText?: boolean }) {
    const clipId = `egg${useId().replace(/[^a-zA-Z0-9]/g, '')}`;
    const hash = hashText(p.name);
    const [base, accent, extra] = PALETTES[hash % PALETTES.length]!;
    const size = p.size ?? 16;
    return (
        <m.Span className="demo-egg" role="img" aria-label={p.name}
            title={`This demonstrates the extension point \`${p.name}\`, which is ${p.purpose}.`}
            style={p.asText ? { color: accent } : undefined}>
            {p.asText ? '⬮' : (
                <m.Svg viewBox="0 0 20 26" width={size * 20 / 26} height={size}>
                    <s.Defs>
                        <s.ClipPath id={clipId}><s.Path d={EGG_PATH} /></s.ClipPath>
                    </s.Defs>
                    <s.Path d={EGG_PATH} fill={base} />
                    <s.G clipPath={`url(#${clipId})`}>
                        {drawPattern(Math.floor(hash / PALETTES.length) % 6, accent, extra)}
                    </s.G>
                    <s.Path d={EGG_PATH} fill="none" stroke="rgba(0, 0, 0, 0.28)" strokeWidth={1} />
                    <s.Ellipse cx={7} cy={8} rx={2} ry={3.2} fill="rgba(255, 255, 255, 0.55)" />
                </m.Svg>
            )}
        </m.Span>
    );
}

/** Where each slot of ARC is (see its `components/slot-names.ts`). */
const SLOT_PLACES: Readonly<Record<keyof SlotContexts, string>> = {
    'sidebar.top': 'above the list of conversations',
    'sidebar.bottom': 'below the list of conversations',
    'threadList.item': "at the end of each conversation's row in the list",
    'settingsToolbar.items': 'after the buttons of the settings toolbar',
    'chatToolbar.start': 'before the buttons of the chat toolbar',
    'chatToolbar.end': 'after the buttons of the chat toolbar',
    'transcript.top': 'above the first message of a conversation',
    'transcript.bottom': 'below the last message of a conversation',
    'transcript.empty': 'in a conversation that has no messages yet',
    'turn.user': 'after each message from the user',
    'turn.agent': 'after each reply from the agent',
    'toolCall.header': "after the tool's name in the header of each tool call",
    'question.footer': 'at the bottom of each question that the agent asks the user',
    'note.actions': 'among the buttons of each margin note',
    'gutter.buttons': 'among the buttons beside the block under the pointer',
    'prompt.above': 'above the text box of the prompt',
    'prompt.toolbar.start': 'at the start of the toolbar of the prompt',
    'prompt.toolbar.end': 'at the end of the toolbar of the prompt',
    'modelPicker.footer': "at the bottom of the model picker's menu",
    'rightSidebar.top': 'at the top of the right sidebar',
    'rightSidebarMenu.items': 'at the end of the list of things to open in the right sidebar',
    'bottomTray.toolbar': 'in the toolbar of the bottom tray',
    'settings.top': 'at the top of the settings screen',
};

const EGG_PATH = 'M10 1C5 1 1.2 9.5 1.2 16 1.2 21.5 5 25 10 25S18.8 21.5 18.8 16C18.8 9.5 15 1 10 1Z';

const SPECKLES = [[4, 10], [9, 6], [14, 11], [7, 14], [12, 18], [5, 20], [15, 16], [10, 22], [16, 22]] as const;

const PALETTES: readonly (readonly [string, string, string])[] = [
    ['#ffd6e7', '#ff4f9a', '#7c3aed'],
    ['#d9f99d', '#16a34a', '#facc15'],
    ['#bae6fd', '#0284c7', '#f97316'],
    ['#fde68a', '#dc2626', '#2563eb'],
    ['#e9d5ff', '#9333ea', '#22c55e'],
    ['#fecaca', '#0f766e', '#fde047'],
    ['#ccfbf1', '#db2777', '#4f46e5'],
];

function drawPattern(kind: number, accent: string, extra: string): ReactNode {
    switch (kind) {
        case 0: // stripes
            return <>
                <s.Rect x={0} y={9} width={20} height={2.5} fill={accent} />
                <s.Rect x={0} y={14} width={20} height={2.5} fill={extra} />
                <s.Rect x={0} y={19} width={20} height={2.5} fill={accent} />
            </>;
        case 1: // polka dots
            return <>
                {[[6, 7], [13, 9], [5, 15], [12, 16], [8, 21], [15, 21]].map(([cx, cy], i) => (
                    <s.Circle key={i} cx={cx} cy={cy} r={1.6} fill={i % 2 ? extra : accent} />
                ))}
            </>;
        case 2: // zigzag
            return <>
                <s.Polyline points="0 12 3 9 6 12 9 9 12 12 15 9 18 12 21 9" fill="none" stroke={accent}
                    strokeWidth={1.8} />
                <s.Polyline points="0 18 3 15 6 18 9 15 12 18 15 15 18 18 21 15" fill="none" stroke={extra}
                    strokeWidth={1.8} />
            </>;
        case 3: // two-tone with a wavy seam
            return <>
                <s.Path d="M0 14C4 11 6 17 10 14S16 11 20 14V26H0Z" fill={accent} />
                <s.Path d="M0 14C4 11 6 17 10 14S16 11 20 14" fill="none" stroke={extra} strokeWidth={1.4} />
            </>;
        case 4: // diamonds
            return <>
                <s.Rect x={0} y={12} width={20} height={6} fill={accent} />
                {[3, 8, 13, 18].map(x => <s.Polygon key={x} points={`${x} 12.5 ${x + 2} 15 ${x} 17.5 ${x - 2} 15`}
                    fill={extra} />)}
            </>;
        default: // speckles
            return <>
                {SPECKLES.map(([cx, cy], i) => (
                    <s.Circle key={i} cx={cx} cy={cy} r={0.9} fill={i % 3 ? accent : extra} />
                ))}
            </>;
    }
}

/** Puts `egg` after the first word of each reply. It keeps the decorations it made, as
 *  `TranscriptDecorator` asks, so that paragraphs needn't render again. */
function makeFirstWordDecorator(egg: ReactNode): TranscriptDecorator {
    const cache = new Map<string, { content: string; decorations: readonly TextDecoration[] }>();
    return {
        id: 'easter-eggs',
        decorateTranscript(ctx) {
            const result = new Map<string, readonly TextDecoration[]>();
            for (const turn of ctx.turns) {
                const decorations = turn.role === 'assistant' ? getDecorations(turn) : [];
                if (decorations.length > 0) {
                    result.set(turn.id, decorations);
                }
            }
            return result;
        },
    };

    function getDecorations(turn: ChatTurn): readonly TextDecoration[] {
        const text = getTurnText(turn);
        const word = /[A-Za-z][\w'’-]*/.exec(text);
        const content = word ? text.slice(0, word.index + word[0].length) : '';
        const cached = cache.get(turn.id);
        if (cached?.content === content) {
            return cached.decorations;
        }
        const decorations: readonly TextDecoration[] = word ? [{
            start: word.index,
            end: word.index + word[0].length,
            after: egg,
        }] : [];
        cache.set(turn.id, { content, decorations });
        return decorations;
    }
}

function hashText(text: string): number {
    let hash = 7;
    for (let i = 0; i < text.length; i++) {
        hash = (hash * 31 + text.charCodeAt(i)) >>> 0;
    }
    return hash;
}
