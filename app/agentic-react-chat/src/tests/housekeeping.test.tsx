import '@testing-library/jest-dom/vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import React from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { makeHousekeepingPrompt, makeHousekeepingPlugin } from '../plugins/housekeeping-plugin.js';
import {
    makeTriggerKinds, parseHousekeepingLines, splitEllipses,
} from '../plugins/housekeeping-parser.js';
import { HOUSEKEEPING_TRIGGERS } from '../plugins/housekeeping-triggers.js';
import { makeMemorySettingsStorage, SettingsStore } from '../store/settings-store.js';
import { getTurnText } from '../turns.js';
import type { ChatTurn, TextDecoration, TranscriptDecorationContext } from '../types.js';
import { makeTextTurn } from './turn-helpers.js';

afterEach(() => {
    cleanup();
});

const KINDS = makeTriggerKinds(HOUSEKEEPING_TRIGGERS);

describe('parseHousekeepingLines', () => {
    it('reads bulleted lines that start with a trigger, in all three quote syntaxes', () => {
        const text = [
            'Housekeeping:',
            '- Outdated: "The `cleanup` fails to trigger when `modifyDate > Date.now`...." (fixed in commit `a1b2c3`)',
            '- Done: Pretty buttons^[\'I will make tasteful styled buttons....except the web site.\'] in `file.tsx`',
            '* Waiting on you: footer colors ("Should we use the blue or purple style on the footer?")',
            '- I should reword that: "the baked panel lands itself" => "the panel manager shows `isLanded` panels"',
        ].join('\n');
        const lines = parseHousekeepingLines(text, KINDS);
        expect(lines.map(line => [line.kind, line.quotes.map(quote => quote.text)])).toEqual([
            ['outdated', ['The `cleanup` fails to trigger when `modifyDate > Date.now`....']],
            ['done', ['I will make tasteful styled buttons....except the web site.']],
            ['open', ['Should we use the blue or purple style on the footer?']],
            ['reword', ['the baked panel lands itself']],
        ]);
        expect(lines[3].quotes[0].replacement).toBe('the panel manager shows `isLanded` panels');
        const second = lines[1];
        expect(text.slice(second.start, second.end)).toBe(text.split('\n')[2]);
        expect(text.slice(second.quotes[0].start, second.quotes[0].end))
            .toBe('\'I will make tasteful styled buttons....except the web site.\'');
    });

    it('reads comma-separated quotes, escaped and curly quotes, and bold or numbered labels', () => {
        const text = [
            '- Done: "phrase 1", paraphrase^["phrase 2" and so on], other: "phrase, 3"',
            '1. **Fixed:** \'The "brainfart" was in it\'s place\', "The ""brainfart"" happened"',
            '- **Confirmed**: “curly” «guillemets»',
            '- 完了：「日本語の文」',
        ].join('\n');
        expect(parseHousekeepingLines(text, KINDS).map(line => [line.kind, line.quotes.map(quote => quote.text)]))
            .toEqual([
                ['done', ['phrase 1', 'phrase 2', 'phrase, 3']],
                ['done', ['The "brainfart" was in it\'s place', 'The "brainfart" happened']],
                ['confirmed', ['curly']],
                ['done', ['日本語の文']],
            ]);
    });

    it('ignores lines without a bullet, a known trigger or a quote where one belongs', () => {
        const text = [
            'Done: "not a bullet"',
            '- Note: "not a trigger"',
            '- Done: the "middle" of a sentence',
            '- Done with "no colon"',
        ].join('\n');
        expect(parseHousekeepingLines(text, KINDS)).toEqual([]);
    });
});

describe('splitEllipses', () => {
    it('splits a quote at ellipses, whose dots say how far they reach', () => {
        expect(splitEllipses('Start of region....end of region')).toEqual({
            fragments: ['Start of region', 'end of region'], gaps: ['paragraph'], tail: undefined,
        });
        expect(splitEllipses('...one... two…..'))
            .toEqual({ fragments: ['one', 'two'], gaps: ['sentence'], tail: 'block' });
        expect(splitEllipses('plain')).toEqual({ fragments: ['plain'], gaps: [], tail: undefined });
    });
});

describe('makeHousekeepingPlugin', () => {
    it('Regression_2026_12_6 keeps cached navigation attached to the current transcript', () => {
        const plugin = makeHousekeepingPlugin();
        const turns = [turn('a1', 'Hello there.'), turn('a2', '- Done: "Hello there"')];
        const oldContext = makeContext(turns);
        const first = plugin.decorateTranscript(oldContext);
        const currentContext = makeContext(turns);
        const current = plugin.decorateTranscript(currentContext);
        expect(current).toBe(first);
        render(<>{current.get('a1')?.find(mark => mark.after)?.after}</>);
        fireEvent.click(document.querySelector('.arc-footnote-ref')!);
        expect(currentContext.reveal).toHaveBeenCalled();
        expect(oldContext.reveal).not.toHaveBeenCalled();
    });

    it('Regression_2026_12_7 never lets ellipses extend a match into a housekeeping line', () => {
        const turns = [
            turn('a1', 'Plan text.\n- Done: "Another quote"'),
            turn('a2', '- Ignore: "Plan....."'),
        ];
        const marks = describeMarks(decorate(makeHousekeepingPlugin(), turns).get('a1') ?? [], turns[0]);
        expect(marks.some(([className, text]) => className === 'arc-hk arc-hk-outdated'
            && text.includes('- Done:'))).toBe(false);
    });

    it('skips housekeeping examples in fenced or indented code', () => {
        const fenced = [turn('a1', 'Hello there.'), turn('a2', '```md\n- Done: "Hello there"\n```')];
        expect(decorate(makeHousekeepingPlugin(), fenced).get('a1')).toBeUndefined();
        const indented = [turn('a1', 'Hello there.'), turn('a2', 'For example:\n\n    - Done: "Hello there"')];
        expect(decorate(makeHousekeepingPlugin(), indented).get('a1')).toBeUndefined();
    });

    it('Regression_2026_12_9 recognizes tables whose rows have no leading pipe', () => {
        const turns = [
            turn('a1', 'A | B\n---|---\nfirst | second\nthird | fourth\n\nAfter the table.'),
            turn('a2', '- Done: "first....."'),
        ];
        expect(describeMarks(decorate(makeHousekeepingPlugin(), turns).get('a1') ?? [], turns[0])).toEqual([
            ['arc-hk arc-hk-done', 'first | second\nthird | fourth'],
        ]);
    });

    it('Regression_2026_12_2 stops paragraph ellipses at CRLF paragraph breaks', () => {
        const turns = [
            turn('a1', 'First paragraph here.\r\n\r\nSecond paragraph here.'),
            turn('a2', '- Done: "First...."'),
        ];
        expect(describeMarks(decorate(makeHousekeepingPlugin(), turns).get('a1') ?? [], turns[0])).toEqual([
            ['arc-hk arc-hk-done', 'First paragraph here.'],
        ]);
    });

    it('Regression_2026_12_3 refreshes the tooltip when the final trigger line grows', () => {
        const plugin = makeHousekeepingPlugin();
        const turns = [turn('a1', 'Hello there.'), turn('a2', '- Done: "Hello there"')];
        decorate(plugin, turns);
        const more = [turns[0], turn('a2', '- Done: "Hello there" (fixed in abc123)')];
        const marks = decorate(plugin, more).get('a1') ?? [];
        render(<>{marks.find(mark => mark.after)?.after}</>);
        fireEvent.mouseEnter(document.querySelector('.arc-footnote-ref')!);
        expect(screen.getByRole('tooltip')).toHaveTextContent('(fixed in abc123)');
    });

    it('marks quoted text by kind, to the end of its sentence, paragraph or block, with a footnote', () => {
        const turns = [
            turn('a1', [
                'The cleanup fails when stale. It retries forever. More here.',
                '',
                'I will make buttons. They are pretty.',
                '',
                '- Step one of the plan',
                '- Step two',
                '',
                'After the list.',
            ].join('\n')),
            turn('a2', [
                'Housekeeping:',
                '- Outdated: "The cleanup fails...."',
                '- Done: "I will make..."',
                '- Not done: "Step one....."',
            ].join('\n')),
        ];
        const marks = decorate(makeHousekeepingPlugin(), turns).get('a1') ?? [];
        expect(describeMarks(marks, turns[0])).toEqual([
            ['arc-hk arc-hk-outdated', 'The cleanup fails when stale. It retries forever. More here.'],
            ['arc-hk arc-hk-done', 'I will make buttons.'],
            ['arc-hk arc-hk-open', 'Step one of the plan\n- Step two'],
        ]);
        render(<>{marks.map((mark, i) => <React.Fragment key={i}>{mark.after}</React.Fragment>)}</>);
        expect(document.querySelectorAll('.arc-footnote-ref')).toHaveLength(3);
    });

    it('reaches the end of a code block or table with five dots', () => {
        const fence = '```';
        const turns = [
            turn('a1', [
                'Intro', '', `${fence}ts`, 'const a = 1;', 'const b = 2;', fence, '',
                '| A | B |', '|---|---|', '| x1 | y1 |', '| x2 | y2 |', '', 'Tail text.',
            ].join('\n')),
            turn('a2', '- Outdated: "const a = 1;....."\n- Done: "x1....."'),
        ];
        expect(describeMarks(decorate(makeHousekeepingPlugin(), turns).get('a1') ?? [], turns[0])).toEqual([
            ['arc-hk arc-hk-outdated', `const a = 1;\nconst b = 2;\n${fence}`],
            ['arc-hk arc-hk-done', 'x1 | y1 |\n| x2 | y2 |'],
        ]);
    });

    it('matches the first part of a quote loosely where matching it exactly leads nowhere', () => {
        const turns = [turn('a1', 'Start wrong. start right.'), turn('a2', '- Done: "Start...right"')];
        expect(describeMarks(decorate(makeHousekeepingPlugin(), turns).get('a1') ?? [], turns[0])).toEqual([
            ['arc-hk arc-hk-done', 'start right'],
        ]);
    });

    it('skips text within a scope for dots in the middle, and finds nothing beyond it', () => {
        const turns = [
            turn('a1', 'Start of region, some text, end of region. Next sentence.\n\nOther paragraph end.'),
            turn('a2', '- Ignore: "Start of region...end of region"\n- Ignore: "Next sentence....Other paragraph"'),
        ];
        const decorations = decorate(makeHousekeepingPlugin(), turns);
        expect(describeMarks(decorations.get('a1') ?? [], turns[0])).toEqual([
            ['arc-hk arc-hk-outdated', 'Start of region, some text, end of region'],
        ]);
        expect(describeMarks(decorations.get('a2') ?? [], turns[1]).map(([className]) => className)).toEqual([
            'arc-hk-quote', 'arc-hk-quote arc-hk-missing',
        ]);
    });

    it('marks every match, and lets later marks win where they overlap', () => {
        const turns = [
            turn('a1', 'I am the pancake master of the world.'),
            turn('a2', 'I am the pancake master of the world, again.'),
            turn('a3', '- Disregard: "I am the pancake master"\n- Confirmed: "master of the world"'),
        ];
        const decorations = decorate(makeHousekeepingPlugin(), turns);
        const marks = decorations.get('a1') ?? [];
        expect(describeMarks(marks, turns[0])).toEqual([
            ['arc-hk arc-hk-outdated', 'I am the pancake '],
            ['arc-hk arc-hk-confirmed', 'master of the world'],
        ]);
        expect(describeMarks(decorations.get('a2') ?? [], turns[1])).toHaveLength(2);
        // A footnote after each mark, in the order of the marks
        const footnotes = marks.filter(mark => mark.after !== undefined);
        expect(footnotes.map(mark => getTurnText(turns[0]).slice(mark.start, mark.end))).toEqual([
            'I am the pancake master', 'master of the world',
        ]);
        render(<>{footnotes[0].after}</>);
        fireEvent.mouseEnter(document.querySelector('.arc-footnote-ref')!);
        expect(screen.getByRole('tooltip')).toHaveTextContent('Disregard: "I am the pancake master"');
        expect(screen.getByRole('tooltip')).toHaveTextContent('Match 1 of 2');
    });

    it('scrolls from a footnote to its line, and from a quote to what it marks', () => {
        const turns = [turn('a1', 'Hello there, world.'), turn('a2', '- Done: "Hello there"')];
        const ctx = makeContext(turns);
        const decorations = makeHousekeepingPlugin().decorateTranscript(ctx);
        const footnote = decorations.get('a1')!.find(mark => mark.after)!;
        const quote = decorations.get('a2')![0];
        expect(quote.after).toBeUndefined();
        render(<>{footnote.after}</>);
        fireEvent.click(document.querySelector('.arc-footnote-ref')!);
        expect(ctx.reveal).toHaveBeenLastCalledWith('a2', quote.id);
        quote.onClick?.();
        expect(ctx.reveal).toHaveBeenLastCalledWith('a1', footnote.id);
    });

    it('shows a rewording instead of the text, but never in user messages', () => {
        const turns = [
            turn('u1', 'the baked panel lands itself', 'user'),
            turn('a1', 'Here the baked panel lands itself.'),
            turn('a2', '- Reword: "the baked panel lands itself" => "the panel manager shows it"'),
        ];
        const decorations = decorate(makeHousekeepingPlugin(), turns);
        const replaced = (decorations.get('a1') ?? []).find(mark => mark.replacement !== undefined)!;
        expect(getTurnText(turns[1]).slice(replaced.start, replaced.end)).toBe('the baked panel lands itself');
        render(<>{replaced.replacement}</>);
        expect(screen.getByText('the panel manager shows it')).toBeInTheDocument();
        expect(decorations.get('u1')).toBeUndefined();
    });

    it('marks user messages unless the setting is off', () => {
        const turns = [
            turn('u1', 'Please add a dark mode toggle.', 'user'),
            turn('a1', '- Done: "add a dark mode toggle"'),
        ];
        const plugin = makeHousekeepingPlugin();
        expect(describeMarks(decorate(plugin, turns).get('u1') ?? [], turns[0])).toHaveLength(1);
        const settings = new SettingsStore(makeMemorySettingsStorage());
        settings.set('housekeeping.userTurns', false);
        expect(plugin.decorateTranscript(makeContext(turns, { settings })).get('u1')).toBeUndefined();
    });

    it('explains what it could not find, suggesting the closest text, which it can mark instead', () => {
        const turns = [
            turn('a1', 'Hello. I\'ll make tasteful styled buttons for the app.'),
            turn('a2', '- Done: "I will make tasteful styled buttons"'),
        ];
        const plugin = makeHousekeepingPlugin();
        const ctx = makeContext(turns, { hasEarlierTurns: true });
        const quote = plugin.decorateTranscript(ctx).get('a2')![0];
        expect(quote.className).toBe('arc-hk-quote arc-hk-missing');
        render(<>{quote.after}</>);
        fireEvent.mouseEnter(document.querySelector('.arc-infotip')!);
        const tip = screen.getByRole('tooltip');
        expect(tip).toHaveTextContent('Not found in the loaded turns');
        expect(tip).toHaveTextContent('Closest: "I\'ll make tasteful styled buttons"');

        fireEvent.click(screen.getByRole('button', { name: 'Ask agent to try again' }));
        expect(ctx.send).toHaveBeenCalledWith(expect.stringContaining('"I will make tasteful styled buttons"'));
        fireEvent.click(screen.getByRole('button', { name: 'Load earlier turns' }));
        expect(ctx.loadEarlierTurns).toHaveBeenCalled();

        act(() => fireEvent.click(screen.getByRole('checkbox', { name: 'Mark closest instead' })));
        const marks = plugin.decorateTranscript(ctx).get('a1') ?? [];
        expect(describeMarks(marks, turns[0])).toEqual([['arc-hk arc-hk-done', 'I\'ll make tasteful styled buttons']]);
    });

    it('reads only the finished lines of the turn being written, and keeps decorations while nothing changes', () => {
        const plugin = makeHousekeepingPlugin();
        const done = [turn('a1', 'Hello there.'), turn('a2', '- Done: "Hello there"\n- Done: "Hel')];
        const first = plugin.decorateTranscript(makeContext(done, { isStreaming: true }));
        expect(describeMarks(first.get('a1') ?? [], done[0])).toHaveLength(1);
        expect(first.get('a2')).toHaveLength(1);
        const again = plugin.decorateTranscript(makeContext(done, { isStreaming: true }));
        expect(again.get('a1')).toBe(first.get('a1'));
    });
});

describe('makeHousekeepingPrompt', () => {
    it('teaches the triggers of the UI language, and English ones for conversations in English', () => {
        const english = makeHousekeepingPrompt('en');
        expect(english).toContain('Outdated, Irrelevant, Ignore');
        expect(english).not.toContain('Superceded');
        const german = makeHousekeepingPrompt('de');
        expect(german).toContain('Veraltet, Irrelevant, Ignorieren');
        expect(german).toContain('If the conversation is in English');
        expect(german).toContain('Outdated, Irrelevant, Ignore');
        expect(makeHousekeepingPrompt('de-AT')).toBe(german);
    });

    it('has no trigger of two kinds', () => {
        const kinds = new Map<string, string>();
        for (const triggers of Object.values(HOUSEKEEPING_TRIGGERS)) {
            for (const [kind, words] of Object.entries(triggers)) {
                for (const word of words) {
                    expect(kinds.get(word.toLowerCase()) ?? kind).toBe(kind);
                    kinds.set(word.toLowerCase(), kind);
                }
            }
        }
    });
});

function turn(id: string, content: string, role: ChatTurn['role'] = 'assistant'): ChatTurn {
    return makeTextTurn(role, content, id);
}

function decorate(
    plugin: ReturnType<typeof makeHousekeepingPlugin>,
    turns: readonly ChatTurn[],
): ReadonlyMap<string, readonly TextDecoration[]> {
    return plugin.decorateTranscript(makeContext(turns));
}

/** Gets the class and text of the decorations that have a class. */
function describeMarks(decorations: readonly TextDecoration[], of: ChatTurn): [string, string][] {
    return decorations.filter(mark => mark.className)
        .map(mark => [mark.className!, getTurnText(of).slice(mark.start, mark.end)]);
}

function makeContext(
    turns: readonly ChatTurn[],
    overrides: Partial<TranscriptDecorationContext> = {},
): TranscriptDecorationContext {
    return {
        threadId: 'thread',
        turns,
        firstTurnIndex: 0,
        hasEarlierTurns: false,
        isStreaming: false,
        settings: new SettingsStore(makeMemorySettingsStorage()),
        reveal: vi.fn(),
        loadEarlierTurns: vi.fn(async () => undefined),
        send: vi.fn(),
        ...overrides,
    };
}
