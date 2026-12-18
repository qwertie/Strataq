import '@testing-library/jest-dom/vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { Lexer } from 'marked';
import React from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { ChatConfig } from '../config.js';
import { BlockGutter, computeHiddenBars, sumHiddenSizes } from '../output/BlockGutter.js';
import { InlineHtmlFrame } from '../output/InlineHtmlFrame.js';
import { MarginNotes } from '../output/MarginNotes.js';
import { getMarkdownTableColumnWidths, MarkdownTable } from '../output/MarkdownTable.js';
import { MarkdownView } from '../output/MarkdownView.js';
import { QuestionCard } from '../output/QuestionCard.js';
import { makeRepeatDetector } from '../output/repeat-detector.js';
import { measureToolSize, ToolCallCard } from '../output/ToolCallCard.js';
import { findWorkGroups, formatWorkDuration } from '../output/work-groups.js';
import type {
    ChatTurn, MarginNote, ParsedMarkdownTable, QuestionRecord, ToolCallRecord, TurnPart,
} from '../types.js';

afterEach(() => {
    cleanup();
    vi.useRealTimers();
});

describe('makeRepeatDetector', () => {
    it('detects long repeated phrases across multiple prior assistant turns with earliest turn tooltip', () => {
        const detector = makeRepeatDetector();
        const prior = [
            {
                id: 't1',
                index: 0,
                content: 'Remember to always validate user inputs before passing them to the query builder.',
            },
            {
                id: 't2',
                index: 2,
                content: 'Also remember to always validate user inputs before passing them to the query builder. '
                    + 'Separately, inspect every network error code carefully before retrying.',
            },
        ];

        const text = 'Note: Always validate user inputs before passing them to the query builder! '
            + 'Later on you should inspect every network error code carefully before retrying in production.';
        const spans = detector.process({
            turnId: 't3',
            turnIndex: 4,
            blockKey: 'b0',
            text,
            priorAssistantTurns: prior,
        });

        expect(spans).toHaveLength(2);
        expect(text.slice(spans[0].start, spans[0].end)).toBe(
            'Always validate user inputs before passing them to the query builder',
        );
        expect(spans[0].className).toBe('arc-repeat');
        expect(spans[0].title).toBe('Repeated from turn 1');

        expect(text.slice(spans[1].start, spans[1].end)).toBe(
            'inspect every network error code carefully before retrying',
        );
        expect(spans[1].title).toBe('Repeated from turn 3');
        expect(spans[0].end).toBeLessThanOrEqual(spans[1].start);
    });

    it('ignores short overlaps below minWords or minChars', () => {
        const detector = makeRepeatDetector({ minWords: 7, minChars: 35 });
        const prior = [
            { id: 't1', index: 0, content: 'This short phrase repeats. One two three four five six seven.' },
        ];

        const shortPhrase = detector.process({
            turnId: 't2',
            turnIndex: 1,
            blockKey: 'b0',
            text: 'This short phrase repeats here.',
            priorAssistantTurns: prior,
        });
        expect(shortPhrase).toEqual([]);

        const shortChars = detector.process({
            turnId: 't2',
            turnIndex: 1,
            blockKey: 'b1',
            text: 'One two three four five six seven.',
            priorAssistantTurns: prior,
        });
        expect(shortChars).toEqual([]);
    });
});

describe('computeHiddenBars', () => {
    it('computes exact bar widths, heights, gaps, and wrapping at 49px', () => {
        expect(computeHiddenBars(0)).toEqual([]);
        expect(computeHiddenBars(-50)).toEqual([]);

        expect(computeHiddenBars(5)).toEqual([
            { widthPx: 2, heightPx: 4, gapTopPx: 0 },
        ]);
        expect(computeHiddenBars(400)).toEqual([
            { widthPx: 10, heightPx: 4, gapTopPx: 0 },
        ]);
        expect(computeHiddenBars(1960)).toEqual([
            { widthPx: 49, heightPx: 4, gapTopPx: 0 },
        ]);
        expect(computeHiddenBars(2000)).toEqual([
            { widthPx: 49, heightPx: 4, gapTopPx: 0 },
            { widthPx: 1, heightPx: 4, gapTopPx: 1 },
        ]);
        expect(computeHiddenBars(4800)).toEqual([
            { widthPx: 49, heightPx: 4, gapTopPx: 0 },
            { widthPx: 49, heightPx: 4, gapTopPx: 1 },
            { widthPx: 22, heightPx: 4, gapTopPx: 1 },
        ]);
    });

    it('shrinks bars to 3px when there are more than 4 rows', () => {
        expect(computeHiddenBars(7840).map(row => row.heightPx)).toEqual([4, 4, 4, 4]);
        expect(computeHiddenBars(8000).map(row => row.heightPx)).toEqual([3, 3, 3, 3, 3]);
    });
});

describe('MarkdownView', () => {
    it('memoizes sealed earlier blocks so they never re-render while later blocks stream', () => {
        const codespanSpy = vi.fn(({ text }: { text: string }, fallback: () => React.ReactNode) => fallback());
        const renderers = { codespan: codespanSpy };

        const { rerender } = render(
            <MarkdownView
                text={'First sealed paragraph with `alpha`.\n\nSecond paragraph starts'}
                streaming
                streamRenderIntervalMs={0}
                turnId="t1"
                turnIndex={0}
                renderers={renderers}
            />,
        );

        expect(codespanSpy.mock.calls.filter(([arg]) => arg.text === 'alpha')).toHaveLength(1);

        rerender(
            <MarkdownView
                text={'First sealed paragraph with `alpha`.\n\nSecond paragraph starts growing with `beta`'}
                streaming
                streamRenderIntervalMs={0}
                turnId="t1"
                turnIndex={0}
                renderers={renderers}
            />,
        );

        rerender(
            <MarkdownView
                text={
                    'First sealed paragraph with `alpha`.\n\n'
                    + 'Second paragraph starts growing with `beta` and `gamma`.'
                }
                streaming={false}
                streamRenderIntervalMs={0}
                turnId="t1"
                turnIndex={0}
                renderers={renderers}
            />,
        );

        expect(codespanSpy.mock.calls.filter(([arg]) => arg.text === 'alpha')).toHaveLength(1);
        expect(codespanSpy.mock.calls.filter(([arg]) => arg.text === 'beta').length).toBeGreaterThanOrEqual(1);
        expect(codespanSpy.mock.calls.filter(([arg]) => arg.text === 'gamma')).toHaveLength(1);
    });

    it('fades in streamed text every 100ms and renders it as Markdown every 500ms or after a newline', () => {
        vi.useFakeTimers();
        vi.setSystemTime(0);
        const view = (text: string, streaming = true) => (
            <MarkdownView text={text} streaming={streaming} turnId="t1" turnIndex={0} />
        );
        const { container, rerender } = render(view('Hello'));
        const paragraphs = () => [...container.querySelectorAll('.arc-md-p')];
        const fresh = () => [...container.querySelectorAll('.arc-md-fresh')].map(el => el.textContent);
        const advance = (ms: number) => act(() => {
            vi.advanceTimersByTime(ms);
        });

        advance(50);
        rerender(view('Hello **wor'));
        expect(fresh()).toEqual([]);
        advance(50);
        expect(fresh()).toEqual([' **wor']);
        advance(50);
        rerender(view('Hello **world**'));
        advance(50);
        expect(fresh()).toEqual([' **wor', 'ld**']);
        expect(paragraphs()[0]).toContainElement(container.querySelector('.arc-md-fresh'));

        advance(300);
        expect(fresh()).toEqual([]);
        expect(paragraphs()[0].querySelector('strong')).toHaveTextContent('world');

        rerender(view('Hello **world**\n\nNext'));
        expect(paragraphs()).toHaveLength(2);
        rerender(view('Hello **world**\n\nNext part.\n\n'));
        rerender(view('Hello **world**\n\nNext part.\n\nThird'));
        expect(fresh()).toEqual(['Third']);
        expect(paragraphs()).toHaveLength(3);
        expect(paragraphs()[2]).toHaveTextContent('Third');

        rerender(view('Hello **world**\n\nNext part.\n\nThird *one*', false));
        expect(fresh()).toEqual([]);
        expect(paragraphs()[2].querySelector('em')).toHaveTextContent('one');
    });

    it('re-lexes only the last block and renders only the new rows of a streaming table', () => {
        const lexer = vi.spyOn(Lexer, 'lex');
        const codespan = vi.fn((_: { text: string }, fallback: () => React.ReactNode) => fallback());
        const renderers = { codespan };
        const view = (text: string) => (
            <MarkdownView text={text} streaming streamRenderIntervalMs={0} turnId="t1" turnIndex={0}
                renderers={renderers} />
        );
        const table = 'Intro.\n\n| A |\n|---|\n| `one` |\n';
        const { rerender } = render(view(table));
        rerender(view(`${table}| \`two\` |\n`));
        expect(lexer.mock.lastCall?.[0]).toBe('| A |\n|---|\n| `one` |\n| `two` |\n');
        expect(codespan.mock.calls.map(([arg]) => arg.text)).toEqual(['one', 'two']);
        lexer.mockRestore();
    });

    it('Regression_2026_12_10 parses appended text like a fresh parse', () => {
        expectLikeFreshParse(Array(6).fill('a').join('\r\n\r\n'), Array(6).fill('a').join('\r\n\r\n') + 'b');
        expectLikeFreshParse('hello\n***', 'hello\n***world***');
        expectLikeFreshParse('> [ref]: /url\n\n[ref]', '> [ref]: /url\n\n[ref] more');

        function expectLikeFreshParse(before: string, after: string) {
            const view = (text: string, streaming: boolean) => (
                <MarkdownView text={text} streaming={streaming} streamRenderIntervalMs={0} turnId="t1" turnIndex={0} />
            );
            const { container, rerender } = render(view(before, true));
            rerender(view(after, false));
            expect(container.innerHTML).toBe(render(view(after, false)).container.innerHTML);
            cleanup();
        }
    });

    it('Regression_2026_12_11 drops retracted spans and keeps spans out of open code fences', () => {
        vi.useFakeTimers();
        vi.setSystemTime(0);
        const view = (text: string) => <MarkdownView text={text} streaming turnId="t1" turnIndex={0} />;
        const { container, rerender } = render(view('Hello'));
        const fresh = () => container.querySelector('.arc-md-fresh');
        rerender(view('Hello world'));
        act(() => {
            vi.advanceTimersByTime(100);
        });
        expect(fresh()).toHaveTextContent('world');
        rerender(view('Hello'));
        expect(fresh()).toBeNull();

        rerender(view('```\n\n'));
        rerender(view('```\n\nhello'));
        act(() => {
            vi.advanceTimersByTime(100);
        });
        expect(fresh()).toBeNull();
    });

    it('Regression_2026_12_12 gives cached table rows the current callbacks', () => {
        const view = (onClickSymbol: (symbol: string) => void) => (
            <MarkdownView text={'| A |\n|---|\n| `symbol` |\n'} streaming turnId="t1" turnIndex={0}
                onClickSymbol={onClickSymbol} />
        );
        const second = vi.fn();
        const { rerender } = render(view(vi.fn()));
        rerender(view(second));
        fireEvent.click(screen.getByText('symbol'));
        expect(second).toHaveBeenCalledWith('symbol');
    });

    it('passes ParsedMarkdownTable to custom renderers.table (including via ChatConfig)', () => {
        let captured: ParsedMarkdownTable | undefined;
        const markdown = [
            '| Name | Score |',
            '| :--- | ---: |',
            '| **Ada** | 99 |',
            '| Alan | 95 |',
        ].join('\n');

        render(
            <ChatConfig
                markdownRenderers={{
                    table: (parsed, fallback) => {
                        captured = parsed;
                        return <div data-testid="custom-table">{fallback()}</div>;
                    },
                }}
            >
                <MarkdownView text={markdown} turnId="t1" turnIndex={0} />
            </ChatConfig>,
        );

        expect(screen.getByTestId('custom-table')).toBeInTheDocument();
        expect(captured).toBeDefined();
        expect(captured!.headers.map(h => h.raw)).toEqual(['Name', 'Score']);
        expect(captured!.align).toEqual(['left', 'right']);
        expect(captured!.rows).toHaveLength(2);
        expect(captured!.rows[0].map(c => c.raw)).toEqual(['**Ada**', '99']);
        expect(captured!.rows[1].map(c => c.raw)).toEqual(['Alan', '95']);
        expect(screen.getByText('Ada').tagName).toBe('STRONG');
    });

    it('renders GitHub alerts, fenced directives, and <details> collapsed by default', () => {
        const markdown = [
            '> [!TIP]',
            '> Use memoized blocks for fast streaming.',
            '',
            '> [!WARNING]',
            '> Avoid mutating history in place.',
            '',
            '<details><summary>Inspect trace</summary>',
            '',
            'Hidden diagnostic trace body.',
            '',
            '</details>',
            '',
            ':::details More info',
            'Directive details body.',
            ':::',
        ].join('\n');

        const { container } = render(
            <MarkdownView text={markdown} turnId="t1" turnIndex={0} />,
        );

        expect(container.querySelector('[data-callout="tip"]')).toHaveTextContent(
            'Use memoized blocks for fast streaming.',
        );
        expect(container.querySelector('[data-callout="warning"]')).toHaveTextContent(
            'Avoid mutating history in place.',
        );

        const detailsEls = container.querySelectorAll('details');
        expect(detailsEls).toHaveLength(2);
        expect(detailsEls[0].open).toBe(false);
        expect(detailsEls[0]).toHaveTextContent('Inspect trace');
        expect(detailsEls[0]).toHaveTextContent('Hidden diagnostic trace body.');
        expect(detailsEls[1].open).toBe(false);
        expect(detailsEls[1]).toHaveTextContent('More info');
        expect(detailsEls[1]).toHaveTextContent('Directive details body.');
    });

    it('invokes onClickPath and onClickSymbol for path-like and symbol-like codespans and plain paths', () => {
        const onClickPath = vi.fn();
        const onClickSymbol = vi.fn();
        const markdown = 'Open `src/foo.ts`, `Foo.cs:42`, `./bar.js`, `Foo`, '
            + '`MyClass.method`, `Foo.cs`, and plain src/plain.ts.';

        render(
            <MarkdownView
                text={markdown}
                turnId="t1"
                turnIndex={0}
                onClickPath={onClickPath}
                onClickSymbol={onClickSymbol}
            />,
        );

        fireEvent.click(screen.getByText('src/foo.ts'));
        fireEvent.click(screen.getByText('Foo.cs:42'));
        fireEvent.click(screen.getByText('./bar.js'));
        fireEvent.click(screen.getByText('src/plain.ts'));
        expect(onClickPath).toHaveBeenCalledWith('src/foo.ts');
        expect(onClickPath).toHaveBeenCalledWith('Foo.cs:42');
        expect(onClickPath).toHaveBeenCalledWith('./bar.js');
        expect(onClickPath).toHaveBeenCalledWith('src/plain.ts');

        fireEvent.click(screen.getByText('Foo'));
        fireEvent.click(screen.getByText('MyClass.method'));
        fireEvent.click(screen.getByText('Foo.cs'));
        expect(onClickSymbol).toHaveBeenCalledWith('Foo');
        expect(onClickSymbol).toHaveBeenCalledWith('MyClass.method');
        expect(onClickSymbol).toHaveBeenCalledWith('Foo.cs');
    });

    it('applies postProcessors to completed blocks and skips active streaming blocks', () => {
        const detector = makeRepeatDetector();
        const phrase = 'This exact sentence was already stated in the previous assistant response.';
        const prior = [{ id: 't0', index: 0, content: phrase }];

        const { container, rerender } = render(
            <MarkdownView
                text={phrase}
                streaming
                turnId="t1"
                turnIndex={1}
                priorAssistantTurns={prior}
                postProcessors={[detector]}
            />,
        );
        expect(container.querySelector('.arc-repeat')).toBeNull();

        rerender(
            <MarkdownView
                text={phrase}
                streaming={false}
                turnId="t1"
                turnIndex={1}
                priorAssistantTurns={prior}
                postProcessors={[detector]}
            />,
        );
        const span = container.querySelector('.arc-repeat');
        expect(span).not.toBeNull();
        expect(span).toHaveAttribute('title', 'Repeated from turn 1');
    });

    it('shows footnote definitions collapsed in place and their notes on hovering a reference', () => {
        const markdown = [
            'Water boils at 100 °C.[^1] Labels can be words.[^boil]',
            '',
            '[^1]: At 1 atm of **pressure**.',
            '[^boil]: First line',
            '    continues here.',
        ].join('\n');
        const { container } = render(<MarkdownView text={markdown} turnId="t1" turnIndex={0} />);

        const defs = [...container.querySelectorAll<HTMLDetailsElement>('details.arc-footnote')];
        expect(defs.map(d => d.open)).toEqual([false, false]);
        expect(defs[0].querySelector('summary')).toHaveTextContent('1');
        expect(defs[0].querySelector('.arc-footnote-body')).toHaveTextContent('At 1 atm of pressure.');
        expect(defs[1].querySelector('summary')).toHaveTextContent('boil');
        expect(defs[1].querySelector('.arc-footnote-body')).toHaveTextContent('First line continues here.');
        const refs = [...container.querySelectorAll('.arc-footnote-ref')];
        expect(refs.map(r => r.textContent)).toEqual(['1', 'boil']);
        expect(container.querySelector('.arc-footnote-popover')).toBeNull();

        fireEvent.mouseEnter(refs[0]);
        expect(screen.getByRole('tooltip')).toHaveTextContent('At 1 atm of pressure.');
        expect(screen.getByRole('tooltip').querySelector('strong')).toHaveTextContent('pressure');
    });

    it('keeps a footnote reference as plain text until its definition streams in', () => {
        const view = (text: string) => (
            <MarkdownView text={text} streaming streamRenderIntervalMs={0} turnId="t1" turnIndex={0} />
        );
        const intro = 'Claim.[^n] More.\n\n';
        const { container, rerender } = render(view(intro));
        expect(container.querySelector('.arc-footnote-ref')).toBeNull();
        expect(container).toHaveTextContent('Claim.[^n] More.');

        rerender(view(`${intro}[^n]: Source.`));
        expect(container.querySelector('.arc-footnote-ref')).toHaveTextContent('n');
    });

    it('renders inline footnotes, including nested brackets, once they close', () => {
        const { container, rerender } = render(
            <MarkdownView text="Text^[a note [with brackets" streaming turnId="t1" turnIndex={0} />,
        );
        expect(container.querySelector('.arc-footnote-ref')).toBeNull();

        rerender(<MarkdownView text="Text^[a note [with brackets] *here*] after." turnId="t1" turnIndex={0} />);
        const ref = container.querySelector('.arc-footnote-ref')!;
        expect(ref.closest('p')).toHaveTextContent('Textfootnote after.');
        fireEvent.focus(ref);
        expect(screen.getByRole('tooltip')).toHaveTextContent('a note [with brackets] here');
    });

    it('Regression_2026_12_13 resolves nested footnotes and updates notes when a link definition arrives', () => {
        const view = (text: string) => <MarkdownView text={text} streaming turnId="t1" turnIndex={0} />;
        const { container, rerender } = render(view('> Claim.[^q]\n>\n> [^q]: See [source][s].\n\n'));
        const ref = container.querySelector('.arc-footnote-ref')!;
        expect(ref).toHaveTextContent('q');

        rerender(view('> Claim.[^q]\n>\n> [^q]: See [source][s].\n\n[s]: https://example.com\n'));
        fireEvent.mouseEnter(ref);
        expect(screen.getByRole('tooltip').querySelector('a')).toHaveAttribute('href', 'https://example.com');
    });

    it('Regression_2026_12_14 skips code spans in inline footnotes and keeps a focused note shown', () => {
        vi.useFakeTimers();
        const { container } = render(<MarkdownView text={'Use^[the `]` key] after.'} turnId="t1" turnIndex={0} />);
        const ref = container.querySelector('.arc-footnote-ref')!;
        expect(ref.closest('p')).toHaveTextContent('Usefootnote after.');

        fireEvent.focus(ref);
        fireEvent.mouseEnter(ref);
        fireEvent.mouseLeave(ref);
        act(() => {
            vi.advanceTimersByTime(1000);
        });
        expect(screen.getByRole('tooltip')).toHaveTextContent('the ] key');
    });

    it('Bug_2026_12_sanitizeHref blocks data:text/html, javascript, and svg data images', () => {
        const markdown = [
            '[bad-data](data:text/html,<script>alert(1)</script>)',
            '[bad-js](javascript:alert(1))',
            '[ok-link](https://example.com)',
            '![bad-svg](data:image/svg+xml;base64,PHN2Zz4=)',
            '![ok-png](data:image/png;base64,AAAA)',
        ].join('\n\n');

        render(<MarkdownView text={markdown} turnId="t1" turnIndex={0} />);

        expect(screen.getByRole('link', { name: 'bad-data' })).toHaveAttribute('href', '#');
        expect(screen.getByRole('link', { name: 'bad-js' })).toHaveAttribute('href', '#');
        expect(screen.getByRole('link', { name: 'ok-link' })).toHaveAttribute('href', 'https://example.com');
        expect(screen.getByAltText('bad-svg')).not.toHaveAttribute('src');
        expect(screen.getByAltText('ok-png')).toHaveAttribute('src', 'data:image/png;base64,AAAA');
    });
});

describe('MarkdownTable', () => {
    it('sizes columns by their visible text, not just their headings', () => {
        const [num, description, link, word] = getMarkdownTableColumnWidths(makeTable(
            ['#', 'Description', 'Link', 'W'],
            [
                [
                    '1', 'A fairly long description of the first item in this table',
                    '[docs](https://example.com/a/b/c)', 'a',
                ],
                ['2', 'Short', '[x](https://example.com)', 'supercalifragilistic'],
            ],
        ));
        expect(num).toBe(32);
        expect(link).toBe(54);
        expect(description).toBe(384);
        expect(word).toBe(174);
    });

    it('ignores the longest tenth of cells and caps long text and long words', () => {
        const widthWithOneLongCell = (long: string) => getMarkdownTableColumnWidths(
            makeTable(['A'], Array.from({ length: 10 }, (_, i) => [i ? 'tiny' : long])))[0];
        expect(widthWithOneLongCell('x '.repeat(30))).toBe(54);
        expect(widthWithOneLongCell('x'.repeat(30))).toBe(204);
        expect(getMarkdownTableColumnWidths(makeTable(['A'], [['word '.repeat(20)]]))).toEqual([384]);
    });

    it('Regression_2026_12_7 widens columns as a streaming table grows and renders Markdown headings', () => {
        const heading = { raw: '**Name**', content: <strong>Name</strong> };
        const table = (cell: string) => ({ ...makeTable(['Name'], [[cell]]), headers: [heading] });
        const { container, rerender } = render(<MarkdownTable table={table('a')} />);
        expect(container.querySelector('th strong')).toHaveTextContent('Name');
        rerender(<MarkdownTable table={table('word '.repeat(20))} />);
        expect(container.querySelector('th')).toHaveStyle({ width: '384px' });
    });

    it('sorts by a clicked heading until Reset sort', () => {
        const { container } = render(<MarkdownTable table={makeTable(['Name', 'Size'], [['b', '10'], ['a', '9']])} />);
        const names = () => [...container.querySelectorAll('tbody tr')].map(row => row.textContent);
        expect(names()).toEqual(['b10', 'a9']);
        fireEvent.click(screen.getByText('Size'));
        expect(names()).toEqual(['a9', 'b10']);
        fireEvent.click(screen.getByRole('button', { name: 'Reset sort' }));
        expect(names()).toEqual(['b10', 'a9']);
    });

    function makeTable(headers: string[], rows: string[][]): ParsedMarkdownTable {
        const cell = (raw: string) => ({ raw, content: raw });
        return { headers: headers.map(cell), align: headers.map(() => null), rows: rows.map(row => row.map(cell)) };
    }
});

describe('BlockGutter', () => {
    it('sizes hidden bars from barChars and titles them with characters', () => {
        const { container } = render(
            <BlockGutter
                collapsed
                hiddenSize={{ chars: 1000, barChars: 2400 }}
                collapsedPreview="Preview"
                onToggleCollapse={vi.fn()}
            >
                <p>Preview</p>
            </BlockGutter>,
        );

        const bars = container.querySelectorAll('.arc-token-bar');
        expect(bars).toHaveLength(2);
        expect(container.querySelector('.arc-token-bars')).toHaveAttribute('title', '1000 hidden characters');
    });

    it('titles hidden bars with the reported tokens when every hidden part has a count', () => {
        const { container } = render(
            <BlockGutter
                collapsed
                hiddenSize={{ chars: 48, barChars: 1000, tokens: 250 }}
                collapsedPreview="Preview"
                onToggleCollapse={vi.fn()}
            >
                <p>Preview</p>
            </BlockGutter>,
        );

        expect(container.querySelector('.arc-token-bars')).toHaveAttribute('title', '250 hidden tokens');
    });

    it('collapses to a single truncated preview line and reveals hidden bars when barChars > 0', () => {
        const { container, rerender } = render(
            <BlockGutter
                collapsed={false}
                hiddenSize={{ chars: 0, barChars: 0 }}
                collapsedPreview="Important summary text that truncates on one line"
                onToggleCollapse={vi.fn()}
            >
                <p>Important summary text that truncates on one line</p>
            </BlockGutter>,
        );

        expect(screen.queryByRole('button', { name: 'Collapse block' })).toBeNull();
        hoverBlock(container);
        const toggleBtn = screen.getByRole('button', { name: 'Collapse block' });
        expect(toggleBtn).toHaveTextContent('▾');
        expect(container.querySelector('.arc-collapsed-line')).toBeNull();
        expect(container.querySelector('.arc-token-bar')).toBeNull();

        const onToggle = vi.fn();
        rerender(
            <BlockGutter
                collapsed
                hiddenSize={{ chars: 2400, barChars: 2400 }}
                collapsedPreview="Important summary text that truncates on one line"
                onToggleCollapse={onToggle}
            >
                <p>Important summary text that truncates on one line</p>
            </BlockGutter>,
        );

        expect(container.querySelector('.arc-token-bars')).toHaveAttribute('title', '2400 hidden characters');
        const expandBtn = screen.getByRole('button', { name: 'Expand block' });
        expect(expandBtn).toHaveTextContent('▸');
        const preview = container.querySelector('.arc-collapsed-line');
        expect(preview).toHaveTextContent('Important summary text that truncates on one line');
        expect(preview).toHaveStyle({ whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' });

        const bars = container.querySelectorAll('.arc-token-bar');
        expect(bars).toHaveLength(2);
        expect(bars[0]).toHaveStyle({ width: '41px', height: '4px' });
        expect(bars[1]).toHaveStyle({ width: '19px', height: '4px', marginTop: '1px' });

        fireEvent.click(expandBtn);
        expect(onToggle).toHaveBeenCalledWith(false);

        fireEvent.mouseLeave(container.querySelector('.arc-block')!);
        expect(container.querySelector('.arc-gutter-controls')).toBeNull();
    });

    it('collapses when its header is clicked and expands when its preview is clicked', () => {
        const { container } = render(
            <BlockGutter header="Reasoning" collapsedPreview="Reasoning">
                <p>Deep thoughts</p>
            </BlockGutter>,
        );
        fireEvent.click(container.querySelector('.arc-block-header')!);
        expect(screen.queryByText('Deep thoughts')).toBeNull();
        fireEvent.click(container.querySelector('.arc-collapsed-line')!);
        expect(screen.getByText('Deep thoughts')).toBeInTheDocument();
    });

    it('offers its buttons and header toggle to the keyboard', () => {
        render(
            <BlockGutter header="Reasoning" collapsedPreview="Reasoning">
                <p>Deep thoughts</p>
            </BlockGutter>,
        );
        const header = screen.getByRole('button', { name: 'Reasoning' });
        fireEvent.focus(header);
        expect(screen.getByRole('button', { name: 'Collapse block' })).toBeInTheDocument();
        fireEvent.keyDown(header, { key: 'Enter' });
        expect(screen.queryByText('Deep thoughts')).toBeNull();
    });

    it('opens the style menu for text size, highlight swatch, and Copy original text', () => {
        const onChangeAnnotation = vi.fn();
        const writeText = vi.fn(async () => {});
        Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });

        const { container } = render(
            <BlockGutter
                annotation={{ size: 'md' }}
                onChangeAnnotation={onChangeAnnotation}
                onAddNote={vi.fn()}
                originalText="Styled **block** body"
            >
                <p>Styled block body</p>
            </BlockGutter>,
        );

        hoverBlock(container);
        const styleBtn = screen.getByRole('button', { name: 'Block style' });
        fireEvent.click(styleBtn);
        fireEvent.click(screen.getByRole('menuitemradio', { name: 'Shrunk' }));
        expect(onChangeAnnotation).toHaveBeenCalledWith({ size: 'sm' });

        fireEvent.click(styleBtn);
        fireEvent.click(screen.getByRole('menuitemradio', { name: 'Large' }));
        expect(onChangeAnnotation).toHaveBeenCalledWith({ size: 'lg' });

        fireEvent.click(styleBtn);
        fireEvent.click(screen.getByRole('menuitemradio', { name: 'Yellow' }));
        expect(onChangeAnnotation).toHaveBeenCalledWith({ highlight: 'yellow' });

        fireEvent.click(styleBtn);
        expect(screen.queryByRole('menuitem', { name: 'Add note' })).toBeNull();
        fireEvent.click(screen.getByRole('menuitem', { name: 'Copy original text' }));
        expect(writeText).toHaveBeenCalledWith('Styled **block** body');
    });
});

describe('MarginNotes', () => {
    it('supports editing, deleting, and transitions copy-to-chat button from ⛛ to ✓', () => {
        const onUpdate = vi.fn();
        const onDelete = vi.fn();
        const onCopy = vi.fn();
        const note: MarginNote = {
            id: 'n1',
            turnId: 't1',
            blockKey: 'b0',
            text: 'Follow up on edge cases',
            copiedToChat: false,
            createdAt: 1000,
        };

        const { rerender } = render(
            <MarginNotes
                notes={[note]}
                onUpdateNote={onUpdate}
                onDeleteNote={onDelete}
                onCopyToChat={onCopy}
            />,
        );

        const textarea = screen.getByRole('textbox', { name: 'Margin note' });
        fireEvent.change(textarea, { target: { value: 'Updated note text' } });
        expect(onUpdate).toHaveBeenCalledWith('n1', 'Updated note text');

        const copyBtn = screen.getByRole('button', { name: 'Copy note to chat' });
        expect(copyBtn).toHaveTextContent('⛛');
        expect(copyBtn).toHaveAttribute('title', 'Copy note to chat');
        fireEvent.click(copyBtn);
        expect(onCopy).toHaveBeenCalledWith('n1');

        rerender(
            <MarginNotes
                notes={[{ ...note, copiedToChat: true }]}
                onUpdateNote={onUpdate}
                onDeleteNote={onDelete}
                onCopyToChat={onCopy}
            />,
        );

        const copiedBtn = screen.getByRole('button', { name: 'Copied to chat' });
        expect(copiedBtn).toHaveTextContent('✓');
        expect(copiedBtn).toBeDisabled();

        fireEvent.click(screen.getByRole('button', { name: 'Delete note' }));
        expect(onDelete).toHaveBeenCalledWith('n1');
    });
});

describe('ToolCallCard', () => {
    it('is collapsed by default with a hidden character bar and expands to show args, result, and pictures', () => {
        const record: ToolCallRecord = {
            id: 'tc1',
            name: 'read_file',
            arguments: { path: 'src/index.ts' },
            result: {
                ok: true,
                text: 'export const version = 1;',
                ms: 42,
                estimatedTokens: 250,
                pictures: [{ url: 'data:image/png;base64,AAAA', name: 'chart.png' }],
            },
        };

        const { container } = render(<ToolCallCard record={record} />);

        expect(container.querySelector('.arc-collapsed-line')).toHaveTextContent('read_file');
        expect(container.querySelector('.arc-collapsed-line')).toHaveTextContent('42ms');
        const bar = container.querySelector('.arc-token-bar');
        expect(bar).toHaveStyle({ width: '25px', height: '4px' });
        expect(container.querySelector('.arc-token-bars')).toHaveAttribute('title', '250 hidden tokens');

        hoverBlock(container);
        fireEvent.click(screen.getByRole('button', { name: 'Expand block' }));
        expect(container.querySelector('.arc-token-bar')).toBeNull();
        expect(screen.getByText(/src\/index\.ts/)).toBeInTheDocument();
        expect(screen.getByText('export const version = 1;')).toBeInTheDocument();
        expect(screen.getByAltText('chart.png')).toBeInTheDocument();
        expect(screen.getByText('Result')).toBeInTheDocument();
        expect(screen.queryByText('Arguments')).toBeNull();

        fireEvent.click(container.querySelector('.arc-block-header')!);
        expect(screen.queryByText('export const version = 1;')).toBeNull();
    });

    it('offers Word wrap in its menu, which wraps the arguments and result', () => {
        const record: ToolCallRecord = {
            id: 'tc3', name: 'run', arguments: { code: 'x' }, result: { ok: true, text: 'y' },
        };
        const onChangeAnnotation = vi.fn();
        const { container, rerender } = render(<ToolCallCard record={record} defaultCollapsed={false}
            onChangeAnnotation={onChangeAnnotation} />);
        expect(container.querySelector('.arc-block-wrap')).toBeNull();

        hoverBlock(container);
        fireEvent.click(screen.getByRole('button', { name: 'Block style' }));
        const item = screen.getByRole('menuitemcheckbox', { name: 'Word wrap' });
        expect(item).toHaveAttribute('aria-checked', 'false');
        fireEvent.click(item);
        expect(onChangeAnnotation).toHaveBeenCalledWith({ wordWrap: true });

        rerender(<ToolCallCard record={record} defaultCollapsed={false} annotation={{ wordWrap: true }}
            onChangeAnnotation={onChangeAnnotation} />);
        expect(container.querySelector('.arc-block-wrap pre.arc-tool-result')).toBeInTheDocument();
    });

    it('renders custom renderCard output when expanded', () => {
        const record: ToolCallRecord = {
            id: 'tc2',
            name: 'custom_tool',
            arguments: {},
            result: { ok: true, text: 'raw' },
        };

        render(
            <ToolCallCard
                record={record}
                defaultCollapsed={false}
                renderCard={r => <div data-testid="custom-tool-body">Custom: {r.name}</div>}
            />,
        );

        expect(screen.getByTestId('custom-tool-body')).toHaveTextContent('Custom: custom_tool');
    });
});

describe('measureToolSize & sumHiddenSizes', () => {
    it('counts the characters and sizes bars from four characters per reported token', () => {
        const record: ToolCallRecord = {
            id: 'tc1',
            name: 'read_file',
            arguments: { path: 'a' },
            result: { ok: true, text: 'abc', estimatedTokens: 250 },
        };

        expect(measureToolSize(record)).toEqual({ chars: 15, barChars: 1000, tokens: 250 });
    });

    it('sizes bars from the characters of the JSON arguments and result text otherwise', () => {
        const record: ToolCallRecord = {
            id: 'tc1',
            name: 'read_file',
            arguments: { path: 'a' },
            result: { ok: true, text: 'abc' },
        };

        expect(measureToolSize(record)).toEqual({ chars: 15, barChars: 15 });
        expect(measureToolSize({ ...record, result: undefined })).toEqual({ chars: 12, barChars: 12 });
    });

    it('adds characters and bar characters, and tokens only when every part has them', () => {
        expect(sumHiddenSizes([{ chars: 4, barChars: 4 }, { chars: 8, barChars: 1000 }]))
            .toEqual({ chars: 12, barChars: 1004 });
        expect(sumHiddenSizes([{ chars: 15, barChars: 1000, tokens: 250 }, { chars: 15, barChars: 1000, tokens: 250 }]))
            .toEqual({ chars: 30, barChars: 2000, tokens: 500 });
        expect(sumHiddenSizes([{ chars: 15, barChars: 1000, tokens: 250 }, { chars: 8, barChars: 8 }]))
            .toEqual({ chars: 23, barChars: 1008 });
        expect(sumHiddenSizes([])).toEqual({ chars: 0, barChars: 0 });
    });
});

describe('findWorkGroups', () => {
    it('groups reasoning and tool calls with a short paragraph between them, timed by the parts', () => {
        expect(findGroups(['r', 't', 'Checking the logs.', 't', 'Final\nanswer'])).toEqual([
            { start: 0, end: 4, ms: 4000 },
        ]);
        expect(findGroups(['Intro.\n\nMore.', 'r', 't', 'Done.'])).toEqual([{ start: 1, end: 3, ms: 2000 }]);
    });

    it('needs two reasoning blocks or tool calls, and a paragraph that is short and on one line', () => {
        expect(findGroups(['t', 'Answer'])).toEqual([]);
        expect(findGroups(['r', 'x'.repeat(255), 't'])).toEqual([]);
        expect(findGroups(['r', 'two\nlines', 't'])).toEqual([]);
        expect(findGroups(['r', 'x'.repeat(254), 't'], { completedAt: 9000 })).toEqual([
            { start: 0, end: 3, ms: 9000 },
        ]);
    });

    it('waits while streaming until something that cannot join the group follows it', () => {
        const streaming = { streaming: true };
        expect(findGroups(['r', 't'], streaming)).toEqual([]);
        expect(findGroups(['r', 't', 'Still short'], streaming)).toEqual([]);
        expect(findGroups(['r', 't', 'Two\nlines'], streaming)).toEqual([{ start: 0, end: 2, ms: 2000 }]);
        expect(findGroups(['r', 't', 'Short', 'q'], streaming)).toEqual([{ start: 0, end: 2, ms: 2000 }]);
    });

    it('formats durations', () => {
        expect(formatWorkDuration(10)).toBe('1s');
        expect(formatWorkDuration(45_000)).toBe('45s');
        expect(formatWorkDuration(1_387_000)).toBe('23m 7s');
        expect(formatWorkDuration(3_720_000)).toBe('1h 2m');
    });

    /** Finds the work groups of a turn whose part `i` starts at `i` seconds and is reasoning (`r`),
     *  a tool call (`t`), a question (`q`) or the given text. */
    function findGroups(pieces: string[], opt: { streaming?: boolean; completedAt?: number } = {}) {
        const turn: ChatTurn = { id: 't1', role: 'assistant', content: '', createdAt: 0, completedAt: opt.completedAt };
        const parts = pieces.map((piece, i): TurnPart => {
            const at = i * 1000;
            if (piece === 'r') {
                return { kind: 'reasoning', start: 0, end: 0, at };
            }
            if (piece === 't' || piece === 'q') {
                return { kind: piece === 't' ? 'toolCalls' : 'questions', index: i, at };
            }
            turn.content += piece;
            return { kind: 'content', start: turn.content.length - piece.length, end: turn.content.length, at };
        });
        return findWorkGroups(turn, parts, Boolean(opt.streaming));
    }
});

describe('QuestionCard', () => {
    it('supports option selection, multi-select, free text, async badge, and countdown timer', () => {
        vi.useFakeTimers();
        const now = new Date('2026-01-01T00:00:00.000Z').getTime();
        vi.setSystemTime(now);

        const onAnswer = vi.fn();
        const record: QuestionRecord = {
            id: 'q1',
            question: 'Which targets should we build?',
            options: ['CUDA', 'HIP', 'CPU'],
            allowMultiple: true,
            allowFreeText: true,
            async: true,
            createdAt: now,
            expiresAt: now + 65_000,
            status: 'pending',
        };

        render(<QuestionCard record={record} onAnswer={onAnswer} />);

        expect(screen.getByText('Which targets should we build?')).toBeInTheDocument();
        expect(screen.getByText('Agent continues while waiting')).toBeInTheDocument();
        expect(screen.getByText('Expires in 1m 5s')).toBeInTheDocument();

        act(() => {
            vi.advanceTimersByTime(5_000);
        });
        expect(screen.getByText('Expires in 1m')).toBeInTheDocument();

        const submit = screen.getByRole('button', { name: 'Submit' });
        expect(submit).toBeDisabled();

        fireEvent.click(screen.getByRole('button', { name: 'CUDA' }));
        fireEvent.click(screen.getByRole('button', { name: 'CPU' }));
        fireEvent.change(screen.getByRole('textbox', { name: 'Your answer' }), {
            target: { value: 'release mode' },
        });
        expect(submit).toBeEnabled();

        fireEvent.click(submit);
        expect(onAnswer).toHaveBeenCalledWith('q1', 'CUDA, CPU: release mode', ['CUDA', 'CPU']);
    });

    it('answers a single-select question with one click, including any typed text', () => {
        const onAnswer = vi.fn();
        const record: QuestionRecord = {
            id: 'q3', question: 'Favorite color?', options: ['Red', 'Blue'], createdAt: 0, status: 'pending',
        };
        render(<QuestionCard record={record} onAnswer={onAnswer} />);

        fireEvent.change(screen.getByRole('textbox', { name: 'Your answer' }), { target: { value: 'navy' } });
        fireEvent.click(screen.getByRole('button', { name: 'Blue' }));
        expect(onAnswer).toHaveBeenCalledWith('q3', 'Blue: navy', ['Blue']);
    });

    it('hides a card answered with one of its hideIfChosen options', () => {
        const record: QuestionRecord = {
            id: 'q4', question: 'Run ls?', options: ['Allow', 'Deny'], hideIfChosen: ['Allow'],
            createdAt: 0, status: 'pending',
        };
        const { container, rerender } = render(<QuestionCard record={record} />);
        expect(screen.getByRole('button', { name: 'Allow' })).toBeInTheDocument();

        rerender(<QuestionCard record={{
            ...record, status: 'answered', answer: 'Allow', selectedOptions: ['Allow'],
        }} />);
        expect(container).toBeEmptyDOMElement();

        rerender(<QuestionCard record={{ ...record, status: 'answered', answer: 'Deny', selectedOptions: ['Deny'] }} />);
        expect(screen.getByText('Deny')).toBeInTheDocument();
    });

    it('Regression_2026_12_answers choices-only questions without a Submit button', () => {
        const onAnswer = vi.fn();
        const record: QuestionRecord = {
            id: 'q5', question: 'Proceed?', options: ['Yes', 'No'], allowFreeText: false,
            createdAt: 0, status: 'pending',
        };
        render(<QuestionCard record={record} onAnswer={onAnswer} />);

        expect(screen.queryByRole('textbox')).not.toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Submit' })).not.toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: 'Yes' }));
        expect(onAnswer).toHaveBeenCalledExactlyOnceWith('q5', 'Yes', ['Yes']);
    });

    it('renders settled summaries for answered, timed_out, and cancelled states', () => {
        const base: QuestionRecord = {
            id: 'q2',
            question: 'Proceed with migration?',
            createdAt: 1000,
            status: 'answered',
            answer: 'Yes',
        };

        const { rerender } = render(<QuestionCard record={base} />);
        expect(screen.getByText('Answered')).toBeInTheDocument();
        expect(screen.getByText('Yes')).toBeInTheDocument();

        rerender(<QuestionCard record={{ ...base, status: 'timed_out', answer: undefined }} />);
        expect(screen.getByText('Timed out')).toBeInTheDocument();

        rerender(<QuestionCard record={{ ...base, status: 'cancelled', answer: undefined }} />);
        expect(screen.getByText('Cancelled')).toBeInTheDocument();
    });
});

describe('InlineHtmlFrame', () => {
    it('resizes from the bar along its bottom by dragging or arrow keys, but not below 120px', () => {
        render(<InlineHtmlFrame html="<p>hi</p>" />);
        const handle = screen.getByRole('separator', { name: 'Resize HTML preview' });
        const box = handle.parentElement!;
        Object.defineProperty(box, 'offsetHeight', { value: 300 });
        dragVertically(handle, 50);
        expect(box).toHaveStyle({ height: '350px' });
        fireEvent.keyDown(handle, { key: 'ArrowUp' });
        expect(box).toHaveStyle({ height: '334px' });
        fireEvent.keyDown(handle, { key: 'ArrowDown' });
        expect(box).toHaveStyle({ height: '350px' });
        dragVertically(handle, -600);
        expect(box).toHaveStyle({ height: '120px' });
        fireEvent.keyDown(handle, { key: 'ArrowUp' });
        expect(box).toHaveStyle({ height: '120px' });
    });

    /** jsdom lacks `PointerEvent`, so send MouseEvents (which carry coordinates) by those names. */
    function dragVertically(handle: HTMLElement, deltaY: number) {
        fireEvent(handle, new MouseEvent('pointerdown', { bubbles: true, button: 0, clientY: 100 }));
        fireEvent(document, new MouseEvent('pointermove', { clientY: 100 + deltaY }));
        fireEvent(document, new MouseEvent('pointerup'));
    }
});

/** Moves the mouse over the first block in `container`, which reveals its buttons. */
function hoverBlock(container: HTMLElement) {
    fireEvent.mouseEnter(container.querySelector('.arc-block')!);
}
