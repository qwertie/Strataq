import '@testing-library/jest-dom/vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import React from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { ChatConfig } from '../config.js';
import { BlockGutter, computeTokenBars, estimateTokens } from '../output/BlockGutter.js';
import { MarginNotes } from '../output/MarginNotes.js';
import { MarkdownView } from '../output/MarkdownView.js';
import { QuestionCard } from '../output/QuestionCard.js';
import { makeRepeatDetector } from '../output/repeat-detector.js';
import { ToolCallCard } from '../output/ToolCallCard.js';
import type { MarginNote, ParsedMarkdownTable, QuestionRecord, ToolCallRecord } from '../types.js';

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

describe('computeTokenBars & estimateTokens', () => {
    it('estimates tokens as ceil(chars / 4)', () => {
        expect(estimateTokens('')).toBe(0);
        expect(estimateTokens('a')).toBe(1);
        expect(estimateTokens('abcd')).toBe(1);
        expect(estimateTokens('abcde')).toBe(2);
    });

    it('computes exact bar widths, heights, gaps, and wrapping at 49px', () => {
        expect(computeTokenBars(0)).toEqual([]);
        expect(computeTokenBars(-50)).toEqual([]);

        expect(computeTokenBars(5)).toEqual([
            { widthPx: 2, heightPx: 22, gapTopPx: 0 },
        ]);
        expect(computeTokenBars(100)).toEqual([
            { widthPx: 10, heightPx: 22, gapTopPx: 0 },
        ]);
        expect(computeTokenBars(490)).toEqual([
            { widthPx: 49, heightPx: 22, gapTopPx: 0 },
        ]);
        expect(computeTokenBars(500)).toEqual([
            { widthPx: 49, heightPx: 22, gapTopPx: 0 },
            { widthPx: 1, heightPx: 12, gapTopPx: 2 },
        ]);
        expect(computeTokenBars(1200)).toEqual([
            { widthPx: 49, heightPx: 22, gapTopPx: 0 },
            { widthPx: 49, heightPx: 12, gapTopPx: 2 },
            { widthPx: 22, heightPx: 12, gapTopPx: 2 },
        ]);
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

    it('throttles streaming renders to <= 4 Hz (250ms) and flushes immediately when streaming ends', () => {
        vi.useFakeTimers();
        vi.setSystemTime(new Date('2026-01-01T00:00:00.000Z'));

        const { rerender } = render(
            <MarkdownView text="Chunk 0" streaming turnId="t1" turnIndex={0} />,
        );
        expect(screen.getByText('Chunk 0')).toBeInTheDocument();

        act(() => {
            vi.advanceTimersByTime(50);
        });
        rerender(<MarkdownView text="Chunk 1" streaming turnId="t1" turnIndex={0} />);
        expect(screen.getByText('Chunk 0')).toBeInTheDocument();
        expect(screen.queryByText('Chunk 1')).not.toBeInTheDocument();

        act(() => {
            vi.advanceTimersByTime(100);
        });
        rerender(<MarkdownView text="Chunk 2" streaming turnId="t1" turnIndex={0} />);
        expect(screen.getByText('Chunk 0')).toBeInTheDocument();

        act(() => {
            vi.advanceTimersByTime(100);
        });
        expect(screen.getByText('Chunk 2')).toBeInTheDocument();

        act(() => {
            vi.advanceTimersByTime(30);
        });
        rerender(<MarkdownView text="Chunk 3 final" streaming={false} turnId="t1" turnIndex={0} />);
        expect(screen.getByText('Chunk 3 final')).toBeInTheDocument();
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

describe('BlockGutter', () => {
    it('collapses to a single truncated preview line and reveals token bars when hiddenTokens > 0', () => {
        const { container, rerender } = render(
            <BlockGutter
                collapsed={false}
                hiddenTokens={0}
                collapsedPreview="Important summary text that truncates on one line"
                onToggleCollapse={vi.fn()}
            >
                <p>Important summary text that truncates on one line</p>
            </BlockGutter>,
        );

        const toggleBtn = screen.getByRole('button', { name: 'Collapse block' });
        expect(toggleBtn).toHaveTextContent('▾');
        expect(container.querySelector('.arc-collapsed-line')).toBeNull();
        expect(container.querySelector('.arc-token-bar')).toBeNull();

        const onToggle = vi.fn();
        rerender(
            <BlockGutter
                collapsed
                hiddenTokens={600}
                collapsedPreview="Important summary text that truncates on one line"
                onToggleCollapse={onToggle}
            >
                <p>Important summary text that truncates on one line</p>
            </BlockGutter>,
        );

        const expandBtn = screen.getByRole('button', { name: 'Expand block' });
        expect(expandBtn).toHaveTextContent('▸');
        const preview = container.querySelector('.arc-collapsed-line');
        expect(preview).toHaveTextContent('Important summary text that truncates on one line');
        expect(preview).toHaveStyle({ whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' });

        const bars = container.querySelectorAll('.arc-token-bar');
        expect(bars).toHaveLength(2);
        expect(bars[0]).toHaveStyle({ width: '41px', height: '22px' });
        expect(bars[1]).toHaveStyle({ width: '19px', height: '12px' });

        fireEvent.click(expandBtn);
        expect(onToggle).toHaveBeenCalledWith(false);
    });

    it('opens the style menu for text size, highlight swatch, and Add note', () => {
        const onChangeAnnotation = vi.fn();
        const onAddNote = vi.fn();

        render(
            <BlockGutter
                annotation={{ size: 'md' }}
                onChangeAnnotation={onChangeAnnotation}
                onAddNote={onAddNote}
            >
                <p>Styled block body</p>
            </BlockGutter>,
        );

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
        fireEvent.click(screen.getByRole('menuitem', { name: 'Add note' }));
        expect(onAddNote).toHaveBeenCalledTimes(1);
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
    it('is collapsed by default with a hidden token bar and expands to show args, result, and pictures', () => {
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
        expect(bar).toHaveStyle({ width: '25px', height: '22px' });

        fireEvent.click(screen.getByRole('button', { name: 'Expand block' }));
        expect(container.querySelector('.arc-token-bar')).toBeNull();
        expect(screen.getByText(/src\/index\.ts/)).toBeInTheDocument();
        expect(screen.getByText('export const version = 1;')).toBeInTheDocument();
        expect(screen.getByAltText('chart.png')).toBeInTheDocument();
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
