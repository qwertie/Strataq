import '@testing-library/jest-dom/vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import React from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import {
    decomposeTurns, makeTurnsDecomposer, type TurnBlock, type TurnDecompositionContext,
} from '../output/turn-blocks.js';
import { makeEmptyAnnotations } from '../store/thread-data.js';
import type { ChatTurn, TurnPart } from '../types.js';
import { BlockList, type Block, type BlockListHandle, type BlockPlugins } from '../widgets/BlockList.js';

afterEach(() => {
    cleanup();
});

type NoteBlock =
    | Block & { kind: 'note'; text: string }
    | Block & { kind: 'group'; label: string; children: NoteBlock[] };

describe('BlockList', () => {
    const plugins: BlockPlugins<NoteBlock, { prefix: string }> = {
        renderers: {
            note: (block, ctx) => <p>{ctx.prefix}{block.text}</p>,
            group: (block, _ctx, row) => (
                <button type="button" onClick={() => row.setExpanded(!row.isExpanded)}>{block.label}</button>
            ),
        },
        annotators: [{ id: 'mark', annotate: (content, block) => <div data-kind={block.kind}>{content}</div> }],
    };

    it('draws each block with the renderer of its kind, wrapped by the annotators', () => {
        render(<BlockList blocks={[note('a'), note('b')]} plugins={plugins} context={{ prefix: '> ' }} />);
        expect(screen.getByText('> a').closest('[data-kind]')).toHaveAttribute('data-kind', 'note');
        expect(screen.getByText('> b')).toBeInTheDocument();
    });

    it('shows a group\'s children while it is expanded, remembering the user\'s choice by default', () => {
        const blocks: NoteBlock[] = [{ key: 'g', kind: 'group', label: 'Group', children: [note('inside')] }];
        render(<BlockList blocks={blocks} plugins={plugins} context={{ prefix: '' }} />);
        expect(screen.queryByText('inside')).toBeNull();
        fireEvent.click(screen.getByRole('button', { name: 'Group' }));
        expect(screen.getByText('inside')).toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: 'Group' }));
        expect(screen.queryByText('inside')).toBeNull();
    });

    it('leaves expanding groups to onToggleExpanded when given, keeping all rows mounted', () => {
        const onToggle = vi.fn();
        const group = (isExpanded: boolean): NoteBlock[] => [
            note('above'),
            { key: 'g', kind: 'group', label: 'Group', isExpanded, children: [note('inside')] },
        ];
        const { rerender } = render(<BlockList blocks={group(false)} plugins={plugins} context={{ prefix: '' }}
            onToggleExpanded={onToggle} />);
        const above = screen.getByText('above');
        fireEvent.click(screen.getByRole('button', { name: 'Group' }));
        expect(onToggle).toHaveBeenCalledWith(expect.objectContaining({ key: 'g' }), true);
        expect(screen.queryByText('inside')).toBeNull();
        rerender(<BlockList blocks={group(true)} plugins={plugins} context={{ prefix: '' }}
            onToggleExpanded={onToggle} />);
        expect(screen.getByText('inside')).toBeInTheDocument();
        expect(screen.getByText('above')).toBe(above);
    });

    it('remembers the groups that onToggleExpanded declines with false', () => {
        const blocks: NoteBlock[] = [{ key: 'g', kind: 'group', label: 'Group', children: [note('inside')] }];
        render(<BlockList blocks={blocks} plugins={plugins} context={{ prefix: '' }} onToggleExpanded={() => false} />);
        fireEvent.click(screen.getByRole('button', { name: 'Group' }));
        expect(screen.getByText('inside')).toBeInTheDocument();
    });

    it('lets loading earlier blocks fail without an unhandled rejection', async () => {
        const onLoadEarlier = vi.fn(async () => {
            throw new Error('offline');
        });
        render(<BlockList blocks={[note('a')]} plugins={plugins} context={{ prefix: '' }} hasEarlier
            onLoadEarlier={onLoadEarlier} loadEarlierLabel="More" />);
        await act(async () => fireEvent.click(screen.getByRole('button', { name: 'More' })));
        expect(onLoadEarlier).toHaveBeenCalledTimes(1);
    });

    it('scrolls to a block in a collapsed group by expanding the group, centering the target in it', () => {
        const scrollIntoView = vi.fn();
        Element.prototype.scrollIntoView = scrollIntoView;
        const handle = React.createRef<BlockListHandle>();
        const blocks: NoteBlock[] = [
            note('above'),
            { key: 'g', kind: 'group', label: 'Group', children: [note('inside')] },
        ];
        render(<BlockList handleRef={handle} blocks={blocks} plugins={plugins} context={{ prefix: '' }} />);
        expect(screen.queryByText('inside')).toBeNull();

        act(() => handle.current?.scrollToBlock('inside', block => block.querySelector('p') ?? undefined));
        expect(screen.getByText('inside')).toBeInTheDocument();
        act(() => handle.current?.scrollToBlock('inside', block => block.querySelector('p') ?? undefined));
        expect(scrollIntoView.mock.contexts.at(-1)).toBe(screen.getByText('inside'));
    });

    it('shows its empty state, and a button that loads earlier blocks', async () => {
        const onLoadEarlier = vi.fn(async () => undefined);
        render(<BlockList blocks={[]} plugins={plugins} context={{ prefix: '' }} emptyState="Nothing" hasEarlier
            onLoadEarlier={onLoadEarlier} loadEarlierLabel="More" />);
        expect(screen.getByText('Nothing')).toBeInTheDocument();
        await act(async () => fireEvent.click(screen.getByRole('button', { name: 'More' })));
        expect(onLoadEarlier).toHaveBeenCalledTimes(1);
    });

    function note(text: string): NoteBlock {
        return { key: text, kind: 'note', text };
    }
});

describe('decomposeTurns', () => {
    const THINK_AND_LOOK: TurnPart[] = [
        { kind: 'reasoning', text: 'Think' }, { kind: 'tool', call: { id: 'c1', name: 'look', arguments: {} } },
    ];

    it('decomposes user and assistant turns, with a handoff divider where the model changed', () => {
        const turns: ChatTurn[] = [
            makeTurn('u1', 'user', { harness: 'h', model: 'a' }),
            makeTurn('a1', 'assistant', { parts: [{ kind: 'text', text: 'Hi' }] }),
            makeTurn('u2', 'user', { harness: 'h', model: 'b' }),
        ];
        const blocks = decomposeTurns(makeContext(turns));
        expect(blocks.map(block => block.kind)).toEqual(['user', 'markdown', 'turn-end', 'handoff', 'user']);
        expect(blocks.find(block => block.kind === 'handoff')).toMatchObject({ from: 'a', to: 'b' });
        expect(blocks.filter(block => block.className === 'arc-turn-start').map(block => block.key))
            .toEqual(['u1', 'a1:0', 'u2:handoff']);
    });

    it('groups finished work under "work", expanded only if a member was expanded', () => {
        const turn = makeTurn('a1', 'assistant', {
            parts: [
                { kind: 'reasoning', text: 'Think' },
                { kind: 'tool', call: { id: 'c1', name: 'look', arguments: {}, result: { ok: true, text: 'ok' } } },
                { kind: 'text', text: 'Done' },
            ],
        });
        const collapsed = decomposeTurns(makeContext([turn]));
        expect(collapsed.map(block => block.kind)).toEqual(['work', 'markdown', 'turn-end']);
        const work = collapsed[0] as Extract<TurnBlock, { kind: 'work' }>;
        expect(work.children.map(block => block.kind)).toEqual(['reasoning', 'tool']);
        expect(work.isExpanded).toBe(false);

        const annotations = { ...makeEmptyAnnotations(), blocks: { 'a1:tool:c1': { collapsed: false } } };
        expect(decomposeTurns({ ...makeContext([turn]), annotations })[0].isExpanded).toBe(true);
    });

    it('offers to retry only the last failed turn, and marks only it as streaming', () => {
        const turns = [
            makeTurn('a1', 'assistant', { error: 'boom' }),
            makeTurn('a2', 'assistant', { error: 'boom', parts: [{ kind: 'text', text: 'x' }] }),
        ];
        const blocks = decomposeTurns({ ...makeContext(turns), isStreaming: true });
        expect(blocks.filter(block => block.kind === 'error').map(block => block.canRetry)).toEqual([false, true]);
        expect(blocks.find(block => block.kind === 'markdown')).toMatchObject({ isStreaming: true });
    });

    it('reuses the blocks of each turn whose inputs did not change', () => {
        const u1 = makeTurn('u1', 'user');
        const a1 = makeTurn('a1', 'assistant', { parts: [{ kind: 'text', text: 'Hi' }] });
        const a2 = makeTurn('a2', 'assistant', { parts: [{ kind: 'text', text: 'Yo' }] });
        const decompose = makeTurnsDecomposer();
        const first = decompose({ ...makeContext([u1, a1, a2]), isStreaming: true });
        const findBlock = (blocks: readonly TurnBlock[], id: string) => blocks.find(block => block.turn.id === id);

        // The last turn changes as it streams; the others keep their blocks
        const a2More = { ...a2, parts: [{ kind: 'text' as const, text: 'Yo!' }] };
        const second = decompose({ ...makeContext([u1, a1, a2More]), isStreaming: true });
        expect(findBlock(second, 'a1')).toBe(findBlock(first, 'a1'));
        expect(findBlock(second, 'a2')).not.toBe(findBlock(first, 'a2'));

        // A turn's annotations, and the end of streaming, decompose it again
        const annotations = { ...makeEmptyAnnotations(), blocks: { 'a1:b0': { collapsed: true } } };
        const third = decompose({ ...makeContext([u1, a1, a2More]), annotations });
        expect(findBlock(third, 'u1')).toBe(findBlock(first, 'u1'));
        expect(findBlock(third, 'a1')).not.toBe(findBlock(first, 'a1'));
        expect(third.find(block => block.kind === 'markdown' && block.turn.id === 'a2'))
            .toMatchObject({ isStreaming: false });
        expect(third).toEqual(decomposeTurns({ ...makeContext([u1, a1, a2More]), annotations }));
    });

    it('Regression_2026_12_annotation_prefixes: refreshes each turn whose annotation key matches', () => {
        const turns = ['a', 'a:tool'].map(id => makeTurn(id, 'assistant', {
            parts: THINK_AND_LOOK,
        }));
        const decompose = makeTurnsDecomposer();
        const context = makeContext(turns);
        decompose(context);
        const changed = { ...context, annotations: {
            ...context.annotations, blocks: { 'a:tool:tool:c1': { collapsed: false } },
        } };
        expect(decompose(changed)).toEqual(decomposeTurns(changed));
    });

    it('Regression_2026_12_annotation_paging: tracks annotations before their turns are loaded', () => {
        const earlier = makeTurn('earlier', 'assistant', {
            parts: THINK_AND_LOOK,
        });
        const latest = makeTurn('latest', 'user');
        const context = { ...makeContext([latest]), annotations: {
            ...makeEmptyAnnotations(), blocks: { 'earlier:tool:c1': { collapsed: false } },
        } };
        const decompose = makeTurnsDecomposer();
        decompose(context);
        const loaded = { ...context, turns: [earlier, latest] };
        decompose(loaded);
        const changed = { ...loaded, annotations: makeEmptyAnnotations() };
        expect(decompose(changed)).toEqual(decomposeTurns(changed));
    });

    it('Regression_2026_12_handoff_names: refreshes labels when model descriptions change', () => {
        const turns = [
            makeTurn('u1', 'user', { harness: 'h', model: 'a' }),
            makeTurn('u2', 'user', { harness: 'h', model: 'b' }),
        ];
        let prefix = '';
        const context = { ...makeContext(turns), describeModel: (turn: ChatTurn) => prefix + turn.model };
        const decompose = makeTurnsDecomposer();
        decompose(context);
        prefix = 'Loaded model ';
        expect(decompose(context)).toEqual(decomposeTurns(context));
    });

    function makeContext(turns: readonly ChatTurn[]): TurnDecompositionContext {
        return {
            turns,
            isStreaming: false,
            canRetry: true,
            annotations: makeEmptyAnnotations(),
            describeModel: turn => turn.model ?? '',
        };
    }

    function makeTurn(id: string, role: ChatTurn['role'], fields: Partial<ChatTurn> = {}): ChatTurn {
        return { id, role, parts: [], createdAt: 0, completedAt: 1, ...fields };
    }
});
