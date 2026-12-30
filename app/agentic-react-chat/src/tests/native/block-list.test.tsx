import type { Holder } from '@loyc/hydral';
import { c, m, ScrollerContext } from '@loyc/hydral/react';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';

import { BlockList } from '../../widgets/BlockList.js';

afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
});

it('Regression_2026_12_NativeFollowBottom uses the current range after content grows or shrinks', () => {
    const list = renderList();
    expect(list.position.get()).toBe(Infinity);
    list.position.set(700);
    list.position.set(200);
    list.resize(1000);
    list.position.set(700);
    expect(list.position.get()).toBe(700);
    list.position.set(1000);
    expect(list.position.get()).toBe(Infinity);
    list.resize(400);
    list.position.set(400);
    expect(list.position.get()).toBe(Infinity);
});

it('Regression_2026_12_NativeLoadEarlier stops following before prepending blocks', () => {
    const list = renderList();
    list.position.set(700);
    fireEvent.click(screen.getByRole('button', { name: 'Load earlier' }));
    list.resize(1000);
    expect(list.position.get()).toBe(700);
});

/** Supplies measured Scroller dimensions without relying on jsdom layout or native scroll events. */
function renderList() {
    let range = 700;
    let position: Holder<number> | undefined;
    vi.spyOn(c, 'Scroller').mockImplementation(p => {
        position = p.scrollY;
        return <ScrollerContext.Provider value={{
            x: { position: 0, contentSize: 300, viewSize: 300 },
            y: { position: 0, contentSize: range + 300, viewSize: 300 },
            scrollTo() {},
        }}><c.Div>{p.children}</c.Div></ScrollerContext.Provider>;
    });
    const view = render(drawList());
    if (!position) {
        throw new Error('BlockList did not supply a scroll position');
    }
    return {
        position,
        resize(nextRange: number) {
            range = nextRange;
            view.rerender(drawList());
        },
    };

    function drawList() {
        return <BlockList blocks={[{ key: 'a', kind: 'note' }]} context={undefined}
            plugins={{ renderers: { note: () => <m.Span>Content</m.Span> } }}
            hasEarlier onLoadEarlier={async () => {}} />;
    }
}
