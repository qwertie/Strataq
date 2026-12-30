import '@testing-library/jest-dom/vitest';
import { initUi } from '@loyc/hydral/react';
import { htmlHead } from '@loyc/hydral-html';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { SettingToggle } from '../components/SettingControls.js';
import { computeOverhangGeometry, OverhangSplitPane } from '../layout/OverhangSplitPane.js';
import { SplitPane } from '../layout/SplitPane.js';
import { legendReactivityAdapter } from '../adapters/legend-adapter.js';
import { mobxReactivityAdapter } from '../adapters/mobx-adapter.js';
import {
    makeReactiveState, simpleReactivityAdapter, reactive, runInAction, setReactivityAdapter, type ReactivityAdapter,
} from '../reactivity.js';
import { makePartProps } from '../styles.js';
import { darkTheme, lightTheme, themeToCssVars } from '../theme.js';
import { placePopover } from '../widgets/place-popover.js';

afterEach(() => {
    cleanup();
    setReactivityAdapter(simpleReactivityAdapter);
});

describe('computeOverhangGeometry', () => {
    it('places panes side-by-side when preferred sizes fit', () => {
        const g = computeOverhangGeometry(1400, 600, 700, 240, 160, 'right');
        expect(g.overhanging).toBe(false);
        expect(g.rightWidth).toBe(700);
        expect(g.leftWidth).toBe(700);
        expect(g.dividerX).toBe(700);
    });

    it('lets right expand beyond preferred when left is focused and shrunk', () => {
        const g = computeOverhangGeometry(1200, 400, 500, 240, 160, 'left');
        expect(g.overhanging).toBe(false);
        expect(g.leftWidth).toBe(400);
        expect(g.rightWidth).toBe(800);
        expect(g.dividerX).toBe(400);
    });

    it('overhangs when preferred sizes exceed container width, keeping divider on focused edge', () => {
        const rightFocused = computeOverhangGeometry(1000, 600, 700, 240, 160, 'right');
        expect(rightFocused.overhanging).toBe(true);
        expect(rightFocused.leftWidth).toBe(600);
        expect(rightFocused.rightWidth).toBe(700);
        expect(rightFocused.dividerX).toBe(300);

        const leftFocused = computeOverhangGeometry(1000, 600, 700, 240, 160, 'left');
        expect(leftFocused.overhanging).toBe(true);
        expect(leftFocused.leftWidth).toBe(600);
        expect(leftFocused.rightWidth).toBe(700);
        expect(leftFocused.dividerX).toBe(600);
    });
});

describe('placePopover', () => {
    it('Regression_2026_12_beside: keeps a tall fallback clear of its anchor', () => {
        const popover = document.createElement('div');
        Object.defineProperties(popover, {
            offsetWidth: { value: 200 },
            offsetHeight: { get: () => Math.min(600, parseFloat(popover.style.maxHeight) || Infinity) },
        });
        const anchor = { left: 10, top: 300, right: 910, bottom: 340 } as DOMRect;
        placePopover(popover, anchor, { beside: true });
        expect(popover.style.top).toBe('344px');
        expect(popover.style.maxHeight).toBe('416px');
        expect(popover.style.overflowY).toBe('auto');
    });

    it('places a popover beside its anchor, or on the left if the right has no room', () => {
        const popover = document.createElement('div');
        Object.defineProperties(popover, { offsetWidth: { value: 200 }, offsetHeight: { value: 100 } });
        const place = (left: number, top: number, width = 300) => {
            const anchor = { left, top, right: left + width, bottom: top + 40 } as DOMRect;
            placePopover(popover, anchor, { beside: true });
            return [popover.style.left, popover.style.top];
        };
        expect([window.innerWidth, window.innerHeight]).toEqual([1024, 768]);
        expect(place(10, 50)).toEqual(['314px', '50px']);
        expect(place(700, 700)).toEqual(['496px', '660px']);
        // Fits on neither side, so it goes under the anchor
        expect(place(10, 50, 900)).toEqual(['10px', '94px']);
    });
});

describe('OverhangSplitPane & SplitPane', () => {
    it('Regression_2026_12_native_split skips browser focus listeners on other heads', () => {
        initUi({ heads: [htmlHead, { rendersHtml: false }] });
        const addListener = vi.spyOn(window, 'addEventListener');
        try {
            render(<OverhangSplitPane rightOpen left="ChatPane" right="RightPane" />);
            expect(addListener.mock.calls.some(([event]) => event === 'blur')).toBe(false);
        } finally {
            cleanup();
            addListener.mockRestore();
            initUi({ heads: htmlHead });
        }
    });

    it('brings clicked pane to front without resizing', () => {
        const onFocus = vi.fn();
        render(
            <OverhangSplitPane
                rightOpen={true}
                focused="right"
                onFocusChange={onFocus}
                left={<div>ChatPane</div>}
                right={<div>RightPane</div>}
            />,
        );
        fireEvent.pointerDown(screen.getByText('ChatPane'));
        expect(onFocus).toHaveBeenCalledWith('left');
    });

    it('renders SplitPane with draggable separator', () => {
        render(
            <SplitPane primary="left" size={240}>
                <div>LeftChild</div>
                <div>RightChild</div>
            </SplitPane>,
        );
        expect(screen.getByText('LeftChild')).toBeInTheDocument();
        expect(screen.getByText('RightChild')).toBeInTheDocument();
        expect(screen.getByRole('separator')).toBeInTheDocument();
    });
});

describe('styles, theme, and reactivity', () => {
    it('Regression_2026_12_native_toggle names a setting switch independently of HTML labels', () => {
        render(<SettingToggle label="Group by folder" checked={false} onChange={() => {}} />);
        expect(screen.getByRole('switch')).toHaveAttribute('aria-label', 'Group by folder');
    });

    it('appends className by default and replaces only when replaceClass is true', () => {
        expect(makePartProps({ className: 'extra' }, 'arc-root').className).toBe('arc-root extra');
        expect(makePartProps({ className: 'only', replaceClass: true }, 'arc-root').className).toBe('only');
    });

    it('emits --arc-* variables for light and dark themes', () => {
        expect(themeToCssVars(lightTheme)['--arc-bg']).toBe('#f8fafc');
        expect(themeToCssVars(darkTheme)['--arc-bg']).toBe('#0f1117');
    });
});

describe('reactive state', () => {
    const adapters: [string, ReactivityAdapter][] = [
        ['simple', simpleReactivityAdapter],
        ['MobX', mobxReactivityAdapter],
        ['Legend', legendReactivityAdapter],
    ];

    it.each(adapters)('re-renders a reactive component when a field it read changes (%s)', (_name, adapter) => {
        setReactivityAdapter(adapter);
        const state = makeReactiveState({ count: 0, label: 'a' });
        const renders = vi.fn();
        const Counter = reactive(function Counter() {
            renders();
            return <span>{state.count}</span>;
        });
        render(<Counter />);
        expect(screen.getByText('0')).toBeInTheDocument();

        act(() => {
            state.count = 1;
        });
        expect(screen.getByText('1')).toBeInTheDocument();
        const count = renders.mock.calls.length;
        act(() => {
            state.label = 'b';
        });
        expect(renders).toHaveBeenCalledTimes(count);
    });

    it('compares values by identity, so the same value renders nothing again', () => {
        const items = ['x'];
        const state = makeReactiveState({ items });
        const renders = vi.fn();
        const List = reactive(function List() {
            renders();
            return <span>{state.items.join()}</span>;
        });
        render(<List />);
        const count = renders.mock.calls.length;
        act(() => {
            state.items = items;
        });
        expect(renders).toHaveBeenCalledTimes(count);
    });

    it('stops following fields that the last render didn\'t read', () => {
        const state = makeReactiveState({ showA: true, a: 'A', b: 'B' });
        const renders = vi.fn();
        const View = reactive(function View() {
            renders();
            return <span>{state.showA ? state.a : state.b}</span>;
        });
        render(<View />);
        act(() => {
            state.showA = false;
        });
        expect(screen.getByText('B')).toBeInTheDocument();
        const count = renders.mock.calls.length;
        act(() => {
            state.a = 'A2';
        });
        expect(renders).toHaveBeenCalledTimes(count);
    });

    it('renders once for all changes made in runInAction', () => {
        const state = makeReactiveState({ a: 1, b: 2 });
        const renders = vi.fn();
        const Sum = reactive(function Sum() {
            renders();
            return <span>{state.a + state.b}</span>;
        });
        render(<Sum />);
        const count = renders.mock.calls.length;
        act(() => {
            runInAction(() => {
                state.a = 10;
                state.b = 20;
            });
        });
        expect(screen.getByText('30')).toBeInTheDocument();
        expect(renders).toHaveBeenCalledTimes(count + 1);
    });

    it('forgets an unmounted component', () => {
        const state = makeReactiveState({ count: 0 });
        const renders = vi.fn();
        const Counter = reactive(function Counter() {
            renders();
            return <span>{state.count}</span>;
        });
        const { unmount } = render(<Counter />);
        unmount();
        const count = renders.mock.calls.length;
        state.count = 1;
        state.count = 2;
        expect(renders).toHaveBeenCalledTimes(count);
    });
});
