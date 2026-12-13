import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { chooseLanguage, mergeCatalogs, setTranslations, setTranslator, t, translate } from '../i18n.js';
import { computeOverhangGeometry, OverhangSplitPane } from '../layout/OverhangSplitPane.js';
import { SplitPane } from '../layout/SplitPane.js';
import { plainReactivityAdapter, setReactivityAdapter, WatchableBase } from '../reactivity.js';
import { makePartProps } from '../styles.js';
import { darkTheme, lightTheme, themeToCssVars } from '../theme.js';

afterEach(() => {
    cleanup();
    setTranslator(undefined);
    setTranslations({}, 'en');
    setReactivityAdapter(plainReactivityAdapter);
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

describe('OverhangSplitPane & SplitPane', () => {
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

describe('i18n, styles, theme, and reactivity', () => {
    it('translates via catalog and custom translator plugin', () => {
        const catalog = mergeCatalogs([{ Send: { de: 'Senden' }, 'Ask {m}': { de: 'Frag {m}' } }]);
        expect(translate(catalog, 'de', 'Send')).toBe('Senden');
        expect(translate(catalog, 'de', 'Ask {m}', { m: 'Qwen' })).toBe('Frag Qwen');
        expect(chooseLanguage(['fr-CA', 'en-US'])).toBe('fr');

        setTranslator(en => `[custom:${en}]`);
        expect(t('Archive')).toBe('[custom:Archive]');
    });

    it('appends className by default and replaces only when replaceClass is true', () => {
        expect(makePartProps({ className: 'extra' }, 'arc-root').className).toBe('arc-root extra');
        expect(makePartProps({ className: 'only', replaceClass: true }, 'arc-root').className).toBe('only');
    });

    it('emits --arc-* variables for light and dark themes', () => {
        expect(themeToCssVars(lightTheme)['--arc-bg']).toBe('#f8fafc');
        expect(themeToCssVars(darkTheme)['--arc-bg']).toBe('#0f1117');
    });

    it('notifies WatchableBase subscribers and unsubscribes cleanly', () => {
        class Counter extends WatchableBase {
            bump() {
                this.notify();
            }
        }
        const c = new Counter();
        const fn = vi.fn();
        const unsub = c.subscribe(fn);
        c.bump();
        expect(fn).toHaveBeenCalledTimes(1);
        unsub();
        c.bump();
        expect(fn).toHaveBeenCalledTimes(1);
    });
});
