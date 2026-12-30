import { c, isHtmlHead } from '@loyc/hydral/react';
import React, { useEffect, useRef, useState } from 'react';

import { cx } from '../styles.js';
import type { TerminalBackend } from '../terminals/terminal-types.js';
import { t } from '../translation.js';

/** Props for `TerminalView`. */
export interface TerminalViewProps {
    backend: TerminalBackend;
    /** `TerminalOpenOptions.id`; changing it attaches to another terminal. */
    terminalId: string;
    /** Folder a new shell starts in. */
    cwd?: string;
    /** Called once the terminal opens, to get text to type into it, e.g. a command and `"\r"`. */
    takeInitialInput?(): string | undefined;
    className?: string;
}

/** Shows a terminal of a `TerminalBackend` with xterm.js (`@xterm/xterm` and `@xterm/addon-fit`,
 *  optional peer dependencies, loaded when first shown; also import `@xterm/xterm/css/xterm.css`
 *  once). It fits the terminal to its own size, and detaches (leaving the shell running) when
 *  unmounted. Heads that don't render HTML show a note instead. */
export function TerminalView(p: TerminalViewProps) {
    const hostRef = useRef<HTMLDivElement>(null);
    const latest = useRef(p);
    latest.current = p;
    const [error, setError] = useState<string>();

    useEffect(() => {
        if (!isHtmlHead()) {
            return;
        }
        let cleanup: (() => void) | undefined;
        let disposed = false;
        loadXterm().then(({ Terminal, FitAddon }) => {
            const host = hostRef.current;
            if (disposed || !host) {
                return;
            }
            const style = getComputedStyle(host);
            const terminal = new Terminal({
                cursorBlink: true,
                fontFamily: readVariable(style, '--arc-mono'),
                fontSize: 13,
                theme: {
                    background: readVariable(style, '--arc-code-bg'),
                    foreground: readVariable(style, '--arc-text'),
                    cursor: readVariable(style, '--arc-text'),
                },
            });
            const fit = new FitAddon();
            terminal.loadAddon(fit);
            terminal.open(host);
            fit.fit();
            const { cols, rows } = terminal;
            const session = p.backend.open({ id: p.terminalId, cwd: p.cwd, cols, rows });
            const stopData = session.onData(data => terminal.write(data));
            const stopExit = session.onExit(() => terminal.write(`\r\n${t('[The terminal ended]')}\r\n`));
            const input = terminal.onData(data => session.write(data));
            const resize = terminal.onResize(size => session.resize(size.cols, size.rows));
            const observer = new ResizeObserver(() => fit.fit());
            observer.observe(host);
            const initialInput = latest.current.takeInitialInput?.();
            if (initialInput) {
                session.write(initialInput);
            }
            cleanup = () => {
                observer.disconnect();
                input.dispose();
                resize.dispose();
                stopData();
                stopExit();
                session.detach();
                terminal.dispose();
            };
        }).catch((failure: unknown) => {
            setError(t("Can't show the terminal. Are @xterm/xterm and @xterm/addon-fit installed? ({error})",
                { error: failure instanceof Error ? failure.message : String(failure) }));
        });
        return () => {
            disposed = true;
            cleanup?.();
        };
    }, [p.backend, p.terminalId]);

    const errorClass = cx('arc-terminal arc-error', p.className);
    return error ? <c.Div className={errorClass}>{error}</c.Div> : (
        <c.Html fallback={<c.Div className={errorClass}>{t('Terminals can be shown only in a browser.')}</c.Div>}>
            <div ref={hostRef} className={cx('arc-terminal', p.className)} />
        </c.Html>
    );
}

async function loadXterm() {
    const [{ Terminal }, { FitAddon }] = await Promise.all([import('@xterm/xterm'), import('@xterm/addon-fit')]);
    return { Terminal, FitAddon };
}

/** Reads a CSS variable (`undefined` if unset), for xterm.js, which draws on a canvas. */
function readVariable(style: CSSStyleDeclaration, name: string): string | undefined {
    return style.getPropertyValue(name).trim() || undefined;
}
