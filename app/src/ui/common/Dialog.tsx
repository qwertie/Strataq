import { observable } from '@legendapp/state';
import { observer } from '@legendapp/state/react';
import { useEffect, useRef, type ReactNode } from 'react';

import { t } from '../i18n.ts';
import { Button } from './fields.tsx';
import { FlexRow } from './layout.tsx';

/** The dialogs on the page, in the order they opened; Escape closes only the last. */
const openDialogs: object[] = [];

/** A modal box over the page. Escape or a click outside calls `onClose`. A dialog may open another over it. */
export function Dialog(p: { title: ReactNode; onClose(): void; children: ReactNode; buttons?: ReactNode;
    width?: number }) {
    const self = useRef({});
    useEffect(() => {
        openDialogs.push(self.current);
        return () => void openDialogs.splice(openDialogs.indexOf(self.current), 1);
    }, []);
    useEffect(() => {
        const onKey = (e: KeyboardEvent) => {
            if (e.key === 'Escape' && openDialogs.at(-1) === self.current)
                p.onClose();
        };
        window.addEventListener('keydown', onKey);
        return () => window.removeEventListener('keydown', onKey);
    }, [p.onClose]);
    return (
        <div className="dialog-backdrop" onMouseDown={e => e.target === e.currentTarget && p.onClose()}>
            <div className="dialog" role="dialog" aria-modal="true" style={p.width ? { width: p.width } : undefined}>
                <h2 style={{ marginBottom: 12, fontSize: 17 }}>{p.title}</h2>
                {p.children}
                {p.buttons && <FlexRow justify="flex-end" className="dialog-buttons">{p.buttons}</FlexRow>}
            </div>
        </div>);
}

/** Questions waiting for an answer, shown by `DialogHost`. */
const questions$ = observable<Question[]>([]);

interface Question {
    title: string;
    message: ReactNode;
    confirmLabel: string;
    /** The label of the button that declines; default "Cancel". */
    cancelLabel?: string;
    danger?: boolean;
    answer(ok: boolean): void;
}

/** Asks the reader to confirm an action; resolves to true if they did. Needs a `DialogHost` on the page. */
export function askToConfirm(q: Omit<Question, 'answer'>): Promise<boolean> {
    return new Promise(resolve => questions$.push({ ...q, answer: resolve }));
}

/** Shows the questions of `askToConfirm`. Render it once, near the root of the page. */
export const DialogHost = observer(function DialogHost() {
    const q = questions$.get()[0];
    if (!q)
        return null;
    const answer = (ok: boolean) => {
        questions$.shift();
        q.answer(ok);
    };
    return (
        <Dialog title={q.title} onClose={() => answer(false)} width={460} buttons={<>
            <Button onClick={() => answer(false)}>{q.cancelLabel ?? t('Cancel')}</Button>
            <Button autoFocus variant={q.danger ? 'danger' : 'primary'} onClick={() => answer(true)}>
                {q.confirmLabel}
            </Button>
        </>}>
            {q.message}
        </Dialog>);
});
