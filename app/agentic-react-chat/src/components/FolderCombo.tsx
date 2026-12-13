import type { Holder } from 'holders';
import React, { useId, useRef, useState } from 'react';

import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';

/** Editable working-folder picker with keyboard navigation and a native browse action. */
export const FolderCombo = reactive(function FolderCombo(p: {
    value: Holder<string>;
    listFolders(): Promise<string[]>;
    browse?(): void;
}) {
    const listId = useId();
    const input = useRef<HTMLInputElement>(null);
    const [open, setOpen] = useState(false);
    const [folders, setFolders] = useState<string[]>([]);
    const [active, setActive] = useState(-1);
    const [edited, setEdited] = useState<string>();
    const count = folders.length + Number(Boolean(p.browse));
    const value = edited ?? p.value.get();

    return (
        <div className="arc-folder-combo" onBlur={event => {
            if (!event.currentTarget.contains(event.relatedTarget)) {
                commit();
                setOpen(false);
            }
        }}>
            <input ref={input} role="combobox" aria-label={t('Working folder')} aria-expanded={open}
                aria-controls={listId} aria-activedescendant={open && active >= 0 ? optionId(active) : undefined}
                placeholder={t('Working folder')} value={value} onChange={e => setEdited(e.target.value)}
                onKeyDown={onKeyDown} />
            <button type="button" className="arc-folder-arrow" aria-label={t('Show working folders')}
                onMouseDown={e => e.preventDefault()} onClick={() => {
                    input.current?.focus();
                    if (open) {
                        setOpen(false);
                    } else {
                        show();
                    }
                }}>▾</button>
            {open && (
                <div className="arc-folder-options" id={listId} role="listbox" aria-label={t('Working folders')}>
                    {[...folders, ...(p.browse ? [t('Browse folder...')] : [])].map((label, index) => (
                        <div key={index} id={optionId(index)} role="option" aria-selected={active === index}
                            onMouseDown={e => e.preventDefault()} onMouseEnter={() => setActive(index)}
                            onClick={() => choose(index)}>{label}</div>
                    ))}
                </div>
            )}
        </div>
    );

    function optionId(index: number) {
        return `${listId}-${index}`;
    }

    function show() {
        setActive(-1);
        setOpen(true);
        void p.listFolders().then(setFolders);
    }

    function commit() {
        if (edited !== undefined) {
            p.value.set(edited);
            setEdited(undefined);
        }
    }

    function choose(index: number) {
        if (index < folders.length) {
            p.value.set(folders[index]);
            setEdited(undefined);
        } else {
            commit();
            p.browse?.();
        }
        setOpen(false);
        input.current?.focus();
    }

    function onKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
        if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
            e.preventDefault();
            if (!open) {
                show();
            } else if (count) {
                const next = e.key === 'ArrowDown' ? (active + 1) % count : (active <= 0 ? count - 1 : active - 1);
                setActive(next);
                document.getElementById(optionId(next))?.scrollIntoView?.({ block: 'nearest' });
            }
        } else if (e.key === 'Enter') {
            e.preventDefault();
            if (open && active >= 0) {
                choose(active);
            } else {
                commit();
                setOpen(false);
            }
        } else if (e.key === 'Escape') {
            setOpen(false);
            setEdited(undefined);
        }
    }
});
