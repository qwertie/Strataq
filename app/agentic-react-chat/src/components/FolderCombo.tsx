import type { Holder } from '@loyc/hydral';
import { e } from '@loyc/hydral/react';
import React, { useState } from 'react';

import { reactive } from '../reactivity.js';
import { t } from '../translation.js';

/** The option that browses for a folder (`browse`), which no typed text can be. */
const BROWSE = '\0browse';

/** Editable working-folder picker (an `e.ComboBox`) that suggests the folders of `listFolders`,
 *  then, if there is a `browse` action (e.g. the OS's folder picker), Browse folder... Typed text is
 *  stored when the box loses the focus or the user presses Enter; a suggestion, when chosen. */
export const FolderCombo = reactive(function FolderCombo(p: {
    value: Holder<string>;
    listFolders(): Promise<string[]>;
    browse?(): void;
}) {
    const [folders, setFolders] = useState<string[]>([]);
    const [edited, setEdited] = useState<string>();

    return (
        <e.ComboBox className="arc-folder-combo" label={t('Working folder')} labelPlacement="none"
            placeholder={t('Working folder')}
            list={p.browse ? [...folders, BROWSE] : folders}
            stringify={folder => (folder === BROWSE ? t('Browse folder...') : folder)}
            value={{ get: () => edited ?? p.value.get(), set: store }}
            onFocus={() => void p.listFolders().then(setFolders)}
            onBlur={commit}
            onKeyDown={event => {
                if (event.key === 'Enter' && !event.defaultPrevented) {
                    commit();
                } else if (event.key === 'Escape') {
                    setEdited(undefined);
                }
            }} />
    );

    /** Keeps typed text until it is committed, but stores a suggestion at once. */
    function store(text: string) {
        if (text === BROWSE) {
            commit();
            p.browse?.();
        } else if (folders.includes(text)) {
            p.value.set(text);
            setEdited(undefined);
        } else {
            setEdited(text);
        }
    }

    function commit() {
        if (edited !== undefined) {
            p.value.set(edited);
            setEdited(undefined);
        }
    }
});
