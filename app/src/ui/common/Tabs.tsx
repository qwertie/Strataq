import { observer } from '@legendapp/state/react';
import { type ReactNode } from 'react';

import { type Holder } from './holders.ts';

/** A row of tab buttons; the selected tab's key is kept in `selected` (undefined while none is). The caller shows
 *  the selected tab's content, so that tabs that are not shown are not rendered (and stop polling). */
export const Tabs = observer(function Tabs<K extends string>(p: {
    selected: Holder<K | undefined>;
    tabs: readonly (readonly [key: K, label: ReactNode])[];
    className?: string;
}) {
    return (
        <div className={`tabs ${p.className ?? ''}`} role="tablist">
            {p.tabs.map(([key, label]) =>
                <button key={key} type="button" role="tab" className="tab" aria-selected={p.selected.get() === key}
                    onClick={() => p.selected.set(key)}>
                    {label}
                </button>)}
        </div>);
});
