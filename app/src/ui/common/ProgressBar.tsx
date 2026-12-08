import { type ReactNode } from 'react';

import { FlexRow } from './layout.tsx';

/** A bar that fills from the left as work gets done, with `children` (the percent, say) on its right. `fraction`
 *  is the part done, from 0 to 1. */
export function ProgressBar(p: { fraction: number; children?: ReactNode }) {
    const percent = Math.min(Math.max(p.fraction, 0), 1) * 100;
    return (
        <FlexRow align="center" style={{ flex: 1, minWidth: 160 }}>
            <div className="progress-bar" role="progressbar" aria-valuenow={Math.round(percent)}>
                <div className="progress-fill" style={{ width: `${percent}%` }}/>
            </div>
            {p.children && <span className="small muted" style={{ whiteSpace: 'nowrap' }}>{p.children}</span>}
        </FlexRow>);
}
