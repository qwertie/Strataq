/** A bar that fills from the left as work gets done. `fraction` is the part done, from 0 to 1; without one, the bar
 *  shows that work goes on whose end is not known. */
export function ProgressBar(p: { fraction?: number; label?: string }) {
    const percent = p.fraction == null ? undefined : Math.min(Math.max(p.fraction, 0), 1) * 100;
    return (
        <div className={`progress-bar${percent == null ? ' is-unknown' : ''}`} role="progressbar" aria-label={p.label}
            aria-valuenow={percent == null ? undefined : Math.round(percent)}>
            <div className="progress-fill" style={percent == null ? undefined : { width: `${percent}%` }}/>
        </div>);
}
