/** A small line chart of recent values, scaled to its largest value or to `max` if that is larger (missing values
 *  are gaps). */
export function Sparkline(p: { values: (number | undefined)[]; color?: string; max?: number }) {
    const width = 200, height = 34;
    const max = Math.max(1e-9, p.max ?? 0, ...p.values.filter(v => v != null && Number.isFinite(v)) as number[]);
    const step = width / Math.max(1, p.values.length - 1);
    const path = p.values.map((v, i) =>
        v == null || !Number.isFinite(v) ? '' : `${i * step},${(height - 2 - (v / max) * (height - 4)).toFixed(1)}`)
        .reduce((d, point, i, all) => d + (point ? `${!all[i - 1] ? 'M' : 'L'}${point} ` : ''), '');
    return (
        <svg className="sparkline" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden>
            <path d={path} fill="none" stroke={p.color ?? 'var(--accent)'} strokeWidth="1.5"
                vectorEffect="non-scaling-stroke"/>
        </svg>);
}
