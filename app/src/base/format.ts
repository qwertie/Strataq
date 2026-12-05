/** Formats a whole number with thousands separators: 65536 → "65,536". */
export function formatInt(n: number | undefined): string {
    return n == null || !Number.isFinite(n) ? '–' : Math.round(n).toLocaleString('en-US');
}

/** Formats a size in bytes in GiB or MiB: 1.5 GiB, 512 MiB. */
export function formatBytes(bytes: number | undefined): string {
    if (bytes == null)
        return '–';
    const gib = bytes / 2 ** 30;
    return gib >= 1 ? `${gib.toFixed(gib >= 100 ? 0 : 1)} GiB` : `${Math.round(bytes / 2 ** 20)} MiB`;
}

/** Formats a rate with one decimal: 12.34 → "12.3". */
export function formatRate(n: number | undefined): string {
    return n == null || !Number.isFinite(n) ? '–' : n.toFixed(1);
}

/** Formats a duration in seconds: "850 ms", "12.3 s", "4 min 10 s". */
export function formatSeconds(s: number | undefined): string {
    if (s == null)
        return '–';
    if (s < 1)
        return `${Math.round(s * 1000)} ms`;
    return s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

/** Formats a Unix time in milliseconds as a local time of day. */
export function formatTime(ms: number): string {
    return new Date(ms).toLocaleTimeString();
}
