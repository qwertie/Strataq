/** Outlines of the icons, drawn on a 24 x 24 grid. */
const PATHS = {
    chat: 'M4 5h16v11H9l-5 4V5z',
    models: 'M12 3l9 5-9 5-9-5 9-5zM3 12.5l9 5 9-5M3 17l9 5 9-5',
    activity: 'M3 12h4l3-8 4 16 3-8h4',
    tuning: 'M5 3v8M5 15v6M12 3v4M12 11v10M19 3v10M19 17v4M2.5 13h5M9.5 9h5M16.5 15h5',
    connect: 'M9 3v5M15 3v5M6 8h12v4a6 6 0 0 1-12 0V8zM12 18v3',
    preferences: 'M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6zM12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.3 5.3l2.1 2.1M16.6 16.6'
        + 'l2.1 2.1M5.3 18.7l2.1-2.1M16.6 7.4l2.1-2.1',
    stop: 'M7 7h10v10H7z',
    edit: 'M4 20l1-5L16 4l4 4L9 19l-5 1z',
    delete: 'M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13',
    copy: 'M9 9h11v11H9zM5 15H4V4h11v1',
    add: 'M12 5v14M5 12h14',
} as const;
export type IconName = keyof typeof PATHS;

/** A line icon in the color and size of the text around it. */
export function Icon(p: { name: IconName; size?: number }) {
    return (
        <svg className="icon" width={p.size ?? 18} height={p.size ?? 18} viewBox="0 0 24 24" fill="none"
            stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
            <path d={PATHS[p.name]}/>
        </svg>);
}
