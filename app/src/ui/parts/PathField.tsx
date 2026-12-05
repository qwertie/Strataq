import { observer, useObservable } from '@legendapp/state/react';
import { useEffect, useState } from 'react';

import { Dialog } from '../common/Dialog.tsx';
import { Button, TextField, type FieldProps } from '../common/fields.tsx';
import { FlexColumn, FlexRow } from '../common/layout.tsx';
import { callApi } from '../data/server.ts';

/** A folder listing from the server's `GET /api/files`. */
interface Listing {
    path: string;
    parent: string;
    separator: string;
    entries: { name: string; folder: boolean; size: number }[];
}

/** A text box for a file or folder path, with a "Browse…" button that picks one on the server's computer
 *  (which, in the desktop app and in a browser on the same PC, is the reader's own). */
export const PathField = observer(function PathField(p: FieldProps<string | undefined> & {
    kind: 'file' | 'folder';
    /** Folder the browser opens in when the field is empty. */
    startFolder?: string;
}) {
    const browsing = useObservable(false);
    return (
        <FlexRow align="flex-end" style={p.style}>
            <TextField {...p} monospace style={{ flex: 1 }}/>
            <Button disabled={p.disabled} onClick={() => browsing.set(true)}>Browse…</Button>
            {browsing.get() &&
                <FilePicker kind={p.kind} start={p.value.get() || p.startFolder || ''}
                    onPick={path => {
                        p.value.set(path);
                        browsing.set(false);
                    }}
                    onCancel={() => browsing.set(false)}/>}
        </FlexRow>);
});

/** A dialog that walks the server's folders to pick a file or folder. */
function FilePicker(p: { kind: 'file' | 'folder'; start: string; onPick(path: string): void; onCancel(): void }) {
    const [listing, setListing] = useState<Listing>();
    const [error, setError] = useState('');
    const open = (path: string) => callApi<Listing>('GET', `/api/files?path=${encodeURIComponent(path)}`)
        .then(l => {
            setListing(l);
            setError('');
        }, e => setError((e as Error).message));
    // Start in the folder of a file that is already chosen
    useEffect(() => void open(p.start.replace(/[\\/][^\\/]*\.[^\\/]*$/, '')), []);
    const join = (name: string) => listing!.path.replace(/[\\/]$/, '') + listing!.separator + name;

    return (
        <Dialog title={p.kind === 'file' ? 'Choose a file' : 'Choose a folder'} onClose={p.onCancel} buttons={<>
            <Button onClick={p.onCancel}>Cancel</Button>
            {p.kind === 'folder' && <Button variant="primary" disabled={!listing}
                onClick={() => p.onPick(listing!.path)}>Use this folder</Button>}
        </>}>
            <FlexColumn gap={6}>
                <FlexRow align="center">
                    <Button disabled={!listing} onClick={() => open(listing!.parent)}>⬆ Up</Button>
                    <code style={{ overflowWrap: 'anywhere' }}>{listing?.path}</code>
                </FlexRow>
                {error && <div className="error-box">{error}</div>}
                <div className="data-table-wrap" style={{ height: '50vh', padding: 4 }}>
                    {listing?.entries.map(e =>
                        <div key={e.name} className="file-entry"
                            onClick={() => (e.folder ? open(join(e.name)) : p.kind === 'file' && p.onPick(join(e.name)))}>
                            {e.folder ? '📁' : '📄'} {e.name}
                        </div>)}
                </div>
            </FlexColumn>
        </Dialog>);
}
