import { observer } from '@legendapp/state/react';

import { isDesktopApp, pickPath } from '../common/desktop.ts';
import { Button, TextField, type FieldProps } from '../common/fields.tsx';

/** A text box for a file or folder path. In the desktop app it has a "Browse…" button that opens the system's file
 *  dialog; a browser cannot tell the page a chosen file's path, so there the path is typed. */
export const PathField = observer(function PathField(p: FieldProps<string | undefined> & {
    kind: 'file' | 'folder';
    /** Folder that relative paths start from, where the dialog opens when the field is empty. */
    startFolder?: string;
}) {
    const browse = () => pickPath(p.kind, p.value.get(), p.startFolder)
        .then(path => path && p.value.set(path), e => alert(`The file dialog did not open: ${e}`));
    return (
        <TextField {...p} monospace
            after={isDesktopApp() && <Button disabled={p.disabled} onClick={browse}>Browse…</Button>}/>);
});
