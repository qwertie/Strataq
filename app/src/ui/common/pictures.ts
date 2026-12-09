import { t } from '../i18n.ts';

/** Longest side, in pixels, of a picture that readPictureFile keeps as it is; a larger one is scaled down to it. */
const MAX_SIDE = 2048;

/** Most bytes of a picture file that readPictureFile keeps as it is; a larger one is redrawn smaller. */
const MAX_BYTES = 4 << 20;

/** Reads a picture file (from a file box, the clipboard or a drop) as a data: URL. A picture over MAX_SIDE pixels
 *  or MAX_BYTES is redrawn as a JPEG of at most MAX_SIDE pixels a side, which keeps a message (and the browser
 *  storage it is kept in) small while keeping more detail than the models read. */
export async function readPictureFile(file: Blob): Promise<string> {
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
    if (scale === 1 && file.size <= MAX_BYTES) {
        bitmap.close();
        return readAsDataUrl(file);
    }
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    const context = canvas.getContext('2d')!;
    // JPEG has no transparency: transparent areas become white, as the server would make them
    context.fillStyle = '#fff';
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    return canvas.toDataURL('image/jpeg', 0.92);
}

/** Gets the picture files among a clipboard's or a drop's files. */
export function getPictureFiles(files: FileList | null | undefined): File[] {
    return [...files ?? []].filter(f => f.type.startsWith('image/'));
}

/** Encodes a browser file for a message sent to the server. */
function readAsDataUrl(file: Blob): Promise<string> {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(reader.error ?? new Error(t('The picture could not be read.')));
        reader.readAsDataURL(file);
    });
}
