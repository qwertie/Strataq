/**
 *  Planning the download of some tensors of a large safetensors release (Qwen3.8's drafter: the `mtp.*` tensors of
 *  Qwen's 131 files) into one small safetensors file of their own, which packs/drafter-gguf.ts reads like the
 *  release's files.
 */
import { type TensorDownload } from '../base/downloads.ts';
import { fetchBytes, getHuggingFaceUrl, TransferError, type ByteRange } from './transfer.ts';

/** One tensor of a safetensors header. */
interface HeaderTensor {
    dtype: string;
    shape: number[];
    /** Start and end of its data, after the header. */
    data_offsets: [number, number];
}

/** Gets what downloadRanges writes to make the safetensors file of `t`: the file's header (`head`), made here, and
 *  the byte ranges of the tensors' data in the release's files, in the header's order. Throws a TransferError if
 *  their size is not the one the catalog states (the release changed). */
export async function planTensorFile(t: TensorDownload, signal?: AbortSignal)
    : Promise<{ head: Buffer; ranges: ByteRange[] }> {
    const getUrl = (file: string) => getHuggingFaceUrl(t.repo, t.revision, file);
    const indexText = String(await fetchBytes(getUrl('model.safetensors.index.json'), 0, undefined, signal));
    const index = JSON.parse(indexText) as { weight_map: Record<string, string> };
    const files = [...new Set(Object.entries(index.weight_map).filter(([name]) => name.startsWith(t.prefix))
        .map(([, file]) => file))].sort();
    const header: Record<string, HeaderTensor> = {};
    const ranges: ByteRange[] = [];
    let offset = 0;
    for (const file of files) {
        const url = getUrl(file);
        const headerSize = Number((await fetchBytes(url, 0, 8, signal)).readBigUInt64LE());
        const headerText = String(await fetchBytes(url, 8, headerSize, signal));
        const tensors = JSON.parse(headerText) as Record<string, HeaderTensor>;
        const wanted = Object.entries(tensors).filter(([n]) => n.startsWith(t.prefix));
        for (const [name, tensor] of wanted.sort(([a], [b]) => a.localeCompare(b))) {
            const [start, end] = tensor.data_offsets;
            header[name] = { ...tensor, data_offsets: [offset, offset + end - start] };
            ranges.push({ url, start: 8 + headerSize + start, length: end - start });
            offset += end - start;
        }
    }
    if (offset !== t.size)
        throw new TransferError(`The ${t.prefix}* tensors of ${t.repo} take ${offset} bytes, not the ${t.size} that `
            + 'Strataq expects; Strataq\'s list of downloads needs an update.');
    return { head: makeHeader(header), ranges };
}

/** Gets the start of a safetensors file with these tensors: the header's size, then the header, padded with spaces
 *  to a multiple of 8 bytes as safetensors writers do. */
function makeHeader(tensors: Record<string, HeaderTensor>): Buffer {
    const json = Buffer.from(JSON.stringify(tensors));
    const padded = Buffer.concat([json, Buffer.alloc((8 - json.length % 8) % 8, ' ')]);
    const size = Buffer.alloc(8);
    size.writeBigUInt64LE(BigInt(padded.length));
    return Buffer.concat([size, padded]);
}
