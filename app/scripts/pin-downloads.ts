/**
 *  Fills in or checks the sizes and SHA-256 hashes in data/downloadable-models.json, the models Strataq can
 *  download, from Hugging Face: each file's size and hash as the Hub lists them at the file's commit (its Git LFS
 *  pointer), and for tensors taken from a larger release (Qwen3.8's drafter), the bytes of their data, which the
 *  headers of the safetensors files that hold them give; and the memory each pack's weights take, which the headers
 *  of its GGUF files give. It also checks from those headers that its engine can run each pack's weights (packs.ts's
 *  getUnsupportedTypes) and that Strataq can make the engine's pack of each Qwen pack (qwen38-pack.ts's
 *  checkTensorTypes), and fails for a pack that fails either, which the catalog must not offer.
 *
 *      npm run ts -- scripts/pin-downloads.ts [--check] [--remove-unsupported]
 *
 *  Without --check it writes the Hub's values into the file and prints what changed; with --check it only prints
 *  the differences, and fails if there are any. --remove-unsupported removes the packs that fail those checks from
 *  the file instead of failing (not with --check). It sends HF_TOKEN, if set, for gated repositories.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { parseArgs } from 'node:util';

import type {
    DownloadableModels, DownloadAddon, DownloadFile, DownloadPack, TensorDownload,
} from '../src/base/downloads.ts';
import { hasTypeLimits } from '../src/base/engine-tensor-types.ts';
import { makeHttpError, retryRequest } from '../src/downloads/transfer.ts';
import { getGgufModel, getTensorBytesWithout, readGgufHeader, type GgufFile } from '../src/packs/gguf.ts';
import { getUnsupportedTypes } from '../src/packs/packs.ts';
import { checkTensorTypes } from '../src/packs/qwen38-pack.ts';

/** The catalog this script fills in. */
const CATALOG = path.resolve(import.meta.dirname, '../../data/downloadable-models.json');
const HUB = 'https://huggingface.co';
/** The tables the engines read from the SSD rather than hold in memory, as llama.cpp's files call them: Qwen3.8's
 *  per-layer embedding table, and DeepSeek's Engram (both `per_layer_token_embd`). */
const SSD_TABLES: ReadonlySet<string> = new Set(['per_layer_token_embd.weight']);
/** Headers of every request to the Hub. */
const HEADERS: Record<string, string> = process.env.HF_TOKEN
    ? { Authorization: `Bearer ${process.env.HF_TOKEN}` } : {};

/** Where the Hub keeps a file's size and SHA-256: its Git LFS pointer. */
interface LfsPointer {
    size: number;
    oid: string;
}

async function main() {
    const { values: o } = parseArgs({ options: { check: { type: 'boolean', default: false },
        'remove-unsupported': { type: 'boolean', default: false } } });
    if (o.check && o['remove-unsupported'])
        throw new Error('--remove-unsupported changes the file, which --check does not.');
    const catalog = JSON.parse(readFileSync(CATALOG, 'utf8')) as DownloadableModels;
    const addons = catalog.families.flatMap(f => f.addons);
    const files = [...catalog.families.flatMap(f => f.packs.flatMap(p => p.files)),
        ...addons.flatMap(a => a.files ?? [])];
    const tensorSets = addons.flatMap(a => a.tensors ? [a.tensors] : []);
    // Sets, because a file that several packs share is listed once for each
    const changes = new Set<string>(), problems = new Set<string>();
    const setValue = <T, K extends keyof T & string>(target: T, key: K, value: T[K], label: string) => {
        if (target[key] !== value)
            changes.add(`${label}: ${key} ${String(target[key])} -> ${String(value)}`);
        target[key] = value;
    };

    for (const { repo, revision } of [...files, ...tensorSets]) {
        if (!/^[0-9a-f]{40}$/.test(revision))
            problems.add(`${repo}: revision ${revision} is not a full commit hash`);
    }
    const pointers = await getLfsPointers(files);
    for (const file of files) {
        const label = `${file.repo}/${file.path}`, pointer = pointers.get(getFileKey(file));
        if (!pointer)
            problems.add(`${label}: not at the Hub at ${file.revision}, or not in Git LFS (no SHA-256 listed)`);
        else {
            setValue(file, 'size', pointer.size, label);
            setValue(file, 'sha256', pointer.oid, label);
        }
    }
    for (const tensors of tensorSets)
        setValue(tensors, 'size', await getTensorBytes(tensors), `${tensors.repo} ${tensors.prefix}*`);
    for (const family of catalog.families) {
        for (const pack of [...family.packs]) {
            const label = `${family.id} ${pack.id}`, headers = await readHeaders(pack);
            setValue(pack, 'memoryGB', getMemoryGB(headers), label);
            const why = getUnusableReason(family.arch, headers);
            if (why && o['remove-unsupported']) {
                family.packs.splice(family.packs.indexOf(pack), 1);
                changes.add(`${label}: removed, because ${why}`);
            } else if (why) {
                problems.add(`${label}: ${why}`);
            }
        }
    }

    for (const line of [...problems, ...changes])
        console.log(line);
    if (o.check)
        process.exitCode = problems.size || changes.size ? 1 : 0;
    else {
        writeFileSync(CATALOG, JSON.stringify(getOrdered(catalog), null, 2) + '\n');
        console.log(`${changes.size} values changed in ${CATALOG}`);
        process.exitCode = problems.size ? 1 : 0;
    }
}

/** Gets why Strataq cannot run a pack of a model of `arch` whose GGUF files' headers are `headers`: its engine
 *  cannot run some of its types, or Strataq cannot make the engine's pack of it; undefined if it can. */
function getUnusableReason(arch: string, headers: GgufFile[]): string | undefined {
    if (!hasTypeLimits(arch))
        return undefined;
    const model = getGgufModel(headers);
    const types = getUnsupportedTypes(model, arch);
    if (types.length)
        return `its engine cannot run the types ${types.join(', ')}`;
    try {
        if (arch === 'qwen4exp')
            checkTensorTypes(model);
    } catch (e) {
        return (e as Error).message;
    }
    return undefined;
}

/** Gets the Git LFS pointers of `files` from the Hub (one request per repository and commit), by getFileKey. */
async function getLfsPointers(files: DownloadFile[]): Promise<Map<string, LfsPointer>> {
    const commits = getGroups(files, f => `${f.repo}@${f.revision}`);
    const pointers = new Map<string, LfsPointer>();
    for (const group of commits.values()) {
        const { repo, revision } = group[0];
        const entries = await getJson(`${HUB}/api/models/${repo}/paths-info/${revision}`, {
            method: 'POST', headers: { ...HEADERS, 'Content-Type': 'application/json' },
            body: JSON.stringify({ paths: [...new Set(group.map(f => f.path))], expand: false }),
        }) as { path: string; lfs?: LfsPointer }[];
        for (const entry of entries) {
            if (entry.lfs)
                pointers.set(getFileKey({ repo, revision, path: entry.path }), entry.lfs);
        }
    }
    return pointers;
}

/** Gets what identifies a file of a repository at a commit in getLfsPointers' map. */
function getFileKey(f: Pick<DownloadFile, 'repo' | 'revision' | 'path'>) {
    return `${f.repo}@${f.revision}/${f.path}`;
}

/** Reads the headers of the GGUF files of `pack` by byte ranges. */
async function readHeaders(pack: DownloadPack): Promise<GgufFile[]> {
    const headers: GgufFile[] = [];
    for (const file of pack.files) {
        const url = getFileUrl(file.repo, file.revision, file.path);
        headers.push({ path: file.path, size: file.size,
            ...await readGgufHeader(file.size, length => readRange(url, 0, length), 1 << 20) });
    }
    return headers;
}

/** Gets the memory the weights of a pack take, in GB rounded to 0.1: the bytes of its GGUF files' tensors but
 *  SSD_TABLES, which the files' `headers` give. */
function getMemoryGB(headers: GgufFile[]): number {
    const bytes = headers.reduce((sum, header) => sum + getTensorBytesWithout(header, SSD_TABLES), 0);
    return Math.round(bytes / 1e8) / 10;
}

/** Gets the bytes of the data of the tensors `t` names, which the safetensors files of its release hold: the
 *  release's model.safetensors.index.json says which file holds each tensor, and each file's header says where. */
async function getTensorBytes(t: TensorDownload): Promise<number> {
    const resolve = (file: string) => getFileUrl(t.repo, t.revision, file);
    const index = await getJson(resolve('model.safetensors.index.json')) as { weight_map: Record<string, string> };
    const byFile = getGroups(Object.keys(index.weight_map).filter(n => n.startsWith(t.prefix)),
        n => index.weight_map[n]);
    if (!byFile.size)
        throw new Error(`${t.repo}: no tensor's name starts with ${t.prefix}`);
    const sums = await Promise.all([...byFile].map(async ([file, names]) => {
        const header = await readSafetensorsHeader(resolve(file));
        return names.reduce((sum, name) => {
            const range = header[name]?.data_offsets;
            if (!range)
                throw new Error(`${t.repo}/${file}: its header leaves out ${name}`);
            return sum + range[1] - range[0];
        }, 0);
    }));
    return sums.reduce((a, b) => a + b, 0);
}

/** Gets the address of the file `file` of a repository at a commit. */
function getFileUrl(repo: string, revision: string, file: string) {
    return `${HUB}/${repo}/resolve/${revision}/${file}`;
}

/** Reads the JSON header at the start of the safetensors file at `url`: its length as a little-endian u64, then
 *  the header, which maps each tensor's name to its byte range in the data after the header. */
async function readSafetensorsHeader(url: string): Promise<Record<string, { data_offsets?: [number, number] }>> {
    const length = Number((await readRange(url, 0, 8)).readBigUInt64LE(0));
    return JSON.parse((await readRange(url, 8, length)).toString('utf8'));
}

/** Reads `length` bytes from `start` of the file at `url`. Throws if the server ignores the byte range. */
async function readRange(url: string, start: number, length: number): Promise<Buffer> {
    return retryRequest(() => readRangeOnce(url, start, length));
}

async function readRangeOnce(url: string, start: number, length: number): Promise<Buffer> {
    const response = await fetch(url, { headers: { ...HEADERS, Range: `bytes=${start}-${start + length - 1}` } });
    if (response.status !== 206) {
        await response.body?.cancel();
        throw makeHttpError(response.status, `${url}: HTTP ${response.status} to a request for bytes ${start} to `
            + `${start + length - 1}${getAccessHint(response.status)}`);
    }
    const data = Buffer.from(await response.arrayBuffer());
    if (data.length !== length)
        throw new Error(`${url}: ${data.length} bytes instead of ${length}`);
    return data;
}

async function getJson(url: string, init?: RequestInit): Promise<unknown> {
    return retryRequest(async () => {
        const response = await fetch(url, init ?? { headers: HEADERS });
        if (!response.ok)
            throw makeHttpError(response.status, `${url}: HTTP ${response.status}${getAccessHint(response.status)}`);
        return response.json();
    });
}

/** Gets a hint for an HTTP status that means the repository is gated or private. */
function getAccessHint(status: number) {
    return status === 401 || status === 403 ? ' (a gated or private repository: set HF_TOKEN)' : '';
}

/** Gets a copy of `catalog` with every object's keys in the order downloads.ts declares them. */
function getOrdered(catalog: DownloadableModels): DownloadableModels {
    return {
        families: catalog.families.map(f => ({
            id: f.id, title: f.title, arch: f.arch, modelName: f.modelName, about: f.about,
            packs: f.packs.map((p): DownloadPack => ({
                id: p.id, maker: p.maker, about: p.about, forCoding: p.forCoding, untested: p.untested,
                memoryGB: p.memoryGB,
                files: p.files.map(getOrderedFile),
            })),
            addons: f.addons.map((a): DownloadAddon => ({
                kind: a.kind, title: a.title, about: a.about, files: a.files?.map(getOrderedFile),
                tensors: a.tensors && {
                    repo: a.tensors.repo, revision: a.tensors.revision, prefix: a.tensors.prefix,
                    file: a.tensors.file, size: a.tensors.size,
                },
                conversion: a.conversion && { size: a.conversion.size, about: a.conversion.about },
            })),
        })),
    };

    function getOrderedFile(f: DownloadFile): DownloadFile {
        return { repo: f.repo, revision: f.revision, path: f.path, size: f.size, sha256: f.sha256, shared: f.shared,
            sameTensors: f.sameTensors };
    }
}

/** Gets `items` grouped by `getKey` (Map.groupBy, which ES2023's library types leave out). */
function getGroups<T>(items: T[], getKey: (item: T) => string): Map<string, T[]> {
    const groups = new Map<string, T[]>();
    for (const item of items) {
        const key = getKey(item);
        groups.set(key, [...groups.get(key) ?? [], item]);
    }
    return groups;
}

void main();
