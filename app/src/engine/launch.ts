import path from 'node:path';

import { getArg, type PresetEntry } from '../base/presets.ts';
import { type EngineCommand } from './engine.ts';

/** Gets the command that starts the engine of a preset. Relative paths in the preset start from its `cwd`,
 *  which starts from the preset file's folder; the engine's own arguments are relative to `cwd` too, since
 *  the engine runs there. */
export function getEngineCommand(entry: PresetEntry, logsFolder: string): EngineCommand {
    const p = entry.preset;
    if (!p.exe)
        throw new Error(`The preset "${entry.name}" names no engine program.`);
    const cwd = path.resolve(path.dirname(entry.file), p.cwd ?? '.');
    const env: NodeJS.ProcessEnv = { ...process.env, ...p.env };
    const libDirs = (p.lib_dirs ?? []).map(d => path.resolve(cwd, d));
    if (libDirs.length) {
        // On Windows the variable may be spelled "Path", and a copied environment is case-sensitive
        const name = process.platform === 'win32'
            ? Object.keys(env).find(k => k.toUpperCase() === 'PATH') ?? 'PATH' : 'LD_LIBRARY_PATH';
        env[name] = [...libDirs, env[name]].filter(Boolean).join(path.delimiter);
    }
    if (p.gpu != null) {
        const gpus = Array.isArray(p.gpu) ? p.gpu.join(',') : String(p.gpu);
        if (p.backend === 'hip') {
            env.HIP_VISIBLE_DEVICES = gpus;
        } else {
            env.CUDA_DEVICE_ORDER = 'PCI_BUS_ID';
            env.CUDA_VISIBLE_DEVICES = gpus;
        }
    }
    return {
        exe: path.resolve(cwd, p.exe), args: p.args ?? [], cwd, env,
        logFile: p.log ? path.resolve(cwd, p.log) : path.join(logsFolder, `${entry.name}.log`),
    };
}

/** Gets the folder of a preset's tokenizer and chat template: its `tokenizer`, or the pack's `tokenizer`
 *  folder. */
export function getTokenizerFolder(entry: PresetEntry): string {
    const cwd = path.resolve(path.dirname(entry.file), entry.preset.cwd ?? '.');
    const pack = getArg(entry.preset.args, '--pack');
    if (entry.preset.tokenizer)
        return path.resolve(cwd, entry.preset.tokenizer);
    if (typeof pack !== 'string')
        throw new Error(`The preset "${entry.name}" names neither a tokenizer folder nor a model pack (--pack).`);
    return path.resolve(cwd, pack, 'tokenizer');
}
