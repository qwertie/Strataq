/**
 *  The arms of the comparison: each program's command line for each model. This is the file to edit when a model's
 *  settings are tuned; the README says why each setting is what it is.
 *
 *  Every arm gets both graphics cards, the same context, one conversation at a time and the model's own drafter, and
 *  no setting that trades the answer's quality for speed.
 */
import path from 'node:path';

import { HACKS_OFF } from '../../../app/src/base/benchmarks.ts';
import { setArg, type ModelConfig } from '../../../app/src/base/model-configs.ts';

/** `strataq-everyday` is Strataq as people use it: not matched to the others (getEverydayArm). */
export type Program = 'strataq' | 'strata' | 'llama.cpp' | 'strataq-everyday';
export const MODELS = ['mistral', 'qwen4'] as const;
export type Model = typeof MODELS[number];

/** Where things are on this PC. */
export interface Places {
    /** The folder that holds the models' folders. */
    models: string;
    /** The work folder that prepare.sh fills with the other programs. */
    work: string;
    /** The Strataq checkout. */
    checkout: string;
    /** A strata-nemochonk / strata-qwen4 to run instead of the checkout's newest build. */
    strataqEngine?: string;
    port: number;
}

export interface Arm {
    program: Program;
    model: Model;
    /** The program and its arguments. */
    command: string[];
    cwd?: string;
    /** The program that computes, whose version (hash) the results record. */
    engine: string;
    /** The files that must be readable, besides the engine. */
    needs: string[];
    /** Strataq's model configuration, which is written to `<work>/strataq-user-data/<model>.json` before it starts. */
    config?: ModelConfig;
    /** Request keys of this arm alone, over REQUEST_KEYS. */
    keys?: object;
}

/** The context in tokens: enough for the longest prompt, and the same for every arm because it takes GPU memory. */
const CONTEXT = '32768';
/** nvidia-smi's numbers of the cards. compare.ts sets CUDA_DEVICE_ORDER=PCI_BUS_ID, so that every program uses
 *  these. */
const RTX_3060 = '0', RTX_3080 = '1';

/** The request keys that ask for the least thinking each model's template has. Mistral 5 Nano's has no "off". */
export const REQUEST_KEYS: Record<Model, object> = {
    mistral: { reasoning_effort: 'low', chat_template_kwargs: { reasoning_effort: 'low' } },
    qwen4: { chat_template_kwargs: { enable_thinking: false } },
};

/** Gets all arms, by model. */
export function getArms(places: Places): Arm[] {
    return [
        ...MODELS.flatMap(model => [getStrataqArm(model, places), getStrataArm(model, places),
            getLlamaArm(model, places)]),
        getEverydayArm(places),
    ];
}

/** Gets the model's first file and its drafter's file. */
export function getModelFiles(model: Model, { models }: Places) {
    const [folder, name, drafter] = {
        mistral: ['Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE-F32', 'Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE',
            'mtp-Mistral-5-Nano-95B-A7B-Unbound-MXFP4.gguf'],
        qwen4: ['Qwen4-35B-A3B-Unbound-Q6_K-Paired', 'Qwen4-35B-A3B-Unbound-Q6_K-Paired',
            'mtp-Qwen4-35B-A3B-Unbound-Q8_0.gguf'],
    }[model];
    const inFolder = (file: string) => path.join(models, folder, file);
    const shards = [1, 2].map(n => inFolder(`${name}-0000${n}-of-00002.gguf`));
    return { first: shards[0], shards, drafter: inFolder(drafter), drafterFolder: inFolder('drafter') };
}

function getStrataqArm(model: Model, places: Places): Arm {
    const files = getModelFiles(model, places), app = path.join(places.checkout, 'app');
    const program = model === 'mistral' ? 'strata-nemochonk' : 'strata-qwen4';
    const engine = places.strataqEngine
        ? path.join(places.strataqEngine, program)
        : path.join(places.checkout, 'engine/build/cuda-release', program);
    return {
        program: 'strataq', model, engine, cwd: app,
        // strata-nemochonk finds its drafter beside the model; strata-qwen4 needs the converted folder
        needs: [...files.shards, model === 'mistral' ? files.drafter : path.join(files.drafterFolder, 'dense.txt')],
        command: [process.execPath, '--experimental-transform-types', '--disable-warning=ExperimentalWarning',
            'src/server/main.ts', '--checkout', '..', '--host', '127.0.0.1', '--port', String(places.port),
            '--user-data', path.join(places.work, 'strataq-user-data'), '--logs', path.join(places.work, 'logs'),
            '--load', model],
        config: {
            exe: engine, model: files.first, arch: model === 'mistral' ? 'nemochonk' : 'qwen4exp',
            gpu: [Number(RTX_3060), Number(RTX_3080)],
            lib_dirs: ['/run/opengl-driver/lib'],   // (NixOS keeps the driver's libraries there)
            args: ['--max-context', CONTEXT, '--concurrent', '1', '--drafter', 'auto', '--save-on-shutdown', 'off',
                ...HACKS_OFF,
                // (strata-qwen4 would save the ranking of experts it learns beside the model, for the user's Strataq)
                ...model === 'qwen4'
                    ? ['--draft-rule', 'exact', '--mtp', files.drafterFolder, '--save-expert-profile', '0']
                    // Tuned with the real model on this PC (docs/ENGINE_NOTES_RTX_3000.md), except --ssd-pause-mib. A
                    // greedy answer is the same with `speculative` as with `exact`
                    : ['--draft-rule', 'speculative', '--ram-mib', '30720', '--vram-reserve-mib', '1024',
                        '--ssd-pause-mib', '0']],
        },
    };
}

/** Strataq with the temperature and the draft rule of new model configurations, and otherwise the tuned settings. That
 *  rule, `typical`, keeps more guesses than the model itself would have written, which the other arms don't do. */
function getEverydayArm(places: Places): Arm {
    const arm = getStrataqArm('mistral', places), config = arm.config!;
    return { ...arm, program: 'strataq-everyday', keys: { temperature: 0.7 },
        config: { ...config, args: setArg(config.args, '--draft-rule', 'typical') } };
}

function getStrataArm(model: Model, places: Places): Arm {
    const files = getModelFiles(model, places), port = String(places.port);
    if (model === 'mistral') {
        const engine = path.join(places.work, 'strata-nc/strata-nemochonk');
        // `prepare.sh strata-profile` makes it; as a server, the program would start without one every time
        const profile = path.join(places.work, 'strata-nc/mistral.eprof');
        return {
            program: 'strata', model, engine, needs: [...files.shards, files.drafter, profile],
            // The faster card runs all layers; the other one holds experts (Strata's docs/NEMOCHONK.md)
            command: [engine, '--model', files.first, '--mtp-gguf', files.drafter, '--mtp', '1', '--mtp-depth', '2',
                '--lookup', '3', '--gpus', '1', '--gpu-ids', RTX_3080, '--peer-device', RTX_3060, '--peer-direct', '1',
                '--elastic', '1', '--promote', '3', '--expert-profile', profile, '--ctx', CONTEXT,
                '--host', '127.0.0.1', '--port', port],
        };
    }
    // `prepare.sh strata-qwen4` lets Strata download its engine and write the run configuration, whose settings its
    // setup chose
    const { work } = places, config = path.join(work, 'strata-qwen4.json');
    return {
        program: 'strata', model, needs: [...files.shards, config], cwd: path.join(work, 'strata-control'),
        engine: path.join(work, 'strata-home/strata/components/shapes/q4_lite/engine',
            '0.1.94-linux-x86_64-cuda-cuda13/strata'),
        command: [path.join(work, 'with-usual-loader'), 'env', `XDG_DATA_HOME=${work}/strata-home`,
            `XDG_CONFIG_HOME=${work}/strata-home/config`, 'python/bin/python3', 'serve/server.py',
            '--engine', 'strata', '--config', config, '--host', '127.0.0.1', '--port', port, '--no-api-key'],
    };
}

function getLlamaArm(model: Model, places: Places): Arm {
    const files = getModelFiles(model, places), engine = path.join(places.work, 'llama/llama-server');
    // How much of the missing experts the CPU computes: of 0, 0.5, 0.8, 0.9, 0.97 and 1, this was the fastest here
    const share = model === 'mistral' ? ['--moe-cache-cpu-share', '0.9'] : [];
    return {
        program: 'llama.cpp', model, engine, needs: [...files.shards, files.drafter],
        // --moe-cache-fit picks the batch, load mode and expert cache from the free memory and logs what it picked.
        // --cache-ram 0: keeping old prompts would take up to 8 GiB of the RAM that the experts need
        command: [engine, '-m', files.first, '--moe-cache-fit', ...share, '-c', CONTEXT, '-np', '1',
            '--cache-ram', '0', '--jinja', '--spec-type', 'draft-mtp', '--spec-draft-model', files.drafter,
            '--host', '127.0.0.1', '--port', String(places.port)],
    };
}
