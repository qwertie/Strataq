import { statfs } from 'node:fs/promises';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { type AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';

import { type EngineStats, type MemoryReport } from '../base/engine-types.ts';
import { type ChatTabRequest } from '../base/mcp-types.ts';
import { type ServerStatus } from '../base/monitor-types.ts';
import { ENGINES, type EngineBuildStart, type EngineCheck } from '../base/engines.ts';
import { setArg, type Preset, type PresetEntry } from '../base/presets.ts';
import { SETTINGS } from '../base/settings.ts';
import { getEngineHelp, getEngineSettings } from '../engine/engine-help.ts';
import { getAddonSize, type DownloadRequest, type DownloadsOverview, type ModelAddon } from '../base/downloads.ts';
import { readCatalog, planDownloads } from '../downloads/catalog.ts';
import { findCardKind, findEnginePackage } from '../downloads/engine-releases.ts';
import { DownloadQueue } from '../downloads/queue.ts';
import { findEngineBuild, STRATAQ_FOLDER, type EngineFolders } from '../engine/builds.ts';
import { type EngineCommand } from '../engine/engine.ts';
import { findModel, findPackArch, findPackGguf, getEngineCommand } from '../engine/launch.ts';
import { McpHub } from '../mcp/hub.ts';
import { hasAddon } from '../packs/addons.ts';
import { handleCountTokens, handleMessages } from './anthropic.ts';
import { ApiMonitor } from './api-monitor.ts';
import { findMissingBuildTools, openBuildWindow } from './build-window.ts';
import { type ChatHost } from './chat-api.ts';
import { findFile, HttpError, readJson, Router, sendHttpError, sendJson, serveFile, serveStatic } from './http.ts';
import { LoadedModel } from './model.ts';
import { handleChatCompletions, handleModels } from './openai.ts';
import { handleResponses } from './responses.ts';
import { PresetStore } from './presets-store.ts';
import { chatWithTools } from './tool-loop.ts';
import { getEngineFolders, type StrataqFolders } from './user-folders.ts';

/** Where the server listens and where it keeps its files. */
export interface AppOptions {
    host: string;
    port: number;
    /** Where the server finds and keeps its files: presets, logs, engines and models. */
    folders: StrataqFolders;
    /** Folder of the built web UI. */
    webRoot: string;
    /** Folder of the benchmark results (the checkout's `benchmarks`), served read-only at `/benchmarks/` for the
     *  benchmarks page; not served if absent. */
    benchmarksFolder?: string;
    /** Key that clients on other computers must send; clients on this computer need none. */
    apiKey?: string;
    /** The tool server file: the MCP servers whose tools the Chat tab can use, in Claude Desktop's format. Default:
     *  `mcp.json` in the presets folder. */
    mcpFile?: string;
}

/** Number of `STATS` lines kept for the Monitor tab's charts (one a second). */
const STATS_HISTORY = 300;

/** The refusal of the MCP routes for clients on other computers. */
const MCP_ONLY_LOCAL = 'Tools from MCP servers can be used and set up only on the computer that runs Strataq.';

/** The refusal of the download routes for clients on other computers. */
const MODELS_ONLY_LOCAL = 'Models can be downloaded only on the computer that runs Strataq.';

/** The catalog of the models Strataq can download. */
const CATALOG_FILE = path.join(STRATAQ_FOLDER, 'data', 'downloadable-models.json');

/** Gets the add-ons that Strataq can download for the model whose (first) file is `modelFile`, of architecture
 *  `arch`, and whether it has each; undefined if the catalog has no family of that architecture. */
async function getModelAddons(modelFile: string, arch: string): Promise<ModelAddon[] | undefined> {
    const family = (await readCatalog(CATALOG_FILE).catch(() => undefined))?.families.find(f => f.arch === arch);
    return family && Promise.all(family.addons.map(async a => ({ family: family.id, kind: a.kind, title: a.title,
        about: a.about, size: getAddonSize(a), present: await hasAddon(modelFile, arch, a.kind) })));
}

/** The Strataq server: the OpenAI- and Anthropic-compatible APIs, the web UI and the API the UI uses to manage
 *  presets and the loaded model. One model is loaded at a time. */
export class AppServer implements ChatHost {
    readonly monitor = new ApiMonitor();
    readonly presets: PresetStore;
    /** The MCP servers of the tool server file, started when the server starts listening. */
    readonly mcp: McpHub;
    readonly options: AppOptions;
    /** Where the engine programs are: the checkout's builds and the downloaded engines. */
    readonly engineFolders: EngineFolders;
    /** The models and add-ons being downloaded, and those downloaded before. */
    readonly downloads: DownloadQueue;
    model?: LoadedModel;
    private loading?: string;
    private loadingStep?: string;
    private modelError?: string;
    private readonly statsHistory: EngineStats[] = [];
    private readonly router = new Router();
    private url = '';

    constructor(options: AppOptions) {
        this.options = options;
        this.presets = new PresetStore(options.folders.presets);
        this.mcp = new McpHub(options.mcpFile ?? path.join(options.folders.presets, 'mcp.json'));
        this.engineFolders = getEngineFolders(options.folders);
        this.downloads = new DownloadQueue(path.join(options.folders.appData, 'downloads.json'));
        this.addRoutes();
    }

    /** Starts listening on `requestedPort` (default: the options' port); returns the address of the web UI. */
    async listen(requestedPort = this.options.port): Promise<string> {
        const server = createServer(
            (req, res) => void this.handle(req, res).catch(error => sendHttpError(res, error)));
        await new Promise<void>((resolve, reject) => {
            server.once('error', reject);
            server.listen(requestedPort, this.options.host, resolve);
        });
        await this.mcp.reload();
        const { port } = server.address() as AddressInfo;
        const host = this.options.host === '0.0.0.0' || this.options.host === '::' ? '127.0.0.1' : this.options.host;
        return (this.url = `http://${host.includes(':') ? `[${host}]` : host}:${port}`);
    }

    requireModel(): LoadedModel {
        if (!this.model?.engine.isRunning)
            throw new HttpError(503, this.loading ? `The model "${this.loading}" is still loading.`
                : 'No model is loaded. Open the Strataq page and load one on the Models tab.');
        return this.model;
    }

    modelNames(): string[] {
        return this.model ? [this.model.modelName] : [];
    }

    /** Loads a preset's model, unloading the current one first. */
    async load(name: string) {
        if (this.loading)
            throw new HttpError(409, `"${this.loading}" is loading; wait for it to finish.`);
        this.loading = name;
        this.modelError = undefined;
        try {
            const entry = await this.presets.get(name);
            await this.unload();
            const model = this.model = await LoadedModel.load(entry, this.options.folders.logs, this.engineFolders,
                line => this.loadingStep = line);
            this.statsHistory.length = 0;
            model.engine.once('exit', code => {
                if (this.model !== model)
                    return;
                this.model = undefined;
                void model.unload().catch(error => console.error('[strataq] Could not close the model:', error));
                this.modelError = `The engine stopped by itself (exit code ${code}). Its log is in `
                    + `${this.options.folders.logs}.`;
            });
            model.engine.on('stats', (s: EngineStats) => {
                this.statsHistory.push(s);
                if (this.statsHistory.length > STATS_HISTORY)
                    this.statsHistory.shift();
            });
        } catch (e) {
            this.modelError = `The model could not be loaded: ${(e as Error).message}`;
            throw e;
        } finally {
            this.loading = this.loadingStep = undefined;
        }
    }

    async unload() {
        const model = this.model;
        this.model = undefined;
        await model?.unload();
    }

    /** Unloads the model and ends the MCP servers, before the server exits. */
    async close() {
        this.downloads.close();
        await Promise.all([this.unload(), this.mcp.close()]);
    }

    getStatus(): ServerStatus {
        const m = this.model;
        return {
            model: m && {
                preset: m.entry.name, modelName: m.modelName, family: m.family, maxContext: m.engine.maxContext,
                info: m.engine.info, caps: [...m.engine.caps], picturesOff: m.picturesOff,
            },
            loading: this.loading, loadingStep: this.loadingStep, modelError: this.modelError,
            active: this.monitor.getActive(),
            stats: m?.engine.stats, apiBase: `${this.url}/v1`,
        };
    }

    private async handle(req: IncomingMessage, res: ServerResponse) {
        const url = new URL(req.url ?? '/', 'http://x');
        const local = isLoopback(req.socket.remoteAddress);
        if (url.pathname.startsWith('/v1/')) {
            res.setHeader('Access-Control-Allow-Origin', '*');
            res.setHeader('Access-Control-Allow-Headers', '*');
        }
        if (req.method === 'OPTIONS') {
            res.writeHead(204).end();
            return;
        }
        // A web page on another site must not drive this server through the visitor's browser: refuse names
        // other than our own (DNS rebinding) and state changes from foreign origins
        const hostName = (req.headers.host ?? '').replace(/:\d+$/, '').replace(/^\[|\]$/g, '');
        if (isLoopback(this.options.host) && !['localhost', '127.0.0.1', '::1'].includes(hostName)) {
            sendJson(res, 403, { error: { message: 'Unexpected Host header.' } });
            return;
        }
        if (url.pathname.startsWith('/api/') && req.method !== 'GET' && req.headers.origin
            && new URL(req.headers.origin).host !== req.headers.host) {
            sendJson(res, 403, { error: { message: 'Requests from other sites are refused.' } });
            return;
        }
        if (this.options.apiKey && !local
            && !url.pathname.match(/^\/(health|assets\/|index\.html|benchmarks\.html|benchmarks\/|$)/)
            && getKey(req) !== this.options.apiKey) {
            sendJson(res, 401, { error: { message: 'An API key is required.', type: 'authentication_error' } });
            return;
        }
        if (!await this.router.handle(req, res) && !(req.method === 'GET' && this.serveFile(req, res, url.pathname)))
            sendJson(res, 404, { error: { message: `Nothing at ${req.method} ${url.pathname}.` } });
    }

    /** Serves a file of the web UI, or of the benchmark results under `/benchmarks/`. Returns false if there is
     *  no such file. */
    private serveFile(req: IncomingMessage, res: ServerResponse, pathname: string): boolean {
        const result = pathname.match(/^\/benchmarks\/(.*)/)?.[1];
        if (result === undefined)
            return serveStatic(this.options.webRoot, req, res);
        return !!this.options.benchmarksFolder && serveFile(res, findFile(this.options.benchmarksFolder, result));
    }

    private addRoutes() {
        const r = this.router;
        r.add('GET', '/health', (_, res) => sendJson(res, 200, { status: 'ok', server: 'strataq', loaded: !!this.model,
            model: this.model?.modelName }));
        r.add('GET', '/v1/models', (_, res) => handleModels(this, res));
        r.add('POST', '/v1/chat/completions', (req, res) => handleChatCompletions(this, req, res));
        r.add('POST', '/v1/responses', (req, res) => handleResponses(this, req, res));
        r.add('POST', '/v1/messages', (req, res) => handleMessages(this, req, res));
        r.add('POST', '/v1/messages/count_tokens', (req, res) => handleCountTokens(this, req, res));
        r.add('POST', '/api/chat', (req, res) => handleChatCompletions(this, req, res, (body: ChatTabRequest) => {
            const servers = body.mcp_servers ?? [];
            if (!Array.isArray(servers) || !servers.every(name => typeof name === 'string'))
                throw new RangeError('mcp_servers must be a list of server names.');
            if (!servers.length)
                return undefined;
            requireLocalTools(req);
            return (model, conversation, options) => chatWithTools(model, conversation, options, this.mcp, servers);
        }));

        r.add('GET', '/api/status', (_, res) => sendJson(res, 200, this.getStatus()));
        r.add('GET', '/api/presets', async (_, res) => sendJson(res, 200, {
            folder: this.presets.folder, presets: await this.presets.list(), loaded: this.model?.entry.name,
        }));
        r.add('PUT', '/api/presets/:name', async (req, res, p) => {
            const body = await readJson<{ preset: Preset; oldName?: string }>(req);
            sendJson(res, 200, await this.presets.save(p.name, body.preset, body.oldName));
        });
        r.add('DELETE', '/api/presets/:name', async (_, res, p) => {
            if (this.model?.entry.name === p.name)
                throw new HttpError(409, 'Unload the model before deleting its preset.');
            await this.presets.delete(p.name);
            sendJson(res, 200, {});
        });
        r.add('POST', '/api/presets/:name/load', async (_, res, p) => {
            await this.load(p.name);
            sendJson(res, 200, this.getStatus());
        });
        r.add('POST', '/api/unload', async (_, res) => {
            if (this.loading)
                throw new HttpError(409, 'Wait for the model to finish loading before unloading it.');
            await this.unload();
            sendJson(res, 200, this.getStatus());
        });
        r.add('POST', '/api/engine-help', async (req, res) =>
            sendJson(res, 200, await getEngineHelp(await this.readEngineCommand(req))));
        r.add('POST', '/api/engine-settings', async (req, res) =>
            sendJson(res, 200, await getEngineSettings(await this.readEngineCommand(req))));
        r.add('POST', '/api/engines/check', async (req, res) => {
            requireLocal(req, 'Engines can be looked for only on this computer.');
            const { preset } = await readJson<{ preset: Preset }>(req);
            const entry = this.getUnsavedEntry(preset);
            const model = await findModel(entry);
            sendJson(res, 200, {
                model, packArch: await findPackArch(entry), packGguf: await findPackGguf(entry),
                builds: Object.fromEntries(ENGINES.map(e => [e.name, findEngineBuild(e.name, this.engineFolders)])),
                canBuild: !!this.options.folders.checkout,
                addons: model && 'file' in model ? await getModelAddons(model.file, model.arch) : undefined,
            } satisfies EngineCheck);
        });
        r.add('POST', '/api/engines/:name/build', async (req, res, p) => {
            requireLocal(req, 'Engines can be built only on this computer.');
            if (!ENGINES.some(e => e.name === p.name))
                throw new HttpError(404, `There is no engine called "${p.name}".`);
            const checkout = this.options.folders.checkout;
            if (!checkout)
                throw new HttpError(409, 'This Strataq was installed rather than built from its source, so it cannot '
                    + 'build engines.');
            const start: EngineBuildStart = await findMissingBuildTools(checkout)
                ?? { command: await openBuildWindow(p.name, checkout) };
            sendJson(res, 200, start);
        });

        r.add('POST', '/api/engines/download', async (req, res) => {
            requireLocal(req, MODELS_ONLY_LOCAL);
            sendJson(res, 200, { title: await this.downloadEngines() });
        });

        // Downloads write to this computer's drives: for this computer only
        r.add('GET', '/api/downloads', async (req, res) => {
            requireLocal(req, MODELS_ONLY_LOCAL);
            sendJson(res, 200, await this.getDownloadsOverview());
        });
        r.add('POST', '/api/downloads', async (req, res) => {
            requireLocal(req, MODELS_ONLY_LOCAL);
            const request = await readJson<DownloadRequest>(req);
            for (const download of planDownloads(await readCatalog(CATALOG_FILE), request, this.options.folders.models))
                this.downloads.add(download);
            sendJson(res, 200, await this.getDownloadsOverview());
        });
        r.add('POST', '/api/downloads/:id/:action', async (req, res, p) => {
            requireLocal(req, MODELS_ONLY_LOCAL);
            if (p.action === 'pause')
                this.downloads.pause(p.id);
            else if (p.action === 'resume')
                this.downloads.resume(p.id);
            else
                throw new HttpError(404, `A download cannot "${p.action}".`);
            sendJson(res, 200, await this.getDownloadsOverview());
        });
        r.add('DELETE', '/api/downloads/:id', async (req, res, p) => {
            requireLocal(req, MODELS_ONLY_LOCAL);
            await this.downloads.remove(p.id);
            sendJson(res, 200, await this.getDownloadsOverview());
        });

        // MCP servers run programs with the user's rights, and the file may hold keys: for this computer only
        r.add('GET', '/api/mcp', (req, res) => {
            requireLocalTools(req);
            sendJson(res, 200, this.mcp.getOverview());
        });
        r.add('PUT', '/api/mcp', async (req, res) => {
            requireLocalTools(req);
            await this.mcp.save((await readJson<{ text: string }>(req)).text);
            sendJson(res, 200, this.mcp.getOverview());
        });

        r.add('GET', '/api/memory', async (_, res) =>
            sendJson(res, 200, await addSystemSizes(await this.requireModel().engine.getMemory())));
        r.add('POST', '/api/memory', async (req, res) => {
            // saveAlso: settings changed earlier (the pools' sizes) whose current values are saved too
            const body = await readJson<{ set: Record<string, number | string>; save?: boolean; saveAlso?: string[] }>(
                req);
            const engine = this.requireModel().engine;
            const report = Object.keys(body.set).length ? await engine.changeSettings(body.set)
                : await engine.getMemory();
            if (body.save) {
                const earlier = (body.saveAlso ?? []).filter(k => k in report.settings);
                await this.saveLiveSettings({ ...Object.fromEntries(earlier.map(k => [k, report.settings[k]])),
                    ...body.set }, report.settings);
            }
            sendJson(res, 200, await addSystemSizes(report));
        });
        r.add('GET', '/api/stats', (_, res) => sendJson(res, 200, this.statsHistory));

        r.add('GET', '/api/requests', (_, res) => sendJson(res, 200, this.monitor.list()));
        r.add('GET', '/api/requests/:id', (_, res, p) => {
            const record = this.monitor.get(p.id);
            if (!record)
                throw new HttpError(404, 'That request is no longer kept.');
            sendJson(res, 200, record);
        });
        r.add('GET', '/api/context', async (_, res) =>
            sendJson(res, 200, await this.requireModel().engine.listConversations()));
        r.add('GET', '/api/context/:id', async (_, res, p) => {
            const model = this.requireModel();
            const tokens = (await model.engine.getContextWindows([p.id])).get(p.id);
            if (!tokens)
                throw new HttpError(404, 'The engine no longer holds that conversation.');
            sendJson(res, 200, { id: p.id, tokens, text: model.tokenizer.decode(tokens),
                pieces: tokens.map(t => model.tokenizer.decode([t])) });
        });
    }

    /** Queues the download of the newest prebuilt engine package for this computer's graphics card, which is unpacked
     *  into a folder of its own among the downloaded engines. Returns the download's title. Throws an HttpError if
     *  the computer has no card Strataq's engines run on or no release has a package for it. */
    private async downloadEngines(): Promise<string> {
        const backend = await findCardKind();
        if (!backend)
            throw new HttpError(409, 'No NVIDIA or AMD graphics card was found. Strataq\'s engines need one of them.');
        const found = await findEnginePackage(backend);
        if (!found)
            throw new HttpError(404, `No release of Strataq has engines for ${process.platform === 'win32'
                ? 'Windows' : 'Linux'} with ${backend === 'cuda' ? 'an NVIDIA' : 'an AMD'} card yet.`);
        const folder = this.engineFolders.downloads;
        const title = `Strataq's engines ${found.release} for ${backend === 'cuda' ? 'NVIDIA' : 'AMD'} cards`;
        this.downloads.add({ title, folder, items: [{ file: path.join(folder, found.name), link: found }],
            unpackTo: path.join(folder, found.name.replace(/\.(zip|tar\.gz)$/, '')) });
        return title;
    }

    /** Gets what the Models tab shows about downloads: the catalog, the downloads and where they go. */
    private async getDownloadsOverview(): Promise<DownloadsOverview> {
        return { catalog: await readCatalog(CATALOG_FILE), downloads: this.downloads.getStates(),
            modelsFolder: this.options.folders.models, ramGB: os.totalmem() / 1e9 };
    }

    /** Gets the command that starts the engine of the preset a request sends, to run the engine for what it tells
     *  about itself. It runs a program the request names, so only for the reader's own computer. */
    private async readEngineCommand(req: IncomingMessage): Promise<EngineCommand> {
        requireLocal(req, 'Engines can be asked about themselves only on this computer.');
        const { preset } = await readJson<{ preset: Preset }>(req);
        return getEngineCommand(this.getUnsavedEntry(preset), this.options.folders.logs, this.engineFolders);
    }

    /** Gets a preset that the editor has not saved as if it were a file in the presets folder, so that its relative
     *  paths start where they will once it is saved. */
    private getUnsavedEntry(preset: Preset): PresetEntry {
        return { name: 'unsaved', file: path.join(this.presets.folder, 'unsaved.json'), preset };
    }

    /** Writes changed live settings into the loaded preset's engine arguments, as its new defaults. Settings
     *  without an engine flag (such as `shared_memory`) are left out. A pool's size is saved as the engine has it
     *  after the change (`settings`, its live values); `--gpu-mib` takes one size per card, so a change to any card
     *  saves every card's, in the engine's order. */
    private async saveLiveSettings(values: Record<string, number | string>, settings: Record<string, number>) {
        const entry = this.requireModel().entry;
        let args = entry.preset.args ?? [];
        const cards = Object.keys(settings).filter(k => k.startsWith('memory_mib.gpu'));
        if (cards.some(k => k in values))
            args = setArg(args, '--gpu-mib', cards.map(k => settings[k]).join(','));
        for (const [key, value] of Object.entries(values)) {
            const setting = !cards.includes(key) && SETTINGS.find(s => s.live === key);
            if (setting)
                args = setArg(args, setting.flag, key === 'memory_mib.ram' ? String(settings[key])
                    : setting.kind !== 'switch' ? String(value)
                    : value === 'on' || Number(value) === 1 ? 'on' : 'off');
        }
        entry.preset.args = args;
        await this.presets.save(entry.name, entry.preset, entry.name);
    }
}

/** Adds the sizes the engine leaves to the system: the RAM's, and the SSD's (the disk of the engine's pause
 *  folder, whose pool is the pause allowance `ssd_pause_mib`). */
async function addSystemSizes(report: MemoryReport): Promise<MemoryReport> {
    const ram = report.memories.find(m => m.id === 'ram');
    if (ram) {
        ram.total ??= os.totalmem();
        ram.free ??= os.freemem();
    }
    const ssd = report.memories.find(m => m.id === 'ssd');
    const disk = ssd && report.pauseDirectory ? await statfs(report.pauseDirectory).catch(() => undefined) : undefined;
    if (ssd && disk) {
        ssd.total ??= disk.blocks * disk.bsize;
        ssd.free ??= disk.bavail * disk.bsize;
        const budget = report.settings.ssd_pause_mib;
        if (budget != null && ssd.pausedBudget == null) {
            ssd.pausedBudget = budget * 2 ** 20;
            ssd.smallest ??= 0;
            ssd.largest ??= ssd.free + ssd.pausedBudget;
        }
    }
    return report;
}

/** Refuses a request from another computer with `message`. */
function requireLocal(req: IncomingMessage, message: string) {
    if (!isLoopback(req.socket.remoteAddress))
        throw new HttpError(403, message);
}

/** Refuses foreign hosts even on a LAN listener, since DNS rebinding can reach it over a loopback socket. */
function requireLocalTools(req: IncomingMessage) {
    requireLocal(req, MCP_ONLY_LOCAL);
    const host = new URL(`http://${req.headers.host}`).hostname.replace(/^\[|\]$/g, '');
    if (!isLoopback(host))
        throw new HttpError(403, MCP_ONLY_LOCAL);
}

function isLoopback(address = '') {
    return /^(127\.|::1$|::ffff:127\.|localhost$)/.test(address);
}

function getKey(req: IncomingMessage) {
    return req.headers['x-api-key'] ?? req.headers.authorization?.replace(/^Bearer\s+/i, '');
}

