import { mkdir, statfs } from 'node:fs/promises';
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import { type AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';

import { type EngineStatus, type LiveValues, type MemoryReport } from '../base/engine-types.ts';
import { type ChatTabRequest } from '../base/mcp-types.ts';
import { type ServerStatus } from '../base/monitor-types.ts';
import { getProblem, type Problem } from '../base/problems.ts';
import { ENGINES, type EngineBuildStart, type EngineCheck, type EngineSetupCheck } from '../base/engines.ts';
import {
    getNewModelConfig, MCP_FILE_NAME, SERVER_SETTINGS_FILE_NAME, setArg, type ModelConfig, type ModelConfigEntry,
    type ModelConfigList,
} from '../base/model-configs.ts';
import { isNetworkExposure, NETWORK_EXPOSURES, type NetworkChange, type NetworkInfo } from '../base/network.ts';
import { findSetting, getNumber } from '../base/settings.ts';
import { getEngineHelp, getEngineSettings } from '../engine/engine-help.ts';
import { getAddonSize, type DownloadRequest, type DownloadsOverview, type ModelAddon } from '../base/downloads.ts';
import { findModelFamily, readCatalog, planDownloads } from '../downloads/catalog.ts';
import { getSetupDownloads, planEngineSetup, queueEngineSetup } from '../downloads/engine-setup.ts';
import { DownloadQueue } from '../downloads/queue.ts';
import { findEngineBuild, STRATAQ_FOLDER, type EngineFolders } from '../engine/builds.ts';
import { type EngineCommand } from '../engine/engine.ts';
import { HardwareMonitor } from '../engine/hardware-monitor.ts';
import { findModel, findPackArch, findPackGguf, findUtilProgram, getEngineCommand } from '../engine/launch.ts';
import { McpHub } from '../mcp/hub.ts';
import { findAddon } from '../packs/addons.ts';
import { readModelName } from '../packs/packs.ts';
import { addAgentRoutes } from './agent-routes.ts';
import { handleCountTokens, handleMessages } from './anthropic.ts';
import { ApiMonitor } from './api-monitor.ts';
import { findMissingBuildTools, openBuildWindow } from './build-window.ts';
import { type ChatHost } from './chat-api.ts';
import { findGraphicsMemory } from './graphics-memory.ts';
import {
    findFile, HttpError, openFolder, readJson, Router, sendHttpError, sendJson, serveFile, serveStatic,
} from './http.ts';
import { LoadedModel } from './model.ts';
import {
    addApiKeyIfNeeded, decideAccess, findLanAddresses, getCorsHeaders, getRequiredKey, isAllAddresses,
    isFromThisComputer, planListening, readServerSettings, saveServerSettings, type ListenPlan, type NetworkOptions,
    type ServerSettings
} from './network.ts';
import { handleChatCompletions, handleModels } from './openai.ts';
import { handleResponses } from './responses.ts';
import { ModelConfigStore } from './model-config-store.ts';
import { checkRemoteEdit } from './remote-edits.ts';
import { StatusFeed } from './status-feed.ts';
import { chatWithTools } from './tool-loop.ts';
import { findUnconfiguredModels } from './unconfigured-models.ts';
import { getEngineFolders, type StrataqFolders } from './user-folders.ts';

/** Where the server listens and where it keeps its files. NetworkOptions say who may use it, with the saved
 *  ServerSettings. */
export interface AppOptions extends NetworkOptions {
    port: number;
    /** Where the server finds and keeps its files: model configurations, logs, engines and models. */
    folders: StrataqFolders;
    /** Folder of the built web UI. */
    webRoot: string;
    /** Folder of the benchmark results (the checkout's `benchmarks`), served read-only at `/benchmarks/` for the
     *  benchmarks page; not served if absent. */
    benchmarksFolder?: string;
    /** The tool server file: the MCP servers whose tools the Chat page can use, in Claude Desktop's format. Default:
     *  `mcp.json` in the user data folder. */
    mcpFile?: string;
    /** Enables server-side agent script execution and working-folder access (`--grant-agent-access`). */
    grantAgentAccess?: boolean;
}

/** Number of engine statuses kept for the Activity page's charts (two a second). */
const STATUS_HISTORY = 240;

/** The refusal of the MCP routes for clients on other computers. */
const MCP_ONLY_LOCAL = 'Tools from MCP servers can be used and set up only on the computer that runs Strataq.';

/** The refusal of the download routes for clients on other computers. */
const MODELS_ONLY_LOCAL = 'Models can be downloaded only on the computer that runs Strataq.';

/** The catalog of the models Strataq can download. */
const CATALOG_FILE = path.join(STRATAQ_FOLDER, 'data', 'downloadable-models.json');

/** Gets the add-ons that Strataq can download for the model whose (first) file is `modelFile`, of architecture
 *  `arch`, and whether it has each; undefined if the catalog has no family of the model (findModelFamily). */
async function getModelAddons(modelFile: string, arch: string): Promise<ModelAddon[] | undefined> {
    const catalog = await readCatalog(CATALOG_FILE).catch(() => undefined);
    const family = catalog && findModelFamily(catalog, modelFile, arch,
        await readModelName(modelFile).catch(() => undefined));
    return family && Promise.all(family.addons.map(async a => ({ family: family.id, kind: a.kind, title: a.title,
        about: a.about, size: getAddonSize(a), foundAt: await findAddon(modelFile, arch, a.kind) })));
}

/** The Strataq server: the OpenAI- and Anthropic-compatible APIs, the web UI and the API the UI uses to manage
 *  model configurations and the loaded model. One model is loaded at a time. */
export class AppServer implements ChatHost {
    readonly monitor = new ApiMonitor();
    readonly configs: ModelConfigStore;
    /** The MCP servers of the tool server file, started when the server starts listening. */
    readonly mcp: McpHub;
    /** Where the engine programs are: the checkout's builds and the downloaded engines. */
    readonly engineFolders: EngineFolders;
    /** The models and add-ons being downloaded, and those downloaded before. */
    readonly downloads: DownloadQueue;
    /** True once the reader declined the engine downloads that the page offers when it opens ("Not now"), so that
     *  the page does not ask again until the server starts again. */
    private isSetupDeclined = false;
    /** The GPUs', disks', processors' and RAM's readings for the Activity page. */
    readonly hardware = new HardwareMonitor(() => this.findHardwareCommand());
    model?: LoadedModel;
    /** The load under way: the model configuration's name, what it does now and what cancels it. */
    private loading?: { name: string; step?: string; abort: AbortController; done: Promise<void> };
    private modelError?: Problem;
    /** ServerStatus.finishedDownloads. */
    private finishedDownloads = 0;
    private readonly statusHistory: EngineStatus[] = [];
    private readonly feed = new StatusFeed(() => this.getStatus(), () => this.statusHistory);
    private readonly router = new Router();
    private url = '';
    /** The server's own settings, read again whenever it decides where to listen. */
    private settings: ServerSettings = {};
    /** The HTTP server and why it listens where it does. */
    private listener?: { server: Server; plan: ListenPlan };

    constructor(readonly options: AppOptions) {
        this.configs = new ModelConfigStore(options.folders.userData);
        this.mcp = new McpHub(options.mcpFile ?? path.join(options.folders.userData, MCP_FILE_NAME));
        this.engineFolders = getEngineFolders(options.folders);
        this.downloads = new DownloadQueue(path.join(options.folders.appData, 'downloads.json'), () => {
            this.finishedDownloads++;
            this.feed.push();
            // A download can supply a missing engine; unrelated load failures still need attention.
            if (this.modelError?.message.includes('not on this computer yet'))
                this.modelError = undefined;
        });
        this.addRoutes();
    }

    /** Starts listening on `requestedPort` (default: the options' port), on this computer only or for other
     *  computers too as the options and the saved settings say; returns the address of the web UI. */
    async listen(requestedPort = this.options.port): Promise<string> {
        const plan = await this.readSettingsAndPlan();
        if (this.options.grantAgentAccess)
            await mkdir(this.options.folders.work, { recursive: true });
        await this.listenOn(requestedPort, plan);
        await this.mcp.reload();
        const host = isAllAddresses(plan.host) ? '127.0.0.1' : plan.host;
        return (this.url = `http://${host.includes(':') ? `[${host}]` : host}:${this.getPort()}`);
    }

    /** Saves a change to the use from other computers and, if it changes where the server listens, listens there
     *  instead, on the same port. Requests under way go on. */
    async changeNetwork(change: NetworkChange): Promise<NetworkInfo> {
        if (change.exposure !== undefined && !isNetworkExposure(change.exposure))
            throw new RangeError(`exposure must be one of ${NETWORK_EXPOSURES.join(', ')}.`);
        if (change.requireApiKey !== undefined && typeof change.requireApiKey !== 'boolean')
            throw new RangeError('requireApiKey must be true or false.');
        await this.saveSettings({ ...this.settings, ...change.exposure && { exposure: change.exposure },
            ...change.requireApiKey !== undefined && { requireApiKey: change.requireApiKey } });
        const plan = await this.readSettingsAndPlan(), old = this.listener!;
        if (plan.host !== old.plan.host) {
            const port = this.getPort();
            old.server.close();
            await this.listenOn(port, plan).catch(async (e: unknown) => {
                await this.listenOn(port, old.plan);
                throw e;
            });
        }
        return this.getNetworkInfo(true);
    }

    /** Gets what the Connect section shows about use from other computers; the API key only for `forThisComputer`.
     */
    getNetworkInfo(forThisComputer: boolean): NetworkInfo {
        const { plan } = this.listener!;
        const requiredKey = getRequiredKey(this.options, this.settings);
        const lanAddresses = !plan.exposed ? [] : isAllAddresses(plan.host) ? findLanAddresses() : [plan.host];
        return {
            exposure: this.settings.exposure ?? 'auto', fixedBy: plan.fixedBy, autoExpose: !!this.options.autoExpose,
            exposed: plan.exposed, addresses: lanAddresses.map(a => `http://${a}:${this.getPort()}`),
            requireApiKey: !!requiredKey, keyFromCommandLine: !!this.options.apiKey,
            apiKey: forThisComputer ? this.options.apiKey ?? this.settings.apiKey : undefined,
            canChange: forThisComputer,
        };
    }

    requireModel(): LoadedModel {
        if (!this.model?.engine.isRunning)
            throw new HttpError(503, this.loading ? `The model "${this.loading.name}" is still loading.`
                : 'No model is loaded. Open the Strataq page and load one on the Models page.');
        return this.model;
    }

    modelNames(): string[] {
        return this.model ? [this.model.modelName] : [];
    }

    /** Loads the model named by a configuration, unloading the current one first. */
    async load(name: string) {
        if (this.loading)
            throw new HttpError(409, `"${this.loading.name}" is loading; wait for it to finish, or cancel it.`);
        const abort = new AbortController();
        let finish!: () => void;
        const done = new Promise<void>(resolve => finish = resolve);
        const loading: AppServer['loading'] = this.loading = { name, abort, done };
        this.modelError = undefined;
        this.feed.push();
        try {
            const entry = await this.configs.get(name);
            await this.unloadModel();
            const model = await LoadedModel.load(entry, this.options.folders.logs, this.engineFolders, step => {
                loading.step = step;
                this.feed.push();
            }, abort.signal);
            this.model = model;
            this.statusHistory.length = 0;
            model.engine.once('exit', () => {
                if (this.model !== model)
                    return;
                this.model = undefined;
                void model.unload().catch(error => console.error('[strataq] Could not close the model:', error));
                const stop = model.engine.describeStop('The engine stopped by itself');
                this.modelError = { ...stop, message: `${stop.message} Its log is in ${this.options.folders.logs}.` };
                this.feed.push();
            });
            model.engine.on('status', (status: EngineStatus) => {
                this.statusHistory.push(status);
                if (this.statusHistory.length > STATUS_HISTORY)
                    this.statusHistory.shift();
                this.feed.push();
            });
        } catch (e) {
            if (abort.signal.aborted)
                throw new HttpError(409, `Loading "${name}" was cancelled.`);
            const problem = getProblem(e);
            this.modelError = { ...problem, message: `The model could not be loaded: ${problem.message}` };
            throw e;
        } finally {
            this.loading = undefined;
            finish();
            this.feed.push();
        }
    }

    /** Unloads the model, or cancels its load; resolves once its engine has ended. */
    async unload() {
        if (this.loading) {
            this.loading.abort.abort(new Error('cancelled'));
            this.feed.push();
            await this.loading.done;
        }
        await this.unloadModel();
        this.feed.push();
    }

    private async unloadModel() {
        const model = this.model;
        this.model = undefined;
        await model?.unload();
    }

    /** Unloads the model and ends the MCP servers and the hardware readers, before the server exits. */
    async close() {
        this.hardware.stop();
        this.feed.close();
        await Promise.all([this.downloads.close(), this.unload(), this.mcp.close()]);
    }

    getStatus(): ServerStatus {
        const m = this.model;
        return {
            model: m && {
                config: m.entry.name, modelName: m.modelName, family: m.family, maxContext: m.engine.maxContext,
                info: m.engine.info, picturesOff: m.picturesOff, engine: m.engine.status,
            },
            loading: this.loading?.name, loadingStep: this.loading?.step,
            isCancelling: this.loading?.abort.signal.aborted, modelError: this.modelError ?? m?.engine.problem,
            finishedDownloads: this.finishedDownloads, active: this.monitor.getActive(),
            apiBase: `${this.url}/v1`,
            agentAccess: !!this.options.grantAgentAccess,
            workFolder: this.options.grantAgentAccess ? this.options.folders.work : undefined,
        };
    }

    private async handle(req: IncomingMessage, res: ServerResponse) {
        const url = new URL(req.url ?? '/', 'http://x');
        const { origin, host } = req.headers;
        const access = decideAccess({ method: req.method ?? 'GET', path: url.pathname, origin, host,
            fromThisComputer: isFromThisComputer(req.socket.remoteAddress), sentKey: getKey(req),
            requiredKey: getRequiredKey(this.options, this.settings) });
        res.setHeader('Vary', 'Origin');
        if (access.crossOrigin) {
            for (const [name, value] of Object.entries(getCorsHeaders(origin!,
                req.headers['access-control-request-headers'])))
                res.setHeader(name, value);
        }
        if (access.refusal) {
            sendJson(res, access.refusal.status, { error: { message: access.refusal.message,
                type: access.refusal.status === 401 ? 'authentication_error' : 'permission_error' } });
            return;
        }
        if (req.method === 'OPTIONS') {
            res.writeHead(204).end();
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
            requireLocal(req, MCP_ONLY_LOCAL);
            return (model, conversation, options) => chatWithTools(model, conversation, options, this.mcp, servers);
        }));
        addAgentRoutes(r, this.mcp, !!this.options.grantAgentAccess, requireLocalHost, this.options.folders.work);

        r.add('GET', '/api/status', (_, res) => sendJson(res, 200, this.getStatus()));
        r.add('GET', '/api/events', (_, res) => this.feed.add(res));
        r.add('GET', '/api/network', (req, res) =>
            sendJson(res, 200, this.getNetworkInfo(isFromThisComputer(req.socket.remoteAddress))));
        r.add('PUT', '/api/network', async (req, res) => {
            requireLocal(req, 'Who may use Strataq can be changed only on the computer that runs it.');
            sendJson(res, 200, await this.changeNetwork(await readJson<NetworkChange>(req)));
        });
        r.add('GET', '/api/model-configs', async (req, res) => {
            const configs = await this.configs.list();
            sendJson(res, 200, { folder: this.configs.folder, configs, loaded: this.model?.entry.name,
                unconfigured: await findUnconfiguredModels(this.options.folders.models, this.downloads.getStates(),
                    configs),
                fromOtherComputer: !isFromThisComputer(req.socket.remoteAddress) } satisfies ModelConfigList);
        });
        r.add('PUT', '/api/model-configs/:name', async (req, res, p) => {
            const body = await readJson<{ config: ModelConfig; oldName?: string }>(req);
            // Another computer could otherwise make Strataq run any program (remote-edits.ts)
            if (!isFromThisComputer(req.socket.remoteAddress))
                await checkRemoteEdit(body.oldName ? await this.configs.get(body.oldName)
                    : this.getUnsavedEntry(getNewModelConfig()), body.config);
            sendJson(res, 200, await this.configs.save(p.name, body.config, body.oldName));
        });
        r.add('DELETE', '/api/model-configs/:name', async (_, res, p) => {
            if (this.model?.entry.name === p.name)
                throw new HttpError(409, 'Unload the model before deleting its model configuration.');
            await this.configs.delete(p.name);
            sendJson(res, 200, {});
        });
        r.add('POST', '/api/model-configs/:name/load', async (_, res, p) => {
            await this.load(p.name);
            sendJson(res, 200, this.getStatus());
        });
        r.add('POST', '/api/unload', async (_, res) => {
            await this.unload();
            sendJson(res, 200, this.getStatus());
        });
        r.add('POST', '/api/engine-help', async (req, res) =>
            sendJson(res, 200, await getEngineHelp(await this.readEngineCommand(req))));
        r.add('POST', '/api/engine-settings', async (req, res) =>
            sendJson(res, 200, await getEngineSettings(await this.readEngineCommand(req))));
        r.add('POST', '/api/engines/check', async (req, res) => {
            requireLocal(req, 'Engines can be looked for only on this computer.');
            const { config } = await readJson<{ config: ModelConfig }>(req);
            const entry = this.getUnsavedEntry(config);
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

        r.add('GET', '/api/engines/setup', async (req, res) => {
            requireLocal(req, MODELS_ONLY_LOCAL);
            const plan = await planEngineSetup(this.engineFolders);
            const downloads = getSetupDownloads(plan, this.engineFolders);
            sendJson(res, 200, { ready: !downloads.length && !plan.problem, downloads, problem: plan.problem,
                pathTooLong: plan.pathTooLong, cause: plan.cause, canBuild: !!this.options.folders.checkout,
                declined: this.isSetupDeclined } satisfies EngineSetupCheck);
        });
        r.add('POST', '/api/engines/setup/decline', async (req, res) => {
            requireLocal(req, MODELS_ONLY_LOCAL);
            this.isSetupDeclined = true;
            sendJson(res, 200, {});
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
            else if (p.action === 'open-folder')
                openFolder(this.downloads.getStates().find(d => d.id === p.id)?.folder);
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
            requireLocal(req, MCP_ONLY_LOCAL);
            sendJson(res, 200, this.mcp.getOverview());
        });
        r.add('PUT', '/api/mcp', async (req, res) => {
            requireLocal(req, MCP_ONLY_LOCAL);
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
        r.add('GET', '/api/hardware', (req, res) => {
            // (the readings start strataq-util)
            requireLocal(req, 'The hardware readings are shown only on the computer that runs Strataq.');
            sendJson(res, 200, this.hardware.getHistory());
        });

        r.add('GET', '/api/requests', (_, res) => sendJson(res, 200, this.monitor.list()));
        r.add('GET', '/api/requests/:id', (_, res, p) => {
            const record = this.monitor.get(p.id);
            if (!record)
                throw new HttpError(404, 'That request is no longer kept.');
            sendJson(res, 200, record);
        });
        r.add('POST', '/api/requests/:id/cancel', (_, res, p) => {
            if (!this.monitor.cancel(p.id))
                throw new HttpError(404, 'That request is no longer kept.');
            sendJson(res, 200, {});
        });
        r.add('GET', '/api/context/:id', async (_, res, p) => {
            const model = this.requireModel();
            const tokens = await model.engine.getContext(p.id);
            if (!tokens)
                throw new HttpError(404, 'The engine no longer holds that conversation.');
            sendJson(res, 200, { id: p.id, tokens, text: model.tokenizer.decode(tokens),
                pieces: tokens.map(t => model.tokenizer.decode([t])) });
        });
    }

    /** Queues the downloads that the computer lacks to run Strataq's engines on its graphics card (planEngineSetup):
     *  the newest release's engine package and the GPU libraries it needs. Returns their titles. Throws an HttpError
     *  if no downloads can be offered. */
    private async downloadEngines(): Promise<string> {
        const plan = await planEngineSetup(this.engineFolders);
        if (plan.problem)
            throw new HttpError(409, plan.problem);
        const titles = getSetupDownloads(plan, this.engineFolders).map(d => d.title);
        if (!titles.length)
            throw new HttpError(409, 'This computer has the engines for its card already.');
        void queueEngineSetup(plan, this.engineFolders, this.downloads)
            .catch(e => console.error('[strataq] Could not download the engines:', e));
        return titles.join(' and ');
    }

    /** Gets what the Get models page shows: the catalog, the downloads, where they go and the computer's memory. */
    private async getDownloadsOverview(): Promise<DownloadsOverview> {
        return { catalog: await readCatalog(CATALOG_FILE), downloads: this.downloads.getStates(),
            modelsFolder: this.options.folders.models, ramGB: os.totalmem() / 1e9,
            graphicsGB: await findGraphicsMemory() / 1e9 };
    }

    /** Gets the command that starts the engine of the model configuration a request sends, to run the engine for what
     *  it tells about itself. It runs a program the request names, so only for the reader's own computer. */
    private async readEngineCommand(req: IncomingMessage): Promise<EngineCommand> {
        requireLocal(req, 'Engines can be asked about themselves only on this computer.');
        const { config } = await readJson<{ config: ModelConfig }>(req);
        return getEngineCommand(this.getUnsavedEntry(config), this.options.folders.logs, this.engineFolders);
    }

    /** Gets a model configuration that the editor has not saved as if it were a file in the model configurations
     *  folder, so that its relative paths start where they will once it is saved. */
    private getUnsavedEntry(config: ModelConfig): ModelConfigEntry {
        return { name: 'unsaved', file: path.join(this.configs.folder, 'unsaved.json'), config };
    }

    /** Gets the command of the newest strataq-util among the engine builds that can run, which reads the GPUs and
     *  disks, or undefined when there is none. */
    private findHardwareCommand() {
        const util = findUtilProgram(this.engineFolders);
        return util && { ...util, args: ['--hardware-monitor'] };
    }

    /** Writes changed live settings into the loaded model configuration's engine arguments, as its new defaults.
     *  Settings without an engine flag (such as `shared_memory`) are left out. A pool's size (`gpu-mib`, `ram-mib`) is
     *  saved as the engine has it after the change (`settings`, its live values), as it rounds the size asked for. */
    private async saveLiveSettings(values: LiveValues, settings: LiveValues) {
        const entry = this.requireModel().entry;
        let args = entry.config.args ?? [];
        for (const [name, value] of Object.entries(values)) {
            const setting = findSetting(`--${name}`);
            if (setting?.live)
                args = setArg(args, setting.flag, POOL_SIZES.includes(name) ? String(settings[name])
                    : setting.kind !== 'switch' ? String(value)
                    : value === 'on' || Number(value) === 1 ? 'on' : 'off');
        }
        entry.config.args = args;
        await this.configs.save(entry.name, entry.config, entry.name);
    }

    /** Reads the saved settings and decides where to listen, making the API key the first time that other computers
     *  can reach the server. */
    private async readSettingsAndPlan(): Promise<ListenPlan> {
        this.settings = await readServerSettings(this.settingsFile);
        const plan = planListening(this.options, this.settings);
        const settings = addApiKeyIfNeeded(plan, this.options, this.settings);
        if (settings !== this.settings)
            await this.saveSettings(settings);
        return plan;
    }

    /** Starts a new HTTP server listening as `plan` says, which becomes the server's listener. Throws EADDRINUSE if
     *  the port is taken. */
    private async listenOn(port: number, plan: ListenPlan) {
        // Windows lets a program listen on all addresses while another (another Strataq, say) listens on 127.0.0.1 at
        // the same port and gets this computer's requests: count the port as taken then
        if (isAllAddresses(plan.host) && port !== 0) {
            const probe = await startListening(createServer(), port, '127.0.0.1');
            await new Promise(done => probe.close(done));
        }
        const server = await startListening(createServer(
            (req, res) => void this.handle(req, res).catch(error => sendHttpError(res, error))), port, plan.host);
        this.listener = { server, plan };
    }

    private getPort() {
        return (this.listener!.server.address() as AddressInfo).port;
    }

    private get settingsFile() {
        return path.join(this.options.folders.userData, SERVER_SETTINGS_FILE_NAME);
    }

    private async saveSettings(settings: ServerSettings) {
        await saveServerSettings(this.settingsFile, settings);
        this.settings = settings;
    }
}

/** The settings that size the engine's pools, which it rounds (saveLiveSettings). */
const POOL_SIZES = ['gpu-mib', 'ram-mib'];

/** Adds the sizes the engine leaves to the system: the RAM's, and the SSD's (the disk of the engine's pause
 *  folder, whose pool is the pause allowance `ssd-pause-mib`). */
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
        const budget = getNumber(report.settings['ssd-pause-mib']);
        if (budget != null && ssd.pausedBudget == null) {
            ssd.pausedBudget = budget * 2 ** 20;
            ssd.smallest ??= 0;
            ssd.largest ??= ssd.free + ssd.pausedBudget;
        }
    }
    return report;
}

/** Starts `server` listening; resolves to it once it listens. */
function startListening(server: Server, port: number, host: string): Promise<Server> {
    return new Promise((resolve, reject) => {
        server.once('error', reject);
        server.listen(port, host, () => resolve(server));
    });
}

/** Refuses a request from another computer with `message`. */
function requireLocal(req: IncomingMessage, message: string) {
    if (!isFromThisComputer(req.socket.remoteAddress))
        throw new HttpError(403, message);
}

/** Refuses foreign hosts even on a LAN listener, since DNS rebinding can reach it over a loopback socket. */
function requireLocalHost(req: IncomingMessage, message: string) {
    requireLocal(req, message);
    let host = '';
    try {
        host = new URL(`http://${req.headers.host ?? ''}`).hostname.replace(/^\[|\]$/g, '');
    } catch { /* malformed Host header */ }
    if (!isLoopback(host))
        throw new HttpError(403, message);
}

function isLoopback(address = '') {
    const a = address.toLowerCase();
    return a === 'localhost' || a === '::1' || /^(::ffff:)?127(\.\d{1,3}){3}$/.test(a);
}

/** Gets the API key a request sends, as `x-api-key` or `Authorization: Bearer`. */
function getKey(req: IncomingMessage): string | undefined {
    const key = req.headers['x-api-key'];
    return (Array.isArray(key) ? key[0] : key) ?? req.headers.authorization?.replace(/^Bearer\s+/i, '');
}

