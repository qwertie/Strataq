import { existsSync, renameSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { STRATAQ_FOLDER, type EngineFolders } from '../engine/builds.ts';

/** Where the server finds and keeps its files. Its command line sets each (main.ts); the defaults are the folders
 *  an installed program uses on the system (getUserFolders), and the source checkout's launchers name the checkout
 *  instead. */
export interface StrataqFolders {
    /** A source checkout, whose builds are the engines and whose Build-engine script builds missing ones; absent
     *  where Strataq was installed. */
    checkout?: string;
    /** The model configuration files and the tool server file (mcp.json): the user's settings. */
    userData: string;
    /** Engine logs of model configurations that name no log file. */
    logs: string;
    /** What Strataq keeps for itself on this computer: downloaded engines and GPU libraries, and the state of
     *  downloads. */
    appData: string;
    /** Where downloaded models go unless the reader chooses another folder. */
    models: string;
    /** The Chat page's starting working folder, where the model reads and writes files until the reader picks
     *  another. */
    work: string;
}

/** Gets the folders in which Strataq keeps the user's files, by the system's conventions: settings in `%APPDATA%`
 *  (Windows) or `~/.config` (Linux, or `$XDG_CONFIG_HOME`), its own data in `%LOCALAPPDATA%` or `~/.local/share`
 *  (`$XDG_DATA_HOME`), and models and the Chat page's files in the `Strataq/models` and `Strataq/work` folders of the
 *  home folder, where people can find them. */
export function getUserFolders(): Omit<StrataqFolders, 'checkout' | 'logs'> {
    const home = os.homedir();
    const windows = process.platform === 'win32';
    const env = (name: string, fallback: string) => process.env[name] || fallback;
    return {
        userData: windows ? path.join(env('APPDATA', path.join(home, 'AppData', 'Roaming')), 'Strataq')
            : path.join(env('XDG_CONFIG_HOME', path.join(home, '.config')), 'strataq'),
        appData: windows ? path.join(env('LOCALAPPDATA', path.join(home, 'AppData', 'Local')), 'Strataq')
            : path.join(env('XDG_DATA_HOME', path.join(home, '.local', 'share')), 'strataq'),
        models: path.join(home, 'Strataq', 'models'),
        work: path.join(home, 'Strataq', 'work'),
    };
}

/** Gets the folders of `choices`, each one that is absent taking its default: getUserFolders', except that a
 *  checkout keeps model configurations in its `user-data` folder and logs in its `logs` folder, and logs otherwise go
 *  in the app's data folder. */
export function getFolders(choices: Partial<StrataqFolders>): StrataqFolders {
    const user = getUserFolders();
    const checkout = choices.checkout && path.resolve(choices.checkout);
    const appData = path.resolve(choices.appData ?? user.appData);
    return {
        checkout, appData,
        userData: path.resolve(choices.userData ?? (checkout ? path.join(checkout, 'user-data') : user.userData)),
        logs: path.resolve(choices.logs ?? path.join(checkout ?? appData, 'logs')),
        models: path.resolve(choices.models ?? user.models),
        work: path.resolve(choices.work ?? user.work),
    };
}

/** Gets where the engine programs of `folders` are: the checkout's builds and the downloaded engine packages, with
 *  the GPU libraries downloaded for them. */
export function getEngineFolders(folders: StrataqFolders): EngineFolders {
    return { checkout: folders.checkout, downloads: path.join(folders.appData, 'engines'),
        gpuLibraries: findGpuLibrariesFolder(folders.appData) };
}

/** Gets the default folders of the developer tools in `app/scripts`, which run from this checkout. */
export function getCheckoutFolders(): StrataqFolders {
    return getFolders({ checkout: STRATAQ_FOLDER });
}

/** Gets where the engine programs are for the developer tools in `app/scripts`: the checkout's builds and the
 *  engines that Strataq downloaded. */
export function getCheckoutEngineFolders(): EngineFolders {
    return getEngineFolders(getCheckoutFolders());
}

/** Finds the folder of the GPU libraries in `appData`: `gpu`. It was `gpu-libraries` in 0.2.60's release candidates,
 *  which made the paths of AMD's kernel files 10 characters longer than needed (they have a limit, gpu-library-paths.ts'
 *  MAX_AMD_PATH), and is renamed the first time; if that fails (a program in it runs), the old one is used until it
 *  succeeds. Linux keeps the old folder because renaming it can succeed while a running engine still needs files
 *  by their old paths. */
function findGpuLibrariesFolder(appData: string): string {
    const folder = path.join(appData, 'gpu'), old = path.join(appData, 'gpu-libraries');
    if (!existsSync(folder) && existsSync(old)) {
        if (process.platform !== 'win32')
            return old;
        try {
            renameSync(old, folder);
        } catch {
            return existsSync(folder) ? folder : old;
        }
    }
    return folder;
}
