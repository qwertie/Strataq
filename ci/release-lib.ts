/**
 *  Pure helper functions for Strataq's interactive CI & release tool (ci/release.ts):
 *  parsing GitHub fork remotes, version numbers and suggestions, updating version files,
 *  detecting engine changes, verifying release assets, and building `gh workflow run` arguments.
 */
import { ALL_CI_ENGINE_TARGETS, selectEngineTargets } from './scripts/read-config.ts';

export interface ParsedVersion {
    major: number;
    minor: number;
    patch: number;
    prerelease?: string;
    /** Numeric semver `major.minor.patch`, used in package.json and Cargo.toml. */
    base: string;
    /** Full version without leading `v`, e.g. `0.3.0-rc1` or `0.3.0`. */
    full: string;
}

export interface WorkflowDispatchOptions {
    repo: string;
    ref: string;
    mode: 'release' | 'warm-cache';
    tag?: string;
    engines: boolean;
    installers: boolean;
    targets?: string;
}

/** Files outside `engine/` whose changes require rebuilding or repackaging the engine packages. */
const ENGINE_TRIGGER_FILES = new Set([
    'Build-engine.cmd',
    'Build-engine.sh',
    'ci/config.json',
    'ci/installer-packaging/get-rocm-sdk.ts',
    'ci/installer-packaging/gpu-library-manifests.ts',
    'ci/installer-packaging/package-engines.ts',
    'ci/installer-packaging/rocm-wheels.json',
    'ci/installer-packaging/rocm-wheels.ts',
]);

/** Extracts `<owner>/<repo>` from a GitHub HTTPS or SSH remote URL (any fork), or null if not GitHub. */
export function parseGithubRepo(remoteUrl: string): string | null {
    const trimmed = remoteUrl.trim().replace(/\/+$/, '');
    const pattern = /^(?:https?:\/\/|ssh:\/\/git@|git@)github\.com[:/]([^/\s]+)\/([^/\s]+?)(?:\.git)?$/i;
    const match = trimmed.match(pattern);
    if (!match)
        return null;
    return `${match[1]}/${match[2]}`;
}

/** Parses `v0.3.0`, `0.3.0`, or `0.2.60-rc5`, or returns null if not valid semver (+ optional prerelease). */
export function parseVersion(raw: string): ParsedVersion | null {
    const cleaned = raw.trim().replace(/^v/i, '');
    const match = cleaned.match(/^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$/);
    if (!match)
        return null;
    const major = Number(match[1]);
    const minor = Number(match[2]);
    const patch = Number(match[3]);
    const prerelease = match[4];
    const base = `${major}.${minor}.${patch}`;
    return { major, minor, patch, prerelease, base, full: prerelease ? `${base}-${prerelease}` : base };
}

/** Normalizes a version or tag string to start with a lowercase `v` prefix. */
export function formatTag(versionOrTag: string): string {
    return `v${versionOrTag.trim().replace(/^v/i, '')}`;
}

/** Proposes up to three ordered next version strings from the checkout's version and the latest git tag. */
export function suggestNextVersions(currentPackageVersion: string, latestTag?: string): string[] {
    const pkg = parseVersion(currentPackageVersion);
    const tag = latestTag ? parseVersion(latestTag) : null;
    const candidates: string[] = [];

    const add = (v: string) => {
        if (!candidates.includes(v))
            candidates.push(v);
    };

    if (pkg && tag && compareBaseVersions(pkg, tag) > 0) {
        add(`${pkg.base}-rc1`);
        add(pkg.base);
        if (tag.prerelease)
            add(bumpPrerelease(tag));
    } else if (tag?.prerelease) {
        add(bumpPrerelease(tag));
        add(tag.base);
        add(`${tag.major}.${tag.minor + 1}.0`);
    } else if (tag) {
        add(`${tag.major}.${tag.minor}.${tag.patch + 1}`);
        add(`${tag.major}.${tag.minor}.${tag.patch + 1}-rc1`);
        add(`${tag.major}.${tag.minor + 1}.0`);
    } else if (pkg) {
        add(`${pkg.base}-rc1`);
        add(pkg.base);
        add(`${pkg.major}.${pkg.minor + 1}.0`);
    } else {
        add('0.1.0-rc1');
        add('0.1.0');
    }

    return candidates.slice(0, 3);
}

/** Updates `"version"` in `app/package.json` and `[package]` `version` in `Cargo.toml` to the base semver. */
export function updateVersionFiles(
    packageJsonText: string,
    cargoTomlText: string,
    versionOrTag: string,
): { packageJson: string; cargoToml: string; baseVersion: string } {
    const parsed = parseVersion(versionOrTag);
    if (!parsed)
        throw new Error(`Invalid version "${versionOrTag}": expected X.Y.Z or X.Y.Z-rcN.`);

    const versionField = /("version"\s*:\s*")[^"]+(")/;
    if (!versionField.test(packageJsonText))
        throw new Error('Could not find a "version" field in app/package.json.');
    const packageJson = packageJsonText.replace(versionField, `$1${parsed.base}$2`);

    const cargoToml = updateCargoPackageVersion(cargoTomlText, parsed.base);
    return { packageJson, cargoToml, baseVersion: parsed.base };
}

/** Returns the changed repository-relative paths that affect the built engine packages. */
export function findEngineFiles(changedFiles: readonly string[]): string[] {
    return changedFiles.filter(rawPath => {
        const file = rawPath.replaceAll('\\', '/').replace(/^\.\//, '');
        // (the engines' tests are not packaged)
        return file.startsWith('engine/') && !file.startsWith('engine/tests/') || ENGINE_TRIGGER_FILES.has(file);
    });
}

/** Returns the expected release asset filenames for `tag` (3 installers, plus 8 engine files when included). */
export function getExpectedAssets(tagOrVersion: string, includeEngines: boolean): string[] {
    const tag = formatTag(tagOrVersion);
    const bare = tag.slice(1);
    const installers = [
        `Strataq-${bare}-windows-x64-setup.exe`,
        `Strataq-${bare}-linux-amd64.deb`,
        `Strataq-${bare}-linux-x86_64.AppImage`,
    ];
    return includeEngines ? [...installers, ...getEngineAssets(tag)] : installers;
}

/** Returns true if `presentAssets` holds all 8 engine files of `tag`. */
export function hasAllEngineAssets(tagOrVersion: string, presentAssets: readonly string[]): boolean {
    const have = new Set(presentAssets);
    return getEngineAssets(formatTag(tagOrVersion)).every(name => have.has(name));
}

/**
 *  Decides what to offer when the release tag already exists: reuse it when it is at HEAD; otherwise offer to move it
 *  to HEAD, unless its release is published (people may have downloaded it) or HEAD does not descend from it.
 */
export function planExistingTag(tag: { atHead: boolean, isAncestorOfHead: boolean, isPublished: boolean }):
    'reuse' | 'offer-move' | 'published' | 'diverged' {
    if (tag.atHead)
        return 'reuse';
    if (tag.isPublished)
        return 'published';
    return tag.isAncestorOfHead ? 'offer-move' : 'diverged';
}

/** Returns which expected assets for `tag` are not yet attached in `presentAssets`. */
export function findMissingAssets(
    tagOrVersion: string,
    includeEngines: boolean,
    presentAssets: readonly string[],
): string[] {
    const have = new Set(presentAssets);
    return getExpectedAssets(tagOrVersion, includeEngines).filter(name => !have.has(name));
}

/** Builds the argument array for `gh workflow run release.yml ...`. */
export function buildWorkflowDispatchArgs(options: WorkflowDispatchOptions): string[] {
    if (options.mode === 'release' && !options.tag)
        throw new Error('Release mode requires a tag.');
    const validated = selectEngineTargets(options.targets?.trim() || 'all');
    const normalizedTargets = validated.length === ALL_CI_ENGINE_TARGETS.length ? 'all' : validated.join(',');

    const args = [
        'workflow', 'run', 'release.yml',
        '--ref', options.ref,
        '-R', options.repo,
        '-f', `mode=${options.mode}`,
    ];
    if (options.tag)
        args.push('-f', `tag=${options.tag}`);
    args.push(
        '-f', `engines=${options.engines}`,
        '-f', `installers=${options.installers}`,
        '-f', `targets=${normalizedTargets}`,
    );
    return args;
}

/** Formats a duration in seconds as `45s`, `2m 05s`, or `1h 02m`. */
export function formatDuration(totalSeconds: number): string {
    const secs = Math.max(0, Math.round(totalSeconds));
    const hours = Math.floor(secs / 3600);
    const mins = Math.floor((secs % 3600) / 60);
    const rem = secs % 60;
    if (hours > 0)
        return `${hours}h ${String(mins).padStart(2, '0')}m`;
    if (mins > 0)
        return `${mins}m ${String(rem).padStart(2, '0')}s`;
    return `${rem}s`;
}

/** Extracts the last concise ccache hit-rate summary from `ccache -s` output, or null if none is found. */
export function parseCcacheSummary(logText: string): string | null {
    const match = [...logText.matchAll(/Hits:\s+(\d+)\s*\/\s*(\d+)\s*\(([\d.]+%)\)/g)].at(-1);
    if (!match)
        return null;
    return `${match[1]}/${match[2]} hits (${match[3]})`;
}

function compareBaseVersions(a: ParsedVersion, b: ParsedVersion): number {
    return (a.major - b.major) || (a.minor - b.minor) || (a.patch - b.patch);
}

function getEngineAssets(tag: string): string[] {
    return [
        `strataq-engines-${tag}-windows-cuda.zip`,
        `strataq-engines-${tag}-windows-cuda.json`,
        `strataq-engines-${tag}-windows-hip.zip`,
        `strataq-engines-${tag}-windows-hip.json`,
        `strataq-engines-${tag}-linux-cuda.tar.gz`,
        `strataq-engines-${tag}-linux-cuda.json`,
        `strataq-engines-${tag}-linux-hip.tar.gz`,
        `strataq-engines-${tag}-linux-hip.json`,
    ];
}

function bumpPrerelease(version: ParsedVersion): string {
    const match = version.prerelease?.match(/^(.*?)(\d+)$/);
    if (!match)
        return `${version.base}-rc1`;
    return `${version.base}-${match[1]}${Number(match[2]) + 1}`;
}

function updateCargoPackageVersion(cargoTomlText: string, baseVersion: string): string {
    const lines = cargoTomlText.split(/\r?\n/);
    const eol = cargoTomlText.includes('\r\n') ? '\r\n' : '\n';
    let inPackage = false;
    let replaced = false;

    for (let i = 0; i < lines.length; i++) {
        const trimmed = lines[i].trim();
        if (trimmed.startsWith('[')) {
            inPackage = trimmed === '[package]';
            continue;
        }
        if (inPackage && /^version\s*=\s*"[^"]+"/.test(trimmed)) {
            lines[i] = lines[i].replace(/^(\s*version\s*=\s*")[^"]+(")/, `$1${baseVersion}$2`);
            replaced = true;
            break;
        }
    }
    if (!replaced)
        throw new Error('Could not find a [package] version field in app/desktop/Cargo.toml.');
    return lines.join(eol);
}
