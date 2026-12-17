/**
 *  Reads ci/config.json and computes GitHub Actions step outputs ($GITHUB_OUTPUT) for .github/workflows/release.yml,
 *  so release.yml and ci/release.ts share one source of truth for architectures, toolkits, ccache and target selection.
 */
import { appendFileSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/** An engine build the release workflow can make. The values appear in workflow inputs and asset names. */
export enum EngineTarget {
    LinuxCuda = 'linux-cuda',
    LinuxHip = 'linux-hip',
    WindowsCuda = 'windows-cuda',
}

export const ALL_CI_ENGINE_TARGETS: readonly EngineTarget[] = Object.values(EngineTarget);

export interface CiConfig {
    defaultBranch: string;
    cudaVersion: string;
    cudaLinuxImage: string;
    cudaWindowsSubPackages: string[];
    cudaArchs: string;
    hipArchs: string;
    ccacheMaxSize: string;
    ccacheSloppiness: string;
    ccacheWindows: {
        version: string;
        url: string;
        sha256: string;
    };
}

export interface LinuxMatrixEntry {
    backend: 'cuda' | 'hip';
    image: string;
}

/** Computes the `$GITHUB_OUTPUT` key-value map for `.github/workflows/release.yml` from workflow env inputs. */
export function buildWorkflowOutputs(
    env: Readonly<Record<string, string | undefined>>,
    config: CiConfig,
): Record<string, string> {
    const mode = (env.INPUT_MODE || 'release').trim();
    if (mode !== 'release' && mode !== 'warm-cache')
        throw new Error(`Unknown mode "${mode}". Expected "release" or "warm-cache".`);
    const tag = (env.INPUT_TAG || '').trim();
    if (mode === 'release' && !tag)
        throw new Error('Input "tag" is required when mode is "release".');

    const engines = (env.INPUT_ENGINES || 'true') === 'true';
    const targets = engines ? selectEngineTargets(env.INPUT_TARGETS || 'all') : [];
    const linuxMatrix = getLinuxEngineMatrix(targets, config);
    const checkoutRef = mode === 'release' ? tag : (env.GITHUB_REF_NAME || config.defaultBranch);

    return {
        default_branch: config.defaultBranch,
        checkout_ref: checkoutRef,
        cuda_version: config.cudaVersion,
        cuda_linux_image: config.cudaLinuxImage,
        cuda_win_subpackages: JSON.stringify(config.cudaWindowsSubPackages),
        cuda_archs: config.cudaArchs,
        hip_archs: config.hipArchs,
        ccache_maxsize: config.ccacheMaxSize,
        ccache_sloppiness: config.ccacheSloppiness,
        ccache_win_version: config.ccacheWindows.version,
        ccache_win_url: config.ccacheWindows.url,
        ccache_win_sha256: config.ccacheWindows.sha256,
        linux_matrix: JSON.stringify(linuxMatrix),
        has_linux_engines: String(linuxMatrix.length > 0),
        has_windows_cuda: String(targets.includes(EngineTarget.WindowsCuda)),
    };
}

/** Reads and parses ci/config.json. */
export function loadCiConfig(): CiConfig {
    return JSON.parse(readFileSync(path.resolve(import.meta.dirname, '..', 'config.json'), 'utf8')) as CiConfig;
}

/** Parses a comma-separated target list (or 'all') into CI engine targets. Throws on unknown targets. */
export function selectEngineTargets(targetsInput: string): EngineTarget[] {
    const trimmed = targetsInput.trim().toLowerCase();
    if (!trimmed || trimmed === 'all')
        return [...ALL_CI_ENGINE_TARGETS];
    const parts = [...new Set(trimmed.split(',').map(p => p.trim()).filter(Boolean))];
    const targets = parts.map(p => ALL_CI_ENGINE_TARGETS.find(t => t === p));
    const invalid = parts.filter((_, i) => !targets[i]);
    if (invalid.length)
        throw new Error(`Unknown engine target(s): ${invalid.join(', ')}. `
            + `Expected "all" or a comma-separated list of: ${ALL_CI_ENGINE_TARGETS.join(', ')}`);
    return targets.filter(t => t !== undefined);
}

/** Builds the Linux engine matrix entries for the selected targets. */
export function getLinuxEngineMatrix(targets: readonly EngineTarget[], config: CiConfig): LinuxMatrixEntry[] {
    const entries: LinuxMatrixEntry[] = [];
    if (targets.includes(EngineTarget.LinuxCuda))
        entries.push({ backend: 'cuda', image: config.cudaLinuxImage });
    if (targets.includes(EngineTarget.LinuxHip))
        entries.push({ backend: 'hip', image: 'ubuntu:24.04' });
    return entries;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
    const outputs = buildWorkflowOutputs(process.env, loadCiConfig());
    const outFile = process.env.GITHUB_OUTPUT;
    const lines = Object.entries(outputs).map(([k, v]) => `${k}=${v}`).join('\n') + '\n';
    if (outFile)
        appendFileSync(outFile, lines);
    else
        process.stdout.write(lines);
}
