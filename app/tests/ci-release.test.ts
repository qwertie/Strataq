import { describe, expect, it } from 'vitest';

import {
    buildWorkflowDispatchArgs,
    findEngineFiles,
    findMissingAssets,
    formatDuration,
    formatTag,
    getExpectedAssets,
    hasAllEngineAssets,
    parseCcacheSummary,
    parseGithubRepo,
    parseVersion,
    planExistingTag,
    suggestNextVersions,
    updateVersionFiles,
} from '../../ci/release-lib.ts';
import {
    buildWorkflowOutputs,
    EngineTarget,
    getLinuxEngineMatrix,
    loadCiConfig,
    selectEngineTargets,
} from '../../ci/scripts/read-config.ts';

describe('parseGithubRepo', () => {
    it('parses HTTPS and SSH GitHub URLs for any owner or fork', () => {
        expect(parseGithubRepo('https://github.com/qwertie/Strataq.git')).toBe('qwertie/Strataq');
        expect(parseGithubRepo('https://github.com/someone-else/my.fork')).toBe('someone-else/my.fork');
        expect(parseGithubRepo('git@github.com:some_org/Strataq.git')).toBe('some_org/Strataq');
        expect(parseGithubRepo('ssh://git@github.com/fork-user/Strataq.git')).toBe('fork-user/Strataq');
        expect(parseGithubRepo('https://github.com/fork-user/Strataq/')).toBe('fork-user/Strataq');
    });

    it('returns null for non-GitHub remotes', () => {
        expect(parseGithubRepo('C:/AI-models/git-serve/Strataq.git')).toBeNull();
        expect(parseGithubRepo('nixos-strataq:/srv/t3-git/Strataq.git')).toBeNull();
        expect(parseGithubRepo('https://gitlab.com/user/Strataq.git')).toBeNull();
    });
});

describe('version parsing and suggestions', () => {
    it('parses valid versions with or without a v prefix and optional prerelease', () => {
        expect(parseVersion('v0.2.60-rc5')).toEqual({
            major: 0, minor: 2, patch: 60, prerelease: 'rc5', base: '0.2.60', full: '0.2.60-rc5',
        });
        expect(parseVersion('0.3.0')).toEqual({
            major: 0, minor: 3, patch: 0, prerelease: undefined, base: '0.3.0', full: '0.3.0',
        });
        expect(formatTag('0.3.0')).toBe('v0.3.0');
        expect(formatTag('v0.3.0-rc1')).toBe('v0.3.0-rc1');
        expect(formatTag('V0.3.0')).toBe('v0.3.0');
    });

    it('rejects malformed versions', () => {
        expect(parseVersion('')).toBeNull();
        expect(parseVersion('0.3')).toBeNull();
        expect(parseVersion('v0.3.0 bad')).toBeNull();
    });

    it('suggests next RC, stable, and minor versions from an RC tag', () => {
        expect(suggestNextVersions('0.3.0', 'v0.2.60-rc5')).toEqual([
            '0.3.0-rc1',
            '0.3.0',
            '0.2.60-rc6',
        ]);
        expect(suggestNextVersions('0.2.60', 'v0.2.60-rc5')).toEqual([
            '0.2.60-rc6',
            '0.2.60',
            '0.3.0',
        ]);
    });

    it('suggests next patch, patch RC, and minor versions from a stable tag', () => {
        expect(suggestNextVersions('0.3.0', 'v0.3.0')).toEqual([
            '0.3.1',
            '0.3.1-rc1',
            '0.4.0',
        ]);
    });
});

describe('updateVersionFiles', () => {
    it('updates app/package.json and [package] version in Cargo.toml using the base semver', () => {
        const pkg = '{\n  "name": "strataq-app",\n  "version": "0.2.60",\n  "private": true\n}\n';
        const cargo = '[package]\nname = "strataq-desktop"\nversion = "0.2.60"\nedition = "2021"\n\n'
            + '[dependencies]\ntauri = { version = "2", features = [] }\n';

        const updated = updateVersionFiles(pkg, cargo, '0.3.0-rc1');
        expect(updated.packageJson).toContain('"version": "0.3.0"');
        expect(updated.cargoToml).toContain('name = "strataq-desktop"\nversion = "0.3.0"\n');
        expect(updated.cargoToml).toContain('tauri = { version = "2", features = [] }');
    });

    it('handles indented Cargo.toml fields and non-standard package.json spacing', () => {
        const pkg = '{"name":"strataq-app","version":"0.3.0"}\n';
        const cargo = '[package]\n  name = "strataq-desktop"\n  version = "0.2.60"\n';

        const updated = updateVersionFiles(pkg, cargo, '0.3.0');
        expect(updated.packageJson).toBe('{"name":"strataq-app","version":"0.3.0"}\n');
        expect(updated.cargoToml).toBe('[package]\n  name = "strataq-desktop"\n  version = "0.3.0"\n');
    });

    it('throws if the version string is invalid', () => {
        expect(() => updateVersionFiles('{}', '[package]\n', 'not-a-version')).toThrow(/Invalid version/);
    });
});

describe('findEngineFiles', () => {
    it('finds none when only app or docs changed', () => {
        expect(findEngineFiles(['app/src/ui/App.tsx', 'README.md', 'ci/release.ts'])).toEqual([]);
    });

    it('skips engine tests, which the packages leave out', () => {
        expect(findEngineFiles(['engine/tests/platform/library_paths_test.cpp'])).toEqual([]);
    });

    it('finds engine sources, build scripts and GPU packaging config', () => {
        expect(findEngineFiles(['app/src/ui/App.tsx', 'engine/src/common/serve/paged_engine.cpp', 'Build-engine.cmd',
            'ci/installer-packaging/rocm-wheels.json', 'ci/config.json'])).toEqual([
            'engine/src/common/serve/paged_engine.cpp', 'Build-engine.cmd', 'ci/installer-packaging/rocm-wheels.json',
            'ci/config.json',
        ]);
    });
});

describe('expected release assets', () => {
    it('lists 3 installers for app-only releases and 11 files for full releases', () => {
        const appOnly = getExpectedAssets('v0.3.0-rc1', false);
        expect(appOnly).toEqual([
            'Strataq-0.3.0-rc1-windows-x64-setup.exe',
            'Strataq-0.3.0-rc1-linux-amd64.deb',
            'Strataq-0.3.0-rc1-linux-x86_64.AppImage',
        ]);

        const full = getExpectedAssets('v0.3.0-rc1', true);
        expect(full).toHaveLength(11);
        expect(full).toContain('strataq-engines-v0.3.0-rc1-windows-hip.zip');
        expect(full).toContain('strataq-engines-v0.3.0-rc1-windows-hip.json');
        expect(full).toContain('strataq-engines-v0.3.0-rc1-linux-cuda.tar.gz');
        expect(full).toContain('strataq-engines-v0.3.0-rc1-windows-cuda.zip');
    });

    it('reports missing assets accurately', () => {
        const present = [
            'Strataq-0.3.0-windows-x64-setup.exe',
            'Strataq-0.3.0-linux-amd64.deb',
        ];
        expect(findMissingAssets('v0.3.0', false, present)).toEqual([
            'Strataq-0.3.0-linux-x86_64.AppImage',
        ]);
    });
});

describe('planExistingTag', () => {
    it('reuses a tag that is already at HEAD, even on a published release', () => {
        expect(planExistingTag({ atHead: true, isAncestorOfHead: true, isPublished: true })).toBe('reuse');
    });

    it('offers to move an older tag whose release is still a draft or missing', () => {
        expect(planExistingTag({ atHead: false, isAncestorOfHead: true, isPublished: false })).toBe('offer-move');
    });

    it('refuses to move the tag of a published release', () => {
        expect(planExistingTag({ atHead: false, isAncestorOfHead: true, isPublished: true })).toBe('published');
    });

    it('reports a tag that HEAD does not descend from', () => {
        expect(planExistingTag({ atHead: false, isAncestorOfHead: false, isPublished: false })).toBe('diverged');
    });
});

describe('hasAllEngineAssets', () => {
    const engineFiles = getExpectedAssets('v0.3.0-rc1', true).filter(name => name.startsWith('strataq-engines-'));

    it('is true when all 8 engine files are attached, with or without installers', () => {
        expect(engineFiles).toHaveLength(8);
        expect(hasAllEngineAssets('v0.3.0-rc1', engineFiles)).toBe(true);
    });

    it('is false when any engine file is missing', () => {
        expect(hasAllEngineAssets('v0.3.0-rc1', engineFiles.slice(1))).toBe(false);
        expect(hasAllEngineAssets('v0.3.0-rc1', getExpectedAssets('v0.3.0-rc1', false))).toBe(false);
    });
});

describe('buildWorkflowDispatchArgs', () => {
    it('builds warm-cache dispatch args targeting the default branch', () => {
        expect(buildWorkflowDispatchArgs({
            repo: 'fork-user/Strataq',
            ref: 'main',
            mode: 'warm-cache',
            engines: true,
            installers: false,
            targets: 'linux-cuda,windows-cuda',
        })).toEqual([
            'workflow', 'run', 'release.yml',
            '--ref', 'main',
            '-R', 'fork-user/Strataq',
            '-f', 'mode=warm-cache',
            '-f', 'engines=true',
            '-f', 'installers=false',
            '-f', 'targets=linux-cuda,windows-cuda',
        ]);
    });

    it('builds release dispatch args with tag on main ref', () => {
        expect(buildWorkflowDispatchArgs({
            repo: 'qwertie/Strataq',
            ref: 'main',
            mode: 'release',
            tag: 'v0.3.0',
            engines: false,
            installers: true,
        })).toEqual([
            'workflow', 'run', 'release.yml',
            '--ref', 'main',
            '-R', 'qwertie/Strataq',
            '-f', 'mode=release',
            '-f', 'tag=v0.3.0',
            '-f', 'engines=false',
            '-f', 'installers=true',
            '-f', 'targets=all',
        ]);
    });
});

describe('read-config helpers', () => {
    it('loads ci/config.json and filters Linux engine matrix entries', () => {
        const config = loadCiConfig();
        expect(config.defaultBranch).toBe('main');
        expect(selectEngineTargets('all')).toEqual(['linux-cuda', 'linux-hip', 'windows-cuda']);
        expect(selectEngineTargets('linux-hip, windows-cuda')).toEqual(['linux-hip', 'windows-cuda']);
        expect(() => selectEngineTargets('macos-metal')).toThrow(/Unknown engine target/);
        expect(getLinuxEngineMatrix([EngineTarget.LinuxCuda, EngineTarget.WindowsCuda], config)).toEqual([
            { backend: 'cuda', image: config.cudaLinuxImage },
        ]);
    });
    it('computes workflow outputs and validates mode and tag inputs', () => {
        const config = loadCiConfig();
        const warm = buildWorkflowOutputs({
            INPUT_MODE: 'warm-cache',
            INPUT_TAG: 'v0.9.9',
            INPUT_ENGINES: 'true',
            INPUT_TARGETS: 'windows-cuda',
            GITHUB_REF_NAME: 'main',
        }, config);
        expect(warm.checkout_ref).toBe('main');
        expect(warm.has_linux_engines).toBe('false');
        expect(warm.has_windows_cuda).toBe('true');

        const rel = buildWorkflowOutputs({
            INPUT_MODE: 'release',
            INPUT_TAG: '  v0.3.0  ',
            INPUT_ENGINES: 'false',
            INPUT_TARGETS: 'all',
        }, config);
        expect(rel.checkout_ref).toBe('v0.3.0');
        expect(rel.has_linux_engines).toBe('false');
        expect(rel.has_windows_cuda).toBe('false');

        expect(() => buildWorkflowOutputs({ INPUT_MODE: 'release', INPUT_TAG: '' }, config))
            .toThrow(/Input "tag" is required/);
        expect(() => buildWorkflowOutputs({ INPUT_MODE: 'bogus', INPUT_TAG: 'v0.3.0' }, config))
            .toThrow(/Unknown mode/);
    });
});

describe('formatting helpers', () => {
    it('formats durations cleanly and parses ccache stats', () => {
        expect(formatDuration(45)).toBe('45s');
        expect(formatDuration(125)).toBe('2m 05s');
        expect(formatDuration(3725)).toBe('1h 02m');

        const log = [
            'Cacheable calls:   990 / 990 (100.0%)',
            '  Hits:            445 / 990 (44.95%)',
            '  Misses:          545 / 990 (55.05%)',
            'Cacheable calls:   100 / 100 (100.0%)',
            '  Hits:             95 / 100 (95.00%)',
        ].join('\n');
        expect(parseCcacheSummary(log)).toBe('95/100 hits (95.00%)');
        expect(parseCcacheSummary('nothing here')).toBeNull();
    });
});
