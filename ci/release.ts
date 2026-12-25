/**
 *  Interactive CLI for Strataq's CI cache warming on main and GitHub releases.
 *
 *      ci/release.sh [warm | release | status] [--repo owner/repo]
 *
 *  Works with any fork by deriving `<owner>/<repo>` from `git remote get-url origin` (never hardcodes a repository).
 *  Always dispatches release.yml on `--ref main` (the default branch) so GitHub Actions reads and refreshes main's
 *  compiler caches across releases instead of starting cold on every tag.
 */
import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { createInterface, type Interface } from 'node:readline/promises';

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
} from './release-lib.ts';
import type { EngineManifest } from '../app/src/base/engines.ts';
import { TYPESCRIPT_NODE_FLAGS } from '../app/src/base/node-flags.ts';
import { ALL_CI_ENGINE_TARGETS, type CiConfig, loadCiConfig, selectEngineTargets } from './scripts/read-config.ts';

interface GhRelease {
    tagName: string;
    isDraft: boolean;
    isPrerelease: boolean;
    isLatest?: boolean;
    name?: string;
    assets?: { name: string }[];
    url?: string;
}

interface GhRun {
    databaseId: number;
    status: string;
    conclusion: string | null;
    displayTitle: string;
    url: string;
    createdAt: string;
    updatedAt: string;
}

interface GhJob {
    name: string;
    status: string;
    conclusion: string | null;
    startedAt?: string;
    completedAt?: string;
}

interface GhApiRelease {
    tag_name: string;
    draft: boolean;
    assets?: { name: string }[];
}

interface AssetReport {
    exists: boolean;
    isDraft: boolean;
    missing: string[];
}

const ROOT = path.resolve(import.meta.dirname, '..');
const PACKAGE_JSON = path.join(ROOT, 'app', 'package.json');
const CARGO_TOML = path.join(ROOT, 'app', 'desktop', 'Cargo.toml');
const REPO_PATTERN = /^[^/\s]+\/[^/\s]+$/;

async function main(): Promise<void> {
    const { action, repoOverride } = parseCliArgs(process.argv.slice(2));
    const config = loadCiConfig();
    const rl = createInterface({ input: process.stdin, output: process.stdout });

    try {
        ensureTool('git', ['--version'], 'Make sure git is installed and on PATH.');
        ensureTool('gh', ['auth', 'status'], 'Make sure the GitHub CLI (gh) is installed and signed in.');

        const repo = await resolveGithubRepo(rl, repoOverride);
        const branch = getCurrentBranch();
        const dirty = getWorkingTreeStatus();

        console.log('\n=== Strataq CI & Release Helper ===');
        console.log(`Repository:   ${repo}`);
        console.log(`Branch:       ${branch ?? '(detached HEAD)'} (${git(['rev-parse', '--short', 'HEAD'])})`);
        console.log(`Working tree: ${dirty.length ? `${dirty.length} uncommitted change(s)` : 'clean'}`);

        const chosen = action ?? await chooseAction(rl, config.defaultBranch);
        if (chosen === 'warm')
            await runWarmCacheFlow(rl, repo, config);
        else if (chosen === 'release')
            await runReleaseFlow(rl, repo, config);
        else if (chosen === 'status')
            await runReleaseStatusFlow(rl, repo, config);
    } finally {
        rl.close();
    }
}

async function runWarmCacheFlow(rl: Interface, repo: string, config: CiConfig): Promise<void> {
    console.log(`\nWarming CI caches on "${config.defaultBranch}" builds release targets without making a release.`);
    console.log(
        `Future release runs inherit these caches because GitHub Actions shares "${config.defaultBranch}"'s scope.\n`,
    );

    await maybeSyncDefaultBranch(rl, config.defaultBranch);

    const engines = await askYesNo(rl, 'Warm engine compiler + picture reader caches?', true);
    let targets = 'all';
    if (engines)
        targets = await askTargets(rl);
    const installers = await askYesNo(rl, 'Warm desktop installer caches (Rust + npm)?', true);

    if (!engines && !installers) {
        console.log('Nothing selected. Exiting.');
        return;
    }

    console.log('\nPlan:');
    console.log(`  Workflow:   release.yml on --ref ${config.defaultBranch} (${repo})`);
    console.log(`  Mode:       warm-cache (no GitHub Release created)`);
    console.log(`  Engines:    ${engines ? targets : 'no'}`);
    console.log(`  Installers: ${installers ? 'yes' : 'no'}`);

    if (!await askYesNo(rl, '\nStart this GitHub Actions run now?', true)) {
        console.log('Cancelled.');
        return;
    }

    const runId = await dispatchAndFindRun(repo, {
        repo,
        ref: config.defaultBranch,
        mode: 'warm-cache',
        engines,
        installers,
        targets,
    });
    if (runId && await askYesNo(rl, 'Watch progress in this terminal?', true))
        await watchWorkflowRun(repo, runId);
}

async function runReleaseFlow(rl: Interface, repo: string, config: CiConfig): Promise<void> {
    const branch = getCurrentBranch();
    const dirty = getWorkingTreeStatus();

    if (dirty.length) {
        console.log('\nWarning: you have uncommitted changes:');
        for (const line of dirty.slice(0, 10))
            console.log(`  ${line}`);
        if (!await askYesNo(rl, 'Continue anyway?', false))
            return;
    }

    if (branch !== config.defaultBranch) {
        const label = branch ?? 'a detached HEAD';
        console.log(`\nNote: you are on ${label}, not "${config.defaultBranch}".`);
        const unmerged = tryGit(['rev-list', '--count', `HEAD..${config.defaultBranch}`]);
        if (unmerged && Number(unmerged) > 0)
            console.log(`Warning: "${config.defaultBranch}" has ${unmerged} commit(s) not merged into HEAD.`);
        if (!await askYesNo(rl, `Continue releasing from ${label}?`, false))
            return;
    }

    const chosen = await chooseReleaseTag(rl, repo);
    if (!chosen)
        return;
    const { tag, release, oldTagCommit, moveTag } = chosen;

    // Detect whether engine sources changed since the engines were last built: from the commits the draft's own engines
    // were built from (as their manifests say, or else where the tag was), otherwise since the latest published release
    // that shipped engines.
    const builtFrom = release?.isDraft ? findEngineBuildCommits(repo, release, oldTagCommit) : null;
    let defaultBuildEngines = true;
    if (builtFrom) {
        if (builtFrom.assumed) {
            console.log(`\nThe draft's engine files don't say which commit they were built from; assuming ${
                oldTagCommit!.slice(0, 9)}, where the tag was.`);
        }
        const engineFiles = new Set<string>();
        let unknown = false;
        for (const commit of builtFrom.commits) {
            const files = listChangedFiles(commit, tag);
            unknown ||= files === null;
            findEngineFiles(files ?? []).forEach(file => engineFiles.add(file));
        }
        defaultBuildEngines = unknown || engineFiles.size > 0;
        const since = [...new Set(builtFrom.commits.map(commit => commit.slice(0, 9)))].join(', ');
        if (!defaultBuildEngines) {
            console.log(`\nSince ${since}, no engine files changed, and the draft already has all 8\n`
                + 'engine files => rebuilding installers (no engine package rebuild) probably suffices');
        } else if (unknown) {
            console.log(`\nCan't compare ${since} with ${tag} (not in this clone) => rebuilding the engines is `
                + 'recommended.');
        } else {
            console.log(`\nSince ${since}, ${engineFiles.size} engine or packaging file(s) changed => rebuilding the `
                + 'engines is recommended:');
            const shown = [...engineFiles];
            for (const file of shown.slice(0, 8))
                console.log(`  ${file}`);
            if (shown.length > 8)
                console.log(`  ... and ${shown.length - 8} more`);
        }
    } else {
        const lastEngineTag = findLastReleaseWithEngines(repo, tag);
        const changedFiles = lastEngineTag ? listChangedFiles(lastEngineTag, tag) : null;
        defaultBuildEngines = changedFiles ? findEngineFiles(changedFiles).length > 0 : true;
        if (lastEngineTag && changedFiles) {
            console.log(`\nChanges since ${lastEngineTag} (last release with engines): `
                + `${changedFiles.length} file(s).`);
            console.log(defaultBuildEngines
                ? 'Engine or packaging files changed -> recommending a FULL release (engines + installers).'
                : 'Only app/docs files changed -> recommending an APP-ONLY release (installers only).');
        }
    }

    const engines = await askYesNo(rl, 'Build engine packages?', defaultBuildEngines);
    let targets = 'all';
    if (engines)
        targets = await askTargets(rl);
    const installers = await askYesNo(rl, 'Build desktop installers (Windows + Linux)?', true);
    // The local build compiles this checkout, so it must be at the tag that CI builds
    const canBuildHipHere = engines && process.platform === 'win32';
    const tagAtHead = git(['rev-parse', `${tag}^{commit}`]) === git(['rev-parse', 'HEAD']);
    if (canBuildHipHere && !tagAtHead) {
        console.log(`\nNot offering the Windows AMD (hip) build on this PC: this checkout is not at ${tag}. To add it`
            + ` later, check out ${tag} and choose "Check or publish an existing draft release".`);
    }
    const buildLocalWinHip = canBuildHipHere && tagAtHead
        ? await askYesNo(rl, 'Also build and upload the Windows AMD (hip) package on this PC?', true)
        : false;

    console.log('\nRelease summary:');
    console.log(`  Repo:       ${repo}`);
    console.log(`  Tag:        ${tag} (workflow on --ref ${config.defaultBranch} to reuse CI caches)`);
    console.log(`  CI engines: ${engines ? targets : 'skipped (app-only)'}`);
    console.log(`  Installers: ${installers ? 'yes' : 'no'}`);
    console.log(`  Local HIP:  ${buildLocalWinHip ? 'yes (Windows AMD build on this PC)' : 'no'}`);
    console.log('  Visibility: draft first (you will be asked before publishing)');

    const pushPrompt = branch
        ? `\nPush "${branch}" and tag ${tag}, and start the release build?`
        : `\nPush tag ${tag} (detached HEAD) and start the release build?`;
    if (!await askYesNo(rl, pushPrompt, true)) {
        console.log('Cancelled before pushing.');
        return;
    }

    if (branch) {
        console.log(`\nPushing ${branch} and tag ${tag} to origin...`);
        runInherit('git', ['push', 'origin', branch]);
    } else {
        console.log(`\nPushing tag ${tag} to origin...`);
    }
    runInherit('git', moveTag ? ['push', '--force', 'origin', tag] : ['push', 'origin', tag]);

    if (buildLocalWinHip)
        ensureDraftRelease(repo, tag);

    const runId = await dispatchAndFindRun(repo, {
        repo,
        ref: config.defaultBranch,
        mode: 'release',
        tag,
        engines,
        installers,
        targets,
    });

    if (buildLocalWinHip)
        await buildAndUploadWindowsHip(repo, tag, config);

    if (runId && await askYesNo(rl, '\nWatch the GitHub Actions release run until it finishes?', true))
        await watchWorkflowRun(repo, runId);

    await reviewAndMaybePublishRelease(rl, repo, tag, engines);
}

/**
 *  Asks for the release version and settles its tag: creates it at HEAD, or, when it exists, reuses it, offers to move
 *  it to HEAD, or explains why it cannot. Returns null if the user cancels.
 */
async function chooseReleaseTag(rl: Interface, repo: string): Promise<{
    tag: string,
    release: GhRelease | null,
    /** Where the tag was before this run, if it existed. */
    oldTagCommit: string | null,
    moveTag: boolean,
} | null> {
    const pkgText = readFileSync(PACKAGE_JSON, 'utf8');
    const cargoText = readFileSync(CARGO_TOML, 'utf8');
    const currentPkgVersion = (JSON.parse(pkgText) as { version: string }).version;
    const latestTag = getLatestTag();
    let suggestions = suggestNextVersions(currentPkgVersion, latestTag ?? undefined);
    console.log(`\nCurrent app version: ${currentPkgVersion} (latest git tag: ${latestTag ?? 'none'})`);

    for (;;) {
        const version = await askVersion(rl, suggestions);
        const tag = formatTag(version);
        syncTagFromOrigin(tag);
        const release = viewRelease(repo, tag);
        const tagCommit = tryGit(['rev-parse', '-q', '--verify', `refs/tags/${tag}^{commit}`]);
        if (!tagCommit) {
            if (!await createTagAtHead(rl, tag, pkgText, cargoText))
                return null;
            return { tag, release, oldTagCommit: null, moveTag: false };
        }

        const head = git(['rev-parse', 'HEAD']);
        const [short, headShort] = [tagCommit.slice(0, 9), head.slice(0, 9)];
        const keepOldTag = { tag, release, oldTagCommit: tagCommit, moveTag: false };
        const plan = planExistingTag({
            atHead: tagCommit === head,
            isAncestorOfHead: tryGit(['merge-base', '--is-ancestor', tagCommit, head]) !== null,
            isPublished: release !== null && !release.isDraft,
        });
        if (plan === 'published') {
            console.log(`Release ${tag} is already published, so its tag stays at ${short}. Choose a new version.`);
            suggestions = suggestNextVersions(currentPkgVersion, tag);
            continue;
        }
        if (plan === 'reuse') {
            console.log(`Tag ${tag} already exists at HEAD (${short}).`);
            return await askYesNo(rl, `Reuse tag ${tag}?`, true) ? keepOldTag : null;
        }
        if (plan === 'diverged') {
            console.log(`\nThat's odd: tag ${tag} is at ${short}, but HEAD (${headShort}) does not descend from it.`);
            console.log('Was the tag made on another branch, or is this checkout on the wrong branch?');
            return await askYesNo(rl, `Build the old commit ${short} as it is?`, false) ? keepOldTag : null;
        }

        const newer = git(['rev-list', '--count', `${tagCommit}..${head}`]);
        console.log(`\nTag ${tag} is at ${short}; HEAD is ${headShort} (${newer} commit(s) newer).`);
        console.log(`Its release ${release ? 'is still a draft' : 'does not exist yet'}, so the tag can be moved.`);
        console.log(`  1) Move ${tag} to HEAD and build it (default)`);
        console.log(`  2) Build the old commit ${short} as it is`);
        console.log('  3) Cancel');
        const choice = await askChoiceIndex(rl, 'Choose', 3, 1);
        if (choice === 2)
            return null;
        if (choice === 0)
            git(['tag', '--force', tag, head]);
        return { ...keepOldTag, moveTag: choice === 0 };
    }
}

/** Updates version files if needed (committing them) and tags HEAD. Returns false if the user declines. */
async function createTagAtHead(rl: Interface, tag: string, pkgText: string, cargoText: string): Promise<boolean> {
    const base = parseVersion(tag)!.base;
    const updated = updateVersionFiles(pkgText, cargoText, tag.slice(1));
    if (updated.packageJson !== pkgText || updated.cargoToml !== cargoText) {
        console.log(`\nWill update app/package.json and app/desktop/Cargo.toml to version ${base}.`);
        if (!await askYesNo(rl, `Update version files, commit, and tag ${tag}?`, true))
            return false;
        writeFileSync(PACKAGE_JSON, updated.packageJson);
        writeFileSync(CARGO_TOML, updated.cargoToml);
        git(['add', 'app/package.json', 'app/desktop/Cargo.toml']);
        git(['commit', '-m', `Bump version to ${base} for ${tag}`, '--', 'app/package.json', 'app/desktop/Cargo.toml']);
    } else if (!await askYesNo(rl, `Version files are already ${base}. Create tag ${tag} at HEAD?`, true)) {
        return false;
    }
    git(['tag', tag]);
    return true;
}

async function runReleaseStatusFlow(rl: Interface, repo: string, config: CiConfig): Promise<void> {
    const releases = listRecentReleases(repo);
    if (!releases.length) {
        console.log('\nNo releases found on GitHub.');
        return;
    }

    console.log('\nRecent GitHub releases:');
    releases.forEach((rel, i) => {
        const state = rel.isDraft
            ? 'DRAFT'
            : rel.isPrerelease
                ? 'prerelease'
                : rel.isLatest
                    ? 'LATEST'
                    : 'published';
        console.log(`  ${i + 1}) ${rel.tagName.padEnd(18)} [${state}]`);
    });

    const choice = await askChoiceIndex(rl, 'Choose a release to inspect', releases.length, 1);
    const selected = releases[choice];
    const includeEngines = await askYesNo(
        rl,
        'Expect engine packages (8 files) as well as installers (3), 11 total?',
        true,
    );

    let report = printAssetReport(repo, selected.tagName, includeEngines);
    const missingWinHip = report.missing.some(a => a.includes('windows-hip'));
    if (missingWinHip && process.platform === 'win32') {
        const prompt = '\nWindows AMD (hip) package is missing. Build and upload it from this checkout now?';
        if (await askYesNo(rl, prompt, false)) {
            const headSha = tryGit(['rev-parse', 'HEAD']);
            const tagSha = tryGit(['rev-parse', `refs/tags/${selected.tagName}^{commit}`]);
            let proceed = true;
            if (!tagSha || headSha !== tagSha) {
                console.log(`\nWarning: HEAD (${headSha?.slice(0, 9) ?? 'unknown'}) does not match `
                    + `local tag ${selected.tagName} (${tagSha?.slice(0, 9) ?? 'not fetched'}).`);
                proceed = await askYesNo(rl, 'Build and upload from current HEAD anyway?', false);
            }
            if (proceed) {
                await buildAndUploadWindowsHip(repo, selected.tagName, config);
                report = printAssetReport(repo, selected.tagName, includeEngines);
            }
        }
    }

    await reviewAndMaybePublishRelease(rl, repo, selected.tagName, includeEngines, report);
}

async function reviewAndMaybePublishRelease(
    rl: Interface,
    repo: string,
    tag: string,
    includeEngines: boolean,
    precheckedReport?: AssetReport,
): Promise<void> {
    const report = precheckedReport ?? printAssetReport(repo, tag, includeEngines);
    if (!report.exists)
        return;
    if (report.missing.length) {
        console.log('\nSome expected files are still missing. Keeping the release unpublished is recommended.');
    } else {
        console.log('\nAll expected release files are attached.');
    }

    console.log('\nWhat would you like to do with this release?');
    console.log(report.isDraft
        ? '  1) Keep as draft (default - test before publishing)'
        : '  1) Leave as-is (already published)');
    console.log('  2) Publish as prerelease');
    console.log('  3) Publish as Latest release');

    const choice = await askChoiceIndex(rl, 'Choose', 3, 1);
    if (choice === 0) {
        console.log(report.isDraft ? `Release ${tag} remains a draft.` : `Release ${tag} left unchanged.`);
        return;
    }

    const prerelease = choice === 1;
    const generateNotes = await askYesNo(rl, 'Auto-generate GitHub release notes from commits?', true);
    const label = prerelease ? 'prerelease' : 'Latest release';
    if (!await askYesNo(rl, `Confirm: publish ${tag} as ${label} on ${repo}?`, false)) {
        console.log('Publish cancelled.');
        return;
    }

    const args = ['release', 'edit', tag, '-R', repo, '--draft=false', `--prerelease=${prerelease}`];
    if (!prerelease)
        args.push('--latest');
    if (generateNotes) {
        const notes = tryGh(['api', `repos/${repo}/releases/generate-notes`, '-f', `tag_name=${tag}`, '--jq', '.body']);
        if (notes)
            args.push('--notes', notes);
    }
    runInherit('gh', args);
    console.log(`\nPublished ${tag} (${label}).`);
}

async function buildAndUploadWindowsHip(repo: string, tag: string, config: CiConfig): Promise<void> {
    console.log('\n=== Local Windows AMD (hip) engine build ===');
    const rocmDir = path.join(ROOT, '.rocm-sdk');
    const rocmDevel = path.join(rocmDir, '_rocm_sdk_devel');
    if (!existsSync(rocmDevel)) {
        console.log('Downloading pinned ROCm SDK via ci/installer-packaging/get-rocm-sdk.ts...');
        runInherit(process.execPath,
            [...TYPESCRIPT_NODE_FLAGS, path.join(ROOT, 'ci', 'installer-packaging', 'get-rocm-sdk.ts'), rocmDir]);
    } else {
        console.log(`Reusing existing pinned ROCm SDK in ${rocmDir}.`);
    }

    const env: NodeJS.ProcessEnv = {
        ...process.env,
        ROCM_PATH: rocmDevel,
        STRATAQ_BACKEND: 'hip',
        STRATAQ_PORTABLE: 'ON',
        STRATAQ_HIP_ARCH: config.hipArchs,
        STRATAQ_SKIP_VISION: '',
    };
    console.log(`Building engines and picture readers for ${config.hipArchs}...`);
    runInherit('cmd', ['/c', 'Build-engine.cmd', 'strata-qwen4', 'strata-ds41', 'strata-nemochonk',
        'strata-glimmer'], { env });

    console.log('Packaging Windows AMD engines...');
    runInherit(process.execPath, [
        ...TYPESCRIPT_NODE_FLAGS,
        path.join(ROOT, 'ci', 'installer-packaging', 'package-engines.ts'),
        path.join(ROOT, 'engine', 'build', 'hip-release'),
        tag,
    ], { env });

    const outDir = path.join(ROOT, 'ci', 'installer-packaging', 'out');
    const zip = path.join(outDir, `strataq-engines-${tag}-windows-hip.zip`);
    const manifest = path.join(outDir, `strataq-engines-${tag}-windows-hip.json`);
    console.log(`Uploading Windows AMD archive and manifest to ${tag}...`);
    runInherit('gh', ['release', 'upload', tag, zip, manifest, '-R', repo, '--clobber']);
}

async function dispatchAndFindRun(
    repo: string,
    options: Parameters<typeof buildWorkflowDispatchArgs>[0],
): Promise<number | null> {
    const beforeIds = new Set(listWorkflowRuns(repo).map(r => r.databaseId));
    const args = buildWorkflowDispatchArgs(options);
    console.log(`\nRunning: gh ${args.join(' ')}`);
    runInherit('gh', args);

    console.log('Waiting for GitHub Actions to register the new run...');
    for (let attempt = 0; attempt < 15; attempt++) {
        await sleep(2000);
        const found = listWorkflowRuns(repo).find(r => !beforeIds.has(r.databaseId));
        if (found) {
            console.log(`Started workflow run #${found.databaseId}: ${found.url}`);
            return found.databaseId;
        }
    }
    console.log('Dispatched successfully, but could not automatically find the new run ID yet.');
    return null;
}

async function watchWorkflowRun(repo: string, runId: number): Promise<void> {
    console.log('\nWatching run (press Ctrl+C anytime to stop watching; GitHub Actions keeps running)...');
    const result = spawnSync('gh', ['run', 'watch', String(runId), '-R', repo, '--interval', '15', '--exit-status'], {
        cwd: ROOT,
        stdio: 'inherit',
    });
    if (result.status !== 0)
        console.log(`\nRun #${runId} exited with non-zero status (or watch was interrupted).`);

    printRunSummary(repo, runId);
}

function printRunSummary(repo: string, runId: number): void {
    const raw = tryGh(['run', 'view', String(runId), '-R', repo, '--json', 'jobs,conclusion,url']);
    if (!raw)
        return;
    const data = JSON.parse(raw) as { conclusion: string | null; url: string; jobs: GhJob[] };
    console.log(`\nRun summary (${data.conclusion ?? 'in progress'}): ${data.url}`);
    for (const job of data.jobs) {
        const secs = job.startedAt && job.completedAt
            ? (Date.parse(job.completedAt) - Date.parse(job.startedAt)) / 1000
            : null;
        const duration = secs !== null ? formatDuration(secs) : 'running';
        console.log(`  - ${job.name.padEnd(28)} ${(job.conclusion ?? job.status).padEnd(12)} ${duration}`);
    }
    const log = tryGh(['run', 'view', String(runId), '-R', repo, '--log']);
    if (!log)
        return;
    const perJob = new Map<string, string[]>();
    for (const line of log.split(/\r?\n/)) {
        const tab = line.indexOf('\t');
        if (tab > 0) {
            const jobName = line.slice(0, tab);
            const bucket = perJob.get(jobName) ?? [];
            bucket.push(line);
            perJob.set(jobName, bucket);
        }
    }
    for (const [jobName, lines] of perJob) {
        const cacheLine = parseCcacheSummary(lines.join('\n'));
        if (cacheLine)
            console.log(`  ccache (${jobName}): ${cacheLine}`);
    }
}

function printAssetReport(repo: string, tag: string, includeEngines: boolean): AssetReport {
    const rel = viewRelease(repo, tag);
    if (!rel) {
        console.log(`\nRelease ${tag} does not exist yet on ${repo}.`);
        return { exists: false, isDraft: false, missing: getExpectedAssets(tag, includeEngines) };
    }
    const present = (rel.assets ?? []).map(a => a.name);
    const expected = getExpectedAssets(tag, includeEngines);
    const missing = findMissingAssets(tag, includeEngines, present);
    const state = rel.isDraft ? 'DRAFT' : rel.isPrerelease ? 'prerelease' : 'published';

    console.log(`\nRelease ${rel.tagName} (${state}): ${rel.url ?? ''}`);
    for (const asset of expected) {
        const mark = present.includes(asset) ? '[ok]     ' : '[MISSING]';
        console.log(`  ${mark} ${asset}`);
    }
    return { exists: true, isDraft: rel.isDraft, missing };
}

async function resolveGithubRepo(rl: Interface, repoOverride?: string): Promise<string> {
    if (repoOverride)
        return repoOverride;
    const originUrl = tryGit(['remote', 'get-url', 'origin']);
    const detected = originUrl ? parseGithubRepo(originUrl) : null;
    if (detected)
        return detected;
    const prompt = 'Could not detect a GitHub repo from git remote "origin". Enter owner/repo: ';
    const entered = (await rl.question(prompt)).trim();
    if (!REPO_PATTERN.test(entered))
        throw new Error(`Invalid GitHub repo "${entered}": expected owner/repo.`);
    return entered;
}

async function maybeSyncDefaultBranch(rl: Interface, defaultBranch: string): Promise<void> {
    const ahead = tryGit(['rev-list', '--count', `origin/${defaultBranch}..${defaultBranch}`]);
    if (ahead && Number(ahead) > 0) {
        console.log(`Local "${defaultBranch}" is ${ahead} commit(s) ahead of origin/${defaultBranch}.`);
        if (await askYesNo(rl, `Push "${defaultBranch}" to origin before warming the cache?`, true))
            runInherit('git', ['push', 'origin', defaultBranch]);
    }
}

async function chooseAction(rl: Interface, defaultBranch: string): Promise<'warm' | 'release' | 'status'> {
    console.log('\nWhat would you like to do?');
    console.log(`  1) Warm CI caches on "${defaultBranch}" (makes future releases fast, no release created)`);
    console.log('  2) Create and run a new Release');
    console.log('  3) Check or publish an existing draft release');
    const idx = await askChoiceIndex(rl, 'Choose', 3, 2);
    return (['warm', 'release', 'status'] as const)[idx];
}

async function askVersion(rl: Interface, suggestions: readonly string[]): Promise<string> {
    console.log('Choose a version number (or type your own, e.g. 0.3.0 or 0.3.0-rc1):');
    suggestions.forEach((v, i) => console.log(`  ${i + 1}) ${v}`));
    for (;;) {
        const answer = (await rl.question(`Version [1 = ${suggestions[0]}]: `)).trim();
        if (!answer)
            return suggestions[0];
        const num = Number(answer);
        if (Number.isInteger(num) && num >= 1 && num <= suggestions.length)
            return suggestions[num - 1];
        const parsed = parseVersion(answer);
        if (parsed)
            return parsed.full;
        console.log('Invalid version. Enter a number from the list or X.Y.Z / X.Y.Z-rcN.');
    }
}

async function askTargets(rl: Interface): Promise<string> {
    for (;;) {
        const raw = (await rl.question(
            `CI engine targets (${ALL_CI_ENGINE_TARGETS.join(',')}) [all]: `,
        )).trim();
        const candidate = raw || 'all';
        try {
            const selected = selectEngineTargets(candidate);
            return selected.length === ALL_CI_ENGINE_TARGETS.length ? 'all' : selected.join(',');
        } catch (err) {
            console.log(err instanceof Error ? err.message : String(err));
        }
    }
}

async function askYesNo(rl: Interface, prompt: string, defaultYes: boolean): Promise<boolean> {
    const hint = defaultYes ? '[Y/n]' : '[y/N]';
    for (;;) {
        const answer = (await rl.question(`${prompt} ${hint}: `)).trim().toLowerCase();
        if (!answer)
            return defaultYes;
        if (answer === 'y' || answer === 'yes')
            return true;
        if (answer === 'n' || answer === 'no')
            return false;
        console.log('Please answer y or n.');
    }
}

async function askChoiceIndex(rl: Interface, prompt: string, count: number, defaultOneBased: number): Promise<number> {
    for (;;) {
        const answer = (await rl.question(`${prompt} [${defaultOneBased}]: `)).trim();
        if (!answer)
            return defaultOneBased - 1;
        const num = Number(answer);
        if (Number.isInteger(num) && num >= 1 && num <= count)
            return num - 1;
        console.log(`Please enter a number between 1 and ${count}.`);
    }
}

function parseCliArgs(
    args: readonly string[],
): { action?: 'warm' | 'release' | 'status'; repoOverride?: string } {
    let action: 'warm' | 'release' | 'status' | undefined;
    let repoOverride: string | undefined;
    for (let i = 0; i < args.length; i++) {
        const arg = args[i];
        if (arg === '--repo') {
            const value = args[++i];
            if (!value || !REPO_PATTERN.test(value))
                throw new Error('Invalid or missing value after "--repo". Expected owner/repo.');
            repoOverride = value;
        } else if (arg === 'warm' || arg === 'release' || arg === 'status') {
            action = arg;
        } else if (arg === '-h' || arg === '--help') {
            console.log('Usage: ci/release.sh (or ci\\Release.cmd) [warm | release | status] [--repo owner/repo]');
            process.exit(0);
        } else {
            throw new Error(`Unknown argument "${arg}". Run with --help for usage.`);
        }
    }
    return { action, repoOverride };
}

/** Returns the commits the release's engine packages were built from, taking `assumedCommit` for a manifest that
 *  records none, or null unless all 8 files are attached and every package has a commit. */
function findEngineBuildCommits(repo: string, release: GhRelease, assumedCommit: string | null):
    { commits: string[], assumed: boolean } | null {
    const assets = (release.assets ?? []).map(a => a.name);
    if (!hasAllEngineAssets(release.tagName, assets))
        return null;
    const commits = [];
    let assumed = false;
    for (const name of assets.filter(n => n.startsWith('strataq-engines-') && n.endsWith('.json'))) {
        const raw = tryGh(['release', 'download', release.tagName, '-R', repo, '-p', name, '-O', '-']);
        const recorded = raw ? (JSON.parse(raw) as EngineManifest).commit : undefined;
        const commit = recorded ?? assumedCommit;
        if (!commit)
            return null;
        assumed ||= !recorded;
        commits.push(commit);
    }
    return { commits, assumed };
}

/** Returns the release, or null if GitHub has none for `tag`; throws if GitHub can't be asked, so that a failed lookup
 *  is never taken for a missing release (which would let the tag of a published release be moved). */
function viewRelease(repo: string, tag: string): GhRelease | null {
    const args = ['release', 'view', tag, '-R', repo, '--json', 'tagName,isDraft,isPrerelease,assets,url'];
    const res = spawnSync('gh', args, { cwd: ROOT, encoding: 'utf8' });
    if (res.status === 0)
        return JSON.parse(res.stdout) as GhRelease;
    if (/release not found/i.test(res.stderr ?? ''))
        return null;
    throw new Error(`Could not look up release ${tag} on ${repo}: ${(res.stderr || res.error?.message || '').trim()}`);
}

/** Makes the local tag match origin's, so a tag moved or made elsewhere is not judged by a stale copy. */
function syncTagFromOrigin(tag: string): void {
    const before = tryGit(['rev-parse', '-q', '--verify', `refs/tags/${tag}`]);
    tryGit(['fetch', '-q', 'origin', `+refs/tags/${tag}:refs/tags/${tag}`]);
    const after = tryGit(['rev-parse', '-q', '--verify', `refs/tags/${tag}`]);
    if (before && after && before !== after)
        console.log(`Local tag ${tag} was at ${before.slice(0, 9)}; updated it to origin's ${after.slice(0, 9)}.`);
}

function ensureDraftRelease(repo: string, tag: string): void {
    const existing = tryGh(['release', 'view', tag, '-R', repo]);
    if (!existing)
        runInherit('gh', ['release', 'create', tag, '-R', repo, '--draft', '--title', tag, '--notes', '']);
}

function findLastReleaseWithEngines(repo: string, excludeTag?: string): string | null {
    const raw = tryGh(['api', `repos/${repo}/releases?per_page=20`]);
    if (!raw)
        return null;
    const releases = JSON.parse(raw) as GhApiRelease[];
    for (const rel of releases) {
        if (rel.draft || rel.tag_name === excludeTag)
            continue;
        const assets = rel.assets ?? [];
        if (assets.some(a => a.name.startsWith('strataq-engines-')))
            return rel.tag_name;
    }
    return null;
}

function listRecentReleases(repo: string): GhRelease[] {
    const raw = tryGh(['release', 'list', '-R', repo, '--limit', '10',
        '--json', 'tagName,isDraft,isPrerelease,isLatest,name']);
    return raw ? JSON.parse(raw) as GhRelease[] : [];
}

function listWorkflowRuns(repo: string): GhRun[] {
    const raw = tryGh(['run', 'list', '-w', 'release.yml', '-R', repo, '--limit', '10',
        '--json', 'databaseId,status,conclusion,displayTitle,url,createdAt,updatedAt']);
    return raw ? JSON.parse(raw) as GhRun[] : [];
}

function listChangedFiles(fromTag: string, toRef: string): string[] | null {
    const out = tryGit(['diff', '--name-only', `${fromTag}..${toRef}`]);
    if (out === null)
        return null;
    return out ? out.split(/\r?\n/).filter(Boolean) : [];
}

function getCurrentBranch(): string | null {
    return tryGit(['symbolic-ref', '--short', 'HEAD']);
}

function getWorkingTreeStatus(): string[] {
    const out = git(['status', '--porcelain']);
    return out ? out.split(/\r?\n/).filter(Boolean) : [];
}

function getLatestTag(): string | null {
    return tryGit(['describe', '--tags', '--abbrev=0']);
}

function ensureTool(command: string, args: string[], hint: string): void {
    const res = spawnSync(command, args, { cwd: ROOT, stdio: 'ignore' });
    if (res.status !== 0)
        throw new Error(`Required tool check failed: "${command} ${args.join(' ')}". ${hint}`);
}

function git(args: string[]): string {
    return execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' }).trim();
}

function tryGit(args: string[]): string | null {
    return tryCommand('git', args);
}

function tryGh(args: string[]): string | null {
    return tryCommand('gh', args);
}

function tryCommand(command: string, args: string[]): string | null {
    try {
        return execFileSync(command, args, { cwd: ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
    } catch {
        return null;
    }
}

function runInherit(command: string, args: string[], options?: { env?: NodeJS.ProcessEnv }): void {
    execFileSync(command, args, { cwd: ROOT, stdio: 'inherit', env: options?.env });
}

function sleep(ms: number): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, ms));
}

await main();
