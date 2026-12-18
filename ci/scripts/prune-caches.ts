/**
 *  Deletes superseded GitHub Actions caches for a given key prefix on the current ref, keeping only the newest
 *  `keep` entries (default 1). Keeps the repo well under GitHub's 10 GiB cache cap so warm caches are never evicted.
 *
 *      node --experimental-transform-types --disable-warning=ExperimentalWarning \
 *          ci/scripts/prune-caches.ts <key-prefix> [--keep N]
 */
import { execFileSync } from 'node:child_process';

interface GhCache {
    id: number;
    key: string;
    ref: string;
    createdAt: string;
}

const args = process.argv.slice(2);
const prefix = args[0];
const keepIndex = args.indexOf('--keep');
const keep = keepIndex >= 0 ? Number(args[keepIndex + 1]) : 1;
const repo = process.env.GITHUB_REPOSITORY;
const ref = process.env.GITHUB_REF;

if (!prefix || !repo || !ref || !Number.isInteger(keep) || keep < 1) {
    console.error(
        'Usage: prune-caches.ts <key-prefix> [--keep N] (needs GITHUB_REPOSITORY and GITHUB_REF)',
    );
    process.exit(1);
}

const raw = execFileSync('gh', ['cache', 'list', '-R', repo, '--key', prefix, '--ref', ref, '--limit', '100',
    '--json', 'id,key,ref,createdAt'], { encoding: 'utf8' });
const caches = (JSON.parse(raw) as GhCache[])
    .filter(c => c.key.startsWith(prefix))
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt));

const toDelete = caches.slice(keep);
for (const cache of toDelete) {
    console.log(`Pruning old cache ${cache.id} (${cache.key})`);
    execFileSync('gh', ['cache', 'delete', String(cache.id), '-R', repo], { stdio: 'inherit' });
}
if (!toDelete.length)
    console.log(`No old caches to prune for ${prefix} on ${ref} (${caches.length} present).`);
