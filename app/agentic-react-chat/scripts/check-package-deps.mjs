import { createRequire } from 'node:module';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { builtinModules } from 'node:module';
import { join, resolve } from 'node:path';

const packageDir = process.argv[2] ?? defaultPackageDir();
const pkg = JSON.parse(readFileSync(join(packageDir, 'package.json'), 'utf8'));
const declared = new Set([
    ...Object.keys(pkg.dependencies ?? {}),
    ...Object.keys(pkg.peerDependencies ?? {}),
    ...Object.keys(pkg.optionalDependencies ?? {}),
]);
const builtins = new Set(builtinModules);
const require_ = createRequire(join(resolve(packageDir), 'package.json'));

function defaultPackageDir() {
    const name = JSON.parse(readFileSync('package.json', 'utf8')).name.replace(/-test$/, '');
    return join('node_modules', name);
}

function* walk(dir) {
    for (const entry of readdirSync(dir)) {
        const path = join(dir, entry);
        if (entry === 'node_modules')
            continue;
        if (statSync(path).isDirectory())
            yield* walk(path);
        else if (/\.(m?js|d\.ts)$/.test(entry))
            yield path;
    }
}

const importRe = /(?:\bfrom|\bimport|\brequire)\s*\(?\s*['"]([^'"]+)['"]/g;

function packageNameOf(specifier) {
    const parts = specifier.split('/');
    return specifier.startsWith('@') ? parts.slice(0, 2).join('/') : parts[0];
}

const problems = [];
const seen = new Map();
for (const file of walk(packageDir)) {
    for (const [, specifier] of readFileSync(file, 'utf8').matchAll(importRe)) {
        if (specifier.startsWith('.') || specifier.startsWith('#'))
            continue;
        if (specifier.startsWith('node:') || builtins.has(specifier))
            continue;
        const name = packageNameOf(specifier);
        if (name === pkg.name)
            continue;
        if (!seen.has(name))
            seen.set(name, file);
        if (!declared.has(name))
            problems.push(`${file} imports "${specifier}", which ${pkg.name}'s package.json declares `
                + 'in neither dependencies nor peerDependencies');
    }
}

for (const [name, file] of seen) {
    if (!declared.has(name))
        continue;
    try {
        require_.resolve(join(name, 'package.json'));
    } catch {
        try {
            require_.resolve(name);
        } catch {
            problems.push(`${file} imports "${name}", which is declared but does not resolve from `
                + `${packageDir} -- check the version range`);
        }
    }
}

const imported = [...seen.keys()].sort();
console.log(`check-package-deps: ${pkg.name}@${pkg.version} imports ${imported.length} package(s): `
    + (imported.join(', ') || '(none)'));
if (problems.length) {
    for (const problem of problems)
        console.error(`check-package-deps: ERROR ${problem}`);
    process.exit(1);
}
