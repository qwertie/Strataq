# CI and releases

Everything for Strataq's Continuous Integration (CI) builds and GitHub releases lives in this 
folder (`ci/`), except the thin workflow entrypoints GitHub requires in `.github/workflows/`:

- **`config.json`** — single source of truth for release build settings (CUDA and HIP architectures, CUDA version and
  Windows sub-packages, Linux CUDA image, ccache limits). It does **not** hardcode a repository name: `release.ts`
  detects `<owner>/<repo>` from `git remote get-url origin` so forks work without edits.
- **`release.ts`** (`Release.cmd` on Windows, `./release.sh` on Linux/macOS) — interactive helper for warming CI caches
  on `main`, creating a release, optionally building the local Windows AMD (`hip`) package, and confirming before
  publishing.
- **`release-lib.ts`** — pure helper functions used by `release.ts` (covered by `app/tests/ci-release.test.ts`).
- **`scripts/`** — CI build, installer, config, and cache-pruning scripts called by `.github/workflows/release.yml`.
- **`installer-packaging/`** — engine and desktop installer packaging scripts, manifests, Tauri config, and detailed
  packaging documentation ([installer-packaging/README.md](installer-packaging/README.md)).

## Quick start

Prerequisite: you need Node.js 24, `git`, and the GitHub CLI (`gh auth login`).

For interactive menu, run ci/Release.cmd or ci/release.sh, which run `ci/release.ts` with Node.js.

```sh
# To jump straight to one mode (ci\Release.cmd takes the same arguments)
./ci/release.sh warm
./ci/release.sh release
./ci/release.sh status

# To override the target GitHub repo (default: detected from git remote "origin")
./ci/release.sh --repo my-user/Strataq
```

## How this layout speeds up CI builds

1. **Releases run on `main`'s cache scope.** GitHub Actions only lets a run read caches from its own tag/branch or the
   default branch (`main`). Previously, pushing a `v*` tag started every new release cold (79–102 minutes per engine
   job in `v0.2.60-rc4`). Now `release.yml` is dispatched on `--ref main` while checking out the release tag: it
   **reuses** `main`'s warm caches and **saves** updated caches back to `main` for the next release.
2. **Picture reader (`strata-vision`) has its own binary cache.** In cold `v0.2.60-rc4`, `strata-vision` took
   40–48 minutes per platform (vs. 4–5 seconds when cached in `v0.2.60-rc5` on Linux). Caching the built binary
   separately (keyed on `llama.cpp.commit`, `engine/tools/vision/**`, `ci/config.json`, and `rocm-wheels.json`) avoids
   rebuilding or evicting it when `engine/src/` changes.
3. **App-only releases skip engines cleanly.** `release.ts` checks `git diff` against the previous published release
   with engines and defaults to installers only (4–6 minutes uncached in `v0.2.60-rc4`–`rc5`) when only `app/` or docs
   changed.
4. **Windows CUDA installs only needed sub-packages** (`nvcc`, `crt`, `nvvm`, `cudart`, `cublas`, `cublas_dev`) instead
   of the full CUDA Toolkit (which took 8.4 minutes in `v0.2.60-rc4` and 13.6 minutes in `v0.2.60-rc5`; sub-package
   install time on CUDA 13.0.2 has not been measured yet).
5. **Installer jobs cache `npm` and Rust (`cargo`)** via `actions/setup-node` and `Swatinem/rust-cache` (cached time
   not yet measured), and superseded engine and vision compiler caches on `main` are pruned automatically (`--keep 1`)
   to stay under GitHub's 10 GiB repo cache limit.

Note that GitHub deletes caches unused for 7 days. Run `./ci/release.sh warm` on `main` before cutting a release (or
after a large engine change) to keep release runs short.
