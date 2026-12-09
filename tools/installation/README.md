# Making a release

A release of Strataq offers two kinds of downloads on its GitHub release page:

- **Installers** of the desktop window with the server and the page: `Strataq-<version>-windows-x64-setup.exe`
  (Windows; it installs for the current user only, in `%LOCALAPPDATA%\Programs\Strataq`, with a Start-menu entry),
  `Strataq-<version>-linux-amd64.deb` and `Strataq-<version>-linux-x86_64.AppImage` (Linux). `<version>` is the tag
  without its `v` (`0.2.60-rc3`). The release workflow renames Tauri's files (`Strataq_0.2.60_x64-setup.exe`) so
  that they sort before the engine packages: the release page lists only the first 12 files until **Show all** is
  clicked.
- **Engine packages**, `strataq-engines-<tag>-<windows|linux>-<cuda|hip>.<zip|tar.gz>`: the engine programs and the
  picture readers for one system and one kind of graphics card, each with a copy of its manifest beside it
  (`strataq-engines-<tag>-<system>-<card>.json`). The app downloads the newest one for its PC that fits it
  (`app/src/downloads/engine-releases.ts`; see [The app contract number](#the-app-contract-number)), so the
  installers stay small and an engine update needs no new installer.

The packages do not hold the graphics card maker's libraries (NVIDIA's CUDA runtime and cuBLAS, AMD's ROCm), which are
large. The app gets them from the maker's own site, or uses an SDK that is installed already; see
[The GPU makers' libraries](#the-gpu-makers-libraries).

## How the app gets its engines

When the page opens and the PC cannot run an engine on its card yet (it has no engine package, no checkout build, or
lacks the libraries of its package), the page asks once:

> You need to download the engines for your card (GPU) before you can use any AI model. Download now?

with a second line that says what it downloads, from where, and how much (`app/src/ui/parts/offer-engine-downloads.tsx`,
`GET /api/engines/setup`). Nothing is downloaded unless the reader says yes. A "Not now" lasts until Strataq starts
again: the server keeps it in memory, so reloading the page does not ask again, but the next start does. (Release
candidates of 0.2.60 kept it in the file `engine-downloads-declined` of the app's data folder, which is now ignored.)
Meanwhile the Models tab still offers the download (**Download it** beside a missing engine, **Download them**
beside an engine that lacks its libraries).

When the PC needs an engine but none can be downloaded, the page does not ask. Instead the Download tab says that an
engine is required but none was found to download online, and why: no release has engines for the PC's system and
kind of card, no release has engines that fit this version of Strataq, GitHub could not be reached (with the error),
or no NVIDIA or AMD card was found. When a downloaded package has AMD's files that every card needs but its
`strataq-util` cannot tell the card's chip, it says that instead, and why (`strataq-util.exe is missing`, `could not
run: ...`, or it listed no AMD card), since downloading again would not help. Its **Look again** button checks
again. When Strataq runs from a source checkout, it also says that `Build-engine` can build them.

Windows' installer asks the same question at the end of the installation (`download-engines.nsh`, which the
installer's hooks include). On yes it runs `app\src\server\get-engines.ts` with the Node.js it installed, in a console
window that shows what it downloads and how far it is. A silent installation skips the question. Linux's installers
do not ask; the page does.

All of them use `app/src/downloads/engine-setup.ts`, and the downloads go through the app's download queue, so they
go on after a restart.

## The GPU makers' libraries

`package-engines.ts` writes into the manifest which of the maker's libraries the programs need, with exact versions,
taken from the build (`gpu-library-manifests.ts`):

- **NVIDIA**: the CUDA version comes from the build's toolkit: its `version.json` (beside the compiler's `bin`), or,
  for a toolkit without one (NVIDIA's Linux container images, the redistributable archives), the release in NVIDIA's
  lists whose compiler and cuBLAS have the versions of the build's (CUDA 13.0.2: nvcc 13.0.88, cuBLAS 13.1.0.3). The app
  downloads NVIDIA's redistributable archives of the CUDA runtime and cuBLAS for that version from
  `https://developer.download.nvidia.com/compute/cuda/redist/`, checks them against the SHA-256 that NVIDIA's list for
  the version gives, and unpacks only their shared libraries (`cudart64_13.dll`, `cublas64_13.dll`,
  `cublasLt64_13.dll`; on Linux `libcudart.so.13` and so on). NVIDIA's list for CUDA 13.0.2 gives the archives' sizes:
  cuBLAS 404 MB on Windows and 839 MB on Linux, the runtime 3 MB and 1.5 MB.
- **AMD**: the ROCm version comes from the SDK the build used (the `rocm_sdk_core-<version>.dist-info` folder beside a
  wheel SDK's `_rocm_sdk_devel` folder, or `.info/version` of a Linux ROCm), and the chips (`gfx1151`) from the
  build's `CMAKE_HIP_ARCHITECTURES`. AMD publishes ROCm as Python wheels, which are zip archives, so no Python is
  needed. The version that `data/rocm-wheels.json` pins, which the release is built against, comes from the wheels
  it lists (`https://stable.repo.amd.com/rocm/whl-next/`, a device wheel for each chip), the same ones
  `get-rocm-sdk.ts` builds with. Other versions are looked for among the released versions at
  `https://repo.amd.com/rocm/whl/<chip family>/` and `https://repo.amd.com/rocm/whl-multi-arch/`, and nightly builds at
  `https://rocm.nightlies.amd.com/v2/<chip family>/` and `https://rocm.nightlies.amd.com/whl-multi-arch/` (with a
  device wheel for each chip). `package-engines.ts` reads the wheels' lists of files over the web and keeps the
  libraries the programs import, and theirs in turn, the HIP runtime's compiler `amd_comgr` (loaded by name), and
  the kernels and data of rocBLAS and hipBLASLt for each chip. The manifest gives each file's place in its wheel and
  its SHA-256 (from the wheel's `RECORD`); the app fetches each one alone, with a range request, and checks it. It
  fails if AMD's sites lack the build's ROCm version, so build the release with a version AMD publishes.

The downloaded files go in `<app data>/gpu/<cuda|rocm>-<version>/` (`%LOCALAPPDATA%\Strataq` on Windows,
`~/.local/share/strataq` on Linux), which every engine package of that version shares. (0.2.60's release candidates
used `gpu-libraries`; on Windows the app renames that folder when it finds it. Linux keeps an existing folder so
running engines can still read its files.) The app puts that folder on
the engine's library path (`PATH` on Windows, `LD_LIBRARY_PATH` on Linux). On Windows it also puts links to AMD's HIP
runtime (`amdhip64_7.dll`, `amd_comgr.dll`, `rocm_kpack.dll`) beside the programs, since Windows looks in the
program's folder and then in System32, where AMD's display driver keeps an older `amdhip64_7.dll`, before it looks on
`PATH`. The Windows AMD package also holds Microsoft's C++ runtime (`msvcp140.dll`, `vcruntime140.dll`,
`vcruntime140_1.dll`), which AMD's libraries import and which Microsoft lets programs carry.

**Windows' path limit.** AMD's hipBLASLt and rocBLAS (ROCm 10.2.0) read their kernel files by plain Windows paths,
which may have at most 259 characters. When a path is longer, they crash with an access violation instead of failing.
On a Strix Halo, a 260-character path to the file that hipBLASLt loads for a tuning table's solution crashed the
engine, and 259 worked. Their deepest files are 132 characters below the `rocm-<version>` folder (hipBLASLt's
`bin\hipblaslt\library\<chip>\TensileLibrary_..._<chip>.dat.zlib`; rocBLAS's are up to 114), so that folder's path
must stay under about 126 characters, and the app data folder's under about 110. The default,
`C:\Users\<name>\AppData\Local\Strataq`, is far below that. Where the folder is deeper:

- The app starts the programs with the folder's short (8.3) name (`C:\Users\<name>\AppData\Local\Temp\EXAMPL~1\...`)
  when the drive keeps short names. The libraries work as well from it.
- When even that is too long, the Download tab says so before anything is downloaded, and asks for a shorter data
  folder (`--app-data`).
- The engine checks the libraries' folders too (`engine/include/strata/base/platform/library_paths.hpp`), for when it
  is started by hand. It skips hipBLASLt with one line in its log (the prompt's matrix products then run on hipBLAS).
  When rocBLAS's files are too deep, it ends with an error that names the folder, since nothing replaces rocBLAS.
  The `\\?\` prefix, which lifts the limit for other programs, does not help: both libraries join paths with `/`,
  which such paths do not allow.

Nothing is downloaded when the PC has a matching SDK (`app/src/downloads/gpu-libraries.ts`):

- **NVIDIA**: a folder of `CUDA_PATH` or `CUDA_PATH_V<x>_<y>` (`bin\x64` or `bin`), `/usr/local/cuda*/lib64`, or
  Linux's own library folders, that holds all of the library names, which carry the CUDA major version.
- **AMD**: `ROCM_PATH` or `HIP_PATH` (Linux also `/opt/rocm*`), but only an SDK of exactly the same version, since
  ROCm's library names carry no version.

AMD's libraries differ by chip, so the app needs the card's chip first. On Linux the kernel tells it
(`/sys/class/kfd/kfd/topology/nodes/*/properties`). On Windows only the HIP runtime can, so the app downloads the
package and the files every chip needs first, then runs the package's `strataq-util --list-devices` with them, and
then downloads the chip's files. Until then the page gives the size of the files every card needs, and how much one
chip's files add, from the smallest chip's to the largest's: "AMD's ROCm <version> libraries (<size>, plus
<smallest>–<largest> for your card's chip, from AMD)".

## The app contract number

An app and an engine package work together only if they agree on the engines' settings and options, the protocol of
their standard input and output (`docs/contracts/`), and the names of the programs. An app that passes
`--max-context-live` fails with engines that do not know it; an app that runs `strataq-util` fails with a package that
has only `strata-device`.

So each package's manifest gives `appContract`, a whole number, and the app has its own (`APP_CONTRACT` in
`app/src/base/engines.ts`, which `package-engines.ts` writes into the manifest). The app takes only packages whose
number is its own:

- When it looks for a package to download, it skips drafts and prereleases, and then releases whose package's
  manifest gives no number or another one. It takes the newest release left. If releases have packages for the PC but
  none fits, the Download tab says "No release of Strataq has engines that fit this version of Strataq yet."
- It ignores downloaded packages in `<app data>/engines` whose number is not its own, so it offers the right download
  instead. Builds of a source checkout have no manifest, and are used as they are.

**Bump the number** (add one to `APP_CONTRACT`) in the commit that changes the contract in a way that an older or
newer package cannot handle: a setting or option that the app passes is added, renamed or removed; the protocol
changes; or a program the app runs is renamed. A change that both sides handle either way (a new setting the app does
not pass yet) needs no bump. After a bump, the app finds no engines to download until a release with packages of the
new number is published, so publish the engines with the app.

## Steps

1. Set the version in `app/desktop/Cargo.toml` (the installers' version) and `app/package.json`, commit, and push a
   tag `v<version>`. The workflow `.github/workflows/release.yml` creates a **draft** release and attaches the Linux
   engine packages, the Windows NVIDIA package, their manifests and the installers. If an engine job fails or runs
   out of time, re-run it ("Re-run failed jobs"): it starts from the compiler cache (ccache) that the failed attempt
   saved, so it compiles only what that attempt had not. A new tag's first run compiles everything, since GitHub keeps
   caches apart by tag. For a release that changes only the app, see
   [A release of app changes only](#a-release-of-app-changes-only).
2. Build the Windows AMD package on a Windows PC with Visual Studio's C++ tools. It is built against the ROCm
   version that `data/rocm-wheels.json` pins, whose libraries the app downloads to run it: `get-rocm-sdk.ts`
   downloads AMD's files of that version (1.6 GB) and unpacks them into a new folder, without Python:

   ```bat
   node tools\installation\get-rocm-sdk.ts .rocm-sdk
   set ROCM_PATH=%CD%\.rocm-sdk\_rocm_sdk_devel
   set STRATAQ_BACKEND=hip
   set STRATAQ_PORTABLE=ON
   set STRATAQ_HIP_ARCH=gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201
   Build-engine.cmd
   node tools\installation\package-engines.ts engine\build\hip-release v<version>
   gh release upload v<version> tools\installation\out\strataq-engines-v<version>-windows-hip.zip ^
       tools\installation\out\strataq-engines-v<version>-windows-hip.json
   ```

   `package-engines.ts` fails if the build lacks a picture reader (`strata-vision`, and `strata-vision-hip` for AMD)
   or `strataq-util`, since Build-engine only warns when the picture reader does not build.
3. Test the draft (below) on a PC that has never built Strataq: install the installer, let it download the engines,
   load a model and send one request. Then publish the draft.

### A release of app changes only

In v0.2.60-rc2's run, the engine jobs took 1.3 to 2.6 hours and the installers 5½ minutes. When a release changes
only the app (`app/`), build only its installers. The app takes its engines from the newest published release that
has a package for its PC, so users of a release without engine packages get the engines of the release before it.

A pushed tag always starts the full run, and GitHub cannot cancel one job of a run, only the whole run. So do the
following, in a clone whose `gh repo set-default` is the repository that makes the release (or add
`-R <owner>/Strataq` to the `gh` commands):

1. Push the tag, then cancel the run that the push started (it appears in the list after a few seconds):

   ```sh
   git tag v0.2.60-rc3 && git push origin v0.2.60-rc3
   gh run list -w release.yml -b v0.2.60-rc3 -e push
   gh run cancel <its run ID>
   ```

2. Start a run of the installers only for that tag:

   ```sh
   gh workflow run release.yml --ref v0.2.60-rc3 -f tag=v0.2.60-rc3 -f engines=false
   ```

   `--ref` runs the tag's copy of the workflow, with its code; the default branch's copy may not have the `engines`
   choice yet. The run creates the draft release if the cancelled run had not.

To build the installers of a tag again, say after a failed installer job, run step 2 alone.

### Testing a draft release

The app ignores draft releases. To test one before publishing it, either:

- Point the app at a list of releases of your own: `STRATAQ_RELEASES_URL` replaces GitHub's list
  (`https://api.github.com/repos/qwertie/Strataq/releases?per_page=20`). Save that list (with
  `gh api repos/<owner>/Strataq/releases`, which shows drafts to the repository's owners), change the draft's
  `"draft": true` to `false`, serve the file (for example `npx http-server`), and start the app with
  `STRATAQ_RELEASES_URL=http://127.0.0.1:<port>/<file>`. A draft's download links need the owner's login, so
  serve the package and its `.json` too and point the list's `browser_download_url`s at them.
- Or unpack an engine package by hand into `<app data>\engines\<package name without .zip>\` (for example
  `%LOCALAPPDATA%\Strataq\engines\strataq-engines-v0.4.0-windows-hip\`). The app finds it there and, from the manifest
  inside, offers to download the GPU libraries it lacks.

## What is where

- `package-engines.ts` packs a build folder: the programs, the `tuning` folder of an AMD build, Microsoft's C++
  runtime (Windows AMD), and a manifest (`strataq-engine.json`) that says the release, the kind of card and the GPU
  libraries the programs need. `gpu-library-manifests.ts` finds those libraries.
- `download-engines.nsh` defines `STRATAQ_OFFER_ENGINE_DOWNLOAD`, the question at the end of Windows' installation.
- `gather-installer-files.ts` copies what the installer installs into `tools/installation/out/installer`, in the
  layout of a source checkout (`app/src`, `app/dist`, `app/node_modules`, `app/node/node[.exe]`, `data`, `benchmarks`
  without `benchmarks/bespoke`, the one-off measurements that the benchmarks page does not show).
  The server is installed as TypeScript (`app/src`), not compiled: Node.js 24, which the installer installs, runs it
  as it is. On Windows it also writes the Windows installer's script, `tools/installation/out/installer.nsi`
  (`installer-template.ts`), which `tauri.release.json` names as Tauri's NSIS `template`.
- `installer-template.ts` makes that script. Tauri installs a per-user program in `%LOCALAPPDATA%\<name>`, which for
  Strataq is the app's data folder (see below), and has no setting for another folder. So the script is Tauri's own
  with one line changed: the folder becomes `%LOCALAPPDATA%\Programs\Strataq`. Tauri changes its script often, so
  none is kept here. The script is fetched from Tauri's GitHub repository at the tag of the Tauri CLI that `app/`
  installed (`@tauri-apps/cli-v<version>`, the version in `app/node_modules/@tauri-apps/cli/package.json`), and must
  be the one inside that CLI's program. It fails if that line is not in the script exactly once; then change
  `installer-template.ts` to match Tauri's new script.
- `tauri.release.json` adds the installer settings to `app/desktop/tauri.conf.json` when the installer is built:

  ```sh
  cd app/desktop && ../node_modules/.bin/tauri build --config ../../tools/installation/tauri.release.json
  ```

  They are kept out of `tauri.conf.json` because Tauri checks that the resource files exist whenever it builds the
  desktop window, which the checkout's launchers do without them.
- The "Strataq in browser" launchers run the installed Node.js with the server, `--open --auto-expose` (the page in
  the browser, and other computers on the network may use it unless the reader says otherwise):
  - Windows: `Strataq-in-browser.cmd`, which `installer-hooks.nsh` (Tauri's NSIS `installerHooks`) puts in the
    Strataq folder, with a **Strataq in browser** shortcut beside Strataq's in the Start menu. Uninstalling removes
    both. Its console window shows the server's messages.
  - `.deb`: `strataq-web` (installed as `/usr/bin/strataq-web`) and its menu entry `strataq-web.desktop`, which opens
    it in a terminal.
  - `.AppImage`: the desktop window's program with `--web` (`app/desktop/src/main.rs`). Started without a terminal,
    from a file manager or menu, it starts itself again in a terminal window (the first of `x-terminal-emulator`,
    `gnome-terminal`, `konsole`, `xfce4-terminal` and `xterm` that it finds). On Windows, `--web` opens a console.

An installed Strataq keeps the reader's files where the system's conventions say: model configurations and `mcp.json` in
`%APPDATA%\Strataq` (Linux: `~/.config/strataq`), downloaded engines and GPU libraries, logs and the downloads' state
in `%LOCALAPPDATA%\Strataq` (`~/.local/share/strataq`), and models in `~/Strataq/models` unless the reader chooses
another folder. Uninstalling leaves them.

Installers built before the installation folder moved (up to v0.2.60-rc2) installed Strataq in `%LOCALAPPDATA%\Strataq`,
beside the app's data. Tauri's installer remembers the folder of an installation (in the registry key
`HKCU\Software\Strataq\Strataq`) and installs a new version there. To move such an installation, uninstall it first,
ticking **Delete the application data** (which also clears the remembered folder; it does not delete the app's data
folder), or after uninstalling, delete the key: `reg delete HKCU\Software\Strataq\Strataq /f`.

Of all the copies of an engine program that the app finds, in a checkout's build folders (when started from a
checkout) and in the downloaded packages, it runs the newest file (`app/src/engine/builds.ts`). An engine built in
the checkout after a package was downloaded wins over the package, and a package downloaded later wins over the
build.

## What was checked

On 2026-12-08, on Windows 11 with an AMD Radeon 8060S (gfx1151): a HIP build of strata-qwen4 and the picture readers
against ROCm 10.2.0 (from `https://stable.repo.amd.com/rocm/whl-next/`) was packed with `package-engines.ts` (29 MB
zip; it was not a portable build), served as a fake release through `STRATAQ_RELEASES_URL`, and downloaded by the
server into an empty app data folder after `POST /api/engines/download`: the package, then 61 MB of ROCm files that
every chip needs, then, once `strata-device` (now `strataq-util`) had found gfx1151, 20 MB of gfx1151's files
(229 MB once unpacked). With no ROCm SDK on `PATH`, the server then loaded a Qwen3.8 model on that engine and answered a chat request.
`get-engines.ts` was run the same way against an older package. With the app data folder at a ~145-character path,
the engine crashed in rocBLAS while it loaded its kernels (paths of ~280 characters); at the default folder's length
it ran.

The release workflow ran for [v0.2.60-rc1](https://github.com/qwertie/Strataq/actions/runs/48167728130)
and [v0.2.60-rc2](https://github.com/qwertie/Strataq/actions/runs/48194451229). All six jobs passed for rc2:
release creation, the three engine packages and the two installer jobs. This checks building and attaching the
packages, not running the installed programs.

On 2026-12-08, with Tauri's CLI 2.13.0, the Windows installer was built with the changed script. To check its default
folder without touching an installed Strataq, a copy was built with another name (`StrataqFolderTest`, with its own
Start-menu folder and identifier) and installed silently without `/D`: it went into
`%LOCALAPPDATA%\Programs\StrataqFolderTest`, with `Strataq-in-browser.cmd` and both Start-menu shortcuts. A silent
uninstall removed the folder, the shortcuts and the uninstall entry; the remembered folder's registry key stayed.

## Not checked yet

- The "Strataq in browser" launchers of the `.deb` and the AppImage, and the AppImage's terminal window, were not
  tried. On Windows, a silent install made `Strataq-in-browser.cmd` and its Start-menu shortcut and a silent uninstall
  removed them; the shortcut itself was not started.
- A run with `engines` off has not been tried.
- The compiler cache's restore and save steps have not run in CI.
- The Windows installer was built and installed by hand once (a silent install, the server started from the
  installed folder, a silent uninstall); its desktop window, the question at the end of the installation and the
  Linux installers were not tried.
- The NVIDIA libraries' download and the Linux paths (AMD's Linux wheels, chips from the kernel, `LD_LIBRARY_PATH`)
  were not tried: only unit tests with made-up archives cover them, and the list of ROCm 10.2.0's Linux files was
  made but not run.
- A Windows user name long enough to push rocBLAS's kernel paths past 260 characters would crash the AMD engines
  (see above); the default folder leaves about 65 characters for the user name.
- How much slower the portable engines (`STRATA_PORTABLE`: AVX2, no newer processor features) are than the ones
  built for one PC. Measure before relying on them on PCs whose experts run on the processor.
- The installers are not signed, so Windows' SmartScreen warns before the first start.
- An AppImage has no app-menu entry until a tool such as AppImageLauncher adds one.
