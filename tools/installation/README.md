# Making a release

A release of Strataq offers two kinds of downloads on its GitHub release page:

- **Installers** of the desktop window with the server and the page: `Strataq_<version>_x64-setup.exe` (Windows;
  it installs for the current user only, in `%LOCALAPPDATA%\Programs\Strataq`, with a Start-menu entry), a `.deb`
  and an `.AppImage` (Linux).
- **Engine packages**, `strataq-engines-<tag>-<windows|linux>-<cuda|hip>.<zip|tar.gz>`: the engine programs and the
  picture reader for one system and one kind of graphics card. The app downloads the newest one for its PC when the
  Models tab's **Download it** button is clicked (`app/src/downloads/engine-releases.ts`), so the installers stay
  small and an engine update needs no new installer.

## Steps

1. Set the version in `app/desktop/Cargo.toml` (the installers' version) and `app/package.json`, commit, and push a
   tag `v<version>`. The workflow `.github/workflows/release.yml` creates a **draft** release and attaches the Linux
   engine packages, the Windows NVIDIA package and the installers.
2. Build the Windows AMD package on a Windows PC with the HIP SDK, since GitHub's runners do not have it:

   ```bat
   set STRATAQ_BACKEND=hip
   set STRATAQ_PORTABLE=ON
   set STRATAQ_HIP_ARCH=gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201
   Build-engine.cmd
   node tools\installation\package-engines.ts engine\build\hip-release v<version>
   gh release upload v<version> tools\installation\out\strataq-engines-v<version>-windows-hip.zip
   ```

3. Install the installer and one engine package on a PC that has never built Strataq, load a model and send one
   request. Then publish the draft: the app ignores draft releases.

## What is where

- `package-engines.ts` packs a build folder: the programs, the shared libraries beside them, the `tuning` folder of
  an AMD build and a manifest (`strataq-engine.json`) that says the release and the kind of card.
- `gather-installer-files.ts` copies what the installer installs into `tools/installation/out/installer`, in the
  layout of a source checkout (`app/src`, `app/dist`, `app/node_modules`, `app/node/node[.exe]`, `data`, `benchmarks`).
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
`%APPDATA%\Strataq` (Linux: `~/.config/strataq`), downloaded engines, logs and the downloads' state in
`%LOCALAPPDATA%\Strataq` (`~/.local/share/strataq`), and models in `~/Strataq/models` unless the reader chooses
another folder. Uninstalling leaves them.

## Not checked yet

- The "Strataq in browser" launchers of the `.deb` and the AppImage, and the AppImage's terminal window, were not
  tried. On Windows, a silent install made `Strataq-in-browser.cmd` and its Start-menu shortcut and a silent uninstall
  removed them; the shortcut itself was not started.
- None of the release workflow has run. The Windows installer was built and installed by hand once (a silent
  install, the server started from the installed folder, a silent uninstall); its desktop window and the Linux
  installers were not tried.
- Whether an engine package runs on a PC without the CUDA Toolkit or the HIP SDK: the package takes the shared
  libraries that the build put beside the programs, which may not be all that the programs need (the CUDA runtime
  and cuBLAS, ROCm's libraries on Linux).
- How much slower the portable engines (`STRATA_PORTABLE`: AVX2, no newer processor features) are than the ones
  built for one PC. Measure before relying on them on PCs whose experts run on the processor.
- The installers are not signed, so Windows' SmartScreen warns before the first start.
- An AppImage has no app-menu entry until a tool such as AppImageLauncher adds one.
