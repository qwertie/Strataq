#!/usr/bin/env bash
# Gathers the app files and builds the desktop installer with Tauri.
set -euo pipefail

(cd app && npm ci)
node --experimental-transform-types --disable-warning=ExperimentalWarning \
    ci/installer-packaging/gather-installer-files.ts
(cd app/desktop && ../node_modules/.bin/tauri build --config ../../ci/installer-packaging/tauri.release.json)
