#!/usr/bin/env bash
# Renames Tauri's installer bundles so they sort before engine packages on GitHub's release page, then uploads them.
set -euo pipefail

tag=${1:?Usage: attach-installers.sh <tag>}
shopt -s nullglob
files=()

add_renamed() {
    for bundle in app/desktop/target/release/bundle/$1; do
        files+=("${bundle%/*}/Strataq-${tag#v}-$2")
        mv "$bundle" "${files[-1]}"
    done
}

add_renamed 'nsis/*.exe' windows-x64-setup.exe
add_renamed 'deb/*.deb' linux-amd64.deb
add_renamed 'appimage/*.AppImage' linux-x86_64.AppImage

if [ "${#files[@]}" -eq 0 ]; then
    echo "No installer bundles found under app/desktop/target/release/bundle" >&2
    exit 1
fi
gh release upload "$tag" -R "$GITHUB_REPOSITORY" --clobber "${files[@]}"
