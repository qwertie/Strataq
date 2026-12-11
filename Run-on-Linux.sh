#!/bin/sh
# Starts Strataq's desktop window from a source checkout. The first start installs the packages and builds the
# page and the desktop app, which needs Rust (https://rustup.rs); they are built again whenever their sources
# changed. ./Run-WebUI-on-Linux.sh starts Strataq with its page in your browser instead. "--shortcut" also adds
# Strataq to the desktop's app menu, as a launcher of this file. The window's server gets this checkout's folder
# (--checkout), which holds its engine builds and user-data folder.
set -e
checkout=$(cd "$(dirname "$0")" && pwd)
if [ "$1" = --shortcut ]; then
    apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
    mkdir -p "$apps"
    printf '%s\n' "[Desktop Entry]" "Type=Application" "Name=Strataq" "Comment=Run AI models on this computer" \
        "Exec=\"$checkout/Run-on-Linux.sh\"" "Icon=$checkout/app/desktop/icons/icon.png" "Terminal=false" \
        "Categories=Development;" >"$apps/strataq.desktop"
    echo "Strataq is in the app menu now."
fi
cd "$checkout/app"
sh scripts/prepare.sh --desktop
exec desktop/target/release/strataq --checkout "$checkout" --grant-agent-access
