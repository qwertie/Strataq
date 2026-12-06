#!/bin/sh
# Starts Strataq's desktop window from a source checkout. The first start installs the packages and builds the
# page and the desktop app, which needs Rust (https://rustup.rs); they are built again whenever their sources
# changed. ./Run-WebUI-on-Linux.sh starts Strataq with its page in your browser instead.
set -e
cd "$(dirname "$0")/app"
sh scripts/prepare.sh --desktop
exec desktop/target/release/strataq
