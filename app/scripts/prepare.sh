#!/bin/sh
# Readies the app folder for the checkout's launchers: checks for Node.js, installs the packages on the first start
# and builds what is out of date with build-if-stale.ts, which gets this script's arguments.
set -e
cd "$(dirname "$0")/.."
command -v node >/dev/null || { echo "Strataq needs Node.js 24 or newer: https://nodejs.org"; exit 1; }
[ -d node_modules ] || { echo "Installing Strataq's packages..."; npm ci; }
exec node scripts/build-if-stale.ts "$@"
