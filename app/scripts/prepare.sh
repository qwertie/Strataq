#!/bin/sh
# Readies the app folder for the checkout's launchers: checks for Node.js, installs the packages on the first start
# and builds what is out of date with build-if-stale.ts, which gets this script's arguments.
set -e
cd "$(dirname "$0")/.."
node -e "process.exit(Number(process.versions.node.split('.')[0] < 24))" >/dev/null 2>&1 || {
    echo "Strataq needs Node.js 24 or newer. Install it from https://nodejs.org, then open a new terminal."
    exit 1
}
[ -d node_modules ] || { echo "Installing Strataq's packages..."; npm ci; }
exec node --experimental-transform-types --disable-warning=ExperimentalWarning scripts/build-if-stale.ts "$@"
