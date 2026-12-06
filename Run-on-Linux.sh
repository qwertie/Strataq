#!/bin/sh
# Starts Strataq from a source checkout: the desktop window if it has been built (npm run desktop in app/),
# otherwise the server, with its page in your browser. The first start installs the packages; the page and the
# desktop app are built again whenever their sources changed.
set -e
cd "$(dirname "$0")/app"
command -v node >/dev/null || { echo "Strataq needs Node.js 24 or newer: https://nodejs.org"; exit 1; }
[ -d node_modules ] || { echo "Installing Strataq's packages..."; npm ci; }
node scripts/build-if-stale.ts --desktop
if [ -x desktop/target/release/strataq ]; then
    exec desktop/target/release/strataq
fi
exec node src/server/main.ts --open "$@"
