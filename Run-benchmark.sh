#!/bin/sh
# Records a standard benchmark of profiles made on the Models tab into the benchmarks folder, then shows the
# benchmarks page with the new results. It asks which profiles to use; see app/scripts/benchmark.ts for its options.
set -e
app="$(cd "$(dirname "$0")/app" && pwd)"
command -v node >/dev/null || { echo "Strataq needs Node.js 24 or newer: https://nodejs.org"; exit 1; }
[ -d "$app/node_modules" ] || { echo "Installing Strataq's packages..."; (cd "$app" && npm ci); }
[ -f "$app/dist/benchmarks.html" ] || (cd "$app" && npm run build)
exec node "$app/scripts/benchmark.ts" "$@"
