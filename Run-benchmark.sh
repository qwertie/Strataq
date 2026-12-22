#!/bin/sh
# Records a standard benchmark of model configurations made on the Models page into the benchmarks folder, then
# shows the benchmarks page with the new results. It asks which ones to use; see app/scripts/benchmark.ts for options.
set -e
app="$(cd "$(dirname "$0")/app" && pwd)"
sh "$app/scripts/prepare.sh"
exec node --experimental-transform-types --disable-warning=ExperimentalWarning "$app/scripts/benchmark.ts" "$@"
