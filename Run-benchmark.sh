#!/bin/sh
# Records a standard benchmark of profiles made on the Models tab into the benchmarks folder, then shows the
# benchmarks page with the new results. It asks which profiles to use; see app/scripts/benchmark.ts for its options.
set -e
app="$(cd "$(dirname "$0")/app" && pwd)"
sh "$app/scripts/prepare.sh"
exec node "$app/scripts/benchmark.ts" "$@"
