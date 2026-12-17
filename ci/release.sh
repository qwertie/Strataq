#!/bin/sh
set -e
exec node --experimental-transform-types --disable-warning=ExperimentalWarning "$(dirname "$0")/release.ts" "$@"
