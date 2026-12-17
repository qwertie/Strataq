#!/bin/sh
# Starts Strataq's server from a source checkout, with its page in your browser. The first start installs the
# packages and builds the page; it is built again whenever its sources changed. ./Run-on-Linux.sh starts the
# desktop window instead. Arguments go to the server (see npm start -- --help in app/), after this checkout's
# folder (--checkout), which holds its engine builds and user-data folder. --auto-expose lets other computers on
# your network use it, unless the Models tab's Connect section says otherwise.
set -e
checkout=$(cd "$(dirname "$0")" && pwd)
cd "$checkout/app"
sh scripts/prepare.sh
exec node --experimental-transform-types --disable-warning=ExperimentalWarning \
    src/server/main.ts --checkout "$checkout" --open --auto-expose "$@"
