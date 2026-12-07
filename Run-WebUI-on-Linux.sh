#!/bin/sh
# Starts Strataq's server from a source checkout, with its page in your browser. The first start installs the
# packages and builds the page; it is built again whenever its sources changed. ./Run-on-Linux.sh starts the
# desktop window instead. Arguments go to the server (see node app/src/server/main.ts --help).
set -e
cd "$(dirname "$0")/app"
sh scripts/prepare.sh
exec node src/server/main.ts --open "$@"
