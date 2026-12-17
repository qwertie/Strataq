#!/usr/bin/env sh
# Starts the agentic-react-chat demo app (README.md). Arguments go to the demo server,
# e.g. ./Run-demo.sh --folder ~/code/my-project --port 8787
exec node "$(dirname "$0")/launch.mjs" "$@"
