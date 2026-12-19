#!/usr/bin/env bash
# Detached entry point for the existing Calypso checkout.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
mkdir -p results
export DRGS_OUT="$PWD/results/drgs_final"
python=/home/calypso/miniconda3/bin/python
test -x "$python"
log="$PWD/results/drgs_final_console.log"
exec 9>results/drgs_final_launch.lock
if ! flock -n 9; then
    echo "A campaign is already running. See $log"
    exit 0
fi
printf '\n--- Launch %s ---\n' "$(date -Is)" >>"$log"
nohup "$python" -u scripts/drgs_final/run.py run "$@" </dev/null >>"$log" 2>&1 &
pid=$!
echo "Started PID $pid. You can disconnect."
echo "Log: $log"
echo "Wait for RETURN THIS FILE, then check the final status."
echo "Archive: $PWD/results/drgs_final_review.zip"
