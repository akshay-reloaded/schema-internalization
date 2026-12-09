#!/bin/bash
# Launch 14_train_cuda.py on the GX10 with the memory watchdog attached.
#
#   scripts/15_launch_gx10.sh <run-name> [extra 14_train_cuda.py args...]
#
# Both processes start under setsid so they survive the SSH session that
# launched them: on the Starlink Wi-Fi that session drops regularly. The
# watchdog is attached to the python PID found by pgrep, not to $!, which on
# 2026-11-07 named the launching shell and left the run unguarded.
set -euo pipefail
cd "$(dirname "$0")/.."
run=$1; shift
floor_gb=${WATCHDOG_FLOOR_GB:-12}
mkdir -p runs
# append, not truncate: a resumed run keeps the history of the attempt it continues

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 setsid nohup .venv/bin/python \
    scripts/14_train_cuda.py --model "$HOME/models/Qwen3.5-4B" --run-name "$run" "$@" \
    >> "runs/$run.out" 2>&1 < /dev/null &

pid=""
for _ in $(seq 20); do
    pid=$(pgrep -f -- "14_train_cuda.py .*--run-name $run( |$)" | head -1 || true)
    [ -n "$pid" ] && break
    sleep 0.5
done
[ -n "$pid" ] || { echo "training process did not start; see runs/$run.out"; exit 1; }

setsid nohup scripts/watchdog.sh "$pid" "$floor_gb" "runs/$run.mem" \
    > "runs/$run.watchdog.err" 2>&1 < /dev/null &
sleep 2
grep -q avail_gb "runs/$run.mem" || { echo "watchdog not logging; see runs/$run.watchdog.err"; exit 1; }
echo "train pid $pid, watchdog armed at ${floor_gb} GB -> runs/$run.mem"
