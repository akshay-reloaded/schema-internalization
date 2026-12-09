#!/bin/bash
# Resume the round-5 run after the GX10 comes back from a crash.
#
# Installed as `@reboot` in the user crontab for the duration of round 5. The
# box hard-froze twice on 2026-11-07 -- once out of memory, once with 95 GB
# free and no kernel message -- so a seven-hour run cannot be assumed to finish
# in one boot. This makes a reboot cost at most one resume interval (~9 min).
#
# Does nothing once runs/<run>/final exists, or while a trainer is running.
# Remove the crontab line when the round is done: `crontab -e`.
run=${1:-r5_gx10}
cd "$(dirname "$0")/.." || exit 1
log=runs/$run.autoresume.log
[ -d "runs/$run/final" ] && { echo "$(date '+%F %T') $run already final, nothing to do" >> "$log"; exit 0; }
pgrep -f "14_train_cuda.py .*--run-name $run( |$)" >/dev/null && exit 0
sleep 90   # let the driver and filesystems settle after boot
echo "$(date '+%F %T') boot detected, resuming $run" >> "$log"
scripts/15_launch_gx10.sh "$run" --resume --epochs 3 --micro-tokens 4096 \
    --n-checkpoints 4 >> "$log" 2>&1
