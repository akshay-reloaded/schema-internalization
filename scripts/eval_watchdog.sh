#!/bin/bash
# System-wide memory guard for the parallel eval queue (18_eval_r5_gx10.sh).
# Each MLX-CUDA eval process holds ~12 GB on the GPU -- above its 10 GB MLX cap,
# which bounds MLX allocations but not CUDA library workspaces -- so N parallel
# jobs are guarded on the pool as a whole, not per process. On a breach it stops
# the queue and every job; finished jobs are skipped when the queue is rerun.
floor_kb=$(( ${1:-12} * 1024 * 1024 )); log=${2:-logs/eval_watchdog.log}; n=0
while pgrep -f "18_eval_r5_gx10[.]sh" >/dev/null; do
  avail=$(awk "/MemAvailable/{print \$2}" /proc/meminfo)
  [ $((n % 30)) -eq 0 ] && echo "$(date +%T) avail_gb=$((avail/1048576)) jobs=$(pgrep -fc "02_run_eval[.]py")" >> "$log"
  if [ "$avail" -lt "$floor_kb" ]; then
    echo "$(date +%T) EVAL WATCHDOG KILL: MemAvailable $((avail/1048576)) GB" >> "$log"
    pkill -f "18_eval_r5_gx10[.]sh"; pkill -f "xargs -P"; pkill -9 -f "02_run_eval[.]py"; exit 1
  fi
  n=$((n+1)); sleep 1
done
echo "$(date +%T) queue gone, watchdog exiting" >> "$log"
