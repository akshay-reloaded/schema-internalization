#!/bin/bash
# Kill the training job before unified memory runs out, and leave a record of
# the machine's state for when something else takes it down.
#
#   watchdog.sh <pid> <min_available_gb> <logfile>
#
# On the GB10 the GPU and the OS share one pool, and exhausting it freezes the
# whole machine rather than raising an OOM in the job (2026-11-07, first freeze).
# The second freeze that day happened with 95 GB available and left no kernel
# message, so every 5 s the log also carries the hottest thermal zone and GPU
# power, flushed to disk -- a crash then leaves its last few seconds behind.
pid=$1; floor_kb=$(( $2 * 1024 * 1024 )); log=$3; n=0
while kill -0 "$pid" 2>/dev/null; do
  avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  rss=$(awk '/VmRSS/{print $2}' /proc/$pid/status 2>/dev/null)
  line="$(date +%T) avail_gb=$((avail/1048576)) job_rss_gb=$((${rss:-0}/1048576))"
  if [ $((n % 5)) -eq 0 ]; then
    tmax=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1)
    gpu=$(nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    line="$line tzone_max_c=$((${tmax:-0}/1000)) gpu_c,w,mhz=$gpu"
    echo "$line" >> "$log"; sync "$log" 2>/dev/null || sync
  else
    echo "$line" >> "$log"
  fi
  if [ "$avail" -lt "$floor_kb" ]; then
    echo "$(date +%T) WATCHDOG KILL: MemAvailable $((avail/1048576)) GB < floor $2 GB" | tee -a "$log"
    kill -9 "$pid"; exit 1
  fi
  n=$((n+1)); sleep 1
done
echo "$(date +%T) job $pid exited" >> "$log"
