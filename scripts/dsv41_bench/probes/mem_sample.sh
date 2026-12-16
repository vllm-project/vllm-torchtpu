#!/bin/bash
# mem_sample.sh <tsv>: every 30 s, epoch, host MemAvailable (kB) and this pod's cgroup bytes
# (the pod limit is 900Gi; /dev/shm counts against it).
while :; do
  cg="$(cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes)"
  echo "$(date +%s) $(awk '/^MemAvailable/{print $2}' /proc/meminfo) $cg" >> "$1"
  sleep 30
done
