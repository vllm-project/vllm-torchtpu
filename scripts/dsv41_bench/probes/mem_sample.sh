#!/bin/bash
# mem_sample.sh <tsv>: every 30 s, epoch, host MemAvailable (kB) and this pod's cgroup bytes
# (the pod limit is 900Gi; /dev/shm counts against it). <tsv>.stat gets the cgroup's split:
# epoch anon file shmem file_mapped unevictable (bytes), to size the host tier against what cannot be reclaimed;
# <tsv>.ps gets the 15 largest processes by RSS every 10 min, to name what holds the rest.
# <tsv>.cpu gets epoch, the cgroup's CPU usage (usec), its quota and the host's CPUs every 30 s, and
# every 5 min the 20 busiest processes over one second: a saturated host stalls P and D off-device.
n=0
while :; do
  cg="$(cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes)"
  echo "$(date +%s) $(awk '/^MemAvailable/{print $2}' /proc/meminfo) $cg" >> "$1"
  st=/sys/fs/cgroup/memory.stat; [ -f $st ] || st=/sys/fs/cgroup/memory/memory.stat
  echo "$(date +%s) $(awk '$1=="anon"||$1=="rss"{a=$2} $1=="file"||$1=="cache"{f=$2} $1=="shmem"{s=$2} $1=="file_mapped"||$1=="mapped_file"{m=$2} $1=="unevictable"{u=$2} END{print a+0, f+0, s+0, m+0, u+0}' $st)" >> "$1.stat"
  echo "$(date +%s) $(awk '$1=="usage_usec"{print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null || echo 0) $(cat /sys/fs/cgroup/cpu.max 2>/dev/null | tr ' ' /) $(nproc)" >> "$1.cpu"
  [ $((n % 10)) -eq 0 ] && { echo "# $(date +%s)"; top -b -n 2 -d 1 -w 200 | awk '/^top -/{k++} k==2' | sed -n '7,27p'; } >> "$1.cpu"
  [ $((n++ % 20)) -eq 0 ] && { echo "# $(date +%s)"; ps -eo rss,pid,args --sort=-rss | head -16 | cut -c1-200; } >> "$1.ps"
  sleep 30
done
