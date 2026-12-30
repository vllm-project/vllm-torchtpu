# torch_tpu executable cache for the DSv4.1 workbenches (importstr'd by both recipes): restored
# from GCS when the pod starts, cleared before a task once over CC_CAP_GB, added to GCS after
# each task.
#
# torch_tpu files an entry under <binary fingerprint of torch_tpu + PJRT plugin>/ and keys it by
# graph content (each Pallas kernel's MLIR included), shapes, XLA_FLAGS and LIBTPU_INIT_ARGS
# (probes s1-probe/s1-flags on 2026-11-25: an edited kernel body under the same op name missed and
# computed the new result). Writes are atomic and a truncated or corrupt entry is recompiled
# (s1-partial). So one prefix serves every tree; only the image, the pinned packages and the
# topology pick the prefix. A source-tree hash would make every task cold.
# run.py (DSV41_BENCH_COMPILE_CACHE_DIR) puts tier 3 in $CC_DIR/tier3 and links tier 2 to
# $CC_DIR/tier2; only tier 3 travels.

cc_sig() { find "$CC_DIR/tier3" -type f -name '*.bin' -printf '%s %P\n' 2>/dev/null | sort | md5sum | cut -c1-12; }

cc_init() {  # cc_init <gs://prefix> <topology> <host rank>
  local versions t0=$SECONDS
  versions="$(pip list 2>/dev/null | grep -iE '^(torch|torch.tpu|jax|jaxlib|libtpu|tpu-sync-torch) ' | tr -s ' ')"
  CC_GCS="$1/$2-$(printf '%s\n%s\n' "$IMAGE" "$versions" | sha256sum | cut -c1-16)/host$3"
  CC_DIR="$DSV41_BENCH_COMPILE_CACHE_DIR"
  mkdir -p "$CC_DIR/tier2" "$CC_DIR/tier3"
  # A restore takes under a minute (57 GB); one hung for an hour on 2026-12-30 and held a 32-chip run. A second try
  # skips the files already here.
  local restore=(timeout --kill-after=10 300 gcloud storage rsync -r --no-user-output-enabled "$CC_GCS" "$CC_DIR/tier3")
  if timeout --kill-after=10 60 gcloud storage ls "$CC_GCS/" > /dev/null 2>&1 && { "${restore[@]}" || "${restore[@]}"; }; then
    echo "[compile-cache] restored $(du -sh "$CC_DIR/tier3" | cut -f1) from $CC_GCS in $((SECONDS - t0)) s"
  else
    echo "[compile-cache] cold: nothing restored from $CC_GCS"
  fi
  CC_SIG="$(cc_sig)"
}

cc_prune() {  # over CC_CAP_GB or on a disk with under 100 GB free, start over: the next launch recompiles only what it uses
  local used free
  find "$CC_DIR" -type f -name '*.tmp*' -delete 2>/dev/null
  used=$(du -sk "$CC_DIR" | cut -f1); free=$(df -k --output=avail "$CC_DIR" | tail -1)
  echo "[compile-cache] $((used >> 20)) GB used, $((free >> 20)) GB of disk free"
  [ "$used" -le $((CC_CAP_GB * 1048576)) ] && [ "$free" -ge $((100 * 1048576)) ] && return
  # Age cannot rank entries: a tier-3 hit leaves the file untouched, while each DSv4.1 launch
  # writes ~550 never-reused load-time entries (~0.35 GB), so the oldest files are the live ones.
  rm -rf "$CC_DIR/tier2" "$CC_DIR/tier3"; mkdir -p "$CC_DIR/tier2" "$CC_DIR/tier3"
  CC_REPLACE=--delete-unmatched-destination-objects
  echo "[compile-cache] cleared"
}

# After every task, if tier 3 changed: entries are written atomically, so a failed task leaves only whole ones.
# Pods of several trees share the mirror, so an upload only adds; a copy that was cleared replaces it. Mirroring
# deletions let the last pod to finish drop every other tree's programs, and the next start compiled for 45 min.
cc_upload() {
  local sig t0=$SECONDS
  sig="$(cc_sig)"
  [ "$sig" = "$CC_SIG" ] && return
  if gcloud storage rsync -r --no-user-output-enabled ${CC_REPLACE:-} -x '.*\.tmp.*' "$CC_DIR/tier3" "$CC_GCS"; then
    CC_SIG="$sig" CC_REPLACE=
    echo "[compile-cache] uploaded $(du -sh "$CC_DIR/tier3" | cut -f1) to $CC_GCS in $((SECONDS - t0)) s"
  else
    echo "[compile-cache] upload to $CC_GCS failed"
  fi
}
