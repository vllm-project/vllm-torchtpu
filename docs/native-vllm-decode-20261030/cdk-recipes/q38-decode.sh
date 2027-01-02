# Copyright 2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# shellcheck shell=bash
# Pod script of q38-decode.libsonnet, which drops this leading comment block and fills in the {{ .KEY | default "D" }}
# template values. Lint: template values hold quotes, word lists split on purpose, `done` is also a phase name.
# shellcheck disable=SC1010,SC2010,SC2012,SC2015,SC2016,SC2020,SC2034,SC2086,SC2089,SC2090,SC2155
set -o pipefail
: "${CDK_OUTPUT_DIR:=/tmp/cdk-outputs}"; mkdir -p "$CDK_OUTPUT_DIR"
# EXOS: one replicated Job per host (exos.tpuJobs), so the host index is the runner-injected TPU_WORKER_ID; the JobSet
# job index names the pod (<jobset>-server-<index>-0) and has to agree with it.
OUT="$CDK_OUTPUT_DIR"; H="${TPU_WORKER_ID:-}"; [ -n "$H" ] || { echo "no TPU_WORKER_ID"; exit 1; }
[ "$H" = "${JOBSET_JOB_INDEX:-}" ] || { echo "TPU_WORKER_ID=$H != JobSet job index ${JOBSET_JOB_INDEX:-}"; sleep 30; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] h$H $*"; }
fatal() { log "FATAL: $*"; sleep 30; exit 1; }
# EXOS: env.sh describes a mesh of 2,2,1-chip hosts (2x2x4 / 2x4x4 / 4x4x4 for 4 / 8 / 16 hosts).
[ "${EXOS_POOL_PLATFORM:-ghostfish}" = ghostfish ] || fatal "needs EXOS_POOL_PLATFORM=ghostfish, got $EXOS_POOL_PLATFORM"
# The slice's host count (the recipe's topology): host list, barriers, layout (two TP4 engines per host) and chips.
NHOST="${Q38_NHOST:-}"; SLICE_TOPO="${Q38_SLICE_TOPOLOGY:-}"
case "$NHOST:$SLICE_TOPO" in 4:2x2x4|8:2x4x4|16:4x4x4) ;; *) fatal "unsupported slice: Q38_NHOST=$NHOST Q38_SLICE_TOPOLOGY=$SLICE_TOPO" ;; esac
NWORKERS=$(echo "${TPU_WORKER_HOSTNAMES:-}" | tr ',' '\n' | grep -c .)
[ -z "${TPU_WORKER_HOSTNAMES:-}" ] || [ "$NWORKERS" = "$NHOST" ] || fatal "runner lists $NWORKERS workers, recipe expects $NHOST hosts"
[ "$H" -lt "$NHOST" ] || fatal "TPU_WORKER_ID=$H outside the $NHOST-host slice"
# EXOS: the IPv6 socket shim the exos.tpuJobs preamble preloads has to reach the servers too (env.sh sets LD_PRELOAD).
case "${LD_PRELOAD:-}" in *exos_ipv6_preload.so*) export NATIVE_PRELOAD=/var/tmp/exos_ipv6_preload.so ;; *) fatal "IPv6 preload shim missing" ;; esac
ARMS='{{ .ARMS | default "" }}'
OVDIR='{{ .OVDIR | default "" }}'
MODEL_URL='{{ .MODEL_URL | default "" }}'
WHEEL_URL='{{ .WHEEL_URL | default "" }}'
REPLAY_URL='{{ .REPLAY_URL | default "" }}'
DATA_URL='{{ .DATA_URL | default "" }}'
TRACE='{{ .TRACE | default "1" }}'
TRACE_S='{{ .TRACE_S | default "2.5" }}'
TRACE_KEEP='{{ .TRACE_KEEP | default "0" }}'
TRACE_ARMS='{{ .TRACE_ARMS | default "" }}'
BOOT_TIMEOUT='{{ .BOOT_TIMEOUT | default "6000" }}'
# TPU_VMODULE for the servers.
TPU_VMODULE_SERVE='{{ .TPU_VMODULE | default "tpu_pjrt_client=1" }}'
# EXOS: directory with the numactl .deb (Debian bookworm, shipped with --map-dir; apt-get has no mirror to reach).
NUMACTL_DEBS='{{ .NUMACTL_DEBS | default "" }}'
# Arms that add a greedy run after the timed run (GREEDY_OUTPUT tokens per request, token-id digest logged).
GREEDY_ARMS='{{ .GREEDY_ARMS | default "" }}'
GREEDY_OUTPUT='{{ .GREEDY_OUTPUT | default "128" }}'
# The arm checks below match " $GREEDY_ARMS " against " <arm> ": a comma-separated list is taken as space-separated.
GREEDY_ARMS=$(echo "$GREEDY_ARMS" | tr ',' ' ')
ENGINES=$((NHOST * 2)); LAYOUT=dp${ENGINES}tp4; MTP_K=3; CHIPS=$((NHOST * 4))
# EXOS: the runners block ports 4900-8079 and have no IPv4: listeners bind [::] on ports outside that range.
PHASE_PORT=17000 STATE_PORT=17001; export NATIVE_HTTP_HOST=:: NATIVE_HTTP_PORT=18000
[ -n "$ARMS" ] && [ -n "$OVDIR" ] && [ -n "$MODEL_URL" ] || fatal "ARMS, OVDIR and MODEL_URL are required"
fetch() {  # fetch SRC DST [dir]
  case "$1" in
    gs://*) if [ "$3" = dir ]; then gcloud storage cp -r "$1" "$(dirname "$2")/"; else gcloud storage cp "$1" "$2"; fi ;;
    http://*|https://*) curl -fsSL -o "$2" "$1" ;;
    *) cp -r "$1" "$2" ;;
  esac
}
log "BOOT pod=$(hostname) slice=$SLICE_TOPO hosts=$NHOST chips=$CHIPS layout=$LAYOUT arms=$ARMS trace=$TRACE trace_arms=${TRACE_ARMS:-all} trace_s=$TRACE_S greedy_arms=${GREEDY_ARMS:-none} greedy_output=$GREEDY_OUTPUT"
log "PLATFORM_ENV TPU_TOPOLOGY=${TPU_TOPOLOGY:-} TPU_HOST_BOUNDS=${TPU_HOST_BOUNDS:-} TPU_TOPOLOGY_WRAP=${TPU_TOPOLOGY_WRAP:-} TPU_ACCELERATOR_TYPE=${TPU_ACCELERATOR_TYPE:-} TPU_WORKER_ID=${TPU_WORKER_ID:-}"
# EXOS: runner identity and host resources.
log "EXOS_ENV pool=${EXOS_POOL_PLATFORM:-}/${EXOS_POOL_SLICE:-}/${EXOS_POOL_HOSTS:-} worker_hostnames=${TPU_WORKER_HOSTNAMES:-} chips_per_host=${TPU_CHIPS_PER_HOST_BOUNDS:-} process_bounds=${TPU_PROCESS_BOUNDS:-} task_id=${CLOUD_TPU_TASK_ID:-} bare_metal=${BARE_METAL_MODE:-} tpunetd=${ENABLE_TPUNETD_CLIENT:-} accel=$(ls -d /dev/accel* 2>/dev/null | wc -l) vfio=$(ls /dev/vfio 2>/dev/null | grep -c '^[0-9]') numa=$(ls -d /sys/devices/system/node/node[0-9]* 2>/dev/null | wc -l) cpus=$(nproc) mem=$(free -g | awk '/Mem:/{print $2}')G shm=$(df -h /dev/shm | awk 'NR==2{print $2}') max_map_count=$(cat /proc/sys/vm/max_map_count)"
PKG_DIR=$(python3 -c "import vllm_torchtpu, os; print(os.path.dirname(vllm_torchtpu.__file__))")
if [ -n "$WHEEL_URL" ]; then
  # WHEEL_URL may list several space-separated wheels (torch_tpu and libtpu).
  WHLS=()
  for w in $WHEEL_URL; do
    WHL=/tmp/$(basename "$w")
    fetch "$w" "$WHL" || fatal "wheel fetch failed"
    WHLS+=("$WHL")
  done
  # EXOS: the runner's overlay rootfs cannot remove directories of image layers (rmdir -> EIO), so pip cannot uninstall
  # the image's copies: the wheels go to their own directory, which a .pth puts first on every interpreter's sys.path.
  pip install --no-deps --target /root/wheel-site "${WHLS[@]}" >/tmp/pip.log 2>&1 || { tail -20 /tmp/pip.log; fatal "wheel install failed"; }
  echo 'import sys; sys.path.insert(0, "/root/wheel-site")' > "$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/000-wheel-site.pth"
  log "WHEEL $(python3 -c 'import importlib.util as u; print(" ".join(f"{m}={u.find_spec(m).origin}" for m in ("torch_tpu", "libtpu")))')"
fi
export MODEL_PATH=/root/$(basename "${MODEL_URL%/}")
fetch "${MODEL_URL%/}" "$MODEL_PATH" dir || fatal "model config fetch failed"
[ -f "$MODEL_PATH/config.json" ] || fatal "no config.json under $MODEL_PATH"
if [ -n "$REPLAY_URL" ]; then fetch "$REPLAY_URL" /root/real_routes.npz || fatal "replay table fetch failed"; fi
if [ -n "$DATA_URL" ]; then
  mkdir -p /root/data && fetch "$DATA_URL" /tmp/data.tgz && tar --no-same-owner -xzf /tmp/data.tgz -C /root/data || fatal "data fetch failed"
  log "DATA sha=$(sha256sum /tmp/data.tgz | cut -c1-12) $(ls /root/data | tr '\n' ' ')"
fi
ver() { pip show "$1" 2>/dev/null | awk '/^Version:/{print $2}'; }
VLLM_VER=$(ver vllm); [ -n "$VLLM_VER" ] || VLLM_VER=$(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null | tail -1)
VERS="vllm=$VLLM_VER vllm_torchtpu=$(ver vllm-torchtpu-core) torch_tpu=$(ver torch_tpu) torch=$(ver torch) libtpu=$(ver libtpu) jax=$(ver jax) transformers=$(ver transformers) python=$(python3 -V 2>&1 | cut -d' ' -f2)"
log "VERSIONS $VERS"; echo "$VERS" > "$OUT/versions-h$H.txt"
# EXOS/vLLM 0.34: --data-parallel-address is host 0's IPv6 literal, but vLLM >= 0.32 binds DP rank 0's data-parallel
# group listener on it through a hard-coded AF_INET socket (ParallelConfig._pick_stateless_dp_port): Python resolves
# the literal for AF_INET before the preload shim sees the bind, so the engine dies with socket.gaierror [Errno -9].
# Once per host, before any arm, that socket takes its family from the address (AF_INET6 when it holds ':', AF_INET
# otherwise); the file is overwritten in place and its bytecode deleted.
VLLM_DIR=$(python3 -I -c 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])') || fatal "no vllm package"
python3 -I - "$VLLM_DIR" > /tmp/vllm-ipv6-patch.log 2>&1 <<'PYEOF' || { cat /tmp/vllm-ipv6-patch.log; fatal "vLLM IPv6 socket patch failed"; }
import glob, os, sys
path = os.path.join(sys.argv[1], "config", "parallel.py")
# Exact vLLM 0.34.0 text: it has to appear once, unpatched or patched.
old = ("            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
       "            s.bind((self.data_parallel_master_ip, 0))\n")
fixed = old.replace("(socket.AF_INET,", '(socket.AF_INET6 if ":" in self.data_parallel_master_ip else socket.AF_INET,', 1)
src = open(path).read()
n_old, n_fixed = src.count(old), src.count(fixed)
if (n_old, n_fixed) == (0, 1):
    print(f"PATCHED_VLLM {path} (already patched)")
    sys.exit(0)
if (n_old, n_fixed) != (1, 0):
    sys.exit(f"{path}: expected one site, found {n_old} unpatched and {n_fixed} patched copies of:\n{old}")
text = src.replace(old, fixed)
compile(text, path, "exec")
with open(path, "w") as f:
    f.write(text)
for pyc in glob.glob(os.path.join(os.path.dirname(path), "__pycache__", "parallel.*.pyc")):
    os.remove(pyc)
print(f"PATCHED_VLLM {path}")
PYEOF
while IFS= read -r l; do log "$l"; done < /tmp/vllm-ipv6-patch.log
for spec in $ARMS; do
  IFS=: read -r _ OV _ <<< "$spec"
  [ -d "/root/ov/$OV" ] && continue
  mkdir -p "/root/ov/$OV" && fetch "$OVDIR/overlay-$OV.tgz" "/root/ov/$OV.tgz" && tar --no-same-owner -xzf "/root/ov/$OV.tgz" -C "/root/ov/$OV" || fatal "overlay $OV fetch failed"
  [ -f "/root/ov/$OV/docs/native-vllm-decode-20261030/hillclimb/serve_sweep.sh" ] || fatal "overlay $OV has no launcher"
  log "OVERLAY $OV sha=$(sha256sum /root/ov/$OV.tgz | cut -c1-12)"
done
# EXOS: airgapped runners (no apt-get), and dpkg cannot install numactl here (renaming its new /usr/share/doc directory
# fails with EXDEV); the image has libnuma1 2.0.16-1 and tcmalloc, so the .deb's numactl binary is all that is missing.
if ! command -v numactl >/dev/null && [ -n "$NUMACTL_DEBS" ]; then
  { dpkg-deb -x "$NUMACTL_DEBS"/numactl_*.deb /root/numactl-deb && cp /root/numactl-deb/usr/bin/numactl /usr/local/bin/numactl; } >/tmp/apt.log 2>&1 || log "numactl install failed: $(tail -2 /tmp/apt.log)"
  numactl --interleave=all true 2>>/tmp/apt.log || { log "numactl cannot interleave here: $(tail -1 /tmp/apt.log)"; rm -f /usr/local/bin/numactl; }
fi
TCM=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4
[ -e "$TCM" ] || log "tcmalloc missing from the image"
if ! command -v numactl >/dev/null; then
  mkdir -p /root/shim && printf '#!/bin/bash\n[ "$1" = --interleave=all ] && shift\nexec "$@"\n' > /root/shim/numactl && chmod +x /root/shim/numactl
  export PATH=/root/shim:$PATH; log "NUMACTL_SHIM numactl unavailable, launching without NUMA interleave"
fi
log "TOOLS numactl=$(command -v numactl) tcmalloc=$(ls $TCM 2>/dev/null)"
unset TPU_PROCESS_ADDRESSES TPU_PROCESS_PORT TPU_WORKER_HOSTNAMES TPU_WORKER_ID TPU_NAME MEGASCALE_COORDINATOR_ADDRESS MEGASCALE_PORT MEGASCALE_NUM_SLICES MEGASCALE_SLICE_ID TPU_VISIBLE_CHIPS TPU_VISIBLE_DEVICES
# EXOS: the runner's one-process-per-host identity; the servers run one process per TensorCore.
unset TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS CLOUD_TPU_TASK_ID JAX_PLATFORMS PJRT_DEVICE ENABLE_TPUNETD_CLIENT
# EXOS: IPv6 only, and the read-only /etc/hosts lists every pod of the JobSet (<jobset>-server-<host>-0). Hosts are
# addressed by name: torch_tpu's slice-builder addresses (built from VLLM_HOST_IP) and the client URLs cannot take bare
# IPv6 literals, while vLLM's data-parallel ZMQ sockets need host 0's numeric address (NATIVE_DP_ADDRESS).
IPS=(); V6=()
for i in $(seq 0 $((NHOST - 1))); do
  name="${JS_NAME}-server-$i-0.${JS_NAME}"; ip=""
  for t in $(seq 1 900); do ip=$(getent ahostsv6 "$name" | awk '{print $1}' | head -1); [ -n "$ip" ] && break; sleep 2; done
  [ -n "$ip" ] || fatal "cannot resolve host $i"
  IPS+=("$name"); V6+=("$ip")
done
HOST0=${IPS[0]}
export NATIVE_HOST_IPS=$(IFS=,; echo "${IPS[*]}") NATIVE_DP_ADDRESS=${V6[0]} PYTHON_BIN="$(command -v python3)" VLLM_BIN="$(command -v vllm)"
log "HOSTS $NATIVE_HOST_IPS v6=$(IFS=,; echo "${V6[*]}") node=$NODE_NAME"
KEYRE='HILLCLIMB|scales copied|scales not copied|fused expert mlp|Fused expert MLP|KEEP_CHECKPOINT_SCALES|shared expert folded|Fused EP MoE|Candidate sampling|Ignoring tpu_vocab_parallel_sampling|Draft tokens|Hybrid KV cache|has no effect|TPU_DP_VOCAB_PARALLEL|TP4 hierarchical|one_query_steps|Ragged A2A MoE|LM head stored|KV cache|Maximum concurrency|SYNTHETIC_DECODE_POOL_READY|SYNTHETIC_DECODE_HBM|SYNTHETIC_DECODE_SAMPLING_FALLBACK|Relayouted|Row-major|Batched RPA|verify block|one-query|Packed dispatch|packed dispatch|TPU mp multihost|routing replay|Truncated|TP4 hierarchical|TPU_TP4_HIER_ALL_REDUCE|TPU_DP_VOCAB_PARALLEL|TPU_GDN_TWO_SLOT_CKPT|expert MLP runs as two|Application startup|ERROR|Error|Traceback|RESOURCE_EXHAUSTED|Out of memory|START_SESSION|PjRtClient'
# Server process pattern assembled at run time: this script's own command line (bash -c) must not match it.
SERVE_RE="vllm"" serve|VLL""M::|Engine""Core"
phase() { curl -sf --max-time 5 "http://$HOST0:$PHASE_PORT/phase" 2>/dev/null | tr -d '[:space:]'; }
setstate() { echo "$*" > /tmp/st/state.tmp && mv /tmp/st/state.tmp /tmp/st/state; }
arm_fields() {
  local spec; spec=$(echo $ARMS | tr ' ' '\n' | sed -n "$(( $1 + 1 ))p"); IFS=: read -r NAME OV SEQS KVB XENV <<< "$spec"
  if [ "$SEQS" = max ]; then
    spec=$(curl -sf --max-time 5 "http://$HOST0:$PHASE_PORT/arm-$1" 2>/dev/null)
    [ -n "$spec" ] && IFS=: read -r NAME OV SEQS KVB XENV <<< "$spec"
  fi
  ARM_K=$(echo "$XENV" | tr '+' '\n' | sed -n 's/^MTP_K=//p' | tail -1); ARM_K=${ARM_K:-$MTP_K}
}
NARMS=$(echo $ARMS | wc -w)
# ---- per-host server control (every host; on host 0 in the background) ----
start_server() {
  arm_fields "$k"
  D=/root/runs/$NAME; mkdir -p "$D" "$OUT/$NAME"
  if [ "$tag" = B ] && [ "$att" = 1 ]; then
    # Fresh compile caches per arm: arms that share a graph differ only inside kernels or entry layouts. EXOS: the CI
    # image ships /tmp/torchinductor_root in a layer (rmdir -> EIO, after which every worker fails to import torch_tpu),
    # so the vLLM and inductor caches of each arm live under /root/vcache/<arm> and no image directory is removed.
    rm -rf /dev/shm/torch_tpu_cache /root/vcache 2>/dev/null
  fi
  mkdir -p "/root/vcache/$NAME/inductor"
  # EXOS: image-layer directories cannot be removed (rmdir -> EIO): delete every file of the package, keep its
  # directories (all present in the overlays), copy the overlay's tree in.
  find "$PKG_DIR" -mindepth 1 ! -type d -delete && cp -r "/root/ov/$OV/src/vllm_torchtpu/." "$PKG_DIR/"
  BUNDLE=/root/ov/$OV/docs/native-vllm-decode-20261030
  read -r -a XENV_ARGS <<< "$(echo "$XENV" | tr '+' ' ')"
  DIAG=(); [ "$tag" = A ] && DIAG=(SYNTHETIC_DECODE_SAMPLING_FALLBACKS=1)
  LOGF=$D/server-$tag$att-h$H.log
  env "${XENV_ARGS[@]}" "${DIAG[@]}" LAYOUT=$LAYOUT GLOBAL_SEQS=$SEQS MTP_K=$ARM_K KV_BYTES=$KVB VLLM_CACHE_ROOT="/root/vcache/$NAME" \
    TORCHINDUCTOR_CACHE_DIR="/root/vcache/$NAME/inductor" \
    EXTRA_ARGS="--profiler-config.profiler torch --profiler-config.torch_profiler_dir $D/xprof-$tag$att --profiler-config.ignore_frontend true --profiler-config.torch_profiler_with_stack false" \
    TPU_STDERR_LOG_LEVEL=0 TPU_VMODULE="$TPU_VMODULE_SERVE" PYTHON_TRACER_LEVEL=0 \
    setsid bash "$BUNDLE/hillclimb/serve_sweep.sh" "$H" > "$LOGF" 2>&1 &
  SPID=$!
  echo "{\"arm\":\"$NAME\",\"overlay\":\"$OV\",\"layout\":\"$LAYOUT\",\"global_seqs\":$SEQS,\"mtp_k\":$ARM_K,\"kv\":\"$KVB\",\"extra_env\":\"$XENV\",\"boot\":\"$tag$att\",\"host\":$H,\"node\":\"$NODE_NAME\",\"server_start_unix\":$(date +%s.%N)}" > "$OUT/$NAME/arm-$tag$att-h$H.json"
  setstate "booting $k:$tag:$att"
  log "SERVE_START $NAME/$tag$att overlay=$OV seqs=$SEQS kv=$KVB env=$XENV ${DIAG[*]} pid=$SPID"
}
stop_server() {
  if [ -n "$SPID" ]; then
    kill -TERM -- -"$SPID" 2>/dev/null
    for i in $(seq 1 12); do kill -0 "$SPID" 2>/dev/null || break; sleep 5; done
    kill -KILL -- -"$SPID" 2>/dev/null
  fi
  pkill -9 -f "$SERVE_RE" 2>/dev/null
  for i in $(seq 1 30); do pgrep -f "$SERVE_RE" >/dev/null || break; sleep 2; done
  left=$(pgrep -f "$SERVE_RE" | wc -l)
  sleep 20
  grep -aE "$KEYRE" "$LOGF" | grep -av tpu_pjrt_client | head -600 > "$OUT/$NAME/server-key-$tag$att-h$H.log"
  grep -av tpu_pjrt_client "$LOGF" | tail -200 > "$OUT/$NAME/server-tail-$tag$att-h$H.log"
  log "KEYCHECK $NAME/$tag$att lines=$(wc -l < "$LOGF") pjrt=$(grep -ac tpu_pjrt_client "$LOGF") left=$left $(grep -a -m1 -o 'HILLCLIMB .*' "$LOGF" | cut -c1-600) | $(grep -a -m1 -o 'HILLCLIMB_ENV.*' "$LOGF" | cut -c1-900) | $(grep -a -m1 -o 'Ragged A2A MoE capacity.*' "$LOGF" | cut -c1-160) | $(grep -a -m2 -oE '[A-Z]+( \+ host)? KV cache size: [0-9,]+ tokens|Maximum concurrency for [0-9,]+ tokens per request: [0-9.]+x' "$LOGF" | sort -u | tr '\n' ' ')"
  if [ "$tag" = A ]; then
    # Sampling-fallback counts summed over this host's workers at the last logged step, for host 0's
    # ROW line (interleaved worker output may drop the line's worker prefix, so lines are not keyed by it).
    grep -a -v tpu_pjrt_client "$LOGF" | grep -aoE 'SYNTHETIC_DECODE_SAMPLING_FALLBACK load_call=[0-9]+ calls=[0-9]+ fallbacks=[0-9]+' | awk -v h="h$H" '{split($2, l, "="); split($3, c, "="); split($4, f, "="); if (l[2] + 0 > last) {last = l[2] + 0; calls = 0; fb = 0; n = 0} if (l[2] + 0 == last) {calls += c[2]; fb += f[2]; n++}} END {if (n) print h, calls, fb}' > "/tmp/st/sfb-$NAME-$tag$att" 2>/dev/null
  fi
  gzip -1 -c "$LOGF" > "$OUT/$NAME/server-$tag$att-h$H.log.gz" && rm -f "$LOGF"
  if [ "$tag" = A ] && [ -d "$D/xprof-$tag$att" ]; then
    (cd "$D" && find "xprof-$tag$att" -name '*.xplane.pb' -exec ls -la {} \;) > "$OUT/$NAME/xprof-list-$tag$att-h$H.txt" 2>&1
    keep=(); : > "/tmp/st/trace-$NAME-$tag$att"
    while IFS= read -r f; do
      r=$(echo "$f" | sed -nE 's#.*/rank([0-9]+)_[^/]*\.xplane\.pb$#\1#p; s#.*/rank_([0-9]+)/.*\.xplane\.pb$#\1#p' | head -1)
      for want in $TRACE_KEEP; do [ "$r" = "$want" ] && keep+=("$f"); done
    done < <(cd "$D" && find "xprof-$tag$att" -name '*.xplane.pb')
    cp "/tmp/st/trace-$NAME-$tag$att" "$OUT/$NAME/trace-summary-$tag$att-h$H.txt"
    if [ ${#keep[@]} -gt 0 ]; then (cd "$D" && tar -cf "$OUT/$NAME/xprof-$tag$att-h$H.tar" "${keep[@]}"); fi
    log "XPROF $NAME/$tag$att files=$(wc -l < "$OUT/$NAME/xprof-list-$tag$att-h$H.txt") summarized=$(wc -l < "/tmp/st/trace-$NAME-$tag$att") kept=${#keep[@]} $(du -sh "$D/xprof-$tag$att" | cut -f1)"
    rm -rf "$D/xprof-$tag$att"
  fi
  SPID=""
}
host_loop() {
  local cur="" misses=0 exited=0 p key it=0
  SPID=""
  while :; do
    it=$((it + 1))
    if [ -n "$SPID" ] && [ $exited = 0 ] && [ $((it % 150)) = 0 ]; then
      log "PROGRESS $cur lines=$(wc -l < "$LOGF") last: $(grep -av tpu_pjrt_client "$LOGF" | tail -1 | cut -c1-220)"
    fi
    p=$(phase)
    if [ -z "$p" ]; then
      misses=$((misses + 1))
      if [ $misses -gt 900 ]; then log "FATAL: phase server unreachable for 30 min"; stop_server; exit 1; fi
      sleep 2; continue
    fi
    misses=0
    case "$p" in
      done) [ -n "$SPID" ] && stop_server; setstate done; log "HOST_DONE"; return 0 ;;
      *:run)
        key=${p%:run}
        if [ "$key" != "$cur" ]; then
          [ -n "$SPID" ] && stop_server
          IFS=: read -r k tag att <<< "$key"
          start_server; cur=$key; exited=0
        fi ;;
      *:stop)
        key=${p%:stop}
        if [ "$key" = "$cur" ] && [ "$(cat /tmp/st/state)" != "stopped $key" ]; then
          stop_server; setstate "stopped $key"; log "STOPPED $key"
        fi ;;
    esac
    if [ -n "$SPID" ] && [ $exited = 0 ] && ! kill -0 "$SPID" 2>/dev/null; then
      wait "$SPID"; rc=$?
      ti=$(grep -acE 'START_SESSION failed|PjRtClient is not initialized|MaybeInitializeSliceBuilder failed' "$LOGF")
      setstate "exited $cur rc=$rc tpuinit=$ti"; exited=1
      log "SERVER_EXITED $cur rc=$rc tpuinit=$ti"
      grep -av tpu_pjrt_client "$LOGF" | grep -aE "Error|error|Traceback|RESOURCE_EXHAUSTED|OOM|Killed" | tail -30
    fi
    sleep 2
  done
}
mkdir -p /tmp/st && setstate idle
if [ "$H" != 0 ]; then
  (cd /tmp/st && exec python3 -m http.server $STATE_PORT --bind :: >/dev/null 2>&1) &
  host_loop; rc=$?
  log "ALL_PHASES_DONE rc=$rc"; sleep 60; exit $rc
fi
# ---- host 0: prompts, phase server, client and phase driver ----
FIRST_OV=$(echo "$ARMS" | awk '{print $1}' | cut -d: -f2)
(cd "/root/ov/$FIRST_OV/docs/native-vllm-decode-20261030" && python3 make_prompts.py --model "$MODEL_PATH" --output /root/prompts.json) >/tmp/prompts.log 2>&1 || { cat /tmp/prompts.log; fatal "prompt generation failed"; }
export NATIVE_BENCH_DATASET=/root/prompts.json
log "PROMPTS $(tail -1 /tmp/prompts.log)"
mkdir -p /tmp/phase && printf wait > /tmp/phase/phase
(cd /tmp/phase && exec python3 -m http.server $PHASE_PORT --bind :: >/dev/null 2>&1) &
(cd /tmp/st && exec python3 -m http.server $STATE_PORT --bind :: >/dev/null 2>&1) &
host_loop & HLPID=$!
setphase() { printf %s "$1" > /tmp/phase/phase.tmp && mv /tmp/phase/phase.tmp /tmp/phase/phase; log "PHASE $1"; }
hstate() { curl -sf --max-time 5 "http://$1:$STATE_PORT/state" 2>/dev/null; }
health() { curl -sf --max-time 5 "http://$1:$NATIVE_HTTP_PORT/health" >/dev/null 2>&1; }
running_total() {
  local s=0 v
  for ip in "${IPS[@]}"; do
    v=$(curl -s --max-time 5 "http://$ip:$NATIVE_HTTP_PORT/metrics" 2>/dev/null | awk '/^vllm:num_requests_running[{ ]/ {s+=$NF} END {printf "%d", s}')
    s=$((s + ${v:-0}))
  done
  echo $s
}
for t in $(seq 1 360); do
  n=0; for ip in "${IPS[@]}"; do [ "$(hstate $ip)" = idle ] && n=$((n + 1)); done
  [ $n = $NHOST ] && break; sleep 5
done
[ $n = $NHOST ] || fatal "only $n of $NHOST hosts ready for phases"
for _gp in $(echo $ARMS | tr ' +' '\n\n' | sed -n 's#^MODEL_PATH=\(/exos/gcs/.*\)#\1#p' | sort -u); do
  # EXOS: the real-weight arms read the checkpoint through the GCS mount; a missing mount or IAM fails here in seconds.
  _gs=$(ls "$_gp"/*.safetensors 2>/dev/null | head -1)
  _t0=$(date +%s.%N); _rd=$(timeout 300 dd if="$_gs" of=/dev/null bs=16M count=64 2>&1 | tail -1); _t1=$(date +%s.%N)
  log "GCS_PREFLIGHT $_gp files=$(ls "$_gp" 2>/dev/null | wc -l) shard=$(basename "${_gs:-none}") read_1GiB_s=$(python3 -c "print(round($_t1 - $_t0, 2))") dd=[$_rd]"
done
log "ALL_HOSTS_IDLE"
clean_run() {
  local R=$D/B$att; mkdir -p "$R"
  local CENV; read -r -a CENV <<< "$(echo "$XENV" | tr '+' ' ')"
  local BT; BT=$(echo "$XENV" | tr '+' '\n' | sed -n 's/^BENCH_TIMEOUT=//p' | tail -1); BT=${BT:-1200}
  env "${CENV[@]}" LAYOUT=$LAYOUT GLOBAL_SEQS=$SEQS NATIVE_BENCH_OUTPUT_DIR=$R timeout "$BT" python3 "$BUNDLE/hillclimb/bench_sweep.py" --stage "$NAME" --input 131072 --output 1024 --arrival-interval 0.25 > "$R/bench.log" 2>&1
  local rc=$?
  log "RUN_DONE $NAME/B$att rc=$rc $(grep -a '^SUMMARY' "$R/bench.log" | cut -c1-2500)"
  [ $rc = 0 ] || tail -20 "$R/bench.log"
  cp -r "$R" "$OUT/$NAME/" 2>/dev/null
  if [ -n "$GREEDY_ARMS" ] && echo " $GREEDY_ARMS " | grep -q " $NAME "; then
    # Greedy run on the same server, after the timed run: the digest of every request's token ids (bench_sweep.py
    # BENCH_SAVE_IDS), equal between arms whose outputs are bitwise equal.
    local G=$D/G$att; mkdir -p "$G"
    env "${CENV[@]}" BENCH_TEMPERATURE=0 BENCH_TOP_P= BENCH_TOP_K= BENCH_SAVE_IDS=1 LAYOUT=$LAYOUT GLOBAL_SEQS=$SEQS NATIVE_BENCH_OUTPUT_DIR=$G timeout "$BT" python3 "$BUNDLE/hillclimb/bench_sweep.py" --stage "$NAME-greedy" --input 131072 --output "$GREEDY_OUTPUT" --arrival-interval 0.25 > "$G/bench.log" 2>&1
    local grc=$?
    log "GREEDY_CHECK $NAME/B$att rc=$grc $(python3 -I -c 'import json, sys; s = json.load(open(sys.argv[1])); print("ids_sha256=%s exact=%s output=%s sampling=%s" % (s.get("ids_sha256"), s.get("all_exact_output"), s["parameters"]["output"], json.dumps(s.get("sampling"))))' "$G/$NAME-greedy.summary.json" 2>&1 | tail -1)"
    [ $grc = 0 ] || tail -20 "$G/bench.log"
    cp -r "$G" "$OUT/$NAME/" 2>/dev/null
  fi
}
trace_run() {
  local R=$D/A$att ok=0 t_all=0 w0 r p0 p1 p2 p3 pids
  mkdir -p "$R"
  local CENV; read -r -a CENV <<< "$(echo "$XENV" | tr '+' ' ')"
  env "${CENV[@]}" LAYOUT=$LAYOUT GLOBAL_SEQS=$SEQS NATIVE_BENCH_OUTPUT_DIR=$R timeout 2400 python3 "$BUNDLE/hillclimb/bench_sweep.py" --stage "$NAME-trace" --input 131072 --output 1024 --arrival-interval 0.25 > "$R/bench.log" 2>&1 &
  local BPID=$!
  w0=$(date +%s)
  while [ $(( $(date +%s) - w0 )) -lt 900 ]; do
    r=$(running_total)
    if [ "${r:-0}" -ge "$SEQS" ]; then ok=$((ok + 1)); [ "$t_all" = 0 ] && t_all=$(date +%s.%N); [ $ok -ge 2 ] && break; else ok=0; t_all=0; fi
    kill -0 $BPID 2>/dev/null || break
    sleep 0.5
  done
  sleep 3
  p0=$(date +%s.%N); pids=()
  for ip in "${IPS[@]}"; do curl -s -o /dev/null -w '%{http_code}' -X POST --max-time 600 "http://$ip:$NATIVE_HTTP_PORT/start_profile" > "$R/start-code-$ip" & pids+=($!); done
  wait "${pids[@]}"; p1=$(date +%s.%N)
  sleep "$TRACE_S"
  p2=$(date +%s.%N); pids=()
  for ip in "${IPS[@]}"; do curl -s -o /dev/null -w '%{http_code}' -X POST --max-time 1800 "http://$ip:$NATIVE_HTTP_PORT/stop_profile" > "$R/stop-code-$ip" & pids+=($!); done
  wait "${pids[@]}"; p3=$(date +%s.%N)
  echo "{\"start_call\":[$p0,$p1],\"stop_call\":[$p2,$p3],\"trace_s\":$TRACE_S,\"all_running_since\":$t_all,\"running_at_stop\":$(running_total),\"start_codes\":\"$(cat $R/start-code-* | tr '\n' ' ')\",\"stop_codes\":\"$(cat $R/stop-code-* | tr '\n' ' ')\"}" > "$R/profile_window.json"
  log "PROFILE $NAME/A$att $(cat $R/profile_window.json)"
  # Let every request finish, so each worker logs its sampling-fallback count at 1000 steps.
  wait $BPID 2>/dev/null
  log "TRACE_RUN_DONE $NAME/A$att $(grep -a '^SUMMARY' "$R/bench.log" | cut -c1-300)"
}
row() {  # merge the arm's RESULT with every host's trace summaries and sampling-fallback counts
  local res=$1 att=$2 ip tr sf
  tr=/tmp/trace-all-$NAME; sf=/tmp/sfb-all-$NAME; : > "$tr"; : > "$sf"
  for ip in "${IPS[@]}"; do
    curl -sf --max-time 10 "http://$ip:$STATE_PORT/trace-$NAME-A$att" >> "$tr" 2>/dev/null
    curl -sf --max-time 10 "http://$ip:$STATE_PORT/sfb-$NAME-A$att" >> "$sf" 2>/dev/null
  done
  python3 - "$res" "$tr" "$sf" "$NAME" <<'PYEOF'
import json, statistics, sys
res = json.loads(sys.argv[1]) if sys.argv[1] else {}
res.setdefault("arm", sys.argv[4])
sums = []
for line in open(sys.argv[2]):
    try:
        sums.append(json.loads(line.split(" ", 1)[1]))
    except (IndexError, ValueError):
        pass
calls = fb = 0
for line in open(sys.argv[3]):
    p = line.split()
    if len(p) == 3 and p[1].isdigit() and p[2].isdigit():
        calls += int(p[1]); fb += int(p[2])
fbs = [s["capacity_fallbacks_per_step"] for s in sums if s.get("capacity_fallbacks_per_step") is not None]
sh = [s["exchange_share"] for s in sums if s.get("exchange_share") is not None]
res.update(trace_ranks=len(sums), capacity_fallbacks_per_step_max=max(fbs) if fbs else None,
           exchange_share_median=round(statistics.median(sh), 4) if sh else None,
           exchange_share_max=max(sh) if sh else None,
           sampling_fallbacks=f"{fb}/{calls}" if calls else None)
print("ROW " + json.dumps(res), flush=True)
PYEOF
}
resolve_max() {  # resolve_max K: write the max arm's spec from the last measured arm
  local spec; spec=$(echo $ARMS | tr ' ' '\n' | sed -n "$(( $1 + 1 ))p")
  python3 - "$spec" "$LAST_RESULT" "$LAST_SEQS" "$LAST_KVB" "$ENGINES" <<'PYEOF'
import json, sys
spec, res, seqs, kvb, engines = sys.argv[1:6]
name, ov, _, _, env = (spec.split(":", 4) + [""])[:5]
try:
    free = json.loads(res)["true_free_gib_min"]
    n0, kvb = int(seqs) // int(engines), int(kvb)
except (ValueError, KeyError, TypeError):
    print("SKIP no measured reference arm with a memory log"); sys.exit()
k = next((int(x[6:]) for x in env.split("+") if x.startswith("MTP_K=")), 3)
# KV blocks per 128K request: 61 attention + 3 GDN groups x (k + 1) state blocks, or x 2 with
# two-slot checkpoints (73 / 67 at k = 3); the reference arm is taken to share the setting.
per = 61 + 3 * (2 if "TPU_GDN_TWO_SLOT_CKPT=1" in env.split("+") and k >= 2 else k + 1)
block = kvb // (per * n0 + 2)
gib = 2**30
best = n0
for n in range(n0 + 1, 4 * n0):
    left = free - per * block * (n - n0) / gib
    zero = (per * n + 2) * block / 24 / gib  # one raw KV tensor, copied by the first-request zero
    if left >= 0.4 and left + 1.0 >= zero + 0.2:
        best = n
if best <= n0:
    print(f"SKIP no headroom above {n0}/engine (true free {free:.2f} GiB)"); sys.exit()
env = "+".join([x for x in env.split("+") if x and not x.startswith("MNBT=")] + [f"MNBT={best * (k + 1)}"])
print(f"{name}:{ov}:{best * int(engines)}:{(per * best + 2) * block}:{env}")
PYEOF
}
LAST_RESULT=""; LAST_SEQS=""; LAST_KVB=""
for k in $(seq 0 $((NARMS - 1))); do
  arm_fields "$k"
  if [ "$SEQS" = max ]; then
    mspec=$(resolve_max "$k")
    case "$mspec" in
      SKIP*) log "ROW {\"arm\":\"$NAME\",\"skipped\":\"${mspec#SKIP }\"}"; continue ;;
    esac
    printf %s "$mspec" > "/tmp/phase/arm-$k"; arm_fields "$k"
    log "MAX_ARM $NAME resolved seqs=$SEQS kv=$KVB env=$XENV"
  fi
  D=/root/runs/$NAME; mkdir -p "$D" "$OUT/$NAME"
  BUNDLE=/root/ov/$OV/docs/native-vllm-decode-20261030
  log "ARM_START $NAME overlay=$OV layout=$LAYOUT seqs=$SEQS k=$ARM_K kv=$KVB env=$XENV"
  TAGS="B"; RESULT_JSON=""; ROWED=0
  if [ "$TRACE" = 1 ] && { [ -z "$TRACE_ARMS" ] || echo " $TRACE_ARMS " | grep -q " $NAME "; }; then TAGS="B A"; fi
  for tag in $TAGS; do
    att=1
    while :; do
      key=$k:$tag:$att
      # ARM_BOOT_TIMEOUT in the arm env overrides the job-level BOOT_TIMEOUT for this arm (a warmup hang costs only it).
      ABT=$(echo "$XENV" | tr '+' '\n' | sed -n 's/^ARM_BOOT_TIMEOUT=//p' | tail -1); ABT=${ABT:-$BOOT_TIMEOUT}
      setphase "$key:run"; t0=$(date +%s); ready=0; failed=""
      while [ $(( $(date +%s) - t0 )) -lt "$ABT" ]; do
        n=0; for ip in "${IPS[@]}"; do health "$ip" && n=$((n + 1)); done
        [ $n = $NHOST ] && { ready=1; break; }
        failed=""; for ip in "${IPS[@]}"; do s=$(hstate "$ip"); case "$s" in "exited $key "*) failed="$failed [$ip $s]" ;; esac; done
        [ -n "$failed" ] && break
        sleep 10
      done
      if [ $ready = 1 ]; then
        log "ARM_READY $NAME/$tag$att boot=$(( $(date +%s) - t0 ))s $(grep -aoE '[A-Z]+( \+ host)? KV cache size: [0-9,]+ tokens|Maximum concurrency for [0-9,]+ tokens per request: [0-9.]+x|Ragged A2A MoE (mesh|armed|capacity)[^\"]{0,100}|LM head stored[^\"]{0,60}|Batched RPA (verify block|one-query draft steps)[^\"]{0,90}' $D/server-$tag$att-h0.log | grep -v pjrt | sort -u | head -8 | tr '\n' ' ')"
        if [ "$tag" = B ]; then clean_run; else trace_run; fi
      else
        log "ARM_BOOT_FAILED $NAME/$tag$att after=$(( $(date +%s) - t0 ))s failed=$failed"
      fi
      setphase "$key:stop"
      for t in $(seq 1 240); do
        n=0; for ip in "${IPS[@]}"; do [ "$(hstate $ip)" = "stopped $key" ] && n=$((n + 1)); done
        [ $n = $NHOST ] && break; sleep 5
      done
      log "ALL_STOPPED $key hosts=$n"
      if [ $ready = 1 ] && [ "$tag" = B ] && [ -f "$OUT/$NAME/server-B$att-h0.log.gz" ]; then
        RESULT_JSON=$(python3 -I "$BUNDLE/hillclimb/arm_result.py" --arm "$NAME" --chips "$CHIPS" --summary "$D/B$att/$NAME.summary.json" --log "$OUT/$NAME/server-B$att-h0.log.gz" 2>&1 | grep -a '^RESULT ' | cut -c8-)
        log "RESULT $RESULT_JSON"
        case "$RESULT_JSON" in *true_free_gib_min*) LAST_RESULT=$RESULT_JSON; LAST_SEQS=$SEQS; LAST_KVB=$KVB ;; esac
      fi
      if [ $ready = 1 ] && [ "$tag" = A ]; then row "$RESULT_JSON" "$att" | while IFS= read -r l; do log "$l"; done; ROWED=1; fi
      if [ $ready != 1 ] && [ $att = 1 ] && echo "$failed" | grep -q 'tpuinit=[1-9]'; then
        log "ARM_RETRY $NAME/$tag after TPU-init failure"; att=2; sleep 90; continue
      fi
      break
    done
    if [ "$tag" = B ] && [ $ready != 1 ]; then log "ROW {\"arm\":\"$NAME\",\"failed\":\"boot\",\"detail\":\"$(echo "$failed" | tr -d '"' | cut -c1-200)\"}"; ROWED=1; break; fi
  done
  if [ $ROWED != 1 ]; then
    if [ -n "$RESULT_JSON" ]; then log "ROW $RESULT_JSON"; else log "ROW {\"arm\":\"$NAME\",\"failed\":\"no result\"}"; fi
  fi
  cp -r "$D"/. "$OUT/$NAME/" 2>/dev/null
  log "ARM_SAVED $NAME $(du -sh "$OUT/$NAME" | cut -f1)"
  rm -rf "$D"
done
setphase done
wait $HLPID
log "ALL_ARMS_DONE"; sleep 60
