# Copyright 2026 Google LLC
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
# The container script of q38pb-prefill.libsonnet, which substitutes its template values. Lint: the placeholders
# hold quotes (SC2089, SC2090); space-separated lists and flag groups split on purpose (SC2086); each
# `A && B || C` line means "C unless A and B" (SC2015); `done` is also the name of the last phase (SC1010).
# shellcheck disable=SC1010,SC2015,SC2086,SC2089,SC2090
set -o pipefail
: "${CDK_OUTPUT_DIR:=/tmp/cdk-outputs}"; mkdir -p "$CDK_OUTPUT_DIR"
# Qwen3.8 92-layer dummy-weight PREFILL runs of vllm-torchtpu on one Exos slice: STACK=b78 (b78ca1156 overlay on the
# c67527fd8 CI image) or STACK=main (the frontier branch overlay on its origin/main base's CI image); workloads, arms
# and inputs: the header of q38pb-prefill.exos.jsonnet. One engine over the whole slice (vLLM mp backend, --nnodes =
# hosts); the arms run one after another. Built on an earlier Exos prefill harness (its Exos mechanics are kept;
# deviations from it are marked q38pb).
OUT="$CDK_OUTPUT_DIR"; H="${TPU_WORKER_ID:-}"; [ -n "$H" ] || { echo "no TPU_WORKER_ID"; exit 1; }
[ "$H" = "${JOBSET_JOB_INDEX:-}" ] || { echo "TPU_WORKER_ID=$H != JobSet job index ${JOBSET_JOB_INDEX:-}"; sleep 30; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] h$H $*"; }
fatal() { log "FATAL: $*"; sleep 30; exit 1; }
[ "${EXOS_POOL_PLATFORM:-ghostfish}" = ghostfish ] || fatal "needs EXOS_POOL_PLATFORM=ghostfish, got $EXOS_POOL_PLATFORM"
case "${LD_PRELOAD:-}" in *exos_ipv6_preload.so*) ;; *) fatal "IPv6 preload shim missing" ;; esac
ARMS='{{ .ARMS | default "pp4pcp8 pcp16tp2" }}'
OVERLAY='{{ .OVERLAY | default "" }}'
WHEELS='{{ .WHEELS | default "" }}'
MODELS='{{ .MODELS | default "" }}'
TOOLS='{{ .TOOLS | default "" }}'
WORKLOADS='{{ .WORKLOADS | default "w2 w1" }}'
CONCS='{{ .CONCS | default "1 2 4 8 16 32 64" }}'
NMULT='{{ .NMULT | default "16" }}'
NMIN='{{ .NMIN | default "64" }}'
MAXSEQS='{{ .MAXSEQS | default "64" }}'
SEED='{{ .SEED | default "4242" }}'
BOOT_TIMEOUT='{{ .BOOT_TIMEOUT | default "5400" }}'
TPU_VMODULE_SERVE='{{ .TPU_VMODULE | default "tpu_pjrt_client=1,fa4=1" }}'
CLIENT='{{ .CLIENT | default "ids" }}'
PROF='{{ .PROF | default "0" }}'
PROF_CONC='{{ .PROF_CONC | default "16" }}'
PROF_N='{{ .PROF_N | default "96" }}'
PROF_DELAY='{{ .PROF_DELAY | default "15" }}'
PROF_S='{{ .PROF_S | default "5" }}'
EXPECT_VLLM='{{ .EXPECT_VLLM | default "" }}'
EXPECT_JAX='{{ .EXPECT_JAX | default "" }}'
EXPECT_TORCH_TPU='{{ .EXPECT_TORCH_TPU | default "0.3.0.dev20261231200816" }}'
EXPECT_LIBTPU='{{ .EXPECT_LIBTPU | default "0.0.56.dev20261231" }}'
SC_OFFLOAD='{{ .SC_OFFLOAD | default "67108864" }}'
STACK='{{ .STACK | default "b78" }}'
# q38pb: a NODE_ORDER=auto arm with stages of several hosts and no earlier arm's placement map that decodes boots in
# worker order and takes its order from its own placement; when that does not decode either (placement.py), 0 skips
# the arm (and later such auto arms before they boot) and 1 keeps it running in worker order.
AUTO_ORDER_FALLBACK='{{ .AUTO_ORDER_FALLBACK | default "0" }}'
# q38pb: the image's source commit (the overlay's base; the recipe checks the image tag holds it); the overlay gate
# below checks it by content against the stack's expected diff.
IMAGE_SRC_COMMIT='{{ .IMAGE_SRC_COMMIT | default "" }}'
case "$STACK" in b78) OVDIFF_NAME=expected_ovdiff.txt ;; main) OVDIFF_NAME=expected_ovdiff.main.txt ;; *) fatal "STACK=$STACK (b78 or main)" ;; esac
[ -n "$IMAGE_SRC_COMMIT" ] || fatal "IMAGE_SRC_COMMIT is empty"
# q38pb: host count and topology from the recipe (SLICE=4x4 -> 4 hosts / 2x2x4, SLICE=2x4x4 -> 8 hosts / 2x4x4).
NHOST="${Q38PB_NHOST:-}"; SLICE_TOPO="${Q38PB_SLICE_TOPOLOGY:-}"
case "$NHOST:$SLICE_TOPO" in 4:2x2x4|8:2x4x4) ;; *) fatal "unsupported slice: Q38PB_NHOST=$NHOST Q38PB_SLICE_TOPOLOGY=$SLICE_TOPO (4:2x2x4 or 8:2x4x4)" ;; esac
[ "$H" -lt "$NHOST" ] || fatal "TPU_WORKER_ID=$H outside the $NHOST-host slice"
# q38pb: the chip grid (x,y,z) libtpu numbers chips over (x fastest) and the chips each host holds.
CHIP_DIMS=${SLICE_TOPO//x/,}; CHIPS_PER_HOST=$(( $(echo "$CHIP_DIMS" | tr ',' '*') / NHOST ))
if [ -n "${TPU_WORKER_HOSTNAMES:-}" ]; then
  NWORKERS=$(echo "$TPU_WORKER_HOSTNAMES" | tr ',' '\n' | grep -c .)
  [ "$NWORKERS" = "$NHOST" ] || fatal "the runner lists $NWORKERS workers (TPU_WORKER_HOSTNAMES), the recipe expects $NHOST hosts"
else
  log "WARN TPU_WORKER_HOSTNAMES is unset: the host count is not cross-checked"
fi
API_PORT=18000; PHASE_PORT=17000; STATE_PORT=17001
[ -n "$OVERLAY" ] && [ -n "$WHEELS" ] && [ -n "$MODELS" ] && [ -n "$TOOLS" ] || fatal "OVERLAY, WHEELS, MODELS and TOOLS are required"
case "$BOOT_TIMEOUT" in ''|*[!0-9]*) fatal "BOOT_TIMEOUT=$BOOT_TIMEOUT is not a number of seconds" ;; esac
log "BOOT pod=$(hostname) slice=$SLICE_TOPO hosts=$NHOST stack=$STACK image=${Q38PB_IMAGE:-?} image_src=$IMAGE_SRC_COMMIT arms=$ARMS workloads=$WORKLOADS concs=$CONCS nmult=$NMULT nmin=$NMIN maxseqs=$MAXSEQS client=$CLIENT prof=$PROF"
log "EXOS_ENV pool=${EXOS_POOL_PLATFORM:-}/${EXOS_POOL_SLICE:-}/${EXOS_POOL_HOSTS:-} worker_hostnames=${TPU_WORKER_HOSTNAMES:-} chips_per_host=${TPU_CHIPS_PER_HOST_BOUNDS:-} host_bounds=${TPU_HOST_BOUNDS:-} accel_type=${TPU_ACCELERATOR_TYPE:-} cpus=$(nproc) mem=$(free -g | awk '/Mem:/{print $2}')G shm=$(df -h /dev/shm | awk 'NR==2{print $2}') node=${NODE_NAME:-}"
# EXOS: the runner's overlay rootfs cannot remove directories of image layers (rmdir -> EIO), so pip / uv cannot
# uninstall the image's torch_tpu and libtpu: the nightly wheels go to their own directory, first on sys.path.
pip install --no-deps --target /root/wheel-site $WHEELS >/tmp/pip.log 2>&1 || { tail -20 /tmp/pip.log; fatal "wheel install failed"; }
echo 'import sys; sys.path.insert(0, "/root/wheel-site")' > "$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/000-wheel-site.pth"
# The branch's source tree replaces the image's (same layout as the image's PYTHONPATH).
mkdir -p /root/ov && tar --no-same-owner -xzf "$OVERLAY" -C /root/ov || fatal "overlay extract failed"
export PYTHONPATH=/root/ov/src:/workspace/vllm-torchtpu
log "TPU_LIBRARY_PATH was ${TPU_LIBRARY_PATH:-unset}"
export TPU_LIBRARY_PATH=/root/wheel-site/libtpu/libtpu.so
# q38pb: every model tarball, one directory each, named like the tarball (<dir>.tgz holds <dir>/; the recipe checks
# MODEL= against the tarball names at render time); an arm picks one with MODEL=<dir> (default the first, which is
# also the client tokenizer: the dummy checkpoints share one tokenizer).
mkdir -p /root/models; MODEL_DIRS=""
for t in $MODELS; do
  top=$(tar -tzf "$t" 2>/dev/null | head -1 | cut -d/ -f1)
  [ -n "$top" ] || fatal "cannot list model tarball $t"
  base=$(basename "$t"); base=${base%.tgz}; base=${base%.tar.gz}
  [ "$top" = "$base" ] || fatal "model tarball $t holds $top/, not $base/ (MODEL= names a tarball's directory)"
  case " $MODEL_DIRS " in *" $top "*) fatal "two model tarballs hold $top" ;; esac
  tar --no-same-owner -xzf "$t" -C /root/models || fatal "model extract failed: $t"
  [ -f "/root/models/$top/config.json" ] || fatal "no config.json in $t ($top)"
  MODEL_DIRS="${MODEL_DIRS:+$MODEL_DIRS }$top"
done
CLIENT_TOK=/root/models/${MODEL_DIRS%% *}
IMG_SHA=$(git -C /workspace/vllm-torchtpu rev-parse HEAD 2>/dev/null || echo unknown)
log "OVERLAY $(basename "$OVERLAY") sha=$(sha256sum "$OVERLAY" | cut -c1-16) image_src=$IMG_SHA models=$MODEL_DIRS config_sha=$(for m in $MODEL_DIRS; do printf '%s:%s ' "$m" "$(sha256sum "/root/models/$m/config.json" | cut -c1-12)"; done)"
# q38pb: overlay gate. The image must be IMAGE_SRC_COMMIT (by git when the image has its .git, always by content):
# the files the overlay changes under src/vllm_torchtpu must be exactly the stack's list (tools/expected_ovdiff.txt
# for b78, tools/expected_ovdiff.main.txt for main; tools/mk_expected_ovdiff.sh writes them).
case "$IMG_SHA" in
  unknown) log "IMAGE_SRC no git revision in the image; checked by content" ;;
  "$IMAGE_SRC_COMMIT") ;;
  *) fatal "image source is $IMG_SHA, not $IMAGE_SRC_COMMIT" ;;
esac
[ -f "$TOOLS/$OVDIFF_NAME" ] || fatal "no $OVDIFF_NAME in TOOLS for STACK=$STACK"
python3 -I "$TOOLS/ovgate.py" /workspace/vllm-torchtpu /root/ov "$TOOLS/$OVDIFF_NAME" > /tmp/ovgate.log 2>&1; rc=$?
while IFS= read -r l; do log "$l"; done < /tmp/ovgate.log
[ $rc = 0 ] || fatal "overlay gate failed: the image source is not $IMAGE_SRC_COMMIT or the overlay is not the tree $OVDIFF_NAME describes"
python3 - <<'PY' || fatal "version check failed"
import hashlib, importlib.metadata as md, importlib.util as u, os, re
# Located, not imported: no TPU runtime starts in this process.
tt, lt, vt = (u.find_spec(m).origin for m in ("torch_tpu", "libtpu", "vllm_torchtpu"))
so = os.path.join(os.path.dirname(lt), "libtpu.so")
data = open(so, "rb").read()
cl = re.search(rb"changelist[ :=]*(\d{6,})", data)
print("NIGHTLY_FINGERPRINT torch_tpu=%s (%s) libtpu=%s cl=%s so_sha256=%s vllm_torchtpu=%s" % (
    md.version("torch_tpu"), os.path.dirname(tt), md.version("libtpu"),
    cl.group(1).decode() if cl else "?", hashlib.sha256(data).hexdigest()[:16], vt), flush=True)
assert tt.startswith("/root/wheel-site/") and lt.startswith("/root/wheel-site/"), (tt, lt)
assert vt.startswith("/root/ov/src/"), vt
PY
ver() { python3 -c "import importlib.metadata as m; print(m.version('$1'))" 2>/dev/null; }
V_VLLM=$(ver vllm); V_JAX=$(ver jax); V_JAXLIB=$(ver jaxlib); V_TT=$(ver torch_tpu); V_LT=$(ver libtpu)
VERS="vllm=$V_VLLM vllm_torchtpu_src=$IMG_SHA+overlay torch_tpu=$V_TT torch=$(ver torch) libtpu=$V_LT jax=$V_JAX jaxlib=$V_JAXLIB transformers=$(ver transformers) python=$(python3 -V 2>&1 | cut -d' ' -f2)"
log "VERSIONS $VERS"; echo "$VERS" > "$OUT/versions-h$H.txt"
# q38pb: version gate (the stack this baseline is defined on).
BADV=""
case "$V_VLLM" in "$EXPECT_VLLM"|"$EXPECT_VLLM"+*) ;; *) BADV="$BADV vllm=$V_VLLM(want $EXPECT_VLLM*)" ;; esac
[ "$V_JAX" = "$EXPECT_JAX" ] || BADV="$BADV jax=$V_JAX(want $EXPECT_JAX)"
[ "$V_JAXLIB" = "$EXPECT_JAX" ] || BADV="$BADV jaxlib=$V_JAXLIB(want $EXPECT_JAX)"
[ "$V_TT" = "$EXPECT_TORCH_TPU" ] || BADV="$BADV torch_tpu=$V_TT(want $EXPECT_TORCH_TPU)"
[ "$V_LT" = "$EXPECT_LIBTPU" ] || BADV="$BADV libtpu=$V_LT(want $EXPECT_LIBTPU)"
[ -z "$BADV" ] || fatal "VERSIONS gate:$BADV"
# q38pb: every arm validated (layout vs host count, MoE preset vs checkpoint format, keys) before any boot, on every
# host; /root/plan/arm<K>.{sh,env,unset,flags} hold each arm's settings, cells.w2 / cells.w1 the prompt cells.
python3 -I "$TOOLS/q38pb_plan.py" --arms "$ARMS" --nhost "$NHOST" --models-root /root/models --models "$MODEL_DIRS" \
  --workloads "$WORKLOADS" --concs "$CONCS" --nmult "$NMULT" --nmin "$NMIN" --maxseqs "$MAXSEQS" --client "$CLIENT" --prof "$PROF" \
  --prof-conc "$PROF_CONC" --sc-offload "$SC_OFFLOAD" --stack "$STACK" --src-root /root/ov/src --out /root/plan > /tmp/plan.log 2>&1; rc=$?
while IFS= read -r l; do log "$l"; done < /tmp/plan.log
[ $rc = 0 ] || fatal "arm validation failed (PLAN_ERROR above)"
NARMS=$(cat /root/plan/arms.count)
# EXOS: IPv6 only; the read-only /etc/hosts lists every pod of the JobSet (<jobset>-server-<host>-0). vLLM's
# cross-host ZMQ queues bind and dial VLLM_HOST_IP / --master-addr and set IPv6 only for literals, so both are the
# hosts' IPv6 literals; vllm-torchtpu publishes a resolvable host name for torch_tpu's slice builder.
V6=()
for i in $(seq 0 $((NHOST - 1))); do
  name="${JS_NAME}-server-$i-0.${JS_NAME}"; ip=""
  for t in $(seq 1 900); do ip=$(getent ahostsv6 "$name" | awk '{print $1}' | head -1); [ -n "$ip" ] && break; sleep 2; done
  [ -n "$ip" ] || fatal "cannot resolve host $i"
  V6+=("$ip")
done
MASTER=${V6[0]}; export VLLM_HOST_IP=${V6[$H]}
# EXOS: for an IPv6 VLLM_HOST_IP vllm-torchtpu publishes a host name to torch_tpu's slice builder, taken from
# LWS_LEADER_ADDRESS (worker index 0 = the address itself) before anything else (b78 with #2809: then the local host
# name; main with #4693: then TPU_WORKER_HOSTNAMES[TPU_WORKER_ID], which is unset below, then the local host name).
# The runners' host names do not resolve on their peers, the JobSet pod names in /etc/hosts do. Besides that
# choice, LWS_* feed only log lines (main: TPU info's worker_id, which then reads 0 on every host) and stay out of
# main's compile cache key. --node-rank comes from the arm's NODE_ORDER (default: the worker id); node rank 0 stays
# on worker 0, so MASTER is V6[0] for every arm.
export LWS_LEADER_ADDRESS="${JS_NAME}-server-$H-0.${JS_NAME}" LWS_WORKER_INDEX=0
log "HOSTS v6=$(IFS=,; echo "${V6[*]}") me=$VLLM_HOST_IP hostname=$(hostname) fqdn=$(python3 -c 'import socket; print(socket.getfqdn())') ptr=$(python3 -c 'import socket,sys; print(socket.getnameinfo((sys.argv[1], 0), socket.NI_NAMEREQD)[0])' "$VLLM_HOST_IP" 2>&1 | tail -1) hostname_v6=$(getent ahostsv6 "$(hostname)" | awk '{print $1}' | head -1)"
unset TPU_PROCESS_ADDRESSES TPU_PROCESS_PORT TPU_WORKER_HOSTNAMES TPU_WORKER_ID TPU_NAME MEGASCALE_COORDINATOR_ADDRESS MEGASCALE_PORT MEGASCALE_NUM_SLICES MEGASCALE_SLICE_ID TPU_VISIBLE_CHIPS TPU_VISIBLE_DEVICES
# q38pb: a launcher's slice-builder list or topology would be kept (main #5273) or preferred over the rendezvous and
# the device-count map (2,2,4,2 / 2,4,4,2); the rendezvous derives both.
unset TORCH_TPU_SLICEBUILDER_ADDRESSES TORCH_TPU_TOPOLOGY
# EXOS: one-process-per-host runner identity the Cloud pool does not inject; the servers run one process per TensorCore.
unset TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS CLOUD_TPU_TASK_ID JAX_PLATFORMS PJRT_DEVICE ENABLE_TPUNETD_CLIENT
# Part 2's serving environment minus the MoE switches and LIBTPU_INIT_ARGS (q38pb: those come from each arm's
# presets, /root/plan/arm<K>.env). No pipeline knob is set, so the tree's defaults hold (two-slot buffered hand-off,
# lone-prompt and equal-cost chunks); inherited TPU_PP_* variables are dropped. q38pb: SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES
# pins env_override.py's appended SparseCore all-reduce / all-gather offload thresholds (64 MiB, what the runner's
# TPU_ACCELERATOR_TYPE gives too); env_override appends each only when LIBTPU_INIT_ARGS does not name it, so an
# explicit flag (the FLAGS=gxd preset's 1 MiB all-gather threshold) stays the effective value. q38pb: vLLM's
# engine-ready wait follows BOOT_TIMEOUT, so the two budgets cannot disagree.
export TPU_MULTIHOST_BACKEND=mp VLLM_KV_CACHE_LAYOUT=HND TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1 \
  TPU_PARALLEL_PRECOMPILE=1 TPU_PREMAPPED_BUFFER_SIZE=17179869184 VLLM_DISABLE_COMPILE_CACHE=1 \
  JAX_ENABLE_COMPILATION_CACHE=false TORCHINDUCTOR_AUTOGRAD_CACHE=0 TORCHINDUCTOR_FX_GRAPH_CACHE=0 \
  VLLM_XLA_CHECK_RECOMPILATION=0 VLLM_ENGINE_READY_TIMEOUT_S="$BOOT_TIMEOUT" VLLM_LOGGING_LEVEL=INFO HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 MALLOC_ARENA_MAX=16 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_MMAP_THRESHOLD_=1048576 \
  PYTHONUNBUFFERED=1 TPU_STDERR_LOG_LEVEL=0 TPU_VMODULE="$TPU_VMODULE_SERVE"
if [ -n "$SC_OFFLOAD" ]; then export SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES="$SC_OFFLOAD"; else unset SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES; fi
for v in $(env | grep -oE '^TPU_PP_[A-Z_]+'); do log "WARN inherited pipeline env $v=${!v} dropped"; unset "$v"; done
# Server process pattern assembled at run time: this script's own command line (bash -c) must not match it.
VLLM_BIN=$(command -v vllm); SERVE_RE="bin/vll""m serve|VLL""M::|Engine""Core"
phase() { curl -sf --max-time 5 "http://[$MASTER]:$PHASE_PORT/phase" 2>/dev/null | tr -d '[:space:]'; }
# q38pb: this host's state, also as state-w<worker>, which host 0 reads (the worker in the name: a host answers only
# for itself).
setstate() {
  echo "$*" > /tmp/st/state.tmp && mv /tmp/st/state.tmp /tmp/st/state \
    && cp /tmp/st/state "/tmp/st/state-w$H.tmp" && mv "/tmp/st/state-w$H.tmp" "/tmp/st/state-w$H"
}
logf_of() { echo "/tmp/serve-a$1-$2-h$H.log"; }  # logf_of BOOT NAME: a boot's server log on this host
# q38pb: a BOOT key names one boot of an arm: "K" (the arm's boot) or "Kr1" (its one restart, in the node order host 0
# chose from the arm's own placement: a stage of several hosts was not a chip box, or a NODE_ORDER=auto arm booted in
# worker order on worse boxes than placement.py's order gives). The phase server drives boots (BOOT:run / BOOT:stop)
# and the state servers report them (booting / exited / stopped BOOT); each boot has its own server log, placement
# record, compile caches and master port.
# q38pb: this host's node rank in a boot. ORDER lists the worker of each node rank; NODE_ORDER=auto and every restart
# take the order host 0 published for the boot (order-a<BOOT>: placement.py suggest over a chip placement, or the
# worker order) from its phase server.
node_rank_of() {  # node_rank_of BOOT ORDER -> NR, NODE_ORDER_K (empty NR: no order)
  local order=$2 t i=0 w
  if [ "$order" = auto ] || [ "$1" != "${1%r*}" ]; then
    order=""
    for t in $(seq 1 30); do
      order=$(curl -sf --max-time 5 "http://[$MASTER]:$PHASE_PORT/order-a$1" 2>/dev/null | tr ',' ' ') && [ -n "$order" ] && break
      sleep 2
    done
  fi
  NODE_ORDER_K=$order; NR=""
  for w in $order; do [ "$w" = "$H" ] && NR=$i; i=$((i + 1)); done
  [ "$i" = "$NHOST" ] || NR=""
}
start_server() {  # start_server BOOT (K or Kr1)
  local bk=$1 k=${1%r*} PAR HEADLESS="" WEB="" ARMENV UNSET v MPORT
  # shellcheck disable=SC1090
  . "/root/plan/arm$k.sh"
  LOGF=$(logf_of "$bk" "$A_NAME"); : > "$LOGF"; PLACED=0
  node_rank_of "$bk" "$A_NODE_ORDER"
  if [ -z "$NR" ]; then
    log "SERVE_SKIPPED arm=$k name=$A_NAME: no node rank for worker $H in order '${NODE_ORDER_K}' (NODE_ORDER=$A_NODE_ORDER)"
    SPID=""; setstate "exited $bk rc=97"; return
  fi
  # A restart gets a master port of its own (the arm's boot used 29500 + 10 K).
  MPORT=$((29500 + 10 * k)); [ "$bk" = "$k" ] || MPORT=$((MPORT + 5))
  mapfile -t ARMENV < "/root/plan/arm$k.env"
  UNSET=(); while IFS= read -r v; do [ -n "$v" ] && UNSET+=(-u "$v"); done < "/root/plan/arm$k.unset"
  PROFARGS=()
  if [ "$PROF" = 1 ] && [ "$H" = 0 ]; then
    # Profiler on host 0 only (the remote hosts' start/stop RPCs arrive late); no Python tracer, no stacks.
    PROFDIR=/root/prof/a$k; mkdir -p "$PROFDIR"
    PROFARGS=(--profiler-config.profiler torch --profiler-config.torch_profiler_dir "$PROFDIR"
      --profiler-config.ignore_frontend true --profiler-config.torch_profiler_with_stack false)
    ARMENV+=(HOST_TRACER_LEVEL=2 DEVICE_TRACER_LEVEL=1 PYTHON_TRACER_LEVEL=0)
  fi
  if [ "$A_SERVE_MODEL" != "$A_MODEL" ] && [ ! -f "/root/models/$A_SERVE_MODEL/config.json" ]; then
    # LAYERS=n: the first n layers of the model (num_hidden_layers and layer_types truncated), e.g. a 46-layer model
    # whose pipeline stages match a deeper pipeline's stages on a larger slice.
    rm -rf "/root/models/$A_SERVE_MODEL.tmp" && cp -r "/root/models/$A_MODEL" "/root/models/$A_SERVE_MODEL.tmp" \
      || fatal "cannot copy model $A_MODEL"
    python3 -I - "/root/models/$A_SERVE_MODEL.tmp/config.json" "$A_LAYERS" <<'PY' || fatal "layer override failed for $A_SERVE_MODEL"
import json, sys
path, n = sys.argv[1], int(sys.argv[2])
cfg = json.load(open(path))
text = cfg.get("text_config", cfg)
full = int(text["num_hidden_layers"])
assert 0 < n < full, (n, full)
text["num_hidden_layers"] = n
if "layer_types" in text:
    assert len(text["layer_types"]) == full, (len(text["layer_types"]), full)
    text["layer_types"] = text["layer_types"][:n]
json.dump(cfg, open(path, "w"), indent=2)
kinds = text.get("layer_types", [])
print(f"LAYERS_OVERRIDE {n} of {full} layers, {kinds.count('full_attention')} full attention, "
      f"{kinds.count('linear_attention')} linear attention")
PY
    mv "/root/models/$A_SERVE_MODEL.tmp" "/root/models/$A_SERVE_MODEL" || fatal "cannot place model $A_SERVE_MODEL"
  fi
  PAR="--pipeline-parallel-size $A_PP --tensor-parallel-size $A_TP --prefill-context-parallel-size $A_PCP"
  [ "$NR" != 0 ] && HEADLESS="--headless"
  [ "$NR" = 0 ] && WEB="--host :: --port $API_PORT"
  # Fresh compile caches per arm. EXOS: image-layer directories (e.g. /tmp/torchinductor_root) cannot be removed
  # (rmdir -> EIO, after which the directory is unusable), so each boot (an arm, or its restart) gets cache
  # directories of its own.
  rm -rf /dev/shm/torch_tpu_cache 2>/dev/null
  export VLLM_CACHE_ROOT=/root/cache/a$bk/vllm TORCHINDUCTOR_CACHE_DIR=/root/cache/a$bk/inductor
  mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR"
  # q38pb: the servers' --additional-config: the online-FP8 targets, on a PROFILE arm the overlay's model plan profile
  # with PROFILE_OFF as its "off" list, and the arm's ACFG= keys (a JSON object from q38pb_plan.py, which refuses the
  # two keys above).
  ADDL=$(python3 -I - "${A_PROFILE:-}" "${A_PROFILE_OFF:-}" "${A_ACFG:-}" <<'PY'
import json, sys
profile, off = sys.argv[1], [t for t in sys.argv[2].split(",") if t]
cfg = {"tpu_online_fp8": {"enabled": True, "weight_scheme": "per_channel", "targets": [
    "model.layers.*.self_attn.qkv_proj", "model.layers.*.self_attn.o_proj", "model.layers.*.linear_attn.in_proj_qkvz",
    "model.layers.*.linear_attn.in_proj_ba", "model.layers.*.linear_attn.out_proj",
    "model.layers.*.mlp.shared_expert.gate_up_proj", "model.layers.*.mlp.shared_expert.down_proj"],
    "exclude": ["model.layers.*.mlp.experts*"]}}
if profile:
    cfg["model_plan"] = {"profile": {"prefill": "qwen3.8-2.4t-prefill"}[profile], **({"off": off} if off else {})}
cfg.update(json.loads(sys.argv[3] or "{}"))
print(json.dumps(cfg, separators=(",", ":")))
PY
) || fatal "cannot build the additional config of arm $k (PROFILE=${A_PROFILE:-} ACFG=${A_ACFG:-})"
  log "SERVE_START arm=$k name=$A_NAME layout=$A_LAYOUT model=$A_SERVE_MODEL fmt=$A_FMT moe=$A_MOE${A_PROFILE:+ profile=$A_PROFILE}${A_PROFILE_OFF:+ profile_off=$A_PROFILE_OFF}${A_ACFG:+ acfg=$A_ACFG} flags=$A_FLAGS attn=$A_ATTN node_rank=$NR node_order=${NODE_ORDER_K// /,} mnbt=$A_MNBT kv_blocks=$A_KV max_seqs=$A_MAXSEQS env=${ARMENV[*]} unset=${UNSET[*]:-none} master=$MASTER:$MPORT"
  env "${UNSET[@]}" "${ARMENV[@]}" setsid "$VLLM_BIN" serve "/root/models/$A_SERVE_MODEL" --served-model-name q38 $HEADLESS \
    --nnodes $NHOST --node-rank "$NR" --master-addr "$MASTER" --master-port "$MPORT" \
    --distributed-executor-backend mp $PAR --enable-expert-parallel --disable-custom-all-reduce --no-async-scheduling \
    --load-format dummy --dtype bfloat16 --trust-remote-code --seed 42 --generation-config vllm \
    --max-model-len 139264 --max-num-seqs "$A_MAXSEQS" --max-num-batched-tokens "$A_MNBT" --long-prefill-token-threshold 32768 \
    --gpu-memory-utilization 0.90 --num-gpu-blocks-override "$A_KV" --block-size 384 --cp-kv-cache-interleave-size 128 \
    --attention-backend CUSTOM --kv-cache-dtype fp8 --mamba-ssm-cache-dtype bfloat16 \
    --enable-prefix-caching --no-disable-hybrid-kv-cache-manager --language-model-only \
    $WEB --no-enable-log-requests "${PROFARGS[@]}" \
    --compilation-config '{"backend":"vllm_torchtpu.compilation.tpu_compiler.TpuCompilerAdaptor","compile_sizes":[512,1024,2048,4096],"inductor_compile_config":{"enable_auto_functionalized_v2":false,"size_asserts":false,"alignment_asserts":false,"scalar_asserts":false}}' \
    --additional-config "$ADDL" \
    > "$LOGF" 2>&1 &
  SPID=$!
  setstate "booting $bk"
}
# q38pb: the MoE-path, flag, pipeline, placement and memory lines (vLLM 0.33 / 0.34 print "TPU KV cache size"; main
# logs FP8 expert requantization as "MoE weights requantized to ..."; the frontier branch's PCP attention KV block
# (requested, and the block each process traced) and pipeline admission log "PCP streaming attention:" / "PCP
# streaming attention history block:" / "a pipeline engine admits"; libtpu logs each process's chip as "current host
# id").
KEYRE='current host id|Model shared features|Fused EP MoE settings|Fused EP MoE armed on|PCP streaming attention|pipeline engine admits|Pipeline admission|Topology aware mesh|weights requantized to|TPU info:|Fused EP MoE|fused_ep_moe_v2|fused EP MoE: built program|NVFP4 fused EP W4A8|NVFP4 GMM W4A16|NVFP4 MoE weights prepared|re-quantizing MoE|transposed for GMM|TPU online FP8|Experimental adaptive fused MoE|adaptive_fused_moe|slab tables on the TensorCore|Overriding num_gpu_blocks|KV cache size|Maximum concurrency|Memory statistics|Skipping the profile run|KV cache memory|PP buffered|hand-off|handoff|Pipeline|pipeline chunk|equal-cost|lone|prefill checkpoints|TPU mp multihost|slicebuilder|argv\[[0-9]+\]: .--xla|Appended default flag|nothing reads|Application startup|Mamba cache mode|Initialized NVFP4 dummy|ERROR|Error|Traceback|RESOURCE_EXHAUSTED|Out of memory|PjRtClient'
stop_server() {
  if [ -n "$SPID" ]; then
    kill -TERM -- -"$SPID" 2>/dev/null
    for i in $(seq 1 12); do kill -0 "$SPID" 2>/dev/null || break; sleep 5; done
    kill -KILL -- -"$SPID" 2>/dev/null
  fi
  pkill -9 -f "$SERVE_RE" 2>/dev/null
  for i in $(seq 1 30); do pgrep -f "$SERVE_RE" >/dev/null || break; sleep 2; done
  sleep 10
  # q38pb: an arm that exits early may not have reached the periodic placement record.
  [ "$PLACED" = 0 ] && record_placement
  # q38pb: the summary lines name the arm (a restart's boot key Kr1 -> K): the arm's plan and flags.
  local base k=${cur:-?} pj; k=${k%r*}; base=$(basename "$LOGF" .log)
  grep -aE "$KEYRE" "$LOGF" | grep -av tpu_pjrt_client | head -4000 > "$OUT/$base.key.log"
  pj=$(grep -ac tpu_pjrt_client "$LOGF")
  log "KEYCHECK $base lines=$(wc -l < "$LOGF") bytes=$(stat -c %s "$LOGF") pjrt=$pj $(grep -a -m3 -oE 'Overriding num_gpu_blocks=[0-9]+ with num_gpu_blocks_override=[0-9]+|KV cache size: [0-9,]+ tokens' "$LOGF" | sort -u | tr '\n' ' ')"
  # q38pb: this host's summary of the arm (each host reads its own log).
  log "ARM_SUMMARY arm=$k name=$A_NAME versions $VERS"
  if [ "$cur" = "$k" ] && [ -n "$(curl -sf --max-time 5 "http://[$MASTER]:$PHASE_PORT/order-a${k}r1" 2>/dev/null)" ]; then
    # q38pb: host 0 stopped this boot early for the arm's restart (it publishes order-a<K>r1 before the stop): the
    # restart's summary describes the arm.
    log "ARM_SUMMARY arm=$k boot=$cur stopped early for the arm's restart in another node order: no summary of this boot"
  else
    log "ARM_SUMMARY arm=$k pjrt_lines=$pj"
    grep -av tpu_pjrt_client "$LOGF" | python3 -I "$TOOLS/arm_summary.py" "$k" "$A_MOE" "/root/plan/arm$k.flags" 2>&1 \
      | cut -c1-3000 | while IFS= read -r l; do log "$l"; done
  fi
  gzip -1 -c "$LOGF" > "$OUT/$base.log.gz" && rm -f "$LOGF"
  SPID=""
}
# q38pb: this host's chip indices in the running boot (libtpu's "current host id" lines, early in the boot), served
# from the state server as place-a<BOOT>-w<worker> for host 0's boot-time stage check, its PLACEMENT lines and
# NODE_ORDER=auto (the worker in the name: a host answers only for itself).
record_placement() {
  local ids n f="/tmp/st/place-a$cur-w$H"
  ids=$(head -c 100000000 "$LOGF" 2>/dev/null | grep -a -o 'current host id: [0-9]*' | awk '{print $4}' | sort -n -u)
  n=$(printf '%s\n' "$ids" | grep -c .)
  [ "$n" -ge "$CHIPS_PER_HOST" ] || return 0
  printf '%s\n' "$ids" | paste -sd, > "$f.tmp" && mv "$f.tmp" "$f"
  PLACED=1; log "PLACE arm=$cur worker=$H node_rank=$NR chips=$(cat "$f")"
}
host_loop() {
  local misses=0 exited=0 p key it=0
  cur=""; SPID=""; PLACED=0
  while :; do
    it=$((it + 1))
    if [ -n "$SPID" ] && [ $exited = 0 ] && [ $((it % 300)) = 0 ]; then
      log "PROGRESS arm=$cur bytes=$(stat -c %s "$LOGF") last: $(tail -c 4000000 "$LOGF" | grep -av tpu_pjrt_client | tail -1 | cut -c1-200)"
    fi
    # q38pb: every ~10 s until this host's chips are known (host 0's stage check waits for every host's).
    [ -n "$SPID" ] && [ "$PLACED" = 0 ] && [ $((it % 5)) = 0 ] && record_placement
    p=$(phase)
    if [ -z "$p" ]; then
      misses=$((misses + 1))
      if [ $misses -gt 900 ]; then log "FATAL: phase server unreachable for 30 min"; [ -n "$SPID" ] && stop_server; exit 1; fi
      sleep 2; continue
    fi
    misses=0
    case "$p" in
      done) [ -n "$SPID" ] && stop_server; setstate done; log "HOST_DONE"; return 0 ;;
      *:run)
        key=${p%:run}
        if [ "$key" != "$cur" ]; then
          [ -n "$SPID" ] && stop_server
          start_server "$key"; cur=$key; exited=0
        fi ;;
      *:stop)
        key=${p%:stop}
        if [ "$key" = "$cur" ] && [ "$(cat /tmp/st/state)" != "stopped $key" ]; then
          stop_server; setstate "stopped $key"; log "STOPPED arm=$key"
        fi ;;
    esac
    if [ -n "$SPID" ] && [ $exited = 0 ] && ! kill -0 "$SPID" 2>/dev/null; then
      wait "$SPID"; rc=$?
      setstate "exited $cur rc=$rc"; exited=1
      log "SERVER_EXITED arm=$cur rc=$rc"
      grep -av tpu_pjrt_client "$LOGF" | grep -aE -A3 "Error|error|Traceback|RESOURCE_EXHAUSTED|OOM|Killed" | tail -60
    fi
    sleep 2
  done
}
mkdir -p /tmp/st && setstate idle
(cd /tmp/st && exec python3 -m http.server $STATE_PORT --bind :: >/dev/null 2>&1) &
if [ "$H" != 0 ]; then
  host_loop; rc=$?
  log "ALL_PHASES_DONE rc=$rc"; sleep 60; exit $rc
fi
# ---- host 0: prompts, phase server, client and phase driver ----
mkdir -p /root/data
CELLS_W2=$(cat /root/plan/cells.w2); CELLS_W1=$(cat /root/plan/cells.w1)
# Client processes select vLLM's CPU platform and skip torch_tpu's autoload: they never touch the TPU the servers own.
CLIENT_ENV=(VLLM_TARGET_DEVICE=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0)
if [ -n "$CELLS_W2" ]; then
  (env "${CLIENT_ENV[@]}" nice -n 10 python3 "$TOOLS/gen_case4.py" "$CLIENT_TOK" /root/data "$SEED" "$CELLS_W2" 48 > /tmp/gen.log 2>&1; echo "rc=$?" >> /tmp/gen.log) &
else
  echo GEN_DONE > /tmp/gen.log
fi
# q38pb: W1 prompts (token ids, unique across all files).
if [ -n "$CELLS_W1" ]; then
  (env "${CLIENT_ENV[@]}" nice -n 10 python3 "$TOOLS/gen_w1.py" "$CLIENT_TOK" /root/data "$SEED" "$CELLS_W1" > /tmp/gen_w1.log 2>&1; echo "rc=$?" >> /tmp/gen_w1.log) &
else
  echo GEN_W1_DONE > /tmp/gen_w1.log
fi
log "PROMPTS_STARTED w2_cells=${CELLS_W2:-none} w1_cells=${CELLS_W1:-none} seed=$SEED tokenizer=$CLIENT_TOK"
if ! env "${CLIENT_ENV[@]}" python3 -c "import vllm.benchmarks.serve, vllm.platforms as p; print(type(p.current_platform).__name__)" >/tmp/client-check.log 2>&1; then
  log "CLIENT_ENV CPU-platform client import failed ($(tail -1 /tmp/client-check.log | cut -c1-200)); the client runs on the default platform"
  CLIENT_ENV=(CLIENT_PLATFORM=default)
fi
log "CLIENT_ENV ${CLIENT_ENV[*]} platform=$(tail -1 /tmp/client-check.log | cut -c1-80)"
mkdir -p /tmp/phase && printf wait > /tmp/phase/phase
(cd /tmp/phase && exec python3 -m http.server $PHASE_PORT --bind :: >/dev/null 2>&1) &
host_loop & HLPID=$!
setphase() { printf %s "$1" > /tmp/phase/phase.tmp && mv /tmp/phase/phase.tmp /tmp/phase/phase; log "PHASE $1"; }
hstate() { curl -sf --max-time 5 "http://[${V6[$1]}]:$STATE_PORT/state-w$1" 2>/dev/null; }  # hstate WORKER
health() { curl -sf --max-time 5 "http://[::1]:$API_PORT/health" >/dev/null 2>&1; }
metric() {  # summed counter, exported with or without the _total suffix; fails (no output) when unreachable
  local m
  m=$(curl -sf --max-time 30 "http://[::1]:$API_PORT/metrics") || return 1
  printf '%s\n' "$m" | awk -v n="vllm:$1" -v t="vllm:$1_total" \
    '{k=$1; sub(/\{.*/, "", k); if (k==n || k==t) s+=$NF} END {printf "%.0f", s+0}'
}
# q38pb: the arm is alive while host 0's API answers and no host's server of the boot has exited.
arm_alive() {  # arm_alive BOOT
  local i s
  health || return 1
  for i in "${!V6[@]}"; do s=$(hstate "$i"); case "$s" in "exited $1 "*) return 1 ;; esac; done
  return 0
}
wait_prompts() {  # wait_prompts LOG DONE_MARK
  local t
  for t in $(seq 1 360); do grep -q "^$2" "$1" 2>/dev/null && break; grep -q '^rc=' "$1" 2>/dev/null && break; sleep 10; done
  grep -q "^$2" "$1" || { tail -20 "$1"; fatal "prompt generation failed ($1)"; }
}
BENCH_MAIN='import argparse; from vllm.benchmarks.serve import add_cli_args, main; p = argparse.ArgumentParser(); add_cli_args(p); main(p.parse_args())'
bench() {  # bench TAG CONC FILE WORKLOAD -> sets HITS (empty if the counters were unreadable), OKS, NREQ
  local tag=$1 conc=$2 file=$3 w=$4 h0 q0 h1 q1 denom
  NREQ=$(wc -l < "$file")
  h0=$(metric prefix_cache_hits) || h0=""; q0=$(metric prefix_cache_queries) || q0=""
  log "BENCH_START $tag conc=$conc n=$NREQ"
  if [ "$CLIENT" = ids ]; then
    # Token-id prompts (tokenized by the client before the clock starts, or given as ids: W1), so the API
    # server's tokenization does not cap the request rate.
    env "${CLIENT_ENV[@]}" python3 "$TOOLS/ids_client.py" "http://[::1]:$API_PORT" q38 "$CLIENT_TOK" "$file" "$conc" \
      "$RD/$tag.json" 32 > "$RD/$tag.log" 2>&1
  else
    env "${CLIENT_ENV[@]}" python3 -c "$BENCH_MAIN" --backend vllm --base-url "http://[::1]:$API_PORT" --model q38 --tokenizer "$CLIENT_TOK" \
      --dataset-name custom --dataset-path "$file" --custom-output-len 1 --skip-chat-template --disable-shuffle \
      --num-prompts "$NREQ" --max-concurrency "$conc" --request-rate inf --ready-check-timeout-sec 0 \
      --ignore-eos --temperature 0 --seed 1 --percentile-metrics ttft,e2el --metric-percentiles 50,90,99 \
      --save-result --save-detailed --result-dir "$RD" --result-filename "$tag.json" > "$RD/$tag.log" 2>&1
  fi
  h1=$(metric prefix_cache_hits) || h1=""; q1=$(metric prefix_cache_queries) || q1=""
  OKS=$(sed -n 's/^Successful requests:[[:space:]]*\([0-9]*\).*/\1/p' "$RD/$tag.log" | tail -1)
  HITS=""; [ -n "$h0" ] && [ -n "$h1" ] && HITS=$((h1 - h0))
  denom=$((NREQ * 122880)); [ "$w" = w1 ] && denom=$((NREQ * 8192))
  log "BENCH_DONE $tag successful=${OKS:-0}/$NREQ prefix_hit_tokens=${HITS:-na} prefix_query_tokens=$([ -n "$q0" ] && [ -n "$q1" ] && echo $((q1 - q0)) || echo na) hit_share=$([ -n "$HITS" ] && awk -v h="$HITS" -v d=$denom 'BEGIN {printf "%.4f", h / d}' || echo na)"
  [ "${OKS:-0}" = "$NREQ" ] || { log "GATE_FAIL $tag ${OKS:-0} of $NREQ succeeded"; tail -30 "$RD/$tag.log"; }
}
# q38pb: one timed cell: /metrics before and after, the 2 s gauge sampler, the client, then the RESULT line.
cell() {  # cell K WORKLOAD CONC FILE
  local k=$1 w=$2 c=$3 file=$4 tag sp tagline res
  tag="a$k-$A_NAME-$w-c$c"
  curl -sf --max-time 30 "http://[::1]:$API_PORT/metrics" > "$RD/$tag.metrics-pre.txt" 2>/dev/null
  python3 -I "$TOOLS/metrics_sampler.py" "http://[::1]:$API_PORT/metrics" "$RD/$tag.samples.jsonl" 2 & sp=$!
  bench "$tag" "$c" "$file" "$w"
  kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
  curl -sf --max-time 30 "http://[::1]:$API_PORT/metrics" > "$RD/$tag.metrics-post.txt" 2>/dev/null
  tagline="arm=$k name=$A_NAME workload=$w model=$A_SERVE_MODEL fmt=$A_FMT layout=$A_LAYOUT stack=$STACK node_order=${ORDER_K// /,} stages=$STAGES_K attn=$A_ATTN:$ATTN_K admit=$ADMIT_K"
  res=""
  [ -s "$RD/$tag.json" ] && res=$(python3 -I "$TOOLS/steady_cell.py" "$RD/$tag.json" --workload "$w" ${HITS:+--hits "$HITS"} \
    --samples "$RD/$tag.samples.jsonl" --tag "$tagline" --json "$RD/$tag.steady.json" 2>"$RD/$tag.steady.err" | tail -1)
  case "$res" in
    RESULT*) log "$res" ;;
    *) log "RESULT $tagline c=$c n=$NREQ ok=${OKS:-0}/$NREQ steady_new_tok_s=na mean_ttft_s=na p50_ttft_s=na p90_ttft_s=na hit_share=na running_p50=na running_max=na waiting_p50=na waiting_max=na window=na kv_p50=na kv_max=na samples=0 gauge_window=na gate=FAIL:no_result"
       [ -s "$RD/$tag.steady.err" ] && log "STEADY_ERR $tag $(tail -3 "$RD/$tag.steady.err" | tr '\n' ' ' | cut -c1-400)" ;;
  esac
  cp "$RD/$tag".* "$OUT/" 2>/dev/null
}
for t in $(seq 1 360); do
  n=0; for i in "${!V6[@]}"; do [ "$(hstate "$i")" = idle ] && n=$((n + 1)); done
  [ $n = $NHOST ] && break; sleep 5
done
[ $n = $NHOST ] || fatal "only $n of $NHOST hosts ready"
log "ALL_HOSTS_IDLE arms=$NARMS"
# q38pb: every host's chip indices for a boot of arm K (place-a<BOOT>-w<i> on host i's state server) ->
# $RD/placement.map, the PLACEMENT lines (each worker's chip box, each stage's box under the arm's node order, the
# suggested order), and, when every host reported distinct chips, /tmp/placement.map for later NODE_ORDER=auto arms.
collect_placement() {  # collect_placement K BOOT
  local k=$1 bk=$2 i t c todo
  : > "$RD/placement.map"; todo=$(seq 0 $((NHOST - 1)))
  for t in $(seq 1 4); do  # hosts record their chips within ~10 s of TPU init, long before the arm is ready
    for i in $todo; do
      c=$(curl -sf --max-time 5 "http://[${V6[$i]}]:$STATE_PORT/place-a$bk-w$i" 2>/dev/null) && [ -n "$c" ] && echo "$i $c" >> "$RD/placement.map"
    done
    todo=$(for i in $(seq 0 $((NHOST - 1))); do grep -q "^$i " "$RD/placement.map" || echo "$i"; done)
    [ -z "$todo" ] && break; sleep 5
  done
  # A map that covers every worker with distinct chips (the check placement.py suggest makes) is kept for auto arms;
  # a complete map it refuses marks the job's placement as one that does not decode.
  if [ -z "$todo" ]; then
    if c=$(python3 -I "$TOOLS/placement.py" suggest --map "$RD/placement.map" --dims "$CHIP_DIMS" --pp "$A_PP" \
        --nhost "$NHOST" 2>/dev/null) && order_ok "$c"; then
      cp "$RD/placement.map" /tmp/placement.map && echo "$k" > /tmp/placement.arm
    else
      undecodable "arm $k boot $bk"
    fi
  fi
  python3 -I "$TOOLS/placement.py" report --map "$RD/placement.map" --dims "$CHIP_DIMS" --pp "$A_PP" --nhost "$NHOST" \
    --order "$ORDER_K" 2>&1 | cut -c1-2000 | while IFS= read -r l; do log "${l/PLACEMENT/PLACEMENT arm=$k}"; done
  # The stage boxes this arm ran on (RESULT stages=; "unknown" for a map placement.py refuses).
  STAGES_K=$(python3 -I "$TOOLS/placement.py" shapes --map "$RD/placement.map" --dims "$CHIP_DIMS" --pp "$A_PP" \
    --nhost "$NHOST" --order "$ORDER_K" 2>/dev/null) || STAGES_K=unknown
  cp "$RD/placement.map" "$OUT/placement-a$bk.map" 2>/dev/null
}
# q38pb: every host's chips for a boot into FILE once all hosts have recorded them (fails until then).
poll_placement() {  # poll_placement BOOT FILE
  local i c
  : > "$2"
  for i in $(seq 0 $((NHOST - 1))); do
    if ! c=$(curl -sf --max-time 5 "http://[${V6[$i]}]:$STATE_PORT/place-a$1-w$i" 2>/dev/null) || [ -z "$c" ]; then return 1; fi
    echo "$i $c" >> "$2"
  done
}
check_field() { printf '%s\n' "${1% reason=*}" | tr ' ' '\n' | sed -n "s/^$2=//p" | head -1; }  # check_field LINE KEY
# q38pb: ORDER (comma-separated) lists every worker once, worker 0 first (node rank 0 runs host 0's API server and
# the rendezvous store).
order_ok() { [ "${1%%,*}" = 0 ] && [ "$(printf '%s\n' "${1//,/ }" | tr ' ' '\n' | sort -n | paste -sd' ')" = "$WORKER_ORDER" ]; }
# q38pb: a complete placement map that placement.py refuses marks the job (the chip numbering is the slice's, the same
# in every boot): later NODE_ORDER=auto arms with stages of several hosts are skipped before they boot.
undecodable() { [ -s /tmp/placement.undecodable ] || echo "$1" > /tmp/placement.undecodable; }  # undecodable WHERE
# q38pb: the stage check of boot BK of arm K (placement.py check on MAP, the arm's PP, ORDER_K). Sets PCHECK:
#   ok       every stage of several hosts fills its chip box;
#   reorder  the arm's first boot, the harness owns the order and placement.py's order (NEW_ORDER; REORDER_WHY says
#            why) makes every stage a box: some stage is not a box (OSRC default or auto), or the arm is
#            NODE_ORDER=auto without an earlier map (booted in worker order) and that order's boxes are better (2x2x2
#            cubes, not 2x4x1 planes), as an earlier map would have given it;
#   fail     some stage is not a box and no restart may fix it (CHK_WHY says why);
#   skip     the map does not decode and the arm is NODE_ORDER=auto in the worker order on its first boot (no earlier
#            map decoded either), unless AUTO_ORDER_FALLBACK=1;
#   unsure   otherwise when the map does not decode (or the tool says nothing): the boot goes on as before.
# CHK_STAGES / CHK_NONBOX / CHK_SUGGEST / CHK_SUGGEST_STAGES: the stage boxes, the non-box stages, the suggestion.
placement_check() {  # placement_check MAP
  local line v nb better hint=""
  line=$(python3 -I "$TOOLS/placement.py" check --map "$1" --dims "$CHIP_DIMS" --pp "$A_PP" --nhost "$NHOST" \
    --order "$ORDER_K" 2> "$1.err" | grep -a '^CHECK ' | tail -1)
  v=$(check_field "$line" verdict); nb=$(check_field "$line" suggest_non_box); better=$(check_field "$line" suggest_better)
  CHK_STAGES=$(check_field "$line" stages); CHK_NONBOX=$(check_field "$line" non_box)
  CHK_SUGGEST=$(check_field "$line" suggest); CHK_SUGGEST_STAGES=$(check_field "$line" suggest_stages)
  CHK_WHY=""; case "$line" in *" reason="*) CHK_WHY=${line##* reason=} ;; esac
  case "$v" in
    ok)
      if [ "$OSRC" = auto ] && [ "$AUTO_SRC" != map ] && [ "$BK" = "$k" ] && [ "$better" = 1 ] && order_ok "$CHK_SUGGEST"; then
        PCHECK=reorder; NEW_ORDER=$CHK_SUGGEST
        REORDER_WHY="NODE_ORDER=auto takes placement.py's order over the worker order's box stages $CHK_STAGES"
      else
        [ "$better" = 1 ] && hint="; placement.py's order $CHK_SUGGEST gives $CHK_SUGGEST_STAGES (NODE_ORDER=auto)"
        PCHECK=ok; log "PLACEMENT_CHECK arm=$k boot=$BK ok: stages $CHK_STAGES (node order ${ORDER_K// /,})$hint"
      fi ;;
    nonbox)
      if [ "$OSRC" != explicit ] && [ "$BK" = "$k" ] && [ "$nb" = 0 ] && [ "$CHK_SUGGEST" != "${ORDER_K// /,}" ] \
          && order_ok "$CHK_SUGGEST"; then
        PCHECK=reorder; NEW_ORDER=$CHK_SUGGEST; REORDER_WHY="non-box stages $CHK_NONBOX ($CHK_STAGES; NODE_ORDER $OSRC)"
      elif [ "$BK" != "$k" ]; then
        PCHECK=fail; CHK_WHY="the arm already restarted once in the suggested order"
      elif [ "$OSRC" = explicit ]; then
        PCHECK=fail; CHK_WHY="NODE_ORDER is explicit (NODE_ORDER=$CHK_SUGGEST gives $CHK_SUGGEST_STAGES; or NODE_ORDER=auto)"
      elif [ "$nb" = 0 ] && ! order_ok "$CHK_SUGGEST"; then
        PCHECK=fail; CHK_WHY="placement.py's order $CHK_SUGGEST does not list every worker once with worker 0 first"
      else
        PCHECK=fail; CHK_WHY="no node order makes every stage a box here (placement.py's best, $CHK_SUGGEST: $CHK_SUGGEST_STAGES)"
      fi ;;
    unknown)
      case "$CHK_WHY" in "decode mismatch"*|"unusable map"*) undecodable "arm $k boot $BK" ;; esac
      if [ "$OSRC" = auto ] && [ "$AUTO_SRC" = worker ] && [ "$BK" = "$k" ] && [ "$AUTO_ORDER_FALLBACK" != 1 ]; then
        PCHECK=skip
      else
        PCHECK=unsure; log "PLACEMENT_CHECK arm=$k boot=$BK unknown: ${CHK_WHY:0:400}; the boot goes on"
      fi ;;
    *)
      line=${line:-$(tail -c 300 "$1.err" 2>/dev/null | tr '\n' ' ')}
      PCHECK=unsure; log "PLACEMENT_CHECK arm=$k boot=$BK no verdict (${line:0:300}); the boot goes on" ;;
  esac
}
# q38pb: end a boot: phase BOOT:stop, then wait (up to 20 min) for every host to report it stopped -> n (STOP_TIMEOUT
# names the hosts that did not).
stop_boot() {  # stop_boot BOOT
  local t i s late
  setphase "$1:stop"
  for t in $(seq 1 240); do
    n=0; late=""
    for i in "${!V6[@]}"; do
      s=$(hstate "$i"); if [ "$s" = "stopped $1" ]; then n=$((n + 1)); else late="$late [w$i ${s:-no answer}]"; fi
    done
    [ $n = $NHOST ] && break; sleep 5
  done
  [ "$n" = "$NHOST" ] || log "STOP_TIMEOUT boot=$1 stopped=$n/$NHOST after 20 min, not stopped:$late"
}
WORKER_ORDER=$(seq -s' ' 0 $((NHOST - 1)))
for k in $(seq 0 $((NARMS - 1))); do
  # shellcheck disable=SC1090
  . "/root/plan/arm$k.sh"
  RD=/root/runs/a$k-$A_NAME; mkdir -p "$RD"
  ORDER_K=$A_NODE_ORDER; STAGES_K=unknown; ATTN_K=na; ADMIT_K=na; BK=$k; AUTO_SRC=""
  # q38pb: who owns the node order when a stage of several hosts is not a chip box (placement_check): the harness for
  # NODE_ORDER=auto and for the default worker order (A_NODE_ORDER_SRC=default from the planner), nobody for an
  # explicit order (also one edited into /root/plan/arm<K>.sh while the job runs).
  if [ "$A_NODE_ORDER" = auto ]; then OSRC=auto
  elif [ "$A_NODE_ORDER" = "$WORKER_ORDER" ] && [ "${A_NODE_ORDER_SRC:-explicit}" = default ]; then OSRC=default
  else OSRC=explicit
  fi
  if [ "$A_NODE_ORDER" = auto ]; then
    # q38pb: NODE_ORDER=auto: the suggested order over the placement an earlier arm of this job logged (every host
    # reads it from the phase server before it starts). Without one that decodes (placement.py: each worker one
    # 2x2x1 host box; the job's first arm has none) the arm boots in worker order. With stages of several hosts its
    # own placement then decides (placement_check: one restart in placement.py's order when that order's stages are
    # better; a placement that does not decode either skips the arm, or with AUTO_ORDER_FALLBACK=1 leaves it running
    # in worker order), and once a complete map did not decode, later such arms are skipped before they boot. Stages
    # of one host are boxes in any order: such an arm keeps the worker order (no check, no skip).
    ORDER_K=$WORKER_ORDER; AUTO_SRC=worker
    if [ $((NHOST / A_PP)) -gt 1 ]; then
      src="the worker order (no earlier arm left a placement map that decodes; this boot's own placement checks it)"
    else
      src="the worker order (no earlier arm left a placement map that decodes; stages of one host are boxes in any order)"
    fi
    if [ -s /tmp/placement.map ] && o=$(python3 -I "$TOOLS/placement.py" suggest --map /tmp/placement.map --dims "$CHIP_DIMS" \
        --pp "$A_PP" --nhost "$NHOST" 2>/dev/null) && order_ok "$o"; then ORDER_K=${o//,/ }; AUTO_SRC=map; src="arm $(cat /tmp/placement.arm)'s placement"
    elif [ $((NHOST / A_PP)) -gt 1 ] && [ -s /tmp/placement.undecodable ]; then
      if [ "$AUTO_ORDER_FALLBACK" != 1 ]; then
        log "ARM_SKIPPED arm=$k name=$A_NAME: NODE_ORDER=auto, and no earlier arm left a placement map that decodes ($(cat /tmp/placement.undecodable) logged one that does not; PLACEMENT lines above); AUTO_ORDER_FALLBACK=1 runs it in worker order"
        continue
      fi
      AUTO_SRC=fallback; src="the worker order ($(cat /tmp/placement.undecodable) logged a placement that does not decode; AUTO_ORDER_FALLBACK=1)"
    fi
    printf '%s\n' "${ORDER_K// /,}" > "/tmp/phase/order-a$k.tmp" && mv "/tmp/phase/order-a$k.tmp" "/tmp/phase/order-a$k"
    log "NODE_ORDER_AUTO arm=$k name=$A_NAME order=${ORDER_K// /,} from $src"
  fi
  # q38pb: the arm's boot, and at most one restart (boot Kr1) in a new node order, both within the arm's
  # BOOT_TIMEOUT. Once every host has recorded its chips for the boot (about a minute in, long before the engine is
  # ready) placement_check tests the stages under ORDER_K: a stage of several hosts that is not a chip box hangs in
  # its first backbone run after the compile (an FP8 job's first arm waited the whole BOOT_TIMEOUT), so such a boot
  # restarts once in placement.py's order when the harness owns the order (ARM_REORDER; every host reads the order
  # from the phase server as order-a<K>r1) and ends the arm at once when it does not (ARM_PLACEMENT_FAIL). Stages of
  # one host are always boxes (no check); a map that does not decode leaves the boot as it was (PLACEMENT_CHECK ...
  # unknown), except for the auto case above.
  budget=$BOOT_TIMEOUT
  while :; do
    setphase "$BK:run"; t0=$(date +%s); ready=0; failed=""; PCHECK=pending
    [ $((NHOST / A_PP)) -gt 1 ] || PCHECK=none
    while [ $(( $(date +%s) - t0 )) -lt "$budget" ]; do
      health && { ready=1; break; }
      failed=""; for i in "${!V6[@]}"; do s=$(hstate "$i"); case "$s" in "exited $BK "*) failed="$failed [${V6[$i]} $s]" ;; esac; done
      [ -n "$failed" ] && break
      if [ "$PCHECK" = pending ] && poll_placement "$BK" "$RD/placement.check"; then
        placement_check "$RD/placement.check"
        case "$PCHECK" in reorder|fail|skip) break ;; esac
      fi
      sleep 10
    done
    [ "$PCHECK" = reorder ] || break
    used=$(( $(date +%s) - t0 ))
    log "ARM_REORDER arm=$k name=$A_NAME from=${ORDER_K// /,} to=$NEW_ORDER reason=$REORDER_WHY, new stages $CHK_SUGGEST_STAGES: restarting the arm once after=${used}s"
    collect_placement "$k" "$BK"
    # The restart's order goes up before the stop: a host stopping boot K finds it (and logs one summary line for the
    # stopped boot), and every host takes its node rank in boot Kr1 from it.
    printf '%s\n' "$NEW_ORDER" > "/tmp/phase/order-a${k}r1.tmp" && mv "/tmp/phase/order-a${k}r1.tmp" "/tmp/phase/order-a${k}r1"
    stop_boot "$BK"
    log "BOOT_STOPPED arm=$k boot=$BK hosts=$n"
    sleep 60
    BK=${k}r1; ORDER_K=${NEW_ORDER//,/ }; budget=$((budget - used))
  done
  if [ "$ready" = 1 ]; then
    log "ARM_READY arm=$k name=$A_NAME layout=$A_LAYOUT model=$A_SERVE_MODEL fmt=$A_FMT moe=$A_MOE flags=$A_FLAGS attn=$A_ATTN node_order=${ORDER_K// /,} boot=$(( $(date +%s) - t0 ))s"
    case " $A_W " in *" w2 "*) wait_prompts /tmp/gen.log GEN_DONE ;; esac
    case " $A_W " in *" w1 "*) wait_prompts /tmp/gen_w1.log GEN_W1_DONE ;; esac
    [ "$k" = 0 ] && log "PROMPTS w2=$(grep -c '^GEN ' /tmp/gen.log) w1=$(grep -c '^GEN ' /tmp/gen_w1.log) files $(du -sh /root/data | cut -f1)"
    # q38pb: the servers' effective libtpu flags against the arm's preset, before any timed cell.
    grep -av tpu_pjrt_client "$(logf_of "$BK" "$A_NAME")" | python3 -I "$TOOLS/arm_summary.py" "$k" "$A_MOE" "/root/plan/arm$k.flags" --flags-only 2>&1 \
      | cut -c1-3000 | while IFS= read -r l; do log "${l/ARM_SUMMARY/FLAGS}"; done
    READY_TS=$(date -u +%FT%TZ); echo "$READY_TS" > "$RD/ready_utc.txt"
    collect_placement "$k" "$BK"
    # q38pb: the PCP attention history block the kernel traced on host 0's processes (the frontier branch logs
    # "PCP streaming attention history block: N KV pages ... lean on|off ..." once per block): ATTN_K = kv<N>[_lean],
    # several /-joined, na without the line (b78, or no PCP stage traced). ATTN=kv2 / base, and an ACFG= block, run
    # their cells only on the block they set (and TPU_PCP_ATTN_DENSE_STATE on only with the lane-dense sum, below);
    # default / auto tag the RESULT lines with what ran and warn when it is not two pages.
    alive=1; gate_ok=1
    LF=$(logf_of "$BK" "$A_NAME")
    ATTN_K=$(grep -a 'PCP streaming attention history block:' "$LF" | python3 -I -c '
import re, sys
blocks = set()
for line in sys.stdin:
    m = re.search(r"history block: (\d+) KV pages.*?lean (on|off)", line)
    if m:
        blocks.add("kv" + m.group(1) + ("_lean" if m.group(2) == "on" else ""))
print("/".join(sorted(blocks)) or "na")')
    log "ATTN_CHECK arm=$k attn=$A_ATTN ran=$ATTN_K requested: $(grep -a -m1 -o 'PCP streaming attention: history KV pages.*' "$LF" | cut -c1-120)"
    # q38pb: an arm whose ACFG sets tpu_pcp_attn_kv_pages=N runs its cells only on that block.
    ACFG_PAGES=$(python3 -I -c 'import json, sys
v = json.loads(sys.argv[1] or "{}").get("tpu_pcp_attn_kv_pages")
print(v if type(v) is int else "")' "${A_ACFG:-}")
    if [ -n "$ACFG_PAGES" ]; then
      case "$ATTN_K" in
        "kv${ACFG_PAGES}_lean"|"kv$ACFG_PAGES") ;;
        *) [ "$A_PCP" -gt 1 ] && { gate_ok=0; log "ARM_GATE_FAIL arm=$k name=$A_NAME acfg=$A_ACFG: the history kernel ran $ATTN_K: cells skipped"; } ;;
      esac
    else
    case "$STACK:$A_ATTN:$ATTN_K" in
      main:kv2:kv2_lean|main:base:kv1|b78:*) ;;
      main:kv2:*|main:base:*)
        [ "$A_PCP" -gt 1 ] && { gate_ok=0; log "ARM_GATE_FAIL arm=$k name=$A_NAME attn=$A_ATTN: the history kernel ran $ATTN_K: cells skipped"; } ;;
      main:*:kv2_lean) ;;
      *) [ "$A_PCP" -gt 1 ] && log "ATTN_WARN arm=$k name=$A_NAME attn=$A_ATTN: the history kernel ran $ATTN_K, not kv2_lean (RESULT attn= carries it)" ;;
    esac
    fi
    # q38pb: an arm that sets TPU_PCP_ATTN_DENSE_STATE on runs its cells only if every history kernel host 0 traced
    # kept the lane-dense running sum (kernel name suffix _dl). The kernel falls back to the padded sum where its Q
    # tile or steps are not whole 128-row slabs, and a 4-page block then runs as 128-row steps with ATTN_K still
    # kv4_lean. DENSE_K = on / off, on/off when the kernels differ, na without the line.
    DENSE_REQ=$(sed -n 's/^TPU_PCP_ATTN_DENSE_STATE=//p' "/root/plan/arm$k.env" | tail -1)
    case "$(printf %s "$DENSE_REQ" | tr "[:upper:]" "[:lower:]")" in
      1|true|yes|on)
        DENSE_K=$(grep -a 'PCP streaming attention history block:' "$LF" | grep -aoE 'kernel [A-Za-z0-9_]+' \
          | awk '{print ($2 ~ /_dl$/) ? "on" : "off"}' | sort -ur | paste -sd/)
        if [ "${DENSE_K:-na}" = on ]; then
          log "DENSE_GATE arm=$k name=$A_NAME ok: every history kernel keeps the lane-dense running sum (_dl)"
        elif [ "$A_PCP" -gt 1 ]; then
          gate_ok=0; log "ARM_GATE_FAIL arm=$k name=$A_NAME: TPU_PCP_ATTN_DENSE_STATE=$DENSE_REQ, the history kernel ran the lane-dense sum ${DENSE_K:-na}: cells skipped"
        fi ;;
    esac
    # q38pb: a pipeline arm on an overlay with the admission fix (core/pp_admission.py) runs its cells only where the
    # fix installed on host 0's engine core (it installs only over vLLM v0.34.0's source, by hash).
    if [ "$A_PP" -gt 1 ] && [ -f /root/ov/src/vllm_torchtpu/core/pp_admission.py ]; then
      if grep -aq "a pipeline engine admits new requests" "$LF" && ! grep -aq "Pipeline admission not installed" "$LF"; then
        ADMIT_K=on; log "ADMIT_GATE arm=$k name=$A_NAME ok: the pipeline admission fix is installed"
      else
        ADMIT_K=off; gate_ok=0
        log "ARM_GATE_FAIL arm=$k name=$A_NAME: the pipeline admission fix did not install ($(grep -a -m1 -o 'Pipeline admission not installed.*' "$LF" | cut -c1-160)): cells skipped"
      fi
    fi
    # q38pb: a PROFILE=prefill arm runs its cells only if host 0's servers show the profile's features (every process
    # logs them; the API server logs the settings in effect; NVFP4 W4A8 at block 512 unless PROFILE_OFF hands either
    # back) and fused EP armed on every MoE layer of each process.
    if [ "${A_PROFILE:-}" = prefill ]; then
      LF=$(logf_of "$BK" "$A_NAME"); bad=""
      grep -a "Model shared features:" "$LF" | grep -aq "'fused_moe_ep_v2': True" || bad="$bad no-shared-features"
      grep -aq "Fused EP MoE settings from the model directory's shared features" "$LF" || bad="$bad no-settings-line"
      case ",${A_PROFILE_OFF:-}," in
        *,fused_moe_ep_w4a8,*|*,nvfp4_moe_requantize_block_size,*) ;;
        *) [ "$A_FMT" = nvfp4 ] && ! grep -aq "NVFP4 fused EP W4A8 enabled: block-512" "$LF" && bad="$bad no-w4a8-block-512" ;;
      esac
      counts=$(grep -aoE "Fused EP MoE armed on [0-9]+ of [0-9]+ MoE layers" "$LF" | awk '{print $6 "/" $8}' | sort | uniq -c | awk '{printf "%sx%s ", $1, $2}')
      [ -n "$counts" ] || bad="$bad no-armed-summary"
      grep -aoE "Fused EP MoE armed on [0-9]+ of [0-9]+ MoE layers" "$LF" | awk '$6 != $8 {f=1} END {exit !f}' && bad="$bad not-all-layers-armed"
      if [ -n "$bad" ]; then
        gate_ok=0; log "ARM_GATE_FAIL arm=$k name=$A_NAME profile=prefill fmt=$A_FMT:$bad armed_summary=${counts:-none}: cells skipped"
      else
        log "PROFILE_GATE arm=$k name=$A_NAME ok: profile features on, every MoE layer armed (${counts% })"
      fi
    fi
    # q38pb: a MOE=v2 or PROFILE=prefill arm runs its cells only if fused EP v2 armed on host 0's servers (at weight
    # load) in the checkpoint's format and no layer fell back (a fallback serves GMM under the v2 label).
    if [ "$A_MOE" = v2 ] || [ "${A_PROFILE:-}" = prefill ]; then
      LF=$(logf_of "$BK" "$A_NAME"); want=fp8; [ "$A_FMT" = nvfp4 ] && want=fp4
      armed=$(grep -ac "Fused EP MoE armed |" "$LF"); noeng=$(grep -ac "Fused EP MoE not engaged" "$LF")
      fmts=$(grep -a "Fused EP MoE armed |" "$LF" | grep -oE "format=[a-z0-9]+" | sort -u | tr '\n' ' ')
      if [ "$armed" = 0 ] || [ "$noeng" != 0 ] || [ "$fmts" != "format=$want " ]; then
        gate_ok=0
        f2=${fmts% }; log "ARM_GATE_FAIL arm=$k name=$A_NAME moe=$A_MOE fmt=$A_FMT fused_armed=$armed not_engaged=$noeng formats=${f2:-none} want=format=$want reason=$(grep -a -m1 -o 'Fused EP MoE not engaged: .*' "$LF" | cut -c1-200): cells skipped"
      else
        log "FUSED_GATE arm=$k name=$A_NAME ok: fused EP v2 armed (${fmts% }) on $armed host-0 processes, 0 not engaged"
      fi
    fi
    [ $gate_ok = 1 ] && for w in $A_W; do
      if [ "$w" = w1 ]; then
        arm_alive "$BK" || { alive=0; break; }
        bench "a$k-$A_NAME-w1-warm" 16 /root/data/w1-warm.jsonl w1
        arm_alive "$BK" || { alive=0; break; }
      fi
      for c in $A_CONCS; do
        arm_alive "$BK" || { alive=0; break; }
        if [ "$w" = w2 ]; then
          bench "a$k-$A_NAME-w2-warm-c$c" 8 /root/data/warm.jsonl w2
          arm_alive "$BK" || { alive=0; break; }
          cell "$k" w2 "$c" "/root/data/c$c.jsonl"
        else
          cell "$k" w1 "$c" "/root/data/w1-c$c.jsonl"
        fi
      done
      [ $alive = 1 ] || break
    done
    [ $alive = 1 ] || log "ARM_ABORTED arm=$k name=$A_NAME: a server exited or host 0's API stopped answering"
    # libtpu copies mapped by host 0's server processes: more than one path means two profiler singletons.
    for p in $(pgrep -f "python|vllm|VLLM"); do
      awk '/libtpu/ {print $6}' /proc/$p/maps 2>/dev/null | sort -u | sed "s#^#pid=$p #"
    done | sort -u -k2 | head -8 | while read -r l; do log "LIBTPU_MAPS $l"; done
    if [ "$PROF" = 1 ] && [ $alive = 1 ] && [ $gate_ok = 1 ]; then
      # One profiled pass after the timed cells: start/stop_profile inside it, then what the trace holds.
      head -n "$PROF_N" "/root/data/c$PROF_CONC.jsonl" > /tmp/prof.jsonl
      bench "a$k-$A_NAME-prof-warm" 8 /root/data/warm.jsonl w2
      ( sleep "$PROF_DELAY"
        r1=$(curl -s -o /dev/null -w '%{http_code}' -X POST "http://[::1]:$API_PORT/start_profile")
        sleep "$PROF_S"
        t1=$(date +%s)
        r2=$(curl -s -o /dev/null -w '%{http_code}' --max-time 900 -X POST "http://[::1]:$API_PORT/stop_profile")
        log "PROFILE start=$r1 stop=$r2 stop_s=$(( $(date +%s) - t1 ))" ) &
      PRPID=$!
      bench "a$k-$A_NAME-prof-c$PROF_CONC" "$PROF_CONC" /tmp/prof.jsonl w2
      wait $PRPID
      sleep 20
      PD=/root/prof/a$k
      log "PROFILE_FILES $(find "$PD" -type f -printf '%s %p\n' 2>/dev/null | sort -rn | head -12 | tr '\n' ';')"
      big=$(find "$PD" -type f -name '*.xplane.pb' -printf '%s %p\n' 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2)
      if [ -n "$big" ]; then
        python3 "$TOOLS/xspace_ops.py" "$(dirname "$big")" 25 > "$OUT/xspace-a$k-$A_NAME.txt" 2>&1
        log "PROFILE_PLANES $(grep -a '  plane ' "$OUT/xspace-a$k-$A_NAME.txt" | cut -c1-120 | tr '\n' ';' | cut -c1-1500)"
        gzip -1 -c "$big" > "$OUT/a$k-$A_NAME-$(basename "$big").gz"
      fi
    fi
  elif [ "$PCHECK" = fail ]; then
    # q38pb: the boot's stages of several hosts are not all chip boxes and the harness may not (or no longer) change
    # the order: the arm ends now instead of hanging until BOOT_TIMEOUT; the next arm runs.
    log "ARM_PLACEMENT_FAIL arm=$k name=$A_NAME node_order=${ORDER_K// /,} stages=$CHK_STAGES non_box=$CHK_NONBOX after=$(( $(date +%s) - t0 ))s: $CHK_WHY; arm skipped (PLACEMENT lines below)"
    collect_placement "$k" "$BK"
  elif [ "$PCHECK" = skip ]; then
    log "ARM_SKIPPED arm=$k name=$A_NAME: NODE_ORDER=auto, and neither an earlier arm's placement map nor this boot's decodes (PLACEMENT lines below); AUTO_ORDER_FALLBACK=1 runs it in worker order"
    collect_placement "$k" "$BK"
  else
    log "ARM_BOOT_FAILED arm=$k name=$A_NAME node_order=${ORDER_K// /,} after=$(( $(date +%s) - t0 ))s failed=$failed"
    # Hosts record their chips ~10 s after TPU init, so a map may exist even for an arm that never got ready; it
    # serves later NODE_ORDER=auto arms as well.
    collect_placement "$k" "$BK"
  fi
  stop_boot "$BK"
  log "ALL_STOPPED arm=$k hosts=$n"
  cp -r "$RD" "$OUT/" 2>/dev/null
  sleep 60
done
setphase done
wait $HLPID
cp /tmp/gen.log /tmp/gen_w1.log /tmp/plan.log "$OUT/" 2>/dev/null
log "ALL_ARMS_DONE"; sleep 60
