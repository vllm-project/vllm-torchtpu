#!/bin/bash
# Probe BC prefill side and phase driver (README.md), run on the P v7x-8:
#   D_ADDR_GLOB=<gs glob of D's pd/d_addr> bash scripts/dsv41_bench/probes/p_task.sh
# A k-host P layout runs this on every P host: k - 1 with PHASES=serve P_DONE_GLOB=<the driving
# P's done> publish p_addr and serve; the driving one gets P_PEER_GLOBS (their p_addr globs), and
# its proxy routes over all k hosts' ranks. P_SERVE=0 makes the driving host a client host
# only (proxy and client, no P): every P host is then a peer.
# PHASES (default "smoke 1a 1b 2"), gated as plan_agentx_pd.md v5.1 probe BC:
#   smoke  DP16 receiver: pd_logprob_check at 3K/20K through D ranks 0 and last (<= 10 min)
#   1a     P saturated: AgentX P_USERS users (default 800) for AGENTX_SECONDS (default 3600), D output
#          capped at 64: p, hit, h2d, MemAvailable. One P host of a k-host layout serves D's users / k
#          (pd_score.py), which sets its cache working set: 171 at x 150, 128 at x 200.
#   1b     DCN: D prefix cache salted, 147K-token bases + 1K new tokens, concurrency ramp: GB/s
#   2      system point: AgentX SYS_USERS users (default 570), n <= SYS_SLOTS (default 11) per D
#          rank, full output; scored on SYS_CHIPS (default 12: one P host, D v7x-16) (not gated)
#   gsm8k  accuracy through P, KV transfer and D: GSM_PASSES passes (10) over GSM_SPLIT (test; train has 7,468
#          questions, enough to pair two trees to about 0.1 points), with more requests in flight than D
#          has rows, so early pulls run too. pd_run.sh starts the servers with real draft rejection for it.
# D_ADDR_GLOB may list several D's globs (3 P hosts for 2 D). Each D then gets its own proxy, client and
# equal share of the P ranks, and its phases run side by side in $OUT/d<i>. SYS_USERS, SYS_SLOTS and SYS_CHIPS are per D. SYS_USERS="A B" gives each D its own count.
# Every exit writes $OUT/done, which ends D's hold (d_ep8.sh). The proxy runs here, next to P.
set -uo pipefail
W=/workspace/vllm-torchtpu
P=$W/scripts/dsv41_pd B=$W/scripts/dsv41_bench H=$W/scripts/dsv41_bench/probes
: "${OUT:?}"
PHASES=${PHASES:-smoke 1a 1b 2}
P_USERS=${P_USERS:-800}
log() { echo "$(date -u +%FT%TZ) [bc] $*" | tee -a "$OUT/verdict"; }
put() { echo "$2" > "$OUT/$1"; }   # $OUT is the pod's live-synced outbox
health() {  # health <port> <minutes>
  for _ in $(seq $(( $2 * 6 ))); do
    curl -sf "localhost:$1/health" > /dev/null && return 0
    kill -0 "$SERVER" 2>/dev/null || return 1
    # The API servers can outlive a dead engine by 20 min.
    grep -q "EngineCore failed to start" "$OUT/p_server.log" 2>/dev/null && return 1
    sleep 10
  done
  return 1
}
holders() {  # PIDs other than this shell that hold /dev/vfio
  for f in /proc/[0-9]*/fd/*; do
    [[ $(readlink "$f" 2>/dev/null) == /dev/vfio/* ]] && echo "${f#/proc/}"
  done | cut -d/ -f1 | sort -u | grep -vx "$$"
}
free_tpu() {  # a previous server's workers can outlive their process group
  for _ in $(seq 30); do
    pids=$(holders)
    if [[ -z $pids ]]; then
      # A killed server leaves its shared memory behind (30 GB, s241a), and it counts against the pod.
      find /dev/shm -mindepth 1 -maxdepth 1 ! -name torch_tpu_cache -exec rm -rf {} +
      return 0
    fi
    kill -9 $pids 2>/dev/null; sleep 2
  done
  return 1
}
stop() {  # stop <process group>...: TERM, 20 s, KILL (empty arguments skipped)
  local g live=0
  for g in "$@"; do [[ -n $g ]] && kill -- -"$g" 2>/dev/null && live=1; done
  (( live )) || return 0
  sleep 20
  for g in "$@"; do [[ -n $g ]] && kill -9 -- -"$g" 2>/dev/null; done
  return 0
}
SERVER= PROXY= SAMPLER=
finish() { local rc=$?; [[ -e $OUT/done ]] || put done "$(date -u +%FT%TZ) rc=$rc"; stop "$PROXY" "$SERVER" "$SAMPLER"; free_tpu; }
trap finish EXIT
trap 'exit 143' TERM INT  # wb cancel: still write done, so D's hold returns
free_tpu || { log "TPU still held"; exit 6; }

export MODEL_URI=gs://cloud-devkit/ckpt/hf/deepseek-ai/DeepSeek-V4.1-Flash
export VENV= TOKENIZER_DIR=/tmp/dsv41-tokenizer POD_IP
POD_IP="$(hostname -I | awk '{print $1}')"
uv pip install --system -q orjson==3.13.0
python3 "$P/apply_venv_patches.py" || { log "vLLM patches failed"; exit 3; }
mkdir -p "$TOKENIZER_DIR"
gcloud storage ls "$MODEL_URI/" | grep -Ev '/$|\.(safetensors|bin|pt|pth|gguf|pdf)$' \
  | gcloud storage cp -q -I "$TOKENIZER_DIR/"
# torch_tpu executable cache on pod disk: the recipe restores/mirrors tier3 here.
root=/tmp/dsv41-compile-cache
mkdir -p "$root/tier2" /dev/shm/torch_tpu_cache
ln -sfnT "$root/tier2" /dev/shm/torch_tpu_cache/dsv41-bench
export TORCH_TPU_TIER2_COMPILATION_CACHE=dsv41-bench
export TORCH_TPU_INTERNAL_TIER2_COMPILATION_CACHE=dsv41-bench
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="$root/tier3"
set -a; . "$H/p.env"; set +a
setsid bash "$H/mem_sample.sh" "$OUT/mem.tsv" < /dev/null > /dev/null 2>&1 &
SAMPLER=$!

# torch_tpu picks its rank ports in the ephemeral range long before the ranks bind them, so another
# process can take one ("Failed to start the gRPC server"). These sit below that range.
TORCH_TPU_SLICEBUILDER_ADDRESSES=$(printf 'localhost:%s,' {15500..15507})
export TORCH_TPU_SLICEBUILDER_ADDRESSES=${TORCH_TPU_SLICEBUILDER_ADDRESSES%,}

# The proxy and client share this pod and need ~60 GiB of it.
[[ $PHASES == serve ]] || HOST_TIER_BYTES=48318382080  # 360 GiB per host

start_p() {
  export KV_TRANSFER_CONFIG
  KV_TRANSFER_CONFIG="$(printf '{"kv_connector":"TPUMultiConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_producer","kv_port":14579},{"kv_connector":"TPUHostPrefixConnector","kv_connector_module_path":"vllm_torchtpu.offload.host_prefix_connector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":%d,"host_block_bytes":424960,"lazy_offload":true}}]}}' "$HOST_TIER_BYTES")"
  log "P start: host tier $(( HOST_TIER_BYTES * 8 >> 30 )) GiB per host"
  setsid bash "$P/start_1p1d_epic.sh" prefill > "$OUT/p_server.log" 2>&1 &
  SERVER=$!
  health 8100 90  # a dead server ends this at once; a cold compile at 3,072 tokens takes 37 min
}
P_HOSTS=
if [[ ${P_SERVE:-1} == 1 ]]; then
  # Never at a smaller host tier: that P hits less and would score a different setup (s224b: -13%).
  if ! start_p; then
    log "P failed to start; retrying once"
    mv "$OUT/p_server.log" "$OUT/p_server_1.log"; stop "$SERVER"; free_tpu
    start_p || { log "P failed to start"; exit 4; }
  fi
  put p_ready "$(date -u +%FT%TZ)"; log "P ready"; P_HOSTS=$POD_IP
fi
if [[ $PHASES == serve ]]; then  # a peer P host: serves until the driving P writes done
  put p_addr "$POD_IP"
  for _ in $(seq 1800); do gcloud storage ls "${P_DONE_GLOB:?}" > /dev/null 2>&1 && exit 0; sleep 10; done
  exit 1
fi
: "${D_ADDR_GLOB:?}"
for g in ${P_PEER_GLOBS:-}; do  # a new or reclaimed peer waits for a slice first: <= 120 min
  for _ in $(seq 720); do
    addr="$(gcloud storage ls "$g" 2>/dev/null | tail -1)"; [[ -n $addr ]] && break; sleep 10
  done
  [[ -n $addr ]] || { log "no peer P at $g"; exit 5; }
  P_HOSTS+=" $(gcloud storage cat "$addr")"
done
P_HOSTS=${P_HOSTS# }
log "P hosts: $P_HOSTS"

D_ADDRS=()
for g in $D_ADDR_GLOB; do  # D's cold start takes ~20 min, twice if reclaimed once
  for _ in $(seq 1080); do addr="$(gcloud storage ls "$g" 2>/dev/null | tail -1)"; [[ -n $addr ]] && break; sleep 10; done
  [[ -n $addr ]] || { log "no D address after 180 min"; exit 5; }
  D_ADDRS+=("$(gcloud storage cat "$addr")")
done
K_D=${#D_ADDRS[@]}

proxy_up() {  # proxy_up <phase> <D slots per rank> <D max tokens, 0 = off> <salt D cache 0|1>
  stop "$PROXY"
  [[ -n ${P_RANKS:-} ]] && export PROXY_P_RANKS=$P_RANKS
  PORT=$PORT PREFILL_HOST=$P_HOSTS PROXY_PREFILL_INSTANCES=$(wc -w <<< "$P_HOSTS") DECODE_HOST=$D_IP DECODE_PORT=$D_PORT \
    PROXY_PYTHON=python3 PROXY_D_LATE="${D_LATE:-0}" \
    PROXY_DECODE_AFFINITY="${D_AFFINITY:-0}" PROXY_DECODE_CACHE_TOKENS="$D_KV_TOKENS" \
    PROXY_BACKEND_KEEPALIVE="${BACKEND_KEEPALIVE:-0}" PROXY_WORKERS="${PROXY_WORKERS:-8}" \
    TOKENIZERS_PARALLELISM=true PROXY_TOKENIZER="$TOKENIZER_DIR" PROXY_KEEP_ALIVE_S=330 \
    PROXY_SESSION_AFFINITY_DP=8 PROXY_PREFIX_RANK_TOKENS=41400000 \
    PROXY_DECODE_ROUTING="${D_ROUTING:-context}" PROXY_DECODE_DP="$D_DP" PROXY_DECODE_SLOTS="$2" PROXY_DECODE_PRELOAD="${D_PRELOAD:-0}" \
    PROXY_DECODE_RANK_TOKENS="$D_RANK_TOKENS" PROXY_DECODE_MAX_TOKENS="$3" PROXY_DECODE_CACHE_SALT="$4" \
    setsid bash "$P/start_proxy.sh" > "$OUT/proxy_$1.log" 2>&1 &
  PROXY=$!
  for _ in $(seq 60); do curl -sf -o /dev/null localhost:$PORT/healthcheck && return 0; sleep 2; done
  log "proxy for $1 did not start"; exit 5
}
agentx() {  # agentx <phase> <users>: InferenceX AgentX replay through the proxy, P's /metrics
  local rpc="http://$P1:8100"; [[ -n ${D_TRACE_AT:-} ]] && rpc="http://$D_IP:$D_PORT"
  DSV41_SERVER_URL=http://127.0.0.1:$PORT AGENTX_METRICS_URL="http://$P1:8100" \
    AGENTX_RPC_URL="$rpc" AGENTX_TRACE_AT="${D_TRACE_AT:-${TRACE_AT:-}}" \
    AGENTX_RPC2_URL="http://$P1:8100" AGENTX_TRACE2_AT="${P_TRACE_AT:-}" \
    DSV41_AGENTX_CONC="$2" DSV41_AGENTX_SECONDS="${AGENTX_SECONDS:-3600}" AGENTX_CHIPS="${SYS_CHIPS:-12}" \
    AGENTX_OUT="$OUT/$1" \
    bash "$B/agentx/agentx_sweep.sh" > "$OUT/$1.log" 2>&1
  log "phase $1 agentx rc=$?"
}

run_phases() {  # run_phases <i>: every phase on D <i>, through a proxy on port 8000 + i
  local hosts n root=$OUT; read -ra hosts <<< "$P_HOSTS"
  read -r D_IP D_PORT D_DP <<< "${D_ADDRS[$1]}"; PORT=$(( 8000 + $1 ))
  if (( K_D > 1 )); then
    local users; read -ra users <<< "${SYS_USERS:-570}"; SYS_USERS=${users[$1]:-${users[0]}}
    n=$(( ${#hosts[@]} * 8 / K_D )); P_RANKS="$(( $1 * n )) $n" OUT=$OUT/d$1; mkdir -p "$OUT"
  fi
  n=${P_RANKS:-0}; P1=${hosts[$(( ${n%% *} / 8 ))]}  # this D's first P host: its /metrics feeds the reports
  curl -sf --max-time 10 "$D_IP:$D_PORT/health" > /dev/null || { log "D at $D_IP:$D_PORT not healthy"; exit 5; }
  # The proxy's D budget: slots under the largest compiled bucket, 0.85 x a rank's KV tokens
  # (D's log: "TPU KV cache size").
  if [[ $D_DP == 16 ]]; then D_SLOTS=47 D_KV_TOKENS=7607361; else D_SLOTS=39 D_KV_TOKENS=12280000; fi
  D_RANK_TOKENS=$(( D_KV_TOKENS * 85 / 100 ))
  log "D at $D_IP:$D_PORT dp=$D_DP, P ranks ${P_RANKS:-all}"
  for phase in $PHASES; do
    log "phase $phase start"
    case $phase in
      smoke)
        proxy_up smoke "$D_SLOTS" 0 0
        for r in 0 $(( D_DP - 1 )); do
          timeout --kill-after=30 280 python3 -I "$P/pd_logprob_check.py" --tokens 3000 20000 \
            --offset $(( 100000 + r * 100000 )) --proxy "http://127.0.0.1:$PORT" --direct "http://$D_IP:$D_PORT" \
            --decode-rank "$r" --corpus-glob "$W/src/**/*.py" > "$OUT/smoke_rank$r.txt" 2>&1
        done
        python3 "$H/bc_report.py" smoke "$OUT"/smoke_rank*.txt | tee -a "$OUT/verdict"
        (( PIPESTATUS[0] == 0 )) || { log "STOP: DP16 receiver smoke failed"; exit 7; }
        # The score needs every D: the others wait here, and stop within 10 minutes if one failed.
        : > "$root/smoke_ok$1"
        for _ in $(seq 120); do
          n=$(find "$root" -maxdepth 1 -name 'smoke_ok*' | wc -l); (( n >= K_D )) && break; sleep 5
        done
        (( n >= K_D )) || { log "STOP: smoke passed on $n of $K_D D"; exit 7; } ;;
      1a)
        proxy_up 1a "$D_SLOTS" 64 0
        agentx 1a "$P_USERS"
        python3 "$H/bc_report.py" 1a --level "$OUT/1a/agentx/c$P_USERS" --p-log "$OUT/p_server.log" \
          --mem "$OUT/mem.tsv" | tee -a "$OUT/verdict"
        (( PIPESTATUS[0] == 2 )) && { log "STOP at 1a"; exit 0; } ;;
      1b)
        proxy_up 1b "$D_SLOTS" 1 1
        mkdir -p "$OUT/1b"
        timeout --kill-after=30 900 python3 "$H/dcn_load.py" --url http://127.0.0.1:$PORT \
          --steps-out "$OUT/1b/steps.json" > "$OUT/1b/load.log" 2>&1
        log "phase 1b load rc=$?"
        python3 "$H/bc_report.py" 1b --p-log "$OUT/p_server.log" --steps "$OUT/1b/steps.json" \
          | tee -a "$OUT/verdict"
        (( PIPESTATUS[0] == 2 )) && { log "STOP at 1b: phase 2 skipped"; exit 0; } ;;
      2)
        proxy_up 2 "${SYS_SLOTS:-11}" 0 0
        curl -sf --max-time 30 "$D_IP:$D_PORT/metrics" > "$OUT/d_start.prom"
        mkdir -p "$OUT/2/d_metrics"  # D's counters every 30 s; agentx_sweep.sh samples P's
        ( until [[ -e $OUT/done ]]; do curl -s --max-time 10 "$D_IP:$D_PORT/metrics" | grep -v '_bucket{\|^#' > "$OUT/2/d_metrics/$(date +%s).prom"; sleep 30; done ) &
        local sampler=$!
        agentx 2 "${SYS_USERS:-570}"
        kill "$sampler" 2>/dev/null
        curl -sf --max-time 30 "$D_IP:$D_PORT/metrics" > "$OUT/d_end.prom"
        python3 "$H/bc_report.py" 2 --level "$OUT/2/agentx/c${SYS_USERS:-570}" --proxy-log "$OUT/proxy_2.log" \
          | tee -a "$OUT/verdict" ;;
      gsm8k)
        proxy_up gsm8k "${SYS_SLOTS:-11}" 0 0
        n=$(( D_DP * (${SYS_SLOTS:-11} + 8) ))
        for r in $(seq ${GSM_PASSES:-10}); do
          python3 "$B/server_steps/gsm8k.py" run --base-url "http://127.0.0.1:$PORT" --concurrency "$n" --split "${GSM_SPLIT:-test}" \
            --out "$OUT/gsm8k/$r" 2>&1 | tee -a "$OUT/verdict"
          (( PIPESTATUS[0] == 0 )) || { log "STOP: GSM8K pass $r failed"; exit 7; }
        done ;;
      *) log "unknown phase $phase"; exit 2 ;;
    esac
  done
}
if (( K_D == 1 )); then
  run_phases 0
else
  runs=() rc=0
  for i in "${!D_ADDRS[@]}"; do
    ( trap 'stop "$PROXY"' EXIT; run_phases "$i" ) & runs+=($!)
  done
  for i in "${runs[@]}"; do wait "$i" || rc=$?; done
  (( rc == 0 )) || { log "a D's phases failed (rc $rc)"; exit "$rc"; }
fi
log "all phases done"
exit 0
