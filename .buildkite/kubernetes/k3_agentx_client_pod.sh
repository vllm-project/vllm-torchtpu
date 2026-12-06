#!/usr/bin/env bash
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

# The client pod of kimi-k3-agentx-1p1d.yaml: chipless, drives a K3
# prefill/decode pair over HTTP, and holds the proxy as well as the benchmark.
# The engines only serve (k3_1p1d.sh with K3_PD_EXTERNAL_CLIENT=1). A pod of its
# own because aiperf's replay is the measurement, and on an engine host it would
# be loading the machine it is timing.
#
# In order: resolve both heads from WORKLOAD_NAME, read the cases out of the
# serve config, wait for both /health, start the proxy, run agentx_client.sh
# against the proxy, run the post-replay evals, run run_eval_flow.sh for the
# config's EVAL_SUITES, upload the results. K3_PERF_SUITES=bench_serve (or all)
# replaces the AgentX replay with run_eval_flow.sh's bench_serve cells, so that
# run has no replay and no replay GSM8K probe.
#
# Two jobs, the shape InferenceX gives a Kimi K3 agentic row
# (infx/evals/EVALS.md). AGENTX_EVAL_JOB=0: the replay ladder, then the
# config's AGENTX_POST_EVAL_SUITES (the Kimi tool-call schema suite) on the same
# pair, InferenceX's post-eval of every K3 point. AGENTX_EVAL_JOB=1: no
# replay; the config's AGENTX_EVAL_JOB_SUITES (default gsm8k) at the top of
# the ladder, the eval-only job every agentic row gets. Both evals run against
# the proxy on this pod, the loopback address InferenceX's run_eval expects.
#
# The AGENTX_* knobs are passed only when set, so agentx_client.sh keeps one
# default per value. A second default here is how build 245 ran against
# InferenceX main while the client had pinned a ref. Only --gsm8k-conc carries a
# value, the top of the ladder, where the client's own default is wider than
# this pair admits.
#
# Env (the manifest sets all of these):
#   WORKLOAD_NAME   the JobSet's name; each head is <name>-<role>-0-0.<name>
#   K3_PD_CONFIG    the serve config both engines booted, read here for the cases
#   ARTIFACTS_DIR   where results go, uploaded as the step's artifacts
#   AGENTX_CHIPS    physical TPU chips serving the pair; no default
# The config states the cases and labels: AGENTX_CONC_LIST, AGENTX_MODEL_PREFIX,
#   AGENTX_PRECISION, and optionally AGENTX_POST_EVAL_SUITES,
#   AGENTX_EVAL_JOB_SUITES, AGENTX_PROXY,
#   AGENTX_SPEC_METHOD (the row's speculation; default none),
#   AGENTX_GSM8K_LIMIT (the probe's size when the env does not set it; 0
#   skips it), AGENTX_ALLOW_SEQS_BELOW_CONC=1, and the decode topology when
#   the roles are not plain TP x DP: AGENTX_PREFILL_DCP_SIZE,
#   AGENTX_DECODE_DCP_SIZE, AGENTX_DECODE_DP_ATTN, AGENTX_DECODE_NUM_WORKERS;
#   and AGENTX_DURATION and AGENTX_FAST, which the environment overrides.
# Optional: AGENTX_DURATION, AGENTX_FAST, AGENTX_GSM8K_LIMIT, AGENTX_GSM8K_CONC,
#   AGENTX_IX_REF, AGENTX_GCS_ROOT, AGENTX_READY_WAIT_MIN, AGENTX_EVAL_JOB=1
#   (the eval step's own env, or the build's on the dev lane, whose one step
#   is then the eval-only job),
#   AGENTX_EVAL_SMOKE=1 (the evals as a link check, not a result: 20 GSM8K
#   questions in place of the split, the verifier's two-case suite in place
#   of the full one, and no run_eval_flow.sh suites), AGENTX_SKIP_POST_EVAL=1
#   (throughput: replay only, no post-replay evals or run_eval_flow.sh
#   suites), AGENTX_SKIP_REPLAY=1 (no AgentX replay).
# run_eval_flow.sh, after the replay and its post-eval:
#   K3_EVAL_SUITES   its --eval-suites; default the config's EVAL_SUITES
#   K3_PERF_SUITES   bench_serve, all or none (default); anything but none
#                    runs run_eval_flow.sh's speed cells in place of the replay
#   K3_BASELINE_CONFIG  its --baseline-config; default kimi-k3-tp32-ep
# Tests also override IX_DIR, PORT, PROXY_PORT, PREFILL_HOST and DECODE_HOST.
set -uo pipefail

REPO_DIR="${REPO_DIR:-/workspace/vllm-torchtpu}"
IX_DIR="${IX_DIR:-$REPO_DIR/scripts/vllm/benchmark/inferencex}"
CONFIG_DIR="$REPO_DIR/scripts/vllm/benchmarking/configs"
CONFIG="${K3_PD_CONFIG:-kimi-k3-tp8-dp4-ep-agentx}"
PORT="${PORT:-8000}"
PROXY_PORT="${PROXY_PORT:-8100}"

: "${WORKLOAD_NAME:?the JobSet name is how the engines are addressed}"
PREFILL_HOST="${PREFILL_HOST:-${WORKLOAD_NAME}-prefill-0-0.${WORKLOAD_NAME}}"
DECODE_HOST="${DECODE_HOST:-${WORKLOAD_NAME}-decode-0-0.${WORKLOAD_NAME}}"

# For ix_export_topology; the pod keeps its own log tag.
# shellcheck source=/dev/null
source "$IX_DIR/sweep_lib.sh"
log() { echo "[k3-agentx-client-pod] $*"; }

if [ -z "${ARTIFACTS_DIR:-}" ]; then
    ARTIFACTS_DIR="$REPO_DIR/perf_eval_results"
fi
mkdir -p "$ARTIFACTS_DIR"
ARTIFACTS_DIR="$(cd "$ARTIFACTS_DIR" && pwd)"
export ARTIFACTS_DIR
cd "$REPO_DIR" || { log "FATAL: no repo at $REPO_DIR"; exit 1; }
EVAL_ONLY="${AGENTX_EVAL_JOB:-0}"
case "$EVAL_ONLY" in 0|1) ;; *) log "FATAL: AGENTX_EVAL_JOB must be 0 or 1, not '$EVAL_ONLY'"; exit 2 ;; esac
if [ "$EVAL_ONLY" = 1 ]; then
    RESULTS_DIR="$ARTIFACTS_DIR/k3-agentx-evals-1p1d"
else
    RESULTS_DIR="$ARTIFACTS_DIR/k3-agentx-1p1d"
fi
mkdir -p "$RESULTS_DIR"

CONFIG_FILE="$CONFIG_DIR/${CONFIG}.sh"
[ -f "$CONFIG_FILE" ] || { log "FATAL: no such config: $CONFIG_FILE"; exit 2; }

# The cases and the server size the engines booted with, read in a subshell with
# the role set because the config branches on it, as NAME=value lines that land
# in CFG_<NAME>. The suite list travels comma joined, or as "-" when there is
# none.
_cfg=$(
    export K3_1P1D_ROLE=decode
    # shellcheck source=/dev/null
    source "$CONFIG_FILE" >/dev/null || exit 3
    _post=$(printf '%s' "${AGENTX_POST_EVAL_SUITES:-}" | tr -s ' ' ',')
    _evaljob=$(printf '%s' "${AGENTX_EVAL_JOB_SUITES:-gsm8k}" | tr -s ' ' ',')
    printf '%s\n' \
        "MAX_NUM_SEQS=${MAX_NUM_SEQS:-0}" \
        "TP=${TENSOR_PARALLELISM:-0}" \
        "DP=${DATA_PARALLELISM:-0}" \
        "ENABLE_EP=${ENABLE_EP:-false}" \
        "MODEL_PREFIX=${AGENTX_MODEL_PREFIX:-}" \
        "PRECISION=${AGENTX_PRECISION:-}" \
        "POST_EVAL_SUITES=${_post:--}" \
        "EVAL_JOB_SUITES=${_evaljob}" \
        "PROXY=${AGENTX_PROXY:-router}" \
        "CONC_LIST=${AGENTX_CONC_LIST:-}" \
        "SPEC_METHOD=${AGENTX_SPEC_METHOD:-none}" \
        "GSM8K_LIMIT=${AGENTX_GSM8K_LIMIT:-}" \
        "ALLOW_SEQS_BELOW_CONC=${AGENTX_ALLOW_SEQS_BELOW_CONC:-0}" \
        "PREFILL_DCP_SIZE=${AGENTX_PREFILL_DCP_SIZE:-}" \
        "DECODE_DCP_SIZE=${AGENTX_DECODE_DCP_SIZE:-}" \
        "DECODE_DP_ATTN=${AGENTX_DECODE_DP_ATTN:-}" \
        "DECODE_NUM_WORKERS=${AGENTX_DECODE_NUM_WORKERS:-}" \
        "DURATION=${AGENTX_DURATION:-}" \
        "FAST=${AGENTX_FAST:-}" \
        "EVAL_SUITES=${EVAL_SUITES:-}"
) || { log "FATAL: $CONFIG failed to load; the engines would have failed the same way"; exit 2; }
while IFS='=' read -r _k _v; do
    printf -v "CFG_${_k}" '%s' "$_v"
done <<< "$_cfg"
unset _k _v
# What fronts the pair: vllm-router in its prefill/decode mode (the default;
# the image carries the binary) or the toy proxy (examples/disagg,
# AGENTX_PROXY=toy). Same two-hop protocol either way.
case "$CFG_PROXY" in toy|router) ;; *) log "FATAL: $CONFIG sets AGENTX_PROXY='$CFG_PROXY'; expected toy or router"; exit 2 ;; esac
for _req in CFG_MODEL_PREFIX CFG_PRECISION; do
    [ -n "${!_req}" ] || { log "FATAL: $CONFIG declares no AGENTX_${_req#CFG_}"; exit 2; }
done

CONC_LIST=$(printf '%s' "${CFG_CONC_LIST:-}" | tr ' ' ',')
[ -n "$CONC_LIST" ] || { log "FATAL: $CONFIG declares no AGENTX_CONC_LIST"; exit 2; }
IFS=',' read -r -a CONCS <<< "$CONC_LIST"
MAX_CONC=1
for c in "${CONCS[@]}"; do
    [[ "$c" =~ ^[1-9][0-9]*$ ]] || { log "FATAL: bad concurrency '$c' in '$CONC_LIST'"; exit 1; }
    [ "$c" -gt "$MAX_CONC" ] && MAX_CONC=$c
done
NEED_SEQS=$((2 * MAX_CONC)); [ "$NEED_SEQS" -lt 4 ] && NEED_SEQS=4
if [ "${CFG_MAX_NUM_SEQS:-0}" -lt "$NEED_SEQS" ]; then
    # A config may cap the engine below the replay's concurrency on purpose (an
    # agentic session idles between turns), and say so.
    if [ "${CFG_ALLOW_SEQS_BELOW_CONC:-0}" = 1 ]; then
        log "WARNING: $CONFIG sets MAX_NUM_SEQS=$CFG_MAX_NUM_SEQS under the $NEED_SEQS that" \
            "concurrencies ${CONCS[*]} would need; it allows that (AGENTX_ALLOW_SEQS_BELOW_CONC=1)"
    else
        log "FATAL: $CONFIG sets MAX_NUM_SEQS=$CFG_MAX_NUM_SEQS, but concurrencies ${CONCS[*]}" \
            "need at least $NEED_SEQS (2 x $MAX_CONC). Raise it in the config."
        exit 2
    fi
fi

# What tokens per dollar is costed over: PHYSICAL chips, both engines, stated by
# the manifest because only it knows what was allocated. TP x DP is ranks, and on
# v7x that is twice the chips, so deriving it here would halve the figure.
: "${AGENTX_CHIPS:?the manifest must state the physical chip count (32 for two 2x2x4 slices)}"
case "$AGENTX_CHIPS" in ''|*[!0-9]*|0) log "FATAL: bad AGENTX_CHIPS '$AGENTX_CHIPS'"; exit 2 ;; esac
CHIPS="$AGENTX_CHIPS"
RANKS=$(( CFG_TP * CFG_DP * 2 ))
if [ "$RANKS" -ne $(( CHIPS * 2 )) ]; then
    log "WARNING: the pair runs $RANKS ranks on $CHIPS chips, which is not the" \
        "two-per-chip v7x shape; check AGENTX_CHIPS is chips and not ranks"
fi
# The shape InferenceX files the row and its evals under, stated once here for
# both clients: each role TP x DP with EP across both when the config enables
# it, disaggregated. Not the chip count, which is --chips.
EP=1; [ "$CFG_ENABLE_EP" != true ] || EP=$(( CFG_TP * CFG_DP ))
ix_export_topology "$CFG_TP" "$CFG_DP" "$EP" 1
# What plain TP x DP does not say, from a config that states it - DCP, and
# decode's attention DP - so the row tells such points apart.
[ -z "$CFG_PREFILL_DCP_SIZE" ] || export PREFILL_DCP_SIZE="$CFG_PREFILL_DCP_SIZE"
[ -z "$CFG_DECODE_DCP_SIZE" ] || export DECODE_DCP_SIZE="$CFG_DECODE_DCP_SIZE"
[ -z "$CFG_DECODE_DP_ATTN" ] || export DECODE_DP_ATTN="$CFG_DECODE_DP_ATTN"
[ -z "$CFG_DECODE_NUM_WORKERS" ] || export DECODE_NUM_WORKERS="$CFG_DECODE_NUM_WORKERS"
# The probe's size: the step's, else the config's, else agentx_client.sh's.
GSM8K_LIMIT="${AGENTX_GSM8K_LIMIT:-$CFG_GSM8K_LIMIT}"
# The replay's length and fast mode: the environment's, else the config's (the
# Oct 13 and Oct 16 recipe points run for one hour).
DURATION="${AGENTX_DURATION:-$CFG_DURATION}"
FAST="${AGENTX_FAST:-$CFG_FAST}"

POST_EVAL_SUITES="$CFG_POST_EVAL_SUITES"
[ "${AGENTX_SKIP_POST_EVAL:-0}" != 1 ] || POST_EVAL_SUITES="-"
# A smoke proves the path - lm-eval installs, the proxy streams tool calls,
# validate_scores reads the staging - in minutes, with results that are
# marked as not the gate: a GSM8K slice (InferenceX's EVAL_LIMIT) and the
# verifier's two-case suite.
SMOKE="${AGENTX_EVAL_SMOKE:-0}"
case "$SMOKE" in 0|1) ;; *) log "FATAL: AGENTX_EVAL_SMOKE must be 0 or 1, not '$SMOKE'"; exit 2 ;; esac
# run_eval_flow.sh's accuracy suites. A smoke promises minutes and a replay-only
# run promises throughput, so neither runs them.
FLOW_EVAL_SUITES="${K3_EVAL_SUITES:-${CFG_EVAL_SUITES:-}}"
if [ "$SMOKE" = 1 ] || [ "${AGENTX_SKIP_POST_EVAL:-0}" = 1 ]; then
    FLOW_EVAL_SUITES=none
fi
K3_PERF_SUITES_EFFECTIVE="${K3_PERF_SUITES:-none}"
K3_RUN_BENCH_SERVE=0
if [ -n "${K3_PERF_SUITES+set}" ]; then
    if [ -z "${K3_PERF_SUITES// /}" ]; then
        log "FATAL: K3_PERF_SUITES cannot be empty (expected bench_serve, all, or none)"
        exit 2
    fi
    IFS=',' read -r -a _k3_perf_items <<< "$K3_PERF_SUITES"
    for _raw_item in "${_k3_perf_items[@]}"; do
        _item="${_raw_item// /}"
        case "$_item" in
            none) ;;
            all|bench_serve) K3_RUN_BENCH_SERVE=1 ;;
            *)
                log "FATAL: unknown K3_PERF_SUITES item '$_item' (expected bench_serve, all, or none)"
                exit 2
                ;;
        esac
    done
fi
EVAL_JOB_SUITES="$CFG_EVAL_JOB_SUITES"
GSM8K_LIMIT_ARG=""
if [ "$SMOKE" = 1 ]; then
    GSM8K_LIMIT_ARG=20
    POST_EVAL_SUITES="${POST_EVAL_SUITES//kimi_tool_call_schema_full/kimi_tool_call_schema}"
    EVAL_JOB_SUITES="${EVAL_JOB_SUITES//kimi_tool_call_schema_full/kimi_tool_call_schema}"
fi

log "config=$CONFIG concs=${CONCS[*]} max_num_seqs=$CFG_MAX_NUM_SEQS chips=$CHIPS ranks=$RANKS spec=$CFG_SPEC_METHOD" \
    "prefill=$PREFILL_HOST decode=$DECODE_HOST proxy=$CFG_PROXY eval_only=$EVAL_ONLY smoke=$SMOKE" \
    "post_eval_suites=$POST_EVAL_SUITES"

proxy_pid=""
# shellcheck disable=SC2317  # run by the trap
cleanup() {
    [ -n "$proxy_pid" ] && kill "$proxy_pid" 2>/dev/null
    if [ -n "$(ls -A "$ARTIFACTS_DIR" 2>/dev/null)" ] && command -v buildkite-agent >/dev/null 2>&1; then
        # aiperf writes server_metrics_export.json per point, and at this context
        # it was 357 MB in build 247 - one sample per metric per scrape for the
        # whole window. The CSV beside it carries the same series, so drop the
        # JSON rather than upload it every night.
        find "$ARTIFACTS_DIR" -name server_metrics_export.json -delete 2>/dev/null
        (cd "$(dirname "$ARTIFACTS_DIR")" && buildkite-agent artifact upload "$(basename "$ARTIFACTS_DIR")/**/*") \
            || log "ERROR: results were produced but could not be uploaded"
    fi
}
# A cancelled build sends TERM, which skips an EXIT trap unless the script exits
# on it. Exiting runs cleanup once, so the points that did finish are uploaded,
# and the script does not resume into the evals on a terminating pod.
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# wait_health <url> <what>: the engines stream 1.5 TB and compile, so the bound
# is hours. 4 h by default; AGENTX_READY_WAIT_MIN overrides it.
wait_health() {
    local url="$1" what="$2" deadline=$(( SECONDS + ${AGENTX_READY_WAIT_MIN:-240} * 60 ))
    log "waiting for $what at $url"
    until [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$url" || true)" = "200" ]; do
        if [ "$SECONDS" -ge "$deadline" ]; then
            log "FATAL: $what never became ready"
            return 1
        fi
        sleep 30
    done
    log "$what is ready"
}
wait_health "http://${PREFILL_HOST}:${PORT}/health" "the prefill head" || exit 1
wait_health "http://${DECODE_HOST}:${PORT}/health" "the decode head" || exit 1

# The block geometry each engine settled on: the pair only transfers KV when the
# two agree.
for url in "http://${PREFILL_HOST}:${PORT}" "http://${DECODE_HOST}:${PORT}"; do
    log "cache config at $url:"
    curl -sf --max-time 30 "$url/metrics" | grep -m1 '^vllm:cache_config_info' || true
done

# Both engines, prefill first, as srt_agentic.sh orders them: the proxy fronting
# the pair has no /metrics of its own, so aiperf reads each engine's.
export AIPERF_SERVER_METRICS_URLS="http://${PREFILL_HOST}:${PORT}/metrics,http://${DECODE_HOST}:${PORT}/metrics"

log "starting the $CFG_PROXY proxy on port $PROXY_PORT"
if [ "$CFG_PROXY" = router ]; then
    # The request timeout covers a full decode; retries off so a failed hop
    # fails the request instead of prefilling it twice.
    vllm-router --host 0.0.0.0 --port "$PROXY_PORT" \
        --vllm-pd-disaggregation \
        --prefill "http://${PREFILL_HOST}:${PORT}" \
        --decode "http://${DECODE_HOST}:${PORT}" \
        --policy consistent_hash \
        --request-timeout-secs 5000 --worker-startup-timeout-secs 300 \
        --health-check-interval-secs 30 --disable-retries \
        --prometheus-host 0.0.0.0 --prometheus-port $((PROXY_PORT + 1)) \
        >"$RESULTS_DIR/proxy.log" 2>&1 &
    proxy_pid=$!
    proxy_health="health"
else
    python3 examples/disagg/toy_proxy_server.py \
        --host 0.0.0.0 --port "$PROXY_PORT" \
        --prefiller-hosts "$PREFILL_HOST" --prefiller-ports "$PORT" \
        --decoder-hosts "$DECODE_HOST" --decoder-ports "$PORT" \
        >"$RESULTS_DIR/proxy.log" 2>&1 &
    proxy_pid=$!
    proxy_health="healthcheck"
fi
if ! timeout 120 bash -c "until curl -sf -o /dev/null http://127.0.0.1:${PROXY_PORT}/${proxy_health}; do sleep 2; done"; then
    log "FATAL: the proxy did not come up"
    tail -50 "$RESULTS_DIR/proxy.log" || true
    exit 1
fi

# Only upload to BigQuery when BQ_UPLOAD=1, not on a PR, and either outside
# Buildkite (BUILDKITE_BRANCH unset) or on main.
should_upload_bq() {
    [ "${BQ_UPLOAD:-0}" = "1" ] \
        && [ "${BUILDKITE_PULL_REQUEST:-false}" = "false" ] \
        && { [ -z "${BUILDKITE_BRANCH:-}" ] || [ "$BUILDKITE_BRANCH" = "main" ]; }
}

run_unified_eval_flow() {
    local eval_suites="$FLOW_EVAL_SUITES"
    local perf_suites="${1:-none}"
    local baseline_cfg="${K3_BASELINE_CONFIG:-kimi-k3-tp32-ep}"
    if { [ -z "$eval_suites" ] || [ "$eval_suites" = "none" ]; } \
        && { [ -z "$perf_suites" ] || [ "$perf_suites" = "none" ]; }; then
        return 0
    fi
    log "running run_eval_flow.sh (--eval-suites ${eval_suites:-none} --perf-suites ${perf_suites:-none}) against the proxy"
    local flow_args=(
        --config "$CONFIG"
        --baseline-config "$baseline_cfg"
        --base-url "http://127.0.0.1:$PROXY_PORT"
        --eval-suites "${eval_suites:-none}"
        --perf-suites "${perf_suites:-none}"
    )
    if ! should_upload_bq; then
        flow_args+=(--skip-db-upload)
    fi
    if [ -n "$perf_suites" ] && [ "$perf_suites" != "none" ]; then
        flow_args+=(--skip-perf-check)
    fi
    K3_1P1D_ROLE=decode AGENTX_CHIPS="$CHIPS" \
        bash "$REPO_DIR/scripts/vllm/benchmarking/run_eval_flow.sh" "${flow_args[@]}"
}

# --server-url is the proxy, so every request takes the prefill-then-decode path,
# and the model card comes from its /v1/models. --engine-url is where /metrics is
# read instead: the proxy has none, and the queue depth and preemption counters
# are one engine's.
if [ "$EVAL_ONLY" = 1 ]; then
    # At the top of the ladder: InferenceX evaluates a multi-node deployment at
    # its highest concurrency of 16 or more, else its highest.
    log "running the AgentX evals ($EVAL_JOB_SUITES) against the proxy"
    bash "$IX_DIR/agentx_eval_client.sh" \
        --server-url "http://127.0.0.1:$PROXY_PORT" \
        --engine-url "http://${DECODE_HOST}:${PORT}" \
        --suites "$EVAL_JOB_SUITES" \
        --eval-conc "$MAX_CONC" \
        --chips "$CHIPS" \
        --results-dir "$RESULTS_DIR" \
        --spec-method "$CFG_SPEC_METHOD" \
        --model-prefix "$CFG_MODEL_PREFIX" \
        --precision "$CFG_PRECISION" \
        ${AGENTX_IX_REF:+--ix-ref "$AGENTX_IX_REF"} \
        ${GSM8K_LIMIT_ARG:+--gsm8k-limit "$GSM8K_LIMIT_ARG"} \
        ${AGENTX_GCS_ROOT:+--gcs-root "$AGENTX_GCS_ROOT"}
    rc=$?
    log "the AgentX eval client finished with rc=$rc"
    if [ -n "${K3_EVAL_SUITES:-}" ]; then
        flow_rc=0
        run_unified_eval_flow "none" || flow_rc=$?
        [ "$rc" -ne 0 ] || rc=$flow_rc
    fi
    exit "$rc"
fi

rc=0
if [ "$K3_RUN_BENCH_SERVE" = 0 ] && [ "${AGENTX_SKIP_REPLAY:-0}" != "1" ]; then
    _norm_eval_suites=",${FLOW_EVAL_SUITES//[[:space:]]/},"
    _replay_gsm8k_limit="$GSM8K_LIMIT"
    if [ -z "${AGENTX_GSM8K_LIMIT+set}" ] \
        && { [[ "$_norm_eval_suites" == *",gsm8k,"* ]] || [[ "$_norm_eval_suites" == *",all,"* ]]; }; then
        _replay_gsm8k_limit="0"
    fi
    log "running the AgentX client against the proxy"
    bash "$IX_DIR/agentx_client.sh" \
        --server-url "http://127.0.0.1:$PROXY_PORT" \
        --engine-url "http://${DECODE_HOST}:${PORT}" \
        --conc-list "$CONC_LIST" \
        --chips "$CHIPS" \
        --results-dir "$RESULTS_DIR" \
        --label "agentx_${CONFIG//\//_}" \
        --spec-method "$CFG_SPEC_METHOD" \
        --model-prefix "$CFG_MODEL_PREFIX" \
        --precision "$CFG_PRECISION" \
        --gsm8k-conc "${AGENTX_GSM8K_CONC:-$MAX_CONC}" \
        ${DURATION:+--duration "$DURATION"} \
        ${FAST:+--fast "$FAST"} \
        ${AGENTX_IX_REF:+--ix-ref "$AGENTX_IX_REF"} \
        ${_replay_gsm8k_limit:+--gsm8k-limit "$_replay_gsm8k_limit"} \
        ${AGENTX_GCS_ROOT:+--gcs-root "$AGENTX_GCS_ROOT"}
    rc=$?
    log "the AgentX client finished with rc=$rc"
    # Surface agentx_client.sh's reasoning-patched GSM8K probe as results_gsm8k.json
    # so GSM8K is recorded once without a second unpatched lm_eval run.
    python3 -c '
import pathlib, shutil, sys
results_dir, eval_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
probe_jsons = sorted(
    results_dir.glob("gsm8k_c*/**/results*.json"),
    key=lambda p: p.stat().st_mtime,
)
if probe_jsons:
    for dest_dir in (results_dir, eval_dir):
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(probe_jsons[-1], dest_dir / "results_gsm8k.json")
' "$RESULTS_DIR" "$ARTIFACTS_DIR/$CONFIG"
fi

if [ "$POST_EVAL_SUITES" != "-" ]; then
    # InferenceX's post-eval for a Kimi K3 point: the tool-call schema suite
    # on the pair the ladder just ran on, after the replay so it never
    # shares the window. A dead pair fails here on its own; a failed point
    # does not skip the suite, since the schema verdict is still worth having.
    log "running the post-replay evals ($POST_EVAL_SUITES) against the proxy"
    bash "$IX_DIR/agentx_eval_client.sh" \
        --server-url "http://127.0.0.1:$PROXY_PORT" \
        --engine-url "http://${DECODE_HOST}:${PORT}" \
        --suites "$POST_EVAL_SUITES" \
        --eval-conc "$MAX_CONC" \
        --chips "$CHIPS" \
        --results-dir "$RESULTS_DIR/post-eval" \
        --spec-method "$CFG_SPEC_METHOD" \
        --model-prefix "$CFG_MODEL_PREFIX" \
        --precision "$CFG_PRECISION" \
        ${AGENTX_IX_REF:+--ix-ref "$AGENTX_IX_REF"} \
        ${AGENTX_GCS_ROOT:+--gcs-root "$AGENTX_GCS_ROOT"}
    erc=$?
    log "the post-replay evals finished with rc=$erc"
    [ "$rc" -ne 0 ] || rc=$erc
fi

flow_rc=0
run_unified_eval_flow "$K3_PERF_SUITES_EFFECTIVE" || flow_rc=$?
[ "$rc" -ne 0 ] || rc=$flow_rc
exit "$rc"
