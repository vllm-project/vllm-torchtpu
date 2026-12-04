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

# InferenceX's quality evals for an AgentX row, against a server that is already
# serving. A row is not accepted on its own (infx/evals/EVALS.md): GSM8K runs as
# a separate eval-only job on the same deployment at its highest eval
# concurrency, against the thresholds.yaml floor, and a Kimi K3 point runs the
# Kimi-Vendor-Verifier tool-call schema suite after its replay. This runs either
# list of suites, against a local or remote endpoint; the caller says which.
# Not specific to a model.
#
#   agentx_eval_client.sh --suites gsm8k[,kimi_tool_call_schema_full]
#       --eval-conc N --chips N --model-prefix NAME --precision LABEL
#       [--server-url URL] [--engine-url URL] [--model NAME] [--max-model-len N]
#       [--runner-type tpu7x-32] [--spec-method none] [--results-dir DIR]
#       [--ix-ref SHA] [--gsm8k-limit N] [--gcs-root gs://...] [--port 8000]
#
# The caller also states the deployment's shape with ix_export_topology
# (sweep_lib.sh) before running this.
#
# How a suite runs is InferenceX's: the checkout's benchmark_lib.sh is sourced
# and its run_eval called, as its own srt_eval.sh does. That installs lm-eval
# at their commit with the reasoning patch, fetches the pinned verifier
# (sha256-checked), applies their budgets, writes meta_env.json and stages the
# results; the verdict is their validate_scores.py with their thresholds.yaml,
# keyed by --model-prefix. The one pin here is the InferenceX ref. Every full
# suite also writes gate/results_<suite>.json in --results-dir so
# check_regression.py --mode eval --results-dir <results-dir>/gate reads only
# normalized files without racing the raw per-suite outputs.
#
# run_eval addresses 127.0.0.1:$PORT. An unauthenticated loopback --server-url
# with a port is used directly. Any other target (a remote host, https, a path
# prefix, or any endpoint with a non-empty OPENAI_API_KEY) is bridged by
# loopback_forwarder.py on a local ephemeral port so run_eval keeps
# OPENAI_API_KEY as InferenceX sets it and never traces a gateway secret into
# eval.log; AGENTX_FORWARD_TIMEOUT_SEC overrides its upstream request timeout.
#
# --eval-conc is the deployment's eval concurrency: InferenceX takes a
# multi-node deployment's highest throughput concurrency of 16 or more, else
# its highest (infx/matrix/generate.py); the caller derives it from its ladder.
# --gsm8k-limit N is InferenceX's EVAL_LIMIT smoke slice, not a result the row
# can carry; the gate is the whole split, so --gsm8k-limit skips writing
# gate/results_gsm8k.json. The vendor suites ignore both.
#
# AGENTX_SCRATCH_DIR (default /tmp/.agentx_scratch) holds the InferenceX
# checkout and TMPDIR. Tests point it at a temporary directory.
#
# Exit status: 1 if the server was unreachable, a suite could not run, or any
# suite failed validation; 0 otherwise. summary.md has each suite's verdict.
set -uo pipefail

PORT=8000               # only used when --server-url is absent
IX_SERVER_URL=""
MODEL_ARG=""
MAX_MODEL_LEN_ARG=""
RESULTS_DIR="/perf_eval_results/agentx-evals"
SUITES=""
EVAL_CONC=""
CHIPS=""
RUNNER_TYPE_ARG=""
MODEL_PREFIX_ARG=""
PRECISION_ARG=""
SPEC_METHOD="none"
IX_REF=""               # empty = IX_DEFAULT_REF, the pin in sweep_lib.sh
# Empty is the whole test split, which is what InferenceX gates on.
GSM8K_LIMIT=""
GCS_ARG=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --server-url)    IX_SERVER_URL="$2"; shift 2 ;;
        --engine-url)    IX_ENGINE_URL="$2"; shift 2 ;;
        --model)         MODEL_ARG="$2"; shift 2 ;;
        --max-model-len) MAX_MODEL_LEN_ARG="$2"; shift 2 ;;
        --suites)        SUITES="$2"; shift 2 ;;
        --eval-conc)     EVAL_CONC="$2"; shift 2 ;;
        --chips)         CHIPS="$2"; shift 2 ;;
        --runner-type)   RUNNER_TYPE_ARG="$2"; shift 2 ;;
        --model-prefix)  MODEL_PREFIX_ARG="$2"; shift 2 ;;
        --precision)     PRECISION_ARG="$2"; shift 2 ;;
        --spec-method)   SPEC_METHOD="$2"; shift 2 ;;
        --results-dir)   RESULTS_DIR="$2"; shift 2 ;;
        --ix-ref)        IX_REF="$2"; shift 2 ;;
        --gsm8k-limit)   GSM8K_LIMIT="$2"; shift 2 ;;
        --gcs-root)      GCS_ARG="$2"; shift 2 ;;
        --port)          PORT="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 1 ;;
    esac
done

[ -n "$SUITES" ] || { echo "agentx_eval_client.sh: --suites is required" >&2; exit 2; }
IFS=',' read -r -a _raw_suites <<< "$SUITES"
SUITE_LIST=()
NEEDS_GSM8K=0
for _s in "${_raw_suites[@]}"; do
    s="${_s// /}"
    [ -n "$s" ] || continue
    case "$s" in
        gsm8k) NEEDS_GSM8K=1 ;;
        kimi_tool_call_schema|kimi_tool_call_schema_full) ;;
        *) echo "agentx_eval_client.sh: unknown suite '$s' (gsm8k, kimi_tool_call_schema, kimi_tool_call_schema_full)" >&2; exit 2 ;;
    esac
    SUITE_LIST+=("$s")
done
[ "${#SUITE_LIST[@]}" -gt 0 ] || { echo "agentx_eval_client.sh: --suites is required" >&2; exit 2; }
[[ "$EVAL_CONC" =~ ^[1-9][0-9]*$ ]] || {
    echo "agentx_eval_client.sh: --eval-conc N is required (the deployment's eval concurrency; see the header)" >&2; exit 2
}
case "${CHIPS:-}" in
    ''|*[!0-9]*|0) echo "agentx_eval_client.sh: --chips N is required (the serving deployment's chip count, as agentx_client.sh takes it)" >&2; exit 2 ;;
esac
# The prefix is what thresholds.yaml is keyed by, so a wrong one silently
# applies another model's floor; neither label has a sensible default.
[ -n "$MODEL_PREFIX_ARG" ] || { echo "agentx_eval_client.sh: --model-prefix NAME is required (InferenceX keys its thresholds by it)" >&2; exit 2; }
[ -n "$PRECISION_ARG" ] || { echo "agentx_eval_client.sh: --precision LABEL is required (InferenceX files the row under it)" >&2; exit 2; }
[ -z "$GSM8K_LIMIT" ] || [[ "$GSM8K_LIMIT" =~ ^[1-9][0-9]*$ ]] || {
    echo "agentx_eval_client.sh: --gsm8k-limit must be a positive integer, or empty for the whole split" >&2; exit 2
}
[ -z "$MAX_MODEL_LEN_ARG" ] || [[ "$MAX_MODEL_LEN_ARG" =~ ^[1-9][0-9]*$ ]] || {
    echo "agentx_eval_client.sh: --max-model-len must be a positive integer, got '$MAX_MODEL_LEN_ARG'" >&2; exit 2
}
RUNNER_TYPE="${RUNNER_TYPE_ARG:-tpu7x-$CHIPS}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARKING_DIR="$(cd "$SCRIPT_DIR/../../benchmarking" && pwd)"
ENDPOINT_URL_PY="$BENCHMARKING_DIR/endpoint_url.py"

# Keep the caller's real key out of the exported environment so run_eval
# (whose set -x traces api_key=${OPENAI_API_KEY} into eval.log, which save_now
# uploads to GCS) only sees InferenceX's EMPTY placeholder. Only _curl_api and
# loopback_forwarder.py use _UPSTREAM_API_KEY.
_UPSTREAM_API_KEY="${OPENAI_API_KEY:-}"
_UPSTREAM_API_KEY="${_UPSTREAM_API_KEY#"${_UPSTREAM_API_KEY%%[![:space:]]*}"}"
_UPSTREAM_API_KEY="${_UPSTREAM_API_KEY%"${_UPSTREAM_API_KEY##*[![:space:]]}"}"
[ "$_UPSTREAM_API_KEY" != "EMPTY" ] || _UPSTREAM_API_KEY=""
unset OPENAI_API_KEY

# run_eval only addresses 127.0.0.1:$PORT (benchmark_lib.sh run_lm_eval and
# _run_kimi_tool_call_schema_eval), so PORT has to be the server's port, or the
# forwarder's, rather than the default a bare --port would leave.
NEEDS_LOCAL_FORWARDER=0
if [ -n "$IX_SERVER_URL" ]; then
    _raw_server_url="$IX_SERVER_URL"
    IX_SERVER_URL=$(python3 "$ENDPOINT_URL_PY" normalize "$_raw_server_url") || {
        _shown="$_raw_server_url"
        [[ "$_shown" == *"@"* ]] && _shown="<redacted: contains '@'>"
        echo "agentx_eval_client.sh: invalid --server-url '$_shown'" >&2
        exit 2
    }
    _loopback_port=$(python3 -c '
import sys
from urllib.parse import urlparse
url = urlparse(sys.argv[1])
if (
    url.scheme == "http"
    and url.hostname in ("127.0.0.1", "localhost", "0.0.0.0")
    and not url.path.rstrip("/")
    and url.port is not None
):
    print(url.port)
else:
    print("forward")
' "$IX_SERVER_URL")
    if [ "$_loopback_port" = "forward" ]; then
        NEEDS_LOCAL_FORWARDER=1
    else
        PORT="$_loopback_port"
    fi
fi
# Authenticated loopback servers also go through the forwarder so run_eval
# sends Bearer EMPTY and never receives the real key in its environment.
if [ -n "$_UPSTREAM_API_KEY" ]; then
    NEEDS_LOCAL_FORWARDER=1
    if [ -z "$IX_SERVER_URL" ]; then
        IX_SERVER_URL="http://127.0.0.1:$PORT"
    fi
fi
export IX_SERVER_URL
# Where /metrics is read from to drain between suites; a P/D proxy has none.
IX_ENGINE_URL="${IX_ENGINE_URL:-}"
IX_ENGINE_URL="${IX_ENGINE_URL%/}"
export IX_ENGINE_URL
export PORT

export IX_SWEEP_TAG="agentx-evals"
# shellcheck source=scripts/vllm/benchmark/inferencex/sweep_lib.sh
source "$SCRIPT_DIR/sweep_lib.sh"
IX_REF="${IX_REF:-$IX_DEFAULT_REF}"
# Checked before the server and the checkout so a missing shape fails fast.
ix_require_topology || exit 2

_curl_api() {
    if [ -n "$_UPSTREAM_API_KEY" ]; then
        curl -H "Authorization: Bearer ${_UPSTREAM_API_KEY}" "$@"
    else
        curl "$@"
    fi
}
# sweep_lib.sh's server_alive and ix_engine_queue_depth, plus the bearer token
# an authenticated gateway needs.
server_alive() { _curl_api -sf --max-time 10 "$(ix_server_url)/v1/models" >/dev/null; }
# No -f, as in sweep_lib.sh: a /metrics 404 (a P/D proxy has none) parses to
# depth 0, where -f would fail every poll and make wait_server_idle wait out
# its whole timeout between suites.
# shellcheck disable=SC2317  # called indirectly by wait_server_idle in sweep_lib.sh
ix_engine_queue_depth() {
    local body
    body=$(_curl_api -s --max-time 30 "$(ix_engine_url)/metrics") || return 1
    [ -n "$body" ] || return 1
    printf '%s' "$body" \
        | awk '/^vllm:num_requests_(running|waiting)( |\{)/{s+=$NF} END{print s+0}'
}

mkdir -p "$RESULTS_DIR"
RESULTS_DIR="$(cd "$RESULTS_DIR" && pwd)"
GATE_DIR="$RESULTS_DIR/gate"
# Remove any prior run's outputs for the requested suites right away so an
# early exit (unreachable server, failed InferenceX checkout, or mid-loop
# server death) cannot leave stale files for check_regression.py to pick up.
for _suite in "${SUITE_LIST[@]}"; do
    rm -rf "${RESULTS_DIR:?}/${_suite:?}"
    rm -f "$GATE_DIR/results_${_suite}.json" "$RESULTS_DIR/results_${_suite}.json"
done
ix_set_gcs_root "$GCS_ARG"

_forward_pid=""
_forward_port_file=""
# shellcheck disable=SC2317  # run by the EXIT trap
cleanup() {
    if [ -n "$_forward_pid" ]; then
        kill "$_forward_pid" 2>/dev/null || true
    fi
    if [ -n "$_forward_port_file" ]; then
        rm -f "$_forward_port_file" 2>/dev/null || true
    fi
    log "cleanup"
    log "results dir:"; find "$RESULTS_DIR" -maxdepth 3 2>/dev/null | head -60
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if ! server_alive; then
    log "FATAL: no server answering /v1/models at $(ix_server_url)"
    exit 1
fi

# InferenceX's run_eval addresses 127.0.0.1:$PORT directly and traces
# OPENAI_API_KEY into eval.log, so bridge remote, path-prefixed, or
# authenticated targets onto a local ephemeral port.
if [ "$NEEDS_LOCAL_FORWARDER" = 1 ]; then
    _forward_port_file=$(mktemp)
    OPENAI_API_KEY="$_UPSTREAM_API_KEY" \
        python3 "$SCRIPT_DIR/loopback_forwarder.py" \
        "$IX_SERVER_URL" "$_forward_port_file" \
        ${AGENTX_FORWARD_TIMEOUT_SEC:+--timeout "$AGENTX_FORWARD_TIMEOUT_SEC"} &
    _forward_pid=$!
    for _ in $(seq 1 50); do
        if [ -s "$_forward_port_file" ]; then
            PORT=$(cat "$_forward_port_file")
            export PORT
            break
        fi
        if ! kill -0 "$_forward_pid" 2>/dev/null; then
            log "FATAL: local loopback forwarder exited before binding a port"
            exit 1
        fi
        sleep 0.1
    done
    # PORT is still the upstream or default port until the port file appears;
    # never probe that. Probe without _curl_api so forwarder auth injection is
    # exercised too.
    if [ ! -s "$_forward_port_file" ] || ! curl -sf --max-time 10 "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
        log "FATAL: local loopback forwarder to $IX_SERVER_URL did not come up"
        exit 1
    fi
fi

log "server=$(ix_server_url) (local_port=$PORT) suites=${SUITE_LIST[*]} eval_conc=$EVAL_CONC gsm8k_limit=${GSM8K_LIMIT:-all} ix_ref=$IX_REF"
# The served name and the context window, from /v1/models (with optional CLI
# overrides): every request carries the name, an explicit --model is verified
# against /v1/models so typos fail fast, and the context is run_lm_eval's
# EVAL_MAX_MODEL_LEN, which sizes GSM8K's output budget.
_models_json=$(_curl_api -sf --max-time 30 "$(ix_server_url)/v1/models") \
    || { log "FATAL: cannot read /v1/models from $(ix_server_url)"; exit 1; }
_model_rc=0
_model_info=$(printf '%s' "$_models_json" | python3 -c '
import json, sys
sys.path.insert(0, sys.argv[2])
from endpoint_url import ModelNotServedError, choose_served_model

wanted = sys.argv[1]
payload = json.load(sys.stdin)
data = payload.get("data") if isinstance(payload, dict) else None
if not isinstance(data, list) or not data:
    sys.exit("empty /v1/models data list")
cards = [
    c for c in data
    if isinstance(c, dict) and isinstance(c.get("id"), str) and c["id"].strip()
]
if not cards:
    sys.exit("missing model id in /v1/models")
if wanted:
    listed = [c["id"] for c in cards]
    try:
        model_id = choose_served_model(listed, config_model=wanted)
    except ModelNotServedError:
        served = ", ".join(listed)
        print(
            f"--model {wanted!r} is not a model the endpoint serves (it lists: {served})",
            file=sys.stderr,
        )
        sys.exit(3)
    card = next(c for c in cards if c["id"] == model_id)
else:
    card = cards[0]
    model_id = card["id"]
ctx = card.get("max_model_len") or 0
print(f"{model_id}\t{ctx}")
' "$MODEL_ARG" "$BENCHMARKING_DIR") || _model_rc=$?
if [ "$_model_rc" -eq 3 ]; then
    log "FATAL: --model '$MODEL_ARG' is not served by $(ix_server_url)"
    exit 1
elif [ "$_model_rc" -ne 0 ]; then
    log "FATAL: cannot parse /v1/models from $(ix_server_url)"
    exit 1
fi
IFS=$'\t' read -r MODEL CTX <<< "$_model_info"
if [ -n "$MAX_MODEL_LEN_ARG" ]; then
    CTX="$MAX_MODEL_LEN_ARG"
fi
if [ "$NEEDS_GSM8K" = 1 ] && [ "${CTX:-0}" -le 0 ] 2>/dev/null; then
    log "FATAL: gsm8k requires max_model_len (server did not report it; pass --max-model-len)"
    exit 1
fi
log "served model: $MODEL, context ${CTX:-0}"

# ---- Scratch and the InferenceX checkout ------------------------------------
SCRATCH="${AGENTX_SCRATCH_DIR:-/tmp/.agentx_scratch}"
mkdir -p "$SCRATCH"
export TMPDIR="$SCRATCH/tmp"; mkdir -p "$TMPDIR"
# Sets IX_ROOT and IX_EVALS; the same checkout agentx_client.sh would reuse.
ix_checkout "$SCRATCH/InferenceX" "$IX_REF" || exit $?
log "InferenceX $(git -C "$SCRATCH/InferenceX" rev-parse --short HEAD) (tree $IX_ROOT)"
for f in benchmarks/benchmark_lib.sh benchmarks/runtime_settings.sh \
         infx/evals/thresholds.yaml infx/evals/validate_scores.py; do
    [ -f "$IX_ROOT/$f" ] || { log "FATAL: no $f in the InferenceX checkout at $IX_ROOT"; exit 1; }
done

# ---- InferenceX's eval library -----------------------------------------------
# Their runtime defaults first (OPENAI_API_KEY=EMPTY, the endpoint-ready
# timeouts run_eval waits with), then the library, as agentx_client.sh does for
# the replay. The library does not touch the server when sourced. Leave
# OPENAI_API_KEY as InferenceX sets it; _UPSTREAM_API_KEY stays private to
# _curl_api and loopback_forwarder.py.
# shellcheck disable=SC1091
source "$IX_ROOT/benchmarks/runtime_settings.sh"
export INFMAX_CONTAINER_WORKSPACE="$IX_ROOT"
# shellcheck disable=SC1091
source "$IX_ROOT/benchmarks/benchmark_lib.sh"

# What run_eval, _write_lm_eval_meta_json and validate_scores read, with the
# names multi_node/srt_eval.sh and llm-d/server.sh hand them. The deployment's
# shape (PREFILL_*, DECODE_*) comes from the caller, the same export the replay
# ran under, so InferenceX matches this eval to its row; meta_env.json's tp and
# ep are bridged from it (bridge_disagg_eval_metadata).
export MODEL MODEL_NAME="$MODEL"
export EVAL_ONLY=true IS_AGENTIC=1 IS_MULTINODE
export EVAL_CONCURRENT_REQUESTS="$EVAL_CONC" CONC="$EVAL_CONC"
export EVAL_MAX_MODEL_LEN="$CTX"
export MODEL_PREFIX="$MODEL_PREFIX_ARG" PRECISION="$PRECISION_ARG" FRAMEWORK=vllm
export RUNNER_TYPE SPEC_DECODING="$SPEC_METHOD"
export IMAGE="${BUILDKITE_COMMIT:-local}"
# EVAL_LIMIT is run_lm_eval's smoke slice; the vendor suites ignore it.
[ -z "$GSM8K_LIMIT" ] || export EVAL_LIMIT="$GSM8K_LIMIT"

normalize_suite_results() {
    local suite="$1" suite_dir="$2" out_json="$3"
    python3 -c '
import json, math, pathlib, sys
suite, suite_dir, out_path, bench_dir = (
    sys.argv[1],
    pathlib.Path(sys.argv[2]),
    pathlib.Path(sys.argv[3]),
    sys.argv[4],
)
sys.path.insert(0, bench_dir)
from check_regression import ACC_KEYS, stderr_key

def is_valid_score(val):
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
        and 0.0 <= float(val) <= 1.0
    )

def ensure_check_regression_metric(metrics, copy_stderr):
    if not isinstance(metrics, dict):
        return False
    if any(is_valid_score(metrics.get(k)) for k in ACC_KEYS):
        return True
    fallback_keys = ["exact_match,strict-match"]
    for key in metrics:
        base, _, _ = key.partition(",")
        if key not in fallback_keys and not base.endswith("_stderr") and base in ("exact_match", "acc"):
            fallback_keys.append(key)
    for key in fallback_keys:
        val = metrics.get(key)
        if is_valid_score(val):
            metrics["acc,none"] = float(val)
            err_val = metrics.get(stderr_key(key))
            if copy_stderr and is_valid_score(err_val):
                metrics["acc_stderr,none"] = float(err_val)
            return True
    return False

# lm-eval writes results*.json for gsm8k, and kimi_vendor_eval.py writes
# results_kimi_vendor_<timestamp>.json in the same shape.
lm_jsons = sorted(
    suite_dir.rglob("results*.json"),
    key=lambda p: p.stat().st_mtime,
)
if not lm_jsons:
    sys.exit(f"No results*.json found for {suite} under {suite_dir}")
try:
    payload = json.loads(lm_jsons[-1].read_text())
except (OSError, json.JSONDecodeError) as err:
    sys.exit(f"Failed to read {lm_jsons[-1]} for {suite}: {err}")
results = payload.get("results") if isinstance(payload, dict) else None
metrics = results.get(suite) if isinstance(results, dict) else None
# A gsm8k variant task (gsm8k_cot) files its metrics under its own name.
if metrics is None and suite == "gsm8k" and isinstance(results, dict) and len(results) == 1:
    only_metrics = next(iter(results.values()))
    if isinstance(only_metrics, dict):
        metrics = dict(only_metrics)
        results[suite] = metrics
# kimi_vendor_eval.py writes a constant exact_match_stderr of 0.0, not a
# measured one. Copied, check_regression.py would read the run as exact and
# narrow the gate.
if not ensure_check_regression_metric(metrics, copy_stderr=suite == "gsm8k"):
    sys.exit(
        f"{lm_jsons[-1]} does not contain a valid accuracy metric for {suite}"
    )
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(payload, indent=2) + "\n")
' "$suite" "$suite_dir" "$out_json" "$BENCHMARKING_DIR"
}

# ---- Run each suite, then judge it --------------------------------------------
# One directory per suite, which is the cwd run_eval stages into: with EVAL_ONLY
# and an agentic scenario it calls append_lm_eval_summary itself, which writes
# meta_env.json beside the results*.json and removes its scratch
# EVAL_RESULT_DIR. validate_scores.py globs that same directory.
FAIL=0
: > "$RESULTS_DIR/summary.md"
for idx in "${!SUITE_LIST[@]}"; do
    suite="${SUITE_LIST[$idx]}"
    dir="$RESULTS_DIR/$suite"
    gate_json="$GATE_DIR/results_${suite}.json"
    rm -rf "$dir"
    rm -f "$gate_json" "$RESULTS_DIR/results_${suite}.json"
    log "===== $suite ($((idx+1))/${#SUITE_LIST[@]}) ====="
    if ! server_alive; then log "FATAL: server down before $suite"; FAIL=1; break; fi
    mkdir -p "$dir"
    case "$suite" in
        gsm8k)                  export EVAL_FRAMEWORK=lm-eval; unset EVAL_SUITE ;;
        kimi_tool_call_schema*) export EVAL_FRAMEWORK=kimi-vendor EVAL_SUITE="$suite" ;;
    esac
    export EVAL_RESULT_DIR="$dir/raw"
    T0=$(date +%s)
    ( cd "$dir" && unset _UPSTREAM_API_KEY && run_eval --port "$PORT" ) > "$dir/eval.log" 2>&1
    rc=$?
    tail -25 "$dir/eval.log" | cut -c1-300
    log "$suite: run_eval rc=$rc wall $(( $(date +%s) - T0 )) s"
    # Their gate, as their workflow runs it after the upload
    # (.github/workflows/benchmark-multinode-tmpl.yml): the thresholds and the
    # metric come from the checkout, the prefix from meta_env.json.
    ( cd "$dir" && PYTHONPATH="$IX_ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 -P \
        -m infx.evals.validate_scores --expected-concs "$EVAL_CONC" ) > "$dir/validate.log" 2>&1
    vrc=$?
    cat "$dir/validate.log"

    if [ "$rc" -eq 0 ]; then
        if [ "$suite" = gsm8k ] && [ -n "$GSM8K_LIMIT" ]; then
            log "$suite: skipping $gate_json (--gsm8k-limit=$GSM8K_LIMIT is a smoke slice)"
        elif ! normalize_suite_results "$suite" "$dir" "$gate_json"; then
            log "ERROR: failed to write normalized gate/results_${suite}.json for $suite"
            rc=1
        fi
    fi

    if [ "$rc" -ne 0 ] || [ "$vrc" -ne 0 ]; then
        FAIL=1
        verdict="FAIL (eval rc=$rc, validate rc=$vrc)"
    else
        verdict="PASS"
    fi
    [ -z "$GSM8K_LIMIT" ] || [ "$suite" != gsm8k ] \
        || verdict="$verdict - limit $GSM8K_LIMIT, a smoke, not the gate"
    { echo "### $suite: $verdict"; echo
      grep -E '^(PASS|FAIL|WARN)' "$dir/validate.log" | sed 's/^/    /'; echo; } >> "$RESULTS_DIR/summary.md"
    if [ -f "$gate_json" ]; then
        save_now "$dir" "$GATE_DIR" "$RESULTS_DIR/summary.md"
    else
        save_now "$dir" "$RESULTS_DIR/summary.md"
    fi
    if [ "$idx" -lt $(( ${#SUITE_LIST[@]} - 1 )) ]; then
        wait_server_idle || log "WARNING: the engine did not drain after $suite"
    fi
done

log "===== summary ($MODEL_PREFIX_ARG $PRECISION_ARG on $RUNNER_TYPE, eval conc $EVAL_CONC) ====="
cat "$RESULTS_DIR/summary.md"
server_alive || { log "ERROR: server is dead at the end of the evals"; FAIL=1; }
[ "$FAIL" = "0" ] || log "evals finished with failures; exiting 1"
exit $FAIL
