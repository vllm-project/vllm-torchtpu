#!/bin/bash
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

# Self-contained benchmark runner for vllm-torchtpu.
# Starts a vLLM server, runs benchmark_serving.py for each ISL/OSL x concurrency
# combo, saves results locally.
#
# Usage:
#   ./scripts/vllm/benchmarking/run_benchmarks.sh [--config CONFIG_NAME] [--eval EVAL_ID] [--mode MODE] [--results-dir DIR] [--dry-run] [--keep-alive] [--serve-only] [--skip-bench-cells] [--host HOST] [--port PORT] [--base-url URL] [--served-model-name NAME]
#
#   --serve-only       start the config's server and wait on it, running no benchmark
#   --skip-bench-cells start the server (if local) and write config.json without running bench cells
#   --base-url URL     API root of a running server (cannot be combined with --host or --port)
#   --served-model-name NAME
#                      model name sent in requests to a running server. Direct
#                      --host/--base-url runs do not query /v1/models and send
#                      the name unchecked; use run_eval_flow.sh to validate it
#                      against the endpoint's model list first.
#
# Examples:
#   ./scripts/vllm/benchmarking/run_benchmarks.sh --config qwen3-0.6b-smoke
#   ./scripts/vllm/benchmarking/run_benchmarks.sh --config qwen3-coder-480b-fp8-tp8-ep
#
# Available configs (in scripts/vllm/benchmarking/configs/):
#   qwen3-coder-480b-fp8-tp8-ep  - Nightly target (TP=8, EP, FP8)
#   qwen3-coder-30b-tp8-ep       - Nightly: Qwen3-Coder-30B-A3B-Instruct (TP=8, EP)
#   qwen3-coder-30b-fp8-tp8-ep   - Guard: Qwen3-Coder-30B-A3B-Instruct-FP8 (TP=8, EP)
#
# Profiler capture (diagnostic only):
#   CAPTURE_PROFILE=1     turn on TPU/XProf trace capture for the bench window.
#                         Server gets --profiler-config.profiler torch +
#                         torch_profiler_dir + ignore_frontend (the last skips
#                         AsyncLLM's CPU profiler we don't read). Traces go to
#                         <results>/profile. Implied when EXTRA_SERVE_ARGS sets
#                         --profiler-config.torch_profiler_dir, which then also
#                         chooses the trace directory; CAPTURE_PROFILE=0 opts
#                         back out. --profile costs roughly +11% TTFT and −4%
#                         throughput, so it runs once more per cell after the
#                         measured run instead of profiling it; the gate and
#                         uploader skip that <cell>.profile.json.
#                         Prefer a single ISL/OSL case for clean
#                         attribution. Recorded as capture_profile + profile_dir
#                         in config.json.
#   PROFILE_NUM_PROMPTS   prompts for that run (default: the cell's concurrency).
#
# Structured decoding:
#   BENCHMARK_EXTRA_BODY  JSON merged into every request body via
#                         --extra-body, e.g. a `structured_outputs` grammar.
#                         Passed as one quoted argument; EXTRA_BENCH_ARGS is
#                         word-split and globbed, which mangles JSON.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

# =============================================================================
# Parse arguments
# =============================================================================
CONFIG_NAME="qwen3-coder-480b-fp8-tp8-ep"
EVAL_REF=""
EVAL_REF_SET=0
DRY_RUN=0
RESULTS_DIR_OVERRIDE="${RESULTS_DIR:-}"
KEEP_ALIVE=0
SERVE_ONLY=0
SKIP_BENCH_CELLS=0
HOST=""
HOST_PORT_CLI=0
PORT="${PORT:-8000}"
BASE_URL=""
BASE_URL_CLI=""
BASE_URL_CLI_SET=0
SERVED_MODEL_NAME_CLI=""
SERVED_MODEL_NAME_CLI_SET=0
START_SERVER=1

# A value never starts with "--", so "--config --dry-run" is a missing value.
require_arg() {
    if [ "$#" -lt 2 ] || [[ "$2" == --* ]]; then
        echo "ERROR: $1 requires a value"
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            require_arg "$@"
            CONFIG_NAME="$2"
            shift 2
            ;;
        # The evaluation manifest a YAML engine takes its workload from. Defaults
        # to the one named after the engine. A configs/*.sh sets its own workload.
        --eval)
            require_arg "$@"
            EVAL_REF="$2"
            EVAL_REF_SET=1
            shift 2
            ;;
        --results-dir)
            require_arg "$@"
            RESULTS_DIR_OVERRIDE="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            echo "*** DRY RUN MODE: commands will be printed but not executed ***"
            shift
            ;;
        --keep-alive)
            KEEP_ALIVE=1
            shift
            ;;
        --serve-only)
            SERVE_ONLY=1
            shift
            ;;
        --skip-bench-cells)
            SKIP_BENCH_CELLS=1
            shift
            ;;
        --host)
            require_arg "$@"
            HOST="$2"
            HOST_PORT_CLI=1
            START_SERVER=0
            shift 2
            ;;
        --mode)
            require_arg "$@"
            BENCHMARK_MODE_CLI="$2"
            shift 2
            ;;
        # A running server by its API root (the URL without /v1), for one
        # that --host and --port cannot name: https, or a path prefix.
        --base-url)
            require_arg "$@"
            BASE_URL_CLI="$2"
            BASE_URL_CLI_SET=1
            shift 2
            ;;
        # The name the server serves the model under, when it is not MODEL.
        # MODEL still names the tokenizer.
        --served-model-name)
            require_arg "$@"
            SERVED_MODEL_NAME_CLI="$2"
            SERVED_MODEL_NAME_CLI_SET=1
            shift 2
            ;;
        --port)
            require_arg "$@"
            PORT="$2"
            HOST_PORT_CLI=1
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            echo "Usage: $0 [--config CONFIG_NAME] [--eval EVAL_ID] [--mode MODE] [--results-dir DIR] [--dry-run] [--keep-alive] [--serve-only] [--skip-bench-cells] [--host HOST] [--port PORT] [--base-url URL] [--served-model-name NAME]"
            exit 1
            ;;
    esac
done

if [ "$BASE_URL_CLI_SET" = "1" ]; then
    if [ -z "$BASE_URL_CLI" ]; then
        echo "ERROR: --base-url cannot be empty"
        exit 1
    fi
    if [ "$HOST_PORT_CLI" = "1" ]; then
        echo "ERROR: --base-url cannot be combined with --host or --port"
        exit 1
    fi
    BASE_URL=$(python3 "$SCRIPT_DIR/endpoint_url.py" normalize "$BASE_URL_CLI")
    START_SERVER=0
fi

if [ "$SERVED_MODEL_NAME_CLI_SET" = "1" ]; then
    if [ -z "$SERVED_MODEL_NAME_CLI" ]; then
        echo "ERROR: --served-model-name cannot be empty"
        exit 1
    fi
    if [ "$START_SERVER" = "1" ]; then
        echo "ERROR: --served-model-name needs a running server (--base-url, or --host and --port)"
        exit 1
    fi
fi

if [ -z "$HOST" ]; then
    HOST="localhost"
fi

# =============================================================================
# Load config
# =============================================================================
# CONFIG_SOURCE is the shell code that sets the config's variables: a source of
# configs/<name>.sh, or the assignments rendered from a co-located YAML engine.
if [ "$EVAL_REF_SET" = "1" ] && [ -z "${EVAL_REF//[[:space:]]/}" ]; then
    echo "ERROR: --eval cannot be empty"
    exit 1
fi

if [ "$SERVE_ONLY" = "1" ] && [ -n "$EVAL_REF" ]; then
    echo "ERROR: --serve-only cannot be combined with --eval"
    exit 1
fi

CONFIG_FILE="$SCRIPT_DIR/configs/${CONFIG_NAME}.sh"
if [[ "$CONFIG_NAME" == */* ]]; then
    if [ -n "$EVAL_REF" ]; then
        echo "ERROR: --eval needs a YAML engine, and there is no YAML engine for '${CONFIG_NAME}'"
        exit 1
    fi
    if [[ "$CONFIG_NAME" == /* ]] || [[ "/$CONFIG_NAME/" == */../* ]] || [ ! -f "$CONFIG_FILE" ]; then
        echo "ERROR: Config file not found: $CONFIG_FILE"
        echo "Available configs:"
        python3 "$SCRIPT_DIR/validate_evals.py" list-engines 2>/dev/null || true
        exit 1
    fi
    CONFIG_SOURCE="source $(printf '%q' "$CONFIG_FILE")"
else
    _engine_lookup_rc=0
    _engine_lookup=$(python3 "$SCRIPT_DIR/validate_evals.py" lookup-engine --engine "$CONFIG_NAME") || _engine_lookup_rc=$?
    _engine_kind=""
    _engine_rel=""
    if [ "$_engine_lookup_rc" -eq 0 ]; then
        IFS=$'\t' read -r _engine_kind _engine_rel <<< "$_engine_lookup"
    fi

    if [ "$_engine_lookup_rc" -eq 2 ]; then
        exit 1
    elif [ "$_engine_kind" = "yaml" ]; then
        RENDER_ARGS=(--engine "$CONFIG_NAME")
        if [ "$SERVE_ONLY" = "1" ]; then
            RENDER_ARGS+=(--serve-only)
        elif [ -n "$EVAL_REF" ]; then
            RENDER_ARGS+=(--eval "$EVAL_REF")
        fi
        CONFIG_SOURCE=$(python3 "$SCRIPT_DIR/validate_evals.py" render-engine "${RENDER_ARGS[@]}") || exit 1
    elif [ -n "$EVAL_REF" ]; then
        echo "ERROR: --eval needs a YAML engine, and there is no YAML engine for '${CONFIG_NAME}'"
        exit 1
    elif [ "$_engine_kind" = "legacy" ]; then
        CONFIG_FILE="$REPO_DIR/$_engine_rel"
        CONFIG_SOURCE="source $(printf '%q' "$CONFIG_FILE")"
    else
        echo "ERROR: Config file not found: $CONFIG_FILE"
        echo "Available configs:"
        python3 "$SCRIPT_DIR/validate_evals.py" list-engines 2>/dev/null || true
        exit 1
    fi
fi

if [ -n "$EVAL_REF" ]; then
    # shellcheck source=scripts/vllm/benchmarking/eval_env.sh
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/eval_env.sh"
    unset_eval_protocol_overrides
fi

# Defaults (config can override)
MODEL=""
# Optional gs:// (or s3://) checkpoint URI. When set, the server streams
# weights from object storage via --load-format runai_streamer and serves
# under the MODEL name (for hosts without the checkpoint on local disk).
# Clients keep using MODEL. Env-overridable so CI can
# resolve the snapshot path at runtime.
MODEL_URI="${MODEL_URI:-}"
TENSOR_PARALLELISM=1
DATA_PARALLELISM=1
ENABLE_EP=false
QUANTIZATION=""
ISL_OSL_CONFIGS="512:512"
CONCURRENCY_OPTIONS="1"
# Benchmark prompts: "random" (default) sizes them from ISL_OSL_CONFIGS; any
# other vllm bench serve --dataset-name (e.g. sharegpt with DATASET_PATH)
# takes prompts from the dataset. For sharegpt the OSL still sets the output
# length; ISL is then only the cell label.
DATASET_NAME="${DATASET_NAME:-random}"
DATASET_PATH="${DATASET_PATH:-}"
RANDOM_RANGE_RATIO=""
NUM_PROMPTS=""
# How RANDOM_RANGE_RATIO is interpreted:
#   symmetric - vllm bench serve native: sample lengths in [(1-r)*len, (1+r)*len]
#   min       - benchmark_serving.py / inferenceX client style: sample in
#               [r*len, len]. Translated to vllm bench serve's symmetric form
#               below. Sampled lengths never exceed the nominal length, so
#               nominal ISL+OSL <= max-model-len guarantees full completion.
RANGE_RATIO_STYLE="symmetric"
BENCHMARK_WARMUP_RUNS="${BENCHMARK_WARMUP_RUNS:-0}"
# Empty => do not pass --temperature, so the server default applies
# (for Qwen3-Coder the model's generation_config enables sampling =>
# non-greedy: temp 0.7 / top_p 0.8 / top_k 20).
# Set to 0 for deterministic greedy decoding.
BENCHMARK_TEMPERATURE="${BENCHMARK_TEMPERATURE:-}"
# Extra flags appended verbatim to every `vllm bench serve` invocation —
# the client-side counterpart of EXTRA_SERVE_ARGS, same contract: env
# passthrough that configs extend with "${EXTRA_BENCH_ARGS:+$EXTRA_BENCH_ARGS }".
# E.g. --trust-remote-code for models whose repo ships a custom tokenizer.
EXTRA_BENCH_ARGS="${EXTRA_BENCH_ARGS:-}"
# JSON for --extra-body, kept apart from EXTRA_BENCH_ARGS so it reaches the
# client as one argument (see header). Empty => flag not passed.
BENCHMARK_EXTRA_BODY="${BENCHMARK_EXTRA_BODY:-}"
# Server async scheduling (--async-scheduling / --no-async-scheduling).
# Resolution order: env > config > harness default (true). Left empty here
# so a config can tell "unset" from "forced by the operator".
ASYNC_SCHEDULING="${ASYNC_SCHEDULING:-}"
MMLU_PRO_DISABLE_MULTITURN_ARGS=false
LM_EVAL_TASKS="mmlu_llama mmlu_pro"
# key=value pairs merged into lm_eval's --model_args. Last-wins per key, so
# num_concurrent=32 here overrides the harness default of 128.
EXTRA_LM_EVAL_MODEL_ARGS="${EXTRA_LM_EVAL_MODEL_ARGS:-}"
# Replaces the per-task --gen_kwargs: that flag is a merging action in
# lm-eval, so a second one would union with the default, not override it.
LM_EVAL_GEN_KWARGS="${LM_EVAL_GEN_KWARGS:-}"
EVAL_TOLERANCE=""
# Ratio tolerance for the perf regression gate (per-metric floors in
# check_regression.py still apply). Raise per config for noisier layouts.
PERF_TOLERANCE="0.05"

BENCHMARK_MODE="${BENCHMARK_MODE:-serving}"
SPEC_METHOD="${SPEC_METHOD:-}"
SPEC_DRAFT_MODEL="${SPEC_DRAFT_MODEL:-}"
SPEC_DRAFT_TP="${SPEC_DRAFT_TP:-}"
SPEC_K_LIST="${SPEC_K_LIST:-0 1 2 3 4 5}"
SPEC_BS_LIST="${SPEC_BS_LIST:-1 4 8}"
SPEC_BENCH_DATASET="${SPEC_BENCH_DATASET:-}"
SPEC_BENCH_CATEGORY="${SPEC_BENCH_CATEGORY:-summarization}"
SPEC_NUM_PROMPTS="${SPEC_NUM_PROMPTS:-100}"
SPEC_WARMUP_PROMPTS="${SPEC_WARMUP_PROMPTS:-20}"
SPEC_REPS="${SPEC_REPS:-2}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-}"

eval "$CONFIG_SOURCE"

# Where vllm bench serve sends requests.
if [ -n "$BASE_URL" ]; then
    BENCH_ENDPOINT_ARGS=(--base-url "$BASE_URL")
else
    BENCH_ENDPOINT_ARGS=(--host "$HOST" --port "$PORT")
fi

if [ -n "${BENCHMARK_MODE_CLI:-}" ]; then
    BENCHMARK_MODE="$BENCHMARK_MODE_CLI"
fi
if [ "$BENCHMARK_MODE" != "serving" ] && [ "$BENCHMARK_MODE" != "spec_bench" ]; then
    echo "ERROR: BENCHMARK_MODE must be 'serving' or 'spec_bench', got '$BENCHMARK_MODE'"
    exit 1
fi

ASYNC_SCHEDULING="${ASYNC_SCHEDULING:-true}"
if [ "$ASYNC_SCHEDULING" != "true" ] && [ "$ASYNC_SCHEDULING" != "false" ]; then
    echo "ERROR: ASYNC_SCHEDULING must be 'true' or 'false', got '$ASYNC_SCHEDULING'"
    exit 1
fi
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
# Fail on bad JSON here rather than after server startup and compile, at the
# first `vllm bench serve`. The compact form goes into config.json so a
# constrained run's metadata differs from an unconstrained one.
if [ -n "$BENCHMARK_EXTRA_BODY" ]; then
    benchmark_extra_body_json=$(python3 -c 'import json, sys; print(json.dumps(json.loads(sys.argv[1])))' "$BENCHMARK_EXTRA_BODY") ||
        {
            echo "ERROR: BENCHMARK_EXTRA_BODY is not valid JSON" >&2
            exit 1
        }
else
    benchmark_extra_body_json=null
fi

if [ -z "$MODEL" ]; then
    echo "ERROR: Config must set MODEL"
    exit 1
fi

# An accuracy-only evaluation has no traffic to send. Without this check, a
# benchmark run of it would start a server, measure nothing and exit 0.
if [ "$BENCHMARK_MODE" = "serving" ] && [ -z "${ISL_OSL_CONFIGS// /}" ] && [ "$SKIP_BENCH_CELLS$SERVE_ONLY$DRY_RUN" = "000" ]; then
    echo "ERROR: $CONFIG_NAME has no benchmark traffic to run (no bench_serve load, or an empty ISL_OSL_CONFIGS)"
    exit 1
fi

if [ "$BENCHMARK_MODE" != "spec_bench" ]; then
    if [ "$SERVE_ONLY" != "1" ]; then
        if [ -z "$RANDOM_RANGE_RATIO" ]; then
            echo "ERROR: Config must set RANDOM_RANGE_RATIO"
            exit 1
        fi
        if [ -z "$EVAL_TOLERANCE" ]; then
            echo "ERROR: Config must set EVAL_TOLERANCE"
            exit 1
        fi
        if [ "$RANGE_RATIO_STYLE" != "symmetric" ] && [ "$RANGE_RATIO_STYLE" != "min" ]; then
            echo "ERROR: RANGE_RATIO_STYLE must be 'symmetric' or 'min'"
            exit 1
        fi
    fi
else
    if [ "$START_SERVER" != "1" ]; then
        echo "ERROR: --host and --base-url are not supported in spec_bench mode because each (BS, K) cell restarts vllm serve."
        exit 1
    fi
    if [ "$SKIP_BENCH_CELLS" = "1" ]; then
        echo "ERROR: --skip-bench-cells is not supported in spec_bench mode because the (BS, K) sweep starts and stops its own servers."
        exit 1
    fi
    if [ -z "${SPEC_K_LIST// /}" ]; then
        echo "ERROR: SPEC_K_LIST must be a non-empty space-separated list of non-negative integers"
        exit 1
    fi
    for k in $SPEC_K_LIST; do
        if ! [[ "$k" =~ ^[0-9]+$ ]]; then
            echo "ERROR: SPEC_K_LIST entries must be non-negative integers, got '$k'"
            exit 1
        fi
    done
    if [ -z "${SPEC_BS_LIST// /}" ]; then
        echo "ERROR: SPEC_BS_LIST must be a non-empty space-separated list of positive integers"
        exit 1
    fi
    for bs in $SPEC_BS_LIST; do
        if ! [[ "$bs" =~ ^[1-9][0-9]*$ ]]; then
            echo "ERROR: SPEC_BS_LIST entries must be positive integers, got '$bs'"
            exit 1
        fi
    done
    if ! [[ "$SPEC_REPS" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: SPEC_REPS must be a positive integer, got '$SPEC_REPS'"
        exit 1
    fi
    if ! [[ "$SPEC_NUM_PROMPTS" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: SPEC_NUM_PROMPTS must be a positive integer, got '$SPEC_NUM_PROMPTS'"
        exit 1
    fi
    if ! [[ "$SPEC_WARMUP_PROMPTS" =~ ^[0-9]+$ ]]; then
        echo "ERROR: SPEC_WARMUP_PROMPTS must be a non-negative integer, got '$SPEC_WARMUP_PROMPTS'"
        exit 1
    fi
fi
if ! [[ "$BENCHMARK_WARMUP_RUNS" =~ ^[0-9]+$ ]]; then
    echo "ERROR: BENCHMARK_WARMUP_RUNS must be a non-negative integer"
    exit 1
fi

PORT="${PORT:-8000}"

# Verify vLLM is installed. find_spec locates the package without importing it:
# the `vllm bench serve --help` this replaces imported all of vLLM, 6-50s per
# config with the chips idle, and a missing subcommand still fails the first
# benchmark call with its own error.
if ! python3 -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("vllm") is None)'; then
    echo "ERROR: vLLM is not installed."
    exit 1
fi
echo "Using benchmark tool: vllm bench serve"

# =============================================================================
# Setup results directory
# =============================================================================
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
safe_model=$(echo "$MODEL" | tr '/' '_' | tr '[:upper:]' '[:lower:]')
if [ -n "$RESULTS_DIR_OVERRIDE" ]; then
    RESULTS_DIR="$RESULTS_DIR_OVERRIDE"
else
    RESULTS_DIR="$REPO_DIR/benchmark_runs/${safe_model}_tp${TENSOR_PARALLELISM}_${TIMESTAMP}"
fi
mkdir -p "$RESULTS_DIR"
log_file="$RESULTS_DIR/benchmark.log"

# Resolve profile state once so config.json and start_vllm_server agree.
# Configuring profiler_config by hand is itself a request to profile, so treat
# a caller-supplied torch_profiler_dir as CAPTURE_PROFILE=1 when the latter was
# not set either way. Otherwise the server is armed but the bench client never
# sends --profile, so /start_profile never fires and the run writes no traces.
# An explicit CAPTURE_PROFILE (0 or 1) always wins.
requested_profile_dir=$(printf '%s' "${EXTRA_SERVE_ARGS:-}" |
    sed -n 's/.*--profiler-config\.torch_profiler_dir[= ]\+\([^ ]\+\).*/\1/p')
if [ -z "${CAPTURE_PROFILE:-}" ] && [ -n "$requested_profile_dir" ]; then
    CAPTURE_PROFILE=1
    echo "Profiling inferred from --profiler-config.torch_profiler_dir in" \
        "EXTRA_SERVE_ARGS. Set CAPTURE_PROFILE=0 to override."
fi

PROFILE_DIR=""
if [ "${CAPTURE_PROFILE:-0}" = "1" ]; then
    # A caller-supplied directory wins over the default: the block appended in
    # start_vllm_server lands after EXTRA_SERVE_ARGS and argparse takes the
    # last occurrence, so otherwise the chosen directory is silently ignored.
    PROFILE_DIR="${requested_profile_dir:-$RESULTS_DIR/profile}"
    mkdir -p "$PROFILE_DIR"
fi

start_vllm_server() {
    local max_model_len=$1
    local max_num_batched_tokens=$2
    local max_num_seqs=$3
    local extra_server_flags="${4:-}"
    local gpu_mem_util="${GPU_MEMORY_UTILIZATION:-0.95}"

    # Build extra args
    local extra_args=""
    if [ "$ENABLE_EP" = "true" ]; then
        extra_args="--enable-expert-parallel"
    fi
    if [ -n "$QUANTIZATION" ]; then
        extra_args="$extra_args --quantization $QUANTIZATION"
    fi
    # Default to the batched-RPA Pallas kernel (PallasBatchedRPAAttentionBackend).
    # Without --attention-backend CUSTOM, vLLM falls back to FLASH_ATTN with
    # block_size=16 and benchmarks regress ~12% (see PR #191 / 9467829).
    local attn_backend="${ATTENTION_BACKEND:-CUSTOM}"
    extra_args="$extra_args --attention-backend $attn_backend"
    # One API frontend, not one per DP rank: vLLM's default for DP starts a
    # frontend per rank, and they race resolving the model into the loader
    # cache - a losing frontend dies without binding (DSv4-Flash, and GLM-5.2
    # in dev build 164). Topology rather than model, so it lives here rather
    # than in each config. Ahead of EXTRA_SERVE_ARGS so a config can still
    # override it.
    if [ "${DATA_PARALLELISM:-1}" -gt 1 ]; then
        extra_args="$extra_args --api-server-count=1"
    fi
    if [ -n "${EXTRA_SERVE_ARGS:-}" ]; then
        extra_args="$extra_args $EXTRA_SERVE_ARGS"
    fi

    export PYTHONUNBUFFERED=1

    if [ -n "$PROFILE_DIR" ]; then
        # The --profiler-config flags gate vllm's /start_profile endpoint
        # and satisfy its ProfilerConfig validator. ignore_frontend skips
        # the AsyncLLM CPU profiler (we only read the TPU xplane).
        extra_args="$extra_args --profiler-config.profiler torch --profiler-config.torch_profiler_dir $PROFILE_DIR --profiler-config.ignore_frontend true"
        echo "Profiler capture enabled. Traces will be written to: $PROFILE_DIR"
    fi

    local prefix_caching_flag="--no-enable-prefix-caching"
    if [ "${ENABLE_PREFIX_CACHING:-false}" = "true" ]; then
        prefix_caching_flag="--enable-prefix-caching"
    fi
    local async_scheduling_flag="--async-scheduling"
    if [ "$ASYNC_SCHEDULING" = "false" ]; then
        async_scheduling_flag="--no-async-scheduling"
    fi
    local kv_cache_dtype="$KV_CACHE_DTYPE"
    local serve_target="$MODEL"
    if [ -n "$MODEL_URI" ]; then
        serve_target="$MODEL_URI"
        extra_args="$extra_args --load-format runai_streamer --served-model-name $MODEL"
    elif [ "$BENCHMARK_MODE" = "spec_bench" ] && [ -n "${SERVED_MODEL_NAME:-}" ]; then
        extra_args="$extra_args --served-model-name $SERVED_MODEL_NAME"
    fi
    if [ -n "$extra_server_flags" ]; then
        extra_args="$extra_args $extra_server_flags"
    fi
    local server_cmd="vllm serve ${serve_target} --tensor-parallel-size=$TENSOR_PARALLELISM --data-parallel-size=$DATA_PARALLELISM --max-model-len=$max_model_len --max-num-batched-tokens=$max_num_batched_tokens --max-num-seqs=$max_num_seqs --port $PORT $async_scheduling_flag $prefix_caching_flag --gpu-memory-utilization=$gpu_mem_util --kv-cache-dtype=$kv_cache_dtype $extra_args"

    echo ""
    echo "================================================"
    echo "Starting vLLM server"
    echo "  Model: $MODEL"
    echo "  TP=$TENSOR_PARALLELISM DP=$DATA_PARALLELISM EP=$ENABLE_EP"
    echo "  max_model_len=$max_model_len"
    echo "  max_num_batched_tokens=$max_num_batched_tokens"
    echo "  max_num_seqs=$max_num_seqs"
    echo "  gpu_mem_util=$gpu_mem_util"
    echo "================================================"
    echo "[cmd] $server_cmd"

    if [ "$DRY_RUN" = "1" ]; then
        echo "[DRY RUN] Skipping server launch"
        return
    fi

    if curl -s -o /dev/null --connect-timeout 1 "http://localhost:$PORT/health" 2>/dev/null; then
        echo "WARNING: Port $PORT is already occupied! Running cleanup_server.sh before launching new server..."
        bash "$SCRIPT_DIR/cleanup_server.sh"
    fi

    $server_cmd >> "$RESULTS_DIR/server.log" 2>&1 &
    SERVER_PID=$!
    echo "Server started (pid=$SERVER_PID)"
    echo "Server log: $RESULTS_DIR/server.log"

    # Wait for server to be ready (env-overridable; large hybrid models need a
    # long AOT-precompile window before /health is up).
    local max_wait=$(( ${SERVER_READY_WAIT_MIN:-90} * 60 ))
    local waited=0
    while ! curl -s -o /dev/null --connect-timeout 1 "http://localhost:$PORT/health" 2>/dev/null; do
        if [ "$waited" -ge "$max_wait" ]; then
            echo "ERROR: Server did not become ready within $((max_wait / 60)) minutes."
            stop_vllm_server
            exit 1
        fi
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo ""
            echo "ERROR: Server process died during startup."
            echo "========== Last 200 lines of server.log =========="
            tail -200 "$RESULTS_DIR/server.log"
            echo "==================================================="
            exit 1
        fi
        if [ "$waited" -gt 0 ] && [ $((waited % 60)) -eq 0 ]; then
            echo "Waiting for server... (${waited}s elapsed)"
        fi
        sleep 1
        waited=$((waited + 1))
    done
    echo "Server ready on port $PORT (${waited}s)"
}

stop_vllm_server() {
    if [ "$DRY_RUN" = "1" ]; then
        return
    fi
    if [ "$KEEP_ALIVE" = "1" ]; then
        echo ""
        echo "Keeping vLLM server alive in background (--keep-alive)."
        return
    fi
    echo ""
    echo "Stopping vLLM server..."
    pkill -TERM -f "vllm serve" 2>/dev/null || true
    sleep 5
    pkill -9 -f "vllm serve" 2>/dev/null || true
    pkill -9 -f "VLLM::" 2>/dev/null || true
    pkill -9 -f "vllm\.entrypoints" 2>/dev/null || true
    sleep 2
    rm -f /tmp/libtpu_lockfile*
    echo "Server stopped."
}

# vllm bench serve exits 0 even when every request fails (it still writes a
# result JSON full of zeros), so the dead-server checks on the failure paths
# below never fire if the server dies between runs. Probe the server process
# after each completed run so the sweep aborts with diagnostics instead of
# benchmarking a dead endpoint.
check_server_alive() {
    if [ "$START_SERVER" = "1" ] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "ERROR: Server process died (detected after a completed run)."
        echo "========== Last 100 lines of server.log =========="
        tail -100 "$RESULTS_DIR/server.log" 2>/dev/null || true
        echo "========== Disk usage =========="
        df -h /perf_eval_results /root/.cache /dev/shm 2>/dev/null || true
        return 1
    fi
    return 0
}

run_benchmark_once() {
    local input_len=$1
    local output_len=$2
    local concurrency=$3
    local result_file=$4
    local bench_log=$5
    local mode=${6:-measured}  # measured | warmup | profile

    # min-style ratios sample in [r*len, len]; vllm bench serve only supports
    # the symmetric [(1-h)*mid, (1+h)*mid], so pass mid = len*(1+r)/2 and
    # h = (1-r)/(1+r), which spans exactly the same range.
    local bench_input_len=$input_len
    local bench_output_len=$output_len
    local bench_range_ratio=$RANDOM_RANGE_RATIO
    if [ "$RANGE_RATIO_STYLE" = "min" ]; then
        bench_input_len=$(awk -v l="$input_len" -v r="$RANDOM_RANGE_RATIO" 'BEGIN{printf "%.0f", l*(1+r)/2}')
        bench_output_len=$(awk -v l="$output_len" -v r="$RANDOM_RANGE_RATIO" 'BEGIN{printf "%.0f", l*(1+r)/2}')
        bench_range_ratio=$(awk -v r="$RANDOM_RANGE_RATIO" 'BEGIN{printf "%.6f", (1-r)/(1+r)}')
    fi

    local profile_arg=""
    local num_prompts="${NUM_PROMPTS:-320}"
    if [ "$mode" = "profile" ]; then
        profile_arg="--profile"
        # One full wave, so decode reaches the measured run's batch width.
        num_prompts="${PROFILE_NUM_PROMPTS:-$concurrency}"
    fi

    # Force greedy (or any fixed temperature) when BENCHMARK_TEMPERATURE is set.
    # Otherwise vllm bench serve sends no temperature and the server's
    # generation_config decides sampling.
    local temperature_arg=()
    if [ -n "${BENCHMARK_TEMPERATURE:-}" ]; then
        temperature_arg=(--temperature "$BENCHMARK_TEMPERATURE")
    fi

    # TOKENIZER overrides; else with MODEL_URI tokenize from the dir the
    # server pulled from object storage (see "Bench-client tokenizer").
    local tokenizer_arg=()
    set_tokenizer_arg

    # Only the flag: a config's SERVED_MODEL_NAME is for spec_bench mode.
    local served_model_arg=()
    if [ -n "$SERVED_MODEL_NAME_CLI" ]; then
        served_model_arg=(--served-model-name "$SERVED_MODEL_NAME_CLI")
    fi

    local extra_body_arg=()
    if [ -n "$BENCHMARK_EXTRA_BODY" ]; then
        extra_body_arg=(--extra-body "$BENCHMARK_EXTRA_BODY")
    fi

    local dataset_args=()
    if [ "${DATASET_NAME:-random}" = "random" ]; then
        dataset_args=(
            --dataset-name random
            --random-input-len "$bench_input_len"
            --random-output-len "$bench_output_len"
            --random-range-ratio "$bench_range_ratio"
        )
    else
        # Prompts come from the dataset, so ISL is only the cell label.
        # vllm bench serve takes each ShareGPT request's output length from
        # its reference answer unless --sharegpt-output-len is given; pass
        # the config's OSL so the cell decodes the length it is named for.
        dataset_args=(
            --dataset-name "$DATASET_NAME"
        )
        if [ -n "${DATASET_PATH:-}" ]; then
            dataset_args+=(--dataset-path "$DATASET_PATH")
        fi
        if [ "$DATASET_NAME" = "sharegpt" ]; then
            dataset_args+=(--sharegpt-output-len "$bench_output_len")
        fi
    fi

    set +e
    vllm bench serve \
        --backend vllm \
        --model "$MODEL" \
        "${served_model_arg[@]}" \
        "${tokenizer_arg[@]}" \
        --trust-remote-code \
        "${BENCH_ENDPOINT_ARGS[@]}" \
        "${dataset_args[@]}" \
        --num-prompts "$num_prompts" \
        --max-concurrency "$concurrency" \
        --request-rate inf \
        --percentile-metrics ttft,tpot,itl,e2el \
        --save-result \
        --ignore-eos \
        --result-filename "$result_file" \
        $profile_arg \
        ${EXTRA_BENCH_ARGS:+$EXTRA_BENCH_ARGS} \
        "${extra_body_arg[@]}" \
        "${temperature_arg[@]}" \
        --seed 42 2>&1 | tee -a "$bench_log"
    local bench_exit=${PIPESTATUS[0]}
    set -e

    return "$bench_exit"
}

run_spec_bench_client() {
    local bs=$1
    local k=$2
    local num_prompts=$3
    local result_file=$4
    local bench_log=$5

    local tokenizer_arg=()
    set_tokenizer_arg

    local served_model_arg=()
    if [ -n "${SERVED_MODEL_NAME:-}" ]; then
        served_model_arg=(--served-model-name "$SERVED_MODEL_NAME")
    fi

    set +e
    vllm bench serve \
        --backend vllm \
        --endpoint /v1/completions \
        --model "$MODEL" \
        "${served_model_arg[@]}" \
        "${tokenizer_arg[@]}" \
        --trust-remote-code \
        "${BENCH_ENDPOINT_ARGS[@]}" \
        --dataset-name spec_bench \
        --dataset-path "$SPEC_BENCH_DATASET" \
        --spec-bench-category "$SPEC_BENCH_CATEGORY" \
        --num-prompts "$num_prompts" \
        --max-concurrency "$bs" \
        --temperature "${BENCHMARK_TEMPERATURE:-0}" \
        --seed 0 \
        --request-rate inf \
        --percentile-metrics ttft,tpot,itl,e2el \
        --metric-percentiles 50,95,99 \
        --save-result \
        --result-filename "$result_file" \
        ${EXTRA_BENCH_ARGS:+$EXTRA_BENCH_ARGS} 2>&1 | tee -a "$bench_log"
    local client_exit=${PIPESTATUS[0]}
    set -e

    return "$client_exit"
}

run_spec_benchmarks() {
    # Resolve Spec-Bench dataset
    if [ "$DRY_RUN" = "1" ]; then
        SPEC_BENCH_DATASET="${SPEC_BENCH_DATASET:-/workspace/datasets/spec_bench_question.jsonl}"
    elif [ -z "$SPEC_BENCH_DATASET" ] || [ ! -s "$SPEC_BENCH_DATASET" ]; then
        local default_dataset_path="/tmp/spec_bench_question.jsonl"
        local dataset_url="https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl"
        if [ ! -s "$default_dataset_path" ]; then
            echo "Downloading spec_bench_question.jsonl to $default_dataset_path..."
            local tmp_download="${default_dataset_path}.partial"
            if command -v curl &>/dev/null; then
                curl -fsSL --connect-timeout 5 "$dataset_url" -o "$tmp_download" || rm -f "$tmp_download"
            elif command -v wget &>/dev/null; then
                wget -q --timeout=5 -O "$tmp_download" "$dataset_url" || rm -f "$tmp_download"
            fi
            if [ -s "$tmp_download" ]; then
                mv "$tmp_download" "$default_dataset_path"
            fi
        fi
        if [ ! -s "$default_dataset_path" ]; then
            echo "ERROR: Spec-Bench dataset not found and download from $dataset_url failed."
            echo "Set SPEC_BENCH_DATASET to a local copy of question.jsonl."
            exit 1
        fi
        SPEC_BENCH_DATASET="$default_dataset_path"
    fi
    echo "Using Spec-Bench dataset: $SPEC_BENCH_DATASET (category: $SPEC_BENCH_CATEGORY)"

    # Every K > 0 needs a drafting method; fail before starting any server.
    if [ -z "$SPEC_METHOD" ]; then
        for k in $SPEC_K_LIST; do
            if [ "$k" -gt 0 ]; then
                echo "ERROR: SPEC_K_LIST contains K=$k but SPEC_METHOD is empty."
                echo "Set SPEC_METHOD (e.g. ngram, eagle3, mtp) or use SPEC_K_LIST=0."
                exit 1
            fi
        done
    fi

    local exit_code=0
    for bs in $SPEC_BS_LIST; do
        mkdir -p "$RESULTS_DIR/bs${bs}"
        for k in $SPEC_K_LIST; do
            echo ""
            echo "================================================"
            echo "Spec-Bench Cell: BS=$bs, K=$k"
            echo "================================================"

            local spec_config_arg=""
            if [ "$k" -gt 0 ]; then
                if [ -n "$SPEC_DRAFT_MODEL" ]; then
                    local draft_tp=${SPEC_DRAFT_TP:-$TENSOR_PARALLELISM}
                    spec_config_arg="--speculative-config {\"method\":\"$SPEC_METHOD\",\"model\":\"$SPEC_DRAFT_MODEL\",\"num_speculative_tokens\":$k,\"draft_tensor_parallel_size\":$draft_tp}"
                else
                    spec_config_arg="--speculative-config {\"method\":\"$SPEC_METHOD\",\"num_speculative_tokens\":$k}"
                fi
            fi

            if [ "$START_SERVER" = "1" ]; then
                stop_vllm_server
                trap stop_vllm_server EXIT INT TERM
                start_vllm_server "$max_model_len" "$max_batched_tokens" "$bs" "$spec_config_arg"
            fi

            if [ "$DRY_RUN" = "1" ]; then
                echo "[DRY RUN] Skipping client execution"
                continue
            fi

            if [ "$SPEC_WARMUP_PROMPTS" -gt 0 ]; then
                echo "  Running warmup pass ($SPEC_WARMUP_PROMPTS prompts)..."
                local warmup_log="$RESULTS_DIR/bs${bs}/k${k}_warmup.log"
                run_spec_bench_client "$bs" "$k" "$SPEC_WARMUP_PROMPTS" "/tmp/warmup.json" "$warmup_log" || true
            fi

            for ((rep = 1; rep <= SPEC_REPS; rep++)); do
                local result_file="$RESULTS_DIR/bs${bs}/k${k}_rep${rep}.json"
                local bench_log="$RESULTS_DIR/bs${bs}/k${k}_rep${rep}.log"
                echo "  Running measured pass (rep $rep/$SPEC_REPS)..."
                if run_spec_bench_client "$bs" "$k" "$SPEC_NUM_PROMPTS" "$result_file" "$bench_log"; then
                    echo "  Rep $rep OK -> $result_file"
                else
                    echo "  Rep $rep FAILED"
                    exit_code=1
                fi
                if ! check_server_alive; then
                    exit_code=1
                    break 2
                fi
            done
        done
    done

    if [ "$START_SERVER" = "1" ]; then
        stop_vllm_server
    fi

    if [ "$DRY_RUN" != "1" ]; then
        echo ""
        echo "================================================"
        echo "Generating Spec-Bench Summary"
        echo "================================================"
        python3 "$SCRIPT_DIR/summarize_spec_bench.py" --results-dir "$RESULTS_DIR"
    fi

    return "$exit_code"
}

# =============================================================================
# Bench-client tokenizer
# =============================================================================
# With MODEL_URI the server pulls config/tokenizer/custom code from object
# storage into ObjectStorageModel(MODEL_URI).dir in this container during
# startup, so the client tokenizes from there instead of re-resolving MODEL
# on the HF hub (a hub outage must not kill the bench after the serve
# bring-up). The TOKENIZER env var overrides. The dir is only populated
# once the server is up, so its presence is checked per bench run (see
# bench_tokenizer_dir); if absent (e.g. --host against a remote server)
# the client falls back to MODEL.
PULLED_TOKENIZER_DIR=""
if [ -z "${TOKENIZER:-}" ] && [ -n "$MODEL_URI" ]; then
    PULLED_TOKENIZER_DIR=$(python3 -c 'import sys; from vllm.transformers_utils.runai_utils import ObjectStorageModel; print(ObjectStorageModel(url=sys.argv[1]).dir)' "$MODEL_URI" 2>/dev/null | tail -1 || true)
fi

bench_tokenizer_dir() {
    if [ -n "$PULLED_TOKENIZER_DIR" ] && [ -f "$PULLED_TOKENIZER_DIR/config.json" ]; then
        echo "$PULLED_TOKENIZER_DIR"
    elif [ -n "$MODEL_URI" ]; then
        echo "WARNING: pulled dir $PULLED_TOKENIZER_DIR for $MODEL_URI has no config.json; bench client will resolve $MODEL on the hub" >&2
    fi
}

set_tokenizer_arg() {
    tokenizer_arg=()
    local pulled_tokenizer=""
    if [ -n "${TOKENIZER:-}" ]; then
        tokenizer_arg=(--tokenizer "$TOKENIZER")
    else
        pulled_tokenizer=$(bench_tokenizer_dir)
        if [ -n "$pulled_tokenizer" ]; then
            tokenizer_arg=(--tokenizer "$pulled_tokenizer")
        fi
    fi
}

# =============================================================================
# Compute server parameters from config
# =============================================================================
# Covers the worst-case sampled length for ISL/OSL=8192 with --random-range-ratio=0.8
# (max ≈ 1.8*8192 + 1.8*1024 = 16590); pre-16384 runs silently dropped ~40% of these.
max_model_len=${MAX_MODEL_LEN:-16384}
max_batched_tokens=${MAX_NUM_BATCHED_TOKENS:-8192}
max_num_seqs=${MAX_NUM_SEQS:-512}

# JSON-encode capture_profile + profile_dir for config.json.
capture_profile_json=${CAPTURE_PROFILE:-0}
if [ -n "$PROFILE_DIR" ]; then
    profile_dir_json="\"$PROFILE_DIR\""
else
    profile_dir_json=null
fi
# Null when not profiling, and outside Buildkite where nothing performs the copy.
if [ "${CAPTURE_PROFILE:-0}" = "1" ] && [ -n "${PROFILE_GCS_BASE:-}" ] && [ -n "${BUILDKITE_BUILD_NUMBER:-}" ]; then
    if [ "$(printf '%s' "$ISL_OSL_CONFIGS" | wc -w)" -ne 1 ]; then
        echo "ERROR: PROFILE_GCS_BASE needs exactly one ISL/OSL cell; got" \
             "'$ISL_OSL_CONFIGS'. One profile directory serves every cell." >&2
        exit 1
    fi
    profile_isl=${ISL_OSL_CONFIGS%%:*}
    profile_osl=${ISL_OSL_CONFIGS##*:}
    profile_cell="$((profile_isl / 1024))k-$((profile_osl / 1024))k"
    profile_gcs_dir_json="\"$PROFILE_GCS_BASE/$profile_cell/$BUILDKITE_BUILD_NUMBER\""
else
    profile_gcs_dir_json=null
fi
if [ -n "$BENCHMARK_TEMPERATURE" ]; then
    benchmark_temperature_json=$BENCHMARK_TEMPERATURE
else
    benchmark_temperature_json=null
fi
if [ -n "$MODEL_URI" ]; then
    model_uri_json="\"$MODEL_URI\""
else
    model_uri_json=null
fi
random_range_ratio_json=${RANDOM_RANGE_RATIO:-null}
eval_tolerance_json=${EVAL_TOLERANCE:-null}
spec_bench_config_json=""
if [ "$BENCHMARK_MODE" = "spec_bench" ]; then
    spec_bench_config_json=$(python3 -c '
import json, sys
_, method, draft_model, draft_tp, k_list, bs_list, dataset, category, num_prompts, warmup_prompts, reps = sys.argv
fields = {
    "benchmark_mode": "spec_bench",
    "spec_method": method or None,
    "spec_draft_model": draft_model or None,
    "spec_draft_tp": int(draft_tp) if draft_tp else None,
    "spec_k_list": k_list,
    "spec_bs_list": bs_list,
    "spec_bench_dataset": dataset or None,
    "spec_bench_category": category,
    "spec_num_prompts": int(num_prompts),
    "spec_warmup_prompts": int(warmup_prompts),
    "spec_reps": int(reps),
}
body = json.dumps(fields, indent=4)
print("," + body[1:-2])
' "$SPEC_METHOD" "$SPEC_DRAFT_MODEL" "$SPEC_DRAFT_TP" "$SPEC_K_LIST" "$SPEC_BS_LIST" "$SPEC_BENCH_DATASET" "$SPEC_BENCH_CATEGORY" "$SPEC_NUM_PROMPTS" "$SPEC_WARMUP_PROMPTS" "$SPEC_REPS")
fi
# lm-eval only reaches its key=value parser for a --gen_kwargs string with no
# "{" in it; anything brace-shaped must be real JSON with double quotes. Those
# quotes would close the string literal below, so encode rather than interpolate.
lm_eval_gen_kwargs_json=$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$LM_EVAL_GEN_KWARGS")

# Eval generation arguments can contain nested JSON.
lm_eval_gen_kwargs_json=$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$LM_EVAL_GEN_KWARGS")

# Save config metadata
cat > "$RESULTS_DIR/config.json" << EOF
{
    "model": "$MODEL",
    "model_uri": $model_uri_json,
    "tensor_parallelism": $TENSOR_PARALLELISM,
    "data_parallelism": $DATA_PARALLELISM,
    "enable_ep": $ENABLE_EP,
    "quantization": "${QUANTIZATION:-none}",
    "isl_osl_configs": "$ISL_OSL_CONFIGS",
    "dataset_name": "$DATASET_NAME",
    "concurrency_options": "$CONCURRENCY_OPTIONS",
    "num_prompts": ${NUM_PROMPTS:-320},
    "random_range_ratio": $random_range_ratio_json,
    "range_ratio_style": "$RANGE_RATIO_STYLE",
    "benchmark_warmup_runs": $BENCHMARK_WARMUP_RUNS,
    "benchmark_temperature": $benchmark_temperature_json,
    "benchmark_extra_body": $benchmark_extra_body_json,
    "max_model_len": $max_model_len,
    "max_num_batched_tokens": $max_batched_tokens,
    "max_num_seqs": $max_num_seqs,
    "async_scheduling": $ASYNC_SCHEDULING,
    "kv_cache_dtype": "$KV_CACHE_DTYPE",
    "capture_profile": $capture_profile_json,
    "profile_dir": $profile_dir_json,
    "profile_gcs_dir": $profile_gcs_dir_json,
    "timestamp": "$TIMESTAMP",
    "mmlu_pro_disable_multiturn_args": $MMLU_PRO_DISABLE_MULTITURN_ARGS,
    "lm_eval_tasks": "$LM_EVAL_TASKS",
    "extra_lm_eval_model_args": "$EXTRA_LM_EVAL_MODEL_ARGS",
    "lm_eval_gen_kwargs": $lm_eval_gen_kwargs_json,
    "perf_tolerance": $PERF_TOLERANCE,
    "eval_tolerance": $eval_tolerance_json$spec_bench_config_json
}
EOF

# =============================================================================
# Run benchmarks
# =============================================================================
echo ""
echo "================================================"
echo "Benchmark Configuration"
echo "  Config: $CONFIG_NAME"
echo "  Model: $MODEL"
echo "  TP=$TENSOR_PARALLELISM DP=$DATA_PARALLELISM EP=$ENABLE_EP"
echo "  ISL/OSL: $ISL_OSL_CONFIGS"
echo "  Concurrency: $CONCURRENCY_OPTIONS"
echo "  Num prompts: ${NUM_PROMPTS:-320}"
echo "  Benchmark warmup runs: $BENCHMARK_WARMUP_RUNS"
echo "  Benchmark temperature: ${BENCHMARK_TEMPERATURE:-<server default (non-greedy)>}"
echo "  Results: $RESULTS_DIR"
echo "================================================"

{
    echo "========================================"
    echo "START TIME: $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "MODEL: $MODEL"
    echo "CONFIG: $CONFIG_NAME"
    echo "TP: $TENSOR_PARALLELISM  DP: $DATA_PARALLELISM  EP: $ENABLE_EP"
    echo "========================================"
} > "$log_file"

# Large models need a long engine-core handshake window for AOT precompile
# (vLLM's default is 600s). Matches the golden cmds' setting.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-7200}"

if [ "$BENCHMARK_MODE" = "spec_bench" ]; then
    run_spec_benchmarks
    exit "$?"
fi

if [ "$START_SERVER" = "1" ]; then
    trap stop_vllm_server EXIT INT TERM
    start_vllm_server "$max_model_len" "$max_batched_tokens" "$max_num_seqs"
    # For a caller that drives the server itself, e.g. one engine of a
    # disaggregated pair, which must not be sent the config's benchmark.
    if [ "$SERVE_ONLY" = "1" ] && [ "$DRY_RUN" = "0" ]; then
        echo "Serving until the server exits (--serve-only)"
        wait "$SERVER_PID"
        exit $?
    fi
fi

exit_code=0

if [ "$SKIP_BENCH_CELLS" = "1" ]; then
    echo "Skipping vllm bench serve cells (--skip-bench-cells)."
    ISL_OSL_CONFIGS=""
fi

for isl_osl_config in $ISL_OSL_CONFIGS; do
    IFS=':' read -r input_len output_len <<< "$isl_osl_config"
    if [ -z "$input_len" ] || [ -z "$output_len" ]; then
        echo "ERROR: Invalid ISL/OSL config: $isl_osl_config"
        exit 1
    fi
    total=$((input_len + output_len))
    if [ "$total" -gt "$max_model_len" ]; then
        echo "Skipping isl${input_len}_osl${output_len} (total=$total > max_model_len=$max_model_len)"
        continue
    fi

    echo ""
    echo "ISL/OSL: ${input_len}/${output_len}"
    echo "------------------------------------------------"

    for concurrency in $CONCURRENCY_OPTIONS; do
        base_name="isl${input_len}_osl${output_len}_c${concurrency}"
        result_file="${RESULTS_DIR}/${base_name}.json"
        bench_log="${RESULTS_DIR}/${base_name}.log"

        echo "  Concurrency=$concurrency"

        if [ "$DRY_RUN" = "1" ]; then
            echo "  [DRY RUN] Skipping"
            continue
        fi

        for ((warmup_idx = 1; warmup_idx <= BENCHMARK_WARMUP_RUNS; warmup_idx++)); do
            warmup_file="${RESULTS_DIR}/${base_name}.warmup${warmup_idx}.json"
            warmup_log="${RESULTS_DIR}/${base_name}.warmup${warmup_idx}.log"
            echo "    Warmup run $warmup_idx/$BENCHMARK_WARMUP_RUNS"
            if run_benchmark_once "$input_len" "$output_len" "$concurrency" "$warmup_file" "$warmup_log" warmup; then
                warmup_exit=0
            else
                warmup_exit=$?
            fi
            if [ "$warmup_exit" -ne 0 ]; then
                echo "    WARMUP FAILED (exit $warmup_exit)"
                exit_code=$warmup_exit
                if [ "$START_SERVER" = "1" ] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
                    echo "ERROR: Server died during benchmark warmup"
                    tail -50 "$RESULTS_DIR/server.log"
                    break 3
                fi
                break
            fi
            echo "    Warmup OK -> $warmup_file"
            if ! check_server_alive; then
                exit_code=1
                break 3
            fi
        done

        if [ "$exit_code" -ne 0 ]; then
            continue
        fi

        if run_benchmark_once "$input_len" "$output_len" "$concurrency" "$result_file" "$bench_log"; then
            bench_exit=0
        else
            bench_exit=$?
        fi
        if [ "$bench_exit" -eq 0 ]; then
            echo "    OK -> $result_file"
            if ! check_server_alive; then
                exit_code=1
                break 2
            fi
            if [ "${CAPTURE_PROFILE:-0}" = "1" ]; then
                profile_file="${RESULTS_DIR}/${base_name}.profile.json"
                profile_log="${RESULTS_DIR}/${base_name}.profile.log"
                echo "    Profile run"
                # A failed profile run doesn't fail the measured run; a dead server does.
                if run_benchmark_once "$input_len" "$output_len" "$concurrency" "$profile_file" "$profile_log" profile; then
                    echo "    Profile OK -> $profile_file"
                else
                    echo "    PROFILE RUN FAILED (exit $?)"
                fi
                if ! check_server_alive; then
                    exit_code=1
                    break 2
                fi
            fi
        else
            echo "    FAILED (exit $bench_exit)"
            exit_code=$bench_exit
            if [ "$START_SERVER" = "1" ] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
                echo "ERROR: Server died during benchmark"
                tail -50 "$RESULTS_DIR/server.log"
                break 2
            fi
        fi
    done
done

# =============================================================================
# Summary
# =============================================================================
{
    echo ""
    echo "========================================"
    echo "END TIME: $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "EXIT CODE: $exit_code"
    echo "========================================"
} >> "$log_file"

echo ""
echo "================================================"
if [ "$exit_code" -eq 0 ]; then
    echo "Benchmark completed successfully"
else
    echo "Benchmark failed (exit code: $exit_code)"
fi
echo "Results: $RESULTS_DIR"
echo "================================================"

exit "$exit_code"
