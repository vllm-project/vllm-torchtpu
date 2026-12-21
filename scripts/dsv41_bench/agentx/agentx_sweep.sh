#!/usr/bin/env bash
# AgentX replay sweep against a live server: run as run.py's DSV41_POST_MEASURE_CMD
# (head host of the decode_dp16 workbench), so the server is already warm and healthy.
#
#   DSV41_AGENTX_CONC     concurrency levels (users), ascending, e.g. "256 768 1536"
#   DSV41_AGENTX_SECONDS  benchmark duration per level (default 900, the scenario minimum;
#                         InferenceX submissions run 3600)
#   DSV41_SERVER_URL      set by run.py (http://127.0.0.1:8000)
#   AGENTX_CHIPS          physical chips the server runs on, for tok/s/chip and tok/$ (default 8: v7x-16; a v7x-8 is 4)
#   AGENTX_OUT            results dir (default: run.py's --out, read from the parent's argv)
#   AGENTX                agentx binary (default: installs agentx-harness 1.0.14 into /root/agentx-venv)
#   AGENTX_METRICS_URL    server whose /metrics the level scrapes (default DSV41_SERVER_URL; a P/D
#                         proxy has none, so point it at the prefill engine)
#   AGENTX_ROUTER_DP      when set (the server's data-parallel size), the client goes through
#                         vllm-router 0.1.14 --policy consistent_hash, as the GB200 job does: it
#                         hashes the client's X-Correlation-ID to a DP rank and forwards it as
#                         X-data-parallel-rank, so routing needs no per-API-server state and
#                         --api-server-count can exceed 1. Metrics still come from the server.
#   AGENTX_OBSERVE_AT     when set (seconds after a level starts; the profiling phase begins
#                         after the ~17 min warmup), records the API server under load into
#                         <level>/observe/: per-thread CPU (top -H) and, when DSV41_STACK_GO is
#                         set (sitecustomize.py on PYTHONPATH), a 60 s main-thread profile of
#                         every Python process in observe/stacks/<pid>.txt. py-spy cannot attach:
#                         the container does not allow ptrace.
#   AGENTX_TRACE_AT       when set (seconds after a level starts), traces AGENTX_TRACE_STEPS (20)
#                         coordinated steps of the live load on every rank (server_step_worker
#                         step_profile_arm); needs DSV41_PROFILE=1 (the server's --profiler-config).
#                         Traces land in the run's profile/ dir, per-step shapes in <level>/trace/.
#   AGENTX_RPC_URL        the server that takes /collective_rpc when the client URL is a proxy.
#
# The client and flags are InferenceX's own (GB200 c256 job, 2026-11-19): agentx-harness
# 1.0.14, `agentx profile` with no --scenario, so its 'agentx' scenario sets the rest
# (trajectory start 25-75%, seed 42, 10 warmup requests per lane, idle-gap caps, ignore_eos).
# The request inputs are the InferenceX B300 disaggregated recipe's (AIPERF_EXTRA_INPUTS, 12-05):
# temperature 1 and thinking on at reasoning effort high. The failed-request threshold stays at
# the harness default (10%), the limit past which InferenceX rejects a run.
# Writes <out>/agentx/c<N>/{aiperf.log,artifacts/,metrics/} and <out>/agentx/summary.tsv.
# Exits 0 when at least one level completed, so a late failure keeps earlier results.
set -uo pipefail

url=${DSV41_SERVER_URL:-http://127.0.0.1:8000}
metrics_url=${AGENTX_METRICS_URL:-$url}
levels=${DSV41_AGENTX_CONC:-256 768 1536}
seconds=${DSV41_AGENTX_SECONDS:-900}
model_uri=${MODEL_URI:-gs://cloud-devkit/ckpt/hf/deepseek-ai/DeepSeek-V4.1-Flash}

if [[ -z ${AGENTX_OUT:-} ]]; then
  # run.py runs this hook via `bash -c`: the nearest ancestor whose argv holds
  # --out is run.py, and that value is its results dir.
  pid=$PPID
  while [[ -z ${AGENTX_OUT:-} && $pid -gt 1 ]]; do
    AGENTX_OUT=$(tr '\0' '\n' < /proc/$pid/cmdline | awk 'p {print; exit} $0 == "--out" {p = 1}')
    pid=$(awk '{print $4}' /proc/$pid/stat)
  done
fi
out=${AGENTX_OUT:?cannot find the results dir}/agentx
mkdir -p "$out"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$out/sweep.log"; }
rpc() {
  curl -sf -X POST "${AGENTX_RPC_URL:-$url}/collective_rpc" -H 'Content-Type: application/json' \
    -d "{\"method\": \"$1\", \"kwargs\": ${2:-{\}}, \"timeout\": 180}"
}
trace() {
  local dir=$1/trace start
  mkdir -p "$dir"; sleep "$AGENTX_TRACE_AT"
  # Start ~300 steps (~8 s) past the furthest rank, so every rank is armed first.
  # Keep the raw reply and curl's exit code: a bare "failed" cannot tell a timeout from an HTTP error.
  rpc step_index > "$dir/step_index.json"; local rc=$?
  start=$(python3 -c 'import json, re, sys; print(max(map(int, re.findall(r"\d+", json.dumps(json.load(sys.stdin)["results"])))) + 300)' < "$dir/step_index.json") \
    || { echo "step_index failed (curl exit $rc)" > "$dir/error"; return; }
  rpc step_profile_arm "{\"output_dir\": \"$dir\", \"start_step\": $start, \"steps\": ${AGENTX_TRACE_STEPS:-20}}" > "$dir/arm.json" \
    || echo "arm failed" > "$dir/error"
}
observe() {
  local dir=$1/observe port=${url##*:} pid
  mkdir -p "$dir"; sleep "$AGENTX_OBSERVE_AT"
  pid=$(ss -ltnpH "sport = :${port%%/*}" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  [[ -n $pid ]] || pid=$(pgrep -o -f 'vllm.* serve ')
  [[ -n $pid ]] || { echo "no API server process" > "$dir/error"; return; }
  echo "$pid" > "$dir/pid"
  top -b -n 1 -o %CPU -w 200 | head -40 > "$dir/top_procs.txt" 2>&1
  top -b -H -d 1 -n 10 -w 200 -p "$pid" > "$dir/top_threads.txt" 2>&1
  if [[ -n ${DSV41_STACK_GO:-} ]]; then
    touch "$DSV41_STACK_GO"; sleep $(( ${DSV41_STACK_SECONDS:-60} + 20 ))
    cp -r "${DSV41_STACK_OUT:-/tmp/dsv41-stacks}" "$dir/stacks"
  fi
}

tokenizer=/tmp/dsv41-tokenizer
if [[ ! -s $tokenizer/tokenizer.json ]]; then
  mkdir -p "$tokenizer"
  gcloud storage ls "$model_uri/" | grep -Ev '/$|\.(safetensors|bin|pt|pth|gguf|pdf)$' \
    | gcloud storage cp -q -I "$tokenizer/" >> "$out/stage.log" 2>&1
fi
if [[ -z ${AGENTX:-} ]]; then
  AGENTX=/root/agentx-venv/bin/agentx
  if [[ ! -x $AGENTX ]]; then
    uv venv -q --clear -p 3.11 /root/agentx-venv >> "$out/stage.log" 2>&1 \
      && uv pip install -q -p /root/agentx-venv/bin/python agentx-harness==1.0.14 >> "$out/stage.log" 2>&1
  fi
fi
export HF_HOME=${HF_HOME:-/root/hf-cache}
# A download cut short leaves a truncated traces.jsonl that every later run on the pod fails to parse
# (bc-w20d/e, 12-21): drop a cached trace set that does not parse, so the client fetches it again.
for f in "$HF_HOME"/hub/datasets--semianalysisai--*/snapshots/*/*.jsonl; do
  [[ -f $f ]] || continue
  python3 -c 'import json,sys
for line in open(sys.argv[1]): json.loads(line)' "$f" 2>/dev/null || { log "dropping unreadable cached trace $f"; rm -rf "${f%%/snapshots/*}"; }
done
"$AGENTX" --version > /dev/null 2>&1 || { log "agentx unavailable"; exit 3; }
client_url=$url
if [[ -n ${AGENTX_ROUTER_DP:-} ]]; then
  uv pip install -q -p /root/agentx-venv/bin/python vllm-router==0.1.14 >> "$out/stage.log" 2>&1
  /root/agentx-venv/bin/vllm-router --worker-urls "$url" --host 127.0.0.1 --port 8001 \
    --intra-node-data-parallel-size "$AGENTX_ROUTER_DP" --policy consistent_hash \
    --worker-startup-timeout-secs 600 --request-timeout-secs 14400 --disable-retries \
    > "$out/router.log" 2>&1 &
  router=$!
  for _ in $(seq 120); do curl -sf --max-time 2 http://127.0.0.1:8001/health > /dev/null && break; sleep 1; done
  curl -sf --max-time 2 http://127.0.0.1:8001/health > /dev/null || { log "vllm-router not healthy"; exit 3; }
  client_url=http://127.0.0.1:8001
fi
log "staged: agentx=$AGENTX tokenizer=$tokenizer url=$client_url levels='$levels' seconds=$seconds"

done_levels=0
for conc in $levels; do
  dir=$out/c$conc
  mkdir -p "$dir/metrics"
  curl -s --max-time 10 "$metrics_url/metrics" > "$dir/metrics/start.prom"
  ( while true; do curl -s --max-time 10 "$metrics_url/metrics" > "$dir/metrics/$(date +%s).prom"; sleep 30; done ) &
  scraper=$!
  observer=; [[ -n ${AGENTX_OBSERVE_AT:-} ]] && { observe "$dir" & observer=$!; }
  tracer=; [[ -n ${AGENTX_TRACE_AT:-} ]] && { trace "$dir" & tracer=$!; }
  log "c$conc start"
  # Bound: duration + the scenario's 1800 s warmup grace + 1800 s slack.
  timeout --kill-after=60 $((seconds + 3600)) "$AGENTX" profile \
    --url "$client_url" \
    --model deepseek-v41 \
    --tokenizer "$tokenizer" \
    --concurrency "$conc" \
    --benchmark-duration "$seconds" \
    --tokenizer-trust-remote-code \
    --public-dataset semianalysis_cc_traces_weka_062126 \
    --extra-inputs '{"chat_template_kwargs":{"reasoning_effort":"high","thinking":true},"temperature":1}' \
    --ui simple \
    --output-artifact-dir "$dir/artifacts" ${AGENTX_EXTRA:-} > "$dir/aiperf.log" 2>&1
  rc=$?
  kill "$scraper" 2>/dev/null
  [[ -n $observer ]] && kill "$observer" 2>/dev/null
  [[ -n $tracer ]] && kill "$tracer" 2>/dev/null
  curl -s --max-time 10 "$metrics_url/metrics" > "$dir/metrics/end.prom"
  log "c$conc rc=$rc"
  [[ $rc == 0 ]] && done_levels=$((done_levels + 1))
done
[[ -n ${router:-} ]] && kill "$router" 2>/dev/null
python3 "$(dirname "$0")/agentx_summary.py" "$out" --chips "${AGENTX_CHIPS:-8}" > "$out/summary.tsv" 2>> "$out/sweep.log"
cat "$out/summary.tsv"
[[ $done_levels -gt 0 ]]
