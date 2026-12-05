#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# One InferenceX AgentX run against a running server, scored with InferenceX's
# own aggregation.
#
#   scripts/dsv41f_mk_bench/agentx.sh OUT_DIR CONCURRENCY [URL] [METRICS_URL]
#
# URL defaults to http://127.0.0.1:8001 (session_proxy.py in front of the
# server); METRICS_URL to http://127.0.0.1:8000/metrics.
#
# Environment
#   AIPERF         aiperf executable (default: aiperf on PATH)
#   INFERENCEX     InferenceX checkout (required)
#   DURATION       benchmark seconds (default 3600; the scenario needs at least 900)
#   CHIPS          accelerators the throughput is divided by (default 4)
#   SPEC_DECODING  label in the result: mtp (InferenceX's name for DeepSeek-V4.1
#                  speculative decoding, default) or none
#   DP_ATTENTION   label in the result: true for the stock engine (default false)
set -euo pipefail

out=${1:?usage: agentx.sh OUT_DIR CONCURRENCY [URL] [METRICS_URL]}
conc=${2:?concurrency}
url=${3:-http://127.0.0.1:8001}
metrics=${4:-http://127.0.0.1:8000/metrics}
duration=${DURATION:-3600}
inferencex=${INFERENCEX:?set INFERENCEX to an InferenceX checkout}
mkdir -p "$out/aiperf"

AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 \
AIPERF_DATASET_PUBLIC_DATASET_TIMEOUT=1800 \
AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true \
"${AIPERF:-aiperf}" profile \
  --scenario inferencex-agentx-mvp \
  --public-dataset semianalysis_cc_traces_weka_062126 --num-dataset-entries 393 \
  --url "$url" --endpoint /v1/chat/completions --endpoint-type chat --streaming \
  --model deepseek-v41 \
  --tokenizer deepseek-ai/DeepSeek-V4.1-Flash \
  --tokenizer-revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027 --tokenizer-trust-remote-code \
  --concurrency "$conc" --benchmark-duration "$duration" \
  --random-seed 42 --failed-request-threshold 0.10 \
  --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
  --warmup-requests-per-lane 10 --warmup-grace-period 1800 \
  --trace-idle-gap-cap-seconds 300 --use-server-token-count \
  --stats-interval 30 --slice-duration 1.0 --no-gpu-telemetry \
  --server-metrics "$metrics" \
  --export-level raw --output-artifact-dir "$out/aiperf"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
ln -s "$(realpath "$out/aiperf")" "$tmp/aiperf_artifacts"
PYTHONPATH=$inferencex/inferencex-e2e RESULT_DIR=$tmp AGENTIC_OUTPUT_DIR=$out \
RESULT_FILENAME=aggregate FRAMEWORK=vllm-torchtpu MODEL=deepseek-ai/DeepSeek-V4.1-Flash \
PRECISION=fp4 SPEC_DECODING=${SPEC_DECODING:-mtp} CONC=$conc \
TP=${CHIPS:-4} EP_SIZE=${CHIPS:-4} DP_ATTENTION=${DP_ATTENTION:-false} \
KV_OFFLOADING=none RUNNER_TYPE=tpu7x \
  python3 -m infx.results.agentic.process_agentic_result

python3 - "$out/aggregate.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))["request_metrics"]
print(f"output tok/s/chip {m['throughput']['per_gpu']['output_tput_tps']:.1f}  "
      f"interactivity p50 {m['latency']['intvty']['p50']:.1f} p90 {m['latency']['intvty']['p90']:.1f} tok/s  "
      f"TTFT p50 {m['latency']['ttft']['p50'] * 1e3:.0f} ms")
EOF
