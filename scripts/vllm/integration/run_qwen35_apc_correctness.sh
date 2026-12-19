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
#
# Single-instance prefix caching on the unified KV pool: a cache hit must
# restore the Mamba state, not just the attention KV. Covers the plain serving
# path, which the disagg job does not.
set -euo pipefail

# Ensure KV_TRANSPORT is defined to avoid failures with `set -u`.
: "${KV_TRANSPORT:=raiden}"

MODEL="${MODEL:-Qwen/Qwen3.5-35B-A3B-FP8}"
PORT="${PORT:-8000}"
STARTUP_TIMEOUT_S="${STARTUP_TIMEOUT_S:-2700}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# max_num_seqs=1 removes batching nondeterminism, so a cold/warm difference is
# the cache and nothing else. mamba_cache_mode resolves to align on its own.
#
# Two token buckets instead of the default ten (16 to 8192, ~45s of compile
# each). With one sequence a decode step is 1 token and pads to 16; the smokes'
# prefills run 24 to 4755 tokens, cold or as the uncached tail of a hit, and
# all pad to 8192, which has to stay: a step above the largest bucket fails the
# runner's padding assert. Padding the ~70 prefills costs seconds; the eight
# buckets dropped cost ~6 minutes of boot.
COMPILATION_CONFIG='{"backend":"vllm_torchtpu.compilation.tpu_compiler.TpuCompilerAdaptor","compile_sizes":[16,8192],"inductor_compile_config":{"enable_auto_functionalized_v2":false,"size_asserts":false,"alignment_asserts":false,"scalar_asserts":false}}'

vllm serve "$MODEL" \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --max-model-len 16384 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 1 \
  --compilation-config "$COMPILATION_CONFIG" \
  --port "$PORT" \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --quantization fp8 \
  --attention-backend CUSTOM \
  --block-size 256 \
  --language-model-only \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --default-chat-template-kwargs '{"enable_thinking":false}' &
SERVER_PID=$!
trap 'kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null' EXIT

deadline=$((SECONDS + STARTUP_TIMEOUT_S))
until curl -sf "localhost:$PORT/health" >/dev/null; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "APC_CORRECTNESS_FAIL: server exited during startup"
    exit 1
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "APC_CORRECTNESS_FAIL: server did not become healthy in time"
    exit 1
  fi
  sleep 10
done

# With GDN internal prefill checkpoints, cold requests prefill the full prompt
# in one chunk while warm requests compute only the uncached tail from the
# saved checkpoint state. Across 203 cold/warm CI pairs, this chunking
# difference gives p50 ~1.9e-3, p99 ~1.04e-2, and max ~1.36e-2 on confident
# tokens (whereas a wrong state drifts by >0.1). Keep the 1e-2 bound on the
# run high median while allowing up to 3 of 8 attempts up to 3e-2, unless the
# caller explicitly overrides PREFIX_E2E_DIVERGENCE_LOGPROB_ATOL.
divergence_args=(--host localhost --port "$PORT" --model "$MODEL")
if [ -n "${PREFIX_E2E_DIVERGENCE_LOGPROB_ATOL:-}" ]; then
  divergence_args+=(--logprob-atol "$PREFIX_E2E_DIVERGENCE_LOGPROB_ATOL")
else
  divergence_args+=(--logprob-atol 3e-2 --logprob-median-atol 1e-2)
fi
python3 "$HERE/smoke_prefix_cache_e2e_divergence.py" "${divergence_args[@]}"
python3 "$HERE/smoke_prefix_cache_correctness.py" \
  --host localhost --port "$PORT" --model "$MODEL"
# The one above repeat a single prompt, so a resumed request gets back a slot
# holding that same prompt's state and a missing restore stays invisible. This
# interleaves two prefixes so the slot always carries the wrong one. The
# 8192-token prefill chunk spans several KV blocks, so a resumed request
# computes its tail in other chunks than the cold run and greedy tokens can
# flip at near-ties: compare with a cached run instead (see the script).
python3 "$HERE/smoke_mamba_state_contamination.py" \
  --host localhost --port "$PORT" --model "$MODEL" --reference cached

# A run that never hit the cache would pass both smokes vacuously.
hits=$(curl -sf "localhost:$PORT/metrics" |
  awk '/^vllm:prefix_cache_hits_total/ {s += $2} END {printf "%d", s}')
echo "prefix_cache_hits_total=$hits"
if [ "$hits" -le 0 ]; then
  echo "APC_CORRECTNESS_FAIL: prefix cache never hit"
  exit 1
fi

echo "APC_CORRECTNESS_OK"
