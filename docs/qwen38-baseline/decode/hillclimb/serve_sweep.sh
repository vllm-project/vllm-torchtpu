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

# Native decode hill-climb launcher: starts vllm serve (synthetic or normal KV mode),
# parameterized by layout and the knobs below. Run on every host:
#   LAYOUT=tp32dcp8 bash serve_sweep.sh <host-rank>
# Knobs (env, defaults = the 2026-10-30 baseline):
#   LAYOUT        dp8tp4 | dp4tp8dcp2 | dp4tp8 | tp32dcp8 | tp32dcp4 | dp2tp16dcp4   (layout.sh)
#                 eight hosts: dp16tp4; sixteen hosts: dp32tp4
#                 single host: tp8 | tp8xdcp2 | dp2xtp4
#   GLOBAL_SEQS   total concurrent requests across the slice (max-num-seqs = GLOBAL_SEQS / engines)
#   MTP_K         draft tokens per step; 0 disables speculative decoding
#   SYNTH_ACCEPT  "" (verify drafts against the target) | comma list of per-position unconditional acceptance rates,
#                 e.g. 0.832,0.692,0.576 (synthetic rejection: draft i is accepted with that marginal probability)
#   MNBT          --max-num-batched-tokens
#   KV_BYTES      --kv-cache-memory-bytes; "auto" lets --gpu-memory-utilization size the pool
#   ASYNC_SCHED   1 = --async-scheduling (baseline), 0 = --no-async-scheduling
#   FUSED_EP      0 | v2 | adaptive: fused expert-parallel MoE kernel on every step (adaptive needs torch_tpu >= dev20261017)
#   W4A8          1 = fp8 activations in the fused EP kernel (needs FUSED_EP); 0 = W4A16 as served
#   HOT_SET       "" (real/dummy routing) | "uniform" (balanced simulated routing)
#   BLOCK_SIZE    --block-size (baseline 384)
#   EXPERT_BLOCK  "" (served block-16 scales) | 256 | 512: requantize expert scales so the matmul scales after the MXU
#   A2A_SC_OFFLOAD "" (libtpu default) | 0 | 1: SparseCore offload of the ragged all-to-all (LIBTPU_INIT_ARGS)
#   A2A_ASYNC     "" (libtpu default) | 1: asynchronous ragged all-to-all (LIBTPU_INIT_ARGS)
#   FUSED_DRAFT   1 = draft steps 1..K-1 as one compiled program (VLLM_TPU_FUSED_DRAFT_LOOP); single-engine layouts only
#   FAST_SUBST    1 = steady-state fast token substitution (VLLM_TPU_FAST_TOKEN_SUBSTITUTION)
#   LM_HEAD_HIDDEN_MAJOR cfg = store the LM head [hidden, vocab shard] so the vocab projection is a plain matmul
#                 (additional_config tpu_lm_head_hidden_major; reduction order: logits may differ in the last bf16 bit)
#   EMBED_SHARD   ep = split the token embedding over all DP x TP ranks (TPU_DP_VOCAB_PARALLEL=1; under MTP the lm_head
#                 stays on the TP group); "" = vocab-parallel over TP
#   WEIGHTS       dummy (default) | real: real checkpoint at MODEL_PATH
#   LOAD_FORMAT   with WEIGHTS=real: --load-format (e.g. runai_streamer for a gs:// MODEL_PATH); unset = vLLM default
#   TOKENIZER     --tokenizer dir (a gs:// MODEL_PATH makes every process pull it into one cache dir: a reader can
#                 see a half-written tokenizer.json)
#   KV_MODE       synthetic (default, needs dummy weights) | normal: real prefill with prefix caching
#   EXTRA_ARGS    appended verbatim to vllm serve
#   NATIVE_HTTP_HOST / NATIVE_HTTP_PORT  API server bind address and port (default 0.0.0.0, 8000)
#   EXTRA_LIBTPU_ARGS  libtpu flags appended to LIBTPU_INIT_ARGS (no spaces: one flag per arm)
#   MAX_MODEL_LEN --max-model-len (default 1048576); a KV pool smaller than one request of that length fails boot
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname -- "$0")/../env.sh" "${1:?Pass the host rank}"
# shellcheck disable=SC1091
source "$(dirname -- "$0")/layout.sh"
KV_BYTES=${KV_BYTES:-auto}
ASYNC_SCHED=${ASYNC_SCHED:-1}
FUSED_EP=${FUSED_EP:-0}
W4A8=${W4A8:-0}
BLOCK_SIZE=${BLOCK_SIZE:-384}
HOT_SET=${HOT_SET:-}
EXPERT_BLOCK=${EXPERT_BLOCK:-}
A2A_SC_OFFLOAD=${A2A_SC_OFFLOAD:-}
A2A_ASYNC=${A2A_ASYNC:-}
FUSED_DRAFT=${FUSED_DRAFT:-0}
FAST_SUBST=${FAST_SUBST:-0}
LM_HEAD_HIDDEN_MAJOR=${LM_HEAD_HIDDEN_MAJOR:-0}
EMBED_SHARD=${EMBED_SHARD:-}
WEIGHTS=${WEIGHTS:-dummy}
SYNTH_ACCEPT=${SYNTH_ACCEPT:-}
KV_MODE=${KV_MODE:-synthetic}
read -r -a EXTRA_ARGV <<< "${EXTRA_ARGS:-}"
cd "$(dirname -- "$0")/.."

if [[ "$FUSED_DRAFT" == 1 ]]; then
  # The fused draft loop does not support EP across data-parallel engines (idle ranks replay the per-step trace).
  (( ENGINES == 1 )) || { echo "FUSED_DRAFT=1 needs a single-engine layout (got $ENGINES engines)" >&2; exit 2; }
  export VLLM_TPU_FUSED_DRAFT_LOOP=1
fi
[[ "$FAST_SUBST" == 1 ]] && export VLLM_TPU_FAST_TOKEN_SUBSTITUTION=1
ADDL_BASE='"tpu_online_fp8":{"enabled":true,"weight_scheme":"per_channel","targets":["model.layers.*.self_attn.qkv_proj","model.layers.*.self_attn.o_proj","model.layers.*.linear_attn.in_proj_qkvz","model.layers.*.linear_attn.in_proj_ba","model.layers.*.linear_attn.out_proj","model.layers.*.mlp.shared_expert.gate_up_proj","model.layers.*.mlp.shared_expert.down_proj"],"exclude":["model.layers.*.mlp.experts*"]}'
# ADDL_EXTRA: extra additional_config keys (a JSON object body without braces), merged into --additional-config.
ADDL_EXTRA=""
case "$LM_HEAD_HIDDEN_MAJOR" in
  0) ;;
  cfg) ADDL_EXTRA="${ADDL_EXTRA:+$ADDL_EXTRA,}\"tpu_lm_head_hidden_major\":true" ;;
  *) echo "LM_HEAD_HIDDEN_MAJOR must be 0 or cfg" >&2; exit 2 ;;
esac
# DFP=1 / DFP_OFF=a,b: the tpu_decode_fast_paths additional_config section (trees after the #4767 redesign).
DFP=${DFP:-0}; DFP_OFF=${DFP_OFF:-}
if [ "$DFP" = 1 ] || [ -n "$DFP_OFF" ]; then
  DFP_EN=false; [ "$DFP" = 1 ] && DFP_EN=true
  DFP_OFFJ=$(printf '%s' "$DFP_OFF" | awk -F, '{for (i = 1; i <= NF; i++) if ($i != "") printf "%s\"%s\"", (n++ ? "," : ""), $i}')
  ADDL_EXTRA="${ADDL_EXTRA:+$ADDL_EXTRA,}\"tpu_decode_fast_paths\":{\"enabled\":$DFP_EN,\"off\":[$DFP_OFFJ]}"
fi
# MODEL_PLAN=<profile>: additional_config["model_plan"]["profile"] (models/qwen3_5 experimental profile, e.g.
#   qwen3.8-2.4t-decode); EMBED_ROWS=cfg: additional_config "tpu_dp_vocab_embed_rows" (owned-row embedding lookup).
MODEL_PLAN=${MODEL_PLAN:-}; EMBED_ROWS=${EMBED_ROWS:-0}
[ -n "$MODEL_PLAN" ] && ADDL_EXTRA="${ADDL_EXTRA:+$ADDL_EXTRA,}\"model_plan\":{\"profile\":\"$MODEL_PLAN\"}"
case "$EMBED_ROWS" in 0) ;; cfg) ADDL_EXTRA="${ADDL_EXTRA:+$ADDL_EXTRA,}\"tpu_dp_vocab_embed_rows\":true" ;; *) echo "EMBED_ROWS must be 0 or cfg" >&2; exit 2 ;; esac
# ROPE_IN_GRAPH=0|1: additional_config "tpu_rope_in_graph" (main #3352 turned it on by default); unset keeps the default,
# except under the Qwen3.8 decode profile, whose command in models/qwen3_5/README.md sets it false (rope caches,
# measured 1.5% faster).
ROPE_IN_GRAPH=${ROPE_IN_GRAPH:-}
[ -z "$ROPE_IN_GRAPH" ] && [ "${MODEL_PLAN:-}" = qwen3.8-2.4t-decode ] && ROPE_IN_GRAPH=0
case "$ROPE_IN_GRAPH" in "") ;; 0) ADDL_EXTRA="${ADDL_EXTRA:+$ADDL_EXTRA,}\"tpu_rope_in_graph\":false" ;; 1) ADDL_EXTRA="${ADDL_EXTRA:+$ADDL_EXTRA,}\"tpu_rope_in_graph\":true" ;; *) echo "ROPE_IN_GRAPH must be 0 or 1" >&2; exit 2 ;; esac
# VP_SAMPLING=off|greedy|all: additional_config "tpu_vocab_parallel_sampling" ("all" with MTP also samples non-greedy
#   verify steps from per-vocab-shard top-k candidates, trees with the consolidated #5079); unset keeps the default.
VP_SAMPLING=${VP_SAMPLING:-}
case "$VP_SAMPLING" in "") ;; off|greedy|all) ADDL_EXTRA="${ADDL_EXTRA:+$ADDL_EXTRA,}\"tpu_vocab_parallel_sampling\":\"$VP_SAMPLING\"" ;; *) echo "VP_SAMPLING must be off, greedy or all" >&2; exit 2 ;; esac
# EXCH_CFG=1: the ragged a2a exchange's additional_config section (main-based trees read its settings from
# VllmConfig instead of TPU_MOE_* env vars; every a2a_* decode path is on while the section is given).
EXCH_CFG=${EXCH_CFG:-0}
case "$EXCH_CFG" in 0) ;; 1) ADDL_EXTRA="${ADDL_EXTRA:+$ADDL_EXTRA,}\"tpu_moe_exchange\":{\"skip_padded_tokens\":true}" ;; *) echo "EXCH_CFG must be 0 or 1" >&2; exit 2 ;; esac
# MOE_COUNTS=1: each DP engine writes its MoE routing counts (cumulative, rewritten every 60 s) under this pod's synced
#   output dir, the input of python -m vllm_torchtpu.tools.build_expert_placement (additional_config key
#   tpu_moe_routing_counts_dir).
if [ "${MOE_COUNTS:-0}" = 1 ]; then
  MC_DIR="${CDK_OUTPUT_DIR:-/root}/routing-counts-h${HOST_RANK}"; mkdir -p "$MC_DIR"
  ADDL_EXTRA="${ADDL_EXTRA:+$ADDL_EXTRA,}\"tpu_moe_routing_counts_dir\":\"$MC_DIR\""
fi
ADDL_JSON="{${ADDL_BASE}${ADDL_EXTRA:+,$ADDL_EXTRA}}"
case "$EMBED_SHARD" in
  "") ;;
  ep) export TPU_DP_VOCAB_PARALLEL=1 ;;
  *) echo "EMBED_SHARD must be empty or ep" >&2; exit 2 ;;
esac
[[ -n "$EXPERT_BLOCK" ]] && export MOE_REQUANTIZE_BLOCK_SIZE="$EXPERT_BLOCK"
case "$A2A_SC_OFFLOAD" in
  "") ;;
  0) LIBTPU_INIT_ARGS="$LIBTPU_INIT_ARGS --xla_tpu_enable_sparse_core_collective_offload_ragged_all_to_all=false"; export LIBTPU_INIT_ARGS ;;
  1) LIBTPU_INIT_ARGS="$LIBTPU_INIT_ARGS --xla_tpu_enable_sparse_core_collective_offload_ragged_all_to_all=true"; export LIBTPU_INIT_ARGS ;;
  *) echo "A2A_SC_OFFLOAD must be empty, 0 or 1" >&2; exit 2 ;;
esac
case "$A2A_ASYNC" in
  "") ;;
  1) LIBTPU_INIT_ARGS="$LIBTPU_INIT_ARGS --xla_tpu_enable_async_ragged_all_to_all=true"; export LIBTPU_INIT_ARGS ;;
  *) echo "A2A_ASYNC must be empty or 1" >&2; exit 2 ;;
esac
# EXTRA_LIBTPU_ARGS: one arm's extra libtpu flags, appended to LIBTPU_INIT_ARGS (an arm env value cannot hold spaces).
if [[ -n "${EXTRA_LIBTPU_ARGS:-}" ]]; then LIBTPU_INIT_ARGS="$LIBTPU_INIT_ARGS $EXTRA_LIBTPU_ARGS"; export LIBTPU_INIT_ARGS; fi
LOAD_ARGS=(--load-format dummy)
# LOAD_FORMAT (WEIGHTS=real only): e.g. runai_streamer streams a gs:// checkpoint, fetching only each rank's local
# experts under --enable-ep-weight-filter (vllm_torchtpu model_loader_patches); unset keeps vLLM's default loader.
[[ "$WEIGHTS" == real ]] && LOAD_ARGS=(${LOAD_FORMAT:+--load-format "$LOAD_FORMAT"})
case "$KV_MODE" in
  synthetic)
    [[ "$WEIGHTS" == dummy ]] || { echo "KV_MODE=synthetic requires WEIGHTS=dummy" >&2; exit 2; }
    CACHE_ARGS=(--no-enable-prefix-caching --kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_connector_module_path":"synthetic_decode_connector","kv_role":"kv_both","kv_connector_extra_config":{"synthetic_decode_benchmark":true}}') ;;
  normal) CACHE_ARGS=(--enable-prefix-caching) ;;
  *) echo "KV_MODE must be synthetic or normal" >&2; exit 2 ;;
esac
SPEC_ARGS=()
if (( MTP_K > 0 )); then
  SYNTH_JSON=""
  [[ -n "$SYNTH_ACCEPT" ]] && SYNTH_JSON=",\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_rates\":[$SYNTH_ACCEPT]"
  SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_K$SYNTH_JSON}")
fi
KV_ARGS=()
if [[ "$KV_BYTES" != auto ]]; then KV_ARGS=(--kv-cache-memory-bytes "$KV_BYTES"); fi
SCHED_ARGS=(--async-scheduling); (( ASYNC_SCHED )) || SCHED_ARGS=(--no-async-scheduling)
case "$FUSED_EP" in
  0) ;;
  v2|1) export USE_MOE_FUSED_EP_KERNEL=1 MOE_FUSED_EP_KERNEL_MIN_TOKENS=1 ;;
  adaptive) export MOE_FUSED_EP_KERNEL_IMPL=adaptive MOE_FUSED_EP_KERNEL_MIN_TOKENS=1 ;;
  *) echo "FUSED_EP must be 0, v2 or adaptive" >&2; exit 2 ;;
esac
if [[ "$W4A8" == 1 ]]; then
  [[ "$FUSED_EP" != 0 ]] || { echo "W4A8=1 needs FUSED_EP=v2 or adaptive" >&2; exit 2; }
  export MOE_FUSED_EP_ENABLE_W4A8=1
fi
case "$HOT_SET" in
  "") ;;
  uniform) export VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random ;;
  *) echo "HOT_SET must be empty or uniform" >&2; exit 2 ;;
esac
export TORCH_TPU_TIER2_COMPILATION_CACHE="native_decode_${LAYOUT}_${POD_IP}"
echo "HILLCLIMB layout=$LAYOUT host=$HOST_RANK topology=$TPU_TOPOLOGY wrap=$TPU_TOPOLOGY_WRAP engines=$ENGINES seqs/engine=$SEQS_PER_ENGINE mtp=$MTP_K mnbt=$MNBT compile=$COMPILE_SIZES kv=$KV_BYTES async=$ASYNC_SCHED fused_ep=$FUSED_EP w4a8=$W4A8 expert_block=${EXPERT_BLOCK:-16} a2a_sc_offload=${A2A_SC_OFFLOAD:-default} a2a_async=${A2A_ASYNC:-default} fused_draft=$FUSED_DRAFT fast_subst=$FAST_SUBST lm_head_hidden_major=$LM_HEAD_HIDDEN_MAJOR embed_shard=${EMBED_SHARD:-tp} weights=$WEIGHTS kv_mode=$KV_MODE synth_accept=${SYNTH_ACCEPT:-none} vp_sampling=${VP_SAMPLING:-default} hot_set=${HOT_SET:-none} headless=${HEADLESS_ARGS[*]:-no} extra_libtpu_args=${EXTRA_LIBTPU_ARGS:-none}"
# The switches as the server sees them (arm env and the knobs above).
echo "HILLCLIMB_ENV $(env | grep -E '^(TPU_[A-Z0-9_]*(A2A|MOE|RPA|GDN|DECODE|DP_VOCAB|TP4|LM_HEAD|CANDIDATE|EXPERT|ROPE)[A-Z0-9_]*|MOE_[A-Z0-9_]+|VLLM_TPU_[A-Z0-9_]+)=' | sort | tr '\n' ' ')"

# Legacy switch guard: trees whose reviewed decode switches moved to additional_config sections no longer read these
# env vars, and nothing reports them as unread; refuse to serve when one is set but the installed tree does not declare it.
PKG_ENVS="$(python3 -c 'import importlib.util as u, os; print(os.path.join(u.find_spec("vllm_torchtpu").submodule_search_locations[0], "envs.py"))' 2>/dev/null)"
if [ -f "$PKG_ENVS" ]; then
  for v in TPU_MOE_RAGGED_A2A TPU_CANDIDATE_SAMPLING TPU_BATCHED_RPA_VERIFY_BLOCK TPU_MOE_A2A_SC_DISPATCH TPU_MOE_A2A_FP8_DISPATCH \
           TPU_MOE_A2A_FP8_COMBINE TPU_MOE_A2A_CAPACITY TPU_MOE_A2A_ROUTE_CAPACITY TPU_MOE_ROUTE_PLAN_KERNEL \
           TPU_MOE_FUSED_EXPERT_MLP TPU_MOE_GMM_WEIGHT_LOOKAHEAD TPU_MOE_ROUTER_SOFTMAX_TOPK; do
    if [ -n "${!v+x}" ] && ! grep -q "\"$v\"" "$PKG_ENVS"; then
      echo "FATAL: $v is set but this tree does not read it (use its additional_config section)" >&2; exit 2
    fi
  done
fi
exec numactl --interleave=all "$VLLM_BIN" serve \
  --pipeline-parallel-size 1 \
  "${PAR_ARGS[@]}" "${HEADLESS_ARGS[@]}" \
  --distributed-executor-backend mp \
  --data-parallel-backend mp \
  --cpu-distributed-timeout-seconds 14400 \
  --safetensors-load-strategy lazy \
  --enable-ep-weight-filter \
  --dtype bfloat16 \
  --language-model-only \
  --max-model-len "${MAX_MODEL_LEN:-1048576}" \
  --gpu-memory-utilization 0.9 \
  --attention-backend CUSTOM \
  --kv-cache-dtype fp8 \
  --mamba-ssm-cache-dtype bfloat16 \
  --enable-expert-parallel \
  --disable-custom-all-reduce \
  --no-disable-hybrid-kv-cache-manager \
  "${SCHED_ARGS[@]}" \
  --no-enforce-eager \
  --additional-config "${ADDL_JSON}" \
  --seed 42 \
  --generation-config vllm \
  "${LOAD_ARGS[@]}" \
  --hf-overrides '{"max_position_embeddings":1048576,"rope_parameters":{"partial_rotary_factor":0.25,"rope_theta":10000000,"type":"yarn","rope_type":"yarn","factor":4,"original_max_position_embeddings":262144}}' \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --block-size "$BLOCK_SIZE" \
  --prefill-context-parallel-size 1 \
  --max-num-batched-tokens "$MNBT" \
  --max-num-seqs "$SEQS_PER_ENGINE" \
  --compilation-config "{\"backend\":\"vllm_torchtpu.compilation.tpu_compiler.TpuCompilerAdaptor\",\"compile_sizes\":$COMPILE_SIZES,\"inductor_compile_config\":{\"enable_auto_functionalized_v2\":false,\"size_asserts\":false,\"alignment_asserts\":false,\"scalar_asserts\":false}}" \
  "${SPEC_ARGS[@]}" \
  --model "$MODEL_PATH" \
  ${TOKENIZER:+--tokenizer "$TOKENIZER"} \
  --served-model-name qwen38-native-dummy \
  --host "${NATIVE_HTTP_HOST:-0.0.0.0}" \
  --port "${NATIVE_HTTP_PORT:-8000}" \
  --enable-prompt-tokens-details \
  "${KV_ARGS[@]}" \
  "${CACHE_ARGS[@]}" \
  "${EXTRA_ARGV[@]}"
