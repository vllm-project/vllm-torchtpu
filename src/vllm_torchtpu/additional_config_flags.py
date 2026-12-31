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
"""`--additional-config` switches and settings.

Kept free of vLLM model-layer imports so the platform can validate values at
startup.
"""

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Sequence parallelism for dense tensor-parallel decoder layers (wired for
# dense per-channel or per-tensor FP8 Gemma 4). Off by default.
DENSE_SEQUENCE_PARALLEL_KEY = "tpu_dense_sequence_parallel"
# Hierarchical reduce-scatter + residual epilogue mode ("off"|"bf16"|"fp8")
# when `tpu_dense_sequence_parallel` is enabled. Off by default.
DENSE_SP_HIER_RS_KEY = "tpu_dense_sp_hier_rs"
_DENSE_SP_HIER_RS_VALUES = frozenset({"off", "bf16", "fp8"})

# Opt-in pre-MLP fused RMSNorm + dynamic FP8 quantization ahead of gate_up_proj
# (wired for dense per-channel or per-tensor FP8 Gemma 4 on TPU v7x). Off by
# default: the fused kernel is not bit-identical to the unfused path.
# TODO(#4714): flip the default on TPU v7x once measured across additional
# dense FP8 models, or remove this key once norm-to-FP8-linear fusion paths
# are consolidated.
FUSED_RMSNORM_FP8_KEY = "tpu_fused_rmsnorm_fp8"

# Sequence-parallel prefill with replicated dense weights for the Qwen3-VL
# dense text backbone (models/qwen3_vl/sequence_parallel_prefill.py), on the
# architectures below. Off by default: it costs (TP - 1) times each rank's
# dense weight shard of KV cache.
SEQUENCE_PARALLEL_PREFILL_KEY = "tpu_sequence_parallel_prefill"
SEQUENCE_PARALLEL_PREFILL_ARCHITECTURES = (
    "Qwen3VLForConditionalGeneration",
    "Cosmos3ForConditionalGeneration",
)

# The Qwen3-VL vision tower run on each TP rank's rows with every rank's
# linear shards (models/qwen3_vl/sequence_parallel_vision.py). Off by default:
# it costs (TP - 1) times each rank's shard of the tower's linears.
SEQUENCE_PARALLEL_VISION_KEY = "tpu_sequence_parallel_vision"
SEQUENCE_PARALLEL_VISION_ARCHITECTURES = (
    *SEQUENCE_PARALLEL_PREFILL_ARCHITECTURES,
    "Qwen3VLMoeForConditionalGeneration",
)

# Opt-in remote token-owner scatter in tokamax routing MoE: Qwen4Exp (pure EP
# with --enable-hc-sp) and `TPU_USE_ROUTING_MOE=1` with per-device tokens. Off
# by default.
# TODO: Which choice is faster depends on the TPU generation. Once each
# generation has numbers, pick the default per generation and keep this key as
# an override.
MOE_REMOTE_SCATTER_KEY = "tpu_moe_remote_scatter"

# Opt-in packed MoE dispatch: gather hidden states and router logits in one
# all-gather when both are 2-D with the same dtype. Off by default.
# TODO: Drop this switch once HLO and a prefill/decode A/B justify packing by
# default.
MOE_PACKED_DISPATCH_KEY = "tpu_moe_packed_dispatch"

# Fraction of the VMEM limit, in (0, 1], that the routing_gmm tile plan of
# `TPU_USE_ROUTING_MOE=1` layers may use (tokamax
# `RoutingGmmPlan.vmem_usage_fraction`). Unset keeps tokamax's default (0.9).
# Lower it (0.8, say) when routing_gmm fails to compile with a VMEM
# out-of-memory error. Qwen4Exp's routing MoE layers don't read it.
ROUTING_MOE_GMM_VMEM_FRACTION_KEY = "tpu_routing_moe_gmm_vmem_fraction"

# Opt-in tokamax Batched RPA for dense Qwen4Exp attention layers. Off by default.
ATTN_BATCHED_RPA_KEY = "tpu_attn_batched_rpa"

# Opt-in bf16 reduce-scatter for GQA DCP CACHE_ONLY merge in forward_with_dcp.
# When it helps: under GQA DCP (dcp_world_size > 1) on large [T, H * dcp, D]
# prefill or high-token buckets where reduce-scatter ICI bytes and the
# intermediate f32 [T, H * dcp, D] buffer dominate merge time; cuts
# reduce-scatter traffic in half and skips materializing that f32 buffer while
# keeping LSE all_gather, logsumexp, and weight > 0 masking in f32.
# Kept opt-in (default false) so other GQA models keep f32 multiply and
# reduce-scatter numerics (and MLA's existing TPU_DCP_RS_OUT_PRECISION
# path keeps its f32 multiply via weight_in_out_dtype=False) until
# cross-model GQA DCP evals cover them. Changes the compiled graph, so it
# stays out of
# HASH_IGNORED_ADDITIONAL_CONFIG_KEYS.
DCP_GQA_RS_BF16_KEY = "tpu_dcp_gqa_rs_bf16"

# Opt-in single-exchange packed all_to_all GQA decode merge under DCP (default
# off; falls back to cp_lse_ag_out_rs above 512 tokens). Uses an
# --additional-config boolean during rollout (R-6.2) with a 512-token cutoff
# for single-exchange packed jax.lax.all_to_all pallas.jax_op over GQA
# head_dim, kept separate from Sparse MLA's older TPU_DCP_LSE_MERGE_A2A
# (64-token two-exchange all_to_all over kv_lora_rank in cp_mla_attention.py).
# Changes the compiled graph, so it stays out of HASH_IGNORED_ADDITIONAL_CONFIG_KEYS.
# Removal condition (R-6.2): remove once packed all_to_all is validated as the
# default GQA DCP decode merge path or superseded by a unified collective path.
DCP_COMM_PACKED_A2A_KEY = "tpu_dcp_comm_packed_a2a"

# Opt-in fused Pallas gated-MLP activation + dynamic FP8 quantization ahead of
# per-channel or per-tensor FP8 down_proj on TPU v7x (Gemma 4). Off by default:
# the fused kernel is not bit-identical to the unfused path.
# TODO(#5221): flip the default on TPU v7x once throughput, HBM, and eval
# parity are validated across supported Gemma 4 TP configs and nightly CI is
# clean, or remove this key once FP8 MLP fusion paths are consolidated.
FUSED_GATED_MLP_FP8_KEY = "tpu_fused_gated_mlp_fp8"

# PrefixAwareScheduler also counts the prompt tokens an `ExternalPrefixProbe`
# KV connector (host offload) could load as warm. Off by default because host
# tokens still need new HBM blocks at admission; it becomes the default (and
# this key goes away) once an on/off A/B at high KV usage on a host-offload
# config shows a p90 E2EL and TPS gain. See docs/reference/env_vars.md.
PAW_CONNECTOR_WARMTH_KEY = "paw_connector_warmth"

# Defer KV connector cache registration (register_kv_caches,
# set_host_xfer_buffer_ops, register_runner) until after capture_model() and
# post-compile heap release so connector host staging buffers do not overlap
# with the XLA compilation host DRAM peak. On by default; setting False
# restores eager registration in initialize_from_config(), and
# VLLM_ELASTIC_EP_SCALE_UP_LAUNCH forces eager registration. Host-side startup
# sequencing only, so listed in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS.
DEFER_KV_CONNECTOR_INIT_KEY = "tpu_defer_kv_connector_init"

# Opt-in startup log line with the engine's parallel configuration. Off by
# default. It changes no compiled graph, so it is listed in
# HASH_IGNORED_ADDITIONAL_CONFIG_KEYS.
EMIT_PLACEMENT_KEY = "tpu_emit_placement"

# Opt-in event-gated Stage-3 send registration on pipeline KV producers
# (distributed/kv_transfer/tpu_connector.py). Off by default. Host-side only,
# so listed in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS.
STAGE3_PARK_SEND_REGISTRATION_KEY = "tpu_stage3_park_send_registration"

# Opt-in packed int32 buffer serialization for NewRequestData.block_ids
# (core/newreq_blkarr.py). Host-only; listed in
# HASH_IGNORED_ADDITIONAL_CONFIG_KEYS.
NEWREQ_BLKARR_KEY = "tpu_newreq_blkarr"


def _additional_config(vllm_config: "VllmConfig | None") -> dict[str, Any] | None:
    if vllm_config is None:
        return None
    extra = vllm_config.additional_config
    # Treat None or non-dict test stubs (e.g. MagicMock) as unset.
    if not isinstance(extra, dict):
        return None
    return cast("dict[str, Any]", extra)


def additional_config_bool(
    vllm_config: "VllmConfig | None",
    key: str,
    *,
    default: bool = False,
) -> bool:
    """Returns `additional_config[key]` (or `default`); a non-bool raises."""
    additional_config = _additional_config(vllm_config)
    if additional_config is None:
        return default
    value = additional_config.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"additional_config[{key!r}] must be a bool, got {value!r}")
    return value


def routing_moe_gmm_vmem_fraction(vllm_config: "VllmConfig | None") -> float | None:
    """Returns `additional_config[ROUTING_MOE_GMM_VMEM_FRACTION_KEY]`, or None
    when unset; a value that isn't a number in (0, 1] raises."""
    if vllm_config is None:
        return None
    extra = vllm_config.additional_config
    # Treat None or non-dict test stubs (e.g. MagicMock) as unset.
    if not isinstance(extra, dict):
        return None
    value = cast("dict[str, Any]", extra).get(ROUTING_MOE_GMM_VMEM_FRACTION_KEY)
    if value is None:
        return None
    # A bool is an int, so True would otherwise read as 1. nan fails the range
    # test: every comparison with nan is False.
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not 0 < value <= 1
    ):
        raise ValueError(
            f"additional_config[{ROUTING_MOE_GMM_VMEM_FRACTION_KEY!r}] must be a "
            f"number greater than 0 and at most 1, got {value!r}"
        )
    return float(value)


def dense_sp_hier_rs_mode(vllm_config: "VllmConfig | None") -> str:
    """Returns `additional_config['tpu_dense_sp_hier_rs']` (`off|bf16|fp8`)."""
    additional_config = _additional_config(vllm_config)
    if additional_config is None:
        return "off"
    value = additional_config.get(DENSE_SP_HIER_RS_KEY, "off")
    if not isinstance(value, str) or value not in _DENSE_SP_HIER_RS_VALUES:
        raise ValueError(
            f"additional_config[{DENSE_SP_HIER_RS_KEY!r}] must be one of "
            f"{sorted(_DENSE_SP_HIER_RS_VALUES)}, got {value!r}"
        )
    if value != "off" and not additional_config_bool(
        vllm_config, DENSE_SEQUENCE_PARALLEL_KEY
    ):
        raise ValueError(
            f"additional_config[{DENSE_SP_HIER_RS_KEY!r}]={value!r} requires "
            f"additional_config[{DENSE_SEQUENCE_PARALLEL_KEY!r}] = True"
        )
    return value


def defer_kv_connector_init_enabled(vllm_config: "VllmConfig | None") -> bool:
    """Returns whether deferred KV connector registration is enabled."""
    return additional_config_bool(
        vllm_config, DEFER_KV_CONNECTOR_INIT_KEY, default=True
    )


# The local directory MoE routing counts are written to (moe_routing_counts.py);
# unset, nothing is counted. compute_tpu_compilation_hash hashes whether routes
# are counted, so the key is in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS.
MOE_ROUTING_COUNTS_DIR_KEY = "tpu_moe_routing_counts_dir"


def moe_routing_counts_dir(vllm_config: "VllmConfig | None") -> str:
    """Returns `additional_config[MOE_ROUTING_COUNTS_DIR_KEY]` ("" when unset); a
    value that is not a local path (a URI such as gs://...) raises."""
    extra = getattr(vllm_config, "additional_config", None)
    value = extra.get(MOE_ROUTING_COUNTS_DIR_KEY) if isinstance(extra, dict) else None
    if value is None:
        return ""
    if not isinstance(value, str) or "://" in value:
        raise ValueError(
            f"additional_config[{MOE_ROUTING_COUNTS_DIR_KEY!r}] must be a local "
            f"directory path, not a URI, got {value!r}"
        )
    return value
