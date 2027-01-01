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

# Opt-in fused Pallas gated-MLP activation + dynamic FP8 quantization ahead of
# per-channel or per-tensor FP8 down_proj on TPU v7x (Gemma 4). Off by default:
# the fused kernel is not bit-identical to the unfused path.
# TODO(#5221): flip the default on TPU v7x once throughput, HBM, and eval
# parity are validated across supported Gemma 4 TP configs and nightly CI is
# clean, or remove this key once FP8 MLP fusion paths are consolidated.
FUSED_GATED_MLP_FP8_KEY = "tpu_fused_gated_mlp_fp8"

# Store an untied, unquantized LM head as [hidden, vocab shard] row-major, so
# the vocab projection is a plain matmul. Changes the accumulation order of the
# logits (last-bit differences). Off by default.
LM_HEAD_HIDDEN_MAJOR_KEY = "tpu_lm_head_hidden_major"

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

# With TPU_DP_VOCAB_PARALLEL, each rank sends only the embedding rows it owns
# to their engines with one ragged all-to-all over DP, in token buckets up to
# the decode bucket at max_num_reqs, instead of reduce-scattering every
# engine's lookup partial. Off by default.
# TODO: flip the default to true once same-slice decode, prefill and mixed
# A/Bs of the DP x TP layouts TPU_DP_VOCAB_PARALLEL serves show no step slower
# with it on, on v7x and on v6e; the rows are bitwise the same at TP > 1, so it
# needs no eval. Remove this key one release after the default flips to true.
DP_VOCAB_EMBED_ROWS_KEY = "tpu_dp_vocab_embed_rows"


# PCP streaming attention's history (cached-prefix) pass: the KV pages per
# source rank folded into each online-softmax update ("auto", the default, or a
# positive count; see pcp_streaming_rpa's select_history_kv_block), and the lean
# per-page work (bool, default true), which drops only work that does not change
# results. Every PCP rank reads them from the same config; both change the
# compiled attention, so they stay in the compile cache key.
PCP_ATTN_KV_PAGES_KEY = "tpu_pcp_attn_kv_pages"
PCP_ATTN_LEAN_KEY = "tpu_pcp_attn_lean"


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


def pcp_attn_kv_pages(vllm_config: "VllmConfig | None") -> int | str:
    """Returns `additional_config[PCP_ATTN_KV_PAGES_KEY]`: "auto" (the default)
    or a positive int; anything else raises."""
    additional_config = _additional_config(vllm_config)
    value = (
        "auto"
        if additional_config is None
        else additional_config.get(PCP_ATTN_KV_PAGES_KEY, "auto")
    )
    # A bool is an int, so True would otherwise read as one page.
    if value == "auto" or (
        isinstance(value, int) and not isinstance(value, bool) and value > 0
    ):
        return value
    raise ValueError(
        f'additional_config[{PCP_ATTN_KV_PAGES_KEY!r}] must be "auto" or a '
        f"positive int, got {value!r}"
    )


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
