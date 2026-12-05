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
"""Verification tests for Flash megakernel advisor presets and physics.

Covers Query-Selected Sparse Attention (QSA), Compressed Sparse Attention (CSA),
Sliding Window Attention (SWA), Chunked Encoder-Decoder (CED), HyperConnection
(HC), Manifold-Constrained Hyper-Connections (mHC), Per-Layer Embedding (PLE),
and Engram host-table presets, tolerances, and scaling contracts.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING

import pytest

from tests.megakernel.advisor_test_helpers import (
    BYTES_PER_GB,
    ROUND_HALF_UNIT_ACT_MB,
    ROUND_HALF_UNIT_US,
    ROUND_HALF_UNIT_WEIGHT_GB,
    UNBOUNDED_RATE,
    build_preset_workload,
    load_hf_snapshot,
    load_hf_snapshot_config,
    make_chip,
    scope_by_name,
)
from tests.megakernel.test_advisor_specs import RUNTIME_DTYPE_OVERRIDES
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    constants,
    models,
    report,
    roofline,
    specs,
    text_format,
    verdict,
    vmem,
)
from vllm_torchtpu.megakernel.advisor.regimes import _reference_regime_specs
from vllm_torchtpu.megakernel.advisor.vmem import _dcp_divides_mesh
from vllm_torchtpu.megakernel.core import errors

if TYPE_CHECKING:
    from collections.abc import Mapping

TP_4 = 4
TP_12 = 12
TP_EP_8 = 8
DCP_4 = 4
DCP_8 = 8
DCP_16 = 16
DP_8 = 8
EP_8 = 8
PCP_2 = 2
SPEC_TOKENS_5 = 5
SPEC_TOKENS_7 = 7
BLOCK_K_32 = 32
DSV41_CED_BOUNDARY = 20
PREFILL_WINDOW_1K = 1024
PREFILL_WINDOW_2K = 2048
CONTEXT_1K = 1024
CONTEXT_4K = 4096
CONTEXT_8K = 8192
CONTEXT_32K = 32768
CONTEXT_64K = 65536
CONTEXT_128K = 131072
BATCH_8 = 8
LOW_BATCH_16 = 16
BATCH_64 = 64
LARGE_BATCH_512 = 512
MAX_ROWS_64 = 64
SPEC_TOKENS_3 = 3
EXPERT_BLOCK_K_128 = 128
PREFILL_PP_8 = 8
PREFILL_WINDOW_8K = 8192
MIXED_CHUNK_256 = 256
MIXED_PREFIX_HIT_RATE = 0.90
HALF_DEPTH_DIVISOR = 2
COMPRESSED_RING_TOKS_2 = 2
RESIDUAL_PASSES_4 = 4
MHC_SCRATCH_MATRICES_4 = 4
SWIGLU_MATRICES_3 = 3
LAT_LO_US = 100.0
LAT_HI_US = 200.0
STREAM_BUFFER_COUNT = 4
LOWRANK_SCRATCH_COUNT = 2
PER_OP_RESIDUAL_PASSES = 4
WHOLE_STEP_RESIDUAL_PASSES = 2
BYTES_PER_MB = 1e6
BOUND_SUM_TOL_FACTOR = 3.0
MIN_BOUND_TOL_FACTOR = 4.0
LAT_SLOPE_TOL_FACTOR = 4.0


@dataclass(frozen=True)
class FlashSweepExpectation:
    """Expected deployment layout, sweep entries, and CLI parity per Flash preset."""

    decode_axes: tuple[int, int, int, int]
    prefill_axes: tuple[int, int, int]
    saturation_axes: tuple[int, int, int, int]
    saturation_dp: int
    saturation_batch: int
    prefill_pp: int
    prefill_host_table_overrides: tuple[tuple[str, bool], ...]
    prefill_window: int
    cli_args: tuple[str, ...]
    cli_workload: advisor.WorkloadSpec
    saturation_hbm_fits: bool = True
    cli_kv_dtype: str | None = None


FLASH_PRESET_ALIASES: dict[str, tuple[str, ...]] = {
    "qwen3.8-flash-next": ("qwen3.8-flash", "qwen3.8-flash-next-fp8"),
    "deepseek-v4.1-flash": ("deepseek-v4.1-flash", "deepseek-v41-flash"),
    "minimax-m3.1-flash": ("minimax-m3.1-flash", "minimax-m3.1-flash-fp8"),
}

FLASH_SWEEP_EXPECTATIONS: dict[str, FlashSweepExpectation] = {
    "qwen3.8-flash-next": FlashSweepExpectation(
        decode_axes=(TP_EP_8, TP_EP_8, DCP_4, 3),
        prefill_axes=(1, 1, 1),
        saturation_axes=(2, 4, TP_EP_8, 1),
        saturation_dp=4,
        saturation_batch=constants.SATURATION_BATCH_CAP,
        prefill_pp=8,
        prefill_host_table_overrides=(("ple", False),),
        prefill_window=8192,
        cli_args=(
            "--model",
            "qwen3.8-flash-next",
            "--phase",
            "decode",
            "--batch",
            "16",
            "--context",
            str(CONTEXT_4K),
            "--tp",
            str(TP_EP_8),
            "--ep",
            str(TP_EP_8),
            "--dcp",
            str(DCP_4),
            "--host-table-hbm",
            "ple=cpu",
            "--json",
        ),
        cli_workload=advisor.WorkloadSpec(
            phase="decode",
            batch=16,
            context=CONTEXT_4K,
            tp=TP_EP_8,
            ep=TP_EP_8,
            dcp=DCP_4,
            host_table_hbm_overrides=(("ple", False),),
            batch_explicit=True,
        ),
    ),
    "deepseek-v4.1-flash": FlashSweepExpectation(
        decode_axes=(1, EP_8, 1, SPEC_TOKENS_5),
        prefill_axes=(1, EP_8, 1),
        saturation_axes=(1, DP_8, EP_8, 1),
        saturation_dp=DP_8,
        saturation_batch=constants.SATURATION_BATCH_CAP,
        prefill_pp=1,
        prefill_host_table_overrides=(),
        prefill_window=PREFILL_WINDOW_1K,
        cli_args=(
            "--model",
            "deepseek-v4.1-flash",
            "--phase",
            "prefill",
            "--batch",
            str(BATCH_8),
            "--isl",
            str(PREFILL_WINDOW_1K),
            "--tp",
            "1",
            "--dp",
            str(DP_8),
            "--ep",
            str(EP_8),
            "--execution",
            "ced",
            "--host-table-hbm",
            "engram_l1=hbm",
            "--json",
        ),
        cli_workload=advisor.WorkloadSpec(
            phase="prefill",
            batch=BATCH_8,
            isl=PREFILL_WINDOW_1K,
            osl=constants.DEFAULT_PREFILL_OSL,
            tp=1,
            dp=DP_8,
            ep=EP_8,
            execution="ced",
            host_table_hbm_overrides=(("engram_l1", True),),
            batch_explicit=True,
        ),
    ),
    "minimax-m3.1-flash": FlashSweepExpectation(
        decode_axes=(TP_EP_8, TP_EP_8, DCP_4, SPEC_TOKENS_7),
        prefill_axes=(TP_EP_8, TP_EP_8, 1),
        saturation_axes=(TP_EP_8, 1, TP_EP_8, DCP_8),
        saturation_dp=1,
        saturation_batch=constants.SATURATION_BASE_BATCH,
        prefill_pp=1,
        prefill_host_table_overrides=(),
        prefill_window=PREFILL_WINDOW_2K,
        cli_args=(
            "--model",
            "minimax-m3.1-flash",
            "--phase",
            "verify",
            "--batch",
            str(BATCH_8),
            "--spec-tokens",
            str(SPEC_TOKENS_7),
            "--context",
            str(CONTEXT_8K),
            "--tp",
            str(TP_EP_8),
            "--ep",
            str(TP_EP_8),
            "--dcp",
            str(DCP_4),
            "--kv-dtype",
            "int4_per_token_head",
            "--json",
        ),
        cli_workload=advisor.WorkloadSpec(
            phase="verify",
            batch=BATCH_8,
            spec_tokens=SPEC_TOKENS_7,
            context=CONTEXT_8K,
            tp=TP_EP_8,
            ep=TP_EP_8,
            dcp=DCP_4,
            batch_explicit=True,
        ),
        saturation_hbm_fits=False,
        cli_kv_dtype="int4_per_token_head",
    ),
}

FLASH_PRESET_SLUGS: tuple[str, ...] = tuple(FLASH_SWEEP_EXPECTATIONS)


def _load_snapshot_text_config(preset_slug: str) -> Mapping[str, object]:
    """Return the HuggingFace `text_config` mapping from the locked snapshot."""
    snapshot = load_hf_snapshot(preset_slug)
    config_mapping = snapshot["config"]
    assert isinstance(config_mapping, dict)
    text_config = config_mapping["text_config"]
    assert isinstance(text_config, dict)
    return text_config


def _require_int(mapping: Mapping[str, object], key: str) -> int:
    """Read an integer scalar from a HuggingFace config mapping."""
    raw = mapping[key]
    assert isinstance(raw, int)
    assert not isinstance(raw, bool)
    return raw


def _expected_qsa_select_tokens(text_config: Mapping[str, object]) -> int:
    """Derive Query-Selected Sparse Attention selected token cap from snapshot."""
    index_budget = _require_int(text_config, "indexer_budget")
    compress_ratio = _require_int(text_config, "indexer_compress_ratio")
    # Align compressed-index budget to the next multiple of ratio minus 1 token.
    return (index_budget // compress_ratio + 1) * compress_ratio - 1


def _expected_lowrank_hc_total_params(text_config: Mapping[str, object]) -> int:
    """Derive unsharded low-rank HyperConnection parameter total from snapshot."""
    num_layers = _require_int(text_config, "num_hidden_layers")
    hidden_size = _require_int(text_config, "hidden_size")
    hc_streams = _require_int(text_config, "hc_count")
    hc_lowrank_dim = _require_int(text_config, "hc_lowrank")
    # 2 low-rank factors plus S*S*H stream mixer per boundary, plus 1 final mixer.
    per_sublayer_params = (
        2 * hc_streams * hidden_size * hc_lowrank_dim
        + hc_streams * hc_streams * hidden_size
    )
    final_mixer_params = 2 * hc_streams * hidden_size * hc_lowrank_dim
    return (
        num_layers * constants.SUBLAYER_BOUNDARIES_PER_LAYER * per_sublayer_params
        + final_mixer_params
    )


def _is_prime(candidate: int) -> bool:
    """Return True when `candidate` is prime."""
    smallest_prime = 2
    if candidate < smallest_prime:
        return False
    if candidate == smallest_prime:
        return True
    if candidate % smallest_prime == 0:
        return False
    return all(
        candidate % divisor
        for divisor in range(3, math.isqrt(candidate) + 1, smallest_prime)
    )


def _derive_ple_table_bytes(text_config: Mapping[str, object]) -> int:
    """Derive Per-Layer Embedding n-gram table bytes from HF snapshot config."""
    ple_layer_ids = text_config["ple_layer_ids"]
    assert isinstance(ple_layer_ids, list)
    ple_layer_count = len(ple_layer_ids)
    base_vocab = _require_int(text_config, "ngram_vocab_size_base")
    ngram_size = _require_int(text_config, "ngram_size")
    heads_per_ngram = _require_int(text_config, "heads_per_ngram")
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    divisor = _require_int(text_config, "make_ngram_vocab_size_divisible_by")
    ple_embed_dim = _require_int(text_config, "ple_embed_dim")
    shard_dim = ple_embed_dim // ngram_heads
    total_rows = 0
    candidate = base_vocab
    for _ in range(ple_layer_count):
        layer_sum = 0
        for _ in range(ngram_heads):
            while not _is_prime(candidate):
                candidate += 1
            layer_sum += candidate
            candidate += 1
        total_rows += math.ceil(layer_sum / divisor) * divisor
    # One INT8 byte per embedding element across rounded prime-vocab shards.
    return total_rows * shard_dim


def _hbm_diff_tolerance_gb() -> float:
    """Return difference bound for two `hbm_used_gb` values rounded to 3 decimals."""
    round_half_unit_gb = 0.5 * 10.0 ** (-verdict.ROUND_GB_DECIMALS)
    return 2.0 * round_half_unit_gb


def _assert_snapshot_geometry_matches_preset(
    preset: advisor.ModelProfile,
    text_config: Mapping[str, object],
) -> None:
    """Assert preset layer counts, widths, and MoE dims match HF `text_config`."""
    expected_num_layers = _require_int(text_config, "num_hidden_layers")
    layer_types = text_config.get("layer_types")
    if isinstance(layer_types, list):
        expected_num_linear_layers = sum(
            1 for layer_type in layer_types if layer_type == "linear_attention"
        )
        expected_num_attention_layers = sum(
            1 for layer_type in layer_types if layer_type == "full_attention"
        )
    else:
        expected_num_linear_layers = 0
        expected_num_attention_layers = expected_num_layers
    assert expected_num_linear_layers + expected_num_attention_layers == (
        expected_num_layers
    )
    assert preset.num_layers == expected_num_layers
    assert preset.num_linear_layers == expected_num_linear_layers
    assert preset.num_attention_layers == expected_num_attention_layers
    assert preset.hidden_size == _require_int(text_config, "hidden_size")
    expected_dense_intermediate = (
        _require_int(text_config, "dense_intermediate_size")
        if "dense_intermediate_size" in text_config
        else int(str(text_config.get("intermediate_size", 0)))
    )
    assert preset.intermediate_size == expected_dense_intermediate
    assert preset.num_attention_heads == _require_int(
        text_config, "num_attention_heads"
    )
    assert preset.num_kv_heads == _require_int(text_config, "num_key_value_heads")
    assert preset.head_dim == _require_int(text_config, "head_dim")
    expected_num_experts = (
        _require_int(text_config, "num_experts")
        if "num_experts" in text_config
        else _require_int(text_config, "n_routed_experts")
        if "n_routed_experts" in text_config
        else _require_int(text_config, "num_local_experts")
    )
    assert preset.num_experts == expected_num_experts
    assert preset.top_k == _require_int(text_config, "num_experts_per_tok")
    expected_moe_inter = (
        _require_int(text_config, "moe_intermediate_size")
        if "moe_intermediate_size" in text_config
        else _require_int(text_config, "intermediate_size")
    )
    assert preset.moe_intermediate_size == expected_moe_inter
    expected_shared_inter = (
        _require_int(text_config, "shared_expert_intermediate_size")
        if "shared_expert_intermediate_size" in text_config
        else _require_int(text_config, "shared_intermediate_size")
        if "shared_intermediate_size" in text_config
        else _require_int(text_config, "n_shared_experts") * expected_moe_inter
    )
    assert preset.shared_expert_intermediate_size == expected_shared_inter
    moe_layer_freq = text_config.get("moe_layer_freq")
    expected_num_moe_layers = (
        sum(1 for flag in moe_layer_freq if flag)
        if isinstance(moe_layer_freq, list)
        else expected_num_layers
    )
    assert preset.num_moe_layers == expected_num_moe_layers
    for field_name in ("q_lora_rank", "qk_rope_head_dim", "o_lora_rank", "o_groups"):
        if field_name in text_config:
            assert getattr(preset, field_name) == _require_int(text_config, field_name)


def _assert_snapshot_dtypes_match_preset(
    preset: advisor.ModelProfile,
    preset_slug: str,
    config_mapping: Mapping[str, object],
    text_config: Mapping[str, object],
    quant_config: Mapping[str, object],
) -> None:
    """Assert preset gate, quantization, and runtime dtypes match HF snapshot."""
    if "output_gate_type" in text_config:
        output_gate_text = (
            str(text_config.get("output_gate_type") or "").strip().lower()
        )
        expected_has_attn_gate = output_gate_text not in ("", "none", "null", "false")
    elif "attention_output_gate" in text_config:
        expected_has_attn_gate = bool(text_config["attention_output_gate"])
    else:
        expected_has_attn_gate = False
    assert preset.has_attn_output_gate is expected_has_attn_gate

    raw_model_dtype = (
        text_config.get("dtype")
        or config_mapping.get("dtype")
        or config_mapping["torch_dtype"]
    )
    expected_model_dtype = constants.canonical_kv_dtype(str(raw_model_dtype))
    quant_method = str(quant_config["quant_method"]).lower()
    skip_patterns = (
        quant_config.get("modules_to_not_convert")
        or quant_config.get("ignore")
        or quant_config.get("ignored_layers")
        or ()
    )
    assert isinstance(skip_patterns, (list, tuple))
    has_attention_skip = any(
        "self_attn" in str(pattern) or "q_proj" in str(pattern)
        for pattern in skip_patterns
    )
    base_weight_dtype = "fp8" if quant_method == "mxfp8" else quant_method
    expected_weight_dtype = (
        expected_model_dtype if has_attention_skip else base_weight_dtype
    )
    weight_block_size = quant_config["weight_block_size"]
    assert isinstance(weight_block_size, list)
    raw_block_k = int(weight_block_size[-1])
    expected_weight_block_k = 0 if has_attention_skip else raw_block_k
    moe_quant_algo = str(quant_config.get("moe_quant_algo") or "").strip().lower()
    raw_expert_dtype = str(
        quant_config.get("expert_dtype") or moe_quant_algo or base_weight_dtype
    ).lower()
    scale_fmt = str(quant_config.get("scale_fmt") or "").strip().lower()
    expected_expert_dtype = (
        "mxfp4"
        if raw_expert_dtype == "fp4"
        and scale_fmt == "ue8m0"
        and raw_block_k == constants.MXFP4_BLOCK_K
        else raw_expert_dtype
    )
    expected_expert_block_k = (
        _require_int(quant_config, "group_size")
        if expected_expert_dtype == "nvfp4"
        else (raw_block_k if has_attention_skip else None)
    )
    expected_act_dtype = (
        expected_model_dtype if has_attention_skip else expected_weight_dtype
    )
    expected_expert_act_dtype = (
        expected_expert_dtype
        if has_attention_skip
        and str(quant_config.get("activation_scheme", "")).lower() == "dynamic"
        else ""
    )
    expected_runtime_overrides = RUNTIME_DTYPE_OVERRIDES[preset_slug]
    expected_state_dtype = expected_runtime_overrides.get("state_dtype", "bf16")

    assert preset.weight_dtype == expected_weight_dtype
    assert preset.expert_dtype == expected_expert_dtype
    assert preset.act_dtype == expected_act_dtype
    assert preset.expert_act_dtype == expected_expert_act_dtype
    assert preset.kv_dtype == expected_runtime_overrides["kv_dtype"]
    assert preset.state_dtype == expected_state_dtype
    assert preset.weight_block_k == expected_weight_block_k
    assert preset.expert_weight_block_k == expected_expert_block_k
    assert models.default_serving_state_dtype(preset.model_type) == expected_state_dtype


@pytest.mark.parametrize("preset_slug", FLASH_PRESET_SLUGS)
def test_flash_snapshot_matches_preset_and_geometry(preset_slug: str) -> None:
    """Verify authentic HF snapshot, aliases, geometry, and dtypes match preset."""
    snapshot = load_hf_snapshot(preset_slug)
    config_mapping = snapshot["config"]
    assert isinstance(config_mapping, dict)
    text_config = config_mapping["text_config"]
    quant_config = config_mapping["quantization_config"]
    assert isinstance(text_config, dict)
    assert isinstance(quant_config, dict)

    resolved = models.model_profile_from_hf_config(config_mapping)
    preset = models.resolve_model_profile(preset_slug)
    assert resolved.name == preset_slug
    expected_aliases = (*FLASH_PRESET_ALIASES[preset_slug], str(snapshot["repo_id"]))
    for alias in expected_aliases:
        assert models.resolve_model_profile(alias).name == preset_slug

    ignored_fields = {"name", "dtype_source"}
    mismatches = [
        f"{profile_field.name}: resolved={getattr(resolved, profile_field.name)!r} "
        f"!= preset={getattr(preset, profile_field.name)!r}"
        for profile_field in dataclasses.fields(models.ModelProfile)
        if profile_field.name not in ignored_fields
        and getattr(resolved, profile_field.name) != getattr(preset, profile_field.name)
    ]
    assert mismatches == []

    _assert_snapshot_geometry_matches_preset(preset, text_config)
    _assert_snapshot_dtypes_match_preset(
        preset, preset_slug, config_mapping, text_config, quant_config
    )


@pytest.mark.parametrize("preset_slug", FLASH_PRESET_SLUGS)
def test_flash_sparse_attention_specs(preset_slug: str) -> None:
    """Verify sparse attention indexer geometry and compression match snapshot."""
    text_config = _load_snapshot_text_config(preset_slug)
    preset = models.resolve_model_profile(preset_slug)
    assert preset.sparse_attn is not None
    if preset.sparse_attn.kind == "qsa":
        assert preset.sparse_attn.select_tokens == _expected_qsa_select_tokens(
            text_config
        )
        assert preset.sparse_attn.index_heads == _require_int(
            text_config, "indexer_n_heads"
        )
        assert preset.sparse_attn.index_kv_heads == _require_int(
            text_config, "indexer_kv_heads"
        )
        assert preset.sparse_attn.index_dim == _require_int(
            text_config, "indexer_head_dim"
        )
        assert preset.sparse_attn.index_compress_ratio == _require_int(
            text_config, "indexer_compress_ratio"
        )
        assert preset.dcp_span == "kv_heads"
        return

    if preset.sparse_attn.kind == "msa":
        sparse_config = text_config["sparse_attention_config"]
        assert isinstance(sparse_config, dict)
        block_size = _require_int(sparse_config, "sparse_block_size")
        forced_blocks = _require_int(sparse_config, "sparse_init_block") + _require_int(
            sparse_config, "sparse_local_block"
        )
        topk_blocks = max(
            forced_blocks, _require_int(sparse_config, "sparse_topk_blocks")
        )
        assert preset.sparse_attn.window_tokens == 0
        assert preset.sparse_attn.select_tokens == topk_blocks * block_size
        assert preset.sparse_attn.index_heads == _require_int(
            sparse_config, "sparse_num_index_heads"
        )
        assert preset.sparse_attn.index_kv_heads == 1
        assert preset.sparse_attn.index_dim == _require_int(
            sparse_config, "sparse_index_dim"
        )
        assert preset.sparse_attn.index_compress_ratio == 1
        assert preset.dcp_span == "tp_group"
        return

    assert preset.sparse_attn.kind == "csa"
    assert preset.sparse_attn.select_tokens == _require_int(text_config, "index_topk")
    assert preset.sparse_attn.index_heads == _require_int(text_config, "index_n_heads")
    assert preset.sparse_attn.index_kv_heads == _require_int(
        text_config, "num_key_value_heads"
    )
    assert preset.sparse_attn.index_dim == _require_int(text_config, "index_head_dim")
    assert preset.sparse_attn.index_compress_ratio == 1
    assert preset.sparse_attn.window_tokens == _require_int(
        text_config, "sliding_window"
    )
    kv_source_layers = text_config["kv_source_layer_ids"]
    index_source_layers = text_config["index_source_layer_ids"]
    assert isinstance(kv_source_layers, list)
    assert isinstance(index_source_layers, list)
    assert len(preset.sparse_attn.kv_owners) == len(kv_source_layers)
    assert len(preset.sparse_attn.index_owners) == len(index_source_layers)
    assert preset.dcp_span == "kv_heads"


def test_deepseek_v41_ced_boundary_half_depth_and_unpatched_public_resolution() -> None:
    """Verify DeepSeek-V4.1 derives half-depth CED boundary via unpatched public API."""
    snapshot_config = load_hf_snapshot_config("deepseek-v4.1-flash")
    text_config = snapshot_config["text_config"]
    assert isinstance(text_config, dict)
    assert "ced_boundary" not in text_config
    num_layers = _require_int(text_config, "num_hidden_layers")
    expected_half_depth = num_layers // HALF_DEPTH_DIVISOR

    resolved = models.model_profile_from_hf_config(snapshot_config)
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    assert resolved.ced_boundary == expected_half_depth
    assert preset.ced_boundary == expected_half_depth
    assert advisor.resolve_model_profile(snapshot_config).ced_boundary == (
        expected_half_depth
    )

    alt_candidate_config = load_hf_snapshot_config("deepseek-v4.1-flash")
    alt_text = alt_candidate_config["text_config"]
    assert isinstance(alt_text, dict)
    alt_candidate_layer = expected_half_depth - HALF_DEPTH_DIVISOR
    alt_text["candidate_source_layer_id"] = alt_candidate_layer
    alt_profile = models.parse_hf_config_profile(
        alt_candidate_config, name="deepseek-v41-alt-candidate"
    )
    assert alt_profile.ced_boundary == expected_half_depth

    optout_config = load_hf_snapshot_config("deepseek-v4.1-flash")
    optout_text = optout_config["text_config"]
    assert isinstance(optout_text, dict)
    optout_text["ced_boundary"] = 0
    assert models.parse_hf_config_profile(optout_config).ced_boundary == 0

    explicit_config = load_hf_snapshot_config("deepseek-v4.1-flash")
    explicit_text = explicit_config["text_config"]
    assert isinstance(explicit_text, dict)
    explicit_boundary = 12
    explicit_text["ced_boundary"] = explicit_boundary
    assert (
        models.parse_hf_config_profile(explicit_config).ced_boundary
        == explicit_boundary
    )

    oob_config = load_hf_snapshot_config("deepseek-v4.1-flash")
    oob_text = oob_config["text_config"]
    assert isinstance(oob_text, dict)
    oob_text["ced_boundary"] = num_layers
    with pytest.raises(models.UnsupportedArchitectureError, match="ced_boundary"):
        models.parse_hf_config_profile(oob_config)


@pytest.mark.parametrize("preset_slug", FLASH_PRESET_SLUGS)
def test_flash_cli_and_regime_sweep_parity(
    preset_slug: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify deployment preset topologies, CLI JSON output, and sweep propagation."""
    expected = FLASH_SWEEP_EXPECTATIONS[preset_slug]
    deployment = models.DEPLOYMENT_PRESETS[preset_slug]
    assert (
        deployment.decode.tp,
        deployment.decode.ep,
        deployment.decode.dcp,
        deployment.decode.spec_tokens,
    ) == expected.decode_axes
    assert (
        deployment.prefill.tp,
        deployment.prefill.ep,
        deployment.prefill.dcp,
    ) == expected.prefill_axes
    assert deployment.saturation is not None
    assert (
        deployment.saturation.tp,
        deployment.saturation.dp,
        deployment.saturation.ep,
        deployment.saturation.dcp,
    ) == expected.saturation_axes

    sweep = advisor.advise_regimes(preset_slug, "tpu7x")
    assert sweep.saturation_parallelism is not None
    assert sweep.saturation_parallelism.dp == expected.saturation_dp
    assert sweep.prefill_parallelism is not None
    assert sweep.prefill_parallelism.pp == expected.prefill_pp
    assert (
        sweep.prefill_parallelism.host_table_hbm_overrides
        == expected.prefill_host_table_overrides
    )

    prefill_window = next(
        entry
        for entry in sweep.regimes
        if entry.label == f"Preset Prefill Window (W={expected.prefill_window})"
    )
    assert prefill_window.hbm_fits is True
    expected_layout_overrides = [
        [name, resident]
        for name, resident in sorted(expected.prefill_host_table_overrides)
    ]
    assert prefill_window.workload["host_table_hbm_overrides"] is None
    assert (
        prefill_window.workload["layout_host_table_hbm_overrides"]
        == expected_layout_overrides
    )
    roundtripped_prefill = specs.workload_spec_from_serialized(
        prefill_window.workload
    ).with_layout(deployment.prefill)
    assert (
        roundtripped_prefill.effective_host_table_hbm_overrides
        == expected.prefill_host_table_overrides
    )
    regime_labels = [entry.label for entry in sweep.regimes]
    assert len(regime_labels) == len(set(regime_labels))

    decode_medium = next(
        entry for entry in sweep.regimes if entry.label.startswith("Decode Med")
    )
    assert decode_medium.hbm_fits is True

    saturation_entry = next(
        entry for entry in sweep.regimes if entry.label.startswith("Decode Saturated")
    )
    assert saturation_entry.workload["batch"] == expected.saturation_batch
    assert saturation_entry.hbm_fits is expected.saturation_hbm_fits

    exit_code = advisor.main(list(expected.cli_args))
    assert exit_code == 0
    cli_payload = json.loads(capsys.readouterr().out)
    target_profile: str | models.ModelProfile = (
        models.resolve_model_profile(preset_slug, kv_dtype=expected.cli_kv_dtype)
        if expected.cli_kv_dtype is not None
        else preset_slug
    )
    api_report = advisor.advise(target_profile, expected.cli_workload, "tpu7x")
    assert cli_payload == json.loads(json.dumps(api_report.to_dict()))

    sweep_exit_code = advisor.main(["--model", preset_slug, "--regime-sweep", "--json"])
    assert sweep_exit_code == 0
    sweep_cli_payload = json.loads(capsys.readouterr().out)
    assert sweep_cli_payload == json.loads(json.dumps(sweep.to_dict()))


def test_qwen38_lowrank_hc_and_ple_host_table_specs() -> None:
    """Verify Qwen3.8-Flash-Next low-rank HC and PLE host-table specifications."""
    text_config = _load_snapshot_text_config("qwen3.8-flash-next")
    preset = models.resolve_model_profile("qwen3.8-flash-next")
    expected_hc_streams = _require_int(text_config, "hc_count")
    expected_hc_lowrank_dim = _require_int(text_config, "hc_lowrank")
    expected_hc_total_params = _expected_lowrank_hc_total_params(text_config)

    assert preset.hyper_connection is not None
    assert preset.hyper_connection.kind == "lowrank"
    assert preset.hyper_connection.num_streams == expected_hc_streams
    assert preset.hyper_connection.lowrank_dim == expected_hc_lowrank_dim
    assert preset.hyper_connection.has_final_mixer is True
    assert models.hyper_connection_total_params(preset) == expected_hc_total_params

    ple_layer_ids = text_config["ple_layer_ids"]
    assert isinstance(ple_layer_ids, list)
    # Convert 1-based HF ple_layer_ids to 0-based layer indices.
    expected_ple_layer_indices = tuple(
        sorted(int(layer_id) - 1 for layer_id in ple_layer_ids)
    )
    hidden_size = _require_int(text_config, "hidden_size")
    ple_embed_dim = _require_int(text_config, "ple_embed_dim")
    ple_conv_kernel_size = _require_int(text_config, "ple_conv_kernel_size")
    ngram_size = _require_int(text_config, "ngram_size")
    model_dtype_bytes = int(
        constants.DTYPE_BYTES[constants.canonical_kv_dtype(str(text_config["dtype"]))]
    )
    expected_ple_total_bytes = _derive_ple_table_bytes(text_config)
    # One INT8-quantized embedding vector (1 B/elem) per token per PLE layer.
    expected_ple_h2d_bytes = float(len(expected_ple_layer_indices) * ple_embed_dim)
    # Conv history (kernel - 1) * ngram_size vectors plus (ngram_size - 1) int32 IDs.
    expected_ple_state_bytes = len(expected_ple_layer_indices) * (
        (ple_conv_kernel_size - 1)
        * ngram_size
        * hidden_size
        * expected_hc_streams
        * model_dtype_bytes
        + (ngram_size - 1) * constants.INT32_BYTES
    )
    # Key proj (hc_streams * hidden_size -> ple_embed_dim) plus value proj back.
    expected_ple_dense_proj_params = (
        len(expected_ple_layer_indices)
        * (expected_hc_streams + 1)
        * hidden_size
        * ple_embed_dim
    )

    assert len(preset.host_tables) == 1
    ple_table = preset.host_tables[0]
    assert ple_table.name == "ple"
    assert ple_table.layers == expected_ple_layer_indices
    assert ple_table.hbm_resident is True
    assert ple_table.shard_axis == "tp"
    assert ple_table.replicated_projection is True
    assert ple_table.table_bytes_total == expected_ple_total_bytes
    assert ple_table.h2d_bytes_per_token == expected_ple_h2d_bytes
    assert ple_table.state_bytes_per_request == expected_ple_state_bytes
    assert ple_table.dense_proj_params == expected_ple_dense_proj_params


def test_qwen38_pp8_prefill_ple_offload_fits_hbm() -> None:
    """Verify PP8 prefill preset offloads PLE to CPU so per-rank HBM fits cleanly."""
    text_config = _load_snapshot_text_config("qwen3.8-flash-next")
    preset = models.resolve_model_profile("qwen3.8-flash-next")
    deployment = models.DEPLOYMENT_PRESETS["qwen3.8-flash-next"]
    assert deployment.prefill.tp == 1
    assert deployment.prefill.ep == 1

    base_prefill = advisor.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=8192,
        tp=deployment.prefill.tp,
        ep=deployment.prefill.ep,
        pp=deployment.prefill.pp,
    )
    resident_ple_workload = replace(
        base_prefill, host_table_hbm_overrides=(("ple", True),)
    )
    offload_ple_workload = replace(
        base_prefill,
        host_table_hbm_overrides=deployment.prefill.host_table_hbm_overrides,
    )

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    v6e_chip = advisor.resolve_chip_spec("v6e")

    resident_tpu7x_report = advisor.advise(preset, resident_ple_workload, tpu7x_chip)
    offload_tpu7x_report = advisor.advise(preset, offload_ple_workload, tpu7x_chip)
    expected_ple_gb = _derive_ple_table_bytes(text_config) / BYTES_PER_GB
    assert (
        resident_tpu7x_report.hbm_used_gb - offload_tpu7x_report.hbm_used_gb
    ) == pytest.approx(expected_ple_gb, abs=_hbm_diff_tolerance_gb())
    assert offload_tpu7x_report.hbm_fits is True
    assert offload_tpu7x_report.hbm_pool_overflow is False
    assert "fusion_break" in scope_by_name(offload_tpu7x_report, "whole_step").blockers
    assert (
        "fusion_break"
        not in scope_by_name(resident_tpu7x_report, "whole_step").blockers
    )

    resident_v6e_report = advisor.advise(preset, resident_ple_workload, v6e_chip)
    offload_v6e_report = advisor.advise(preset, offload_ple_workload, v6e_chip)
    assert resident_v6e_report.hbm_fits is False
    assert offload_v6e_report.hbm_fits is True


def _assert_qsa_dcp_kv_and_comm(
    preset: advisor.ModelProfile,
    tpu7x_chip: advisor.ChipSpec,
    base_workload: advisor.WorkloadSpec,
) -> None:
    """Assert DCP=4 shrinks HBM and adds derived gather-and-hop comm over DCP=1."""
    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    dcp1_report = advisor.advise(
        preset, replace(base_workload, dcp=1, context=CONTEXT_32K), tpu7x_chip
    )
    dcp4_report = advisor.advise(
        preset, replace(base_workload, dcp=DCP_4, context=CONTEXT_32K), tpu7x_chip
    )
    kv_bytes = constants.DTYPE_BYTES[preset.kv_dtype.lower()]
    kvh_local = vmem.wide_dcp_kv_heads_per_rank(
        preset.num_kv_heads, TP_EP_8, DCP_4, preset.dcp_span
    )
    kv_and_idx_bytes_per_tok = (
        2 * kvh_local * preset.head_dim * kv_bytes
        + (sparse_attn.index_kv_heads * sparse_attn.index_dim * constants.FP32_BYTES)
        / sparse_attn.index_compress_ratio
    )
    expected_hbm_delta_gb = (
        preset.num_attention_layers
        * BATCH_8
        * CONTEXT_32K
        * kv_and_idx_bytes_per_tok
        * (1.0 - 1.0 / DCP_4)
        / BYTES_PER_GB
    )
    assert (dcp1_report.hbm_used_gb - dcp4_report.hbm_used_gb) == pytest.approx(
        expected_hbm_delta_gb, abs=_hbm_diff_tolerance_gb()
    )
    dcp1_comm_us = scope_by_name(dcp1_report, "per_op").comm_us
    dcp4_comm_us = scope_by_name(dcp4_report, "per_op").comm_us

    nh_local = math.ceil(preset.num_attention_heads / TP_EP_8)
    bytes_per_head_tok = float(constants.BF16_BYTES) * preset.head_dim + float(
        constants.FP32_BYTES
    ) * (preset.head_dim + constants.LSE_SCALARS_PER_HEAD)
    dcp_wire_bytes = (
        preset.num_attention_layers
        * (DCP_4 - 1)
        * BATCH_8
        * nh_local
        * bytes_per_head_tok
    )
    dcp_hops = round(math.log2(DCP_4))
    dcp_step_hops = (
        preset.num_attention_layers
        * constants.DCP_COLLECTIVES_PER_ATTN_LAYER
        * dcp_hops
    )
    # Non-DSA DCP gather sends Q/O/LSE bytes over egress ICI across log2(DCP) hops.
    expected_dcp_comm_delta_us = (
        dcp_wire_bytes / tpu7x_chip.ici_egress_bw_bytes_per_s
        + dcp_step_hops * tpu7x_chip.collective_latency_s
    ) * verdict.MICROSECONDS_PER_SECOND
    assert (dcp4_comm_us - dcp1_comm_us) == pytest.approx(
        expected_dcp_comm_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )


def _assert_qsa_dcp_indexer_extra_hops(
    preset: advisor.ModelProfile,
    tpu7x_chip: advisor.ChipSpec,
    base_workload: advisor.WorkloadSpec,
) -> None:
    """Assert fused scopes add radix-pass DCP indexer hops while per_op adds zero."""
    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    dcp4_workload = replace(base_workload, dcp=DCP_4, context=CONTEXT_32K)
    no_gather_preset = models.finalize_model_profile(
        replace(
            preset,
            sparse_attn=replace(sparse_attn, select_tokens=CONTEXT_32K),
        )
    )
    chip_lat_lo = replace(
        tpu7x_chip,
        collective_latency_s=LAT_LO_US / verdict.MICROSECONDS_PER_SECOND,
        collective_latency_us_bracket=(LAT_LO_US, LAT_LO_US),
    )
    chip_lat_hi = replace(
        tpu7x_chip,
        collective_latency_s=LAT_HI_US / verdict.MICROSECONDS_PER_SECOND,
        collective_latency_us_bracket=(LAT_HI_US, LAT_HI_US),
    )
    ws_gather_slope = (
        scope_by_name(
            advisor.advise(preset, dcp4_workload, chip_lat_hi), "whole_step"
        ).step_achievable_us
        - scope_by_name(
            advisor.advise(preset, dcp4_workload, chip_lat_lo), "whole_step"
        ).step_achievable_us
    )
    ws_no_gather_slope = (
        scope_by_name(
            advisor.advise(no_gather_preset, dcp4_workload, chip_lat_hi),
            "whole_step",
        ).step_achievable_us
        - scope_by_name(
            advisor.advise(no_gather_preset, dcp4_workload, chip_lat_lo),
            "whole_step",
        ).step_achievable_us
    )
    dcp_hops = round(math.log2(DCP_4))
    expected_extra_hops = (
        (constants.INDEXER_RADIX_PASSES - 1) * preset.num_attention_layers * dcp_hops
    )
    expected_hop_slope_us = (
        expected_extra_hops * (LAT_HI_US - LAT_LO_US) / dcp4_workload.efficiency.eta_ici
    )
    assert (ws_gather_slope - ws_no_gather_slope) == pytest.approx(
        expected_hop_slope_us, abs=LAT_SLOPE_TOL_FACTOR * ROUND_HALF_UNIT_US
    )
    per_op_gather_slope = (
        scope_by_name(
            advisor.advise(preset, dcp4_workload, chip_lat_hi), "per_op"
        ).step_achievable_us
        - scope_by_name(
            advisor.advise(preset, dcp4_workload, chip_lat_lo), "per_op"
        ).step_achievable_us
    )
    per_op_no_gather_slope = (
        scope_by_name(
            advisor.advise(no_gather_preset, dcp4_workload, chip_lat_hi), "per_op"
        ).step_achievable_us
        - scope_by_name(
            advisor.advise(no_gather_preset, dcp4_workload, chip_lat_lo), "per_op"
        ).step_achievable_us
    )
    assert (per_op_gather_slope - per_op_no_gather_slope) == pytest.approx(
        0.0, abs=LAT_SLOPE_TOL_FACTOR * ROUND_HALF_UNIT_US
    )


def _assert_qsa_legacy_vpu_ops(
    preset: advisor.ModelProfile,
    tpu7x_chip: advisor.ChipSpec,
    base_workload: advisor.WorkloadSpec,
) -> None:
    """Assert QSA sparse VPU ops match closed-form legacy-DSA vector constants."""
    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    vpu_chip = replace(
        tpu7x_chip,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
        bf16_flops_per_s=UNBOUNDED_RATE,
        fp8_flops_per_s=UNBOUNDED_RATE,
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
        collective_latency_s=0.0,
        collective_latency_us_bracket=(0.0, 0.0),
    )
    wl_dcp4 = replace(base_workload, dcp=DCP_4, context=CONTEXT_32K)
    mesh = vmem.resolve_effective_mesh(wl_dcp4, vpu_chip)
    divisor = float(mesh.eff_kv_split)
    local_attn = preset.num_attention_layers
    nh_local = math.ceil(preset.num_attention_heads / mesh.eff_tp)
    kvh_local = vmem.wide_dcp_kv_heads_per_rank(
        preset.num_kv_heads, mesh.eff_tp, mesh.eff_dcp, preset.dcp_span
    )
    scanned_local = (
        local_attn * (CONTEXT_32K / sparse_attn.index_compress_ratio) / divisor
    )
    radix_ops = (
        constants.INDEXER_RADIX_PASSES
        * constants.INDEXER_RADIX_PASS_VEC_OPS
        * float(BATCH_8)
        * scanned_local
    )
    expected_pre_extra = (
        constants.INDEXER_HEAD_REDUCE_VEC_OPS * sparse_attn.index_heads
        + constants.INDEXER_SCALE_VEC_OPS
    ) * float(BATCH_8) * scanned_local + radix_ops
    sel_pad = (
        math.ceil((sparse_attn.select_tokens / divisor) / constants.ATTN_TILE_TOKENS)
        * constants.ATTN_TILE_TOKENS
    )
    elem_pad = (
        math.ceil((2 * kvh_local * preset.head_dim) / constants.ATTN_TILE_TOKENS)
        * constants.ATTN_TILE_TOKENS
    )
    unpack_ops = (
        local_attn * BATCH_8 * constants.DSA_UNPACK_MASK_VEC_OPS * sel_pad * elem_pad
    )
    heads_with_dcp = nh_local * mesh.eff_dcp
    expected_dsa_ops = unpack_ops + float(local_attn * BATCH_8) * (
        constants.DSA_SOFTMAX_VEC_OPS * heads_with_dcp * sel_pad
        + constants.DSA_OUTPUT_RESCALE_VEC_OPS * heads_with_dcp * preset.head_dim
        + constants.DCP_LSE_MERGE_VEC_OPS * mesh.eff_dcp * nh_local * preset.head_dim
    )
    dense_no_qsa = models.finalize_model_profile(
        replace(
            preset,
            sparse_attn=None,
            layer_families=tuple(
                family
                for family in preset.layer_families
                if family not in ("qsa", "msa")
            ),
        )
    )
    qsa_per_op = scope_by_name(
        advisor.evaluate_scopes(preset, wl_dcp4, vpu_chip), "per_op"
    )
    dense_per_op = scope_by_name(
        advisor.evaluate_scopes(dense_no_qsa, wl_dcp4, vpu_chip), "per_op"
    )
    expected_vpu_delta_us = (
        (expected_pre_extra + expected_dsa_ops)
        / vpu_chip.vector_f32_ops_per_s
        * verdict.MICROSECONDS_PER_SECOND
    )
    assert (qsa_per_op.compute_us - dense_per_op.compute_us) == pytest.approx(
        expected_vpu_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )


def _assert_sparse_saturation_slopes(
    preset: advisor.ModelProfile,
    *,
    indexer_width: float,
) -> None:
    """Assert analytical sparse pre/post-saturation slope ratio and dense control."""
    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    select_tokens = sparse_attn.select_tokens
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    fast_io_chip = replace(
        tpu7x_chip,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
        vector_f32_ops_per_s=UNBOUNDED_RATE,
    )
    saturation_base_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        tp=TP_EP_8,
        ep=TP_EP_8,
        dispatch_regime="zero_floor",
        op_overhead_us=0.0,
    )

    def _per_op_compute_us(profile: advisor.ModelProfile, context_len: int) -> float:
        """Evaluate per_op attention-dominated compute latency at context_len."""
        return scope_by_name(
            advisor.advise(
                profile,
                replace(saturation_base_workload, context=context_len),
                fast_io_chip,
            ),
            "per_op",
        ).compute_us

    compute_at_context_1 = _per_op_compute_us(preset, 1)
    compute_at_saturation = _per_op_compute_us(preset, select_tokens)
    compute_at_32k = _per_op_compute_us(preset, CONTEXT_32K)
    compute_at_128k = _per_op_compute_us(preset, CONTEXT_128K)
    pre_saturation_slope = (compute_at_saturation - compute_at_context_1) / (
        select_tokens - 1
    )
    post_saturation_slope = (compute_at_32k - compute_at_saturation) / (
        CONTEXT_32K - select_tokens
    )
    high_context_slope = (compute_at_128k - compute_at_32k) / (
        CONTEXT_128K - CONTEXT_32K
    )
    # Two 2-decimal rounded us readings differ by at most 2 * ROUND_HALF_UNIT_US.
    diff_compute_tol_us = 2.0 * ROUND_HALF_UNIT_US
    pre_slope_error = diff_compute_tol_us / (select_tokens - 1)
    post_slope_error = diff_compute_tol_us / (CONTEXT_32K - select_tokens)
    high_slope_error = diff_compute_tol_us / (CONTEXT_128K - CONTEXT_32K)
    attention_width = 2.0 * (preset.num_attention_heads / TP_EP_8) * preset.head_dim
    indexer_peak_flops = tpu7x_chip.peak_flops(preset.weight_dtype, preset.act_dtype)
    attn_is_bf16 = (
        preset.act_dtype.lower() not in constants.FP8_DTYPES
        or preset.kv_dtype.lower() not in constants.FP8_DTYPES
    )
    attn_peak_flops = (
        tpu7x_chip.bf16_flops_per_s if attn_is_bf16 else indexer_peak_flops
    )
    pre_rate = attention_width / attn_peak_flops + indexer_width / indexer_peak_flops
    post_rate = indexer_width / indexer_peak_flops
    expected_pre_slope = (
        2.0 * BATCH_8 * preset.num_attention_layers * pre_rate
    ) * verdict.MICROSECONDS_PER_SECOND
    expected_post_slope = (
        2.0 * BATCH_8 * preset.num_attention_layers * post_rate
    ) * verdict.MICROSECONDS_PER_SECOND
    assert pre_saturation_slope == pytest.approx(
        expected_pre_slope, abs=pre_slope_error
    )
    assert post_saturation_slope == pytest.approx(
        expected_post_slope, abs=post_slope_error
    )
    assert post_saturation_slope == pytest.approx(
        high_context_slope, abs=post_slope_error + high_slope_error
    )
    # Pre-saturation pays attention dot + indexer; post-saturation drops attention.
    expected_slope_ratio = post_rate / pre_rate
    # Propagate numerator bounds: |(post - post*) - r*(pre - pre*)| / pre.
    slope_ratio_tolerance = (
        post_slope_error + expected_slope_ratio * pre_slope_error
    ) / pre_saturation_slope
    assert (post_saturation_slope / pre_saturation_slope) == pytest.approx(
        expected_slope_ratio, abs=slope_ratio_tolerance
    )

    sparse_kind = sparse_attn.kind
    profile_without_sparse = models.finalize_model_profile(
        replace(preset, sparse_attn=None, layer_families=())
    )
    assert "gqa" in profile_without_sparse.layer_families
    assert sparse_kind not in profile_without_sparse.layer_families
    dense_compute_at_context_1 = _per_op_compute_us(profile_without_sparse, 1)
    dense_compute_at_saturation = _per_op_compute_us(
        profile_without_sparse, select_tokens
    )
    dense_compute_at_32k = _per_op_compute_us(profile_without_sparse, CONTEXT_32K)
    dense_pre_saturation_slope = (
        dense_compute_at_saturation - dense_compute_at_context_1
    ) / (select_tokens - 1)
    dense_post_saturation_slope = (
        dense_compute_at_32k - dense_compute_at_saturation
    ) / (CONTEXT_32K - select_tokens)
    dense_ratio_tolerance = (
        post_slope_error + 1.0 * pre_slope_error
    ) / dense_pre_saturation_slope
    assert (dense_post_saturation_slope / dense_pre_saturation_slope) == pytest.approx(
        1.0, abs=dense_ratio_tolerance
    )


def test_qwen38_qsa_attention_saturation_and_dcp() -> None:
    """Verify QSA sparse saturation slope, negative control, and DCP KV sharding."""
    text_config = _load_snapshot_text_config("qwen3.8-flash-next")
    qsa_select_tokens = _expected_qsa_select_tokens(text_config)
    preset = models.resolve_model_profile("qwen3.8-flash-next")
    assert "qsa" in preset.layer_families
    assert "dsa" not in preset.layer_families
    assert preset.sparse_attn is not None
    assert preset.sparse_attn.select_tokens == qsa_select_tokens

    indexer_width = (
        preset.sparse_attn.index_heads
        * preset.sparse_attn.index_dim
        / preset.sparse_attn.index_compress_ratio
    )
    _assert_sparse_saturation_slopes(preset, indexer_width=indexer_width)

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    base_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        tp=TP_EP_8,
        ep=TP_EP_8,
        dispatch_regime="zero_floor",
        op_overhead_us=0.0,
    )
    _assert_qsa_dcp_kv_and_comm(preset, tpu7x_chip, base_workload)
    _assert_qsa_dcp_indexer_extra_hops(preset, tpu7x_chip, base_workload)
    _assert_qsa_legacy_vpu_ops(preset, tpu7x_chip, base_workload)


def test_qwen38_lowrank_hc_and_decode_ple_residency() -> None:
    """Verify low-rank HC params/VMEM and decode PLE HBM residency vs offload."""
    text_config = _load_snapshot_text_config("qwen3.8-flash-next")
    expected_hc_total_params = _expected_lowrank_hc_total_params(text_config)
    expected_ple_total_bytes = _derive_ple_table_bytes(text_config)
    preset = models.resolve_model_profile("qwen3.8-flash-next")
    profile_without_hc = models.finalize_model_profile(
        replace(preset, layer_families=(), hyper_connection=None, residual_streams=1)
    )
    assert (
        roofline.compute_decoder_param_count(preset)
        - roofline.compute_decoder_param_count(profile_without_hc)
        == expected_hc_total_params
    )

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    resident_ple_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        context=CONTEXT_4K,
        tp=TP_EP_8,
        ep=TP_EP_8,
        dcp=DCP_4,
    )
    hyper_connection = preset.hyper_connection
    assert hyper_connection is not None
    expected_hc_residual_delta = (
        STREAM_BUFFER_COUNT * (hyper_connection.num_streams - 1) * preset.hidden_size
        + LOWRANK_SCRATCH_COUNT * hyper_connection.lowrank_dim * constants.BF16_BYTES
    )
    actual_hc_residual_delta = (
        vmem.compute_per_token_vmem_bytes(preset, resident_ple_workload)[
            "residual_buffer_bytes"
        ]
        - vmem.compute_per_token_vmem_bytes(profile_without_hc, resident_ple_workload)[
            "residual_buffer_bytes"
        ]
    )
    assert actual_hc_residual_delta == expected_hc_residual_delta

    offload_ple_workload = replace(
        resident_ple_workload, host_table_hbm_overrides=(("ple", False),)
    )
    resident_ple_report = advisor.advise(preset, resident_ple_workload, tpu7x_chip)
    offload_ple_report = advisor.advise(preset, offload_ple_workload, tpu7x_chip)

    resident_whole_step = scope_by_name(resident_ple_report, "whole_step")
    offload_whole_step = scope_by_name(offload_ple_report, "whole_step")
    assert resident_whole_step.feasible is True
    assert "fusion_break" not in resident_whole_step.blockers
    assert offload_whole_step.feasible is False
    assert "fusion_break" in offload_whole_step.blockers

    # One interior PLE break splits the layer stack into len(layers) + 1 groups.
    expected_layer_groups = len(preset.host_tables[0].layers) + 1
    assert (
        scope_by_name(offload_ple_report, "layer_group").ops_per_step
        == expected_layer_groups
    )
    assert vmem.active_layer_groups(preset, offload_ple_workload) == (
        (1, preset.num_layers - 1),
        True,
    )

    expected_tp8_ple_gb = expected_ple_total_bytes / (TP_EP_8 * BYTES_PER_GB)
    assert (
        resident_ple_report.hbm_used_gb - offload_ple_report.hbm_used_gb
    ) == pytest.approx(expected_tp8_ple_gb, abs=_hbm_diff_tolerance_gb())


def test_qwen38_fp32_gdn_state_and_core_readiness() -> None:
    """Verify FP32 GDN state and QSA/HC separate physics winner from core limits."""
    preset = models.resolve_model_profile("qwen3.8-flash-next")
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    low_batch_workload = advisor.WorkloadSpec(
        phase="verify",
        batch=BATCH_8,
        spec_tokens=SPEC_TOKENS_3,
        context=CONTEXT_4K,
        tp=TP_EP_8,
        ep=TP_EP_8,
        dcp=DCP_4,
    )
    low_batch_report = advisor.advise(preset, low_batch_workload, tpu7x_chip)
    low_batch_whole_step = scope_by_name(low_batch_report, "whole_step")
    low_batch_per_op = scope_by_name(low_batch_report, "per_op")
    assert low_batch_report.hbm_fits is True
    assert low_batch_report.recommended_scope == "whole_step"
    assert low_batch_report.core_support == "outside_core_limits"
    assert low_batch_report.core_ready is False
    assert low_batch_report.core_ready_scope == "per_op"
    assert "family_not_in_core" in low_batch_report.core_blockers
    assert "kv_or_state_dtype_not_in_core" in low_batch_report.core_blockers
    assert low_batch_whole_step.num_vmem_splits == 1

    active_tokens_low = BATCH_8 * (1 + SPEC_TOKENS_3)
    streams = vmem.effective_residual_streams(preset)
    expected_ws_act_mb = (
        WHOLE_STEP_RESIDUAL_PASSES
        * active_tokens_low
        * preset.hidden_size
        * constants.BF16_BYTES
        * streams
        / BYTES_PER_MB
    )
    assert low_batch_whole_step.act_hbm_mb == pytest.approx(
        expected_ws_act_mb, abs=ROUND_HALF_UNIT_ACT_MB
    )
    expected_hbm_delta_us = (
        (low_batch_per_op.act_hbm_mb - low_batch_whole_step.act_hbm_mb)
        * BYTES_PER_MB
        / tpu7x_chip.hbm_bw_bytes_per_s
        * verdict.MICROSECONDS_PER_SECOND
    )
    assert (low_batch_per_op.hbm_us - low_batch_whole_step.hbm_us) == pytest.approx(
        expected_hbm_delta_us, abs=BOUND_SUM_TOL_FACTOR * ROUND_HALF_UNIT_US
    )
    assert low_batch_per_op.step_bound_us == pytest.approx(
        max(low_batch_per_op.hbm_us, low_batch_per_op.chain_us)
        + low_batch_per_op.comm_us,
        abs=BOUND_SUM_TOL_FACTOR * ROUND_HALF_UNIT_US,
    )
    assert low_batch_whole_step.step_bound_us == pytest.approx(
        max(
            low_batch_whole_step.hbm_us,
            low_batch_whole_step.chain_us + low_batch_whole_step.comm_us,
        ),
        abs=BOUND_SUM_TOL_FACTOR * ROUND_HALF_UNIT_US,
    )

    tokens_per_req = 1 + SPEC_TOKENS_3
    per_call_reqs = MAX_ROWS_64 // tokens_per_req
    expected_calls = BATCH_64 // per_call_reqs
    one_call_whole_step = scope_by_name(
        advisor.advise(
            preset,
            replace(
                low_batch_workload,
                batch=per_call_reqs,
                max_rows_per_call=MAX_ROWS_64,
            ),
            tpu7x_chip,
        ),
        "whole_step",
    )
    split_batch_workload = replace(
        low_batch_workload,
        batch=BATCH_64,
        max_rows_per_call=MAX_ROWS_64,
    )
    split_batch_report = advisor.advise(preset, split_batch_workload, tpu7x_chip)
    split_batch_whole_step = scope_by_name(split_batch_report, "whole_step")
    assert split_batch_whole_step.max_vmem_tokens == MAX_ROWS_64
    assert split_batch_whole_step.num_vmem_splits == expected_calls
    assert (
        split_batch_whole_step.ops_per_step
        == expected_calls * one_call_whole_step.ops_per_step
    )
    assert split_batch_whole_step.step_weight_gb == pytest.approx(
        expected_calls * one_call_whole_step.step_weight_gb,
        abs=expected_calls * ROUND_HALF_UNIT_WEIGHT_GB,
    )
    assert split_batch_whole_step.step_achievable_us == pytest.approx(
        expected_calls * one_call_whole_step.step_achievable_us,
        abs=expected_calls * ROUND_HALF_UNIT_US,
    )
    assert split_batch_report.recommended_scope == "single_layer"


def test_advise_regimes_qwen38_preserves_explicit_ple_hbm_override() -> None:
    """Verify explicit PLE HBM residency override survives prefill preset routing."""
    sweep = advisor.advise_regimes(
        "qwen3.8-flash-next",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(
                host_table_hbm_overrides=(("ple", True),)
            )
        ),
    )
    assert sweep.prefill_parallelism is not None
    assert sweep.prefill_parallelism.host_table_hbm_overrides == (("ple", True),)
    prefill_entries = [
        entry for entry in sweep.regimes if entry.workload.get("phase") == "prefill"
    ]
    assert prefill_entries
    for entry in prefill_entries:
        assert entry.workload["host_table_hbm_overrides"] == [["ple", True]]
        assert specs.workload_spec_from_serialized(
            entry.workload
        ).effective_host_table_hbm_overrides == (("ple", True),)


def test_qwen38_flash_preset_block_k_identity_and_pp8_groups() -> None:
    """Verify Qwen3.8 expert block-k split, identity act override, and PP=8 groups."""
    preset = models.resolve_model_profile("qwen3.8-flash-next")
    parsed = models.parse_hf_config_profile(
        load_hf_snapshot_config("qwen3.8-flash-next")
    )
    assert preset.weight_block_k == 0
    assert preset.expert_weight_block_k == EXPERT_BLOCK_K_128
    assert parsed.weight_block_k == 0
    assert parsed.expert_weight_block_k == EXPERT_BLOCK_K_128

    identity_profile = models.resolve_model_profile(
        "qwen3.8-flash-next", act_dtype="bf16"
    )
    assert identity_profile.expert_act_dtype == "fp8"
    assert identity_profile == preset

    prefill_wl = build_preset_workload(
        "qwen3.8-flash-next", "prefill", isl=PREFILL_WINDOW_8K
    )
    assert prefill_wl.pp == PREFILL_PP_8
    # Derive PP=8 stage cuts via divmod and split on in-stage host-table breaks.
    base_layers, extra_layers = divmod(preset.num_layers, prefill_wl.pp)
    stage_sizes = [
        base_layers + (1 if idx < extra_layers else 0) for idx in range(prefill_wl.pp)
    ]
    stage_cuts: list[int] = []
    running_layer = 0
    for stage_size in stage_sizes[:-1]:
        running_layer += stage_size
        stage_cuts.append(running_layer)
    host_breaks = {
        layer_idx
        for table in preset.host_tables
        for layer_idx in table.layers
        if 0 < layer_idx < preset.num_layers
    }
    boundaries = [0, *sorted(set(stage_cuts) | host_breaks), preset.num_layers]
    expected_groups = tuple(end - start for start, end in pairwise(boundaries))
    stage_starts = [0, *stage_cuts]
    stage_ends = [*stage_cuts, preset.num_layers]
    expected_peak_stage_groups = max(
        1 + sum(1 for brk in host_breaks if s_start < brk < s_end)
        for s_start, s_end in zip(stage_starts, stage_ends, strict=True)
    )
    groups, is_break = vmem.active_layer_groups(preset, prefill_wl)
    assert groups == expected_groups
    assert is_break is True

    preset_report = advisor.advise(preset, prefill_wl, "tpu7x")
    identity_report = advisor.advise(identity_profile, prefill_wl, "tpu7x")
    assert json.dumps(identity_report.to_dict()) == json.dumps(preset_report.to_dict())

    decode_wl = build_preset_workload("qwen3.8-flash-next", "decode")
    decode_preset_json = json.dumps(
        advisor.advise(preset, decode_wl, "tpu7x").to_dict()
    )
    decode_identity_json = json.dumps(
        advisor.advise(identity_profile, decode_wl, "tpu7x").to_dict()
    )
    assert decode_identity_json == decode_preset_json

    layer_group = scope_by_name(preset_report, "layer_group")
    assert layer_group.feasible is True
    assert layer_group.ops_per_step == expected_peak_stage_groups


def _dsv41_snapshot_indexer_layer_count() -> int:
    """Derive unique CSA indexer user layer count from locked HF config."""
    text_cfg = specs.as_mapping(
        load_hf_snapshot_config("deepseek-v4.1-flash")["text_config"]
    )
    assert text_cfg is not None
    num_layers = specs.scalar_int(text_cfg["num_hidden_layers"], "num_hidden_layers")
    ratios = specs.int_tuple(text_cfg["compress_ratios"], "compress_ratios")[
        :num_layers
    ]
    sources = sorted(
        {
            idx
            for idx in specs.int_tuple(
                text_cfg["index_source_layer_ids"], "index_source_layer_ids"
            )
            if 0 <= idx < num_layers
        }
    )
    users = {
        layer_idx
        for pos, src in enumerate(sources)
        for layer_idx in range(
            src, sources[pos + 1] if pos + 1 < len(sources) else num_layers
        )
        if ratios[layer_idx] > 0
    }
    return len(users)


def _assert_dsv41_strategy_a_and_ced_engram_bounds(
    preset: advisor.ModelProfile,
    tpu7x_chip: advisor.ChipSpec,
) -> None:
    """Assert Strategy-A prefill subchannel cap and 1.0x CED Engram proj FLOPs."""
    prefill_full = advisor.WorkloadSpec(
        phase="prefill",
        batch=DP_8,
        isl=PREFILL_WINDOW_1K,
        osl=constants.DEFAULT_PREFILL_OSL,
        chunk_size=PREFILL_WINDOW_1K,
        tp=1,
        dp=DP_8,
        ep=EP_8,
        execution="full",
        dispatch_regime="zero_floor",
        op_overhead_us=0.0,
    )
    prefill_ced = replace(prefill_full, execution="ced")
    vpu_chip = make_chip(
        "vpu",
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
        pcie_h2d_bw_bytes_per_s=UNBOUNDED_RATE,
        collective_latency_s=0.0,
        collective_latency_us_bracket=(0.0, 0.0),
    )
    no_dense_block_profile = models.finalize_model_profile(
        replace(preset, weight_block_k=0, expert_weight_block_k=BLOCK_K_32)
    )
    sub_delta_us = (
        scope_by_name(
            advisor.advise(preset, prefill_full, vpu_chip), "per_op"
        ).compute_us
        - scope_by_name(
            advisor.advise(no_dense_block_profile, prefill_full, vpu_chip), "per_op"
        ).compute_us
    )
    attn_params = roofline.compute_attention_params(preset, 1, 1)[3]
    shared_params = 3 * preset.hidden_size * preset.shared_expert_intermediate_size
    idx_query_params = (
        preset.sparse_attn.index_heads
        * preset.sparse_attn.index_dim
        * preset.q_lora_rank
        if preset.sparse_attn is not None
        else 0
    )
    base_dense_elems = float(
        preset.num_attention_layers * attn_params
        + _dsv41_snapshot_indexer_layer_count() * idx_query_params
        + preset.num_moe_layers * shared_params
    )
    expected_strat_a_us = (
        base_dense_elems
        / (constants.VECTOR_MAX_ELEMENTS_PER_WORD * vpu_chip.vector_f32_ops_per_s)
        * verdict.MICROSECONDS_PER_SECOND
    )
    assert sub_delta_us == pytest.approx(
        expected_strat_a_us, abs=2.0 * ROUND_HALF_UNIT_US
    )

    mxu_chip = make_chip(
        "mxu",
        pcie_h2d_bw_bytes_per_s=UNBOUNDED_RATE,
        collective_latency_s=0.0,
        collective_latency_us_bracket=(0.0, 0.0),
    )
    no_engram_profile = models.finalize_model_profile(replace(preset, host_tables=()))
    engram_proj_params = sum(table.dense_proj_params for table in preset.host_tables)
    expected_engram_proj_us = (
        2.0
        * PREFILL_WINDOW_1K
        * engram_proj_params
        / mxu_chip.peak_flops(preset.weight_dtype, preset.act_dtype)
        * verdict.MICROSECONDS_PER_SECOND
    )
    for exec_wl in (prefill_full, prefill_ced):
        proj_delta_us = (
            scope_by_name(
                advisor.advise(preset, exec_wl, mxu_chip), "per_op"
            ).compute_us
            - scope_by_name(
                advisor.advise(no_engram_profile, exec_wl, mxu_chip), "per_op"
            ).compute_us
        )
        assert proj_delta_us == pytest.approx(
            expected_engram_proj_us, abs=2.0 * ROUND_HALF_UNIT_US
        )
    assert tpu7x_chip.name == "tpu7x"


def _assert_dsv41_csa_legacy_vpu_ops(
    preset: advisor.ModelProfile,
    tpu7x_chip: advisor.ChipSpec,
) -> None:
    """Assert CSA sparse VPU ops match closed-form legacy-DSA vector constants."""
    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    vpu_chip = make_chip(
        "vpu",
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
        pcie_h2d_bw_bytes_per_s=UNBOUNDED_RATE,
        collective_latency_s=0.0,
        collective_latency_us_bracket=(0.0, 0.0),
    )
    decode_wl = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        context=CONTEXT_32K,
        tp=1,
        dp=DP_8,
        ep=EP_8,
        dispatch_regime="zero_floor",
        op_overhead_us=0.0,
    )
    csa_no_sub = models.finalize_model_profile(
        replace(preset, weight_block_k=0, expert_weight_block_k=0)
    )
    dense_no_csa = models.finalize_model_profile(
        replace(csa_no_sub, sparse_attn=None, layer_families=())
    )
    scanned_local = sum(
        len(owner.users)
        * (
            min(CONTEXT_32K / owner.record_tokens, float(owner.max_scan_records))
            if owner.max_scan_records is not None
            else (CONTEXT_32K / owner.record_tokens)
        )
        for owner in sparse_attn.index_owners
    )
    radix_ops = (
        constants.INDEXER_RADIX_PASSES
        * constants.INDEXER_RADIX_PASS_VEC_OPS
        * scanned_local
    )
    pre_extra_ops = (
        constants.INDEXER_HEAD_REDUCE_VEC_OPS * sparse_attn.index_heads
        + constants.INDEXER_SCALE_VEC_OPS
    ) * scanned_local + radix_ops
    kv_attended = min(
        float(CONTEXT_32K - sparse_attn.window_tokens),
        float(sparse_attn.select_tokens),
    )
    elem_pad = (
        math.ceil(preset.head_dim / constants.ATTN_TILE_TOKENS)
        * constants.ATTN_TILE_TOKENS
    )
    unpack_ops = sum(
        len(owner.users)
        * constants.DSA_UNPACK_MASK_VEC_OPS
        * (
            math.ceil((kv_attended / owner.record_tokens) / constants.ATTN_TILE_TOKENS)
            * constants.ATTN_TILE_TOKENS
        )
        * elem_pad
        for owner in sparse_attn.kv_owners
    )
    sel_pad = (
        math.ceil(
            (sparse_attn.window_tokens + sparse_attn.select_tokens)
            / constants.ATTN_TILE_TOKENS
        )
        * constants.ATTN_TILE_TOKENS
    )
    dsa_ops = unpack_ops + float(preset.num_attention_layers) * (
        constants.DSA_SOFTMAX_VEC_OPS * preset.num_attention_heads * sel_pad
        + constants.DSA_OUTPUT_RESCALE_VEC_OPS
        * preset.num_attention_heads
        * preset.head_dim
    )
    expected_vpu_delta_us = (
        (pre_extra_ops + dsa_ops)
        / tpu7x_chip.vector_f32_ops_per_s
        * verdict.MICROSECONDS_PER_SECOND
    )
    actual_vpu_delta_us = (
        scope_by_name(
            advisor.evaluate_scopes(csa_no_sub, decode_wl, vpu_chip), "per_op"
        ).compute_us
        - scope_by_name(
            advisor.evaluate_scopes(dense_no_csa, decode_wl, vpu_chip), "per_op"
        ).compute_us
    )
    assert actual_vpu_delta_us == pytest.approx(
        expected_vpu_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )


def test_deepseek_v41_preset_unique_decode_and_ced_engram_bounds() -> None:
    """Verify DeepSeek-V4.1 preset, unique decode batches, Strategy-A, CED, and CSA."""
    assert "deepseek-v4.1-flash" in models.MODEL_PRESETS
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    parsed = models.parse_hf_config_profile(
        load_hf_snapshot_config("deepseek-v4.1-flash"),
        name="deepseek-v4.1-flash",
    )
    ignored_fields = {"name", "dtype_source"}
    for profile_field in dataclasses.fields(models.ModelProfile):
        if profile_field.name in ignored_fields:
            continue
        assert getattr(preset, profile_field.name) == getattr(
            parsed, profile_field.name
        )
    assert preset.weight_block_k == BLOCK_K_32
    assert preset.expert_weight_block_k is None
    assert preset.ced_boundary == DSV41_CED_BOUNDARY
    assert preset.sparse_attn is not None
    assert preset.sparse_attn.kind == "csa"
    unique_index_users = {
        layer_idx
        for owner in preset.sparse_attn.index_owners
        for layer_idx in owner.users
    }
    assert len(unique_index_users) == _dsv41_snapshot_indexer_layer_count()

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes("deepseek-v4.1-flash", tpu7x_chip)
    decode_batches = [
        int(str(entry.workload["batch"]))
        for entry in sweep.regimes
        if entry.phase == "decode"
    ]
    assert len(decode_batches) == len(set(decode_batches))
    assert decode_batches.count(BATCH_8) == 1
    assert not any(entry.label.startswith("Decode Low") for entry in sweep.regimes)

    _assert_dsv41_strategy_a_and_ced_engram_bounds(preset, tpu7x_chip)
    _assert_dsv41_csa_legacy_vpu_ops(preset, tpu7x_chip)
    _assert_dsv41_symmetric_swa_read(preset, tpu7x_chip)


def _assert_dsv41_symmetric_swa_read(
    preset: advisor.ModelProfile,
    tpu7x_chip: advisor.ChipSpec,
) -> None:
    """Assert symmetric SWA read inclusion across strict and floor HBM bands."""
    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    no_swa_sparse = replace(
        sparse_attn,
        window_tokens=0,
        window_bytes_per_token=0.0,
        window_layers=(),
    )
    no_swa_profile = models.finalize_model_profile(
        replace(preset, sparse_attn=no_swa_sparse)
    )
    hbm_chip = make_chip(
        "hbm",
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
        pcie_h2d_bw_bytes_per_s=UNBOUNDED_RATE,
        collective_latency_s=0.0,
        collective_latency_us_bracket=(0.0, 0.0),
    )
    decode_wl = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        context=CONTEXT_32K,
        tp=1,
        dp=DP_8,
        ep=EP_8,
        dispatch_regime="zero_floor",
        op_overhead_us=0.0,
    )
    swa_est = scope_by_name(advisor.advise(preset, decode_wl, hbm_chip), "per_op")
    no_swa_est = scope_by_name(
        advisor.advise(no_swa_profile, decode_wl, hbm_chip), "per_op"
    )
    expected_swa_bytes = float(
        len(sparse_attn.window_layers)
        * sparse_attn.window_tokens
        * sparse_attn.window_bytes_per_token
    )
    expected_swa_us = (
        expected_swa_bytes
        / tpu7x_chip.hbm_bw_bytes_per_s
        * verdict.MICROSECONDS_PER_SECOND
    )
    assert (swa_est.hbm_us - no_swa_est.hbm_us) == pytest.approx(
        expected_swa_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    assert (swa_est.step_floor_strict_us - no_swa_est.step_floor_strict_us) == (
        pytest.approx(expected_swa_us, abs=2.0 * ROUND_HALF_UNIT_US)
    )


def _expected_deepseek_v41_attn_params(
    text_config: Mapping[str, object],
    tp_ranks: int,
) -> int:
    """Derive grouped O-LoRA and shared-MQA attention parameters from snapshot."""
    hidden_size = _require_int(text_config, "hidden_size")
    num_heads = _require_int(text_config, "num_attention_heads")
    num_kv_heads = _require_int(text_config, "num_key_value_heads")
    head_dim = _require_int(text_config, "head_dim")
    q_lora_rank = _require_int(text_config, "q_lora_rank")
    o_lora_rank = _require_int(text_config, "o_lora_rank")
    o_groups = _require_int(text_config, "o_groups")
    local_q_dim = (num_heads // tp_ranks) * head_dim
    # Q_a + Q_b + shared-MQA KV (kv_head=1 replicated) + O_a + grouped O_b.
    return (
        hidden_size * q_lora_rank
        + q_lora_rank * local_q_dim
        + hidden_size * num_kv_heads * head_dim
        + local_q_dim * o_lora_rank
        + hidden_size * math.ceil(o_groups * o_lora_rank / tp_ranks)
    )


def _expected_mhc_total_params(text_config: Mapping[str, object]) -> int:
    """Derive Manifold-Constrained Hyper-Connection parameter total from snapshot."""
    num_layers = _require_int(text_config, "num_hidden_layers")
    hidden_size = _require_int(text_config, "hidden_size")
    hc_streams = _require_int(text_config, "hc_mult")
    per_sublayer = (hc_streams**2 + constants.MHC_DYNAMIC_PROJ_TERMS * hc_streams) * (
        hc_streams * hidden_size
    )
    return num_layers * constants.SUBLAYER_BOUNDARIES_PER_LAYER * per_sublayer


def _expected_engram_geometry(
    text_config: Mapping[str, object],
) -> tuple[tuple[int, ...], list[int], float]:
    """Derive Engram layer IDs, table byte sizes, and per-table H2D bytes."""
    raw_layers = text_config["engram_layer_ids"]
    raw_counts = text_config["engram_num_embeddings"]
    assert isinstance(raw_layers, list)
    assert isinstance(raw_counts, list)
    layer_ids = tuple(int(layer_id) for layer_id in raw_layers)
    ngram_orders = _require_int(text_config, "engram_max_ngram_size") - 1
    engram_heads = _require_int(text_config, "engram_n_heads")
    engram_head_dim = _require_int(text_config, "engram_head_dim")
    # 1 B/elem plus 1 B scale per ENGRAM_SCALE_BLOCK_SIZE (32) elements.
    row_bytes = (
        engram_head_dim * (constants.ENGRAM_SCALE_BLOCK_SIZE + 1)
    ) // constants.ENGRAM_SCALE_BLOCK_SIZE
    table_bytes = [int(count) * row_bytes for count in raw_counts]
    per_table_h2d_bytes = float(
        ngram_orders
        * engram_heads
        * engram_head_dim
        * (1.0 + 1.0 / constants.ENGRAM_SCALE_BLOCK_SIZE)
    )
    return layer_ids, table_bytes, per_table_h2d_bytes


def _expected_csa_linear_rate_bytes(
    text_config: Mapping[str, object],
    kv_bytes_per_elem: float,
) -> float:
    """Derive per-token per-request CSA linear KV + index rate from snapshot."""
    kv_sources = text_config["kv_source_layer_ids"]
    index_sources = text_config["index_source_layer_ids"]
    compress_ratios = text_config["compress_ratios"]
    assert isinstance(kv_sources, list)
    assert isinstance(index_sources, list)
    assert isinstance(compress_ratios, list)
    num_kv_heads = _require_int(text_config, "num_key_value_heads")
    head_dim = _require_int(text_config, "head_dim")
    index_head_dim = _require_int(text_config, "index_head_dim")
    # Shared-MQA KV owners store 1 head * head_dim in kv_dtype + 4 B overhead.
    kv_rate = sum(
        (num_kv_heads * head_dim * kv_bytes_per_elem + constants.WORD_ALIGN_BYTES)
        / int(compress_ratios[int(layer_id)])
        for layer_id in kv_sources
    )
    # Index owners store 1 FP8 byte/elem + 4 B overhead regardless of kv_dtype.
    index_rate = sum(
        (index_head_dim * 1.0 + constants.WORD_ALIGN_BYTES)
        / int(compress_ratios[int(layer_id)])
        for layer_id in index_sources
    )
    return kv_rate + index_rate


def _aligned_kv_record_bytes(
    record_elems: int,
    record_overhead_bytes: float,
    dtype_bytes: float,
) -> int:
    """Return HBM-cacheline-aligned byte size for one sparse KV owner record."""
    raw_bytes = record_elems * dtype_bytes + record_overhead_bytes
    return math.ceil(raw_bytes / constants.HBM_CACHELINE_BYTES) * (
        constants.HBM_CACHELINE_BYTES
    )


def _assert_dsv41_scan_cap_and_bf16_kv_deltas(
    preset: advisor.ModelProfile,
    uncapped_profile: advisor.ModelProfile,
    decode_cpu_workload: advisor.WorkloadSpec,
    tpu7x_chip: advisor.ChipSpec,
    expected_candidate_scan_cap: int,
) -> None:
    """Assert exact scan-cap HBM savings and BF16 vs FP8 CSA KV traffic deltas."""
    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    cpu_report = advisor.advise(preset, decode_cpu_workload, tpu7x_chip)
    at_cap_workload = replace(decode_cpu_workload, context=expected_candidate_scan_cap)
    assert (
        scope_by_name(
            advisor.advise(preset, at_cap_workload, tpu7x_chip), "per_op"
        ).hbm_us
        == scope_by_name(
            advisor.advise(uncapped_profile, at_cap_workload, tpu7x_chip), "per_op"
        ).hbm_us
    )
    capped_32k_per_op = scope_by_name(cpu_report, "per_op")
    uncapped_32k_per_op = scope_by_name(
        advisor.advise(uncapped_profile, decode_cpu_workload, tpu7x_chip), "per_op"
    )
    capped_user_layers = sum(
        len(owner.users)
        for owner in sparse_attn.index_owners
        if owner.max_scan_records is not None
    )
    saved_records_per_layer = CONTEXT_32K - expected_candidate_scan_cap
    index_record_bytes = float(sparse_attn.index_dim + constants.WORD_ALIGN_BYTES)
    saved_read_bytes = capped_user_layers * saved_records_per_layer * index_record_bytes
    saved_act_bytes = (
        constants.PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES
        * capped_user_layers
        * saved_records_per_layer
    )
    assert (uncapped_32k_per_op.act_hbm_mb - capped_32k_per_op.act_hbm_mb) == (
        pytest.approx(saved_act_bytes / BYTES_PER_MB, abs=2.0 * ROUND_HALF_UNIT_ACT_MB)
    )
    expected_scan_hbm_delta_us = (
        (saved_read_bytes + saved_act_bytes)
        / tpu7x_chip.hbm_bw_bytes_per_s
        * verdict.MICROSECONDS_PER_SECOND
    )
    assert (uncapped_32k_per_op.hbm_us - capped_32k_per_op.hbm_us) == pytest.approx(
        expected_scan_hbm_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )

    bf16_kv_profile = models.resolve_model_profile(
        "deepseek-v4.1-flash", kv_dtype="bf16"
    )
    bf16_kv_report = advisor.advise(bf16_kv_profile, decode_cpu_workload, tpu7x_chip)
    bf16_bytes = constants.DTYPE_BYTES["bf16"]
    fp8_bytes = constants.DTYPE_BYTES["fp8"]
    batch_local = BATCH_8 // DP_8
    kv_elems_per_tok = sum(
        owner.record_elems / owner.record_tokens for owner in sparse_attn.kv_owners
    )
    expected_kv_hbm_delta_gb = (
        batch_local
        * CONTEXT_32K
        * kv_elems_per_tok
        * (bf16_bytes - fp8_bytes)
        / BYTES_PER_GB
    )
    assert (bf16_kv_report.hbm_used_gb - cpu_report.hbm_used_gb) == pytest.approx(
        expected_kv_hbm_delta_gb, abs=_hbm_diff_tolerance_gb()
    )
    gather_read_delta_bytes = sum(
        len(owner.users)
        * (sparse_attn.select_tokens / owner.record_tokens)
        * (
            _aligned_kv_record_bytes(
                owner.record_elems, owner.record_overhead_bytes, bf16_bytes
            )
            - _aligned_kv_record_bytes(
                owner.record_elems, owner.record_overhead_bytes, fp8_bytes
            )
        )
        for owner in sparse_attn.kv_owners
    )
    expected_bf16_hbm_delta_us = (
        (1.0 + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR)
        * gather_read_delta_bytes
        / tpu7x_chip.hbm_bw_bytes_per_s
        * verdict.MICROSECONDS_PER_SECOND
    )
    bf16_per_op = scope_by_name(bf16_kv_report, "per_op")
    assert (bf16_per_op.hbm_us - capped_32k_per_op.hbm_us) == pytest.approx(
        expected_bf16_hbm_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )


def test_dsv41_engram_wkv_params_max_scan_and_hbm_unblocks_decode_whole_step() -> None:
    """Verify Engram params, scan caps, decode whole-step unblock, and CSA kv_dtype."""
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    text_config = _load_snapshot_text_config("deepseek-v4.1-flash")

    ngram_orders = _require_int(text_config, "engram_max_ngram_size") - 1
    engram_heads = _require_int(text_config, "engram_n_heads")
    engram_head_dim = _require_int(text_config, "engram_head_dim")
    expected_engram_proj_per_table = (
        ngram_orders
        * engram_heads
        * engram_head_dim
        * (preset.residual_streams + 1)
        * preset.hidden_size
    )
    engram_layers, engram_table_bytes, _ = _expected_engram_geometry(text_config)
    expected_engram_proj_total = len(engram_layers) * expected_engram_proj_per_table
    assert len(preset.host_tables) == len(engram_layers)
    assert all(
        host_table.dense_proj_params == expected_engram_proj_per_table
        for host_table in preset.host_tables
    )
    assert (
        sum(host_table.dense_proj_params for host_table in preset.host_tables)
        == expected_engram_proj_total
    )
    assert (
        roofline.compute_decoder_param_count(preset)
        - roofline.compute_decoder_param_count(replace(preset, host_tables=()))
        == expected_engram_proj_total
    )

    assert preset.sparse_attn is not None
    assert all(owner.elem_bytes is None for owner in preset.sparse_attn.kv_owners)
    assert all(owner.elem_bytes == 1.0 for owner in preset.sparse_attn.index_owners)

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    decode_cpu_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        context=CONTEXT_32K,
        tp=1,
        dp=DP_8,
        ep=EP_8,
        dispatch_regime="zero_floor",
        op_overhead_us=0.0,
    )
    cpu_report = advisor.advise(preset, decode_cpu_workload, tpu7x_chip)
    cpu_whole_step = scope_by_name(cpu_report, "whole_step")
    assert cpu_whole_step.feasible is False
    assert "fusion_break" in cpu_whole_step.blockers
    assert cpu_report.recommended_scope == "layer_group"

    decode_hbm_workload = replace(
        decode_cpu_workload,
        host_table_hbm_overrides=(("engram_l1", True), ("engram_l14", True)),
    )
    hbm_report = advisor.advise(preset, decode_hbm_workload, tpu7x_chip)
    hbm_whole_step = scope_by_name(hbm_report, "whole_step")
    assert hbm_whole_step.feasible is True
    assert "fusion_break" not in hbm_whole_step.blockers
    assert hbm_report.recommended_scope == "whole_step"
    assert hbm_report.hbm_fits is True
    expected_engram_hbm_delta_gb = sum(engram_table_bytes) / (DP_8 * BYTES_PER_GB)
    assert (hbm_report.hbm_used_gb - cpu_report.hbm_used_gb) == pytest.approx(
        expected_engram_hbm_delta_gb, abs=_hbm_diff_tolerance_gb()
    )

    candidate_source_layer = _require_int(text_config, "candidate_source_layer_id")
    expected_candidate_scan_cap = _require_int(
        text_config, "candidate_topk_blocks"
    ) * _require_int(text_config, "candidate_block_size")
    index_source_layers = text_config["index_source_layer_ids"]
    assert isinstance(index_source_layers, list)
    expected_capped_count = sum(
        1 for layer_id in index_source_layers if int(layer_id) > candidate_source_layer
    )
    uncapped_index_owners = tuple(
        replace(owner, max_scan_records=None)
        for owner in preset.sparse_attn.index_owners
    )
    uncapped_profile = models.finalize_model_profile(
        replace(
            preset,
            sparse_attn=replace(preset.sparse_attn, index_owners=uncapped_index_owners),
        )
    )
    capped_owners = [
        owner.max_scan_records
        for owner in preset.sparse_attn.index_owners
        if owner.max_scan_records is not None
    ]
    assert capped_owners == [expected_candidate_scan_cap] * expected_capped_count
    _assert_dsv41_scan_cap_and_bf16_kv_deltas(
        preset,
        uncapped_profile,
        decode_cpu_workload,
        tpu7x_chip,
        expected_candidate_scan_cap,
    )


def test_deepseek_v41_grouped_o_lora_ced_and_decoder_param_math() -> None:
    """Verify DeepSeek-V4.1-Flash grouped O-LoRA, CED, decoder params, and MXFP4 HBM."""
    text_config = _load_snapshot_text_config("deepseek-v4.1-flash")
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    num_layers = _require_int(text_config, "num_hidden_layers")
    hidden_size = _require_int(text_config, "hidden_size")
    num_experts = _require_int(text_config, "n_routed_experts")
    moe_inter = _require_int(text_config, "moe_intermediate_size")
    shared_inter = _require_int(text_config, "n_shared_experts") * moe_inter
    index_heads = _require_int(text_config, "index_n_heads")
    index_dim = _require_int(text_config, "index_head_dim")
    q_lora_rank = _require_int(text_config, "q_lora_rank")
    index_owners = text_config["index_source_layer_ids"]
    engram_layers, _, _ = _expected_engram_geometry(text_config)
    assert isinstance(index_owners, list)
    assert preset.ced_boundary == num_layers // HALF_DEPTH_DIVISOR
    assert preset.residual_streams == _require_int(text_config, "hc_mult")
    assert preset.sparse_attn is not None
    unique_index_user_layers = len(
        {
            layer_idx
            for owner in preset.sparse_attn.index_owners
            for layer_idx in owner.users
        }
    )
    assert unique_index_user_layers == _dsv41_snapshot_indexer_layer_count()

    expected_attn_tp1 = _expected_deepseek_v41_attn_params(text_config, 1)
    expected_attn_tp8 = _expected_deepseek_v41_attn_params(text_config, TP_EP_8)
    assert roofline.compute_attention_params(preset, 1, 1)[3] == expected_attn_tp1
    assert roofline.compute_attention_params(preset, TP_EP_8, 1)[3] == expected_attn_tp8

    engram_orders = _require_int(text_config, "engram_max_ngram_size") - 1
    engram_heads = _require_int(text_config, "engram_n_heads")
    engram_head_dim = _require_int(text_config, "engram_head_dim")
    engram_proj_params = (
        len(engram_layers)
        * engram_orders
        * engram_heads
        * engram_head_dim
        * (preset.residual_streams + 1)
        * hidden_size
    )
    expected_decoder_params = (
        num_layers
        * (
            expected_attn_tp1
            + SWIGLU_MATRICES_3 * hidden_size * shared_inter
            + num_experts * SWIGLU_MATRICES_3 * hidden_size * moe_inter
            + hidden_size * num_experts
        )
        + unique_index_user_layers * index_heads * index_dim * q_lora_rank
        + len(index_owners) * hidden_size * (index_dim + index_heads)
        + _expected_mhc_total_params(text_config)
        + engram_proj_params
    )
    assert roofline.compute_decoder_param_count(preset) == expected_decoder_params

    # Verify MXFP4 routed-expert HBM bytes via advisor.advise against bf16 and fp8.
    probe_workload = advisor.WorkloadSpec(
        phase="decode", batch=BATCH_8, context=CONTEXT_4K, tp=1, dp=DP_8, ep=EP_8
    )
    mxfp4_report = advisor.advise(preset, probe_workload, "tpu7x")
    bf16_report = advisor.advise(
        models.resolve_model_profile("deepseek-v4.1-flash", expert_dtype="bf16"),
        probe_workload,
        "tpu7x",
    )
    fp8_report = advisor.advise(
        models.resolve_model_profile("deepseek-v4.1-flash", expert_dtype="fp8"),
        probe_workload,
        "tpu7x",
    )
    routed_params_per_rank = (
        num_layers * (num_experts // EP_8) * SWIGLU_MATRICES_3 * hidden_size * moe_inter
    )
    bf16_delta_gb = (
        routed_params_per_rank
        * (constants.DTYPE_BYTES["bf16"] - constants.DTYPE_BYTES["mxfp4"])
        / BYTES_PER_GB
    )
    fp8_delta_gb = (
        routed_params_per_rank
        * (constants.DTYPE_BYTES["fp8"] - constants.DTYPE_BYTES["mxfp4"])
        / BYTES_PER_GB
    )
    assert (bf16_report.hbm_used_gb - mxfp4_report.hbm_used_gb) == pytest.approx(
        bf16_delta_gb, abs=_hbm_diff_tolerance_gb()
    )
    assert (fp8_report.hbm_used_gb - mxfp4_report.hbm_used_gb) == pytest.approx(
        fp8_delta_gb, abs=_hbm_diff_tolerance_gb()
    )


def _assert_dsv41_prefill_ced_per_op_deltas(
    preset: advisor.ModelProfile,
    tpu7x_chip: advisor.ChipSpec,
    ced_scope: Mapping[str, object],
    full_scope: advisor.ScopeEstimate,
    prefill_tokens: int,
) -> None:
    """Assert exact closed-form per_op HBM, comm, and step deltas for prefill CED."""
    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    dec_rows = float(min(sparse_attn.window_tokens, prefill_tokens))
    dec_scale = dec_rows / float(prefill_tokens)
    ced_scale = (
        float(preset.ced_boundary)
        + float(preset.num_layers - preset.ced_boundary) * dec_scale
    ) / float(preset.num_layers)
    token_res_bytes = float(prefill_tokens * preset.hidden_size * constants.BF16_BYTES)
    streams = vmem.effective_residual_streams(preset)
    vmem_act_delta = (
        RESIDUAL_PASSES_4
        * streams
        * preset.num_layers
        * token_res_bytes
        * (1.0 - ced_scale)
    )
    dec_kv_users = sum(
        1
        for owner in sparse_attn.kv_owners
        for user_layer in owner.users
        if user_layer >= preset.ced_boundary
    )
    gather_blocks_full = math.ceil(prefill_tokens / constants.ATTN_TILE_TOKENS)
    gather_blocks_ced = math.ceil(dec_rows / constants.ATTN_TILE_TOKENS)
    aligned_kv_bytes = float(
        _aligned_kv_record_bytes(
            sparse_attn.kv_owners[-1].record_elems,
            sparse_attn.kv_owners[-1].record_overhead_bytes,
            constants.DTYPE_BYTES[preset.kv_dtype],
        )
    )
    gather_delta_bytes = float(
        dec_kv_users
        * (gather_blocks_full - gather_blocks_ced)
        * sparse_attn.select_tokens
        * aligned_kv_bytes
    )
    dec_idx_users = sum(
        1
        for owner in sparse_attn.index_owners
        for user_layer in owner.users
        if user_layer >= preset.ced_boundary
    )
    raw_attn_ctx = (prefill_tokens + 1) / float(HALF_DEPTH_DIVISOR)
    is_gather = raw_attn_ctx > float(
        sparse_attn.window_tokens + sparse_attn.select_tokens
    )
    gather_term_bytes = (
        (1.0 + constants.PER_OP_DSA_KV_ROUNDTRIP_FACTOR) * gather_delta_bytes
        if is_gather
        else 0.0
    )
    saved_score_bytes = (
        constants.PER_OP_INDEXER_SCORE_ROUNDTRIP_BYTES
        * prefill_tokens
        * (dec_idx_users * (1.0 - dec_scale) * raw_attn_ctx)
        if is_gather
        else 0.0
    )
    total_hbm_delta_bytes = vmem_act_delta + gather_term_bytes + saved_score_bytes
    expected_hbm_delta_us = (
        total_hbm_delta_bytes
        / tpu7x_chip.hbm_bw_bytes_per_s
        * verdict.MICROSECONDS_PER_SECOND
    )
    ced_hbm_us = float(str(ced_scope["hbm_us"]))
    ced_comm_us = float(str(ced_scope["comm_us"]))
    ced_chain_us = float(str(ced_scope["chain_us"]))
    ced_step_us = float(str(ced_scope["step_bound_us"]))
    assert (full_scope.hbm_us - ced_hbm_us) == pytest.approx(
        expected_hbm_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    a2a_transfer_full_s = (
        2.0
        * (EP_8 - 1)
        / EP_8
        * min(preset.top_k, EP_8)
        * token_res_bytes
        / tpu7x_chip.ici_egress_bw_bytes_per_s
    )
    expected_comm_delta_us = (
        preset.num_moe_layers
        * a2a_transfer_full_s
        * (1.0 - ced_scale)
        * verdict.MICROSECONDS_PER_SECOND
    )
    assert (full_scope.comm_us - ced_comm_us) == pytest.approx(
        expected_comm_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    assert ced_step_us == pytest.approx(
        max(ced_hbm_us, ced_chain_us) + ced_comm_us,
        abs=BOUND_SUM_TOL_FACTOR * ROUND_HALF_UNIT_US,
    )
    assert (full_scope.step_bound_us - ced_step_us) == pytest.approx(
        (full_scope.chain_us - ced_chain_us) + expected_comm_delta_us,
        abs=MIN_BOUND_TOL_FACTOR * ROUND_HALF_UNIT_US,
    )


def test_deepseek_v41_sweep_uses_ced_execution_and_csa_rejects_dcp_gt_1() -> None:
    """Verify DeepSeek-V4.1-Flash sweeps propagate CED and CSA rejects dcp > 1."""
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    deployment = models.DEPLOYMENT_PRESETS["deepseek-v4.1-flash"]
    assert (
        deployment.decode.tp,
        deployment.decode.dp,
        deployment.decode.ep,
        deployment.decode.spec_tokens,
        deployment.decode.execution,
    ) == (1, DP_8, EP_8, SPEC_TOKENS_5, "ced")
    assert (
        deployment.prefill.tp,
        deployment.prefill.dp,
        deployment.prefill.ep,
        deployment.prefill.execution,
    ) == (1, DP_8, EP_8, "ced")
    assert deployment.saturation is not None
    assert (
        deployment.saturation.tp,
        deployment.saturation.dp,
        deployment.saturation.ep,
        deployment.saturation.execution,
    ) == (1, DP_8, EP_8, "ced")
    assert deployment.prefill_windows == (PREFILL_WINDOW_1K,)

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    sweep = advisor.advise_regimes(preset, tpu7x_chip)
    assert sweep.parallelism.execution == "ced"
    assert sweep.prefill_parallelism is not None
    assert sweep.prefill_parallelism.execution == "ced"
    assert sweep.saturation_parallelism is not None
    assert sweep.saturation_parallelism.execution == "ced"
    assert all(entry.workload["execution"] is None for entry in sweep.regimes)
    assert all(entry.workload["layout_execution"] == "ced" for entry in sweep.regimes)
    assert all(
        specs.workload_spec_from_serialized(entry.workload).effective_execution == "ced"
        for entry in sweep.regimes
    )

    prefill_window = next(
        entry
        for entry in sweep.regimes
        if entry.label == f"Preset Prefill Window (W={PREFILL_WINDOW_1K})"
    )
    assert prefill_window.hbm_fits is True
    full_prefill = advisor.advise(
        preset,
        advisor.WorkloadSpec(
            phase="prefill",
            batch=DP_8,
            isl=PREFILL_WINDOW_1K,
            osl=constants.DEFAULT_PREFILL_OSL,
            chunk_size=PREFILL_WINDOW_1K,
            tp=1,
            dp=DP_8,
            ep=EP_8,
            execution="full",
            moe_mode="grouped_on_chip",
            moe_mode_explicit=True,
        ),
        tpu7x_chip,
    )
    ced_per_op_scope = next(
        scope_entry
        for scope_entry in prefill_window.scopes
        if scope_entry["scope"] == "per_op"
    )
    _assert_dsv41_prefill_ced_per_op_deltas(
        preset,
        tpu7x_chip,
        ced_per_op_scope,
        scope_by_name(full_prefill, "per_op"),
        PREFILL_WINDOW_1K,
    )

    unsupported_dcp_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        context=CONTEXT_4K,
        tp=DCP_4,
        dp=2,
        ep=EP_8,
        dcp=DCP_4,
    )
    reasons, has_hard = vmem.collect_validation_reasons(
        preset, unsupported_dcp_workload, tpu7x_chip
    )
    assert has_hard is True
    assert "csa_dcp_unsupported" in reasons
    with pytest.raises(errors.MegakernelConfigError, match="csa_dcp_unsupported"):
        vmem.validate_advise_inputs(preset, unsupported_dcp_workload, tpu7x_chip)
    with pytest.raises(errors.MegakernelConfigError, match="csa_dcp_unsupported"):
        advisor.evaluate_scopes(preset, unsupported_dcp_workload, tpu7x_chip)
    with pytest.raises(errors.MegakernelConfigError, match="csa_dcp_unsupported"):
        advisor.advise(preset, unsupported_dcp_workload, tpu7x_chip)


def _assert_csa_advise_kv_and_swa_scaling(
    preset: advisor.ModelProfile,
    text_config: Mapping[str, object],
    tpu7x_chip: advisor.ChipSpec,
) -> None:
    """Assert `advise` `hbm_used_gb` scales by linear KV rate and caps SWA at window."""
    num_layers = _require_int(text_config, "num_hidden_layers")
    num_kv_heads = _require_int(text_config, "num_key_value_heads")
    head_dim = _require_int(text_config, "head_dim")
    sliding_window = _require_int(text_config, "sliding_window")
    fp8_bytes = constants.DTYPE_BYTES[constants.canonical_kv_dtype(preset.kv_dtype)]
    bf16_bytes = constants.DTYPE_BYTES["bf16"]
    linear_rate_fp8 = _expected_csa_linear_rate_bytes(text_config, fp8_bytes)
    linear_rate_bf16 = _expected_csa_linear_rate_bytes(text_config, bf16_bytes)
    # SWA caches shared-MQA BF16 window tokens across all layers up to sliding_window.
    swa_rate_per_tok = float(
        num_layers * num_kv_heads * head_dim * constants.BF16_BYTES
    )

    below_window_ctx = sliding_window // HALF_DEPTH_DIVISOR
    batch_local = LARGE_BATCH_512 // DP_8
    base_kv_workload = advisor.WorkloadSpec(
        phase="decode", batch=LARGE_BATCH_512, tp=1, dp=DP_8, ep=EP_8
    )
    hbm_below = advisor.advise(
        preset, replace(base_kv_workload, context=below_window_ctx), tpu7x_chip
    ).hbm_used_gb
    hbm_at_window = advisor.advise(
        preset, replace(base_kv_workload, context=sliding_window), tpu7x_chip
    ).hbm_used_gb
    hbm_high = advisor.advise(
        preset, replace(base_kv_workload, context=CONTEXT_64K), tpu7x_chip
    ).hbm_used_gb
    expected_below_delta_gb = (
        batch_local
        * (sliding_window - below_window_ctx)
        * (swa_rate_per_tok + linear_rate_fp8)
        / BYTES_PER_GB
    )
    expected_above_delta_gb = (
        batch_local * (CONTEXT_64K - sliding_window) * linear_rate_fp8 / BYTES_PER_GB
    )
    assert (hbm_at_window - hbm_below) == pytest.approx(
        expected_below_delta_gb, abs=_hbm_diff_tolerance_gb()
    )
    assert (hbm_high - hbm_at_window) == pytest.approx(
        expected_above_delta_gb, abs=_hbm_diff_tolerance_gb()
    )

    bf16_preset = models.resolve_model_profile("deepseek-v4.1-flash", kv_dtype="bf16")
    hbm_bf16_window = advisor.advise(
        bf16_preset, replace(base_kv_workload, context=sliding_window), tpu7x_chip
    ).hbm_used_gb
    hbm_bf16_high = advisor.advise(
        bf16_preset, replace(base_kv_workload, context=CONTEXT_64K), tpu7x_chip
    ).hbm_used_gb
    expected_bf16_above_delta_gb = (
        batch_local * (CONTEXT_64K - sliding_window) * linear_rate_bf16 / BYTES_PER_GB
    )
    assert (hbm_bf16_high - hbm_bf16_window) == pytest.approx(
        expected_bf16_above_delta_gb, abs=_hbm_diff_tolerance_gb()
    )


def _assert_dsv41_csa_owner_contracts(
    preset: advisor.ModelProfile,
    text_config: dict[str, object],
    tpu7x_chip: advisor.ChipSpec,
) -> None:
    """Verify DeepSeek-V4.1 CSA2 owner conservation and HBM scaling."""
    assert "csa" in preset.layer_families
    assert "mhc" in preset.layer_families
    assert "dsa" not in preset.layer_families
    assert models.has_dsa_profile(preset) is False

    num_layers = _require_int(text_config, "num_hidden_layers")
    num_kv_heads = _require_int(text_config, "num_key_value_heads")
    head_dim = _require_int(text_config, "head_dim")
    sliding_window = _require_int(text_config, "sliding_window")
    compress_ratios = text_config["compress_ratios"]
    kv_sources = text_config["kv_source_layer_ids"]
    index_sources = text_config["index_source_layer_ids"]
    assert isinstance(compress_ratios, list)
    assert isinstance(kv_sources, list)
    assert isinstance(index_sources, list)
    # 3 compressed KV owners keep 2-token FP32 RoPE ring states (2 * head_dim * 4 B).
    compressed_kv_owner_count = sum(
        1 for layer_id in kv_sources if int(compress_ratios[int(layer_id)]) > 1
    )
    expected_ring_bytes = (
        compressed_kv_owner_count
        * COMPRESSED_RING_TOKS_2
        * head_dim
        * constants.FP32_BYTES
    )
    candidate_source_layer = _require_int(text_config, "candidate_source_layer_id")
    expected_candidate_scan_cap = _require_int(
        text_config, "candidate_topk_blocks"
    ) * _require_int(text_config, "candidate_block_size")
    expected_capped_count = sum(
        1 for layer_id in index_sources if int(layer_id) > candidate_source_layer
    )

    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    assert sparse_attn.kind == "csa"
    assert sparse_attn.window_tokens == sliding_window
    assert sparse_attn.window_bytes_per_token == float(
        num_kv_heads * head_dim * constants.BF16_BYTES
    )
    assert len(sparse_attn.window_layers) == num_layers
    assert sparse_attn.shared_kv_mqa is True
    assert sparse_attn.kv_owner_ring_bytes_per_req == expected_ring_bytes
    assert len(sparse_attn.kv_owners) == len(kv_sources)
    assert len(sparse_attn.index_owners) == len(index_sources)
    capped_owners = [
        owner.max_scan_records
        for owner in sparse_attn.index_owners
        if owner.max_scan_records
    ]
    assert capped_owners == [expected_candidate_scan_cap] * expected_capped_count
    _assert_csa_advise_kv_and_swa_scaling(preset, text_config, tpu7x_chip)


def _assert_dsv41_mhc_sinkhorn_and_residual(
    preset: advisor.ModelProfile,
    text_config: dict[str, object],
    tpu7x_chip: advisor.ChipSpec,
) -> None:
    """Verify DeepSeek-V4.1 mHC param conservation, Sinkhorn ops, and residual bytes."""
    expected_mhc_params = _expected_mhc_total_params(text_config)
    hyper_connection = preset.hyper_connection
    assert hyper_connection is not None
    assert hyper_connection.kind == "mhc"
    assert hyper_connection.num_streams == _require_int(text_config, "hc_mult")
    assert hyper_connection.sinkhorn_iters == _require_int(
        text_config, "hc_sinkhorn_iters"
    )
    assert models.hyper_connection_total_params(preset) == expected_mhc_params

    profile_without_hc = models.finalize_model_profile(
        replace(preset, layer_families=(), hyper_connection=None, residual_streams=1)
    )
    assert (
        roofline.compute_decoder_param_count(preset)
        - roofline.compute_decoder_param_count(profile_without_hc)
        == expected_mhc_params
    )

    fast_io_chip = make_chip(
        "vpu",
        ici_link_bw_bytes_per_s=UNBOUNDED_RATE,
        ici_egress_bw_bytes_per_s=UNBOUNDED_RATE,
        pcie_h2d_bw_bytes_per_s=UNBOUNDED_RATE,
        collective_latency_s=0.0,
        collective_latency_us_bracket=(0.0, 0.0),
    )
    workload = advisor.WorkloadSpec(
        phase="decode",
        batch=LOW_BATCH_16,
        context=CONTEXT_4K,
        tp=1,
        dp=DP_8,
        ep=EP_8,
        dispatch_regime="zero_floor",
        op_overhead_us=0.0,
    )
    active_tokens = LOW_BATCH_16 // DP_8
    streams = hyper_connection.num_streams
    rmsnorm_delta_ops = (
        constants.RMSNORM_RESIDUAL_VEC_OPS_PER_ELEM
        * (streams - 1)
        * active_tokens
        * preset.hidden_size
        * preset.num_layers
    )
    sinkhorn_ops = (
        constants.SUBLAYER_BOUNDARIES_PER_LAYER
        * preset.num_layers
        * active_tokens
        * streams
        * streams
        * constants.SINKHORN_VECTOR_OPS_PER_ENTRY_ITERATION
        * hyper_connection.sinkhorn_iters
    )
    expected_mhc_vec_delta_us = (
        (rmsnorm_delta_ops + sinkhorn_ops)
        / tpu7x_chip.vector_f32_ops_per_s
        * verdict.MICROSECONDS_PER_SECOND
    )
    actual_mhc_vec_delta_us = (
        scope_by_name(
            advisor.advise(preset, workload, fast_io_chip), "per_op"
        ).compute_us
        - scope_by_name(
            advisor.advise(profile_without_hc, workload, fast_io_chip), "per_op"
        ).compute_us
    )
    assert actual_mhc_vec_delta_us == pytest.approx(
        expected_mhc_vec_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    expected_hc_residual_delta = (
        RESIDUAL_PASSES_4 * (streams - 1) * preset.hidden_size
        + MHC_SCRATCH_MATRICES_4 * streams * streams * constants.FP32_BYTES
    )
    assert (
        vmem.compute_per_token_vmem_bytes(preset, workload)["residual_buffer_bytes"]
        - vmem.compute_per_token_vmem_bytes(profile_without_hc, workload)[
            "residual_buffer_bytes"
        ]
        == expected_hc_residual_delta
    )


def test_deepseek_v41_csa_owners_and_mhc_sinkhorn() -> None:
    """Verify CSA2 owner conservation, HBM scaling, and mHC Sinkhorn math."""
    text_config = _load_snapshot_text_config("deepseek-v4.1-flash")
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    _assert_dsv41_csa_owner_contracts(preset, text_config, tpu7x_chip)
    _assert_dsv41_mhc_sinkhorn_and_residual(preset, text_config, tpu7x_chip)


def _dsv41_mixed_indexer_compute_us(
    preset: advisor.ModelProfile,
    workload: advisor.WorkloadSpec,
    mxu_chip: advisor.ChipSpec,
    active_tokens: int,
    dec_scale: float,
) -> tuple[float, float]:
    """Return full and CED indexer-score MXU microseconds for a mixed workload."""
    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    eff_ctx = workload.context or (workload.isl + workload.osl // HALF_DEPTH_DIVISOR)
    scanned_full = 0.0
    scanned_ced = 0.0
    for owner in sparse_attn.index_owners:
        scanned = float(eff_ctx) / max(1.0, owner.record_tokens)
        if owner.max_scan_records is not None:
            scanned = min(scanned, float(owner.max_scan_records))
        scanned_full += float(len(owner.users)) * scanned
        ced_weight = sum(
            1.0 if user_layer < preset.ced_boundary else dec_scale
            for user_layer in owner.users
        )
        scanned_ced += ced_weight * scanned
    local_index_heads = sparse_attn.index_heads // max(1, workload.tp)
    peak_w = mxu_chip.peak_flops(preset.weight_dtype, preset.act_dtype)
    scale = (
        2.0
        * float(active_tokens * local_index_heads * sparse_attn.index_dim)
        / peak_w
        * verdict.MICROSECONDS_PER_SECOND
    )
    return scanned_full * scale, scanned_ced * scale


def _assert_dsv41_mixed_ced_amortized_and_engram(
    preset: advisor.ModelProfile,
) -> None:
    """Assert mixed CED compute pricing and 1.0x Engram projections."""
    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    mixed_full_wl = advisor.WorkloadSpec(
        phase="mixed",
        batch=LOW_BATCH_16,
        isl=CONTEXT_4K,
        chunk_size=MIXED_CHUNK_256,
        prefix_hit_rate=MIXED_PREFIX_HIT_RATE,
        tp=1,
        dp=DP_8,
        ep=EP_8,
        execution="full",
        dispatch_regime="zero_floor",
        op_overhead_us=0.0,
    )
    mixed_ced_wl = replace(mixed_full_wl, execution="ced")
    mxu_chip = make_chip(
        "mxu",
        pcie_h2d_bw_bytes_per_s=UNBOUNDED_RATE,
        collective_latency_s=0.0,
        collective_latency_us_bracket=(0.0, 0.0),
    )
    no_engram = models.finalize_model_profile(replace(preset, host_tables=()))
    decode_tokens = LOW_BATCH_16 // DP_8
    active_tokens = decode_tokens + MIXED_CHUNK_256
    uncached_isl = round(CONTEXT_4K * (1.0 - MIXED_PREFIX_HIT_RATE))
    dec_prefill_rows = MIXED_CHUNK_256 * (
        sparse_attn.window_tokens / float(uncached_isl)
    )
    dec_scale = (decode_tokens + dec_prefill_rows) / float(active_tokens)
    mixed_ced_scale = (
        float(preset.ced_boundary)
        + float(preset.num_layers - preset.ced_boundary) * dec_scale
    ) / float(preset.num_layers)
    mixed_full_per_op = scope_by_name(
        advisor.advise(no_engram, mixed_full_wl, mxu_chip), "per_op"
    )
    mixed_ced_per_op = scope_by_name(
        advisor.advise(no_engram, mixed_ced_wl, mxu_chip), "per_op"
    )
    engram_proj_us = (
        2.0
        * active_tokens
        * sum(table.dense_proj_params for table in preset.host_tables)
        / mxu_chip.peak_flops(preset.weight_dtype, preset.act_dtype)
        * verdict.MICROSECONDS_PER_SECOND
    )
    preset_mixed_ced_per_op = scope_by_name(
        advisor.advise(preset, mixed_ced_wl, mxu_chip), "per_op"
    )
    assert (preset_mixed_ced_per_op.compute_us - mixed_ced_per_op.compute_us) == (
        pytest.approx(engram_proj_us, abs=2.0 * ROUND_HALF_UNIT_US)
    )
    full_idx_us, ced_idx_us = _dsv41_mixed_indexer_compute_us(
        no_engram, mixed_full_wl, mxu_chip, active_tokens, dec_scale
    )
    expected_mixed_ced_us = (
        mixed_full_per_op.compute_us - full_idx_us
    ) * mixed_ced_scale + ced_idx_us
    assert mixed_ced_per_op.compute_us == pytest.approx(
        expected_mixed_ced_us,
        abs=BOUND_SUM_TOL_FACTOR * ROUND_HALF_UNIT_US,
    )


def test_deepseek_v41_engram_hbm_first_and_ced_fusion_breaks() -> None:
    """Verify Engram CPU offload vs HBM-first override and CED half-depth break."""
    text_config = _load_snapshot_text_config("deepseek-v4.1-flash")
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    num_layers = _require_int(text_config, "num_hidden_layers")
    engram_layers, engram_table_bytes, per_table_h2d_bytes = _expected_engram_geometry(
        text_config
    )
    engram_l1_layer, engram_l14_layer = engram_layers
    engram_l1_bytes, engram_l14_bytes = engram_table_bytes
    engram_layer1_spec, engram_layer14_spec = preset.host_tables
    assert engram_layer1_spec.name == f"engram_l{engram_l1_layer}"
    assert engram_layer1_spec.layers == (engram_l1_layer,)
    assert engram_layer1_spec.table_bytes_total == engram_l1_bytes
    assert engram_layer1_spec.hbm_resident is False
    assert engram_layer1_spec.shard_axis == "dp_local"
    assert engram_layer14_spec.name == f"engram_l{engram_l14_layer}"
    assert engram_layer14_spec.layers == (engram_l14_layer,)
    assert engram_layer14_spec.table_bytes_total == engram_l14_bytes
    assert engram_layer14_spec.hbm_resident is False

    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    cpu_offload_workload = advisor.WorkloadSpec(
        phase="decode", batch=BATCH_8, context=CONTEXT_4K, tp=1, dp=DP_8, ep=EP_8
    )
    hbm_first_table_workload = replace(
        cpu_offload_workload, host_table_hbm_overrides=(("engram_l1", True),)
    )

    cpu_h2d = sum(
        host_table.h2d_bytes_per_token
        for host_table in preset.host_tables
        if not vmem.effective_host_table_hbm_resident(host_table, cpu_offload_workload)
    )
    first_h2d = sum(
        host_table.h2d_bytes_per_token
        for host_table in preset.host_tables
        if not vmem.effective_host_table_hbm_resident(
            host_table, hbm_first_table_workload
        )
    )
    assert cpu_h2d == len(engram_layers) * per_table_h2d_bytes
    assert first_h2d == per_table_h2d_bytes

    expected_cpu_groups = (
        engram_l1_layer,
        engram_l14_layer - engram_l1_layer,
        num_layers - engram_l14_layer,
    )
    cpu_breaks = vmem.active_fusion_break_layers(preset, cpu_offload_workload)
    assert cpu_breaks == engram_layers
    assert (
        vmem.fusion_break_layer_groups(preset.num_layers, cpu_breaks)
        == expected_cpu_groups
    )
    remaining_breaks = (engram_l14_layer,)
    assert (
        vmem.active_fusion_break_layers(preset, hbm_first_table_workload)
        == remaining_breaks
    )

    cpu_offload_report = advisor.advise(preset, cpu_offload_workload, tpu7x_chip)
    hbm_first_table_report = advisor.advise(
        preset, hbm_first_table_workload, tpu7x_chip
    )
    expected_l1_rank_gb = engram_l1_bytes / (DP_8 * BYTES_PER_GB)
    assert (
        hbm_first_table_report.hbm_used_gb - cpu_offload_report.hbm_used_gb
    ) == pytest.approx(expected_l1_rank_gb, abs=_hbm_diff_tolerance_gb())
    assert (
        "fusion_break" in scope_by_name(hbm_first_table_report, "whole_step").blockers
    )
    assert scope_by_name(cpu_offload_report, "layer_group").ops_per_step == len(
        expected_cpu_groups
    )
    assert (
        scope_by_name(hbm_first_table_report, "layer_group").ops_per_step
        == len(remaining_breaks) + 1
    )

    expected_ced_boundary = num_layers // HALF_DEPTH_DIVISOR
    prefill_full_workload = advisor.WorkloadSpec(
        phase="prefill",
        batch=BATCH_8,
        isl=PREFILL_WINDOW_1K,
        tp=1,
        dp=DP_8,
        ep=EP_8,
        execution="full",
    )
    prefill_ced_workload = replace(prefill_full_workload, execution="ced")
    assert expected_ced_boundary not in vmem.active_fusion_break_layers(
        preset, prefill_full_workload
    )
    assert expected_ced_boundary in vmem.active_fusion_break_layers(
        preset, prefill_ced_workload
    )
    chunk_8k_full = replace(
        prefill_full_workload, isl=PREFILL_WINDOW_8K, chunk_size=PREFILL_WINDOW_8K
    )
    chunk_8k_ced = replace(chunk_8k_full, execution="ced")
    chunk_8k_ced_est = scope_by_name(
        advisor.evaluate_scopes(preset, chunk_8k_ced, tpu7x_chip), "per_op"
    )
    chunk_8k_full_est = scope_by_name(
        advisor.evaluate_scopes(preset, chunk_8k_full, tpu7x_chip), "per_op"
    )
    _assert_dsv41_prefill_ced_per_op_deltas(
        preset,
        tpu7x_chip,
        dataclasses.asdict(chunk_8k_ced_est),
        chunk_8k_full_est,
        PREFILL_WINDOW_8K,
    )
    _assert_dsv41_mixed_ced_amortized_and_engram(preset)


def test_deepseek_v41_verify_core_readiness_and_dp_rounding() -> None:
    """Verify DeepSeek-V4.1 verify blockers, DP8 rounding, and unique sweep rows."""
    preset = models.resolve_model_profile("deepseek-v4.1-flash")
    verify_workload = advisor.WorkloadSpec(
        phase="verify",
        batch=BATCH_8,
        spec_tokens=SPEC_TOKENS_5,
        context=CONTEXT_4K,
        tp=1,
        dp=DP_8,
        ep=EP_8,
    )
    report_data = advisor.advise(preset, verify_workload, "tpu7x")
    whole_step = scope_by_name(report_data, "whole_step")
    assert report_data.hbm_fits is True
    assert report_data.core_support == "outside_core_limits"
    assert report_data.core_ready is False
    assert report_data.core_ready_scope == "per_op"
    for expected_blocker in (
        "all_to_all_not_in_core",
        "family_not_in_core",
        "dtype_not_in_core",
    ):
        assert expected_blocker in report_data.core_blockers
    assert report_data.active_tokens == SPEC_TOKENS_5 + 1
    assert report_data.recommended_scope == "layer_group"
    assert "fusion_break" in whole_step.blockers

    deployment = models.DEPLOYMENT_PRESETS["deepseek-v4.1-flash"]
    spec_tokens = deployment.decode.spec_tokens or constants.DEFAULT_SPEC_TOKENS
    unique_base_keys = {
        (
            spec.phase,
            specs.align_batch_to_dp(spec.raw_batch, deployment.decode.dp),
            0 if spec.context is None else spec.context,
            spec.isl,
            0 if spec.chunk_size is None else spec.chunk_size,
            spec_tokens if spec.use_spec_tokens else 0,
            spec.moe_mode or "masked_on_chip",
        )
        for spec in _reference_regime_specs()
    }
    expected_unique_rows = (
        len(unique_base_keys)
        + (1 if deployment.saturation is not None else 0)
        + len(deployment.prefill_windows)
    )
    sweep = advisor.advise_regimes(preset, "tpu7x")
    assert len(sweep.regimes) == expected_unique_rows
    assert all(int(str(entry.workload["batch"])) % DP_8 == 0 for entry in sweep.regimes)
    saturation_entry = next(
        entry for entry in sweep.regimes if entry.label.startswith("Decode Saturated")
    )
    assert saturation_entry.workload["batch"] == constants.SATURATION_BATCH_CAP


def test_deepseek_v41_advise_regimes_preserves_explicit_execution() -> None:
    """Verify explicit execution='full' override survives DeepSeek-V4.1 CED preset."""
    sweep = advisor.advise_regimes(
        "deepseek-v4.1-flash",
        "tpu7x",
        options=advisor.RegimeSweepOptions(
            base_workload=advisor.WorkloadSpec(execution="full")
        ),
    )
    assert sweep.parallelism.execution == "full"
    assert sweep.prefill_parallelism is not None
    assert sweep.prefill_parallelism.execution == "full"
    assert sweep.saturation_parallelism is not None
    assert sweep.saturation_parallelism.execution == "full"
    assert sweep.regimes
    for entry in sweep.regimes:
        assert entry.workload["execution"] == "full"


def test_minimax_msa_cap_is_2048_and_nvfp4_override_expert_only_with_block_k() -> None:
    """Verify MSA 2048 cap and expert-only nvfp4 overrides with block_k."""
    snapshot = load_hf_snapshot("minimax-m3.1-flash")
    config_mapping = snapshot["config"]
    assert isinstance(config_mapping, dict)
    text_config = config_mapping["text_config"]
    assert isinstance(text_config, dict)
    sparse_config = text_config["sparse_attention_config"]
    assert isinstance(sparse_config, dict)
    quant_config = config_mapping["quantization_config"]
    assert isinstance(quant_config, dict)

    sparse_block_size = int(str(sparse_config["sparse_block_size"]))
    sparse_topk_blocks = int(str(sparse_config["sparse_topk_blocks"]))
    expected_attended_cap_tokens = sparse_block_size * sparse_topk_blocks
    expected_nvfp4_block_k = int(str(quant_config["group_size"]))

    preset_profile = models.resolve_model_profile("minimax-m3.1-flash")
    assert preset_profile.sparse_attn is not None
    assert preset_profile.sparse_attn.window_tokens == 0
    assert preset_profile.sparse_attn.select_tokens == expected_attended_cap_tokens
    assert (
        preset_profile.sparse_attn.window_tokens
        + preset_profile.sparse_attn.select_tokens
        == expected_attended_cap_tokens
    )

    parsed_profile = models.model_profile_from_hf_config(config_mapping)
    assert parsed_profile.dtype_source == "quantization_config"
    assert (
        replace(parsed_profile, dtype_source=preset_profile.dtype_source)
        == preset_profile
    )
    assert parsed_profile.sparse_attn is not None
    assert parsed_profile.sparse_attn.window_tokens == 0
    assert parsed_profile.sparse_attn.select_tokens == expected_attended_cap_tokens

    with pytest.raises(
        models.UnsupportedArchitectureError,
        match="Unsupported weight_dtype",
    ):
        models.resolve_model_profile("minimax-m3.1-flash", weight_dtype="nvfp4")

    expected_expert_block_k_by_dtype: dict[str, int] = {
        "nvfp4": expected_nvfp4_block_k,
        "mxfp4": constants.MXFP4_BLOCK_K,
        "bf16": 0,
        "fp8": 0,
    }
    for source_slug in ("minimax-m3.1-flash", "deepseek-v4.1-flash"):
        source_base = models.resolve_model_profile(source_slug)
        for expert_dtype, expected_block_k in expected_expert_block_k_by_dtype.items():
            overridden_profile = models.resolve_model_profile(
                source_slug, expert_dtype=expert_dtype
            )
            expected_resolved_block_k = (
                source_base.expert_weight_block_k
                if expert_dtype == source_base.expert_dtype
                else expected_block_k
            )
            assert overridden_profile.expert_dtype == expert_dtype
            assert overridden_profile.expert_weight_block_k == expected_resolved_block_k


def _expected_wide_dcp_local_kv_heads(
    num_kv_heads: int, tp_degree: int, dcp_degree: int
) -> int:
    """Derive local KV heads per rank under tp_group Wide-DCP sharding."""
    return min(num_kv_heads, max(1, math.ceil(num_kv_heads * dcp_degree / tp_degree)))


def _expected_minimax_msa_kv_bytes_per_token(
    preset: models.ModelProfile,
    kv_dtype: str,
    local_kv_heads: int,
) -> float:
    """Derive per-token per-layer per-rank MSA KV plus indexer key bytes."""
    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    kv_elem_bytes = constants.DTYPE_BYTES[kv_dtype]
    kv_bytes = 2.0 * local_kv_heads * preset.head_dim * kv_elem_bytes
    if kv_dtype == "int4_per_token_head":
        scale_tiles = max(
            1, math.ceil(local_kv_heads / constants.INT4_SCALE_PAGE_MAX_KV_HEADS)
        )
        kv_bytes += scale_tiles * constants.INT4_SCALE_PAGE_BYTES_PER_TOK
        indexer_key_bytes = (
            sparse_attn.index_kv_heads * sparse_attn.index_dim * kv_elem_bytes
            + constants.INT4_INDEX_SCALE_OVERHEAD_BYTES
        )
        return kv_bytes + indexer_key_bytes
    indexer_key_bytes = (
        sparse_attn.index_kv_heads * sparse_attn.index_dim * kv_elem_bytes
    )
    return kv_bytes + indexer_key_bytes


def _assert_minimax_msa_kv_bytes_for_dtypes(
    preset: models.ModelProfile, chip: advisor.ChipSpec
) -> None:
    """Assert per-stored-token per-layer per-rank MSA bytes across KV dtypes."""
    profile_int4_kv = models.resolve_model_profile(
        "minimax-m3.1-flash", kv_dtype="int4_per_token_head"
    )
    profile_bf16_kv = models.resolve_model_profile(
        "minimax-m3.1-flash", kv_dtype="bf16"
    )
    hbm_diff_round_bytes = _hbm_diff_tolerance_gb() * BYTES_PER_GB
    for kv_dtype, kv_profile in (
        ("int4_per_token_head", profile_int4_kv),
        ("fp8", preset),
        ("bf16", profile_bf16_kv),
    ):
        for dcp_degree in (2, DCP_4, DCP_8):
            local_kv_heads = _expected_wide_dcp_local_kv_heads(
                preset.num_kv_heads, TP_EP_8, dcp_degree
            )
            expected_bytes_per_tok = _expected_minimax_msa_kv_bytes_per_token(
                preset, kv_dtype, local_kv_heads
            )
            kv_byte_tol = (
                hbm_diff_round_bytes
                * dcp_degree
                / (BATCH_8 * preset.num_layers * (CONTEXT_32K - CONTEXT_1K))
            )
            short_ctx_workload = advisor.WorkloadSpec(
                phase="decode",
                batch=BATCH_8,
                context=CONTEXT_1K,
                tp=TP_EP_8,
                ep=TP_EP_8,
                dcp=dcp_degree,
            )
            long_ctx_workload = replace(short_ctx_workload, context=CONTEXT_32K)
            delta_bytes = (
                advisor.advise(kv_profile, long_ctx_workload, chip).hbm_used_gb
                - advisor.advise(kv_profile, short_ctx_workload, chip).hbm_used_gb
            ) * BYTES_PER_GB
            measured_bytes_per_tok = (
                delta_bytes
                * dcp_degree
                / (BATCH_8 * preset.num_layers * (CONTEXT_32K - CONTEXT_1K))
            )
            assert measured_bytes_per_tok == pytest.approx(
                expected_bytes_per_tok, abs=kv_byte_tol
            )


def _assert_minimax_routed_weight_deltas_and_params(
    preset: models.ModelProfile, tpu7x_chip: advisor.ChipSpec
) -> None:
    """Assert MiniMax routed HBM deltas, strict weight bounds, and param counts."""
    text_config = _load_snapshot_text_config("minimax-m3.1-flash")
    sparse_config = text_config["sparse_attention_config"]
    assert isinstance(sparse_config, dict)
    moe_freq = text_config["moe_layer_freq"]
    assert isinstance(moe_freq, list)

    num_layers = _require_int(text_config, "num_hidden_layers")
    num_moe_layers = sum(int(flag) for flag in moe_freq)
    hidden_size = _require_int(text_config, "hidden_size")
    dense_inter = _require_int(text_config, "dense_intermediate_size")
    num_attn_heads = _require_int(text_config, "num_attention_heads")
    num_kv_heads = _require_int(text_config, "num_key_value_heads")
    head_dim = _require_int(text_config, "head_dim")
    num_experts = _require_int(text_config, "num_local_experts")
    moe_inter = _require_int(text_config, "intermediate_size")
    shared_inter = _require_int(text_config, "shared_intermediate_size")
    expected_attended_tokens = _require_int(sparse_config, "sparse_block_size") * max(
        _require_int(sparse_config, "sparse_init_block")
        + _require_int(sparse_config, "sparse_local_block"),
        _require_int(sparse_config, "sparse_topk_blocks"),
    )
    expected_indexer_proj_params = (
        num_layers
        * (_require_int(sparse_config, "sparse_num_index_heads") + 1)
        * _require_int(sparse_config, "sparse_index_dim")
        * hidden_size
    )

    routed_params_per_ep_rank = (
        num_moe_layers * num_experts * 3 * moe_inter * hidden_size / EP_8
    )
    routed_hbm_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=1,
        context=PREFILL_WINDOW_2K,
        osl=constants.ATTN_TILE_TOKENS,
        tp=TP_EP_8,
        ep=EP_8,
    )
    nvfp4_report = advisor.advise(preset, routed_hbm_workload, tpu7x_chip)
    hbm_delta_tol_gb = _hbm_diff_tolerance_gb()
    for alt_expert_dtype in ("fp8", "bf16", "mxfp4"):
        alt_profile = models.resolve_model_profile(
            "minimax-m3.1-flash", expert_dtype=alt_expert_dtype
        )
        alt_report = advisor.advise(alt_profile, routed_hbm_workload, tpu7x_chip)
        expected_hbm_delta_gb = (
            routed_params_per_ep_rank
            * (constants.DTYPE_BYTES[alt_expert_dtype] - constants.DTYPE_BYTES["nvfp4"])
            / BYTES_PER_GB
        )
        assert (alt_report.hbm_used_gb - nvfp4_report.hbm_used_gb) == pytest.approx(
            expected_hbm_delta_gb, abs=hbm_delta_tol_gb
        )
    experts_local = num_experts // EP_8
    e_strict = min(
        float(experts_local),
        max(1.0, float(preset.top_k) * experts_local / num_experts),
    )
    routed_strict_params = num_moe_layers * e_strict * 3 * moe_inter * hidden_size
    expected_strict_delta_gb = (
        routed_strict_params
        * (constants.DTYPE_BYTES["fp8"] - constants.DTYPE_BYTES["nvfp4"])
        / BYTES_PER_GB
    )
    fp8_report = advisor.advise(
        models.resolve_model_profile("minimax-m3.1-flash", expert_dtype="fp8"),
        routed_hbm_workload,
        tpu7x_chip,
    )
    fp8_strict_gb = scope_by_name(fp8_report, "whole_step").step_weight_strict_gb
    nvfp4_strict_gb = scope_by_name(nvfp4_report, "whole_step").step_weight_strict_gb
    assert (fp8_strict_gb - nvfp4_strict_gb) == pytest.approx(
        expected_strict_delta_gb, abs=2.0 * ROUND_HALF_UNIT_WEIGHT_GB
    )

    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    assert (
        sparse_attn.window_tokens + sparse_attn.select_tokens
        == expected_attended_tokens
    )
    profile_without_sparse = models.finalize_model_profile(
        replace(
            preset,
            sparse_attn=None,
            layer_families=tuple(
                family for family in preset.layer_families if family != "msa"
            ),
        )
    )
    measured_indexer_params = roofline.compute_decoder_param_count(
        preset
    ) - roofline.compute_decoder_param_count(profile_without_sparse)
    assert measured_indexer_params == expected_indexer_proj_params

    expected_attn_params = num_layers * (
        2 * num_attn_heads * head_dim * hidden_size
        + 2 * num_kv_heads * head_dim * hidden_size
    )
    expected_dense_mlp_params = (
        (num_layers - num_moe_layers) * 3 * hidden_size * dense_inter
    )
    expected_moe_params = num_moe_layers * (
        num_experts * hidden_size
        + (num_experts * 3 * moe_inter + 3 * shared_inter) * hidden_size
    )
    assert roofline.compute_decoder_param_count(preset) == (
        expected_attn_params
        + expected_dense_mlp_params
        + expected_moe_params
        + expected_indexer_proj_params
    )


def _expected_minimax_tp8_dense_and_moe_terms(
    resolved: models.ModelProfile, active_tokens: int
) -> tuple[float, float, float]:
    """Derive MiniMax TP8 dense params, active-expert elements, and MoE FLOPs."""
    sparse_attn = resolved.sparse_attn
    assert sparse_attn is not None
    nh_local = math.ceil(resolved.num_attention_heads / TP_EP_8)
    kvh_local = max(1, math.ceil(resolved.num_kv_heads / TP_EP_8))
    idx_q_local = math.ceil(sparse_attn.index_heads / TP_EP_8)
    attn_params = (
        resolved.num_layers
        * (2 * nh_local + 2 * kvh_local)
        * resolved.head_dim
        * resolved.hidden_size
    )
    dense_mlp_params = (
        (resolved.num_layers - resolved.num_moe_layers)
        * 3
        * resolved.intermediate_size
        * resolved.hidden_size
        / TP_EP_8
    )
    shared_moe_params = (
        resolved.num_moe_layers
        * 3
        * resolved.shared_expert_intermediate_size
        * resolved.hidden_size
        / TP_EP_8
    )
    idx_proj_params = (
        resolved.num_layers
        * (idx_q_local + sparse_attn.index_kv_heads)
        * sparse_attn.index_dim
        * resolved.hidden_size
    )
    base_dense_params = float(
        attn_params + dense_mlp_params + shared_moe_params + idx_proj_params
    )
    experts_local = resolved.num_experts // TP_EP_8
    miss_prob = (1.0 - min(1.0, resolved.top_k / resolved.num_experts)) ** active_tokens
    experts_hit = max(1.0, experts_local * (1.0 - miss_prob))
    routed_expert_params = 3 * resolved.moe_intermediate_size * resolved.hidden_size
    routed_elems = resolved.num_moe_layers * experts_hit * routed_expert_params
    flops_moe = (
        2.0
        * resolved.num_moe_layers
        * resolved.top_k
        * routed_expert_params
        * experts_local
        / resolved.num_experts
        * active_tokens
    )
    return base_dense_params, routed_elems, flops_moe


def test_minimax_mxfp8_nvfp4_subchannel_vpu_and_geometry_params() -> None:
    """Verify mxfp8/nvfp4 exact VPU subchannel bounds, families, and param counts."""
    config_mapping = load_hf_snapshot_config("minimax-m3.1-flash")
    resolved = models.model_profile_from_hf_config(config_mapping)
    assert resolved.name == "minimax-m3.1-flash"
    assert resolved.weight_dtype == "fp8"
    assert resolved.expert_dtype == "nvfp4"
    assert resolved.weight_block_k == constants.MXFP8_BLOCK_K
    assert resolved.expert_weight_block_k == constants.NVFP4_BLOCK_K

    profile_zero_dense_k = models.finalize_model_profile(
        replace(resolved, weight_block_k=0)
    )
    profile_zero_expert_k = models.finalize_model_profile(
        replace(resolved, expert_weight_block_k=0)
    )
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    vector_only_chip = replace(
        tpu7x_chip,
        bf16_flops_per_s=UNBOUNDED_RATE,
        fp8_flops_per_s=UNBOUNDED_RATE,
        int8_flops_per_s=UNBOUNDED_RATE,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
    )
    workload = advisor.WorkloadSpec(
        phase="decode",
        batch=LOW_BATCH_16,
        context=CONTEXT_4K,
        tp=TP_EP_8,
        ep=TP_EP_8,
        dcp=DCP_4,
        dispatch_regime="zero_floor",
    )
    per_op_base = scope_by_name(
        advisor.evaluate_scopes(resolved, workload, vector_only_chip), "per_op"
    )
    per_op_zero_dense = scope_by_name(
        advisor.evaluate_scopes(profile_zero_dense_k, workload, vector_only_chip),
        "per_op",
    )
    per_op_zero_expert = scope_by_name(
        advisor.evaluate_scopes(profile_zero_expert_k, workload, vector_only_chip),
        "per_op",
    )
    base_dense_params, routed_elems, flops_moe = (
        _expected_minimax_tp8_dense_and_moe_terms(resolved, LOW_BATCH_16)
    )
    expected_dense_dequant_us = (
        roofline.subchannel_dequant_time_s(
            roofline.SubchannelDequantSpec(
                streamed_elems=base_dense_params,
                block_k=constants.MXFP8_BLOCK_K,
                weight_bytes=constants.DTYPE_BYTES["fp8"],
            ),
            constants.SUBCHANNEL_VPU_OPS_PER_BLOCK * LOW_BATCH_16 * base_dense_params,
            vector_only_chip.vector_f32_ops_per_s,
            strict=False,
        )
        * verdict.MICROSECONDS_PER_SECOND
    )
    expected_expert_dequant_us = (
        roofline.subchannel_dequant_time_s(
            roofline.SubchannelDequantSpec(
                streamed_elems=routed_elems,
                block_k=constants.NVFP4_BLOCK_K,
                weight_bytes=constants.DTYPE_BYTES["nvfp4"],
            ),
            flops_moe,
            vector_only_chip.vector_f32_ops_per_s,
            strict=False,
        )
        * verdict.MICROSECONDS_PER_SECOND
    )
    assert (per_op_base.compute_us - per_op_zero_dense.compute_us) == pytest.approx(
        expected_dense_dequant_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    assert (per_op_base.compute_us - per_op_zero_expert.compute_us) == pytest.approx(
        expected_expert_dequant_us, abs=2.0 * ROUND_HALF_UNIT_US
    )

    preset = models.resolve_model_profile("minimax-m3.1-flash")
    assert "msa" in preset.layer_families
    assert "dense_prefix_moe" in preset.layer_families
    _assert_minimax_routed_weight_deltas_and_params(preset, tpu7x_chip)


def _assert_minimax_hadamard_exact_deltas(
    preset: models.ModelProfile, tpu7x_chip: advisor.ChipSpec
) -> None:
    """Assert closed-form Hadamard BF16 rotation FLOP deltas over BF16-KV baseline."""
    profile_int4_kv = models.resolve_model_profile(
        "minimax-m3.1-flash", kv_dtype="int4_per_token_head"
    )
    profile_tq_kv = models.resolve_model_profile(
        "minimax-m3.1-flash", kv_dtype="turboquant_4bit_nc"
    )
    profile_bf16_kv = models.resolve_model_profile(
        "minimax-m3.1-flash", kv_dtype="bf16"
    )
    bf16_compute_only_chip = replace(
        tpu7x_chip,
        fp8_flops_per_s=UNBOUNDED_RATE,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
        vector_f32_ops_per_s=UNBOUNDED_RATE,
    )
    rotation_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=LOW_BATCH_16,
        context=CONTEXT_4K,
        tp=TP_EP_8,
        ep=TP_EP_8,
        dcp=DCP_4,
        dispatch_regime="zero_floor",
    )
    hadamard_fp8_us = scope_by_name(
        advisor.evaluate_scopes(preset, rotation_workload, bf16_compute_only_chip),
        "per_op",
    ).compute_us
    hadamard_bf16_us = scope_by_name(
        advisor.evaluate_scopes(
            profile_bf16_kv, rotation_workload, bf16_compute_only_chip
        ),
        "per_op",
    ).compute_us
    hadamard_int4_us = scope_by_name(
        advisor.evaluate_scopes(
            profile_int4_kv, rotation_workload, bf16_compute_only_chip
        ),
        "per_op",
    ).compute_us
    hadamard_tq_us = scope_by_name(
        advisor.evaluate_scopes(
            profile_tq_kv, rotation_workload, bf16_compute_only_chip
        ),
        "per_op",
    ).compute_us
    assert hadamard_fp8_us == pytest.approx(0.0, abs=ROUND_HALF_UNIT_US)
    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    nh_local = math.ceil(preset.num_attention_heads / TP_EP_8)
    kvh_weight_local = max(1, math.ceil(preset.num_kv_heads / TP_EP_8))
    expected_bf16_attn_flops = (
        2.0
        * preset.num_attention_layers
        * min(CONTEXT_4K, sparse_attn.select_tokens)
        * (2.0 * LOW_BATCH_16 * nh_local * preset.head_dim)
    )
    assert hadamard_bf16_us == pytest.approx(
        expected_bf16_attn_flops
        / tpu7x_chip.bf16_flops_per_s
        * verdict.MICROSECONDS_PER_SECOND,
        abs=ROUND_HALF_UNIT_US,
    )
    head_dims = (nh_local, kvh_weight_local, preset.head_dim)
    for kv_dtype_name, measured_us in (
        ("int4_per_token_head", hadamard_int4_us),
        ("turboquant_4bit_nc", hadamard_tq_us),
    ):
        expected_rot_delta_us = (
            roofline.compute_hadamard_kv_bf16_flops(
                kv_dtype_name,
                head_dims,
                LOW_BATCH_16,
                preset.num_attention_layers,
            )
            / tpu7x_chip.bf16_flops_per_s
            * verdict.MICROSECONDS_PER_SECOND
        )
        assert (measured_us - hadamard_bf16_us) == pytest.approx(
            expected_rot_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
        )


def _assert_minimax_saturated_hbm_and_msa_ops(
    preset: models.ModelProfile, tpu7x_chip: advisor.ChipSpec
) -> None:
    """Assert MiniMax saturated HBM overflow, MSA indexer proj width, and hops."""
    sweep = advisor.advise_regimes(preset, tpu7x_chip)
    assert (
        sweep.parallelism.tp,
        sweep.parallelism.ep,
        sweep.parallelism.dcp,
    ) == (TP_EP_8, TP_EP_8, DCP_4)
    assert sweep.prefill_parallelism is not None
    assert (
        sweep.prefill_parallelism.tp,
        sweep.prefill_parallelism.ep,
        sweep.prefill_parallelism.dcp,
    ) == (TP_EP_8, TP_EP_8, 1)
    assert sweep.saturation_parallelism is not None
    assert (
        sweep.saturation_parallelism.tp,
        sweep.saturation_parallelism.ep,
        sweep.saturation_parallelism.dcp,
    ) == (TP_EP_8, TP_EP_8, DCP_8)
    decode_med = next(
        entry for entry in sweep.regimes if entry.label.startswith("Decode Med")
    )
    assert decode_med.hbm_fits is True
    expected_hbm_cap_gb = round(
        tpu7x_chip.hbm_capacity_bytes / BYTES_PER_GB, verdict.ROUND_GB_DECIMALS
    )
    hbm_used_tol_gb = _hbm_diff_tolerance_gb() / 2.0
    base_dense_params, _, _ = _expected_minimax_tp8_dense_and_moe_terms(preset, 1)
    routed_expert_params = 3 * preset.moe_intermediate_size * preset.hidden_size
    router_params = preset.num_moe_layers * preset.hidden_size * preset.num_experts
    for sat_prefix in ("Decode Saturated", "Spec Verify Saturated"):
        sat_entry = next(
            entry for entry in sweep.regimes if entry.label.startswith(sat_prefix)
        )
        sat_wl = specs.workload_spec_from_serialized(sat_entry.workload)
        sat_report = advisor.advise(preset, sat_wl, tpu7x_chip)
        sat_local_kv_heads = _expected_wide_dcp_local_kv_heads(
            preset.num_kv_heads, sat_wl.tp, sat_wl.dcp
        )
        sat_kv_bytes_per_tok = _expected_minimax_msa_kv_bytes_per_token(
            preset, preset.kv_dtype, sat_local_kv_heads
        )
        sat_batch_local = math.ceil(sat_wl.batch / sat_wl.dp)
        sat_experts_local = preset.num_experts // sat_wl.ep
        sat_static_bytes = (
            base_dense_params * constants.DTYPE_BYTES[preset.weight_dtype]
            + router_params * constants.BF16_BYTES
            + preset.num_moe_layers
            * sat_experts_local
            * routed_expert_params
            * constants.DTYPE_BYTES[preset.expert_dtype]
        )
        sat_kv_resident_bytes = (
            preset.num_layers
            * sat_batch_local
            * (sat_wl.context / sat_wl.dcp)
            * sat_kv_bytes_per_tok
        )
        expected_sat_hbm_gb = (sat_static_bytes + sat_kv_resident_bytes) / BYTES_PER_GB
        assert sat_entry.hbm_fits is False
        assert sat_report.hbm_fits is False
        assert sat_report.recommended_scope == "per_op"
        assert sat_report.hbm_capacity_gb == expected_hbm_cap_gb
        assert sat_report.hbm_used_gb == pytest.approx(
            expected_sat_hbm_gb, abs=hbm_used_tol_gb
        )
        assert expected_sat_hbm_gb > expected_hbm_cap_gb
        assert sat_report.hbm_used_gb > sat_report.hbm_capacity_gb

    sparse_attn = preset.sparse_attn
    assert sparse_attn is not None
    local_index_heads = math.ceil(sparse_attn.index_heads / TP_EP_8)
    assert local_index_heads == roofline.local_sparse_index_heads(sparse_attn, TP_EP_8)
    tp8_indexer_dims = float(
        (local_index_heads + sparse_attn.index_kv_heads) * sparse_attn.index_dim
    )
    assert tp8_indexer_dims == float(
        (
            roofline.local_sparse_index_heads(sparse_attn, TP_EP_8)
            + sparse_attn.index_kv_heads
        )
        * sparse_attn.index_dim
    )
    _assert_sparse_saturation_slopes(
        preset,
        indexer_width=float(local_index_heads * sparse_attn.index_dim),
    )
    base_dcp_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        context=CONTEXT_4K,
        tp=TP_EP_8,
        ep=TP_EP_8,
        dispatch_regime="zero_floor",
    )
    _assert_qsa_legacy_vpu_ops(preset, tpu7x_chip, base_dcp_workload)
    _assert_qsa_dcp_indexer_extra_hops(preset, tpu7x_chip, base_dcp_workload)


def test_minimax_msa_kv_bytes_hadamard_and_saturation() -> None:
    """Verify MSA KV bytes, Hadamard exact FLOPs, saturated HBM, and VPU ops."""
    preset = models.resolve_model_profile("minimax-m3.1-flash")
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    _assert_minimax_msa_kv_bytes_for_dtypes(preset, tpu7x_chip)
    for dcp_degree in (1, 2, DCP_4, DCP_8):
        expected_local_kv_heads = _expected_wide_dcp_local_kv_heads(
            preset.num_kv_heads, TP_EP_8, dcp_degree
        )
        assert (
            vmem.wide_dcp_kv_heads_per_rank(
                preset.num_kv_heads, TP_EP_8, dcp_degree, preset.dcp_span
            )
            == expected_local_kv_heads
        )
    _assert_minimax_hadamard_exact_deltas(preset, tpu7x_chip)
    _assert_minimax_saturated_hbm_and_msa_ops(preset, tpu7x_chip)


def test_minimax_wide_dcp_validation_comm_and_mesh_divisibility() -> None:
    """Verify Wide-DCP KV bytes, exact comm, and _dcp_divides_mesh negative cases."""
    preset = models.resolve_model_profile("minimax-m3.1-flash")
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")

    tp4_short_ctx_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=BATCH_8,
        context=CONTEXT_1K,
        tp=TP_4,
        dp=2,
        ep=TP_EP_8,
        dcp=1,
    )
    tp4_long_ctx_workload = replace(tp4_short_ctx_workload, context=CONTEXT_32K)
    tp4_delta_bytes = (
        advisor.advise(preset, tp4_long_ctx_workload, tpu7x_chip).hbm_used_gb
        - advisor.advise(preset, tp4_short_ctx_workload, tpu7x_chip).hbm_used_gb
    ) * BYTES_PER_GB
    tp4_local_batch = BATCH_8 // 2
    tp4_bytes_per_token = tp4_delta_bytes / (
        tp4_local_batch * preset.num_layers * (CONTEXT_32K - CONTEXT_1K)
    )
    tp4_local_kv_heads = _expected_wide_dcp_local_kv_heads(preset.num_kv_heads, TP_4, 1)
    expected_tp4_fp8_bytes = _expected_minimax_msa_kv_bytes_per_token(
        preset, "fp8", tp4_local_kv_heads
    )
    tp4_kv_byte_tol = (
        _hbm_diff_tolerance_gb()
        * BYTES_PER_GB
        / (tp4_local_batch * preset.num_layers * (CONTEXT_32K - CONTEXT_1K))
    )
    assert tp4_bytes_per_token == pytest.approx(
        expected_tp4_fp8_bytes, abs=tp4_kv_byte_tol
    )

    dcp1_report = advisor.advise(
        preset,
        advisor.WorkloadSpec(
            phase="decode",
            batch=BATCH_8,
            context=CONTEXT_4K,
            tp=TP_EP_8,
            ep=TP_EP_8,
            dcp=1,
        ),
        tpu7x_chip,
    )
    dcp4_report = advisor.advise(
        preset,
        advisor.WorkloadSpec(
            phase="decode",
            batch=BATCH_8,
            context=CONTEXT_4K,
            tp=TP_EP_8,
            ep=TP_EP_8,
            dcp=DCP_4,
        ),
        tpu7x_chip,
    )
    nh_local = math.ceil(preset.num_attention_heads / TP_EP_8)
    bytes_per_head_tok = float(constants.BF16_BYTES) * preset.head_dim + float(
        constants.FP32_BYTES
    ) * (preset.head_dim + constants.LSE_SCALARS_PER_HEAD)
    dcp_wire_bytes = (
        preset.num_attention_layers
        * (DCP_4 - 1)
        * BATCH_8
        * nh_local
        * bytes_per_head_tok
    )
    dcp_hops = round(math.log2(DCP_4))
    dcp_step_hops = (
        preset.num_attention_layers
        * constants.DCP_COLLECTIVES_PER_ATTN_LAYER
        * dcp_hops
    )
    expected_dcp_comm_delta_us = (
        dcp_wire_bytes / tpu7x_chip.ici_egress_bw_bytes_per_s
        + dcp_step_hops * tpu7x_chip.collective_latency_s
    ) * verdict.MICROSECONDS_PER_SECOND
    dcp4_comm_us = scope_by_name(dcp4_report, "per_op").comm_us
    dcp1_comm_us = scope_by_name(dcp1_report, "per_op").comm_us
    assert (dcp4_comm_us - dcp1_comm_us) == pytest.approx(
        expected_dcp_comm_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )

    invalid_tp_group_dcp_workload = advisor.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=CONTEXT_4K,
        tp=TP_EP_8,
        ep=TP_EP_8,
        pcp=PCP_2,
        dcp=DCP_16,
    )
    reasons, has_hard = vmem.collect_validation_reasons(
        preset, invalid_tp_group_dcp_workload, tpu7x_chip
    )
    assert has_hard is True
    assert "dcp_not_dividing_tp" in reasons
    with pytest.raises(errors.MegakernelConfigError, match="dcp_not_dividing_tp"):
        vmem.validate_advise_inputs(preset, invalid_tp_group_dcp_workload, tpu7x_chip)

    glm_profile = models.resolve_model_profile("glm-5.2")
    glm_wide_workload = advisor.WorkloadSpec(
        phase="prefill",
        batch=1,
        isl=CONTEXT_4K,
        tp=TP_EP_8,
        ep=TP_EP_8,
        pcp=PCP_2,
        dcp=DCP_16,
    )
    assert (
        "dcp_not_dividing_tp"
        not in vmem.collect_validation_reasons(
            glm_profile, glm_wide_workload, tpu7x_chip
        )[0]
    )

    non_dividing_replica_workload = advisor.WorkloadSpec(
        phase="decode",
        batch=TP_12,
        context=CONTEXT_4K,
        tp=TP_12,
        ep=TP_4,
        dcp=DCP_4,
    )
    non_dividing_reasons, non_dividing_hard = vmem.collect_validation_reasons(
        preset, non_dividing_replica_workload, tpu7x_chip
    )
    assert non_dividing_hard is True
    assert "dcp_not_dividing_tp" in non_dividing_reasons

    assert _dcp_divides_mesh(preset, TP_EP_8, DCP_4, 1) is True
    assert _dcp_divides_mesh(preset, TP_EP_8, DCP_8, 1) is True
    assert _dcp_divides_mesh(preset, TP_EP_8, DCP_16, PCP_2) is False
    assert _dcp_divides_mesh(preset, TP_12, DCP_4, 1) is False


def test_minimax_model_sources_and_report_include_expert_block_k() -> None:
    """Verify model_sources.dtypes and reports surface positive expert_block_k only."""
    minimax_sweep = advisor.advise_regimes("minimax-m3.1-flash", "tpu7x")
    expected_clause = f"expert_block_k={constants.NVFP4_BLOCK_K}"
    assert expected_clause in minimax_sweep.model_sources["dtypes"]
    assert expected_clause in text_format.format_regime_table(minimax_sweep)
    assert expected_clause in report.render_advisor_html(minimax_sweep)

    for omitted_slug in ("qwen3.5-397b", "deepseek-v4.1-flash"):
        omitted_sweep = advisor.advise_regimes(omitted_slug, "tpu7x")
        assert "expert_block_k=" not in omitted_sweep.model_sources["dtypes"]

    overridden_zero_profile = models.resolve_model_profile(
        "minimax-m3.1-flash", expert_dtype="bf16"
    )
    overridden_zero_sweep = advisor.advise_regimes(overridden_zero_profile, "tpu7x")
    assert "expert_block_k=" not in overridden_zero_sweep.model_sources["dtypes"]


def test_msa_forced_blocks_exceed_topk_and_explicit_zero_local_block() -> None:
    """Verify forced_blocks > topk sets MSA select_tokens and local_block=0 stays 0."""
    exceed_cfg = load_hf_snapshot_config("minimax-m3.1-flash")
    exceed_text = exceed_cfg["text_config"]
    assert isinstance(exceed_text, dict)
    exceed_sparse = exceed_text["sparse_attention_config"]
    assert isinstance(exceed_sparse, dict)
    block_size = _require_int(exceed_sparse, "sparse_block_size")
    init_blocks_10 = 10
    local_blocks_12 = 12
    topk_blocks_16 = 16
    exceed_sparse["sparse_init_block"] = init_blocks_10
    exceed_sparse["sparse_local_block"] = local_blocks_12
    exceed_sparse["sparse_topk_blocks"] = topk_blocks_16
    exceed_profile = models.parse_hf_config_profile(
        exceed_cfg, name="msa-forced-exceed"
    )
    assert exceed_profile.sparse_attn is not None
    expected_forced_blocks = init_blocks_10 + local_blocks_12
    assert (
        exceed_profile.sparse_attn.select_tokens == expected_forced_blocks * block_size
    )

    zero_local_cfg = load_hf_snapshot_config("minimax-m3.1-flash")
    zero_local_text = zero_local_cfg["text_config"]
    assert isinstance(zero_local_text, dict)
    zero_local_sparse = zero_local_text["sparse_attention_config"]
    assert isinstance(zero_local_sparse, dict)
    forced_init_4 = 4
    zero_local_sparse["sparse_init_block"] = forced_init_4
    zero_local_sparse["sparse_local_block"] = 0
    zero_local_sparse["sparse_topk_blocks"] = forced_init_4
    zero_local_profile = models.parse_hf_config_profile(
        zero_local_cfg, name="msa-zero-local"
    )
    assert zero_local_profile.sparse_attn is not None
    assert zero_local_profile.sparse_attn.select_tokens == forced_init_4 * block_size


def test_minimax_mixed_unpinned_moe_mode_matches_scratchpad_and_padding() -> None:
    """Verify unpinned MiniMax mixed regime aligns scratchpad bytes and MoE FLOPs."""
    profile = models.resolve_model_profile("minimax-m3.1-flash")
    sweep = advisor.advise_regimes(profile, "tpu7x")
    mixed_entry = next(
        entry
        for entry in sweep.regimes
        if entry.label.startswith("Mixed Decode+Prefill")
    )
    mixed_workload = replace(
        specs.workload_spec_from_serialized(mixed_entry.workload),
        moe_mode="masked_on_chip",
        moe_mode_explicit=False,
    )
    unpinned_report = advisor.advise(profile, mixed_workload, "tpu7x")
    rec_scope = scope_by_name(unpinned_report, unpinned_report.recommended_scope)
    expected_bytes = vmem.compute_per_token_vmem_bytes(
        profile,
        mixed_workload,
        moe_mode_override=unpinned_report.recommended_moe_mode,
    )["total_per_token_bytes"]
    assert unpinned_report.per_token_vmem_bytes == expected_bytes

    pinned_report = advisor.advise(
        profile,
        replace(
            mixed_workload,
            moe_mode=unpinned_report.recommended_moe_mode,
            moe_mode_explicit=True,
        ),
        "tpu7x",
    )
    pinned_scope = scope_by_name(pinned_report, pinned_report.recommended_scope)
    assert rec_scope.moe_flop_factor == pytest.approx(
        pinned_scope.moe_flop_factor, rel=0.0, abs=1e-9
    )
    assert pinned_report.per_token_vmem_bytes == unpinned_report.per_token_vmem_bytes


def test_minimax_verify_core_readiness_and_batch_scaling() -> None:
    """Verify MiniMax verify core blockers, active tokens, and whole-step benefit."""
    preset = models.resolve_model_profile("minimax-m3.1-flash")
    verify_workload = advisor.WorkloadSpec(
        phase="verify",
        batch=BATCH_8,
        spec_tokens=SPEC_TOKENS_7,
        context=CONTEXT_8K,
        tp=TP_EP_8,
        ep=TP_EP_8,
        dcp=DCP_4,
        batch_explicit=True,
    )
    verify_report = advisor.advise(preset, verify_workload, "tpu7x")
    assert verify_report.hbm_fits is True
    assert verify_report.core_support == "outside_core_limits"
    assert verify_report.core_ready is False
    assert verify_report.core_ready_scope == "per_op"
    for expected_blocker in ("family_not_in_core", "dtype_not_in_core"):
        assert expected_blocker in verify_report.core_blockers
    assert verify_report.active_tokens == BATCH_8 * (SPEC_TOKENS_7 + 1)
    assert verify_report.recommended_scope == "whole_step"


def _assert_preset_identity_overrides_match_report(
    preset_slug: str,
    tpu7x_chip: advisor.ChipSpec,
) -> None:
    """Assert every single-flag dtype identity override yields an identical report."""
    base = models.resolve_model_profile(preset_slug)
    workload = build_preset_workload(preset_slug, "decode", use_decode_layout=True)
    base_json = json.dumps(
        advisor.advise(base, workload, tpu7x_chip).to_dict(), sort_keys=True
    )
    cases: list[tuple[str, models.ModelProfile]] = [
        (
            "weight_dtype",
            models.resolve_model_profile(preset_slug, weight_dtype=base.weight_dtype),
        ),
        (
            "expert_dtype",
            models.resolve_model_profile(preset_slug, expert_dtype=base.expert_dtype),
        ),
        (
            "act_dtype",
            models.resolve_model_profile(preset_slug, act_dtype=base.act_dtype),
        ),
        (
            "kv_dtype",
            models.resolve_model_profile(preset_slug, kv_dtype=base.kv_dtype),
        ),
        (
            "state_dtype",
            models.resolve_model_profile(preset_slug, state_dtype=base.state_dtype),
        ),
    ]
    if base.expert_act_dtype:
        cases.append(
            (
                "expert_act_dtype",
                models.resolve_model_profile(
                    preset_slug, expert_act_dtype=base.expert_act_dtype
                ),
            )
        )
    for flag_name, overridden in cases:
        assert overridden == base, f"{preset_slug}: {flag_name}"
        assert overridden.dtype_source == base.dtype_source
        overridden_json = json.dumps(
            advisor.advise(overridden, workload, tpu7x_chip).to_dict(), sort_keys=True
        )
        assert overridden_json == base_json, f"{preset_slug}: {flag_name}"


def test_minimax_mxfp8_block_k_and_six_preset_identity_invariance() -> None:
    """Verify MiniMax MXFP8 block-k and all-6 preset identity-override invariance."""
    assert "minimax-m3.1-flash" in models.MODEL_PRESETS
    preset = models.resolve_model_profile("minimax-m3.1-flash")
    parsed = models.parse_hf_config_profile(
        load_hf_snapshot_config("minimax-m3.1-flash"),
        name="minimax-m3.1-flash",
    )
    ignored_fields = {"name", "dtype_source"}
    for profile_field in dataclasses.fields(models.ModelProfile):
        if profile_field.name in ignored_fields:
            continue
        assert getattr(preset, profile_field.name) == getattr(
            parsed, profile_field.name
        )
    assert preset.weight_dtype == "fp8"
    assert preset.weight_block_k == constants.MXFP8_BLOCK_K
    assert preset.expert_dtype == "nvfp4"
    assert preset.expert_weight_block_k == constants.NVFP4_BLOCK_K
    assert preset.sparse_attn is not None
    assert preset.sparse_attn.kind == "msa"

    six_presets = (
        "qwen3.5-397b",
        "kimi-k3",
        "glm-5.2",
        "qwen3.8-flash-next",
        "deepseek-v4.1-flash",
        "minimax-m3.1-flash",
    )
    assert set(six_presets).issubset(models.MODEL_PRESETS)
    tpu7x_chip = advisor.resolve_chip_spec("tpu7x")
    for preset_slug in six_presets:
        _assert_preset_identity_overrides_match_report(preset_slug, tpu7x_chip)
