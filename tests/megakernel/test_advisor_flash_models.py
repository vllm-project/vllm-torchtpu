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

Covers Query-Selected Sparse Attention (QSA), HyperConnection (HC), and
Per-Layer Embedding (PLE) presets, tolerances, and scaling contracts.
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
    scope_by_name,
)
from tests.megakernel.test_advisor_specs import RUNTIME_DTYPE_OVERRIDES
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    constants,
    models,
    roofline,
    specs,
    verdict,
    vmem,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

TP_EP_8 = 8
DCP_4 = 4
CONTEXT_4K = 4096
CONTEXT_32K = 32768
CONTEXT_128K = 131072
BATCH_8 = 8
BATCH_64 = 64
MAX_ROWS_64 = 64
SPEC_TOKENS_3 = 3
EXPERT_BLOCK_K_128 = 128
PREFILL_PP_8 = 8
PREFILL_WINDOW_8K = 8192
LAT_LO_US = 100.0
LAT_HI_US = 200.0
STREAM_BUFFER_COUNT = 4
LOWRANK_SCRATCH_COUNT = 2
PER_OP_RESIDUAL_PASSES = 4
WHOLE_STEP_RESIDUAL_PASSES = 2
BYTES_PER_MB = 1e6
BOUND_SUM_TOL_FACTOR = 3.0
LAT_SLOPE_TOL_FACTOR = 4.0


@dataclass(frozen=True)
class FlashSweepExpectation:
    """Expected deployment layout, sweep entries, and CLI parity per Flash preset."""

    decode_axes: tuple[int, int, int, int]
    saturation_axes: tuple[int, int, int]
    saturation_dp: int
    prefill_pp: int
    prefill_host_table_overrides: tuple[tuple[str, bool], ...]
    prefill_window: int
    cli_args: tuple[str, ...]
    cli_workload: advisor.WorkloadSpec


FLASH_PRESET_ALIASES: dict[str, tuple[str, ...]] = {
    "qwen3.8-flash-next": ("qwen3.8-flash", "qwen3.8-flash-next-fp8"),
}

FLASH_SWEEP_EXPECTATIONS: dict[str, FlashSweepExpectation] = {
    "qwen3.8-flash-next": FlashSweepExpectation(
        decode_axes=(TP_EP_8, TP_EP_8, DCP_4, 3),
        saturation_axes=(2, 4, TP_EP_8),
        saturation_dp=4,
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
    )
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
    layer_types = text_config["layer_types"]
    assert isinstance(layer_types, list)
    expected_num_layers = _require_int(text_config, "num_hidden_layers")
    expected_num_linear_layers = sum(
        1 for layer_type in layer_types if layer_type == "linear_attention"
    )
    expected_num_attention_layers = sum(
        1 for layer_type in layer_types if layer_type == "full_attention"
    )
    assert expected_num_linear_layers + expected_num_attention_layers == (
        expected_num_layers
    )
    assert preset.num_layers == expected_num_layers
    assert preset.num_linear_layers == expected_num_linear_layers
    assert preset.num_attention_layers == expected_num_attention_layers
    assert preset.hidden_size == _require_int(text_config, "hidden_size")
    assert preset.intermediate_size == int(str(text_config.get("intermediate_size", 0)))
    assert preset.num_attention_heads == _require_int(
        text_config, "num_attention_heads"
    )
    assert preset.num_kv_heads == _require_int(text_config, "num_key_value_heads")
    assert preset.head_dim == _require_int(text_config, "head_dim")
    assert preset.num_experts == _require_int(text_config, "num_experts")
    assert preset.top_k == _require_int(text_config, "num_experts_per_tok")
    assert preset.moe_intermediate_size == _require_int(
        text_config, "moe_intermediate_size"
    )
    assert preset.shared_expert_intermediate_size == _require_int(
        text_config, "shared_expert_intermediate_size"
    )
    assert preset.num_moe_layers == expected_num_layers


def _assert_snapshot_dtypes_match_preset(
    preset: advisor.ModelProfile,
    preset_slug: str,
    text_config: Mapping[str, object],
    quant_config: Mapping[str, object],
) -> None:
    """Assert preset gate, quantization, and runtime dtypes match HF snapshot."""
    output_gate_text = str(text_config.get("output_gate_type") or "").strip().lower()
    expected_has_attn_gate = output_gate_text not in ("", "none", "null", "false")
    assert preset.has_attn_output_gate is expected_has_attn_gate

    expected_model_dtype = constants.canonical_kv_dtype(str(text_config["dtype"]))
    expected_expert_dtype = str(quant_config["quant_method"]).lower()
    expected_expert_act_dtype = (
        expected_expert_dtype
        if str(quant_config.get("activation_scheme", "")).lower() == "dynamic"
        else ""
    )
    weight_block_size = quant_config["weight_block_size"]
    assert isinstance(weight_block_size, list)
    quant_block_k = int(weight_block_size[-1])
    dense_unquantized = expected_model_dtype != expected_expert_dtype
    expected_weight_block_k = 0 if dense_unquantized else quant_block_k
    expected_expert_block_k = quant_block_k if dense_unquantized else None
    expected_runtime_overrides = RUNTIME_DTYPE_OVERRIDES[preset_slug]

    assert preset.weight_dtype == expected_model_dtype
    assert preset.expert_dtype == expected_expert_dtype
    assert preset.act_dtype == expected_model_dtype
    assert preset.expert_act_dtype == expected_expert_act_dtype
    assert preset.kv_dtype == expected_runtime_overrides["kv_dtype"]
    assert preset.state_dtype == expected_runtime_overrides["state_dtype"]
    assert preset.weight_block_k == expected_weight_block_k
    assert preset.expert_weight_block_k == expected_expert_block_k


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
    _assert_snapshot_dtypes_match_preset(preset, preset_slug, text_config, quant_config)


@pytest.mark.parametrize("preset_slug", FLASH_PRESET_SLUGS)
def test_flash_sparse_attention_specs(preset_slug: str) -> None:
    """Verify sparse attention indexer geometry and compression match snapshot."""
    text_config = _load_snapshot_text_config(preset_slug)
    preset = models.resolve_model_profile(preset_slug)
    assert preset.sparse_attn is not None
    assert preset.sparse_attn.kind == "qsa"
    assert preset.sparse_attn.select_tokens == _expected_qsa_select_tokens(text_config)
    assert preset.sparse_attn.index_heads == _require_int(
        text_config, "indexer_n_heads"
    )
    assert preset.sparse_attn.index_kv_heads == _require_int(
        text_config, "indexer_kv_heads"
    )
    assert preset.sparse_attn.index_dim == _require_int(text_config, "indexer_head_dim")
    assert preset.sparse_attn.index_compress_ratio == _require_int(
        text_config, "indexer_compress_ratio"
    )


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
    assert deployment.saturation is not None
    assert (
        deployment.saturation.tp,
        deployment.saturation.dp,
        deployment.saturation.ep,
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

    saturation_entry = next(
        entry for entry in sweep.regimes if entry.label.startswith("Decode Saturated")
    )
    assert saturation_entry.workload["batch"] == constants.SATURATION_BATCH_CAP

    exit_code = advisor.main(list(expected.cli_args))
    assert exit_code == 0
    cli_payload = json.loads(capsys.readouterr().out)
    api_report = advisor.advise(preset_slug, expected.cli_workload, "tpu7x")
    assert cli_payload == json.loads(json.dumps(api_report.to_dict()))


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
        replace(preset, sparse_attn=None, layer_families=())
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
    expected_pre_slope = (
        2.0
        * BATCH_8
        * preset.num_attention_layers
        * (attention_width + indexer_width)
        / tpu7x_chip.bf16_flops_per_s
        * verdict.MICROSECONDS_PER_SECOND
    )
    expected_post_slope = (
        2.0
        * BATCH_8
        * preset.num_attention_layers
        * indexer_width
        / tpu7x_chip.bf16_flops_per_s
        * verdict.MICROSECONDS_PER_SECOND
    )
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
    expected_slope_ratio = indexer_width / (attention_width + indexer_width)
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
