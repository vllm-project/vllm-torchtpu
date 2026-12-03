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
"""Specifications and profile tests for the TPU megakernel advisor."""

from __future__ import annotations

import ast
import copy
import dataclasses
import itertools
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import jax.numpy as jnp
import pytest
from jax.experimental.pallas import tpu as pltpu

from tests.megakernel.advisor_test_helpers import (
    HF_CONFIG_DIR,
    ROUND_HALF_UNIT_US,
    UNBOUNDED_RATE,
    load_all_hf_snapshots,
    load_hf_snapshot,
    load_hf_snapshot_config,
    load_preset_hf_snapshots,
    scope_by_name,
)
from vllm_torchtpu import tpu_info
from vllm_torchtpu.megakernel import advisor
from vllm_torchtpu.megakernel.advisor import (
    chips,
    cli,
    constants,
    models,
    roofline,
    specs,
    verdict,
)
from vllm_torchtpu.megakernel.advisor.models import _resolve_linear_schedule
from vllm_torchtpu.megakernel.core import errors
from vllm_torchtpu.megakernel.core import exec_spec as core_exec_spec
from vllm_torchtpu.megakernel.core.dma import vmem as core_vmem
from vllm_torchtpu.megakernel.core.profiles import default as core_default_profiles
from vllm_torchtpu.megakernel.core.runtime import constants as core_rt_constants

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

SOURCE_PREFIXES = ("FACT:", "DERIVED:", "ASSUMED:", "CHOSEN:")


SHIPPED_PRESET_COUNT = 6
NEGATIVE_CONTROL_SNAPSHOTS = frozenset({"kimi-k3.1-pro", "qwen3.8-2.4t", "deepseek-v3"})


def _supports_hf_config(raw_config: Mapping[str, object]) -> None:
    """Validate that an HF config mapping parses cleanly and matches a preset."""
    models.model_profile_from_hf_config(raw_config, name="model")


@pytest.mark.parametrize("megacore_kw", [{}, {"megacore": False}])
def test_tpu7x_single_core_defaults(megacore_kw: dict[str, bool]) -> None:
    """Verify TPU v7x resolves to single-core defaults regardless of megacore=False."""
    chip_spec = chips.resolve_chip_spec("tpu7x", **megacore_kw)
    assert chip_spec.name == "tpu7x"
    expected_devices, expected_cores = 2, 1
    assert chip_spec.devices_per_chip == expected_devices
    assert chip_spec.cores_per_device == expected_cores
    expected_usable_vmem = 62 * (1 << 20)
    expected_capacity_vmem = 64 * (1 << 20)
    assert chip_spec.vmem_usable_bytes == expected_usable_vmem
    assert chip_spec.vmem_capacity_bytes == expected_capacity_vmem


def test_auto_chip_detect_tpu7x_two_cores_per_chip_no_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `--chip auto` delegates to `tpu_info` without claiming PJRT."""
    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: "v7x-8")
    chip_spec = chips.resolve_chip_spec("auto")
    assert chip_spec.name == "tpu7x"
    assert chip_spec.cores_per_device == 1
    expected_devices = 2
    assert chip_spec.devices_per_chip == expected_devices

    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: "v6e-8")
    v6e_spec = chips.resolve_chip_spec("auto")
    assert v6e_spec.name == "v6e"
    assert v6e_spec.cores_per_device == 1
    assert v6e_spec.devices_per_chip == 1

    def _fail_get_chip_version(
        _accelerator_type: str | None = None,
    ) -> pltpu.ChipVersion:
        """Fail if get_chip_version runs when get_tpu_type returns empty."""
        pytest.fail("get_chip_version must not run on non-TPU hosts")

    monkeypatch.setattr(tpu_info, "get_chip_version", _fail_get_chip_version)
    for empty_type in (None, ""):
        monkeypatch.setattr(tpu_info, "get_tpu_type", lambda val=empty_type: val)
        with pytest.raises(chips.UnsupportedChipError, match="requires TPU"):
            chips.resolve_chip_spec("auto")

    with pytest.raises(errors.MegakernelConfigError, match="Megacore"):
        chips.resolve_chip_spec("tpu7x", megacore=True)


@pytest.mark.parametrize(
    "bad_tpu_type",
    [
        "v99-8",
        "unknown-4",
        "v7x_bogus-8",
        "v17x-8",
        "foo7x-8",
        "7xpro-16",
        "   ",
    ],
)
def test_auto_chip_rejects_unrecognized_tpu_type(
    monkeypatch: pytest.MonkeyPatch,
    bad_tpu_type: str,
) -> None:
    """Verify chip='auto' fails closed when tpu_info falls back on unknown types."""
    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: bad_tpu_type)
    expected_match = "requires TPU" if not bad_tpu_type.strip() else "Unrecognized TPU"
    with pytest.raises(chips.UnsupportedChipError, match=expected_match):
        chips.resolve_chip_spec("auto")


def test_all_preset_chips_load() -> None:
    """Verify all built-in chip specs load and have valid physical parameters."""
    for name in ("tpu7x", "v6e"):
        chip_spec = chips.resolve_chip_spec(name)
        assert chip_spec.vmem_capacity_bytes > 0
        assert chip_spec.hbm_capacity_bytes > 0
        assert chip_spec.hbm_bw_bytes_per_s > 0
        assert chip_spec.bf16_flops_per_s > 0

    for name in ("v5p", "v5e", "v4"):
        with pytest.raises(chips.UnsupportedChipError):
            chips.resolve_chip_spec(name)


def test_resolve_chip_spec_unknown_raises() -> None:
    """Verify resolving an unknown chip name raises MegakernelConfigError."""
    with pytest.raises(errors.MegakernelConfigError, match="Unknown chip="):
        chips.resolve_chip_spec("nonexistent_chip_xyz")


def test_shipped_presets_geometry_families_and_sources() -> None:
    """Verify shipped presets resolve, price all families, and cite HF configs."""
    assert len(models.MODEL_PRESETS) == SHIPPED_PRESET_COUNT
    allowed_families = specs.SUPPORTED_ONCHIP_FAMILIES | specs.STRUCTURAL_LAYER_TAGS
    for slug in models.MODEL_PRESETS:
        profile = models.resolve_model_profile(slug)
        assert profile.name == slug
        assert profile.num_layers > 0
        assert profile.hidden_size > 0
        assert profile.num_attention_heads > 0
        unmodeled = [
            fam for fam in profile.layer_families if fam not in allowed_families
        ]
        assert unmodeled == [], f"{slug} has unpriced families: {unmodeled}"
        source = models.MODEL_PRESET_SOURCES[slug]
        assert source.startswith("HuggingFace "), f"{slug}: {source}"
        assert source.endswith("config.json"), f"{slug}: {source}"
        assert "/" in source, f"{slug}: missing org/repo in {source}"


@pytest.mark.parametrize("preset_slug", sorted(models.MODEL_PRESETS))
def test_authentic_hf_snapshots_autodiscovery_and_lock_in(preset_slug: str) -> None:
    """Verify authentic HF snapshots match preset geometry, dtypes, and families."""
    snapshot = load_preset_hf_snapshots()[preset_slug]["config"]
    assert isinstance(snapshot, dict)
    preset = models.MODEL_PRESETS[preset_slug]
    profile = models.model_profile_from_hf_config(snapshot)
    assert profile.name == preset_slug
    assert profile.num_layers == preset.num_layers
    assert (
        profile.num_attention_layers + profile.num_linear_layers == profile.num_layers
    )
    assert profile.num_linear_layers == preset.num_linear_layers
    assert profile.num_moe_layers == preset.num_moe_layers
    assert profile.num_experts == preset.num_experts
    assert profile.num_indexer_layers == preset.num_indexer_layers
    assert profile.weight_dtype == preset.weight_dtype
    assert profile.expert_dtype == preset.expert_dtype
    assert profile.intermediate_size == preset.intermediate_size
    assert profile.has_attn_output_gate is preset.has_attn_output_gate
    assert profile.weight_block_k == preset.weight_block_k
    assert profile.expert_weight_block_k == preset.expert_weight_block_k
    if profile.num_linear_layers > 0:
        expected_state_dtype = RUNTIME_DTYPE_OVERRIDES[preset_slug]["state_dtype"]
        assert profile.state_dtype == expected_state_dtype
        assert profile.state_dtype == preset.state_dtype
    if models.has_dsa_profile(profile):
        assert "dsa" in profile.layer_families


def test_preset_models_json_schema() -> None:
    """Verify models.json and deployments.json load and conform to schema."""
    presets_dir = Path(models.__file__).resolve().parent / "data" / "presets"
    models_json = presets_dir / "models.json"
    deployments_json = presets_dir / "deployments.json"
    assert models_json.is_file()
    assert deployments_json.is_file()
    models_data = json.loads(models_json.read_text(encoding="utf-8"))
    assert "presets" in models_data
    assert len(models_data["presets"]) == SHIPPED_PRESET_COUNT
    for moe_slug in (
        "qwen3.5-397b",
        "kimi-k3",
        "glm-5.2",
        "qwen3.8-flash-next",
        "deepseek-v4.1-flash",
        "minimax-m3.1-flash",
    ):
        assert models_data["presets"][moe_slug]["moe_intermediate_size"] > 0
    deployments_data = json.loads(deployments_json.read_text(encoding="utf-8"))
    assert "deployments" in deployments_data


def test_hf_snapshot_accepts_injected_paths(tmp_path: Path) -> None:
    """Verify HF snapshot path-injection helper resolves cached config.json."""
    qwen_cfg = load_hf_snapshot_config("qwen3.5-397b")
    hf_home = tmp_path / "hf_home"
    repo_dir = hf_home / "hub" / "models--testorg--testmodel"
    snap_dir = repo_dir / "snapshots" / "abc123rev"
    snap_dir.mkdir(parents=True)
    cfg_file = snap_dir / "config.json"
    cfg_file.write_text(json.dumps(qwen_cfg), encoding="utf-8")
    ref_main = repo_dir / "refs" / "main"
    ref_main.parent.mkdir(parents=True, exist_ok=True)
    ref_main.write_text("abc123rev\n", encoding="utf-8")

    resolved = models.resolve_hf_snapshot_config("testorg/testmodel", hf_home=hf_home)
    assert resolved == cfg_file
    profile = models.resolve_model_profile(resolved)
    assert profile.name == "qwen3.5-397b"
    assert profile.num_layers == models.MODEL_PRESETS["qwen3.5-397b"].num_layers


def test_peak_flops_all_dtypes_and_subchannel_parsing() -> None:
    """Verify peak_flops across all DTYPE_BYTES entries, unknown dtypes, and quant."""
    tpu7x_spec = chips.resolve_chip_spec("tpu7x")
    v6e_spec = chips.resolve_chip_spec("v6e")

    fp8_aliases = ("fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2")
    fp4_aliases = ("nvfp4", "mxfp4", "fp4")
    bf16_aliases = ("bf16", "fp16")
    for chip_spec in chips.BUILTIN_CHIP_SPECS.values():
        for dtype_name in constants.DTYPE_BYTES:
            if dtype_name in fp8_aliases or dtype_name in fp4_aliases:
                assert (
                    chip_spec.peak_flops(dtype_name, "fp8") == chip_spec.fp8_flops_per_s
                )
                assert (
                    chip_spec.peak_flops(dtype_name, "bf16")
                    == chip_spec.bf16_flops_per_s
                )
            elif dtype_name in ("int8", "int4"):
                assert chip_spec.peak_flops(dtype_name) == chip_spec.int8_flops_per_s
                assert (
                    chip_spec.peak_flops(dtype_name, "fp8") == chip_spec.fp8_flops_per_s
                )
            elif dtype_name in bf16_aliases:
                assert chip_spec.peak_flops(dtype_name) == chip_spec.bf16_flops_per_s
            elif dtype_name == "fp32":
                assert chip_spec.peak_flops(dtype_name) == pytest.approx(
                    constants.FP32_TO_BF16_FLOPS_RATIO * chip_spec.bf16_flops_per_s
                )
    assert (
        tpu7x_spec.peak_flops(" fp8_e4m3fn ", " fp8_e5m2 ")
        == tpu7x_spec.fp8_flops_per_s
    )
    assert v6e_spec.peak_flops("int4") == v6e_spec.int8_flops_per_s
    for bad_weight, bad_act in (("fp7", None), ("fp8", "fp7")):
        with pytest.raises(errors.MegakernelConfigError):
            tpu7x_spec.peak_flops(bad_weight, bad_act)

    subchannel_cfg = load_hf_snapshot_config("qwen3.5-397b")
    subchannel_cfg["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "activation_scheme": "none",
    }
    subchannel_profile = models.model_profile_from_hf_config(subchannel_cfg)
    expected_block_k = 128
    assert subchannel_profile.weight_block_k == expected_block_k
    assert subchannel_profile.act_dtype == "bf16"
    assert subchannel_profile.weight_dtype == "fp8"

    awq_cfg = load_hf_snapshot_config("qwen3.5-397b")
    awq_cfg["quantization_config"] = {"quant_method": "awq", "bits": 4}
    with pytest.raises(models.UnsupportedArchitectureError):
        models.parse_hf_config_profile(awq_cfg, name="q35-awq")


def test_chip_sources_cover_every_field() -> None:
    """Verify every built-in ChipSpec value field has a prefixed source entry."""
    skip = {"name", "topologies", "sources"}
    value_fields = {f.name for f in dataclasses.fields(chips.ChipSpec)} - skip
    for name, spec in chips.BUILTIN_CHIP_SPECS.items():
        assert spec.sources is not None, f"{name} missing sources"
        assert value_fields <= set(spec.sources.keys()), (
            f"{name} missing field sources: {value_fields - set(spec.sources.keys())}"
        )
        for key in value_fields:
            src_val = spec.sources[key]
            assert src_val.startswith(SOURCE_PREFIXES), (
                f"{name}.{key} source missing class prefix: {src_val!r}"
            )


def test_dense_prefix_derives_dense_prefix_moe_family() -> None:
    """Verify dense_prefix_moe is derived iff 0 < moe_layers < num_layers."""
    for preset_name, payload in load_preset_hf_snapshots().items():
        config_obj = payload["config"]
        assert isinstance(config_obj, dict)
        model_profile = models.model_profile_from_hf_config(config_obj)
        expected_dense_prefix = (
            0 < model_profile.num_moe_layers < model_profile.num_layers
        )
        assert (
            "dense_prefix_moe" in model_profile.layer_families
        ) is expected_dense_prefix, (
            f"{preset_name}: layer_families={model_profile.layer_families}"
        )


def test_load_measurements_bundled_uses_requested_chip() -> None:
    """Verify load_measurements('bundled', chip_name=...) uses requested chip."""
    tpu7x_measurements = specs.load_measurements("bundled", chip_name="tpu7x")
    assert tpu7x_measurements.source_kind == "architectural_prior"
    with pytest.raises(errors.MegakernelConfigError, match="v6e"):
        specs.load_measurements("bundled", chip_name="v6e")


def test_load_measurements_rejects_mismatched_source_chip(tmp_path: Path) -> None:
    """Verify measurements with a different source.chip fail with config error."""
    v6e_file = tmp_path / "v6e_measurements.json"
    v6e_file.write_text(
        json.dumps(
            {
                "schema": constants.MEASUREMENTS_SCHEMA,
                "source": {"kind": "perfetto", "file": "v6e.json", "chip": "v6e"},
                "launch_gap_us": {"p50": 2.0, "p90": 3.0, "n": 10},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(errors.MegakernelConfigError, match="v6e"):
        specs.load_measurements(v6e_file, chip_name="tpu7x")
    v6e_loaded = specs.load_measurements(v6e_file, chip_name="v6e")
    with pytest.raises(errors.MegakernelConfigError, match="v6e"):
        specs.load_measurements(v6e_loaded, chip_name="tpu7x")


def test_load_measurements_accepts_matching_chip_aliases_and_records_source_chip() -> (
    None
):
    """Verify alias-equivalent source.chip loads and populates source_chip."""
    alias_loaded = specs.load_measurements(
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "source": {"kind": "perfetto", "file": "alias.json", "chip": "7x"},
        },
        chip_name="tpu7x",
    )
    assert alias_loaded.source_chip == "7x"
    omitted_loaded = specs.load_measurements(
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "source": {"kind": "xplane", "file": "legacy.pb"},
        },
        chip_name="v6e",
    )
    assert omitted_loaded.source_chip == ""


def test_hf_config_geometry_validation_fails_closed() -> None:
    """Verify invalid geometry, int parsing, linear counts, and dtypes fail closed."""
    bad_kv_cfg = load_hf_snapshot_config("qwen3.5-397b")
    bad_kv_text = bad_kv_cfg["text_config"]
    assert isinstance(bad_kv_text, dict)
    bad_kv_text["num_key_value_heads"] = 64
    with pytest.raises(models.UnsupportedArchitectureError, match="num_kv_heads"):
        models.model_profile_from_hf_config(bad_kv_cfg)

    bad_head_cfg = load_hf_snapshot_config("qwen3.5-397b")
    bad_head_text = bad_head_cfg["text_config"]
    assert isinstance(bad_head_text, dict)
    bad_head_text["head_dim"] = 6
    with pytest.raises(models.UnsupportedArchitectureError, match="head_dim"):
        models.model_profile_from_hf_config(bad_head_cfg)

    bad_int_cfg = load_hf_snapshot_config("qwen3.5-397b")
    bad_int_text = bad_int_cfg["text_config"]
    assert isinstance(bad_int_text, dict)
    bad_int_text["num_hidden_layers"] = "sixty"
    with pytest.raises(models.UnsupportedArchitectureError, match="Invalid integer"):
        models.model_profile_from_hf_config(bad_int_cfg)

    for preset_slug in models.MODEL_PRESETS:
        with pytest.raises(
            errors.MegakernelConfigError, match="Unsupported weight_dtype"
        ):
            models.resolve_model_profile(preset_slug, weight_dtype="fp7")

    with pytest.raises(errors.MegakernelConfigError, match="num_linear_layers"):
        models.finalize_model_profile(
            dataclasses.replace(
                models.MODEL_PRESETS["qwen3.5-397b"],
                num_layers=10,
                num_linear_layers=15,
            )
        )


def test_fail_closed_spec_loaders_and_specs_bounds() -> None:
    """Verify measurements, RingPlan, and EfficiencySpec bounds fail closed."""
    with pytest.raises(errors.MegakernelConfigError, match="numeric"):
        specs.load_measurements(
            {
                "schema": constants.MEASUREMENTS_SCHEMA,
                "launch_gap_us": {"p50": "not-a-float"},
            }
        )

    with pytest.raises(errors.MegakernelConfigError, match=r"RingPlan\.dense_slots"):
        specs.RingPlan(dense_slots=0)

    with pytest.raises(errors.MegakernelConfigError, match=r"EfficiencySpec\.eta_hbm"):
        specs.EfficiencySpec(eta_hbm=1.5)


def _extract_assign_names(node: ast.stmt) -> list[str]:
    """Return assigned top-level variable names from an AST statement."""
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


def test_no_private_underscore_module_constants() -> None:
    """Verify advisor Python modules define zero private `_`-prefixed constants."""
    advisor_dir = Path(models.__file__).resolve().parent
    offenders = [
        f"{py_path.name}:{name}"
        for py_path in sorted(advisor_dir.glob("*.py"))
        for node in ast.parse(
            py_path.read_text(encoding="utf-8"), filename=str(py_path)
        ).body
        for name in _extract_assign_names(node)
        if name.startswith("_") and not name.startswith("__")
    ]
    assert offenders == [], f"Found private module constants: {offenders}"


def test_unlisted_model_type_fails_closed() -> None:
    """Verify unlisted model_type fails closed with UnsupportedArchitectureError."""
    with pytest.raises(
        models.UnsupportedArchitectureError, match="Unsupported architecture"
    ):
        models.model_profile_from_hf_config(
            {
                "model_type": "unlisted_custom_architecture",
                "num_hidden_layers": 4,
                "hidden_size": 256,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 64,
            }
        )


def test_dtype_source_provenance_and_default_fallback() -> None:
    """Verify dtype_source provenance across presets, quant_config, and defaults."""
    qwen_profile = models.resolve_model_profile("qwen3.5-397b")
    assert qwen_profile.dtype_source == "preset (qwen3.5-397b)"

    flag_profile = models.resolve_model_profile("qwen3.5-397b", weight_dtype="bf16")
    assert flag_profile.dtype_source == "flag (weight_dtype, expert_dtype)"
    assert flag_profile.weight_dtype == "bf16"

    qwen_cfg = load_hf_snapshot_config("qwen3.5-397b")
    quant_profile = models.model_profile_from_hf_config(qwen_cfg)
    assert quant_profile.dtype_source == "quantization_config"

    cfg_bare = load_hf_snapshot_config("qwen3.5-397b")
    cfg_bare.pop("quantization_config", None)
    bare_text = cfg_bare["text_config"]
    assert isinstance(bare_text, dict)
    bare_text.pop("dtype", None)
    bare_text.pop("torch_dtype", None)
    bare_profile = models.parse_hf_config_profile(cfg_bare, name="q35")
    assert (
        bare_profile.dtype_source == "default (bf16 fallback; no quantization_config)"
    )
    with pytest.raises(models.UnsupportedArchitectureError):
        models.model_profile_from_hf_config(cfg_bare)

    cfg_torch_dt = copy.deepcopy(cfg_bare)
    torch_text = cfg_torch_dt["text_config"]
    assert isinstance(torch_text, dict)
    torch_text["torch_dtype"] = "bfloat16"
    torch_dtype_profile = models.parse_hf_config_profile(cfg_torch_dt, name="q35")
    assert (
        torch_dtype_profile.dtype_source
        == "default (torch_dtype; no quantization_config)"
    )
    with pytest.raises(models.UnsupportedArchitectureError):
        models.model_profile_from_hf_config(cfg_torch_dt)


def test_hf_config_autodiscovery_glm_moe_dsa_indexer_schedule() -> None:
    """Verify glm_moe_dsa HF config parses DSA dimensions, schedules, and errors."""
    glm_config = copy.deepcopy(load_preset_hf_snapshots()["glm-5.2"]["config"])
    assert isinstance(glm_config, dict)
    num_layers = int(glm_config["num_hidden_layers"])
    num_full_indexers = 21

    profile = models.model_profile_from_hf_config(glm_config, name="glm-5.2-hf")
    assert profile.name == "glm-5.2"
    assert models.has_dsa_profile(profile)
    assert profile.num_indexer_layers == num_full_indexers
    assert profile.index_topk == glm_config["index_topk"]
    assert profile.index_head_dim == glm_config["index_head_dim"]
    assert profile.index_n_heads == glm_config["index_n_heads"]
    assert "dsa" in profile.layer_families
    assert "dsa" in specs.SUPPORTED_ONCHIP_FAMILIES
    assert not profile.is_periodic
    for head_dim, expected_record_bytes in (
        (0, 0),
        (64, 68),
        (128, 132),
        (129, 132),
        (256, 260),
    ):
        assert models.indexer_record_bytes(head_dim) == expected_record_bytes

    numeric_config = copy.deepcopy(glm_config)
    numeric_config.pop("indexer_types", None)
    numeric_config["index_topk_pattern"] = [1] * num_full_indexers + [0] * (
        num_layers - num_full_indexers
    )
    numeric_profile = models.model_profile_from_hf_config(
        numeric_config, name="glm-dsa-numeric"
    )
    assert numeric_profile.num_indexer_layers == num_full_indexers
    assert not numeric_profile.is_periodic

    freq_config = copy.deepcopy(glm_config)
    freq_config.pop("indexer_types", None)
    freq_config.pop("index_topk_pattern", None)
    topk_freq = int(freq_config["index_topk_freq"])
    freq_profile = models.model_profile_from_hf_config(freq_config, name="glm-dsa-freq")
    assert freq_profile.num_indexer_layers == num_full_indexers
    assert not freq_profile.is_periodic

    no_prefix_profile = models.parse_hf_config_profile(
        {**freq_config, "index_skip_topk_offset": 0},
        name="glm-dsa-freq-no-prefix",
    )
    assert no_prefix_profile.num_indexer_layers == num_layers // topk_freq

    for bad_schedule, bad_name in (
        (["full", "shared"], "glm-bad-len"),
        (["typo"] * num_layers, "glm-bad-token"),
        (["shared"] * num_layers, "glm-all-shared"),
    ):
        with pytest.raises(models.UnsupportedArchitectureError):
            models.model_profile_from_hf_config(
                {**glm_config, "indexer_types": bad_schedule},
                name=bad_name,
            )


RUNTIME_DTYPE_OVERRIDES: dict[str, dict[str, str]] = {
    "qwen3.5-397b": {"kv_dtype": "fp8", "state_dtype": "bf16"},
    "kimi-k3": {"kv_dtype": "fp8", "state_dtype": "fp32"},
    "glm-5.2": {"kv_dtype": "fp8"},
    "qwen3.8-flash-next": {"kv_dtype": "fp8", "state_dtype": "fp32"},
    "deepseek-v4.1-flash": {"kv_dtype": "fp8"},
    "minimax-m3.1-flash": {"kv_dtype": "fp8"},
}


def test_presets_match_cited_config_strict_no_dtype_mask() -> None:
    """Verify presets match full HF snapshots with only explicit audited overrides."""
    all_snapshots = load_all_hf_snapshots()
    snapshots = load_preset_hf_snapshots()
    assert set(snapshots) == set(models.MODEL_PRESETS)
    assert set(all_snapshots) - set(snapshots) == NEGATIVE_CONTROL_SNAPSHOTS
    ignored_fields = {"name", "dtype_source"}
    mismatches: list[str] = []
    for preset_name, snapshot_payload in snapshots.items():
        config_mapping = snapshot_payload["config"]
        assert isinstance(config_mapping, dict)
        assert models.MODEL_PRESET_DTYPE_BASIS[preset_name] == "config"
        parsed_profile = advisor.model_profile_from_hf_config(config_mapping)
        preset_profile = advisor.MODEL_PRESETS[preset_name]
        runtime_overrides = RUNTIME_DTYPE_OVERRIDES.get(preset_name, {})
        for override_field, override_value in runtime_overrides.items():
            actual_preset = getattr(preset_profile, override_field)
            actual_parsed = getattr(parsed_profile, override_field)
            if actual_preset != override_value or actual_parsed != override_value:
                mismatches.append(
                    f"{preset_name}.{override_field}: "
                    f"preset={actual_preset} parsed={actual_parsed} "
                    f"expected_override={override_value}"
                )
        for profile_field in dataclasses.fields(models.ModelProfile):
            field_name = profile_field.name
            if field_name in ignored_fields or field_name in runtime_overrides:
                continue
            preset_value = getattr(preset_profile, field_name)
            config_value = getattr(parsed_profile, field_name)
            if preset_value != config_value:
                detail = f"preset={preset_value} config={config_value}"
                mismatches.append(f"{preset_name}.{field_name}: {detail}")
    assert mismatches == []


def test_every_preset_has_snapshot_or_is_listed_unverified() -> None:
    """Verify every preset and negative-control snapshot cites a repo revision."""
    revision_pattern = re.compile(r"[0-9a-f]{40}")
    for preset_name in advisor.MODEL_PRESETS:
        assert models.MODEL_PRESET_DTYPE_BASIS[preset_name] == "config"
        snapshot_path = HF_CONFIG_DIR / f"{preset_name}.json"
        assert snapshot_path.is_file()
        snapshot_payload = load_hf_snapshot(preset_name)
        repo_id = str(snapshot_payload["repo_id"])
        revision = str(snapshot_payload["revision"])
        assert repo_id in models.MODEL_PRESET_SOURCES[preset_name]
        assert revision_pattern.fullmatch(revision) is not None
    for neg_name in NEGATIVE_CONTROL_SNAPSHOTS:
        neg_path = HF_CONFIG_DIR / f"{neg_name}.json"
        assert neg_path.is_file()
        neg_payload = load_hf_snapshot(neg_name)
        assert "/" in str(neg_payload["repo_id"])
        assert revision_pattern.fullmatch(str(neg_payload["revision"])) is not None


def _parse_skipped_attention_config(
    config_mapping: dict[str, object],
    modules_to_skip: list[str],
    profile_name: str,
    *,
    replace_quant: bool = False,
) -> tuple[dict[str, object], models.ModelProfile]:
    """Build an attention-skip HF config variant and parse its unverified profile."""
    skipped_config = copy.deepcopy(config_mapping)
    if replace_quant:
        skipped_config["quantization_config"] = {
            "quant_method": "fp8",
            "modules_to_not_convert": modules_to_skip,
        }
    else:
        quant_section = skipped_config["quantization_config"]
        assert isinstance(quant_section, dict)
        quant_section["modules_to_not_convert"] = modules_to_skip
    parsed_profile = models.parse_hf_config_profile(skipped_config, name=profile_name)
    return skipped_config, parsed_profile


def _assert_qwen35_attention_skip_quant(qwen_base: dict[str, object]) -> None:
    """Verify partial vs full attention quantization skip on Qwen3.5 config."""
    qwen_text = qwen_base["text_config"]
    assert isinstance(qwen_text, dict)
    qwen_layer_types = qwen_text["layer_types"]
    assert isinstance(qwen_layer_types, list)
    qwen_full_modules = [
        f"model.language_model.layers.{layer_idx}.self_attn.q_proj"
        for layer_idx, layer_type in enumerate(qwen_layer_types)
        if layer_type == "full_attention"
    ]
    qwen_partial = copy.deepcopy(qwen_base)
    qwen_partial_quant = qwen_partial["quantization_config"]
    assert isinstance(qwen_partial_quant, dict)
    qwen_partial_quant["modules_to_not_convert"] = [
        "model.language_model.layers.3.self_attn.q_proj"
    ]
    qwen_partial_profile = advisor.model_profile_from_hf_config(qwen_partial)
    assert qwen_partial_profile.weight_dtype == "fp8"
    assert qwen_partial_profile.expert_dtype == "fp8"

    qwen_all_skip, qwen_skip_profile = _parse_skipped_attention_config(
        qwen_base, qwen_full_modules, "q35-bf16"
    )
    assert qwen_skip_profile.weight_dtype == "bf16"
    assert qwen_skip_profile.expert_dtype == "fp8"
    with pytest.raises(
        models.UnsupportedArchitectureError,
        match="matches no validated preset by geometry and config dtypes",
    ):
        advisor.model_profile_from_hf_config(qwen_all_skip)


def test_config_path_honors_quantization_ignore_list() -> None:
    """Verify HF config parsing honors per-module quantization skip lists."""
    snapshots = load_preset_hf_snapshots()
    kimi_config = snapshots["kimi-k3"]["config"]
    assert isinstance(kimi_config, dict)
    kimi_profile = advisor.model_profile_from_hf_config(kimi_config)
    assert kimi_profile.weight_dtype == "bf16"
    assert kimi_profile.expert_dtype == "mxfp4"
    assert kimi_profile.act_dtype == "bf16"

    for preset_name in ("qwen3.5-397b", "glm-5.2"):
        model_config = snapshots[preset_name]["config"]
        assert isinstance(model_config, dict)
        model_profile = advisor.model_profile_from_hf_config(model_config)
        assert model_profile.weight_dtype == "fp8"
        assert model_profile.expert_dtype == "fp8"

    qwen38_config = snapshots["qwen3.8-flash-next"]["config"]
    assert isinstance(qwen38_config, dict)
    qwen38_profile = advisor.model_profile_from_hf_config(qwen38_config)
    assert qwen38_profile.weight_dtype == "bf16"
    assert qwen38_profile.expert_dtype == "fp8"
    assert qwen38_profile.act_dtype == "bf16"
    assert qwen38_profile.expert_act_dtype == "fp8"

    glm_config = snapshots["glm-5.2"]["config"]
    assert isinstance(glm_config, dict)
    mla_config, mla_profile = _parse_skipped_attention_config(
        glm_config,
        [
            "model.layers.*.self_attn.q_a_proj",
            "model.layers.*.self_attn.kv_a_proj_with_mqa",
        ],
        "glm-mla-bf16",
        replace_quant=True,
    )
    assert mla_profile.weight_dtype == "bf16"
    assert mla_profile.expert_dtype == "fp8"
    with pytest.raises(models.UnsupportedArchitectureError):
        advisor.model_profile_from_hf_config(mla_config)

    qwen_base = snapshots["qwen3.5-397b"]["config"]
    assert isinstance(qwen_base, dict)
    _assert_qwen35_attention_skip_quant(qwen_base)

    kv_only_config = copy.deepcopy(glm_config)
    kv_only_config["quantization_config"] = {
        "quant_method": "fp8",
        "modules_to_not_convert": ["kv_a_proj_with_mqa"],
    }
    kv_only_profile = advisor.model_profile_from_hf_config(kv_only_config)
    assert kv_only_profile.weight_dtype == "fp8"
    assert kv_only_profile.expert_dtype == "fp8"


def test_preset_loaders_reject_malformed_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify config and preset parsers fail loudly on malformed fields."""
    bad_skip_cfg = load_hf_snapshot_config("qwen3.5-397b")
    bad_skip_cfg["quantization_config"] = {
        "quant_method": "fp8",
        "ignore": ["re:[unclosed"],
    }
    with pytest.raises(
        models.UnsupportedArchitectureError,
        match="Invalid quantization skip pattern",
    ):
        advisor.model_profile_from_hf_config(bad_skip_cfg)

    with pytest.raises(errors.MegakernelConfigError, match="integer"):
        models.parse_parallel_layout({"tp": True, "ep": 8})

    corrupt_cfg = tmp_path / "corrupt.json"
    corrupt_cfg.write_text("{not-json", encoding="utf-8")
    with pytest.raises(errors.MegakernelConfigError, match="Invalid JSON"):
        models.resolve_model_profile(corrupt_cfg)

    bad_deployments = {
        "deployments": {
            "broken-windows": {
                "decode": {"tp": 8, "ep": 1},
                "prefill": {"tp": 8, "ep": 1},
                "prefill_windows": "not-a-sequence",
            }
        }
    }
    (tmp_path / "deployments.json").write_text(
        json.dumps(bad_deployments), encoding="utf-8"
    )
    bad_models = {"presets": {"broken-basis": {"dtype_basis": "bogus"}}}
    (tmp_path / "models.json").write_text(json.dumps(bad_models), encoding="utf-8")
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    with pytest.raises(
        errors.MegakernelConfigError,
        match="prefill_windows must be a sequence of integers",
    ):
        models.load_deployment_presets()
    with pytest.raises(
        errors.MegakernelConfigError,
        match="dtype_basis must be one of",
    ):
        models.load_model_presets()


def test_shipped_presets_match_expected_models() -> None:
    """Verify models.json ships only the validated presets and their aliases."""
    expected_presets = {
        "qwen3.5-397b",
        "kimi-k3",
        "glm-5.2",
        "qwen3.8-flash-next",
        "deepseek-v4.1-flash",
        "minimax-m3.1-flash",
    }
    expected_aliases = {
        "qwen3.5-397b": "qwen3.5-397b",
        "qwen3.5-397b-a17b": "qwen3.5-397b",
        "qwen3.5-397b-a17b-fp8": "qwen3.5-397b",
        "kimi-k3": "kimi-k3",
        "glm-5.2": "glm-5.2",
        "glm-5.2-fp8": "glm-5.2",
        "glm5.2": "glm-5.2",
        "qwen3.8-flash-next": "qwen3.8-flash-next",
        "qwen3.8-flash-next-fp8": "qwen3.8-flash-next",
        "qwen3.8-flash": "qwen3.8-flash-next",
        "deepseek-v4.1-flash": "deepseek-v4.1-flash",
        "deepseek-v41-flash": "deepseek-v4.1-flash",
        "minimax-m3.1-flash": "minimax-m3.1-flash",
        "minimax-m3.1-flash-fp8": "minimax-m3.1-flash",
    }
    assert set(models.MODEL_PRESETS) == expected_presets
    assert dict(models.REGISTERED_MODEL_ALIASES) == expected_aliases
    for preset_name in expected_presets:
        snapshot = load_hf_snapshot(preset_name)
        direct = models.model_profile_from_hf_config(snapshot["config"])
        assert direct.name == preset_name
        resolved = advisor.resolve_model_profile(snapshot["config"])
        assert resolved.name == preset_name
        _supports_hf_config(snapshot["config"])


def test_unsupported_authentic_config_fails_closed() -> None:
    """Verify negative-control HF configs fail closed listing shipped repos."""
    expected_repos = (
        "Qwen/Qwen3.5-397B-A17B-FP8",
        "moonshotai/Kimi-K3",
        "zai-org/GLM-5.2-FP8",
        "Qwen/Qwen3.8-Flash-Next-FP8",
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "MiniMaxAI/MiniMax-M3.1-Flash",
    )
    for neg_name in ("kimi-k3.1-pro", "qwen3.8-2.4t", "deepseek-v3"):
        snapshot = load_hf_snapshot(neg_name)
        with pytest.raises(models.UnsupportedArchitectureError) as exc_info:
            advisor.resolve_model_profile(snapshot["config"])
        err_text = str(exc_info.value)
        for repo in expected_repos:
            assert repo in err_text, f"missing {repo} in {err_text!r}"
        assert "README.md" in err_text
        with pytest.raises(models.UnsupportedArchitectureError):
            models.model_profile_from_hf_config(snapshot["config"])
        with pytest.raises(models.UnsupportedArchitectureError):
            _supports_hf_config(snapshot["config"])
    for bad_target in ("/nonexistent/path/kimi-k3", "bogus-org/kimi-k3"):
        with pytest.raises(models.UnsupportedArchitectureError):
            models.resolve_model_profile(bad_target)


@pytest.mark.parametrize("preset_name", sorted(models.MODEL_PRESETS))
@pytest.mark.parametrize(
    "perturb_field",
    [
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "output_gate",
        "quantization_config",
    ],
)
def test_perturbed_supported_config_fails_closed(
    preset_name: str,
    perturb_field: str,
) -> None:
    """Verify perturbing geometry, output gate, or quant fails closed."""
    snapshot = load_preset_hf_snapshots()[preset_name]
    config_obj = snapshot["config"]
    assert isinstance(config_obj, dict)
    perturbed = copy.deepcopy(config_obj)
    target_cfg = perturbed.get("text_config", perturbed)
    assert isinstance(target_cfg, dict)
    if perturb_field == "num_hidden_layers":
        target_cfg["num_hidden_layers"] = int(target_cfg["num_hidden_layers"]) + 2
    elif perturb_field == "hidden_size":
        target_cfg["hidden_size"] = int(target_cfg["hidden_size"]) + 128
    elif perturb_field == "intermediate_size":
        target_cfg["intermediate_size"] = (
            int(target_cfg.get("intermediate_size") or 0) + 1024
        )
    elif perturb_field == "num_attention_heads":
        target_cfg["num_attention_heads"] = int(target_cfg["num_attention_heads"]) * 2
    elif perturb_field == "output_gate":
        if "output_gate_type" in target_cfg:
            current_output_gate = str(target_cfg["output_gate_type"]).strip().lower()
            target_cfg["output_gate_type"] = (
                "none" if current_output_gate != "none" else "sigmoid"
            )
        else:
            gate_key = next(
                (
                    candidate
                    for candidate in (
                        "mla_use_output_gate",
                        "attention_output_gate",
                        "attn_output_gate",
                    )
                    if candidate in target_cfg
                ),
                "attn_output_gate",
            )
            target_cfg[gate_key] = not bool(target_cfg.get(gate_key, False))
    else:
        perturbed.pop("quantization_config", None)
        target_cfg["quantization_config"] = {"quant_method": "awq", "bits": 4}
    with pytest.raises(models.UnsupportedArchitectureError):
        advisor.resolve_model_profile(perturbed)
    with pytest.raises(models.UnsupportedArchitectureError):
        models.model_profile_from_hf_config(perturbed)


def test_builtin_chip_facts_follow_jax_tpu_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify build_builtin_chip_spec reads live JAX TpuInfo and stays JSON-clean."""
    real_get = pltpu.get_tpu_info_for_chip
    delta_bw = 123_000_000_000.0
    delta_bf16 = 45_000_000_000_000.0

    def _perturbed(
        chip_version: pltpu.ChipVersion, cores_per_device: int
    ) -> pltpu.TpuInfo:
        """Return real TpuInfo with perturbed bandwidth and BF16 FLOP/s."""
        info = real_get(chip_version, cores_per_device)
        return dataclasses.replace(
            info,
            mem_bw_bytes_per_second=info.mem_bw_bytes_per_second + delta_bw,
            bf16_ops_per_second=info.bf16_ops_per_second + delta_bf16,
        )

    monkeypatch.setattr(pltpu, "get_tpu_info_for_chip", _perturbed)
    baseline_info = real_get(pltpu.ChipVersion.TPU_7X, 1)
    built = chips.build_builtin_chip_spec("tpu7x")
    assert built.hbm_bw_bytes_per_s == pytest.approx(
        float(baseline_info.mem_bw_bytes_per_second) + delta_bw
    )
    assert built.bf16_flops_per_s == pytest.approx(
        float(baseline_info.bf16_ops_per_second) + delta_bf16
    )
    assert built.vector_f32_ops_per_s == pytest.approx(
        built.bf16_flops_per_s / float(baseline_info.num_lanes)
    )
    assert "tpu_info" not in {f.name for f in dataclasses.fields(chips.ChipSpec)}
    assert json.dumps(dataclasses.asdict(built))
    with pytest.raises(chips.UnsupportedChipError, match="matmul_row_tile_by_dtype"):
        built.matmul_row_tile("unknown_dtype")


def test_row_tiles_follow_jax_sublane_tiling() -> None:
    """Verify built-in row tiles match JAX get_sublane_tiling and 4-bit rule."""
    jax_dtypes = {
        "bf16": jnp.dtype(jnp.bfloat16),
        "fp16": jnp.dtype(jnp.float16),
        "fp8": jnp.dtype(jnp.float8_e4m3fn),
        "int8": jnp.dtype(jnp.int8),
        "fp32": jnp.dtype(jnp.float32),
    }
    chip_versions = {
        "tpu7x": pltpu.ChipVersion.TPU_7X,
        "v6e": pltpu.ChipVersion.TPU_V6E,
    }
    for chip_name, version in chip_versions.items():
        spec = chips.BUILTIN_CHIP_SPECS[chip_name]
        info = pltpu.get_tpu_info_for_chip(version, 1)
        assert spec.matmul_row_tile_by_dtype is not None
        for label, jax_dt in jax_dtypes.items():
            expected_tile = int(info.get_sublane_tiling(jax_dt))
            assert spec.matmul_row_tile(label) == expected_tile
        expected_fp4_tile = (
            spec.matmul_row_tile("fp8")
            if spec.native_ocp_fp8
            else spec.matmul_row_tile("bf16")
        )
        for fp4_label in ("int4", "mxfp4", "nvfp4", "fp4"):
            assert spec.matmul_row_tile(fp4_label) == expected_fp4_tile
        assert spec.sources is not None
        assert "int4" in spec.sources["matmul_row_tile_by_dtype"]
        for accepted_dtype in sorted(
            set(constants.DTYPE_BYTES) - constants.KV_ONLY_DTYPES
        ):
            assert accepted_dtype in spec.matmul_row_tile_by_dtype
        for kv_only_dtype in sorted(constants.KV_ONLY_DTYPES):
            assert kv_only_dtype not in spec.matmul_row_tile_by_dtype


def test_chip_fields_without_jax_source_are_enumerated() -> None:
    """Verify non-JAX chip source fields match the exact hand-written enumeration."""
    expected_non_jax_fields = {
        "vmem_usable_bytes",
        "vmem_fit_headroom_bytes",
        "ici_egress_bw_bytes_per_s",
        "ici_link_bw_bytes_per_s",
        "collective_latency_s",
        "collective_latency_us_bracket",
        "dcn_bw_gbps",
        "dcn_bw_gbps_bracket",
        "min_slice_cores",
        "pcie_h2d_bw_bytes_per_s",
        "pcie_h2d_bw_bracket",
        "vector_register_bytes",
        "vector_loads_per_cycle",
        "clock_hz",
    }
    skip_fields = {"name", "topologies", "sources"}
    value_fields = {f.name for f in dataclasses.fields(chips.ChipSpec)} - skip_fields
    for chip_name, spec in chips.BUILTIN_CHIP_SPECS.items():
        assert spec.sources is not None
        non_jax_fields = {
            field_name
            for field_name in value_fields
            if "jax.experimental.pallas.tpu" not in spec.sources.get(field_name, "")
        }
        assert non_jax_fields == expected_non_jax_fields, (
            f"{chip_name} non-JAX source fields mismatch: "
            f"extra={sorted(non_jax_fields - expected_non_jax_fields)}, "
            f"missing={sorted(expected_non_jax_fields - non_jax_fields)}"
        )


def test_scaling_book_priors_and_hbm_cap_provenance() -> None:
    """Verify Scaling Book priors, collective latency bracket, and HBM cap."""
    scaling_book_fields = (
        "vector_register_bytes",
        "vector_loads_per_cycle",
        "clock_hz",
    )
    for field_name in scaling_book_fields:
        src_text = constants.DEFAULT_SOURCES_7X[field_name]
        assert src_text.startswith("ASSUMED:"), f"{field_name}: {src_text}"
        assert "jax-ml.github.io/scaling-book/tpus" in src_text

    expected_bracket = (1.0, 5.0)
    assert (
        chips.resolve_chip_spec("tpu7x").collective_latency_us_bracket
        == expected_bracket
    )

    expected_hbm_cap = 0.92
    actual_hbm_cap = constants.HBM_UTILIZATION_CAP
    assert actual_hbm_cap == expected_hbm_cap
    assert specs.WorkloadSpec().hbm_utilization_cap == actual_hbm_cap

    assert type(constants.GAIN_BASIS_CALIBRATED_E2E) is str
    assert type(constants.GAIN_BASIS_DEVICE_ONLY) is str
    assert {
        constants.GAIN_BASIS_CALIBRATED_E2E,
        constants.GAIN_BASIS_DEVICE_ONLY,
    } == set(get_args(specs.GainBasis))


def test_qwen35_and_kimi_k3_hf_config_lock_in_fields() -> None:
    """Verify HF parser applies serving state dtype, MLA gate, and block size."""
    snapshots = load_preset_hf_snapshots()
    qwen_config = snapshots["qwen3.5-397b"]["config"]
    assert isinstance(qwen_config, dict)
    qwen_text = qwen_config["text_config"]
    assert isinstance(qwen_text, dict)
    assert qwen_text["mamba_ssm_dtype"] == "float32"

    qwen_profile = models.model_profile_from_hf_config(qwen_config)
    assert qwen_profile.state_dtype == "bf16"
    assert qwen_profile.intermediate_size == 0
    assert qwen_profile.model_type == "qwen3_5_moe_text"
    expected_linear_dims = (128, 128, 4)
    assert (
        qwen_profile.linear_key_dim,
        qwen_profile.linear_value_dim,
        qwen_profile.linear_conv_kernel,
    ) == expected_linear_dims

    kimi_profile = models.model_profile_from_hf_config(snapshots["kimi-k3"]["config"])
    expected_kimi_block_k = 32
    assert kimi_profile.state_dtype == "fp32"
    assert kimi_profile.has_attn_output_gate is True
    assert kimi_profile.weight_block_k == 0
    assert kimi_profile.expert_weight_block_k == expected_kimi_block_k


def test_hub_param_totals_manifest_matches_snapshots() -> None:
    """Verify checked-in Hub safetensors manifest aligns with model snapshots."""
    manifest_path = HF_CONFIG_DIR.parent / "hub_param_totals.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == "advisor.hub_param_totals.v1"
    entries = manifest["models"]
    assert isinstance(entries, dict)
    assert set(entries) == set(models.MODEL_PRESETS)

    sha_pattern = re.compile(r"[0-9a-f]{40}")
    snapshots = load_preset_hf_snapshots()
    for slug, record in entries.items():
        assert isinstance(record, dict)
        repo_id = str(record["repo_id"])
        assert repo_id in models.MODEL_PRESET_SOURCES[slug]
        hub_sha = str(record["hub_sha"])
        assert sha_pattern.fullmatch(hub_sha) is not None
        snapshot_revision = str(record["snapshot_revision"])
        assert sha_pattern.fullmatch(snapshot_revision) is not None
        assert snapshot_revision == str(snapshots[slug]["revision"])
        assert hub_sha == snapshot_revision
        safetensors_total = record["safetensors_total"]
        assert type(safetensors_total) is int
        assert safetensors_total > 0
        out_of_scope = record["out_of_scope_components"]
        assert isinstance(out_of_scope, list)
        assert len(out_of_scope) > 0
        assert isinstance(record["out_of_scope_note"], str)
        assert record["out_of_scope_note"]


def test_preset_loader_requires_mandatory_geometry_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify models.json preset loader rejects missing geometry keys."""
    base_entry = {
        "num_layers": 60,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_kv_heads": 2,
        "head_dim": 256,
        "dtype_basis": "config",
    }
    monkeypatch.setattr(models, "PRESETS_DIR", tmp_path)
    for missing_key in (
        "num_layers",
        "hidden_size",
        "num_attention_heads",
        "num_kv_heads",
        "head_dim",
    ):
        entry = {k: v for k, v in base_entry.items() if k != missing_key}
        payload = {"presets": {"broken": entry}, "aliases": {"broken": "broken"}}
        (tmp_path / "models.json").write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises((errors.MegakernelConfigError, KeyError)):
            models.load_model_presets()
    profile_ctor: Callable[..., models.ModelProfile] = models.ModelProfile
    with pytest.raises(TypeError):
        profile_ctor(name="broken", num_layers=1)


def test_resolve_model_profile_dict_and_distinct_expert_dtype_overrides() -> None:
    """Verify dict resolution admits before overrides and preserves expert_dtype."""
    qwen_cfg = load_preset_hf_snapshots()["qwen3.5-397b"]["config"]
    assert isinstance(qwen_cfg, dict)

    dict_override = models.resolve_model_profile(qwen_cfg, weight_dtype="bf16")
    assert dict_override.name == "qwen3.5-397b"
    assert dict_override.weight_dtype == "bf16"
    assert dict_override.expert_dtype == "bf16"
    assert dict_override.dtype_source == "flag (weight_dtype, expert_dtype)"

    direct_override = models.model_profile_from_hf_config(qwen_cfg, weight_dtype="bf16")
    assert direct_override.name == "qwen3.5-397b"
    assert direct_override.weight_dtype == "bf16"

    kimi_override = models.resolve_model_profile("kimi-k3", weight_dtype="fp8")
    assert kimi_override.weight_dtype == "fp8"
    assert kimi_override.expert_dtype == "mxfp4"

    kimi_explicit = models.resolve_model_profile(
        "kimi-k3", weight_dtype="fp8", expert_dtype="fp8"
    )
    assert kimi_explicit.weight_dtype == "fp8"
    assert kimi_explicit.expert_dtype == "fp8"


def test_weight_override_preserves_expert_block_and_resets_dense_block() -> None:
    """Verify dense and expert block_k are isolated across precision overrides."""
    expected_expert_block_k = 32
    expected_qwen_block_k = 128
    kimi_default = models.resolve_model_profile("kimi-k3")
    assert kimi_default.weight_block_k == 0
    assert kimi_default.expert_weight_block_k == expected_expert_block_k

    kimi_fp8 = models.resolve_model_profile("kimi-k3", weight_dtype="fp8")
    assert kimi_fp8.weight_dtype == "fp8"
    assert kimi_fp8.weight_block_k == 0
    assert kimi_fp8.expert_dtype == "mxfp4"
    assert kimi_fp8.expert_weight_block_k == expected_expert_block_k
    assert kimi_fp8.act_dtype == "bf16"
    assert kimi_fp8.dtype_source == "flag (weight_dtype)"

    qwen_bf16 = models.resolve_model_profile("qwen3.5-397b", weight_dtype="bf16")
    assert qwen_bf16.weight_dtype == "bf16"
    assert qwen_bf16.weight_block_k == 0
    assert qwen_bf16.act_dtype == "fp8"

    kimi_fp8_exp = models.resolve_model_profile("kimi-k3", expert_dtype="fp8")
    assert kimi_fp8_exp.weight_block_k == 0
    assert kimi_fp8_exp.expert_dtype == "fp8"
    assert kimi_fp8_exp.expert_weight_block_k == 0

    qwen_mxfp4_exp = models.resolve_model_profile("qwen3.5-397b", expert_dtype="mxfp4")
    assert qwen_mxfp4_exp.weight_dtype == "fp8"
    assert qwen_mxfp4_exp.weight_block_k == expected_qwen_block_k
    assert qwen_mxfp4_exp.expert_dtype == "mxfp4"
    assert qwen_mxfp4_exp.expert_weight_block_k == expected_expert_block_k


def test_hf_parser_rejects_malformed_scalars_and_preserves_valid_zeros() -> None:
    """Verify strict HF parsing rejects malformed fields while keeping valid zeros."""
    base_cfg = copy.deepcopy(load_hf_snapshot_config("glm-5.2"))
    assert isinstance(base_cfg, dict)

    malformed_cases: tuple[tuple[str, object], ...] = (
        ("num_hidden_layers", True),
        ("num_hidden_layers", 1.5),
        ("num_hidden_layers", "bad"),
        ("first_k_dense_replace", True),
        ("first_k_dense_replace", -1),
        ("vocab_size", 0),
        ("dtype", "bogus_dtype"),
        ("torch_dtype", "bogus_dtype"),
        ("layer_types", "full_attention"),
        ("layer_types", []),
        ("quantization_config", "fp8"),
        ("linear_attn_config", "bad"),
        ("attn_output_gate", "false"),
    )
    for key, bad_val in malformed_cases:
        bad_cfg = copy.deepcopy(base_cfg)
        bad_cfg[key] = bad_val
        with pytest.raises(errors.MegakernelConfigError):
            models.parse_hf_config_profile(bad_cfg)

    bad_block_cfg = copy.deepcopy(base_cfg)
    bad_qcfg = bad_block_cfg["quantization_config"]
    assert isinstance(bad_qcfg, dict)
    bad_qcfg["weight_block_size"] = [128, 0]
    with pytest.raises(errors.MegakernelConfigError):
        models.parse_hf_config_profile(bad_block_cfg)

    vlm_cfg = copy.deepcopy(load_preset_hf_snapshots()["qwen3.5-397b"]["config"])
    assert isinstance(vlm_cfg, dict)
    empty_qcfg_vlm = copy.deepcopy(vlm_cfg)
    empty_qcfg_vlm["quantization_config"] = {"quant_method": "fp8", "fmt": "e4m3"}
    vlm_text_cfg = empty_qcfg_vlm["text_config"]
    assert isinstance(vlm_text_cfg, dict)
    vlm_text_cfg["quantization_config"] = {}
    parsed_vlm = models.parse_hf_config_profile(empty_qcfg_vlm)
    assert parsed_vlm.weight_dtype == "fp8"

    zero_cfg = copy.deepcopy(base_cfg)
    zero_cfg.pop("vocab_size", None)
    zero_cfg.pop("shared_expert_intermediate_size", None)
    zero_cfg["first_k_dense_replace"] = 0
    zero_cfg["n_shared_experts"] = 0
    zero_cfg["num_shared_experts"] = 2
    zero_cfg["intermediate_size"] = 0
    zero_cfg["moe_intermediate_size"] = 0
    parsed_zero = models.parse_hf_config_profile(zero_cfg)
    assert parsed_zero.num_moe_layers == parsed_zero.num_layers
    assert parsed_zero.shared_expert_intermediate_size == 0
    assert parsed_zero.intermediate_size == 0
    assert parsed_zero.moe_intermediate_size == 0

    overflow_cfg = copy.deepcopy(base_cfg)
    overflow_cfg["first_k_dense_replace"] = parsed_zero.num_layers + 1
    with pytest.raises(errors.MegakernelConfigError):
        models.parse_hf_config_profile(overflow_cfg)


@pytest.mark.parametrize("preset_slug", sorted(models.MODEL_PRESETS))
def test_resolve_precision_identity_and_equal_byte_provenance(
    preset_slug: str,
) -> None:
    """Verify identity overrides are no-ops and equal-byte overrides log provenance."""
    base = models.resolve_model_profile(preset_slug)
    identity_over = models.resolve_precision(
        base,
        {
            "weight_dtype": base.weight_dtype,
            "expert_dtype": base.expert_dtype,
            "act_dtype": base.act_dtype,
            "kv_dtype": base.kv_dtype,
            "state_dtype": base.state_dtype,
        },
    )
    assert identity_over == base
    assert identity_over.dtype_source == base.dtype_source
    if base.expert_act_dtype:
        identity_expert = models.resolve_precision(
            base, {"expert_act_dtype": base.expert_act_dtype}
        )
        assert identity_expert == base
        assert identity_expert.dtype_source == base.dtype_source

    same_byte_cases: list[tuple[str, str]] = [
        ("act_dtype", "fp8_e5m2" if base.act_dtype == "fp8" else "fp16"),
        ("kv_dtype", "fp8_e4m3fn" if base.kv_dtype == "fp8" else "fp16"),
        ("state_dtype", "fp16" if base.state_dtype == "bf16" else "bf16"),
    ]
    if base.expert_act_dtype:
        same_byte_cases.append(
            (
                "expert_act_dtype",
                "fp8_e5m2" if base.expert_act_dtype == "fp8" else "fp16",
            )
        )
    for field_name, alt_dtype in same_byte_cases:
        if alt_dtype == getattr(base, field_name):
            continue
        updated = models.resolve_precision(base, {field_name: alt_dtype})
        expected_source = (
            "flag (act_dtype, expert_act_dtype)"
            if field_name == "act_dtype" and base.expert_act_dtype
            else f"flag ({field_name})"
        )
        assert updated.dtype_source == expected_source
        assert getattr(updated, field_name) == alt_dtype


@pytest.mark.parametrize("bad_act", sorted(constants.SUB_BYTE_EXPERT_DTYPES))
def test_sub_byte_act_dtype_rejected_by_model_and_chip_peak_flops(
    bad_act: str,
) -> None:
    """Verify sub-byte activation dtypes fail validation across models and ChipSpec."""
    with pytest.raises(errors.MegakernelConfigError, match="act_dtype"):
        models.resolve_model_profile("qwen3.5-397b", act_dtype=bad_act)
    tpu7x = chips.resolve_chip_spec("tpu7x")
    with pytest.raises(errors.MegakernelConfigError, match="act_dtype"):
        tpu7x.peak_flops("fp8", bad_act)


@pytest.mark.parametrize("snapshot_name", sorted(load_all_hf_snapshots()))
def test_hf_parser_snapshots_and_vlm_text_config_precedence(
    snapshot_name: str,
) -> None:
    """Verify all locked HF snapshots parse and VLM text_config overrides root keys."""
    snapshot = load_all_hf_snapshots()[snapshot_name]
    cfg = copy.deepcopy(snapshot["config"])
    assert isinstance(cfg, dict)
    if snapshot_name == "deepseek-v3":
        with pytest.raises(models.UnsupportedArchitectureError, match="deepseek_v3"):
            models.parse_hf_config_profile(cfg, name=snapshot_name)
        return
    parsed = models.parse_hf_config_profile(cfg, name=snapshot_name)
    assert parsed.num_layers > 0
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg["dtype"] = "float16"
        cfg["text_config"]["torch_dtype"] = "bfloat16"
        cfg.pop("quantization_config", None)
        cfg["text_config"].pop("quantization_config", None)
        vlm_parsed = models.parse_hf_config_profile(cfg, name="vlm-prec")
        assert vlm_parsed.weight_dtype == "bf16"
        assert (
            vlm_parsed.dtype_source == "default (torch_dtype; no quantization_config)"
        )


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("cores_per_device", 0),
        ("vmem_capacity_bytes", -1),
        ("vmem_usable_bytes", 0),
        ("hbm_capacity_bytes", 0),
        ("hbm_bw_bytes_per_s", 0.0),
        ("bf16_flops_per_s", float("nan")),
        ("fp8_flops_per_s", float("inf")),
        ("int8_flops_per_s", -1.0),
        ("ici_egress_bw_bytes_per_s", 0.0),
        ("ici_link_bw_bytes_per_s", 0.0),
        ("dcn_bw_gbps", -5.0),
        ("vector_f32_ops_per_s", 0.0),
        ("collective_latency_s", -1e-6),
        ("collective_latency_s", float("nan")),
    ],
)
def test_chip_spec_rejects_non_positive_and_non_finite_fields(
    field_name: str,
    bad_value: object,
) -> None:
    """Verify ChipSpec construction and resolution fail closed on bad bounds."""
    base = chips.resolve_chip_spec("tpu7x")
    with pytest.raises(errors.MegakernelConfigError):
        chips.resolve_chip_spec(dataclasses.replace(base, **{field_name: bad_value}))


def test_cli_accepts_act_dtype_and_hf_repo_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify positive CLI execution for --act-dtype and offline --hf-repo."""
    rc_base = cli.main(
        [
            "--model",
            "kimi-k3",
            "--tp",
            "32",
            "--ep",
            "32",
            "--json",
            "-",
        ]
    )
    assert rc_base == 0
    payload_base = json.loads(capsys.readouterr().out)
    rc_act = cli.main(
        [
            "--model",
            "kimi-k3",
            "--tp",
            "32",
            "--ep",
            "32",
            "--act-dtype",
            "fp8",
            "--json",
            "-",
        ]
    )
    assert rc_act == 0
    payload_act = json.loads(capsys.readouterr().out)
    assert payload_act["model"] == "kimi-k3"
    assert (
        payload_act["scopes"][0]["compute_us"] < payload_base["scopes"][0]["compute_us"]
    )
    rc_act_sweep = cli.main(
        [
            "--model",
            "kimi-k3",
            "--tp",
            "32",
            "--ep",
            "32",
            "--regime-sweep",
            "--act-dtype",
            "fp8",
            "--json",
            "-",
        ]
    )
    assert rc_act_sweep == 0
    payload_act_sweep = json.loads(capsys.readouterr().out)
    assert payload_act_sweep["model_profile"]["act_dtype"] == "fp8"
    assert payload_act_sweep["model_profile"]["dtype_source"] == "flag (act_dtype)"

    hf_home = tmp_path / "hf_cache"
    snap_dir = (
        hf_home / "hub" / "models--Qwen--Qwen3.5-397B-A17B-FP8" / "snapshots" / "rev1"
    )
    snap_dir.mkdir(parents=True)
    (snap_dir / "config.json").write_text(
        json.dumps(load_hf_snapshot_config("qwen3.5-397b")), encoding="utf-8"
    )
    monkeypatch.setenv("HF_HOME", str(hf_home))
    rc_repo = cli.main(
        [
            "--hf-repo",
            "Qwen/Qwen3.5-397B-A17B-FP8",
            "--tp",
            "8",
            "--ep",
            "8",
            "--json",
            "-",
        ]
    )
    assert rc_repo == 0
    payload_repo = json.loads(capsys.readouterr().out)
    assert payload_repo["model"] == "qwen3.5-397b"


def test_load_measurements_rejects_zero_step_coverage() -> None:
    """Verify measurements parser rejects step_coverage <= 0 like WorkloadSpec."""
    with pytest.raises(errors.MegakernelConfigError, match=r"\(0, 1\]"):
        specs.load_measurements(
            {
                "schema": constants.MEASUREMENTS_SCHEMA,
                "step_coverage": {"fused_eligible_fraction": 0.0},
            }
        )


def test_chip_spec_loader_and_overrides_fail_closed() -> None:
    """Verify ChipSpec validation fails closed, supports replace, and scales."""
    tpu7x_spec = chips.resolve_chip_spec("tpu7x")
    with pytest.raises(errors.MegakernelConfigError, match="vector_f32_ops_per_s"):
        chips.resolve_chip_spec(
            dataclasses.replace(tpu7x_spec, vector_f32_ops_per_s=0.0)
        )
    resolve_fn: Callable[..., chips.ChipSpec] = chips.resolve_chip_spec
    for removed_kwarg in (
        {"ici_bw_gbps": 200.0},
        {"collective_latency_us": 2.5},
    ):
        with pytest.raises(TypeError):
            resolve_fn("tpu7x", **removed_kwarg)

    overridden = chips.resolve_chip_spec(
        dataclasses.replace(
            tpu7x_spec,
            ici_egress_bw_bytes_per_s=200.0e9,
            collective_latency_s=2.5e-6,
        )
    )
    expected_ici_egress = 200.0e9
    expected_latency_s = 2.5e-6
    assert overridden.ici_egress_bw_bytes_per_s == pytest.approx(expected_ici_egress)
    assert overridden.collective_latency_s == pytest.approx(expected_latency_s)

    single_mc = dataclasses.replace(
        tpu7x_spec, name="custom_mc", supports_megacore=True
    )
    dual_mc = chips.resolve_chip_spec(single_mc, megacore=True)
    expected_cores = 2
    assert dual_mc.cores_per_device == expected_cores
    assert dual_mc.ici_link_bw_bytes_per_s == pytest.approx(
        single_mc.ici_link_bw_bytes_per_s
    )
    assert dual_mc.vector_load_cap_bytes_per_s == pytest.approx(
        single_mc.vector_load_cap_bytes_per_s * expected_cores
    )


@pytest.mark.parametrize(
    "workload_kwargs",
    [
        {"batch": 0},
        {"batch": -4},
        {"batch": True},
        {"tp": 0},
        {"pp": 0},
        {"dp": 0},
        {"ep": 0},
        {"kv_split": 0},
        {"dcp": 0},
        {"pcp": 0},
        {"isl": True},
        {"isl": -1},
        {"prefix_hit_rate": -0.1},
        {"prefix_hit_rate": 1.0},
        {"prefix_hit_rate": float("nan")},
        {"dma_buffers": 0},
        {"dma_buffers": 99},
        {"hbm_utilization_cap": 0.0},
        {"hbm_utilization_cap": 1.5},
        {"hbm_utilization_cap": float("nan")},
        {"vmem_budget_mib": 0.0},
        {"vmem_budget_mib": -10.0},
        {"vmem_budget_mib": 1.0},
        {"vmem_budget_mib": float("nan")},
        {"max_rows_per_call": -1},
        {"layer_groups": (0, 60)},
        {"layer_groups": (True,)},
    ],
)
def test_workload_spec_and_measurements_bounds_fail_closed(
    workload_kwargs: dict[str, object],
) -> None:
    """Verify WorkloadSpec scalar bounds and measurements validation fail closed."""
    workload_ctor: Callable[..., specs.WorkloadSpec] = specs.WorkloadSpec
    with pytest.raises(errors.MegakernelConfigError):
        workload_ctor(**workload_kwargs)


def test_measurements_loader_rejects_invalid_entries_and_parses_bytes() -> None:
    """Verify measurements loader rejects malformed entries and parses bytes."""
    bad_payloads: list[dict[str, object]] = [
        {"collectives": [{"op": "all-reduce", "group_size": 1, "latency_us": 2.0}]},
        {"collectives": [{"op": "all-reduce", "group_size": 8}]},
        {
            "collectives": [
                {"op": "all-reduce", "group_size": 8, "latency_us": 2.0, "bytes": -1}
            ]
        },
        {
            "collectives": [
                {"op": "all-reduce", "group_size": 8, "latency_us": 2.0, "bytes": True}
            ]
        },
        {"launch_gap_us": {"p50": 5.0, "p90": 1.0}},
        {"launch_gap_us": {"p90": 3.0}},
        {"host_head_us": {"p50": 4.0, "p90": 2.0}},
    ]
    for payload in bad_payloads:
        with pytest.raises(errors.MegakernelConfigError):
            specs.load_measurements(
                {"schema": constants.MEASUREMENTS_SCHEMA, **payload}
            )

    expected_bytes = 32768
    parsed = specs.load_measurements(
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "collectives": [
                {
                    "op": "all_reduce",
                    "group_size": 8,
                    "bytes": expected_bytes,
                    "latency_us": 5.0,
                    "n": 4,
                },
                {
                    "op": "all_gather",
                    "group_size": 8,
                    "latency_us": 3.0,
                    "n": 4,
                },
            ],
        }
    )
    assert parsed.collective_calls[0].bytes == expected_bytes
    assert parsed.collective_calls[1].bytes is None


def test_parallel_layout_submodule_label_and_bounds() -> None:
    """Verify ParallelLayout submodule_label uses gcd and rejects invalid bounds."""
    layout = models.ParallelLayout(tp=6, ep=4, dp=2)
    assert layout.submodule_label() == "Attn: TP6 x DP2 \u00b7 MoE: TP3 x EP4"
    for bad_layout in (
        {"tp": 0, "ep": 1},
        {"tp": 4, "ep": -2},
        {"tp": 4, "ep": 1, "dp": 0},
        {"tp": 4, "ep": 1, "pp": 0},
        {"tp": 4, "ep": 1, "dcp": 0},
        {"tp": 4, "ep": 1, "pcp": 0},
        {"tp": 4, "ep": 1, "spec_tokens": -1},
        {"tp": 4, "ep": 1, "layer_groups": (0,)},
    ):
        with pytest.raises(errors.MegakernelConfigError):
            models.parse_parallel_layout(bad_layout)


def two_run_periodic(flags: list[bool]) -> bool:
    """Return whether flags repeats a cycle of at most two contiguous runs."""
    total = len(flags)
    max_runs = 2
    for period in range(1, total + 1):
        if total % period or flags[:period] * (total // period) != flags:
            continue
        runs = 1 + sum(flags[idx] != flags[idx - 1] for idx in range(1, period))
        if runs <= max_runs:
            return True
    return False


def test_linear_schedule_periodicity_matches_brute_force() -> None:
    """Verify linear schedule periodicity matches brute-force cycle check."""
    min_layers = 2
    max_layers = 10
    patterns = [
        list(flags)
        for total_layers in range(min_layers, max_layers + 1)
        for flags in itertools.product((False, True), repeat=total_layers)
        if 0 < sum(flags) < total_layers
    ]

    layer_mismatches: list[str] = []
    for flags in patterns:
        total_layers = len(flags)
        count_linear = sum(flags)
        expected = (count_linear, two_run_periodic(flags))
        layer_types = tuple(
            "linear_attention" if is_lin else "full_attention" for is_lin in flags
        )
        got = _resolve_linear_schedule({}, {}, total_layers, layer_types)
        if got != expected:
            pattern_str = "".join("L" if is_lin else "F" for is_lin in flags)
            layer_mismatches.append(f"{pattern_str}: got={got}, expected={expected}")
    assert not layer_mismatches, f"layer_types mismatches: {layer_mismatches[:5]}"

    kda_mismatches: list[str] = []
    for flags in patterns:
        total_layers = len(flags)
        count_linear = sum(flags)
        expected = (count_linear, two_run_periodic(flags))
        kda_indices = [idx for idx, is_lin in enumerate(flags) if is_lin]
        got = _resolve_linear_schedule(
            {}, {"kda_layers": kda_indices}, total_layers, None
        )
        if got != expected:
            pattern_str = "".join("L" if is_lin else "F" for is_lin in flags)
            kda_mismatches.append(f"{pattern_str}: got={got}, expected={expected}")
    assert not kda_mismatches, f"kda_layers mismatches: {kda_mismatches[:5]}"

    bad_layer_count = 4
    for bad_indices in ([1, 1], [bad_layer_count], [-1]):
        with pytest.raises(models.UnsupportedArchitectureError):
            _resolve_linear_schedule(
                {}, {"kda_layers": bad_indices}, bad_layer_count, None
            )


def test_quant_scheme_without_snapshot_fixture_is_rejected() -> None:
    """Verify unsupported quant schemes and preset dtype overrides fail closed."""
    snapshot_schemes: set[tuple[str, str | None]] = set()
    for slug in advisor.MODEL_PRESETS:
        payload = load_hf_snapshot(slug)
        config_obj = payload["config"]
        assert isinstance(config_obj, dict)
        text_obj = config_obj.get("text_config")
        quant_cfg = config_obj.get("quantization_config") or (
            text_obj.get("quantization_config") if isinstance(text_obj, dict) else None
        )
        assert isinstance(quant_cfg, dict)
        raw_format = quant_cfg.get("format")
        snapshot_schemes.add(
            (
                str(quant_cfg["quant_method"]).strip().lower(),
                str(raw_format).strip().lower() if raw_format is not None else None,
            )
        )
    assert snapshot_schemes == models.SUPPORTED_QUANT_SCHEMES

    unsupported_qconfigs: tuple[dict[str, object], ...] = (
        {"quant_method": "awq", "bits": 4},
        {"quant_method": "gptq", "bits": 4},
        {"quant_method": "compressed-tensors", "format": "int-quantized"},
        {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        {"quant_method": "bitsandbytes", "load_in_8bit": True},
    )
    for bad_qconfig in unsupported_qconfigs:
        cfg = load_hf_snapshot_config("qwen3.5-397b")
        cfg["quantization_config"] = bad_qconfig
        with pytest.raises(models.UnsupportedArchitectureError):
            models.parse_hf_config_profile(cfg, name="x")

    for slug in advisor.MODEL_PRESETS:
        for bad_weight_dtype in ("int8", "int4", "mxfp4", "nvfp4", "fp16"):
            with pytest.raises(models.UnsupportedArchitectureError):
                models.resolve_model_profile(slug, weight_dtype=bad_weight_dtype)
        for bad_expert_dtype in ("int8", "int4", "fp16"):
            with pytest.raises(models.UnsupportedArchitectureError):
                models.resolve_model_profile(slug, expert_dtype=bad_expert_dtype)

    expected_weight_override_dtypes = frozenset(
        {"bf16"} | {preset.weight_dtype for preset in advisor.MODEL_PRESETS.values()}
    )
    expected_expert_override_dtypes = frozenset(
        expected_weight_override_dtypes
        | {
            preset.expert_dtype
            for preset in advisor.MODEL_PRESETS.values()
            if preset.expert_dtype
        }
    )
    assert expected_weight_override_dtypes == models.SUPPORTED_WEIGHT_OVERRIDE_DTYPES
    assert expected_expert_override_dtypes == models.SUPPORTED_EXPERT_OVERRIDE_DTYPES

    for slug in advisor.MODEL_PRESETS:
        for ok_weight_dtype in sorted(expected_weight_override_dtypes):
            weight_overridden = models.resolve_model_profile(
                slug, weight_dtype=ok_weight_dtype
            )
            assert weight_overridden.weight_dtype == ok_weight_dtype
        for ok_expert_dtype in sorted(expected_expert_override_dtypes):
            expert_overridden = models.resolve_model_profile(
                slug, expert_dtype=ok_expert_dtype
            )
            assert expert_overridden.expert_dtype == ok_expert_dtype


def test_workload_spec_rejects_unknown_literals_and_bad_scalars() -> None:
    """Verify WorkloadSpec literal/bool/int guards and strict step_time_us."""
    workload_ctor: Callable[..., specs.WorkloadSpec] = specs.WorkloadSpec
    bad_workload_kwargs: tuple[dict[str, object], ...] = (
        {"phase": "bogus"},
        {"moe_mode": "bogus"},
        {"objective": "bogus"},
        {"dispatch_regime": "bogus"},
        {"vmem_alias": "false"},
        {"vmem_fit_headroom": 1},
        {"batch": True},
        {"batch": 2.5},
    )
    for bad_kwargs in bad_workload_kwargs:
        with pytest.raises(errors.MegakernelConfigError):
            workload_ctor(**bad_kwargs)

    with pytest.raises(errors.MegakernelConfigError):
        specs.load_measurements(
            {
                "schema": constants.MEASUREMENTS_SCHEMA,
                "step_time_us": {"p50": 0.0, "p90": 0.0, "n": 1},
            }
        )


def test_qwen35_default_serving_state_dtype_is_bf16() -> None:
    """Verify Qwen3.5 resolves bf16 serving recurrent cache while Kimi-K3 uses fp32."""
    qwen_preset = models.resolve_model_profile("qwen3.5-397b")
    assert qwen_preset.state_dtype == "bf16"
    assert qwen_preset.kv_dtype == "fp8"

    qwen_cfg = load_hf_snapshot_config("qwen3.5-397b")
    qwen_text_cfg = qwen_cfg["text_config"]
    assert isinstance(qwen_text_cfg, dict)
    assert qwen_text_cfg["mamba_ssm_dtype"] == "float32"

    qwen_hf = models.model_profile_from_hf_config(qwen_cfg)
    assert qwen_hf.state_dtype == "bf16"
    assert qwen_hf.kv_dtype == "fp8"
    assert models.resolve_model_profile(qwen_cfg).state_dtype == "bf16"

    qwen_override = models.resolve_model_profile("qwen3.5-397b", state_dtype="fp32")
    assert qwen_override.state_dtype == "fp32"
    qwen_hf_override = models.model_profile_from_hf_config(qwen_cfg, state_dtype="fp32")
    assert qwen_hf_override.state_dtype == "fp32"

    kimi_preset = models.resolve_model_profile("kimi-k3")
    assert kimi_preset.state_dtype == "fp32"
    kimi_cfg = load_preset_hf_snapshots()["kimi-k3"]["config"]
    assert isinstance(kimi_cfg, dict)
    assert models.model_profile_from_hf_config(kimi_cfg).state_dtype == "fp32"
    assert models.resolve_model_profile(kimi_cfg).state_dtype == "fp32"


def test_core_limits_matches_live_core_and_drops_supported_chips() -> None:
    """Verify CORE_LIMITS reads live megakernel/core constants and drops dead table."""
    assert not hasattr(constants, "SUPPORTED_CHIPS")
    assert not hasattr(chips, "SUPPORTED_CHIPS")
    assert "SUPPORTED_CHIPS" not in chips.__all__

    core_tiles = core_exec_spec.Tiles()
    limits = constants.CORE_LIMITS
    expected_ranks = (1, 2, 4, 8, 16)
    assert limits == constants.CoreLimits()
    assert limits.max_batch_rows == core_exec_spec.MAX_BATCH_ROWS
    assert constants.CORE_LIMITS.verified_ranks == expected_ranks
    assert limits.chip_kinds == tuple(core_default_profiles.CHIP_BUDGETS.keys())
    expected_ar_slots = 2
    assert limits.max_ar_slots_per_layer == expected_ar_slots
    assert limits.dense_ring_slots == core_tiles.nbd
    assert limits.expert_ring_slots == core_tiles.nbe
    assert limits.dense_slot_bytes == core_tiles.bank
    assert limits.expert_slot_bytes == core_tiles.ebank
    assert limits.vmem_mib == core_tiles.vmem_mib
    assert limits.smem_mib == core_tiles.smem_mib
    assert limits.wide_rows == core_tiles.wide_rows
    assert limits.default_fit_max_rows == core_vmem.DEFAULT_FIT_MAX_ROWS
    assert limits.fit_vmem_headroom_mib == core_vmem.FIT_VMEM_HEADROOM_MIB
    assert limits.default_decode_bucket_top == max(core_rt_constants.DEFAULT_BUCKETS)
    assert limits.default_verify_bucket_top == max(
        core_rt_constants.DEFAULT_VERIFY_BUCKETS
    )


def test_load_measurements_schema_allowlist_and_optional_field_guards(
    tmp_path: Path,
) -> None:
    """Verify measurements parser enforces allowlists, optional types, and chips."""
    bad_schema_payloads: list[dict[str, object]] = [
        {"schema": constants.MEASUREMENTS_SCHEMA, "extra_top_key": 1},
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "source": {"kind": "xplane", "batches": 16},
        },
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "source": {"kind": "xplane", "batch": 0},
        },
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "source": {"kind": "xplane", "tp": 3},
        },
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "launch_gap_us": {"p50": 1.0, "extra_gap": 2.0},
        },
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "host_head_us": {"p50": 1.0, "unit": "us"},
        },
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "step_time_us": {"p50": 100.0, "p90": 50.0},
        },
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "step_time_us": {"p50": 100.0, "n": -1},
        },
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "step_time_us": {"p50": 100.0, "unknown_key": 1},
        },
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "step_coverage": {"fused_eligible_fraction": 0.5, "n": True},
        },
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "step_coverage": {"fused_eligible_fraction": 0.5, "extra": 1},
        },
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "ring_plan": {"dense_slots": 2, "extra_slot": 1},
        },
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "collectives": [
                {"op": "all-reduce", "group_size": 8, "latency_us": 2.0, "bogus": 1}
            ],
        },
    ]
    for bad_payload in bad_schema_payloads:
        with pytest.raises(errors.MegakernelConfigError):
            specs.load_measurements(bad_payload)

    big_int_file = tmp_path / "huge_int.json"
    big_int_file.write_text(
        f'{{"schema": "{constants.MEASUREMENTS_SCHEMA}", '
        f'"step_time_us": {"9" * 5000}}}',
        encoding="utf-8",
    )
    with pytest.raises(errors.MegakernelConfigError, match="Invalid JSON"):
        specs.load_measurements(big_int_file)

    binary_file = tmp_path / "binary.bin"
    binary_file.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(errors.MegakernelConfigError, match="Invalid JSON"):
        specs.load_measurements(binary_file)

    binary_model_payload = {
        "schema": constants.MEASUREMENTS_SCHEMA,
        "source": {"kind": "xplane", "model": str(binary_file)},
    }
    with pytest.raises(errors.MegakernelConfigError, match=r"source\.model"):
        specs.load_measurements(binary_model_payload, model_name="qwen3.5-397b")

    assert specs.public_calibration_path("tpu7x_megacore") is not None
    with pytest.raises(errors.MegakernelConfigError, match="tpu7x_megacore"):
        specs.load_measurements(
            {
                "schema": constants.MEASUREMENTS_SCHEMA,
                "source": {"kind": "xplane", "chip": "tpu7x_megacore"},
            },
            chip_name="tpu7x",
        )


def test_measurements_for_workload_three_tier_scoping_and_evaluate_scopes() -> None:
    """Verify 3-tier field scoping and `evaluate_scopes` measurement validation."""
    profile = advisor.resolve_model_profile("qwen3.5-397b")
    ar_bytes = round(
        16 * profile.hidden_size * constants.DTYPE_BYTES[profile.act_dtype]
    )
    decode_b16_tp8 = specs.WorkloadSpec(phase="decode", batch=16, tp=8, ep=8, pp=1)
    cal_data = specs.load_measurements(
        {
            "schema": constants.MEASUREMENTS_SCHEMA,
            "source": {
                "kind": "xplane",
                "file": "trace.xplane.pb",
                "chip": "tpu7x",
                "model": "qwen3.5-397b",
                "phase": "decode",
                "batch": 16,
                "tp": 8,
            },
            "launch_gap_us": {"p50": 1.2, "p90": 1.5, "n": 10},
            "collectives": [
                {
                    "op": "all-reduce",
                    "group_size": 8,
                    "bytes": ar_bytes,
                    "latency_us": 6.0,
                    "n": 4,
                }
            ],
            "dcn_bw_gbps": 90.0,
            "ring_plan": {"dense_slots": 3, "expert_slots": 3},
            "host_head_us": {"p50": 420.0, "p90": 450.0, "n": 4},
            "step_time_us": {"p50": 5000.0, "p90": 5100.0, "n": 4},
            "per_op_step_us": 5000.0,
            "step_coverage": {
                "fused_eligible_fraction": 0.85,
                "basis": "trace",
                "n": 4,
            },
        },
        chip_name="tpu7x",
        model_name="qwen3.5-397b",
        phase_name="decode",
    )

    exact = specs.measurements_for_workload(cal_data, decode_b16_tp8)
    assert exact is not None
    assert exact.step_time_us == pytest.approx(5000.0)
    assert exact.host_head_p50_us == pytest.approx(420.0)
    assert exact.launch_gap_p50_us == pytest.approx(1.2)
    assert exact.workload_scope_flags == ()

    decode_b4 = dataclasses.replace(decode_b16_tp8, batch=4)
    batch_scoped = specs.measurements_for_workload(cal_data, decode_b4)
    assert batch_scoped is not None
    assert batch_scoped.launch_gap_p50_us == pytest.approx(1.2)
    assert len(batch_scoped.collective_calls) == 1
    assert batch_scoped.dcn_bw_gbps == pytest.approx(90.0)
    assert batch_scoped.ring_plan == specs.RingPlan(dense_slots=3, expert_slots=3)
    assert batch_scoped.host_head_p50_us is None
    assert batch_scoped.step_time_us is None
    assert batch_scoped.per_op_step_us is None
    assert batch_scoped.step_coverage is None
    assert len(batch_scoped.workload_scope_flags) == 1
    assert "mismatch=batch" in batch_scoped.workload_scope_flags[0]

    prefill_wl = specs.WorkloadSpec(phase="prefill", batch=1, isl=1024, tp=8, ep=8)
    phase_cleared = specs.measurements_for_phase(cal_data, "prefill")
    assert phase_cleared is not None
    assert phase_cleared.host_head_p50_us is None
    assert phase_cleared.host_head_p90_us is None
    assert phase_cleared.host_head_n == 0

    prefill_scoped = specs.measurements_for_workload(cal_data, prefill_wl)
    assert prefill_scoped is not None
    assert prefill_scoped.launch_gap_p50_us == pytest.approx(1.2)
    assert prefill_scoped.host_head_p50_us is None
    assert prefill_scoped.step_time_us is None

    no_dims = dataclasses.replace(cal_data, source_batch=None, source_tp=None)
    missing_dims_scoped = specs.measurements_for_workload(no_dims, decode_b16_tp8)
    assert missing_dims_scoped is not None
    assert missing_dims_scoped.launch_gap_p50_us == pytest.approx(1.2)
    assert missing_dims_scoped.host_head_p50_us is None
    assert missing_dims_scoped.step_time_us is None
    assert missing_dims_scoped.workload_scope_flags
    assert "missing_source_batch" in missing_dims_scoped.workload_scope_flags[0]

    with pytest.raises(errors.MegakernelConfigError, match=r"source\.chip"):
        advisor.evaluate_scopes("qwen3.5-397b", decode_b16_tp8, "v6e", cal_data)
    with pytest.raises(errors.MegakernelConfigError, match=r"source\.model"):
        advisor.evaluate_scopes("kimi-k3", decode_b16_tp8, "tpu7x", cal_data)
    with pytest.raises(errors.MegakernelConfigError, match=r"source\.phase"):
        advisor.evaluate_scopes("qwen3.5-397b", prefill_wl, "tpu7x", cal_data)


def test_workload_with_layout_preserves_caller_layer_groups() -> None:
    """Preserve WorkloadSpec.layer_groups when layout.layer_groups is empty."""
    wl = specs.WorkloadSpec(layer_groups=(4, 4))
    preserved = wl.with_layout(models.ParallelLayout(tp=8, ep=8))
    assert preserved.layer_groups == (4, 4)
    overridden = wl.with_layout(models.ParallelLayout(tp=8, ep=8, layer_groups=(8,)))
    assert overridden.layer_groups == (8,)


@pytest.mark.parametrize(
    ("mutation", "expected_match"),
    [
        pytest.param(
            {"moe_quant_algo": "AWQ"},
            "Unsupported mxfp8 moe_quant_algo",
            id="algo-awq",
        ),
        pytest.param(
            {"moe_quant_algo": ""},
            "Unsupported mxfp8 moe_quant_algo",
            id="algo-empty",
        ),
        pytest.param({"group_size": 0}, "group_size must be >= 1", id="group-zero"),
        pytest.param(
            {"group_size": -16},
            "group_size must be >= 1",
            id="group-negative",
        ),
        pytest.param(
            {"weight_block_size": [128, 128]},
            "requires weight_block_size",
            id="block-size-128",
        ),
        pytest.param(
            {"weight_block_size": [1, 16]},
            "requires weight_block_size",
            id="block-size-16",
        ),
    ],
)
def test_mxfp8_rejects_invalid_fields(
    mutation: dict[str, object],
    expected_match: str,
) -> None:
    """Verify invalid mxfp8 quant fields fail closed with specific diagnostics."""
    bad_config = load_hf_snapshot_config("minimax-m3.1-flash")
    quant_cfg = bad_config["quantization_config"]
    assert isinstance(quant_cfg, dict)
    quant_cfg.update(mutation)
    with pytest.raises(models.UnsupportedArchitectureError, match=expected_match):
        models.parse_hf_config_profile(bad_config, name="invalid-mxfp8")


def test_mxfp8_missing_group_size_and_ignored_layers() -> None:
    """Verify mxfp8 missing group_size rejects and ignored_layers skips attention."""
    missing_group_config = load_hf_snapshot_config("minimax-m3.1-flash")
    missing_quant_cfg = missing_group_config["quantization_config"]
    assert isinstance(missing_quant_cfg, dict)
    missing_quant_cfg.pop("group_size", None)
    with pytest.raises(
        models.UnsupportedArchitectureError,
        match="requires positive group_size",
    ):
        models.parse_hf_config_profile(missing_group_config, name="missing-group")

    skipped_attn_config = load_hf_snapshot_config("minimax-m3.1-flash")
    skipped_quant_cfg = skipped_attn_config["quantization_config"]
    assert isinstance(skipped_quant_cfg, dict)
    skipped_quant_cfg["ignored_layers"] = [r"re:.*\.self_attn\.q_proj$"]
    parsed_skipped = models.parse_hf_config_profile(
        skipped_attn_config, name="ignored-attn"
    )
    assert parsed_skipped.weight_dtype == "bf16"
    assert parsed_skipped.expert_dtype == "nvfp4"


def test_expert_weight_block_k_none_inherits_zero_disables() -> None:
    """Verify omitted expert_weight_block_k inherits weight_block_k while 0 disables."""
    dense_block_k = 128
    inherited_profile = models.finalize_model_profile(
        models.ModelProfile(
            name="moe-block-k-contract",
            num_layers=8,
            hidden_size=2048,
            num_attention_heads=16,
            num_kv_heads=4,
            head_dim=128,
            intermediate_size=4096,
            num_experts=64,
            top_k=4,
            moe_intermediate_size=1024,
            weight_dtype="fp8",
            expert_dtype="fp8",
            weight_block_k=dense_block_k,
        )
    )
    explicit_zero_profile = models.finalize_model_profile(
        dataclasses.replace(inherited_profile, expert_weight_block_k=0)
    )
    unblocked_profile = models.finalize_model_profile(
        dataclasses.replace(
            inherited_profile, weight_block_k=0, expert_weight_block_k=0
        )
    )
    assert inherited_profile.expert_weight_block_k is None
    assert explicit_zero_profile.expert_weight_block_k == 0

    vector_only_chip = dataclasses.replace(
        chips.resolve_chip_spec("tpu7x"),
        bf16_flops_per_s=UNBOUNDED_RATE,
        fp8_flops_per_s=UNBOUNDED_RATE,
        int8_flops_per_s=UNBOUNDED_RATE,
        hbm_bw_bytes_per_s=UNBOUNDED_RATE,
    )
    workload = advisor.WorkloadSpec(
        phase="decode",
        batch=16,
        context=4096,
        tp=8,
        ep=8,
        dispatch_regime="zero_floor",
    )
    inherited_us = scope_by_name(
        advisor.evaluate_scopes(inherited_profile, workload, vector_only_chip),
        "per_op",
    ).compute_us
    explicit_zero_us = scope_by_name(
        advisor.evaluate_scopes(explicit_zero_profile, workload, vector_only_chip),
        "per_op",
    ).compute_us
    unblocked_us = scope_by_name(
        advisor.evaluate_scopes(unblocked_profile, workload, vector_only_chip),
        "per_op",
    ).compute_us
    _, _, _, per_layer_attn_params = roofline.compute_attention_params(
        inherited_profile, workload.tp, 1
    )
    base_dense_params = float(inherited_profile.num_layers) * per_layer_attn_params
    expected_dense_delta_us = (
        roofline.subchannel_dequant_time_s(
            roofline.SubchannelDequantSpec(
                streamed_elems=base_dense_params,
                block_k=dense_block_k,
                weight_bytes=constants.DTYPE_BYTES["fp8"],
            ),
            constants.SUBCHANNEL_VPU_OPS_PER_BLOCK * workload.batch * base_dense_params,
            vector_only_chip.vector_f32_ops_per_s,
            strict=False,
        )
        * verdict.MICROSECONDS_PER_SECOND
    )
    assert (explicit_zero_us - unblocked_us) == pytest.approx(
        expected_dense_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )
    experts_local = inherited_profile.num_experts // workload.ep
    miss_prob = (
        1.0 - min(1.0, inherited_profile.top_k / inherited_profile.num_experts)
    ) ** workload.batch
    experts_hit = max(1.0, experts_local * (1.0 - miss_prob))
    routed_expert_params = (
        3 * inherited_profile.moe_intermediate_size * inherited_profile.hidden_size
    )
    routed_elems = (
        float(inherited_profile.num_layers) * experts_hit * routed_expert_params
    )
    flops_moe = (
        2.0
        * inherited_profile.num_layers
        * workload.batch
        * inherited_profile.top_k
        * routed_expert_params
        * experts_local
        / inherited_profile.num_experts
    )
    expected_expert_delta_us = (
        roofline.subchannel_dequant_time_s(
            roofline.SubchannelDequantSpec(
                streamed_elems=routed_elems,
                block_k=dense_block_k,
                weight_bytes=constants.DTYPE_BYTES["fp8"],
            ),
            flops_moe,
            vector_only_chip.vector_f32_ops_per_s,
            strict=False,
        )
        * verdict.MICROSECONDS_PER_SECOND
    )
    assert (inherited_us - explicit_zero_us) == pytest.approx(
        expected_expert_delta_us, abs=2.0 * ROUND_HALF_UNIT_US
    )

    omitted_hf_cfg = load_hf_snapshot_config("qwen3.5-397b")
    assert (
        models.parse_hf_config_profile(
            omitted_hf_cfg, name="qwen-omitted"
        ).expert_weight_block_k
        is None
    )
    explicit_zero_hf_cfg = copy.deepcopy(omitted_hf_cfg)
    explicit_zero_qcfg = explicit_zero_hf_cfg["quantization_config"]
    assert isinstance(explicit_zero_qcfg, dict)
    explicit_zero_qcfg["expert_weight_block_k"] = 0
    assert (
        models.parse_hf_config_profile(
            explicit_zero_hf_cfg, name="qwen-explicit-zero"
        ).expert_weight_block_k
        == 0
    )


@pytest.mark.parametrize(
    ("section_key", "mutation_mode", "updates", "expected_match"),
    [
        pytest.param(
            "quantization_config",
            "replace",
            {
                "quant_method": "fp8",
                "weight_block_size": [1, 128],
                "moe_quant_algo": "nvfp4",
            },
            "only valid with quant_method",
            id="fp8-moe-algo",
        ),
        pytest.param(
            "quantization_config",
            "replace",
            {
                "quant_method": "fp8",
                "weight_block_size": [1, 128],
                "moe_quant_format": "nvfp4-pack-quantized",
            },
            "only valid with quant_method",
            id="fp8-moe-format",
        ),
        pytest.param(
            "quantization_config",
            "update",
            {"expert_dtype": "fp8"},
            "Conflicting expert_dtype",
            id="conflict-quant",
        ),
        pytest.param(
            "text_config",
            "update",
            {"expert_dtype": "fp8"},
            "Conflicting expert_dtype",
            id="conflict-text",
        ),
    ],
)
def test_moe_quant_algo_rejected_outside_mxfp8_and_on_expert_dtype_conflict(
    section_key: str,
    mutation_mode: str,
    updates: dict[str, object],
    expected_match: str,
) -> None:
    """Verify moe_quant_algo rejects non-mxfp8 quant methods and dtype conflicts."""
    bad_cfg = load_hf_snapshot_config("minimax-m3.1-flash")
    if mutation_mode == "replace":
        bad_cfg[section_key] = dict(updates)
    else:
        section = bad_cfg[section_key]
        assert isinstance(section, dict)
        section.update(updates)
    with pytest.raises(models.UnsupportedArchitectureError, match=expected_match):
        models.parse_hf_config_profile(bad_cfg, name=f"reject-{section_key}")


@pytest.mark.parametrize(
    ("updates", "pop_keys", "expected_match"),
    [
        pytest.param(
            {"group_size": 32},
            (),
            "requires group_size=16, got 32",
            id="bad-nvfp4-group",
        ),
        pytest.param(
            {"expert_weight_block_k": 32},
            (),
            "requires expert_weight_block_k=16, got 32",
            id="bad-exp-block-k",
        ),
        pytest.param(
            {"moe_quant_format": "bogus-format"},
            (),
            "Unsupported mxfp8 moe_quant_format",
            id="bad-moe-fmt-bogus",
        ),
        pytest.param(
            {"moe_quant_format": ""},
            (),
            "Unsupported mxfp8 moe_quant_format",
            id="bad-moe-fmt-empty",
        ),
        pytest.param(
            {"moe_quant_format": None},
            (),
            "Unsupported mxfp8 moe_quant_format",
            id="bad-moe-fmt-none",
        ),
        pytest.param(
            {"moe_quant_format": 123},
            (),
            "Unsupported mxfp8 moe_quant_format",
            id="bad-moe-fmt-int",
        ),
        pytest.param(
            {"expert_dtype": "fp8"},
            ("moe_quant_algo", "moe_quant_format"),
            "group_size is only valid for nvfp4 experts",
            id="unused-group-size",
        ),
        pytest.param(
            {"expert_weight_block_k": -16},
            (),
            "expert_weight_block_k must be >= 0",
            id="neg-exp-block-k",
        ),
        pytest.param(
            {"moe_quant_format": "nvfp4-pack-quantized", "expert_dtype": "fp8"},
            ("moe_quant_algo", "group_size"),
            "requires nvfp4 experts",
            id="fmt-non-nvfp4-experts",
        ),
        pytest.param(
            {"moe_quant_algo": 123},
            (),
            "moe_quant_algo must be a string",
            id="non-str-moe-algo",
        ),
        pytest.param(
            {"expert_weight_block_k": None},
            (),
            "expert_weight_block_k must be >= 0, got None",
            id="none-exp-block-k",
        ),
    ],
)
def test_mxfp8_nvfp4_rejects_invalid_quant_fields(
    updates: dict[str, object],
    pop_keys: tuple[str, ...],
    expected_match: str,
) -> None:
    """Verify mxfp8/nvfp4 rejects invalid group_size, moe_quant_format, and block_k."""
    bad_cfg = load_hf_snapshot_config("minimax-m3.1-flash")
    quant_cfg = bad_cfg["quantization_config"]
    assert isinstance(quant_cfg, dict)
    for key in pop_keys:
        quant_cfg.pop(key, None)
    quant_cfg.update(updates)
    with pytest.raises(models.UnsupportedArchitectureError, match=expected_match):
        models.parse_hf_config_profile(bad_cfg, name="invalid-mxfp8-nvfp4")


def test_mxfp8_nvfp4_block_format_and_explicit_block_k() -> None:
    """Verify valid mxfp8/nvfp4 format, explicit weight_block_k, and finalize guard."""
    valid_format_cfg = load_hf_snapshot_config("minimax-m3.1-flash")
    valid_qcfg = valid_format_cfg["quantization_config"]
    assert isinstance(valid_qcfg, dict)
    valid_qcfg["moe_quant_format"] = "nvfp4-pack-quantized"
    parsed_valid = models.parse_hf_config_profile(valid_format_cfg, name="valid-fmt")
    assert parsed_valid.expert_weight_block_k == constants.NVFP4_BLOCK_K

    base_preset = models.resolve_model_profile("minimax-m3.1-flash")
    with pytest.raises(errors.MegakernelConfigError, match="must be >= 0"):
        models.finalize_model_profile(
            dataclasses.replace(base_preset, expert_weight_block_k=-1)
        )

    explicit_dense_cfg = load_hf_snapshot_config("minimax-m3.1-flash")
    explicit_dense_qcfg = explicit_dense_cfg["quantization_config"]
    assert isinstance(explicit_dense_qcfg, dict)
    explicit_dense_block_k = 64
    explicit_dense_qcfg["weight_block_k"] = explicit_dense_block_k
    parsed_explicit_dense = models.parse_hf_config_profile(
        explicit_dense_cfg, name="explicit-dense-block-k"
    )
    assert parsed_explicit_dense.weight_block_k == explicit_dense_block_k


@pytest.mark.parametrize(
    ("apply_override", "expected_match"),
    [
        pytest.param(
            lambda profile: dataclasses.replace(profile, weight_block_k=-1),
            r"weight_block_k must be >= 0, got -1",
            id="neg-weight-block-k",
        ),
    ],
)
def test_finalize_rejects_negative_weight_block_k(
    apply_override: Callable[[models.ModelProfile], models.ModelProfile],
    expected_match: str,
) -> None:
    """Verify finalize_model_profile rejects negative weight_block_k."""
    base_preset = models.resolve_model_profile("minimax-m3.1-flash")
    with pytest.raises(errors.MegakernelConfigError, match=expected_match):
        models.finalize_model_profile(apply_override(base_preset))


def test_canonical_expert_block_k_coverage_and_fail_closed_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CANONICAL_EXPERT_BLOCK_K_BY_DTYPE covers overrides and fails closed."""
    assert models.SUPPORTED_EXPERT_OVERRIDE_DTYPES.issubset(
        models.CANONICAL_EXPERT_BLOCK_K_BY_DTYPE
    )
    trimmed_mapping = {
        dtype_name: block_k
        for dtype_name, block_k in models.CANONICAL_EXPERT_BLOCK_K_BY_DTYPE.items()
        if dtype_name != "fp8"
    }
    monkeypatch.setattr(models, "CANONICAL_EXPERT_BLOCK_K_BY_DTYPE", trimmed_mapping)
    with pytest.raises(
        models.UnsupportedArchitectureError,
        match="missing canonical block_k entry",
    ):
        models.resolve_model_profile("minimax-m3.1-flash", expert_dtype="fp8")


def test_minimax_attention_output_gate_true_fails_closed() -> None:
    """Verify MiniMax text_config.attention_output_gate=True fails closed."""
    gated_config = load_hf_snapshot_config("minimax-m3.1-flash")
    text_config = gated_config["text_config"]
    assert isinstance(text_config, dict)
    assert text_config["attention_output_gate"] is False
    text_config["attention_output_gate"] = True
    parsed_gated = models.parse_hf_config_profile(gated_config, name="minimax-gated")
    assert parsed_gated.has_attn_output_gate is True
    with pytest.raises(
        models.UnsupportedArchitectureError,
        match="matches no validated preset by geometry and config dtypes",
    ):
        models.model_profile_from_hf_config(gated_config)
    with pytest.raises(
        models.UnsupportedArchitectureError,
        match="matches no validated preset by geometry and config dtypes",
    ):
        advisor.resolve_model_profile(gated_config)

    non_bool_config = load_hf_snapshot_config("minimax-m3.1-flash")
    non_bool_text = non_bool_config["text_config"]
    assert isinstance(non_bool_text, dict)
    non_bool_text["attention_output_gate"] = "true"
    with pytest.raises(
        models.UnsupportedArchitectureError,
        match="must be a boolean, got str",
    ):
        models.parse_hf_config_profile(non_bool_config, name="minimax-nonbool-gate")
