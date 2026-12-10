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
"""CLI unit tests for plan, explain, solve, and ceiling subcommands."""

from __future__ import annotations

import argparse
import itertools
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import huggingface_hub.constants as hf_constants
import pytest

from tests.roofline.conftest import (
    FIXTURES_DIR,
    load_locked_bundle,
    load_locked_config,
    run_cli_json,
)
from vllm_torchtpu.roofline import (
    CHIPS,
    EXAMPLE_SCENARIOS,
    TOPOLOGIES,
    CeilingRow,
    Dtypes,
    Parallel,
    ServingRequest,
    SolveOptions,
    TrafficScenario,
    build_example_scenario,
    build_solve_payload,
    cli,
    dtypes_from_hf_config,
    format_parallelism,
    from_hf_config,
    get_solver_assumptions,
    plan,
    solve_serving_plan,
)
from vllm_torchtpu.roofline.cli import _parse_concurrencies
from vllm_torchtpu.roofline.constants import (
    BF16_BYTES,
    CHIP_SPEC_SCHEMA,
    FP8_BYTES,
    UNIT_GIGA,
    UNIT_MICRO,
)
from vllm_torchtpu.roofline.memory import _compute_w_mtp, compute_w_ffn
from vllm_torchtpu.roofline.modules import resolve_mtp_dtypes

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm_torchtpu.roofline import ChipSpec, ModelGeometry, ServingPlan


def _iter_subcommand_options(
    parser: argparse.ArgumentParser,
) -> list[tuple[str, tuple[str, ...], str | None]]:
    """Collect ``(subcommand, option_strings, help)`` across root and subparsers."""
    items: list[tuple[str, tuple[str, ...], str | None]] = []

    def _walk(cmd_name: str, subparser: argparse.ArgumentParser) -> None:
        """Walk parser actions via stdlib attributes lacking public accessors."""
        actions: Sequence[argparse.Action] = getattr(subparser, "_actions", ())
        for action in actions:
            if action.option_strings:
                items.append((cmd_name, tuple(action.option_strings), action.help))
            choices = getattr(action, "choices", None)
            if isinstance(choices, Mapping):
                for sub_name, child in choices.items():
                    if isinstance(child, argparse.ArgumentParser):
                        _walk(str(sub_name), child)

    _walk("root", parser)
    return items


def test_cli_plan_json_schema(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify JSON output schema and hard floor for plan command."""
    expected_concurrency_rows = 2
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(load_locked_config("qwen3_5_397b_fp8.json")))
    rc = cli.main(
        [
            "plan",
            "--config",
            str(cfg_path),
            "--tp",
            "8",
            "--context",
            "1024",
            "--concurrency",
            "1,32",
            "--json",
        ]
    )
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == expected_concurrency_rows
    expected_keys = {
        "concurrency",
        "rows",
        "binding",
        "hard_floor_ms",
        "serial_estimate_ms",
        "tpot_floor_ms",
        "interactivity_ceil_tok_s",
        "output_tput_ceil_per_chip",
        "flag",
    }
    assert set(rows[0].keys()) == expected_keys
    assert rows[0]["concurrency"] == 1
    assert rows[0]["hard_floor_ms"] <= rows[1]["hard_floor_ms"]


def test_cli_explain_spec_window_includes_draft_modules(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify explain command includes speculative draft modules."""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(load_locked_config("qwen3_5_397b_fp8.json")))
    rc = cli.main(
        [
            "explain",
            "--config",
            str(cfg_path),
            "--tp",
            "8",
            "--context",
            "90036",
            "--spec-window",
            "3",
            "--json",
        ]
    )
    assert rc == 0
    mods = json.loads(capsys.readouterr().out)
    names = [m["name"] for m in mods]
    assert "gqa" in names
    assert "draft_gqa" in names
    assert "draft_fc" in names


def test_cli_rejects_non_positive_tp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify explain command exits with usage error on non-positive --tp."""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(load_locked_config("qwen3_5_397b_fp8.json")), encoding="utf-8"
    )
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["explain", "--config", str(cfg_path), "--tp", "0"])
    expected_usage_exit = 2
    assert exc_info.value.code == expected_usage_exit
    stderr_text = capsys.readouterr().err
    assert "--tp" in stderr_text
    assert ">= 1" in stderr_text


def test_cli_plan_axes_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify explain command with MoE expert parallel and FP8 KV cache."""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(load_locked_config("qwen3_5_397b_fp8.json")))
    rc = cli.main(
        [
            "explain",
            "--config",
            str(cfg_path),
            "--tp",
            "8",
            "--context",
            "90036",
            "--moe",
            "ep",
            "--kv-dtype",
            "fp8",
            "--json",
        ]
    )
    assert rc == 0
    mods = json.loads(capsys.readouterr().out)
    total_phys = sum(m["hbm_bytes"] for m in mods)
    mod_map = {m["name"]: m["hbm_bytes"] for m in mods}
    expected_phys = (
        mod_map["gqa"] + mod_map["gdn"] + mod_map["moe"] + mod_map["lm_head"]
    )
    assert total_phys == pytest.approx(expected_phys, rel=1e-06)
    gqa_mod = next(m for m in mods if m["name"] == "gqa")
    assert gqa_mod.get("hbm_bytes_min") is not None
    # Qwen3.5-397B has 15 full_attention layers, 2 KV heads, head_dim=256,
    # FP8 KV (1 B) on TPU7x (128-lane physical alignment -> 256 B/tok logical
    # vs padded alignment with 1 KV head per rank under TP=8).
    # Verify logical HBM <= physical HBM and equals exact analytical KV minus padding.
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    num_full_layers = geometry.layer_types.count("full_attention")
    logical_kv_bytes = float(num_full_layers * 90036 * 2 * 1 * geometry.head_dim) * 1.0
    assert gqa_mod["hbm_bytes_min"] <= gqa_mod["hbm_bytes"]
    assert gqa_mod["hbm_bytes_min"] > logical_kv_bytes


def test_plan_requires_acceptance_length_for_spec_window(tmp_path: Path) -> None:
    """Verify acceptance length requirement when speculative window is positive."""
    geometry = from_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    with pytest.raises(
        ValueError, match="acceptance_length is required when spec_window > 0"
    ):
        plan(
            geometry,
            CHIPS["tpu7x"],
            Parallel(tp=8),
            Dtypes(),
            ServingRequest(context=1024, concurrencies=[1], spec_window=3),
        )
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(load_locked_config("qwen3_5_397b_fp8.json")))
    with pytest.raises(SystemExit) as excinfo:
        cli.main(
            [
                "plan",
                "--config",
                str(cfg_path),
                "--tp",
                "8",
                "--spec-window",
                "3",
                "--context",
                "1024",
            ]
        )
    assert excinfo.value.code != 0


def test_cli_module_dunder_main_help(capsys: pytest.CaptureFixture[str]) -> None:
    """Ensure CLI help output is emitted and exits cleanly."""
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert excinfo.value.code == 0
    assert "usage:" in out.lower()


def test_cli_plan_and_explain_auto_resolve_hf_dtypes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify plan/explain inherit dtypes from HF config when flags omitted."""
    cfg_dict = {
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "hidden_size": 2048,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 8192,
        "vocab_size": 32000,
        "torch_dtype": "float16",
        "quantization_config": {"quant_method": "fp8"},
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg_dict), encoding="utf-8")
    rc_plan = cli.main(
        [
            "plan",
            "--config",
            str(cfg_path),
            "--chip",
            "tpu7x",
            "--tp",
            "4",
            "--context",
            "1024",
            "--concurrency",
            "1,4",
            "--json",
        ]
    )
    assert rc_plan == 0
    plan_auto = json.loads(capsys.readouterr().out)
    expected_concs = 2
    assert len(plan_auto) == expected_concs
    rc_plan_fp8 = cli.main(
        [
            "plan",
            "--config",
            str(cfg_path),
            "--chip",
            "tpu7x",
            "--tp",
            "4",
            "--context",
            "1024",
            "--concurrency",
            "1,4",
            "--weight-dtype",
            "fp8",
            "--json",
        ]
    )
    assert rc_plan_fp8 == 0
    plan_fp8 = json.loads(capsys.readouterr().out)
    assert plan_auto[0]["tpot_floor_ms"] == pytest.approx(plan_fp8[0]["tpot_floor_ms"])
    rc_explain = cli.main(
        [
            "explain",
            "--config",
            str(cfg_path),
            "--chip",
            "tpu7x",
            "--tp",
            "4",
            "--batch",
            "4",
            "--context",
            "1024",
            "--json",
        ]
    )
    assert rc_explain == 0
    explain_auto = json.loads(capsys.readouterr().out)
    rc_explain_bf16 = cli.main(
        [
            "explain",
            "--config",
            str(cfg_path),
            "--chip",
            "tpu7x",
            "--tp",
            "4",
            "--batch",
            "4",
            "--context",
            "1024",
            "--weight-dtype",
            "bf16",
            "--json",
        ]
    )
    assert rc_explain_bf16 == 0
    explain_bf16 = json.loads(capsys.readouterr().out)
    auto_hbm = sum(float(row["hbm_bytes"]) for row in explain_auto)
    bf16_hbm = sum(float(row["hbm_bytes"]) for row in explain_bf16)
    assert auto_hbm < bf16_hbm * 0.75
    bf16_cfg = {
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "hidden_size": 2048,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 8192,
        "vocab_size": 32000,
        "torch_dtype": "bfloat16",
    }
    bf16_cfg_path = tmp_path / "bf16_config.json"
    bf16_cfg_path.write_text(json.dumps(bf16_cfg), encoding="utf-8")
    rc_explain_bf16_auto = cli.main(
        [
            "explain",
            "--config",
            str(bf16_cfg_path),
            "--chip",
            "tpu7x",
            "--tp",
            "4",
            "--batch",
            "4",
            "--context",
            "1024",
            "--json",
        ]
    )
    assert rc_explain_bf16_auto == 0
    explain_bf16_auto = json.loads(capsys.readouterr().out)
    assert sum(float(row["hbm_bytes"]) for row in explain_bf16_auto) == pytest.approx(
        bf16_hbm
    )


def test_cli_chip_spec_hf_overrides_clean_error_and_dtype_label_preservation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --chip-spec, --hf-overrides, clean exit-2 error, and replace() dtypes."""
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    unknown_arch_path = tmp_path / "unknown_arch.json"
    unknown_arch_path.write_text(
        json.dumps(
            {
                "model_type": "unlisted_example_moe",
                "hidden_size": 4096,
                "num_hidden_layers": 4,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 64000,
            }
        ),
        encoding="utf-8",
    )
    qwen35_path = fixtures_dir / "qwen3_5_397b_fp8.json"
    nvfp4_path = fixtures_dir / "qwen3_5_397b_nvfp4.json"

    # Unlisted model_type exits cleanly with code 2.
    rc_fail = cli.main(
        ["plan", "--config", str(unknown_arch_path), "--tp", "8", "--json"]
    )
    expected_error_rc = 2
    assert rc_fail == expected_error_rc
    assert "unlisted_example_moe" in capsys.readouterr().err
    rc_missing = cli.main(
        ["plan", "--config", str(tmp_path / "missing.json"), "--tp", "8"]
    )
    assert rc_missing == expected_error_rc
    assert "ERROR:" in capsys.readouterr().err

    # With --hf-overrides and --chip-spec, plan succeeds end-to-end.
    spec_path = tmp_path / "custom_chip.json"
    spec_path.write_text(
        json.dumps(
            {
                "schema_version": "vllm_torchtpu.roofline.chip_spec/v1",
                "provenance": "projected",
                "base": "tpu7x",
                "name": "tpu7x_custom",
                "hbm_bw": 1e12,
            }
        )
    )
    hf_ov = json.dumps(
        {
            "text_config": {
                "num_hidden_layers": 12,
                "layer_types": ["linear_attention"] * 3
                + ["full_attention"]
                + ["linear_attention"] * 3
                + ["full_attention"]
                + ["linear_attention"] * 3
                + ["full_attention"],
            }
        }
    )
    rc_ok = cli.main(
        [
            "plan",
            "--config",
            str(qwen35_path),
            "--hf-overrides",
            hf_ov,
            "--chip-spec",
            str(spec_path),
            "--tp",
            "8",
            "--concurrency",
            "1",
            "--json",
        ]
    )
    assert rc_ok == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1

    # Partial CLI override preserves untouched NVFP4 expert dtype label via replace().
    nvfp4_cfg = json.loads(nvfp4_path.read_text())
    parsed = cli.build_parser().parse_args(
        ["plan", "--config", str(nvfp4_path), "--tp", "8", "--kv-dtype", "bf16"]
    )
    dt_resolved = cli.resolve_dtypes_from_args(parsed, nvfp4_cfg)
    assert dt_resolved.w_expert_dtype == "nvfp4"
    assert dt_resolved.w_expert_source == "quantization_config"
    assert dt_resolved.kv_dtype == "bf16"
    assert dt_resolved.kv_source == "flag"
    assert dt_resolved.act == "a4"


def test_cli_model_repo_id_from_offline_hf_hub_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --model org/repo resolves cleanly from offline HF_HUB_CACHE."""
    snapshot_dir = (
        tmp_path / "models--Qwen--Qwen3.5-397B-A17B-FP8" / "snapshots" / "rev1"
    )
    snapshot_dir.mkdir(parents=True)
    (snapshot_dir / "config.json").write_text(
        json.dumps(load_locked_config("qwen3_5_397b_fp8.json")),
        encoding="utf-8",
    )
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)
    rc = cli.main(
        [
            "plan",
            "--model",
            "Qwen/Qwen3.5-397B-A17B-FP8",
            "--tp",
            "8",
            "--context",
            "2048",
            "--concurrency",
            "4",
            "--json",
        ]
    )
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1
    assert rows[0]["hard_floor_ms"] > 0.0


def test_cli_ici_bw_override_and_custom_chip_spec_topologies(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --ici-bw-gbps shifts hard_floor_ms and --chip-spec keeps topologies."""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(load_locked_config("qwen3_5_397b_fp8.json")),
        encoding="utf-8",
    )
    rc_base = cli.main(
        [
            "plan",
            "--config",
            str(cfg_path),
            "--tp",
            "8",
            "--concurrency",
            "16",
            "--json",
        ]
    )
    assert rc_base == 0
    base_floor = json.loads(capsys.readouterr().out)[0]["hard_floor_ms"]

    rc_slow = cli.main(
        [
            "plan",
            "--config",
            str(cfg_path),
            "--tp",
            "8",
            "--concurrency",
            "16",
            "--ici-bw-gbps",
            "1",
            "--json",
        ]
    )
    assert rc_slow == 0
    slow_floor = json.loads(capsys.readouterr().out)[0]["hard_floor_ms"]
    assert slow_floor > base_floor

    spec_unwrapped = tmp_path / "custom_chip_unwrapped.json"
    spec_wrapped = tmp_path / "custom_chip_wrapped.json"
    base_spec = {
        "schema_version": "vllm_torchtpu.roofline.chip_spec/v1",
        "name": "custom_topo_chip",
        "base": "tpu7x",
        "provenance": "projected",
    }
    spec_unwrapped.write_text(
        json.dumps(
            {
                **base_spec,
                "topologies": [
                    {
                        "name": "1x4x1",
                        "chip_axes": [1, 4, 1],
                        "wrapped_axes": [False, False, False],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    spec_wrapped.write_text(
        json.dumps(
            {
                **base_spec,
                "topologies": [
                    {
                        "name": "1x4x1",
                        "chip_axes": [1, 4, 1],
                        "wrapped_axes": [False, True, False],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rc_unwrapped = cli.main(
        [
            "plan",
            "--config",
            str(cfg_path),
            "--chip-spec",
            str(spec_unwrapped),
            "--tp",
            "8",
            "--concurrency",
            "16",
            "--ici-bw-gbps",
            "1",
            "--json",
        ]
    )
    assert rc_unwrapped == 0
    unwrapped_floor = json.loads(capsys.readouterr().out)[0]["hard_floor_ms"]

    rc_wrapped = cli.main(
        [
            "plan",
            "--config",
            str(cfg_path),
            "--chip-spec",
            str(spec_wrapped),
            "--tp",
            "8",
            "--concurrency",
            "16",
            "--ici-bw-gbps",
            "1",
            "--json",
        ]
    )
    assert rc_wrapped == 0
    wrapped_floor = json.loads(capsys.readouterr().out)[0]["hard_floor_ms"]
    assert wrapped_floor < unwrapped_floor


@pytest.mark.parametrize("act_flag", ("a4", "fp4", "nvfp4"))
def test_cli_act_flag_accepts_four_bit_aliases(act_flag: str) -> None:
    """Verify --act accepts a4, fp4, and nvfp4 and normalizes them to a4."""
    parsed = cli.build_parser().parse_args(
        ["solve", "--config", "unused.json", "--max-chips", "4", "--act", act_flag]
    )
    resolved = cli.resolve_dtypes_from_args(
        parsed, load_locked_config("qwen3_5_397b_fp8.json")
    )
    assert resolved.act == "a4"


def test_cli_plan_handles_gptq_default_scale_and_catches_invalid_4bit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify GPTQ 4-bit uses base scale bytes and invalid 4-bit returns exit 2."""
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    gptq_cfg = {
        **base_cfg,
        "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128},
    }
    gptq_path = tmp_path / "gptq.json"
    gptq_path.write_text(json.dumps(gptq_cfg), encoding="utf-8")
    rc = cli.main(["plan", "--config", str(gptq_path), "--tp", "8"])
    assert rc == 0
    assert "hard_floor_ms" in capsys.readouterr().out

    bad_cfg = {
        **base_cfg,
        "quantization_config": {"bits": 4, "group_size": 128},
    }
    bad_path = tmp_path / "bad4bit.json"
    bad_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
    rc_bad = cli.main(["plan", "--config", str(bad_path), "--tp", "8"])
    assert rc_bad == 2
    assert "scale_bytes" in capsys.readouterr().err


def test_cli_help_covers_every_solve_flag_and_bound_assumptions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify every CLI flag has help text and solve --help documents bound caveats."""
    parser = cli.build_parser()
    options = _iter_subcommand_options(parser)
    missing_help = [
        (subcmd, opt_strs)
        for subcmd, opt_strs, help_text in options
        if not help_text or help_text == argparse.SUPPRESS
    ]
    assert not missing_help

    all_flags = {opt for _, opt_strs, _ in options for opt in opt_strs}
    solve_flags = {
        opt for subcmd, opt_strs, _ in options if subcmd == "solve" for opt in opt_strs
    }
    assert "--collective-latency-us" in all_flags
    assert "--max-num-batched-tokens" in solve_flags

    with pytest.raises(SystemExit):
        parser.parse_args(["solve", "--help"])
    solve_help = capsys.readouterr().out.lower()
    assert "--pairs" in solve_help
    assert "--hbm-reserve-gb" in solve_help
    assert "full" in solve_help
    assert "recurrent state" in solve_help or "1 state" in solve_help
    assert "layout" in solve_help
    assert "unpadded" in solve_help
    assert "fp8" in solve_help
    assert "bf16" in solve_help
    assert "--kv-dtype" in solve_help
    assert "--state-dtype" in solve_help


@pytest.mark.parametrize("subcmd", ["plan", "explain"])
@pytest.mark.parametrize("output_mode", ["text", "json"])
def test_cli_plan_and_explain_emit_hf_config_diffs_to_stderr(
    subcmd: str,
    output_mode: Literal["text", "json"],
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify plan and explain emit # HF config diffs to stderr only when active."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    base_argv = [subcmd, "--config", str(cfg_path), "--tp", "8"]
    if output_mode == "json":
        base_argv.append("--json")
    rc_default = cli.main(base_argv)
    assert rc_default == 0
    default_cap = capsys.readouterr()
    assert "# HF config diffs:" in default_cap.err
    assert "kv_dtype" in default_cap.err
    assert "state_dtype" in default_cap.err
    assert "# HF config diffs" not in default_cap.out
    if output_mode == "json":
        parsed = json.loads(default_cap.out)
        assert isinstance(parsed, list)
        assert parsed

    rc_restored = cli.main([*base_argv, "--kv-dtype", "bf16", "--state-dtype", "fp32"])
    assert rc_restored == 0
    restored_cap = capsys.readouterr()
    assert "# HF config diffs" not in restored_cap.err
    assert "# HF config diffs" not in restored_cap.out

    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([subcmd, "--help"])
    help_text = capsys.readouterr().out
    assert "--kv-dtype" in help_text
    assert "--state-dtype" in help_text
    assert "FP8" in help_text
    assert "BF16" in help_text


def test_cli_dtype_overrides_record_same_width_diffs_and_flag_names(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI dtype overrides compare labels and record actual CLI flag names."""
    nvfp4_config = load_locked_config("qwen3_5_397b_nvfp4.json")
    fp8_config = load_locked_config("qwen3_5_397b_fp8.json")
    tpu_chip = CHIPS["tpu7x"]

    override_namespace = argparse.Namespace(
        weight_dtype="fp8",
        expert_weight_dtype="fp8",
        aux_dtype=None,
        kv_dtype="int8",
        state_dtype="bf16",
        act_dtype=None,
    )
    resolved_dtypes = cli.resolve_dtypes_from_args(
        override_namespace, nvfp4_config, chip=tpu_chip
    )
    diffs_by_field = {diff.field: diff for diff in resolved_dtypes.hf_config_diffs}
    assert set(diffs_by_field) == {
        "w_dense_dtype",
        "w_expert_dtype",
        "kv_dtype",
        "state_dtype",
    }
    assert diffs_by_field["kv_dtype"].hf_config == "fp8"
    assert diffs_by_field["kv_dtype"].effective == "int8"
    assert "--kv-dtype" in diffs_by_field["kv_dtype"].reason
    assert "--weight-dtype" in diffs_by_field["w_dense_dtype"].reason
    assert "--w-dense-dtype" not in diffs_by_field["w_dense_dtype"].reason
    assert "--expert-weight-dtype" in diffs_by_field["w_expert_dtype"].reason
    assert diffs_by_field["w_expert_dtype"].reason
    assert "--w-expert-dtype" not in diffs_by_field["w_expert_dtype"].reason
    assert "--state-dtype" in diffs_by_field["state_dtype"].reason
    assert resolved_dtypes.w_mtp is None
    assert resolved_dtypes.w_mtp_dtype is None

    noop_expert_ns = argparse.Namespace(
        weight_dtype=None,
        expert_weight_dtype="nvfp4",
        aux_dtype=None,
        kv_dtype=None,
        state_dtype=None,
        act_dtype=None,
    )
    noop_expert_nvfp4 = cli.resolve_dtypes_from_args(
        noop_expert_ns, nvfp4_config, chip=tpu_chip
    )
    assert noop_expert_nvfp4.w_mtp == pytest.approx(BF16_BYTES)
    assert noop_expert_nvfp4.w_mtp_dtype == "bfloat16"
    assert [
        diff
        for diff in noop_expert_nvfp4.hf_config_diffs
        if diff.field == "w_expert_dtype"
    ] == []

    active_expert_ns = argparse.Namespace(
        weight_dtype=None,
        expert_weight_dtype="fp8",
        aux_dtype=None,
        kv_dtype=None,
        state_dtype=None,
        act_dtype=None,
    )
    active_expert_nvfp4 = cli.resolve_dtypes_from_args(
        active_expert_ns, nvfp4_config, chip=tpu_chip
    )
    assert active_expert_nvfp4.w_mtp is None
    assert active_expert_nvfp4.w_mtp_dtype is None
    assert [
        diff
        for diff in active_expert_nvfp4.hf_config_diffs
        if diff.field == "w_expert_dtype"
    ]

    restored_namespace = argparse.Namespace(
        weight_dtype=None,
        expert_weight_dtype=None,
        aux_dtype=None,
        kv_dtype="bf16",
        state_dtype="fp32",
        act_dtype=None,
    )
    restored_fp8 = cli.resolve_dtypes_from_args(
        restored_namespace, fp8_config, chip=tpu_chip
    )
    assert restored_fp8.hf_config_diffs == ()

    alias_namespace = argparse.Namespace(
        weight_dtype="bf16",
        expert_weight_dtype=None,
        aux_dtype=None,
        kv_dtype=None,
        state_dtype=None,
        act_dtype=None,
    )
    alias_nvfp4 = cli.resolve_dtypes_from_args(
        alias_namespace, nvfp4_config, chip=tpu_chip
    )
    assert [
        diff for diff in alias_nvfp4.hf_config_diffs if diff.field == "w_dense_dtype"
    ] == []

    config_path = locked_config_path("qwen3_5_397b_nvfp4.json")
    return_code = cli.main(
        [
            "explain",
            "--config",
            str(config_path),
            "--tp",
            "8",
            "--weight-dtype",
            "fp8",
            "--expert-weight-dtype",
            "fp8",
            "--kv-dtype",
            "int8",
        ]
    )
    assert return_code == 0
    captured = capsys.readouterr()
    assert "# HF config diffs:" in captured.err
    assert "kv_dtype: HF=fp8 -> effective=int8 [flag]" in captured.err
    assert "w_dense_dtype: HF=bfloat16 -> effective=fp8 [flag]" in captured.err
    assert "w_expert_dtype: HF=nvfp4 -> effective=fp8 [flag]" in captured.err


def test_solve_hbm_utilization_flag_and_mutual_exclusion(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --hbm-utilization pricing, validation bounds, and reserve exclusion."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    topo = TOPOLOGIES["2x2x1"]
    util = 0.85
    expected_limit_gb = float(chip.hbm_bytes) * util / UNIT_GIGA
    expected_reserve_gb = float(chip.hbm_bytes) * (1.0 - util) / UNIT_GIGA
    scenario = TrafficScenario(
        name="hbm-util-test",
        isl=4096,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(16,),
        kv_working_set_turns=1.0,
    )
    api_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", topologies=(topo,), hbm_utilization=util),
    )
    assert api_plan.hbm_utilization == pytest.approx(util)
    assert api_plan.hbm_reserve_gb == pytest.approx(expected_reserve_gb, rel=1e-6)
    assert api_plan.candidates
    for pt in api_plan.candidates:
        assert pt.decode_pool.hbm_limit_gb == pytest.approx(expected_limit_gb, rel=1e-6)

    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    rc = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "16",
            "--hbm-utilization",
            "0.85",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["hbm_utilization"] == pytest.approx(util)
    assert payload["hbm_reserve_gb"] == pytest.approx(expected_reserve_gb, rel=1e-6)
    assert payload["candidates"][0]["decode_pool"]["hbm_limit_gb"] == pytest.approx(
        expected_limit_gb, rel=1e-6
    )

    reserve_gb = 25.0
    expected_util_from_reserve = (
        float(chip.hbm_bytes) - reserve_gb * UNIT_GIGA
    ) / float(chip.hbm_bytes)
    reserve_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", topologies=(topo,), hbm_reserve_gb=reserve_gb),
    )
    assert reserve_plan.hbm_reserve_gb == pytest.approx(reserve_gb)
    assert reserve_plan.hbm_utilization == pytest.approx(
        expected_util_from_reserve, rel=1e-9
    )
    rc_reserve = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "16",
            "--hbm-reserve-gb",
            "25.0",
            "--json",
        ]
    )
    assert rc_reserve == 0
    reserve_payload = json.loads(capsys.readouterr().out)
    assert reserve_payload["hbm_reserve_gb"] == pytest.approx(reserve_gb)
    assert reserve_payload["hbm_utilization"] == pytest.approx(
        expected_util_from_reserve, rel=1e-9
    )

    for bad_util in (0.0, -0.1, 1.05, float("nan")):
        with pytest.raises(ValueError, match="hbm_utilization"):
            solve_serving_plan(
                bundle.geometry,
                bundle.dtypes,
                chip,
                scenario,
                SolveOptions(
                    mode="mixed",
                    topologies=(topo,),
                    hbm_utilization=bad_util,
                ),
            )
        rc_bad = cli.main(
            [
                "solve",
                "--config",
                str(cfg_path),
                "--example-scenario",
                "chat-8k1k",
                "--mode",
                "mixed",
                "--max-chips",
                "4",
                "--concurrency",
                "16",
                "--hbm-utilization",
                str(bad_util),
            ]
        )
        assert rc_bad != 0
        capsys.readouterr()

    with pytest.raises(ValueError, match="hbm_utilization"):
        solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            chip,
            scenario,
            SolveOptions(
                mode="mixed",
                topologies=(topo,),
                hbm_reserve_gb=5.0,
                hbm_utilization=0.9,
            ),
        )
    rc_conflict = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "16",
            "--hbm-reserve-gb",
            "5.0",
            "--hbm-utilization",
            "0.9",
        ]
    )
    assert rc_conflict != 0
    assert "hbm" in capsys.readouterr().err.lower()


def test_weight_dtype_flag_preserves_nvfp4_mtp_experts_and_recomputes_act() -> None:
    """Verify --weight-dtype isolates MTP experts and recomputes stale activation."""
    tpu_chip = CHIPS["tpu7x"]
    parallel = Parallel(tp=8, ep=8, moe="ep")
    expected_fp8_bytes = FP8_BYTES
    expected_bf16_bytes = BF16_BYTES

    for fixture_name in ("qwen3_5_397b_nvfp4.json", "glm_5_2_nvfp4.json"):
        config = load_locked_config(fixture_name)
        geometry = from_hf_config(config)
        raw_dtypes = cli.resolve_dtypes_from_args(
            argparse.Namespace(
                weight_dtype=None,
                expert_weight_dtype=None,
                aux_dtype=None,
                kv_dtype=None,
                state_dtype=None,
                act=None,
            ),
            config,
            chip=tpu_chip,
        )
        dense_fp8_dtypes = cli.resolve_dtypes_from_args(
            argparse.Namespace(
                weight_dtype="fp8",
                expert_weight_dtype=None,
                aux_dtype=None,
                kv_dtype=None,
                state_dtype=None,
                act=None,
            ),
            config,
            chip=tpu_chip,
        )
        resolved_mtp = resolve_mtp_dtypes(dense_fp8_dtypes)
        assert resolved_mtp.w_dense == pytest.approx(expected_fp8_bytes)
        assert resolved_mtp.w_expert == pytest.approx(expected_bf16_bytes)
        assert resolved_mtp.w_aux == pytest.approx(expected_bf16_bytes)

        raw_mtp = _compute_w_mtp(
            geometry,
            raw_dtypes,
            parallel,
            compute_w_ffn(geometry, raw_dtypes, parallel),
        )
        dense_fp8_mtp = _compute_w_mtp(
            geometry,
            dense_fp8_dtypes,
            parallel,
            compute_w_ffn(geometry, dense_fp8_dtypes, parallel),
        )
        # Retaining BF16 MTP routed experts preserves > 90% of MTP weights.
        min_preserved_ratio = 0.90
        assert dense_fp8_mtp >= raw_mtp * min_preserved_ratio

        all_fp8_dtypes = cli.resolve_dtypes_from_args(
            argparse.Namespace(
                weight_dtype="fp8",
                expert_weight_dtype="fp8",
                aux_dtype=None,
                kv_dtype=None,
                state_dtype=None,
                act=None,
            ),
            config,
            chip=tpu_chip,
        )
        assert all_fp8_dtypes.act == "a8"
        all_bf16_dtypes = cli.resolve_dtypes_from_args(
            argparse.Namespace(
                weight_dtype="bf16",
                expert_weight_dtype="bf16",
                aux_dtype=None,
                kv_dtype=None,
                state_dtype=None,
                act=None,
            ),
            config,
            chip=tpu_chip,
        )
        assert all_bf16_dtypes.act == "a16"


def test_aux_dtype_flag_halves_nvfp4_mtp_fc_and_records_diff() -> None:
    """Verify --aux-dtype updates MTP fc bytes on NVFP4 configs and logs a diff."""
    tpu_chip = CHIPS["tpu7x"]
    parallel = Parallel(tp=8, ep=8, moe="ep")
    mtp_fc_matrices = 2

    for fixture_name in ("qwen3_5_397b_nvfp4.json", "glm_5_2_nvfp4.json"):
        config = load_locked_config(fixture_name)
        geometry = from_hf_config(config)
        baseline_dtypes = cli.resolve_dtypes_from_args(
            argparse.Namespace(
                weight_dtype=None,
                expert_weight_dtype=None,
                aux_dtype=None,
                kv_dtype=None,
                state_dtype=None,
                act=None,
            ),
            config,
            chip=tpu_chip,
        )
        aux_fp8_dtypes = cli.resolve_dtypes_from_args(
            argparse.Namespace(
                weight_dtype=None,
                expert_weight_dtype=None,
                aux_dtype="fp8",
                kv_dtype=None,
                state_dtype=None,
                act=None,
            ),
            config,
            chip=tpu_chip,
        )
        resolved_mtp = resolve_mtp_dtypes(aux_fp8_dtypes)
        assert resolved_mtp.w_aux == pytest.approx(FP8_BYTES)
        assert resolved_mtp.w_expert == pytest.approx(BF16_BYTES)

        base_mtp = _compute_w_mtp(
            geometry,
            baseline_dtypes,
            parallel,
            compute_w_ffn(geometry, baseline_dtypes, parallel),
        )
        aux_mtp = _compute_w_mtp(
            geometry,
            aux_fp8_dtypes,
            parallel,
            compute_w_ffn(geometry, aux_fp8_dtypes, parallel),
        )
        expected_fc_delta = (
            float(
                mtp_fc_matrices
                * geometry.hidden
                * geometry.hidden
                * geometry.mtp_layers
            )
            * (BF16_BYTES - FP8_BYTES)
            / float(parallel.tp)
        )
        assert base_mtp - aux_mtp == pytest.approx(expected_fc_delta, rel=1e-6)
        aux_diffs = [
            diff
            for diff in aux_fp8_dtypes.hf_config_diffs
            if diff.field == "w_aux_dtype"
        ]
        assert len(aux_diffs) == 1
        assert aux_diffs[0].effective == "fp8"
        assert "--aux-dtype" in aux_diffs[0].reason


def test_disagg_max_instances_one_rejected_and_underbudget_warns(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --max-instances 1 and empty --concurrency fail, and under-budget warns."""
    config_path = locked_config_path("qwen3_5_397b_fp8.json")
    with pytest.raises(SystemExit):
        cli.main(
            [
                "solve",
                "--model",
                str(config_path),
                "--chip",
                "tpu7x",
                "--example-scenario",
                "chat-8k1k",
                "--mode",
                "disagg",
                "--pairs",
                "--max-chips",
                "4",
                "--max-instances",
                "1",
                "--concurrency",
                "8",
            ]
        )
    capsys.readouterr()

    empty_conc_rc = cli.main(
        [
            "solve",
            "--model",
            str(config_path),
            "--chip",
            "tpu7x",
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "",
        ]
    )
    assert empty_conc_rc != 0
    assert "--concurrency must contain positive integers" in capsys.readouterr().err

    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    tpu_chip = CHIPS["tpu7x"]
    topo_4chip = TOPOLOGIES["2x2x1"]
    scenario = TrafficScenario(
        name="under-budget-pair",
        isl=4096,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
    )
    under_budget_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        tpu_chip,
        scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=topo_4chip.num_chips,
            topologies=(topo_4chip,),
        ),
    )
    assert under_budget_plan.prefill_pools
    assert under_budget_plan.decode_pools
    assert not under_budget_plan.candidates
    assert any(
        warning.startswith("NO_DISAGG_PAIR_FITS_BUDGET")
        for warning in under_budget_plan.warnings
    )

    max_total_instances = 3
    capped_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        tpu_chip,
        scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=None,
            max_instances=max_total_instances,
            topologies=(topo_4chip,),
        ),
    )
    assert capped_plan.candidates
    for candidate in capped_plan.candidates:
        assert candidate.prefill_pool is not None
        total_instances = (
            candidate.prefill_pool.instances + candidate.decode_pool.instances
        )
        assert total_instances <= max_total_instances


@pytest.mark.parametrize(
    ("argv", "expected_substrings"),
    [
        (["--help"], ("physical lower bounds", "uncalibrated serial-phase")),
        (
            ["solve", "--help"],
            ("Prune parallel layouts via physical HBM bounds", "uncalibrated"),
        ),
        (["ceiling", "--help"], ("uncalibrated", "physics candidate")),
        (["plan", "--help"], ("hard physical step floors", "uncalibrated")),
    ],
    ids=["root", "solve", "ceiling", "plan"],
)
def test_cli_help_clarifies_physics_pruning_vs_uncalibrated_rankings(
    argv: list[str],
    expected_substrings: tuple[str, ...],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI help distinguishes physical pruning from uncalibrated rankings."""
    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "winning" not in help_text.lower()
    for expected in expected_substrings:
        assert expected in help_text


@pytest.mark.parametrize("mode", ["mixed", "disagg", "auto"])
def test_cli_solve_and_ceiling_support_chip_spec_and_dtype_overrides(
    mode: str,
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify solve and ceiling honor --chip-spec, dtype flags, and 25-field parity."""
    qwen35_path = locked_config_path("qwen3_5_397b_fp8.json")
    spec_path = tmp_path / "custom_chip.json"
    spec_path.write_text(
        json.dumps(
            {
                "schema_version": CHIP_SPEC_SCHEMA,
                "provenance": "projected",
                "base": "tpu7x",
                "name": "tpu7x_override_test",
            }
        ),
        encoding="utf-8",
    )
    common_flags = [
        "--config",
        str(qwen35_path),
        "--chip-spec",
        str(spec_path),
        "--kv-dtype",
        "fp8",
        "--act",
        "a16",
        "--isl",
        "1024",
        "--osl",
        "128",
        "--prefix-hit-rate",
        "0.0",
        "--accept-len",
        "1.0",
        "--think-time-s",
        "0.0",
        "--concurrency",
        "4",
        "--mode",
        mode,
        "--max-chips",
        "8",
        "--json",
    ]
    solve_argv = ["solve", *common_flags]
    if mode in ("disagg", "auto"):
        solve_argv.append("--pairs")
    payload = run_cli_json(capsys, solve_argv)
    assert isinstance(payload, dict)
    assert payload["chip"] == "tpu7x_override_test"
    assert payload["dtypes"]["kv_dtype"] == "fp8"
    assert payload["dtypes"]["kv_source"] == "flag"
    assert payload["dtypes"]["act"] == "a16"
    assert payload["candidates"]

    rc_ceil = cli.main(["ceiling", *common_flags])
    assert rc_ceil == 0
    captured = capsys.readouterr()
    assert "# HF config diffs:" in captured.err
    rows = json.loads(captured.out)
    assert len(rows) == len(payload["candidates"])
    for row, cand in zip(rows, payload["candidates"], strict=True):
        assert len(row) == len(CeilingRow.__annotations__)
        assert row == {
            "est_interactivity_tok_s": cand["est_interactivity_tok_s"],
            "token_throughput_per_chip": cand["token_throughput_per_chip"],
            "output_throughput_per_chip": cand["output_throughput_per_chip"],
            "output_throughput_per_slice": cand["output_throughput_per_slice"],
            "request_rate_qps": cand["request_rate_qps"],
            "est_ttft_ms": cand["est_ttft_ms"],
            "bound_ttft_ms": cand["bound_ttft_ms"],
            "est_tpot_ms": cand["est_tpot_ms"],
            "bound_tpot_ms": cand["bound_tpot_ms"],
            "concurrency": cand["concurrency"],
            "total_chips": cand["total_chips"],
            "decode_instances": cand["decode_pool"]["instances"],
            "prefill_instances": (
                cand["prefill_pool"]["instances"]
                if cand["prefill_pool"] is not None
                else None
            ),
            "mode": cand["mode"],
            "binding_unit": cand["binding"],
            "min_decode_seqs": cand["min_decode_seqs"],
            "floor_throughput_per_chip": cand["floor_throughput_per_chip"],
            "floor_output_throughput_per_chip": cand[
                "floor_output_throughput_per_chip"
            ],
            "floor_output_throughput_per_slice": cand[
                "floor_output_throughput_per_slice"
            ],
            "floor_request_rate_qps": cand["floor_request_rate_qps"],
            "slo_met": cand["slo_met"],
            "slo_verdict": cand["slo_verdict"],
            "is_pareto": cand["is_pareto"],
            "decode_topology": cand["decode_pool"]["topology"],
            "decode_parallelism": format_parallelism(cand["decode_pool"]),
            "decode_residual": cand["decode_pool"]["residual"],
            "decode_moe_dispatch": cand["decode_pool"]["moe_dispatch"],
            "decode_pp_layer_partition": cand["decode_pool"]["pp_layer_partition"],
            "prefill_topology": (
                cand["prefill_pool"]["topology"]
                if cand["prefill_pool"] is not None
                else None
            ),
            "prefill_parallelism": (
                format_parallelism(cand["prefill_pool"])
                if cand["prefill_pool"] is not None
                else None
            ),
            "prefill_residual": (
                cand["prefill_pool"]["residual"]
                if cand["prefill_pool"] is not None
                else None
            ),
            "prefill_moe_dispatch": (
                cand["prefill_pool"]["moe_dispatch"]
                if cand["prefill_pool"] is not None
                else None
            ),
            "prefill_pp_layer_partition": (
                cand["prefill_pool"]["pp_layer_partition"]
                if cand["prefill_pool"] is not None
                else None
            ),
        }


def test_parse_concurrencies_deduplicates_preserving_order() -> None:
    """Verify _parse_concurrencies removes duplicates while preserving order."""
    assert _parse_concurrencies("16,4,16,8,4") == (16, 4, 8)


_USAGE_EXIT_CODE: int = 2


def test_cli_moe_activation_and_ruled_out_reference_text(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --moe-activation flags, ruled-out summary line, and reference text."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")

    rc_pig = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "1",
            "--moe-activation",
            "pigeonhole",
            "--json",
        ]
    )
    assert rc_pig == 0
    pig_payload = json.loads(capsys.readouterr().out)
    supplied = {
        entry["name"]: entry["value"]
        for entry in pig_payload["provenance"]["supplied_values"]
    }
    assert supplied["moe_activation"] == "pigeonhole"

    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "solve",
                "--config",
                str(cfg_path),
                "--example-scenario",
                "chat-8k1k",
                "--mode",
                "mixed",
                "--max-chips",
                "4",
                "--concurrency",
                "1",
                "--moe-activation",
                "bogus",
            ]
        )
    assert exc_info.value.code == _USAGE_EXIT_CODE
    capsys.readouterr()

    rc_ruled = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "1",
            "--tpot-slo-ms",
            "0.001",
            "--reference-layout",
            "TP8 x EP8",
        ]
    )
    assert rc_ruled == 0
    text_out = capsys.readouterr().out
    assert "# Ruled out by SLO:" in text_out
    assert "WARNING:" not in text_out
    assert "enumerated, ruled out by SLO" in text_out


def test_default_output_unchanged_without_supplied_values(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify default solve output and provenance when no supplied flags are set."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    config = load_locked_config("qwen3_5_397b_fp8.json")

    rc_bare = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "8",
            "--concurrency",
            "1,8",
            "--json",
        ]
    )
    assert rc_bare == 0
    payload_bare = json.loads(capsys.readouterr().out)

    rc_zero = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "8",
            "--concurrency",
            "1,8",
            "--hbm-reserve-gb",
            "0",
            "--collective-latency-us",
            "0",
            "--json",
        ]
    )
    assert rc_zero == 0
    payload_zero = json.loads(capsys.readouterr().out)

    assert payload_bare["provenance"]["calibrated"] is False
    assert payload_bare["provenance"]["supplied_values"] == []
    assert payload_zero["provenance"]["calibrated"] is False
    assert payload_zero["provenance"]["supplied_values"] == []
    assert payload_bare["top_k"] == payload_zero["top_k"]
    assert (
        payload_bare["bound_families_by_concurrency"]
        == payload_zero["bound_families_by_concurrency"]
    )

    geometry = from_hf_config(config)
    dtypes = dtypes_from_hf_config(config)
    chip = CHIPS["tpu7x"]
    scenario = replace(EXAMPLE_SCENARIOS["chat-8k1k"], concurrencies=(1, 8))
    direct_plan = solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=8),
    )
    direct_payload = build_solve_payload(
        direct_plan, chip=chip, dtypes=dtypes, model=str(cfg_path)
    )
    direct_json = json.loads(json.dumps(direct_payload))
    assert payload_bare["top_k"] == direct_json["top_k"]
    assert payload_bare["provenance"] == direct_json["provenance"]


_COLLECTIVE_LATENCY_US: float = 10.0


def test_cli_collective_latency_us_sets_calibrated_provenance(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --collective-latency-us > 0 populates calibration provenance."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    config = load_locked_config("qwen3_5_397b_fp8.json")
    rc = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "8",
            "--concurrency",
            "1,8",
            "--collective-latency-us",
            str(int(_COLLECTIVE_LATENCY_US)),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["provenance"]["calibrated"] is True
    supplied = {
        entry["name"]: entry for entry in payload["provenance"]["supplied_values"]
    }
    assert supplied["collective_latency_us"] == {
        "name": "collective_latency_us",
        "flag": "--collective-latency-us",
        "kind": "calibration",
        "value": _COLLECTIVE_LATENCY_US,
        "unit": "us",
    }

    geometry = from_hf_config(config)
    dtypes = dtypes_from_hf_config(config)
    chip = CHIPS["tpu7x"]
    scenario = replace(EXAMPLE_SCENARIOS["chat-8k1k"], concurrencies=(1, 8))
    calibrated_plan = solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="mixed",
            max_chips=8,
            collective_latency_s=_COLLECTIVE_LATENCY_US * UNIT_MICRO,
        ),
    )
    assert calibrated_plan.collective_latency_s > 0.0
    assert calibrated_plan.collective_latency_s == pytest.approx(
        _COLLECTIVE_LATENCY_US * UNIT_MICRO
    )
    direct_payload = build_solve_payload(
        calibrated_plan, chip=chip, dtypes=dtypes, model=str(cfg_path)
    )
    direct_json = json.loads(json.dumps(direct_payload))
    assert payload["provenance"] == direct_json["provenance"]
    assert payload["top_k"] == direct_json["top_k"]


_AGENTIC_64K_ISL: int = 65536
_AGENTIC_64K_OSL: int = 1024
_AGENTIC_64K_SPEC_TOKENS: int = 3


def test_agentic_64k_preset_geometry_contract() -> None:
    """Verify agentic-64k preset populates expected ISL, OSL, hit rate, and spec."""
    scenario = build_example_scenario("agentic-64k")
    assert scenario.isl == _AGENTIC_64K_ISL
    assert scenario.osl == _AGENTIC_64K_OSL
    assert scenario.prefix_hit_rate == pytest.approx(0.88)
    assert scenario.spec_tokens == _AGENTIC_64K_SPEC_TOKENS


_HBM_UTILIZATION_ACTIVE: float = 0.85
_PREFILL_CHUNK_OVERRIDE: int = 1024
_HBM_UTILIZATION_PCT_STR: str = "85.0%"


def test_solve_json_and_html_report_active_solver_assumptions(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --json and --html render active assumptions with --hbm-utilization."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    html_path = tmp_path / "active_assumptions.html"
    rc = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "8",
            "--concurrency",
            "4",
            "--max-num-batched-tokens",
            str(_PREFILL_CHUNK_OVERRIDE),
            "--hbm-utilization",
            str(_HBM_UTILIZATION_ACTIVE),
            "--html",
            str(html_path),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["hbm_utilization"] == pytest.approx(_HBM_UTILIZATION_ACTIVE)
    assumptions = {row["name"]: row for row in payload["solver_assumptions"]}
    assert assumptions["prefill_chunk_tokens"]["value"] == _PREFILL_CHUNK_OVERRIDE
    assert assumptions["hbm_reserve_gb"]["value"] == pytest.approx(
        payload["hbm_reserve_gb"]
    )
    assert assumptions["hbm_utilization"]["value"] == pytest.approx(
        _HBM_UTILIZATION_ACTIVE
    )
    assert assumptions["hbm_utilization"]["flag"] == "--hbm-utilization"
    supplied = {row["name"]: row for row in payload["provenance"]["supplied_values"]}
    assert supplied["hbm_utilization"]["value"] == pytest.approx(
        _HBM_UTILIZATION_ACTIVE
    )
    assert "hbm_reserve_gb" not in supplied

    html_text = html_path.read_text(encoding="utf-8")
    assert "<code>--hbm-utilization=0.85</code> ratio" in html_text
    assert _HBM_UTILIZATION_PCT_STR in html_text
    assert (
        f"<code>--max-num-batched-tokens={_PREFILL_CHUNK_OVERRIDE}</code> tokens"
        in html_text
    )


def test_assumptions_catalog_and_solver_rows_agree_on_ici_kind_and_bound_semantics(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Solver assumption rows accurately state ICI kind and bound/ceiling formulas."""
    catalog_rows = {row["name"]: row for row in get_solver_assumptions(CHIPS["tpu7x"])}
    assert catalog_rows["ici_hop_latency_us"]["kind"] == "assumed"

    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    rc = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "1",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    rows = {row["name"]: row for row in payload["solver_assumptions"]}
    assert rows["ici_hop_latency_us"]["kind"] == "assumed"

    ttft_row = rows["bound_ttft_envelope_formula"]
    assert (
        "step_floor" in str(ttft_row["value"]).lower()
        or "padded" in str(ttft_row["description"]).lower()
    )
    assert "unpadded prefill" not in str(ttft_row["description"]).lower()

    residency_row = rows["bound_tpot_residency"]
    residency_text = f"{residency_row['value']} {residency_row['description']}".lower()
    assert "batch=1" in residency_text or "batch 1" in residency_text
    assert "open-loop" in residency_text
    assert "dual-slo" in residency_text or "closed-loop" in residency_text

    rounding_row = rows["eff_prefill_rounding"]
    rounding_text = f"{rounding_row['value']} {rounding_row['description']}".lower()
    assert "floor(" not in rounding_text
    assert "(1 - h) * isl" in rounding_text
    assert "pcp" in rounding_text
    assert "ceil" in rounding_text


def test_cli_solve_mixed_instances_text_and_reference_top_k(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify mixed text prints decode instances and reference honors --top-k."""
    qwen35_path = locked_config_path("qwen3_5_397b_fp8.json")
    base_argv = [
        "solve",
        "--config",
        str(qwen35_path),
        "--isl",
        "4096",
        "--osl",
        "512",
        "--prefix-hit-rate",
        "0.5",
        "--accept-len",
        "1.0",
        "--think-time-s",
        "0.0",
        "--concurrency",
        "32",
        "--mode",
        "mixed",
        "--decode-topology",
        "2x2x1",
        "--max-chips",
        "8",
    ]
    assert cli.main([*base_argv, "--top-k", "50"]) == 0
    table_text = capsys.readouterr().out
    assert "2x2x1 " in table_text
    assert "2x 2x2x1 " in table_text

    assert cli.main([*base_argv, "--top-k", "10", "--json"]) == 0
    full_payload = json.loads(capsys.readouterr().out)
    top_candidates = full_payload["candidates"]
    min_candidates = 2
    assert len(top_candidates) >= min_candidates
    first_pool = top_candidates[0]["decode_pool"]
    first_sig = (
        first_pool["instances"],
        first_pool["tp"],
        first_pool["dp"],
        first_pool["ep"],
        first_pool["pp"],
        first_pool["pcp"],
    )
    second_pool = next(
        cand["decode_pool"]
        for cand in top_candidates[1:]
        if (
            cand["decode_pool"]["instances"],
            cand["decode_pool"]["tp"],
            cand["decode_pool"]["dp"],
            cand["decode_pool"]["ep"],
            cand["decode_pool"]["pp"],
            cand["decode_pool"]["pcp"],
        )
        != first_sig
    )
    prefix = f"{second_pool['instances']}x " if second_pool["instances"] > 1 else ""
    parts = [
        f"{name}{second_pool[key]}"
        for name, key in (
            ("TP", "tp"),
            ("DP", "dp"),
            ("EP", "ep"),
            ("PP", "pp"),
            ("PCP", "pcp"),
        )
        if second_pool[key] > 1
    ]
    ref_spec = f"{prefix}{' x '.join(parts)}"

    assert (
        cli.main([*base_argv, "--top-k", "1", "--reference-layout", ref_spec, "--json"])
        == 0
    )
    narrow_payload = json.loads(capsys.readouterr().out)
    assert narrow_payload["reference"]["found"] is True
    assert narrow_payload["reference"]["family_in_ordered_top_k"] is False

    assert (
        cli.main(
            [*base_argv, "--top-k", "10", "--reference-layout", ref_spec, "--json"]
        )
        == 0
    )
    wide_payload = json.loads(capsys.readouterr().out)
    assert wide_payload["reference"]["found"] is True
    assert wide_payload["reference"]["family_in_ordered_top_k"] is True

    conc1_argv = [
        "solve",
        "--config",
        str(qwen35_path),
        "--isl",
        "4096",
        "--osl",
        "512",
        "--prefix-hit-rate",
        "0.5",
        "--accept-len",
        "1.0",
        "--think-time-s",
        "0.0",
        "--concurrency",
        "1",
        "--mode",
        "mixed",
        "--max-chips",
        "8",
        "--reference-layout",
        "2x TP8 x EP8",
        "--json",
    ]
    assert cli.main(conc1_argv) == 0
    conc1_payload = json.loads(capsys.readouterr().out)
    assert conc1_payload["reference"]["found"] is False
    assert "exceeds max concurrency 1" in conc1_payload["reference"]["rejected_by"]


_H06_EXIT_ERROR = 2


def test_cli_h06_max_instances_mode_rules(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify H-06 --max-instances mixed/auto allowances and disagg/pairs guards."""
    qwen35_path = locked_config_path("qwen3_5_397b_fp8.json")
    base = [
        "solve",
        "--config",
        str(qwen35_path),
        "--isl",
        "2048",
        "--osl",
        "256",
        "--prefix-hit-rate",
        "0.5",
        "--accept-len",
        "1.0",
        "--think-time-s",
        "0.0",
        "--concurrency",
        "8",
        "--decode-topology",
        "2x2x1",
        "--max-chips",
        "16",
    ]
    assert cli.main([*base, "--mode", "mixed", "--max-instances", "2", "--json"]) == 0
    mixed_payload = json.loads(capsys.readouterr().out)
    assert mixed_payload["max_instances"] == _H06_EXIT_ERROR
    assert all(
        cand["decode_pool"]["instances"] <= _H06_EXIT_ERROR
        for cand in mixed_payload["candidates"]
    )

    assert cli.main([*base, "--mode", "auto", "--max-instances", "1", "--json"]) == 0
    auto_payload = json.loads(capsys.readouterr().out)
    assert auto_payload["max_instances"] == 1
    assert all(cand["mode"] == "mixed" for cand in auto_payload["candidates"])
    assert all(
        cand["decode_pool"]["instances"] == 1 for cand in auto_payload["candidates"]
    )

    for bad_flags in (
        ["--mode", "auto", "--pairs", "--max-instances", "1"],
        ["--mode", "disagg", "--max-instances", "2"],
        ["--mode", "disagg", "--max-num-batched-tokens", "1024"],
        ["--mode", "mixed", "--pairs"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli.main([*base, *bad_flags])
        assert exc_info.value.code == _H06_EXIT_ERROR
        capsys.readouterr()


def test_every_cli_flag_has_help() -> None:
    """Verify every registered CLI flag carries non-empty help text."""
    parser = cli.build_parser()
    options = _iter_subcommand_options(parser)
    assert options
    subcommands = {cmd for cmd, _, _ in options if cmd != "root"}
    assert subcommands == {"solve", "ceiling", "plan", "explain", "inspect"}
    for cmd, opt_strings, help_text in options:
        assert help_text, f"{cmd} {opt_strings} missing help text"


def test_cli_assumptions_text_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --assumptions text output prints aligned catalog and solver tables."""
    assumptions_exit_code = cli.main(["--assumptions"])
    assert assumptions_exit_code == 0
    assump_out = capsys.readouterr().out
    assert "Constants catalog for chip=tpu7x" in assump_out
    assert "Solver assumptions:" in assump_out
    assert "hbm_bytes" in assump_out
    assert "bf16_flops" in assump_out
    assert "hbm_bw" in assump_out
    lines = assump_out.splitlines()
    catalog_header = next(line for line in lines if line.startswith("name "))
    hbm_row = next(line for line in lines if line.startswith("hbm_bytes "))
    assert catalog_header.index("source") == hbm_row.index(
        "tpu7x (jax_tpu_info): per-core HBM capacity"
    )


def test_cli_solve_mixed_ascii_ordered_output(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify solve mixed mode emits aligned ASCII table and ordered summary."""
    config_path = locked_config_path("qwen3_5_397b_fp8.json")
    solve_exit_code = cli.main(
        [
            "solve",
            "--config",
            str(config_path),
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--isl",
            "4096",
            "--osl",
            "512",
            "--prefix-hit-rate",
            "0.0",
            "--accept-len",
            "1.0",
            "--concurrency",
            "16",
            "--top-k",
            "3",
        ]
    )
    assert solve_exit_code == 0
    out = capsys.readouterr().out
    assert "bound_tpot_ms" in out
    assert "# Ordered Candidates by Concurrency" in out
    assert "# c=16:" in out
    assert "#   #1 " in out
    assert "#   #3 " in out
    assert "#   #4 " not in out
    assert "skyline" not in out.lower()


_TOP_K_TWO = 2


def test_cli_ceiling_disagg_pairs_sort_and_top_k(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify ceiling disagg honors --sort-by, --pairs, and --top-k."""
    config_path = locked_config_path("qwen3_5_397b_fp8.json")
    ceiling_exit_code = cli.main(
        [
            "ceiling",
            "--config",
            str(config_path),
            "--mode",
            "disagg",
            "--max-chips",
            "8",
            "--isl",
            "4096",
            "--osl",
            "256",
            "--prefix-hit-rate",
            "0.0",
            "--accept-len",
            "1.0",
            "--concurrency",
            "8",
            "--sort-by",
            "interactivity",
            "--pairs",
            "--top-k",
            str(_TOP_K_TWO),
            "--json",
        ]
    )
    assert ceiling_exit_code == 0
    ceil_rows = json.loads(capsys.readouterr().out)
    assert 1 <= len(ceil_rows) <= _TOP_K_TWO


def test_cli_solve_pool_only_disagg_top_k_and_reference(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify pool-only disagg text honors --top-k and prints reference summary."""
    config_path = locked_config_path("qwen3_5_397b_fp8.json")
    pool_exit_code = cli.main(
        [
            "solve",
            "--config",
            str(config_path),
            "--mode",
            "disagg",
            "--max-chips",
            "8",
            "--isl",
            "4096",
            "--osl",
            "256",
            "--prefix-hit-rate",
            "0.0",
            "--accept-len",
            "1.0",
            "--concurrency",
            "8",
            "--top-k",
            str(_TOP_K_TWO),
            "--reference-layout",
            "P: PP8 / D: TP8 x EP8",
        ]
    )
    assert pool_exit_code == 0
    pool_out = capsys.readouterr().out
    prefill_rows = [ln for ln in pool_out.splitlines() if ln.startswith("prefill ")]
    decode_rows = [ln for ln in pool_out.splitlines() if ln.startswith("decode  ")]
    assert 1 <= len(prefill_rows) <= _TOP_K_TWO
    assert 1 <= len(decode_rows) <= _TOP_K_TWO
    assert "reference P: PP8 / D: TP8 x EP8: not found (" in pool_out


def test_cli_default_ascii_rank1_matches_json_top_k_and_preserves_a4(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify omitted --top-k ASCII rank 1 matches JSON top_k[0] and --act a4 works."""
    config_path = locked_config_path("qwen3_5_397b_fp8.json")
    base_argv = [
        "solve",
        "--config",
        str(config_path),
        "--mode",
        "mixed",
        "--max-chips",
        "4",
        "--isl",
        "4096",
        "--osl",
        "512",
        "--prefix-hit-rate",
        "0.0",
        "--accept-len",
        "1.0",
        "--think-time-s",
        "0.0",
        "--concurrency",
        "1,64",
        "--act-dtype",
        "a4",
    ]
    assert cli.main([*base_argv, "--json"]) == 0
    json_payload = json.loads(capsys.readouterr().out)
    assert json_payload["dtypes"]["act"] == "a4"
    rank1_json = json_payload["top_k"][0]["point"]

    assert cli.main(base_argv) == 0
    ascii_out = capsys.readouterr().out
    assert "act=a4" in ascii_out
    assert "state=bf16 (2B, tpu_serving_bound)" in ascii_out
    rank1_line = next(
        line for line in ascii_out.splitlines() if line.lstrip().startswith("1  ")
    )
    assert str(rank1_json["concurrency"]) in rank1_line
    assert f"{rank1_json['output_throughput_per_chip']:.1f}" in rank1_line

    assert cli.main([*base_argv, "--state-dtype", "bf16"]) == 0
    bf16_out = capsys.readouterr().out
    assert "state=bf16 (2B, flag)" in bf16_out


def test_assumptions_and_pool_table_dynamic_column_alignment(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify assumptions and pool-records tables compute column widths from content."""
    assert cli.main(["--assumptions"]) == 0
    assumptions_out = capsys.readouterr().out
    lines = assumptions_out.splitlines()
    solver_hdr_idx = (
        next(idx for idx, line in enumerate(lines) if line == "Solver assumptions:") + 1
    )
    header = lines[solver_hdr_idx]
    unit_col = header.index("unit")
    source_col = header.index("source")
    desc_col = header.index("description")
    data_rows = [line for line in lines[solver_hdr_idx + 1 :] if line.strip()]
    assert data_rows
    for row in data_rows:
        assert row[unit_col - 2 : unit_col] == "  "
        assert row[source_col - 2 : source_col] == "  "
        assert row[desc_col - 2 : desc_col] == "  "
        assert row[desc_col] != " "

    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    assert (
        cli.main(
            [
                "solve",
                "--config",
                str(cfg_path),
                "--example-scenario",
                "chat-8k1k",
                "--mode",
                "disagg",
                "--max-chips",
                "16",
                "--concurrency",
                "16",
            ]
        )
        == 0
    )
    pool_out = capsys.readouterr().out
    pool_lines = pool_out.splitlines()
    pool_hdr_idx = next(
        idx
        for idx, line in enumerate(pool_lines)
        if line.startswith("role") and "out_tok_chip" in line
    )
    pool_hdr = pool_lines[pool_hdr_idx]
    tput_end = pool_hdr.index("out_tok_chip") + len("out_tok_chip")
    pool_rows = [
        line
        for line in pool_lines[pool_hdr_idx + 1 :]
        if line.startswith(("prefill ", "decode "))
    ]
    assert pool_rows
    for row in pool_rows:
        assert len(row) >= tput_end
        assert row[tput_end : tput_end + 2] == "  "

    assert cli.main(["inspect", "--config", str(cfg_path)]) == 0
    inspect_out = capsys.readouterr().out
    assert "geometry: layers=" in inspect_out


def test_cli_collective_latency_aux_dtype_and_hbm_help_strings() -> None:
    """Verify CLI help accurately states hop latency, aux role scope, and core HBM."""
    parser = cli.build_parser()
    options_by_flag: dict[str, str] = {}
    for _cmd, opt_strings, help_text in _iter_subcommand_options(parser):
        for flag in opt_strings:
            options_by_flag.setdefault(flag, help_text)

    coll_help = options_by_flag["--collective-latency-us"]
    assert "per-hop ICI" in coll_help
    assert "estimates" in coll_help
    assert "unit: us, scope: hop" in coll_help

    aux_help = options_by_flag["--aux-dtype"]
    assert "auxiliary projection" in aux_help
    assert "w_aux" in aux_help
    assert "MTP" in aux_help
    assert "not router, embedding, or LM-head" in aux_help

    assert "per-core HBM" in options_by_flag["--hbm-reserve-gb"]
    assert "full chip HBM" not in options_by_flag["--hbm-reserve-gb"]
    assert "per-core HBM" in options_by_flag["--hbm-utilization"]


def test_reference_layout_rejection_ignores_max_instances_and_ruled_out(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reference report skips false single-slice max_chips and ruled-out re-explains."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    single_slice_chips = 4
    axis_two = 2
    spec_path = tmp_path / "chip_two_slices.json"
    spec_path.write_text(
        json.dumps(
            {
                "schema_version": CHIP_SPEC_SCHEMA,
                "provenance": "jax_tpu_info",
                "name": "tpu7x_two_slices",
                "base": "tpu7x",
                "topologies": [
                    {"name": "2x2x1", "chip_axes": [axis_two, axis_two, 1]},
                    {"name": "2x2x2", "chip_axes": [axis_two, axis_two, axis_two]},
                ],
            }
        ),
        encoding="utf-8",
    )
    real_solve = cli.solve_serving_plan

    def _solve_with_nonzero_max_instances_budget(
        geometry: ModelGeometry,
        dtypes: Dtypes,
        chip_spec: ChipSpec,
        scenario: TrafficScenario,
        options: SolveOptions | None = None,
    ) -> ServingPlan:
        """Simulate a non-zero plan budget alongside budget_source=max_instances."""
        fast_opts = (
            replace(options, topologies=(TOPOLOGIES["2x2x1"],))
            if options is not None
            else options
        )
        plan_obj = real_solve(geometry, dtypes, chip_spec, scenario, fast_opts)
        return replace(
            plan_obj, budget=single_slice_chips, budget_source="max_instances"
        )

    monkeypatch.setattr(
        cli, "solve_serving_plan", _solve_with_nonzero_max_instances_budget
    )
    payload = run_cli_json(
        capsys,
        [
            "solve",
            "--config",
            str(cfg_path),
            "--chip-spec",
            str(spec_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "disagg",
            "--pairs",
            "--max-instances",
            "2",
            "--concurrency",
            "8",
            "--reference-layout",
            "P:TP16 / D:TP16",
            "--json",
        ],
    )
    monkeypatch.setattr(cli, "solve_serving_plan", real_solve)
    assert isinstance(payload, dict)
    ref = payload["reference"]
    assert isinstance(ref, dict)
    assert "no searched slice has that many" not in str(ref.get("rejected_by", ""))

    # When a reference layout is already in ruled_out_candidates, skip explain call.
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    tight_scenario = TrafficScenario(
        name="tight-slo",
        isl=8192,
        osl=1024,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        kv_working_set_turns=1.0,
        ttft_slo_ms=0.01,
        tpot_slo_ms=0.01,
        concurrencies=(8,),
    )
    tight_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        tight_scenario,
        SolveOptions(
            mode="mixed",
            max_chips=single_slice_chips,
            topologies=(TOPOLOGIES["2x2x1"],),
        ),
    )
    assert tight_plan.ruled_out_candidates
    ruled_pool = tight_plan.ruled_out_candidates[0].decode_pool
    ref_label = format_parallelism(
        {
            "tp": ruled_pool.tp,
            "dp": ruled_pool.dp,
            "pp": ruled_pool.pp,
            "pcp": ruled_pool.pcp,
            "ep": ruled_pool.ep,
            "kv_split": ruled_pool.kv_split,
        }
    )
    explain_calls = 0

    def _fail_if_called(*_args: object, **_kwargs: object) -> str:
        """Record any unexpected explain_layout_rejection call."""
        nonlocal explain_calls
        explain_calls += 1
        return "unexpected"

    monkeypatch.setattr(cli, "explain_layout_rejection", _fail_if_called)
    exit_code = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--chip-spec",
            str(spec_path),
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--isl",
            "8192",
            "--osl",
            "1024",
            "--prefix-hit-rate",
            "0.0",
            "--accept-len",
            "1.0",
            "--ttft-slo-ms",
            "0.01",
            "--tpot-slo-ms",
            "0.01",
            "--concurrency",
            "8",
            "--reference-layout",
            ref_label,
            "--json",
        ]
    )
    assert exit_code in (0, 1)
    assert explain_calls == 0


def test_assumptions_reflects_active_cli_overrides_and_custom_chip_precisions(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --assumptions prints active CLI overrides and nonzero chip FLOPs."""
    custom_spec = tmp_path / "custom_precisions.json"
    custom_spec.write_text(
        json.dumps(
            {
                "schema_version": CHIP_SPEC_SCHEMA,
                "provenance": "jax_tpu_info",
                "name": "custom_multi_prec",
                "base": "tpu7x",
                "fp4_flops": 4.6e15,
                "int8_flops": 2.3e15,
                "int4_flops": 4.6e15,
                "supports_int8_matmul": True,
                "supports_int4_matmul": True,
            }
        ),
        encoding="utf-8",
    )
    expected_chunk_tokens = 4096
    assump_rc = cli.main(
        [
            "--assumptions",
            "--json",
            "--chip-spec",
            str(custom_spec),
            "--hbm-reserve-gb",
            "12.5",
            "--max-num-batched-tokens",
            str(expected_chunk_tokens),
            "--collective-latency-us",
            "1.5",
            "--moe-activation",
            "pigeonhole",
        ]
    )
    assert assump_rc == 0
    payload = json.loads(capsys.readouterr().out)
    catalog = payload["catalog"]
    assert catalog["fp4_flops"]["value"] == pytest.approx(4.6e15)
    assert catalog["int8_flops"]["value"] == pytest.approx(2.3e15)
    assert catalog["int4_flops"]["value"] == pytest.approx(4.6e15)
    rows = {row["name"]: row for row in payload["solver_assumptions"]}
    assert rows["hbm_reserve_gb"]["value"] == pytest.approx(12.5)
    assert rows["prefill_chunk_tokens"]["value"] == expected_chunk_tokens
    assert rows["collective_latency_us"]["value"] == pytest.approx(1.5)
    assert rows["ep_uniform_routing"]["value"] == "pigeonhole"

    util_rc = cli.main(
        [
            "--assumptions",
            "--json",
            "--hbm-utilization",
            "0.85",
        ]
    )
    assert util_rc == 0
    util_payload = json.loads(capsys.readouterr().out)
    util_rows = {row["name"]: row for row in util_payload["solver_assumptions"]}
    assert util_rows["hbm_utilization"]["value"] == pytest.approx(0.85)
    assert util_rows["hbm_utilization"]["source"] == "cli"

    default_rc = cli.main(["--assumptions", "--json"])
    assert default_rc == 0
    default_payload = json.loads(capsys.readouterr().out)
    default_catalog = default_payload["catalog"]
    for zero_prec in ("fp4_flops", "int8_flops", "int4_flops"):
        assert zero_prec not in default_catalog
    default_rows = {row["name"]: row for row in default_payload["solver_assumptions"]}
    assert "hbm_utilization" not in default_rows


def test_inspect_supports_dtype_overrides_and_prints_hf_config_diffs(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify inspect wires dtype overrides, text diffs, and JSON geometry dict."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    text_rc = cli.main(
        [
            "inspect",
            "--config",
            str(cfg_path),
            "--kv-dtype",
            "bf16",
            "--weight-dtype",
            "bf16",
        ]
    )
    assert text_rc == 0
    text_out = capsys.readouterr().out
    assert "# Dtypes:" in text_out
    assert "kv=bf16" in text_out
    assert "# HF config diffs:" in text_out

    json_rc = cli.main(
        [
            "inspect",
            "--config",
            str(cfg_path),
            "--kv-dtype",
            "bf16",
            "--json",
        ]
    )
    assert json_rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload["geometry"], dict)
    assert payload["dtypes"]["kv_dtype"] == "bf16"
    assert payload["dtypes"]["hf_config_diffs"]


def test_solve_ascii_table_aligns_dual_role_and_skips_empty_header_when_all_ruled_out(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify dynamic role width and empty-table suppression when all ruled out."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    dual_rc = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--isl",
            "4096",
            "--osl",
            "512",
            "--prefix-hit-rate",
            "0.0",
            "--accept-len",
            "1.0",
            "--concurrency",
            "1",
            "--top-k",
            "2",
        ]
    )
    assert dual_rc == 0
    dual_lines = capsys.readouterr().out.splitlines()
    hdr_idx = next(
        idx for idx, line in enumerate(dual_lines) if line.strip().startswith("rank ")
    )
    hdr_line = dual_lines[hdr_idx]
    mode_col = hdr_line.index("mode")
    dual_rows = [
        line
        for line in dual_lines[hdr_idx + 1 :]
        if line.strip() and not line.startswith("#")
    ]
    assert any("max_throughput+max_interactivity" in row for row in dual_rows)
    for row in dual_rows:
        assert row[mode_col : mode_col + 5] == "mixed"

    ruled_rc = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--isl",
            "8192",
            "--osl",
            "1024",
            "--prefix-hit-rate",
            "0.0",
            "--accept-len",
            "1.0",
            "--ttft-slo-ms",
            "0.001",
            "--tpot-slo-ms",
            "0.001",
            "--concurrency",
            "8",
        ]
    )
    assert ruled_rc == 0
    ruled_out = capsys.readouterr().out
    assert "rank  role" not in ruled_out
    assert "[ruled_out]" in ruled_out


@pytest.mark.parametrize(
    "override_flags",
    [
        ["--hbm-reserve-gb", "nan"],
        ["--hbm-reserve-gb", "-5"],
        ["--hbm-utilization", "nan"],
        ["--hbm-utilization", "2.0"],
        ["--hbm-utilization", "0"],
        ["--hbm-reserve-gb", "10", "--hbm-utilization", "0.8"],
        ["--max-num-batched-tokens", "-1"],
        ["--collective-latency-us", "-2"],
        ["--collective-latency-us", "nan"],
        ["--moe-activation", "nonsense"],
    ],
)
@pytest.mark.parametrize("as_json", [False, True])
def test_assumptions_rejects_invalid_and_conflicting_solver_overrides(
    capsys: pytest.CaptureFixture[str],
    override_flags: list[str],
    *,
    as_json: bool,
) -> None:
    """Verify --assumptions rejects invalid or conflicting overrides with exit 2."""
    argv = ["--assumptions", *(["--json"] if as_json else []), *override_flags]
    exit_code = cli.main(argv)
    assert exit_code == cli.EXIT_ERROR
    captured = capsys.readouterr()
    assert "ERROR:" in captured.err
    assert not captured.out


def test_solve_html_existing_directory_exits_cleanly(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify solve --html pointing at an existing directory exits 2 cleanly."""
    config_path = locked_config_path("glm_5_2_fp8.json")
    exit_code = cli.main(
        [
            "solve",
            "--config",
            str(config_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "8",
            "--concurrency",
            "4",
            "--html",
            str(tmp_path),
        ]
    )
    assert exit_code == cli.EXIT_ERROR
    assert "ERROR:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv_suffix",
    [
        ["inspect", "--collective-latency-us", "-5"],
        ["--collective-latency-us", "-5", "inspect"],
        ["--max-num-batched-tokens", "512", "plan", "--tp", "8"],
        ["--hbm-reserve-gb", "10", "plan", "--tp", "8"],
        ["--hbm-utilization", "0.5", "plan", "--tp", "8"],
        ["--moe-activation", "pigeonhole", "plan", "--tp", "8"],
        ["--max-num-batched-tokens", "512", "explain", "--tp", "8"],
        ["--hbm-reserve-gb", "10", "inspect"],
        ["explain", "--tp", "8", "--rows-per-seq", "4", "--spec-window", "2"],
    ],
)
def test_subcommands_reject_unused_solver_flags_and_explain_spec_rows_conflict(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
    argv_suffix: list[str],
) -> None:
    """Verify subcommands reject unused root solver flags and explain conflicts."""
    config_path = locked_config_path("glm_5_2_fp8.json")
    sub_idx = next(
        idx
        for idx, token in enumerate(argv_suffix)
        if token in {"plan", "explain", "inspect"}
    )
    argv = [
        *argv_suffix[: sub_idx + 1],
        "--config",
        str(config_path),
        *argv_suffix[sub_idx + 1 :],
    ]
    if argv_suffix[0] == "explain" and "--spec-window" in argv_suffix:
        exit_code = cli.main(argv)
        assert exit_code == cli.EXIT_ERROR
        assert "ERROR:" in capsys.readouterr().err
        return
    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)
    assert exc_info.value.code == cli.EXIT_ERROR
    capsys.readouterr()


def test_solve_text_settings_recommended_and_omitted_pool_rows(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify solve text output restores # Settings, # Recommended, and pool note."""
    config_path = locked_config_path("glm_5_2_fp8.json")
    base = [
        "solve",
        "--config",
        str(config_path),
        "--example-scenario",
        "chat-8k1k",
        "--max-chips",
        "8",
        "--concurrency",
        "4",
        "--top-k",
        "1",
    ]
    assert cli.main([*base, "--mode", "disagg", "--pairs"]) == 0
    disagg_out = capsys.readouterr().out
    assert "# Dtypes:" in disagg_out
    assert "act=" in disagg_out
    assert "# Settings: hbm_utilization=" in disagg_out
    assert "# Recommended: disagg " in disagg_out
    assert "prefill/decode pool rows omitted because pairs are shown" in disagg_out

    assert (
        cli.main(
            [
                *base,
                "--mode",
                "mixed",
                "--ttft-slo-ms",
                "0.001",
                "--tpot-slo-ms",
                "0.001",
            ]
        )
        == 0
    )
    infeasible_out = capsys.readouterr().out
    assert "# Settings: hbm_utilization=" in infeasible_out
    assert "# Recommended: none (no candidate met the SLO)" in infeasible_out


def test_dtype_override_grid_preserves_act_aliasing_tied_roles_and_block_labels(
    locked_config_path: Callable[[str], Path],
) -> None:
    """Verify dtype override properties across weight, expert, aux, act, and KV."""
    chip = CHIPS["tpu7x"]
    glm_fp8 = load_locked_config("glm_5_2_fp8.json")
    w8a16_moe: dict[str, object] = {
        "model_type": "qwen3_5_moe",
        "num_hidden_layers": 4,
        "hidden_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "num_experts": 16,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 512,
        "vocab_size": 32000,
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "weight_only": True,
            "quantize_lm_head": True,
            "quantize_router": True,
            "quantize_conv": True,
        },
    }
    w8a16_dense: dict[str, object] = {
        "model_type": "qwen3_5_moe",
        "num_hidden_layers": 4,
        "hidden_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "intermediate_size": 2048,
        "num_experts": 0,
        "vocab_size": 32000,
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "w8a16",
            "quantize_lm_head": True,
            "kv_cache_scheme": "fp8_e4m3",
        },
    }
    for weight_dt, expert_dt, aux_dt, act_dt in itertools.product(
        (None, "fp8", "bf16"),
        (None, "fp8", "mxfp4"),
        (None, "fp8", "bf16"),
        (None, "a16", "a8"),
    ):
        ns = argparse.Namespace(
            weight_dtype=weight_dt,
            expert_weight_dtype=expert_dt,
            aux_dtype=aux_dt,
            kv_dtype=None,
            state_dtype=None,
            act_dtype=act_dt,
        )
        # Explicit --weight-dtype fp8 overrides fp8_block to 1.0 byte (RFC #2461).
        dt_glm = cli.resolve_dtypes_from_args(ns, glm_fp8, chip=chip)
        if weight_dt == "fp8":
            assert dt_glm.w_dense == pytest.approx(FP8_BYTES)
            assert dt_glm.w_dense_source == "flag"
        if act_dt is None and weight_dt is None and expert_dt == "mxfp4":
            assert dt_glm.act == "a8"

        # W8A16 MoE keeps a16 when no weight change requires narrowing/raising.
        dt_w8_moe = cli.resolve_dtypes_from_args(ns, w8a16_moe, chip=chip)
        if act_dt is None and weight_dt is None and expert_dt in (None, "fp8"):
            assert dt_w8_moe.act == "a16"
        if weight_dt == "bf16":
            assert dt_w8_moe.lm_head == pytest.approx(BF16_BYTES)
            assert dt_w8_moe.router == pytest.approx(BF16_BYTES)
            assert dt_w8_moe.conv == pytest.approx(BF16_BYTES)

        # Dense-only W8A16 ignores unused expert flags and normalizes fp8 KV label.
        dt_w8_dense = cli.resolve_dtypes_from_args(ns, w8a16_dense, chip=chip)
        assert dt_w8_dense.kv_dtype == "fp8"
        if act_dt is None and weight_dt is None:
            assert dt_w8_dense.act == "a16"
        if aux_dt == "fp8":
            assert dt_w8_dense.w_aux_source == "flag"
    assert locked_config_path("glm_5_2_fp8.json").is_file()


def test_cli_html_layer1_envelope_invariant_to_top_k(tmp_path: Path) -> None:
    """Check CLI --html receives untruncated payload even when --top-k 1 is set."""
    cfg = str(FIXTURES_DIR / "glm_5_2_fp8.json")
    html_full = tmp_path / "full.html"
    html_k1 = tmp_path / "k1.html"
    base_argv = [
        "solve",
        "--config",
        cfg,
        "--example-scenario",
        "coding-agent",
        "--mode",
        "mixed",
        "--max-chips",
        "4",
        "--concurrency",
        "1,16,128",
        "--tpot-slo-ms",
        "5.0",
    ]
    assert cli.main([*base_argv, "--html", str(html_full)]) == 0
    assert cli.main([*base_argv, "--top-k", "1", "--html", str(html_k1)]) == 0
    txt_full = html_full.read_text(encoding="utf-8")
    txt_k1 = html_k1.read_text(encoding="utf-8")
    pat = re.compile(r"Max Output Ceiling.*?([0-9,]+\.[0-9]+)", re.DOTALL)
    m_full, m_k1 = pat.search(txt_full), pat.search(txt_k1)
    assert m_full is not None
    assert m_k1 is not None
    assert m_k1.group(1) == m_full.group(1)


def test_cli_dtypes_preamble_distinguishes_fp8_block_width(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check # Dtypes prints 6 significant digits so fp8_block 1.00024B is visible."""
    argv = [
        "inspect",
        "--config",
        str(FIXTURES_DIR / "glm_5_2_fp8.json"),
    ]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "fp8_block (1.00024B," in out


def test_cli_html_reference_report_untruncated_under_top_k(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check S4: --html --top-k 1 attaches untruncated reference report to HTML."""
    cfg = str(FIXTURES_DIR / "qwen3_5_397b_fp8.json")
    base_argv = [
        "solve",
        "--config",
        cfg,
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "mixed",
        "--max-chips",
        "4",
        "--concurrency",
        "16",
    ]
    assert cli.main([*base_argv, "--json"]) == 0
    full_cands = json.loads(capsys.readouterr().out)["candidates"]
    # Pick a valid layout outside the rank-1 family so top-k=1 drops it from JSON.
    first_pool = full_cands[0]["decode_pool"]
    ref_pool = next(
        cand["decode_pool"]
        for cand in full_cands[1:]
        if (
            cand["decode_pool"]["tp"],
            cand["decode_pool"]["dp"],
            cand["decode_pool"]["ep"],
            cand["decode_pool"]["pp"],
        )
        != (
            first_pool["tp"],
            first_pool["dp"],
            first_pool["ep"],
            first_pool["pp"],
        )
    )
    ref_spec = (
        f"TP{ref_pool['tp']} x DP{ref_pool['dp']} x "
        f"EP{ref_pool['ep']} x PP{ref_pool['pp']}"
    )
    html_path = tmp_path / "ref_k1.html"
    assert (
        cli.main(
            [
                *base_argv,
                "--reference-layout",
                ref_spec,
                "--top-k",
                "1",
                "--json",
                "--html",
                str(html_path),
            ]
        )
        == 0
    )
    json_payload = json.loads(capsys.readouterr().out)
    assert json_payload["reference"]["found"] is True
    assert json_payload["reference"]["family_in_ordered_top_k"] is False
    html_text = html_path.read_text(encoding="utf-8")
    assert '"family_in_ordered_top_k":true' in html_text


_RED_TOP_K = 3
_EXIT_EMPTY_FRONTIER = 1
_EXIT_USAGE_ERROR = 2
_HBM_UTIL_90 = 0.9


def test_cli_text_roles_invariant_to_top_k(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify solve text frontier_role matches JSON and stays invariant to --top-k."""
    cfg = str(FIXTURES_DIR / "qwen3_5_397b_fp8.json")
    base_argv = [
        "solve",
        "--config",
        cfg,
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "mixed",
        "--max-chips",
        "4",
        "--top-k",
        str(_RED_TOP_K),
    ]
    assert cli.main([*base_argv, "--json"]) == 0
    json_payload = json.loads(capsys.readouterr().out)
    json_roles = [row["frontier_role"] for row in json_payload["top_k"]]
    assert len(json_roles) == _RED_TOP_K

    assert cli.main(base_argv) == 0
    text_out = capsys.readouterr().out
    row_re = re.compile(r"^\s*(\d+)\s+(\S+)\s+(?:mixed|disagg)\s+")
    text_roles = [
        match.group(2)
        for line in text_out.splitlines()
        if (match := row_re.match(line)) is not None
    ]
    assert text_roles == json_roles


def test_cli_solve_empty_frontier_exits_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify solve exits 1 when candidates and both pool lists are empty."""
    cfg = str(FIXTURES_DIR / "glm_5_2_fp8.json")
    base_argv = [
        "solve",
        "--config",
        cfg,
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        "mixed",
        "--max-chips",
        "4",
        "--concurrency",
        "1",
        "--hbm-utilization",
        "0.05",
    ]
    rc_text = cli.main(base_argv)
    text_out = capsys.readouterr().out
    assert rc_text == _EXIT_EMPTY_FRONTIER
    assert "# Recommended: none (no feasible candidate)" in text_out

    rc_json = cli.main([*base_argv, "--json"])
    json_out = json.loads(capsys.readouterr().out)
    assert rc_json == _EXIT_EMPTY_FRONTIER
    assert json_out["candidates"] == []
    assert json_out["prefill_pools"] == []
    assert json_out["decode_pools"] == []


def test_cli_pd_enables_pair_guards_and_ici_bw_error_names_flag(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --pd enables pair guards, --ici-bw-gbps names flag, and ceiling bounds."""
    cfg = str(FIXTURES_DIR / "qwen3_5_397b_fp8.json")
    with pytest.raises(SystemExit) as exc_low_inst:
        cli.main(
            [
                "solve",
                "--config",
                cfg,
                "--example-scenario",
                "chat-8k1k",
                "--prefill-topology",
                "2x2x1",
                "--decode-topology",
                "2x2x1",
                "--pd",
                "1:1",
                "--max-instances",
                "1",
                "--concurrency",
                "64",
                "--json",
            ]
        )
    assert exc_low_inst.value.code == _EXIT_USAGE_ERROR
    err_low = capsys.readouterr().err
    assert "--max-instances must be >=" in err_low

    rc_pd = cli.main(
        [
            "solve",
            "--config",
            cfg,
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "disagg",
            "--pd",
            "1:1",
            "--max-instances",
            "2",
            "--max-chips",
            "8",
            "--concurrency",
            "1",
            "--json",
        ]
    )
    capsys.readouterr()
    assert rc_pd == 0

    rc_ici = cli.main(
        [
            "solve",
            "--config",
            cfg,
            "--example-scenario",
            "chat-8k1k",
            "--max-chips",
            "4",
            "--ici-bw-gbps",
            "-5",
        ]
    )
    err_ici = capsys.readouterr().err
    assert rc_ici == _EXIT_USAGE_ERROR
    assert "--ici-bw-gbytes-per-s" in err_ici
    assert "-5.0" in err_ici

    two_topo_spec = tmp_path / "two_topo.json"
    two_topo_spec.write_text(
        json.dumps(
            {
                "schema_version": CHIP_SPEC_SCHEMA,
                "provenance": "public_spec",
                "name": "two_topo_guard_test",
                "base": "tpu7x",
                "topologies": [
                    {"name": "1x1x1", "chip_axes": [1, 1, 1]},
                    {"name": "2x2x1", "chip_axes": [2, 2, 1]},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc_ceil:
        cli.main(
            [
                "ceiling",
                "--config",
                cfg,
                "--chip-spec",
                str(two_topo_spec),
                "--example-scenario",
                "chat-8k1k",
                "--mode",
                "disagg",
                "--max-instances",
                "2",
                "--concurrency",
                "1",
                "--hbm-utilization",
                "0.05",
                "--json",
            ]
        )
    assert exc_ceil.value.code == _EXIT_USAGE_ERROR
    err_ceil = capsys.readouterr().err
    assert "--max-chips" in err_ceil


def test_cli_assumptions_hbm_reserve_matches_solve(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --assumptions derives hbm_reserve_gb from --hbm-utilization like solve."""
    assert (
        cli.main(
            [
                "solve",
                "--assumptions",
                "--json",
                "--hbm-utilization",
                str(_HBM_UTIL_90),
            ]
        )
        == 0
    )
    assump_payload = json.loads(capsys.readouterr().out)
    assump_by_name = {
        entry["name"]: entry["value"] for entry in assump_payload["solver_assumptions"]
    }
    expected_reserve_gb = (
        float(CHIPS["tpu7x"].hbm_bytes) * (1.0 - _HBM_UTIL_90) / UNIT_GIGA
    )
    assert assump_by_name["hbm_utilization"] == pytest.approx(_HBM_UTIL_90)
    assert assump_by_name["hbm_reserve_gb"] == pytest.approx(expected_reserve_gb)

    cfg = str(FIXTURES_DIR / "qwen3_5_397b_fp8.json")
    assert (
        cli.main(
            [
                "solve",
                "--config",
                cfg,
                "--example-scenario",
                "chat-8k1k",
                "--mode",
                "mixed",
                "--max-chips",
                "4",
                "--concurrency",
                "16",
                "--hbm-utilization",
                str(_HBM_UTIL_90),
                "--json",
            ]
        )
        == 0
    )
    solve_payload = json.loads(capsys.readouterr().out)
    solve_by_name = {
        entry["name"]: entry["value"] for entry in solve_payload["solver_assumptions"]
    }
    assert assump_by_name["hbm_reserve_gb"] == pytest.approx(
        solve_by_name["hbm_reserve_gb"]
    )


def test_cli_reference_layout_reports_topology_budget_first(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --reference-layout names topology budget or core mismatches first."""
    cfg = str(FIXTURES_DIR / "qwen3_5_397b_fp8.json")
    assert (
        cli.main(
            [
                "solve",
                "--config",
                cfg,
                "--example-scenario",
                "chat-8k1k",
                "--mode",
                "mixed",
                "--max-chips",
                "4",
                "--concurrency",
                "16",
                "--reference-layout",
                "2x2x2 TP2 x DP4 x EP8",
                "--json",
            ]
        )
        == 0
    )
    over_budget = json.loads(capsys.readouterr().out)["reference"]
    assert over_budget["found"] is False
    assert "2x2x2" in over_budget["rejected_by"]
    assert "4" in over_budget["rejected_by"]

    assert (
        cli.main(
            [
                "solve",
                "--config",
                cfg,
                "--example-scenario",
                "chat-8k1k",
                "--mode",
                "mixed",
                "--max-chips",
                "8",
                "--concurrency",
                "16",
                "--reference-layout",
                "2x2x2 TP2 x DP4 x EP8",
                "--json",
            ]
        )
        == 0
    )
    core_mismatch = json.loads(capsys.readouterr().out)["reference"]
    assert core_mismatch["found"] is False
    assert "2x2x2" in core_mismatch["rejected_by"]
    assert "16" in core_mismatch["rejected_by"]


def test_cli_inspect_companion_draft_config_and_fail_closed(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify U-26b wires --draft-config into inspect and rejects invalid configs."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    valid_draft = tmp_path / "valid_dspark.json"
    valid_draft.write_text(
        json.dumps(
            {
                "num_hidden_layers": 2,
                "dspark_block_size": 4,
                "dspark_use_dense_ffn": True,
                "dspark_ffn_hidden_size": 2048,
                "dspark_target_layer_ids": [10, 30],
                "layer_types": ["sliding_attention", "sliding_attention"],
                "sliding_window": 4096,
            }
        ),
        encoding="utf-8",
    )
    rc_ok = cli.main(
        [
            "inspect",
            "--config",
            str(cfg_path),
            "--draft-config",
            str(valid_draft),
            "--json",
        ]
    )
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["onboarding_tier"] == "tier0_ready"
    assert payload["geometry"]["draft"]["kind"] == "dspark"
    expected_draft_layers = 2
    assert payload["geometry"]["draft"]["num_layers"] == expected_draft_layers
    assert payload["param_counts"]["mtp"] > 0.0

    missing_draft = tmp_path / "missing_dspark.json"
    assert (
        cli.main(
            [
                "inspect",
                "--config",
                str(cfg_path),
                "--draft-config",
                str(missing_draft),
                "--json",
            ]
        )
        == cli.EXIT_ERROR
    )
    capsys.readouterr()

    invalid_draft = tmp_path / "invalid_dspark.json"
    invalid_draft.write_text(
        json.dumps(
            {
                "num_hidden_layers": 2,
                "layer_types": ["full_attention"],
            }
        ),
        encoding="utf-8",
    )
    assert (
        cli.main(
            [
                "inspect",
                "--config",
                str(cfg_path),
                "--draft-config",
                str(invalid_draft),
                "--json",
            ]
        )
        == cli.EXIT_ERROR
    )


def test_cli_draft_kv_dtype_flag_and_mxfp8_alias_boundary(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify U-31 --draft-kv-dtype across subcommands and S5-H2 mxfp8 separation."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    draft_path = tmp_path / "draft_cfg.json"
    draft_path.write_text(
        json.dumps(
            {
                "num_hidden_layers": 2,
                "dspark_block_size": 4,
                "dspark_use_dense_ffn": True,
                "dspark_ffn_hidden_size": 2048,
                "layer_types": ["sliding_attention", "sliding_attention"],
                "sliding_window": 4096,
            }
        ),
        encoding="utf-8",
    )
    rc_solve = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--draft-config",
            str(draft_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--max-chips",
            "8",
            "--concurrency",
            "1",
            "--kv-dtype",
            "int4_per_token_head",
            "--draft-kv-dtype",
            "fp8",
            "--json",
        ]
    )
    assert rc_solve == 0
    solve_payload = json.loads(capsys.readouterr().out)
    supplied = {
        entry["flag"]: entry for entry in solve_payload["provenance"]["supplied_values"]
    }
    assert supplied["--draft-kv-dtype"]["value"] == "fp8"
    diffs = {
        diff["field"]: diff for diff in solve_payload["provenance"]["hf_config_diffs"]
    }
    assert "draft_kv_dtype" in diffs
    assert diffs["draft_kv_dtype"]["effective"] == "fp8"

    rc_inspect_text = cli.main(
        [
            "inspect",
            "--config",
            str(cfg_path),
            "--draft-config",
            str(draft_path),
            "--draft-kv-dtype",
            "bf16",
        ]
    )
    assert rc_inspect_text == 0
    assert "draft_kv=bf16" in capsys.readouterr().out

    # S5-H2: mxfp8 (1.03125 B) stays unaliased to fp8 (1.0 B).
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    text_cfg = dict(base_cfg["text_config"])
    text_cfg["quantization_config"] = {"quant_method": "mxfp8"}
    mxfp8_cfg = {**base_cfg, "text_config": text_cfg}
    parser = cli.build_parser()
    ns_mxfp8 = parser.parse_args(
        ["solve", "--config", str(cfg_path), "--weight-dtype", "mxfp8"]
    )
    dt_noop = cli.resolve_dtypes_from_args(ns_mxfp8, mxfp8_cfg)
    assert dt_noop.w_dense_dtype == "mxfp8"
    assert dt_noop.w_dense_source == "quantization_config"
    assert not any(diff.field == "w_dense_dtype" for diff in dt_noop.hf_config_diffs)

    ns_fp8 = parser.parse_args(
        ["solve", "--config", str(cfg_path), "--weight-dtype", "fp8"]
    )
    dt_override = cli.resolve_dtypes_from_args(ns_fp8, mxfp8_cfg)
    assert dt_override.w_dense_dtype == "fp8"
    assert dt_override.w_dense == pytest.approx(FP8_BYTES)
    assert dt_override.w_dense_source == "flag"
    assert any(diff.field == "w_dense_dtype" for diff in dt_override.hf_config_diffs)
