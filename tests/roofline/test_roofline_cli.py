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
    make_scenario,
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
    FP4_BYTES,
    FP8_BYTES,
    INT4_PER_TOKEN_HEAD_KV_DTYPE,
    MXFP8_BYTES,
    UNIT_GIGA,
    UNIT_MICRO,
)
from vllm_torchtpu.roofline.memory import _compute_w_mtp, compute_w_ffn
from vllm_torchtpu.roofline.modules import resolve_mtp_dtypes

if TYPE_CHECKING:
    from collections.abc import Callable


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


_DTYPE_OVERRIDE_FLAGS = {
    "weight_dtype": "--weight-dtype",
    "expert_weight_dtype": "--expert-weight-dtype",
    "aux_dtype": "--aux-dtype",
    "kv_dtype": "--kv-dtype",
    "state_dtype": "--state-dtype",
    "act_dtype": "--act-dtype",
}


def _parse_dtype_cli_args(
    parser: argparse.ArgumentParser,
    **overrides: str | None,
) -> argparse.Namespace:
    """Parse synthetic dtype override flags through the real CLI subparser."""
    argv = ["solve", "--config", "unused.json", "--max-chips", "4"]
    for name, value in overrides.items():
        flag = _DTYPE_OVERRIDE_FLAGS.get(name)
        if flag is None:
            msg = f"Unknown dtype override kwarg: {name!r}"
            raise ValueError(msg)
        if value is not None:
            argv.extend((flag, value))
    return parser.parse_args(argv)


def _cli_out(
    capsys: pytest.CaptureFixture[str],
    argv: Sequence[str],
    *,
    expected_rc: int = 0,
    stream: Literal["out", "err"] = "out",
) -> str:
    """Run ``cli.main(argv)``, assert exit code, and return captured stream text."""
    assert cli.main(list(argv)) == expected_rc
    captured = capsys.readouterr()
    return captured.err if stream == "err" else captured.out


def _solve_argv(
    config_path: Path | str,
    flags_str: str = "",
    *,
    subcmd: str = "solve",
    scenario: str | tuple[int, int] | None = "chat-8k1k",
    xover: Literal["off", "on"] = "off",
) -> list[str]:
    """Build baseline solve/ceiling argv with optional preset and string flags."""
    argv = [subcmd]
    if subcmd == "solve" and xover == "off":
        argv.append("--no-crossover")
    argv.extend(["--config", str(config_path)])
    if isinstance(scenario, tuple):
        isl, osl = scenario
        argv.extend(
            [
                "--isl",
                str(isl),
                "--osl",
                str(osl),
                "--prefix-hit-rate",
                "0.0",
                "--accept-len",
                "1.0",
            ]
        )
    elif scenario is not None:
        argv.extend(["--example-scenario", scenario])
    return [*argv, *flags_str.split()]


def _write_chip_spec(
    tmp_path: Path,
    filename: str,
    name: str,
    **fields: object,
) -> Path:
    """Write a synthetic chip spec JSON extending tpu7x and return its path."""
    payload: dict[str, object] = {
        "schema_version": CHIP_SPEC_SCHEMA,
        "provenance": "jax_tpu_info",
        "name": name,
        "base": "tpu7x",
        **fields,
    }
    path = tmp_path / filename
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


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
    expected_error_rc = 2
    assert (
        cli.main(["plan", "--config", str(unknown_arch_path), "--tp", "8", "--json"])
        == expected_error_rc
    )
    assert "unlisted_example_moe" in capsys.readouterr().err
    assert (
        cli.main(["plan", "--config", str(tmp_path / "missing.json"), "--tp", "8"])
        == expected_error_rc
    )
    assert "ERROR:" in capsys.readouterr().err

    # With --hf-overrides and --chip-spec, plan succeeds end-to-end.
    spec_path = _write_chip_spec(
        tmp_path,
        "custom_chip.json",
        "tpu7x_custom",
        provenance="projected",
        hbm_bw=1e12,
    )
    hf_ov = json.dumps(
        {
            "text_config": {
                "num_hidden_layers": 12,
                "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 3,
            }
        }
    )
    rows = run_cli_json(
        capsys,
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
        ],
    )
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
    subcommands = {cmd for cmd, _, _ in options if cmd != "root"}
    assert subcommands == {"solve", "ceiling", "plan", "explain", "inspect"}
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
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CLI dtype overrides compare labels and record actual CLI flag names."""
    nvfp4_cfg = load_locked_config("qwen3_5_397b_nvfp4.json")
    fp8_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    chip, parser = CHIPS["tpu7x"], cli.build_parser()

    def _resolve(cfg: Mapping[str, object], **kw: str | None) -> Dtypes:
        """Resolve dtypes from synthetic CLI dtype flags."""
        return cli.resolve_dtypes_from_args(
            _parse_dtype_cli_args(parser, **kw), cfg, chip=chip
        )

    resolved = _resolve(
        nvfp4_cfg,
        weight_dtype="fp8",
        expert_weight_dtype="fp8",
        kv_dtype="int8",
        state_dtype="bf16",
    )
    diffs = {d.field: d for d in resolved.hf_config_diffs}
    assert set(diffs) == {"w_dense_dtype", "w_expert_dtype", "kv_dtype", "state_dtype"}
    assert diffs["kv_dtype"].hf_config == "fp8"
    assert diffs["kv_dtype"].effective == "int8"
    assert "--kv-dtype" in diffs["kv_dtype"].reason
    assert "--weight-dtype" in diffs["w_dense_dtype"].reason
    assert "--w-dense-dtype" not in diffs["w_dense_dtype"].reason
    assert "--expert-weight-dtype" in diffs["w_expert_dtype"].reason
    assert diffs["w_expert_dtype"].reason
    assert "--w-expert-dtype" not in diffs["w_expert_dtype"].reason
    assert "--state-dtype" in diffs["state_dtype"].reason
    assert resolved.w_mtp is None
    assert resolved.w_mtp_dtype is None

    noop_nv = _resolve(nvfp4_cfg, expert_weight_dtype="nvfp4")
    assert noop_nv.w_mtp == pytest.approx(BF16_BYTES)
    assert noop_nv.w_mtp_dtype == "bfloat16"
    assert [d for d in noop_nv.hf_config_diffs if d.field == "w_expert_dtype"] == []
    active_nv = _resolve(nvfp4_cfg, expert_weight_dtype="fp8")
    assert active_nv.w_mtp is None
    assert active_nv.w_mtp_dtype is None
    assert [d for d in active_nv.hf_config_diffs if d.field == "w_expert_dtype"]
    assert _resolve(fp8_cfg, kv_dtype="bf16", state_dtype="fp32").hf_config_diffs == ()
    assert [
        d
        for d in _resolve(nvfp4_cfg, weight_dtype="bf16").hf_config_diffs
        if d.field == "w_dense_dtype"
    ] == []

    cfg_path = locked_config_path("qwen3_5_397b_nvfp4.json")
    argv = [
        "explain",
        "--config",
        str(cfg_path),
        "--tp",
        "8",
        "--weight-dtype",
        "fp8",
        "--expert-weight-dtype",
        "fp8",
        "--kv-dtype",
        "int8",
    ]
    assert cli.main(argv) == 0
    err = capsys.readouterr().err
    for tok in (
        "# HF config diffs:",
        "kv_dtype: HF=fp8 -> effective=int8 [flag]",
        "w_dense_dtype: HF=bfloat16 -> effective=fp8 [flag]",
        "w_expert_dtype: HF=nvfp4 -> effective=fp8 [flag]",
    ):
        assert tok in err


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
        SolveOptions(
            mode="mixed",
            topologies=(topo,),
            hbm_utilization=util,
            compute_crossovers=False,
        ),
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
            "--no-crossover",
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
        SolveOptions(
            mode="mixed",
            topologies=(topo,),
            hbm_reserve_gb=reserve_gb,
            compute_crossovers=False,
        ),
    )
    assert reserve_plan.hbm_reserve_gb == pytest.approx(reserve_gb)
    assert reserve_plan.hbm_utilization == pytest.approx(
        expected_util_from_reserve, rel=1e-9
    )
    rc_reserve = cli.main(
        [
            "solve",
            "--no-crossover",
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
                    compute_crossovers=False,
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
                compute_crossovers=False,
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
    chip, parallel, parser = (
        CHIPS["tpu7x"],
        Parallel(tp=8, ep=8, moe="ep"),
        cli.build_parser(),
    )
    min_preserved_ratio = 0.90

    for fixture_name in ("qwen3_5_397b_nvfp4.json", "glm_5_2_nvfp4.json"):
        cfg = load_locked_config(fixture_name)
        geom = from_hf_config(cfg)

        def _res(c: Mapping[str, object] = cfg, **kw: str | None) -> Dtypes:
            """Resolve dtypes from synthetic CLI dtype flags."""
            return cli.resolve_dtypes_from_args(
                _parse_dtype_cli_args(parser, **kw), c, chip=chip
            )

        raw_dt, dense_fp8 = _res(), _res(weight_dtype="fp8")
        res_mtp = resolve_mtp_dtypes(dense_fp8)
        assert res_mtp.w_dense == pytest.approx(FP8_BYTES)
        assert res_mtp.w_expert == pytest.approx(BF16_BYTES)
        assert res_mtp.w_aux == pytest.approx(BF16_BYTES)
        raw_mtp = _compute_w_mtp(
            geom, raw_dt, parallel, compute_w_ffn(geom, raw_dt, parallel)
        )
        fp8_mtp = _compute_w_mtp(
            geom, dense_fp8, parallel, compute_w_ffn(geom, dense_fp8, parallel)
        )
        assert fp8_mtp >= raw_mtp * min_preserved_ratio
        assert _res(weight_dtype="fp8", expert_weight_dtype="fp8").act == "a8"
        assert _res(weight_dtype="bf16", expert_weight_dtype="bf16").act == "a16"


def test_aux_dtype_flag_halves_nvfp4_mtp_fc_and_records_diff() -> None:
    """Verify --aux-dtype updates MTP fc bytes on NVFP4 configs and logs a diff."""
    tpu_chip = CHIPS["tpu7x"]
    parallel = Parallel(tp=8, ep=8, moe="ep")
    mtp_fc_matrices = 2

    parser = cli.build_parser()
    for fixture_name in ("qwen3_5_397b_nvfp4.json", "glm_5_2_nvfp4.json"):
        config = load_locked_config(fixture_name)
        geometry = from_hf_config(config)
        baseline_dtypes = cli.resolve_dtypes_from_args(
            _parse_dtype_cli_args(parser),
            config,
            chip=tpu_chip,
        )
        aux_fp8_dtypes = cli.resolve_dtypes_from_args(
            _parse_dtype_cli_args(parser, aux_dtype="fp8"),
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
            compute_crossovers=False,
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
            compute_crossovers=False,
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
    solve_argv = ["solve", "--no-crossover", *common_flags]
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
            "--no-crossover",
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
            "--no-crossover",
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
            "--no-crossover",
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
            "--no-crossover",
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
        SolveOptions(mode="mixed", max_chips=8, compute_crossovers=False),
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
            "--no-crossover",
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
            compute_crossovers=False,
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
            "--no-crossover",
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
            "--no-crossover",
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


def _mixed_base_args(
    config_path: Path,
    *,
    isl_osl: tuple[int, int] = (4096, 512),
    conc: int = 32,
    mode: str | None = "mixed",
    extra: tuple[str, ...] = (),
) -> list[str]:
    """Build baseline solve CLI argument list for compact multi-instance tests."""
    isl, osl = isl_osl
    flags = (
        f"--isl {isl} --osl {osl} --prefix-hit-rate 0.5 "
        f"--accept-len 1.0 --think-time-s 0.0 --concurrency {conc}"
    ).split()
    mode_flags = ["--mode", mode] if mode is not None else []
    return ["solve", "--config", str(config_path), *flags, *mode_flags, *extra]


def test_cli_solve_mixed_instances_text_and_reference_top_k(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify mixed text prints decode instances and reference honors --top-k."""
    qwen35_path = locked_config_path("qwen3_5_397b_fp8.json")
    base_argv = _mixed_base_args(
        qwen35_path,
        extra=("--no-crossover", "--decode-topology", "2x2x1", "--max-chips", "8"),
    )
    assert cli.main([*base_argv, "--top-k", "50"]) == 0
    table_text = capsys.readouterr().out
    assert re.search(r"(?<!x )\b2x2x1 ", table_text) is not None
    assert "1x 2x2x1" not in table_text
    assert "2x 2x2x1 " in table_text

    top_candidates = run_cli_json(capsys, [*base_argv, "--top-k", "10"])["candidates"]
    min_candidates = 2
    assert len(top_candidates) >= min_candidates

    def _sig(pool: dict[str, int]) -> tuple[int, ...]:
        """Extract single-pool axis signature for uniqueness lookup."""
        return (
            pool["instances"],
            pool["tp"],
            pool["dp"],
            pool["ep"],
            pool["pp"],
            pool["pcp"],
        )

    first_sig = _sig(top_candidates[0]["decode_pool"])
    second_pool = next(
        c["decode_pool"]
        for c in top_candidates[1:]
        if _sig(c["decode_pool"]) != first_sig
    )
    prefix = f"{second_pool['instances']}x " if second_pool["instances"] > 1 else ""
    ref_spec = f"{prefix}{format_parallelism(second_pool)}"

    for top_k, expected_in_top in (("1", False), ("10", True)):
        ref_rep = run_cli_json(
            capsys, [*base_argv, "--top-k", top_k, "--reference-layout", ref_spec]
        )["reference"]
        assert ref_rep["found"] is True
        assert ref_rep["family_in_ordered_top_k"] is expected_in_top

    conc1_ref = run_cli_json(
        capsys,
        _mixed_base_args(
            qwen35_path,
            conc=1,
            extra=(
                "--no-crossover",
                "--max-chips",
                "8",
                "--reference-layout",
                "2x TP8 x EP8",
            ),
        ),
    )["reference"]
    assert conc1_ref["found"] is False
    assert "exceeds max concurrency 1" in conc1_ref["rejected_by"]


_CLI_EXIT_ERROR = 2
_EXPECTED_MAX_INSTANCES = 2


def test_cli_max_instances_mode_rules(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --max-instances mixed/auto allowances and disagg/pairs guards."""
    base = _mixed_base_args(
        locked_config_path("qwen3_5_397b_fp8.json"),
        isl_osl=(2048, 256),
        conc=8,
        mode=None,
        extra=("--decode-topology", "2x2x1", "--max-chips", "16"),
    )
    mixed_payload = run_cli_json(
        capsys, [*base, "--mode", "mixed", "--max-instances", "2", "--no-crossover"]
    )
    assert mixed_payload["max_instances"] == _EXPECTED_MAX_INSTANCES
    assert mixed_payload["candidates"]
    assert all(
        c["decode_pool"]["instances"] <= _EXPECTED_MAX_INSTANCES
        for c in mixed_payload["candidates"]
    )
    uncapped = run_cli_json(capsys, [*base, "--mode", "mixed", "--no-crossover"])
    assert any(
        c["decode_pool"]["instances"] > _EXPECTED_MAX_INSTANCES
        for c in uncapped["candidates"]
    )

    auto_payload = run_cli_json(
        capsys, [*base, "--mode", "auto", "--max-instances", "1", "--no-crossover"]
    )
    assert auto_payload["max_instances"] == 1
    assert auto_payload["candidates"]
    assert all(c["mode"] == "mixed" for c in auto_payload["candidates"])
    assert all(c["decode_pool"]["instances"] == 1 for c in auto_payload["candidates"])

    for bad_flags in (
        ["--mode", "auto", "--pairs", "--max-instances", "1"],
        ["--mode", "disagg", "--max-instances", "2"],
        ["--mode", "disagg", "--max-num-batched-tokens", "1024"],
        ["--mode", "mixed", "--pairs"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli.main([*base, *bad_flags])
        assert exc_info.value.code == _CLI_EXIT_ERROR
        capsys.readouterr()


@pytest.mark.parametrize(
    ("max_chips", "ref_layout", "expected_tokens"),
    [
        ("4", "2x2x2 TP2 x DP4 x EP8", ("2x2x2", "4")),
        ("8", "2x2x2 TP2 x DP4 x EP8", ("2x2x2", "16")),
        ("4", "9x9x9 TP8 x EP8", ("9x9x9", "not in the chip topologies")),
    ],
)
def test_cli_reference_layout_reports_unsearched_or_unknown_topology(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
    max_chips: str,
    ref_layout: str,
    expected_tokens: tuple[str, str],
) -> None:
    """Verify --reference-layout reports budget, core, or unknown topology first."""
    qwen35_path = locked_config_path("qwen3_5_397b_fp8.json")
    ref = run_cli_json(
        capsys,
        [
            "solve",
            "--config",
            str(qwen35_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "mixed",
            "--concurrency",
            "16",
            "--no-crossover",
            "--max-chips",
            max_chips,
            "--reference-layout",
            ref_layout,
        ],
    )["reference"]
    assert ref["found"] is False
    assert expected_tokens[0] in ref["rejected_by"]
    assert expected_tokens[1] in ref["rejected_by"]


def test_cli_assumptions_text_output(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify --assumptions text output prints aligned catalog and solver tables."""
    assump_out = _cli_out(capsys, ["--assumptions"])
    for tok in (
        "Constants catalog for chip=tpu7x",
        "Solver assumptions:",
        "hbm_bytes",
        "bf16_flops",
        "hbm_bw",
    ):
        assert tok in assump_out
    lines = assump_out.splitlines()
    catalog_header = next(ln for ln in lines if ln.startswith("name "))
    hbm_row = next(ln for ln in lines if ln.startswith("hbm_bytes "))
    assert catalog_header.index("source") == hbm_row.index(
        "tpu7x (jax_tpu_info): per-core HBM capacity"
    )


def test_cli_solve_mixed_ascii_ordered_output(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify solve mixed mode emits aligned ASCII table and ordered summary."""
    argv = _solve_argv(
        locked_config_path("qwen3_5_397b_fp8.json"),
        "--mode mixed --max-chips 4 --concurrency 16 --top-k 3",
        scenario=(4096, 512),
    )
    out = _cli_out(capsys, argv)
    for tok in (
        "bound_tpot_ms",
        "# Ordered Candidates by Concurrency",
        "# c=16:",
        "#   #1 ",
        "#   #3 ",
    ):
        assert tok in out
    assert "#   #4 " not in out
    assert "skyline" not in out.lower()


_TOP_K_TWO = 2


def test_cli_ceiling_disagg_pairs_sort_and_top_k(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify ceiling disagg honors --sort-by, --pairs, and --top-k."""
    argv = _solve_argv(
        locked_config_path("qwen3_5_397b_fp8.json"),
        (
            "--mode disagg --max-chips 8 --concurrency 8 "
            f"--sort-by interactivity --pairs --top-k {_TOP_K_TWO}"
        ),
        subcmd="ceiling",
        scenario=(4096, 256),
    )
    ceil_rows = run_cli_json(capsys, argv)
    assert isinstance(ceil_rows, list)
    assert 1 <= len(ceil_rows) <= _TOP_K_TWO
    assert all(
        r["mode"] == "disagg"
        and r["prefill_topology"] is not None
        and r["prefill_instances"] is not None
        for r in ceil_rows
    )
    inter_vals = [row["est_interactivity_tok_s"] for row in ceil_rows]
    assert inter_vals == sorted(inter_vals, reverse=True)


def test_cli_solve_pool_only_disagg_top_k_and_reference(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify pool-only disagg text honors --top-k and prints reference summary."""
    argv = [
        *_solve_argv(
            locked_config_path("qwen3_5_397b_fp8.json"),
            f"--mode disagg --max-chips 8 --concurrency 8 --top-k {_TOP_K_TWO}",
            scenario=(4096, 256),
        ),
        "--reference-layout",
        "P: PP8 / D: TP8 x EP8",
    ]
    pool_out = _cli_out(capsys, argv)
    prefill_rows = [ln for ln in pool_out.splitlines() if ln.startswith("prefill ")]
    decode_rows = [ln for ln in pool_out.splitlines() if ln.startswith("decode  ")]
    assert 1 <= len(prefill_rows) <= _TOP_K_TWO
    assert 1 <= len(decode_rows) <= _TOP_K_TWO
    assert "reference P: PP8 / D: TP8 x EP8: not found (" in pool_out


def test_cli_default_ascii_rank1_matches_json_top_k_and_preserves_a4(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify omitted --top-k ASCII rank 1 matches JSON top_k[0] and --act a4 works."""
    base_argv = _solve_argv(
        locked_config_path("qwen3_5_397b_fp8.json"),
        (
            "--mode mixed --max-chips 4 --think-time-s 0.0 "
            "--concurrency 1,64 --act-dtype a4"
        ),
        scenario=(4096, 512),
    )
    json_payload = run_cli_json(capsys, base_argv)
    assert json_payload["dtypes"]["act"] == "a4"
    rank1_json = json_payload["top_k"][0]["point"]

    ascii_out = _cli_out(capsys, base_argv)
    assert "act=a4" in ascii_out
    assert "state=bf16 (2B, tpu_serving_bound)" in ascii_out
    rank1_line = next(
        ln for ln in ascii_out.splitlines() if ln.lstrip().startswith("1  ")
    )
    assert str(rank1_json["concurrency"]) in rank1_line
    assert f"{rank1_json['output_throughput_per_chip']:.1f}" in rank1_line
    assert "state=bf16 (2B, flag)" in _cli_out(
        capsys, [*base_argv, "--state-dtype", "bf16"]
    )


def test_assumptions_and_pool_table_dynamic_column_alignment(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify assumptions and pool-records tables compute column widths from content."""
    lines = _cli_out(capsys, ["--assumptions"]).splitlines()
    solver_hdr_idx = lines.index("Solver assumptions:") + 1
    header = lines[solver_hdr_idx]
    cols = [header.index(col) for col in ("unit", "source", "description")]
    data_rows = [ln for ln in lines[solver_hdr_idx + 1 :] if ln.strip()]
    assert data_rows
    for row in data_rows:
        for col in cols:
            assert row[col - 2 : col] == "  "
        assert row[cols[-1]] != " "

    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    pool_lines = _cli_out(
        capsys, _solve_argv(cfg_path, "--mode disagg --max-chips 16 --concurrency 16")
    ).splitlines()
    pool_hdr_idx = next(
        i
        for i, ln in enumerate(pool_lines)
        if ln.startswith("role") and "out_tok_chip" in ln
    )
    tput_end = pool_lines[pool_hdr_idx].index("out_tok_chip") + len("out_tok_chip")
    pool_rows = [
        ln
        for ln in pool_lines[pool_hdr_idx + 1 :]
        if ln.startswith(("prefill ", "decode "))
    ]
    assert pool_rows
    for row in pool_rows:
        assert len(row) >= tput_end
        assert row[tput_end : tput_end + 2] == "  "

    assert "geometry: layers=" in _cli_out(
        capsys, ["inspect", "--config", str(cfg_path)]
    )


def test_cli_collective_latency_aux_dtype_and_hbm_help_strings() -> None:
    """Verify CLI help accurately states hop latency, aux role scope, and core HBM."""
    options_by_flag: dict[str, str] = {}
    for _cmd, opt_strings, help_text in _iter_subcommand_options(cli.build_parser()):
        for flag in opt_strings:
            if help_text is not None:
                options_by_flag.setdefault(flag, help_text)

    coll_help = options_by_flag["--collective-latency-us"]
    for tok in ("per-hop ICI", "estimates", "unit: us, scope: hop"):
        assert tok in coll_help
    aux_help = options_by_flag["--aux-dtype"]
    for tok in (
        "auxiliary projection",
        "w_aux",
        "MTP",
        "not router, embedding, or LM-head",
    ):
        assert tok in aux_help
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
    single_slice_chips, a2 = 4, 2
    spec_path = _write_chip_spec(
        tmp_path,
        "chip_two_slices.json",
        "tpu7x_two_slices",
        topologies=[
            {"name": "2x2x1", "chip_axes": [a2, a2, 1]},
            {"name": "2x2x2", "chip_axes": [a2, a2, a2]},
        ],
    )
    payload = run_cli_json(
        capsys,
        [
            *_solve_argv(
                cfg_path,
                (
                    f"--chip-spec {spec_path} --mode disagg --pairs "
                    "--max-instances 2 --concurrency 8"
                ),
            ),
            "--reference-layout",
            "P:TP16 / D:TP16",
        ],
    )
    assert isinstance(payload, dict)
    assert payload["budget_source"] == "max_instances"
    ref = payload["reference"]
    assert isinstance(ref, dict)
    assert "no searched slice has that many" not in str(ref.get("rejected_by", ""))

    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    tight_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        CHIPS["tpu7x"],
        make_scenario(
            name="tight-slo", ttft_slo_ms=0.01, tpot_slo_ms=0.01, concurrencies=(8,)
        ),
        SolveOptions(
            mode="mixed",
            max_chips=single_slice_chips,
            topologies=(TOPOLOGIES["2x2x1"],),
        ),
    )
    assert tight_plan.ruled_out_candidates
    rp = tight_plan.ruled_out_candidates[0].decode_pool
    ref_label = format_parallelism(
        {k: getattr(rp, k) for k in ("tp", "dp", "pp", "pcp", "ep", "kv_split")}
    )
    explain_calls = 0

    def _fail_if_called(*_args: object, **_kwargs: object) -> str:
        """Record any unexpected explain_layout_rejection call."""
        nonlocal explain_calls
        explain_calls += 1
        return "unexpected"

    monkeypatch.setattr(cli, "explain_layout_rejection", _fail_if_called)
    argv_ref = [
        *_solve_argv(
            cfg_path,
            (
                f"--chip-spec {spec_path} --mode mixed --max-chips 4 "
                "--ttft-slo-ms 0.01 --tpot-slo-ms 0.01 --concurrency 8 --json"
            ),
            scenario=(8192, 1024),
        ),
        "--reference-layout",
        ref_label,
    ]
    assert cli.main(argv_ref) in (0, 1)
    assert explain_calls == 0


def test_assumptions_reflects_active_cli_overrides_and_custom_chip_precisions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --assumptions prints active CLI overrides and nonzero chip FLOPs."""
    precs: dict[str, float] = {
        "fp4_flops": 4.6e15,
        "int8_flops": 2.3e15,
        "int4_flops": 4.6e15,
    }
    hbm_reserve, coll_lat, hbm_util, expected_chunk_tokens = 12.5, 1.5, 0.85, 4096
    custom_spec = _write_chip_spec(
        tmp_path,
        "custom_precisions.json",
        "custom_multi_prec",
        **precs,
        supports_int8_matmul=True,
        supports_int4_matmul=True,
    )
    payload = run_cli_json(
        capsys,
        [
            "--assumptions",
            "--chip-spec",
            str(custom_spec),
            "--hbm-reserve-gb",
            str(hbm_reserve),
            "--max-num-batched-tokens",
            str(expected_chunk_tokens),
            "--collective-latency-us",
            str(coll_lat),
            "--moe-activation",
            "pigeonhole",
        ],
    )
    for k, val in precs.items():
        assert payload["catalog"][k]["value"] == pytest.approx(val)
    rows = {r["name"]: r for r in payload["solver_assumptions"]}
    assert rows["hbm_reserve_gb"]["value"] == pytest.approx(hbm_reserve)
    assert rows["prefill_chunk_tokens"]["value"] == expected_chunk_tokens
    assert rows["collective_latency_us"]["value"] == pytest.approx(coll_lat)
    assert rows["ep_uniform_routing"]["value"] == "pigeonhole"

    util_rows = {
        r["name"]: r
        for r in run_cli_json(
            capsys, ["--assumptions", "--hbm-utilization", str(hbm_util)]
        )["solver_assumptions"]
    }
    assert util_rows["hbm_utilization"]["value"] == pytest.approx(hbm_util)
    assert util_rows["hbm_utilization"]["source"] == "cli"

    def_payload = run_cli_json(capsys, ["--assumptions"])
    for k in precs:
        assert def_payload["catalog"][k]["value"] == 0.0
    assert "hbm_utilization" not in {
        r["name"] for r in def_payload["solver_assumptions"]
    }


def test_inspect_supports_dtype_overrides_and_prints_hf_config_diffs(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify inspect wires dtype overrides, text diffs, and JSON geometry dict."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    text_out = _cli_out(
        capsys,
        [
            "inspect",
            "--config",
            str(cfg_path),
            "--kv-dtype",
            "bf16",
            "--weight-dtype",
            "bf16",
        ],
    )
    assert "# Dtypes:" in text_out
    assert "kv=bf16" in text_out
    assert "# HF config diffs:" in text_out

    payload = run_cli_json(
        capsys, ["inspect", "--config", str(cfg_path), "--kv-dtype", "bf16"]
    )
    assert isinstance(payload["geometry"], dict)
    assert payload["dtypes"]["kv_dtype"] == "bf16"
    assert payload["dtypes"]["hf_config_diffs"]


def test_solve_ascii_table_aligns_dual_role_and_skips_empty_header_when_all_ruled_out(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify dynamic role width and empty-table suppression when all ruled out."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    dual_lines = _cli_out(
        capsys,
        _solve_argv(
            cfg_path,
            "--mode mixed --max-chips 4 --concurrency 1 --top-k 2",
            scenario=(4096, 512),
        ),
    ).splitlines()
    hdr_idx = next(
        i for i, ln in enumerate(dual_lines) if ln.strip().startswith("rank ")
    )
    mode_col = dual_lines[hdr_idx].index("mode")
    dual_rows = [
        ln for ln in dual_lines[hdr_idx + 1 :] if ln.strip() and not ln.startswith("#")
    ]
    assert any("max_throughput+max_interactivity" in row for row in dual_rows)
    for row in dual_rows:
        assert row[mode_col : mode_col + 5] == "mixed"

    ruled_out = _cli_out(
        capsys,
        _solve_argv(
            cfg_path,
            (
                "--mode mixed --max-chips 4 --ttft-slo-ms 0.001 "
                "--tpot-slo-ms 0.001 --concurrency 8"
            ),
            scenario=(8192, 1024),
        ),
    )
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
    assert cli.main(argv) == cli.EXIT_ERROR
    captured = capsys.readouterr()
    assert "ERROR:" in captured.err
    assert not captured.out


def test_solve_html_existing_directory_exits_cleanly(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify solve --html pointing at an existing directory exits 2 cleanly."""
    argv = _solve_argv(
        locked_config_path("glm_5_2_fp8.json"),
        f"--mode mixed --max-chips 8 --concurrency 4 --html {tmp_path}",
    )
    assert "ERROR:" in _cli_out(capsys, argv, expected_rc=cli.EXIT_ERROR, stream="err")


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
        for idx, tok in enumerate(argv_suffix)
        if tok in {"plan", "explain", "inspect"}
    )
    argv = [
        *argv_suffix[: sub_idx + 1],
        "--config",
        str(config_path),
        *argv_suffix[sub_idx + 1 :],
    ]
    if argv_suffix[0] == "explain" and "--spec-window" in argv_suffix:
        assert "ERROR:" in _cli_out(
            capsys, argv, expected_rc=cli.EXIT_ERROR, stream="err"
        )
        return
    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)
    assert exc_info.value.code == cli.EXIT_ERROR
    capsys.readouterr()


def test_solve_text_settings_recommended_and_omitted_pool_rows(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify solve text output restores # Settings, # Recommended, and pool note."""
    cfg_path = locked_config_path("glm_5_2_fp8.json")
    disagg_out = _cli_out(
        capsys,
        _solve_argv(
            cfg_path, "--max-chips 8 --concurrency 4 --top-k 1 --mode disagg --pairs"
        ),
    )
    for tok in (
        "# Dtypes:",
        "act=",
        "# Settings: hbm_utilization=",
        "# Recommended: disagg ",
        "prefill/decode pool rows omitted because pairs are shown",
    ):
        assert tok in disagg_out

    infeasible_out = _cli_out(
        capsys,
        _solve_argv(
            cfg_path,
            (
                "--max-chips 8 --concurrency 4 --top-k 1 --mode mixed "
                "--ttft-slo-ms 0.001 --tpot-slo-ms 0.001"
            ),
        ),
    )
    assert "# Settings: hbm_utilization=" in infeasible_out
    assert "# Recommended: none (no candidate met the SLO)" in infeasible_out


def test_dtype_override_grid_preserves_act_aliasing_tied_roles_and_block_labels(
    locked_config_path: Callable[[str], Path],
) -> None:
    """Verify dtype override properties across weight, expert, aux, act, and KV."""
    chip, glm_fp8 = CHIPS["tpu7x"], load_locked_config("glm_5_2_fp8.json")
    common: dict[str, object] = {
        "model_type": "qwen3_5_moe",
        "num_hidden_layers": 4,
        "hidden_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 32000,
        "torch_dtype": "bfloat16",
    }
    w8a16_moe: dict[str, object] = {
        **common,
        "num_experts": 16,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 512,
        "quantization_config": {
            "quant_method": "fp8",
            "weight_only": True,
            "quantize_lm_head": True,
            "quantize_router": True,
            "quantize_conv": True,
        },
    }
    w8a16_dense: dict[str, object] = {
        **common,
        "intermediate_size": 2048,
        "num_experts": 0,
        "quantization_config": {
            "quant_method": "w8a16",
            "quantize_lm_head": True,
            "kv_cache_scheme": "fp8_e4m3",
        },
    }
    parser = cli.build_parser()
    for w_dt, e_dt, x_dt, a_dt in itertools.product(
        (None, "fp8", "bf16"),
        (None, "fp8", "mxfp4"),
        (None, "fp8", "bf16"),
        (None, "a16", "a8"),
    ):
        ns = _parse_dtype_cli_args(
            parser,
            weight_dtype=w_dt,
            expert_weight_dtype=e_dt,
            aux_dtype=x_dt,
            act_dtype=a_dt,
        )
        dt_glm = cli.resolve_dtypes_from_args(ns, glm_fp8, chip=chip)
        if w_dt == "fp8":
            assert dt_glm.w_dense == pytest.approx(FP8_BYTES)
            assert dt_glm.w_dense_source == "flag"
        if a_dt is None and w_dt is None and e_dt == "mxfp4":
            assert dt_glm.act == "a8"
        dt_w8_moe = cli.resolve_dtypes_from_args(ns, w8a16_moe, chip=chip)
        if a_dt is None and w_dt is None and e_dt in (None, "fp8"):
            assert dt_w8_moe.act == "a16"
        if w_dt == "bf16":
            assert dt_w8_moe.lm_head == pytest.approx(BF16_BYTES)
            assert dt_w8_moe.router == pytest.approx(BF16_BYTES)
            assert dt_w8_moe.conv == pytest.approx(BF16_BYTES)
        dt_w8_dense = cli.resolve_dtypes_from_args(ns, w8a16_dense, chip=chip)
        assert dt_w8_dense.kv_dtype == "fp8"
        if a_dt is None and w_dt is None:
            assert dt_w8_dense.act == "a16"
        if x_dt == "fp8":
            assert dt_w8_dense.w_aux_source == "flag"
    assert locked_config_path("glm_5_2_fp8.json").is_file()


def test_cli_html_layer1_envelope_invariant_to_top_k(tmp_path: Path) -> None:
    """Check CLI --html receives untruncated payload even when --top-k 1 is set."""
    html_full, html_k1 = tmp_path / "full.html", tmp_path / "k1.html"
    base_argv = _solve_argv(
        FIXTURES_DIR / "glm_5_2_fp8.json",
        "--mode mixed --max-chips 4 --concurrency 1,16,128 --tpot-slo-ms 5.0",
        scenario="coding-agent",
    )
    assert cli.main([*base_argv, "--html", str(html_full)]) == 0
    assert cli.main([*base_argv, "--top-k", "1", "--html", str(html_k1)]) == 0
    txt_full, txt_k1 = (
        html_full.read_text(encoding="utf-8"),
        html_k1.read_text(encoding="utf-8"),
    )
    m_full, m_k1 = (
        re.search(r"Max Output Ceiling.*?([0-9,]+\.[0-9]+)", txt, re.DOTALL)
        for txt in (txt_full, txt_k1)
    )
    assert m_full is not None
    assert m_k1 is not None
    assert m_k1.group(1) == m_full.group(1)
    json_pat = re.compile(
        r'<script type="application/json" id="roofline-data">\s*(.*?)\s*</script>',
        re.DOTALL,
    )
    match_full, match_k1 = json_pat.search(txt_full), json_pat.search(txt_k1)
    assert match_full is not None
    assert match_k1 is not None
    data_full, data_k1 = json.loads(match_full.group(1)), json.loads(match_k1.group(1))
    assert data_k1["layer1_envelope"]["truncated"] is False
    assert data_k1["top_k_limit"] is None
    assert len(data_k1["explorer"]["rows"]) == len(data_full["explorer"]["rows"]) > 1


def test_cli_dtypes_preamble_distinguishes_fp8_block_width(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check # Dtypes prints 6 significant digits so fp8_block 1.00024B is visible."""
    assert "fp8_block (1.00024B," in _cli_out(
        capsys, ["inspect", "--config", str(FIXTURES_DIR / "glm_5_2_fp8.json")]
    )


def test_cli_html_reference_report_untruncated_under_top_k(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --html --top-k 1 attaches untruncated reference report to HTML."""
    base_argv = _solve_argv(
        FIXTURES_DIR / "qwen3_5_397b_fp8.json",
        "--mode mixed --max-chips 4 --concurrency 16",
    )
    full_cands = run_cli_json(capsys, base_argv)["candidates"]
    axes = ("tp", "dp", "ep", "pp")
    first_sig = tuple(full_cands[0]["decode_pool"][k] for k in axes)
    ref_pool = next(
        c["decode_pool"]
        for c in full_cands[1:]
        if tuple(c["decode_pool"][k] for k in axes) != first_sig
    )
    ref_spec = " x ".join(f"{k.upper()}{ref_pool[k]}" for k in axes)
    html_path = tmp_path / "ref_k1.html"
    json_payload = run_cli_json(
        capsys,
        [
            *base_argv,
            "--reference-layout",
            ref_spec,
            "--top-k",
            "1",
            "--html",
            str(html_path),
        ],
    )
    assert json_payload["reference"]["found"] is True
    assert json_payload["reference"]["family_in_ordered_top_k"] is False
    assert '"family_in_ordered_top_k":true' in html_path.read_text(encoding="utf-8")


_RED_TOP_K = 3
_EXIT_EMPTY_FRONTIER = 1
_EXIT_USAGE_ERROR = 2
_HBM_UTIL_90 = 0.9


def test_cli_text_roles_invariant_to_top_k(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify solve text frontier_role matches JSON and stays invariant to --top-k."""
    row_re = re.compile(r"^\s*(\d+)\s+(\S+)\s+(?:mixed|disagg)\s+")
    full_argv = _solve_argv(
        FIXTURES_DIR / "qwen3_5_397b_fp8.json",
        "--mode mixed --max-chips 4",
    )
    full_json_roles = [
        r["frontier_role"] for r in run_cli_json(capsys, full_argv)["top_k"]
    ]
    assert len(full_json_roles) > _RED_TOP_K
    full_text_roles = [
        m.group(2)
        for ln in _cli_out(capsys, full_argv).splitlines()
        if (m := row_re.match(ln)) is not None
    ]
    assert full_text_roles == full_json_roles

    trunc_argv = _solve_argv(
        FIXTURES_DIR / "qwen3_5_397b_fp8.json",
        f"--mode mixed --max-chips 4 --top-k {_RED_TOP_K}",
    )
    json_roles = [r["frontier_role"] for r in run_cli_json(capsys, trunc_argv)["top_k"]]
    assert len(json_roles) == _RED_TOP_K
    text_roles = [
        m.group(2)
        for ln in _cli_out(capsys, trunc_argv).splitlines()
        if (m := row_re.match(ln)) is not None
    ]
    assert json_roles == full_json_roles[:_RED_TOP_K]
    assert text_roles == full_json_roles[:_RED_TOP_K]


def test_cli_solve_empty_frontier_exits_one(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify solve exits 1 when candidates and both pool lists are empty."""
    base_argv = _solve_argv(
        FIXTURES_DIR / "glm_5_2_fp8.json",
        "--mode mixed --max-chips 4 --concurrency 1 --hbm-utilization 0.05",
    )
    assert "# Recommended: none (no feasible candidate)" in _cli_out(
        capsys, base_argv, expected_rc=_EXIT_EMPTY_FRONTIER
    )
    assert cli.main([*base_argv, "--json"]) == _EXIT_EMPTY_FRONTIER
    json_out = json.loads(capsys.readouterr().out)
    assert json_out["candidates"] == []
    assert json_out["prefill_pools"] == []
    assert json_out["decode_pools"] == []


def test_cli_pd_enables_pair_guards_and_ici_bw_error_names_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --pd enables pair guards, --ici-bw-gbps names flag, and ceiling bounds."""
    cfg = FIXTURES_DIR / "qwen3_5_397b_fp8.json"
    pd_low = _solve_argv(
        cfg,
        (
            "--prefill-topology 2x2x1 --decode-topology 2x2x1 --pd 1:1 "
            "--max-instances 1 --concurrency 64 --json"
        ),
        xover="on",
    )
    with pytest.raises(SystemExit) as exc_low_inst:
        cli.main(pd_low)
    assert exc_low_inst.value.code == _EXIT_USAGE_ERROR
    assert "--max-instances must be >=" in capsys.readouterr().err

    _cli_out(
        capsys,
        _solve_argv(
            cfg,
            (
                "--mode disagg --pd 1:1 --max-instances 2 --max-chips 8 "
                "--concurrency 1 --json"
            ),
        ),
    )
    err_ici = _cli_out(
        capsys,
        _solve_argv(cfg, "--max-chips 4 --ici-bw-gbps -5", xover="on"),
        expected_rc=_EXIT_USAGE_ERROR,
        stream="err",
    )
    assert "--ici-bw-gbytes-per-s" in err_ici
    assert "-5.0" in err_ici

    two_topo_spec = _write_chip_spec(
        tmp_path,
        "two_topo.json",
        "two_topo_guard_test",
        provenance="public_spec",
        topologies=[
            {"name": "1x1x1", "chip_axes": [1, 1, 1]},
            {"name": "2x2x1", "chip_axes": [2, 2, 1]},
        ],
    )
    ceil_argv = _solve_argv(
        cfg,
        (
            f"--chip-spec {two_topo_spec} --mode disagg --max-instances 2 "
            "--concurrency 1 --hbm-utilization 0.05 --json"
        ),
        subcmd="ceiling",
    )
    with pytest.raises(SystemExit) as exc_ceil:
        cli.main(ceil_argv)
    assert exc_ceil.value.code == _EXIT_USAGE_ERROR
    assert "--max-chips" in capsys.readouterr().err


def test_cli_assumptions_hbm_reserve_matches_solve(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --assumptions derives hbm_reserve_gb from --hbm-utilization like solve."""
    assump_payload = run_cli_json(
        capsys, ["solve", "--assumptions", "--hbm-utilization", str(_HBM_UTIL_90)]
    )
    assump_by_name = {
        e["name"]: e["value"] for e in assump_payload["solver_assumptions"]
    }
    expected_reserve_gb = (
        float(CHIPS["tpu7x"].hbm_bytes) * (1.0 - _HBM_UTIL_90) / UNIT_GIGA
    )
    assert assump_by_name["hbm_utilization"] == pytest.approx(_HBM_UTIL_90)
    assert assump_by_name["hbm_reserve_gb"] == pytest.approx(expected_reserve_gb)

    solve_payload = run_cli_json(
        capsys,
        _solve_argv(
            FIXTURES_DIR / "qwen3_5_397b_fp8.json",
            (
                "--mode mixed --max-chips 4 --concurrency 16 "
                f"--hbm-utilization {_HBM_UTIL_90}"
            ),
        ),
    )
    solve_by_name = {e["name"]: e["value"] for e in solve_payload["solver_assumptions"]}
    assert assump_by_name["hbm_reserve_gb"] == pytest.approx(
        solve_by_name["hbm_reserve_gb"]
    )

    both_assump = {
        e["name"]: e["value"]
        for e in run_cli_json(
            capsys,
            [
                "solve",
                "--assumptions",
                "--hbm-reserve-gb",
                "0",
                "--hbm-utilization",
                str(_HBM_UTIL_90),
            ],
        )["solver_assumptions"]
    }
    both_solve = {
        e["name"]: e["value"]
        for e in run_cli_json(
            capsys,
            _solve_argv(
                FIXTURES_DIR / "qwen3_5_397b_fp8.json",
                (
                    "--mode mixed --max-chips 4 --concurrency 16 "
                    f"--hbm-reserve-gb 0 --hbm-utilization {_HBM_UTIL_90}"
                ),
            ),
        )["solver_assumptions"]
    }
    assert both_assump["hbm_reserve_gb"] == pytest.approx(expected_reserve_gb)
    assert both_assump["hbm_reserve_gb"] == pytest.approx(both_solve["hbm_reserve_gb"])

    default_assump = {
        e["name"]: e["value"]
        for e in run_cli_json(capsys, ["solve", "--assumptions"])["solver_assumptions"]
    }
    util_one_assump = {
        e["name"]: e["value"]
        for e in run_cli_json(
            capsys, ["solve", "--assumptions", "--hbm-utilization", "1.0"]
        )["solver_assumptions"]
    }
    assert util_one_assump["hbm_reserve_gb"] == pytest.approx(
        default_assump["hbm_reserve_gb"]
    )

    for reserve_arg, reserve_gb in (("0", 0.0), ("5", 5.0)):
        util_one_res = {
            e["name"]: e["value"]
            for e in run_cli_json(
                capsys,
                [
                    "solve",
                    "--assumptions",
                    "--hbm-reserve-gb",
                    reserve_arg,
                    "--hbm-utilization",
                    "1.0",
                ],
            )["solver_assumptions"]
        }
        assert util_one_res["hbm_reserve_gb"] == pytest.approx(reserve_gb)


@pytest.mark.parametrize(
    ("subcmd", "budget_flags", "raw_pd"),
    [
        ("solve", "--mode disagg --max-instances 2", ""),
        ("solve", "--mode mixed --max-chips 8", ""),
        ("ceiling", "--mode disagg --max-instances 2", ""),
        ("solve", "--mode disagg --max-instances 2", " "),
    ],
)
def test_cli_rejects_empty_pd_ratio(
    capsys: pytest.CaptureFixture[str],
    subcmd: str,
    budget_flags: str,
    raw_pd: str,
) -> None:
    """Verify empty or blank --pd strings exit with a usage error."""
    argv = [
        *_solve_argv(
            FIXTURES_DIR / "qwen3_5_397b_fp8.json",
            budget_flags,
            subcmd=subcmd,
        ),
        "--pd",
        raw_pd,
    ]
    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)
    assert exc_info.value.code == _EXIT_USAGE_ERROR
    assert "--pd" in capsys.readouterr().err


def test_cli_solve_no_crossover_flag(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify solve --no-crossover skips sweep while default solve populates it."""
    base = _mixed_base_args(
        locked_config_path("qwen3_5_397b_fp8.json"),
        conc=16,
        extra=("--max-chips", "8"),
    )
    skipped = run_cli_json(capsys, [*base, "--no-crossover"])
    assert skipped["winner_prefix_hit_range"] is None
    assert skipped["prefix_hit_crossover_rate"] is None

    full = run_cli_json(capsys, base)
    assert full["winner_prefix_hit_range"] is not None
    assert full["prefix_hit_crossover_rate"] is not None


def test_cli_mxfp8_weight_dtype_alias_boundary(
    locked_config_path: Callable[[str], Path],
) -> None:
    """Verify mxfp8 stays distinct from fp8 when resolving CLI --weight-dtype."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    text_cfg = base_cfg["text_config"]
    assert isinstance(text_cfg, dict)
    mxfp8_cfg = {
        **base_cfg,
        "text_config": {**text_cfg, "quantization_config": {"quant_method": "mxfp8"}},
    }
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
    assert cli._normalize_dtype_label("mxfp8") != cli._normalize_dtype_label("fp8")
    assert cli._flag_matches_role_dtype("fp8", FP8_BYTES, "mxfp8", FP8_BYTES) is False


@pytest.mark.parametrize(
    ("flag", "raw_value", "expected"),
    [
        (
            "--expert-weight-dtype",
            "mxfp8",
            ("w_expert", MXFP8_BYTES, "w_expert_dtype", "mxfp8"),
        ),
        (
            "--kv-dtype",
            INT4_PER_TOKEN_HEAD_KV_DTYPE,
            ("kv", FP4_BYTES, "kv_dtype", INT4_PER_TOKEN_HEAD_KV_DTYPE),
        ),
    ],
)
def test_cli_expert_mxfp8_and_kv_int4_per_token_head_bytes(
    locked_config_path: Callable[[str], Path],
    flag: str,
    raw_value: str,
    expected: tuple[str, float, str, str],
) -> None:
    """Verify --expert-weight-dtype mxfp8 and --kv-dtype int4_per_token_head bytes."""
    bytes_attr, expected_bytes, label_attr, expected_lbl = expected
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    base_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    parsed = cli.build_parser().parse_args(
        ["solve", "--config", str(cfg_path), flag, raw_value]
    )
    resolved = cli.resolve_dtypes_from_args(parsed, base_cfg)
    assert getattr(resolved, bytes_attr) == pytest.approx(expected_bytes)
    assert getattr(resolved, label_attr) == expected_lbl


def test_cli_inspect_companion_draft_config_and_fail_closed(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --draft-config wires into inspect and rejects invalid configs."""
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


def test_cli_draft_kv_dtype_flag(
    tmp_path: Path,
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --draft-kv-dtype across solve/inspect provenance and diffs."""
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
            "--no-crossover",
            "--json",
        ]
    )
    assert rc_solve == 0
    solve_payload = json.loads(capsys.readouterr().out)
    supplied = {
        entry["flag"]: entry for entry in solve_payload["provenance"]["supplied_values"]
    }
    assert supplied["--draft-config"]["value"] == str(draft_path)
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
