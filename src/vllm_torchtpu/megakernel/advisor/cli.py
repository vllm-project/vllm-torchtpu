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
"""Command-line interface for the TPU megakernel fusion-scope advisor."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, get_args

from vllm_torchtpu.megakernel.core import errors

from . import models
from .calibrate import (
    CalibrateOptions,
    calibrate_trace,
    validate_calibrate_text_arg,
    validate_out_path,
    validate_trace_path,
)
from .chips import BUILTIN_CHIP_SPECS, ChipSpec, resolve_chip_spec
from .constants import (
    CHIP_KIND_MAP,
    CORE_LIMITS,
    DEFAULT_CHIP,
    DEFAULT_DECODE_OSL,
    DEFAULT_PHASE,
    DEFAULT_PREFILL_ISL,
    DEFAULT_PREFILL_OSL,
    DEFAULT_SPEC_TOKENS,
    HBM_UTILIZATION_CAP,
    INVALID_CONFIG_EXIT_CODE,
    MIN_VMEM_MIB,
    PUBLIC_MEASUREMENT_ALIASES,
    RECOMMEND_DEFAULT_BATCH,
    TURBOQUANT_DEFAULT_PAGE_SIZE,
    TURBOQUANT_SUPPORTED_PAGE_SIZES,
    VALID_DMA_BUFFERS,
    canonical_kv_dtype,
)
from .models import (
    DTYPE_BASIS_PHRASES,
    ModelProfile,
    ParallelLayout,
    match_preset_by_geometry,
    resolve_model_profile,
)
from .regimes import (
    ParallelismSearchOptions,
    RegimeSweepOptions,
    advise_regimes,
    build_bucket_schedule,
    recommend_parallelism,
    resolve_ep,
    write_bucket_schedule,
)
from .report import write_advisor_html
from .serve import (
    DEFAULT_SERVE_HOST,
    DEFAULT_SERVE_MODEL,
    DEFAULT_SERVE_PORT,
    MAX_TCP_PORT,
    WorkbenchServerOptions,
    run_workbench_server,
    validate_loopback_host,
)
from .specs import (
    VALID_SOURCE_SCOPES,
    DispatchRegime,
    ExecutionMode,
    MeasurementsData,
    MoEMode,
    ObjectiveMode,
    Phase,
    WorkloadSpec,
    align_batch_to_dp,
    is_invalid_config_verdict,
    load_measurements,
)
from .text_format import (
    format_advisor_summary,
    format_host_table_overrides,
    format_layer_group_search,
    format_regime_table,
)
from .verdict import advise, search_layer_groups
from .vmem import (
    effective_pcp,
    effective_tp,
    format_effective_layout_label,
    mesh_divisibility_reasons,
)
from .workbench import write_workbench_html

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

__all__ = [
    "build_calibrate_arg_parser",
    "build_parser",
    "build_serve_arg_parser",
    "derive_decoding_sequences",
    "format_model_listing",
    "main",
]


@dataclass(frozen=True, slots=True)
class _MinIntArg:
    """Argparse type converter enforcing an integer lower bound."""

    flag: str
    min_value: int
    __name__: ClassVar[str] = "int"

    def __call__(self, raw: str) -> int:
        """Parse integer CLI value and enforce minimum bound."""
        parsed_value = int(raw)
        if parsed_value < self.min_value:
            msg = f"{self.flag} must be >= {self.min_value}, got {parsed_value}"
            raise errors.MegakernelConfigError(msg)
        return parsed_value


@dataclass(frozen=True, slots=True)
class _FiniteFloatArg:
    """Argparse type converter enforcing finite bounds on float CLI arguments."""

    flag: str
    low: float | None = None
    high: float | None = None
    closed: str = "[]"
    __name__: ClassVar[str] = "float"

    def __call__(self, raw: str) -> float:
        """Parse finite float CLI value within configured interval bounds."""
        parsed_value = float(raw)
        if not math.isfinite(parsed_value):
            msg = f"{self.flag} must be finite, got {raw!r}"
            raise errors.MegakernelConfigError(msg)
        low_ok = self.low is None or (
            parsed_value >= self.low
            if self.closed[0] == "["
            else parsed_value > self.low
        )
        high_ok = self.high is None or (
            parsed_value <= self.high
            if self.closed[1] == "]"
            else parsed_value < self.high
        )
        if not low_ok or not high_ok:
            low_bound = "-inf" if self.low is None else self.low
            high_bound = "inf" if self.high is None else self.high
            interval = f"{self.closed[0]}{low_bound}, {high_bound}{self.closed[1]}"
            msg = f"{self.flag} out of bounds {interval}, got {parsed_value!r}"
            raise errors.MegakernelConfigError(msg)
        return parsed_value


def _parse_dma_buffers(raw: str) -> int:
    """Parse `--dma-buffers` and require an allowed buffer depth."""
    parsed_value = int(raw)
    if parsed_value not in VALID_DMA_BUFFERS:
        msg = f"--dma-buffers must be 2 or 3, got {parsed_value!r}"
        raise errors.MegakernelConfigError(msg)
    return parsed_value


def _parse_host_head_arg(raw: str) -> tuple[float, float, bool]:
    """Parse `per_op=<us>,fused=<us>` into `(per_op_us, fused_us, explicit)`."""
    stripped = raw.strip()
    if not stripped:
        msg = "Invalid --host-head-us: expected non-empty per_op=<us>,fused=<us>"
        raise errors.MegakernelConfigError(msg)
    parsed: dict[str, float] = {}
    for segment in stripped.split(","):
        part = segment.strip()
        if "=" not in part:
            msg = f"Invalid --host-head-us {part!r}; expected per_op/fused=<us>"
            raise errors.MegakernelConfigError(msg)
        key_raw, raw_value = part.split("=", 1)
        key = key_raw.strip()
        if key not in {"per_op", "fused"} or key in parsed:
            msg = f"Invalid or duplicate --host-head-us key {key!r}"
            raise errors.MegakernelConfigError(msg)
        try:
            parsed_value = float(raw_value.strip())
        except ValueError as exc:
            msg = f"Invalid float in --host-head-us {part!r}"
            raise errors.MegakernelConfigError(msg) from exc
        if not math.isfinite(parsed_value) or parsed_value < 0.0:
            msg = f"--host-head-us {key} must be finite >= 0, got {parsed_value!r}"
            raise errors.MegakernelConfigError(msg)
        parsed[key] = parsed_value
    return parsed.get("per_op", 0.0), parsed.get("fused", 0.0), True


def _parse_layer_groups(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated `--layer-groups` string into integer group sizes."""
    parts = [part.strip() for part in raw.split(",")]
    if not raw.strip() or any(not part for part in parts):
        msg = f"Invalid --layer-groups value {raw!r}; expected comma-separated ints"
        raise errors.MegakernelConfigError(msg)
    try:
        return tuple(int(part) for part in parts)
    except ValueError as exc:
        msg = f"Invalid --layer-groups value {raw!r}; expected comma-separated ints"
        raise errors.MegakernelConfigError(msg) from exc


def _parse_host_table_hbm(
    raw_items: Sequence[str] | None,
) -> tuple[tuple[str, bool], ...] | None:
    """Parse repeated `--host-table-hbm <name>=hbm|cpu` CLI flags."""
    if raw_items is None:
        return None
    overrides: dict[str, bool] = {}
    true_vals = frozenset({"hbm", "true", "1", "yes"})
    false_vals = frozenset({"cpu", "host", "false", "0", "no"})
    for raw in raw_items:
        if "=" not in raw:
            msg = f"Invalid --host-table-hbm {raw!r}; expected <table_name>=hbm|cpu"
            raise errors.MegakernelConfigError(msg)
        raw_name, raw_place = raw.split("=", 1)
        name, place = raw_name.strip(), raw_place.strip().lower()
        if not name or name in overrides:
            why = "Empty table name" if not name else f"Duplicate override for {name!r}"
            msg = f"{why} in --host-table-hbm {raw!r}"
            raise errors.MegakernelConfigError(msg)
        if place not in true_vals and place not in false_vals:
            msg = f"Invalid placement {raw_place!r} in --host-table-hbm {raw!r}"
            raise errors.MegakernelConfigError(msg)
        overrides[name] = place in true_vals
    return tuple(overrides.items())


def _format_listing_layout_extras(layout: ParallelLayout) -> str:
    """Format non-default execution, spec_tokens, and table override metadata."""
    ovl = format_host_table_overrides(
        layout.host_table_hbm_overrides, sep=",", empty=""
    )
    extras = [
        *(("execution=" + layout.execution,) if layout.execution != "full" else ()),
        *((f"spec_tokens={layout.spec_tokens}",) if layout.spec_tokens > 0 else ()),
        *((f"host_table_hbm={ovl}",) if layout.host_table_hbm_overrides else ()),
    ]
    return f" [{', '.join(extras)}]" if extras else ""


def _format_chip_budget_lines() -> list[str]:
    """Build `--list-models` chip core-budget lines from `CORE_LIMITS`."""
    budget_chips = [
        chip_name
        for chip_name in BUILTIN_CHIP_SPECS
        if CHIP_KIND_MAP.get(chip_name) in CORE_LIMITS.chip_kinds
    ]
    rate_only_chips = [
        chip_name
        for chip_name in BUILTIN_CHIP_SPECS
        if CHIP_KIND_MAP.get(chip_name) not in CORE_LIMITS.chip_kinds
    ]
    if budget_chips:
        verb = "has" if len(budget_chips) == 1 else "have"
        lines = [f"Chips: {', '.join(budget_chips)} {verb} verified core budgets."]
    else:
        lines = [
            f"Chips with verified core budgets: {', '.join(CORE_LIMITS.chip_kinds)}."
        ]
    if rate_only_chips:
        verb = "is" if len(rate_only_chips) == 1 else "are"
        lines.append(
            f"{', '.join(rate_only_chips)} {verb} priced from hardware rates only: "
            "fused scopes there report outside_core_limits "
            "(chip_without_core_budget)."
        )
    return lines


def format_model_listing() -> str:
    """Format validated physics-only model presets and 6-axis reference layouts.

    Returns:
        Multi-line plain-text summary for `--list-models`.
    """
    lines = [
        "=== Megakernel Advisor: validated model presets (physics-only) ===",
        *_format_chip_budget_lines(),
        "",
    ]
    for preset_name in models.MODEL_PRESETS:
        profile = resolve_model_profile(preset_name)
        families_text = ",".join(profile.layer_families) or "none"
        basis_phrase = DTYPE_BASIS_PHRASES[models.MODEL_PRESET_DTYPE_BASIS[preset_name]]
        ced_note = (
            f" | ced_boundary={profile.ced_boundary}"
            if profile.ced_boundary > 0
            else ""
        )
        lines.append(
            f"  {preset_name}: families={families_text} | "
            f"dtypes={profile.weight_dtype}/{profile.expert_dtype} "
            f"({basis_phrase}){ced_note}"
        )
        lines.append(f"    source: {models.MODEL_PRESET_SOURCES.get(preset_name, '')}")
        if profile.host_tables:
            tables_desc = ", ".join(
                f"{table.name}({'hbm' if table.hbm_resident else 'cpu'}, "
                f"layers={list(table.layers)}, axis={table.shard_axis})"
                for table in profile.host_tables
            )
            lines.append(f"    host_tables: {tables_desc}")
        if (deployment := models.get_deployment_preset(preset_name)) is not None:
            lines.extend(
                f"    {role}: {layout.label()} ({layout.submodule_label()})"
                f"{_format_listing_layout_extras(layout)}"
                for role, layout in deployment.named_layouts()
            )
    return "\n".join(lines)


def _require_positive_finite(name: str, parsed_value: float) -> None:
    """Validate that a Python float argument is non-bool, finite, and > 0."""
    if (
        type(parsed_value) is bool
        or not math.isfinite(parsed_value)
        or parsed_value <= 0
    ):
        msg = f"{name} must be finite and > 0, got {parsed_value!r}"
        raise errors.MegakernelConfigError(msg)


def derive_decoding_sequences(
    output_tok_s: float, mean_tpot_ms: float
) -> tuple[float, int]:
    """Derive active decoding sequences `B = output_tok_s * (mean_tpot_ms / 1000)`.

    Returns:
        Tuple `(exact_sequences, rounded_positive_batch)`.
    """
    _require_positive_finite("output_tok_s", output_tok_s)
    _require_positive_finite("mean_tpot_ms", mean_tpot_ms)
    exact_seqs = round(output_tok_s * (mean_tpot_ms / 1000.0), 6)
    return exact_seqs, max(1, round(exact_seqs))


def _validate_output_file_arg(
    raw_path: str,
    flag_name: str,
    *,
    allow_stdout: bool = False,
    empty_msg: str | None = None,
) -> str:
    """Validate that a file output flag is non-empty and not an existing dir."""
    cleaned = raw_path.strip()
    if not cleaned:
        msg = empty_msg or (
            f"{flag_name} requires a non-empty file path or '-' (stdout)."
            if allow_stdout
            else f"{flag_name} requires a non-empty file path, not '-' (stdout)."
        )
        raise errors.MegakernelConfigError(msg)
    if not allow_stdout and cleaned == "-":
        msg = f"{flag_name} requires a non-empty file path, not '-' (stdout)."
        raise errors.MegakernelConfigError(msg)
    if cleaned != "-" and Path(cleaned).is_dir():
        msg = f"{flag_name} path is a directory: {raw_path!r}"
        raise errors.MegakernelConfigError(msg)
    return cleaned


def _validate_json_dest(dest: str) -> str:
    """Validate `--json` destination is non-empty and not an existing directory."""
    return _validate_output_file_arg(
        dest,
        "--json",
        allow_stdout=True,
        empty_msg="--json path must not be empty",
    )


def _emit_json(payload: dict[str, object], dest: str) -> None:
    """Write formatted JSON to stdout when `dest == '-'`, else to file `dest`."""
    cleaned = _validate_json_dest(dest)
    blob = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if cleaned == "-":
        sys.stdout.write(blob)
    else:
        out_path = Path(cleaned)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(blob, encoding="utf-8")


def _add_int_flags(
    parser: argparse.ArgumentParser,
    min_value: int,
    default: int | None,
    specs: tuple[tuple[str, str], ...],
) -> None:
    """Register integer flags sharing `(min_value, default)` onto `parser`."""
    for flag, help_text in specs:
        parser.add_argument(
            flag, type=_MinIntArg(flag, min_value), default=default, help=help_text
        )


def _add_float_flags(
    parser: argparse.ArgumentParser,
    specs: tuple[tuple[str, float | None, float | None, str, float | None, str], ...],
) -> None:
    """Register finite float flags with interval bounds onto `parser`."""
    for flag, low, high, closed, default, help_text in specs:
        parser.add_argument(
            flag,
            type=_FiniteFloatArg(flag, low, high, closed),
            default=default,
            help=help_text,
        )


def _add_source_args(parser: argparse.ArgumentParser) -> None:
    """Register model and chip selection flags on `parser`."""
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--model", type=str, help="Preset name, HF repo, or dir.")
    source_group.add_argument("--config", type=str, help="HF config.json or repo dir.")
    source_group.add_argument("--hf-repo", type=str, help="HuggingFace repository ID.")
    source_group.add_argument(
        "--list-models", action="store_true", help="List presets."
    )
    parser.add_argument("--chip", default=DEFAULT_CHIP, help="TPU generation.")
    parser.add_argument("--act-dtype", type=str, default=None, help="Activation dtype.")
    parser.add_argument("--kv-dtype", type=str, default=None, help="KV cache dtype.")
    parser.add_argument("--state-dtype", type=str, default=None, help="State dtype.")


def _add_workload_args(parser: argparse.ArgumentParser) -> None:
    """Register phase, sequence length, and batch geometry flags on `parser`."""
    parser.add_argument("--phase", choices=get_args(Phase), default=None, help="Phase.")
    _add_int_flags(
        parser,
        1,
        None,
        (
            ("--batch", "Active sequences per step (1 prefill, 16 decode)."),
            ("--decoding-seqs", "Active decoding sequences (--batch alias)."),
            ("--isl", "Input sequence length in tokens."),
        ),
    )
    _add_int_flags(
        parser,
        0,
        None,
        (
            ("--osl", "Output sequence length in tokens (0 for prefill)."),
            ("--context", "Full KV cache context length in tokens."),
            ("--spec-tokens", "Speculative draft tokens for verify."),
            ("--chunk-size", "Chunked prefill token budget per step."),
            ("--microbatches", "Pipeline microbatches per step."),
            ("--segment-layers", "Layers per pipeline/fused segment."),
        ),
    )
    _add_float_flags(
        parser,
        (
            ("--output-tok-s", 0.0, None, "()", None, "Output throughput (tok/s)."),
            (
                "--mean-tpot-ms",
                0.0,
                None,
                "()",
                None,
                "Mean TPOT (time per output token, ms).",
            ),
            ("--prefix-hit-rate", 0.0, 1.0, "[)", None, "Prefix hit rate [0, 1)."),
        ),
    )


def _add_execution_and_host_table_args(parser: argparse.ArgumentParser) -> None:
    """Register `--execution` and `--host-table-hbm` arguments onto `parser`."""
    parser.add_argument(
        "--execution",
        choices=get_args(ExecutionMode),
        default=None,
        help="Step execution mode (`full` or Chunked Encoder-Decoder `ced`).",
    )
    parser.add_argument(
        "--host-table-hbm",
        action="append",
        default=None,
        help=(
            "Override host-table HBM residency as <table_name>=hbm|cpu; "
            "pass repeatedly (aliases: true/1/yes, host/false/0/no)."
        ),
    )


def _add_mesh_and_tuning_args(parser: argparse.ArgumentParser) -> None:
    """Register TPU parallelism, VMEM buffer, and dispatch regime flags."""
    _add_int_flags(
        parser,
        1,
        None,
        (
            ("--tp", "Tensor-parallel degree."),
            ("--ep", "Expert-parallel degree."),
            ("--dcp", "Decode context parallelism (DCP) degree."),
            ("--kv-split", "KV head split factor."),
            ("--kv-page-size", "KV cache page size in tokens (TurboQuant 4-bit)."),
        ),
    )
    _add_int_flags(
        parser,
        1,
        1,
        (
            ("--dp", "Data-parallel degree."),
            ("--pp", "Pipeline-parallel degree."),
            ("--pcp", "Prefill context parallelism (PCP) degree."),
        ),
    )
    _add_int_flags(parser, 0, 0, (("--max-rows-per-call", "Max rows per call."),))
    parser.add_argument(
        "--dma-buffers",
        type=_parse_dma_buffers,
        default=2,
        help="DMA staging buffer slots (2 or 3).",
    )
    parser.add_argument(
        "--layer-groups",
        type=_parse_layer_groups,
        default=None,
        help="Comma-separated layer-group sizes.",
    )
    parser.add_argument(
        "--moe-mode", choices=get_args(MoEMode), default=None, help="MoE mode."
    )
    parser.add_argument(
        "--no-vmem-alias",
        action="store_false",
        dest="vmem_alias",
        help="Disable VMEM aliasing.",
    )
    parser.add_argument(
        "--vmem-fit-headroom", action="store_true", help="Require fit headroom."
    )
    _add_float_flags(
        parser,
        (
            ("--vmem-budget-mib", float(MIN_VMEM_MIB), None, "[)", None, "VMEM MiB."),
            ("--hbm-utilization-cap", 0.0, 1.0, "(]", HBM_UTILIZATION_CAP, "HBM cap."),
            ("--op-overhead-us", 0.0, None, "[)", None, "Per-op overhead (us)."),
            (
                "--per-op-step-us",
                0.0,
                None,
                "()",
                None,
                "Baseline per_op E2E pipeline step latency (us).",
            ),
            ("--step-coverage", 0.0, 1.0, "(]", None, "Step coverage in (0, 1]."),
        ),
    )
    parser.add_argument(
        "--host-head-us",
        type=_parse_host_head_arg,
        default=(0.0, 0.0, False),
        help="Per-step host dispatch head per_op=<us>,fused=<us>.",
    )
    parser.add_argument(
        "--dispatch-regime",
        choices=get_args(DispatchRegime),
        default="auto",
        help="Dispatch regime.",
    )
    parser.add_argument(
        "--objective",
        choices=get_args(ObjectiveMode),
        default="step",
        help="Optimization objective.",
    )
    _add_execution_and_host_table_args(parser)


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    """Register measurement inputs, sweep flags, and plain-text/JSON outputs."""
    parser.add_argument("--measurements", type=str, help="Measurements JSON/alias.")
    parser.add_argument("--regime-sweep", action="store_true", help="Regime matrix.")
    parser.add_argument(
        "--search-layer-groups", action="store_true", help="Layer-group search."
    )
    parser.add_argument(
        "--html",
        type=str,
        default=None,
        help="Write self-contained zero-JS HTML audit report to disk.",
    )
    parser.add_argument(
        "--workbench-html",
        type=str,
        default=None,
        help="Write a static-snapshot Fusion Workbench HTML file to disk.",
    )
    parser.add_argument("--json", nargs="?", const="-", help="JSON stdout or file.")
    parser.add_argument("--explain", action="store_true", help="Metric provenance.")
    parser.add_argument("--unresolved", action="store_true", help="Assumed inputs.")
    parser.add_argument(
        "--no-deployment-preset",
        action="store_false",
        dest="deployment_preset",
        help="Ignore presets.",
    )
    parser.add_argument(
        "--bucket-schedule",
        type=str,
        default=None,
        help=(
            "Write advisory advisor.bucket_schedule.v1 JSON schedule to this path "
            "(or '-' for stdout)."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for the fusion-scope advisor.

    Returns:
        Configured `argparse.ArgumentParser` instance.
    """
    parser = argparse.ArgumentParser(
        prog="python -m vllm_torchtpu.megakernel.advisor",
        description="Estimate megakernel fit and fusion gain across TPU scopes.",
        epilog=(
            "Subcommands: estimate (alias for the default single-run or sweep run); "
            "calibrate (extract measurement priors from an XPlane or Perfetto trace); "
            "serve (run the loopback interactive Fusion Workbench server or export "
            "static workbench HTML)."
        ),
    )
    for add_fn in (
        _add_source_args,
        _add_workload_args,
        _add_mesh_and_tuning_args,
        _add_output_args,
    ):
        add_fn(parser)
    return parser


def _validate_batch_exclusivity(args: argparse.Namespace) -> None:
    """Enforce mutual exclusion and completeness on CLI sequence-count flags."""
    has_batch = args.batch is not None
    has_dec = args.decoding_seqs is not None
    has_littles_law_pair = (
        args.output_tok_s is not None or args.mean_tpot_ms is not None
    )
    if sum((has_batch, has_dec, has_littles_law_pair)) > 1:
        msg = (
            "Specify at most one of --batch, --decoding-seqs, or "
            "(--output-tok-s with --mean-tpot-ms)"
        )
        raise errors.MegakernelConfigError(msg)
    if has_littles_law_pair and (
        args.output_tok_s is None or args.mean_tpot_ms is None
    ):
        msg = "--output-tok-s and --mean-tpot-ms must be provided together"
        raise errors.MegakernelConfigError(msg)


def _validate_measurements_arg(raw_measurements: str | None) -> str | None:
    """Validate optional `--measurements` path or alias, failing on empty/dir."""
    if raw_measurements is None:
        return None
    cleaned = raw_measurements.strip()
    if not cleaned:
        msg = "--measurements must not be empty"
        raise errors.MegakernelConfigError(msg)
    if cleaned not in PUBLIC_MEASUREMENT_ALIASES and Path(cleaned).is_dir():
        msg = f"--measurements path is a directory: {raw_measurements!r}"
        raise errors.MegakernelConfigError(msg)
    return cleaned


def _validate_non_empty_cli_values(args: argparse.Namespace) -> None:
    """Reject empty/whitespace name or path strings and directory output paths."""
    if not args.chip.strip():
        msg = "--chip must not be empty"
        raise errors.MegakernelConfigError(msg)
    for flag, raw_val in (
        ("--act-dtype", args.act_dtype),
        ("--kv-dtype", args.kv_dtype),
        ("--state-dtype", args.state_dtype),
    ):
        if raw_val is not None and not raw_val.strip():
            msg = f"{flag} must not be empty"
            raise errors.MegakernelConfigError(msg)
    args.measurements = _validate_measurements_arg(args.measurements)
    if args.json is not None:
        args.json = _validate_json_dest(args.json)


def _is_sweep_mode(args: argparse.Namespace) -> bool:
    """Return whether parsed CLI arguments select a regime sweep run."""
    return bool(
        args.regime_sweep
        or args.bucket_schedule is not None
        or args.workbench_html is not None
    )


FLAG_EXEMPT_DEFAULTS: Mapping[str, tuple[object, ...]] = MappingProxyType(
    {
        "--objective": ("step",),
        "--hbm-utilization-cap": (HBM_UTILIZATION_CAP,),
    }
)
CLI_NO_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--list-models",
        "--no-vmem-alias",
        "--vmem-fit-headroom",
        "--regime-sweep",
        "--search-layer-groups",
        "--explain",
        "--unresolved",
        "--no-deployment-preset",
    }
)
CLI_OPTIONAL_VALUE_FLAGS: frozenset[str] = frozenset({"--json"})
CLI_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--model",
        "--config",
        "--hf-repo",
        "--chip",
        "--act-dtype",
        "--kv-dtype",
        "--state-dtype",
        "--phase",
        "--batch",
        "--decoding-seqs",
        "--isl",
        "--osl",
        "--context",
        "--spec-tokens",
        "--chunk-size",
        "--microbatches",
        "--segment-layers",
        "--output-tok-s",
        "--mean-tpot-ms",
        "--prefix-hit-rate",
        "--tp",
        "--ep",
        "--dcp",
        "--kv-split",
        "--kv-page-size",
        "--dp",
        "--pp",
        "--pcp",
        "--max-rows-per-call",
        "--dma-buffers",
        "--layer-groups",
        "--moe-mode",
        "--vmem-budget-mib",
        "--hbm-utilization-cap",
        "--op-overhead-us",
        "--per-op-step-us",
        "--step-coverage",
        "--host-head-us",
        "--dispatch-regime",
        "--objective",
        "--execution",
        "--host-table-hbm",
        "--measurements",
        "--html",
        "--workbench-html",
        "--bucket-schedule",
    }
)
CLI_KNOWN_FLAGS: frozenset[str] = (
    CLI_NO_VALUE_FLAGS | CLI_OPTIONAL_VALUE_FLAGS | CLI_VALUE_FLAGS
)
FLAG_APPLICABILITY_TABLE: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "regime_sweep": (
            "--search-layer-groups",
            "--explain",
            "--phase",
            "--batch",
            "--decoding-seqs",
            "--output-tok-s",
            "--mean-tpot-ms",
            "--isl",
            "--osl",
            "--context",
            "--prefix-hit-rate",
            "--spec-tokens",
            "--chunk-size",
            "--microbatches",
            "--segment-layers",
            "--kv-split",
            "--layer-groups",
            "--moe-mode",
            "--per-op-step-us",
            "--step-coverage",
        ),
        "search_layer_groups": (
            "--explain",
            "--unresolved",
            "--objective",
            "--per-op-step-us",
            "--step-coverage",
            "--hbm-utilization-cap",
            "--segment-layers",
        ),
        "single_decode": (
            "--microbatches",
            "--chunk-size",
            "--prefix-hit-rate",
            "--spec-tokens",
            "--execution",
        ),
        "single_verify": (
            "--microbatches",
            "--chunk-size",
            "--prefix-hit-rate",
            "--execution",
        ),
        "single_prefill": (
            "--decoding-seqs",
            "--output-tok-s",
            "--mean-tpot-ms",
            "--spec-tokens",
            "--max-rows-per-call",
        ),
        "single_mixed": ("--microbatches", "--max-rows-per-call"),
        "list_models": (),
        "calibrate": (
            "--regime-sweep",
            "--search-layer-groups",
            "--html",
            "--workbench-html",
            "--bucket-schedule",
            "--explain",
            "--unresolved",
            "--isl",
            "--osl",
            "--context",
            "--prefix-hit-rate",
            "--chunk-size",
            "--microbatches",
            "--segment-layers",
            "--spec-tokens",
            "--layer-groups",
            "--kv-split",
            "--kv-page-size",
            "--dma-buffers",
            "--moe-mode",
            "--measurements",
            "--op-overhead-us",
            "--dispatch-regime",
            "--host-head-us",
            "--per-op-step-us",
            "--step-coverage",
            "--max-rows-per-call",
            "--objective",
            "--execution",
            "--host-table-hbm",
            "--json",
            "--list-models",
            "--no-deployment-preset",
            "--no-vmem-alias",
            "--vmem-fit-headroom",
            "--vmem-budget-mib",
            "--hbm-utilization-cap",
            "--act-dtype",
            "--kv-dtype",
            "--state-dtype",
            "--config",
            "--hf-repo",
            "--decoding-seqs",
            "--output-tok-s",
            "--mean-tpot-ms",
        ),
    }
)
CALIBRATE_SUPPORTED_FLAGS: tuple[str, ...] = (
    "--trace",
    "--out",
    "--chip",
    "--model",
    "--num-layers",
    "--pp",
    "--phase",
    "--batch",
    "--tp",
    "--ep",
    "--dp",
    "--dcp",
    "--pcp",
    "--scope",
)


def _match_cli_flag(arg: str, known_flags: Collection[str]) -> tuple[str | None, bool]:
    """Resolve one `--flag` or `--flag=val` token to `(canonical_flag, has_eq)`."""
    if not arg.startswith("--") or len(arg) <= len("--"):
        return None, False
    raw_flag, sep, _ = arg.partition("=")
    has_eq = bool(sep)
    if raw_flag in known_flags:
        return raw_flag, has_eq
    matches = [flag for flag in known_flags if flag.startswith(raw_flag)]
    return (matches[0] if len(matches) == 1 else None), has_eq


def _explicit_flags_in_argv(
    argv: Sequence[str],
    known_flags: Collection[str],
    no_value_flags: Collection[str],
) -> frozenset[str]:
    """Return canonical `--flag` names explicitly provided in `argv`."""
    explicit: set[str] = set()
    idx = 0
    while idx < len(argv):
        arg = argv[idx]
        if arg == "--":
            break
        matched, has_eq = _match_cli_flag(arg, known_flags)
        if matched is not None:
            explicit.add(matched)
            if not has_eq and matched not in no_value_flags:
                is_opt = matched in CLI_OPTIONAL_VALUE_FLAGS
                has_opt_val = idx + 1 < len(argv) and (
                    argv[idx + 1] == "-" or not argv[idx + 1].startswith("-")
                )
                if not is_opt or has_opt_val:
                    idx += 1
        idx += 1
    return frozenset(explicit)


def _is_unset_flag_value(val: object) -> bool:
    """Return True for `None` or boolean `False` without matching numeric `0`/`0.0`."""
    return val is None or (type(val) is bool and val is False)


def _is_exempt_flag_value(flag: str, val: object) -> bool:
    """Return True when `val` strictly equals an exempt default for `flag`."""
    return any(
        type(val) is type(exempt) and val == exempt
        for exempt in FLAG_EXEMPT_DEFAULTS.get(flag, ())
    )


def _disallowed_flags_for_mode(
    mode: str,
    parsed_flags: Mapping[str, object],
    explicit_flags: frozenset[str] | None = None,
) -> list[str]:
    """Return CLI flags set to values outside `FLAG_APPLICABILITY_TABLE[mode]`."""
    bad: list[str] = []
    for flag in FLAG_APPLICABILITY_TABLE[mode]:
        val = parsed_flags[flag[2:].replace("-", "_")]
        if explicit_flags is not None:
            is_disallowed = flag in explicit_flags and not _is_exempt_flag_value(
                flag, val
            )
        else:
            is_disallowed = not _is_unset_flag_value(val) and (
                mode == "regime_sweep" or not _is_exempt_flag_value(flag, val)
            )
        if is_disallowed:
            bad.append(f"{flag} {val}" if flag == "--objective" else flag)
    return bad


def _validate_single_mode_flags(
    args: argparse.Namespace,
    explicit_flags: frozenset[str] | None,
    parsed_flags: Mapping[str, object],
) -> None:
    """Validate single-run and `--search-layer-groups` flag constraints."""
    if args.search_layer_groups and (
        bad := _disallowed_flags_for_mode(
            "search_layer_groups", parsed_flags, explicit_flags
        )
    ):
        msg = f"--search-layer-groups cannot be combined with {', '.join(bad)}"
        raise errors.MegakernelConfigError(msg)
    phase = args.phase or DEFAULT_PHASE
    if bad := _disallowed_flags_for_mode(
        f"single_{phase}", parsed_flags, explicit_flags
    ):
        msg = f"{', '.join(bad)} is not valid with --phase {phase}"
        raise errors.MegakernelConfigError(msg)
    if phase == "prefill" and args.dcp is not None and args.dcp > 1:
        msg = "--dcp > 1 is not valid with --phase prefill"
        raise errors.MegakernelConfigError(msg)
    if phase in ("decode", "verify") and args.pcp is not None and args.pcp > 1:
        msg = f"--pcp > 1 is not valid with --phase {phase}"
        raise errors.MegakernelConfigError(msg)
    if (
        phase != "prefill"
        and args.dcp is not None
        and args.dcp > 1
        and args.kv_split is not None
        and args.kv_split > 1
        and args.kv_split != args.dcp
    ):
        msg = f"kv_split ({args.kv_split}) must match dcp ({args.dcp}) when both > 1"
        raise errors.MegakernelConfigError(msg)
    if (
        args.segment_layers is not None or "--segment-layers" in (explicit_flags or ())
    ) and args.layer_groups is not None:
        msg = "--segment-layers cannot be combined with --layer-groups"
        raise errors.MegakernelConfigError(msg)
    eff_isl = DEFAULT_PREFILL_ISL if args.isl is None else args.isl
    if args.context is not None and 0 < args.context < eff_isl:
        msg = f"--context ({args.context}) must be >= --isl ({eff_isl}) when nonzero"
        raise errors.MegakernelConfigError(msg)
    if (
        phase == "prefill"
        and (args.chunk_size or 0) > 0
        and args.microbatches is not None
    ):
        msg = "--microbatches cannot be combined with positive --chunk-size"
        raise errors.MegakernelConfigError(msg)


def _validate_cli_combinations(
    args: argparse.Namespace,
    explicit_flags: frozenset[str] | None = None,
) -> None:
    """Enforce fail-closed CLI mode and flag combinations."""
    _validate_batch_exclusivity(args)
    _validate_non_empty_cli_values(args)
    parsed_flags = vars(args)
    is_sweep = _is_sweep_mode(args)
    if not args.deployment_preset and not is_sweep:
        msg = (
            "--no-deployment-preset requires a sweep mode "
            "(--regime-sweep, --bucket-schedule, or --workbench-html)"
        )
        raise errors.MegakernelConfigError(msg)
    if args.list_models:
        return
    if is_sweep:
        if bad := _disallowed_flags_for_mode(
            "regime_sweep", parsed_flags, explicit_flags
        ):
            if args.regime_sweep:
                mode_flag = "--regime-sweep"
            elif args.bucket_schedule is not None:
                mode_flag = "--bucket-schedule"
            else:
                mode_flag = "--workbench-html"
            msg = f"{mode_flag} cannot be combined with {', '.join(bad)}"
            raise errors.MegakernelConfigError(msg)
        return
    _validate_single_mode_flags(args, explicit_flags, parsed_flags)


def _validate_unique_output_paths(args: argparse.Namespace) -> None:
    """Reject output destination collisions across file-writing CLI flags."""
    seen_paths: dict[Path, str] = {}
    for flag_name, raw_dest in (
        ("--html", args.html),
        ("--workbench-html", args.workbench_html),
        ("--bucket-schedule", args.bucket_schedule),
        ("--json", args.json),
    ):
        if raw_dest is None or raw_dest == "-":
            continue
        resolved = Path(raw_dest).resolve()
        if (prior_flag := seen_paths.get(resolved)) is not None:
            msg = (
                f"Cannot write both {prior_flag} and {flag_name} "
                f"to the same path: {raw_dest!r}."
            )
            raise errors.MegakernelConfigError(msg)
        seen_paths[resolved] = flag_name


def _validate_stdout_bucket_schedule(args: argparse.Namespace) -> None:
    """Reject conflicting stdout destinations for `--bucket-schedule -`."""
    if args.bucket_schedule != "-":
        return
    if args.json == "-":
        msg = "Cannot output both --bucket-schedule and --json to stdout ('-')."
        raise errors.MegakernelConfigError(msg)
    if args.regime_sweep and args.json is None:
        msg = (
            "Cannot output --bucket-schedule to stdout ('-') when --regime-sweep "
            "text table is requested."
        )
        raise errors.MegakernelConfigError(msg)


def _validate_output_exclusivity(args: argparse.Namespace) -> None:
    """Enforce valid CLI output paths and flag combinations before evaluation."""
    if args.html is not None:
        args.html = _validate_output_file_arg(args.html, "--html")
    if args.workbench_html is not None:
        args.workbench_html = _validate_output_file_arg(
            args.workbench_html, "--workbench-html"
        )
    if args.bucket_schedule is not None:
        args.bucket_schedule = _validate_output_file_arg(
            args.bucket_schedule, "--bucket-schedule", allow_stdout=True
        )
    if _is_sweep_mode(args) and args.unresolved and not args.regime_sweep:
        msg = (
            "--unresolved requires --regime-sweep or single-run output "
            "and cannot be combined with --bucket-schedule or --workbench-html alone."
        )
        raise errors.MegakernelConfigError(msg)
    for flag_active, flag_name, blocked_active, blocked_name in (
        (args.unresolved, "--unresolved", args.json is not None, "--json"),
        (args.explain, "--explain", args.json is not None, "--json"),
        (
            args.search_layer_groups,
            "--search-layer-groups",
            args.html is not None,
            "--html",
        ),
    ):
        if flag_active and blocked_active:
            msg = f"{flag_name} cannot be combined with {blocked_name}."
            raise errors.MegakernelConfigError(msg)
    _validate_unique_output_paths(args)
    _validate_stdout_bucket_schedule(args)


def _resolve_cli_batch(args: argparse.Namespace) -> tuple[int, bool]:
    """Resolve `(batch, batch_explicit)` from CLI sequence-count flags."""
    if args.batch is not None:
        return args.batch, True
    if args.decoding_seqs is not None:
        return args.decoding_seqs, True
    if args.output_tok_s is not None and args.mean_tpot_ms is not None:
        return derive_decoding_sequences(args.output_tok_s, args.mean_tpot_ms)[1], True
    phase = args.phase or DEFAULT_PHASE
    default_batch = 1 if phase == "prefill" else RECOMMEND_DEFAULT_BATCH
    dp = 1 if args.dp is None else args.dp
    return align_batch_to_dp(default_batch, dp), False


def _build_base_workload(args: argparse.Namespace) -> WorkloadSpec:
    """Construct shared `WorkloadSpec` defaults for sweep and single evaluation."""
    host_per_op_us, host_fused_us, host_explicit = args.host_head_us
    host_table_hbm_overrides = _parse_host_table_hbm(args.host_table_hbm)
    return WorkloadSpec(
        vmem_alias=args.vmem_alias,
        vmem_fit_headroom=args.vmem_fit_headroom,
        op_overhead_us=args.op_overhead_us,
        vmem_budget_mib=args.vmem_budget_mib,
        dma_buffers=args.dma_buffers,
        max_rows_per_call=args.max_rows_per_call,
        host_head_per_op_us=host_per_op_us,
        host_head_fused_us=host_fused_us,
        host_head_explicit=host_explicit,
        per_op_step_us=args.per_op_step_us,
        step_coverage=args.step_coverage,
        hbm_utilization_cap=args.hbm_utilization_cap,
        dispatch_regime=args.dispatch_regime,
        objective=args.objective,
        execution=args.execution,
        kv_page_size=(
            TURBOQUANT_DEFAULT_PAGE_SIZE
            if args.kv_page_size is None
            else args.kv_page_size
        ),
        host_table_hbm_overrides=host_table_hbm_overrides,
    )


def _build_single_workload(
    args: argparse.Namespace,
    *,
    batch: int,
    batch_explicit: bool,
    layout: ParallelLayout,
) -> WorkloadSpec:
    """Construct `WorkloadSpec` from parsed CLI arguments and resolved layout."""
    phase: Phase = args.phase or DEFAULT_PHASE
    default_osl = DEFAULT_PREFILL_OSL if phase == "prefill" else DEFAULT_DECODE_OSL
    default_spec_tokens = DEFAULT_SPEC_TOKENS if phase == "verify" else 0
    return replace(
        _build_base_workload(args),
        phase=phase,
        batch=batch,
        isl=DEFAULT_PREFILL_ISL if args.isl is None else args.isl,
        osl=default_osl if args.osl is None else args.osl,
        context=0 if args.context is None else args.context,
        prefix_hit_rate=0.0 if args.prefix_hit_rate is None else args.prefix_hit_rate,
        spec_tokens=(
            default_spec_tokens if args.spec_tokens is None else args.spec_tokens
        ),
        chunk_size=0 if args.chunk_size is None else args.chunk_size,
        microbatches=0 if args.microbatches is None else args.microbatches,
        segment_layers=0 if args.segment_layers is None else args.segment_layers,
        tp=layout.tp,
        ep=layout.ep,
        dp=layout.dp,
        pp=layout.pp,
        dcp=layout.dcp,
        pcp=layout.pcp,
        kv_split=1 if args.kv_split is None else args.kv_split,
        layer_groups=layout.layer_groups,
        moe_mode="masked_on_chip" if args.moe_mode is None else args.moe_mode,
        batch_explicit=batch_explicit,
        moe_mode_explicit=args.moe_mode is not None,
    )


def _resolve_model_target(
    model: str | None,
    config: str | None,
    hf_repo: str | None,
) -> str | Path:
    """Validate and extract the model preset, repo alias, or config path."""
    if config is not None:
        raw_config = config.strip()
        if not raw_config:
            msg = "--config path must not be empty"
            raise errors.MegakernelConfigError(msg)
        config_path = Path(raw_config)
        cfg_file = config_path / "config.json" if config_path.is_dir() else config_path
        if not cfg_file.is_file():
            msg = f"Missing config file: {config!r}"
            raise errors.MegakernelConfigError(msg)
        return config_path
    for flag, raw_str in (("--model", model), ("--hf-repo", hf_repo)):
        if raw_str is not None:
            cleaned = raw_str.strip()
            if not cleaned:
                msg = f"{flag} must not be empty"
                raise errors.MegakernelConfigError(msg)
            return cleaned
    msg = "One of --model, --config, --hf-repo, or --list-models is required"
    raise errors.MegakernelConfigError(msg)


def _resolve_cli_model_and_chip(
    args: argparse.Namespace,
) -> tuple[ModelProfile, ChipSpec]:
    """Resolve `ModelProfile` and `ChipSpec` from CLI source arguments."""
    target = _resolve_model_target(args.model, args.config, args.hf_repo)
    profile = resolve_model_profile(
        target,
        act_dtype=args.act_dtype,
        kv_dtype=args.kv_dtype,
        state_dtype=args.state_dtype,
    )
    if args.kv_page_size is not None:
        if canonical_kv_dtype(profile.kv_dtype) != "turboquant_4bit_nc":
            msg = (
                "--kv-page-size requires a turboquant_4bit_nc KV dtype, "
                f"got kv_dtype={profile.kv_dtype!r}"
            )
            raise errors.MegakernelConfigError(msg)
        if args.kv_page_size not in TURBOQUANT_SUPPORTED_PAGE_SIZES:
            msg = (
                "--kv-page-size must be in "
                f"{TURBOQUANT_SUPPORTED_PAGE_SIZES}, got {args.kv_page_size}"
            )
            raise errors.MegakernelConfigError(msg)
    if args.state_dtype is not None and profile.num_linear_layers == 0:
        msg = (
            "--state-dtype requires a model with linear attention layers, "
            f"but {profile.name} has num_linear_layers=0"
        )
        raise errors.MegakernelConfigError(msg)
    return profile, resolve_chip_spec(args.chip)


def _finish_output(
    args: argparse.Namespace,
    payload: dict[str, object],
    render_text: Callable[[], str],
    exit_code: int,
) -> int:
    """Write either JSON or rendered plain text and return `exit_code`."""
    if args.json is not None:
        _emit_json(payload, args.json)
    else:
        sys.stdout.write(render_text() + "\n")
    return exit_code


def _run_sweep_command(
    args: argparse.Namespace,
    profile: ModelProfile,
    chip_spec: ChipSpec,
    measurements_path: str | None,
) -> int:
    """Execute a regime sweep and emit text, JSON, HTML, or schedule outputs."""
    base_workload = replace(
        _build_base_workload(args),
        tp=args.tp or 1,
        ep=args.ep or 1,
        dp=args.dp,
        pp=args.pp,
        dcp=1 if args.dcp is None else args.dcp,
        pcp=args.pcp,
        batch_explicit=True,
    )
    sweep_options = RegimeSweepOptions(
        base_workload=base_workload,
        tp=args.tp,
        ep=args.ep,
        dp=args.dp,
        pp=args.pp,
        dcp=args.dcp,
        pcp=args.pcp,
        deployment_preset=args.deployment_preset,
        measurements=measurements_path,
    )
    sweep = advise_regimes(profile, chip_spec, options=sweep_options)
    explicit_mesh = (
        any(v is not None for v in (args.tp, args.ep, args.dcp))
        or args.dp != 1
        or args.pp != 1
        or args.pcp != 1
    )
    if (
        args.config is not None
        and sweep_options.deployment_preset
        and not explicit_mesh
        and (preset := match_preset_by_geometry(profile)) is not None
    ):
        sys.stderr.write(
            f"Config matched validated preset {preset}: "
            "its 6-axis reference topologies apply.\n"
        )
    invalid = any(is_invalid_config_verdict(entry.verdict) for entry in sweep.regimes)
    exit_code = INVALID_CONFIG_EXIT_CODE if invalid else 0
    if args.html is not None:
        write_advisor_html(sweep, args.html)
    if args.workbench_html is not None:
        loaded_measurements = (
            load_measurements(
                measurements_path,
                chip_name=chip_spec.name,
                model_name=profile.name,
                model_canonicalizer=models.canonicalize_model_name,
            )
            if measurements_path is not None
            else None
        )
        write_workbench_html(
            profile,
            chip_spec,
            sweep,
            args.workbench_html,
            measurements=loaded_measurements,
        )
    if args.bucket_schedule is not None:
        if args.bucket_schedule == "-":
            _emit_json(build_bucket_schedule(sweep).to_dict(), "-")
        else:
            write_bucket_schedule(sweep, args.bucket_schedule)
    if args.json is None and not args.regime_sweep:
        return exit_code
    return _finish_output(
        args,
        sweep.to_dict(),
        lambda: format_regime_table(sweep, unresolved=args.unresolved),
        exit_code,
    )


def _format_single_layout_source(
    args: argparse.Namespace,
    profile: ModelProfile,
    workload: WorkloadSpec,
    layout_label: str,
) -> str:
    """Build the parenthetical `Layout:` source note for single-run output."""
    if args.tp is not None:
        if args.ep is None and profile.num_experts > 0:
            return "user-specified, EP derived"
        return "user-specified"
    role: Phase | None = (
        "decode"
        if workload.phase in ("decode", "verify")
        else ("prefill" if workload.phase == "prefill" else None)
    )
    preset = models.get_deployment_preset(profile.name) if role is not None else None
    if preset is None or role is None:
        return "auto-recommended"
    preset_layout = models.preset_layout_for(preset, phase=role)
    preset_label = format_effective_layout_label(
        WorkloadSpec(
            phase=workload.phase,
            tp=preset_layout.tp,
            ep=preset_layout.ep,
            dp=preset_layout.dp,
            pp=preset_layout.pp,
            dcp=preset_layout.dcp,
            pcp=preset_layout.pcp,
        )
    )
    if preset_label == layout_label:
        return "auto-recommended"
    return f"auto-recommended; {role} preset: {preset_label}"


def _run_single_command(
    args: argparse.Namespace,
    profile: ModelProfile,
    chip_spec: ChipSpec,
    measurements_path: str | None,
) -> int:
    """Evaluate a single workload or layer-group search and write output."""
    phase: Phase = args.phase or DEFAULT_PHASE
    batch_size, batch_explicit = _resolve_cli_batch(args)
    tp_degree, ep_degree, dcp_degree = args.tp, args.ep, args.dcp
    initial_layout = ParallelLayout(
        tp=1 if tp_degree is None else tp_degree,
        ep=1 if ep_degree is None else ep_degree,
        dp=args.dp,
        pp=args.pp,
        dcp=1 if dcp_degree is None else dcp_degree,
        pcp=args.pcp,
        layer_groups=() if args.layer_groups is None else args.layer_groups,
    )
    base_workload = _build_single_workload(
        args, batch=batch_size, batch_explicit=batch_explicit, layout=initial_layout
    )
    if tp_degree is None:
        search_opts = ParallelismSearchOptions(
            dp=args.dp,
            pp=args.pp,
            dcp=0 if dcp_degree is None else dcp_degree,
            pcp=args.pcp,
            ep=ep_degree,
            phase=phase,
            base_workload=base_workload,
            host_table_hbm_overrides=base_workload.host_table_hbm_overrides,
            kv_page_size=args.kv_page_size,
            measurements=measurements_path,
        )
        recommendation = recommend_parallelism(profile, chip_spec, options=search_opts)
        tp_degree, dcp_degree, ep_degree = (
            recommendation.tp,
            recommendation.dcp,
            recommendation.ep,
        )
        if phase != "prefill" and dcp_degree > 1:
            base_workload = replace(base_workload, kv_split=dcp_degree)
    else:
        eff_pcp = effective_pcp(base_workload)
        eff_tp_degree = effective_tp(
            replace(
                base_workload,
                tp=tp_degree,
                dcp=1 if dcp_degree is None else dcp_degree,
                pcp=args.pcp,
            )
        )
        ep_degree = resolve_ep(profile, eff_tp_degree, args.dp, eff_pcp, ep_degree)
    workload = replace(
        base_workload,
        tp=tp_degree,
        ep=ep_degree,
        dcp=1 if dcp_degree is None else dcp_degree,
    )
    if args.search_layer_groups:
        search_report = search_layer_groups(
            profile, workload, chip_spec, measurements=measurements_path
        )
        invalid = bool(mesh_divisibility_reasons(profile, workload, chip_spec))
        exit_code = _finish_output(
            args,
            search_report.to_dict(),
            lambda: format_layer_group_search(search_report),
            INVALID_CONFIG_EXIT_CODE if invalid else 0,
        )
    else:
        report = advise(profile, workload, chip_spec, measurements=measurements_path)
        layout_source = _format_single_layout_source(
            args, profile, workload, report.layout
        )
        if args.html is not None:
            write_advisor_html(report, args.html)
        exit_code = _finish_output(
            args,
            report.to_dict(),
            lambda: format_advisor_summary(
                report,
                explain=args.explain,
                unresolved=args.unresolved,
                layout_source=layout_source,
            ),
            INVALID_CONFIG_EXIT_CODE
            if is_invalid_config_verdict(report.verdict)
            else 0,
        )
    if args.json is None and args.ep is None and profile.num_experts > 0:
        sys.stdout.write(f"Derived EP: ep={workload.ep} (--ep omitted)\n")
    return exit_code


def _dispatch(
    args: argparse.Namespace,
    explicit_flags: frozenset[str] | None = None,
) -> int:
    """Dispatch parsed CLI arguments to listing, regime sweep, or estimate."""
    _validate_cli_combinations(args, explicit_flags)
    _validate_output_exclusivity(args)
    if args.list_models:
        sys.stdout.write(format_model_listing() + "\n")
        return 0
    profile, chip_spec = _resolve_cli_model_and_chip(args)
    if _is_sweep_mode(args):
        return _run_sweep_command(args, profile, chip_spec, args.measurements)
    return _run_single_command(args, profile, chip_spec, args.measurements)


def build_calibrate_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `advisor calibrate`."""
    parser = argparse.ArgumentParser(
        prog="python -m vllm_torchtpu.megakernel.advisor calibrate",
        description="Calibrate TPU megakernel advisor priors from XPlane/Perfetto.",
    )
    parser.add_argument(
        "--trace",
        required=True,
        help="Path to .xplane.pb, profile directory, or Perfetto .json/.json.gz",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Destination path for advisor.measurements.v1 JSON",
    )
    parser.add_argument(
        "--chip",
        default=DEFAULT_CHIP,
        help=(
            "Target TPU chip validated and recorded in source metadata "
            f"(default: {DEFAULT_CHIP})."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Model preset, config path, or HuggingFace repo recorded in source "
            "metadata and providing layer count for launch-gap normalization "
            "(default: None)."
        ),
    )
    parser.add_argument(
        "--num-layers",
        type=_MinIntArg("--num-layers", 1),
        default=None,
        help=(
            "Per-rank decoder layers for conserved boundary normalization "
            "(overrides --model / --pp when pp > 1)."
        ),
    )
    parser.add_argument(
        "--pp",
        type=_MinIntArg("--pp", 1),
        default=1,
        help=(
            "Pipeline-parallel stage count (>= 1) recorded in source metadata "
            "(sets source.step_unit='per_stage' whenever pp > 1, even when "
            "--num-layers is set, and divides --model layer count when "
            "--num-layers is omitted; default: 1)."
        ),
    )
    parser.add_argument(
        "--phase",
        choices=get_args(Phase),
        default=DEFAULT_PHASE,
        help=(
            "Serving phase selecting steady-state steps to evaluate and recorded "
            f"in source metadata (default: {DEFAULT_PHASE})."
        ),
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help=(
            "Active sequence batch size (>= 1) recorded in source metadata "
            "(default: None)."
        ),
    )
    parser.add_argument(
        "--tp",
        type=int,
        default=None,
        help=(
            "Power-of-two tensor-parallel degree recorded in source metadata and "
            "used as fallback collective group size (default: None)."
        ),
    )
    parser.add_argument(
        "--ep",
        type=int,
        default=None,
        help=(
            "Expert-parallel degree (>= 1) recorded in source metadata (default: None)."
        ),
    )
    parser.add_argument(
        "--dp",
        type=int,
        default=None,
        help="Data-parallel degree (>= 1) recorded in source metadata (default: None).",
    )
    parser.add_argument(
        "--dcp",
        type=int,
        default=None,
        help=(
            "Power-of-two decode context-parallel degree recorded in source metadata "
            "(default: None)."
        ),
    )
    parser.add_argument(
        "--pcp",
        type=int,
        default=None,
        help=(
            "Power-of-two prefill context-parallel degree recorded in source metadata "
            "(default: None)."
        ),
    )
    valid_scopes = ", ".join(sorted(VALID_SOURCE_SCOPES - {""}))
    parser.add_argument(
        "--scope",
        type=str,
        default=None,
        help=(
            f"Execution scope recorded in source metadata ({valid_scopes}; "
            "default: None)."
        ),
    )
    return parser


def _validate_calibrate_cli_values(
    args: argparse.Namespace,
) -> tuple[Path, Path, str, str | None]:
    """Validate non-empty paths/names and output destination for `calibrate`."""
    trace_path = validate_trace_path(args.trace, flag_label=True)
    out_path = validate_out_path(args.out, flag_label=True)
    if out_path is None:
        msg = "--out must be a non-empty file path"
        raise errors.MegakernelConfigError(msg)
    chip_str = validate_calibrate_text_arg(args.chip, "--chip")
    model_str = (
        validate_calibrate_text_arg(args.model, "--model")
        if args.model is not None
        else None
    )
    return trace_path, out_path, chip_str, model_str


def _run_calibrate_cli(argv: Sequence[str]) -> int:
    """Parse arguments and execute the `calibrate` subcommand."""
    args = build_calibrate_arg_parser().parse_args(list(argv))
    trace_path, out_path, chip_str, model_str = _validate_calibrate_cli_values(args)
    calibrate_options = CalibrateOptions(
        chip=chip_str,
        model=model_str,
        phase=args.phase,
        batch=args.batch,
        tp=args.tp,
        ep=args.ep,
        dp=args.dp,
        num_layers=args.num_layers,
        pp=args.pp,
        dcp=args.dcp,
        pcp=args.pcp,
        scope=args.scope,
    )
    calibrate_trace(trace_path, out_path, options=calibrate_options)
    return 0


def build_serve_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `advisor serve`."""
    parser = argparse.ArgumentParser(
        prog="python -m vllm_torchtpu.megakernel.advisor serve",
        description="Run the loopback Python-backed Fusion Workbench server.",
    )
    src_group = parser.add_mutually_exclusive_group()
    src_group.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Model preset, HF repo, or local dir "
            f"(default: {DEFAULT_SERVE_MODEL} when no source flag is set)."
        ),
    )
    src_group.add_argument(
        "--config",
        type=str,
        default=None,
        help="Local HuggingFace config.json file or model directory (default: None).",
    )
    src_group.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="HuggingFace repository ID for model geometry resolution (default: None).",
    )
    parser.add_argument(
        "--chip",
        default=DEFAULT_CHIP,
        help=f"Target TPU chip name or alias (default: {DEFAULT_CHIP}).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help=(
            "Loopback bind address for the workbench server "
            f"(default: {DEFAULT_SERVE_HOST})."
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=(
            f"TCP bind port in [0, {MAX_TCP_PORT}], or 0 for an ephemeral port "
            f"(default: {DEFAULT_SERVE_PORT})."
        ),
    )
    parser.add_argument(
        "--measurements",
        type=str,
        default=None,
        help=(
            "Path to an advisor.measurements.v1 JSON file or bundled/auto alias "
            "(default: None)."
        ),
    )
    parser.add_argument(
        "--pp",
        type=_MinIntArg("--pp", 1),
        default=None,
        help=(
            "Pipeline-parallel stage count (>= 1) dividing --model layer count "
            "during uploaded trace calibration (default: 1)."
        ),
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help=(
            "Skip opening the workbench URL in a browser on startup "
            "(default: False, opens browser)."
        ),
    )
    parser.add_argument(
        "--export-html",
        type=str,
        default=None,
        help="Write static-snapshot workbench HTML and exit without serving.",
    )
    _add_execution_and_host_table_args(parser)
    return parser


def _resolve_serve_base_workload(args: argparse.Namespace) -> WorkloadSpec | None:
    """Parse optional serve workload overrides from CLI flags."""
    host_table_hbm_overrides = _parse_host_table_hbm(args.host_table_hbm)
    if args.execution is None and host_table_hbm_overrides is None:
        return None
    return WorkloadSpec(
        execution=args.execution,
        host_table_hbm_overrides=host_table_hbm_overrides,
    )


def _resolve_serve_targets(
    args: argparse.Namespace,
) -> tuple[ModelProfile, ChipSpec, MeasurementsData | None]:
    """Validate inputs and resolve model profile, chip, and measurements."""
    if not args.chip.strip():
        msg = "--chip must not be empty"
        raise errors.MegakernelConfigError(msg)
    cleaned_measurements = _validate_measurements_arg(args.measurements)
    model_argument = (
        DEFAULT_SERVE_MODEL
        if args.model is None and args.config is None and args.hf_repo is None
        else args.model
    )
    model_target = _resolve_model_target(model_argument, args.config, args.hf_repo)
    model_profile = resolve_model_profile(model_target)
    chip_specification = resolve_chip_spec(args.chip)
    loaded_measurements = (
        load_measurements(
            cleaned_measurements,
            chip_name=chip_specification.name,
            model_name=model_profile.name,
            model_canonicalizer=models.canonicalize_model_name,
        )
        if cleaned_measurements is not None
        else None
    )
    return model_profile, chip_specification, loaded_measurements


def _run_serve_cli(argv: Sequence[str]) -> int:
    """Validate arguments and run `advisor serve` or `--export-html`."""
    args = build_serve_arg_parser().parse_args(list(argv))
    export_destination = (
        _validate_output_file_arg(args.export_html, "--export-html")
        if args.export_html is not None
        else None
    )
    if export_destination is not None:
        present_server_flags = [
            flag
            for flag, is_present in (
                ("--host", args.host is not None),
                ("--port", args.port is not None),
                ("--no-browser", args.no_browser),
                ("--pp", args.pp is not None),
            )
            if is_present
        ]
        if present_server_flags:
            msg = (
                "--export-html cannot be combined with server options: "
                f"{', '.join(present_server_flags)}"
            )
            raise errors.MegakernelConfigError(msg)
        model_profile, chip_specification, loaded_measurements = _resolve_serve_targets(
            args
        )
        base_workload = _resolve_serve_base_workload(args)
        sweep_report = advise_regimes(
            model_profile,
            chip_specification,
            options=RegimeSweepOptions(
                measurements=loaded_measurements,
                base_workload=base_workload,
            ),
        )
        write_workbench_html(
            model_profile,
            chip_specification,
            sweep_report,
            export_destination,
            measurements=loaded_measurements,
        )
        return (
            INVALID_CONFIG_EXIT_CODE
            if any(
                is_invalid_config_verdict(entry.verdict)
                for entry in sweep_report.regimes
            )
            else 0
        )
    raw_host = DEFAULT_SERVE_HOST if args.host is None else args.host
    safe_host = validate_loopback_host(raw_host)
    port = DEFAULT_SERVE_PORT if args.port is None else args.port
    if port < 0 or port > MAX_TCP_PORT:
        msg = f"--port must be in [0, {MAX_TCP_PORT}], got {port}"
        raise errors.MegakernelConfigError(msg)
    serve_pp = 1 if args.pp is None else args.pp
    model_profile, chip_specification, loaded_measurements = _resolve_serve_targets(
        args
    )
    base_workload = _resolve_serve_base_workload(args)
    return run_workbench_server(
        model=model_profile,
        chip=chip_specification,
        options=WorkbenchServerOptions(
            host=safe_host,
            port=port,
            measurements=loaded_measurements,
            open_browser=not args.no_browser,
            pp=serve_pp,
            base_workload=base_workload,
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the fusion-scope advisor command-line interface.

    Returns:
        Process exit status code.
    """
    argv_list = list(sys.argv[1:] if argv is None else argv)
    if argv_list and argv_list[0] == "calibrate":
        return _run_calibrate_cli(argv_list[1:])
    if argv_list and argv_list[0] == "serve":
        return _run_serve_cli(argv_list[1:])
    if argv_list and argv_list[0] == "estimate":
        argv_list = argv_list[1:]
    parsed_args = build_parser().parse_args(argv_list)
    explicit_flags = _explicit_flags_in_argv(
        argv_list, CLI_KNOWN_FLAGS, CLI_NO_VALUE_FLAGS
    )
    if parsed_args.list_models:
        min_prefix_len = len("--")
        extra_tokens = [
            token
            for token in argv_list
            if not (len(token) > min_prefix_len and "--list-models".startswith(token))
        ]
        if extra_tokens:
            msg = f"--list-models cannot be combined with {' '.join(extra_tokens)}"
            raise errors.MegakernelConfigError(msg)
    return _dispatch(parsed_args, explicit_flags)
