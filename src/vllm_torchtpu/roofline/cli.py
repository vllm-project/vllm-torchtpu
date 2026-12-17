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
"""CLI entrypoint for physics lower bounds, ceiling export, and explain."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from .chips import (
    CHIPS,
    ChipSpec,
    SliceTopology,
    load_chip_spec,
    override_chip_ici_bw,
)
from .constants import (
    BITS_PER_BYTE,
    DEFAULT_HBM_RESERVE_GB,
    DEFAULT_PREFILL_CHUNK,
    EXAMPLE_CONCURRENCIES,
    EXAMPLE_SLO_TIERS,
    EXPERT_DTYPE_BYTES,
    KV_DTYPE_BYTES,
    MIN_DISAGG_INSTANCES,
    NO_FEASIBLE_LAYOUT_WARNING,
    STATE_DTYPE_BYTES,
    UNIT_GIGA,
    UNIT_KILO,
    UNIT_MEGA,
    UNIT_MICRO,
    WEIGHT_DTYPE_BYTES,
)
from .emit import (
    build_solve_payload,
    emit_ceiling_rows,
    format_solve_json,
    slice_per_concurrency,
)
from .families import (
    attach_reference_report,
    candidate_matches_layout,
    parse_layout,
    parse_layout_specs,
    reference_layout_report,
)
from .geometry import (
    ModelGeometry,
    UnsupportedArchitectureError,
    config_has_routed_experts,
    from_hf_config,
)
from .hf_loader import dtypes_from_hf_config, load_hf_config_with_identity
from .modules import (
    Dtypes,
    HfConfigDiff,
    LayoutAxes,
    Parallel,
    StepShape,
    format_layout_label,
    raise_activation_mode,
    required_activation_mode,
)
from .occupancy import ExpertActivationModel, parse_activation_spec
from .partition import balanced_pp_partition
from .report import write_html
from .schema import dataclass_to_dict
from .serving import ServingRequest, plan
from .solver import (
    DISAGG_PAIRS_NOT_EVALUATED_CODE,
    EXAMPLE_SCENARIOS,
    NO_DISAGG_PAIR_FITS_BUDGET_CODE,
    ParetoPoint,
    PoolMeshPlan,
    ScenarioOverrides,
    ServingPlan,
    SolveOptions,
    TrafficScenario,
    build_example_scenario,
    explain_layout_rejection,
    explain_layout_topology_rejection,
    resolve_solve_topologies,
    solve_serving_plan,
)
from .step import FloorOptions, SpecShape, spec_cycle_floor, step_floor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .schema import ReferenceLayoutReport

_DTYPE_BYTES_TOL: float = 1e-12


def _add_model_source(parser: argparse.ArgumentParser) -> None:
    """Add mutually exclusive --config or --model flags plus --hf-overrides."""
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", help="Path to HF config.json")
    group.add_argument("--model", help="HF model ID, directory, or config.json")
    parser.add_argument(
        "--hf-overrides",
        default=None,
        help="JSON dict merged into the loaded HF config before validation.",
    )
    parser.add_argument(
        "--chip-spec",
        default=None,
        help="Path to declarative JSON chip specification overriding --chip.",
    )


def _add_dtype_override_args(parser: argparse.ArgumentParser) -> None:
    """Add optional dtype overrides (default None = derived from HF config)."""
    parser.add_argument(
        "--weight-dtype",
        default=None,
        choices=tuple(sorted(WEIGHT_DTYPE_BYTES)),
        help=(
            "Override dense projection weight dtype (default: from HF config; "
            "narrowing keeps the config activation mode unless --act is passed)."
        ),
    )
    parser.add_argument(
        "--expert-weight-dtype",
        default=None,
        choices=tuple(sorted(EXPERT_DTYPE_BYTES)),
        help=(
            "Override routed MoE expert weight dtype (default: from HF config; "
            "narrowing keeps the config activation mode unless --act is passed)."
        ),
    )
    parser.add_argument(
        "--aux-dtype",
        default=None,
        choices=tuple(sorted(WEIGHT_DTYPE_BYTES)),
        help=(
            "Override router, MTP, and indexer auxiliary weight dtype "
            "(default: from HF config)."
        ),
    )
    parser.add_argument(
        "--kv-dtype",
        default=None,
        choices=tuple(sorted(KV_DTYPE_BYTES)),
        help=(
            "Override KV cache dtype. Under the TPU serving bound default, "
            "FP8-capable chips default unset or wider KV schemes to fp8; pass "
            "bf16 to restore raw HF defaults."
        ),
    )
    parser.add_argument(
        "--state-dtype",
        default=None,
        choices=tuple(sorted(STATE_DTYPE_BYTES)),
        help=(
            "Override recurrent state dtype. Under the TPU serving bound default, "
            "GDN states default to bf16 and KDA states stay fp32; pass fp32 to "
            "restore raw HF defaults."
        ),
    )
    parser.add_argument(
        "--act",
        "--act-dtype",
        dest="act",
        default=None,
        choices=("a4", "a8", "a16", "fp4", "nvfp4", "fp8", "bf16", "bfloat16"),
        help="Override matrix-unit activation precision peak (a4, a8, or a16).",
    )


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    """Add common serving and parallel execution flags to parser."""
    _add_model_source(parser)
    parser.add_argument(
        "--chip",
        default="tpu7x",
        choices=sorted(CHIPS),
        help="Built-in TPU chip hardware preset (default: tpu7x).",
    )
    parser.add_argument(
        "--tp",
        type=int,
        required=True,
        default=None,
        help="Tensor parallelism degree across model heads and MLP slices.",
    )
    parser.add_argument(
        "--context",
        type=int,
        default=0,
        help="Sequence context length in tokens (default: 0).",
    )
    parser.add_argument(
        "--kv-split",
        type=int,
        default=1,
        help="Intra-KV-head context split (DCP) degree (default: 1).",
    )
    parser.add_argument(
        "--kv-merge",
        default="ag_rs",
        choices=("ag_rs", "exchange"),
        help="Collective pattern for merging split KV partitions (default: ag_rs).",
    )
    parser.add_argument(
        "--moe",
        default="tp_slice",
        choices=("tp_slice", "ep"),
        help="MoE sharding strategy: tp_slice or ep (default: tp_slice).",
    )
    parser.add_argument(
        "--moe-dispatch",
        default="allreduce",
        choices=("allreduce", "a2a_push", "ag_ep", "fused_rs"),
        help="MoE collective dispatch implementation (default: allreduce).",
    )
    parser.add_argument(
        "--residual",
        default="replicated",
        choices=("replicated", "sp"),
        help=(
            "Residual stream layout: replicated or sequence-parallel sp "
            "(default: replicated)."
        ),
    )
    parser.add_argument(
        "--ar-algo",
        default="one_shot",
        choices=("one_shot", "two_shot", "ring"),
        help="All-reduce collective lowering algorithm (default: one_shot).",
    )
    _add_dtype_override_args(parser)
    parser.add_argument(
        "--ici-bw-gbytes-per-s",
        "--ici-bw-gbps",
        dest="ici_bw_gbps",
        type=float,
        default=None,
        help="Override per-TensorCore ICI bandwidth in GB/s.",
    )
    parser.add_argument(
        "--collective-latency-us",
        type=float,
        default=None,
        help="Optional per-collective dispatch latency override in microseconds.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output to stdout.",
    )


def _add_scenario_args(parser: argparse.ArgumentParser) -> None:
    """Add traffic scenario, SLO, and instance constraint flags."""
    _add_model_source(parser)
    parser.add_argument(
        "--chip",
        default="tpu7x",
        choices=sorted(CHIPS),
        help="Built-in TPU chip hardware preset (default: tpu7x).",
    )
    parser.add_argument(
        "--example-scenario",
        default=None,
        choices=sorted(EXAMPLE_SCENARIOS),
        help="Named traffic preset providing default ISL, OSL, hit rate, and SLOs.",
    )
    parser.add_argument(
        "--mode",
        default="auto",
        choices=("auto", "mixed", "disagg"),
        help=(
            "Serving evaluation mode: auto evaluates mixed candidates and disagg "
            "pool tables; solve requires --pairs for paired disaggregated rows, "
            "whereas ceiling enables pairs automatically in auto/disagg when "
            "--max-chips is set."
        ),
    )
    parser.add_argument(
        "--max-chips",
        "--num-chips",
        dest="max_chips",
        type=int,
        default=None,
        help=(
            "Total chip budget across all evaluated pool slices or disagg pairs "
            "(--num-chips is an alias)."
        ),
    )
    parser.add_argument(
        "--prefill-topology",
        type=str,
        default=None,
        help="Pin prefill pool slice topology name (e.g., 2x2x1).",
    )
    parser.add_argument(
        "--decode-topology",
        type=str,
        default=None,
        help="Pin decode pool slice topology name (e.g., 2x2x2).",
    )
    parser.add_argument(
        "--pd",
        type=str,
        default=None,
        help=(
            "Pin disaggregated prefill:decode instance ratio as PREFILL:DECODE "
            "(e.g., 1:1)."
        ),
    )
    parser.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help=(
            "Maximum mixed slice instances (1..N; requires --max-chips) or "
            "disagg pair instances (2 <= P+D <= N with --pairs or ceiling; "
            "allowed without --max-chips only in --mode disagg). In --mode "
            "auto without --pairs only mixed pools are evaluated. Unset caps "
            "pair search at the default instance count and emits "
            "PAIR_INSTANCES_CAPPED when --max-chips would allow more."
        ),
    )
    parser.add_argument(
        "--example-slo-tier",
        default="none",
        choices=sorted(EXAMPLE_SLO_TIERS),
        help="SLO tier preset applied on top of --example-scenario (default: none).",
    )
    parser.add_argument(
        "--ttft-slo-ms",
        type=float,
        default=None,
        help="Optional time-to-first-token SLO upper bound in milliseconds.",
    )
    parser.add_argument(
        "--tpot-slo-ms",
        type=float,
        default=None,
        help="Optional time-per-output-token SLO upper bound in milliseconds.",
    )
    parser.add_argument(
        "--isl",
        type=int,
        default=None,
        help="Input sequence length in tokens for custom or preset scenarios.",
    )
    parser.add_argument(
        "--osl",
        type=int,
        default=None,
        help="Output sequence length in tokens for custom or preset scenarios.",
    )
    parser.add_argument(
        "--concurrency",
        default=None,
        help="Comma-separated active concurrency values (default: preset sweep).",
    )
    parser.add_argument(
        "--prefix-hit-rate",
        type=float,
        default=None,
        help="Target prefix cache hit fraction in [0.0, 1.0].",
    )
    parser.add_argument(
        "--accept-len",
        type=float,
        default=None,
        help="Mean accepted tokens per decode step (>= 1.0).",
    )
    parser.add_argument(
        "--think-time-s",
        type=float,
        default=None,
        help=(
            "Optional closed-loop client think pause between turns in seconds (>= 0.0)."
        ),
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=None,
        help=(
            "Mixed-mode prefill chunk token budget (TrafficScenario.prefill_chunk; "
            f"default: {DEFAULT_PREFILL_CHUNK}). Disagg prefill sizes its "
            "pipeline chunks itself, so --mode disagg rejects this flag."
        ),
    )
    _add_dtype_override_args(parser)
    parser.add_argument(
        "--ici-bw-gbytes-per-s",
        "--ici-bw-gbps",
        dest="ici_bw_gbps",
        type=float,
        default=None,
        help="Override per-TensorCore ICI bandwidth in GB/s.",
    )
    parser.add_argument(
        "--dcn-gbit-per-s",
        "--dcn-gbps",
        dest="dcn_gbps",
        type=float,
        default=None,
        help="Override per-chip DCN bandwidth in Gbit/s.",
    )
    parser.add_argument(
        "--kv-offload-gb",
        type=float,
        default=None,
        help="Host DRAM KV cache offloading capacity per instance in GiB.",
    )
    parser.add_argument(
        "--hbm-reserve-gb",
        type=float,
        default=DEFAULT_HBM_RESERVE_GB,
        help=(
            "GB of HBM reserved off-chip/runtime (theoretical bound default: "
            "0.0 GB, using full per-core HBM capacity)."
        ),
    )
    parser.add_argument(
        "--hbm-utilization",
        type=float,
        default=1.0,
        help=(
            "Fraction of per-core HBM capacity available to the solver in "
            "(0.0, 1.0] (default: 1.0, full per-core HBM; mutually exclusive "
            "with --hbm-reserve-gb > 0)."
        ),
    )
    parser.add_argument(
        "--collective-latency-us",
        type=float,
        default=0.0,
        help="Optional per-collective dispatch latency calibration in microseconds.",
    )
    parser.add_argument(
        "--moe-activation",
        default="bernoulli",
        help="MoE expert activation regime: bernoulli, pigeonhole, or hull:<path>.",
    )
    parser.add_argument(
        "--sort-by",
        default="throughput",
        choices=("throughput", "interactivity"),
        help="Primary candidate ranking objective (default: throughput).",
    )
    parser.add_argument(
        "--pairs",
        action="store_true",
        help="Evaluate disaggregated prefill+decode instance pairs in auto/disagg.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help=(
            "Keep at most top-K ranked rows per concurrency (tables, ceiling, "
            "concurrency_top_k) and at most top-K global top_layouts in top_k "
            "(frontier preserves the full Pareto set)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output to stdout.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for physics bounds, ceiling export, and explain."""
    parser = argparse.ArgumentParser(
        prog="python -m vllm_torchtpu.roofline",
        description=(
            "Compute physical lower bounds and uncalibrated serial-phase "
            "layout rankings across TPU parallel configurations."
        ),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    solve_parser = sub.add_parser(
        "solve",
        help=(
            "Prune with physical HBM bounds and order all physically legal "
            "layouts against SLOs."
        ),
        description=(
            "Prune parallel layouts via physical HBM bounds and order all "
            "uncalibrated serial-phase candidates against traffic SLOs under TPU "
            "theoretical serving bounds: full per-core HBM (--hbm-reserve-gb 0.0 "
            "default), unpadded KV cache capacity fit, 1 recurrent state slot "
            "per sequence, and TPU serving-bound cache precision defaults "
            "(FP8 KV on FP8-capable chips and BF16 GDN recurrent state, "
            "overridable via --kv-dtype and --state-dtype; text output prints "
            "explicit # HF config diffs)."
        ),
    )
    _add_scenario_args(solve_parser)
    solve_parser.add_argument(
        "--html",
        type=Path,
        default=None,
        help="Write an offline HTML report to PATH.",
    )
    solve_parser.add_argument(
        "--reference-layout",
        default=None,
        help=(
            "Compare a reference layout (e.g. 'TP8 x EP8' or "
            "'P: PP4 / D: TP8') against solver candidates."
        ),
    )
    solve_parser.add_argument(
        "--no-crossover",
        action="store_true",
        help="Skip the prefix-hit crossover sensitivity sweep.",
    )

    ceiling_parser = sub.add_parser(
        "ceiling",
        help="Export uncalibrated physics candidate ceiling rows from solve.",
        description=(
            "Export uncalibrated serial-phase physics candidate rows along the "
            "estimated throughput-interactivity envelope under TPU theoretical "
            "serving bounds (FP8 KV on FP8-capable chips and BF16 GDN recurrent "
            "state, overridable via --kv-dtype and --state-dtype; HF config "
            "diffs print to stderr)."
        ),
    )
    _add_scenario_args(ceiling_parser)

    plan_parser = sub.add_parser(
        "plan",
        help=(
            "Compute hard physical step floors and uncalibrated serial "
            "decode estimates."
        ),
        description=(
            "Compute per-concurrency hard physical step floors and "
            "uncalibrated serial-phase decode estimates for one parallel layout "
            "under TPU theoretical serving bounds (FP8 KV on FP8-capable chips "
            "and BF16 GDN recurrent state, overridable via --kv-dtype and "
            "--state-dtype; HF config diffs print to stderr)."
        ),
    )
    _add_common_args(plan_parser)
    plan_parser.add_argument(
        "--concurrency",
        default="1,4,16,64",
        help="Comma-separated concurrency sweep values (default: 1,4,16,64).",
    )
    plan_parser.add_argument(
        "--spec-window",
        type=int,
        default=0,
        help="Speculative draft token window size per cycle (default: 0).",
    )
    plan_parser.add_argument(
        "--accept-len",
        type=float,
        default=None,
        help="Mean accepted tokens per cycle (required when --spec-window > 0).",
    )

    explain_parser = sub.add_parser(
        "explain",
        help=(
            "Break down per-module physical HBM, FLOP, and ICI volumes for one step."
        ),
        description=(
            "Report per-module physical HBM, FLOP, and ICI collective "
            "volumes for one decode or speculative cycle step under TPU "
            "theoretical serving bounds (FP8 KV on FP8-capable chips and "
            "BF16 GDN recurrent state, overridable via --kv-dtype and "
            "--state-dtype; HF config diffs print to stderr)."
        ),
    )
    _add_common_args(explain_parser)
    explain_parser.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Active step batch size in sequences (default: 1).",
    )
    explain_parser.add_argument(
        "--rows-per-seq",
        type=int,
        default=1,
        help="Token rows processed per sequence in one step (default: 1).",
    )
    explain_parser.add_argument(
        "--spec-window",
        type=int,
        default=0,
        help="Speculative draft window size for spec_cycle_floor (default: 0).",
    )
    return parser


def _require_positive_finite(name: str, value: float | None) -> None:
    """Raise ValueError when an optional float flag is non-positive or non-finite."""
    if value is not None and (not math.isfinite(value) or value <= 0.0):
        msg = f"{name} must be finite and > 0, got {value}"
        raise ValueError(msg)


def _require_non_negative_finite(name: str, value: float | None) -> None:
    """Raise ValueError when an optional float flag is negative or non-finite."""
    if value is not None and (not math.isfinite(value) or value < 0.0):
        msg = f"{name} must be finite and >= 0, got {value}"
        raise ValueError(msg)


def _require_positive_int(name: str, value: int | None) -> None:
    """Raise ValueError when an optional integer flag is < 1."""
    if value is not None and value < 1:
        msg = f"{name} must be >= 1, got {value}"
        raise ValueError(msg)


def _parse_concurrencies(raw: str) -> tuple[int, ...]:
    """Parse a non-empty comma-separated list of positive unique concurrency ints."""
    values = tuple(dict.fromkeys(int(item) for item in raw.split(",") if item.strip()))
    if not values or any(val < 1 for val in values):
        msg = f"--concurrency must contain positive integers (>= 1), got {raw!r}"
        raise ValueError(msg)
    return values


def _resolve_scenario(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> TrafficScenario:
    """Validate CLI flags and build the target TrafficScenario."""
    _require_positive_finite("--ttft-slo-ms", args.ttft_slo_ms)
    _require_positive_finite("--tpot-slo-ms", args.tpot_slo_ms)
    _require_non_negative_finite("--think-time-s", args.think_time_s)
    _require_positive_int("--max-num-batched-tokens", args.max_num_batched_tokens)
    if args.example_scenario is None and args.example_slo_tier != "none":
        msg = "--example-slo-tier requires --example-scenario"
        raise ValueError(msg)
    concurrencies = (
        _parse_concurrencies(args.concurrency) if args.concurrency is not None else None
    )
    if args.example_scenario is not None:
        return build_example_scenario(
            args.example_scenario,
            slo_tier=args.example_slo_tier,
            overrides=ScenarioOverrides(
                isl=args.isl,
                osl=args.osl,
                concurrencies=concurrencies,
                prefix_hit_rate=args.prefix_hit_rate,
                accept_len=args.accept_len,
                think_time_s=args.think_time_s,
                prefill_chunk=args.max_num_batched_tokens,
                ttft_slo_ms=args.ttft_slo_ms,
                tpot_slo_ms=args.tpot_slo_ms,
                kv_offload_gb=vars(args).get("kv_offload_gb"),
            ),
        )
    if (
        args.isl is None
        or args.osl is None
        or args.prefix_hit_rate is None
        or args.accept_len is None
    ):
        parser.error(
            "Either --example-scenario or all of --isl, --osl, "
            "--prefix-hit-rate, and --accept-len are required."
        )
    return TrafficScenario(
        name="custom",
        isl=args.isl,
        osl=args.osl,
        prefix_hit_rate=args.prefix_hit_rate,
        accept_len=args.accept_len,
        think_time_s=args.think_time_s,
        concurrencies=(
            concurrencies if concurrencies is not None else EXAMPLE_CONCURRENCIES
        ),
        kv_working_set_turns=1.0,
        prefill_chunk=(
            args.max_num_batched_tokens
            if args.max_num_batched_tokens is not None
            else DEFAULT_PREFILL_CHUNK
        ),
        ttft_slo_ms=args.ttft_slo_ms,
        tpot_slo_ms=args.tpot_slo_ms,
        kv_offload_gb=vars(args).get("kv_offload_gb") or 0.0,
    )


def _format_pool_axes(pool: PoolMeshPlan) -> str:
    """Format non-trivial parallelism axes, uneven PP split, and residual mode."""
    axes = format_layout_label(
        LayoutAxes(
            tp=pool.tp,
            dp=pool.dp,
            ep=pool.ep,
            pp=pool.pp,
            pcp=pool.pcp,
            kv_split=pool.kv_split,
        )
    )
    part = pool.pp_layer_partition
    if (
        part is not None
        and len(part) > 1
        and part != balanced_pp_partition(sum(part), len(part))
    ):
        split = "+".join(str(layer_count) for layer_count in part)
        axes = f"{axes} pp[{split}]"
    if pool.residual == "sp":
        return f"{axes} SP"
    return axes


def _write_warnings(warnings: Sequence[str]) -> None:
    """Write formatted warning lines to stderr."""
    for warning in warnings:
        sys.stderr.write(f"WARNING: {warning}\n")


def _format_hf_config_diffs(dtypes: Dtypes) -> str:
    """Format explicit dtype diffs against HF config."""
    diff_parts = "; ".join(
        f"{diff.field}: HF={diff.hf_config} -> effective={diff.effective} "
        f"[{diff.source}]"
        for diff in dtypes.hf_config_diffs
    )
    return f"# HF config diffs: {diff_parts}\n"


def _format_pool_label(point: ParetoPoint) -> str:
    """Format one candidate's pools as instances x topology(axes).

    Args:
        point: Mixed or disagg candidate.

    Returns:
        ``<n>x<topology>(<axes>)P+<n>x<topology>(<axes>)D`` for a pair, else
        ``<n>x<topology>(<axes>)``.
    """
    if point.prefill_pool is not None:
        return (
            f"{point.prefill_pool.instances}x{point.prefill_pool.topology}"
            f"({_format_pool_axes(point.prefill_pool)})P+"
            f"{point.decode_pool.instances}x{point.decode_pool.topology}"
            f"({_format_pool_axes(point.decode_pool)})D"
        )
    return (
        f"{point.decode_pool.instances}x{point.decode_pool.topology}"
        f"({_format_pool_axes(point.decode_pool)})"
    )


def _format_solve_settings(serving_plan: ServingPlan) -> str:
    """Format the HBM setting, active spec_k, and recommended layout lines.

    Args:
        serving_plan: Solved serving plan.

    Returns:
        Two ``#``-prefixed text lines, each ending in a newline.
    """
    spec_text = f", spec_k={serving_plan.spec_k}" if serving_plan.spec_k > 0 else ""
    lines = [
        f"# Settings: hbm_utilization={serving_plan.hbm_utilization:g}, "
        f"hbm_reserve_gb={serving_plan.hbm_reserve_gb:g}{spec_text}\n"
    ]
    recommended = serving_plan.recommended
    if recommended is None:
        if serving_plan.candidates:
            reason = "no candidate met the SLO"
        elif any(
            warning.startswith(DISAGG_PAIRS_NOT_EVALUATED_CODE)
            for warning in serving_plan.warnings
        ):
            reason = "pairs not evaluated; pass --pairs"
        elif any(
            warning.startswith(NO_DISAGG_PAIR_FITS_BUDGET_CODE)
            for warning in serving_plan.warnings
        ):
            reason = "no prefill+decode pair fits the budget"
        else:
            reason = "no feasible candidate"
        lines.append(f"# Recommended: none ({reason})\n")
    else:
        lines.append(
            f"# Recommended: {recommended.mode} c={recommended.concurrency} "
            f"chips={recommended.total_chips} {_format_pool_label(recommended)} "
            f"qps={recommended.request_rate_qps:.3f} "
            f"ttft_ms={recommended.est_ttft_ms:.1f} "
            f"tpot_ms={recommended.est_tpot_ms:.2f}\n"
        )
    return "".join(lines)


def _dispatch_ceiling(
    args: argparse.Namespace,
    serving_plan: ServingPlan,
    *,
    dtypes: Dtypes | None = None,
) -> int:
    """Write uncalibrated candidate ceiling rows as JSON array or JSON lines."""
    ceiling_rows = emit_ceiling_rows(serving_plan, top_k=args.top_k)
    if dtypes is not None and dtypes.hf_config_diffs:
        sys.stderr.write(_format_hf_config_diffs(dtypes))
    if serving_plan.warnings:
        _write_warnings(serving_plan.warnings)
    if not ceiling_rows:
        if not serving_plan.warnings:
            _write_warnings((NO_FEASIBLE_LAYOUT_WARNING,))
        if args.json:
            sys.stdout.write("[]\n")
        return 1
    if args.json:
        sys.stdout.write(json.dumps(ceiling_rows, allow_nan=False) + "\n")
        return 0
    for ceiling_row in ceiling_rows:
        sys.stdout.write(json.dumps(ceiling_row, allow_nan=False) + "\n")
    return 0


def _parse_pd_ratio(
    raw_pd: str | None,
    parser: argparse.ArgumentParser,
) -> tuple[int, int] | None:
    """Parse optional --pd PREFILL:DECODE string into positive integer pair."""
    if raw_pd is None:
        return None
    parts = raw_pd.split(":")
    expected_parts = 2
    if len(parts) != expected_parts:
        parser.error(f"--pd must be PREFILL:DECODE, got {raw_pd!r}")
    try:
        prefill_instances, decode_instances = int(parts[0]), int(parts[1])
    except ValueError:
        parser.error(f"--pd must contain integer counts, got {raw_pd!r}")
    if prefill_instances < 1 or decode_instances < 1:
        parser.error(f"--pd counts must be >= 1, got {raw_pd!r}")
    return (prefill_instances, decode_instances)


def _parse_cli_activation(
    spec: str,
    parser: argparse.ArgumentParser,
    geometry: ModelGeometry,
) -> ExpertActivationModel:
    """Parse --moe-activation CLI spec, reporting usage errors via parser."""
    try:
        return parse_activation_spec(spec, geometry)
    except ValueError as exc:
        parser.error(str(exc))


def _write_solve_text_output(
    serving_plan: ServingPlan,
    dtypes: Dtypes | None = None,
    ref_report: ReferenceLayoutReport | None = None,
    *,
    top_k: int | None = None,
) -> int:
    """Write solve warnings to stderr and formatted table rows to stdout."""
    _write_warnings(serving_plan.warnings)
    if dtypes is not None:
        sys.stdout.write(
            f"# Dtypes: w_dense={dtypes.w_dense_dtype} ({dtypes.w_dense_source}), "
            f"w_expert={dtypes.w_expert_dtype} ({dtypes.w_expert_source}), "
            f"kv={dtypes.kv_dtype} ({dtypes.kv_source}), "
            f"state={dtypes.state_dtype} ({dtypes.state_source}), act={dtypes.act}\n"
        )
        if dtypes.hf_config_diffs:
            sys.stdout.write(_format_hf_config_diffs(dtypes))
    sys.stdout.write(_format_solve_settings(serving_plan))
    if serving_plan.ruled_out_candidates:
        ruled_concs = ",".join(
            str(conc)
            for conc in sorted(
                {pt.concurrency for pt in serving_plan.ruled_out_candidates}
            )
        )
        sys.stdout.write(
            f"# Ruled out by SLO: {len(serving_plan.ruled_out_candidates)} "
            f"candidate(s) (concurrencies: {ruled_concs})\n"
        )
    visible_candidates = slice_per_concurrency(serving_plan.candidates, top_k)
    if visible_candidates:
        sys.stdout.write(
            f"{'mode':<7}  {'c':>5}  {'chips':>5}  {'pareto':>6}  {'pools':<32}  "
            f"{'est_int_tok_s':>13}  {'out_tok_chip':>12}  {'out_tok_slice':>13}  "
            f"{'est_qps':>9}  {'est_ttft_ms':>11}  {'est_tpot_ms':>11}\n"
        )
        for point in visible_candidates:
            pools = _format_pool_label(point)
            mark = "*" if point.is_pareto else ""
            sys.stdout.write(
                f"{point.mode:<7}  {point.concurrency:>5}  {point.total_chips:>5}  "
                f"{mark:>6}  {pools:<32}  {point.est_interactivity_tok_s:>13.2f}  "
                f"{point.output_throughput_per_chip:>12.1f}  "
                f"{point.output_throughput_per_slice:>13.1f}  "
                f"{point.request_rate_qps:>9.3f}  "
                f"{point.est_ttft_ms:>11.1f}  {point.est_tpot_ms:>11.2f}\n"
            )
    has_paired = any(point.prefill_pool is not None for point in visible_candidates)
    pool_rows = len(serving_plan.prefill_pools) + len(serving_plan.decode_pools)
    if pool_rows and has_paired:
        sys.stdout.write(
            f"# {pool_rows} prefill/decode pool rows omitted because pairs are "
            "shown; pass --json for the pool tables.\n"
        )
    if pool_rows and not has_paired:
        if visible_candidates:
            sys.stdout.write("\n")
        sys.stdout.write(
            f"{'role':<8}  {'c':>5}  {'chips':>5}  {'pareto':>6}  {'pool':<28}  "
            f"{'out_tok_chip':>12}  {'out_tok_slice':>13}  {'qps_inst':>9}  "
            f"{'ttft_ms':>10}  {'tpot_ms':>10}\n"
        )
        visible_prefill = slice_per_concurrency(serving_plan.prefill_pools, top_k)
        visible_decode = slice_per_concurrency(serving_plan.decode_pools, top_k)
        for record in (*visible_prefill, *visible_decode):
            mark = "*" if record.is_pareto else ""
            pool_lbl = f"{record.pool.topology}({_format_pool_axes(record.pool)})"
            ttft_text = (
                f"{record.ttft_ms:>10.1f}"
                if record.ttft_ms is not None
                else f"{'-':>10}"
            )
            tpot_text = (
                f"{record.tpot_ms:>10.2f}"
                if record.tpot_ms is not None
                else f"{'-':>10}"
            )
            sys.stdout.write(
                f"{record.role:<8}  {record.concurrency:>5}  "
                f"{record.pool.chips_per_instance:>5}  {mark:>6}  {pool_lbl:<28}  "
                f"{record.output_throughput_per_chip:>12.1f}  "
                f"{record.output_throughput_per_slice:>13.1f}  "
                f"{record.request_rate_per_instance:>9.3f}  "
                f"{ttft_text}  {tpot_text}\n"
            )
    _write_reference_summary(ref_report)
    return 0


def _dispatch_solve(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    config: dict[str, object],
    *,
    model_ref: str | None = None,
) -> int:
    """Execute the solve or ceiling subcommand and write JSON or table output."""
    if args.max_num_batched_tokens is not None and args.mode == "disagg":
        parser.error(
            "--max-num-batched-tokens only bounds mixed-mode chunked prefill; "
            "disagg prefill sizes pipeline chunks automatically."
        )
    scenario = _resolve_scenario(args, parser)
    pd_ratio = _parse_pd_ratio(args.pd, parser)
    has_pins = bool(args.prefill_topology and args.decode_topology and pd_ratio)
    if not (
        args.max_chips is not None
        or has_pins
        or (
            args.mode == "disagg"
            and (args.pairs or args.cmd == "ceiling")
            and args.max_instances is not None
        )
    ):
        parser.error(
            "--max-chips or complete pins (--prefill-topology, "
            "--decode-topology, --pd) is required unless running "
            "--mode disagg --pairs with --max-instances."
        )
    _require_positive_int("--max-chips", args.max_chips)
    _require_positive_int("--max-instances", args.max_instances)
    if args.pairs and args.mode == "mixed":
        parser.error("--pairs needs --mode auto or --mode disagg.")
    include_pairs = bool(args.pairs) or (
        args.cmd == "ceiling" and args.mode in ("auto", "disagg")
    )
    if (
        args.max_instances is not None
        and args.cmd == "solve"
        and args.mode == "disagg"
        and not include_pairs
    ):
        parser.error(
            "--max-instances without --pairs does not apply to disagg pools; "
            "pass --pairs or use --mode mixed."
        )
    if (
        include_pairs
        and args.max_instances is not None
        and args.max_instances < MIN_DISAGG_INSTANCES
    ):
        parser.error(
            f"--max-instances must be >= {MIN_DISAGG_INSTANCES} with pairs "
            "(one prefill and one decode instance)."
        )
    _require_positive_int("--top-k", args.top_k)
    _require_non_negative_finite("--hbm-reserve-gb", args.hbm_reserve_gb)
    chip, custom_topos = _resolve_chip_and_topos(args)
    chip = _apply_chip_overrides(chip, args)
    resolved_dtypes = resolve_dtypes_from_args(args, config, chip=chip)
    if args.cmd == "solve" and args.reference_layout is not None:
        try:
            parse_layout(args.reference_layout)
        except ValueError as err:
            parser.error(f"invalid --reference-layout: {err}")
    geometry = from_hf_config(config, model_ref=model_ref)
    _require_non_negative_finite("--collective-latency-us", args.collective_latency_us)
    activation_model = _parse_cli_activation(args.moe_activation, parser, geometry)
    solve_opts = SolveOptions(
        mode=args.mode,
        max_chips=args.max_chips,
        max_instances=args.max_instances,
        hbm_reserve_gb=args.hbm_reserve_gb,
        collective_latency_s=args.collective_latency_us * UNIT_MICRO,
        activation_model=activation_model,
        topologies=tuple(custom_topos.values()) if custom_topos else None,
        sort_by=args.sort_by,
        include_pairs=include_pairs,
        prefill_topology=args.prefill_topology,
        decode_topology=args.decode_topology,
        pd_ratio=pd_ratio,
        hbm_utilization=args.hbm_utilization,
        compute_crossovers=(False if args.cmd == "ceiling" else not args.no_crossover),
    )
    serving_plan = solve_serving_plan(
        geometry,
        resolved_dtypes,
        chip,
        scenario,
        solve_opts,
    )
    if args.cmd == "ceiling":
        return _dispatch_ceiling(args, serving_plan, dtypes=resolved_dtypes)
    model_source = args.model if args.model is not None else (model_ref or args.config)
    ref_report = _build_reference_report_for_cli(
        args.reference_layout,
        geometry,
        serving_plan,
        (chip, solve_opts),
        top_k=args.top_k,
    )
    payload = (
        build_solve_payload(
            serving_plan,
            chip=chip,
            dtypes=resolved_dtypes,
            model=model_source,
            top_k=args.top_k,
            topologies=custom_topos,
            cli_dcn_gbit_per_s=args.dcn_gbps,
        )
        if (args.html is not None or args.json)
        else None
    )
    if payload is not None and ref_report is not None:
        payload = attach_reference_report(payload, ref_report)
    if args.html is not None and payload is not None:
        write_html(payload, args.html)
    if args.json and payload is not None:
        sys.stdout.write(format_solve_json(payload) + "\n")
        return 0
    return _write_solve_text_output(
        serving_plan,
        dtypes=resolved_dtypes,
        ref_report=ref_report,
        top_k=args.top_k,
    )


def _build_reference_report_for_cli(
    ref_layout: str | None,
    geometry: ModelGeometry,
    serving_plan: ServingPlan,
    chip_and_opts: tuple[ChipSpec, SolveOptions],
    *,
    top_k: int | None = None,
) -> ReferenceLayoutReport | None:
    """Build optional reference-layout diagnostic report for solve CLI."""
    if ref_layout is None:
        return None
    chip, solve_opts = chip_and_opts
    parsed_axes, parsed_topos = parse_layout_specs(ref_layout)
    ref_opts = (
        replace(solve_opts, max_chips=serving_plan.budget)
        if solve_opts.max_chips is None
        and serving_plan.budget > 0
        and serving_plan.budget_source != "max_instances"
        else solve_opts
    )
    topos = resolve_solve_topologies(ref_opts, chip=chip)
    is_found = any(
        candidate_matches_layout(candidate, parsed_axes, parsed_topos)
        for candidate in (
            *serving_plan.candidates,
            *serving_plan.ruled_out_candidates,
        )
    )
    if is_found:
        rejected_by = ""
    else:
        topo_reason = explain_layout_topology_rejection(
            parsed_axes,
            parsed_topos,
            topos,
            ref_opts,
            chip=chip,
        )
        if topo_reason is not None:
            rejected_by = topo_reason
        else:
            ref_solve_opts = (
                replace(
                    ref_opts,
                    decode_topology=(
                        parsed_topos.get("decode") or ref_opts.decode_topology
                    ),
                    prefill_topology=(
                        parsed_topos.get("prefill") or ref_opts.prefill_topology
                    ),
                )
                if parsed_topos
                else ref_opts
            )
            rejected_by = explain_layout_rejection(
                geometry,
                parsed_axes,
                topos,
                ref_solve_opts,
                concurrencies=serving_plan.scenario.concurrencies,
            )
    return reference_layout_report(
        serving_plan,
        ref_layout,
        rejected_by,
        top_k=top_k,
    )


def _write_reference_summary(ref_report: ReferenceLayoutReport | None) -> None:
    """Write reference-layout summary line to stdout in text mode."""
    if ref_report is None:
        return
    if bool(ref_report.get("ruled_out")):
        sys.stdout.write(
            f"reference {ref_report['layout']}: enumerated, ruled out by SLO\n"
        )
        return
    if ref_report["found"]:
        concurrency = ref_report["concurrency"]
        concurrency_part = f"c={concurrency}, " if concurrency is not None else ""
        sys.stdout.write(
            f"reference {ref_report['layout']}: "
            f"{concurrency_part}"
            f"tpot_bound_rank={ref_report['rank_by_tpot_bound']}/"
            f"{ref_report['candidates']}, "
            f"tput_rank={ref_report['rank_by_estimated_throughput']}/"
            f"{ref_report['candidates']}\n"
        )
        return
    sys.stdout.write(
        f"reference {ref_report['layout']}: not found ({ref_report['rejected_by']})\n"
    )


def _apply_chip_overrides(chip: ChipSpec, args: argparse.Namespace) -> ChipSpec:
    """Apply explicit CLI bandwidth overrides to a ChipSpec."""
    if args.ici_bw_gbps is not None:
        chip = override_chip_ici_bw(chip, args.ici_bw_gbps * UNIT_GIGA)
    dcn_gbps = vars(args).get("dcn_gbps")
    if dcn_gbps is not None:
        _require_positive_finite("--dcn-gbit-per-s", dcn_gbps)
        chip = replace(
            chip,
            dcn_bw=(dcn_gbps * UNIT_GIGA) / BITS_PER_BYTE,
            dcn_host_gbit_per_s=dcn_gbps * float(max(1, chip.chips_per_host)),
        )
    return chip


def _resolve_chip_and_topos(
    args: argparse.Namespace,
) -> tuple[ChipSpec, dict[str, SliceTopology] | None]:
    """Resolve (ChipSpec, optional topologies) from --chip-spec or --chip."""
    if args.chip_spec is not None:
        chip, topos = load_chip_spec(args.chip_spec)
        return chip, topos
    return CHIPS[args.chip], None


def _resolve_chip_spec(args: argparse.Namespace) -> ChipSpec:
    """Resolve ChipSpec from --chip-spec JSON path or built-in --chip name."""
    chip, _ = _resolve_chip_and_topos(args)
    return chip


def _parse_hf_overrides(raw: str | None) -> dict[str, object] | None:
    """Parse optional --hf-overrides JSON string into a dict."""
    if raw is None:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        msg = f"--hf-overrides must be a JSON object, got {type(parsed).__name__}"
        raise TypeError(msg)
    return parsed


_DTYPE_LABEL_ALIASES: dict[str, str] = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "fp8_block": "fp8",
    "float8_e4m3fn": "fp8",
    "float8_e5m2": "fp8",
}


def _normalize_dtype_label(label: str) -> str:
    """Normalize HF and CLI dtype labels that name the same storage format."""
    lowered = label.strip().lower()
    return _DTYPE_LABEL_ALIASES.get(lowered, lowered)


def _update_cli_diff_for_role(
    diffs: list[HfConfigDiff],
    field_name: str,
    flag_name: str,
    raw_pair: tuple[float, str],
    eff_pair: tuple[float, str],
) -> bool:
    """Replace any serving-bound diff for field_name; return whether it changed."""
    raw_value_bytes, raw_label = raw_pair
    eff_value_bytes, eff_label = eff_pair
    diffs[:] = [diff for diff in diffs if diff.field != field_name]
    bytes_differ = abs(eff_value_bytes - raw_value_bytes) > _DTYPE_BYTES_TOL
    labels_differ = _normalize_dtype_label(eff_label) != _normalize_dtype_label(
        raw_label
    )
    changed = bytes_differ or labels_differ
    if changed:
        diffs.append(
            HfConfigDiff(
                field=field_name,
                hf_config=raw_label,
                effective=eff_label,
                source="flag",
                reason=f"Explicitly overridden via {flag_name}.",
            )
        )
    return changed


def _split_mtp_roles(dtypes: Dtypes) -> Dtypes:
    """Split a scoped ``w_mtp`` into the per-role MTP fields it covers.

    Args:
        dtypes: Dtypes that may carry one scoped ``w_mtp`` width.

    Returns:
        Dtypes with ``w_mtp`` cleared and each covered role, with its label,
        moved to the matching ``w_mtp_<role>`` field.
    """
    if dtypes.w_mtp is None:
        return dtypes
    width, label, scope = dtypes.w_mtp, dtypes.w_mtp_dtype, dtypes.w_mtp_scope
    covers_dense = scope == "whole"
    covers_ffn_dense = scope in ("whole", "mlp")
    return replace(
        dtypes,
        w_mtp=None,
        w_mtp_dtype=None,
        w_mtp_scope=None,
        w_mtp_expert=dtypes.w_mtp_expert if dtypes.w_mtp_expert is not None else width,
        w_mtp_expert_dtype=dtypes.w_mtp_expert_dtype or label,
        w_mtp_dense=(
            width if covers_dense and dtypes.w_mtp_dense is None else dtypes.w_mtp_dense
        ),
        w_mtp_dense_dtype=(
            label
            if covers_dense and dtypes.w_mtp_dense_dtype is None
            else dtypes.w_mtp_dense_dtype
        ),
        w_mtp_aux=(
            width if covers_dense and dtypes.w_mtp_aux is None else dtypes.w_mtp_aux
        ),
        w_mtp_aux_dtype=(
            label
            if covers_dense and dtypes.w_mtp_aux_dtype is None
            else dtypes.w_mtp_aux_dtype
        ),
        w_mtp_ffn_dense=(
            width
            if covers_ffn_dense and dtypes.w_mtp_ffn_dense is None
            else dtypes.w_mtp_ffn_dense
        ),
        w_mtp_ffn_dense_dtype=(
            label
            if covers_ffn_dense and dtypes.w_mtp_ffn_dense_dtype is None
            else dtypes.w_mtp_ffn_dense_dtype
        ),
    )


def _clear_mtp_role(
    dtypes: Dtypes,
    role: Literal["dense", "expert", "aux"],
    flag_bytes: float,
) -> Dtypes:
    """Let a role flag reprice the MTP roles it covers.

    Dense and aux flags reprice the MTP dense and aux projections outright. An
    MTP MLP part that the checkpoint keeps at a wider format (routed experts,
    or the shared expert under a whole or MLP ignore entry) follows a flag only when
    the flag is at least as wide, so widening the main experts can never make
    the draft experts cheaper.

    Args:
        dtypes: Dtypes after the main-role flag was applied.
        role: Main role the flag set.
        flag_bytes: Width the flag set, in bytes per element.

    Returns:
        Dtypes with ``w_mtp`` split by role and the covered MTP roles cleared.
    """
    dtypes = _split_mtp_roles(dtypes)

    def follows_flag(mtp_width: float | None) -> bool:
        """Return whether an MTP role at ``mtp_width`` follows the flag.

        Args:
            mtp_width: Width the checkpoint keeps the MTP role at, or None.

        Returns:
            True when the role is set and the flag is at least as wide.
        """
        return mtp_width is not None and flag_bytes >= mtp_width - _DTYPE_BYTES_TOL

    if role == "dense":
        dtypes = replace(dtypes, w_mtp_dense=None, w_mtp_dense_dtype=None)
        if follows_flag(dtypes.w_mtp_ffn_dense):
            dtypes = replace(dtypes, w_mtp_ffn_dense=None, w_mtp_ffn_dense_dtype=None)
        return dtypes
    if role == "expert":
        if follows_flag(dtypes.w_mtp_expert):
            dtypes = replace(dtypes, w_mtp_expert=None, w_mtp_expert_dtype=None)
        return dtypes
    return replace(dtypes, w_mtp_aux=None, w_mtp_aux_dtype=None)


def _apply_act_override_or_infer(
    dtypes: Dtypes,
    args: argparse.Namespace,
    *,
    weights_changed: bool,
    has_routed_experts: bool = True,
) -> Dtypes:
    """Apply an explicit --act, or raise the activation mode after weight overrides.

    Args:
        dtypes: Dtypes after weight, expert, and aux overrides.
        args: Parsed CLI arguments.
        weights_changed: Whether a weight or expert flag changed a role format.
        has_routed_experts: Whether the model has routed experts; when it does
            not, the unused expert width does not take part in the rule.

    Returns:
        Dtypes with the explicit activation mode, or with the mode raised to what
        the changed weights require. The config mode is never lowered, and is
        left as is when no dense or expert format changed.
    """
    if args.act is not None:
        if args.act in ("a4", "fp4", "nvfp4"):
            return replace(dtypes, act="a4")
        if args.act in ("a8", "fp8"):
            return replace(dtypes, act="a8")
        return replace(dtypes, act="a16")
    if not weights_changed:
        return dtypes
    expert_bytes = dtypes.w_expert if has_routed_experts else dtypes.w_dense
    return replace(
        dtypes,
        act=raise_activation_mode(
            dtypes.act, required_activation_mode(dtypes.w_dense, expert_bytes)
        ),
    )


def _flag_matches_role_dtype(
    flag_label: str,
    flag_bytes: float,
    role_label: str,
    role_bytes: float,
) -> bool:
    """Return whether a dtype flag matches both format label and byte width.

    Args:
        flag_label: Dtype flag value, for example ``fp8`` or ``bf16``.
        flag_bytes: Byte width for ``flag_label``.
        role_label: Resolved dtype label of the role, for example ``fp8_block``.
        role_bytes: Resolved byte width of the role.

    Returns:
        True when labels normalize identically and byte widths match within
        ``_DTYPE_BYTES_TOL``, so the flag is a no-op.
    """
    return (
        _normalize_dtype_label(flag_label) == _normalize_dtype_label(role_label)
        and abs(flag_bytes - role_bytes) <= _DTYPE_BYTES_TOL
    )


def resolve_dtypes_from_args(
    args: argparse.Namespace,
    config: dict[str, object] | None = None,
    *,
    chip: ChipSpec | None = None,
) -> Dtypes:
    """Apply optional CLI dtype overrides onto HF-derived defaults via replace."""
    dtypes = (
        dtypes_from_hf_config(config, chip=chip) if config is not None else Dtypes()
    )
    raw_dtypes = (
        dtypes_from_hf_config(config, chip=chip, serving_bound=False)
        if config is not None
        else Dtypes()
    )
    diffs = list(dtypes.hf_config_diffs)
    weights_changed = False
    if args.weight_dtype is not None and not _flag_matches_role_dtype(
        args.weight_dtype,
        WEIGHT_DTYPE_BYTES[args.weight_dtype],
        dtypes.w_dense_dtype,
        dtypes.w_dense,
    ):
        weights_changed = True
        w_bytes = WEIGHT_DTYPE_BYTES[args.weight_dtype]
        dtypes = replace(
            dtypes,
            w_dense=w_bytes,
            w_dense_source="flag",
            w_dense_dtype=args.weight_dtype,
            lm_head=w_bytes if "lm_head" in dtypes.tied_to_dense else dtypes.lm_head,
            router=w_bytes if "router" in dtypes.tied_to_dense else dtypes.router,
            conv=w_bytes if "conv" in dtypes.tied_to_dense else dtypes.conv,
        )
        if _update_cli_diff_for_role(
            diffs,
            "w_dense_dtype",
            "--weight-dtype",
            (raw_dtypes.w_dense, raw_dtypes.w_dense_dtype),
            (w_bytes, args.weight_dtype),
        ):
            dtypes = _clear_mtp_role(dtypes, "dense", w_bytes)
    if args.expert_weight_dtype is not None and not _flag_matches_role_dtype(
        args.expert_weight_dtype,
        EXPERT_DTYPE_BYTES[args.expert_weight_dtype],
        dtypes.w_expert_dtype,
        dtypes.w_expert,
    ):
        weights_changed = True
        exp_bytes = EXPERT_DTYPE_BYTES[args.expert_weight_dtype]
        dtypes = replace(
            dtypes,
            w_expert=exp_bytes,
            w_expert_source="flag",
            w_expert_dtype=args.expert_weight_dtype,
        )
        if _update_cli_diff_for_role(
            diffs,
            "w_expert_dtype",
            "--expert-weight-dtype",
            (raw_dtypes.w_expert, raw_dtypes.w_expert_dtype),
            (exp_bytes, args.expert_weight_dtype),
        ):
            dtypes = _clear_mtp_role(dtypes, "expert", exp_bytes)
    if args.aux_dtype is not None and not _flag_matches_role_dtype(
        args.aux_dtype,
        WEIGHT_DTYPE_BYTES[args.aux_dtype],
        dtypes.w_aux_dtype,
        dtypes.w_aux,
    ):
        aux_bytes = WEIGHT_DTYPE_BYTES[args.aux_dtype]
        dtypes = replace(
            dtypes,
            w_aux=aux_bytes,
            w_aux_source="flag",
            w_aux_dtype=args.aux_dtype,
        )
        if _update_cli_diff_for_role(
            diffs,
            "w_aux_dtype",
            "--aux-dtype",
            (raw_dtypes.w_aux, raw_dtypes.w_aux_dtype),
            (aux_bytes, args.aux_dtype),
        ):
            dtypes = _clear_mtp_role(dtypes, "aux", aux_bytes)
    if args.kv_dtype is not None:
        kv_bytes = KV_DTYPE_BYTES[args.kv_dtype]
        dtypes = replace(
            dtypes,
            kv=kv_bytes,
            kv_source="flag",
            kv_dtype=args.kv_dtype,
        )
        _update_cli_diff_for_role(
            diffs,
            "kv_dtype",
            "--kv-dtype",
            (raw_dtypes.kv, raw_dtypes.kv_dtype),
            (kv_bytes, args.kv_dtype),
        )
    if args.state_dtype is not None:
        st_bytes = STATE_DTYPE_BYTES[args.state_dtype]
        st_label = "float32" if args.state_dtype == "fp32" else args.state_dtype
        dtypes = replace(
            dtypes,
            state=st_bytes,
            state_source="flag",
            state_dtype=st_label,
        )
        _update_cli_diff_for_role(
            diffs,
            "state_dtype",
            "--state-dtype",
            (raw_dtypes.state, raw_dtypes.state_dtype),
            (st_bytes, st_label),
        )
    dtypes = _apply_act_override_or_infer(
        dtypes,
        args,
        weights_changed=weights_changed,
        has_routed_experts=config_has_routed_experts(config),
    )
    return replace(dtypes, hf_config_diffs=tuple(diffs))


def _build_common_plan_inputs(
    args: argparse.Namespace,
    config: dict[str, object] | None = None,
    *,
    chip: ChipSpec | None = None,
) -> tuple[Parallel, Dtypes, float]:
    """Build Parallel, Dtypes, and latency override from common CLI flags."""
    _require_non_negative_finite("--collective-latency-us", args.collective_latency_us)
    if args.context < 0:
        msg = f"--context must be >= 0, got {args.context}"
        raise ValueError(msg)
    if args.spec_window < 0:
        msg = f"--spec-window must be >= 0, got {args.spec_window}"
        raise ValueError(msg)
    parallel = Parallel(
        tp=args.tp,
        kv_split=args.kv_split,
        kv_merge=args.kv_merge,
        moe=args.moe,
        moe_dispatch=args.moe_dispatch,
        residual=args.residual,
        ar_algo=args.ar_algo,
    )
    dtypes = resolve_dtypes_from_args(args, config, chip=chip)
    latency_s = (args.collective_latency_us or 0.0) * UNIT_MICRO
    return parallel, dtypes, latency_s


def _dispatch_plan(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    config: dict[str, object],
    *,
    model_ref: str | None = None,
) -> int:
    """Execute the plan subcommand across target concurrencies."""
    if args.spec_window > 0 and args.accept_len is None:
        parser.error("--accept-len is required when --spec-window > 0")
    chip, topologies = _resolve_chip_and_topos(args)
    chip = _apply_chip_overrides(chip, args)
    parallel, dtypes, _ = _build_common_plan_inputs(args, config, chip=chip)
    concurrencies_list = list(_parse_concurrencies(args.concurrency))
    rows = plan(
        geometry=from_hf_config(config, model_ref=model_ref),
        chip=chip,
        parallel=parallel,
        dtypes=dtypes,
        request=ServingRequest(
            context=args.context,
            concurrencies=concurrencies_list,
            spec_window=args.spec_window,
            acceptance_length=args.accept_len,
            collective_latency_us=args.collective_latency_us,
        ),
        topologies=topologies,
    )
    if dtypes.hf_config_diffs:
        sys.stderr.write(_format_hf_config_diffs(dtypes))
    if args.json:
        sys.stdout.write(
            json.dumps([dataclass_to_dict(row_item) for row_item in rows]) + "\n"
        )
        return 0
    header = (
        f"{'c':>4}  {'rows':>6}  {'binding':<7}  "
        f"{'hard_floor_ms':>13}  {'serial_estimate_ms':>18}  "
        f"{'tpot_floor_ms':>13}  {'interactivity_ceil_tok_s':>24}  "
        f"{'output_tput_ceil_per_chip':>25}  {'flag':<7}\n"
    )
    sys.stdout.write(header)
    for row in rows:
        sys.stdout.write(
            f"{row.concurrency:>4}  {row.rows:>6}  {row.binding:<7}  "
            f"{row.hard_floor_ms:>13.3f}  {row.serial_estimate_ms:>18.3f}  "
            f"{row.tpot_floor_ms:>13.3f}  {row.interactivity_ceil_tok_s:>24.1f}  "
            f"{row.output_tput_ceil_per_chip:>25.1f}  {row.flag:<7}\n"
        )
    return 0


def _dispatch_explain(
    args: argparse.Namespace,
    config: dict[str, object],
    *,
    model_ref: str | None = None,
) -> int:
    """Execute the explain subcommand for per-module step breakdowns."""
    _require_positive_int("--batch", args.batch)
    _require_positive_int("--rows-per-seq", args.rows_per_seq)
    geometry = from_hf_config(config, model_ref=model_ref)
    chip = _resolve_chip_spec(args)
    chip = _apply_chip_overrides(chip, args)
    parallel, dtypes, latency_s = _build_common_plan_inputs(args, config, chip=chip)
    opts = FloorOptions(dtypes=dtypes, collective_latency_s=latency_s)
    floor_result = (
        spec_cycle_floor(
            geometry,
            chip,
            parallel,
            SpecShape(batch=args.batch, context=args.context, spec_k=args.spec_window),
            opts,
        )
        if args.spec_window > 0
        else step_floor(
            geometry=geometry,
            chip=chip,
            parallel=parallel,
            shape=StepShape(
                batch=args.batch,
                rows_per_seq=args.rows_per_seq,
                context=args.context,
            ),
            options=opts,
        )
    )
    if dtypes.hf_config_diffs:
        sys.stderr.write(_format_hf_config_diffs(dtypes))
    if args.json:
        payload = [
            {
                **dataclass_to_dict(module_item),
                "ici_bytes": module_item.ici_bytes,
                "n_collectives": module_item.n_collectives,
                "chain_hops": module_item.chain_hops,
            }
            for module_item in floor_result.modules
        ]
        sys.stdout.write(json.dumps(payload) + "\n")
        return 0
    sys.stdout.write(
        f"{'module':<10}  {'hbm_mb':>10}  {'fp8_gflops':>10}  "
        f"{'bf16_gflops':>11}  {'int8_gflops':>11}  {'fp4_gflops':>10}  "
        f"{'int4_gflops':>11}  {'vector_gflops':>13}  "
        f"{'collectives':>11}  {'wire_kb':>10}  {'hops':>6}\n"
    )
    for module in floor_result.modules:
        wire_kb = (
            sum(collective.wire_bytes for collective in module.collectives) / UNIT_KILO
        )
        sys.stdout.write(
            f"{module.name:<10}  {module.hbm_bytes / UNIT_MEGA:>10.2f}  "
            f"{module.fp8_flops / UNIT_GIGA:>10.2f}  "
            f"{module.bf16_flops / UNIT_GIGA:>11.2f}  "
            f"{module.int8_flops / UNIT_GIGA:>11.2f}  "
            f"{module.fp4_flops / UNIT_GIGA:>10.2f}  "
            f"{module.int4_flops / UNIT_GIGA:>11.2f}  "
            f"{module.vector_flops / UNIT_GIGA:>13.2f}  "
            f"{module.n_collectives:>11}  {wire_kb:>10.2f}  {module.chain_hops:>6}\n"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the roofline CLI subcommand."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if args.cmd in ("plan", "explain") and (args.tp is None or args.tp <= 0):
        parser.error(f"--tp must be a positive integer (>= 1), got {args.tp}")
    src = args.model if args.model is not None else args.config
    try:
        overrides = _parse_hf_overrides(args.hf_overrides)
        config, identity = load_hf_config_with_identity(src, hf_overrides=overrides)
        model_ref = identity.hf_repo
        if args.cmd in ("solve", "ceiling"):
            return _dispatch_solve(args, parser, config, model_ref=model_ref)
        if args.cmd == "plan":
            return _dispatch_plan(args, parser, config, model_ref=model_ref)
        return _dispatch_explain(args, config, model_ref=model_ref)
    except (
        UnsupportedArchitectureError,
        FileNotFoundError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
