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
"""CLI entrypoint for physics hardware floors, ordering, inspect, and explain."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from .chips import (
    CHIPS,
    JAX_VERSION,
    ChipSpec,
    SliceTopology,
    chip_catalog,
    get_solver_assumptions,
    load_chip_spec,
    override_chip_ici_bw,
    topologies_for_chip,
)
from .constants import (
    BITS_PER_BYTE,
    DEFAULT_HBM_RESERVE_GB,
    DEFAULT_PREFILL_CHUNK,
    EXAMPLE_CONCURRENCIES,
    EXAMPLE_SLO_TIERS,
    EXPERT_DTYPE_BYTES,
    INSPECT_SCHEMA,
    KV_DTYPE_BYTES,
    MIN_DISAGG_INSTANCES,
    NO_FEASIBLE_LAYOUT_WARNING,
    SLO_VERDICT_RULED_OUT,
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
    top_layout_roles,
    top_layouts,
)
from .families import (
    attach_reference_report,
    candidate_matches_layout,
    candidate_sort_key,
    ordered_candidates_by_concurrency,
    parse_layout,
    parse_layout_specs,
    reference_layout_report,
)
from .geometry import (
    HOST_TABLE_RESIDENCY_MODES,
    UnsupportedArchitectureError,
    _draft_kv_lookup_scopes,
    config_has_routed_experts,
    from_hf_config,
    resolve_draft_kv_dtype,
    resolve_model_identity,
)
from .hf_loader import (
    apply_hf_overrides,
    audit_hf_config,
    dtypes_from_hf_config,
    load_draft_hf_config,
    load_hf_config,
    load_hf_config_with_identity,
)
from .modules import (
    Dtypes,
    HfConfigDiff,
    Parallel,
    StepShape,
    raise_activation_mode,
    required_activation_mode,
)
from .occupancy import (
    ExpertActivationModel,
    _validate_activation_spec_syntax,
    parse_activation_spec,
)
from .partition import balanced_pp_partition
from .report import write_html
from .schema import dataclass_to_dict, effective_slo_verdict, format_parallelism
from .serving import ServingRequest, plan
from .solver import (
    DISAGG_PAIRS_NOT_EVALUATED_CODE,
    EXAMPLE_SCENARIOS,
    NO_DISAGG_PAIR_FITS_BUDGET_CODE,
    ParetoPoint,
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

    from .emit import SolvePayload
    from .geometry import ModelGeometry
    from .schema import PoolMeshPlan, ReferenceLayoutReport

_DTYPE_BYTES_TOL: Final[float] = 1e-12
_EXIT_EMPTY_FRONTIER: Final[int] = 1
EXIT_ERROR: Final[int] = 2
_ASSUMPTIONS_MIN_DESC_WIDTH: Final[int] = 36

__all__ = [
    "EXIT_ERROR",
    "build_parser",
    "main",
    "resolve_dtypes_from_args",
    "validate_cli_geometry_flags",
]


@dataclass(frozen=True, slots=True)
class _CliModelContext:
    """Resolved model source, config, geometry, chip, and topologies."""

    source: str
    config: dict[str, object]
    geometry: ModelGeometry
    chip: ChipSpec
    topologies: dict[str, SliceTopology]
    draft_config_source: str | None = None
    draft_config: dict[str, object] | None = None


@dataclass(frozen=True, slots=True)
class _SolveRenderContext:
    """Chip, dtypes, model label, and topologies for solve output rendering."""

    chip: ChipSpec
    dtypes: Dtypes
    source: str
    topologies: Mapping[str, SliceTopology] | None
    html_ref_report: Mapping[str, object] | None = None


def _parse_hf_overrides(raw: str | None) -> dict[str, object] | None:
    """Parse optional ``--hf-overrides`` JSON object string into a dict."""
    if raw is None:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        msg = f"--hf-overrides must be a JSON object, got {type(parsed).__name__}"
        raise TypeError(msg)
    return parsed


def _add_model_source(parser: argparse.ArgumentParser) -> None:
    """Attach optional ``--config`` / ``--model`` and ``--hf-overrides`` inputs."""
    source_group = parser.add_mutually_exclusive_group(required=False)
    source_group.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to local Hugging Face config.json file (unit: path, scope: model).",
    )
    source_group.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Hugging Face model ID, local directory, or config.json path "
            "(unit: id_or_path, scope: model)."
        ),
    )
    parser.add_argument(
        "--hf-overrides",
        type=str,
        default=None,
        help=(
            "JSON object merged into loaded HF config before validation "
            "(unit: json_obj, scope: model)."
        ),
    )
    parser.add_argument(
        "--draft-config",
        type=str,
        default=None,
        help=(
            "Optional path or Hugging Face ID for a companion draft model config.json "
            "(unit: path, scope: model)."
        ),
    )


def _add_shared_chip_flags(
    parser: argparse.ArgumentParser,
    *,
    is_root: bool,
) -> None:
    """Attach chip selection, interconnect overrides, assumptions, and JSON flags."""
    sup = argparse.SUPPRESS
    parser.add_argument(
        "--chip",
        default="tpu7x" if is_root else sup,
        choices=sorted(CHIPS),
        help="Target TPU chip specification key (unit: enum, scope: chip).",
    )
    parser.add_argument(
        "--chip-spec",
        type=Path,
        default=None if is_root else sup,
        help=(
            "Path to a JSON ChipSpec specification overriding --chip "
            "(unit: path, scope: chip)."
        ),
    )
    parser.add_argument(
        "--ici-bw-gbytes-per-s",
        "--ici-bw-gbps",
        dest="ici_bw_gbps",
        type=float,
        default=None if is_root else sup,
        help=(
            "Override per-core ICI egress bandwidth in gigabytes per second "
            "(unit: GB/s, scope: core)."
        ),
    )
    parser.add_argument(
        "--dcn-gbit-per-s",
        "--dcn-gbps",
        dest="dcn_gbps",
        type=float,
        default=None if is_root else sup,
        help=(
            "Override per-chip DCN bandwidth in gigabits per second "
            "(unit: Gbit/s, scope: chip)."
        ),
    )
    parser.add_argument(
        "--assumptions",
        action="store_true",
        default=False if is_root else sup,
        help=(
            "Print the hardware and solver constants catalog and exit "
            "(unit: flag, scope: chip)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False if is_root else sup,
        help=(
            "Emit machine-readable JSON output to stdout (unit: flag, scope: command)."
        ),
    )
    if is_root:
        parser.add_argument(
            "--max-num-batched-tokens",
            type=int,
            default=None,
            help=(
                "Mixed-mode prefill chunk token budget "
                "(TrafficScenario.prefill_chunk; default: "
                f"{DEFAULT_PREFILL_CHUNK}). Disagg prefill sizes its pipeline "
                "chunks itself, so --mode disagg rejects this flag "
                "(unit: tokens, scope: step)."
            ),
        )
        _add_hbm_and_activation_args(parser, default=None)
        parser.add_argument(
            "--collective-latency-us",
            type=float,
            default=None,
            help=(
                "Optional per-hop ICI calibration latency added only to estimates "
                "(unit: us, scope: hop)."
            ),
        )


def _add_dtype_override_args(
    parser: argparse.ArgumentParser,
    *,
    include_collective_latency: bool = True,
) -> None:
    """Attach optional weight, KV, state, activation, and latency override flags."""
    parser.add_argument(
        "--weight-dtype",
        choices=sorted(WEIGHT_DTYPE_BYTES),
        default=None,
        help=(
            "Dense linear projection weight storage dtype (default: from HF "
            "config; narrowing keeps the config activation mode unless --act "
            "is passed; unit: dtype, scope: core)."
        ),
    )
    parser.add_argument(
        "--expert-weight-dtype",
        choices=sorted(EXPERT_DTYPE_BYTES),
        default=None,
        help=(
            "Routed MoE expert weight storage dtype (default: from HF config; "
            "narrowing keeps the config activation mode unless --act is "
            "passed; unit: dtype, scope: core)."
        ),
    )
    parser.add_argument(
        "--aux-dtype",
        choices=sorted(WEIGHT_DTYPE_BYTES),
        default=None,
        help=(
            "Override auxiliary projection weight dtype (w_aux, e.g., MTP "
            "projection and linear/MLA auxiliary projections, not router, "
            "embedding, or LM-head; unit: dtype, scope: core)."
        ),
    )
    parser.add_argument(
        "--kv-dtype",
        choices=sorted(KV_DTYPE_BYTES),
        default=None,
        help=(
            "Override KV cache dtype. Under the TPU serving bound default, "
            "FP8-capable chips default unset or wider KV schemes to fp8; pass "
            "bf16 to restore raw HF defaults (unit: dtype, scope: core)."
        ),
    )
    parser.add_argument(
        "--draft-kv-dtype",
        choices=sorted(KV_DTYPE_BYTES),
        default=None,
        help=(
            "Override draft model KV cache dtype; defaults to draft config "
            "dtype when declared, else inherits main KV dtype "
            "(unit: dtype, scope: core)."
        ),
    )
    parser.add_argument(
        "--state-dtype",
        choices=sorted(STATE_DTYPE_BYTES),
        default=None,
        help=(
            "Override recurrent state dtype. Under the TPU serving bound default, "
            "GDN states default to bf16 and KDA states stay fp32; pass fp32 to "
            "restore raw HF defaults (unit: dtype, scope: core)."
        ),
    )
    parser.add_argument(
        "--act-dtype",
        "--act",
        dest="act_dtype",
        choices=("a4", "a8", "a16", "fp4", "nvfp4", "fp8", "bf16", "bfloat16"),
        default=None,
        help=(
            "Matmul activation precision mode a4/fp4/nvfp4, a8/fp8, or a16/bf16 "
            "(unit: enum, scope: core)."
        ),
    )
    if include_collective_latency:
        parser.add_argument(
            "--collective-latency-us",
            type=float,
            default=argparse.SUPPRESS,
            help=(
                "Optional per-hop ICI calibration latency added only to estimates "
                "(unit: us, scope: hop)."
            ),
        )


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    """Attach flags shared across the ``plan`` and ``explain`` subcommands."""
    _add_model_source(parser)
    _add_shared_chip_flags(parser, is_root=False)
    parser.add_argument(
        "--tp",
        type=int,
        default=None,
        help=(
            "Tensor parallel rank count across TensorCores (unit: ranks, scope: pool)."
        ),
    )
    parser.add_argument(
        "--context",
        type=int,
        default=0,
        help=(
            "Active KV context length per sequence in tokens "
            "(unit: tokens, scope: request)."
        ),
    )
    parser.add_argument(
        "--kv-split",
        type=int,
        default=1,
        help=(
            "Decode context parallel KV split factor across ranks "
            "(unit: ranks, scope: pool)."
        ),
    )
    parser.add_argument(
        "--kv-merge",
        choices=("ag_rs", "exchange"),
        default="ag_rs",
        help=(
            "Context parallel attention merge collective schedule "
            "(unit: enum, scope: pool)."
        ),
    )
    parser.add_argument(
        "--moe",
        choices=("tp_slice", "ep"),
        default="tp_slice",
        help="Routed MoE weight sharding mode across ranks (unit: enum, scope: pool).",
    )
    parser.add_argument(
        "--moe-dispatch",
        choices=("allreduce", "ag_ep", "a2a_push", "fused_rs"),
        default="allreduce",
        help=(
            "MoE token dispatch and combine collective schedule "
            "(unit: enum, scope: pool)."
        ),
    )
    parser.add_argument(
        "--residual",
        choices=("replicated", "sp"),
        default="replicated",
        help=(
            "Residual stream layout across tensor parallel ranks "
            "(unit: enum, scope: pool)."
        ),
    )
    parser.add_argument(
        "--ar-algo",
        choices=("one_shot", "two_shot", "ring"),
        default="one_shot",
        help="All-reduce collective algorithm on ICI links (unit: enum, scope: link).",
    )
    _add_dtype_override_args(parser)


def _add_scenario_budget_args(parser: argparse.ArgumentParser) -> None:
    """Attach cluster mode, chip/instance budget, SLO, and pin flags."""
    parser.add_argument(
        "--example-scenario",
        choices=sorted(EXAMPLE_SCENARIOS),
        default=None,
        help="Predefined traffic scenario preset name (unit: enum, scope: workload).",
    )
    parser.add_argument(
        "--mode",
        choices=("mixed", "disagg", "auto"),
        default="auto",
        help=(
            "Serving evaluation mode: auto evaluates mixed candidates and disagg "
            "pool tables; solve requires --pairs for paired disaggregated rows, "
            "whereas ceiling enables pairs automatically in auto/disagg "
            "(unit: enum, scope: cluster)."
        ),
    )
    parser.add_argument(
        "--max-chips",
        "--num-chips",
        dest="max_chips",
        type=int,
        default=None,
        help=(
            "Maximum physical TPU chips available across all pools "
            "(unit: chips, scope: cluster)."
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
            "PAIR_INSTANCES_CAPPED when --max-chips would allow more "
            "(unit: instances, scope: cluster)."
        ),
    )
    parser.add_argument(
        "--example-slo-tier",
        choices=sorted(EXAMPLE_SLO_TIERS),
        default="none",
        help="Named TTFT/TPOT latency SLO preset tier (unit: enum, scope: workload).",
    )
    parser.add_argument(
        "--ttft-slo-ms",
        type=float,
        default=None,
        help=(
            "Target maximum Time To First Token SLO in milliseconds "
            "(unit: ms, scope: request)."
        ),
    )
    parser.add_argument(
        "--tpot-slo-ms",
        type=float,
        default=None,
        help=(
            "Target maximum Time Per Output Token SLO in milliseconds "
            "(unit: ms, scope: request)."
        ),
    )
    parser.add_argument(
        "--prefill-topology",
        type=str,
        default=None,
        help="Target prefill pool slice mesh topology (unit: mesh_str, scope: pool).",
    )
    parser.add_argument(
        "--decode-topology",
        type=str,
        default=None,
        help="Target decode pool slice mesh topology (unit: mesh_str, scope: pool).",
    )
    parser.add_argument(
        "--pd",
        type=str,
        default=None,
        help=(
            "Prefill:decode instance ratio (e.g. 1:1, 1:2) "
            "(unit: ratio_str, scope: cluster)."
        ),
    )


def _add_host_table_residency_arg(parser: argparse.ArgumentParser) -> None:
    """Attach host-table weight residency policy flag to a subcommand parser."""
    parser.add_argument(
        "--host-table-residency",
        choices=HOST_TABLE_RESIDENCY_MODES,
        default="auto",
        help=(
            "Host-table weight placement policy: auto, hbm, host, or first "
            "(unit: enum, scope: core)."
        ),
    )


def _add_execution_and_prefill_draft_args(parser: argparse.ArgumentParser) -> None:
    """Attach prefill schedule mode and draft-prefill flags to a parser."""
    parser.add_argument(
        "--execution",
        choices=("full", "ced"),
        default="full",
        help="Prefill execution schedule mode: full or ced (unit: enum, scope: step).",
    )
    parser.add_argument(
        "--prefill-draft",
        action="store_true",
        default=False,
        help=(
            "Include draft prefill cost on the prefill path when a draft model "
            "is configured (unit: flag, scope: step)."
        ),
    )


def _add_scenario_workload_args(parser: argparse.ArgumentParser) -> None:
    """Attach sequence length, prefix caching, offload, and acceptance flags."""
    parser.add_argument(
        "--isl",
        type=int,
        default=None,
        help=(
            "Input sequence length per request in tokens "
            "(unit: tokens, scope: request)."
        ),
    )
    parser.add_argument(
        "--osl",
        type=int,
        default=None,
        help=(
            "Output sequence length per request in tokens "
            "(unit: tokens, scope: request)."
        ),
    )
    parser.add_argument(
        "--concurrency",
        type=str,
        default=None,
        help=(
            "Comma-separated list of concurrent request counts to evaluate "
            "(unit: requests, scope: workload)."
        ),
    )
    parser.add_argument(
        "--prefix-hit-rate",
        type=float,
        default=None,
        help=(
            "Cached prefix token hit ratio in [0.0, 1.0] (unit: ratio, scope: request)."
        ),
    )
    parser.add_argument(
        "--kv-offload-gb",
        type=float,
        default=None,
        help=(
            "Host DRAM KV cache offloading capacity per instance in GiB "
            "(unit: GiB, scope: host)."
        ),
    )
    parser.add_argument(
        "--accept-len",
        type=float,
        default=None,
        help=(
            "Mean accepted tokens per speculative verification step >= 1.0 "
            "(unit: tokens/step, scope: request)."
        ),
    )
    parser.add_argument(
        "--think-time-s",
        type=float,
        default=None,
        help=(
            "Optional client think time between turns in seconds; omit for "
            "open-loop mode (unit: s, scope: request)."
        ),
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=argparse.SUPPRESS,
        help=(
            "Mixed-mode prefill chunk token budget (TrafficScenario.prefill_chunk; "
            f"default: {DEFAULT_PREFILL_CHUNK}). Disagg prefill sizes its "
            "pipeline chunks itself, so --mode disagg rejects this flag "
            "(unit: tokens, scope: step)."
        ),
    )
    _add_execution_and_prefill_draft_args(parser)
    _add_host_table_residency_arg(parser)


def _add_hbm_and_activation_args(
    parser: argparse.ArgumentParser,
    *,
    default: object,
) -> None:
    """Attach shared HBM reserve/utilization and MoE activation CLI flags."""
    parser.add_argument(
        "--hbm-reserve-gb",
        type=float,
        default=default,
        help=(
            "GB of HBM reserved off-chip/runtime (theoretical bound default: "
            "0.0 GB, using full per-core HBM capacity; unit: GB, scope: core)."
        ),
    )
    parser.add_argument(
        "--hbm-utilization",
        type=float,
        default=default,
        help=(
            "Fraction of per-core HBM capacity available to the solver in "
            "(0.0, 1.0] (default: 1.0, full per-core HBM; mutually exclusive "
            "with --hbm-reserve-gb > 0; unit: ratio, scope: core)."
        ),
    )
    parser.add_argument(
        "--moe-activation",
        type=str,
        default=default,
        help=(
            "Routed MoE expert activation envelope mode: pigeonhole, bernoulli, "
            "or hull:<path> (unit: spec, scope: workload)."
        ),
    )


def _add_scenario_override_args(parser: argparse.ArgumentParser) -> None:
    """Attach optional memory reserve, dtype, latency, and MoE activation overrides."""
    _add_hbm_and_activation_args(parser, default=argparse.SUPPRESS)
    _add_dtype_override_args(parser)


def _add_scenario_args(parser: argparse.ArgumentParser) -> None:
    """Attach scenario, budget, offload, and override flags."""
    _add_model_source(parser)
    _add_shared_chip_flags(parser, is_root=False)
    _add_scenario_budget_args(parser)
    _add_scenario_workload_args(parser)
    _add_scenario_override_args(parser)


def _add_solve_ordering_args(target: argparse.ArgumentParser) -> None:
    """Register ordering and disagg-pairing flags shared by solve and ceiling."""
    target.add_argument(
        "--top-k",
        type=int,
        default=None,
        help=(
            "Optional cap on ordered rows in the solve table and JSON top_k, "
            "and per-concurrency cap in per-concurrency, pool, and ceiling "
            "tables; omit to return all (unit: count, scope: command)."
        ),
    )
    target.add_argument(
        "--sort-by",
        choices=("throughput", "interactivity"),
        default="throughput",
        help=(
            "Primary ordering metric within each SLO group: throughput or "
            "interactivity (unit: enum, scope: command)."
        ),
    )
    target.add_argument(
        "--pairs",
        action="store_true",
        default=False,
        help=(
            "Evaluate full disaggregated prefill-decode instance pairs in "
            "addition to per-pool tables (unit: flag, scope: command)."
        ),
    )


def _add_solve_subparsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register solve and ceiling subcommands."""
    solve_parser = subparsers.add_parser(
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
    _add_solve_ordering_args(solve_parser)
    solve_parser.add_argument(
        "--html",
        type=Path,
        default=None,
        help=(
            "Write a self-contained offline HTML report to file path "
            "(unit: path, scope: command)."
        ),
    )
    solve_parser.add_argument(
        "--reference-layout",
        type=str,
        default=None,
        help=(
            "Reference layout to rank against search space "
            "(unit: layout specification, scope: command)."
        ),
    )
    solve_parser.add_argument(
        "--no-crossover",
        action="store_true",
        help="Skip the prefix-hit crossover sensitivity sweep.",
    )

    ceil_parser = subparsers.add_parser(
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
    _add_scenario_args(ceil_parser)
    _add_solve_ordering_args(ceil_parser)


def _add_plan_explain_inspect_subparsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register plan, explain, and inspect subcommands."""
    plan_parser = subparsers.add_parser(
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
    _add_host_table_residency_arg(plan_parser)
    plan_parser.add_argument(
        "--concurrency",
        type=str,
        default="1,4,8,16,32,64",
        help=(
            "Comma-separated decode batch concurrencies to evaluate "
            "(unit: requests, scope: pool)."
        ),
    )
    plan_parser.add_argument(
        "--spec-window",
        type=int,
        default=0,
        help=(
            "Speculative draft token window k per verification step "
            "(unit: tokens, scope: step)."
        ),
    )
    plan_parser.add_argument(
        "--accept-len",
        type=float,
        default=None,
        help=(
            "Mean accepted tokens per verification step when spec-window > 0 "
            "(unit: tokens/step, scope: step)."
        ),
    )

    explain_parser = subparsers.add_parser(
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
    _add_host_table_residency_arg(explain_parser)
    explain_parser.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Active sequence batch size per step (unit: requests, scope: step).",
    )
    explain_parser.add_argument(
        "--rows-per-seq",
        type=int,
        default=1,
        help=(
            "Token rows processed per sequence in the step "
            "(unit: tokens/seq, scope: step)."
        ),
    )
    explain_parser.add_argument(
        "--spec-window",
        type=int,
        default=0,
        help=(
            "Speculative draft token window k per verification step "
            "(unit: tokens, scope: step)."
        ),
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Audit HF config onboarding readiness and parameter counts.",
    )
    _add_model_source(inspect_parser)
    _add_shared_chip_flags(inspect_parser, is_root=False)
    _add_dtype_override_args(inspect_parser, include_collective_latency=False)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for physics floors, ordering, inspect, and explain."""
    parser = argparse.ArgumentParser(
        prog="python -m vllm_torchtpu.roofline",
        description=(
            "Compute physical lower bounds and uncalibrated serial-phase "
            "layout rankings across TPU parallel configurations."
        ),
    )
    parser.set_defaults(
        execution="full",
        host_table_residency="auto",
        prefill_draft=False,
        draft_kv_dtype=None,
        model=None,
        config=None,
    )
    _add_shared_chip_flags(parser, is_root=True)
    subparsers = parser.add_subparsers(dest="cmd", required=False)
    _add_solve_subparsers(subparsers)
    _add_plan_explain_inspect_subparsers(subparsers)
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


def _validate_solver_override_flags(args: argparse.Namespace) -> None:
    """Validate finite, range, and exclusivity bounds on root solver overrides."""
    _require_positive_int("--max-num-batched-tokens", args.max_num_batched_tokens)
    hbm_reserve = args.hbm_reserve_gb
    _require_non_negative_finite("--hbm-reserve-gb", hbm_reserve)
    hbm_util = args.hbm_utilization
    if hbm_util is not None:
        if not math.isfinite(hbm_util) or hbm_util <= 0.0 or hbm_util > 1.0:
            msg = f"--hbm-utilization must be finite and in (0.0, 1.0], got {hbm_util}"
            raise ValueError(msg)
        if hbm_reserve is not None and hbm_reserve > 0.0 and hbm_util < 1.0:
            msg = (
                "--hbm-reserve-gb and --hbm-utilization are mutually exclusive "
                f"(got hbm_reserve_gb={hbm_reserve}, hbm_utilization={hbm_util})"
            )
            raise ValueError(msg)
    _require_non_negative_finite("--collective-latency-us", args.collective_latency_us)
    if args.moe_activation is not None:
        _validate_activation_spec_syntax(str(args.moe_activation))


def _apply_chip_overrides(chip: ChipSpec, args: argparse.Namespace) -> ChipSpec:
    """Apply CLI ICI and DCN interconnect overrides cleanly onto ``chip``."""
    out = chip
    if args.ici_bw_gbps is not None:
        _require_positive_finite("--ici-bw-gbytes-per-s", args.ici_bw_gbps)
        out = override_chip_ici_bw(out, args.ici_bw_gbps * UNIT_GIGA)
    if args.dcn_gbps is not None:
        _require_positive_finite("--dcn-gbit-per-s", args.dcn_gbps)
        out = replace(
            out,
            dcn_bw=(args.dcn_gbps * UNIT_GIGA) / BITS_PER_BYTE,
            dcn_host_gbit_per_s=args.dcn_gbps * float(max(1, out.chips_per_host)),
        )
    return out


def _apply_assumptions_cli_overrides(
    solver_assumptions: list[dict[str, object]],
    args: argparse.Namespace,
    chip: ChipSpec | None = None,
) -> list[dict[str, object]]:
    """Reflect active CLI constraint and calibration overrides in solver assumptions."""
    hbm_reserve = args.hbm_reserve_gb
    hbm_util = args.hbm_utilization
    chunk_tok = args.max_num_batched_tokens
    coll_lat = args.collective_latency_us
    moe_act = args.moe_activation
    override_map: dict[str, object] = {}
    if hbm_util is not None and hbm_util < 1.0 and chip is not None:
        override_map["hbm_reserve_gb"] = (
            float(chip.hbm_bytes) * (1.0 - hbm_util) / UNIT_GIGA
        )
    elif hbm_reserve is not None:
        override_map["hbm_reserve_gb"] = hbm_reserve
    if chunk_tok is not None:
        override_map["prefill_chunk_tokens"] = chunk_tok
    if coll_lat is not None:
        override_map["collective_latency_us"] = coll_lat
    if moe_act is not None:
        override_map["ep_uniform_routing"] = moe_act
    rows: list[dict[str, object]] = []
    seen_util = False
    for row in solver_assumptions:
        updated = dict(row)
        name = str(updated.get("name", ""))
        if name in override_map:
            updated["value"] = override_map[name]
        if name == "hbm_utilization" and hbm_util is not None:
            updated["value"] = hbm_util
            seen_util = True
        rows.append(updated)
    if hbm_util is not None and not seen_util:
        rows.append(
            {
                "name": "hbm_utilization",
                "flag": "--hbm-utilization",
                "kind": "constraint",
                "value": hbm_util,
                "unit": "ratio",
                "description": (
                    "Fraction of per-core HBM capacity available to the solver "
                    "in (0.0, 1.0]."
                ),
                "source": "cli",
            }
        )
    return rows


def _render_assumptions_view(
    chip: ChipSpec,
    *,
    as_json: bool,
    args: argparse.Namespace | None = None,
) -> int:
    """Render the live hardware and solver constants catalog."""
    catalog = chip_catalog(chip)
    solver_assumptions = get_solver_assumptions(chip)
    if args is not None:
        solver_assumptions = _apply_assumptions_cli_overrides(
            solver_assumptions, args, chip
        )
    if as_json:
        payload = {
            "chip": chip.name,
            "jax_version": JAX_VERSION,
            "catalog": catalog,
            "solver_assumptions": solver_assumptions,
        }
        sys.stdout.write(json.dumps(payload, allow_nan=False) + "\n")
        return 0
    cat_rows: list[tuple[str, str, str, str, str, str, str, str]] = []
    for name, entry in catalog.items():
        val = entry["value"]
        val_str = f"{val:.4g}" if isinstance(val, float) else str(val)
        display_str = str(entry.get("display") or f"{val_str} {entry['unit']}")
        cat_rows.append(
            (
                name,
                display_str,
                val_str,
                str(entry["unit"]),
                str(entry["scope"]),
                str(entry["kind"]),
                str(entry.get("description") or ""),
                str(entry["source"]),
            )
        )
    cat_w = [
        max(len(hdr), *(len(row[idx]) for row in cat_rows))
        for idx, hdr in enumerate(
            ("name", "display", "raw_value", "unit", "scope", "kind", "description")
        )
    ]
    cat_w[6] = max(_ASSUMPTIONS_MIN_DESC_WIDTH, cat_w[6])
    sys.stdout.write(
        f"Constants catalog for chip={chip.name} (jax_version={JAX_VERSION}):\n"
    )
    sys.stdout.write(
        f"{'name':<{cat_w[0]}}  {'display':<{cat_w[1]}}  "
        f"{'raw_value':>{cat_w[2]}}  {'unit':<{cat_w[3]}}  "
        f"{'scope':<{cat_w[4]}}  {'kind':<{cat_w[5]}}  "
        f"{'description':<{cat_w[6]}}  source\n"
    )
    for row in cat_rows:
        sys.stdout.write(
            f"{row[0]:<{cat_w[0]}}  {row[1]:<{cat_w[1]}}  "
            f"{row[2]:>{cat_w[2]}}  {row[3]:<{cat_w[3]}}  "
            f"{row[4]:<{cat_w[4]}}  {row[5]:<{cat_w[5]}}  "
            f"{row[6]:<{cat_w[6]}}  {row[7]}\n"
        )
    assump_rows: list[tuple[str, str, str, str, str, str, str]] = []
    for item in solver_assumptions:
        raw_val = item.get("value")
        val_txt = f"{raw_val:.4g}" if isinstance(raw_val, float) else str(raw_val)
        assump_rows.append(
            (
                str(item.get("name", "")),
                str(item.get("flag", "")),
                str(item.get("kind", "")),
                val_txt,
                str(item.get("unit", "")),
                str(item.get("source", "")),
                str(item.get("description", "")),
            )
        )
    assump_w = [
        max(len(hdr), *(len(row[idx]) for row in assump_rows))
        for idx, hdr in enumerate(("name", "flag", "kind", "value", "unit", "source"))
    ]
    sys.stdout.write("\nSolver assumptions:\n")
    sys.stdout.write(
        f"{'name':<{assump_w[0]}}  {'flag':<{assump_w[1]}}  "
        f"{'kind':<{assump_w[2]}}  {'value':<{assump_w[3]}}  "
        f"{'unit':<{assump_w[4]}}  {'source':<{assump_w[5]}}  description\n"
    )
    for row in assump_rows:
        sys.stdout.write(
            f"{row[0]:<{assump_w[0]}}  {row[1]:<{assump_w[1]}}  "
            f"{row[2]:<{assump_w[2]}}  {row[3]:<{assump_w[3]}}  "
            f"{row[4]:<{assump_w[4]}}  {row[5]:<{assump_w[5]}}  {row[6]}\n"
        )
    return 0


def _parse_concurrencies(raw_conc: str | None) -> tuple[int, ...] | None:
    """Parse a non-empty comma-separated list of positive unique concurrency ints."""
    if raw_conc is None:
        return None
    concs = tuple(
        dict.fromkeys(int(item) for item in raw_conc.split(",") if item.strip())
    )
    if not concs or any(val < 1 for val in concs):
        msg = f"--concurrency must contain positive integers (>= 1), got {raw_conc!r}"
        raise ValueError(msg)
    return concs


def _build_cli_scenario(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> TrafficScenario:
    """Build TrafficScenario directly from CLI flags or named scenario preset."""
    _require_positive_finite("--ttft-slo-ms", args.ttft_slo_ms)
    _require_positive_finite("--tpot-slo-ms", args.tpot_slo_ms)
    _require_non_negative_finite("--think-time-s", args.think_time_s)
    _require_positive_int("--max-num-batched-tokens", args.max_num_batched_tokens)
    if args.example_scenario is None and args.example_slo_tier != "none":
        msg = "--example-slo-tier requires --example-scenario"
        raise ValueError(msg)
    concs = _parse_concurrencies(args.concurrency)
    if args.example_scenario is not None:
        return build_example_scenario(
            args.example_scenario,
            slo_tier=args.example_slo_tier,
            overrides=ScenarioOverrides(
                isl=args.isl,
                osl=args.osl,
                concurrencies=concs,
                prefix_hit_rate=args.prefix_hit_rate,
                accept_len=args.accept_len,
                think_time_s=args.think_time_s,
                prefill_chunk=args.max_num_batched_tokens,
                ttft_slo_ms=args.ttft_slo_ms,
                tpot_slo_ms=args.tpot_slo_ms,
                kv_offload_gb=args.kv_offload_gb,
                execution=args.execution,
                host_table_residency=args.host_table_residency,
                prefill_draft=bool(args.prefill_draft),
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
        concurrencies=concs if concs is not None else EXAMPLE_CONCURRENCIES,
        kv_working_set_turns=1.0,
        prefill_chunk=(
            args.max_num_batched_tokens
            if args.max_num_batched_tokens is not None
            else DEFAULT_PREFILL_CHUNK
        ),
        ttft_slo_ms=args.ttft_slo_ms,
        tpot_slo_ms=args.tpot_slo_ms,
        kv_offload_gb=args.kv_offload_gb if args.kv_offload_gb is not None else 0.0,
        execution=args.execution,
        host_table_residency=args.host_table_residency,
        prefill_draft=bool(args.prefill_draft),
    )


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


def _render_ceiling_cmd(
    args: argparse.Namespace,
    serving_plan: ServingPlan,
    *,
    dtypes: Dtypes,
) -> int:
    """Write uncalibrated candidate ceiling rows as JSON array or JSON lines."""
    ceiling_rows = emit_ceiling_rows(serving_plan, top_k=args.top_k)
    if dtypes.hf_config_diffs:
        sys.stderr.write(_format_hf_config_diffs(dtypes))
    _write_warnings(serving_plan.warnings)
    if not ceiling_rows:
        if not serving_plan.warnings:
            _write_warnings((NO_FEASIBLE_LAYOUT_WARNING,))
        if args.json:
            sys.stdout.write("[]\n")
        return _EXIT_EMPTY_FRONTIER
    if args.json:
        sys.stdout.write(json.dumps(ceiling_rows, allow_nan=False) + "\n")
        return 0
    for row in ceiling_rows:
        sys.stdout.write(json.dumps(row, allow_nan=False) + "\n")
    return 0


def _format_pool_label(pool: PoolMeshPlan) -> str:
    """Format one pool's instance count, topology, parallelism, PP split, and SP."""
    prefix = f"{pool.instances}x " if pool.instances > 1 else ""
    axes = format_parallelism(dataclass_to_dict(pool))
    part = pool.pp_layer_partition
    if (
        part is not None
        and len(part) > 1
        and part != balanced_pp_partition(sum(part), len(part))
    ):
        split = "+".join(str(layer_count) for layer_count in part)
        axes = f"{axes} pp[{split}]"
    if pool.residual == "sp":
        axes = f"{axes} SP"
    return f"{prefix}{pool.topology} {axes}"


def _format_point_pools_label(point: ParetoPoint) -> str:
    """Format prefill/decode pool label pair for one ParetoPoint."""
    if point.prefill_pool is not None:
        return (
            f"P {_format_pool_label(point.prefill_pool)} + "
            f"D {_format_pool_label(point.decode_pool)}"
        )
    return _format_pool_label(point.decode_pool)


def _format_solve_settings(serving_plan: ServingPlan) -> str:
    """Format HBM settings, active spec_k, and recommended layout lines."""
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
            f"chips={recommended.total_chips} "
            f"{_format_point_pools_label(recommended)} "
            f"qps={recommended.request_rate_qps:.3f} "
            f"ttft_ms={recommended.est_ttft_ms:.1f} "
            f"tpot_ms={recommended.est_tpot_ms:.2f}\n"
        )
    return "".join(lines)


def _find_reference_candidate(
    serving_plan: ServingPlan,
    ref_report: Mapping[str, object] | None,
    selected_points: Sequence[ParetoPoint],
    parsed_ref: Mapping[str, Mapping[str, int]] | None,
) -> tuple[ParetoPoint | None, str]:
    """Return reference candidate outside top-k and its pool label when found."""
    if (
        ref_report is None
        or not bool(ref_report.get("found"))
        or bool(ref_report.get("ruled_out"))
    ):
        return (None, "")
    ref_concurrency = ref_report.get("concurrency")
    raw_layout = str(ref_report.get("layout", "")).strip()
    if raw_layout:
        layout_map, layout_topos = parse_layout_specs(raw_layout)
    elif parsed_ref is not None:
        layout_map, layout_topos = parsed_ref, None
    else:
        return (None, "")
    matching = [
        cand
        for cand in serving_plan.candidates
        if cand.concurrency == ref_concurrency
        and candidate_matches_layout(cand, layout_map, layout_topos)
    ]
    if not matching:
        return (None, "")
    candidate = min(
        matching,
        key=lambda cand: candidate_sort_key(cand, serving_plan.sort_by),
    )
    selected_ids = {id(point) for point in selected_points}
    if id(candidate) in selected_ids:
        return (None, "")
    return (candidate, _format_point_pools_label(candidate))


def _render_solve_ascii_table(
    serving_plan: ServingPlan,
    top_k: int | None,
    ref_report: Mapping[str, object] | None,
    parsed_ref: Mapping[str, Mapping[str, int]] | None,
) -> None:
    """Write ordered candidate layouts as an aligned terminal table."""
    all_points = top_layouts(serving_plan, top_k=None)
    annotated_all = top_layout_roles(
        all_points, serving_plan.frontier, sort_by=serving_plan.sort_by
    )
    annotated = annotated_all[:top_k] if top_k is not None else annotated_all
    selected_points = [point for point, _, _ in annotated]
    pool_labels = [_format_point_pools_label(point) for point, _, _ in annotated]
    reference_candidate, reference_pools_label = _find_reference_candidate(
        serving_plan,
        ref_report,
        selected_points,
        parsed_ref,
    )
    all_labels = pool_labels + (
        [reference_pools_label] if reference_pools_label else []
    )
    if not annotated and reference_candidate is None:
        return
    role_labels = [role for _point, role, _margin in annotated] + (
        ["reference"] if reference_candidate is not None else []
    )
    role_col_width = max(len("role"), *(len(lbl) for lbl in role_labels))
    pool_col_width = max([len("pools"), *(len(label) for label in all_labels)])
    sys.stdout.write(
        f"{'rank':>4}  {'role':<{role_col_width}}  {'mode':<7}  "
        f"{'concurrency':>11}  {'chips':>5}  {'pools':<{pool_col_width}}  "
        f"{'est_int_tok_s':>13}  {'out_tok_chip':>12}  "
        f"{'out_tok_slice':>13}  {'est_qps':>9}  "
        f"{'bound_tpot_ms':>13}  {'est_ttft_ms':>11}  {'est_tpot_ms':>11}\n",
    )
    for rank, ((point, role, _margin), pools) in enumerate(
        zip(annotated, pool_labels, strict=True), 1
    ):
        sys.stdout.write(
            f"{rank:>4}  {role:<{role_col_width}}  {point.mode:<7}  "
            f"{point.concurrency:>11}  {point.total_chips:>5}  "
            f"{pools:<{pool_col_width}}  "
            f"{point.est_interactivity_tok_s:>13.2f}  "
            f"{point.output_throughput_per_chip:>12.1f}  "
            f"{point.output_throughput_per_slice:>13.1f}  "
            f"{point.request_rate_qps:>9.3f}  "
            f"{point.bound_tpot_ms:>13.2f}  "
            f"{point.est_ttft_ms:>11.1f}  {point.est_tpot_ms:>11.2f}\n",
        )
    if reference_candidate is not None:
        sys.stdout.write(
            f"{'-':>4}  {'reference':<{role_col_width}}  "
            f"{reference_candidate.mode:<7}  "
            f"{reference_candidate.concurrency:>11}  "
            f"{reference_candidate.total_chips:>5}  "
            f"{reference_pools_label:<{pool_col_width}}  "
            f"{reference_candidate.est_interactivity_tok_s:>13.2f}  "
            f"{reference_candidate.output_throughput_per_chip:>12.1f}  "
            f"{reference_candidate.output_throughput_per_slice:>13.1f}  "
            f"{reference_candidate.request_rate_qps:>9.3f}  "
            f"{reference_candidate.bound_tpot_ms:>13.2f}  "
            f"{reference_candidate.est_ttft_ms:>11.1f}  "
            f"{reference_candidate.est_tpot_ms:>11.2f}\n",
        )


def _write_reference_summary(ref_report: Mapping[str, object] | None) -> None:
    """Write reference-layout diagnostic summary line in text mode."""
    if ref_report is None:
        return
    if bool(ref_report.get("ruled_out")):
        sys.stdout.write(
            f"reference {ref_report['layout']}: "
            f"enumerated, ruled out by SLO ({ref_report['rejected_by']})\n"
        )
    elif bool(ref_report.get("found")):
        concurrency = ref_report.get("concurrency")
        concurrency_part = f"c={concurrency}, " if concurrency is not None else ""
        sys.stdout.write(
            f"reference {ref_report['layout']}: "
            f"{concurrency_part}"
            f"tpot_bound_rank={ref_report['rank_by_tpot_bound']}/"
            f"{ref_report['candidates']}, "
            f"tput_rank={ref_report['rank_by_estimated_throughput']}/"
            f"{ref_report['candidates']}\n"
        )
    else:
        sys.stdout.write(
            f"reference {ref_report['layout']}: "
            f"not found ({ref_report['rejected_by']})\n"
        )


def _render_pool_records_table(
    serving_plan: ServingPlan,
    top_k: int | None,
) -> None:
    """Write per-pool prefill and decode floor records when pairs are omitted."""
    visible_prefill = slice_per_concurrency(serving_plan.prefill_pools, top_k)
    visible_decode = slice_per_concurrency(serving_plan.decode_pools, top_k)
    rows: list[tuple[str, str, str, str, str, str, str, str, str, str]] = []
    for record in (*visible_prefill, *visible_decode):
        mark = "*" if record.is_pareto else ""
        pool_lbl = _format_pool_label(record.pool)
        ttft_s = f"{record.ttft_ms:.1f}" if record.ttft_ms is not None else "-"
        tpot_s = f"{record.tpot_ms:.2f}" if record.tpot_ms is not None else "-"
        rows.append(
            (
                record.role,
                str(record.concurrency),
                str(record.pool.chips_per_instance),
                mark,
                pool_lbl,
                f"{record.output_throughput_per_chip:.1f}",
                f"{record.output_throughput_per_slice:.1f}",
                f"{record.request_rate_per_instance:.3f}",
                ttft_s,
                tpot_s,
            )
        )
    headers = (
        "role",
        "concurrency",
        "chips",
        "pareto",
        "pool",
        "out_tok_chip",
        "out_tok_slice",
        "qps_inst",
        "ttft_ms",
        "tpot_ms",
    )
    widths = [
        max(len(hdr), *(len(row[idx]) for row in rows)) if rows else len(hdr)
        for idx, hdr in enumerate(headers)
    ]
    sys.stdout.write(
        f"{'role':<{widths[0]}}  {'concurrency':>{widths[1]}}  "
        f"{'chips':>{widths[2]}}  {'pareto':>{widths[3]}}  "
        f"{'pool':<{widths[4]}}  {'out_tok_chip':>{widths[5]}}  "
        f"{'out_tok_slice':>{widths[6]}}  {'qps_inst':>{widths[7]}}  "
        f"{'ttft_ms':>{widths[8]}}  {'tpot_ms':>{widths[9]}}\n"
    )
    for row in rows:
        sys.stdout.write(
            f"{row[0]:<{widths[0]}}  {row[1]:>{widths[1]}}  "
            f"{row[2]:>{widths[2]}}  {row[3]:>{widths[3]}}  "
            f"{row[4]:<{widths[4]}}  {row[5]:>{widths[5]}}  "
            f"{row[6]:>{widths[6]}}  {row[7]:>{widths[7]}}  "
            f"{row[8]:>{widths[8]}}  {row[9]:>{widths[9]}}\n"
        )


def _render_concurrency_ordered_lines(
    serving_plan: ServingPlan,
    top_k: int | None,
) -> None:
    """Write one-rank-per-line ordered candidate summaries per concurrency."""
    ordered = ordered_candidates_by_concurrency(serving_plan, top_k=top_k)
    if not ordered:
        return
    sys.stdout.write("# Ordered Candidates by Concurrency\n")
    for concurrency, points in ordered.items():
        sys.stdout.write(f"# c={concurrency}:\n")
        for rank, point in enumerate(points, 1):
            label = _format_point_pools_label(point)
            ruled_tag = (
                " | [ruled_out]"
                if effective_slo_verdict(point) == SLO_VERDICT_RULED_OUT
                else ""
            )
            sys.stdout.write(
                f"#   #{rank} {label} | bound_tpot_ms={point.bound_tpot_ms:.2f} "
                f"| interactivity={point.est_interactivity_tok_s:.1f} tok/s "
                f"| out_tok_chip={point.output_throughput_per_chip:.1f} tok/s/chip "
                f"| min_decode_seqs={point.min_decode_seqs:.1f}{ruled_tag}\n"
            )


def _build_solve_payload_for_cli(
    args: argparse.Namespace,
    serving_plan: ServingPlan,
    render_ctx: _SolveRenderContext,
    ref_report: Mapping[str, object] | None,
    *,
    untruncated: bool = False,
) -> SolvePayload | None:
    """Build solve payload for HTML or JSON emission when requested."""
    if args.html is None and not args.json:
        return None
    eff_top_k = None if untruncated else args.top_k
    payload = build_solve_payload(
        serving_plan,
        chip=render_ctx.chip,
        dtypes=render_ctx.dtypes,
        model=render_ctx.source,
        top_k=eff_top_k,
        topologies=render_ctx.topologies,
        cli_dcn_gbit_per_s=args.dcn_gbps,
    )
    if ref_report is not None:
        return attach_reference_report(payload, ref_report)
    return payload


def _format_dtypes_preamble(dtypes: Dtypes) -> str:
    """Format the ``# Dtypes:`` summary line for solve and inspect text output."""
    draft_suffix = ""
    if dtypes.draft_kv_dtype:
        draft_b = KV_DTYPE_BYTES[dtypes.draft_kv_dtype]
        draft_suffix = (
            f", draft_kv={dtypes.draft_kv_dtype} "
            f"({draft_b:.6g}B, {dtypes.draft_kv_source})"
        )
    return (
        f"# Dtypes: dense={dtypes.w_dense_dtype} ({dtypes.w_dense:.6g}B, "
        f"{dtypes.w_dense_source}), expert={dtypes.w_expert_dtype} "
        f"({dtypes.w_expert:.6g}B, {dtypes.w_expert_source}), "
        f"kv={dtypes.kv_dtype} ({dtypes.kv:.6g}B, {dtypes.kv_source})"
        f"{draft_suffix}, "
        f"state={dtypes.state_dtype} ({dtypes.state:.6g}B, {dtypes.state_source}), "
        f"act={dtypes.act}\n"
    )


def _write_solve_text_preamble(
    serving_plan: ServingPlan,
    dtypes: Dtypes,
) -> None:
    """Write active dtypes, HF config diffs, and ruled-out SLO summary lines."""
    sys.stdout.write(_format_dtypes_preamble(dtypes))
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


def _render_solve_output(
    args: argparse.Namespace,
    serving_plan: ServingPlan,
    render_ctx: _SolveRenderContext,
    ref_report: Mapping[str, object] | None,
    parsed_ref: Mapping[str, Mapping[str, int]] | None,
) -> int:
    """Render solve subcommand HTML, JSON, or text table and return exit code."""
    payload = (
        _build_solve_payload_for_cli(args, serving_plan, render_ctx, ref_report)
        if args.json
        else None
    )
    if args.html is not None:
        html_ref = (
            render_ctx.html_ref_report
            if render_ctx.html_ref_report is not None
            else ref_report
        )
        html_payload = (
            payload
            if args.top_k is None and payload is not None
            else _build_solve_payload_for_cli(
                args,
                serving_plan,
                render_ctx,
                html_ref,
                untruncated=True,
            )
        )
        if html_payload is not None:
            write_html(html_payload, args.html)
    _write_warnings(serving_plan.warnings)
    exit_code = (
        _EXIT_EMPTY_FRONTIER
        if not serving_plan.candidates
        and not serving_plan.prefill_pools
        and not serving_plan.decode_pools
        else 0
    )
    if args.json and payload is not None:
        sys.stdout.write(format_solve_json(payload) + "\n")
        return exit_code
    _write_solve_text_preamble(serving_plan, render_ctx.dtypes)
    if serving_plan.candidates:
        _render_solve_ascii_table(
            serving_plan,
            args.top_k,
            ref_report,
            parsed_ref,
        )
        _write_reference_summary(ref_report)
        _render_concurrency_ordered_lines(serving_plan, args.top_k)
        has_paired = any(
            point.prefill_pool is not None for point in serving_plan.candidates
        )
        pool_rows = len(serving_plan.prefill_pools) + len(serving_plan.decode_pools)
        if pool_rows and has_paired:
            sys.stdout.write(
                f"# {pool_rows} prefill/decode pool rows omitted because pairs are "
                "shown; pass --json for the pool tables.\n"
            )
        elif pool_rows:
            _render_pool_records_table(serving_plan, args.top_k)
    else:
        if serving_plan.prefill_pools or serving_plan.decode_pools:
            _render_pool_records_table(serving_plan, args.top_k)
        _write_reference_summary(ref_report)
    sys.stdout.write(
        "# Note: bound_* columns are hard physical lower bounds; "
        "est_* columns are model estimates.\n",
    )
    return exit_code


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
    """Apply explicit --act-dtype or raise activation mode after weight changes.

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
    act_override = args.act_dtype
    if act_override is not None:
        if act_override in ("a4", "fp4", "nvfp4"):
            return replace(dtypes, act="a4")
        if act_override in ("a8", "fp8"):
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
    geometry: ModelGeometry | None = None,
    draft_config: Mapping[str, object] | None = None,
) -> Dtypes:
    """Apply optional CLI dtype overrides onto HF-derived defaults via replace."""
    dtypes = (
        dtypes_from_hf_config(config, chip=chip, draft_config=draft_config)
        if config is not None
        else Dtypes()
    )
    raw_dtypes = (
        dtypes_from_hf_config(
            config, chip=chip, serving_bound=False, draft_config=draft_config
        )
        if config is not None
        else Dtypes()
    )
    diffs = list(dtypes.hf_config_diffs)
    weights_changed = False
    if args.weight_dtype is not None:
        weight_dtype = str(args.weight_dtype)
        w_bytes = WEIGHT_DTYPE_BYTES[weight_dtype]
        if not _flag_matches_role_dtype(
            weight_dtype, w_bytes, dtypes.w_dense_dtype, dtypes.w_dense
        ):
            weights_changed = True
            dtypes = replace(
                dtypes,
                w_dense=w_bytes,
                w_dense_dtype=weight_dtype,
                w_dense_source="flag",
                lm_head=w_bytes
                if "lm_head" in dtypes.tied_to_dense
                else dtypes.lm_head,
                router=w_bytes if "router" in dtypes.tied_to_dense else dtypes.router,
                conv=w_bytes if "conv" in dtypes.tied_to_dense else dtypes.conv,
            )
            if _update_cli_diff_for_role(
                diffs,
                "w_dense_dtype",
                "--weight-dtype",
                (raw_dtypes.w_dense, raw_dtypes.w_dense_dtype),
                (w_bytes, weight_dtype),
            ):
                dtypes = _clear_mtp_role(dtypes, "dense", w_bytes)
        elif dtypes.w_mtp_dense_dtype is not None and not _flag_matches_role_dtype(
            weight_dtype,
            w_bytes,
            dtypes.w_mtp_dense_dtype,
            dtypes.w_mtp_dense if dtypes.w_mtp_dense is not None else dtypes.w_dense,
        ):
            raw_mtp_b = (
                raw_dtypes.w_mtp_dense
                if raw_dtypes.w_mtp_dense is not None
                else (
                    dtypes.w_mtp_dense
                    if dtypes.w_mtp_dense is not None
                    else dtypes.w_dense
                )
            )
            raw_mtp_lbl = raw_dtypes.w_mtp_dense_dtype or dtypes.w_mtp_dense_dtype
            _update_cli_diff_for_role(
                diffs,
                "w_mtp_dense_dtype",
                "--weight-dtype",
                (raw_mtp_b, raw_mtp_lbl),
                (w_bytes, weight_dtype),
            )
            dtypes = replace(
                _clear_mtp_role(dtypes, "dense", w_bytes), w_dense_source="flag"
            )
    if args.expert_weight_dtype is not None:
        expert_dtype = str(args.expert_weight_dtype)
        exp_bytes = EXPERT_DTYPE_BYTES[expert_dtype]
        if not _flag_matches_role_dtype(
            expert_dtype, exp_bytes, dtypes.w_expert_dtype, dtypes.w_expert
        ):
            weights_changed = True
            dtypes = replace(
                dtypes,
                w_expert=exp_bytes,
                w_expert_dtype=expert_dtype,
                w_expert_source="flag",
            )
            if _update_cli_diff_for_role(
                diffs,
                "w_expert_dtype",
                "--expert-weight-dtype",
                (raw_dtypes.w_expert, raw_dtypes.w_expert_dtype),
                (exp_bytes, expert_dtype),
            ):
                dtypes = _clear_mtp_role(dtypes, "expert", exp_bytes)
        elif dtypes.w_mtp_expert_dtype is not None and not _flag_matches_role_dtype(
            expert_dtype,
            exp_bytes,
            dtypes.w_mtp_expert_dtype,
            dtypes.w_mtp_expert if dtypes.w_mtp_expert is not None else dtypes.w_expert,
        ):
            updated = _clear_mtp_role(dtypes, "expert", exp_bytes)
            if updated.w_mtp_expert_dtype is None:
                raw_mtp_b = (
                    raw_dtypes.w_mtp_expert
                    if raw_dtypes.w_mtp_expert is not None
                    else (
                        dtypes.w_mtp_expert
                        if dtypes.w_mtp_expert is not None
                        else dtypes.w_expert
                    )
                )
                raw_mtp_lbl = raw_dtypes.w_mtp_expert_dtype or dtypes.w_mtp_expert_dtype
                _update_cli_diff_for_role(
                    diffs,
                    "w_mtp_expert_dtype",
                    "--expert-weight-dtype",
                    (raw_mtp_b, raw_mtp_lbl),
                    (exp_bytes, expert_dtype),
                )
                dtypes = replace(updated, w_expert_source="flag")
    if args.aux_dtype is not None:
        aux_dtype = str(args.aux_dtype)
        aux_bytes = WEIGHT_DTYPE_BYTES[aux_dtype]
        if not _flag_matches_role_dtype(
            aux_dtype, aux_bytes, dtypes.w_aux_dtype, dtypes.w_aux
        ):
            dtypes = replace(
                dtypes,
                w_aux=aux_bytes,
                w_aux_source="flag",
                w_aux_dtype=aux_dtype,
            )
            if _update_cli_diff_for_role(
                diffs,
                "w_aux_dtype",
                "--aux-dtype",
                (raw_dtypes.w_aux, raw_dtypes.w_aux_dtype),
                (aux_bytes, aux_dtype),
            ):
                dtypes = _clear_mtp_role(dtypes, "aux", aux_bytes)
        elif dtypes.w_mtp_aux_dtype is not None and not _flag_matches_role_dtype(
            aux_dtype,
            aux_bytes,
            dtypes.w_mtp_aux_dtype,
            dtypes.w_mtp_aux if dtypes.w_mtp_aux is not None else dtypes.w_aux,
        ):
            raw_mtp_b = (
                raw_dtypes.w_mtp_aux
                if raw_dtypes.w_mtp_aux is not None
                else (
                    dtypes.w_mtp_aux if dtypes.w_mtp_aux is not None else dtypes.w_aux
                )
            )
            raw_mtp_lbl = raw_dtypes.w_mtp_aux_dtype or dtypes.w_mtp_aux_dtype
            _update_cli_diff_for_role(
                diffs,
                "w_mtp_aux_dtype",
                "--aux-dtype",
                (raw_mtp_b, raw_mtp_lbl),
                (aux_bytes, aux_dtype),
            )
            dtypes = replace(
                _clear_mtp_role(dtypes, "aux", aux_bytes), w_aux_source="flag"
            )
    if args.kv_dtype is not None:
        kv_dtype = str(args.kv_dtype)
        kv_bytes = KV_DTYPE_BYTES[kv_dtype]
        dtypes = replace(
            dtypes,
            kv=kv_bytes,
            kv_dtype=kv_dtype,
            kv_source="flag",
        )
        _update_cli_diff_for_role(
            diffs,
            "kv_dtype",
            "--kv-dtype",
            (raw_dtypes.kv, raw_dtypes.kv_dtype),
            (kv_bytes, kv_dtype),
        )
    if args.state_dtype is not None:
        state_dtype = str(args.state_dtype)
        st_bytes = STATE_DTYPE_BYTES[state_dtype]
        st_label = "float32" if state_dtype == "fp32" else state_dtype
        dtypes = replace(
            dtypes,
            state=st_bytes,
            state_dtype=st_label,
            state_source="flag",
        )
        _update_cli_diff_for_role(
            diffs,
            "state_dtype",
            "--state-dtype",
            (raw_dtypes.state, raw_dtypes.state_dtype),
            (st_bytes, st_label),
        )
    raw_draft_kv_dtype = args.draft_kv_dtype
    if raw_draft_kv_dtype is not None:
        draft_kv_dtype = str(raw_draft_kv_dtype)
        draft_kv_bytes = KV_DTYPE_BYTES[draft_kv_dtype]
        dtypes = replace(
            dtypes,
            draft_kv_dtype=draft_kv_dtype,
            draft_kv_source="flag",
        )
        cfg_draft_kv = raw_dtypes.draft_kv_dtype or (
            geometry.draft.draft_kv_dtype
            if geometry is not None and geometry.draft is not None
            else ""
        )
        raw_draft_pair = (
            (KV_DTYPE_BYTES[cfg_draft_kv], cfg_draft_kv)
            if cfg_draft_kv
            else (raw_dtypes.kv, raw_dtypes.kv_dtype)
        )
        _update_cli_diff_for_role(
            diffs,
            "draft_kv_dtype",
            "--draft-kv-dtype",
            raw_draft_pair,
            (draft_kv_bytes, draft_kv_dtype),
        )
    elif (
        dtypes.draft_kv_dtype is None
        and geometry is not None
        and geometry.draft is not None
        and geometry.draft.draft_kv_dtype
    ):
        target_text = config.get("text_config") if isinstance(config, Mapping) else None
        target_scopes: tuple[Mapping[str, object], ...] = (
            (target_text, config)
            if isinstance(target_text, Mapping) and isinstance(config, Mapping)
            else ((config,) if isinstance(config, Mapping) else ())
        )
        _, kv_src = resolve_draft_kv_dtype(
            _draft_kv_lookup_scopes(draft_config, target_scopes)
        )
        dtypes = replace(
            dtypes,
            draft_kv_dtype=geometry.draft.draft_kv_dtype,
            draft_kv_source=(
                "draft_config" if kv_src == "draft_config" else "arch_default"
            ),
        )
    dtypes = _apply_act_override_or_infer(
        dtypes,
        args,
        weights_changed=weights_changed,
        has_routed_experts=config_has_routed_experts(config),
    )
    return replace(dtypes, hf_config_diffs=tuple(diffs))


def _parse_pd_ratio(
    raw_pd: str,
    parser: argparse.ArgumentParser,
) -> tuple[int, int]:
    """Parse --pd PREFILL:DECODE ratio as two positive integers or exit with usage."""
    usage_msg = (
        "--pd must be PREFILL:DECODE with two positive integers "
        f"(for example, 1:2), got {raw_pd!r}"
    )
    prefill_instances = 0
    decode_instances = 0
    prefill_part, separator, decode_part = raw_pd.partition(":")
    if separator and ":" not in decode_part:
        try:
            prefill_instances = int(prefill_part)
            decode_instances = int(decode_part)
        except ValueError:
            prefill_instances = 0
    if prefill_instances < 1 or decode_instances < 1:
        parser.error(usage_msg)
    return (prefill_instances, decode_instances)


def _parse_cli_reference_layout(
    reference_layout: str | None,
    parser: argparse.ArgumentParser,
) -> dict[str, dict[str, int]] | None:
    """Parse --reference-layout CLI argument or raise parser error."""
    if reference_layout is None:
        return None
    try:
        return parse_layout(reference_layout)
    except ValueError as err:
        parser.error(f"Invalid --reference-layout: {err}")


def _build_cli_reference_report(
    serving_plan: ServingPlan,
    model_ctx: _CliModelContext,
    parsed_ref: dict[str, dict[str, int]] | None,
    cli_opts: tuple[argparse.Namespace, SolveOptions],
    *,
    untruncated: bool = False,
) -> ReferenceLayoutReport | None:
    """Build reference layout comparison report when requested."""
    args, solve_opts = cli_opts
    if parsed_ref is None or args.reference_layout is None:
        return None
    effective_solve_opts = (
        replace(solve_opts, max_chips=serving_plan.budget)
        if solve_opts.max_chips is None
        and serving_plan.budget > 0
        and serving_plan.budget_source != "max_instances"
        else solve_opts
    )
    solve_topologies = resolve_solve_topologies(
        effective_solve_opts, chip=model_ctx.chip
    )
    parsed_axes, parsed_topos = parse_layout_specs(args.reference_layout)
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
            solve_topologies,
            effective_solve_opts,
            chip=model_ctx.chip,
        )
        if topo_reason is not None:
            rejected_by = topo_reason
        else:
            ref_solve_opts = (
                replace(
                    effective_solve_opts,
                    decode_topology=(
                        parsed_topos.get("decode")
                        or effective_solve_opts.decode_topology
                    ),
                    prefill_topology=(
                        parsed_topos.get("prefill")
                        or effective_solve_opts.prefill_topology
                    ),
                )
                if parsed_topos
                else effective_solve_opts
            )
            rejected_by = explain_layout_rejection(
                model_ctx.geometry,
                parsed_ref,
                solve_topologies,
                ref_solve_opts,
                concurrencies=serving_plan.scenario.concurrencies,
            )
    return reference_layout_report(
        serving_plan,
        args.reference_layout,
        rejected_by,
        top_k=None if untruncated else args.top_k,
    )


def _parse_cli_activation_model(
    spec: str,
    geometry: ModelGeometry,
    parser: argparse.ArgumentParser,
) -> ExpertActivationModel:
    """Parse CLI --moe-activation spec or exit via parser.error on failure."""
    try:
        return parse_activation_spec(spec, geometry)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(f"invalid --moe-activation {spec!r}: {exc}")


def _include_pairs_for_cli(args: argparse.Namespace) -> bool:
    """Return whether paired P/D evaluation is enabled for this solve/ceiling CLI."""
    return (
        bool(args.pairs)
        or args.pd is not None
        or (args.cmd == "ceiling" and args.mode in ("auto", "disagg"))
    )


def _resolve_eff_max_chips(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    topologies: Mapping[str, SliceTopology] | None = None,
) -> int | None:
    """Resolve chip budget and validate mode/flag compatibility."""
    if args.max_num_batched_tokens is not None and args.mode == "disagg":
        parser.error(
            "--max-num-batched-tokens only bounds mixed-mode chunked prefill; "
            "disagg prefill sizes pipeline chunks automatically."
        )
    has_pins = bool(args.prefill_topology and args.decode_topology and args.pd)
    include_pairs = _include_pairs_for_cli(args)
    if not (
        args.max_chips is not None
        or has_pins
        or (
            args.mode == "disagg"
            and (args.pairs or args.pd is not None or args.cmd == "ceiling")
            and args.max_instances is not None
        )
    ):
        parser.error(
            "--max-chips or complete pins (--prefill-topology, "
            "--decode-topology, --pd) is required unless running "
            "--mode disagg --pairs with --max-instances."
        )
    if args.pairs and args.mode == "mixed":
        parser.error("--pairs needs --mode auto or --mode disagg.")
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
    if (
        args.cmd == "ceiling"
        and args.max_chips is None
        and include_pairs
        and topologies is not None
        and len(topologies) > 1
        and (args.prefill_topology is None or args.decode_topology is None)
    ):
        parser.error(
            "ceiling disaggregated pair search without --max-chips requires "
            "--prefill-topology and --decode-topology pins (or --max-chips) "
            "when multiple slice topologies exist."
        )
    return args.max_chips


def _dispatch_solve_family(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    model_ctx: _CliModelContext,
) -> int:
    """Execute solve or ceiling subcommands."""
    parsed_ref = (
        _parse_cli_reference_layout(args.reference_layout, parser)
        if args.cmd == "solve"
        else None
    )
    pd_ratio = _parse_pd_ratio(args.pd, parser) if args.pd is not None else None
    eff_max_chips = _resolve_eff_max_chips(args, parser, model_ctx.topologies)
    moe_act_spec = (
        ExpertActivationModel().regime
        if args.moe_activation is None
        else args.moe_activation
    )
    activation_model = _parse_cli_activation_model(
        moe_act_spec, model_ctx.geometry, parser
    )
    try:
        _validate_solver_override_flags(args)
        _require_positive_int("--max-chips", eff_max_chips)
        _require_positive_int("--max-instances", args.max_instances)
        _require_positive_int("--top-k", args.top_k)
        scenario = _build_cli_scenario(args, parser)
        dtypes = resolve_dtypes_from_args(
            args,
            model_ctx.config,
            chip=model_ctx.chip,
            geometry=model_ctx.geometry,
            draft_config=model_ctx.draft_config,
        )
        include_pairs = _include_pairs_for_cli(args)
        hbm_reserve_gb = (
            DEFAULT_HBM_RESERVE_GB
            if args.hbm_reserve_gb is None
            else args.hbm_reserve_gb
        )
        hbm_utilization = 1.0 if args.hbm_utilization is None else args.hbm_utilization
        solve_opts = SolveOptions(
            mode=args.mode,
            max_chips=eff_max_chips,
            max_instances=args.max_instances,
            collective_latency_s=(args.collective_latency_us or 0.0) * UNIT_MICRO,
            topologies=tuple(model_ctx.topologies.values()),
            hbm_reserve_gb=hbm_reserve_gb,
            hbm_utilization=hbm_utilization,
            sort_by=args.sort_by,
            include_pairs=include_pairs,
            prefill_topology=args.prefill_topology,
            decode_topology=args.decode_topology,
            pd_ratio=pd_ratio,
            activation_model=activation_model,
            compute_crossovers=(
                False if args.cmd == "ceiling" else not args.no_crossover
            ),
            draft_config_source=model_ctx.draft_config_source,
        )
        serving_plan = solve_serving_plan(
            model_ctx.geometry,
            dtypes,
            model_ctx.chip,
            scenario,
            solve_opts,
        )
    except (ValueError, TypeError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return EXIT_ERROR
    if args.cmd == "ceiling":
        return _render_ceiling_cmd(args, serving_plan, dtypes=dtypes)
    ref_report = _build_cli_reference_report(
        serving_plan, model_ctx, parsed_ref, (args, solve_opts)
    )
    html_ref_report = (
        _build_cli_reference_report(
            serving_plan,
            model_ctx,
            parsed_ref,
            (args, solve_opts),
            untruncated=True,
        )
        if args.html is not None and args.top_k is not None and ref_report is not None
        else None
    )
    render_ctx = _SolveRenderContext(
        chip=model_ctx.chip,
        dtypes=dtypes,
        source=model_ctx.source,
        topologies=model_ctx.topologies,
        html_ref_report=html_ref_report,
    )
    return _render_solve_output(args, serving_plan, render_ctx, ref_report, parsed_ref)


def _build_plan_parallel_dtypes(
    args: argparse.Namespace,
    config: dict[str, object] | None,
    *,
    chip: ChipSpec | None,
    geometry: ModelGeometry | None = None,
    draft_config: Mapping[str, object] | None = None,
) -> tuple[Parallel, Dtypes, float]:
    """Build Parallel, Dtypes, and latency override from plan/explain flags."""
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
    dtypes = resolve_dtypes_from_args(
        args, config, chip=chip, geometry=geometry, draft_config=draft_config
    )
    latency_s = (args.collective_latency_us or 0.0) * UNIT_MICRO
    return (parallel, dtypes, latency_s)


def _dispatch_plan_cmd(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    model_ctx: _CliModelContext,
) -> int:
    """Execute plan for hard physics floors and uncalibrated serial decode estimates."""
    if args.spec_window > 0 and args.accept_len is None:
        parser.error("--accept-len is required when --spec-window > 0")
    parallel, dtypes, _ = _build_plan_parallel_dtypes(
        args,
        model_ctx.config,
        chip=model_ctx.chip,
        geometry=model_ctx.geometry,
        draft_config=model_ctx.draft_config,
    )
    concs_list = list(_parse_concurrencies(args.concurrency) or ())
    rows = plan(
        geometry=model_ctx.geometry,
        chip=model_ctx.chip,
        parallel=parallel,
        dtypes=dtypes,
        request=ServingRequest(
            context=args.context,
            concurrencies=concs_list,
            spec_window=args.spec_window,
            acceptance_length=args.accept_len,
            collective_latency_us=args.collective_latency_us,
            host_table_residency=args.host_table_residency,
        ),
        topologies=model_ctx.topologies,
    )
    if dtypes.hf_config_diffs:
        sys.stderr.write(_format_hf_config_diffs(dtypes))
    if args.json:
        sys.stdout.write(
            json.dumps(
                [dataclass_to_dict(row_item) for row_item in rows],
                allow_nan=False,
            )
            + "\n"
        )
        return 0
    header = (
        f"{'concurrency':>11}  {'rows':>6}  {'binding':<7}  "
        f"{'hard_floor_ms':>13}  {'serial_estimate_ms':>18}  "
        f"{'tpot_floor_ms':>13}  {'interactivity_ceil_tok_s':>24}  "
        f"{'output_tput_ceil_per_chip':>25}  {'flag':<7}\n"
    )
    sys.stdout.write(header)
    for row in rows:
        sys.stdout.write(
            f"{row.concurrency:>11}  {row.rows:>6}  {row.binding:<7}  "
            f"{row.hard_floor_ms:>13.3f}  {row.serial_estimate_ms:>18.3f}  "
            f"{row.tpot_floor_ms:>13.3f}  {row.interactivity_ceil_tok_s:>24.1f}  "
            f"{row.output_tput_ceil_per_chip:>25.1f}  {row.flag:<7}\n"
        )
    return 0


def _dispatch_explain_cmd(
    args: argparse.Namespace,
    model_ctx: _CliModelContext,
) -> int:
    """Execute explain for per-module physical step breakdowns."""
    _require_positive_int("--batch", args.batch)
    _require_positive_int("--rows-per-seq", args.rows_per_seq)
    parallel, dtypes, latency_s = _build_plan_parallel_dtypes(
        args,
        model_ctx.config,
        chip=model_ctx.chip,
        geometry=model_ctx.geometry,
        draft_config=model_ctx.draft_config,
    )
    if args.spec_window > 0 and args.rows_per_seq != 1:
        msg = (
            "--rows-per-seq must be 1 when --spec-window > 0 "
            f"(got rows_per_seq={args.rows_per_seq}, spec_window={args.spec_window})"
        )
        raise ValueError(msg)
    opts = FloorOptions(dtypes=dtypes, collective_latency_s=latency_s)
    floor_result = (
        spec_cycle_floor(
            model_ctx.geometry,
            model_ctx.chip,
            parallel,
            SpecShape(
                batch=args.batch,
                context=args.context,
                spec_k=args.spec_window,
                host_table_residency=args.host_table_residency,
            ),
            opts,
        )
        if args.spec_window > 0
        else step_floor(
            geometry=model_ctx.geometry,
            chip=model_ctx.chip,
            parallel=parallel,
            shape=StepShape(
                batch=args.batch,
                rows_per_seq=args.rows_per_seq,
                context=args.context,
                host_table_residency=args.host_table_residency,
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
        sys.stdout.write(json.dumps(payload, allow_nan=False) + "\n")
        return 0
    sys.stdout.write(
        f"{'module':<10}  {'hbm_mb':>10}  {'fp8_gflops':>10}  "
        f"{'bf16_gflops':>11}  {'int8_gflops':>11}  {'fp4_gflops':>10}  "
        f"{'int4_gflops':>11}  {'vector_gflops':>13}  {'collectives':>11}  "
        f"{'wire_kb':>10}  {'hops':>6}\n"
    )
    for module in floor_result.modules:
        wire_kb = sum(coll.wire_bytes for coll in module.collectives) / UNIT_KILO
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


def _resolve_model_source(args: argparse.Namespace) -> str:
    """Resolve model directory, HF repo ID, or local config path string."""
    if args.model is not None:
        return str(args.model)
    if args.config is not None:
        return str(args.config)
    return ""


def _write_inspect_text(
    payload: Mapping[str, object],
    *,
    geometry: ModelGeometry | None = None,
    dtypes: Dtypes | None = None,
) -> None:
    """Write human-readable config inspection summary to stdout."""
    lines = [
        f"schema_version: {payload['schema_version']}",
        f"chip: {payload['chip']}",
        f"onboarding_tier: {payload['onboarding_tier']}",
        f"canonical_id: {payload['canonical_id'] or '<unlisted>'}",
        f"hf_repo: {payload['hf_repo'] or '<local>'}",
        f"model_type: {payload['model_type'] or '<omitted>'}",
        f"model_type_status: {payload['model_type_status']}",
    ]
    if geometry is not None:
        lines.append(
            f"geometry: layers={geometry.num_layers}, "
            f"hidden={geometry.hidden}, vocab={geometry.vocab}"
        )
    params = payload.get("param_counts")
    if isinstance(params, Mapping):
        lines.append(
            "param_counts: "
            f"total={params['total_params']:.0f}, "
            f"active={params['active_params_per_token']:.0f}"
        )
    lines.append(f"unmapped_structural_keys: {payload.get('unmapped_structural_keys')}")
    lines.append(f"ignored_non_text_keys: {payload.get('ignored_non_text_keys')}")
    reasons = payload.get("blocking_reasons")
    if reasons:
        lines.append(f"blocking_reasons: {reasons}")
    sys.stdout.write("\n".join(lines) + "\n")
    if dtypes is not None:
        sys.stdout.write(_format_dtypes_preamble(dtypes))
        if dtypes.hf_config_diffs:
            sys.stdout.write(_format_hf_config_diffs(dtypes))


def _dispatch_inspect_cmd(
    args: argparse.Namespace,
    source: str,
    chip: ChipSpec,
) -> int:
    """Audit HF config onboarding readiness before geometry loading fails."""
    try:
        overrides = _parse_hf_overrides(args.hf_overrides)
        config = load_hf_config(source)
        if overrides:
            config = apply_hf_overrides(config, overrides)
        draft_cfg = load_draft_hf_config(args.draft_config)
    except (FileNotFoundError, ValueError, TypeError, RuntimeError, OSError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return EXIT_ERROR
    model_ref = None if Path(source).exists() else source
    audit = audit_hf_config(
        config, model_ref=model_ref, chip=chip, draft_config=draft_cfg
    )
    resolved_dtypes: Dtypes | None = audit.dtypes
    if audit.dtypes is not None:
        try:
            if audit.geometry is not None:
                validate_cli_geometry_flags(args, audit.geometry)
            resolved_dtypes = resolve_dtypes_from_args(
                args,
                config,
                chip=chip,
                geometry=audit.geometry,
                draft_config=draft_cfg,
            )
        except (ValueError, TypeError) as exc:
            sys.stderr.write(f"ERROR: {exc}\n")
            return EXIT_ERROR
    canonical_id: str | None = None
    hf_repo: str | None = None
    try:
        identity = resolve_model_identity(config, model_ref=model_ref)
        canonical_id = identity.canonical_id
        hf_repo = identity.hf_repo
    except UnsupportedArchitectureError:
        canonical_id = None
        hf_repo = None
    payload: dict[str, object] = {
        "schema_version": INSPECT_SCHEMA,
        "chip": chip.name,
        "onboarding_tier": audit.onboarding_tier,
        "canonical_id": canonical_id,
        "hf_repo": hf_repo,
        "model_type": audit.model_type,
        "model_type_status": audit.model_type_status,
        "geometry": (
            dataclass_to_dict(audit.geometry) if audit.geometry is not None else None
        ),
        "layer_counts": (
            dataclass_to_dict(audit.layer_counts)
            if audit.layer_counts is not None
            else None
        ),
        "param_counts": (
            dataclass_to_dict(audit.param_counts)
            if audit.param_counts is not None
            else None
        ),
        "dtypes": (
            dataclass_to_dict(resolved_dtypes) if resolved_dtypes is not None else None
        ),
        "unmapped_structural_keys": list(audit.unmapped_structural_keys),
        "ignored_non_text_keys": list(audit.ignored_non_text_keys),
        "blocking_reasons": list(audit.blocking_reasons),
    }
    if args.json:
        sys.stdout.write(json.dumps(payload, allow_nan=False) + "\n")
    else:
        _write_inspect_text(payload, geometry=audit.geometry, dtypes=resolved_dtypes)
    return 0 if audit.onboarding_tier == "tier0_ready" else EXIT_ERROR


def _geometry_flags_set(args: argparse.Namespace) -> bool:
    """Return True when any CLI flag requires inspecting model geometry."""
    return bool(
        args.host_table_residency != "auto"
        or getattr(args, "execution", None) not in (None, "full")
        or bool(getattr(args, "prefill_draft", False))
        or getattr(args, "draft_config", None) is not None
        or getattr(args, "draft_kv_dtype", None) is not None
    )


def validate_cli_geometry_flags(
    args: argparse.Namespace,
    geometry: ModelGeometry,
) -> ModelGeometry:
    """Validate execution, host-table, and draft flags against loaded geometry."""
    if args.execution == "ced" and (
        geometry.sparse_attn is None
        or (
            geometry.sparse_attn.ced_boundary <= 0
            and not geometry.sparse_attn.ced_post_only
        )
    ):
        msg = "--execution ced requires a model with a CED sparse-attention boundary"
        raise ValueError(msg)
    if args.execution == "ced" and geometry.sliding_window <= 0:
        msg = "--execution ced requires a model with sliding_window > 0"
        raise ValueError(msg)
    if args.host_table_residency != "auto" and not geometry.host_tables:
        msg = "--host-table-residency requires a model with host_tables"
        raise ValueError(msg)
    if args.prefill_draft and geometry.draft is None and geometry.mtp_layers <= 0:
        msg = "--prefill-draft requires a model with a draft or MTP config"
        raise ValueError(msg)
    if args.draft_kv_dtype is not None and geometry.draft is None:
        msg = "--draft-kv-dtype requires a model with a draft config"
        raise ValueError(msg)
    return geometry


def _load_cli_geometry(
    source: str,
    *,
    hf_overrides: dict[str, object] | None = None,
    draft_config_path: str | None = None,
) -> tuple[dict[str, object], ModelGeometry, str | None, dict[str, object] | None]:
    """Load HF config and parse ModelGeometry with canonical identity validation."""
    resolved_src = str(Path(source).resolve()) if Path(source).exists() else source
    config, identity = load_hf_config_with_identity(
        resolved_src,
        hf_overrides=hf_overrides,
    )
    draft_cfg = load_draft_hf_config(draft_config_path)
    geometry = from_hf_config(
        config, model_ref=identity.hf_repo, draft_config=draft_cfg
    )
    return (config, geometry, identity.hf_repo, draft_cfg)


def _resolve_cli_chip(
    args: argparse.Namespace,
) -> tuple[ChipSpec, dict[str, SliceTopology]] | None:
    """Load --chip-spec or catalog chip and apply command-line overrides."""
    chip_spec_path = args.chip_spec
    if chip_spec_path is not None:
        try:
            chip, topo_map = load_chip_spec(chip_spec_path)
        except (OSError, ValueError, TypeError) as exc:
            sys.stderr.write(f"ERROR: failed to load --chip-spec: {exc}\n")
            return None
    else:
        chip = CHIPS[args.chip]
        topo_map = topologies_for_chip(chip)
    try:
        return _apply_chip_overrides(chip, args), topo_map
    except (ValueError, TypeError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return None


def _validate_subcommand_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    """Validate required subcommand arguments and reject solve-only root flags."""
    if not args.cmd:
        parser.error("the following arguments are required: cmd")
    if not args.assumptions and args.cmd in {"plan", "explain", "inspect"}:
        unsupported: list[str] = []
        for val, flag in (
            (args.max_num_batched_tokens, "--max-num-batched-tokens"),
            (args.hbm_reserve_gb, "--hbm-reserve-gb"),
            (args.hbm_utilization, "--hbm-utilization"),
            (args.moe_activation, "--moe-activation"),
        ):
            if val is not None:
                unsupported.append(flag)
        if args.cmd == "inspect" and args.collective_latency_us is not None:
            unsupported.append("--collective-latency-us")
        if unsupported:
            joined = ", ".join(unsupported)
            parser.error(
                f"{joined} cannot be used with {args.cmd}; "
                "only solve, ceiling, and --assumptions accept solver overrides"
            )
    if args.cmd in {"plan", "explain"}:
        if args.tp is None:
            parser.error("the following arguments are required: --tp")
        if args.tp <= 0:
            parser.error(f"--tp must be a positive integer (>= 1), got {args.tp}")


def _dispatch_loaded_subcommand(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    model_ctx: _CliModelContext,
) -> int:
    """Dispatch solve, ceiling, plan, or explain on a loaded model context."""
    if args.cmd in {"solve", "ceiling"}:
        return _dispatch_solve_family(args, parser, model_ctx)
    if args.cmd == "plan":
        return _dispatch_plan_cmd(args, parser, model_ctx)
    return _dispatch_explain_cmd(args, model_ctx)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the roofline CLI subcommand."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    resolved_chip = _resolve_cli_chip(args)
    if resolved_chip is None:
        return EXIT_ERROR
    chip, chip_topologies = resolved_chip
    if args.assumptions:
        try:
            _validate_solver_override_flags(args)
            assump_src = _resolve_model_source(args)
            if assump_src and _geometry_flags_set(args):
                overrides = _parse_hf_overrides(args.hf_overrides)
                _, assump_geom, _, _ = _load_cli_geometry(
                    assump_src,
                    hf_overrides=overrides,
                    draft_config_path=args.draft_config,
                )
                validate_cli_geometry_flags(args, assump_geom)
        except (
            OSError,
            ValueError,
            TypeError,
            RuntimeError,
        ) as exc:
            sys.stderr.write(f"ERROR: {exc}\n")
            return EXIT_ERROR
        return _render_assumptions_view(chip, as_json=args.json, args=args)
    _validate_subcommand_args(args, parser)
    source = _resolve_model_source(args)
    if not source:
        parser.error("One of --config or --model is required.")
    if args.cmd == "inspect":
        return _dispatch_inspect_cmd(args, source, chip)
    try:
        overrides = _parse_hf_overrides(args.hf_overrides)
        config, geometry, _, draft_cfg = _load_cli_geometry(
            source,
            hf_overrides=overrides,
            draft_config_path=args.draft_config,
        )
        geometry = validate_cli_geometry_flags(args, geometry)
        model_ctx = _CliModelContext(
            source=source,
            config=config,
            geometry=geometry,
            chip=chip,
            topologies=chip_topologies,
            draft_config_source=args.draft_config,
            draft_config=draft_cfg,
        )
        return _dispatch_loaded_subcommand(args, parser, model_ctx)
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
    ) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
