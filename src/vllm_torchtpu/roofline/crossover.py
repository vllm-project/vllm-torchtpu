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
"""Heuristic serial-estimate prefix-hit crossover sweep, pruning, and EP scaling."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from statistics import NormalDist
from typing import TYPE_CHECKING, Final, TypedDict, Unpack, cast

from .chips import ChipSpec, SliceTopology, topologies_for_chip
from .constants import (
    DEFAULT_CORES_PER_CHIP,
    DEFAULT_HBM_RESERVE_GB,
    EP_PAIR_RANKS,
    SLO_VERDICT_ESTIMATE_MEETS,
    SLO_VERDICT_RULED_OUT,
    SLO_VERDICT_UNDECIDED,
    UNIT_GIBI,
    UNIT_GIGA,
    UNIT_MILLI,
    UNIT_MILLIS_PER_SECOND,
    SloVerdict,
)
from .memory import (
    kv_bytes_per_core_parts,
)
from .modules import (
    Dtypes,
    ExpertActivationModel,
    Parallel,
    StepShape,
)
from .partition import (
    PpStageOptions,
    pp_stage_kv_parts,
    pp_stage_per_stage_breakdowns,
)
from .schema import (
    _point_struct_key as _schema_point_struct_key,
)
from .schema import (
    pool_structural_key,
    resolve_spec_k,
    shared_prefix_tokens,
    tpot_slo_applies,
)
from .step import (
    StepFloor,
    module_serial_s,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from .geometry import HostTableResidency, ModelGeometry
    from .schema import (
        ParetoPoint,
        PoolMeshPlan,
        ServingPlan,
        SortBy,
        TrafficScenario,
    )
    from .solver import (
        CrossoverSolverBridge,
        _DisaggDecodeState,
        _DisaggPairCaches,
        _DisaggRatioTarget,
        _MixedPointBounds,
        _PrefillOption,
        _SolveContext,
    )

_STD_NORM = NormalDist()
_INTEGRATION_STEP: Final[float] = 1e-3
_INTEGRATION_HALF_SPAN: Final[float] = 10.0
_RATE_EPS: Final[float] = 1e-9
_TPOT_EPS: Final[float] = 1e-6


@lru_cache(maxsize=1)
def _solver_bridge() -> CrossoverSolverBridge:
    """Lazily load shared solver helpers without a top-level import cycle."""
    mod = importlib.import_module(".solver", __package__)
    return cast("CrossoverSolverBridge", mod.CROSSOVER_BRIDGE)


_TOL_BAND: Final[float] = 1.0 + 1e-7
_WINNER_TIE_TOL: Final[float] = 1.0 + 1e-9
_KEY_ROUND_DIGITS: Final[int] = 6
_HIT_ROUND_DIGITS: Final[int] = 4
_DEFAULT_HIT_RATES: Final[tuple[float, ...]] = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95)


@lru_cache(maxsize=256)
def ep_z_unit(ep_ranks: int) -> float:
    """Return exact expected maximum of ``ep_ranks`` standard normal variables."""
    if ep_ranks <= 1:
        return 0.0
    if ep_ranks == EP_PAIR_RANKS:
        return 1.0 / math.sqrt(math.pi)
    num_steps = int((2.0 * _INTEGRATION_HALF_SPAN) / _INTEGRATION_STEP)
    ep_ranks_f = float(ep_ranks)
    return sum(
        (-_INTEGRATION_HALF_SPAN + (float(step_idx) + 0.5) * _INTEGRATION_STEP)
        * ep_ranks_f
        * _STD_NORM.pdf(
            -_INTEGRATION_HALF_SPAN + (float(step_idx) + 0.5) * _INTEGRATION_STEP
        )
        * (
            _STD_NORM.cdf(
                -_INTEGRATION_HALF_SPAN + (float(step_idx) + 0.5) * _INTEGRATION_STEP
            )
            ** (ep_ranks - 1)
        )
        * _INTEGRATION_STEP
        for step_idx in range(num_steps)
    )


def max_ep_load_ratio(total_assignments: int, ep_ranks: int) -> float:
    """Compute expected busiest-rank token-load multiplier under uniform EP routing."""
    if ep_ranks <= 1 or total_assignments <= 0:
        return 1.0
    std_normal_max = ep_z_unit(ep_ranks)
    ratio = 1.0 + std_normal_max * math.sqrt(
        float(ep_ranks) / float(max(1, total_assignments))
    )
    return min(float(ep_ranks), max(1.0, ratio))


def scaled_ep_serial_s(
    step_floor_val: StepFloor,
    chip: ChipSpec,
    geometry: ModelGeometry,
    parallel: Parallel,
    global_tokens: int,
) -> float:
    """Compute serial execution latency of step floor scaled by EP routing imbalance."""
    if parallel.ep <= 1 or geometry.num_experts <= 0 or global_tokens <= 0:
        return step_floor_val.serial_estimate_s
    ratio = max_ep_load_ratio(global_tokens * geometry.top_k, parallel.ep)
    if ratio <= 1.0:
        return step_floor_val.serial_estimate_s
    mod_s = 0.0
    for module in step_floor_val.modules:
        if module.name in ("moe", "draft_moe"):
            scaled_module = replace(module, vector_flops=module.vector_flops * ratio)
            mod_s += module_serial_s(scaled_module, chip, matmul_scale=ratio)
        else:
            mod_s += module_serial_s(module, chip)
    return mod_s + step_floor_val.chain_s


@dataclass(frozen=True, slots=True)
class _SweepKvRequest:
    """Explicit pool, working-set batch, and context inputs for KV ratio checks."""

    pool: PoolMeshPlan
    working_set_batch: int
    ctx_len: int
    b_res_fixed: int
    kv_cap_tokens: int | None


@dataclass(frozen=True, slots=True)
class MixedCandidateMeta:
    """Precomputed metadata for one mixed candidate in crossover sweep."""

    point: ParetoPoint
    d_pool: PoolMeshPlan
    decode_pool_id: int
    b_hbm_max: int
    cap_ratio: float
    conc_f: float
    inv_chips: float
    neg_chips: int
    bounds: _MixedPointBounds


@dataclass(frozen=True, slots=True)
class DisaggTtftItem:
    """Closed-loop disaggregated candidate entry for crossover sweep."""

    prefill_pool_id: int
    decode_pool_id: int
    pref_opt: _PrefillOption
    dec_state: _DisaggDecodeState
    target: _DisaggRatioTarget
    inv_chips: float
    neg_chips: int
    point: ParetoPoint


@dataclass(frozen=True, slots=True)
class CrossoverPools:
    """Grouped candidate metadata pools for prefix hit rate sweep."""

    mix_meta: tuple[MixedCandidateMeta, ...]
    dis_items: tuple[DisaggTtftItem, ...]


@dataclass(slots=True)
class CandidateState:
    """Mutable state tracking best candidates across SLO tiers in hit rate sweep."""

    max_meets: float = -1.0
    near_meets: list[tuple[float, float, int, ParetoPoint]] = field(
        default_factory=list
    )
    max_undecided: float = -1.0
    near_undecided: list[tuple[float, float, int, ParetoPoint]] = field(
        default_factory=list
    )
    max_ruled: float = -1.0
    near_ruled: list[tuple[float, float, int, ParetoPoint]] = field(
        default_factory=list
    )


@dataclass(frozen=True, slots=True)
class MixedStepQuery:
    """Step parameters for mixed prefill-decode serial latency lookup."""

    pool_id: int
    resident_batch: int
    prefill_tokens: int
    prefix_hit_rate: float
    chunk_tokens: int
    shared_prefix_tokens: int


@dataclass(frozen=True, slots=True)
class _GridEvalContext:
    """Context and shared solver caches for prefix hit rate sweep evaluation."""

    solve_ctx: _SolveContext
    pool_plans: list[tuple[SliceTopology | None, Parallel, tuple[int, ...] | None]]
    compute_mix_sf: Callable[[MixedStepQuery], float]
    prefill_chunk: int
    dec_steps: float
    think_s: float | None
    ttft_slo: float | None
    tpot_slo: float | None
    get_dec_sf: Callable[[int, int, int | None], tuple[float, float]]
    spec_k: int = 0
    sort_by: SortBy = "throughput"
    hit_contexts: dict[float, _SolveContext] = field(default_factory=dict)
    pair_caches_box: list[_DisaggPairCaches] = field(default_factory=list)
    pref_opts_by_hit: dict[tuple[float, int], _PrefillOption] = field(
        default_factory=dict
    )
    dec_states_by_hit: dict[tuple[float, int], _DisaggDecodeState] = field(
        default_factory=dict
    )
    sf_ttft_by_hit: dict[tuple[float, int], StepFloor] = field(default_factory=dict)
    phys_caps_by_hit: dict[tuple[float, int], int] = field(default_factory=dict)


def _pool_sig(pool: PoolMeshPlan) -> tuple[object, ...]:
    """Return canonical layout signature identifying a pool including instances."""
    sig = pool_structural_key(pool, include_residual=True, include_dispatch=True)
    return () if sig is None else sig


def _single_instance_pool_sig(pool: PoolMeshPlan) -> tuple[object, ...]:
    """Return single-instance pool signature for cache reuse and ratio pruning."""
    return (
        pool.topology,
        pool.tp,
        pool.dp,
        pool.ep,
        pool.pp,
        pool.pcp,
        pool.kv_split,
        pool.moe_dispatch,
        pool.residual,
    )


def _resolve_topo_map(
    chip: ChipSpec,
    topologies: Mapping[str, SliceTopology] | Sequence[SliceTopology] | None = None,
) -> dict[str, SliceTopology]:
    """Resolve slice topology lookup map, preferring explicit topologies."""
    if topologies is None:
        return topologies_for_chip(chip)
    if isinstance(topologies, Mapping):
        return dict(topologies)
    return {topology.name: topology for topology in topologies}


_MESH_AXES_LEN: Final[int] = 4


def _pool_parallel(
    pool: PoolMeshPlan,
    topology: SliceTopology | None,
    *,
    default_ranks: int = DEFAULT_CORES_PER_CHIP,
) -> Parallel:
    """Reconstruct Parallel configuration from pool plan."""
    ranks = topology.cores_per_chip if topology is not None else default_ranks
    raw_axes = pool.mesh_axes
    mesh_axes: tuple[int, int, int, int] | None
    if not raw_axes:
        mesh_axes = None
    elif len(raw_axes) == _MESH_AXES_LEN:
        mesh_axes = (raw_axes[0], raw_axes[1], raw_axes[2], raw_axes[3])
    else:
        msg = f"Expected empty or {_MESH_AXES_LEN}-tuple mesh_axes, got {raw_axes!r}"
        raise ValueError(msg)
    return Parallel(
        tp=pool.tp,
        dp=pool.dp,
        ep=pool.ep,
        pp=pool.pp,
        pcp=pool.pcp,
        kv_split=pool.kv_split,
        moe="ep" if pool.ep > 1 else "tp_slice",
        moe_dispatch=pool.moe_dispatch,
        ranks_per_chip=ranks,
        mesh_axes=mesh_axes,
        residual=pool.residual,
    )


def _valid_uneven_pp(
    pool: PoolMeshPlan,
    num_layers: int,
) -> tuple[int, ...] | None:
    """Return pool.pp_layer_partition only when it is a valid uneven stage split."""
    part = pool.pp_layer_partition
    if (
        pool.pp <= 1
        or not part
        or len(part) != pool.pp
        or sum(part) != num_layers
        or any(cnt <= 0 for cnt in part)
        or len(set(part)) <= 1
    ):
        return None
    return part


def _resolve_pp_partition(
    pool: PoolMeshPlan,
    num_layers: int,
) -> tuple[int, ...] | None:
    """Return validated uneven or uniform stage partition for ``pool.pp > 1``."""
    uneven = _valid_uneven_pp(pool, num_layers)
    if uneven is not None:
        return uneven
    if pool.pp > 1 and num_layers % pool.pp == 0:
        return (num_layers // pool.pp,) * pool.pp
    return None


def _kv_parts_for_pool(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    pool: PoolMeshPlan,
    ctx_opts: tuple[int, bool, bool],
) -> tuple[float, float]:
    """Return (linear_kv_per_token_bytes, fixed_window_kv_bytes) on one core."""
    ctx_len, include_mtp_kv, kv_offload_enabled = ctx_opts
    par_k = _pool_parallel(pool, None, default_ranks=chip.cores_per_chip)
    pp_part = _resolve_pp_partition(pool, geometry.num_layers)
    if pp_part is not None:
        return pp_stage_kv_parts(
            geometry,
            dtypes,
            par_k,
            (pp_part, ctx_len),
            include_mtp_kv=include_mtp_kv,
            chip=chip,
            kv_offload_enabled=kv_offload_enabled,
        )
    return kv_bytes_per_core_parts(
        geometry,
        dtypes,
        par_k,
        ctx_len,
        include_mtp_kv=include_mtp_kv,
        chip=chip,
        kv_offload_enabled=kv_offload_enabled,
    )


def _calc_sweep_kv_ratios(
    req: _SweepKvRequest,
    scenario: TrafficScenario,
    get_b_kv_parts: Callable[[PoolMeshPlan, int], tuple[float, float]],
    chip: ChipSpec | None = None,
) -> tuple[float, float, float, float]:
    """Calculate capacity ratio, HBM ratio, and KV bytes matching memory.py."""
    pool = req.pool
    ctx_len = max(1, req.ctx_len)
    working_set_tokens = max(0.0, scenario.kv_working_set_turns) * float(
        req.working_set_batch * ctx_len
    )
    b_kv_phys_core, fixed_kv_b = get_b_kv_parts(pool, ctx_len)
    offload_lin_b, offload_fix_b = (
        get_b_kv_parts.offload_kv_parts(pool, ctx_len)
        if isinstance(get_b_kv_parts, _KvPartsLookup)
        else (b_kv_phys_core, fixed_kv_b)
    )
    stage_static = (
        get_b_kv_parts.stage_static_bytes(pool, ctx_len)
        if isinstance(get_b_kv_parts, _KvPartsLookup)
        else None
    )
    if stage_static is not None:
        w_base, state_per_seq_b = stage_static
        state_bytes = float(max(0, req.b_res_fixed)) * max(0.0, state_per_seq_b)
    else:
        w_base = pool.hbm_weights_gb * UNIT_GIGA
        state_bytes = pool.hbm_state_gb * UNIT_GIGA
    hbm_limit_b = pool.hbm_limit_gb * UNIT_GIGA
    cores_per_chip = (
        chip.cores_per_chip
        if chip is not None
        else (
            get_b_kv_parts.cores_per_chip
            if isinstance(get_b_kv_parts, _KvPartsLookup)
            else DEFAULT_CORES_PER_CHIP
        )
    )
    num_cores = max(1, pool.chips_per_instance * cores_per_chip)
    offload_core_b = float(pool.kv_offload_gb) * UNIT_GIBI / float(num_cores)

    if b_kv_phys_core > 0.0:
        fixed_res_b = float(max(0, req.b_res_fixed)) * fixed_kv_b
        avail_hbm_b = max(0.0, hbm_limit_b - w_base - state_bytes - fixed_res_b)
        cap_hbm = avail_hbm_b / b_kv_phys_core
        offload_tokens = (
            (offload_core_b / offload_lin_b if offload_lin_b > 0.0 else math.inf)
            if offload_core_b > 0.0
            else 0.0
        )
        if working_set_tokens > 0.0:
            cap_total = cap_hbm + offload_tokens
            cap_ratio = min(1.0, max(0.0, cap_total / max(1.0, working_set_tokens)))
        else:
            cap_ratio = 1.0
        hbm_ratio = (
            min(1.0, max(0.0, cap_hbm / max(1.0, working_set_tokens)))
            if working_set_tokens > 0.0
            else 1.0
        )
        return (cap_ratio, hbm_ratio, offload_lin_b, offload_fix_b)

    if fixed_kv_b > 0.0:
        working_set_seqs = max(0.0, scenario.kv_working_set_turns) * float(
            max(0, req.working_set_batch)
        )
        avail_hbm_b = max(0.0, hbm_limit_b - w_base - state_bytes)
        cap_seqs_hbm = avail_hbm_b / fixed_kv_b
        offload_seqs = (
            (offload_core_b / offload_fix_b if offload_fix_b > 0.0 else math.inf)
            if offload_core_b > 0.0
            else 0.0
        )
        cap_seqs_tot = cap_seqs_hbm + offload_seqs
        if working_set_seqs > 0.0:
            cap_ratio = min(1.0, max(0.0, cap_seqs_tot / max(1.0, working_set_seqs)))
            hbm_ratio = min(1.0, max(0.0, cap_seqs_hbm / max(1.0, working_set_seqs)))
        else:
            cap_ratio = 1.0
            hbm_ratio = 1.0
        return (cap_ratio, hbm_ratio, 0.0, offload_fix_b)

    return (1.0, 1.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class _KvLookupOptions:
    """Optional flags governing speculative and host-offloaded KV lookup."""

    include_mtp_kv: bool = False
    host_table_residency: HostTableResidency = "auto"
    kv_offload_enabled: bool = False


class _KvPartsLookup:
    """Memoized physical linear, fixed-window, and PP static HBM lookup."""

    def __init__(
        self,
        geometry: ModelGeometry,
        dtypes: Dtypes,
        chip: ChipSpec,
        options: _KvLookupOptions | None = None,
    ) -> None:
        """Initialize lookup context and empty per-pool KV caches."""
        resolved = options or _KvLookupOptions()
        self._geometry = geometry
        self._dtypes = dtypes
        self._chip = chip
        self._include_mtp_kv = resolved.include_mtp_kv
        self._host_table_residency = resolved.host_table_residency
        self._kv_offload_enabled = resolved.kv_offload_enabled
        self.cores_per_chip = chip.cores_per_chip
        self._cache: dict[
            tuple[int, int, int, int, str, tuple[int, ...] | None, int],
            tuple[float, float],
        ] = {}
        self._offload_cache: dict[
            tuple[int, int, int, int, str, tuple[int, ...] | None, int],
            tuple[float, float],
        ] = {}
        self._static_cache: dict[
            tuple[object, ...],
            tuple[float, float] | None,
        ] = {}

    def __call__(self, pool: PoolMeshPlan, ctx_len: int) -> tuple[float, float]:
        """Return cached (linear_kv_per_token_bytes, fixed_window_kv_bytes)."""
        kv_cache_key = (
            pool.tp,
            pool.pp,
            pool.pcp,
            pool.kv_split,
            pool.residual,
            pool.pp_layer_partition,
            ctx_len,
        )
        cached_value = self._cache.get(kv_cache_key)
        if cached_value is None:
            cached_value = _kv_parts_for_pool(
                self._geometry,
                self._dtypes,
                self._chip,
                pool,
                (ctx_len, self._include_mtp_kv, False),
            )
            self._cache[kv_cache_key] = cached_value
        return cached_value

    def offload_kv_parts(self, pool: PoolMeshPlan, ctx_len: int) -> tuple[float, float]:
        """Return host-offload (linear_per_tok, fixed_per_seq) honoring draft skip."""
        hbm_lin, hbm_fix = self(pool, ctx_len)
        draft = self._geometry.draft
        if not (
            self._include_mtp_kv
            and self._kv_offload_enabled
            and draft is not None
            and draft.skip_draft_kv_on_offload
        ):
            return (hbm_lin, hbm_fix)
        kv_cache_key = (
            pool.tp,
            pool.pp,
            pool.pcp,
            pool.kv_split,
            pool.residual,
            pool.pp_layer_partition,
            ctx_len,
        )
        cached = self._offload_cache.get(kv_cache_key)
        if cached is not None:
            return cached
        result = _kv_parts_for_pool(
            self._geometry,
            self._dtypes,
            self._chip,
            pool,
            (ctx_len, self._include_mtp_kv, True),
        )
        self._offload_cache[kv_cache_key] = result
        return result

    def stage_static_bytes(
        self, pool: PoolMeshPlan, ctx_len: int
    ) -> tuple[float, float] | None:
        """Return cached (max_stage_weights_b, max_stage_state_per_seq_b) for PP>1."""
        if pool.pp <= 1:
            return None
        cache_key: tuple[object, ...] = (
            pool.tp,
            pool.dp,
            pool.ep,
            pool.pp,
            pool.pcp,
            pool.kv_split,
            pool.residual,
            pool.moe_dispatch,
            pool.mesh_axes,
            pool.pp_layer_partition,
            ctx_len,
        )
        if cache_key in self._static_cache:
            return self._static_cache[cache_key]
        pp_part = _resolve_pp_partition(pool, self._geometry.num_layers)
        if pp_part is None:
            self._static_cache[cache_key] = None
            return None
        par_k = _pool_parallel(pool, None, default_ranks=self._chip.cores_per_chip)
        per_stage = pp_stage_per_stage_breakdowns(
            self._geometry,
            self._dtypes,
            par_k,
            (ctx_len, 1),
            pp_part,
            options=PpStageOptions(
                include_mtp_kv=self._include_mtp_kv,
                host_table_residency=self._host_table_residency,
                kv_offload_enabled=self._kv_offload_enabled,
            ),
            chip=self._chip,
        )
        result = (
            max(stage_bd.weights for stage_bd in per_stage),
            max(stage_bd.state for stage_bd in per_stage),
        )
        self._static_cache[cache_key] = result
        return result


def _resolve_pool_batches(
    pool: PoolMeshPlan,
    concurrency: int,
) -> tuple[int, int, int]:
    """Return (dp_instances, local_batch, resident_batch_cap) using HBM capacity."""
    dp_instances = max(1, pool.instances * max(1, pool.dp))
    local_batch = max(1, math.ceil(concurrency / dp_instances))
    # resident_batch_cap stores the HBM-clamped capacity cap, not operating batch.
    resident_batch_cap = (
        pool.resident_batch_cap if pool.resident_batch_cap is not None else local_batch
    )
    return (dp_instances, local_batch, resident_batch_cap)


def _pcie_offload_slope(pcie_bytes_per_token: float, chip: ChipSpec) -> float:
    """Return per-core PCIe read seconds per spilled token-byte, or 0.0."""
    pcie_core_bw = chip.pcie_bw / float(max(1, chip.cores_per_chip))
    has_pcie = (
        pcie_bytes_per_token > 0.0
        and pcie_core_bw > 0.0
        and math.isfinite(pcie_core_bw)
    )
    return (pcie_bytes_per_token / pcie_core_bw) if has_pcie else 0.0


def _pcie_offload_slopes(
    lin_kv_bytes: float,
    fixed_kv_bytes: float,
    chip: ChipSpec,
) -> tuple[float, float]:
    """Return (linear_slope_s_per_tok, fixed_slope_s_per_seq) for host offload."""
    lin_slope = _pcie_offload_slope(lin_kv_bytes, chip)
    fixed_slope = (
        _pcie_offload_slope(fixed_kv_bytes, chip)
        if (lin_kv_bytes <= 0.0 and fixed_kv_bytes > 0.0)
        else 0.0
    )
    return (lin_slope, fixed_slope)


@dataclass(frozen=True, slots=True)
class _MixedKvGeometry:
    """Shared KV capacity ratios, PCIe slopes, and batch sizing for mixed pool."""

    decode_pool: PoolMeshPlan
    decode_dp_instances: int
    local_batch: int
    resident_batch: int
    cap_ratio: float
    hbm_ratio: float
    pcie_slope: float
    pcie_fixed_slope: float


def _build_mixed_kv_geometry(
    point: ParetoPoint,
    scenario: TrafficScenario,
    chip: ChipSpec,
    get_b_kv_parts: Callable[[PoolMeshPlan, int], tuple[float, float]],
) -> _MixedKvGeometry:
    """Compute mixed-pool batches, KV ratios, and PCIe slopes for sweep/prune."""
    decode_pool = point.decode_pool
    decode_dp_instances, local_batch, resident_batch = _resolve_pool_batches(
        decode_pool, point.concurrency
    )
    req = _SweepKvRequest(
        pool=decode_pool,
        working_set_batch=local_batch,
        ctx_len=max(1, scenario.isl + scenario.osl),
        b_res_fixed=resident_batch,
        kv_cap_tokens=point.kv_cache_capacity_tokens,
    )
    cap_ratio, hbm_ratio, lin_kv_b, fixed_kv_b = _calc_sweep_kv_ratios(
        req, scenario, get_b_kv_parts, chip
    )
    pcie_slope, pcie_fixed_slope = _pcie_offload_slopes(lin_kv_b, fixed_kv_b, chip)
    return _MixedKvGeometry(
        decode_pool=decode_pool,
        decode_dp_instances=decode_dp_instances,
        local_batch=local_batch,
        resident_batch=resident_batch,
        cap_ratio=cap_ratio,
        hbm_ratio=hbm_ratio,
        pcie_slope=pcie_slope,
        pcie_fixed_slope=pcie_fixed_slope,
    )


@dataclass(frozen=True, slots=True)
class _DisaggCandGeometry:
    """Shared KV, interconnect, and decode timing for disaggregated pairs."""

    prefill_pool: PoolMeshPlan
    decode_pool: PoolMeshPlan
    prefill_dp_instances: int
    decode_dp_instances: int
    resident_batch: int
    pref_cap_ratio: float
    pref_hbm_ratio: float
    pref_pcie_slope: float
    pref_pcie_fixed_slope: float
    dec_cap_ratio: float
    dec_hbm_ratio: float
    dec_pcie_slope: float
    dec_pcie_fixed_slope: float
    has_dcn: bool
    min_instance_chips: int
    min_pool_chips: int
    decode_duration_s: float
    rate_d: float
    est_interactivity_tok_s: float
    tpot_ok: bool


def _build_disagg_cand_geometry(
    point: ParetoPoint,
    scenario: TrafficScenario,
    chip: ChipSpec,
    get_b_kv_parts: Callable[[PoolMeshPlan, int], tuple[float, float]],
    *,
    sf_dec_s: float | None = None,
) -> _DisaggCandGeometry:
    """Compute disaggregated KV ratios, interconnect caps, and decode timing."""
    prefill_pool = point.prefill_pool
    if prefill_pool is None:
        msg = "Disaggregated point missing prefill_pool"
        raise RuntimeError(msg)
    decode_pool = point.decode_pool
    decode_dp_instances, local_batch, resident_batch = _resolve_pool_batches(
        decode_pool, point.concurrency
    )
    prefill_dp_instances = max(1, prefill_pool.instances * max(1, prefill_pool.dp))
    working_set_prefill = max(1, math.ceil(point.concurrency / prefill_dp_instances))
    pref_req = _SweepKvRequest(
        pool=prefill_pool,
        working_set_batch=working_set_prefill,
        ctx_len=max(1, scenario.isl),
        b_res_fixed=1,
        kv_cap_tokens=None,
    )
    pref_cap_ratio, pref_hbm_ratio, pref_lin_kv_b, pref_fixed_kv_b = (
        _calc_sweep_kv_ratios(pref_req, scenario, get_b_kv_parts, chip)
    )
    pref_pcie_slope, pref_pcie_fixed_slope = _pcie_offload_slopes(
        pref_lin_kv_b, pref_fixed_kv_b, chip
    )
    dec_req = _SweepKvRequest(
        pool=decode_pool,
        working_set_batch=local_batch,
        ctx_len=max(1, scenario.isl + scenario.osl),
        b_res_fixed=resident_batch,
        kv_cap_tokens=point.kv_cache_capacity_tokens,
    )
    dec_cap_ratio, dec_hbm_ratio, dec_lin_kv_b, dec_fixed_kv_b = _calc_sweep_kv_ratios(
        dec_req, scenario, get_b_kv_parts, chip
    )
    dec_pcie_slope, dec_pcie_fixed_slope = _pcie_offload_slopes(
        dec_lin_kv_b, dec_fixed_kv_b, chip
    )
    effective_accept_len = max(1.0, scenario.accept_len)
    decode_step_s = (
        sf_dec_s
        if sf_dec_s is not None
        else point.est_tpot_ms * (effective_accept_len * UNIT_MILLI)
    )
    dec_steps = float(max(0, scenario.osl - 1)) / effective_accept_len
    decode_duration_s = dec_steps * decode_step_s
    conc_f = float(point.concurrency)
    decode_resident_capacity = float(resident_batch * decode_dp_instances)
    eff_hit_d = scenario.prefix_hit_rate * dec_cap_ratio
    pcie_d_s = max(0.0, eff_hit_d - scenario.prefix_hit_rate * dec_hbm_ratio) * (
        float(scenario.isl) * dec_pcie_slope + dec_pcie_fixed_slope
    )
    if dec_steps <= 0.0:
        rate_d = (
            float(decode_dp_instances) / max(_RATE_EPS, pcie_d_s)
            if pcie_d_s > 0.0
            else math.inf
        )
    else:
        rate_d = min(conc_f, decode_resident_capacity) / max(
            _RATE_EPS, decode_duration_s + float(resident_batch) * pcie_d_s
        )
    est_tpot_ms = decode_step_s * (UNIT_MILLIS_PER_SECOND / effective_accept_len)
    est_interactivity_tok_s = UNIT_MILLIS_PER_SECOND / max(_TPOT_EPS, est_tpot_ms)
    tpot_ok = scenario.tpot_slo_ms is None or est_tpot_ms <= scenario.tpot_slo_ms
    has_dcn = chip.dcn_bw > 0.0 and math.isfinite(chip.dcn_bw)
    min_instance_chips = max(
        1, min(prefill_pool.chips_per_instance, decode_pool.chips_per_instance)
    )
    min_pool_chips = min(
        prefill_pool.instances * prefill_pool.chips_per_instance,
        decode_pool.instances * decode_pool.chips_per_instance,
    )
    return _DisaggCandGeometry(
        prefill_pool=prefill_pool,
        decode_pool=decode_pool,
        prefill_dp_instances=prefill_dp_instances,
        decode_dp_instances=decode_dp_instances,
        resident_batch=resident_batch,
        pref_cap_ratio=pref_cap_ratio,
        pref_hbm_ratio=pref_hbm_ratio,
        pref_pcie_slope=pref_pcie_slope,
        pref_pcie_fixed_slope=pref_pcie_fixed_slope,
        dec_cap_ratio=dec_cap_ratio,
        dec_hbm_ratio=dec_hbm_ratio,
        dec_pcie_slope=dec_pcie_slope,
        dec_pcie_fixed_slope=dec_pcie_fixed_slope,
        has_dcn=has_dcn,
        min_instance_chips=min_instance_chips,
        min_pool_chips=min_pool_chips,
        decode_duration_s=decode_duration_s,
        rate_d=rate_d,
        est_interactivity_tok_s=est_interactivity_tok_s,
        tpot_ok=tpot_ok,
    )


def _eval_mixed_sweep_cand(
    point: ParetoPoint,
    scenario: TrafficScenario,
    chip: ChipSpec,
    get_b_kv_parts: Callable[[PoolMeshPlan, int], tuple[float, float]],
) -> tuple[tuple[object, ...], float, float]:
    """Evaluate mixed candidate constraints and sort keys for sweep pruning."""
    geom = _build_mixed_kv_geometry(point, scenario, chip, get_b_kv_parts)
    mixed_group_key = (
        *_pool_sig(geom.decode_pool),
        geom.decode_pool.pp_layer_partition,
        geom.resident_batch,
        round(geom.cap_ratio, _KEY_ROUND_DIGITS),
        round(geom.hbm_ratio, _KEY_ROUND_DIGITS),
        geom.decode_pool.kv_offload_gb,
        geom.decode_pool.hbm_weights_gb,
        point.concurrency,
    )
    overflow_ratio = (
        max(0.0, (float(geom.local_batch) / float(max(1, geom.resident_batch))) - 1.0)
        if scenario.ttft_slo_ms is not None
        else 0.0
    )
    return (mixed_group_key, point.output_throughput_per_chip, overflow_ratio)


def _eval_disagg_sweep_cand(
    point: ParetoPoint,
    scenario: TrafficScenario,
    chip: ChipSpec,
    get_b_kv_parts: Callable[[PoolMeshPlan, int], tuple[float, float]],
) -> tuple[tuple[object, ...], float, float, float, float]:
    """Evaluate disaggregated candidate constraints and sort keys for sweep pruning."""
    geom = _build_disagg_cand_geometry(point, scenario, chip, get_b_kv_parts)
    chips_f = float(point.total_chips)
    seq_tok = float(scenario.osl)
    prefill_cap = float(geom.prefill_dp_instances) * seq_tok / chips_f
    decode_tput_cap = geom.rate_d * seq_tok / chips_f
    concurrency_per_chip = float(point.concurrency) / chips_f
    disagg_group_key = (
        *_single_instance_pool_sig(geom.prefill_pool),
        geom.prefill_pool.pp_layer_partition,
        *_single_instance_pool_sig(geom.decode_pool),
        geom.decode_pool.pp_layer_partition,
        geom.resident_batch,
        geom.pref_cap_ratio,
        geom.dec_cap_ratio,
        (geom.min_instance_chips, geom.min_pool_chips, geom.has_dcn),
        (geom.pref_pcie_slope, geom.pref_pcie_fixed_slope, geom.pref_hbm_ratio),
        (geom.dec_pcie_slope, geom.dec_pcie_fixed_slope, geom.dec_hbm_ratio),
        geom.tpot_ok,
        geom.decode_duration_s,
        (
            point.concurrency
            if (
                scenario.ttft_slo_ms is not None
                or scenario.think_time_s is not None
                or scenario.tpot_slo_ms is not None
            )
            else 0
        ),
    )
    return (
        disagg_group_key,
        prefill_cap,
        decode_tput_cap,
        concurrency_per_chip,
        geom.est_interactivity_tok_s,
    )


def _pareto_prune_mixed(
    mixed_groups: dict[tuple[object, ...], list[tuple[float, float, int, ParetoPoint]]],
) -> list[tuple[int, ParetoPoint]]:
    """Filter mixed candidates by minimum latency overhead."""
    kept: list[tuple[int, ParetoPoint]] = []
    for m_items in mixed_groups.values():
        m_items.sort(key=lambda item: (item[0], item[1], item[2]))
        min_over = math.inf
        for _neg_prim, over, idx, point in m_items:
            if over < min_over:
                min_over = over
                kept.append((idx, point))
    return kept


def _pareto_prune_disagg_3d(
    d_items: list[tuple[float, float, float, float, int, int, ParetoPoint]],
) -> list[tuple[int, ParetoPoint]]:
    """Filter disaggregated candidates across capacity and interactivity frontier."""
    pareto_3d: list[tuple[int, float, float, float, float]] = []
    kept: list[tuple[int, ParetoPoint]] = []
    for neg_p, neg_d, neg_c, neg_i, chips, idx, point in d_items:
        p_cap, tput_d, c_cap, inter = -neg_p, -neg_d, -neg_c, -neg_i
        dominated = any(
            prefill_cap_k >= p_cap
            and decode_cap_k >= tput_d
            and conc_cap_k >= c_cap
            and inter_k >= inter
            and chips_k <= chips
            for chips_k, prefill_cap_k, decode_cap_k, conc_cap_k, inter_k in pareto_3d
        )
        if not dominated:
            kept.append((idx, point))
            pareto_3d.append((chips, p_cap, tput_d, c_cap, inter))
    return kept


def _pareto_prune_sweep(
    mixed_groups: dict[tuple[object, ...], list[tuple[float, float, int, ParetoPoint]]],
    disagg_groups: dict[
        tuple[object, ...],
        list[tuple[float, float, float, float, int, int, ParetoPoint]],
    ],
) -> tuple[ParetoPoint, ...]:
    """Filter candidate groups using exact multi-dimensional Pareto dominance."""
    kept = _pareto_prune_mixed(mixed_groups)
    for d_items in disagg_groups.values():
        d_items.sort(key=lambda item: item[:6])
        kept.extend(_pareto_prune_disagg_3d(d_items))
    kept.sort(key=lambda item: item[0])
    return tuple(point for _idx, point in kept)


def prune_sweep_candidates(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    cands: Sequence[ParetoPoint],
) -> tuple[ParetoPoint, ...]:
    """Prune candidates strictly dominated across every prefix hit rate in [0, 1]."""
    if len(cands) <= 1:
        return tuple(cands)
    include_mtp_kv = resolve_spec_k(geometry, scenario) > 0
    get_b_kv_parts = _KvPartsLookup(
        geometry,
        dtypes,
        chip,
        _KvLookupOptions(
            include_mtp_kv=include_mtp_kv,
            host_table_residency=scenario.host_table_residency,
            kv_offload_enabled=scenario.kv_offload_gb > 0.0,
        ),
    )

    mixed_groups: dict[
        tuple[object, ...], list[tuple[float, float, int, ParetoPoint]]
    ] = {}
    disagg_groups: dict[
        tuple[object, ...],
        list[tuple[float, float, float, float, int, int, ParetoPoint]],
    ] = {}

    for idx, point in enumerate(cands):
        if point.mode == "mixed":
            mixed_group_key, tput, over = _eval_mixed_sweep_cand(
                point, scenario, chip, get_b_kv_parts
            )
            mixed_groups.setdefault(mixed_group_key, []).append(
                (-tput, over, idx, point)
            )
        else:
            disagg_group_key, p_cap, tput_d, c_cap, inter = _eval_disagg_sweep_cand(
                point, scenario, chip, get_b_kv_parts
            )
            disagg_groups.setdefault(disagg_group_key, []).append(
                (-p_cap, -tput_d, -c_cap, -inter, point.total_chips, idx, point)
            )

    return _pareto_prune_sweep(mixed_groups, disagg_groups)


def _best_frontier_winner(
    scored: list[tuple[float, float, int, ParetoPoint]],
    sort_by: SortBy = "throughput",
) -> ParetoPoint:
    """Pick deterministic frontier winner with total-order structural tie-break."""
    if sort_by == "interactivity":
        ordered = sorted(
            scored,
            key=lambda candidate: (
                -candidate[0],
                -candidate[1],
                -candidate[2],
                _point_struct_key(candidate[3]),
            ),
        )
        best_inter = -1.0
        best_point = ordered[0][3]
        for _tput, inter, _neg_chips, point in ordered:
            if inter > best_inter * _WINNER_TIE_TOL:
                best_inter = inter
                best_point = point
        return best_point
    ordered = sorted(
        scored,
        key=lambda candidate: (
            -candidate[1],
            -candidate[0],
            -candidate[2],
            _point_struct_key(candidate[3]),
        ),
    )
    best_tput = -1.0
    best_point = ordered[0][3]
    for tput, _inter, _neg_chips, point in ordered:
        if tput > best_tput * _WINNER_TIE_TOL:
            best_tput = tput
            best_point = point
    return best_point


def _primary_metric(
    cand: tuple[float, float, int, ParetoPoint],
    sort_by: SortBy,
) -> float:
    """Return active primary ranking metric (throughput or interactivity)."""
    return cand[1] if sort_by == "interactivity" else cand[0]


def _record_grid_candidate(
    state: CandidateState,
    cand: tuple[float, float, int, ParetoPoint],
    *,
    verdict: SloVerdict,
    sort_by: SortBy = "throughput",
) -> None:
    """Record candidate into meets, undecided, or ruled-out frontier bucket."""
    primary = _primary_metric(cand, sort_by)
    if verdict == SLO_VERDICT_ESTIMATE_MEETS:
        if primary * _TOL_BAND >= state.max_meets:
            state.max_meets = max(state.max_meets, primary)
            state.near_meets.append(cand)
    elif verdict == SLO_VERDICT_UNDECIDED:
        if not state.near_meets and primary * _TOL_BAND >= state.max_undecided:
            state.max_undecided = max(state.max_undecided, primary)
            state.near_undecided.append(cand)
    elif (
        not state.near_meets
        and not state.near_undecided
        and primary * _TOL_BAND >= state.max_ruled
    ):
        state.max_ruled = max(state.max_ruled, primary)
        state.near_ruled.append(cand)


@dataclass(frozen=True, slots=True)
class _GridVerdictInput:
    """Modeled estimates and per-hit-rate physical bounds for sweep verdict."""

    concurrency: int
    est_ttft_ms: float
    est_tpot_ms: float
    bound_ttft_ms: float
    envelope_ttft_ms: float
    bound_tpot_ms: float
    envelope_tpot_ms: float
    capacity_rate_bound: float
    use_envelope: bool


def _classify_grid_verdict(
    scenario: TrafficScenario,
    verdict_in: _GridVerdictInput,
) -> SloVerdict:
    """Classify sweep candidate into meets, undecided, or ruled-out SLO tier."""
    bridge = _solver_bridge()
    active_bound_ttft = (
        verdict_in.envelope_ttft_ms
        if verdict_in.use_envelope
        else verdict_in.bound_ttft_ms
    )
    active_bound_tpot = (
        verdict_in.envelope_tpot_ms
        if verdict_in.use_envelope
        else verdict_in.bound_tpot_ms
    )
    verdict = bridge.resolve_slo_verdict(
        scenario,
        verdict_in.est_ttft_ms,
        verdict_in.est_tpot_ms,
        active_bound_ttft,
        active_bound_tpot,
    )
    return bridge.apply_capacity_ceiling_verdict(
        scenario,
        verdict,
        concurrency=verdict_in.concurrency,
        pool_capacity_req_s=verdict_in.capacity_rate_bound,
    )


def _ctx_for_hit_rate(
    eval_context: _GridEvalContext,
    hit_rate: float,
) -> _SolveContext:
    """Return shallow _SolveContext for hit_rate sharing memoized step/KV caches."""
    cached = eval_context.hit_contexts.get(hit_rate)
    if cached is not None:
        return cached
    base_ctx = eval_context.solve_ctx
    if hit_rate == base_ctx.scenario.prefix_hit_rate:
        eval_context.hit_contexts[hit_rate] = base_ctx
        return base_ctx
    scen_h = replace(base_ctx.scenario, prefix_hit_rate=hit_rate)
    eff_isl_h = max(1, math.ceil((1.0 - hit_rate) * scen_h.isl))
    n_chunks_h = max(1, math.ceil(eff_isl_h / max(1, scen_h.prefill_chunk)))
    ctx_h = _solver_bridge().solve_context(
        geometry=base_ctx.geometry,
        dtypes=base_ctx.dtypes,
        chip=base_ctx.chip,
        scenario=scen_h,
        mode=base_ctx.mode,
        max_chips=base_ctx.max_chips,
        max_instances=base_ctx.max_instances,
        hbm_reserve_gb=base_ctx.hbm_reserve_gb,
        hbm_limit_b=base_ctx.hbm_limit_b,
        hbm_limit_gb=base_ctx.hbm_limit_gb,
        effective_accept_len=base_ctx.effective_accept_len,
        spec_k=base_ctx.spec_k,
        ctx_full=base_ctx.ctx_full,
        ctx_mid=base_ctx.ctx_mid,
        eff_isl=eff_isl_h,
        n_chunks=n_chunks_h,
        c_max=base_ctx.c_max,
        shared_prefix_tokens=shared_prefix_tokens(scen_h),
        collective_latency_s=base_ctx.collective_latency_s,
        sort_by=base_ctx.sort_by,
        activation_model=base_ctx.activation_model,
        decode_cache=base_ctx.decode_cache,
        step_cache=base_ctx.step_cache,
        kv_fit_cache=base_ctx.kv_fit_cache,
        xfer_cache=base_ctx.xfer_cache,
    )
    eval_context.hit_contexts[hit_rate] = ctx_h
    return ctx_h


def _pref_for_hit_rate(
    eval_context: _GridEvalContext,
    ctx_h: _SolveContext,
    prefill_pool_id: int,
    pref_base: _PrefillOption,
    hit_rate: float,
) -> _PrefillOption:
    """Return cached _PrefillOption with step-floor TTFT updated for hit_rate."""
    if hit_rate == eval_context.solve_ctx.scenario.prefix_hit_rate:
        return pref_base
    key = (hit_rate, prefill_pool_id)
    cached = eval_context.pref_opts_by_hit.get(key)
    if cached is not None:
        return cached
    bridge = _solver_bridge()
    timing = bridge.prefill_chunk_timing(
        ctx_h,
        (pref_base.topology, pref_base.parallel),
        hit_rate,
        pp_part=pref_base.pp_stage_partition,
    )
    pf = bridge.prefill_stage_step_floor(
        ctx_h,
        pref_base.topology,
        pref_base.parallel,
        hit_rate,
        pref_base.pp_stage_partition,
    )
    pref_h = replace(
        pref_base,
        ttft_ms=timing.ttft_s * UNIT_MILLIS_PER_SECOND,
        floor_ttft_ms=pf.hard_floor_s * UNIT_MILLIS_PER_SECOND,
        envelope_ttft_ms=pf.envelope_floor_s * UNIT_MILLIS_PER_SECOND,
        rate_p=timing.rate_per_s,
        binding=timing.binding,
    )
    eval_context.pref_opts_by_hit[key] = pref_h
    return pref_h


def _dec_for_hit_rate(
    eval_context: _GridEvalContext,
    ctx_h: _SolveContext,
    decode_pool_id: int,
    dec_base: _DisaggDecodeState,
    hit_rate: float,
) -> _DisaggDecodeState:
    """Return cached _DisaggDecodeState with physical batch cap updated for hit_rate."""
    if hit_rate == eval_context.solve_ctx.scenario.prefix_hit_rate:
        return dec_base
    key = (hit_rate, decode_pool_id)
    cached = eval_context.dec_states_by_hit.get(key)
    if cached is not None:
        return cached
    phys_cap_h = max(
        dec_base.b_hbm_max,
        _solver_bridge().steady_state_batch_cap_phys(
            ctx_h, dec_base.parallel, dec_base.pp_stage_partition
        ),
    )
    dec_h = replace(dec_base, physical_batch_cap=phys_cap_h)
    eval_context.dec_states_by_hit[key] = dec_h
    return dec_h


def _mixed_pure_decode_upper_bound(
    meta: MixedCandidateMeta,
    hit_rate: float,
    scenario: TrafficScenario,
    eval_context: _GridEvalContext,
) -> float | None:
    """Return sound pure-decode throughput upper bound for PP=1 without offload."""
    if (
        meta.d_pool.kv_offload_gb > 0.0
        or eval_context.dec_steps <= 0.0
        or meta.d_pool.pp != 1
    ):
        return None
    eff_isl = max(1, math.ceil((1.0 - hit_rate) * scenario.isl))
    num_chunks = max(1, math.ceil(eff_isl / max(1, eval_context.prefill_chunk)))
    decode_dp_instances = max(1, meta.d_pool.instances * max(1, meta.d_pool.dp))
    max_res_batch = min(
        meta.b_hbm_max,
        max(1, math.ceil(meta.conc_f / float(decode_dp_instances))),
    )
    dec_per_res = eval_context.dec_steps / float(max(1, max_res_batch))
    if dec_per_res < float(num_chunks):
        return None
    shared_tok = round(hit_rate * scenario.isl)
    sf_dec_ub, _ = eval_context.get_dec_sf(meta.decode_pool_id, 1, shared_tok)
    t_dec_ub = eval_context.dec_steps * sf_dec_ub
    x_cap_ub = float(decode_dp_instances * max_res_batch) / max(_RATE_EPS, t_dec_ub)
    think_floor = 0.0 if eval_context.think_s is None else eval_context.think_s
    rate_ub = min(x_cap_ub, meta.conc_f / max(_RATE_EPS, t_dec_ub + think_floor))
    return rate_ub * float(scenario.osl) * meta.inv_chips


def _mixed_phys_cap_for_hit(
    eval_context: _GridEvalContext,
    ctx_h: _SolveContext,
    meta: MixedCandidateMeta,
    hit_rate: float,
) -> int:
    """Return cached physical batch cap for one mixed pool and prefix hit rate."""
    if hit_rate == eval_context.solve_ctx.scenario.prefix_hit_rate:
        return meta.bounds.physical_batch_cap
    key = (hit_rate, meta.decode_pool_id)
    cached = eval_context.phys_caps_by_hit.get(key)
    if cached is not None:
        return cached
    topology, parallel, _ = eval_context.pool_plans[meta.decode_pool_id]
    if topology is None:
        msg = f"Missing topology for mixed pool {meta.d_pool.topology!r}"
        raise ValueError(msg)
    phys_cap_h = max(
        meta.b_hbm_max,
        _solver_bridge().steady_state_batch_cap_phys(
            ctx_h, parallel, meta.bounds.pp_stage_partition
        ),
    )
    eval_context.phys_caps_by_hit[key] = phys_cap_h
    return phys_cap_h


def _mixed_sf_ttft_for_hit(
    eval_context: _GridEvalContext,
    ctx_h: _SolveContext,
    meta: MixedCandidateMeta,
    hit_rate: float,
) -> StepFloor:
    """Return cached prefill stage step floor for one mixed pool and hit rate."""
    if hit_rate == eval_context.solve_ctx.scenario.prefix_hit_rate:
        return meta.bounds.sf_ttft
    key = (hit_rate, meta.decode_pool_id)
    cached = eval_context.sf_ttft_by_hit.get(key)
    if cached is not None:
        return cached
    topology, parallel, _ = eval_context.pool_plans[meta.decode_pool_id]
    if topology is None:
        msg = f"Missing topology for mixed pool {meta.d_pool.topology!r}"
        raise ValueError(msg)
    sf_ttft_h = _solver_bridge().prefill_stage_step_floor(
        ctx_h,
        topology,
        parallel,
        hit_rate,
        meta.bounds.pp_stage_partition,
    )
    eval_context.sf_ttft_by_hit[key] = sf_ttft_h
    return sf_ttft_h


def _mixed_work_upper_bound(
    meta: MixedCandidateMeta,
    hit_rate: float,
    eval_context: _GridEvalContext,
) -> float:
    """Return sound work+concurrency upper bound on mixed out_tput for any layout."""
    ctx_h = _ctx_for_hit_rate(eval_context, hit_rate)
    topology, parallel, _ = eval_context.pool_plans[meta.decode_pool_id]
    if topology is None:
        msg = f"Missing topology for mixed pool {meta.d_pool.topology!r}"
        raise ValueError(msg)
    phys_cap_h = _mixed_phys_cap_for_hit(eval_context, ctx_h, meta, hit_rate)
    return _solver_bridge().mixed_output_throughput_upper_bound(
        ctx_h,
        topology,
        parallel,
        (meta.point.concurrency, meta.d_pool.instances),
        phys_cap_h,
    )


def _fast_verdict_if_estimate_meets(
    scenario: TrafficScenario,
    concurrency: int,
    est_metrics: tuple[float, float, float],
) -> SloVerdict | None:
    """Return ESTIMATE_MEETS without bound recomputation when estimate proves it."""
    est_ttft_ms, est_tpot_ms, rate_req_s = est_metrics
    ttft_ok = scenario.ttft_slo_ms is None or est_ttft_ms <= scenario.ttft_slo_ms
    tpot_ok = (
        not tpot_slo_applies(scenario.osl, scenario.tpot_slo_ms)
        or scenario.tpot_slo_ms is None
        or est_tpot_ms <= scenario.tpot_slo_ms
    )
    if not (ttft_ok and tpot_ok):
        return None
    cap_verdict = _solver_bridge().apply_capacity_ceiling_verdict(
        scenario,
        SLO_VERDICT_ESTIMATE_MEETS,
        concurrency=concurrency,
        pool_capacity_req_s=rate_req_s,
    )
    return (
        SLO_VERDICT_ESTIMATE_MEETS
        if cap_verdict == SLO_VERDICT_ESTIMATE_MEETS
        else None
    )


def _score_mixed_meta(
    meta: MixedCandidateMeta,
    hit_rate: float,
    eval_context: _GridEvalContext,
) -> tuple[tuple[float, float, int, ParetoPoint], float, SloVerdict]:
    """Evaluate mixed candidate scores, estimated TTFT, and verdict at hit_rate."""
    bridge = _solver_bridge()
    ctx_h = _ctx_for_hit_rate(eval_context, hit_rate)
    topology, parallel, _ = eval_context.pool_plans[meta.decode_pool_id]
    if topology is None:
        msg = f"Missing topology for mixed pool {meta.d_pool.topology!r}"
        raise ValueError(msg)
    bounds_h = meta.bounds
    if hit_rate != eval_context.solve_ctx.scenario.prefix_hit_rate:
        sf_ttft_h = _mixed_sf_ttft_for_hit(eval_context, ctx_h, meta, hit_rate)
        phys_cap_h = _mixed_phys_cap_for_hit(eval_context, ctx_h, meta, hit_rate)
        bounds_h = replace(
            meta.bounds, sf_ttft=sf_ttft_h, physical_batch_cap=phys_cap_h
        )
    est = bridge.evaluate_mixed_estimate(
        ctx_h,
        topology,
        parallel,
        (meta.point.concurrency, meta.d_pool.instances),
        bounds_h,
    )
    if est is None:
        return (
            (0.0, 0.0, meta.neg_chips, meta.point),
            math.inf,
            SLO_VERDICT_RULED_OUT,
        )
    fast_verdict = _fast_verdict_if_estimate_meets(
        ctx_h.scenario,
        meta.point.concurrency,
        (est.est_ttft_ms, est.est_tpot_ms, est.rate_req_s),
    )
    if fast_verdict is not None:
        return (
            (est.out_tput, est.interactivity, meta.neg_chips, meta.point),
            est.est_ttft_ms,
            fast_verdict,
        )
    mx_bounds_h = bridge.compute_mixed_bounds(
        ctx_h,
        topology,
        parallel,
        (meta.point.concurrency, meta.d_pool.instances),
        bounds_h,
    )
    verdict = _classify_grid_verdict(
        ctx_h.scenario,
        _GridVerdictInput(
            concurrency=meta.point.concurrency,
            est_ttft_ms=est.est_ttft_ms,
            est_tpot_ms=est.est_tpot_ms,
            bound_ttft_ms=mx_bounds_h.bound_ttft_ms,
            envelope_ttft_ms=mx_bounds_h.envelope_ttft_ms,
            bound_tpot_ms=mx_bounds_h.bound_tpot_ms,
            envelope_tpot_ms=mx_bounds_h.envelope_tpot_ms,
            capacity_rate_bound=mx_bounds_h.capacity_rate_bound,
            use_envelope=ctx_h.activation_model.prunes_on_envelope,
        ),
    )
    return (
        (est.out_tput, est.interactivity, meta.neg_chips, meta.point),
        est.est_ttft_ms,
        verdict,
    )


def _eval_one_mixed_meta(
    meta: MixedCandidateMeta,
    hit_rate: float,
    eval_context: _GridEvalContext,
) -> tuple[tuple[float, float, int, ParetoPoint], SloVerdict]:
    """Evaluate one mixed candidate at swept hit_rate via shared solver."""
    cand, _est_ttft_ms, verdict = _score_mixed_meta(meta, hit_rate, eval_context)
    return (cand, verdict)


def _shared_pair_caches(eval_context: _GridEvalContext) -> _DisaggPairCaches:
    """Return shared disaggregated pair caches for sweep evaluation."""
    if eval_context.pair_caches_box:
        return eval_context.pair_caches_box[0]
    pair_caches = _solver_bridge().disagg_pair_caches()
    eval_context.pair_caches_box.append(pair_caches)
    return pair_caches


def _score_disagg_resolved(
    item: DisaggTtftItem,
    resolved: tuple[
        _SolveContext, _DisaggDecodeState, _PrefillOption, _DisaggPairCaches
    ],
) -> tuple[tuple[float, float, int, ParetoPoint], float, SloVerdict]:
    """Evaluate disaggregated candidate scores, estimated TTFT, and verdict."""
    bridge = _solver_bridge()
    ctx_h, dec_h, pref_h, pair_caches = resolved
    est = bridge.evaluate_disagg_estimate(
        ctx_h,
        (dec_h, pref_h),
        item.target,
        pair_caches,
        with_floor=False,
    )
    if est is None:
        return (
            (0.0, 0.0, item.neg_chips, item.point),
            math.inf,
            SLO_VERDICT_RULED_OUT,
        )
    fast_verdict = _fast_verdict_if_estimate_meets(
        ctx_h.scenario,
        item.point.concurrency,
        (est.est_ttft_d_ms, est.est_tpot_ms, est.coupled_rate),
    )
    if fast_verdict is not None:
        return (
            (est.out_tput, est.interactivity, item.neg_chips, item.point),
            est.est_ttft_d_ms,
            fast_verdict,
        )
    d_bounds_h = bridge.evaluate_disagg_physics_bounds(
        ctx_h, dec_h, pref_h, item.target
    )
    verdict = _classify_grid_verdict(
        ctx_h.scenario,
        _GridVerdictInput(
            concurrency=item.point.concurrency,
            est_ttft_ms=est.est_ttft_d_ms,
            est_tpot_ms=est.est_tpot_ms,
            bound_ttft_ms=d_bounds_h.bound_ttft_ms,
            envelope_ttft_ms=d_bounds_h.envelope_ttft_ms,
            bound_tpot_ms=d_bounds_h.bound_tpot_ms,
            envelope_tpot_ms=d_bounds_h.envelope_tpot_ms,
            capacity_rate_bound=d_bounds_h.capacity_rate_bound,
            use_envelope=ctx_h.activation_model.prunes_on_envelope,
        ),
    )
    return (
        (est.out_tput, est.interactivity, item.neg_chips, item.point),
        est.est_ttft_d_ms,
        verdict,
    )


def _eval_one_disagg_resolved(
    item: DisaggTtftItem,
    resolved: tuple[
        _SolveContext, _DisaggDecodeState, _PrefillOption, _DisaggPairCaches
    ],
) -> tuple[tuple[float, float, int, ParetoPoint], SloVerdict]:
    """Evaluate one disaggregated candidate using pre-resolved hit-rate state."""
    cand, _est_ttft_ms, verdict = _score_disagg_resolved(item, resolved)
    return (cand, verdict)


def evaluate_crossover_candidates_detailed_at_hit_rate(
    hit_rate: float,
    pools: CrossoverPools,
    eval_context: _GridEvalContext,
) -> list[tuple[float, float, float, int, ParetoPoint, SloVerdict]]:
    """Return (tput, inter, ttft, neg_chips, point, verdict) across sweep pools."""
    ctx_h = _ctx_for_hit_rate(eval_context, hit_rate)
    pair_caches = _shared_pair_caches(eval_context)
    results: list[tuple[float, float, float, int, ParetoPoint, SloVerdict]] = []
    for item in pools.dis_items:
        dec_h = _dec_for_hit_rate(
            eval_context, ctx_h, item.decode_pool_id, item.dec_state, hit_rate
        )
        pref_h = _pref_for_hit_rate(
            eval_context, ctx_h, item.prefill_pool_id, item.pref_opt, hit_rate
        )
        (tput, inter, neg_chips, point), est_ttft_ms, verdict = _score_disagg_resolved(
            item, (ctx_h, dec_h, pref_h, pair_caches)
        )
        results.append((tput, inter, est_ttft_ms, neg_chips, point, verdict))
    for meta in pools.mix_meta:
        (tput, inter, neg_chips, point), est_ttft_ms, verdict = _score_mixed_meta(
            meta, hit_rate, eval_context
        )
        results.append((tput, inter, est_ttft_ms, neg_chips, point, verdict))
    return results


def evaluate_crossover_candidates_at_hit_rate(
    hit_rate: float,
    pools: CrossoverPools,
    eval_context: _GridEvalContext,
) -> list[tuple[float, float, int, ParetoPoint, bool]]:
    """Evaluate all mixed and disaggregated sweep candidates at one hit rate."""
    detailed = evaluate_crossover_candidates_detailed_at_hit_rate(
        hit_rate, pools, eval_context
    )
    return [
        (tput, inter, neg_chips, point, verdict == SLO_VERDICT_ESTIMATE_MEETS)
        for tput, inter, _est_ttft_ms, neg_chips, point, verdict in detailed
    ]


def _eval_grid_disagg_ttft(
    hit_rate: float,
    dis_items: Sequence[DisaggTtftItem],
    eval_context: _GridEvalContext,
    state: CandidateState,
) -> None:
    """Evaluate disaggregated candidates under prefix hit rate."""
    ctx_h = _ctx_for_hit_rate(eval_context, hit_rate)
    pair_caches = _shared_pair_caches(eval_context)
    pref_by_pool: dict[int, _PrefillOption] = {}
    dec_by_pool: dict[int, _DisaggDecodeState] = {}
    for item in dis_items:
        pref_id = item.prefill_pool_id
        pref_h = pref_by_pool.get(pref_id)
        if pref_h is None:
            pref_h = _pref_for_hit_rate(
                eval_context, ctx_h, pref_id, item.pref_opt, hit_rate
            )
            pref_by_pool[pref_id] = pref_h
        dec_id = item.decode_pool_id
        dec_h = dec_by_pool.get(dec_id)
        if dec_h is None:
            dec_h = _dec_for_hit_rate(
                eval_context, ctx_h, dec_id, item.dec_state, hit_rate
            )
            dec_by_pool[dec_id] = dec_h
        cand, verdict = _eval_one_disagg_resolved(
            item, (ctx_h, dec_h, pref_h, pair_caches)
        )
        _record_grid_candidate(
            state,
            cand,
            verdict=verdict,
            sort_by=eval_context.sort_by,
        )


def _layout_sig_tuple(
    point: ParetoPoint,
) -> tuple[tuple[object, ...], tuple[object, ...] | None, int]:
    """Return structural layout signature matching solver diversity rules."""
    return (
        _pool_sig(point.decode_pool),
        _pool_sig(point.prefill_pool) if point.prefill_pool else None,
        point.total_chips,
    )


def _derive_winner_range_and_crossover(
    scenario: TrafficScenario,
    plan: ServingPlan,
    winners: list[
        tuple[
            float,
            tuple[
                tuple[object, ...], tuple[object, ...] | None, int, float, ParetoPoint
            ],
        ]
    ],
) -> tuple[tuple[float, float] | None, float | None]:
    """Derive validity range and crossover hit rate for recommended plan."""
    if plan.recommended is None or not winners:
        return (None, None)
    base_hit_rate = round(float(scenario.prefix_hit_rate), _HIT_ROUND_DIGITS)
    base_idx = min(
        range(len(winners)), key=lambda i: abs(winners[i][0] - base_hit_rate)
    )
    base_sig = _layout_sig_tuple(plan.recommended)
    sigs = [
        (hit_rate, (d_sig, p_sig, chips))
        for hit_rate, (d_sig, p_sig, chips, _, _) in winners
    ]
    win_range: tuple[float, float] | None
    if sigs[base_idx][1] != base_sig:
        win_range = None
    else:
        lo_idx = base_idx
        while lo_idx > 0 and sigs[lo_idx - 1][1] == base_sig:
            lo_idx -= 1
        hi_idx = base_idx
        while hi_idx + 1 < len(sigs) and sigs[hi_idx + 1][1] == base_sig:
            hi_idx += 1
        win_range = (sigs[lo_idx][0], sigs[hi_idx][0])

    cross: float | None = None
    best_dist = math.inf
    for idx in range(len(sigs) - 1):
        hit_a, sig_a = sigs[idx]
        hit_b, sig_b = sigs[idx + 1]
        if sig_a != sig_b:
            mid = round(0.5 * (hit_a + hit_b), _HIT_ROUND_DIGITS)
            dist = abs(mid - base_hit_rate)
            if dist < best_dist:
                best_dist = dist
                cross = mid
    return (win_range, cross)


class _CrossoverOpts(TypedDict, total=False):
    """Keyword options for heuristic crossover planning."""

    activation_model: ExpertActivationModel | None
    collective_latency_s: float
    topologies: Mapping[str, SliceTopology] | Sequence[SliceTopology] | None
    sort_by: SortBy
    _base_context: _SolveContext | None
    _pair_caches: _DisaggPairCaches | None


class _SweepKwargs(TypedDict, total=False):
    """Optional keyword arguments for prefix-hit crossover sweep."""

    topologies: Mapping[str, SliceTopology] | Sequence[SliceTopology] | None
    _base_context: _SolveContext | None
    _pair_caches: _DisaggPairCaches | None


def _build_solve_context_for_crossover(
    model_spec: tuple[ModelGeometry, Dtypes, ChipSpec],
    scenario: TrafficScenario,
    cands: Sequence[ParetoPoint],
    opts: Mapping[str, object],
) -> _SolveContext:
    """Construct shared _SolveContext preserving candidate HBM limits and bounds."""
    geometry, dtypes, chip = model_spec
    bridge = _solver_bridge()
    base_ctx = opts.get("_base_context")
    if isinstance(base_ctx, bridge.solve_context):
        return base_ctx
    default_hbm_limit_b = max(
        0.0, float(chip.hbm_bytes) - DEFAULT_HBM_RESERVE_GB * UNIT_GIGA
    )
    hbm_limit_gb = (
        cands[0].decode_pool.hbm_limit_gb if cands else default_hbm_limit_b / UNIT_GIGA
    )
    hbm_limit_b = max(0.0, hbm_limit_gb * UNIT_GIGA)
    hbm_reserve_gb = max(0.0, (float(chip.hbm_bytes) - hbm_limit_b) / UNIT_GIGA)
    effective_accept_len = max(1.0, scenario.accept_len)
    spec_k = resolve_spec_k(geometry, scenario)
    eff_isl = max(1, math.ceil((1.0 - scenario.prefix_hit_rate) * scenario.isl))
    n_chunks = max(1, math.ceil(eff_isl / max(1, scenario.prefill_chunk)))
    c_max = max(
        max(scenario.concurrencies, default=1),
        max((point.concurrency for point in cands), default=1),
    )
    act_opt = opts.get("activation_model")
    activation_model = (
        act_opt
        if isinstance(act_opt, ExpertActivationModel)
        else ExpertActivationModel()
    )
    coll_opt = opts.get("collective_latency_s", 0.0)
    collective_latency_s = (
        float(coll_opt) if isinstance(coll_opt, (int, float)) else 0.0
    )
    sort_opt = opts.get("sort_by", "throughput")
    sort_by: SortBy = "interactivity" if sort_opt == "interactivity" else "throughput"
    return bridge.solve_context(
        geometry=geometry,
        dtypes=dtypes,
        chip=chip,
        scenario=scenario,
        mode="auto",
        max_chips=None,
        max_instances=None,
        hbm_reserve_gb=hbm_reserve_gb,
        hbm_limit_b=hbm_limit_b,
        hbm_limit_gb=hbm_limit_gb,
        effective_accept_len=effective_accept_len,
        spec_k=spec_k,
        ctx_full=scenario.isl + scenario.osl,
        ctx_mid=scenario.isl + scenario.osl // 2,
        eff_isl=eff_isl,
        n_chunks=n_chunks,
        c_max=c_max,
        shared_prefix_tokens=shared_prefix_tokens(scenario),
        collective_latency_s=collective_latency_s,
        sort_by=sort_by,
        activation_model=activation_model,
    )


class _CrossoverPlanner:
    """Precompute shared solver pool plans and metadata for crossover sweeps."""

    def __init__(
        self,
        geometry: ModelGeometry,
        dtypes: Dtypes,
        chip: ChipSpec,
        scenario: TrafficScenario,
        cands: Sequence[ParetoPoint] = (),
        **opts: Unpack[_CrossoverOpts],
    ) -> None:
        """Initialize shared _SolveContext and pool lookup caches."""
        self.geometry = geometry
        self.dtypes = dtypes
        self.chip = chip
        self.scenario = scenario
        self.activation_model = opts.get("activation_model") or ExpertActivationModel()
        self.collective_latency_s = float(opts.get("collective_latency_s", 0.0))
        self.sort_by: SortBy = opts.get("sort_by", "throughput")
        self.topo_map = _resolve_topo_map(chip, opts.get("topologies"))
        self.ctx_mid: int = scenario.isl + scenario.osl // 2
        self.shared_prefix_tokens: int = shared_prefix_tokens(scenario)
        self.effective_accept_len = max(1.0, scenario.accept_len)
        self.spec_k = resolve_spec_k(geometry, scenario)
        self.dec_steps = float(max(0, scenario.osl - 1)) / self.effective_accept_len
        self.think_s: float | None = scenario.think_time_s
        self.solve_ctx = _build_solve_context_for_crossover(
            (geometry, dtypes, chip), scenario, cands, opts
        )
        self.pool_ids: dict[tuple[object, ...], int] = {}
        self.pool_plans: list[
            tuple[SliceTopology | None, Parallel, tuple[int, ...] | None]
        ] = []
        self.mixed_bounds_cache: dict[int, _MixedPointBounds] = {}
        self.pref_opts_cache: dict[int, _PrefillOption | None] = {}
        self.dec_states_cache: dict[int, _DisaggDecodeState] = {}

    def get_pool_id(self, pool: PoolMeshPlan) -> int:
        """Allocate or look up cached index for a PoolMeshPlan."""
        pool_key: tuple[object, ...] = (
            *_single_instance_pool_sig(pool),
            pool.mesh_axes,
            pool.pp_layer_partition,
        )
        pool_id = self.pool_ids.get(pool_key)
        if pool_id is None:
            topology = self.topo_map.get(pool.topology)
            if topology is None:
                known = ", ".join(sorted(self.topo_map))
                msg = f"Unknown topology {pool.topology!r}; known topologies: {known}"
                raise ValueError(msg)
            pool_id = len(self.pool_plans)
            self.pool_ids[pool_key] = pool_id
            parallel = _pool_parallel(
                pool, topology, default_ranks=self.chip.cores_per_chip
            )
            uneven_part = _resolve_pp_partition(pool, self.geometry.num_layers)
            self.pool_plans.append((topology, parallel, uneven_part))
        return pool_id

    def get_dec_sf(
        self,
        pool_id: int,
        resident_batch: int,
        shared_prefix_tokens: int | None = None,
    ) -> tuple[float, float]:
        """Retrieve PP-aware decode step serial latency via shared solver."""
        bridge = _solver_bridge()
        topology, parallel, pp_part = self.pool_plans[pool_id]
        if topology is None:
            msg = f"Missing topology for pool_id={pool_id}"
            raise ValueError(msg)
        shared_tok = (
            self.shared_prefix_tokens
            if shared_prefix_tokens is None
            else shared_prefix_tokens
        )
        batch = max(1, resident_batch)
        serial_s, _, _ = bridge.eval_pp_decode_cycle(
            self.solve_ctx,
            bridge.pp_decode_query(
                topology, parallel, batch, shared_tok, pp_part=pp_part
            ),
        )
        if self.spec_k <= 0:
            return (serial_s, 0.0)
        ver_shape = StepShape(
            batch=batch,
            rows_per_seq=self.spec_k + 1,
            context=self.ctx_mid,
            state_writes=1,
            shared_prefix_tokens=shared_tok,
            execution=self.scenario.execution,
            host_table_residency=self.scenario.host_table_residency,
        )
        verify_serial_s, _ = bridge.eval_pp_step_serial(
            self.solve_ctx,
            (topology, parallel),
            ver_shape,
            batch,
            pp_part=pp_part,
        )
        return (serial_s, max(0.0, serial_s - verify_serial_s))

    def compute_mix_sf(self, query: MixedStepQuery) -> float:
        """Compute mixed prefill-decode step serial_estimate_s latency."""
        topology, parallel, pp_part = self.pool_plans[query.pool_id]
        if topology is None:
            msg = f"Missing topology for pool_id={query.pool_id}"
            raise ValueError(msg)
        shape = StepShape(
            batch=query.resident_batch,
            rows_per_seq=self.spec_k + 1,
            context=self.ctx_mid,
            state_writes=1,
            prefill_tokens=query.prefill_tokens,
            prefix_hit_rate=query.prefix_hit_rate,
            shared_prefix_tokens=query.shared_prefix_tokens,
            execution=self.scenario.execution,
            host_table_residency=self.scenario.host_table_residency,
            prefill_draft=(
                self.scenario.prefill_draft
                and self.spec_k > 0
                and query.prefill_tokens > 0
            ),
        )
        serial_s, _ = _solver_bridge().eval_pp_step_serial(
            self.solve_ctx,
            (topology, parallel),
            shape,
            query.resident_batch,
            pp_part=pp_part,
        )
        return serial_s

    def _mixed_bounds_for_pool(self, decode_pool_id: int) -> _MixedPointBounds:
        """Build or return cached _MixedPointBounds for one decode pool."""
        cached = self.mixed_bounds_cache.get(decode_pool_id)
        if cached is not None:
            return cached
        bridge = _solver_bridge()
        topology, parallel, _ = self.pool_plans[decode_pool_id]
        if topology is None:
            msg = f"Missing topology for pool_id={decode_pool_id}"
            raise ValueError(msg)
        profile = bridge.decode_capacity_profile(self.solve_ctx, parallel)
        sf_ttft = bridge.prefill_stage_step_floor(
            self.solve_ctx,
            topology,
            parallel,
            self.scenario.prefix_hit_rate,
            profile.pp_stage_partition,
        )
        phys_cap = max(
            profile.b_hbm_max,
            bridge.steady_state_batch_cap_phys(
                self.solve_ctx, parallel, profile.pp_stage_partition
            ),
        )
        bounds = bridge.mixed_point_bounds(
            w_base_b=profile.w_base_b,
            kv_bytes_per_tok=profile.kv_bytes_core,
            b_hbm_max=profile.b_hbm_max,
            physical_batch_cap=phys_cap,
            sf_ttft=sf_ttft,
            fixed_kv_per_seq_b=profile.fixed_kv_per_seq_b,
            state_per_seq_b=profile.state_per_seq_b,
            pp_stage_partition=profile.pp_stage_partition,
            pp_part_opt=profile.pp_part_opt,
            offload_kv_bytes_per_tok=profile.offload_kv_bytes_core,
            offload_fixed_kv_per_seq_b=profile.offload_fixed_kv_per_seq_b,
        )
        self.mixed_bounds_cache[decode_pool_id] = bounds
        return bounds

    def _disagg_decode_state_for_pool(
        self,
        decode_pool_id: int,
    ) -> _DisaggDecodeState:
        """Build or return cached _DisaggDecodeState for one decode pool."""
        cached = self.dec_states_cache.get(decode_pool_id)
        if cached is not None:
            return cached
        bridge = _solver_bridge()
        topology, parallel, _ = self.pool_plans[decode_pool_id]
        if topology is None:
            msg = f"Missing topology for pool_id={decode_pool_id}"
            raise ValueError(msg)
        profile = bridge.decode_capacity_profile(self.solve_ctx, parallel)
        offload_b = bridge.offload_bytes_per_core(
            self.scenario.kv_offload_gb, topology.num_cores
        )
        dec_state = bridge.disagg_decode_state(
            topology=topology,
            parallel=parallel,
            w_base_b=profile.w_base_b,
            b_hbm_max=profile.b_hbm_max,
            kv_bytes_per_tok=profile.kv_bytes_core,
            physical_batch_cap=max(
                profile.b_hbm_max,
                bridge.steady_state_batch_cap_phys(
                    self.solve_ctx, parallel, profile.pp_stage_partition
                ),
            ),
            offload_b_per_core=offload_b,
            fixed_kv_per_seq_b=profile.fixed_kv_per_seq_b,
            state_per_seq_b=profile.state_per_seq_b,
            pp_stage_partition=profile.pp_stage_partition,
            pp_part_opt=profile.pp_part_opt,
            offload_kv_bytes_per_tok=profile.offload_kv_bytes_core,
            offload_fixed_kv_per_seq_b=profile.offload_fixed_kv_per_seq_b,
        )
        self.dec_states_cache[decode_pool_id] = dec_state
        return dec_state

    def _disagg_prefill_opt_for_pool(
        self, prefill_pool_id: int
    ) -> _PrefillOption | None:
        """Build or return cached _PrefillOption for one prefill pool."""
        if prefill_pool_id in self.pref_opts_cache:
            return self.pref_opts_cache[prefill_pool_id]
        bridge = _solver_bridge()
        topology, parallel, _pp_part = self.pool_plans[prefill_pool_id]
        if topology is None:
            msg = f"Missing topology for pool_id={prefill_pool_id}"
            raise ValueError(msg)
        pref_opt = bridge.build_prefill_option(self.solve_ctx, topology, parallel)
        self.pref_opts_cache[prefill_pool_id] = pref_opt
        return pref_opt

    def add_mixed_cand(
        self,
        point: ParetoPoint,
        decode_pool_id: int,
        mix_meta: list[MixedCandidateMeta],
    ) -> None:
        """Append precomputed MixedCandidateMeta for one mixed candidate."""
        bounds = self._mixed_bounds_for_pool(decode_pool_id)
        # Mixed operating batch is chosen inside bridge.evaluate_mixed_estimate
        # via _rate_maximizing_mixed_state (not PoolMeshPlan.resident_batch_cap).
        mix_meta.append(
            MixedCandidateMeta(
                point=point,
                d_pool=point.decode_pool,
                decode_pool_id=decode_pool_id,
                b_hbm_max=bounds.b_hbm_max,
                cap_ratio=1.0,
                conc_f=float(point.concurrency),
                inv_chips=1.0 / float(point.total_chips),
                neg_chips=-point.total_chips,
                bounds=bounds,
            )
        )

    def add_disagg_cand(
        self,
        point: ParetoPoint,
        decode_pool_id: int,
        dis_items: list[DisaggTtftItem],
    ) -> None:
        """Append precomputed disaggregated candidate entry for crossover sweep."""
        if point.prefill_pool is None:
            msg = "Disaggregated point missing prefill_pool"
            raise RuntimeError(msg)
        prefill_pool_id = self.get_pool_id(point.prefill_pool)
        pref_opt = self._disagg_prefill_opt_for_pool(prefill_pool_id)
        if pref_opt is None:
            return
        dec_state = self._disagg_decode_state_for_pool(decode_pool_id)
        target = _solver_bridge().disagg_ratio_target(
            concurrency=point.concurrency,
            prefill_instances=point.prefill_pool.instances,
            decode_instances=point.decode_pool.instances,
            total_chips=point.total_chips,
        )
        dis_items.append(
            DisaggTtftItem(
                prefill_pool_id=prefill_pool_id,
                decode_pool_id=decode_pool_id,
                pref_opt=pref_opt,
                dec_state=dec_state,
                target=target,
                inv_chips=1.0 / float(point.total_chips),
                neg_chips=-point.total_chips,
                point=point,
            )
        )


def setup_crossover_sweep(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    scenario: TrafficScenario,
    cands: Sequence[ParetoPoint],
    **opts: Unpack[_CrossoverOpts],
) -> tuple[CrossoverPools, _GridEvalContext]:
    """Precompute candidate pool metadata and shared solver step caches."""
    planner = _CrossoverPlanner(geometry, dtypes, chip, scenario, cands, **opts)
    mix_meta: list[MixedCandidateMeta] = []
    dis_items: list[DisaggTtftItem] = []

    for point in cands:
        decode_pool_id = planner.get_pool_id(point.decode_pool)
        if point.mode == "mixed":
            planner.add_mixed_cand(point, decode_pool_id, mix_meta)
        else:
            planner.add_disagg_cand(point, decode_pool_id, dis_items)

    pools = CrossoverPools(
        mix_meta=tuple(mix_meta),
        dis_items=tuple(dis_items),
    )
    pair_caches_opt = opts.get("_pair_caches")
    pair_caches_box = [pair_caches_opt] if pair_caches_opt is not None else []
    eval_context = _GridEvalContext(
        solve_ctx=planner.solve_ctx,
        pool_plans=planner.pool_plans,
        compute_mix_sf=planner.compute_mix_sf,
        prefill_chunk=scenario.prefill_chunk,
        dec_steps=planner.dec_steps,
        think_s=planner.think_s,
        ttft_slo=scenario.ttft_slo_ms,
        tpot_slo=scenario.tpot_slo_ms,
        get_dec_sf=planner.get_dec_sf,
        spec_k=planner.spec_k,
        sort_by=planner.sort_by,
        pair_caches_box=pair_caches_box,
    )
    return (pools, eval_context)


_SEED_FRONTIER_LIMIT: Final[int] = 6


def _point_struct_key(point: ParetoPoint) -> tuple[object, ...]:
    """Return total-order layout-and-concurrency identity key for tie-breaking."""
    return (
        _schema_point_struct_key(point),
        point.decode_pool.residual,
        point.decode_pool.moe_dispatch,
        point.prefill_pool.residual if point.prefill_pool else "",
        point.prefill_pool.moe_dispatch if point.prefill_pool else "",
        point.total_chips,
        point.concurrency,
    )


def _eval_bounded_mixed_grid(
    hit_rate: float,
    scenario: TrafficScenario,
    mix_meta: Sequence[MixedCandidateMeta],
    eval_context: _GridEvalContext,
    bounds_state: tuple[CandidateState, set[tuple[object, ...]]],
) -> None:
    """Evaluate mixed candidates using sound pure-decode branch-and-bound pruning."""
    state, seed_keys = bounds_state
    can_prune_by_tput = eval_context.sort_by == "throughput"
    rest_idxs: list[int] = []
    for idx, meta in enumerate(mix_meta):
        if _point_struct_key(meta.point) in seed_keys:
            cand, verdict = _eval_one_mixed_meta(meta, hit_rate, eval_context)
            _record_grid_candidate(
                state, cand, verdict=verdict, sort_by=eval_context.sort_by
            )
        else:
            rest_idxs.append(idx)
    for idx in rest_idxs:
        meta = mix_meta[idx]
        best_bar = state.max_meets
        if can_prune_by_tput and best_bar > 0.0:
            dec_ub = _mixed_pure_decode_upper_bound(
                meta,
                hit_rate,
                scenario,
                eval_context,
            )
            if dec_ub is not None and dec_ub * _TOL_BAND < best_bar:
                continue
            work_ub = _mixed_work_upper_bound(
                meta,
                hit_rate,
                eval_context,
            )
            if work_ub * _TOL_BAND < best_bar:
                continue
        cand, verdict = _eval_one_mixed_meta(meta, hit_rate, eval_context)
        _record_grid_candidate(
            state, cand, verdict=verdict, sort_by=eval_context.sort_by
        )


def _eval_grid_h_bounded(
    hit_rate: float,
    scenario: TrafficScenario,
    pools: CrossoverPools,
    eval_context: _GridEvalContext,
    seed_keys: set[tuple[object, ...]],
) -> (
    tuple[
        float,
        tuple[tuple[object, ...], tuple[object, ...] | None, int, float, ParetoPoint],
    ]
    | None
):
    """Find winning candidate at hit rate with 3-tier SLO ordering and pruning."""
    state = CandidateState()
    _eval_grid_disagg_ttft(hit_rate, pools.dis_items, eval_context, state)
    _eval_bounded_mixed_grid(
        hit_rate, scenario, pools.mix_meta, eval_context, (state, seed_keys)
    )
    sort_by = eval_context.sort_by
    if state.near_meets:
        tier, bar = state.near_meets, state.max_meets
    elif state.near_undecided:
        tier, bar = state.near_undecided, state.max_undecided
    else:
        tier, bar = state.near_ruled, state.max_ruled
    candidates = [
        cand for cand in tier if _primary_metric(cand, sort_by) * _TOL_BAND >= bar
    ]
    if not candidates:
        return None
    winner = _best_frontier_winner(candidates, sort_by=sort_by)
    return (
        hit_rate,
        (
            _pool_sig(winner.decode_pool),
            _pool_sig(winner.prefill_pool) if winner.prefill_pool else None,
            winner.total_chips,
            winner.output_throughput_per_chip,
            winner,
        ),
    )


def sweep_prefix_hit_crossovers(
    geometry: ModelGeometry,
    dtypes: Dtypes,
    chip: ChipSpec,
    plan: ServingPlan,
    **opts: Unpack[_SweepKwargs],
) -> tuple[tuple[float, float] | None, float | None]:
    """Run a heuristic serial_estimate_s sensitivity sweep across prefix hit rates."""
    if plan.recommended is None:
        return (None, None)
    raw_cands = (
        plan.sweep_candidates
        if plan.sweep_candidates
        else (plan.candidates if plan.candidates else plan.frontier)
    )
    if not raw_cands:
        return (None, None)
    scenario = plan.scenario
    cands = (
        raw_cands
        if plan.sweep_candidates
        else prune_sweep_candidates(geometry, dtypes, chip, scenario, raw_cands)
    )
    grid = tuple(
        sorted(
            {
                *(
                    round(float(hit_rate), _HIT_ROUND_DIGITS)
                    for hit_rate in _DEFAULT_HIT_RATES
                ),
                round(scenario.prefix_hit_rate, _HIT_ROUND_DIGITS),
            }
        )
    )
    pools, eval_context = setup_crossover_sweep(
        geometry,
        dtypes,
        chip,
        scenario,
        cands,
        activation_model=plan.activation_model,
        collective_latency_s=plan.collective_latency_s,
        topologies=opts.get("topologies"),
        sort_by=plan.sort_by,
        _base_context=opts.get("_base_context"),
        _pair_caches=opts.get("_pair_caches"),
    )
    seed_keys: set[tuple[object, ...]] = {_point_struct_key(plan.recommended)}
    for frontier_point in plan.frontier[:_SEED_FRONTIER_LIMIT]:
        seed_keys.add(_point_struct_key(frontier_point))
    winners_rev: list[
        tuple[
            float,
            tuple[
                tuple[object, ...], tuple[object, ...] | None, int, float, ParetoPoint
            ],
        ]
    ] = []
    for hit_rate in reversed(grid):
        entry = _eval_grid_h_bounded(hit_rate, scenario, pools, eval_context, seed_keys)
        if entry is not None:
            winners_rev.append(entry)
            seed_keys.add(_point_struct_key(entry[1][4]))
    winners = list(reversed(winners_rev))
    if not winners:
        return (None, None)
    return _derive_winner_range_and_crossover(scenario, plan, winners)
