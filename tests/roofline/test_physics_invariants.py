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
"""Physics-only legality, HBM capacity, and solver invariant tests."""

from __future__ import annotations

import ast
import inspect
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar

import pytest

from tests.roofline import regen_golden, render_docs_tables
from tests.roofline.conftest import (
    LOCKED_FIXTURE_FILES,
    load_locked_bundle,
    load_locked_config,
    make_scenario,
    pool_to_parallel,
)
from vllm_torchtpu.roofline import (
    CHIPS,
    TOPOLOGIES,
    DraftSpec,
    ExpertActivationModel,
    FloorOptions,
    Parallel,
    ParetoPoint,
    SolveOptions,
    StepShape,
    TrafficScenario,
    UnpaddedFloorOptions,
    bound_tpot_ms,
    bound_ttft_ms,
    build_solve_payload,
    collective_cut_bound_s,
    count_layer_types,
    dtypes_from_hf_config,
    envelope_ttft_ms,
    eval_link_subset_bound_s,
    floor_throughput_per_chip,
    format_parallelism,
    format_solve_json,
    from_hf_config,
    is_valid_expert_parallel,
    is_valid_gdn_degree,
    is_valid_head_tp,
    pass_costs,
    pool_capacity_bound,
    request_rate_bound,
    solve_serving_plan,
    step_floor,
    torus_collective_s,
    unpadded_strict_resource_buckets,
    valid_kv_splits_for_tp,
)
from vllm_torchtpu.roofline import solver as rf_solver
from vllm_torchtpu.roofline.collectives import submesh_for_group
from vllm_torchtpu.roofline.constants import (
    SLO_VERDICT_ESTIMATE_MEETS,
    SLO_VERDICT_RANK,
    SLO_VERDICT_RULED_OUT,
    UNIT_MILLIS_PER_SECOND,
    UNKNOWN_THINK_TIME_WARNING,
)
from vllm_torchtpu.roofline.families import reference_layout_report
from vllm_torchtpu.roofline.memory import (
    SeqKvLayout,
    hbm_breakdown_per_core_bytes,
    hbm_footprint_per_core_bytes,
    kv_bytes_per_core_parts,
)
from vllm_torchtpu.roofline.solver import (
    _apply_capacity_ceiling_verdict,
    _candidate_decode_parallels,
    _candidate_prefill_parallels,
    _decode_steps_per_req,
    _eval_pp_decode_cycle,
    _PpDecodeQuery,
    _SolveContext,
)
from vllm_torchtpu.roofline.step import _draft_geom_for_spec

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm_torchtpu.roofline.chips import ChipSpec, SliceTopology
    from vllm_torchtpu.roofline.geometry import ModelGeometry
    from vllm_torchtpu.roofline.modules import Dtypes
    from vllm_torchtpu.roofline.schema import ServingPlan

_MIN_EP_RANKS = 2
_PP_BATCH_CAP_CHECK_TOP_K = 3
_ONE_GIGA = 1e9
_SIXTY_FOUR_K_CTX = 65536
_MILLIS_PER_SECOND = 1000.0
_FULL_2X2X1_CORES = 8

_T = TypeVar("_T")
_BASIS_FIXTURE_SPECS: tuple[tuple[str, str], ...] = tuple(
    (Path(fixture_name).stem, fixture_name) for fixture_name in LOCKED_FIXTURE_FILES
)
_LCG_MULT: int = 6364136223846793005
_LCG_INC: int = 1442695040888963407
_LCG_MASK: int = (1 << 64) - 1
_PROPERTY_SEED: int = 20261120
_STEP_SAMPLES: int = 10
_EPS_TOL: float = 1e-12
_EPS_MS: float = 1e-9
_EPS_TPUT: float = 1e-6
_MATCH_REL_TOL: float = 1e-9
_CONTINUITY_REL_TOL: float = 1e-3
_TINY_THINK_TIME_S: float = 1e-6
_TINY_HIT_EPS: float = 1e-6
_ONE_GB: float = 1.0
_MAX_GOLDEN_BYTES_PER_SCENARIO: int = 2500
_GOLDEN_SAMPLE_CASES: tuple[tuple[str, str, str, int, str, str], ...] = (
    ("qwen3_5_397b_fp8", "qwen3_5_397b_fp8.json", "2x2x1", 4, "mixed", "chat-8k1k"),
    (
        "qwen3_5_397b_nvfp4",
        "qwen3_5_397b_nvfp4.json",
        "2x2x2",
        8,
        "disagg",
        "coding-agent",
    ),
    ("glm_5_2_fp8", "glm_5_2_fp8.json", "2x2x2", 8, "mixed", "reasoning-1k8k"),
    ("glm_5_2_nvfp4", "glm_5_2_nvfp4.json", "2x2x4", 16, "disagg", "chat-8k1k"),
    (
        "deepseek_v4_1_flash",
        "deepseek_v4_1_flash.json",
        "2x2x2",
        8,
        "mixed",
        "coding-agent",
    ),
    (
        "minimax_m3_1_flash",
        "minimax_m3_1_flash.json",
        "2x2x2",
        8,
        "disagg",
        "chat-8k1k",
    ),
    (
        "qwen3_8_flash_next_fp8",
        "qwen3_8_flash_next_fp8.json",
        "2x2x4",
        16,
        "mixed",
        "reasoning-1k8k",
    ),
)
_TEST_RESERVE_GB: float = 24.0
_DEFAULT_MAX_CHIPS: int = 8
_DISAGG_MAX_CHIPS: int = 8
_CONTINUITY_ISL: int = 4096
_CONTINUITY_OSL: int = 256
_CONTINUITY_CONC: int = 16
_RESERVE_CONC: int = 32
_HULL_GRID: tuple[int, ...] = (1, 16, 128)
_HULL_EXPERTS: tuple[float, ...] = (10.0, 64.0, 200.0)
_FORBIDDEN_BOUND_NAMES: frozenset[str] = frozenset(
    {"h_eff", "serial_estimate_s", "local_batch", "collective_latency_s"}
)
_ISOLATED_SOLVER_FUNCS: tuple[str, ...] = (
    "bound_ttft_ms",
    "envelope_ttft_ms",
    "bound_tpot_ms",
    "envelope_tpot_ms",
    "pool_capacity_bound",
    "request_rate_bound",
    "floor_throughput_per_chip",
    "_resolve_slo_verdict",
    "_apply_capacity_ceiling_verdict",
    "_mixed_capacity_work_bound",
    "_disagg_capacity_work_bound",
)
_SAMPLE_TOPOLOGIES: tuple[str, ...] = ("2x2x1", "2x2x2")
_SAMPLE_BATCHES: tuple[int, ...] = (1, 4, 16, 64)
_SAMPLE_PREFILL_TOKENS: tuple[int, ...] = (64, 512, 2048)
_SAMPLE_HIT_RATES: tuple[float, ...] = (0.0, 0.5, 0.95)


def _assert_structural_layout_invariants(
    geometry: ModelGeometry,
    parallel: Parallel,
    cores: int,
    *,
    is_decode: bool,
) -> None:
    """Verify independent algebraic and physical conservation invariants per layout."""
    assert parallel.tp >= 1
    assert parallel.dp >= 1
    assert parallel.pp >= 1
    assert parallel.pcp >= 1
    assert parallel.tp * parallel.dp * parallel.pp * parallel.pcp == cores
    if is_decode:
        assert parallel.pcp == 1
    assert parallel.pp <= geometry.num_layers
    assert is_valid_head_tp(geometry, parallel.tp)
    assert is_valid_gdn_degree(geometry, parallel.tp)
    assert parallel.kv_split in valid_kv_splits_for_tp(geometry, parallel.tp)
    ep_domain = parallel.tp * parallel.dp * parallel.pcp
    if parallel.moe == "ep":
        assert parallel.ep >= _MIN_EP_RANKS
        assert parallel.ep <= ep_domain
        assert ep_domain % parallel.ep == 0
        assert is_valid_expert_parallel(geometry, parallel.tp, parallel.ep)
    else:
        assert parallel.ep == 1
        assert (
            parallel.tp == 1
            or geometry.moe_inter <= 0
            or geometry.moe_inter % parallel.tp == 0
        )


def test_no_legal_layout_dropped_by_estimate() -> None:
    """Verify full HBM unpadded fit, zero reserve, and complete legal candidate set."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    q35 = bundle.geometry
    dtypes = bundle.dtypes
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES["2x2x1"]

    # Default SeqKvLayout uses unpadded logical KV bytes (physical_kv_layout=False).
    assert SeqKvLayout(1, 1024).physical_kv_layout is False

    # Long-context fit uses 100% chip HBM with zero artificial reserve caps.
    long_scenario = make_scenario(
        "long_ctx_physics",
        isl=_SIXTY_FOUR_K_CTX,
        osl=1024,
        concurrencies=(1, 16),
    )
    long_plan = solve_serving_plan(
        q35,
        dtypes,
        chip,
        long_scenario,
        SolveOptions(mode="mixed", max_chips=4, hbm_reserve_gb=0.0),
    )
    assert long_plan.hbm_reserve_gb == 0.0
    assert long_plan.candidates
    for point in long_plan.candidates:
        assert point.decode_pool.hbm_limit_gb == pytest.approx(
            chip.hbm_bytes / _ONE_GIGA
        )
        c1_b = hbm_footprint_per_core_bytes(
            q35,
            dtypes,
            pool_to_parallel(point.decode_pool, topology),
            SeqKvLayout(1, long_scenario.isl + long_scenario.osl),
            chip=chip,
        )
        assert c1_b <= chip.hbm_bytes + 1.0

    # Tight SLO so some layouts meet SLO and others do not; none may be dropped.
    scenario = make_scenario(
        "strict_slo_keep_all",
        isl=4096,
        osl=512,
        concurrencies=(1, 8),
        ttft_slo_ms=500.0,
        tpot_slo_ms=15.0,
    )
    serving_plan = solve_serving_plan(
        q35,
        dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=4, sort_by="throughput"),
    )
    expected_fitting = {
        (
            parallel.tp,
            parallel.dp,
            parallel.ep,
            parallel.pp,
            parallel.pcp,
            parallel.kv_split,
            parallel.moe,
        )
        for parallel in _candidate_decode_parallels(q35, topology)
        if hbm_footprint_per_core_bytes(
            q35,
            dtypes,
            parallel,
            SeqKvLayout(1, scenario.isl + scenario.osl),
            chip=chip,
        )
        <= float(chip.hbm_bytes)
    }
    assert expected_fitting
    for concurrency in scenario.concurrencies:
        at_c = [
            point
            for point in serving_plan.candidates
            if point.concurrency == concurrency
        ]
        seen = {
            (
                point.decode_pool.tp,
                point.decode_pool.dp,
                point.decode_pool.ep,
                point.decode_pool.pp,
                point.decode_pool.pcp,
                point.decode_pool.kv_split,
                "ep" if point.decode_pool.ep > 1 else "tp_slice",
            )
            for point in at_c
        }
        assert seen == expected_fitting
        assert any(point.is_pareto for point in at_c)
        # Verify candidates follow verdict rank then throughput descending.
        keys = [
            (-SLO_VERDICT_RANK[point.slo_verdict], -point.token_throughput_per_chip)
            for point in at_c
        ]
        assert keys == sorted(keys)


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
@pytest.mark.parametrize("topo_name", ["2x2x1", "2x2x2"])
def test_basis_models_physics_legality_and_ordering_invariants(
    fixture_name: str,
    topo_name: str,
) -> None:
    """Verify physical legality, HBM fit, per-pool mode, and ordering across basis."""
    bundle = load_locked_bundle(fixture_name)
    geometry = bundle.geometry
    dtypes = bundle.dtypes
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES[topo_name]

    dec_parallels = _candidate_decode_parallels(geometry, topology)
    pref_parallels = _candidate_prefill_parallels(geometry, topology)
    assert dec_parallels
    assert pref_parallels
    for parallel in dec_parallels:
        _assert_structural_layout_invariants(
            geometry, parallel, topology.num_cores, is_decode=True
        )
    for parallel in pref_parallels:
        _assert_structural_layout_invariants(
            geometry, parallel, topology.num_cores, is_decode=False
        )
    assert any(p.pcp > 1 for p in pref_parallels)
    assert any(p.pp > 1 for p in dec_parallels)

    scenario = make_scenario(
        "sweep_check",
        isl=4096,
        osl=512,
        prefix_hit_rate=0.25,
        concurrencies=(1, 16),
    )
    splan_tput = solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="mixed",
            topologies=(topology,),
            sort_by="throughput",
        ),
    )
    splan_inter = solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="mixed",
            topologies=(topology,),
            sort_by="interactivity",
        ),
    )
    for point in splan_tput.candidates:
        assert point.decode_pool.hbm_used_gb <= point.decode_pool.hbm_limit_gb + 1e-6
        assert point.est_ttft_ms > 0.0
        assert point.est_tpot_ms > 0.0
    payload_inter = build_solve_payload(
        splan_inter, chip=chip, top_k=_PP_BATCH_CAP_CHECK_TOP_K
    )
    for concurrency in scenario.concurrencies:
        at_c_tput = [
            point_item
            for point_item in splan_tput.candidates
            if point_item.concurrency == concurrency
        ]
        at_c_inter = [
            point_item
            for point_item in splan_inter.candidates
            if point_item.concurrency == concurrency
        ]
        payload_at_c_inter = [
            point_item
            for point_item in payload_inter["candidates"]
            if point_item["concurrency"] == concurrency
        ]
        assert len(at_c_inter) == len(at_c_tput)
        assert len(payload_at_c_inter) == min(len(at_c_tput), _PP_BATCH_CAP_CHECK_TOP_K)
        if at_c_tput:
            assert any(point_item.is_pareto for point_item in at_c_tput)
            assert [
                -point_item.token_throughput_per_chip for point_item in at_c_tput
            ] == sorted(
                -point_item.token_throughput_per_chip for point_item in at_c_tput
            )
            assert [
                -point_item.est_interactivity_tok_s for point_item in at_c_inter
            ] == sorted(
                -point_item.est_interactivity_tok_s for point_item in at_c_inter
            )

    disagg_default = solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scenario,
        SolveOptions(mode="disagg", topologies=(topology,)),
    )
    assert disagg_default.candidates == ()
    if splan_tput.candidates:
        assert disagg_default.prefill_pools
        assert disagg_default.decode_pools


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
@pytest.mark.parametrize("topo_name", ["2x2x2", "2x2x4"])
def test_pp_decode_cycle_concurrencies_preserve_pp_ordering(
    fixture_name: str,
    topo_name: str,
) -> None:
    """Verify solve_serving_plan PP>1 candidates stay positive across B<pp & B>pp."""
    bundle = load_locked_bundle(fixture_name)
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES[topo_name]
    scenario = make_scenario(
        "pp-public-check",
        isl=4096,
        osl=512,
        concurrencies=(1, 5, 32),
    )
    serving_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", topologies=(topology,)),
    )
    pp_points = [pt for pt in serving_plan.candidates if pt.decode_pool.pp > 1]
    assert pp_points
    by_layout: dict[tuple[int, ...], dict[int, float]] = {}
    for pt in pp_points:
        assert pt.est_tpot_ms > 0.0
        assert pt.est_ttft_ms > 0.0
        assert pt.est_interactivity_tok_s == pytest.approx(
            _MILLIS_PER_SECOND / pt.est_tpot_ms, rel=1e-6
        )
        key = (
            pt.decode_pool.tp,
            pt.decode_pool.dp,
            pt.decode_pool.ep,
            pt.decode_pool.pp,
            pt.decode_pool.kv_split,
        )
        by_layout.setdefault(key, {})[pt.concurrency] = pt.output_throughput_per_chip
    for conc_map in by_layout.values():
        if {1, 5, 32}.issubset(conc_map):
            assert conc_map[1] <= conc_map[32] + 1e-6


@pytest.mark.parametrize("fixture_name", ["qwen3_5_397b_fp8.json", "glm_5_2_fp8.json"])
@pytest.mark.parametrize("pp_degree", [1, 2, 4, 8])
def test_kv_bytes_per_core_parts_matches_hbm_breakdown_across_pp(
    fixture_name: str,
    pp_degree: int,
) -> None:
    """Verify kv_bytes_per_core_parts scales identically with PP stage layers."""
    bundle = load_locked_bundle(fixture_name)
    ctx_tokens = 4096
    parallel = Parallel(tp=4, pp=pp_degree)
    per_tok, fixed_seq = kv_bytes_per_core_parts(
        bundle.geometry, bundle.dtypes, parallel, ctx_tokens, physical=False
    )
    breakdown = hbm_breakdown_per_core_bytes(
        bundle.geometry, bundle.dtypes, parallel, SeqKvLayout(1, ctx_tokens)
    )
    assert per_tok * float(ctx_tokens) + fixed_seq == pytest.approx(
        breakdown.kv, rel=1e-9
    )


def test_pp_decode_cycle_microbatch_split_is_monotonic() -> None:
    """Verify uneven PP > 1 decode batches split into exact microbatch buckets."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    tpu_chip = CHIPS["tpu7x"]
    topo = TOPOLOGIES["2x2x2"]
    scenario = make_scenario("pp-mb-split", isl=4096, osl=512, concurrencies=(1,))
    eval_context = _SolveContext(
        geometry=bundle.geometry,
        dtypes=bundle.dtypes,
        chip=tpu_chip,
        scenario=scenario,
        mode="disagg",
        max_chips=None,
        max_instances=None,
        hbm_reserve_gb=0.0,
        hbm_limit_b=float(tpu_chip.hbm_bytes),
        hbm_limit_gb=float(tpu_chip.hbm_bytes) / _ONE_GIGA,
        effective_accept_len=1.0,
        spec_k=0,
        ctx_full=scenario.isl + scenario.osl,
        ctx_mid=scenario.isl + scenario.osl // 2,
        eff_isl=scenario.isl,
        n_chunks=2,
        c_max=16,
        shared_prefix_tokens=0,
    )
    parallel = Parallel(tp=1, dp=4, ep=4, pp=4, moe="ep", moe_dispatch="a2a_push")
    dec_steps = _decode_steps_per_req(scenario.osl, 1.0)
    serial_by_batch: dict[int, float] = {}
    rate_by_batch: dict[int, float] = {}
    for batch in range(4, 13):
        serial_s, _, _ = _eval_pp_decode_cycle(
            eval_context, _PpDecodeQuery(topo, parallel, batch, 0)
        )
        serial_by_batch[batch] = serial_s
        rate_by_batch[batch] = float(batch) / (dec_steps * serial_s)

    assert serial_by_batch[5] < serial_by_batch[8]
    for prev_batch in range(4, 12):
        assert rate_by_batch[prev_batch + 1] >= rate_by_batch[prev_batch] * (1.0 - 1e-6)


def _point_key(point: ParetoPoint) -> tuple[object, ...]:
    """Return structural key matching pools across solves at the same concurrency."""
    pre = point.prefill_pool
    dec = point.decode_pool
    pre_key = (
        (
            pre.instances,
            pre.topology,
            pre.tp,
            pre.dp,
            pre.ep,
            pre.pp,
            pre.pcp,
            pre.kv_split,
        )
        if pre is not None
        else None
    )
    dec_key = (
        dec.instances,
        dec.topology,
        dec.tp,
        dec.dp,
        dec.ep,
        dec.pp,
        dec.pcp,
        dec.kv_split,
        dec.moe_dispatch,
    )
    return (point.mode, point.concurrency, pre_key, dec_key)


class _DeterministicSampler:
    """Deterministic integer PRNG avoiding stdlib random warnings."""

    def __init__(self, seed: int) -> None:
        """Initialize sampler with a non-negative integer seed."""
        self._state = seed & _LCG_MASK

    def choice(self, seq: Sequence[_T]) -> _T:
        """Pick one element deterministically from a non-empty sequence."""
        self._state = (self._state * _LCG_MULT + _LCG_INC) & _LCG_MASK
        return seq[self._state % len(seq)]


def _valid_step_tp(geometry: ModelGeometry, tp: int) -> bool:
    """Return whether tp cleanly divides attention and linear-head dimensions."""
    if geometry.num_heads % tp != 0:
        return False
    kv_heads = geometry.num_kv_heads
    if kv_heads > 0 and kv_heads % tp != 0 and tp % kv_heads != 0:
        return False
    return not (
        geometry.linear_v_heads > 0
        and (geometry.linear_v_heads % tp != 0 or geometry.linear_k_heads % tp != 0)
    )


def test_bound_signature_and_ast_isolation() -> None:
    """Verify physical bound helpers never accept or read estimate-only fields."""
    solver_path = Path(rf_solver.__file__).resolve()
    tree = ast.parse(solver_path.read_text(encoding="utf-8"))
    func_nodes = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in _ISOLATED_SOLVER_FUNCS
    }
    assert set(func_nodes) == set(_ISOLATED_SOLVER_FUNCS)

    for func_name in _ISOLATED_SOLVER_FUNCS:
        fn_obj = getattr(rf_solver, func_name)
        sig = inspect.signature(fn_obj)
        overlap = set(sig.parameters) & _FORBIDDEN_BOUND_NAMES
        assert not overlap, f"{func_name} exposes estimate params: {overlap}"

        node = func_nodes[func_name]
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and child.id in _FORBIDDEN_BOUND_NAMES:
                pytest.fail(f"{func_name} references forbidden name {child.id!r}")
            if (
                isinstance(child, ast.Attribute)
                and child.attr in _FORBIDDEN_BOUND_NAMES
            ):
                pytest.fail(f"{func_name} accesses forbidden attribute {child.attr!r}")


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_layer_count_and_collective_conservation(fixture_name: str) -> None:
    """Check layer-count and collective wire-byte conservation per fixture."""
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES["2x2x1"]
    counts = count_layer_types(geometry)
    ignored_attn = {"ffn_only", "mlp", "dense_mlp", "moe", "mtp", "ple"}
    expected_attn_rec = sum(
        1 for tok in geometry.layer_types if tok not in ignored_attn
    )
    assert counts.attn_total + counts.gdn + counts.kda == expected_attn_rec
    n_moe_ffn, n_dense_ffn = geometry.ffn_layer_counts()
    assert n_moe_ffn + n_dense_ffn <= geometry.num_layers

    par_tp = Parallel(
        tp=chip.cores_per_chip * 2,
        dp=1,
        ep=chip.cores_per_chip * 2 if geometry.num_experts > 0 else 1,
        moe="ep" if geometry.num_experts > 0 else "tp_slice",
        ranks_per_chip=chip.cores_per_chip,
    )
    for shape in (
        StepShape(batch=4, rows_per_seq=1, context=512),
        StepShape(batch=0, rows_per_seq=0, prefill_tokens=512, prefix_hit_rate=0.0),
    ):
        costs = pass_costs(geometry, par_tp, shape, dtypes)
        for module in costs:
            for collective in module.collectives:
                assert collective.wire_bytes >= 0.0
                assert collective.payload >= 0.0
                submesh = submesh_for_group(
                    collective.group, topology, chip.cores_per_chip
                )
                cut_s = collective_cut_bound_s(
                    collective.kind, collective.payload, submesh, chip, topology
                )
                torus_s = torus_collective_s(
                    collective.kind, collective.payload, submesh, chip, topology
                )
                assert cut_s <= torus_s + _EPS_TOL


def test_bound_counts_decode_steps_after_first_token() -> None:
    """At osl=1 prefill emits the only output token so decode steps are zero."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES["2x2x1"]
    pref_par = Parallel(tp=8)
    dec_par = Parallel(tp=8)
    scenario = TrafficScenario(
        name="osl1-check",
        isl=2048,
        osl=1,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
    )
    b_ttft_s = (
        bound_ttft_ms(
            geometry,
            dtypes,
            chip,
            scenario,
            prefill_par=pref_par,
            prefill_topo=topology,
        )
        / 1000.0
    )
    rate_bound = request_rate_bound(
        geometry,
        dtypes,
        chip,
        scenario,
        decode_par=dec_par,
        decode_topo=topology,
        replica_batch_cap=1,
        concurrency=1,
    )
    assert rate_bound == pytest.approx(1.0 / b_ttft_s, rel=1e-6)


def test_capacity_ceiling_uses_shared_prefix_batch() -> None:
    """Shared-prefix batch cap raises ceiling above unshared HBM batch cap."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES["2x2x1"]
    scen_h90 = TrafficScenario(
        name="prefix-h90",
        isl=32768,
        osl=2048,
        prefix_hit_rate=0.90,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(64,),
        kv_working_set_turns=1.0,
    )
    p90 = solve_serving_plan(
        geometry, dtypes, chip, scen_h90, SolveOptions(mode="mixed", max_chips=4)
    )
    pt90 = next(
        point
        for point in p90.candidates
        if point.decode_pool.tp == 1
        and point.decode_pool.dp == _FULL_2X2X1_CORES
        and point.decode_pool.ep == _FULL_2X2X1_CORES
        and point.decode_pool.kv_split == 1
    )
    parallel = pool_to_parallel(pt90.decode_pool, topology)
    w_base = hbm_footprint_per_core_bytes(
        geometry, dtypes, parallel, SeqKvLayout(0, 0), chip=chip
    )
    c1 = hbm_footprint_per_core_bytes(
        geometry,
        dtypes,
        parallel,
        SeqKvLayout(1, scen_h90.isl + scen_h90.osl),
        chip=chip,
    )
    b_unshared = max(1, int((float(chip.hbm_bytes) - w_base) // (c1 - w_base)))
    unshared_ceil = floor_throughput_per_chip(
        geometry,
        dtypes,
        chip,
        scen_h90,
        decode_par=parallel,
        decode_topo=topology,
        replica_batch_cap=b_unshared,
        concurrency=64,
    )
    assert pt90.floor_throughput_per_chip > unshared_ceil * 1.15


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
@pytest.mark.parametrize(("isl", "hit"), [(512, 0.0), (16384, 0.98)])
def test_disagg_prefill_batched_soundness_and_dp_scaling(
    fixture_name: str,
    isl: int,
    hit: float,
) -> None:
    """Disagg prefill ceiling stays sound for batched prompts and scales with dp."""
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    unbounded_dcn_chip = replace(chip, dcn_bw=1.0e15)
    topology = TOPOLOGIES["2x2x1"]
    pref_dp1 = Parallel(tp=2, dp=1)
    pref_dp2 = Parallel(tp=2, dp=2)
    dec_par = Parallel(tp=8)
    scenario = TrafficScenario(
        name=f"disagg-pref-{isl}",
        isl=isl,
        osl=1,
        prefix_hit_rate=hit,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(16,),
        kv_working_set_turns=1.0,
    )
    capacity_dp1 = pool_capacity_bound(
        geometry,
        dtypes,
        unbounded_dcn_chip,
        scenario,
        prefill_par=pref_dp1,
        prefill_topo=topology,
        decode_par=dec_par,
        decode_topo=topology,
        prefill_instances=1,
        decode_instances=1,
        replica_batch_cap=16,
    )
    capacity_dp2 = pool_capacity_bound(
        geometry,
        dtypes,
        unbounded_dcn_chip,
        scenario,
        prefill_par=pref_dp2,
        prefill_topo=topology,
        decode_par=dec_par,
        decode_topo=topology,
        prefill_instances=1,
        decode_instances=1,
        replica_batch_cap=16,
    )
    default_dp2 = pool_capacity_bound(
        geometry,
        dtypes,
        chip,
        scenario,
        prefill_par=pref_dp2,
        prefill_topo=topology,
        decode_par=dec_par,
        decode_topo=topology,
        prefill_instances=1,
        decode_instances=1,
        replica_batch_cap=16,
    )
    batched_floor = step_floor(
        geometry,
        chip,
        pref_dp1,
        StepShape(
            batch=0,
            rows_per_seq=1,
            context=0,
            prefill_tokens=8 * isl,
            prefix_hit_rate=hit,
        ),
        FloorOptions(dtypes=dtypes, topology=topology),
    )
    batched_rate = 8.0 / batched_floor.hard_floor_s
    assert math.isfinite(capacity_dp1)
    assert capacity_dp1 >= batched_rate * (1.0 - 1e-5)
    assert capacity_dp2 == pytest.approx(2.0 * capacity_dp1, rel=1e-6)
    assert default_dp2 <= capacity_dp2 + _EPS_TPUT


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
@pytest.mark.parametrize("accept_len", [1.0, 2.0, 3.0])
def test_mixed_osl_monotonic(fixture_name: str, accept_len: float) -> None:
    """Mixed pool capacity ceiling is non-increasing in output length."""
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES["2x2x1"]
    parallel = Parallel(tp=8, ep=8, moe="ep")
    caps = [
        pool_capacity_bound(
            geometry,
            dtypes,
            chip,
            TrafficScenario(
                name=f"mixed-osl-{osl}",
                isl=2048,
                osl=osl,
                prefix_hit_rate=0.5,
                accept_len=accept_len,
                think_time_s=None,
                concurrencies=(16,),
                kv_working_set_turns=1.0,
            ),
            decode_par=parallel,
            decode_topo=topology,
            replica_batch_cap=16,
        )
        for osl in (1, 2, 16)
    ]
    assert caps[0] >= caps[1] - 1e-6
    assert caps[1] >= caps[2] - 1e-6


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_mixed_near_full_hit_finite(fixture_name: str) -> None:
    """Mixed capacity remains positive and finite at near-full prefix hit."""
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES["2x2x1"]
    parallel = Parallel(tp=8, ep=8, moe="ep")
    near_full_cap = pool_capacity_bound(
        geometry,
        dtypes,
        chip,
        TrafficScenario(
            name="near-full-hit",
            isl=4096,
            osl=1,
            prefix_hit_rate=0.9999,
            accept_len=1.0,
            think_time_s=None,
            concurrencies=(16,),
            kv_working_set_turns=1.0,
        ),
        decode_par=parallel,
        decode_topo=topology,
        replica_batch_cap=16,
    )
    assert math.isfinite(near_full_cap)
    assert near_full_cap > 0.0


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_pp_decode_sound_bound_and_capacity(fixture_name: str) -> None:
    """PP decode bound charges embed+lm_head once and matches max(T(B//pp), T(B)/pp)."""
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES["2x2x2"]
    pp = 4
    par_pp4 = Parallel(tp=4, pp=pp, ep=4, moe="ep")
    par_pp1 = Parallel(tp=4, pp=1, ep=4, moe="ep")
    scenario = TrafficScenario(
        name="pp-decode-sound",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
    )
    ctx_mid = scenario.isl + scenario.osl // 2
    sf_b1_full = step_floor(
        geometry,
        chip,
        par_pp1,
        StepShape(batch=1, context=ctx_mid),
        FloorOptions(dtypes=dtypes, topology=topology),
    )
    bound_b1_ms = bound_tpot_ms(
        geometry,
        dtypes,
        chip,
        scenario,
        decode_par=par_pp4,
        decode_topo=topology,
        replica_batch_cap=1,
        concurrency=1,
    )
    assert bound_b1_ms == pytest.approx(sf_b1_full.hard_floor_s * 1000.0, rel=1e-6)

    batch_b = 16
    sf_mb = step_floor(
        geometry,
        chip,
        par_pp1,
        StepShape(batch=batch_b // pp, context=ctx_mid),
        FloorOptions(dtypes=dtypes, topology=topology),
    )
    sf_full = step_floor(
        geometry,
        chip,
        par_pp1,
        StepShape(batch=batch_b, context=ctx_mid),
        FloorOptions(dtypes=dtypes, topology=topology),
    )
    expected_pp_cycle_ms = (
        max(sf_mb.hard_floor_s, sf_full.hard_floor_s / float(pp)) * 1000.0
    )
    scen_b16 = TrafficScenario(
        name="pp-decode-b16",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(batch_b,),
        kv_working_set_turns=1.0,
        ttft_slo_ms=10_000.0,
    )
    bound_b16_ms = bound_tpot_ms(
        geometry,
        dtypes,
        chip,
        scen_b16,
        decode_par=par_pp4,
        decode_topo=topology,
        replica_batch_cap=batch_b,
        concurrency=batch_b,
    )
    assert bound_b16_ms > 0.0
    assert bound_b16_ms <= expected_pp_cycle_ms + 1e-6
    cap_rate = pool_capacity_bound(
        geometry,
        dtypes,
        chip,
        scen_b16,
        decode_par=par_pp4,
        decode_topo=topology,
        replica_batch_cap=batch_b,
    )
    assert math.isfinite(cap_rate)
    assert cap_rate > 0.0


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
@pytest.mark.parametrize("topo_name", ["2x2x1", "2x2x2", "2x2x4"])
def test_physics_invariants_hold_for_every_candidate(
    fixture_name: str,
    topo_name: str,
) -> None:
    """Check bound<=envelope<=est, ceiling>=tput, HBM fit, and batch ordering."""
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES[topo_name]
    scenario = TrafficScenario(
        name="invariant-sweep",
        isl=4096,
        osl=512,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1, 16),
        kv_working_set_turns=1.0,
    )
    mixed_plan = solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", topologies=(topology,)),
    )
    disagg_opts = SolveOptions(
        mode="disagg",
        max_chips=topology.num_chips * 2,
        topologies=(topology,),
        include_pairs=topo_name == "2x2x1",
    )
    disagg_plan = solve_serving_plan(geometry, dtypes, chip, scenario, disagg_opts)
    for serving_plan in (mixed_plan, disagg_plan):
        if (
            serving_plan.search
            and serving_plan.search.slo_met > 0
            and serving_plan.search.pairs_evaluated
        ):
            assert serving_plan.recommended is not None
            assert serving_plan.recommended.is_pareto is True
        for point in serving_plan.candidates:
            assert point.bound_tpot_ms <= point.envelope_tpot_ms + 1e-6
            assert point.envelope_tpot_ms <= point.est_tpot_ms + 1e-6
            assert point.bound_ttft_ms <= point.envelope_ttft_ms + 1e-6
            assert point.envelope_ttft_ms <= point.est_ttft_ms + 1e-6
            assert (
                point.token_throughput_per_chip
                <= point.floor_throughput_per_chip + 1e-4
            )
            assert (
                point.decode_pool.hbm_used_gb <= point.decode_pool.hbm_limit_gb + 1e-6
            )
            if point.prefill_pool is not None:
                assert (
                    point.prefill_pool.hbm_used_gb
                    <= point.prefill_pool.hbm_limit_gb + 1e-6
                )
        for concurrency in scenario.concurrencies:
            at_c = [
                point_item
                for point_item in serving_plan.candidates
                if point_item.concurrency == concurrency
            ]
            if at_c:
                assert any(point_item.is_pareto for point_item in at_c)

    if topo_name in ("2x2x2", "2x2x4") and mixed_plan.candidates:
        assert any(
            point_item.decode_pool.pp > 1 for point_item in mixed_plan.candidates
        )
        assert all(
            point_item.decode_pool.pcp == 1 for point_item in mixed_plan.candidates
        )
        assert any(record.pool.pcp > 1 for record in disagg_plan.prefill_pools)

    # Batch monotonicity: decode step hard floor at b=16 >= b=1.
    ref_tp = math.gcd(topology.num_cores, geometry.num_heads)
    par_ref = Parallel(
        tp=ref_tp,
        dp=topology.num_cores // ref_tp,
        ep=topology.num_cores,
        moe="ep",
    )
    sf_b1 = step_floor(
        geometry,
        chip,
        par_ref,
        StepShape(batch=1, rows_per_seq=1, context=1024),
        FloorOptions(dtypes=dtypes, topology=topology),
    )
    sf_b16 = step_floor(
        geometry,
        chip,
        par_ref,
        StepShape(batch=16, rows_per_seq=1, context=1024),
        FloorOptions(dtypes=dtypes, topology=topology),
    )
    assert sf_b16.hard_floor_s >= sf_b1.hard_floor_s - 1e-12


@pytest.mark.parametrize(("fixture_label", "filename"), _BASIS_FIXTURE_SPECS)
def test_physics_min_step_pruning_and_invariants_across_all_4_basis_fixtures(
    fixture_label: str,
    filename: str,
) -> None:
    """Verify unpadded bounds, ordering invariants, and impossible-SLO pruning."""
    config = load_locked_config(filename)
    geometry = from_hf_config(config)
    dtypes = dtypes_from_hf_config(config)
    chip = CHIPS["tpu7x"]
    topology = TOPOLOGIES["2x2x2"]
    parallel = Parallel(
        tp=8,
        dp=2,
        ep=16 if geometry.num_experts > 0 else 1,
        moe="ep" if geometry.num_experts > 0 else "tp_slice",
        moe_dispatch="ag_ep" if geometry.num_experts > 0 else "allreduce",
        ranks_per_chip=topology.cores_per_chip,
    )
    shape = StepShape(batch=4, rows_per_seq=1, context=1024)
    floor_result = step_floor(
        geometry,
        chip,
        parallel,
        shape,
        FloorOptions(dtypes=dtypes, topology=topology),
    )
    hbm_s, mm_s, vec_s, link_load = unpadded_strict_resource_buckets(
        geometry,
        chip,
        parallel,
        shape,
        UnpaddedFloorOptions(dtypes=dtypes, topology=topology),
    )
    coll_s = eval_link_subset_bound_s(link_load, chip, topology)
    assert max(hbm_s, mm_s, vec_s, coll_s) <= floor_result.resource_bound_s + _EPS_TOL

    scenario = TrafficScenario(
        name=f"physics-{fixture_label}",
        isl=1536,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
    )
    max_chips = 16
    serving_plan = solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=max_chips),
    )
    assert serving_plan.candidates, fixture_label
    for point in serving_plan.candidates:
        assert point.bound_ttft_ms <= point.envelope_ttft_ms + _EPS_MS
        assert point.envelope_ttft_ms <= point.est_ttft_ms + _EPS_MS
        assert point.bound_tpot_ms <= point.envelope_tpot_ms + _EPS_MS
        assert point.envelope_tpot_ms <= point.est_tpot_ms + _EPS_MS
        assert (
            point.token_throughput_per_chip
            <= point.floor_throughput_per_chip + _EPS_TPUT
        )

    min_tpot_bound = min(
        point_item.bound_tpot_ms for point_item in serving_plan.candidates
    )
    impossible_scen = replace(
        scenario,
        name=f"physics-tight-{fixture_label}",
        tpot_slo_ms=min_tpot_bound * 0.5,
    )
    ruled_out_plan = solve_serving_plan(
        geometry,
        dtypes,
        chip,
        impossible_scen,
        SolveOptions(mode="mixed", max_chips=max_chips),
    )
    assert ruled_out_plan.candidates
    assert ruled_out_plan.recommended is None
    assert ruled_out_plan.search is not None
    assert ruled_out_plan.search.not_ruled_out == 0
    assert all(
        point_item.slo_verdict == SLO_VERDICT_RULED_OUT
        for point_item in ruled_out_plan.candidates
    )


def _check_disagg_pp_part_invariants(
    models: tuple[tuple[ModelGeometry, Dtypes], ...],
    chip_base: ChipSpec,
) -> None:
    """Verify disagg PP partition candidates match pp_part-aware solver bounds."""
    disagg_scen = TrafficScenario(
        name="prop-disagg-pp-part",
        isl=4096,
        osl=256,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8, 64),
        kv_working_set_turns=1.0,
    )
    pp_candidates_checked = 0
    for geometry, dtypes in models:
        disagg_plan = solve_serving_plan(
            geometry,
            dtypes,
            chip_base,
            disagg_scen,
            SolveOptions(
                mode="disagg",
                max_chips=16,
                topologies=(TOPOLOGIES["2x2x1"], TOPOLOGIES["2x2x2"]),
                include_pairs=True,
            ),
        )
        for point in disagg_plan.candidates:
            pre_pool = point.prefill_pool
            if pre_pool is None or pre_pool.pp <= 1:
                continue
            pp_candidates_checked += 1
            pre_topo = TOPOLOGIES[pre_pool.topology]
            dec_topo = TOPOLOGIES[point.decode_pool.topology]
            pre_par = pool_to_parallel(pre_pool)
            dec_par = pool_to_parallel(point.decode_pool)
            pre_pp_part = pre_pool.pp_layer_partition
            b_cap = point.decode_pool.resident_batch_cap
            assert b_cap is not None
            assert b_cap >= 1
            pre_ttft_ms = bound_ttft_ms(
                geometry,
                dtypes,
                chip_base,
                disagg_scen,
                prefill_par=pre_par,
                prefill_topo=pre_topo,
                decode_topo=dec_topo,
                spec_k=disagg_plan.spec_k,
                pp_part=pre_pp_part,
                activation_model=disagg_plan.activation_model,
            )
            assert point.bound_ttft_ms == pytest.approx(pre_ttft_ms, rel=_MATCH_REL_TOL)
            assert point.bound_ttft_ms <= point.envelope_ttft_ms + _EPS_MS
            rate_bound = request_rate_bound(
                geometry,
                dtypes,
                chip_base,
                disagg_scen,
                prefill_par=pre_par,
                prefill_topo=pre_topo,
                decode_par=dec_par,
                decode_topo=dec_topo,
                replica_batch_cap=b_cap,
                concurrency=point.concurrency,
                prefill_instances=pre_pool.instances,
                decode_instances=point.decode_pool.instances,
                spec_k=disagg_plan.spec_k,
                activation_model=disagg_plan.activation_model,
                pp_part=pre_pp_part,
            )
            expected_floor = floor_throughput_per_chip(
                geometry,
                dtypes,
                chip_base,
                disagg_scen,
                prefill_par=pre_par,
                prefill_topo=pre_topo,
                decode_par=dec_par,
                decode_topo=dec_topo,
                replica_batch_cap=b_cap,
                concurrency=point.concurrency,
                prefill_instances=pre_pool.instances,
                decode_instances=point.decode_pool.instances,
                spec_k=disagg_plan.spec_k,
                activation_model=disagg_plan.activation_model,
                total_chips=point.total_chips,
                pp_part=pre_pp_part,
            )
            assert expected_floor <= point.floor_throughput_per_chip + _EPS_TPUT
            x_rate = (
                point.token_throughput_per_chip
                * float(point.total_chips)
                / float(disagg_scen.isl + disagg_scen.osl)
            )
            assert x_rate <= rate_bound + _EPS_TPUT
    assert pp_candidates_checked >= 1


def test_bound_ordering_holds_over_generated_inputs() -> None:
    """Verify deterministic step-ordering and strict-bucket bounds across configs."""
    cfgs = tuple(load_locked_config(fname) for fname in LOCKED_FIXTURE_FILES)
    models = tuple((from_hf_config(c), dtypes_from_hf_config(c)) for c in cfgs)
    chip_base = CHIPS["tpu7x"]

    rng = _DeterministicSampler(_PROPERTY_SEED)
    for _ in range(_STEP_SAMPLES):
        geometry, dtypes = rng.choice(models)
        topology = TOPOLOGIES[rng.choice(_SAMPLE_TOPOLOGIES)]
        cores = topology.num_cores
        tp_choices = [
            tp for tp in (1, 2, 4, 8) if tp <= cores and _valid_step_tp(geometry, tp)
        ]
        tp = rng.choice(tp_choices)
        dp = max(1, cores // tp)
        ep = tp * dp if geometry.num_experts > 0 else 1
        parallel = Parallel(
            tp=tp,
            dp=dp,
            ep=ep,
            moe="ep" if ep > 1 else "tp_slice",
            moe_dispatch="ag_ep" if ep > 1 else "allreduce",
            ranks_per_chip=topology.cores_per_chip,
        )
        is_decode = rng.choice((True, False))
        shape = (
            StepShape(
                batch=rng.choice(_SAMPLE_BATCHES),
                rows_per_seq=1,
                context=_CONTINUITY_ISL,
            )
            if is_decode
            else StepShape(
                batch=0,
                rows_per_seq=0,
                prefill_tokens=rng.choice(_SAMPLE_PREFILL_TOKENS),
                prefix_hit_rate=rng.choice(_SAMPLE_HIT_RATES),
            )
        )
        floor_result = step_floor(
            geometry,
            chip_base,
            parallel,
            shape,
            FloorOptions(dtypes=dtypes, topology=topology),
        )
        assert floor_result.hard_floor_s <= floor_result.envelope_floor_s + _EPS_TOL
        assert (
            floor_result.envelope_floor_s <= floor_result.serial_estimate_s + _EPS_TOL
        )
        hbm_s, mm_s, vec_s, link_load = unpadded_strict_resource_buckets(
            geometry,
            chip_base,
            parallel,
            shape,
            UnpaddedFloorOptions(dtypes=dtypes, topology=topology),
        )
        coll_s = eval_link_subset_bound_s(link_load, chip_base, topology)
        assert (
            max(hbm_s, mm_s, vec_s, coll_s) <= floor_result.resource_bound_s + _EPS_TOL
        )


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_disagg_pp_part_invariants(fixture_name: str) -> None:
    """Verify disagg PP partition candidates match pp_part-aware bounds per fixture."""
    bundle = load_locked_bundle(fixture_name)
    _check_disagg_pp_part_invariants(
        ((bundle.geometry, bundle.dtypes),),
        CHIPS["tpu7x"],
    )


@pytest.mark.parametrize(
    ("mode", "budget"),
    [("mixed", _DEFAULT_MAX_CHIPS), ("disagg", _DISAGG_MAX_CHIPS)],
)
def test_bound_is_continuous_at_zero_think_time(
    mode: Literal["mixed", "disagg"],
    budget: int,
) -> None:
    """Verify bounds vary smoothly as think_time_s -> 0+."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    scen_zero = TrafficScenario(
        name="cont-zero-think",
        isl=_CONTINUITY_ISL,
        osl=_CONTINUITY_OSL,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(_CONTINUITY_CONC,),
        kv_working_set_turns=1.0,
    )
    scen_eps = replace(scen_zero, think_time_s=_TINY_THINK_TIME_S)
    opts = SolveOptions(
        mode=mode,
        max_chips=budget,
        include_pairs=mode == "disagg",
        prefill_topology="2x2x1" if mode == "disagg" else None,
        decode_topology="2x2x1" if mode == "disagg" else None,
        pd_ratio=(1, 1) if mode == "disagg" else None,
    )
    plan_zero = solve_serving_plan(geometry, dtypes, chip, scen_zero, opts)
    plan_eps = solve_serving_plan(geometry, dtypes, chip, scen_eps, opts)
    zero_by_key = {_point_key(p): p for p in plan_zero.candidates}
    eps_by_key = {_point_key(p): p for p in plan_eps.candidates}
    assert zero_by_key
    assert set(zero_by_key) == set(eps_by_key)
    for key, pt_zero in zero_by_key.items():
        pt_eps = eps_by_key[key]
        assert pt_zero.bound_tpot_ms == pytest.approx(
            pt_eps.bound_tpot_ms, rel=_CONTINUITY_REL_TOL
        )
        assert pt_zero.bound_ttft_ms == pytest.approx(
            pt_eps.bound_ttft_ms, rel=_CONTINUITY_REL_TOL
        )
        assert pt_zero.floor_throughput_per_chip == pytest.approx(
            pt_eps.floor_throughput_per_chip, rel=_CONTINUITY_REL_TOL
        )
        assert pt_zero.min_decode_seqs == pytest.approx(
            pt_eps.min_decode_seqs, rel=_CONTINUITY_REL_TOL
        )


def test_bound_is_continuous_at_full_hit_rate() -> None:
    """Verify bounds vary smoothly as prefix_hit_rate -> 1-."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    scen_full = TrafficScenario(
        name="cont-full-hit",
        isl=_CONTINUITY_ISL,
        osl=_CONTINUITY_OSL,
        prefix_hit_rate=1.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(_CONTINUITY_CONC,),
        kv_working_set_turns=1.0,
    )
    scen_near = replace(scen_full, prefix_hit_rate=1.0 - _TINY_HIT_EPS)
    topology = TOPOLOGIES["2x2x1"]
    parallel = Parallel(
        tp=4,
        dp=2,
        ep=8,
        moe="ep",
        moe_dispatch="ag_ep",
        ranks_per_chip=topology.cores_per_chip,
    )
    ttft_full = bound_ttft_ms(
        geometry, dtypes, chip, scen_full, prefill_par=parallel, prefill_topo=topology
    )
    ttft_near = bound_ttft_ms(
        geometry, dtypes, chip, scen_near, prefill_par=parallel, prefill_topo=topology
    )
    env_full = envelope_ttft_ms(
        geometry, dtypes, chip, scen_full, prefill_par=parallel, prefill_topo=topology
    )
    env_near = envelope_ttft_ms(
        geometry, dtypes, chip, scen_near, prefill_par=parallel, prefill_topo=topology
    )
    assert ttft_full > 0.0
    assert ttft_full == pytest.approx(ttft_near, rel=_CONTINUITY_REL_TOL)
    assert env_full == pytest.approx(env_near, rel=_CONTINUITY_REL_TOL)

    plan_full = solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scen_full,
        SolveOptions(mode="mixed", max_chips=_DEFAULT_MAX_CHIPS),
    )
    plan_near = solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scen_near,
        SolveOptions(mode="mixed", max_chips=_DEFAULT_MAX_CHIPS),
    )
    full_by_key = {_point_key(p): p for p in plan_full.candidates}
    near_by_key = {_point_key(p): p for p in plan_near.candidates}
    assert full_by_key
    for key, pt_full in full_by_key.items():
        pt_near = near_by_key[key]
        assert pt_full.bound_ttft_ms == pytest.approx(
            pt_near.bound_ttft_ms, rel=_CONTINUITY_REL_TOL
        )
        assert pt_full.bound_tpot_ms == pytest.approx(
            pt_near.bound_tpot_ms, rel=_CONTINUITY_REL_TOL
        )


def test_supplied_constraint_never_lowers_a_bound() -> None:
    """Reject negative reserve constraints and ensure valid constraints raise bounds."""
    with pytest.raises(ValueError, match="hbm_reserve_gb"):
        SolveOptions(hbm_reserve_gb=-_ONE_GB)

    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    scenario = TrafficScenario(
        name="supplied-constraints",
        isl=_CONTINUITY_ISL,
        osl=_CONTINUITY_OSL,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(_RESERVE_CONC,),
        kv_working_set_turns=1.0,
    )
    base_plan = solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=_DEFAULT_MAX_CHIPS, hbm_reserve_gb=0.0),
    )
    res_plan = solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="mixed", max_chips=_DEFAULT_MAX_CHIPS, hbm_reserve_gb=_TEST_RESERVE_GB
        ),
    )
    base_map = {_point_key(p): p for p in base_plan.candidates}
    res_map = {_point_key(p): p for p in res_plan.candidates}
    shared_keys = set(base_map) & set(res_map)
    assert shared_keys
    for key in shared_keys:
        base_pt = base_map[key]
        res_pt = res_map[key]
        assert res_pt.bound_tpot_ms >= base_pt.bound_tpot_ms - _EPS_MS
        assert res_pt.bound_ttft_ms >= base_pt.bound_ttft_ms - _EPS_MS
        assert res_pt.envelope_tpot_ms >= base_pt.envelope_tpot_ms - _EPS_MS
        assert res_pt.envelope_ttft_ms >= base_pt.envelope_ttft_ms - _EPS_MS
        assert (
            res_pt.floor_throughput_per_chip
            <= base_pt.floor_throughput_per_chip + _EPS_TPUT
        )

    pigeon_opts = SolveOptions(
        mode="mixed",
        max_chips=_DEFAULT_MAX_CHIPS,
        activation_model=ExpertActivationModel(regime="pigeonhole"),
    )
    hull_opts = SolveOptions(
        mode="mixed",
        max_chips=_DEFAULT_MAX_CHIPS,
        activation_model=ExpertActivationModel(
            regime="empirical_hull",
            decode_token_grid=_HULL_GRID,
            decode_active_experts=_HULL_EXPERTS,
            prefill_token_grid=_HULL_GRID,
            prefill_active_experts=_HULL_EXPERTS,
        ),
    )
    pigeon_plan = solve_serving_plan(geometry, dtypes, chip, scenario, pigeon_opts)
    hull_plan = solve_serving_plan(geometry, dtypes, chip, scenario, hull_opts)
    pigeon_map = {_point_key(p): p for p in pigeon_plan.candidates}
    hull_map = {_point_key(p): p for p in hull_plan.candidates}
    assert set(pigeon_map) == set(hull_map)
    for key, p_pt in pigeon_map.items():
        h_pt = hull_map[key]
        assert h_pt.bound_tpot_ms == pytest.approx(
            p_pt.bound_tpot_ms, rel=_MATCH_REL_TOL
        )
        assert h_pt.bound_ttft_ms == pytest.approx(
            p_pt.bound_ttft_ms, rel=_MATCH_REL_TOL
        )
        assert h_pt.envelope_tpot_ms >= h_pt.bound_tpot_ms - _EPS_MS
        assert h_pt.envelope_ttft_ms >= h_pt.bound_ttft_ms - _EPS_MS


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_spec_zero_weights_draft_buckets_all_dtypes(fixture_name: str) -> None:
    """Speculative zero_weights strips weight HBM and matches draft buckets."""
    bundle = load_locked_bundle(fixture_name)
    geometry, dtypes = bundle.geometry, bundle.dtypes
    chip = CHIPS["tpu7x"]
    parallel = Parallel(tp=8, ep=8, moe="ep")
    spec_k = 3
    shape = StepShape(batch=4, rows_per_seq=1, context=1024)
    hbm_with_w, _, _, _ = unpadded_strict_resource_buckets(
        geometry,
        chip,
        parallel,
        shape,
        UnpaddedFloorOptions(dtypes=dtypes, spec_k=spec_k, zero_weights=False),
    )
    hbm_spec, _, vec_spec, _ = unpadded_strict_resource_buckets(
        geometry,
        chip,
        parallel,
        shape,
        UnpaddedFloorOptions(dtypes=dtypes, spec_k=spec_k, zero_weights=True),
    )
    hbm_base, _, vec_base, _ = unpadded_strict_resource_buckets(
        geometry,
        chip,
        parallel,
        shape,
        UnpaddedFloorOptions(dtypes=dtypes, spec_k=0, zero_weights=True),
    )
    is_dspark = geometry.draft is not None and geometry.draft.kind == "dspark"
    draft_scale = 1.0 if is_dspark else float(spec_k)
    draft_rows_per_seq = spec_k if is_dspark else 1
    hbm_draft, _, vec_draft, _ = unpadded_strict_resource_buckets(
        _draft_geom_for_spec(geometry),
        chip,
        parallel,
        StepShape(
            batch=4,
            rows_per_seq=draft_rows_per_seq,
            context=1024,
            state_writes=1,
        ),
        UnpaddedFloorOptions(dtypes=dtypes, spec_k=0, zero_weights=True),
    )
    assert hbm_spec < hbm_with_w
    assert hbm_spec == pytest.approx(hbm_base + draft_scale * hbm_draft, rel=1e-12)
    assert vec_spec == pytest.approx(vec_base + draft_scale * vec_draft, rel=1e-12)


def test_spec_zero_weights_dspark_single_pass_vector() -> None:
    """Verify DSpark uses single-pass spec_k-row draft scaling under zero_weights."""
    config = load_locked_config("qwen3_5_397b_fp8.json")
    base_geom = from_hf_config(config)
    dspark_geom = replace(
        base_geom,
        draft=DraftSpec(
            kind="dspark",
            num_layers=2,
            layer_kind="sliding_attention",
            dense_inter=base_geom.dense_inter or 2048,
            sliding_window=128,
            block_size=3,
            fc_in_mult=2,
        ),
    )
    dtypes = dtypes_from_hf_config(config)
    chip = CHIPS["tpu7x"]
    parallel = Parallel(tp=8, ep=8, moe="ep")
    spec_k = 3
    shape = StepShape(batch=4, rows_per_seq=1, context=1024)
    hbm_spec, _, vec_spec, _ = unpadded_strict_resource_buckets(
        dspark_geom,
        chip,
        parallel,
        shape,
        UnpaddedFloorOptions(dtypes=dtypes, spec_k=spec_k, zero_weights=True),
    )
    hbm_base, _, vec_base, _ = unpadded_strict_resource_buckets(
        dspark_geom,
        chip,
        parallel,
        shape,
        UnpaddedFloorOptions(dtypes=dtypes, spec_k=0, zero_weights=True),
    )
    hbm_draft, _, vec_draft, _ = unpadded_strict_resource_buckets(
        _draft_geom_for_spec(dspark_geom),
        chip,
        parallel,
        StepShape(batch=4, rows_per_seq=spec_k, context=1024, state_writes=1),
        UnpaddedFloorOptions(dtypes=dtypes, spec_k=0, zero_weights=True),
    )
    hbm_1row, _, vec_1row, _ = unpadded_strict_resource_buckets(
        _draft_geom_for_spec(dspark_geom),
        chip,
        parallel,
        StepShape(batch=4, rows_per_seq=1, context=1024, state_writes=1),
        UnpaddedFloorOptions(dtypes=dtypes, spec_k=0, zero_weights=True),
    )
    assert hbm_spec == pytest.approx(hbm_base + hbm_draft, rel=1e-12)
    assert vec_spec == pytest.approx(vec_base + vec_draft, rel=1e-12)
    assert vec_draft < float(spec_k) * vec_1row
    assert hbm_draft != pytest.approx(float(spec_k) * hbm_1row, rel=1e-6)


def test_golden_scenario_grid_metadata() -> None:
    """Golden grid stays compact (<=2500 B/scenario), complete, and non-empty."""
    golden_path = Path(__file__).resolve().parent / "golden" / "scenarios.json"
    assert golden_path.exists()
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    expected_count = (
        len(regen_golden.GOLDEN_CHECKPOINTS)
        * len(regen_golden.GOLDEN_SLICES)
        * len(regen_golden.GOLDEN_MODES)
        * len(regen_golden.GOLDEN_PRESETS)
    )
    assert golden_path.stat().st_size <= (
        expected_count * _MAX_GOLDEN_BYTES_PER_SCENARIO
    )
    assert data["scenario_count"] == expected_count
    assert len(data["scenarios"]) == expected_count
    for key, entry in data["scenarios"].items():
        assert entry["candidate_count"] > 0, f"Empty golden scenario: {key}"


@pytest.mark.parametrize(
    "sample_case",
    _GOLDEN_SAMPLE_CASES,
    ids=[f"{c[0]}-{c[2]}-{c[4]}-{c[5]}" for c in _GOLDEN_SAMPLE_CASES],
)
def test_golden_scenario_grid_matches(
    sample_case: tuple[str, str, str, int, str, str],
) -> None:
    """Sampled golden scenario entries match live CLI generation verbatim."""
    ckpt_id, fixture_name, slice_name, max_chips, mode, preset = sample_case
    golden_path = Path(__file__).resolve().parent / "golden" / "scenarios.json"
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    key = f"{ckpt_id}__{slice_name}__{mode}__{preset}"
    live = regen_golden.run_one_scenario(
        ckpt_id, fixture_name, slice_name, max_chips, (mode, preset)
    )
    assert live == data["scenarios"][key], f"Golden drift on {key}"


def test_docs_tables_match_generator() -> None:
    """Generated doc tables file matches render_docs_tables.py --check."""
    assert render_docs_tables.main(["--check"]) == 0


def test_unpadded_capacity_bounds_stay_finite_for_short_isl_and_full_hit() -> None:
    """Short prefill and full prefix hit produce positive continuous unpadded bounds."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    topo_small = TOPOLOGIES["2x2x1"]
    topo_pcp8 = TOPOLOGIES["2x2x2"]
    scenario_full_hit = TrafficScenario(
        name="short-full-hit",
        isl=1,
        osl=1,
        prefix_hit_rate=1.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
    )
    mixed_full = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario_full_hit,
        SolveOptions(mode="mixed", topologies=(topo_small,)),
    )
    assert mixed_full.candidates
    for pt in mixed_full.candidates:
        assert math.isfinite(pt.bound_ttft_ms)
        assert math.isfinite(pt.floor_request_rate_qps)
        assert math.isfinite(pt.floor_throughput_per_chip)
        assert math.isfinite(pt.floor_output_throughput_per_chip)
    assert format_solve_json(build_solve_payload(mixed_full, chip=chip))

    pcp8_par = Parallel(tp=1, dp=1, ep=1, pp=1, pcp=8)
    scenario_short_pcp8 = TrafficScenario(
        name="short-isl-pcp8",
        isl=4,
        osl=1,
        prefix_hit_rate=0.9,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
    )
    cap_pcp8 = pool_capacity_bound(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario_short_pcp8,
        decode_par=pcp8_par,
        decode_topo=topo_pcp8,
        replica_batch_cap=1,
        concurrency=1,
    )
    req_pcp8 = request_rate_bound(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario_short_pcp8,
        decode_par=pcp8_par,
        decode_topo=topo_pcp8,
        replica_batch_cap=1,
        concurrency=1,
    )
    ttft_pcp8 = bound_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario_short_pcp8,
        prefill_par=pcp8_par,
        prefill_topo=topo_pcp8,
    )
    assert math.isfinite(cap_pcp8)
    assert cap_pcp8 > 0.0
    assert math.isfinite(req_pcp8)
    assert req_pcp8 > 0.0
    assert math.isfinite(ttft_pcp8)
    assert ttft_pcp8 > 0.0

    mixed_pcp8 = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario_short_pcp8,
        SolveOptions(mode="mixed", topologies=(topo_pcp8,)),
    )
    assert mixed_pcp8.candidates
    for pt in mixed_pcp8.candidates:
        assert math.isfinite(pt.bound_ttft_ms)
        assert math.isfinite(pt.floor_request_rate_qps)
        assert math.isfinite(pt.floor_throughput_per_chip)
    assert format_solve_json(build_solve_payload(mixed_pcp8, chip=chip))

    disagg_pcp8 = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario_short_pcp8,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=topo_pcp8.num_chips * 2,
            topologies=(topo_pcp8,),
        ),
    )
    assert disagg_pcp8.candidates
    for pt in disagg_pcp8.candidates:
        assert math.isfinite(pt.bound_ttft_ms)
        assert math.isfinite(pt.floor_request_rate_qps)
        assert math.isfinite(pt.floor_throughput_per_chip)
    assert format_solve_json(build_solve_payload(disagg_pcp8, chip=chip))


def test_osl_one_verdict_ignores_tpot_slo_across_mixed_and_disagg() -> None:
    """OSL=1 prefill-only workloads ignore tpot_slo_ms for verdicts and warnings."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = CHIPS["tpu7x"]
    topo = TOPOLOGIES["2x2x1"]
    scenario = TrafficScenario(
        name="osl1-ignore-tpot-slo",
        isl=2048,
        osl=1,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
        ttft_slo_ms=60_000.0,
        tpot_slo_ms=0.001,
    )
    mixed_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", topologies=(topo,)),
    )
    disagg_plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=topo.num_chips * 2,
            topologies=(topo,),
        ),
    )
    for plan_result in (mixed_plan, disagg_plan):
        assert plan_result.candidates
        assert plan_result.recommended is not None
        assert plan_result.recommended.slo_verdict == SLO_VERDICT_ESTIMATE_MEETS
        assert plan_result.recommended.slo_met is True
        assert plan_result.search is not None
        assert plan_result.search.not_ruled_out > 0
        assert plan_result.search.envelope_feasible > 0
        assert not any("tpot_slo_ms" in w for w in plan_result.warnings)

    high_conc = 10_000
    assert (
        _apply_capacity_ceiling_verdict(
            scenario,
            SLO_VERDICT_ESTIMATE_MEETS,
            concurrency=high_conc,
            pool_capacity_req_s=1.0,
        )
        == SLO_VERDICT_ESTIMATE_MEETS
    )

    scenario_high_tpot = replace(scenario, concurrencies=(high_conc,))
    scenario_high_no_tpot = replace(scenario_high_tpot, tpot_slo_ms=None)
    for mode, disagg_flag, max_chips in (
        ("mixed", False, None),
        ("disagg", True, topo.num_chips * 2),
    ):
        opts = SolveOptions(
            mode=mode,
            include_pairs=disagg_flag,
            max_chips=max_chips,
            topologies=(topo,),
        )
        with_tpot = solve_serving_plan(
            bundle.geometry, bundle.dtypes, chip, scenario_high_tpot, opts
        )
        without_tpot = solve_serving_plan(
            bundle.geometry, bundle.dtypes, chip, scenario_high_no_tpot, opts
        )
        assert with_tpot.recommended is not None
        assert without_tpot.recommended is not None
        assert with_tpot.recommended.slo_verdict == without_tpot.recommended.slo_verdict
        assert with_tpot.search is not None
        assert without_tpot.search is not None
        assert with_tpot.search.not_ruled_out == without_tpot.search.not_ruled_out
        assert (
            with_tpot.search.envelope_feasible == without_tpot.search.envelope_feasible
        )

    scenario_unknown_think = replace(scenario, think_time_s=None, ttft_slo_ms=None)
    for opts in (
        SolveOptions(mode="mixed", topologies=(topo,)),
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=topo.num_chips * 2,
            topologies=(topo,),
        ),
    ):
        plan_no_think = solve_serving_plan(
            bundle.geometry, bundle.dtypes, chip, scenario_unknown_think, opts
        )
        assert UNKNOWN_THINK_TIME_WARNING not in plan_no_think.warnings
        assert not any("tpot_slo_ms" in w for w in plan_no_think.warnings)

    scenario_ttft_ruled = replace(scenario, ttft_slo_ms=0.001)
    plan_ttft_ruled = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario_ttft_ruled,
        SolveOptions(mode="mixed", topologies=(topo,)),
    )
    assert plan_ttft_ruled.ruled_out_candidates
    sample_ruled = plan_ttft_ruled.ruled_out_candidates[0]
    ruled_spec = format_parallelism(asdict(sample_ruled.decode_pool))
    ref_rep = reference_layout_report(plan_ttft_ruled, ruled_spec, "")
    assert ref_rep["found"] is True
    assert ref_rep["ruled_out"] is True
    assert "TTFT lower bound" in ref_rep["rejected_by"]
    assert "TPOT" not in ref_rep["rejected_by"]


def test_disagg_ttft_bound_and_rate_ceiling_include_dcn_transfer() -> None:
    """Disagg TTFT bounds, envelopes, and closed-loop rate ceilings price DCN xfer."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip_base = CHIPS["tpu7x"]
    one_gbps_bytes = 1.0e9 / 8.0
    slow_dcn_chip = replace(chip_base, dcn_bw=one_gbps_bytes)
    topo = TOPOLOGIES["2x2x1"]
    par = Parallel(
        tp=8,
        dp=1,
        pp=1,
        ep=8,
        moe="ep",
        ranks_per_chip=topo.cores_per_chip,
    )
    scen_uncached = TrafficScenario(
        name="dcn-floor-uncached",
        isl=8192,
        osl=128,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
    )
    pref_only_ttft_ms = bound_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        slow_dcn_chip,
        scen_uncached,
        prefill_par=par,
        prefill_topo=topo,
    )
    disagg_ttft_ms = bound_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        slow_dcn_chip,
        scen_uncached,
        prefill_par=par,
        prefill_topo=topo,
        decode_topo=topo,
    )
    disagg_env_ms = envelope_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        slow_dcn_chip,
        scen_uncached,
        prefill_par=par,
        prefill_topo=topo,
        decode_topo=topo,
    )
    wire_bd = hbm_breakdown_per_core_bytes(
        bundle.geometry,
        bundle.dtypes,
        Parallel(tp=1, pp=1, ranks_per_chip=slow_dcn_chip.cores_per_chip),
        SeqKvLayout(
            1, scen_uncached.isl, physical_kv_layout=False, include_mtp_kv=False
        ),
        chip=slow_dcn_chip,
    )
    expected_xfer_ms = (
        (wire_bd.kv + wire_bd.state)
        / (float(topo.num_chips) * slow_dcn_chip.dcn_bw)
        * UNIT_MILLIS_PER_SECOND
    )
    assert disagg_ttft_ms == pytest.approx(
        pref_only_ttft_ms + expected_xfer_ms, rel=1e-6
    )
    assert disagg_env_ms >= disagg_ttft_ms - _EPS_MS

    rate_bound = request_rate_bound(
        bundle.geometry,
        bundle.dtypes,
        slow_dcn_chip,
        scen_uncached,
        prefill_par=par,
        prefill_topo=topo,
        decode_par=par,
        decode_topo=topo,
        replica_batch_cap=1,
        concurrency=1,
    )
    dec_b1_ms = bound_tpot_ms(
        bundle.geometry,
        bundle.dtypes,
        slow_dcn_chip,
        scen_uncached,
        decode_par=par,
        decode_topo=topo,
        replica_batch_cap=1,
        concurrency=1,
    )
    dec_cycle_s = float(scen_uncached.osl - 1) * dec_b1_ms / UNIT_MILLIS_PER_SECOND
    expected_closed_loop_qps = 1.0 / (
        disagg_ttft_ms / UNIT_MILLIS_PER_SECOND + dec_cycle_s
    )
    assert rate_bound == pytest.approx(expected_closed_loop_qps, rel=1e-6)
    assert rate_bound < 1.0 / (expected_xfer_ms / UNIT_MILLIS_PER_SECOND)

    for hit_rate in (0.0, 1.0):
        scen_case = replace(
            scen_uncached,
            name=f"dcn-floor-hit-{hit_rate:.1f}",
            prefix_hit_rate=hit_rate,
        )
        plan = solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            slow_dcn_chip,
            scen_case,
            SolveOptions(
                mode="disagg",
                max_chips=8,
                topologies=(topo,),
                prefill_topology="2x2x1",
                decode_topology="2x2x1",
                pd_ratio=(1, 1),
                include_pairs=True,
            ),
        )
        assert plan.candidates
        for pt in plan.candidates:
            assert pt.bound_ttft_ms <= pt.est_ttft_ms + _EPS_MS
            assert pt.bound_tpot_ms <= pt.est_tpot_ms + _EPS_MS
        exact_pt = next(
            pt
            for pt in plan.candidates
            if pt.prefill_pool is not None
            and pt.prefill_pool.dp == 1
            and pt.decode_pool.dp == 1
        )
        exact_pref_pool = exact_pt.prefill_pool
        assert exact_pref_pool is not None
        if hit_rate == 1.0:
            pref_only_hit1 = bound_ttft_ms(
                bundle.geometry,
                bundle.dtypes,
                slow_dcn_chip,
                scen_case,
                prefill_par=pool_to_parallel(exact_pref_pool),
                prefill_topo=topo,
                decode_topo=topo,
                pp_part=exact_pref_pool.pp_layer_partition,
                spec_k=plan.spec_k,
            )
            assert exact_pt.bound_ttft_ms == pytest.approx(pref_only_hit1, rel=1e-6)
        else:
            assert exact_pt.bound_ttft_ms > pref_only_ttft_ms + 0.5 * expected_xfer_ms


def _setup_compact_qwen_slow_dcn_case() -> tuple[
    ModelGeometry,
    Dtypes,
    SliceTopology,
    ChipSpec,
    TrafficScenario,
    ServingPlan,
    float,
]:
    """Build compact hybrid Qwen slow-DCN plan and raw KV/state wire bytes."""
    raw_cfg = load_locked_config("qwen3_5_397b_fp8.json")
    raw_text = raw_cfg["text_config"]
    assert isinstance(raw_text, dict)
    compact_text = dict(raw_text)
    compact_text.pop("full_attention_interval", None)
    compact_text["num_hidden_layers"] = 4
    compact_text["layer_types"] = [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
    compact_cfg = {**raw_cfg, "text_config": compact_text}
    geometry = from_hf_config(compact_cfg)
    dtypes = dtypes_from_hf_config(compact_cfg)
    topo = TOPOLOGIES["2x2x1"]
    slow_dcn_chip = replace(CHIPS["tpu7x"], dcn_bw=1.0e9)
    scen = TrafficScenario(
        name="dcn-dp-replica-chips",
        isl=8192,
        osl=128,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
    )
    plan = solve_serving_plan(
        geometry,
        dtypes,
        slow_dcn_chip,
        scen,
        SolveOptions(
            mode="disagg",
            max_chips=8,
            topologies=(topo,),
            prefill_topology="2x2x1",
            decode_topology="2x2x1",
            pd_ratio=(1, 1),
            include_pairs=True,
        ),
    )
    wire_bd = hbm_breakdown_per_core_bytes(
        geometry,
        dtypes,
        Parallel(tp=1, pp=1, ranks_per_chip=slow_dcn_chip.cores_per_chip),
        SeqKvLayout(1, scen.isl, physical_kv_layout=False, include_mtp_kv=False),
        chip=slow_dcn_chip,
    )
    return geometry, dtypes, topo, slow_dcn_chip, scen, plan, wire_bd.kv + wire_bd.state


def test_disagg_est_dcn_latency_uses_replica_chips_and_slice_bound() -> None:
    """Est DCN uses whole replica chips; L1 bounds and pooled DCN use slice BW."""
    geometry, dtypes, topo, slow_dcn_chip, scen, plan, wire_bytes = (
        _setup_compact_qwen_slow_dcn_case()
    )
    assert plan.candidates

    def find_dp_pair(dp_size: int) -> ParetoPoint:
        """Return matching 1P+1D candidate with given symmetric DP on P and D."""
        for candidate in plan.candidates:
            pre = candidate.prefill_pool
            dec = candidate.decode_pool
            if (
                pre is not None
                and pre.dp == dp_size
                and pre.pp == 1
                and pre.pcp == 1
                and dec.dp == dp_size
                and dec.pp == 1
                and dec.pcp == 1
            ):
                return candidate
        msg = f"Expected candidate with dp={dp_size}"
        raise AssertionError(msg)

    pt_dp1 = find_dp_pair(1)
    pt_dp2 = find_dp_pair(2)
    pt_dp8 = find_dp_pair(8)

    # DP=8 uses ceil(0.5)=1 replica chip; DP=2 uses 2; DP=1 uses 4.
    xfer_dp8_ms = (wire_bytes / (1.0 * slow_dcn_chip.dcn_bw)) * UNIT_MILLIS_PER_SECOND
    xfer_dp2_ms = (wire_bytes / (2.0 * slow_dcn_chip.dcn_bw)) * UNIT_MILLIS_PER_SECOND
    xfer_dp1_ms = (wire_bytes / (4.0 * slow_dcn_chip.dcn_bw)) * UNIT_MILLIS_PER_SECOND
    assert xfer_dp8_ms > xfer_dp2_ms > xfer_dp1_ms

    # Compare slow DCN vs fast DCN delta per DP since prefill serial varies with TP.
    fast_dcn_chip = replace(slow_dcn_chip, dcn_bw=1.0e15)
    fast_plan = solve_serving_plan(
        geometry,
        dtypes,
        fast_dcn_chip,
        scen,
        SolveOptions(
            mode="disagg",
            max_chips=8,
            topologies=(topo,),
            prefill_topology="2x2x1",
            decode_topology="2x2x1",
            pd_ratio=(1, 1),
            include_pairs=True,
        ),
    )

    def match_fast(pt: ParetoPoint) -> ParetoPoint:
        """Find matching fast-DCN candidate for the same P and D parallel shapes."""
        pre = pt.prefill_pool
        assert pre is not None
        dec = pt.decode_pool
        return next(
            cand
            for cand in fast_plan.candidates
            if cand.prefill_pool is not None
            and cand.prefill_pool.tp == pre.tp
            and cand.prefill_pool.dp == pre.dp
            and cand.prefill_pool.ep == pre.ep
            and cand.decode_pool.tp == dec.tp
            and cand.decode_pool.dp == dec.dp
            and cand.decode_pool.ep == dec.ep
        )

    fast_dp1 = match_fast(pt_dp1)
    fast_dp2 = match_fast(pt_dp2)
    fast_dp8 = match_fast(pt_dp8)

    assert (pt_dp8.est_ttft_ms - fast_dp8.est_ttft_ms) == pytest.approx(
        xfer_dp8_ms, rel=1e-5
    )
    assert (pt_dp2.est_ttft_ms - fast_dp2.est_ttft_ms) == pytest.approx(
        xfer_dp2_ms, rel=1e-5
    )
    assert (pt_dp1.est_ttft_ms - fast_dp1.est_ttft_ms) == pytest.approx(
        xfer_dp1_ms, rel=1e-5
    )

    # L1 bound TTFT uses full slice BW (4 chips) regardless of DP replica chip count.
    assert (pt_dp8.bound_ttft_ms - fast_dp8.bound_ttft_ms) == pytest.approx(
        xfer_dp1_ms, rel=1e-5
    )
    assert (pt_dp2.bound_ttft_ms - fast_dp2.bound_ttft_ms) == pytest.approx(
        xfer_dp1_ms, rel=1e-5
    )
    for pt in (pt_dp1, pt_dp2, pt_dp8):
        assert pt.bound_ttft_ms <= pt.est_ttft_ms + _EPS_MS

    # Pooled DCN capacity on DP=8 scales across slice NICs, not 1 replica chip.
    scen_pool = replace(scen, osl=1, name="dcn-pool-cap")
    pre_dp8 = pt_dp8.prefill_pool
    assert pre_dp8 is not None
    cap_1p1d = pool_capacity_bound(
        geometry,
        dtypes,
        slow_dcn_chip,
        scen_pool,
        prefill_par=pool_to_parallel(pre_dp8),
        prefill_topo=topo,
        decode_par=pool_to_parallel(pt_dp8.decode_pool),
        decode_topo=topo,
        prefill_instances=1,
        decode_instances=1,
        replica_batch_cap=1,
    )
    cap_2p2d = pool_capacity_bound(
        geometry,
        dtypes,
        slow_dcn_chip,
        scen_pool,
        prefill_par=pool_to_parallel(pre_dp8),
        prefill_topo=topo,
        decode_par=pool_to_parallel(pt_dp8.decode_pool),
        decode_topo=topo,
        prefill_instances=2,
        decode_instances=2,
        replica_batch_cap=1,
    )
    slice_xfer_s = wire_bytes / (float(topo.num_chips) * slow_dcn_chip.dcn_bw)
    assert cap_1p1d == pytest.approx(1.0 / slice_xfer_s, rel=1e-5)
    assert cap_2p2d == pytest.approx(2.0 / slice_xfer_s, rel=1e-5)
