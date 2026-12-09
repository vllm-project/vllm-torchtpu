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

from typing import TYPE_CHECKING

import pytest

from tests.roofline.conftest import (
    LOCKED_FIXTURE_FILES,
    load_locked_bundle,
    make_scenario,
    pool_to_parallel,
)
from vllm_torchtpu.roofline import (
    CHIPS,
    TOPOLOGIES,
    build_solve_payload,
    is_valid_expert_parallel,
    is_valid_gdn_degree,
    is_valid_head_tp,
    solve_serving_plan,
    valid_kv_splits_for_tp,
)
from vllm_torchtpu.roofline.memory import (
    SeqKvLayout,
    hbm_breakdown_per_core_bytes,
    hbm_footprint_per_core_bytes,
    kv_bytes_per_core_parts,
)
from vllm_torchtpu.roofline.modules import Parallel
from vllm_torchtpu.roofline.solver import (
    SolveOptions,
    _candidate_decode_parallels,
    _candidate_prefill_parallels,
    _decode_steps_per_req,
    _eval_pp_decode_cycle,
    _PpDecodeQuery,
    _SolveContext,
)

if TYPE_CHECKING:
    from vllm_torchtpu.roofline.geometry import ModelGeometry

_MIN_EP_RANKS = 2
_PP_BATCH_CAP_CHECK_TOP_K = 3
_ONE_GIGA = 1e9
_SIXTY_FOUR_K_CTX = 65536
_MILLIS_PER_SECOND = 1000.0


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
        # Verify SLO-met candidates precede unmet, ordered by throughput descending.
        keys = [(not point.slo_met, -point.token_throughput_per_chip) for point in at_c]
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
