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
"""Structural survival and floor-bound checks for representative public layouts."""

from __future__ import annotations

import json
import math
from typing import Any, Literal

import pytest

import vllm_torchtpu.roofline as rf
from tests.roofline.conftest import FIXTURES_DIR, load_locked_bundle
from vllm_torchtpu.roofline.solver import SolveOptions

_REP_FIXTURE_PATH = FIXTURES_DIR / "representative_layouts.json"
_REP_SPEC: dict[str, Any] = json.loads(_REP_FIXTURE_PATH.read_text(encoding="utf-8"))
_CONCURRENCIES: tuple[int, ...] = tuple(int(c) for c in _REP_SPEC["concurrencies"])
_EPS: float = 1e-6


def _pool_matches(
    pool: rf.PoolMeshPlan, expected: dict[str, Any], topology: str
) -> bool:
    """Return True when a solved pool matches the expected structural axes."""
    return (
        pool.topology == topology
        and pool.tp == expected["tp"]
        and pool.dp == expected["dp"]
        and pool.ep == expected["ep"]
        and pool.pp == expected["pp"]
        and pool.pcp == expected["pcp"]
        and pool.kv_split == expected["kv_split"]
    )


def _assert_layout_present(
    serving_plan: rf.ServingPlan,
    expected: dict[str, Any],
    topology: str,
    concurrency: int,
    *,
    mode: Literal["mixed", "disagg"],
) -> None:
    """Assert a mixed candidate or pool record survives with positive finite floors."""
    if mode == "mixed":
        matches = [
            point
            for point in serving_plan.candidates
            if point.concurrency == concurrency
            and _pool_matches(point.decode_pool, expected, topology)
        ]
        assert matches, f"Missing mixed layout {expected['label']} at c={concurrency}"
        for point in matches:
            assert math.isfinite(point.bound_tpot_ms)
            assert point.bound_tpot_ms > 0.0
            assert math.isfinite(point.bound_ttft_ms)
            assert point.bound_ttft_ms > 0.0
            assert math.isfinite(point.floor_throughput_per_chip)
            assert point.floor_throughput_per_chip > 0.0
            assert point.bound_tpot_ms <= point.est_tpot_ms + _EPS
            assert point.bound_ttft_ms <= point.est_ttft_ms + _EPS
            assert (
                point.decode_pool.hbm_used_gb <= point.decode_pool.hbm_limit_gb + _EPS
            )
        return

    role = expected["role"]
    records = (
        serving_plan.prefill_pools if role == "prefill" else serving_plan.decode_pools
    )
    matches_rec = [
        record
        for record in records
        if record.concurrency == concurrency
        and _pool_matches(record.pool, expected, topology)
    ]
    assert matches_rec, (
        f"Missing {role} pool layout {expected['label']} at c={concurrency}"
    )
    for record in matches_rec:
        assert record.pool.hbm_used_gb <= record.pool.hbm_limit_gb + _EPS
        assert math.isfinite(record.token_throughput_per_chip)
        assert record.token_throughput_per_chip > 0.0
        floor_ms = record.ttft_floor_ms if role == "prefill" else record.tpot_floor_ms
        est_ms = record.ttft_ms if role == "prefill" else record.tpot_ms
        assert floor_ms is not None
        assert est_ms is not None
        assert math.isfinite(floor_ms)
        assert floor_ms > 0.0
        assert floor_ms <= est_ms + _EPS


@pytest.mark.parametrize(
    "case",
    _REP_SPEC["cases"],
    ids=[case["id"] for case in _REP_SPEC["cases"]],
)
def test_representative_public_layouts_survive_with_valid_floors(
    case: dict[str, Any],
) -> None:
    """Verify representative parallelism layouts survive across round concurrencies."""
    bundle = load_locked_bundle(case["checkpoint"])
    chip = rf.CHIPS["tpu7x"]
    topology_name = str(case["topology"])
    topology = rf.TOPOLOGIES[topology_name]
    scenario = rf.TrafficScenario(
        name=str(case["id"]),
        isl=int(case["isl"]),
        osl=int(case["osl"]),
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=_CONCURRENCIES,
        kv_working_set_turns=1.0,
    )
    mode_val = str(case["mode"])
    assert mode_val in ("mixed", "disagg")
    mode: Literal["mixed", "disagg"] = "mixed" if mode_val == "mixed" else "disagg"
    serving_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode=mode,
            max_chips=int(case["max_chips"]),
            topologies=(topology,),
            include_pairs=False,
            compute_crossovers=False,
        ),
    )
    for expected in case["expected_layouts"]:
        assert expected["label"] == rf.format_parallelism(expected)
        for concurrency in _CONCURRENCIES:
            _assert_layout_present(
                serving_plan,
                expected,
                topology_name,
                concurrency,
                mode=mode,
            )
