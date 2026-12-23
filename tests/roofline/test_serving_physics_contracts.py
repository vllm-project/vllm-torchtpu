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
"""Permanent domain contracts for TPU serving physics and dtype provenance."""

from __future__ import annotations

from dataclasses import replace

import vllm_torchtpu.roofline as rf
from tests.roofline.conftest import load_locked_config
from vllm_torchtpu.roofline.constants import BF16_BYTES, FP8_BYTES, FP32_BYTES

_GLM52_MAX_CHIPS: int = 8
_GLM52_EXPECTED_CONC: int = 256
# Stage-exact PP2 HBM clamps c=256 (tp2, dp4, pp2) to rb=60 (~98.0k tok/s/chip).
_GLM52_MIN_TPUT_PER_CHIP: float = 95_000.0
_GLM52_C64_CONC: int = 64
_GLM52_C64_TP: int = 2
_GLM52_C64_DP: int = 8
_GLM52_C64_EP: int = 16
_GLM52_C64_KV_SPLIT: int = 2
_Q35_RESV24_MAX_CHIPS: int = 4
_Q35_RESV24_HBM_RESERVE_GB: float = 24.0
_Q35_RESV24_HF_CONC: int = 64
_Q35_RESV24_TPU_CONC: int = 128
_Q35_RESV24_TPU_MIN_TPUT: float = 145_000.0


def test_dtypes_tpu_serving_bound_vs_hf_raw_and_flag_provenance() -> None:
    """Compare raw HF (serving_bound=False) vs TPU default and flag provenance."""
    config = load_locked_config("qwen3_5_397b_fp8.json")
    geometry = rf.from_hf_config(config, model_ref="Qwen/Qwen3.5-397B-A17B-FP8")

    hf_dtypes = rf.dtypes_from_hf_config(config, serving_bound=False)
    assert hf_dtypes.state == FP32_BYTES
    assert hf_dtypes.state_dtype == "float32"
    assert hf_dtypes.state_source == "config"
    assert hf_dtypes.kv == BF16_BYTES

    tpu_default_dtypes = rf.dtypes_from_hf_config(config)
    assert tpu_default_dtypes.kv == FP8_BYTES
    assert tpu_default_dtypes.kv_dtype == "fp8"
    assert tpu_default_dtypes.kv_source == "tpu_serving_bound"
    assert tpu_default_dtypes.state == BF16_BYTES
    assert tpu_default_dtypes.state_dtype == "bf16"
    assert tpu_default_dtypes.state_source == "tpu_serving_bound"

    flag_dtypes = replace(
        hf_dtypes,
        kv=FP8_BYTES,
        kv_dtype="fp8",
        kv_source="flag",
        state=BF16_BYTES,
        state_dtype="bf16",
        state_source="flag",
    )
    scenario = rf.TrafficScenario(
        name="state-provenance",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
    )
    plan = rf.solve_serving_plan(
        geometry,
        flag_dtypes,
        rf.CHIPS["tpu7x"],
        scenario,
        rf.SolveOptions(mode="mixed", max_chips=4, compute_crossovers=False),
    )
    payload = rf.build_solve_payload(plan, chip=rf.CHIPS["tpu7x"], dtypes=flag_dtypes)
    supplied = {
        entry["name"]: entry for entry in payload["provenance"]["supplied_values"]
    }
    assert supplied["kv_dtype"]["flag"] == "--kv-dtype"
    assert supplied["kv_dtype"]["value"] == "fp8"
    assert supplied["state_dtype"]["flag"] == "--state-dtype"
    assert supplied["state_dtype"]["value"] == "bf16"


def _solve_hf_vs_tpu_plans(
    fixture_name: str,
    *,
    max_chips: int,
    topology_name: str,
    hbm_reserve_gb: float = 0.0,
) -> tuple[rf.ServingPlan, rf.ServingPlan]:
    """Solve the same agentic-64k scenario under raw HF and TPU default dtypes."""
    config = load_locked_config(fixture_name)
    geometry = rf.from_hf_config(config)
    dtypes_hf = rf.dtypes_from_hf_config(config, serving_bound=False)
    dtypes_tpu = rf.dtypes_from_hf_config(config)
    scenario = rf.build_example_scenario("agentic-64k")
    opts = rf.SolveOptions(
        mode="mixed",
        max_chips=max_chips,
        hbm_reserve_gb=hbm_reserve_gb,
        topologies=(rf.TOPOLOGIES[topology_name],),
        compute_crossovers=False,
    )
    plan_hf = rf.solve_serving_plan(
        geometry, dtypes_hf, rf.CHIPS["tpu7x"], scenario, opts
    )
    plan_tpu = rf.solve_serving_plan(
        geometry, dtypes_tpu, rf.CHIPS["tpu7x"], scenario, opts
    )
    return plan_hf, plan_tpu


def test_glm52_fp8_tpu_serving_bound_contract() -> None:
    """Default TPU serving_bound=True raises feasible capacity on GLM-5.2 FP8."""
    plan_hf, plan_tpu = _solve_hf_vs_tpu_plans(
        "glm_5_2_fp8.json",
        max_chips=_GLM52_MAX_CHIPS,
        topology_name="2x2x2",
    )
    assert plan_hf.search is not None
    assert plan_tpu.search is not None
    assert plan_tpu.recommended is not None
    assert plan_tpu.search.not_ruled_out > plan_hf.search.not_ruled_out
    assert plan_tpu.recommended.concurrency == _GLM52_EXPECTED_CONC
    assert plan_tpu.recommended.token_throughput_per_chip > _GLM52_MIN_TPUT_PER_CHIP
    c64_tpu = [pt for pt in plan_tpu.candidates if pt.concurrency == _GLM52_C64_CONC]
    assert c64_tpu
    top_c64 = c64_tpu[0]
    assert top_c64.decode_pool.tp == _GLM52_C64_TP
    assert top_c64.decode_pool.dp == _GLM52_C64_DP
    assert top_c64.decode_pool.ep == _GLM52_C64_EP
    # Intra-chip D2D DCP=2 halves 64K DSA indexer scoring FLOPs with minimal overhead.
    assert top_c64.decode_pool.kv_split == _GLM52_C64_KV_SPLIT


def test_qwen35_fp8_resv24_c128_tpu_serving_bound_contract() -> None:
    """Default TPU serving_bound=True raises c128 capacity and cuts HBM on Qwen3.5."""
    plan_hf, plan_tpu = _solve_hf_vs_tpu_plans(
        "qwen3_5_397b_fp8.json",
        max_chips=_Q35_RESV24_MAX_CHIPS,
        topology_name="2x2x1",
        hbm_reserve_gb=_Q35_RESV24_HBM_RESERVE_GB,
    )
    assert plan_hf.recommended is not None
    assert plan_tpu.recommended is not None
    assert plan_hf.recommended.concurrency == _Q35_RESV24_HF_CONC
    assert plan_tpu.recommended.concurrency == _Q35_RESV24_TPU_CONC
    assert (
        plan_tpu.recommended.token_throughput_per_chip
        > plan_hf.recommended.token_throughput_per_chip
    )
    assert plan_tpu.recommended.token_throughput_per_chip > _Q35_RESV24_TPU_MIN_TPUT
    assert plan_tpu.recommended.is_pareto is True
    assert plan_hf.recommended.kv_cache_capacity_tokens is not None
    assert plan_tpu.recommended.kv_cache_capacity_tokens is not None
    assert (
        plan_tpu.recommended.kv_cache_capacity_tokens
        > plan_hf.recommended.kv_cache_capacity_tokens
    )
    c64_hf = next(
        pt for pt in plan_hf.candidates if pt.concurrency == _Q35_RESV24_HF_CONC
    )
    c64_tpu = next(
        pt for pt in plan_tpu.candidates if pt.concurrency == _Q35_RESV24_HF_CONC
    )
    assert c64_tpu.decode_pool.hbm_used_gb < c64_hf.decode_pool.hbm_used_gb
    assert c64_tpu.decode_pool.hbm_kv_gb < c64_hf.decode_pool.hbm_kv_gb
    assert c64_tpu.decode_pool.hbm_state_gb < c64_hf.decode_pool.hbm_state_gb
