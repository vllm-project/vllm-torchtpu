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
"""Unit tests for physics-only mesh/prefill-decode solver and CLI solve subcommand."""

from __future__ import annotations

import json
import math
from dataclasses import asdict as dc_asdict
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from fractions import Fraction
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

import pytest

import vllm_torchtpu.roofline as rf
from tests.roofline.conftest import (
    FIXTURES_DIR,
    LOCKED_FIXTURE_FILES,
    LockedBundle,
    load_locked_bundle,
    load_locked_config,
    make_scenario,
    override_locked_config,
    pool_to_parallel,
    run_cli_json,
)
from vllm_torchtpu.kernels.gdn.head_geometry import derive_gdn_head_geometry
from vllm_torchtpu.roofline import (
    FloorOptions,
    KvFitInput,
    Parallel,
    ScenarioOverrides,
    SeqKvLayout,
    SolveOptions,
    SpecShape,
    StepShape,
    cli,
    hbm_breakdown_per_core_bytes,
    hbm_footprint_per_core_bytes,
    kv_bytes_per_core_parts,
    step_floor,
)
from vllm_torchtpu.roofline import crossover as rf_crossover
from vllm_torchtpu.roofline import solver as rf_solver
from vllm_torchtpu.roofline.collectives import CollectiveConfig, LinkCutLoad, make
from vllm_torchtpu.roofline.constants import (
    ACTIVATION_BYTES_BF16,
    CAUSAL_MIDPOINT_HALF,
    UNIT_GIBI,
    UNIT_GIGA,
    UNIT_MILLIS_PER_SECOND,
)
from vllm_torchtpu.roofline.crossover import (
    _eval_grid_h_bounded,
    _point_struct_key,
)
from vllm_torchtpu.roofline.geometry import _from_hf_config_dry_run
from vllm_torchtpu.roofline.memory import (
    compute_w_attn,
    compute_w_ffn,
    kv_capacity_and_hit_rate,
)
from vllm_torchtpu.roofline.modules import pass_costs
from vllm_torchtpu.roofline.partition import (
    PpStageOptions,
    _merge_stage_floors,
    _pp_handoff_mods,
    balanced_pp_partition,
    pp_cycle_serial,
    pp_microbatch_shape,
    pp_stage_breakdowns,
    pp_stage_kv_parts,
    pp_stage_per_stage_breakdowns,
    scale_pp_stage_floor,
    stage_slice_geometry,
)
from vllm_torchtpu.roofline.solver import (
    EXAMPLE_SCENARIOS,
    _build_bound_decode_input,
    _candidate_decode_parallels,
    _candidate_prefill_parallels,
    _decode_steps_per_req,
    _eval_pp_bound_decode_cycle,
    _eval_pp_decode_cycle,
    _eval_pp_step_serial,
    _eval_unpadded_decode_buckets_with_pcie,
    _find_prefill_options,
    _offload_bytes_per_core,
    _PpDecodeQuery,
    _prefill_chunk_timing,
    _prefill_stage_step_floor,
    _SolveContext,
    _steady_state_batch_cap_phys,
    is_valid_gdn_degree,
    pp_microbatch_plan,
)
from vllm_torchtpu.roofline.step import combine_modules

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _check_mixed_prefill_dp2(chip: rf.ChipSpec) -> None:
    """Verify mixed prefill work scales as 1/dp per replica."""
    dp2_geom = rf.from_hf_config(
        {
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 8,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "intermediate_size": 4096,
            "vocab_size": 32768,
        }
    )
    dp2_scen = make_scenario("custom", isl=4096, osl=512, concurrencies=(8,))
    expected_dp_2x2x1 = 8
    dp2_plan = rf.solve_serving_plan(
        dp2_geom,
        rf.Dtypes(kv=1.0),
        chip,
        dp2_scen,
        SolveOptions(mode="mixed", max_chips=4),
    )
    assert dp2_plan.recommended is not None
    dp8_pt = next(
        p
        for p in dp2_plan.candidates
        if p.decode_pool.dp == expected_dp_2x2x1
        and p.decode_pool.pp == 1
        and p.decode_pool.pcp == 1
    )
    # At b=1 per replica, a request never overlaps with another request's chunks.
    assert dp8_pt.p_mixed == 0.0
    dp2_b2_scen = make_scenario("custom", isl=4096, osl=512, concurrencies=(16,))
    dp2_b2_plan = rf.solve_serving_plan(
        dp2_geom,
        rf.Dtypes(kv=1.0),
        chip,
        dp2_b2_scen,
        SolveOptions(mode="mixed", max_chips=4),
    )
    dp8_b2_pt = next(
        p
        for p in dp2_b2_plan.candidates
        if p.decode_pool.dp == expected_dp_2x2x1
        and p.decode_pool.pp == 1
        and p.decode_pool.pcp == 1
    )
    # At b=2 per replica with 2 chunks and 511 decode steps: (2 * 2) / (2 + 511).
    exp_p_mix_b2 = float(2 * 2) / (2.0 + _decode_steps_per_req(dp2_b2_scen.osl, 1.0))
    assert dp8_b2_pt.p_mixed == pytest.approx(exp_p_mix_b2, rel=1e-5)


def _check_cli_solve(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify CLI solve produces structured JSON with ordered candidates and pools."""
    cfg_path = tmp_path / "q35_config.json"
    cfg_path.write_text(json.dumps(load_locked_config("qwen3_5_397b_fp8.json")))
    payload = run_cli_json(
        capsys,
        [
            "solve",
            "--model",
            str(cfg_path),
            "--chip",
            "tpu7x",
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "auto",
            "--max-chips",
            "8",
            "--example-slo-tier",
            "interactive",
            "--sort-by",
            "interactivity",
            "--top-k",
            "3",
        ],
    )
    assert isinstance(payload, dict)
    assert payload["recommended"] is not None
    assert payload["prefill_pools"]
    assert payload["decode_pools"]
    assert payload["sort_by"] == "interactivity"


def _check_pp_prefill_ttft(chip: rf.ChipSpec) -> None:
    """Verify disagg prefill picks its own PP chunk count and ignores chunk size."""
    pp_geom = rf.from_hf_config(
        {
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "intermediate_size": 4096,
            "vocab_size": 32768,
        }
    )
    plans_by_chunk = {
        prefill_chunk: rf.solve_serving_plan(
            pp_geom,
            rf.Dtypes(kv=1.0),
            chip,
            make_scenario(
                "custom",
                isl=1024,
                osl=256,
                concurrencies=(1,),
                prefill_chunk=prefill_chunk,
            ),
            SolveOptions(mode="disagg", max_chips=8),
        )
        for prefill_chunk in (256, 2048)
    }

    def _by_key(
        serving_plan: rf.ServingPlan,
    ) -> dict[tuple[object, ...], rf.PoolFloorRecord]:
        """Index prefill pool records by structural layout key."""
        return {
            (
                rec.pool.topology,
                rec.pool.tp,
                rec.pool.dp,
                rec.pool.ep,
                rec.pool.pp,
                rec.pool.pcp,
                rec.pool.kv_split,
            ): rec
            for rec in serving_plan.prefill_pools
        }

    records_256 = _by_key(plans_by_chunk[256])
    records_2048 = _by_key(plans_by_chunk[2048])
    pp_gt1_matched = 0
    isl_tokens = 1024
    for key, rec in records_2048.items():
        assert rec.ttft_ms is not None
        assert rec.ttft_floor_ms is not None
        assert rec.ttft_ms >= rec.ttft_floor_ms
        # Disagg prefill sizes its own pipeline chunks, so the mixed-mode chunk
        # budget never changes a prefill row.
        assert records_256[key].ttft_ms == pytest.approx(rec.ttft_ms, rel=1e-12)
        pp = rec.pool.pp
        dp = float(max(1, rec.pool.dp))
        # n chunks through the pipeline give TTFT x rate = dp * (n + pp - 1) / n,
        # which lies in [dp, dp * pp]; PP 1 runs one whole-prompt step.
        pipeline_ratio = rec.ttft_ms / 1000.0 * rec.request_rate_per_instance
        if pp == 1:
            assert pipeline_ratio == pytest.approx(dp, rel=1e-9)
            continue
        pp_gt1_matched += 1
        assert dp * (1.0 - 1e-9) <= pipeline_ratio <= dp * pp * (1.0 + 1e-9)
        whole_step = step_floor(
            pp_geom,
            chip,
            pool_to_parallel(rec.pool, rf.TOPOLOGIES[rec.pool.topology]),
            StepShape(
                batch=0,
                rows_per_seq=0,
                context=0,
                state_writes=0,
                prefill_tokens=isl_tokens,
                prefix_hit_rate=0.0,
            ),
            FloorOptions(
                dtypes=rf.Dtypes(kv=1.0), topology=rf.TOPOLOGIES[rec.pool.topology]
            ),
        )
        # One whole-prompt chunk is among the searched counts.
        assert rec.ttft_ms <= (
            pp * whole_step.serial_estimate_s * 1000.0 * (1.0 + 1e-9)
        )
    assert pp_gt1_matched >= 1


def test_solver_hybrid_moe_mixed_vs_disagg_and_crossover(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test mixed vs disaggregated solver behavior and MTP cycle pricing."""
    q35_geom = rf.from_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    chip = rf.CHIPS["tpu7x"]
    scenario = EXAMPLE_SCENARIOS["chat-8k1k"]
    mixed_plan = rf.solve_serving_plan(
        q35_geom,
        rf.Dtypes(kv=1.0),
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=8),
    )
    disagg_plan = rf.solve_serving_plan(
        q35_geom,
        rf.Dtypes(kv=1.0),
        chip,
        dc_replace(scenario, concurrencies=(1, 16)),
        SolveOptions(mode="disagg", max_chips=8, include_pairs=True),
    )
    min_conc = 16
    min_mixed_fraction = 0.10
    mixed_c16 = [p for p in mixed_plan.frontier if p.concurrency >= min_conc]
    assert mixed_c16
    assert any(p.p_mixed >= min_mixed_fraction for p in mixed_c16)
    assert disagg_plan.recommended is not None
    assert disagg_plan.recommended.p_mixed == 0.0
    assert disagg_plan.prefill_pools
    assert disagg_plan.decode_pools

    # coding-agent (accept_len=3.0) with 1 MTP layer prices k=3 window.
    ca_scen = rf.build_example_scenario(
        "coding-agent", overrides=ScenarioOverrides(concurrencies=(1,))
    )
    ca_plan = rf.solve_serving_plan(
        q35_geom,
        rf.Dtypes(kv=1.0),
        chip,
        ca_scen,
        SolveOptions(mode="disagg", max_chips=8, include_pairs=True),
    )
    assert ca_plan.recommended is not None
    rec_d = ca_plan.recommended.decode_pool
    h_eff = ca_plan.recommended.effective_prefix_hit_rate or 0.0
    sf_k3 = rf.spec_cycle_floor(
        q35_geom,
        chip,
        rf.Parallel(
            tp=rec_d.tp,
            dp=rec_d.dp,
            pp=rec_d.pp,
            pcp=rec_d.pcp,
            moe="ep" if rec_d.ep > 1 else "tp_slice",
            ep=rec_d.ep,
            moe_dispatch=rec_d.moe_dispatch,
            kv_split=rec_d.kv_split,
            mesh_axes=rec_d.mesh_axes,
        ),
        SpecShape(
            batch=max(1, (1 + rec_d.dp - 1) // rec_d.dp),
            context=ca_scen.isl + ca_scen.osl // 2,
            spec_k=3,
            shared_prefix_tokens=round(h_eff * ca_scen.isl),
        ),
        FloorOptions(
            dtypes=rf.Dtypes(kv=1.0),
            topology=rf.TOPOLOGIES[rec_d.topology],
        ),
    )
    assert ca_plan.recommended.est_tpot_ms == pytest.approx(
        sf_k3.serial_estimate_s * 1e3 / ca_scen.accept_len, rel=1e-4
    )

    _check_mixed_prefill_dp2(chip)
    _check_pp_prefill_ttft(chip)
    _check_cli_solve(tmp_path, capsys)


def test_logical_kv_capacity_and_unpruned_physics_regimes() -> None:
    """Verify logical KV sizing, MTP weights, and unpruned DCP capacity fit."""
    chip = rf.CHIPS["tpu7x"]
    q35_geom = rf.from_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    q35_dt = rf.Dtypes(
        w_dense=1.0, w_expert=1.0, w_aux=2.0, kv=1.0, state=2.0, lm_head=2.0
    )

    hbm_diff_threshold = 0.80e9
    hbm_mtp1 = rf.hbm_footprint_per_core_bytes(
        q35_geom, q35_dt, rf.Parallel(tp=8, kv_split=1, moe="ep"), SeqKvLayout(0, 0)
    )
    hbm_mtp0 = rf.hbm_footprint_per_core_bytes(
        dc_replace(q35_geom, mtp_layers=0),
        q35_dt,
        rf.Parallel(tp=8, kv_split=1, moe="ep"),
        SeqKvLayout(0, 0),
    )
    assert (hbm_mtp1 - hbm_mtp0) > hbm_diff_threshold
    hbm_phys = rf.hbm_footprint_per_core_bytes(
        q35_geom,
        q35_dt,
        rf.Parallel(tp=8, kv_split=1, moe="ep"),
        SeqKvLayout(1, 8192, physical_kv_layout=True),
    )
    hbm_log = rf.hbm_footprint_per_core_bytes(
        q35_geom,
        q35_dt,
        rf.Parallel(tp=8, kv_split=1, moe="ep"),
        SeqKvLayout(1, 8192),
    )
    assert (hbm_phys - hbm_log) == pytest.approx(15.0 * 8192.0 * 512.0, abs=2.0)

    dsa_78l_cfg = load_locked_config("glm_5_2_fp8.json")
    dsa_78l_geom = rf.from_hf_config(dsa_78l_cfg)
    dsa_78l_dt = rf.Dtypes(
        w_dense=1.0, w_expert=1.0, w_aux=2.0, kv=1.0, state=2.0, lm_head=2.0
    )
    tp_16 = 16
    kv_split_16 = 16
    expected_c48 = 48
    dsa_c48 = rf.solve_serving_plan(
        dsa_78l_geom,
        dsa_78l_dt,
        chip,
        rf.TrafficScenario(
            name="dsa-single-turn",
            isl=137168,
            osl=894,
            concurrencies=(expected_c48,),
            prefix_hit_rate=0.95,
            accept_len=3.0,
            think_time_s=0.0,
            kv_working_set_turns=1.0,
            spec_tokens=3,
        ),
        SolveOptions(mode="mixed", max_chips=8, hbm_reserve_gb=15.0),
    )
    tp16_pts = [
        p
        for p in dsa_c48.candidates
        if p.decode_pool.tp == tp_16
        and p.decode_pool.ep == 1
        and p.decode_pool.pp == 1
        and p.decode_pool.pcp == 1
        and p.decode_pool.resident_batch_cap == expected_c48
    ]
    assert tp16_pts
    best_tp16 = min(tp16_pts, key=lambda p: p.est_tpot_ms)
    assert best_tp16.decode_pool.kv_split == kv_split_16


@pytest.mark.parametrize(
    ("reserve_gb", "expect_empty"),
    [(95.0, True), (0.0, False)],
)
def test_hbm_reserve_clips_feasible_candidates(
    reserve_gb: float,
    *,
    expect_empty: bool,
) -> None:
    """Verify HBM reserve GB limits feasible candidate admission."""
    chip = rf.CHIPS["tpu7x"]
    geometry = rf.from_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    dtypes = rf.Dtypes(kv=1.0, w_aux=2.0)
    plan = rf.solve_serving_plan(
        geometry,
        dtypes,
        chip,
        make_scenario(
            "reserve-check", isl=1024, osl=128, prefix_hit_rate=0.5, concurrencies=(1,)
        ),
        SolveOptions(mode="mixed", max_chips=4, hbm_reserve_gb=reserve_gb),
    )
    assert plan.hbm_reserve_gb == reserve_gb
    assert (len(plan.candidates) == 0) is expect_empty


def test_hbm_reserve_and_explicit_scenario_inputs(tmp_path: Path) -> None:
    """Test CLI missing scenario error and explicit scenario solve path."""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(load_locked_config("qwen3_5_397b_fp8.json")))
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["solve", "--config", str(cfg_path)])
    assert excinfo.value.code != 0

    rc_exp = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--isl",
            "1024",
            "--osl",
            "128",
            "--prefix-hit-rate",
            "0.5",
            "--accept-len",
            "1.0",
            "--think-time-s",
            "0.0",
            "--mode",
            "mixed",
            "--max-chips",
            "4",
            "--concurrency",
            "1",
            "--hbm-reserve-gb",
            "0",
            "--json",
        ]
    )
    assert rc_exp == 0


def test_physical_legality_heads_pp_tp_pcp_ep_and_gdn() -> None:
    """Verify physical uneven head divisibility and hybrid GDN PP=8 support."""
    uneven_geom = rf.from_hf_config(
        {
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForCausalLM"],
            "hidden_size": 3584,
            "num_hidden_layers": 8,
            "num_attention_heads": 28,
            "num_key_value_heads": 6,
            "head_dim": 128,
            "intermediate_size": 7168,
            "vocab_size": 32000,
        }
    )
    dec_pars = _candidate_decode_parallels(uneven_geom, rf.TOPOLOGIES["2x2x1"])
    assert dec_pars
    assert all(28 % p.tp == 0 and (6 % p.tp == 0 or p.tp % 6 == 0) for p in dec_pars)

    hybrid_8l = rf.from_hf_config(
        {
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 8,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "linear_num_key_heads": 8,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "vocab_size": 32000,
        }
    )
    assert not is_valid_gdn_degree(dc_replace(hybrid_8l, linear_v_heads=64), 6)
    hybrid_pre = _candidate_prefill_parallels(hybrid_8l, rf.TOPOLOGIES["2x2x1"])
    assert any(p.pp == hybrid_8l.num_layers for p in hybrid_pre)


def test_disagg_capacity_clamped_hit_rate_and_prefill_dispatch() -> None:
    """Test disagg capacity clamping and prefix hit degradation under working sets."""
    chip = rf.CHIPS["tpu7x"]
    moe_cfg = {
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "hidden_size": 2048,
        "num_hidden_layers": 8,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 32,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "vocab_size": 32000,
    }
    geometry = rf.from_hf_config(moe_cfg)
    dtypes = rf.Dtypes(w_dense=1.0, w_expert=1.0, kv=1.0)
    scen_small = rf.TrafficScenario(
        name="small-ws",
        isl=8192,
        osl=256,
        prefix_hit_rate=0.9,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=0.01,
    )
    scen_huge = dc_replace(scen_small, name="huge-ws", kv_working_set_turns=5000.0)
    plan_small = rf.solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scen_small,
        SolveOptions(mode="disagg", max_chips=8, include_pairs=True),
    )
    plan_huge = rf.solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scen_huge,
        SolveOptions(mode="disagg", max_chips=8, include_pairs=True),
    )
    assert plan_small.recommended is not None
    assert plan_huge.recommended is not None
    by_pair_small = {
        (
            p.prefill_pool.topology,
            p.prefill_pool.tp,
            p.prefill_pool.dp,
            p.prefill_pool.pcp,
            p.prefill_pool.pp,
            p.prefill_pool.ep,
            p.prefill_pool.kv_split,
            p.decode_pool.topology,
            p.decode_pool.tp,
            p.decode_pool.dp,
            p.decode_pool.pcp,
            p.decode_pool.pp,
            p.decode_pool.ep,
            p.decode_pool.kv_split,
        ): p
        for p in plan_small.candidates
        if p.prefill_pool is not None
    }
    matched_pp1 = 0
    for pt_h in plan_huge.candidates:
        if pt_h.prefill_pool is None:
            continue
        k = (
            pt_h.prefill_pool.topology,
            pt_h.prefill_pool.tp,
            pt_h.prefill_pool.dp,
            pt_h.prefill_pool.pcp,
            pt_h.prefill_pool.pp,
            pt_h.prefill_pool.ep,
            pt_h.prefill_pool.kv_split,
            pt_h.decode_pool.topology,
            pt_h.decode_pool.tp,
            pt_h.decode_pool.dp,
            pt_h.decode_pool.pcp,
            pt_h.decode_pool.pp,
            pt_h.decode_pool.ep,
            pt_h.decode_pool.kv_split,
        )
        pt_s = by_pair_small.get(k)
        if pt_s is not None:
            assert pt_s.kv_cache_capacity_tokens is not None
            assert pt_h.effective_prefix_hit_rate is not None
            assert pt_s.effective_prefix_hit_rate is not None
            assert pt_h.effective_prefix_hit_rate < pt_s.effective_prefix_hit_rate
            if pt_h.prefill_pool.pp == 1:
                matched_pp1 += 1
                assert pt_h.est_ttft_ms > pt_s.est_ttft_ms
    assert matched_pp1 >= 1

    scen_high_ws = dc_replace(
        scen_small, concurrencies=(64,), kv_working_set_turns=200.0
    )
    scen_low_ws = dc_replace(scen_small, concurrencies=(1,), kv_working_set_turns=200.0)
    expected_tp_8 = 8
    pt_c64 = next(
        p
        for p in rf.solve_serving_plan(
            geometry,
            dtypes,
            chip,
            scen_high_ws,
            SolveOptions(mode="mixed", max_chips=4),
        ).candidates
        if p.decode_pool.tp == expected_tp_8 and p.decode_pool.dp == 1
    )
    pt_c1 = next(
        p
        for p in rf.solve_serving_plan(
            geometry, dtypes, chip, scen_low_ws, SolveOptions(mode="mixed", max_chips=4)
        ).candidates
        if p.decode_pool.tp == expected_tp_8 and p.decode_pool.dp == 1
    )
    assert pt_c64.effective_prefix_hit_rate is not None
    assert pt_c1.effective_prefix_hit_rate is not None
    assert pt_c64.effective_prefix_hit_rate < pt_c1.effective_prefix_hit_rate


def test_solver_excludes_gdn_dcp_on_kvless_model() -> None:
    """Reject kv_split > 1 on KV-less pure recurrent models."""
    pure_gdn = rf.from_hf_config(
        {
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 0,
            "head_dim": 128,
            "linear_num_key_heads": 8,
            "linear_num_value_heads": 16,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "intermediate_size": 4096,
            "vocab_size": 32000,
        }
    )
    dec = _candidate_decode_parallels(pure_gdn, rf.TOPOLOGIES["2x2x1"])
    assert dec
    assert all(p.kv_split == 1 for p in dec)


@pytest.mark.parametrize("bad_chips", [1, 2, 3])
def test_solver_rejects_subhost_max_chips(bad_chips: int) -> None:
    """Reject max_chips below minimum provisionable 2x2x1 slice (4 chips)."""
    geometry = rf.from_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    scenario = rf.build_example_scenario(
        overrides=ScenarioOverrides(concurrencies=(1,))
    )
    with pytest.raises(ValueError, match="2x2x1"):
        rf.solve_serving_plan(
            geometry,
            rf.Dtypes(),
            rf.CHIPS["tpu7x"],
            scenario,
            SolveOptions(max_chips=bad_chips),
        )


def test_swa_kv_capacity_not_linearized_beyond_window() -> None:
    """Verify SWA KV stays capped at min(ctx, sliding_window) in capacity fit."""
    sw_window = 512
    isl_long = 130_048
    osl_long = 1024
    tp_8 = 8
    conc_one = 1
    hit_rate_target = 0.8
    single_turn = 1.0
    hybrid_swa_geom = _from_hf_config_dry_run(
        {
            "model_type": "synthetic_swa",
            "hidden_size": 2048,
            "num_hidden_layers": 16,
            "layer_types": ["sliding_attention"] * 15 + ["full_attention"],
            "sliding_window": sw_window,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 4096,
            "vocab_size": 32000,
        }
    )
    pure_swa_geom = dc_replace(
        hybrid_swa_geom,
        layer_types=("sliding_attention",) * 16,
    )
    dtypes = rf.Dtypes(w_dense=1.0, w_expert=1.0, kv=1.0)
    chip = rf.CHIPS["tpu7x"]
    parallel = rf.Parallel(tp=tp_8, ranks_per_chip=chip.cores_per_chip)
    w_base_b = hbm_footprint_per_core_bytes(
        hybrid_swa_geom, dtypes, parallel, SeqKvLayout(0, 0)
    )
    kv_at_sw = (
        hbm_footprint_per_core_bytes(
            hybrid_swa_geom, dtypes, parallel, SeqKvLayout(conc_one, sw_window)
        )
        - w_base_b
    )
    kv_past_sw = (
        hbm_footprint_per_core_bytes(
            hybrid_swa_geom,
            dtypes,
            parallel,
            SeqKvLayout(conc_one, sw_window + conc_one),
        )
        - w_base_b
    )
    full_kv_per_tok = kv_past_sw - kv_at_sw
    swa_fixed_per_seq = kv_at_sw - float(sw_window) * full_kv_per_tok
    hbm_limit_b = float(chip.hbm_bytes)
    scenario = rf.TrafficScenario(
        name="swa-long",
        isl=isl_long,
        osl=osl_long,
        concurrencies=(conc_one,),
        prefix_hit_rate=hit_rate_target,
        accept_len=1.0,
        think_time_s=0.0,
        kv_working_set_turns=single_turn,
    )
    plan = rf.solve_serving_plan(
        hybrid_swa_geom,
        dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=chip.cores_per_chip * 2),
    )
    pt_tp8 = next(
        p
        for p in plan.candidates
        if p.decode_pool.tp == tp_8
        and p.decode_pool.dp == conc_one
        and p.decode_pool.pp == conc_one
        and p.decode_pool.pcp == conc_one
        and p.decode_pool.kv_split == conc_one
    )
    expected_cap_tok = int(
        (hbm_limit_b - w_base_b - swa_fixed_per_seq) / full_kv_per_tok
    )
    assert pt_tp8.kv_cache_capacity_tokens == expected_cap_tok

    pure_plan = rf.solve_serving_plan(
        pure_swa_geom,
        dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=chip.cores_per_chip * 2),
    )
    pure_pt = next(
        p
        for p in pure_plan.candidates
        if p.decode_pool.tp == tp_8
        and p.decode_pool.dp == conc_one
        and p.decode_pool.pp == conc_one
        and p.decode_pool.pcp == conc_one
        and p.decode_pool.kv_split == conc_one
    )
    assert pure_pt.kv_cache_capacity_tokens is None
    assert pure_pt.effective_prefix_hit_rate == pytest.approx(hit_rate_target)


def test_prefill_options_keep_all_legal_variants() -> None:
    """Verify _find_prefill_options keeps all legal single-stage variants."""
    geometry = rf.from_hf_config(
        {
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 8,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 4096,
            "vocab_size": 32000,
        }
    )
    dtypes = rf.Dtypes(w_dense=1.0, kv=1.0)
    chip = rf.CHIPS["tpu7x"]
    topology = rf.TOPOLOGIES["2x2x1"]
    scenario = rf.build_example_scenario("chat-8k1k")
    hbm_limit_b = float(chip.hbm_bytes)
    ctx_full = scenario.isl + scenario.osl
    eval_context = _SolveContext(
        geometry=geometry,
        dtypes=dtypes,
        chip=chip,
        scenario=scenario,
        mode="disagg",
        max_chips=topology.num_chips,
        max_instances=None,
        hbm_reserve_gb=0.0,
        hbm_limit_b=hbm_limit_b,
        hbm_limit_gb=hbm_limit_b / UNIT_GIGA,
        effective_accept_len=1.0,
        spec_k=0,
        ctx_full=ctx_full,
        ctx_mid=scenario.isl + scenario.osl // 2,
        eff_isl=scenario.isl,
        n_chunks=max(1, scenario.isl // scenario.prefill_chunk),
        c_max=max(scenario.concurrencies),
    )
    options, _ = _find_prefill_options(eval_context, [topology])
    span_target = topology.num_cores
    single_stage_variants = [
        opt
        for opt in options
        if opt.parallel.tp * opt.parallel.pcp == span_target
        and opt.parallel.pp == 1
        and opt.parallel.dp == 1
        and opt.parallel.kv_split == 1
    ]
    expected_pcp_tp_pairs = {(8, 1), (4, 2), (2, 4), (1, 8)}
    assert {(opt.parallel.tp, opt.parallel.pcp) for opt in single_stage_variants} == (
        expected_pcp_tp_pairs
    )
    assert len(single_stage_variants) == len(expected_pcp_tp_pairs)


def test_prefill_enumerates_physical_ep_and_tp_slice_moe() -> None:
    """Verify MoE legality depends on physical divisibility, not block-quant padding."""
    base_moe = rf.from_hf_config(
        {
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": 1024,
            "shared_expert_intermediate_size": 512,
            "vocab_size": 32000,
        }
    )
    topology = rf.TOPOLOGIES["2x2x1"]
    tp_8 = 8
    tp_4 = 4
    pcp_2 = 2
    block_128 = 128
    # Divisible by tp=8 (1088 = 8 * 136) even when not divisible by 128.
    moe_div_tp_not_128 = tp_8 * block_128 + 64
    geom_partial_blk = dc_replace(
        base_moe, moe_inter=moe_div_tp_not_128, weight_block_size=(block_128, block_128)
    )
    pars_partial = _candidate_prefill_parallels(geom_partial_blk, topology)
    modes_tp8 = {
        (p.moe, p.ep)
        for p in pars_partial
        if p.pp == 1 and p.pcp == 1 and p.dp == 1 and p.tp == tp_8
    }
    assert ("tp_slice", 1) in modes_tp8
    assert ("ep", tp_8) in modes_tp8
    assert ("ep", tp_4) in modes_tp8

    # Physically indivisible by tp=8 (1028 % 8 == 4) excludes tp_slice at tp=8.
    geom_indiv = dc_replace(base_moe, moe_inter=1028)
    pars_indiv = _candidate_prefill_parallels(geom_indiv, topology)
    modes_indiv = {
        (p.moe, p.ep)
        for p in pars_indiv
        if p.pp == 1 and p.pcp == 1 and p.dp == 1 and p.tp == tp_8
    }
    assert ("tp_slice", 1) not in modes_indiv
    assert ("ep", tp_8) in modes_indiv

    # PCP > 1 allows both EP and TP-slice physically when divisible.
    pars_pcp = [
        (p.moe, p.ep)
        for p in _candidate_prefill_parallels(base_moe, topology)
        if p.pp == 1 and p.pcp == pcp_2 and p.dp == 1 and p.tp == tp_4
    ]
    assert ("ep", tp_4 * pcp_2) in pars_pcp
    assert ("tp_slice", 1) in pars_pcp


def test_solver_think_time_preserves_working_set_and_resident_cap() -> None:
    """Verify KvFitInput uses c/dp working set and records resident_batch_cap."""
    chip = rf.CHIPS["tpu7x"]
    geometry = rf.from_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    dtypes = rf.Dtypes(
        w_dense=1.0, w_expert=1.0, w_aux=2.0, kv=1.0, state=2.0, lm_head=2.0
    )
    base_scen = rf.TrafficScenario(
        name="think-ws",
        isl=32768,
        osl=512,
        prefix_hit_rate=0.9,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(512,),
        kv_working_set_turns=1.0,
    )
    think_scen = dc_replace(base_scen, think_time_s=150.0)
    plan_tt0 = rf.solve_serving_plan(
        geometry, dtypes, chip, base_scen, SolveOptions(mode="mixed", max_chips=4)
    )
    plan_tt60 = rf.solve_serving_plan(
        geometry, dtypes, chip, think_scen, SolveOptions(mode="mixed", max_chips=4)
    )
    expected_tp = 8
    pt_tt0 = next(
        p
        for p in plan_tt0.candidates
        if p.decode_pool.tp == expected_tp
        and p.decode_pool.dp == 1
        and p.decode_pool.pp == 1
        and p.decode_pool.pcp == 1
        and p.decode_pool.ep == expected_tp
        and p.decode_pool.kv_split == 1
    )
    pt_tt60 = next(
        p
        for p in plan_tt60.candidates
        if p.decode_pool.tp == expected_tp
        and p.decode_pool.dp == 1
        and p.decode_pool.pp == 1
        and p.decode_pool.pcp == 1
        and p.decode_pool.ep == expected_tp
        and p.decode_pool.kv_split == 1
    )
    assert pt_tt0.decode_pool.resident_batch_cap is not None
    assert pt_tt60.decode_pool.resident_batch_cap is not None
    assert (
        pt_tt60.decode_pool.resident_batch_cap < pt_tt0.decode_pool.resident_batch_cap
    )
    assert pt_tt60.effective_prefix_hit_rate is not None
    assert pt_tt0.effective_prefix_hit_rate is not None
    assert pt_tt0.effective_prefix_hit_rate < base_scen.prefix_hit_rate
    assert pt_tt60.effective_prefix_hit_rate < base_scen.prefix_hit_rate
    # Higher think time lowers resident batch (freeing minor state/act HBM) while
    # preserving the c/dp=512 working-set denominator so the hit rate stays clamped.
    assert pt_tt60.effective_prefix_hit_rate == pytest.approx(
        pt_tt0.effective_prefix_hit_rate, rel=2e-2
    )


def test_disagg_think_time_preserves_decode_working_set_hit_rate_clamp() -> None:
    """Verify disagg decode KvFitInput clamps hit rate by c/(y_d*dp) on GLM-5.2."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    geometry = bundle.geometry
    dtypes = bundle.dtypes
    base_scen = rf.TrafficScenario(
        name="disagg-think-ws",
        isl=32768,
        osl=256,
        prefix_hit_rate=0.9,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(256,),
        kv_working_set_turns=1.0,
    )
    think_scen = dc_replace(base_scen, think_time_s=60.0)
    opts = SolveOptions(
        mode="disagg",
        max_chips=24,
        topologies=(rf.TOPOLOGIES["2x2x2"],),
        include_pairs=True,
    )
    plan_tt0 = rf.solve_serving_plan(geometry, dtypes, chip, base_scen, opts)
    plan_tt60 = rf.solve_serving_plan(geometry, dtypes, chip, think_scen, opts)
    clamped_ceiling = 0.85

    def _dec_key(record: rf.PoolFloorRecord) -> tuple[object, ...]:
        """Extract structural decode pool identity for tt=0 vs tt=60 matching."""
        d = record.pool
        return (d.topology, d.tp, d.dp, d.ep, d.pp, d.pcp, d.kv_split, d.residual)

    tt60_by_key = {
        _dec_key(r): r.effective_prefix_hit_rate
        for r in plan_tt60.decode_pools
        if r.effective_prefix_hit_rate is not None
    }
    matched = [
        (r.effective_prefix_hit_rate, tt60_by_key[_dec_key(r)])
        for r in plan_tt0.decode_pools
        if _dec_key(r) in tt60_by_key
        and r.effective_prefix_hit_rate is not None
        and r.effective_prefix_hit_rate < clamped_ceiling
    ]
    assert matched
    for h0, h60 in matched:
        assert h60 == pytest.approx(h0, abs=1e-6)

    def _pair_key(pt: rf.ParetoPoint) -> tuple[object, ...]:
        """Extract structural paired-candidate identity for tt=0 vs tt=60 matching."""
        p = pt.prefill_pool
        d = pt.decode_pool
        assert p is not None
        return (
            p.instances,
            p.tp,
            p.dp,
            p.ep,
            p.pp,
            p.pcp,
            d.instances,
            d.tp,
            d.dp,
            d.ep,
            d.pp,
            d.kv_split,
        )

    tt60_pairs = {_pair_key(pt): pt for pt in plan_tt60.candidates}
    paired_multi_dec = [
        (pt, tt60_pairs[_pair_key(pt)])
        for pt in plan_tt0.candidates
        if pt.decode_pool.instances > 1
        and pt.effective_prefix_hit_rate is not None
        and pt.effective_prefix_hit_rate < clamped_ceiling
        and _pair_key(pt) in tt60_pairs
    ]
    assert paired_multi_dec
    for p0, p60 in paired_multi_dec[:20]:
        assert p60.effective_prefix_hit_rate == pytest.approx(
            p0.effective_prefix_hit_rate, abs=1e-6
        )
        assert p0.kv_cache_capacity_tokens is not None
        assert p60.kv_cache_capacity_tokens is not None
        assert p60.kv_cache_capacity_tokens >= p0.kv_cache_capacity_tokens

    # The solver keeps one residual mode per layout and think time can change which
    # mode it keeps, so compare the decode-pool rate only on same-mode pairs.
    clamped_decode_pairs = [
        (candidate_tt0, tt60_pairs[_pair_key(candidate_tt0)])
        for candidate_tt0 in plan_tt0.candidates
        if candidate_tt0.decode_pool.instances > 1
        and candidate_tt0.decode_effective_prefix_hit_rate is not None
        and candidate_tt0.decode_effective_prefix_hit_rate < clamped_ceiling
        and _pair_key(candidate_tt0) in tt60_pairs
        and tt60_pairs[_pair_key(candidate_tt0)].decode_pool.residual
        == candidate_tt0.decode_pool.residual
    ]
    assert clamped_decode_pairs
    for pair_tt0, pair_tt60 in clamped_decode_pairs:
        assert pair_tt0.decode_effective_prefix_hit_rate is not None
        assert pair_tt60.decode_effective_prefix_hit_rate is not None
        assert pair_tt60.decode_effective_prefix_hit_rate == pytest.approx(
            pair_tt0.decode_effective_prefix_hit_rate, abs=1e-6
        )


def test_moe_tp_slice_hbm_is_unpadded_and_pp_uses_heaviest_stage() -> None:
    """Verify MoE TP-slice HBM uses unpadded shard width and PP uses ceil(L/pp)."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry = bundle.geometry
    dtypes = bundle.dtypes
    no_router_dtypes = dc_replace(dtypes, router=0.0)
    w_tp8, _ = compute_w_ffn(geometry, dtypes, rf.Parallel(tp=8, moe="tp_slice"))
    w_tp16, _ = compute_w_ffn(geometry, dtypes, rf.Parallel(tp=16, moe="tp_slice"))
    w_tp8_nr, _ = compute_w_ffn(
        geometry, no_router_dtypes, rf.Parallel(tp=8, moe="tp_slice")
    )
    w_tp16_nr, _ = compute_w_ffn(
        geometry, no_router_dtypes, rf.Parallel(tp=16, moe="tp_slice")
    )
    # Router weights are replicated; routed + shared halve cleanly from TP8 to TP16.
    assert w_tp16_nr == pytest.approx(0.5 * w_tp8_nr, rel=1e-9)
    assert (w_tp8 - w_tp8_nr) == pytest.approx(w_tp16 - w_tp16_nr, rel=1e-9)

    w_attn_pp1 = compute_w_attn(
        geometry, dtypes, rf.Parallel(tp=1, pp=1), rf.count_layer_types(geometry)
    )
    w_attn_pp8 = compute_w_attn(
        geometry, dtypes, rf.Parallel(tp=1, pp=8), rf.count_layer_types(geometry)
    )
    expected_pp8_scale = 8.0 / 60.0
    assert w_attn_pp8 == pytest.approx(w_attn_pp1 * expected_pp8_scale, rel=1e-9)


def test_solver_allows_all_physical_multihost_dp_and_pp_layouts() -> None:
    """Verify multi-host physical enumeration keeps DP, PPxTP, and prefill PCPxDCP."""
    geometry = load_locked_bundle("qwen3_5_397b_fp8.json").geometry
    topo_4host = rf.TOPOLOGIES["2x2x4"]
    dec_pars = _candidate_decode_parallels(geometry, topo_4host)
    pre_pars = _candidate_prefill_parallels(geometry, topo_4host)
    assert dec_pars
    assert pre_pars
    assert all(p.pcp == 1 for p in dec_pars)
    assert len(dec_pars) < len(pre_pars)
    hybrid_dp = 2
    assert any(p.dp == hybrid_dp for p in dec_pars)
    assert any(p.pp > 1 and p.tp > 1 for p in dec_pars)
    assert any(p.pcp > 1 and p.kv_split > 1 for p in pre_pars)
    assert any(p.dp > 1 for p in pre_pars)
    assert any(p.moe == "ep" and 1 < p.ep < p.tp for p in dec_pars)
    assert any(p.moe == "tp_slice" and p.dp > 1 for p in dec_pars)
    assert all(p.tp * p.dp * p.pp * p.pcp == topo_4host.num_cores for p in dec_pars)
    assert all(p.pp <= geometry.num_layers for p in dec_pars)


def test_solver_long_context_bounded_only_by_physical_hbm() -> None:
    """Verify long-context capacity depends only on physical HBM."""
    chip = rf.CHIPS["tpu7x"]
    geometry = rf.from_hf_config(load_locked_config("qwen3_5_397b_fp8.json"))
    dtypes = rf.Dtypes(
        w_dense=1.0, w_expert=1.0, w_aux=2.0, kv=1.0, state=2.0, lm_head=2.0
    )
    scenario = rf.TrafficScenario(
        name="long-ctx-physical-hbm",
        isl=65536 - 512,
        osl=512,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(32,),
        kv_working_set_turns=1.0,
    )
    serving_plan = rf.solve_serving_plan(
        geometry, dtypes, chip, scenario, SolveOptions(mode="mixed", max_chips=4)
    )
    assert serving_plan.candidates
    tp_target = 8
    expected_batch_cap = 32
    point = next(
        cand
        for cand in serving_plan.candidates
        if cand.decode_pool.tp == tp_target
        and cand.decode_pool.dp == 1
        and cand.decode_pool.pp == 1
        and cand.decode_pool.pcp == 1
        and cand.decode_pool.kv_split == 1
    )
    assert point.decode_pool.resident_batch_cap == expected_batch_cap
    assert point.decode_pool.hbm_limit_gb == pytest.approx(chip.hbm_bytes / UNIT_GIGA)
    assert point.decode_pool.hbm_used_gb <= point.decode_pool.hbm_limit_gb


def test_solver_allows_pcp_and_pp_when_spec_k_exceeds_one() -> None:
    """Verify physics solver keeps prefill PCP > 1 and PP > 1 when spec_k > 1."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry = bundle.geometry
    dtypes = bundle.dtypes
    chip = rf.CHIPS["tpu7x"]
    scen_k3 = rf.TrafficScenario(
        name="pcp-pp-spec-k3",
        isl=8192,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=3.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
        spec_tokens=3,
    )
    plan_disagg = rf.solve_serving_plan(
        geometry, dtypes, chip, scen_k3, SolveOptions(mode="disagg", max_chips=8)
    )
    assert plan_disagg.prefill_pools
    assert plan_disagg.decode_pools
    assert any(r.pool.pcp > 1 for r in plan_disagg.prefill_pools)
    assert any(r.pool.pp > 1 for r in plan_disagg.prefill_pools)
    assert all(r.pool.pcp == 1 for r in plan_disagg.decode_pools)
    assert any(r.pool.pp > 1 for r in plan_disagg.decode_pools)
    assert any(r.is_pareto for r in plan_disagg.prefill_pools)
    assert any(r.is_pareto for r in plan_disagg.decode_pools)


def test_cli_ici_bw_override_scales_ici_bw_and_pool_tables(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CLI --ici-bw-gbps scales ICI bandwidth without altering d2d_bw."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    base_argv = [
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
    ]
    payloads: dict[str, dict[str, object]] = {}
    for label, extra in (
        ("default", []),
        ("fast", ["--ici-bw-gbps", "400"]),
        ("slow", ["--ici-bw-gbps", "50"]),
    ):
        parsed = run_cli_json(capsys, [*base_argv, *extra])
        assert isinstance(parsed, dict)
        payloads[label] = parsed

    default_payload, fast_payload, slow_payload = (
        payloads["default"],
        payloads["fast"],
        payloads["slow"],
    )
    assert fast_payload["candidates"]
    assert slow_payload["candidates"]
    assert fast_payload["hbm_reserve_gb"] == 0.0
    assert slow_payload["hbm_reserve_gb"] == 0.0
    assert (
        fast_payload["recommended"]["token_throughput_per_chip"]
        >= slow_payload["recommended"]["token_throughput_per_chip"]
    )
    tp_eight = 8

    def _find_tp8_tpot(payload: dict[str, object]) -> float:
        """Extract TP=8 EP=8 mixed candidate est_tpot_ms from CLI JSON payload."""
        cands = payload["candidates"]
        assert isinstance(cands, list)
        match = next(
            p
            for p in cands
            if p["decode_pool"]["tp"] == tp_eight
            and p["decode_pool"]["dp"] == 1
            and p["decode_pool"]["ep"] == tp_eight
            and p["decode_pool"]["kv_split"] == 1
        )
        return float(match["est_tpot_ms"])

    assert (
        _find_tp8_tpot(fast_payload)
        < _find_tp8_tpot(default_payload)
        < _find_tp8_tpot(slow_payload)
    )

    rc_disagg_txt = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "disagg",
            "--max-chips",
            "4",
            "--concurrency",
            "1",
            "--top-k",
            "2",
        ]
    )
    assert rc_disagg_txt == 0
    table_out = capsys.readouterr().out
    assert "prefill" in table_out
    assert "decode" in table_out
    assert "pareto" in table_out


def _assert_search_funnel(serving_plan: rf.ServingPlan) -> None:
    """Assert SearchStats monotonicity and frontier/SLO candidate counts match."""
    assert serving_plan.search is not None
    assert serving_plan.search.core_grid >= serving_plan.search.enumerated
    assert serving_plan.search.enumerated >= serving_plan.search.hbm_fit
    assert serving_plan.search.hbm_fit >= serving_plan.search.slo_met
    assert serving_plan.search.slo_met >= serving_plan.search.frontier
    assert serving_plan.search.frontier == len(serving_plan.frontier)
    assert serving_plan.search.slo_met == sum(
        1 for point in serving_plan.candidates if point.slo_met
    )


@dataclass(frozen=True, slots=True)
class _FunnelCase:
    """Test configuration for SearchStats funnel and decode floor checks."""

    mode: str
    max_chips: int
    include_pairs: bool
    topo_names: tuple[str, ...] | None = None
    think_time_s: float | None = None
    tpot_slo_ms: float | None = None
    concurrencies: tuple[int, ...] = (1, 8)
    check_floor: bool = False


@pytest.mark.parametrize(
    "case",
    [
        _FunnelCase(mode="mixed", max_chips=4, include_pairs=False, check_floor=True),
        _FunnelCase(
            mode="mixed",
            max_chips=4,
            include_pairs=False,
            think_time_s=0.0,
            tpot_slo_ms=0.001,
        ),
        _FunnelCase(
            mode="disagg",
            max_chips=256,
            include_pairs=True,
            topo_names=("2x2x1",),
            concurrencies=(8,),
        ),
    ],
    ids=["mixed_4chips", "mixed_tight_slo", "disagg_256chips_pairs"],
)
def test_hbm_breakdown_search_funnel_and_decode_floor_on_basis(
    case: _FunnelCase,
) -> None:
    """Verify HBM breakdown sums, SearchStats monotonicity, and decode_floor."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    funnel_isl = 4096
    funnel_osl = 256
    scenario = rf.TrafficScenario(
        name=f"funnel-{case.mode}",
        isl=funnel_isl,
        osl=funnel_osl,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=case.think_time_s,
        tpot_slo_ms=case.tpot_slo_ms,
        concurrencies=case.concurrencies,
        kv_working_set_turns=1.0,
    )
    topologies = (
        tuple(rf.TOPOLOGIES[name] for name in case.topo_names)
        if case.topo_names is not None
        else None
    )
    serving_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode=case.mode,
            max_chips=case.max_chips,
            include_pairs=case.include_pairs,
            topologies=topologies,
        ),
    )
    _assert_search_funnel(serving_plan)
    if case.tpot_slo_ms is not None:
        assert serving_plan.search is not None
        assert serving_plan.search.slo_met == 0
        assert serving_plan.search.frontier == 0
        assert len(serving_plan.frontier) == 0
        assert any("INFEASIBLE_SLO" in warn for warn in serving_plan.warnings)
    if case.check_floor:
        assert serving_plan.search is not None
        assert serving_plan.search.frontier > 0
        assert serving_plan.recommended is not None
        record = serving_plan.recommended
        assert record.decode_floor is not None
        assert record.decode_floor.hard_floor_ms > 0.0
        pool = record.decode_pool
        hbm_sum = pool.hbm_weights_gb + pool.hbm_kv_gb + pool.hbm_state_gb
        assert hbm_sum == pytest.approx(pool.hbm_used_gb, rel=1e-6)


def test_decode_pool_record_counts_decode_steps_after_first_token() -> None:
    """Verify standalone decode pool records use max(0, osl - 1) decode steps."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry = bundle.geometry
    dtypes = bundle.dtypes
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    osl_two = 2
    target_tp_ep = 8
    target_conc = 8
    ms_per_s = 1000.0
    scen_two = make_scenario(
        "dec-pool-osl2",
        isl=1024,
        osl=osl_two,
        concurrencies=(target_conc,),
    )
    plan_two = rf.solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scen_two,
        SolveOptions(mode="disagg", max_chips=8, topologies=(topo,)),
    )
    assert plan_two.decode_pools
    rec_two = next(
        rec
        for rec in plan_two.decode_pools
        if rec.pool.tp == target_tp_ep
        and rec.pool.dp == 1
        and rec.pool.ep == target_tp_ep
    )
    assert rec_two.tpot_ms is not None
    assert rec_two.tpot_ms > 0.0
    # osl=2 has exactly 1 decode step after the first token: rate = c_served / step_s.
    res_batch = rec_two.pool.resident_batch_cap or 1
    expected_rate = min(float(target_conc), float(res_batch)) / (
        rec_two.tpot_ms / ms_per_s
    )
    assert rec_two.request_rate_per_instance == pytest.approx(expected_rate, rel=1e-6)


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_residual_sp_pool_collapse_lowers_prefill_floor_and_keeps_one_candidate(
    fixture_name: str,
) -> None:
    """Verify SP residual collapses with replicated into one pool candidate."""
    bundle = load_locked_bundle(fixture_name)
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    scenario = rf.TrafficScenario(
        name="sp-residual-collapse",
        isl=8192,
        osl=512,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="disagg", topologies=(topo,)),
    )
    expected_tp = 8
    expected_ep = 8
    tp8_ep8_prefill = [
        rec
        for rec in plan.prefill_pools
        if rec.pool.tp == expected_tp
        and rec.pool.ep == expected_ep
        and rec.pool.dp == 1
        and rec.pool.pp == 1
        and rec.pool.pcp == 1
        and rec.pool.kv_split == 1
    ]
    assert len(tp8_ep8_prefill) == 1
    rec = tp8_ep8_prefill[0]
    assert rec.pool.residual == "sp"
    rep_floor = rf.step_floor(
        bundle.geometry,
        chip,
        rf.Parallel(tp=8, ep=8, moe="ep", residual="replicated"),
        rf.StepShape(batch=1, rows_per_seq=2048, context=8192),
        FloorOptions(dtypes=bundle.dtypes, topology=topo),
    )
    sp_floor = rf.step_floor(
        bundle.geometry,
        chip,
        rf.Parallel(tp=8, ep=8, moe="ep", residual="sp"),
        rf.StepShape(batch=1, rows_per_seq=2048, context=8192),
        FloorOptions(dtypes=bundle.dtypes, topology=topo),
    )
    assert sp_floor.hard_floor_s < rep_floor.hard_floor_s
    # PP > 1 or TP == 1 always selects replicated residual.
    for pool_rec in (*plan.prefill_pools, *plan.decode_pools):
        if pool_rec.pool.pp > 1 or pool_rec.pool.tp == 1:
            assert pool_rec.pool.residual == "replicated"


@pytest.mark.parametrize("osl", [1, 2, 16, 1024])
@pytest.mark.parametrize("accept_len", [1.0, 3.0])
def test_mixed_overflow_and_disagg_closed_loop_conservation(
    osl: int,
    accept_len: float,
) -> None:
    """Verify mixed prefill-overflow and prefill-starved disagg Little's Law."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    scenario = rf.TrafficScenario(
        name="closed-loop-conservation",
        isl=32768,
        osl=osl,
        prefix_hit_rate=0.0,
        accept_len=accept_len,
        think_time_s=0.0,
        concurrencies=(32,),
        kv_working_set_turns=1.0,
        spec_tokens=3 if accept_len > 1.0 else None,
    )
    mixed_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", topologies=(topo,)),
    )
    assert mixed_plan.candidates
    for point in mixed_plan.candidates:
        assert math.isfinite(point.est_ttft_ms)
        assert math.isfinite(point.est_tpot_ms)
        assert point.est_ttft_ms > 0.0
        if osl == 1:
            assert point.p_mixed == 0.0

    overflow_case_osl = 16
    disagg_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="disagg",
            max_chips=12 if (osl == overflow_case_osl and accept_len == 1.0) else 8,
            topologies=(topo,),
            include_pairs=True,
        ),
    )
    assert disagg_plan.candidates
    dec_steps = _decode_steps_per_req(osl, accept_len)
    for point in disagg_plan.candidates:
        assert math.isfinite(point.est_ttft_ms)
        assert math.isfinite(point.token_throughput_per_chip)
        rate_req_s = (
            point.output_throughput_per_chip * float(point.total_chips) / float(osl)
        )
        cycle_s = point.est_ttft_ms / 1000.0 + dec_steps * (
            point.est_tpot_ms * accept_len / 1000.0
        )
        assert float(point.concurrency) / rate_req_s <= cycle_s * (1.0 + 1e-6)


@pytest.mark.parametrize(
    ("subcmd_and_bad_flags", "expected_err"),
    [
        (
            [
                "solve",
                "--example-scenario",
                "chat-8k1k",
                "--max-chips",
                "4",
                "--ici-bw-gbps",
                "0",
            ],
            "--ici-bw-gbytes-per-s",
        ),
        (
            [
                "solve",
                "--example-scenario",
                "chat-8k1k",
                "--max-chips",
                "4",
                "--ici-bw-gbps",
                "-10",
            ],
            "--ici-bw-gbytes-per-s",
        ),
        (
            [
                "solve",
                "--example-scenario",
                "chat-8k1k",
                "--max-chips",
                "4",
                "--max-instances",
                "0",
            ],
            "--max-instances",
        ),
        (
            ["solve", "--max-chips", "4", "--example-slo-tier", "interactive"],
            "--example-slo-tier",
        ),
        (["plan", "--tp", "8", "--concurrency", ""], "--concurrency"),
    ],
    ids=[
        "zero-ici-bw",
        "negative-ici-bw",
        "zero-max-instances",
        "slo-tier-without-preset",
        "empty-concurrency",
    ],
)
def test_cli_validation_rejects_invalid_flags(
    locked_config_path: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
    subcmd_and_bad_flags: list[str],
    expected_err: str,
) -> None:
    """Verify CLI rejects non-positive flags and incompatible flag pairs."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    subcmd, *rest = subcmd_and_bad_flags
    rc_bad = cli.main([subcmd, "--config", str(cfg_path), *rest])
    assert rc_bad == _EXPECTED_TWO_INSTANCES
    assert expected_err in capsys.readouterr().err


def test_cli_validation_rejects_invalid_flags_and_writes_warnings_to_stderr(
    locked_config_path: Callable[[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify NaN TrafficScenario fails validation and CLI warnings stay on stderr."""
    cfg_path = locked_config_path("qwen3_5_397b_fp8.json")
    with pytest.raises(ValueError, match="prefix_hit_rate"):
        make_scenario(
            "nan-isl",
            isl=1024,
            osl=128,
            prefix_hit_rate=float("nan"),
            concurrencies=(1,),
        )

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
            "--tpot-slo-ms",
            "0.01",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "WARNING:" in captured.err
    assert "WARNING:" not in captured.out


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_locked_fixtures_mixed_and_disagg_end_to_end(fixture_name: str) -> None:
    """Verify all locked basis fixtures solve cleanly across mixed and disagg modes."""
    bundle = load_locked_bundle(fixture_name)
    chip = rf.CHIPS["tpu7x"]
    scenario = rf.TrafficScenario(
        name="locked-matrix",
        isl=4096,
        osl=256,
        prefix_hit_rate=0.5,
        accept_len=2.0,
        think_time_s=1.0,
        concurrencies=(1, 16),
        kv_working_set_turns=1.0,
    )
    mixed = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=8),
    )
    assert mixed.candidates
    disagg = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="disagg",
            max_chips=16,
            topologies=(rf.TOPOLOGIES["2x2x1"], rf.TOPOLOGIES["2x2x2"]),
            include_pairs=True,
        ),
    )
    assert disagg.candidates
    assert any(
        pt.prefill_pool is not None and pt.decode_pool is not None
        for pt in disagg.candidates
    )


def test_pp_mixed_step_conserves_prefill_work_across_microbatches() -> None:
    """Verify PP > 1 mixed steps split uncached prefill tokens across microbatches."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = rf.TrafficScenario(
        name="pp-mixed-prefill",
        isl=8192,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(4,),
        kv_working_set_turns=1.0,
    )
    hbm_limit_b = float(chip.hbm_bytes)
    eval_context = _SolveContext(
        geometry=bundle.geometry,
        dtypes=bundle.dtypes,
        chip=chip,
        scenario=scenario,
        mode="mixed",
        max_chips=8,
        max_instances=1,
        hbm_reserve_gb=0.0,
        hbm_limit_b=hbm_limit_b,
        hbm_limit_gb=hbm_limit_b / UNIT_GIGA,
        effective_accept_len=1.0,
        spec_k=0,
        ctx_full=scenario.isl + scenario.osl,
        ctx_mid=scenario.isl + scenario.osl // 2,
        eff_isl=scenario.isl,
        n_chunks=1,
        c_max=4,
        shared_prefix_tokens=0,
        collective_latency_s=0.0,
        sort_by="throughput",
    )
    mixed_shape = rf.StepShape(
        batch=4,
        rows_per_seq=1,
        context=4096,
        state_writes=1,
        prefill_tokens=4096,
        prefix_hit_rate=0.0,
    )
    pp1_s, _ = _eval_pp_step_serial(
        eval_context,
        rf.TOPOLOGIES["2x2x1"],
        rf.Parallel(tp=8, pp=1, ep=8, moe="ep"),
        mixed_shape,
        local_batch=4,
    )
    pp2_s, _ = _eval_pp_step_serial(
        eval_context,
        rf.TOPOLOGIES["2x2x2"],
        rf.Parallel(tp=8, pp=2, ep=8, moe="ep"),
        mixed_shape,
        local_batch=4,
    )
    assert pp2_s < 0.75 * pp1_s
    assert pp2_s >= 0.45 * pp1_s


_EXPECTED_TWO_INSTANCES = 2
_CHUNK_512 = 512
_DEFAULT_CHUNK_2048 = 2048
_CUSTOM_CHIP_COUNT_SIX = 6
_DISAGG_RATIO_ISL = 131_072
_DISAGG_RATIO_OSL = 512
_DISAGG_RATIO_CONC = 128
_DISAGG_MAX_INSTANCES_SIX = 6
_MIN_CLAMPED_DECODE_INSTANCES = 3
_REACHABLE_AT_C1_UNMET_AT_C128_TPOT_MS = 12.0


def test_cli_pairs_max_instances_and_kv_offload_gb(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI --pairs/--max-instances output and positive kv_offload_gb."""
    cfg_path = tmp_path / "qwen.json"
    cfg_path.write_text(
        json.dumps(load_locked_config("qwen3_5_397b_fp8.json")), encoding="utf-8"
    )
    chip_spec_path = tmp_path / "chip_2x2x1.json"
    chip_spec_path.write_text(
        json.dumps(
            {
                "schema_version": rf.constants.CHIP_SPEC_SCHEMA,
                "provenance": "jax_tpu_info",
                "name": "tpu7x_single_slice",
                "base": "tpu7x",
                "topologies": [{"name": "2x2x1", "chip_axes": [2, 2, 1]}],
            }
        ),
        encoding="utf-8",
    )
    for extra_flags in (["--json"], []):
        argv = [
            "solve",
            "--config",
            str(cfg_path),
            "--chip-spec",
            str(chip_spec_path),
            "--example-scenario",
            "chat-8k1k",
            "--concurrency",
            "8",
            "--mode",
            "disagg",
            "--pairs",
            "--max-instances",
            str(_EXPECTED_TWO_INSTANCES),
            "--top-k",
            "1",
            *extra_flags,
        ]
        rc = cli.main(argv)
        assert rc == 0
        captured = capsys.readouterr()
        assert "WARNING:" not in captured.out
        if extra_flags:
            payload = json.loads(captured.out)
            assert payload["candidates"]
            for point in payload["candidates"]:
                assert point["prefill_pool"] is not None
                assert point["decode_pool"] is not None
                assert point["prefill_pool"]["instances"] <= _EXPECTED_TWO_INSTANCES
                assert point["decode_pool"]["instances"] <= _EXPECTED_TWO_INSTANCES
                assert point["decode_effective_prefix_hit_rate"] is not None
        else:
            assert "P " in captured.out
            assert " + D " in captured.out
            assert "# Dtypes:" in captured.out

    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    base_scenario = rf.TrafficScenario(
        name="offload-check",
        isl=8192,
        osl=256,
        prefix_hit_rate=0.9,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(64,),
        kv_working_set_turns=2.0,
        kv_offload_gb=0.0,
    )
    offload_scenario = dc_replace(base_scenario, kv_offload_gb=64.0)
    opts = SolveOptions(mode="mixed", max_chips=8, topologies=(rf.TOPOLOGIES["2x2x1"],))
    no_offload = rf.solve_serving_plan(
        bundle.geometry, bundle.dtypes, chip, base_scenario, opts
    )
    with_offload = rf.solve_serving_plan(
        bundle.geometry, bundle.dtypes, chip, offload_scenario, opts
    )
    no_hit_by_key = {
        (pt.decode_pool.tp, pt.decode_pool.dp, pt.decode_pool.ep): pt
        for pt in no_offload.candidates
    }
    improved = [
        pt
        for pt in with_offload.candidates
        if (
            pt.kv_cache_capacity_tokens is not None
            and (pt.decode_pool.tp, pt.decode_pool.dp, pt.decode_pool.ep)
            in no_hit_by_key
            and pt.kv_cache_capacity_tokens
            > (
                no_hit_by_key[
                    (pt.decode_pool.tp, pt.decode_pool.dp, pt.decode_pool.ep)
                ].kv_cache_capacity_tokens
                or 0
            )
        )
    ]
    assert improved


def test_cli_auto_mode_text_prints_pool_tables_and_hf_diffs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --mode auto text stdout prints mixed rows, pool tables, and HF diffs."""
    cfg_path = tmp_path / "qwen.json"
    cfg_path.write_text(
        json.dumps(load_locked_config("qwen3_5_397b_fp8.json")), encoding="utf-8"
    )
    rc = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "auto",
            "--max-chips",
            "8",
            "--top-k",
            "2",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "WARNING:" not in captured.out
    assert "# Dtypes:" in captured.out
    assert "# HF config diffs:" in captured.out
    assert "kv_dtype" in captured.out
    assert "state_dtype" in captured.out
    assert "est_int_tok_s" in captured.out
    assert "out_tok_chip" in captured.out
    assert "out_tok_slice" in captured.out
    assert "est_qps" in captured.out
    assert "qps_inst" in captured.out
    assert "prefill" in captured.out
    assert "decode" in captured.out


def test_cli_rejects_max_instances_without_max_chips_in_mixed_mode(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject --max-instances without --max-chips unless --mode disagg --pairs."""
    cfg_path = tmp_path / "qwen.json"
    cfg_path.write_text(
        json.dumps(load_locked_config("qwen3_5_397b_fp8.json")), encoding="utf-8"
    )
    chip_spec_path = tmp_path / "chip_2x2x1.json"
    chip_spec_path.write_text(
        json.dumps(
            {
                "schema_version": rf.constants.CHIP_SPEC_SCHEMA,
                "provenance": "jax_tpu_info",
                "name": "tpu7x_single_slice",
                "base": "tpu7x",
                "topologies": [{"name": "2x2x1", "chip_axes": [2, 2, 1]}],
            }
        ),
        encoding="utf-8",
    )
    for bad_argv in (
        ["--mode", "mixed", "--max-instances", "1"],
        ["--mode", "auto", "--max-instances", "1"],
        ["--mode", "disagg", "--max-instances", "1"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli.main(
                [
                    "solve",
                    "--config",
                    str(cfg_path),
                    "--chip-spec",
                    str(chip_spec_path),
                    "--example-scenario",
                    "chat-8k1k",
                    *bad_argv,
                ]
            )
        assert exc_info.value.code == _EXPECTED_TWO_INSTANCES
        assert "--max-chips" in capsys.readouterr().err

    rc_ok = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--chip-spec",
            str(chip_spec_path),
            "--example-scenario",
            "chat-8k1k",
            "--concurrency",
            "8",
            "--mode",
            "disagg",
            "--pairs",
            "--max-instances",
            "2",
            "--top-k",
            "1",
            "--json",
        ]
    )
    assert rc_ok == 0


def test_cli_max_num_batched_tokens_sets_prefill_chunk(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --max-num-batched-tokens sets prefill_chunk on preset and custom runs."""
    cfg_path = tmp_path / "glm.json"
    cfg_path.write_text(
        json.dumps(load_locked_config("glm_5_2_fp8.json")), encoding="utf-8"
    )
    common_tail = ["--max-chips", "8", "--concurrency", "8", "--top-k", "1", "--json"]
    custom_flags = [
        "--isl",
        "2048",
        "--osl",
        "128",
        "--prefix-hit-rate",
        "0.0",
        "--accept-len",
        "1.0",
        "--think-time-s",
        "0.0",
    ]
    preset_flags = ["--example-scenario", "chat-8k1k"]

    for base_flags in (preset_flags, custom_flags):
        rc_default = cli.main(
            ["solve", "--config", str(cfg_path), *base_flags, *common_tail]
        )
        assert rc_default == 0
        default_payload = json.loads(capsys.readouterr().out)
        assert default_payload["scenario"]["prefill_chunk"] == _DEFAULT_CHUNK_2048

        rc_custom = cli.main(
            [
                "solve",
                "--config",
                str(cfg_path),
                *base_flags,
                "--max-num-batched-tokens",
                str(_CHUNK_512),
                *common_tail,
            ]
        )
        assert rc_custom == 0
        custom_payload = json.loads(capsys.readouterr().out)
        assert custom_payload["scenario"]["prefill_chunk"] == _CHUNK_512

    rc_bad = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            *preset_flags,
            "--max-num-batched-tokens",
            "0",
            *common_tail,
        ]
    )
    assert rc_bad == _EXPECTED_TWO_INSTANCES
    assert "--max-num-batched-tokens" in capsys.readouterr().err


def test_public_legality_predicates_and_custom_non_pow2_ep_rejection() -> None:
    """Verify public layout predicates and non-multiple ep > tp rejection on 2x3x1."""
    qwen_bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    glm_bundle = load_locked_bundle("glm_5_2_fp8.json")
    qwen_geom = qwen_bundle.geometry
    glm_geom = glm_bundle.geometry

    for deg in (1, 2, 4, 8, 16, 32, 64):
        if deg > 1:
            derive_gdn_head_geometry(
                qwen_geom.linear_k_heads, qwen_geom.linear_v_heads, deg
            )
        assert rf.is_valid_gdn_degree(qwen_geom, deg) is True
    for bad_deg in (3, 6, 128):
        assert rf.is_valid_gdn_degree(qwen_geom, bad_deg) is False
        assert rf.is_valid_gdn_degree(glm_geom, bad_deg) is True

    assert rf.is_valid_head_tp(qwen_geom, 8) is True
    assert rf.is_valid_head_tp(qwen_geom, 6) is False
    assert rf.valid_kv_splits_for_tp(qwen_geom, 8) == (1, 2, 4)
    assert rf.is_valid_tp_slice_moe(qwen_geom, 8) is True
    assert rf.is_valid_tp_slice_moe(qwen_geom, 6) is False

    custom_cfg = override_locked_config(
        "glm_5_2_fp8.json", {"n_routed_experts": 24, "moe_intermediate_size": 1536}
    )
    custom_geom = rf.from_hf_config(custom_cfg)
    assert rf.is_valid_expert_parallel(custom_geom, tp=4, ep=6) is False
    assert rf.is_valid_expert_parallel(custom_geom, tp=4, ep=4) is True
    assert rf.is_valid_expert_parallel(custom_geom, tp=4, ep=12) is True

    topo_2x3x1 = rf.SliceTopology("2x3x1", (2, 3, 1))
    scenario = rf.TrafficScenario(
        name="non-pow2-ep",
        isl=1024,
        osl=128,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(4,),
        kv_working_set_turns=1.0,
    )
    serving_plan = rf.solve_serving_plan(
        custom_geom,
        glm_bundle.dtypes,
        rf.CHIPS["tpu7x"],
        scenario,
        SolveOptions(
            mode="mixed",
            max_chips=_CUSTOM_CHIP_COUNT_SIX,
            topologies=(topo_2x3x1,),
        ),
    )
    assert serving_plan.candidates
    assert not any(
        pt.decode_pool.ep > pt.decode_pool.tp
        and pt.decode_pool.ep % pt.decode_pool.tp != 0
        for pt in serving_plan.candidates
    )


def test_frontier_built_before_top_k_slice() -> None:
    """Verify Pareto frontier retains non-top-k Pareto points before top_k slicing."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = rf.TrafficScenario(
        name="frontier-topk",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
    )
    topos = (rf.TOPOLOGIES["2x2x1"], rf.TOPOLOGIES["2x2x2"])
    full_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="mixed",
            max_chips=8,
            topologies=topos,
            sort_by="throughput",
        ),
    )
    assert len(full_plan.frontier) >= _EXPECTED_TWO_INSTANCES
    full_payload = rf.build_solve_payload(full_plan, chip=chip, top_k=None)
    topk_payload = rf.build_solve_payload(full_plan, chip=chip, top_k=1)
    assert len(topk_payload["candidates"]) == 1
    assert len(topk_payload["frontier"]) == len(full_plan.frontier)
    assert len(topk_payload["frontier"]) == len(full_payload["frontier"])


def test_disagg_ratio_search_clamps_b_one_by_hbm_cap() -> None:
    """Verify max_chips=None ratio search clamps decode batch by HBM capacity."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = rf.TrafficScenario(
        name="disagg-hbm-ratio-clamp",
        isl=_DISAGG_RATIO_ISL,
        osl=_DISAGG_RATIO_OSL,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(_DISAGG_RATIO_CONC,),
        kv_working_set_turns=1.0,
    )
    serving_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=None,
            max_instances=_DISAGG_MAX_INSTANCES_SIX,
            topologies=(rf.TOPOLOGIES["2x2x1"],),
        ),
    )
    assert serving_plan.candidates
    max_decode_instances = max(
        pt.decode_pool.instances for pt in serving_plan.candidates
    )
    assert max_decode_instances >= _MIN_CLAMPED_DECODE_INSTANCES


def test_slo_unmet_warning_fires_alongside_context_warning_and_pool_only() -> None:
    """Verify SLO_UNMET fires alongside context overflow, pool-only, & infeasible."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    assert rf.NO_FEASIBLE_LAYOUT_WARNING == rf.constants.NO_FEASIBLE_LAYOUT_WARNING

    mixed_scenario = rf.TrafficScenario(
        name="ctx-plus-slo-unmet",
        isl=bundle.geometry.max_position_embeddings + 1024,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(_DISAGG_RATIO_CONC,),
        kv_working_set_turns=1.0,
        ttft_slo_ms=1_000_000.0,
        tpot_slo_ms=_REACHABLE_AT_C1_UNMET_AT_C128_TPOT_MS,
    )
    mixed_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        mixed_scenario,
        SolveOptions(mode="mixed", max_chips=8, topologies=(rf.TOPOLOGIES["2x2x1"],)),
    )
    assert mixed_plan.recommended is not None
    assert mixed_plan.recommended.slo_met is False
    assert mixed_plan.recommended.slo_verdict == rf.SLO_VERDICT_UNDECIDED
    assert rf.UNDECIDED_SLO_WARNING in mixed_plan.warnings
    assert any(
        "CONTEXT_EXCEEDS_MAX_POSITION_EMBEDDINGS" in w for w in mixed_plan.warnings
    )
    assert any("SLO_UNMET" in w for w in mixed_plan.warnings)

    ruled_out_tpot_ms = 0.001
    ruled_out_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        dc_replace(mixed_scenario, tpot_slo_ms=ruled_out_tpot_ms),
        SolveOptions(mode="mixed", max_chips=8, topologies=(rf.TOPOLOGIES["2x2x1"],)),
    )
    assert ruled_out_plan.recommended is None
    assert any(
        "CONTEXT_EXCEEDS_MAX_POSITION_EMBEDDINGS" in w for w in ruled_out_plan.warnings
    )
    assert any("SLO_UNMET" in w for w in ruled_out_plan.warnings)

    pool_only_scenario = rf.TrafficScenario(
        name="pool-only-slo-unmet",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(_DISAGG_RATIO_CONC,),
        kv_working_set_turns=1.0,
        tpot_slo_ms=_REACHABLE_AT_C1_UNMET_AT_C128_TPOT_MS,
    )
    pool_only_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        pool_only_scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=False,
            max_chips=8,
            topologies=(rf.TOPOLOGIES["2x2x1"],),
        ),
    )
    assert not pool_only_plan.candidates
    assert any("SLO_UNMET" in w for w in pool_only_plan.warnings)
    assert any("DISAGG_PAIRS_NOT_EVALUATED" in w for w in pool_only_plan.warnings)

    tiny_chip = dc_replace(chip, hbm_bytes=1_000_000_000)
    infeasible_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        tiny_chip,
        pool_only_scenario,
        SolveOptions(mode="mixed", max_chips=8, topologies=(rf.TOPOLOGIES["2x2x1"],)),
    )
    assert rf.NO_FEASIBLE_LAYOUT_WARNING in infeasible_plan.warnings


def test_disagg_point_records_decode_effective_prefix_hit_rate() -> None:
    """Verify ParetoPoint stores decode hit rate matching working set c/(y_d*dp)."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = rf.TrafficScenario(
        name="decode-hit-rate-record",
        isl=16384,
        osl=256,
        prefix_hit_rate=0.9,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(64,),
        kv_working_set_turns=2.0,
    )
    disagg_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=16,
            max_instances=4,
            topologies=(rf.TOPOLOGIES["2x2x1"],),
        ),
    )
    multi_dec = [
        pt
        for pt in disagg_plan.candidates
        if pt.decode_pool.instances > 1
        and pt.decode_effective_prefix_hit_rate is not None
    ]
    assert multi_dec
    ctx_full = scenario.isl + scenario.osl
    for pt in multi_dec[:5]:
        d_pool = pt.decode_pool
        parallel = pool_to_parallel(d_pool)
        w_base_b = hbm_footprint_per_core_bytes(
            bundle.geometry, bundle.dtypes, parallel, SeqKvLayout(0, 0), chip=chip
        )
        kv_per_tok, fixed_per_seq = rf.kv_bytes_per_core_parts(
            bundle.geometry, bundle.dtypes, parallel, ctx_full, chip=chip
        )
        working_set_decode = max(
            1, math.ceil(pt.concurrency / (d_pool.instances * max(1, d_pool.dp)))
        )
        _, expected_dec_hit = kv_capacity_and_hit_rate(
            bundle.geometry,
            bundle.dtypes,
            parallel,
            d_pool.resident_batch_cap,
            KvFitInput(
                working_set_batch=working_set_decode,
                ctx_full=ctx_full,
                hbm_limit_b=float(chip.hbm_bytes),
                w_base_b=w_base_b,
                b_kv_phys_core=kv_per_tok,
                offload_b_per_core=0.0,
                prefix_hit_rate=scenario.prefix_hit_rate,
                kv_working_set_turns=scenario.kv_working_set_turns,
                fixed_kv_per_seq_bytes=fixed_per_seq,
            ),
            chip=chip,
        )
        assert pt.decode_effective_prefix_hit_rate == pytest.approx(
            expected_dec_hit, abs=1e-6
        )

    mixed_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=8, topologies=(rf.TOPOLOGIES["2x2x1"],)),
    )
    assert mixed_plan.candidates
    assert all(
        pt.decode_effective_prefix_hit_rate
        == pytest.approx(pt.effective_prefix_hit_rate, abs=1e-9)
        for pt in mixed_plan.candidates
    )


def test_mixed_pp_gt_one_uses_clamped_chunk_count_for_ttft() -> None:
    """Verify mixed PP > 1 TTFT prices every chunk of the clamped chunk count."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    tpu_chip = rf.CHIPS["tpu7x"]
    topology = rf.TOPOLOGIES["2x2x2"]
    scenario = rf.TrafficScenario(
        name="mixed-pp-clamped-chunks",
        isl=16384,
        osl=4096,
        prefix_hit_rate=0.92,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1024,),
        prefill_chunk=2048,
        kv_working_set_turns=3.5,
    )
    serving_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        tpu_chip,
        scenario,
        SolveOptions(mode="mixed", topologies=(topology,)),
    )
    target_pp_degree = 4
    pp_candidates = [
        candidate
        for candidate in serving_plan.candidates
        if candidate.decode_pool.pp == target_pp_degree
        and candidate.effective_prefix_hit_rate is not None
        and candidate.effective_prefix_hit_rate < scenario.prefix_hit_rate
    ]
    assert pp_candidates
    candidate = pp_candidates[0]
    effective_hit_rate = candidate.effective_prefix_hit_rate
    assert effective_hit_rate is not None

    unclamped_isl = max(1, math.ceil((1.0 - scenario.prefix_hit_rate) * scenario.isl))
    unclamped_chunks = max(1, math.ceil(unclamped_isl / scenario.prefill_chunk))
    clamped_isl = max(1, math.ceil((1.0 - effective_hit_rate) * scenario.isl))
    clamped_chunks = max(1, math.ceil(clamped_isl / scenario.prefill_chunk))
    assert clamped_chunks > unclamped_chunks

    parallel = pool_to_parallel(candidate.decode_pool)
    eval_context = _SolveContext(
        geometry=bundle.geometry,
        dtypes=bundle.dtypes,
        chip=tpu_chip,
        scenario=scenario,
        mode="mixed",
        max_chips=None,
        max_instances=None,
        hbm_reserve_gb=0.0,
        hbm_limit_b=float(tpu_chip.hbm_bytes),
        hbm_limit_gb=float(tpu_chip.hbm_bytes) / UNIT_GIGA,
        effective_accept_len=1.0,
        spec_k=0,
        ctx_full=scenario.isl + scenario.osl,
        ctx_mid=scenario.isl + scenario.osl // 2,
        eff_isl=unclamped_isl,
        n_chunks=unclamped_chunks,
        c_max=max(scenario.concurrencies),
        shared_prefix_tokens=round(scenario.prefix_hit_rate * scenario.isl),
    )
    resident_batch = candidate.decode_pool.resident_batch_cap
    assert resident_batch is not None
    assert resident_batch * max(1, candidate.decode_pool.dp) >= max(
        scenario.concurrencies
    )
    cached_prefix_tokens = max(0, scenario.isl - clamped_isl)
    chunk_tokens = min(clamped_isl, scenario.prefill_chunk)
    avg_prior_tokens = cached_prefix_tokens + 0.5 * float(
        max(0, clamped_isl - chunk_tokens)
    )
    mixed_span = avg_prior_tokens + float(chunk_tokens)
    shared_prefix_tokens = round(effective_hit_rate * scenario.isl)
    decode_rows = resident_batch - 1
    mix_verify_serial_s, _ = _eval_pp_step_serial(
        eval_context,
        topology,
        parallel,
        rf.StepShape(
            batch=decode_rows,
            rows_per_seq=1,
            context=eval_context.ctx_mid,
            state_writes=1,
            prefill_tokens=round(mixed_span),
            prefix_hit_rate=(
                avg_prior_tokens / mixed_span if mixed_span > 0.0 else 0.0
            ),
            shared_prefix_tokens=shared_prefix_tokens,
        ),
        decode_rows,
        pp_part=candidate.decode_pool.pp_layer_partition,
    )
    clamped_chunk_ttft_ms = float(clamped_chunks) * mix_verify_serial_s * 1000.0
    unclamped_ttft_ms = float(unclamped_chunks) * mix_verify_serial_s * 1000.0
    assert clamped_chunk_ttft_ms > unclamped_ttft_ms
    # The chunk cycle prices every clamped chunk, plus the pipeline fill.
    assert candidate.est_ttft_ms >= clamped_chunk_ttft_ms * (1.0 - 1e-9)


@pytest.mark.parametrize("serving_mode", ["disagg", "auto"])
@pytest.mark.parametrize("include_pairs", [False, True])
def test_no_feasible_layout_warning_when_prefill_fits_but_decode_empty(
    *,
    serving_mode: str,
    include_pairs: bool,
) -> None:
    """Verify NO_FEASIBLE_LAYOUT_WARNING fires when prefill fits but decode does not."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    tpu_chip = rf.CHIPS["tpu7x"]
    scenario = rf.TrafficScenario(
        name="prefill-fits-decode-overflow",
        isl=131072,
        osl=65536,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
        tpot_slo_ms=100.0,
    )
    serving_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        tpu_chip,
        scenario,
        SolveOptions(
            mode=serving_mode,
            max_chips=8,
            hbm_reserve_gb=6.6,
            topologies=(rf.TOPOLOGIES["2x2x1"],),
            include_pairs=include_pairs,
        ),
    )
    assert serving_plan.prefill_pools
    assert not serving_plan.decode_pools
    assert not serving_plan.candidates
    assert serving_plan.recommended is None
    assert rf.NO_FEASIBLE_LAYOUT_WARNING in serving_plan.warnings
    assert not any("SLO_UNMET" in warning for warning in serving_plan.warnings)
    assert not any(
        "DISAGG_PAIRS_NOT_EVALUATED" in warning for warning in serving_plan.warnings
    )


def _hand_prefill_effective_hit(
    bundle: LockedBundle,
    chip: rf.ChipSpec,
    pool: rf.PoolMeshPlan,
    scenario: rf.TrafficScenario,
    hbm_reserve_gb: float = 0.0,
) -> float:
    """Compute prefill effective prefix hit rate using isl-only working set."""
    parallel = pool_to_parallel(pool)
    hbm_limit_b = max(0.0, float(chip.hbm_bytes) - hbm_reserve_gb * UNIT_GIGA)
    if parallel.pp > 1:
        pp_part = pool.pp_layer_partition
        if pp_part is None:
            even_cap = max(1, math.ceil(bundle.geometry.num_layers / parallel.pp))
            pp_part, stage_bd, _, pp_ok = pp_stage_breakdowns(
                bundle.geometry,
                bundle.dtypes,
                parallel,
                (scenario.isl, 1),
                options=PpStageOptions(max_stage_layers=even_cap),
                chip=chip,
            )
            if not pp_ok or stage_bd.total > hbm_limit_b:
                pp_part, _, _, _ = pp_stage_breakdowns(
                    bundle.geometry,
                    bundle.dtypes,
                    parallel,
                    (scenario.isl, 1),
                    options=PpStageOptions(),
                    chip=chip,
                )
        per_stage = pp_stage_per_stage_breakdowns(
            bundle.geometry,
            bundle.dtypes,
            parallel,
            (scenario.isl, 1),
            pp_part,
            chip=chip,
        )
        w_base_b = max(bd.weights for bd in per_stage)
        state_b = max(bd.state for bd in per_stage)
        kv_tok, fixed_seq = pp_stage_kv_parts(
            bundle.geometry,
            bundle.dtypes,
            parallel,
            (pp_part, scenario.isl),
            chip=chip,
        )
    else:
        breakdown = hbm_breakdown_per_core_bytes(
            bundle.geometry, bundle.dtypes, parallel, SeqKvLayout(1, 0), chip=chip
        )
        w_base_b = hbm_footprint_per_core_bytes(
            bundle.geometry, bundle.dtypes, parallel, SeqKvLayout(0, 0), chip=chip
        )
        state_b = breakdown.state
        kv_tok, fixed_seq = kv_bytes_per_core_parts(
            bundle.geometry,
            bundle.dtypes,
            parallel,
            scenario.isl,
            physical=False,
            chip=chip,
        )
    avail_b = max(0.0, hbm_limit_b - w_base_b - state_b - fixed_seq)
    cap_tokens = avail_b / kv_tok if kv_tok > 0.0 else math.inf
    ws_batch = max(
        1,
        math.ceil(scenario.concurrencies[0] / max(1, pool.instances * max(1, pool.dp))),
    )
    ws_tokens = scenario.kv_working_set_turns * float(ws_batch * scenario.isl)
    return scenario.prefix_hit_rate * min(1.0, cap_tokens / max(1.0, ws_tokens))


def _pool_identity(pool: rf.PoolMeshPlan) -> tuple[object, ...]:
    """Return structural identity key for pool superset comparison."""
    return (
        pool.topology,
        pool.instances,
        pool.tp,
        pool.dp,
        pool.ep,
        pool.pp,
        pool.pcp,
        pool.kv_split,
        pool.residual,
    )


def _assert_closed_loop_littles_law(
    points: tuple[rf.ParetoPoint, ...],
    scenario: rf.TrafficScenario,
) -> None:
    """Assert every point satisfies Little's law N = rate * (TTFT + dec + think)."""
    dec_steps = _decode_steps_per_req(scenario.osl, scenario.accept_len)
    for point in points:
        rate_req_s = point.request_rate_qps
        dec_time_s = dec_steps * (
            point.est_tpot_ms * scenario.accept_len / UNIT_MILLIS_PER_SECOND
        )
        cycle_s = (
            point.est_ttft_ms / UNIT_MILLIS_PER_SECOND
            + dec_time_s
            + scenario.think_time_s
        )
        assert rate_req_s * cycle_s == pytest.approx(float(point.concurrency), rel=1e-5)


def test_disagg_prefill_working_set_uses_isl_only() -> None:
    """Verify disagg prefill KV working set uses ISL only, excluding OSL."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    target_tp = 2
    target_dp = 2
    target_ep = 4
    target_pp = 2
    for turns in (1.0, 5.85):
        scenario = rf.TrafficScenario(
            name=f"prefill-isl-only-{turns}",
            isl=1024,
            osl=8192,
            prefix_hit_rate=0.9,
            accept_len=1.0,
            think_time_s=0.0,
            concurrencies=(64,),
            kv_working_set_turns=turns,
        )
        plan = rf.solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            chip,
            scenario,
            SolveOptions(
                mode="disagg",
                include_pairs=True,
                max_chips=8,
                topologies=(topo,),
            ),
        )
        assert plan.candidates
        clamped_target = [
            pt
            for pt in plan.candidates
            if pt.prefill_pool is not None
            and pt.prefill_pool.tp == target_tp
            and pt.prefill_pool.dp == target_dp
            and pt.prefill_pool.ep == target_ep
            and pt.prefill_pool.pp == target_pp
            and pt.prefill_pool.kv_split == 1
        ]
        assert clamped_target
        for pt in plan.candidates[:40]:
            assert pt.prefill_pool is not None
            expected_hit = _hand_prefill_effective_hit(
                bundle, chip, pt.prefill_pool, scenario
            )
            assert pt.effective_prefix_hit_rate == pytest.approx(expected_hit, abs=1e-6)
        target_pt = clamped_target[0]
        assert target_pt.prefill_pool is not None
        target_hit = _hand_prefill_effective_hit(
            bundle, chip, target_pt.prefill_pool, scenario
        )
        assert target_pt.effective_prefix_hit_rate == pytest.approx(
            target_hit, abs=1e-6
        )
        unclamped_at_one = [
            pt
            for pt in plan.candidates
            if pt.prefill_pool is not None
            and pt.prefill_pool.tp == target_tp
            and pt.prefill_pool.dp == target_dp
            and pt.prefill_pool.ep == target_ep
            and pt.prefill_pool.pp == target_pp
            and pt.prefill_pool.kv_split == _EXPECTED_TWO_INSTANCES
        ]
        assert unclamped_at_one
        unclamped_pt = unclamped_at_one[0]
        assert unclamped_pt.effective_prefix_hit_rate is not None
        if turns == 1.0:
            assert unclamped_pt.effective_prefix_hit_rate == pytest.approx(
                scenario.prefix_hit_rate, abs=1e-6
            )
        else:
            assert unclamped_pt.effective_prefix_hit_rate < scenario.prefix_hit_rate


def _chunk_step_floor(
    bundle: LockedBundle,
    parallel: rf.Parallel,
    topology: rf.SliceTopology,
    scenario: rf.TrafficScenario,
    hit_rate: float,
) -> rf.StepFloor:
    """Return the floor of one step that prefills the whole uncached prompt.

    Disagg prefill at PP 1 runs the uncached prompt as one step that attends
    over the cached prefix.

    Args:
        bundle: Locked fixture bundle.
        parallel: Prefill layout.
        topology: Slice topology.
        scenario: Scenario with prompt length.
        hit_rate: Prefix-cache hit rate.

    Returns:
        Floor of the single prefill step.
    """
    uncached_tokens = max(1, math.ceil((1.0 - hit_rate) * scenario.isl))
    n_chunks = 1
    chunk_tokens = uncached_tokens / n_chunks
    prior_tokens = (scenario.isl - uncached_tokens) + 0.5 * (
        uncached_tokens - chunk_tokens
    )
    span_tokens = prior_tokens + chunk_tokens
    return step_floor(
        bundle.geometry,
        rf.CHIPS["tpu7x"],
        parallel,
        StepShape(
            batch=0,
            rows_per_seq=0,
            context=0,
            state_writes=0,
            prefill_tokens=round(span_tokens),
            prefix_hit_rate=prior_tokens / span_tokens,
        ),
        FloorOptions(dtypes=bundle.dtypes, topology=topology),
    )


def test_prefill_pool_records_clamp_prefix_hit_per_concurrency() -> None:
    """Verify standalone prefill_pools clamp prefix hit rate and TTFT per c."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    hbm_reserve_gb = 40.0
    scenario = rf.TrafficScenario(
        name="prefill-pool-clamp",
        isl=8192,
        osl=1024,
        prefix_hit_rate=0.95,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(128,),
        kv_working_set_turns=1.0,
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=8,
            hbm_reserve_gb=hbm_reserve_gb,
            topologies=(topo,),
        ),
    )
    assert plan.prefill_pools
    pairs_1x = {
        _pool_identity(pt.prefill_pool): pt
        for pt in plan.candidates
        if pt.prefill_pool is not None and pt.prefill_pool.instances == 1
    }
    clamped_records = [
        rec
        for rec in plan.prefill_pools
        if rec.effective_prefix_hit_rate is not None
        and rec.effective_prefix_hit_rate < scenario.prefix_hit_rate
    ]
    assert clamped_records
    for rec in plan.prefill_pools:
        assert rec.kv_cache_capacity_tokens is not None
        assert rec.effective_prefix_hit_rate is not None
        pair_pt = pairs_1x.get(_pool_identity(rec.pool))
        assert pair_pt is not None
        assert rec.effective_prefix_hit_rate == pytest.approx(
            pair_pt.effective_prefix_hit_rate, abs=1e-6
        )
    sample = clamped_records[0]
    assert sample.effective_prefix_hit_rate is not None
    sample_par = pool_to_parallel(sample.pool, topo)
    assert sample.pool.pp == 1
    whole_clamped = _chunk_step_floor(
        bundle, sample_par, topo, scenario, sample.effective_prefix_hit_rate
    )
    assert sample.ttft_ms == pytest.approx(
        whole_clamped.serial_estimate_s * UNIT_MILLIS_PER_SECOND, rel=1e-6
    )
    assert sample.request_rate_per_instance == pytest.approx(
        float(max(1, sample.pool.dp)) / whole_clamped.serial_estimate_s, rel=1e-6
    )
    whole_unclamped = _chunk_step_floor(
        bundle, sample_par, topo, scenario, scenario.prefix_hit_rate
    )
    unclamped_floor_ms = whole_unclamped.hard_floor_s * UNIT_MILLIS_PER_SECOND
    assert sample.ttft_floor_ms is not None
    assert sample.ttft_floor_ms == pytest.approx(unclamped_floor_ms, rel=1e-6)
    assert sample.ttft_floor_ms <= sample.ttft_ms + 1e-9
    assert sample.ttft_ms > whole_unclamped.serial_estimate_s * UNIT_MILLIS_PER_SECOND


def test_open_budget_disagg_ratio_search_is_superset_of_budgeted() -> None:
    """Verify open-budget disagg pair search is a superset of budgeted search."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    max_instances = 10
    budget_instances = 6
    scenario = rf.build_example_scenario(
        "chat-8k1k", overrides=ScenarioOverrides(concurrencies=(64,))
    )
    open_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=None,
            max_instances=max_instances,
            topologies=(topo,),
        ),
    )
    budgeted_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=topo.num_chips * budget_instances,
            max_instances=max_instances,
            topologies=(topo,),
        ),
    )
    open_keys = {
        (
            _pool_identity(pt.prefill_pool),
            _pool_identity(pt.decode_pool),
            pt.concurrency,
        )
        for pt in open_plan.candidates
        if pt.prefill_pool is not None
    }
    budgeted_keys = {
        (
            _pool_identity(pt.prefill_pool),
            _pool_identity(pt.decode_pool),
            pt.concurrency,
        )
        for pt in budgeted_plan.candidates
        if pt.prefill_pool is not None
    }
    assert budgeted_keys
    assert budgeted_keys.issubset(open_keys)
    assert len(open_keys) > len(budgeted_keys)


def test_mixed_est_ttft_satisfies_closed_loop_littles_law() -> None:
    """Verify mixed and disagg TTFT estimates satisfy closed-loop Little's law."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    for think_time_s in (5.0, 0.0):
        for hbm_reserve_gb in (0.0, 35.0):
            scenario = rf.build_example_scenario(
                "chat-8k1k",
                overrides=ScenarioOverrides(
                    think_time_s=think_time_s, concurrencies=(128,)
                ),
            )
            mixed_plan = rf.solve_serving_plan(
                bundle.geometry,
                bundle.dtypes,
                chip,
                scenario,
                SolveOptions(
                    mode="mixed",
                    hbm_reserve_gb=hbm_reserve_gb,
                    topologies=(topo,),
                ),
            )
            assert mixed_plan.candidates
            _assert_closed_loop_littles_law(mixed_plan.candidates, scenario)
            disagg_plan = rf.solve_serving_plan(
                bundle.geometry,
                bundle.dtypes,
                chip,
                scenario,
                SolveOptions(
                    mode="disagg",
                    include_pairs=True,
                    max_chips=8,
                    hbm_reserve_gb=hbm_reserve_gb,
                    topologies=(topo,),
                ),
            )
            assert disagg_plan.candidates
            _assert_closed_loop_littles_law(disagg_plan.candidates, scenario)
    for osl in (1, 16, 1024):
        c1_disagg_scen = rf.TrafficScenario(
            name=f"disagg-c1-zero-think-osl-{osl}",
            isl=8192,
            osl=osl,
            prefix_hit_rate=0.0,
            accept_len=1.0,
            think_time_s=0.0,
            concurrencies=(1,),
            kv_working_set_turns=1.0,
        )
        c1_disagg_plan = rf.solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            chip,
            c1_disagg_scen,
            SolveOptions(
                mode="disagg",
                include_pairs=True,
                max_chips=8,
                topologies=(topo,),
            ),
        )
        assert c1_disagg_plan.candidates
        dec_steps = _decode_steps_per_req(osl, c1_disagg_scen.accept_len)
        for pt in c1_disagg_plan.candidates:
            dec_s = dec_steps * (
                pt.est_tpot_ms * c1_disagg_scen.accept_len / UNIT_MILLIS_PER_SECOND
            )
            cycle_s = pt.est_ttft_ms / UNIT_MILLIS_PER_SECOND + dec_s
            assert pt.request_rate_qps * cycle_s == pytest.approx(1.0, rel=1e-12)


def _assert_short_think_monotonic_dp(
    bundle: LockedBundle,
    chip: rf.ChipSpec,
    topo: rf.SliceTopology,
) -> None:
    """Verify short-OSL think-time mixed curves stay monotonic and bounded."""
    concurrencies = tuple(range(1, 17))
    base_scen = rf.TrafficScenario(
        name="mono-dp-short-zero-think",
        isl=4096,
        osl=16,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=concurrencies,
        kv_working_set_turns=1.0,
    )
    zero_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        base_scen,
        SolveOptions(mode="mixed", topologies=(topo,)),
    )
    think_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        dc_replace(base_scen, name="mono-dp-short-think-05s", think_time_s=0.5),
        SolveOptions(mode="mixed", topologies=(topo,)),
    )
    rate_tol = 1e-9
    for target in ((4, 2, 1), (2, 4, 8)):
        zero_by_c = {
            pt.concurrency: pt
            for pt in zero_plan.candidates
            if (pt.decode_pool.tp, pt.decode_pool.dp, pt.decode_pool.ep) == target
            and (pt.decode_pool.pp, pt.decode_pool.pcp, pt.decode_pool.kv_split)
            == (1, 1, 1)
        }
        think_by_c = {
            pt.concurrency: pt
            for pt in think_plan.candidates
            if (pt.decode_pool.tp, pt.decode_pool.dp, pt.decode_pool.ep) == target
            and (pt.decode_pool.pp, pt.decode_pool.pcp, pt.decode_pool.kv_split)
            == (1, 1, 1)
        }
        assert set(zero_by_c) == set(concurrencies)
        assert set(think_by_c) == set(concurrencies)
        for prev_c, next_c in pairwise(concurrencies):
            assert (
                think_by_c[next_c].request_rate_qps
                >= think_by_c[prev_c].request_rate_qps - rate_tol
            )
            assert (
                think_by_c[next_c].output_throughput_per_chip
                >= think_by_c[prev_c].output_throughput_per_chip - rate_tol
            )
        for conc in concurrencies:
            assert (
                think_by_c[conc].request_rate_qps
                <= zero_by_c[conc].request_rate_qps + rate_tol
            )


def test_mixed_request_rate_monotonic_across_dp_boundaries() -> None:
    """Verify mixed, think-time, and decode pool rates stay monotonic across DP."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    concurrencies = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13)
    target_tp = 2
    target_dp = 4
    target_ep = 8
    dp_step_a = 4
    dp_step_b = 5
    dp_step_c = 8
    dp_step_d = 9
    dp_step_e = 12
    dp_step_f = 13
    for osl in (1, 16):
        scenario = rf.TrafficScenario(
            name=f"mono-dp-{osl}",
            isl=4096,
            osl=osl,
            prefix_hit_rate=0.0,
            accept_len=1.0,
            think_time_s=0.0,
            concurrencies=concurrencies,
            kv_working_set_turns=1.0,
        )
        plan = rf.solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            chip,
            scenario,
            SolveOptions(mode="mixed", topologies=(topo,)),
        )
        by_c = {
            pt.concurrency: pt
            for pt in plan.candidates
            if pt.decode_pool.tp == target_tp
            and pt.decode_pool.dp == target_dp
            and pt.decode_pool.ep == target_ep
            and pt.decode_pool.pp == 1
            and pt.decode_pool.pcp == 1
            and pt.decode_pool.kv_split == 1
        }
        assert set(by_c) == set(concurrencies)
        for prev_c, next_c in pairwise(concurrencies):
            assert (
                by_c[next_c].request_rate_qps >= by_c[prev_c].request_rate_qps - 1e-12
            )
            assert (
                by_c[next_c].output_throughput_per_chip
                >= by_c[prev_c].output_throughput_per_chip - 1e-12
            )
        assert by_c[dp_step_b].request_rate_qps >= by_c[dp_step_a].request_rate_qps
        assert by_c[dp_step_d].request_rate_qps >= by_c[dp_step_c].request_rate_qps
        assert by_c[dp_step_f].request_rate_qps >= by_c[dp_step_e].request_rate_qps

    think_concurrencies = tuple(range(1, 41))
    think_scenario = rf.TrafficScenario(
        name="mono-dp-think-5s",
        isl=8192,
        osl=1024,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=5.0,
        concurrencies=think_concurrencies,
        kv_working_set_turns=1.0,
    )
    think_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        think_scenario,
        SolveOptions(mode="mixed", topologies=(topo,)),
    )
    think_by_c = {
        pt.concurrency: pt
        for pt in think_plan.candidates
        if pt.decode_pool.tp == target_tp
        and pt.decode_pool.dp == target_dp
        and pt.decode_pool.ep == target_ep
        and pt.decode_pool.pp == 1
        and pt.decode_pool.pcp == 1
        and pt.decode_pool.kv_split == 1
    }
    assert set(think_by_c) == set(think_concurrencies)
    for prev_c, next_c in pairwise(think_concurrencies):
        assert (
            think_by_c[next_c].request_rate_qps
            >= think_by_c[prev_c].request_rate_qps - 1e-12
        )
        assert (
            think_by_c[next_c].output_throughput_per_chip
            >= think_by_c[prev_c].output_throughput_per_chip - 1e-12
        )
    boundary_hi_a = 32
    boundary_hi_b = 33
    assert (
        think_by_c[dp_step_d].request_rate_qps >= think_by_c[dp_step_c].request_rate_qps
    )
    assert (
        think_by_c[boundary_hi_b].request_rate_qps
        >= think_by_c[boundary_hi_a].request_rate_qps
    )
    think_dec_steps = _decode_steps_per_req(
        think_scenario.osl, think_scenario.accept_len
    )
    for concurrency_val, pt in think_by_c.items():
        cycle_s = (
            pt.est_ttft_ms / UNIT_MILLIS_PER_SECOND
            + think_dec_steps * (pt.est_tpot_ms / UNIT_MILLIS_PER_SECOND)
            + think_scenario.think_time_s
        )
        assert pt.request_rate_qps * cycle_s == pytest.approx(
            float(concurrency_val), rel=1e-12
        )

    decode_concurrencies = tuple(range(1, 14))
    decode_scenario = rf.TrafficScenario(
        name="mono-dp-decode-pool",
        isl=4096,
        osl=16,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=decode_concurrencies,
        kv_working_set_turns=1.0,
    )
    decode_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        decode_scenario,
        SolveOptions(mode="disagg", topologies=(topo,)),
    )
    dec_by_c = {
        rec.concurrency: rec
        for rec in decode_plan.decode_pools
        if rec.pool.tp == target_tp
        and rec.pool.dp == target_dp
        and rec.pool.ep == target_ep
        and rec.pool.pp == 1
        and rec.pool.pcp == 1
        and rec.pool.kv_split == 1
    }
    assert set(dec_by_c) == set(decode_concurrencies)
    for prev_c, next_c in pairwise(decode_concurrencies):
        assert (
            dec_by_c[next_c].request_rate_per_instance
            >= dec_by_c[prev_c].request_rate_per_instance - 1e-12
        )
        assert (
            dec_by_c[next_c].output_throughput_per_chip
            >= dec_by_c[prev_c].output_throughput_per_chip - 1e-12
        )
    assert (
        dec_by_c[dp_step_b].request_rate_per_instance
        >= dec_by_c[dp_step_a].request_rate_per_instance
    )
    assert (
        dec_by_c[dp_step_d].request_rate_per_instance
        >= dec_by_c[dp_step_c].request_rate_per_instance
    )
    assert (
        dec_by_c[dp_step_f].request_rate_per_instance
        >= dec_by_c[dp_step_e].request_rate_per_instance
    )
    _assert_short_think_monotonic_dp(bundle, chip, topo)


_PP_CHUNK_SEARCH_STAGE_MULT: int = 2
_PP_CHUNK_SEARCH_MIN_MULT: int = 4


def _disagg_pp_chunk_ttft_ms(
    bundle: LockedBundle,
    pool_parallel: Parallel,
    topology: rf.SliceTopology,
    scenario: rf.TrafficScenario,
    eff_hit: float,
) -> float:
    """Compute #2507 disagg chunk-searched PP prefill TTFT (ms) from step_floor."""
    eff_isl = max(1, math.ceil((1.0 - eff_hit) * scenario.isl))
    pp = max(1, pool_parallel.pp)
    max_chunks = min(
        eff_isl,
        max(1 + pp * _PP_CHUNK_SEARCH_STAGE_MULT, pp * _PP_CHUNK_SEARCH_MIN_MULT),
    )
    opts = FloorOptions(
        dtypes=bundle.dtypes,
        collective_latency_s=SolveOptions().collective_latency_s,
        topology=topology,
    )
    best_s = math.inf
    for n_chunks in range(1, max_chunks + 1):
        chunk_tok = eff_isl / float(n_chunks)
        avg_prior = float(scenario.isl - eff_isl) + CAUSAL_MIDPOINT_HALF * (
            float(eff_isl) - chunk_tok
        )
        mix_span = avg_prior + chunk_tok
        shape = StepShape(
            batch=0,
            rows_per_seq=0,
            context=0,
            state_writes=0,
            prefill_tokens=round(mix_span),
            prefix_hit_rate=avg_prior / mix_span if mix_span > 0.0 else 0.0,
        )
        if pp > 1 and bundle.geometry.num_layers >= pp:
            floor = scale_pp_stage_floor(
                bundle.geometry,
                rf.CHIPS["tpu7x"],
                pool_parallel,
                (shape, opts),
                balanced_pp_partition(bundle.geometry.num_layers, pp),
            )
        else:
            floor = step_floor(
                bundle.geometry,
                rf.CHIPS["tpu7x"],
                pool_parallel,
                shape,
                opts,
            )
        best_s = min(best_s, float(n_chunks + pp - 1) * floor.serial_estimate_s)
    return best_s * UNIT_MILLIS_PER_SECOND


def test_disagg_clamped_pp_prefill_floor_matches_bound_ttft() -> None:
    """Verify clamped PP>1 prefill pool ttft_floor_ms omits pipeline bubble factor."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topology = rf.TOPOLOGIES["2x2x1"]
    scenario = rf.build_example_scenario(
        "agentic-64k",
        overrides=ScenarioOverrides(concurrencies=(256,)),
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        rf.SolveOptions(
            mode="disagg",
            include_pairs=False,
            max_chips=4,
            topologies=(topology,),
        ),
    )
    clamped_pp_records = [
        record
        for record in plan.prefill_pools
        if record.pool.pp > 1
        and bundle.geometry.num_layers % record.pool.pp == 0
        and record.effective_prefix_hit_rate is not None
        and record.effective_prefix_hit_rate < scenario.prefix_hit_rate
    ]
    assert clamped_pp_records
    for record in clamped_pp_records:
        assert record.effective_prefix_hit_rate is not None
        assert record.ttft_floor_ms is not None
        pool_parallel = pool_to_parallel(record.pool, topology)
        prefill_shape = StepShape(
            batch=0,
            rows_per_seq=0,
            context=0,
            state_writes=0,
            prefill_tokens=scenario.isl,
            prefix_hit_rate=scenario.prefix_hit_rate,
        )
        floor_opts = FloorOptions(dtypes=bundle.dtypes, topology=topology)
        uniform_part = (bundle.geometry.num_layers // record.pool.pp,) * record.pool.pp
        step_result = scale_pp_stage_floor(
            bundle.geometry,
            chip,
            pool_parallel,
            (prefill_shape, floor_opts),
            uniform_part,
        )
        assert record.ttft_floor_ms == pytest.approx(
            step_result.hard_floor_s * UNIT_MILLIS_PER_SECOND, rel=1e-6
        )
        expected_ttft_ms = _disagg_pp_chunk_ttft_ms(
            bundle,
            pool_parallel,
            topology,
            scenario,
            record.effective_prefix_hit_rate,
        )
        assert record.ttft_floor_ms < expected_ttft_ms
        assert record.ttft_ms == pytest.approx(expected_ttft_ms, rel=1e-6)


def test_solve_output_throughput_and_qps_headline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify output_throughput_per_slice, QPS fields, and CLI headline columns."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    scenario = rf.build_example_scenario(
        "chat-8k1k", overrides=ScenarioOverrides(concurrencies=(16,))
    )
    paired_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="auto",
            include_pairs=True,
            max_chips=8,
            topologies=(topo,),
        ),
    )
    assert paired_plan.candidates
    mixed_pts = [pt for pt in paired_plan.candidates if pt.mode == "mixed"]
    disagg_pts = [pt for pt in paired_plan.candidates if pt.mode == "disagg"]
    assert mixed_pts
    assert disagg_pts
    for pt in (*mixed_pts, *disagg_pts):
        assert pt.output_throughput_per_slice == pytest.approx(
            pt.request_rate_qps * float(scenario.osl), rel=1e-9
        )
        assert pt.output_throughput_per_chip == pytest.approx(
            pt.output_throughput_per_slice / float(pt.total_chips), rel=1e-9
        )
    starved_scen = rf.build_example_scenario(
        "chat-8k1k",
        overrides=ScenarioOverrides(isl=8192, osl=128, concurrencies=(64,)),
    )
    starved_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        starved_scen,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=8,
            topologies=(topo,),
        ),
    )
    starved_dec_steps = _decode_steps_per_req(starved_scen.osl, starved_scen.accept_len)
    starved_pts = [
        pt
        for pt in starved_plan.candidates
        if pt.mode == "disagg"
        and pt.decode_pool.resident_batch_cap is not None
        and math.ceil(
            pt.request_rate_qps
            * starved_dec_steps
            * (pt.est_tpot_ms * starved_scen.accept_len / UNIT_MILLIS_PER_SECOND)
            / float(max(1, pt.decode_pool.instances * pt.decode_pool.dp))
        )
        < pt.decode_pool.resident_batch_cap
    ]
    assert starved_pts
    for pt in starved_pts:
        assert pt.output_throughput_per_slice == pytest.approx(
            pt.request_rate_qps * float(starved_scen.osl), rel=1e-9
        )
        assert pt.output_throughput_per_chip == pytest.approx(
            pt.output_throughput_per_slice / float(pt.total_chips), rel=1e-9
        )
    _assert_closed_loop_littles_law(tuple(starved_pts), starved_scen)
    for rec in (*paired_plan.prefill_pools, *paired_plan.decode_pools):
        assert rec.output_throughput_per_slice == pytest.approx(
            rec.request_rate_per_instance * float(scenario.osl), rel=1e-9
        )
        assert rec.output_throughput_per_chip == pytest.approx(
            rec.output_throughput_per_slice / float(rec.pool.chips_per_instance),
            rel=1e-9,
        )

    cfg_path = tmp_path / "qwen.json"
    cfg_path.write_text(
        json.dumps(load_locked_config("qwen3_5_397b_fp8.json")), encoding="utf-8"
    )
    rc_pairs = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "auto",
            "--pairs",
            "--max-chips",
            "8",
            "--concurrency",
            "16",
            "--top-k",
            "2",
        ]
    )
    assert rc_pairs == 0
    out_pairs = capsys.readouterr().out
    assert "out_tok_chip" in out_pairs
    assert "out_tok_slice" in out_pairs
    assert "est_qps" in out_pairs
    assert "tok_tput_chip" not in out_pairs

    rc_pools = cli.main(
        [
            "solve",
            "--config",
            str(cfg_path),
            "--example-scenario",
            "chat-8k1k",
            "--mode",
            "disagg",
            "--max-chips",
            "8",
            "--concurrency",
            "16",
            "--top-k",
            "2",
        ]
    )
    assert rc_pools == 0
    out_pools = capsys.readouterr().out
    assert "out_tok_chip" in out_pools
    assert "out_tok_slice" in out_pools
    assert "qps_inst" in out_pools
    assert "tok_tput_chip" not in out_pools


def test_mixed_think_time_clamped_hit_rate_avoids_queue_ttft_spike() -> None:
    """Verify mixed think-time uses clamped hit rate without fake queue spikes."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    tpu_chip = rf.CHIPS["tpu7x"]
    scenario = rf.build_example_scenario(
        "coding-agent",
        overrides=ScenarioOverrides(think_time_s=60.0, concurrencies=(128,)),
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        tpu_chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=4),
    )
    assert plan.candidates
    target_tp = 8
    target_ep = 2
    target_kv_split = 8
    target_candidates = [
        candidate
        for candidate in plan.candidates
        if candidate.decode_pool.tp == target_tp
        and candidate.decode_pool.ep == target_ep
        and candidate.decode_pool.kv_split == target_kv_split
        and candidate.decode_pool.residual == "replicated"
    ]
    assert target_candidates
    max_non_spiked_ttft_ms = 5000.0
    for candidate in target_candidates:
        assert candidate.est_ttft_ms < max_non_spiked_ttft_ms
    _assert_closed_loop_littles_law(plan.candidates, scenario)


def test_disagg_think_time_clamped_hit_rate_avoids_queue_ttft_spike() -> None:
    """Verify disagg think-time loop converges monotonically with clamped KV hit."""
    tpu_chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    qwen_bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    mono_scenario = rf.TrafficScenario(
        name="disagg-think-mono",
        isl=8192,
        osl=1024,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=10.0,
        concurrencies=(1, 2, 4, 8, 12, 16),
        kv_working_set_turns=1.0,
    )
    mono_plan = rf.solve_serving_plan(
        qwen_bundle.geometry,
        qwen_bundle.dtypes,
        tpu_chip,
        mono_scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=topo.num_chips * 2,
            topologies=(topo,),
        ),
    )
    assert mono_plan.candidates
    _assert_closed_loop_littles_law(mono_plan.candidates, mono_scenario)
    by_pair: dict[tuple[object, ...], dict[int, float]] = {}
    for candidate in mono_plan.candidates:
        if candidate.prefill_pool is None:
            continue
        key = (
            _pool_identity(candidate.prefill_pool),
            _pool_identity(candidate.decode_pool),
        )
        by_pair.setdefault(key, {})[candidate.concurrency] = candidate.request_rate_qps
    assert by_pair
    mono_rel_tol = 1e-6
    for rates_by_c in by_pair.values():
        ordered_c = sorted(rates_by_c)
        for prev_c, next_c in pairwise(ordered_c):
            assert rates_by_c[next_c] >= rates_by_c[prev_c] * (1.0 - mono_rel_tol)

    glm_bundle = load_locked_bundle("glm_5_2_fp8.json")
    clamped_scenario = rf.build_example_scenario(
        "coding-agent",
        overrides=ScenarioOverrides(think_time_s=60.0, concurrencies=(128,)),
    )
    clamped_plan = rf.solve_serving_plan(
        glm_bundle.geometry,
        glm_bundle.dtypes,
        tpu_chip,
        clamped_scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=topo.num_chips * 2,
            topologies=(topo,),
        ),
    )
    assert clamped_plan.candidates
    _assert_closed_loop_littles_law(clamped_plan.candidates, clamped_scenario)
    target_prefill_ep = 8
    target_decode_tp = 8
    target_decode_ep = 2
    target_decode_kv_split = 8
    target_pairs = [
        candidate
        for candidate in clamped_plan.candidates
        if candidate.prefill_pool is not None
        and candidate.prefill_pool.ep == target_prefill_ep
        and candidate.decode_pool.tp == target_decode_tp
        and candidate.decode_pool.ep == target_decode_ep
        and candidate.decode_pool.kv_split == target_decode_kv_split
    ]
    assert target_pairs
    max_non_spiked_ttft_ms = 1000.0
    for candidate in target_pairs:
        assert candidate.est_ttft_ms < max_non_spiked_ttft_ms


def test_mixed_c1_excludes_own_chunks_from_decode_and_tpot() -> None:
    """Verify c=1 mixed decode excludes the request's own prefill chunks."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    tpu_chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    chunked_scenario = rf.TrafficScenario(
        name="mixed-c1-32k128",
        isl=32768,
        osl=128,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
        prefill_chunk=2048,
    )
    chunked_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        tpu_chip,
        chunked_scenario,
        SolveOptions(mode="mixed", topologies=(topo,)),
    )
    target_tp = 8
    target_ep = 8
    tp8_candidates = [
        candidate
        for candidate in chunked_plan.candidates
        if candidate.decode_pool.tp == target_tp
        and candidate.decode_pool.ep == target_ep
        and candidate.decode_pool.dp == 1
        and candidate.decode_pool.pp == 1
    ]
    assert tp8_candidates
    dec_steps = _decode_steps_per_req(chunked_scenario.osl, chunked_scenario.accept_len)
    min_expected_chunked_qps = 1.35
    max_pure_decode_tpot_ms = 2.0
    sp_candidates = [
        candidate
        for candidate in tp8_candidates
        if candidate.decode_pool.residual == "sp"
    ]
    assert sp_candidates
    for candidate in tp8_candidates:
        assert candidate.p_mixed == 0.0
        assert candidate.est_tpot_ms < max_pure_decode_tpot_ms
        if candidate.decode_pool.residual == "sp":
            assert candidate.request_rate_qps > min_expected_chunked_qps
        cycle_s = (
            candidate.est_ttft_ms / UNIT_MILLIS_PER_SECOND
            + dec_steps * candidate.est_tpot_ms / UNIT_MILLIS_PER_SECOND
        )
        assert candidate.request_rate_qps * cycle_s == pytest.approx(1.0, rel=1e-9)

    unchunked_scenario = dc_replace(chunked_scenario, prefill_chunk=32768)
    unchunked_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        tpu_chip,
        unchunked_scenario,
        SolveOptions(mode="mixed", topologies=(topo,)),
    )
    unchunked_tp8 = [
        candidate
        for candidate in unchunked_plan.candidates
        if candidate.decode_pool.tp == target_tp
        and candidate.decode_pool.ep == target_ep
        and candidate.decode_pool.dp == 1
        and candidate.decode_pool.pp == 1
    ]
    assert unchunked_tp8
    min_expected_unchunked_qps = 1.75
    assert max(c.request_rate_qps for c in unchunked_tp8) > min_expected_unchunked_qps


def test_mixed_pp_tail_overflow_stays_monotonic_in_concurrency() -> None:
    """Verify mixed request rate stays monotonic across c=1..12 for PP=1 and PP=4."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    tpu_chip = rf.CHIPS["tpu7x"]
    concurrencies = tuple(range(1, 13))
    cases = (
        (
            rf.TOPOLOGIES["2x2x1"],
            rf.TrafficScenario(
                name="mono-pp1-32k128",
                isl=32768,
                osl=128,
                prefix_hit_rate=0.0,
                accept_len=1.0,
                think_time_s=0.0,
                concurrencies=concurrencies,
                kv_working_set_turns=1.0,
            ),
        ),
        (
            rf.TOPOLOGIES["2x2x2"],
            rf.TrafficScenario(
                name="mono-pp4-4k16",
                isl=4096,
                osl=16,
                prefix_hit_rate=0.0,
                accept_len=1.0,
                think_time_s=0.0,
                concurrencies=concurrencies,
                kv_working_set_turns=1.0,
            ),
        ),
    )
    mono_rel_tol = 1e-6
    for topo, scenario in cases:
        plan = rf.solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            tpu_chip,
            scenario,
            SolveOptions(mode="mixed", topologies=(topo,)),
        )
        by_layout: dict[tuple[object, ...], dict[int, float]] = {}
        for candidate in plan.candidates:
            key = _pool_identity(candidate.decode_pool)
            by_layout.setdefault(key, {})[candidate.concurrency] = (
                candidate.request_rate_qps
            )
        assert by_layout
        for rates_by_c in by_layout.values():
            ordered_c = sorted(rates_by_c)
            for prev_c, next_c in pairwise(ordered_c):
                assert rates_by_c[next_c] >= rates_by_c[prev_c] * (1.0 - mono_rel_tol)


def test_disagg_pair_uses_dp_buckets_and_matches_decode_pool_parity() -> None:
    """Verify disagg pairs split DP replicas into buckets and stay monotonic."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    tpu_chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    concurrencies = tuple(range(1, 9))
    scenario = rf.build_example_scenario(
        "chat-8k1k", overrides=ScenarioOverrides(concurrencies=concurrencies)
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        tpu_chip,
        scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=topo.num_chips * 2,
            topologies=(topo,),
        ),
    )
    target_conc = 5
    target_tp = 2
    target_dp = 4
    target_ep = 8
    decode_pool_c5 = next(
        record
        for record in plan.decode_pools
        if record.concurrency == target_conc
        and record.pool.tp == target_tp
        and record.pool.dp == target_dp
        and record.pool.ep == target_ep
    )
    assert decode_pool_c5.tpot_ms is not None

    pairs_dp4_c5 = [
        candidate
        for candidate in plan.candidates
        if candidate.concurrency == target_conc
        and candidate.prefill_pool is not None
        and candidate.prefill_pool.instances == 1
        and candidate.decode_pool.instances == 1
        and candidate.decode_pool.tp == target_tp
        and candidate.decode_pool.dp == target_dp
        and candidate.decode_pool.ep == target_ep
    ]
    assert pairs_dp4_c5
    assert any(
        candidate.est_tpot_ms == pytest.approx(decode_pool_c5.tpot_ms, rel=1e-4)
        for candidate in pairs_dp4_c5
    )

    by_pair: dict[tuple[object, ...], dict[int, float]] = {}
    for candidate in plan.candidates:
        if candidate.prefill_pool is None:
            continue
        key = (
            _pool_identity(candidate.prefill_pool),
            _pool_identity(candidate.decode_pool),
        )
        by_pair.setdefault(key, {})[candidate.concurrency] = candidate.request_rate_qps
    assert by_pair
    mono_rel_tol = 1e-6
    for rates_by_c in by_pair.values():
        ordered_c = sorted(rates_by_c)
        for prev_c, next_c in pairwise(ordered_c):
            assert rates_by_c[next_c] >= rates_by_c[prev_c] * (1.0 - mono_rel_tol)


def test_pool_pareto_excludes_slo_violating_records() -> None:
    """Verify pool Pareto frontier excludes records that fail scenario SLOs."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    base_scenario = rf.build_example_scenario(
        "chat-8k1k",
        overrides=ScenarioOverrides(concurrencies=(16,)),
    )
    baseline_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        base_scenario,
        SolveOptions(mode="disagg", include_pairs=False, topologies=(topo,)),
    )
    assert baseline_plan.decode_pools
    assert baseline_plan.prefill_pools
    tpot_values = sorted(
        rec.tpot_ms for rec in baseline_plan.decode_pools if rec.tpot_ms is not None
    )
    ttft_values = sorted(
        rec.ttft_ms for rec in baseline_plan.prefill_pools if rec.ttft_ms is not None
    )
    min_pool_count = 2
    assert len(tpot_values) >= min_pool_count
    assert len(ttft_values) >= min_pool_count
    tight_scenario = rf.build_example_scenario(
        "chat-8k1k",
        overrides=ScenarioOverrides(
            concurrencies=(16,),
            tpot_slo_ms=tpot_values[0] * 0.5,
            ttft_slo_ms=ttft_values[0] * 0.5,
        ),
    )
    tight_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        tight_scenario,
        SolveOptions(mode="disagg", include_pairs=False, topologies=(topo,)),
    )
    assert tight_plan.decode_pools
    assert tight_plan.prefill_pools
    assert all(not rec.slo_met for rec in tight_plan.decode_pools)
    assert all(not rec.is_pareto for rec in tight_plan.decode_pools)
    assert all(not rec.slo_met for rec in tight_plan.prefill_pools)
    assert all(not rec.is_pareto for rec in tight_plan.prefill_pools)

    mixed_scenario = rf.build_example_scenario(
        "chat-8k1k",
        overrides=ScenarioOverrides(
            concurrencies=(16,),
            tpot_slo_ms=0.5 * (tpot_values[0] + tpot_values[-1]),
            ttft_slo_ms=0.5 * (ttft_values[0] + ttft_values[-1]),
        ),
    )
    mixed_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        mixed_scenario,
        SolveOptions(mode="disagg", include_pairs=False, topologies=(topo,)),
    )
    for pool_records in (mixed_plan.decode_pools, mixed_plan.prefill_pools):
        assert pool_records
        assert any(rec.slo_met for rec in pool_records)
        assert any(not rec.slo_met for rec in pool_records)
        assert all(not rec.is_pareto for rec in pool_records if not rec.slo_met)
        assert any(rec.is_pareto for rec in pool_records if rec.slo_met)


def test_prefill_only_osl_one_ignores_tpot_slo() -> None:
    """Verify OSL=1 workloads ignore tpot_slo_ms in verdicts and warnings."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    scenario = rf.TrafficScenario(
        name="prefill-only-osl1",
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
    mixed_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", topologies=(topo,)),
    )
    assert mixed_plan.candidates
    assert any(pt.slo_met for pt in mixed_plan.candidates)
    assert not any("tpot_slo_ms" in w for w in mixed_plan.warnings)

    disagg_plan = rf.solve_serving_plan(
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
    assert disagg_plan.prefill_pools
    assert not disagg_plan.decode_pools
    assert disagg_plan.candidates
    assert any(pt.slo_met for pt in disagg_plan.candidates)
    assert not any("tpot_slo_ms" in w for w in disagg_plan.warnings)


def test_traffic_scenario_rejects_duplicate_concurrencies() -> None:
    """Verify TrafficScenario rejects duplicate concurrency entries."""
    with pytest.raises(ValueError, match="duplicate"):
        rf.TrafficScenario(
            name="dup-conc",
            isl=1024,
            osl=128,
            prefix_hit_rate=0.0,
            accept_len=1.0,
            think_time_s=0.0,
            concurrencies=(8, 16, 8),
            kv_working_set_turns=1.0,
        )


def test_pool_physical_batch_cap_matches_standalone_bound_apis() -> None:
    """PoolMeshPlan exposes full physical_batch_cap while keeping clamped residency."""
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]

    qwen_bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    open_loop_c1 = rf.TrafficScenario(
        name="open-loop-c1",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=None,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
    )
    mixed_c1 = rf.solve_serving_plan(
        qwen_bundle.geometry,
        qwen_bundle.dtypes,
        chip,
        open_loop_c1,
        SolveOptions(mode="mixed", topologies=(topo,)),
    )
    open_loop_tp = 8
    closed_loop_conc = 64
    mixed_pt = next(
        pt
        for pt in mixed_c1.candidates
        if pt.decode_pool.tp == open_loop_tp and pt.decode_pool.dp == 1
    )
    assert mixed_pt.decode_pool.resident_batch_cap == 1
    mixed_phys_cap = mixed_pt.decode_pool.physical_batch_cap
    assert mixed_phys_cap is not None
    assert mixed_phys_cap > mixed_pt.decode_pool.resident_batch_cap
    mixed_par = pool_to_parallel(mixed_pt.decode_pool)
    assert rf.bound_tpot_ms(
        qwen_bundle.geometry,
        qwen_bundle.dtypes,
        chip,
        open_loop_c1,
        decode_par=mixed_par,
        decode_topo=topo,
        replica_batch_cap=mixed_phys_cap,
        concurrency=1,
    ) == pytest.approx(mixed_pt.bound_tpot_ms, rel=1e-9)
    assert rf.request_rate_bound(
        qwen_bundle.geometry,
        qwen_bundle.dtypes,
        chip,
        open_loop_c1,
        decode_par=mixed_par,
        decode_topo=topo,
        replica_batch_cap=mixed_phys_cap,
        concurrency=1,
    ) == pytest.approx(mixed_pt.floor_request_rate_qps, rel=1e-9)

    glm_bundle = load_locked_bundle("glm_5_2_fp8.json")
    closed_c64 = rf.TrafficScenario(
        name="closed-loop-c64",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(64,),
        kv_working_set_turns=1.0,
        ttft_slo_ms=5000.0,
        tpot_slo_ms=50.0,
    )
    disagg_c64 = rf.solve_serving_plan(
        glm_bundle.geometry,
        glm_bundle.dtypes,
        chip,
        closed_c64,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=topo.num_chips * 2,
            topologies=(topo,),
        ),
    )
    disagg_pt = next(
        pt
        for pt in disagg_c64.candidates
        if pt.prefill_pool is not None
        and pt.prefill_pool.pp > 1
        and pt.decode_pool.pp > 1
        and pt.decode_pool.resident_batch_cap is not None
        and pt.decode_pool.resident_batch_cap <= closed_loop_conc
    )
    assert disagg_pt.prefill_pool is not None
    dec_pool = disagg_pt.decode_pool
    dec_phys_cap = dec_pool.physical_batch_cap
    assert dec_phys_cap is not None
    assert dec_phys_cap >= (dec_pool.resident_batch_cap or 0)
    expected_res = min(
        dec_phys_cap,
        math.ceil(64 / max(1, dec_pool.instances * dec_pool.dp)),
    )
    assert dec_pool.resident_batch_cap == expected_res
    assert rf.bound_tpot_ms(
        glm_bundle.geometry,
        glm_bundle.dtypes,
        chip,
        closed_c64,
        prefill_par=pool_to_parallel(disagg_pt.prefill_pool),
        prefill_topo=topo,
        decode_par=pool_to_parallel(dec_pool),
        decode_topo=topo,
        prefill_instances=disagg_pt.prefill_pool.instances,
        decode_instances=dec_pool.instances,
        replica_batch_cap=dec_phys_cap,
        concurrency=64,
    ) == pytest.approx(disagg_pt.bound_tpot_ms, rel=1e-9)
    assert rf.request_rate_bound(
        glm_bundle.geometry,
        glm_bundle.dtypes,
        chip,
        closed_c64,
        prefill_par=pool_to_parallel(disagg_pt.prefill_pool),
        prefill_topo=topo,
        decode_par=pool_to_parallel(dec_pool),
        decode_topo=topo,
        prefill_instances=disagg_pt.prefill_pool.instances,
        decode_instances=dec_pool.instances,
        replica_batch_cap=dec_phys_cap,
        concurrency=64,
    ) == pytest.approx(disagg_pt.floor_request_rate_qps, rel=1e-9)
    dec_rec = next(
        rec
        for rec in disagg_c64.decode_pools
        if rec.pool.physical_batch_cap is not None
        and rec.pool.resident_batch_cap is not None
        and rec.pool.resident_batch_cap < rec.pool.physical_batch_cap
    )
    rec_phys_cap = dec_rec.pool.physical_batch_cap
    assert rec_phys_cap is not None
    assert rec_phys_cap >= (dec_rec.pool.resident_batch_cap or 0)


_PP_STAGE_TWO: int = 2
_PP_STAGE_FOUR: int = 4
_MICROBATCH_CASES: tuple[int, ...] = (1, 2, 3, 4, 5, 7, 8)
_BOUND_PARITY_REL_TOL: float = 1e-9
_TEST_CHIPS_EIGHT: int = 8
_TEST_CONC_EIGHT: int = 8
_TEST_CONC_SIXTEEN: int = 16
_TEST_ISL_FOUR_K: int = 4096
_TEST_OSL_TWO_FIVE_SIX: int = 256
_ILLEGAL_TP_ODD: int = 3
_ILLEGAL_KV_SPLIT: int = 4
_ILLEGAL_EP: int = 3


def _assert_invalid_layout_rejected(
    bundle: LockedBundle,
    chip: rf.ChipSpec,
    topo: rf.SliceTopology,
    scenario: rf.TrafficScenario,
    bad_spec: tuple[Parallel, Parallel, str],
) -> None:
    """Assert every public physical bound API rejects an illegal parallel layout."""
    bad, legal_pp1, match_pat = bad_spec
    for ttft_fn in (rf.bound_ttft_ms, rf.envelope_ttft_ms):
        with pytest.raises(ValueError, match=match_pat):
            ttft_fn(
                bundle.geometry,
                bundle.dtypes,
                chip,
                scenario,
                prefill_par=bad,
                prefill_topo=topo,
            )
    for dec_fn in (
        rf.bound_tpot_ms,
        rf.envelope_tpot_ms,
        rf.pool_capacity_bound,
        rf.request_rate_bound,
        rf.floor_request_rate_qps,
        rf.floor_output_throughput_per_chip,
        rf.floor_output_throughput_per_slice,
        rf.floor_throughput_per_chip,
    ):
        with pytest.raises(ValueError, match=match_pat):
            dec_fn(
                bundle.geometry,
                bundle.dtypes,
                chip,
                scenario,
                decode_par=bad,
                decode_topo=topo,
                replica_batch_cap=_TEST_CONC_EIGHT,
                concurrency=_TEST_CONC_EIGHT,
            )
    with pytest.raises(ValueError, match=match_pat):
        rf.request_rate_bound(
            bundle.geometry,
            bundle.dtypes,
            chip,
            scenario,
            prefill_par=bad,
            prefill_topo=topo,
            decode_par=legal_pp1,
            decode_topo=topo,
            replica_batch_cap=_TEST_CONC_EIGHT,
            concurrency=_TEST_CONC_EIGHT,
        )


def test_bound_apis_reject_illegal_layouts() -> None:
    """Public physical bound APIs reject sp+PP>1 and invalid parallel axes."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    scenario = make_scenario(
        "illegal-bounds",
        isl=_TEST_ISL_FOUR_K,
        osl=_TEST_OSL_TWO_FIVE_SIX,
        concurrencies=(_TEST_CONC_EIGHT,),
    )
    legal = Parallel(
        tp=4,
        dp=1,
        ep=2,
        pp=_PP_STAGE_TWO,
        pcp=1,
        kv_split=2,
        moe="ep",
        ranks_per_chip=topo.cores_per_chip,
    )
    legal_pp1 = dc_replace(legal, pp=1)
    illegal_variants = (
        (dc_replace(legal, residual="sp"), r"residual='sp'"),
        (dc_replace(legal, tp=1, ep=1, pp=1, kv_split=1, residual="sp"), r"sp"),
        (dc_replace(legal, pp=1, ep=1, moe="tp_slice", residual="sp"), r"sp"),
        (dc_replace(legal, tp=_ILLEGAL_TP_ODD, ep=1, pp=1, kv_split=1), r"TP3"),
        (dc_replace(legal, tp=4, pp=1, kv_split=_ILLEGAL_KV_SPLIT), r"DCP4"),
        (dc_replace(legal, pp=bundle.geometry.num_layers + 1), r"layers"),
        (dc_replace(legal, pp=1, ep=_ILLEGAL_EP), r"EP3"),
    )
    for bad, match_pat in illegal_variants:
        _assert_invalid_layout_rejected(
            bundle, chip, topo, scenario, (bad, legal_pp1, match_pat)
        )


def test_pp_bound_decode_cycle_uses_pp_microbatch_plan() -> None:
    """Verify PP bound decode and unpadded buckets use pp_microbatch_plan splits."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    scenario = make_scenario(
        "pp-mb-plan",
        isl=_TEST_ISL_FOUR_K,
        osl=_TEST_OSL_TWO_FIVE_SIX,
        concurrencies=(_TEST_CONC_SIXTEEN,),
    )
    for pp in (_PP_STAGE_TWO, _PP_STAGE_FOUR):
        dec_par = Parallel(
            tp=max(1, topo.num_cores // pp),
            dp=1,
            ep=max(1, topo.num_cores // pp),
            pp=pp,
            moe="ep",
            ranks_per_chip=topo.cores_per_chip,
        )
        bound_in, _ = _build_bound_decode_input(
            bundle.geometry,
            bundle.dtypes,
            chip,
            scenario,
            {"decode_par": dec_par, "decode_topo": topo},
        )
        bound_pp1 = dc_replace(bound_in, decode_par=dc_replace(dec_par, pp=1))
        for batch in _MICROBATCH_CASES:
            floor_mb = pp_microbatch_plan(batch, pp)[0][0]
            sf_mb = _eval_pp_bound_decode_cycle(bound_pp1, floor_mb)
            sf_full = (
                sf_mb
                if floor_mb == batch
                else _eval_pp_bound_decode_cycle(bound_pp1, batch)
            )
            cycle = _eval_pp_bound_decode_cycle(bound_in, batch)
            expected_hard = max(sf_mb.hard_floor_s, sf_full.hard_floor_s / float(pp))
            assert cycle.hard_floor_s == pytest.approx(
                expected_hard, rel=_BOUND_PARITY_REL_TOL
            )
            b_hbm, b_mm, b_vec, _, _ = _eval_unpadded_decode_buckets_with_pcie(
                bound_in, batch
            )
            f_hbm, f_mm, f_vec, _, _ = _eval_unpadded_decode_buckets_with_pcie(
                bound_pp1, floor_mb
            )
            full_hbm, full_mm, full_vec, _, _ = _eval_unpadded_decode_buckets_with_pcie(
                bound_pp1, batch
            )
            assert b_hbm == pytest.approx(
                max(f_hbm, full_hbm / float(pp)), rel=_BOUND_PARITY_REL_TOL
            )
            assert b_mm == pytest.approx(
                max(f_mm, full_mm / float(pp)), rel=_BOUND_PARITY_REL_TOL
            )
            assert b_vec == pytest.approx(
                max(f_vec, full_vec / float(pp)), rel=_BOUND_PARITY_REL_TOL
            )


def _assert_candidate_bound_parity(
    bundle: LockedBundle,
    chip: rf.ChipSpec,
    scenario: rf.TrafficScenario,
    plan: rf.ServingPlan,
    pt: rf.ParetoPoint,
) -> None:
    """Assert candidate latency/throughput bounds match public APIs identically."""
    dec_topo = rf.TOPOLOGIES[pt.decode_pool.topology]
    dec_par = pool_to_parallel(pt.decode_pool, dec_topo)
    is_disagg = pt.prefill_pool is not None
    pref_topo = (
        rf.TOPOLOGIES[pt.prefill_pool.topology]
        if pt.prefill_pool is not None
        else dec_topo
    )
    pref_par = (
        pool_to_parallel(pt.prefill_pool, pref_topo)
        if pt.prefill_pool is not None
        else dec_par
    )
    pref_inst = pt.prefill_pool.instances if pt.prefill_pool is not None else 1
    dec_inst = pt.decode_pool.instances
    rep_cap = pt.decode_pool.physical_batch_cap or 1

    opt_dec_topo = dec_topo if is_disagg else None
    assert rf.bound_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        prefill_par=pref_par,
        prefill_topo=pref_topo,
        decode_topo=opt_dec_topo,
        spec_k=plan.spec_k,
        activation_model=plan.activation_model,
    ) == pytest.approx(pt.bound_ttft_ms, rel=_BOUND_PARITY_REL_TOL)
    assert rf.envelope_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        prefill_par=pref_par,
        prefill_topo=pref_topo,
        decode_topo=opt_dec_topo,
        spec_k=plan.spec_k,
        activation_model=plan.activation_model,
    ) == pytest.approx(pt.envelope_ttft_ms, rel=_BOUND_PARITY_REL_TOL)
    opt_pref_par = pref_par if is_disagg else None
    opt_pref_topo = pref_topo if is_disagg else None
    assert rf.bound_tpot_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        decode_par=dec_par,
        decode_topo=dec_topo,
        prefill_par=opt_pref_par,
        prefill_topo=opt_pref_topo,
        prefill_instances=pref_inst,
        decode_instances=dec_inst,
        replica_batch_cap=rep_cap,
        concurrency=pt.concurrency,
        total_chips=pt.total_chips,
        spec_k=plan.spec_k,
        activation_model=plan.activation_model,
    ) == pytest.approx(pt.bound_tpot_ms, rel=_BOUND_PARITY_REL_TOL)
    assert rf.envelope_tpot_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        decode_par=dec_par,
        decode_topo=dec_topo,
        prefill_par=opt_pref_par,
        prefill_topo=opt_pref_topo,
        prefill_instances=pref_inst,
        decode_instances=dec_inst,
        replica_batch_cap=rep_cap,
        concurrency=pt.concurrency,
        total_chips=pt.total_chips,
        spec_k=plan.spec_k,
        activation_model=plan.activation_model,
    ) == pytest.approx(pt.envelope_tpot_ms, rel=_BOUND_PARITY_REL_TOL)
    assert rf.floor_request_rate_qps(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        decode_par=dec_par,
        decode_topo=dec_topo,
        prefill_par=opt_pref_par,
        prefill_topo=opt_pref_topo,
        prefill_instances=pref_inst,
        decode_instances=dec_inst,
        replica_batch_cap=rep_cap,
        concurrency=pt.concurrency,
        total_chips=pt.total_chips,
        spec_k=plan.spec_k,
        activation_model=plan.activation_model,
    ) == pytest.approx(pt.floor_request_rate_qps, rel=_BOUND_PARITY_REL_TOL)
    assert rf.floor_output_throughput_per_chip(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        decode_par=dec_par,
        decode_topo=dec_topo,
        prefill_par=opt_pref_par,
        prefill_topo=opt_pref_topo,
        prefill_instances=pref_inst,
        decode_instances=dec_inst,
        replica_batch_cap=rep_cap,
        concurrency=pt.concurrency,
        total_chips=pt.total_chips,
        spec_k=plan.spec_k,
        activation_model=plan.activation_model,
    ) == pytest.approx(pt.floor_output_throughput_per_chip, rel=_BOUND_PARITY_REL_TOL)


@pytest.mark.parametrize(
    "fixture_name",
    ["qwen3_5_397b_fp8.json", "glm_5_2_fp8.json"],
)
def test_bound_apis_match_candidate_bounds_exactly(fixture_name: str) -> None:
    """Candidate bounds/floors match standalone APIs without residual cross-merging."""
    bundle = load_locked_bundle(fixture_name)
    chip = rf.CHIPS["tpu7x"]
    scenario = make_scenario(
        "parity-check",
        isl=_TEST_ISL_FOUR_K,
        osl=_TEST_OSL_TWO_FIVE_SIX,
        concurrencies=(_TEST_CONC_EIGHT,),
    )
    for mode, include_pairs in (("mixed", False), ("disagg", True)):
        plan = rf.solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            chip,
            scenario,
            SolveOptions(
                mode=mode,
                include_pairs=include_pairs,
                max_chips=_TEST_CHIPS_EIGHT,
            ),
        )
        assert plan.candidates
        stride = max(1, len(plan.candidates) // _TEST_CONC_SIXTEEN)
        for pt in plan.candidates[::stride]:
            _assert_candidate_bound_parity(bundle, chip, scenario, plan, pt)


def test_residual_pruning_preserves_looser_bounds_and_calibration_invariance() -> None:
    """Check residual pruning never drops looser bounds or shifts under latency."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = rf.build_example_scenario(
        "coding-agent",
        overrides=rf.ScenarioOverrides(
            concurrencies=(16,), ttft_slo_ms=2000.0, tpot_slo_ms=10.0
        ),
    )
    plan_zero = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        rf.SolveOptions(mode="mixed", max_chips=4, collective_latency_s=0.0),
    )
    plan_lat = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        rf.SolveOptions(mode="mixed", max_chips=4, collective_latency_s=500e-6),
    )

    def _base_key(pt: rf.ParetoPoint) -> tuple[object, ...]:
        """Group variants by base non-residual layout axes."""
        d = pt.decode_pool
        return (d.topology, d.tp, d.dp, d.ep, d.pp, d.pcp, d.kv_split, d.moe_dispatch)

    def _best_floor(
        plan: rf.ServingPlan,
    ) -> dict[tuple[object, ...], tuple[float, float, float]]:
        """Return loosest (decode_hard_ms, bound_ttft_ms, floor_tput) per base key."""
        out: dict[tuple[object, ...], tuple[float, float, float]] = {}
        for pt in plan.candidates:
            key = _base_key(pt)
            bt = getattr(pt, "bound_tpot_ms", None)
            if bt is None:
                bt = (
                    pt.decode_floor.hard_floor_ms
                    if pt.decode_floor is not None
                    else math.inf
                )
            bf = getattr(pt, "bound_ttft_ms", None)
            bf_val = bf if bf is not None else math.inf
            fl = float(getattr(pt, "floor_output_throughput_per_chip", 0.0) or 0.0)
            cur = out.get(key)
            out[key] = (
                (bt, bf_val, fl)
                if cur is None
                else (min(cur[0], bt), min(cur[1], bf_val), max(cur[2], fl))
            )
        return out

    m0, m500 = _best_floor(plan_zero), _best_floor(plan_lat)
    shared = set(m0) & set(m500)
    assert shared
    for key in shared:
        for a, b in zip(m0[key], m500[key], strict=True):
            if math.isfinite(a) and math.isfinite(b):
                assert a == pytest.approx(b, rel=1e-6, abs=1e-9)


def test_prefill_pool_floor_uses_unclamped_hit_rate() -> None:
    """Check prefill pool ttft_floor_ms stays invariant to kv_working_set_turns."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    sc_base = make_scenario(
        "d4-turns-1",
        isl=32768,
        osl=1024,
        prefix_hit_rate=0.90,
        ttft_slo_ms=50.0,
        concurrencies=(128,),
        kv_working_set_turns=1.0,
    )
    sc_heavy = dc_replace(sc_base, kv_working_set_turns=50.0)
    opts = rf.SolveOptions(
        mode="disagg", max_chips=4, include_pairs=False, hbm_utilization=0.70
    )
    plan_a = rf.solve_serving_plan(bundle.geometry, bundle.dtypes, chip, sc_base, opts)
    plan_b = rf.solve_serving_plan(bundle.geometry, bundle.dtypes, chip, sc_heavy, opts)

    def _pool_id(rec: rf.PoolFloorRecord) -> tuple[object, ...]:
        """Build structural identity for a prefill pool record."""
        p = rec.pool
        return (p.topology, p.tp, p.dp, p.ep, p.pp, p.pcp, p.residual)

    floors_a = {_pool_id(r): r.ttft_floor_ms for r in plan_a.prefill_pools}
    floors_b = {_pool_id(r): r.ttft_floor_ms for r in plan_b.prefill_pools}
    shared = set(floors_a) & set(floors_b)
    assert shared
    for key in shared:
        assert floors_a[key] is not None
        assert floors_b[key] is not None
        assert floors_a[key] == pytest.approx(floors_b[key], rel=1e-6, abs=1e-9)


def test_decode_pool_single_state_and_sort_invariance() -> None:
    """Check decode_pools is invariant to sort_by and never mixes residual floors."""
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = rf.build_example_scenario(
        "coding-agent", overrides=rf.ScenarioOverrides(concurrencies=(16,))
    )
    plan_tput = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        rf.SolveOptions(
            mode="disagg", max_chips=4, include_pairs=False, sort_by="throughput"
        ),
    )
    plan_inter = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        rf.SolveOptions(
            mode="disagg", max_chips=4, include_pairs=False, sort_by="interactivity"
        ),
    )

    def _sig(rec: rf.PoolFloorRecord) -> tuple[object, ...]:
        """Build rounded decode pool record signature."""
        p = rec.pool
        return (
            p.topology,
            p.tp,
            p.dp,
            p.ep,
            p.pp,
            p.kv_split,
            p.residual,
            round(rec.tpot_floor_ms or 0.0, 6),
            round(rec.output_throughput_per_chip, 4),
        )

    assert {_sig(r) for r in plan_tput.decode_pools} == {
        _sig(r) for r in plan_inter.decode_pools
    }


def test_slo_unmet_text_names_active_slos_and_no_slo_header() -> None:
    """Check SLO_UNMET names only active SLOs on single-SLO runs."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    sc_tpot_only = rf.build_example_scenario(
        "coding-agent",
        overrides=rf.ScenarioOverrides(
            concurrencies=(16,), tpot_slo_ms=1.0, ttft_slo_ms=None
        ),
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        sc_tpot_only,
        rf.SolveOptions(mode="mixed", max_chips=4),
    )
    slo_warnings = [w for w in plan.warnings if w.startswith("SLO_UNMET:")]
    assert slo_warnings
    assert all("both TTFT and TPOT" not in w for w in slo_warnings)
    assert any("TPOT" in w for w in slo_warnings)


def test_residual_dominates_prunes_replicated_when_sp_strictly_wins_bounds() -> None:
    """Check _residual_dominates lets sp prune tied replicated with worse bounds."""
    from vllm_torchtpu.roofline.solver import _residual_dominates

    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = rf.build_example_scenario(
        "coding-agent", overrides=rf.ScenarioOverrides(concurrencies=(16,))
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        rf.SolveOptions(mode="mixed", max_chips=4),
    )
    base = plan.candidates[0]
    rep = dc_replace(
        base,
        decode_pool=dc_replace(base.decode_pool, residual="replicated"),
        decode_floor=dc_replace(base.decode_floor, hard_floor_ms=1.0)
        if base.decode_floor is not None
        else None,
    )
    sp = dc_replace(
        base,
        decode_pool=dc_replace(base.decode_pool, residual="sp"),
        decode_floor=dc_replace(base.decode_floor, hard_floor_ms=0.8)
        if base.decode_floor is not None
        else None,
    )
    if hasattr(base, "bound_tpot_ms"):
        rep = dc_replace(rep, bound_tpot_ms=1.0)
        sp = dc_replace(sp, bound_tpot_ms=0.8)
    assert _residual_dominates(sp, rep)
    assert not _residual_dominates(rep, sp)


def test_pp_prefill_rate_monotone_in_collective_latency() -> None:
    """Verify PP > 1 prefill request rate is monotonically non-increasing in latency."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    scenario = make_scenario(
        "m8-pp-rate", isl=4096, osl=16, prefix_hit_rate=0.5, concurrencies=(32,)
    )
    parallel = Parallel(
        tp=4,
        dp=1,
        ep=1,
        pp=2,
        moe="tp_slice",
        ranks_per_chip=2,
        mesh_axes=(2, 2, 1, 1),
    )
    hbm_limit_b = float(chip.hbm_bytes)
    rates: list[float] = []
    for lat_us in (0.0, 5.0, 50.0):
        ctx = _SolveContext(
            geometry=bundle.geometry,
            dtypes=bundle.dtypes,
            chip=chip,
            scenario=scenario,
            mode="disagg",
            max_chips=4,
            max_instances=None,
            hbm_reserve_gb=0.0,
            hbm_limit_b=hbm_limit_b,
            hbm_limit_gb=hbm_limit_b / UNIT_GIGA,
            effective_accept_len=1.0,
            spec_k=0,
            ctx_full=scenario.isl + scenario.osl,
            ctx_mid=scenario.isl + scenario.osl // 2,
            eff_isl=math.ceil(scenario.isl * (1.0 - scenario.prefix_hit_rate)),
            n_chunks=1,
            c_max=32,
            shared_prefix_tokens=round(scenario.isl * scenario.prefix_hit_rate),
            collective_latency_s=lat_us * 1e-6,
            sort_by="throughput",
        )
        timing = _prefill_chunk_timing(ctx, topo, parallel, 0.5, chunk_cap=None)
        rates.append(timing.rate_per_s)
    monotone_rel_eps = 1.0 + 1e-9
    assert rates[1] <= rates[0] * monotone_rel_eps
    assert rates[2] <= rates[1] * monotone_rel_eps


def test_decode_pool_rate_respects_think_time() -> None:
    """Verify standalone decode pool request_rate_per_instance honors think_time_s."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    think_time_s = 10.0
    concurrency = 4
    osl = 256
    scenario = make_scenario(
        "m9-think",
        isl=2048,
        osl=osl,
        prefix_hit_rate=0.0,
        concurrencies=(concurrency,),
        think_time_s=think_time_s,
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=False,
            topologies=(rf.TOPOLOGIES["2x2x1"],),
        ),
    )
    assert plan.decode_pools
    dec_steps = _decode_steps_per_req(osl, 1.0)
    tol_factor = 1.0 + 1e-6
    for rec in plan.decode_pools:
        assert rec.tpot_ms is not None
        t_dec_s = dec_steps * (rec.tpot_ms / UNIT_MILLIS_PER_SECOND)
        client_cap = float(concurrency) / (t_dec_s + think_time_s)
        assert rec.request_rate_per_instance <= client_cap * tol_factor


def test_disagg_pools_only_enumerated_ge_hbm_fit() -> None:
    """Verify pools-only disagg SearchStats.enumerated includes residual modes."""
    cfg = {
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 16,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 1024,
        "shared_expert_intermediate_size": 1024,
        "vocab_size": 32000,
    }
    geom = rf.from_hf_config(cfg)
    chip = rf.CHIPS["tpu7x"]
    scenario = make_scenario(
        "m10-enum", isl=2048, osl=256, prefix_hit_rate=0.0, concurrencies=(8,)
    )
    plan = rf.solve_serving_plan(
        geom,
        rf.Dtypes(),
        chip,
        scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=False,
            topologies=(rf.TOPOLOGIES["2x2x1"],),
        ),
    )
    assert plan.search.pairs_evaluated is False
    assert plan.search.hbm_fit > 0
    assert plan.search.hbm_fit <= plan.search.enumerated


def _hybrid_layer_config(
    fixture_name: str,
    layer_types: list[str],
) -> dict[str, object]:
    """Derive a small hybrid layer-type variant from a locked HF checkpoint."""
    base_cfg = load_locked_config(fixture_name)
    raw_text = base_cfg["text_config"]
    assert isinstance(raw_text, dict)
    text_cfg = dict(raw_text)
    text_cfg.pop("full_attention_interval", None)
    text_cfg["num_hidden_layers"] = len(layer_types)
    text_cfg["layer_types"] = layer_types
    return {**base_cfg, "text_config": text_cfg}


def _pair_shape_key(pt: rf.ParetoPoint) -> tuple[object, ...]:
    """Return layout key matching prefill and decode pools across chip specs."""
    p_pool = pt.prefill_pool
    d_pool = pt.decode_pool
    pre_key: tuple[object, ...] | None = (
        (
            p_pool.tp,
            p_pool.ep,
            p_pool.pp,
            p_pool.pcp,
            p_pool.kv_split,
            p_pool.moe_dispatch,
            p_pool.residual,
        )
        if p_pool is not None
        else None
    )
    return (
        pre_key,
        (
            d_pool.tp,
            d_pool.ep,
            d_pool.pp,
            d_pool.pcp,
            d_pool.kv_split,
            d_pool.moe_dispatch,
            d_pool.residual,
        ),
    )


def test_uneven_pp_scales_hybrid_kv_by_exact_stage_attention_layers() -> None:
    """Uneven PP hybrid KV uses exact stage full-attention layers, not layer ratio."""
    asym_cfg = _hybrid_layer_config(
        "qwen3_5_397b_fp8.json",
        ["linear_attention"] * 6 + ["full_attention"] * 2,
    )
    geometry = rf.from_hf_config(asym_cfg)
    dtypes = rf.dtypes_from_hf_config(asym_cfg)
    par_pp2 = rf.Parallel(tp=1, pp=2, moe="tp_slice", ranks_per_chip=2)
    lin_stage, fix_stage = rf.pp_stage_kv_parts(
        geometry, dtypes, par_pp2, ((7, 1), 4096), chip=rf.CHIPS["tpu7x"]
    )
    lin_even, _ = rf.kv_bytes_per_core_parts(
        geometry, dtypes, par_pp2, 4096, chip=rf.CHIPS["tpu7x"]
    )
    assert lin_stage == pytest.approx(lin_even, rel=1e-9)
    assert fix_stage == 0.0
    skewed_cfg = _hybrid_layer_config(
        "qwen3_5_397b_fp8.json",
        ["full_attention"] * 2 + ["linear_attention"] * 6,
    )
    skewed_geom = rf.from_hf_config(skewed_cfg)
    lin_skewed, _ = rf.pp_stage_kv_parts(
        skewed_geom, dtypes, par_pp2, ((3, 5), 4096), chip=rf.CHIPS["tpu7x"]
    )
    assert lin_skewed == pytest.approx(2.0 * lin_even, rel=1e-9)


@pytest.mark.parametrize("fixture_name", list(LOCKED_FIXTURE_FILES))
def test_disagg_dcn_and_pcie_offload_affect_ttft_on_locked_fixtures(
    fixture_name: str,
) -> None:
    """Verify DCN bandwidth and host PCIe offload affect disagg and mixed TTFT."""
    bundle = load_locked_bundle(fixture_name)
    geometry = bundle.geometry
    dtypes = bundle.dtypes
    chip = rf.CHIPS["tpu7x"]
    fast_pcie, custom_topos = rf.load_chip_spec(
        {
            "schema_version": rf.constants.CHIP_SPEC_SCHEMA,
            "provenance": "public_spec",
            "name": "fast_pcie_test",
            "base": "tpu7x",
            "pcie_bw": 64.0e9,
            "topologies": [{"name": "2x2x1", "chip_axes": [2, 2, 1]}],
        }
    )
    slow_pcie, _ = rf.load_chip_spec(
        {
            "schema_version": rf.constants.CHIP_SPEC_SCHEMA,
            "provenance": "public_spec",
            "name": "slow_pcie_test",
            "base": "tpu7x",
            "pcie_bw": 2.0e9,
            "topologies": [{"name": "2x2x1", "chip_axes": [2, 2, 1]}],
        }
    )
    topo = custom_topos["2x2x1"]
    scen_off = rf.TrafficScenario(
        name="offload-pcie-mixed-and-disagg",
        isl=32768,
        osl=256,
        prefix_hit_rate=0.95,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(128,),
        kv_working_set_turns=40.0,
        kv_offload_gb=128.0,
    )
    plan_fast = rf.solve_serving_plan(
        geometry,
        dtypes,
        fast_pcie,
        scen_off,
        SolveOptions(mode="mixed", max_chips=4, topologies=(topo,)),
    )
    plan_slow_pcie = rf.solve_serving_plan(
        geometry,
        dtypes,
        slow_pcie,
        scen_off,
        SolveOptions(mode="mixed", max_chips=4, topologies=(topo,)),
    )
    assert plan_fast.recommended is not None
    slow_mixed_by_key = {_pair_shape_key(pt): pt for pt in plan_slow_pcie.candidates}
    assert any(
        _pair_shape_key(pt) in slow_mixed_by_key
        and slow_mixed_by_key[_pair_shape_key(pt)].est_ttft_ms > pt.est_ttft_ms
        for pt in plan_fast.candidates
    )

    disagg_off_opts = SolveOptions(
        mode="disagg",
        max_chips=8,
        topologies=(topo,),
        prefill_topology="2x2x1",
        decode_topology="2x2x1",
        pd_ratio=(1, 1),
        include_pairs=True,
    )
    disagg_fast_pcie = rf.solve_serving_plan(
        geometry, dtypes, fast_pcie, scen_off, disagg_off_opts
    )
    disagg_slow_pcie = rf.solve_serving_plan(
        geometry, dtypes, slow_pcie, scen_off, disagg_off_opts
    )
    assert disagg_fast_pcie.recommended is not None
    slow_disagg_by_key = {_pair_shape_key(pt): pt for pt in disagg_slow_pcie.candidates}
    slow_disagg_match = slow_disagg_by_key[
        _pair_shape_key(disagg_fast_pcie.recommended)
    ]
    assert slow_disagg_match.est_ttft_ms > disagg_fast_pcie.recommended.est_ttft_ms

    # Single-request concurrency isolates DCN KV migration from MLA/MSA queueing.
    scen_dcn = rf.TrafficScenario(
        name="fixture-dcn",
        isl=8192,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
    )
    topo_tpu = rf.TOPOLOGIES["2x2x1"]
    disagg_dcn_opts = SolveOptions(
        mode="disagg",
        max_chips=8,
        topologies=(topo_tpu,),
        prefill_topology="2x2x1",
        decode_topology="2x2x1",
        pd_ratio=(1, 1),
        include_pairs=True,
    )
    disagg_fast = rf.solve_serving_plan(
        geometry, dtypes, chip, scen_dcn, disagg_dcn_opts
    )
    disagg_slow_dcn = rf.solve_serving_plan(
        geometry,
        dtypes,
        dc_replace(chip, dcn_bw=1.0e9),
        scen_dcn,
        disagg_dcn_opts,
    )
    assert disagg_fast.recommended is not None
    slow_dcn_by_key = {_pair_shape_key(pt): pt for pt in disagg_slow_dcn.candidates}
    slow_dcn_match = slow_dcn_by_key[_pair_shape_key(disagg_fast.recommended)]
    assert slow_dcn_match.est_ttft_ms > disagg_fast.recommended.est_ttft_ms


def test_stage_signature_distinguishes_swapped_hybrid_pairings_and_ple() -> None:
    """Verify uneven PP pricing distinguishes swapped pairings and PLE placement."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    geom_base = dc_replace(
        bundle.geometry,
        num_layers=4,
        layer_types=(
            "full_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ),
        ffn_kinds=("moe", "dense", "moe", "dense"),
        n_moe_layers=2,
        n_dense_layers=2,
        ple_dim=256,
        ple_layer_ids=(0, 1),
    )
    geom_split_ple = dc_replace(geom_base, ple_layer_ids=(0, 3))
    geom_no_ple = dc_replace(geom_base, ple_dim=0, ple_layer_ids=())
    geom_swapped = dc_replace(
        geom_no_ple,
        layer_types=(
            "full_attention",
            "full_attention",
            "linear_attention",
            "linear_attention",
        ),
        ffn_kinds=("dense", "dense", "moe", "moe"),
    )
    geom_swapped_rev = dc_replace(
        geom_swapped,
        layer_types=(
            "linear_attention",
            "linear_attention",
            "full_attention",
            "full_attention",
        ),
    )
    par_pp2 = rf.Parallel(
        tp=4, pp=2, ep=4, moe="ep", ranks_per_chip=topo.cores_per_chip
    )
    shape = rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=2048)
    opts = FloorOptions(dtypes=bundle.dtypes, topology=topo)
    sf_base = rf.scale_pp_stage_floor(
        geom_base, chip, par_pp2, (shape, opts), (2, 2), reduce="max"
    )
    sf_split_ple = rf.scale_pp_stage_floor(
        geom_split_ple, chip, par_pp2, (shape, opts), (2, 2), reduce="max"
    )
    sf_no_ple = rf.scale_pp_stage_floor(
        geom_no_ple, chip, par_pp2, (shape, opts), (2, 2), reduce="max"
    )
    assert sf_base.serial_estimate_s > sf_split_ple.serial_estimate_s
    assert sf_split_ple.serial_estimate_s > sf_no_ple.serial_estimate_s

    sf_head_only = rf.scale_pp_stage_floor(
        geom_swapped, chip, par_pp2, (shape, opts), (2, 2), reduce="max"
    )
    sf_rev = rf.scale_pp_stage_floor(
        geom_swapped_rev, chip, par_pp2, (shape, opts), (2, 2), reduce="max"
    )
    assert sf_head_only.serial_estimate_s != pytest.approx(
        sf_rev.serial_estimate_s, rel=1e-9
    )


@pytest.mark.parametrize("fixture_name", list(LOCKED_FIXTURE_FILES))
def test_uneven_pp_decode_sum_and_max_bounds_and_last_stage_handoff(
    fixture_name: str,
) -> None:
    """Verify uneven PP decode uses sum/max stage floors and skips last-stage P2P."""
    bundle = load_locked_bundle(fixture_name)
    geometry = bundle.geometry
    dtypes = bundle.dtypes
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x2"]
    pp_part = (
        geometry.num_layers // 2 + 2,
        geometry.num_layers - (geometry.num_layers // 2 + 2),
    )
    par_pp2 = rf.Parallel(
        tp=4, pp=2, ep=4, moe="ep", ranks_per_chip=topo.cores_per_chip
    )
    opts = FloorOptions(dtypes=dtypes, topology=topo)
    shape_b1 = rf.StepShape(batch=1, context=2176)
    shape_b4 = rf.StepShape(batch=4, context=2176)
    sf_sum_b2 = rf.scale_pp_stage_floor(
        geometry,
        chip,
        par_pp2,
        (rf.StepShape(batch=2, context=2176), opts),
        pp_part,
        reduce="sum",
    )
    sf_max_b4 = rf.scale_pp_stage_floor(
        geometry, chip, par_pp2, (shape_b4, opts), pp_part, reduce="max"
    )
    sf_sum_b1 = rf.scale_pp_stage_floor(
        geometry, chip, par_pp2, (shape_b1, opts), pp_part, reduce="sum"
    )
    assert sf_sum_b1.hard_floor_s > sf_max_b4.hard_floor_s / 2.0
    assert sf_sum_b2.serial_estimate_s > sf_max_b4.serial_estimate_s

    # Last stage sends no activation tensor across PP handoff.
    stage_shape = rf.StepShape(batch=0, rows_per_seq=0, prefill_tokens=4096)
    last_heavy_part = (1, geometry.num_layers - 1)
    sf_last_heavy = rf.scale_pp_stage_floor(
        geometry, chip, par_pp2, (stage_shape, opts), last_heavy_part, reduce="max"
    )
    assert not any(mod.name == "pp_p2p" for mod in sf_last_heavy.modules)


def _assert_gibi_capacity_delta(
    geometry: rf.geometry.ModelGeometry,
    dtypes: rf.Dtypes,
    chip: rf.ChipSpec,
    topo: rf.SliceTopology,
) -> None:
    """Assert 64 GiB offload increases token capacity using UNIT_GIBI, not UNIT_GIGA."""
    scen_base = rf.TrafficScenario(
        name="offload-gibi-base",
        isl=4096,
        osl=128,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(4,),
        kv_working_set_turns=1.0,
        kv_offload_gb=0.0,
    )
    offload_gb = 64.0
    scen_off = dc_replace(scen_base, name="offload-gibi-64", kv_offload_gb=offload_gb)
    mixed_opts = SolveOptions(mode="mixed", max_chips=4, topologies=(topo,))
    plan_base = rf.solve_serving_plan(geometry, dtypes, chip, scen_base, mixed_opts)
    plan_off = rf.solve_serving_plan(geometry, dtypes, chip, scen_off, mixed_opts)
    base_pp1_by_key = {
        _pair_shape_key(pt): pt
        for pt in plan_base.candidates
        if pt.decode_pool.pp == 1 and pt.kv_cache_capacity_tokens is not None
    }
    off_pp1_by_key = {
        _pair_shape_key(pt): pt
        for pt in plan_off.candidates
        if pt.decode_pool.pp == 1 and pt.kv_cache_capacity_tokens is not None
    }
    matched_pp1 = sorted(set(base_pp1_by_key) & set(off_pp1_by_key), key=str)
    assert matched_pp1
    pt_base = base_pp1_by_key[matched_pp1[0]]
    pt_off = off_pp1_by_key[matched_pp1[0]]
    assert pt_base.kv_cache_capacity_tokens is not None
    assert pt_off.kv_cache_capacity_tokens is not None
    par_pp1 = pool_to_parallel(pt_base.decode_pool)
    kv_per_tok, _ = rf.kv_bytes_per_core_parts(
        geometry,
        dtypes,
        par_pp1,
        scen_base.isl + scen_base.osl,
        physical=False,
        chip=chip,
    )
    expected_gibi_delta = (offload_gb * UNIT_GIBI / float(topo.num_cores)) / kv_per_tok
    expected_giga_delta = (offload_gb * UNIT_GIGA / float(topo.num_cores)) / kv_per_tok
    actual_delta = float(
        pt_off.kv_cache_capacity_tokens - pt_base.kv_cache_capacity_tokens
    )
    token_round_tol = 2.0
    assert abs(actual_delta - expected_gibi_delta) <= token_round_tol
    assert abs(actual_delta - expected_giga_delta) > 0.05 * expected_gibi_delta


def _assert_dp_pcie_offload_scaling(
    geometry: rf.geometry.ModelGeometry,
    dtypes: rf.Dtypes,
    chip: rf.ChipSpec,
    topo: rf.SliceTopology,
) -> None:
    """Assert dp=2 prefill PCIe offload preserves per-chip throughput vs dp=1."""
    slow_pcie_chip = dc_replace(chip, pcie_bw=4.0e9, dcn_bw=1.0e15)
    fast_pcie_chip = dc_replace(chip, pcie_bw=1.0e15, dcn_bw=1.0e15)
    scen_dp1 = rf.TrafficScenario(
        name="offload-dp1",
        isl=16384,
        osl=1,
        prefix_hit_rate=0.95,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(64,),
        kv_working_set_turns=80.0,
        kv_offload_gb=128.0,
    )
    scen_dp2 = dc_replace(
        scen_dp1, name="offload-dp2", concurrencies=(128,), kv_offload_gb=256.0
    )
    opts_dp1 = SolveOptions(
        mode="disagg",
        max_chips=8,
        topologies=(topo,),
        prefill_topology="2x2x1",
        decode_topology="2x2x1",
        pd_ratio=(1, 1),
        include_pairs=True,
    )
    plan_dp1 = rf.solve_serving_plan(
        geometry, dtypes, slow_pcie_chip, scen_dp1, opts_dp1
    )
    plan_dp1_fast = rf.solve_serving_plan(
        geometry, dtypes, fast_pcie_chip, scen_dp1, opts_dp1
    )
    topo_2 = rf.TOPOLOGIES["2x2x2"]
    plan_dp2 = rf.solve_serving_plan(
        geometry,
        dtypes,
        slow_pcie_chip,
        scen_dp2,
        SolveOptions(
            mode="disagg",
            max_chips=16,
            topologies=(topo_2,),
            prefill_topology="2x2x2",
            decode_topology="2x2x2",
            pd_ratio=(1, 1),
            include_pairs=True,
        ),
    )
    map_dp1 = {
        _pair_shape_key(pt): pt
        for pt in plan_dp1.candidates
        if pt.prefill_pool is not None
        and pt.prefill_pool.dp == 1
        and pt.prefill_pool.pp == 1
        and pt.decode_pool.dp == 1
        and pt.decode_pool.pp == 1
    }
    map_dp1_fast = {
        _pair_shape_key(pt): pt
        for pt in plan_dp1_fast.candidates
        if pt.prefill_pool is not None
        and pt.prefill_pool.dp == 1
        and pt.prefill_pool.pp == 1
        and pt.decode_pool.dp == 1
        and pt.decode_pool.pp == 1
    }
    dp_two = 2
    map_dp2 = {
        _pair_shape_key(pt): pt
        for pt in plan_dp2.candidates
        if pt.prefill_pool is not None
        and pt.prefill_pool.dp == dp_two
        and pt.prefill_pool.pp == 1
        and pt.decode_pool.dp == dp_two
        and pt.decode_pool.pp == 1
    }
    pcie_bound_keys = [
        key
        for key in sorted(set(map_dp1) & set(map_dp2) & set(map_dp1_fast), key=str)
        if map_dp1[key].token_throughput_per_chip
        < map_dp1_fast[key].token_throughput_per_chip * (1.0 - 1e-4)
    ]
    assert pcie_bound_keys, "No prefill-PCIe-bottlenecked candidate matched."
    sample_key = pcie_bound_keys[0]
    cand_dp1 = map_dp1[sample_key]
    cand_dp2 = map_dp2[sample_key]
    assert cand_dp2.token_throughput_per_chip == pytest.approx(
        cand_dp1.token_throughput_per_chip, rel=1e-5
    )


@pytest.mark.parametrize("fixture_name", list(LOCKED_FIXTURE_FILES))
def test_offload_gibi_unit_consistency_dp_pcie_scaling_and_negative_rejection(
    fixture_name: str,
) -> None:
    """Verify UNIT_GIBI parity across pools, dp PCIe scaling, and invalid offload."""
    bundle = load_locked_bundle(fixture_name)
    geometry = bundle.geometry
    dtypes = bundle.dtypes
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]

    for bad_gb in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="kv_offload_gb"):
            rf.TrafficScenario(
                name="bad-offload",
                isl=4096,
                osl=128,
                prefix_hit_rate=0.5,
                accept_len=1.0,
                think_time_s=0.0,
                concurrencies=(4,),
                kv_working_set_turns=1.0,
                kv_offload_gb=bad_gb,
            )

    _assert_gibi_capacity_delta(geometry, dtypes, chip, topo)

    scenario = rf.TrafficScenario(
        name="offload-gibi-check",
        isl=16384,
        osl=256,
        prefix_hit_rate=0.95,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(32,),
        kv_working_set_turns=20.0,
        kv_offload_gb=128.0,
    )
    disagg_plan = rf.solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scenario,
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
    assert disagg_plan.decode_pools
    assert all(
        rec.pool.kv_offload_gb == pytest.approx(128.0)
        for rec in disagg_plan.decode_pools
    )
    assert disagg_plan.candidates
    assert all(
        pt.decode_pool.kv_offload_gb == pytest.approx(128.0)
        for pt in disagg_plan.candidates
    )
    if fixture_name == "qwen3_5_397b_fp8.json":
        _assert_dp_pcie_offload_scaling(geometry, dtypes, chip, topo)


def test_swa_only_pcie_offload_charges_nonzero_read_latency() -> None:
    """Verify SWA-only models with spilled KV pay nonzero PCIe read time."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    swa_geom = dc_replace(
        bundle.geometry,
        num_layers=8,
        layer_types=("sliding_attention",) * 8,
        sliding_window=1024,
        ffn_kinds=("dense",) * 8,
        n_moe_layers=0,
        n_dense_layers=8,
    )
    chip = rf.CHIPS["tpu7x"]
    topo = dc_replace(rf.TOPOLOGIES["2x2x1"], name="1x1x1", chip_axes=(1, 1, 1))
    scenario = rf.TrafficScenario(
        name="swa-offload",
        isl=4096,
        osl=128,
        prefix_hit_rate=0.95,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(256,),
        kv_working_set_turns=50.0,
        kv_offload_gb=128.0,
    )
    # Use a constrained HBM budget so SWA fixed-window KV spills to host offload.
    small_hbm = dc_replace(chip, hbm_bytes=int(10.0 * float(UNIT_GIGA)))
    plan_fast = rf.solve_serving_plan(
        swa_geom,
        bundle.dtypes,
        dc_replace(small_hbm, pcie_bw=64.0e9),
        scenario,
        SolveOptions(mode="mixed", max_chips=1, topologies=(topo,), hbm_reserve_gb=0.0),
    )
    plan_slow = rf.solve_serving_plan(
        swa_geom,
        bundle.dtypes,
        dc_replace(small_hbm, pcie_bw=16.0e9),
        scenario,
        SolveOptions(mode="mixed", max_chips=1, topologies=(topo,), hbm_reserve_gb=0.0),
    )
    plan_recompute_beats_pcie = rf.solve_serving_plan(
        swa_geom,
        bundle.dtypes,
        dc_replace(small_hbm, pcie_bw=1.0e9),
        scenario,
        SolveOptions(mode="mixed", max_chips=1, topologies=(topo,), hbm_reserve_gb=0.0),
    )
    assert plan_fast.recommended is not None
    assert plan_slow.recommended is not None
    assert plan_recompute_beats_pcie.recommended is not None
    assert plan_slow.recommended.est_ttft_ms > plan_fast.recommended.est_ttft_ms
    assert (
        plan_fast.recommended.output_throughput_per_chip
        > plan_recompute_beats_pcie.recommended.output_throughput_per_chip
    )
    assert (
        plan_fast.recommended.effective_prefix_hit_rate
        > plan_recompute_beats_pcie.recommended.effective_prefix_hit_rate
    )


def test_pp_partition_replicates_tied_embeddings_on_last_stage() -> None:
    """Verify tied embeddings are charged on both first and last stage when pp > 1."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    tied_geom = dc_replace(
        bundle.geometry,
        num_layers=4,
        layer_types=("full_attention",) * 4,
        ffn_kinds=("dense",) * 4,
        n_moe_layers=0,
        n_dense_layers=4,
        tie_word_embeddings=True,
        mtp_layers=0,
    )
    untied_geom = dc_replace(tied_geom, tie_word_embeddings=False)
    double_vocab_geom = dc_replace(tied_geom, vocab=tied_geom.vocab * 2)
    par2 = rf.Parallel(tp=4, pp=2, ep=4, moe="ep", ranks_per_chip=2)
    chip = rf.CHIPS["tpu7x"]
    part_tied, peak_tied, last_tied, ok_tied = rf.pp_stage_breakdowns(
        tied_geom, bundle.dtypes, par2, (1024, 1), chip=chip
    )
    part_untied, peak_untied, last_untied, ok_untied = rf.pp_stage_breakdowns(
        untied_geom, bundle.dtypes, par2, (1024, 1), chip=chip
    )
    part_2v, peak_2v, last_2v, ok_2v = rf.pp_stage_breakdowns(
        double_vocab_geom, bundle.dtypes, par2, (1024, 1), chip=chip
    )
    assert ok_tied
    assert ok_untied
    assert ok_2v
    assert part_tied == (2, 2)
    assert part_untied == (2, 2)
    assert part_2v == (2, 2)
    assert last_tied == pytest.approx(last_untied, rel=1e-9)
    assert peak_tied.weights == pytest.approx(peak_untied.weights, rel=1e-9)
    assert last_2v > last_tied
    assert (last_2v - last_tied) == pytest.approx(
        peak_2v.weights - peak_tied.weights, rel=1e-9
    )


def test_dcn_cli_override_updates_host_gbit_and_provenance(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --dcn-gbit-per-s updates host rate, rejects 0, and sets provenance."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    base_chip = rf.CHIPS["tpu7x"]
    model_path = str(FIXTURES_DIR / "qwen3_5_397b_fp8.json")
    rc_bad = cli.main(
        [
            "solve",
            "--model",
            model_path,
            "--example-scenario",
            "chat-8k1k",
            "--max-chips",
            "4",
            "--dcn-gbit-per-s",
            "0",
        ]
    )
    assert rc_bad == _EXPECTED_TWO_INSTANCES
    err_out = capsys.readouterr().err
    assert "--dcn-gbit-per-s" in err_out

    payload = run_cli_json(
        capsys,
        [
            "solve",
            "--model",
            model_path,
            "--example-scenario",
            "chat-8k1k",
            "--chip",
            "tpu7x",
            "--max-chips",
            "4",
            "--dcn-gbit-per-s",
            "200",
            "--kv-offload-gb",
            "64",
            "--json",
        ],
    )
    assert payload["chip_spec"]["dcn_bw_overridden"] is True
    assert payload["chip_spec"]["dcn_host_gbit_per_s"] == pytest.approx(
        200.0 * float(base_chip.chips_per_host)
    )
    supplied = {
        entry["flag"]: entry for entry in payload["provenance"]["supplied_values"]
    }
    assert "--kv-offload-gb" in supplied
    assert supplied["--kv-offload-gb"]["value"] == pytest.approx(64.0)
    assert "--dcn-gbit-per-s" in supplied
    assert supplied["--dcn-gbit-per-s"]["value"] == pytest.approx(200.0)

    # Custom chip spec with altered dcn_bw (no CLI flag) must not report CLI override.
    custom_chip = dc_replace(base_chip, dcn_bw=base_chip.dcn_bw * 0.5)
    assert custom_chip.dcn_bw_overridden is False
    scen = rf.TrafficScenario(
        name="prov-dcn-offload",
        isl=4096,
        osl=128,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
        kv_offload_gb=64.0,
    )
    plan_res = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        custom_chip,
        scen,
        SolveOptions(mode="mixed", max_chips=4, topologies=(rf.TOPOLOGIES["2x2x1"],)),
    )
    custom_payload = rf.build_solve_payload(
        plan_res, chip=custom_chip, dtypes=bundle.dtypes
    )
    custom_flags = {
        entry["flag"] for entry in custom_payload["provenance"]["supplied_values"]
    }
    assert "--dcn-gbit-per-s" not in custom_flags


def test_decode_offload_rate_respects_per_replica_pcie_ceiling() -> None:
    """Verify decode request rate scales offload latency across resident sequences."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    slow_pcie_bw_bytes = 2.0e8
    slow_chip, topos = rf.load_chip_spec(
        {
            "schema_version": rf.constants.CHIP_SPEC_SCHEMA,
            "provenance": "public_spec",
            "name": "slow_decode_pcie",
            "base": "tpu7x",
            "pcie_bw": slow_pcie_bw_bytes,
            "topologies": [{"name": "2x2x1", "chip_axes": [2, 2, 1]}],
        }
    )
    topo = topos["2x2x1"]
    offload_gb = 256.0
    scen = rf.TrafficScenario(
        name="decode-pcie-batch-cap",
        isl=16384,
        osl=8,
        prefix_hit_rate=0.95,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(32,),
        kv_working_set_turns=8.0,
        kv_offload_gb=offload_gb,
    )
    pools_only = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        slow_chip,
        scen,
        SolveOptions(
            mode="disagg",
            max_chips=8,
            topologies=(topo,),
            decode_topology="2x2x1",
            include_pairs=False,
        ),
    )
    pcie_core_bw = slow_chip.pcie_bw / float(slow_chip.cores_per_chip)
    offload_b_core = (offload_gb * UNIT_GIBI) / float(topo.num_cores)
    checked_offload_pools = 0
    for rec in pools_only.decode_pools:
        par = pool_to_parallel(rec.pool)
        res_batch = rec.pool.resident_batch_cap
        assert res_batch is not None
        assert rec.effective_prefix_hit_rate is not None
        w_base_b = hbm_footprint_per_core_bytes(
            bundle.geometry, bundle.dtypes, par, SeqKvLayout(0, 0), chip=slow_chip
        )
        kv_per_tok, fixed_seq = kv_bytes_per_core_parts(
            bundle.geometry,
            bundle.dtypes,
            par,
            scen.isl + scen.osl,
            physical=False,
            chip=slow_chip,
        )
        ws_batch = max(1, math.ceil(scen.concurrencies[0] / max(1, par.dp)))
        _, h_hbm = kv_capacity_and_hit_rate(
            bundle.geometry,
            bundle.dtypes,
            par,
            res_batch,
            KvFitInput(
                working_set_batch=ws_batch,
                ctx_full=scen.isl + scen.osl,
                hbm_limit_b=float(slow_chip.hbm_bytes),
                w_base_b=w_base_b,
                b_kv_phys_core=kv_per_tok,
                offload_b_per_core=0.0,
                prefix_hit_rate=scen.prefix_hit_rate,
                kv_working_set_turns=scen.kv_working_set_turns,
                fixed_kv_per_seq_bytes=fixed_seq,
            ),
            chip=slow_chip,
        )
        spilled_frac = max(0.0, rec.effective_prefix_hit_rate - h_hbm)
        if spilled_frac <= 0.0:
            continue
        checked_offload_pools += 1
        pcie_d_s = spilled_frac * float(scen.isl) * kv_per_tok / pcie_core_bw
        link_cap_req_s = float(max(1, par.dp)) / pcie_d_s
        assert rec.request_rate_per_instance <= link_cap_req_s * (1.0 + 1e-6)
    assert checked_offload_pools >= 1

    for osl_len in (8, 1):
        pair_scen = dc_replace(scen, osl=osl_len)
        paired = rf.solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            slow_chip,
            pair_scen,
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
        assert paired.candidates
        for pt in paired.candidates[:16]:
            assert pt.decode_effective_prefix_hit_rate is not None
            dec_pool = pt.decode_pool
            par_d = pool_to_parallel(dec_pool)
            res_b = dec_pool.resident_batch_cap
            assert res_b is not None
            w_base_d = hbm_footprint_per_core_bytes(
                bundle.geometry, bundle.dtypes, par_d, SeqKvLayout(0, 0), chip=slow_chip
            )
            kv_tok_d, fix_d = kv_bytes_per_core_parts(
                bundle.geometry,
                bundle.dtypes,
                par_d,
                pair_scen.isl + pair_scen.osl,
                physical=False,
                chip=slow_chip,
            )
            ws_d = max(
                1,
                math.ceil(
                    pair_scen.concurrencies[0]
                    / max(1, dec_pool.instances * max(1, par_d.dp))
                ),
            )
            _, h_hbm_d = kv_capacity_and_hit_rate(
                bundle.geometry,
                bundle.dtypes,
                par_d,
                res_b,
                KvFitInput(
                    working_set_batch=ws_d,
                    ctx_full=pair_scen.isl + pair_scen.osl,
                    hbm_limit_b=float(slow_chip.hbm_bytes),
                    w_base_b=w_base_d,
                    b_kv_phys_core=kv_tok_d,
                    offload_b_per_core=0.0,
                    prefix_hit_rate=pair_scen.prefix_hit_rate,
                    kv_working_set_turns=pair_scen.kv_working_set_turns,
                    fixed_kv_per_seq_bytes=fix_d,
                ),
                chip=slow_chip,
            )
            _, h_off_d = kv_capacity_and_hit_rate(
                bundle.geometry,
                bundle.dtypes,
                par_d,
                res_b,
                KvFitInput(
                    working_set_batch=ws_d,
                    ctx_full=pair_scen.isl + pair_scen.osl,
                    hbm_limit_b=float(slow_chip.hbm_bytes),
                    w_base_b=w_base_d,
                    b_kv_phys_core=kv_tok_d,
                    offload_b_per_core=offload_b_core,
                    prefix_hit_rate=pair_scen.prefix_hit_rate,
                    kv_working_set_turns=pair_scen.kv_working_set_turns,
                    fixed_kv_per_seq_bytes=fix_d,
                ),
                chip=slow_chip,
            )
            spilled_d = max(0.0, h_off_d - h_hbm_d)
            if spilled_d <= 0.0:
                continue
            pcie_d_s = spilled_d * float(pair_scen.isl) * kv_tok_d / pcie_core_bw
            link_cap_pair = float(max(1, dec_pool.instances * par_d.dp)) / pcie_d_s
            assert pt.request_rate_qps <= link_cap_pair * (1.0 + 1e-6)


def test_disagg_dcn_transfer_uses_decode_prefix_hit_rate_and_mtp_kv() -> None:
    """Verify DCN transfer prices decode uncached tokens including MTP KV."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    fast_dcn_bw = 1.0e12
    slow_dcn_bw = 1.0e9
    fast_chip, topos = rf.load_chip_spec(
        {
            "schema_version": rf.constants.CHIP_SPEC_SCHEMA,
            "provenance": "public_spec",
            "name": "fast_dcn_test",
            "base": "tpu7x",
            "dcn_bw": fast_dcn_bw,
            "topologies": [{"name": "2x2x1", "chip_axes": [2, 2, 1]}],
        }
    )
    slow_chip = dc_replace(fast_chip, dcn_bw=slow_dcn_bw)
    topo = topos["2x2x1"]
    scen = rf.TrafficScenario(
        name="dcn-decode-hit-and-mtp",
        isl=4096,
        osl=12288,
        prefix_hit_rate=0.92,
        accept_len=3.0,
        think_time_s=None,
        concurrencies=(64,),
        kv_working_set_turns=12.0,
        spec_tokens=3,
    )
    opts = SolveOptions(
        mode="disagg",
        max_chips=8,
        topologies=(topo,),
        prefill_topology="2x2x1",
        decode_topology="2x2x1",
        pd_ratio=(1, 1),
        include_pairs=True,
    )
    fast_plan = rf.solve_serving_plan(
        bundle.geometry, bundle.dtypes, fast_chip, scen, opts
    )
    slow_plan = rf.solve_serving_plan(
        bundle.geometry, bundle.dtypes, slow_chip, scen, opts
    )
    slow_by_key = {_pair_shape_key(pt): pt for pt in slow_plan.candidates}
    min_hit_gap = 0.15
    min_no_mtp_delta_ms = 0.1
    min_pref_delta_ms = 1.0
    max_checked_pairs = 5
    verified_pairs = 0
    for fast_pt in fast_plan.candidates:
        dec_hit = fast_pt.decode_effective_prefix_hit_rate
        pref_hit = fast_pt.effective_prefix_hit_rate
        if dec_hit is None or pref_hit is None or (pref_hit - dec_hit) <= min_hit_gap:
            continue
        slow_pt = slow_by_key[_pair_shape_key(fast_pt)]
        uncached_dec = max(0, math.ceil((1.0 - dec_hit) * scen.isl))
        uncached_pref = max(0, math.ceil((1.0 - pref_hit) * scen.isl))
        wire_dec_mtp = hbm_breakdown_per_core_bytes(
            bundle.geometry,
            bundle.dtypes,
            rf.Parallel(tp=1, pp=1, ranks_per_chip=fast_chip.cores_per_chip),
            SeqKvLayout(1, uncached_dec, physical_kv_layout=False, include_mtp_kv=True),
            chip=fast_chip,
        )
        wire_dec_no_mtp = hbm_breakdown_per_core_bytes(
            bundle.geometry,
            bundle.dtypes,
            rf.Parallel(tp=1, pp=1, ranks_per_chip=fast_chip.cores_per_chip),
            SeqKvLayout(
                1, uncached_dec, physical_kv_layout=False, include_mtp_kv=False
            ),
            chip=fast_chip,
        )
        wire_pref_mtp = hbm_breakdown_per_core_bytes(
            bundle.geometry,
            bundle.dtypes,
            rf.Parallel(tp=1, pp=1, ranks_per_chip=fast_chip.cores_per_chip),
            SeqKvLayout(
                1, uncached_pref, physical_kv_layout=False, include_mtp_kv=True
            ),
            chip=fast_chip,
        )
        dec_wire_b = wire_dec_mtp.kv + wire_dec_mtp.state
        no_mtp_wire_b = wire_dec_no_mtp.kv + wire_dec_no_mtp.state
        pref_wire_b = wire_pref_mtp.kv + wire_pref_mtp.state
        pre_pool = fast_pt.prefill_pool
        assert pre_pool is not None
        dec_pool = fast_pt.decode_pool
        rep_p = min(
            topo.num_chips,
            max(
                1,
                math.ceil(
                    (pre_pool.tp * pre_pool.pcp * pre_pool.pp)
                    / max(1, fast_chip.cores_per_chip)
                ),
            ),
        )
        rep_d = min(
            topo.num_chips,
            max(
                1,
                math.ceil(
                    (dec_pool.tp * dec_pool.pcp * dec_pool.pp)
                    / max(1, fast_chip.cores_per_chip)
                ),
            ),
        )
        min_chips = float(min(rep_p, rep_d))
        exp_delta_ms = (
            dec_wire_b / (min_chips * slow_dcn_bw)
            - dec_wire_b / (min_chips * fast_dcn_bw)
        ) * UNIT_MILLIS_PER_SECOND
        wrong_no_mtp_ms = (
            no_mtp_wire_b / (min_chips * slow_dcn_bw)
            - no_mtp_wire_b / (min_chips * fast_dcn_bw)
        ) * UNIT_MILLIS_PER_SECOND
        wrong_pref_ms = (
            pref_wire_b / (min_chips * slow_dcn_bw)
            - pref_wire_b / (min_chips * fast_dcn_bw)
        ) * UNIT_MILLIS_PER_SECOND
        got_delta_ms = slow_pt.est_ttft_ms - fast_pt.est_ttft_ms
        assert got_delta_ms == pytest.approx(exp_delta_ms, rel=1e-6)
        assert abs(got_delta_ms - wrong_no_mtp_ms) > min_no_mtp_delta_ms
        assert abs(got_delta_ms - wrong_pref_ms) > min_pref_delta_ms
        verified_pairs += 1
        if verified_pairs >= max_checked_pairs:
            break
    assert verified_pairs >= 1


def test_scale_pp_stage_floor_builds_per_stage_p2p_from_stage_geometry() -> None:
    """Verify scale_pp_stage_floor constructs P2P per non-last stage inside loop."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    pp_degree = 4
    small_geom = dc_replace(
        bundle.geometry,
        num_layers=pp_degree,
        layer_types=("full_attention",) * pp_degree,
        ffn_kinds=("moe",) * pp_degree,
        n_moe_layers=pp_degree,
        n_dense_layers=0,
        mtp_layers=0,
    )
    par = rf.Parallel(tp=1, pp=pp_degree, ranks_per_chip=chip.cores_per_chip)
    par1 = dc_replace(par, pp=1)
    shape = StepShape(
        batch=0,
        rows_per_seq=0,
        context=0,
        state_writes=0,
        prefill_tokens=1024,
        prefix_hit_rate=0.5,
    )
    opts = FloorOptions(dtypes=bundle.dtypes, topology=rf.TOPOLOGIES["2x2x1"])
    pp_part = (1,) * pp_degree
    stage_sum_floor = scale_pp_stage_floor(
        small_geom, chip, par, (shape, opts), pp_part, reduce="sum"
    )
    uncached_rows = 512
    p2p_bytes = (
        float(uncached_rows * small_geom.hidden * small_geom.hc_mult)
        * ACTIVATION_BYTES_BF16
    )
    p2p_coll = make(
        "pp_p2p",
        "p2p",
        p2p_bytes,
        pp_degree,
        CollectiveConfig(algo=par.ar_algo, ranks_per_chip=chip.cores_per_chip),
    )
    p2p_mod = rf.ModuleCost(
        name="pp_p2p",
        hbm_bytes=0.0,
        fp8_flops=0.0,
        bf16_flops=0.0,
        collectives=(p2p_coll,),
        unique_collectives=((p2p_coll, 1),),
    )
    exp_serial_sum = 0.0
    exp_hard_sum = 0.0
    for stage_idx in range(pp_degree):
        stage_geom = stage_slice_geometry(small_geom, stage_idx, stage_idx + 1)
        mods = [
            m
            for m in pass_costs(
                stage_geom,
                par1,
                shape,
                bundle.dtypes,
                mxu_m_tile=chip.mxu_m_tile,
                mxu_lhs_rows_bf16=chip.mxu_lhs_rows_bf16,
                mxu_lhs_rows_fp8=chip.mxu_lhs_rows_fp8,
                chip=chip,
            )
            if (m.name != "embed" or stage_idx == 0)
            and (m.name != "lm_head" or stage_idx == pp_degree - 1)
        ]
        if stage_idx < pp_degree - 1:
            mods.append(p2p_mod)
        stage_floor = combine_modules(
            tuple(mods),
            chip,
            opts.collective_latency_s,
            topology=opts.topology,
            parallel=par,
        )
        exp_serial_sum += stage_floor.serial_estimate_s
        exp_hard_sum += stage_floor.hard_floor_s
    assert stage_sum_floor.serial_estimate_s == pytest.approx(exp_serial_sum, rel=1e-9)
    assert stage_sum_floor.hard_floor_s == pytest.approx(exp_hard_sum, rel=1e-9)


def test_uneven_pp_stage_memory_for_mixed_and_decode_pools() -> None:
    """Verify mixed and decode PP > 1 pools size against peak contiguous stage."""
    asym_cfg = _hybrid_layer_config(
        "qwen3_5_397b_fp8.json",
        ["full_attention"] * 3 + ["linear_attention"] * 5,
    )
    geometry = rf.from_hf_config(asym_cfg)
    dtypes = rf.dtypes_from_hf_config(asym_cfg)
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    par_pp2 = rf.Parallel(tp=2, dp=2, pp=2, moe="ep", ep=2, ranks_per_chip=2)
    scen = rf.TrafficScenario(
        name="uneven-pp-mixed-decode-memory",
        isl=8192,
        osl=1024,
        prefix_hit_rate=0.9,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(32,),
        kv_working_set_turns=32.0,
    )
    even_cap = max(1, math.ceil(geometry.num_layers / par_pp2.pp))
    ctx_full = scen.isl + scen.osl
    pp_part, _, _, _ = pp_stage_breakdowns(
        geometry,
        dtypes,
        par_pp2,
        (ctx_full, 1),
        options=PpStageOptions(max_stage_layers=even_cap),
        chip=chip,
    )
    per_stage_c1 = pp_stage_per_stage_breakdowns(
        geometry, dtypes, par_pp2, (ctx_full, 1), pp_part, chip=chip
    )
    stage_w_max = max(bd.weights for bd in per_stage_c1)
    stage_st_per_seq = max(bd.state for bd in per_stage_c1)
    stage_kv_tok, stage_fix_kv = pp_stage_kv_parts(
        geometry, dtypes, par_pp2, (pp_part, ctx_full), chip=chip
    )
    uniform_kv_tok, _ = kv_bytes_per_core_parts(
        geometry, dtypes, par_pp2, ctx_full, chip=chip
    )
    assert stage_kv_tok > 1.5 * uniform_kv_tok

    mixed_plan = rf.solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scen,
        SolveOptions(mode="mixed", max_chips=8, topologies=(topo,)),
    )
    mixed_pt = next(
        pt
        for pt in mixed_plan.candidates
        if pt.decode_pool.tp == par_pp2.tp
        and pt.decode_pool.dp == par_pp2.dp
        and pt.decode_pool.pp == par_pp2.pp
        and pt.decode_pool.ep == par_pp2.ep
    )
    rb = mixed_pt.decode_pool.resident_batch_cap
    assert rb is not None
    ws_batch = max(1, math.ceil(scen.concurrencies[0] / par_pp2.dp))
    exp_cap_tok, exp_hit = kv_capacity_and_hit_rate(
        geometry,
        dtypes,
        par_pp2,
        rb,
        KvFitInput(
            working_set_batch=ws_batch,
            ctx_full=ctx_full,
            hbm_limit_b=float(chip.hbm_bytes),
            w_base_b=stage_w_max,
            b_kv_phys_core=stage_kv_tok,
            offload_b_per_core=0.0,
            prefix_hit_rate=scen.prefix_hit_rate,
            kv_working_set_turns=scen.kv_working_set_turns,
            fixed_kv_per_seq_bytes=stage_fix_kv,
            state_per_seq_bytes=stage_st_per_seq,
        ),
        chip=chip,
    )
    assert mixed_pt.kv_cache_capacity_tokens == int(exp_cap_tok)
    assert mixed_pt.effective_prefix_hit_rate == pytest.approx(exp_hit, abs=1e-9)

    disagg_pools_plan = rf.solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scen,
        SolveOptions(
            mode="disagg", max_chips=8, topologies=(topo,), include_pairs=False
        ),
    )
    dec_rec = next(
        rec
        for rec in disagg_pools_plan.decode_pools
        if rec.pool.tp == par_pp2.tp
        and rec.pool.dp == par_pp2.dp
        and rec.pool.pp == par_pp2.pp
        and rec.pool.ep == par_pp2.ep
    )
    assert dec_rec.kv_cache_capacity_tokens == int(exp_cap_tok)
    assert dec_rec.effective_prefix_hit_rate == pytest.approx(exp_hit, abs=1e-9)


def test_multi_instance_mixed_and_crossover_sweep() -> None:
    """Verify multi-instance mixed enumeration, Nx reference parsing, and sweep."""
    config = load_locked_config("qwen3_5_397b_fp8.json")
    geometry = rf.from_hf_config(config)
    dtypes = rf.dtypes_from_hf_config(config)
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    expected_instances = 2
    scenario = rf.TrafficScenario(
        name="multi-inst-mixed",
        isl=4096,
        osl=512,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(32,),
        kv_working_set_turns=1.0,
    )
    serving_plan = rf.solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=8, topologies=(topo,)),
    )
    two_inst = [
        pt
        for pt in serving_plan.candidates
        if pt.decode_pool.instances == expected_instances
    ]
    assert two_inst
    expected_chips = 8
    assert all(pt.total_chips == expected_chips for pt in two_inst)
    assert serving_plan.sweep_candidates
    assert serving_plan.winner_prefix_hit_range is not None
    lo, hi = serving_plan.winner_prefix_hit_range
    assert 0.0 <= lo <= hi <= 1.0

    parsed = rf.parse_layout("2x TP8 x EP8")
    assert parsed["decode"]["instances"] == expected_instances
    ref_rep = rf.reference_layout_report(serving_plan, "2x TP8 x EP8", "")
    target_conc = 32
    expected_tp_ep = 8
    assert ref_rep["found"] is True
    assert ref_rep["concurrency"] == target_conc
    ordered_top = rf.ordered_candidates_by_concurrency(serving_plan, top_k=5).get(
        target_conc, ()
    )
    expected_in_top = any(
        pt.decode_pool.instances == expected_instances
        and pt.decode_pool.tp == expected_tp_ep
        and pt.decode_pool.ep == expected_tp_ep
        for pt in ordered_top
    )
    assert ref_rep["family_in_ordered_top_k"] is expected_in_top
    if expected_in_top:
        assert isinstance(ref_rep["ordered_family_peer"], str)
    else:
        assert ref_rep["ordered_family_peer"] is None
    assert "bound_tpot_ms" in ref_rep

    assert serving_plan.recommended is not None
    rec_pool = serving_plan.recommended.decode_pool
    rec_prefix = f"{rec_pool.instances}x " if rec_pool.instances > 1 else ""
    rec_spec = f"{rec_prefix}{rf.format_parallelism(dc_asdict(rec_pool))}"
    rec_ref = rf.reference_layout_report(serving_plan, rec_spec, "")
    assert rec_ref["found"] is True
    assert rec_ref["family_in_ordered_top_k"] is True
    assert isinstance(rec_ref["ordered_family_peer"], str)

    rejected = rf.explain_layout_rejection(
        geometry,
        rf.parse_layout("4x TP8 x EP8"),
        (topo,),
        SolveOptions(mode="mixed", max_chips=8, topologies=(topo,)),
    )
    assert "exceeds max_chips=8" in rejected


@pytest.mark.parametrize("fixture_name", list(LOCKED_FIXTURE_FILES))
def test_crossover_exact_bit_identity_tie_break_and_open_loop(
    fixture_name: str,
) -> None:
    """Verify bounded crossover matches deterministic order and seed invariance."""
    bundle = load_locked_bundle(fixture_name)
    geometry = bundle.geometry
    dtypes = bundle.dtypes
    chip = rf.CHIPS["tpu7x"]
    topo_1 = rf.TOPOLOGIES["2x2x1"]
    topo_2 = rf.TOPOLOGIES["2x2x2"]

    regimes: tuple[
        tuple[
            str, float | None, float | None, float | None, float, int | None, rf.SortBy
        ],
        ...,
    ] = (
        ("no-slo-closed", None, None, 0.0, 1.0, None, "throughput"),
        ("tight-slo-think", 250.0, 30.0, 2.0, 1.0, None, "throughput"),
        ("open-loop-spec", None, 40.0, None, 3.0, 3, "throughput"),
        ("interactivity-sort", 500.0, None, 0.0, 1.0, None, "interactivity"),
    )
    for (
        label,
        ttft_slo,
        tpot_slo,
        think_s,
        accept_len,
        spec_tokens,
        sort_by,
    ) in regimes:
        scenario = rf.TrafficScenario(
            name=f"xover-{label}",
            isl=4096,
            osl=256,
            prefix_hit_rate=0.5,
            accept_len=accept_len,
            spec_tokens=spec_tokens,
            think_time_s=think_s,
            concurrencies=(16,),
            kv_working_set_turns=1.0,
            ttft_slo_ms=ttft_slo,
            tpot_slo_ms=tpot_slo,
        )
        serving_plan = rf.solve_serving_plan(
            geometry,
            dtypes,
            chip,
            scenario,
            SolveOptions(
                mode="auto",
                max_chips=8,
                topologies=(topo_1, topo_2),
                include_pairs=True,
                sort_by=sort_by,
            ),
        )
        assert serving_plan.recommended is not None
        cands = (
            serving_plan.sweep_candidates
            if serving_plan.sweep_candidates
            else serving_plan.candidates
        )
        win_range, xover = rf.sweep_prefix_hit_crossovers(
            geometry,
            dtypes,
            chip,
            serving_plan,
            topologies=(topo_1, topo_2),
        )
        reversed_plan = dc_replace(
            serving_plan,
            sweep_candidates=tuple(reversed(cands)),
            frontier=(),
        )
        assert rf.sweep_prefix_hit_crossovers(
            geometry,
            dtypes,
            chip,
            reversed_plan,
            topologies=(topo_1, topo_2),
        ) == (win_range, xover)
        weakest_cand = min(cands, key=lambda pt: pt.output_throughput_per_chip)
        weak_seed_plan = dc_replace(
            serving_plan,
            recommended=weakest_cand,
            frontier=(),
        )
        _weak_win_range, weak_xover = rf.sweep_prefix_hit_crossovers(
            geometry,
            dtypes,
            chip,
            weak_seed_plan,
            topologies=(topo_1, topo_2),
        )
        assert weak_xover == xover
        assert win_range is None or (0.0 <= win_range[0] <= win_range[1] <= 1.0)
        assert xover is None or (0.0 <= xover <= 1.0)


def test_crossover_setup_preserves_residual_mode() -> None:
    """Verify setup_crossover_sweep preserves residual mode in reconstructed plans."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    scenario = rf.TrafficScenario(
        name="residual-preserve",
        isl=4096,
        osl=256,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=4, topologies=(topo,)),
    )
    assert plan.candidates
    sample_point = plan.candidates[0]
    sp_pool = dc_replace(sample_point.decode_pool, residual="sp")
    sp_point = dc_replace(sample_point, decode_pool=sp_pool)
    _pools, eval_ctx = rf_crossover.setup_crossover_sweep(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        (sp_point,),
        topologies=(topo,),
    )
    assert eval_ctx.pool_plans
    assert eval_ctx.pool_plans[0][1].residual == "sp"


def test_ruled_out_reference_layout_report_preserves_rejected_by() -> None:
    """Verify ruled-out reference_layout_report sets rejected_by cleanly."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    impossible_scen = rf.TrafficScenario(
        name="ruled-out-ref",
        isl=4096,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(16,),
        kv_working_set_turns=1.0,
        tpot_slo_ms=0.001,
    )
    ruled_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        impossible_scen,
        SolveOptions(mode="mixed", max_chips=4, topologies=(topo,)),
    )
    assert ruled_plan.ruled_out_candidates
    sample_ruled = ruled_plan.ruled_out_candidates[0]
    ruled_spec = rf.format_parallelism(dc_asdict(sample_ruled.decode_pool))
    ruled_rep = rf.reference_layout_report(ruled_plan, ruled_spec, "")
    assert ruled_rep["found"] is True
    assert ruled_rep["ruled_out"] is True
    assert ruled_rep["rejected_by"] != ""
    assert "rejection_reason" not in ruled_rep


def test_prune_sweep_candidates_dominance_and_sweep_equivalence() -> None:
    """Verify prune_sweep_candidates removes dominated layouts safely."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    max_chips_budget = 8
    conc_target = 16
    alt_cap_fallback = 2
    chips_multiplier = 2
    scen = rf.TrafficScenario(
        name="prune-dominance",
        isl=4096,
        osl=512,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(conc_target,),
        kv_working_set_turns=1.0,
        ttft_slo_ms=500.0,
    )
    plan_auto = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen,
        SolveOptions(
            mode="auto",
            max_chips=max_chips_budget,
            topologies=(topo,),
            include_pairs=True,
        ),
    )
    assert (
        rf.prune_sweep_candidates(bundle.geometry, bundle.dtypes, chip, scen, ()) == ()
    )
    assert rf.prune_sweep_candidates(
        bundle.geometry, bundle.dtypes, chip, scen, plan_auto.candidates[:1]
    ) == tuple(plan_auto.candidates[:1])

    mix_base = next(pt for pt in plan_auto.candidates if pt.mode == "mixed")
    mix_worse = dc_replace(
        mix_base,
        output_throughput_per_chip=mix_base.output_throughput_per_chip * 0.5,
    )
    dp_inst = max(1, mix_base.decode_pool.instances * max(1, mix_base.decode_pool.dp))
    base_res = (
        mix_base.decode_pool.resident_batch_cap
        if mix_base.decode_pool.resident_batch_cap is not None
        else max(1, math.ceil(mix_base.concurrency / dp_inst))
    )
    alt_cap = alt_cap_fallback if base_res == 1 else 1
    mix_diff_cap = dc_replace(
        mix_base,
        decode_pool=dc_replace(mix_base.decode_pool, resident_batch_cap=alt_cap),
    )
    assert rf.prune_sweep_candidates(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen,
        (mix_worse, mix_base, mix_diff_cap),
    ) == (mix_base, mix_diff_cap)

    dis_base = next(pt for pt in plan_auto.candidates if pt.mode == "disagg")
    dis_dom = dc_replace(dis_base, total_chips=dis_base.total_chips * chips_multiplier)
    dis_faster = dc_replace(dis_base, est_tpot_ms=dis_base.est_tpot_ms * 0.5)
    assert rf.prune_sweep_candidates(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen,
        (dis_dom, dis_base, dis_faster),
    ) == (dis_base, dis_faster)

    pruned = rf.prune_sweep_candidates(
        bundle.geometry, bundle.dtypes, chip, scen, plan_auto.candidates
    )
    assert pruned
    assert len(pruned) <= len(plan_auto.candidates)
    orig_pos = {id(pt): idx for idx, pt in enumerate(plan_auto.candidates)}
    kept_positions = [orig_pos[id(pt)] for pt in pruned]
    assert kept_positions == sorted(kept_positions)
    assert rf.sweep_prefix_hit_crossovers(
        bundle.geometry,
        bundle.dtypes,
        chip,
        dc_replace(plan_auto, sweep_candidates=plan_auto.candidates),
        topologies=(topo,),
    ) == rf.sweep_prefix_hit_crossovers(
        bundle.geometry,
        bundle.dtypes,
        chip,
        dc_replace(plan_auto, sweep_candidates=pruned),
        topologies=(topo,),
    )


def test_crossover_pp_mixed_splits_prefill_tokens_matching_solver() -> None:
    """Verify crossover PP>1 mixed step splits prefill tokens matching solver."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x2"]
    scenario = rf.TrafficScenario(
        name="crossover-pp-mixed-split",
        isl=4096,
        osl=256,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=8, topologies=(topo,)),
    )
    pp_degree = 2
    target = next(
        pt
        for pt in plan.candidates
        if pt.mode == "mixed"
        and pt.decode_pool.pp == pp_degree
        and pt.decode_pool.dp == 1
        and pt.decode_pool.pp_layer_partition is None
    )
    parallel = pool_to_parallel(target.decode_pool)
    shape = rf.StepShape(
        batch=8,
        rows_per_seq=1,
        context=scenario.isl + scenario.osl // 2,
        state_writes=1,
        prefill_tokens=scenario.isl,
        prefix_hit_rate=scenario.prefix_hit_rate,
    )
    pools, eval_ctx = rf_crossover.setup_crossover_sweep(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        (target,),
        activation_model=plan.activation_model,
        collective_latency_s=plan.collective_latency_s,
        topologies=(topo,),
    )
    assert pools.mix_meta
    crossover_s = eval_ctx.compute_mix_sf(
        rf_crossover.MixedStepQuery(
            pool_id=pools.mix_meta[0].decode_pool_id,
            resident_batch=shape.batch,
            prefill_tokens=shape.prefill_tokens,
            prefix_hit_rate=shape.prefix_hit_rate,
            chunk_tokens=shape.prefill_tokens,
            shared_prefix_tokens=0,
        )
    )
    plan_mb = pp_microbatch_plan(shape.batch, parallel.pp)
    mb_shape = pp_microbatch_shape(shape, plan_mb[0][0], sum(c for _, c in plan_mb))
    assert sum(c for _, c in plan_mb) == parallel.pp
    assert mb_shape.prefill_tokens < shape.prefill_tokens
    floor_opts = FloorOptions(
        dtypes=bundle.dtypes,
        collective_latency_s=plan.collective_latency_s,
        topology=topo,
        activation_model=plan.activation_model,
    )
    stage_sf = scale_pp_stage_floor(
        bundle.geometry,
        chip,
        parallel,
        (mb_shape, floor_opts),
        balanced_pp_partition(bundle.geometry.num_layers, parallel.pp),
        reduce="max",
        spec_k=0,
    )
    expected_s, _ = pp_cycle_serial(
        plan_mb,
        parallel.pp,
        lambda _rows: stage_sf,
        lambda _rows: stage_sf,
    )
    assert crossover_s == pytest.approx(expected_s, rel=1e-9)


def test_crossover_unknown_topology_and_mixed_concurrency_rejection() -> None:
    """Verify unknown topology raises ValueError and concurrency cap is explained."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    geometry = bundle.geometry
    dtypes = bundle.dtypes
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    scenario = rf.TrafficScenario(
        name="unknown-topo-check",
        isl=4096,
        osl=512,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(32,),
        kv_working_set_turns=1.0,
    )
    serving_plan = rf.solve_serving_plan(
        geometry,
        dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=4, topologies=(topo,)),
    )
    assert serving_plan.candidates
    sample_point = serving_plan.candidates[0]
    bad_pool = dc_replace(sample_point.decode_pool, topology="9x9x9")
    bad_point = dc_replace(sample_point, decode_pool=bad_pool)
    with pytest.raises(ValueError, match="Unknown topology '9x9x9'") as exc_info:
        rf_crossover.setup_crossover_sweep(
            geometry,
            dtypes,
            chip,
            scenario,
            (bad_point,),
            activation_model=serving_plan.activation_model,
            collective_latency_s=serving_plan.collective_latency_s,
            topologies=(topo,),
        )
    assert "2x2x1" in str(exc_info.value)

    rejected = rf.explain_layout_rejection(
        geometry,
        rf.parse_layout("2x TP8 x EP8"),
        (topo,),
        SolveOptions(mode="mixed", max_chips=8, topologies=(topo,)),
        concurrencies=(1,),
    )
    assert "exceeds max concurrency 1" in rejected

    # Disaggregated explicit Nx instance counts and complete-pin chip budgets.
    disagg_pinned_opts = SolveOptions(
        mode="auto",
        prefill_topology="2x2x1",
        decode_topology="2x2x1",
        pd_ratio=(1, 1),
        topologies=(topo,),
    )
    rej_mixed_pin = rf.explain_layout_rejection(
        geometry,
        rf.parse_layout("3x TP8 x EP8"),
        (topo,),
        disagg_pinned_opts,
        concurrencies=(8,),
    )
    assert "exceeds max_chips=8" in rej_mixed_pin

    rej_disagg_ratio = rf.explain_layout_rejection(
        geometry,
        rf.parse_layout("P: 2x TP8 x EP8 / D: 2x TP8 x EP8"),
        (topo,),
        disagg_pinned_opts,
        concurrencies=(8,),
    )
    assert "conflicts with --pd 1:1" in rej_disagg_ratio

    rej_disagg_budget = rf.explain_layout_rejection(
        geometry,
        rf.parse_layout("P: 2x TP8 x EP8 / D: 2x TP8 x EP8"),
        (topo,),
        SolveOptions(
            mode="disagg", max_chips=12, include_pairs=True, topologies=(topo,)
        ),
        concurrencies=(8,),
    )
    assert "exceeding max_chips=12" in rej_disagg_budget


def test_crossover_osl_one_and_pp_mixed_scaling_and_no_slo_pruning() -> None:
    """Verify osl=1 p_mix=0, PP>1 pp_factor, and no-SLO crossover determinism."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo_4c = rf.TOPOLOGIES["2x2x1"]
    scen_osl1 = rf.TrafficScenario(
        name="osl1-crossover",
        isl=4096,
        osl=1,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
    )
    plan_osl1 = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen_osl1,
        SolveOptions(mode="mixed", max_chips=4, topologies=(topo_4c,)),
    )
    assert plan_osl1.candidates
    pools_osl1, ctx_osl1 = rf_crossover.setup_crossover_sweep(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen_osl1,
        plan_osl1.candidates[:2],
        topologies=(topo_4c,),
    )
    meta_osl1 = pools_osl1.mix_meta[0]
    dec_batch = meta_osl1.d_pool.resident_batch_cap or 1
    dec_s, _ = ctx_osl1.get_dec_sf(meta_osl1.decode_pool_id, dec_batch)
    assert plan_osl1.candidates[0].est_interactivity_tok_s == pytest.approx(
        1.0 / dec_s, rel=1e-6
    )
    win_range_osl1, _xover_osl1 = rf.sweep_prefix_hit_crossovers(
        bundle.geometry,
        bundle.dtypes,
        chip,
        plan_osl1,
        topologies=(topo_4c,),
    )
    assert win_range_osl1 is not None

    # PP > 1 mixed sweep includes pp_factor on prefill service time.
    topo_8c = rf.TOPOLOGIES["2x2x2"]
    scen_pp = rf.TrafficScenario(
        name="pp-mixed-crossover",
        isl=8192,
        osl=128,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
    )
    plan_pp = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen_pp,
        SolveOptions(mode="mixed", max_chips=8, topologies=(topo_8c,)),
    )
    expected_pp = 2
    pp2_cands = tuple(c for c in plan_pp.candidates if c.decode_pool.pp == expected_pp)
    assert pp2_cands
    pp2_subset = pp2_cands[:2]
    pp2_best = max(pp2_subset, key=lambda pt: pt.output_throughput_per_chip)
    win_range_pp, _xover_pp = rf.sweep_prefix_hit_crossovers(
        bundle.geometry,
        bundle.dtypes,
        chip,
        dc_replace(
            plan_pp,
            recommended=pp2_best,
            sweep_candidates=pp2_subset,
            frontier=pp2_subset,
        ),
        topologies=(topo_8c,),
    )
    assert win_range_pp is not None

    # No-SLO branch-and-bound pruning stays invariant under candidate order and seeds.
    dense_geom = dc_replace(
        bundle.geometry,
        num_experts=0,
        top_k=0,
        n_moe_layers=0,
        n_dense_layers=bundle.geometry.num_layers,
        ffn_kinds=("dense",) * bundle.geometry.num_layers,
    )
    scen_dense = rf.TrafficScenario(
        name="no-slo-prune",
        isl=4096,
        osl=512,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(32,),
        kv_working_set_turns=1.0,
    )
    plan_dense = rf.solve_serving_plan(
        dense_geom,
        bundle.dtypes,
        chip,
        scen_dense,
        SolveOptions(mode="mixed", max_chips=4, topologies=(topo_4c,)),
    )
    assert plan_dense.candidates
    assert plan_dense.winner_prefix_hit_range is not None
    assert rf.sweep_prefix_hit_crossovers(
        dense_geom,
        bundle.dtypes,
        chip,
        dc_replace(
            plan_dense,
            sweep_candidates=tuple(reversed(plan_dense.candidates)),
            frontier=(),
        ),
        topologies=(topo_4c,),
    ) == (plan_dense.winner_prefix_hit_range, plan_dense.prefix_hit_crossover_rate)
    weak_dense = min(
        plan_dense.candidates, key=lambda pt: pt.output_throughput_per_chip
    )
    _win_dense_weak, xover_dense_weak = rf.sweep_prefix_hit_crossovers(
        dense_geom,
        bundle.dtypes,
        chip,
        dc_replace(
            plan_dense,
            sweep_candidates=tuple(reversed(plan_dense.candidates)),
            recommended=weak_dense,
            frontier=(),
        ),
        topologies=(topo_4c,),
    )
    assert xover_dense_weak == plan_dense.prefix_hit_crossover_rate


def _assert_crossover_matches_plan_points(
    bundle: LockedBundle,
    chip: rf.ChipSpec,
    plan: rf.ServingPlan,
) -> tuple[int, int]:
    """Assert crossover candidate scores match solver ParetoPoints at base hit rate."""
    scenario = plan.scenario
    cands = plan.sweep_candidates or plan.candidates
    pools, eval_ctx = rf_crossover.setup_crossover_sweep(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        cands,
        activation_model=plan.activation_model,
        collective_latency_s=plan.collective_latency_s,
        sort_by=plan.sort_by,
    )
    rel_tol = 1e-6
    scored = rf_crossover.evaluate_crossover_candidates_detailed_at_hit_rate(
        scenario.prefix_hit_rate, pools, eval_ctx
    )
    assert len(scored) == len(cands)
    mix_count = 0
    dis_count = 0
    for tput, inter, _est_ttft_ms, _neg_chips, point, _verdict in scored:
        assert tput == pytest.approx(point.output_throughput_per_chip, rel=rel_tol)
        assert inter == pytest.approx(point.est_interactivity_tok_s, rel=rel_tol)
        if point.mode == "mixed":
            mix_count += 1
        else:
            dis_count += 1
    return (mix_count, dis_count)


def test_crossover_sweep_parity_across_mixed_spec_pp_and_disagg_offload() -> None:
    """Verify crossover matches solver on closed-loop spec, PP>1, and offload."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    coding_scen = rf.TrafficScenario(
        name="crossover-coding-parity",
        isl=8192,
        osl=512,
        prefix_hit_rate=0.92,
        accept_len=3.0,
        spec_tokens=3,
        think_time_s=5.0,
        concurrencies=(16,),
        kv_working_set_turns=1.0,
    )
    coding_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        coding_scen,
        SolveOptions(mode="auto", max_chips=32),
    )
    assert coding_plan.winner_prefix_hit_range is not None
    mix_count, _ = _assert_crossover_matches_plan_points(bundle, chip, coding_plan)
    assert mix_count > 0

    disagg_offload_scen = rf.TrafficScenario(
        name="crossover-disagg-offload-parity",
        isl=4096,
        osl=512,
        prefix_hit_rate=0.9,
        accept_len=3.0,
        spec_tokens=3,
        think_time_s=2.0,
        concurrencies=(64,),
        kv_working_set_turns=8.0,
        kv_offload_gb=64.0,
    )
    disagg_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        disagg_offload_scen,
        SolveOptions(
            mode="disagg",
            max_chips=16,
            topologies=(rf.TOPOLOGIES["2x2x1"], rf.TOPOLOGIES["2x2x2"]),
            include_pairs=True,
        ),
    )
    assert disagg_plan.winner_prefix_hit_range is not None
    _, dis_count = _assert_crossover_matches_plan_points(bundle, chip, disagg_plan)
    assert dis_count > 0
    assert any(
        pt.decode_effective_prefix_hit_rate < pt.effective_prefix_hit_rate
        for pt in disagg_plan.candidates
    )


def test_scale_pp_stage_floor_rejects_mismatched_partition_length() -> None:
    """scale_pp_stage_floor fails closed when len(pp_part) disagrees with pp."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    shape = StepShape(batch=1, rows_per_seq=1, context=1024)
    opts = FloorOptions(dtypes=bundle.dtypes, topology=rf.TOPOLOGIES["2x2x1"])
    total_layers = bundle.geometry.num_layers
    half_layers = total_layers // 2
    bad_cases = (
        (rf.Parallel(tp=2, pp=2, moe="ep", ep=2), (total_layers,)),
        (
            rf.Parallel(tp=2, pp=1, moe="ep", ep=2),
            (half_layers, total_layers - half_layers),
        ),
        (rf.Parallel(tp=2, pp=2, moe="ep", ep=2), ()),
    )
    for par, bad_part in bad_cases:
        with pytest.raises(ValueError, match="Invalid pp_part"):
            rf.scale_pp_stage_floor(bundle.geometry, chip, par, (shape, opts), bad_part)


def test_mixed_and_disagg_think_loops_include_pcie_offload_and_dcn_transfer() -> None:
    """Think-time loops account for host PCIe offload and DCN KV transfer."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]

    scen_offload = rf.TrafficScenario(
        name="think-loop-offload",
        isl=16384,
        osl=16,
        prefix_hit_rate=0.95,
        accept_len=1.0,
        think_time_s=5.0,
        concurrencies=(64,),
        kv_working_set_turns=40.0,
        kv_offload_gb=128.0,
    )
    fast_pcie = dc_replace(chip, pcie_bw=1.0e14, dcn_bw=1.0e14)
    slow_pcie = dc_replace(chip, pcie_bw=2.0e8, dcn_bw=1.0e14)
    mixed_opts = SolveOptions(mode="mixed", max_chips=4, topologies=(topo,))
    mixed_fast = rf.solve_serving_plan(
        bundle.geometry, bundle.dtypes, fast_pcie, scen_offload, mixed_opts
    )
    mixed_slow = rf.solve_serving_plan(
        bundle.geometry, bundle.dtypes, slow_pcie, scen_offload, mixed_opts
    )
    assert mixed_fast.candidates
    assert mixed_slow.candidates
    slow_mixed_map = {_pair_shape_key(pt): pt for pt in mixed_slow.candidates}
    mixed_jumps = 0
    for fast_pt in mixed_fast.candidates:
        slow_pt = slow_mixed_map.get(_pair_shape_key(fast_pt))
        if slow_pt is None:
            continue
        fast_rb = fast_pt.decode_pool.resident_batch_cap or 0
        slow_rb = slow_pt.decode_pool.resident_batch_cap or 0
        if slow_pt.est_ttft_ms > fast_pt.est_ttft_ms * 1.5 and slow_rb > fast_rb:
            mixed_jumps += 1
    assert mixed_jumps >= 1

    disagg_opts = SolveOptions(
        mode="disagg",
        max_chips=8,
        topologies=(topo,),
        prefill_topology="2x2x1",
        decode_topology="2x2x1",
        pd_ratio=(1, 1),
        include_pairs=True,
    )
    disagg_fast_pcie = rf.solve_serving_plan(
        bundle.geometry, bundle.dtypes, fast_pcie, scen_offload, disagg_opts
    )
    disagg_slow_pcie = rf.solve_serving_plan(
        bundle.geometry, bundle.dtypes, slow_pcie, scen_offload, disagg_opts
    )
    slow_disagg_pcie_map = {
        _pair_shape_key(pt): pt for pt in disagg_slow_pcie.candidates
    }
    disagg_pcie_jumps = 0
    for fast_pt in disagg_fast_pcie.candidates:
        slow_pt = slow_disagg_pcie_map.get(_pair_shape_key(fast_pt))
        if slow_pt is None:
            continue
        fast_rb = fast_pt.decode_pool.resident_batch_cap or 0
        slow_rb = slow_pt.decode_pool.resident_batch_cap or 0
        if slow_pt.est_ttft_ms > fast_pt.est_ttft_ms * 1.5 and slow_rb > fast_rb:
            disagg_pcie_jumps += 1
    assert disagg_pcie_jumps >= 1

    scen_dcn = rf.TrafficScenario(
        name="think-loop-dcn",
        isl=8192,
        osl=16,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=5.0,
        concurrencies=(64,),
        kv_working_set_turns=1.0,
    )
    fast_dcn = dc_replace(chip, dcn_bw=1.0e14)
    slow_dcn = dc_replace(chip, dcn_bw=1.0e8)
    disagg_fast_dcn = rf.solve_serving_plan(
        bundle.geometry, bundle.dtypes, fast_dcn, scen_dcn, disagg_opts
    )
    disagg_slow_dcn = rf.solve_serving_plan(
        bundle.geometry, bundle.dtypes, slow_dcn, scen_dcn, disagg_opts
    )
    slow_disagg_dcn_map = {_pair_shape_key(pt): pt for pt in disagg_slow_dcn.candidates}
    disagg_dcn_jumps = 0
    for fast_pt in disagg_fast_dcn.candidates:
        slow_pt = slow_disagg_dcn_map.get(_pair_shape_key(fast_pt))
        if slow_pt is None:
            continue
        fast_rb = fast_pt.decode_pool.resident_batch_cap or 0
        slow_rb = slow_pt.decode_pool.resident_batch_cap or 0
        if slow_pt.est_ttft_ms > fast_pt.est_ttft_ms * 1.5 and slow_rb > fast_rb:
            disagg_dcn_jumps += 1
    assert disagg_dcn_jumps >= 1


@pytest.mark.parametrize(
    ("fixture_name", "expected_layers"),
    [
        ("qwen3_5_397b_fp8.json", 60),
        ("glm_5_2_fp8.json", 78),
    ],
)
def test_bound_ttft_ms_without_pp_part_matches_solve_hbm_dp_partition(
    fixture_name: str,
    expected_layers: int,
) -> None:
    """Unbound PP > 1 TTFT bounds match solve_serving_plan HBM-DP partition."""
    bundle = load_locked_bundle(fixture_name)
    assert bundle.geometry.num_layers == expected_layers
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x2"]
    pref_par = rf.Parallel(
        tp=1,
        pp=8,
        pcp=2,
        ep=2,
        moe="ep",
        ranks_per_chip=topo.cores_per_chip,
    )
    scen = rf.TrafficScenario(
        name="pp8-hbm-dp-bound",
        isl=4096,
        osl=128,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
    )
    disagg_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen,
        SolveOptions(
            mode="disagg",
            max_chips=topo.num_chips * 2,
            topologies=(topo,),
            include_pairs=False,
        ),
    )
    matching_rec = next(
        rec
        for rec in disagg_plan.prefill_pools
        if rec.pool.tp == pref_par.tp
        and rec.pool.dp == pref_par.dp
        and rec.pool.pp == pref_par.pp
        and rec.pool.pcp == pref_par.pcp
        and rec.pool.ep == pref_par.ep
    )
    solved_part = matching_rec.pool.pp_layer_partition
    assert solved_part is not None
    assert len(set(solved_part)) > 1
    assert matching_rec.ttft_floor_ms is not None

    unbound_ttft = rf.bound_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen,
        prefill_par=pref_par,
        prefill_topo=topo,
    )
    explicit_ttft = rf.bound_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen,
        prefill_par=pref_par,
        prefill_topo=topo,
        pp_part=solved_part,
    )
    unbound_env = rf.envelope_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen,
        prefill_par=pref_par,
        prefill_topo=topo,
    )
    explicit_env = rf.envelope_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen,
        prefill_par=pref_par,
        prefill_topo=topo,
        pp_part=solved_part,
    )
    assert unbound_ttft == pytest.approx(explicit_ttft, rel=1e-9)
    assert unbound_ttft == pytest.approx(matching_rec.ttft_floor_ms, rel=1e-9)
    assert unbound_env == pytest.approx(explicit_env, rel=1e-9)


def test_pp_steady_state_batch_cap_includes_last_stage_mtp_kv() -> None:
    """_steady_state_batch_cap_phys includes last-stage MTP KV when spec_k > 0."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    assert bundle.geometry.mtp_layers > 0
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x2"]
    par = rf.Parallel(
        tp=4,
        pp=4,
        ep=4,
        moe="ep",
        ranks_per_chip=topo.cores_per_chip,
    )
    max_conc = 4096
    scen_spec = rf.TrafficScenario(
        name="pp4-mtp-cap",
        isl=16384,
        osl=1024,
        prefix_hit_rate=0.0,
        accept_len=2.0,
        think_time_s=0.0,
        concurrencies=(max_conc,),
        kv_working_set_turns=1.0,
        spec_tokens=2,
    )
    hbm_limit_b = float(chip.hbm_bytes)
    eval_ctx_spec = _SolveContext(
        geometry=bundle.geometry,
        dtypes=bundle.dtypes,
        chip=chip,
        scenario=scen_spec,
        mode="disagg",
        max_chips=topo.num_chips,
        max_instances=None,
        hbm_reserve_gb=0.0,
        hbm_limit_b=hbm_limit_b,
        hbm_limit_gb=hbm_limit_b / UNIT_GIGA,
        effective_accept_len=2.0,
        spec_k=2,
        ctx_full=scen_spec.isl + scen_spec.osl,
        ctx_mid=scen_spec.isl + scen_spec.osl // 2,
        eff_isl=scen_spec.isl,
        n_chunks=max(1, scen_spec.isl // scen_spec.prefill_chunk),
        c_max=max_conc,
    )
    eval_ctx_no_spec = dc_replace(eval_ctx_spec, spec_k=0, effective_accept_len=1.0)
    pp_part = (15, 15, 15, 15)
    cap_spec = _steady_state_batch_cap_phys(eval_ctx_spec, par, pp_part)
    cap_no_spec = _steady_state_batch_cap_phys(eval_ctx_no_spec, par, pp_part)

    per_stage = pp_stage_per_stage_breakdowns(
        bundle.geometry,
        bundle.dtypes,
        par,
        (0, 1),
        pp_part,
        options=PpStageOptions(include_mtp_kv=True),
        chip=chip,
    )
    par1 = dc_replace(par, pp=1)
    expected_cap = eval_ctx_spec.c_max
    avg_priv_toks = float(scen_spec.isl) + float(scen_spec.osl - 1) / 2.0
    pos = 0
    for stage_idx, layer_count in enumerate(pp_part):
        end_idx = pos + layer_count
        stage_geom = stage_slice_geometry(bundle.geometry, pos, end_idx)
        if stage_idx == len(pp_part) - 1:
            stage_geom = dc_replace(stage_geom, mtp_layers=bundle.geometry.mtp_layers)
        stage_bd = per_stage[stage_idx]
        kv_tok_b, _ = kv_bytes_per_core_parts(
            stage_geom,
            bundle.dtypes,
            par1,
            0,
            physical=False,
            include_mtp_kv=True,
            chip=chip,
        )
        stage_cap = math.floor(
            (eval_ctx_spec.hbm_limit_b - stage_bd.weights)
            / (stage_bd.state + avg_priv_toks * kv_tok_b)
        )
        expected_cap = min(expected_cap, stage_cap)
        pos = end_idx

    assert expected_cap < cap_no_spec
    assert cap_spec == expected_cap

    disagg_plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen_spec,
        SolveOptions(
            mode="disagg",
            max_chips=topo.num_chips * 2,
            topologies=(topo,),
            include_pairs=False,
        ),
    )
    dec_rec = next(
        rec
        for rec in disagg_plan.decode_pools
        if rec.pool.tp == par.tp
        and rec.pool.pp == par.pp
        and rec.pool.ep == par.ep
        and rec.pool.kv_split == par.kv_split
    )
    assert dec_rec.pool.physical_batch_cap == expected_cap

    draft_spec = rf.DraftSpec(
        kind="dspark",
        num_layers=1,
        layer_kind="full_attention",
    )
    geom_draft_mtp0 = dc_replace(bundle.geometry, draft=draft_spec, mtp_layers=0)
    geom_draft_mtp1 = dc_replace(bundle.geometry, draft=draft_spec, mtp_layers=1)
    cap_draft_mtp0 = _steady_state_batch_cap_phys(
        dc_replace(eval_ctx_spec, geometry=geom_draft_mtp0), par, pp_part
    )
    cap_draft_mtp1 = _steady_state_batch_cap_phys(
        dc_replace(eval_ctx_spec, geometry=geom_draft_mtp1), par, pp_part
    )
    assert cap_draft_mtp1 > 0
    assert cap_draft_mtp1 == cap_draft_mtp0


_OFFLOAD_GRID_BUDGETS_GB: tuple[float, ...] = (0.0, 10.0, 50.0, 200.0, 600.0)
_OFFLOAD_GRID_CONCS: tuple[int, ...] = (8, 64)
_SLOW_PCIE_BW: float = 1.0e6
_OFFLOAD_MONO_REL_TOL: float = 1e-6


def _assert_offload_pair_monotonic(
    prev: rf.ParetoPoint | rf.PoolFloorRecord,
    curr: rf.ParetoPoint | rf.PoolFloorRecord,
    mode: Literal["auto", "disagg", "mixed"],
    chip: rf.ChipSpec,
) -> None:
    """Assert one adjacent kv_offload_gb pair preserves monotonicity invariants."""
    if isinstance(prev, rf.ParetoPoint) and isinstance(curr, rf.ParetoPoint):
        if mode == "mixed" or chip.pcie_bw <= _SLOW_PCIE_BW * 1.1:
            assert curr.output_throughput_per_chip >= (
                prev.output_throughput_per_chip * (1.0 - _OFFLOAD_MONO_REL_TOL)
            )
        if mode == "mixed":
            assert curr.est_tpot_ms <= prev.est_tpot_ms * (1.0 + _OFFLOAD_MONO_REL_TOL)
            assert (curr.decode_pool.resident_batch_cap or 0) >= (
                prev.decode_pool.resident_batch_cap or 0
            )
        assert curr.effective_prefix_hit_rate >= prev.effective_prefix_hit_rate - 1e-9
        if mode == "disagg" or chip.pcie_bw <= _SLOW_PCIE_BW * 1.1:
            assert curr.est_ttft_ms <= prev.est_ttft_ms * (1.0 + _OFFLOAD_MONO_REL_TOL)
        return
    if isinstance(prev, rf.PoolFloorRecord) and isinstance(curr, rf.PoolFloorRecord):
        if prev.ttft_ms is not None and curr.ttft_ms is not None:
            assert curr.ttft_ms <= prev.ttft_ms * (1.0 + _OFFLOAD_MONO_REL_TOL)
        if prev.tpot_ms is not None and curr.tpot_ms is not None:
            assert curr.tpot_ms <= prev.tpot_ms * (1.0 + _OFFLOAD_MONO_REL_TOL)
        if prev.role == "prefill":
            assert curr.request_rate_per_instance >= (
                prev.request_rate_per_instance * (1.0 - _OFFLOAD_MONO_REL_TOL)
            )


def _assert_offload_grid_monotonic(
    fixture_name: str,
    chip: rf.ChipSpec,
    mode: Literal["auto", "disagg", "mixed"],
    topos: tuple[rf.SliceTopology, ...],
) -> None:
    """Assert host KV offload never degrades TTFT or throughput across offload sizes."""
    bundle = load_locked_bundle(fixture_name)
    series: dict[
        tuple[object, ...], list[tuple[float, rf.ParetoPoint | rf.PoolFloorRecord]]
    ] = {}
    for off_gb in _OFFLOAD_GRID_BUDGETS_GB:
        scen = rf.TrafficScenario(
            name=f"offload-grid-{off_gb}",
            isl=_TEST_ISL_FOUR_K * 2,
            osl=_TEST_OSL_TWO_FIVE_SIX * 4,
            prefix_hit_rate=0.9,
            accept_len=1.0,
            think_time_s=0.0,
            concurrencies=_OFFLOAD_GRID_CONCS,
            kv_working_set_turns=4.0,
            kv_offload_gb=off_gb,
        )
        plan = rf.solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            chip,
            scen,
            SolveOptions(
                mode=mode,
                topologies=topos,
                include_pairs=(mode == "disagg"),
                pd_ratio=(1, 1) if mode == "disagg" else None,
            ),
        )
        for rec in plan.prefill_pools + plan.decode_pools:
            key = (rec.role, rec.concurrency, _pool_key(rec.pool))
            series.setdefault(key, []).append((off_gb, rec))
        for pt in plan.candidates:
            cand_key = (
                "cand",
                pt.mode,
                pt.concurrency,
                _pool_key(pt.prefill_pool) if pt.prefill_pool is not None else None,
                _pool_key(pt.decode_pool),
            )
            series.setdefault(cand_key, []).append((off_gb, pt))
    assert series
    for points in series.values():
        points.sort(key=lambda item: item[0])
        for (_, prev), (_, curr) in pairwise(points):
            _assert_offload_pair_monotonic(prev, curr, mode, chip)


def _pool_key(pool: rf.PoolMeshPlan) -> tuple[object, ...]:
    """Return layout-matching key for PoolFloorRecord monotonicity checks."""
    return (
        pool.topology,
        pool.instances,
        pool.tp,
        pool.dp,
        pool.ep,
        pool.pp,
        pool.pcp,
        pool.kv_split,
        pool.moe_dispatch,
        pool.residual,
    )


def test_host_kv_offload_never_worsens_ttft_or_throughput() -> None:
    """Host KV offload uses min(PCIe read, TPU recompute) on mixed and disagg."""
    base_chip = rf.CHIPS["tpu7x"]
    slow_chip = dc_replace(base_chip, pcie_bw=_SLOW_PCIE_BW)
    topos = (rf.TOPOLOGIES["2x2x2"],)
    for chip_spec in (base_chip, slow_chip):
        _assert_offload_grid_monotonic(
            "qwen3_5_397b_fp8.json", chip_spec, "mixed", topos
        )
        _assert_offload_grid_monotonic("glm_5_2_fp8.json", chip_spec, "mixed", topos)
        _assert_offload_grid_monotonic("glm_5_2_fp8.json", chip_spec, "disagg", topos)


@pytest.mark.parametrize("spec_k", [0, 1, 3, 5])
def test_pp_part_parity_for_decode_step_and_prefill_across_spec_k(
    spec_k: int,
) -> None:
    """Decode cycle, verify step, and prefill floors honor uneven and balanced PP."""
    tpu_chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x4"]
    scenario = rf.TrafficScenario(
        name="pp-part-parity",
        isl=2048,
        osl=256,
        prefix_hit_rate=0.0,
        accept_len=1.0 + 0.5 * float(spec_k),
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
        spec_tokens=spec_k,
    )
    for fixture_name, pp_deg in (
        ("glm_5_2_fp8.json", 2),
        ("glm_5_2_fp8.json", 4),
        ("qwen3_5_397b_fp8.json", 8),
    ):
        bundle = load_locked_bundle(fixture_name)
        eval_ctx = _SolveContext(
            geometry=bundle.geometry,
            dtypes=bundle.dtypes,
            chip=tpu_chip,
            scenario=scenario,
            mode="mixed",
            max_chips=None,
            max_instances=None,
            hbm_reserve_gb=0.0,
            hbm_limit_b=float(tpu_chip.hbm_bytes),
            hbm_limit_gb=float(tpu_chip.hbm_bytes) / UNIT_GIGA,
            effective_accept_len=scenario.accept_len,
            spec_k=spec_k,
            ctx_full=scenario.isl + scenario.osl,
            ctx_mid=scenario.isl + scenario.osl // 2,
            eff_isl=scenario.isl,
            n_chunks=1,
            c_max=8,
            shared_prefix_tokens=0,
        )
        par = rf.Parallel(tp=2, ep=2, pp=pp_deg, moe="ep")
        balanced = balanced_pp_partition(bundle.geometry.num_layers, pp_deg)
        heavy_last = (2,) * (pp_deg - 1) + (
            bundle.geometry.num_layers - 2 * (pp_deg - 1),
        )
        dec_default_s, _, _ = _eval_pp_decode_cycle(
            eval_ctx, _PpDecodeQuery(topo, par, 8, 0, pp_part=None)
        )
        dec_balanced_s, _, _ = _eval_pp_decode_cycle(
            eval_ctx, _PpDecodeQuery(topo, par, 8, 0, pp_part=balanced)
        )
        dec_heavy_s, _, _ = _eval_pp_decode_cycle(
            eval_ctx, _PpDecodeQuery(topo, par, 8, 0, pp_part=heavy_last)
        )
        assert dec_default_s == pytest.approx(dec_balanced_s, rel=_BOUND_PARITY_REL_TOL)
        assert dec_heavy_s > dec_balanced_s

        step_shape = rf.StepShape(
            batch=8,
            rows_per_seq=spec_k + 1 if spec_k > 0 else 1,
            context=eval_ctx.ctx_mid,
            state_writes=1,
        )
        step_default_s, _ = _eval_pp_step_serial(
            eval_ctx, topo, par, step_shape, 8, pp_part=None
        )
        step_balanced_s, _ = _eval_pp_step_serial(
            eval_ctx, topo, par, step_shape, 8, pp_part=balanced
        )
        step_heavy_s, _ = _eval_pp_step_serial(
            eval_ctx, topo, par, step_shape, 8, pp_part=heavy_last
        )
        assert step_default_s == pytest.approx(
            step_balanced_s, rel=_BOUND_PARITY_REL_TOL
        )
        assert step_heavy_s > step_balanced_s
        if spec_k == 0:
            assert dec_heavy_s == pytest.approx(step_heavy_s, rel=_BOUND_PARITY_REL_TOL)
        else:
            assert dec_heavy_s > step_heavy_s

        pref_default = _prefill_stage_step_floor(eval_ctx, topo, par, 0.0, pp_part=None)
        pref_balanced = _prefill_stage_step_floor(
            eval_ctx, topo, par, 0.0, pp_part=balanced
        )
        assert pref_default.serial_estimate_s == pytest.approx(
            pref_balanced.serial_estimate_s, rel=_BOUND_PARITY_REL_TOL
        )


def test_crossover_never_ranks_ruled_out_above_undecided_winner() -> None:
    """Crossover prioritizes undecided over ruled-out and keeps winner range."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = rf.TrafficScenario(
        name="crossover-undecided-vs-ruled",
        isl=4096,
        osl=256,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(32,),
        kv_working_set_turns=1.0,
        tpot_slo_ms=1.5,
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="mixed",
            max_chips=8,
            topologies=(rf.TOPOLOGIES["2x2x1"], rf.TOPOLOGIES["2x2x2"]),
        ),
    )
    assert plan.recommended is not None
    assert plan.recommended.slo_verdict == rf.SLO_VERDICT_UNDECIDED
    assert plan.winner_prefix_hit_range is not None
    ruled_out = [
        pt for pt in plan.candidates if pt.slo_verdict == rf.SLO_VERDICT_RULED_OUT
    ]
    assert ruled_out
    assert any(
        pt.output_throughput_per_chip > plan.recommended.output_throughput_per_chip
        for pt in ruled_out
    )

    pools, eval_ctx = rf_crossover.setup_crossover_sweep(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        plan.sweep_candidates or plan.candidates,
        activation_model=plan.activation_model,
        collective_latency_s=plan.collective_latency_s,
        sort_by=plan.sort_by,
    )
    seed_keys = {_point_struct_key(plan.recommended)}
    entry = _eval_grid_h_bounded(
        scenario.prefix_hit_rate, scenario, pools, eval_ctx, seed_keys
    )
    assert entry is not None
    winner_point = entry[1][4]
    assert winner_point.slo_verdict != rf.SLO_VERDICT_RULED_OUT
    assert _point_struct_key(winner_point) == _point_struct_key(plan.recommended)


@pytest.mark.parametrize(
    "case_cfg",
    [
        ("mixed", 0.0, 0.0, 0.5, (16,), False),
        ("mixed", 2.0, 64.0, 0.9, (32,), True),
        ("mixed", 5.0, 64.0, 0.92, (16,), True),
        ("disagg", 0.0, 0.0, 0.5, (32,), False),
        ("disagg", 2.0, 64.0, 0.9, (64,), True),
        ("disagg", 5.0, 64.0, 0.9, (64,), True),
    ],
)
def test_crossover_at_base_hit_rate_matches_solve_serving_plan(
    case_cfg: tuple[str, float, float, float, tuple[int, ...], bool],
) -> None:
    """Crossover evaluation at base hit rate matches solver across all regimes."""
    mode, think_time_s, kv_offload_gb, hit_rate, concurrencies, use_spec = case_cfg
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topos = (rf.TOPOLOGIES["2x2x1"], rf.TOPOLOGIES["2x2x2"])
    scenario = rf.TrafficScenario(
        name=f"base-parity-{mode}-t{think_time_s}",
        isl=4096,
        osl=256,
        prefix_hit_rate=hit_rate,
        accept_len=3.0 if use_spec else 1.0,
        spec_tokens=3 if use_spec else None,
        think_time_s=think_time_s,
        concurrencies=concurrencies,
        kv_working_set_turns=8.0 if kv_offload_gb > 0.0 else 1.0,
        kv_offload_gb=kv_offload_gb,
        ttft_slo_ms=50.0,
        tpot_slo_ms=10.0,
    )
    opts = SolveOptions(
        mode="disagg" if mode == "disagg" else "mixed",
        max_chips=16 if mode == "disagg" else 8,
        topologies=topos,
        include_pairs=mode == "disagg",
    )
    plan = rf.solve_serving_plan(bundle.geometry, bundle.dtypes, chip, scenario, opts)
    cands = plan.sweep_candidates or plan.candidates
    assert cands
    assert any(
        pt.decode_pool.pp > 1
        or (pt.prefill_pool is not None and pt.prefill_pool.pp > 1)
        for pt in cands
    )
    assert any(
        pt.decode_pool.dp > 1
        or (pt.prefill_pool is not None and pt.prefill_pool.dp > 1)
        for pt in cands
    )
    pools, eval_ctx = rf_crossover.setup_crossover_sweep(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        cands,
        activation_model=plan.activation_model,
        collective_latency_s=plan.collective_latency_s,
        topologies=topos,
        sort_by=plan.sort_by,
    )
    detailed = rf_crossover.evaluate_crossover_candidates_detailed_at_hit_rate(
        scenario.prefix_hit_rate, pools, eval_ctx
    )
    assert len(detailed) == len(cands)
    for tput, inter, est_ttft_ms, _neg_chips, point, verdict in detailed:
        assert tput == pytest.approx(point.output_throughput_per_chip, rel=1e-6)
        assert inter == pytest.approx(point.est_interactivity_tok_s, rel=1e-6)
        assert est_ttft_ms == pytest.approx(point.est_ttft_ms, rel=1e-6)
        assert verdict == point.slo_verdict


@pytest.mark.parametrize("mode", ["mixed", "disagg"])
def test_crossover_swept_hit_rate_updates_verdict_tiers(mode: str) -> None:
    """Swept hit rate updates per-hit-rate bounds and SLO verdicts identically."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    hi_hit = 0.95
    lo_hit = 0.0
    ttft_slo = 60.0
    tpot_slo = 20.0
    max_chips = 8
    opts = SolveOptions(
        mode=mode,
        include_pairs=mode == "disagg",
        max_chips=max_chips,
        topologies=(topo,),
    )
    scen_hi = rf.TrafficScenario(
        name=f"verdict-flip-hi-{mode}",
        isl=32768,
        osl=256,
        prefix_hit_rate=hi_hit,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
        ttft_slo_ms=ttft_slo,
        tpot_slo_ms=tpot_slo,
    )
    scen_lo = dc_replace(
        scen_hi, name=f"verdict-flip-lo-{mode}", prefix_hit_rate=lo_hit
    )
    plan_hi = rf.solve_serving_plan(bundle.geometry, bundle.dtypes, chip, scen_hi, opts)
    plan_lo = rf.solve_serving_plan(bundle.geometry, bundle.dtypes, chip, scen_lo, opts)
    assert plan_hi.recommended is not None
    assert plan_hi.recommended.slo_verdict == rf.SLO_VERDICT_ESTIMATE_MEETS
    rec_key = _point_struct_key(plan_hi.recommended)

    lo_verdicts = {_point_struct_key(pt): pt.slo_verdict for pt in plan_lo.candidates}
    hi_verdicts = {_point_struct_key(pt): pt.slo_verdict for pt in plan_hi.candidates}
    assert lo_verdicts[rec_key] == rf.SLO_VERDICT_RULED_OUT

    pools_from_hi, ctx_from_hi = rf_crossover.setup_crossover_sweep(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen_hi,
        plan_hi.candidates,
        activation_model=plan_hi.activation_model,
        collective_latency_s=plan_hi.collective_latency_s,
        topologies=(topo,),
        sort_by=plan_hi.sort_by,
    )
    swept_to_lo = {
        _point_struct_key(pt): verdict
        for _t, _i, _ttft, _nc, pt, verdict in (
            rf_crossover.evaluate_crossover_candidates_detailed_at_hit_rate(
                lo_hit, pools_from_hi, ctx_from_hi
            )
        )
    }
    assert swept_to_lo[rec_key] == rf.SLO_VERDICT_RULED_OUT
    for key, verdict in swept_to_lo.items():
        if key in lo_verdicts:
            assert verdict == lo_verdicts[key]

    pools_from_lo, ctx_from_lo = rf_crossover.setup_crossover_sweep(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen_lo,
        plan_lo.candidates,
        activation_model=plan_lo.activation_model,
        collective_latency_s=plan_lo.collective_latency_s,
        topologies=(topo,),
        sort_by=plan_lo.sort_by,
    )
    swept_to_hi = {
        _point_struct_key(pt): verdict
        for _t, _i, _ttft, _nc, pt, verdict in (
            rf_crossover.evaluate_crossover_candidates_detailed_at_hit_rate(
                hi_hit, pools_from_lo, ctx_from_lo
            )
        )
    }
    assert swept_to_hi[rec_key] == rf.SLO_VERDICT_ESTIMATE_MEETS
    for key, verdict in swept_to_hi.items():
        if key in hi_verdicts:
            assert verdict == hi_verdicts[key]


def test_crossover_disagg_skips_infeasible_prefill_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When build_prefill_option returns None, setup skips that disagg candidate."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    scenario = rf.TrafficScenario(
        name="skip-infeasible-prefill",
        isl=4096,
        osl=256,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(1,),
        kv_working_set_turns=1.0,
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(
            mode="disagg",
            include_pairs=True,
            max_chips=16,
            topologies=(topo,),
        ),
    )
    assert plan.candidates
    blocked_cand = plan.candidates[0]
    blocked_pool = blocked_cand.prefill_pool
    assert blocked_pool is not None
    blocked_axes = (
        blocked_pool.tp,
        blocked_pool.dp,
        blocked_pool.ep,
        blocked_pool.pp,
        blocked_pool.pcp,
        blocked_pool.kv_split,
        blocked_pool.moe_dispatch,
    )
    other_cand = next(
        pt
        for pt in plan.candidates
        if pt.prefill_pool is not None
        and (
            pt.prefill_pool.tp,
            pt.prefill_pool.dp,
            pt.prefill_pool.ep,
            pt.prefill_pool.pp,
            pt.prefill_pool.pcp,
            pt.prefill_pool.kv_split,
            pt.prefill_pool.moe_dispatch,
        )
        != blocked_axes
    )
    base_bridge = rf_solver.CROSSOVER_BRIDGE
    patched_bridge = dc_replace(
        base_bridge,
        build_prefill_option=lambda ctx, top, par, *, pp_part=None: (
            None
            if (
                par.tp,
                par.dp,
                par.ep,
                par.pp,
                par.pcp,
                par.kv_split,
                par.moe_dispatch,
            )
            == blocked_axes
            else base_bridge.build_prefill_option(ctx, top, par, pp_part=pp_part)
        ),
    )
    monkeypatch.setattr(rf_crossover, "_solver_bridge", lambda: patched_bridge)
    pools, _ctx = rf_crossover.setup_crossover_sweep(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        [blocked_cand, other_cand],
        activation_model=plan.activation_model,
        collective_latency_s=plan.collective_latency_s,
        topologies=(topo,),
        sort_by=plan.sort_by,
    )
    assert len(pools.dis_items) == 1
    assert pools.dis_items[0].point == other_cand


def test_max_ep_load_ratio_matches_exact_e2_binomial_expectation() -> None:
    """Two-rank EP imbalance factor matches exact Binomial(M, 1/2) max-load ratio."""
    ep_ranks = 2
    for total_assignments in (64, 256, 1024):
        weighted_sum = sum(
            math.comb(total_assignments, count) * max(count, total_assignments - count)
            for count in range(total_assignments + 1)
        )
        expected_exact = float(
            Fraction(2 * weighted_sum, (1 << total_assignments) * total_assignments)
        )
        observed = rf_crossover.max_ep_load_ratio(total_assignments, ep_ranks)
        assert observed == pytest.approx(expected_exact, abs=1.5e-3)


def test_explain_layout_rejection_reports_total_disagg_instances_over_budget() -> None:
    """Disaggregated 2P+1D layout exceeding max_instances=2 states instance budget."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    topo = rf.TOPOLOGIES["2x2x1"]
    reason = rf.explain_layout_rejection(
        bundle.geometry,
        rf.parse_layout("P: 2x TP8 x EP8 / D: 1x TP8 x EP8"),
        (topo,),
        SolveOptions(
            mode="disagg",
            max_instances=2,
            include_pairs=True,
            topologies=(topo,),
        ),
        concurrencies=(8,),
    )
    assert "max_instances=2" in reason
    assert "3 instances" in reason


def test_reference_layout_honors_explicit_slice_topology_prefix() -> None:
    """Explicit topology prefix prevents matching a pool from another slice shape."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo_221 = rf.TOPOLOGIES["2x2x1"]
    topo_141 = rf.SliceTopology("1x4x1", (1, 4, 1))
    scenario = rf.TrafficScenario(
        name="topology-prefix-match",
        isl=4096,
        osl=256,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(16,),
        kv_working_set_turns=1.0,
    )
    plan_221 = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=4, topologies=(topo_221,)),
    )
    wrong_topo = rf.reference_layout_report(
        plan_221, "2x2x2 TP8 x EP8", "no 2x2x2 pool evaluated"
    )
    assert wrong_topo["found"] is False
    right_topo = rf.reference_layout_report(
        plan_221, "2x2x1 TP8 x EP8", "no 2x2x1 pool evaluated"
    )
    assert right_topo["found"] is True
    assert right_topo["point"] is not None
    assert right_topo["point"]["decode_pool"]["topology"] == "2x2x1"

    plan_both = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=4, topologies=(topo_221, topo_141)),
    )
    rep_141 = rf.reference_layout_report(
        plan_both, "1x4x1 TP8 x EP8", "no 1x4x1 pool evaluated"
    )
    rep_221 = rf.reference_layout_report(
        plan_both, "2x2x1 TP8 x EP8", "no 2x2x1 pool evaluated"
    )
    assert rep_141["found"] is True
    assert rep_141["point"] is not None
    assert rep_141["point"]["decode_pool"]["topology"] == "1x4x1"
    assert rep_221["found"] is True
    assert rep_221["point"] is not None
    assert rep_221["point"]["decode_pool"]["topology"] == "2x2x1"


_U16_UNEVEN_BATCHES: tuple[int, ...] = (5, 7, 10)
_U16_PP_DEGREES: tuple[int, ...] = (2, 4, 8)
_U17_PP_DEGREES: tuple[int, ...] = (1, 4, 8, 16)
_U17_HIT_RATES: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 0.9, 0.99)
_U19_THINK_TIMES: tuple[float, ...] = (0.0, 0.5, 1.0, 5.0)
_U19_CONCS: tuple[int, ...] = (3, 4, 8)
_U19_K_VALUES: tuple[int, ...] = (2, 3, 4)
_U19_TP_PP: tuple[int, int] = (2, 4)


def test_u16_partition_pp_microbatch_uneven_batch_and_crossover_parity() -> None:
    """Verify pp_microbatch_plan uneven batches and crossover pp_part parity."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    heavy_part = (10, 50)
    balanced_part = balanced_pp_partition(bundle.geometry.num_layers, 2)
    for batch in _U16_UNEVEN_BATCHES:
        for pp_deg in _U16_PP_DEGREES:
            plan_mb = pp_microbatch_plan(batch, pp_deg)
            assert sum(rows * count for rows, count in plan_mb) == batch
            assert sum(count for _rows, count in plan_mb) == min(batch, pp_deg)
            fill_plan = pp_microbatch_plan(batch, pp_deg, fill_all_stages=True)
            assert sum(rows * count for rows, count in fill_plan) == batch
            assert len(fill_plan) >= 1
    scenario = make_scenario(
        "u16-parity",
        isl=2048,
        osl=256,
        concurrencies=(5, 7),
        prefix_hit_rate=0.5,
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        SolveOptions(mode="mixed", max_chips=4, topologies=(topo,)),
    )
    target = next(
        pt
        for pt in plan.candidates
        if pt.mode == "mixed" and pt.decode_pool.pp == len(heavy_part)
    )
    parallel = pool_to_parallel(target.decode_pool)
    for spec_k in (0, 3):
        scen_k = dc_replace(
            scenario,
            spec_tokens=spec_k,
            accept_len=2.5 if spec_k > 0 else 1.0,
        )
        plan_k = rf.solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            chip,
            scen_k,
            SolveOptions(mode="mixed", max_chips=4, topologies=(topo,)),
        )
        cand_k = next(
            pt
            for pt in plan_k.candidates
            if pt.mode == "mixed"
            and pool_to_parallel(pt.decode_pool) == parallel
            and pt.concurrency == scenario.concurrencies[0]
        )
        heavy_cand = dc_replace(
            cand_k,
            decode_pool=dc_replace(cand_k.decode_pool, pp_layer_partition=heavy_part),
        )
        bal_cand = dc_replace(
            cand_k,
            decode_pool=dc_replace(
                cand_k.decode_pool, pp_layer_partition=balanced_part
            ),
        )
        pools_h, ctx_h = rf_crossover.setup_crossover_sweep(
            bundle.geometry,
            bundle.dtypes,
            chip,
            scen_k,
            (heavy_cand,),
            activation_model=plan_k.activation_model,
            collective_latency_s=plan_k.collective_latency_s,
            topologies=(topo,),
        )
        pools_b, ctx_b = rf_crossover.setup_crossover_sweep(
            bundle.geometry,
            bundle.dtypes,
            chip,
            scen_k,
            (bal_cand,),
            activation_model=plan_k.activation_model,
            collective_latency_s=plan_k.collective_latency_s,
            topologies=(topo,),
        )
        batch_u = _U16_UNEVEN_BATCHES[0]
        dec_h, ver_diff_h = ctx_h.get_dec_sf(
            pools_h.mix_meta[0].decode_pool_id, batch_u
        )
        dec_b, _ = ctx_b.get_dec_sf(pools_b.mix_meta[0].decode_pool_id, batch_u)
        assert dec_h > dec_b
        expected_dec_h, _, _ = _eval_pp_decode_cycle(
            ctx_h.solve_ctx,
            _PpDecodeQuery(
                topo,
                parallel,
                batch_u,
                ctx_h.solve_ctx.shared_prefix_tokens,
                pp_part=heavy_part,
            ),
        )
        assert dec_h == pytest.approx(expected_dec_h, rel=1e-9)
        if spec_k > 0:
            assert ver_diff_h > 0.0
        mix_h = ctx_h.compute_mix_sf(
            rf_crossover.MixedStepQuery(
                pool_id=pools_h.mix_meta[0].decode_pool_id,
                resident_batch=batch_u,
                prefill_tokens=512,
                prefix_hit_rate=0.5,
                chunk_tokens=512,
                shared_prefix_tokens=0,
            )
        )
        expected_mix_h, _ = _eval_pp_step_serial(
            ctx_h.solve_ctx,
            topo,
            parallel,
            StepShape(
                batch=batch_u,
                rows_per_seq=spec_k + 1,
                context=ctx_h.solve_ctx.ctx_mid,
                state_writes=1,
                prefill_tokens=512,
                prefix_hit_rate=0.5,
                shared_prefix_tokens=0,
            ),
            batch_u,
            pp_part=heavy_part,
        )
        assert mix_h == pytest.approx(expected_mix_h, rel=1e-9)


def test_u17_crossover_disagg_hit_rate_monotonic_and_zero_solver_drift() -> None:
    """Verify crossover disagg hit-rate sweep matches solver across PP 1..16."""
    geom = _from_hf_config_dry_run(
        {
            "model_type": "qwen3_moe",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "moe_intermediate_size": 1024,
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 32768,
            "num_experts": 32,
            "num_experts_per_tok": 4,
            "max_position_embeddings": 32768,
        }
    )
    dtypes = rf.Dtypes(
        w_dense=1.0,
        w_expert=1.0,
        kv=1.0,
        act="a8",
        w_dense_dtype="fp8",
        w_expert_dtype="fp8",
        kv_dtype="fp8",
    )
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x2"]
    for offload_gb in (0.0, 64.0):
        base_scen = make_scenario(
            f"u17-offload-{int(offload_gb)}",
            isl=4096,
            osl=256,
            concurrencies=(16,),
            prefix_hit_rate=0.0,
            kv_offload_gb=offload_gb,
        )
        base_plan = rf.solve_serving_plan(
            geom,
            dtypes,
            chip,
            base_scen,
            SolveOptions(
                mode="disagg",
                include_pairs=True,
                max_chips=16,
                max_instances=2,
                topologies=(topo,),
            ),
        )
        picked: list[rf.ParetoPoint] = []
        seen_pp: set[int] = set()
        for pt in base_plan.candidates:
            if pt.prefill_pool is None:
                continue
            pp_deg = pt.prefill_pool.pp
            if pp_deg in _U17_PP_DEGREES and pp_deg not in seen_pp:
                seen_pp.add(pp_deg)
                picked.append(pt)
        assert seen_pp == set(_U17_PP_DEGREES)
        pools, eval_ctx = rf_crossover.setup_crossover_sweep(
            geom,
            dtypes,
            chip,
            base_scen,
            tuple(picked),
            activation_model=base_plan.activation_model,
            collective_latency_s=base_plan.collective_latency_s,
            topologies=(topo,),
        )
        prev_ttft: dict[tuple[object, ...], float] = {}
        for hit_rate in _U17_HIT_RATES:
            scen_h = dc_replace(base_scen, prefix_hit_rate=hit_rate)
            fresh_plan = rf.solve_serving_plan(
                geom,
                dtypes,
                chip,
                scen_h,
                SolveOptions(
                    mode="disagg",
                    include_pairs=True,
                    max_chips=16,
                    max_instances=2,
                    topologies=(topo,),
                ),
            )
            fresh_by_key = {_point_struct_key(pt): pt for pt in fresh_plan.candidates}
            detailed = rf_crossover.evaluate_crossover_candidates_detailed_at_hit_rate(
                hit_rate, pools, eval_ctx
            )
            assert len(detailed) == len(picked)
            for tput, inter, ttft_ms, _neg_c, cand, _verdict in detailed:
                skey = _point_struct_key(cand)
                ref = fresh_by_key[skey]
                assert tput == pytest.approx(ref.output_throughput_per_chip, rel=1e-9)
                assert ttft_ms == pytest.approx(ref.est_ttft_ms, rel=1e-9)
                assert inter == pytest.approx(ref.est_interactivity_tok_s, rel=1e-9)
                if skey in prev_ttft:
                    assert ttft_ms <= prev_ttft[skey] * (1.0 + 1e-9)
                prev_ttft[skey] = ttft_ms


def test_u18_crossover_mixed_past_knee_zero_solver_drift() -> None:
    """Verify crossover mixed sweep matches solver when operating batch < HBM cap."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x2"]
    base_scen = make_scenario(
        "u18-past-knee",
        isl=4096,
        osl=128,
        concurrencies=(128,),
        prefix_hit_rate=0.0,
        prefill_chunk=512,
    )
    opts = SolveOptions(mode="mixed", max_chips=8, topologies=(topo,))
    base_plan = rf.solve_serving_plan(
        bundle.geometry, bundle.dtypes, chip, base_scen, opts
    )
    all_pools, all_eval_ctx = rf_crossover.setup_crossover_sweep(
        bundle.geometry,
        bundle.dtypes,
        chip,
        base_scen,
        base_plan.candidates,
        activation_model=base_plan.activation_model,
        collective_latency_s=base_plan.collective_latency_s,
        topologies=(topo,),
    )
    bridge = rf_solver.CROSSOVER_BRIDGE
    past_knee_cands: list[rf.ParetoPoint] = []
    for meta in all_pools.mix_meta:
        par = pool_to_parallel(meta.d_pool)
        est = bridge.evaluate_mixed_estimate(
            all_eval_ctx.solve_ctx,
            topo,
            par,
            (meta.point.concurrency, meta.d_pool.instances),
            meta.bounds,
        )
        if (
            est is not None
            and meta.d_pool.resident_batch_cap is not None
            and est.state.resident_batch < meta.d_pool.resident_batch_cap
        ):
            past_knee_cands.append(meta.point)
    assert past_knee_cands
    pools, eval_ctx = rf_crossover.setup_crossover_sweep(
        bundle.geometry,
        bundle.dtypes,
        chip,
        base_scen,
        tuple(past_knee_cands),
        activation_model=base_plan.activation_model,
        collective_latency_s=base_plan.collective_latency_s,
        topologies=(topo,),
    )
    for hit_rate in (0.0, 0.5, 0.9):
        scen_h = dc_replace(base_scen, prefix_hit_rate=hit_rate)
        fresh_plan = rf.solve_serving_plan(
            bundle.geometry, bundle.dtypes, chip, scen_h, opts
        )
        fresh_by_key = {_point_struct_key(pt): pt for pt in fresh_plan.candidates}
        fresh_pools, fresh_eval_ctx = rf_crossover.setup_crossover_sweep(
            bundle.geometry,
            bundle.dtypes,
            chip,
            scen_h,
            tuple(past_knee_cands),
            activation_model=fresh_plan.activation_model,
            collective_latency_s=fresh_plan.collective_latency_s,
            topologies=(topo,),
        )
        fresh_bounds_by_key = {
            _point_struct_key(meta.point): meta.bounds for meta in fresh_pools.mix_meta
        }
        detailed = rf_crossover.evaluate_crossover_candidates_detailed_at_hit_rate(
            hit_rate, pools, eval_ctx
        )
        assert len(fresh_by_key) >= 1
        for tput, inter, ttft_ms, _neg_c, cand, verdict in detailed:
            skey = _point_struct_key(cand)
            par_c = pool_to_parallel(cand.decode_pool)
            conc_inst = (cand.concurrency, cand.decode_pool.instances)
            bounds_c = fresh_bounds_by_key[skey]
            direct_est = bridge.evaluate_mixed_estimate(
                fresh_eval_ctx.solve_ctx, topo, par_c, conc_inst, bounds_c
            )
            assert direct_est is not None
            assert tput == pytest.approx(direct_est.out_tput, rel=1e-9)
            assert inter == pytest.approx(direct_est.interactivity, rel=1e-9)
            assert ttft_ms == pytest.approx(direct_est.est_ttft_ms, rel=1e-9)
            mx_b = bridge.compute_mixed_bounds(
                fresh_eval_ctx.solve_ctx, topo, par_c, conc_inst, bounds_c
            )
            use_env = fresh_eval_ctx.solve_ctx.activation_model.prunes_on_envelope
            expected_verdict = bridge.apply_capacity_ceiling_verdict(
                scen_h,
                bridge.resolve_slo_verdict(
                    scen_h,
                    direct_est.est_ttft_ms,
                    direct_est.est_tpot_ms,
                    mx_b.envelope_ttft_ms if use_env else mx_b.bound_ttft_ms,
                    mx_b.envelope_tpot_ms if use_env else mx_b.bound_tpot_ms,
                ),
                concurrency=cand.concurrency,
                pool_capacity_req_s=mx_b.capacity_rate_bound,
            )
            assert verdict == expected_verdict
            if skey in fresh_by_key:
                ref = fresh_by_key[skey]
                assert tput == pytest.approx(ref.output_throughput_per_chip, rel=1e-9)
                assert inter == pytest.approx(ref.est_interactivity_tok_s, rel=1e-9)
                assert ttft_ms == pytest.approx(ref.est_ttft_ms, rel=1e-9)
                assert verdict == ref.slo_verdict


def test_u19_mixed_k_instance_exact_linearity_with_think_time() -> None:
    """Verify k mixed instances scale throughput linearly with think_time_s."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    for think_s in _U19_THINK_TIMES:
        for conc in _U19_CONCS:
            scen_1 = make_scenario(
                f"u19-t{think_s}-c{conc}",
                isl=2048,
                osl=512,
                concurrencies=(conc,),
                prefix_hit_rate=0.5,
                think_time_s=think_s,
            )
            plan_1 = rf.solve_serving_plan(
                bundle.geometry,
                bundle.dtypes,
                chip,
                scen_1,
                SolveOptions(
                    mode="mixed",
                    max_chips=topo.num_chips,
                    max_instances=1,
                    topologies=(topo,),
                ),
            )
            by_par_1 = {
                (pool_to_parallel(pt.decode_pool), pt.binding): pt
                for pt in plan_1.candidates
                if pt.decode_pool.instances == 1
            }
            assert any(par.dp > 1 for par, _b in by_par_1)
            for k_inst in _U19_K_VALUES:
                scen_k = dc_replace(scen_1, concurrencies=(k_inst * conc,))
                plan_k = rf.solve_serving_plan(
                    bundle.geometry,
                    bundle.dtypes,
                    chip,
                    scen_k,
                    SolveOptions(
                        mode="mixed",
                        max_chips=k_inst * topo.num_chips,
                        max_instances=k_inst,
                        topologies=(topo,),
                    ),
                )
                matched = 0
                for pt_k in plan_k.candidates:
                    if pt_k.decode_pool.instances != k_inst:
                        continue
                    key = (pool_to_parallel(pt_k.decode_pool), pt_k.binding)
                    pt_1 = by_par_1.get(key)
                    if pt_1 is None:
                        continue
                    matched += 1
                    assert pt_k.request_rate_qps == pytest.approx(
                        float(k_inst) * pt_1.request_rate_qps, rel=1e-9
                    )
                    assert pt_k.output_throughput_per_chip == pytest.approx(
                        pt_1.output_throughput_per_chip, rel=1e-9
                    )
                    assert pt_k.est_tpot_ms == pytest.approx(pt_1.est_tpot_ms, rel=1e-9)
                    assert pt_k.est_ttft_ms == pytest.approx(pt_1.est_ttft_ms, rel=1e-9)
                assert matched >= 1
            assert any((par.tp, par.pp) == _U19_TP_PP for par, _b in by_par_1)


def test_bound_tpot_and_request_rate_handle_mismatched_disagg_pp() -> None:
    """Check bound_tpot_ms and request_rate_bound handle mismatched disagg PP."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = make_scenario(
        "d2-mismatch-pp", isl=65536, osl=1024, concurrencies=(256,), think_time_s=5.0
    )
    ppar = rf.Parallel(tp=8, ep=8, pp=1, moe="ep")
    dpar = rf.Parallel(tp=2, ep=2, pp=8, moe="ep")
    decode_part = (7, 7, 8, 8, 8, 8, 8, 6)
    bt = rf.bound_tpot_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        decode_par=dpar,
        decode_topo=rf.TOPOLOGIES["2x2x2"],
        prefill_par=ppar,
        prefill_topo=rf.TOPOLOGIES["2x2x1"],
        pp_part=decode_part,
    )
    rr = rf.request_rate_bound(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        decode_par=dpar,
        decode_topo=rf.TOPOLOGIES["2x2x2"],
        prefill_par=ppar,
        prefill_topo=rf.TOPOLOGIES["2x2x1"],
        pp_part=decode_part,
    )
    assert math.isfinite(bt)
    assert bt > 0.0
    assert math.isfinite(rr)
    assert rr > 0.0
    # Explicit prefill_pp_part for PP=2 prefill + PP=8 decode also works cleanly.
    ppar2 = rf.Parallel(tp=4, ep=4, pp=2, moe="ep")
    bt2 = rf.bound_tpot_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        decode_par=dpar,
        decode_topo=rf.TOPOLOGIES["2x2x2"],
        prefill_par=ppar2,
        prefill_topo=rf.TOPOLOGIES["2x2x1"],
        pp_part=decode_part,
        prefill_pp_part=(30, 30),
    )
    assert math.isfinite(bt2)
    assert bt2 > 0.0


def test_disagg_ttft_bound_dcn_contract() -> None:
    """Check disagg bound_ttft_ms equals prefill hard floor plus DCN transfer floor."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = make_scenario(
        "d13-dcn-contract", isl=16384, osl=1024, concurrencies=(1,)
    )
    ppar = rf.Parallel(tp=8, ep=8, pp=1, moe="ep")
    ptopo = rf.TOPOLOGIES["2x2x1"]
    dtopo = rf.TOPOLOGIES["2x2x2"]
    bt_dcn = rf.bound_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        prefill_par=ppar,
        prefill_topo=ptopo,
        decode_topo=dtopo,
    )
    inf_dcn_chip = dc_replace(chip, dcn_bw=1e18)
    bt_inf = rf.bound_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        inf_dcn_chip,
        scenario,
        prefill_par=ppar,
        prefill_topo=ptopo,
        decode_topo=dtopo,
    )
    bt_local = rf.bound_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        prefill_par=ppar,
        prefill_topo=ptopo,
    )
    assert bt_dcn > bt_local
    assert bt_inf == pytest.approx(bt_local, rel=1e-6)


def test_merge_stage_floors_bottleneck_coherence_and_mixed_operating_batch() -> None:
    """Check _merge_stage_floors(reduce='max') keeps bottleneck bounds coherent."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    # 3 linear-attention layers on stage 0 (larger serial & vector_bound_s) vs
    # 1 full-attention layer on stage 1 (larger hard_floor_s, smaller vector_bound_s).
    g4_asym = dc_replace(
        bundle.geometry,
        num_layers=4,
        layer_types=bundle.geometry.layer_types[:4],
        ffn_kinds=bundle.geometry.ffn_kinds[:4],
    )
    par = rf.Parallel(tp=4, pp=2, ep=4, moe="ep")
    shape = rf.StepShape(batch=16, rows_per_seq=1, context=4096)
    opts = rf.FloorOptions(dtypes=bundle.dtypes)
    sf = scale_pp_stage_floor(g4_asym, chip, par, (shape, opts), (3, 1), reduce="max")
    par1 = rf.Parallel(tp=4, pp=1, ep=4, moe="ep")
    stage_sfs = []
    for stage_idx, (pos, end) in enumerate(((0, 3), (3, 4))):
        stage_geom = rf.partition.stage_slice_geometry(g4_asym, pos, end)
        mods = rf.step.pass_costs(
            stage_geom,
            par1,
            shape,
            bundle.dtypes,
            mxu_m_tile=chip.mxu_m_tile,
            mxu_lhs_rows_bf16=chip.mxu_lhs_rows_bf16,
            mxu_lhs_rows_fp8=chip.mxu_lhs_rows_fp8,
            activation_model=opts.activation_model,
            fp8_to_bf16_ratio=chip.fp8_flops / chip.bf16_flops,
            chip=chip,
        )
        filt = [
            mod
            for mod in mods
            if (mod.name != "embed" or stage_idx == 0)
            and (mod.name != "lm_head" or stage_idx == 1)
        ]
        if stage_idx == 0:
            filt.extend(_pp_handoff_mods(stage_geom, chip, par, shape))
        stage_sfs.append(
            rf.step.combine_modules(
                tuple(filt),
                chip,
                opts.collective_latency_s,
                topology=opts.topology,
                parallel=par,
            )
        )
    # Non-vacuity: stage 0 has larger vector_bound_s while stage 1 wins hard_floor_s.
    assert stage_sfs[0].vector_bound_s > stage_sfs[1].vector_bound_s
    assert stage_sfs[1].hard_floor_s > stage_sfs[0].hard_floor_s
    # Merged reduce='max' takes bounds from peak_floor without mixing stages.
    assert sf.vector_bound_s == pytest.approx(stage_sfs[1].vector_bound_s, rel=1e-12)
    assert sf.hbm_bound_s == pytest.approx(stage_sfs[1].hbm_bound_s, rel=1e-12)
    assert sf.matmul_bound_s == pytest.approx(stage_sfs[1].matmul_bound_s, rel=1e-12)
    assert sf.hard_floor_s == pytest.approx(stage_sfs[1].hard_floor_s, rel=1e-12)
    assert max(
        sf.hbm_bound_s, sf.matmul_bound_s, sf.vector_bound_s, sf.coll_bound_s
    ) == pytest.approx(sf.hard_floor_s, rel=1e-12)
    assert sf.vector_s == pytest.approx(stage_sfs[0].vector_s, rel=1e-12)
    assert sf.serial_estimate_s == pytest.approx(
        stage_sfs[0].serial_estimate_s, rel=1e-12
    )
    # S1: reduce='max' guarantees *_bound_s <= *_s and preserves pp_p2p link_load.
    assert sf.hbm_bound_s <= sf.hbm_s + 1e-12
    assert sf.matmul_bound_s <= sf.matmul_s + 1e-12
    assert sf.vector_bound_s <= sf.vector_s + 1e-12
    # S1: reduce='sum' concatenates stage modules, sums link_load, and sums bounds.
    sf_sum = scale_pp_stage_floor(
        g4_asym, chip, par, (shape, opts), (3, 1), reduce="sum"
    )
    assert len(sf_sum.modules) == len(stage_sfs[0].modules) + len(stage_sfs[1].modules)
    assert sf_sum.binding in ("hbm", "matmul", "vector", "ici", "chain")


def test_disagg_offload_multi_decode_instances_preserves_throughput() -> None:
    """Check B1: disagg decode_instances>=2 preserves throughput under slow PCIe."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    slow_chip = dc_replace(rf.CHIPS["tpu7x"], pcie_bw=1.0e6)
    topo = rf.TOPOLOGIES["2x2x1"]
    sc0 = make_scenario(
        "b1-off0",
        isl=8192,
        osl=1024,
        prefix_hit_rate=0.90,
        concurrencies=(64,),
        kv_working_set_turns=20.0,
        kv_offload_gb=0.0,
    )
    sc_off = dc_replace(sc0, name="b1-off128", kv_offload_gb=128.0)
    opts_pair = rf.SolveOptions(
        mode="disagg",
        max_chips=12,
        topologies=(topo,),
        prefill_topology="2x2x1",
        decode_topology="2x2x1",
        pd_ratio=(1, 2),
        include_pairs=True,
    )
    p0 = rf.solve_serving_plan(
        bundle.geometry, bundle.dtypes, slow_chip, sc0, opts_pair
    )
    p1 = rf.solve_serving_plan(
        bundle.geometry, bundle.dtypes, slow_chip, sc_off, opts_pair
    )
    m0 = {_pair_shape_key(pt): pt for pt in p0.candidates}
    m1 = {_pair_shape_key(pt): pt for pt in p1.candidates}
    expected_decode_instances = 2
    shared = [
        k
        for k in set(m0) & set(m1)
        if m0[k].decode_pool.instances == expected_decode_instances
    ]
    assert shared
    for k in shared:
        assert m1[k].output_throughput_per_chip >= (
            m0[k].output_throughput_per_chip * (1.0 - 1e-6)
        )
        assert m1[k].est_ttft_ms <= m0[k].est_ttft_ms * (1.0 + 1e-6)


def test_bound_ttft_honors_prefill_pp_part_and_shared_disagg_opts() -> None:
    """Check B3: bound_ttft_ms/envelope_ttft_ms accept shared disagg pp_part opts."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = make_scenario("b3-prefill-pp", isl=16384, osl=1024, concurrencies=(16,))
    ppar = rf.Parallel(tp=4, ep=4, pp=2, moe="ep")
    dpar = rf.Parallel(tp=2, ep=2, pp=8, moe="ep")
    bt_direct = rf.bound_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        prefill_par=ppar,
        prefill_topo=rf.TOPOLOGIES["2x2x1"],
        decode_topo=rf.TOPOLOGIES["2x2x2"],
        pp_part=(24, 36),
    )
    bt_shared = rf.bound_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        prefill_par=ppar,
        prefill_topo=rf.TOPOLOGIES["2x2x1"],
        decode_par=dpar,
        decode_topo=rf.TOPOLOGIES["2x2x2"],
        pp_part=(7, 7, 8, 8, 8, 8, 8, 6),
        prefill_pp_part=(24, 36),
    )
    assert bt_shared == pytest.approx(bt_direct, rel=1e-12)
    bt_auto = rf.bound_ttft_ms(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        prefill_par=rf.Parallel(tp=8, ep=8, pp=1, moe="ep"),
        prefill_topo=rf.TOPOLOGIES["2x2x1"],
        decode_par=dpar,
        decode_topo=rf.TOPOLOGIES["2x2x2"],
        pp_part=(7, 7, 8, 8, 8, 8, 8, 6),
    )
    assert math.isfinite(bt_auto)
    assert bt_auto > 0.0


def test_disagg_second_pass_occupancy_includes_pcie_read() -> None:
    """Verify second Little's-law pass includes decode PCIe read in occupancy c_occ."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo8 = rf.TOPOLOGIES["2x2x2"]
    prefill_instances = 10
    decode_dp = 16
    prefill_tp = 16
    scen = rf.TrafficScenario(
        name="d6-pcie-occ",
        isl=32768,
        osl=16,
        prefix_hit_rate=0.95,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(256,),
        kv_working_set_turns=8.0,
        kv_offload_gb=1024.0,
    )
    opts = SolveOptions(
        mode="disagg",
        topologies=(topo8,),
        prefill_topology="2x2x2",
        decode_topology="2x2x2",
        pd_ratio=(prefill_instances, 1),
        include_pairs=True,
        hbm_reserve_gb=50.0,
    )
    plan = rf.solve_serving_plan(bundle.geometry, bundle.dtypes, chip, scen, opts)
    pref_rec = next(
        r
        for r in plan.prefill_pools
        if r.pool.tp == prefill_tp
        and r.pool.dp == 1
        and r.pool.pp == 1
        and r.pool.ep == prefill_tp
    )
    pair_pt = next(
        pt
        for pt in plan.candidates
        if pt.prefill_pool is not None
        and pt.prefill_pool.instances == prefill_instances
        and pt.prefill_pool.tp == prefill_tp
        and pt.prefill_pool.dp == 1
        and pt.prefill_pool.pp == 1
        and pt.prefill_pool.ep == prefill_tp
        and pt.prefill_pool.residual == pref_rec.pool.residual
        and pt.decode_pool.instances == 1
        and pt.decode_pool.tp == 1
        and pt.decode_pool.dp == decode_dp
        and pt.decode_pool.pp == 1
        and pt.decode_pool.ep == decode_dp
    )
    # Pass 1 decode cap (~695 req/s) and DCN cap (~814 req/s) exceed the 16P prefill
    # pool (~509 req/s); omitting pcie_d_s in Pass 2 c_occ drops rate to ~432 req/s.
    pref_pool_rate = float(prefill_instances) * pref_rec.request_rate_per_instance
    min_expected_ratio = 0.99
    assert pair_pt.request_rate_qps >= pref_pool_rate * min_expected_ratio


def test_merge_stage_floors_sum_consistency() -> None:
    """Verify _merge_stage_floors max coherence and sum dominant-stage binding."""
    d2d_bytes = 4096.0
    stage0 = rf.StepFloor(
        modules=(),
        binding="matmul",
        hbm_s=0.0,
        matmul_s=0.010,
        vector_s=0.0,
        ici_s=0.008,
        chain_s=0.008,
        hbm_bound_s=0.0,
        matmul_bound_s=0.010,
        vector_bound_s=0.0,
        coll_bound_s=0.008,
        hard_floor_s=0.010,
        envelope_floor_s=0.010,
        serial_estimate_s=0.018,
        link_load=LinkCutLoad(d2d_bytes=d2d_bytes),
    )
    stage1 = rf.StepFloor(
        modules=(),
        binding="hbm",
        hbm_s=0.012,
        matmul_s=0.0055,
        vector_s=0.0,
        ici_s=0.001,
        chain_s=0.001,
        hbm_bound_s=0.012,
        matmul_bound_s=0.0055,
        vector_bound_s=0.0,
        coll_bound_s=0.001,
        hard_floor_s=0.012,
        envelope_floor_s=0.012,
        serial_estimate_s=0.0185,
        link_load=LinkCutLoad(d2d_bytes=0.0),
    )
    stage2 = dc_replace(stage1)

    merged_max = _merge_stage_floors([stage0, stage1], reduce="max")
    assert merged_max.hard_floor_s == pytest.approx(stage1.hard_floor_s, rel=1e-12)
    assert merged_max.coll_bound_s == pytest.approx(stage0.coll_bound_s, rel=1e-12)
    assert merged_max.link_load == stage0.link_load
    assert merged_max.hard_floor_s == pytest.approx(
        merged_max.resource_bound_s, rel=1e-12
    )

    stage_hbm_a = dc_replace(stage1, hbm_bound_s=0.006, hard_floor_s=0.006)
    stage_hbm_b = dc_replace(stage2, hbm_bound_s=0.006, hard_floor_s=0.006)
    merged_sum = _merge_stage_floors([stage0, stage_hbm_a, stage_hbm_b], reduce="sum")
    expected_sum_hard = 0.022
    assert merged_sum.hard_floor_s == pytest.approx(expected_sum_hard, rel=1e-12)
    assert merged_sum.hard_floor_s >= merged_sum.resource_bound_s
    # HBM-bound stages contribute 12ms of hard_floor_s vs 10ms for the matmul stage,
    # even though summed non-binding matmul buckets total 21ms > 12ms.
    assert merged_sum.binding == "hbm"


def test_offload_bytes_per_core_fast_unit() -> None:
    """Fast unit + solver check for _offload_bytes_per_core GiB/core scaling (M4)."""
    offload_gb = 64.0
    num_cores = 8
    assert _offload_bytes_per_core(offload_gb, num_cores) == pytest.approx(
        offload_gb * UNIT_GIBI / float(num_cores), rel=1e-12
    )
    assert _offload_bytes_per_core(offload_gb, 1) == pytest.approx(
        offload_gb * UNIT_GIBI, rel=1e-12
    )
    assert _offload_bytes_per_core(0.0, num_cores) == 0.0

    tiny_cfg = {
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "hidden_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "vocab_size": 16000,
    }
    geom = rf.from_hf_config(tiny_cfg)
    dtypes = rf.Dtypes()
    chip = rf.CHIPS["tpu7x"]
    topo = rf.TOPOLOGIES["2x2x1"]
    _assert_gibi_capacity_delta(geom, dtypes, chip, topo)


def test_mixed_knee_search_and_multi_instance_operating_batch() -> None:
    """Check mixed operating_batch scales cleanly across multi-instance points."""
    bundle = load_locked_bundle("qwen3_5_397b_nvfp4.json")
    chip = rf.CHIPS["tpu7x"]
    scenario = make_scenario(
        "d17-mixed-opbatch",
        isl=65536,
        osl=1024,
        prefix_hit_rate=0.88,
        concurrencies=(128,),
        think_time_s=2.0,
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scenario,
        rf.SolveOptions(mode="mixed", max_chips=16, max_instances=2),
    )
    mixed_pts = [pt for pt in plan.candidates if pt.mode == "mixed"]
    assert mixed_pts
    multi = [pt for pt in mixed_pts if pt.decode_pool.instances > 1]
    assert multi
    for pt in mixed_pts:
        assert pt.operating_batch is not None
        assert pt.operating_batch >= 1
        if pt.decode_pool.resident_batch_cap is not None:
            assert pt.operating_batch <= pt.decode_pool.resident_batch_cap
        # S3: hbm_used_gb matches operating_batch (<= hbm_limit_gb).
        assert pt.decode_pool.hbm_used_gb <= pt.decode_pool.hbm_limit_gb + 1e-6


def test_crossover_fast_verdict_honors_empirical_hull_bounds() -> None:
    """Verify crossover never bypasses envelope bounds under prunes_on_envelope."""
    geom = rf.ModelGeometry(
        hidden=2048,
        num_layers=2,
        layer_types=("full_attention", "full_attention"),
        num_heads=16,
        num_kv_heads=4,
        head_dim=128,
        attn_output_gate=False,
        linear_k_heads=0,
        linear_v_heads=0,
        linear_k_dim=0,
        linear_v_dim=0,
        conv_kernel=0,
        num_experts=64,
        top_k=4,
        moe_inter=2048,
        shared_inter=0,
        vocab=32000,
        mtp_layers=0,
        ffn_kinds=("moe", "moe"),
        n_moe_layers=2,
        n_dense_layers=0,
    )
    dt_fp8 = rf.Dtypes(
        w_dense=1.0,
        w_expert=1.0,
        kv=1.0,
        act="a8",
        w_dense_dtype="fp8",
        w_expert_dtype="fp8",
        kv_dtype="fp8",
    )
    chip = rf.CHIPS["tpu7x"]
    topo1 = dc_replace(
        rf.TOPOLOGIES["2x2x1"], name="1x1x1", chip_axes=(1, 1, 1), cores_per_chip=1
    )
    hull = rf.ExpertActivationModel(
        regime="empirical_hull",
        decode_token_grid=(1, 16),
        decode_active_experts=(4.0, 64.0),
        prefill_token_grid=(1, 128),
        prefill_active_experts=(4.0, 64.0),
    )
    scen = rf.TrafficScenario(
        name="d3-hull",
        isl=1,
        osl=1024,
        prefix_hit_rate=0.0,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(16,),
        kv_working_set_turns=1.0,
        ttft_slo_ms=0.5,
        tpot_slo_ms=0.389832,
    )
    for mode, max_chips, inc_pairs in (("mixed", 1, False), ("disagg", 2, True)):
        plan = rf.solve_serving_plan(
            geom,
            dt_fp8,
            chip,
            scen,
            SolveOptions(
                mode=mode,
                include_pairs=inc_pairs,
                max_chips=max_chips,
                topologies=(topo1,),
                activation_model=hull,
            ),
        )
        assert plan.candidates
        cand = plan.candidates[0]
        assert cand.slo_verdict == rf.SLO_VERDICT_RULED_OUT
        pools, ev_ctx = rf_crossover.setup_crossover_sweep(
            geom,
            dt_fp8,
            chip,
            scen,
            (cand,),
            activation_model=hull,
            topologies=(topo1,),
        )
        det = rf_crossover.evaluate_crossover_candidates_detailed_at_hit_rate(
            0.0, pools, ev_ctx
        )[0]
        assert det[5] == cand.slo_verdict


def test_crossover_preserves_uneven_pp_layer_partition() -> None:
    """Verify crossover preserves stored pool pp_layer_partition for mixed & disagg."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo4 = rf.TOPOLOGIES["2x2x1"]
    pp_two = 2
    tp_four = 4
    scen = rf.TrafficScenario(
        name="d4-pp-part",
        isl=8192,
        osl=256,
        prefix_hit_rate=0.5,
        accept_len=1.0,
        think_time_s=0.0,
        concurrencies=(8,),
        kv_working_set_turns=1.0,
        ttft_slo_ms=250.0,
        tpot_slo_ms=500.0,
    )
    plan = rf.solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        chip,
        scen,
        SolveOptions(mode="mixed", max_chips=4, topologies=(topo4,)),
    )
    c_pp2 = next(
        pt
        for pt in plan.candidates
        if pt.decode_pool.pp == pp_two and pt.decode_pool.tp == tp_four
    )
    skew_part = (bundle.geometry.num_layers - 1, 1)
    c_skew = dc_replace(
        c_pp2,
        decode_pool=dc_replace(c_pp2.decode_pool, pp_layer_partition=skew_part),
    )
    pools_sk, _ev_sk = rf_crossover.setup_crossover_sweep(
        bundle.geometry, bundle.dtypes, chip, scen, (c_skew,), topologies=(topo4,)
    )
    assert pools_sk.mix_meta[0].bounds.pp_stage_partition == skew_part
    assert pools_sk.mix_meta[0].bounds.pp_part_opt == skew_part

    c_dis_skew = dc_replace(
        c_skew,
        mode="disagg",
        prefill_pool=dc_replace(
            c_pp2.decode_pool,
            role="prefill",
            instances=1,
            pp_layer_partition=skew_part,
        ),
    )
    pools_dsk, _ev_dsk = rf_crossover.setup_crossover_sweep(
        bundle.geometry, bundle.dtypes, chip, scen, (c_dis_skew,), topologies=(topo4,)
    )
    assert pools_dsk.dis_items
    assert pools_dsk.dis_items[0].pref_opt.pp_part == skew_part
    assert pools_dsk.dis_items[0].dec_state.pp_stage_partition == skew_part

    # At tight HBM that fits balanced (30, 30) (~50GB) but not skewed (59, 1) (~98GB),
    # crossover must report b_hbm_max == 0 and ruled_out.
    tight_hbm_gb = 75.0
    c_skew_tight = dc_replace(
        c_skew,
        decode_pool=dc_replace(c_skew.decode_pool, hbm_limit_gb=tight_hbm_gb),
    )
    pools_tight, ev_tight = rf_crossover.setup_crossover_sweep(
        bundle.geometry, bundle.dtypes, chip, scen, (c_skew_tight,), topologies=(topo4,)
    )
    det_tight = rf_crossover.evaluate_crossover_candidates_detailed_at_hit_rate(
        0.5, pools_tight, ev_tight
    )[0]
    assert pools_tight.mix_meta[0].b_hbm_max == 0
    assert det_tight[5] == rf.SLO_VERDICT_RULED_OUT


def test_explain_layout_rejection_honors_pinned_pd_ratio() -> None:
    """Verify explain_layout_rejection skips default max_instances when pd is pinned."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    chip = rf.CHIPS["tpu7x"]
    topo4 = rf.TOPOLOGIES["2x2x1"]
    pin_count = 10
    scen = make_scenario(
        "d8-pd-pin", isl=2048, osl=256, prefix_hit_rate=0.0, concurrencies=(32,)
    )
    opts = SolveOptions(
        mode="disagg",
        pd_ratio=(pin_count, pin_count),
        max_instances=None,
        topologies=(topo4,),
    )
    plan = rf.solve_serving_plan(bundle.geometry, bundle.dtypes, chip, scen, opts)
    rec = plan.recommended
    assert rec is not None
    assert rec.prefill_pool is not None
    assert rec.prefill_pool.instances == pin_count
    assert rec.decode_pool.instances == pin_count
    layout_dict = {
        "prefill": {
            "tp": rec.prefill_pool.tp,
            "dp": rec.prefill_pool.dp,
            "pp": rec.prefill_pool.pp,
            "ep": rec.prefill_pool.ep,
            "kv_split": rec.prefill_pool.kv_split,
            "pcp": rec.prefill_pool.pcp,
            "instances": rec.prefill_pool.instances,
        },
        "decode": {
            "tp": rec.decode_pool.tp,
            "dp": rec.decode_pool.dp,
            "pp": rec.decode_pool.pp,
            "ep": rec.decode_pool.ep,
            "kv_split": rec.decode_pool.kv_split,
            "pcp": rec.decode_pool.pcp,
            "instances": rec.decode_pool.instances,
        },
    }
    reason = rf_solver.explain_layout_rejection(
        bundle.geometry, layout_dict, (topo4,), opts, concurrencies=scen.concurrencies
    )
    assert "exceeding max_instances" not in reason
