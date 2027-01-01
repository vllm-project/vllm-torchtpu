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
"""Op wiring of the ragged all-to-all EP exchange."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu
from vllm.distributed import parallel_state

import vllm_torchtpu.envs as envs
from tests.models.qwen3_5.experimental.ops.ragged_a2a_test_utils import exchange_config
from vllm_torchtpu.distributed import ep_mesh
from vllm_torchtpu.layers.adapter import expert_placement
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.models.qwen3_5.experimental import decode_switches
from vllm_torchtpu.models.qwen3_5.experimental.ops import (
    ragged_a2a_adapter as ragged_a2a,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops import ragged_a2a_core
from vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core import (
    CAPACITY_ROW_TILE,
)


def _fake_vllm_config(max_num_seqs, compile_sizes, dp, draft_tokens=0):
    spec = None
    if draft_tokens:
        spec = SimpleNamespace(num_speculative_tokens=draft_tokens)
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        speculative_config=spec,
        compilation_config=SimpleNamespace(compile_sizes=compile_sizes),
        parallel_config=SimpleNamespace(data_parallel_size=dp),
        additional_config={},
    )


def _settings_exchange(**settings):
    """A layer's exchange with the switches of no config and these
    ``tpu_moe_exchange`` settings."""
    return ragged_a2a.layer_exchange(
        decode_switches.get(None),
        decode_switches.MoeExchange(**settings),
        owner_combine=False,
    )


def _capture_op_keywords(monkeypatch, mesh_shape, exchange=None):
    """Build one op with the exchange stubbed out; returns the keywords the
    op hands ``ragged_a2a_moe``. ``exchange``: the layer's paths and settings
    (default: the switches without a config, the section's defaults)."""
    if exchange is None:
        exchange = _settings_exchange()
    monkeypatch.setattr(
        ragged_a2a, "get_dp_tp_mesh", lambda: SimpleNamespace(shape=mesh_shape)
    )
    monkeypatch.setattr(ragged_a2a, "_OPS", {})
    seen = {}

    def _ragged_a2a_moe(*args, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(ragged_a2a, "ragged_a2a_moe", _ragged_a2a_moe)

    class _Op:
        def register_fake(self, fn):
            pass

    def _jax_op(name, fn, **kwargs):
        fn(*([None] * 8))
        return _Op()

    monkeypatch.setattr(ragged_a2a.pallas, "jax_op", _jax_op)
    ragged_a2a._get_op(
        topk=10,
        activation="silu",
        rhs_quant_dtype=None,
        local_num_experts=16,
        exchange=exchange,
    )
    return seen


def _exchange_keywords(monkeypatch, off=(), owner_combine=False, **settings):
    """The keywords of an op built with the exchange's section (these
    ``settings``) and these paths in the tpu_decode_fast_paths off list, for
    a layer whose owner combine is ``owner_combine``."""
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(ragged_a2a, "_routed_rows_per_decode_step", lambda topk: 0)
    cfg = exchange_config({"off": list(off)}, **settings)
    exchange = ragged_a2a.layer_exchange(
        decode_switches.get(cfg),
        decode_switches.exchange_options(cfg),
        owner_combine=owner_combine,
    )
    return _capture_op_keywords(monkeypatch, {"dp": 8, "tp": 4}, exchange)


@pytest.mark.parametrize(
    "max_num_seqs,compile_sizes,dp,draft_tokens,expected",
    [
        # 48 requests per engine, 2 engines: 96 gathered tokens x top-10.
        (48, [48, 1024], 2, 0, 960),
        (12, [12, 1024], 8, 0, 960),
        # The step pads to its token bucket.
        (48, [16, 32, 64, 1024], 2, 0, 1280),
        # Verify steps carry the draft tokens.
        (48, [48, 192, 1024], 2, 3, 3840),
        # A step larger than every bucket runs in the largest one.
        (4096, [48, 1024], 1, 0, 10240),
        (48, None, 2, 0, 960),
    ],
)
def test_routed_rows_per_decode_step_follow_the_decode_bucket(
    monkeypatch, max_num_seqs, compile_sizes, dp, draft_tokens, expected
):
    cfg = _fake_vllm_config(max_num_seqs, compile_sizes, dp, draft_tokens)
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: cfg)
    assert ragged_a2a._routed_rows_per_decode_step(10) == expected


def test_routed_rows_per_decode_step_zero_without_config(monkeypatch):
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: None)
    assert ragged_a2a._routed_rows_per_decode_step(10) == 0


def _sparse_core_tpu(monkeypatch):
    """A TPU7x with SparseCore for the one-hot threshold's auto value."""
    sc_info = SimpleNamespace(num_lanes=16, num_cores=2, num_subcores=16)
    monkeypatch.setattr(
        fused_moe_gmm.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            chip_version=pltpu.ChipVersion.TPU_7X, sparse_core=sc_info
        ),
    )


@pytest.mark.parametrize(
    "max_num_seqs,compile_sizes,draft_tokens,expected",
    [
        # 48 requests per engine, 2 engines: two 48-token regions x top-10.
        (48, [48, 1024], 0, 960),
        # 12 requests x (1 + 3 draft tokens) per engine.
        (12, [48, 1024], 3, 960),
        # Below the SparseCore block the auto threshold stands.
        (12, [12, 1024], 0, 511),
    ],
)
def test_ragged_a2a_op_threshold_covers_the_ep_decode_step(
    monkeypatch, max_num_seqs, compile_sizes, draft_tokens, expected
):
    monkeypatch.setenv("ONEHOT_MOE_PERMUTE_THRESHOLD", "0")
    _sparse_core_tpu(monkeypatch)
    cfg = _fake_vllm_config(max_num_seqs, compile_sizes, 2, draft_tokens)
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: cfg)
    # Both factors differ from the defaults for 16 unplaced experts per rank
    # (x2.5 rows, x3 routes).
    exchange = _settings_exchange(capacity=2.0, route_capacity=2.25)
    seen = _capture_op_keywords(monkeypatch, {"dp": 2, "tp": 4}, exchange)
    # Main's ONEHOT_MOE_PERMUTE_THRESHOLD does not reach the exchange.
    assert seen["onehot_moe_permute_threshold"] == expected
    assert seen["capacity_factor"] == 2.0
    assert seen["route_factor"] == 2.25
    assert seen["capacity_row_tile"] == CAPACITY_ROW_TILE


@pytest.mark.parametrize("threshold", [0, 100])
def test_ragged_a2a_op_takes_the_sections_onehot_threshold(monkeypatch, threshold):
    """The section's ``onehot_permute_threshold`` replaces the auto threshold
    (960 rows for this decode step), 0 included, which turns the one-hot
    permute off; main's ONEHOT_MOE_PERMUTE_THRESHOLD plays no part."""
    monkeypatch.setenv("ONEHOT_MOE_PERMUTE_THRESHOLD", "7")
    _sparse_core_tpu(monkeypatch)
    cfg = _fake_vllm_config(48, [48, 1024], 2)
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: cfg)
    exchange = _settings_exchange(onehot_permute_threshold=threshold)
    seen = _capture_op_keywords(monkeypatch, {"dp": 2, "tp": 4}, exchange)
    assert seen["onehot_moe_permute_threshold"] == threshold


@pytest.mark.parametrize(
    "local,placed,rows,routes,expected",
    [
        # 16 or more experts per rank (512 at DP 8 x TP 4, or at DP 32 x
        # TP 1): x2.5 / x3, or x2 / x2 for a placed layer.
        (16, False, None, None, (2.5, 3.0)),
        (16, True, None, None, (2.0, 2.0)),
        (64, True, None, None, (2.0, 2.0)),
        # Fewer experts per rank follow their count and the placement: 512
        # at DP 16 x TP 4 hold 8 per rank; 128 at DP 8 x TP 4, or 512 at
        # DP 32 x TP 4, hold 4.
        (8, True, None, None, (4.0, 4.0)),
        (15, False, None, None, (4.0, 5.0)),
        (8, False, None, None, (4.0, 5.0)),
        (4, True, None, None, (7.0, 7.0)),
        (7, False, None, None, (7.0, 8.5)),
        # Factors of 0 or more win, each on its own, 0 included; a negative
        # one takes the default.
        (8, True, 2.5, 3.0, (2.5, 3.0)),
        (4, False, 3.5, None, (3.5, 8.5)),
        (16, True, None, 2.5, (2.0, 2.5)),
        (16, False, 0.0, -1.0, (0.0, 3.0)),
        (8, True, 1.5, 0.0, (1.5, 0.0)),
        # A placed layer's unset routes follow its rows, explicit ones too.
        (16, True, 3.0, None, (3.0, 3.0)),
        (8, True, 2.5, -2.0, (2.5, 2.5)),
    ],
)
def test_capacity_defaults_follow_the_experts_per_rank_and_placement(
    monkeypatch, local, placed, rows, routes, expected
):
    # Not read: the factors come from the exchange's section.
    monkeypatch.setenv("TPU_MOE_A2A_CAPACITY", "9")
    factors = {}
    if rows is not None:
        factors["capacity"] = rows
    if routes is not None:
        factors["route_capacity"] = routes
    assert ragged_a2a.capacity_factors(local, placed=placed, **factors) == expected


def test_placed_and_linear_layers_get_their_own_ops_and_factors(monkeypatch):
    """At 16 members (DP16 x TP4, 28 requests x 4 tokens per engine), a layer
    TPU_EXPERT_PLACEMENT places and a layer it leaves in linear placement get
    separate ops, each built and logged with its own factors."""
    monkeypatch.setenv("LIBTPU_INIT_ARGS", f"{ragged_a2a.REMOTE_DMA_FLAG}=true")
    sc_info = SimpleNamespace(num_lanes=16, num_cores=2, num_subcores=16)
    monkeypatch.setattr(
        fused_moe_gmm.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            chip_version=pltpu.ChipVersion.TPU_7X, sparse_core=sc_info
        ),
    )
    cfg = _fake_vllm_config(28, [112, 1024], 16, draft_tokens=3)
    cfg.additional_config = exchange_config().additional_config
    cfg.model_config = SimpleNamespace(hf_text_config=SimpleNamespace(num_experts=512))
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(
        ragged_a2a, "get_dp_tp_mesh", lambda: SimpleNamespace(shape={"dp": 16, "tp": 4})
    )
    monkeypatch.setattr(ragged_a2a, "_OPS", {})
    factors, lines = [], []

    def _ragged_a2a_moe(*args, **kwargs):
        factors.append((kwargs["capacity_factor"], kwargs["route_factor"]))

    monkeypatch.setattr(ragged_a2a, "ragged_a2a_moe", _ragged_a2a_moe)
    monkeypatch.setattr(
        ragged_a2a,
        "logger",
        SimpleNamespace(
            info=lambda msg, *args: lines.append(msg % args),
            info_once=lambda *args: None,
        ),
    )

    class _Op:
        def register_fake(self, fn):
            pass

    def _jax_op(name, fn, **kwargs):
        fn(*range(len(kwargs["input_partition_specs"])))
        return _Op()

    monkeypatch.setattr(ragged_a2a.pallas, "jax_op", _jax_op)
    get_op, placements = ragged_a2a._get_op, []

    def _get_op(**kwargs):
        placements.append(kwargs["placed"])
        return get_op(**kwargs)

    monkeypatch.setattr(ragged_a2a, "_get_op", _get_op)
    # 512 experts over 64 ranks: 8 per rank.
    placed = _layer(local_experts=8, experts_per_token=10)
    linear = _layer(local_experts=8, experts_per_token=10)
    linear.layer_name = "model.layers.4.mlp.experts"
    _place(monkeypatch, placed, order=tuple(range(512))[::-1])
    ragged_a2a.prebuild_ragged_a2a_moe(placed, activation="silu")
    ragged_a2a.prebuild_ragged_a2a_moe(linear, activation="silu")
    # The placement alone tells the two ops apart.
    assert placements == [True, False] and len(ragged_a2a._OPS) == 2
    assert factors == [(4.0, 4.0), (4.0, 5.0)]
    assert lines == [
        "Ragged A2A MoE capacity x4 (routes x4) | decode step: 1056 of 1792 rows, "
        "1152 of 17920 routes per rank",
        "Ragged A2A MoE capacity x4 (routes x5) | decode step: 1056 of 1792 rows, "
        "1408 of 17920 routes per rank",
    ]


@pytest.mark.parametrize("skip", [False, True])
def test_op_never_skips_routes_by_weight(monkeypatch, skip):
    """Padded tokens reach the op unrouted (the forward drops them under
    skip_padded_tokens), so the op never skips routes by weight, with or
    without the setting."""
    seen = _exchange_keywords(monkeypatch, skip_padded_tokens=skip)
    assert seen["skip_padded_tokens"] is False


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("owner_combine", [False, True])
def test_owner_combine_reaches_the_exchange(monkeypatch, owner_combine, streamed):
    """The op hands the exchange the layer's owner combine, next to the
    streamed combine the switches give."""
    off = [] if streamed else ["a2a_streamed_combine"]
    seen = _exchange_keywords(monkeypatch, off, owner_combine=owner_combine)
    assert seen["owner_combine"] is owner_combine
    assert seen["streamed_combine"] is streamed


@pytest.mark.parametrize("owner_tail", [False, True])
def test_owner_tail_reaches_the_exchange(monkeypatch, owner_tail):
    off = [] if owner_tail else ["a2a_owner_tail"]
    seen = _exchange_keywords(monkeypatch, off, owner_combine=True)
    assert seen["owner_combine"] is True
    assert seen["owner_tail"] is owner_tail


def test_owner_tail_follows_the_layer_owner_combine(monkeypatch):
    """A layer whose owner combine is not armed gets no owner tail, whatever
    the switches say."""
    seen = _exchange_keywords(monkeypatch, owner_combine=False)
    assert seen["owner_combine"] is False
    assert seen["owner_tail"] is False
    assert seen["streamed_combine"] is True


@pytest.mark.parametrize("routing_dma", [False, True])
def test_routing_dma_knob_reaches_the_exchange(monkeypatch, routing_dma):
    seen = _exchange_keywords(monkeypatch, [] if routing_dma else ["a2a_routing_dma"])
    assert seen["routing_dma"] is routing_dma


@pytest.mark.parametrize("row_gather", [False, True])
@pytest.mark.parametrize("row_scatter", [False, True])
def test_row_copy_paths_reach_the_exchange(monkeypatch, row_gather, row_scatter):
    off = [
        name
        for name, on in (
            ("a2a_row_gather", row_gather),
            ("a2a_row_scatter", row_scatter),
            # The send index layout needs the row scatter.
            ("a2a_send_rows_minor", row_scatter),
        )
        if not on
    ]
    seen = _exchange_keywords(monkeypatch, off)
    assert seen["sorted_plan"] is True
    assert seen["row_gather"] is row_gather
    assert seen["row_scatter"] is row_scatter


@pytest.mark.parametrize("path", ["a2a_row_gather", "a2a_row_scatter"])
def test_row_copy_paths_need_the_sorted_plan(monkeypatch, path):
    other = {"a2a_row_gather": "a2a_row_scatter", "a2a_row_scatter": "a2a_row_gather"}
    with pytest.raises(ValueError, match=f"{path} needs a2a_sorted_plan"):
        _exchange_keywords(monkeypatch, ["a2a_sorted_plan", other[path]])


@pytest.mark.parametrize("rows_minor", [False, True])
def test_send_index_layout_reaches_the_exchange(monkeypatch, rows_minor):
    off = [] if rows_minor else ["a2a_send_rows_minor"]
    seen = _exchange_keywords(monkeypatch, off)
    assert seen["row_scatter"] is True
    assert seen["send_index_rows_minor"] is rows_minor


def test_send_index_layout_needs_the_row_scatter(monkeypatch):
    with pytest.raises(ValueError, match="a2a_send_rows_minor needs a2a_row_scatter"):
        _exchange_keywords(monkeypatch, ["a2a_row_scatter"])
    seen = _exchange_keywords(monkeypatch, ["a2a_row_scatter", "a2a_send_rows_minor"])
    assert seen["row_scatter"] is False
    assert seen["send_index_rows_minor"] is False


@pytest.mark.parametrize("plan_kernel", [False, True])
def test_plan_kernel_path_reaches_the_exchange(monkeypatch, plan_kernel):
    seen = _exchange_keywords(monkeypatch, [] if plan_kernel else ["a2a_plan_kernel"])
    assert seen["sorted_plan"] is True
    assert seen["plan_kernel"] is plan_kernel


def test_plan_kernel_needs_the_sorted_plan(monkeypatch):
    off = [
        "a2a_sorted_plan",
        "a2a_row_gather",
        "a2a_row_scatter",
        "a2a_send_rows_minor",
    ]
    with pytest.raises(ValueError, match="a2a_plan_kernel needs a2a_sorted_plan"):
        _exchange_keywords(monkeypatch, off)
    seen = _exchange_keywords(monkeypatch, [*off, "a2a_plan_kernel"])
    assert seen["sorted_plan"] is False
    assert seen["plan_kernel"] is False


@pytest.mark.parametrize(
    "path,keyword",
    [
        ("a2a_fp8_dispatch", "fp8_dispatch"),
        ("a2a_route_plan", "route_plan_kernel"),
        ("a2a_sc_dispatch", "sc_dispatch"),
        ("a2a_fp8_combine", "fp8_combine"),
        ("a2a_fused_expert_mlp", "fused_expert_mlp"),
        ("a2a_weight_lookahead", "weight_lookahead"),
    ],
)
@pytest.mark.parametrize("on", [False, True])
def test_dispatch_and_expert_paths_reach_the_exchange(monkeypatch, path, keyword, on):
    seen = _exchange_keywords(monkeypatch, [] if on else [path], owner_combine=True)
    assert seen[keyword] is on


@pytest.mark.parametrize(
    "settings,keywords",
    [
        (
            {},
            dict(
                use_sparse_core=True, owner_output_mode="off", dense_expert_threshold=0
            ),
        ),
        (
            dict(
                use_sparse_core=False, owner_output_mode="on", dense_expert_threshold=8
            ),
            dict(
                use_sparse_core=False, owner_output_mode="on", dense_expert_threshold=8
            ),
        ),
    ],
)
def test_main_settings_reach_the_exchange_from_the_section(
    monkeypatch, settings, keywords
):
    """The exchange's stand-ins for USE_MOE_SPARSE_CORE,
    TPU_MOE_OWNER_OUTPUT_MODE and TPU_MOE_DENSE_EXPERT_THRESHOLD come from
    the section, with main's defaults; main's variables do not reach it."""
    for name, value in (
        ("USE_MOE_SPARSE_CORE", "0"),
        ("TPU_MOE_OWNER_OUTPUT_MODE", "on"),
        ("TPU_MOE_DENSE_EXPERT_THRESHOLD", "64"),
    ):
        monkeypatch.setenv(name, value)
    seen = _exchange_keywords(monkeypatch, owner_combine=True, **settings)
    assert {name: seen[name] for name in keywords} == keywords


def test_op_leaves_the_stages_to_the_exchange(monkeypatch):
    """The op passes no SC dispatch stages and no expert kernel row stage
    slots: the exchange takes its tuned stages for the layout and the most
    stage slots that fit VMEM (`tuned_stages`, `scatter_moe_stage`)."""
    seen = _exchange_keywords(monkeypatch, owner_combine=True)
    assert "sc_dispatch_stages" not in seen
    assert "scatter_stage_slots" not in seen


# EP rank 3 of the 8 ranks the admission tests run on.
WORLD, RANK = 8, 3


def _layer(local_experts=8, **overrides):
    par = dict(use_ep=True, tp_size=1, ep_size=WORLD, ep_rank=RANK, enable_eplb=False)
    cfg = dict(
        is_sequence_parallel=False, pcp_size=1, experts_per_token=2, num_experts=64
    )
    manager = dict(num_fused_shared_experts=0, expert_mask=None)
    for key, value in overrides.items():
        (par if key in par else manager if key in manager else cfg)[key] = value
    cfg.setdefault("num_logical_experts", cfg["num_experts"])
    return SimpleNamespace(
        moe_config=SimpleNamespace(moe_parallel_config=SimpleNamespace(**par), **cfg),
        expert_map_manager=SimpleNamespace(**manager),
        w13_weight=torch.empty(local_experts, 1, 1),
        layer_name="model.layers.3.mlp.experts",
    )


def _place(monkeypatch, layer, listed=(3,), order=(1, 0, 3, 2)):
    """An expert placement table that lists the table layers ``listed`` (None:
    no table), and ``layer``'s experts stored in ``order`` (None: not placed)."""
    placement = None
    if listed is not None:
        placement = expert_placement.Placement(
            experts=64, shards=WORLD, layers={i: () for i in listed}
        )
    monkeypatch.setattr(expert_placement, "current", lambda: placement)
    if order is not None:
        setattr(layer, expert_placement.EXPERT_ORDER_ATTR, order)


@pytest.mark.parametrize(
    "overrides,float32_weights,chunk_size,stages,refusal",
    [
        ({}, False, 0, 1, None),
        ({"use_ep": False}, False, 0, 1, "expert parallelism"),
        # Under PP the EP group spans one stage: named as PP, not as EP.
        ({"ep_size": 4}, False, 0, 2, "pipeline parallelism"),
        # A draft replicated below the target's TP: EP over the DP group.
        ({"ep_size": 2, "ep_rank": 1}, False, 0, 1, "replicated below"),
        # EP rank equal to the global rank, EP group smaller than the world.
        ({"ep_size": 4}, False, 0, 1, "replicated below"),
        ({"ep_rank": 5}, False, 0, 1, "EP over every rank in rank order"),
        ({"enable_eplb": True}, False, 0, 1, "EPLB"),
        ({"num_fused_shared_experts": 1}, False, 0, 1, "shared experts fused"),
        ({"expert_mask": torch.ones(64)}, False, 0, 1, "shared experts fused"),
        # EPLB's redundant experts: more physical experts than logical ones.
        ({"num_logical_experts": 56}, False, 0, 1, "one expert per logical"),
        ({}, False, 64, 1, "TPU_MOE_COLLECTION_CHUNK_SIZE"),
        ({"tp_size": 2}, False, 0, 1, "TPU_MOE_HIERARCHICAL_EP"),
        ({"is_sequence_parallel": True}, False, 0, 1, "sequence-parallel"),
        ({"pcp_size": 2}, False, 0, 1, "prefill context parallelism"),
        ({"num_experts": 1 << 15}, False, 0, 1, None),
        ({"num_experts": (1 << 15) + 1}, False, 0, 1, "at most 32768 experts"),
        # 60 experts over 8 ranks: 8 on the first four ranks, 7 on the rest.
        ({"num_experts": 60}, False, 0, 1, "same number of experts on every EP"),
        ({}, True, 0, 1, "tpu_moe_topk_weights_float32"),
    ],
)
def test_admission_names_what_the_exchange_cannot_serve(
    monkeypatch, overrides, float32_weights, chunk_size, stages, refusal
):
    monkeypatch.setattr(
        envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", chunk_size, raising=False
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: WORLD)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: RANK)
    monkeypatch.setattr(ragged_a2a, "get_pipeline_stage", lambda: (0, stages))
    method = SimpleNamespace(_tpu_topk_weights_float32=float32_weights)
    layer = _layer(**overrides)
    reason = ragged_a2a.ragged_a2a_unsupported_reason(layer, method)
    if refusal is None:
        assert reason is None
        ragged_a2a.admit_ragged_a2a(layer, method)
        return
    assert refusal in reason
    with pytest.raises(NotImplementedError, match="tpu_moe_exchange"):
        ragged_a2a.admit_ragged_a2a(layer, method)


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("scaled", [True, False])
@pytest.mark.parametrize("placed", [False, True])
def test_prebuild_arms_the_layer_and_builds_its_ops(monkeypatch, scaled, placed, skip):
    cfg = exchange_config(skip_padded_tokens=skip)
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: cfg)
    built = []
    monkeypatch.setattr(ragged_a2a, "_get_op", lambda **kw: built.append(kw))
    layer = _layer()
    if placed:
        _place(monkeypatch, layer)
    ragged_a2a.prebuild_ragged_a2a_moe(layer, activation="silu", scaled=scaled)
    assert getattr(layer, ragged_a2a.OWNER_SHARED_OUTPUT_ATTR) is None
    # No owner-combine facts on the layer: only the plain op.
    assert getattr(layer, decode_switches.OWNER_COMBINE_ATTR) is False
    assert [kw["shared"] for kw in built] == [False]
    assert all(kw["scaled"] is scaled and kw["topk"] == 2 for kw in built)
    # The layer's placement and experts per rank pick its capacity factors,
    # also in the forwards.
    assert all(kw["placed"] is placed for kw in built)
    assert all(kw["local_num_experts"] == 8 for kw in built)
    assert getattr(layer, ragged_a2a.PLACED_ATTR) is placed
    # The forward drops padded routes as the section says.
    assert getattr(layer, ragged_a2a.DROP_PADDED_ATTR) is skip


def test_placed_layers_are_the_tables_layers_in_order():
    placement = expert_placement.Placement(experts=64, shards=8, layers={7: (), 2: ()})
    assert ragged_a2a.placed_layers(placement) == (2, 7)
    assert ragged_a2a.placed_layers(None) == ()


@pytest.mark.parametrize(
    "listed, order", [((3,), None), ((5,), (1, 0, 3, 2)), (None, (1, 0, 3, 2))]
)
def test_prebuild_refuses_a_layer_its_placement_disagrees_with(
    monkeypatch, listed, order
):
    """The exchange sizes the layers `placed_layers` lists as placed; a layer
    whose experts are stored in a placed order without being listed (also
    with no placement table), or listed without that order, fails at weight
    load."""
    cfg = exchange_config()
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(ragged_a2a, "_get_op", lambda **kw: None)
    layer = _layer()
    _place(monkeypatch, layer, listed=listed, order=order)
    with pytest.raises(ValueError, match="model.layers.3.mlp.experts: the expert"):
        ragged_a2a.prebuild_ragged_a2a_moe(layer, activation="silu")


def test_prebuild_refuses_a_config_without_the_exchange_section(monkeypatch):
    """The exchange's settings come from the config vLLM sets while it loads
    weights, never from the environment."""
    monkeypatch.setenv("TPU_MOE_RAGGED_A2A", "1")
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(ragged_a2a, "_get_op", lambda **kw: None)
    with pytest.raises(ValueError, match="needs additional_config.tpu_moe_exchange"):
        ragged_a2a.prebuild_ragged_a2a_moe(_layer(), activation="silu")


@pytest.mark.parametrize(
    "libtpu_args, on",
    [
        ("", False),
        ("--xla_mosaic_unsafe_allow_multicore_remote_dma", True),
        ("--a=1 --xla_mosaic_unsafe_allow_multicore_remote_dma=true", True),
        ("--xla_mosaic_unsafe_allow_multicore_remote_dma=1", True),
        ("--xla_mosaic_unsafe_allow_multicore_remote_dma=false", False),
        (
            "--xla_mosaic_unsafe_allow_multicore_remote_dma=true "
            "--xla_mosaic_unsafe_allow_multicore_remote_dma=false",
            False,
        ),
        ("--xla_mosaic_unsafe_allow_multicore_remote_dma_x=true", False),
        # absl's negation, the last occurrence winning.
        (
            "--xla_mosaic_unsafe_allow_multicore_remote_dma=true "
            "--noxla_mosaic_unsafe_allow_multicore_remote_dma",
            False,
        ),
        (
            "--noxla_mosaic_unsafe_allow_multicore_remote_dma "
            "--xla_mosaic_unsafe_allow_multicore_remote_dma",
            True,
        ),
    ],
)
def test_libtpu_flag_on_reads_the_last_setting(monkeypatch, libtpu_args, on):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", libtpu_args)
    assert envs.libtpu_flag_on(ragged_a2a.REMOTE_DMA_FLAG) is on


@pytest.mark.parametrize(
    "sc_dispatch, sparse_core, flag, armed",
    [
        # A TPU with a SparseCore its kernels take: the path runs with
        # libtpu's flag and is refused without it (None).
        (True, True, True, True),
        (True, True, False, None),
        # Any other TPU: the path is off, with the flag or without it.
        (True, False, True, False),
        (True, False, False, False),
        # The path switched off.
        (False, True, False, False),
    ],
)
def test_the_sc_dispatch_needs_a_sparse_core_and_the_remote_dma_flag(
    monkeypatch, sc_dispatch, sparse_core, flag, armed
):
    """Weight load settles the SC dispatch before it builds the layer's ops:
    off, logged once, on a TPU without a SparseCore its kernels take
    (`get_sparse_core_info` None), so the ops and the forward, which takes
    the recorded exchange, run the capacity exchange; refused, naming the
    fix, where it runs without the flag its remote copies need."""
    monkeypatch.setenv(
        "LIBTPU_INIT_ARGS", f"{ragged_a2a.REMOTE_DMA_FLAG}=true" if flag else ""
    )
    monkeypatch.setattr(
        ragged_a2a, "get_sparse_core_info", lambda: object() if sparse_core else None
    )
    warned = []
    monkeypatch.setattr(
        ragged_a2a.logger,
        "warning_once",
        lambda msg, *args: warned.append(msg % args),
    )
    off = [] if sc_dispatch else ["a2a_sc_dispatch"]
    cfg = exchange_config({"off": off})
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: cfg)
    built = []
    monkeypatch.setattr(
        ragged_a2a, "_get_op", lambda **kw: built.append(kw["exchange"])
    )
    layer = _layer()
    if armed is None:
        with pytest.raises(ValueError, match=r"a2a_sc_dispatch.*LIBTPU_INIT_ARGS"):
            ragged_a2a.prebuild_ragged_a2a_moe(layer, activation="silu")
        assert not hasattr(layer, ragged_a2a.EXCHANGE_ATTR)
        assert not built
        return
    ragged_a2a.prebuild_ragged_a2a_moe(layer, activation="silu")
    exchange = getattr(layer, ragged_a2a.EXCHANGE_ATTR)
    assert dict(exchange)["sc_dispatch"] is armed
    assert built and all(b == exchange for b in built)
    said = [w for w in warned if "a2a_sc_dispatch" in w]
    assert len(said) == (sc_dispatch and not sparse_core)


@pytest.mark.parametrize("placed", [False, True])
def test_forward_takes_the_op_prebuild_built(monkeypatch, placed):
    """The forward hands its layer's recorded placement and exchange paths and
    its experts per rank to the op lookup, so it finds the op prebuild built at
    weight load instead of building another while it is traced."""
    monkeypatch.setattr(
        ragged_a2a, "get_dp_tp_mesh", lambda: SimpleNamespace(shape={"dp": 2, "tp": 4})
    )
    monkeypatch.setattr(ragged_a2a, "_OPS", {})
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", exchange_config)
    monkeypatch.setattr(ragged_a2a, "_routed_rows_per_decode_step", lambda topk: 0)
    monkeypatch.setattr(ragged_a2a, "ragged_a2a_moe", lambda *args, **kwargs: None)
    called = []

    class _Op:
        def register_fake(self, fn):
            pass

        def __call__(self, *args):
            called.append(self)
            return args[0]

    monkeypatch.setattr(ragged_a2a.pallas, "jax_op", lambda name, fn, **kw: _Op())
    layer = _layer(local_experts=4)
    if placed:
        _place(monkeypatch, layer, order=tuple(range(32))[::-1])
    ragged_a2a.prebuild_ragged_a2a_moe(layer, activation="silu")
    (op,) = ragged_a2a._OPS.values()
    tokens, hidden = 4, 8
    ragged_a2a.ragged_a2a_fused_moe_gmm(
        torch.zeros(tokens, hidden),
        layer.w13_weight,
        torch.zeros(4, 1, hidden),
        torch.zeros(4, 1, 1),
        torch.zeros(4, 1, hidden),
        torch.zeros(tokens, 2),
        torch.zeros(tokens, 2, dtype=torch.int32),
        torch.zeros((), dtype=torch.int32),
        topk=2,
        activation="silu",
        exchange=getattr(layer, ragged_a2a.EXCHANGE_ATTR),
        placed=getattr(layer, ragged_a2a.PLACED_ATTR),
    )
    assert called == [op] and len(ragged_a2a._OPS) == 1


@pytest.mark.parametrize("off", [[], ["a2a_streamed_combine"]])
def test_prebuild_records_the_exchange_of_the_current_config(monkeypatch, off):
    """Weight load resolves the layer's paths from the engine's config, which
    vLLM sets only while it loads, and records them for the forwards."""
    cfg = exchange_config({"off": off})
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: cfg)
    built = []
    monkeypatch.setattr(ragged_a2a, "_get_op", lambda **kw: built.append(kw))
    layer = _layer()
    ragged_a2a.prebuild_ragged_a2a_moe(layer, activation="silu")
    exchange = getattr(layer, ragged_a2a.EXCHANGE_ATTR)
    assert [kw["exchange"] for kw in built] == [exchange]
    assert dict(exchange)["streamed_combine"] is (not off)


def _dp2_tp4_layout(monkeypatch, **changes):
    """vLLM's groups as rank 5 of DP 2 x TP 4 sees them (DP rank 1, TP rank
    1), with ``changes`` replacing entries; the mesh holds devices 0..7."""
    layout = dict(
        world=8,
        rank=5,
        stages=1,
        dp=SimpleNamespace(world_size=2, rank_in_group=1, ranks=[1, 5]),
        tp=SimpleNamespace(world_size=4, rank_in_group=1, ranks=[4, 5, 6, 7]),
        ep=SimpleNamespace(world_size=8, rank_in_group=5, ranks=list(range(8))),
        ep_devices=tuple(range(8)),
    )
    layout.update(changes)
    monkeypatch.setattr(ragged_a2a, "_MESH", None)
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: layout["dp"])
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: layout["tp"])
    monkeypatch.setattr(parallel_state, "get_ep_group", lambda: layout["ep"])
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: layout["rank"])
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: layout["world"])
    monkeypatch.setattr(ragged_a2a, "get_pipeline_stage", lambda: (0, layout["stages"]))
    monkeypatch.setattr(ep_mesh, "ep_device_ids", lambda: layout["ep_devices"])
    devices = np.array([SimpleNamespace(id=i) for i in range(8)]).reshape(2, 4)
    mesh = SimpleNamespace(devices=devices, shape={"dp": 2, "tp": 4})
    monkeypatch.setattr(ragged_a2a.pallas, "get_pallas_mesh", lambda **kw: mesh)
    return mesh


def test_mesh_takes_the_rank_aligned_layout(monkeypatch):
    mesh = _dp2_tp4_layout(monkeypatch)
    assert ragged_a2a.get_dp_tp_mesh() is mesh
    assert ragged_a2a.get_dp_tp_mesh() is mesh


@pytest.mark.parametrize(
    "changes,bad",
    [
        # DP groups that are not strided by TP.
        (
            {"dp": SimpleNamespace(world_size=2, rank_in_group=1, ranks=[4, 5])},
            "dp group",
        ),
        (
            {"tp": SimpleNamespace(world_size=4, rank_in_group=1, ranks=[1, 3, 5, 7])},
            "tp group",
        ),
        ({"rank": 6}, "'rank'"),
        ({"world": 16}, "world"),
        ({"stages": 2}, "pipeline stages"),
        (
            {"ep": SimpleNamespace(world_size=4, rank_in_group=1, ranks=[4, 5, 6, 7])},
            "ep group",
        ),
    ],
)
def test_mesh_refuses_a_misaligned_layout(monkeypatch, changes, bad):
    _dp2_tp4_layout(monkeypatch, **changes)
    with pytest.raises(NotImplementedError, match=bad):
        ragged_a2a.get_dp_tp_mesh()


def test_mesh_refuses_devices_out_of_ep_rank_order(monkeypatch):
    _dp2_tp4_layout(monkeypatch, ep_devices=(1, 0, 2, 3, 4, 5, 6, 7))
    with pytest.raises(RuntimeError, match="rank order"):
        ragged_a2a.get_dp_tp_mesh()


@pytest.mark.parametrize("scaled", [True, False])
@pytest.mark.parametrize("shared", [False, True])
def test_bridge_hands_the_op_rank_operands_and_returns_local_tokens(
    monkeypatch, shared, scaled
):
    """The torch bridge: every operand gains the two unit mesh axes, the ids
    go in as int32 and the first expert as a 1-element vector, and the op's
    [1, 1, S, H] result comes back as the tokens' [S, H]. With the owner
    combine's shared-expert partial, the op built takes it as a last operand
    and hands it to the exchange, which gets the op's operands in their order;
    unscaled experts send no scales and the exchange gets ``None`` for both."""
    monkeypatch.setattr(
        ragged_a2a, "get_dp_tp_mesh", lambda: SimpleNamespace(shape={"dp": 2, "tp": 4})
    )
    monkeypatch.setattr(ragged_a2a, "_OPS", {})
    monkeypatch.setattr(ragged_a2a, "get_current_vllm_config_or_none", lambda: None)
    seen = {}

    def _ragged_a2a_moe(*args, **kwargs):
        seen["exchange"] = (args, kwargs)

    monkeypatch.setattr(ragged_a2a, "ragged_a2a_moe", _ragged_a2a_moe)

    class _Op:
        def register_fake(self, fn):
            pass

        def __call__(self, *args):
            seen["args"] = args
            seen["body"](*args)
            return args[0] + 1

    def _jax_op(name, fn, **kwargs):
        seen["body"] = fn
        seen["specs"] = kwargs["input_partition_specs"]
        return _Op()

    monkeypatch.setattr(ragged_a2a.pallas, "jax_op", _jax_op)
    tokens, hidden, topk = 6, 32, 2
    x = torch.randn(tokens, hidden).to(torch.bfloat16)
    w1 = torch.randn(4, hidden, 16)
    w2 = torch.randn(4, 8, hidden)
    s1, s2 = torch.randn(4, 1, 16), torch.randn(4, 1, hidden)
    weights = torch.rand(tokens, topk).to(torch.bfloat16)
    ids = torch.randint(0, 8, (tokens, topk), dtype=torch.int64)
    experts_start = torch.tensor(4, dtype=torch.int32)
    shared_output = torch.randn(tokens, hidden) if shared else None
    exchange = ragged_a2a.layer_exchange(
        decode_switches.get(None), decode_switches.MoeExchange(), owner_combine=shared
    )
    if not scaled:
        s1 = s2 = None
    out = ragged_a2a.ragged_a2a_fused_moe_gmm(
        hidden_states=x,
        w1=w1,
        w2=w2,
        w1_scale=s1,
        w2_scale=s2,
        topk_weights=weights,
        topk_ids=ids,
        experts_start=experts_start,
        topk=topk,
        activation="silu",
        exchange=exchange,
        shared_output=shared_output,
        owner_combine=shared,
    )
    args = seen["args"]
    scales = (s1, s2) if scaled else ()
    want = (x, w1, w2, *scales, weights, ids.to(torch.int32), experts_start.reshape(1))
    if shared:
        want += (shared_output.to(x.dtype),)
    assert len(seen["specs"]) == len(want)
    assert [tuple(a.shape) for a in args] == [(1, 1, *t.shape) for t in want]
    for got, t in zip(args, want, strict=True):
        assert got.dtype == t.dtype
        assert torch.equal(got.reshape(t.shape), t)
    assert args[len(scales) + 4].dtype == torch.int32
    assert out.shape == x.shape and torch.equal(out, x + 1)
    exchange_args, exchange_kwargs = seen["exchange"]
    want_exchange = args[:8] if scaled else (*args[:3], None, None, *args[3:6])
    assert len(exchange_args) == len(want_exchange) == 8
    for got, operand in zip(exchange_args, want_exchange, strict=True):
        assert got is operand
    assert exchange_kwargs["owner_combine"] is shared
    if shared:
        assert exchange_kwargs["shared"] is args[-1]
    else:
        assert "shared" not in exchange_kwargs


def test_the_op_needs_both_scales_or_neither(monkeypatch):
    monkeypatch.setattr(ragged_a2a, "_get_op", lambda **kw: None)
    with pytest.raises(ValueError, match="both expert scales or neither"):
        ragged_a2a.ragged_a2a_fused_moe_gmm(
            torch.zeros(4, 8),
            torch.zeros(2, 8, 8),
            torch.zeros(2, 4, 8),
            torch.zeros(2, 1, 8),
            None,
            torch.zeros(4, 2),
            torch.zeros(4, 2, dtype=torch.int32),
            torch.zeros((), dtype=torch.int32),
            topk=2,
            activation="silu",
            exchange=(),
        )


@pytest.mark.parametrize("kernel_rows, admitted", [(10, False), (16, True)])
def test_row_gather_needs_the_expert_kernel_to_take_its_16_row_tiles(
    monkeypatch, kernel_rows, admitted
):
    """The row gather hands the expert kernel whole 16-row tiles of routes:
    where the routes are not whole tiles, the kernel's admission at the
    padded count decides (`_padded_gather_admitted`), which the one-hot
    bounds no longer limit; whole tiles need no second check."""
    asked = []

    def supported(lhs, *experts, stage, **admission):
        asked.append(
            (
                admission["num_routes"],
                admission["max_local_routes"],
                admission["row_gather"],
            )
        )
        # The expert kernel's VMEM holds ``kernel_rows`` rows.
        return admission["num_routes"] <= kernel_rows

    monkeypatch.setattr(ragged_a2a_core, "scatter_moe_supported", supported)
    admission = dict(num_routes=10, max_local_routes=10, row_gather=False)
    got = ragged_a2a_core._padded_gather_admitted(
        "lhs", ("w1", "w2"), stage="stage", admission=admission
    )
    assert got is admitted
    assert asked == [(16, 16, True)]
    asked.clear()
    whole = dict(admission, num_routes=32, max_local_routes=32)
    assert ragged_a2a_core._padded_gather_admitted(
        "lhs", ("w1", "w2"), stage="stage", admission=whole
    )
    assert asked == []
