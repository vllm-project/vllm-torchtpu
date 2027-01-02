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
"""Which layouts and tensors the hierarchical TP4 all-reduce takes.

`test_tp4_all_reduce_multichip.py` runs the armed op on real ranks.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.models.qwen3_5.experimental.ops import tp4_all_reduce

TWO_CHIPS = [(0, 0), (0, 1), (1, 0), (1, 1)]
# Global rank r runs on device TPU7X_DEVICES[r], as on a tpu7x host.
TPU7X_DEVICES = (0, 1, 4, 5, 6, 7, 2, 3)
# One chip per pair of device ids, as device coordinates group them.
CHIPS = [[0, 1], [2, 3], [4, 5], [6, 7]]
# Device coordinates that pair the device ids otherwise.
CHIPS_INTERLEAVED = [[0, 2], [1, 3], [4, 6], [5, 7]]


@pytest.mark.parametrize(
    "groups, ok",
    [
        pytest.param([TWO_CHIPS, [(2, 0), (2, 1), (3, 0), (3, 1)]], True, id="pairs"),
        pytest.param([[(0, 0), (1, 0), (0, 1), (1, 1)]], False, id="pairs_split"),
        pytest.param([[(0, 0), (0, 1), (0, 0), (0, 1)]], False, id="one_chip"),
        pytest.param([[(0, 1), (0, 0), (1, 0), (1, 1)]], False, id="cores_swapped"),
        pytest.param([[(0, 0), (1, 1), (2, 0), (2, 1)]], False, id="first_pair_split"),
        pytest.param([[(0, 0), (0, 1), (1, 0), (2, 1)]], False, id="second_pair_split"),
        pytest.param(
            [TWO_CHIPS, [(2, 0), (3, 0), (2, 1), (3, 1)]], False, id="one_bad"
        ),
        pytest.param(None, False, id="placement_unknown"),
    ],
)
def test_placement_reason(monkeypatch, groups, ok):
    """Every TP group must be TP ranks 0, 1 on one chip and 2, 3 on another."""
    dp_size = 1 if groups is None else len(groups)
    monkeypatch.setattr(tp4_all_reduce, "_tp_group_placement", lambda dp, tp: groups)
    reason = tp4_all_reduce._placement_reason(dp_size)
    assert (reason is None) == ok, reason


def _patch_world(monkeypatch, devices, chips, ranks=None):
    """Rank `ranks[i]` (default i) on `devices[i]`; JAX groups the devices into
    `chips` (None: no device coordinates)."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import chip_topology, mesh_utils

    if ranks is None:
        ranks = tuple(range(len(devices)))
    layout = SimpleNamespace(ranks=ranks, device_ids=devices)
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: "world")
    monkeypatch.setattr(mesh_utils, "get_cp_group_layout", lambda group: layout)
    topology = None if chips is None else chip_topology.ChipTopology(chips, [])
    monkeypatch.setattr(chip_topology, "get_chip_topology", lambda: topology)


@pytest.mark.parametrize(
    "devices, chips, ranks, expected",
    [
        pytest.param(
            TPU7X_DEVICES,
            CHIPS,
            None,
            [[(0, 0), (0, 1), (2, 0), (2, 1)], [(3, 0), (3, 1), (1, 0), (1, 1)]],
            id="coords",
        ),
        pytest.param(
            TPU7X_DEVICES,
            CHIPS_INTERLEAVED,
            None,
            [[(0, 0), (1, 0), (2, 0), (3, 0)], [(2, 1), (3, 1), (0, 1), (1, 1)]],
            id="coords_not_id_pairs",
        ),
        pytest.param(
            tuple(d + 8 for d in TPU7X_DEVICES),
            [[d + 8 for d in chip] for chip in CHIPS],
            None,
            [[(0, 0), (0, 1), (2, 0), (2, 1)], [(3, 0), (3, 1), (1, 0), (1, 1)]],
            id="coords_ids_outside_the_world",
        ),
        pytest.param(TPU7X_DEVICES, None, None, None, id="no_coords"),
        pytest.param(TPU7X_DEVICES, CHIPS[:3], None, None, id="coords_miss_a_device"),
        pytest.param(tuple(range(8, 16)), None, None, None, id="ids_outside_the_world"),
        pytest.param(
            TPU7X_DEVICES, CHIPS, (1, 0, 2, 3, 4, 5, 6, 7), None, id="ranks_reordered"
        ),
    ],
)
def test_tp_group_placement_follows_each_rank_device(
    monkeypatch, devices, chips, ranks, expected
):
    """Each rank is placed by the coordinates of the device it reports, not by
    its position in the runtime's device order; unknown when some rank's
    device has no coordinates (never guessed from device ids) or the layout
    does not list the ranks in order."""
    _patch_world(monkeypatch, devices, chips, ranks)
    assert tp4_all_reduce._tp_group_placement(2, 4) == expected


def test_placement_refuses_ranks_split_across_chips(monkeypatch):
    """TP ranks 0 and 1 on two chips: refused, although rank r would sit on
    device r of the runtime's order."""
    _patch_world(monkeypatch, (0, 2, 1, 3, 4, 6, 5, 7), CHIPS)
    assert tp4_all_reduce._placement_reason(2) is not None


@pytest.mark.parametrize(
    "overrides, bad",
    [
        pytest.param({}, None, id="dp2_tp4"),
        pytest.param({"tp_size": 2}, "tp size", id="tp2"),
        pytest.param({"world": 16}, "world", id="world_not_dp_x_tp"),
        pytest.param({"stages": 2}, "pipeline stages", id="pipeline"),
        pytest.param({"rank": 6}, "rank", id="rank_not_dp_major"),
        pytest.param({"tp_ranks": (0, 1, 2, 3)}, "tp group", id="tp_group"),
        pytest.param({"ep": False}, "dp engines in lockstep", id="dp2_without_ep"),
        pytest.param(
            {"dp_size": 1, "world": 4, "rank": 1, "tp_ranks": (0, 1, 2, 3)},
            None,
            id="dp1_with_ep",
        ),
        # vLLM builds the EP group over every rank of a MoE model, with or
        # without --enable-expert-parallel.
        pytest.param(
            {
                "ep": False,
                "dp_size": 1,
                "world": 4,
                "rank": 1,
                "tp_ranks": (0, 1, 2, 3),
            },
            None,
            id="dp1_moe_without_ep_flag",
        ),
        pytest.param(
            {
                "ep_world": None,
                "dp_size": 1,
                "world": 4,
                "rank": 1,
                "tp_ranks": (0, 1, 2, 3),
            },
            "ep group over every rank",
            id="dp1_no_ep_group",
        ),
        pytest.param({"ep_world": 4}, "ep group over every rank", id="ep_group_short"),
        pytest.param(
            {"multimodal": True}, "multimodal inputs at dp > 1", id="dp2_multimodal"
        ),
        pytest.param(
            {
                "multimodal": True,
                "dp_size": 1,
                "world": 4,
                "rank": 1,
                "tp_ranks": (0, 1, 2, 3),
            },
            None,
            id="dp1_multimodal",
        ),
    ],
)
def test_layout_reason(monkeypatch, overrides, bad):
    """TP rank 1 of DP rank `dp_size - 1` in DP x TP 4: global rank 5 in TP
    group 4-7 at DP 2. DP engines that run apart (no EP) are refused, and so
    is a layout without an EP group over every rank, whose op mesh placement
    no EP group records for the compile cache key, and a multimodal model at
    DP > 1."""
    import torch.distributed as dist
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import ep_mesh, mesh_utils

    v = dict(
        tp_size=4,
        world=8,
        stages=1,
        rank=5,
        tp_ranks=(4, 5, 6, 7),
        dp_size=2,
        ep=True,
        multimodal=False,
        ep_world="world",
    )
    v.update(overrides)
    ep_world = v["world"] if v["ep_world"] == "world" else v["ep_world"]
    ep_group = None if ep_world is None else SimpleNamespace(world_size=ep_world)
    monkeypatch.setattr(ep_mesh, "get_ep_group", lambda: ep_group)
    dp = SimpleNamespace(world_size=v["dp_size"], rank_in_group=v["dp_size"] - 1)
    tp = SimpleNamespace(
        world_size=v["tp_size"], rank_in_group=1, ranks=list(v["tp_ranks"])
    )
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: dp)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp)
    monkeypatch.setattr(dist, "get_rank", lambda: v["rank"])
    monkeypatch.setattr(dist, "get_world_size", lambda: v["world"])
    monkeypatch.setattr(mesh_utils, "get_pipeline_stage", lambda: (0, v["stages"]))
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=v["dp_size"], enable_expert_parallel=v["ep"]
        ),
        model_config=SimpleNamespace(supports_multimodal_inputs=v["multimodal"]),
    )
    reason = tp4_all_reduce._layout_reason(vllm_config)
    if bad is None:
        assert reason is None
    else:
        assert reason is not None and f"'{bad}'" in reason, reason


@pytest.mark.parametrize(
    "orders, ok",
    [
        pytest.param((), True, id="no_ep_mesh"),
        pytest.param((TPU7X_DEVICES,), True, id="ep_mesh_in_rank_order"),
        pytest.param((tuple(range(8)),), False, id="ep_mesh_in_device_id_order"),
        pytest.param(
            (TPU7X_DEVICES, tuple(range(8))), False, id="one_of_two_in_id_order"
        ),
    ],
)
def test_mesh_order_reason(monkeypatch, orders, ok):
    """The op's mesh orders the devices by rank, so every EP mesh in its
    programs must too (`ep_mesh.ep_mesh_order_reason`, whose placement record
    tests/distributed/test_ep_mesh.py covers)."""
    from vllm_torchtpu.distributed import ep_mesh

    _patch_world(monkeypatch, TPU7X_DEVICES, CHIPS)
    monkeypatch.setattr(ep_mesh, "ep_device_ids", lambda: None)
    mesh_cache = {(f"ep{i}", order): object() for i, order in enumerate(orders)}
    monkeypatch.setattr(ep_mesh, "_MESH_CACHE", mesh_cache)
    reason = tp4_all_reduce._mesh_order_reason()
    assert (reason is None) == ok, reason


@pytest.mark.parametrize(
    "reasons, others, armed",
    [
        pytest.param((None, None, None), [None, None], True, id="armed"),
        pytest.param(("layout", None, None), [None], False, id="layout"),
        pytest.param((None, "placement", None), [None, None], False, id="placement"),
        pytest.param((None, None, "mesh order"), [None, None], False, id="mesh_order"),
        pytest.param(
            (None, None, None), ["rank 3 refuses"], False, id="other_rank_layout"
        ),
        pytest.param(
            (None, None, None),
            [None, "rank 3 refuses"],
            False,
            id="other_rank_placement_or_order",
        ),
    ],
)
def test_setup_agrees_on_every_rank(monkeypatch, reasons, others, armed):
    """setup returns this rank's TP group and builds the op only when no rank
    refuses, in either round: the layout, then the placement and EP mesh
    order. `others` is the other rank's reason in each round that runs."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import hier_reduce_scatter as hrs

    layout, placement, order = reasons
    vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=2))
    monkeypatch.setattr(
        tp4_all_reduce,
        "_layout_reason",
        lambda config: layout if config is vllm_config else "wrong config",
    )
    monkeypatch.setattr(tp4_all_reduce, "_placement_reason", lambda dp: placement)
    monkeypatch.setattr(tp4_all_reduce, "_mesh_order_reason", lambda: order)
    rounds = list(others)
    monkeypatch.setattr(hrs, "_gather_reasons", lambda reason: [reason, rounds.pop(0)])
    built = []
    monkeypatch.setattr(
        tp4_all_reduce, "_build_op", lambda dp_size: built.append(dp_size) or "op"
    )
    monkeypatch.setattr(
        parallel_state, "get_dp_group", lambda: SimpleNamespace(world_size=2)
    )
    monkeypatch.setattr(
        parallel_state, "get_tp_group", lambda: SimpleNamespace(ranks=[4, 5, 6, 7])
    )
    impl = tp4_all_reduce.Tp4HierAllReduce()
    ranks = impl.setup(torch.nn.Module(), vllm_config, "cpu")
    assert ranks == ((4, 5, 6, 7) if armed else None)
    assert built == ([2] if armed else [])
    assert impl._op == ("op" if armed else None)
    # Every round that should run did.
    assert rounds == []


@pytest.mark.parametrize(
    "shape, dtype, served, logged",
    [
        pytest.param((3, 2048), torch.bfloat16, True, False, id="2d"),
        pytest.param((2, 3, 8192), torch.bfloat16, True, False, id="3d"),
        pytest.param((3, 2048), torch.float32, False, True, id="float32"),
        pytest.param((3, 5120), torch.bfloat16, False, True, id="hidden_5120"),
        pytest.param((3, 0), torch.bfloat16, False, True, id="hidden_0"),
        pytest.param((2048,), torch.bfloat16, False, True, id="1d"),
        pytest.param((3, 2048), torch.int32, False, False, id="token_ids"),
    ],
)
def test_all_reduce_serves_bf16_partials_the_kernel_takes(
    monkeypatch, shape, dtype, served, logged
):
    """The op gets the partial as [1, 1, rows, hidden] and its result comes
    back in the input's shape; other tensors keep vLLM's all-reduce (None),
    and floating-point ones log why."""
    calls, logs = [], []

    def op(x):
        calls.append(tuple(x.shape))
        return x * 2

    monkeypatch.setattr(tp4_all_reduce, "_log_fallback", logs.append)
    impl = tp4_all_reduce.Tp4HierAllReduce()
    impl._op = op
    x = torch.ones(shape, dtype=dtype)
    out = impl.all_reduce((0, 1, 2, 3), x)
    if served:
        rows = x.numel() // shape[-1]
        assert calls == [(1, 1, rows, shape[-1])]
        assert out is not None and out.shape == x.shape and bool((out == 2).all())
    else:
        assert out is None and calls == []
    assert bool(logs) == logged, logs


@pytest.mark.parametrize(
    "shape, dtype",
    [
        pytest.param((3, 2048), torch.float32, id="float32"),
        pytest.param((3, 5120), torch.bfloat16, id="hidden_5120"),
    ],
)
def test_fallback_log_compiles_without_a_graph_break(shape, dtype):
    """The model forward calls all_reduce inside torch.compile, with a static
    hidden size: an ineligible partial logs why at trace time and keeps vLLM's
    all-reduce (None) in one graph, without reaching the op."""
    impl = tp4_all_reduce.Tp4HierAllReduce()
    fn = torch.compile(
        lambda x: impl.all_reduce((0, 1, 2, 3), x),
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )
    assert fn(torch.ones(shape, dtype=dtype)) is None


def test_armed_all_reduce_traces_once_over_row_counts():
    """vLLM compiles the forward with a symbolic token dimension: an armed
    all_reduce serves eligible partials of two row counts from one trace,
    without specializing the row count (mark_dynamic raises if it does)."""
    from torch._dynamo.testing import CompileCounter

    impl = tp4_all_reduce.Tp4HierAllReduce()
    impl._op = lambda x: x * 2
    counter = CompileCounter()
    fn = torch.compile(
        lambda x: impl.all_reduce((0, 1, 2, 3), x),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    for rows in (3, 5):
        x = torch.ones(rows, 2048, dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(x, 0)
        out = fn(x)
        assert out is not None and out.shape == x.shape and bool((out == 2).all())
    assert counter.frame_count == 1


def test_installed_through_the_model_hooks(monkeypatch):
    """With `Tp4AllReduceHooks` as its hooks, the runner installs the
    hierarchical TP4 all-reduce. Without them it installs nothing."""
    from vllm_torchtpu.distributed import tpu_communicator as comm
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    setups = []

    def setup(impl, model, vllm_config, device):
        setups.append((model, vllm_config, device))
        return (0, 1, 2, 3)

    monkeypatch.setattr(tp4_all_reduce.Tp4HierAllReduce, "setup", setup)
    monkeypatch.setattr(comm, "_model_all_reduce", None)
    model = torch.nn.Linear(1, 1)
    runner = SimpleNamespace(model=model, vllm_config="cfg", device="dev")
    TPUModelRunner._install_model_all_reduce(runner)
    assert comm._model_all_reduce is None
    assert setups == []
    runner.model_hooks = tp4_all_reduce.Tp4AllReduceHooks()
    TPUModelRunner._install_model_all_reduce(runner)
    assert setups == [(model, "cfg", "dev")]
    installed = comm._model_all_reduce
    assert installed is not None
    assert isinstance(installed.impl, tp4_all_reduce.Tp4HierAllReduce)
    assert installed.ranks == (0, 1, 2, 3)
