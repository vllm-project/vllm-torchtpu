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
"""Which calls the small-collective bridge hands to a kernel.

The kernels themselves are tested on TPU in
tests/kernels/experimental/small_collectives; the warmup hand-over between the
two sides of the row fork in tests/compilation/test_shape_variants.py.
"""

from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed.chip_topology import ChipTopology
from vllm_torchtpu.layers.adapter import small_all_reduce_op as op

pytestmark = pytest.mark.cpu_test

CORES = 8
MESH = tuple(range(CORES))
# One TPU7x host: four chips of two single-core devices.
TPU7X_CHIPS = [[0, 1], [2, 3], [4, 5], [6, 7]]


def _topology(chips):
    return ChipTopology(chips, sorted(d for chip in chips for d in chip))


def _mesh(device_ids=MESH):
    """An EP mesh stand-in whose cores, in mesh order, are these devices."""
    return SimpleNamespace(
        shape={op.EP_AXIS_NAME: len(device_ids)},
        devices=np.asarray([SimpleNamespace(id=d) for d in device_ids]),
    )


HIDDEN = 4096


@pytest.fixture
def armed(monkeypatch):
    """Both ops replaced by mocks, inside a warmup trace."""
    ar, rs = Mock(name="all_reduce_op"), Mock(name="reduce_scatter_op")
    monkeypatch.setattr(op, "_AR_OP", ar)
    monkeypatch.setattr(op, "_RS_OP", rs)
    monkeypatch.setattr(op, "_RANK", torch.tensor([3], dtype=torch.int32))
    monkeypatch.setattr(op, "_CORES", CORES)
    monkeypatch.setattr(op, "_MESH_RANKS", MESH)
    monkeypatch.setattr(op, "_DP_COMBINE", True)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: True)
    return ar, rs


def _block(rows, hidden=HIDDEN, dtype=torch.bfloat16):
    return torch.randn(rows, hidden).to(dtype)


def _fallback(x):
    return x * 2


@pytest.mark.parametrize("rows", [1, 8, 64, 96, 128])
def test_small_block_takes_the_all_reduce_kernel(armed, rows):
    ar, _ = armed
    x = _block(rows)
    assert op.all_reduce_or(x, MESH, _fallback) is ar.return_value
    (block, rank), _ = ar.call_args
    assert block is x and rank is op._RANK


@pytest.mark.parametrize("rows", [1, 16, 40])
def test_small_combine_takes_the_reduce_scatter_kernel(armed, rows):
    _, rs = armed
    x = _block(rows * CORES)
    assert op.dp_combine_or(x, _fallback) is rs.return_value
    (block, rank), _ = rs.call_args
    assert block is x and rank is op._RANK


@pytest.mark.parametrize(
    "call,rows",
    [
        (lambda x: op.all_reduce_or(x, MESH, _fallback), op.MAX_ROWS + 1),
        (lambda x: op.dp_combine_or(x, _fallback), CORES * op.COMBINE_MAX_ROWS + CORES),
    ],
    ids=["all_reduce", "dp_combine"],
)
def test_large_block_falls_back_and_reads_the_rank(armed, call, rows):
    ar, rs = armed
    x = _block(rows)
    out = call(x)
    torch.testing.assert_close(out, _fallback(x), rtol=0, atol=0)
    ar.assert_not_called()
    rs.assert_not_called()


@pytest.mark.parametrize("rows_per_engine,armed_expected", [(40, True), (41, False)])
def test_combine_cap_is_40_rows_per_engine(armed, rows_per_engine, armed_expected):
    _, rs = armed
    op.dp_combine_or(_block(rows_per_engine * CORES), _fallback)
    assert rs.called is armed_expected


@pytest.mark.parametrize("rows,armed_expected", [(128, True), (129, False)])
def test_all_reduce_cap_is_128_rows(armed, rows, armed_expected):
    ar, _ = armed
    op.all_reduce_or(_block(rows), MESH, _fallback)
    assert ar.called is armed_expected


def test_large_block_fallback_depends_on_the_rank_buffer(armed, monkeypatch):
    """The retain is a live read: a NaN rank buffer poisons the result, which a
    read the compiler could drop would not."""
    monkeypatch.setattr(op, "_RANK", torch.tensor([float("nan")]))
    out = op.all_reduce_or(_block(op.MAX_ROWS + 1), MESH, _fallback)
    assert torch.isnan(out).all()


@pytest.mark.parametrize(
    "x,ranks",
    [
        (_block(8, dtype=torch.float32), MESH),  # dtype
        (_block(8, hidden=HIDDEN + 128), MESH),  # width does not split over cores
        (_block(8).reshape(2, 4, HIDDEN), MESH),  # not 2-D
        (_block(8), (0, 1, 2, 3)),  # another group than the mesh
    ],
    ids=["fp32", "width", "3d", "group"],
)
def test_ineligible_all_reduce_falls_back_untouched(armed, x, ranks):
    ar, _ = armed
    fallback = Mock(return_value=object())
    assert op.all_reduce_or(x, ranks, fallback) is fallback.return_value
    fallback.assert_called_once_with(x)
    ar.assert_not_called()


@pytest.mark.parametrize("outside", ["not_compiling", "no_warmup"])
def test_traces_outside_the_backbone_warmup_keep_the_collective(
    armed, monkeypatch, outside
):
    """The MTP drafter is compiled outside the warmup, which could not fork it."""
    ar, rs = armed
    if outside == "not_compiling":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    else:
        monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: False)
    x = _block(8)
    fallback = Mock(return_value=object())
    assert op.all_reduce_or(x, MESH, fallback) is fallback.return_value
    assert op.dp_combine_or(x, fallback) is fallback.return_value
    ar.assert_not_called()
    rs.assert_not_called()


def test_a_forced_region_takes_the_all_reduce_kernel_outside_the_warmup(
    armed, monkeypatch
):
    """The bounded MTP loop graph forces the kernel: any row count, no warmup
    fork. The combine is never forced, and leaving the region restores the
    collective."""
    ar, rs = armed
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: False)
    x = _block(2 * op.MAX_ROWS)
    fallback = Mock(return_value=object())
    with op.force_small_all_reduce():
        assert op.all_reduce_or(x, MESH, fallback) is ar.return_value
        assert op.dp_combine_or(_block(8 * CORES), fallback) is fallback.return_value
        with op.force_small_all_reduce(enabled=False):
            assert op.all_reduce_or(x, MESH, fallback) is fallback.return_value
        assert op.all_reduce_or(x, MESH, fallback) is ar.return_value
    assert op.all_reduce_or(x, MESH, fallback) is fallback.return_value
    rs.assert_not_called()


def test_combine_needs_the_dp_group_to_be_the_mesh(armed, monkeypatch):
    _, rs = armed
    monkeypatch.setattr(op, "_DP_COMBINE", False)
    x = _block(8 * CORES)
    fallback = Mock(return_value=object())
    assert op.dp_combine_or(x, fallback) is fallback.return_value
    rs.assert_not_called()


def test_unarmed_is_the_fallback(monkeypatch):
    monkeypatch.setattr(op, "_AR_OP", None)
    monkeypatch.setattr(op, "_RS_OP", None)
    x = _block(8)
    fallback = Mock(return_value=object())
    assert op.all_reduce_or(x, MESH, fallback) is fallback.return_value
    assert op.dp_combine_or(x, fallback) is fallback.return_value


def _config(additional_config):
    return SimpleNamespace(additional_config=additional_config)


ON = _config({"tpu_collectives": {"small_all_reduce": True}})


@pytest.mark.parametrize(
    "additional_config",
    [
        {},
        {"tpu_collectives": {}},
        {"tpu_collectives": {"small_all_reduce": False}},
        {"other": {"small_all_reduce": True}},
    ],
    ids=["empty", "no_key", "off", "other_subsystem"],
)
def test_prebuild_is_a_no_op_unless_the_setting_is_on(monkeypatch, additional_config):
    """Off by default: main's collectives stay untouched for every model."""
    build = Mock()
    monkeypatch.setattr(op, "build_ep_mesh", build)
    monkeypatch.setattr(op, "_AR_OP", None)
    op.prebuild(_config(additional_config))
    build.assert_not_called()
    assert op._AR_OP is None


def test_prebuild_refuses_a_deployment_without_an_ep_group(monkeypatch):
    monkeypatch.setattr(op, "build_ep_mesh", lambda: None)
    monkeypatch.setattr(op, "_AR_OP", None)
    with pytest.raises(NotImplementedError, match="small_all_reduce"):
        op.prebuild(ON)


def test_prebuild_builds_the_ops_when_the_setting_is_on(monkeypatch):
    """The setting reaches the mesh build (the 'on' control for the no-op test)."""
    monkeypatch.setattr(op, "build_ep_mesh", Mock(side_effect=RuntimeError("built")))
    monkeypatch.setattr(op, "_AR_OP", None)
    with pytest.raises(RuntimeError, match="built"):
        op.prebuild(ON)


@pytest.fixture
def prebuild_on_a_host(monkeypatch):
    """prebuild over a stand-in 8-core EP mesh whose DP and TP groups are the
    mesh; returns the block order the reduce-scatter op was built with."""
    from vllm.distributed import parallel_state

    group = SimpleNamespace(ranks=list(MESH), world_size=CORES)
    built = []
    monkeypatch.setattr(
        op, "build_ep_mesh", lambda: SimpleNamespace(shape={op.EP_AXIS_NAME: CORES})
    )
    monkeypatch.setattr(op, "get_ep_group", lambda: group)
    monkeypatch.setattr(op, "ep_mesh_index", lambda: 2)
    monkeypatch.setattr(op, "_rank_tensor", lambda i: torch.tensor([i]))
    monkeypatch.setattr(op, "_build_all_reduce", lambda mesh: Mock())
    monkeypatch.setattr(
        op, "_build_reduce_scatter", lambda mesh, order: built.append(order) or Mock()
    )
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)
    for name, value in [
        ("_AR_OP", None),
        ("_RS_OP", None),
        ("_RANK", None),
        ("_CORES", 0),
        ("_MESH_RANKS", ()),
        ("_DP_COMBINE", False),
    ]:
        monkeypatch.setattr(op, name, value)
    return built


@pytest.mark.parametrize(
    "mesh_order,block_order",
    [
        # A TPU7x host's mesh in device-id order (the default): local ranks
        # 0..7 sit on devices [0, 1, 4, 5, 6, 7, 2, 3].
        ((0, 1, 6, 7, 2, 3, 4, 5), (0, 1, 6, 7, 2, 3, 4, 5)),
        # A rank-ordered mesh (PCP, DCP or the sorted gather on).
        (MESH, None),
    ],
)
def test_the_combine_sends_each_dp_ranks_rows_to_its_mesh_core(
    prebuild_on_a_host, monkeypatch, mesh_order, block_order
):
    """The combine's block r is DP rank r's rows, and the mesh core at index i
    serves EP (and DP) rank mesh_order[i], so core i must get block
    mesh_order[i]; block r to core r hands engines each other's rows."""
    monkeypatch.setattr(op, "ep_rank_order", lambda: mesh_order)
    op.prebuild(ON)
    assert prebuild_on_a_host == [block_order]
    assert op._DP_COMBINE is True
    assert op._RANK.tolist() == [2]


def test_retain_is_the_identity_when_unarmed_or_outside_the_warmup(monkeypatch):
    x = _block(8)
    monkeypatch.setattr(op, "_RANK", None)
    assert op.retain(x) is x
    monkeypatch.setattr(op, "_RANK", torch.tensor([3], dtype=torch.int32))
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: False)
    assert op.retain(x) is x


# The TP-pair all-reduce: a TP group of two cores inside the mesh (DP x TP2).

PAIR = (2, 3)


@pytest.fixture
def pair_armed(armed, monkeypatch):
    """The mesh ops and the TP-pair op as mocks; this core is TP rank 1."""
    tp_op = Mock(name="tp_all_reduce_op")
    monkeypatch.setattr(op, "_AR_TP_OP", tp_op)
    monkeypatch.setattr(op, "_TP_RANKS", PAIR)
    monkeypatch.setattr(op, "_TP_RANK", torch.tensor([1], dtype=torch.int32))
    return tp_op


@pytest.mark.parametrize("rows", [1, 8, 64, 128])
def test_the_tp_pair_takes_the_tp_pair_kernel(armed, pair_armed, rows):
    ar, _ = armed
    x = _block(rows)
    assert op.all_reduce_or(x, PAIR, _fallback) is pair_armed.return_value
    (block, rank), _ = pair_armed.call_args
    assert block is x and rank is op._TP_RANK
    ar.assert_not_called()


def test_the_mesh_group_still_takes_the_mesh_kernel(armed, pair_armed):
    ar, _ = armed
    assert op.all_reduce_or(_block(8), MESH, _fallback) is ar.return_value
    pair_armed.assert_not_called()


def test_a_large_tp_pair_block_falls_back_and_reads_the_pair_rank(
    armed, pair_armed, monkeypatch
):
    x = _block(op.MAX_ROWS + 1)
    torch.testing.assert_close(
        op.all_reduce_or(x, PAIR, _fallback), _fallback(x), rtol=0, atol=0
    )
    pair_armed.assert_not_called()
    monkeypatch.setattr(op, "_TP_RANK", torch.tensor([float("nan")]))
    assert torch.isnan(op.all_reduce_or(x, PAIR, _fallback)).all()


def test_a_forced_region_takes_the_tp_pair_kernel_above_the_cap(
    armed, pair_armed, monkeypatch
):
    """As on the mesh: the bounded MTP loop graph is traced outside the
    warmup, and its forced region takes the TP-pair kernel at any row
    count. Without the region, a trace outside the warmup keeps the
    collective, even for a small block."""
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: False)
    x = _block(op.MAX_ROWS * 2)
    fallback = Mock(return_value=object())
    with op.force_small_all_reduce():
        assert op.all_reduce_or(x, PAIR, fallback) is pair_armed.return_value
        with op.force_small_all_reduce(enabled=False):
            assert op.all_reduce_or(x, PAIR, fallback) is fallback.return_value
    assert op.all_reduce_or(_block(8), PAIR, fallback) is fallback.return_value
    assert pair_armed.call_count == 1


@pytest.mark.parametrize(
    "x,ranks",
    [
        (_block(8, dtype=torch.float32), PAIR),
        (_block(8, hidden=HIDDEN + 128), PAIR),
        (_block(8), (4, 5)),
    ],
    ids=["fp32", "width", "other_pair"],
)
def test_ineligible_tp_pair_calls_fall_back(armed, pair_armed, x, ranks):
    ar, _ = armed
    fallback = Mock(return_value=object())
    assert op.all_reduce_or(x, ranks, fallback) is fallback.return_value
    fallback.assert_called_once_with(x)
    pair_armed.assert_not_called()
    ar.assert_not_called()


# This core's index on the EP mesh in the prebuild tests: TP rank 1 of a pair.
MESH_INDEX = 3


@pytest.fixture
def prebuild_layout(monkeypatch):
    """prebuild's collaborators on an 8-core EP mesh, with the kernels'
    builders and the pairs check (a collective) as mocks: the check agrees
    when ``builders.groups_ok`` and this worker's chip verdict are True, as
    the real one does over every worker. Call the returned function with the
    TP group's ranks; the DP group is the cores with the same TP index."""
    import vllm.distributed.parallel_state as ps

    builders = SimpleNamespace(
        ar=Mock(name="_build_all_reduce"),
        rs=Mock(name="_build_reduce_scatter"),
        tp=Mock(name="_build_tp_all_reduce"),
        groups_ok=True,
    )
    builders.pairs = Mock(
        name="groups_match_mesh",
        side_effect=lambda index, tp, dp=0, *, chips=True: builders.groups_ok and chips,
    )
    mesh = _mesh()
    monkeypatch.setattr(op, "build_ep_mesh", lambda: mesh)
    monkeypatch.setattr(op, "get_ep_group", lambda: SimpleNamespace(ranks=MESH))
    monkeypatch.setattr(op, "ep_mesh_index", lambda: MESH_INDEX)
    monkeypatch.setattr(op, "_build_all_reduce", builders.ar)
    monkeypatch.setattr(op, "_build_reduce_scatter", builders.rs)
    monkeypatch.setattr(op, "_build_tp_all_reduce", builders.tp)
    monkeypatch.setattr(op, "groups_match_mesh", builders.pairs)
    # TPU7x: each device is one of a chip's two cores.
    monkeypatch.setattr(op, "get_chip_topology", lambda: _topology(TPU7X_CHIPS))
    for name, value in (
        ("_AR_OP", None),
        ("_RS_OP", None),
        ("_RANK", None),
        ("_AR_TP_OP", None),
        ("_TP_RANK", None),
        ("_TP_RANKS", ()),
        ("_DP_COMBINE", False),
    ):
        monkeypatch.setattr(op, name, value)
    host_tensor = torch.tensor

    def tensor(*args, device=None, **kwargs):
        return host_tensor(*args, **kwargs)

    monkeypatch.setattr(op.torch, "tensor", tensor)

    def layout(tp_ranks):
        tp = len(tp_ranks)
        dp_ranks = tuple(r for r in MESH if r % tp == MESH_INDEX % tp)
        monkeypatch.setattr(
            ps,
            "get_tp_group",
            lambda: SimpleNamespace(ranks=tp_ranks, world_size=tp),
        )
        monkeypatch.setattr(
            ps,
            "get_dp_group",
            lambda: SimpleNamespace(ranks=dp_ranks, world_size=len(dp_ranks)),
        )
        return builders, mesh

    return layout


def test_prebuild_arms_the_tp_pair_on_dp4_tp2(prebuild_layout):
    builders, mesh = prebuild_layout((2, 3))
    op.prebuild(ON)
    assert op._AR_TP_OP is builders.tp.return_value
    assert op._TP_RANKS == (2, 3)
    assert op._TP_RANK.tolist() == [1]  # MESH_INDEX 3 is TP rank 1
    builders.tp.assert_called_once_with(mesh, 2)
    builders.pairs.assert_called_once_with(MESH_INDEX, 2, 0, chips=True)


@pytest.mark.parametrize(
    "tp_ranks", [MESH, (0, 1, 2, 3)], ids=["tp8_is_the_mesh", "tp4"]
)
def test_prebuild_leaves_other_tp_groups_to_the_mesh_kernel_or_xla(
    prebuild_layout, tp_ranks
):
    """TP8 (the mesh) takes the mesh kernel and runs no pairs collective; TP4
    was never measured with the TP-pair kernel and its blocks of four cores
    are not one chip, so it keeps XLA's all-reduce, after joining the pairs
    collective with its chip verdict False as every worker of it does."""
    builders, _ = prebuild_layout(tp_ranks)
    op.prebuild(ON)
    assert op._AR_OP is builders.ar.return_value
    assert op._AR_TP_OP is None
    builders.tp.assert_not_called()
    assert builders.pairs.call_args_list == (
        [] if tp_ranks == MESH else [call(MESH_INDEX, 4, 0, chips=False)]
    )


def test_prebuild_refuses_tp_pairs_that_are_not_mesh_blocks(prebuild_layout):
    builders, _ = prebuild_layout((2, 3))
    builders.groups_ok = False
    op.prebuild(ON)
    assert op._AR_TP_OP is None
    builders.tp.assert_not_called()


def test_prebuild_builds_no_tp_pair_for_single_core_tp_groups(
    prebuild_layout, monkeypatch
):
    """DP8 x TP1 on chips of one device: a TP group of one core is one chip's
    devices, but no TP all-reduce runs over it, so nothing is built and the
    pairs collective does not run."""
    builders, _ = prebuild_layout((3,))
    monkeypatch.setattr(op, "get_chip_topology", lambda: _topology([[d] for d in MESH]))
    op.prebuild(ON)
    assert op._AR_TP_OP is None
    builders.tp.assert_not_called()
    builders.pairs.assert_not_called()


def test_prebuild_without_the_setting_builds_no_tp_pair(prebuild_layout):
    builders, _ = prebuild_layout((2, 3))
    op.prebuild(_config({}))
    assert op._AR_TP_OP is None
    builders.pairs.assert_not_called()


def _chips(monkeypatch, topology):
    """The chip topology prebuild reads, and the module logger as a mock."""
    monkeypatch.setattr(op, "get_chip_topology", lambda: topology)
    logger = Mock(name="logger")
    monkeypatch.setattr(op, "logger", logger)
    return logger


@pytest.mark.parametrize(
    "topology,device_order",
    [
        (_topology([[d] for d in MESH]), MESH),
        (_topology(TPU7X_CHIPS), (0, 2, 1, 3, 4, 6, 5, 7)),
        (_topology(TPU7X_CHIPS), (0, 1, 2, 4, 3, 5, 6, 7)),
        (None, MESH),
    ],
    ids=[
        "one_device_per_chip",
        "pairs_across_chips_on_the_mesh",
        "only_later_pairs_across_chips",
        "no_topology",
    ],
)
def test_prebuild_builds_no_tp_pair_across_chips_and_says_so(
    prebuild_layout, monkeypatch, topology, device_order
):
    """A TP2 group is one chip's cores only where each block of two mesh cores
    holds the two devices of one chip: not with one device per chip, not when
    the mesh pairs devices of two chips (in its first block or only in later
    ones), and not without a topology. The
    measured DP x TP2 layout then keeps XLA's all-reduce and warns once with
    the topology; it still joins the pairs collective, with its chip verdict
    False, so no other worker waits on it there."""
    builders, _ = prebuild_layout((2, 3))
    monkeypatch.setattr(op, "build_ep_mesh", lambda: _mesh(device_order))
    logger = _chips(monkeypatch, topology)
    op.prebuild(ON)
    assert op._AR_TP_OP is None
    builders.tp.assert_not_called()
    builders.pairs.assert_called_once_with(MESH_INDEX, 2, 0, chips=False)
    logger.warning_once.assert_called_once()
    message, what, described, tp, _ = logger.warning_once.call_args.args
    assert "chip topology" in message
    assert (what, tp) == ("The TP-pair small all-reduce", 2)
    assert described == ("unknown" if topology is None else topology.describe())


def test_prebuild_arms_the_tp_pair_on_tpu7x_chips_without_a_warning(
    prebuild_layout, monkeypatch
):
    builders, mesh = prebuild_layout((2, 3))
    logger = _chips(monkeypatch, _topology(TPU7X_CHIPS))
    op.prebuild(ON)
    assert op._AR_TP_OP is builders.tp.return_value
    builders.tp.assert_called_once_with(mesh, 2)
    logger.warning_once.assert_not_called()


def test_an_unmeasured_tp_size_off_the_chip_is_not_warned_about(
    prebuild_layout, monkeypatch
):
    """TP4 was never served by the TP-pair kernel, so a block of four cores
    that is not one chip is no news."""
    builders, _ = prebuild_layout((0, 1, 2, 3))
    logger = _chips(monkeypatch, _topology(TPU7X_CHIPS))
    op.prebuild(ON)
    assert op._AR_TP_OP is None
    logger.warning_once.assert_not_called()


# The layout predicate behind groups_match_mesh, on an 8-core mesh whose mesh
# index i is rank ORDER[i].

ORDER = (0, 1, 2, 3, 4, 5, 6, 7)


@pytest.mark.parametrize(
    "mesh_index,tp_ranks,dp_ranks,want",
    [
        (3, (2, 3), None, True),
        (3, (2, 3), (1, 3, 5, 7), True),
        (0, (0, 1), (0, 2, 4, 6), True),
        (3, (3, 4), None, False),
        (3, (1, 3), None, False),
        (3, (2, 3), (0, 2, 4, 6), False),
        (3, (2, 3), (1, 3, 5), False),
        (3, (2, 3, 4), None, False),
    ],
    ids=[
        "tp_pair_block",
        "tp_pair_and_dp_column",
        "first_core",
        "pair_straddles_blocks",
        "pair_not_consecutive",
        "dp_group_other_tp_index",
        "dp_group_short",
        "tp_group_not_tp",
    ],
)
def test_groups_on_mesh_blocks(mesh_index, tp_ranks, dp_ranks, want):
    got = op._groups_on_mesh_blocks(
        ORDER, mesh_index, tp_ranks, 2, dp_ranks, 4 if dp_ranks is not None else 0
    )
    assert got is want


def test_groups_on_mesh_blocks_follows_the_rank_order():
    """Mesh index, not rank: with ranks 2 and 3 swapped on the mesh, the pair
    at mesh block 2..3 is still ranks {2, 3}, and DP column 1 holds rank 2."""
    order = (0, 1, 3, 2, 4, 5, 6, 7)
    # Mesh index 3 is rank 2: TP index 1 of mesh block 2..3.
    assert op._groups_on_mesh_blocks(order, 3, (2, 3), 2, (1, 2, 5, 7), 4) is True
    assert op._groups_on_mesh_blocks(order, 3, (2, 3), 2, (1, 3, 5, 7), 4) is False


def test_groups_on_mesh_blocks_without_a_rank_order():
    assert op._groups_on_mesh_blocks(None, 3, (2, 3), 2) is False


def _stage_groups(dp, pp, stage, tp=2):
    """vLLM's groups on a world of dp x pp x tp ranks laid out as [dp, pp, tp]
    (parallel_state): the stage's EP group (its DP x TP ranks, in that order)
    and each of its ranks' TP and DP groups, all as global ranks."""
    world = torch.arange(dp * pp * tp).reshape(dp, pp, tp)[:, stage, :]
    ep = tuple(world.reshape(-1).tolist())
    tp_of = {r: tuple(world[d].tolist()) for d in range(dp) for r in world[d].tolist()}
    dp_of = {
        r: tuple(world[:, t].tolist()) for t in range(tp) for r in world[:, t].tolist()
    }
    return ep, tp_of, dp_of


@pytest.mark.parametrize(
    "mesh_order,want",
    [
        # A TPU7x host's mesh in device-id order keeps each core pair together.
        ((0, 1, 6, 7, 2, 3, 4, 5), True),
        (ORDER, True),
        # EP ranks 0 and 2 share mesh block 0..1, and each TP pair is split.
        ((0, 2, 1, 3, 4, 6, 5, 7), False),
    ],
    ids=["device_order", "rank_order", "pairs_split"],
)
@pytest.mark.parametrize(
    "pp,stage", [(1, 0), (2, 0), (2, 1)], ids=["pp1", "pp2_stage0", "pp2_stage1"]
)
@pytest.mark.parametrize("dp", [0, 4], ids=["tp_pairs", "tp_pairs_and_dp"])
def test_groups_match_mesh_reads_the_ep_order_as_global_ranks(
    monkeypatch, mesh_order, want, pp, stage, dp
):
    """ep_rank_order gives indices into the EP group's ranks and the TP and DP
    groups hold global ranks. On a DP4 x TP2 stage of two pipeline stages the
    EP group is ranks (0, 1, 4, 5, 8, 9, 12, 13) or (2, 3, 6, 7, 10, 11, 14, 15),
    and every core must still find its pair (and its DP group) on the mesh's
    blocks; at pp 1 the two numberings coincide. Every core's verdict is
    checked, with the gather returning it alone."""
    from vllm.distributed import parallel_state

    ep_ranks, tp_of, dp_of = _stage_groups(4, pp, stage)
    group = SimpleNamespace(ranks=list(ep_ranks), world_size=CORES, cpu_group=None)
    monkeypatch.setattr(op, "get_ep_group", lambda: group)
    monkeypatch.setattr(op, "ep_rank_order", lambda: mesh_order)

    def all_gather_object(verdicts, mine, group):
        verdicts[:] = [mine] * len(verdicts)

    gather = SimpleNamespace(all_gather_object=all_gather_object)
    monkeypatch.setattr(op, "dist", gather)
    verdicts = []
    for mesh_index in range(CORES):
        rank = ep_ranks[mesh_order[mesh_index]]
        tp_group = SimpleNamespace(ranks=list(tp_of[rank]), world_size=2)
        dp_group = SimpleNamespace(ranks=list(dp_of[rank]), world_size=4)
        monkeypatch.setattr(parallel_state, "get_tp_group", lambda g=tp_group: g)
        monkeypatch.setattr(parallel_state, "get_dp_group", lambda g=dp_group: g)
        verdicts.append(op.groups_match_mesh(mesh_index, 2, dp))
    assert verdicts == [want] * CORES


@pytest.mark.parametrize(
    "sees_chips,armed",
    [
        ((True,) * CORES, True),
        ((True,) * 4 + (False,) * 4, False),
        ((False,) + (True,) * 7, False),
    ],
    ids=["every_worker_sees_the_chips", "half_see_no_coords", "one_sees_no_coords"],
)
def test_workers_that_disagree_on_the_chips_all_join_one_agreement(
    monkeypatch, sees_chips, armed
):
    """The workers of an 8-core DP4 x TP2 EP group, one thread each, read
    their own device lists, which workers need not share: some see every EP
    device with coords, some see none. Every worker enters the one
    collective (a gather that waits, with a timeout, for all eight), none is
    left waiting on a collective another skipped, and all reach one verdict:
    the pairs only where every worker sees the chips."""
    import threading

    from vllm.distributed import parallel_state

    local = threading.local()
    barrier = threading.Barrier(CORES, timeout=10)
    sent = [None] * CORES

    def all_gather_object(verdicts, mine, group):
        sent[local.index] = mine
        barrier.wait()
        verdicts[:] = list(sent)

    monkeypatch.setattr(
        op, "dist", SimpleNamespace(all_gather_object=all_gather_object)
    )
    group = SimpleNamespace(ranks=list(MESH), world_size=CORES, cpu_group=None)
    monkeypatch.setattr(op, "get_ep_group", lambda: group)
    monkeypatch.setattr(op, "ep_rank_order", lambda: MESH)
    monkeypatch.setattr(op, "get_chip_topology", lambda: local.topology)
    monkeypatch.setattr(op, "logger", Mock(name="logger"))
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: local.tp_group)
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: local.dp_group)
    mesh = _mesh()
    got, errors = {}, {}

    def worker(index):
        local.index = index
        local.topology = _topology(TPU7X_CHIPS) if sees_chips[index] else None
        first = index - index % 2
        local.tp_group = SimpleNamespace(ranks=[first, first + 1], world_size=2)
        local.dp_group = SimpleNamespace(
            ranks=[r for r in MESH if r % 2 == index % 2], world_size=4
        )
        try:
            got[index] = op.tp_pairs_agreed(mesh, index, 2, "The TP-pair op", 4)
        except Exception as error:  # noqa: BLE001 - every worker's outcome is checked
            errors[index] = repr(error)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(CORES)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors, errors
    assert got == dict.fromkeys(range(CORES), armed)
