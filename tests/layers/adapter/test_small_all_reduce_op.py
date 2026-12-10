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
"""Which calls the small all-reduce bridge hands to the kernel.

The kernel itself is tested on TPU in
tests/kernels/experimental/small_collectives; the warmup hand-over between the
two sides of the row fork in tests/compilation/test_shape_variants.py.
"""

from unittest.mock import Mock

import pytest
import torch

from vllm_torchtpu.layers.adapter import small_all_reduce_op as op

CORES = 8
MESH = tuple(range(CORES))
HIDDEN = 4096


@pytest.fixture
def armed(monkeypatch):
    """The op replaced by a mock, inside a warmup trace."""
    ar = Mock(name="all_reduce_op")
    monkeypatch.setattr(op, "_AR_OP", ar)
    monkeypatch.setattr(op, "_RANK", torch.tensor([3], dtype=torch.int32))
    monkeypatch.setattr(op, "_MESH_RANKS", MESH)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: True)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_MAX_ROWS", 96)
    return ar


def _block(rows, hidden=HIDDEN, dtype=torch.bfloat16):
    return torch.randn(rows, hidden).to(dtype)


def _fallback(x):
    return x * 2


@pytest.mark.parametrize(
    "max_rows_env,rows,armed_expected",
    [
        (96, 1, True),
        (96, 96, True),
        (96, 97, False),
        (32, 32, True),
        (32, 33, False),
        (32, 4096, False),
    ],
)
def test_row_cap_picks_kernel_or_collective(
    armed, monkeypatch, max_rows_env, rows, armed_expected
):
    """TPU_SMALL_ALL_REDUCE_MAX_ROWS is the cap; a block above it keeps vLLM's
    collective."""
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_MAX_ROWS", max_rows_env)
    x = _block(rows)
    out = op.all_reduce_or(x, MESH, _fallback)
    if armed_expected:
        assert out is armed.return_value
        (block, rank), _ = armed.call_args
        assert block is x and rank is op._RANK
    else:
        armed.assert_not_called()
        torch.testing.assert_close(out, _fallback(x), rtol=0, atol=0)


def test_large_block_fallback_depends_on_the_rank_buffer(armed, monkeypatch):
    """The retain is a live read: a NaN rank buffer poisons the result, which a
    read the compiler could drop would not."""
    monkeypatch.setattr(op, "_RANK", torch.tensor([float("nan")]))
    out = op.all_reduce_or(_block(97), MESH, _fallback)
    assert torch.isnan(out).all()


@pytest.mark.parametrize(
    "x,ranks",
    [
        (_block(8, dtype=torch.float32), MESH),  # dtype
        (_block(8, hidden=HIDDEN + 64), MESH),  # width is not whole lane tiles
        (_block(8).reshape(2, 4, HIDDEN), MESH),  # not 2-D
        (_block(8), (0, 1, 2, 3)),  # another group than the mesh
    ],
    ids=["fp32", "width", "3d", "group"],
)
def test_ineligible_all_reduce_falls_back_untouched(armed, x, ranks):
    fallback = Mock(return_value=object())
    assert op.all_reduce_or(x, ranks, fallback) is fallback.return_value
    fallback.assert_called_once_with(x)
    armed.assert_not_called()


def test_width_that_two_shot_cannot_split_takes_the_kernel(armed):
    """4224 = 33 lane tiles does not split over 8 cores. The bridge still
    takes it, and the kernel's form_for picks one-shot or XLA's all-reduce."""
    x = _block(8, hidden=HIDDEN + 128)
    assert op.all_reduce_or(x, MESH, _fallback) is armed.return_value


@pytest.mark.parametrize("outside", ["not_compiling", "no_warmup"])
def test_traces_outside_the_backbone_warmup_keep_the_collective(
    armed, monkeypatch, outside
):
    """The MTP drafter is compiled outside the warmup, which could not fork it."""
    if outside == "not_compiling":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    else:
        monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: False)
    fallback = Mock(return_value=object())
    assert op.all_reduce_or(_block(8), MESH, fallback) is fallback.return_value
    armed.assert_not_called()


def test_unarmed_is_the_fallback(monkeypatch):
    monkeypatch.setattr(op, "_AR_OP", None)
    fallback = Mock(return_value=object())
    assert op.all_reduce_or(_block(8), MESH, fallback) is fallback.return_value


def test_prebuild_is_a_no_op_at_cap_zero(monkeypatch):
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_MAX_ROWS", 0)
    build = Mock()
    monkeypatch.setattr(op, "build_ep_mesh", build)
    monkeypatch.setattr(op, "_AR_OP", None)
    op.prebuild()
    build.assert_not_called()
    assert op._AR_OP is None


def test_prebuild_refuses_a_deployment_without_an_ep_group(monkeypatch):
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_MAX_ROWS", 32)
    monkeypatch.setattr(op, "build_ep_mesh", lambda: None)
    monkeypatch.setattr(op, "_AR_OP", None)
    with pytest.raises(NotImplementedError, match="TPU_SMALL_ALL_REDUCE_MAX_ROWS"):
        op.prebuild()


def _stub_prebuild(monkeypatch, tp_ranks):
    """Stubs the collectives and the TPU device that prebuild() uses, and
    registers the module state that prebuild() writes with monkeypatch, so
    the test restores it."""
    import vllm.distributed.parallel_state as parallel_state

    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_MAX_ROWS", 32)
    monkeypatch.setattr(op, "_AR_OP", None)
    monkeypatch.setattr(op, "_MESH", None)
    monkeypatch.setattr(op, "_RANK", None)
    monkeypatch.setattr(op, "_MESH_RANKS", ())
    monkeypatch.setattr(op, "_OPS", {})
    monkeypatch.setattr(op, "get_ep_group", lambda: Mock(ranks=list(MESH)))
    monkeypatch.setattr(op, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(op, "_build_all_reduce", lambda mesh: Mock(name="op"))
    monkeypatch.setattr(op.torch, "tensor", Mock())  # no TPU device on the host
    monkeypatch.setattr(
        parallel_state, "get_tp_group", lambda: Mock(ranks=list(tp_ranks))
    )


def test_prebuild_rebuilds_only_when_the_mesh_changes(monkeypatch):
    """A second model whose expert-parallel mesh differs (DCP on puts it in
    rank order) gets the op for its own mesh. A mesh that comes back reuses
    its op, because torch registers an op name only once."""
    _stub_prebuild(monkeypatch, tp_ranks=MESH)
    device_order, rank_order = (
        Mock(shape={op.EP_AXIS_NAME: CORES}),
        Mock(shape={op.EP_AXIS_NAME: CORES}),
    )
    meshes = iter([device_order, device_order, rank_order, device_order])
    monkeypatch.setattr(op, "build_ep_mesh", lambda: next(meshes))
    built = []
    monkeypatch.setattr(
        op, "_build_all_reduce", lambda mesh: built.append(mesh) or Mock()
    )

    op.prebuild()
    first = op._AR_OP
    op.prebuild()
    assert op._AR_OP is first and built == [device_order]
    op.prebuild()
    assert op._MESH is rank_order and op._AR_OP is not first
    op.prebuild()
    assert op._MESH is device_order and op._AR_OP is first
    assert built == [device_order, rank_order]


def test_prebuild_warns_when_the_tp_group_is_not_the_ep_group(monkeypatch):
    """With attention data parallelism the TP group is a part of the
    expert-parallel group, so the setting has no effect, and prebuild says so
    instead of logging the armed line."""
    _stub_prebuild(monkeypatch, tp_ranks=[0, 1])
    monkeypatch.setattr(
        op, "build_ep_mesh", lambda: Mock(shape={op.EP_AXIS_NAME: CORES})
    )
    logger = Mock()
    monkeypatch.setattr(op, "logger", logger)
    op.prebuild()
    logger.warning_once.assert_called_once()
    assert "TPU_SMALL_ALL_REDUCE_MAX_ROWS" in logger.warning_once.call_args.args[0]
    logger.info.assert_not_called()


def test_retain_is_the_identity_when_unarmed_or_outside_the_warmup(monkeypatch):
    x = _block(8)
    monkeypatch.setattr(op, "_RANK", None)
    assert op.retain(x) is x
    monkeypatch.setattr(op, "_RANK", torch.tensor([3], dtype=torch.int32))
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: False)
    assert op.retain(x) is x
