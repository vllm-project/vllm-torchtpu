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

from unittest.mock import Mock

import pytest
import torch

from vllm_torchtpu.layers.adapter import small_all_reduce_op as op

pytestmark = pytest.mark.cpu_test

CORES = 8
MESH = tuple(range(CORES))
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
    # The kernel's own MAX_ROWS cap; the env default (32) is tested on its own.
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_MAX_ROWS", 0)
    return ar, rs


def _block(rows, hidden=HIDDEN, dtype=torch.bfloat16):
    return torch.randn(rows, hidden).to(dtype)


def _fallback(x):
    return x * 2


@pytest.mark.parametrize("rows", [1, 8, 64, 96])
def test_small_block_takes_the_all_reduce_kernel(armed, rows):
    ar, _ = armed
    x = _block(rows)
    assert op.all_reduce_or(x, MESH, _fallback) is ar.return_value
    (block, rank), _ = ar.call_args
    assert block is x and rank is op._RANK


@pytest.mark.parametrize("rows", [1, 16, 24])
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


@pytest.mark.parametrize("rows_per_engine,armed_expected", [(24, True), (25, False)])
def test_combine_cap_is_24_rows_per_engine(armed, rows_per_engine, armed_expected):
    _, rs = armed
    op.dp_combine_or(_block(rows_per_engine * CORES), _fallback)
    assert rs.called is armed_expected


@pytest.mark.parametrize("rows,armed_expected", [(96, True), (97, False)])
def test_all_reduce_cap_is_96_rows(armed, rows, armed_expected):
    ar, _ = armed
    op.all_reduce_or(_block(rows), MESH, _fallback)
    assert ar.called is armed_expected


@pytest.mark.parametrize(
    "rows,armed_expected", [(16, True), (32, True), (33, False), (4096, False)]
)
def test_all_reduce_cap_follows_the_env(armed, monkeypatch, rows, armed_expected):
    """TPU_SMALL_ALL_REDUCE_MAX_ROWS moves the cap; a mixed-step block above
    it keeps vLLM's collective (with the rank read)."""
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_MAX_ROWS", 32)
    ar, _ = armed
    x = _block(rows, hidden=2 * CORES * 128)
    out = op.all_reduce_or(x, MESH, _fallback)
    assert ar.called is armed_expected
    if not armed_expected:
        torch.testing.assert_close(out, _fallback(x), rtol=0, atol=0)


def test_all_reduce_cap_env_defaults_to_32_rows(monkeypatch):
    getter = op.envs.environment_variables["TPU_SMALL_ALL_REDUCE_MAX_ROWS"]
    monkeypatch.delenv("TPU_SMALL_ALL_REDUCE_MAX_ROWS", raising=False)
    assert getter() == 32


def test_all_reduce_cap_env_zero_keeps_the_default(armed, monkeypatch):
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_MAX_ROWS", 0)
    assert op.max_rows() == op.MAX_ROWS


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


@pytest.fixture
def sized(armed, monkeypatch):
    """TPU_SMALL_ALL_REDUCE_DRAFT: the per-bucket op is built as well."""
    sized_op = Mock(name="all_reduce_sized_op")
    monkeypatch.setattr(op, "_AR_SIZED_OP", sized_op)
    return sized_op


@pytest.mark.parametrize("rows", [8, 16, 32, 64, 4096])
def test_draft_traces_take_the_sized_op_at_every_row_count(
    armed, sized, monkeypatch, rows
):
    """Outside the warmup the op itself picks kernel or psum per exported
    bucket, so the torch side reads no token count and leaves no guard."""
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: False)
    ar, _ = armed
    fallback = Mock()
    x = _block(rows)
    assert op.all_reduce_or(x, MESH, fallback) is sized.return_value
    (block, rank), _ = sized.call_args
    assert block is x and rank is op._RANK
    ar.assert_not_called()
    fallback.assert_not_called()


def test_draft_flag_leaves_the_backbone_warmup_path_alone(armed, sized):
    ar, _ = armed
    op.all_reduce_or(_block(16), MESH, _fallback)
    assert ar.called
    sized.assert_not_called()
    out = op.all_reduce_or(x := _block(op.MAX_ROWS + 1), MESH, _fallback)
    torch.testing.assert_close(out, _fallback(x), rtol=0, atol=0)
    sized.assert_not_called()


@pytest.mark.parametrize(
    "x,ranks",
    [
        (_block(8, dtype=torch.float32), MESH),
        (_block(8, hidden=HIDDEN + 128), MESH),
        (_block(8), (0, 1, 2, 3)),
    ],
    ids=["fp32", "width", "group"],
)
def test_draft_ineligible_blocks_keep_the_collective(
    armed, sized, monkeypatch, x, ranks
):
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: False)
    fallback = Mock(return_value=object())
    assert op.all_reduce_or(x, ranks, fallback) is fallback.return_value
    sized.assert_not_called()


def test_draft_flag_leaves_eager_calls_and_the_combine_alone(armed, sized, monkeypatch):
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: False)
    _, rs = armed
    fallback = Mock(return_value=object())
    assert op.dp_combine_or(_block(8 * CORES), fallback) is fallback.return_value
    rs.assert_not_called()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    assert op.all_reduce_or(_block(8), MESH, fallback) is fallback.return_value
    sized.assert_not_called()


@pytest.mark.parametrize("warmup,traces", [(False, 1), (True, 2)])
def test_draft_route_leaves_no_token_count_guard(monkeypatch, warmup, traces):
    """A dynamic trace outside the warmup serves every row count from one
    graph, as vLLM's compile of the drafter requires; the warmup route's
    row branch guards the token count, so the same calls retrace there (the
    control)."""
    monkeypatch.setattr(op, "_AR_OP", lambda x, rank: x * 3)
    monkeypatch.setattr(op, "_AR_SIZED_OP", lambda x, rank: x * 5)
    monkeypatch.setattr(op, "_RANK", torch.tensor([3], dtype=torch.int32))
    monkeypatch.setattr(op, "_CORES", 1)
    monkeypatch.setattr(op, "_MESH_RANKS", MESH)
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: warmup)
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm

    torch._dynamo.reset()
    fn = torch.compile(
        lambda x: op.all_reduce_or(x, MESH, _fallback), backend=backend, dynamic=True
    )
    for rows in (16, 4096):
        x = _block(rows, hidden=128)
        torch._dynamo.mark_dynamic(x, 0)
        fn(x)
    torch._dynamo.reset()
    assert len(graphs) == traces


@pytest.mark.parametrize("pairs", [0, 64])
@pytest.mark.parametrize("draft", [False, True])
def test_prebuild_builds_the_sized_op_only_with_the_draft_flag(
    monkeypatch, draft, pairs
):
    """And with TPU_SMALL_ALL_REDUCE_CHIP_PAIRS both all-reduce ops take the
    pair rows _arm_chip_pairs returns."""
    import types

    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE", True)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_DRAFT", draft)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_CHIP_PAIRS", pairs)
    monkeypatch.setattr(op, "_PAIR_ROWS", 0)
    monkeypatch.setattr(op, "_arm_chip_pairs", lambda mesh, index, hidden: pairs)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_MAX_ROWS", 32)
    # On by default (trial 5); its fused matmul + all-reduce op is covered below.
    monkeypatch.setattr(op.envs, "TPU_FUSED_OPROJ_AR", False)
    for name in ("_AR_OP", "_AR_SIZED_OP", "_RS_OP", "_RANK"):
        monkeypatch.setattr(op, name, None)
    monkeypatch.setattr(
        op,
        "build_ep_mesh",
        lambda: types.SimpleNamespace(shape={op.EP_AXIS_NAME: CORES}),
    )
    monkeypatch.setattr(
        op, "get_ep_group", lambda: types.SimpleNamespace(ranks=list(MESH))
    )
    monkeypatch.setattr(op, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(op.torch, "tensor", lambda *a, **k: "rank")
    built = []
    monkeypatch.setattr(
        op,
        "_build_all_reduce",
        lambda mesh, psum_above=None, pair_rows=0: (
            built.append((psum_above, pair_rows)) or psum_above
        ),
    )
    monkeypatch.setattr(op, "_build_reduce_scatter", lambda mesh: "rs")
    import vllm.distributed.parallel_state as ps

    group = types.SimpleNamespace(ranks=list(MESH))
    monkeypatch.setattr(ps, "get_dp_group", lambda: group)
    monkeypatch.setattr(ps, "get_tp_group", lambda: group)
    op.prebuild(HIDDEN)
    assert built == ([(None, pairs), (32, pairs)] if draft else [(None, pairs)])
    assert (op._AR_SIZED_OP == 32) if draft else op._AR_SIZED_OP is None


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


def test_prebuild_is_a_no_op_with_the_flag_off(monkeypatch):
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE", False)
    build = Mock()
    monkeypatch.setattr(op, "build_ep_mesh", build)
    monkeypatch.setattr(op, "_AR_OP", None)
    op.prebuild()
    build.assert_not_called()
    assert op._AR_OP is None


def test_prebuild_refuses_a_deployment_without_an_ep_group(monkeypatch):
    monkeypatch.setenv("TPU_SMALL_ALL_REDUCE", "1")
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE", True)
    monkeypatch.setattr(op, "build_ep_mesh", lambda: None)
    monkeypatch.setattr(op, "_AR_OP", None)
    with pytest.raises(NotImplementedError, match="TPU_SMALL_ALL_REDUCE"):
        op.prebuild()


def test_prebuild_default_skips_a_deployment_without_an_ep_group(monkeypatch):
    monkeypatch.delenv("TPU_SMALL_ALL_REDUCE", raising=False)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE", True)
    monkeypatch.setattr(op, "build_ep_mesh", lambda: None)
    monkeypatch.setattr(op, "_AR_OP", None)
    op.prebuild()
    assert op._AR_OP is None


def test_retain_is_the_identity_when_unarmed_or_outside_the_warmup(monkeypatch):
    x = _block(8)
    monkeypatch.setattr(op, "_RANK", None)
    assert op.retain(x) is x
    monkeypatch.setattr(op, "_RANK", torch.tensor([3], dtype=torch.int32))
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: False)
    assert op.retain(x) is x


# --- TPU_SMALL_ALL_REDUCE_VALID_ROWS -----------------------------------------


@pytest.fixture
def valid_rows(armed, monkeypatch):
    """The valid-rows op armed beside the two-shot one, with a padding mask
    marking rows [5, 64) of the step as padding."""
    from vllm_torchtpu.layers.adapter import token_padding

    valid_op = Mock(name="all_reduce_valid_rows_op")
    monkeypatch.setattr(op, "_AR_VALID_OP", valid_op)
    monkeypatch.setattr(op, "_VALID_TILE_ROWS", 16)
    state = token_padding.TokenPaddingState.create(64, "cpu")
    state.update(5, 64)
    monkeypatch.setattr(token_padding, "_padding_state", state)
    return valid_op


@pytest.mark.parametrize("rows", [16, 24, 32])
def test_valid_rows_op_takes_blocks_with_a_fold_path_with_the_mask_count(
    armed, valid_rows, rows
):
    ar, _ = armed
    x = _block(rows)
    assert op.all_reduce_or(x, MESH, _fallback) is valid_rows.return_value
    (block, n_valid, rank), _ = valid_rows.call_args
    assert block is x and rank is op._RANK
    assert n_valid.dtype == torch.int32
    assert n_valid.tolist() == [5]
    ar.assert_not_called()


@pytest.mark.parametrize("rows,pairs", [(32, False), (64, True), (96, True)])
def test_chip_pair_rows_skip_the_valid_rows_op(
    armed, valid_rows, monkeypatch, rows, pairs
):
    """TPU_SMALL_ALL_REDUCE_CHIP_PAIRS: a block of at least the pair rows takes
    the plain op, which runs the chip-pair two-shot, its input carrying the
    mask read."""
    ar, _ = armed
    monkeypatch.setattr(op, "_PAIR_ROWS", 64)
    x = _block(rows)
    op.all_reduce_or(x, MESH, _fallback)
    assert ar.called is pairs
    assert valid_rows.called is not pairs
    if pairs:
        (block, rank), _ = ar.call_args
        torch.testing.assert_close(block, x, rtol=0, atol=0)
        assert rank is op._RANK


@torch.library.custom_op("small_ar_test::plain", mutates_args=())
def _plain_op(x: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
    return x.clone()


_plain_op.register_fake(lambda x, rank: torch.empty_like(x))


@torch.library.custom_op("small_ar_test::valid_rows", mutates_args=())
def _valid_rows_op(
    x: torch.Tensor, n_valid: torch.Tensor, rank: torch.Tensor
) -> torch.Tensor:
    return x.clone()


_valid_rows_op.register_fake(lambda x, n_valid, rank: torch.empty_like(x))


@pytest.mark.parametrize("rows,traced", [(32, "valid_rows"), (64, "plain")])
def test_chip_pair_choice_keeps_the_token_count_dynamic(
    armed, valid_rows, monkeypatch, rows, traced
):
    """Pair rows at the row cap (64 and 64), traced the way the backbone is
    (token count marked dynamic): the choice is the cap rule `rows > 32`, so
    the trace keeps the token count dynamic. `rows >= 64` beside the row cap's
    `rows <= 64` pinned it to 64 (ConstraintViolationError)."""
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_MAX_ROWS", 64)
    monkeypatch.setattr(op, "_PAIR_ROWS", 64)
    monkeypatch.setattr(op, "_AR_OP", _plain_op)
    monkeypatch.setattr(op, "_AR_VALID_OP", _valid_rows_op)
    targets = []

    def backend(gm, example_inputs):
        targets.extend(node.target for node in gm.graph.nodes)
        return gm.forward

    torch._dynamo.reset()
    x = _block(rows)
    torch._dynamo.mark_dynamic(x, 0)
    compiled = torch.compile(
        lambda x: op.all_reduce_or(x, MESH, _fallback), backend=backend, fullgraph=True
    )
    compiled(x)
    torch._dynamo.reset()
    called = {
        name
        for name in ("plain", "valid_rows")
        if getattr(torch.ops.small_ar_test, name).default in targets
    }
    assert called == {traced}


def test_valid_rows_count_is_the_whole_block_without_padding(
    armed, valid_rows, monkeypatch
):
    from vllm_torchtpu.layers.adapter import token_padding

    token_padding._padding_state.update(64, 64)
    op.all_reduce_or(_block(32), MESH, _fallback)
    (_, n_valid, _), _ = valid_rows.call_args
    assert n_valid.tolist() == [32]


@pytest.mark.parametrize("rows", [1, 8])
def test_valid_rows_below_a_row_tile_keeps_the_two_shot_and_reads_the_mask(
    armed, valid_rows, monkeypatch, rows
):
    """Fewer rows than a row tile have no fold path: the two-shot kernel, its
    input carrying a live zero read of the mask (a NaN mask entry poisons
    it)."""
    from vllm_torchtpu.layers.adapter import token_padding

    ar, _ = armed
    x = _block(rows)
    op.all_reduce_or(x, MESH, _fallback)
    valid_rows.assert_not_called()
    (block, rank), _ = ar.call_args
    torch.testing.assert_close(block, x, rtol=0, atol=0)
    monkeypatch.setattr(
        token_padding._padding_state,
        "local_padding_mask",
        torch.full((64,), float("nan")),
    )
    op.all_reduce_or(x, MESH, _fallback)
    (block, _), _ = ar.call_args
    assert torch.isnan(block).all()


def test_valid_rows_fallback_reads_the_mask(armed, valid_rows, monkeypatch):
    from vllm_torchtpu.layers.adapter import token_padding

    monkeypatch.setattr(
        token_padding._padding_state,
        "local_padding_mask",
        torch.full((256,), float("nan")),
    )
    out = op.all_reduce_or(_block(op.MAX_ROWS + 1), MESH, _fallback)
    assert torch.isnan(out).all()
    valid_rows.assert_not_called()


def test_valid_rows_without_a_padding_mask_is_the_two_shot(
    armed, valid_rows, monkeypatch
):
    from vllm_torchtpu.layers.adapter import token_padding

    monkeypatch.setattr(token_padding, "_padding_state", None)
    ar, _ = armed
    x = _block(16)
    assert op.all_reduce_or(x, MESH, _fallback) is ar.return_value
    valid_rows.assert_not_called()


def test_valid_rows_leaves_the_draft_traces_on_the_sized_op(
    armed, valid_rows, sized, monkeypatch
):
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: False)
    assert op.all_reduce_or(_block(16), MESH, _fallback) is sized.return_value
    valid_rows.assert_not_called()


# --- TPU_FUSED_OPROJ_AR: row_parallel_or ---------------------------------------------
K_OPROJ, N_OPROJ = 1024, 6144


class _RowParallel:
    """A per-channel FP8 RowParallelLinear on the weight-streaming kernel."""

    def __init__(self, k=K_OPROJ, n=N_OPROJ, **attrs):
        from vllm_torchtpu.layers.adapter.linear_common import FP8_PALLAS_N_ATTR

        self.weight = torch.zeros(k, n).to(torch.float8_e4m3fn)
        self.weight_scale = torch.ones(n)
        self.bias = None
        self.reduce_results = True
        self.tp_size = CORES
        setattr(self, FP8_PALLAS_N_ATTR, n)
        for name, value in attrs.items():
            setattr(self, name, value)
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return (x[:, :1].repeat(1, self.weight.shape[1]), None)


@pytest.fixture
def fused(armed, monkeypatch):
    mm_ar = Mock(name="matmul_all_reduce_op")
    monkeypatch.setattr(op, "_MM_AR_OP", mm_ar)
    return mm_ar


@pytest.mark.parametrize("rows", [1, 4, 8, 16])
def test_decode_block_takes_the_fused_kernel(fused, rows):
    layer = _RowParallel()
    x = _block(rows, hidden=K_OPROJ)
    assert op.row_parallel_or(x, layer) is fused.return_value
    (block, w, w_s, rank), _ = fused.call_args
    torch.testing.assert_close(block, x, rtol=0, atol=0)
    assert w is layer.weight and w_s is layer.weight_scale and rank is op._RANK
    assert layer.calls == 0


@pytest.mark.parametrize(
    "rows,layer",
    [
        (17, _RowParallel()),  # above the kernel's 16 rows
        (4, _RowParallel(k=2048, n=16384)),  # not a measured shape
        (4, _RowParallel(bias=torch.zeros(N_OPROJ))),
        (4, _RowParallel(reduce_results=False)),
        (4, _RowParallel(tp_size=CORES // 2)),  # TP group is not the mesh
        (4, _RowParallel(weight_pallas=torch.zeros(1))),  # padded kernel copy
        (4, _RowParallel(_tpu_keep_vllm_weight_layout=True)),
        (4, _RowParallel(_tpu_prequant_slot=object())),
    ],
    ids=[
        "rows17",
        "shape",
        "bias",
        "no_reduce",
        "tp_not_mesh",
        "padded",
        "vllm_layout",
        "prequant",
    ],
)
def test_other_blocks_keep_the_layer_forward(fused, rows, layer):
    x = _block(rows, hidden=layer.weight.shape[0])
    out = op.row_parallel_or(x, layer)
    fused.assert_not_called()
    assert layer.calls == 1
    torch.testing.assert_close(out, layer(x)[0], rtol=0, atol=0)


def test_not_fp8_pallas_keeps_the_layer_forward(fused):
    from vllm_torchtpu.layers.adapter.linear_common import FP8_PALLAS_N_ATTR

    layer = _RowParallel()
    delattr(layer, FP8_PALLAS_N_ATTR)
    op.row_parallel_or(_block(4, hidden=K_OPROJ), layer)
    fused.assert_not_called()
    assert layer.calls == 1


def test_unarmed_or_outside_warmup_keeps_the_layer_forward(armed, monkeypatch):
    layer = _RowParallel()
    monkeypatch.setattr(op, "_MM_AR_OP", None)
    op.row_parallel_or(_block(4, hidden=K_OPROJ), layer)
    assert layer.calls == 1
    mm_ar = Mock()
    monkeypatch.setattr(op, "_MM_AR_OP", mm_ar)
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: False)
    op.row_parallel_or(_block(4, hidden=K_OPROJ), layer)
    mm_ar.assert_not_called()
    assert layer.calls == 2


def test_fused_input_depends_on_the_rank_buffer(fused, monkeypatch):
    """The fused side reads the rank buffer (retain), as the other side of the row fork
    does, so both warmup traces lift the same buffers."""
    monkeypatch.setattr(op, "_RANK", torch.tensor([float("nan")]))
    op.row_parallel_or(_block(4, hidden=K_OPROJ), _RowParallel())
    (block, *_), _ = fused.call_args
    assert torch.isnan(block).all()


def test_fused_flag_defaults_on(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_FUSED_OPROJ_AR", raising=False)
    monkeypatch.delenv("TPU_FUSED_OPROJ_AR_WAVES", raising=False)
    assert envs.environment_variables["TPU_FUSED_OPROJ_AR"]() is True
    assert envs.environment_variables["TPU_FUSED_OPROJ_AR_WAVES"]() is True


@pytest.mark.parametrize("k_tp8", [2048, 1536])
def test_tp8_shapes_take_the_fused_kernel(fused, k_tp8):
    layer = _RowParallel(k=k_tp8, n=N_OPROJ)
    x = _block(16, hidden=k_tp8)
    assert op.row_parallel_or(x, layer) is fused.return_value
    (block, w, w_s, rank), _ = fused.call_args
    torch.testing.assert_close(block, x, rtol=0, atol=0)
    assert w is layer.weight and w_s is layer.weight_scale and rank is op._RANK
    assert layer.calls == 0


def test_uv_oproj_supports_unscaled_bf16_and_scaled_fp8_w_uv(armed, monkeypatch):
    from types import SimpleNamespace

    uv_unscaled = Mock(name="uv_mm_ar_op")
    uv_scaled = Mock(name="uv_scaled_mm_ar_op")
    monkeypatch.setattr(op, "_UV_MM_AR_OP", uv_unscaled)
    monkeypatch.setattr(op, "_UV_SCALED_MM_AR_OP", uv_scaled)
    monkeypatch.setattr(op.envs, "TPU_FUSED_OPROJ_AR_MAX_ROWS", 96)

    layer = _RowParallel(k=2048, n=N_OPROJ)
    x_lat = _block(64, hidden=8 * 512)

    # 1. Unscaled bfloat16 W_UV -> _UV_MM_AR_OP (5 operands)
    attn_bf16 = SimpleNamespace(
        W_UV=torch.zeros(8, 512, 256, dtype=torch.bfloat16),
        W_UV_scale=None,
    )
    assert op.uv_oproj_fits(64, attn_bf16, layer)
    assert op.uv_row_parallel(x_lat, attn_bf16, layer) is uv_unscaled.return_value
    (lat_arg, wuv_arg, w_arg, ws_arg, rank_arg), _ = uv_unscaled.call_args
    torch.testing.assert_close(lat_arg, x_lat, rtol=0, atol=0)
    assert wuv_arg is attn_bf16.W_UV and w_arg is layer.weight
    assert ws_arg is layer.weight_scale and rank_arg is op._RANK
    uv_scaled.assert_not_called()

    # 2. Scaled fp8 W_UV + [8, 1, 256] bf16 scale -> _UV_SCALED_MM_AR_OP (6 args)
    attn_fp8_3d = SimpleNamespace(
        W_UV=torch.zeros(8, 512, 256).to(torch.float8_e4m3fn),
        W_UV_scale=torch.ones(8, 1, 256, dtype=torch.bfloat16),
    )
    assert op.uv_oproj_fits(64, attn_fp8_3d, layer)
    assert op.uv_row_parallel(x_lat, attn_fp8_3d, layer) is uv_scaled.return_value
    (lat_s, wuv_s, scale_s, w_s_arg, ws_s_arg, rank_s), _ = uv_scaled.call_args
    torch.testing.assert_close(lat_s, x_lat, rtol=0, atol=0)
    assert wuv_s is attn_fp8_3d.W_UV and scale_s is attn_fp8_3d.W_UV_scale
    assert w_s_arg is layer.weight and ws_s_arg is layer.weight_scale
    assert rank_s is op._RANK

    # 3. Scaled float8_e4m3fn W_UV + [8, 256] f32 scale -> also supported
    attn_fp8_2d = SimpleNamespace(
        W_UV=torch.zeros(8, 512, 256).to(torch.float8_e4m3fn),
        W_UV_scale=torch.ones(8, 256, dtype=torch.float32),
    )
    assert op.uv_oproj_fits(64, attn_fp8_2d, layer)

    # 4. Reject mismatched W_UV_scale shape or unscaled fp8 W_UV
    bad_shape = SimpleNamespace(
        W_UV=torch.zeros(8, 512, 256).to(torch.float8_e4m3fn),
        W_UV_scale=torch.ones(8, 2, 256, dtype=torch.bfloat16),
    )
    assert not op.uv_oproj_fits(64, bad_shape, layer)
    unscaled_fp8 = SimpleNamespace(
        W_UV=torch.zeros(8, 512, 256).to(torch.float8_e4m3fn),
        W_UV_scale=None,
    )
    assert not op.uv_oproj_fits(64, unscaled_fp8, layer)


def test_prebuild_builds_both_unscaled_and_scaled_uv_ops(monkeypatch):
    import types

    import vllm.distributed.parallel_state as ps

    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE", True)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_DRAFT", False)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_CHIP_PAIRS", 0)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_VALID_ROWS", False)
    monkeypatch.setattr(op.envs, "TPU_FUSED_OPROJ_AR", True)
    monkeypatch.setattr(op.envs, "TPU_FUSED_UV_OPROJ", True)
    for name in (
        "_AR_OP",
        "_RS_OP",
        "_MM_AR_OP",
        "_UV_MM_AR_OP",
        "_UV_SCALED_MM_AR_OP",
    ):
        monkeypatch.setattr(op, name, None)
    monkeypatch.setattr(
        op,
        "build_ep_mesh",
        lambda: types.SimpleNamespace(shape={op.EP_AXIS_NAME: CORES}),
    )
    group = types.SimpleNamespace(ranks=list(MESH))
    monkeypatch.setattr(op, "get_ep_group", lambda: group)
    monkeypatch.setattr(op, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(op.torch, "tensor", lambda *a, **k: "rank")
    monkeypatch.setattr(op, "_build_all_reduce", lambda *a, **k: "ar")
    monkeypatch.setattr(op, "_build_reduce_scatter", lambda *a, **k: "rs")
    monkeypatch.setattr(op, "_build_matmul_all_reduce", lambda *a, **k: "mm_ar")
    built_uv = []
    monkeypatch.setattr(
        op,
        "_build_uv_matmul_all_reduce",
        lambda mesh, waves, max_m, scaled=False, **kw: (
            built_uv.append((scaled, kw.get("fast_pairs", False)))
            or ("uv_scaled" if scaled else "uv_unscaled")
        ),
    )
    monkeypatch.setattr(ps, "get_dp_group", lambda: group)
    monkeypatch.setattr(ps, "get_tp_group", lambda: group)
    op.prebuild(HIDDEN)
    assert built_uv == [(False, False), (True, False)]
    assert op._UV_MM_AR_OP == "uv_unscaled"
    assert op._UV_SCALED_MM_AR_OP == "uv_scaled"


# --- TPU_SMALL_ALL_REDUCE_DP_TP (intra-DP-replica 2-D mesh) ------------------


def _setup_dp2_tp8_prebuild(
    monkeypatch,
    *,
    dp_tp_flag: bool,
    mesh_index: int = 11,
    gather_rows: list[dict] | None = None,
    pairs: int = 0,
    valid_rows: bool = True,
    draft: bool = True,
    uv: bool = True,
):
    import types

    import numpy as np
    import vllm.distributed.parallel_state as ps

    dp_size, tp_size = 2, 8
    ep_ranks = list(range(dp_size * tp_size))
    dp_replica = mesh_index // tp_size
    tp_ranks = list(range(dp_replica * tp_size, (dp_replica + 1) * tp_size))
    dp_ranks = [mesh_index % tp_size, tp_size + (mesh_index % tp_size)]

    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE", True)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_DP_TP", dp_tp_flag)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_DRAFT", draft)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_CHIP_PAIRS", pairs)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_VALID_ROWS", valid_rows)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_MAX_ROWS", 64)
    monkeypatch.setattr(op.envs, "TPU_FUSED_OPROJ_AR", True)
    monkeypatch.setattr(op.envs, "TPU_FUSED_UV_OPROJ", uv)
    monkeypatch.setattr(op.envs, "TPU_FUSED_OPROJ_AR_MAX_ROWS", 64)

    for attr in (
        "_AR_OP",
        "_AR_SIZED_OP",
        "_RS_OP",
        "_AR_VALID_OP",
        "_MM_AR_OP",
        "_UV_MM_AR_OP",
        "_UV_SCALED_MM_AR_OP",
        "_RANK",
        "_TP_RANK",
        "_DP_LANE",
    ):
        monkeypatch.setattr(op, attr, None)
    monkeypatch.setattr(op, "_TP_GROUP_RANKS", ())
    monkeypatch.setattr(op, "_PAIR_ROWS", 0)

    fake_devs = np.asarray(
        [types.SimpleNamespace(id=i) for i in range(dp_size * tp_size)],
        dtype=object,
    )
    fake_ep_mesh = types.SimpleNamespace(
        shape={op.EP_AXIS_NAME: dp_size * tp_size},
        size=dp_size * tp_size,
        devices=fake_devs,
        axis_names=(op.EP_AXIS_NAME,),
    )
    monkeypatch.setattr(op, "build_ep_mesh", lambda: fake_ep_mesh)
    monkeypatch.setattr(
        op, "get_ep_group", lambda: types.SimpleNamespace(ranks=ep_ranks)
    )
    monkeypatch.setattr(op, "ep_mesh_index", lambda: mesh_index)
    monkeypatch.setattr(
        ps, "get_dp_group", lambda: types.SimpleNamespace(ranks=dp_ranks)
    )
    monkeypatch.setattr(
        ps, "get_tp_group", lambda: types.SimpleNamespace(ranks=tp_ranks)
    )

    # Build CPU tensors even when device="tpu" is passed.
    orig_tensor = torch.tensor
    monkeypatch.setattr(
        op.torch,
        "tensor",
        lambda data, dtype=None, device=None: orig_tensor(data, dtype=dtype),
    )

    monkeypatch.setattr(
        op.jax.sharding,
        "Mesh",
        lambda devices, axis_names: types.SimpleNamespace(
            devices=devices,
            axis_names=tuple(axis_names),
            shape=dict(zip(axis_names, devices.shape)),
            size=int(devices.size),
        ),
    )

    if gather_rows is None:
        gather_rows = [
            dict(
                mesh_index=i,
                tp_ranks=tuple(
                    range((i // tp_size) * tp_size, ((i // tp_size) + 1) * tp_size)
                ),
            )
            for i in range(dp_size * tp_size)
        ]
    monkeypatch.setattr(op, "_gather", lambda _obj: list(gather_rows))

    if valid_rows:
        from jax.experimental.pallas import tpu as pltpu

        monkeypatch.setattr(
            pltpu,
            "get_tpu_info",
            lambda: types.SimpleNamespace(get_sublane_tiling=lambda _dt: 16),
        )

    recorded: dict[str, list] = {
        "ar": [],
        "rs": [],
        "valid": [],
        "mm": [],
        "uv": [],
        "pairs": [],
    }
    monkeypatch.setattr(
        op,
        "_arm_chip_pairs",
        lambda mesh, idx, hidden, lane_axis=None: (
            recorded["pairs"].append((mesh.shape, idx, hidden, lane_axis)) or pairs
        ),
    )
    monkeypatch.setattr(
        op,
        "_build_all_reduce",
        lambda mesh, psum_above=None, pair_rows=0, lane_axis=None: (
            recorded["ar"].append((mesh.shape, psum_above, pair_rows, lane_axis))
            or Mock(name=f"ar_{psum_above}_{lane_axis}")
        ),
    )
    monkeypatch.setattr(
        op,
        "_build_reduce_scatter",
        lambda mesh: recorded["rs"].append(mesh.shape) or Mock(name="rs"),
    )
    monkeypatch.setattr(
        op,
        "_build_valid_rows_all_reduce",
        lambda mesh, tile_rows, lane_axis=None: (
            recorded["valid"].append((mesh.shape, tile_rows, lane_axis))
            or Mock(name="valid_ar")
        ),
    )
    monkeypatch.setattr(
        op,
        "_build_matmul_all_reduce",
        lambda mesh, waves, max_m, lane_axis=None, **_kw: (
            recorded["mm"].append((mesh.shape, waves, max_m, lane_axis))
            or Mock(name="mm_ar")
        ),
    )
    monkeypatch.setattr(
        op,
        "_build_uv_matmul_all_reduce",
        lambda mesh, waves, max_m, scaled=False, lane_axis=None, **_kw: (
            recorded["uv"].append((mesh.shape, waves, max_m, scaled, lane_axis))
            or Mock(name=f"uv_{scaled}")
        ),
    )
    return recorded, tuple(tp_ranks)


def test_dp2_tp8_flag_off_keeps_legacy_1d_behavior(monkeypatch):
    """With TPU_SMALL_ALL_REDUCE_DP_TP=False (default), DP2xTP8 leaves
    tp_all_reduce=False, builds no fused o_proj ops, and falls back on TP8."""
    recorded, tp_ranks = _setup_dp2_tp8_prebuild(monkeypatch, dp_tp_flag=False)
    op.prebuild(6144)

    assert op._CORES == 16
    assert op._DP_LANE is None
    assert op._TP_RANK is None
    assert op._TP_GROUP_RANKS == ()
    assert op._MM_AR_OP is None
    assert op._UV_MM_AR_OP is None
    assert op._UV_SCALED_MM_AR_OP is None
    assert recorded["mm"] == []
    assert recorded["uv"] == []

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: True)
    fallback = Mock(return_value="xla_ar")
    assert op.all_reduce_or(_block(16, hidden=6144), tp_ranks, fallback) == "xla_ar"
    fallback.assert_called_once()


def test_dp2_tp8_flag_on_arms_2d_mesh_and_dispatches_per_replica(monkeypatch):
    """With TPU_SMALL_ALL_REDUCE_DP_TP=True on rank 11 (DP replica 1, TP rank 3),
    prebuild builds the 2-D (dp_lane=2, d=8) mesh, sets _TP_RANK=[3] and
    _DP_LANE=[1], and dispatches TP8 all_reduce_or, row_parallel_or, and
    uv_row_parallel with both (_RANK, _DP_LANE)."""
    from types import SimpleNamespace

    from vllm_torchtpu.layers.adapter import token_padding

    recorded, tp_ranks = _setup_dp2_tp8_prebuild(
        monkeypatch, dp_tp_flag=True, mesh_index=11, pairs=64
    )
    op.prebuild(6144)

    expected_shape = {op.DP_LANE_AXIS_NAME: 2, op.EP_AXIS_NAME: 8}
    assert op._CORES == 8
    assert op._TP_GROUP_RANKS == (8, 9, 10, 11, 12, 13, 14, 15)
    assert tp_ranks == op._TP_GROUP_RANKS
    assert op._RANK.tolist() == [3]
    assert op._TP_RANK is op._RANK
    assert op._DP_LANE.tolist() == [1]
    assert op._DP_COMBINE is False
    assert op._RS_OP is None
    assert recorded["rs"] == []
    assert recorded["pairs"] == [(expected_shape, 11, 6144, op.DP_LANE_AXIS_NAME)]
    assert recorded["ar"] == [
        (expected_shape, None, 64, op.DP_LANE_AXIS_NAME),
        (expected_shape, 64, 64, op.DP_LANE_AXIS_NAME),
    ]
    assert recorded["valid"] == [(expected_shape, 16, op.DP_LANE_AXIS_NAME)]
    assert len(recorded["mm"]) == 1
    assert recorded["mm"][0][0] == expected_shape
    assert recorded["mm"][0][3] == op.DP_LANE_AXIS_NAME
    assert len(recorded["uv"]) == 2

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(op.shape_variants, "in_warmup", lambda: True)
    state = token_padding.TokenPaddingState.create(128, "cpu")
    state.update(2, 128)
    monkeypatch.setattr(token_padding, "_padding_state", state)

    # 1. Valid-rows path (< pair_rows=64): passes (x, n_valid, _RANK, _DP_LANE).
    x16 = _block(16, hidden=6144)
    assert op.all_reduce_or(x16, tp_ranks, _fallback) is op._AR_VALID_OP.return_value
    (blk_arg, nv_arg, r_arg, l_arg), _ = op._AR_VALID_OP.call_args
    assert blk_arg is x16 and nv_arg.tolist() == [2]
    assert r_arg is op._RANK and l_arg is op._DP_LANE

    # 2. Chip-pairs path (64 >= pair_rows=64): passes (retain(x), _RANK, _DP_LANE).
    x64 = _block(64, hidden=6144)
    assert op.all_reduce_or(x64, tp_ranks, _fallback) is op._AR_OP.return_value
    (blk64, r64, l64), _ = op._AR_OP.call_args
    torch.testing.assert_close(blk64, x64, rtol=0, atol=0)
    assert r64 is op._RANK and l64 is op._DP_LANE

    # 3. Other groups (EP16, DP2, DP0's TP8) fall back untouched.
    fb = Mock(return_value="fb")
    assert op.all_reduce_or(x16, tuple(range(16)), fb) == "fb"
    assert op.all_reduce_or(x16, (3, 11), fb) == "fb"
    assert op.all_reduce_or(x16, tuple(range(8)), fb) == "fb"
    assert fb.call_count == 3

    # 4. row_parallel_or and uv_row_parallel pass (_RANK, _DP_LANE).
    layer = _RowParallel(k=2048, n=6144, tp_size=8)
    x_in = _block(16, hidden=2048)
    assert op.row_parallel_or(x_in, layer) is op._MM_AR_OP.return_value
    (_, _, _, r_mm, l_mm), _ = op._MM_AR_OP.call_args
    assert r_mm is op._RANK and l_mm is op._DP_LANE

    attn_fp8 = SimpleNamespace(
        W_UV=torch.zeros(8, 512, 256).to(torch.float8_e4m3fn),
        W_UV_scale=torch.ones(8, 1, 256, dtype=torch.bfloat16),
    )
    x_lat = _block(16, hidden=8 * 512)
    assert op.uv_oproj_fits(16, attn_fp8, layer)
    assert (
        op.uv_row_parallel(x_lat, attn_fp8, layer)
        is op._UV_SCALED_MM_AR_OP.return_value
    )
    (*_, r_uv, l_uv), _ = op._UV_SCALED_MM_AR_OP.call_args
    assert r_uv is op._RANK and l_uv is op._DP_LANE

    # 5. retain() depends on _DP_LANE as well as _RANK so large-bucket fallback
    # lifts identical buffers during shape_variants warmup.
    monkeypatch.setattr(op, "_DP_LANE", torch.tensor([float("nan")]))
    out_large = op.all_reduce_or(_block(128, hidden=6144), tp_ranks, _fallback)
    assert torch.isnan(out_large).all()


def test_dp2_tp8_noncontiguous_tp_groups_decline_cleanly(monkeypatch):
    """If _gather reports TP groups that do not match contiguous (dp, tp) rows
    of ep_group.ranks, prebuild logs a warning and stays on the 1-D EP mesh."""
    interleaved = [
        dict(mesh_index=i, tp_ranks=tuple(range(i % 2, 16, 2))) for i in range(16)
    ]
    recorded, _ = _setup_dp2_tp8_prebuild(
        monkeypatch, dp_tp_flag=True, mesh_index=0, gather_rows=interleaved
    )
    op.prebuild(6144)
    assert op._CORES == 16
    assert op._DP_LANE is None
    assert op._TP_GROUP_RANKS == ()
    assert op._MM_AR_OP is None
    assert recorded["mm"] == []


def test_arm_chip_pairs_checks_each_dp_lane_slice(monkeypatch):
    """_arm_chip_pairs validates chip pairing per tp_size slice on a 2-D mesh."""
    import types

    import numpy as np

    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_CHIP_PAIRS", 64)
    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_MAX_ROWS", 64)
    monkeypatch.setattr(op, "_CORES", 8)
    devs = np.asarray([types.SimpleNamespace(id=i) for i in range(16)], dtype=object)
    tp_mesh = types.SimpleNamespace(
        devices=devs.reshape(2, 8),
        shape={op.DP_LANE_AXIS_NAME: 2, op.EP_AXIS_NAME: 8},
    )
    # Two valid 4-chip slices (each pairing 2i and 2i+1 onto distinct chips).
    places = [((d, c // 2, 0), c % 2) for d in range(2) for c in range(8)]
    monkeypatch.setattr(op, "_chip_places", lambda mesh, idx: places)
    monkeypatch.setattr(op, "_selftest_pairs", lambda *a, **k: True)
    monkeypatch.setattr(
        op, "_gather", lambda _obj: [dict(mesh_index=i, ok=True) for i in range(16)]
    )
    assert op._arm_chip_pairs(tp_mesh, 0, 6144, lane_axis=op.DP_LANE_AXIS_NAME) == 64

    # Corrupting slice 1's pairing raises ValueError.
    bad_places = list(places)
    bad_places[8], bad_places[10] = bad_places[10], bad_places[8]
    monkeypatch.setattr(op, "_chip_places", lambda mesh, idx: bad_places)
    with pytest.raises(ValueError, match="chip-pair"):
        op._arm_chip_pairs(tp_mesh, 0, 6144, lane_axis=op.DP_LANE_AXIS_NAME)


def test_ep_mesh_order_stays_rank_ordered_for_dp_tp_flag(monkeypatch):
    """Even when DCP=1 and PCP=1, TPU_SMALL_ALL_REDUCE_DP_TP=1 keeps _ep_mesh_order
    in rank order so reshaping (dp, tp) aligns with DP replicas across hosts."""
    import types

    from vllm_torchtpu.distributed import ep_mesh

    device_ids = (0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15)
    monkeypatch.setattr(ep_mesh, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(ep_mesh, "get_dcp_world_size", lambda: 1)
    monkeypatch.setattr(
        ep_mesh.parallel_state,
        "get_dp_group",
        lambda: types.SimpleNamespace(world_size=2),
    )
    monkeypatch.setattr(
        ep_mesh.parallel_state,
        "get_tp_group",
        lambda: types.SimpleNamespace(world_size=8),
    )

    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_DP_TP", False)
    assert ep_mesh._ep_mesh_order(device_ids) != tuple(range(16))

    monkeypatch.setattr(op.envs, "TPU_SMALL_ALL_REDUCE_DP_TP", True)
    assert ep_mesh._ep_mesh_order(device_ids) == tuple(range(16))
