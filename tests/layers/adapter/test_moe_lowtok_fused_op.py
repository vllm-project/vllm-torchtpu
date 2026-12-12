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
"""Which deployments arm the fused few-token collectives, which steps take
them, and how the FP8 MoE method hands a step to them.

The kernel itself runs in TPU interpret mode on 8 CPU devices in
tests/kernels/experimental/test_moe_lowtok_fused_collectives.py.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import vllm.distributed.parallel_state as ps
from jax.sharding import Mesh

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.chip_topology import ChipTopology
from vllm_torchtpu.distributed.ep_mesh import DP_AXIS_NAME, EP_AXIS_NAME, TP_AXIS_NAME
from vllm_torchtpu.layers.adapter import (
    fused_moe_ep,
    fused_moe_ep_v3,
    sequence_parallel,
    small_all_reduce_op,
    token_padding,
)
from vllm_torchtpu.layers.adapter import moe_lowtok_fused_op as op
from vllm_torchtpu.layers.adapter.quantization import fp8
from vllm_torchtpu.layers.core import fused_moe_gmm

pytestmark = pytest.mark.cpu_test

TOPK = 10


def _set_env(monkeypatch, name, value):
    """Give one of envs' lazily read values to this test only.

    Set in the module's dict, the value shadows the environment and any
    attribute another test left on the module (a setenv would be shadowed by
    one), and monkeypatch removes it afterwards or restores the one found.
    """
    monkeypatch.setitem(vars(envs), name, value)


@pytest.fixture
def fresh(monkeypatch):
    """Unarmed module state and the op build stubbed."""
    for name, value in (
        ("_OPS", {}),
        ("_DP", 0),
        ("_TP", 0),
        ("_ARMED", False),
        ("_CHECKED", False),
        ("_STATICS", None),
    ):
        monkeypatch.setattr(op, name, value)
    build = Mock(name="_build_op")
    monkeypatch.setattr(op, "_build_op", build)
    return build


def _chip_topology(cores, chip_devices):
    """The visible devices 0..cores-1 grouped into chips of ``chip_devices``."""
    chips = [list(range(c, c + chip_devices)) for c in range(0, cores, chip_devices)]
    return ChipTopology(chips, list(range(cores)))


def _layout(
    monkeypatch,
    *,
    dp,
    tp,
    cores=8,
    mesh=True,
    groups_match=True,
    index=5,
    chip_devices=2,
):
    """The model-parallel groups, the EP mesh (devices 0..cores-1 in mesh
    order) and the chip topology prebuild reads (TPU7x: chips of two
    devices); the groups check (a collective over the EP group) as a mock
    that agrees when ``groups_match`` and this worker's chip verdict are
    True, as the real one does over every worker."""
    monkeypatch.setattr(
        small_all_reduce_op,
        "get_chip_topology",
        lambda: _chip_topology(cores, chip_devices),
    )
    ep_mesh = SimpleNamespace(
        shape={EP_AXIS_NAME: cores},
        devices=np.asarray([SimpleNamespace(id=d) for d in range(cores)]),
    )
    monkeypatch.setattr(op, "build_ep_mesh", lambda: ep_mesh if mesh else None)
    monkeypatch.setattr(ps, "get_tp_group", lambda: SimpleNamespace(world_size=tp))
    monkeypatch.setattr(ps, "get_dp_group", lambda: SimpleNamespace(world_size=dp))
    monkeypatch.setattr(op, "ep_mesh_index", lambda: index)
    check = Mock(
        name="groups_match_mesh",
        side_effect=lambda index, tp, dp=0, *, chips=True: groups_match and chips,
    )
    monkeypatch.setattr(small_all_reduce_op, "groups_match_mesh", check)
    return check


def test_dp4_tp2_arms_the_op(monkeypatch, fresh):
    check = _layout(monkeypatch, dp=4, tp=2, index=5)
    op.prebuild()
    assert op._ARMED is True
    assert (op._DP, op._TP) == (4, 2)
    # The scores op's statics, read once here, outside any trace.
    assert op.moe_lowtok_scores.op_statics() == op._STATICS
    check.assert_called_once_with(5, 2, 4, chips=True)


@pytest.mark.parametrize(
    "layout",
    [
        dict(dp=1, tp=8),
        dict(dp=8, tp=1),
        dict(dp=2, tp=4),
        dict(dp=4, tp=2, cores=16),
        dict(dp=1, tp=2, cores=2),
    ],
    ids=["tp8", "dp8_tp1", "dp2_tp4", "not_the_mesh", "one_engine_tp2"],
)
def test_other_layouts_leave_it_unarmed_without_the_groups_collective(
    monkeypatch, fresh, layout
):
    """TP8 (the other measured decode layout), TP other than a chip's pair, a DP x TP
    that is not the EP mesh, or one engine on a chip's pair (nothing to
    dispatch over DP): the default MoE path, and no collective. Every worker
    of such a layout sees the same group sizes, so all skip it. None of these
    is a misconfigured DP x TP2 layout, so the op itself does not warn."""
    check = _layout(monkeypatch, **layout)
    logger = Mock(name="logger")
    monkeypatch.setattr(op, "logger", logger)
    op.prebuild()
    assert op._ARMED is False
    check.assert_not_called()
    logger.warning_once.assert_not_called()


@pytest.mark.parametrize(
    "chip_devices,armed", [(2, True), (1, False)], ids=["tpu7x", "one_device_chips"]
)
def test_the_chip_topology_decides_and_a_disarmed_tp_pair_is_logged(
    monkeypatch, fresh, chip_devices, armed
):
    """The DP4 x TP2 layout arms where each TP pair of the mesh is one chip's
    two devices (TPU7x) without a warning; where chips hold one device the op
    stays off and says so once, with the topology."""
    _layout(monkeypatch, dp=4, tp=2, chip_devices=chip_devices)
    logger = Mock(name="logger")
    monkeypatch.setattr(small_all_reduce_op, "logger", logger)
    op.prebuild()
    assert op._ARMED is armed
    if armed:
        logger.warning_once.assert_not_called()
    else:
        logger.warning_once.assert_called_once()
        _, what, described, tp, _ = logger.warning_once.call_args.args
        assert (what, tp) == ("The moe_lowtok fused collectives", 2)
        assert described == _chip_topology(8, 1).describe()


def test_a_tp_pair_across_chips_still_joins_the_groups_collective(monkeypatch, fresh):
    """A DP4 x TP2 layout on single-device chips: this worker's chip check
    fails, and it still enters the groups collective with that verdict, so a
    worker whose check passed is not left waiting there; the op stays off."""
    check = _layout(monkeypatch, dp=4, tp=2, chip_devices=1, index=5)
    op.prebuild()
    assert op._ARMED is False
    check.assert_called_once_with(5, 2, 4, chips=False)


def test_tp_groups_off_the_mesh_blocks_leave_it_unarmed(monkeypatch, fresh):
    """A DP x TP2 layout whose groups are not the mesh's blocks keeps the
    XLA collectives and says so once, as the chip check does."""
    _layout(monkeypatch, dp=4, tp=2, groups_match=False)
    logger = Mock(name="logger")
    monkeypatch.setattr(op, "logger", logger)
    op.prebuild()
    assert op._ARMED is False
    logger.warning_once.assert_called_once()
    assert logger.warning_once.call_args.args[1:] == (4, 2, 2)


def test_no_expert_parallel_mesh_leaves_it_unarmed(monkeypatch, fresh):
    _layout(monkeypatch, dp=4, tp=2, mesh=False)
    op.prebuild()
    assert op._ARMED is False


def test_prebuild_checks_the_layout_once(monkeypatch, fresh):
    check = _layout(monkeypatch, dp=4, tp=2)
    op.prebuild()
    op.prebuild()
    check.assert_called_once()


@pytest.fixture
def replicated(monkeypatch):
    monkeypatch.setattr(sequence_parallel, "_ACTIVE", False)


def _layer(fused_op=None):
    """A layer as the FP8 method's weight processing leaves it: the op
    maybe_prebuild kept on it, if any."""
    return SimpleNamespace(_lowtok_fused_op=fused_op)


@pytest.fixture
def recorded_build(monkeypatch):
    """The real _build_op on a DP4 x TP2 layout, with the EP mesh, the program
    and the registration recorded: (program calls, registered names)."""
    monkeypatch.setattr(op, "_OPS", {})
    monkeypatch.setattr(
        fused_moe_gmm, "_GMM_FP8_MOE_SCHEDULE", fused_moe_gmm.GmmFp8MoeSchedule()
    )
    monkeypatch.setattr(op, "_DP", 4)
    monkeypatch.setattr(op, "_TP", 2)
    monkeypatch.setattr(
        op, "build_ep_mesh", lambda: SimpleNamespace(devices=list(range(8)))
    )
    monkeypatch.setattr(op, "dp_tp_view", lambda mesh, tp: object())
    monkeypatch.setattr(fused_moe_gmm, "_MOE_LOWTOK_MAX_TOKENS", 448)
    # What prebuild reads when it arms the op.
    monkeypatch.setattr(op, "_STATICS", op.moe_lowtok_scores.op_statics())
    programs, names = [], []

    def program(mesh, topk, cap, *, topk_weights_dtype, statics):
        assert statics == op._STATICS
        programs.append(
            (
                topk,
                cap,
                str(topk_weights_dtype),
                statics.gmm_rhs_stream,
                statics.gmm_tuned_fp8_moe,
            )
        )
        return Mock(name="program")

    def register(name, fn, **kwargs):
        names.append(name)
        return Mock(name=name)

    monkeypatch.setattr(op, "program", program)
    monkeypatch.setattr(op, "sharded_jax_op", register)
    return programs, names


def test_float32_top_k_weights_get_their_own_op(monkeypatch, recorded_build):
    """Under TPU_MOE_TOPK_WEIGHTS_FLOAT32 the program keeps its routing
    weights in float32, which is another program: _build_op builds it with
    float32 weights and registers it under its own name and its own key, so
    the bf16 op is never reused for it nor it for the bf16 op; each is built
    once."""
    programs, names = recorded_build
    _set_env(monkeypatch, "TPU_MOE_TOPK_WEIGHTS_FLOAT32", False)
    bf16 = op._build_op(TOPK)
    _set_env(monkeypatch, "TPU_MOE_TOPK_WEIGHTS_FLOAT32", True)
    f32 = op._build_op(TOPK)
    assert f32 is not bf16
    assert names == [
        f"pallas::moe_lowtok_fused_k{TOPK}",
        f"pallas::moe_lowtok_fused_k{TOPK}_wf32",
    ]
    assert programs == [
        (TOPK, 448, "bfloat16", False, False),
        (TOPK, 448, "float32", False, False),
    ]
    assert op._build_op(TOPK) is f32
    _set_env(monkeypatch, "TPU_MOE_TOPK_WEIGHTS_FLOAT32", False)
    assert op._build_op(TOPK) is bf16
    assert len(names) == 2
    statics = op._STATICS
    assert {(TOPK, False, statics): bf16, (TOPK, True, statics): f32} == op._OPS


def test_the_op_registers_under_a_free_name(monkeypatch, recorded_build):
    """The op registers under the name the scores ops' free_op_name gives:
    an op built under other statics than an earlier op of its name takes a
    free suffix, instead of replacing that op's program under the taken
    name."""
    _, names = recorded_build
    monkeypatch.setattr(op.moe_lowtok_scores, "free_op_name", lambda name: name + "_1")
    _set_env(monkeypatch, "TPU_MOE_TOPK_WEIGHTS_FLOAT32", False)
    op._build_op(TOPK)
    assert names == [f"pallas::moe_lowtok_fused_k{TOPK}_1"]


@pytest.mark.parametrize("stream,tuned", [(True, False), (False, True), (True, True)])
def test_the_gmm_schedule_gets_its_own_op(monkeypatch, recorded_build, stream, tuned):
    """Above the cap the program runs the served path's grouped matmuls with
    the schedule in the statics read when the op was armed, so statics with
    another schedule build another op, under its own name and key, with that
    schedule."""
    programs, names = recorded_build
    _set_env(monkeypatch, "TPU_MOE_TOPK_WEIGHTS_FLOAT32", False)
    default = op._build_op(TOPK)
    fused_moe_gmm.set_gmm_fp8_moe_schedule(rhs_stream=stream, tuned_fp8_moe=tuned)
    # Not until the op reads its statics again: the schedule is set before
    # the weights load, where prebuild reads them.
    assert op._build_op(TOPK) is default
    monkeypatch.setattr(op, "_STATICS", op.moe_lowtok_scores.op_statics())
    scheduled = op._build_op(TOPK)
    assert scheduled is not default and op._build_op(TOPK) is scheduled
    assert names == [
        f"pallas::moe_lowtok_fused_k{TOPK}",
        f"pallas::moe_lowtok_fused_k{TOPK}_gmm{int(stream)}{int(tuned)}",
    ]
    assert programs == [
        (TOPK, 448, "bfloat16", False, False),
        (TOPK, 448, "bfloat16", stream, tuned),
    ]


@pytest.mark.parametrize("stream,tuned", [(False, False), (True, True), (False, True)])
def test_the_program_runs_the_served_path_with_its_gmm_schedule(
    monkeypatch, stream, tuned
):
    """Above its cap the program's served path hands moe_scores_fn the scores
    op's statics program() was given, its grouped matmul schedule among them
    (a one-core mesh, cap 0)."""
    calls = []

    def scores_fn(x, *args, **kwargs):
        calls.append(kwargs)
        return x

    monkeypatch.setattr(op.moe_lowtok_scores, "moe_scores_fn", scores_fn)
    mesh = Mesh(
        np.asarray(jax.devices()[:1]).reshape(1, 1),
        axis_names=(DP_AXIS_NAME, TP_AXIS_NAME),
    )
    fn = op.program(
        mesh,
        TOPK,
        0,
        topk_weights_dtype=jnp.dtype(jnp.bfloat16),
        statics=op.moe_lowtok_scores.op_statics()._replace(
            gmm_rhs_stream=stream, gmm_tuned_fp8_moe=tuned
        ),
    )
    rows, hidden, experts = 4, 128, 8
    jax.eval_shape(
        fn,
        jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, experts), jnp.bfloat16),
        jax.ShapeDtypeStruct((experts, hidden, 2 * hidden), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((experts, hidden, hidden), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((experts, 1, 1, 2 * hidden), jnp.float32),
        jax.ShapeDtypeStruct((experts, 1, 1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((1, 1), jnp.int32),
    )
    assert [(c["gmm_rhs_stream"], c["gmm_tuned_fp8_moe"]) for c in calls] == [
        (stream, tuned)
    ]


@pytest.mark.parametrize("fits", [True, False], ids=["fits", "past_vmem"])
def test_the_program_runs_the_kernel_only_where_its_vmem_plan_fits(monkeypatch, fits):
    """Under its cap the program runs the fused kernel only when the kernel's
    VMEM plan fits the chip at the step's sizes; otherwise the served path
    (a one-core mesh, cap 448)."""
    asked, kernel_calls, scores_calls = [], [], []

    def fits_vmem(*args):
        asked.append(args)
        return fits

    def kernel(x, *args, **kwargs):
        kernel_calls.append(kwargs["dp"])
        return x

    def scores_fn(x, *args, **kwargs):
        scores_calls.append(x.shape)
        return x

    monkeypatch.setattr(op.fused_collectives, "fits_vmem", fits_vmem)
    monkeypatch.setattr(op.fused_collectives, "moe_lowtok_fused", kernel)
    monkeypatch.setattr(op.moe_lowtok_scores, "moe_scores_fn", scores_fn)
    mesh = Mesh(
        np.asarray(jax.devices()[:1]).reshape(1, 1),
        axis_names=(DP_AXIS_NAME, TP_AXIS_NAME),
    )
    fn = op.program(
        mesh,
        TOPK,
        448,
        topk_weights_dtype=jnp.dtype(jnp.bfloat16),
        statics=op.moe_lowtok_scores.op_statics(),
    )
    rows, hidden, inter, experts = 4, 256, 512, 8
    jax.eval_shape(
        fn,
        jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, experts), jnp.bfloat16),
        jax.ShapeDtypeStruct((experts, hidden, 2 * inter), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((experts, inter, hidden), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((experts, 1, 1, 2 * inter), jnp.float32),
        jax.ShapeDtypeStruct((experts, 1, 1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((1, 1), jnp.int32),
    )
    assert asked == [(rows, hidden, inter, experts, experts, jnp.bfloat16, 1)]
    assert (kernel_calls, scores_calls) == (
        ([1], []) if fits else ([], [(rows, hidden)])
    )


@pytest.mark.parametrize(
    "rows, path", [(4, "kernel"), (5, "grouped")], ids=["under_the_cap", "above_it"]
)
def test_a_step_past_the_vmem_plan_runs_the_scores_entrys_own_path(
    monkeypatch, rows, path
):
    """A step whose VMEM plan does not fit runs XLA's collectives around the
    scores entry's path on the gathered rows, so under the cap it still takes
    the few-token kernel, unfused, and above the cap the grouped matmul (a
    one-core mesh, the op's cap and the scores entry's both 4)."""
    ran = []

    def path_of(name):
        def run(x, *args, **kwargs):
            ran.append((name, x.shape[0]))
            return x

        return run

    monkeypatch.setattr(op.fused_collectives, "fits_vmem", lambda *args: False)
    monkeypatch.setattr(
        op.fused_collectives, "moe_lowtok_fused", Mock(side_effect=AssertionError)
    )
    monkeypatch.setattr(op.moe_lowtok_scores, "moe_lowtok", path_of("kernel"))
    monkeypatch.setattr(op.moe_lowtok_scores, "fused_moe_func", path_of("grouped"))
    mesh = Mesh(
        np.asarray(jax.devices()[:1]).reshape(1, 1),
        axis_names=(DP_AXIS_NAME, TP_AXIS_NAME),
    )
    statics = op.moe_lowtok_scores.op_statics()._replace(max_tokens=4, router="sort")
    fn = op.program(
        mesh, TOPK, 4, topk_weights_dtype=jnp.dtype(jnp.bfloat16), statics=statics
    )
    hidden, inter, experts = 256, 512, 8
    jax.eval_shape(
        fn,
        jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, 2 * experts), jnp.bfloat16),
        jax.ShapeDtypeStruct((experts, hidden, 2 * inter), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((experts, inter, hidden), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((experts, 1, 1, 2 * inter), jnp.float32),
        jax.ShapeDtypeStruct((experts, 1, 1, hidden), jnp.float32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((1, 1), jnp.int32),
    )
    assert ran == [(path, rows)]


def test_serves_a_replicated_step_of_a_layer_with_its_op(monkeypatch, replicated):
    monkeypatch.setattr(op, "_ARMED", True)
    assert op.serves(_layer(object()), is_sequence_parallel=True) is True


@pytest.mark.parametrize(
    "armed,fused_op,sp,active",
    [
        (False, object(), True, False),
        (True, None, True, False),
        (True, object(), False, False),
        (True, object(), True, True),
    ],
    ids=["unarmed", "no_op_on_the_layer", "not_sp_layer", "sliced_step"],
)
def test_does_not_serve(monkeypatch, armed, fused_op, sp, active):
    monkeypatch.setattr(op, "_ARMED", armed)
    monkeypatch.setattr(sequence_parallel, "_ACTIVE", active)
    assert op.serves(_layer(fused_op), is_sequence_parallel=sp) is False


def _served_layer(fused_op):
    """A MoE layer with distinct weight, scale and experts_start tensors, and
    the op maybe_prebuild kept on it."""
    return SimpleNamespace(
        _lowtok_fused_op=fused_op,
        moe_config=SimpleNamespace(experts_per_token=TOPK),
        w13_weight=torch.zeros(2, 8, 4),
        w2_weight=torch.zeros(2, 2, 8),
        w13_weight_scale_inv=torch.ones(2, 1, 1, 4),
        w2_weight_scale_inv=torch.ones(2, 1, 1, 8),
        _experts_start=torch.tensor(64, dtype=torch.int32),
    )


@pytest.fixture
def recorded_op(monkeypatch):
    """The op on the layer, one that returns its operands; fused EP v3's rank
    buffer; and _build_op replaced by one that fails the test: apply() builds
    nothing."""
    monkeypatch.setattr(
        op, "_build_op", Mock(name="_build_op", side_effect=AssertionError)
    )
    rank = torch.tensor([[5]], dtype=torch.int32)
    monkeypatch.setattr(fused_moe_ep_v3, "_RANK_BUFFER", rank)
    return (lambda *operands: operands), rank


@pytest.mark.parametrize("skip_padded", [True, False], ids=["skip_padded", "keep"])
def test_apply_masks_padded_rows_and_passes_the_programs_operand_order(
    monkeypatch, recorded_op, skip_padded
):
    """apply() calls the op maybe_prebuild kept on the layer with program()'s
    operands: this engine's rows; the router logits, with each padded row at
    -inf under TPU_MOE_SKIP_PADDED_TOKENS (this engine's own mask, no DP
    gather); w13, w2, their scales; experts_start as [1]; fused EP v3's rank
    buffer, the core's mesh index."""
    _set_env(monkeypatch, "TPU_MOE_SKIP_PADDED_TOKENS", skip_padded)
    fused_op, rank = recorded_op
    layer = _served_layer(fused_op)
    x = torch.randn(4, 8)
    logits = torch.randn(4, 16)
    with token_padding.use_padding_state(
        token_padding.TokenPaddingState.create(8, "cpu")
    ):
        # Rows 0..2 are this step's tokens, row 3 is padding.
        token_padding.mark_padding(3, 4)
        operands = op.apply(layer, x, logits)
    got_x, got_logits, w13, w2, s13, s2, start, got_rank = operands
    assert got_x is x
    assert w13 is layer.w13_weight
    assert w2 is layer.w2_weight
    assert s13 is layer.w13_weight_scale_inv
    assert s2 is layer.w2_weight_scale_inv
    assert start.tolist() == [64]
    assert got_rank is rank
    torch.testing.assert_close(got_logits[:3], logits[:3], rtol=0, atol=0)
    if skip_padded:
        assert torch.isneginf(got_logits[3]).all()
    else:
        torch.testing.assert_close(got_logits[3], logits[3], rtol=0, atol=0)


# The FP8 MoE method's fused EP v3 entry, on a step the fused v3 kernel does
# not take (use_fused_kernel=False).


@pytest.fixture
def v3_method(monkeypatch):
    ep = Mock(name="ep_group")
    ep.dispatch_router_logits.return_value = (
        torch.zeros(4, 8, dtype=torch.bfloat16),
        torch.zeros(4, 16, dtype=torch.bfloat16),
    )
    ep.combine.return_value = torch.full((4, 8), 7.0, dtype=torch.bfloat16)
    monkeypatch.setattr(ps, "get_ep_group", lambda: ep)
    monkeypatch.setattr(small_all_reduce_op, "_RANK", None)
    method = MagicMock(spec=fp8.VllmFp8MoEMethodTPU)
    method._moe_lowtok_scores_op = object()
    method.apply_monolithic_external_dispatch.return_value = torch.zeros(4, 8)
    layer = SimpleNamespace(moe_config=SimpleNamespace(is_sequence_parallel=True))

    def call(x, logits):
        return fp8.VllmFp8MoEMethodTPU._apply_owning_dispatch_v3(
            method, layer, x, logits, use_fused_kernel=False
        )

    return call, ep, method, layer


def test_v3_entry_hands_a_served_step_to_the_fused_op(monkeypatch, v3_method):
    call, ep, method, layer = v3_method
    fused = torch.full((4, 8), 3.0, dtype=torch.bfloat16)
    serves = Mock(return_value=True)
    apply = Mock(return_value=fused)
    monkeypatch.setattr(op, "serves", serves)
    monkeypatch.setattr(op, "apply", apply)
    x = torch.randn(4, 8, dtype=torch.bfloat16)
    logits = torch.randn(4, 16, dtype=torch.bfloat16)
    out = call(x, logits)
    torch.testing.assert_close(out, fused, rtol=0, atol=0)
    serves.assert_called_once_with(layer, True)
    apply.assert_called_once_with(layer, x, logits)
    ep.dispatch_router_logits.assert_not_called()
    ep.combine.assert_not_called()


def test_v3_entry_keeps_vllms_dispatch_otherwise(monkeypatch, v3_method):
    call, ep, method, _ = v3_method
    monkeypatch.setattr(op, "serves", Mock(return_value=False))
    apply = Mock()
    monkeypatch.setattr(op, "apply", apply)
    out = call(
        torch.randn(4, 8, dtype=torch.bfloat16),
        torch.randn(4, 16, dtype=torch.bfloat16),
    )
    torch.testing.assert_close(out, ep.combine.return_value, rtol=0, atol=0)
    apply.assert_not_called()
    ep.dispatch_router_logits.assert_called_once()
    method.apply_monolithic_external_dispatch.assert_called_once()


def _moe_layer(
    use_ep=True,
    topk=TOPK,
    copies=False,
    *,
    experts=64,
    hidden=4096,
    inter=1024,
    global_experts=512,
):
    """A MoE layer as the scores entry's prebuild and the FP8 method leave it
    (the Qwen3.5-397B EP8 sizes by default; only the weights' shapes are
    read)."""
    return SimpleNamespace(
        _lowtok_has_copies=copies,
        _lowtok_fused_op=None,
        w13_weight=SimpleNamespace(shape=(experts, hidden, 2 * inter)),
        w2_weight=SimpleNamespace(shape=(experts, inter, hidden)),
        global_num_experts=global_experts,
        moe_config=SimpleNamespace(
            experts_per_token=topk,
            moe_parallel_config=SimpleNamespace(use_ep=use_ep),
        ),
    )


@pytest.fixture
def prebuild(monkeypatch):
    """prebuild recorded; it arms the op as it would on DP4 x TP2."""

    def arm():
        monkeypatch.setattr(op, "_ARMED", True)
        monkeypatch.setattr(op, "_DP", 4)
        monkeypatch.setattr(op, "_TP", 2)

    record = Mock(name="prebuild", side_effect=arm)
    monkeypatch.setattr(op, "prebuild", record)
    return record


def test_maybe_prebuild_arms_for_a_scores_layer_under_ep(fresh, prebuild):
    """A layer the scores entry serves without copy slots under EP (offered
    by the FP8 method when its decision is fused EP v3): the steps v3's
    kernel leaves reach the op, so it is armed, and the op is built and kept
    on the layer."""
    layer = _moe_layer()
    op.maybe_prebuild(layer, object())
    prebuild.assert_called_once_with()
    fresh.assert_called_once_with(TOPK)
    assert layer._lowtok_fused_op is fresh.return_value


def test_maybe_prebuild_builds_each_top_k_while_armed(fresh, prebuild):
    """A later layer with another top-k (a drafter's) gets its op at load,
    not inside the traced forward."""
    op.maybe_prebuild(_moe_layer(), object())
    op.maybe_prebuild(_moe_layer(), object())
    op.maybe_prebuild(_moe_layer(topk=8), object())
    assert [c.args for c in fresh.call_args_list] == [(TOPK,), (TOPK,), (8,)]


def test_maybe_prebuild_builds_nothing_on_an_unarmed_layout(monkeypatch, fresh):
    prebuild = Mock(name="prebuild")
    monkeypatch.setattr(op, "prebuild", prebuild)
    layer = _moe_layer()
    op.maybe_prebuild(layer, object())
    prebuild.assert_called_once_with()
    fresh.assert_not_called()
    assert layer._lowtok_fused_op is None


@pytest.mark.parametrize(
    "sizes,reason",
    [
        (dict(hidden=384), "hidden 384"),
        (dict(inter=640), "intermediate width 640"),
        (dict(experts=96, global_experts=768), "do not divide 128"),
        (dict(global_experts=520), "router logits over 520"),
    ],
    ids=["hidden", "intermediate", "experts_cross_a_lane_block", "logits"],
)
def test_maybe_prebuild_keeps_the_op_off_a_layer_the_kernel_cannot_run(
    monkeypatch, fresh, prebuild, sizes, reason
):
    """Armed, a layer whose sizes the fused kernel refuses
    (fused_collectives.unsupported_reason, the kernel's own checks) gets no
    op, so its steps keep the XLA collectives instead of raising in the
    trace; that is logged once with the kernel's reason."""
    logger = Mock(name="logger")
    monkeypatch.setattr(op, "logger", logger)
    layer = _moe_layer(**sizes)
    op.maybe_prebuild(layer, object())
    prebuild.assert_called_once_with()
    fresh.assert_not_called()
    assert layer._lowtok_fused_op is None
    logger.warning_once.assert_called_once()
    assert reason in logger.warning_once.call_args.args[1]


@pytest.mark.parametrize(
    "layer,scores_op",
    [
        (_moe_layer(copies=True), object()),
        (_moe_layer(), None),
        (_moe_layer(use_ep=False), object()),
    ],
    ids=["copy_slots", "no_scores_entry", "no_expert_parallelism"],
)
def test_maybe_prebuild_leaves_layers_whose_steps_never_reach_the_op(
    fresh, prebuild, layer, scores_op
):
    """No groups collective, rank buffer, op or log line where ``serves``
    declines every step: copy slots, no scores entry, or no expert
    parallelism."""
    op.maybe_prebuild(layer, scores_op)
    prebuild.assert_not_called()
    fresh.assert_not_called()


def _fp8_moe_layer(monkeypatch, calls, v3_arms_the_layer=True):
    """An FP8 MoE layer and its method, with the weight processing's
    prebuilds recorded in ``calls`` in order; fused EP v3's op is built and
    its prebuild arms the layer or refuses it."""
    experts, hidden, inter = 1, 512, 256
    layer = torch.nn.Module()
    layer.activation = "silu"
    layer.renormalize = True
    layer.moe_config = SimpleNamespace(
        experts_per_token=TOPK, moe_parallel_config=SimpleNamespace(use_ep=False)
    )
    for name, shape in (
        ("w13_weight", (experts, hidden, 2 * inter)),
        ("w2_weight", (experts, inter, hidden)),
    ):
        weight = torch.empty(*shape, dtype=torch.float8_e4m3fn)
        layer.register_parameter(name, torch.nn.Parameter(weight, requires_grad=False))
    method = object.__new__(fp8.VllmFp8MoEMethodTPU)
    method.moe = SimpleNamespace(has_bias=False, is_act_and_mul=True)
    method.quant_config = SimpleNamespace(is_checkpoint_fp8_serialized=True)
    method.weight_block_size = None
    method.weight_scale_name = "weight_scale"

    def converted(layer, **_kwargs):
        return (
            layer.w13_weight,
            torch.ones(experts, 1, 1, 2 * inter),
            layer.w2_weight,
            torch.ones(experts, 1, 1, hidden),
            "float8_e4m3fn",
            None,
        )

    def v3_prebuild(layer, **_kwargs):
        calls.append("fused EP v3 prebuild")
        layer._tpu_fused_ep_eligible = v3_arms_the_layer

    scores_op = object()
    monkeypatch.setattr(fp8, "RoutedExperts", torch.nn.Module)
    monkeypatch.setattr(fp8, "_process_fp8_moe_weights", converted)
    monkeypatch.setattr(
        fp8.moe_routing, "register_experts_start_buffer", lambda *a, **kw: None
    )
    monkeypatch.setattr(fp8.moe_lowtok_scores, "prebuild", lambda *a: scores_op)
    monkeypatch.setattr(fp8, "prebuild_fused_moe_kernel", lambda **kw: None)
    monkeypatch.setattr(fused_moe_ep_v3, "prebuild_fused_moe_ep", v3_prebuild)
    monkeypatch.setattr(fused_moe_ep_v3, "_OP", object())
    monkeypatch.setattr(
        fused_moe_ep,
        "prebuild_fused_moe_ep",
        lambda *a, **kw: calls.append("fused EP v2 prebuild"),
    )
    monkeypatch.setattr(
        op,
        "maybe_prebuild",
        lambda layer, scores_op: calls.append(("fused op", layer, scores_op)),
    )
    return method, layer, scores_op


def test_fp8_moe_weight_processing_offers_a_v3_layer_to_the_op(monkeypatch):
    """Under fused EP v3, VllmFp8MoEMethodTPU.process_weights_after_loading
    offers the layer and its scores entry to maybe_prebuild after v3's
    prebuild, when the layer's one MoE decision
    (served_before_fused_decode) is fused EP v3."""
    _set_env(monkeypatch, "MOE_FUSED_EP_KERNEL_IMPL", "v3")
    _set_env(monkeypatch, "USE_MOE_FUSED_EP_KERNEL", True)
    calls = []
    method, layer, scores_op = _fp8_moe_layer(monkeypatch, calls)
    method.process_weights_after_loading(layer)
    assert calls == ["fused EP v3 prebuild", ("fused op", layer, scores_op)]
    assert method._moe_lowtok_scores_op is scores_op
    # Set before the offer; maybe_prebuild (recorded here) would replace it.
    assert layer._lowtok_fused_op is None
    assert method._tpu_fused_ep_eligible is True


def test_fp8_moe_weight_processing_without_v3_never_offers_the_layer(monkeypatch):
    """Without fused EP v3 the op has no caller, so the layer is not offered."""
    _set_env(monkeypatch, "MOE_FUSED_EP_KERNEL_IMPL", None)
    _set_env(monkeypatch, "USE_MOE_FUSED_EP_KERNEL", False)
    calls = []
    method, layer, _ = _fp8_moe_layer(monkeypatch, calls)
    method.process_weights_after_loading(layer)
    assert calls == ["fused EP v2 prebuild"]


def test_fp8_moe_weight_processing_keeps_a_layer_v3_refused_from_the_op(monkeypatch):
    """A layer v3's prebuild refuses takes another path (its decision is the
    scores entry), so it is not offered."""
    _set_env(monkeypatch, "MOE_FUSED_EP_KERNEL_IMPL", "v3")
    _set_env(monkeypatch, "USE_MOE_FUSED_EP_KERNEL", True)
    calls = []
    method, layer, _ = _fp8_moe_layer(monkeypatch, calls, v3_arms_the_layer=False)
    method.process_weights_after_loading(layer)
    assert calls == ["fused EP v3 prebuild"]
    assert method._tpu_fused_ep_eligible is False
    assert layer._lowtok_fused_op is None
