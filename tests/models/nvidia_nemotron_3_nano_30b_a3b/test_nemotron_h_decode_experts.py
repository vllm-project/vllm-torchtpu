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
"""NemotronH's decode copy of the routed experts (adapter/decode_experts.py).

The load-time exchange is an all-to-all over the 8-rank EP mesh; here a numpy
stand-in moves the blocks the way `lax.all_to_all` does, and the real reorder
and splits run on it. The TPU test runs the copy's routed path on one device
for every slice and checks the partials add up to the EP layer's output.
"""

import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.layers.core.fused_moe_gmm import fused_moe_func
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import (
    all_reduce,
    decode_experts,
    moe,
)
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.kernels import (
    ragged_gather_reduce_v2 as rgr_v2,
)
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.kernels import (
    tp_decode_moe as tp_decode_moe_kernel,
)

WORLD = 8
STATIC = {
    "topk": 6,
    "activation": "relu2_no_mul",
    "use_sparse_core": True,
    "onehot_moe_permute_threshold": 511,
    "topk_weights_float32": False,
    "decode_in_layer_op": False,
}
# EP rank at each mesh index on a tpu7x host (ep_mesh.ep_rank_order).
TPU7X_ORDER = (0, 1, 4, 5, 6, 7, 2, 3)


def _exchange(sent: list[torch.Tensor], order: tuple[int, ...]) -> list[torch.Tensor]:
    """`sent[i]` is what mesh index i passes in; `lax.all_to_all` hands mesh
    index j block j of every sender, stacked by sender, then the op reorders
    them and concatenates them on the expert dim."""
    blocks = decode_experts.by_ep_rank(order)
    received = [torch.stack([sent[p][j] for p in range(WORLD)]) for j in range(WORLD)]
    return [r[blocks].flatten(0, 1) for r in received]


def test_slice_width_covers_the_intermediate_dim():
    assert decode_experts.slice_width(1856, 8) == 240
    assert decode_experts.slice_width(1024, 8) == 128
    assert decode_experts.slice_width(100, 8) == 16
    assert decode_experts.up_width(1856, 8) == 256
    assert decode_experts.up_width(100, 8) == 128


def test_by_ep_rank_inverts_the_mesh_order():
    blocks = decode_experts.by_ep_rank(TPU7X_ORDER)
    assert [TPU7X_ORDER[p] for p in blocks] == list(range(WORLD))


@pytest.mark.parametrize("order", [tuple(range(WORLD)), TPU7X_ORDER])
def test_every_rank_gets_its_slice_of_every_expert(order):
    torch.manual_seed(0)
    experts, hidden, inter, padded = 32, 16, 1000, 1024
    e_local = experts // WORLD
    up = torch.randn(experts, hidden, inter)
    down = torch.randn(experts, inter, hidden)
    pad_up = torch.nn.functional.pad(up, (0, padded - inter))
    pad_down = torch.nn.functional.pad(down, (0, 0, 0, padded - inter))
    # Mesh index i holds EP rank order[i]'s experts.
    local = [slice(order[i] * e_local, (order[i] + 1) * e_local) for i in range(WORLD)]
    got_up = _exchange(
        [decode_experts.split_up(pad_up[s], inter, WORLD) for s in local], order
    )
    got_down = _exchange(
        [decode_experts.split_down(pad_down[s], inter, WORLD) for s in local], order
    )

    w = decode_experts.slice_width(inter, WORLD)
    wu = decode_experts.up_width(inter, WORLD)
    full_up = torch.nn.functional.pad(up, (0, WORLD * w - inter))
    full_down = torch.nn.functional.pad(down, (0, 0, 0, WORLD * w - inter))
    for i in range(WORLD):
        cols = slice(i * w, (i + 1) * w)
        assert torch.equal(got_up[i][..., :w], full_up[..., cols])
        assert not got_up[i][..., w:].any() and got_up[i].shape[-1] == wu
        assert torch.equal(got_down[i], full_down[:, cols])


def test_the_slices_partials_sum_to_the_expert():
    """relu2 is elementwise over the intermediate dim, so the down
    projections of the slices add up to the whole expert's."""
    torch.manual_seed(1)
    hidden, inter = 16, 1000
    x = torch.randn(3, hidden, dtype=torch.float64)
    up = torch.randn(1, hidden, inter, dtype=torch.float64)
    down = torch.randn(1, inter, hidden, dtype=torch.float64)
    ups = decode_experts.split_up(up, inter, WORLD)[:, 0]
    downs = decode_experts.split_down(down, inter, WORLD)[:, 0]

    w = decode_experts.slice_width(inter, WORLD)
    partial = sum(torch.relu(x @ u[:, :w]).square() @ d for u, d in zip(ups, downs))
    torch.testing.assert_close(partial, torch.relu(x @ up[0]).square() @ down[0])


def _layer(**overrides):
    par = SimpleNamespace(use_ep=True, dp_size=1, pcp_size=1, enable_eplb=False)
    cfg = SimpleNamespace(moe_parallel_config=par, is_sequence_parallel=False)
    layer = SimpleNamespace(
        moe_config=cfg,
        global_num_experts=128,
        w13_weight=torch.zeros(1, dtype=torch.bfloat16),
        w13_bias=None,
    )
    for key, value in overrides.items():
        target = par if hasattr(par, key) else layer
        setattr(target, key, value)
    return layer


@pytest.fixture
def tp8(monkeypatch):
    from vllm import config
    from vllm.distributed import parallel_state

    from vllm_torchtpu.layers.adapter import pipelined_fused_moe

    group = SimpleNamespace(world_size=WORLD, ranks=list(range(WORLD)))
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)
    monkeypatch.setattr(decode_experts, "get_ep_group", lambda: group)
    monkeypatch.setattr(
        pipelined_fused_moe, "enable_pipelined_collective_and_compute", lambda: False
    )
    monkeypatch.setattr(decode_experts.envs, "NEMOTRON_H_DECODE_TP_EXPERTS", True)
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: None)
    return group


def test_ep_equal_to_tp_is_eligible(tp8):
    assert decode_experts.eligible(_layer(), WORLD) is None


Hot = decode_experts.Hot


@pytest.mark.parametrize(
    ("layer", "env", "hot"),
    [
        (15, None, Hot(slots=(88, 26, 81))),
        (1, None, Hot()),
        (1, 2, Hot(pick=2)),
        (15, 0, Hot(pick=0)),
    ],
)
def test_the_hot_experts_come_from_the_table_unless_the_env_sets_them(
    monkeypatch, layer, env, hot
):
    monkeypatch.setattr(decode_experts.envs, "NEMOTRON_H_TP_HOT_EXPERTS", env)
    experts = SimpleNamespace(
        layer_name=f"model.layers.{layer}.mixer.experts", global_num_experts=128
    )
    assert decode_experts.hot_experts_for(experts) == hot


def test_the_table_experts_take_the_slots_the_placement_gave_them(monkeypatch):
    from vllm_torchtpu.layers.adapter import expert_placement

    monkeypatch.setattr(decode_experts.envs, "NEMOTRON_H_TP_HOT_EXPERTS", None)
    experts = SimpleNamespace(
        layer_name="model.layers.15.mixer.experts", global_num_experts=128
    )
    # Slot s holds expert 127 - s.
    setattr(experts, expert_placement.EXPERT_ORDER_ATTR, tuple(range(127, -1, -1)))
    assert decode_experts.hot_experts_for(experts) == Hot(slots=(39, 101, 46))


def test_table_experts_past_the_layers_experts_are_refused(monkeypatch):
    monkeypatch.setattr(decode_experts.envs, "NEMOTRON_H_TP_HOT_EXPERTS", None)
    experts = SimpleNamespace(
        layer_name="model.layers.15.mixer.experts", global_num_experts=64
    )
    with pytest.raises(ValueError, match="which has 64"):
        decode_experts.hot_experts_for(experts)


def test_more_hot_experts_than_the_layer_has_are_refused(monkeypatch):
    monkeypatch.setattr(decode_experts.envs, "NEMOTRON_H_TP_HOT_EXPERTS", 129)
    experts = SimpleNamespace(
        layer_name="model.layers.15.mixer.experts", global_num_experts=128
    )
    with pytest.raises(ValueError, match="NEMOTRON_H_TP_HOT_EXPERTS=129"):
        decode_experts.hot_experts_for(experts)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"use_ep": False}, "expert parallelism is off"),
        ({"dp_size": 2}, "data, context or sequence parallelism"),
        ({"enable_eplb": True}, "EPLB"),
        ({"global_num_experts": 132}, "do not divide evenly"),
        ({"w13_bias": torch.zeros(1)}, "biases"),
        ({"w13_weight": torch.zeros(1, dtype=torch.float8_e4m3fn)}, "not bf16"),
    ],
)
def test_other_layers_decline(tp8, overrides, reason):
    assert reason in decode_experts.eligible(_layer(**overrides), WORLD)


def test_the_env_turns_it_off(tp8, monkeypatch):
    monkeypatch.setattr(decode_experts.envs, "NEMOTRON_H_DECODE_TP_EXPERTS", False)
    assert "NEMOTRON_H_DECODE_TP_EXPERTS" in decode_experts.eligible(_layer(), WORLD)


def test_a_weight_sync_declines(tp8, monkeypatch):
    from vllm import config

    monkeypatch.setattr(
        config,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(weight_transfer_config=object()),
    )
    assert "weight transfer" in decode_experts.eligible(_layer(), WORLD)


def test_an_ep_group_other_than_tp_declines(tp8, monkeypatch):
    monkeypatch.setattr(
        decode_experts,
        "get_ep_group",
        lambda: SimpleNamespace(world_size=4, ranks=[0, 1, 2, 3]),
    )
    assert "not the TP group" in decode_experts.eligible(_layer(), 4)


@pytest.mark.parametrize(("rows", "takes_copy"), [(16, True), (64, True), (128, False)])
def test_the_row_count_picks_the_weights(monkeypatch, rows, takes_copy):
    calls = []

    def ep(hidden, w1, w2, *args, **kwargs):
        calls.append(("ep", w1, w2, args[6], kwargs))
        return hidden

    def tp(hidden, w1, w2, weights, ids):
        calls.append(("tp", w1, w2))
        return hidden

    monkeypatch.setattr(decode_experts, "fused_moe_func", ep)
    monkeypatch.setattr(decode_experts, "tp_decode_moe", tp)
    monkeypatch.setattr(
        decode_experts,
        "can_use_tp_decode_moe",
        lambda x, *args: x.shape[0] in tp_decode_moe_kernel.ROW_BUCKETS,
    )
    ep_w1, ep_w2, tp_w1, tp_w2 = (jnp.full((1,), v) for v in range(4))
    start = jnp.array(48, jnp.int32)

    decode_experts._moe(
        jnp.zeros((rows, 4)),
        ep_w1,
        ep_w2,
        tp_w1,
        tp_w2,
        None,
        None,
        start,
        **STATIC,
    )

    if takes_copy:
        assert calls == [("tp", tp_w1, tp_w2)]
    else:
        kind, w1, w2, experts_start, kwargs = calls[0]
        ep_static = {k: v for k, v in STATIC.items() if k != "decode_in_layer_op"}
        assert kind == "ep" and kwargs == {"use_ep": True, **ep_static}
        assert w1 is ep_w1 and w2 is ep_w2 and experts_start is start


def test_rows_the_layer_op_computes_are_left_out_of_the_ep_op(monkeypatch):
    calls = []
    monkeypatch.setattr(decode_experts, "tp_decode_moe", lambda *a: calls.append(a))
    monkeypatch.setattr(
        decode_experts, "can_use_tp_decode_moe", lambda x, *args: x.shape[0] == 32
    )

    out = decode_experts._moe(
        jnp.ones((32, 4)),
        *(None,) * 7,
        **{**STATIC, "decode_in_layer_op": True},
    )

    assert calls == [] and not np.asarray(out).any()


def _stub_layer_kernels(monkeypatch, calls, buckets=(16, 32, 64)):
    def can_use(x, *args, **kwargs):
        return x.shape[0] in buckets

    def fused(x, up, down, w, ids, shared_up_t, shared_down, rank, **kwargs):
        n_ranks, width, scale = kwargs["n_ranks"], kwargs["width"], kwargs["scale"]
        calls.append(("fused", n_ranks, width, scale))
        return jnp.zeros((x.shape[0], width), x.dtype)

    def tp(x, *args):
        calls.append(("tp",))
        return jnp.ones_like(x)

    def reduce_rows(x, rank, **kwargs):
        calls.append(("reduce", kwargs))
        return x

    monkeypatch.setattr(decode_experts, "can_use_tp_decode_moe", can_use)
    monkeypatch.setattr(decode_experts, "can_use_tp_decode_moe_all_reduce", can_use)
    monkeypatch.setattr(decode_experts, "tp_decode_moe_all_reduce", fused)
    monkeypatch.setattr(decode_experts, "tp_decode_moe", tp)
    monkeypatch.setattr(all_reduce, "reduce_rows", reduce_rows)
    monkeypatch.setattr(
        decode_experts,
        "shared_expert",
        lambda x, up, down: jnp.full(x.shape, 0.5, x.dtype),
    )


@pytest.mark.parametrize(
    ("rows", "path"), [(16, "fused"), (32, "fused"), (64, "tp"), (128, "ep")]
)
def test_the_layer_body_runs_the_all_reduce_in_the_kernel_at_decode_rows(
    monkeypatch, rows, path
):
    """Steps whose all-reduce is the two-shot kernel (16 and 32 rows at
    max_num_seqs 32) run the fused kernel; other steps combine the routed
    partial (the copy's at 64 rows, the EP op's above) with the shared one
    (stubbed to 0.5) as the runner does, then all-reduce."""
    calls = []
    _stub_layer_kernels(monkeypatch, calls)
    hidden = 2688
    x = jnp.zeros((rows, hidden), jnp.bfloat16)
    shared_up = jnp.zeros((hidden, 464), jnp.bfloat16)
    routed = jnp.full((rows, hidden), 2.0, jnp.bfloat16)

    out = decode_experts._layer_body(
        x, None, None, None, None, shared_up, shared_up.T, routed, None,
        axis="ep", n=WORLD, max_rows=32, tile=16, scale=2.5,
    )  # fmt: skip

    assert out.shape == (rows, hidden)
    kernels = [c[0] for c in calls if c[0] != "reduce"]
    if path == "fused":
        assert calls == [("fused", WORLD, 3072, 2.5)]
        return
    assert kernels == (["tp"] if path == "tp" else [])
    routed_value = 1.0 if path == "tp" else 2.0
    np.testing.assert_array_equal(np.asarray(out, np.float32), 0.5 + 2.5 * routed_value)
    assert calls[-1] == (
        "reduce",
        {"axis": "ep", "n": WORLD, "hidden": hidden, "max_rows": 32, "tile": 16},
    )


def _skewed_ids(rows, experts=16, topk=3, hot=(5, 9)):
    """Routing where `hot[0]` takes 3/4 of the tokens and `hot[1]` half."""
    rng = np.random.default_rng(0)
    ids = np.stack([rng.choice(experts, topk, replace=False) for _ in range(rows)])
    for t in range(rows):
        if t % 4 and hot[0] not in ids[t, 1:]:
            ids[t, 0] = hot[0]
        if t % 2 and hot[1] not in ids[t, [0, 2]]:
            ids[t, 1] = hot[1]
    return jnp.asarray(ids, jnp.int32)


def test_hot_experts_are_the_most_picked():
    ids = decode_experts.hot_experts_of(_skewed_ids(64), 16, 2)
    assert list(np.asarray(ids)) == [5, 9]


def test_on_tied_counts_the_ep_op_drops_the_experts_the_copy_runs():
    # Round robin: every expert takes 12 picks, so top_k breaks the tie.
    flat = jnp.asarray(np.arange(64 * 3).reshape(64, 3) % 16, jnp.int32)
    hot = decode_experts.hot_ids(Hot(pick=3), flat, 16)
    ids = np.asarray(decode_experts.hot_experts_of(flat, 16, 3))
    dropped = np.asarray(decode_experts.drop_experts(flat, hot, 16)) == 16
    np.testing.assert_array_equal(dropped, np.isin(np.asarray(flat), ids))
    assert dropped.sum() == 3 * 12


def test_fixed_and_picked_ids_drop_and_weigh_the_same_pairs():
    ids = _skewed_ids(64)
    weights = jnp.asarray(np.random.default_rng(2).random((64, 3)), jnp.bfloat16)
    picked = decode_experts.hot_ids(Hot(pick=2), ids, 16)
    assert list(np.asarray(picked)) == [5, 9]
    np.testing.assert_array_equal(
        np.asarray(decode_experts.drop_experts(ids, (5, 9), 16)),
        np.asarray(decode_experts.drop_experts(ids, picked, 16)),
    )
    got = np.asarray(decode_experts.hot_weights(weights, ids, (5, 9)))
    want = [np.where(np.asarray(ids) == e, np.asarray(weights, np.float32), 0).sum(1)
            for e in (5, 9)]  # fmt: skip
    np.testing.assert_array_equal(got, np.stack(want, axis=1))
    np.testing.assert_array_equal(
        got, np.asarray(decode_experts.hot_weights(weights, ids, picked))
    )


@pytest.mark.parametrize("hot", [Hot(pick=2), Hot(slots=(9, 5))])
def test_the_ep_op_skips_the_pairs_of_the_hot_experts(monkeypatch, hot):
    seen = {}

    def ep(hidden, w1, w2, *args, **kwargs):
        seen["ids"] = args[5]
        return hidden

    monkeypatch.setattr(decode_experts, "fused_moe_func", ep)
    monkeypatch.setattr(decode_experts, "can_use_tp_decode_moe", lambda *a: False)
    ids = _skewed_ids(128)
    tp_w1 = jnp.zeros((16, 1, 1))

    decode_experts._moe(
        jnp.zeros((128, 4)), None, None, tp_w1, None, None, ids, None,
        **{**STATIC, "decode_in_layer_op": True, "hot": hot},
    )  # fmt: skip

    dropped = np.isin(np.asarray(ids), [5, 9])
    np.testing.assert_array_equal(np.asarray(seen["ids"]) == 16, dropped)
    np.testing.assert_array_equal(
        np.asarray(seen["ids"])[~dropped], np.asarray(ids)[~dropped]
    )


def test_the_ranks_partials_sum_to_the_scaled_hot_experts():
    """Over the 8 ranks' slices of the copy, what `shared_and_hot_experts`
    adds to `shared_expert` sums to scale x routing weight x expert output
    for the given experts' pairs."""
    torch.manual_seed(0)
    rows, hidden, inter, experts, shared, scale = 64, 128, 232, 16, 48, 2.5
    bf16 = torch.bfloat16
    x = (torch.randn(rows, hidden) * 0.5).to(bf16)
    up = (torch.randn(experts, hidden, inter) * 0.1).to(bf16)
    down = (torch.randn(experts, inter, hidden) * 0.1).to(bf16)
    ups = decode_experts.split_up(up, inter, WORLD)
    downs = decode_experts.split_down(down, inter, WORLD)
    shared_up = (torch.randn(WORLD, shared, hidden) * 0.1).to(bf16)
    shared_down = (torch.randn(WORLD, shared, hidden) * 0.1).to(bf16)
    ids = _skewed_ids(rows, experts)
    hot = jnp.asarray([5, 9], jnp.int32)
    taken = [5, 9]
    weights = jnp.asarray(np.random.default_rng(1).random((rows, 3)), jnp.bfloat16)

    def j(t):
        return jnp.asarray(t.float().numpy(), jnp.bfloat16)

    def ranks_sum(fn):
        return sum(np.asarray(fn(i), np.float64) for i in range(WORLD))

    got = ranks_sum(
        lambda i: decode_experts.shared_and_hot_experts(
            j(x),
            j(shared_up[i]),
            j(shared_down[i]),
            j(ups[i][taken]),
            j(downs[i][taken]),
            weights,
            ids,
            hot,
            scale=scale,
        )  # fmt: skip
    ) - ranks_sum(
        lambda i: tp_decode_moe_kernel.shared_expert(
            j(x), j(shared_up[i]), j(shared_down[i])
        )
    )
    xf, upf, downf = (t.double().numpy() for t in (x, up, down))
    want = 0
    for e in (5, 9):
        w = np.where(np.asarray(ids) == e, np.asarray(weights, np.float64), 0).sum(1)
        want = want + scale * w[:, None] * (np.maximum(xf @ upf[e], 0) ** 2 @ downf[e])
    np.testing.assert_allclose(got, want, atol=2e-2 * np.abs(want).max())


@pytest.mark.parametrize("fixed", [False, True])
def test_the_layer_body_adds_the_hot_experts_to_the_shared_expert(monkeypatch, fixed):
    """Steps the copy's decode kernel does not take add the hot experts'
    partial (stubbed to 0.25) in place of the shared expert's (stubbed to
    0.5), then combine and all-reduce as without them; the fixed or picked
    experts' slices come from the copy."""
    calls = []
    _stub_layer_kernels(monkeypatch, calls)

    def hot_fn(x, up_t, down, up, dn, weights, topk_ids, ids, *, scale):
        calls.append(("hot", list(np.asarray(ids)), scale, up, dn))
        return jnp.full(x.shape, 0.25, x.dtype)

    monkeypatch.setattr(decode_experts, "shared_and_hot_experts", hot_fn)
    rows, hidden = 128, 2688
    x = jnp.zeros((rows, hidden), jnp.bfloat16)
    shared_up = jnp.zeros((hidden, 464), jnp.bfloat16)
    routed = jnp.full((rows, hidden), 2.0, jnp.bfloat16)
    copy_up = jnp.arange(16.0).reshape(16, 1, 1)
    copy_down = -copy_up
    hot = Hot(slots=(5, 9)) if fixed else Hot(pick=2)

    out = decode_experts._layer_body(
        x, copy_up, copy_down, None, _skewed_ids(rows), shared_up, shared_up.T,
        routed, None, axis="ep", n=WORLD, max_rows=32, tile=16, scale=2.5,
        hot=hot,
    )  # fmt: skip

    kind, ids, scale, up, dn = calls[0]
    assert (kind, list(map(int, ids)), scale) == ("hot", [5, 9], 2.5)
    np.testing.assert_array_equal(np.asarray(up), np.asarray(copy_up)[[5, 9]])
    np.testing.assert_array_equal(np.asarray(dn), np.asarray(copy_down)[[5, 9]])
    np.testing.assert_array_equal(np.asarray(out, np.float32), 0.25 + 2.5 * 2.0)
    assert calls[-1][0] == "reduce"


@pytest.mark.parametrize("rows", [16, 8192])
def test_the_partial_layer_body_leaves_the_sum_to_the_caller(monkeypatch, rows):
    """`reduce=False` (a bucket whose residual stream is split): this rank's
    bf16(shared + bf16(scale * routed)), with no kernel all-reduce and no
    reduce, at any row count."""
    calls = []
    _stub_layer_kernels(monkeypatch, calls)
    hidden = 2688
    x = jnp.zeros((rows, hidden), jnp.bfloat16)
    shared_up = jnp.zeros((hidden, 464), jnp.bfloat16)
    routed = jnp.full((rows, hidden), 2.0, jnp.bfloat16)

    out = decode_experts._layer_body(
        x, None, None, None, None, shared_up, shared_up.T, routed, None,
        axis="ep", n=WORLD, max_rows=32, tile=16, scale=2.5, reduce=False,
    )  # fmt: skip

    assert not [c for c in calls if c[0] in ("fused", "reduce")]
    routed_value = 1.0 if rows <= 32 else 2.0
    np.testing.assert_array_equal(np.asarray(out, np.float32), 0.5 + 2.5 * routed_value)


def _relu2():
    from vllm.model_executor.layers.activation import ReLUSquaredActivation

    # Not constructed: only its type is read.
    return object.__new__(ReLUSquaredActivation)


def _flipped_linear(n_in, n_out, **attrs):
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedLinearMethod,
    )

    linear = SimpleNamespace(
        weight=torch.zeros((n_in, n_out), dtype=torch.bfloat16),
        bias=None,
        quant_method=object.__new__(VllmUnquantizedLinearMethod),
    )
    setattr(linear, WEIGHT_FLIPPED_ATTR, True)
    for name, value in attrs.items():
        setattr(linear, name, value)
    return linear


def _shared_mlp(hidden=2688, intermediate=464, act=_relu2, **down):
    """What `_shared_expert_refusal` reads of vLLM's NemotronHMLP."""
    return SimpleNamespace(
        up_proj=_flipped_linear(hidden, intermediate),
        down_proj=_flipped_linear(intermediate, hidden, **down),
        act_fn=act(),
    )


class _Runner:
    """What `arm_layer_all_reduce` reads of a VllmMoERunner."""

    def __init__(self, **overrides):
        layer = SimpleNamespace(
            **{
                decode_experts.OP_ATTR: "op",
                decode_experts.HOT_ATTR: Hot(slots=(88, 26, 81)),
            },
            layer_name="model.layers.15.mixer.experts",
            global_num_experts=128,
        )
        setattr(layer, decode_experts._STATICS_ATTR, dict(STATIC_ARGS))
        self.routed_experts = layer
        self.gate = None
        self.shared_experts = SimpleNamespace(_layer=_shared_mlp())
        self.shared_expert_gate = None
        self.routed_input_transform = None
        self.routed_output_transform = None
        self.routed_scaling_factor = 2.5
        self.moe_config = SimpleNamespace(
            hidden_dim=2688, is_sequence_parallel=False, skip_final_all_reduce=False
        )
        for name, value in overrides.items():
            setattr(self, name, value)


STATIC_ARGS = {"topk": 6, "activation": "relu2_no_mul", "topk_weights_float32": False}


def _arm(monkeypatch, runners):
    from vllm_torchtpu.layers.adapter.custom_ops import moe_runner

    built = []
    monkeypatch.setattr(decode_experts.envs, "NEMOTRON_H_TP_HOT_EXPERTS", None)
    monkeypatch.setattr(moe_runner, "VllmMoERunner", _Runner)
    monkeypatch.setattr(
        decode_experts, "_get_op", lambda **kw: built.append(("ep", kw)) or "ep_op"
    )
    monkeypatch.setattr(
        decode_experts,
        "_layer_op",
        lambda *args, reduce=True: (
            built.append(("layer", args, reduce))
            or ("layer_op" if reduce else "partial_op")
        ),
    )
    ar = SimpleNamespace(mesh="mesh", n=WORLD, max_rows=32, tile=16, hidden=2688)
    ar.rank = "rank"
    model = torch.nn.Module()
    model.modules = lambda: iter([model, *runners])
    return decode_experts.arm_layer_all_reduce(model, ar), built


def test_arming_serves_layers_with_the_copy_through_the_layer_forward(monkeypatch):
    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import (
        RUNNER_FORWARD_ATTR,
    )

    runner, plain = _Runner(), _Runner()
    delattr(plain.routed_experts, decode_experts.OP_ATTR)

    armed, built = _arm(monkeypatch, [runner, plain])

    assert armed == 1
    forward = getattr(runner, RUNNER_FORWARD_ATTR)
    assert isinstance(forward, decode_experts.LayerForward)
    assert (forward.layer_op, forward.partial_op, forward.ep_op, forward.rank) == (
        "layer_op",
        "partial_op",
        "ep_op",
        "rank",
    )
    hot = Hot(slots=(88, 26, 81))
    # The partial op is built after every reducing one.
    assert built == [
        ("ep", {**STATIC_ARGS, "decode_in_layer_op": True, "hot": hot}),
        ("layer", ("mesh", WORLD, 32, 16, 2.5, hot), True),
        ("layer", ("mesh", WORLD, 32, 16, 2.5, hot), False),
    ]
    assert not hasattr(plain, RUNNER_FORWARD_ATTR)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"gate": object()}, "holds the gate"),
        ({"shared_experts": None}, "shared expert"),
        ({"shared_expert_gate": object()}, "shared expert"),
        (
            {"shared_experts": SimpleNamespace(_layer=_shared_mlp(act=object))},
            "relu2",
        ),
        (
            {"shared_experts": SimpleNamespace(_layer=_shared_mlp(bias=object()))},
            "unquantized flipped bf16",
        ),
        (
            {
                "shared_experts": SimpleNamespace(
                    _layer=_shared_mlp(quant_method=object())
                )
            },
            "unquantized flipped bf16",
        ),
        (
            {"shared_experts": SimpleNamespace(_layer=_shared_mlp(hidden=2816))},
            "shared expert weights",
        ),
        ({"routed_output_transform": object()}, "transform"),
        (
            {
                "moe_config": SimpleNamespace(
                    hidden_dim=2816,
                    is_sequence_parallel=False,
                    skip_final_all_reduce=False,
                )
            },
            "hidden dim",
        ),
    ],
)
def test_runners_the_layer_forward_does_not_match_stay_stock(
    monkeypatch, overrides, reason
):
    runner = _Runner(**overrides)

    assert reason in decode_experts._layer_forward_refusal(runner, 2688)
    assert _arm(monkeypatch, [runner])[0] == 0


def test_a_layer_without_the_copy_keeps_the_stock_forward(monkeypatch):
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedFusedMoEMethod,
    )

    calls = []
    monkeypatch.setattr(
        VllmUnquantizedFusedMoEMethod,
        "_forward_monolithic_tpu",
        lambda self, layer, x, logits, input_ids=None: calls.append(layer) or x,
    )
    moe.patch_decode_tp_experts_forward()
    layer = SimpleNamespace()

    VllmUnquantizedFusedMoEMethod._forward_monolithic_tpu(None, layer, 1, 2)
    assert calls == [layer]


@pytest.mark.tpu_test
@pytest.mark.parametrize("order", [tuple(range(WORLD)), TPU7X_ORDER])
def test_the_exchange_returns_each_rank_its_slices_at_the_kept_shape(order):
    """The real all-to-all on an 8-device mesh: mesh index j ends with
    [n * e, ...] whose block r is the slice j of EP rank r's experts."""
    if len(jax.devices()) < WORLD:
        pytest.skip(f"needs {WORLD} devices, has {len(jax.devices())}")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:WORLD]), ("ep",))
    e_local, rows, cols = 2, 8, 128
    # sent[i][j]: what mesh index i (EP rank order[i]) sends to mesh index j.
    sent = np.stack(
        [
            np.stack(
                [
                    np.full((e_local, rows, cols), 100 * order[i] + j, np.float32)
                    + np.arange(e_local, dtype=np.float32)[:, None, None] / 10
                    for j in range(WORLD)
                ]
            )
            for i in range(WORLD)
        ]
    )
    out = decode_experts.exchange_fn(mesh, order)(
        jnp.asarray(sent.reshape(WORLD * WORLD, e_local, rows, cols))
    )
    assert out.shape == (WORLD * WORLD * e_local, rows, cols)
    got = np.asarray(out).reshape(WORLD, WORLD * e_local, rows, cols)
    for j in range(WORLD):
        want = np.concatenate([sent[order.index(r), j] for r in range(WORLD)])
        np.testing.assert_array_equal(got[j], want)


@pytest.mark.tpu_test
def test_the_op_builds(monkeypatch):
    """torch_tpu builds a jax_op only from fully annotated arguments."""
    monkeypatch.setattr(decode_experts, "_OPS", {})
    op = decode_experts._get_op(
        topk=6, activation="relu2_no_mul", topk_weights_float32=False
    )
    assert op is decode_experts._get_op(
        topk=6, activation="relu2_no_mul", topk_weights_float32=False
    )


@pytest.mark.tpu_test
def test_the_op_carrying_the_whole_dense_weights_builds(monkeypatch):
    """torch_tpu builds a jax_op only from fully annotated arguments."""
    monkeypatch.setattr(decode_experts, "_OPS", {})
    statics = {"topk": 6, "activation": "relu2_no_mul", "topk_weights_float32": False}
    op = decode_experts._get_op(**statics, carries=True)
    assert op is decode_experts._get_op(**statics, carries=True)
    assert op is not decode_experts._get_op(**statics)


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [16, 32, 64])
def test_the_copy_matches_the_ep_layer_at_decode_rows(monkeypatch, tokens):
    """Nemotron-3-Nano's shapes: top-6 of 128 experts, hidden 2688,
    intermediate 1856. Summed over the 8 slices, the decode kernel's partials
    equal the EP shards' sum to bf16 rounding."""
    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")
    monkeypatch.setattr(fused_moe_gmm, "gmm_wrapper", fused_moe_gmm.gmm_wrapper)
    monkeypatch.setattr(
        fused_moe_gmm, "ragged_gather_reduce", fused_moe_gmm.ragged_gather_reduce
    )
    moe.patch_gmm_combine_width()
    moe.patch_ragged_gather_reduce_v2()
    hidden, inter, padded, experts, topk = 2688, 1856, 1920, 128, 6
    e_local = experts // WORLD
    k_x, k_w1, k_w2, k_ids, k_w = jax.random.split(jax.random.key(3), 5)
    x = jax.random.normal(k_x, (tokens, hidden), jnp.float32).astype(jnp.bfloat16)
    up = (jax.random.normal(k_w1, (experts, hidden, inter), jnp.float32) / 50).astype(
        jnp.bfloat16
    )
    down = (jax.random.normal(k_w2, (experts, inter, hidden), jnp.float32) / 30).astype(
        jnp.bfloat16
    )
    ids = jax.vmap(lambda k: jax.random.permutation(k, experts)[:topk])(
        jax.random.split(k_ids, tokens)
    ).astype(jnp.int32)
    weights = jax.random.uniform(k_w, (tokens, topk), jnp.float32).astype(jnp.bfloat16)
    ep_up = jnp.pad(up, ((0, 0), (0, 0), (0, padded - inter)))
    ep_down = jnp.pad(down, ((0, 0), (0, padded - inter), (0, 0)))

    def ep_shard(r):
        rows = slice(r * e_local, (r + 1) * e_local)
        out = fused_moe_func(
            x,
            ep_up[rows],
            ep_down[rows],
            None,
            None,
            None,
            None,
            weights,
            ids,
            jnp.array(r * e_local, jnp.int32),
            topk=topk,
            activation="relu2_no_mul",
            use_ep=True,
            onehot_moe_permute_threshold=511,
        )
        return np.asarray(out.astype(jnp.float32))

    def to_torch(a):
        return torch.from_numpy(np.asarray(a.astype(jnp.float32)))

    ups = decode_experts.split_up(to_torch(up), inter, WORLD)
    downs = decode_experts.split_down(to_torch(down), inter, WORLD)

    def tp_slice(i):
        args = (
            x,
            jnp.asarray(ups[i].numpy()).astype(jnp.bfloat16),
            jnp.asarray(downs[i].numpy()).astype(jnp.bfloat16),
            weights,
            ids,
        )
        assert decode_experts.can_use_tp_decode_moe(*args)
        return np.asarray(decode_experts.tp_decode_moe(*args).astype(jnp.float32))

    ep = sum(ep_shard(r) for r in range(WORLD))
    tp = sum(tp_slice(i) for i in range(WORLD))

    cos = np.sum(ep * tp) / (np.linalg.norm(ep) * np.linalg.norm(tp))
    assert cos > 0.9999, cos
    max_err = np.max(np.abs(ep - tp))
    assert max_err < 1e-2 * np.max(np.abs(ep)), max_err


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [16, 32, 64])
def test_a_down_slice_narrower_than_its_slots_equals_its_zero_padded_slice(tokens):
    """The kernel copies a 240-row down slice into 256-row ring slots and
    zeroes the slot tail itself: bit-identical to the slice zero-padded in
    HBM, with no non-finite value from uninitialised VMEM."""
    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")
    hidden, experts, w, wu, topk = 2688, 128, 240, 256, 6
    keys = jax.random.split(jax.random.key(11), 5)
    x = jax.random.normal(keys[0], (tokens, hidden), jnp.float32).astype(jnp.bfloat16)
    up = (
        (jax.random.normal(keys[1], (experts, hidden, wu), jnp.float32) / 50)
        .at[..., w:]
        .set(0)
        .astype(jnp.bfloat16)
    )
    down = (jax.random.normal(keys[2], (experts, w, hidden), jnp.float32) / 30).astype(
        jnp.bfloat16
    )
    ids = jax.vmap(lambda k: jax.random.permutation(k, experts)[:topk])(
        jax.random.split(keys[3], tokens)
    ).astype(jnp.int32)
    weights = jax.random.uniform(keys[4], (tokens, topk)).astype(jnp.bfloat16)
    padded = jnp.pad(down, ((0, 0), (0, wu - w), (0, 0)))
    assert tp_decode_moe_kernel.can_use_tp_decode_moe(x, up, down, weights, ids)

    got = np.asarray(
        tp_decode_moe_kernel.tp_decode_moe(x, up, down, weights, ids).astype(
            jnp.float32
        )
    )
    want = np.asarray(
        tp_decode_moe_kernel.tp_decode_moe(x, up, padded, weights, ids).astype(
            jnp.float32
        )
    )

    assert np.isfinite(got).all() and np.abs(want).max() > 0
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [16, 32])
def test_the_layer_kernel_equals_the_unfused_layer_bit_for_bit(tokens):
    """On the 8-device mesh at Nemotron-3-Nano's shapes: the fused kernel's
    output is bit-identical to the incumbent's ops, tp_decode_moe, the
    runner's combine (the product rounded to bf16 as the served program
    rounds it) and the two-shot all-reduce, with the shared expert computed
    by XLA (`shared_expert`) instead of in the kernel."""
    if len(jax.devices()) < WORLD:
        pytest.skip(f"needs {WORLD} devices, has {len(jax.devices())}")
    hidden, experts, w, wu, topk, scale = 2688, 128, 240, 256, 6, 2.5
    shared_w = 464
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:WORLD]), ("ep",))
    sharded = NamedSharding(mesh, P("ep"))
    keys = jax.random.split(jax.random.key(7), 7)

    @functools.partial(jax.jit, out_shardings=(sharded,) * 8)
    def make():
        def normal(k, shape, std):
            return (jax.random.normal(k, shape, jnp.float32) * std).astype(jnp.bfloat16)

        x = jnp.tile(normal(keys[0], (tokens, hidden), 1.0), (WORLD, 1))
        up = jnp.pad(
            normal(keys[1], (WORLD * experts, hidden, w), 1 / 50),
            ((0, 0), (0, 0), (0, wu - w)),
        )
        down = normal(keys[2], (WORLD * experts, w, hidden), 1 / 30)
        shared_up = normal(keys[3], (WORLD * hidden, shared_w), 1 / 50)
        shared_down = normal(keys[6], (WORLD * shared_w, hidden), 1 / 30)
        ids = jax.vmap(lambda k: jax.random.permutation(k, experts)[:topk])(
            jax.random.split(keys[4], tokens)
        ).astype(jnp.int32)
        weights = jax.random.uniform(keys[5], (tokens, topk)).astype(jnp.bfloat16)
        rank = jnp.arange(WORLD, dtype=jnp.int32)[:, None]
        return (
            x,
            up,
            down,
            jnp.tile(weights, (WORLD, 1)),
            jnp.tile(ids, (WORLD, 1)),
            shared_up,
            shared_down,
            rank,
        )

    args = make()
    statics = {"axis": "ep", "n": WORLD, "max_rows": 32, "tile": 16}

    def fused(x, up, down, weights, ids, shared_up, shared_down, rank):
        return decode_experts._layer_body(
            x, up, down, weights, ids, shared_up, shared_down, jnp.zeros_like(x),
            rank, scale=scale, **statics,
        )  # fmt: skip

    def unfused(x, up, down, weights, ids, shared_up, shared_down, rank):
        routed = tp_decode_moe_kernel.tp_decode_moe(x, up, down, weights, ids)
        shared = tp_decode_moe_kernel.shared_expert(x, shared_up.T, shared_down)
        y = decode_experts.combine(shared, routed, scale)
        return all_reduce.reduce_rows(y, rank, hidden=hidden, **statics)

    def run(body):
        f = jax.shard_map(
            body, mesh=mesh, in_specs=(P("ep"),) * 8, out_specs=P("ep"),
            check_vma=False,
        )  # fmt: skip
        return np.asarray(jax.jit(f)(*args).astype(jnp.float32))

    got, want = run(fused), run(unfused)

    assert got.shape == (WORLD * tokens, hidden)
    assert np.abs(want).max() > 0
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    # Every rank holds the same sum.
    per_rank = got.reshape(WORLD, tokens, hidden)
    assert all(np.array_equal(per_rank[0], r) for r in per_rank)


@pytest.mark.parametrize("bf16x3", [False, True])
def test_routing_moves_into_the_norm_op_only_for_a_one_pass_gate(bf16x3):
    """`split_dense.route` runs the gate in one bf16 pass: a gate on
    TpuGateLinear's bf16x3 tier stays on the stock path."""
    experts, hidden = 128, 2688
    bias = torch.zeros(experts)
    layer = SimpleNamespace(
        custom_routing_function=None,
        hash_indices_table=None,
        capture_fn=None,
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        e_score_correction_bias=bias,
        scoring_func="sigmoid",
        renormalize=True,
        global_num_experts=experts,
        hidden_size=hidden,
        moe_config=SimpleNamespace(experts_per_token=6),
        **{decode_experts.HOT_ATTR: decode_experts.Hot(slots=(1, 2, 3))},
    )
    runner = SimpleNamespace(
        routed_experts=layer,
        _quant_method=SimpleNamespace(_tpu_topk_weights_float32=False),
    )
    gate = SimpleNamespace(
        weight=torch.zeros(experts, hidden),
        e_score_correction_bias=bias,
        allow_tpu_bf16x3_router_gemm=bf16x3,
    )
    reason = decode_experts._split_refusal(SimpleNamespace(gate=gate), runner)
    assert (reason is not None) == bf16x3


@pytest.mark.tpu_test
@pytest.mark.parametrize("hot", [(), (5, 9, 2)])
def test_the_split_experts_op_on_row_pairs_matches_the_ep_layer(monkeypatch, hot):
    """`_moe_rows` on the ranks' packed rows (`split_dense.pack_routing`, the
    up projection zero-padded to the packed width) computes one EP shard's
    routed partial as `_moe` does from the plain rows, scaled as the layer's
    partial (`rgr_v2.scale_bf16`)."""
    from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import (
        split_dense,
    )

    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")
    monkeypatch.setattr(fused_moe_gmm, "gmm_wrapper", fused_moe_gmm.gmm_wrapper)
    monkeypatch.setattr(
        fused_moe_gmm, "ragged_gather_reduce", fused_moe_gmm.ragged_gather_reduce
    )
    moe.patch_gmm_combine_width()
    moe.patch_ragged_gather_reduce_v2()
    tokens, hidden, padded, experts, topk, e_local = 2048, 2688, 1920, 128, 6, 16
    k_x, k_w1, k_w2, k_ids, k_w = jax.random.split(jax.random.key(4), 5)
    x = jax.random.normal(k_x, (tokens, hidden), jnp.float32).astype(jnp.bfloat16)
    up = (jax.random.normal(k_w1, (e_local, hidden, padded), jnp.float32) / 50).astype(
        jnp.bfloat16
    )
    down = (
        jax.random.normal(k_w2, (e_local, padded, hidden), jnp.float32) / 30
    ).astype(jnp.bfloat16)
    ids = jax.vmap(lambda k: jax.random.permutation(k, experts)[:topk])(
        jax.random.split(k_ids, tokens)
    ).astype(jnp.int32)
    weights = jax.random.uniform(k_w, (tokens, topk), jnp.float32).astype(jnp.bfloat16)
    copy_up = jnp.zeros((experts, hidden, 256), jnp.bfloat16)
    copy_down = jnp.zeros((experts, 240, hidden), jnp.bfloat16)
    start = jnp.array(0, jnp.int32)
    statics = {
        "topk": topk,
        "activation": "relu2_no_mul",
        "use_sparse_core": True,
        "onehot_moe_permute_threshold": 511,
        "topk_weights_float32": False,
        "hot": decode_experts.Hot(slots=hot),
    }
    scale = 2.5
    want = jax.jit(
        lambda *a: rgr_v2.scale_bf16(
            decode_experts._moe(*a, decode_in_layer_op=True, **statics), scale
        )
    )(x, up, down, copy_up, copy_down, weights, ids, start)

    n = 8
    m = tokens // n
    packed = jnp.concatenate(
        [
            split_dense.pack_routing(
                x[r * m : (r + 1) * m],
                weights[r * m : (r + 1) * m],
                ids[r * m : (r + 1) * m],
            )
            for r in range(n)
        ]
    )
    width = split_dense.packed_width(hidden, topk)
    up_padded = jnp.pad(up, ((0, 0), (0, width - hidden), (0, 0)))
    got = jax.jit(
        lambda *a: decode_experts._moe_rows(
            *a, n=n, hidden=hidden, scale=scale, **statics
        )
    )(
        split_dense.as_token_rows(packed),
        up_padded,
        down,
        copy_up,
        copy_down,
        weights,
        ids,
        start,
    )
    want, got = (np.asarray(a.astype(jnp.float32)) for a in (want, got))
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=1e-2 * np.abs(want).max())
