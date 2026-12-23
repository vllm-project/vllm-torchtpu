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

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.layers.core.fused_moe_gmm import fused_moe_func
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import (
    decode_experts,
    moe,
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
    assert decode_experts.slice_width(1856, 8) == 256
    assert decode_experts.slice_width(1024, 8) == 128
    assert decode_experts.slice_width(100, 8) == 128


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
    full_up = torch.nn.functional.pad(up, (0, WORLD * w - inter))
    full_down = torch.nn.functional.pad(down, (0, 0, 0, WORLD * w - inter))
    for i in range(WORLD):
        cols = slice(i * w, (i + 1) * w)
        assert torch.equal(got_up[i], full_up[..., cols])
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

    partial = sum(torch.relu(x @ u).square() @ d for u, d in zip(ups, downs))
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
        assert kind == "ep" and kwargs == {"use_ep": True, **STATIC}
        assert w1 is ep_w1 and w2 is ep_w2 and experts_start is start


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
