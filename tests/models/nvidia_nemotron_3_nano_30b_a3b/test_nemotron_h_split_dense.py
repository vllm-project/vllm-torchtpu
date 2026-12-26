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
"""An MoE layer's dense experts on each rank's own rows (adapter/split_dense.py).

The collectives run for real on an 8-device mesh; the ranks' partials, summed
as the next norm's reduce-scatter sums them, are checked against a float64
reference of the layer: shared expert + scale x (routed + the hot experts
weighed by each row's routing weight).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import split_dense

WORLD = 8
ROWS, HIDDEN, INTER, SHARED, EXPERTS, TOPK, SCALE = 128, 256, 232, 384, 16, 4, 2.5
SLOTS = (5, 9, 2)
W = 32  # slice width: 232 over 8 ranks, rounded up to 16
WU = 128  # the up slice, padded to a lane tile


def _mesh():
    if len(jax.devices()) < WORLD:
        pytest.skip(f"needs {WORLD} devices, has {len(jax.devices())}")
    return jax.sharding.Mesh(np.array(jax.devices()[:WORLD]), ("ep",))


def _bf16(rng, shape, s):
    return (rng.standard_normal(shape) * s).astype(jnp.bfloat16)


def _weights(rng):
    """The checkpoint's experts and shared expert, and every rank's slices of
    them as the layer holds them (decode copy: zero past INTER and W)."""
    up = _bf16(rng, (EXPERTS, HIDDEN, INTER), 0.1)
    down = _bf16(rng, (EXPERTS, INTER, HIDDEN), 0.1)
    pad_up = np.zeros((EXPERTS, HIDDEN, WORLD * W), jnp.bfloat16)
    pad_up[..., :INTER] = up
    pad_down = np.zeros((EXPERTS, WORLD * W, HIDDEN), jnp.bfloat16)
    pad_down[:, :INTER] = down
    w1 = np.zeros((WORLD, EXPERTS, HIDDEN, WU), jnp.bfloat16)
    w1[..., :W] = pad_up.reshape(EXPERTS, HIDDEN, WORLD, W).transpose(2, 0, 1, 3)
    w2 = pad_down.reshape(EXPERTS, WORLD, W, HIDDEN).transpose(1, 0, 2, 3)
    s_up = _bf16(rng, (HIDDEN, SHARED), 0.1)
    s_down = _bf16(rng, (SHARED, HIDDEN), 0.1)
    s_up_r = s_up.reshape(HIDDEN, WORLD, SHARED // WORLD).transpose(1, 0, 2)
    s_down_r = s_down.reshape(WORLD, SHARED // WORLD, HIDDEN)
    return (up, down, s_up, s_down), (s_up_r, s_down_r, w1, np.ascontiguousarray(w2))


def _flat(a):
    return jnp.asarray(a.reshape(-1, *a.shape[2:]))


def test_the_whole_weights_are_the_ranks_slices_put_back_together():
    mesh = _mesh()
    (up, down, s_up, s_down), sliced = _weights(np.random.default_rng(0))
    body = jax.shard_map(
        lambda *a: split_dense.full_weights_body(*a, axis="ep", slots=SLOTS),
        mesh=mesh,
        in_specs=(P("ep"),) * 4,
        out_specs=(P("ep"),) * 4,
        check_vma=False,
    )
    outs = jax.jit(body)(*(_flat(a) for a in sliced))
    su, sd = (np.asarray(o).reshape(WORLD, SHARED, HIDDEN) for o in outs[:2])
    hu, hd = (np.asarray(o).reshape(WORLD, len(SLOTS), -1, HIDDEN) for o in outs[2:])
    for i in range(WORLD):  # every rank holds the same whole copy
        np.testing.assert_array_equal(su[i], s_up.T)
        np.testing.assert_array_equal(sd[i], s_down)
        np.testing.assert_array_equal(
            hu[i][:, :INTER], up[list(SLOTS)].transpose(0, 2, 1)
        )
        np.testing.assert_array_equal(hd[i][:, :INTER], down[list(SLOTS)])
        assert not hu[i][:, INTER:].any() and not hd[i][:, INTER:].any()


def _relu2(v):
    return np.maximum(v, 0) ** 2


@pytest.mark.parametrize("slots", [SLOTS, ()])
def test_dense_is_the_shared_plus_the_weighed_hot_experts(slots):
    """`dense` on the whole weights `full_weights_body` gathers is the shared
    expert plus scale x routing weight x each hot expert, for the rows given."""
    mesh = _mesh()
    rng = np.random.default_rng(1)
    (up, down, s_up, s_down), sliced = _weights(rng)
    x = _bf16(rng, (ROWS, HIDDEN), 0.5)
    ids = np.stack([rng.permutation(EXPERTS)[:TOPK] for _ in range(ROWS)])
    ids = ids.astype(np.int32)
    ids[: ROWS // 2, 0] = SLOTS[0]  # a hot expert in many rows
    ids[: ROWS // 2, 1:] = np.where(
        ids[: ROWS // 2, 1:] == SLOTS[0], 0, ids[: ROWS // 2, 1:]
    )
    weights = rng.random((ROWS, TOPK)).astype(jnp.bfloat16)

    def body(xs, weights, ids, *sl):
        full = split_dense.full_weights_body(*sl, axis="ep", slots=slots)
        return split_dense.dense(xs, weights, ids, *full, scale=SCALE, slots=slots)

    specs = (P(), P(), P()) + (P("ep"),) * 4
    fn = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P("ep"), check_vma=False
    )
    out = jax.jit(fn)(
        jnp.asarray(x),
        jnp.asarray(weights),
        jnp.asarray(ids),
        *(_flat(a) for a in sliced),
    )
    got = np.asarray(out, np.float64).reshape(WORLD, ROWS, HIDDEN)

    def f(a):
        return np.asarray(a, np.float64)

    want = _relu2(f(x) @ f(s_up)) @ f(s_down)
    for e in slots:
        w = np.where(ids == e, f(weights), 0).sum(1)
        want = want + SCALE * w[:, None] * (_relu2(f(x) @ f(up[e])) @ f(down[e]))
    for i in range(WORLD):  # every rank computes the rows it is given alike
        np.testing.assert_allclose(got[i], want, atol=2e-2 * np.abs(want).max())


def test_the_routing_travels_with_the_rows_exactly():
    rng = np.random.default_rng(2)
    x = jnp.asarray(_bf16(rng, (ROWS, HIDDEN), 1.0))
    ids = jnp.asarray(rng.integers(0, 128, (ROWS, TOPK)), jnp.int32)
    weights = jnp.asarray(rng.random((ROWS, TOPK)), jnp.bfloat16)
    pairs = split_dense.pack_routing(x, weights, ids)
    width = split_dense.packed_width(HIDDEN, TOPK)
    assert pairs.shape == (ROWS // 2, width) and width % split_dense.LANES == 0
    half = ROWS // 2
    rows = split_dense.from_pairs(pairs, half)
    np.testing.assert_array_equal(np.asarray(rows[:, :HIDDEN]), np.asarray(x))
    # Row p is the low half of word p, row half + p the high half.
    words = np.asarray(pairs).view(np.uint32)
    np.testing.assert_array_equal(
        (words & 0xFFFF)[:, :HIDDEN], np.asarray(x[:half]).view(np.uint16)
    )
    np.testing.assert_array_equal(
        (words >> 16)[:, :HIDDEN], np.asarray(x[half:]).view(np.uint16)
    )
    got_w, got_ids = split_dense.unpack_routing(pairs, HIDDEN, TOPK, half)
    np.testing.assert_array_equal(np.asarray(got_w), np.asarray(weights))
    np.testing.assert_array_equal(np.asarray(got_ids), np.asarray(ids))
    tokens = split_dense.as_token_rows(pairs)
    assert tokens.shape == (ROWS, width // 2)
    np.testing.assert_array_equal(
        np.asarray(split_dense.from_token_rows(tokens)), np.asarray(pairs)
    )


@pytest.mark.tpu_test
def test_the_sparse_core_gathers_the_packed_rows_exactly():
    """`ragged_gather_v2_row_pairs` of `pack_routing`'s rows is the rows'
    gather, bit for bit, over the whole packed width."""
    from vllm_torchtpu.kernels.sparse_core.ragged_gather_v2 import (
        ragged_gather_v2_row_pairs,
    )

    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")
    rng = np.random.default_rng(5)
    rows, hidden, topk = 2048, 2688, 6
    x = jnp.asarray(_bf16(rng, (rows, hidden), 1.0))
    ids = jnp.asarray(rng.integers(0, 128, (rows, topk)), jnp.int32)
    weights = jnp.asarray(rng.random((rows, topk)), jnp.bfloat16)
    # Two ranks' packed rows one after the other, as the all-gather lays them.
    half = rows // 4
    pairs = jnp.concatenate(
        [
            split_dense.pack_routing(
                x[r * 2 * half : (r + 1) * 2 * half],
                weights[r * 2 * half : (r + 1) * 2 * half],
                ids[r * 2 * half : (r + 1) * 2 * half],
            )
            for r in range(2)
        ]
    )
    width = split_dense.packed_width(hidden, topk)
    indices = jnp.asarray(rng.integers(0, rows, rows * 3), jnp.int32)
    end = rows * 3 // 2
    got = jax.jit(
        lambda p, i: ragged_gather_v2_row_pairs(
            p,
            i,
            jnp.array([0], jnp.int32),
            jnp.array([end], jnp.int32),
            dtype=jnp.bfloat16,
            half=half,
            hidden_size=width,
        )
    )(pairs, indices)
    want = np.asarray(split_dense.from_pairs(pairs, half))[np.asarray(indices)[:end]]
    np.testing.assert_array_equal(
        np.asarray(split_dense.from_pairs(pairs, half))[:, :hidden].view(np.uint16),
        np.asarray(x).view(np.uint16),
    )
    np.testing.assert_array_equal(
        np.asarray(got)[:end].view(np.uint16), want.view(np.uint16)
    )


@pytest.mark.tpu_test
def test_routing_on_own_rows_is_the_layers_routing():
    """`route` gives the ids and weights vLLM's float32 gate and
    `moe_routing.select_experts` give NemotronH (sigmoid scores, score bias,
    renormalized), bit for bit: the routing moves into the norm op unchanged."""
    from types import SimpleNamespace

    import torch

    from vllm_torchtpu.layers.adapter import moe_routing

    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")
    rng = np.random.default_rng(4)
    rows, hidden, experts, topk = 1024, 2688, 128, 6
    x = rng.standard_normal((rows, hidden)).astype(jnp.bfloat16)
    # An fp32 gate bf16 holds exactly (this checkpoint's), the one gate runs in
    # one bf16 pass; `decode_experts` keeps others on the stock path.
    gate = (rng.standard_normal((experts, hidden)) * 0.02).astype(jnp.bfloat16)
    gate = gate.astype(np.float32)
    bias = (rng.standard_normal(experts) * 0.01).astype(np.float32)

    weights, ids = jax.jit(
        lambda *a: split_dense.route(*a, topk=topk, weight_scale=1.0)
    )(jnp.asarray(x), jnp.asarray(gate), jnp.asarray(bias))

    x_t = torch.from_numpy(x.astype(np.float32)).to(torch.bfloat16).to("tpu")
    logits = torch.nn.functional.linear(x_t.float(), torch.from_numpy(gate).to("tpu"))
    layer = SimpleNamespace(
        hash_indices_table=None,
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        e_score_correction_bias=torch.from_numpy(bias).to("tpu"),
        routed_scaling_factor=1.0,
    )
    want_w, want_ids = moe_routing.select_experts(
        x_t, logits, topk=topk, renormalize=True, scoring_fn="sigmoid", layer=layer
    )
    np.testing.assert_array_equal(np.asarray(ids), want_ids.cpu().numpy())
    np.testing.assert_array_equal(
        np.asarray(weights).view(np.uint16),
        want_w.cpu().float().numpy().astype(jnp.bfloat16).view(np.uint16),
    )
