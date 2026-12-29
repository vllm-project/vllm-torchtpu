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
"""Device tests for the push-dispatch fused EP MoE.

`fused_ep_moe_push` is v2's fused stage with only the data movement changed:
the activation all-gather becomes a SparseCore pre-push of the first
`sc_prepush` visit positions plus in-kernel pushes of the rest, the routing
exchange may run as a TensorCore remote-DMA kernel, and the combine folds
the arrival-scale lookup in. So the gate is the layer's output against
`fused_ep_moe_v2` on the same inputs (which tests/kernels/fused_moe holds to
a dense reference), bit for bit, over every dispatch split, both routing
exchanges, both slab builds (push from VMEM / through the contribution slab)
and both served weight formats, with a rotated-expert control.

Every test needs the eight-way expert-parallel slice (8 JAX devices, e.g. a
tpu7x 2x2x1 host); on anything else the module skips at setup.
"""

import functools
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental.push_fused_moe import fused_ep_moe_push
from vllm_torchtpu.kernels.experimental.push_fused_moe.tc_exchange import (
    build_tc_exchange_all_gather,
    build_tc_exchange_all_gather_rows,
)
from vllm_torchtpu.kernels.fused_moe.v2 import AXIS, WeightFormat, fused_ep_moe_v2

pytestmark = pytest.mark.multichip


@pytest.fixture(scope="module", autouse=True)
def _require_eight_devices():
    """Skip the module unless this host has the eight-way slice. A fixture,
    not a `skipif`, so collection never builds the PJRT client (see the
    same fixture in tests/kernels/fused_moe/test_fused_ep_moe_v2.py)."""
    if jax.device_count() < 8:
        pytest.skip("the push fused EP MoE is an eight-way collective here")


EP = 8
CAPACITY = 128
FP8 = jnp.float8_e4m3fn
TOPK = 4
TOKENS = 256

# Push and v2 run the same plan, FFN and combine arithmetic on the same
# quantized rows, so the outputs must be bit-identical (measured on tpu7x
# for every case here); the rotated control must sit far from them.
CONTROL_BOUND = 0.1


def _mesh():
    return Mesh(np.asarray(jax.devices()[:EP]), axis_names=(AXIS,))


def _fp8_weights(mesh, seed, *, hidden, inter, e_total):
    """(w1, w2, w1_scale, w2_scale), fp8 with per-output-channel scales."""
    rng = np.random.default_rng(seed)
    shard = NamedSharding(mesh, P(AXIS))
    out = []
    scales = []
    for shape in ((e_total, hidden, 2 * inter), (e_total, inter, hidden)):
        w = rng.normal(0, 0.1, shape).astype(np.float32)
        amax = np.max(np.abs(w), axis=1, keepdims=True)
        scale = np.where(amax == 0, 1.0, amax / float(jnp.finfo(FP8).max))
        out.append(jax.device_put(w / scale, shard).astype(FP8))
        scales.append(jax.device_put(scale.reshape(shape[0], shape[2]), shard))
    return out[0], out[1], scales[0], scales[1]


def _fp4_weights(mesh, seed, *, hidden, inter, e_total, rhs_qb):
    """(w1, w2, w1_scale, w2_scale), fp4 e2m1 with per-`rhs_qb` block scales."""
    rng = np.random.default_rng(seed)
    shard = NamedSharding(mesh, P(AXIS))
    weights, scales = [], []
    for shape in ((e_total, hidden, 2 * inter), (e_total, inter, hidden)):
        raw = rng.normal(0, 0.1, shape).astype(np.float32)
        grouped = raw.reshape(shape[0], shape[1] // rhs_qb, rhs_qb, shape[2])
        scale = np.maximum(np.max(np.abs(grouped), axis=2) / 6, 1e-12)
        normalized = (grouped / scale[:, :, None, :]).reshape(shape)
        weights.append(jax.device_put(normalized, shard).astype(jnp.float4_e2m1fn))
        scales.append(jax.device_put(scale, shard))
    return weights[0], weights[1], scales[0], scales[1]


def _inputs(mesh, seed, *, hidden, e_logical, tokens=TOKENS):
    rng = np.random.default_rng(seed)
    shard = NamedSharding(mesh, P(AXIS))
    x = jax.device_put(rng.normal(0, 0.1, (tokens, hidden)).astype(np.float32), shard)
    gating = rng.normal(0, 1, (tokens, e_logical)).astype(np.float32)
    return x.astype(jnp.bfloat16), jax.device_put(gating, shard)


def _rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _roll(weights):
    w1, w2, s1, s2 = weights
    return (
        jnp.roll(w1, 1, axis=0),
        jnp.roll(w2, 1, axis=0),
        jnp.roll(s1, 1, axis=0),
        jnp.roll(s2, 1, axis=0),
    )


SMALL = dict(hidden=512, inter=256, e_total=32)
FP4_SHAPE = dict(hidden=1024, inter=512, e_total=32)
G_LOCAL = SMALL["e_total"] // EP  # 4, the same for FP4_SHAPE
# A ragged stride past ep * g_local * capacity makes the build ship tiles
# through the contribution slab instead of straight from VMEM.
CONTRIB_SLAB_STRIDE = EP * G_LOCAL * CAPACITY + CAPACITY


def _check_parity(
    weights, common, *, sc_prepush, tc_exchange, ragged_stride, **push_kw
):
    mesh = common["mesh"]
    hidden = weights[0].shape[1]
    x, gating = _inputs(mesh, 7, hidden=hidden, e_logical=weights[0].shape[0])
    kw = dict(common, ragged_stride=ragged_stride)
    want = fused_ep_moe_v2(x, *weights, gating, **kw)
    got = fused_ep_moe_push(
        x,
        *weights,
        gating,
        sc_prepush=sc_prepush,
        tc_exchange=tc_exchange,
        **push_kw,
        **kw,
    )
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    wrong = fused_ep_moe_v2(x, *_roll(weights), gating, **kw)
    assert _rel(got, wrong) > CONTROL_BOUND


@pytest.mark.parametrize(
    "ragged_stride", [None, CONTRIB_SLAB_STRIDE], ids=["vmem", "slab"]
)
@pytest.mark.parametrize("tc_exchange", [False, True], ids=["xla_ag", "tc_ag"])
@pytest.mark.parametrize("sc_prepush", [1, G_LOCAL], ids=["pre1", "pre_all"])
def test_fp8_push_matches_v2(sc_prepush, tc_exchange, ragged_stride):
    mesh = _mesh()
    weights = _fp8_weights(mesh, 11, **SMALL)
    common = dict(
        topk=TOPK,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP8,
        sharded_plan=True,
    )
    _check_parity(
        weights,
        common,
        sc_prepush=sc_prepush,
        tc_exchange=tc_exchange,
        ragged_stride=ragged_stride,
    )


@pytest.mark.parametrize(
    "ragged_stride", [None, CONTRIB_SLAB_STRIDE], ids=["vmem", "slab"]
)
@pytest.mark.parametrize(
    "sc_prepush,tc_exchange", [(1, False), (G_LOCAL, True)], ids=["pre1_xla", "all_tc"]
)
def test_fp4_push_matches_v2(sc_prepush, tc_exchange, ragged_stride):
    """The served form: FP4 weights with block-512 scales, sqrtsoftplus with
    a score bias, the routed scale and the clamped activation."""
    mesh = _mesh()
    weights = _fp4_weights(mesh, 21, rhs_qb=512, **FP4_SHAPE)
    bias = jax.device_put(
        np.random.default_rng(5)
        .normal(0, 0.1, FP4_SHAPE["e_total"])
        .astype(np.float32),
        NamedSharding(mesh, P()),
    )
    common = dict(
        topk=TOPK,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        score_bias=bias,
        routed_scaling_factor=2.5,
        act_fn="silu_and_mul_with_clamp",
    )
    _check_parity(
        weights,
        common,
        sc_prepush=sc_prepush,
        tc_exchange=tc_exchange,
        ragged_stride=ragged_stride,
    )


@pytest.mark.parametrize(
    "ragged_stride", [None, CONTRIB_SLAB_STRIDE], ids=["vmem", "slab"]
)
@pytest.mark.parametrize(
    "decode_kw",
    [
        dict(onehot_scale_slab=True),
        dict(
            onehot_scale_slab=True,
            exchange_row_gather=True,
            table_kernel=True,
            exchange_tables=True,
            kernel_plan_tables=True,
            pair_kernel=True,
        ),
    ],
    ids=["onehot_slab", "pair_kernel"],
)
def test_decode_scale_paths_match_v2(decode_kw, ragged_stride):
    """A decode-sized step (32 tokens a shard here) with the TensorCore scale
    slab, and with the per-pair tables kernel behind the exchange-tables
    kernel, gives v2's output bit for bit, on the served FP4 form with the
    TensorCore exchange."""
    mesh = _mesh()
    weights = _fp4_weights(mesh, 23, rhs_qb=512, **FP4_SHAPE)
    bias = jax.device_put(
        np.random.default_rng(6)
        .normal(0, 0.1, FP4_SHAPE["e_total"])
        .astype(np.float32),
        NamedSharding(mesh, P()),
    )
    common = dict(
        topk=TOPK,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        score_bias=bias,
        routed_scaling_factor=2.5,
        act_fn="silu_and_mul_with_clamp",
    )
    _check_parity(
        weights,
        common,
        sc_prepush=2,
        tc_exchange=True,
        ragged_stride=ragged_stride,
        **decode_kw,
    )


@pytest.mark.parametrize(
    "ragged_stride", [None, CONTRIB_SLAB_STRIDE], ids=["vmem", "slab"]
)
def test_split_exchange_with_the_pair_kernel_is_bit_exact(ragged_stride):
    """With the split exchange around an in-op shared expert and the per-pair
    tables kernel behind it, routed and shared outputs equal the unsplit
    layer's that builds those tables in XLA, bit for bit, at a decode size
    (32 tokens a shard)."""
    from vllm_torchtpu.kernels.quantized_matmul.shared_expert import _FP8_MAX

    mesh = _mesh()
    weights = _fp4_weights(mesh, 29, rhs_qb=512, **FP4_SHAPE)
    hidden, n = FP4_SHAPE["hidden"], 256
    rng = np.random.default_rng(31)
    repl = NamedSharding(mesh, P())

    def w(shape):
        raw = np.clip(rng.normal(0, 64, shape), -_FP8_MAX, _FP8_MAX)
        return jax.device_put(jnp.asarray(raw, jnp.float32).astype(FP8), repl)

    def scl(size):
        return jax.device_put(
            rng.uniform(0.5, 1.5, size).astype(np.float32) * 1e-3, repl
        )

    shared = (w((hidden, 2 * n)), scl(2 * n), w((n, hidden)), scl(hidden))
    bias = jax.device_put(
        rng.normal(0, 0.1, FP4_SHAPE["e_total"]).astype(np.float32), repl
    )
    x, gating = _inputs(mesh, 33, hidden=hidden, e_logical=FP4_SHAPE["e_total"])
    common = dict(
        topk=TOPK, renormalize=True, mesh=mesh, capacity=CAPACITY,
        weight_format=WeightFormat.FP4, rhs_qb=512, sharded_plan=True,
        scoring_fn="sqrtsoftplus", score_bias=bias, routed_scaling_factor=2.5,
        act_fn="silu_and_mul_with_clamp", sc_prepush=2, tc_exchange=True,
        exchange_row_gather=True, table_kernel=True, exchange_tables=True,
        kernel_plan_tables=True, onehot_scale_slab=True, ragged_stride=ragged_stride,
        shared_expert=shared, shared_limit=10.0,
    )  # fmt: skip

    def layer(x, gating, split):
        return fused_ep_moe_push(
            x, *weights, gating, split_exchange=split, pair_kernel=split, **common
        )

    outs = [
        [
            np.asarray(o)
            for o in jax.jit(layer, static_argnums=2, compiler_options=_AS_SERVED)(
                x, gating, split
            )
        ]
        for split in (False, True)
    ]
    for want, got in zip(*outs):
        assert np.isfinite(got.astype(np.float32)).all()
        np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))


def test_sc_prepush_below_one_raises_and_above_g_local_clamps():
    mesh = _mesh()
    weights = _fp8_weights(mesh, 31, **SMALL)
    x, gating = _inputs(mesh, 32, hidden=SMALL["hidden"], e_logical=SMALL["e_total"])
    common = dict(
        topk=TOPK,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP8,
    )
    with pytest.raises(ValueError, match="sc_prepush must be >= 1; got 0"):
        fused_ep_moe_push(x, *weights, gating, sc_prepush=0, **common)
    clamped = fused_ep_moe_push(x, *weights, gating, sc_prepush=G_LOCAL + 3, **common)
    at_g = fused_ep_moe_push(x, *weights, gating, sc_prepush=G_LOCAL, **common)
    np.testing.assert_array_equal(np.asarray(clamped), np.asarray(at_g))


def _contiguous_plus_one(experts, ep):
    """Rank r holds its contiguous block plus the next rank's first expert:
    per-slot expert ids [ep * (experts / ep + 1)] and the [experts, 2] slot
    table (slots holding each expert in slot order, -1 padded)."""
    per = experts // ep
    held = [
        [r * per + j for j in range(per)] + [((r + 1) * per) % experts]
        for r in range(ep)
    ]
    slot_expert = [e for row in held for e in row]
    slots = [[] for _ in range(experts)]
    for s, e in enumerate(slot_expert):
        slots[e].append(s)
    table = [h + [-1] * (2 - len(h)) for h in slots]
    return np.asarray(slot_expert, np.int32), np.asarray(table, np.int32)


@pytest.mark.parametrize("onehot_slots", [False, True], ids=["gather", "onehot"])
def test_expert_layout_serves_the_same_tokens_and_counts_its_rows(onehot_slots):
    """A replicated layout (R = 2): the weights in slot order, gating per
    logical expert. The output must be the unplaced layer's (every copy holds
    the same weights, so only where the rows run changes), and the load
    accumulator must count exactly the rows `_to_slots` sends to each slot:
    expert e of global row t goes to slot table[e, t mod copies(e)]."""
    mesh = _mesh()
    experts = SMALL["e_total"]
    logical = _fp8_weights(mesh, 41, **SMALL)
    slot_expert, table = _contiguous_plus_one(experts, EP)
    shard = NamedSharding(mesh, P(AXIS))
    replicated = NamedSharding(mesh, P())
    physical = tuple(
        jax.device_put(jnp.take(w, jnp.asarray(slot_expert), axis=0), shard)
        for w in logical
    )
    e_total = len(slot_expert)
    x, gating = _inputs(mesh, 42, hidden=SMALL["hidden"], e_logical=experts)
    common = dict(
        topk=TOPK,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP8,
        sharded_plan=True,
        sc_prepush=2,
    )
    load0 = jnp.full((e_total,), 3, jnp.int32)
    out, load = fused_ep_moe_push(
        x,
        *physical,
        gating,
        expert_slot=jax.device_put(jnp.asarray(table), replicated),
        expert_load=jax.device_put(load0, replicated),
        onehot_slots=onehot_slots,
        **common,
    )
    plain = fused_ep_moe_push(x, *logical, gating, **common)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(plain))
    wrong = fused_ep_moe_push(x, *_roll(logical), gating, **common)
    assert _rel(out, wrong) > CONTROL_BOUND
    g = np.asarray(gating)
    selected = np.argsort(-g, axis=1, kind="stable")[:, :TOPK]
    copies = (table >= 0).sum(axis=1)
    rows = np.arange(g.shape[0])[:, None]
    slots = table[selected, rows % copies[selected]]
    want = 3 + np.bincount(slots.ravel(), minlength=e_total)
    np.testing.assert_array_equal(np.asarray(load), want)


def _replica_slot_source(primaries, replicas, ep):
    """Physical slot -> the router id whose weights it holds, in
    plan_kernel.replica_layout: each rank's primaries, then copies of hot
    slot k of rank (r - 1 - k) % ep."""
    g = primaries + replicas
    src = []
    for slot in range(ep * g):
        r, j = divmod(slot, g)
        if j < primaries:
            src.append(r * primaries + j)
        else:
            k = j - primaries
            src.append(((r - 1 - k) % ep) * primaries + primaries - replicas + k)
    return np.asarray(src, np.int32)


@pytest.mark.parametrize(
    "rows", [16, 32, 128], ids=["pair_kernel", "plan_pairs", "prompt_tail"]
)
@pytest.mark.parametrize("replicas", [1, 2])
@pytest.mark.parametrize("split", [False, True], ids=["unsplit", "split"])
def test_replica_slots_choose_copies_and_serve_the_same_tokens(replicas, split, rows):
    """With replica_slots the routing-exchange kernel moves some hot experts
    to their copies (plan_kernel._copy_choice) and the per-pair tables read
    the choice back (the pair kernel at 16 rows a shard,
    routing_pairs_from_tables at 32, also at 128 on the non-decode kernel
    build that the CED decoder's prompt-tail steps take): at a step whose
    routing favours the hot slots the output equals the unreplicated layer's
    bit for bit, and a control whose copies hold zero weights differs, so
    copies were computed on."""
    from vllm_torchtpu.kernels.quantized_matmul.shared_expert import _FP8_MAX

    mesh = _mesh()
    primaries = FP4_SHAPE["e_total"] // EP
    weights = _fp4_weights(mesh, 51, rhs_qb=512, **FP4_SHAPE)
    shard = NamedSharding(mesh, P(AXIS))
    repl = NamedSharding(mesh, P())
    src = jnp.asarray(_replica_slot_source(primaries, replicas, EP))
    placed = tuple(jax.device_put(jnp.take(w, src, axis=0), shard) for w in weights)
    is_copy = jnp.asarray(np.arange(len(src)) % (primaries + replicas) >= primaries)
    zeroed = tuple(
        jax.device_put(
            jnp.where(is_copy.reshape((-1,) + (1,) * (w.ndim - 1)), 0, w).astype(
                w.dtype
            ),
            shard,
        )
        for w in placed
    )
    hidden, n, tokens = FP4_SHAPE["hidden"], 256, EP * rows
    rng = np.random.default_rng(53)

    def w(shape):
        raw = np.clip(rng.normal(0, 64, shape), -_FP8_MAX, _FP8_MAX)
        return jax.device_put(jnp.asarray(raw, jnp.float32).astype(FP8), repl)

    def scl(size):
        return jax.device_put(
            rng.uniform(0.5, 1.5, size).astype(np.float32) * 1e-3, repl
        )

    shared = (w((hidden, 2 * n)), scl(2 * n), w((n, hidden)), scl(hidden))
    x, _ = _inputs(
        mesh, 55, hidden=hidden, e_logical=FP4_SHAPE["e_total"], tokens=tokens
    )
    # Three ranks route 6 rows each, every row to all of rank 0's experts:
    # rank 0 is the only busy destination, so its hot experts move.
    g = np.full((tokens, FP4_SHAPE["e_total"]), -np.inf, np.float32)
    for r in (1, 4, 6):
        for i in range(6):
            row = r * rows + i
            g[row] = -8.0 + rng.normal(0, 0.1, FP4_SHAPE["e_total"])
            g[row, :primaries] = 8.0 - rng.permutation(primaries)
    gating = jax.device_put(g, shard)
    common = dict(
        topk=TOPK, renormalize=True, mesh=mesh, capacity=CAPACITY,
        weight_format=WeightFormat.FP4, rhs_qb=512, sharded_plan=True,
        scoring_fn="sqrtsoftplus", routed_scaling_factor=2.5,
        act_fn="silu_and_mul_with_clamp", sc_prepush=1, tc_exchange=True,
        exchange_row_gather=True, table_kernel=True, exchange_tables=True,
        kernel_plan_tables=True, pair_kernel=True, onehot_scale_slab=True,
        split_exchange=split, shared_expert=shared, shared_limit=10.0,
        shared_output_scale=1.5,
    )  # fmt: skip

    def layer(x, gating, ws, k):
        return fused_ep_moe_push(x, *ws, gating, replica_slots=k, **common)

    run = jax.jit(layer, static_argnums=3, compiler_options=_AS_SERVED)
    want = np.asarray(run(x, gating, weights, 0))
    got = np.asarray(run(x, gating, placed, replicas))
    assert np.isfinite(got.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
    control = np.asarray(run(x, gating, zeroed, replicas))
    assert not np.array_equal(control.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("rows", [288, 512, 1024])
@pytest.mark.parametrize("split_rows", [0, 64], ids=["no_split", "split64"])
@pytest.mark.parametrize("wide", [False, True])
def test_large_copy_choice_serves_the_same_tokens(rows, split_rows, wide):
    """On steps above COPY_CHOICE_TOKENS rows a shard, large_copy_choice runs
    the routing exchange's copy choice by visit cost after the shards' own
    split (copy_split_rows): with three prefilling ranks whose rows favour
    rank 0's experts the output equals the unreplicated layer's bit for bit,
    and a control whose copies hold zero weights differs, so copies were
    computed on."""
    mesh = _mesh()
    replicas = 2
    primaries = FP4_SHAPE["e_total"] // EP
    weights = _fp4_weights(mesh, 61, rhs_qb=512, **FP4_SHAPE)
    shard = NamedSharding(mesh, P(AXIS))
    src = jnp.asarray(_replica_slot_source(primaries, replicas, EP))
    placed = tuple(jax.device_put(jnp.take(w, src, axis=0), shard) for w in weights)
    is_copy = jnp.asarray(np.arange(len(src)) % (primaries + replicas) >= primaries)
    zeroed = tuple(
        jax.device_put(
            jnp.where(is_copy.reshape((-1,) + (1,) * (w.ndim - 1)), 0, w).astype(
                w.dtype
            ),
            shard,
        )
        for w in placed
    )
    tokens = EP * rows
    x, _ = _inputs(
        mesh, 63, hidden=FP4_SHAPE["hidden"], e_logical=FP4_SHAPE["e_total"],
        tokens=tokens,
    )  # fmt: skip
    rng = np.random.default_rng(65)
    g = np.full((tokens, FP4_SHAPE["e_total"]), -np.inf, np.float32)
    for r in (1, 4, 6):
        for i in range(rows - 8):
            row = r * rows + i
            g[row] = -8.0 + rng.normal(0, 0.1, FP4_SHAPE["e_total"])
            g[row, :primaries] = 8.0 - rng.permutation(primaries)
    gating = jax.device_put(g, shard)
    common = dict(
        topk=TOPK, renormalize=True, mesh=mesh, capacity=CAPACITY,
        weight_format=WeightFormat.FP4, rhs_qb=512, sharded_plan=True,
        scoring_fn="sqrtsoftplus", routed_scaling_factor=2.5,
        act_fn="silu_and_mul_with_clamp", sc_prepush=1, tc_exchange=True,
        exchange_row_gather=True, table_kernel=True, exchange_tables=True,
        kernel_plan_tables=True, pair_kernel=True, wide_pair_kernel=wide,
        onehot_scale_slab=True,
    )  # fmt: skip

    def layer(x, gating, ws, k):
        if not k:
            return fused_ep_moe_push(x, *ws, gating, **common)
        return fused_ep_moe_push(
            x, *ws, gating, replica_slots=k, copy_split_rows=split_rows,
            large_copy_choice=True, **common,
        )  # fmt: skip

    run = jax.jit(layer, static_argnums=3, compiler_options=_AS_SERVED)
    want = np.asarray(run(x, gating, weights, 0))
    got = np.asarray(run(x, gating, placed, replicas))
    assert np.isfinite(got.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
    control = np.asarray(run(x, gating, zeroed, replicas))
    assert not np.array_equal(control.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize(
    "rows,routed,topk",
    [(16, 6, TOPK), (32, 30, TOPK), (32, 30, 6), (64, 60, TOPK), (64, 60, 6)],
)
@pytest.mark.parametrize("busy", [3, EP], ids=["three_busy", "all_busy"])
@pytest.mark.parametrize("replicas", [0, 2])
def test_fused_pair_tables_are_bit_exact(replicas, busy, rows, routed, topk):
    """With fused_pair_tables the expert kernel builds the per-pair tables and
    the scale slab itself and pushes every visit position (no SparseCore
    pre-push), its first window before its head barrier: at the decode sizes
    (16, 32 and 64 tokens a shard, `routed` of them routing; split exchange,
    in-op shared expert, with and without replica slots) the output equals
    the layer that builds them in XLA, bit for bit, and so does the pair
    kernel's. Up to 256 pairs the expert kernel builds them (32 rows at
    top-6: two pair rows, the last partly filled); 64 rows at top-6 (384
    pairs) take the pair kernel either way."""
    from vllm_torchtpu.kernels.quantized_matmul.shared_expert import _FP8_MAX

    mesh = _mesh()
    primaries = FP4_SHAPE["e_total"] // EP
    weights = _fp4_weights(mesh, 61, rhs_qb=512, **FP4_SHAPE)
    shard = NamedSharding(mesh, P(AXIS))
    repl = NamedSharding(mesh, P())
    if replicas:
        src = jnp.asarray(_replica_slot_source(primaries, replicas, EP))
        weights = tuple(
            jax.device_put(jnp.take(w, src, axis=0), shard) for w in weights
        )
    hidden, n = FP4_SHAPE["hidden"], 256
    tokens = EP * rows
    rng = np.random.default_rng(63)

    def w(shape):
        raw = np.clip(rng.normal(0, 64, shape), -_FP8_MAX, _FP8_MAX)
        return jax.device_put(jnp.asarray(raw, jnp.float32).astype(FP8), repl)

    def scl(size):
        return jax.device_put(
            rng.uniform(0.5, 1.5, size).astype(np.float32) * 1e-3, repl
        )

    shared = (w((hidden, 2 * n)), scl(2 * n), w((n, hidden)), scl(hidden))
    x, _ = _inputs(
        mesh, 65, hidden=hidden, e_logical=FP4_SHAPE["e_total"], tokens=tokens
    )
    # `busy` ranks route `routed` rows each (the rest of every bucket routes
    # nowhere), half of them onto rank 0's experts so its hot slots move.
    g = np.full((tokens, FP4_SHAPE["e_total"]), -np.inf, np.float32)
    for r in range(EP - busy, EP):
        for i in range(routed):
            row = r * rows + i
            g[row] = rng.normal(0, 1, FP4_SHAPE["e_total"])
            if i % 2:
                g[row, :primaries] += 8.0
    gating = jax.device_put(g, shard)
    common = dict(
        topk=topk, renormalize=True, mesh=mesh, capacity=CAPACITY,
        weight_format=WeightFormat.FP4, rhs_qb=512, sharded_plan=True,
        scoring_fn="sqrtsoftplus", routed_scaling_factor=2.5,
        act_fn="silu_and_mul_with_clamp", sc_prepush=2, tc_exchange=True,
        exchange_row_gather=True, table_kernel=True, exchange_tables=True,
        kernel_plan_tables=True, onehot_scale_slab=True,
        split_exchange=True, shared_expert=shared, shared_limit=10.0,
        shared_output_scale=1.5, replica_slots=replicas,
    )  # fmt: skip

    def layer(x, gating, fused, pair):
        return fused_ep_moe_push(
            x, *weights, gating, fused_pair_tables=fused, **common, pair_kernel=pair
        )

    run = jax.jit(layer, static_argnums=(2, 3), compiler_options=_AS_SERVED)
    # The reference builds the per-pair tables in XLA (no pair kernel).
    want = np.asarray(run(x, gating, False, False))
    for fused in (False, True):
        got = np.asarray(run(x, gating, fused, True))
        assert np.isfinite(got.astype(np.float32)).all()
        np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("logical", [None, 256], ids=["full", "trimmed"])
@pytest.mark.parametrize("rows,routed", [(16, 6), (32, 30)])
@pytest.mark.parametrize("busy", [3, EP], ids=["three_busy", "all_busy"])
@pytest.mark.parametrize("replicas", [0, 2])
def test_exchange_done_in_the_shared_gate_up_is_bit_exact(
    replicas, busy, rows, routed, logical, monkeypatch
):
    """With exchange_done_in_shared the chip-pair shared gate_up kernel is the
    split exchange's done call too (plan_kernel.exchange_done_side) and the
    expert kernel copies the tables it left in HBM: the output equals the
    layer whose done call is a kernel of its own, and the XLA-tables
    layer's, bit for bit, at the decode sizes whose pair tables the expert
    kernel builds. With split gate/up halves (a logical intermediate below
    the stored one) the done also starts the gate half of visit 0's slab into
    the expert kernel's slots (kernel.DONE_STARTS_FIRST_GATE_HALF): equal with
    it off."""
    from vllm_torchtpu.distributed.ep_mesh import mesh_chip_groups
    from vllm_torchtpu.kernels.experimental.push_fused_moe import kernel as pk
    from vllm_torchtpu.kernels.quantized_matmul.shared_expert import _FP8_MAX

    mesh = _mesh()
    primaries = FP4_SHAPE["e_total"] // EP
    weights = _fp4_weights(mesh, 71, rhs_qb=512, **FP4_SHAPE)
    shard = NamedSharding(mesh, P(AXIS))
    repl = NamedSharding(mesh, P())
    if replicas:
        src = jnp.asarray(_replica_slot_source(primaries, replicas, EP))
        weights = tuple(
            jax.device_put(jnp.take(w, src, axis=0), shard) for w in weights
        )
    # 768: the chip-pair gate_up's window (shared_expert.PAIR_WIDTH); three of
    # them where the done hands the expert kernel its first slab
    # (plan_kernel.handover_fits).
    hidden, n = FP4_SHAPE["hidden"], 768 if logical is None else 3 * 768
    tokens = EP * rows
    rng = np.random.default_rng(73)

    def w(shape):
        raw = np.clip(rng.normal(0, 64, shape), -_FP8_MAX, _FP8_MAX)
        return jax.device_put(jnp.asarray(raw, jnp.float32).astype(FP8), repl)

    def scl(size):
        return jax.device_put(
            rng.uniform(0.5, 1.5, size).astype(np.float32) * 1e-3, repl
        )

    shared = (w((hidden, 2 * n)), scl(2 * n), w((n, hidden)), scl(hidden))
    x, _ = _inputs(
        mesh, 75, hidden=hidden, e_logical=FP4_SHAPE["e_total"], tokens=tokens
    )
    g = np.full((tokens, FP4_SHAPE["e_total"]), -np.inf, np.float32)
    for r in range(EP - busy, EP):
        for i in range(routed):
            row = r * rows + i
            g[row] = rng.normal(0, 1, FP4_SHAPE["e_total"])
            if i % 2:
                g[row, :primaries] += 8.0
    gating = jax.device_put(g, shard)
    common = dict(
        topk=TOPK, renormalize=True, mesh=mesh, capacity=CAPACITY,
        weight_format=WeightFormat.FP4, rhs_qb=512, sharded_plan=True,
        scoring_fn="sqrtsoftplus", routed_scaling_factor=2.5,
        act_fn="silu_and_mul_with_clamp", sc_prepush=2, tc_exchange=True,
        exchange_row_gather=True, table_kernel=True, exchange_tables=True,
        kernel_plan_tables=True, onehot_scale_slab=True,
        split_exchange=True, shared_expert=shared, shared_limit=10.0,
        shared_output_scale=1.5, replica_slots=replicas,
        shared_chip_pairs=mesh_chip_groups(mesh),
        logical_intermediate_size=logical,
    )  # fmt: skip

    def layer(x, gating, fused, done, handover):
        # Read when the layer is traced: (first gate half, the done's
        # dispatch window, visit 0's rows under the slab build).
        for knob, on in zip(
            ("DONE_STARTS_FIRST_GATE_HALF", "DONE_DISPATCHES", "EARLY_FIRST_ROWS"),
            handover,
        ):
            monkeypatch.setattr(pk, knob, on)
        return fused_ep_moe_push(
            x, *weights, gating, fused_pair_tables=fused, pair_kernel=fused,
            exchange_done_in_shared=done, **common,
        )  # fmt: skip

    run = jax.jit(layer, static_argnums=(2, 3, 4), compiler_options=_AS_SERVED)
    off = (False, False, False)
    want = np.asarray(run(x, gating, False, False, off))
    # Each handover arm's expert kernel name suffix, where the halves split.
    arms = {
        (True, False, False): "_w1p",
        (True, True, False): "_w1p_hd",
        (True, True, True): "_w1p_hd_er",
    }
    for fused, done, handover in [(True, False, off), (True, True, off)] + [
        (True, True, h) for h in arms
    ]:
        got = np.asarray(run(x, gating, fused, done, handover))
        assert np.isfinite(got.astype(np.float32)).all()
        np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
    # The handover applies where the halves are split, and only there.
    for handover, tag in arms.items():
        compiled = run.lower(x, gating, True, True, handover).compile().as_text()
        built = (
            re.search(re.escape(tag) + r"(_cs)?(_va)?(_pv)?[./]", compiled) is not None
        )
        assert built == (logical is not None)


@pytest.mark.parametrize("rows,live", [(10, 5), (10, 10), (20, 15)])
@pytest.mark.parametrize("busy", [1, 3, EP], ids=["one_busy", "three_busy", "all_busy"])
def test_draft_row_counts_run_at_the_decode_bucket_bit_exact(busy, rows, live):
    """A DSpark draft step's rows (block size x request bucket: 10, 20) are
    no decode bucket: decode_step_rows pads them to the next one, where the
    decode combine, the expert kernel's pair tables and the exchange done in
    the chip-pair shared gate_up serve the layer. The live rows' outputs
    equal the unpadded layer's (decode_combine off keeps the shard's rows
    as they come), bit for bit, at top-3 over 128 experts as the drafter
    routes."""
    from vllm_torchtpu.distributed.ep_mesh import mesh_chip_groups
    from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import (
        decode_step_rows,
    )
    from vllm_torchtpu.kernels.quantized_matmul.shared_expert import _FP8_MAX

    assert decode_step_rows(rows, singleton=True, decode_combine=True) > rows
    mesh = _mesh()
    shape = dict(FP4_SHAPE, e_total=128)
    weights = _fp4_weights(mesh, 81, rhs_qb=512, **shape)
    shard = NamedSharding(mesh, P(AXIS))
    repl = NamedSharding(mesh, P())
    hidden, n = shape["hidden"], 768
    tokens = EP * rows
    rng = np.random.default_rng(83)

    def w(shape):
        raw = np.clip(rng.normal(0, 64, shape), -_FP8_MAX, _FP8_MAX)
        return jax.device_put(jnp.asarray(raw, jnp.float32).astype(FP8), repl)

    def scl(size):
        return jax.device_put(
            rng.uniform(0.5, 1.5, size).astype(np.float32) * 1e-3, repl
        )

    shared = (w((hidden, 2 * n)), scl(2 * n), w((n, hidden)), scl(hidden))
    x, _ = _inputs(mesh, 85, hidden=hidden, e_logical=shape["e_total"], tokens=tokens)
    g = np.full((tokens, shape["e_total"]), -np.inf, np.float32)
    for r in range(EP - busy, EP):
        for i in range(live):
            g[r * rows + i] = rng.normal(0, 1, shape["e_total"])
    gating = jax.device_put(g, shard)
    common = dict(
        topk=3, renormalize=True, mesh=mesh, capacity=CAPACITY,
        weight_format=WeightFormat.FP4, rhs_qb=512, sharded_plan=True,
        scoring_fn="sqrtsoftplus", routed_scaling_factor=1.5,
        act_fn="silu_and_mul_with_clamp", sc_prepush=1, tc_exchange=True,
        exchange_row_gather=True, table_kernel=True, exchange_tables=True,
        kernel_plan_tables=True, onehot_scale_slab=True, pair_kernel=True,
        fused_pair_tables=True, exchange_done_in_shared=True,
        split_exchange=True, shared_expert=shared, shared_limit=10.0,
        shared_output_scale=1.5, shared_chip_pairs=mesh_chip_groups(mesh),
    )  # fmt: skip

    def layer(x, gating, decode_combine):
        return fused_ep_moe_push(
            x, *weights, gating, decode_combine=decode_combine, **common
        )

    run = jax.jit(layer, static_argnums=(2,), compiler_options=_AS_SERVED)
    want = np.asarray(run(x, gating, False))
    got = np.asarray(run(x, gating, True))
    assert got.shape == want.shape == (tokens, hidden)
    assert np.isfinite(got.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
    wrong = np.asarray(
        jax.jit(
            lambda x, g: fused_ep_moe_push(
                x, *_roll(weights), g, decode_combine=True, **common
            ),
            compiler_options=_AS_SERVED,
        )(x, gating)
    )
    live_rows = (g > -np.inf).any(axis=1)
    assert _rel(got[live_rows], wrong[live_rows]) > CONTROL_BOUND


@pytest.mark.parametrize("width", [384, 1029])
def test_tc_exchange_all_gather_equals_lax_all_gather(width):
    mesh = _mesh()
    fn = build_tc_exchange_all_gather(ep=EP, width=width)

    def local(p):
        flat = p.reshape(-1)
        tc = fn(flat, lax.axis_index(AXIS))
        xla = lax.all_gather(flat, AXIS, axis=0, tiled=True)
        return tc[None], xla[None]

    data = (jnp.arange(EP * width, dtype=jnp.int32) * 7 - 3).reshape(EP, width)
    tc, xla = jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=P(AXIS),
            out_specs=(P(AXIS), P(AXIS)),
            check_vma=False,
        )
    )(jax.device_put(data, NamedSharding(mesh, P(AXIS))))
    np.testing.assert_array_equal(np.asarray(tc), np.asarray(xla))
    np.testing.assert_array_equal(np.asarray(tc)[0], np.asarray(data).reshape(-1))


@pytest.mark.parametrize("fold", [False, True], ids=["plain", "fold"])
@pytest.mark.parametrize(
    "t_local,topk,n_valid",
    [(16, 6, None), (64, 6, None), (16, 3, None), (16, 6, 6), (16, 6, 12), (64, 6, 37)],
)
def test_decode_combine_matches_xla_epilogue(t_local, topk, n_valid, fold):
    """At decode sizes the combine is the one-pass kernel; it gives v2's XLA
    epilogue bit for bit, unwritten (NaN) mirror entries and repeated arrival
    rows included. With `n_valid`, the tokens past it and one before it route
    nowhere, as a bucket's padding does (weight 0, position past the arrivals,
    clamped onto an unwritten NaN row): the routed rows stay bit for bit, and
    the rest are the zeros the layer would make of them. With `fold` the
    kernel also scales and adds an addend exactly as those ops do compiled
    after it."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.kernel import (
        decode_combine_applies,
    )
    from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import (
        _combine_arrivals_fs,
        _fold,
    )
    from vllm_torchtpu.kernels.fused_moe.v2.layer import _combine_arrivals

    recv_rows, lane_blocks, sublanes, tile_m = 480, 40, 773, 128
    assert decode_combine_applies(t_local)
    rng = np.random.default_rng(t_local * 10 + topk)
    rows = rng.normal(0, 4, (recv_rows, lane_blocks, 128))
    rows[-1] = np.nan
    arrivals = jnp.asarray(rows, jnp.float32).astype(FP8)
    scales = rng.uniform(0.01, 2, (sublanes, tile_m)).astype(np.float32)
    scales[rng.random(scales.shape) < 0.3] = np.nan
    pos = rng.integers(0, recv_rows - 1, (t_local, topk), dtype=np.int32)
    mirror_pos = rng.integers(0, sublanes * tile_m, (t_local, topk), dtype=np.int32)
    finite = np.isfinite(scales.reshape(-1)[mirror_pos])
    mirror_pos = np.where(finite, mirror_pos, mirror_pos[finite][0])
    weights = rng.uniform(0, 1, (t_local, topk)).astype(np.float32)
    routes = np.ones(t_local, bool)
    if n_valid is not None:
        routes[n_valid:] = False
        routes[n_valid // 2] = False
        pos[~routes] = recv_rows + 5
        weights[~routes] = 0
    args = (arrivals, jnp.asarray(scales), jnp.asarray(pos), jnp.asarray(mirror_pos))
    args += (jnp.asarray(weights),)
    extra = ()
    if fold:
        addend = rng.normal(0, 1, (t_local, lane_blocks * 128))
        addend *= rng.choice([1e-39, 1e-3, 1.0, 40.0], addend.shape)
        extra = (jnp.asarray(routes), jnp.asarray(addend, jnp.bfloat16), 1.5)

    def fs(*a):
        routed = None if n_valid is None else jnp.asarray(routes)
        return _combine_arrivals_fs(*a, jnp.bfloat16, fold=extra or None, routes=routed)

    def xla(*a):
        out = _combine_arrivals(*a, jnp.bfloat16)
        if fold:
            return _fold(out, *extra)
        return jnp.where(jnp.asarray(routes)[:, None], out, jnp.zeros_like(out))

    got = jax.jit(fs, compiler_options=_AS_SERVED)(*args)
    want = jax.jit(xla, compiler_options=_AS_SERVED)(*args)
    assert np.isfinite(np.asarray(got, np.float32)).all()
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
    )


@pytest.mark.parametrize("fold", [False, True], ids=["plain", "fold"])
@pytest.mark.parametrize(
    "t_local,lane_blocks,topk",
    [(256, 40, 6), (320, 40, 6), (384, 40, 6), (256, 20, 6), (256, 4, 6), (320, 40, 3)],
)
def test_fs_combine_matches_xla_epilogue(t_local, lane_blocks, topk, fold):
    """At mixed-step sizes the combine is the pipelined fs kernel (an even
    and an odd block count, both chunk widths, hidden sizes that are not
    whole registers of lane blocks, a block's table slice that is not whole
    tiles at the drafter's top-3); it gives v2's XLA epilogue bit for bit,
    unwritten (NaN) mirror entries and repeated arrival rows included. With
    `fold` it also masks rows, scales and adds an addend exactly as those
    ops do compiled after it."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe.kernel import (
        decode_combine_applies,
        fs_combine_chunk,
    )
    from vllm_torchtpu.kernels.experimental.push_fused_moe.layer import (
        _combine_arrivals_fs,
        _fold,
    )
    from vllm_torchtpu.kernels.fused_moe.v2.layer import _combine_arrivals

    sublanes, tile_m = 97, 128
    recv_rows = t_local * topk + 512
    assert fs_combine_chunk(t_local, topk) and not decode_combine_applies(t_local)
    rng = np.random.default_rng(t_local + lane_blocks)
    arrivals = jnp.asarray(
        rng.normal(0, 4, (recv_rows, lane_blocks, 128)), jnp.float32
    ).astype(FP8)
    scales = rng.uniform(0.01, 2, (sublanes, tile_m)).astype(np.float32)
    scales[rng.random(scales.shape) < 0.3] = np.nan
    pos = rng.integers(0, recv_rows, (t_local, topk), dtype=np.int32)
    mirror_pos = rng.integers(0, sublanes * tile_m, (t_local, topk), dtype=np.int32)
    finite = np.isfinite(scales.reshape(-1)[mirror_pos])
    mirror_pos = np.where(finite, mirror_pos, mirror_pos[finite][0])
    weights = jnp.asarray(rng.uniform(0, 1, (t_local, topk)), jnp.float32)
    args = (arrivals, jnp.asarray(scales), jnp.asarray(pos), jnp.asarray(mirror_pos))
    extra = ()
    if fold:
        keep = jnp.asarray(rng.random(t_local) > 0.1)
        addend = rng.normal(0, 1, (t_local, lane_blocks * 128))
        addend *= rng.choice([1e-39, 1e-3, 1.0, 40.0], addend.shape)
        extra = (keep, jnp.asarray(addend, jnp.bfloat16), 1.5)

    def fs(*a):
        return _combine_arrivals_fs(*a, jnp.bfloat16, fold=extra or None)

    def xla(*a):
        out = _combine_arrivals(*a, jnp.bfloat16)
        return _fold(out, *extra) if fold else out

    got = jax.jit(fs, compiler_options=_AS_SERVED)(*args, weights)
    want = jax.jit(xla, compiler_options=_AS_SERVED)(*args, weights)
    assert np.isfinite(np.asarray(got, np.float32)).all()
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
    )


@pytest.mark.parametrize("rows", [256, 16], ids=["fs", "decode"])
def test_shared_add_inside_is_bit_exact(rows):
    """With `shared_output_scale` the layer returns shared + routed * scale
    (each op rounded, as the MoE runner computes it from the two outputs the
    layer returns without it), bit for bit: through the fs combine kernel at
    256 rows a shard and after the decode combine at 16."""
    from vllm_torchtpu.kernels.quantized_matmul.shared_expert import _FP8_MAX

    mesh = _mesh()
    weights = _fp4_weights(mesh, 41, rhs_qb=512, **FP4_SHAPE)
    hidden, n = FP4_SHAPE["hidden"], 256
    rng = np.random.default_rng(43)
    repl = NamedSharding(mesh, P())

    def w(shape):
        raw = np.clip(rng.normal(0, 64, shape), -_FP8_MAX, _FP8_MAX)
        return jax.device_put(jnp.asarray(raw, jnp.float32).astype(FP8), repl)

    def scl(size):
        return jax.device_put(
            rng.uniform(0.5, 1.5, size).astype(np.float32) * 1e-3, repl
        )

    shared = (w((hidden, 2 * n)), scl(2 * n), w((n, hidden)), scl(hidden))
    x, gating = _inputs(
        mesh, 47, hidden=hidden, e_logical=FP4_SHAPE["e_total"], tokens=EP * rows
    )
    # A row that routes nowhere is masked out of the routed output.
    gating = gating.at[::5].set(-jnp.inf)
    common = dict(
        topk=TOPK, renormalize=True, mesh=mesh, capacity=CAPACITY,
        weight_format=WeightFormat.FP4, rhs_qb=512, sharded_plan=True,
        scoring_fn="sqrtsoftplus", act_fn="silu_and_mul_with_clamp", sc_prepush=2,
        tc_exchange=True, shared_expert=shared, shared_limit=10.0,
    )  # fmt: skip

    def layer(x, gating, scale):
        return fused_ep_moe_push(
            x, *weights, gating, shared_output_scale=scale, **common
        )

    def runner(routed, shared_out):
        return shared_out + routed * jnp.asarray(1.5, routed.dtype)

    as_served = dict(static_argnums=2, compiler_options=_AS_SERVED)
    routed, shared_out = jax.jit(layer, **as_served)(x, gating, None)
    want = np.asarray(jax.jit(runner, compiler_options=_AS_SERVED)(routed, shared_out))
    got = np.asarray(jax.jit(layer, **as_served)(x, gating, 1.5))
    assert np.isfinite(got.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))


def test_tc_exchange_row_gather_equals_take():
    """The exchange kernel's row copy is rows[idx] (repeats and every row
    of the source included) and leaves the exchange itself unchanged."""
    mesh = _mesh()
    width, n_src, n = 384, 48, 96
    fn = build_tc_exchange_all_gather_rows(ep=EP, width=width, n_rows=n)

    def local(p, rows, idx):
        flat = p.reshape(-1)
        tc, got = fn(flat, lax.axis_index(AXIS), rows[0], idx.reshape(-1))
        xla = lax.all_gather(flat, AXIS, axis=0, tiled=True)
        return tc[None], xla[None], got[None]

    rng = np.random.default_rng(3)
    data = (jnp.arange(EP * width, dtype=jnp.int32) * 7 - 3).reshape(EP, width)
    rows = rng.normal(0, 1, (EP, n_src, 40, 128)).astype(np.float32)
    rows = jnp.asarray(rows).astype(jnp.float8_e4m3fn)
    idx = np.stack([rng.permutation(np.repeat(np.arange(n_src), 2)) for _ in range(EP)])
    shard = NamedSharding(mesh, P(AXIS))
    tc, xla, got = jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(AXIS),) * 3,
            out_specs=(P(AXIS),) * 3,
            check_vma=False,
        )
    )(
        jax.device_put(data, shard),
        jax.device_put(rows, shard),
        jax.device_put(jnp.asarray(idx, jnp.int32), shard),
    )
    np.testing.assert_array_equal(np.asarray(tc), np.asarray(xla))
    want = np.stack([np.asarray(rows[d])[idx[d]] for d in range(EP)])
    np.testing.assert_array_equal(np.asarray(got).view(np.uint8), want.view(np.uint8))


# The served DSv4.1-Flash expert dims (hidden 5120, inter 2560 holding a
# logical 2304, fp4 block-512 weights with row-padded flat scale tables) at
# the DP16 C768 per-shard shapes, on eight shards: the target layers' 25
# slots, 288 rows and top-6, and the drafter's 9 slots, 240 rows and top-3.
SERVED_HIDDEN, SERVED_INTER, SERVED_LOGICAL_INTER = 5120, 2560, 2304
SERVED_SHAPES = {"g25": (25, 288, 6), "g9": (9, 240, 3)}


def _served_fp4_weights(mesh, seed, *, e_total):
    """(w1, w2, w1_scale, w2_scale) in the served operand forms, generated on
    device (the host copy of the f32 masters would be tens of GB)."""
    from vllm_torchtpu.kernels.fused_moe.v2.host import fp4_scale_rows

    shard = NamedSharding(mesh, P(AXIS))
    hidden, inter, logical = SERVED_HIDDEN, SERVED_INTER, SERVED_LOGICAL_INTER

    def one(key, k, n):
        raw = jax.random.normal(key, (e_total, k, n), jnp.float32) * 0.1
        if k == inter:
            raw = jnp.where(jnp.arange(k)[None, :, None] < logical, raw, 0)
        else:
            col = jnp.arange(n) % inter
            raw = jnp.where(col[None, None, :] < logical, raw, 0)
        grouped = raw.reshape(e_total, k // 512, 512, n)
        scale = jnp.maximum(jnp.max(jnp.abs(grouped), axis=2) / 6, 1e-12)
        w = (grouped / scale[:, :, None, :]).reshape(e_total, k, n)
        rows = fp4_scale_rows(k, 512, padded=True)
        padded = jnp.zeros((e_total, rows, n), jnp.float32).at[:, : k // 512].set(scale)
        return w.astype(jnp.float4_e2m1fn), padded.reshape(e_total * rows, n)

    k1, k2 = jax.random.split(jax.random.key(seed))
    w1, s1 = jax.jit(lambda k: one(k, hidden, 2 * inter), out_shardings=(shard,) * 2)(
        k1
    )
    w2, s2 = jax.jit(lambda k: one(k, inter, hidden), out_shardings=(shard,) * 2)(k2)
    return w1, w2, s1, s2


@pytest.mark.parametrize("shape", sorted(SERVED_SHAPES))
def test_served_dims_program_knobs_are_bit_exact(shape):
    """The closing barrier, the tile-height ladder, the HBM result staging and
    the dispatch run-ahead change no arithmetic: every build matches the
    four-rung build with the barrier bit for bit at the served dims. A score
    bias makes a few experts hot, so visits span several tiles and every rung
    of each ladder serves some tail tile."""
    g_local, rows, topk = SERVED_SHAPES[shape]
    mesh = _mesh()
    e_total = EP * g_local
    weights = _served_fp4_weights(mesh, 61, e_total=e_total)
    x, gating = _inputs(
        mesh, 62, hidden=SERVED_HIDDEN, e_logical=e_total, tokens=EP * rows
    )
    bias = np.zeros(e_total, np.float32)
    bias[np.random.default_rng(63).choice(e_total, EP, replace=False)] = 3.0
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        score_bias=jax.device_put(bias, NamedSharding(mesh, P())),
        routed_scaling_factor=2.5,
        act_fn="silu_and_mul_with_clamp",
        logical_intermediate_size=SERVED_LOGICAL_INTER,
        sc_prepush=2,
        tc_exchange=True,
    )
    want = np.asarray(
        fused_ep_moe_push(x, *weights, gating, height_rungs_override=4, **common)
    )
    assert np.isfinite(want.astype(np.float32)).all()
    for kw in (
        dict(height_rungs_override=4, tail_barrier=False),
        dict(height_rungs_override=2),
        dict(height_rungs_override=1),
        dict(height_rungs_override=2, tail_barrier=False),
        dict(height_rungs_override=2, hbm_staging=True),
        dict(height_rungs_override=2, dispatch_ahead=3),
        dict(height_rungs_override=2, hbm_staging=True, dispatch_ahead=g_local),
    ):
        got = fused_ep_moe_push(x, *weights, gating, **kw, **common)
        np.testing.assert_array_equal(np.asarray(got), want, err_msg=str(kw))
    wrong = fused_ep_moe_push(
        x, *_roll(weights), gating, height_rungs_override=4, **common
    )
    assert _rel(wrong, want) > CONTROL_BOUND


def test_served_dims_decode_ladder_is_bit_exact():
    """A decode-sized step (16 rows a shard) takes the decode ladder and ships
    its tiles from VMEM whatever ladder the caller asks for (the other
    ladders' bits are test_served_dims_program_knobs_are_bit_exact's). Hot
    experts carry rows from every shard, so the 16- and 128-row bodies both
    run."""
    g_local, rows, topk = 48, 16, 6
    mesh = _mesh()
    e_total = EP * g_local
    weights = _served_fp4_weights(mesh, 111, e_total=e_total)
    x, gating = _inputs(
        mesh, 112, hidden=SERVED_HIDDEN, e_logical=e_total, tokens=EP * rows
    )
    gating = gating.at[1::3].set(-jnp.inf)  # padded rows route nowhere
    bias = np.zeros(e_total, np.float32)
    bias[np.random.default_rng(113).choice(e_total, 3, replace=False)] = 3.0
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        score_bias=jax.device_put(bias, NamedSharding(mesh, P())),
        routed_scaling_factor=2.5,
        act_fn="silu_and_mul_with_clamp",
        logical_intermediate_size=SERVED_LOGICAL_INTER,
        sc_prepush=2,
        tc_exchange=True,
        hbm_staging=True,
    )
    want = np.asarray(fused_ep_moe_push(x, *weights, gating, **common))
    assert np.isfinite(want.astype(np.float32)).all()

    def program(**kw):
        layer = functools.partial(fused_ep_moe_push, **common, **kw)
        return jax.jit(layer).lower(x, *weights, gating).as_text()

    decode_build = program()
    for rungs in (1, 2, 4, (32, 128)):
        assert program(height_rungs_override=rungs) == decode_build, rungs
    wrong = fused_ep_moe_push(x, *_roll(weights), gating, **common)
    assert _rel(wrong, want) > CONTROL_BOUND


@pytest.mark.parametrize("rows", [16, 64])
def test_served_dims_decode_rungs_are_bit_exact(monkeypatch, rows):
    """The decode build gives the same bits under any decode ladder, its top
    rung rolled or not: a row's arithmetic does not depend on the tile height
    it runs in or on where its output chunk lands. Hot experts carry 17-64
    rows (16 rows a shard) and 65-128 rows (64 rows a shard), so the 64- and
    128-row bodies both run; the rolled body is the small (16-row) decode
    build's, so the threshold is raised to cover 64 rows a shard too."""
    from vllm_torchtpu.kernels.experimental.push_fused_moe import layer

    g_local, topk = 48, 6
    mesh = _mesh()
    e_total = EP * g_local
    weights = _served_fp4_weights(mesh, 121, e_total=e_total)
    x, gating = _inputs(
        mesh, 122, hidden=SERVED_HIDDEN, e_logical=e_total, tokens=EP * rows
    )
    gating = gating.at[1::3].set(-jnp.inf)  # padded rows route nowhere
    bias = np.zeros(e_total, np.float32)
    bias[np.random.default_rng(123).choice(e_total, 18, replace=False)] = 3.0
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        score_bias=jax.device_put(bias, NamedSharding(mesh, P())),
        routed_scaling_factor=2.5,
        act_fn="silu_and_mul_with_clamp",
        logical_intermediate_size=SERVED_LOGICAL_INTER,
        sc_prepush=2,
        tc_exchange=True,
    )
    want = np.asarray(fused_ep_moe_push(x, *weights, gating, **common))
    assert np.isfinite(want.astype(np.float32)).all()
    for rungs, rolled in (
        ((16, 128), False),
        ((16, 64, 128), False),
        ((32, 128), True),
        ((128,), True),
    ):
        monkeypatch.setattr(layer, "SMALL_DECODE_PUSH_TOKENS", 64)
        monkeypatch.setattr(layer, "SMALL_DECODE_HEIGHT_RUNGS", rungs)
        monkeypatch.setattr(layer, "DECODE_HEIGHT_RUNGS", rungs)
        monkeypatch.setattr(layer, "SMALL_DECODE_ROLL_TOP_RUNG", rolled)
        got = fused_ep_moe_push(x, *weights, gating, **common)
        np.testing.assert_array_equal(
            np.asarray(got), want, err_msg=f"{rungs} rolled={rolled}"
        )
    wrong = fused_ep_moe_push(x, *_roll(weights), gating, **common)
    assert _rel(wrong, want) > CONTROL_BOUND


# The MoE-front switches change no arithmetic.
FRONT_SWITCHES = (
    "matmul_scale_repeat",
    "exchange_row_gather",
    "bf16_sort_counts",
    "slim_prepush_barrier",
    "fused_dispatch_meta",
    "table_kernel",
    "exchange_row_gather+table_kernel+exchange_tables",
    "table_kernel+kernel_plan_tables",
    "exchange_row_gather+table_kernel+exchange_tables+light_prepush",
    "table_kernel+kernel_plan_tables+light_prepush",
    "exchange_row_gather+table_kernel+exchange_tables+light_prepush=2",
    "exchange_row_gather+table_kernel+exchange_tables+single_barrier",
    "single_barrier",
)


@pytest.mark.parametrize("switch", FRONT_SWITCHES)
@pytest.mark.parametrize("shape", sorted(SERVED_SHAPES))
def test_served_dims_front_switches_are_bit_exact(shape, switch):
    """Each front switch gives the default layer's output bit for bit at the
    served dims, with the served exchange and pre-push."""
    g_local, rows, topk = SERVED_SHAPES[shape]
    mesh = _mesh()
    e_total = EP * g_local
    weights = _served_fp4_weights(mesh, 71, e_total=e_total)
    x, gating = _inputs(
        mesh, 72, hidden=SERVED_HIDDEN, e_logical=e_total, tokens=EP * rows
    )
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        routed_scaling_factor=2.5,
        act_fn="silu_and_mul_with_clamp",
        logical_intermediate_size=SERVED_LOGICAL_INTER,
        sc_prepush=2,
        tc_exchange=True,
    )
    want = np.asarray(fused_ep_moe_push(x, *weights, gating, **common))
    assert np.isfinite(want.astype(np.float32)).all()
    on = {
        name: int(value) if value else True
        for name, _, value in (item.partition("=") for item in switch.split("+"))
    }
    got = fused_ep_moe_push(x, *weights, gating, **on, **common)
    np.testing.assert_array_equal(np.asarray(got), want)
    wrong = fused_ep_moe_push(x, *_roll(weights), gating, **common)
    assert _rel(wrong, want) > CONTROL_BOUND


def _shared_expert_weights(mesh, seed):
    """A per-channel FP8 shared expert at the served dims, replicated."""
    from vllm_torchtpu.kernels.quantized_matmul.shared_expert import _FP8_MAX

    rng = np.random.default_rng(seed)
    repl = NamedSharding(mesh, P())
    k, n = SERVED_HIDDEN, SERVED_LOGICAL_INTER

    def w(shape):
        raw = np.clip(rng.normal(0, 64, shape), -_FP8_MAX, _FP8_MAX)
        return jax.device_put(jnp.asarray(raw, jnp.float32).astype(FP8), repl)

    def s(size):
        return jax.device_put(
            rng.uniform(0.5, 1.5, size).astype(np.float32) * 1e-3, repl
        )

    return w((k, 2 * n)), s(2 * n), w((n, k)), s(k)


# The served program is compiled through torch_tpu, which keeps the bf16
# roundings between fused elementwise ops; compile these the same way.
_AS_SERVED = {"xla_allow_excess_precision": False}


@pytest.mark.parametrize("shape", sorted(SERVED_SHAPES))
def test_served_dims_shared_expert_inside_is_bit_exact(shape):
    """With the shared expert inside the layer, the routed output is the
    layer's without it bit for bit, and the shared output is the standalone
    shared expert's on each shard's rows (the fused kernel at g25's 288 rows,
    the unfused ops at the drafter's 240)."""
    from vllm_torchtpu.kernels.quantized_matmul.shared_expert import fp8_swiglu_mlp

    g_local, rows, topk = SERVED_SHAPES[shape]
    mesh = _mesh()
    e_total = EP * g_local
    weights = _served_fp4_weights(mesh, 81, e_total=e_total)
    x, gating = _inputs(
        mesh, 82, hidden=SERVED_HIDDEN, e_logical=e_total, tokens=EP * rows
    )
    shared = _shared_expert_weights(mesh, 83)
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        routed_scaling_factor=2.5,
        act_fn="silu_and_mul_with_clamp",
        logical_intermediate_size=SERVED_LOGICAL_INTER,
        sc_prepush=2,
        tc_exchange=True,
    )

    def layer(x, gating, *operands):
        kw = dict(shared_expert=operands, shared_limit=10.0) if operands else {}
        return fused_ep_moe_push(x, *weights, gating, **kw, **common)

    want = np.asarray(jax.jit(layer, compiler_options=_AS_SERVED)(x, gating))
    routed, got_shared = jax.jit(layer, compiler_options=_AS_SERVED)(x, gating, *shared)
    np.testing.assert_array_equal(np.asarray(routed), want)
    want_shared = jax.jit(
        jax.shard_map(
            lambda xl, *w: fp8_swiglu_mlp(xl, *w, limit=10.0),
            mesh=mesh,
            in_specs=(P(AXIS),) + (P(),) * 4,
            out_specs=P(AXIS),
            check_vma=False,
        ),
        compiler_options=_AS_SERVED,
    )(x, *shared)
    got_shared = np.asarray(got_shared)
    assert np.isfinite(got_shared.astype(np.float32)).all()
    np.testing.assert_array_equal(
        got_shared.view(np.uint16), np.asarray(want_shared).view(np.uint16)
    )


# (g_local, rows per shard, top-k): the drafter's 240 rows and a decode step
# of the 48-slot target layer, both on the shared expert's unfused path.
SPLIT_SHAPES = {"g9": (9, 240, 3), "g48_decode": (48, 16, 6)}


@pytest.mark.parametrize("shape", sorted(SPLIT_SHAPES))
def test_served_dims_split_exchange_is_bit_exact(shape):
    """Splitting the exchange-tables kernel around the shared expert's gate_up
    projection changes no arithmetic: routed and shared outputs match the
    unsplit layer bit for bit."""
    g_local, rows, topk = SPLIT_SHAPES[shape]
    mesh = _mesh()
    e_total = EP * g_local
    weights = _served_fp4_weights(mesh, 91, e_total=e_total)
    x, gating = _inputs(
        mesh, 92, hidden=SERVED_HIDDEN, e_logical=e_total, tokens=EP * rows
    )
    shared = _shared_expert_weights(mesh, 93)
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        routed_scaling_factor=2.5,
        act_fn="silu_and_mul_with_clamp",
        logical_intermediate_size=SERVED_LOGICAL_INTER,
        sc_prepush=2,
        tc_exchange=True,
        exchange_row_gather=True,
        table_kernel=True,
        exchange_tables=True,
        kernel_plan_tables=True,
        light_prepush=2,
        single_barrier=True,
        shared_expert=shared,
        shared_limit=10.0,
    )

    def layer(x, gating, split):
        return fused_ep_moe_push(x, *weights, gating, split_exchange=split, **common)

    outs = [
        [
            np.asarray(o)
            for o in jax.jit(layer, static_argnums=2, compiler_options=_AS_SERVED)(
                x, gating, split
            )
        ]
        for split in (False, True)
    ]
    for want, got in zip(*outs):
        assert np.isfinite(got.astype(np.float32)).all()
        np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))


def test_served_dims_wide_pair_kernel_is_bit_exact():
    """The mixed step's per-pair tables and local sort from the two wide pair
    kernels change no arithmetic: at the served 48-slot layer with 1024 rows a
    shard, a few hot experts and padded rows routed nowhere, routed and
    shared outputs match the XLA tables' bit for bit."""
    g_local, rows, topk = 48, 1024, 6
    mesh = _mesh()
    e_total = EP * g_local
    weights = _served_fp4_weights(mesh, 101, e_total=e_total)
    x, gating = _inputs(
        mesh, 102, hidden=SERVED_HIDDEN, e_logical=e_total, tokens=EP * rows
    )
    rng = np.random.default_rng(103)
    pad = np.zeros((EP * rows, 1), bool)
    pad[rng.random(EP * rows) < 0.05] = True
    gating = jnp.where(jnp.asarray(pad), -jnp.inf, gating)
    bias = np.zeros(e_total, np.float32)
    bias[rng.choice(e_total, EP, replace=False)] = 3.0
    shared = _shared_expert_weights(mesh, 104)
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        score_bias=jax.device_put(bias, NamedSharding(mesh, P())),
        routed_scaling_factor=1.5,
        act_fn="silu_and_mul_with_clamp",
        logical_intermediate_size=SERVED_LOGICAL_INTER,
        sc_prepush=2,
        tc_exchange=True,
        exchange_row_gather=True,
        table_kernel=True,
        exchange_tables=True,
        kernel_plan_tables=True,
        light_prepush=2,
        single_barrier=True,
        split_exchange=True,
        early_scale_scatter=2,
        pair_kernel=True,
        shared_expert=shared,
        shared_limit=10.0,
    )

    # The weights are operands, not constants captured by the trace.
    def layer(x, gating, weights, wide):
        return fused_ep_moe_push(x, *weights, gating, wide_pair_kernel=wide, **common)

    outs = [
        [
            np.asarray(o)
            for o in jax.jit(layer, static_argnums=3, compiler_options=_AS_SERVED)(
                x, gating, weights, wide
            )
        ]
        for wide in (False, True)
    ]
    for want, got in zip(*outs):
        assert np.isfinite(got.astype(np.float32)).all()
        np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("rows", [16, 32])
@pytest.mark.parametrize("busy", [1, 3, EP], ids=["one_busy", "three_busy", "all_busy"])
def test_served_dims_staged_shared_down_is_bit_exact(busy, rows, monkeypatch):
    """At the served decode layer (48 experts a shard, the trimmed four-bit
    expert weights, the chip-pair shared expert running the exchange's done
    and handing the expert kernel its first slab) the shared expert's down
    weight copied into the expert kernel's slot 1 and read there
    (kernel.DONE_STAGES_SHARED_DOWN) gives the layer's output bit for bit."""
    from vllm_torchtpu.distributed.ep_mesh import mesh_chip_groups
    from vllm_torchtpu.kernels.experimental.push_fused_moe import kernel as pk

    g_local, topk = 48, 6
    mesh = _mesh()
    e_total = EP * g_local
    weights = _served_fp4_weights(mesh, 131, e_total=e_total)
    tokens = EP * rows
    x, _ = _inputs(mesh, 132, hidden=SERVED_HIDDEN, e_logical=e_total, tokens=tokens)
    rng = np.random.default_rng(133)
    g = np.full((tokens, e_total), -np.inf, np.float32)
    for r in range(EP - busy, EP):
        g[r * rows : r * rows + 6] = rng.normal(0, 1, (6, e_total))
    gating = jax.device_put(g, NamedSharding(mesh, P(AXIS)))
    common = dict(
        topk=topk, renormalize=True, mesh=mesh, capacity=CAPACITY,
        weight_format=WeightFormat.FP4, rhs_qb=512, sharded_plan=True,
        scoring_fn="sqrtsoftplus", routed_scaling_factor=1.5,
        act_fn="silu_and_mul_with_clamp", sc_prepush=2, tc_exchange=True,
        exchange_row_gather=True, table_kernel=True, exchange_tables=True,
        kernel_plan_tables=True, onehot_scale_slab=True, light_prepush=2,
        single_barrier=True, split_exchange=True, fused_pair_tables=True,
        pair_kernel=True, exchange_done_in_shared=True,
        shared_expert=_shared_expert_weights(mesh, 134), shared_limit=10.0,
        shared_output_scale=1.5, shared_chip_pairs=mesh_chip_groups(mesh),
        logical_intermediate_size=SERVED_LOGICAL_INTER,
    )  # fmt: skip

    def layer(x, gating, weights, staged):
        # Read when the layer is traced.
        monkeypatch.setattr(pk, "DONE_STAGES_SHARED_DOWN", staged)
        return fused_ep_moe_push(x, *weights, gating, **common)

    run = jax.jit(layer, static_argnums=3, compiler_options=_AS_SERVED)
    want, got = (
        np.asarray(run(x, gating, weights, staged)) for staged in (False, True)
    )
    assert np.isfinite(got.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
    for staged in (False, True):
        compiled = run.lower(x, gating, weights, staged).compile().as_text()
        assert ("fp8_down_resident" in compiled) == staged


@pytest.mark.parametrize("rows", [16, 32])
@pytest.mark.parametrize(
    "busy,live",
    [(1, 6), (3, 6), (EP, 6), (EP, None)],
    ids=["one_busy", "three_busy", "all_busy", "all_rows"],
)
def test_served_dims_combine_tables_in_smem_are_bit_exact(
    busy, live, rows, monkeypatch
):
    """At the served decode layer the expert kernel handing the decode
    combine its packed table, routing weights and keep flags in SMEM
    (kernel.COMBINE_TABLES_IN_SMEM), with the arrivals in HBM or in VMEM
    (kernel.COMBINE_ARRIVALS_IN_VMEM), and the routing exchange's start
    building the routing payload itself (plan_kernel.ROUTE_IN_EXCHANGE_START)
    give the layer's output bit for bit, the bucket's padding rows (keep 0)
    included. `live` None routes every row
    of the bucket, which fills the arrival buffer to near its tight bound
    (one ROWBLK pad per receiving expert)."""
    from vllm_torchtpu.distributed.ep_mesh import mesh_chip_groups
    from vllm_torchtpu.kernels.experimental.push_fused_moe import kernel as pk
    from vllm_torchtpu.kernels.experimental.push_fused_moe import plan_kernel

    g_local, topk = 48, 6
    mesh = _mesh()
    e_total = EP * g_local
    weights = _served_fp4_weights(mesh, 141, e_total=e_total)
    tokens = EP * rows
    x, _ = _inputs(mesh, 142, hidden=SERVED_HIDDEN, e_logical=e_total, tokens=tokens)
    rng = np.random.default_rng(143)
    g = np.full((tokens, e_total), -np.inf, np.float32)
    live = rows if live is None else live
    for r in range(EP - busy, EP):
        g[r * rows : r * rows + live] = rng.normal(0, 1, (live, e_total))
    gating = jax.device_put(g, NamedSharding(mesh, P(AXIS)))
    common = dict(
        topk=topk, renormalize=True, mesh=mesh, capacity=CAPACITY,
        weight_format=WeightFormat.FP4, rhs_qb=512, sharded_plan=True,
        scoring_fn="sqrtsoftplus", routed_scaling_factor=1.5,
        act_fn="silu_and_mul_with_clamp", sc_prepush=2, tc_exchange=True,
        exchange_row_gather=True, table_kernel=True, exchange_tables=True,
        kernel_plan_tables=True, onehot_scale_slab=True, light_prepush=2,
        single_barrier=True, split_exchange=True, fused_pair_tables=True,
        pair_kernel=True, exchange_done_in_shared=True, decode_combine=True,
        shared_expert=_shared_expert_weights(mesh, 144), shared_limit=10.0,
        shared_output_scale=1.5, shared_chip_pairs=mesh_chip_groups(mesh),
        logical_intermediate_size=SERVED_LOGICAL_INTER,
    )  # fmt: skip

    def layer(x, gating, weights, smem, vmem, route):
        # Read when the layer is traced.
        monkeypatch.setattr(pk, "COMBINE_TABLES_IN_SMEM", smem)
        monkeypatch.setattr(pk, "COMBINE_ARRIVALS_IN_VMEM", vmem)
        monkeypatch.setattr(plan_kernel, "ROUTE_IN_EXCHANGE_START", route)
        return fused_ep_moe_push(x, *weights, gating, **common)

    run = jax.jit(layer, static_argnums=(3, 4, 5), compiler_options=_AS_SERVED)
    want = np.asarray(run(x, gating, weights, False, False, False))
    for knobs in [(True, False, False), (True, True, False), (False, False, True)]:
        got = np.asarray(run(x, gating, weights, *knobs))
        assert np.isfinite(got.astype(np.float32)).all()
        np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
        compiled = run.lower(x, gating, weights, *knobs).compile().as_text()
        smem, vmem, route = knobs
        tag = ("_pk_sm" if smem else "_pk") + ("_va" if vmem else "")
        assert re.search(f"moe_combine_decode_t{rows}_k6_add{tag}[./]", compiled)
        assert ("_start_rt_ds" in compiled) == route


@pytest.mark.parametrize("sc_prepush,dispatch_ahead", [(2, 1), (2, 25), (1, 25)])
def test_served_dims_own_rows_direct_is_bit_exact(sc_prepush, dispatch_ahead):
    """Reading a shard's own rows from the sorted rows and writing its own
    results from VMEM into the arrival buffer (1024 rows a shard: the staged
    prefill build) changes no arithmetic: with hot experts whose own runs span
    several tiles and padded rows routed nowhere, the output matches the
    HBM-to-HBM copies bit for bit."""
    g_local, rows, topk = 48, 1024, 6
    mesh = _mesh()
    e_total = EP * g_local
    weights = _served_fp4_weights(mesh, 121, e_total=e_total)
    x, gating = _inputs(
        mesh, 122, hidden=SERVED_HIDDEN, e_logical=e_total, tokens=EP * rows
    )
    rng = np.random.default_rng(123)
    pad = np.zeros((EP * rows, 1), bool)
    pad[rng.random(EP * rows) < 0.05] = True
    gating = jnp.where(jnp.asarray(pad), -jnp.inf, gating)
    bias = np.zeros(e_total, np.float32)
    bias[rng.choice(e_total, EP, replace=False)] = 3.0
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        score_bias=jax.device_put(bias, NamedSharding(mesh, P())),
        routed_scaling_factor=1.5,
        act_fn="silu_and_mul_with_clamp",
        logical_intermediate_size=SERVED_LOGICAL_INTER,
        sc_prepush=sc_prepush,
        tc_exchange=True,
        hbm_staging=True,
        dispatch_ahead=dispatch_ahead,
    )

    def layer(x, gating, weights, own):
        return fused_ep_moe_push(x, *weights, gating, own_rows_direct=own, **common)

    run = jax.jit(layer, static_argnums=3, compiler_options=_AS_SERVED)
    want = np.asarray(run(x, gating, weights, False))
    got = np.asarray(run(x, gating, weights, True))
    assert np.isfinite(got.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("wide", [False, True])
def test_served_dims_shared_row_copies_are_bit_exact(wide):
    """Copying the exchange's sorted rows inside the fused shared expert
    (1024 rows a shard: the prefill bucket where that kernel runs) changes no
    arithmetic: with padded rows routed nowhere and a few hot experts, routed
    and shared outputs match the exchange kernel's copies bit for bit, in
    both row-map forms (the local sort's, and the wide pair kernel's)."""
    g_local, rows, topk = 48, 1024, 6
    mesh = _mesh()
    e_total = EP * g_local
    weights = _served_fp4_weights(mesh, 111, e_total=e_total)
    x, gating = _inputs(
        mesh, 112, hidden=SERVED_HIDDEN, e_logical=e_total, tokens=EP * rows
    )
    rng = np.random.default_rng(113)
    pad = np.zeros((EP * rows, 1), bool)
    pad[rng.random(EP * rows) < 0.05] = True
    gating = jnp.where(jnp.asarray(pad), -jnp.inf, gating)
    bias = np.zeros(e_total, np.float32)
    bias[rng.choice(e_total, EP, replace=False)] = 3.0
    shared = _shared_expert_weights(mesh, 114)
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        score_bias=jax.device_put(bias, NamedSharding(mesh, P())),
        routed_scaling_factor=1.5,
        act_fn="silu_and_mul_with_clamp",
        logical_intermediate_size=SERVED_LOGICAL_INTER,
        sc_prepush=2,
        tc_exchange=True,
        exchange_row_gather=True,
        table_kernel=True,
        exchange_tables=True,
        kernel_plan_tables=True,
        light_prepush=2,
        single_barrier=True,
        split_exchange=True,
        early_scale_scatter=2,
        pair_kernel=True,
        wide_pair_kernel=wide,
        shared_expert=shared,
        shared_limit=10.0,
    )

    def layer(x, gating, weights, in_shared):
        return fused_ep_moe_push(
            x, *weights, gating, shared_row_copies=in_shared, **common
        )

    outs = [
        [
            np.asarray(o)
            for o in jax.jit(layer, static_argnums=3, compiler_options=_AS_SERVED)(
                x, gating, weights, in_shared
            )
        ]
        for in_shared in (False, True)
    ]
    for want, got in zip(*outs):
        assert np.isfinite(got.astype(np.float32)).all()
        np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))


def _assert_served_dims_toggle_is_bit_exact(seed, wide, toggle, rows=1024, **fixed):
    """fused_ep_moe_push at `rows` rows a shard (the fused shared expert
    copying the sorted rows, the rowquant kernel, and the `fixed` options)
    with `toggle` off and on: routed and shared outputs bit for bit, with
    padded rows routed nowhere and a few hot experts."""
    g_local, topk = 48, 6
    mesh = _mesh()
    e_total = EP * g_local
    weights = _served_fp4_weights(mesh, seed, e_total=e_total)
    x, gating = _inputs(
        mesh, seed + 1, hidden=SERVED_HIDDEN, e_logical=e_total, tokens=EP * rows
    )
    rng = np.random.default_rng(seed + 2)
    pad = np.zeros((EP * rows, 1), bool)
    pad[rng.random(EP * rows) < 0.05] = True
    gating = jnp.where(jnp.asarray(pad), -jnp.inf, gating)
    bias = np.zeros(e_total, np.float32)
    bias[rng.choice(e_total, EP, replace=False)] = 3.0
    shared = _shared_expert_weights(mesh, seed + 3)
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        score_bias=jax.device_put(bias, NamedSharding(mesh, P())),
        routed_scaling_factor=1.5,
        act_fn="silu_and_mul_with_clamp",
        logical_intermediate_size=SERVED_LOGICAL_INTER,
        sc_prepush=2,
        tc_exchange=True,
        exchange_row_gather=True,
        table_kernel=True,
        exchange_tables=True,
        kernel_plan_tables=True,
        light_prepush=2,
        single_barrier=True,
        split_exchange=True,
        early_scale_scatter=2,
        pair_kernel=True,
        wide_pair_kernel=wide,
        shared_expert=shared,
        shared_limit=10.0,
        shared_row_copies=True,
        rowquant_kernel=True,
        **fixed,
    )

    def layer(x, gating, weights, on):
        return fused_ep_moe_push(x, *weights, gating, **{toggle: on}, **common)

    outs = [
        [
            np.asarray(o)
            for o in jax.jit(layer, static_argnums=3, compiler_options=_AS_SERVED)(
                x, gating, weights, on
            )
        ]
        for on in (False, True)
    ]
    for want, got in zip(*outs):
        assert np.isfinite(got.astype(np.float32)).all()
        np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("wide", [False, True])
def test_served_dims_shared_prequant_is_bit_exact(wide):
    """The shared expert reading the rows the rowquant kernel quantized for it
    (shared_prequant) changes no arithmetic."""
    _assert_served_dims_toggle_is_bit_exact(121, wide, "shared_prequant")


@pytest.mark.parametrize("wide", [False, True])
def test_served_dims_prefill_ladder_is_bit_exact(wide):
    """The prefill build's 32/64/128 tile heights (prefill_ladder) change no
    arithmetic: hot experts take tiles of every height, light ones the 32-row
    body."""
    _assert_served_dims_toggle_is_bit_exact(131, wide, "prefill_ladder")


@pytest.mark.parametrize(
    "wide,rows", [(False, 1024), (True, 1024), (False, 512), (False, 288)]
)
def test_served_dims_shared_down_in_kernel_is_bit_exact(wide, rows):
    """The expert kernel running the shared expert's down projection after
    its visits (shared_down_in_kernel) changes no arithmetic, at every bucket
    the fused shared expert has a tuning for."""
    _assert_served_dims_toggle_is_bit_exact(
        141, wide, "shared_down_in_kernel", rows=rows, shared_prequant=True
    )


def _trim(weights):
    """The served weights trimmed to the logical intermediate: each gate/up
    half of w1 and the rows of w2 cut to 2304 (v2 host.kernel_intermediate);
    the scales keep the padded width."""
    w1, w2, s1, s2 = weights
    inter, logical = SERVED_INTER, SERVED_LOGICAL_INTER
    shard = w1.sharding

    def cut(w1, w2):
        gate_up = (w1[..., :logical], w1[..., inter : inter + logical])
        return jnp.concatenate(gate_up, axis=-1), w2[:, :logical]

    w1t, w2t = jax.jit(cut, out_shardings=(shard, shard))(w1, w2)
    assert w1t.shape[-1] == 2 * logical and w2t.shape[1] == logical
    return w1t, w2t, s1, s2


@pytest.mark.parametrize(
    "layer,g_local,rows",
    [("push", 48, 16), ("push", 25, 288), ("v2", 25, 288)],
    ids=["push_decode", "push_g25", "v2_g25"],
)
def test_served_dims_trimmed_weights_are_bit_exact(layer, g_local, rows):
    """Weights stored without the intermediate padding give the padded
    weights' output bit for bit: the kernels copy the same live columns and
    rows into the same padded weight slots. Hot experts and padded rows
    routed nowhere; the rotated trimmed weights are the control."""
    mesh = _mesh()
    e_total = EP * g_local
    padded = _served_fp4_weights(mesh, 131, e_total=e_total)
    trimmed = _trim(padded)
    x, gating = _inputs(
        mesh, 132, hidden=SERVED_HIDDEN, e_logical=e_total, tokens=EP * rows
    )
    gating = gating.at[1::5].set(-jnp.inf)
    bias = np.zeros(e_total, np.float32)
    bias[np.random.default_rng(133).choice(e_total, 3, replace=False)] = 3.0
    common = dict(
        topk=6,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        score_bias=jax.device_put(bias, NamedSharding(mesh, P())),
        routed_scaling_factor=1.5,
        act_fn="silu_and_mul_with_clamp",
        logical_intermediate_size=SERVED_LOGICAL_INTER,
    )
    if layer == "push":
        fn = fused_ep_moe_push
        common.update(sc_prepush=2, tc_exchange=True, hbm_staging=rows > 64)
    else:
        fn = fused_ep_moe_v2
    want = np.asarray(fn(x, *padded, gating, **common))
    got = np.asarray(fn(x, *trimmed, gating, **common))
    assert np.isfinite(got.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
    wrong = fn(x, *_roll(trimmed), gating, **common)
    assert _rel(wrong, want) > CONTROL_BOUND
