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
"""Device tests for the fused expert-parallel MoE kernel, in pure JAX.

``fused_ep_moe_v2`` is the whole MoE layer: it routes, quantizes, dispatches
the routed rows over the expert-parallel mesh axis, runs the expert FFN and
combines the arrivals back onto the tokens that asked for them. So the only
useful gate is the layer's output against a plain dense reference -- softmax
router, top-k, per-expert dense matmuls, weighted sum -- computed over the
same weights with no fp8 transport anywhere.

The reference and the tolerances are the ones the kernel was originally
validated against: a dense ``ref_moe``, and its two bands -- a batch-wide
relative L2 and a worst-single-token relative L2. The reference here is the
same arithmetic spread over the expert axis rather than replicated, which is
what makes the 512-expert served shape affordable to check at all.

The mesh axis carries the name the kernel body reads
(``vllm_torchtpu.kernels.fused_moe.v2.AXIS``, "d") rather than a name of this
test's choosing; ``test_the_mesh_axis_name_is_the_one_the_kernel_reads`` pins
that constraint, which the layer's own signature does not state.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.fused_moe.v2 import (
    AXIS,
    WeightFormat,
    fused_ep_moe_v2,
    host,
    kernel,
    layer,
)

pytestmark = pytest.mark.multichip


@pytest.fixture(scope="module", autouse=True)
def _require_eight_devices():
    """Skip the module unless this host really has the eight-way slice.

    A fixture rather than a `skipif`, because a `skipif` is evaluated while
    pytest IMPORTS the module -- during collection, before markers deselect
    anything -- and `jax.device_count()` builds the PJRT client to answer.
    libtpu is process-exclusive, so a client built in the pytest parent locks
    every child out: `tests/conftest.py` puts vLLM workers in SPAWNED
    processes, and they all die with "pjrt client not initialized". Merely
    collecting this file was enough to take down every engine-starting test in
    the same pytest run, whether or not any test here was selected.

    A fixture runs at setup, after `-m` deselection, so on a host that is not
    the eight-chip agent nothing here touches the accelerator at all.
    """
    if jax.device_count() < 8:
        pytest.skip(
            "the fused EP MoE kernel is an eight-way expert-parallel "
            "collective and this host reports fewer than 8 JAX "
            "devices"
        )


# The expert-parallel width, and the tile height the serving adapter passes
# the kernel as its capacity (moe_fused_ep._TILE_M upstream).
EP = 8
CAPACITY = 128

FP8 = jnp.float8_e4m3fn

# The small structurally-complete shape: expert count divisible by the shard
# count, hidden a whole number of 128-lane blocks, intermediate over one.
SMALL = dict(hidden=512, inter=256, e_total=32, topk=4, tokens=256)

# Qwen3.5-397B's MoE block, which is also the served geometry the kernel was
# written for: 512 experts over 8 shards is 64 local experts a shard.
PROD = dict(hidden=4096, inter=1024, e_total=512, topk=10)
PROD_TOKENS = (2048, 16384)

# How far the layer may sit from the dense reference, as a batch-wide
# relative L2 and as the worst single token's. Taken from the kernel's own
# suite, where they are stated against an fp8 wire: the routed rows travel
# between shards quantized to e4m3 with one scale a row, and the intermediate
# is requantized the same way, so the band is the transport's and not the
# expert weights'. Measured on this host, as (batch, worst token): small fp8
# 0.0534/0.0636, T=2048 0.0540/0.0583, T=16384 0.0540/0.0615. The worst token
# clears the batch band on the small shape, which is what the second bound is
# for -- 256 tokens leave one unlucky row nowhere to hide.
FP8_RELATIVE_BOUND = 0.06
FP8_TOKEN_BOUND = 0.075

# The unquantized weight format quantizes nothing -- no fp8 rows, no fp8 wire
# -- so what is left is bf16 rounding in the matmuls and in the intermediate.
# Measured 0.00233/0.00261 on the small shape; the band is an order of
# magnitude under the fp8 one, which is the point of stating it separately.
BF16_RELATIVE_BOUND = 0.01
BF16_TOKEN_BOUND = 0.01

# How much further a reference computed over rotated experts has to sit than
# the reference itself, so that a band this wide still means something: a
# layer that routed to the wrong experts would not clear it. The kernel's own
# suite uses the same control and the same factor.
ROTATED_CONTROL_FACTOR = 10


def _mesh():
    """The single-axis expert-parallel mesh, over the first eight devices."""
    return Mesh(np.asarray(jax.devices()[:EP]), axis_names=(AXIS,))


def _make_weights(mesh, seed, *, hidden, inter, e_total, weight_format):
    """(w1, w2, w1_scale, w2_scale) as global arrays sharded on the experts.

    Built a shard at a time rather than on one device and handed out: the
    served shape's f32 draw is 17GB where its fp8 form is 6.4GB, and only the
    latter has to exist at once. fp8 scales are per output channel, taken
    along each matmul's contraction axis, which is the layout the kernel
    takes: w1_scale [E, 2 * inter], w2_scale [E, hidden].
    """
    (axis,) = mesh.axis_names
    g_local = e_total // mesh.shape[axis]
    quantized = weight_format == WeightFormat.FP8

    def local(_):
        me = lax.axis_index(axis)
        k1, k2 = jax.random.split(jax.random.fold_in(jax.random.key(seed), me))
        weights = []
        for key, shape in (
            (k1, (g_local, hidden, 2 * inter)),
            (k2, (g_local, inter, hidden)),
        ):
            w = jax.random.normal(key, shape, jnp.float32) / 10
            if not quantized:
                weights.append((w.astype(jnp.bfloat16), None))
                continue
            amax = jnp.max(jnp.abs(w), axis=1, keepdims=True)
            scale = jnp.where(amax == 0, 1.0, amax / float(jnp.finfo(FP8).max))
            weights.append(
                (
                    (w / scale).astype(FP8),
                    scale.astype(jnp.float32).reshape(shape[0], shape[2]),
                )
            )
        (w1, w1s), (w2, w2s) = weights
        return (w1, w2) if not quantized else (w1, w2, w1s, w2s)

    out_specs = (P(axis),) * (4 if quantized else 2)
    built = jax.jit(
        jax.shard_map(
            local, mesh=mesh, in_specs=(P(axis),), out_specs=out_specs, check_vma=False
        )
    )(jnp.zeros((EP,), jnp.float32))
    return built if quantized else (built[0], built[1], None, None)


def _make_fp4_weights(mesh, seed, *, hidden, inter, e_total, rhs_qb):
    """((w1, w2), (w1_scale, w2_scale), decoded) as fp4 e2m1 with block scales.

    One scale per `rhs_qb` rows of each matmul's contraction axis, which is
    the layout the kernel takes: w1_scale [E, hidden / qb, 2 * inter] and
    w2_scale [E, inter / qb, hidden]. `decoded` is what those two decode to,
    and is what the dense reference is computed over, so the band between
    them is the kernel's transport rather than the four-bit rounding.
    """
    shard = NamedSharding(mesh, P(AXIS))
    rng = np.random.default_rng(seed)
    weights, scales, decoded = [], [], []
    for shape in ((e_total, hidden, 2 * inter), (e_total, inter, hidden)):
        raw = rng.normal(0, 0.1, shape).astype(np.float32)
        grouped = raw.reshape(shape[0], shape[1] // rhs_qb, rhs_qb, shape[2])
        scale = np.maximum(np.max(np.abs(grouped), axis=2) / 6, 1e-12)
        normalized = (grouped / scale[:, :, None, :]).reshape(shape)
        w = jax.device_put(normalized, shard).astype(jnp.float4_e2m1fn)
        s = jax.device_put(scale, shard)
        weights.append(w)
        scales.append(s)
        decoded.append(
            (w.astype(jnp.float32).reshape(grouped.shape) * s[:, :, None, :]).reshape(
                shape
            )
        )
    return weights, scales, decoded


def _make_inputs(mesh, seed, *, tokens, hidden, e_total):
    """(x, gating) as global arrays sharded on the tokens."""
    (axis,) = mesh.axis_names
    shard = NamedSharding(mesh, P(axis))

    @jax.jit
    def build():
        kx, kg = jax.random.split(jax.random.key(seed))
        x = (jax.random.normal(kx, (tokens, hidden), jnp.float32) / 10).astype(
            jnp.bfloat16
        )
        gating = jax.random.normal(kg, (tokens, e_total), jnp.float32)
        return (
            lax.with_sharding_constraint(x, shard),
            lax.with_sharding_constraint(gating, shard),
        )

    return build()


def _dense_reference(
    mesh, x, w1, w2, w1_scale, w2_scale, gating, *, topk, hash_ids=None
):
    """The plain MoE: softmax, top-k, dense per-expert FFN, weighted sum.

    `hash_ids` [tokens, topk] replaces the top-k selection with ids the caller
    chose, keeping the weights as the scores at those ids -- the reference
    form of DeepSeek-V4's table router.

    Every expert is applied to every token in f32 and weighted by the router
    weight of the slots that chose it, which is zero for a token that did
    not. Nothing is quantized: the weights are dequantized once and the whole
    body runs in f32, so the difference from the kernel is the kernel's
    transport rather than a second implementation of the same shortcuts.

    The loop is spread over the same expert axis the layer shards on -- each
    shard applies its own experts to the whole batch and the results are
    summed across shards -- which is a distribution of the reference, not a
    change of it: the summands and their order are the same.
    """
    (axis,) = mesh.axis_names
    g_local = w1.shape[0] // mesh.shape[axis]
    inter = w1.shape[2] // 2
    scaled = w1_scale is not None

    def local(x_g, gating_g, w1_l, w2_l, *scales_and_ids):
        s1, s2 = scales_and_ids[:2] if scaled else (None, None)
        ids_g = scales_and_ids[-1] if hash_ids is not None else None
        scores = jax.nn.softmax(gating_g.astype(jnp.float32), axis=-1)
        if ids_g is None:
            topk_weights, topk_idx = lax.top_k(scores, topk)
        else:
            topk_idx = ids_g
            topk_weights = jnp.take_along_axis(scores, topk_idx, axis=-1)
        topk_weights = topk_weights / topk_weights.sum(axis=-1, keepdims=True)
        first = lax.axis_index(axis) * g_local
        x32 = x_g.astype(jnp.float32)

        def expert(e, acc):
            w1e = lax.dynamic_index_in_dim(w1_l, e, 0, keepdims=False).astype(
                jnp.float32
            )
            w2e = lax.dynamic_index_in_dim(w2_l, e, 0, keepdims=False).astype(
                jnp.float32
            )
            if scaled:
                w1e = w1e * lax.dynamic_index_in_dim(s1, e, 0, keepdims=True)
                w2e = w2e * lax.dynamic_index_in_dim(s2, e, 0, keepdims=True)
            weight = jnp.sum(
                jnp.where(topk_idx == first + e, topk_weights, 0.0), axis=-1
            )[:, None]
            acc1 = x32 @ w1e
            row = (jax.nn.silu(acc1[:, :inter]) * acc1[:, inter:]) @ w2e
            return acc + weight * row

        mine = lax.fori_loop(0, g_local, expert, jnp.zeros_like(x32))
        return lax.psum(mine, axis)

    in_specs = (
        (P(), P(), P(axis), P(axis))
        + ((P(axis),) * 2 if scaled else ())
        + ((P(),) if hash_ids is not None else ())
    )
    args = (
        (x, gating, w1, w2)
        + ((w1_scale, w2_scale) if scaled else ())
        + ((hash_ids,) if hash_ids is not None else ())
    )
    return jax.jit(
        jax.shard_map(
            local, mesh=mesh, in_specs=in_specs, out_specs=P(), check_vma=False
        )
    )(*args)


def _relative_l2(actual, want):
    a = np.asarray(actual, np.float64)
    w = np.asarray(want, np.float64)
    return float(np.linalg.norm(a - w) / np.linalg.norm(w))


def _worst_token_relative_l2(actual, want):
    """The largest per-token relative error. A routing failure is per token,
    and a batch-wide norm divides one bad row by every other row's size."""
    a = np.asarray(actual, np.float64)
    w = np.asarray(want, np.float64)
    per_token = np.linalg.norm(a - w, axis=-1)
    scale = np.linalg.norm(w, axis=-1)
    return float(np.max(per_token / np.where(scale == 0, 1.0, scale)))


def _check_against_the_reference(
    mesh, x, w1, w2, w1_scale, w2_scale, gating, *, topk, batch_bound, token_bound
):
    """Run the layer, hold it to the dense reference, and rotate the experts.

    The rotation is the control the bands need: both are wide enough to
    cover an fp8 wire, so without it a layer that sent every token to the
    wrong expert could still pass one of them.
    """
    out = fused_ep_moe_v2(
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        gating,
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=(WeightFormat.FP8 if w1.dtype == FP8 else WeightFormat.BF16),
    )
    # [tokens, hidden] sharded the way x is: the combine leaves each token's
    # row on the shard that owns the token, so nothing has to be gathered.
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert out.sharding.spec == x.sharding.spec

    want = _dense_reference(mesh, x, w1, w2, w1_scale, w2_scale, gating, topk=topk)
    error = _relative_l2(out, want)
    assert error < batch_bound, f"relative L2 {error:.4f} past the {batch_bound} band"
    worst = _worst_token_relative_l2(out, want)
    assert worst < token_bound, (
        f"worst token's relative error {worst:.4f} past the {token_bound} "
        f"per-token band; the batch norm was {error:.4f}, so this is a few "
        f"tokens rather than the whole batch"
    )

    def roll(a):
        return None if a is None else jnp.roll(a, 1, axis=0)

    rotated = _dense_reference(
        mesh, x, roll(w1), roll(w2), roll(w1_scale), roll(w2_scale), gating, topk=topk
    )
    assert _relative_l2(out, rotated) > ROTATED_CONTROL_FACTOR * error
    return error, worst


@pytest.mark.parametrize("weight_format", [WeightFormat.FP8, WeightFormat.BF16])
def test_small_shape_tracks_a_dense_reference(weight_format):
    """The layer end to end at a small but structurally complete shape."""
    mesh = _mesh()
    w1, w2, w1_scale, w2_scale = _make_weights(
        mesh,
        0,
        hidden=SMALL["hidden"],
        inter=SMALL["inter"],
        e_total=SMALL["e_total"],
        weight_format=weight_format,
    )
    x, gating = _make_inputs(
        mesh,
        1,
        tokens=SMALL["tokens"],
        hidden=SMALL["hidden"],
        e_total=SMALL["e_total"],
    )
    quantized = weight_format == WeightFormat.FP8
    _check_against_the_reference(
        mesh,
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        gating,
        topk=SMALL["topk"],
        batch_bound=FP8_RELATIVE_BOUND if quantized else BF16_RELATIVE_BOUND,
        token_bound=FP8_TOKEN_BOUND if quantized else BF16_TOKEN_BOUND,
    )


def _make_hash_ids(mesh, seed, *, tokens, topk, e_total):
    """Per-token expert ids, as DeepSeek-V4's table would hand them over.

    Distinct within a row, because the real table is: a repeated id would
    weight one expert twice, which is a routing question rather than a
    kernel one and would make the reference the only thing under test.
    """
    rng = np.random.default_rng(seed)
    ids = np.stack(
        [rng.choice(e_total, size=topk, replace=False) for _ in range(tokens)]
    ).astype(np.int32)
    return jax.device_put(ids, NamedSharding(mesh, P(AXIS)))


def test_hash_routing_serves_the_ids_it_was_given():
    """DeepSeek-V4's bottom layers select by a table indexed on token id, not
    by the gate. The gate is still scored -- the weights are its scores at the
    given ids -- so the only thing that changes is which experts are chosen.

    The control is the same layer with the ids withheld: if the operand were
    ignored the kernel would fall back to its own top-k, and the two runs
    would agree.
    """
    mesh = _mesh()
    w1, w2, w1_scale, w2_scale = _make_weights(
        mesh,
        30,
        hidden=SMALL["hidden"],
        inter=SMALL["inter"],
        e_total=SMALL["e_total"],
        weight_format=WeightFormat.FP8,
    )
    x, gating = _make_inputs(
        mesh,
        31,
        tokens=SMALL["tokens"],
        hidden=SMALL["hidden"],
        e_total=SMALL["e_total"],
    )
    hash_ids = _make_hash_ids(
        mesh, 32, tokens=SMALL["tokens"], topk=SMALL["topk"], e_total=SMALL["e_total"]
    )
    common = dict(
        topk=SMALL["topk"],
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP8,
    )
    out = fused_ep_moe_v2(
        x, w1, w2, w1_scale, w2_scale, gating, hash_topk_ids=hash_ids, **common
    )
    assert out.shape == x.shape
    assert out.sharding.spec == x.sharding.spec

    want = _dense_reference(
        mesh,
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        gating,
        topk=SMALL["topk"],
        hash_ids=hash_ids,
    )
    error = _relative_l2(out, want)
    assert error < FP8_RELATIVE_BOUND, f"relative L2 {error:.4f} past the band"
    worst = _worst_token_relative_l2(out, want)
    assert worst < FP8_TOKEN_BOUND, f"worst token {worst:.4f} past the band"

    selected = fused_ep_moe_v2(x, w1, w2, w1_scale, w2_scale, gating, **common)
    assert _relative_l2(selected, want) > ROTATED_CONTROL_FACTOR * error


def test_slab_ships_a_long_visit_tile_by_tile():
    """A slab build ships a visit's tiles as they land in the slab, not at
    the visit's end: one expert takes every token here (six 128-row tiles on
    its shard), so most of its rows go out from inside the tile loop and the
    rest after it. The rows and their arrival positions do not depend on
    when they ship, so the slab build gives the bits of the build that ships
    each tile from its staging buffer, and both track the dense reference."""
    mesh = _mesh()
    hidden, inter, e_total, topk, tokens = 512, 256, 32, 4, 768
    # Small enough that the build without commit_slab ships from the staging
    # buffer (the kernel's push_from_vmem), the path this one is held to.
    assert host.ragged_stride_bound(tokens, topk, e_total, CAPACITY) <= (
        e_total * CAPACITY
    )
    w1, w2, w1_scale, w2_scale = _make_weights(
        mesh,
        50,
        hidden=hidden,
        inter=inter,
        e_total=e_total,
        weight_format=WeightFormat.FP8,
    )
    x, gating = _make_inputs(mesh, 51, tokens=tokens, hidden=hidden, e_total=e_total)
    rng = np.random.default_rng(52)
    ids = np.stack(
        [
            np.concatenate([[0], 1 + rng.choice(e_total - 1, topk - 1, replace=False)])
            for _ in range(tokens)
        ]
    ).astype(np.int32)
    hash_ids = jax.device_put(ids, NamedSharding(mesh, P(AXIS)))
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP8,
        hash_topk_ids=hash_ids,
    )
    slab = np.asarray(
        fused_ep_moe_v2(
            x, w1, w2, w1_scale, w2_scale, gating, commit_slab=True, **common
        )
    )
    staged = np.asarray(
        fused_ep_moe_v2(x, w1, w2, w1_scale, w2_scale, gating, **common)
    )
    np.testing.assert_array_equal(slab, staged)
    want = _dense_reference(
        mesh, x, w1, w2, w1_scale, w2_scale, gating, topk=topk, hash_ids=hash_ids
    )
    error = _relative_l2(slab, want)
    assert error < FP8_RELATIVE_BOUND, f"relative L2 {error:.4f} past the band"
    assert _worst_token_relative_l2(slab, want) < FP8_TOKEN_BOUND


def test_sharded_routing_plan_is_bit_exact_with_the_replicated_plan():
    """Plan decomposition changes only how the kernel operands are built."""
    mesh = _mesh()
    w1, w2, w1_scale, w2_scale = _make_weights(
        mesh,
        20,
        hidden=SMALL["hidden"],
        inter=SMALL["inter"],
        e_total=SMALL["e_total"],
        weight_format=WeightFormat.FP8,
    )
    x, gating = _make_inputs(
        mesh,
        21,
        tokens=SMALL["tokens"],
        hidden=SMALL["hidden"],
        e_total=SMALL["e_total"],
    )
    common = dict(
        topk=SMALL["topk"],
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP8,
    )
    replicated = fused_ep_moe_v2(
        x, w1, w2, w1_scale, w2_scale, gating, sharded_plan=False, **common
    )
    sharded = fused_ep_moe_v2(
        x, w1, w2, w1_scale, w2_scale, gating, sharded_plan=True, **common
    )
    np.testing.assert_array_equal(np.asarray(sharded), np.asarray(replicated))


@pytest.mark.parametrize("wire_dtype", [FP8, jnp.bfloat16], ids=["fp8", "bf16"])
def test_pallas_combine_kernel_isolates_nan_arrivals_on_unrouted_padded_tokens(
    wire_dtype,
):
    """Pallas `_build_combine_kernel` keeps NaN arrival rows on padded rows.

    In `fused_ep_moe_v2`, a freshly allocated `arrivals` buffer may contain
    zeroes on TPU rather than `NaN`. This single-chip test calls
    `layer._combine_arrivals` directly at `t_local = COMBINE_MIN_TOKENS` (256),
    where `kernel.combine_step_tokens(t_local) > 0` dispatches to the Pallas
    DMA/reduce combine kernel (`_build_combine_kernel`), with `arrivals` and
    `arrival_scales` explicitly poisoned with `NaN` at all sentinel positions,
    and checks the combine's own output: padded rows must come out zero.
    """
    t_local = kernel.COMBINE_MIN_TOKENS
    assert kernel.combine_step_tokens(t_local) > 0
    topk, lane_blocks, lanes, tile_m = 4, 2, 128, 128
    hidden = lane_blocks * lanes
    block = host.routing_block(t_local, topk)
    recv_rows = block + 64
    active = t_local // 2
    padded = t_local - active

    with jax.default_device(jax.devices()[0]):
        arrivals_f32 = np.ones((recv_rows, lane_blocks, lanes), dtype=np.float32)
        arrivals_f32[:block] = np.nan
        arrivals = jnp.asarray(arrivals_f32).astype(wire_dtype)
        assert np.isnan(np.asarray(arrivals[:block].astype(jnp.float32))).all()

        scales_f32 = np.ones((4, tile_m), dtype=np.float32)
        scales_f32[: block // tile_m, :] = np.nan
        arrival_scales = jnp.asarray(scales_f32)

        pos = np.full((t_local, topk), block, dtype=np.int32)
        mirror_pos = np.full((t_local, topk), block, dtype=np.int32)
        topk_weights = np.full((t_local, topk), 1.0 / topk, dtype=np.float32)

        # Sentinel pairs receive their rank in `[0, block)` within each routing block.
        sentinel_ranks = (
            np.arange(padded * topk, dtype=np.int32).reshape(padded, topk) % block
        )
        pos[active:] = sentinel_ranks
        mirror_pos[active:] = sentinel_ranks
        topk_weights[active:] = 0.0

        out = np.asarray(
            layer._combine_arrivals(
                arrivals,
                arrival_scales,
                jnp.asarray(pos),
                jnp.asarray(mirror_pos),
                jnp.asarray(topk_weights),
                jnp.bfloat16,
            )
        )

    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:active].astype(np.float32), 1.0)
    np.testing.assert_array_equal(
        out[active:].astype(np.float32),
        np.zeros((padded, hidden), dtype=np.float32),
    )


@pytest.mark.parametrize("sharded_plan", [False, True], ids=["replicated", "sharded"])
@pytest.mark.parametrize("scoring_fn", ["softmax", "sigmoid", "sqrtsoftplus"])
def test_padded_tokens_on_pallas_combine_and_all_padded_warmup(
    sharded_plan, scoring_fn
):
    """Padded rows become exact zero and leave active rows bit-identical.

    Runs at `t_local = 256` (`tokens = EP * 256 = 2048`), where
    `kernel.combine_step_tokens(t_local) > 0` selects the Pallas combine
    kernel (`_build_combine_kernel`) rather than the XLA epilogue. Also gates
    the warmup (`_dummy_run`) case where every row on every shard is NaN-masked.
    """
    t_local = kernel.COMBINE_MIN_TOKENS
    assert kernel.combine_step_tokens(t_local) > 0
    tokens = EP * t_local
    mesh = _mesh()
    w1, w2, w1_scale, w2_scale = _make_weights(
        mesh,
        24,
        hidden=SMALL["hidden"],
        inter=SMALL["inter"],
        e_total=SMALL["e_total"],
        weight_format=WeightFormat.FP8,
    )
    x, gating = _make_inputs(
        mesh,
        25,
        tokens=tokens,
        hidden=SMALL["hidden"],
        e_total=SMALL["e_total"],
    )
    common = dict(
        topk=SMALL["topk"],
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP8,
        sharded_plan=sharded_plan,
        scoring_fn=scoring_fn,
    )
    unmasked = np.asarray(
        fused_ep_moe_v2(x, w1, w2, w1_scale, w2_scale, gating, **common)
    )

    # Mask the second half of each shard's rows (and all of shard 1's rows):
    # use NaN on even shards and -inf on odd shards (matching token_layout.split
    # replica padding) so both non-finite forms are verified under every scoring_fn.
    gating_host = np.asarray(gating).copy()
    valid_mask = np.ones(tokens, dtype=bool)
    for d in range(EP):
        start = d * t_local if d == 1 else d * t_local + t_local // 2
        fill = np.nan if d % 2 == 0 else -np.inf
        gating_host[start : (d + 1) * t_local, :] = fill
        valid_mask[start : (d + 1) * t_local] = False
    token_sharding = NamedSharding(mesh, P(AXIS))
    gating_masked = jax.device_put(gating_host, token_sharding)

    masked = np.asarray(
        fused_ep_moe_v2(x, w1, w2, w1_scale, w2_scale, gating_masked, **common)
    )
    assert np.isfinite(masked).all()
    np.testing.assert_array_equal(masked[valid_mask], unmasked[valid_mask])
    np.testing.assert_array_equal(
        masked[~valid_mask],
        np.zeros_like(masked[~valid_mask]),
    )

    # All-padded batch (as in vLLM `_dummy_run` warmup): every row on every
    # shard is non-finite.
    gating_all_nan = jax.device_put(np.full_like(gating_host, np.nan), token_sharding)
    all_padded_out = np.asarray(
        fused_ep_moe_v2(x, w1, w2, w1_scale, w2_scale, gating_all_nan, **common)
    )
    np.testing.assert_array_equal(all_padded_out, np.zeros_like(all_padded_out))


def test_nonidentity_mesh_order_relabels_after_topk_bit_exactly():
    """Physical expert placement may follow device order, not EP-rank order.

    Keep the logical router logits untouched, place each logical expert block
    on the mesh index that owns its EP rank, and relabel only selected IDs. The
    result must match the identity placement bit for bit with the sharded plan
    enabled, which is the served configuration.
    """
    mesh = _mesh()
    w1, w2, w1_scale, w2_scale = _make_weights(
        mesh,
        22,
        hidden=SMALL["hidden"],
        inter=SMALL["inter"],
        e_total=SMALL["e_total"],
        weight_format=WeightFormat.FP8,
    )
    x, gating = _make_inputs(
        mesh,
        23,
        tokens=SMALL["tokens"],
        hidden=SMALL["hidden"],
        e_total=SMALL["e_total"],
    )
    order = (0, 1, 6, 7, 2, 3, 4, 5)
    g_local = SMALL["e_total"] // EP
    expert_sharding = NamedSharding(mesh, P(AXIS))

    def place_in_mesh_order(a):
        host = np.asarray(a)
        by_rank = host.reshape((EP, g_local) + host.shape[1:])
        placed = by_rank[np.asarray(order)].reshape(host.shape)
        return jax.device_put(placed, expert_sharding)

    common = dict(
        topk=SMALL["topk"],
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP8,
        sharded_plan=True,
    )
    identity = fused_ep_moe_v2(x, w1, w2, w1_scale, w2_scale, gating, **common)
    placed = tuple(place_in_mesh_order(a) for a in (w1, w2, w1_scale, w2_scale))
    remapped = fused_ep_moe_v2(x, *placed, gating, mesh_ep_ranks=order, **common)
    np.testing.assert_array_equal(np.asarray(remapped), np.asarray(identity))


@pytest.mark.parametrize("sharded_plan", [False, True])
def test_split_stages_with_a_reordered_gather_are_bit_exact(sharded_plan):
    """route, a caller-side gather in another order, compute == fused.

    The caller gathers the wire rows in an order of its own -- block i of q_g
    holds mesh index order[i]'s rows -- and tells compute where each mesh
    index's block landed. Nothing else about the layer may change.
    """
    mesh = _mesh()
    w1, w2, w1_scale, w2_scale = _make_weights(
        mesh,
        24,
        hidden=SMALL["hidden"],
        inter=SMALL["inter"],
        e_total=SMALL["e_total"],
        weight_format=WeightFormat.FP8,
    )
    x, gating = _make_inputs(
        mesh,
        25,
        tokens=SMALL["tokens"],
        hidden=SMALL["hidden"],
        e_total=SMALL["e_total"],
    )
    common = dict(
        topk=SMALL["topk"],
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP8,
        sharded_plan=sharded_plan,
    )
    weights = (w1, w2, w1_scale, w2_scale)
    fused = fused_ep_moe_v2(x, *weights, gating, **common)

    q, router_weights, payload = fused_ep_moe_v2(
        x, *weights, gating, stage="route", **common
    )
    order = (0, 1, 6, 7, 2, 3, 4, 5)
    blocks = np.asarray(q).reshape((EP, -1) + q.shape[1:])
    gathered = blocks[np.asarray(order)].reshape(q.shape)
    # Every shard holds the whole gather, as the caller's collective leaves it.
    q_g = jax.device_put(np.concatenate([gathered] * EP), NamedSharding(mesh, P(AXIS)))
    positions = tuple(order.index(i) for i in range(EP))
    split = fused_ep_moe_v2(
        x,
        *weights,
        gating,
        stage="compute",
        routed=(q_g, router_weights, payload),
        gather_positions=positions,
        **common,
    )
    np.testing.assert_array_equal(np.asarray(split), np.asarray(fused))

    # The control: the same gather with compute told it is in mesh order.
    wrong = fused_ep_moe_v2(
        x,
        *weights,
        gating,
        stage="compute",
        routed=(q_g, router_weights, payload),
        **common,
    )
    assert not np.array_equal(np.asarray(wrong), np.asarray(fused))


@pytest.fixture(scope="module")
def production_weights():
    """The Qwen3.5-397B MoE weights, fp8 e4m3 with per-channel scales.

    6.4GB over the eight devices, so they are built once and both batch
    shapes below run against them.
    """
    mesh = _mesh()
    weights = _make_weights(
        mesh,
        7,
        hidden=PROD["hidden"],
        inter=PROD["inter"],
        e_total=PROD["e_total"],
        weight_format=WeightFormat.FP8,
    )
    jax.block_until_ready(weights)
    yield weights
    del weights


@pytest.mark.parametrize("tokens", PROD_TOKENS)
def test_production_shape_tracks_a_dense_reference(production_weights, tokens):
    """Qwen3.5-397B's MoE block at the decode and prefill batch shapes."""
    mesh = _mesh()
    w1, w2, w1_scale, w2_scale = production_weights
    x, gating = _make_inputs(
        mesh, 2, tokens=tokens, hidden=PROD["hidden"], e_total=PROD["e_total"]
    )
    _check_against_the_reference(
        mesh,
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        gating,
        topk=PROD["topk"],
        batch_bound=FP8_RELATIVE_BOUND,
        token_bound=FP8_TOKEN_BOUND,
    )


def test_any_mesh_axis_name_works():
    """The kernel no longer cares what the mesh axis is called.

    Upstream reads this shard's index with ``lax.axis_index(kernel.AXIS)``,
    with AXIS a module constant, so a mesh named anything else traced the whole
    kernel and then died on "unbound axis name: d". vllm-torchtpu passes the
    index in as an i32 operand instead -- it has to, because ``lax.axis_index``
    lowers to ``partition-id`` and XLA rejects that when torch_tpu recompiles
    the exported module. The layer's own collectives take their axis from the
    mesh it is handed, so nothing is left that hardcodes a name. Held here so
    the freedom is stated, and so a revert to axis_index fails loudly.
    """
    mesh = Mesh(np.asarray(jax.devices()[:EP]), axis_names=("ep",))
    w1, w2, w1_scale, w2_scale = _make_weights(
        mesh,
        0,
        hidden=SMALL["hidden"],
        inter=SMALL["inter"],
        e_total=SMALL["e_total"],
        weight_format=WeightFormat.FP8,
    )
    x, gating = _make_inputs(
        mesh,
        1,
        tokens=SMALL["tokens"],
        hidden=SMALL["hidden"],
        e_total=SMALL["e_total"],
    )
    _check_against_the_reference(
        mesh,
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        gating,
        topk=SMALL["topk"],
        batch_bound=FP8_RELATIVE_BOUND,
        token_bound=FP8_TOKEN_BOUND,
    )


def test_fp4_block512_tracks_dense_reference_and_routing_plan():
    """FP4 block scales and FP8 transport, including a single-block W2."""
    mesh = _mesh()
    weights, scales, decoded = _make_fp4_weights(
        mesh, 42, hidden=1024, inter=512, e_total=32, rhs_qb=512
    )
    x, gating = _make_inputs(mesh, 43, tokens=256, hidden=1024, e_total=32)
    common = dict(
        topk=4,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
    )
    out = fused_ep_moe_v2(x, *weights, *scales, gating, sharded_plan=True, **common)
    replicated = fused_ep_moe_v2(
        x, *weights, *scales, gating, sharded_plan=False, **common
    )
    np.testing.assert_array_equal(np.asarray(out), np.asarray(replicated))
    ref = _dense_reference(mesh, x, *decoded, None, None, gating, topk=4)
    error = _relative_l2(out, ref)
    worst = _worst_token_relative_l2(out, ref)
    print(f"FP4 block512 relative_l2={error} worst_token={worst}")
    assert error < FP8_RELATIVE_BOUND
    assert worst < FP8_TOKEN_BOUND
    wrong = _dense_reference(
        mesh,
        x,
        jnp.roll(decoded[0], 1, axis=0),
        jnp.roll(decoded[1], 1, axis=0),
        None,
        None,
        gating,
        topk=4,
    )
    assert _relative_l2(out, wrong) > ROTATED_CONTROL_FACTOR * error


# --------------------------------------------------------------------------- #
# The weight-DMA schedule.
#
# How far ahead of the computing expert a weight refill goes out is not an
# argument to the layer: the build asks `host.fit_weight_slots` for the
# deepest runway this shape's VMEM affords, and every shape small enough to
# test here affords the ceiling. So the schedules below are reached by
# capping the fitter, which is the one line of the build that reads it.
# --------------------------------------------------------------------------- #


@pytest.fixture
def at_prefetch_depth(monkeypatch):
    """Build at a named weight-prefetch depth, and report what was built.

    Yields `depth -> observed`, where `observed` fills with the schedule each
    build resolved to. Reporting it is not decoration: a cap that stopped
    biting would leave every case running one schedule and agreeing trivially.

    BOTH caches have to go, and the second one is the trap. `_BUILD_CACHE`
    holds the kernel; `_LAYER_SM_CACHE` holds a shard_map over a `local_fn`
    that CLOSES OVER the kernel built on the call that filled it, and its key
    is the layer's arguments -- which the schedule is not one of, because the
    build derives it from the device. Clearing only the first rebuilds the
    kernel, logs it and fills `observed`, and then runs the cached shard_map's
    older kernel: every depth passes, and a depth-zero-only fault is invisible.
    """
    observed = []
    # Captured once, before the first cap: taken inside `at` it would be the
    # PREVIOUS cap on the second use, and the two depths would compose.
    real = host.fit_weight_slots

    def clear():
        kernel._BUILD_CACHE.clear()
        layer._LAYER_SM_CACHE.clear()

    def at(depth):
        def capped(*args, **kwargs):
            slots = real(*args, **{**kwargs, "max_distance": depth})
            observed.append(slots)
            return slots

        monkeypatch.setattr(host, "fit_weight_slots", capped)
        observed.clear()
        clear()
        return observed

    yield at
    clear()


# An fp4 shape built for the streamed schedule: hidden and inter each span
# several `rhs_qb` contraction blocks, so a slab's wait lands in a block that
# is not also the one that retires it; and the batch puts 2048 * 4 / 32 = 256
# rows on an expert against a tile of CAPACITY, so a visit runs more than one
# tile and the wait has to be the first tile's alone.
STREAM = dict(hidden=1024, inter=512, e_total=32, topk=4, tokens=2048)
STREAM_QB = 256
STREAM_DEPTHS = (2, 1, 0)


def test_fp4_agrees_across_every_weight_schedule(at_prefetch_depth):
    """The three fp4 weight schedules compute the same thing, bit for bit.

    The depth changes only WHERE a weight DMA is started and waited. Depth two
    starts an expert's slabs two visits ahead into a slot of its own; depth
    zero has a single slot, streams the slabs into the blocks that read them,
    and starts the next expert's where this expert's reads of the slot retire.
    Same weights, same order, so the outputs have to agree exactly -- a refill
    landing on a slot still being read is not a small numeric drift, it is
    another expert's weights in the matmul.

    The band against the dense reference is what stops that agreement from
    being vacuous: three identically broken schedules would still match.
    """
    mesh = _mesh()
    weights, scales, decoded = _make_fp4_weights(
        mesh,
        44,
        hidden=STREAM["hidden"],
        inter=STREAM["inter"],
        e_total=STREAM["e_total"],
        rhs_qb=STREAM_QB,
    )
    x, gating = _make_inputs(
        mesh,
        45,
        tokens=STREAM["tokens"],
        hidden=STREAM["hidden"],
        e_total=STREAM["e_total"],
    )
    common = dict(
        topk=STREAM["topk"],
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=STREAM_QB,
        sharded_plan=True,
    )

    outs = {}
    for depth in STREAM_DEPTHS:
        observed = at_prefetch_depth(depth)
        outs[depth] = np.asarray(
            fused_ep_moe_v2(x, *weights, *scales, gating, **common)
        )
        assert observed, "the build never asked for a weight schedule"
        assert [(s.distance, s.nbuf) for s in observed] == [
            (depth, host.nbuf_for(depth))
        ] * len(observed)

    ref = _dense_reference(mesh, x, *decoded, None, None, gating, topk=STREAM["topk"])
    for depth, out in outs.items():
        error = _relative_l2(out, ref)
        worst = _worst_token_relative_l2(out, ref)
        assert error < FP8_RELATIVE_BOUND, f"depth {depth}: relative L2 {error}"
        assert worst < FP8_TOKEN_BOUND, f"depth {depth}: worst token {worst}"
    deepest = outs[max(STREAM_DEPTHS)]
    for depth in STREAM_DEPTHS:
        np.testing.assert_array_equal(
            outs[depth],
            deepest,
            err_msg=f"depth {depth} disagrees with the deepest schedule",
        )


def test_sp_build_without_tail_barrier_keeps_bits():
    """The MiniMax-M3 SP op builds the kernel without its tail all-pairs
    barrier outside PCP (`fused_moe_ep.prebuild_fused_moe_ep_sp`): calls
    queued back to back on the device with no host sync between them, a fast
    shard entering the next call while a slow one finishes, give the
    barrier build's bits."""
    from vllm_torchtpu.kernels.megablox import scale_pairs

    hidden, inter, e_total, topk, qb = 1024, 512, 32, 4, 128
    tokens = EP * kernel.COMBINE_MIN_TOKENS
    mesh = _mesh()
    weights, scales, _ = _make_fp4_weights(
        mesh, 48, hidden=hidden, inter=inter, e_total=e_total, rhs_qb=qb
    )
    pairs = [
        scale_pairs.pack(s.astype(jnp.bfloat16).astype(jnp.float32)[:, :, None, :])
        for s in scales
    ]
    x, gating = _make_inputs(mesh, 49, tokens=tokens, hidden=hidden, e_total=e_total)
    _, ids = lax.top_k(gating, topk)
    q, q_scale = kernel.rowquant_fp8(x)

    def call(tail_barrier):
        return fused_ep_moe_v2(
            q,
            *weights,
            *pairs,
            gating,
            topk=topk,
            renormalize=True,
            mesh=mesh,
            capacity=256,
            height_rungs=1,
            commit_slab=True,
            weight_format=WeightFormat.FP4,
            rhs_qb=qb,
            hash_topk_ids=ids.astype(jnp.int32),
            wire_dtype=jnp.bfloat16,
            fp4_colscale=True,
            packed_scales=True,
            x_scale=q_scale,
            sharded_plan=True,
            tail_barrier=tail_barrier,
        )

    ref = np.asarray(call(True))
    assert np.isfinite(ref.astype(np.float32)).all()
    queued = [call(False) for _ in range(3)]
    for out in queued:
        np.testing.assert_array_equal(np.asarray(out), ref)


def test_sp_build_scatter_fence_keeps_bits():
    """Fencing the slab scatters behind the activation all-gather
    (``agq_min_local_tokens``: 512 local tokens or None in the MiniMax-M3 SP
    op, `fused_moe_ep.prebuild_fused_moe_ep_sp`) only orders ops: the fenced
    and unfenced builds give the same bits."""
    from vllm_torchtpu.kernels.megablox import scale_pairs

    hidden, inter, e_total, topk, qb = 1024, 512, 32, 4, 128
    tokens = EP * kernel.COMBINE_MIN_TOKENS
    mesh = _mesh()
    weights, scales, _ = _make_fp4_weights(
        mesh, 50, hidden=hidden, inter=inter, e_total=e_total, rhs_qb=qb
    )
    pairs = [
        scale_pairs.pack(s.astype(jnp.bfloat16).astype(jnp.float32)[:, :, None, :])
        for s in scales
    ]
    x, gating = _make_inputs(mesh, 51, tokens=tokens, hidden=hidden, e_total=e_total)
    _, ids = lax.top_k(gating, topk)
    q, q_scale = kernel.rowquant_fp8(x)

    def call(agq_min_local_tokens):
        return np.asarray(
            fused_ep_moe_v2(
                q,
                *weights,
                *pairs,
                gating,
                topk=topk,
                renormalize=True,
                mesh=mesh,
                capacity=256,
                height_rungs=1,
                commit_slab=True,
                weight_format=WeightFormat.FP4,
                rhs_qb=qb,
                hash_topk_ids=ids.astype(jnp.int32),
                wire_dtype=jnp.bfloat16,
                fp4_colscale=True,
                packed_scales=True,
                x_scale=q_scale,
                sharded_plan=True,
                agq_min_local_tokens=agq_min_local_tokens,
            )
        )

    unfenced = call(None)
    assert np.isfinite(unfenced.astype(np.float32)).all()
    np.testing.assert_array_equal(call(tokens), unfenced)
    np.testing.assert_array_equal(call(1), unfenced)


def test_sp_build_options_match_the_plain_build():
    """The MiniMax-M3 SP op's build (bf16 wire, per-column e4m3 weights,
    256-row slab tiles, caller's picks) with its two input forms: the
    grouped matmul's bf16-pair block scales (`packed_scales`) and rows that
    arrive quantized (`x_scale`) give the plain build's bits, routeless rows
    included, and both track the dense reference."""
    from vllm_torchtpu.kernels.megablox import scale_pairs

    hidden, inter, e_total, topk, qb = 1024, 512, 32, 4, 128
    tokens = EP * kernel.COMBINE_MIN_TOKENS  # the Mosaic combine's path
    mesh = _mesh()
    weights, scales, _ = _make_fp4_weights(
        mesh, 46, hidden=hidden, inter=inter, e_total=e_total, rhs_qb=qb
    )
    # Served scales are bf16-exact (MOE_REQUANTIZE_SCALE_DTYPE=bfloat16).
    scales = [s.astype(jnp.bfloat16).astype(jnp.float32) for s in scales]

    def colscale_decoded(w, s):
        """The weight the kernel contracts: each column requantized to e4m3
        with one scale (`kernel.requant_colscale_chunk`, per column)."""
        col = jnp.max(s, axis=1, keepdims=True) * (6.0 / float(jnp.finfo(FP8).max))
        ratio = (s / jnp.where(col == 0, 1.0, col)).astype(jnp.bfloat16)
        blocks = w.astype(jnp.bfloat16).reshape(w.shape[0], s.shape[1], qb, -1)
        w8 = (blocks * ratio[:, :, None, :]).astype(FP8).astype(jnp.float32)
        return (w8 * col[:, :, None, :]).reshape(w.shape)

    decoded = [colscale_decoded(w, s) for w, s in zip(weights, scales)]
    pairs = [scale_pairs.pack(s[:, :, None, :]) for s in scales]
    x, gating = _make_inputs(mesh, 47, tokens=tokens, hidden=hidden, e_total=e_total)
    # Every fourth row of the first shard routes nowhere (a padded row).
    rows = jnp.arange(tokens)[:, None]
    gating = jnp.where((rows % 4 == 0) & (rows < tokens // EP), jnp.nan, gating)
    _, ids = lax.top_k(jnp.nan_to_num(gating, nan=0.0), topk)
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=256,
        height_rungs=1,  # the SP op's (fused_moe_ep._SP_HEIGHT_RUNGS)
        commit_slab=True,
        weight_format=WeightFormat.FP4,
        rhs_qb=qb,
        hash_topk_ids=ids.astype(jnp.int32),
        wire_dtype=jnp.bfloat16,
        fp4_colscale=True,
    )
    plain = np.asarray(fused_ep_moe_v2(x, *weights, *scales, gating, **common))
    q, q_scale = kernel.rowquant_fp8(x)
    sp = np.asarray(
        fused_ep_moe_v2(
            q,
            *weights,
            *pairs,
            gating,
            packed_scales=True,
            x_scale=q_scale,
            sharded_plan=True,
            **common,
        )
    )
    assert sp.dtype == plain.dtype == jnp.bfloat16
    np.testing.assert_array_equal(sp, plain)
    routeless = np.asarray((rows[:, 0] % 4 == 0) & (rows[:, 0] < tokens // EP))
    np.testing.assert_array_equal(sp[routeless].astype(np.float32), 0.0)

    live = ~routeless
    ref = np.asarray(
        _dense_reference(mesh, x, *decoded, None, None, gating, topk=topk, hash_ids=ids)
    )
    error = _relative_l2(sp[live], ref[live])
    assert error < FP8_RELATIVE_BOUND, f"relative L2 {error}"
    assert _worst_token_relative_l2(sp[live], ref[live]) < FP8_TOKEN_BOUND
    wrong = np.asarray(
        _dense_reference(
            mesh,
            x,
            jnp.roll(decoded[0], 1, axis=0),
            jnp.roll(decoded[1], 1, axis=0),
            None,
            None,
            gating,
            topk=topk,
            hash_ids=ids,
        )
    )
    assert _relative_l2(sp[live], wrong[live]) > ROTATED_CONTROL_FACTOR * error


def _grouped_ids(seed, *, tokens, topk, e_total):
    """Picks that group a token's rows on remote shards: each token takes two
    experts of one remote shard, and every eighth token all four of one (a
    four-row group), so the later-visited experts' tiles carry more absorbed
    partners than one pre-sum chunk."""
    rng = np.random.default_rng(seed)
    g_local = e_total // EP
    ids = np.empty((tokens, topk), np.int32)
    for t in range(tokens):
        owner = t // (tokens // EP)
        shard = (owner + 1 + rng.integers(EP - 1)) % EP
        if t % 8 == 0:
            ids[t] = shard * g_local + rng.permutation(g_local)[:topk]
            continue
        pair = shard * g_local + rng.choice(g_local, 2, replace=False)
        rest = rng.choice(
            np.setdiff1d(np.arange(e_total), pair), topk - 2, replace=False
        )
        ids[t] = np.concatenate([pair, rest])
    return ids


def test_sp_build_presums_a_tokens_rows_per_expert_shard():
    """`presum_rows` returns one row per (token, remote expert shard): the
    shard adds the token's other picks' rows, scaled by their weight ratio,
    into the row of the pick it computes last. A token with no two picks on
    one remote shard comes back with the plain build's bits; a grouped token
    differs only by the one bf16 rounding of its partial sum."""
    from vllm_torchtpu.kernels.megablox import scale_pairs

    # The smallest hidden the bf16 word-row wire takes (`host.out_word_rows`).
    hidden, inter, e_total, topk, qb = 2048, 512, 32, 4, 128
    tokens = EP * kernel.COMBINE_MIN_TOKENS
    mesh = _mesh()
    weights, scales, _ = _make_fp4_weights(
        mesh, 53, hidden=hidden, inter=inter, e_total=e_total, rhs_qb=qb
    )
    pairs = [
        scale_pairs.pack(s.astype(jnp.bfloat16).astype(jnp.float32)[:, :, None, :])
        for s in scales
    ]
    x, gating = _make_inputs(mesh, 54, tokens=tokens, hidden=hidden, e_total=e_total)
    ids = _grouped_ids(55, tokens=tokens, topk=topk, e_total=e_total)
    # Plain top-k picks on the last shard's tokens: mostly ungrouped rows.
    _, top = lax.top_k(gating, topk)
    last = slice(tokens - tokens // EP, tokens)
    ids[last] = np.asarray(top)[last]
    q, q_scale = kernel.rowquant_fp8(x)

    def call(presum_rows):
        return np.asarray(
            fused_ep_moe_v2(
                q,
                *weights,
                *pairs,
                gating,
                topk=topk,
                renormalize=True,
                mesh=mesh,
                capacity=256,
                height_rungs=1,
                commit_slab=True,
                weight_format=WeightFormat.FP4,
                rhs_qb=qb,
                hash_topk_ids=jax.device_put(ids, NamedSharding(mesh, P(AXIS))),
                wire_dtype=jnp.bfloat16,
                fp4_colscale=True,
                packed_scales=True,
                x_scale=q_scale,
                sharded_plan=True,
                tail_barrier=False,
                presum_rows=presum_rows,
            )
        ).astype(np.float32)

    plain, presum = call(False), call(True)
    assert np.isfinite(presum).all()
    g_local = e_total // EP
    owner = np.arange(tokens)[:, None] // (tokens // EP)
    shard = ids // g_local
    remote = shard != owner
    grouped = np.array(
        [
            any(
                remote[t, i] and remote[t, j] and shard[t, i] == shard[t, j]
                for i in range(topk)
                for j in range(i)
            )
            for t in range(tokens)
        ]
    )
    assert grouped.sum() > tokens // 2 and (~grouped).sum() > 0
    np.testing.assert_array_equal(presum[~grouped], plain[~grouped])
    assert _relative_l2(presum[grouped], plain[grouped]) < 4e-3
    assert _worst_token_relative_l2(presum[grouped], plain[grouped]) < 1e-2
    # The pre-sum ran: a grouped row is rounded once more than the plain one.
    assert (presum[grouped] != plain[grouped]).any(axis=1).mean() > 0.5


def test_sp_build_presums_across_a_chips_two_cores():
    """`presum_chips` relays a core's row of a token owned off its chip to
    the sibling core, which adds it before the push: a relayed token differs
    from the per-shard pre-sum only by the bf16 rounding of one more partial
    sum; the rest keep its bits, but for groups that a moved pre-sum chunk
    boundary now rounds once more or once less (`add_partners`)."""
    from vllm_torchtpu.kernels.megablox import scale_pairs

    hidden, inter, e_total, topk, qb, capacity = 2048, 512, 32, 4, 128, 256
    tokens = EP * kernel.COMBINE_MIN_TOKENS
    mesh = _mesh()
    weights, scales, _ = _make_fp4_weights(
        mesh, 63, hidden=hidden, inter=inter, e_total=e_total, rhs_qb=qb
    )
    pairs = [
        scale_pairs.pack(s.astype(jnp.bfloat16).astype(jnp.float32)[:, :, None, :])
        for s in scales
    ]
    x, gating = _make_inputs(mesh, 64, tokens=tokens, hidden=hidden, e_total=e_total)
    ids = _grouped_ids(65, tokens=tokens, topk=topk, e_total=e_total)
    q, q_scale = kernel.rowquant_fp8(x)

    def call(presum_chips):
        return np.asarray(
            fused_ep_moe_v2(
                q,
                *weights,
                *pairs,
                gating,
                topk=topk,
                renormalize=True,
                mesh=mesh,
                capacity=capacity,
                height_rungs=1,
                commit_slab=True,
                weight_format=WeightFormat.FP4,
                rhs_qb=qb,
                hash_topk_ids=jax.device_put(ids, NamedSharding(mesh, P(AXIS))),
                wire_dtype=jnp.bfloat16,
                fp4_colscale=True,
                packed_scales=True,
                x_scale=q_scale,
                sharded_plan=True,
                tail_barrier=False,
                presum_rows=True,
                presum_chips=presum_chips,
            )
        ).astype(np.float32)

    per_shard, chips = call(False), call(True)
    assert np.isfinite(chips).all()
    t_local = tokens // EP
    rows_by_dest = np.stack(
        [
            np.bincount(ids[d * t_local : (d + 1) * t_local].ravel(), minlength=e_total)
            for d in range(EP)
        ]
    ).astype(np.int32)
    block = host.routing_block(t_local, topk)
    *_, relayed = host.presum_absorbed(
        jnp.asarray(ids.reshape(-1, block)),
        jnp.ones((tokens * topk // block, block), jnp.float32),
        jnp.asarray(rows_by_dest),
        e_total=e_total,
        ep=EP,
        t_local=t_local,
        topk=topk,
        chip_tile_m=capacity,
    )
    merged = np.asarray(relayed).reshape(tokens, topk).any(axis=1)
    assert merged.sum() > tokens // 8 and (~merged).sum() > 0
    same = (chips == per_shard).all(axis=1)
    assert same[~merged].mean() > 0.95
    assert _worst_token_relative_l2(chips[~merged], per_shard[~merged]) < 1e-2
    assert _relative_l2(chips[merged], per_shard[merged]) < 4e-3
    assert _worst_token_relative_l2(chips[merged], per_shard[merged]) < 1e-2
    assert (chips[merged] != per_shard[merged]).any(axis=1).mean() > 0.5


@pytest.mark.parametrize("presum", [False, True], ids=["plain", "presum_chips"])
def test_sp_build_reads_the_one_scatter_buffer_in_place(presum):
    """With `one_scatter` the kernel reads the activation scale slab and the
    pre-sum and relay lists at their sections of the one scatter's buffer
    (`host.slab_sections`): the same bits as the build that takes each
    table as its own operand (`one_scatter=False`)."""
    from vllm_torchtpu.kernels.megablox import scale_pairs

    hidden, inter, e_total, topk, qb, capacity = 2048, 512, 32, 4, 128, 256
    tokens = EP * kernel.COMBINE_MIN_TOKENS
    mesh = _mesh()
    weights, scales, _ = _make_fp4_weights(
        mesh, 73, hidden=hidden, inter=inter, e_total=e_total, rhs_qb=qb
    )
    pairs = [
        scale_pairs.pack(s.astype(jnp.bfloat16).astype(jnp.float32)[:, :, None, :])
        for s in scales
    ]
    x, gating = _make_inputs(mesh, 74, tokens=tokens, hidden=hidden, e_total=e_total)
    ids = _grouped_ids(75, tokens=tokens, topk=topk, e_total=e_total)
    q, q_scale = kernel.rowquant_fp8(x)

    def call(one_scatter):
        return np.asarray(
            fused_ep_moe_v2(
                q,
                *weights,
                *pairs,
                gating,
                topk=topk,
                renormalize=True,
                mesh=mesh,
                capacity=capacity,
                height_rungs=1,
                commit_slab=True,
                weight_format=WeightFormat.FP4,
                rhs_qb=qb,
                hash_topk_ids=jax.device_put(ids, NamedSharding(mesh, P(AXIS))),
                wire_dtype=jnp.bfloat16,
                fp4_colscale=True,
                packed_scales=True,
                x_scale=q_scale,
                sharded_plan=True,
                tail_barrier=False,
                presum_rows=presum,
                presum_chips=presum,
                one_scatter=one_scatter,
            )
        ).astype(np.float32)

    separate, in_place = call(False), call(True)
    assert np.isfinite(in_place).all() and np.abs(in_place).max() > 0
    np.testing.assert_array_equal(in_place, separate)


@pytest.mark.parametrize("presum", [False, True], ids=["plain", "presum_chips"])
def test_sp_build_visit_ahead_keeps_bits(at_prefetch_depth, presum):
    """`visit_ahead` moves only where DMAs start and wait: the next expert's
    scale tables a visit ahead (a second down-scale slot at depth zero, the
    SP op's schedule) and a visit's last tile pushed, and its relays sent,
    from the next visit's first down-slab wait. Same bits as without."""
    from vllm_torchtpu.kernels.megablox import scale_pairs

    hidden, inter, e_total, topk, qb, capacity = 2048, 512, 32, 4, 128, 256
    tokens = EP * kernel.COMBINE_MIN_TOKENS
    mesh = _mesh()
    weights, scales, _ = _make_fp4_weights(
        mesh, 83, hidden=hidden, inter=inter, e_total=e_total, rhs_qb=qb
    )
    pairs = [
        scale_pairs.pack(s.astype(jnp.bfloat16).astype(jnp.float32)[:, :, None, :])
        for s in scales
    ]
    x, gating = _make_inputs(mesh, 84, tokens=tokens, hidden=hidden, e_total=e_total)
    ids = _grouped_ids(85, tokens=tokens, topk=topk, e_total=e_total)
    q, q_scale = kernel.rowquant_fp8(x)

    def call(visit_ahead):
        observed = at_prefetch_depth(0)
        out = np.asarray(
            fused_ep_moe_v2(
                q,
                *weights,
                *pairs,
                gating,
                topk=topk,
                renormalize=True,
                mesh=mesh,
                capacity=capacity,
                height_rungs=1,
                commit_slab=True,
                weight_format=WeightFormat.FP4,
                rhs_qb=qb,
                hash_topk_ids=jax.device_put(ids, NamedSharding(mesh, P(AXIS))),
                wire_dtype=jnp.bfloat16,
                fp4_colscale=True,
                packed_scales=True,
                x_scale=q_scale,
                sharded_plan=True,
                tail_barrier=False,
                presum_rows=presum,
                presum_chips=presum,
                one_scatter=True,
                visit_ahead=visit_ahead,
            )
        ).astype(np.float32)
        assert [s.nbuf for s in observed] == [1] * len(observed) and observed
        return out

    drained, ahead = call(False), call(True)
    assert np.isfinite(ahead).all() and np.abs(ahead).max() > 0
    np.testing.assert_array_equal(ahead, drained)
