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
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.fused_moe.v2 import (
    AXIS,
    WeightFormat,
    fused_ep_moe_v2,
    host,
    kernel,
    layer,
    tuned_block_sizes,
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
    followed by the layer's `jnp.where(row_routes, combined, jnp.zeros_like(combined))`.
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
        row_routes = jnp.asarray([[True]] * active + [[False]] * padded)

        combined = layer._combine_arrivals(
            arrivals,
            arrival_scales,
            jnp.asarray(pos),
            jnp.asarray(mirror_pos),
            jnp.asarray(topk_weights),
            jnp.bfloat16,
        )
        out = np.asarray(jnp.where(row_routes, combined, jnp.zeros_like(combined)))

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


@pytest.mark.parametrize("split_div", [2, 4], ids=["half", "quarter"])
def test_split_stages_with_two_slabs_are_bit_exact(split_div):
    """4-tuple split-slab compute (g0, g1, rs0, rs1) matches fused bit for bit."""
    mesh = _mesh()
    ep = mesh.shape[AXIS]
    hidden, inter, e_total = SMALL["hidden"], SMALL["inter"], SMALL["e_total"]
    tokens, topk = SMALL["tokens"], SMALL["topk"]
    t_local = tokens // ep
    s0 = t_local // split_div
    assert 0 < s0 < t_local

    weights = _make_weights(
        mesh,
        26,
        hidden=hidden,
        inter=inter,
        e_total=e_total,
        weight_format=WeightFormat.FP8,
    )
    x, gating = _make_inputs(mesh, 27, tokens=tokens, hidden=hidden, e_total=e_total)
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP8,
        sharded_plan=True,
    )
    fused = fused_ep_moe_v2(x, *weights, gating, **common)

    q_all, rs_all = jax.jit(kernel.rowquant_fp8)(x)
    q_shards = np.asarray(q_all).reshape(ep, t_local, hidden // 128, 128)
    rs_shards = np.asarray(rs_all).reshape(ep, t_local, 1)
    g0_local = q_shards[:, :s0].reshape(ep * s0, hidden // 128, 128)
    g1_local = q_shards[:, s0:].reshape(ep * (t_local - s0), hidden // 128, 128)
    shard = NamedSharding(mesh, P(AXIS))
    g0 = jax.device_put(np.concatenate([g0_local] * ep, axis=0), shard)
    g1 = jax.device_put(np.concatenate([g1_local] * ep, axis=0), shard)
    rs0 = jax.device_put(rs_shards[:, :s0].reshape(ep * s0, 1), shard)
    rs1 = jax.device_put(rs_shards[:, s0:].reshape(ep * (t_local - s0), 1), shard)

    split = fused_ep_moe_v2(
        x,
        *weights,
        gating,
        stage="compute",
        routed=(g0, g1, rs0, rs1),
        **common,
    )
    np.testing.assert_array_equal(np.asarray(split), np.asarray(fused))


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


@pytest.mark.parametrize("pad_scale_rows", [False, True], ids=["scale_3d", "scale_2d"])
def test_fp4_prefill_trimmed_block512_tracks_dense_reference(
    monkeypatch, pad_scale_rows
):
    """Prefill FP4 (push_from_vmem=False) with trimmed inter and paired tail K-block."""
    mesh = _mesh()
    ep = mesh.shape[AXIS]
    e_total, hidden, inter, logical_inter, rhs_qb = 32, 1024, 1024, 768, 512
    tokens, topk = 1536, 4
    # Confirm this bucket takes the HBM-slab prefill_fp4 path (push_from_vmem=False).
    g_local = e_total // ep
    rows_alloc = host.ragged_stride_bound(tokens, topk, e_total, CAPACITY)
    _, push_from_vmem = kernel.density_choices(CAPACITY, rows_alloc, g_local, ep)
    assert not push_from_vmem

    weights, scales, decoded = _make_fp4_weights(
        mesh, 44, hidden=hidden, inter=inter, e_total=e_total, rhs_qb=rhs_qb
    )
    # The columns and rows past logical_inter stay random. The reference slices
    # them off, so a build that reads them fails the comparison.
    if pad_scale_rows:
        scales_in = (
            _row_padded_flat(mesh, scales[0], hidden, rhs_qb),
            _row_padded_flat(mesh, scales[1], inter, rhs_qb),
        )
    else:
        scales_in = tuple(scales)

    x, gating = _make_inputs(mesh, 45, tokens=tokens, hidden=hidden, e_total=e_total)
    # Spread the load over the experts so that every tail height rung runs. An
    # expert's rows are its run from each shard, padded to whole ROWBLKs.
    gating = gating + jnp.linspace(-2.0, 0.0, e_total)
    ids = np.asarray(lax.top_k(gating, topk)[1]).reshape(ep, -1)
    runs = np.stack([np.bincount(i, minlength=e_total) for i in ids])
    expert_rows = (-(-runs // host.ROWBLK) * host.ROWBLK).sum(axis=0)
    # An expert without rows runs no tile.
    tails = (expert_rows[expert_rows > 0] - 1) % CAPACITY + 1
    assert set(-(-tails // 32) * 32) == {32, 64, 96, 128}
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=rhs_qb,
        logical_intermediate_size=logical_inter,
    )
    # This shape is not in the timed set, so add it: the served DeepSeek-V4.1
    # shape takes the ladder, and its short rungs need a value check.
    key = (pltpu.get_tpu_info().chip_version, CAPACITY, hidden, inter, rhs_qb)
    monkeypatch.setattr(tuned_block_sizes, "DENSE_HEIGHT_LADDER", frozenset({key}))
    # Build afresh, and record that the build took the fused epilogue per rung.
    fused_calls = []
    real_fused = kernel.expert_ffn_blockscale_fused

    def spy(*args, **kwargs):
        fused_calls.append((args[0].shape[0], kwargs.get("logical_intermediate_size")))
        return real_fused(*args, **kwargs)

    # The cache keys do not include the ladder, so keep this build out of the
    # process-wide caches.
    monkeypatch.setattr(kernel, "_BUILD_CACHE", {})
    monkeypatch.setattr(layer, "_LAYER_SM_CACHE", {})
    monkeypatch.setattr(kernel, "expert_ffn_blockscale_fused", spy)
    out = fused_ep_moe_v2(x, *weights, *scales_in, gating, sharded_plan=True, **common)
    assert set(fused_calls) == {(rows, logical_inter) for rows in (32, 64, 96, 128)}
    decoded_w1 = jnp.concatenate(
        [
            decoded[0][:, :, :logical_inter],
            decoded[0][:, :, inter : inter + logical_inter],
        ],
        axis=-1,
    )
    decoded_w2 = decoded[1][:, :logical_inter, :]
    ref = _dense_reference(
        mesh, x, decoded_w1, decoded_w2, None, None, gating, topk=topk
    )
    error = _relative_l2(out, ref)
    worst = _worst_token_relative_l2(out, ref)
    assert error < FP8_RELATIVE_BOUND
    assert worst < FP8_TOKEN_BOUND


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


# --------------------------------------------------------------------------- #
# The row-padded flat fp4 scale operand.
#
# A 3-D f32 [E, K / qb, N] table is stored by torch_tpu with the block axis
# major whenever K / qb is not a whole sublane tile, and the kernel's operand
# is row-major, so every call re-lays the tables out. The [E * rows, N] form,
# rows = K / qb padded to the sublane tile, has only the one layout. It has to
# read exactly the values the 3-D form does.
# --------------------------------------------------------------------------- #


def _row_padded_flat(mesh, scale, k, rhs_qb):
    """`scale` [E, K / qb, N] as the [E * rows, N] row-padded flat operand.

    The padding rows are NaN, not zero: a kernel that read one would carry
    the NaN into the output rather than agree by accident.
    """
    s = np.asarray(scale)
    experts, blocks, n = s.shape
    rows = host.fp4_scale_rows(k, rhs_qb, padded=True)
    assert rows % host.U32_SUBLANE_TILE == 0 and rows >= blocks
    padded = np.full((experts, rows, n), np.nan, np.float32)
    padded[:, :blocks] = s
    return jax.device_put(
        padded.reshape(experts * rows, n), NamedSharding(mesh, P(AXIS))
    )


@pytest.mark.parametrize(
    "hidden,inter,rhs_qb",
    [
        # DeepSeek-V4.1's block counts (10 and 5), both off the sublane tile.
        (1280, 640, 128),
        # Several blocks on W1 and a single-block W2.
        (1024, 512, 512),
    ],
)
def test_fp4_row_padded_flat_scales_are_bit_exact(hidden, inter, rhs_qb):
    """The row-padded flat scale tables give the 3-D tables' output, bit for
    bit, at each weight schedule's default depth."""
    mesh = _mesh()
    e_total, topk, tokens = 32, 4, 256
    weights, scales, _ = _make_fp4_weights(
        mesh, 46, hidden=hidden, inter=inter, e_total=e_total, rhs_qb=rhs_qb
    )
    x, gating = _make_inputs(mesh, 47, tokens=tokens, hidden=hidden, e_total=e_total)
    flat = (
        _row_padded_flat(mesh, scales[0], hidden, rhs_qb),
        _row_padded_flat(mesh, scales[1], inter, rhs_qb),
    )
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=rhs_qb,
        sharded_plan=True,
    )
    ref = np.asarray(fused_ep_moe_v2(x, *weights, *scales, gating, **common))
    out = np.asarray(fused_ep_moe_v2(x, *weights, *flat, gating, **common))
    assert np.isfinite(out.astype(np.float32)).all()
    np.testing.assert_array_equal(out, ref)


def test_fp4_row_padded_flat_scales_refuse_the_wrong_row_count():
    """A flat table whose rows are not the padded block count is refused by
    name rather than read at the wrong expert offsets."""
    mesh = _mesh()
    hidden, inter, rhs_qb, e_total = 1280, 640, 128, 32
    weights, scales, _ = _make_fp4_weights(
        mesh, 48, hidden=hidden, inter=inter, e_total=e_total, rhs_qb=rhs_qb
    )
    x, gating = _make_inputs(mesh, 49, tokens=256, hidden=hidden, e_total=e_total)
    unpadded = tuple(
        jax.device_put(
            np.asarray(s).reshape(-1, s.shape[-1]), NamedSharding(mesh, P(AXIS))
        )
        for s in scales
    )
    with pytest.raises(ValueError, match="row-padded flat"):
        fused_ep_moe_v2(
            x,
            *weights,
            *unpadded,
            gating,
            topk=4,
            renormalize=True,
            mesh=mesh,
            capacity=CAPACITY,
            weight_format=WeightFormat.FP4,
            rhs_qb=rhs_qb,
        )


# ---------------------------------------------------------------------------
# Static expert layout (vllm_torchtpu/expert_placement.py): the weights sit
# in slot order, spare slots hold replicas, and `expert_slot` maps the
# selected global ids to slots after selection.


def _placement_slots(rng, e_total, spare, ep=EP):
    """(expert of each slot, [experts, replicas] slot table) for a random
    layout with `spare` extra slots per shard holding replicas."""
    g_local = e_total // ep
    ranks = [list(r) for r in rng.permutation(e_total).reshape(ep, g_local)]
    hot = rng.choice(e_total, size=ep * spare, replace=False)
    for i, e in enumerate(hot):
        r = next(r for r in (np.arange(ep) + i) % ep if e not in ranks[r])
        while len(ranks[r]) >= g_local + spare:
            r = (r + 1) % ep
            while e in ranks[r]:
                r = (r + 1) % ep
        ranks[r].append(int(e))
    width = g_local + spare
    expert_of_slot = np.array([e for held in ranks for e in held])
    held_at = [list(np.flatnonzero(expert_of_slot == e)) for e in range(e_total)]
    reps = max(len(h) for h in held_at)
    table = np.array([h + [-1] * (reps - len(h)) for h in held_at], np.int32)
    assert expert_of_slot.size == ep * width
    return expert_of_slot, table


def _placed_fp4_case(
    mesh, rng, *, e_total, spare, tokens, hidden, inter, topk, routing
):
    weights, scales, _ = _make_fp4_weights(
        mesh, 52, hidden=hidden, inter=inter, e_total=e_total, rhs_qb=512
    )
    x, gating = _make_inputs(mesh, 53, tokens=tokens, hidden=hidden, e_total=e_total)
    expert_of_slot, slot_table = _placement_slots(rng, e_total, spare)
    expert_sharding = NamedSharding(mesh, P(AXIS))

    def to_slot_order(a):
        return jax.device_put(np.asarray(a)[expert_of_slot], expert_sharding)

    extra = {}
    if routing == "score_bias":
        extra["score_bias"] = jnp.asarray(
            rng.normal(size=(e_total,)).astype(np.float32)
        )
    elif routing == "hash":
        extra["hash_topk_ids"] = _make_hash_ids(
            mesh, 55, tokens=tokens, topk=topk, e_total=e_total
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
        **extra,
    )
    placed_weights = tuple(to_slot_order(a) for a in (*weights, *scales))
    return x, gating, weights, scales, placed_weights, slot_table, common


@pytest.mark.parametrize("spare", [0, 1])
@pytest.mark.parametrize("routing", ["topk", "score_bias", "hash"])
def test_expert_slot_placement_is_bit_exact(routing, spare):
    """A static layout moves experts between shards and nothing else.

    The weights go in slot order, `expert_slot` maps each global expert to
    its slots after selection, and every token must come out with the same
    bits as the unplaced layer -- on the served fp4 block-512 form, for the
    plain top-k, the bias-corrected top-k and the hash-table selections, with
    and without spare slots holding replicas. The control checks the
    layout really moved experts across shards.
    """
    mesh = _mesh()
    rng = np.random.default_rng(54 + spare)
    x, gating, weights, scales, placed_weights, slot_table, common = _placed_fp4_case(
        mesh,
        rng,
        e_total=32,
        spare=spare,
        tokens=256,
        hidden=1024,
        inter=512,
        topk=4,
        routing=routing,
    )
    identity = fused_ep_moe_v2(x, *weights, *scales, gating, **common)
    placed = fused_ep_moe_v2(
        x, *placed_weights, gating, expert_slot=jnp.asarray(slot_table), **common
    )
    np.testing.assert_array_equal(np.asarray(placed), np.asarray(identity))
    if spare:
        return
    unmapped = fused_ep_moe_v2(x, *placed_weights, gating, **common)
    assert not np.array_equal(np.asarray(unmapped), np.asarray(identity))


def test_thirteen_slot_layout_is_bit_exact_at_the_dp32_shape():
    """The DP32 per-device shape on eight shards: 96 logical experts over 8
    shards is 12 per device, and one spare slot makes 13 (104 physical),
    the geometry the DSv4.1-Flash DP32 layout uses."""
    mesh = _mesh()
    rng = np.random.default_rng(61)
    x, gating, weights, scales, placed_weights, slot_table, common = _placed_fp4_case(
        mesh,
        rng,
        e_total=96,
        spare=1,
        tokens=1152,
        hidden=1024,
        inter=512,
        topk=6,
        routing="score_bias",
    )
    assert slot_table.shape == (96, 2)
    identity = fused_ep_moe_v2(x, *weights, *scales, gating, **common)
    placed = fused_ep_moe_v2(
        x, *placed_weights, gating, expert_slot=jnp.asarray(slot_table), **common
    )
    np.testing.assert_array_equal(np.asarray(placed), np.asarray(identity))


def test_replica_rows_split_evenly_between_the_copies():
    """The token-row rule sends row r's pick of e to copy (row_base + r) mod
    replicas(e): rows that all pick e alternate between its two slots
    exactly, the base row shifts the parity, and an expert with one slot
    keeps it. Positions in the [rows, K] selection are kept."""
    rng = np.random.default_rng(71)
    e_total, ep, rows, topk = 32, EP, 1024, 4
    _, table = _placement_slots(rng, e_total, 1, ep=ep)
    replicated = [e for e in range(e_total) if table[e, 1] >= 0]
    single = [e for e in range(e_total) if table[e, 1] < 0]
    assert replicated and single
    e, s = replicated[0], single[0]
    ids = np.stack([rng.choice(e_total, size=topk, replace=False) for _ in range(rows)])
    ids[:, 0] = e
    ids[:, 1] = s
    for row_base in (0, 5):
        slots = np.asarray(
            layer._to_slots(jnp.asarray(ids, jnp.int32), jnp.asarray(table), row_base)
        )
        parity = (np.arange(rows) + row_base) % 2
        np.testing.assert_array_equal(
            slots[:, 0], np.where(parity == 0, table[e, 0], table[e, 1])
        )
        np.testing.assert_array_equal(slots[:, 1], np.full(rows, table[s, 0]))
        # Every other pick lands on one of its expert's slots.
        for k in (2, 3):
            held = table[ids[:, k]]
            assert np.all((slots[:, k] == held[:, 0]) | (slots[:, k] == held[:, 1]))


def test_to_slots_pallas_matches_numpy_reference_at_production_layout():
    """moe_v2_to_slots matches NumPy at (384, 4), mixed replicas, partial tile."""
    rng = np.random.default_rng(73)
    experts, max_replicas = 384, 4
    # Mixed replica counts 1..4 across >128 experts and >128 flat slots.
    n_rep = np.array([(e % max_replicas) + 1 for e in range(experts)], dtype=np.int32)
    table = np.full((experts, max_replicas), -1, dtype=np.int32)
    next_slot = 0
    for e in range(experts):
        for r in range(n_rep[e]):
            table[e, r] = next_slot
            next_slot += 1
    # 1030 * 6 = 6180 pairs (>= 4096 Pallas threshold, not a multiple of 2048 tile).
    rows, topk, row_base = 1030, 6, 13
    ids = rng.integers(0, experts, size=(rows, topk), dtype=np.int32)
    got = np.asarray(
        jax.jit(layer._to_slots)(
            jnp.asarray(ids), jnp.asarray(table), jnp.int32(row_base)
        )
    )
    tok = row_base + np.arange(rows, dtype=np.int32)[:, None]
    rep = np.remainder(tok, n_rep[ids])
    expected = table[ids, rep]
    np.testing.assert_array_equal(got, expected)


def test_expert_load_counts_the_rows_per_physical_slot():
    """With an accumulator the layer returns it plus this step's rows per
    physical slot, the same on every shard, and the output is unchanged."""
    mesh = _mesh()
    e_total, tokens, topk = 32, 256, 4
    weights, scales, _ = _make_fp4_weights(
        mesh, 81, hidden=1024, inter=512, e_total=e_total, rhs_qb=512
    )
    x, gating = _make_inputs(mesh, 82, tokens=tokens, hidden=1024, e_total=e_total)
    hash_ids = _make_hash_ids(mesh, 83, tokens=tokens, topk=topk, e_total=e_total)
    common = dict(
        topk=topk,
        renormalize=True,
        mesh=mesh,
        capacity=CAPACITY,
        weight_format=WeightFormat.FP4,
        rhs_qb=512,
        sharded_plan=True,
        scoring_fn="sqrtsoftplus",
        hash_topk_ids=hash_ids,
    )
    plain = fused_ep_moe_v2(x, *weights, *scales, gating, **common)
    load = jnp.full((e_total,), 5, jnp.int32)
    out, updated = fused_ep_moe_v2(
        x, *weights, *scales, gating, expert_load=load, **common
    )
    np.testing.assert_array_equal(np.asarray(out), np.asarray(plain))
    expected = 5 + np.bincount(np.asarray(hash_ids).ravel(), minlength=e_total)
    np.testing.assert_array_equal(np.asarray(updated), expected)
