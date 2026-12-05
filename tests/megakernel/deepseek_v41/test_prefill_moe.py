# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill MoE (router, own sort, dispatch, visits, push, combine)
against its plain-JAX reference."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_moe as pm

from .helpers import interpret_params, tpu_only
from .references import prefill_moe as prefill_moe_ref

RANKS = 8


def _spec(window, **options):
    return pm.PrefillMoESpec(
        window=window,
        hidden=1024,
        experts=16,
        intermediate=1536,
        logical=1408,
        bodies=(32, 64),
        slots=3,
        **options,
    )


def _shared(rng, spec):
    h, si = spec.hidden, spec.shared_inter

    def fp8(shape):
        return np.asarray((rng.standard_normal(shape) * 64).astype(jnp.float8_e4m3fn))

    return (
        fp8((h, 2 * si)),
        (rng.uniform(0.5, 1, 2 * si) * 2.0**-11).astype(np.float32),
        fp8((si, h)),
        (rng.uniform(0.5, 1, h) * 2.0**-11).astype(np.float32),
    )


def _stock(rng, spec):
    e, h, i = spec.experts, spec.hidden, spec.intermediate
    codes13 = rng.integers(0, 16, (e, h, 2 * i)).astype(np.uint8)
    codes13[:, :, spec.logical : i] = 0
    codes13[:, :, i + spec.logical :] = 0
    codes2 = rng.integers(0, 16, (e, i, h)).astype(np.uint8)
    codes2[:, spec.logical :] = 0
    w1s = (rng.uniform(0.5, 1, (e, h // 512, 2 * i)) * 2.0**-9).astype(np.float32)
    w2s = (rng.uniform(0.5, 1, (e, i // 512, h)) * 2.0**-9).astype(np.float32)
    experts = (
        codes13.view(jnp.float4_e2m1fn),
        w1s,
        codes2.view(jnp.float4_e2m1fn),
        w2s,
    )
    router = (
        (rng.standard_normal((e, h)) * 0.05).astype(jnp.bfloat16),
        (rng.standard_normal(e) * 0.1).astype(np.float32),
    )
    return router, experts


def _named(spec, router, experts, shared=None):
    """One layer's operands by name (each expert family: one per-layer array,
    every rank's stock array along the expert axis)."""
    packed = [pm.pack_experts(spec, r, *experts) for r in range(RANKS)]
    arrays = {
        "router_w": jnp.asarray(router[0]).T[None],
        "router_b": jnp.asarray(router[1]).reshape(1, 1, -1),
    }
    for j, name in enumerate(("x_w13", "x_w1s", "x_w2", "x_w2s")):
        arrays[name] = [jnp.asarray(np.concatenate([p[j] for p in packed]))]
    if shared is not None:
        w13, s13, w2, s2 = shared
        arrays |= {
            "s_w13": jnp.asarray(w13)[None],
            "s_s13": jnp.asarray(s13).reshape(1, 1, -1),
            "s_w2": jnp.asarray(w2)[None],
            "s_s2": jnp.asarray(s2).reshape(1, 1, -1),
        }
    return arrays


def _arrays(spec, router, experts, shared=None):
    return pm.weight_operands(spec, _named(spec, router, experts, shared))


@pytest.mark.parametrize(
    "window,valid,shard_of_rank,same_token,shared",
    [
        (256, 250, (), False, False),
        (256, 256, (0, 1, 6, 7, 2, 3, 4, 5), False, False),
        # Every row the same token: one expert per pick takes every row
        # (several passes of the largest body).
        (256, 256, (), True, False),
        # The shared expert in two row chunks.
        (512, 500, (), False, True),
        # Packed pieces: padding between them.
        (
            256,
            ((0, 13), (16, 26), (32, 45), (0, 0), (80, 98), (240, 249)),
            (),
            False,
            False,
        ),
    ],
)
def test_prefill_moe_matches_reference(
    window, valid, shard_of_rank, same_token, shared, **options
):
    tpu_only("bit-exact against the reference only when compiled")
    if jax.device_count() < RANKS:
        pytest.skip(f"needs {RANKS} devices")
    spec = _spec(
        window,
        shard_of_rank=shard_of_rank,
        shared=shared,
        shared_inter=512,
        shared_rows=32,
        **options,
    )
    valid = jnp.array([(0, valid)] if np.isscalar(valid) else valid, jnp.int32)
    valid = valid.reshape(-1)
    rng = np.random.default_rng(window + int(valid[-1]))
    router, experts = _stock(rng, spec)
    shared_w = _shared(rng, spec) if shared else None
    x = rng.standard_normal((window, spec.hidden)).astype(jnp.bfloat16)
    if same_token:
        x[:] = x[:1]
    mesh = Mesh(np.array(jax.devices()[:RANKS]), ("x",))
    call = pm.prefill_moe_call(mesh, spec, 1, 1, interpret=interpret_params())
    xs = jax.device_put(jnp.asarray(x), NamedSharding(mesh, P("x")))
    y, ids, w = call(
        jnp.array([1, 0], jnp.int32),
        valid,
        xs,
        *_arrays(spec, router, experts, shared_w),
    )
    on_tpu = jax.devices()[0].platform == "tpu"
    shared_y = None
    if shared:
        rows = spec.shared_chunk_rows
        kernel_form = {  # the products in the kernel's shapes
            "dot": prefill_moe_ref.kernel_form_dot(rows, pm.SHARED_COLS),
            "dot2": prefill_moe_ref.kernel_form_dot(rows, pm.SHARED_OUT_COLS),
        }
        shared_y = jnp.concatenate(
            [
                prefill_moe_ref.shared_reference(
                    jnp.asarray(x[o : o + spec.own]), *shared_w, **kernel_form
                )
                for o in range(0, window, spec.own)
            ]
        )
    want_y, want_w, want_i = prefill_moe_ref.reference_moe(
        jnp.asarray(x),
        router,
        experts,
        valid,
        logical=spec.logical,
        shared=shared_y,
        swiglu=prefill_moe_ref.swiglu_in_kernel if on_tpu else pm.routed.swiglu,
    )
    np.testing.assert_array_equal(np.asarray(ids)[:, :8], np.asarray(want_i))
    np.testing.assert_array_equal(
        np.asarray(w)[:, :8].view(np.uint32), np.asarray(want_w).view(np.uint32)
    )
    got = np.asarray(y.astype(jnp.float32))
    want = np.asarray(want_y.astype(jnp.float32))
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), (
        f"{(got != want).sum()} of {got.size} differ, max {np.abs(got - want).max()}"
    )


@pytest.mark.parametrize("same_token", [False, True])
def test_rolled_blocks_match_reference(same_token):
    test_prefill_moe_matches_reference(256, 250, (), same_token, False, rolled=True)


@pytest.mark.cpu_test
def test_loop_operand_selects_the_layer():
    """(iterations, first_layer): one iteration from layer 1 of two layers
    (the router stacked, the experts one operand per layer) equals the
    single-layer call on layer 1's weights."""
    if jax.device_count() < RANKS:
        pytest.skip(f"needs {RANKS} devices")
    spec = _spec(256)
    rng = np.random.default_rng(7)
    layers = [_stock(rng, spec) for _ in range(2)]
    x = rng.standard_normal((256, spec.hidden)).astype(jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:RANKS]), ("x",))
    xs = jax.device_put(jnp.asarray(x), NamedSharding(mesh, P("x")))
    named = [_named(spec, router, experts) for router, experts in layers]
    both = {  # the router stacked, the experts one operand per layer
        n: a + b if n.startswith("x_") else jnp.concatenate([a, b])
        for n, a, b in ((n, named[0][n], named[1][n]) for n in named[0])
    }
    two = pm.prefill_moe_call(mesh, spec, 2, 2, interpret=interpret_params())
    one = pm.prefill_moe_call(mesh, spec, 1, 1, interpret=interpret_params())
    valid = jnp.array([0, 256], jnp.int32)
    from_one = pm.weight_operands(spec, named[1])
    got = two(jnp.array([1, 1], jnp.int32), valid, xs, *pm.weight_operands(spec, both))
    want = one(jnp.array([1, 0], jnp.int32), valid, xs, *from_one)
    got, want = got[0], want[0]
    assert np.array_equal(
        np.asarray(got.astype(jnp.float32)), np.asarray(want.astype(jnp.float32))
    )
