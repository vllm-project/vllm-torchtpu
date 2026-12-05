# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interpret-mode checks of the routed-expert visits and the router."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh

from vllm_torchtpu.megakernel.deepseek_v41.kernels import experts

from .helpers import interpret_params
from .references import experts as experts_ref

pytestmark = pytest.mark.cpu_test

RANKS = 8
# Bound on the relative L2 distance of an expert-TP term from its FP64 value
# on the same FP8 rows.
FP64_REL_L2 = 0.05


def test_pack_fp4_matches_kernel_bitcast():
    codes = np.random.default_rng(0).integers(0, 16, (64, 128)).astype(np.uint8)
    values = codes.view(jnp.float4_e2m1fn)
    words = experts.pack_fp4(values)

    def kernel(w_ref, o_ref):
        o_ref[...] = pltpu.bitcast(w_ref[...], jnp.float4_e2m1fn).astype(jnp.float32)

    got = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((64, 128), jnp.float32),
        interpret=interpret_params(),
    )(jnp.asarray(words))
    np.testing.assert_array_equal(np.asarray(got), values.astype(np.float32))
    np.testing.assert_array_equal(
        experts_ref.unpack_fp4(words), values.astype(np.float32)
    )


def test_route_matches_top_k():
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((16, 384)).astype(np.float32)
    bias = (rng.standard_normal((1, 384)) * 0.1).astype(np.float32)
    weights, ids = experts.route(jnp.asarray(logits), jnp.asarray(bias))
    scores = np.sqrt(np.logaddexp(logits, 0.0))
    # Ties go to the lowest id: a stable sort of the negated keys.
    want = np.argsort(-(scores + bias), axis=1, kind="stable")[:, :6]
    np.testing.assert_array_equal(np.asarray(ids), want)
    picked = np.take_along_axis(scores, want, axis=1)
    want_w = picked / picked.sum(axis=1, keepdims=True) * experts.ROUTE_SCALE
    np.testing.assert_allclose(np.asarray(weights), want_w, rtol=1e-5)


def _small_spec(layout, split=RANKS):
    # TP slices of 160 (split 8) or 320 (split 4) columns: a 64-lane or 128-lane
    # gate/up tail after the whole lane tiles.
    return experts.ExpertSpec(
        layout=layout,
        rows=8,
        hidden=1024,
        intermediate=1536,
        logical=1408 if layout == "ep" else 1280,
        experts=16,
        split=split,
        slots=2,
    )


def _stock_layer(rng, spec):
    """Random stock-format arrays of one layer, zero past the logical width."""
    e, h, i = spec.experts, spec.hidden, spec.intermediate
    codes13 = rng.integers(0, 16, (e, h, 2 * i)).astype(np.uint8)
    codes13[:, :, spec.logical : i] = 0
    codes13[:, :, i + spec.logical :] = 0
    codes2 = rng.integers(0, 16, (e, i, h)).astype(np.uint8)
    codes2[:, spec.logical :] = 0
    w1s = (rng.uniform(0.5, 1, (e, h // 512, 2 * i)) * 2.0**-9).astype(np.float32)
    w2s = (rng.uniform(0.5, 1, (e, i // 512, h)) * 2.0**-9).astype(np.float32)
    return (
        codes13.view(jnp.float4_e2m1fn),
        w1s,
        codes2.view(jnp.float4_e2m1fn),
        w2s,
    )


@pytest.mark.parametrize("tokens", [8, 16])
@pytest.mark.parametrize("layout,split", [("ep", 8), ("tp", 8), ("tp", 4)])
def test_expert_visits_match_reference(layout, split, tokens):
    if jax.device_count() < RANKS:
        pytest.skip(f"needs {RANKS} devices")
    rng = np.random.default_rng(0)
    spec = _small_spec(layout, split)
    w13, w1s, w2, w2s = _stock_layer(rng, spec)
    visits = 3
    if layout == "ep":
        local = spec.local_experts
        arrays = {
            "w13": np.stack(
                [
                    experts.pack_fp4(w13[r * local : (r + 1) * local])
                    for r in range(RANKS)
                ]
            ),
            "w1s": np.stack(
                [
                    experts.pad_scale_rows(
                        w1s[r * local : (r + 1) * local], spec.gate_up_scale_rows
                    )
                    for r in range(RANKS)
                ]
            ),
            "w2": np.stack(
                [
                    experts.pack_fp4(w2[r * local : (r + 1) * local])
                    for r in range(RANKS)
                ]
            ),
            "w2s": np.stack(
                [
                    experts.pad_scale_rows(
                        w2s[r * local : (r + 1) * local], spec.down_scale_rows
                    )
                    for r in range(RANKS)
                ]
            ),
        }
    else:
        local = spec.local_experts

        def group(r):
            lo = r // split * local
            return (a[lo : lo + local] for a in (w13, w1s, w2, w2s))

        arrays = {
            "w": np.stack([experts.pack_tp(spec, r, *group(r)) for r in range(RANKS)])
        }
    arrays = {k: jnp.asarray(v)[:, None] for k, v in arrays.items()}  # one layer
    expert = np.tile(np.array([0, 1, 1], np.int32), RANKS)
    weight = rng.uniform(0.1, 1, RANKS * visits * 8).astype(np.float32)
    if tokens <= spec.rows:  # dense feed: every row, in order
        rows = np.tile(np.arange(8, dtype=np.int32), RANKS * visits)
    else:  # five routed rows and three padding rows per visit
        picks = [rng.choice(tokens, 8, replace=False) for _ in range(RANKS * visits)]
        rows = np.concatenate(picks).astype(np.int32)
        weight.reshape(-1, 8)[:, 5:] = 0
    count = np.full((RANKS,), visits, np.int32)
    x = rng.standard_normal((tokens, spec.hidden)).astype(jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:RANKS]), ("x",))
    call = experts.experts_call(mesh, spec, 1, tokens, interpret=interpret_params())
    got = call(
        jnp.array([1], jnp.int32),
        *map(jnp.asarray, (expert, rows, weight, count, x)),
        *(arrays[name] for name in spec.shapes(1)),
    )
    got = np.asarray(got).reshape(RANKS, -1, spec.hidden)[:, :tokens]
    on_tpu = jax.devices()[0].platform == "tpu"
    for r in range(RANKS):
        want = np.zeros((tokens, spec.hidden), np.float32)
        exact = np.zeros((tokens, spec.hidden))
        for v in range(visits):
            e = expert[r * visits + v]
            ws = weight[(r * visits + v) * 8 : (r * visits + v + 1) * 8]
            ids = rows[(r * visits + v) * 8 : (r * visits + v + 1) * 8]
            if layout == "ep":
                g = r * spec.local_experts + e
                term = experts_ref.reference_expert(
                    x[ids], ws, w13[g], w1s[g], w2[g], w2s[g], logical=spec.logical
                )
            else:
                term = experts_ref.reference_tp_term(
                    spec,
                    r,
                    np.asarray(arrays["w"][r, 0, e]),
                    x[ids],
                    ws,
                )
                g = r // split * spec.local_experts + e
                stock = (w13[g], w1s[g], w2[g], w2s[g])
                np.add.at(
                    exact, ids, experts_ref.exact_term(spec, x[ids], ws, *stock, r)
                )
            np.add.at(want, ids, np.asarray(term))
        if layout == "tp":
            # Evaluated on the TPU the plain-JAX reference itself moves by a
            # few percent from its CPU value: expert-TP is held to FP64 there.
            error = np.linalg.norm(got[r] - exact) / np.linalg.norm(exact)
            assert error < FP64_REL_L2, error
            if on_tpu:
                continue
        np.testing.assert_allclose(
            got[r], want, rtol=1e-5, atol=1e-6 * np.abs(want).max()
        )
