# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interpret-mode checks of the compressor phase against its JAX reference."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41.kernels import compressor as cp

from .helpers import interpret_params
from .references import compressor as compressor_ref

pytestmark = pytest.mark.cpu_test


def _case(spec, rng, rows_per_request, requests):
    hidden = spec.hidden
    weight = (rng.standard_normal((hidden, spec.width)) * 0.02).astype(np.float32)
    norms = cp.pack_norms(rng.uniform(0.5, 1.5, 512), rng.uniform(0.5, 1.5, 128))
    wk = cp.pack_wk((rng.standard_normal((128, 512)) * 0.05).astype(np.float32))
    x = rng.standard_normal((spec.rows, hidden)).astype(np.float32)
    positions = np.zeros(spec.rows, np.int32)
    owners = np.full(spec.rows, -1, np.int32)
    for b in range(requests):
        start = int(rng.integers(0, 5000))
        for i in range(rows_per_request):
            positions[b * rows_per_request + i] = start + i
            owners[b * rows_per_request + i] = b
    records = 8 * (requests + 1)
    states = rng.standard_normal((records, spec.width)).astype(np.float32)
    ring_base = (np.arange(requests, dtype=np.int32) + 1) * 8
    angles = rng.uniform(0, 6.3, (spec.rows, 32)).astype(np.float32)
    rope = np.concatenate((np.cos(angles), np.sin(angles)), 1).astype(np.float32)
    return weight, norms, wk, x, positions, owners, states, ring_base, rope


@pytest.mark.parametrize("ratio", [2, 1])
@pytest.mark.parametrize("rows_per_request,requests,rows", [(1, 5, 8), (6, 2, 16)])
def test_matches_reference(ratio, rows_per_request, requests, rows):
    rng = np.random.default_rng(ratio * 10 + rows)
    spec = cp.CompressorSpec(
        rows=rows, ratio=ratio, hidden=512, chunk_columns=256, depth=2
    )
    weight, norms, wk, x, positions, owners, states, ring_base, rope = _case(
        spec, rng, rows_per_request, requests
    )
    layers = 2
    w_all = np.stack([cp.pack_weight(spec, weight), cp.pack_weight(spec, weight * 0.5)])
    call = cp.compressor_call(spec, layers, requests, interpret=interpret_params())
    args = [
        jnp.array([3], jnp.int32),  # three iterations end on layer 0
        jnp.asarray(positions),
        jnp.asarray(owners),
        jnp.asarray(ring_base),
        jnp.asarray(x, jnp.bfloat16),
        jnp.asarray(rope),
        jnp.asarray(positions[:, None]),
        jnp.asarray(owners[:, None]),
        jnp.asarray(w_all),
        jnp.asarray(np.stack([norms, norms])),
        jnp.asarray(np.stack([wk, wk])),
    ]
    if ratio == 2:
        args.append(jnp.asarray(cp.ring_records(states)))
    got = call(*args)
    want = compressor_ref.reference(
        spec,
        jnp.asarray(x, jnp.bfloat16),
        w_all[0],
        norms,
        wk,
        rope,
        jnp.asarray(positions),
        jnp.asarray(owners),
        jnp.asarray(states),
        jnp.asarray(ring_base),
    )
    valid = (owners >= 0) & ((positions + 1) % ratio == 0)
    assert valid.any()
    np.testing.assert_array_equal(
        np.asarray(got["words"])[valid], np.asarray(want["words"])[valid]
    )
    np.testing.assert_array_equal(
        np.asarray(got["scales"])[valid], np.asarray(want["scales"])[valid]
    )
    keys_got = np.asarray(got["keys"])[:, :rows][:, valid]
    keys_want = np.asarray(want["keys"])[:, :rows][:, valid]
    np.testing.assert_array_equal(keys_got, keys_want)
    if ratio == 2:
        np.testing.assert_array_equal(np.asarray(got["ring"]), np.asarray(want["ring"]))


def test_pow2_exponent_bits():
    x = jnp.asarray(
        np.array([1.0, 1.5, 2.0**-15, 2.0**-15 * 1.01, 3.0, 0.5], np.float32)
    )
    exact = np.asarray(cp.pow2_exponent(x, xla_quirk=False))
    np.testing.assert_array_equal(exact, [0, 1, -15, -14, 2, -1])
    quirk = np.asarray(cp.pow2_exponent(x, xla_quirk=True))
    np.testing.assert_array_equal(quirk, [0, 1, -14, -14, 2, -1])


def _run(spec, requests, operands, pool):
    """One call of layer 0; ``operands`` = (positions, owners, x, rope, weight,
    norms, wk)."""
    positions, owners, x, rope, weight, norms, wk = operands
    call = cp.compressor_call(spec, 1, requests, interpret=interpret_params())
    args = [
        jnp.array([1], jnp.int32),
        jnp.asarray(positions),
        jnp.asarray(owners),
        jnp.asarray((np.arange(requests, dtype=np.int32) + 1) * 8),
        jnp.asarray(x, jnp.bfloat16),
        jnp.asarray(rope),
        jnp.asarray(positions[:, None]),
        jnp.asarray(owners[:, None]),
        jnp.asarray(weight),
        jnp.asarray(norms[None]),
        jnp.asarray(wk[None]),
    ]
    if spec.ratio == 2:
        args.append(pool)
    return {k: np.asarray(v) for k, v in call(*args).items()}


def _rows(a, picked, pad, fill):
    tail = np.full((pad, *a.shape[1:]), fill, a.dtype)
    return np.concatenate([a[picked], tail])


@pytest.mark.parametrize("ratio", [2, 1])
@pytest.mark.parametrize("rows_per_request,requests", [(6, 32), (6, 64), (1, 24)])
def test_owned_rows_match_all_rows(ratio, rows_per_request, requests):
    """Full DP (verify T192 / T384): the rank owning requests b % 8 == r
    runs the phase on its rows only; every output row equals the all-rows
    call's, bit for bit."""
    rows = requests * rows_per_request
    rng = np.random.default_rng(ratio * 7 + rows)
    tpu = jax.devices()[0].platform == "tpu"
    hidden = 5120 if tpu else 512
    spec = cp.CompressorSpec(rows=rows, ratio=ratio, hidden=hidden)
    weight, norms, wk, x, positions, owners, states, _, rope = _case(
        spec, rng, rows_per_request, requests
    )
    weight = cp.pack_weight(spec, weight)[None]
    pool = jnp.asarray(cp.ring_records(states)) if ratio == 2 else None
    full = _run(spec, requests, (positions, owners, x, rope, weight, norms, wk), pool)
    for rank in range(8) if tpu else (0, 3, 7):
        mine = [
            b * rows_per_request + i
            for b in range(rank, requests, 8)
            for i in range(rows_per_request)
        ]
        n = -(-len(mine) // 8) * 8
        pad = n - len(mine)
        own = cp.CompressorSpec(rows=n, ratio=ratio, hidden=hidden)
        operands = (
            _rows(positions, mine, pad, 0),
            _rows(owners, mine, pad, -1),
            _rows(x, mine, pad, 0),
            _rows(rope, mine, pad, 0),
            weight,
            norms,
            wk,
        )
        got = _run(own, requests, operands, pool)
        k = len(mine)
        np.testing.assert_array_equal(got["words"][:k], full["words"][mine])
        np.testing.assert_array_equal(got["scales"][:k], full["scales"][mine])
        np.testing.assert_array_equal(got["keys"][:, :k], full["keys"][:, mine])
        if ratio == 2:
            np.testing.assert_array_equal(got["ring"][:k], full["ring"][mine])
