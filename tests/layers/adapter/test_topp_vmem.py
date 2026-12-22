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
"""TPU_SAMPLER_TOPP_VMEM_KERNEL (CPU): the JAX port of the COARSE search
equals `top_k_top_p._float32_bsearch(low_bits=16)`, and the Pallas kernel
(interpret mode) returns the threshold of the search whose masses are summed
in the modelled XLA TPU order. CPU XLA's own reduce order differs from TPU,
so the kernel is checked against the numpy order model here and against
XLA on TPU in the exos probe."""

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter.sample import top_k_top_p as sampling
from vllm_torchtpu.layers.adapter.sample import topp_vmem as tv

V = 200064


def _exact_probs(rng, rows, vocab):
    """bf16 multiples of 2**-24 whose sums are exact in float32 in any order."""
    k = rng.integers(0, 256, size=(rows, vocab))
    k[rng.random((rows, vocab)) < 0.3] = 0
    return (k.astype(np.float32) * np.float32(2.0**-24)).astype(jnp.bfloat16)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_search_port_matches_torch(seed):
    rng = np.random.default_rng(seed)
    rows, vocab = 8, 4096
    probs = _exact_probs(rng, rows, vocab)
    total = probs.astype(np.float32).sum(-1)
    p = (total * rng.choice([0.0, 0.3, 0.9, 0.999, 1.0, 1.5], size=rows)).astype(np.float32)
    p[0] = np.float32(np.asarray(probs[0].astype(np.float32)).max())  # tie at a value
    tp = torch.from_numpy(probs.astype(np.float32)).to(torch.bfloat16)
    tpp = torch.from_numpy(p)

    def predicate(thr):
        keep = tp.to(torch.float32) >= thr.unsqueeze(-1)
        mass = torch.where(keep, tp.to(torch.float32), 0.0).sum(-1).to(torch.bfloat16)
        return mass < tpp

    want = sampling._float32_bsearch((rows,), predicate, tp.device, 16)
    x32 = jnp.asarray(probs).astype(jnp.float32)
    jp = jnp.asarray(p)

    def mass_lt_p(thr):  # exact f32 sum (CPU XLA's bf16 reduce rounds per add)
        m = jnp.sum(jnp.where(x32 >= thr[:, None], x32, 0.0), axis=-1)
        return m.astype(jnp.bfloat16).astype(jnp.float32) < jp

    got = tv.search((rows,), mass_lt_p)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.int32), want.numpy().view(np.int32)
    )


def _model_threshold(probs, p, win):
    x32 = np.asarray(probs.astype(np.float32))

    def mass_lt_p(thr):
        thr = np.asarray(thr)
        w = np.where(x32 >= thr[:, None], x32, np.float32(0))
        m = tv.model_mass_np(w, win).astype(jnp.bfloat16).astype(np.float32)
        return jnp.asarray(m < p)

    # eager search (numpy masses per step)
    return tv.search((probs.shape[0],), mass_lt_p)


def _cases(rng, rows):
    """random / adversarial bf16 probability rows and p."""
    out = []
    logits = rng.normal(0, rng.choice([1.0, 4.0, 8.0]), size=(rows, V)).astype(np.float32)
    pr = np.exp(logits - logits.max(-1, keepdims=True))
    pr = (pr / pr.sum(-1, keepdims=True)).astype(jnp.bfloat16)
    out.append(pr)
    eq = np.full((rows, V), 1.0 / V, np.float32).astype(jnp.bfloat16)  # all equal
    out.append(eq)
    oh = np.zeros((rows, V), np.float32)
    oh[np.arange(rows), rng.integers(0, V, rows)] = 1.0
    out.append(oh.astype(jnp.bfloat16))
    nu = (np.float32(1.0 / V) * (1 + 0.01 * rng.integers(0, 3, size=(rows, V)))).astype(jnp.bfloat16)
    out.append(nu)
    return out


def _ps(rng, probs):
    """p values at exact partial masses and their neighbours."""
    rows = probs.shape[0]
    x = np.asarray(probs.astype(np.float32))
    srt = -np.sort(-x, axis=1)
    cs = np.cumsum(srt, axis=1, dtype=np.float32)
    k = rng.integers(0, 2000, rows)
    base = cs[np.arange(rows), k]
    which = rng.integers(0, 4, rows)
    p = np.where(which == 0, base, np.where(which == 1, np.nextafter(base, 2), rng.random(rows)))
    p = np.where(which == 3, np.float32(0.9), p).astype(np.float32)
    return p


@pytest.mark.parametrize("rows", [8, 16])
@pytest.mark.parametrize("seed", [0, 1])
def test_kernel_matches_model_search(rows, seed):
    rng = np.random.default_rng(seed)
    win = tv.window_tiles(rows, V)
    for probs in _cases(rng, rows):
        p = _ps(rng, probs)
        want = _model_threshold(probs, p, win)
        variants = ((1, False, False, False), (2, True, True, False),
                    (3, False, True, False), (3, False, False, True))
        for depth, f32, skip, packed in variants:
            got = tv.vmem_threshold(
                jnp.asarray(probs), jnp.asarray(p), depth=depth, f32=f32, skip=skip,
                packed=packed, interpret=True,
            )
            np.testing.assert_array_equal(
                np.asarray(got).view(np.int32), np.asarray(want).view(np.int32)
            )


def test_model_mutant_differs():
    """Negative control: a wrong window size changes masses on
    cancellation rows (sensitive), so the model is not order-blind."""
    rng = np.random.default_rng(3)
    n = 16
    w = np.zeros((n, V), np.float32)
    for i in range(n):
        k = 20000
        pos = rng.permutation(V)[: 2 * k]
        v = (((127 + rng.integers(-10, 21, k)) << 7 | rng.integers(0, 128, k)).astype(np.uint32) << 16).view(np.float32)
        w[i, pos[:k]], w[i, pos[k:]] = v, -v
    good = tv.model_mass_np(w, 782).astype(jnp.bfloat16)
    bad = tv.model_mass_np(w, 781).astype(jnp.bfloat16)
    assert (good != bad).sum() >= n // 2


def _cancel_rows(rng, n, k=20000):
    w = np.zeros((n, V), np.float32)
    for i in range(n):
        pos = rng.permutation(V)[: 2 * k]
        v = (((127 + rng.integers(-10, 21, k)) << 7 | rng.integers(0, 128, k)).astype(np.uint32) << 16).view(np.float32)
        w[i, pos[:k]], w[i, pos[k:]] = v, -v
    return w.astype(jnp.bfloat16)


@pytest.mark.parametrize("rows", [8, 16, 24])
def test_mass_kernel_matches_model(rows):
    rng = np.random.default_rng(rows)
    x = _cancel_rows(rng, rows)
    win = tv.window_tiles(rows, V)
    x32 = x.astype(np.float32)
    for thr in (np.full(rows, -3e38, np.float32), np.full(rows, 4.0, np.float32), np.full(rows, -64.0, np.float32)):
        want = tv.model_mass_np(np.where(x32 >= thr[:, None], x32, 0), win).astype(jnp.bfloat16).astype(np.float32)
        got = np.asarray(tv.vmem_mass(jnp.asarray(x), jnp.asarray(thr), interpret=True))
        np.testing.assert_array_equal(got.view(np.int32), want.view(np.int32))
        if thr[0] < -1e38:  # cancelling rows: order-sensitive
            # negative control: the kernel with a wrong window must differ
            bad = np.asarray(
                tv.vmem_mass(jnp.asarray(x), jnp.asarray(thr), win=win - 1, interpret=True)
            )
            assert (bad.view(np.int32) != want.view(np.int32)).sum() >= rows // 4


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_spec_search_equals_search_any_predicate(depth):
    """Speculative passes take the bit-by-bit search's path even for a
    non-monotonic predicate (pseudo-random in the key)."""
    rng = np.random.default_rng(depth)
    salt = jnp.asarray(rng.integers(1, 2**31 - 1, size=(8, 128)), jnp.int32)

    def lt(thr):
        h = lax.bitcast_convert_type(thr, jnp.int32) * jnp.int32(-1640531535) ^ salt
        return (h >> 7) & 1 == 1

    want = tv.search((8, 128), lt)
    got = tv.spec_search((8, 128), lambda thrs: [lt(t) for t in thrs], depth)
    np.testing.assert_array_equal(np.asarray(got).view(np.int32), np.asarray(want).view(np.int32))


# --------------------------------------------------------------------------
# One row (XLA's one-row order) and two rows (window 782)
# --------------------------------------------------------------------------


def _cpu_lane_sum(lanes):
    """The kernel's lane sum as interpret mode runs it (CPU XLA's order)."""
    v = jnp.broadcast_to(jnp.asarray(lanes, jnp.float32), (8, tv.VOCAB_TILE))
    return np.asarray(jnp.sum(v, axis=1, keepdims=True))[0, 0]


def _model_threshold_1row(probs, p):
    x32 = np.asarray(probs.astype(np.float32))[0]

    def mass_lt_p(thr):
        w = np.where(x32 >= np.asarray(thr)[0], x32, np.float32(0))
        m = tv.model_mass_1row_np(w, _cpu_lane_sum)
        return jnp.asarray(np.asarray([m]) < p)

    return tv.search((1,), mass_lt_p)


def test_xla_order_known():
    assert tv.xla_order_known(1, V) and tv.xla_order_known(2, V)
    assert not tv.xla_order_known(1, V - 128) and not tv.xla_order_known(3, V)
    assert set(tv.SERVE_ROWS) >= {1, 2}


@pytest.mark.parametrize("native,packed", [(False, False), (True, False), (True, True)])
def test_one_row_mass_kernel_matches_model(native, packed):
    rng = np.random.default_rng(5)
    rows = list(_cancel_rows(rng, 2)) + [c[0] for c in _cases(rng, 1)]
    for x in rows:
        x32 = x.astype(np.float32)
        for t in (np.float32(-3e38), np.float32(4.0), np.float32(1.0 / V)):
            want = tv.model_mass_1row_np(np.where(x32 >= t, x32, 0), _cpu_lane_sum)
            got = tv.vmem_mass(
                jnp.asarray(x)[None], jnp.asarray([t]), native=native, packed=packed,
                interpret=True,
            )
            np.testing.assert_array_equal(
                np.asarray(got).view(np.int32), np.asarray([want]).view(np.int32)
            )


def test_one_row_model_mutants_differ():
    """Negative control: the order model is not order-blind on cancelling rows
    (tiles swapped in pairs, another sublane pairing)."""
    rng = np.random.default_rng(6)
    x = _cancel_rows(rng, 8).astype(np.float32)
    good = [tv.model_mass_1row_np(r) for r in x]
    swapped = []
    for r in x:
        t = np.zeros(196 * tv.ROW_TILE, np.float32)
        t[:V] = r
        t = t.reshape(98, 2, tv.ROW_TILE)[:, ::-1].reshape(-1)[:V]
        swapped.append(tv.model_mass_1row_np(t))
    assert sum(g != s for g, s in zip(good, swapped)) >= 4


@pytest.mark.parametrize("seed", [0, 1])
def test_one_row_kernel_matches_model_search(seed):
    rng = np.random.default_rng(seed)
    for probs in _cases(rng, 1):
        p = _ps(rng, probs)
        want = _model_threshold_1row(probs, p)
        variants = ((1, False, False), (2, True, False), (3, True, True))
        for depth, native, packed in variants:
            got = tv.vmem_threshold(jnp.asarray(probs), jnp.asarray(p), depth=depth,
                                    native=native, packed=packed, interpret=True)
            np.testing.assert_array_equal(
                np.asarray(got).view(np.int32), np.asarray(want).view(np.int32)
            )


@pytest.mark.parametrize("seed", [0, 1])
def test_two_row_kernel_matches_model_search(seed):
    rng = np.random.default_rng(seed)
    win = tv.window_tiles(2, V)
    for probs in _cases(rng, 2):
        p = _ps(rng, probs)
        want = _model_threshold(probs, p, win)
        got = tv.vmem_threshold(jnp.asarray(probs), jnp.asarray(p), interpret=True)
        np.testing.assert_array_equal(
            np.asarray(got).view(np.int32), np.asarray(want).view(np.int32)
        )


@pytest.mark.parametrize("rows", [2, 8])
def test_packed_mass_kernel_matches_model(rows):
    rng = np.random.default_rng(rows + 40)
    x = _cancel_rows(rng, rows)
    win = tv.window_tiles(rows, V)
    x32 = x.astype(np.float32)
    for thr in (np.full(rows, -3e38, np.float32), np.full(rows, 4.0, np.float32)):
        w = np.where(x32 >= thr[:, None], x32, 0)
        want = tv._rb_np(tv.model_mass_np(w, win))
        x_, thr_ = jnp.asarray(x), jnp.asarray(thr)
        got = tv.vmem_mass(x_, thr_, block_rows=rows, packed=True, interpret=True)
        np.testing.assert_array_equal(
            np.asarray(got).view(np.int32), want.view(np.int32)
        )


def test_bf16_ceil_bits():
    """The smallest bf16 >= t: ``f32(x) >= t`` iff ``x >= ceil`` for every bf16
    x, on bf16-exact, between-bf16, negative, zero and edge thresholds."""
    t = [0.0, -0.0, 1.0, 1.0 + 2.0**-20, -(1.0 + 2.0**-20), 3.4e38, 1e-40, -1e-40]
    t = np.array(t + [2.0**-127, 0.95, -3e38], np.float32)
    c = np.asarray(tv._bf16_ceil_bits(jnp.asarray(t))).view(np.float32)
    xs = np.unique((np.arange(1 << 16, dtype=np.uint32) << 16).view(np.float32))
    xs = xs[np.isfinite(xs) | np.isinf(xs)]
    for ti, ci in zip(t, c):
        np.testing.assert_array_equal(xs >= ti, xs >= ci)
