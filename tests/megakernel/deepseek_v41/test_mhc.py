# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interpret-mode checks of the mHC boundaries against plain-JAX references.

Bit identity with the stock kernels is a TPU check (the stock fused kernel
needs TPU7x); here the forms must agree with the stock formulas to rounding.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41.kernels import mhc

from .helpers import interpret_params

pytestmark = pytest.mark.cpu_test

BF16, F32 = jnp.bfloat16, jnp.float32
C = mhc.Constants()


def _case(rows, seed=0):
    spec = mhc.MhcSpec(rows)
    tp, lanes = spec.padded_rows, spec.lanes
    rng = np.random.default_rng(seed)
    d = {
        "x": rng.standard_normal((tp, mhc.HIDDEN)).astype(np.float32),
        "flat": rng.standard_normal((tp, mhc.WIDTH)).astype(np.float32),
        "post": rng.uniform(0, 2, (tp, 4)).astype(np.float32),
        "comb": rng.uniform(0, 0.5, (tp, 4, 4)).astype(np.float32),
        "pre": rng.uniform(0, 1, (tp, 4)).astype(np.float32),
        "fn": (rng.standard_normal((24, mhc.WIDTH)) * 1e-2).astype(np.float32),
        "scale": np.array([0.5, 0.7, 0.9], np.float32),
        "base": (rng.standard_normal(24) * 0.1).astype(np.float32),
        "norm": np.asarray(
            jnp.asarray(rng.uniform(0.5, 1.5, mhc.HIDDEN), BF16).astype(F32)
        ),
    }
    d["x"] = np.asarray(jnp.asarray(d["x"], BF16).astype(F32))
    d["flat"] = np.asarray(jnp.asarray(d["flat"], BF16).astype(F32))

    def pad(a):
        return np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, lanes - tp)])

    operands = [
        jnp.asarray(d["x"], BF16),
        jnp.asarray(d["flat"], BF16),
        jnp.asarray(pad(d["pre"].T)),
        jnp.asarray(pad(d["post"].T)),
        jnp.asarray(pad(d["comb"].transpose(1, 2, 0))),
        jnp.asarray(mhc.pack_mix_weight(d["fn"])[None]),
        jnp.asarray(mhc.pack_params(d["norm"], d["scale"], d["base"])[None]),
    ]
    return spec, d, operands


def _gates_ref(flat, fn, scale, base):
    x = jnp.asarray(flat, F32)
    mixes = jnp.matmul(x, jnp.asarray(fn).T, precision=jax.lax.Precision.HIGHEST)
    mixes = mixes * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + C.rms_eps)
    t = x.shape[0]
    pre = jax.nn.sigmoid(mixes[:, :4] * scale[0] + base[:4]) + C.pre_eps
    post = jax.nn.sigmoid(mixes[:, 4:8] * scale[1] + base[4:8]) * C.post_multiplier
    comb = mixes[:, 8:].reshape(t, 4, 4) * scale[2] + base[8:].reshape(1, 4, 4)
    comb = jax.nn.softmax(comb, -1) + C.sinkhorn_eps
    comb = comb / (comb.sum(-2, keepdims=True) + C.sinkhorn_eps)
    for _ in range(C.repeats - 1):
        comb = comb / (comb.sum(-1, keepdims=True) + C.sinkhorn_eps)
        comb = comb / (comb.sum(-2, keepdims=True) + C.sinkhorn_eps)
    return np.asarray(pre), np.asarray(post), np.asarray(comb)


def _post_ref(d):
    x = d["x"]
    streams = [d["flat"][:, i * 5120 : (i + 1) * 5120] for i in range(4)]
    out = []
    for j in range(4):
        acc = d["post"][:, j : j + 1] * x
        for i in range(4):
            acc = acc + d["comb"][:, i, j : j + 1] * streams[i]
        out.append(acc)
    return np.asarray(jnp.asarray(np.concatenate(out, 1), BF16).astype(F32))


def _norm_ref(value, weight):
    inv = 1 / np.sqrt(np.mean(value * value, -1, keepdims=True) + C.norm_eps)
    return value * inv * weight


def _close(got, want, rtol):
    got = np.asarray(jnp.asarray(got, F32))
    np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-6)


@pytest.mark.parametrize("rows", [1, 20])
def test_fused_boundary(rows):
    spec, d, operands = _case(rows)
    call = mhc.boundary_call(spec, "fused", 1, interpret=interpret_params())
    res, value, pre, post, comb = call(jnp.array([1], jnp.int32), *operands)
    residual = _post_ref(d)
    _close(res, residual, 1e-2)
    collapse = sum(
        d["pre"][:, m : m + 1] * residual[:, m * 5120 : (m + 1) * 5120]
        for m in range(4)
    )
    _close(value, _norm_ref(collapse, d["norm"]), 2e-2)
    pre_r, post_r, comb_r = _gates_ref(residual, d["fn"], d["scale"], d["base"])
    tp = spec.padded_rows
    _close(np.asarray(pre)[:, :tp].T, pre_r, 1e-4)
    _close(np.asarray(post)[:, :tp].T, post_r, 1e-4)
    _close(np.asarray(comb)[:, :, :tp].transpose(2, 0, 1), comb_r, 1e-3)


def test_post_and_final():
    spec, d, operands = _case(3, seed=1)
    res, *_ = mhc.boundary_call(spec, "post", 1, interpret=interpret_params())(
        jnp.array([1], jnp.int32), *operands
    )
    residual = _post_ref(d)
    # Bit-identical to the stock post kernel on TPU; XLA:CPU may contract the
    # interpreted multiply-adds, which moves a few elements by one BF16 ulp.
    _close(res, residual, 8e-3)
    res, value, *_ = mhc.boundary_call(spec, "final", 1, interpret=interpret_params())(
        jnp.array([1], jnp.int32), *operands
    )
    collapse = sum(
        d["pre"][:, m : m + 1] * residual[:, m * 5120 : (m + 1) * 5120]
        for m in range(4)
    )
    _close(value, _norm_ref(collapse, d["norm"]), 2e-2)


def test_pre_boundary():
    spec, d, operands = _case(2, seed=2)
    res, value, pre, post, comb = mhc.boundary_call(
        spec, "pre", 1, interpret=interpret_params()
    )(jnp.array([1], jnp.int32), *operands)
    np.testing.assert_array_equal(np.asarray(jnp.asarray(res, F32)), d["flat"])
    flat = d["flat"]
    collapse = sum(
        d["pre"][:, m : m + 1] * flat[:, m * 5120 : (m + 1) * 5120] for m in range(4)
    )
    _close(value, _norm_ref(collapse, d["norm"]), 2e-2)
    pre_r, _, comb_r = _gates_ref(flat, d["fn"], d["scale"], d["base"])
    tp = spec.padded_rows
    _close(np.asarray(pre)[:, :tp].T, pre_r, 1e-4)
    _close(np.asarray(comb)[:, :, :tp].transpose(2, 0, 1), comb_r, 1e-3)


@pytest.mark.parametrize("kind", ["fused", "pre"])
def test_deferred_gates_match(kind):
    """The gates left to ``finish`` are the boundary's own, bit for bit."""
    spec, _, operands = _case(5, seed=3)
    outs = [
        mhc.boundary_call(
            spec, kind, 1, deferred=deferred, interpret=interpret_params()
        )(jnp.array([2], jnp.int32), *operands)
        for deferred in (False, True)
    ]
    for want, got in zip(*outs):
        np.testing.assert_array_equal(
            np.asarray(jnp.asarray(got, F32)), np.asarray(jnp.asarray(want, F32))
        )


@pytest.mark.parametrize("rows", [3, 130])
def test_publish(rows):
    """Layer 20's publication: BF16-rounded products, ``(c0 + c1) + (c2 + c3)``,
    vLLM's RMSNorm (bit identity with TorchTPU is a TPU check); the residual
    and the gates pass through."""
    spec, d, operands = _case(rows, seed=5)
    res, value, pre, *_ = mhc.boundary_call(
        spec, "publish", 1, interpret=interpret_params()
    )(jnp.array([1], jnp.int32), *operands)
    np.testing.assert_array_equal(np.asarray(jnp.asarray(res, F32)), d["flat"])
    np.testing.assert_array_equal(np.asarray(pre), np.asarray(operands[2]))
    copies = [
        np.asarray(
            jnp.asarray(
                d["pre"][:, m : m + 1] * d["flat"][:, m * 5120 : (m + 1) * 5120], BF16
            ).astype(F32)
        )
        for m in range(4)
    ]
    collapse = (copies[0] + copies[1]) + (copies[2] + copies[3])
    _close(value, _norm_ref(collapse, d["norm"]), 2e-2)


def test_first_boundary_from_table():
    spec, d, operands = _case(5, seed=3)
    x = jnp.asarray(d["x"], BF16)
    fn_b = jnp.asarray(d["fn"]).reshape(24, 4, 5120).sum(1)
    table = np.asarray(
        mhc.first_boundary_table(
            x, fn_b, jnp.asarray(d["scale"]), jnp.asarray(d["base"])
        )
    ).reshape(-1, mhc.FIRST_COLUMNS)[: spec.padded_rows]
    lane_table = np.zeros((spec.lanes, 128), np.float32)
    lane_table[: spec.padded_rows, :32] = table
    res, value, pre, post, comb = mhc.boundary_call(
        spec, "first", 1, interpret=interpret_params()
    )(jnp.array([1], jnp.int32), *operands, jnp.asarray(lane_table))
    np.testing.assert_array_equal(
        np.asarray(jnp.asarray(res, F32)), np.tile(d["x"], (1, 4))
    )
    _close(value, _norm_ref(d["x"], d["norm"]), 2e-2)
    pre_r, post_r, comb_r = _gates_ref(
        np.tile(d["x"], (1, 4)), d["fn"], d["scale"], d["base"]
    )
    tp = spec.padded_rows
    _close(np.asarray(pre)[:, :tp].T, pre_r, 1e-4)
    _close(np.asarray(post)[:, :tp].T, post_r, 1e-4)


def test_pack_mix_weight_parts_sum_exactly():
    fn = (np.random.default_rng(4).standard_normal((24, mhc.WIDTH)) * 1e-2).astype(
        np.float32
    )
    packed = np.asarray(jnp.asarray(mhc.pack_mix_weight(fn)).astype(F32))
    parts = packed[:, :24] + packed[:, 24:48] + packed[:, 48:72]
    np.testing.assert_array_equal(parts.T, fn)
    np.testing.assert_array_equal(packed[:, 72:], 0)


def _boundary_outputs(spec, kind, operands, extra=()):
    call = mhc.boundary_call(spec, kind, 1, interpret=interpret_params())
    return [
        np.asarray(jnp.asarray(o, F32))
        for o in call(jnp.array([1], jnp.int32), *operands, *extra)
    ]


def test_group_loop_and_row_blocks_match_unrolled(monkeypatch):
    """The fused group loop and the row-blocked forms give the unrolled
    whole-row results bit for bit."""
    spec, d, operands = _case(96, seed=4)
    whole = {
        kind: _boundary_outputs(spec, kind, operands)
        for kind in ("fused", "pre", "final")
    }
    monkeypatch.setattr(mhc, "UNROLL_GROUPS", 0)
    monkeypatch.setattr(mhc, "ROW_BLOCK", 32)
    for kind, want in whole.items():
        got = _boundary_outputs(spec, kind, operands)
        for g, w in zip(got, want):
            np.testing.assert_array_equal(g, w)


def test_fused_boundary_32_token_groups():
    spec, d, operands = _case(64, seed=5)
    spec = mhc.MhcSpec(64, group=32)
    res, value, pre, post, comb = _boundary_outputs(spec, "fused", operands)
    residual = _post_ref(d)
    _close(res, residual, 1e-2)
    pre_r, post_r, comb_r = _gates_ref(residual, d["fn"], d["scale"], d["base"])
    _close(pre[:, :64].T, pre_r, 1e-4)
    _close(comb[:, :, :64].transpose(2, 0, 1), comb_r, 1e-3)


def test_stock_group_follows_the_stock_token_tile():
    from vllm_torchtpu.kernels.deepseek_v41.mhc import shifted_post_pre_rms as stock

    for rows in range(16, 1025, 16):
        tile = stock._token_tile(rows)
        assert mhc.stock_group(rows) == (32 if tile % 32 == 0 else 16), rows
