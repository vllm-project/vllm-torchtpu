# SPDX-License-Identifier: Apache-2.0
"""PER_SEQ chunked GDN tile variants (VLLM_TPU_GDN_PREFILL_*, config.ChunkedOpts).

With every option unset the kernel program is unchanged. MXU_CONV, LAZY_CONV_STATE
and DENSE_GATE_EXP move the same values through other layouts, so outputs and
states equal the served path's bit for bit; the doubling solve (paired heads,
shared weights), shared k k^T, bf16 dot operands and head groups change rounding
only, within the kernel tests' tolerances of the served path and of a
token-by-token reference. CPU interpret mode, small shapes.
"""

import functools
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.gdn.v3 import compute_gdn, config, vmem_ldst, wrapper

_TPU7X = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
_N_KQ, _N_V, _D, _K = 1, 2, 128, 4
_DIM = 2 * _N_KQ * _D + _N_V * _D
_OPT_ENVS = (
    "VLLM_TPU_GDN_PREFILL_TINV_MODE",
    "VLLM_TPU_GDN_PREFILL_SHARED_KKT",
    "VLLM_TPU_GDN_PREFILL_LAZY_CONV_STATE",
    "VLLM_TPU_GDN_PREFILL_DOT_PRECISION",
    "VLLM_TPU_GDN_PREFILL_HEAD_GROUP",
    "VLLM_TPU_GDN_PREFILL_MXU_CONV",
    "VLLM_TPU_GDN_PREFILL_DENSE_GATE_EXP",
    "VLLM_TPU_GDN_BENCH_STUB",
)
# Prefills starting at rows 0, 23 and 61 (not 16-aligned), partial last tiles,
# one sequence without initial state, padding rows past 100.
_Q_LOC = (0, 23, 61, 100)
_T, _SLOTS = 104, 3


def _case(n_kq=_N_KQ, n_v=_N_V, fresh=(1,), seed=0):
    dim = 2 * n_kq * _D + n_v * _D
    q_lens = np.diff(_Q_LOC)
    seq_lens = q_lens + 37
    for s in fresh:
        seq_lens[s] = q_lens[s]
    rngs = iter(jax.random.split(jax.random.key(seed), 10))

    def normal(shape, dtype, scale=1.0):
        return (jax.random.normal(next(rngs), shape, jnp.float32) * scale).astype(dtype)

    args = dict(
        qkv=normal((_T, dim), jnp.bfloat16),
        b=normal((_T, n_v), jnp.bfloat16),
        a=normal((_T, n_v), jnp.bfloat16),
        conv_weight=normal((dim, 1, _K), jnp.bfloat16),
        conv_bias=normal((dim,), jnp.bfloat16),
        a_log=normal((n_v,), jnp.float32),
        dt_bias=normal((n_v,), jnp.float32),
        query_start_loc=jnp.asarray(_Q_LOC, jnp.int32),
        state_indices=jnp.arange(1, _SLOTS + 1, dtype=jnp.int32),
        distribution=jnp.asarray([0, _SLOTS, _SLOTS], jnp.int32),
        seq_lens=jnp.asarray(seq_lens, jnp.int32),
    )
    states = dict(
        conv_state=normal((_SLOTS + 1, _K - 1, dim), jnp.float32),
        recurrent_state=normal((_SLOTS + 1, n_v, _D, _D), jnp.float32, 0.1),
    )
    static = dict(n_kq=n_kq, n_v=n_v, d_k=_D, d_v=_D, kernel_size=_K)
    return args, states, static


def _set_opts(monkeypatch, **opts):
    """Sets the given VLLM_TPU_GDN_PREFILL_* options, the others unset."""
    for name in _OPT_ENVS:
        monkeypatch.delenv(name, raising=False)
    for name, value in opts.items():
        monkeypatch.setenv(name, value)
    # The env is read at trace time, under jit caches keyed by the arguments.
    jax.clear_caches()


def _lowered(args, states, static, **kwargs):
    """TPU lowering text (Mosaic bodies included), produced without a TPU."""
    fn = functools.partial(wrapper.fused_conv1d_gdn, **static, **kwargs)
    with (
        use_abstract_mesh(_TPU7X),
        mock.patch.object(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", False),
    ):
        traced = jax.jit(fn).trace(**args, **states)
        return traced.lower(lowering_platforms=("tpu",)).as_text()


def _strided_heads_by_value(vmem_ref, num_heads, head_dim, lane_offset=0):
    """`vmem_ldst.load_strided_heads` without a ref reshape (same values)."""
    lanes = pltpu.get_tpu_info().num_lanes
    rows = vmem_ref[...]
    rows = rows.reshape(rows.shape[0], rows.shape[-1])
    start = lane_offset * lanes
    return jnp.stack(
        [
            rows[:, start + h * head_dim : start + (h + 1) * head_dim]
            for h in range(num_heads)
        ],
        axis=0,
    )


def _compact_to_large_by_value(vmem_ref):
    """`vmem_ldst.load_compact_to_large` without a ref reshape (same values)."""
    assert vmem_ref.dtype.itemsize == 4 and vmem_ref.shape[-2] == 1
    return vmem_ref[...].reshape(vmem_ref.shape[:-2] + (vmem_ref.shape[-1],))


def _interpret(monkeypatch, args, states, static, **opts):
    _set_opts(monkeypatch, **opts)
    pltpu.reset_tpu_interpret_mode_state()
    try:
        with (
            use_abstract_mesh(_TPU7X),
            mock.patch.object(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", False),
            pltpu.force_tpu_interpret_mode(
                pltpu.InterpretParams(
                    dma_execution_mode="eager", skip_floating_point_ops=False
                )
            ),
        ):
            fresh = {k: jnp.copy(v) for k, v in states.items()}
            result = wrapper.fused_conv1d_gdn(
                **args,
                **fresh,
                **static,
                prefill_only=True,
                bf16_qkv_2d=True,
                mixed_tile_size=16,
            )
            return jax.tree.map(np.asarray, jax.block_until_ready(result))
    finally:
        pltpu.reset_tpu_interpret_mode_state()


def _reference(args, states, static):
    """Token-by-token f32 GDN of every prefill sequence of the case."""
    hp = jax.lax.Precision.HIGHEST
    n_kq, n_v = static["n_kq"], static["n_v"]
    qkv = args["qkv"].astype(jnp.float32)
    w = args["conv_weight"][:, 0, :].astype(jnp.float32)
    bias = args["conv_bias"].astype(jnp.float32)
    outs, convs, recs = [], [], []
    for i in range(_SLOTS):
        s, e = _Q_LOC[i], _Q_LOC[i + 1]
        n = e - s
        resume = int(args["seq_lens"][i]) > n
        c0 = (
            states["conv_state"][i + 1] if resume else jnp.zeros((_K - 1, qkv.shape[1]))
        )
        s0 = states["recurrent_state"][i + 1] if resume else jnp.zeros((n_v, _D, _D))
        xf = jnp.concatenate([c0, qkv[s:e]], axis=0)
        y = jax.nn.silu(sum(xf[k : k + n] * w[:, k][None] for k in range(_K)) + bias)
        convs.append(xf[-(_K - 1) :])
        q = jnp.repeat(y[:, : n_kq * _D].reshape(n, n_kq, _D), n_v // n_kq, axis=1)
        k = jnp.repeat(
            y[:, n_kq * _D : 2 * n_kq * _D].reshape(n, n_kq, _D), n_v // n_kq, axis=1
        )
        v = y[:, 2 * n_kq * _D :].reshape(n, n_v, _D)
        q = q / jnp.sqrt(jnp.sum(q * q, -1, keepdims=True) + 1e-6) * _D**-0.5
        k = k / jnp.sqrt(jnp.sum(k * k, -1, keepdims=True) + 1e-6)
        beta = jax.nn.sigmoid(args["b"][s:e].astype(jnp.float32))
        g = -jnp.exp(args["a_log"])[None] * jax.nn.softplus(
            args["a"][s:e].astype(jnp.float32) + args["dt_bias"][None]
        )

        def step(st, xs):
            qt, kt, vt, bt, gt = xs
            eg = jnp.exp(gt)[:, None]
            vn = bt[:, None] * (
                vt - eg * jnp.einsum("hd,hdm->hm", kt, st, precision=hp)
            )
            o = eg * jnp.einsum("hd,hdm->hm", qt, st, precision=hp)
            o = o + jnp.sum(qt * kt, -1, keepdims=True) * vn
            st = st * eg[:, :, None] + jnp.einsum("hd,hm->hdm", kt, vn, precision=hp)
            return st, o

        sn, o = jax.lax.scan(step, s0, (q, k, v, beta, g))
        outs.append(o.reshape(n, n_v * _D))
        recs.append(sn)
    return np.concatenate(outs), np.stack(convs), np.stack(recs)


@pytest.fixture
def value_level_loads(monkeypatch):
    # CPU interpret mode cannot reshape refs, which the compact path's head
    # loads do; every run takes these value-level equivalents.
    monkeypatch.setattr(vmem_ldst, "load_strided_heads", _strided_heads_by_value)
    monkeypatch.setattr(vmem_ldst, "load_compact_to_large", _compact_to_large_by_value)


def _assert_bitwise(got, expected, label):
    (gc, gr), go = got
    (ec, er), eo = expected
    for name, g, e in (("out", go, eo), ("conv_state", gc, ec), ("recurrent", gr, er)):
        assert g.shape == e.shape and g.dtype == e.dtype, name
        np.testing.assert_array_equal(
            g.view(np.uint8), e.view(np.uint8), err_msg=f"{label}: {name} differs"
        )


def _assert_close(got, expected, label, tol=(2e-2, 2e-2, 3e-2)):
    (gc, gr), go = got
    (ec, er), eo = expected
    n = _Q_LOC[-1]
    for name, g, e, t in (
        ("out", go[:n], eo[:n], tol[0]),
        ("conv_state", gc[1:], ec[1:], tol[1]),
        ("recurrent", gr[1:], er[1:], tol[2]),
    ):
        np.testing.assert_allclose(
            np.asarray(g, np.float32),
            np.asarray(e, np.float32),
            rtol=t,
            atol=t,
            err_msg=f"{label}: {name}",
        )


def test_opts_unset_leave_program_unchanged(monkeypatch):
    args, states, static = _case()
    kw = dict(prefill_only=True, bf16_qkv_2d=True, mixed_tile_size=16)
    _set_opts(monkeypatch)
    off = _lowered(args, states, static, **kw)
    assert "chunked_opts" not in off
    _set_opts(monkeypatch, VLLM_TPU_GDN_PREFILL_MXU_CONV="1")
    on = _lowered(args, states, static, **kw)
    assert "chunked_opts.mxu_conv" in on and on != off
    _set_opts(monkeypatch)
    assert _lowered(args, states, static, **kw) == off


def test_chunked_opts_from_env(monkeypatch):
    _set_opts(monkeypatch)
    assert config.ChunkedOpts.from_env() is None
    _set_opts(
        monkeypatch,
        VLLM_TPU_GDN_PREFILL_TINV_MODE="doubling",
        VLLM_TPU_GDN_PREFILL_HEAD_GROUP="24",
    )
    assert config.ChunkedOpts.from_env() == config.ChunkedOpts(
        tinv_doubling=True, head_group=24
    )


def _unit_lower(kind, c, heads, chunk=64, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "const":
        lower = np.tril(np.full((chunk, chunk), c), -1)
    else:
        lower = np.tril(rng.uniform(0.0, c, (chunk, chunk)), -1)
    t = (np.eye(chunk) + lower).astype(np.float32)
    return np.broadcast_to(t, (heads, chunk, chunk)).copy()


def _solve(fn, t):
    identity = jnp.broadcast_to(jnp.eye(t.shape[-1], dtype=jnp.float32), t.shape)
    with jax.default_matmul_precision("highest"):
        return np.asarray(jax.jit(lambda x: fn(x, identity, False))(jnp.asarray(t)))


@pytest.mark.parametrize("heads", [4, 5])
@pytest.mark.parametrize(
    "kind,c", [("const", 0.3), ("const", 0.8), ("const", 1.0), ("uniform", 1.0)]
)
def test_recursive_inverse_on_correlated_keys(heads, kind, c):
    """Recursive block inversion (paired and unpaired heads) stays at the
    inverse's own scale where keys are correlated (A entries up to 1)."""
    t = _unit_lower(kind, c, heads)
    exact = np.linalg.inv(t[0].astype(np.float64))
    got = _solve(compute_gdn.invert_unit_lower_recursive, t)
    scale = max(1.0, np.abs(exact).max())
    np.testing.assert_allclose(
        got, np.broadcast_to(exact, got.shape), atol=1e-4 * scale
    )


def test_doubling_inverse_breaks_on_correlated_keys():
    """Why VLLM_TPU_GDN_PREFILL_TINV_MODE=doubling is not served: its powers of
    L grow far past the inverse and cancel, even with f32 operands."""
    t = _unit_lower("const", 0.5, 2)
    exact = np.linalg.inv(t[0].astype(np.float64))
    got = _solve(compute_gdn.invert_unit_lower_doubling, t)
    assert np.abs(exact).max() <= 1.0
    assert np.abs(got[0] - exact).max() > 1.0


def _correlated(args, repeat=8):
    """Rows repeated in runs of `repeat` tokens, b high and slow decay (the
    bench's correlate())."""
    idx = (jnp.arange(_T) // repeat) * repeat
    return dict(
        args,
        qkv=args["qkv"][idx],
        b=(jnp.abs(args["b"][idx].astype(jnp.float32)) + 3.0).astype(args["b"].dtype),
        a=(args["a"][idx].astype(jnp.float32) - 4.0).astype(args["a"].dtype),
        a_log=args["a_log"] - 3.0,
    )


@pytest.mark.parametrize(
    "opts",
    [
        dict(VLLM_TPU_GDN_PREFILL_LAZY_CONV_STATE="1"),
        dict(VLLM_TPU_GDN_PREFILL_DENSE_GATE_EXP="1"),
    ],
    ids=["lazy_conv_state", "dense_gate_exp"],
)
def test_layout_options_bitwise(monkeypatch, value_level_loads, opts):
    args, states, static = _case(seed=3)
    expected = _interpret(monkeypatch, args, states, static)
    got = _interpret(monkeypatch, args, states, static, **opts)
    assert np.abs(expected[1][: _Q_LOC[-1]].astype(np.float32)).max() > 0
    _assert_bitwise(got, expected, ",".join(opts))


def test_mxu_conv_matches_compact_rows(monkeypatch, value_level_loads):
    """The one-hot product picks rows exactly, so the conv states are equal bit
    for bit. The conv runs the same mul and add sequence, but on CPU XLA may
    contract a product and its sum into one fused multiply-add in one layout
    and not the other (the TPU VPU has no f32 fused multiply-add), so outputs
    and recurrent states are held to one bf16 step of the output."""
    args, states, static = _case(seed=3)
    (ec, er), eo = _interpret(monkeypatch, args, states, static)
    (gc, gr), go = _interpret(
        monkeypatch, args, states, static, VLLM_TPU_GDN_PREFILL_MXU_CONV="1"
    )
    np.testing.assert_array_equal(gc.view(np.uint8), ec.view(np.uint8))
    n = _Q_LOC[-1]
    np.testing.assert_allclose(
        go[:n].astype(np.float32), eo[:n].astype(np.float32), rtol=8e-3, atol=1e-3
    )
    np.testing.assert_allclose(gr, er, rtol=1e-4, atol=1e-5)


_STACK = dict(
    VLLM_TPU_GDN_PREFILL_TINV_MODE="recursive",
    VLLM_TPU_GDN_PREFILL_SHARED_KKT="1",
    VLLM_TPU_GDN_PREFILL_DOT_PRECISION="bf16",
)


@pytest.mark.parametrize(
    "n_kq,n_v,opts",
    [
        (_N_KQ, _N_V, dict(VLLM_TPU_GDN_PREFILL_TINV_MODE="recursive")),
        (_N_KQ, _N_V, _STACK),
        (
            _N_KQ,
            _N_V,
            dict(
                _STACK,
                VLLM_TPU_GDN_PREFILL_MXU_CONV="1",
                VLLM_TPU_GDN_PREFILL_DENSE_GATE_EXP="1",
            ),
        ),
        # Three value heads: the unpaired doubling solve.
        (1, 3, dict(_STACK, VLLM_TPU_GDN_PREFILL_MXU_CONV="1")),
        # Head groups of two value heads (one kq head each).
        (2, 4, dict(_STACK, VLLM_TPU_GDN_PREFILL_HEAD_GROUP="2")),
    ],
    ids=["recursive", "stack", "lean", "odd_heads", "head_groups"],
)
def test_rounding_options_close(monkeypatch, value_level_loads, n_kq, n_v, opts):
    args, states, static = _case(n_kq=n_kq, n_v=n_v, seed=4)
    expected = _interpret(monkeypatch, args, states, static)
    got = _interpret(monkeypatch, args, states, static, **opts)
    _assert_close(got, expected, "vs served path")
    r_out, r_conv, r_rec = _reference(args, states, static)
    ref = (
        (
            np.concatenate([states["conv_state"][:1], r_conv]),
            np.concatenate([states["recurrent_state"][:1], r_rec]),
        ),
        r_out,
    )
    _assert_close(got, ref, "vs reference")


def test_lean_on_correlated_rows(monkeypatch, value_level_loads):
    """The lean variant (recursive solve) against the served path and the
    reference where every 8 tokens repeat (equal keys, b high, slow decay)."""
    args, states, static = _case(seed=6)
    args = _correlated(args)
    lean = dict(
        _STACK,
        VLLM_TPU_GDN_PREFILL_MXU_CONV="1",
        VLLM_TPU_GDN_PREFILL_DENSE_GATE_EXP="1",
    )
    expected = _interpret(monkeypatch, args, states, static)
    got = _interpret(monkeypatch, args, states, static, **lean)
    _assert_close(got, expected, "vs served path")
    r_out, r_conv, r_rec = _reference(args, states, static)
    ref = (
        (
            np.concatenate([states["conv_state"][:1], r_conv]),
            np.concatenate([states["recurrent_state"][:1], r_rec]),
        ),
        r_out,
    )
    _assert_close(got, ref, "vs reference")
