# SPDX-License-Identifier: Apache-2.0
"""Decode glue flags, bitwise against flag off:

- fp8_split_bf16: `split_e4m3_matmul`'s activation split in bf16
  (e4m3 terms, scales and matmul output) at c48/c64 decode rows.
- indexer_col_lookup: `block_scores`' decode column composition
  by a one-hot lookup outside the conditional (Pallas interpret mode, the served
  INDEX_FOLD_OPT=gather+compose+lookup)."""

import functools
import importlib.util
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan

_PATH = pathlib.Path(__file__).parents[4] / "src/vllm_torchtpu/models/minimax_m3/experimental/fp8_split.py"
_spec = importlib.util.spec_from_file_location("fp8_split_glue2", _PATH)
fp8_split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp8_split)

K, N = 6144, 256


def _act(rows, seed):
    """Decode-like bf16 activations: normal rows, outlier channels, a zero row,
    a row of tiny values (e4m3-subnormal and flushed terms), mixed signs."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, K)).astype(np.float32)
    x[:, rng.choice(K, 24, replace=False)] *= 60.0
    x[0] = 0.0
    if rows > 2:
        x[1] *= 1e-6
        x[2] = rng.standard_normal(K) * 3000.0  # scale above 1
    return jnp.asarray(x, jnp.bfloat16)


def _bits(a):
    return np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint8))


def _terms_f32_exact(x):
    """The default f32 split with the exact power-of-two scale."""
    x2 = x.reshape(-1, K).astype(jnp.float32)
    amax = jnp.max(jnp.abs(x2), axis=-1, keepdims=True)
    s = fp8_split._pow2_scale(jnp.where(amax > 0, amax, 1.0))
    xs = x2 / s
    hi = xs.astype(jnp.float8_e4m3fn)
    lo = ((xs - hi.astype(jnp.float32)) * 16.0).astype(jnp.float8_e4m3fn)
    return hi, lo, s


def _w(seed):
    rng = np.random.default_rng(seed)
    w = jnp.asarray(rng.standard_normal((K, N)) * 0.5, jnp.float8_e4m3fn)
    s = jnp.asarray(2.0 ** rng.integers(-8, -3, N), jnp.bfloat16)
    return w, s


@pytest.mark.parametrize("rows", [32, 48, 96, 128, 256])
def test_split_terms_bitwise(rows):
    """bf16 split == f32 split with the same exact scale, bit for bit."""
    x = _act(rows, rows)
    hi0, lo0, s0 = jax.jit(_terms_f32_exact)(x)
    hi1, lo1, s1 = jax.jit(functools.partial(fp8_split.split_e4m3_terms, bf16=True))(x)
    np.testing.assert_array_equal(np.asarray(s0), np.asarray(s1))
    np.testing.assert_array_equal(_bits(hi0), _bits(hi1))
    np.testing.assert_array_equal(_bits(lo0), _bits(lo1))
    assert np.count_nonzero(_bits(lo1)) > 0  # the residual term is exercised
    # The scales are exact powers of two.
    m, _ = np.frexp(np.asarray(s1))
    assert (m == 0.5).all()


@pytest.mark.parametrize("rows", [32, 96, 256])
def test_split_matmul_bitwise_with_exact_scale(rows):
    """The flag's matmul == the default f32 formula with the exact scale."""
    x = _act(rows, 100 + rows)
    w, ws = _w(rows)

    def ref(x, w, ws):
        hi, lo, s = _terms_f32_exact(x)
        y = jnp.dot(jnp.concatenate([hi, lo]), w, preferred_element_type=jnp.float32)
        out = (y[:rows] + y[rows:] * (1.0 / 16.0)) * s
        return out.astype(x.dtype) * ws.astype(x.dtype)

    on = jax.jit(functools.partial(fp8_split.split_e4m3_matmul, bf16=True))(x, w, ws)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(jax.jit(ref)(x, w, ws), jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(on, jnp.uint16)),
    )


@pytest.mark.parametrize("rows", [32, 96, 256])
def test_split_bf16_vs_default(rows):
    """Against the default (exp2 scale, inexact on CPU): output within bf16
    rounding, and no further from an f64 oracle."""
    x = _act(rows, 200 + rows)
    w, ws = _w(rows)
    off = np.asarray(jax.jit(fp8_split.split_e4m3_matmul)(x, w, ws), np.float64)
    on = np.asarray(
        jax.jit(functools.partial(fp8_split.split_e4m3_matmul, bf16=True))(x, w, ws), np.float64
    )
    oracle = (np.asarray(x, np.float64) @ np.asarray(w, np.float64)) * np.asarray(ws, np.float64)
    live = np.abs(oracle).sum(axis=1) > 0
    rel = lambda a: np.linalg.norm(a[live] - oracle[live]) / np.linalg.norm(oracle[live])
    assert rel(on) <= rel(off) * 1.02 + 1e-6, (rel(on), rel(off))
    assert np.linalg.norm(on - off) / np.linalg.norm(off) < 4e-3


def test_split_bf16_mutation_detected():
    """A non-power-of-two row scale makes ``x / s`` inexact in bf16: the
    same comparison then sees different e4m3 terms."""
    x = _act(96, 7)

    def terms(x, dt):
        x2 = x.astype(dt)
        amax = jnp.max(jnp.abs(x2), axis=-1, keepdims=True).astype(jnp.float32)
        s = jnp.where(amax > 0, amax, 1.0) / 448.0  # mutation: not a power of two
        xs = x2 / s.astype(dt)
        hi = xs.astype(jnp.float8_e4m3fn)
        lo = ((xs - hi.astype(dt)) * 16.0).astype(jnp.float8_e4m3fn)
        return hi, lo

    a = terms(x, jnp.float32)
    b = terms(x, jnp.bfloat16)
    assert any((_bits(p) != _bits(q)).any() for p, q in zip(a, b))


def test_split_bf16_default_off(monkeypatch):

    model_plan.pin_value("fp8_split_bf16", None, monkeypatch)
    assert model_plan.value("fp8_split_bf16") is False
    model_plan.pin_value("fp8_split_bf16", "1", monkeypatch)
    assert model_plan.value("fp8_split_bf16") is True


# ---------------- indexer column lookup ----------------

S, D, H = 128, 128, 2


def _icase(seed, ctx, q_lens, num_tokens, max_num_seqs, pages_per_seq):
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_fp4

    rng = np.random.default_rng(seed)
    num = len(ctx)
    pool = max_num_seqs * pages_per_seq + 8
    bt = rng.permutation(pool)[: max_num_seqs * pages_per_seq].astype(np.int32)
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[:num] = ctx
    cu = np.zeros(max_num_seqs + 1, np.int32)
    cu[1 : num + 1] = np.cumsum(q_lens)
    cu[num + 1 :] = cu[num]
    key = jax.random.PRNGKey(seed)
    nib = jax.random.randint(key, (pool, S, D), 0, 16, jnp.int32).astype(jnp.uint8)
    scl = jax.random.uniform(jax.random.fold_in(key, 1), (pool, D), jnp.float32, 0.01, 0.03)
    cache = msa_fp4.pack_rows(nib, scl)
    q = jax.random.normal(jax.random.fold_in(key, 2), (num_tokens, H, D), jnp.float32)
    return (
        q.astype(jnp.bfloat16),
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(bt),
        jnp.asarray(cu),
        jnp.asarray(num, jnp.int32),
    )


def _iscores(monkeypatch, lookup_on, args):
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa

    model_plan.pin_value("index_fold_opt", "gather+compose+lookup", monkeypatch)
    model_plan.pin_value("indexer_col_lookup", "1" if lookup_on else "0", monkeypatch)
    jax.clear_caches()
    f = jax.jit(functools.partial(msa.partial_block_scores, shards=1, interpret=True))
    return np.asarray(f(*args), np.float32)


def _decode_case(T, seed):
    """T decode rows: MTP requests of 4 rows (c48 T 32-128, c64 T 256), the
    last request short and some padding rows, contexts of 1-9 pages."""
    rng = np.random.default_rng(seed)
    num = T // 4 - 1
    q_lens = [4] * (num - 1) + [2]
    ctx = [int(rng.integers(S, 9 * S)) for _ in range(num)]
    return ctx, q_lens, T, num + 1


INDEXER_T = [32, 96, 256]


@pytest.mark.parametrize("T", INDEXER_T)
def test_indexer_col_lookup_bitwise(monkeypatch, T):
    ctx, q_lens, num_tokens, max_num_seqs = _decode_case(T, T)
    args = _icase(T, ctx, q_lens, num_tokens, max_num_seqs, 9)
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_indexer

    calls = []
    real = msa_indexer.lookup
    monkeypatch.setattr(msa_indexer, "lookup", lambda t, i: calls.append(t.shape) or real(t, i))
    base = _iscores(monkeypatch, False, args)
    n_off = len(calls)
    got = _iscores(monkeypatch, True, args)
    assert len(calls) > n_off  # the flag took the lookup path
    np.testing.assert_array_equal(got, base)
    assert np.isfinite(base[:, : sum(q_lens), :1]).all()


def test_indexer_col_lookup_mutation_detected(monkeypatch):
    """An off-by-one column composition must show in the scores."""
    ctx, q_lens, num_tokens, max_num_seqs = _decode_case(32, 3)
    args = _icase(3, ctx, q_lens, num_tokens, max_num_seqs, 9)
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_indexer

    base = _iscores(monkeypatch, False, args)
    real = msa_indexer.lookup

    def bad(table, index):
        if index.ndim == 1 and table.shape == index.shape:
            return real(table, (index + 1) % table.shape[0])
        return real(table, index)

    monkeypatch.setattr(msa_indexer, "lookup", bad)
    got = _iscores(monkeypatch, True, args)
    valid = sum(q_lens)
    assert (got[:, :valid] != base[:, :valid]).any()
