# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_DECODE_GLUE_K25 "qrot" and "unrot" (Pallas interpret on CPU),
bitwise against the XLA expressions they replace:

- "qrot": `msa_fp4.rotate_queries_head_major` == `msa_fp4.rotate_queries`;
- "unrot": `msa_dcp_heads.finish_fixed_offset` == the fixed-offset merge's
  unpack / divide / unrotate, zero-weight rows included, and
  `_merge_partials_fixed_offset` with the item == without it (bitwise where
  the CPU dot's summation order cannot matter, else within its rounding)."""

import functools
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_dcp_heads, msa_fp4

K25 = "TPU_MINIMAX_M3_DECODE_GLUE_K25"


def _bits(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))


def _bf16(rng, shape, scale=1.0):
    return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)


@pytest.mark.parametrize("rows", [16, 48, 192, 256, 512])
def test_rotate_queries_head_major_bitwise(rows, monkeypatch):
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    q = _bf16(np.random.default_rng(rows), (rows, 8, 128), 3.0)
    got = jax.jit(msa_fp4.rotate_queries_head_major)(q)
    want = jax.jit(msa_fp4.rotate_queries)(q)
    assert got.shape == want.shape == q.shape and got.dtype == jnp.bfloat16
    np.testing.assert_array_equal(_bits(got), _bits(want))


@pytest.mark.parametrize(
    "shape,dtype",
    [((520, 8, 128), jnp.bfloat16), ((24, 8, 128), jnp.bfloat16), ((64, 8, 128), jnp.float32),
     ((64, 8, 64), jnp.bfloat16)],
)
def test_rotate_queries_head_major_declines(shape, dtype):
    assert msa_fp4.rotate_queries_head_major(jnp.zeros(shape, dtype)) is None


def _merged(rng, heads, num_tokens, dtype, exact=True):
    """Reduce-scattered numerators [Hl, T, D] and `_pack_weight_sums` rows, with
    zero-weight tokens (a rank-less row). `exact`: small-integer numerators over
    power-of-two sums, so the unrotation's f32 sums are exact in any order
    (CPU dots do not fix the order the MXU does); else normal numerators over
    sums spread across e^-30..e^20, a row of tiny sums included."""
    if exact:
        w = jnp.asarray(2.0 ** rng.integers(-20, 20, (heads, num_tokens)), jnp.float32)
        num = jnp.asarray(rng.integers(-8, 9, (heads, num_tokens, 128)), jnp.float32)
    else:
        w = jnp.asarray(np.exp(rng.uniform(-30, 20, (heads, num_tokens))), jnp.float32)
        w = w.at[0, 5].set(1e-30)
        num = jnp.asarray(rng.standard_normal((heads, num_tokens, 128)) * 5.0)
    w = w.at[:, 3].set(0.0)
    num = num.astype(jnp.bfloat16).astype(dtype)
    return jnp.concatenate([num, msa_dcp_heads._pack_weight_sums(w, dtype)], axis=1)


def _finish_reference(merged, num_tokens, out_dtype):
    total = msa_dcp_heads._unpack_weight_sums(merged[:, num_tokens:], num_tokens)
    total = total[..., None]
    x = merged[:, :num_tokens].astype(jnp.float32)
    x = jnp.where(total > 0, x / jnp.where(total > 0, total, 1.0), 0.0)
    return msa_fp4.unrotate_output(x.astype(out_dtype)).transpose(1, 0, 2)


@pytest.mark.parametrize("num_tokens", [16, 64, 128, 192, 256, 448, 512])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_finish_fixed_offset_bitwise(num_tokens, dtype):
    merged = _merged(np.random.default_rng(num_tokens), 8, num_tokens, dtype)
    got = msa_dcp_heads.finish_fixed_offset(
        merged, num_tokens, out_dtype=jnp.bfloat16, interpret=True
    )
    want = jax.jit(_finish_reference, static_argnums=(1, 2))(merged, num_tokens, jnp.bfloat16)
    assert got.shape == (num_tokens, 8 * 128)
    np.testing.assert_array_equal(_bits(got.reshape(want.shape)), _bits(want))
    assert not np.asarray(got.reshape(want.shape)[3]).any()  # zero-weight token


@pytest.mark.parametrize("num_tokens", [192, 448])
def test_finish_fixed_offset_close(num_tokens):
    """Arbitrary values: within the unrotation's summation-order rounding."""
    merged = _merged(np.random.default_rng(num_tokens), 8, num_tokens, jnp.bfloat16, exact=False)
    got = msa_dcp_heads.finish_fixed_offset(
        merged, num_tokens, out_dtype=jnp.bfloat16, interpret=True
    )
    want = jax.jit(_finish_reference, static_argnums=(1, 2))(merged, num_tokens, jnp.bfloat16)
    _assert_rounding_close(got.reshape(want.shape), want)


@pytest.mark.parametrize("num_tokens", [64, 192])
def test_merge_partials_fixed_offset_unrot_routing(num_tokens, monkeypatch):
    """The whole fixed-offset merge (one-rank mesh) with "unrot" == without."""
    rng = np.random.default_rng(7)
    out = _bf16(rng, (8, num_tokens, 128), 2.0)
    lse = jnp.asarray(rng.uniform(-20, 20, (8, num_tokens)), jnp.float32)
    lse = lse.at[:, 1].set(-jnp.inf)
    mesh = Mesh(np.array(jax.devices()[:1]), ("d",))
    monkeypatch.setattr(msa, "init_logger", logging.getLogger)  # no vllm here

    def run(opt):
        monkeypatch.setenv(K25, opt)
        fn = functools.partial(
            msa_dcp_heads._merge_partials_fixed_offset,
            axis="d",
            rs_out_precision=True,
            interpret=True,
        )
        body = jax.shard_map(
            fn, mesh=mesh, in_specs=(PartitionSpec(), PartitionSpec()),
            out_specs=PartitionSpec(), check_vma=False,
        )
        return jax.jit(body)(out, lse)

    want, got = run("fold+merge"), run("fold+merge+unrot")
    assert got.shape == want.shape == (num_tokens, 8, 128)
    _assert_rounding_close(got, want)
    assert not np.asarray(got[1]).any()  # no rank attended row 1


def _assert_rounding_close(got, want):
    """Equal up to the unrotation's summation order (1-2 bf16 ulps of the
    token-head row's largest value): CPU dots do not fix the order."""
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    scale = np.abs(want).max(axis=-1, keepdims=True)
    assert (np.abs(got - want) <= 2**-7 * scale).all()


@pytest.mark.parametrize("tokens", [16, 48, 192, 320])
def test_qk_norm_rope_rotate_q(tokens):
    """K25 "qrope": the rope kernel's rotated head-major q == `rotate_queries`
    of its unrotated q, the other outputs unchanged (DCP 8: 8 query heads,
    4 KV heads a rank); 320 rows: 256-row blocks, the last partial."""
    from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as K

    nq, nkv = 8, 4
    rng = np.random.default_rng(tokens)
    qkv = _bf16(rng, (tokens, (nq + 3 * nkv + 1) * 128))
    cs = jnp.asarray(rng.uniform(-1, 1, (tokens, 64)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (nq + 2 * nkv + 1, 128)), jnp.float32)
    kw = dict(num_heads=nq, num_kv_heads=nkv, head_dim=128, eps=1e-6, q_head_major=True,
              interpret=True)
    ref = K.qk_norm_rope(qkv, cs, w, **kw)
    got = K.qk_norm_rope(qkv, cs, w, rotate_q=True, **kw)
    want_q = jax.jit(msa_fp4.rotate_queries)(ref[0].transpose(1, 0, 2)).transpose(1, 0, 2)
    np.testing.assert_array_equal(_bits(got[0]), _bits(want_q))
    for a, b in zip(got[1:], ref[1:]):
        np.testing.assert_array_equal(_bits(a), _bits(b))
