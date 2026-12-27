# SPDX-License-Identifier: Apache-2.0
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export as jexport

from vllm_torchtpu.kernels.deepseek_v41.mhc import shifted_post_pre_rms as mhc

M, D = 4, 5120


def _inputs(tokens: int, seed: int = 0):
    ks = jax.random.split(jax.random.PRNGKey(seed), 8)
    x = (jax.random.normal(ks[0], (tokens, D)) * 0.5).astype(jnp.bfloat16)
    flat = (jax.random.normal(ks[1], (tokens, M * D)) * 0.5).astype(jnp.bfloat16)
    post = jax.nn.sigmoid(jax.random.normal(ks[2], (tokens, M, 1))) * 2.0
    comb = jax.nn.softmax(jax.random.normal(ks[3], (tokens, M, M)), axis=-1)
    pre = jax.nn.sigmoid(jax.random.normal(ks[4], (tokens, M))) + 1e-6
    weight = mhc.pack_mix_weight(jax.random.normal(ks[5], (M * (M + 2), M * D)) * 0.01)
    scale = jnp.array([0.1, 0.2, 0.3], jnp.float32)
    base = jax.random.normal(ks[6], (M * (M + 2),)) * 0.1
    norm = (1.0 + 0.1 * jax.random.normal(ks[7], (D,))).astype(jnp.bfloat16)
    return x, flat, post, comb, pre, weight, scale, base, norm


def _layers(layout: dict, x, flat, post, comb, pre, weight, scale, base, norm):
    """Three chained layers, as the decoder passes residual and gates on."""
    outs = []
    for _ in range(3):
        flat, post, comb, x, pre = mhc.shifted_post_pre_rms(
            x, flat, post, comb, weight, scale, base, pre, norm_weight=norm, **layout
        )
        outs += [flat, post, comb, x, pre]
    return outs


@pytest.mark.skipif("jax.default_backend() != 'tpu'", reason="TPU7x mHC kernel")
@pytest.mark.parametrize("tokens", [96, 288, 2048])
def test_early_prep_is_bitwise_identical(tokens):
    args = _inputs(tokens)
    ref = jax.jit(lambda *a: _layers({}, *a))(*args)
    got = jax.jit(lambda *a: _layers({"early_prep": True}, *a))(*args)
    for r, g in zip(ref, got, strict=True):
        np.testing.assert_array_equal(
            np.ascontiguousarray(r).view(np.uint8),
            np.ascontiguousarray(g).view(np.uint8),
        )


@pytest.mark.skipif("jax.default_backend() != 'tpu'", reason="TPU7x mHC kernel")
@pytest.mark.parametrize("tokens", [240, 72, 60])
def test_padded_tokens_equal_the_kernel_rows(tokens):
    """Tokens off the 32-token groups (one ragged tile, or padded) equal the
    same rows of an aligned call bitwise: the kernel is per token."""
    from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41 import (
        deepseek_v41_mhc_op as op,
    )

    aligned = -(-tokens // 32) * 32
    x, flat, post, comb, pre, weight, scale, base, norm = _inputs(aligned)
    consts = (1e-20, 1e-6, 1e-6, 2.0, 20, 1e-6)

    def layer(rows):
        args = (x, flat, post, comb, weight, scale, base, pre)
        args = [a[:rows] if i in (0, 1, 2, 3, 7) else a for i, a in enumerate(args)]
        return jax.jit(lambda *a: op._post_pre_rms_jax(*a, norm, *consts))(*args)

    for r, g in zip(layer(aligned), layer(tokens), strict=True):
        assert g.shape[0] == tokens
        np.testing.assert_array_equal(
            np.ascontiguousarray(r[:tokens]).view(np.uint8),
            np.ascontiguousarray(g).view(np.uint8),
        )


@pytest.mark.cpu_test
def test_sliced_return_fp8_exports_on_tpu7x():
    """Two-half sliced shifted_post_pre_rms with return_fp8 exports on TPU7x."""
    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 2, "tpu"),
    )

    def _split_call(x0, x1, flat, post, comb, weight, scale, base, pre, norm):
        carry, q0, rs0 = mhc.shifted_post_pre_rms(
            x0,
            flat,
            post,
            comb,
            weight,
            scale,
            base,
            pre,
            norm_weight=norm,
            row_start=0,
            row_count=1024,
            return_fp8=True,
            return_raw_carry=True,
        )
        res = mhc.shifted_post_pre_rms(
            x1,
            flat,
            post,
            comb,
            weight,
            scale,
            base,
            pre,
            norm_weight=norm,
            row_start=1024,
            row_count=1024,
            out_buffers_in=carry,
            return_fp8=True,
        )
        return (*res, q0, rs0)

    specs = (
        jax.ShapeDtypeStruct((1024, D), jnp.bfloat16),
        jax.ShapeDtypeStruct((1024, D), jnp.bfloat16),
        jax.ShapeDtypeStruct((2048, M * D), jnp.bfloat16),
        jax.ShapeDtypeStruct((2048, M, 1), jnp.float32),
        jax.ShapeDtypeStruct((2048, M, M), jnp.float32),
        jax.ShapeDtypeStruct((M * D, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((3,), jnp.float32),
        jax.ShapeDtypeStruct((M * (M + 2),), jnp.float32),
        jax.ShapeDtypeStruct((2048, M), jnp.float32),
        jax.ShapeDtypeStruct((D,), jnp.bfloat16),
    )
    with jax.sharding.use_abstract_mesh(mesh):
        exported = jexport.export(jax.jit(_split_call), platforms=("tpu",))(*specs)
    assert exported.out_avals[5].shape == (1024, D)
    assert exported.out_avals[5].dtype == jnp.float8_e4m3fn
    assert exported.out_avals[6].shape == (1024, 1)


@pytest.mark.cpu_test
def test_slice_arguments_are_admitted_exactly(monkeypatch):
    """A row_start without row_count and a partial carry are both refused."""
    info = mhc.pltpu.get_tpu_info_for_chip(mhc.pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(mhc.pltpu, "get_tpu_info", lambda: info)
    t = 256
    flat = jax.ShapeDtypeStruct((t, M * D), jnp.bfloat16)
    pre = jax.ShapeDtypeStruct((t, M), jnp.float32)
    specs = (
        jax.ShapeDtypeStruct((t, D), jnp.bfloat16),
        flat,
        jax.ShapeDtypeStruct((t, M, 1), jnp.float32),
        jax.ShapeDtypeStruct((t, M, M), jnp.float32),
        jax.ShapeDtypeStruct((M * D, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((3,), jnp.float32),
        jax.ShapeDtypeStruct((M * (M + 2),), jnp.float32),
        pre,
    )
    with pytest.raises(AssertionError, match="row_start needs row_count"):
        jax.eval_shape(lambda *a: mhc.shifted_post_pre_rms(*a, row_start=128), *specs)
    x_half = jax.ShapeDtypeStruct((128, D), jnp.bfloat16)
    with pytest.raises(AssertionError, match="all five carry buffers"):
        jax.eval_shape(
            lambda *a: mhc.shifted_post_pre_rms(
                *a, row_start=128, row_count=128, out_buffers_in=(a[1], a[0])
            ),
            x_half,
            *specs[1:],
        )


@pytest.mark.skipif("jax.default_backend() != 'tpu'", reason="TPU7x mHC kernel")
@pytest.mark.parametrize("early_prep", [False, True])
def test_sliced_return_fp8_matches_unsliced_and_rowquant_bitwise(early_prep):
    """Two-half sliced shifted_post_pre_rms + return_fp8 matches unsliced bitwise."""
    from vllm_torchtpu.kernels.fused_moe.v2.kernel import rowquant_fp8

    x, flat, post, comb, pre, weight, scale, base, norm = _inputs(2048)
    # A zero row in each half takes the quantizer's no-usable-scale path.
    zero_rows = jnp.array([0, 1024])
    x, flat = x.at[zero_rows].set(0), flat.at[zero_rows].set(0)

    def _unsliced(x, flat, post, comb, weight, scale, base, pre, norm):
        return mhc.shifted_post_pre_rms(
            x, flat, post, comb, weight, scale, base, pre, norm_weight=norm
        )

    def _sliced(x0, x1, flat, post, comb, weight, scale, base, pre, norm):
        carry, q0, rs0 = mhc.shifted_post_pre_rms(
            x0,
            flat,
            post,
            comb,
            weight,
            scale,
            base,
            pre,
            norm_weight=norm,
            row_start=0,
            row_count=1024,
            return_fp8=True,
            early_prep=early_prep,
            return_raw_carry=True,
        )
        *out5, q1, rs1 = mhc.shifted_post_pre_rms(
            x1,
            flat,
            post,
            comb,
            weight,
            scale,
            base,
            pre,
            norm_weight=norm,
            row_start=1024,
            row_count=1024,
            out_buffers_in=carry,
            return_fp8=True,
            early_prep=early_prep,
        )
        return (
            *out5,
            jnp.concatenate([q0, q1], axis=0),
            jnp.concatenate([rs0, rs1], axis=0),
        )

    ref5 = jax.jit(_unsliced)(x, flat, post, comb, weight, scale, base, pre, norm)
    *got5, q_got, rs_got = jax.jit(_sliced)(
        x[:1024], x[1024:], flat, post, comb, weight, scale, base, pre, norm
    )
    for r, g in zip(ref5, got5, strict=True):
        np.testing.assert_array_equal(
            np.ascontiguousarray(r).view(np.uint8),
            np.ascontiguousarray(g).view(np.uint8),
        )
    q_ref, rs_ref = jax.jit(rowquant_fp8)(ref5[3])
    assert not np.asarray(q_ref)[[0, 1024]].any()
    np.testing.assert_array_equal(
        np.asarray(q_got).view(np.uint8), np.asarray(q_ref).view(np.uint8)
    )
    np.testing.assert_array_equal(
        np.asarray(rs_got).view(np.uint32), np.asarray(rs_ref).view(np.uint32)
    )
