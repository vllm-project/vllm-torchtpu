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

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import vllm.model_executor.kernels.mhc as mhc_kernels
from absl.testing import absltest, parameterized

from vllm_torchtpu.kernels.deepseek_v4.mhc import utils

HC_MULT = 4
# Values from the official DeepSeek-V4 config.json: rms_norm_eps=1e-6,
# hc_eps=1e-6 (feeds BOTH pre_eps and sinkhorn_eps), hc_sinkhorn_iters=20;
# hc_post_alpha=2.0 is hardcoded in the model (deepseek_v4.py).
RMS_EPS = 1e-6
HC_PRE_EPS = 1e-6
HC_SINKHORN_EPS = 1e-6
HC_POST_MULT_VALUE = 2.0

# f32 outputs: absorb summation-order differences of the (D=hc_mult*H)-long
# f32 accumulations between torch and XLA.
F32_RTOL, F32_ATOL = 1e-4, 1e-5
# bf16 outputs: ~1-2 ulp at magnitude O(1).
BF16_RTOL, BF16_ATOL = 2e-2, 2e-2
# Fused-path f32 gate outputs: the seam kernel's recombine and the
# reference's einsum can round near-boundary stream values to different
# adjacent bf16 values before the mix GEMM, so gates carry ~1 bf16-ulp of
# extra input noise (worst at small H, where each element weighs more).
FUSED_F32_RTOL, FUSED_F32_ATOL = 1e-3, 1e-5
# At the tiny test H=256 each flipped element weighs 28x more than at the
# real H=7168, and the flip pattern is backend-dependent (measured up to
# 2.4e-3 on the TPU backend); the small-shape fused tests use this
# looser bound, the real-shape tests keep FUSED_F32_RTOL.
FUSED_SMALL_H_RTOL = 5e-3


def _ref_mhc_pre_mixes(x2d: jax.Array, fn: jax.Array) -> tuple[jax.Array, jax.Array]:
    x = x2d.astype(jnp.float32)
    mixes = jax.lax.dot_general(
        x,
        fn,
        dimension_numbers=(((1,), (1,)), ((), ())),
        precision=jax.lax.Precision.HIGHEST,
    )
    sqrsum = jnp.sum(x * x, axis=-1, keepdims=True)
    return mixes, sqrsum


def _ref_mhc_pre_collapse(
    pre_mix: jax.Array,
    x2d: jax.Array,
    hc_mult: int,
    hidden_size: int,
) -> jax.Array:
    out = pre_mix[:, 0:1] * x2d[:, :hidden_size].astype(jnp.float32)
    for i in range(1, hc_mult):
        out = out + (
            pre_mix[:, i : i + 1]
            * x2d[:, i * hidden_size : (i + 1) * hidden_size].astype(jnp.float32)
        )
    return out.astype(jnp.bfloat16)


def _ref_mhc_pre(
    residual: jax.Array,
    fn: jax.Array,
    hc_scale: jax.Array,
    hc_base: jax.Array,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    assert residual.dtype == jnp.bfloat16
    assert fn.dtype == jnp.float32

    outer_shape = residual.shape[:-2]
    hc_mult, hidden_size = residual.shape[-2:]
    x2d = residual.reshape(-1, hc_mult * hidden_size)

    mixes, sqrsum = _ref_mhc_pre_mixes(x2d, fn)
    pre_mix, post_mix, comb_mix = utils.mhc_pre_gates(
        mixes,
        sqrsum,
        hc_mult,
        hidden_size,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    layer_input = _ref_mhc_pre_collapse(pre_mix, x2d, hc_mult, hidden_size)

    return (
        post_mix.reshape(*outer_shape, hc_mult, 1),
        comb_mix.reshape(*outer_shape, hc_mult, hc_mult),
        layer_input.reshape(*outer_shape, hidden_size),
    )


def _ref_mhc_post(
    x: jax.Array,
    residual: jax.Array,
    post_layer_mix: jax.Array,
    comb_res_mix: jax.Array,
    *,
    precision: jax.lax.Precision | None = None,
) -> jax.Array:
    mixed_residual = jnp.einsum(
        "...ij,...ih->...jh",
        comb_res_mix.astype(jnp.float32),
        residual.astype(jnp.float32),
        precision=precision,
    )
    post_term = post_layer_mix.astype(jnp.float32) * x[..., None, :].astype(jnp.float32)
    return (mixed_residual + post_term).astype(residual.dtype)


def _ref_mhc_fused_post_pre(
    x: jax.Array,
    residual: jax.Array,
    post_layer_mix: jax.Array,
    comb_res_mix: jax.Array,
    fn: jax.Array,
    hc_scale: jax.Array,
    hc_base: jax.Array,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    residual_cur = _ref_mhc_post(
        x, residual, post_layer_mix, comb_res_mix, precision=jax.lax.Precision.HIGHEST
    )
    post_mix_cur, comb_mix_cur, layer_input_cur = _ref_mhc_pre(
        residual_cur,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    return residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur


def _to_np(x) -> np.ndarray:
    """jax array (any dtype incl. bf16) -> float32 numpy."""
    return np.asarray(jnp.asarray(x).astype(jnp.float32))


def _make_pre_inputs(rng, num_tokens, hidden_size):
    hc_mult3 = 2 * HC_MULT + HC_MULT * HC_MULT
    residual = rng.standard_normal((num_tokens, HC_MULT, hidden_size), dtype=np.float32)
    fn = rng.standard_normal((hc_mult3, HC_MULT * hidden_size), dtype=np.float32) * 0.02
    hc_scale = (1.0 + 0.1 * rng.standard_normal(3)).astype(np.float32)
    hc_base = (0.5 * rng.standard_normal(hc_mult3)).astype(np.float32)
    return residual, fn, hc_scale, hc_base


class MhcPreParityTest(parameterized.TestCase):
    @parameterized.product(
        num_tokens=[1, 8, 17, 128],
        hidden_size=[256, 7168],
        sinkhorn_repeat=[1, 2, 20],
    )
    def test_matches_torch_reference(self, num_tokens, hidden_size, sinkhorn_repeat):
        rng = np.random.default_rng(0)
        residual, fn, hc_scale, hc_base = _make_pre_inputs(rng, num_tokens, hidden_size)

        want_post, want_comb, want_layer = mhc_kernels.mhc_pre_torch(
            torch.from_numpy(residual).to(torch.bfloat16),
            torch.from_numpy(fn),
            torch.from_numpy(hc_scale),
            torch.from_numpy(hc_base),
            RMS_EPS,
            HC_PRE_EPS,
            HC_SINKHORN_EPS,
            HC_POST_MULT_VALUE,
            sinkhorn_repeat,
        )

        got_post, got_comb, got_layer = _ref_mhc_pre(
            jnp.asarray(residual).astype(jnp.bfloat16),
            jnp.asarray(fn),
            jnp.asarray(hc_scale),
            jnp.asarray(hc_base),
            RMS_EPS,
            HC_PRE_EPS,
            HC_SINKHORN_EPS,
            HC_POST_MULT_VALUE,
            sinkhorn_repeat,
        )

        self.assertEqual(got_post.shape, (num_tokens, HC_MULT, 1))
        self.assertEqual(got_comb.shape, (num_tokens, HC_MULT, HC_MULT))
        self.assertEqual(got_layer.shape, (num_tokens, hidden_size))
        self.assertEqual(got_layer.dtype, jnp.bfloat16)

        np.testing.assert_allclose(
            _to_np(got_post), want_post.float().numpy(), rtol=F32_RTOL, atol=F32_ATOL
        )
        np.testing.assert_allclose(
            _to_np(got_comb), want_comb.float().numpy(), rtol=F32_RTOL, atol=F32_ATOL
        )
        np.testing.assert_allclose(
            _to_np(got_layer),
            want_layer.float().numpy(),
            rtol=BF16_RTOL,
            atol=BF16_ATOL,
        )

    def test_padded_zero_rows_are_finite(self):
        """vLLM pads token buckets with all-zero rows; they must not NaN."""

        rng = np.random.default_rng(1)
        residual, fn, hc_scale, hc_base = _make_pre_inputs(rng, 8, 256)
        residual[4:] = 0.0  # padded tail

        got_post, got_comb, got_layer = _ref_mhc_pre(
            jnp.asarray(residual).astype(jnp.bfloat16),
            jnp.asarray(fn),
            jnp.asarray(hc_scale),
            jnp.asarray(hc_base),
            RMS_EPS,
            HC_PRE_EPS,
            HC_SINKHORN_EPS,
            HC_POST_MULT_VALUE,
            2,
        )
        for out in (got_post, got_comb, got_layer):
            self.assertTrue(bool(jnp.isfinite(out.astype(jnp.float32)).all()))


class MhcPostParityTest(parameterized.TestCase):
    @parameterized.product(num_tokens=[1, 17, 128], hidden_size=[256, 7168])
    def test_matches_torch_reference(self, num_tokens, hidden_size):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((num_tokens, hidden_size), dtype=np.float32)
        residual = rng.standard_normal(
            (num_tokens, HC_MULT, hidden_size), dtype=np.float32
        )
        # Mimic mhc_pre outputs: positive doubly-normalized-ish comb mix and
        # sigmoid-scaled post mix, both f32.
        post_mix = (
            2.0 / (1.0 + np.exp(-rng.standard_normal((num_tokens, HC_MULT, 1))))
        ).astype(np.float32)
        comb_raw = (
            np.abs(rng.standard_normal((num_tokens, HC_MULT, HC_MULT))).astype(
                np.float32
            )
            + 0.01
        )
        comb_mix = comb_raw / comb_raw.sum(axis=-1, keepdims=True)

        want = mhc_kernels.mhc_post_torch(
            torch.from_numpy(x).to(torch.bfloat16),
            torch.from_numpy(residual).to(torch.bfloat16),
            torch.from_numpy(post_mix),
            torch.from_numpy(comb_mix),
        )

        got = _ref_mhc_post(
            jnp.asarray(x).astype(jnp.bfloat16),
            jnp.asarray(residual).astype(jnp.bfloat16),
            jnp.asarray(post_mix),
            jnp.asarray(comb_mix),
        )

        self.assertEqual(got.shape, (num_tokens, HC_MULT, hidden_size))
        self.assertEqual(got.dtype, jnp.bfloat16)
        np.testing.assert_allclose(
            _to_np(got), want.float().numpy(), rtol=BF16_RTOL, atol=BF16_ATOL
        )


def _make_post_inputs(rng, num_tokens, hidden_size):
    x = rng.standard_normal((num_tokens, hidden_size), dtype=np.float32)
    residual = rng.standard_normal((num_tokens, HC_MULT, hidden_size), dtype=np.float32)
    post_mix = (
        2.0 / (1.0 + np.exp(-rng.standard_normal((num_tokens, HC_MULT, 1))))
    ).astype(np.float32)
    comb_raw = (
        np.abs(rng.standard_normal((num_tokens, HC_MULT, HC_MULT))).astype(np.float32)
        + 0.01
    )
    comb_mix = comb_raw / comb_raw.sum(axis=-1, keepdims=True)
    return (
        jnp.asarray(x).astype(jnp.bfloat16),
        jnp.asarray(residual).astype(jnp.bfloat16),
        jnp.asarray(post_mix),
        jnp.asarray(comb_mix),
    )


@pytest.mark.tpu_test
class MhcPostPallasSmallShapeTest(parameterized.TestCase):
    """Post kernel vs the jnp oracle at small shapes and ragged token
    counts (block indexing and padding); needs TPU hardware."""

    def setUp(self):
        super().setUp()
        if jax.default_backend() != "tpu":
            self.skipTest("Pallas TPU kernel needs TPU hardware")

    @parameterized.product(num_tokens=[1, 17, 64, 200], hidden_size=[256])
    def test_matches_reference(self, num_tokens, hidden_size):
        from vllm_torchtpu.kernels.deepseek_v4.mhc import post_kernel

        rng = np.random.default_rng(7)
        args = _make_post_inputs(rng, num_tokens, hidden_size)

        want = _ref_mhc_post(*args)
        got = post_kernel.mhc_post(*args, token_block_size=64)

        self.assertEqual(got.shape, want.shape)
        self.assertEqual(got.dtype, jnp.bfloat16)
        np.testing.assert_allclose(
            _to_np(got), _to_np(want), rtol=BF16_RTOL, atol=BF16_ATOL
        )


@pytest.mark.tpu_test
class MhcPostPallasTpuTest(parameterized.TestCase):
    """Compiled (Mosaic) post kernel vs the jnp reference. Needs TPU."""

    def setUp(self):
        super().setUp()
        if jax.default_backend() != "tpu":
            self.skipTest("Pallas TPU kernel needs TPU hardware")

    @parameterized.product(
        num_tokens=[16, 17, 128, 2048],
        token_block_size=[32, 64],
    )
    def test_matches_reference(self, num_tokens, token_block_size):
        from vllm_torchtpu.kernels.deepseek_v4.mhc import post_kernel

        rng = np.random.default_rng(8)
        args = _make_post_inputs(rng, num_tokens, 7168)

        want = _ref_mhc_post(*args)
        got = post_kernel.mhc_post(*args, token_block_size=token_block_size)

        self.assertEqual(got.shape, want.shape)
        np.testing.assert_allclose(
            _to_np(got), _to_np(want), rtol=BF16_RTOL, atol=BF16_ATOL
        )


def _make_fused_inputs(rng, num_tokens, hidden_size):
    """x/residual/gates (post-style) plus fn/scale/base (pre-style)."""
    x, residual, post_mix, comb_mix = _make_post_inputs(rng, num_tokens, hidden_size)
    _, fn, hc_scale, hc_base = _make_pre_inputs(rng, num_tokens, hidden_size)
    return (
        x,
        residual,
        post_mix,
        comb_mix,
        jnp.asarray(fn),
        jnp.asarray(hc_scale),
        jnp.asarray(hc_base),
    )


def _fused_args(rng, num_tokens, hidden_size, sinkhorn_repeat=20):
    x, res, plm, crm, fn, sc, hb = _make_fused_inputs(rng, num_tokens, hidden_size)
    return (
        x,
        res,
        plm,
        crm,
        fn,
        sc,
        hb,
        RMS_EPS,
        HC_PRE_EPS,
        HC_SINKHORN_EPS,
        HC_POST_MULT_VALUE,
        sinkhorn_repeat,
    )


@pytest.mark.tpu_test
class MhcRepeatStreamsPallasTpuTest(parameterized.TestCase):
    """Compiled chain-start streams kernel vs jnp.repeat. Needs TPU."""

    def setUp(self):
        super().setUp()
        if jax.default_backend() != "tpu":
            self.skipTest("Pallas TPU kernel needs TPU hardware")

    @parameterized.product(num_tokens=[16, 17, 300, 2048], hc_mult=[4])
    def test_every_stream_is_the_input(self, num_tokens, hc_mult):
        from vllm_torchtpu.kernels.deepseek_v4.mhc import pre_kernel

        rng = np.random.default_rng(9)
        x = jnp.asarray(rng.standard_normal((num_tokens, 512)), jnp.bfloat16)
        got = pre_kernel.repeat_streams_2d(x, hc_mult, token_block_size=64)
        want = jnp.repeat(x[:, None, :], hc_mult, axis=1).reshape(num_tokens, -1)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.tpu_test
class MhcFusedPostPrePallasSmallShapeTest(parameterized.TestCase):
    """Fused seam kernel vs the sequential oracle at small shapes and
    ragged token counts; needs TPU hardware."""

    def setUp(self):
        super().setUp()
        if jax.default_backend() != "tpu":
            self.skipTest("Pallas TPU kernel needs TPU hardware")

    @parameterized.product(num_tokens=[1, 17, 64, 200], hidden_size=[256])
    def test_matches_sequential_reference(self, num_tokens, hidden_size):
        from vllm_torchtpu.kernels.deepseek_v4.mhc import fused_post_pre_kernel

        args = _fused_args(np.random.default_rng(9), num_tokens, hidden_size)
        fused_fn = fused_post_pre_kernel.mhc_fused_post_pre

        want_res, want_post, want_comb, want_layer = _ref_mhc_fused_post_pre(*args)
        got_res, got_post, got_comb, got_layer = fused_fn(*args, token_block_size=64)

        self.assertEqual(got_res.shape, want_res.shape)
        self.assertEqual(got_res.dtype, jnp.bfloat16)
        self.assertEqual(got_layer.dtype, jnp.bfloat16)
        np.testing.assert_allclose(
            _to_np(got_res), _to_np(want_res), rtol=BF16_RTOL, atol=BF16_ATOL
        )
        np.testing.assert_allclose(
            _to_np(got_post),
            _to_np(want_post),
            rtol=FUSED_SMALL_H_RTOL,
            atol=FUSED_F32_ATOL,
        )
        np.testing.assert_allclose(
            _to_np(got_comb),
            _to_np(want_comb),
            rtol=FUSED_SMALL_H_RTOL,
            atol=FUSED_F32_ATOL,
        )
        np.testing.assert_allclose(
            _to_np(got_layer), _to_np(want_layer), rtol=BF16_RTOL, atol=BF16_ATOL
        )


@pytest.mark.tpu_test
class MhcFusedPostPrePallasTpuTest(parameterized.TestCase):
    """Compiled (Mosaic) fused seam kernel vs the sequential reference.
    Needs TPU hardware."""

    def setUp(self):
        super().setUp()
        if jax.default_backend() != "tpu":
            self.skipTest("Pallas TPU kernel needs TPU hardware")

    @parameterized.product(
        num_tokens=[16, 17, 128, 2048],
        token_block_size=[32, 64],
    )
    def test_matches_sequential_reference(self, num_tokens, token_block_size):
        from vllm_torchtpu.kernels.deepseek_v4.mhc import fused_post_pre_kernel

        args = _fused_args(np.random.default_rng(10), num_tokens, 7168)
        fused_fn = fused_post_pre_kernel.mhc_fused_post_pre

        want = _ref_mhc_fused_post_pre(*args)
        got = fused_fn(*args, token_block_size=token_block_size)

        for g, w, tol in zip(got, want, ("bf16", "f32", "f32", "bf16")):
            rtol, atol = (
                (BF16_RTOL, BF16_ATOL)
                if tol == "bf16"
                else (FUSED_F32_RTOL, FUSED_F32_ATOL)
            )
            np.testing.assert_allclose(_to_np(g), _to_np(w), rtol=rtol, atol=atol)


@pytest.mark.tpu_test
class MhcPreMixesPallasSmallShapeTest(parameterized.TestCase):
    """Mix-GEMM kernel vs the jnp oracle at small shapes and ragged
    token counts, validating block indexing and padding; needs TPU
    hardware."""

    def setUp(self):
        super().setUp()
        if jax.default_backend() != "tpu":
            self.skipTest("Pallas TPU kernel needs TPU hardware")

    @parameterized.product(num_tokens=[1, 17, 64, 200], hidden_size=[256])
    def test_matches_reference(self, num_tokens, hidden_size):
        from vllm_torchtpu.kernels.deepseek_v4.mhc import pre_kernel

        rng = np.random.default_rng(4)
        residual, fn, _, _ = _make_pre_inputs(rng, num_tokens, hidden_size)
        x2d = (
            jnp.asarray(residual)
            .astype(jnp.bfloat16)
            .reshape(num_tokens, HC_MULT * hidden_size)
        )
        fn_j = jnp.asarray(fn)

        want_mixes, want_sqrsum = _ref_mhc_pre_mixes(x2d, fn_j)
        got_mixes, got_sqrsum = pre_kernel.mhc_pre_mixes(
            x2d,
            fn_j,
            token_block_size=64,
        )

        self.assertEqual(got_mixes.shape, want_mixes.shape)
        self.assertEqual(got_sqrsum.shape, want_sqrsum.shape)
        np.testing.assert_allclose(
            _to_np(got_mixes), _to_np(want_mixes), rtol=F32_RTOL, atol=F32_ATOL
        )
        np.testing.assert_allclose(
            _to_np(got_sqrsum), _to_np(want_sqrsum), rtol=F32_RTOL, atol=F32_ATOL
        )


@pytest.mark.tpu_test
class MhcPrePallasTpuTest(parameterized.TestCase):
    """Compiled (Mosaic) kernel vs the jnp reference. Needs TPU hardware."""

    def setUp(self):
        super().setUp()
        if jax.default_backend() != "tpu":
            self.skipTest("Pallas TPU kernel needs TPU hardware")

    @parameterized.product(
        num_tokens=[16, 17, 128, 2048],
        token_block_size=[64, 128],
    )
    def test_mixes_matches_reference(self, num_tokens, token_block_size):
        from vllm_torchtpu.kernels.deepseek_v4.mhc import pre_kernel

        hidden_size = 7168  # DeepSeek-V4 shape; D = 28672
        rng = np.random.default_rng(5)
        residual, fn, _, _ = _make_pre_inputs(rng, num_tokens, hidden_size)
        x2d = (
            jnp.asarray(residual)
            .astype(jnp.bfloat16)
            .reshape(num_tokens, HC_MULT * hidden_size)
        )
        fn_j = jnp.asarray(fn)

        want_mixes, want_sqrsum = _ref_mhc_pre_mixes(x2d, fn_j)
        got_mixes, got_sqrsum = pre_kernel.mhc_pre_mixes(
            x2d, fn_j, token_block_size=token_block_size
        )

        np.testing.assert_allclose(
            _to_np(got_mixes), _to_np(want_mixes), rtol=F32_RTOL, atol=F32_ATOL
        )
        np.testing.assert_allclose(
            _to_np(got_sqrsum), _to_np(want_sqrsum), rtol=F32_RTOL, atol=F32_ATOL
        )

    @parameterized.product(num_tokens=[16, 128], sinkhorn_repeat=[1, 20])
    def test_full_op_matches_reference(self, num_tokens, sinkhorn_repeat):
        from vllm_torchtpu.kernels.deepseek_v4.mhc import pre_kernel

        hidden_size = 7168
        rng = np.random.default_rng(6)
        residual, fn, hc_scale, hc_base = _make_pre_inputs(rng, num_tokens, hidden_size)
        args = (
            jnp.asarray(residual).astype(jnp.bfloat16),
            jnp.asarray(fn),
            jnp.asarray(hc_scale),
            jnp.asarray(hc_base),
            RMS_EPS,
            HC_PRE_EPS,
            HC_SINKHORN_EPS,
            HC_POST_MULT_VALUE,
            sinkhorn_repeat,
        )

        want_post, want_comb, want_layer = _ref_mhc_pre(*args)
        got_post, got_comb, got_layer = pre_kernel.mhc_pre(*args)

        self.assertEqual(got_layer.dtype, jnp.bfloat16)
        np.testing.assert_allclose(
            _to_np(got_post), _to_np(want_post), rtol=F32_RTOL, atol=F32_ATOL
        )
        np.testing.assert_allclose(
            _to_np(got_comb), _to_np(want_comb), rtol=F32_RTOL, atol=F32_ATOL
        )
        np.testing.assert_allclose(
            _to_np(got_layer), _to_np(want_layer), rtol=BF16_RTOL, atol=BF16_ATOL
        )


GLM_NORM_EPS = 1e-5


def _ref_rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    xf = x.astype(jnp.float32)
    var = jnp.mean(xf * xf, axis=-1, keepdims=True)
    return (xf * jax.lax.rsqrt(var + eps) * weight).astype(jnp.bfloat16)


def _gated_weights(fn, hc_scale, hc_base, hidden_size, rng):
    table = utils.gate_table(hc_scale, hc_base, HC_MULT)
    norm_w = jnp.asarray(rng.uniform(0.5, 1.5, hidden_size).astype(np.float32))
    return utils.stack_fn3(fn), table, norm_w


class MhcPrepareWeightsTest(absltest.TestCase):
    """The load-time torch weight prep is the kernels' JAX definition."""

    def test_matches_jax_stack_and_gate_table_bitwise(self):
        from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4 import (
            deepseek_v4_mhc_op,
        )

        rng = np.random.default_rng(11)
        _, fn, hc_scale, hc_base = _make_pre_inputs(rng, 1, 256)
        got = deepseek_v4_mhc_op.prepare_mhc_weights(
            torch.from_numpy(fn), torch.from_numpy(hc_scale), torch.from_numpy(hc_base)
        )
        want = (
            utils.stack_fn3(jnp.asarray(fn)),
            utils.gate_table(jnp.asarray(hc_scale), jnp.asarray(hc_base), HC_MULT),
        )
        for g, w in zip(got, want):
            np.testing.assert_array_equal(g.float().numpy(), _to_np(w))


@pytest.mark.tpu_test
class MhcGatedPallasTest(parameterized.TestCase):
    """Gated pre / seam kernels (gates, Sinkhorn and the sublayer RMSNorm
    in-kernel) vs the XLA gates + jnp RMSNorm reference. Needs TPU."""

    def setUp(self):
        super().setUp()
        if jax.default_backend() != "tpu":
            self.skipTest("Pallas TPU kernel needs TPU hardware")

    @parameterized.product(
        # 512 at block 256: two blocks, each in 64-row pieces.
        num_tokens=[1, 17, 64, 200, 512],
        hidden_size=[256, 4096],
        token_block_size=[32, 256],
    )
    def test_fused_matches_reference(self, num_tokens, hidden_size, token_block_size):
        from vllm_torchtpu.kernels.deepseek_v4.mhc import fused_post_pre_kernel

        rng = np.random.default_rng(12)
        args = _fused_args(rng, num_tokens, hidden_size)
        x, res, plm, crm, fn, sc, hb = args[:7]
        weights = _gated_weights(fn, sc, hb, hidden_size, rng)

        want_res, want_post, want_comb, want_layer = _ref_mhc_fused_post_pre(*args)
        want_layer = _ref_rms_norm(want_layer, weights[-1], GLM_NORM_EPS)
        got = fused_post_pre_kernel.mhc_fused_post_pre_gated(
            x,
            res,
            plm,
            crm,
            *weights,
            *args[7:],
            GLM_NORM_EPS,
            token_block_size=token_block_size,
        )

        f32_rtol = FUSED_SMALL_H_RTOL if hidden_size == 256 else FUSED_F32_RTOL
        for g, w, kind in zip(
            got,
            (want_res, want_post, want_comb, want_layer),
            ("bf16", "f32", "f32", "bf16"),
        ):
            self.assertEqual(g.shape, w.shape)
            rtol, atol = (
                (BF16_RTOL, BF16_ATOL) if kind == "bf16" else (f32_rtol, FUSED_F32_ATOL)
            )
            np.testing.assert_allclose(_to_np(g), _to_np(w), rtol=rtol, atol=atol)

    @parameterized.product(num_tokens=[1, 17, 200], hidden_size=[256, 4096])
    def test_pre_matches_reference(self, num_tokens, hidden_size):
        from vllm_torchtpu.kernels.deepseek_v4.mhc import pre_kernel

        rng = np.random.default_rng(13)
        residual, fn, hc_scale, hc_base = _make_pre_inputs(rng, num_tokens, hidden_size)
        residual = jnp.asarray(residual).astype(jnp.bfloat16)
        weights = _gated_weights(
            jnp.asarray(fn),
            jnp.asarray(hc_scale),
            jnp.asarray(hc_base),
            hidden_size,
            rng,
        )
        consts = (RMS_EPS, HC_PRE_EPS, HC_SINKHORN_EPS, HC_POST_MULT_VALUE, 20)

        want_post, want_comb, want_layer = _ref_mhc_pre(
            residual,
            jnp.asarray(fn),
            jnp.asarray(hc_scale),
            jnp.asarray(hc_base),
            *consts,
        )
        want_layer = _ref_rms_norm(want_layer, weights[-1], GLM_NORM_EPS)
        got = pre_kernel.mhc_pre_gated(residual, *weights, *consts, GLM_NORM_EPS)

        for g, w, (rtol, atol) in zip(
            got,
            (want_post, want_comb, want_layer),
            ((F32_RTOL, F32_ATOL), (F32_RTOL, F32_ATOL), (BF16_RTOL, BF16_ATOL)),
        ):
            self.assertEqual(g.shape, w.shape)
            np.testing.assert_allclose(_to_np(g), _to_np(w), rtol=rtol, atol=atol)

    @parameterized.parameters(2, 4)
    def test_fused_row_chunks_fill_one_layer_input(self, chunks):
        """Row chunks writing one layer input in place (layer_out*), or
        concatenated, match one call over every row, bit for bit."""
        from vllm_torchtpu.kernels.deepseek_v4.mhc import fused_post_pre_kernel

        rng = np.random.default_rng(15)
        num_tokens, hidden_size = 512, 256
        args = _fused_args(rng, num_tokens, hidden_size)
        weights = _gated_weights(*args[4:7], hidden_size, rng)

        def seam(x, res, plm, crm, **layer_out):
            return fused_post_pre_kernel.mhc_fused_post_pre_gated(
                x,
                res,
                plm,
                crm,
                *weights,
                *args[7:],
                GLM_NORM_EPS,
                token_block_size=64,  # the same blocks for every call
                **layer_out,
            )

        want = seam(*args[:4])
        rows = num_tokens // chunks
        layer = None
        for k in range(chunks):
            part = slice(k * rows, (k + 1) * rows)
            got = seam(
                *(a[part] for a in args[:4]),
                layer_out=layer,
                layer_out_tokens=num_tokens,
                layer_out_offset=k * rows,
            )
            layer = got[3]
            for g, w in zip(got[:3], want[:3]):
                np.testing.assert_array_equal(_to_np(g), _to_np(w[part]))
        np.testing.assert_array_equal(_to_np(layer), _to_np(want[3]))
        # The reduce seam's layer_in_chunks form: each chunk's own layer
        # input, concatenated, is the same buffer.
        pieces = [
            seam(*(a[k * rows : (k + 1) * rows] for a in args[:4]))[3]
            for k in range(chunks)
        ]
        np.testing.assert_array_equal(
            _to_np(jnp.concatenate(pieces, axis=0)), _to_np(want[3])
        )

    def test_fused_reads_e5m2_sublayer_output_as_its_bf16_cast(self):
        """An E5M2 x (a row-chunked all-reduce's FP8 wire) gives the outputs
        of its bf16 cast, bit for bit."""
        from vllm_torchtpu.kernels.deepseek_v4.mhc import fused_post_pre_kernel

        rng = np.random.default_rng(16)
        args = _fused_args(rng, 256, 256)
        weights = _gated_weights(*args[4:7], 256, rng)
        x8 = args[0].astype(jnp.float8_e5m2)

        def seam(x):
            return fused_post_pre_kernel.mhc_fused_post_pre_gated(
                x, *args[1:4], *weights, *args[7:], GLM_NORM_EPS
            )

        for g, w in zip(seam(x8), seam(x8.astype(jnp.bfloat16))):
            np.testing.assert_array_equal(_to_np(g), _to_np(w))

    def test_padded_zero_rows_are_finite(self):
        """vLLM pads token buckets with all-zero rows; they must not NaN."""
        from vllm_torchtpu.kernels.deepseek_v4.mhc import fused_post_pre_kernel

        rng = np.random.default_rng(14)
        args = list(_fused_args(rng, 32, 256))
        args[0] = args[0].at[20:].set(0)
        args[1] = args[1].at[20:].set(0)
        weights = _gated_weights(args[4], args[5], args[6], 256, rng)
        got = fused_post_pre_kernel.mhc_fused_post_pre_gated(
            *args[:4], *weights, *args[7:], GLM_NORM_EPS
        )
        for out in got:
            self.assertTrue(bool(jnp.isfinite(out.astype(jnp.float32)).all()))


if __name__ == "__main__":
    absltest.main()
