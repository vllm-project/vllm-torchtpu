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
"""Checks for the DeepSeek-V4.1 delayed mHC.

The oracle is vLLM's ``mhc_pre_delayed_torch``. ``delayed_pre_flat_jax``
takes the XLA path below 64 tokens (or off a multiple of 64) and the Pallas
pass otherwise; the Pallas cases need TPU hardware.
"""

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_delayed_torch

from vllm_torchtpu.models.deepseek_v41.adapter import mhc
from vllm_torchtpu.models.deepseek_v41.kernels import decode_preparation as prep

MULT = 4
MIXES = MULT * (MULT + 2)
CONSTANTS = (1e-6, 1e-6, 1e-6, 2.0, 20)  # rms, pre, sinkhorn eps; post mult; repeats
GATE_RTOL, GATE_ATOL = 5e-3, 1e-5
BF16_RTOL, BF16_ATOL = 2e-2, 2e-2


def _inputs(tokens, dim, seed=0):
    rng = np.random.default_rng(seed)
    residual = torch.from_numpy(rng.standard_normal((tokens, MULT, dim))).bfloat16()
    fn = torch.from_numpy(0.02 * rng.standard_normal((MIXES, MULT * dim))).float()
    scale = torch.from_numpy(1.0 + 0.1 * rng.standard_normal(3)).float()
    base = torch.from_numpy(0.5 * rng.standard_normal(MIXES)).float()
    previous_pre = torch.from_numpy(rng.uniform(0.0, 1.0, (tokens, MULT))).float()
    return residual, fn, scale, base, previous_pre


def _post_inputs(tokens, dim, seed=1):
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(rng.standard_normal((tokens, dim))).bfloat16()
    post_mix = torch.from_numpy(rng.uniform(0.0, 2.0, (tokens, MULT, 1))).float()
    comb_mix = torch.from_numpy(rng.uniform(0.0, 1.0, (tokens, MULT, MULT))).float()
    comb_mix = comb_mix / comb_mix.sum(dim=-1, keepdim=True)
    return x, post_mix, comb_mix


def _jax(t: torch.Tensor) -> jax.Array:
    if t.dtype == torch.bfloat16:
        return jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)
    return jnp.asarray(t.numpy())


def _np(a) -> np.ndarray:
    if isinstance(a, torch.Tensor):
        return a.float().numpy()
    return np.asarray(jnp.asarray(a).astype(jnp.float32))


def _check(tokens, dim, packed):
    residual, fn, scale, base, previous_pre = _inputs(tokens, dim)
    weight = mhc.pack_mix_weight(fn) if packed else fn
    got = mhc.delayed_pre_flat_jax(
        _jax(residual.flatten(1)),
        _jax(weight),
        _jax(scale),
        _jax(base),
        _jax(previous_pre),
        *CONSTANTS,
    )
    want = mhc_pre_delayed_torch(
        residual, fn, scale, base, *CONSTANTS, pre_mix=previous_pre
    )
    post, comb, value, new_pre = got
    assert post.shape == tuple(want[0].shape)
    assert value.dtype == jnp.bfloat16
    for g, w in ((post, want[0]), (comb, want[1]), (new_pre, want[3])):
        np.testing.assert_allclose(_np(g), _np(w), rtol=GATE_RTOL, atol=GATE_ATOL)
    np.testing.assert_allclose(_np(value), _np(want[2]), rtol=BF16_RTOL, atol=BF16_ATOL)


def _check_post_pre(tokens, dim, packed):
    residual, fn, scale, base, previous_pre = _inputs(tokens, dim)
    x, post_mix, comb_mix = _post_inputs(tokens, dim)
    weight = mhc.pack_mix_weight(fn) if packed else fn
    got = mhc.delayed_post_pre_flat_jax(
        _jax(x),
        _jax(residual.flatten(1)),
        _jax(post_mix),
        _jax(comb_mix),
        _jax(weight),
        _jax(scale),
        _jax(base),
        _jax(previous_pre),
        *CONSTANTS,
    )
    # 1. Exact bitwise parity against two-step (_post_jax -> delayed_pre_flat_jax)
    # on the pre path the fused seam mirrors: not the balanced decode pass,
    # which sums in another order (test_balanced_pre_matches_native_path).
    step_flat = mhc._post_jax(
        _jax(x), _jax(residual.flatten(1)), _jax(post_mix), _jax(comb_mix)
    )
    with mock.patch.object(prep, "admit", return_value=False):
        step_pre = mhc.delayed_pre_flat_jax(
            step_flat,
            _jax(weight),
            _jax(scale),
            _jax(base),
            _jax(previous_pre),
            *CONSTANTS,
        )
    flat_new, post, comb, value, new_pre = got
    np.testing.assert_array_equal(_np(flat_new), _np(step_flat))
    for g, s in zip((post, comb, value, new_pre), step_pre):
        np.testing.assert_array_equal(_np(g), _np(s))

    # 2. Close agreement with vLLM PyTorch reference
    want_res = mhc_post_torch(x, residual, post_mix, comb_mix)
    want = mhc_pre_delayed_torch(
        want_res, fn, scale, base, *CONSTANTS, pre_mix=previous_pre
    )
    np.testing.assert_allclose(
        _np(flat_new.reshape(tokens, MULT, dim)),
        _np(want_res),
        rtol=BF16_RTOL,
        atol=BF16_ATOL,
    )
    for g, w in ((post, want[0]), (comb, want[1]), (new_pre, want[3])):
        np.testing.assert_allclose(_np(g), _np(w), rtol=GATE_RTOL, atol=GATE_ATOL)
    np.testing.assert_allclose(_np(value), _np(want[2]), rtol=BF16_RTOL, atol=BF16_ATOL)


def test_packed_weight_is_exact_split():
    _, fn, *_ = _inputs(1, 256)
    packed = mhc.pack_mix_weight(fn).float()  # [K, 128]: hi | mid | lo | 0
    parts = packed[:, : 3 * MIXES].T.reshape(3, MIXES, -1)
    torch.testing.assert_close(parts.sum(0), fn, rtol=0, atol=0)
    assert torch.count_nonzero(packed[:, 3 * MIXES :]) == 0


def test_torch_and_jax_packing_agree():
    _, fn, *_ = _inputs(1, 256)
    want = mhc._pack_mix_weight(_jax(fn))
    np.testing.assert_array_equal(_np(mhc.pack_mix_weight(fn)), _np(want))


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "tokens", [1, 8, 16, 24, 32, 48, 63, 100, 144, 192, 288, 384, 512]
)
def test_xla_path_matches_torch_reference(tokens, packed):
    """Token counts the Pallas pass does not take."""
    _check(tokens, 256, packed)
    _check_post_pre(tokens, 256, packed)


@pytest.mark.tpu_test
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "tokens,dim",
    [
        (64, 256),
        (96, 256),
        (256, 256),
        (1024, 256),
        (128, 5120),
        (288, 5120),  # balanced decode path (decode_preparation MHC_TOKENS)
    ],
)
def test_pallas_path_matches_torch_reference(tokens, dim, packed):
    if jax.default_backend() != "tpu":
        pytest.skip("Pallas TPU kernel needs TPU hardware")
    _check(tokens, dim, packed)
    _check_post_pre(tokens, dim, packed)


@pytest.mark.tpu_test
@pytest.mark.parametrize("packed", [False, True])
def test_balanced_pre_matches_native_path(monkeypatch, packed):
    """T288 balanced Pallas pre vs the XLA path taken under fusion ``off``.

    The balanced collapse sums ``(t0 + t2) + (t1 + t3)`` and the gates come
    from ``_pre_gates``, so agreement is within tolerance, not bitwise.
    """
    if jax.default_backend() != "tpu":
        pytest.skip("Pallas TPU kernel needs TPU hardware")

    tokens, dim = 288, 5120
    residual, fn, scale, base, previous_pre = _inputs(tokens, dim, seed=3)
    weight = mhc.pack_mix_weight(fn) if packed else fn
    args = (
        _jax(residual.flatten(1)),
        _jax(weight),
        _jax(scale),
        _jax(base),
        _jax(previous_pre),
        *CONSTANTS,
    )
    assert mhc._admit_balanced_pre(tokens, MULT, dim, jnp.bfloat16)
    fused = mhc.delayed_pre_flat_jax(*args)
    # The native path is the one a refused admission takes.
    monkeypatch.setattr(prep, "admit", lambda *args, **kwargs: False)
    assert not mhc._admit_balanced_pre(tokens, MULT, dim, jnp.bfloat16)
    native = mhc.delayed_pre_flat_jax(*args)
    post, comb, value, new_pre = fused
    for g, w in ((post, native[0]), (comb, native[1]), (new_pre, native[3])):
        np.testing.assert_allclose(_np(g), _np(w), rtol=GATE_RTOL, atol=GATE_ATOL)
    np.testing.assert_allclose(
        _np(value), _np(native[2]), rtol=BF16_RTOL, atol=BF16_ATOL
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("mult", [2, 4])
def test_collapse_flat_matches_view_sum(mult):
    """Slice collapse equals the ``[T, M, D]`` view sum.

    Bitwise on TPU, where ``(s0 + s2) + (s1 + s3)`` is XLA's reduce order for
    the view; CPU XLA may sum in another order, so it only checks closeness.
    """
    rng = np.random.default_rng(2)
    tokens, dim = 16, 256
    flat = jnp.asarray(rng.standard_normal((tokens, mult * dim)) * 4, jnp.bfloat16)
    pre = jnp.asarray(rng.uniform(0.01, 1.5, (tokens, mult)), jnp.float32)

    def view_sum(f, p):
        view = f.reshape(tokens, mult, dim).astype(jnp.float32)
        return (p[..., None] * view).sum(1)

    want = jax.jit(view_sum)(flat, pre)
    got = jax.jit(mhc._collapse_flat)(flat, pre)
    if jax.default_backend() == "tpu":
        np.testing.assert_array_equal(_np(got), _np(want))
    else:
        np.testing.assert_allclose(_np(got), _np(want), rtol=1e-6, atol=1e-5)


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [17, 240, 288, 2048])
def test_aux_mean_preserves_tpu_reduction_order(tokens):
    if jax.default_backend() != "tpu":
        pytest.skip("The reference reduction tree is specific to TPU")
    generator = torch.Generator().manual_seed(2702)
    shape = (tokens, MULT, 5120)
    residual = (
        torch.randn(shape, generator=generator)
        * torch.pow(2.0, torch.randint(-30, 30, shape, generator=generator))
    ).bfloat16()
    # Sequential or adjacent-pair accumulation loses these cancellation cases.
    patterns = torch.tensor(
        [[1e10, 1, -1e10, 1], [1e10, -1e10, 1, 1], [1, 1, 1e10, -1e10]]
    ).bfloat16()
    residual[0, :, : len(patterns)] = patterns.T
    flat = residual.flatten(1).to("tpu")

    def baseline(value):
        return value.view(tokens, MULT, 5120).mean(1)

    def candidate(value):
        return mhc._residual_mean(value.view(tokens, MULT, 5120))

    original = torch.compile(baseline, backend="tpu", fullgraph=True, dynamic=False)
    optimized = torch.compile(candidate, backend="tpu", fullgraph=True, dynamic=False)
    torch.testing.assert_close(
        optimized(flat).cpu(), original(flat).cpu(), rtol=0, atol=0
    )
    torch._dynamo.reset()


@pytest.fixture(scope="module")
def tpu_ops():
    """The real mHC op registrations, as at model startup."""
    if jax.default_backend() != "tpu":
        pytest.skip("The registered mHC ops run on TPU")
    from jax.sharding import Mesh

    from vllm_torchtpu.models.deepseek_v41.adapter import shifted_mhc_op
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    mesh = Mesh(np.asarray(jax.devices()[:1]), ("test",))
    with set_vllm_model_wrapper_context(mesh=mesh):
        mhc.initialize_delayed_mhc()
        shifted_mhc_op.initialize_shifted_mhc()
        mhc.initialize_mhc_post()
        mhc.initialize_flat_collapse()


@pytest.mark.tpu_test
@pytest.mark.parametrize("fuse_rms", [False, True])
def test_torch_wrappers_on_tpu_match_vllm_reference(tpu_ops, monkeypatch, fuse_rms):
    """shifted_post_pre, pre and flat_collapse through the registered ops."""
    from vllm_torchtpu.models.deepseek_v41.ops.tensor import rms_norm

    calls = []

    def counted(name, op):
        def call(*args):
            calls.append(name)
            return op(*args)

        return call

    for name in ("_pre_flat_op", "_post_pre_flat_op", "_flat_collapse_op"):
        monkeypatch.setattr(mhc, name, counted(name, getattr(mhc, name)))
    fused_op = counted("fused_rms", mhc.get_shifted_post_pre_rms_op())
    monkeypatch.setattr(mhc, "get_shifted_post_pre_rms_op", lambda: fused_op)

    tokens, dim = 288, 5120
    residual, fn, scale, base, previous_pre = _inputs(tokens, dim, seed=5)
    x, post_mix, comb_mix = _post_inputs(tokens, dim, seed=6)
    norm = 1.0 + 0.1 * torch.randn(dim, generator=torch.Generator().manual_seed(7))
    norm = norm.bfloat16()
    weight = mhc.pack_mix_weight(fn.to("tpu"))

    def step(x, residual, post, comb, weight, scale, base, pre, norm):
        shifted = mhc.shifted_post_pre(
            x,
            residual,
            post,
            comb,
            weight,
            scale,
            base,
            *CONSTANTS,
            pre_mix=pre,
            norm_weight=norm,
            fuse_rms=fuse_rms,
        )
        plain = mhc.pre(residual, weight, scale, base, *CONSTANTS, pre_mix=pre)
        return shifted, plain, mhc.flat_collapse(residual, pre)

    compiled = torch.compile(step, backend="tpu", fullgraph=True, dynamic=False)
    tensors = (x, residual, post_mix, comb_mix)
    shifted, plain, collapsed = compiled(
        *(t.to("tpu") for t in tensors),
        weight,
        scale.to("tpu"),
        base.to("tpu"),
        previous_pre.to("tpu"),
        norm.to("tpu"),
    )
    seam = "fused_rms" if fuse_rms else "_post_pre_flat_op"
    assert sorted(set(calls)) == sorted({seam, "_pre_flat_op", "_flat_collapse_op"})
    want_residual = mhc_post_torch(x, residual, post_mix, comb_mix)
    want = mhc_pre_delayed_torch(
        want_residual, fn, scale, base, *CONSTANTS, pre_mix=previous_pre
    )
    got_residual, post, comb, value, next_pre, _ = (t.cpu() for t in shifted)
    np.testing.assert_allclose(
        _np(got_residual), _np(want_residual), rtol=BF16_RTOL, atol=BF16_ATOL
    )
    for g, w in ((post, want[0]), (comb, want[1]), (next_pre, want[3])):
        np.testing.assert_allclose(_np(g), _np(w), rtol=GATE_RTOL, atol=GATE_ATOL)
    np.testing.assert_allclose(
        _np(value), _np(rms_norm(want[2], norm, 1e-6)), rtol=BF16_RTOL, atol=BF16_ATOL
    )
    want_plain = mhc_pre_delayed_torch(
        residual, fn, scale, base, *CONSTANTS, pre_mix=previous_pre
    )
    for g, w in zip(plain, want_plain, strict=True):
        np.testing.assert_allclose(_np(g.cpu()), _np(w), rtol=BF16_RTOL, atol=BF16_ATOL)
    np.testing.assert_allclose(
        _np(collapsed.cpu()),
        _np(mhc.collapse(residual, previous_pre)),
        rtol=BF16_RTOL,
        atol=BF16_ATOL,
    )


@pytest.mark.tpu_test
def test_pack_mix_weights_packs_tpu_fp32_weights_once(tpu_ops):
    fn = torch.randn(MIXES, MULT * 256, generator=torch.Generator().manual_seed(3))
    layer = torch.nn.Module()
    layer.hc_attn_fn = torch.nn.Parameter(fn.to("tpu"), requires_grad=False)
    layer.hc_ffn_fn = torch.nn.Parameter(fn.to("tpu"), requires_grad=False)
    mhc.pack_mix_weights([layer])
    for name in ("hc_attn_fn", "hc_ffn_fn"):
        packed = getattr(layer, name)
        assert packed.dtype == torch.bfloat16 and packed.shape == (MULT * 256, 128)
        assert torch.equal(packed.cpu(), mhc.pack_mix_weight(fn))
    mhc.pack_mix_weights([layer])  # already BF16: unchanged
    assert layer.hc_attn_fn.dtype == torch.bfloat16
