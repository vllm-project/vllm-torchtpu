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
"""R-5 ``ERGO_FUSED_RESIDUAL_RMSNORM``: fused Pallas Ergo sublayer boundary.

CPU: flag parsing, interpret-mode parity against a JAX transcription of
``ergo_residual_norm`` (FP32-close; a 1-ulp FP32 difference before a BF16 cast
can flip that BF16 value), and TPU v7x Mosaic lowering at H=8192 with a partial
last row block. TPU: the torch op against the PyTorch reference path.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.ergo import fused_residual_norm as frn

_ENV = "ERGO_FUSED_RESIDUAL_RMSNORM"
_EPS = 1e-5


def _reference(b, r, pw, bc, rc, nw, eps, s=None, ss=None):
    """JAX transcription of ``layers.ergo_residual_norm`` (same op order)."""
    bd = b.dtype
    b = b.astype(jnp.float32)
    if s is not None:
        s = s.astype(jnp.float32)
        s_rms = jnp.sqrt(jnp.mean(s * s, -1, keepdims=True) + eps)
        s = (s / s_rms * ss).astype(bd).astype(jnp.float32)
        b = (b + s).astype(bd).astype(jnp.float32)
    b = b * jax.lax.rsqrt(jnp.mean(b * b, -1, keepdims=True) + eps) * pw
    ro = bc * b + rc * r.astype(jnp.float32)
    nxt = ro * jax.lax.rsqrt(jnp.mean(ro * ro, -1, keepdims=True) + eps) * nw
    return ro, nxt.astype(bd)


def _inputs(rng, rows, hidden, shared):
    b = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16)
    r = jnp.asarray(rng.standard_normal((rows, hidden)) * 3, jnp.float32)
    ws = [jnp.asarray(rng.uniform(0.5, 1.5, hidden), jnp.float32) for _ in range(5)]
    s = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16) if shared else None
    return b, r, ws[:4], s, (ws[4] if shared else None)


def _assert_close(got, want):
    ro, nxt = (np.asarray(x) for x in got)
    ro_ref, nxt_ref = (np.asarray(x) for x in want)
    assert ro.dtype == np.float32 and nxt.dtype == nxt_ref.dtype
    assert ro.shape == ro_ref.shape and nxt.shape == nxt_ref.shape
    assert np.isfinite(ro).all() and np.isfinite(nxt.astype(np.float32)).all()
    # FP32-close: a rare BF16 flip upstream of the residual mix moves that
    # element by ~1 BF16 ulp and its row's rstd by ~1e-6.
    rel = np.abs(ro - ro_ref) / (np.abs(ro_ref) + 1.0)
    assert np.mean(rel > 1e-5) <= 1e-2
    assert rel.max() <= 2**-6
    flips = nxt.astype(np.float32) != nxt_ref.astype(np.float32)
    assert flips.mean() <= 1e-3
    np.testing.assert_allclose(
        nxt.astype(np.float32), nxt_ref.astype(np.float32), rtol=2**-6, atol=2**-6
    )


def test_fused_residual_norm_flag_default_off(monkeypatch):
    monkeypatch.delenv(_ENV, raising=False)
    assert frn.fused_residual_norm_enabled() is False
    monkeypatch.setenv(_ENV, "1")
    assert frn.fused_residual_norm_enabled() is True
    monkeypatch.setenv(_ENV, "0")
    assert frn.fused_residual_norm_enabled() is False


def test_fused_residual_norm_v2_flag_default_off(monkeypatch):
    monkeypatch.delenv("ERGO_FUSED_RESIDUAL_RMSNORM_V2", raising=False)
    assert frn.fused_residual_norm_v2_enabled() is False
    monkeypatch.setenv("ERGO_FUSED_RESIDUAL_RMSNORM_V2", "1")
    assert frn.fused_residual_norm_v2_enabled() is True
    monkeypatch.setenv("ERGO_FUSED_RESIDUAL_RMSNORM_V2", "0")
    assert frn.fused_residual_norm_v2_enabled() is False


@pytest.mark.parametrize("shared", [False, True], ids=["attn", "ffn_shared"])
@pytest.mark.parametrize("rows", [1, 8, 9, 16, 32, 108, 144, 256])
def test_fused_residual_norm_v2_interpret_matches_reference(rows, shared):
    if jax.default_backend() == "tpu":
        pytest.skip("interpret-mode check runs on CPU")
    b, r, ws, s, ss = _inputs(np.random.default_rng(rows + 100), rows, 1024, shared)
    got = frn.fused_residual_norm_jax(
        b, r, *ws, shared=s, shared_scale=ss, eps=_EPS, interpret=True, v2=True
    )
    _assert_close(got, _reference(b, r, *ws, _EPS, s, ss))


@pytest.mark.parametrize("shared", [False, True], ids=["attn", "ffn_shared"])
@pytest.mark.parametrize("rows", [1, 9, 108, 144, 256, 320, 576, 648, 1600])
def test_fused_residual_norm_v2_lowers_for_tpu7x(monkeypatch, rows, shared):
    if jax.default_backend() != "tpu":
        tpu_info = pytest.importorskip("jax._src.tpu_info")
        monkeypatch.setattr(tpu_info, "get_device_kind", lambda: "TPU7x")
        monkeypatch.setattr(tpu_info, "get_num_device_cores", lambda: 1)
        tpu_info.get_tpu_info.cache_clear()
    b, r, ws, s, ss = _inputs(np.random.default_rng(rows), rows, 8192, shared)

    def f(*a):
        if shared:
            b_, r_, s_, ss_, *w = a
            return frn.fused_residual_norm_jax(
                b_, r_, *w, shared=s_, shared_scale=ss_, eps=_EPS, v2=True
            )
        b_, r_, *w = a
        return frn.fused_residual_norm_jax(b_, r_, *w, eps=_EPS, v2=True)

    args = (b, r, s, ss, *ws) if shared else (b, r, *ws)
    text = jax.jit(f).trace(*args).lower(lowering_platforms=("tpu",)).as_text()
    assert "ergo_fused_residual_norm_v2" in text


@pytest.mark.parametrize("shared", [False, True], ids=["attn", "ffn_shared"])
@pytest.mark.parametrize("rows", [9, 32, 108, 256])
def test_fused_residual_norm_interpret_matches_reference(rows, shared):
    if jax.default_backend() == "tpu":
        pytest.skip("interpret-mode check runs on CPU")
    b, r, ws, s, ss = _inputs(np.random.default_rng(rows), rows, 1024, shared)
    got = frn.fused_residual_norm_jax(
        b, r, *ws, shared=s, shared_scale=ss, eps=_EPS, interpret=True
    )
    _assert_close(got, _reference(b, r, *ws, _EPS, s, ss))


@pytest.mark.parametrize("shared", [False, True], ids=["attn", "ffn_shared"])
def test_fused_residual_norm_lowers_for_tpu7x(monkeypatch, shared):
    if jax.default_backend() != "tpu":
        tpu_info = pytest.importorskip("jax._src.tpu_info")
        monkeypatch.setattr(tpu_info, "get_device_kind", lambda: "TPU7x")
        monkeypatch.setattr(tpu_info, "get_num_device_cores", lambda: 1)
        tpu_info.get_tpu_info.cache_clear()
    b, r, ws, s, ss = _inputs(np.random.default_rng(0), 108, 8192, shared)

    def f(*a):
        if shared:
            b_, r_, s_, ss_, *w = a
            return frn.fused_residual_norm_jax(b_, r_, *w, shared=s_, shared_scale=ss_, eps=_EPS)
        b_, r_, *w = a
        return frn.fused_residual_norm_jax(b_, r_, *w, eps=_EPS)

    args = (b, r, s, ss, *ws) if shared else (b, r, *ws)
    text = jax.jit(f).trace(*args).lower(lowering_platforms=("tpu",)).as_text()
    assert "ergo_fused_residual_norm" in text


@pytest.mark.tpu_test
@pytest.mark.parametrize("shared", [False, True], ids=["attn", "ffn_shared"])
@pytest.mark.parametrize("rows", [9, 108, 216, 256])
def test_fused_residual_norm_torch_tpu_matches_reference(monkeypatch, rows, shared):
    if jax.default_backend() != "tpu":
        pytest.skip("needs a TPU")
    import torch

    from vllm_torchtpu.models.ergo import layers

    hidden = 8192
    gen = torch.Generator().manual_seed(rows)

    def t(shape, dtype, scale=1.0):
        return (torch.randn(shape, generator=gen) * scale).to(dtype).to("tpu")

    b = t((rows, hidden), torch.bfloat16)
    r = t((rows, hidden), torch.float32, 3.0)
    ws = [(torch.rand(hidden, generator=gen) + 0.5).to("tpu") for _ in range(5)]
    s = t((rows, hidden), torch.bfloat16) if shared else None
    ss = ws[4] if shared else None
    args = (b, r, ws[0], ws[1], ws[2], ws[3], _EPS)

    with monkeypatch.context() as m:
        m.setattr(frn, "_ops", {})  # PyTorch reference path
        ref = layers.ergo_residual_norm(*args, shared=s, shared_scale=ss)
    assert frn.register_fused_residual_norm_ops(_EPS)
    assert frn.can_use_fused_residual_norm(b, _EPS)
    got = layers.ergo_residual_norm(*args, shared=s, shared_scale=ss)
    _assert_close(
        [x.cpu().float().numpy() if x.dtype != torch.float32 else x.cpu().numpy() for x in got],
        [x.cpu().float().numpy() if x.dtype != torch.float32 else x.cpu().numpy() for x in ref],
    )
