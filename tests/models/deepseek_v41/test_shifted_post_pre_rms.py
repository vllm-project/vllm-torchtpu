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

from vllm_torchtpu.models.deepseek_v41.kernels import shifted_post_pre_rms as mhc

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


def _layer(x, flat, post, comb, pre, weight, scale, base, norm):
    flat, post, comb, x, pre = mhc.shifted_post_pre_rms(
        x, flat, post, comb, weight, scale, base, pre, norm_weight=norm
    )
    return x, flat, post, comb, pre


def _bitwise_equal(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def test_is_supported_refuses_what_the_kernel_asserts(monkeypatch):
    x, flat, post, comb, pre, weight, scale, base, norm = jax.eval_shape(
        lambda: _inputs(96)
    )
    info = type("Info", (), {"chip_version": mhc.pltpu.ChipVersion.TPU_7X})
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(mhc.pltpu, "get_tpu_info", lambda: info)
    good = dict(
        x=x,
        flat=flat,
        post=post,
        comb=comb,
        pre=pre,
        weight=weight,
        scale=scale,
        base=base,
        norm_weight=norm,
    )
    assert mhc.is_supported(**good)

    def spec(*shape, dtype=jnp.float32):
        return jax.ShapeDtypeStruct(shape, dtype)

    bf16 = jnp.bfloat16
    # Each case breaks one clause and keeps every other input valid.
    for name, bad in (
        ("x", spec(96, D + 128, dtype=bf16)),
        ("flat", spec(112, M * D, dtype=bf16)),
        ("flat", spec(96, M * D)),
        ("post", spec(96, M, M)),
        ("post", spec(96, M, 1, dtype=bf16)),
        ("comb", spec(96, M, 1)),
        ("comb", spec(96, M, M, dtype=bf16)),
        ("pre", spec(96, M, dtype=bf16)),
        ("weight", spec(M * D, 64, dtype=bf16)),
        ("weight", spec(M * D, 128)),
        ("scale", spec(4)),
        ("scale", spec(3, dtype=bf16)),
        ("base", spec(M * M)),
        ("base", spec(M * (M + 2), dtype=bf16)),
        ("norm_weight", spec(D + 128, dtype=bf16)),
        ("norm_weight", spec(D, dtype=jnp.float16)),
    ):
        assert not mhc.is_supported(**{**good, name: bad}), (name, bad)
    # A token count off the 16-token grid, with every shape consistent.
    t40 = {
        "x": spec(40, D, dtype=bf16),
        "flat": spec(40, M * D, dtype=bf16),
        "post": spec(40, M, 1),
        "comb": spec(40, M, M),
        "pre": spec(40, M),
    }
    assert not mhc.is_supported(**{**good, **t40})
    info.chip_version = None
    assert not mhc.is_supported(**good)
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert not mhc.is_supported(**good)


@pytest.mark.tpu_test
@pytest.mark.skipif("jax.default_backend() != 'tpu'", reason="TPU7x mHC kernel")
@pytest.mark.parametrize("tokens", [96, 288, 2048])
def test_chained_layers_equal_separate_calls(tokens):
    """Each layer's T-wide gates feed the next call unchanged, in one program."""
    x, flat, post, comb, pre, weight, scale, base, norm = _inputs(tokens)
    consts = (weight, scale, base, norm)

    def chained(*state):
        outs = []
        for _ in range(3):
            state = _layer(*state, *consts)
            outs += list(state)
        return outs

    got = jax.jit(chained)(x, flat, post, comb, pre)
    state, want = (x, flat, post, comb, pre), []
    step = jax.jit(lambda *a: _layer(*a, *consts))
    for _ in range(3):
        state = step(*state)
        want += list(state)
    for g, w in zip(got, want, strict=True):
        assert _bitwise_equal(g, w)


@pytest.mark.tpu_test
@pytest.mark.skipif("jax.default_backend() != 'tpu'", reason="TPU7x mHC kernel")
@pytest.mark.parametrize("tokens", [96, 240, 288, 2048])
def test_matches_unfused_fallback_within_rounding(monkeypatch, tokens):
    """16-token (T=240) and 32-token mix groups against the fallback."""
    from vllm_torchtpu.models.deepseek_v41.adapter import shifted_mhc_op as op

    x, flat, post, comb, pre, weight, scale, base, norm = _inputs(tokens)
    consts = (1e-20, 1e-6, 1e-6, 2.0, 20, 1e-6)

    def layer(*args):
        return op._post_pre_rms_jax(*args, *consts)

    args = (x, flat, post, comb, weight, scale, base, pre, norm)
    got = jax.jit(layer)(*args)
    # The unfused post + delayed-pre path, which unsupported shapes take.
    # A new function, so jit traces again instead of reusing the fused trace.
    monkeypatch.setattr(mhc, "is_supported", lambda *inputs: False)
    ref = jax.jit(lambda *a: layer(*a))(*args)
    # The two paths sum in another order, so they differ: the fallback ran.
    assert not all(_bitwise_equal(r, g) for r, g in zip(ref, got, strict=True))
    # residual: one BF16 rounding step. gates: FP32 sums over M*D columns in
    # another order, which the Sinkhorn iterations amplify. value is rounded to
    # BF16 before the RMSNorm, so near zero its error is absolute: about one
    # BF16 step at unit scale.
    gate = (1e-3, 1e-5)
    tolerances = ((2.0**-7, 1e-6), gate, gate, (2.0**-6, 2.0**-6), gate)
    for r, g, (rtol, atol) in zip(ref, got, tolerances, strict=True):
        r, g = np.asarray(r, np.float32), np.asarray(g, np.float32)
        bound = np.maximum(np.abs(r), np.abs(g)) * rtol + atol
        assert np.all(np.abs(r - g) <= bound)
