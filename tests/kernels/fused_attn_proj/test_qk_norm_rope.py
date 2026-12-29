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
"""qk_norm_rope in interpret mode against the unfused math it replaces.

The reference is vLLM's Qwen3NextAttention._project_qkv_gate as
vllm-torchtpu runs it: GemmaRMSNorm through the tpu rms_norm (f32, weight
1 + w, rounded to bf16), then NeoX RoPE of the rotary dims in f32 from bf16
cos/sin rows, rounded to bf16 (rotary_embedding._rotary_forward_fp32).
"""

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fused_attn_proj.gqa import qk_norm_rope

EPS = 1e-6
THETA = 1e7


@pytest.fixture(autouse=True)
def _tpu7x_info():
    if jax.default_backend() != "cpu":
        yield
        return
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    with mock.patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=info):
        yield


def _inputs(num_tokens, hq, hkv, d, rot, cos_sin_dtype=jnp.bfloat16):
    rng = np.random.default_rng(num_tokens * 131 + hq)
    cols = (2 * hq + 2 * hkv) * d
    # Per-column scales, so a head read from the wrong columns is caught.
    scale = rng.uniform(0.3, 3.0, size=(1, cols))
    qkv = jnp.asarray(rng.standard_normal((num_tokens, cols)) * scale, jnp.bfloat16)
    weights = [
        jnp.asarray(rng.standard_normal(d) * 0.3, jnp.bfloat16) for _ in range(2)
    ]
    pos = rng.integers(0, 262_144, size=num_tokens)
    inv_freq = 1.0 / THETA ** (np.arange(0, rot, 2) / rot)
    angles = pos[:, None] * inv_freq[None]
    cos_sin = jnp.asarray(
        np.concatenate([np.cos(angles), np.sin(angles)], -1), cos_sin_dtype
    )
    return qkv, weights, cos_sin


def _reference(qkv, q_w, k_w, cos_sin, hq, hkv, d):
    num_tokens = qkv.shape[0]
    n = cos_sin.shape[-1] // 2
    q_gate = qkv[:, : 2 * hq * d].reshape(num_tokens, hq, 2 * d)
    q, gate = q_gate[..., :d], q_gate[..., d:]
    k = qkv[:, 2 * hq * d : (2 * hq + hkv) * d].reshape(num_tokens, hkv, d)

    def rms(x, w):
        x32 = x.astype(jnp.float32)
        inv = jax.lax.rsqrt(jnp.mean(x32 * x32, -1, keepdims=True) + EPS)
        return (x32 * inv * (w.astype(jnp.float32) + 1.0)).astype(jnp.bfloat16)

    def rope(x):
        c = cos_sin[:, None, :n].astype(jnp.float32)
        s = cos_sin[:, None, n:].astype(jnp.float32)
        x1 = x[..., :n].astype(jnp.float32)
        x2 = x[..., n : 2 * n].astype(jnp.float32)
        o1 = (x1 * c - x2 * s).astype(x.dtype)
        o2 = (x2 * c + x1 * s).astype(x.dtype)
        return jnp.concatenate([o1, o2, x[..., 2 * n :]], -1)

    return (
        rope(rms(q, q_w)),
        rope(rms(k, k_w)).reshape(num_tokens, hkv * d),
        gate.reshape(num_tokens, hq * d),
    )


@pytest.mark.parametrize(
    "num_tokens",
    [
        1,
        8,
        64,  # decode bucket
        128,
        300,  # a last tile past T
        2048,  # mixed bucket, several tiles
    ],
)
@pytest.mark.parametrize("hq", [2, 4, 8])
@pytest.mark.parametrize("rot", [64, 128])
# f32 rows: the in-graph RoPE spec may evaluate cos/sin in its cache dtype.
@pytest.mark.parametrize("cos_sin_dtype", [jnp.bfloat16, jnp.float32])
def test_matches_unfused_math(num_tokens, hq, rot, cos_sin_dtype):
    hkv, d = 1, 256
    qkv, (q_w, k_w), cos_sin = _inputs(num_tokens, hq, hkv, d, rot, cos_sin_dtype)
    mult = [(w.astype(jnp.float32) + 1.0).reshape(1, d) for w in (q_w, k_w)]
    got = qk_norm_rope.qk_norm_rope(
        qkv,
        *mult,
        cos_sin,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=d,
        gate=True,
        eps=EPS,
        interpret=True,
    )
    # XLA:CPU sums a long array's rows in another order (2048 rows: 1202 of
    # 4096 row norms differ by an ulp), so the reference runs per 256 rows.
    ref = jax.jit(_reference, static_argnums=(4, 5, 6))
    chunks = [
        ref(qkv[i : i + 256], q_w, k_w, cos_sin[i : i + 256], hq, hkv, d)
        for i in range(0, num_tokens, 256)
    ]
    want = [jnp.concatenate(parts) for parts in zip(*chunks, strict=True)]
    # With f32 rows the products round, so a multiply-add the interpreted
    # kernel contracts can land one bf16 ulp off (a few elements on XLA:CPU).
    for name, g, w in zip(("q", "k", "gate"), got, want, strict=True):
        assert g.shape == w.shape and g.dtype == w.dtype, name
        if cos_sin_dtype == jnp.bfloat16:
            np.testing.assert_array_equal(
                np.asarray(g.astype(jnp.float32)),
                np.asarray(w.astype(jnp.float32)),
                err_msg=name,
            )
        else:
            # FMA rounding in f32 cos/sin can differ by ~1e-8 when x1*c - x2*s
            # cancels near zero (e.g. -7.60e-7 vs -7.75e-7).
            np.testing.assert_allclose(
                np.asarray(g.astype(jnp.float32)),
                np.asarray(w.astype(jnp.float32)),
                rtol=2.0**-7,
                atol=1e-6,
                err_msg=name,
            )


@pytest.mark.parametrize(
    "hq, d, rot, ok",
    [
        (2, 256, 64, True),
        (4, 256, 64, True),
        (8, 256, 64, True),
        (2, 128, 128, True),
        (1, 256, 64, False),  # q heads come in pairs
        (3, 256, 64, False),  # q heads come in pairs
        (10, 256, 64, False),  # above MAX_Q_HEADS=8
        (2, 192, 64, False),  # head_dim not a multiple of the lanes
        (2, 256, 48, False),  # angle pairs not a power of two
        (2, 256, 256, False),  # rotary dims beyond one vreg of lanes
    ],
)
def test_supports(hq, d, rot, ok):
    assert qk_norm_rope.supports(hq, d, rot, num_lanes=128) is ok


def test_rejects_columns_of_another_layout():
    qkv, (q_w, k_w), cos_sin = _inputs(8, 2, 1, 256, 64)
    mult = [(w.astype(jnp.float32) + 1.0).reshape(1, 256) for w in (q_w, k_w)]
    with pytest.raises(ValueError, match="see supports"):
        qk_norm_rope.qk_norm_rope(
            qkv[:, :-256],
            *mult,
            cos_sin,
            num_q_heads=2,
            num_kv_heads=1,
            head_dim=256,
            gate=True,
            interpret=True,
        )


@pytest.mark.parametrize("hq", [2, 4, 8])
@pytest.mark.parametrize("num_tokens", [64, 300])
@pytest.mark.parametrize("scales", [(1.0, 1.0), (0.37, 2.5)])
def test_quantized_kv_matches_the_backend_quantize(hq, num_tokens, scales):
    """With kv_dtype, k and v come out as the attention backend quantizes the
    unfused k and v (layers/core/quantization.static_per_tensor_quantize_tensor)."""
    hkv, d = 1, 256
    qkv, (q_w, k_w), cos_sin = _inputs(num_tokens, hq, hkv, d, 64)
    # Spread k and v past the fp8 range so the clamp is exercised.
    qkv = qkv * jnp.asarray(64.0, jnp.bfloat16)
    mult = [(w.astype(jnp.float32) + 1.0).reshape(1, d) for w in (q_w, k_w)]
    q, k8, v8, gate = qk_norm_rope.qk_norm_rope(
        qkv,
        *mult,
        cos_sin,
        jnp.asarray(scales, jnp.float32),
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=d,
        gate=True,
        eps=EPS,
        kv_dtype="float8_e4m3fn",
        interpret=True,
    )
    q_ref, k_ref, gate_ref = jax.jit(_reference, static_argnums=(4, 5, 6))(
        qkv, q_w, k_w, cos_sin, hq, hkv, d
    )
    v = qkv[:, (2 * hq + hkv) * d :]

    def quantize(x, scale):
        x = jnp.clip(x.astype(jnp.float32) / jnp.float32(scale), -448.0, 448.0)
        return x.astype(jnp.float8_e4m3fn)

    for name, got, want in (
        ("q", q, q_ref),
        ("k", k8, quantize(k_ref, scales[0])),
        ("v", v8, quantize(v, scales[1])),
        ("gate", gate, gate_ref),
    ):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        np.testing.assert_array_equal(
            np.asarray(got.astype(jnp.float32)),
            np.asarray(want.astype(jnp.float32)),
            err_msg=name,
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize("hq", [2, 4, 6, 8])
@pytest.mark.parametrize("hkv", [1, 2])
@pytest.mark.parametrize("kv_dtype", [None, "float8_e4m3fn"])
def test_qk_norm_rope_tpu_matches_reference(hq, hkv, kv_dtype):
    """Compile and run qk_norm_rope on TPU (interpret=False) across Hq/Hkv."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    num_tokens, d, rot = 300, 256, 64
    scales = (0.37, 2.5)
    qkv, (q_w, k_w), cos_sin = _inputs(num_tokens, hq, hkv, d, rot)
    if kv_dtype is not None:
        qkv = qkv * jnp.asarray(64.0, jnp.bfloat16)
    mult = [(w.astype(jnp.float32) + 1.0).reshape(1, d) for w in (q_w, k_w)]
    kv_scales = jnp.asarray(scales, jnp.float32) if kv_dtype is not None else None

    got = jax.jit(
        lambda x, qw, kw, cs, s: qk_norm_rope.qk_norm_rope(
            x,
            qw,
            kw,
            cs,
            s,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=d,
            gate=True,
            eps=EPS,
            kv_dtype=kv_dtype,
            interpret=False,
        )
    )(qkv, *mult, cos_sin, kv_scales)

    q_ref, k_ref, gate_ref = jax.jit(_reference, static_argnums=(4, 5, 6))(
        qkv, q_w, k_w, cos_sin, hq, hkv, d
    )
    if kv_dtype is None:
        expected = (("q", q_ref), ("k", k_ref), ("gate", gate_ref))
    else:

        def quantize(x, scale):
            x = jnp.clip(x.astype(jnp.float32) / jnp.float32(scale), -448.0, 448.0)
            return x.astype(jnp.float8_e4m3fn)

        v = qkv[:, (2 * hq + hkv) * d :]
        expected = (
            ("q", q_ref),
            ("k", quantize(k_ref, scales[0])),
            ("v", quantize(v, scales[1])),
            ("gate", gate_ref),
        )

    for g, (name, want) in zip(got, expected, strict=True):
        assert g.shape == want.shape and g.dtype == want.dtype, name
        np.testing.assert_array_equal(
            np.asarray(g.astype(jnp.float32)),
            np.asarray(want.astype(jnp.float32)),
            err_msg=name,
        )
