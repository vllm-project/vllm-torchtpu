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


def _bf16_bits(x: jax.Array) -> np.ndarray:
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))


def _bf16_ulp_diff(a: jax.Array, b: jax.Array) -> np.ndarray:
    def _to_ordered_int(x: jax.Array) -> np.ndarray:
        bits = _bf16_bits(x).astype(np.int32)
        return np.where(bits < 0x8000, bits, 0x8000 - bits)

    return np.abs(_to_ordered_int(a) - _to_ordered_int(b))


def _assert_bf16_close_ulp(
    got: jax.Array,
    want: jax.Array,
    *,
    head_dim: int,
    rotary_dim: int = 0,
    allow_rot_pair_ulp: bool = False,
    allow_f32_cancel: bool = False,
    err_msg: str = "",
) -> None:
    """Assert bf16 outputs match within tight per-element ULP bounds.

    Unrotated dims (``[rotary_dim:]``) must be within <= 1 ULP. Rotated dims
    allow <= 2 ULP; with ``allow_rot_pair_ulp=True`` (CPU ``interpret=True``
    only), they also allow ``<= 2^-6 * hypot(o1, o2)``. On XLA:CPU, AVX-512
    lowers 16-wide ``rsqrt`` via 14-bit ``vrsqrt14ps`` vs 12-bit ``vrsqrtps``
    at narrower widths (and AVX2 uses 12-bit ``vrsqrtps`` everywhere), and
    YNNPACK fuses ``reduce``+``rsqrt`` above 4096 elements. A 1-f32-ULP
    ``inv_rms`` shift can flip a bf16 midpoint before RoPE by 1 bf16 ULP, which
    under near-zero cancellation appears as many output ULPs while staying
    bounded by the rotation-invariant pair norm ``hypot(o1, o2)``.
    """
    got_f32 = np.asarray(got.astype(jnp.float32))
    want_f32 = np.asarray(want.astype(jnp.float32))
    assert np.all(np.isfinite(got_f32)) and np.all(np.isfinite(want_f32)), err_msg
    ulp = _bf16_ulp_diff(got, want)
    diff_frac = float(np.mean(ulp > 0))
    assert diff_frac <= 1e-3, f"{err_msg}: diff_frac={diff_frac:.6f} > 1e-3"
    got_2d = got_f32.reshape(-1, head_dim)
    want_2d = want_f32.reshape(-1, head_dim)
    ulp_2d = ulp.reshape(-1, head_dim)
    abs_2d = np.abs(got_2d - want_2d)
    ok = ulp_2d <= 1
    if rotary_dim > 0:
        n = rotary_dim // 2
        ok_rot = ulp_2d[:, :rotary_dim] <= 2
        if allow_rot_pair_ulp:
            pair_norm = np.hypot(want_2d[:, :n], want_2d[:, n:rotary_dim])
            pair_norm_full = np.concatenate([pair_norm, pair_norm], axis=-1)
            ok_rot = ok_rot | (abs_2d[:, :rotary_dim] <= (2.0**-6) * pair_norm_full)
        if allow_f32_cancel:
            ok_rot = ok_rot | (abs_2d[:, :rotary_dim] <= 2.0**-24)
        ok[:, :rotary_dim] = ok_rot
    assert np.all(ok), (
        f"{err_msg}: max_ulp={int(ulp.max())}, "
        f"max_abs={float(abs_2d.max()):.3e}, diff_frac={diff_frac:.6f}"
    )


def _rms_rope_2d(x, w, cos_sin):
    n = cos_sin.shape[-1] // 2
    x32 = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(x32 * x32, -1, keepdims=True) + EPS)
    normed = (x32 * inv * (w.astype(jnp.float32) + 1.0)).astype(jnp.bfloat16)
    c = cos_sin[:, :n].astype(jnp.float32)
    s = cos_sin[:, n:].astype(jnp.float32)
    x1 = normed[:, :n].astype(jnp.float32)
    x2 = normed[:, n : 2 * n].astype(jnp.float32)
    o1 = (x1 * c - x2 * s).astype(normed.dtype)
    o2 = (x2 * c + x1 * s).astype(normed.dtype)
    return jnp.concatenate([o1, o2, normed[:, 2 * n :]], -1)


def _reference_cpu(qkv, q_w, k_w, cos_sin, hq, hkv, d):
    """Per-head 2D chunked reference for CPU ``interpret=True`` tests only.

    On XLA:CPU, AVX-512 lowers 16-wide ``rsqrt`` (``vrsqrt14ps``, 14-bit LUT)
    differently from narrower ``<=8``-wide ``rsqrt`` (``vrsqrtps``, 12-bit LUT,
    used everywhere on AVX2), and YNNPACK fuses ``reduce``+``rsqrt`` past 4096
    elements. Running 2D ``(chunk, d)`` slices (<= 256 rows) aligns the CPU
    reference's ``rms_norm`` shape with the kernel's per-head tiles.
    """
    num_tokens = qkv.shape[0]
    fn = jax.jit(_rms_rope_2d)
    q_parts, k_parts, gate_parts = [], [], []
    for i in range(0, num_tokens, 256):
        qkv_c = qkv[i : i + 256]
        cs_c = cos_sin[i : i + 256]
        t_c = qkv_c.shape[0]
        q_gate = qkv_c[:, : 2 * hq * d].reshape(t_c, hq, 2 * d)
        q_c, gate_c = q_gate[..., :d], q_gate[..., d:]
        k_c = qkv_c[:, 2 * hq * d : (2 * hq + hkv) * d].reshape(t_c, hkv, d)
        q_parts.append(jnp.stack([fn(q_c[:, h, :], q_w, cs_c) for h in range(hq)], 1))
        k_parts.append(
            jnp.concatenate([fn(k_c[:, h, :], k_w, cs_c) for h in range(hkv)], -1)
        )
        gate_parts.append(gate_c.reshape(t_c, hq * d))
    return (
        jnp.concatenate(q_parts),
        jnp.concatenate(k_parts),
        jnp.concatenate(gate_parts),
    )


def _check_unfused_math(num_tokens, hq, rot, cos_sin_dtype, *, interpret: bool):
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
        interpret=interpret,
    )
    if interpret:
        want = _reference_cpu(qkv, q_w, k_w, cos_sin, hq, hkv, d)
    else:
        want = jax.jit(_reference, static_argnums=(4, 5, 6))(
            qkv, q_w, k_w, cos_sin, hq, hkv, d
        )
    # Gate is a plain copy and must be bit-exact. On TPU with bf16 cos/sin the
    # 3D unfused reference matches bit-for-bit. On CPU interpret=True, XLA:CPU
    # AVX-512 vs AVX2 rsqrt/YNN differences can shift inv_rms by 1 f32 ULP;
    # with f32 cos/sin, FMA contraction can also shift near-zero cancellations.
    allow_f32_cancel = cos_sin_dtype == jnp.float32
    for name, g, w in zip(("q", "k", "gate"), got, want, strict=True):
        assert g.shape == w.shape and g.dtype == w.dtype, name
        if name == "gate" or not interpret and cos_sin_dtype == jnp.bfloat16:
            np.testing.assert_array_equal(_bf16_bits(g), _bf16_bits(w), err_msg=name)
        else:
            _assert_bf16_close_ulp(
                g,
                w,
                head_dim=d,
                rotary_dim=rot,
                allow_rot_pair_ulp=interpret,
                allow_f32_cancel=allow_f32_cancel,
                err_msg=name,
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
    _check_unfused_math(num_tokens, hq, rot, cos_sin_dtype, interpret=True)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens",
    [1, 8, 64, 128, 300, 2048],
)
@pytest.mark.parametrize("hq", [2, 4, 8])
@pytest.mark.parametrize("rot", [64, 128])
@pytest.mark.parametrize("cos_sin_dtype", [jnp.bfloat16, jnp.float32])
def test_tpu_matches_unfused_math(num_tokens, hq, rot, cos_sin_dtype):
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    _check_unfused_math(num_tokens, hq, rot, cos_sin_dtype, interpret=False)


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


def test_assert_bf16_close_ulp_bounds():
    base = jnp.zeros((8, 1, 256), dtype=jnp.bfloat16)
    want = base.at[0, 0, 16].set(jnp.bfloat16(-0.0213623046875))
    want = want.at[0, 0, 48].set(jnp.bfloat16(-0.345703125))
    # 7 output ULPs on near-zero cancellation, well within 2^-6 * pair_norm.
    got_cancel = want.at[0, 0, 16].set(jnp.bfloat16(-0.0205078125))
    _assert_bf16_close_ulp(
        got_cancel, want, head_dim=256, rotary_dim=64, allow_rot_pair_ulp=True
    )
    with pytest.raises(AssertionError, match="max_ulp=7"):
        _assert_bf16_close_ulp(
            got_cancel, want, head_dim=256, rotary_dim=64, allow_rot_pair_ulp=False
        )
    # Real rotated-dim error above 2^-6 * pair_norm still fails.
    got_bad_rot = want.at[0, 0, 16].set(jnp.bfloat16(-0.05))
    with pytest.raises(AssertionError):
        _assert_bf16_close_ulp(
            got_bad_rot, want, head_dim=256, rotary_dim=64, allow_rot_pair_ulp=True
        )
    # Unrotated dims stay capped at <= 1 ULP even with allow_rot_pair_ulp=True.
    want_unrot = base.at[0, 0, 128].set(jnp.bfloat16(1.0))
    got_unrot_2ulp = base.at[0, 0, 128].set(jnp.bfloat16(1.015625))
    with pytest.raises(AssertionError, match="max_ulp=2"):
        _assert_bf16_close_ulp(
            got_unrot_2ulp,
            want_unrot,
            head_dim=256,
            rotary_dim=64,
            allow_rot_pair_ulp=True,
        )


def _check_quantized_kv_matches(hq, num_tokens, scales, *, interpret: bool):
    hkv, d, rot = 1, 256, 64
    qkv, (q_w, k_w), cos_sin = _inputs(num_tokens, hq, hkv, d, rot)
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
        interpret=interpret,
    )
    if interpret:
        q_ref, k_ref, gate_ref = _reference_cpu(qkv, q_w, k_w, cos_sin, hq, hkv, d)
    else:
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
        if name == "q" and interpret:
            _assert_bf16_close_ulp(
                got,
                want,
                head_dim=d,
                rotary_dim=rot,
                allow_rot_pair_ulp=True,
                err_msg=name,
            )
        elif got.dtype == jnp.bfloat16:
            np.testing.assert_array_equal(
                _bf16_bits(got), _bf16_bits(want), err_msg=name
            )
        else:
            np.testing.assert_array_equal(
                np.asarray(got.astype(jnp.float32)),
                np.asarray(want.astype(jnp.float32)),
                err_msg=name,
            )


@pytest.mark.parametrize("hq", [2, 4, 8])
@pytest.mark.parametrize("num_tokens", [64, 300])
@pytest.mark.parametrize("scales", [(1.0, 1.0), (0.37, 2.5)])
def test_quantized_kv_matches_the_backend_quantize(hq, num_tokens, scales):
    """With kv_dtype, k and v come out as the attention backend quantizes the
    unfused k and v (layers/core/quantization.static_per_tensor_quantize_tensor)."""
    _check_quantized_kv_matches(hq, num_tokens, scales, interpret=True)


@pytest.mark.tpu_test
@pytest.mark.parametrize("hq", [2, 4, 8])
@pytest.mark.parametrize("num_tokens", [64, 300])
@pytest.mark.parametrize("scales", [(1.0, 1.0), (0.37, 2.5)])
def test_tpu_quantized_kv_matches_the_backend_quantize(hq, num_tokens, scales):
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    _check_quantized_kv_matches(hq, num_tokens, scales, interpret=False)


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
