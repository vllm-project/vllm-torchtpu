# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Oracle of ``kernels/compressor.py``: the decode compressor and its key norm."""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.megakernel.deepseek_v41.kernels.common import (
    dot_f32,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.compressor import (
    BF16,
    DIM,
    F32,
    FP8,
    FP8_MAX,
    I32,
    INDEX_DIM,
    KEY_FIELD_ROWS,
    KEY_FIELDS,
    LANES,
    MIN_AMAX,
    RING_ROWS,
    CompressorSpec,
    encode_record,
    pow2_exponent,
    pow2_scale,
    rope_coefficients,
    rotate_tail,
)


def reference_key_norm(x, weight, eps):
    """Plain JAX of the stock index-key norm (vLLM's RMSNorm over 128 lanes
    as TorchTPU compiles it; in a kernel: ``xla_forms.native_rms_norm``): the
    squares summed in XLA's lane order (lane ``j < 8`` adds lanes ``j, j + 8,
    .., j + 120``, then the eight partial sums halve), the normalized value
    rounded to BF16 (forced: XLA's excess precision drops the round trip),
    times the BF16 weight, rounded again."""
    values = x.astype(F32)
    w = (values * values).reshape(x.shape[0], LANES // 8, 8)
    acc = w[:, 0]
    for i in range(1, LANES // 8):
        acc = acc + w[:, i]
    for h in (4, 2, 1):
        acc = acc[:, :h] + acc[:, h : 2 * h]
    values = values * lax.rsqrt(acc * jnp.float32(1.0 / LANES) + eps)
    rounded = lax.reduce_precision(values, exponent_bits=8, mantissa_bits=7)
    return (rounded * weight.astype(F32)).astype(BF16)


def reference_previous(states, kv_score, positions, requests, ring_base):
    """Ratio-2 predecessor rows in plain JAX (``states`` [records, 1024])."""
    rows = kv_score.shape[0]
    prior = jnp.concatenate((kv_score[:1], kv_score[:-1]))
    row = jnp.arange(rows)
    has_prev = (
        (row > 0)
        & (jnp.roll(requests, 1) == requests)
        & (jnp.roll(positions, 1) == positions - 1)
    )
    record = ring_base[jnp.maximum(requests, 0)] + (positions - 1) % RING_ROWS
    stored = states[record]
    return has_prev, jnp.where(has_prev[:, None], prior, stored)


def _key_words(quantized):
    """E4M3 ``[128, lanes]`` -> int32 ``[32, lanes]`` page words (XLA)."""
    bits = lax.bitcast_convert_type(quantized, jnp.uint8).astype(jnp.uint32)
    bits = bits.reshape(32, 4, -1)
    words = bits[:, 0] | (bits[:, 1] << 8) | (bits[:, 2] << 16) | (bits[:, 3] << 24)
    return lax.bitcast_convert_type(words, I32)


def reference(
    spec: CompressorSpec,
    x,
    weight,
    norms,
    wk,
    rope,
    positions,
    requests,
    states=None,
    ring_base=None,
    *,
    key_exponent=None,
    key_norm=None,
):
    """The phase in plain JAX (one layer): ``weight`` [hidden, width], ``norms``
    [16, 512], ``wk`` [512, 128], ``positions`` / ``requests`` [rows],
    ``states`` FP32 [records, 1024]. ``key_exponent(amax / 448)`` defaults to
    :func:`pow2_exponent` with the XLA correction; ``key_norm(x, weight, eps)``
    to :func:`reference_key_norm`."""
    product = dot_f32(jnp.asarray(x, BF16), jnp.asarray(weight, BF16))
    valid = ((requests >= 0) & ((positions + 1) % spec.ratio == 0))[:, None]
    outputs = {}
    if spec.ratio == 2:
        _, previous = reference_previous(
            states, product, positions, requests, ring_base
        )
        score_prev, score_cur = previous[:, DIM:], product[:, DIM:]
        peak = jnp.maximum(score_prev, score_cur)
        e_prev, e_cur = jnp.exp(score_prev - peak), jnp.exp(score_cur - peak)
        total = e_prev + e_cur
        values = previous[:, :DIM] * (e_prev / total) + product[:, :DIM] * (
            e_cur / total
        )
        outputs["ring"] = product
    else:
        values = product
    norms = jnp.asarray(norms, BF16)
    inv_rms = lax.rsqrt(jnp.mean(values * values, axis=-1, keepdims=True) + spec.eps)
    latent = (values * inv_rms * norms[0:1].astype(F32)).astype(BF16)
    latent = jnp.where(valid, latent, 0)
    cos, sin = rope_coefficients(jnp.asarray(rope, F32))
    tail = rotate_tail(latent[:, -LANES:].astype(F32), cos, sin).astype(BF16)
    tail = jnp.where(valid, tail, 0)
    rotated = jnp.concatenate((latent[:, :-LANES], tail), axis=-1).astype(F32)
    outputs["words"], outputs["scales"] = encode_record(rotated)
    k_pre = dot_f32(latent, jnp.asarray(wk, BF16)).astype(BF16)
    key = (key_norm or reference_key_norm)(
        k_pre, norms[1:2, :INDEX_DIM], spec.eps
    ).astype(F32)
    key = rotate_tail(key, cos, sin).astype(BF16).astype(F32)
    amax = jnp.maximum(jnp.max(jnp.abs(key), axis=-1), MIN_AMAX)
    exponent = (key_exponent or (lambda v: pow2_exponent(v, xla_quirk=True)))(
        amax / FP8_MAX
    )
    scale = pow2_scale(exponent)
    quantized = (key / scale[:, None]).astype(FP8)
    fields = jnp.concatenate(
        (_key_words(quantized.T), lax.bitcast_convert_type(scale, I32)[None, :]), axis=0
    )
    keys = jnp.zeros((KEY_FIELD_ROWS, spec.key_lanes), I32)
    outputs["keys"] = keys.at[:KEY_FIELDS, : spec.rows].set(fields)
    return outputs
