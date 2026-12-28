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
"""Gated-attention prologue in one VMEM-resident Pallas pass for decode steps.

From the fused projection ``qkv = [q_0 | g_0 | ... | q_{H-1} | g_{H-1} | k | v]``
(``[T, H*2D + 2*Hkv*D]`` bf16, Qwen3-Next / Qwen3.5 gated attention) it
returns ``q`` ``[T, H*D]`` and ``k`` ``[T, Hkv*D]`` after the per-head RMSNorm
(``bf16(x * rsqrt(mean(x**2) + eps) * w)`` with ``w`` the float32 multiplier,
the ``tpu`` IR provider's rounding points) and NeoX RoPE on the first
``rotary_dim`` channels (in float32 from the bf16 ``[cos | sin]`` rows, as
``ApplyRotaryEmb`` with ``enable_fp32_compute``), and the gate ``[T, H*D]``.

XLA runs this as about ten small fusions per layer (the head split, two norm
reductions, the rotation pieces, the concatenation with the pass-through
channels), each a fixed cost several times its data at 16-64 rows.
"""

import functools

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp

_LANES = 128
_MIN_ROWS = 16
# Every operand stays whole in VMEM: qkv in, q, k and gate out (about twice
# qkv), the rope rows. Caps the rows and the qkv elements (4 MiB of bf16).
MAX_ROWS = 256
MAX_QKV_ELEMENTS = 2 * 1024 * 1024


def _rms_norm(x: jax.Array, w: jax.Array, eps: float) -> jax.Array:
    xf = x.astype(jnp.float32)
    var = jnp.mean(jnp.square(xf), axis=-1, keepdims=True)
    return (xf * jax.lax.rsqrt(var + eps) * w).astype(x.dtype)


def _rotate(x: jax.Array, cos_sin: jax.Array, rotary_dim: int):
    half = rotary_dim // 2
    cos, sin = cos_sin[:, :half], cos_sin[:, half:]
    x1 = x[..., :half].astype(jnp.float32)
    x2 = x[..., half:rotary_dim].astype(jnp.float32)
    c = cos.astype(jnp.float32)[:, None, :]
    s = sin.astype(jnp.float32)[:, None, :]
    rot = jnp.concatenate((x1 * c - x2 * s, x2 * c + x1 * s), axis=-1)
    return jnp.concatenate((rot.astype(x.dtype), x[..., rotary_dim:]), axis=-1)


def reference(
    qkv, q_w, k_w, cos_sin, *, num_heads, num_kv_heads, head_dim, rotary_dim, eps
):
    """The XLA path, as the unfused layer computes it."""
    t = qkv.shape[0]
    d = head_dim
    q_gate = qkv[:, : 2 * num_heads * d].reshape(t, num_heads, 2 * d)
    q, gate = q_gate[..., :d], q_gate[..., d:]
    kv_off = 2 * num_heads * d
    k = qkv[:, kv_off : kv_off + num_kv_heads * d].reshape(t, num_kv_heads, d)
    q = _rotate(_rms_norm(q, q_w, eps), cos_sin, rotary_dim)
    k = _rotate(_rms_norm(k, k_w, eps), cos_sin, rotary_dim)
    return q.reshape(t, -1), k.reshape(t, -1), gate.reshape(t, -1)


def supports_heads(head_dim: int, rotary_dim: int) -> bool:
    """Whether the Pallas call takes heads of this size and rotary width."""
    return head_dim % _LANES == 0 and 0 < rotary_dim <= _LANES and rotary_dim % 4 == 0


def supports(
    rows: int, width: int, head_dim: int, rotary_dim: int, max_rows: int
) -> bool:
    """Whether a ``[rows, width]`` qkv step takes the Pallas call."""
    return (
        _MIN_ROWS <= rows <= min(max_rows, MAX_ROWS)
        and rows % _MIN_ROWS == 0
        and rows * width <= MAX_QKV_ELEMENTS
        and supports_heads(head_dim, rotary_dim)
    )


def _kernel(
    qkv_ref,
    qw_ref,
    kw_ref,
    cs_ref,
    q_ref,
    k_ref,
    g_ref,
    *,
    num_heads,
    num_kv_heads,
    head_dim,
    rotary_dim,
    eps,
):
    d = head_dim
    half = rotary_dim // 2
    # Multipliers of y, roll(y, -half) and roll(y, half) over a head's first
    # 128 channels: x1 * cos - x2 * sin on [0, half), x2 * cos + x1 * sin on
    # [half, rotary_dim), the pass-through channels times 1. ``cs_ref`` holds
    # [cos | sin | 0] per row.
    cs = cs_ref[...].astype(jnp.float32)
    lane = jax.lax.broadcasted_iota(jnp.int32, cs.shape, 1)
    lo, rot = lane < half, lane < rotary_dim
    c = jnp.where(lo, cs, jnp.where(rot, pltpu.roll(cs, half, 1), 1.0))
    s_lo = jnp.where(lo, -pltpu.roll(cs, _LANES - half, 1), 0.0)
    s_hi = jnp.where(rot & ~lo, cs, 0.0)

    def head(src_off, w_ref, dst_ref, dst_off):
        x = qkv_ref[:, pl.ds(src_off, d)].astype(jnp.float32)
        var = jnp.sum(x * x, axis=1, keepdims=True) / d
        y = (x * jax.lax.rsqrt(var + eps) * w_ref[...]).astype(dst_ref.dtype)
        y0 = y[:, :_LANES].astype(jnp.float32)
        r = (
            y0 * c
            + pltpu.roll(y0, _LANES - half, 1) * s_lo
            + pltpu.roll(y0, half, 1) * s_hi
        )
        dst_ref[:, pl.ds(dst_off, _LANES)] = r.astype(dst_ref.dtype)
        if d > _LANES:
            dst_ref[:, pl.ds(dst_off + _LANES, d - _LANES)] = y[:, _LANES:]

    for h in range(num_heads):
        head(2 * h * d, qw_ref, q_ref, h * d)
        g_ref[:, pl.ds(h * d, d)] = qkv_ref[:, pl.ds(2 * h * d + d, d)]
    kv_off = 2 * num_heads * d
    for h in range(num_kv_heads):
        head(kv_off + h * d, kw_ref, k_ref, h * d)


def qk_norm_rope(
    qkv: jax.Array,
    q_w: jax.Array,
    k_w: jax.Array,
    cos_sin: jax.Array,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    max_rows: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``(q [T, H*D], k [T, Hkv*D], gate [T, H*D])``; steps of at most
    ``max_rows`` rows that ``supports`` takes run as one Pallas call, others as
    ``reference``. ``q_w``/``k_w`` are the float32 norm multipliers ``[D]``,
    ``cos_sin`` the ``[T, rotary_dim]`` rows ``[cos | sin]``."""
    rows, width = qkv.shape
    kw = dict(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        eps=float(eps),
    )
    if not supports(rows, width, head_dim, rotary_dim, max_rows):
        return reference(qkv, q_w, k_w, cos_sin, **kw)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    out_width = num_heads * head_dim
    return tuple(
        pl.pallas_call(
            functools.partial(_kernel, **kw),
            out_shape=[
                jax.ShapeDtypeStruct((rows, out_width), qkv.dtype),
                jax.ShapeDtypeStruct((rows, num_kv_heads * head_dim), qkv.dtype),
                jax.ShapeDtypeStruct((rows, out_width), qkv.dtype),
            ],
            in_specs=[vmem] * 4,
            out_specs=[vmem] * 3,
            name="qk_norm_rope",
            # The operands are XLA's VMEM buffers; the scoped limit covers
            # the per-head intermediates (about 1.5x qkv's bytes on tpu7x at
            # 16-256 rows). Mosaic's default reserves 32 MiB for the whole
            # call, which keeps XLA from prefetching the next weights across
            # it (the MoE router's, measured).
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=max(1 << 20, 4 * qkv.size * qkv.dtype.itemsize)
            ),
            interpret=interpret,
        )(
            qkv,
            q_w.reshape(1, head_dim).astype(jnp.float32),
            k_w.reshape(1, head_dim).astype(jnp.float32),
            jnp.pad(cos_sin, ((0, 0), (0, _LANES - rotary_dim))),
        )
    )
