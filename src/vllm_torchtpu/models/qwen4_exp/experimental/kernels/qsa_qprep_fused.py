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
"""Fused QSA prefill query prep (VLLM_TPU_QSA_PREFILL_QPREP_FUSED, default off),
and the indexer's query prep (``fused_index_qprep``, VLLM_TPU_QSA_PREFILL_IQPREP_FUSED).

Computes the prefill walk query
``main_rope(gemma_norm(qgate[..., :D], nq, eps), positions, trig, rotary_dim)``
and the gate ``qgate[..., D:]`` in one Pallas pass over ``qgate`` (read once,
q and gate written once, both row-major).

Math (same elementwise sequence as ``qsa.gemma_norm`` + ``qsa.main_rope``,
with ``rounding.bf16``'s integer RNE, kept in f32):
  x = q part as f32; y = bf16((x * rsqrt(mean(x * x) + eps)) * (1 + w));
  lanes d < h (h = rotary_dim / 2):   bf16(y[d] * c[d] - y[d + h] * s[d])
  lanes h <= d < 2h:                  bf16(y[d] * c[d - h] + y[d - h] * s[d - h])
  lanes d >= 2h:                      y[d]
  gate = qgate[..., D:] (bytes copied).
The rope partner lanes come from one exact 0/1 permutation matmul on the bf16 y
(one nonzero product per output, f32 accumulation: exact).
"""

import collections
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

MIN_ROWS = 1024  # union walk prefill row floor; smaller steps keep XLA form
TOKEN_BLOCK = 128
VMEM_LIMIT = 48 << 20
_LANES = 128

_DECISIONS: dict = {}
_ENGAGED_ROWS: collections.Counter = collections.Counter()


def decide(
    rows: int,
    heads: int,
    head_dim: int,
    rotary_dim: int,
    token_block: int = TOKEN_BLOCK,
) -> str | None:
    """Return None when fused prefill q prep serves this step, else reason."""
    if rows < MIN_ROWS:
        return f"rows<{MIN_ROWS}"
    if rows % token_block != 0:
        return f"rows%{token_block}!=0"
    if heads % 8 != 0:
        return "heads%8!=0"
    if head_dim % _LANES != 0:
        return f"head_dim%{_LANES}!=0"
    if not 0 < rotary_dim <= _LANES:
        return f"rotary_not_in_1..{_LANES}"
    if rotary_dim % 2 != 0:
        return "rotary_odd"
    return None


def applies(
    rows: int,
    heads: int,
    head_dim: int,
    rotary_dim: int,
    token_block: int = TOKEN_BLOCK,
) -> bool:
    """Return True when fused prefill q prep serves this step."""
    reason = decide(rows, heads, head_dim, rotary_dim, token_block)
    _DECISIONS[(int(rows), int(heads), int(head_dim), int(rotary_dim))] = reason
    return reason is None


def _partner_matrix(rotary_dim: int) -> np.ndarray:
    """[128, 128] 0/1 permutation matrix for half-swapped RoPE partner lanes."""
    h = rotary_dim // 2
    p = np.zeros((_LANES, _LANES), np.float32)
    for d in range(h):
        p[d + h, d] = 1.0
        p[d, d + h] = 1.0
    return p


def _rne(x):
    """``rounding.bf16(x).astype(f32)`` bit for bit, kept in f32."""
    bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
    bits = (bits + jnp.uint32(0x7FFF) + ((bits >> 16) & 1)) & jnp.uint32(0xFFFF0000)
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


def _kernel(
    qg_ref,
    w_ref,
    c_ref,
    s_ref,
    p_ref,
    q_ref,
    g_ref,
    *,
    head_dim,
    rotary_dim,
    eps,
):
    x = qg_ref[:, :, :head_dim].astype(jnp.float32)
    mean = jnp.mean(x * x, axis=-1, keepdims=True)
    y = _rne(x * jax.lax.rsqrt(mean + eps) * w_ref[...])
    lo = y[:, :, :_LANES]
    tb, heads = lo.shape[0], lo.shape[1]
    partner = jnp.dot(
        lo.reshape(tb * heads, _LANES),
        p_ref[...],
        preferred_element_type=jnp.float32,
    ).reshape(tb, heads, _LANES)
    t1 = lo * c_ref[...]
    t2 = partner * s_ref[...]
    lane = jax.lax.broadcasted_iota(jnp.int32, lo.shape, 2)
    h = rotary_dim // 2
    roped = _rne(jnp.where(lane < h, t1 - t2, t1 + t2))
    q_ref[:, :, :_LANES] = jnp.where(lane < 2 * h, roped, lo).astype(q_ref.dtype)
    if head_dim > _LANES:
        q_ref[:, :, _LANES:] = y[:, :, _LANES:].astype(q_ref.dtype)
    g_ref[...] = qg_ref[:, :, head_dim:]


def rope_tables(positions, trig, rotary_dim):
    """Per-lane cos/sin tables ``[T, 1, 128]`` f32 from ``trig[positions]``."""
    rows = jax.lax.optimization_barrier(trig[positions])
    h = rotary_dim // 2
    cs = rows[:, :rotary_dim].reshape(len(positions), 2, h).astype(jnp.float32)
    pad = ((0, 0), (0, _LANES - rotary_dim))
    c = jnp.pad(jnp.concatenate([cs[:, 0], cs[:, 0]], -1), pad)[:, None, :]
    s = jnp.pad(jnp.concatenate([cs[:, 1], cs[:, 1]], -1), pad)[:, None, :]
    return c, s


def fused_qprep(
    qgate,
    nq,
    positions,
    trig,
    norm_eps,
    rotary_dim,
    *,
    token_block=TOKEN_BLOCK,
    interpret=False,
):
    """``qgate`` bf16 ``[T, heads, 2 * D]`` -> ``(q, gate)`` bf16 ``[T, heads, D]``."""
    rows, heads, width = qgate.shape
    head_dim = nq.shape[0]
    if width != 2 * head_dim or not applies(
        rows, heads, head_dim, rotary_dim, token_block
    ):
        raise ValueError(
            f"fused_qprep: unsupported shape {qgate.shape} / "
            f"head_dim {head_dim} / rotary_dim {rotary_dim}"
        )
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "QSA QPREP-FUSED ENGAGED: %d rows, %d heads, head dim %d, rotary %d "
        "(VLLM_TPU_QSA_PREFILL_QPREP_FUSED)",
        rows,
        heads,
        head_dim,
        int(rotary_dim),
    )
    _ENGAGED_ROWS[int(rows)] += 1
    w = (1 + nq.astype(jnp.float32)).reshape(1, 1, head_dim)
    c, s = rope_tables(positions, trig, rotary_dim)
    p = jnp.asarray(_partner_matrix(rotary_dim), jnp.float32)
    tb = int(token_block)

    def blk(i):
        return (i, 0, 0)

    out = jax.ShapeDtypeStruct((rows, heads, head_dim), qgate.dtype)
    return pl.pallas_call(
        functools.partial(
            _kernel, head_dim=head_dim, rotary_dim=int(rotary_dim), eps=float(norm_eps)
        ),
        grid=(rows // tb,),
        in_specs=[
            pl.BlockSpec((tb, heads, width), blk),
            pl.BlockSpec((1, 1, head_dim), lambda i: (0, 0, 0)),
            pl.BlockSpec((tb, 1, _LANES), blk),
            pl.BlockSpec((tb, 1, _LANES), blk),
            pl.BlockSpec((_LANES, _LANES), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tb, heads, head_dim), blk),
            pl.BlockSpec((tb, heads, head_dim), blk),
        ],
        out_shape=[out, out],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=VMEM_LIMIT
        ),
        interpret=interpret,
        name="qsa_qprep_fused",
    )(qgate, w, c, s, p)


def _fma_bf16(a, b, c):
    """``qsa._fma(a, b, c)`` bit for bit, in f32 (no optimization barriers needed:
    Mosaic neither reassociates nor contracts the two-sum)."""
    product = a * b
    high = product + c
    z = high - product
    residual = (product - (high - z)) + (c - z)
    bits = jax.lax.bitcast_convert_type(high, jnp.uint32)
    tie = (bits & jnp.uint32(0xFFFF)) == jnp.uint32(0x8000)
    # A tie has nonzero low bits, so `high` is finite and nonzero: nextafter is
    # one step of the magnitude bits, up or down by the sign.
    up = jnp.where(high > 0, bits + jnp.uint32(1), bits - jnp.uint32(1))
    down = jnp.where(high > 0, bits - jnp.uint32(1), bits + jnp.uint32(1))
    stepped = jnp.where(
        tie & (residual > 0), up, jnp.where(tie & (residual < 0), down, bits)
    )
    return _rne(jax.lax.bitcast_convert_type(stepped, jnp.float32))


def _index_kernel(
    qk_ref, w_ref, c_ref, s_ref, p_ref, iq_ref, *, heads, head_dim, rotary_dim, eps
):
    lane = jax.lax.broadcasted_iota(jnp.int32, (qk_ref.shape[0], head_dim), 1)
    low = lane < rotary_dim // 2
    c = c_ref[:, 0, :]
    s = s_ref[:, 0, :]
    for head in range(heads):
        x = qk_ref[:, head * head_dim : (head + 1) * head_dim].astype(jnp.float32)
        mean = jnp.mean(x * x, axis=-1, keepdims=True)
        y = _rne(x * jax.lax.rsqrt(mean + eps) * w_ref[...])
        partner = jnp.dot(y, p_ref[...], preferred_element_type=jnp.float32)
        # index_rope: lanes d < h: B(y[d] c - B(y[d + h] s)); h <= d < 2h:
        # B(y[d - h] s + B(y[d] c)), with c, s of lane d mod h (h = rotary_dim / 2).
        a = jnp.where(low, y, partner)
        b = jnp.where(low, c, s)
        addend = jnp.where(low, -_rne(partner * s), _rne(y * c))
        out = jnp.where(lane < rotary_dim, _fma_bf16(a, b, addend), y)
        iq_ref[:, head, :] = out.astype(iq_ref.dtype)


def index_applies(rows: int, heads: int, head_dim: int, rotary_dim: int) -> bool:
    """Return True when the fused index-query prep serves this step."""
    return (
        rows >= MIN_ROWS
        and rows % TOKEN_BLOCK == 0
        and heads >= 1
        and head_dim == _LANES
        and 0 < rotary_dim <= _LANES
        and rotary_dim % 2 == 0
    )


def fused_index_qprep(
    index_qk,
    niq,
    positions,
    trig,
    norm_eps,
    rotary_dim,
    *,
    token_block=TOKEN_BLOCK,
    interpret=False,
):
    """``qsa.index_rope(qsa.gemma_norm(index_qk[:, :-D] as [T, H, D]))`` bit for
    bit (VLLM_TPU_QSA_PREFILL_IQPREP_FUSED).

    ``index_qk`` bf16 ``[T, (H + 1) * D]`` (H index-query heads then the index
    key) -> bf16 ``[T, H, D]``. Reads the projection in its 2-D token-major form
    and keeps every head's D = 128 dims on lanes, where the XLA form runs the
    RoPE halves as [T, H, rotary_dim / 2] fusions on 32 of 128 lanes. Despite the
    flag's name it serves any ``qsa.produce`` step ``index_applies`` accepts
    (bit-exact either way).
    """
    rows, width = index_qk.shape
    head_dim = niq.shape[0]
    heads = width // head_dim - 1
    if width != (heads + 1) * head_dim or not index_applies(
        rows, heads, head_dim, rotary_dim
    ):
        raise ValueError(
            f"fused_index_qprep: unsupported shape {index_qk.shape} / "
            f"head_dim {head_dim} / rotary_dim {rotary_dim}"
        )
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "QSA IQPREP-FUSED ENGAGED: %d rows, %d index heads, rotary %d "
        "(VLLM_TPU_QSA_PREFILL_IQPREP_FUSED)",
        rows,
        heads,
        int(rotary_dim),
    )
    w = (1 + niq.astype(jnp.float32)).reshape(1, head_dim)
    c, s = rope_tables(positions, trig, rotary_dim)
    p = jnp.asarray(_partner_matrix(rotary_dim), jnp.float32)
    tb = int(token_block)
    return pl.pallas_call(
        functools.partial(
            _index_kernel,
            heads=heads,
            head_dim=head_dim,
            rotary_dim=int(rotary_dim),
            eps=float(norm_eps),
        ),
        grid=(rows // tb,),
        in_specs=[
            pl.BlockSpec((tb, width), lambda i: (i, 0)),
            pl.BlockSpec((1, head_dim), lambda i: (0, 0)),
            pl.BlockSpec((tb, 1, _LANES), lambda i: (i, 0, 0)),
            pl.BlockSpec((tb, 1, _LANES), lambda i: (i, 0, 0)),
            pl.BlockSpec((_LANES, _LANES), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tb, heads, head_dim), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, heads, head_dim), index_qk.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=VMEM_LIMIT
        ),
        interpret=interpret,
        name="qsa_iqprep_fused",
    )(index_qk, w, c, s, p)
