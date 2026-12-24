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
"""Fused sparse-MLA q projection: `q_b` output -> `(ql_nope, q_pe)` (or packed `q`).

One TensorCore Pallas pass replaces the XLA q chain (slices, RoPE rolls + copies,
the RoPE fusion, the absorbed `W_UK_T` bmm, and the `[H, T, 512] -> [T, H, 512]`
transpose) with a kernel that reads the `q_b` projection output in its natural
T-major `[T, H * (nope + rope)]` layout and writes T-major `[T, H, lkv]` and
`[T, H, rope]` (or packed `[T, H, lkv + 128]`), eliminating data-format relayouts
on both sides.

Per head h and T tile:
  ql_nope[:, h, :lkv]  = x_nope @ W_UK_T[h]            (bf16 in, f32 acc)
  q_pe[:, h, :rope]    = gptj_rope(x_pe, cos, sin)     (f32 compute -> bf16)
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128


@dataclasses.dataclass(frozen=True)
class FusedQConfig:
    # "roll": lane rolls + even/odd select (XLU); "mxu": one [128, 256]
    # 0/1 matmul yields (pe, swap(pe)) exactly.
    rope: str = "mxu"
    # "a": products and sum in f32, one bf16 rounding (matches f32 RoPE).
    # "b": each product rounded to bf16, bf16 sum (per-op bf16 semantics).
    rounding: str = "a"
    # Contraction depth of the W_UK dot: 192 (the real nope width) or 256.
    k: int = 192
    t_tile: int = 256
    head_block: int = 16
    # Output layout: "pack" packs head pairs (2k, 2k+1) into one u32 row
    # (bf16 (2, 1) sublane packing of [T, H, D]) for fastest T-major store.
    out: str = "pack"


_DEFAULT_FUSED_Q_CONFIG = FusedQConfig()


def rope_swap_matrix(dtype=jnp.bfloat16) -> jax.Array:
    """E [128, 256]: for a lane block `(nope_tail[64] | pe[64])`,
    `(x @ E)[:, 0:64] = pe` and `(x @ E)[:, 128:192] = swap_pairs(pe)`."""
    e = jnp.zeros((LANES, 2 * LANES), dtype)
    idx = jnp.arange(64)
    e = e.at[64 + idx, idx].set(1)
    e = e.at[64 + (idx ^ 1), LANES + idx].set(1)
    return e


def _pack_pair(lo: jax.Array, hi: jax.Array) -> jax.Array:
    """Pack bf16 rows `(lo, hi)` into u32 with `lo` in bits 0:16, `hi` in 16:32."""
    lo32 = jax.lax.bitcast_convert_type(lo.astype(jnp.float32), jnp.uint32)
    hi32 = jax.lax.bitcast_convert_type(hi.astype(jnp.float32), jnp.uint32)
    return (lo32 >> 16) | (hi32 & jnp.uint32(0xFFFF0000))


def _store_head_blocks(
    o_ref,
    rows: list[jax.Array],
    packed: list[jax.Array],
    *,
    out_mode: str,
    f32_dot: bool,
) -> None:
    if packed and f32_dot:
        u = jax.lax.bitcast_convert_type(jnp.stack(packed, axis=1), o_ref.dtype)
        o_ref[...] = jnp.swapaxes(u, -1, -2).reshape(o_ref.shape)
    elif packed:
        o32 = o_ref.bitcast(jnp.uint32)
        if out_mode == "psst":
            for k, row in enumerate(packed):
                o32[:, k, :] = row
        elif out_mode == "packes":
            o32[...] = pltpu.einshape("htd->thd", jnp.stack(packed, axis=0))
        else:
            o32[...] = jnp.swapaxes(jnp.stack(packed, axis=0), 0, 1)
    elif rows:
        hm = jnp.stack(rows, axis=0)
        if out_mode == "einshape":
            o_ref[...] = pltpu.einshape("htd->thd", hm)
        else:
            o_ref[...] = jnp.swapaxes(hm, 0, 1)


def _split_kernel(
    q_ref,
    c_ref,
    s_ref,
    w_ref,
    e_ref,
    o_nope_ref,
    o_pe_ref,
    *,
    cfg: FusedQConfig,
    nope: int,
    rope: int,
    lkv: int,
    hb: int,
    f32_dot: bool,
) -> None:
    head_in = nope + rope

    def dot(a, b):
        if f32_dot:
            a, b = a.astype(jnp.float32), b.astype(jnp.float32)
        return jnp.dot(a, b, preferred_element_type=jnp.float32)

    c = c_ref[...].astype(jnp.float32)
    s = s_ref[...].astype(jnp.float32)
    lane = jax.lax.broadcasted_iota(jnp.int32, c.shape, 1)
    keep = lane < rope

    nope_rows: list[jax.Array] = []
    pe_rows: list[jax.Array] = []
    nope_packed: list[jax.Array] = []
    pe_packed: list[jax.Array] = []

    for h in range(hb):
        base = h * head_in
        acc = dot(q_ref[:, base : base + nope], w_ref[h])
        hi = q_ref[:, base + head_in - LANES : base + head_in]
        if cfg.rope == "mxu":
            y = dot(hi, e_ref[...])
            pe, sw = y[:, :LANES], y[:, LANES:]
        else:
            v = pltpu.roll(hi.astype(jnp.float32), LANES - rope, axis=1)
            even = (lane % 2) == 0
            sw = jnp.where(
                even, pltpu.roll(v, LANES - 1, axis=1), pltpu.roll(v, 1, axis=1)
            )
            pe = v

        if cfg.rounding == "a":
            rot = pe * c + sw * s
        else:
            pc = (pe * c).astype(jnp.bfloat16).astype(jnp.float32)
            ps = (sw * s).astype(jnp.bfloat16).astype(jnp.float32)
            rot = pc + ps
        rot = jnp.where(keep, rot, 0.0)

        acc_out = acc.astype(o_nope_ref.dtype)
        rot_out = rot.astype(o_pe_ref.dtype)

        if cfg.out == "flat":
            o_nope_ref[:, h * lkv : (h + 1) * lkv] = acc_out
            o_pe_ref[:, h * LANES : (h + 1) * LANES] = rot_out
        elif cfg.out.startswith("p"):
            nope_rows.append(acc_out)
            pe_rows.append(rot_out)
            if h % 2:
                a0, a1 = nope_rows.pop(-2), nope_rows.pop(-1)
                r0, r1 = pe_rows.pop(-2), pe_rows.pop(-1)
                nope_packed.append(_pack_pair(a0, a1))
                pe_packed.append(_pack_pair(r0, r1))
        else:
            nope_rows.append(acc_out)
            pe_rows.append(rot_out)

    if cfg.out != "flat":
        _store_head_blocks(
            o_nope_ref, nope_rows, nope_packed, out_mode=cfg.out, f32_dot=f32_dot
        )
        _store_head_blocks(
            o_pe_ref, pe_rows, pe_packed, out_mode=cfg.out, f32_dot=f32_dot
        )


def _select_t_tile(t: int, target_tile: int) -> int:
    """Pick the largest sublane-aligned tile dividing `t` (up to `target_tile`)."""
    tt = min(target_tile, t)
    while tt > 8 and (t % tt != 0 or tt % 8 != 0):
        tt -= 8
    return tt


# Minimum token count for the Pallas fused_sparse_q_split kernel. At small
# decode buckets (e.g. T=48), Pallas DMA/VMEM startup (~11 us) plus slicing
# [T, H, 128] -> [T, H, 64] exceeds XLA's fused dot_general + RoPE (~2 us).
FUSED_SPARSE_Q_MIN_TOKENS = 128


def can_use_fused_sparse_q_split(
    t: int, h_total: int, nope: int, rope: int, lkv: int
) -> bool:
    """Whether `(t, h_total, nope, rope, lkv)` satisfies Mosaic tiling rules
    and meets the prefill token threshold where the Pallas kernel wins."""
    head_in = nope + rope
    return (
        t >= FUSED_SPARSE_Q_MIN_TOKENS
        and t % 8 == 0
        and h_total > 0
        and head_in % LANES == 0
        and lkv % LANES == 0
        and 0 < rope <= LANES // 2
    )


@functools.partial(jax.jit, static_argnames=("cfg", "interpret"))
def fused_sparse_q_split(
    q: jax.Array,  # [T, H * (nope + rope)] bf16, the q_b projection output
    c: jax.Array,  # [T, 128]: repeat_interleave(cos, 2) in lanes [0, rope), 0 after
    s: jax.Array,  # [T, 128]: interleave(-sin, sin) in lanes [0, rope), 0 after
    w_uk_t: jax.Array,  # [H, nope, lkv] bf16
    *,
    cfg: FusedQConfig = _DEFAULT_FUSED_Q_CONFIG,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Compute `(ql_nope [T, H, lkv], q_pe [T, H, rope])` in one Pallas pass."""
    t = q.shape[0]
    h_total, nope, lkv = w_uk_t.shape
    head_in = q.shape[1] // h_total
    rope = head_in - nope
    assert head_in % LANES == 0 and lkv % LANES == 0, (head_in, lkv)
    assert 0 < rope <= LANES // 2, rope
    assert c.shape == s.shape == (t, LANES), (c.shape, t)

    hb = min(cfg.head_block, h_total)
    while hb > 1 and h_total % hb != 0:
        hb //= 2
    if cfg.out != "flat" and (
        (hb % 8 and hb != h_total) or (cfg.out.startswith("p") and hb % 2)
    ):
        cfg = dataclasses.replace(cfg, out="flat")

    tt = _select_t_tile(t, cfg.t_tile)
    assert t % tt == 0 and tt % 8 == 0, (t, tt)
    grid = (h_total // hb, t // tt)

    if cfg.out == "flat":
        nope_spec = pl.BlockSpec((tt, hb * lkv), lambda g, i: (i, g))
        pe_spec = pl.BlockSpec((tt, hb * LANES), lambda g, i: (i, g))
        nope_shape = jax.ShapeDtypeStruct((t, h_total * lkv), q.dtype)
        pe_shape = jax.ShapeDtypeStruct((t, h_total * LANES), q.dtype)
    else:
        nope_spec = pl.BlockSpec((tt, hb, lkv), lambda g, i: (i, g, 0))
        pe_spec = pl.BlockSpec((tt, hb, LANES), lambda g, i: (i, g, 0))
        nope_shape = jax.ShapeDtypeStruct((t, h_total, lkv), q.dtype)
        pe_shape = jax.ShapeDtypeStruct((t, h_total, LANES), q.dtype)

    e = rope_swap_matrix(q.dtype)
    kernel = functools.partial(
        _split_kernel,
        cfg=cfg,
        nope=nope,
        rope=rope,
        lkv=lkv,
        hb=hb,
        f32_dot=interpret,
    )
    ql_nope, q_pe_pad = pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec((tt, hb * head_in), lambda g, i: (i, g)),
            pl.BlockSpec((tt, LANES), lambda g, i: (i, 0)),
            pl.BlockSpec((tt, LANES), lambda g, i: (i, 0)),
            pl.BlockSpec((hb, nope, lkv), lambda g, i: (g, 0, 0)),
            pl.BlockSpec((LANES, 2 * LANES), lambda g, i: (0, 0)),
        ],
        out_specs=(nope_spec, pe_spec),
        out_shape=(nope_shape, pe_shape),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=64 * 1024 * 1024,
        ),
        interpret=interpret,
        name="fused_sparse_q_split",
    )(q, c, s, w_uk_t, e)

    ql_nope = ql_nope.reshape(t, h_total, lkv)
    q_pe = q_pe_pad.reshape(t, h_total, LANES)[..., :rope]
    return ql_nope, q_pe
