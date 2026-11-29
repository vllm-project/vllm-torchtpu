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
"""QSA input projections with the per-head Gemma RMSNorm + NeoX RoPE-64 epilogue
(Pallas).

Each weight column block is [nn normed head lanes | nr raw lanes] (wq: one head's [q |
gate], wk: both k heads, widx: [4 iq heads | k_raw]); the kernel writes the normed part
roped and the raw part as is, both bf16, so neither the f32 projection nor a norm / rope
pass goes through HBM.
The baseline tree has no fused projection prologue to reuse: its QSA runs XLA gemma_norm
/ main_rope, and its index RoPE kernel (rope only, Triton FMA rounding contract) neither
projects nor normalizes, nor matches the reference's rope rounding.
"""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax import config as C
from q38jax import reference as R
from q38jax.config import BF16, F32
from q38jax.env import env_bool

_L = 128  # lanes holding the rotary dims


def enabled() -> bool:
    """Q38JAX_QSA_PROJ_KERNEL=0: the reference's XLA ops (A/B). Read at trace time."""
    return env_bool("Q38JAX_QSA_PROJ_KERNEL", True)


def rope_tables(pos: jax.Array) -> tuple[jax.Array, jax.Array]:
    """[T, 128] f32 cos / sin over a head's first 128 lanes (1 / 0 past the rotary
    dims)."""
    inv = 1.0 / (C.ROPE_THETA ** (jnp.arange(0, C.ROT, 2, dtype=F32) / C.ROT))
    ang = pos.astype(F32)[:, None] * inv[None, :]
    cos, sin = R._bf(jnp.cos(ang)).astype(F32), R._bf(jnp.sin(ang)).astype(F32)
    t, pad = pos.shape[0], _L - C.ROT
    cosf = jnp.concatenate([cos, cos, jnp.ones((t, pad), F32)], 1)
    sinf = jnp.concatenate([sin, sin, jnp.zeros((t, pad), F32)], 1)
    return cosf, sinf


def _rotate_half() -> np.ndarray:
    """x @ P = [-x2, x1, 0] on the rotary lanes; exact on bf16 inputs (one +-1 per
    column)."""
    p, h = np.zeros((_L, _L), np.float32), C.ROT // 2
    for j in range(h):
        p[j + h, j] = -1.0
        p[j, j + h] = 1.0
    return p


KV_PUSH_COLLECTIVE_ID = 5  # barrier semaphore id (MoE kernels 0, GDN 3, moe_xchg 4)


class KvPush(NamedTuple):
    """kv_rows [...] of mesh device me, all-gathered over the nd devices of the mesh
    axis."""

    kv_rows: jax.Array
    me: jax.Array
    nd: int


def _push_copies(sc_ref, rows_ref, out_ref, sems, nd: int):
    """This device's rows into slot sc_ref[1] (its mesh index) of its own and every
    peer's out_ref; sc_ref: (layer, device)."""
    send, recv, local = sems
    me = sc_ref[1]
    dst = out_ref.at[me]
    remote = [
        pltpu.make_async_remote_copy(
            rows_ref,
            dst,
            send,
            recv,
            device_id=(jnp.int32(i),),
            device_id_type=pl.DeviceIdType.MESH,
        )
        for i in range(nd)
    ]
    return pltpu.make_async_copy(rows_ref, dst, local), remote, me


def _kernel(
    li_ref,
    x_ref,
    w_ref,
    nw_ref,
    cos_ref,
    sin_ref,
    p_ref,
    *refs,
    hd: int,
    nn: int,
    fp8: bool,
    aliased: int,
    push: int,
):
    if push:  # q38jax: K / V rows all-gathered by remote DMA while this projection runs
        rows_ref, *refs = refs
        *refs, send, recv, local = refs
        gather_ref = refs[-1]
        refs = refs[:-1]
        own, remote, me = _push_copies(
            li_ref, rows_ref, gather_ref, (send, recv, local), push
        )
        first = (pl.program_id(0) == 0) & (pl.program_id(1) == 0)
        last = (pl.program_id(0) == pl.num_programs(0) - 1) & (
            pl.program_id(1) == pl.num_programs(1) - 1
        )

        @pl.when(first)
        def _():
            barrier = pltpu.get_barrier_semaphore()
            for i in range(push):
                pl.semaphore_signal(
                    barrier,
                    inc=1,
                    device_id=(jnp.int32(i),),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(barrier, push)
            own.start()
            for i, c in enumerate(remote):

                @pl.when(me != i)
                def _(c=c):
                    c.start()

        @pl.when(last)
        def _():
            own.wait()
            for i, c in enumerate(remote):

                @pl.when(me != i)
                def _(c=c):
                    c.wait_send()

            for _ in range(push - 1):
                remote[0].wait_recv()
    else:
        del li_ref  # read by the weight BlockSpec
    n_ref, *r_ref = refs[aliased:]  # the aliased inputs (HBM, untouched) come first
    out = (lambda v: R.to_fp8(v).astype(BF16)) if fp8 else (lambda v: v)
    acc = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=F32)
    y = acc[:, :nn].astype(BF16).astype(F32)
    for h in range(nn // hd):
        yh = y[:, h * hd : (h + 1) * hd]
        z = (
            yh
            * jax.lax.rsqrt(jnp.mean(yh * yh, -1, keepdims=True) + C.EPS)
            * nw_ref[...]
        ).astype(BF16)
        z0 = z[:, :_L]
        rot = jnp.dot(z0, p_ref[...], preferred_element_type=F32)
        n_ref[:, pl.ds(h * hd, _L)] = out(
            (z0.astype(F32) * cos_ref[...] + rot * sin_ref[...]).astype(BF16)
        )
        if hd > _L:
            n_ref[:, pl.ds(h * hd + _L, hd - _L)] = out(z[:, _L:])
    if r_ref:
        r_ref[0][...] = acc[:, nn:].astype(BF16)


def proj_norm_rope(
    x: jax.Array,
    w: jax.Array,
    li: int | jax.Array,
    norm: jax.Array,
    hd: int,
    nn: int,
    nr: int,
    cos: jax.Array,
    sin: jax.Array,
    tm: int = 1024,
    fp8: bool = False,
    rows: tuple[int, int] | None = None,
    into: tuple[jax.Array, ...] | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    """y = x [T, H] @ w[li] (w [L, H, N] stacked: the BlockSpec reads layer li, a scalar
    prefetch so li may be traced; no copy), N in
    blocks of nn + nr columns. Per block the first nn are hd-wide heads, returned as
    bf16(rope(bf16(gemma_rms(bf16(y), norm)))) in [T, N nn / (nn + nr)] (fp8: rounded
    through R.to_fp8); the rest as bf16(y) in [T, N nr / (nn + nr)] (None when nr = 0).
    rows (r0, n): only rows r0 .. r0 + n are computed, into the outputs of an earlier
    call (into, aliased in place) or fresh [T, ...] buffers whose other rows are left
    unwritten."""
    res = _proj_call(x, w, li, norm, hd, nn, nr, cos, sin, tm, fp8, rows, into, None)
    return res[0], (res[1] if nr else None)


def proj_norm_rope_push(
    x: jax.Array,
    w: jax.Array,
    li: int | jax.Array,
    norm: jax.Array,
    hd: int,
    nn: int,
    nr: int,
    cos: jax.Array,
    sin: jax.Array,
    push: KvPush,
    fp8: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array]:
    """proj_norm_rope whose kernel also all-gathers push.kv_rows by remote DMA while it
    projects; returns the gathered rows [nd, ...] third."""
    res = _proj_call(x, w, li, norm, hd, nn, nr, cos, sin, 1024, fp8, None, None, push)
    return res[0], (res[1] if nr else None), res[-1]


def _proj_call(
    x: jax.Array,
    w: jax.Array,
    li: int | jax.Array,
    norm: jax.Array,
    hd: int,
    nn: int,
    nr: int,
    cos: jax.Array,
    sin: jax.Array,
    tm: int,
    fp8: bool,
    rows: tuple[int, int] | None,
    into: tuple[jax.Array, ...] | None,
    push: KvPush | None,
) -> list[jax.Array]:
    t, h = x.shape
    bn, nb = nn + nr, w.shape[-1] // (nn + nr)
    r0, n = rows if rows is not None else (0, t)
    tm = math.gcd(n, tm)  # T = 1536 (12k chunk under SP) takes 512-row tiles
    if tm % 16 or r0 % tm or nn % hd or hd % _L or w.shape[-1] % bn:
        raise ValueError(
            f"proj_norm_rope: T {t} / rows {r0}+{n} / tm {tm}, N {w.shape[-1]} / "
            f"{nn} + {nr}, hd {hd}"
        )
    off = r0 // tm

    def row_spec(c):
        return pl.BlockSpec((tm, c), lambda i, j, li_ref: (i + off, 0))

    def cols(c):
        return pl.BlockSpec((tm, c), lambda i, j, li_ref: (i + off, j))

    outs = [jax.ShapeDtypeStruct((t, nb * nn), BF16)] + (
        [jax.ShapeDtypeStruct((t, nb * nr), BF16)] if nr else []
    )
    if into is not None and len(into) != len(outs):
        raise ValueError(f"proj_norm_rope: into needs {len(outs)} arrays")
    if push is not None and into is not None:
        raise ValueError("proj_norm_rope: push with into is not supported")
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    nd = 0
    extra: tuple[jax.Array, ...] = ()
    sc = jnp.asarray(li, jnp.int32).reshape(1)
    if push is not None:
        nd = push.nd
        extra = (push.kv_rows,)
        sc = jnp.stack([sc[0], jnp.asarray(push.me, jnp.int32)])
        outs.append(jax.ShapeDtypeStruct((nd, *push.kv_rows.shape), push.kv_rows.dtype))
    res = pl.pallas_call(
        functools.partial(
            _kernel, hd=hd, nn=nn, fp8=fp8, aliased=len(into or ()), push=nd
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(n // tm, nb),
            in_specs=[
                row_spec(h),
                pl.BlockSpec((None, h, bn), lambda i, j, li_ref: (li_ref[0], 0, j)),
                pl.BlockSpec((1, hd), lambda i, j, li_ref: (0, 0)),
                row_spec(_L),
                row_spec(_L),
                pl.BlockSpec((_L, _L), lambda i, j, li_ref: (0, 0)),
            ]
            + [hbm] * (len(into or ()) + len(extra)),
            out_specs=[cols(nn)] + ([cols(nr)] if nr else []) + ([hbm] if push else []),
            scratch_shapes=[pltpu.SemaphoreType.DMA] * 3 if push else [],
        ),
        out_shape=outs,
        input_output_aliases={7 + i: i for i in range(len(into or ()))},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary")
            if push
            else ("parallel", "parallel"),
            vmem_limit_bytes=48 * 1024 * 1024,
            **({"collective_id": KV_PUSH_COLLECTIVE_ID} if push else {}),
        ),
        interpret=env_bool("Q38JAX_PALLAS_INTERPRET", False),
    )(
        sc,
        x,
        w,
        (1.0 + norm.astype(F32)).reshape(1, hd),
        cos,
        sin,
        jnp.asarray(_rotate_half(), BF16),
        *(into or ()),
        *extra,
    )
    return list(res)


def project(a: jax.Array, ws: dict, li: int, pos: jax.Array):
    """SP QSA projections of layer li from the stacked weights ws on local tokens a [T,
    H].
    Returns q, gate [T, NQ, HD], k, v [T, NKV, HD] (q, k normed + roped), qi [T, NIDX,
    DIDX] (normed + roped) and k_raw [T, DIDX]."""
    t = a.shape[0]
    cos, sin = rope_tables(pos)
    q, gate = proj_norm_rope(
        a, ws["wq"], li, ws["q_norm"][li], C.HD, C.HD, C.HD, cos, sin
    )
    k, _ = proj_norm_rope(
        a, ws["wk"], li, ws["k_norm"][li], C.HD, C.NKV * C.HD, 0, cos, sin
    )
    qi, k_raw = proj_norm_rope(
        a, ws["widx"], li, ws["iq_norm"][li], C.DIDX, C.NIDX * C.DIDX, C.DIDX, cos, sin
    )
    v = R._bf(R.mm(a, ws["wv"][li]))
    return (
        q.reshape(t, C.NQ, C.HD),
        gate.reshape(t, C.NQ, C.HD),
        k.reshape(t, C.NKV, C.HD),
        v.reshape(t, C.NKV, C.HD),
        qi.reshape(t, C.NIDX, C.DIDX),
        k_raw,
    )


def _kv_write_kernel(page_ref, rows_ref, cache_in, cache_ref, sem):
    del cache_in  # aliased to cache_ref
    n = rows_ref.shape[0]
    c = pltpu.make_async_copy(rows_ref, cache_ref.at[pl.ds(page_ref[0], n)], sem)
    c.start()
    c.wait()


def kv_write(cache: jax.Array, rows: jax.Array, page: jax.Array) -> jax.Array:
    """cache [P, ...] with rows [n, ...] written at pages page .. page + n by one DMA,
    in place."""
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        _kv_write_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[hbm, hbm],
            out_specs=hbm,
            scratch_shapes=[pltpu.SemaphoreType.DMA],
        ),
        out_shape=jax.ShapeDtypeStruct(cache.shape, cache.dtype),
        input_output_aliases={2: 0},
        interpret=env_bool("Q38JAX_PALLAS_INTERPRET", False),
    )(jnp.asarray(page, jnp.int32).reshape(1), rows, cache)
