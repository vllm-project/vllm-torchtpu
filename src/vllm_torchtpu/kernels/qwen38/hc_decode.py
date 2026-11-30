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
"""Decode hyper-connection combine + mix (Pallas): hc_kernel.combine_mix for a few
dozen rows, which are one row tile.

The 13 MB of wd / wu dominate, so every weight DMA is issued up front in consumption
order: wd / wi in dk K chunks, then wu by (lane chunk, slice). The d matmul runs per K
chunk as it lands, with the partial sums staged through VMEM: hc_kernel's numerics for
all but its last row tile (dk = 2 there). Phase 2 runs per lane chunk once its four wu
pieces have landed.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.qwen38 import config as C
from vllm_torchtpu.kernels.qwen38.config import BF16, F32

_VMEM_LIMIT = 60 * 1024 * 1024
_NT = (((1,), (1,)), ((), ()))  # a @ b.T: wd / wi arrive transposed


def _kernel(
    *refs: Any,
    combine: bool,
    emit_x: bool,
    inject: bool,
    nidx: int,
    lc: int,
    dk: int,
) -> None:
    it = iter(refs)
    idx_sm = next(it)
    idx = tuple(idx_sm[k] for k in range(nidx))
    x_hbm = next(it)
    out_hbm, injp_hbm = (next(it), next(it)) if combine else (None, None)
    norm_hbm, wdt_hbm, wu_hbm = next(it), next(it), next(it)
    wit_hbm = next(it) if inject else None
    xo_hbm = next(it) if emit_x else None
    bin_hbm = next(it)
    inj_hbm = next(it) if inject else None
    (xbuf, obuf, norm_v, nrm, injp_v, xn, wdi, wu, uh_ref, bst, inj_ref, di_ref) = (
        next(it) for _ in range(12)
    )
    x_sem, s_sem, w_sem, o_sem = it
    t = x_hbm.shape[0]
    rank, nw = wu.shape[0], wdi.shape[0]
    nc, kc = C.H // lc, C.HS // dk

    def wd_chunk(k: int) -> list[Any]:
        ks = pl.ds(k * kc, kc)
        cps = [
            pltpu.make_async_copy(
                wdt_hbm.at[idx].at[:, ks], wdi.at[pl.ds(0, rank), ks], w_sem.at[k, 0]
            )
        ]
        if inject:
            assert wit_hbm is not None
            cps.append(
                pltpu.make_async_copy(
                    wit_hbm.at[idx].at[:, ks],
                    wdi.at[pl.ds(rank, C.S), ks],
                    w_sem.at[k, 1],
                )
            )
        return cps

    def wu_chunk(c: int, s: int) -> list[Any]:
        sl = pl.ds(s * C.H + c * lc, lc)
        sem = w_sem.at[dk + c * C.S + s, 0]
        return [pltpu.make_async_copy(wu_hbm.at[idx].at[:, sl], wu.at[:, sl], sem)]

    wd_cps = [wd_chunk(k) for k in range(dk)]
    wu_cps = [[wu_chunk(c, s) for s in range(C.S)] for c in range(nc)]

    def x_copy(s: int) -> Any:
        sl = pl.ds(s * C.H, C.H)
        return pltpu.make_async_copy(x_hbm.at[:, sl], xbuf.at[:, sl], x_sem.at[s])

    def xo_copy(s: int) -> Any:
        assert xo_hbm is not None
        sl = pl.ds(s * C.H, C.H)
        return pltpu.make_async_copy(xbuf.at[:, sl], xo_hbm.at[:, sl], o_sem.at[s])

    def bin_copy(c: int) -> Any:
        sl = pl.ds(c * lc, lc)
        return pltpu.make_async_copy(
            bst.at[:, sl], bin_hbm.at[:, sl], o_sem.at[C.S + c]
        )

    norm_copy = pltpu.make_async_copy(norm_hbm.at[idx], norm_v, s_sem.at[0])
    small: list[Any] = []
    if combine:
        assert out_hbm is not None and injp_hbm is not None
        small = [
            pltpu.make_async_copy(injp_hbm, injp_v, s_sem.at[1]),
            pltpu.make_async_copy(out_hbm, obuf, s_sem.at[2]),
        ]
    for cp in [norm_copy, *small, *(x_copy(s) for s in range(C.S))]:
        cp.start()
    for cps in wd_cps + sum(wu_cps, []):
        for cp in cps:
            cp.start()
    norm_copy.wait()
    nrm[...] = jnp.broadcast_to(1.0 + norm_v[...].astype(F32), nrm.shape)
    alpha: jax.Array | None = None
    if combine:
        for cp in small:
            cp.wait()
        alpha = 1.0 + jnp.tanh(injp_v[...].astype(F32) / (2 * C.S))

    for s in range(C.S):
        x_copy(s).wait()
        sl = pl.ds(s * C.H, C.H)
        xs = xbuf[:, sl].astype(F32)
        if combine:
            assert alpha is not None
            xb = (xs + obuf[...].astype(F32) * alpha[:, s : s + 1]).astype(BF16)
            if emit_x:
                xbuf[:, sl] = xb
                xo_copy(s).start()
            xs = xb.astype(F32)
        r = jax.lax.rsqrt(jnp.mean(xs * xs, -1, keepdims=True) + C.EPS)
        y = ((xs * r).reshape(t // 8, 8, C.H) * nrm[:, sl]).reshape(t, C.H)
        xn[:, sl] = y.astype(BF16)

    # Two matmuls of about nw / 2 columns, one MXU tile each: a single 336-column
    # matmul pushes 256 of them through one MXU.
    half = (nw // 2 + 15) // 16 * 16
    for k in range(dk):
        for cp in wd_cps[k]:
            cp.wait()
        ks = pl.ds(k * kc, kc)
        for g0, g1 in ((0, half), (half, nw)):
            rs = pl.ds(g0, g1 - g0)
            part = jax.lax.dot_general(
                xn[:, ks], wdi[rs, ks], _NT, preferred_element_type=F32
            )
            di_ref[:, rs] = part + (di_ref[:, rs] if k else 0.0)
    di = di_ref[...]
    d = di[:, :rank].astype(BF16).astype(F32)
    inj_copy = None
    if inject:
        assert inj_hbm is not None
        inj_ref[...] = di[:, rank : rank + C.S].astype(BF16)
        inj_copy = pltpu.make_async_copy(inj_ref, inj_hbm, s_sem.at[3])
        inj_copy.start()
    # u / 2 is exact in bf16, so z = bf16(u/2 @ wu) = bf16(u @ wu) / 2 and
    # sigmoid = (1 + tanh z) / 2.
    uh_ref[...] = (0.5 * jax.nn.silu(d / C.S)).astype(BF16)

    # A lane chunk's four pieces are waited together: a wait between its matmuls
    # stops the scheduler from overlapping one's tanh with the next one's pushes.
    for c in range(nc):
        for cp in sum(wu_cps[c], []):
            cp.wait()
        uh = uh_ref[...]
        acc: jax.Array | None = None
        for s in range(C.S):
            sl = pl.ds(s * C.H + c * lc, lc)
            z = (
                jnp.dot(uh, wu[:, sl], preferred_element_type=F32)
                .astype(BF16)
                .astype(F32)
            )
            term = (1.0 + jnp.tanh(z)) * xn[:, sl].astype(F32)
            acc = term if acc is None else acc + term
        assert acc is not None
        bst[:, pl.ds(c * lc, lc)] = (acc * (0.5 / C.S)).astype(BF16)
        bin_copy(c).start()
    if inj_copy is not None:
        inj_copy.wait()
    for c in range(nc):
        bin_copy(c).wait()
    if emit_x:
        for s in range(C.S):
            xo_copy(s).wait()


def combine_mix(
    x: jax.Array,
    out: jax.Array | None,
    inj_prev: jax.Array | None,
    p: dict[str, jax.Array],
    idx: tuple[int | jax.Array, ...] = (),
    emit_x: bool = True,
    lc: int = 1280,
    dk: int = 2,
) -> tuple[jax.Array | None, jax.Array, jax.Array | None]:
    """hc_kernel.combine_mix for decode-sized Tl: same operands and outputs.

    lc: phase-2 lane chunk; dk: wd K chunks.
    """
    ids = jnp.stack([jnp.asarray(i, jnp.int32) for i in idx] or [jnp.int32(0)])
    t = x.shape[0]
    pad = -t % 8  # the kernel takes whole 8-row sublane tiles; padded rows are dropped
    if pad == 0:
        return _combine_mix(x, out, inj_prev, p, ids, emit_x, lc, dk)

    def grow(a: jax.Array | None) -> jax.Array | None:
        return None if a is None else jnp.pad(a, ((0, pad), (0, 0)))

    xp = jnp.pad(x, ((0, pad), (0, 0)))
    xo, bi, inj = _combine_mix(xp, grow(out), grow(inj_prev), p, ids, emit_x, lc, dk)
    if out is not None and emit_x:
        assert xo is not None
        xo = xo[:t]
    else:
        xo = x if emit_x else None
    return xo, bi[:t], None if inj is None else inj[:t]


@functools.partial(jax.jit, static_argnums=(5, 6, 7))
def _combine_mix(
    x: jax.Array,
    out: jax.Array | None,
    inj_prev: jax.Array | None,
    p: dict[str, jax.Array],
    idx: jax.Array,
    emit_x: bool,
    lc: int,
    dk: int,
) -> tuple[jax.Array | None, jax.Array, jax.Array | None]:
    t = x.shape[0]
    combine, inject = out is not None, "wi" in p
    emit = combine and emit_x
    if lc <= 0 or C.H % lc or lc % 128:
        raise ValueError(f"hc_decode: lc {lc} must be a multiple of 128 dividing {C.H}")
    if dk < 1 or C.HS % dk or (C.HS // dk) % 128:
        raise ValueError(f"hc_decode: dk {dk} must split {C.HS} into 128-lane chunks")
    if t % 8:
        raise ValueError(f"hc_decode: rows {t} not a multiple of 8")
    if x.dtype != BF16:
        raise ValueError(f"hc_decode: x {x.dtype} not bf16")
    norm = p["norm"]
    if norm.shape[-2:] != (1, C.HS):
        norm = norm.reshape(norm.shape[:-1] + (1, C.HS))
    nidx = norm.ndim - 2
    if idx.shape != (max(nidx, 1),):
        raise ValueError(f"hc_decode: idx {idx.shape} for {nidx} stacked dims")
    rank = p["wu"].shape[-2]
    nw = rank + 16 if inject else rank  # wi rides as extra rows of wd
    vmem = 4 * 8 * C.HS + 4 * t * nw
    vmem += 2 * (2 * t * C.HS + 2 * t * C.H + (nw + rank) * C.HS + t * rank)
    if vmem > _VMEM_LIMIT:
        raise ValueError(f"hc_decode: {t} rows need ~{vmem >> 20} MiB VMEM")
    # Stored with 10240 minor: the transposes are bitcasts.
    ins = [x] + ([out, inj_prev] if combine else [])
    ins += [norm, jnp.swapaxes(p["wd"], -1, -2), p["wu"]]
    if inject:
        ins.append(jnp.swapaxes(p["wi"], -1, -2))
    shapes = ([(t, C.HS)] if emit else []) + [(t, C.H)] + ([(t, C.S)] if inject else [])
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    dummy = (8, 128)
    scratch = [
        pltpu.VMEM((t, C.HS), BF16),
        pltpu.VMEM((t, C.H) if combine else dummy, BF16),
        pltpu.VMEM((1, C.HS), norm.dtype),
        pltpu.VMEM((8, C.HS), F32),
        pltpu.VMEM((t, C.S) if combine else dummy, BF16),
        pltpu.VMEM((t, C.HS), BF16),
        pltpu.VMEM((nw, C.HS), BF16),
        pltpu.VMEM((rank, C.HS), BF16),
        pltpu.VMEM((t, rank), BF16),
        pltpu.VMEM((t, C.H), BF16),
        pltpu.VMEM((t, C.S) if inject else dummy, BF16),
        pltpu.VMEM((t, nw), F32),
        pltpu.SemaphoreType.DMA((C.S,)),
        pltpu.SemaphoreType.DMA((4,)),
        pltpu.SemaphoreType.DMA((dk + C.S * (C.H // lc), 2)),
        pltpu.SemaphoreType.DMA((C.S + C.H // lc,)),
    ]
    res = list(
        pl.pallas_call(
            functools.partial(
                _kernel,
                combine=combine,
                emit_x=emit,
                inject=inject,
                nidx=nidx,
                lc=lc,
                dk=dk,
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(1,),
                in_specs=[hbm] * len(ins),
                out_specs=[hbm] * len(shapes),
                scratch_shapes=scratch,
            ),
            out_shape=[jax.ShapeDtypeStruct(s, BF16) for s in shapes],
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
            name="combine_mix_decode",
        )(idx, *ins)
    )
    xo = res.pop(0) if emit else (x if emit_x else None)
    bi = res.pop(0)
    inj = res.pop(0) if inject else None
    return xo, bi, inj
