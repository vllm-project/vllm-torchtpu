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
"""Fused PLE layer (Pallas): pre-PLE residual combine, key projection, the three Gemma
norms, gate, dilated causal conv and residual add in one pass per HC stream.

Grid (stream s, row tile i), s outer: the [H, H] key weight block of stream s is fetched
once and the conv carries the previous tile's last cin rows in VMEM. The halo (cin rows
before this device's first token) comes from the caller.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax import config as C
from q38jax.config import BF16, F32

HALO = 16  # rows kept before a tile: PLE_STATE padded to one bf16 sublane tile
_RR = 16  # rows per unrolled sub-chunk


def _rms(v: jax.Array, w: jax.Array) -> jax.Array:
    return v * jax.lax.rsqrt(jnp.mean(v * v, -1, keepdims=True) + C.EPS) * (1.0 + w)


def _kernel(*refs, combine: bool):
    it = iter(refs)
    x_ref = next(it)
    mo_ref, inj_ref = (next(it), next(it)) if combine else (None, None)
    pe_ref, val_ref, wk_ref, nk_ref, nq_ref, nc_ref, cw_ref, halo_ref = (
        next(it) for _ in range(8)
    )
    o_ref, key_scr, cin_scr = it
    s, i = pl.program_id(0), pl.program_id(1)
    tr = x_ref.shape[0]

    @pl.when(i == 0)
    def _():
        cin_scr[pl.ds(0, HALO), :] = halo_ref[...].astype(F32)

    @pl.when(i > 0)
    def _():
        cin_scr[pl.ds(0, HALO), :] = cin_scr[pl.ds(tr, HALO), :]

    key_scr[...] = jnp.dot(pe_ref[...], wk_ref[...], preferred_element_type=F32).astype(
        BF16
    )
    nk, nq, nc = (r[...].astype(F32) for r in (nk_ref, nq_ref, nc_ref))
    cw = [cw_ref[pl.ds(k, 1), :].astype(F32) for k in range(C.PLE_CONV_K)]
    sel: jax.Array | None = None
    if combine:
        # The inject column of stream s (lane-sliced in VMEM; s is a grid index).
        lane = jax.lax.broadcasted_iota(jnp.int32, (1, C.S), 1)
        sel = (lane == s).astype(F32)
    for r0 in range(0, tr, _RR):
        rows = pl.ds(r0, _RR)
        xs = x_ref[rows, :].astype(F32)
        if combine:
            assert sel is not None and inj_ref is not None and mo_ref is not None
            inj = jnp.sum(inj_ref[rows, :].astype(F32) * sel, -1, keepdims=True)
            xs = xs + mo_ref[rows, :].astype(F32) * (2.0 * jax.nn.sigmoid(inj / C.S))
            xs = xs.astype(BF16).astype(F32)
        kn = _rms(key_scr[rows, :].astype(F32), nk).astype(BF16).astype(F32)
        qn = _rms(xs, nq).astype(BF16).astype(F32)
        dd = jnp.sum((kn * qn).astype(BF16).astype(F32), -1, keepdims=True)
        dd = (dd.astype(BF16).astype(F32) / C.H**0.5).astype(BF16).astype(F32)
        sq = jnp.sqrt(jnp.maximum(jnp.abs(dd), 1e-6)).astype(BF16).astype(F32)
        gs = jax.nn.sigmoid(jnp.sign(dd) * sq).astype(BF16).astype(F32)
        gated = (gs * val_ref[rows, :].astype(F32)).astype(BF16).astype(F32)
        cin_scr[pl.ds(HALO + r0, _RR), :] = _rms(gated, nc).astype(BF16).astype(F32)
        off = HALO + r0 - C.PLE_STATE
        acc = None
        for k in range(C.PLE_CONV_K):
            term = cw[k] * cin_scr[pl.ds(off + k * C.PLE_DIL, _RR), :]
            acc = term if acc is None else acc + term
        assert acc is not None
        conv = jax.nn.silu(acc.astype(BF16).astype(F32))
        o_ref[rows, :] = ((gated + conv).astype(BF16).astype(F32) + xs).astype(BF16)


@functools.partial(jax.jit, static_argnames=("tr", "interpret"))
def ple(
    x: jax.Array,
    moe_out: jax.Array | None,
    inj: jax.Array | None,
    ple_e: jax.Array,
    value: jax.Array,
    halo: jax.Array,
    w: dict,
    tr: int = 256,
    interpret: bool = False,
) -> jax.Array:
    """x [Tl, HS]; moe_out [Tl, H] / inj [Tl, S]: pending residual combine, or None;
    ple_e, value [Tl, H]; halo [HALO, HS] cin rows before row 0 (last PLE_STATE used).
    Returns the new x."""
    t = x.shape[0]
    tr = min(tr, t)
    combine = moe_out is not None
    if t % tr or tr % _RR or halo.shape != (HALO, C.HS):
        raise ValueError(
            f"ple: rows {t} not a multiple of tile {tr} (multiple of {_RR}), "
            f"or halo {halo.shape} != {(HALO, C.HS)}"
        )

    def row():
        return pl.BlockSpec((tr, C.H), lambda s, i: (i, 0))

    def col(r):
        return pl.BlockSpec((r, C.H), lambda s, i: (0, s))

    ins = (
        [x]
        + ([moe_out, inj] if combine else [])
        + [ple_e, value, w["wkey"]]
        + [w[k].reshape(1, C.HS) for k in ("norm_key", "norm_query", "norm_conv")]
        + [w["conv"], halo]
    )
    in_specs = (
        [pl.BlockSpec((tr, C.H), lambda s, i: (i, s))]
        + ([row(), pl.BlockSpec((tr, C.S), lambda s, i: (i, 0))] if combine else [])
        + [row(), row(), col(C.H), col(1), col(1), col(1), col(C.PLE_CONV_K), col(HALO)]
    )
    return pl.pallas_call(
        functools.partial(_kernel, combine=combine),
        grid=(C.S, t // tr),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((tr, C.H), lambda s, i: (i, s)),
        out_shape=jax.ShapeDtypeStruct((t, C.HS), BF16),
        scratch_shapes=[pltpu.VMEM((tr, C.H), BF16), pltpu.VMEM((HALO + tr, C.H), F32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024,
        ),
        interpret=interpret,
    )(*ins)
