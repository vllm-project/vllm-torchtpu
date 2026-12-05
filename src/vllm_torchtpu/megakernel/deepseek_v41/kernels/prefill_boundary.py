# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mHC boundaries of a prefill stripe that are not the fused one.

The fused boundary (post of one sublayer, pre of the next) over a rank's own
rows is ``prefill_attn.MhcRows``. The prefill encoder also needs:

* ``first``: layer 0's boundary A from the embedding rows and each token's
  layer-0 gate row (``head.pack_first_table`` rows, as the decode program's
  :meth:`mhc.Mhc.first`): the four residual copies, the gates, the
  normalized input;
* ``post`` then ``pre``: boundary A of the Engram layers (1 and 14), where the
  stock runs post, the Engram injection, then the pre (:class:`TilePre`).

Rows go through VMEM in tiles of ``prefill_attn.MHC_TILE`` rows (a shorter
stripe at the top of its padded mix group, as ``MhcRows``); the gates of
each tile live in HBM as ``MhcRows`` keeps them (``pre`` / ``post`` ``[tiles,
4, 128]``, ``comb`` ``[tiles, 4, 4, 128]`` FP32, lane = row of the tile), so
these calls chain with the fused one.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from . import mhc, prefill_build, xla_forms
from .prefill_attn import HIDDEN, MHC_TILE, VMEM_LIMIT, mhc_spec

BF16, F32 = jnp.bfloat16, jnp.float32
LANES = 128
KINDS = ("first", "post", "pre")
GATES = ("pre", "post", "comb")


def gate_shapes(rows: int) -> dict[str, tuple[int, ...]]:
    tiles = rows // mhc_spec(rows).rows
    return {
        "pre": (tiles, mhc.HC, LANES),
        "post": (tiles, mhc.HC, LANES),
        "comb": (tiles, mhc.HC, mhc.HC, LANES),
    }


class TilePre(mhc.Mhc):
    """The stock's pre of a prefill window (``_flat_pre_sums``, then the XLA
    RMSNorm of the collapse). Its sums run in loops over the refs
    (``xla_forms.tile_sums``): a row's result does not depend on its place in
    the tile."""

    def pre(
        self, residual, gates_ref, value_out, *, slot=0, boundary=None, columns=1280
    ):
        rows, eps = self.spec.padded_rows, self.spec.constants.norm_eps
        pre_rows = mhc._rows_of(gates_ref["pre"][...], self.spec.lanes)[:rows]
        pre_rows = jnp.pad(pre_rows, ((0, 0), (0, LANES - pre_rows.shape[1])))
        if boundary is not None:
            self.wait_params(boundary, slot)

        def square(ref, first):
            def tile(k):
                at = pl.multiple_of(first + k * LANES, LANES)
                q = ref[:, pl.ds(at, LANES)].astype(F32)
                return q * q

            return tile

        # One sum per copy, the copies' sums added in turn (the loop over
        # ``m`` keeps their order).
        tiles = HIDDEN // LANES

        def copy_squares(m):
            tile = square(residual, m * HIDDEN)
            acc = lax.fori_loop(1, tiles, lambda k, a: a + tile(k), tile(0))
            return jnp.sum(acc, axis=1, keepdims=True)

        squares = lax.fori_loop(
            1, mhc.HC, lambda m, total: total + copy_squares(m), copy_squares(0)
        )
        self.refs["squares"][...] = squares / mhc.WIDTH * mhc.WIDTH

        @pl.loop(0, HIDDEN // columns)
        def _(c):
            def term(m):
                at = pl.multiple_of(m * HIDDEN + c * columns, LANES)
                weight = pltpu.roll(pre_rows, LANES - m, 1)[:, :1]
                return weight * residual[:, pl.ds(at, columns)].astype(F32)

            value = lax.fori_loop(1, mhc.HC, lambda m, acc: acc + term(m), term(0))
            cs = pl.ds(pl.multiple_of(c * columns, LANES), columns)
            value_out[:, cs] = value.astype(BF16)

        total = xla_forms.tile_sums(square(value_out, 0), tiles, xla_forms.BLOCK_TILES)
        inverse_rms = lax.rsqrt(total * jnp.float32(1.0 / HIDDEN) + eps)
        for start in range(0, HIDDEN, columns):
            cs = pl.ds(start, columns)
            weight = self._norm_weight(start // columns, columns, slot)
            value_out[:, cs] = (
                value_out[:, cs].astype(F32) * inverse_rms * weight
            ).astype(BF16)
        if boundary is not None:
            self.wait_fn(boundary, slot)
        self._mix_gates(residual, slot, self.refs["squares"][...], gates_ref)


def boundary_rows_call(rows: int, kind: str):
    """One core's ``pallas_call`` of boundary ``kind`` over ``rows`` own rows:

    * ``first``: ``f(count, emb [rows, 5120], first_rows [rows, 128],
      params) -> (residual [rows, 20480], value [rows, 5120], pre, post,
      comb)``;
    * ``post``: ``f(count, x [rows, 5120], residual, post, comb) ->
      residual`` (residual aliased);
    * ``pre``: ``f(count, residual, pre, fn, params) -> (value, pre, post,
      comb)`` (the incoming ``pre`` gates collapse the residual).

    ``count`` int32 [2] (iterations, first boundary): iteration ``i`` runs
    boundary ``(first + i) % boundaries`` of the stacked weights (``2 l`` is
    layer ``l``'s boundary A); ``fn`` / ``params`` the packed weights of
    every boundary."""
    if kind not in KINDS:
        raise ValueError(f"kind is one of {KINDS}")
    spec = mhc_spec(rows)
    t = spec.rows
    padded = spec.padded_rows  # a tile shorter than a mix group sits at its top
    tiles = rows // t
    if rows % t:
        raise ValueError(f"{rows} rows are not whole {t}-row tiles")
    scratch = {
        **spec.scratch(),
        # Two weight slots, the slot an iteration value as the decode
        # program's boundary kernels index it (the mix product's lowering
        # follows the slot's form).
        **spec.weight_scratch(2),
        "res": pltpu.VMEM((padded, mhc.WIDTH), BF16),
        "x": pltpu.VMEM((padded, HIDDEN), BF16),
        "value": pltpu.VMEM((padded, HIDDEN), BF16),
        "first": pltpu.VMEM((spec.lanes, LANES), F32),
        "g_pre": pltpu.VMEM((mhc.HC, spec.lanes), F32),
        "g_post": pltpu.VMEM((mhc.HC, spec.lanes), F32),
        "g_comb": pltpu.VMEM((mhc.HC, mhc.HC, spec.lanes), F32),
        "sem": pltpu.SemaphoreType.DMA(()),
    }
    names = list(scratch)
    shapes = gate_shapes(rows)

    def copy(src, dst, refs):
        c = pltpu.make_async_copy(src, dst, refs["sem"])
        c.start()
        c.wait()

    def gates(refs):
        return {n: refs["g_" + n] for n in GATES}

    def tile_rows(i):
        return pl.ds(pl.multiple_of(i * t, t), t)

    live = pl.ds(0, t)

    def zero_padding(refs):
        """The group's padding rows: finite (zeros) under the post product."""
        if padded > t:
            for name, width in (("res", mhc.WIDTH), ("x", HIDDEN)):
                refs[name][pl.ds(t, padded - t)] = jnp.zeros((padded - t, width), BF16)

    if kind == "first":

        def kernel(count, emb, first, params, res, value, pre, post, comb, *rest):
            refs = dict(zip(names, rest))
            m = mhc.Mhc(spec, refs, None, params)
            outs = {"pre": pre, "post": post, "comb": comb}
            zero_padding(refs)

            @pl.loop(0, count[0])
            def _(j):
                boundary = lax.rem(count[1] + j, params.shape[0])
                m.start(boundary, 0, fn=False)
                m.wait_params(boundary, 0)
                each_tile(m, emb, first, res, value, outs, refs)

        def each_tile(m, emb, first, res, value, outs, refs):
            @pl.loop(0, tiles)
            def _(i):
                rs = tile_rows(i)
                copy(emb.at[rs], refs["x"].at[live], refs)
                if spec.lanes > t:
                    refs["first"][pl.ds(t, spec.lanes - t), :] = jnp.zeros(
                        (spec.lanes - t, LANES), F32
                    )
                copy(first.at[rs], refs["first"].at[pl.ds(0, t)], refs)
                m.first(
                    refs["x"], refs["first"], refs["res"], gates(refs), refs["value"]
                )
                copy(refs["res"].at[live], res.at[rs], refs)
                copy(refs["value"].at[live], value.at[rs], refs)
                for n in GATES:
                    copy(refs["g_" + n], outs[n].at[i], refs)

        out_shape = (
            jax.ShapeDtypeStruct((rows, mhc.WIDTH), BF16),
            jax.ShapeDtypeStruct((rows, HIDDEN), BF16),
            *(jax.ShapeDtypeStruct(shapes[n], F32) for n in GATES),
        )
        in_specs = [pl.BlockSpec(memory_space=pltpu.SMEM)] + [
            pl.BlockSpec(memory_space=pltpu.HBM)
        ] * 3
        aliases = {}
    elif kind == "post":

        def kernel(count, x, res_in, post, comb, res, *rest):
            refs = dict(zip(names, rest))
            del res_in  # aliased
            zero_padding(refs)

            @pl.loop(0, count[0] * tiles)
            def _(k):
                i = lax.rem(k, tiles)
                rs = tile_rows(i)
                copy(x.at[rs], refs["x"].at[live], refs)
                copy(res.at[rs], refs["res"].at[live], refs)
                copy(post.at[i], refs["g_post"], refs)
                copy(comb.at[i], refs["g_comb"], refs)
                mhc.Mhc(spec, refs).post(refs["x"], refs["res"], gates(refs))
                copy(refs["res"].at[live], res.at[rs], refs)

        out_shape = (jax.ShapeDtypeStruct((rows, mhc.WIDTH), BF16),)
        in_specs = [pl.BlockSpec(memory_space=pltpu.SMEM)] + [
            pl.BlockSpec(memory_space=pltpu.HBM)
        ] * 4
        aliases = {2: 0}
    else:

        def kernel(count, res, pre_in, fn, params, value, pre, post, comb, *rest):
            refs = dict(zip(names, rest))
            m = TilePre(spec, refs, fn, params)
            outs = {"pre": pre, "post": post, "comb": comb}
            zero_padding(refs)

            @pl.loop(0, count[0] * tiles)
            def _(k):
                i = lax.rem(k, tiles)
                boundary = lax.rem(count[1] + k // tiles, params.shape[0])
                rs = tile_rows(i)
                slot = lax.rem(k, 2)
                m.start(boundary, slot)
                copy(res.at[rs], refs["res"].at[live], refs)
                copy(pre_in.at[i], refs["g_pre"], refs)
                m.pre(
                    refs["res"],
                    gates(refs),
                    refs["value"],
                    slot=slot,
                    boundary=boundary,
                )
                copy(refs["value"].at[live], value.at[rs], refs)
                for n in GATES:
                    copy(refs["g_" + n], outs[n].at[i], refs)

        out_shape = (
            jax.ShapeDtypeStruct((rows, HIDDEN), BF16),
            *(jax.ShapeDtypeStruct(shapes[n], F32) for n in GATES),
        )
        in_specs = [pl.BlockSpec(memory_space=pltpu.SMEM)] + [
            pl.BlockSpec(memory_space=pltpu.HBM)
        ] * 4
        aliases = {}

    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=in_specs,
        out_specs=tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in out_shape),
        scratch_shapes=[scratch[n] for n in names],
        input_output_aliases=aliases,
        compiler_params=prefill_build.compiler_params(
            vmem_limit_bytes=VMEM_LIMIT, disable_bounds_checks=True
        ),
        name=f"dsv41_prefill_boundary_{kind}",
    )


def boundary_rows_sharded(mesh, rows: int, kind: str):
    """:func:`boundary_rows_call` over ``mesh``: per-rank operands stacked on
    a leading rank axis (the boundary index and weights replicated), outputs
    the same."""
    (axis,) = mesh.axis_names
    call = boundary_rows_call(rows, kind)
    ranked = {"first": (1, 2), "post": (1, 2, 3, 4), "pre": (1, 2)}[kind]

    def local(*ops):
        ops = [op[0] if i in ranked else op for i, op in enumerate(ops)]
        outs = call(*ops)
        outs = outs if isinstance(outs, tuple) else (outs,)
        return tuple(o[None] for o in outs)

    n_in = {"first": 4, "post": 5, "pre": 5}[kind]
    in_specs = tuple(P(axis) if i in ranked else P() for i in range(n_in))
    return prefill_build.jit(
        jax.shard_map(
            local, mesh=mesh, in_specs=in_specs, out_specs=P(axis), check_vma=False
        )
    )


__all__ = [
    "KINDS",
    "MHC_TILE",
    "boundary_rows_call",
    "boundary_rows_sharded",
    "gate_shapes",
]
