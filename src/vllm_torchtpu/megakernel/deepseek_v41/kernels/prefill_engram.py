# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram (layers 1 and 14) on a rank's window stripe (layout ``own``).

Each rank's host gathers its own table columns for every window row
(``prefill_engram_host``: per destination stripe, row tile, column, the 66
packed words of a row in 128 lanes). Per layer, the stripes move to their
owners in one all-to-all (``prefill_collectives.all_to_all``: column shards
-> row owners), after which each row tile of the owner's stripe is the
decode Engram's gathered layout ``[ranks, 3 * tile, 128]`` (this rank's own
columns read from its send buffer). Per tile, the decode Engram's own steps
(:class:`engram.Engram`): ``dequant`` (FP8 x E8M0, one BF16 rounding),
``project_inject`` (the gate in XLA's forms, :class:`TileEngram`) (``wkv`` in
five 5120-column parts on one ring, the LHS quantized once; each hc copy's
stock gate and ``h + gate * value``) on the
tile's residual rows ``[tile, 4 * 5120]`` (BF16, HBM in place). Padding rows
(``keep`` 0) pass through.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from . import collectives, engram, prefill_build, xla_forms
from . import prefill_collectives as pcol

BF16, F32, I32 = jnp.bfloat16, jnp.float32, jnp.int32
LANES = 128
HC, HIDDEN = engram.HC, engram.HIDDEN
# The decode Engram's scratch the per-tile steps use.
TILE_SCRATCH = ("embedded", "kv_value", "kv_key", "keep_v", "qk")


@dataclasses.dataclass(frozen=True)
class PrefillEngramSpec:
    """``rows`` stripe rows per rank, in tiles of ``tile`` rows."""

    rows: int
    tile: int = 128
    ranks: int = 8
    shard_of_rank: tuple[int, ...] = ()
    wkv_chunk_columns: int = 256
    wkv_depth: int = 4
    exchange_chunks: int = 4

    def __post_init__(self):
        if self.rows % self.tile or self.tile % 16:
            raise ValueError(f"{self.rows} rows in tiles of 16-row multiples")

    @property
    def tiles(self) -> int:
        return self.rows // self.tile

    @property
    def cols(self) -> int:
        return engram.COLUMNS // self.ranks

    @property
    def engram(self) -> engram.EngramSpec:
        return engram.EngramSpec(
            rows=self.tile,
            requests=1,
            ranks=self.ranks,
            shard_of_rank=self.shard_of_rank or None,
            kv_chunked=True,
            wkv_chunk_columns=self.wkv_chunk_columns,
            wkv_depth=self.wkv_depth,
        )

    @property
    def exchange(self) -> pcol.StripeSpec:
        """The owner all-to-all of one layer: per destination ``[tiles * 3 *
        tile, 128]`` int32 words."""
        return pcol.StripeSpec(
            rows=self.tiles * self.cols * self.tile,
            cols=LANES,
            dtype=I32,
            chunks=self.exchange_chunks,
            algorithm="direct",
            ranks=self.ranks,
            tile_rows=8,
        )

    def scratch(self) -> dict[str, Any]:
        full = self.engram.scratch()
        out = {k: full[k] for k in TILE_SCRATCH}
        out |= {k: v for k, v in full.items() if k.startswith("wkv_")}
        out["gathered"] = pltpu.VMEM((self.ranks, self.cols * self.tile, LANES), I32)
        out["residual"] = pltpu.VMEM((self.tile, HC * HIDDEN), BF16)
        out["keep"] = pltpu.SMEM((self.tile,), I32)
        out |= {"x_" + k: v for k, v in self.exchange.sems().items()}
        out["sem"] = pltpu.SemaphoreType.DMA(())
        return out


def repack_words(flat, ranks: int, rows: int):
    """The host's tight rows (``prefill_engram_host.exchange_rows(natural=
    True)``: ``[layers, lines, 128]`` int32, ``ranks * rows`` rows of 66 words
    flattened, FP8 word ``w`` = bytes ``4 w .. 4 w + 3``, then the scale
    words) -> ``[layers, ranks, rows, 128]``: the packed table rows (word
    ``w`` = bytes ``w, w + 64, w + 128, w + 192``, the scale words, zeros).
    XLA, on the device: the host's byte transpose costs more than its
    gather, and tight rows halve the upload."""
    quarter = engram.HEAD_DIM // 4
    layers = flat.shape[0]
    count = ranks * rows * engram.ROW_WORDS
    send = flat.reshape(layers, -1)[:, :count].reshape(
        layers, ranks, rows, engram.ROW_WORDS
    )
    lead = send.shape[:-1]
    data = lax.bitcast_convert_type(send[..., :quarter], jnp.uint8)  # [.., 64, 4]
    data = data.reshape(*lead, 4, quarter)  # [.., k, w]: byte e = 64 k + w
    data = jnp.swapaxes(data, -1, -2)  # [.., w, k]
    words = lax.bitcast_convert_type(data, I32)  # [.., 64]
    pad = jnp.zeros((*lead, LANES - engram.ROW_WORDS), I32)
    return jnp.concatenate([words, send[..., quarter:], pad], axis=-1)


class TileEngram(engram.Engram):
    """The decode Engram with the gate as the stock's XLA graph computes it
    (``xla_forms``): the row sums (the dot, both mean squares) in XLA's
    order, the means as the sum times ``1 / 5120``, XLA's sigmoid."""

    def _inject_copy(self, residual, keep_rows, j, key_ref, key0, value_ref, value0):
        spec, qk = self.spec, self.refs["qk"]
        rows = spec.padded_rows
        tiles = HIDDEN // LANES

        def terms(k):
            at = pl.multiple_of(k * LANES, LANES)
            cs = pl.ds(j * HIDDEN + at, LANES)
            h = residual[pl.ds(0, rows), cs].astype(F32)
            key = key_ref[:, pl.ds(key0 + at, LANES)].astype(F32)
            q = qk[j : j + 1, pl.ds(at, LANES)]
            kw = qk[HC + j : HC + j + 1, pl.ds(at, LANES)]
            return ((h * q) * kw) * key, h * h, key * key

        dot, hsq, ksq = xla_forms.tile_sums(terms, tiles, xla_forms.BLOCK_TILES)
        inverse = jnp.float32(1.0 / HIDDEN)
        dot = dot * lax.rsqrt(hsq * inverse + spec.eps)
        dot = dot * (lax.rsqrt(ksq * inverse + spec.eps) * jnp.float32(HIDDEN**-0.5))
        gate_input = jnp.sqrt(jnp.maximum(jnp.abs(dot), spec.clamp))
        gate = (
            xla_forms.sigmoid(jnp.where(dot < 0, -gate_input, gate_input)) * keep_rows
        )
        for k in range(tiles):
            cs = pl.ds(j * HIDDEN + k * LANES, LANES)
            h = residual[pl.ds(0, rows), cs].astype(F32)
            value = value_ref[:, pl.ds(value0 + k * LANES, LANES)].astype(F32)
            residual[pl.ds(0, rows), cs] = (h + gate * value).astype(BF16)


def engram_layer(
    spec: PrefillEngramSpec, rank, layer, send, recv, residual, keep, w, s, qk, refs
) -> None:
    """One Engram layer (``layer`` 0: L1, 1: L14) on this rank's stripe.

    ``send`` HBM [ranks, tiles * 3 * tile, 128] int32 (this layer's packed
    rows of this rank's columns, by destination stripe), ``recv`` HBM work
    buffer of the same shape, ``residual`` HBM [rows, 20480] BF16 (updated in
    place), ``keep`` SMEM [rows] int32, ``w`` / ``s`` HBM the packed ``wkv``
    of both layers (``[2, 6144, 25600]`` FP8, ``[2, 200, 128]`` FP32),
    ``qk`` HBM [2, 8, 5120] FP32 (``engram.pack_qk`` per layer)."""
    ex = spec.exchange
    pcol.all_to_all(
        ex, rank, send, recv, {"recv": refs["x_recv"], "send": refs["x_send"]}
    )
    eng_refs = {k: refs[k] for k in TILE_SCRATCH} | {
        k: v for k, v in refs.items() if k.startswith("wkv_")
    }
    eng = TileEngram(spec.engram, eng_refs, rank)
    streams = eng.part_streams(
        w, s, {k[4:]: v for k, v in refs.items() if k.startswith("wkv_")}
    )
    copy = pltpu.make_async_copy(qk.at[layer], refs["qk"], refs["sem"])
    copy.start()
    copy.wait()
    t = spec.tile
    block = spec.cols * t

    @pl.loop(0, spec.tiles)
    def _(u):
        base = pl.multiple_of(u * t, 16)
        rows = pl.ds(pl.multiple_of(u * block, 8), block)
        for src in range(spec.ranks):
            for own, ref in ((False, recv), (True, send)):
                take = (src == rank) if own else (src != rank)

                @pl.when(take)
                def _(ref=ref, src=src):
                    c = pltpu.make_async_copy(
                        ref.at[src, rows], refs["gathered"].at[src], refs["sem"]
                    )
                    c.start()
                    c.wait()

        res = pltpu.make_async_copy(
            residual.at[pl.ds(base, t)], refs["residual"], refs["sem"]
        )
        res.start()
        for r in range(t):
            refs["keep"][r] = keep[base + r]
        eng.dequant(refs["gathered"])
        res.wait()
        eng.project_inject(
            streams, layer, refs["residual"], refs["keep"], started=False
        )
        out = pltpu.make_async_copy(
            refs["residual"], residual.at[pl.ds(base, t)], refs["sem"]
        )
        out.start()
        out.wait()


def engram_call(mesh, spec: PrefillEngramSpec, layer: int | None = None):
    """Over ``mesh``: ``f(count, send, residual, keep, w, s, qk)`` with
    ``count`` int32 [2] (iterations, first layer): iteration ``i`` runs layer
    ``(first + i) % 2`` on the same rows (with a static ``layer``, ``count``
    int32 [1] iterations of that layer); ``send`` [ranks * ranks, tiles * 3 *
    tile, 128] (each rank's :func:`prefill_engram_host.pack_rows` of the
    layer), ``residual`` [ranks * rows, 20480] and ``keep`` [ranks * rows]
    sharded, the weights of both layers replicated -> the residual stripes
    after the layer."""
    (axis,) = mesh.axis_names
    scratch = spec.scratch()
    names = list(scratch)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    ex = spec.exchange

    def kernel(count, send, residual_in, keep, w, s, qk, residual, recv, *rest):
        del residual_in  # aliased to ``residual``
        refs = dict(zip(names, rest))
        rank = lax.axis_index(axis)

        @pl.loop(0, count[0])
        def _(i):
            collectives.barrier(rank, spec.ranks)
            now = layer if layer is not None else lax.rem(count[1] + i, 2)
            engram_layer(spec, rank, now, send, recv, residual, keep, w, s, qk, refs)

    call = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((spec.rows, HC * HIDDEN), BF16),
            jax.ShapeDtypeStruct((spec.ranks, ex.rows, LANES), I32),
        ),
        in_specs=[smem, hbm, hbm, smem, hbm, hbm, hbm],
        out_specs=(hbm, hbm),
        scratch_shapes=[scratch[n] for n in names],
        input_output_aliases={2: 0},
        compiler_params=prefill_build.compiler_params(
            collective_id=collectives.COLLECTIVE_ID,
            vmem_limit_bytes=engram.VMEM_LIMIT,
        ),
        name=f"dsv41_prefill_engram_r{spec.rows}"
        + ("" if layer is None else f"_l{layer}"),
    )

    def local(count, send, residual, keep, w, s, qk):
        send = send.reshape(spec.ranks, ex.rows, LANES)
        return call(count, send, residual, keep, w, s, qk)[0]

    rep = P()
    return prefill_build.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(rep, P(axis), P(axis), P(axis), rep, rep, rep),
            out_specs=P(axis),
            check_vma=False,
        )
    )
