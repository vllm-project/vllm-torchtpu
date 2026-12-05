# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill program's ops of one window size: encoder, decoder, commit.

One window (``prefill_plan.Window``) runs three jitted ops over the host mesh
(one rank per TensorCore; rank ``k`` owns window rows ``[k W / 8, (k + 1) W /
8)``, its stripe):

* :meth:`PrefillOps.encoder`: the embedding rows, layer 0's first boundary,
  then layers 0-19 on every row of the window (the stock's CED encoder) in
  segments: L0, L1 (Engram boundary A), and per index group (L2, L8, L14)
  its source layer (compressor, indexer, record gather) then the layers
  reusing the group's records; L14's boundary A is also an
  Engram one. Then the residual after layer 19 and layer 20's publication
  (records and index keys of every row). Returns the commit's window scratch
  of layers 0-19 and the state of every row for the decoder.
* :meth:`PrefillOps.decoder` (windows with decoder rows): the decoder rows
  move from the window stripes to the decoder stripes (``R / 8`` rows per
  rank of the decoder block), then layers 20-39 on them: per index group
  (L20, L24, .., L36) its indexer and record gather, then the reuse layers;
  the inputs of layers 37-39 (the mean of the residual copies) feed the
  DSpark draft context. Layer 39 contributes only its boundary A (the aux
  input): no later reader sees its attention or FFN output on the prompt
  side. Returns the decoder layers' and draft layers' SWA scratch.
* :meth:`PrefillOps.commit`: the non-communicating commit of the window's
  cache rows into every rank's pool replica.

Each sublayer is its own ``pallas_call`` (v1); every phase call takes int32
[2] (iterations, first layer) and the whole stacked weight family (no weight
slices). The layers run unrolled: the MoE call reads its layer's own
routed-expert arrays, chosen statically (an XLA switch over them inside a
layer loop costs a pipeline drain per call).

Weights (names of :data:`WEIGHTS`; every family stacked on its layer axis):
the embedding and first-boundary tables, the mHC boundaries (``2 l`` = layer
``l``'s boundary A, ``2 l + 1`` its boundary B), the encoder's attention
projections (full copies, layers 0-19, ``prefill_attn.pack_*``), the sinks,
the ratio-2 compressors (L2, L8, L14), layer 20's compressor and attention
norm (the publication), the indexers (L2, L8, L14, L20, L24, .., L36), the
MoE families (``prefill_moe.PrefillMoESpec.shapes``), the Engram layers and
the DSpark context.

Pools: vLLM's pool as bound (``stack.BoundPool``, its banks in place): the
phases address records, key pages, scales and rings by the pool's block
layout over its banks, and the SWA history through the planner's per-layer
page table (``swa_read``) on the banks' 128-row units.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as plan
from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
    prefill_attn,
    prefill_boundary,
    prefill_build,
    prefill_commit,
    prefill_compressor,
    prefill_core,
    prefill_dspark,
    prefill_embed,
    prefill_engram,
    prefill_gather,
    prefill_indexer,
    prefill_moe,
    prefill_moe_tp,
    stack,
)

BF16, F32, I32 = jnp.bfloat16, jnp.float32, jnp.int32
HIDDEN = 5120
COPIES = 4
LANES = 128
TOPK = 512

ENCODER_LAYERS = 20
DECODER_LAYERS = 20
ENGRAM = (1, 14)
SOURCES = (2, 8, 14)  # ratio-2 index groups of the encoder
GROUP = 6  # a ratio-2 index group: its source and the five layers reusing it
DECODER_SOURCES = (20, 24, 28, 32, 36)  # ratio-1 index groups of the decoder
# The encoder indexers' key chunk and logit product (keys): at 128-576K
# visible records a window stripe scores in fewer, wider MXU round trips.
ENCODER_INDEX_KEYS = 8192
AUX = (37, 38, 39)  # their inputs feed the draft context
LAST = 39
INDEX_LAYERS = SOURCES + DECODER_SOURCES  # rows of the indexer families

ATTENTION = ("qa_w", "qa_s", "qa_g", "qb_w", "qb_s", "wa", "sa", "wb", "sb")
# The decoder layers' attention families held per rank (the rest, ``dqa_*``,
# replicated): the stock TP8 head shards stacked over the model's layers
# (layers 20-39 read; the decode program's packing), ``dsb`` each shard's own
# wo_b scale (``prefill_attn.pack_tp8_layer``).
DECODER_RANKED = ("dqb_w", "dqb_s", "dwa", "dsa", "dwb", "dsb", "dsink")
COMPRESSOR2 = ("comp_w2", "comp_norms2", "comp_wk2")
PUBLICATION = ("comp_w1", "comp_norms1", "comp_wk1", "pub_norm")
INDEXER = ("idx_w", "idx_s", "idx_proj")
ENGRAM_W = ("engram_w", "engram_s", "engram_qk")
CONTEXT = (
    "ctx_main_norm",
    "ctx_gamma_kv",
    "ctx_main_w",
    "ctx_main_s",
    "ctx_w",
    "ctx_s",
)


def moe_names(spec: prefill_moe.PrefillMoESpec) -> tuple[str, ...]:
    return tuple(spec.shapes(1))


# Index columns an indexer scores at once when its columns pass VMEM.
INDEX_PIECE = 262_144


@dataclasses.dataclass(frozen=True)
class PrefillSpec:
    """The ops of ``window``-row windows with ``decoder`` decoder-block rows
    (a ``prefill_plan.DECODER_BUCKETS`` size, 0: no decoder op).

    ``block_columns``: entries of each piece's compressed-group block table;
    ``max_position``: the longest prompt a row belongs to (an indexer's
    columns per row: :meth:`max_records` at its ratio); ``pool``: the bound
    pool (one bank).
    ``layers`` < 20 runs the first encoder layers only (reduced tests)."""

    window: int
    pool: stack.BoundPool
    decoder: int = 0
    block_columns: int = 64
    max_position: int = 16384
    ranks: int = 8
    tile: int = 128
    layers: int = ENCODER_LAYERS
    publish: bool = True
    # Synthetic weights: every weight family stacked this deep (the layer
    # index taken modulo it) instead of one entry per layer.
    weight_layers: int | None = None
    # The TP shard each kernel rank holds (the engine's pairing; identity
    # when empty): the routed experts and Engram columns follow it.
    shard_of_rank: tuple[int, ...] = ()
    # MoE router / shared families stacked this deep, and routed-expert
    # operands per op (each op's layers' arrays).
    moe_layers: int | None = None
    expert_layers: int | None = None
    # The DSpark draft layers exist: the decoder op writes their context KV
    # (``prefill_dspark``) and the commit their SWA rows.
    draft: bool = True

    def stacked(self, layers: int) -> int:
        return self.weight_layers or layers

    def max_records(self, ratio: int) -> int:
        """Index columns per row of a ratio-``ratio`` indexer: the records a
        row at the longest position sees (position + 1 over the ratio), in
        whole 16384s; past one indexer piece, in whole pieces (the indexer
        scores in pieces dividing its columns)."""
        records = max(16384, -(-(self.max_position // ratio) // 16384) * 16384)
        if records > INDEX_PIECE:
            records = -(-records // INDEX_PIECE) * INDEX_PIECE
        return records

    def __post_init__(self):
        if self.window % (self.ranks * 128):
            raise ValueError("windows of whole 128-row stripes per rank")
        if self.decoder and self.decoder % (self.ranks * 16):
            raise ValueError("decoder blocks of whole 16-row stripes per rank")

    @property
    def stripe(self) -> int:
        return self.window // self.ranks

    @property
    def decoder_stripe(self) -> int:
        return self.decoder // self.ranks

    def _moe_spec(self, window: int) -> prefill_moe.PrefillMoESpec:
        return prefill_moe_tp.PrefillMoETPSpec(
            window=window, shared=True, shard_of_rank=self.shard_of_rank
        )

    @property
    def moe(self) -> prefill_moe.PrefillMoESpec:
        return self._moe_spec(self.window)

    @property
    def decoder_moe(self) -> prefill_moe.PrefillMoESpec:
        return self._moe_spec(self.decoder)

    def compressor(
        self, ratio: int, source: int, **kw
    ) -> prefill_compressor.PrefillCompressorSpec:
        pool = self.pool
        return prefill_compressor.PrefillCompressorSpec(
            window=self.window,
            ratio=ratio,
            fields=plan.FIELDS,
            block_columns=self.block_columns,
            key_stride=pool.block_rows,
            key_offset=pool.keys[source],
            rec_stride=pool.block_rows,
            rec_offset=pool.records[source],
            ring_offset=pool.rings[source] if ratio == 2 else 0,
            bank_rows=pool.bank_rows,
            **kw,
        )

    def indexer(
        self, ratio: int, source: int, **kw
    ) -> prefill_indexer.PrefillIndexerSpec:
        decoder = kw.get("decoder", False)
        if not decoder:
            kw.setdefault("chunk_keys", ENCODER_INDEX_KEYS)
            kw.setdefault("sub_keys", ENCODER_INDEX_KEYS)
        return prefill_indexer.PrefillIndexerSpec(
            rows=self.decoder_stripe if decoder else self.stripe,
            ratio=ratio,
            fields=plan.FIELDS,
            max_records=self.max_records(ratio),
            key_stride=self.pool.block_rows,
            key_offset=self.pool.keys[source],
            block_columns=self.block_columns,
            bank_rows=self.pool.bank_rows,
            **kw,
        )

    def commit(self) -> prefill_commit.CommitSpec:
        return prefill_commit.CommitSpec(
            window=self.window,
            pool=self.pool,
            block_columns=self.block_columns,
            draft_layers=prefill_commit.DRAFT_LAYERS if self.draft else 0,
        )


def decoder_bq(window: int) -> int:
    """The decoder core's row tile: the stock prefill's for its decoder call
    (TP1, all 64 heads), which runs over the window's token bucket
    (``ced.plan_decoder_replay`` pads the kept rows to it); a head's rows do
    not depend on the other heads, so the shard's 8 heads tile as the stock
    prefill's 64."""
    return prefill_core.stock_bq(window)


def role(layer: int) -> str:
    """``swa`` (layers 0, 1: SWA-only attention), ``source`` (an index
    group's first layer) or ``reuse``."""
    if layer < 2:
        return "swa"
    if layer in SOURCES or layer in DECODER_SOURCES:
        return "source"
    return "reuse"


def gate_rows(g: jax.Array, rows: int) -> jax.Array:
    """One rank's gates in the tile layout ``[tiles, ..., 128]`` (lane = row
    of the tile) -> ``[rows, n]``."""
    tiles = g.shape[0]
    t = rows // tiles
    flat = g.reshape(tiles, -1, g.shape[-1])[..., :t]
    return flat.transpose(0, 2, 1).reshape(rows, -1)


def gate_tiles(rows_: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """Inverse of :func:`gate_rows` into the tile layout ``shape``."""
    tiles, lanes = shape[0], shape[-1]
    t = rows_.shape[0] // tiles
    g = rows_.reshape(tiles, t, -1).transpose(0, 2, 1)
    g = jnp.pad(g, ((0, 0), (0, 0), (0, lanes - t)))
    return g.reshape(shape)


def engram_spec(s: PrefillSpec) -> prefill_engram.PrefillEngramSpec:
    """The Engram layers of ``s``'s window stripes: kernel rank ``r`` holds
    the table columns of shard ``s.shard_of_rank[r]``."""
    rows = s.stripe
    return prefill_engram.PrefillEngramSpec(
        rows=rows, tile=min(128, rows), shard_of_rank=s.shard_of_rank
    )


def placements(s: PrefillSpec) -> dict[str, tuple[int, ...]]:
    """The TP shard each kernel rank holds, per family the ops place by
    shard (identity spelled out): the routed experts of the encoder's and the
    decoder's MoE (the decode program's blobs, read in place), the Engram table
    columns (the host rows), the DSpark context's ``main_proj`` windows. The
    other families are placement-free: replicated (the encoder's full
    attention, shared expert, router, compressors, indexers, mHC, embedding)
    or ranked blocks the kernel reads as its own (the decoder's TP8 heads:
    every operand of a block from one worker, the partials summed)."""
    out = {"moe": s.moe.shard_of_rank, "engram": engram_spec(s).shard_of_rank}
    if s.decoder:
        out["decoder_moe"] = s.decoder_moe.shard_of_rank
        if s.draft:
            out["context"] = context_spec(s).shard_of_rank
    identity = tuple(range(s.ranks))
    return {k: tuple(v) or identity for k, v in out.items()}


def context_spec(s: PrefillSpec) -> prefill_dspark.ContextSpec:
    """The DSpark context update of ``s``'s decoder rows: the stock update
    runs over the decoder stage's padded rows (the stock prefill: the
    window's token bucket); kernel rank ``r`` multiplies the ``main_proj`` window of the
    shard it holds (``s.shard_of_rank``), as the weights are packed."""
    return prefill_dspark.ContextSpec(
        rows=s.decoder,
        tile=min(128, s.decoder),
        stock_rows=s.window,
        shard_of_rank=s.shard_of_rank,
    )


class PrefillOps:
    """The jitted ops of one :class:`PrefillSpec` over ``mesh``."""

    def __init__(self, mesh: Mesh, spec: PrefillSpec):
        self.mesh, self.spec = mesh, spec
        (self.axis,) = mesh.axis_names
        s = spec
        rows = s.stripe
        self.f_embed = prefill_embed.embed_call(
            mesh, prefill_embed.EmbedSpec(rows=rows)
        )
        self.f_first = prefill_boundary.boundary_rows_sharded(mesh, rows, "first")
        self.f_post = prefill_boundary.boundary_rows_sharded(mesh, rows, "post")
        self.f_pre = prefill_boundary.boundary_rows_sharded(mesh, rows, "pre")
        proj = prefill_attn.ProjSpec(rows=rows, tile=s.tile)
        attn_layers = s.stacked(ENCODER_LAYERS)
        # The SWA history pages on the pool's banks (128-row units).
        banks = s.pool.bank_rows
        swa_banks = tuple(n // LANES for n in banks) if len(banks) > 1 else ()
        self.f_swa = prefill_attn.sublayer_call(
            mesh, proj, has_main=False, layers=attn_layers, swa_banks=swa_banks
        ).parts
        main = prefill_attn.sublayer_call(
            mesh, proj, has_main=True, layers=attn_layers, swa_banks=swa_banks
        )
        self.f_main, self.f_split = main.parts, main.split_parts
        boundaries = 2 * s.stacked(stack.LAYERS)
        moe_layers = s.moe_layers or s.stacked(stack.LAYERS)
        # Real weights (not stacked modulo ``weight_layers``): the router and
        # shared families must reach the last layer whose FFN runs.
        last = AUX[1] if s.decoder else s.layers - 1
        if s.weight_layers is None and moe_layers <= last:
            raise ValueError(f"MoE families {moe_layers} deep; layers run to {last}")
        self.moe_layers = moe_layers
        self.f_bnd = prefill_attn.boundaries_call(mesh, rows, boundaries)
        self.f_moe = prefill_moe.prefill_moe_call(mesh, s.moe, moe_layers, 1)
        self.f_eng = prefill_engram.engram_call(mesh, engram_spec(s))
        self.f_comp = [
            prefill_compressor.prefill_compressor_call(mesh, s.compressor(2, k))
            for k in range(len(SOURCES))
        ]
        self.f_idx = [
            prefill_indexer.prefill_indexer_call(mesh, s.indexer(2, k))
            for k in range(len(SOURCES))
        ]
        self.f_pub = prefill_compressor.prefill_compressor_call(
            mesh, s.compressor(1, len(SOURCES), publication=True)
        )
        self.commit_spec = s.commit()
        self._commit = self._commit_call()
        if s.decoder:
            d = s.decoder_stripe
            # Decoder attention families stacked over the model's layers (the
            # decode program's arrays; layers 20-39 read), indexed by layer.
            self.f_dattn = prefill_attn.decoder_call(
                mesh,
                s.decoder,
                has_main=True,
                layers=s.stacked(stack.LAYERS),
                swa_banks=swa_banks,
                bq=decoder_bq(s.window),
            ).parts
            self.f_dbnd = prefill_attn.boundaries_call(mesh, d, boundaries)
            self.f_dpre = prefill_boundary.boundary_rows_sharded(mesh, d, "pre")
            self.f_dmoe = prefill_moe.prefill_moe_call(
                mesh, s.decoder_moe, moe_layers, 1
            )
            # Layer 20 publishes its candidate blocks, 24 .. 36 score them;
            # every rank gets every row's selections (the TP8 core).
            self.f_dpub, self.f_dcon = (
                prefill_indexer.prefill_indexer_call(
                    mesh,
                    s.indexer(1, len(SOURCES), decoder=True, kind=kind, gather=True),
                )
                for kind in ("publish", "consume")
            )
            if s.draft:
                self.ctx_spec = context_spec(s)
                self.f_ctx = prefill_dspark.context_call(mesh, self.ctx_spec)
        self.encoder = jax.jit(self.encoder_op)
        self.decoder = jax.jit(self.decoder_op) if s.decoder else None
        self.commit = jax.jit(self.commit_op, donate_argnums=(1,))

    # -- helpers ------------------------------------------------------------------

    def _stripe(self, a, rows):
        return a.reshape(self.spec.ranks, rows, *a.shape[1:])

    def _flat(self, a):
        return a.reshape(-1, *a.shape[2:])

    def _sharded(self, f, n_in: int, ranked: tuple[int, ...]):
        in_specs = tuple(P(self.axis) if i in ranked else P() for i in range(n_in))
        return prefill_build.jit(
            jax.shard_map(
                f,
                mesh=self.mesh,
                in_specs=in_specs,
                out_specs=P(self.axis),
                check_vma=False,
            )
        )

    def _gather(self, page, offset):
        """Per rank: (sel, meta, piece, win_rec, win_scale, tables, shift,
        *banks, *scale_banks) -> (words [rows, 512, 128], scales [rows, 1,
        512])."""
        nb = len(self.spec.pool.bank_rows)

        def local(sel, meta, piece, win_rec, win_scale, tables, shift, *pool):
            banks, scale_banks = pool[:nb], pool[nb:]
            # The bound pool's record pages as ``prefill_gather`` addresses
            # them: page ``c`` of a block at bank row ``block * block_rows +
            # offset`` (whole pages: ``stack.BoundPool``).
            pages = (tables * self.spec.pool.block_rows + offset) // page
            got = prefill_gather.gather_logical(
                (*banks, win_rec[0]),
                (*scale_banks, win_scale[0].reshape(-1)),
                sel[0],
                meta[0][:, 0],
                meta[0][:, 1],
                piece[0],
                pages,
                shift,
                page=page,
                pool_records=sum(self.spec.pool.bank_rows),
            )
            words, scales = got[0], got[1]
            return words[None], scales[:, None, :][None]

        return self._sharded(local, 7 + 2 * nb, (0, 1, 2, 3, 4))

    def _gather_all(self, page, offset):
        """Every rank gathers the records of every decoder-block row (the TP8
        core runs its heads over all rows): the rank's window copy and its
        copy of every row's selections (``sel_all``), ``(meta, piece)`` of
        all rows (replicated), the pool -> per rank ``(words [R, 512, 128],
        scales [R, 1, 512])``; the operands as :meth:`_gather`'s."""
        nb = len(self.spec.pool.bank_rows)

        def local(win_rec, win_scale, sel, meta, piece, tables, shift, *pool):
            banks, scale_banks = pool[:nb], pool[nb:]
            pages = (tables * self.spec.pool.block_rows + offset) // page
            got = prefill_gather.gather_logical(
                (*banks, win_rec[0]),
                (*scale_banks, win_scale[0].reshape(-1)),
                sel[0],
                meta[:, 0],
                meta[:, 1],
                piece,
                pages,
                shift,
                page=page,
                pool_records=sum(self.spec.pool.bank_rows),
            )
            words, scales = got[0], got[1]
            return words[None], scales[:, None, :][None]

        return self._sharded(local, 7 + 2 * nb, (0, 1, 2))

    def _moe(self, f, spec, w, op: int, layer: int, ctl, valid, x):
        """One MoE layer on its own routed-expert arrays (one operand
        per family: a choice among several inside the kernel costs its
        instruction memory). ``op`` 0: the encoder's expert layers, 1: the
        decoder's (``w``'s lists hold ``expert_layers`` per op, or one op's
        worth for both)."""
        families = [n for n in spec.shapes(1) if n.startswith("x_")]
        e = self.spec.expert_layers or self.spec.stacked(ENCODER_LAYERS)
        count = len(w[families[0]])
        if w["router_w"].shape[0] != self.moe_layers:
            raise ValueError(
                f"router stacked {w['router_w'].shape[0]} deep, spec {self.moe_layers}"
            )
        if self.spec.weight_layers is None and count < (op + 1) * e:
            raise ValueError(f"{count} routed-expert layers; op {op} reads {e} more")
        base = op * e if count > e else 0
        first = DECODER_SOURCES[0] if op else 0
        i = base + (layer - first) % min(e, count)
        chosen = {n: [w[n][i]] for n in families}
        return f(ctl, valid, x, *prefill_moe.weight_operands(spec, {**w, **chosen}))

    def _own_rows(self, a, rows):
        """Each rank's copy of all decoder-block rows ``[ranks, R, ...]`` ->
        its stripe ``[ranks, R / 8, ...]``."""
        axis = self.axis

        def local(v):
            first = lax.axis_index(axis) * rows
            return lax.dynamic_slice_in_dim(v[0], first, rows, 0)[None]

        return self._sharded(local, 1, (0,))(a)

    # -- encoder ------------------------------------------------------------------

    def encoder_op(
        self,
        w: Mapping[str, Any],
        t: Mapping[str, Any],
        pool: Mapping[str, Any],
        dep=None,
    ):
        """``w`` weights, ``t`` the window's tables (:func:`window_tables`),
        ``pool`` the bound pool (``banks``: its int32 [rows, 128] banks,
        ``scale_banks``: their FP32 [rows] scales) -> dict:
        ``win_swa`` [ranks, 20, SLOTS, 128, 512] (each rank's pieces), the
        sources' ``win_rec{s}`` / ``win_scale{s}`` / ``win_key{s}`` /
        ``win_ring{s}``, the decoder's ``res`` / ``x`` / ``pre`` / ``post`` /
        ``comb`` (window stripes, after layer 19's FFN). ``dep`` (int32
        scalar, 0) joins every call's count operand (device-loop timing)."""
        s, rows, ranks = self.spec, self.spec.stripe, self.spec.ranks
        dep = jnp.int32(0) if dep is None else dep

        def count(first):
            return jnp.stack([1 + dep, first + dep]).astype(I32)

        def stripe(a):
            return self._stripe(a, rows)

        emb, first_rows = self.f_embed(t["ids"] + dep, w["embed"], w["first_table"])
        res, value, *gates = self.f_first(
            count(0), stripe(emb), stripe(first_rows), w["mhc_params"]
        )
        x = None
        out: dict[str, Any] = {}
        swa_rows = jnp.zeros((ranks, ENCODER_LAYERS, plan.SLOTS, 128, 512), BF16)

        def keep_swa(buf, layer, win_swa):
            # Every rank holds each piece's block (the attention call copies
            # it to all ranks).
            return lax.dynamic_update_slice_in_dim(buf, win_swa[:, None], layer, axis=1)

        def layer_step(layer, r, res, x, gates, group, buf):
            g_pre, g_post, g_comb = gates
            v = value
            if x is not None:
                if isinstance(layer, int) and layer in ENGRAM:
                    e = ENGRAM.index(layer)
                    (res,) = self.f_post(count(0), x, res, g_post, g_comb)
                    res = stripe(
                        self.f_eng(
                            count(e),
                            t["engram_send"][e],
                            self._flat(res),
                            t["keep"],
                            *(w[n] for n in ENGRAM_W),
                        )
                    )
                    v, g_pre, g_post, g_comb = self.f_pre(
                        count(2 * layer), res, g_pre, w["mhc_fn"], w["mhc_params"]
                    )
                else:
                    res, v, g_pre, g_post, g_comb = self.f_bnd(
                        count(2 * layer),
                        x,
                        res,
                        g_pre,
                        g_post,
                        g_comb,
                        w["mhc_fn"],
                        w["mhc_params"],
                    )
            attn, group, win_swa = self._encoder_attention(
                layer, r, v, w, t, pool, group, count
            )
            buf = keep_swa(buf, layer, win_swa)
            res, v, g_pre, g_post, g_comb = self.f_bnd(
                count(2 * layer + 1),
                attn,
                res,
                g_pre,
                g_post,
                g_comb,
                w["mhc_fn"],
                w["mhc_params"],
            )
            y, routes, route_w = self._moe(
                self.f_moe, s.moe, w, 0, layer, count(layer), t["valid"], self._flat(v)
            )
            return res, stripe(y), (g_pre, g_post, g_comb), group, buf

        group = None
        layer = 0
        while layer < s.layers:
            r = role(layer)
            if r == "source":
                group = None
            res, x, gates, group, swa_rows = layer_step(
                layer, r, res, x, gates, group, swa_rows
            )
            if r == "source":
                k = SOURCES.index(layer)
                out.update(
                    {f"win_{n}{k}": group[n] for n in ("rec", "scale", "key", "ring")}
                )
            end = min(layer + GROUP, s.layers) if r == "source" else layer + 1
            for i in range(layer + 1, end):
                res, x, gates, _, swa_rows = layer_step(
                    i, "reuse", res, x, gates, group, swa_rows
                )
            layer = end
        out["win_swa"] = swa_rows
        # The stock CED encoder ends with layer 19's FFN post (the separate
        # post kernel, ``mhc.Mhc.post``); layer 20's publication and the
        # decoder's standalone pre read those copies, with layer 19's FFN
        # pre-mix as the incoming pre.
        (res,) = self.f_post(count(0), x, res, gates[1], gates[2])
        out.update(res=res, pre=gates[0])
        if s.publish and s.layers == ENCODER_LAYERS:
            # Layer 20's records and keys of every row.
            pre_rows = (
                gates[0].transpose(0, 1, 3, 2).reshape(ranks * rows, -1)[:, :COPIES]
            )
            pub = self.f_pub(
                count(0),
                t["desc"],
                t["blocks"],
                self._flat(res),
                t["rope_comp"],
                *(w[n] for n in PUBLICATION[:3]),
                *pool["banks"],
                *pool["scale_banks"],
                pre_rows,
                w["pub_norm"],
            )
            k = len(SOURCES)
            out.update(
                {f"win_rec{k}": pub[0], f"win_scale{k}": pub[1], f"win_key{k}": pub[3]}
            )
        return out

    def _index_group(self, layer, value, qr, rope, w, t, pool, count) -> dict:
        """A source layer's compressor, indexer and record gather -> the
        index group its layers read (records, counts, window caches)."""
        s, rows = self.spec, self.spec.stripe
        k = SOURCES.index(layer)
        # A record's RoPE sits at its group's first position (``rope_comp2``).
        comp = self.f_comp[k](
            count(k),
            t["desc"],
            t["blocks"],
            self._flat(value),
            t["rope_comp2"],
            *(w[n] for n in COMPRESSOR2),
            *pool["banks"],
            *pool["scale_banks"],
        )
        win_rec, win_scale, _, win_key, win_ring = comp
        sel, meta = self.f_idx[k](
            count(k),
            t["desc"],
            t["blocks"],
            self._flat(qr),
            self._flat(value),
            rope,
            *(w[n] for n in INDEXER),
            *pool["banks"],
            win_key,
        )
        words, scales = self._gather(page=128, offset=s.pool.records[k])(
            self._stripe(sel, rows),
            self._stripe(meta, rows),
            t["row_slots"],
            self._stripe(win_rec, s.window // 2),
            self._stripe(win_scale, -1),
            t["blocks2d"],
            t["shift2"],
            *pool["banks"],
            *pool["scale_banks"],
        )
        return {
            "words": words,
            "scales": scales,
            "counts": self._stripe(meta, rows)[..., 0],
            "rec": win_rec,
            "scale": win_scale,
            "key": win_key,
            "ring": win_ring,
        }

    def _encoder_attention(self, layer, r, value, w, t, pool, group, count):
        """One encoder layer's attention sublayer -> (output, group, the
        commit's SWA rows of the pieces ending on each rank)."""
        s, rows = self.spec, self.spec.stripe
        f_in, f_core, f_out = self.f_swa if r == "swa" else self.f_main
        rope = t["rope_swa"] if r == "swa" else t["rope_comp"]
        attn_w = [w[n] for n in ATTENTION]
        steps = count(layer)
        rope_rows = self._stripe(rope, rows)
        pages = [b.reshape(-1, LANES, LANES) for b in pool["banks"]]
        if r == "source":
            # Q-A|KV, then the compressor, indexer and record gather beside
            # Q-B.
            f_qa, f_qb = self.f_split
            qr, kv, win_swa, kvw, qrq, qrf = f_qa(
                steps, t["meta"], value, rope_rows, t["swa_read"], *pages, *attn_w[:3]
            )
            group = self._index_group(layer, value, qr, rope, w, t, pool, count)
            (q,) = f_qb(steps, qrq, qrf, rope_rows, *attn_w[3:5])
        else:
            qr, kv, q, win_swa, kvw = f_in(
                steps, t["meta"], value, rope_rows, t["swa_read"], *pages, *attn_w[:5]
            )
        if r == "swa":
            ranks = s.ranks
            words = jnp.zeros((ranks, 8, LANES), I32)
            scales = jnp.zeros((ranks, 1, LANES), F32)
            counts = jnp.zeros((ranks, rows), I32)
        else:
            words, scales, counts = group["words"], group["scales"], group["counts"]
        sink = lax.dynamic_index_in_dim(w["sink"], layer, keepdims=False)
        # The core also sends this rank's commit blocks to every rank:
        # ``win_swa`` after it holds every piece's.
        o, win_swa = f_core(
            steps,
            t["tiles"],
            counts,
            q,
            words,
            scales,
            kvw,
            rope_rows,
            t["meta"],
            win_swa,
            sink,
        )
        out, _ = f_out(steps, o, *attn_w[5:])
        return out, group, win_swa

    # -- decoder ------------------------------------------------------------------

    def decoder_op(self, enc: Mapping[str, Any], w, t, pool, dep=None):
        """The decoder op: ``enc`` the encoder's outputs, ``t`` the window's
        tables -> dict: ``win_swa`` [ranks, 20, SLOTS, 128, 512] (decoder
        layers, each rank's pieces), ``ctx`` the draft context rows
        (``prefill_dspark``) of every rank."""
        s, ranks = self.spec, self.spec.ranks
        d = s.decoder_stripe
        dep = jnp.int32(0) if dep is None else dep

        def count(first):
            return jnp.stack([1 + dep, first + dep]).astype(I32)

        def stripe(a):
            return self._stripe(a, d)

        first = DECODER_SOURCES[0]
        res, pre = self._handoff()(t["send"], t["source"], enc["res"], enc["pre"])
        # Layer 20's boundary A: the standalone pre on the handed-off copies
        # (the stock CED decoder stage starts without a fused post).
        value, *gates = self.f_dpre(
            count(2 * first), res, pre, w["mhc_fn"], w["mhc_params"]
        )
        aux = []
        swa_rows = jnp.zeros((ranks, DECODER_LAYERS, plan.SLOTS, 128, 512), BF16)
        # The SWA history pages (by layer): a piece whose decoder rows began
        # in an earlier chunk reads those rows from the pool.
        pages = [b.reshape(-1, LANES, LANES) for b in pool["banks"]]
        rec = enc[f"win_rec{len(SOURCES)}"]
        rec_scale = enc[f"win_scale{len(SOURCES)}"]
        key = enc[f"win_key{len(SOURCES)}"]
        published: dict[str, Any] = {}

        def layer_step(layer, res, x, gates, group, buf, source):
            g_pre, g_post, g_comb = gates
            if x is None:  # layer 20: boundary A ran on the hand-off
                v = value
            else:
                res, v, g_pre, g_post, g_comb = self.f_dbnd(
                    count(2 * layer),
                    x,
                    res,
                    g_pre,
                    g_post,
                    g_comb,
                    w["mhc_fn"],
                    w["mhc_params"],
                )
            if isinstance(layer, int) and layer in AUX:
                aux.append(res.reshape(ranks, d, COPIES, HIDDEN).astype(F32).mean(2))
            steps = count(layer)
            f_in, f_core, f_out = self.f_dattn
            _, qr, kv, q, win_swa, kvw = f_in(
                steps,
                v,
                w["dqb_w"],
                w["dqb_s"],
                t["dec_meta"],
                t["dec_rope"],
                t["swa_read"],
                *pages,
                w["dqa_w"],
                w["dqa_s"],
                w["dqa_g"],
            )
            buf = lax.dynamic_update_slice_in_dim(
                buf, win_swa[:, None], layer - DECODER_SOURCES[0], axis=1
            )
            if isinstance(layer, int) and layer == LAST:
                # Layer 39: only its SWA rows (and its input's aux) are read.
                return res, x, (g_pre, g_post, g_comb), group, buf
            if source:
                k = INDEX_LAYERS.index(layer)
                qr_own = self._own_rows(qr, d)
                operands = (
                    count(k),
                    t["desc"],
                    t["blocks"],
                    self._flat(qr_own),
                    self._flat(v),
                    t["dec_rope_own"],
                    *(w[n] for n in INDEXER),
                    *pool["banks"],
                    key,
                )
                if layer == DECODER_SOURCES[0]:
                    sel, meta, sel_all, candidates, mask = self.f_dpub(*operands)
                    published["mask"] = mask
                else:
                    sel, meta, sel_all = self.f_dcon(*operands, published["mask"])
                words, scales = self._gather_all(
                    page=256, offset=s.pool.records[len(SOURCES)]
                )(
                    self._stripe(rec, s.window),
                    self._stripe(rec_scale, -1),
                    self._stripe(sel_all, s.decoder),
                    meta,
                    t["dec_slots_all"],
                    t["blocks2d"],
                    t["shift1"],
                    *pool["banks"],
                    *pool["scale_banks"],
                )
                group = (words, scales, meta[:, 0])
            words, scales, counts = group
            sink = lax.dynamic_index_in_dim(
                w["dsink"], layer % s.stacked(stack.LAYERS), axis=1, keepdims=False
            )
            (o,) = f_core(
                steps,
                q,
                words,
                scales,
                kvw,
                sink,
                t["dec_tiles"],
                counts,
                t["dec_rope"],
            )
            attn, y_attn, _, _, _ = f_out(
                steps, o, w["dwa"], w["dsa"], w["dwb"], w["dsb"]
            )
            res, v, g_pre, g_post, g_comb = self.f_dbnd(
                count(2 * layer + 1),
                attn,
                res,
                g_pre,
                g_post,
                g_comb,
                w["mhc_fn"],
                w["mhc_params"],
            )
            y, routes, route_w = self._moe(
                self.f_dmoe,
                s.decoder_moe,
                w,
                1,
                layer,
                count(layer),
                t["dec_valid"],
                self._flat(v),
            )
            return res, stripe(y), (g_pre, g_post, g_comb), group, buf

        group, x = None, None
        for leader in DECODER_SOURCES:
            res, x, gates, group, swa_rows = layer_step(
                leader, res, x, gates, group, swa_rows, True
            )
            last = leader + 3 if leader < DECODER_SOURCES[-1] else AUX[1]
            for layer in range(leader + 1, last + 1):
                res, x, gates, group, swa_rows = layer_step(
                    layer, res, x, gates, group, swa_rows, False
                )
        res, x, gates, group, swa_rows = layer_step(
            LAST, res, x, gates, group, swa_rows, False
        )
        if not s.draft:
            return {"win_swa": swa_rows}
        features = jnp.concatenate([a.reshape(s.decoder, HIDDEN) for a in aux], axis=1)
        ctx = self.f_ctx(
            count(0)[:1], features.astype(BF16), t["ctx_rope"], *(w[n] for n in CONTEXT)
        )
        rows_ = ctx.reshape(ranks, prefill_dspark.LAYERS, s.decoder, -1)
        draft = jax.vmap(prefill_dspark.ring_rows, in_axes=(0, None, None, None))(
            rows_, t["dec_slots_all"], t["dec_positions"], t["draft_first"]
        )
        return {"win_swa": swa_rows, "draft_swa": draft}

    def _handoff(self):
        """``f(send, source, res, pre)``: the residual copies after layer 19
        and layer 19's FFN pre-mix of the encoder's window stripe -> the same
        of the decoder stripes (one all-to-all of per-destination row buffers;
        each decoder row has one source)."""
        s = self.spec
        ranks, s_rows, d_rows = s.ranks, s.stripe, s.decoder_stripe
        pre_shape = prefill_boundary.gate_shapes(d_rows)["pre"]
        axis = self.axis

        def local(send, source, res, pre):
            idx, src = send[0], source[0]
            outs = []
            for a in (res[0], gate_rows(pre[0], s_rows)):
                buf = jnp.take(a, jnp.maximum(idx, 0), axis=0)
                buf = jnp.where((idx >= 0)[..., None], buf, jnp.zeros((), a.dtype))
                got = lax.all_to_all(buf, axis, 0, 0, tiled=True)
                o = got[0]
                for k in range(1, ranks):
                    o = jnp.where((src == k)[:, None], got[k], o)
                outs.append(o)
            res_d, pre_d = outs
            return res_d[None], gate_tiles(pre_d, pre_shape)[None]

        return self._sharded(local, 4, tuple(range(4)))

    # -- commit -------------------------------------------------------------------

    def _commit_call(self) -> Callable:
        spec = self.commit_spec
        kernel = prefill_commit.commit_kernel(spec)
        n_scalars = len(spec.scalar_shapes())
        n_pool = len(spec.pool_shapes())
        n_hand = len(spec.handoff_shapes())

        # Pools are replicated arrays (one replica per rank, written by its
        # rank); handoffs are per rank.
        def local(*args):
            scalars = args[:n_scalars]
            pools = args[n_scalars : n_scalars + n_pool]
            hand = [a[0] for a in args[n_scalars + n_pool :]]
            return tuple(kernel(*scalars, *pools, *hand))

        in_specs = (P(),) * (n_scalars + n_pool) + (P(self.axis),) * n_hand
        return jax.shard_map(
            local, mesh=self.mesh, in_specs=in_specs, out_specs=P(), check_vma=False
        )

    def commit_op(self, t, pools, enc, dec=None):
        """The pool after the window: ``pools`` the commit's pool banks
        (:meth:`CommitSpec.pool_shapes` order, replicated arrays: every rank
        writes its replica), ``enc`` / ``dec`` the encoder's and decoder's
        scratch."""
        hand = self._commit_handoffs(enc, dec)
        scalars = [t["desc"], t["swa_write"], t["draft_write"], t["blocks"]]
        hand_list = [hand[n] for n in self.commit_spec.handoff_shapes()]
        return self._commit(*scalars, *pools, *hand_list)

    def _commit_handoffs(self, enc, dec=None) -> dict:
        """The commit's window scratch (:meth:`CommitSpec.handoff_shapes`)
        of every rank, stacked by rank."""
        ranks = self.spec.ranks
        spec = self.commit_spec
        win_swa = enc["win_swa"]
        if dec is not None:
            win_swa = jnp.concatenate([win_swa, dec["win_swa"]], axis=1)
        else:
            win_swa = jnp.concatenate([win_swa, jnp.zeros_like(win_swa)], axis=1)
        hand = {"win_swa": win_swa}
        if "draft_swa" in spec.handoff_shapes():
            draft = dec["draft_swa"] if dec is not None and "draft_swa" in dec else None
            shape = (ranks, *spec.handoff_shapes()["draft_swa"][0])
            hand["draft_swa"] = draft if draft is not None else jnp.zeros(shape, BF16)
        for k in range(len(prefill_commit.RATIOS)):
            hand[f"win_rec{k}"] = self._stripe(enc[f"win_rec{k}"], -1)
            want = spec.handoff_shapes()[f"win_key{k}"][0]
            hand[f"win_key{k}"] = enc[f"win_key{k}"].reshape(ranks, *want)
        hand["win_ring"] = jnp.stack(
            [
                enc[f"win_ring{k}"].reshape(
                    ranks, *spec.handoff_shapes()["win_ring"][0][1:]
                )
                for k in range(len(SOURCES))
            ],
            axis=1,
        )
        return hand


__all__ = [
    "AUX",
    "DECODER_SOURCES",
    "ENGRAM",
    "PrefillOps",
    "PrefillSpec",
    "SOURCES",
    "context_spec",
    "engram_spec",
    "gate_rows",
    "gate_tiles",
    "placements",
    "role",
]
