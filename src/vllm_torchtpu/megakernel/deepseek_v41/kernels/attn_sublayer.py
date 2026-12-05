# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The attention sublayer of one decode layer on one rank, composed of the
three phases: the input chain (``attn_input``), the attention core
(``attn_core``) and the grouped output projection with the sublayer
all-reduce (``attn_output``). The core runs the rank's eight heads of every
row ("tp8") or all 64 heads of the rows of the requests the rank owns
("dp8", attention DP; the two exchanges are ``attn_exchange``). "own" (full
DP) runs the whole sublayer of the rank's own requests with full weights and
no collectives: q_b of all heads, every wo_a group and the whole wo_b
(``attn_output.OwnerProjection``), the stock TP1 numerics.

Weight streams are prefetched across the phases: the next layer's input-chain
chunks just before the all-reduce, the output projection's chunks at the
layer's start (up to 96 rows: the DMA queue never idles behind the input
chain's tail) or when the core starts. Activations stay in VMEM: ``x`` [rows,
5120] BF16 in, the reduced [live, 5120] out; this step's SWA rows ``kv``
[rows, 512] (BF16 values in FP32) are left in VMEM for the commit ("own":
the rank's rows only, which is all its core reads: a request's rows share
one owner).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
    attn_core,
    attn_exchange,
    attn_input,
    attn_output,
    collectives,
    dense,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.common import round_up

BF16, F32 = jnp.bfloat16, jnp.float32
HIDDEN = 5120
HEADS = 8
VMEM_LIMIT = 62 << 20
LARGE = 96  # rows above which the weight rings are shallower
HUGE = 256


MODES = ("tp8", "dp8", "own")


def _fill(ref, value, limit: int = 4 << 10) -> None:
    """``ref[...] = value`` in pieces of about ``limit`` bytes (whole row
    tiles of 2-D buffers, leading indices above), so no whole-buffer constant
    is built."""
    shape, size = ref.shape, jnp.dtype(ref.dtype).itemsize
    tile = 32 // size  # rows per memory tile: 8 (32-bit), 16, 32 (8-bit)
    small = len(shape) < 2 or math.prod(shape) * size <= limit
    if small or (len(shape) == 2 and shape[0] % tile):
        ref[...] = jnp.full(shape, value, ref.dtype)
        return
    if len(shape) == 2:
        rows = math.gcd(shape[0], max(tile, limit // (shape[1] * size) // tile * tile))

        @pl.loop(0, shape[0] // rows)
        def _(i):
            at = pl.ds(pl.multiple_of(i * rows, rows), rows)
            ref[at, :] = jnp.full((rows, shape[1]), value, ref.dtype)

        return

    @pl.loop(0, shape[0])
    def _(i):
        _fill(ref.at[i], value, limit)


@dataclasses.dataclass(frozen=True)
class SublayerSpec:
    """``live`` rows (``group`` per request) of one layer kind: compress
    ``ratio`` and the records' ``source`` (see ``attn_core.CoreSpec``).

    ``mode`` "tp8": every rank attends every row with its eight heads. "dp8"
    (attention DP): request ``b``'s rows go to rank ``b % ranks``, which
    attends them with all 64 heads: queries reach the owner by an all-to-all
    after q_b, outputs return to the o_group owners by a second one before
    wo_a. The input chain and the output projection are the same in both.

    "own" (full DP): the sublayer runs on the rank's own requests only
    (``live`` its rows, every input and scalar in its own row order: the
    caller picks them) with full weights: q_a|kv_a, q_b (64 heads), the
    64-head core, every wo_a group and the whole wo_b, as stock TP1; no
    collectives. The new SWA rows (``kv``) are the rank's rows."""

    live: int
    group: int = 1
    ratio: int = 2
    source: str = "pool"
    keep: bool = False
    main_page: int = 128
    swa_columns: int = 8
    main_columns: int = 64
    interleave: int = 4
    scale_table: int = 128
    mode: str = "tp8"
    stream_outputs: bool = True  # dp8: outputs leave per core bundle
    # Pool layers: this step's records from the compressor's handoff rows
    # (attn_core.CoreSpec.new_records; the selections are then logical ids).
    new_records: bool = False
    ranks: int = 8

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

    @property
    def dp(self) -> bool:
        return self.mode == "dp8"

    @property
    def own(self) -> bool:
        return self.mode == "own"

    @property
    def early_output(self) -> bool:
        """Issue wo_a / wo_b at the layer's start (behind the core's first
        windows), not after the input chain: with whole projections nothing
        of the input chain is refilled behind them (own: q_a|kv_a whole, q_b
        refills on its own ring)."""
        return self.whole_projections or self.own

    @property
    def requests(self) -> int:
        return -(-self.live // self.group)

    @property
    def exchange(self) -> attn_exchange.ExchangeSpec:
        """The attention-DP exchanges (``dp8``)."""
        return attn_exchange.ExchangeSpec(self.requests, self.group, self.ranks)

    @property
    def core(self) -> attn_core.CoreSpec:
        if self.dp:
            rows, heads, owners = self.exchange.rows, HEADS * self.ranks, self.ranks
        elif self.own:
            rows, heads, owners = self.requests * self.group, HEADS * self.ranks, 1
        else:
            rows, heads, owners = self.requests * self.group, HEADS, 1
        inter = math.gcd(self.interleave, rows) if self.group == 1 else 1
        patch = self.new_records and self.source == "pool" and self.ratio > 0
        return attn_core.CoreSpec(
            rows=rows,
            group=self.group,
            heads=heads,
            ratio=self.ratio,
            main_page=self.main_page,
            swa_columns=self.swa_columns,
            main_columns=self.main_columns,
            source=self.source,
            keep=self.keep,
            interleave=inter,
            scale_table=self.scale_table,
            owners=owners,
            global_rows=self.requests * self.group if self.dp else None,
            new_records=patch,
            resolve="logical" if patch else "physical",
        )

    @property
    def rows(self) -> int:
        """Rows of the dense phases (BF16 tiles)."""
        return round_up(self.requests * self.group, 16)

    @property
    def whole_projections(self) -> bool:
        """Up to LARGE rows each projection streams as one chunk: its weights
        are prefetched a phase ahead, and a product per chunk costs more in
        matmul starts and epilogues than chunking saves in overlap."""
        return self.rows <= LARGE

    @property
    def input(self) -> attn_input.InputSpec:
        if self.own:  # q_b of all 64 heads (40 MiB) streams in 1024 columns
            return attn_input.InputSpec(
                rows=self.rows,
                heads=HEADS * self.ranks,
                qa_chunk=attn_input.Q_LORA + attn_core.HEAD_DIM,
                qb_chunk=1024,
                qb_depth=4,
            )
        if self.whole_projections:
            return attn_input.InputSpec(
                rows=self.rows,
                heads=HEADS,
                qa_chunk=attn_input.Q_LORA + attn_core.HEAD_DIM,
                qb_chunk=HEADS * attn_core.HEAD_DIM,
            )
        # Above LARGE rows the projections are MXU-bound: shallower rings (dp8
        # above HUGE rows gives one Q-A|KV-A slot to its 64-head core).
        depth = 3 if self.dp and self.rows > HUGE else 4
        return attn_input.InputSpec(rows=self.rows, heads=HEADS, qa_depth=depth)

    @property
    def output(self) -> attn_output.OutputSpec | attn_output.OwnerOutputSpec:
        if self.own:
            return attn_output.OwnerOutputSpec(rows=self.rows, live=self.live)
        if self.whole_projections:
            return attn_output.OutputSpec(
                rows=self.rows,
                live=self.live,
                ranks=self.ranks,
                wo_a_chunk=attn_output.O_LORA,
                wo_b_chunk=HIDDEN,
            )
        return attn_output.OutputSpec(rows=self.rows, live=self.live, ranks=self.ranks)

    @property
    def exchange_streams(self) -> bool:
        """dp8: whether the outputs leave per core bundle."""
        rows = self.core.bundle_rows
        return self.stream_outputs and rows % 2 == 0 and self.exchange.rows > rows

    def scratch(self) -> dict[str, Any]:
        """Kernel-lifetime scratch: weight rings, all-reduce (and DP exchange)
        inboxes, the core (its first windows are fetched before the input
        chain) and the activations that cross phases. The rest is
        :meth:`scoped`."""
        refs: dict[str, Any] = {}
        refs |= {"in_" + k: v for k, v in self.input.scratch(scoped=False).items()}
        refs |= {"core_" + k: v for k, v in self.core.scratch().items()}
        refs |= {"out_" + k: v for k, v in self.output.scratch(scoped=False).items()}
        rows = self.rows
        refs |= {
            "qr": pltpu.VMEM((rows, attn_input.Q_LORA), BF16),
            "kv": pltpu.VMEM((rows, attn_core.HEAD_DIM), F32),
        }
        if self.dp:
            refs |= {"x2x_" + k: v for k, v in self.exchange.scratch().items()}
        else:
            heads = self.core.heads
            refs["attn"] = pltpu.VMEM((rows, heads, attn_core.HEAD_DIM), BF16)
        return refs

    def scoped(self) -> dict[str, dict[str, Any]]:
        """Scratch of the scopes. TP8: ``q`` (input chain to core) holding
        ``input``, then ``output``. DP: ``q_send`` (input chain and query
        exchange) holding ``input``, then ``q_own`` (core) holding
        ``attn_own`` (holding ``o_send``), then ``output`` (reading the
        output inbox through ``stage``)."""
        head = attn_core.HEAD_DIM
        scopes = {
            "input": self.input.scratch(scoped=True),
            "output": self.output.scratch(scoped=True),
        }
        if not self.dp:
            heads = self.core.heads
            scopes["q"] = {"q": pltpu.VMEM((self.rows, heads, head), BF16)}
            return scopes
        ex = self.exchange
        # Streamed outputs leave per core bundle: rings of two bundles.
        ring = 2 * self.core.bundle_rows if self.exchange_streams else None
        scopes["q_own"] = {"q_own": ex.owned()}
        scopes["q_send"] = {"q_send": ex.chunks()}
        scopes["attn_own"] = {"attn_own": ex.owned(ring)}
        scopes["o_send"] = {"o_send": ex.chunks(ring)}
        # Phase 3 reads the output inbox one row block at a time.
        stage = min(self.rows, dense.QUANT_BLOCK)
        scopes["output"] = scopes["output"] | {
            "stage": pltpu.VMEM((stage, HEADS, head), BF16)
        }
        return scopes

    def vmem_bytes(self) -> int:
        """Kernel-lifetime scratch plus the largest nest of scopes (BF16 tile
        padding counted)."""

        def size(refs):
            total = 0
            for name, ref in refs.items():
                if name.endswith("_sem"):
                    continue
                shape = list(ref.shape)
                if len(shape) >= 2 and jnp.dtype(ref.dtype).itemsize == 2:
                    shape[-2] = round_up(shape[-2], 16)  # BF16 tiles
                total += math.prod(shape) * jnp.dtype(ref.dtype).itemsize
            return total

        sc = {k: size(v) for k, v in self.scoped().items()}
        if self.dp:
            peak = max(
                sc["q_send"] + sc["input"],
                sc["q_own"] + sc["attn_own"] + sc["o_send"],
                sc["output"],
            )
        else:
            peak = max(sc["q"] + sc["input"], sc["output"])
        return size(self.scratch()) + peak


class AttentionSublayer:
    """The sublayer of ``spec``: ``weights`` (HBM refs: ``qa_w``, ``qa_s``,
    ``qb_w``, ``qb_s``, ``wa``, ``sa``, ``wb``, ``sb``), the core's scalars
    and cache refs, scratch ``refs`` and this rank's index."""

    def __init__(self, spec: SublayerSpec, weights, scalars, caches, refs, rank):
        self.spec, self.refs = spec, refs

        def sub(prefix):
            return {
                k[len(prefix) :]: v for k, v in refs.items() if k.startswith(prefix)
            }

        self.input = attn_input.AttentionInput(spec.input, weights, sub("in_"))
        self.core = attn_core.AttentionCore(
            spec.core, sub("core_"), scalars, caches, rank=rank
        )
        ospec = spec.output
        self.output: attn_output.OwnerProjection | attn_output.OutputProjection
        if isinstance(ospec, attn_output.OwnerOutputSpec):
            self.output = attn_output.OwnerProjection(ospec, weights, sub("out_"))
        else:
            self.output = attn_output.OutputProjection(
                ospec, weights, sub("out_"), rank
            )
        self.exchange = (
            attn_exchange.AttentionExchange(spec.exchange, sub("x2x_"), rank)
            if spec.dp
            else None
        )
        self.debug_q = None
        # Test only: fill the core's scratch and every scope with NaN (FP)
        # and all-ones (integer) bits on entry, as stale VMEM may hold.
        self.poison = False

    def _poison(self, refs: dict) -> None:
        if not self.poison:
            return
        for name, ref in refs.items():
            if name.endswith("sem"):
                continue
            if jnp.issubdtype(ref.dtype, jnp.floating):
                _fill(ref, jnp.nan)
            elif jnp.issubdtype(ref.dtype, jnp.integer):
                _fill(ref, -1)

    def positions(self, call):
        return self.input.positions(call), self.output.positions(call)

    def start(self, layer, bases) -> None:
        self.input.start(layer, bases)

    def __call__(
        self,
        x,
        layer,
        rope_rows,
        gamma_q,
        gamma_kv,
        sink,
        lanes,
        out,
        slot,
        call,
        next_layer,
    ):
        """One layer: ``x`` [rows, 5120] BF16 -> ``out`` [live, 5120]; ``call``
        counts this chain's sublayers (ring positions), ``slot`` alternates
        the all-reduce inboxes. Expects :meth:`start` for this layer.
        ``sink`` [heads, 1] is the core's heads (all 64 under DP); ``lanes``
        and the core's ``counts`` / ``records`` are the core's own rows."""
        refs, scopes = self.refs, self.spec.scoped()
        in_bases, out_bases = self.positions(call)
        next_in = self.input.positions(call + 1)
        # The core's first windows (and kept rows) do not depend on this layer.
        kept = self.spec.core.source == "gathered"
        self._poison(self.core.refs)
        self._poison({k: refs[k] for k in ("qr", "kv", "attn") if k in refs})
        self.core.prefetch(records=kept)
        early = self.spec.early_output
        if early:
            self.output.start(layer, out_bases)

        def input_chain(q_out):
            def body(*scoped):
                bound = dict(zip(scopes["input"], scoped))
                self._poison(bound)
                self.input.bind(bound)
                self.input(
                    x,
                    layer,
                    rope_rows,
                    gamma_q,
                    gamma_kv,
                    refs["qr"],
                    refs["kv"],
                    q_out,
                    bases=in_bases,
                )

            pl.run_scoped(body, *scopes["input"].values())

        def projection(attn):
            def body(*scoped):
                bound = dict(zip(scopes["output"], scoped))
                self._poison(bound)
                self.output.bind(bound)

                def prefetch():
                    self.input.start(next_layer, next_in)

                output = self.output
                if isinstance(output, attn_output.OwnerProjection):
                    output(attn, layer, out, call=call, before_wo_b=prefetch)
                    return
                output(
                    attn(bound) if callable(attn) else attn,
                    layer,
                    out,
                    slot,
                    bases=out_bases,
                    before_reduce=prefetch,
                )

            pl.run_scoped(body, *scopes["output"].values())

        if not self.spec.dp:

            def with_q(q):
                self._poison({"q": q})
                input_chain(q)
                if self.debug_q is not None:
                    self.debug_q[...] = q[...]
                if not early:
                    self.output.start(layer, out_bases)
                self.core(
                    q, refs["kv"], rope_rows, sink, refs["attn"], lanes, prefetched=kept
                )

            pl.run_scoped(with_q, *scopes["q"].values())
            projection(refs["attn"])
            return

        exchange = self.exchange
        assert exchange is not None
        piece, stream = self.spec.core.bundle_rows, self.spec.exchange_streams

        def with_q_send(q_send):
            self._poison({"q_send": q_send})
            input_chain(exchange.writer(q_send))
            exchange.wait_queries(exchange.start_queries(q_send))

        # The send chunks and the owner's queries never coexist (the
        # queries come from the inbox).
        pl.run_scoped(with_q_send, *scopes["q_send"].values())
        if not early:
            self.output.start(layer, out_bases)

        def with_q_own(q_own):
            self._poison({"q_own": q_own})
            exchange.queries(q_own)

            def with_attn_own(attn_own):
                self._poison({"attn_own": attn_own})

                def with_o_send(o_send):
                    self._poison({"o_send": o_send})

                    def send_piece(k):
                        exchange.send_rows(attn_own, o_send, k, piece)

                    self.core(
                        q_own,
                        refs["kv"],
                        rope_rows,
                        sink,
                        attn_own,
                        lanes,
                        prefetched=kept,
                        after_bundle=send_piece if stream else None,
                        out_ring=stream,
                    )
                    if stream:
                        exchange.finish_rows(o_send, piece)
                    else:
                        exchange.send_outputs(attn_own, o_send)

                pl.run_scoped(with_o_send, *scopes["o_send"].values())

            pl.run_scoped(with_attn_own, *scopes["attn_own"].values())

        pl.run_scoped(with_q_own, *scopes["q_own"].values())
        projection(
            lambda bound: lambda start, size: exchange.rows(start, size, bound["stage"])
        )


def sublayer_call(
    mesh,
    spec: SublayerSpec,
    layers: int,
    *,
    debug: bool = False,
    poison: bool = False,
    interpret=None,
):
    """Standalone wrapper for timing: ``f(iterations, x, rope_rows, gamma_q,
    gamma_kv, sink, lanes, *weights, *scalars, *caches)``; iteration ``i``
    runs layer ``i % layers`` (per-rank weights [ranks, layers, ...] sharded,
    the rest replicated except the core's own rows: ``sink`` [64, 1] is
    sharded by heads under TP8; under DP ``lanes``, ``counts``, ``records``
    and the kept rows are sharded, each rank's rows in its row order, see
    :meth:`attn_exchange.ExchangeSpec.placement`). Returns every rank's last
    output [ranks * live, 5120] (BF16 values in FP32) and the names of the
    weight, scalar and cache arguments. ``own``: the weights are full and
    replicated ([layers, ...], :func:`attn_input.pack_layer` of all heads and
    :func:`attn_output.pack_owner_layer`), ``sink`` [64, 1] replicated, and
    ``x``, ``rope_rows``, ``lanes``, every scalar and the kept and new rows
    are per rank (each rank's requests, sharded); the pools stay replicated.
    ``debug`` (TP8, own) also returns the last q, kv (this step's SWA rows)
    and attention output; ``poison`` (tests) fills the core's scratch and
    every scope with NaN / all-ones bits before use."""
    if debug and spec.dp:
        raise ValueError("debug outputs are TP8 / own only")
    (axis,) = mesh.axis_names
    _, scalar_names, _, cache_names = attn_core.core_call(spec.core)
    scalar_names = scalar_names[1:]
    weight_names = ["qa_w", "qa_s", "qb_w", "qb_s", "wa", "sa", "wb", "sb"]
    scratch = spec.scratch()
    names = list(scratch)
    n_w, n_s, n_c = len(weight_names), len(scalar_names), len(cache_names)

    def kernel(count_ref, x, rope_rows, gq, gkv, sink, lanes, *args):
        weights = dict(zip(weight_names, args[:n_w]))
        scalars = dict(zip(scalar_names, args[n_w : n_w + n_s]))
        caches = dict(zip(cache_names, args[n_w + n_s : n_w + n_s + n_c]))
        out, *rest = args[n_w + n_s + n_c :]
        if spec.core.keep:
            caches["kept_words"], caches["kept_scales"], *rest = rest
        dbg: list[Any] = []
        if debug:
            dbg, rest = list(rest[:3]), rest[3:]
        refs = dict(zip(names, rest))
        rank = lax.axis_index(axis)
        collectives.barrier(rank, spec.ranks)
        if not spec.dp:
            refs["attn"][...] = jnp.zeros(refs["attn"].shape, BF16)
        layer = AttentionSublayer(spec, weights, scalars, caches, refs, rank)
        layer.poison = poison
        if debug:
            layer.debug_q = dbg[0]
        count = count_ref[0]
        layer.start(0, layer.input.positions(0))

        @pl.loop(0, count)
        def _(i):
            layer(
                x,
                lax.rem(i, layers),
                rope_rows,
                gq,
                gkv,
                sink,
                lanes,
                out,
                lax.rem(i, 2),
                i,
                lax.rem(i + 1, layers),
            )

        layer.input.wait_started(lax.rem(count, layers), layer.input.positions(count))
        if debug:
            for ref, name in zip(dbg[1:], ("kv", "attn")):
                ref[...] = refs[name][...]

    smem, vmem, hbm = pltpu.SMEM, pltpu.MemorySpace.VMEM, pltpu.HBM
    in_specs = [pl.BlockSpec(memory_space=smem)]
    in_specs += [pl.BlockSpec(memory_space=vmem)] * 6
    in_specs += [pl.BlockSpec(memory_space=hbm)] * n_w
    in_specs += [pl.BlockSpec(memory_space=smem)] * n_s
    in_specs += [pl.BlockSpec(memory_space=hbm)] * n_c
    out_shape = [jax.ShapeDtypeStruct((spec.live, HIDDEN), F32)]
    out_specs = [pl.BlockSpec(memory_space=vmem)]
    if spec.core.keep:
        rows = spec.core.rows
        out_shape += [
            jax.ShapeDtypeStruct((rows, attn_core.TOPK, attn_core.LANES), jnp.int32),
            jax.ShapeDtypeStruct((rows, 1, attn_core.TOPK), F32),
        ]
        out_specs += [pl.BlockSpec(memory_space=hbm)] * 2
    if debug:
        out_shape += [
            jax.ShapeDtypeStruct(ref.shape, ref.dtype)
            for ref in (
                spec.scoped()["q"]["q"],
                scratch["kv"],
                scratch["attn"],
            )
        ]
        out_specs += [pl.BlockSpec(memory_space=vmem)] * 3
    call = pl.pallas_call(
        kernel,
        out_shape=tuple(out_shape),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=[scratch[name] for name in names],
        compiler_params=pltpu.CompilerParams(
            collective_id=collectives.COLLECTIVE_ID,
            vmem_limit_bytes=VMEM_LIMIT,
            has_side_effects=True,
            disable_bounds_checks=True,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_attn_sublayer_{spec.mode}_r{spec.ratio}_{spec.source}",
    )

    def local(count, x, rope_rows, gq, gkv, sink, lanes, *args):
        weights = list(args[:n_w]) if spec.own else [w[0] for w in args[:n_w]]
        outs = call(count, x, rope_rows, gq, gkv, sink, lanes, *weights, *args[n_w:])
        if spec.core.keep:  # the kept rows stay on device
            outs = (outs[0], *outs[3:])
        return outs if debug else outs[0]

    if spec.own:
        rank_local = set(scalar_names) | {
            "kept_words",
            "kept_scales",
            "new_words",
            "new_scales",
        }
        in_shardings = (P(), P(axis), P(axis), P(), P(), P(), P(axis))
        in_shardings += (P(),) * n_w
    else:
        rank_local = {"counts", "records", "kept_words", "kept_scales"}
        rank_local = rank_local if spec.dp else set()
        in_shardings = (P(),) * 5
        in_shardings += (P(), P(axis)) if spec.dp else (P(axis), P())
        in_shardings += (P(axis),) * n_w
    in_shardings += tuple(
        P(axis) if n in rank_local else P() for n in scalar_names + cache_names
    )
    fn = jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=in_shardings,
            out_specs=(P(axis),) * 4 if debug else P(axis),
            check_vma=False,
        )
    )
    return fn, weight_names, scalar_names, cache_names
