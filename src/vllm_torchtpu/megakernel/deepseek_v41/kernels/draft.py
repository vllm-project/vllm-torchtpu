# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark draft step (K = 5) and the verify acceptance, over a host's ranks.

A draft step follows a verify step of ``6 B`` target rows per host (request
``b``: ``[anchor, d1 .. d5]`` at positions ``p_b .. p_b + 5``) and runs, in the
stock order (``spec_decode/dflash.py``, ``models/vllm/deepseek_v41/v2/dspark.py``):

1. **Acceptance** (:func:`accept`): the target's greedy token ``g_j`` of every
   verify row; ``a`` = the leading drafts with ``d_{j+1} == g_j`` (or a
   synthetic draw against per-position conditional rates, the stock
   ``synthetic_conditional_rates`` rule); the request emits ``d_1 .. d_a``
   then ``g_a`` (the correction, or the bonus when ``a = 5``); the next anchor
   is ``g_a`` at ``base = p + a + 1``.
2. **Draft input** (:class:`DraftInput`): ``main_x = main_norm(main_proj(f))``
   for every verify row, ``f`` the ``[T, 15360]`` target features (the inputs of
   layers 37-39, ``_residual_mean``); ``main_proj`` (stock per-channel FP8,
   15360 -> 5120) runs N-split, 640 output columns per rank and one
   all-gather (exact: each column is the stock column). Each draft layer's
   context KV ``rope(kv_norm(wkv(main_x)))`` (theta 10000 plain) for the same
   rows, from the KV columns of the layer's fused ``wq_a | wkv`` weight (the
   stock ``qa_rope(emit_qr=False)``).
3. **Three draft layers** on the block ``[anchor, noise x 4]`` at ``base ..
   base + 4``: the embedding in four copies, the first collapse with the
   identity pre; per layer the attention sublayer (:class:`DraftSublayer`:
   the target's input chain and output projection, the SWA-only core run
   non-causally over keys ``[base - 128, base + 5)`` with this step's context
   rows and block rows merged into the window) and the MoE sublayer (128
   experts, top-3, plus the shared expert: :class:`moe.MoELayer`). The mHC
   boundaries are the stock forms the draft runs at its row counts (``5 B``,
   never a multiple of 16): ``mhc_post`` then the XLA delayed pre with the
   FP32-weight norm (:meth:`mhc.Mhc.post`, :meth:`mhc.Mhc.pre`); the first
   one :meth:`mhc.Mhc.pre` with the one-hot pre.
4. **Head** (:class:`DraftHead`, :class:`Markov`): the final collapse and
   norm (:meth:`mhc.Mhc.final`), BF16 logits of the shared, vocab-sharded
   ``lm_head`` (the draft's head runs at the model dtype), then for slot
   ``i = 0..4``: ``tok_{i+1} = argmax(bf16(logits_i + bf16(e @ w2^T)))`` with
   ``e = markov_w1[tok_i]`` (``tok_0`` = the anchor), each step a local
   argmax per rank and one all-gather, identical on every rank.

Caches are read only: the draft SWA pools hold the rows before this step;
this step's context rows (``p .. p + 5``) and block rows (``base .. base +
4``, written after them, as the stock writes them) are merged from VMEM and
returned for the commit. Bound to vLLM's pool (``DraftSpec.swa_banks``) the
three layers' pages are 128-row units of its banks, each layer with its own
unit table.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.deepseek_v41.kernels import (
    attn_core,
    attn_input,
    attn_output,
    attn_sublayer,
    collectives,
    dense,
    head,
    layered,
    mhc,
    moe,
)
from vllm_torchtpu.megakernel.deepseek_v41.kernels.common import (
    add_prefix,
    round_up,
    strip_prefix,
)

BF16, F32, FP8, I32, U32 = (
    jnp.bfloat16,
    jnp.float32,
    jnp.float8_e4m3fn,
    jnp.int32,
    jnp.uint32,
)
LANES = 128
HIDDEN = 5120
KV = attn_core.HEAD_DIM
Q_LORA = attn_input.Q_LORA
BLOCK = 5  # draft rows per request: the anchor and four noise tokens
VERIFY = BLOCK + 1  # verify rows per request
LAYERS = 3
FEATURES = 3 * HIDDEN
NOISE = 128799  # dspark_noise_token_id
VOCAB = 129280
MARKOV_RANK = 256
EXPERTS = 128
TOPK = 3
EPS = 1e-20
WINDOW = attn_core.WINDOW
SPAN = attn_core.SPAN
SWA_PAGE = attn_core.SWA_PAGE
# Boundaries of the draft's mHC weights: 2 l (attention), 2 l + 1 (FFN), and
# the final norm's parameter block.
FINAL_BOUNDARY = 2 * LAYERS
UNIFORM_BITS = 24
MXU_TILE = 256
MAX_REQUESTS = 64
GATHER_ROWS = 96  # rows of one main_proj all-gather piece
BOUNDARY_TILE = 32  # rows of one mHC boundary tile
# Past this many requests the MoE runs once per attention call: one call's
# kernel-lifetime inboxes and row buffers would not fit beside the step's.
MOE_ONE_CALL = 48
# From these MoE rows the MoE's all-reduce runs as one call on its dead visit
# buffers (``MoESpec.ar_scoped``, the stack's rule), so one MoE call fits.
MOE_AR_SCOPED_ROWS = 192
# From this many requests the draft attention runs attention DP (the
# per-request window merges divide over the ranks).
DP_REQUESTS = 16
GATE_COLUMNS = 24  # per row: pre (4), post (4), comb (16, [i][j] at 4 i + j)
VMEM_LIMIT = 62 << 20


def _is_collective(name: str) -> bool:
    """Collective inboxes and their semaphores receive remote writes, so they
    stay kernel-lifetime (never in a phase's scoped region)."""
    return (
        name.startswith(("ar_", "ag_"))
        or "_ar_" in name
        or "_ag_" in name
        or "x2x_" in name
    )


def _split(scratch: dict) -> tuple[dict, dict]:
    """``(kernel-lifetime, scoped)`` parts of a phase's scratch."""
    keep = {k: v for k, v in scratch.items() if _is_collective(k)}
    return keep, {k: v for k, v in scratch.items() if k not in keep}


def _vmem_bytes(scratch: dict) -> int:
    total = 0
    for ref in scratch.values():
        if getattr(ref, "memory_space", None) != pltpu.MemorySpace.VMEM:
            continue
        shape = list(ref.shape)
        if len(shape) >= 2 and jnp.dtype(ref.dtype).itemsize == 2:
            shape[-2] = round_up(shape[-2], 16)
        total += math.prod(shape) * jnp.dtype(ref.dtype).itemsize
    return total


# -- attention core of the draft block ---------------------------------------


@dataclasses.dataclass(frozen=True)
class DraftCoreSpec(attn_core.CoreSpec):
    """The draft's SWA-only core: ``group`` = 5 block queries per request
    over keys ``[max(base - 128, 0), base + 5)`` for every query (the stock
    ``prepare_swa_metadata(non_causal=True)`` bounds); ``context`` rows per
    request of this step's context KV are merged into the window before the
    block's own rows."""

    context: int = VERIFY


class DraftCore(attn_core.AttentionCore):
    """:class:`attn_core.AttentionCore` with the non-causal window and the
    context rows: scalars also hold ``context_positions`` [requests *
    context] (-1: none), ``context_kv`` [rows, 512] FP32 (BF16 values) is a
    VMEM ref holding them from row ``context_base`` (a whole-ref base, since a
    view of a partial sublane tile does not lower)."""

    def __init__(
        self,
        spec: DraftCoreSpec,
        refs,
        scalars,
        hbm,
        context_kv,
        context_base=0,
        rank=0,
    ):
        super().__init__(spec, refs, scalars, hbm, rank=rank)
        self.context_kv = context_kv
        self.context_base = context_base
        self.context = spec.context

    def _window_bounds(self, b):
        spec, s = self.spec, self.s
        g = self._gb(b)
        p0 = s["positions"][g * spec.group]
        left = jnp.maximum(p0 - WINDOW, 0)
        anchor = left // SWA_PAGE * SWA_PAGE
        left = jnp.maximum(left, s["swa_min"][g])
        return anchor, left, p0 + spec.group

    def _prepare_window(self, b, bank, lane, kv_new) -> None:
        """The parent's window (stock word mask), then this step's context
        rows and block rows merged in that order (later rows win)."""
        spec, refs, s = self.spec, self.refs, self.s
        for needed, copy in self._page_copies(b, bank, lane):
            pl.when(needed)(copy.wait)
        anchor, left, right = self._window_bounds(b)
        pages = refs["swa_buf"].at[bank, lane]
        rows4 = attn_core.SWA_PAGE_ROWS // 4
        words = jnp.concatenate(
            [
                jnp.concatenate(
                    [pages[p, pl.ds(c, rows4, stride=4), :] for c in range(4)],
                    axis=1,
                )
                for p in range(attn_core.SWA_BLOCKS)
            ],
            axis=0,
        )
        pair = lax.broadcasted_iota(I32, (SPAN // 2, 1), 0)
        positions = anchor + 2 * pair
        low = (positions >= left) & (positions < right)
        high = (positions + 1 >= left) & (positions + 1 < right)
        words = words & (jnp.where(low, 0xFFFF, 0) | jnp.where(high, ~0xFFFF, 0))
        g = self._gb(b)  # the step's request (attention DP: an owned one)
        merges = [
            (
                s["context_positions"][g * self.context + r],
                self.context_kv,
                self.context_base + g * self.context + r,
            )
            for r in range(self.context)
        ] + [
            (s["positions"][g * spec.group + r], kv_new, g * spec.group + r)
            for r in range(spec.group)
        ]
        for position, source, t in merges:
            # A negative key (an absent row) matches no word pair.
            key = position - anchor
            bits = lax.bitcast_convert_type(
                source[pl.ds(t, 1), :].astype(BF16), jnp.uint16
            ).astype(I32)
            merged = jnp.where(
                (key & 1) == 1,
                (words & 0xFFFF) | (bits << 16),
                (words & ~0xFFFF) | bits,
            )
            words = jnp.where((pair == key >> 1) & (key >= 0), merged, words)
        window = pltpu.bitcast(words, BF16)
        for r in range(spec.group):
            refs["kv"][lane * spec.group + r, pl.ds(spec.window_row, SPAN), :] = window

    def _scores(self, t, bank, r, q, lanes_vmem, bounds):
        spec, refs = self.spec, self.refs
        anchor, left, right = bounds
        window = refs["kv"].at[r][pl.ds(spec.window_row, SPAN), :]
        keys = anchor + lax.broadcasted_iota(I32, (1, SPAN), 1)
        valid = (keys >= left) & (keys < right)
        logits = attn_core._dot_nt(q[t], window) * (spec.scale * attn_core.LOG2_E)
        return {"swa": jnp.where(valid, logits, -jnp.inf)}


def draft_core_call(spec: DraftCoreSpec, *, interpret=None):
    """Standalone :class:`DraftCore` for tests and timing (one core):
    ``f(iterations, positions, live, swa_pages, swa_first, swa_min,
    context_positions, q, kv_new, context_kv, rope_rows, sink, swa)`` ->
    ``out`` [rows, heads, 512] BF16 (see :class:`attn_core.AttentionCore`)."""
    scratch = spec.scratch()
    names = list(scratch)
    scalar_names = (
        "positions",
        "live",
        "swa_pages",
        "swa_first",
        "swa_min",
        "context_positions",
    )

    def kernel(count_ref, *args):
        n = len(scalar_names)
        scalars = dict(zip(scalar_names, args[:n]))
        q, kv_new, context_kv, rope_rows, sink, swa, out, *rest = args[n:]
        refs = dict(zip(names, rest))
        core = DraftCore(spec, refs, scalars, {"swa": swa}, context_kv)

        @pl.loop(0, count_ref[0])
        def _(i):
            core(q, kv_new, rope_rows, sink, out)

    vmem = pltpu.MemorySpace.VMEM
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((spec.rows, spec.heads, KV), BF16),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)] * (1 + len(scalar_names))
        + [pl.BlockSpec(memory_space=vmem)] * 5
        + [pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=vmem),
        scratch_shapes=[scratch[name] for name in names],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=attn_core.VMEM_LIMIT,
            has_side_effects=True,
            disable_bounds_checks=True,
        ),
        interpret=interpret if interpret is not None else False,
        name="dsv41_dspark_draft_core",
    )
    return jax.jit(call)


@dataclasses.dataclass(frozen=True)
class DraftSublayerSpec(attn_sublayer.SublayerSpec):
    """The draft attention sublayer: ``live`` = 5 B block rows."""

    group: int = BLOCK
    ratio: int = 0
    context: int = VERIFY
    qa_depth: int = 4
    qb_depth: int = 3
    wo_a_depth: int = 3
    wo_b_depth: int = 3

    @property
    def input(self) -> attn_input.InputSpec:
        return attn_input.InputSpec(
            rows=self.rows,
            heads=attn_sublayer.HEADS,
            qa_depth=self.qa_depth,
            qb_depth=self.qb_depth,
        )

    @property
    def output(self) -> attn_output.OutputSpec:
        return attn_output.OutputSpec(
            rows=self.rows,
            live=self.live,
            ranks=self.ranks,
            wo_a_depth=self.wo_a_depth,
            wo_b_depth=self.wo_b_depth,
        )

    @property
    def core(self) -> DraftCoreSpec:
        if self.dp:  # the owner's requests with all 64 heads
            rows, heads = self.exchange.rows, attn_sublayer.HEADS * self.ranks
            owners, global_rows = self.ranks, self.requests * self.group
        else:
            rows, heads = round_up(self.live, self.group), attn_sublayer.HEADS
            owners, global_rows = 1, None
        return DraftCoreSpec(
            rows=rows,
            group=self.group,
            heads=heads,
            ratio=0,
            swa_columns=self.swa_columns,
            interleave=1,
            context=self.context,
            owners=owners,
            global_rows=global_rows,
        )


class DraftSublayer(attn_sublayer.AttentionSublayer):
    """:class:`attn_sublayer.AttentionSublayer` with :class:`DraftCore`; the
    next layer's input-chain prefetch is optional."""

    def __init__(
        self,
        spec: DraftSublayerSpec,
        weights,
        scalars,
        caches,
        refs,
        rank,
        context_kv,
        context_base=0,
    ):
        super().__init__(spec, weights, scalars, caches, refs, rank)
        self.core = DraftCore(
            spec.core,
            strip_prefix(refs, "core_"),
            scalars,
            caches,
            context_kv,
            context_base,
            rank=rank,
        )

    def __call__(
        self,
        x,
        layer,
        rope_rows,
        gamma_q,
        gamma_kv,
        sink,
        out,
        slot,
        call=0,
        next_layer=None,
        before_reduce=None,
    ):
        """``x`` [rows, 5120] BF16 -> ``out`` [live, 5120]; this layer's block
        SWA rows stay in ``refs["kv"]``. Expects :meth:`start` for this layer
        (ring positions of chain call ``call``); ``next_layer`` issues that
        layer's input-chain chunks before the all-reduce, ``before_reduce()``
        runs there too (the caller's prefetch point). ``sink`` [heads, 1] is
        the core's heads (all 64 under attention DP)."""
        refs, scopes = self.refs, self.spec.scoped()
        in_bases, out_bases = self.positions(call)
        self.core.prefetch(records=False)

        def input_chain(q_out):
            def body(*scoped):
                self.input.bind(dict(zip(scopes["input"], scoped)))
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

        def prefetch():
            if next_layer is not None:
                self.input.start(next_layer, self.input.positions(call + 1))
            if before_reduce is not None:
                before_reduce()

        output = self.output
        # The draft runs tp8 or dp8: the grouped projection with its all-reduce.
        assert isinstance(output, attn_output.OutputProjection)

        def projection(attn):
            def body(*scoped):
                bound = dict(zip(scopes["output"], scoped))
                output.bind(bound)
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
                input_chain(q)
                output.start(layer, out_bases)
                self.core(
                    q, refs["kv"], rope_rows, sink, refs["attn"], prefetched=False
                )

            pl.run_scoped(with_q, *scopes["q"].values())
            projection(refs["attn"])
            return

        # Attention DP: queries to each request's owner, its 64-head core,
        # the outputs back to the o_group owners per core bundle.
        exchange = self.exchange
        assert exchange is not None
        piece, stream = self.spec.core.bundle_rows, self.spec.exchange_streams

        def with_q_send(q_send):
            input_chain(exchange.writer(q_send))
            exchange.wait_queries(exchange.start_queries(q_send))

        pl.run_scoped(with_q_send, *scopes["q_send"].values())
        output.start(layer, out_bases)

        def with_q_own(q_own):
            exchange.queries(q_own)

            def with_attn_own(attn_own):
                def with_o_send(o_send):
                    def send_piece(k):
                        exchange.send_rows(attn_own, o_send, k, piece)

                    self.core(
                        q_own,
                        refs["kv"],
                        rope_rows,
                        sink,
                        attn_own,
                        prefetched=False,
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


# -- acceptance ---------------------------------------------------------------


def uniform_bits(seed, step, b, j):
    """A 24-bit uniform draw for request ``b``, draft ``j`` of ``step``
    (murmur3's finalizer on int32 scalars); ``u = bits * 2**-24``."""
    x = seed * jnp.int32(-1640531535) + step * jnp.int32(-2048144777)
    x = x + (b * 8 + j) * jnp.int32(-1028477379)
    for shift, multiplier in ((16, -2048144789), (13, -1028477387)):
        x = x ^ ((x >> shift) & ((1 << (32 - shift)) - 1))
        x = x * jnp.int32(multiplier)
    x = x ^ ((x >> 16) & 0xFFFF)
    return (x >> (32 - UNIFORM_BITS)) & ((1 << UNIFORM_BITS) - 1)


def rate_thresholds(rates) -> np.ndarray:
    """``u < rate`` for ``u = bits * 2**-24`` holds iff ``bits <
    ceil(rate * 2**24)``: the integer thresholds of conditional rates."""
    rates = np.asarray(rates, np.float64)
    return np.ceil(rates * (1 << UNIFORM_BITS)).astype(np.int32)


def accept(requests: int, s: dict, out: dict, *, synthetic: bool) -> None:
    """Greedy (or synthetic) acceptance of one verify step, on SMEM refs.

    ``s``: ``live`` [1], ``first`` [B] (``p``), ``targets`` [B * 6] (the
    target's greedy token of every verify row), ``drafts`` [B * 5] (the
    verified drafts); synthetic: ``thresholds`` [5] (:func:`rate_thresholds`
    of the conditional rates) and ``seed`` [2] (seed, step). ``out``:
    ``count`` [B] accepted drafts, ``anchor`` [B], ``base`` [B] and
    ``emitted`` [B * 6] (``d_1 .. d_a, g_a``, then -1). Dead requests get
    count 0, anchor 0, base 0."""
    live = s["live"][0]
    for b in range(requests):
        run = jnp.int32(1)
        count = jnp.int32(0)
        for j in range(BLOCK):
            draft = s["drafts"][b * BLOCK + j]
            if synthetic:
                bits = uniform_bits(s["seed"][0], s["seed"][1], b, j)
                ok = (bits < s["thresholds"][j]) & (draft >= 0)
            else:
                ok = draft == s["targets"][b * VERIFY + j]
            run = run & ok.astype(I32)
            count = count + run
        alive = b < live
        count = jnp.where(alive, count, 0)
        anchor = jnp.where(alive, s["targets"][b * VERIFY + count], 0)
        out["count"][b] = count
        out["anchor"][b] = anchor
        out["base"][b] = jnp.where(alive, s["first"][b] + count + 1, 0)
        for j in range(VERIFY):
            token = jnp.where(
                j < count,
                s["drafts"][b * BLOCK + min(j, BLOCK - 1)],
                jnp.where(j == count, anchor, -1),
            )
            out["emitted"][b * VERIFY + j] = jnp.where(alive, token, -1)


def _accept_lanes(requests: int, out: dict, rows: int = 8):
    """The acceptance outputs as one [rows, 128] int32 block: per request
    row, lane 0 the count, 1 the anchor, 2 the base, 8.. the emitted tokens."""
    lane = lax.broadcasted_iota(I32, (rows, LANES), 1)
    row = lax.broadcasted_iota(I32, (rows, LANES), 0)
    acc = jnp.zeros((rows, LANES), I32)
    for b in range(requests):
        here = row == b
        acc = jnp.where(here & (lane == 0), out["count"][b], acc)
        acc = jnp.where(here & (lane == 1), out["anchor"][b], acc)
        acc = jnp.where(here & (lane == 2), out["base"][b], acc)
        for j in range(VERIFY):
            value = out["emitted"][b * VERIFY + j]
            acc = jnp.where(here & (lane == 8 + j), value, acc)
    return acc


# The DSpark carry: [CARRY, CARRY_LANES] int32 rows of the last step's requests
# (:func:`_carry_lanes`): the next verify ids (anchor and drafts), the next
# base and the Engram history (3 mapped ids).
CARRY = 64
CARRY_LANES = 16
CARRY_BASE = VERIFY
CARRY_HISTORY = VERIFY + 1
HISTORY = 3


def _carry_lanes(requests: int, out: dict, drafts, s: dict):
    """The next step's carry as ``[CARRY * CARRY_LANES / 128, 128]`` int32
    (request ``b``'s row at word ``b * CARRY_LANES``; the other rows 0):
    ``out`` the acceptance (:func:`accept`), ``drafts`` the block's tokens per
    slot (each ``[requests]``), ``s`` this step's ``prior`` and ``mapped``. The
    history is the mapped ids at ``base - 1 - c``: this step's rows or, before
    them, the prior's."""
    rows = CARRY * CARRY_LANES // LANES
    lane = lax.broadcasted_iota(I32, (rows, LANES), 1)
    row = lax.broadcasted_iota(I32, (rows, LANES), 0)
    per = LANES // CARRY_LANES
    acc = jnp.zeros((rows, LANES), I32)
    for b in range(requests):
        count = out["count"][b]
        values = [out["anchor"][b], *(slot[b] for slot in drafts), out["base"][b]]
        for c in range(HISTORY):
            at = count - c  # the verify row (below 0: the prior's)
            before = s["prior"][b * HISTORY + jnp.clip(-1 - at, 0, HISTORY - 1)]
            here = s["mapped"][b * VERIFY + jnp.maximum(at, 0)]
            values.append(jnp.where(at < 0, before, here))
        for k, value in enumerate(values):
            mine = (row == b // per) & (lane == b % per * CARRY_LANES + k)
            acc = jnp.where(mine, value, acc)
    return acc


ACCEPT_NAMES = ("live", "first", "targets", "drafts", "thresholds", "seed")


def accept_call(requests: int, *, synthetic: bool, interpret=None):
    """Standalone acceptance on one core: ``f(iterations, live, first,
    targets, drafts, thresholds, seed)`` (SMEM, :func:`accept`) -> the
    [rows, 128] int32 block of :func:`_accept_lanes` (rows = B padded to 8)."""
    rows = round_up(requests, 8)

    def kernel(count_ref, *args):
        s = dict(zip(ACCEPT_NAMES, args[: len(ACCEPT_NAMES)]))
        out_ref, count, anchor, base, emitted = args[len(ACCEPT_NAMES) :]
        out = {"count": count, "anchor": anchor, "base": base, "emitted": emitted}

        @pl.loop(0, count_ref[0])
        def _(i):
            accept(requests, s, out, synthetic=synthetic)
            out_ref[...] = _accept_lanes(requests, out, rows)

    smem = pltpu.SMEM
    return jax.jit(
        pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((rows, LANES), I32),
            in_specs=[pl.BlockSpec(memory_space=smem)] * (1 + len(ACCEPT_NAMES)),
            out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM),
            scratch_shapes=[
                smem((rows,), I32),
                smem((rows,), I32),
                smem((rows,), I32),
                smem((rows * VERIFY,), I32),
            ],
            interpret=interpret if interpret is not None else False,
            name=f"dsv41_dspark_accept_b{requests}",
        )
    )


# -- draft step specification ---------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DraftSpec:
    """One draft step of ``requests`` requests (B, 1..64) over ``ranks``
    ranks. ``moe_layout`` "" follows the target's rule by rows."""

    requests: int
    ranks: int = 8
    moe_layout: str = ""
    main_quant: str = "divide"
    main_chunk: int = HIDDEN  # contraction rows per main_proj piece
    main_depth: int = 2
    context_chunk: int = 256
    context_depth: int = 2
    head_tile_rows: int = 0  # 0: by rows (head_tiles)
    head_depth: int = 0
    synthetic: bool = False
    # The stock shard (vLLM TP rank) each kernel rank holds; () = identity.
    shard_of_rank: tuple[int, ...] = ()
    markov_layout: str = "nn"  # w2 slab [256, shard] ("nn") or [shard, 256] ("nt")
    # Kernel-lifetime attention rings: each attention call's successor
    # streams in behind it (layer 0's at the step start). 0: by rows.
    attention_lifetime: int = -1
    attention_depths: tuple[int, int, int, int] = (4, 3, 3, 3)  # qa, qb, wo_a, wo_b
    attention_group: int = 16  # requests per attention call (tp8)
    # "tp8": every rank attends every request with its 8 heads, in calls of
    # attention_group requests; "dp8": one call, request b's 5 rows attended
    # by rank b % 8 with all 64 heads (``sink`` then holds all heads); "": dp8
    # from DP_REQUESTS requests (attention_kind).
    attention_mode: str = ""
    # Requests per MoE call; 0: all in one; -1: by VMEM (MOE_ONE_CALL).
    moe_group: int = -1
    # Kernel-lifetime router and shared-expert buffers, issued during the
    # attention before each MoE (-1: by rows).
    moe_prefetch: int = -1
    # Routed-expert storage of the EP layout (``moe.MoESpec``): the stock GMM
    # arrays are "u8" words with "blocked" scales.
    ep_words: str = "u32"
    ep_scale_layout: str = "flat"
    # vLLM's banked pool (units per bank): the SWA pools are 128-row units of
    # these banks and ``swa_pages`` holds every layer's own units ([3,
    # requests, swa_columns]); () = one [3, pages, 128, 128] pool operand.
    swa_banks: tuple[int, ...] = ()
    # Weight families passed as one operand per layer (the stock per-layer
    # expert arrays, read in place): ``layered.PerLayer`` in the kernel.
    per_layer: tuple[str, ...] = ()

    def __post_init__(self):
        if self.markov_layout not in ("nt", "nn"):
            raise ValueError("markov_layout is nt or nn")
        if self.attention_mode not in ("", *attn_sublayer.MODES):
            raise ValueError(f"attention_mode is one of {attn_sublayer.MODES}")
        if not 1 <= self.requests <= MAX_REQUESTS:
            raise ValueError(f"the draft step takes 1..{MAX_REQUESTS} requests")
        if HIDDEN % self.ranks or VOCAB % self.ranks:
            raise ValueError("hidden and vocabulary must split over the ranks")
        if self.shard_of_rank and sorted(self.shard_of_rank) != list(range(self.ranks)):
            raise ValueError("shard_of_rank must be a permutation of the ranks")
        if self.moe_group > 0 and (self.groups * self.group_requests) % self.moe_group:
            raise ValueError("MoE groups must split the requests evenly")

    def shard(self, rank: int) -> int:
        """The stock shard kernel rank ``rank`` (static) holds."""
        return self.shard_of_rank[rank] if self.shard_of_rank else rank

    def shard_index(self, rank):
        """:meth:`shard` of a traced rank (a scalar select chain)."""
        if not self.shard_of_rank:
            return rank
        out = jnp.int32(0)
        for r, s in enumerate(self.shard_of_rank):
            out = jnp.where(rank == r, jnp.int32(s), out)
        return out

    # rows

    @property
    def rows(self) -> int:
        """Block rows ``5 B``."""
        return BLOCK * self.requests

    @property
    def attention_kind(self) -> str:
        """The attention mode run: ``attention_mode``, else by requests."""
        if self.attention_mode:
            return self.attention_mode
        return "dp8" if self.requests >= DP_REQUESTS else "tp8"

    @property
    def group_requests(self) -> int:
        """Requests per attention call."""
        if self.attention_kind == "dp8":
            return self.requests
        return min(self.requests, self.attention_group)

    @property
    def groups(self) -> int:
        return -(-self.requests // self.group_requests)

    @property
    def group_rows(self) -> int:
        return BLOCK * self.group_requests

    @property
    def group_padded(self) -> int:
        """Rows of one attention call's dense phases."""
        return round_up(self.group_rows, 16)

    @property
    def moe_requests(self) -> int:
        """Requests per MoE call: all of them (with the scoped all-reduce from
        MOE_AR_SCOPED_ROWS rows), or ``moe_group``."""
        if self.moe_group > 0:
            return self.moe_group
        return self.groups * self.group_requests

    @property
    def moe_ar_scoped(self) -> bool:
        layout = self.moe_layout or moe.default_layout(BLOCK * self.moe_requests)
        return layout == "ep" and BLOCK * self.moe_requests >= MOE_AR_SCOPED_ROWS

    @property
    def fn_scoped(self) -> bool:
        """The mHC fn slot (5 MiB) in each boundary's scope, issued at its
        start, past MOE_ONE_CALL requests: room for the one MoE call."""
        return self.requests > MOE_ONE_CALL

    @property
    def moe_groups(self) -> int:
        return self.groups * self.group_requests // self.moe_requests

    @property
    def padded(self) -> int:
        """Block rows padded: whole 16-row tiles, whole attention calls."""
        if self.groups == 1:
            return round_up(self.rows, 16)
        return self.groups * self.group_padded

    @property
    def verify_rows(self) -> int:
        return VERIFY * self.requests

    def vmem_shapes(self) -> dict[str, tuple[int, ...]]:
        """The VMEM operands' shapes (:data:`VMEM_NAMES`); ``sink`` holds the
        core's heads (dp8: all of them, in kernel-rank order)."""
        heads = attn_sublayer.HEADS * (
            self.ranks if self.attention_kind == "dp8" else 1
        )
        return {
            "main_norm": (1, HIDDEN),
            "gamma_q": (LAYERS, Q_LORA),
            "gamma_kv": (LAYERS, KV),
            "sink": (LAYERS, heads, 1),
        }

    @property
    def verify_padded(self) -> int:
        return round_up(self.verify_rows, 16)

    @property
    def batch_padded(self) -> int:
        """Markov rows: one per request, padded to a sublane tile (16 when the
        logits are BF16, so every slot's rows are whole BF16 tiles)."""
        return round_up(self.requests, 16 if self.logits_hbm else 8)

    @property
    def logits_hbm(self) -> bool:
        """Logits through HBM (BF16) instead of VMEM (FP32) above 8 requests."""
        return self.requests > 8

    @property
    def residual_hbm(self) -> bool:
        """The residual stream in HBM above 96 rows (boundaries stream row
        tiles), in VMEM below."""
        return self.padded > 96

    @property
    def lifetime(self) -> bool:
        if self.attention_lifetime >= 0:
            return bool(self.attention_lifetime)
        return self.requests <= 8

    @property
    def moe_early(self) -> bool:
        if self.moe_prefetch >= 0:
            return bool(self.moe_prefetch) and self.moe_groups == 1
        return self.requests <= 2 and self.moe_groups == 1

    @property
    def embed_lifetime(self) -> bool:
        """Kernel-lifetime embedding staging (issued during the draft input)."""
        return self.padded <= 48

    @property
    def head_rows(self) -> int:
        """Head rows in slot-major order: row ``i * batch_padded + b`` is
        slot ``i`` of request ``b``."""
        return BLOCK * self.batch_padded

    @property
    def main_columns(self) -> int:
        """Output columns of ``main_proj`` each rank owns."""
        return HIDDEN // self.ranks

    @property
    def main_window(self) -> int:
        """Columns each rank multiplies: the whole 256-lane tiles covering
        its own (the stock's single dot rounds per 256-lane tile; a tile
        split at 128 lanes rounds differently)."""
        c = self.main_columns
        return max(
            (round_up((r + 1) * c, MXU_TILE) - r * c // MXU_TILE * MXU_TILE)
            for r in range(self.ranks)
        )

    def main_window_start(self, shard: int) -> int:
        """First stock column of ``shard``'s window."""
        start = shard * self.main_columns // MXU_TILE * MXU_TILE
        return min(start, HIDDEN - self.main_window)

    @property
    def gather_rows(self) -> int:
        """Rows of one main_proj all-gather piece."""
        return min(self.verify_padded, GATHER_ROWS)

    @property
    def gather_pieces(self) -> int:
        return -(-self.verify_padded // self.gather_rows)

    # phases

    @property
    def main_proj(self) -> KSplitSpec:
        return KSplitSpec(
            rows=self.verify_padded,
            k=FEATURES,
            n=self.main_window,
            k_chunk=self.main_chunk,
            depth=self.main_depth,
            quant=self.main_quant,
        )

    @property
    def main_gather(self) -> collectives.AllGatherSpec:
        return collectives.AllGatherSpec(
            rows=self.gather_rows,
            lanes=self.main_window,
            dtype=BF16,
            ranks=self.ranks,
        )

    @property
    def context_kv(self) -> dense.DenseSpec:
        return dense.DenseSpec(
            rows=self.verify_padded,
            k=HIDDEN,
            n=KV,
            quant="divide",
            chunk_columns=self.context_chunk,
            depth=self.context_depth,
        )

    @property
    def attention(self) -> DraftSublayerSpec:
        qa, qb, wa, wb = self.attention_depths
        return DraftSublayerSpec(
            live=self.group_rows,
            ranks=self.ranks,
            mode=self.attention_kind,
            qa_depth=qa,
            qb_depth=qb,
            wo_a_depth=wa,
            wo_b_depth=wb,
        )

    @property
    def head_tiles(self) -> tuple[int, int]:
        """(tile rows, depth) of the head ring: 512 x 3 (15 MiB) at small
        rows, 256 x 4 (10 MiB) when VMEM is short."""
        if self.head_tile_rows:
            return self.head_tile_rows, self.head_depth or 3
        return 256, 4

    @property
    def sub_live(self) -> bool:
        """Whether the sublayers need an exact-rows output buffer (their
        all-reduce writes whole row tiles; BF16 rows pack in pairs)."""
        return self.groups == 1 and self.rows % 16 != 0

    @property
    def moe(self) -> moe.MoESpec:
        return moe.MoESpec(
            rows=BLOCK * self.moe_requests,
            layout=self.moe_layout,
            experts=EXPERTS,
            topk=TOPK,
            ranks=self.ranks,
            shard_of_rank=self.shard_of_rank,
            ar_scoped=self.moe_ar_scoped,
            ep_words=self.ep_words,
            ep_scale_layout=self.ep_scale_layout,
        )

    @property
    def mhc(self) -> mhc.MhcSpec:
        return mhc.MhcSpec(rows=self.padded)

    @property
    def boundary_tile(self) -> int:
        return BOUNDARY_TILE if self.padded % BOUNDARY_TILE == 0 else 16

    @property
    def head(self) -> head.HeadSpec:
        tile_rows, depth = self.head_tiles
        return head.HeadSpec(
            rows=self.head_rows, ranks=self.ranks, tile_rows=tile_rows, depth=depth
        )

    @property
    def markov_block(self) -> int:
        """Rows of one Markov bias / argmax block."""
        return min(self.batch_padded, 16)

    @property
    def markov_gather(self) -> collectives.AllGatherSpec:
        return collectives.AllGatherSpec(
            rows=self.batch_padded, lanes=LANES, dtype=F32, ranks=self.ranks
        )

    @property
    def embedding(self) -> head.EmbeddingSpec:
        return head.EmbeddingSpec(rows=self.padded)

    # scratch

    def input_scratch(self) -> dict[str, Any]:
        t = self.verify_padded
        refs = add_prefix(self.main_proj.scratch(), "mp_")
        refs |= add_prefix(self.main_gather.scratch(), "ag_main_")
        refs |= add_prefix(self.context_kv.scratch(), "ck_")
        refs["main_part"] = pltpu.VMEM(
            (self.gather_pieces * self.gather_rows, self.main_window), BF16
        )
        refs["main_x"] = pltpu.VMEM((t, HIDDEN), BF16)
        refs["ctx_proj"] = pltpu.VMEM((t, KV), BF16)
        refs["features"] = pltpu.VMEM((min(t, dense.QUANT_BLOCK), FEATURES), BF16)
        refs["features_sem"] = pltpu.SemaphoreType.DMA(())
        return refs

    @property
    def markov_w2_shape(self) -> tuple[int, int]:
        shard = self.head.shard_padded
        if self.markov_layout == "nn":
            return (MARKOV_RANK, shard)
        return (shard, MARKOV_RANK)

    def head_scratch(self) -> dict[str, Any]:
        spec = self.head
        bp = self.batch_padded
        refs = {
            "ring": pltpu.VMEM((spec.depth, spec.tile_rows, HIDDEN), BF16),
            "ring_sem": pltpu.SemaphoreType.DMA((spec.depth,)),
            "head_in": pltpu.VMEM((spec.padded_rows, HIDDEN), BF16),
            "w2": pltpu.VMEM(self.markov_w2_shape, BF16),
            "w2_sem": pltpu.SemaphoreType.DMA((1,)),
            "e_lines": pltpu.VMEM((2 * bp, LANES), U32),
            "e_sem": pltpu.SemaphoreType.DMA((1,)),
            "tok_v": pltpu.VMEM((bp, LANES), I32),
            "tok_s": pltpu.SMEM((bp, LANES), I32),
            "tok_sem": pltpu.SemaphoreType.DMA((1,)),
            "payload": pltpu.VMEM((bp, LANES), F32),
        }
        if self.logits_hbm:
            # Each tile's BF16 logits go to HBM; each Markov slot reads its rows.
            refs["logit_stage"] = pltpu.VMEM(
                (2, spec.padded_rows, spec.tile_rows), BF16
            )
            refs["logit_sem"] = pltpu.SemaphoreType.DMA((2,))
            refs["slot_logits"] = pltpu.VMEM((2, bp, spec.shard_padded), BF16)
            refs["slot_sem"] = pltpu.SemaphoreType.DMA((2,))
        else:
            # BF16 logit values held in FP32 (whole-tile row slices per slot).
            refs["logits"] = pltpu.VMEM((spec.padded_rows, spec.shard_padded), F32)
        return refs

    def boundary_scratch(self) -> dict[str, Any]:
        tile = self.boundary_tile
        refs: dict[str, Any] = {}
        if self.residual_hbm:
            refs["res_tile"] = pltpu.VMEM((2, tile, mhc.WIDTH), BF16)
            refs["res_sem"] = pltpu.SemaphoreType.DMA((2, 2))
        if self.fn_scoped:
            refs["fn_slot"] = mhc.MhcSpec.weight_scratch(1)["fn"]
        return refs

    def persistent_scratch(self) -> dict[str, Any]:
        """Kernel-lifetime scratch: the residual stream (small B), mHC, the
        step's rows and every collective inbox."""
        p, t, g = self.padded, self.verify_padded, self.groups
        ga = self.group_requests
        refs: dict[str, Any] = {
            "value": pltpu.VMEM((p, HIDDEN), BF16),
            "sub_out": pltpu.VMEM((p, HIDDEN), BF16),
            "ctx_kv": pltpu.VMEM((LAYERS, t, KV), F32),
            "rope_block": pltpu.VMEM((p, attn_input.ROTARY), F32),
            "rope_ctx": pltpu.VMEM((t, attn_input.ROTARY), F32),
            "rope_stage": pltpu.VMEM((max(p, t), LANES), F32),
            "rope_sem": pltpu.SemaphoreType.DMA(()),
            "gate_rows": pltpu.VMEM((p, GATE_COLUMNS), F32),
            "squares_all": pltpu.VMEM((p, 1), F32),
            "block_ids": pltpu.SMEM((p,), I32),
            "block_pos": pltpu.SMEM((p,), I32),
            "ctx_rows_pos": pltpu.SMEM((t,), I32),
            # Per attention call: its rows' scalars (group-major).
            "g_pos": pltpu.SMEM((g, self.group_padded), I32),
            "g_live": pltpu.SMEM((g, 1), I32),
            # One table per (layer, call), flat: a 2-D SMEM row of 256 or more
            # columns does not squeeze to the core's 1-D table (B32).
            "g_swa_pages": pltpu.SMEM(
                (
                    (LAYERS if self.swa_banks else 1)
                    * g
                    * ga
                    * self.attention.swa_columns,
                ),
                I32,
            ),
            "g_swa_first": pltpu.SMEM((g, ga), I32),
            "g_swa_min": pltpu.SMEM((g, ga), I32),
            "g_ctx_pos": pltpu.SMEM((g, ga * VERIFY), I32),
            "count": pltpu.SMEM((self.batch_padded,), I32),
            "anchor": pltpu.SMEM((self.batch_padded,), I32),
            "base": pltpu.SMEM((self.batch_padded,), I32),
            "emitted": pltpu.SMEM((self.batch_padded * VERIFY,), I32),
            "dbg_gates": pltpu.VMEM((24, self.mhc.lanes), F32),
            "dbg_sem": pltpu.SemaphoreType.DMA(()),
            "out_sem": pltpu.SemaphoreType.DMA(()),
        }
        if not self.residual_hbm:
            refs["residual"] = pltpu.VMEM((p, mhc.WIDTH), BF16)
        if self.sub_live:
            refs["sub_live"] = pltpu.VMEM((self.rows, HIDDEN), F32)
        refs |= add_prefix(self.mhc.scratch(), "mhc_")
        # One weight slot: boundaries never overlap, so the next boundary's
        # weights stream in as soon as the current one has read its own.
        slot = mhc.MhcSpec.weight_scratch(1)
        if self.fn_scoped:  # in each boundary's scope
            del slot["fn"]
        refs |= add_prefix(slot, "mhc_")
        refs |= add_prefix(self.mhc.gate_scratch(), "gate_")
        refs |= add_prefix(self.markov_gather.scratch(), "ag_markov_")
        keep_in, _ = _split(self.input_scratch())
        attention = add_prefix(self.attention.scratch(), "at_")
        keep_attn = attention if self.lifetime else _split(attention)[0]
        keep_moe, _ = _split(add_prefix(self.moe.scratch(), "mo_"))
        if self.moe_early:
            keep_moe |= self._moe_early_scratch()
        if self.embed_lifetime:
            refs |= add_prefix(self.embedding.scratch(), "emb_")
        return refs | keep_in | keep_attn | keep_moe

    def _moe_early_scratch(self) -> dict[str, Any]:
        moe_refs = add_prefix(self.moe.scratch(), "mo_")
        early = ("mo_router", "mo_sup_", "mo_sdn_")
        return {k: v for k, v in moe_refs.items() if k.startswith(early)}

    def scoped_scratch(self) -> dict[str, dict[str, Any]]:
        embed = (
            {} if self.embed_lifetime else add_prefix(self.embedding.scratch(), "emb_")
        )
        moe_scoped = _split(add_prefix(self.moe.scratch(), "mo_"))[1]
        if self.moe_early:
            moe_scoped = {
                k: v
                for k, v in moe_scoped.items()
                if k not in self._moe_early_scratch()
            }
        return {
            "embed": embed,
            "input": _split(self.input_scratch())[1],
            "boundary": self.boundary_scratch(),
            "attention": (
                {}
                if self.lifetime
                else _split(add_prefix(self.attention.scratch(), "at_"))[1]
            ),
            "moe": moe_scoped,
            "head": self.head_scratch(),
        }

    def vmem_plan(self) -> dict[str, float]:
        """MiB per region; the attention region includes its sublayer's
        nested scopes (queries, input chain, output; DP: the exchanges)."""
        mib = 2**20
        plan = {"persistent": _vmem_bytes(self.persistent_scratch()) / mib}
        for name, scratch in self.scoped_scratch().items():
            plan[name] = _vmem_bytes(scratch) / mib
        sub = self.attention
        nested = sub.vmem_bytes() - _vmem_bytes(sub.scratch())
        plan["attention"] += nested / mib
        m = self.moe
        if m.ar_scoped:  # the scopes the MoE layer opens itself
            inner = max(
                _vmem_bytes(m.visit_scope()), _vmem_bytes(m.all_reduce_spec.buffers())
            )
            plan["moe"] += inner / mib
        plan["peak"] = plan["persistent"] + max(
            v for k, v in plan.items() if k != "persistent"
        )
        return {k: round(v, 2) for k, v in plan.items()}


# -- main_proj: per-channel FP8 streamed along the contraction ------------------------


@dataclasses.dataclass(frozen=True)
class KSplitSpec:
    """A per-channel FP8 product whose weight streams in ``k_chunk``-row
    pieces of the contraction, all ``n`` columns at once (one rank's 640
    columns of ``main_proj``). Mosaic's FP8 product of 128-column pieces
    rounds differently from XLA's single dot; whole-width pieces of K = 5120
    summed in FP32 are bit-identical to it."""

    rows: int
    k: int
    n: int
    k_chunk: int = 5120
    depth: int = 2
    quant: str = "divide"

    def __post_init__(self):
        if self.k % self.k_chunk or self.rows % 8 or self.n % LANES:
            raise ValueError("whole K chunks, rows of 8 and lane-tile columns")

    @property
    def chunks(self) -> int:
        return self.k // self.k_chunk

    @property
    def slots(self) -> int:
        return min(self.depth, self.chunks)

    @property
    def lhs_rows(self) -> int:
        return round_up(self.rows, dense.LHS_ROWS)

    def weight_shape(self, layers: int) -> tuple[int, ...]:
        return (layers, self.k, self.n)

    def scale_shape(self, layers: int) -> tuple[int, ...]:
        return (layers, self.n // LANES, LANES)

    def scratch(self) -> dict[str, Any]:
        return {
            "ring": pltpu.VMEM((self.slots, self.k_chunk, self.n), FP8),
            "ring_sem": pltpu.SemaphoreType.DMA((self.slots,)),
            "scales": pltpu.VMEM((self.n // LANES, LANES), F32),
            "scale_sem": pltpu.SemaphoreType.DMA((1,)),
            "lhs": pltpu.VMEM((self.lhs_rows, self.k), FP8),
            "row_factor": pltpu.VMEM((self.lhs_rows, 1), F32),
            "acc": pltpu.VMEM((self.lhs_rows, self.n), F32),
        }


class KSplitStream:
    """The product of ``spec`` over HBM ``weight`` / ``scales`` and ``refs``."""

    def __init__(self, spec: KSplitSpec, weight, scales, refs: dict):
        self.spec, self.weight, self.scales, self.refs = spec, weight, scales, refs

    def _copy(self, layer, chunk: int):
        spec, refs = self.spec, self.refs
        slot = chunk % spec.slots
        return pltpu.make_async_copy(
            self.weight.at[layer, pl.ds(chunk * spec.k_chunk, spec.k_chunk)],
            refs["ring"].at[slot],
            refs["ring_sem"].at[slot],
        )

    def _scale_copy(self, layer):
        refs = self.refs
        return pltpu.make_async_copy(
            self.scales.at[layer], refs["scales"], refs["scale_sem"].at[0]
        )

    def start(self, layer) -> None:
        for chunk in range(self.spec.slots):
            self._copy(layer, chunk).start()
        self._scale_copy(layer).start()

    def __call__(self, x, layer, out) -> None:
        """``out`` [rows, n] = ``x @ W[layer]`` scaled (``out``'s dtype);
        ``x`` is a ref or ``x(start, size)`` returning those rows (quantized
        in blocks of :data:`dense.QUANT_BLOCK` rows)."""
        spec, refs = self.spec, self.refs
        block = min(spec.rows, dense.QUANT_BLOCK)
        for start in range(0, spec.rows, block):
            size = min(block, spec.rows - start)
            values = x(start, size) if callable(x) else x[start : start + size]
            q, factor = dense.quantize_rows(values, spec.quant)
            refs["lhs"][start : start + size] = q
            refs["row_factor"][start : start + size] = factor
        if spec.lhs_rows > spec.rows:
            pad = spec.lhs_rows - spec.rows
            refs["lhs"][spec.rows :] = jnp.zeros((pad, spec.k), FP8)
        for chunk in range(spec.chunks):
            slot = chunk % spec.slots
            self._copy(layer, chunk).wait()
            part = lax.dot_general(
                refs["lhs"][:, pl.ds(chunk * spec.k_chunk, spec.k_chunk)],
                refs["ring"][slot],
                (((1,), (0,)), ((), ())),
                preferred_element_type=F32,
            )
            if chunk == 0:
                refs["acc"][...] = part
            else:
                refs["acc"][...] += part
            if chunk + spec.slots < spec.chunks:
                self._copy(layer, chunk + spec.slots).start()
        self._scale_copy(layer).wait()
        column_scale = jnp.concatenate(
            [refs["scales"][j : j + 1, :] for j in range(spec.n // LANES)], axis=1
        )
        acc = refs["acc"][: spec.rows]
        out[...] = ((acc * refs["row_factor"][: spec.rows]) * column_scale).astype(
            out.dtype
        )


# -- mHC boundaries in row tiles ------------------------------------------------------


class Boundaries:
    """The draft's mHC boundaries over row tiles of the residual stream, in
    VMEM ``[padded, 20480]`` BF16 or in HBM (large B: each tile streams in and
    out through two slots). The forms are the stock ones at the draft's row
    counts (``5 B``, never a multiple of 16, so the XLA paths):

    * :meth:`first`: the embedding in four copies and the stock
      ``pre(pre_mix=None)`` with the identity pre (``delayed_pre_flat`` and
      the FP32-weight norm);
    * :meth:`post_pre`: ``_post_pre_rms_jax``'s XLA fallback: the post streams
      in FP32 in ``mhc_post`` order, rounded to BF16 into the residual; the
      collapse with the incoming pre of the UNROUNDED streams (compiled XLA
      drops the stream's BF16 round trip before the collapse); the
      FP32-weight RMSNorm; the gates of the new residual;
    * :meth:`final`: ``mhc_post`` (rounded), the collapse of the rounded
      streams and vLLM's norm (normalized values rounded, times the BF16
      weight).

    Per tile the mix projection of the new residual rows (the stock NN
    product, independent of the rows around it) and the square sums
    (:meth:`mhc.Mhc.pre`'s order) go to the projection buffer; the gates of
    all rows follow the tiles (:func:`mhc.gates`) and are also kept per row
    in ``gate_rows`` for the next boundary's tiles."""

    def __init__(self, spec, m: mhc.Mhc, refs: dict, residual):
        self.spec, self.m, self.refs, self.residual = spec, m, refs, residual
        self.gates = strip_prefix(refs, "gate_")

    def _tiles(self, body, scoped, *, load=True, store=True) -> None:
        """``body(rows, res)`` per tile: ``rows`` the tile's row range of the
        VMEM row arrays, ``res`` its residual rows in VMEM [tile, 20480]."""
        spec = self.spec
        tile = spec.boundary_tile
        n = spec.padded // tile
        if not spec.residual_hbm:

            @pl.loop(0, n)
            def _(t):
                rows = pl.ds(pl.multiple_of(t * tile, tile), tile)
                body(rows, self.residual.at[rows])

            return
        buf, sem = scoped["res_tile"], scoped["res_sem"]

        def copy(t, slot, out: bool):
            rows = pl.ds(pl.multiple_of(t * tile, tile), tile)
            hbm, vmem = self.residual.at[rows], buf.at[slot]
            src, dst = (vmem, hbm) if out else (hbm, vmem)
            return pltpu.make_async_copy(src, dst, sem.at[int(out), slot])

        if load:
            copy(0, 0, False).start()

        @pl.loop(0, n)
        def _(t):
            slot = lax.rem(t, 2)
            other = 1 - slot

            @pl.when(t + 1 < n)
            def _():
                if store:

                    @pl.when(t >= 1)
                    def _():
                        copy(t - 1, other, True).wait()

                if load:
                    copy(t + 1, other, False).start()

            if load:
                copy(t, slot, False).wait()
            body(pl.ds(pl.multiple_of(t * tile, tile), tile), buf.at[slot])
            if store:
                copy(t, slot, True).start()

        if store:
            copy(n - 1, (n - 1) % 2, True).wait()
            if n >= 2:
                copy(n - 2, (n - 2) % 2, True).wait()

    def _columns(self, rows):
        g = self.refs["gate_rows"][rows, :]
        pre = [g[:, k : k + 1] for k in range(mhc.HC)]
        post = [g[:, 4 + k : 5 + k] for k in range(mhc.HC)]
        comb = [
            [g[:, 8 + 4 * i + j : 9 + 4 * i + j] for j in range(mhc.HC)]
            for i in range(mhc.HC)
        ]
        return pre, post, comb

    def _tile(self, rows, res, x_ref, value_out, *, slot, form, columns=1280):
        """One tile of a boundary ``form``: "first" (``x_ref`` the embedding
        rows), "post_pre" or "final" (``x_ref`` the sublayer output)."""
        m, spec = self.m, self.spec
        hc = mhc.HC
        pre, post, comb = self._columns(rows)
        tile = res.shape[0]
        residual_acc = jnp.zeros((tile, LANES), F32)
        value_acc = jnp.zeros((tile, LANES), F32)
        for start in range(0, HIDDEN, columns):
            cs = pl.ds(start, columns)
            x = x_ref[rows, cs]
            if form == "first":
                xb = x.astype(BF16)
                for j in range(hc):
                    res[:, pl.ds(j * HIDDEN + start, columns)] = xb
                news = [xb.astype(F32)] * hc
                source = news
            else:
                x = x.astype(BF16).astype(F32)
                streams = [
                    res[:, pl.ds(i * HIDDEN + start, columns)].astype(F32)
                    for i in range(hc)
                ]
                accs = []
                for j in range(hc):
                    acc = post[j] * x
                    for i in range(hc):
                        acc = acc + comb[i][j] * streams[i]
                    accs.append(acc)
                news = []
                for j in range(hc):
                    new = accs[j].astype(BF16)
                    res[:, pl.ds(j * HIDDEN + start, columns)] = new
                    news.append(new.astype(F32))
                source = news if form == "final" else accs
            if form != "final":
                for j in range(hc):
                    residual_acc = residual_acc + m._sum_squares(news[j], columns)
            terms = [pre[k] * source[k] for k in range(hc)]
            value = ((terms[0] + terms[2]) + (terms[1] + terms[3])).astype(BF16)
            value_out[rows, cs] = value
            value_acc = value_acc + m._sum_squares(value.astype(F32), columns)
        mean = jnp.sum(value_acc, axis=1, keepdims=True) / HIDDEN
        inverse_rms = lax.rsqrt(mean + spec.mhc.constants.norm_eps)
        for start in range(0, HIDDEN, columns):
            cs = pl.ds(start, columns)
            weight = m._norm_weight(start // columns, columns, slot)
            values = value_out[rows, cs].astype(F32) * inverse_rms
            if form == "final":
                value_out[rows, cs] = values.astype(BF16) * weight.astype(BF16)
            else:
                value_out[rows, cs] = (values * weight).astype(BF16)
        if form == "final":
            return
        squares = jnp.sum(residual_acc, axis=1, keepdims=True) / mhc.WIDTH * mhc.WIDTH
        projected = jnp.dot(res[...], m.refs["fn"][slot], preferred_element_type=F32)
        lane = lax.broadcasted_iota(I32, projected.shape, 1)
        self.refs["mhc_projection"][rows, :] = jnp.where(
            lane == mhc.SQUARE_LANE, squares, projected
        )

    def _gates(self, slot) -> None:
        """The gates of every row from the projection buffer (the tail of
        :meth:`mhc.Mhc._mix_gates`), also kept per row in ``gate_rows``."""
        spec, refs = self.spec, self.refs
        rows, lanes = spec.padded, spec.mhc.lanes
        proj = refs["mhc_projection"]
        if lanes > rows:
            proj[rows:, :] = jnp.zeros((lanes - rows, LANES), F32)
        transposed = proj[...].T
        mixes = mhc.MIXES
        mix = (
            transposed[:mixes]
            + transposed[mixes : 2 * mixes]
            + transposed[2 * mixes : 3 * mixes]
        )
        square_row = transposed[mhc.SQUARE_LANE : mhc.SQUARE_LANE + 1]
        pre, post, comb = mhc.gates(
            mix, square_row, self.m.refs["params"].at[slot], spec.mhc.constants
        )
        self.gates["pre"][...] = pre
        self.gates["post"][...] = post
        self.gates["comb"][...] = comb
        parts = [mhc._rows_of(pre, lanes), mhc._rows_of(post, lanes)]
        parts += [mhc._rows_of(comb[i], lanes) for i in range(mhc.HC)]
        refs["gate_rows"][...] = jnp.concatenate(parts, axis=1)[:rows]

    def _run(self, form, x_ref, value_out, boundary, scoped) -> None:
        m = self.m
        m.wait_params(boundary, 0)
        if form != "final":
            m.wait_fn(boundary, 0)

        def body(rows, res):
            self._tile(rows, res, x_ref, value_out, slot=0, form=form)

        self._tiles(body, scoped, load=form != "first", store=form != "final")
        if form != "final":
            self._gates(0)

    def first(self, embedded, value_out, scoped) -> None:
        """Boundary 0 from the embedding rows ``embedded`` [padded, 5120]."""
        refs = self.refs
        column = lax.broadcasted_iota(I32, refs["gate_rows"].shape, 1)
        refs["gate_rows"][...] = jnp.where(column == 0, 1.0, 0.0).astype(F32)
        self._run("first", embedded, value_out, 0, scoped)

    def post_pre(self, x_ref, value_out, boundary, scoped) -> None:
        self._run("post_pre", x_ref, value_out, boundary, scoped)

    def final(self, x_ref, value_out, scoped) -> None:
        self._run("final", x_ref, value_out, FINAL_BOUNDARY, scoped)


# -- phase 2: draft input ---------------------------------------------------------


class DraftInput:
    """``main_x`` and the context KV of the verify rows over scratch ``refs``
    (:meth:`DraftSpec.input_scratch`), HBM ``main_w`` / ``main_s`` (this
    rank's 640 columns of ``main_proj``) and ``ctx_w`` / ``ctx_s`` (the KV
    columns of the three draft layers' fused weights)."""

    def __init__(self, spec: DraftSpec, weights: dict, refs: dict, rank):
        self.spec, self.refs = spec, refs
        self.main = KSplitStream(
            spec.main_proj,
            weights["main_w"],
            weights["main_s"],
            strip_prefix(refs, "mp_"),
        )
        self.gather = collectives.AllGather(
            spec.main_gather, strip_prefix(refs, "ag_main_"), rank
        )
        self.context = dense.DenseStream(
            spec.context_kv,
            weights["ctx_w"],
            weights["ctx_s"],
            strip_prefix(refs, "ck_"),
        )

    def start(self) -> None:
        self.main.start(0)
        self.context.start(0)

    def __call__(
        self, features, main_norm, gamma_kv, rope_rows, main_x, context_kv, call
    ):
        """``features`` HBM [Tp, 15360] BF16 (read in row blocks);
        ``main_norm`` [1, 5120] BF16; ``gamma_kv`` [3, 512] BF16 (the draft
        layers' kv_norm); ``rope_rows`` [Tp, 64] FP32 at the verify positions;
        ``call`` counts this chain's all-gather calls (slot parity). Writes
        ``main_x`` [Tp, 5120] BF16 and ``context_kv`` [3, Tp, 512] FP32 (BF16
        values)."""
        spec, refs = self.spec, self.refs
        t = spec.verify_padded

        def feature_rows(start, size):
            copy = pltpu.make_async_copy(
                features.at[pl.ds(start, size)],
                refs["features"].at[pl.ds(0, size)],
                refs["features_sem"],
            )
            copy.start()
            copy.wait()
            return refs["features"][pl.ds(0, size), :]

        self.main(feature_rows, 0, refs["main_part"].at[pl.ds(0, t)])
        source = {spec.shard(r): r for r in range(spec.ranks)}
        rows = spec.gather_rows
        for k in range(spec.gather_pieces):
            first = k * rows
            gathered = self.gather(
                refs["main_part"][pl.ds(first, rows), :], lax.rem(call + k, 2)
            )
            pieces = []
            for shard in range(spec.ranks):
                offset = shard * spec.main_columns - spec.main_window_start(shard)
                window = gathered[source[shard]]
                pieces.append(window[:, offset : offset + spec.main_columns])
            joined = jnp.concatenate(pieces, axis=1).astype(F32)
            size = min(rows, t - first)
            main_x[pl.ds(first, size), :] = attn_input.native_rms_norm(
                joined[:size], main_norm[...], EPS
            )
        cos, sin = attn_input.rope_coefficients(rope_rows[...])
        for layer in range(LAYERS):
            nxt = layer + 1 if layer + 1 < LAYERS else None
            self.context(main_x, layer, refs["ctx_proj"], next_layer=nxt)
            kv = attn_input.native_rms_norm(
                refs["ctx_proj"][...].astype(F32), gamma_kv[pl.ds(layer, 1), :], EPS
            )
            tail = attn_input.rotate_tail(kv[:, KV - LANES :], cos, sin)
            context_kv[layer] = jnp.concatenate(
                (kv[:, : KV - LANES].astype(F32), tail.astype(F32)), axis=1
            )


# -- phase 4: head and Markov chain --------------------------------------------------


class DraftHead(head.Head):
    """The vocab-sharded head writing this rank's BF16 logits (the draft's
    head runs at the model dtype) instead of picking."""

    def logits(self, hidden, out, *, hbm: bool = False) -> None:
        """``out`` [padded_rows, shard_padded] = ``bf16(hidden @ shard^T)``:
        VMEM FP32 (BF16 values), or with ``hbm`` an HBM BF16 array written
        tile by tile through ``logit_stage``. Columns past the shard hold
        garbage. Expects :meth:`start`."""
        spec, refs = self.spec, self.refs

        def stage_copy(tile, stage):
            return pltpu.make_async_copy(
                refs["logit_stage"].at[stage],
                out.at[:, pl.ds(tile * spec.tile_rows, spec.tile_rows)],
                refs["logit_sem"].at[stage],
            )

        def body(tile, carry):
            slot = lax.rem(tile, spec.depth)
            self._wait_tile(tile, slot)
            acc = lax.dot_general(
                hidden[...],
                refs["ring"][slot],
                (((1,), (1,)), ((), ())),
                preferred_element_type=F32,
            )

            @pl.when(tile + spec.depth < spec.tiles)
            def _():
                self._start_tile(tile + spec.depth, slot)

            if hbm:
                stage = lax.rem(tile, 2)

                @pl.when(tile >= 2)
                def _():
                    stage_copy(tile - 2, stage).wait()

                refs["logit_stage"][stage] = acc.astype(BF16)
                stage_copy(tile, stage).start()
            else:
                start = pl.multiple_of(tile * spec.tile_rows, LANES)
                out[:, pl.ds(start, spec.tile_rows)] = acc.astype(BF16).astype(F32)
            return carry

        lax.fori_loop(0, spec.tiles, body, 0)
        if hbm:
            for tile in range(max(0, spec.tiles - 2), spec.tiles):
                stage_copy(tile, tile % 2).wait()


def _column_of(values, rows: int):
    """Scalars ``values[b]`` -> an int32 column [rows, 1] (zero past)."""
    row = lax.broadcasted_iota(I32, (rows, 1), 0)
    out = jnp.zeros((rows, 1), I32)
    for b, value in enumerate(values):
        out = jnp.where(row == b, value, out)
    return out


class Markov:
    """The sequential greedy Markov chain over this rank's logit columns:
    ``w1`` HBM u32 [vocab, 128] (:func:`pack_markov_embed`, replicated),
    ``w2`` HBM BF16 [shard_padded, 256] (this rank's rows of the stock
    ``markov_w2``, :func:`pack_markov_head`), copied once into VMEM."""

    def __init__(self, spec: DraftSpec, refs: dict, w1, w2, rank):
        self.spec, self.refs, self.w1, self.w2, self.rank = spec, refs, w1, w2, rank
        self.gather = collectives.AllGather(
            spec.markov_gather, strip_prefix(refs, "ag_markov_"), rank
        )

    def _w2_copy(self):
        refs = self.refs
        return pltpu.make_async_copy(self.w2, refs["w2"], refs["w2_sem"].at[0])

    def start(self) -> None:
        self._w2_copy().start()

    def _embed(self, tokens):
        """``markov_w1`` rows of ``tokens`` (scalars, one per request) as BF16
        [8, 256]: one two-line DMA per request (a line is 512 bytes)."""
        spec, refs = self.spec, self.refs
        copies, offsets = [], []
        for b, token in enumerate(tokens):
            first = jnp.minimum(token, VOCAB - 2)
            offsets.append(token - first)
            copy = pltpu.make_async_copy(
                self.w1.at[pl.ds(first, 2)],
                refs["e_lines"].at[pl.ds(2 * b, 2)],
                refs["e_sem"].at[0],
            )
            copy.start()
            copies.append(copy)
        for copy in copies:
            copy.wait()
        bp = spec.batch_padded
        even = refs["e_lines"][pl.ds(0, bp, stride=2), :]
        odd = refs["e_lines"][pl.ds(1, bp, stride=2), :]
        words = jnp.where(_column_of(offsets, bp) == 1, odd, even)
        low = lax.bitcast_convert_type(words << 16, F32)
        high = lax.bitcast_convert_type(words & U32(0xFFFF0000), F32)
        return jnp.concatenate((low, high), axis=1).astype(BF16)

    def _to_scalars(self, column):
        """An int32 column [8, 1] -> its first ``requests`` values as scalars."""
        refs = self.refs
        refs["tok_v"][...] = jnp.broadcast_to(column, refs["tok_v"].shape)
        copy = pltpu.make_async_copy(
            refs["tok_v"], refs["tok_s"], refs["tok_sem"].at[0]
        )
        copy.start()
        copy.wait()
        return [refs["tok_s"][b, 0] for b in range(self.spec.requests)]

    def _slot_copy(self, logits_hbm, i: int):
        spec, refs = self.spec, self.refs
        bp = spec.batch_padded
        return pltpu.make_async_copy(
            logits_hbm.at[pl.ds(i * bp, bp)],
            refs["slot_logits"].at[i % 2],
            refs["slot_sem"].at[i % 2],
        )

    def __call__(self, logits, anchors, drafts_out, slot_base, logits_hbm=None) -> list:
        """Five greedy draft tokens per request into ``drafts_out`` [8, 128]
        int32 (lane ``i`` = slot ``i``; also returned as scalars per slot).
        ``logits`` [head rows, shard_padded] BF16 in slot-major rows;
        ``anchors`` the requests' anchor scalars; ``slot_base`` the first
        all-gather slot (alternates over the five calls)."""
        spec, refs = self.spec, self.refs
        bp = spec.batch_padded
        hspec = spec.head
        shard = hspec.shard
        self._w2_copy().wait()
        lane = lax.broadcasted_iota(I32, (bp, LANES), 1)
        tokens = list(anchors)
        out = jnp.zeros((bp, LANES), I32)
        slots = []
        mb = spec.markov_block
        offset = spec.shard_index(self.rank) * shard
        if logits_hbm is not None:
            self._slot_copy(logits_hbm, 0).start()
        for i in range(BLOCK):
            e = self._embed(tokens)
            if logits_hbm is not None:
                if i + 1 < BLOCK:
                    self._slot_copy(logits_hbm, i + 1).start()
                self._slot_copy(logits_hbm, i).wait()
            for first in range(0, bp, mb):
                eb = e[first : first + mb]
                if spec.markov_layout == "nn":
                    bias = lax.dot_general(
                        eb,
                        refs["w2"][...],
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=F32,
                    ).astype(BF16)
                else:
                    bias = lax.dot_general(
                        eb,
                        refs["w2"][...],
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=F32,
                    ).astype(BF16)
                if logits_hbm is not None:
                    base = refs["slot_logits"][i % 2, pl.ds(first, mb), :].astype(F32)
                else:
                    base = logits[pl.ds(i * bp + first, mb), :]
                scores = (base + bias.astype(F32)).astype(BF16).astype(F32)
                lane_b = lax.broadcasted_iota(I32, (mb, LANES), 1)
                best_value = jnp.full((mb, LANES), -jnp.inf, F32)
                best_index = jnp.zeros((mb, LANES), I32)
                for part in range(hspec.shard_padded // LANES):
                    column = lane_b + part * LANES
                    value = scores[:, part * LANES : (part + 1) * LANES]
                    value = jnp.where(column < shard, value, -jnp.inf)
                    take = head._better(value, best_value)
                    best_value = jnp.where(take, value, best_value)
                    best_index = jnp.where(take, column, best_index)
                value, index = head._lane_pick(best_value, best_index)
                global_index = (index + offset).astype(F32)
                refs["payload"][first : first + mb] = jnp.where(
                    lane_b == 0, value, global_index
                )
            gathered = self.gather(refs["payload"][...], lax.rem(slot_base + i, 2))
            values = [gathered[r][:, 0:1] for r in range(spec.ranks)]
            indices = [gathered[r][:, 1:2] for r in range(spec.ranks)]
            any_nan = head.functools_or([jnp.isnan(v) for v in values])
            top = values[0]
            for v in values[1:]:
                top = jnp.maximum(top, jnp.where(jnp.isnan(v), -jnp.inf, v))
            pick = jnp.full((bp, 1), np.float32(2**30), F32)
            for v, j in zip(values, indices):
                hit = (any_nan & jnp.isnan(v)) | (~any_nan & (v == top))
                pick = jnp.minimum(pick, jnp.where(hit, j, np.float32(2**30)))
            picked = pick.astype(I32)
            out = jnp.where(lane == i, picked, out)
            tokens = self._to_scalars(picked)
            slots.append(tokens)
        drafts_out[...] = out
        return slots


# -- the whole draft step -------------------------------------------------------------

WEIGHT_NAMES = (
    "embed",  # packed u32 [vocab * 20, 128] (head.pack_embedding), replicated
    "rope_pairs",  # [ceil(max / 2), 128] FP32, theta 10000 plain, paired
    "main_w",
    "main_s",
    "ctx_w",
    "ctx_s",
    "qa_w",
    "qa_s",
    "qb_w",
    "qb_s",
    "wa",
    "sa",
    "wb",
    "sb",
    "mhc_fn",  # [6, 20480, 128] BF16
    "mhc_params",  # [7, 72, 128] FP32 (6 boundaries + the final norm)
    "router_w",
    "router_b",
    "shared_w13",
    "shared_s13",
    "shared_w2",
    "shared_s2",
    "x_w13",
    "x_w1s",
    "x_w2",
    "x_w2s",
    "head_w",  # this rank's lm_head rows [16160, 5120] BF16
    "markov_w1",  # packed u32 [vocab, 128], replicated
    "markov_w2",  # this rank's rows [shard_padded, 256] BF16
)
SCALAR_NAMES = (
    "live",  # [1]
    "first",  # [B] first verify position p
    "targets",  # [B * 6]
    "drafts",  # [B * 5]
    "thresholds",  # [8] synthetic acceptance
    "seed",  # [2] (seed, step)
    "swa_pages",  # [B * swa_columns]
    "swa_first",  # [B]
    "swa_min",  # [B]
    "prior",  # [B * 3] this step's Engram history
    "mapped",  # [>= B * 6] the verify rows' mapped ids
)
VMEM_NAMES = (
    "main_norm",  # [1, 5120] BF16
    "gamma_q",  # [3, 1280] BF16
    "gamma_kv",  # [3, 512] BF16
    "sink",  # [3, 8, 1] FP32, this rank's heads
)
OUT_NAMES = (
    "drafts_out",  # [bp, 128] int32 (bp = batch_padded)
    "accept_out",  # [bp, 128] int32: lanes 0 count, 1 anchor, 2 base, 8.. emitted
    "carry_out",  # [8, 128] int32: the next step's carry (_carry_lanes)
    "ctx_kv_out",  # [3, Tp, 512] FP32 (HBM): context rows for the commit
    "block_kv_out",  # [3, padded, 512] FP32 (HBM): block rows for the commit
)
DEBUG_NAMES = (
    "main_x_out",  # [Tp, 5120] BF16
    "value_out",  # [3, 2, padded, 5120] BF16: each sublayer's input
    "sub_out_dbg",  # [3, 2, padded, 5120] BF16: each sublayer's output
    "hidden_out",  # [padded, 5120] BF16 final normalized hidden
    "gates_dbg",  # [6, 24, 128] FP32: pre, post, comb of each boundary (lanes = rows)
    "residual_dbg",  # [6, padded, 20480] BF16: the residual after each boundary
)


def weight_shapes(spec: DraftSpec, max_position: int):
    """HBM operands of one rank: name -> (shape, dtype)."""
    att, mo = spec.attention, spec.moe
    i, o = att.input, att.output
    hs = spec.head
    shapes = {
        "embed": ((VOCAB * head.EMBED_LINES, LANES), U32),
        # Whole 8-row tiles: with any other count the device's default layout
        # is not the kernel's, and XLA converts the whole table every step.
        "rope_pairs": ((round_up(max_position, 16) // 2, LANES), F32),
        "main_w": (spec.main_proj.weight_shape(1), FP8),
        "main_s": (spec.main_proj.scale_shape(1), F32),
        "ctx_w": (spec.context_kv.weight_shape(LAYERS), FP8),
        "ctx_s": (spec.context_kv.scale_shape(LAYERS), F32),
        "qa_w": (i.qa.weight_shape(LAYERS), FP8),
        "qa_s": (i.qa.scale_shape(LAYERS), F32),
        "qb_w": (i.qb.weight_shape(LAYERS), FP8),
        "qb_s": (i.qb.scale_shape(LAYERS), F32),
        "wa": (o.wo_a.weight_shape(LAYERS), FP8),
        "sa": (o.wo_a.scale_shape(LAYERS), F32),
        "wb": (o.wo_b.weight_shape(LAYERS), FP8),
        "sb": (o.wo_b.scale_shape(LAYERS), F32),
        "mhc_fn": ((2 * LAYERS, mhc.WIDTH, LANES), BF16),
        "mhc_params": ((2 * LAYERS + 1, mhc.PARAM_ROWS, LANES), F32),
        "head_w": ((hs.shard, HIDDEN), BF16),
        "markov_w1": ((VOCAB, LANES), U32),
        "markov_w2": (spec.markov_w2_shape, BF16),
    }
    for name, value in mo.shapes(LAYERS).items():
        shapes[name] = value
    return {name: shapes[name] for name in WEIGHT_NAMES if name in shapes}


class Draft:
    """One draft step over HBM ``w``, SMEM ``s``, VMEM inputs ``v``, outputs
    ``o`` and the kernel-lifetime scratch ``refs``; SWA pools ``pools`` (HBM
    [3, pages, 128, 128] int32, one per draft layer)."""

    def __init__(self, spec: DraftSpec, w, s, v, o, refs, pools, rank):
        self.spec, self.w, self.s, self.v, self.o = spec, w, s, v, o
        self.refs, self.pools, self.rank = refs, pools, rank
        self.mhc = mhc.Mhc(
            spec.mhc, strip_prefix(refs, "mhc_"), w["mhc_fn"], w["mhc_params"]
        )
        self.gates = strip_prefix(refs, "gate_")
        residual = o["residual_hbm"] if spec.residual_hbm else refs["residual"]
        self.boundaries = Boundaries(spec, self.mhc, refs, residual)
        self.residual = residual

    # -- scalars -------------------------------------------------------------

    def _block_inputs(self) -> None:
        """Acceptance, then the block's ids and positions, the context rows'
        positions and every attention call's scalars into SMEM."""
        spec, s, refs = self.spec, self.s, self.refs
        out = {k: refs[k] for k in ("count", "anchor", "base", "emitted")}
        accept(spec.requests, s, out, synthetic=spec.synthetic)
        live = s["live"][0]
        ga, cols = spec.group_requests, spec.attention.swa_columns
        for t in range(spec.padded):
            refs["block_ids"][t] = jnp.int32(0)
            refs["block_pos"][t] = jnp.int32(0)
        for t in range(spec.verify_padded):
            refs["ctx_rows_pos"][t] = jnp.int32(0)
        for b in range(spec.requests):
            alive = b < live
            for i in range(BLOCK):
                t = b * BLOCK + i
                refs["block_ids"][t] = jnp.where(
                    i == 0, refs["anchor"][b], jnp.int32(NOISE)
                ) * alive.astype(I32)
                refs["block_pos"][t] = jnp.where(alive, refs["base"][b] + i, 0)
            for j in range(VERIFY):
                refs["ctx_rows_pos"][b * VERIFY + j] = jnp.where(
                    alive, s["first"][b] + j, 0
                )
        for g in range(spec.groups):
            refs["g_live"][g, 0] = jnp.clip(live - g * ga, 0, ga)
            for t in range(spec.group_padded):
                row = g * spec.group_padded + t
                refs["g_pos"][g, t] = refs["block_pos"][row] if row < spec.padded else 0
            for r in range(ga):
                b = g * ga + r
                real = b < spec.requests
                alive = (b < live) if real else False
                refs["g_swa_first"][g, r] = s["swa_first"][b] if real else 0
                refs["g_swa_min"][g, r] = s["swa_min"][b] if real else 0
                # Bound: each layer's own units (table l at l * B * cols).
                for layer in range(LAYERS if spec.swa_banks else 1):
                    table = layer * spec.requests * cols
                    for k in range(cols):
                        page = s["swa_pages"][table + b * cols + k] if real else 0
                        at = (layer * spec.groups + g) * ga * cols + r * cols + k
                        refs["g_swa_pages"][at] = page
                for j in range(VERIFY):
                    position = s["first"][b] + j if real else 0
                    refs["g_ctx_pos"][g, r * VERIFY + j] = jnp.where(
                        alive, position, -1
                    )

    def _core_scalars(self, g: int, layer=0) -> dict:
        refs = self.refs
        table = layer * self.spec.groups + g if self.spec.swa_banks else g
        width = self.spec.group_requests * self.spec.attention.swa_columns
        return {
            "positions": refs["g_pos"].at[g],
            "live": refs["g_live"].at[g],
            "swa_pages": refs["g_swa_pages"].at[pl.ds(table * width, width)],
            "swa_first": refs["g_swa_first"].at[g],
            "swa_min": refs["g_swa_min"].at[g],
            "context_positions": refs["g_ctx_pos"].at[g],
        }

    # -- sublayers -----------------------------------------------------------

    def _rows(self, ref, first: int, size: int):
        return ref.at[pl.ds(first, size)]

    def _sublayer_out(self, first: int, size: int):
        """Where a sublayer writes its live rows ``first .. first + size``."""
        refs, spec = self.refs, self.spec
        if spec.sub_live:
            return refs["sub_live"]
        return refs["sub_out"].at[pl.ds(first, size)]

    def _attention_sublayer(self, layer: int, g: int, refs: dict) -> DraftSublayer:
        spec = self.spec
        names = ("qa_w", "qa_s", "qb_w", "qb_s", "wa", "sa", "wb", "sb")
        ctx = spec.group_requests * VERIFY
        return DraftSublayer(
            spec.attention,
            {k: self.w[k] for k in names},
            self._core_scalars(g, layer),
            {"swa": self.pools if self.spec.swa_banks else self.pools.at[layer]},
            refs,
            self.rank,
            self.refs["ctx_kv"].at[layer],
            g * ctx,
        )

    def start_attention(self, call) -> None:
        """Issue the first attention call's input-chain chunks (kernel-lifetime
        rings)."""
        keep = {k[3:]: r for k, r in self.refs.items() if k.startswith("at_")}
        sub = self._attention_sublayer(0, 0, keep)
        sub.start(0, sub.input.positions(call))

    def _attention(self, layer: int, step) -> None:
        """Layer ``layer``'s attention, one call per request group; with
        kernel-lifetime rings each call's successor streams in behind it."""
        spec, v, refs = self.spec, self.v, self.refs
        keep = {k[3:]: r for k, r in refs.items() if k.startswith("at_")}
        rows = spec.group_padded
        live_rows = spec.group_rows
        calls = LAYERS * spec.groups

        def body(**scoped):
            sc = keep | {k[3:]: r for k, r in scoped.items()}
            for g in range(spec.groups):
                call = step * calls + layer * spec.groups + g
                sub = self._attention_sublayer(layer, g, sc)
                if "attn" in sc:  # tp8: the core's output rows
                    sc["attn"][...] = jnp.zeros(sc["attn"].shape, BF16)
                last = g + 1 == spec.groups
                if spec.lifetime:
                    if not last:
                        nxt = layer
                    else:
                        nxt = layer + 1 if layer + 1 < LAYERS else None
                else:
                    sub.start(layer, sub.input.positions(call))
                    nxt = None
                first = g * rows
                early = spec.moe_early and last
                sub(
                    self._rows(refs["value"], first, rows),
                    layer,
                    self._rows(refs["rope_block"], first, rows),
                    v["gamma_q"].at[pl.ds(layer, 1)],
                    v["gamma_kv"].at[pl.ds(layer, 1)],
                    v["sink"].at[layer],
                    self._sublayer_out(first, live_rows),
                    lax.rem(call, 2),
                    call=call,
                    next_layer=nxt,
                    before_reduce=(lambda: self.prefetch_moe(layer)) if early else None,
                )
                copy = pltpu.make_async_copy(
                    sc["kv"],
                    self.o["block_kv_out"].at[layer, pl.ds(first, rows)],
                    refs["out_sem"],
                )
                copy.start()
                copy.wait()

        scoped = spec.scoped_scratch()["attention"]
        if scoped:
            pl.run_scoped(body, **scoped)
        else:
            body()

    def _moe(self, layer: int, step) -> None:
        spec, w, refs = self.spec, self.w, self.refs
        names = [n for n in spec.moe.shapes(LAYERS)]
        weights = {k: w[k] for k in names}
        keep = {k[3:]: r for k, r in refs.items() if k.startswith("mo_")}
        mspec = spec.moe
        rows = BLOCK * spec.moe_requests
        live = self.s["live"][0] * BLOCK

        def body(**scoped):
            sc = keep | {k[3:]: r for k, r in scoped.items()}
            for g in range(spec.moe_groups):
                layer_moe = moe.MoELayer(mspec, weights, sc, self.rank)
                layer_moe.init()
                if not spec.moe_early:
                    layer_moe.prefetch(layer)
                first = g * rows
                layer_moe(
                    self._rows(refs["value"], first, mspec.rows_p),
                    self._sublayer_out(first, rows),
                    layer,
                    valid_rows=jnp.clip(live - first, 0, rows),
                    slot=0
                    if mspec.ar_scoped
                    else lax.rem((step * LAYERS + layer) * spec.moe_groups + g, 2),
                    expert_layer=layer,
                )

        pl.run_scoped(body, **spec.scoped_scratch()["moe"])

    def prefetch_moe(self, layer: int) -> None:
        """Issue ``layer``'s router and shared-expert copies (kernel-lifetime
        buffers) behind the attention."""
        spec = self.spec
        names = [n for n in spec.moe.shapes(LAYERS)]
        keep = {k[3:]: r for k, r in self.refs.items() if k.startswith("mo_")}
        moe.MoELayer(spec.moe, {k: self.w[k] for k in names}, keep, self.rank).prefetch(
            layer
        )

    def _publish(self) -> None:
        """The live rows of the last sublayer into the padded ``sub_out``."""
        spec, refs = self.spec, self.refs
        if not spec.sub_live:
            return
        value = refs["sub_live"][...]
        if spec.padded > spec.rows:
            pad = jnp.zeros((spec.padded - spec.rows, HIDDEN), F32)
            value = jnp.concatenate((value, pad), axis=0)
        refs["sub_out"][...] = value.astype(BF16)

    # -- boundaries ----------------------------------------------------------

    def _boundary(self, boundary: int, *, first: bool = False) -> None:
        """Boundary ``boundary`` into ``value`` (from the embedding rows in
        ``value`` when ``first``); prefetches the next boundary's weights."""
        spec, refs, m = self.spec, self.refs, self.mhc
        b = self.boundaries

        def body(**scoped):
            if spec.fn_scoped:  # this boundary's fn, cold, into its scope
                m.refs["fn"] = scoped["fn_slot"]
                for chunk in range(mhc.FN_CHUNKS):
                    m._fn_copy(boundary, 0, chunk).start()
            if first:
                b.first(refs["value"], refs["value"], scoped)
            else:
                b.post_pre(refs["sub_out"], refs["value"], boundary, scoped)

        scoped = spec.scoped_scratch()["boundary"]
        if scoped:
            pl.run_scoped(body, **scoped)
        else:
            body()
        if "gates_dbg" in self.o:
            g = self.gates
            comb = g["comb"][...].reshape(mhc.HC * mhc.HC, g["comb"].shape[-1])
            block = jnp.concatenate((g["pre"][...], g["post"][...], comb), axis=0)
            refs["dbg_gates"][...] = block
            self._debug("gates_dbg", boundary, refs["dbg_gates"])
            self._debug("residual_dbg", boundary, self.residual)
        nxt = boundary + 1
        m.start(nxt, 0, fn=nxt < FINAL_BOUNDARY and not spec.fn_scoped)

    def _final(self) -> None:
        spec, refs = self.spec, self.refs

        def body(**scoped):
            self.boundaries.final(refs["sub_out"], refs["value"], scoped)

        scoped = spec.scoped_scratch()["boundary"]
        if scoped:
            pl.run_scoped(body, **scoped)
        else:
            body()

    def _debug(self, name, index, ref) -> None:
        """Debug outputs live in HBM: one synchronous DMA from ``ref``."""
        if name not in self.o:
            return
        dst = self.o[name] if index is None else self.o[name].at[index]
        copy = pltpu.make_async_copy(ref, dst, self.refs["dbg_sem"])
        copy.start()
        copy.wait()

    # -- the step ------------------------------------------------------------

    def __call__(self, step) -> None:
        """Draft step ``step`` of the call (a traced counter: collective slots
        alternate with the calls' parity, ring positions follow them)."""
        spec, v, w, o, refs = self.spec, self.v, self.w, self.o, self.refs
        p, bp = spec.padded, spec.batch_padded

        def prologue():
            """Acceptance, the step's scalars and the first copies; runs while
            the draft input's first weight chunks fly."""
            self._block_inputs()
            if spec.lifetime:
                self.start_attention(step * LAYERS * spec.groups)
            if spec.embed_lifetime:
                head.Embedding(spec.embedding, strip_prefix(refs, "emb_")).start(
                    w["embed"], refs["block_ids"]
                )
            for name in ("value", "sub_out", "sub_live", "residual"):
                if name in refs:
                    refs[name][...] = jnp.zeros(refs[name].shape, refs[name].dtype)
            self.mhc.start(0, 0, fn=not spec.fn_scoped)
            attn_input.gather_rope_rows(
                refs["ctx_rows_pos"],
                spec.verify_padded,
                w["rope_pairs"],
                refs["rope_stage"].at[pl.ds(0, spec.verify_padded)],
                refs["rope_sem"],
                refs["rope_ctx"],
            )
            attn_input.gather_rope_rows(
                refs["block_pos"],
                p,
                w["rope_pairs"],
                refs["rope_stage"].at[pl.ds(0, p)],
                refs["rope_sem"],
                refs["rope_block"],
            )

        def input_body(**scoped):
            keep = {k: r for k, r in refs.items() if k.startswith("ag_main_")}
            sc = keep | scoped
            phase = DraftInput(spec, w, sc, self.rank)
            phase.start()
            prologue()
            phase(
                v["features"],
                v["main_norm"],
                v["gamma_kv"],
                refs["rope_ctx"],
                sc["main_x"],
                refs["ctx_kv"],
                step * spec.gather_pieces,
            )
            self._debug("main_x_out", None, sc["main_x"])

        pl.run_scoped(input_body, **spec.scoped_scratch()["input"])
        copy = pltpu.make_async_copy(refs["ctx_kv"], o["ctx_kv_out"], refs["out_sem"])
        copy.start()
        copy.wait()

        # First boundary: the embedding (in ``value``) in four copies.
        def embed_body(**scoped):
            embedding = head.Embedding(spec.embedding, strip_prefix(scoped, "emb_"))
            embedding.start(w["embed"], refs["block_ids"])
            embedding(w["embed"], refs["block_ids"], refs["value"])

        if spec.embed_lifetime:
            embedding = head.Embedding(spec.embedding, strip_prefix(refs, "emb_"))
            embedding(w["embed"], refs["block_ids"], refs["value"])
        else:
            pl.run_scoped(embed_body, **spec.scoped_scratch()["embed"])
        self._boundary(0, first=True)
        for layer in range(LAYERS):
            self._debug("value_out", (layer, 0), refs["value"])
            self._attention(layer, step)
            self._publish()
            self._debug("sub_out_dbg", (layer, 0), refs["sub_out"])
            self._boundary(2 * layer + 1)
            self._debug("value_out", (layer, 1), refs["value"])
            self._moe(layer, step)
            self._publish()
            self._debug("sub_out_dbg", (layer, 1), refs["sub_out"])
            if layer + 1 < LAYERS:
                self._boundary(2 * layer + 2)
        self._final()
        self._debug("hidden_out", None, refs["value"])
        hidden = refs["value"]
        markov_slot = step * BLOCK

        def head_body(**scoped):
            sc = {k: r for k, r in refs.items() if k.startswith("ag_markov_")} | scoped
            # Slot-major head rows: row i * bp + b = block row b * 5 + i.
            sc["head_in"][...] = jnp.zeros(sc["head_in"].shape, BF16)
            for b in range(spec.requests):
                for i in range(BLOCK):
                    sc["head_in"][pl.ds(i * bp + b, 1), :] = hidden[
                        pl.ds(b * BLOCK + i, 1), :
                    ]
            draft_head = DraftHead(spec.head, sc, w["head_w"], self.rank)
            markov = Markov(spec, sc, w["markov_w1"], w["markov_w2"], self.rank)
            markov.start()
            draft_head.start()
            anchors = [refs["anchor"][b] for b in range(spec.requests)]
            if spec.logits_hbm:
                draft_head.logits(sc["head_in"], o["logits_out"], hbm=True)
                logits, logits_hbm = None, o["logits_out"]
            else:
                draft_head.logits(sc["head_in"], sc["logits"])
                self._debug("logits_out", None, sc["logits"])
                logits, logits_hbm = sc["logits"], None
            carry(markov(logits, anchors, o["drafts_out"], markov_slot, logits_hbm))

        out = {k: refs[k] for k in ("count", "anchor", "base", "emitted")}

        def carry(drafts):
            o["carry_out"][...] = _carry_lanes(spec.requests, out, drafts, self.s)

        pl.run_scoped(head_body, **spec.scoped_scratch()["head"])
        o["accept_out"][...] = _accept_lanes(spec.requests, out, bp)


def draft_kernel(
    spec: DraftSpec,
    max_position: int,
    axis: str,
    *,
    debug: bool = False,
    interpret=None,
    side_effects: bool = True,
):
    """The per-rank draft ``pallas_call`` (call it inside a ``shard_map`` over
    ``axis``): ``f(iterations, *scalars, *vmem, features, *weights, *pools)``
    in the orders of :data:`SCALAR_NAMES`, :data:`VMEM_NAMES` (``sink`` this
    rank's), the verify features [Tp, 15360] BF16 (HBM), :func:`weight_shapes`
    (this rank's arrays) and the draft SWA pools [3, pages, 128, 128] int32
    (bound, ``swa_banks``: the pool's int32 [rows, 128] banks). Each iteration
    runs the same step. Returns ``(call, weight_names, out_names)``; the
    outputs follow :data:`OUT_NAMES` (and :data:`DEBUG_NAMES` with
    ``debug``)."""
    shapes = weight_shapes(spec, max_position)
    weight_names = list(shapes)
    persistent = spec.persistent_scratch()
    names = list(persistent)
    p, t, bp = spec.padded, spec.verify_padded, spec.batch_padded
    hs = spec.head
    out_shapes = {
        "drafts_out": ((bp, LANES), I32),
        "accept_out": ((bp, LANES), I32),
        "carry_out": ((CARRY * CARRY_LANES // LANES, LANES), I32),
        "ctx_kv_out": ((LAYERS, t, KV), F32),
        "block_kv_out": ((LAYERS, p, KV), F32),
    }
    hbm_outs = {"ctx_kv_out", "block_kv_out"}
    if spec.residual_hbm:
        out_shapes["residual_hbm"] = ((p, mhc.WIDTH), BF16)
        hbm_outs.add("residual_hbm")
    if spec.logits_hbm:
        out_shapes["logits_out"] = ((hs.padded_rows, hs.shard_padded), BF16)
        hbm_outs.add("logits_out")
    if debug:
        out_shapes |= {
            "main_x_out": ((t, HIDDEN), BF16),
            "value_out": ((LAYERS, 2, p, HIDDEN), BF16),
            "sub_out_dbg": ((LAYERS, 2, p, HIDDEN), BF16),
            "hidden_out": ((p, HIDDEN), BF16),
            "gates_dbg": ((2 * LAYERS, 24, spec.mhc.lanes), F32),
            "residual_dbg": ((2 * LAYERS, p, mhc.WIDTH), BF16),
        }
        if not spec.logits_hbm:
            out_shapes["logits_out"] = ((hs.padded_rows, hs.shard_padded), F32)
        hbm_outs |= set(DEBUG_NAMES)
    out_names = list(out_shapes)
    counts = [LAYERS if n in spec.per_layer else 1 for n in weight_names]
    ns, nv, nw = len(SCALAR_NAMES), len(VMEM_NAMES), sum(counts)
    npool = len(spec.swa_banks) or 1

    def kernel(count_ref, *args):
        s = dict(zip(SCALAR_NAMES, args[:ns]))
        v = dict(zip(VMEM_NAMES, args[ns : ns + nv]))
        v["features"] = args[ns + nv]
        it = iter(args[ns + nv + 1 : ns + nv + 1 + nw])
        w = {}
        for name, count in zip(weight_names, counts):
            refs_ = tuple(next(it) for _ in range(count))
            w[name] = layered.PerLayer(refs_) if count > 1 else refs_[0]
        rest = args[ns + nv + 1 + nw :]
        pools, rest = rest[:npool], rest[npool:]
        if spec.swa_banks:
            pools = layered.Banked(tuple(pools), spec.swa_banks, unit_rows=128)
        else:
            (pools,) = pools
        o = dict(zip(out_names, rest[: len(out_names)]))
        refs = dict(zip(names, rest[len(out_names) :]))
        rank = lax.axis_index(axis)
        collectives.barrier(rank, spec.ranks)
        step = Draft(spec, w, s, v, o, refs, pools, rank)

        @pl.loop(0, count_ref[0])
        def _(i):
            step(i)

    smem, vmem, hbm = pltpu.SMEM, pltpu.MemorySpace.VMEM, pltpu.HBM
    in_specs = [pl.BlockSpec(memory_space=smem)] * (1 + ns)
    in_specs += [pl.BlockSpec(memory_space=vmem)] * nv
    in_specs += [pl.BlockSpec(memory_space=hbm)] * (1 + nw + npool)
    call = pl.pallas_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct(*out_shapes[n]) for n in out_names),
        in_specs=in_specs,
        out_specs=tuple(
            pl.BlockSpec(memory_space=hbm if n in hbm_outs else vmem) for n in out_names
        ),
        scratch_shapes=[persistent[n] for n in names],
        compiler_params=pltpu.CompilerParams(
            collective_id=collectives.COLLECTIVE_ID,
            vmem_limit_bytes=VMEM_LIMIT,
            has_side_effects=side_effects,
            disable_bounds_checks=True,
        ),
        interpret=interpret if interpret is not None else False,
        name=f"dsv41_dspark_draft_b{spec.requests}",
    )
    return call, weight_names, out_names


REPLICATED_WEIGHTS = ("embed", "rope_pairs", "markov_w1", "router_w", "router_b")


def draft_call(
    mesh,
    spec: DraftSpec,
    max_position: int,
    *,
    debug: bool = False,
    interpret=None,
):
    """The draft step as its own pallas_call over ``mesh``, timed by iterations:
    :func:`draft_kernel`'s operands with ``sink`` [ranks, 3, 8, 1] sharded by
    rank, the weights of :func:`weight_shapes` stacked on a leading rank axis
    (:data:`REPLICATED_WEIGHTS` replicated), the rest replicated. Returns the
    outputs, every rank's stacked on a leading axis."""
    from jax.sharding import PartitionSpec as P

    (axis,) = mesh.axis_names
    call, weight_names, out_names = draft_kernel(
        spec, max_position, axis, debug=debug, interpret=interpret
    )
    ns, nv = len(SCALAR_NAMES), len(VMEM_NAMES)

    def local(count, *args):
        args = list(args)
        sink_at = ns + VMEM_NAMES.index("sink")
        args[sink_at] = args[sink_at][0]
        for k, name in enumerate(weight_names):
            if name not in REPLICATED_WEIGHTS:
                args[ns + nv + 1 + k] = args[ns + nv + 1 + k][0]
        return call(count, *args)

    in_shardings = [P()] * (1 + ns)
    in_shardings += [P(axis) if n == "sink" else P() for n in VMEM_NAMES]
    in_shardings += [P()]
    in_shardings += [P() if n in REPLICATED_WEIGHTS else P(axis) for n in weight_names]
    in_shardings += [P()]
    fn = jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=tuple(in_shardings),
            out_specs=tuple(P(axis) for _ in out_names),
            check_vma=False,
        )
    )
    return fn, weight_names, out_names


# -- kernel layouts (host side) -----------------------------------------------


def main_proj_in_out(weight):
    """The stock ``main_proj`` weight as [15360, 5120] ([in, out]): the draft
    model holds it [out, in] as the checkpoint does."""
    weight = np.asarray(weight)
    if weight.shape == (HIDDEN, FEATURES):
        return np.ascontiguousarray(weight.T)
    if weight.shape != (FEATURES, HIDDEN):
        raise ValueError(f"main_proj {weight.shape}: expected [{HIDDEN}, {FEATURES}]")
    return weight


def pack_main_proj(spec: DraftSpec, weight, scale, shard: int):
    """Stock ``main_proj`` FP8 [15360, 5120] ([in, out]:
    :func:`main_proj_in_out`) + FP32 [5120] -> the window of
    :attr:`DraftSpec.main_window` columns of ``shard`` (``spec.shard(rank)``
    for kernel rank ``rank``), one layer."""
    if np.shape(weight) != (FEATURES, HIDDEN):
        raise ValueError(
            f"main_proj {np.shape(weight)}: expected [{FEATURES}, {HIDDEN}]"
        )
    start = spec.main_window_start(shard)
    cols = slice(start, start + spec.main_window)
    n = spec.main_window
    return np.asarray(weight)[:, cols], np.asarray(scale, np.float32)[cols].reshape(
        n // LANES, LANES
    )


def pack_context(spec: DraftSpec, fused_weight, fused_scale):
    """A draft layer's stock ``fused_wqa_wkv`` FP8 [5120, 1792] + FP32 [1792]
    -> its KV columns (``wkv``), replicated."""
    cs = spec.context_kv
    return (
        dense.pack_weight(cs, np.asarray(fused_weight)[:, Q_LORA:]),
        dense.pack_scales(cs, np.asarray(fused_scale)[Q_LORA:]),
    )


def pack_markov_embed(w1) -> np.ndarray:
    """Stock ``markov_w1`` BF16 [vocab, 256] -> u32 [vocab, 128]: word ``k``
    = column ``k`` (low half) | column ``k + 128`` (high half)."""
    bits = np.asarray(w1).view(np.uint16).astype(np.uint32)
    return bits[:, :LANES] | (bits[:, LANES:] << 16)


def pack_markov_head(spec: DraftSpec, w2, shard: int) -> np.ndarray:
    """Stock ``markov_w2`` BF16 [vocab, 256] -> the vocabulary rows of
    ``shard`` (the head's shard of the rank), padded to ``shard_padded``."""
    hs = spec.head
    rows = np.asarray(w2)[shard * hs.shard : (shard + 1) * hs.shard]
    out = np.zeros((hs.shard_padded, MARKOV_RANK), rows.dtype)
    out[: hs.shard] = rows
    return out.T.copy() if spec.markov_layout == "nn" else out


def rope_pairs(table) -> np.ndarray:
    """``[positions, 64]`` ``[cos | sin]`` -> the paired ``[ceil / 2, 128]``
    form :func:`attn_input.gather_rope_rows` reads."""
    table = np.asarray(table, np.float32)
    if table.shape[0] % 2:
        table = np.concatenate([table, table[-1:]])
    return table.reshape(-1, 2 * table.shape[1])
