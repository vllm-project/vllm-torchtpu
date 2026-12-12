# SPDX-License-Identifier: Apache-2.0
"""MKB head stage (WS10 D4): the model's final norm + LM head of a decode step as one stage body.

Served at decode (c16 dash env: TPU_LM_HEAD_TARGET_FP8=1, TPU_MINIMAX_M3_NORM_WEIGHT_HOIST=1), per TP rank:
  1. model.norm (MiniMaxM3Model.forward, after the last layer): GemmaRMSNorm(hidden, residual) with the hoisted f32
     weight 1 + w (norm_hoist._forward_hoisted) -> ir_ops.fused_add_rms_norm (tpu provider):
       r = bf16(f32(hidden) + f32(residual)); out = bf16(f32(r) * rsqrt(mean(f32(r)^2) + eps) * w32).
  2. runner compute_selected_logits (tpu_runner.py:12153): index_select(out, 0, logits_indices).
  3. model.compute_logits -> LogitsProcessor._get_logits -> Fp8LMHeadMethod.apply (lm_head_e4m3.arm_target_only
     mode 1): kernels/fp8_lm_head.fp8_lm_head, a [rows, Vs] = bf16((x bf16 . w e4m3 [Vs, H]^T, f32 acc) * scale
     f32 [1, Vs]) Pallas call in vocab tiles of BLOCK_V = 1792 rows (Vs = 25008 at vocab 200064 / TP 8).
  4. LogitsProcessor._gather_logits: tensor_model_parallel_all_gather(logits, dim=-1) (vocab shards in rank order),
     then [..., :org_vocab_size]. Output dtype bf16 (the runner's _fused_post_logits_dtype probes this call).

The stage computes 1-4 in one body: the norm over all T rows (row-wise, so equal to norming the selected rows), the
row gather from an SMEM index list, the head dot per vocab tile with the served kernel's exact tile body (x . w^T
over the full H, f32 accumulation, times the f32 scale, cast to bf16), the weight tiles streamed from HBM through
`nbuf` VMEM buffers (the first `pre` tiles may be started earlier by the parent: head_prefetch), and the vocab
all-gather as direct remote copies of this rank's [R, Vs] logits into every rank's out[rank] (a barrier on the
stage's own REGULAR semaphore first, signalled at stage entry so the head dot hides it). out [tp, R, Vs] -> the
served [R, org_vocab] layout is one XLA relayout after the call (served pays the same one: the all-gather's movedim).
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32, BF16, E4M3, I32 = jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn, jnp.int32
_MESH = pl.DeviceIdType.MESH
NORMS = ("ref", "mul", "recip", "tree", "acc1", "acc2", "acc4", "acc8", "none")  # none: hid is already normed (probe)
DOTS = ("value", "ref", "body")
AGS = ("end", "tile")


@dataclasses.dataclass(frozen=True)
class HeadGeom:
    t: int                  # decode rows entering the norm (T)
    r: int                  # logits rows (len(logits_indices); decode verify rows = T)
    h: int = 6144
    vs: int = 25008         # per-rank vocab shard rows (ParallelLMHead padded vocab / tp)
    tp: int = 8
    org_vocab: int = 200064
    bv: int = 1792          # vocab rows per weight tile (kernels/fp8_lm_head.BLOCK_V)
    nbuf: int = 2           # weight tile buffers
    last_buf: bool = True   # the partial last tile in its own [rows, H] buffer (False: into the head of a round-robin
                            # buffer; the dot runs over the whole buffer as the served kernel's padded edge block does)
    eps: float = 1e-6
    norm: str = "ref"       # in-kernel RMSNorm form (NORMS); which one is the served torch bits is the TPU probe
    dot: str = "value"      # head dot form (DOTS): value = x as a value; ref = x read from a bf16 VMEM ref (as the served
                            # kernel's block); body = the served kernels/fp8_lm_head._kernel on refs (needs last_buf)
    ag: str = "tile"        # vocab all-gather: end = one copy of the [R, Vs] shard per peer after the head; tile =
                            # each vocab tile's columns sent as soon as computed (overlaps the weight stream)
    loop: bool = True       # the vocab tiles as a rolled fori_loop (one tile per iteration, the served grid step's body
                            # on [bv, H] blocks; the partial tile DMAed into the head of its buffer as the served padded
                            # edge block): every tile's dot is the same code as the served kernel's (the unrolled form
                            # lets Mosaic chain consecutive dots: 1 ulp on a few columns of the first 256 lanes)
    probe: str = ""         # timing-only arms ("+"-joined): noag (own shard only, no barrier / remote copies),
                            # nodma (no weight DMA: the dot reads stale buffers), nodot (weight DMA, no dot)

    @property
    def tiles(self):
        """(start, rows) per weight tile."""
        return tuple((s, min(self.bv, self.vs - s)) for s in range(0, self.vs, self.bv))


@dataclasses.dataclass(frozen=True)
class HeadParts:
    """head_parts(g): kern(rank_s, idx_s, hid, res, nw, w, ws, out, *scratch).
    lead (SMEM): rank_s i32[1] (this TP rank), idx_s i32[R] (logits_indices). hid / res: [T, H] bf16 (VMEM: the
    parent's carried MoE output / residual), nw f32 [1, H] VMEM (hoisted 1 + w), w e4m3 [Vs, H] ANY (HBM), ws f32
    [1, Vs] ANY, out bf16 [tp, R, Vs] ANY (every rank's shard lands at out[rank]). scratch: see head_scratch."""
    g: HeadGeom
    kern: object
    in_specs: tuple
    out_shape: object
    scratch: tuple
    vmem: int
    collective_id: object = None


def _vp(g):
    """Vocab columns padded to whole tiles (loop form)."""
    return len(g.tiles) * g.bv


def head_scratch(g):
    """Scratch of the body, in order: weight buffers (nbuf x [bv, H] e4m3 + the partial last tile [rows, H]),
    weight DMA sems (nbuf + 1), scale [1, Vs] f32 + its sem, normed [T, H] f32, selected [R, H] f32 (bf16 values),
    local logits [R, Vs] bf16, AG send / recv DMA sems (tp each), barrier REGULAR (1)."""
    if g.loop:
        return (pltpu.VMEM((g.nbuf, g.bv, g.h), E4M3), pltpu.SemaphoreType.DMA((g.nbuf,)),
                pltpu.VMEM((1, g.vs), F32), pltpu.SemaphoreType.DMA((1,)),
                pltpu.VMEM((g.t, g.h), F32), pltpu.VMEM((g.r, g.h), F32), pltpu.VMEM((g.r, _vp(g)), BF16),
                pltpu.SemaphoreType.DMA((g.tp,)), pltpu.SemaphoreType.DMA((g.tp,)), pltpu.SemaphoreType.REGULAR((1,)),
                pltpu.VMEM((g.r, g.h), BF16), pltpu.VMEM((1, g.bv), F32))
    last = g.tiles[-1][1]
    wb = [pltpu.VMEM((g.bv, g.h), E4M3)] * g.nbuf + ([pltpu.VMEM((last, g.h), E4M3)] if _own(g) else [])
    return tuple(wb) + (
        pltpu.SemaphoreType.DMA((g.nbuf + 1,)),
        pltpu.VMEM((1, g.vs), F32), pltpu.SemaphoreType.DMA((1,)),
        pltpu.VMEM((g.t, g.h), F32), pltpu.VMEM((g.r, g.h), F32), pltpu.VMEM((g.r, g.vs), BF16),
        pltpu.SemaphoreType.DMA((g.tp,)), pltpu.SemaphoreType.DMA((g.tp,)), pltpu.SemaphoreType.REGULAR((1,)),
        pltpu.VMEM((g.r, g.h), BF16))


def _own(g):
    return g.last_buf and g.tiles[-1][1] != g.bv and not g.loop


def _nw(g):
    return 1 if g.loop else g.nbuf + _own(g)


def scratch_bytes(g):
    last = g.tiles[-1][1]
    if g.loop:
        return (g.nbuf * g.bv * g.h + _vp(g) * 4 + g.t * g.h * 4 + g.r * g.h * 4 + g.r * _vp(g) * 2
                + g.r * g.h * 2)
    return (g.nbuf * g.bv * g.h + (last * g.h if _own(g) else 0) + g.vs * 4 + g.t * g.h * 4 + g.r * g.h * 4
            + g.r * g.vs * 2 + g.r * g.h * 2)


def _slot(g, j):
    """Buffer index of weight tile j: the partial last tile its own buffer, the others round robin."""
    if _own(g) and j == len(g.tiles) - 1:
        return g.nbuf
    return j % g.nbuf


def _wcopy(g, w_hbm, wbufs, wsem, j):
    s, n = g.tiles[j]
    k = _slot(g, j)
    dst = wbufs[k] if (n == g.bv or _own(g)) else wbufs[k].at[pl.ds(0, n)]
    return pltpu.make_async_copy(w_hbm.at[pl.ds(s, n)], dst, wsem.at[k])


def _lcopy(g, w_hbm, wb, wsem, j, slot):
    """Loop form: weight tile j (static) into buffer `slot` (static or traced)."""
    s, n = g.tiles[j]
    dst = wb.at[slot] if n == g.bv else wb.at[slot, pl.ds(0, n)]
    return pltpu.make_async_copy(w_hbm.at[pl.ds(s, n)], dst, wsem.at[slot])


def head_prefetch(g, w_hbm, wbufs, wsem, pre):
    """Start weight tiles 0..pre-1 (pre <= nbuf, + the last tile when it has its own buffer); the parent calls it
    early (e.g. at the last layer's entry) and passes pre to the body."""
    assert pre <= g.nbuf, (pre, g.nbuf)
    if g.loop:
        for j in range(min(pre, len(g.tiles))):
            _lcopy(g, w_hbm, wbufs[0], wsem, j, j % g.nbuf).start()
        return
    for j in range(min(pre, len(g.tiles))):
        _wcopy(g, w_hbm, wbufs, wsem, j).start()


def rms_norm_rows(h32, res32, w32, eps, form="ref"):
    """ir_ops.fused_add_rms_norm (tpu): r = bf16(h + res); bf16(f32(r) * rsqrt(mean(f32(r)^2) + eps) * w)."""
    r32 = (h32 + res32).astype(BF16).astype(F32)
    sq = r32 * r32
    if form == "tree" or form.startswith("acc"):
        ch = [sq[:, c * 128:(c + 1) * 128] for c in range(sq.shape[-1] // 128)]
        if form == "tree":
            parts = ch
        else:  # k accumulators over the chunks in order, then a pairwise tree
            k = min(int(form[3:]), len(ch))
            parts = []
            for a in range(k):
                acc = ch[a]
                for c in ch[a + k::k]:
                    acc = acc + c
                parts.append(acc)
        while len(parts) > 1:
            parts = [parts[i] + parts[i + 1] if i + 1 < len(parts) else parts[i] for i in range(0, len(parts), 2)]
        var = jnp.sum(parts[0], axis=-1, keepdims=True) * (1.0 / r32.shape[-1])
    elif form == "mul":
        var = jnp.sum(sq, axis=-1, keepdims=True) * (1.0 / r32.shape[-1])
    else:
        var = jnp.mean(sq, axis=-1, keepdims=True)
    inv = 1.0 / jnp.sqrt(var + eps) if form == "recip" else lax.rsqrt(var + eps)
    return (r32 * inv * w32).astype(BF16)


def _when(pred, fn):
    pl.when(pred)(fn)


def head_body_loop(rank_s, idx_s, hid, res, nw, w_hbm, ws_hbm, out, *scr, g, pre=0):
    """head_body with the vocab tiles as a rolled loop (g.loop)."""
    from vllm_torchtpu.kernels import fp8_lm_head
    (wb, wsem, ws_v, ssem, nrm_v, sel_v, loc_v, send, recv, bar, xb_v, tail_v) = scr
    me = rank_s[0]
    probe = set(g.probe.split("+")) if g.probe else set()
    ag, dma, dot = "noag" not in probe, "nodma" not in probe, "nodot" not in probe
    tile_ag = ag and g.ag == "tile"
    for d in range(g.tp if ag else 0):
        pl.semaphore_signal(bar.at[0], 1, device_id=(d,), device_id_type=_MESH)
    scp = pltpu.make_async_copy(ws_hbm, ws_v, ssem.at[0])
    scp.start()
    ntile, last = len(g.tiles), len(g.tiles) - 1
    for j in range(min(g.nbuf, ntile)):
        if j >= pre and dma:
            _lcopy(g, w_hbm, wb, wsem, j, j % g.nbuf).start()
    if g.norm == "none":
        nrm_v[...] = hid[...].astype(F32)
    else:
        nrm_v[...] = rms_norm_rows(hid[...].astype(F32), res[...].astype(F32), nw[...], g.eps, g.norm).astype(F32)

    def gather(i, c):
        sel_v[pl.ds(i, 1), :] = nrm_v[pl.ds(idx_s[i], 1), :]
        return c
    lax.fori_loop(0, g.r, gather, 0)
    xb_v[...] = sel_v[...].astype(BF16)
    scp.wait()
    ls, ln = g.tiles[last]
    if ln != g.bv:  # the partial tile's scales, zero padded to a whole block (the served edge block's padding columns)
        tail_v[...] = jnp.zeros((1, g.bv), F32)
        tail_v[:, pl.ds(0, ln)] = ws_v[:, pl.ds(ls, ln)]
    if tile_ag:
        pl.semaphore_wait(bar.at[0], g.tp)

    def by_tile(j, fn):
        """fn(static tile index) for the traced tile j: full tiles share one branch, the partial last its own."""
        if g.tiles[last][1] == g.bv:
            fn(0)
        else:
            _when(j < last, lambda: fn(0))
            _when(j == last, lambda: fn(last))

    def tile(j, c):
        slot = lax.rem(j, g.nbuf)
        s0 = pl.multiple_of(j * g.bv, g.bv)
        if dma or pre:
            by_tile(j, lambda k: _lcopy(g, w_hbm, wb, wsem, k, slot).wait())
        if dot:
            by_tile(j, lambda k: fp8_lm_head._kernel(
                xb_v, wb.at[slot], tail_v if (k == last and ln != g.bv) else ws_v.at[:, pl.ds(s0, g.bv)], loc_v.at[:, pl.ds(s0, g.bv)]))
        else:
            loc_v[:, pl.ds(s0, g.bv)] = jnp.zeros((g.r, g.bv), BF16)
        if dma:
            nxt = j + g.nbuf
            nfull = last if g.tiles[last][1] != g.bv else ntile

            def start_full():
                pltpu.make_async_copy(w_hbm.at[pl.ds(pl.multiple_of(nxt * g.bv, g.bv), g.bv)], wb.at[slot],
                                      wsem.at[slot]).start()
            _when(nxt < nfull, start_full)
            if nfull != ntile:
                _when(nxt == last, lambda: _lcopy(g, w_hbm, wb, wsem, last, slot).start())
        if tile_ag:
            for step in range(1, g.tp):  # whole padded tiles (out is [tp, R, ntile * bv])
                pltpu.make_async_remote_copy(loc_v.at[:, pl.ds(s0, g.bv)], out.at[me, :, pl.ds(s0, g.bv)],
                                             send.at[step], recv.at[me], device_id=(lax.rem(me + step, g.tp),),
                                             device_id_type=_MESH).start()
        return c
    lax.fori_loop(0, ntile, tile, 0)
    shard = loc_v
    if ag and not tile_ag:
        pl.semaphore_wait(bar.at[0], g.tp)
        for step in range(1, g.tp):
            pltpu.make_async_remote_copy(shard, out.at[me], send.at[step], recv.at[me],
                                         device_id=(lax.rem(me + step, g.tp),), device_id_type=_MESH).start()
    own = pltpu.make_async_copy(shard, out.at[me], send.at[0])
    own.start()
    for step in range(1, g.tp if ag else 1):
        t = lax.rem(me + g.tp - step, g.tp)
        pltpu.make_async_copy(out.at[t], out.at[t], recv.at[t]).wait_recv()
    own.wait()
    for step in range(1, g.tp if ag else 1):  # one wait per peer for all its bytes (a shard's worth)
        pltpu.make_async_remote_copy(shard, out.at[me], send.at[step], recv.at[me],
                                     device_id=(lax.rem(me + step, g.tp),), device_id_type=_MESH).wait_send()


def head_body(rank_s, idx_s, hid, res, nw, w_hbm, ws_hbm, out, *scr, g, pre=0):
    if g.loop:
        return head_body_loop(rank_s, idx_s, hid, res, nw, w_hbm, ws_hbm, out, *scr, g=g, pre=pre)
    nwb = _nw(g)
    wbufs, (wsem, ws_v, ssem, nrm_v, sel_v, loc_v, send, recv, bar, xb_v) = scr[:nwb], scr[nwb:]
    me = rank_s[0]
    probe = set(g.probe.split("+")) if g.probe else set()
    ag, dma, dot = "noag" not in probe, "nodma" not in probe, "nodot" not in probe
    # barrier round first: every rank's out is live once all have entered (waited before the first remote copy)
    for d in range(g.tp if ag else 0):
        pl.semaphore_signal(bar.at[0], 1, device_id=(d,), device_id_type=_MESH)
    scp = pltpu.make_async_copy(ws_hbm, ws_v, ssem.at[0])
    scp.start()
    ntile = len(g.tiles)
    first = [j for j in range(min(g.nbuf, ntile))]
    if _own(g) and ntile - 1 not in first:
        first.append(ntile - 1)  # the partial tile's own buffer: start it up front too
    for j in first:
        if j >= pre and dma:
            _wcopy(g, w_hbm, wbufs, wsem, j).start()
    started = set(first)
    # 1. final norm over all T rows, 2. row gather
    # (normed / selected rows held as f32 of the bf16 values: a dynamic single-row access of a packed bf16 ref does
    # not lower; exact)
    if g.norm == "none":
        nrm_v[...] = hid[...].astype(F32)
    else:
        nrm_v[...] = rms_norm_rows(hid[...].astype(F32), res[...].astype(F32), nw[...], g.eps, g.norm).astype(F32)

    def gather(i, c):
        sel_v[pl.ds(i, 1), :] = nrm_v[pl.ds(idx_s[i], 1), :]
        return c
    lax.fori_loop(0, g.r, gather, 0)
    x = sel_v[...].astype(BF16)
    if g.dot != "value":
        xb_v[...] = x
    scp.wait()
    tile_ag = ag and g.ag == "tile"
    sends = []
    # 3. head: the served fp8_lm_head tile body per vocab tile
    for j, (s, n) in enumerate(g.tiles):
        if dma or j < pre:
            _wcopy(g, w_hbm, wbufs, wsem, j).wait()
        if dot and g.dot == "body":
            from vllm_torchtpu.kernels import fp8_lm_head
            wb = wbufs[_slot(g, j)]
            assert wb.shape[0] == n, "dot=body needs last_buf (each tile's buffer its exact rows)"
            fp8_lm_head._kernel(xb_v, wb, ws_v.at[:, pl.ds(s, n)], loc_v.at[:, pl.ds(s, n)])
        elif dot:
            xx = x if g.dot == "value" else xb_v[...]
            acc = lax.dot_general(xx, wbufs[_slot(g, j)][...], (((1,), (1,)), ((), ())), preferred_element_type=F32)
            if acc.shape[1] != n:
                acc = acc[:, :n]
            loc_v[:, pl.ds(s, n)] = (acc * ws_v[:, pl.ds(s, n)]).astype(BF16)
        else:
            loc_v[:, pl.ds(s, n)] = jnp.zeros((g.r, n), BF16)
        nxt = j + g.nbuf
        if dma and _slot(g, j) < g.nbuf and nxt < ntile and nxt not in started and _slot(g, nxt) == _slot(g, j):
            _wcopy(g, w_hbm, wbufs, wsem, nxt).start()
            started.add(nxt)
        if tile_ag:  # this tile's columns to every peer now
            if j == 0:
                pl.semaphore_wait(bar.at[0], g.tp)
            for step in range(1, g.tp):
                c = pltpu.make_async_remote_copy(loc_v.at[:, pl.ds(s, n)], out.at[me, :, pl.ds(s, n)], send.at[step],
                                                 recv.at[me], device_id=(lax.rem(me + step, g.tp),),
                                                 device_id_type=_MESH)
                c.start()
                sends.append(c)
    # 4. vocab all-gather: this rank's shard into out[me] of every rank
    if ag and not tile_ag:
        pl.semaphore_wait(bar.at[0], g.tp)
    for step in range(1, g.tp if (ag and not tile_ag) else 1):
        c = pltpu.make_async_remote_copy(loc_v, out.at[me], send.at[step], recv.at[me],
                                         device_id=(lax.rem(me + step, g.tp),), device_id_type=_MESH)
        c.start()
        sends.append(c)
    own = pltpu.make_async_copy(loc_v, out.at[me], send.at[0])
    own.start()
    for step in range(1, g.tp if ag else 1):
        t = lax.rem(me + g.tp - step, g.tp)
        if tile_ag:
            for s, n in g.tiles:
                pltpu.make_async_copy(out.at[t, :, pl.ds(s, n)], out.at[t, :, pl.ds(s, n)], recv.at[t]).wait_recv()
        else:
            pltpu.make_async_copy(out.at[t], out.at[t], recv.at[t]).wait_recv()
    own.wait()
    for c in sends:
        c.wait_send()


def head_parts(t, r, *, pre=0, **kw):
    g = HeadGeom(t=t, r=r, **kw)
    assert g.norm in NORMS and g.dot in DOTS and g.ag in AGS, (g.norm, g.dot, g.ag)
    assert g.vs % 16 == 0 and g.bv % 128 == 0, (g.vs, g.bv)
    vmem, anyspec = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pl.ANY)
    # + the f32 [T, H] norm temporaries and the f32 [R, bv] dot result
    nbytes = scratch_bytes(g) + 3 * t * g.h * 4 + 2 * r * g.bv * 4
    return HeadParts(g=g, kern=functools.partial(head_body, g=g, pre=pre),
                     in_specs=(vmem, vmem, vmem, anyspec, anyspec),
                     out_shape=jax.ShapeDtypeStruct((g.tp, r, _vp(g) if g.loop else g.vs), BF16),
                     scratch=head_scratch(g), vmem=nbytes)


def relayout(out, org_vocab, vs=None):
    """out [tp, R, Vs (or padded)] (shard d at out[d][:, :vs]) -> [R, org_vocab]: the served all-gather(dim=-1) +
    truncation."""
    if vs is not None and out.shape[2] != vs:
        out = out[:, :, :vs]
    tp, r, vs = out.shape
    return jnp.transpose(out, (1, 0, 2)).reshape(r, tp * vs)[:, :org_vocab]


def head_standalone(parts, rank, idx, hid, res, nw, w, ws, *, interpret=False, vmem_limit=None):
    """The stage as one gridless parent call (tests / AOT / bench), per rank under shard_map over the TP axis.
    rank i32[1], idx i32[R], hid / res bf16 [T, H], nw f32 [1, H], w e4m3 [Vs, H], ws f32 [1, Vs] -> [R, org_vocab]."""
    g = parts.g

    def parent(rank_s, idx_s, hid_h, res_h, nw_h, w_h, ws_h, out, hid_v, res_v, nw_v, sem, *scr):
        cps = [pltpu.make_async_copy(a, b, sem.at[i]) for i, (a, b) in enumerate(
            ((hid_h, hid_v), (res_h, res_v), (nw_h, nw_v)))]
        for c in cps:
            c.start()
        for c in cps:
            c.wait()
        parts.kern(rank_s, idx_s, hid_v, res_v, nw_v, w_h, ws_h, out, *scr)

    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    scratch = [pltpu.VMEM((g.t, g.h), BF16)] * 2 + [pltpu.VMEM((1, g.h), F32), pltpu.SemaphoreType.DMA((3,))] + list(
        parts.scratch)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    out = pl.pallas_call(
        parent, **extra,
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2, grid=(1,), in_specs=[anyspec] * 5,
                                               out_specs=anyspec, scratch_shapes=scratch),
        out_shape=parts.out_shape,
        compiler_params=pltpu.CompilerParams(collective_id=None, vmem_limit_bytes=vmem_limit or min(
            parts.vmem + 2 * g.t * g.h * 2 + (8 << 20), 60 << 20)),
        name=f"mkb_head-t{g.t}-r{g.r}",
    )(rank.reshape(1).astype(I32), idx.astype(I32), hid, res, nw.reshape(1, -1).astype(F32), w,
      ws.reshape(1, -1).astype(F32))
    return relayout(out, g.org_vocab, g.vs)


def head_logits(parts, rank, idx, normed, w, ws, *, interpret=False):
    """The bitwise head (TPU j-58ab41ae / j-b07ed71c, T8-32): the stage on rows already normed by the served
    model.norm (the torch ir_ops op in XLA: no in-kernel form reproduces its variance reduction order on every
    input, d4_head.md), parts built with norm="none". normed bf16 [T, H] -> [R, org_vocab]."""
    assert parts.g.norm == "none", parts.g.norm
    return head_standalone(parts, rank, idx, normed, normed, jnp.ones((1, parts.g.h), F32), w, ws,
                           interpret=interpret)


# ---- the served composition (references) ----

def served_norm(hidden, residual, w32, eps):
    """ir_ops.fused_add_rms_norm (tpu provider) in jnp, the normed output only (model.norm's [0])."""
    r = (hidden.astype(F32) + residual.astype(F32)).astype(hidden.dtype)
    r32 = r.astype(F32)
    var = jnp.mean(r32 * r32, axis=-1, keepdims=True)
    return (r32 * lax.rsqrt(var + eps) * w32.reshape(1, -1).astype(F32)).astype(hidden.dtype)


def served_head(idx, hidden, residual, nw, w, ws, *, eps=1e-6, org_vocab=200064, axis="x", interpret=False,
                normed=None, gather=True):
    """The served decode head per rank under shard_map: norm -> index_select -> the served fp8_lm_head Pallas
    kernel (kernels/fp8_lm_head.py, the jax_op body) -> vocab all-gather in rank order -> [:, :org_vocab].
    normed: an already-normed [T, H] (e.g. the served torch norm's output) instead of served_norm."""
    from vllm_torchtpu.kernels import fp8_lm_head
    x = served_norm(hidden, residual, nw, eps) if normed is None else normed
    sel = jnp.take(x, idx, axis=0)
    loc = fp8_lm_head.fp8_lm_head(sel, w, ws.reshape(1, -1).astype(F32), interpret=interpret)
    # gather=False (timing probe): the local shard stands in for every rank's
    if gather:
        full = lax.all_gather(loc, axis, axis=0)
    else:
        full = jnp.broadcast_to(loc[None], (lax.axis_size(axis),) + loc.shape)
    return relayout(full, org_vocab)

def applies(num_tokens: int) -> bool:
    """Whether a step of `num_tokens` rows takes the MKB head (TPU_MINIMAX_M3_MK_HEAD, at most
    TPU_MINIMAX_M3_MK_HEAD_MAX_TOKENS rows; larger buckets keep the served head: +3% at T32)."""
    from vllm_torchtpu import envs
    return bool(envs.TPU_MINIMAX_M3_MK_HEAD) and 0 < num_tokens <= int(envs.TPU_MINIMAX_M3_MK_HEAD_MAX_TOKENS)
