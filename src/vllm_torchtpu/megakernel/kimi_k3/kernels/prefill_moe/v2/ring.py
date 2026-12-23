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
"""ONE pallas_call: the four column-block down passes (3 row classes each) + the in-kernel ring reduce-scatter (production's 12-stream protocol, copied from fused._ready_reduce with the subtotal read from HBM through per-stream VMEM prefetch).
Block b's bf16 subtotal goes to HBM at the end of the block; during block b+1 the ring is polled from inside the down loops (split.HOOK); the last block is drained at the end.
Output: this rank's reduced rows [tokens/ranks, 3584] f32 (owner order from the ring tables, as fused.routed_experts_ring).
With ``shared``: the shared expert's down projection (``fused._shared_down_overlapped``) runs in the last block's ring drain, one gmm tile per poll, and its chip-pair exchange crosses to the partner there, as in the fused ring;
the kernel then also takes ``shared_mid`` ``[2 tokens/ranks, inner]`` and ``shared_down`` ``[L, inner, hidden]`` and returns the FP32 ``partial`` and the partner's ``partner`` (as fused.routed_experts_ring)."""
import functools
import itertools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as K
from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe import fused

from . import loops as cl
from . import shared as shared_down
from . import split as bs
from .lib import BLOCKS, BOUND_CLASSES, DNGAP, JUNK, RCS, UB, caps_for, mid_rows
from .loops import BF16, F32, KDN, U32, T, sdt

RANKS, STREAMS = 8, 12
PEERS = 6      # ring neighbours of a core: two directions of each of the three ring families
MAXW = 1024
PSCALED_GROUP = 6      # route group of the unbounded classes in a pre-scaled block: its combine is a light load-add-store, and longer groups overlap more of it (3 elsewhere)
UNBOUNDED_GROUP = 3      # route group of an unbounded class's combine (loads of the group before its stores)
UNBOUNDED_TOKENS = 6144      # windows from which the 4-panel blocks also combine the bounded classes over every row, two iterations later (split.DEFER): their visits are then mostly full (~73 of 128 rows at 8192 tokens), and one branch-free combine spread over all slots costs less than a branch per route group
PSCALED_UNBOUNDED_TOKENS = 8192      # the same for a pre-scaled block, whose branch-free combine pays only above ~43% fill (~57% at 8192 tokens)
SHIFTED_CLASSES = (256,)      # row classes of a pre-scaled block whose combines run one iteration after the window schedule (split.SHIFT): no combine waits for the conversion in front of it
SHIFTED_GROUP = 16      # route group of a shifted class's combine
PSCALE_PANELS = (2,)      # column-block widths (panels) whose conversion pre-scales the route rows (split.PSCALE): its f32 rows take one strided store per vector at 2 panels, two at 4 (a net loss there)
SPARSE_POLL = True
EVEN_CRITICAL = True      # spread the kernel's critical-path nodes evenly (Mosaic flag)
SHARED_LOOP_UNITS = 48      # shared down units the last column block's 128-row loop runs, one in each iteration's tail (at most; the rest run in the last drain)
EMIT_SLOTS, EMIT_PIECES = 12, 4      # a block's emit keeps EMIT_SLOTS 128-row subtotal chunks in flight, staged in the block's mid-row buffer (idle once its class loops end), each written by EMIT_PIECES row-piece DMAs: four chunks (1 MB) in flight left its HBM writes latency-bound
assert 128 % (16 * EMIT_PIECES) == 0, EMIT_PIECES      # whole bf16 tiles per piece, and the pieces cover the chunk its one wait counts
ABL = set()      # timing-only ablations (results WRONG): noring (no polls/drains), noemit (no subtotal emit), nodrain (no per-block drains, final only), nopoll (drains only)

def _globals(c):
    bs.R = c["R"]; cl.R = c["R"]; bs.RC = c["R"]; bs.GAP = c["GAP"]; bs.GRP = c["GRP"]; bs.NIDX = c["cap"]
    bs.ROWBOUND = c["BOUND"]; bs.DYNEXP = True; bs.PROD = True; bs.GROUP = True; bs.CMODE = "full"; bs.NBANK = 2; bs.CHAIN = False

def make_dn_ring(tokens, n, collective_id=45, shared_shapes=None):      # n: routes in the list (sets the visit-table sizes: lib.caps_for)
    # shared_shapes: (inner, hidden, dtype) of the shared expert's down projection: fuse it into the last drain; collective_id: the barrier semaphore id (unique per kernel using the barrier in the program)
    NTOK = tokens; NTS = tokens + JUNK; LOCAL = tokens // RANKS
    stride = 2 + RANKS
    hbm = pl.BlockSpec(memory_space=pl.ANY); smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    caps = caps_for(n)
    tok_words = -(-mid_rows(n) // 128) * 128      # the token table, whole 128-word rows (its VMEM -> SMEM copy moves whole 512-byte rows)
    classes = [dict(R=R_c, GAP=DNGAP[R_c], GRP=(1000 if R_c in BOUND_CLASSES else UNBOUNDED_GROUP), BOUND=R_c in BOUND_CLASSES, cap=caps[R_c]) for R_c in RCS]
    if shared_shapes is not None:
        inner, hidden, shared_dtype = shared_shapes
        assert shared_down.supports(LOCAL, inner, hidden), (LOCAL, inner, hidden)
    ncls = len(classes); Rm = max(c["R"] for c in classes)

    def kernel(tables, layer_ref, *refs):
        refs = list(refs); per = [refs[4 * i:4 * i + 4] for i in range(ncls)]; refs = refs[4 * ncls:]
        nv, ids_rows, dw_hbm, ds_hbm, mid_hbm, prob_rows = refs[:6]; refs = refs[6:]      # mid_hbm: the packed mid rows of every visit (per-class vmid tables give the offsets); ids_rows / prob_rows: the flat route lists in VMEM [n/128, 128]
        if shared_shapes is not None: mid_ref, sdown_ref = refs[:2]; refs = refs[2:]
        out, sub = refs[:2]; refs = refs[2:]
        if shared_shapes is not None: partial_ref, partner_ref = refs[:2]; refs = refs[2:]
        sends, receives, credits, stores, state, ring_meta, pcount, payload, rx, xstage, xsems, csems, tok_tab, tok_rows, tok_sem = refs[:15]
        pair_received = refs[15] if shared_shapes is not None else None
        entry_ready = refs[-1]      # the ring entry handshake's second round
        if shared_shapes is not None:
            fused._enter_pair_exchange(RANKS)      # every rank has entered: the chip partner's `partner` output is live for the exchange copies
            assert mid_ref.dtype == shared_dtype, (mid_ref.dtype, shared_dtype)      # shared_down.loop_scratch
            units = shared_down.Units(mid_ref, sdown_ref.at[layer_ref[0]], partial_ref, partner_ref, pair_received, rows=LOCAL)
            looped = jnp.minimum(jnp.minimum(nv[0] // UB[BLOCKS[-1][1]], SHARED_LOOP_UNITS), units.units - 1)      # the units the last block's 128-row loop (RCS[0]) runs: not all
            looped = looped - looped % units.drain_tiles      # the drain takes whole steps
        # ---- ring metadata (as fused._routed_experts)
        rank = lax.axis_index("k3_sp")
        for directed in range(6):
            family, direction = directed // 2, (-1 if directed % 2 == 0 else 1)
            position = tables[family, 0, rank]
            ring_meta[directed * stride] = tables[family, 1, (position + direction) & (RANKS - 1)]
            ring_meta[directed * stride + 1] = tables[family, 1, (position - direction) & (RANKS - 1)]
            @pl.loop(0, RANKS)
            def hop(step, *, family=family, position=position, direction=direction, directed=directed):
                owner_mesh = tables[family, 1, (position - direction * (step + 1)) & (RANKS - 1)]
                owner = tables[family, 2, owner_mesh]
                ring_meta[directed * stride + 2 + step] = owner * LOCAL
        state[0] = 0; pcount[0] = 0
        # every combine row's token, in packed-mid order: built as VMEM words (vector work, a few masked row stores a visit), copied to SMEM under the first block's zeroing
        cl.resolve_token_rows(ids_rows, 0, 0, mid_rows(n) - JUNK, JUNK, NTOK, tok_rows)      # the junk rows (padding visits, the slot before the first visit)
        for ci, c in enumerate(classes):
            vstart, vlen, _, vmid = per[ci]; routes = cl.FlatRoutes(None, None, vstart, vlen, NTOK, mid=vmid)
            @pl.loop(0, nv[ci])
            def resolve(v, routes=routes, rows=c["R"]): routes.resolve_tokens(ids_rows, v, rows, tok_rows)
        tok_copy = pltpu.make_async_copy(tok_rows.at[pl.ds(0, tok_words // 128)].reshape(tok_tab.shape), tok_tab, tok_sem)
        tok_copy.start()

        def out_store(b):      # the reduced rows of block b's ring (its payload) -> their columns of `out`
            col0, npb = BLOCKS[b]
            return pltpu.make_async_copy(payload.at[:, pl.ds(0, npb * T)], out.at[:, pl.ds(col0, npb * T)], stores)

        def xcopy(stream, step, begin, size, col_begin, width, base):
            """async copy of the subtotal rows this stream folds in at ring step `step` (owner block of that step) into the stream's staging slot"""
            source_rows = pl.ds(pl.multiple_of(ring_meta[base + 2 + step], LOCAL) + begin, size)
            return pltpu.make_async_copy(sub.at[source_rows, pl.ds(col_begin, width)], xstage.at[stream, pl.ds(0, size), pl.ds(0, width)], xsems.at[stream])

        def signal_peers(sem):
            for d in range(PEERS): pl.semaphore_signal(sem, 1, device_id=(ring_meta[d * stride],), device_id_type=pl.DeviceIdType.MESH)

        def first_reads(b):      # the rows block b's ring sends first, read once its subtotal is in HBM (the previous ring has drained: the staging slots are free)
            for stream, (begin, size, col_begin, width) in enumerate(K._regions(LOCAL, BLOCKS[b][1] * T)):
                xcopy(stream, 0, begin, size, col_begin, width, (stream % 6) * stride).start()

        def ring_ready():
            """a ring's entry handshake up to its last wait, ahead of the ring's first poll (the barrier round was signalled when the previous ring drained).
            Rounds of two rings cannot mix: a core signals ring b's barrier round only after draining ring b-1, which needed every neighbour's ring b-1 sends,
            so each neighbour had passed both of ring b-1's waits (ring 0 against the entry barrier: see fused._enter_pair_exchange). A core waiting here has
            finished its part of ring b-1, so no neighbour's drain waits on it."""
            pl.semaphore_wait(pltpu.get_barrier_semaphore(), PEERS)
            signal_peers(entry_ready)

        def ring_progress(b, *, drain, poll_round=0, idle=None, polls=0):
            """one pass over the ring state machine for block b's subtotal (HBM `sub`), output columns [col0, col0 + cols) of `out`"""
            col0, npb = BLOCKS[b]; width_b = npb * T
            streams = K._regions(LOCAL, width_b); count = len(streams)
            def remote(stream, rows, cols, target, bank):
                return pltpu.make_async_remote_copy(payload.at[rows, cols], rx.at[bank, rows, cols], sends.at[stream], receives.at[bank, stream],
                                                    device_id=target, device_id_type=pl.DeviceIdType.MESH)
            @pl.when(state[0] == 0)
            def initialize():
                if b >= 1: out_store(b - 1).wait()      # the previous ring's rows have left the payload
                pl.semaphore_wait(entry_ready, PEERS)      # the entry handshake's second round (ring_ready)
                for stream, region in enumerate(streams):
                    begin, size, col_begin, width = region
                    base = (stream % 6) * stride
                    rows, cols = pl.ds(begin, size), pl.ds(col_begin, width)
                    target = (ring_meta[base],)
                    xcopy(stream, 0, begin, size, col_begin, width, base).wait()
                    payload.at[rows, cols][...] = xstage[stream, pl.ds(0, size), pl.ds(0, width)].astype(F32)
                    remote(stream, rows, cols, target, jnp.int32(0)).start()
                    xcopy(stream, 1, begin, size, col_begin, width, base).start()          # prefetch the rows of step 1 while the first transfer is in flight
                    state[1 + stream] = 1
                    state[1 + count + stream] = 0
                state[0] = count + 1

            def sweep(selected=None):
                chosen = [(stream, region) for stream, region in enumerate(streams) if selected is None or stream // 6 == selected]
                def waits(stream, size, width):      # for its next rows, or has finished
                    arrived = pl.semaphore_read(receives.at[(state[1 + stream] - 1) & 1, stream]) >= (size * width * 4) // 32      # the receive half of `ready` in `checks`
                    phase = state[1 + count + stream]
                    return ((phase == 0) & jnp.logical_not(arrived)) | (phase == 3)
                waiting = functools.reduce(jnp.logical_and, [waits(stream, size, width) for stream, (_, size, _, width) in chosen])      # the checks would do nothing: one semaphore read a stream instead of up to four, and one branch
                pl.when(jnp.logical_not(waiting))(lambda: checks(chosen))

            def checks(chosen):
                for stream, region in chosen:
                    begin, size, col_begin, width = region
                    base = (stream % 6) * stride
                    rows, cols = pl.ds(begin, size), pl.ds(col_begin, width)
                    units = (size * width * 4) // 32
                    step = state[1 + stream]

                    @pl.when(state[1 + count + stream] == 0)
                    def receive(*, step=step, stream=stream, units=units, base=base, rows=rows, cols=cols, begin=begin, size=size, width=width, col_begin=col_begin):
                        bank = (step - 1) & 1
                        ready = (pl.semaphore_read(sends.at[stream]) >= units) & (pl.semaphore_read(receives.at[bank, stream]) >= units)
                        @pl.when(ready)
                        def reduce():
                            target = (ring_meta[base],)
                            remote(stream, rows, cols, target, bank).wait()
                            xcopy(stream, step, begin, size, col_begin, width, base).wait()
                            payload.at[rows, cols][...] = xstage[stream, pl.ds(0, size), pl.ds(0, width)].astype(F32) + rx.at[bank, rows, cols][...]
                            @pl.when(step < RANKS - 1)
                            def prefetch(): xcopy(stream, step + 1, begin, size, col_begin, width, base).start()
                            pl.semaphore_signal(credits.at[stream], 1, device_id=(ring_meta[base + 1],), device_id_type=pl.DeviceIdType.MESH)
                            state[1 + count + stream] = jnp.where(step == RANKS - 1, 2, 1)

                    @pl.when(state[1 + count + stream] == 1)
                    def forward(*, step=step, stream=stream, rows=rows, cols=cols, base=base):
                        available = (step < 2) | (pl.semaphore_read(credits.at[stream]) >= 1)
                        @pl.when(available)
                        def send():
                            @pl.when(step >= 2)
                            def acquire(): pl.semaphore_wait(credits.at[stream], 1)
                            remote(stream, rows, cols, (ring_meta[base],), step & 1).start()
                            state[1 + stream] = step + 1
                            state[1 + count + stream] = 0

                    @pl.when(state[1 + count + stream] == 2)
                    def finish(*, stream=stream):
                        @pl.when(pl.semaphore_read(credits.at[stream]) >= 2)
                        def release():
                            pl.semaphore_wait(credits.at[stream], 2)
                            state[1 + count + stream] = 3
                            state[0] = state[0] - 1

            if drain:
                def iterate(i):
                    pl.when(state[0] != 1)(sweep)      # a drained ring's streams have all finished: the polls that only feed `idle` skip their checks
                    if idle is not None: idle(i)
                    return i + 1
                lax.while_loop(lambda i: (state[0] != 1) | (i < polls), iterate, jnp.int32(0))      # `idle(poll)` after each of at least `polls` polls
                out_store(b).start()      # awaited before the payload is written again
            else:
                @pl.when(state[0] != 1)
                def progress():
                    for group in range(2):
                        @pl.when(((poll_round & 1) == group) | (not SPARSE_POLL))
                        def selected(*, group=group): sweep(group)

        def build_block(b, col0, npb):      # block b's (scope, scratch but its sums): built after the block before it has run
            cols = npb * T; Ub = UB[npb]
            pscale = npb in PSCALE_PANELS
            saved = (bs.R, bs.RC, bs.GAP, bs.GRP, bs.NIDX, bs.DYNEXP, bs.CHAIN, bs.PROD, bs.GROUP, bs.CMODE, bs.NBANK)
            parts = []
            for c in classes:
                _globals(c); parts.append(bs.make_dn(c["cap"], npb, Ub, 2, False, False, NTS, col0, False, parts=True))
            (bs.R, bs.RC, bs.GAP, bs.GRP, bs.NIDX, bs.DYNEXP, bs.CHAIN, bs.PROD, bs.GROUP, bs.CMODE, bs.NBANK) = saved
            NS = parts[0]["NS"]
            scratch = [pltpu.VMEM((NS, KDN // 8, cols), U32), pltpu.VMEM((NS, bs.dn_scale_rows(), cols), sdt()), pltpu.SemaphoreType.DMA((NS, 3)),
                       pltpu.VMEM((NS, Rm, KDN), BF16), pltpu.VMEM((Ub, Rm, npb * T), F32)]
            stg_shapes = [pltpu.VMEM(((2 if c["R"] in SHIFTED_CLASSES else 1) * Ub, c["R"] * 2 * npb, 128), F32) for c in classes] if pscale else [pltpu.VMEM((2 * Ub, Rm, 2 * npb, 128), BF16)]      # the classes run one after another: one buffer, with the two visit sets of split.DEFER (pre-scaled: per class, doubled for split.SHIFT)
            scratch += ([] if pscale else stg_shapes) + [pltpu.VMEM((2, Ub, Rm, 128), F32)]      # a pre-scaled class's buffer lives in its class's scope (run_class): one at a time
            nacc = max(p["NA"] * (c["R"] // 16) for c, p in zip(classes, parts))      # accumulators per MXU of the biggest class: allocated once per block, each class uses a prefix
            scratch += [pltpu.ACC(m)((16, T), F32) for m in range(2) for _ in range(nacc)]
            scratch += [pltpu.VMEM(bs.dn_scale_shape(Ub, cols), U32)] if bs.expands_dn_scales() else []
            tailed = shared_shapes is not None and b == len(BLOCKS) - 1 and SHARED_LOOP_UNITS > 0      # shared down units in the 128-row loop (RCS[0])'s tails
            if tailed:
                ng, free = shared_down.unit_rows(LOCAL) // 16, nacc - parts[0]["NA"] * (classes[0]["R"] // 16)
                assert pscale and ng <= free, (pscale, ng, free)      # their buffers share the class's scope; their accumulators are the block's that the class leaves unused

            # A block whose sums the next block takes clears each 128-row chunk of them in its emit, right after reading it: the next block zeroes only the junk rows.
            emitted = 'noemit' not in ABL
            clears = emitted and b + 1 < len(BLOCKS) and BLOCKS[b + 1][1] == npb
            cleared = emitted and b >= 1 and BLOCKS[b - 1][1] == npb

            def block_scope(sums, dwr, dsr, sem, midr_all, rbuf_all, *rest, b=b, parts=parts, npb=npb, cols=cols, col0=col0, nacc=nacc, pscale=pscale, nst=0 if pscale else len(stg_shapes), stg_shapes=stg_shapes, tailed=tailed, clears=clears, cleared=cleared):  # noqa: B008
                stgs, pcol = rest[:nst], rest[nst]; accs_all = rest[nst + 1:nst + 1 + 2 * nacc]; acc_m = [list(accs_all[m * nacc:(m + 1) * nacc]) for m in range(2)]
                dse = rest[nst + 1 + 2 * nacc] if bs.expands_dn_scales() else None
                def start_next(ci):      # the first copies of the next class after ci that has visits, so they land under the zeroing / ci's last pops and combine
                    for cj in range(ci + 1, ncls):
                        nxt = nv[cj] > 0
                        for ck in range(ci + 1, cj): nxt = nxt & (nv[ck] == 0)
                        pl.when(nxt)(lambda cj=cj: parts[cj]["first"](nv[cj], mid_hbm, dw_hbm, ds_hbm, midr_all.at[:, pl.ds(0, classes[cj]["R"])], dwr, dsr, sem, per[cj][2], per[cj][3]))
                start_next(-1)
                if cleared: sums[pl.ds(NTOK, JUNK)] = jnp.zeros((JUNK, *sums.shape[1:]), F32)
                else: sums[...] = jnp.zeros(sums.shape, F32)
                if b == 0: tok_copy.wait()
                if b >= 1 and 'noring' not in ABL and 'nopoll' not in ABL:
                    def hook():
                        pc = pcount[0]; pcount[0] = pc + 1
                        ring_progress(b - 1, drain=False, poll_round=pc)
                    bs.HOOK[0] = hook
                for ci, (c, p) in enumerate(zip(classes, parts)):
                    vstart, vlen, vexp, vmid = per[ci]; Rc = c["R"]
                    # combine: padding rows -> junk token rows past the window (`tok_tab`)
                    tokr = cl.FlatRoutes(None, None, vstart, vlen, NTOK, tokens=tok_tab, mid=vmid, prob_rows=prob_rows); probr = None
                    bound = c["BOUND"] and NTOK < (PSCALED_UNBOUNDED_TOKENS if pscale else UNBOUNDED_TOKENS)  # noqa: SIM300
                    midr = midr_all.at[:, pl.ds(0, Rc)]; rbuf = rbuf_all.at[:, pl.ds(0, Rc)]; defer = not pscale and not bound      # the bounded class's combine runs in a branch per route group: spread over every slot, its branches cost more than the deferral saves
                    stg = None if pscale else stgs[0]      # whole: a class uses rows [0, Rc) of it (a view sliced along the rows makes its conversion relayout)
                    _globals(c); bs.VX[0] = vexp; bs.VM[0] = vmid; bs.ROWBOUND = bound
                    bs.PCOL[0] = pcol
                    bs.PSCALE = pscale; bs.DEFER = defer; bs.SHIFT = pscale and Rc in SHIFTED_CLASSES
                    if pscale and not c["BOUND"]: bs.GRP = SHIFTED_GROUP if bs.SHIFT else PSCALED_GROUP
                    if bound != c["BOUND"]: bs.GRP = PSCALED_GROUP if pscale else UNBOUNDED_GROUP
                    def run_class(p=p, c=c, tokr=tokr, probr=probr, mid_hbm=mid_hbm, midr=midr, rbuf=rbuf, stg=stg, ci=ci):
                        cnt = p["NA"] * (c["R"] // 16)
                        with_units = tailed and ci == 0
                        def body(stg, *unit_bufs):
                            if with_units:
                                prologue, head, tail, epilogue = shared_down.loop_units(units, looped, *unit_bufs, acc_m[0][cnt:cnt + units.NG] + acc_m[1][cnt:cnt + units.NG])
                                pl.when(looped > 0)(prologue); bs.TAIL[0] = (looped, head, tail)
                            p["kern"](tokr, probr, mid_hbm, dw_hbm, ds_hbm, sums, midr, dwr, dsr, stg, sem, rbuf, *(acc_m[0][:cnt] + acc_m[1][:cnt]), vis=nv[ci], init=False, dse=dse)
                            if with_units:
                                bs.TAIL[0] = None
                                pl.when(looped > 0)(epilogue)      # before the next class's loop clears the accumulators
                        if stg is None: pl.run_scoped(body, stg_shapes[ci], *(shared_down.loop_scratch(LOCAL, inner, shared_dtype) if with_units else []))
                        else: body(stg)
                    bs.FIRST_ISSUED = True; bs.AFTER_LOOP[0] = lambda ci=ci: start_next(ci)
                    pl.when(nv[ci] > 0)(run_class)
                bs.HOOK[0] = None; bs.VM[0] = None; bs.PCOL[0] = None; bs.PSCALE = False; bs.DEFER = False; bs.SHIFT = False; bs.FIRST_ISSUED = False; bs.AFTER_LOOP[0] = None
                if b >= 1 and 'noring' not in ABL and 'nodrain' not in ABL:
                    ring_progress(b - 1, drain=True)          # finish the previous block's ring before its subtotal buffer is overwritten
                    state[0] = 0
                if 'noring' not in ABL: signal_peers(pltpu.get_barrier_semaphore())      # block b's ring may start here: the previous one has drained
                # emit this block's bf16 subtotal to HBM: 128-row chunks through EMIT_SLOTS staging slots (the cast of chunk i overlaps the DMAs of the chunks before it)
                halves = Rm // 128
                assert EMIT_SLOTS <= midr_all.shape[0] * halves and cols <= midr_all.shape[2], (EMIT_SLOTS, midr_all.shape, cols)  # noqa: SIM300
                def cast_slot(slot, rows):      # 128 rows of the mid-row buffer: no visit copy lands there after the class loops
                    return midr_all.at[slot // halves, pl.ds(pl.multiple_of(slot % halves * 128 + rows.start, 16), rows.size), pl.ds(0, cols)]
                def chunk_copy(slot, i, rows=pl.ds(0, 128)):  # noqa: B008
                    return pltpu.make_async_copy(cast_slot(slot, rows), sub.at[pl.ds(i * 128 + rows.start, rows.size), pl.ds(0, cols)], csems.at[slot])
                def emit(i, c_):
                    slot = i % EMIT_SLOTS
                    @pl.when(i >= EMIT_SLOTS)
                    def _(): chunk_copy(slot, i - EMIT_SLOTS).wait()
                    vals = sums[pl.ds(i * 128, 128)].reshape(128, cols)
                    cast_slot(slot, pl.ds(0, 128))[...] = vals.astype(BF16)
                    if clears: sums[pl.ds(i * 128, 128)] = jnp.zeros((128, *sums.shape[1:]), F32)
                    for q in range(EMIT_PIECES): chunk_copy(slot, i, pl.ds(q * (128 // EMIT_PIECES), 128 // EMIT_PIECES)).start()      # one wait of the whole chunk takes all its pieces
                    return c_
                if 'noemit' not in ABL:
                    chunks = NTOK // 128
                    lax.fori_loop(0, chunks, emit, 0)
                    for i in range(max(0, chunks - EMIT_SLOTS), chunks): chunk_copy(i % EMIT_SLOTS, i).wait()
                if 'noring' not in ABL:
                    first_reads(b)
                    ring_ready()
            return block_scope, scratch

        def run_blocks(sums, blocks):      # blocks of one panel count, in one scope of their sums
            for b in blocks:
                block_scope, scratch = build_block(b, *BLOCKS[b])
                pl.run_scoped(functools.partial(block_scope, sums), *scratch)
        for _, blocks in itertools.groupby(range(len(BLOCKS)), key=lambda b: BLOCKS[b][1]):
            blocks = list(blocks)
            pl.run_scoped(functools.partial(run_blocks, blocks=blocks), pltpu.VMEM((NTS, 2 * BLOCKS[blocks[0]][1], 128), F32))
        if 'noring' not in ABL:
            last = len(BLOCKS) - 1
            if shared_shapes is not None:
                shared_down.shared_down_overlapped(lambda idle, polls: ring_progress(last, drain=True, idle=idle, polls=polls), units, start=looped)
            else:
                ring_progress(last, drain=True)
            out_store(last).wait()
            state[0] = 0
        elif shared_shapes is not None:
            raise NotImplementedError("the 'noring' ablation does not run the fused shared down")

    in_specs = []
    for c in classes: in_specs += [smem, smem, smem, smem]
    in_specs += [smem, pl.BlockSpec(memory_space=pltpu.VMEM), hbm, hbm, hbm, pl.BlockSpec(memory_space=pltpu.VMEM)]
    if shared_shapes is not None: in_specs += [hbm, hbm]
    def run(tables, layer, *args):
        sc = [pltpu.SemaphoreType.DMA((STREAMS,)), pltpu.SemaphoreType.DMA((2, STREAMS)), pltpu.SemaphoreType.REGULAR((STREAMS,)), pltpu.SemaphoreType.DMA,
              pltpu.SMEM((1 + 2 * STREAMS,), jnp.int32), pltpu.SMEM((6 * stride,), jnp.int32), pltpu.SMEM((1,), jnp.int32),
              pltpu.VMEM((LOCAL, MAXW), F32), pltpu.VMEM((2, LOCAL, MAXW), F32), pltpu.VMEM((STREAMS, LOCAL // 4, 384), BF16), pltpu.SemaphoreType.DMA((STREAMS,)), pltpu.SemaphoreType.DMA((EMIT_SLOTS,)),
              pltpu.SMEM((tok_words,), jnp.int32), pltpu.VMEM((tok_words // 128 + 1, 128), jnp.int32), pltpu.SemaphoreType.DMA]
        out_shape = (jax.ShapeDtypeStruct((LOCAL, 3584), F32), jax.ShapeDtypeStruct((NTOK, MAXW), BF16))
        if shared_shapes is not None:
            out_shape += (jax.ShapeDtypeStruct((2 * LOCAL, hidden), F32), jax.ShapeDtypeStruct((LOCAL, hidden), F32)); sc = sc + [pltpu.SemaphoreType.DMA]
        sc = sc + [pltpu.SemaphoreType.REGULAR]
        return pl.pallas_call(kernel, out_shape=out_shape,
                              grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2, in_specs=in_specs, out_specs=(hbm,) * len(out_shape), scratch_shapes=sc),
                              compiler_params=pltpu.CompilerParams(
                                  collective_id=collective_id, vmem_limit_bytes=64 * 1024 ** 2, disable_bounds_checks=True,
                                  flags={"XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": EVEN_CRITICAL}),
                              name="v2_dn_ring")(jnp.asarray(tables, jnp.int32), layer, *args)
    return run
