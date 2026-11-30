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
import jax, jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as K
from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe import fused
from . import shared as shared_down
from . import loops as cl
from . import split as bs
from .loops import T, BF16, F32, U32, KDN, sdt
from .lib import BLOCKS, RCS, DNGAP, UB, JUNK, caps_for, BOUND_CLASSES

RANKS, STREAMS = 8, 12
MAXW = 1024
SPARSE_POLL = True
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
    classes = [dict(R=R_c, GAP=DNGAP[R_c], GRP=(1000 if R_c in BOUND_CLASSES else 3), BOUND=R_c in BOUND_CLASSES, cap=caps[R_c]) for R_c in RCS]
    if shared_shapes is not None:
        inner, hidden, shared_dtype = shared_shapes
        assert shared_down.supports(LOCAL, inner, hidden), (LOCAL, inner, hidden)
    ncls = len(classes); Rm = max(c["R"] for c in classes)

    def kernel(tables, layer_ref, *refs):
        refs = list(refs); per = [refs[4 * i:4 * i + 4] for i in range(ncls)]; refs = refs[4 * ncls:]
        nv, ids2d, probs2d, dw_hbm, ds_hbm, mid_hbm = refs[:6]; refs = refs[6:]      # mid_hbm: the packed mid rows of every visit (per-class vmid tables give the offsets)
        if shared_shapes is not None: mid_ref, sdown_ref = refs[:2]; refs = refs[2:]
        out, sub = refs[:2]; refs = refs[2:]
        if shared_shapes is not None: partial_ref, partner_ref = refs[:2]; refs = refs[2:]
        sends, receives, credits, stores, state, ring_meta, pcount, payload, rx, xstage, xsems, cast, csems = refs[:13]
        pair_sems = refs[13] if shared_shapes is not None else None
        if shared_shapes is not None: fused._enter_pair_exchange(RANKS)      # every rank has entered: the chip partner's `partner` output is live for the exchange copies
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

        def ring_progress(b, *, drain, poll_round=0, idle=None, polls=0):
            """one pass over the ring state machine for block b's subtotal (HBM `sub`), output columns [col0, col0 + cols) of `out`"""
            col0, npb = BLOCKS[b]; width_b = npb * T
            streams = K._regions(LOCAL, width_b); count = len(streams)
            def remote(stream, rows, cols, target, bank):
                return pltpu.make_async_remote_copy(payload.at[rows, cols], rx.at[bank, rows, cols], sends.at[stream], receives.at[bank, stream],
                                                    device_id=target, device_id_type=pl.DeviceIdType.MESH)
            def xcopy(stream, step, begin, size, col_begin, width, base):
                """async copy of the subtotal rows this stream folds in at ring step `step` (owner block of that step) into the stream's staging slot"""
                source_rows = pl.ds(pl.multiple_of(ring_meta[base + 2 + step], LOCAL) + begin, size)
                return pltpu.make_async_copy(sub.at[source_rows, pl.ds(col_begin, width)], xstage.at[stream, pl.ds(0, size), pl.ds(0, width)], xsems.at[stream])

            @pl.when(state[0] == 0)
            def initialize():
                peers = [(ring_meta[d * stride],) for d in range(6)]
                sem = pltpu.get_barrier_semaphore()
                for peer in peers: pl.semaphore_signal(sem, 1, device_id=peer, device_id_type=pl.DeviceIdType.MESH)
                pl.semaphore_wait(sem, len(peers))
                @functools.partial(pl.run_scoped, ready=pltpu.SemaphoreType.REGULAR)
                def initialized(ready):
                    for peer in peers: pl.semaphore_signal(ready, 1, device_id=peer, device_id_type=pl.DeviceIdType.MESH)
                    pl.semaphore_wait(ready, len(peers))
                for stream, region in enumerate(streams):
                    begin, size, col_begin, width = region
                    xcopy(stream, 0, begin, size, col_begin, width, (stream % 6) * stride).start()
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
                for stream, region in enumerate(streams):
                    if selected is not None and (stream // 6) != selected: continue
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
                    sweep()
                    if idle is not None: idle(i)
                    return i + 1
                lax.while_loop(lambda i: (state[0] != 1) | (i < polls), iterate, jnp.int32(0))      # `idle(poll)` after each of at least `polls` polls
                done = pltpu.make_async_copy(payload.at[:, pl.ds(0, width_b)], out.at[:, pl.ds(col0, width_b)], stores)
                done.start(); done.wait()
            else:
                @pl.when(state[0] != 1)
                def progress():
                    for group in range(2):
                        @pl.when(((poll_round & 1) == group) | (not SPARSE_POLL))
                        def selected(*, group=group): sweep(group)

        for b, (col0, npb) in enumerate(BLOCKS):
            cols = npb * T; Ub = UB[npb]
            saved = (bs.R, bs.RC, bs.GAP, bs.GRP, bs.NIDX, bs.DYNEXP, bs.CHAIN, bs.PROD, bs.GROUP, bs.CMODE, bs.NBANK)
            parts = []
            for c in classes:
                _globals(c); parts.append(bs.make_dn(c["cap"], npb, Ub, 2, False, False, NTS, col0, False, parts=True))
            (bs.R, bs.RC, bs.GAP, bs.GRP, bs.NIDX, bs.DYNEXP, bs.CHAIN, bs.PROD, bs.GROUP, bs.CMODE, bs.NBANK) = saved
            NS = parts[0]["NS"]
            scratch = [pltpu.VMEM((NTS, 2 * npb, 128), F32), pltpu.VMEM((NS, KDN // 8, cols), U32), pltpu.VMEM((NS, KDN // 32, cols), sdt()), pltpu.SemaphoreType.DMA((NS, 3)),
                       pltpu.VMEM((NS, Rm, KDN), BF16), pltpu.VMEM((Ub, Rm, npb * T), F32)] + [pltpu.VMEM((Ub, c["R"], 2 * npb, 128), BF16) for c in classes]
            nacc = max(p["NA"] * (c["R"] // 16) for c, p in zip(classes, parts))      # accumulators per MXU of the biggest class: allocated once per block, each class uses a prefix
            scratch += [pltpu.ACC(m)((16, T), F32) for m in range(2) for _ in range(nacc)]

            def block_scope(sums, dwr, dsr, sem, midr_all, rbuf_all, *rest, b=b, parts=parts, npb=npb, cols=cols, col0=col0, nacc=nacc):
                stgs = rest[:ncls]; accs_all = rest[ncls:]; acc_m = [list(accs_all[m * nacc:(m + 1) * nacc]) for m in range(2)]
                sums[...] = jnp.zeros(sums.shape, F32)
                if b >= 1 and 'noring' not in ABL and 'nopoll' not in ABL:
                    def hook():
                        pc = pcount[0]; pcount[0] = pc + 1
                        ring_progress(b - 1, drain=False, poll_round=pc)
                    bs.HOOK[0] = hook
                for ci, (c, p) in enumerate(zip(classes, parts)):
                    vstart, vlen, vexp, vmid = per[ci]; Rc = c["R"]
                    tokr = cl.FlatRoutes(ids2d, probs2d, vstart, vlen, NTOK); probr = None      # combine: padding rows -> junk token rows past the window, probability 0
                    midr = midr_all.at[:, pl.ds(0, Rc)]; rbuf = rbuf_all.at[:, pl.ds(0, Rc)]; stg = stgs[ci]
                    _globals(c); bs.VX[0] = vexp; bs.VM[0] = vmid
                    def run_class(p=p, c=c, tokr=tokr, probr=probr, mid_hbm=mid_hbm, midr=midr, rbuf=rbuf, stg=stg, ci=ci):
                        cnt = p["NA"] * (c["R"] // 16)
                        p["kern"](tokr, probr, mid_hbm, dw_hbm, ds_hbm, sums, midr, dwr, dsr, stg, sem, rbuf, *(acc_m[0][:cnt] + acc_m[1][:cnt]), vis=nv[ci], init=False)
                    pl.when(nv[ci] > 0)(run_class)
                bs.HOOK[0] = None; bs.VM[0] = None
                if b >= 1 and 'noring' not in ABL and 'nodrain' not in ABL:
                    ring_progress(b - 1, drain=True)          # finish the previous block's ring before its subtotal buffer is overwritten
                    state[0] = 0
                # emit this block's bf16 subtotal to HBM: 128-row chunks, double-buffered (the cast of chunk i overlaps the DMA of chunk i-1)
                def chunk_copy(slot, i):
                    return pltpu.make_async_copy(cast.at[slot, :, pl.ds(0, cols)], sub.at[pl.ds(i * 128, 128), pl.ds(0, cols)], csems.at[slot])
                def emit(i, c_):
                    slot = i & 1
                    @pl.when(i >= 2)
                    def _(): chunk_copy(slot, i - 2).wait()
                    vals = sums[pl.ds(i * 128, 128)].reshape(128, cols)
                    cast[slot, :, pl.ds(0, cols)] = vals.astype(BF16)
                    chunk_copy(slot, i).start()
                    return c_
                if 'noemit' not in ABL:
                    lax.fori_loop(0, NTOK // 128, emit, 0)
                    chunk_copy(0, NTOK // 128 - 2).wait(); chunk_copy(1, NTOK // 128 - 1).wait()
            pl.run_scoped(block_scope, *scratch)
        if 'noring' not in ABL:
            last = len(BLOCKS) - 1
            if shared_shapes is not None:
                shared_down.shared_down_overlapped(lambda idle, polls: ring_progress(last, drain=True, idle=idle, polls=polls), mid_ref, sdown_ref.at[layer_ref[0]],
                                                   partial_ref, partner_ref, pair_sems, rows=LOCAL)
            else:
                ring_progress(last, drain=True)
            state[0] = 0
        elif shared_shapes is not None:
            raise NotImplementedError("the 'noring' ablation does not run the fused shared down")

    in_specs = []
    for c in classes: in_specs += [smem, smem, smem, smem]
    in_specs += [smem, smem, smem, hbm, hbm, hbm]
    if shared_shapes is not None: in_specs += [hbm, hbm]
    def run(tables, layer, *args):
        sc = [pltpu.SemaphoreType.DMA((STREAMS,)), pltpu.SemaphoreType.DMA((2, STREAMS)), pltpu.SemaphoreType.REGULAR((STREAMS,)), pltpu.SemaphoreType.DMA,
              pltpu.SMEM((1 + 2 * STREAMS,), jnp.int32), pltpu.SMEM((6 * stride,), jnp.int32), pltpu.SMEM((1,), jnp.int32),
              pltpu.VMEM((LOCAL, MAXW), F32), pltpu.VMEM((2, LOCAL, MAXW), F32), pltpu.VMEM((STREAMS, LOCAL // 4, 384), BF16), pltpu.SemaphoreType.DMA((STREAMS,)), pltpu.VMEM((2, 128, MAXW), BF16), pltpu.SemaphoreType.DMA((2,))]
        out_shape = (jax.ShapeDtypeStruct((LOCAL, 3584), F32), jax.ShapeDtypeStruct((NTOK, MAXW), BF16))
        if shared_shapes is not None:
            out_shape += (jax.ShapeDtypeStruct((2 * LOCAL, hidden), F32), jax.ShapeDtypeStruct((LOCAL, hidden), F32)); sc = sc + [pltpu.SemaphoreType.DMA((2,))]
        return pl.pallas_call(kernel, out_shape=out_shape,
                              grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2, in_specs=in_specs, out_specs=(hbm,) * len(out_shape), scratch_shapes=sc),
                              compiler_params=pltpu.CompilerParams(collective_id=collective_id, vmem_limit_bytes=64 * 1024 ** 2, disable_bounds_checks=True),
                              name="v2_dn_ring")(jnp.asarray(tables, jnp.int32), layer, *args)
    return run
