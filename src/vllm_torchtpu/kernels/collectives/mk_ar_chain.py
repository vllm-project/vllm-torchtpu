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
"""Decode-megakernel gate: a chain of all-reduces inside ONE persistent Pallas call.

The decoder pattern of the per-op microbench (k7), y = AR(h); res += y;
h = RMSNorm(res) * w[i % 8], repeated `nar` times, runs as a `fori_loop` in a
single pallas_call. There is one barrier per call. The residual and the state
stay in VMEM across iterations. The semaphores and the receive slots are reused
(two slots, alternating by iteration parity).

Modes:
  flat  each rank pushes its whole bf16 [T, H] partial to the 7 peers' VMEM
        slots (one hop), waits, and sums the 8 slots in rank order in f32.
  rsag  reduce-scatter of n column chunks (rank r owns chunk r, f32 sum in
        rank order) and an all-gather of the owned chunk, both in-kernel.
  none  no communication: y = h * 0.125 (the in-kernel norm-only control).

flat and rsag sum every element in rank order in f32 and round once to bf16,
the same as tp_all_reduce, so each all-reduce has the same bits.

Reuse is safe with two slots: a rank can start iteration i + 1 only after
every peer has started iteration i (it waited for their data), so a peer is
done reading the slot of iteration i - 1 that i + 1 overwrites. Sends of
iteration i - 1 are waited before their source (the state slot) is
overwritten at the end of iteration i.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BF16, F32 = jnp.bfloat16, jnp.float32
COLLECTIVE_ID = 0
_MESH = pl.DeviceIdType.MESH
MODES = ("flat", "rsag", "none")
# The vendored AllReduceRing (mk_bs_ring): hier mode, rsag.
BS_MODES = {"bs_flat": (0, False), "bs_rsag": (0, True), "bs_hier1": (1, False),
            "bs_hier2": (2, False), "bs_hier3": (3, False)}


def _bs_scratch(n, t, h, mode):
    from . import mk_bs_ring as bs
    cp = bs.wide_params(n, t, h, *BS_MODES[mode])
    scr = {**bs.ring_scratch(cp), **bs.stage_scratch(cp)}
    return bs, cp, list(scr), list(scr.values())


def _nbytes(shape_dtype):
    import math
    try:
        return math.prod(shape_dtype.shape) * jnp.dtype(shape_dtype.dtype).itemsize
    except Exception:  # noqa: BLE001  semaphores
        return 0


def scratch_bytes(n: int, t: int, h: int, mode: str) -> int:
    """VMEM bytes of the kernel's inputs, outputs and scratch."""
    tile = t * h * 2
    total = tile + 8 * h * 4 + 2 * tile  # x, w, two outputs
    total += 2 * tile + tile  # state slots, residual
    if mode == "flat":
        total += 2 * n * tile
    elif mode == "rsag":
        total += 2 * tile + 2 * tile // n + 2 * tile  # chunk slots, red, y slots
    elif mode in BS_MODES:
        total += sum(_nbytes(v) for v in _bs_scratch(n, t, h, mode)[3])
    return total


@functools.cache
def _call(n: int, t: int, h: int, nar: int, mode: str, eps: float = 1e-6):
    if mode not in MODES and mode not in BS_MODES:
        raise ValueError(mode)
    if mode in BS_MODES:
        return _bs_call(n, t, h, nar, mode, eps)
    cw = h // n
    comm = mode != "none"

    def kernel(rank_ref, x_ref, w_ref, h_out, y_out, hbuf, res, recv, red, ybuf,
               ssem, rsem, ssem2, rsem2):
        me = rank_ref[0]
        if comm:
            barrier = pltpu.get_barrier_semaphore()
            for d in range(n):
                pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
            pl.semaphore_wait(barrier, n)

        def col(ref, c):
            return ref.at[:, pl.ds(pl.multiple_of(c * cw, cw), cw)]

        def rs_copies(slot):
            out = []
            for step in range(1, n):
                p = lax.rem(me + step, n)
                src = hbuf.at[slot] if mode == "flat" else col(hbuf.at[slot], p)
                out.append(pltpu.make_async_remote_copy(
                    src, recv.at[slot, me], ssem.at[slot, step], rsem.at[slot, me],
                    device_id=(p,), device_id_type=_MESH))
            return out

        def ag_copies(slot):
            out = []
            for step in range(1, n):
                p = lax.rem(me + step, n)
                out.append(pltpu.make_async_remote_copy(
                    red.at[slot], col(ybuf.at[slot], me), ssem2.at[slot, step],
                    rsem2.at[slot, me], device_id=(p,), device_id_type=_MESH))
            return out

        def wait_recv(dst_of, sem, slot):
            for step in range(1, n):
                p = lax.rem(me + n - step, n)
                pltpu.make_async_copy(dst_of(p), dst_of(p), sem.at[slot, p]).wait_recv()

        def wait_sends(slot):
            for c in rs_copies(slot):
                c.wait_send()
            if mode == "rsag":
                for c in ag_copies(slot):
                    c.wait_send()

        hbuf[0] = x_ref[...]
        res[...] = x_ref[...]

        def body(i, carry):
            slot = lax.rem(i, 2)
            if mode == "none":
                y = hbuf[slot] * jnp.asarray(0.125, BF16)
            else:
                for c in rs_copies(slot):
                    c.start()
                if mode == "flat":
                    recv[slot, me] = hbuf[slot]
                else:
                    recv[slot, me] = hbuf[slot, :, pl.ds(pl.multiple_of(me * cw, cw), cw)]
                wait_recv(lambda p: recv.at[slot, p], rsem, slot)
                acc = recv[slot, 0].astype(F32)
                for s in range(1, n):
                    acc = acc + recv[slot, s].astype(F32)
                if mode == "flat":
                    y = acc.astype(BF16)
                else:
                    red[slot] = acc.astype(BF16)
                    ybuf[slot, :, pl.ds(pl.multiple_of(me * cw, cw), cw)] = red[slot]
                    for c in ag_copies(slot):
                        c.start()
                    wait_recv(lambda p: col(ybuf.at[slot], p), rsem2, slot)
                    y = ybuf[slot]
            r = res[...] + y
            res[...] = r
            xf = r.astype(F32)
            wi = w_ref[pl.ds(lax.rem(i, 8), 1), :]
            hn = (xf * lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + eps) * wi).astype(BF16)
            if comm:
                @pl.when(i > 0)
                def _():
                    wait_sends(1 - slot)

            hbuf[1 - slot] = hn

            @pl.when(i == nar - 1)
            def _():
                y_out[...] = y

            return carry

        lax.fori_loop(0, nar, body, 0)
        if comm:
            wait_sends(lax.rem(nar - 1, 2))
        h_out[...] = hbuf[nar % 2]

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    recv_shape = (2, n, t, h) if mode == "flat" else (2, n, t, cw)
    used = scratch_bytes(n, t, h, mode)
    return pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((t, h), BF16), jax.ShapeDtypeStruct((t, h), BF16)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem, vmem],
            out_specs=(vmem, vmem),
            scratch_shapes=[
                pltpu.VMEM((2, t, h), BF16),  # state slots (send source)
                pltpu.VMEM((t, h), BF16),  # residual
                pltpu.VMEM(recv_shape if comm else (1, 8, 128), BF16),
                pltpu.VMEM((2, t, cw) if mode == "rsag" else (1, 8, 128), BF16),
                pltpu.VMEM((2, t, h) if mode == "rsag" else (1, 8, 128), BF16),
                *[pltpu.SemaphoreType.DMA((2, n)) for _ in range(4)],
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID if comm else None,
            vmem_limit_bytes=used + (8 << 20),
        ),
        name=f"mk_ar_chain-{mode}-t_{t}-h_{h}-n_{n}-k_{nar}",
    )


def _rms_w(r, w_ref, i, eps):
    xf = r.astype(F32)
    wi = w_ref[pl.ds(lax.rem(i, 8), 1), :]
    return (xf * lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + eps) * wi).astype(BF16)


def _bs_call(n, t, h, nar, mode, eps):
    bs, cp, keys, shapes = _bs_scratch(n, t, h, mode)

    def kernel(rank_ref, x_ref, w_ref, h_out, y_out, hbuf, res, *refs):
        me = rank_ref[0]
        scr = dict(zip(keys, refs))
        ring = bs.AllReduceRing(cp, scr, me)
        barrier = pltpu.get_barrier_semaphore()
        for d in range(n):
            pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, n)
        hbuf[0] = x_ref[...]
        res[...] = x_ref[...]

        def body(i, carry):
            slot = lax.rem(i, 2)
            y = ring.allreduce(slot, hbuf[slot].astype(F32), i < 2).astype(BF16)
            r = res[...] + y
            res[...] = r
            hbuf[1 - slot] = _rms_w(r, w_ref, i, eps)

            @pl.when(i == nar - 1)
            def _():
                y_out[...] = y

            return carry

        lax.fori_loop(0, nar, body, 0)
        for s in range(min(nar, 2)):
            for rnd_i in cp.AR_ROUNDS:
                for d in ring.ar_copies(s, rnd_i):
                    d.wait_send()
        h_out[...] = hbuf[nar % 2]

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    used = scratch_bytes(n, t, h, mode)
    return pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((t, h), BF16), jax.ShapeDtypeStruct((t, h), BF16)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem, vmem],
            out_specs=(vmem, vmem),
            scratch_shapes=[pltpu.VMEM((2, t, h), BF16), pltpu.VMEM((t, h), BF16), *shapes],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID, vmem_limit_bytes=used + (8 << 20)),
        name=f"mk_ar_chain-{mode}-t_{t}-h_{h}-n_{n}-k_{nar}",
    )


def chain(x: jax.Array, rank: jax.Array, w: jax.Array, n: int, nar: int, mode: str):
    """(h, y_last) of the nar-step chain on bf16 x [T, H] (this rank's partial)
    and f32 w [8, H]; call under shard_map over the 1-D mesh of n ranks."""
    t, h = x.shape
    return _call(n, t, h, nar, mode)(rank.reshape(1).astype(jnp.int32), x, w)
