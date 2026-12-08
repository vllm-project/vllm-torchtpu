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
"""Hierarchical all-reduce of a bf16 [m, h] tensor over the 8 TensorCores of a
tpu7x 2x2x1 host, routed over the 2-D chip hypercube.

Mesh index d is device d of the host in ascending device id: devices 2k and
2k + 1 are the two cores of chip k, and chip k sits at x = k & 1, y = k >> 1.
An all-reduce of this size is bound by the inter-chip links. A direct
all-to-all between the 4 chips (and XLA's all-reduce) sends a third of its
bytes across the 2x2 diagonal, two hops; here every inter-chip copy goes to the
x or the y neighbour, and each core sends half of its data x-first and half
y-first so both dimensions carry data at once. That is 25% less load per link,
and with the row pipelining below ~28% less time than the XLA all-reduce
at 256 to 1024 rows of 4096.

  P1  intra RS : core parity p keeps column half p (width W = h / 2) and sums
                 it with the partner core's copy (chip sum).
  A   inter RS : G0 = the first W / 2 columns go x-first: block 1 - x (W / 4)
                 to the x neighbour, block x kept and summed with the one
                 received. G1 = the last W / 2 columns go y-first.
  B   inter RS : G0 then y (sub-block 1 - y, W / 8, to the y neighbour), G1
                 then x. Each core now owns two W / 8 blocks summed over all 8
                 cores.
  B'  inter AG : the G0 block to the y neighbour's output, G1 to x's.
  A'  inter AG : the completed W / 4 G0 block to x, G1 to y.
  P4  intra AG : each piece of half p goes to the partner's output as soon
                 as it is complete.

The rows are split into up to 4 chunks that go through these stages one
after another, so one chunk's inter-chip copies overlap the next chunk's
sums and copies (~12% faster than unchunked at 512 to 1024 rows).

Every stage sums in f32 in a fixed order (lower device / chip first) and
rounds to bf16 for the wire. Each output element is summed by exactly one
core and copied to the others, so every rank gets bitwise identical results.
The barrier semaphore makes every peer enter the kernel before the first
remote copy; every copy is waited before exit.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BF16, F32 = jnp.bfloat16, jnp.float32
NUM_DEVICES = 8
COLLECTIVE_ID = 0
_MESH = pl.DeviceIdType.MESH
_VMEM_HEADROOM = 1.25
_VMEM_FLOOR = 16 << 20
# Of the VMEM capacity; the rest is left to the compiler.
_VMEM_FRACTION = 0.75


# Row chunks pipelined through the stages; a chunk must hold whole bf16 row
# tiles (a sub-tile DMA chunk does not complete).
_MAX_CHUNKS = 4
_NUM_SEMS = 24


def _row_block(m: int) -> int:
    for rb in (64, 32, 16):
        if m % rb == 0:
            return rb
    return 0


def num_chunks(m: int, tile_rows: int = 16) -> int:
    nc = _MAX_CHUNKS
    while nc > 1 and (m % nc or (m // nc) % tile_rows):
        nc //= 2
    return nc


def vmem_bytes(m: int, h: int) -> int:
    """Scratch: own half, received half, chip sum ([m, h / 2] each), four
    [m, h / 8] and four [m, h / 16] bf16 buffers."""
    w = h // 2
    return 2 * m * (3 * w + 4 * (w // 4) + 4 * (w // 8))


def supported(n: int, m: int, h: int, dtype) -> bool:
    """Whether the kernel takes a [m, h] `dtype` operand over n ranks: 8 ranks,
    bf16, h / 16 a multiple of the lane count, whole row tiles, and VMEM."""
    info = pltpu.get_tpu_info()
    if (
        n != NUM_DEVICES
        or jnp.dtype(dtype) != jnp.dtype(BF16)
        or h % (16 * info.num_lanes)
        or m < 1
        or m % info.get_sublane_tiling(BF16)
        or not _row_block(m)
    ):
        return False
    limit = vmem_limit_bytes(m, h)
    return limit <= int(info.vmem_capacity_bytes * _VMEM_FRACTION)


def vmem_limit_bytes(m: int, h: int) -> int:
    return max(int(vmem_bytes(m, h) * _VMEM_HEADROOM) + (4 << 20), _VMEM_FLOOR)


def _kernel(
    rank_ref,
    x_ref,
    out_ref,
    own,
    p1r,
    hb,
    ra0,
    ra1,
    sa0,
    sa1,
    rb0,
    rb1,
    fb0,
    fb1,
    sem,
    *,
    m,
    h,
    rb,
    nc,
):
    me = rank_ref[0]
    chip = me // 2
    p = me % 2
    xb = chip & 1
    yb = (chip >> 1) & 1
    partner = me ^ 1
    xn = (chip ^ 1) * 2 + p
    yn = (chip ^ 2) * 2 + p
    w = h // 2
    w2, w4, w8 = w // 2, w // 4, w // 8
    mc = m // nc

    def S(s, c):
        return sem.at[s * nc + c]

    def blk(ref, c, start, size):
        return ref.at[pl.ds(c * mc, mc), pl.ds(pl.multiple_of(start, 128), size)]

    def send(src, dst, s_send, s_recv, c, dev):
        cp = pltpu.make_async_remote_copy(
            src, dst, S(s_send, c), S(s_recv, c), device_id=(dev,), device_id_type=_MESH
        )
        cp.start()
        return cp

    def wait_recv(dst, s, c):
        pltpu.make_async_copy(dst, dst, S(s, c)).wait_recv()

    def add_into(dst, a, b, a_first):
        def body(i, carry):
            r = pl.ds(pl.multiple_of(i * rb, rb), rb)
            u = a[r, :].astype(F32)
            v = b[r, :].astype(F32)
            dst[r, :] = jnp.where(a_first, u + v, v + u).astype(dst.dtype)
            return carry

        lax.fori_loop(0, mc // rb, body, 0)

    barrier = pltpu.get_barrier_semaphore()
    for d in range(NUM_DEVICES):
        pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
    own_copy = pltpu.make_async_copy(
        x_ref.at[:, pl.ds(pl.multiple_of(p * w, 128), w)], own, S(0, 0)
    )
    own_copy.start()
    pl.semaphore_wait(barrier, NUM_DEVICES)
    sends = []
    for c in range(nc):
        sends.append(
            send(blk(x_ref, c, (1 - p) * w, w), blk(p1r, c, 0, w), 1, 2, c, partner)
        )
    own_copy.wait()
    # P1 sum + A sends per chunk
    for c in range(nc):
        wait_recv(blk(p1r, c, 0, w), 2, c)
        add_into(blk(hb, c, 0, w), blk(own, c, 0, w), blk(p1r, c, 0, w), p == 0)
        sends.append(
            send(blk(hb, c, (1 - xb) * w4, w4), blk(ra0, c, 0, w4), 3, 4, c, xn)
        )
        sends.append(
            send(blk(hb, c, w2 + (1 - yb) * w4, w4), blk(ra1, c, 0, w4), 5, 6, c, yn)
        )
    # A sums + B sends
    for c in range(nc):
        wait_recv(blk(ra0, c, 0, w4), 4, c)
        add_into(
            blk(sa0, c, 0, w4), blk(hb, c, xb * w4, w4), blk(ra0, c, 0, w4), xb == 0
        )
        sends.append(
            send(blk(sa0, c, (1 - yb) * w8, w8), blk(rb0, c, 0, w8), 7, 8, c, yn)
        )
        wait_recv(blk(ra1, c, 0, w4), 6, c)
        add_into(
            blk(sa1, c, 0, w4),
            blk(hb, c, w2 + yb * w4, w4),
            blk(ra1, c, 0, w4),
            yb == 0,
        )
        sends.append(
            send(blk(sa1, c, (1 - xb) * w8, w8), blk(rb1, c, 0, w8), 9, 10, c, xn)
        )
    off_b0 = p * w + xb * w4 + yb * w8
    off_b1 = p * w + w2 + yb * w4 + xb * w8
    # B sums -> out, B' sends, P4 forwards
    for c in range(nc):
        wait_recv(blk(rb0, c, 0, w8), 8, c)
        add_into(
            blk(fb0, c, 0, w8), blk(sa0, c, yb * w8, w8), blk(rb0, c, 0, w8), yb == 0
        )
        wait_recv(blk(rb1, c, 0, w8), 10, c)
        add_into(
            blk(fb1, c, 0, w8), blk(sa1, c, xb * w8, w8), blk(rb1, c, 0, w8), xb == 0
        )
        l0 = pltpu.make_async_copy(
            blk(fb0, c, 0, w8), blk(out_ref, c, off_b0, w8), S(11, c)
        )
        l1 = pltpu.make_async_copy(
            blk(fb1, c, 0, w8), blk(out_ref, c, off_b1, w8), S(12, c)
        )
        l0.start()
        l1.start()
        sends.append(
            send(blk(fb0, c, 0, w8), blk(out_ref, c, off_b0, w8), 13, 14, c, yn)
        )
        sends.append(
            send(blk(fb1, c, 0, w8), blk(out_ref, c, off_b1, w8), 15, 16, c, xn)
        )
        sends.append(
            send(blk(fb0, c, 0, w8), blk(out_ref, c, off_b0, w8), 21, 22, c, partner)
        )
        sends.append(
            send(blk(fb1, c, 0, w8), blk(out_ref, c, off_b1, w8), 21, 22, c, partner)
        )
        l0.wait()
        l1.wait()
    off_r0 = p * w + xb * w4 + (1 - yb) * w8
    off_r1 = p * w + w2 + yb * w4 + (1 - xb) * w8
    off_a0 = p * w + xb * w4
    off_a1 = p * w + w2 + yb * w4
    for c in range(nc):
        wait_recv(blk(out_ref, c, off_r0, w8), 14, c)
        sends.append(
            send(
                blk(out_ref, c, off_r0, w8),
                blk(out_ref, c, off_r0, w8),
                21,
                22,
                c,
                partner,
            )
        )
        wait_recv(blk(out_ref, c, off_r1, w8), 16, c)
        sends.append(
            send(
                blk(out_ref, c, off_r1, w8),
                blk(out_ref, c, off_r1, w8),
                21,
                22,
                c,
                partner,
            )
        )
        sends.append(
            send(
                blk(out_ref, c, off_a0, w4), blk(out_ref, c, off_a0, w4), 17, 18, c, xn
            )
        )
        sends.append(
            send(
                blk(out_ref, c, off_a1, w4), blk(out_ref, c, off_a1, w4), 19, 20, c, yn
            )
        )
    off_q0 = p * w + (1 - xb) * w4
    off_q1 = p * w + w2 + (1 - yb) * w4
    for c in range(nc):
        wait_recv(blk(out_ref, c, off_q0, w4), 18, c)
        sends.append(
            send(
                blk(out_ref, c, off_q0, w4),
                blk(out_ref, c, off_q0, w4),
                21,
                23,
                c,
                partner,
            )
        )
        wait_recv(blk(out_ref, c, off_q1, w4), 20, c)
        sends.append(
            send(
                blk(out_ref, c, off_q1, w4),
                blk(out_ref, c, off_q1, w4),
                21,
                23,
                c,
                partner,
            )
        )
    for c in range(nc):
        for _ in range(4):
            wait_recv(blk(out_ref, c, (1 - p) * w, w8), 22, c)
        for _ in range(2):
            wait_recv(blk(out_ref, c, (1 - p) * w, w4), 23, c)
    for cp in sends:
        cp.wait_send()


def kernel_name(m: int, h: int) -> str:
    return f"hypercube_all_reduce-m_{m}-h_{h}"


@functools.cache
def hypercube_all_reduce_call(m: int, h: int):
    """pallas_call(rank int32 [1], x bf16 [m, h]) -> bf16 [m, h], the sum of x
    over the 8 ranks. Call under shard_map over the host's 8 devices in
    ascending device id, with rank this device's index; every rank must make
    the same call."""
    if not supported(NUM_DEVICES, m, h, BF16):
        raise ValueError(f"{kernel_name(m, h)}: unsupported geometry")
    w = h // 2
    nc = num_chunks(m, pltpu.get_tpu_info().get_sublane_tiling(BF16))
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        functools.partial(_kernel, m=m, h=h, rb=_row_block(m // nc), nc=nc),
        out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm],
            out_specs=hbm,
            scratch_shapes=[
                pltpu.VMEM((m, w), BF16),  # own half
                pltpu.VMEM((m, w), BF16),  # partner's copy of it
                pltpu.VMEM((m, w), BF16),  # chip sum
                pltpu.VMEM((m, w // 4), BF16),  # A: received G0 block
                pltpu.VMEM((m, w // 4), BF16),  # A: received G1 block
                pltpu.VMEM((m, w // 4), BF16),  # A: G0 sum
                pltpu.VMEM((m, w // 4), BF16),  # A: G1 sum
                pltpu.VMEM((m, w // 8), BF16),  # B: received G0 sub-block
                pltpu.VMEM((m, w // 8), BF16),  # B: received G1 sub-block
                pltpu.VMEM((m, w // 8), BF16),  # B: reduced G0 block
                pltpu.VMEM((m, w // 8), BF16),  # B: reduced G1 block
                pltpu.SemaphoreType.DMA((_NUM_SEMS * nc,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes(m, h),
            collective_id=COLLECTIVE_ID,
        ),
        name=kernel_name(m, h),
    )
