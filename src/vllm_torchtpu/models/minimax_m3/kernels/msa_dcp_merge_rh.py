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
"""The MSA DCP head merge of a decode step as one Pallas call per rank: the
LSE merge of every rank's partial attention output of every head, reduced
onto the head block's owner along a recursive-halving tree over the 8
TensorCores of a tpu7x 2x2x1, then normalized and unrotated in place.

The XLA path (`msa_dcp_heads._merge_partials_lse_free`) scales the
partials in one kernel, reduce-scatters ``[64, T + R, 128]`` bf16 with
XLA's collective and divides and unrotates in two fusions after it. Here
the tree is `tp_all_reduce_rh`'s reduce-scatter half (the same layout
table), with head blocks as its chunks:

1. d2d: each core sends its sibling the raw bf16 partials and f32 LSEs of
   the 4 head blocks the sibling's half owns (DMA straight from HBM, no
   compute ahead of it).
2. ICI, first chip dimension: the pair's merge of 2 of the core's 4 blocks
   goes to the same-index core of the neighbouring chip; 2 are kept.
3. ICI, second dimension: the 4-core merge of 1 block goes on, 1 is kept.
4. The owner merges the last block, unrotates it and writes it token-major
   (the output projection's input layout).

A partial on the wire is normalized (``sum w o / sum w`` of the cores it
holds, every value inside the range of the value rows it mixes) with the
LSE of its weights, so any number of merges needs no shared scale. Wire
"i8" sends it as int8 with one f32 absmax scale per (head, token) row:
about half the ICI bytes of bf16 (`wire_bytes`); "bf16" for steps whose
rows do not tile int8 (multiples of 32) or are latency bound. Every merge
is in f32; the result is rounded to bf16 once before the unrotation, as
the XLA path rounds it. A token no rank attended (every LSE -inf) gets 0.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh

BF16, F32, I8 = jnp.bfloat16, jnp.float32, jnp.int8
WIRES = ("i8", "bf16")
DCP = 8
# The TP all-reduce kernels and the DCP exchange use 0 too: every core waits
# only for data its partners send after their own barrier.
COLLECTIVE_ID = 0
_LANES = 128
# Rows of the layout table: tp_all_reduce_rh's, then OWNER + k = the mesh
# index that owns tree chunk k (whose head block chunk k carries).
OWNER = rh._TAB_ROWS
_TAB_ROWS = OWNER + DCP
# Rows of a wire chunk's f32 side rows: the LSE of each of its heads, then
# each head's dequantization scale (unused by wire "bf16").
_LSE, _SCALE = 0, 1


def layout_table(devices) -> np.ndarray:
    """int32 [_TAB_ROWS, 8] over the mesh order (devices with `.coords` and
    `.core_on_chip`, a 2x2x1 of 4 chips x 2 cores): `tp_all_reduce_rh`'s
    table and the owner of each tree chunk."""
    tab = rh.layout_table(devices)
    owner = np.zeros((DCP, DCP), np.int32)
    for i in range(DCP):
        owner[int(tab[rh.OWN, i])] = i
    return np.concatenate([tab, owner]).astype(np.int32)


def supported(num_heads: int, num_tokens: int, head_dim: int, dcp: int, wire: str) -> bool:
    """Whether `merge` takes partials ``[num_heads, num_tokens, head_dim]``
    of a DCP group of `dcp` ranks over `wire`."""
    rows = 32 if wire == "i8" else 16
    return (
        dcp == DCP
        and wire in WIRES
        and num_heads % (8 * DCP) == 0
        and head_dim == _LANES
        and num_tokens > 0
        and num_tokens % rows == 0
    )


def _padded(num_tokens: int) -> int:
    return -(-num_tokens // _LANES) * _LANES


def wire_bytes(num_heads: int, num_tokens: int, head_dim: int, wire: str) -> int:
    """Bytes of one chunk (a rank's head block) on the chip-to-chip wire."""
    local = num_heads // DCP
    item = 1 if wire == "i8" else 2
    return local * num_tokens * head_dim * item + 2 * local * _padded(num_tokens) * 4


def vmem_bytes(num_heads: int, num_tokens: int, head_dim: int, wire: str) -> int:
    local = num_heads // DCP
    tp = _padded(num_tokens)
    block = local * num_tokens * head_dim
    lse = local * tp * 4
    wire_block = block * (1 if wire == "i8" else 2) + 2 * lse
    total = 2 * 4 * (block * 2 + lse)  # own blocks + the sibling's
    total += 2 * (block * 4 + tp * _LANES * 4)  # kept merges
    total += 6 * wire_block  # stage 2 (2 out, 2 in) and stage 3 (1 out, 1 in)
    total += 2 * tp * _LANES * 4 + local * tp * 4  # side-row scratch
    total += num_tokens * local * head_dim * 2 + head_dim * head_dim * 2  # out, hadamard
    return total


def _quantize(o):
    """f32 ``[T, D]`` -> (int8 ``[T, D]``, f32 scales ``[T, 1]``): one absmax
    scale per row, ``q = round(o * 127 / absmax)``."""
    amax = jnp.max(jnp.abs(o), axis=1, keepdims=True)
    inv = jnp.where(amax > 0, 127.0 / jnp.where(amax > 0, amax, 1.0), 0.0)
    q = jnp.round(o * inv).astype(jnp.int32).astype(I8)
    return q, amax * (1.0 / 127.0)


@functools.cache
def _call(num_heads: int, num_tokens: int, head_dim: int, wire: str, axis: str,
          interpret: bool):
    local = num_heads // DCP
    T, D = num_tokens, head_dim
    tp = _padded(T)
    wdt = I8 if wire == "i8" else BF16

    def device(d):
        # The CPU interpreter's discharge of a remote DMA takes a bare index
        # on a 1-D mesh; TPU takes the named axis.
        return d if interpret else {axis: d}

    def kernel(rank_ref, tab_ref, o_hbm, lse_hbm, had_ref, y_ref,
               own_o, own_l, s1_o, s1_l, keep_o, keep_c,
               s2_src, s2_side, s2_in, s2_in_side, s3_src, s3_side, s3_in, s3_in_side,
               cols_ref, rows_ref, pad_ref,
               load_sem, s1_send, s1_recv, s2_send, s2_recv, s3_send, s3_recv):
        me = rank_ref[0]
        sib = tab_ref[rh.SIB, me]
        p2 = tab_ref[rh.P2, me]
        p3 = tab_ref[rh.P3, me]
        own = tab_ref[rh.OWN, me]
        p3own = tab_ref[rh.P3OWN, me]

        def heads(k):
            """Rows of tree chunk k's head block in [H, ...]."""
            return pl.ds(pl.multiple_of(tab_ref[OWNER + k, me] * local, local), local)

        def remote(src, dst, ssem, rsem, dev):
            c = pltpu.make_async_remote_copy(src, dst, ssem, rsem, device_id=device(dev),
                                             device_id_type=pl.DeviceIdType.MESH)
            c.start()
            return c

        def wait(ref, sem):
            pltpu.make_async_copy(ref, ref, sem).wait()

        for i in range(4):
            k = tab_ref[rh.ORDER + i, me]
            j = jax.lax.rem(k, 4)
            for src, dst, n in ((o_hbm, own_o, 0), (lse_hbm, own_l, 1)):
                pltpu.make_async_copy(src.at[heads(k)], dst.at[j], load_sem.at[j, n]).start()

        barrier = pltpu.get_barrier_semaphore()
        for d in (sib, p2, p3):
            pl.semaphore_signal(barrier, inc=1, device_id=device(d),
                                device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(barrier, 3)

        sends = []
        for i in range(4):  # the sibling's blocks, raw, in the order it merges them
            k = tab_ref[rh.SIBORDER + i, me]
            j = jax.lax.rem(k, 4)
            sends.append(remote(o_hbm.at[heads(k)], s1_o.at[j], s1_send.at[i, 0],
                                s1_recv.at[j, 0], sib))
            sends.append(remote(lse_hbm.at[heads(k)], s1_l.at[j], s1_send.at[i, 1],
                                s1_recv.at[j, 1], sib))

        def lse_cols(rows):
            """f32 ``[local, T]`` LSE rows -> ``[tp, 128]``: lane h = head h."""
            pad_ref[...] = jnp.full(pad_ref.shape, -jnp.inf, F32)
            pad_ref[:, :T] = rows
            return pad_ref[...].T

        def side_cols(side):
            """A wire chunk's side rows ``[2, local, tp]`` -> ``[tp, 128]``:
            lane h = head h's LSE, lane local + h its scale."""
            rows_ref[...] = jnp.zeros(rows_ref.shape, F32)
            rows_ref[:local] = side[_LSE]
            rows_ref[local:2 * local] = side[_SCALE]
            return rows_ref[...].T

        lane = jax.lax.broadcasted_iota(jnp.int32, (T, _LANES), 1)

        def merge(a, b, emit):
            """The LSE merge of partials a and b, per head: ``emit(h, o, lse)``
            with ``o [T, D]`` f32 normalized and ``lse [T, 1]``. A partial is
            ``(values(h) -> [T, D], cols [tp, 128], scaled, guard)``: cols lane
            h is head h's LSE (and lane local + h its scale when scaled);
            guard: zero-weight rows may hold anything (raw partials)."""
            for h in range(local):
                la, lb = a[1][:T, h:h + 1], b[1][:T, h:h + 1]
                m = jnp.maximum(la, lb)
                m = jnp.where(m == -jnp.inf, 0.0, m)
                wa, wb = jnp.exp(la - m), jnp.exp(lb - m)
                s = wa + wb
                inv = jnp.where(s > 0, 1.0 / jnp.where(s > 0, s, 1.0), 0.0)
                o = None
                for (values, cols, scaled, guard), w in ((a, wa), (b, wb)):
                    f = w * inv
                    if scaled:
                        f = f * cols[:T, local + h:local + h + 1]
                    term = values(h) * f
                    if guard:
                        term = jnp.where(w > 0, term, 0.0)
                    o = term if o is None else o + term
                emit(h, o, m + jnp.log(s))

        def raw(o_ref, l_ref, j):
            return (lambda h: o_ref[j, h].astype(F32), lse_cols(l_ref[j]), False, True)

        def wired(q_ref, side_ref, s):
            return (lambda h: q_ref[s, h].astype(F32), side_cols(side_ref[s]),
                    wire == "i8", False)

        def kept(s):
            return (lambda h: keep_o[s, h], keep_c[s], False, False)

        def to_wire(src, dst, side_dst, s):
            """Merge into wire chunk ``dst[s]`` and its side rows."""
            acc = [jnp.zeros((T, _LANES), F32)]

            def emit(h, o, lse):
                c = jnp.where(lane == h, lse, acc[0])
                if wire == "i8":
                    q, scale = _quantize(o)
                    dst[s, h] = q
                    c = jnp.where(lane == local + h, scale, c)
                else:
                    dst[s, h] = o.astype(BF16)
                acc[0] = c

            merge(*src, emit)
            cols_ref[...] = jnp.zeros(cols_ref.shape, F32)
            cols_ref[:T] = acc[0]
            rows = cols_ref[...].T  # [128, tp]
            side_dst[s, _LSE] = rows[:local]
            side_dst[s, _SCALE] = rows[local:2 * local]

        def to_keep(src, s):
            acc = [jnp.zeros((T, _LANES), F32)]

            def emit(h, o, lse):
                keep_o[s, h] = o
                acc[0] = jnp.where(lane == h, lse, acc[0])

            merge(*src, emit)
            keep_c[s, :T] = acc[0]

        # Stage 1 merges (own + sibling); the first two go on to p2.
        for i in range(4):
            k = tab_ref[rh.ORDER + i, me]
            j = jax.lax.rem(k, 4)
            wait(own_o.at[j], load_sem.at[j, 0])
            wait(own_l.at[j], load_sem.at[j, 1])
            wait(s1_o.at[j], s1_recv.at[j, 0])
            wait(s1_l.at[j], s1_recv.at[j, 1])
            src = (raw(own_o, own_l, j), raw(s1_o, s1_l, j))
            if i < 2:
                s = jax.lax.rem(k, 2)
                to_wire(src, s2_src, s2_side, i)
                sends.append(remote(s2_src.at[i], s2_in.at[s], s2_send.at[i, 0],
                                    s2_recv.at[s, 0], p2))
                sends.append(remote(s2_side.at[i], s2_in_side.at[s], s2_send.at[i, 1],
                                    s2_recv.at[s, 1], p2))
            else:
                to_keep(src, jax.lax.rem(k, 2))

        # Stage 2: p2's merges of the two kept blocks; p3's block goes on.
        for idx, k in enumerate((p3own, own)):
            s = jax.lax.rem(k, 2)
            wait(s2_in.at[s], s2_recv.at[s, 0])
            wait(s2_in_side.at[s], s2_recv.at[s, 1])
            src = (kept(s), wired(s2_in, s2_in_side, s))
            if idx == 0:
                to_wire(src, s3_src, s3_side, 0)
                sends.append(remote(s3_src.at[0], s3_in.at[0], s3_send.at[0],
                                    s3_recv.at[0], p3))
                sends.append(remote(s3_side.at[0], s3_in_side.at[0], s3_send.at[1],
                                    s3_recv.at[1], p3))
            else:
                to_keep(src, s)

        # Stage 3: the owner's last merge, unrotated, token-major.
        wait(s3_in.at[0], s3_recv.at[0])
        wait(s3_in_side.at[0], s3_recv.at[1])
        hadamard = had_ref[...]

        def emit_out(h, o, lse):
            o = jnp.dot(o.astype(BF16), hadamard, preferred_element_type=F32)
            y_ref[:, h * D:(h + 1) * D] = (o * (1.0 / D)).astype(BF16)

        merge(kept(jax.lax.rem(own, 2)), wired(s3_in, s3_in_side, 0), emit_out)
        for c in sends:
            c.wait_send()

    block = (local, T, D)
    side = (2, local, tp)
    scratch = [
        pltpu.VMEM((4, *block), BF16), pltpu.VMEM((4, local, T), F32),  # own
        pltpu.VMEM((4, *block), BF16), pltpu.VMEM((4, local, T), F32),  # sibling's
        pltpu.VMEM((2, *block), F32), pltpu.VMEM((2, tp, _LANES), F32),  # kept
        pltpu.VMEM((2, *block), wdt), pltpu.VMEM((2, *side), F32),  # s2 out
        pltpu.VMEM((2, *block), wdt), pltpu.VMEM((2, *side), F32),  # s2 in
        pltpu.VMEM((1, *block), wdt), pltpu.VMEM((1, *side), F32),  # s3 out
        pltpu.VMEM((1, *block), wdt), pltpu.VMEM((1, *side), F32),  # s3 in
        pltpu.VMEM((tp, _LANES), F32),  # cols_ref
        pltpu.VMEM((_LANES, tp), F32),  # rows_ref
        pltpu.VMEM((local, tp), F32),  # pad_ref
        pltpu.SemaphoreType.DMA((4, 2)),  # load
        pltpu.SemaphoreType.DMA((4, 2)),  # s1_send
        pltpu.SemaphoreType.DMA((4, 2)),  # s1_recv
        pltpu.SemaphoreType.DMA((2, 2)),  # s2_send
        pltpu.SemaphoreType.DMA((2, 2)),  # s2_recv
        pltpu.SemaphoreType.DMA((2,)),  # s3_send
        pltpu.SemaphoreType.DMA((2,)),  # s3_recv
    ]
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((T, local * D), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[any_spec, any_spec, vmem],
            out_specs=vmem,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=vmem_bytes(num_heads, T, D, wire) + (4 << 20),
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"minimax_m3_msa_dcp_merge_rh_{wire}",
    )


def merge(out: jax.Array, lse: jax.Array, rank: jax.Array, table: np.ndarray, axis: str,
          *, wire: str, interpret: bool = False) -> jax.Array:
    """Inside a ``shard_map`` over the DCP axis `axis` (mesh order
    `layout_table` ``table``; ``rank``: this rank's index on it): this
    rank's heads of the LSE merge of every rank's head-major partials ``out
    [H, T, D]`` bf16 (rotated values; zero, or anything, where ``lse [H, T]``
    is -inf), unrotated, ``[T, H / 8, D]`` bf16. Needs `supported`."""
    num_heads, num_tokens, head_dim = out.shape
    if not supported(num_heads, num_tokens, head_dim, DCP, wire):
        raise ValueError(f"msa_dcp_merge_rh: unsupported {out.shape} wire {wire}")
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4

    hadamard = jnp.asarray(msa_fp4.hadamard(head_dim).T, BF16)
    y = _call(num_heads, num_tokens, head_dim, wire, axis, interpret)(
        jnp.asarray(rank, jnp.int32).reshape(1), jnp.asarray(table, jnp.int32),
        out.astype(BF16), lse.astype(F32), hadamard)
    return y.reshape(num_tokens, num_heads // DCP, head_dim)
