# SPDX-License-Identifier: Apache-2.0
"""Row-shard reduce-scatter / all-gather of an 8-core tensor-parallel group on four chips (q38 HC1F CP1.1a).

NEW and UNWIRED: microbench and CPU checks only; nothing in the served path calls it.

H8's two-level schedule (``tp8_hier_all_reduce.py``) with ROW blocks instead of column shards. HC-1 needs each member to
finish whole rows (the HC RMS norm and the hdn contraction run over the full width of a row), where H8 finishes column
shards of every row. The per-element arithmetic is H8's, so ``full`` and ``ag(rs(x))`` are meant to be bitwise
``tp8_hier_all_reduce.reference`` (inferred from the construction; the CPU interpreter check and a device check turn it
into a measurement).

Members and rows. ``pairs[c] = (i0, i1)`` gives the mesh indices of chip ``c``'s core 0 and core 1 (as in H8). The
mesh member with index ``r`` owns rows ``[start_r, start_r + len_r)`` of ``rows_table`` (rows in mesh-index order,
ruling (b)). Member ``(c, k) = pairs[c][k]`` therefore owns block ``B(c, k) = rows_table[pairs[c][k]]``; "half k" is the
four blocks owned by the chips' core-k members.

1. die-to-die: my partial of the four half ``1 - k`` blocks goes to my other core; I pair-sum my half-``k`` blocks:
   ``bf16(f32(mine) + f32(other core's))`` (f32 add commutes, so both cores of a chip form the same ``p_c``).
2. ICI: the pair sum of block ``B(cc, k)`` goes to member ``pairs[cc][k]`` (``cc != c``); my block is
   ``bf16(((p0 + p1) + p2) + p3)``, the four chips' pair sums accumulated in f32 in chip order 0..3, one rounding.
3. all-gather (forwarding, H8's ``ag="fwd"``): my block goes to the three other chips' core ``k`` and to my other core;
   each half-``k`` block I receive is forwarded to my other core; the half ``1 - k`` blocks come from my other core.

Parts. ``"rs"``: ``x`` [R, H] -> [r_pad, H], this member's rows of the sum in rows ``[0, len)``, rows ``[len, r_pad)``
zero (``r_pad`` = the largest block). ``"ag"``: an ``"rs"`` output [r_pad, H] (rows ``[0, len)`` read) -> [R, H] on
every member. ``"full"``: [R, H] -> [R, H], steps 1-3 in one call.

Layouts of the halves (q38 HC1F CP1.1b). ``layout="packed"`` (default) is the one above. ``layout="inplace"`` is H8's
halves' layout (the one a bench can chain): the input [R, H] is aliased to the output. ``"rs"`` replaces this member's
rows ``[start, start + len)`` with the finished sum and leaves every other row holding its partial (its own rows are read
only by its own block load, waited before the sum exists, so the store is safe); ``"ag"`` sends this member's rows of
the aliased input and fills every other member's rows, with no local copy. ``ag(rs(x))`` is ``full(x)`` in both layouts.

Rows table (``make_rows_table``, the one helper the MoE row exit is to share). Measured (CP1.0, q38-cpu-hc1f-cp10
j-70af8973): a bf16 [R, H] row-slab DMA lowers only if its row offset AND row count are multiples of 8. Default: 8-row
units, uneven by at most one unit, extra units to the first members: R = 112 -> 16 x 6, 8 x 2; 192 -> 24 x 8; 288 ->
40 x 4, 32 x 4 (exact bytes, no padding). Fallback (a): ``unit=16`` (whole 16-row tiles; at 112 one member owns 0 rows).
``check_rows_table`` refuses offsets or counts that are not multiples of ``ROW_ALIGN`` (8).

VMEM staging: one leading index per block (``[4, rp16, H]``, ``rp16`` = r_pad rounded up to 16 rows), every block at
row 0 of its own index, so every DMA and vector access starts at a row offset of 0 and spans a multiple of 8 rows.

Barrier: one round with the members this member writes to (its other core and the three other chips' core ``k``), as
H8. The one-round argument (H8 docstring) needs every barrier peer to receive data from this member after its wait.
That holds for every part when every member owns rows. With a zero-row member (fallback (a) at 112) it holds for
``"full"`` only: in ``"rs"`` / ``"ag"`` some peers of the zero-row member exchange nothing with it, so back-to-back
``"rs"`` / ``"ag"`` calls with such a table are outside the argument (single calls are not affected).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import tp8_hier_all_reduce as h8

_MESH = pl.DeviceIdType.MESH
_LANES = 128
N_CHIPS, N_CORES, N_MEMBERS = h8.N_CHIPS, h8.N_CORES, h8.N_MEMBERS
DEFAULT_PAIRS = h8.DEFAULT_PAIRS
WIRES = h8.WIRES
PARTS = ("full", "rs", "ag")
LAYOUTS = ("packed", "inplace")
# Barrier semaphore of this kernel (main's ruling: the fused HC-1 kernel uses 8; H8 7, fused MoE 0).
COLLECTIVE_ID = 8
MAX_ROWS_LIMIT = h8.MAX_ROWS_LIMIT
ROW_UNIT = 8  # default ownership unit (rows)
TILE_ROWS = 16  # fallback (a) unit
# Alignment the table check enforces (measured CP1.0 rule). Module level so a test can lift it to show that Mosaic itself
# refuses a misaligned table.
ROW_ALIGN = 8
# Kernel refs in pallas_call order (input, output, then scratch).
_REF_NAMES = ("x_hbm", "o_hbm", "xv", "r1", "ps", "r2", "fin", "ld", "s1s", "s1r",
              "s2s", "s2r", "s3s", "agr", "fws", "fwr", "st")
# Trace-time schedule record for the CPU protocol check (same events as H8's): when a list, tracing the kernel appends
# (member, event, ...) for every barrier signal / wait and every remote-copy start / wait. None records nothing.
_SCHEDULE_TRACE: list | None = None


def make_rows_table(rows: int, unit: int = ROW_UNIT) -> tuple[tuple[int, int], ...]:
    """``table[r] = (start, len)``: the rows mesh member ``r`` owns. ``rows / unit`` units, split over the 8 members
    as evenly as possible (uneven by at most one unit), extra units to the first members, rows in mesh-index order."""
    if unit <= 0 or rows <= 0 or rows % unit:
        raise ValueError(f"rows {rows} is not a whole number of {unit}-row units")
    base, extra = divmod(rows // unit, N_MEMBERS)
    table, start = [], 0
    for r in range(N_MEMBERS):
        n = (base + int(r < extra)) * unit
        table.append((start, n))
        start += n
    return tuple(table)


def check_rows_table(table, rows: int) -> tuple[tuple[int, int], ...]:
    """Validate a rows table for ``rows`` rows: 8 ``(start, len)`` entries, contiguous in mesh-index order from row 0,
    covering exactly ``rows``; every start and length a multiple of ``ROW_ALIGN``; at least one member owns rows."""
    table = tuple((int(s), int(n)) for s, n in table)
    if len(table) != N_MEMBERS:
        raise ValueError(f"rows table needs {N_MEMBERS} entries: {table}")
    start = 0
    for r, (s, n) in enumerate(table):
        if s != start or n < 0:
            raise ValueError(f"rows table entry {r} {(s, n)} is not contiguous in mesh order (expected start {start})")
        if s % ROW_ALIGN or n % ROW_ALIGN:
            raise ValueError(f"rows table entry {r} {(s, n)}: start and length must be multiples of {ROW_ALIGN}")
        start += n
    if start != rows:
        raise ValueError(f"rows table covers {start} rows, not {rows}")
    if max(n for _, n in table) == 0:
        raise ValueError("rows table: no member owns rows")
    return table


def r_pad(table) -> int:
    """Rows of an ``"rs"`` output: the largest block."""
    return max(int(n) for _, n in table)


def supports(rows: int, hidden: int, dtype, table) -> bool:
    """bf16, 0 < rows <= MAX_ROWS_LIMIT, whole lane tiles, a valid rows table."""
    if jnp.dtype(dtype) != jnp.bfloat16 or not (0 < rows <= MAX_ROWS_LIMIT) or hidden <= 0 or hidden % _LANES:
        return False
    try:
        check_rows_table(table, rows)
    except ValueError:
        return False
    return True


def reference(x, pairs=DEFAULT_PAIRS, wire: str = "bf16", ftz: bool = True) -> np.ndarray:
    """The declared per-element order (H8's, unchanged): [R, H] float32 holding bf16 values."""
    return h8.reference(x, pairs, wire, ftz)


def rs_reference(x, table, pairs=DEFAULT_PAIRS, wire: str = "bf16", ftz: bool = True) -> np.ndarray:
    """What ``"rs"`` returns on each member: [8, r_pad, H], member ``r``'s rows of ``reference`` in rows
    ``[0, len_r)``, zero below."""
    full = reference(x, pairs, wire, ftz)
    rp = r_pad(table)
    out = np.zeros((N_MEMBERS, rp, full.shape[1]), np.float32)
    for r, (s, n) in enumerate(table):
        out[r, :n] = full[s:s + n]
    return out


def kernel_name(part: str, wire: str, layout: str = "packed") -> str:
    ip = "_ip" if layout == "inplace" and part != "full" else ""
    return f"tp8_row_ag{ip}" if part == "ag" else f"tp8_row_{part}{ip}_{wire}"


def tp8_row_rs_ag_local(
    x: jax.Array,
    *,
    axis: str,
    pairs=DEFAULT_PAIRS,
    rows_table,
    part: str = "full",
    wire: str = "bf16",
    collective_id: int = COLLECTIVE_ID,
    interpret=False,
    layout: str = "packed",
):
    """Row-shard RS / AG / both of this member's ``x`` over mesh axis ``axis`` (size 8, chips ``pairs``); call inside
    shard_map. ``x``: [R, H] bf16 for ``"full"`` / ``"rs"``; the ``"rs"`` output [r_pad, H] for ``"ag"``.
    ``rows_table``: 8 ``(start, len)`` in mesh-index order (``make_rows_table``). ``wire``: the pair sums' VMEM and
    cross-chip dtype (``"f32"``: ``reference(..., wire="f32")``; ``"ag"`` has no pair sums). ``interpret`` (True or a
    ``pltpu.InterpretParams``): the Pallas TPU interpreter (CPU). ``layout`` (``"rs"`` / ``"ag"``): ``"packed"`` or
    ``"inplace"`` (input aliased to the output, [R, H] in and out; see the module docstring)."""
    pairs = h8.check_pairs(pairs)
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}: {part!r}")
    if wire not in WIRES:
        raise ValueError(f"wire must be one of {WIRES}: {wire!r}")
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}: {layout!r}")
    inplace = layout == "inplace" and part != "full"
    rows = sum(int(n) for _, n in rows_table)
    table = check_rows_table(rows_table, rows)
    rp = r_pad(table)
    in_rows, hidden = x.shape
    if in_rows != (rp if part == "ag" and not inplace else rows) or not supports(rows, hidden, x.dtype, table):
        raise ValueError(f"unsupported input {x.shape} {x.dtype} for part {part!r}, {rows} rows (r_pad {rp})")
    rp16 = -(-rp // 16) * 16  # VMEM staging rows: whole bf16 tiles
    f32, bf16 = jnp.float32, jnp.bfloat16
    wdt = bf16 if wire == "bf16" else f32  # pair sums: VMEM and cross-chip wire

    def blk(c, k):
        return table[pairs[c][k]]

    def role(c, k, refs):
        r = dict(zip(_REF_NAMES, refs))
        x_hbm, o_hbm, xv, r1, ps, r2, fin = (r[n] for n in _REF_NAMES[:7])
        me = pairs[c][k]
        o = pairs[c][1 - k]
        others = [(c + j) % N_CHIPS for j in range(1, N_CHIPS)]
        trace = _SCHEDULE_TRACE

        def dev(i):
            return {axis: i}

        class _Remote:
            """A remote copy whose semaphores are named (name, slot); every start and wait is recorded in
            ``_SCHEDULE_TRACE`` when it is set (H8's class)."""

            def __init__(self, src, dst, send, recv, peer):
                self.d = pltpu.make_async_remote_copy(
                    src, dst, r[send[0]].at[send[1]], r[recv[0]].at[recv[1]],
                    device_id=dev(peer), device_id_type=_MESH,
                )
                self.send, self.recv, self.peer = send, recv, peer
                self.nbytes = math.prod(dst.shape) * jnp.dtype(dst.dtype).itemsize

            def _log(self, *event):
                if trace is not None:
                    trace.append((me,) + event)

            def start(self):
                self._log("start", self.peer, self.send, self.recv, self.nbytes)
                self.d.start()
                return self

            def wait_recv(self):
                self._log("wait_recv", self.recv, self.nbytes)
                self.d.wait_recv()

            def wait_send(self):
                self._log("wait_send", self.send, self.nbytes)
                self.d.wait_send()

        sm, nm = blk(c, k)  # my rows
        if part == "rs" and not inplace and nm < rp:
            fin[...] = jnp.zeros(fin.shape, bf16)  # the pad rows of my "rs" output
        # My partial of the half-k blocks, one load per block (block B(cc, k) at row 0 of xv[cc]).
        loads = {}
        if part != "ag":
            for cc in others + [c]:
                s, n = blk(cc, k)
                if n:
                    cp = pltpu.make_async_copy(x_hbm.at[pl.ds(s, n)], xv.at[cc, pl.ds(0, n)], r["ld"].at[cc])
                    cp.start()
                    loads[cc] = cp

        peers = [o] + [pairs[cc][k] for cc in others]
        barrier = pltpu.get_barrier_semaphore()

        def barrier_signal(p):
            if trace is not None:
                trace.append((me, "signal", p))
            pl.semaphore_signal(barrier, 1, device_id=dev(p), device_id_type=_MESH)

        def barrier_wait(n):
            if trace is not None:
                trace.append((me, "barrier_wait", n))
            pl.semaphore_wait(barrier, n)

        for p in peers:
            barrier_signal(p)
        barrier_wait(len(peers))

        sends = []
        store = None
        if part != "ag":
            # 1. My partial of the half 1-k blocks goes to my other core, one block per copy.
            for cc in others + [c]:
                s, n = blk(cc, 1 - k)
                if n:
                    sends.append(_Remote(x_hbm.at[pl.ds(s, n)], r1.at[cc, pl.ds(0, n)],
                                         ("s1s", 0), ("s1r", cc), o).start())

            def pair_sum(cc):
                s, n = blk(cc, k)
                loads[cc].wait()
                _Remote(x_hbm.at[pl.ds(s, n)], r1.at[cc, pl.ds(0, n)], ("s1s", 0), ("s1r", cc), o).wait_recv()
                ps[cc, pl.ds(0, n)] = (
                    xv[cc, pl.ds(0, n)].astype(f32) + r1[cc, pl.ds(0, n)].astype(f32)
                ).astype(wdt)

            # 2. The pair sum of each other chip's core-k block goes to that member.
            for cc in others:
                s, n = blk(cc, k)
                if n:
                    pair_sum(cc)
                    sends.append(_Remote(ps.at[cc, pl.ds(0, n)], r2.at[c, pl.ds(0, n)],
                                         ("s2s", 0), ("s2r", c), pairs[cc][k]).start())
            if nm:
                pair_sum(c)
                # My block: the four chips' pair sums in chip order, f32, one rounding.
                for cc in others:
                    _Remote(ps.at[c, pl.ds(0, nm)], r2.at[cc, pl.ds(0, nm)], ("s2s", 0),
                            ("s2r", cc), pairs[cc][k]).wait_recv()
                acc = None
                for cc in range(N_CHIPS):  # chip order 0..3: the declared summation order
                    t = ps[c, pl.ds(0, nm)] if cc == c else r2[cc, pl.ds(0, nm)]
                    acc = t.astype(f32) if acc is None else acc + t.astype(f32)
                fin[pl.ds(0, nm)] = acc.astype(bf16)
            if part == "rs":
                if not inplace:
                    store = pltpu.make_async_copy(fin.at[pl.ds(0, rp)], o_hbm, r["st"].at[0])
                elif nm:  # my rows of the aliased input (last read by loads[c], waited in pair_sum(c))
                    store = pltpu.make_async_copy(fin.at[pl.ds(0, nm)], o_hbm.at[pl.ds(sm, nm)], r["st"].at[0])
                if store is not None:
                    store.start()
                for d in sends:
                    d.wait_send()
                if store is not None:
                    store.wait()
                return

        # 3. All-gather of the blocks ("full": my block from fin; "ag": rows [0, nm) of the packed input, or my rows of the
        # aliased in-place input, which are already in place: no local copy).
        if nm:
            dst_own = o_hbm.at[pl.ds(sm, nm)]  # my rows of every member's output
            if part == "full":
                own = fin.at[pl.ds(0, nm)]
            else:
                own = dst_own if inplace else x_hbm.at[pl.ds(0, nm)]
            if not inplace:
                store = pltpu.make_async_copy(own, dst_own, r["st"].at[0])
                store.start()
            for p, rsem in [(pairs[cc][k], ("agr", c)) for cc in others] + [(o, ("fwr", 0))]:
                sends.append(_Remote(own, dst_own, ("s3s", 0), rsem, p).start())
        # Each other chip's core-k block is forwarded to my other core as it lands.
        for cc in others:
            s, n = blk(cc, k)
            if n:
                _Remote(o_hbm.at[pl.ds(s, n)], o_hbm.at[pl.ds(s, n)], ("s3s", 0), ("agr", cc),
                        pairs[cc][k]).wait_recv()
                sends.append(_Remote(o_hbm.at[pl.ds(s, n)], o_hbm.at[pl.ds(s, n)], ("fws", 0), ("fwr", 0), o).start())
        # The half 1-k blocks, all from my other core (its own block and its three forwards).
        for cc in range(N_CHIPS):
            s, n = blk(cc, 1 - k)
            if n:
                _Remote(o_hbm.at[pl.ds(s, n)], o_hbm.at[pl.ds(s, n)], ("fws", 0), ("fwr", 0), o).wait_recv()
        for d in sends:
            d.wait_send()
        if store is not None:
            store.wait()

    def kernel(*refs):
        me = lax.axis_index(axis)
        for c in range(N_CHIPS):
            for k in range(N_CORES):

                @pl.when(me == pairs[c][k])
                def _(c=c, k=k):
                    role(c, k, refs)

    space = pl.ANY if interpret else pltpu.MemorySpace.HBM
    if isinstance(interpret, pltpu.InterpretParams):
        extra = {"interpret": interpret}
    else:
        extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    out_rows = rp if part == "rs" and not inplace else rows
    if inplace:
        extra["input_output_aliases"] = {0: 0}  # the in-place halves update the input
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((out_rows, hidden), x.dtype),
        in_specs=[pl.BlockSpec(memory_space=space)],
        out_specs=pl.BlockSpec(memory_space=space),
        scratch_shapes=[
            pltpu.VMEM((N_CHIPS, rp16, hidden), bf16),  # xv: my partial of the half-k blocks, by owner chip
            pltpu.VMEM((N_CHIPS, rp16, hidden), bf16),  # r1: the other core's partial of them
            pltpu.VMEM((N_CHIPS, rp16, hidden), wdt),  # ps: my chip's pair sums of them
            pltpu.VMEM((N_CHIPS, rp16, hidden), wdt),  # r2: the pair sums of my block, by sending chip
            pltpu.VMEM((rp16, hidden), bf16),  # fin: my finished block
            pltpu.SemaphoreType.DMA((N_CHIPS,)),  # ld: loads of xv, by block
            pltpu.SemaphoreType.DMA((1,)),  # s1s
            pltpu.SemaphoreType.DMA((N_CHIPS,)),  # s1r: by block
            pltpu.SemaphoreType.DMA((1,)),  # s2s
            pltpu.SemaphoreType.DMA((N_CHIPS,)),  # s2r: by sending chip
            pltpu.SemaphoreType.DMA((1,)),  # s3s
            pltpu.SemaphoreType.DMA((N_CHIPS,)),  # agr: same-core blocks, by owner chip
            pltpu.SemaphoreType.DMA((1,)),  # fws
            pltpu.SemaphoreType.DMA((1,)),  # fwr: blocks from the other core
            pltpu.SemaphoreType.DMA((1,)),  # st
        ],
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        name=kernel_name(part, wire, layout),
        **extra,
    )(x)


def tp8_row_rs_ag(
    x: jax.Array,
    *,
    mesh: jax.sharding.Mesh,
    axis: str,
    pairs=DEFAULT_PAIRS,
    rows_table,
    part: str = "full",
    wire: str = "bf16",
    collective_id: int = COLLECTIVE_ID,
    interpret=False,
    layout: str = "packed",
) -> jax.Array:
    """Global view: ``x`` [8, rows_in, H] stacks every member's input along ``axis``; returns [8, rows_out, H]. No
    fallback: a shape the kernel does not take raises."""
    spec = jax.sharding.PartitionSpec(axis)

    def body(a):
        return tp8_row_rs_ag_local(a[0], axis=axis, pairs=pairs, rows_table=rows_table, part=part, wire=wire,
                                   collective_id=collective_id, interpret=interpret, layout=layout)[None]

    return jax.shard_map(body, mesh=mesh, in_specs=(spec,), out_specs=spec, check_vma=False)(x)
