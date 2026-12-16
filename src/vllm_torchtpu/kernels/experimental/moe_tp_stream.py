"""TP-sliced streamed decode MoE expert MLP (prototype, tponly G1).

Layout: every rank holds a 1/tp slice of the intermediate dim of EVERY expert: w13 [E, K1, 2F/tp] (gate slice | up
slice), w2 [E, F/tp, N]. A decode step's routed rows (expert-sorted, as gmm_decode_stream takes them) are computed
against this rank's slices; the output is the rank's partial sum (the layer's all-reduce stays), the same contract as
moe_tp_dense_fp4, but row-sparse: each hit expert computes only its own routed rows.

Kernel = gmm_decode_stream's weight stream generalized to w13 width N1 = 2F/tp != w2 width N2 = N: every hit expert's
w13 slice streams as K1 / chunk1 k-slices [chunk1, N1] and then its w2 slice as F/tp / chunk2 k-slices [chunk2, N2]
through one ring of `slots` positions (two VMEM slot buffers, one per side, same position index), slots - 1 chunks
ahead, across experts with no restart. Pick chunk1 * N1 == chunk2 * N2 so every chunk moves the same bytes.

Numerics equal gmm_decode_stream (and so gmm_v2's fp8 rhs feed): per output column, f32 sums over 128-deep quant
blocks of bf16 lhs x fp8(fp4) rhs times the f32 block scale (bf16 dequantize-before-matmul above the fp8 buckets), the
same activation and bf16 roundings of h and out. Entries / row buckets / 16-row output slabs as gmm_decode_stream.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import tight_vmem
from vllm_torchtpu.kernels.megablox import gmm_v2 as _gmm
from vllm_torchtpu.kernels.megablox.gmm_decode_stream import plan

_QB = 128
_NCOL = 256
_SUB = 16
_ACT_COLS = 512
_VMEM_MARGIN = 2 << 20
_PAIR_LEAD = 4  # v3 pair: entry j+2's first w13 groups ahead of entry j+1's w2 tiles (cover act(j+1))
_M8 = 8  # m8 window rows (one f32 sublane tile)


def _win(blk, r0):
    """m8: rows r0..r0+8 of a 16-row f32 dot result (a whole f32 sublane tile); r0 None: unchanged."""
    return blk if r0 is None else blk[r0:r0 + _M8]


def _unwin(v, r0):
    """m8: the window's 8 rows back at rows r0..r0+8 of 16 (zeros elsewhere: rows outside the entry, which the output
    masks and no later dot reads into kept rows); r0 None: unchanged."""
    if r0 is None:
        return v
    z = jnp.zeros_like(v)
    return jnp.concatenate([v, z] if r0 == 0 else [z, v], axis=0)


def _stream(gs_ref, go_ref, lhs_hbm, w1_hbm, s1_hbm, w2_hbm, s2_hbm, out_hbm,
            x_ref, h_ref, a1_ref, a2_ref, o_ref, cs_ref, w1_ref, s1_ref, w2_ref, s2_ref,
            ent_ref, cnt_ref, wsem, xsem, osem, *,
            num_groups, chunk1, chunk2, slots, buckets, bf16_from, fuse_act, ablate="", wide=False, opts=""):
    x1 = wide and "x1" in opts  # one lhs DMA per entry ([rows, K1]); wide only
    # wide: w1 [G, N1, K1] = the K1 rows in K1 / N1 groups of N1 rows laid side by side (w1w[q, i*N1 + n] =
    # w1[i*N1 + q, n]), so its DMA rows are K1 wide like the EP weights; one w1 chunk per expert (chunk1 = N1 for x).
    if wide:
        n1, k1 = w1_hbm.shape[1], w1_hbm.shape[2]
        chunk1 = n1
    else:
        k1, n1 = w1_hbm.shape[1], w1_hbm.shape[2]
    f, n2 = w2_hbm.shape[1], w2_hbm.shape[2]
    mcap = buckets[-1]
    nx = k1 // chunk1  # x k-slices
    c1 = 1 if wide else nx
    ce = c1 + f // chunk2
    qb = (n1 if wide else k1) // s1_hbm.shape[1]
    kb1, kb2 = chunk1 // qb, chunk2 // qb
    act_cols = math.gcd(chunk2, _ACT_COLS)
    fh = n1 // 2  # gate | up halves of the slice
    assert fh == f, (n1, f)

    group_offset = go_ref[0]
    cnt_ref[0] = 0
    cnt_ref[1] = 0
    cnt_ref[2] = 0

    def scan(lg, m_off):
        g = lg - group_offset
        size = gs_ref[lg]

        @pl.when(jnp.logical_and(size > 0, g >= 0))
        def _():
            lo = m_off % _SUB
            first = jnp.minimum(mcap - lo, size)
            pieces = 1 + pl.cdiv(size - first, mcap)

            def piece(p, cur):
                rows = jnp.minimum(mcap - cur % _SUB, m_off + size - cur)
                k = cnt_ref[0]
                ent_ref[0, k] = g
                ent_ref[1, k] = cur
                ent_ref[2, k] = rows
                cnt_ref[0] = k + 1
                return cur + rows

            lax.fori_loop(0, pieces, piece, m_off)

        return m_off + size

    lax.fori_loop(0, group_offset + num_groups, scan, jnp.int32(0))
    num_ent = cnt_ref[0]
    num_chunks = num_ent * ce

    def ent(j):
        m_off = ent_ref[1, j]
        rows = ent_ref[2, j]
        a = pl.multiple_of(m_off - m_off % _SUB, _SUB)
        return ent_ref[0, j], m_off, rows, a

    def x_copies(j):
        if "x" in ablate.split("+"):
            return []
        _, m_off, rows, a = ent(j)
        lr = pl.multiple_of(pl.cdiv(m_off - a + rows, _SUB) * _SUB, _SUB)
        slot = j % 2
        if x1:
            return [pltpu.make_async_copy(lhs_hbm.at[pl.ds(a, lr)], x_ref.at[slot, pl.ds(0, lr)], xsem.at[slot])]
        return [pltpu.make_async_copy(lhs_hbm.at[pl.ds(a, lr), pl.ds(i * chunk1, chunk1)],
                                      x_ref.at[slot, i, pl.ds(0, lr)], xsem.at[slot]) for i in range(nx)]

    def copies(t, w1_side):
        slot = t % slots
        c = t % ce
        e = ent_ref[0, t // ce]
        if w1_side and wide:
            return (pltpu.make_async_copy(w1_hbm.at[e], w1_ref.at[slot], wsem.at[slot, 0]),
                    pltpu.make_async_copy(s1_hbm.at[e, :, 0], s1_ref.at[slot], wsem.at[slot, 1]))
        if w1_side:
            r = jnp.where(c < c1, c, 0)
            return (pltpu.make_async_copy(w1_hbm.at[e, pl.ds(pl.multiple_of(r * chunk1, chunk1), chunk1)],
                                          w1_ref.at[slot], wsem.at[slot, 0]),
                    pltpu.make_async_copy(s1_hbm.at[e, pl.ds(r * kb1, kb1), 0], s1_ref.at[slot], wsem.at[slot, 1]))
        r = jnp.where(c < c1, 0, c - c1)
        return (pltpu.make_async_copy(w2_hbm.at[e, pl.ds(pl.multiple_of(r * chunk2, chunk2), chunk2)],
                                      w2_ref.at[slot], wsem.at[slot, 0]),
                pltpu.make_async_copy(s2_hbm.at[e, pl.ds(r * kb2, kb2), 0], s2_ref.at[slot], wsem.at[slot, 1]))

    def start_chunk(t):
        is_w1 = t % ce < c1

        @pl.when(is_w1)
        def _():
            for cp in copies(t, True):
                cp.start()

        @pl.when(jnp.logical_not(is_w1))
        def _():
            for cp in copies(t, False):
                cp.start()

    def wait_chunk(t):
        is_w1 = t % ce < c1

        @pl.when(is_w1)
        def _():
            for cp in copies(t, True):
                cp.wait()

        @pl.when(jnp.logical_not(is_w1))
        def _():
            for cp in copies(t, False):
                cp.wait()

    def out_copy(slot, a, size):
        return pltpu.make_async_copy(o_ref.at[slot, pl.ds(0, size)], out_hbm.at[pl.ds(a, size)], osem.at[slot])

    def wait_out(slot):
        size = pl.multiple_of(cnt_ref[1 + slot], _SUB)

        @pl.when(size > 0)
        def _():
            out_copy(slot, 0, size).wait()
            cnt_ref[1 + slot] = 0

    def matmuls(x, w_slot, s_slot, acc_ref, n, kbc, mb, bf16):
        if "mm" in ablate.split("+") or ("w2mm" in ablate and acc_ref is a2_ref) or ("w1mm" in ablate and acc_ref is a1_ref):
            return
        ncol = _NCOL
        for o in opts.split("+"):
            if o.startswith("w2n") and acc_ref is a2_ref:
                ncol = int(o[3:])
            if o.startswith("w1n") and acc_ref is a1_ref:
                ncol = int(o[3:])
        for c0 in range(0, n, ncol):
            _NCOL_ = ncol
            acc = acc_ref[0:mb, c0:c0 + ncol]
            if bf16:
                w = w_slot[:, pl.ds(c0, ncol)].astype(x.dtype)
                sc = s_slot[:, pl.ds(c0, ncol)].astype(x.dtype)
                w = (w.reshape(kbc, qb, ncol) * sc[:, None, :]).reshape(kbc * qb, ncol)
                acc = acc + jnp.matmul(x, w, preferred_element_type=jnp.float32)
            else:
                for kb in range(kbc):
                    w = w_slot[pl.ds(kb * qb, qb), pl.ds(c0, ncol)]
                    blk = jnp.matmul(x[:, kb * qb:(kb + 1) * qb], w.astype(jnp.float8_e4m3fn),
                                     preferred_element_type=jnp.float32)
                    acc = acc + blk * s_slot[kb:kb + 1, pl.ds(c0, ncol)]
            acc_ref[0:mb, c0:c0 + ncol] = acc

    def matmuls_wide(xs, w_slot, s_slot, mb, bf16):
        # k-block order i * (N1/128) + b ascending = k order: the same f32 sum order as the narrow layout
        if "mm" in ablate.split("+") or "w1mm" in ablate:
            return
        if "wn" in opts and not bf16:
            # one dot per (k-group, quant block) over the whole N1 width (fewer, wider matmuls; per column the
            # same block products and order: bitwise)
            acc = a1_ref[0:mb, :]
            for i in range(nx):
                x = x_ref[xs, 0:mb, i * n1:(i + 1) * n1] if x1 else x_ref[xs, i, 0:mb, :]
                for b in range(kb1):
                    w = w_slot[pl.ds(b * qb, qb), pl.ds(i * n1, n1)]
                    blk = jnp.matmul(x[:, b * qb:(b + 1) * qb], w.astype(jnp.float8_e4m3fn),
                                     preferred_element_type=jnp.float32)
                    acc = acc + blk * s_slot[b:b + 1, pl.ds(i * n1, n1)]
            a1_ref[0:mb, :] = acc
            return
        if "il" in opts and not bf16:
            # c0 innermost: the N1 / 256 column tiles' accumulators live together, so consecutive dots are
            # independent (per column the k-block order is unchanged: bitwise). "acc2": two partial sums per
            # column tile (even / odd k-blocks), added at the end (f32 order changes).
            nc = n1 // _NCOL
            npart = 2 if "acc2" in opts else 1
            accs = [[a1_ref[0:mb, c * _NCOL:(c + 1) * _NCOL] if p == 0 else jnp.zeros((mb, _NCOL), jnp.float32)
                     for c in range(nc)] for p in range(npart)]
            kblk = 0
            for i in range(nx):
                x = x_ref[xs, 0:mb, i * n1:(i + 1) * n1] if x1 else x_ref[xs, i, 0:mb, :]
                for b in range(kb1):
                    xb = x[:, b * qb:(b + 1) * qb]
                    p = kblk % npart
                    for c in range(nc):
                        col = i * n1 + c * _NCOL
                        w = w_slot[pl.ds(b * qb, qb), pl.ds(col, _NCOL)]
                        blk = jnp.matmul(xb, w.astype(jnp.float8_e4m3fn), preferred_element_type=jnp.float32)
                        accs[p][c] = accs[p][c] + blk * s_slot[b:b + 1, pl.ds(col, _NCOL)]
                    kblk += 1
            for c in range(nc):
                v = accs[0][c]
                for p in range(1, npart):
                    v = v + accs[p][c]
                a1_ref[0:mb, c * _NCOL:(c + 1) * _NCOL] = v
            return
        order = [(i, c0) for i in range(nx) for c0 in range(0, n1, _NCOL)] if "io" in opts else \
            [(i, c0) for c0 in range(0, n1, _NCOL) for i in range(nx)]
        acc, cur = None, None
        for i, c0 in order:
            if cur != c0:
                if acc is not None:
                    a1_ref[0:mb, cur:cur + _NCOL] = acc
                acc, cur = a1_ref[0:mb, c0:c0 + _NCOL], c0
            if True:
                x = x_ref[xs, 0:mb, i * n1:(i + 1) * n1] if x1 else x_ref[xs, i, 0:mb, :]
                col = i * n1 + c0
                if bf16:
                    w = w_slot[:, pl.ds(col, _NCOL)].astype(x.dtype)
                    sc = s_slot[:, pl.ds(col, _NCOL)].astype(x.dtype)
                    w = (w.reshape(kb1, qb, _NCOL) * sc[:, None, :]).reshape(n1, _NCOL)
                    acc = acc + jnp.matmul(x, w, preferred_element_type=jnp.float32)
                else:
                    for b in range(kb1):
                        w = w_slot[pl.ds(b * qb, qb), pl.ds(col, _NCOL)]
                        blk = jnp.matmul(x[:, b * qb:(b + 1) * qb], w.astype(jnp.float8_e4m3fn),
                                         preferred_element_type=jnp.float32)
                        acc = acc + blk * s_slot[b:b + 1, pl.ds(col, _NCOL)]
        a1_ref[0:mb, cur:cur + _NCOL] = acc

    def compute(t, mb):
        slot = t % slots
        j = t // ce
        c = t % ce
        _, m_off, rows, a = ent(j)
        bf16 = bf16_from is not None and mb >= bf16_from

        @pl.when(c < c1)
        def _():
            @pl.when(c == 0)
            def _():
                a1_ref[0:mb, :] = jnp.zeros((mb, n1), jnp.float32)

            if wide:
                matmuls_wide(j % 2, w1_ref.at[slot], s1_ref.at[slot], mb, bf16)
            else:
                matmuls(x_ref[j % 2, c, 0:mb, :], w1_ref.at[slot], s1_ref.at[slot], a1_ref, n1, kb1, mb, bf16)

            @pl.when(c == c1 - 1)
            def _():
                for c0 in range(0, f, act_cols):
                    gate = a1_ref[0:mb, c0:c0 + act_cols]
                    up = a1_ref[0:mb, fh + c0:fh + c0 + act_cols]
                    lo = c0 % chunk2
                    h_ref[c0 // chunk2, 0:mb, lo:lo + act_cols] = _gmm.gate_up_act(gate, up, fuse_act).astype(
                        h_ref.dtype)

        @pl.when(c >= c1)
        def _():
            cc = c - c1

            @pl.when(cc == 0)
            def _():
                a2_ref[0:mb, :] = jnp.zeros((mb, n2), jnp.float32)

            matmuls(h_ref[cc, 0:mb, :], w2_ref.at[slot], s2_ref.at[slot], a2_ref, n2, kb2, mb, bf16)

            @pl.when(c == ce - 1)
            def _():
                os = j % 2
                wait_out(os)
                i = lax.broadcasted_iota(jnp.int32, (mb, _ACT_COLS), 0)
                lo = m_off - a
                hi = lo + rows
                for c0 in range(0, n2, _ACT_COLS):
                    y = a2_ref[0:mb, c0:c0 + _ACT_COLS].astype(o_ref.dtype)
                    y = jnp.where(i < hi, y, jnp.zeros_like(y))
                    carry = cs_ref[:, c0:c0 + _ACT_COLS]
                    o_ref[os, 0:_SUB, c0:c0 + _ACT_COLS] = jnp.where(i[:_SUB] < lo, carry, y[:_SUB])
                    if mb > _SUB:
                        o_ref[os, _SUB:mb, c0:c0 + _ACT_COLS] = y[_SUB:]
                end = m_off + rows
                is_last = j == num_ent - 1
                final = jnp.where(is_last, pl.cdiv(end, _SUB), end // _SUB) * _SUB
                size = pl.multiple_of(final - a, _SUB)

                @pl.when(jnp.logical_and(size > 0, "out" not in ablate))
                def _():
                    out_copy(os, a, size).start()
                    cnt_ref[1 + os] = size

                cs_ref[...] = o_ref[os, pl.ds(size, _SUB), :]

    branches = [functools.partial(lambda t, mb: compute(t, mb), mb=mb) for mb in buckets]

    @pl.when(num_chunks > 0)
    def _():
        for cp in x_copies(0):
            cp.start()
        for i in range(slots - 1):

            @pl.when(i < num_chunks)
            def _():
                start_chunk(i)

        def body(t, carry):
            nxt = t + slots - 1

            @pl.when(nxt < num_chunks)
            def _():
                start_chunk(nxt)

            j = t // ce

            @pl.when(t % ce == 0)
            def _():
                for cp in x_copies(j):
                    cp.wait()

                @pl.when(j + 1 < num_ent)
                def _():
                    for cp in x_copies(j + 1):
                        cp.start()

            wait_chunk(t)
            _, m_off, rows, a = ent(j)
            need = m_off - a + rows
            bidx = sum((need > b).astype(jnp.int32) for b in buckets[:-1])
            if len(buckets) == 1:
                branches[0](t)
            else:
                lax.switch(bidx, branches, t)
            return carry

        lax.fori_loop(0, num_chunks, body, 0)
        wait_out(0)
        wait_out(1)


def vmem_bytes(k1, f, n1, n2, chunk1, chunk2, slots, mcap, out_itemsize=2, qb=_QB) -> int:
    x = 2 * mcap * k1 * 2 + mcap * f * 2
    acc = mcap * (n1 + n2) * 4
    o = (2 * (mcap + _SUB) + _SUB) * n2 * out_itemsize
    w = slots * (chunk1 * n1 + chunk2 * n2)  # fp4: a byte per element in VMEM
    s = slots * (_gmm.align_to(chunk1 // qb, 8) * n1 + _gmm.align_to(chunk2 // qb, 8) * n2) * 4
    return x + acc + o + w + s


def tp_stream_mlp(lhs, rhs1, rhs2, group_sizes, rhs1_scale, rhs2_scale, group_offset, *, fuse_act, out_dtype=None,
                  chunk1=1024, chunk2=128, slots=4, max_group_size=None, interpret=False, ablate="", wide=False, opts=""):
    """lhs [Mp, K1] bf16 expert-sorted routed rows (Mp % 16 == 0); rhs1 [G, K1, 2Fs] fp4 (gate slice | up slice);
    rhs2 [G, Fs, N] fp4; scales [G, K1/128, 1, 2Fs] / [G, Fs/128, 1, N]. Returns this rank's partial [Mp, N]."""
    size_m, k1 = lhs.shape
    g, _, n1 = rhs1.shape
    if wide:  # rhs1 [G, N1, K1], rhs1_scale [G, N1/128, 1, K1] (to_wide)
        n1 = rhs1.shape[1]
        chunk1 = n1
        assert rhs1.shape[2] == k1 and k1 % n1 == 0, (rhs1.shape, k1)
    f, n2 = rhs2.shape[1], rhs2.shape[2]
    assert k1 % chunk1 == 0 and f % chunk2 == 0 and n1 % _NCOL == 0 and n2 % _ACT_COLS == 0, (k1, f, n1, n2)
    assert chunk1 % _QB == 0 and chunk2 % _QB == 0
    buckets, bf16_from = plan(size_m, max_group_size)
    mcap = buckets[-1]
    max_ent = g + pl.cdiv(size_m, _SUB)
    out_dtype = jnp.dtype(out_dtype or lhs.dtype)
    qb = (n1 if wide else k1) // rhs1_scale.shape[-3]
    need = vmem_bytes(k1, f, n1, n2, k1 if wide else chunk1, chunk2, slots, mcap, out_dtype.itemsize, qb)
    capacity = 64 << 20 if interpret else pltpu.get_tpu_info().vmem_capacity_bytes
    vmem_limit = min(int(capacity * 0.9), _gmm.align_to(need + _VMEM_MARGIN, 1 << 20))
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    kernel = functools.partial(_stream, num_groups=g, chunk1=chunk1, chunk2=chunk2, slots=slots, buckets=buckets,
                               bf16_from=bf16_from, fuse_act=fuse_act, ablate=ablate, wide=wide, opts=opts)
    scratch = [
        pltpu.VMEM((2, mcap, k1) if (wide and "x1" in opts) else (2, k1 // chunk1, mcap, chunk1), lhs.dtype),
        pltpu.VMEM((f // chunk2, mcap, chunk2), lhs.dtype),
        pltpu.VMEM((mcap, n1), jnp.float32),
        pltpu.VMEM((mcap, n2), jnp.float32),
        pltpu.VMEM((2, mcap + _SUB, n2), out_dtype),
        pltpu.VMEM((_SUB, n2), out_dtype),
        pltpu.VMEM((slots, n1, k1) if wide else (slots, chunk1, n1), rhs1.dtype),
        pltpu.VMEM((slots, n1 // qb, k1) if wide else (slots, chunk1 // qb, n1), jnp.float32),
        pltpu.VMEM((slots, chunk2, n2), rhs2.dtype),
        pltpu.VMEM((slots, chunk2 // qb, n2), jnp.float32),
        pltpu.SMEM((3, max_ent), jnp.int32),
        pltpu.SMEM((3,), jnp.int32),
        pltpu.SemaphoreType.DMA((slots, 2)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    w_bytes = g * (k1 * n1 + f * n2) // 2 + g * (k1 // qb * n1 + f // qb * n2) * 4
    call = pl.pallas_call if interpret else tight_vmem.pallas_call
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return call(
        kernel, **extra,
        out_shape=jax.ShapeDtypeStruct((size_m, n2), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2, in_specs=[hbm] * 5, out_specs=hbm,
                                               scratch_shapes=scratch),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_limit, disable_bounds_checks=True),
        name=f"moe_tp_stream-g_{g}-m_{size_m}-k_{k1}-f_{f}-c_{chunk1}_{chunk2}x{slots}{'-w' if wide else ''}{'-' + opts if opts else ''}{'-' + ablate if ablate else ''}-b_{'_'.join(map(str, buckets))}",
        cost_estimate=pl.CostEstimate(flops=2 * size_m * (k1 * n1 + f * n2),
                                      bytes_accessed=w_bytes + size_m * (k1 + n2) * 2, transcendentals=0),
    )(group_sizes, group_offset, lhs, rhs1, rhs1_scale.astype(jnp.float32), rhs2, rhs2_scale.astype(jnp.float32))


def to_wide(w1, s1):
    """w1 [G, K1, N1] fp4, s1 [G, K1/128, 1, N1] -> the wide layout [G, N1, K1], [G, N1/128, 1, K1]:
    row q, column i*N1 + n holds w1 row i*N1 + q, column n (K1 / N1 groups side by side)."""
    g, k1, n1 = w1.shape
    nx = k1 // n1
    w = w1.reshape(g, nx, n1, n1).transpose(0, 2, 1, 3).reshape(g, n1, k1)
    nb = n1 // _QB
    s = s1[:, :, 0].reshape(g, nx, nb, n1).transpose(0, 2, 1, 3).reshape(g, nb, 1, k1)
    return w, s


# ------------------------------------------------------------------------------------------------- v2 (G1 A + C)
# Wide w13 only. Per entry (a hit expert's rows, split as gmm_decode_stream splits them):
#  A: the entry table is built in XLA (prefix sums) and prefetched to SMEM, the loop runs per entry with its two weight
#     chunks (w13 whole [N1, K1], w2 whole [Fs, N]) in two rings `ahead` entries deep, one bucket switch per entry,
#     no per-chunk side branches;
#  C: w2 is one chunk, so each output column tile is finished in registers (k-blocks summed from zero, the same order
#     and products as the narrow/v1 kernels: bitwise) and goes straight to the output slab, no f32 accumulator pass.


def entries(group_sizes, mcap, max_ent):
    """(ent int32[3 * max_ent]: group | first row | rows, num int32[1]) of gmm_decode_stream's split: each non-empty
    group in row order, pieces of at most mcap rows counted from the 16-row slab start."""
    gs = group_sizes.astype(jnp.int32)
    g = gs.shape[0]
    off = jnp.cumsum(gs) - gs
    end = off + gs
    first = jnp.minimum(mcap - off % _SUB, gs)
    npc = jnp.where(gs > 0, 1 + (jnp.maximum(gs - first, 0) + mcap - 1) // mcap, 0)
    start = jnp.cumsum(npc) - npc
    num = jnp.sum(npc)
    grp = jnp.repeat(jnp.arange(g, dtype=jnp.int32), npc, total_repeat_length=max_ent)
    p = jnp.arange(max_ent, dtype=jnp.int32) - start[grp]
    cur = off[grp] + jnp.where(p == 0, 0, first[grp] + (p - 1) * mcap)
    rows = jnp.where(p == 0, first[grp], jnp.minimum(mcap, end[grp] - cur))
    valid = jnp.arange(max_ent) < num
    ent = jnp.stack([jnp.where(valid, grp, 0), jnp.where(valid, cur, 0), jnp.where(valid, rows, 0)])
    return ent.reshape(-1).astype(jnp.int32), num.reshape(1).astype(jnp.int32)


def _stream_v2(ent_ref, num_ref, lhs_hbm, w1_hbm, s1_hbm, w2_hbm, s2_hbm, out_hbm,
               x_ref, h_ref, a1_ref, o_ref, cs_ref, w1_ref, s1_ref, w2_ref, s2_ref, cnt_ref, w1sem, w2sem, xsem, osem,
               *, max_ent, ahead, buckets, bf16_from, fuse_act, m8=False):
    n1, k1 = w1_hbm.shape[1], w1_hbm.shape[2]
    f, n2 = w2_hbm.shape[1], w2_hbm.shape[2]
    nx = k1 // n1
    qb = n1 // s1_hbm.shape[1]
    kb1, kb2 = n1 // qb, f // qb
    ring = ahead + 1
    fh = n1 // 2
    act_cols = math.gcd(f, _ACT_COLS)
    num = num_ref[0]
    cnt_ref[0] = 0
    cnt_ref[1] = 0

    def ent(j):
        m_off = ent_ref[max_ent + j]
        rows = ent_ref[2 * max_ent + j]
        a = pl.multiple_of(m_off - m_off % _SUB, _SUB)
        return ent_ref[j], m_off, rows, a

    def x_copy(j):
        _, m_off, rows, a = ent(j)
        lr = pl.multiple_of(pl.cdiv(m_off - a + rows, _SUB) * _SUB, _SUB)
        return pltpu.make_async_copy(lhs_hbm.at[pl.ds(a, lr)], x_ref.at[j % 2, pl.ds(0, lr)], xsem.at[j % 2])

    def w_copies(j):
        e = ent_ref[j]
        r = j % ring
        return (pltpu.make_async_copy(w1_hbm.at[e], w1_ref.at[r], w1sem.at[r, 0]),
                pltpu.make_async_copy(s1_hbm.at[e, :, 0], s1_ref.at[r], w1sem.at[r, 1]),
                pltpu.make_async_copy(w2_hbm.at[e], w2_ref.at[r], w2sem.at[r, 0]),
                pltpu.make_async_copy(s2_hbm.at[e, :, 0], s2_ref.at[r], w2sem.at[r, 1]))

    def out_copy(slot, a, size):
        return pltpu.make_async_copy(o_ref.at[slot, pl.ds(0, size)], out_hbm.at[pl.ds(a, size)], osem.at[slot])

    def wait_out(slot):
        size = pl.multiple_of(cnt_ref[slot], _SUB)

        @pl.when(size > 0)
        def _():
            out_copy(slot, 0, size).wait()
            cnt_ref[slot] = 0

    def dot_blk(x, w, s_row, r0=None):
        return _win(jnp.matmul(x, w.astype(jnp.float8_e4m3fn), preferred_element_type=jnp.float32), r0) * s_row

    def w13(j, mb, bf16, r0=None):
        # r0 (m8): x keeps its 16-row bucket, only rows r0..r0+8 of each dot are scaled and summed (a1 rows 0..8)
        ma = mb if r0 is None else _M8
        r = j % ring
        w_slot, s_slot = w1_ref.at[r], s1_ref.at[r]
        for c0 in range(0, n1, _NCOL):
            acc = jnp.zeros((ma, _NCOL), jnp.float32)
            for i in range(nx):
                x = x_ref[j % 2, 0:mb, i * n1:(i + 1) * n1]
                col = i * n1 + c0
                if bf16:
                    w = w_slot[:, pl.ds(col, _NCOL)].astype(x.dtype)
                    sc = s_slot[:, pl.ds(col, _NCOL)].astype(x.dtype)
                    w = (w.reshape(kb1, qb, _NCOL) * sc[:, None, :]).reshape(n1, _NCOL)
                    acc = acc + jnp.matmul(x, w, preferred_element_type=jnp.float32)
                else:
                    for b in range(kb1):
                        acc = acc + dot_blk(x[:, b * qb:(b + 1) * qb], w_slot[pl.ds(b * qb, qb), pl.ds(col, _NCOL)],
                                            s_slot[b:b + 1, pl.ds(col, _NCOL)], r0)
            a1_ref[0:ma, c0:c0 + _NCOL] = acc
        for c0 in range(0, f, act_cols):
            h_ref[0:mb, c0:c0 + act_cols] = _unwin(_gmm.gate_up_act(
                a1_ref[0:ma, c0:c0 + act_cols], a1_ref[0:ma, fh + c0:fh + c0 + act_cols], fuse_act), r0).astype(
                    h_ref.dtype)

    def w2_out(j, mb, bf16, r0=None):
        ma = mb if r0 is None else _M8
        r = j % ring
        w_slot, s_slot = w2_ref.at[r], s2_ref.at[r]
        _, m_off, rows, a = ent(j)
        os = j % 2
        wait_out(os)
        lo = m_off - a
        hi = lo + rows
        h = h_ref[0:mb, :]
        i = lax.broadcasted_iota(jnp.int32, (mb, _NCOL), 0)
        for c0 in range(0, n2, _NCOL):
            if bf16:
                w = w_slot[:, pl.ds(c0, _NCOL)].astype(h.dtype)
                sc = s_slot[:, pl.ds(c0, _NCOL)].astype(h.dtype)
                w = (w.reshape(kb2, qb, _NCOL) * sc[:, None, :]).reshape(f, _NCOL)
                acc = jnp.zeros((mb, _NCOL), jnp.float32) + jnp.matmul(h, w, preferred_element_type=jnp.float32)
            else:
                acc = jnp.zeros((ma, _NCOL), jnp.float32)
                for b in range(kb2):
                    acc = acc + dot_blk(h[:, b * qb:(b + 1) * qb], w_slot[pl.ds(b * qb, qb), pl.ds(c0, _NCOL)],
                                        s_slot[b:b + 1, pl.ds(c0, _NCOL)], r0)
            y = _unwin(acc, r0).astype(o_ref.dtype)
            y = jnp.where(i < hi, y, jnp.zeros_like(y))
            o_ref[os, 0:_SUB, c0:c0 + _NCOL] = jnp.where(i[:_SUB] < lo, cs_ref[:, c0:c0 + _NCOL], y[:_SUB])
            if mb > _SUB:
                o_ref[os, _SUB:mb, c0:c0 + _NCOL] = y[_SUB:]
        end = m_off + rows
        final = jnp.where(j == num - 1, pl.cdiv(end, _SUB), end // _SUB) * _SUB
        size = pl.multiple_of(final - a, _SUB)

        @pl.when(size > 0)
        def _():
            out_copy(os, a, size).start()
            cnt_ref[os] = size

        cs_ref[...] = o_ref[os, pl.ds(size, _SUB), :]

    def entry_body(j, mb, r0=None):
        bf16 = bf16_from is not None and mb >= bf16_from
        cps = w_copies(j)
        cps[0].wait()
        cps[1].wait()
        w13(j, mb, bf16, r0)
        cps[2].wait()
        cps[3].wait()
        w2_out(j, mb, bf16, r0)

    branches = [functools.partial(lambda j, mb: entry_body(j, mb), mb=mb) for mb in buckets]
    m8 = m8 and buckets[0] == _SUB
    if m8:  # 8-row windows of the 16-row bucket: entries inside rows 0-7 / 8-15 of their slab
        branches = [functools.partial(lambda j, r0: entry_body(j, _SUB, r0), r0=r0) for r0 in (0, _M8)] + branches

    @pl.when(num > 0)
    def _():
        x_copy(0).start()
        for p in range(ahead):
            @pl.when(p < num)
            def _():
                for cp in w_copies(p):
                    cp.start()

        def body(j, carry):
            @pl.when(j + ahead < num)
            def _():
                for cp in w_copies(j + ahead):
                    cp.start()

            x_copy(j).wait()

            @pl.when(j + 1 < num)
            def _():
                x_copy(j + 1).start()

            _, m_off, rows, a = ent(j)
            need = m_off - a + rows
            bidx = sum((need > b).astype(jnp.int32) for b in buckets[:-1])
            if m8:
                lo = m_off - a
                bidx = jnp.where(need <= _M8, 0, jnp.where(jnp.logical_and(lo >= _M8, need <= _SUB), 1, bidx + 2))
                lax.switch(bidx, branches, j)
            elif len(buckets) == 1:
                branches[0](j)
            else:
                lax.switch(bidx, branches, j)
            return carry

        lax.fori_loop(0, num, body, 0)
        wait_out(0)
        wait_out(1)


def tp_stream_v2(lhs, rhs1w, rhs2, group_sizes, rhs1w_scale, rhs2_scale, *, fuse_act, out_dtype=None, ahead=2,
                 max_group_size=None, interpret=False, ent=None, m8=False):
    """v2: lhs [Mp, K1] bf16 expert-sorted rows; rhs1w / rhs1w_scale the wide w13 (to_wide); rhs2 [G, Fs, N] fp4,
    rhs2_scale [G, Fs/128, 1, N]. Returns this rank's partial [Mp, N].
    m8: entries that fit rows 0-7 or 8-15 of their 16-row slab take an 8-row window of the 16-row bucket: the dots stay
    16 rows (bf16 lhs sublane tile) but the block-scale multiply + sum runs on the window's 8 rows (2 of the 4 f32
    vregs per [16, 256] block result), and the act / w2 / output read them back in place. Same bits."""
    size_m, k1 = lhs.shape
    g, n1, _ = rhs1w.shape
    f, n2 = rhs2.shape[1], rhs2.shape[2]
    assert rhs1w.shape[2] == k1 and k1 % n1 == 0 and n1 % _NCOL == 0 and n2 % _NCOL == 0 and f % _QB == 0
    buckets, bf16_from = plan(size_m, max_group_size)
    mcap = buckets[-1]
    max_ent = g + pl.cdiv(size_m, _SUB)
    out_dtype = jnp.dtype(out_dtype or lhs.dtype)
    qb = n1 // rhs1w_scale.shape[1]
    ring = ahead + 1
    need = (2 * mcap * k1 * 2 + mcap * f * 2 + mcap * n1 * 4 + (2 * (mcap + _SUB) + _SUB) * n2 * out_dtype.itemsize
            + ring * (n1 * k1 + f * n2) + ring * (_gmm.align_to(n1 // qb, 8) * k1 + _gmm.align_to(f // qb, 8) * n2) * 4)
    capacity = 64 << 20 if interpret else pltpu.get_tpu_info().vmem_capacity_bytes
    vmem_limit = min(int(capacity * 0.9), _gmm.align_to(need + _VMEM_MARGIN, 1 << 20))
    ent, num = entries(group_sizes, mcap, max_ent) if ent is None else ent  # ent: (ent, num) built upstream
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    kernel = functools.partial(_stream_v2, max_ent=max_ent, ahead=ahead, buckets=buckets, bf16_from=bf16_from,
                               fuse_act=fuse_act, m8=m8)
    scratch = [
        pltpu.VMEM((2, mcap, k1), lhs.dtype),
        pltpu.VMEM((mcap, f), lhs.dtype),
        pltpu.VMEM((mcap, n1), jnp.float32),
        pltpu.VMEM((2, mcap + _SUB, n2), out_dtype),
        pltpu.VMEM((_SUB, n2), out_dtype),
        pltpu.VMEM((ring, n1, k1), rhs1w.dtype),
        pltpu.VMEM((ring, n1 // qb, k1), jnp.float32),
        pltpu.VMEM((ring, f, n2), rhs2.dtype),
        pltpu.VMEM((ring, f // qb, n2), jnp.float32),
        pltpu.SMEM((2,), jnp.int32),
        pltpu.SemaphoreType.DMA((ring, 2)),
        pltpu.SemaphoreType.DMA((ring, 2)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    w_bytes = g * (k1 * n1 + f * n2) // 2 + g * (k1 // qb * n1 + f // qb * n2) * 4
    call = pl.pallas_call if interpret else tight_vmem.pallas_call
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return call(
        kernel, **extra,
        out_shape=jax.ShapeDtypeStruct((size_m, n2), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2, in_specs=[hbm] * 5, out_specs=hbm,
                                               scratch_shapes=scratch),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_limit, disable_bounds_checks=True),
        name=f"moe_tp_stream_v2-g_{g}-m_{size_m}-k_{k1}-f_{f}-a{ahead}{'-m8' if m8 else ''}-b_{'_'.join(map(str, buckets))}",
        cost_estimate=pl.CostEstimate(flops=2 * size_m * (k1 * n1 + f * n2),
                                      bytes_accessed=w_bytes + size_m * (k1 + n2) * 2, transcendentals=0),
    )(ent, num, lhs, rhs1w, rhs1w_scale.astype(jnp.float32), rhs2, rhs2_scale.astype(jnp.float32))


def v2_geometry(size_m, num_groups, max_group_size=None):
    """(mcap, max_ent) of tp_stream_v2 for a call shape: build entries(gs, mcap, max_ent) upstream with these."""
    buckets, _ = plan(size_m, max_group_size)
    return buckets[-1], num_groups + pl.cdiv(size_m, _SUB)


# ------------------------------------------------------------------------------------------------- v3 (cross-entry)
# v2 + software pipelining across entries: iteration j emits entry j's w2 output tiles interleaved with entry j+1's
# w13 dot groups in one straight-line region (one bucket switch on max(bucket j, bucket j+1)), so the scheduler fills
# each entry's w13 ramp-up with the previous entry's w2 work. h is double-buffered. The last entry's w2 runs alone.
# Per entry the products and their order are v2's: bitwise.


def _stream_v3(ent_ref, num_ref, lhs_hbm, w1_hbm, s1_hbm, w2_hbm, s2_hbm, out_hbm,
               x_ref, h_ref, a1_ref, o_ref, cs_ref, w1_ref, s1_ref, w2_ref, s2_ref, cnt_ref, w1sem, w2sem, xsem, osem,
               *, max_ent, ahead, buckets, fuse_act, act_shift=False, il_max=1 << 30, pair=False):
    n1, k1 = w1_hbm.shape[1], w1_hbm.shape[2]
    f, n2 = w2_hbm.shape[1], w2_hbm.shape[2]
    nx = k1 // n1
    qb = n1 // s1_hbm.shape[1]
    kb1, kb2 = n1 // qb, f // qb
    ring = ahead + (2 if pair else 1)  # pair: two entries' w13 / w2 slots in use per region
    nxs = 4 if pair else 2  # x slots (pair: the next region's two x land during this one)
    a1_of = (lambda pj: a1_ref.at[pj]) if pair else (lambda pj: a1_ref)  # pair: a1 by entry parity
    par = lambda j, p: j % 2 if p is None else p  # pair regions pass the parity statically
    fh = n1 // 2
    act_cols = math.gcd(f, _ACT_COLS)
    num = num_ref[0]
    cnt_ref[0] = 0
    cnt_ref[1] = 0

    def ent(j):
        m_off = ent_ref[max_ent + j]
        rows = ent_ref[2 * max_ent + j]
        a = pl.multiple_of(m_off - m_off % _SUB, _SUB)
        return ent_ref[j], m_off, rows, a

    def x_copy(j):
        _, m_off, rows, a = ent(j)
        lr = pl.multiple_of(pl.cdiv(m_off - a + rows, _SUB) * _SUB, _SUB)
        return pltpu.make_async_copy(lhs_hbm.at[pl.ds(a, lr)], x_ref.at[j % nxs, pl.ds(0, lr)], xsem.at[j % nxs])

    def w_copies(j):
        e = ent_ref[j]
        r = j % ring
        return (pltpu.make_async_copy(w1_hbm.at[e], w1_ref.at[r], w1sem.at[r, 0]),
                pltpu.make_async_copy(s1_hbm.at[e, :, 0], s1_ref.at[r], w1sem.at[r, 1]),
                pltpu.make_async_copy(w2_hbm.at[e], w2_ref.at[r], w2sem.at[r, 0]),
                pltpu.make_async_copy(s2_hbm.at[e, :, 0], s2_ref.at[r], w2sem.at[r, 1]))

    def out_copy(slot, a, size):
        return pltpu.make_async_copy(o_ref.at[slot, pl.ds(0, size)], out_hbm.at[pl.ds(a, size)], osem.at[slot])

    def wait_out(slot):
        size = pl.multiple_of(cnt_ref[slot], _SUB)

        @pl.when(size > 0)
        def _():
            out_copy(slot, 0, size).wait()
            cnt_ref[slot] = 0

    def dot_blk(x, w, s_row):
        return jnp.matmul(x, w.astype(jnp.float8_e4m3fn), preferred_element_type=jnp.float32) * s_row

    def w13_groups(j, mb, p=None):
        pj = par(j, p)
        """Entry j's w13 as a list of closures (one per (column tile, k-group)), then the act."""
        r = j % ring
        w_slot, s_slot = w1_ref.at[r], s1_ref.at[r]
        state = {}
        out = []
        for c0 in range(0, n1, _NCOL):
            for i in range(nx):
                def g(c0=c0, i=i):
                    acc = state.get(c0, None)
                    if acc is None:
                        acc = jnp.zeros((mb, _NCOL), jnp.float32)
                    x = x_ref[j % nxs, 0:mb, i * n1:(i + 1) * n1]
                    col = i * n1 + c0
                    for b in range(kb1):
                        acc = acc + dot_blk(x[:, b * qb:(b + 1) * qb], w_slot[pl.ds(b * qb, qb), pl.ds(col, _NCOL)],
                                            s_slot[b:b + 1, pl.ds(col, _NCOL)])
                    if i == nx - 1:
                        a1_of(pj)[0:mb, c0:c0 + _NCOL] = acc
                        state.pop(c0, None)
                    else:
                        state[c0] = acc
                out.append(g)

        def act():
            for c0 in range(0, f, act_cols):
                h_ref[pj, 0:mb, c0:c0 + act_cols] = _gmm.gate_up_act(
                    a1_of(pj)[0:mb, c0:c0 + act_cols], a1_of(pj)[0:mb, fh + c0:fh + c0 + act_cols],
                    fuse_act).astype(h_ref.dtype)
        return out, act

    def w2_tiles(j, mb, p=None):
        pj = par(j, p)
        """Entry j's w2 output tiles as closures (each finishes one column tile into the out slab), then the store."""
        r = j % ring
        w_slot, s_slot = w2_ref.at[r], s2_ref.at[r]
        _, m_off, rows, a = ent(j)
        os = pj
        lo = m_off - a
        hi = lo + rows
        i = lax.broadcasted_iota(jnp.int32, (mb, _NCOL), 0)
        out = []
        for c0 in range(0, n2, _NCOL):
            def t(c0=c0):
                h = h_ref[pj, 0:mb, :]
                acc = jnp.zeros((mb, _NCOL), jnp.float32)
                for b in range(kb2):
                    acc = acc + dot_blk(h[:, b * qb:(b + 1) * qb], w_slot[pl.ds(b * qb, qb), pl.ds(c0, _NCOL)],
                                        s_slot[b:b + 1, pl.ds(c0, _NCOL)])
                y = acc.astype(o_ref.dtype)
                y = jnp.where(i < hi, y, jnp.zeros_like(y))
                o_ref[os, 0:_SUB, c0:c0 + _NCOL] = jnp.where(i[:_SUB] < lo, cs_ref[:, c0:c0 + _NCOL], y[:_SUB])
                if mb > _SUB:
                    o_ref[os, _SUB:mb, c0:c0 + _NCOL] = y[_SUB:]
            out.append(t)

        def store(sink=None):
            # sink (pair): the out DMA start (a scheduling barrier) is deferred to the region end; the carry is not
            end = m_off + rows
            final = jnp.where(j == num - 1, pl.cdiv(end, _SUB), end // _SUB) * _SUB
            size = pl.multiple_of(final - a, _SUB)

            def dma():
                @pl.when(size > 0)
                def _():
                    out_copy(os, a, size).start()
                    cnt_ref[os] = size

            if sink is None:
                dma()
            else:
                sink.append(dma)
            cs_ref[...] = o_ref[os, pl.ds(size, _SUB), :]
        return out, store

    def interleave(a_list, b_list):
        na, nb = len(a_list), len(b_list)
        ia = ib = 0
        while ia < na or ib < nb:  # spread the shorter list evenly over the longer
            if ib >= nb or (ia < na and ia * nb <= ib * na):
                a_list[ia](); ia += 1
            else:
                b_list[ib](); ib += 1

    def bidx(j):
        _, m_off, rows, a = ent(j)
        need = m_off - a + rows
        return sum((need > b).astype(jnp.int32) for b in buckets[:-1])

    def wait_w13(j):
        cps = w_copies(j)
        cps[0].wait(); cps[1].wait()

    def wait_w2(j):
        cps = w_copies(j)
        cps[2].wait(); cps[3].wait()

    # act_shift: entry j's act runs at the start of iteration j, interleaved with entry j+1's first w13 groups (w2(j)
    # needs h(j), so its tiles follow); otherwise act(j+1) closes iteration j. Buckets above il_max run unpipelined
    # (the fused region spills at mb64).
    def first(j, mb):  # entry 0's w13 alone
        wait_w13(j)
        g, act = w13_groups(j, mb)
        for x in g:
            x()
        if not act_shift:
            act()

    def step(j, mb, waits=True, lead=0, p=None, sink=None):  # entry j's w2 with entry j+1's w13 (lead: w13 groups before any w2 tile)
        if waits:
            wait_w2(j)
            wait_w13(j + 1)
            wait_out(j % 2)
        q = None if p is None else 1 - p
        t, store = w2_tiles(j, mb, p)
        g, act1 = w13_groups(j + 1, mb, q)
        if mb > il_max:
            if act_shift:
                w13_groups(j, mb, p)[1]()
            for x in t:
                x()
            store(sink)
            for x in g:
                x()
            if not act_shift:
                act1()
            return
        if act_shift:
            act0 = w13_groups(j, mb, p)[1]
            k = max(1, len(g) // 8)
            interleave(g[:k], [act0])
            interleave(g[k:], t)
            store(sink)
        else:
            for x in g[:lead]:
                x()
            interleave(g[lead:], t)
            store(sink)
            act1()

    def pair_step(j, mb):  # pair: steps j and j+1 in one straight-line region, all waits up front
        wait_w2(j)
        wait_w13(j + 1)
        wait_w2(j + 1)
        wait_w13(j + 2)
        wait_out(0)  # j is even in a pair region
        wait_out(1)
        sink = []
        step(j, mb, waits=False, p=0, sink=sink)
        step(j + 1, mb, waits=False, lead=_PAIR_LEAD, p=1, sink=sink)
        for dma in sink:
            dma()

    def last(j, mb):
        wait_w2(j)
        wait_out(j % 2)
        if act_shift:
            w13_groups(j, mb)[1]()
        t, store = w2_tiles(j, mb)
        for x in t:
            x()
        store()

    def switch(fn, j, b):
        brs = [functools.partial(lambda j, mb: fn(j, mb), mb=mb) for mb in buckets]
        if len(brs) == 1:
            brs[0](j)
        else:
            lax.switch(b, brs, j)

    @pl.when(num > 0)
    def _():
        x_copy(0).start()
        for p in range(ahead):
            @pl.when(p < num)
            def _():
                for cp in w_copies(p):
                    cp.start()
        x_copy(0).wait()

        for p in (1, 2) if pair else (1,):
            @pl.when(p < num)
            def _():
                x_copy(p).start()

        switch(first, 0, bidx(0))

        def start_w(j):
            @pl.when(j < num)
            def _():
                for cp in w_copies(j):
                    cp.start()

        def body(j, carry):  # j in [0, num - 1): w2(j) + w13(j + 1)
            start_w(j + ahead)
            x_copy(j + 1).wait()
            switch(step, j, jnp.maximum(bidx(j), bidx(j + 1)))

            @pl.when(j + 2 < num)
            def _():
                x_copy(j + 2).start()
            return carry

        if not pair:
            lax.fori_loop(0, num - 1, body, 0)
        else:
            npairs = (num - 1) // 2

            def pbody(q, carry):  # steps j, j+1 (j = 2q): w2(j) + w13(j+1), w2(j+1) + w13(j+2)
                j = 2 * q
                start_w(j + ahead)
                start_w(j + 1 + ahead)
                x_copy(j + 1).wait()
                x_copy(j + 2).wait()
                for p in (3, 4):
                    @pl.when(j + p < num)
                    def _():
                        x_copy(j + p).start()
                switch(pair_step, j, jnp.maximum(jnp.maximum(bidx(j), bidx(j + 1)), bidx(j + 2)))
                return carry

            lax.fori_loop(0, npairs, pbody, 0)

            @pl.when((num - 1) % 2 == 1)
            def _():  # the odd step left (its x was started by the last pair or the prologue)
                j = num - 2
                start_w(j + ahead)
                x_copy(j + 1).wait()
                switch(step, j, jnp.maximum(bidx(j), bidx(j + 1)))
        switch(last, num - 1, bidx(num - 1))
        wait_out(0)
        wait_out(1)


def tp_stream_v3(lhs, rhs1w, rhs2, group_sizes, rhs1w_scale, rhs2_scale, *, fuse_act, out_dtype=None, ahead=2,
                 max_group_size=None, interpret=False, ent=None, act_shift=False, il_max=1 << 30, pair=False):
    """v3 (cross-entry pipelined v2); same interface as tp_stream_v2 (fp8 buckets only: size_m <= 512).
    pair: two pipelined steps per straight-line region (all waits up front, x in 4 slots, a1 by entry parity, ring
    ahead + 2; bucket = the largest of the 3 entries): half the region heads / MXU drains. Same bits."""
    size_m, k1 = lhs.shape
    g, n1, _ = rhs1w.shape
    f, n2 = rhs2.shape[1], rhs2.shape[2]
    assert rhs1w.shape[2] == k1 and k1 % n1 == 0 and n1 % _NCOL == 0 and n2 % _NCOL == 0 and f % _QB == 0
    buckets, bf16_from = plan(size_m, max_group_size)
    assert bf16_from is None, "v3: fp8 decode buckets only (size_m <= FP8_SMALL_DECODE_MAX_M)"
    mcap = buckets[-1]
    max_ent = g + pl.cdiv(size_m, _SUB)
    out_dtype = jnp.dtype(out_dtype or lhs.dtype)
    qb = n1 // rhs1w_scale.shape[1]
    ring = ahead + (2 if pair else 1)
    nxs = 4 if pair else 2
    need = (nxs * mcap * k1 * 2 + 2 * mcap * f * 2 + (2 if pair else 1) * mcap * n1 * 4 + (2 * (mcap + _SUB) + _SUB) * n2 * out_dtype.itemsize
            + ring * (n1 * k1 + f * n2) + ring * (_gmm.align_to(n1 // qb, 8) * k1 + _gmm.align_to(f // qb, 8) * n2) * 4)
    capacity = 64 << 20 if interpret else pltpu.get_tpu_info().vmem_capacity_bytes
    vmem_limit = min(int(capacity * 0.9), _gmm.align_to(need + _VMEM_MARGIN, 1 << 20))
    ent, num = entries(group_sizes, mcap, max_ent) if ent is None else ent
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    kernel = functools.partial(_stream_v3, max_ent=max_ent, ahead=ahead, buckets=buckets, fuse_act=fuse_act,
                               act_shift=act_shift, il_max=il_max, pair=pair)
    scratch = [
        pltpu.VMEM((nxs, mcap, k1), lhs.dtype),
        pltpu.VMEM((2, mcap, f), lhs.dtype),
        pltpu.VMEM((2, mcap, n1) if pair else (mcap, n1), jnp.float32),
        pltpu.VMEM((2, mcap + _SUB, n2), out_dtype),
        pltpu.VMEM((_SUB, n2), out_dtype),
        pltpu.VMEM((ring, n1, k1), rhs1w.dtype),
        pltpu.VMEM((ring, n1 // qb, k1), jnp.float32),
        pltpu.VMEM((ring, f, n2), rhs2.dtype),
        pltpu.VMEM((ring, f // qb, n2), jnp.float32),
        pltpu.SMEM((2,), jnp.int32),
        pltpu.SemaphoreType.DMA((ring, 2)),
        pltpu.SemaphoreType.DMA((ring, 2)),
        pltpu.SemaphoreType.DMA((nxs,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    w_bytes = g * (k1 * n1 + f * n2) // 2 + g * (k1 // qb * n1 + f // qb * n2) * 4
    call = pl.pallas_call if interpret else tight_vmem.pallas_call
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return call(
        kernel, **extra,
        out_shape=jax.ShapeDtypeStruct((size_m, n2), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2, in_specs=[hbm] * 5, out_specs=hbm,
                                               scratch_shapes=scratch),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_limit, disable_bounds_checks=True),
        name=f"moe_tp_stream_v3-g_{g}-m_{size_m}-k_{k1}-f_{f}-a{ahead}{'-as' if act_shift else ''}-il{min(il_max, 999)}{'-p2' if pair else ''}-b_{'_'.join(map(str, buckets))}",
        cost_estimate=pl.CostEstimate(flops=2 * size_m * (k1 * n1 + f * n2),
                                      bytes_accessed=w_bytes + size_m * (k1 + n2) * 2, transcendentals=0),
    )(ent, num, lhs, rhs1w, rhs1w_scale.astype(jnp.float32), rhs2, rhs2_scale.astype(jnp.float32))


# ------------------------------------------------------------------------------------------------- v3k
# v3 with the entry table built in-kernel from the per-expert sizes (moe_tp_stream.entries' split, scalar code in
# SMEM), so the caller passes only the sizes: no XLA ops for the table.


def _stream_v3k(sizes_ref, lhs_hbm, w1_hbm, s1_hbm, w2_hbm, s2_hbm, out_hbm, *scratch, max_ent, buckets, **kw):
    *rest, ent_sc, num_sc = scratch
    mcap = buckets[-1]
    num_sc[0] = 0

    def scan(g, m_off):
        size = sizes_ref[g]

        @pl.when(size > 0)
        def _():
            first = jnp.minimum(mcap - m_off % _SUB, size)
            pieces = 1 + pl.cdiv(size - first, mcap)

            def piece(p, cur):
                rows = jnp.minimum(mcap - cur % _SUB, m_off + size - cur)
                k = num_sc[0]
                ent_sc[k] = g
                ent_sc[max_ent + k] = cur
                ent_sc[2 * max_ent + k] = rows
                num_sc[0] = k + 1
                return cur + rows

            lax.fori_loop(0, pieces, piece, m_off)

        return m_off + size

    lax.fori_loop(0, w1_hbm.shape[0], scan, jnp.int32(0))
    _stream_v3(ent_sc, num_sc, lhs_hbm, w1_hbm, s1_hbm, w2_hbm, s2_hbm, out_hbm, *rest, max_ent=max_ent,
               buckets=buckets, **kw)


def tp_stream_v3k(lhs, rhs1w, rhs2, group_sizes, rhs1w_scale, rhs2_scale, *, fuse_act, out_dtype=None, ahead=3,
                  max_group_size=None, interpret=False):
    """tp_stream_v3 with the entry table built in-kernel from group_sizes."""
    size_m, k1 = lhs.shape
    g, n1, _ = rhs1w.shape
    f, n2 = rhs2.shape[1], rhs2.shape[2]
    assert rhs1w.shape[2] == k1 and k1 % n1 == 0 and n1 % _NCOL == 0 and n2 % _NCOL == 0 and f % _QB == 0
    buckets, bf16_from = plan(size_m, max_group_size)
    assert bf16_from is None, "v3k: fp8 decode buckets only (size_m <= FP8_SMALL_DECODE_MAX_M)"
    mcap = buckets[-1]
    max_ent = g + pl.cdiv(size_m, _SUB)
    out_dtype = jnp.dtype(out_dtype or lhs.dtype)
    qb = n1 // rhs1w_scale.shape[1]
    ring = ahead + 1
    need = (2 * mcap * k1 * 2 + 2 * mcap * f * 2 + mcap * n1 * 4 + (2 * (mcap + _SUB) + _SUB) * n2 * out_dtype.itemsize
            + ring * (n1 * k1 + f * n2) + ring * (_gmm.align_to(n1 // qb, 8) * k1 + _gmm.align_to(f // qb, 8) * n2) * 4)
    capacity = 64 << 20 if interpret else pltpu.get_tpu_info().vmem_capacity_bytes
    vmem_limit = min(int(capacity * 0.9), _gmm.align_to(need + _VMEM_MARGIN, 1 << 20))
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    kernel = functools.partial(_stream_v3k, max_ent=max_ent, ahead=ahead, buckets=buckets, fuse_act=fuse_act)
    scratch = [
        pltpu.VMEM((2, mcap, k1), lhs.dtype),
        pltpu.VMEM((2, mcap, f), lhs.dtype),
        pltpu.VMEM((mcap, n1), jnp.float32),
        pltpu.VMEM((2, mcap + _SUB, n2), out_dtype),
        pltpu.VMEM((_SUB, n2), out_dtype),
        pltpu.VMEM((ring, n1, k1), rhs1w.dtype),
        pltpu.VMEM((ring, n1 // qb, k1), jnp.float32),
        pltpu.VMEM((ring, f, n2), rhs2.dtype),
        pltpu.VMEM((ring, f // qb, n2), jnp.float32),
        pltpu.SMEM((2,), jnp.int32),
        pltpu.SemaphoreType.DMA((ring, 2)),
        pltpu.SemaphoreType.DMA((ring, 2)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SMEM((3 * max_ent,), jnp.int32),
        pltpu.SMEM((1,), jnp.int32),
    ]
    w_bytes = g * (k1 * n1 + f * n2) // 2 + g * (k1 // qb * n1 + f // qb * n2) * 4
    call = pl.pallas_call if interpret else tight_vmem.pallas_call
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return call(
        kernel, **extra,
        out_shape=jax.ShapeDtypeStruct((size_m, n2), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, in_specs=[hbm] * 5, out_specs=hbm,
                                               scratch_shapes=scratch),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_limit, disable_bounds_checks=True),
        name=f"moe_tp_stream_v3k-g_{g}-m_{size_m}-k_{k1}-f_{f}-a{ahead}-b_{'_'.join(map(str, buckets))}",
        cost_estimate=pl.CostEstimate(flops=2 * size_m * (k1 * n1 + f * n2),
                                      bytes_accessed=w_bytes + size_m * (k1 + n2) * 2, transcendentals=0),
    )(group_sizes.astype(jnp.int32), lhs, rhs1w, rhs1w_scale.astype(jnp.float32), rhs2, rhs2_scale.astype(jnp.float32))


# ------------------------------------------------------------------------------------------------- v5 (fold)
# Decode MoE in one kernel: route prep + permute + v3's pipelined TP stream + combine. Route prep is vector-only
# (no dynamic row indexing): one-hot [E, R] of the expert ids, counts of earlier routes per expert by a strictly
# triangular 0/1 matmul (exact in f32), exclusive offsets by a second one, the sorted row pos[r] = off[e] + within;
# perm [Rp, T] (sorted row <- token) and comb [T, Rp] (token <- sorted row, routing weight) are 0/1 / weight
# matrices: x_all = perm @ x (exact), out = comb @ y_all (the EP one-hot combine's form: bf16 weights, f32 sums over
# the sorted rows). Per-expert sizes go to SMEM for the in-kernel entry table (v3k's split); entries read x_all and
# write y_all at their 16-row slab starts (provably aligned).


class V5Parts:
    """The v5 decode MoE as callable pieces for a caller-owned program (whole-step program, per-layer loop).
    Weights are stacked HBM refs [L, E, ...] (w13 wide [L, E, n1, K], scales [L, E, n1/qb, 1, K] / w2 [L, E, F, N],
    [L, E, F/qb, 1, N]); `l` (traced int) picks the layer. Order inside a layer: route() -> prime(num) -> run(num) ->
    combine(). route() has one VMEM->SMEM DMA (group sizes) at its end; prime() only starts DMAs; run() waits every DMA it
    or prime() started (none outstanding on return); combine() writes the rank's partial [T, N] into xin.
    Inputs xin [T, K], idc [R, 1], idr [1, R], wr [1, R] must already be in VMEM. Scratch: v5_scratch()."""

    def __init__(self, l, w1_hbm, s1_hbm, w2_hbm, s2_hbm, xin, idc, idr, wr, x_all, y_all, h_ref, a1_ref, sz_v,
                 w1_ref, s1_ref, w2_ref, s2_ref, sz_s, ent_sc, num_sc, w1sem, w2sem, isem, *, max_ent, ahead,
                 buckets, topk, fuse_act, pair=False):
        self.__dict__.update(locals())
        del self.__dict__["self"]

    def route(self):
        return _v5_route(self)

    def prime(self, num):
        for p in range(self.ahead):
            @pl.when(p < num)
            def _():
                for cp in _v5_copies(self, p):
                    cp.start()

    def run(self, num):
        _v5_run(self, num)

    def combine(self, out=None):
        _v5_combine(self, self.xin if out is None else out)


def _v5_copies(P, j):
    e = P.ent_sc[j]
    q = j % (P.ahead + 1 + int(P.pair))
    l = P.l
    return (pltpu.make_async_copy(P.w1_hbm.at[l, e], P.w1_ref.at[q], P.w1sem.at[q, 0]),
            pltpu.make_async_copy(P.s1_hbm.at[l, e, :, 0], P.s1_ref.at[q], P.w1sem.at[q, 1]),
            pltpu.make_async_copy(P.w2_hbm.at[l, e], P.w2_ref.at[q], P.w2sem.at[q, 0]),
            pltpu.make_async_copy(P.s2_hbm.at[l, e, :, 0], P.s2_ref.at[q], P.w2sem.at[q, 1]))


def _v5_route(P):
    xin, idc, idr, x_all, y_all, sz_v, sz_s, ent_sc, num_sc, isem = (P.xin, P.idc, P.idr, P.x_all, P.y_all, P.sz_v,
                                                                     P.sz_s, P.ent_sc, P.num_sc, P.isem)
    topk, max_ent = P.topk, P.max_ent
    t, k1 = xin.shape
    r = idc.shape[0]
    rp = x_all.shape[0] - _SUB  # (true Rp + mcap): zero rows past the routes
    e_n = P.w1_hbm.shape[1]
    mcap = P.buckets[-1]
    bf = xin.dtype
    f32 = jnp.float32
    # ---- route prep (vector)
    ids_r = idr[...]  # [1, R]
    ids_c = idc[...]  # [R, 1]
    oh_er = (ids_r == lax.broadcasted_iota(jnp.int32, (e_n, r), 0)).astype(bf)  # [E, R]
    oh_re = (ids_c == lax.broadcasted_iota(jnp.int32, (r, e_n), 1)).astype(bf)  # [R, E]
    i_rr0 = lax.broadcasted_iota(jnp.int32, (r, r), 0)
    i_rr1 = lax.broadcasted_iota(jnp.int32, (r, r), 1)
    i_ee0 = lax.broadcasted_iota(jnp.int32, (e_n, e_n), 0)
    i_ee1 = lax.broadcasted_iota(jnp.int32, (e_n, e_n), 1)
    within_er = jnp.dot(oh_er, (i_rr0 < i_rr1).astype(bf), preferred_element_type=f32)  # [E, R]
    within_re = jnp.dot((i_rr1 < i_rr0).astype(bf), oh_re, preferred_element_type=f32)  # [R, E]
    sizes_c = jnp.sum(oh_er.astype(f32), axis=1, keepdims=True)  # [E, 1]
    sizes_r = jnp.sum(oh_re.astype(f32), axis=0, keepdims=True)  # [1, E]
    off_c = jnp.dot((i_ee1 < i_ee0).astype(f32), sizes_c, preferred_element_type=f32)  # [E, 1]
    off_r = jnp.dot(sizes_r, (i_ee0 < i_ee1).astype(f32), preferred_element_type=f32)  # [1, E]
    pos_r = jnp.sum(oh_er.astype(f32) * (off_c + within_er), axis=0, keepdims=True).astype(jnp.int32)  # [1, R]
    pos_c = jnp.sum(oh_re.astype(f32) * (off_r + within_re), axis=1, keepdims=True).astype(jnp.int32)  # [R, 1]
    perm_mr = (pos_r == lax.broadcasted_iota(jnp.int32, (rp, r), 0)).astype(bf)  # [Rp, R]
    tok_rt = (lax.broadcasted_iota(jnp.int32, (r, t), 0) // topk == lax.broadcasted_iota(jnp.int32, (r, t), 1))
    perm_mt = jnp.dot(perm_mr, tok_rt.astype(bf), preferred_element_type=f32).astype(bf)  # [Rp, T]
    x_all[0:rp, :] = jnp.dot(perm_mt, xin[...], preferred_element_type=f32).astype(bf)
    x_all[rp:rp + _SUB, :] = jnp.zeros((_SUB, k1), bf)
    y_all[...] = jnp.zeros(y_all.shape, y_all.dtype)
    sz_v[...] = sizes_r.astype(jnp.int32)
    c = pltpu.make_async_copy(sz_v, sz_s, isem.at[0])
    c.start()
    c.wait()

    # ---- entries (v3k's split)
    num_sc[0] = 0

    def scan(g, m_off):
        size = sz_s[0, g]

        @pl.when(size > 0)
        def _():
            first = jnp.minimum(mcap - m_off % _SUB, size)
            pieces = 1 + pl.cdiv(size - first, mcap)

            def piece(p, cur):
                rows = jnp.minimum(mcap - cur % _SUB, m_off + size - cur)
                k = num_sc[0]
                ent_sc[k] = g
                ent_sc[max_ent + k] = cur
                ent_sc[2 * max_ent + k] = rows
                num_sc[0] = k + 1
                return cur + rows

            lax.fori_loop(0, pieces, piece, m_off)

        return m_off + size

    lax.fori_loop(0, e_n, scan, jnp.int32(0))
    return num_sc[0]


def _v5_run(P, num):
    x_all, y_all, h_ref, a1_ref, ent_sc = P.x_all, P.y_all, P.h_ref, P.a1_ref, P.ent_sc
    w1_ref, s1_ref, w2_ref, s2_ref = P.w1_ref, P.s1_ref, P.w2_ref, P.s2_ref
    ahead, buckets, fuse_act, pair, max_ent = P.ahead, P.buckets, P.fuse_act, P.pair, P.max_ent
    k1 = P.x_all.shape[1]
    n1 = P.w1_hbm.shape[2]
    f, n2 = P.w2_hbm.shape[2], P.w2_hbm.shape[3]
    nx = k1 // n1
    qb = n1 // P.s1_hbm.shape[2]
    kb1, kb2 = n1 // qb, f // qb
    ring = ahead + 1 + int(pair)
    fh = n1 // 2
    act_cols = math.gcd(f, _ACT_COLS)
    f32, bf = jnp.float32, P.x_all.dtype
    w_copies = functools.partial(_v5_copies, P)

    def ent(j):
        m_off = ent_sc[max_ent + j]
        rows = ent_sc[2 * max_ent + j]
        a = pl.multiple_of(m_off - m_off % _SUB, _SUB)
        return ent_sc[j], m_off, rows, a

    def dot_blk(x, w, s_row):
        return jnp.matmul(x, w.astype(jnp.float8_e4m3fn), preferred_element_type=f32) * s_row

    def w13_groups(j, mb):
        q = j % ring
        w_slot, s_slot = w1_ref.at[q], s1_ref.at[q]
        _, _, _, a = ent(j)
        state = {}
        out = []
        for c0 in range(0, n1, _NCOL):
            for i in range(nx):
                def g(c0=c0, i=i):
                    acc = state.get(c0)
                    if acc is None:
                        acc = jnp.zeros((mb, _NCOL), f32)
                    x = x_all[pl.ds(a, mb), i * n1:(i + 1) * n1]
                    col = i * n1 + c0
                    for b in range(kb1):
                        acc = acc + dot_blk(x[:, b * qb:(b + 1) * qb], w_slot[pl.ds(b * qb, qb), pl.ds(col, _NCOL)],
                                            s_slot[b:b + 1, pl.ds(col, _NCOL)])
                    if i == nx - 1:
                        a1_ref[0:mb, c0:c0 + _NCOL] = acc
                        state.pop(c0, None)
                    else:
                        state[c0] = acc
                out.append(g)

        def act():
            for c0 in range(0, f, act_cols):
                h_ref[j % 2, 0:mb, c0:c0 + act_cols] = _gmm.gate_up_act(
                    a1_ref[0:mb, c0:c0 + act_cols], a1_ref[0:mb, fh + c0:fh + c0 + act_cols], fuse_act).astype(bf)
        return out, act

    def w2_tiles(j, mb):
        q = j % ring
        w_slot, s_slot = w2_ref.at[q], s2_ref.at[q]
        _, m_off, rows, a = ent(j)
        lo = m_off - a
        hi = lo + rows
        i = lax.broadcasted_iota(jnp.int32, (mb, _NCOL), 0)
        mine = jnp.logical_and(i >= lo, i < hi)
        out = []
        for c0 in range(0, n2, _NCOL):
            def tl(c0=c0):
                h = h_ref[j % 2, 0:mb, :]
                acc = jnp.zeros((mb, _NCOL), f32)
                for b in range(kb2):
                    acc = acc + dot_blk(h[:, b * qb:(b + 1) * qb], w_slot[pl.ds(b * qb, qb), pl.ds(c0, _NCOL)],
                                        s_slot[b:b + 1, pl.ds(c0, _NCOL)])
                idx = (pl.ds(a, mb), pl.ds(c0, _NCOL))
                y_all[idx] = jnp.where(mine, acc.astype(y_all.dtype), y_all[idx])
            out.append(tl)
        return out

    def interleave(a_list, b_list):
        na, nb = len(a_list), len(b_list)
        ia = ib = 0
        while ia < na or ib < nb:
            if ib >= nb or (ia < na and ia * nb <= ib * na):
                a_list[ia](); ia += 1
            else:
                b_list[ib](); ib += 1

    def bidx(j):
        _, m_off, rows, a = ent(j)
        need = m_off - a + rows
        return sum((need > b).astype(jnp.int32) for b in buckets[:-1])

    def wait(j, side):
        cs = w_copies(j)
        for c in (cs[0], cs[1]) if side == 1 else (cs[2], cs[3]):
            c.wait()

    def first_(j, mb):
        wait(j, 1)
        g, act = w13_groups(j, mb)
        for x in g:
            x()
        act()

    def step_body(j, mb):
        tl = w2_tiles(j, mb)
        g, act = w13_groups(j + 1, mb)
        interleave(g, tl)
        act()

    def step(j, mb):
        wait(j, 2)
        wait(j + 1, 1)
        step_body(j, mb)

    def pair_step(j, mb):  # two steps in one region, every wait at its head
        wait(j, 2)
        wait(j + 1, 1)
        wait(j + 1, 2)
        wait(j + 2, 1)
        step_body(j, mb)
        step_body(j + 1, mb)

    def last(j, mb):
        wait(j, 2)
        for x in w2_tiles(j, mb):
            x()

    def switch(fn, j, b):
        brs = [functools.partial(lambda j, mb: fn(j, mb), mb=mb) for mb in buckets]
        if len(brs) == 1:
            brs[0](j)
        else:
            lax.switch(b, brs, j)

    @pl.when(num > 0)
    def _():
        switch(first_, 0, bidx(0))

        def prefetch(j):
            @pl.when(j + ahead < num)
            def _():
                for cp in w_copies(j + ahead):
                    cp.start()

        def body(j, carry):
            prefetch(j)
            switch(step, j, jnp.maximum(bidx(j), bidx(j + 1)))
            return carry

        def body2(p, carry):
            j = 2 * p
            prefetch(j)
            prefetch(j + 1)
            switch(pair_step, j, jnp.maximum(jnp.maximum(bidx(j), bidx(j + 1)), bidx(j + 2)))
            return carry

        if pair:
            n_steps = num - 1
            lax.fori_loop(0, n_steps // 2, body2, 0)

            @pl.when(n_steps % 2 == 1)
            def _():
                body(n_steps - 1, 0)
        else:
            lax.fori_loop(0, num - 1, body, 0)
        switch(last, num - 1, bidx(num - 1))



def _v5_combine(P, out):
    # out[t] = sum_m comb[t, m] y[m], comb[t, m] = w of the route at sorted row m if it is token t's
    idc, wr, y_all = P.idc, P.wr, P.y_all
    t = out.shape[0]
    r = idc.shape[0]
    rp = y_all.shape[0] - _SUB
    topk = P.topk
    bf, f32 = P.x_all.dtype, jnp.float32
    ids_c = idc[...]
    e_n = P.w1_hbm.shape[1]
    oh_re = (ids_c == lax.broadcasted_iota(jnp.int32, (r, e_n), 1)).astype(bf)
    i_rr0 = lax.broadcasted_iota(jnp.int32, (r, r), 0)
    i_rr1 = lax.broadcasted_iota(jnp.int32, (r, r), 1)
    i_ee0 = lax.broadcasted_iota(jnp.int32, (e_n, e_n), 0)
    i_ee1 = lax.broadcasted_iota(jnp.int32, (e_n, e_n), 1)
    within_re = jnp.dot((i_rr1 < i_rr0).astype(bf), oh_re, preferred_element_type=f32)
    sizes_r = jnp.sum(oh_re.astype(f32), axis=0, keepdims=True)
    off_r = jnp.dot(sizes_r, (i_ee0 < i_ee1).astype(f32), preferred_element_type=f32)
    pos_c = jnp.sum(oh_re.astype(f32) * (off_r + within_re), axis=1, keepdims=True).astype(jnp.int32)
    perm_rm = (pos_c == lax.broadcasted_iota(jnp.int32, (r, rp), 1)).astype(bf)  # [R, Rp]
    tok_tr = (lax.broadcasted_iota(jnp.int32, (t, r), 1) // topk == lax.broadcasted_iota(jnp.int32, (t, r), 0))
    w_tr = jnp.where(tok_tr, wr[...].astype(bf), jnp.zeros((t, r), bf))  # [T, R]
    comb = jnp.dot(w_tr, perm_rm, preferred_element_type=f32).astype(bf)  # [T, Rp] (one nonzero per term: exact)
    out[...] = jnp.dot(comb, y_all[0:rp, :], preferred_element_type=f32).astype(out.dtype)


def _stream_v5(lyr, x_hbm, idc_hbm, idr_hbm, wr_hbm, w1_hbm, s1_hbm, w2_hbm, s2_hbm, out_hbm,
               xin, idc, idr, wr, x_all, y_all, h_ref, a1_ref, sz_v, w1_ref, s1_ref, w2_ref, s2_ref,
               sz_s, ent_sc, num_sc, w1sem, w2sem, isem, *, max_ent, ahead, buckets, topk, fuse_act, pair=False):
    cps = [pltpu.make_async_copy(src, dst, isem.at[i]) for i, (src, dst) in
           enumerate(((x_hbm, xin), (idc_hbm, idc), (idr_hbm, idr), (wr_hbm, wr)))]
    for c in cps:
        c.start()
    for c in cps:
        c.wait()
    P = V5Parts(lyr[0], w1_hbm, s1_hbm, w2_hbm, s2_hbm, xin, idc, idr, wr, x_all, y_all, h_ref, a1_ref, sz_v,
                w1_ref, s1_ref, w2_ref, s2_ref, sz_s, ent_sc, num_sc, w1sem, w2sem, isem, max_ent=max_ent, ahead=ahead,
                buckets=buckets, topk=topk, fuse_act=fuse_act, pair=pair)
    num = P.route()

    @pl.when(num > 0)
    def _():
        P.prime(num)

    P.run(num)
    P.combine()
    c = pltpu.make_async_copy(xin, out_hbm, isem.at[0])
    c.start()
    c.wait()




def v5_geometry(t, topk, g, k1, n1, f, n2, qb, *, ahead=3, pair=False):
    """Static geometry of one v5 call: (buckets, max_ent, ring, rp)."""
    r = t * topk
    assert k1 % n1 == 0 and n1 % _NCOL == 0 and f % _QB == 0 and n2 == k1
    rp = -(-r // _SUB) * _SUB
    buckets, bf16_from = plan(rp, t)
    assert bf16_from is None, "v5: fp8 decode buckets only (T * topk <= FP8_SMALL_DECODE_MAX_M)"
    return buckets, g + pl.cdiv(rp, _SUB), ahead + 1 + int(pair), rp


def v5_scratch(t, topk, g, k1, n1, f, n2, qb, *, x_dtype=jnp.bfloat16, w_dtype=jnp.float4_e2m1fn, ahead=3,
               pair=False):
    """(scratch shapes in V5Parts order after the weight refs, VMEM bytes they need)."""
    buckets, max_ent, ring, rp = v5_geometry(t, topk, g, k1, n1, f, n2, qb, ahead=ahead, pair=pair)
    r = t * topk
    mcap = buckets[-1]
    scratch = [
        pltpu.VMEM((t, k1), x_dtype),
        pltpu.VMEM((r, 1), jnp.int32),
        pltpu.VMEM((1, r), jnp.int32),
        pltpu.VMEM((1, r), jnp.float32),
        pltpu.VMEM((rp + _SUB + mcap, k1), x_dtype),
        pltpu.VMEM((rp + _SUB + mcap, n2), x_dtype),
        pltpu.VMEM((2, mcap, f), x_dtype),
        pltpu.VMEM((mcap, n1), jnp.float32),
        pltpu.VMEM((1, g), jnp.int32),
        pltpu.VMEM((ring, n1, k1), w_dtype),
        pltpu.VMEM((ring, n1 // qb, k1), jnp.float32),
        pltpu.VMEM((ring, f, n2), w_dtype),
        pltpu.VMEM((ring, f // qb, n2), jnp.float32),
        pltpu.SMEM((1, g), jnp.int32),
        pltpu.SMEM((3 * max_ent,), jnp.int32),
        pltpu.SMEM((1,), jnp.int32),
        pltpu.SemaphoreType.DMA((ring, 2)),
        pltpu.SemaphoreType.DMA((ring, 2)),
        pltpu.SemaphoreType.DMA((4,)),
    ]
    need = (t * k1 * 2 * 2 + 2 * (rp + _SUB + mcap) * k1 * 2 + 2 * mcap * f * 2 + mcap * n1 * 4
            + 4 * r * max(r, rp) * 4 + ring * (n1 * k1 + f * n2)
            + ring * (_gmm.align_to(n1 // qb, 8) * k1 + _gmm.align_to(f // qb, 8) * n2) * 4)
    return scratch, need


def tp_stream_v5(x, topk_ids, topk_weights, rhs1w, rhs1w_scale, rhs2, rhs2_scale, *, fuse_act, ahead=3,
                 interpret=False, pair=False, layer=None):
    """Fused decode MoE over the TP-only layout: x [T, K] bf16 token rows, topk_ids int32 [T, k] (logical expert
    ids), topk_weights [T, k]; wide w13 / w2 as tp_stream_v2. Returns this rank's combined partial [T, N].
    layer: int32[1] -> the weights are [L, E, ...] stacks (mkb_layout tp_* groups) read in place at .at[layer, e]
    (scalar prefetch, the same indexing as ws_moe_tp); None: one layer's [E, ...] weights."""
    t, k1 = x.shape
    topk = topk_ids.shape[1]
    if layer is None:  # one layer's [E, ...] weights -> L=1 stacks
        rhs1w, rhs1w_scale, rhs2, rhs2_scale = rhs1w[None], rhs1w_scale[None], rhs2[None], rhs2_scale[None]
        layer = jnp.zeros((1,), jnp.int32)
    _, g, n1, _ = rhs1w.shape
    f, n2 = rhs2.shape[2], rhs2.shape[3]
    r = t * topk
    assert rhs1w.shape[3] == k1
    qb = n1 // rhs1w_scale.shape[2]
    buckets, max_ent, ring, rp = v5_geometry(t, topk, g, k1, n1, f, n2, qb, ahead=ahead, pair=pair)
    scratch, need = v5_scratch(t, topk, g, k1, n1, f, n2, qb, x_dtype=x.dtype, w_dtype=rhs1w.dtype, ahead=ahead,
                               pair=pair)
    capacity = 64 << 20 if interpret else pltpu.get_tpu_info().vmem_capacity_bytes
    vmem_limit = min(int(capacity * 0.9), _gmm.align_to(need + _VMEM_MARGIN, 1 << 20))
    ids = topk_ids.astype(jnp.int32)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    kernel = functools.partial(_stream_v5, max_ent=max_ent, ahead=ahead, buckets=buckets, topk=topk,
                               fuse_act=fuse_act, pair=pair)
    w_bytes = g * (k1 * n1 + f * n2) // 2 + g * (k1 // qb * n1 + f // qb * n2) * 4
    call = pl.pallas_call if interpret else tight_vmem.pallas_call
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return call(
        kernel, **extra,
        out_shape=jax.ShapeDtypeStruct((t, n2), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, in_specs=[hbm] * 8, out_specs=hbm,
                                               scratch_shapes=scratch),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_limit, disable_bounds_checks=True),
        name=f"moe_tp_stream_v5-g_{g}-t_{t}-k_{k1}-f_{f}-a{ahead}{'-pair' if pair else ''}-b_{'_'.join(map(str, buckets))}",
        cost_estimate=pl.CostEstimate(flops=2 * r * (k1 * n1 + f * n2), bytes_accessed=w_bytes + t * (k1 + n2) * 2,
                                      transcendentals=0),
    )(layer.astype(jnp.int32).reshape(1), x, ids.reshape(r, 1), ids.reshape(1, r),
      topk_weights.astype(jnp.float32).reshape(1, r), rhs1w, rhs1w_scale.astype(jnp.float32), rhs2,
      rhs2_scale.astype(jnp.float32))
