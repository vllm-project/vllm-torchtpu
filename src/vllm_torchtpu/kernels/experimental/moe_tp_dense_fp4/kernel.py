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
"""TP-sharded small-T decode MoE, dense over tokens, sparse over hit experts (own design).

Every core holds a 1/TP slice of every expert: w1 [E, K, 2Fs] (gate slice | up slice), w2 [E, Fs, N], fp4 with
128-row block scales. All T tokens are on every core (x [Mp, K]). For each HIT expert (scalar-prefetched list) the
kernel DMAs that expert's whole slice (w1 + w2 + scales, ~3.5 MB) through a ring of VMEM slots, computes
h = act(x @ w1) for all Mp rows, scales row m by the routing weight gw[e, m] (0 if token m is not routed to e),
and accumulates h @ w2 into one f32 [Mp, N] VMEM accumulator. One output write per call; no permute, no entries.
"""
import functools
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

QB = 128


def _act(g, fs, act):
    gate, up = g[:, :fs], g[:, fs:]
    if act == "swigluoai":
        # SwiGLU-OAI as kernels/megablox/gmm_v2.swigluoai (alpha 1.702, limit 7).
        gate = jnp.minimum(gate, 7.0)
        up = jnp.clip(up, -7.0, 7.0)
        return (up + 1.0) * (gate * jax.nn.sigmoid(1.702 * gate))
    return jax.nn.silu(gate) * up


def _kernel(hit_ref, nhit_ref, x_ref, gw_hbm, w1_hbm, s1_hbm, w2_hbm, s2_hbm, out_ref,
            w1v, s1v, w2v, s2v, gwv, acc, sem, *, slots, fs, act, gw_ones=False, rt=None):
    k = x_ref.shape[1]
    n = w2_hbm.shape[2]
    nh = nhit_ref[0]
    acc[...] = jnp.zeros_like(acc)

    def copies(t):
        slot = t % slots
        e = hit_ref[t]
        weights = (pltpu.make_async_copy(w1_hbm.at[e], w1v.at[slot], sem.at[slot, 0]),
                   pltpu.make_async_copy(s1_hbm.at[e], s1v.at[slot], sem.at[slot, 1]),
                   pltpu.make_async_copy(w2_hbm.at[e], w2v.at[slot], sem.at[slot, 2]),
                   pltpu.make_async_copy(s2_hbm.at[e], s2v.at[slot], sem.at[slot, 3]))
        if gw_ones:
            return weights
        return (*weights, pltpu.make_async_copy(gw_hbm.at[e], gwv.at[slot], sem.at[slot, 4]))

    for i in range(slots - 1):
        @pl.when(i < nh)
        def _():
            for c in copies(i):
                c.start()

    x = x_ref[...] if rt is None else None  # the row-tiled path reads x_ref per tile

    def body(t, carry):
        @pl.when(t + slots - 1 < nh)
        def _():
            for c in copies(t + slots - 1):
                c.start()
        for c in copies(t):
            c.wait()
        slot = t % slots
        if rt is not None:
            _rows_tiled(x_ref, w1v.at[slot], s1v.at[slot], w2v.at[slot], s2v.at[slot], acc, k=k, fs=fs, act=act,
                        rt=rt)
            return carry
        w1 = w1v.at[slot]
        s1 = s1v.at[slot]
        g = jnp.zeros((x.shape[0], 2 * fs), jnp.float32)
        for kb in range(k // QB):
            blk = jnp.matmul(x[:, kb * QB:(kb + 1) * QB], w1[kb * QB:(kb + 1) * QB, :].astype(jnp.float8_e4m3fn),
                             preferred_element_type=jnp.float32)
            g = g + blk * s1[kb:kb + 1, :]
        h = _act(g, fs, act)
        if gw_ones:
            h = h.astype(x.dtype)
        else:
            h = (h * gwv[slot][:, 0:1]).astype(x.dtype)
        w2 = w2v.at[slot]
        s2 = s2v.at[slot]
        for kb in range(fs // QB):
            blk = jnp.matmul(h[:, kb * QB:(kb + 1) * QB], w2[kb * QB:(kb + 1) * QB, :].astype(jnp.float8_e4m3fn),
                             preferred_element_type=jnp.float32)
            acc[...] += blk * s2[kb:kb + 1, :]
        return carry

    lax.fori_loop(0, nh, body, 0)
    if rt is None:
        out_ref[...] = acc[...].astype(out_ref.dtype)
        return

    def store(r, c):
        r0 = pl.multiple_of(r * rt, rt)
        out_ref[pl.ds(r0, rt), :] = acc[pl.ds(r0, rt), :].astype(out_ref.dtype)
        return c

    lax.fori_loop(0, x_ref.shape[0] // rt, store, 0)


def _rows_tiled(x_ref, w1, s1, w2, s2, acc, *, k, fs, act, rt):
    """gw_ones, one slot, rt rows at a time: acc[rows] += act(x[rows] @ w1) @ w2. The weights stay in their VMEM
    slot (streamed once); only the f32 temporaries shrink from [Mp, *] to [rt, *]. Rows are independent, so each
    row's products and accumulation order are the untiled ones."""

    def rows(r, c):
        r0 = pl.multiple_of(r * rt, rt)
        x = x_ref[pl.ds(r0, rt), :]
        g = jnp.zeros((rt, 2 * fs), jnp.float32)
        for kb in range(k // QB):
            blk = jnp.matmul(x[:, kb * QB:(kb + 1) * QB], w1[kb * QB:(kb + 1) * QB, :].astype(jnp.float8_e4m3fn),
                             preferred_element_type=jnp.float32)
            g = g + blk * s1[kb:kb + 1, :]
        h = _act(g, fs, act).astype(x.dtype)
        for kb in range(fs // QB):
            blk = jnp.matmul(h[:, kb * QB:(kb + 1) * QB], w2[kb * QB:(kb + 1) * QB, :].astype(jnp.float8_e4m3fn),
                             preferred_element_type=jnp.float32)
            acc[pl.ds(r0, rt), :] += blk * s2[kb:kb + 1, :]
        return c

    lax.fori_loop(0, x_ref.shape[0] // rt, rows, 0)


def tp_dense_moe(x, gw, w1, s1, w2, s2, hit, nhit, *, slots=3, act="silu", gw_ones=False, row_tile=None,
                 interpret=False):
    """x [Mp,K] bf16; gw [E,Mp,128] f32 (lane-replicated); w1 [E,K,2Fs] fp4; s1 [E,K/128,2Fs] f32;
    w2 [E,Fs,N] fp4; s2 [E,Fs/128,N] f32; hit int32[E] (first nhit valid); nhit int32[1].
    gw_ones: every routing weight is 1 (a dense MLP split into F-slices, `dense_mlp`): gw is not read (pass any
    [*, Mp, 128] f32 array) and h is not scaled; the same bits as gw = ones.
    row_tile (gw_ones only): compute rt rows at a time against the resident weight slot, so the f32 temporaries are
    [rt, *] instead of [Mp, *] (large Mp); None or >= Mp = untiled."""
    mp, k = x.shape
    rt = row_tile if (gw_ones and row_tile and row_tile < mp) else None
    assert rt is None or mp % rt == 0, (mp, rt)
    e, _, f2 = w1.shape
    fs = f2 // 2
    n = w2.shape[2]
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    kern = functools.partial(_kernel, slots=slots, fs=fs, act=act, gw_ones=gw_ones, rt=rt)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return pl.pallas_call(
        kern, **extra,
        out_shape=jax.ShapeDtypeStruct((mp, n), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[vm, hbm, hbm, hbm, hbm, hbm],
            out_specs=vm,
            scratch_shapes=[
                pltpu.VMEM((slots, k, f2), w1.dtype),
                pltpu.VMEM((slots, k // QB, f2), jnp.float32),
                pltpu.VMEM((slots, fs, n), w2.dtype),
                pltpu.VMEM((slots, fs // QB, n), jnp.float32),
                pltpu.VMEM((slots, 8 if gw_ones else mp, 128), jnp.float32),
                pltpu.VMEM((mp, n), jnp.float32),
                pltpu.SemaphoreType.DMA((slots, 5)),
            ]),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 << 20),
        name=f"tp_dense_moe{'_ones' if gw_ones else ''}-e{e}-m{mp}-fs{fs}{f'-rt{rt}' if rt else ''}",
    )(hit, nhit, x, gw, w1, s1, w2, s2)


# Packed layout: one fp4 record + one f32 scale record per expert (2 weight DMAs instead of 4).
# W[e] [K + (N/2Fs)*Fs, 2Fs]: rows [0,K) = w1 (gate|up slice), then chunk j of w2 (columns j*2Fs..) as Fs rows.
# S[e] [K/128 + (N/2Fs)*(Fs/128), 2Fs] f32: s1 rows, then the s2 rows of chunk j.


def pack(w1, s1, w2, s2):
    """w1 [E,K,2Fs] fp4, s1 [E,K/128,2Fs], w2 [E,Fs,N] fp4, s2 [E,Fs/128,N] -> (W, S)."""
    e, k, f2 = w1.shape
    fs, n = w2.shape[1], w2.shape[2]
    nch = n // f2
    w2r = w2.reshape(e, fs, nch, f2).transpose(0, 2, 1, 3).reshape(e, nch * fs, f2)
    s2r = s2.reshape(e, fs // QB, nch, f2).transpose(0, 2, 1, 3).reshape(e, nch * (fs // QB), f2)
    return jnp.concatenate([w1, w2r], axis=1), jnp.concatenate([s1, s2r], axis=1)


# Two quant blocks per MXU pass (bd2): the LHS of each 256-row weight slab is block diagonal, [[x_a, 0], [0, x_b]]
# ([2Mp, 256]), so one matmul gives x_a @ W_a in rows [0, Mp) and x_b @ W_b in rows [Mp, 2Mp); the off-diagonal
# products are exact zeros, and the per-block scale multiply and accumulation order are unchanged (bitwise the same).
# Fewer, deeper matmuls per expert (w1 48 -> 24, w2 24 -> 16 at K=6144, Fs=384).


def _wblock(w, r0, nb=1):
    return w[r0:r0 + nb * QB, :].astype(jnp.float8_e4m3fn)


def _fill_bd(x, xbd, hbd, k):
    mp = x.shape[0]
    xbd[...] = jnp.zeros_like(xbd)
    hbd[...] = jnp.zeros_like(hbd)
    for q in range(k // QB // 2):
        for i in range(2):
            c0 = (2 * q + i) * QB
            xbd[q, i * mp:(i + 1) * mp, i * QB:(i + 1) * QB] = x[:, c0:c0 + QB]


def _expert(x, w, s, gcol, acc, xbd, hbd, *, fs, k, nch, act, bd2):
    """One hit expert: acc += (act(x @ w1) * gcol) @ w2 from its packed records w, s (VMEM refs).
    gcol [Mp, 1] f32 is the expert's routing weight per row (0 for rows not routed to it)."""
    f2 = 2 * fs
    mp = x.shape[0]
    g = jnp.zeros((mp, f2), jnp.float32)
    if bd2:
        for q in range(k // QB // 2):
            r = jnp.matmul(xbd[q], _wblock(w, 2 * q * QB, 2), preferred_element_type=jnp.float32)
            g = g + r[0:mp] * s[2 * q:2 * q + 1, :]
            g = g + r[mp:2 * mp] * s[2 * q + 1:2 * q + 2, :]
    else:
        for kb in range(k // QB):
            blk = jnp.matmul(x[:, kb * QB:(kb + 1) * QB], _wblock(w, kb * QB), preferred_element_type=jnp.float32)
            g = g + blk * s[kb:kb + 1, :]
    h = _act(g, fs, act)
    h = (h * gcol).astype(x.dtype)
    nkb = fs // QB
    if bd2:
        hbd[0:mp, 0:QB] = h[:, 0:QB]
        hbd[mp:2 * mp, QB:2 * QB] = h[:, QB:2 * QB]
        hb = hbd[...]
    for j in range(nch):
        part = jnp.zeros((mp, f2), jnp.float32)
        if bd2:
            srow = k // QB + j * nkb
            r = jnp.matmul(hb, _wblock(w, k + j * fs, 2), preferred_element_type=jnp.float32)
            part = part + r[0:mp] * s[srow:srow + 1, :]
            part = part + r[mp:2 * mp] * s[srow + 1:srow + 2, :]
            for kb in range(2, nkb):
                blk = jnp.matmul(h[:, kb * QB:(kb + 1) * QB], _wblock(w, k + j * fs + kb * QB),
                                 preferred_element_type=jnp.float32)
                part = part + blk * s[srow + kb:srow + kb + 1, :]
            acc[:, j * f2:(j + 1) * f2] += part
            continue
        for kb in range(nkb):
            r0 = k + j * fs + kb * QB
            blk = jnp.matmul(h[:, kb * QB:(kb + 1) * QB], w[r0:r0 + QB, :].astype(jnp.float8_e4m3fn),
                             preferred_element_type=jnp.float32)
            srow = k // QB + j * nkb + kb
            part = part + blk * s[srow:srow + 1, :]
        acc[:, j * f2:(j + 1) * f2] += part


def _kernel_packed(hit_ref, nhit_ref, x_ref, gw_hbm, w_hbm, s_hbm, out_ref, wv, sv, gwv, acc, *rest,
            slots, fs, k, nch, compute, act, bd2=False):
    if bd2:
        xbd, hbd, sem = rest
    else:
        (sem,) = rest
        xbd = hbd = None
    nh = nhit_ref[0]
    acc[...] = jnp.zeros_like(acc)

    def copies(t):
        slot = t % slots
        e = hit_ref[t]
        return (pltpu.make_async_copy(w_hbm.at[e], wv.at[slot], sem.at[slot, 0]),
                pltpu.make_async_copy(s_hbm.at[e], sv.at[slot], sem.at[slot, 1]),
                pltpu.make_async_copy(gw_hbm.at[e], gwv.at[slot], sem.at[slot, 2]))

    for i in range(slots - 1):
        @pl.when(i < nh)
        def _():
            for c in copies(i):
                c.start()

    x = x_ref[...]
    if bd2:
        _fill_bd(x, xbd, hbd, k)

    def body(t, carry):
        @pl.when(t + slots - 1 < nh)
        def _():
            for c in copies(t + slots - 1):
                c.start()
        for c in copies(t):
            c.wait()
        if not compute:
            return carry
        slot = t % slots
        _expert(x, wv.at[slot], sv.at[slot], gwv[slot][:, 0:1], acc, xbd, hbd,
                fs=fs, k=k, nch=nch, act=act, bd2=bd2)
        return carry

    lax.fori_loop(0, nh, body, 0)
    out_ref[...] = acc[...].astype(out_ref.dtype)


def tp_dense_moe_packed(x, gw, W, S, hit, nhit, *, fs, slots=3, compute=True, act="silu", bd2=False,
                        interpret=False):
    """bd2: two quant blocks per MXU pass (block-diagonal LHS); same output bits."""
    mp, k = x.shape
    e, rows, f2 = W.shape
    nch = (rows - k) // fs
    bd2 = bool(bd2) and mp % 8 == 0 and (k // QB) % 2 == 0 and fs // QB >= 2
    bd_scratch = [pltpu.VMEM((k // QB // 2, 2 * mp, 2 * QB), x.dtype),
                  pltpu.VMEM((2 * mp, 2 * QB), x.dtype)] if bd2 else []
    n = nch * f2
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    kern = functools.partial(_kernel_packed, slots=slots, fs=fs, k=k, nch=nch, compute=compute, act=act,
                             bd2=bd2)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return pl.pallas_call(
        kern, **extra,
        out_shape=jax.ShapeDtypeStruct((mp, n), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[vm, hbm, hbm, hbm],
            out_specs=vm,
            scratch_shapes=[
                pltpu.VMEM((slots, rows, f2), W.dtype),
                pltpu.VMEM((slots, S.shape[1], f2), jnp.float32),
                pltpu.VMEM((slots, mp, 128), jnp.float32),
                pltpu.VMEM((mp, n), jnp.float32),
                *bd_scratch,
                pltpu.SemaphoreType.DMA((slots, 3)),
            ]),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 << 20),
        name=f"tp_dense_moe_packed{'_bd2' if bd2 else ''}-e{e}-m{mp}-fs{fs}",
    )(hit, nhit, x, gw, W, S)



# Fused prologue: the kernel takes the routing itself (top-k ids [Mp, k] and weights [Mp, k], logical ids) and builds
# what the XLA prologue built before it (one-hot routing weights, lane broadcast, hit-list sort, hit count):
# - hit list on the scalar core from SMEM copies of the ids and the weights' bits: mark every expert with a valid route
#   (weight finite and nonzero, id in range), then one branch-free scan in ascending expert id, the order the stable
#   argsort gave;
# - routing weights in VMEM: gw[m, e] = sum_j w[m, j] * (ids[m, j] == e) over valid routes (one [Mp, E] tile), and per
#   hit expert its column gw[:, e] (lane-masked sum; only one route per (row, expert) is nonzero, so every sum is exact).
# The expert loop is the packed kernel's (same DMAs minus the gw record, same per-expert compute), so the output bits
# are the same.


def _kernel_routed(ids_s, wb_s, x_ref, ids_ref, tw_ref, w_hbm, s_hbm, out_ref, wv, sv, gw, acc, hit, mark, *rest,
                   slots, fs, k, nch, act, bd2=False):
    if bd2:
        xbd, hbd, sem = rest
    else:
        (sem,) = rest
        xbd = hbd = None
    e_tot = gw.shape[1]
    n_routes = ids_s.shape[0]

    def clear(i, c):
        mark[i] = 0
        return c

    lax.fori_loop(0, e_tot, clear, 0, unroll=8)

    def mark_route(i, c):
        e = ids_s[i]
        b = wb_s[i]
        ok = (((b & 0x7FFFFFFF) != 0) & ((b & 0x7F800000) != 0x7F800000) & (e >= 0) & (e < e_tot))
        mark[jnp.where(ok, e, e_tot)] = 1  # slot e_tot is a sink for invalid routes
        return c

    lax.fori_loop(0, n_routes, mark_route, 0, unroll=4)

    def scan(i, n):
        hit[n] = i
        return n + mark[i]

    nh = lax.fori_loop(0, e_tot, scan, jnp.int32(0), unroll=8)

    def copies(t):
        slot = t % slots
        e = hit[t]
        return (pltpu.make_async_copy(w_hbm.at[e], wv.at[slot], sem.at[slot, 0]),
                pltpu.make_async_copy(s_hbm.at[e], sv.at[slot], sem.at[slot, 1]))

    for i in range(slots - 1):
        @pl.when(i < nh)
        def _():
            for c in copies(i):
                c.start()

    acc[...] = jnp.zeros_like(acc)
    x = x_ref[...]
    mp = x.shape[0]
    ids = ids_ref[...]
    tw = tw_ref[...]
    valid = (jnp.abs(tw) < jnp.inf) & (tw != 0)
    lanes = lax.broadcasted_iota(jnp.int32, (mp, e_tot), 1)
    g = jnp.zeros((mp, e_tot), jnp.float32)
    for j in range(ids.shape[1]):
        g = g + jnp.where((ids[:, j:j + 1] == lanes) & valid[:, j:j + 1], tw[:, j:j + 1], 0.0)
    gw[...] = g
    if bd2:
        _fill_bd(x, xbd, hbd, k)

    def body(t, carry):
        @pl.when(t + slots - 1 < nh)
        def _():
            for c in copies(t + slots - 1):
                c.start()
        e = hit[t]
        gcol = jnp.sum(jnp.where(lanes == e, gw[...], 0.0), axis=1, keepdims=True)
        for c in copies(t):
            c.wait()
        slot = t % slots
        _expert(x, wv.at[slot], sv.at[slot], gcol, acc, xbd, hbd, fs=fs, k=k, nch=nch, act=act, bd2=bd2)
        return carry

    lax.fori_loop(0, nh, body, 0)
    out_ref[...] = acc[...].astype(out_ref.dtype)


def tp_dense_moe_routed(x, ids, tw, W, S, *, fs, slots=3, act="silu", bd2=False, interpret=False):
    """tp_dense_moe_packed with the routing prologue inside: x [Mp, K] bf16; ids int32 [Mp, k] logical expert ids;
    tw f32 [Mp, k] routing weights (rows past the real tokens carry weight 0); W, S as tp_dense_moe_packed.
    Same output bits as tp_dense_moe_packed on the gw / hit / nhit the XLA prologue builds."""
    mp, k = x.shape
    e, rows, f2 = W.shape
    assert ids.shape == tw.shape and ids.shape[0] == mp, (ids.shape, tw.shape, x.shape)
    nch = (rows - k) // fs
    bd2 = bool(bd2) and mp % 8 == 0 and (k // QB) % 2 == 0 and fs // QB >= 2
    bd_scratch = [pltpu.VMEM((k // QB // 2, 2 * mp, 2 * QB), x.dtype),
                  pltpu.VMEM((2 * mp, 2 * QB), x.dtype)] if bd2 else []
    n = nch * f2
    ids = ids.astype(jnp.int32)
    tw = tw.astype(jnp.float32)
    ids_s = ids.reshape(-1)
    wb_s = lax.bitcast_convert_type(tw, jnp.int32).reshape(-1)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    kern = functools.partial(_kernel_routed, slots=slots, fs=fs, k=k, nch=nch, act=act, bd2=bd2)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return pl.pallas_call(
        kern, **extra,
        out_shape=jax.ShapeDtypeStruct((mp, n), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[vm, vm, vm, hbm, hbm],
            out_specs=vm,
            scratch_shapes=[
                pltpu.VMEM((slots, rows, f2), W.dtype),
                pltpu.VMEM((slots, S.shape[1], f2), jnp.float32),
                pltpu.VMEM((mp, e), jnp.float32),
                pltpu.VMEM((mp, n), jnp.float32),
                pltpu.SMEM((e,), jnp.int32),
                pltpu.SMEM((e + 1,), jnp.int32),
                *bd_scratch,
                pltpu.SemaphoreType.DMA((slots, 2)),
            ]),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 << 20),
        name=f"tp_dense_moe_routed{'_bd2' if bd2 else ''}-e{e}-m{mp}-fs{fs}",
    )(ids_s, wb_s, x, ids, tw, W, S)



def routed_experts(x, topk_weights, topk_ids, W, S, *, fs, act="silu", bd2=False, fused_prologue=False,
                   row_align=8, interpret=False):
    """One rank's TP-slice partial [T, H] of the routed experts for all T tokens. x [T, H]; topk_* [T, k] with
    LOGICAL expert ids; W, S the packed records (pack). fused_prologue: the kernel builds the hit list and the routing
    weights itself (tp_dense_moe_routed) instead of the XLA prologue below; same output bits."""
    t, _ = x.shape
    e = W.shape[0]
    mp = -(-t // row_align) * row_align
    ids = topk_ids.astype(jnp.int32)
    if fused_prologue:
        tw = topk_weights.astype(jnp.float32)
        if mp != t:  # padded rows route with weight 0
            ids = jnp.pad(ids, ((0, mp - t), (0, 0)))
            tw = jnp.pad(tw, ((0, mp - t), (0, 0)))
            x = jnp.pad(x, ((0, mp - t), (0, 0)))
        out = tp_dense_moe_routed(x, ids, tw, W, S, fs=fs, act=act, bd2=bd2, interpret=interpret)
        return out[:t]
    tw = jnp.where(jnp.isfinite(topk_weights), topk_weights, 0).astype(jnp.float32)
    oh = (ids[:, :, None] == jnp.arange(e, dtype=jnp.int32)[None, None, :]) & (tw != 0)[:, :, None]
    gw = jnp.sum(jnp.where(oh, tw[:, :, None], 0.0), axis=1)  # [T, E]
    hitmask = jnp.any(oh, axis=(0, 1))  # [E]
    hit = jnp.argsort(jnp.logical_not(hitmask), stable=True).astype(jnp.int32)
    nhit = jnp.sum(hitmask.astype(jnp.int32)).reshape(1)
    gw = jnp.pad(gw, ((0, mp - t), (0, 0))).T  # [E, Mp]
    gw = jnp.broadcast_to(gw[:, :, None], (e, mp, 128))
    xp = jnp.pad(x, ((0, mp - t), (0, 0)))
    out = tp_dense_moe_packed(xp, gw, W, S, hit, nhit, fs=fs, act=act, bd2=bd2, interpret=interpret)
    return out[:t]


def reference(x, gw, w1, s1, w2, s2, hit, nhit, act="silu"):
    fs = w1.shape[2] // 2
    out = jnp.zeros((x.shape[0], w2.shape[2]), jnp.float32)
    for t in range(int(nhit[0])):
        e = int(hit[t])
        w1d = (w1[e].astype(jnp.float32).reshape(-1, QB, 2 * fs) * s1[e][:, None, :]).reshape(-1, 2 * fs)
        w2d = (w2[e].astype(jnp.float32).reshape(-1, QB, w2.shape[2]) * s2[e][:, None, :]).reshape(fs, -1)
        g = x.astype(jnp.float32) @ w1d
        h = _act(g, fs, act) * gw[e][:, 0:1]
        out = out + h.astype(jnp.bfloat16).astype(jnp.float32) @ w2d
    return out
