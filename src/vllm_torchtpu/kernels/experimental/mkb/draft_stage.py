# SPDX-License-Identifier: Apache-2.0
"""F1 draft stage building blocks (levers/poststep/FOLD_PLAN.md section 4 F1): Pallas versions of the DSpark draft
step's XLA math, each meant to be bitwise to the served op on TPU, so the whole draft step can run as one
pallas_call with a continuous weight stream.

This module holds the standalone probe calls (one pallas_call per piece). post_c16 swaps them in piece by piece
(cases post_c16_dpk_<piece>) and mb --pairs compares the draft logits / tokens with the XLA draft (post_c16_draft).
The CPU interpreter only checks the composition; bits are a TPU question.

Pieces (names used by post_c16 `pk`):
  mm    whole-K bf16 GEMM per N tile (f32 acc, bf16 out): qkv / o / gate_up / down
  lmh   the draft lm_head (x @ w.T, w [vs, h]) as whole-K tiles of w rows
  norm  Gemma RMSNorm (f32, hoisted weight) and the fused residual add + norm
  qkn   per-head q / k norms
  rope  partial NeoX rope (first rope_dim dims)
  act   SwiGLU-OAI with clamp (ref_act ops) / act16 (act_bf16 op-by-op rounding)
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32, BF16 = jnp.float32, jnp.bfloat16
VMEM_LIMIT = 100 * 1024 * 1024


def _params():
    return pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT)


# ---- whole-K GEMM ----

def _dot_body(x_ref, w_ref, o_ref, *, trans):
    x = x_ref[...]
    if trans:
        y = lax.dot_general(x, w_ref[...], (((1,), (1,)), ((), ())), preferred_element_type=F32)
    else:
        y = jnp.dot(x, w_ref[...], preferred_element_type=F32)
    o_ref[...] = y.astype(o_ref.dtype)


def dot_wk(x, w, *, tn, trans=False, interpret=False):
    """x [t, K] bf16 @ w [K, N] (trans: w [N, K], x @ w.T) -> [t, N] bf16; each N tile is one whole-K dot."""
    t, k = x.shape
    n = w.shape[0] if trans else w.shape[1]
    tn = min(tn, n)
    if trans:
        wspec = pl.BlockSpec((tn, k), lambda j: (j, 0))
    else:
        wspec = pl.BlockSpec((k, tn), lambda j: (0, j))
    return pl.pallas_call(
        functools.partial(_dot_body, trans=trans),
        out_shape=jax.ShapeDtypeStruct((t, n), x.dtype),
        grid=(pl.cdiv(n, tn),),
        in_specs=[pl.BlockSpec((t, k), lambda j: (0, 0)), wspec],
        out_specs=pl.BlockSpec((t, tn), lambda j: (0, j)),
        compiler_params=_params(), interpret=interpret,
        name=f"ds_dot_wk-t{t}-k{k}-n{n}-tn{tn}{'-T' if trans else ''}",
    )(x, w)


# ---- norms ----

def _norm_body(x_ref, w_ref, o_ref, *, eps):
    xf = x_ref[...].astype(F32)
    o_ref[...] = (xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps) * w_ref[...]).astype(o_ref.dtype)


def gnorm(x, w, *, eps, interpret=False):
    """Gemma RMSNorm over the last dim (hoisted f32 weight w [D]); x [..., D] (leading dims flattened to rows)."""
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    out = pl.pallas_call(
        functools.partial(_norm_body, eps=float(eps)),
        out_shape=jax.ShapeDtypeStruct(x2.shape, x.dtype), in_specs=[vm, vm], out_specs=vm,
        compiler_params=_params(), interpret=interpret, name=f"ds_norm-r{x2.shape[0]}-d{shp[-1]}",
    )(x2, w.reshape(1, -1).astype(F32))
    return out.reshape(shp)


def _add_norm_body(xa_ref, res_ref, w_ref, o_ref, r_ref, *, eps):
    r = (xa_ref[...].astype(F32) + res_ref[...].astype(F32)).astype(r_ref.dtype)
    r_ref[...] = r
    rf = r.astype(F32)
    o_ref[...] = (rf * lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + eps) * w_ref[...]).astype(o_ref.dtype)


def add_norm(xa, res, w, *, eps, interpret=False):
    """(gemma_norm(bf16(xa + res)), bf16(xa + res))."""
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    sd = jax.ShapeDtypeStruct(xa.shape, xa.dtype)
    return pl.pallas_call(
        functools.partial(_add_norm_body, eps=float(eps)),
        out_shape=(sd, sd), in_specs=[vm, vm, vm], out_specs=(vm, vm),
        compiler_params=_params(), interpret=interpret, name=f"ds_add_norm-r{xa.shape[0]}",
    )(xa, res, w.reshape(1, -1).astype(F32))


# ---- rope ----

def _rope_body(x_ref, c_ref, s_ref, o_ref, *, rd):
    x = x_ref[...]
    xf = x.astype(F32)
    half = rd // 2
    lane = lax.broadcasted_iota(jnp.int32, xf.shape, 1)
    # partner: lanes [0, half) take x[lane + half], lanes [half, rd) take x[lane - half]
    fwd = pltpu.roll(xf, xf.shape[1] - half, 1)     # fwd[l] = x[l + half]
    bwd = pltpu.roll(xf, half, 1)                    # bwd[l] = x[l - half]
    c, s = c_ref[...].astype(F32), s_ref[...].astype(F32)
    lo = xf * c - fwd * s                            # x1 cos - x2 sin
    hi = xf * c + bwd * s                            # x2 cos + x1 sin (x2 = this lane, x1 = bwd)
    out = jnp.where(lane < half, lo, hi).astype(x.dtype)
    o_ref[...] = jnp.where(lane < rd, out, x)


def rope(x, cs, *, interpret=False):
    """post_c16.rope: x [T, H, D], cs [T, rd] (cos | sin) bf16."""
    t, h, d = x.shape
    rd = cs.shape[-1]
    half = rd // 2
    x2 = x.reshape(t * h, d)
    pad = lambda a: jnp.pad(a, ((0, 0), (0, d - a.shape[1])))
    cos = jnp.repeat(pad(jnp.concatenate([cs[:, :half], cs[:, :half]], 1)), h, axis=0)
    sin = jnp.repeat(pad(jnp.concatenate([cs[:, half:], cs[:, half:]], 1)), h, axis=0)
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    out = pl.pallas_call(
        functools.partial(_rope_body, rd=rd),
        out_shape=jax.ShapeDtypeStruct(x2.shape, x.dtype), in_specs=[vm, vm, vm], out_specs=vm,
        compiler_params=_params(), interpret=interpret, name=f"ds_rope-r{t * h}",
    )(x2, cos, sin)
    return out.reshape(t, h, d)


# ---- activation ----

def _act_body(y_ref, o_ref, *, swiglu, op16):
    from vllm_torchtpu.kernels.experimental.mkb import dense_stage
    y = y_ref[...]
    o_ref[...] = (dense_stage.act_bf16(y, *swiglu) if op16 else dense_stage.ref_act(y, *swiglu)).astype(o_ref.dtype)


def act(y, swiglu, *, op16=False, interpret=False):
    t, n2 = y.shape
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_act_body, swiglu=tuple(swiglu), op16=op16),
        out_shape=jax.ShapeDtypeStruct((t, n2 // 2), y.dtype), in_specs=[vm], out_specs=vm,
        compiler_params=_params(), interpret=interpret, name=f"ds_act-r{t}{'-16' if op16 else ''}",
    )(y)


# ---- v0 segment kernel: one draft layer boundary per call, weights streamed through per-matrix VMEM rings ----
#
# pre : emb -> AR -> res; norm(res, nw_in) -> qkv = h @ wqkv
# mid : o = a @ wo -> AR -> add_norm(post) -> gu -> act -> d -> AR -> add_norm(in of next layer) -> next = h @ wnext
#       (wnext = next layer's wqkv, or the lm_head [vs, h] (trans) for the last layer, after the final norm)
# Every weight is read once as [K, tn] (or [tn, K]) tiles. Each matrix has its own ring of `slots` tiles; all rings
# are primed at kernel entry, so the next matrices' first tiles land while the AR / norms run, and a ring slot is
# refilled as soon as its tile is consumed. The ARs run the served TP all-reduce body (dense_stage.ar_parts).

class _Ring:
    def __init__(self, src, buf, sems, *, tn, n, trans):
        self.src, self.buf, self.sems, self.tn, self.n, self.trans = src, buf, sems, tn, n, trans
        self.slots = buf.shape[0]
        self.tiles = -(-n // tn)

    def _width(self, i):
        return min(self.tn, self.n - i * self.tn)

    def _copy(self, i):
        s, w = i % self.slots, self._width(i)
        if len(self.src.shape) == 3:                       # pre-tiled [tiles, K, tn]: one contiguous DMA per tile
            src, dst = self.src.at[i], self.buf.at[s]
        elif self.trans:
            src, dst = self.src.at[pl.ds(i * self.tn, w), :], self.buf.at[s, pl.ds(0, w), :]
        else:
            src, dst = self.src.at[:, pl.ds(i * self.tn, w)], self.buf.at[s, :, pl.ds(0, w)]
        return pltpu.make_async_copy(src, dst, self.sems.at[s])

    def prime(self):
        for i in range(min(self.slots, self.tiles)):
            self._copy(i).start()

    def dot(self, x, out_ref, col0=0):
        """out_ref[:, col0 + tile cols] = bf16(x @ tile) for every tile, in order (one whole-K dot per tile)."""
        for i in range(self.tiles):
            self._copy(i).wait()
            s, w = i % self.slots, self._width(i)
            if self.trans:
                y = lax.dot_general(x, self.buf[s, :w, :], (((1,), (1,)), ((), ())), preferred_element_type=F32)
            else:
                y = jnp.dot(x, self.buf[s, :, :w], preferred_element_type=F32)
            out_ref[:, pl.ds(col0 + i * self.tn, w)] = y.astype(out_ref.dtype)
            if i + self.slots < self.tiles:
                self._copy(i + self.slots).start()


def _norm_rows(r, w, eps):
    rf = r.astype(F32)
    return rf * lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + eps) * w


def _seg_body(rank_ref, tab_ref, *refs, kind, arp, hier, eps, swiglu, rings_cfg):
    from vllm_torchtpu.kernels.experimental.mkb import dense_stage, stage
    nw = len(rings_cfg)
    if kind == "pre":
        (x_in, nw_in, *ws), rest = refs[:2 + nw], refs[2 + nw:]
        res_in = nw_post = None
    else:
        (x_in, res_in, nw_post, nw_in, *ws), rest = refs[:4 + nw], refs[4 + nw:]
    res_out, y_out = rest[0], rest[1]
    bufs, sems = rest[2:2 + nw], rest[2 + nw:2 + 2 * nw]
    xa_v, s_v, gu_v, act_v = rest[2 + 2 * nw:]
    rings = [_Ring(w, b, s, **c) for w, b, s, c in zip(ws, bufs, sems, rings_cfg)]
    for r in rings:
        r.prime()
    lead = (rank_ref, tab_ref) if hier else (rank_ref,)

    def ar(src, dst):
        stage.run(arp.kern, [src], [dst], arp.scratch, lead=lead)

    if kind == "pre":
        ar(x_in, res_out)                                                   # res = AR(emb)
        h = _norm_rows(res_out[...], nw_in[...], eps).astype(BF16)
        rings[0].dot(h, y_out)                                              # qkv
        return
    r_o, r_gu, r_d, r_nx = rings
    r_o.dot(x_in[...], xa_v)                                                # o partial
    ar(xa_v, s_v)                                                           # o AR
    r = (s_v[...].astype(F32) + res_in[...].astype(F32)).astype(BF16)
    res_out[...] = r
    h2 = _norm_rows(r, nw_post[...], eps).astype(BF16)
    r_gu.dot(h2, gu_v)
    act_v[...] = dense_stage.ref_act(gu_v[...], *swiglu).astype(BF16)
    r_d.dot(act_v[...], xa_v)                                               # down partial
    ar(xa_v, s_v)                                                           # down AR
    r = (s_v[...].astype(F32) + res_out[...].astype(F32)).astype(BF16)
    res_out[...] = r
    h = _norm_rows(r, nw_in[...], eps).astype(BF16)
    r_nx.dot(h, y_out)                                                      # next qkv / lm_head logits


def seg_call(kind, *, rows, h, n, ar_mode, eps, swiglu, x_in, res=None, nw_post=None, nw_in, wo=None, wgu=None,
             wd=None, wnext, next_trans=False, rank, tab, tn=None, slots=None, interpret=False):
    """One v0 segment per rank (inside shard_map). rows padded to 16. Returns (res [rows, h], y [rows, N_next])."""
    tn = dict(dict(o=1024, gu=512, d=1024, qkv=256, lmh=1024), **(tn or {}))
    slots = dict(dict(o=3, gu=3, d=3, qkv=3, lmh=3), **(slots or {}))
    from vllm_torchtpu.kernels.experimental.mkb import dense_stage
    arp = dense_stage.ar_parts(rows, h, n, ar_mode)
    hier = ar_mode != "flat"
    nk = "lmh" if next_trans else "qkv"
    if kind == "pre":
        mats = [(nk, wnext, next_trans)]
    else:
        mats = [("o", wo, False), ("gu", wgu, False), ("d", wd, False), (nk, wnext, next_trans)]
    rings_cfg, scratch_bufs = [], []
    for nm, w, tr in mats:
        if w.ndim == 3:                                     # pre-tiled [tiles, K, tn]
            k, nn, t_ = w.shape[1], w.shape[0] * w.shape[2], w.shape[2]
            rings_cfg.append(dict(tn=t_, n=nn, trans=False))
            scratch_bufs.append(pltpu.VMEM((slots[nm], k, t_), w.dtype))
            continue
        k, nn = (w.shape[1], w.shape[0]) if tr else w.shape
        t_ = min(tn[nm], nn)
        rings_cfg.append(dict(tn=t_, n=nn, trans=tr))
        scratch_bufs.append(pltpu.VMEM((slots[nm],) + ((t_, k) if tr else (k, t_)), w.dtype))
    sems = [pltpu.SemaphoreType.DMA((slots[nm],)) for nm, _, _ in mats]
    nnext = wnext.shape[0] if next_trans else (wnext.shape[0] * wnext.shape[2] if wnext.ndim == 3 else wnext.shape[1])
    ff2 = (wgu.shape[0] * wgu.shape[2] if wgu.ndim == 3 else wgu.shape[1]) if wgu is not None else 256
    scratch = scratch_bufs + sems + [pltpu.VMEM((rows, h), BF16), pltpu.VMEM((rows, h), BF16),
                                     pltpu.VMEM((rows, ff2), BF16), pltpu.VMEM((rows, ff2 // 2), BF16)]
    vm, anyspec = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pl.ANY)
    f32row = lambda v: v.reshape(1, h).astype(F32)
    if kind == "pre":
        ins, specs = [x_in, f32row(nw_in), wnext], [vm, vm, anyspec]
    else:
        ins = [x_in, res, f32row(nw_post), f32row(nw_in), wo, wgu, wd, wnext]
        specs = [vm] * 4 + [anyspec] * 4
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return pl.pallas_call(
        functools.partial(_seg_body, kind=kind, arp=arp, hier=hier, eps=float(eps), swiglu=tuple(swiglu),
                          rings_cfg=tuple(rings_cfg)),
        **extra,
        out_shape=(jax.ShapeDtypeStruct((rows, h), BF16), jax.ShapeDtypeStruct((rows, nnext), BF16)),
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2, grid=(1,), in_specs=specs,
                                               out_specs=(vm, vm), scratch_shapes=scratch),
        compiler_params=pltpu.CompilerParams(collective_id=arp.collective_id, vmem_limit_bytes=62 << 20),
        name=f"ds_seg_{kind}-r{rows}-{ar_mode}{'-lmh' if next_trans else ''}",
    )(rank.reshape(1).astype(jnp.int32), jnp.asarray(tab, jnp.int32), *ins)


# ---- v1 segment kernel: one uniform ring over a pre-tiled weight stream ----
#
# A segment's weights are one HBM array [tiles, SLOT_K, SLOT_N] in consumer order (load-time layout). A matrix
# [K, N] with K | SLOT_K is stored as tiles of SLOT_K // K column chunks [K, SLOT_N] stacked along rows; the lm_head
# [vs, h] is stored transposed ([h, vs] column tiles). `depth` tiles are always in flight: when a tile is consumed
# the tile `depth` places later is issued, so the next matrices' tiles land while an AR runs.

SLOT_K, SLOT_N = 6144, 512


def matrix_plan(k, n):
    """Tiles of a [k, n] matrix: list of tiles, each a list of chunks (row0, k, col0, width)."""
    cpt = SLOT_K // k
    assert cpt * k == SLOT_K, (k, SLOT_K)
    tiles, col = [], 0
    while col < n:
        chunks = []
        for c in range(cpt):
            if col >= n:
                break
            w = min(SLOT_N, n - col)
            chunks.append((c * k, k, col, w))
            col += w
        tiles.append(chunks)
    return tiles


def seg_plan(kind, *, h, q, ff, nnext):
    """[(matrix name, tiles)] in stream order."""
    nx = [("next", matrix_plan(h, nnext))]
    if kind == "pre":
        return nx
    return [("o", matrix_plan(q, h)), ("gu", matrix_plan(h, 2 * ff)), ("d", matrix_plan(ff, h))] + nx


def seg_tiles(kind, *, h, q, ff, nnext):
    return sum(len(t) for _, t in seg_plan(kind, h=h, q=q, ff=ff, nnext=nnext))


class _Stream:
    def __init__(self, src, buf, sems, total):
        self.src, self.buf, self.sems, self.total = src, buf, sems, total
        self.depth = buf.shape[0]

    def _cp(self, j):
        s = j % self.depth
        return pltpu.make_async_copy(self.src.at[j], self.buf.at[s], self.sems.at[s])

    def prime(self):
        for j in range(min(self.depth, self.total)):
            self._cp(j).start()

    def dot(self, j0, tiles, x, out_ref, emit=None):
        """emit(c0, w, y): stores a chunk's f32 product in place of out_ref[:, c0:c0 + w] = y (rounded)."""
        for i, chunks in enumerate(tiles):
            j = j0 + i
            self._cp(j).wait()
            s = j % self.depth
            for r0, k, c0, w in chunks:
                y = jnp.dot(x, self.buf[s, r0:r0 + k, :w], preferred_element_type=F32)
                if emit is None:
                    out_ref[:, pl.ds(c0, w)] = y.astype(out_ref.dtype)
                else:
                    emit(c0, w, y)
            if j + self.depth < self.total:
                self._cp(j + self.depth).start()
        return j0 + len(tiles)

    def dot_acc(self, j0, tiles, x, acc_ref, first):
        """As dot, accumulating x @ tile into the f32 acc_ref (first: overwrite) - one K block of a K-split matrix."""
        for i, chunks in enumerate(tiles):
            j = j0 + i
            self._cp(j).wait()
            s = j % self.depth
            for r0, k, c0, w in chunks:
                y = jnp.dot(x, self.buf[s, r0:r0 + k, :w], preferred_element_type=F32)
                if first:
                    acc_ref[:, pl.ds(c0, w)] = y
                else:
                    acc_ref[:, pl.ds(c0, w)] += y
            if j + self.depth < self.total:
                self._cp(j + self.depth).start()
        return j0 + len(tiles)


def _seg2_body(rank_ref, tab_ref, *refs, kind, arp, hier, eps, swiglu, plan, total):
    from vllm_torchtpu.kernels.experimental.mkb import dense_stage, stage
    if kind == "pre":
        x_in, nw_in, wt, res_out, y_out, buf, sems, xa_v, s_v, gu_v, act_v = refs
    else:
        x_in, res_in, nw_post, nw_in, wt, res_out, y_out, buf, sems, xa_v, s_v, gu_v, act_v = refs
    st = _Stream(wt, buf, sems, total)
    st.prime()
    lead = (rank_ref, tab_ref) if hier else (rank_ref,)
    tl = dict(plan)

    def ar(src, dst):
        stage.run(arp.kern, [src], [dst], arp.scratch, lead=lead)

    if kind == "pre":
        ar(x_in, res_out)
        st.dot(0, tl["next"], _norm_rows(res_out[...], nw_in[...], eps).astype(BF16), y_out)
        return
    j = st.dot(0, tl["o"], x_in[...], xa_v)
    ar(xa_v, s_v)
    r = (s_v[...].astype(F32) + res_in[...].astype(F32)).astype(BF16)
    res_out[...] = r
    j = st.dot(j, tl["gu"], _norm_rows(r, nw_post[...], eps).astype(BF16), gu_v)
    act_v[...] = dense_stage.ref_act(gu_v[...], *swiglu).astype(BF16)
    j = st.dot(j, tl["d"], act_v[...], xa_v)
    ar(xa_v, s_v)
    r = (s_v[...].astype(F32) + res_out[...].astype(F32)).astype(BF16)
    res_out[...] = r
    st.dot(j, tl["next"], _norm_rows(r, nw_in[...], eps).astype(BF16), y_out)


def seg2_call(kind, *, rows, h, q, ff, nnext, n, ar_mode, eps, swiglu, x_in, wt, res=None, nw_post=None, nw_in,
              rank, tab, depth=6, interpret=False):
    """v1 segment per rank: wt [tiles, SLOT_K, SLOT_N] bf16 pre-tiled (seg_plan order). Returns (res, y [rows, nnext])."""
    from vllm_torchtpu.kernels.experimental.mkb import dense_stage
    plan = seg_plan(kind, h=h, q=q, ff=ff, nnext=nnext)
    total = sum(len(t) for _, t in plan)
    assert wt.shape == (total, SLOT_K, SLOT_N), (wt.shape, total)
    arp = dense_stage.ar_parts(rows, h, n, ar_mode)
    hier = ar_mode != "flat"
    scratch = [pltpu.VMEM((depth, SLOT_K, SLOT_N), wt.dtype), pltpu.SemaphoreType.DMA((depth,)),
               pltpu.VMEM((rows, h), BF16), pltpu.VMEM((rows, h), BF16),
               pltpu.VMEM((rows, 2 * ff), BF16), pltpu.VMEM((rows, ff), BF16)]
    vm, anyspec = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pl.ANY)
    f32row = lambda v: v.reshape(1, h).astype(F32)
    if kind == "pre":
        ins, specs = [x_in, f32row(nw_in), wt], [vm, vm, anyspec]
    else:
        ins, specs = [x_in, res, f32row(nw_post), f32row(nw_in), wt], [vm] * 4 + [anyspec]
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return pl.pallas_call(
        functools.partial(_seg2_body, kind=kind, arp=arp, hier=hier, eps=float(eps), swiglu=tuple(swiglu),
                          plan=tuple((nm, tuple(tuple(c) for c in t)) for nm, t in plan), total=total),
        **extra,
        out_shape=(jax.ShapeDtypeStruct((rows, h), BF16), jax.ShapeDtypeStruct((rows, nnext), BF16)),
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2, grid=(1,), in_specs=specs,
                                               out_specs=(vm, vm), scratch_shapes=scratch),
        compiler_params=pltpu.CompilerParams(collective_id=arp.collective_id, vmem_limit_bytes=62 << 20),
        name=f"ds_seg2_{kind}-r{rows}-{ar_mode}-n{nnext}",
    )(rank.reshape(1).astype(jnp.int32), jnp.asarray(tab, jnp.int32), *ins)


# ---- in-kernel DCP-pair q all-gather (head_group.all_gather(q, dim=1) over (r, r ^ 1)) ----

def pair_gather(me, q_ref, qall_ref, bar_sem, send_sem, recv_sem, loc_sem, *, heads):
    """q_ref [T, H, D] (this rank's heads) -> qall_ref [T, 2H, D] ordered by DCP rank (r % 2): the pair's heads
    concatenated, as XLA's all-gather over the pair. Pure data movement (bits equal by construction). bar_sem: a
    REGULAR semaphore used by this collective alone (same scratch address on both ranks)."""
    peer = me ^ 1
    off = (me % 2) * heads
    pl.semaphore_signal(bar_sem, inc=1, device_id=(peer,), device_id_type=pl.DeviceIdType.MESH)
    pl.semaphore_wait(bar_sem, 1)           # the peer is in this stage: its qall_ref is live
    cp = pltpu.make_async_remote_copy(q_ref, qall_ref.at[:, pl.ds(off, heads), :], send_sem, recv_sem,
                                      device_id=(peer,), device_id_type=pl.DeviceIdType.MESH)
    cp.start()
    loc = pltpu.make_async_copy(q_ref, qall_ref.at[:, pl.ds(off, heads), :], loc_sem)   # DMA: off is 0 or H (unaligned)
    loc.start()
    loc.wait()
    cp.wait_send()
    cp.wait_recv()


# ---- F2a: the context K/V write (store_context_kv) at the head of the v2 stage ----
#
# Served (models/minimax_m3/dspark.py store_context_kv, ONE_KV_WRITE + CONTEXT_KV_CAT): fc column-parallel
# [5h -> h / n] -> TP all-gather -> hidden_norm -> context_kv_weight [h, L * 2d] (each layer's own-head K | V columns
# of qkv_proj) -> per layer k_norm + rope at the context positions -> e4m3 -> cda.write_layers (halves == 1 run DMA).
# Here: fc (5 K blocks, f32 accumulation) and wkv are the first stream tiles, the gather is an in-kernel remote-copy
# round, the rows are built in VMEM and DMA'd by runs (cda.write_runs_batched's copies) into the aliased caches.
# Layer i's writes are waited for just before layer i's attention.

def ctx_plan(*, h, kfc, nfc, layers, d):
    kb = kfc // SLOT_K
    assert kb * SLOT_K == kfc, (kfc, SLOT_K)
    return [(f"fc{b}", matrix_plan(SLOT_K, nfc)) for b in range(kb)] + [("kv", matrix_plan(h, layers * 2 * d))]


def tp_gather(me, n, x_ref, out_ref, bar_sem, send_sems, recv_sems):
    """x_ref [m, w] (this rank's block) -> out_ref [n, m, w] in rank order, as XLA's / tp_all_gather_small's
    concatenation (pure data movement). bar_sem: a REGULAR semaphore owned by this round alone."""
    for step in range(1, n):
        pl.semaphore_signal(bar_sem, inc=1, device_id=(lax.rem(me + step, n),), device_id_type=pl.DeviceIdType.MESH)
    pl.semaphore_wait(bar_sem, n - 1)       # every peer is in this stage: its out_ref is live
    sends = []
    for step in range(1, n):
        cp = pltpu.make_async_remote_copy(x_ref, out_ref.at[me], send_sems.at[step], recv_sems.at[me],
                                          device_id=(lax.rem(me + step, n),), device_id_type=pl.DeviceIdType.MESH)
        cp.start()
        sends.append(cp)
    out_ref[me] = x_ref[...]
    for step in range(1, n):
        t = lax.rem(me + n - step, n)
        pltpu.make_async_copy(out_ref.at[t], out_ref.at[t], recv_sems.at[t]).wait_recv()
    for cp in sends:
        cp.wait_send()


def _run_copies(runs, rows_ref, cache_ref, sem, pieces):
    """cda.write_runs_batched's copies of one layer: rows_ref [T, 1, p, D'] (VMEM) -> cache [pages, ps, 1, p, D']."""
    n_ref, page_ref, lo_ref, hi_ref, tok0_ref = runs

    def copies(r):
        count = hi_ref[r] - lo_ref[r]
        out = []
        for size in pieces:
            off = count & ~(2 * size - 1)       # after the larger pieces
            out.append(((count & size) != 0, pltpu.make_async_copy(
                rows_ref.at[pl.ds(tok0_ref[r] + off, size)], cache_ref.at[page_ref[r], pl.ds(lo_ref[r] + off, size)],
                sem)))
        return out

    def each(method):
        def body(r, c):
            for todo, cp in copies(r):
                pl.when(todo)(getattr(cp, method))
            return c
        lax.fori_loop(0, n_ref[0], body, 0)

    return lambda: each("start"), lambda: each("wait")


def ctx_runs(seq_lens, block_tables, qsl, num_tokens, cache_shape, *, dcp, head_ranks, rank):
    """cda.write_kv's XLA preamble for a halves == 1 cache [pages, ps, 1, p, D']: the context tokens' (page, slot)
    -> token_runs (num_runs [1], page, lo, hi, tok0) for ctx_in_parent's run copies."""
    from vllm_torchtpu.layers.adapter import cp_draft_attention as cda
    from vllm_torchtpu.models.minimax_m3.kernels.msa_write import max_write_runs, token_runs
    num_pages, page_size, words = cache_shape[:3]
    assert words == 1 and cda._halves(cache_shape[1:], dcp // head_ranks) == 1, cache_shape
    max_seqs = seq_lens.shape[0]
    tables = block_tables.reshape(max_seqs, -1)
    seq, pos, valid = cda._token_layout(seq_lens, qsl, num_tokens)
    holder, slot = cda._page_slot(pos, page_size=page_size, dcp=dcp, head_ranks=head_ranks)
    mine = valid & (holder == rank % head_ranks)
    col = pos // page_size // dcp
    page = jnp.where(mine, cda._token_pages(tables, seq, col), num_pages)
    n, rp, lo, hi, t0 = token_runs(page.astype(jnp.int32), slot.astype(jnp.int32), num_pages,
                                   max_write_runs(num_tokens, max_seqs, page_size))
    return n.reshape(1), rp, lo, hi, t0


def ctx_stream(wfc, wkv):
    """ctx_plan's tiles: wfc [5h, h / n] (this rank's fc columns) in SLOT_K row blocks, then wkv [h, L * 2d]."""
    kb = wfc.shape[0] // SLOT_K
    return jnp.concatenate([pretile(wfc[b * SLOT_K:(b + 1) * SLOT_K]) for b in range(kb)] + [pretile(wkv)], 0)


def ctx_tiles(*, h, kfc, nfc, layers, d):
    return sum(len(t) for _, t in ctx_plan(h=h, kfc=kfc, nfc=nfc, layers=layers, d=d))


def ctx_in_parent(st, j, tl, me, *, n, layers, d, rd, eps, kb, aux, hn, kn, ccos, csin, runs, caches, pieces,
                  scr, k_scale=None, v_scale=None):
    """The context K/V write. scr = (acc [tc, nfc] f32, part [tc, nfc] bf16, gat [n, tc, nfc] bf16, ctx [tc, h] bf16,
    kv [tc, L * 2d] bf16, rows [L, tc, 1, p, D'] cache dtype, bar REGULAR, send DMA (n,), recv DMA (n,),
    wsem DMA (L,)). Returns (next stream index, per-layer write waits)."""
    acc, part, gat, ctx, kv, rows, bar, send, recv, wsem = scr
    nfc = part.shape[1]
    for b in range(kb):
        j = st.dot_acc(j, tl[f"fc{b}"], aux[:, b * SLOT_K:(b + 1) * SLOT_K], acc, b == 0)
    part[...] = acc[...].astype(BF16)
    tp_gather(me, n, part, gat, bar, send, recv)
    for r in range(n):
        ctx[:, r * nfc:(r + 1) * nfc] = gat[r]
    j = st.dot(j, tl["kv"], _norm_rows(ctx[...], hn[...], eps).astype(BF16), kv)
    c, s = ccos[...], csin[...]
    dt = rows.dtype
    lim = float(jnp.finfo(dt).max)

    def q8(x, scale):
        x = x.astype(F32)
        if scale is not None:
            x = x / scale
        return jnp.clip(x, -lim, lim).astype(dt)

    waits = []
    rows[...] = jnp.zeros(rows.shape, dt)
    for i in range(layers):
        k = _rope_vals(_norm_rows(kv[:, 2 * i * d:(2 * i + 1) * d], kn[i:i + 1, :], eps).astype(BF16), c, s, rd)
        rows[i, :, 0, 0, :] = q8(k, k_scale)
        rows[i, :, 0, 1, :] = q8(kv[:, (2 * i + 1) * d:(2 * i + 2) * d], v_scale)
        start, wait = _run_copies(runs, rows.at[i], caches[i], wsem.at[i], pieces)
        start()
        waits.append(wait)
    return j, waits


def blocks_writer(out_ref, ybuf, blk, nb, vs):
    """`_Stream.dot`'s emit for logits laid out as out_ref [blk, rows_padded, vocab_padded]: row r * blk + i of the
    [rows, vs] product goes to [i, r] (the vocab pad -inf, the row pad 0, written here). ybuf: [rows, 128] f32 (a
    strided row load needs a 128-lane base, so each chunk goes through it in 128-lane slabs)."""
    _, rp, vp = out_ref.shape
    if rp > nb:
        out_ref[:, nb:, :] = jnp.zeros((blk, rp - nb, vp), out_ref.dtype)
    if vp > vs:
        out_ref[:, :nb, vs:] = jnp.full((blk, nb, vp - vs), -jnp.inf, out_ref.dtype)

    def emit(c0, w, y):
        for l0 in range(0, w, 128):
            lw = min(128, w - l0)
            ybuf[:, :lw] = y[:, l0:l0 + lw]
            for i in range(blk):
                rows_i = ybuf[pl.ds(i, nb, stride=blk), :]
                out_ref[i, 0:nb, pl.ds(c0 + l0, lw)] = rows_i[:, :lw].astype(out_ref.dtype)

    return emit


# ---- v2: the whole draft layer stack (+ lm_head) in one kernel ----
#
# One pre-tiled stream for the step: qkv_0, then per layer (o, gu, d, next) with next = qkv_{i+1} or the lm_head.
# Per layer, between the qkv and the o tiles: q / k norm + rope (per head), the DCP-pair q all-gather, the served
# draft attention body (attend_in_parent) and the served pair merge body (block_parts) — the stream keeps going
# under all of it. Collectives: AR = the call barrier (collective_id); pair gather and pair merge each own a REGULAR
# semaphore. Markov stays a separate call.

def full_plan(*, layers, h, q, ff, qkv, vs):
    plan = [("qkv0", matrix_plan(h, qkv))]
    for i in range(layers):
        nx = (h, vs) if i == layers - 1 else (h, qkv)
        plan += [(f"o{i}", matrix_plan(q, h)), (f"gu{i}", matrix_plan(h, 2 * ff)), (f"d{i}", matrix_plan(ff, h)),
                 (f"nx{i}", matrix_plan(*nx))]
    return plan


def full_tiles(**kw):
    return sum(len(t) for _, t in full_plan(**kw))


def _rope_vals(x, c, s, rd):
    """post_c16.rope on one head's rows: x [T, D] bf16, c / s [T, D] f32 = (cos|cos|0..), (sin|sin|0..)."""
    xf = x.astype(F32)
    half = rd // 2
    lane = lax.broadcasted_iota(jnp.int32, xf.shape, 1)
    fwd = pltpu.roll(xf, xf.shape[1] - half, 1)
    bwd = pltpu.roll(xf, half, 1)
    out = jnp.where(lane < half, xf * c - fwd * s, xf * c + bwd * s).astype(x.dtype)
    return jnp.where(lane < rd, out, x)


def _full_body(rank_ref, tab_ref, meta_ref, pages, blocks, clens, qlens, qstarts, *refs, layers, t, hq, d, rd, eps,
               swiglu, arp, hier, ag, mparts, plan, total, nreq, emb_reduced, ctx=None, early_pages=False,
               blocks_out=None):
    from vllm_torchtpu.kernels.collectives import pair_lse_merge as plm
    from vllm_torchtpu.kernels.experimental.mkb import dense_stage, layer as mkl, stage
    from vllm_torchtpu.layers.adapter import cp_draft_attention as cda
    if ctx is not None:     # F2a: run scalars, then ctx inputs after kn; caches written through
        runs, refs = refs[:5], refs[5:]
    emb, cos2, sin2, nw_in, nw_post, qn, kn = refs[:7]
    refs = refs[7:]
    if ctx is not None:
        aux, hn, ccos, csin = refs[:4]
        refs = refs[4:]
    wt = refs[0]
    caches = refs[1:1 + layers]
    logits = refs[1 + layers]
    refs = refs[2 + layers:]
    (buf, sems, res_v, xa_v, s_v, gu_v, act_v, qkv_v, a_v, q_v, k_v, v_v, qall_v, att_v, lse_v, o_v,
     pg_bar, pg_send, pg_recv, mg_bar, pg_loc) = refs[:21]
    rest = refs[21:]
    if blocks_out is not None:
        ybuf, rest = rest[0], rest[1:]
    if ctx is not None:
        ctx_scr, rest = rest[:10], rest[10:]
    att_scr, mg_scr = rest[:6], rest[6:]
    scal = (pages, blocks, clens, qlens, qstarts)
    if early_pages:     # layer 0's first attention pages, ahead of the weight ring
        cda.start_first_pages(ag, nreq, scal, caches[0], att_scr)
    st = _Stream(wt, buf, sems, total)
    st.prime()
    lead = (rank_ref, tab_ref) if hier else (rank_ref,)
    me = rank_ref[0]
    tl = dict(plan)

    def ar(src, dst):
        stage.run(arp.kern, [src], [dst], arp.scratch, lead=lead)

    def nrm(x, w):
        return _norm_rows(x, w, eps).astype(BF16)

    emit = None if blocks_out is None else blocks_writer(logits, ybuf, *blocks_out)
    waits = [None] * layers
    j = 0
    if ctx is not None:
        j, waits = ctx_in_parent(st, j, tl, me, n=ctx["n"], layers=layers, d=d, rd=rd, eps=eps, kb=ctx["kb"], aux=aux,
                                 hn=hn, kn=kn, ccos=ccos, csin=csin, runs=runs, caches=caches, pieces=ctx["pieces"],
                                 scr=ctx_scr, k_scale=ctx["k_scale"], v_scale=ctx["v_scale"])
    a_v[...] = jnp.zeros(a_v.shape, a_v.dtype)
    if emb_reduced:     # the served embedding (already all-reduced over its distinct rows)
        res_v[...] = emb[...]
    else:
        ar(emb, res_v)
    j = st.dot(j, tl["qkv0"], nrm(res_v[...], nw_in[0:1, :]), qkv_v)
    c, s = cos2[...], sin2[...]
    for i in range(layers):
        for hh in range(hq):
            x = qkv_v[0:t, hh * d:(hh + 1) * d]
            q_v[:, hh, :] = _rope_vals(nrm(x, qn[i:i + 1, :]), c, s, rd)
        k_v[...] = _rope_vals(nrm(qkv_v[0:t, hq * d:(hq + 1) * d], kn[i:i + 1, :]), c, s, rd)
        v_v[...] = qkv_v[0:t, (hq + 1) * d:(hq + 2) * d]
        pair_gather(me, q_v, qall_v, pg_bar, pg_send, pg_recv, pg_loc, heads=hq)
        if waits[i] is not None:
            waits[i]()          # this layer's context K/V is in the cache
        cda.attend_in_parent(ag, nreq, scal, qall_v, caches[i], att_v, lse_v, scratch=att_scr,
                             pages_started=early_pages)
        if early_pages and i + 1 < layers:      # the next layer's first pages, under this layer's tail
            cda.start_first_pages(ag, nreq, scal, caches[i + 1], att_scr)
        with mkl.barrier(plm, mg_bar):
            mparts.kern(meta_ref, att_v, lse_v, q_v, k_v, v_v, o_v, *mg_scr)
        for hh in range(hq):
            a_v[0:t, hh * d:(hh + 1) * d] = o_v[:, hh, :]
        j = st.dot(j, tl[f"o{i}"], a_v[...], xa_v)
        ar(xa_v, s_v)
        r = (s_v[...].astype(F32) + res_v[...].astype(F32)).astype(BF16)
        res_v[...] = r
        j = st.dot(j, tl[f"gu{i}"], nrm(r, nw_post[i:i + 1, :]), gu_v)
        act_v[...] = dense_stage.ref_act(gu_v[...], *swiglu).astype(BF16)
        j = st.dot(j, tl[f"d{i}"], act_v[...], xa_v)
        ar(xa_v, s_v)
        r = (s_v[...].astype(F32) + res_v[...].astype(F32)).astype(BF16)
        res_v[...] = r
        last = i == layers - 1
        j = st.dot(j, tl[f"nx{i}"], nrm(r, nw_in[i + 1:i + 2, :]), logits if last else qkv_v,
                   emit=emit if last else None)


def full_call(*, t, rows, h, hq, d, ff, vs, n, layers, ar_mode, eps, swiglu, rd, emb, cos2, sin2, nw_in, nw_post,
              qn, kn, wt, caches, meta, scalars, num_cols, window, sm_scale, rank, tab, depth=6, block=7,
              emb_reduced=False, attend_opt=frozenset({"pagemask", "pf3"}), dcp=2, head_ranks=2, k_scale=None,
              v_scale=None, ctx=None, early_pages=None, blocks_out=None):
    """v2 per rank: the draft layers + lm_head in one call. emb [rows, h] (pre-AR), cos2 / sin2 [t, d] f32,
    nw_in [layers + 1, h] f32 (last = final norm), nw_post [layers, h], qn / kn [layers, d], wt [tiles, SLOT_K,
    SLOT_N], caches: layers paged e4m3 caches, meta i32 [2] (peer, dcp rank), scalars: window_scalars' 5 arrays.
    Returns logits [rows, vs] bf16.

    ctx (F2a, optional): dict(aux [tc, 5h] bf16 (the target's aux hidden states), hn [h] (hidden_norm, hoisted),
    ccos / csin [tc, d] f32 (context positions), runs = (num_runs [1], page, lo, hi, tok0) of the context tokens'
    cache slots (cda.write_kv's layout + token_runs)). wt then starts with ctx_plan's tiles (fc K blocks, wkv); the
    caches are written through (plain HBM-pinned operands, no input_output_aliases next to remote DMA: an aliased
    operand of this collective call gets an XLA copy in and out, 2 x 640 MiB per step; mkb c32_layer.hbm_caches).

    blocks_out (optional): (requests R) - logits come out as [block, padded_rows(R), padded_vocab(vs)], row
    r * block + i of [rows, vs] at [i, r, :vs], the vocab pad -inf and the row pad 0: the layout the fast Markov
    kernel reads (markov_argmax(..., rows=R)).

    early_pages (default: on without ctx): each layer's first attention page copies start as soon as the previous
    layer's attention has released its buffers (layer 0's at entry), not after its q gather. Same bits."""
    from vllm_torchtpu.kernels.collectives import pair_lse_merge as plm
    from vllm_torchtpu.kernels.experimental.mkb import dense_stage
    from vllm_torchtpu.layers.adapter import cp_draft_attention as cda
    q = hq * d
    qkv = q + 2 * d
    plan = full_plan(layers=layers, h=h, q=q, ff=ff, qkv=qkv, vs=vs)
    cfg = None
    if ctx is not None:
        aux = ctx["aux"]
        tc, kfc = aux.shape
        nfc = h // n
        plan = ctx_plan(h=h, kfc=kfc, nfc=nfc, layers=layers, d=d) + plan
        ps = caches[0].shape[1]
        longest = min(ps, tc)
        cfg = dict(n=n, kb=kfc // SLOT_K, pieces=tuple(1 << b for b in reversed(range(longest.bit_length()))),
                   k_scale=k_scale, v_scale=v_scale)
    if early_pages is None:
        early_pages = ctx is None
    assert ctx is None or not early_pages, "early_pages needs ctx=None: the context K/V write must land first"
    total = sum(len(x) for _, x in plan)
    assert wt.shape == (total, SLOT_K, SLOT_N), (wt.shape, total)
    nreq = scalars[2].shape[0]          # cache_lens [R]: the padded request count of the bucket
    arp = dense_stage.ar_parts(rows, h, n, ar_mode)
    ag = cda.attend_geom((t, 2 * hq, d), BF16, caches[0].shape, caches[0].dtype, num_cols, max_query_len=block,
                         dcp=dcp, head_ranks=head_ranks, sliding_window=window, sm_scale=sm_scale, k_scale=k_scale,
                         v_scale=v_scale, opt=attend_opt)
    mparts = plm.block_parts((t, 2 * hq, d), BF16, nreq, block, sm_scale, False, k_scale, v_scale,
                             caches[0].dtype)
    scratch = [pltpu.VMEM((depth, SLOT_K, SLOT_N), wt.dtype), pltpu.SemaphoreType.DMA((depth,)),
               pltpu.VMEM((rows, h), BF16), pltpu.VMEM((rows, h), BF16), pltpu.VMEM((rows, h), BF16),
               pltpu.VMEM((rows, 2 * ff), BF16), pltpu.VMEM((rows, ff), BF16), pltpu.VMEM((rows, qkv), BF16),
               pltpu.VMEM((rows, q), BF16), pltpu.VMEM((t, hq, d), BF16), pltpu.VMEM((t, d), BF16),
               pltpu.VMEM((t, d), BF16), pltpu.VMEM((t, 2 * hq, d), BF16), pltpu.VMEM((t, 2 * hq, d), BF16),
               pltpu.VMEM((nreq, 1, block * 2 * hq), F32), pltpu.VMEM((t, hq, d), BF16),
               pltpu.SemaphoreType.REGULAR, pltpu.SemaphoreType.DMA(()), pltpu.SemaphoreType.DMA(()),
               pltpu.SemaphoreType.REGULAR, pltpu.SemaphoreType.DMA(())]
    out_shape = jax.ShapeDtypeStruct((rows, vs), BF16)
    if blocks_out is not None:
        from vllm_torchtpu.kernels.collectives import markov_argmax
        assert blocks_out * block <= rows, (blocks_out, block, rows)
        out_shape = jax.ShapeDtypeStruct(
            (block, markov_argmax.padded_rows(blocks_out), markov_argmax.padded_vocab(vs)), BF16)
        scratch.append(pltpu.VMEM((rows, 128), F32))
        blocks_out = (block, int(blocks_out), vs)
    if ctx is not None:
        cshape = caches[0].shape
        scratch += [pltpu.VMEM((tc, nfc), F32), pltpu.VMEM((tc, nfc), BF16), pltpu.VMEM((n, tc, nfc), BF16),
                    pltpu.VMEM((tc, h), BF16), pltpu.VMEM((tc, layers * 2 * d), BF16),
                    pltpu.VMEM((layers, tc, 1, cshape[3], cshape[4]), caches[0].dtype),
                    pltpu.SemaphoreType.REGULAR, pltpu.SemaphoreType.DMA((n,)), pltpu.SemaphoreType.DMA((n,)),
                    pltpu.SemaphoreType.DMA((layers,))]
    scratch += list(cda.attend_scratch(ag)) + list(mparts.scratch)
    vm, anyspec = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pl.ANY)
    ins = [emb, cos2, sin2, nw_in.astype(F32), nw_post.astype(F32), qn.astype(F32), kn.astype(F32)]
    if ctx is not None:
        ins += [aux, ctx["hn"].reshape(1, h).astype(F32), ctx["ccos"], ctx["csin"]]
    ins += [wt, *caches]
    specs = [vm] * (len(ins) - 1 - layers) + [anyspec] * (1 + layers)
    sc = [rank.reshape(1).astype(jnp.int32), jnp.asarray(tab, jnp.int32), meta.reshape(2).astype(jnp.int32),
          *[x.astype(jnp.int32) for x in scalars]]
    if ctx is not None:
        nr, page, lo, hi, tok0 = ctx["runs"]
        sc += [nr.reshape(1).astype(jnp.int32), page.astype(jnp.int32), lo.astype(jnp.int32), hi.astype(jnp.int32),
               tok0.astype(jnp.int32)]
        # write-through: pin to HBM so XLA never stages a (read-only to it) cache in a temporary
        ins = ins[:-layers] + [pltpu.with_memory_space_constraint(c, pltpu.HBM) for c in caches]
    return pl.pallas_call(
        functools.partial(_full_body, layers=layers, t=t, hq=hq, d=d, rd=rd, eps=float(eps), swiglu=tuple(swiglu),
                          arp=arp, hier=ar_mode != "flat", ag=ag, mparts=mparts,
                          plan=tuple((nm, tuple(tuple(c) for c in x)) for nm, x in plan), total=total, nreq=nreq,
                          emb_reduced=bool(emb_reduced), ctx=cfg, early_pages=early_pages, blocks_out=blocks_out),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=len(sc), grid=(1,), in_specs=specs,
                                               out_specs=vm, scratch_shapes=scratch),
        compiler_params=pltpu.CompilerParams(collective_id=arp.collective_id, vmem_limit_bytes=62 << 20,
                                             disable_bounds_checks=True),
        name=f"ds_full-t{t}-{ar_mode}{'-ctx' if ctx is not None else ''}",
    )(*sc, *ins)


def pretile(w, *, trans=False):
    """[K, N] (or [N, K] with trans, e.g. the lm_head [vs, h]) -> matrix_plan tiles [tiles, SLOT_K, SLOT_N] (zero
    padded): the load-time layout of the stream. XLA ops; a served loader would run this once."""
    if trans:
        w = w.T
    k, n = w.shape
    cpt = SLOT_K // k
    span = cpt * SLOT_N
    tiles = -(-n // span)
    wp = jnp.pad(w, ((0, 0), (0, tiles * span - n)))
    return wp.reshape(k, tiles, cpt, SLOT_N).transpose(1, 2, 0, 3).reshape(tiles, cpt * k, SLOT_N)


def full_stream(wqkv, wo, wgu, wd, lm_head):
    """The full_plan stream from per-layer weight lists (wqkv[i] [h, qkv], wo [q, h], wgu [h, 2ff], wd [ff, h]) and
    the lm_head [vs, h]."""
    layers = len(wo)
    parts = [pretile(wqkv[0])]
    for i in range(layers):
        nx = pretile(lm_head, trans=True) if i == layers - 1 else pretile(wqkv[i + 1])
        parts += [pretile(wo[i]), pretile(wgu[i]), pretile(wd[i]), nx]
    return jnp.concatenate(parts, 0)
