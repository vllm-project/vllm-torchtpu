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

    def dot(self, j0, tiles, x, out_ref):
        for i, chunks in enumerate(tiles):
            j = j0 + i
            self._cp(j).wait()
            s = j % self.depth
            for r0, k, c0, w in chunks:
                y = jnp.dot(x, self.buf[s, r0:r0 + k, :w], preferred_element_type=F32)
                out_ref[:, pl.ds(c0, w)] = y.astype(out_ref.dtype)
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
