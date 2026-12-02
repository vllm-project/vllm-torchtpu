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
"""Kernel A: the whole post-attention MoE block of a MiniMax-M3 decode layer in one Pallas call per rank.

Per rank (call under shard_map over the 1-D TP mesh of n ranks), for T <= 48 rows:

  1. all-reduce of the o_proj partial (reduce-scatter of n column chunks + all-gather, f32 sum in rank order,
     one bf16 rounding: the bits of kernels/collectives/tp_all_reduce);
  2. residual add rounded to bf16 (the new residual) and Gemma RMSNorm in f32 (ir_ops' tpu fused_add_rms_norm);
  3. router: f32 logits, sigmoid, + correction bias, top-k by k passes of row max (ties to the lowest expert id,
     kernels/router_topk._select_values_kernel), weights = picked sigmoid scores renormalized, times
     routed_scale, rounded to bf16 (select_experts with TPU_MOE_TOPK_WEIGHTS_FLOAT32 off);
  4. the shared expert's TP slice: e4m3 per-channel gate_up / down (bf16(x @ bf16(w)) * power-of-two scale) and
     SwiGLU-OAI with clamp, rounded to bf16 after every op as SiluAndMulWithClamp.forward_native;
  5. the routed experts on this rank's 1/n slice of every expert (moe_tp_dense_fp4 packed records): one weight
     stream over the hit experts in ascending id order, dense over the T rows, f32 accumulator (the
     tp_dense_moe_packed body, bd2 option);
  6. bf16(shared + routed) all-reduced like 1. Returns (that sum, the new residual).

The residual, the normed rows, the routing table and the accumulator stay in VMEM. The router and shared-expert
weights are DMAed from HBM at entry, under the first all-reduce; the expert stream starts right after the router.

Not bitwise vs the unfused XLA composition (see the tests): the f32 RMSNorm mean, the router and shared-expert
matmuls (MXU accumulation order), sigmoid, the 4-way weight sum and the bf16 activation chain of the shared expert
(XLA may keep excess precision across its bf16 ops). Bitwise: both all-reduces, the residual, the top-k tie rule
and the routed-expert body given the same normed rows and weights.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4.kernel import QB, _act

BF16, F32 = jnp.bfloat16, jnp.float32
COLLECTIVE_ID = 0
ROW_ALIGN = 8
# 48 rows covers the c16 decode buckets (4, 8, 24, 40, 48). VMEM (vmem_bytes, MiniMax-M3.1-Flash TP8 shapes, 3
# expert slots): 24.8 MiB at T=32, 25.9 at 40, 26.9 at 48 (bd2: 25.6 / 26.8 / 28.1); the limit is used + 12 MiB.
MAX_ROWS = 48
_MESH = pl.DeviceIdType.MESH
# kernels/router_topk.NEG / layers/core/rowmax_topk.NEG
_NEG = -3.0e38
_E4M3_MAX = 448.0
MUTATIONS = ("tie_high", "no_scale", "no_mask", "shared_off", "gcol_stale")
# Shared-expert matmul blocks: gate_up contracts SHARED_CK rows of H per dot, down writes SHARED_CN columns.
SHARED_CK = 1024
SHARED_CN = 1536


def _chunk(total: int, want: int) -> int:
    """The largest divisor of total that is <= want and a multiple of 128 (total itself if none)."""
    for c in range(min(want, total), 127, -128):
        if total % c == 0 and c % 128 == 0:
            return c
    return total


def padded_rows(t: int) -> int:
    return -(-t // ROW_ALIGN) * ROW_ALIGN


def supported(t: int, h: int, n: int) -> bool:
    return 0 < t <= MAX_ROWS and h % (n * 128) == 0 and h % (2 * QB) == 0


def _nbytes(shape, dtype) -> int:
    d = jnp.dtype(dtype)
    bits = 4 if d.name.startswith("float4") else 8 * d.itemsize
    return math.prod(shape) * bits // 8


def vmem_bytes(mp, h, e, n, is2, rows, srows, f2, slots, bd2, gate_dtype=F32, w_dtype=jnp.float4_e2m1fn,
               sw_dtype=jnp.float8_e4m3fn) -> int:
    cw = h // n
    b = 0
    b += 4 * _nbytes((mp, h), BF16)  # 2 inputs, 2 outputs
    b += 2 * (_nbytes((n, mp, cw), BF16) + _nbytes((mp, cw), BF16))  # receive slots, reduced chunks
    b += 3 * _nbytes((mp, h), BF16)  # AR1 result, normed rows, shared + routed
    b += _nbytes((e, h), gate_dtype) + _nbytes((h, is2), sw_dtype) + _nbytes((is2 // 2, h), sw_dtype)
    b += _nbytes((mp, e), F32) + _nbytes((mp, h), F32)  # routing table, accumulator
    b += slots * _nbytes((mp, 128), F32)  # routing-weight columns
    b += slots * (_nbytes((rows, f2), w_dtype) + _nbytes((srows, f2), F32))
    if bd2:
        b += _nbytes((h // QB // 2, 2 * mp, 2 * QB), BF16) + _nbytes((2 * mp, 2 * QB), BF16)
    return b


def _kernel(rank_ref, xa_ref, res_ref, nw_ref, bias_ref, mask_ref, s1_ref, s2_ref,
            gate_hbm, w1s_hbm, w2s_hbm, w_hbm, s_hbm,
            out_ref, resout_ref, *rest,
            n, e, topk, fs, k, nch, slots, eps, routed_scale, gate_ek, router_prec, bd2, debug, mutate,
            act):
    if debug:
        dbg_xn, dbg_g, dbg_sh, dbg_rt = rest[:4]
        rest = rest[4:]
    (recv1, red1, y1, recv2, red2, part, xn_v, gate_v, w1s_v, w2s_v, g_v, gcol_v, acc, wv, sv,
     hit_s, nh_s, *rest) = rest
    if bd2:
        xbd, hbd, *rest = rest
    (ar1_sems, ar2_sems, wsem, esem) = rest
    me = rank_ref[0]
    mp, h = xa_ref.shape
    cw = h // n
    f2 = 2 * fs

    # Router and shared-expert weights: DMA at entry, under the first all-reduce.
    gate_cp = pltpu.make_async_copy(gate_hbm, gate_v, wsem.at[0])
    w1s_cp = pltpu.make_async_copy(w1s_hbm, w1s_v, wsem.at[1])
    w2s_cp = pltpu.make_async_copy(w2s_hbm, w2s_v, wsem.at[2])
    gate_cp.start()
    w1s_cp.start()
    w2s_cp.start()

    barrier = pltpu.get_barrier_semaphore()
    for d in range(n):
        pl.semaphore_signal(barrier, inc=1, device_id=(d,), device_id_type=_MESH)
    pl.semaphore_wait(barrier, n)

    def chunk(ref, t):
        return ref.at[:, pl.ds(pl.multiple_of(t * cw, cw), cw)]

    def all_reduce(src, recv, red, dst, sems):
        """tp_all_reduce's protocol on src [mp, h] (a VMEM ref) into dst; returns the sends to wait."""
        rs_send, rs_recv, ag_send, ag_recv = (sems.at[i] for i in range(4))

        def send_all(src_of, target, send_sem, recv_sem):
            out = []
            for step in range(1, n):
                t = lax.rem(me + step, n)
                c = pltpu.make_async_remote_copy(src_of(t), target, send_sem.at[step], recv_sem.at[me],
                                                 device_id=(t,), device_id_type=_MESH)
                c.start()
                out.append(c)
            return out

        def recv_all(dst_of, recv_sem):
            for step in range(1, n):
                t = lax.rem(me + n - step, n)
                pltpu.make_async_copy(dst_of(t), dst_of(t), recv_sem.at[t]).wait_recv()

        sends = send_all(lambda t: chunk(src, t), recv.at[me], rs_send, rs_recv)
        recv[me] = src[:, pl.ds(pl.multiple_of(me * cw, cw), cw)]
        recv_all(lambda t: recv.at[t], rs_recv)
        a = recv[0].astype(F32)
        for s_ in range(1, n):
            a = a + recv[s_].astype(F32)
        red[...] = a.astype(BF16)
        dst[:, pl.ds(pl.multiple_of(me * cw, cw), cw)] = red[...]
        sends += send_all(lambda t: red, chunk(dst, me), ag_send, ag_recv)
        recv_all(lambda t: chunk(dst, t), ag_recv)
        return sends

    # 1. all-reduce of the o_proj partial.
    sends = all_reduce(xa_ref, recv1, red1, y1, ar1_sems)

    # 2. residual add (rounded) + Gemma RMSNorm in f32.
    rn = (y1[...].astype(F32) + res_ref[...].astype(F32)).astype(BF16)
    resout_ref[...] = rn
    rf = rn.astype(F32)
    var = jnp.mean(rf * rf, axis=-1, keepdims=True)
    xn = ((rf * lax.rsqrt(var + eps)) * nw_ref[...]).astype(BF16)
    xn_v[...] = xn

    # 3. router.
    gate_cp.wait()
    if router_prec == "f32":
        xg, wg, prec = xn.astype(F32), gate_v[...], lax.Precision.HIGHEST
    else:
        xg, wg, prec = xn, gate_v[...].astype(BF16), None
    dims = (((1,), (1,)), ((), ())) if gate_ek else (((1,), (0,)), ((), ()))
    logits = lax.dot_general(xg, wg, dims, precision=prec, preferred_element_type=F32)
    scores = jax.nn.sigmoid(logits)
    choice = scores + bias_ref[...]
    lane = lax.broadcasted_iota(jnp.int32, (mp, e), 1)
    cur = jnp.where(choice > _NEG, choice, _NEG)
    masked = jnp.finfo(F32).min
    picks, vals = [], []
    for _ in range(topk):
        m = jnp.max(cur, axis=1, keepdims=True)
        if mutate == "tie_high":
            idx = jnp.max(jnp.where(cur == m, lane, 0), axis=1, keepdims=True)
        else:
            idx = jnp.min(jnp.where(cur == m, lane, e - 1), axis=1, keepdims=True)
        pick = lane == idx
        vals.append(jnp.max(jnp.where(pick, scores, -jnp.inf), axis=1, keepdims=True))
        picks.append(pick)
        cur = jnp.where(pick, masked, cur)
    tot = vals[0]
    for v in vals[1:]:
        tot = tot + v
    tot = jnp.maximum(tot, 1e-20)
    scale = 1.0 if mutate == "no_scale" else routed_scale
    rowmask = mask_ref[...] if mutate != "no_mask" else jnp.ones((mp, 1), F32)
    g = jnp.zeros((mp, e), F32)
    for pick, v in zip(picks, vals):
        w = (v / tot * scale).astype(BF16).astype(F32) * rowmask
        g = jnp.where(pick, w, g)
    g_v[...] = g
    # Hit experts in ascending id order (moe_tp_dense.tp_dense_routed's stable argsort of the hit mask).
    hitrow = jnp.max(jnp.where(g != 0.0, 1, 0), axis=0, keepdims=True)  # [1, e] int32
    sub_e = lax.broadcasted_iota(jnp.int32, (e, e), 0)
    lane_e = lax.broadcasted_iota(jnp.int32, (e, e), 1)
    cnt_col = jnp.sum(jnp.where(lane_e <= sub_e, hitrow, 0), axis=1, keepdims=True)  # [e, 1] inclusive count
    hitlist = jnp.sum(jnp.where(cnt_col <= lane_e, 1, 0), axis=0, keepdims=True)  # [1, e]: k-th hit expert
    nh_s[0] = jnp.sum(hitrow)
    nh = nh_s[0]
    klane = lax.broadcasted_iota(jnp.int32, (1, e), 1)
    elane = lax.broadcasted_iota(jnp.int32, (mp, e), 1)

    def copies(t):
        slot = t % slots
        ex = hit_s[t]
        return (pltpu.make_async_copy(w_hbm.at[ex], wv.at[slot], esem.at[slot, 0]),
                pltpu.make_async_copy(s_hbm.at[ex], sv.at[slot], esem.at[slot, 1]))

    def issue(t):
        ex = jnp.sum(jnp.where(klane == t, hitlist, 0))
        hit_s[t] = ex
        for c in copies(t):
            c.start()
        # The expert's routing-weight column, taken once here (slots - 1 experts ahead of its use, under its
        # weight DMA) instead of a lane select inside the expert body. Stored lane-broadcast.
        col = jnp.sum(jnp.where(elane == ex, g_v[...], 0.0), axis=1, keepdims=True)
        gcol_v[t % slots] = jnp.broadcast_to(col, (mp, 128))

    for i in range(slots - 1):
        @pl.when(i < nh)
        def _():
            issue(i)

    # 4. shared expert (under the first expert DMAs).
    w1s_cp.wait()
    w2s_cp.wait()
    is2 = w1s_v.shape[1]
    isz = is2 // 2
    # Contract in SHARED_CK-row blocks of the e4m3 weight, as the expert body does per QB block, so each
    # block's e4m3 -> MXU conversion stays small and overlaps the next block instead of one [H, 2 Is] pass.
    ck = _chunk(h, SHARED_CK)
    gu = jnp.zeros((mp, is2), F32)
    for c0 in range(0, h, ck):
        gu = gu + jnp.dot(xn[:, c0:c0 + ck], w1s_v[c0:c0 + ck, :], preferred_element_type=F32)
    gu = gu.astype(BF16).astype(F32) * s1_ref[...]
    gu = gu.astype(BF16).astype(F32)
    r = lambda v: v.astype(BF16).astype(F32)  # noqa: E731  one bf16 rounding per torch op
    gate = jnp.minimum(gu[:, :isz], 7.0)
    up = jnp.clip(gu[:, isz:], -7.0, 7.0)
    sg = r(jax.nn.sigmoid(r(1.702 * gate)))
    a_ = r(r(gate * sg) * r(up + 1.0)).astype(BF16)
    # Down projection in SHARED_CN-lane column blocks (the full contraction per block, so the same bits as
    # one dot), each written to `part` as it lands.
    cn = _chunk(h, SHARED_CN)
    for c0 in range(0, h, cn):
        shc = jnp.dot(a_, w2s_v[:, c0:c0 + cn], preferred_element_type=F32)
        shc = (shc.astype(BF16).astype(F32) * s2_ref[:, c0:c0 + cn]).astype(BF16)
        if mutate == "shared_off":
            shc = jnp.zeros_like(shc)
        part[:, c0:c0 + cn] = shc
    if debug:
        dbg_sh[...] = part[...]

    # 5. routed experts on the TP slices (tp_dense_moe_packed body).
    acc[...] = jnp.zeros_like(acc)
    if bd2:
        xbd[...] = jnp.zeros_like(xbd)
        hbd[...] = jnp.zeros_like(hbd)
        for q in range(k // QB // 2):
            for i in range(2):
                c0 = (2 * q + i) * QB
                xbd[q, i * mp:(i + 1) * mp, i * QB:(i + 1) * QB] = xn[:, c0:c0 + QB]

    def wblock(w, r0, nb=1):
        return w[r0:r0 + nb * QB, :].astype(jnp.float8_e4m3fn)

    def body(t, carry):
        @pl.when(t + slots - 1 < nh)
        def _():
            issue(t + slots - 1)
        for c in copies(t):
            c.wait()
        slot = t % slots
        x = xn_v[...]
        w = wv.at[slot]
        s = sv.at[slot]
        gg = jnp.zeros((mp, f2), F32)
        if bd2:
            for q in range(k // QB // 2):
                rr = jnp.matmul(xbd[q], wblock(w, 2 * q * QB, 2), preferred_element_type=F32)
                gg = gg + rr[0:mp] * s[2 * q:2 * q + 1, :]
                gg = gg + rr[mp:2 * mp] * s[2 * q + 1:2 * q + 2, :]
        else:
            for kb in range(k // QB):
                blk = jnp.matmul(x[:, kb * QB:(kb + 1) * QB], wblock(w, kb * QB), preferred_element_type=F32)
                gg = gg + blk * s[kb:kb + 1, :]
        hh = _act(gg, fs, act)
        if mutate == "gcol_stale":
            gcol = gcol_v[(t + 1) % slots][:, 0:1]
        else:
            gcol = gcol_v[slot][:, 0:1]
        hh = (hh * gcol).astype(BF16)
        nkb = fs // QB
        if bd2:
            hbd[0:mp, 0:QB] = hh[:, 0:QB]
            hbd[mp:2 * mp, QB:2 * QB] = hh[:, QB:2 * QB]
            hb = hbd[...]
        for j in range(nch):
            pp = jnp.zeros((mp, f2), F32)
            if bd2:
                srow = k // QB + j * nkb
                rr = jnp.matmul(hb, wblock(w, k + j * fs, 2), preferred_element_type=F32)
                pp = pp + rr[0:mp] * s[srow:srow + 1, :]
                pp = pp + rr[mp:2 * mp] * s[srow + 1:srow + 2, :]
                for kb in range(2, nkb):
                    blk = jnp.matmul(hh[:, kb * QB:(kb + 1) * QB], wblock(w, k + j * fs + kb * QB),
                                     preferred_element_type=F32)
                    pp = pp + blk * s[srow + kb:srow + kb + 1, :]
            else:
                for kb in range(nkb):
                    r0 = k + j * fs + kb * QB
                    blk = jnp.matmul(hh[:, kb * QB:(kb + 1) * QB], wblock(w, r0), preferred_element_type=F32)
                    srow = k // QB + j * nkb + kb
                    pp = pp + blk * s[srow:srow + 1, :]
            acc[:, j * f2:(j + 1) * f2] += pp
        return carry

    lax.fori_loop(0, nh, body, 0)
    routed = acc[...].astype(BF16)
    part[...] = (part[...].astype(F32) + routed.astype(F32)).astype(BF16)
    if debug:
        dbg_xn[...] = xn
        dbg_g[...] = g
        dbg_rt[...] = routed

    # 6. all-reduce of shared + routed into the output.
    sends += all_reduce(part, recv2, red2, out_ref, ar2_sems)
    for c in sends:
        c.wait_send()


@functools.cache
def _build(n, mp, h, e, topk, is2, rows, srows, f2, slots, eps, routed_scale, gate_ek, router_prec, bd2, debug,
           mutate, act, gate_dtype, w_dtype, sw_dtype, interpret):
    fs = f2 // 2
    k = h
    nch = (rows - k) // fs
    assert nch * f2 == h, (rows, k, fs, h)
    cw = h // n
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    kern = functools.partial(
        _kernel, n=n, e=e, topk=topk, fs=fs, k=k, nch=nch, slots=slots, eps=eps, routed_scale=routed_scale,
        gate_ek=gate_ek, router_prec=router_prec, bd2=bd2, debug=debug, mutate=mutate, act=act)
    outs = [jax.ShapeDtypeStruct((mp, h), BF16), jax.ShapeDtypeStruct((mp, h), BF16)]
    if debug:
        outs += [jax.ShapeDtypeStruct((mp, h), BF16), jax.ShapeDtypeStruct((mp, e), F32),
                 jax.ShapeDtypeStruct((mp, h), BF16), jax.ShapeDtypeStruct((mp, h), BF16)]
    gate_shape = (e, h) if gate_ek else (h, e)
    scratch = [
        pltpu.VMEM((n, mp, cw), BF16), pltpu.VMEM((mp, cw), BF16), pltpu.VMEM((mp, h), BF16),  # AR1
        pltpu.VMEM((n, mp, cw), BF16), pltpu.VMEM((mp, cw), BF16), pltpu.VMEM((mp, h), BF16),  # AR2 (+ src)
        pltpu.VMEM((mp, h), BF16),  # normed rows
        pltpu.VMEM(gate_shape, gate_dtype),
        pltpu.VMEM((h, is2), sw_dtype),
        pltpu.VMEM((is2 // 2, h), sw_dtype),
        pltpu.VMEM((mp, e), F32),  # routing table
        pltpu.VMEM((slots, mp, 128), F32),  # routing-weight column per expert slot (lane-broadcast)
        pltpu.VMEM((mp, h), F32),  # routed accumulator
        pltpu.VMEM((slots, rows, f2), w_dtype),
        pltpu.VMEM((slots, srows, f2), F32),
        pltpu.SMEM((e,), jnp.int32),
        pltpu.SMEM((1,), jnp.int32),
    ]
    if bd2:
        scratch += [pltpu.VMEM((k // QB // 2, 2 * mp, 2 * QB), BF16), pltpu.VMEM((2 * mp, 2 * QB), BF16)]
    scratch += [pltpu.SemaphoreType.DMA((4, n)), pltpu.SemaphoreType.DMA((4, n)),
                pltpu.SemaphoreType.DMA((3,)), pltpu.SemaphoreType.DMA((slots, 2))]
    used = vmem_bytes(mp, h, e, n, is2, rows, srows, f2, slots, bd2, gate_dtype, w_dtype, sw_dtype)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return pl.pallas_call(
        kern, **extra,
        out_shape=tuple(outs),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem] * 7 + [hbm] * 5,
            out_specs=tuple([vmem] * len(outs)),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=min(max(used + (12 << 20), 32 << 20), 60 << 20)),
        name=f"mega_moe{'_bd2' if bd2 else ''}-m{mp}-h{h}-e{e}-fs{fs}-n{n}",
    )


def mega_moe(x_attn, residual, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, tw, ts, rank, row_mask=None, *,
             n, topk=4, routed_scale=2.0, eps=1e-6, slots=3, bd2=False, gate_ek=True, router_prec="bf16",
             act="swigluoai", debug=False, mutate=None, interpret=False):
    """Per rank, under shard_map over the TP mesh (n ranks, rank = this device's mesh index).

    x_attn [T, H] bf16: this rank's o_proj partial. residual [T, H] bf16. norm_w [H] f32: the Gemma weight + 1.
    gate_w f32 [E, H] (gate_ek, F.linear layout) or [H, E]. bias [E] f32 (e_score_correction_bias).
    sh_w1 [H, 2 Is] e4m3 (gate slice | up slice), sh_s1 [2 Is]; sh_w2 [Is, H] e4m3, sh_s2 [H] (power-of-two
    per-channel scales, any float dtype). tw [E, rows, 2 Fs] fp4, ts [E, srows, 2 Fs] f32: the packed TP slices
    (moe_tp_dense_fp4.pack). row_mask [T] (nonzero = real row) or None: rows with 0 get zero routing weights
    (token_padding.zero_routing_weights_for_padding). Returns (all-reduced shared + routed [T, H] bf16, the new
    residual [T, H] bf16), plus (normed, routing table, shared, routed) when debug."""
    t, h = x_attn.shape
    e = gate_w.shape[0] if gate_ek else gate_w.shape[1]
    mp = padded_rows(t)
    if mutate is not None and mutate not in MUTATIONS:
        raise ValueError(mutate)
    pad = ((0, mp - t), (0, 0))
    xa = jnp.pad(x_attn, pad) if mp != t else x_attn
    res = jnp.pad(residual, pad) if mp != t else residual
    if row_mask is None:
        mask = (jnp.arange(mp) < t).astype(F32).reshape(mp, 1)
    else:
        mask = jnp.pad((row_mask.reshape(-1) != 0).astype(F32), (0, mp - t)).reshape(mp, 1)
    _, rows, f2 = tw.shape
    call = _build(n, mp, h, e, topk, int(sh_w1.shape[1]), rows, int(ts.shape[1]), f2, slots, float(eps),
                  float(routed_scale), bool(gate_ek), router_prec, bool(bd2), bool(debug), mutate, act,
                  jnp.dtype(gate_w.dtype), jnp.dtype(tw.dtype), jnp.dtype(sh_w1.dtype), bool(interpret))
    outs = call(rank.reshape(1).astype(jnp.int32), xa, res, norm_w.reshape(1, h).astype(F32),
                bias.reshape(1, e).astype(F32), mask, sh_s1.reshape(1, -1).astype(F32),
                sh_s2.reshape(1, h).astype(F32), gate_w, sh_w1, sh_w2, tw, ts)
    outs = [o[:t] for o in outs]
    if debug:
        return outs[0], outs[1], tuple(outs[2:])
    return outs[0], outs[1]
