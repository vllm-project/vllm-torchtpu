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
"""The served (unfused) MiniMax-M3 decode MoE block in JAX, per rank under shard_map: the oracle Kernel A is
tested against and the 'served' arm of its microbench.

Each stage is what the served torch path lowers to at decode (T <= 48): the Pallas tp_all_reduce
(TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS), ir_ops' tpu fused_add_rms_norm with the hoisted Gemma weight, the f32
GateLinear matmul, select_experts with TPU_MOE_ROUTER_TOPK_VALUES (router_topk.select_values), the MXFP8 shared
expert (MiniMaxM3Mxfp8LinearMethod.apply small-row path + SiluAndMulWithClamp.forward_native), the TP-dense
routed experts (moe_tp_dense.tp_dense_routed), the runner's shared + routed and the final all-reduce.

S5 stack (17f0947e8d): the served all-reduce takes the recursive-halving kernel (tp_all_reduce_rh) on buckets of
at least TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS rows when that flag is set; pass ``rh=(layout table, mode, parts,
min_rows)`` to reproduce it. Kernel A keeps the flat RS+AG protocol (rank-order f32 sum, one bf16 rounding):
bitwise with the flat served path, within 1 bf16 ulp per element of the RH path (a different summation tree),
so tests compare against an RH reference with a tolerance. TPU_MOE_TP_DENSE_FUSED_PROLOGUE (S5) builds the same
hit list and routing weights inside the TP-dense kernel with the same output bits, so the unfused prologue here
stands for both.
"""

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.collectives import tp_all_reduce
from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier
from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh
from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import tp_dense_moe_packed
from vllm_torchtpu.kernels.router_topk import select_values

BF16, F32 = jnp.bfloat16, jnp.float32


def tp_dense_routed(x, topk_weights, topk_ids, w, s, *, fs, act, bd2, interpret=False):
    """layers/adapter/moe_tp_dense.tp_dense_routed with BD2 as an argument."""
    t, _ = x.shape
    e = w.shape[0]
    mp = -(-t // 8) * 8
    ids = topk_ids.astype(jnp.int32)
    tw = jnp.where(jnp.isfinite(topk_weights), topk_weights, 0).astype(F32)
    oh = (ids[:, :, None] == jnp.arange(e, dtype=jnp.int32)[None, None, :]) & (tw != 0)[:, :, None]
    gw = jnp.sum(jnp.where(oh, tw[:, :, None], 0.0), axis=1)
    hitmask = jnp.any(oh, axis=(0, 1))
    hit = jnp.argsort(jnp.logical_not(hitmask), stable=True).astype(jnp.int32)
    nhit = jnp.sum(hitmask.astype(jnp.int32)).reshape(1)
    gw = jnp.pad(gw, ((0, mp - t), (0, 0))).T
    gw = jnp.broadcast_to(gw[:, :, None], (e, mp, 128))
    xp = jnp.pad(x, ((0, mp - t), (0, 0)))
    return tp_dense_moe_packed(xp, gw, w, s, hit, nhit, fs=fs, act=act, bd2=bd2, interpret=interpret)[:t]


def router(xn, gate_w, bias, *, topk, routed_scale, gate_ek, router_prec, row_mask=None, interpret=False):
    """(topk_weights bf16 [T, k], ids int32 [T, k], logits f32) as select_experts computes them."""
    prec = lax.Precision.HIGHEST if router_prec == "f32" else None
    w = gate_w.T if gate_ek else gate_w
    logits = jnp.dot(xn.astype(F32), w, precision=prec, preferred_element_type=F32)
    scores = jax.nn.sigmoid(logits)
    choice = scores + bias.reshape(1, -1).astype(F32)
    vals, ids = select_values(choice, scores, topk, interpret=interpret)
    tot = vals[:, 0:1]
    for j in range(1, topk):
        tot = tot + vals[:, j:j + 1]
    tw = vals / jnp.maximum(tot, 1e-20) * routed_scale
    tw = tw.astype(BF16)
    if row_mask is not None:
        tw = jnp.where(row_mask.reshape(-1, 1) != 0, tw, jnp.zeros_like(tw))
    return tw, ids, logits


def shared_expert(xn, sh_w1, sh_s1, sh_w2, sh_s2):
    gu = jnp.dot(xn, sh_w1.astype(BF16), preferred_element_type=F32).astype(BF16) * sh_s1.reshape(1, -1).astype(BF16)
    d = gu.shape[1] // 2
    gate = jnp.minimum(gu[:, :d], jnp.asarray(7.0, BF16))
    up = jnp.clip(gu[:, d:], jnp.asarray(-7.0, BF16), jnp.asarray(7.0, BF16))
    a = gate * jax.nn.sigmoid(gate * jnp.asarray(1.702, BF16)) * (up + jnp.asarray(1.0, BF16))
    return jnp.dot(a, sh_w2.astype(BF16), preferred_element_type=F32).astype(BF16) * sh_s2.reshape(1, -1).astype(BF16)


def all_reduce(x, rank, n, direct_rows=8, rh=None, hier=None):
    """The served TP all-reduce: tp_all_reduce_rh when ``rh = (tab, mode, parts, min_rows)`` covers the rows
    (pallas_all_reduce.rh_applies without the byte-cap extension), else the two-level kernel when
    ``hier = (tab, mode, min_rows, max_rows)`` covers them (TPU_TP_PALLAS_ALL_REDUCE_HIER_{ROWS,MIN_ROWS,MODE};
    c16 S10: 32..64 rows, full), else the flat kernel. pallas_all_reduce routes the two-level kernel first where both
    ranges hold within its byte cap, which this reference does not model: pass ranges that do not overlap."""
    rows, hidden = x.shape
    if rh is not None:
        tab, mode, parts, min_rows = rh
        if n == 8 and 0 < min_rows <= rows and tp_all_reduce_rh.supported(rows, hidden):
            return tp_all_reduce_rh.all_reduce(x, rank, tab, mode, parts)
    if hier is not None:
        tab, mode, min_rows, max_rows = hier
        if n == 8 and min_rows <= rows <= max_rows and _hier_ok(rows, hidden, n, direct_rows):
            return tp_all_reduce_hier.all_reduce(x, rank, tab, direct_rows, mode)
    return tp_all_reduce.all_reduce(x, rank, n, direct_rows)


def _hier_ok(rows, hidden, n, direct_rows):
    """pallas_all_reduce.hier_applies_ar's layout test."""
    if tp_all_reduce.direct_ok(rows, hidden, n, direct_rows):
        return tp_all_reduce_hier.supported(rows, hidden)
    _, m, w = tp_all_reduce.view_shape(rows, hidden, n)
    return tp_all_reduce_hier.supported(m, w)


def moe_block(x_attn, residual, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, tw, ts, rank, row_mask=None, *,
              n, topk=4, routed_scale=2.0, eps=1e-6, bd2=False, gate_ek=True, router_prec="bf16",
              act="swigluoai", direct_rows=8, rh=None, hier=None, debug=False, interpret=False):
    """Same contract as kernel.mega_moe."""
    t = x_attn.shape[0]
    mp = -(-t // 8) * 8
    # The served AR sees the bucket's rows (a multiple of 8); pad like the kernel does.
    xa = jnp.pad(x_attn, ((0, mp - t), (0, 0))) if mp != t else x_attn
    y = all_reduce(xa, rank, n, direct_rows, rh, hier)[:t]
    rn = (y.astype(F32) + residual.astype(F32)).astype(BF16)
    rf = rn.astype(F32)
    var = jnp.mean(rf * rf, axis=-1, keepdims=True)
    xn = (rf * lax.rsqrt(var + eps) * norm_w.reshape(1, -1).astype(F32)).astype(BF16)
    w, ids, _ = router(xn, gate_w, bias, topk=topk, routed_scale=routed_scale, gate_ek=gate_ek,
                       router_prec=router_prec, row_mask=row_mask, interpret=interpret)
    sh = shared_expert(xn, sh_w1, sh_s1, sh_w2, sh_s2)
    routed = tp_dense_routed(xn, w, ids, tw, ts, fs=tw.shape[2] // 2, act=act, bd2=bd2, interpret=interpret)
    part = sh + routed
    part = jnp.pad(part, ((0, mp - t), (0, 0))) if mp != t else part
    out = all_reduce(part, rank, n, direct_rows, rh, hier)[:t]
    if debug:
        e = gate_w.shape[0] if gate_ek else gate_w.shape[1]
        oh = ids[:, :, None] == jnp.arange(e)[None, None, :]
        g = jnp.sum(jnp.where(oh, w.astype(F32)[:, :, None], 0.0), axis=1)
        return out, rn, (xn, g, sh, routed)
    return out, rn
