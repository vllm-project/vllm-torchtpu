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
"""`GQAModule` pure-JAX reference forward pass (`gqa_reference`)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp

from ...errors import MegakernelConfigError
from ...exec_spec import ExecSpec
from ...ops import BF16, F32, FP8, rmsnorm, rope_partial, round_bf16, to_kv_dtype
from ...pool.config import cache_exec
from .params import GQATunables


def gqa_reference(
    params: Mapping[str, Any],
    x: Any,
    state: Mapping[str, Any],
    *,
    g: Any,
    ex: ExecSpec,
    pos: Any,
    att_idx: int = 0,
    layer_idx: int | None = None,
    paged_kv: bool | None = None,
    module_name: str = "gqa",
    output_gate: bool = True,
    kv_dtype: Any = FP8,
    rope_cs: Any = None,
) -> tuple[jax.Array, dict[str, Any]]:
    """Pure-JAX multi-rank GQA forward for one attention layer (`att_idx`).

    `pos` is each row's KV index. RoPE uses each row's `(2, B, ROT // 2)` cos /
    sin in `rope_cs` when given (`GQAModule(rope_table=True)`), else `pos`.
    """
    R, B, T, NS, ctx = ex.R, ex.B, ex.T, ex.NS, ex.ctx
    a = int(att_idx)
    lyr = a if layer_idx is None else int(layer_idx)
    L = int(g.L)
    nh = int(g.NH) // R
    HD = int(g.HD)
    ROT = int(g.ROT)
    theta = float(g.theta)
    eps = float(g.eps)
    zc = bool(g.zero_centered_norm)
    use_paged_kv = cache_exec(ex).paged_kv if paged_kv is None else bool(paged_kv)
    rope_round = not ex.resolve_tiles(g).module(module_name, GQATunables).rope_fp32

    half = ROT // 2
    inv = 1.0 / (theta ** (jnp.arange(half, dtype=F32)[None, :] * 2.0 / ROT))
    xb = x[:B].astype(BF16).astype(F32)

    def _slice_sm(arr: Any) -> Any:
        if arr.ndim == 2:
            return arr
        return arr[:, lyr] if arr.shape[1] == L and lyr < arr.shape[1] else arr[:, a]

    w_att_in_all = params["att_in"]
    w_att_out_all = params["att_out"]
    w_att_in_l = w_att_in_all[:, a] if w_att_in_all.ndim == 4 else w_att_in_all
    w_att_out_l = w_att_out_all[:, a] if w_att_out_all.ndim == 4 else w_att_out_all

    in_scaled = jnp.dtype(w_att_in_all.dtype) == jnp.dtype(FP8)
    out_scaled = jnp.dtype(w_att_out_all.dtype) == jnp.dtype(FP8)
    if in_scaled and "att_in_s" not in params and "in_s" not in params:
        raise MegakernelConfigError(
            "gqa_reference: FP8 'att_in' requires 'att_in_s' or 'in_s' scale"
        )
    if out_scaled and "att_out_s" not in params and "out_s" not in params:
        raise MegakernelConfigError(
            "gqa_reference: FP8 'att_out' requires 'att_out_s' or 'out_s' scale"
        )
    att_in_s_l = (
        _slice_sm(params["att_in_s"] if "att_in_s" in params else params["in_s"])
        if in_scaled
        else None
    )
    att_out_s_l = (
        _slice_sm(params["att_out_s"] if "att_out_s" in params else params["out_s"])
        if out_scaled
        else None
    )
    qn_l = _slice_sm(params["qn"])
    kn_l = _slice_sm(params["kn"])

    kc_in = state["kc"]
    vc_in = state["vc"]
    multi_layer_kv = kc_in.ndim == 5
    kc_a = kc_in[:, a] if multi_layer_kv else kc_in
    vc_a = vc_in[:, a] if multi_layer_kv else vc_in
    if use_paged_kv:
        kc_a = to_kv_dtype(kc_a.astype(F32), kv_dtype).astype(BF16)
        vc_a = to_kv_dtype(vc_a.astype(F32), kv_dtype).astype(BF16)

    att_partials = []
    knew_ranks = []
    vnew_ranks = []
    qw = (2 if output_gate else 1) * HD
    koff = nh * qw

    for r in range(R):
        w_in = w_att_in_l[r].astype(F32)
        y = (
            round_bf16((xb @ w_in) * att_in_s_l[r])
            if att_in_s_l is not None
            else round_bf16(xb @ w_in)
        )

        qn = qn_l[r]
        kn = kn_l[r]

        qg = y[:, :koff].reshape(B, nh, qw)
        gate = qg[:, :, HD:].reshape(B, nh * HD) if output_gate else None
        q_all = []
        k_new_r = []
        v_new_r = []
        for b in range(B):
            if rope_cs is None:
                ang = pos[b].astype(F32) * inv
                cos, sin = round_bf16(jnp.cos(ang)), round_bf16(jnp.sin(ang))
            else:
                cos, sin = rope_cs[0, b : b + 1], rope_cs[1, b : b + 1]
            qb = rmsnorm(qg[b, :, :HD], qn, eps, zero_centered=zc)
            kb = rmsnorm(y[b : b + 1, koff : koff + HD], kn, eps, zero_centered=zc)
            vb = y[b : b + 1, koff + HD : koff + 2 * HD]
            qb = round_bf16(
                rope_partial(qb, cos, sin, ROT, round_intermediates=rope_round)
                * (HD**-0.5)
            )
            kb = rope_partial(kb, cos, sin, ROT, round_intermediates=rope_round)
            if use_paged_kv:
                kb = to_kv_dtype(kb, kv_dtype).astype(F32)
                vb = to_kv_dtype(vb, kv_dtype).astype(F32)
            q_all.append(qb)
            k_new_r.append(kb[0])
            v_new_r.append(vb[0])
        q_r = jnp.stack(q_all, axis=0)
        kn_r = jnp.stack(k_new_r, axis=0)
        vn_r = jnp.stack(v_new_r, axis=0)
        knew_ranks.append(kn_r)
        vnew_ranks.append(vn_r)

        mix_r = []
        for b in range(B):
            sq, tb = divmod(b, T)
            plen = pos[sq * T]
            k_cache = kc_a[r, sq].astype(F32)
            v_cache = vc_a[r, sq].astype(F32)
            idx = jnp.arange(ctx)
            scores_c = jnp.where(
                idx[None, :] < plen,
                q_r[b].astype(BF16).astype(F32) @ k_cache.T,
                -1e30,
            )
            new_k = jnp.stack(
                [knew_ranks[r][sq * T + j].astype(F32) for j in range(tb + 1)],
                axis=0,
            )
            new_v = jnp.stack(
                [vnew_ranks[r][sq * T + j].astype(F32) for j in range(tb + 1)],
                axis=0,
            )
            scores_n = q_r[b] @ new_k.T
            scores = jnp.concatenate([scores_c, scores_n], axis=-1)
            vals = jnp.concatenate([v_cache, new_v], axis=0)
            probs = jax.nn.softmax(scores, axis=-1)
            out_b = probs @ vals
            oh = round_bf16(out_b).reshape(nh * HD)
            if gate is not None:
                oh = round_bf16(oh * round_bf16(jax.nn.sigmoid(gate[b])))
            mix_r.append(oh)
        mix_r_arr = jnp.stack(mix_r, axis=0).astype(BF16).astype(F32)
        w_out = w_att_out_l[r].astype(F32)
        yo = (
            (mix_r_arr @ w_out) * att_out_s_l[r]
            if att_out_s_l is not None
            else (mix_r_arr @ w_out)
        )
        att_partials.append(yo.astype(BF16).astype(F32))

    for r in range(R):
        for s_idx in range(NS):
            b0 = s_idx * T
            kc_a = kc_a.at[r, s_idx, pos[b0] : pos[b0] + T].set(
                knew_ranks[r][b0 : b0 + T].astype(BF16)
            )
            vc_a = vc_a.at[r, s_idx, pos[b0] : pos[b0] + T].set(
                vnew_ranks[r][b0 : b0 + T].astype(BF16)
            )

    kc_out = kc_in.at[:, a].set(kc_a) if multi_layer_kv else kc_a
    vc_out = vc_in.at[:, a].set(vc_a) if multi_layer_kv else vc_a
    delta = jnp.sum(jnp.stack(att_partials, axis=0), axis=0)
    return delta, {**state, "kc": kc_out, "vc": vc_out}
