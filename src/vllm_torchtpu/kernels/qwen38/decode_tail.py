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
"""Full MTP (k = 3) decode step: the verify backbone (fast_decode), then greedy logits,
acceptance and the 3 MTP drafter passes, in the same sequence-owner shard_map.

lm_head is vocab-sharded (VOCAB_PAD / NDEV rows per device): every device scores all
rows against its shard and the per-shard (max, argmax) words are all-gathered. The
drafter is one QSA + MoE layer with its own KV cache (no indexer: it attends the
target's last QSA layer selection of the row it continues, as the served stack's shared
selection). Pass 1 writes K / V for all VERIFY rows and runs the rest on each
sequence's last accepted row; passes 2 and 3 run one row per sequence.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.qwen38 import config as C
from vllm_torchtpu.kernels.qwen38 import decode_layout as D
from vllm_torchtpu.kernels.qwen38 import fast_decode, hc_decode, layout
from vllm_torchtpu.kernels.qwen38.config import BF16, F32, FP8
from vllm_torchtpu.kernels.qwen38.decode_layout import VERIFY, Geom
from vllm_torchtpu.kernels.qwen38.gdn_decode import (
    TP_MAX_ROWS,
    stream_mm,
    stream_mm_tp,
)
from vllm_torchtpu.kernels.qwen38.layout import AX, SP_PAGE
from vllm_torchtpu.kernels.qwen38.lm_head_top1 import shard_top1
from vllm_torchtpu.kernels.qwen38.moe_decode import moe_decode
from vllm_torchtpu.kernels.qwen38.numerics import bf16, gemma_rms, mm, rope, to_fp8
from vllm_torchtpu.kernels.qwen38.qsa_decode import (
    chunk_lists,
    kv_write,
    sparse_attention,
)

K = VERIFY - 1  # draft tokens per step
VOCAB_PAD = C.NDEV * 27 * 1152  # 248832: whole lm_head_top1 tiles per shard


def _s(
    mesh: Mesh | None, shape: tuple[int, ...], dtype: jnp.dtype, spec: P
) -> jax.ShapeDtypeStruct | P:
    if mesh is None:
        return spec
    return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, spec))


def tail_weight_specs(
    mesh: Mesh | None, experts: int = C.E, canonical: bool = False
) -> dict:
    """lm_head [VOCAB_PAD, H] vocab-sharded; the drafter layer's weights stacked over a
    leading layer dim of 1 (HC, QSA, MoE as layout.weight_specs lays them out)."""
    base = layout.weight_specs(mesh, 1, experts, canonical)
    r = P()
    qsa = {
        "wq": _s(mesh, (1, C.H, C.NQ * 2 * C.HD), BF16, r),
        "wk": _s(mesh, (1, C.H, C.NKV * C.HD), BF16, r),
        "wv": _s(mesh, (1, C.H, C.NKV * C.HD), BF16, r),
        "q_norm": _s(mesh, (1, C.HD), BF16, r),
        "k_norm": _s(mesh, (1, C.HD), BF16, r),
        "wo": _s(mesh, (1, C.NQ * C.HD, C.H), BF16, r),
    }
    mtp = {
        "norm_e": _s(mesh, (C.H,), BF16, r),
        "norm_h": _s(mesh, (C.HS,), BF16, r),
        "fc_e": _s(mesh, (C.H, C.H), BF16, r),
        "fc_h": _s(mesh, (C.H, C.H), BF16, r),
        "hc": base["hc"],
        "final": base["final"],
        "qsa": qsa,
        "moe": base["moe"],
    }
    return {"lm_head": _s(mesh, (VOCAB_PAD, C.H), BF16, P(AX)), "mtp": mtp}


def tail_state_specs(
    mesh: Mesh | None, batch: int, max_len: int
) -> dict[str, jax.ShapeDtypeStruct | P]:
    """The drafter's KV cache: one QSA layer in decode_layout's owner slots."""
    D.check_max_len(max_len)
    shape = (
        1,
        C.NDEV,
        D.slots_of(batch) * max_len // SP_PAGE,
        SP_PAGE,
        1,
        C.KV_SLOTS,
        C.HD,
    )
    return {"mtp_kv": _s(mesh, shape, FP8, P(None, AX))}


def tail_input_specs(
    mesh: Mesh | None, batch: int
) -> dict[str, jax.ShapeDtypeStruct | P]:
    """accept_u [B, K]: per-draft uniforms of the synthetic acceptance; rates [K]: its
    conditional acceptance rate per draft position."""
    return {
        "accept_u": _s(mesh, (batch, K), F32, P()),
        "rates": _s(mesh, (K,), F32, P()),
    }


# Logits and acceptance


def top1(
    h: jax.Array, lm_head: jax.Array, bf16_logits: bool, dev: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Greedy token of every device's rows h [Tl, H] against the local vocab shard
    [VOCAB_PAD / NDEV, H], lowest id on ties; bf16_logits rounds the logits as served
    (f32: ties from accumulation order vanish). Returns (ids int32 [T], max logit f32
    [T]), replicated. dev int32 []: this device's index along AX."""
    hg = jax.lax.all_gather(h, AX, tiled=True)
    base = dev * lm_head.shape[0]
    m, i = shard_top1(hg, lm_head, base, C.VOCAB, bf16_logits)
    words = jnp.stack([jax.lax.bitcast_convert_type(m, jnp.int32), i], -1)
    words = jax.lax.all_gather(words, AX)  # [NDEV, T, 2]
    vals = jax.lax.bitcast_convert_type(words[..., 0], F32)
    best = jnp.max(vals, 0)
    ids = jnp.min(jnp.where(vals == best, words[..., 1], jnp.iinfo(jnp.int32).max), 0)
    return ids, best


def accept(
    draft: jax.Array,
    g: jax.Array,
    accept_u: jax.Array,
    rates: jax.Array | None,
    n_cap: jax.Array | None = None,
    forced: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """draft [B, K] verified drafts, g [B, VERIFY] target greedy tokens. rates None:
    greedy (draft j accepted iff it equals g[:, j]); else synthetic (iff accept_u <
    rates[j]). n_cap [B] in 1 .. VERIFY caps the accepted tokens; forced [B] accepts
    exactly n_cap (prompt tokens fed as drafts). Returns (accepted tokens 1 .. VERIFY,
    next token g[n]) [B]."""
    ok = draft == g[:, :K] if rates is None else accept_u < rates[None]
    n = jnp.sum(jnp.cumprod(ok.astype(jnp.int32), 1), 1)
    if n_cap is not None:
        n = jnp.where(forced, n_cap - 1, jnp.minimum(n, n_cap - 1))
    return n + 1, jnp.take_along_axis(g, n[:, None], 1)[:, 0]


# Drafter layer


def _embed_rows(embed: jax.Array, ids: jax.Array) -> jax.Array:
    """Every device's ids [NDEV * R] -> this device's R rows [R, H] (column-sharded
    embedding, as the backbone)."""
    return jax.lax.all_to_all(embed[ids], AX, 0, 1, tiled=True)


def _fuse(e: jax.Array, x: jax.Array, w: dict[str, jax.Array]) -> jax.Array:
    """Drafter input [R, HS]: fc_h(norm_h(x)) per stream + fc_e(norm_e(e))."""
    r = x.shape[0]
    ee = bf16(mm(bf16(gemma_rms(e, w["norm_e"])), w["fc_e"]))
    hn = bf16(gemma_rms(x, w["norm_h"])).reshape(r * C.S, C.H)
    hd = bf16(mm(hn, w["fc_h"])).reshape(r, C.S, C.H)
    return bf16(hd.astype(F32) + ee.astype(F32)[:, None]).reshape(r, C.HS)


def _write_kv(
    a_in: jax.Array,
    w: dict[str, jax.Array],
    kv: jax.Array,
    geom: Geom,
    slot: jax.Array,
    pos: jax.Array,
) -> jax.Array:
    r = a_in.shape[0]
    k = bf16(mm(a_in, w["wk"][0])).reshape(r, C.NKV, C.HD)
    k = rope(bf16(gemma_rms(k, w["k_norm"][0])), pos)
    v = bf16(mm(a_in, w["wv"][0])).reshape(r, C.NKV, C.HD)
    page, prow = geom.kv_page(0, slot, pos)
    # in place: a one-row scatter becomes a DUS that copies the whole cache
    return kv_write(kv, layout.kv_rows_sp(to_fp8(k), to_fp8(v)), page, prow)


def _attend(
    a_in: jax.Array,
    w: dict[str, jax.Array],
    kv: jax.Array,
    geom: Geom,
    pos: jax.Array,
    sel: jax.Array,
    dev: jax.Array,
) -> jax.Array:
    """One row per local sequence a_in [Bl, H] at pos [Bl] over the groups sel [Bl,
    512] (valid first, then -1) plus its open group; dev: this device's index."""
    bl = a_in.shape[0]
    # wq (63 MB) as a weight stream; at few rows each device streams 1 / NDEV of it
    if bl > TP_MAX_ROWS:
        (q_all,) = stream_mm(a_in, (w["wq"],), 0, F32)
    else:
        (q_all,) = stream_mm_tp(a_in, (w["wq"],), 0, dev, C.NDEV, F32)
    q_all = q_all.reshape(bl, C.NQ, 2, C.HD)
    q8 = to_fp8(rope(bf16(gemma_rms(bf16(q_all[:, :, 0]), w["q_norm"][0])), pos))
    gate = bf16(q_all[:, :, 1])
    base = geom.kv_page(0, jnp.arange(bl, dtype=jnp.int32), jnp.zeros_like(pos))[0]
    first, counts = chunk_lists(sel, pos, base, kv.shape[0] * SP_PAGE)
    o = sparse_attention(q8.astype(BF16), gate, first, counts, kv)
    return bf16(mm(o.reshape(bl, C.NQ * C.HD), w["wo"][0]))


def mtp_layer(
    x_hid: jax.Array,
    ids: jax.Array,
    kv_pos: jax.Array,
    rows: jax.Array | None,
    sel: jax.Array,
    kv: jax.Array,
    w: dict,
    embed: jax.Array,
    dev: jax.Array,
    live: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """One drafter pass. x_hid [R, HS] this device's rows' previous hidden (R = Bl * n),
    ids [NDEV * R] every device's input tokens, kv_pos [R] their positions; rows [Bl]
    the row continued per sequence (None: R = Bl); sel [Bl, 512] its groups; kv
    flat_pages drafter cache; dev: as in top1; live bool [Bl]: as in moe_decode.
    Returns (hidden x [Bl, HS], lm_head input [Bl, H], kv)."""
    bl = sel.shape[0]
    n = x_hid.shape[0] // bl
    geom = Geom(bl, kv.shape[0] // bl, 0)
    x = _fuse(_embed_rows(embed, ids), x_hid, w)
    _, a_in, inj = hc_decode.combine_mix(x, None, None, w["hc"], (0, 0))
    slot = jnp.repeat(jnp.arange(bl, dtype=jnp.int32), n)
    kv = _write_kv(a_in, w["qsa"], kv, geom, slot, kv_pos)
    if rows is not None:
        x, a_in, kv_pos = x[rows], a_in[rows], kv_pos[rows]
        inj = None if inj is None else inj[rows]
    out = _attend(a_in, w["qsa"], kv, geom, kv_pos, sel, dev)
    x, m_in, inj_m = hc_decode.combine_mix(x, out, inj, w["hc"], (0, 1))
    moe = moe_decode(m_in, w["moe"], 0, dev, live)
    x, h, _ = hc_decode.combine_mix(x, moe, inj_m, w["final"])
    if x is None:
        raise ValueError("mtp_layer: final combine returned no hidden")
    return x, h, kv


def _decode_moe(moe: dict[str, jax.Array]) -> dict[str, jax.Array]:
    """moe_decode's operand layout (as fast_decode._body prepares the backbone's)."""
    return dict(moe, sgate=jnp.swapaxes(moe["sgate"], 1, 2))


# Whole step


class StepOut(NamedTuple):
    h: jax.Array  # [B * VERIFY, H] verify lm_head input
    top: jax.Array  # [B * VERIFY] verify max logit
    tokens: jax.Array  # [B, VERIFY]: next token, then the 3 new drafts
    n_acc: jax.Array  # [B] accepted tokens of this step (the next step's n_acc)
    draft_top: jax.Array  # [K, B] drafter max logits


def tail_body(
    embed: jax.Array,
    tail: dict,
    h_v: jax.Array,
    x_v: jax.Array,
    sel_v: jax.Array,
    mtp_kv: jax.Array,
    ids: jax.Array,
    ctx: jax.Array,
    accept_u: jax.Array,
    rates: jax.Array | None,
    bad: jax.Array,
    bf16_logits: bool,
    n_cap: jax.Array | None = None,
    forced: jax.Array | None = None,
    *,
    dev: jax.Array,
    live: jax.Array,
) -> tuple[StepOut, jax.Array, jax.Array]:
    """Everything after the backbone, inside the shard_map: h_v / x_v / sel_v the
    backbone's lm_head input, pre-mixer streams and last QSA selection [Bl * VERIFY,
    ...]; dev int32 []: this device's index along AX; live bool [Bl]. Returns
    (outputs, new mtp_kv, drafter lm_head inputs [K, Bl, H])."""
    bl = ctx.shape[0]
    with jax.named_scope("logits"):
        g, top = top1(h_v, tail["lm_head"], bf16_logits, dev)
    g = g.reshape(-1, VERIFY)
    with jax.named_scope("accept"):
        acc, nxt = accept(ids[:, 1:], g, accept_u, rates, n_cap, forced)
        n = acc - 1
        col = jnp.arange(VERIFY, dtype=jnp.int32)[None]
        shifted = jnp.concatenate([ids[:, 1:], g[:, K:]], 1)
        shifted = jnp.where(col == n[:, None], g, shifted)
        n_loc = jax.lax.dynamic_slice_in_dim(n, dev * bl, bl)
        rows = jnp.arange(bl, dtype=jnp.int32) * VERIFY + n_loc
        sel = sel_v[rows]
        sel = jnp.where(sel >= 0, sel, -1)
        pos = (ctx[:, None] + col).reshape(-1)
    w = dict(tail["mtp"], moe=_decode_moe(tail["mtp"]["moe"]))
    kv = D.flat_pages(mtp_kv)
    with jax.named_scope("mtp1"):
        x, h1, kv = mtp_layer(
            x_v, shifted.reshape(-1), pos, rows, sel, kv, w, embed, dev, live
        )
        d1, t1 = top1(h1, tail["lm_head"], bf16_logits, dev)
    p2 = ctx + n_loc + 1
    with jax.named_scope("mtp2"):
        x, h2, kv = mtp_layer(x, d1, p2, None, sel, kv, w, embed, dev, live)
        d2, t2 = top1(h2, tail["lm_head"], bf16_logits, dev)
    with jax.named_scope("mtp3"):
        _, h3, kv = mtp_layer(x, d2, p2 + 1, None, sel, kv, w, embed, dev, live)
        d3, t3 = top1(h3, tail["lm_head"], bf16_logits, dev)
    tokens = jnp.where(bad, -1, jnp.stack([nxt, d1, d2, d3], 1))
    out = StepOut(
        layout.poison(h_v, bad),
        layout.poison(top, bad),
        tokens,
        jnp.where(bad, -1, acc),
        layout.poison(jnp.stack([t1, t2, t3]), bad),
    )
    return out, kv.reshape(mtp_kv.shape), jnp.stack([h1, h2, h3])


def _body(
    weights: dict,
    tail: dict,
    state: dict[str, jax.Array],
    ids: jax.Array,
    ple_e: jax.Array,
    ctx: jax.Array,
    n_acc: jax.Array,
    accept_u: jax.Array,
    rates: jax.Array | None,
    bad: jax.Array,
    n_cap: jax.Array | None,
    forced: jax.Array | None,
    dev: jax.Array,
    live: jax.Array,
    bf16_logits: bool,
) -> tuple[StepOut, dict[str, jax.Array]]:
    d = dev[0]
    bb = fast_decode.backbone(
        weights, state, ids, ple_e, ctx, n_acc, bad, True, d, live
    )
    if bb.x is None or bb.sel is None:
        raise ValueError("backbone(full=True) returned no hidden / selection")
    out, kv, _ = tail_body(
        weights["embed"],
        tail,
        bb.h,
        bb.x,
        bb.sel,
        state["mtp_kv"],
        ids,
        ctx,
        accept_u,
        rates,
        bad,
        bf16_logits,
        n_cap,
        forced,
        dev=d,
        live=live,
    )
    return out, dict(bb.state, mtp_kv=kv)


def full_step(
    weights: dict,
    tail: dict,
    state: dict[str, jax.Array],
    ids: jax.Array,
    ple_e: jax.Array,
    ctx: jax.Array,
    n_acc: jax.Array,
    accept_u: jax.Array,
    rates: jax.Array | None,
    bf16_logits: bool = True,
    n_cap: jax.Array | None = None,
    forced: jax.Array | None = None,
    *,
    dev: jax.Array,
    live: jax.Array,
) -> tuple[StepOut, dict[str, jax.Array]]:
    """Under the caller's mesh. state: decode_layout's plus tail_state_specs'; rates
    None: greedy acceptance; bf16_logits: see top1; n_cap / forced [B] (replicated,
    both or neither): see accept; dev, live: decode_layout.input_specs. The drafter
    writes positions up to ctx + VERIFY + 1."""
    if (n_cap is None) != (forced is None):
        raise ValueError("full_step: pass n_cap and forced together")
    layers = weights["hc"]["norm"].shape[0]
    batch = ids.shape[0]
    max_len = state["kv"].shape[2] * SP_PAGE // D.slots_of(batch)
    sspec = {
        **D.state_specs(None, batch, max_len, layers),
        **tail_state_specs(None, batch, max_len),
    }
    wspec = layout.weight_specs(None, layers, weights["moe"]["router"].shape[-1])
    tspec = tail_weight_specs(None, tail["mtp"]["moe"]["router"].shape[-1])
    bad = D.check_step(ctx, n_acc, ids, max_len) | jnp.any(ctx > max_len - VERIFY - 2)
    if n_cap is not None:
        bad = bad | jnp.any((n_cap < 1) | (n_cap > VERIFY))
    rep = P()
    out_spec = StepOut(P(AX), rep, rep, rep, rep)
    rate_spec = None if rates is None else rep
    cap_spec = None if n_cap is None else rep
    f = jax.shard_map(
        functools.partial(_body, bf16_logits=bf16_logits),
        in_specs=(wspec, tspec, sspec, rep, P(AX), P(AX), P(AX), rep, rate_spec, rep)
        + (cap_spec, cap_spec, P(AX), P(AX)),
        out_specs=(out_spec, sspec),
        check_vma=False,
    )
    return f(
        weights,
        tail,
        state,
        ids,
        ple_e,
        ctx,
        n_acc,
        accept_u,
        rates,
        bad,
        n_cap,
        forced,
        dev,
        live,
    )
