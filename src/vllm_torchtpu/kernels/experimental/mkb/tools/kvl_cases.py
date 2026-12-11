# SPDX-License-Identifier: Apache-2.0
"""Bench cases (mkb/tools/mb.py plug-ins, "pkg.mod:factory") for the stacked-layer (layer=) MSA decode kernels:
stacked == per-layer bitwise on TPU. The stacks are built by the pool from the per-layer arrays of the per-layer
case (same names), so a pair compare is meaningful; the layer index is an operand (traced).

- attn_served (built in) vs kvl_attn_stk: the served fused DCP attention (rows+mt+pk+rp+et+cs, from scores) on
  kv [5, ...] (row 4 = kv_00) and scale [2, ...] (row 4 // 4 = 1 = scale_00, row0 = 2 * (4 % 4) = 0) stacks;
  kvl_attn_parts_stk: the same through parts=True + attn_stage.fused_standalone; kvl_attn_neg: layer 3 (must differ).
- kvl_idx vs kvl_idx_stk: msa_indexer.block_scores (served c16 decode, table runs) on idx_00 vs an idx [3, ...]
  stack at layer 1; kvl_idx_neg: layer 0 (must differ). Scores are compared on each token's live pages only. kvl_iloop / kvl_iloop_stk: the gridless mkb.indexer_loop
  (class_plan small(loop=True)), per-layer vs stacked.
"""

import numpy as np

from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C
from vllm_torchtpu.kernels.experimental.mkb.tools.cases import BF16, D, DCP, FROM, I32, PAGE, TOPK, U8, Case, Operand


def _layer(v):
    return Operand("layer", (1,), I32, False, np.asarray([v], np.int32))


def _attn_stk(t, cfg, layer, parts=False, name="kvl_attn_stk"):
    ops, pages = C._attn_operands(t, cfg)
    by = {o.name: o for o in ops}
    kv0, sc0 = by["kv_00"], by["scale_00"]
    kvs = [Operand(f"kv_s{j}", kv0.shape, U8, True, C.randint(0, 256)) for j in range(4)] + [kv0]
    scs = [Operand("scale_s0", sc0.shape, sc0.dtype, True, C.uniform(0.02, 0.1)), sc0]
    ops = [o for o in ops if o.name not in ("kv_00", "scale_00")]
    ops += [Operand("kv_stk", (5, *kv0.shape), U8, True, None, stacked=True, stack=tuple(kvs)),
            Operand("scale_stk", (2, *sc0.shape), sc0.dtype, True, None, stacked=True, stack=tuple(scs)),
            _layer(layer)]

    def fn(o):
        from jax import lax

        from vllm_torchtpu.kernels.experimental.mkb import attn_stage
        from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused
        args = (C._dcp_rank(), o["q"], o["kv_stk"], o["scores"], o["seq_lens"], o["block_tables"], o["cu_q_lens"],
                o["scale_stk"], o["hadamard"])
        kw = dict(dcp=DCP, sm_scale=D ** -0.5, topk=TOPK, interpret=cfg.interpret, from_scores=FROM,
                  layer=o["layer"][0])
        if parts:
            p = msa_dcp_fused.fused_attend_and_merge(*args, axis=attn_stage.dcp_partner("x"), parts=True, **kw)
            me = lax.axis_index("x").reshape(1).astype(I32) if cfg.interpret else None
            return {"o": attn_stage.fused_standalone(p, me=me, interpret=cfg.interpret)}
        return {"o": msa_dcp_fused.fused_attend_and_merge(*args, axis=C._attn_axis(cfg), **kw)}

    return Case(name, t, cfg, ops, fn, ("o",), {}, compare=("o",), family="attn", meta=dict(pages=pages))


def kvl_attn_stk(t, cfg):
    return _attn_stk(t, cfg, 4)


def kvl_attn_parts_stk(t, cfg):
    return _attn_stk(t, cfg, 4, parts=True, name="kvl_attn_parts_stk")


def kvl_attn_neg(t, cfg):
    return _attn_stk(t, cfg, 3, name="kvl_attn_neg")


def _idx_ops(t, cfg):
    meta_ops, pages = C._meta_operands(t, cfg)
    meta_ops = [o for o in meta_ops if o.name in ("seq_lens", "block_tables", "cu_q_lens")]
    shape = (pages, PAGE // 8 + 1, 4, D)
    idx = [Operand(f"idx_{n}", shape, U8, True, C.index_cache_init()) for n in ("s0", "00", "s1")]
    return [Operand("iq", (t, 1, D), BF16, True, C.normal(1.0))] + meta_ops, idx, pages


def _idx(t, cfg, name, layer=None, loop=False):
    ops, idx, pages = _idx_ops(t, cfg)
    if layer is None:
        ops.append(idx[1])
    else:
        ops += [Operand("idx_stk", (3, *idx[1].shape), U8, True, None, stacked=True, stack=tuple(idx)), _layer(layer)]

    def fn(o):
        import jax.numpy as jnp

        from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_indexer
        cache = o["idx_00"] if layer is None else o["idx_stk"]
        kw = {} if layer is None else {"layer": o["layer"][0]}
        args = (o["iq"], cache, o["seq_lens"], o["block_tables"], o["cu_q_lens"],
                jnp.asarray(o["seq_lens"].shape[0], I32))
        opts = msa.block_score_options(1)
        if loop:
            plan = msa_indexer.class_plan(*args, interpret=cfg.interpret, fp8_q=False, **opts, **kw)
            cs = plan.small(loop=True)
            s = cs.scores[cs.col]
        else:
            s = msa_indexer.block_scores.__wrapped__(*args, interpret=cfg.interpret, fp8_q=False, **opts, **kw)
            s = s[:, 0]
        # Only each token's own request's pages are written (the rest is stale memory): compare those.
        tok = jnp.arange(s.shape[0], dtype=I32)
        seq = jnp.clip(jnp.searchsorted(o["cu_q_lens"][1:], tok, side="right"), 0, o["seq_lens"].shape[0] - 1)
        npages = -(-o["seq_lens"][seq] // PAGE)
        live = (jnp.arange(s.shape[1], dtype=I32)[None, :] < npages[:, None]) & (tok < o["cu_q_lens"][-1])[:, None]
        return {"s": jnp.where(live, s, 0.0)}

    return Case(name, t, cfg, ops, fn, ("s",), {}, compare=("s",), family="idx", meta=dict(pages=pages))


def kvl_idx(t, cfg):
    return _idx(t, cfg, "kvl_idx")


def kvl_idx_stk(t, cfg):
    return _idx(t, cfg, "kvl_idx_stk", layer=1)


def kvl_idx_neg(t, cfg):
    return _idx(t, cfg, "kvl_idx_neg", layer=0)


def kvl_iloop(t, cfg):
    return _idx(t, cfg, "kvl_iloop", loop=True)


def kvl_iloop_stk(t, cfg):
    return _idx(t, cfg, "kvl_iloop_stk", layer=1, loop=True)
