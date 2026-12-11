# SPDX-License-Identifier: Apache-2.0
"""c4 decode chain cases: Kernel A on every MoE layer (served ids 3-59, 57 layers; no EP segment at c4 decode, every
Kernel A step is T <= 24) under the c4 served decode env (dash j-ee66444a), served vs MKB.

    mb --arms vllm_torchtpu.kernels.experimental.mkb.c4_chain:served_c4,vllm_torchtpu.kernels.experimental.mkb.c4_chain:mkb_c4 \\
       --pairs served_c4:mkb_c4 --set layers=57 --tokens 8,16,24

Run c4 arms in their own process: the factories set the c4 env (C4_ENV, C4_UNSET) for the whole process, and the
kernels read it at trace time.

served_c4: per layer the c4 served chain: qk_norm_rope -> msa_write_and_candidates_dcp (fp4 write, indexer
noclamp+defer+lanes+ds+spread+pages256+even, the separate candidates call: c4 has no "cs") + q rotate ->
msa_dcp_fused with the candidates (rows+mt+pk+rp+et+rls+one+pv1+g32) -> o_proj split-e4m3 -> Kernel A with qkvn.
Every post-call cache is compared.
mkb_c4: chain_adapter.mkb_chain_pc with stack o_w+o_s+w1+w2+s1+s2 (load-time operands, KA tw / ts stacked): per layer
one layers_call; the indexer stage runs the served c4 tiles (indexer_loop.decode_options, the plan's 256-page groups),
the fused stage the c4 fused options from scores (the "cs" form, a bitwise option: the separate candidates call and
the in-call pick give the same candidates). pv1 / g32 are not bitwise against the unfused call, so both arms must
build the fused body with them: the env does that.
mkb_c4_negctl: mkb_c4 with one residual row perturbed (row T - 1 scaled by 1 + 2^-6) before the first layer: the
pair must show differences (a comparison that cannot fail proves nothing).
mkb_c4_cands: mkb_c4 with the fused attention in the served c4 form (TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS=1,
LayerGeom.cands): a candidates stage (msa_dcp.decode_candidates_parts, the body of the served separate candidates
call) picks this rank's top-k from the gathered block scores, and the fused stage, built without from_scores, takes
those candidates as the served msa_dcp_fused call does: the same kernel bodies in the same order as served_c4.
mkb_c4_cands_negctl: mkb_c4_cands with mkb_c4_negctl's perturbation. *_nl4: 4 layers per call.
"""

import functools
import os

import jax.numpy as jnp

# The c4 served decode env of the chain's kernels (j-ee66444a EXTRA_SERVER_ENV, attention + Kernel A items).
C4_ENV = {
    "TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS": "32",
    "TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT": "rows+mt+pk+rp+et+rls+one+pv1+g32",
    "TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS": "6",
    "TPU_MINIMAX_M3_DCP_MERGE_LANE_SELECT": "1",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES": "1",
    "TPU_MINIMAX_M3_DCP_EXCHANGE_ASYNC": "1",
    "TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL": "1",
    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": "noclamp+defer+lanes+ds+spread+pages256+even",
    "TPU_MINIMAX_M3_INDEXER_K20": "ds+fb",
    "TPU_MINIMAX_M3_INDEX_FOLD_OPT": "gather+compose",
    "TPU_MINIMAX_M3_KV4_SHARED_SCALES": "1",
    "TPU_MINIMAX_M3_MSA_MAX_FREE": "1",
    "TPU_MINIMAX_M3_MSA_MXU_MASK": "1",
    "TPU_TIGHT_VMEM": "1",
    "TPU_MINIMAX_M3_MSA_PREFILL_K23": "rot",
    "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS": "96",
    "TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS": "32",
    "TPU_MINIMAX_M3_MEGA_MOE_OPTS": "gate_bf16+norank+dsc+wdma+qkvn",
    "TPU_MOE_TP_DENSE_FP4_MAX_TOKENS": "24",
}
# c16 items the c4 dash does not set (cases.SERVED_ENV sets them by default).
C4_UNSET = (
    "TPU_MINIMAX_M3_INDEXER_COL_LOOKUP",
    "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS",
    "TPU_MINIMAX_M3_MSA_FP4_WRITE_ROT_MIN_TOKENS",
)
STACK = ("o_w", "o_s", "w1", "w2", "s1", "s2")


def apply_env():
    """Set the c4 env for this process (after cases.py's c16 defaults) and check the kernels read it."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases  # noqa: F401  (its setdefaults first)
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_indexer
    os.environ.update(C4_ENV)
    for k in C4_UNSET:
        os.environ.pop(k, None)
    opt = msa_dcp_fused.fused_opt()
    dopt = msa_indexer.decode_opt()
    assert {"rls", "one", "pv1", "g32"} <= opt and "cs" not in opt, sorted(opt)
    assert dopt.dyn_slot and dopt.spread and dopt.even_counts and dopt.pages == 256, dopt


def served_attention_c4(qkv, cos_sin, qkt, kv, idx, sc, row0, meta, had, cfg):
    """One layer's c4 served attention chain (separate candidates call, fused call on the candidates)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_dcp_fused, msa_fp4, qk_norm_rope

    sl, bt, cu, dist = meta
    q, k, v, iq, ik = qk_norm_rope.qk_norm_rope(qkv, cos_sin, qkt, num_heads=cases.HQ, num_kv_heads=1,
                                                head_dim=cases.D, eps=1e-6, q_head_major=True,
                                                interpret=cfg.interpret)
    dr = cases._dcp_rank()
    kv, idx, sc_v, cand = msa_dcp.msa_write_and_candidates_dcp(
        k[:, None], v[:, None], iq[:, None], ik, kv, idx, sl, bt, cu, dist, topk=cases.TOPK, rank=dr,
        dcp=cases.DCP, scale_cache=msa_fp4.with_row0(sc, row0), interpret=cfg.interpret, decode_rows=cases.ROWS,
        init_blocks=cases.FROM["init_blocks"], local_blocks=cases.FROM["local_blocks"])
    sc = msa_fp4.pages_of(sc_v)
    qr = msa_fp4.rotate_queries(q)
    o = msa_dcp_fused.fused_attend_and_merge(
        dr, qr, kv, cand, sl, bt, cu, msa_fp4.with_row0(sc, row0), had, axis=cases._attn_axis(cfg), dcp=cases.DCP,
        sm_scale=cases.D ** -0.5, topk=cases.TOPK, interpret=cfg.interpret)
    return o.reshape(o.shape[0], -1), kv, idx, sc


def served_c4_fn(o, cfg):
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    o = dict(o)
    meta = (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])
    qkv, res = o["qkv"], o["residual"]
    for l in range(cfg.layers):
        sn = cases._scale_name(cfg, l)
        att, o[f"kv_{l:02d}"], o[f"idx_{l:02d}"], o[sn] = served_attention_c4(
            qkv, o["cos_sin"], cases._w(o, "qkt", l), cases._w(o, "kv", l), cases._w(o, "idx", l), o[sn],
            2 * ((cfg.first_layer + l) % 4), meta, o["hadamard"], cfg)
        xa = cases.o_proj(att, cases._w(o, "wo", l), cases._w(o, "so", l))
        w = {nm: cases._w(o, nm, l) for nm in cases.KA_NAMES}
        qkv, res = cases.ka_served(xa, res, w, (cases._w(o, "nw2", l), cases._w(o, "wq", l), cases._w(o, "sq", l)),
                                   cfg)
    out = {"qkv": qkv, "residual": res}
    out.update({k: o[k] for k in o if k.startswith(("kv_", "idx_", "scale_"))})
    return out


def served_c4(t, cfg):
    """cases.served_layer's operands (L = cfg.layers, 57 for c4) with the c4 served chain; all outputs compared."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    apply_env()
    c = cases.served_layer(t, cfg)
    c.name, c.compare, c.family = "served_c4", tuple(c.outputs), "c4_chain"
    c.fn = functools.partial(served_c4_fn, cfg=cfg)
    return c


# Exposure arms (timing only, wrong numbers; OVERLAP RULES): cfg.probe tokens besides the layer's removal stages.
#   xch: the fused call's DCP exchanges by local stand-ins (DCP_FUSED_DECODE_PROBE noxin+noxout+nobar)
# (Kernel A's all-reduces have no removal arm: mega_moe refuses probes with qkvn, served and MKB alike.)
# exposed collective = t(none) - t(arm); exposed o_proj weight DMA = t(oproj_zero) - t(oproj) (both feed xa = 0).
EXPOSURE_ARMS = {"xch": ("TPU_MINIMAX_M3_DCP_FUSED_DECODE_PROBE", "noxin+noxout+nobar")}


def _exposure(cfg):
    import dataclasses
    toks = [x for x in str(cfg.probe or "").split("+") if x]
    for x in toks:
        if x in EXPOSURE_ARMS:
            k, v = EXPOSURE_ARMS[x]
            os.environ[k] = v
    return dataclasses.replace(cfg, probe="+".join(x for x in toks if x not in EXPOSURE_ARMS))


CANDS_ENV = "TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS"


def mkb_c4(t, cfg, cands=False, nl=1, name="mkb_c4"):
    """chain_adapter.mkb_chain_pc(stack=STACK) on the same operands, under the c4 env (cfg.probe: layer removal
    stages and EXPOSURE_ARMS, timing only). cands: the served candidates form, switched on through CANDS_ENV (the
    MKB call site's switch) and read back from envs."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.experimental.mkb import chain_adapter
    apply_env()
    if cands:
        os.environ[CANDS_ENV] = "1"
        cands = bool(envs.TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS)
        assert cands, f"{CANDS_ENV}=1 not read back"
    cfg = _exposure(cfg)
    c = chain_adapter.mkb_chain_pc(t, cfg, stack=STACK, nl=nl, cands=cands)
    c.name, c.compare, c.family = name, tuple(c.outputs), "c4_chain"
    return c


mkb_c4_cands = functools.partial(mkb_c4, cands=True, name="mkb_c4_cands")
mkb_c4_nl4 = functools.partial(mkb_c4, nl=4, name="mkb_c4_nl4")
mkb_c4_cands_nl4 = functools.partial(mkb_c4, cands=True, nl=4, name="mkb_c4_cands_nl4")


def _negctl_fn(ops, cfg, inner):
    ops = dict(ops)
    r = ops["residual"]
    ops["residual"] = r.at[-1].set((r[-1].astype(jnp.float32) * (1.0 + 2.0 ** -6)).astype(r.dtype))
    return inner(ops)


def mkb_c4_negctl(t, cfg, cands=False, name="mkb_c4_negctl"):
    """mkb_c4 with residual row T - 1 perturbed: the pair served_c4:mkb_c4_negctl must differ."""
    c = mkb_c4(t, cfg, cands=cands)
    c.name = name
    c.fn = functools.partial(_negctl_fn, cfg=cfg, inner=c.fn)
    return c


mkb_c4_cands_negctl = functools.partial(mkb_c4_negctl, cands=True, name="mkb_c4_cands_negctl")
