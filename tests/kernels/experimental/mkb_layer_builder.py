# SPDX-License-Identifier: Apache-2.0
"""Builder of mkb.layer.layer_call at served per-rank shapes, shared by the layer test and the AOT script."""
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
from vllm_torchtpu.kernels.experimental.mkb import attn_stage, indexer_loop, layer as ly
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_write

N = 8
H, E, ROWS, F2, SROWS, IS, NQ = 6144, 128, 9216, 768, 72, 384, 1536
S, PPS, D, HL = 32, 4096, 128, 8
F32, BF16, U8, I32 = jnp.float32, jnp.bfloat16, jnp.uint8, jnp.int32
E4M3, FP4 = jnp.float8_e4m3fn, jnp.float4_e2m1fn
SMEM_NAMES = ("num_runs", "run_page", "run_lo", "run_hi", "run_tok0", "work", "tile_info", "seq_pages", "nwork",
              "col", "sp", "l0")


def shapes(T, NB=21000, nl=1, stack=()):
    max_tiles = indexer_loop.decode_max_tiles(T, S)
    MR = msa_write.max_write_runs(ly.write_rows(T), S, 128)
    return dict(
        num_runs=((1,), I32), run_page=((MR,), I32), run_lo=((MR,), I32), run_hi=((MR,), I32), run_tok0=((MR,), I32),
        work=((max_tiles * (PPS // 128),), I32), tile_info=((max_tiles,), I32), seq_pages=((S,), I32),
        nwork=((1,), I32), col=((T,), I32), sp=((7,), I32), l0=((1,), I32),
        qkv=((T, NQ), BF16), res=((T, H), BF16), cos_sin=((T, 64), BF16), qk_tab=((11, 128), F32),
        partner=((128, 128), BF16), factors=((2, 64, 128), BF16),
        kv=((NB, 16, 4, 256), U8), idx=((NB, 17, 4, 128), U8), sc=((NB, 8, 128), F32), table=((S * PPS,), I32),
        words=((T, 3), I32), pos=((1, 128), I32), o_w=((HL * D, H), E4M3), o_s=((1, H), F32),
        norm_w=((1, H), F32), bias=((1, E), F32), s1=((1, 2 * IS), F32), s2=((1, H), F32),
        gate_w=((E, H), BF16), w1=((H, 2 * IS), E4M3), w2=((IS, H), E4M3), tw=((nl, E, ROWS, F2), FP4),
        ts=((nl, E, SROWS, F2), F32), nw2=((1, H), F32), wq=((H, NQ), E4M3), sq=((1, NQ), F32), mask=((T, 1), F32), s_table=((1, 768), F32),
        seq_lens=((S,), I32), cu=((S + 1,), I32)), max_tiles, MR


def stacked_shapes(shp, nl, stack):
    return {k: (((nl,) + v[0]) if k in stack else v[0], v[1]) for k, v in shp.items()}


def unstacked_shapes(shp, unstack):
    """unstack (layers_call): the named [nl, ...] groups come as one per-layer operand (the row shape)."""
    return {k: ((v[0][1:], v[1]) if k in unstack else v) for k, v in shp.items()}


def body_fn(T, names, max_tiles, MR, interpret=False, nl=1, stack=(), moe=None, unstack=(), moe_hier=""):
    """moe_hier ("full" | "ag"): Kernel A's two-level all-reduces; the call then takes v["ar_tab"] after l0."""
    geom = ly.LayerGeom(t=T, max_tiles=max_tiles, pages_per_seq=PPS, max_runs=MR, moe_hier=moe_hier)

    def body(*a):
        v = {k: x[0] for k, x in zip(names, a)}
        # The AOT/structure builder reuses one per-layer operand set for every layer (shapes only).
        TW = ly.write_rows(T)
        k = jnp.zeros((TW, 1, D), BF16)
        wp = msa_write.write_fp4_runs(v["kv"], v["idx"], v["sc"], 0, k, k, k[:, 0], jnp.zeros((TW,), I32),
                                      jnp.zeros((TW,), I32), max_runs=MR, parts=True)
        fp = msa_dcp_fused.fused_attend_and_merge(
            jnp.zeros((1,), I32), jnp.zeros((HL, T, D), BF16), v["kv"], jnp.zeros((T, 1, PPS), F32), v["seq_lens"],
            v["table"], v["cu"], v["sc"], jnp.zeros((D, D), BF16), axis=attn_stage.dcp_partner("x"), dcp=2,
            sm_scale=D ** -0.5, topk=16, from_scores=dict(init_blocks=0, local_blocks=1, depth=6), parts=True,
            interpret=interpret)
        kp = mk._build(N, T, H, E, 4, 2 * IS, ROWS, SROWS, F2, 3, 1e-6, 2.0, True, "bf16", False, False, None,
                       "swigluoai", jnp.dtype(BF16), jnp.dtype(FP4), jnp.dtype(E4M3), interpret, None,
                       moe_hier or None, 1, True,
                       0, False, None, 1, "x", frozenset({"dsc"}), False, "entry", NQ, 1e-6, parts=True)
        isc = indexer_loop.scratch_shapes(v["idx"].shape, v["idx"].dtype, v["table"].shape, v["table"].dtype)[0]
        call = ly.layers_call(geom, nl, write_parts=[wp] * nl, fused_parts=[fp] * nl, ka_parts=kp, idx_scratch=isc,
                              interpret=interpret, stack=stack, moe=moe, unstack=unstack)
        pn, sn = ly.operand_groups(moe, stack, unstack)
        per = [v[n] for n in pn] * nl
        tab = [v["ar_tab"]] if moe_hier else []
        q2, r2 = call(*[v[n] for n in SMEM_NAMES], *tab, *[v[n] for n in ly.SHARED], *per, *[v[n] for n in sn])
        return q2[None], r2[None]
    return body


# ---- dense segment (layers_call(moe=DENSE), WS10 D3) ----
DI = 1536  # per-rank dense MLP intermediate (gate_up [H, 2 DI], down [DI, H])
DENSE_KEEP = ("qk_tab", "kv", "idx", "sc", "o_w", "o_s", "norm_w", "nw2", "wq", "sq", "seq_lens", "cu")


def dense_shapes(T, NB=21000, di=DI):
    shp, max_tiles, mr = shapes(T, NB)
    d = {k: v for k, v in shp.items() if k in SMEM_NAMES or k in ly.SHARED or k in DENSE_KEEP}
    d.update(ar_tab=((7, N), I32), w1=((H, 2 * di), E4M3), s1=((1, 2 * di), F32), w2=((di, H), E4M3),
             s2=((1, H), F32))
    return d, max_tiles, mr


def dense_body_fn(T, names, max_tiles, MR, interpret=False, nl=3, ar="flat", debug=False, **geom_kw):
    geom = ly.LayerGeom(t=T, max_tiles=max_tiles, pages_per_seq=PPS, max_runs=MR, dense_ar=ar, **geom_kw)

    def body(*a):
        v = {k: x[0] for k, x in zip(names, a)}
        TW = ly.write_rows(T)
        k = jnp.zeros((TW, 1, D), BF16)
        wp = msa_write.write_fp4_runs(v["kv"], v["idx"], v["sc"], 0, k, k, k[:, 0], jnp.zeros((TW,), I32),
                                      jnp.zeros((TW,), I32), max_runs=MR, parts=True)
        fp = msa_dcp_fused.fused_attend_and_merge(
            jnp.zeros((1,), I32), jnp.zeros((HL, T, D), BF16), v["kv"], jnp.zeros((T, 1, PPS), F32), v["seq_lens"],
            v["table"], v["cu"], v["sc"], jnp.zeros((D, D), BF16), axis=attn_stage.dcp_partner("x"), dcp=2,
            sm_scale=D ** -0.5, topk=16, from_scores=dict(init_blocks=0, local_blocks=1, depth=6), parts=True,
            interpret=interpret)
        isc = indexer_loop.scratch_shapes(v["idx"].shape, v["idx"].dtype, v["table"].shape, v["table"].dtype)[0]
        call = ly.layers_call(geom, nl, write_parts=[wp] * nl, fused_parts=[fp] * nl, ka_parts=None,
                              idx_scratch=isc, interpret=interpret, moe=ly.DENSE, debug=debug)
        per = [v[n] for n in ly.DENSE_PER_LAYER] * nl
        q2, r2, *dbg = call(*[v[n] for n in SMEM_NAMES], v["ar_tab"], *[v[n] for n in ly.SHARED], *per)
        if debug:  # keep the debug outputs live
            r2 = r2 + sum(x.reshape(-1)[0].astype(r2.dtype) for x in dbg) * 0
        return q2[None], r2[None]
    return body
