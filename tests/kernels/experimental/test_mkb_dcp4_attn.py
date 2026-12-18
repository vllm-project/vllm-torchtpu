# SPDX-License-Identifier: Apache-2.0
"""MKB DCP 4 attention layer (mkb/dcp4_layer.py, S4): stage by stage against the served c48 / c56 decode chain, on
one DCP group of 4 CPU devices (of 8; mesh "x"), Pallas interpret mode, the served c48 env (served_env.C48 + the S0
arm flags, INDEX_HEADS_FOLDED_SCALES off as in the served argv) with the all-to-all merge reference at T288
(served_heads_a2a: TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS=512; at T <= 256 the served heads op is the DCP 4
stage itself, DCP4_STAGE_MAX_TOKENS=256).

Served reference per rank (cases_dcp4.served_layer with its intermediates): qk_norm_rope -> gather_group_kv ->
msa_write_and_candidates_dcp -> rotate_queries -> msa_dcp_heads.attend_and_merge -> the bucket's served o_proj
(split-e4m3 bf16 at T96, e4m3_dot.widen_matmul above). Compared, bit for bit: rope q, gathered k / v / index q,
the three caches after the write, the indexer's folded q rows, the gathered scores (on each row's scored pages:
the rest of a row is never read, its bytes are the served pipeline's stale blocks), the packed candidates, the
rotated q, the merged attention output and the o_proj partial."""

import functools
import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.sharding import Mesh, PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import dcp4_layer, layer, oproj_stage  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import prologue as pro  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import cases_dcp4 as K  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import served_env  # noqa: E402

F32, BF16, I32, U8 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.uint8
D, HL, G, DCP, TOPK, H, NQ = 128, 8, 2, 4, 16, 6144, 1536
S0 = {"TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS": "256", "TPU_MINIMAX_M3_FP4_SCORE_GLUE_OPT": "1",
      "TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES": "65536", K.A2A_ENV: "512",
      "TPU_MINIMAX_M3_FP8_WIDEN_LINEARS": "qkv_proj@97-512;o_proj@97-512"}
BUCKETS = (96, 128, 192, 256, 288)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    for k, v in {**served_env.C48, **S0}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("TPU_MINIMAX_M3_INDEX_HEADS_FOLDED_SCALES", raising=False)
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    served_env.configure_max_free("c48")
    jax.clear_caches()
    yield


def _mesh():
    return Mesh(np.array(jax.devices()[:DCP]), ("x",))


def _inputs(t, seed=0, ctx=(1500, 6000), pps=256):
    cfg = K.smoke(ctx=ctx, pages_per_seq=pps)
    (sl, bt, cu, dist), pages = K.step_meta(t, cfg, seed)
    rng = np.random.default_rng(seed + 7 * t)
    bf = lambda *s: jnp.asarray(rng.standard_normal(s)).astype(BF16)  # noqa: E731
    w = dict(
        qkv=bf(DCP * t, NQ), cos_sin=jnp.asarray(rng.uniform(-1, 1, (t, 64))).astype(BF16),
        qkt=jnp.asarray(rng.normal(1.0, 0.1, (HL + 3, D)), F32),
        kv=jnp.asarray(rng.integers(0, 256, (DCP * pages, 16, 4, 2 * G * D)), U8),
        idx=jnp.asarray(rng.integers(0, 256, (DCP * pages, 17, 4, D)), U8),
        sc=jnp.asarray(rng.uniform(0.02, 0.1, (DCP * pages, 8, 128)), F32),
        o_w=jnp.asarray(rng.standard_normal((HL * D, H)) * 0.5).astype(jnp.float8_e4m3fn),
        o_s=jnp.asarray(2.0 ** rng.integers(-9, -5, (H,)), F32),
        rank=jnp.arange(DCP, dtype=I32))
    # index pages with folded scales (the bench cases' generator: in-page scale rows of sane magnitude)
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C
    w["idx"] = C.index_cache_init()(jax.random.key(seed + t), (DCP * pages, 17, 4, D), U8)
    meta = tuple(jnp.asarray(x) for x in (sl, bt, cu, dist))
    return w, meta, pages


def _served(qkv, cos_sin, qkt, kv, idx, sc, o_w, o_s, rank, meta, row0, t):
    from vllm_torchtpu.models.minimax_m3.kernels import e4m3_dot, msa, msa_dcp, msa_fp4, qk_norm_rope
    sl, bt, cu, dist = meta
    q, k, v, iq, ik = qk_norm_rope.qk_norm_rope(qkv, cos_sin, qkt, num_heads=HL, num_kv_heads=1, head_dim=D,
                                                eps=1e-6, q_head_major=False, interpret=True)
    q = q.reshape(t, HL, D)
    kg, vg, iqg = K.gather_group_kv(*(x.reshape(t, 1, D) for x in (k, v, iq)), rank, "x")
    kv2, idx2, sc_v, cand = msa_dcp.msa_write_and_candidates_dcp(
        kg, vg, iqg, ik, kv, idx, sl, bt, cu, dist, topk=TOPK, init_blocks=0, local_blocks=1, rank=rank, dcp=DCP,
        scale_cache=msa_fp4.with_row0(sc, row0), interpret=True, decode_rows=8)
    sc2 = msa_fp4.pages_of(sc_v)
    # the score op's intermediates (candidates_dcp's decode branch on the written caches)
    r = msa_dcp.rank_array(rank)[0]
    iqr = msa_fp4.rotate_queries(iqg)
    local = msa_dcp.local_seq_lens(sl, block_size=msa.page_size(kv), rank=r, dcp=DCP)
    folded, _ = msa.fold_index_heads(iqr, local, cu)
    scores = msa.partial_block_scores(iqr, idx2, local, bt, cu, dist[2], shards=1, interpret=True,
                                      scale_cache=msa_fp4.with_row0(sc2, row0),
                                      scale_row=msa_fp4.index_scale_row(G)).reshape(G * t, -1)
    qr = msa_fp4.rotate_queries(q)
    o = K.attend(rank, qr, kv2, sc2, cand, meta, row0 // (2 * G), K.smoke()).reshape(t, HL * D)
    form = dcp4_layer.oproj_form(t, HL * D, H)
    if form == "widen_kernel":
        xa = pl.pallas_call(e4m3_dot._widen_kernel, out_shape=jax.ShapeDtypeStruct((t, H), BF16), interpret=True)(
            o, o_w, o_s.astype(BF16))
    else:
        xa = oproj_stage.served_oproj_at(o, o_w, o_s, form=form, interpret=True)
    nl = -(-local // msa.page_size(kv))  # scored pages of each request
    seq_id, _, valid = msa.token_positions(t, sl, cu)
    col = jnp.arange(scores.shape[1])[None, :]
    live = jnp.tile(valid[:, None] & (col < nl[seq_id][:, None]), (G, 1))
    return dict(q=q.transpose(1, 0, 2), kg=kg.transpose(1, 0, 2), vg=vg.transpose(1, 0, 2),
                iqg=iqg.transpose(1, 0, 2), kv=kv2, idx=idx2, sc=sc2, qrows=folded.astype(F32),
                scores=jnp.where(live, scores, 0.0), live=live, cand=cand, qrot=qr.transpose(1, 0, 2), attn=o, xa=xa)


def _mkb(qkv, cos_sin, qkt, kv, idx, sc, o_w, o_s, rank, meta, row0, t, upto):
    sl, bt, cu, dist = meta
    cfg = pro.PrologueCfg(kv_cache=kv, index_cache=idx, dcp=DCP, dcp4=True, index_heads=G)
    m = pro.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                     positions=jnp.zeros((t,), I32), dcp_rank=rank, cos_sin_cache=cos_sin)
    plan = pro.prologue(m, T=t, cfg=cfg)
    geom = dcp4_layer.Dcp4Geom(t=t, upto=upto)
    # through layers_call's attention-only DCP 4 mode (dcp4_layer.attn_layer)
    xa, kv2, idx2, sc2, *dbg = layer.layers_call(
        geom, 1, moe=layer.ATTN_DCP4, interpret=True, debug=True,
        dcp4=dict(plan=plan, meta=(sl, bt, cu), qkv=qkv, cos_sin=cos_sin, qk_tab=qkt, kv=kv, idx=idx, sc=sc,
                  o_w=o_w, o_s=o_s, me=rank, dcp_rank=rank, row0=row0))
    out = dict(zip(dcp4_layer.DEBUG_OUTPUTS, dbg))
    out.update(xa=xa, kv=kv2, idx=idx2, sc=sc2)
    out["qrows"] = out["qrows"][:G * t]
    return out


@functools.lru_cache(maxsize=None)
def _run_cached(t, upto, row0, seed, long=False):
    w, meta, pages = _inputs(t, seed, *(((140000, 200000), 512) if long else ()))
    mesh = _mesh()
    rep = P()
    rows = P("x")

    def body(qkv, cos_sin, qkt, kv, idx, sc, o_w, o_s, rank):
        s = _served(qkv, cos_sin, qkt, kv, idx, sc, o_w, o_s, rank, meta, row0, t)
        m = _mkb(qkv, cos_sin, qkt, kv, idx, sc, o_w, o_s, rank, meta, row0, t, upto)
        m["scores"] = jnp.where(s["live"], m["scores"], 0.0)
        s.pop("live")
        return s, m
    names = ("q", "kg", "vg", "iqg", "kv", "idx", "sc", "qrows", "scores", "cand", "qrot", "attn", "xa")
    out_specs = ({n: rows for n in names}, {n: rows for n in names})
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(rows, rep, rep, rows, rows, rows, rep, rep, rows),
                              out_specs=out_specs, check_vma=False))
    s, m = f(w["qkv"], w["cos_sin"], w["qkt"], w["kv"], w["idx"], w["sc"], w["o_w"], w["o_s"], w["rank"])
    return jax.tree.map(np.asarray, s), jax.tree.map(np.asarray, m)


# The outputs each stage completes (cumulative checks: every stage up to `upto`).
CHECKS = {"rope": ("q",), "kvag": ("kg", "vg", "iqg", "qrot"), "write": ("kv", "idx", "sc"),
          "idx": ("qrows", "scores"), "cands": ("cand",), "attn": ("attn",), "oproj": ("xa",)}


def _bits(x):
    x = np.ascontiguousarray(x)
    return x.view({1: np.uint8, 2: np.uint16, 4: np.uint32}[x.dtype.itemsize])


def _check(t, upto, row0=0, seed=0, long=False):
    s, m = _run_cached(t, upto, row0, seed, long)
    bad = {}
    for st in dcp4_layer.STAGES[:dcp4_layer.STAGES.index(upto) + 1]:
        for n in CHECKS[st]:
            nd = int((_bits(s[n]) != _bits(m[n])).sum())
            if nd:
                a, b = s[n].astype(np.float32), m[n].astype(np.float32)
                bad[n] = (nd, s[n].size, float(np.nanmax(np.abs(a - b))) if a.dtype.kind == "f" else None)
    assert not bad, bad


@pytest.mark.parametrize("upto", ["rope", "kvag", "write"])
def test_front_t96(upto):
    _check(96, upto)


@pytest.mark.parametrize("t", BUCKETS)
def test_layer_bitwise(t):
    _check(t, "oproj", row0=4 if t % 64 else 0)


def test_layer_bitwise_long_ctx_t96():
    """Contexts of 140k-200k tokens: several 256-page indexer groups per request on every rank (the work list's
    second / later groups, the ring's steady state), 512 pages per request."""
    _check(96, "oproj", long=True)


def test_kv_gather_two_lanes():
    """Stage 2 alone on the 8-rank 1-D mesh (2 lanes of 4): rank r = 4 lane + 2 h + j receives, per KV head h' of
    its lane, the token half j' from rank 4 lane + 2 h' + j' (gather_group_kv's layout), never a byte of the other
    lane (lane_axis device ids)."""
    from jax.experimental.pallas import tpu as pltpu
    from vllm_torchtpu.kernels.experimental.mkb import dcp4_stage
    n, t = 8, 32
    mesh = Mesh(np.array(jax.devices()[:n]), ("x",))
    x = jnp.asarray(np.random.default_rng(0).standard_normal((n * t, 3 * D))).astype(BF16)

    def per_rank(xr):
        me = jax.lax.axis_index("x").reshape(1).astype(I32)
        dr = jax.lax.rem(me, DCP)
        axis = dcp4_stage.lane_axis("x", DCP)

        def kern(me_s, dr_s, x_h, o_h, xs, os_, send, recv, sem):
            axis.me_ref = me_s
            c = pltpu.make_async_copy(x_h, xs, sem.at[0])
            c.start()
            c.wait()
            srcs = [xs.at[:, pl.ds(i * D, D)] for i in range(3)]
            dsts = [os_.at[i] for i in range(3)]
            dcp4_layer.kv_gather(dr_s, srcs, dsts, send, recv, axis, dcp=DCP, reps=2, interpret=True)()
            c = pltpu.make_async_copy(os_, o_h, sem.at[0])
            c.start()
            c.wait()
        return pl.pallas_call(
            kern, interpret=True,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2, grid=(1,), in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec(memory_space=pl.ANY),
                scratch_shapes=[pltpu.VMEM((t, 3 * D), BF16), pltpu.VMEM((3, G, t, D), BF16),
                                pltpu.SemaphoreType.DMA((3, DCP)), pltpu.SemaphoreType.DMA((3, DCP)),
                                pltpu.SemaphoreType.DMA((1,))]),
            out_shape=jax.ShapeDtypeStruct((3, G, t, D), BF16))(me, dr, xr)[None]
    out = jax.jit(jax.shard_map(per_rank, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False))(x)
    out, xs = np.asarray(out).view(np.uint16), np.asarray(x).view(np.uint16).reshape(n, t, 3, D)
    half = t // 2
    for r in range(n):
        lane = r // DCP
        for hh in range(G):
            for j in range(2):
                src = lane * DCP + 2 * hh + j
                np.testing.assert_array_equal(out[r, :, hh, j * half:(j + 1) * half],
                                              xs[src, j * half:(j + 1) * half].transpose(1, 0, 2))
