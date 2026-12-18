# SPDX-License-Identifier: Apache-2.0
"""MKB step prologue, DCP 4 (mkb/prologue.py, PrologueCfg.dcp4): every field equals, bitwise, the operand the served
per-layer code hands its kernels at c48 / c56 decode (DCP 4, TP 8, G = 2 KV heads per DCP group, int4 caches, the
served c48 env: served_env.C48 with the S0 arm's flags, INDEX_HEADS_FOLDED_SCALES off as in the served c48 / c56
argv), for the decode buckets T96 / T128 / T192 / T256 (S48) and T288 (S56), all 4 DCP ranks.

Served operands are captured as in test_mkb_prologue.py: msa_dcp.msa_write_and_candidates_dcp (the score op:
write, folded two-head indexer, slot candidates -> packed [T, 64]) and mkb.dcp4_stage.attend_merged (the stage)
run eagerly with pallas_call replaced by a recorder. The indexer stub returns row r = r, so the scores the
candidates kernel receives are the served composed column of each (head, token) row (`col_rows`).

Also: the served indexer plan at these buckets is token-major 16-row small tiles with max_large >= 1 (the large class
compiled in the decode conditional, never taken: decode requests have 16 folded rows), and INDEXER_DECODE_TIGHT
rows32 leaves the small plan bit for bit unchanged (it only drops the large class); negative controls."""

import contextlib
import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402

from vllm_torchtpu.kernels import tight_vmem  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import dcp4_stage  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import prologue as pro  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import served_env  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4, msa_indexer  # noqa: E402

P, NB, PAGE, D, TOPK, ROPE, DCP, G, HL = 2048, 600, 128, 128, 16, 64, 4, 2, 8
BUCKETS = {96: 48, 128: 48, 192: 48, 256: 48, 288: 56}  # T -> S (c48: max_num_seqs 48; c56 T288: 56)
# The served c48 perf argv's attention flags beyond served_env.C48 (S0 arm), and the one C48 sets that the argv
# does not (INDEX_HEADS_FOLDED_SCALES: tested both ways).
S0 = {"TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS": "256", "TPU_MINIMAX_M3_FP4_SCORE_GLUE_OPT": "1",
      "TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES": "65536"}
HEADS_SCALES = "TPU_MINIMAX_M3_INDEX_HEADS_FOLDED_SCALES"


@pytest.fixture(autouse=True)
def _served(monkeypatch):
    for k, v in {**served_env.C48, **S0}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv(HEADS_SCALES, raising=False)
    monkeypatch.delenv(msa_indexer.DECODE_TIGHT_ENV, raising=False)
    jax.clear_caches()
    yield


def _reqs(T, S, seed):
    """Decode-like slots: MTP rows 1..8 (mostly 8), empty slots, page / DCP-block (512-token) crossings, long
    contexts (several 256-page indexer groups per rank), a 1M-token request (the table's last column), >= 1
    padding row."""
    rng = np.random.default_rng(seed)
    edge = [127, 128, 129, 511, 512, 513, 2048 * 512, 300_000, 140_000, 1, 8]
    reqs, rows = [], 0
    for j in range(S):
        if j % 7 == 3:
            reqs.append((0, 0))
            continue
        q = int(rng.choice([8, 8, 8, 8, 1, 3, 5, 7]))
        if rows + q > T - 1 - (j % 2):
            break
        ctx = edge[j] if j < len(edge) else int(rng.integers(q, 200_000))
        reqs.append((max(ctx, q), q))
        rows += q
    return reqs


def _step(T, S, seed=0):
    reqs = _reqs(T, S, seed)
    rng = np.random.default_rng(seed + 100)
    seq_lens = np.zeros(S, np.int32)
    cu = np.zeros(S + 1, np.int32)
    positions = np.zeros(T, np.int32)
    bt = np.zeros((S, P), np.int32)
    for j, (ctx, q) in enumerate(reqs):
        seq_lens[j] = ctx
        cu[j + 1] = cu[j] + q
        positions[cu[j]:cu[j + 1]] = np.arange(ctx - q, ctx)
        blocks = -(-ctx // (DCP * PAGE))
        bt[j, :blocks] = rng.integers(0, NB, blocks)  # only page ids matter here
    cu[len(reqs) + 1:] = cu[len(reqs)]
    assert 0 < cu[-1] < T
    is_padding = np.arange(T + 8) >= cu[-1]
    rows = int(seq_lens.max()) + 1
    bits = rng.integers(0, 1 << 15, (rows, ROPE), dtype=np.uint16) & np.uint16(0xBFFF)
    return dict(seq_lens=jnp.asarray(seq_lens), block_tables=jnp.asarray(bt.reshape(-1)),
                query_start_loc=jnp.asarray(cu), request_distribution=jnp.asarray([0, 0, len(reqs)], jnp.int32),
                positions=jnp.asarray(positions), is_padding=jnp.asarray(is_padding),
                cos_sin_cache=jnp.asarray(bits.view(jnp.bfloat16)))


@functools.cache
def _caches(seed=1):
    rng = np.random.default_rng(seed)
    kv = jnp.asarray(rng.integers(0, 256, (NB, 16, 4, 2 * G * D)), jnp.uint8)
    index = jnp.asarray(rng.integers(0, 256, (NB, 17, 4, D)), jnp.uint8)
    scale = jnp.asarray(rng.uniform(0.05, 0.2, (NB, msa_fp4.scale_rows(G), PAGE)), jnp.float32)
    return kv, index, scale


@contextlib.contextmanager
def _recorder():
    calls = {}

    def fake(kernel, *, out_shape, name=None, grid_spec=None, **kw):
        def run(*ops):
            calls.setdefault(name, []).append(dict(
                ops=[np.asarray(o) if isinstance(o, jax.Array) else o for o in ops],
                grid=None if grid_spec is None else tuple(int(g) for g in grid_spec.grid)))
            outs = out_shape if isinstance(out_shape, (list, tuple)) else [out_shape]
            res = []
            for o in outs:
                if name == "minimax_m3_msa_block_scores":  # row r = r: the served gather returns col
                    res.append(jnp.broadcast_to(
                        jnp.arange(o.shape[-2], dtype=o.dtype)[:, None], o.shape))
                else:
                    res.append(jnp.zeros(o.shape, o.dtype))
            return res if isinstance(out_shape, (list, tuple)) else res[0]
        return run

    real_pl, real_tv = pl.pallas_call, tight_vmem.pallas_call
    pl.pallas_call = fake
    tight_vmem.pallas_call = fake
    try:
        with jax.disable_jit():
            yield calls
    finally:
        pl.pallas_call, tight_vmem.pallas_call = real_pl, real_tv


def _served_operands(T, meta, rank, row0=0):
    kv, index, scale = _caches()
    rng = np.random.default_rng(T)
    bf = lambda *s: jnp.asarray(rng.standard_normal(s)).astype(jnp.bfloat16)  # noqa: E731
    k, v, iq = (bf(T, G, D) for _ in range(3))
    ik = bf(T, D)
    q = bf(T, HL, D)
    args = (meta["seq_lens"], meta["block_tables"], meta["query_start_loc"])
    r = jnp.asarray([rank], jnp.int32)
    sc = msa_fp4.with_row0(scale, row0)
    with _recorder() as calls:
        out = msa_dcp.msa_write_and_candidates_dcp(
            k, v, iq, ik, kv, index, *args, meta["request_distribution"], topk=TOPK, init_blocks=0,
            local_blocks=1, rank=r, dcp=DCP, scale_cache=sc, decode_rows=8)
        cand = out[3]
        assert cand.shape == (T, G * 2 * TOPK)
        dcp4_stage.attend_merged(r, q, kv, sc, cand, *args, axis="x", dcp=DCP, sm_scale=D ** -0.5, topk=TOPK)
    return calls


def _prologue(T, meta, rank, **kw):
    kv, index, _ = _caches()
    cfg = pro.PrologueCfg(kv_cache=jax.ShapeDtypeStruct(kv.shape, kv.dtype),
                          index_cache=jax.ShapeDtypeStruct(index.shape, index.dtype), dcp=DCP, dcp4=True,
                          index_heads=G, **kw)
    m = pro.StepMeta(dcp_rank=jnp.asarray([rank], jnp.int32), **meta)
    plan = jax.jit(functools.partial(pro.prologue, T=T, cfg=cfg))(m)
    return jax.tree.map(np.asarray, plan)


def _compare(plan, served, meta, T, col=True):
    """[(field, prologue value, served value)] for every field the DCP 4 step uses."""
    (w,) = served["minimax_m3_msa_write_runs"]
    (ix,) = served["minimax_m3_msa_block_scores"]
    (st,) = served["minimax_m3_mkb_dcp4_attend"]
    pairs = []
    if plan.write_fp4:
        # msa_write.write_fp4_runs' operands: (num_runs, run pages padded to [1, lanes], concat of the 4 tables)
        n, run_pages, tables = w["ops"][:3]
        pairs += [("num_runs", plan.num_runs, n), ("run_page", plan.run_page, run_pages[0, :plan.max_runs]),
                  ("run_pad", run_pages[0, plan.max_runs:], np.zeros_like(run_pages[0, plan.max_runs:])),
                  ("run_tables", np.concatenate([plan.run_page, plan.run_lo, plan.run_hi, plan.run_tok0]), tables)]
    else:
        pairs += [("pages", plan.pages, w["ops"][0]), ("slots", plan.slots, w["ops"][1])]
    pairs += [("work", plan.work, ix["ops"][0]), ("tile_info", plan.tile_info, ix["ops"][1]),
              ("seq_pages", plan.seq_pages, ix["ops"][2]), ("table", plan.table, ix["ops"][5]),
              ("nwork", plan.nwork, np.asarray(ix["grid"], np.int32)),
              ("local_page", plan.local_page, st["ops"][3]), ("local_limit", plan.local_limit, st["ops"][4]),
              ("base", plan.base, st["ops"][5]), ("attn_table", plan.attn_table, st["ops"][6]),
              ("cos_sin", plan.cos_sin.view(np.uint16),
               np.asarray(meta["cos_sin_cache"]).view(np.uint16)[np.asarray(meta["positions"])]),
              ("ka_valid", plan.ka_valid, ~np.asarray(meta["is_padding"]).reshape(-1)[:T])]
    if col:  # the folded layout (the heads layout reads the unpadded [T, G, D] queries and has no row gather)
        pairs.append(("q_rows_pad", np.int32(plan.q_pad), np.int32(ix["ops"][3].shape[0] - G * T)))
        (cs,) = served["minimax_m3_msa_dcp_candidates"]
        scores = np.asarray(cs["ops"][2]).reshape(G * T, -1)
        pairs.append(("col_rows", plan.col_rows, scores[:, 0].astype(np.int32)))
    return pairs


@pytest.mark.parametrize("T", sorted(BUCKETS))
@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_prologue_dcp4_matches_served_bitwise(T, rank):
    S = BUCKETS[T]
    meta = _step(T, S, seed=T)
    served = _served_operands(T, meta, rank)
    plan = _prologue(T, meta, rank)
    assert plan.sp is None and plan.words is None and plan.attn_pos is None
    assert plan.write_fp4 and plan.block_q == 16 and plan.pages_per_step == 256
    assert int(served["minimax_m3_msa_block_scores"][0]["grid"][0]) > len(meta["seq_lens"]) // 2  # long requests
    for name, got, want in _compare(plan, served, meta, T):
        assert got.dtype == want.dtype, name
        assert got.shape == want.shape, (name, got.shape, want.shape)
        np.testing.assert_array_equal(got, want, err_msg=name)
    # the same plan for every layer: row0 (4 * (layer % 2)) is a body static / the scale view, not an operand
    served4 = _served_operands(T, meta, rank, row0=4)
    for name, got, want in _compare(plan, served4, meta, T):
        np.testing.assert_array_equal(got, want, err_msg=f"row0=4 {name}")


@pytest.mark.parametrize("T", [128, 288])
def test_prologue_dcp4_heads_folded_scales_arm(monkeypatch, T):
    """INDEX_HEADS_FOLDED_SCALES=1 (served_env.C48; not in the served argv): non-uniform steps take the folded
    branch (all fields as above); a uniform step (every request 8 rows) takes the heads layout, whose kernel gets
    the same plan operands (its queries unpadded [T, G, D] and no row gather: no q_rows_pad / col_rows)."""
    monkeypatch.setenv(HEADS_SCALES, "1")
    S = BUCKETS[T]
    meta = _step(T, S, seed=T)
    served = _served_operands(T, meta, 2)
    plan = _prologue(T, meta, 2)
    for name, got, want in _compare(plan, served, meta, T):
        np.testing.assert_array_equal(got, want, err_msg=name)
    n = T // 8 - 1  # uniform: n requests of 8 rows, 8 padding rows
    sl = np.zeros(S, np.int32)
    sl[:n] = np.arange(n) * 9973 + 600
    cu = np.minimum(np.arange(S + 1), n) * 8
    pos = np.zeros(T, np.int32)
    for j in range(n):
        pos[cu[j]:cu[j + 1]] = np.arange(sl[j] - 8, sl[j])
    meta_u = dict(meta, seq_lens=jnp.asarray(sl), query_start_loc=jnp.asarray(cu, jnp.int32),
                  request_distribution=jnp.asarray([0, 0, n], jnp.int32), positions=jnp.asarray(pos),
                  is_padding=jnp.asarray(np.arange(T + 8) >= cu[-1]))
    served_u = _served_operands(T, meta_u, 2)
    plan_u = _prologue(T, meta_u, 2)
    for name, got, want in _compare(plan_u, served_u, meta_u, T, col=False):
        np.testing.assert_array_equal(got, want, err_msg=f"uniform {name}")


@pytest.mark.parametrize("T", sorted(BUCKETS))
def test_served_plan_and_tight_rows32(monkeypatch, T):
    """The served indexer plan at the DCP 4 buckets: token-major, 16-row tiles, 256-page groups, max_large =
    min(S, 2T // 129) >= 1 (large class compiled, never taken at decode). DECODE_TIGHT rows32 only zeroes max_large:
    the small plan and every prologue field are bit for bit the same."""
    S = BUCKETS[T]
    meta = _step(T, S, seed=T)
    _, index, _ = _caches()
    args = (jnp.zeros((G * T, 1, D), jnp.bfloat16), index, meta["seq_lens"], meta["block_tables"],
            G * meta["query_start_loc"], meta["request_distribution"][2])
    from vllm_torchtpu.models.minimax_m3.kernels import msa
    plan = msa_indexer.class_plan(*args, fp8_q=False, **msa.block_score_options(G))
    assert plan.token_major and plan.small_block_q == 16 and plan.max_large == min(S, 2 * T // 129) >= 1
    base = _prologue(T, meta, 1)
    monkeypatch.setenv(msa_indexer.DECODE_TIGHT_ENV, "rows32")
    jax.clear_caches()
    tight = msa_indexer.class_plan(*args, fp8_q=False, **msa.block_score_options(G))
    assert tight.max_large == 0 and tight.small.keywords["max_tiles"] == plan.small.keywords["max_tiles"]
    got = _prologue(T, meta, 1)
    for a, b in zip(jax.tree.leaves(base), jax.tree.leaves(got)):
        np.testing.assert_array_equal(a, b)
    assert (base.max_tiles, base.q_pad, base.block_q) == (got.max_tiles, got.q_pad, got.block_q)


def test_prologue_dcp4_negative_control():
    """Another rank or one request one token longer must differ from the served operands where it should."""
    T = 192
    meta = _step(T, BUCKETS[T], seed=T)
    served = _served_operands(T, meta, 0)
    other = {n for n, g, w in _compare(_prologue(T, meta, 1), served, meta, T) if not np.array_equal(g, w)}
    assert {"local_page", "seq_pages"} <= other and {"run_page", "pages"} & other
    assert "local_limit" not in other and "base" not in other
    bumped = dict(meta, seq_lens=meta["seq_lens"].at[0].add(1))
    diff = {n for n, g, w in _compare(_prologue(T, bumped, 0), served, meta, T) if not np.array_equal(g, w)}
    assert "local_limit" in diff
    assert "table" not in diff and "attn_table" not in diff and "cos_sin" not in diff


def test_prologue_dcp4_bounds():
    """T up to dcp4_stage.MAX_TOKENS with dcp4 (the DCP 2 path keeps msa_dcp_fused.MAX_TOKENS); dcp4 needs DCP 4."""
    kv, index, _ = _caches()
    sds = dict(kv_cache=jax.ShapeDtypeStruct(kv.shape, kv.dtype),
               index_cache=jax.ShapeDtypeStruct(index.shape, index.dtype))
    meta = _step(288, 56, seed=288)
    m = pro.StepMeta(dcp_rank=jnp.asarray([0], jnp.int32), **meta)
    with pytest.raises(ValueError, match="decode steps"):
        pro.prologue(m, T=288, cfg=pro.PrologueCfg(**sds, dcp=DCP))
    with pytest.raises(ValueError, match="dcp4 takes"):
        pro.prologue(m, T=288, cfg=pro.PrologueCfg(**sds, dcp=2, dcp4=True, index_heads=G))
    with pytest.raises(NotImplementedError, match="folded index heads"):
        pro.prologue(m, T=96, cfg=pro.PrologueCfg(**sds, dcp=DCP, index_heads=G))


@pytest.mark.parametrize("q_len,ok", [(8, True), (64, True), (65, False)])
def test_small_ok_flags_large_class_steps(q_len, ok):
    """StepPlan.small_ok (dcp4): False iff a request has more than dcp4_layer.LARGE_Q_BOUND = 64 query rows (its G = 2
    folded rows exceed the small class's block_q 128): the steps the MKB DCP 4 layer does not serve; and
    mkb_backbone.large_q_bound gives the router that bound for attn_kind dcp4."""
    from vllm_torchtpu.kernels.experimental.mkb import dcp4_layer
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone
    T, S = 128, 48
    meta = _step(T, S, seed=3)
    cu = np.asarray(meta["query_start_loc"]).copy()
    sl = np.asarray(meta["seq_lens"]).copy()
    # request 0 takes q_len rows (a prefill tail at q_len > 64), the rest as before, shifted
    lens = np.diff(cu)
    lens[0] = q_len
    tot = np.cumsum(lens)
    keep = tot < T
    lens = np.where(keep, lens, 0)
    cu = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    sl[0] = max(int(sl[0]), q_len)
    nreq = int(np.sum(lens > 0))
    meta = dict(meta, query_start_loc=jnp.asarray(cu), seq_lens=jnp.asarray(sl),
                request_distribution=jnp.asarray([0, 0, len(lens)], jnp.int32))
    del nreq
    plan = _prologue(T, meta, 0)
    assert bool(plan.small_ok) is ok
    assert dcp4_layer.LARGE_Q_BOUND == 64

    class _P:
        mode, attn_kind = "attn", "dcp4"
    assert mkb_backbone.large_q_bound(_P()) == 64
