# SPDX-License-Identifier: Apache-2.0
"""MKB step prologue (mkb/prologue.py): every field equals, bitwise, the operand the served per-layer code hands
its kernels at c16 decode (DCP 2, fp4 caches, OPT rows+mt+pk+rp+et+cs, indexer noclamp+defer+lanes), for T8 / T16
/ T24 / T32 decode-like steps (MTP rows 1..8, empty slots, page / DCP-block crossings, padding rows, a 1M-token
request at the table's end), both DCP ranks; plus negative controls and the served-jaxpr check of the plan_only hook.

The served operands are captured by running the served functions (msa_dcp.msa_write_and_candidates_dcp with
return_scores, msa_dcp_fused.fused_attend_and_merge with from_scores) eagerly with pallas_call replaced by a
recorder: no kernel runs, the recorder keeps each call's operands. The indexer stub returns row r = r, so the
served `scores` rows are the served `col`."""

import contextlib
import functools
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402

from vllm_torchtpu.kernels import tight_vmem  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import prologue as pro  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_dcp_fused, msa_fp4, msa_indexer  # noqa: E402

S, P, NB, PAGE, D, TOPK, ROPE = 32, 4096, 2400, 128, 128, 16, 64
FROM = dict(init_blocks=0, local_blocks=1, depth=6)
BASE_SHA = "5448167a28"
# (context length after the step, query rows) per slot; (0, 0) = empty slot. Rows sum to T minus padding rows.
REQS = {
    8: [(130, 3), (0, 0), (50, 2), (128 * 300 + 5, 1)],  # 127|128|129 crosses a page (and a DCP block); 2 pad rows
    16: [(256 + 2, 8), (1, 1), (0, 0), (128 * 4096 * 2, 4), (129, 1)],  # 1M tokens: last table column; 2 pad
    24: [(128 * 7 + 3, 5), (8, 8), (0, 0), (40000, 7), (384 + 1, 2), (0, 0)],  # 2 pad
    32: [(128 * 33, 8), (65537, 8), (0, 0), (300, 8), (5, 4), (128 * 512 + 1, 1)],  # 3 pad
}


@pytest.fixture(autouse=True)
def _served(monkeypatch):
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, "rows+mt+pk+rp+et+cs")
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS", "6")
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "noclamp+defer+lanes")
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS", "512")
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS", "64")
    jax.clear_caches()
    yield


def _step(T, reqs, seed=0):
    rng = np.random.default_rng(seed)
    seq_lens = np.zeros(S, np.int32)
    cu = np.zeros(S + 1, np.int32)
    positions = np.zeros(T, np.int32)
    bt = np.zeros((S, P), np.int32)
    perm = rng.permutation(NB)
    at = 0
    for j, (ctx, q) in enumerate(reqs):
        seq_lens[j] = ctx
        cu[j + 1] = cu[j] + q
        positions[cu[j]:cu[j + 1]] = np.arange(ctx - q, ctx)
        blocks = -(-ctx // (2 * PAGE))
        # Pool reuse past NB (only page ids matter here); random ids, every id < NB.
        bt[j, :blocks] = perm[(at + np.arange(blocks)) % NB]
        at += blocks
    cu[len(reqs) + 1:] = cu[len(reqs)]
    assert cu[-1] < T
    is_padding = np.arange(T + 8) >= cu[-1]
    meta = dict(seq_lens=jnp.asarray(seq_lens), block_tables=jnp.asarray(bt.reshape(-1)),
                query_start_loc=jnp.asarray(cu), request_distribution=jnp.asarray([0, 0, len(reqs)], jnp.int32),
                positions=jnp.asarray(positions), is_padding=jnp.asarray(is_padding))
    # rotary rows up to the longest request (positions to 1M): random bf16 bit patterns (finite)
    rows = int(seq_lens.max()) + 1
    bits = rng.integers(0, 1 << 15, (rows, ROPE), dtype=np.uint16) & np.uint16(0xBFFF)
    meta["cos_sin_cache"] = jnp.asarray(bits.view(jnp.bfloat16))
    return meta


def _caches(seed=1):
    rng = np.random.default_rng(seed)
    kv = jnp.asarray(rng.integers(0, 256, (NB, 16, 4, 2 * D)), jnp.uint8)
    index = jnp.asarray(rng.integers(0, 256, (NB, 17, 4, D)), jnp.uint8)
    scale = jnp.asarray(rng.uniform(0.05, 0.2, (NB, msa_fp4.scale_rows(1), PAGE)), jnp.float32)
    return kv, index, scale


@contextlib.contextmanager
def _recorder():
    calls = {}

    def fake(kernel, *, out_shape, name=None, grid_spec=None, **kw):
        def run(*ops):
            calls[name] = dict(ops=[np.asarray(o) if isinstance(o, jax.Array) else o for o in ops],
                               grid=None if grid_spec is None else tuple(int(g) for g in grid_spec.grid))
            outs = out_shape if isinstance(out_shape, (list, tuple)) else [out_shape]
            res = []
            for o in outs:
                if name == "minimax_m3_msa_block_scores":  # row r = r: the served gather returns col
                    res.append(jnp.broadcast_to(jnp.arange(o.shape[0], dtype=o.dtype)[:, None], o.shape))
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


def _served_operands(T, meta, rank, caches, row0=2):
    kv, index, scale = caches
    rng = np.random.default_rng(T)
    bf = lambda *s: jnp.asarray(rng.standard_normal(s)).astype(jnp.bfloat16)  # noqa: E731
    k, v, iq = (bf(T, 1, D) for _ in range(3))
    ik = bf(T, D)
    q = bf(8, T, D)
    args = (meta["seq_lens"], meta["block_tables"], meta["query_start_loc"])
    with _recorder() as calls:
        out = msa_dcp.msa_write_and_candidates_dcp(
            k, v, iq, ik, kv, index, *args, meta["request_distribution"], topk=TOPK, init_blocks=0,
            local_blocks=1, rank=jnp.asarray([rank], jnp.int32), dcp=2,
            scale_cache=msa_fp4.with_row0(scale, row0), return_scores=True, decode_rows=8)
        scores = out[3]
        msa_dcp_fused.fused_attend_and_merge(
            jnp.asarray([rank], jnp.int32), q, kv, scores, *args, msa_fp4.with_row0(scale, row0),
            jnp.asarray(msa_fp4.hadamard(D), jnp.bfloat16), axis="x", dcp=2, sm_scale=D ** -0.5, topk=TOPK,
            from_scores=FROM)
    calls["col"] = np.asarray(scores)[:, 0, 0].astype(np.int32)
    return calls


def _prologue(T, meta, rank, caches):
    kv, index, _ = caches
    cfg = pro.PrologueCfg(kv_cache=jax.ShapeDtypeStruct(kv.shape, kv.dtype),
                          index_cache=jax.ShapeDtypeStruct(index.shape, index.dtype))
    m = pro.StepMeta(dcp_rank=jnp.asarray([rank], jnp.int32), **meta)
    plan = jax.jit(functools.partial(pro.prologue, T=T, cfg=cfg))(m)
    return jax.tree.map(np.asarray, plan)


def _compare(plan, served, meta, T):
    """[(field, prologue value, served value)] for every field."""
    w = served["minimax_m3_msa_write_runs"]["ops"]
    ix = served["minimax_m3_msa_block_scores"]
    fu = served["minimax_m3_msa_dcp_fused_decode"]["ops"]
    pairs = []
    if plan.write_fp4:
        # msa_write.write_fp4_runs' operands: (num_runs, run pages padded to [1, lanes], concat of the 4 tables)
        n, run_pages, tables = w[:3]
        pairs += [("num_runs", plan.num_runs, n), ("run_page", plan.run_page, run_pages[0, :plan.max_runs]),
                  ("run_pad", run_pages[0, plan.max_runs:], np.zeros_like(run_pages[0, plan.max_runs:])),
                  ("run_lo", plan.run_lo, tables[plan.max_runs:2 * plan.max_runs]),
                  ("run_hi", plan.run_hi, tables[2 * plan.max_runs:3 * plan.max_runs]),
                  ("run_tok0", plan.run_tok0, tables[3 * plan.max_runs:])]
    else:
        pairs += [("pages", plan.pages, w[0]), ("slots", plan.slots, w[1])]
    pairs += [("work", plan.work, ix["ops"][0]), ("tile_info", plan.tile_info, ix["ops"][1]),
              ("seq_pages", plan.seq_pages, ix["ops"][2]), ("table", plan.table, ix["ops"][5]),
              ("nwork", plan.nwork, np.asarray(ix["grid"], np.int32)), ("col", plan.col, served["col"]),
              ("q_rows_pad", np.int32(plan.q_pad), np.int32(ix["ops"][3].shape[0] - T)),
              ("sp", plan.sp, fu[0]), ("words", plan.words, fu[3]), ("attn_pos", plan.attn_pos, fu[4]),
              ("attn_table", plan.attn_table, fu[5]),
              ("cos_sin", plan.cos_sin.view(np.uint16),
               np.asarray(meta["cos_sin_cache"]).view(np.uint16)[np.asarray(meta["positions"])]),
              ("ka_valid", plan.ka_valid, ~np.asarray(meta["is_padding"]).reshape(-1)[:T])]
    return pairs


@pytest.mark.parametrize("T", [8, 16, 24, 32])
@pytest.mark.parametrize("rank", [0, 1])
def test_prologue_matches_served_bitwise(T, rank):
    meta, caches = _step(T, REQS[T], seed=T), _caches()
    served = _served_operands(T, meta, rank, caches)
    plan = _prologue(T, meta, rank, caches)
    assert plan.write_fp4 == (T % 16 == 0)
    assert int(served["minimax_m3_msa_block_scores"]["grid"][0]) > len(REQS[T])  # long requests: several groups
    for name, got, want in _compare(plan, served, meta, T):
        assert got.dtype == want.dtype, name
        np.testing.assert_array_equal(got, want, err_msg=name)
    # the same plan for every layer: row0 (2 * (layer % 4)) is a body static, not an operand
    served6 = _served_operands(T, meta, rank, caches, row0=6)
    for name, got, want in _compare(plan, served6, meta, T):
        np.testing.assert_array_equal(got, want, err_msg=f"row0=6 {name}")


@pytest.mark.parametrize("T", [16, 24])
def test_prologue_negative_control(T):
    """A prologue built from slightly different metadata (one request one token longer: its last token moves to
    the next slot / page) or for the other DCP rank must differ from the served operands where it should."""
    meta, caches = _step(T, REQS[T], seed=T), _caches()
    served = _served_operands(T, meta, 0, caches)
    other_rank = {n: g for n, g, w in _compare(_prologue(T, meta, 1, caches), served, meta, T)
                  if not np.array_equal(g, w)}
    assert {"sp", "words", "seq_pages"} <= set(other_rank)
    assert {"run_page", "pages"} & set(other_rank)
    bumped = dict(meta, seq_lens=meta["seq_lens"].at[0].add(1))
    diff = {n for n, g, w in _compare(_prologue(T, bumped, 0, caches), served, meta, T) if not np.array_equal(g, w)}
    assert {"words", "attn_pos"} <= diff
    assert {"num_runs", "run_page", "run_lo", "run_hi", "run_tok0", "pages", "slots"} & diff
    assert "table" not in diff and "cos_sin" not in diff


def test_plan_only_unused_keeps_served_jaxpr():
    """_class_scores without plan_only traces to the same jaxpr as the base commit's (the served kernels, their
    operands and the col gather unchanged)."""
    root = Path(__file__).resolve().parents[3]
    rel = "src/vllm_torchtpu/models/minimax_m3/kernels/msa_indexer.py"
    try:
        src = subprocess.run(["git", "-C", str(root), "show", f"{BASE_SHA}:{rel}"], capture_output=True,
                             check=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"base commit {BASE_SHA} not available")
    path = Path("/tmp") / f"msa_indexer_base_{BASE_SHA}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("msa_indexer_base", path)
    base = importlib.util.module_from_spec(spec)
    sys.modules["msa_indexer_base"] = base
    spec.loader.exec_module(base)
    kv, index, _ = _caches()
    for T in (8, 16, 32):
        meta = _step(T, REQS[T], seed=T)
        iq = jnp.zeros((T, 1, D), jnp.bfloat16)
        args = (iq, index, meta["seq_lens"], meta["block_tables"], meta["query_start_loc"],
                meta["request_distribution"][2])
        kw = dict(block_q=128, large_block_q=512, pages_per_step=32, small_pages_per_step=128,
                  transposed_tile_q=8, fp8_q=False)
        got = str(jax.make_jaxpr(functools.partial(msa_indexer.block_scores, **kw))(*args))
        want = str(jax.make_jaxpr(functools.partial(base.block_scores, **kw))(*args))
        assert got == want, T


@pytest.mark.parametrize("T", [8, 16, 24, 32])
@pytest.mark.parametrize("rank", [0, 1])
def test_c32_prologue_runs_match_padded_write_plan(monkeypatch, T, rank):
    """c32_prologue's write run tables (the ws program's fp4 write) equal MODE=full's: layer_adapter.write_plan of
    the c16 prologue = layer.padded_write_plan at T8 / T24 (16-row padded write, padding pages -1), the served
    write_fp4_runs tables at T16 / T32; and max_runs is that of write_rows(T) rows."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_prologue
    from vllm_torchtpu.kernels.experimental.mkb import layer as ly
    from vllm_torchtpu.kernels.experimental.mkb import layer_adapter as la
    meta, caches = _step(T, REQS[T], seed=T), _caches()
    kv, index, scale = caches
    ref = la.write_plan(_prologue(T, meta, rank, caches), NB, S)
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, "pair+rows+mt+rls+one+pv1+g32+ip+pes")
    jax.clear_caches()
    lane = jnp.asarray([1], jnp.int32)
    plan = c32_prologue.c32_prologue(
        meta["seq_lens"], meta["block_tables"], meta["query_start_loc"], meta["request_distribution"],
        jnp.asarray(msa_fp4.hadamard(D), jnp.bfloat16), num_tokens=T, dcp_rank=jnp.asarray([rank], jnp.int32),
        lane=lane, lanes=4, kv_cache=kv, index_cache=index, scale_cache=scale, dcp=2, topk=TOPK)
    assert plan.max_runs == ref["max_runs"]
    assert ly.write_rows(T) == -(-T // 16) * 16
    for name, got, want in zip(("num_runs", "run_page", "run_lo", "run_hi", "run_tok0"), plan.runs, ref["tables"]):
        got, want = np.asarray(got), np.asarray(want)
        assert got.dtype == want.dtype, name
        np.testing.assert_array_equal(got, want, err_msg=name)
    assert int(np.asarray(plan.runs[0])[0]) > 0
