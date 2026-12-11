# SPDX-License-Identifier: Apache-2.0
"""c4 decode chain (mkb/c4_chain.py) on CPU (Pallas interpret):

- the MKB indexer stage takes the served c4 decode tiles (INDEXER_DECODE_OPT noclamp+defer+lanes+ds+spread+pages256+
  even): indexer_loop.decode_options equals what the served `_class_scores` hands the gridless loop, at the plan's
  256-page groups, and its scores equal the served gridded call's (and the c16 tiles', the items being bitwise);
- the step prologue builds the fused operands without "cs" (c4) and still refuses "ai";
- the c4 case factories: env, shared operands, every layer's caches compared (the pair's bitwise check runs on TPU:
  the stages' barrier rounds use remote semaphore signals, which the CPU interpreter does not implement).
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import indexer_loop  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_fp4, msa_indexer  # noqa: E402

S, D = 128, 128
PAGES_PER_SEQ = 512  # a multiple of 256: pages256 applies
CTX = [128 * 300 + 5, 50, 0, 128 * 512, 128 * 256 + 1, 128 * 33]
ROWS = {8: [1, 2, 1, 3, 1, 0], 16: [3, 1, 4, 5, 2, 1]}
C4_IDX = "noclamp+defer+lanes+ds+spread+pages256+even"
C16_IDX = "noclamp+defer+lanes"


def _case(seed, rows):
    rng = np.random.default_rng(seed)
    num = len(CTX)
    pool = num * PAGES_PER_SEQ + 8
    bt = rng.permutation(pool)[: num * PAGES_PER_SEQ].astype(np.int32)
    cu = np.zeros(num + 1, np.int32)
    cu[1:] = np.cumsum(rows)
    key = jax.random.PRNGKey(seed)
    nib = jax.random.randint(key, (pool, S, D), 0, 16, jnp.int32).astype(jnp.uint8)
    scl = jax.random.uniform(jax.random.fold_in(key, 1), (pool, D), jnp.float32, 0.01, 0.03)
    q = jax.random.normal(jax.random.fold_in(key, 2), (sum(rows), 1, D), jnp.float32)
    return [q.astype(jnp.bfloat16), msa_fp4.pack_rows(nib, scl), jnp.asarray(np.asarray(CTX, np.int32)),
            jnp.asarray(bt), jnp.asarray(cu), jnp.asarray(num, jnp.int32)]


def _plan(q, cache, seq_lens, bt, cu, num):
    return msa_indexer.class_plan(q, cache, seq_lens, bt, cu, num, interpret=True, fp8_q=False,
                                  **msa.block_score_options(1))


def _token_rows(args, loop):
    def f(*a):
        cs = _plan(*a).small(loop=loop)
        return cs.scores[cs.col]
    rows = np.asarray(jax.jit(f)(*args))
    seq_lens, cu = np.asarray(args[2]), np.asarray(args[4])
    return [rows[cu[r]:cu[r + 1], :-(-int(seq_lens[r]) // S)] for r in range(len(CTX)) if cu[r + 1] > cu[r]]


@pytest.fixture
def idx_env(monkeypatch):
    def set_(spec):
        monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", spec)
        jax.clear_caches()
    return set_


def test_decode_options_match_served(idx_env, monkeypatch):
    idx_env(C4_IDX)
    args = _case(5, ROWS[8])
    seen = {}

    def capture(work, tile_info, seq_pages, nwork, q_rows, index_cache, table, **kw):
        seen.update(kw)
        out = indexer_loop.out_shape(kw["max_tiles"], kw["pages_per_seq"], block_q=kw["block_q"],
                                     pages_per_step=kw["pages_per_step"])
        return jnp.zeros(out.shape, out.dtype)
    monkeypatch.setattr(indexer_loop, "block_scores_loop_call", capture)
    jax.jit(lambda *a: _plan(*a).small(loop=True).scores)(*args)
    assert seen["pages_per_step"] == 256, seen
    opts, slots = indexer_loop.decode_options(args[1].shape, args[1].dtype, seen["pages_per_step"])
    assert slots == seen["slots"]
    served = {k: seen[k] for k in opts}
    assert served == opts, (served, opts)
    assert opts["dyn_slot"] and opts["even_counts"] and opts["issue_chunks"] == 256 // 32
    # every option the served call passes that decode_options leaves out is at the kernel's default
    rest = {k: v for k, v in seen.items() if k not in opts and k not in (
        "max_tiles", "pages_per_seq", "block_q", "pages_per_step", "slots", "interpret")}
    assert rest == dict(fp8_q=False, fast_issue=False, quad=False, full_bodies=False, tail=0, token_scores=0,
                        unpaired=False, max_chunk=0, layer=None), rest


def test_decode_options_env_unset_is_c16(idx_env):
    idx_env("")
    opts, slots = indexer_loop.decode_options((10, 17, 4, D), jnp.uint8, 128)
    assert opts == indexer_loop.SERVED_V3_OPTIONS and slots == indexer_loop.SLOTS


@pytest.mark.parametrize("T", [8, 16])
def test_c4_stage_bitwise(idx_env, T):
    """The gridless stage with the c4 options == the served c4 gridded call == the c16 tiles (bitwise items)."""
    args = _case(11 + T, ROWS[T])
    idx_env(C4_IDX)
    served = _token_rows(args, loop=False)
    stage = _token_rows(args, loop=True)
    idx_env(C16_IDX)
    c16 = _token_rows(args, loop=True)
    assert sum(x.size for x in served) > 0
    for a, b, c in zip(served, stage, c16):
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(b, a)
        np.testing.assert_array_equal(c, a)


def test_c4_stage_negative_control(idx_env):
    """A wrong group width (128-page stage over the 256-page plan, the pre-port MKB under the c4 env) is caught."""
    idx_env(C4_IDX)
    args = _case(19, ROWS[8])
    served = _token_rows(args, loop=False)
    orig = indexer_loop.block_scores_loop_call

    def wrong(*a, pages_per_step, **kw):
        return orig(*a, pages_per_step=128, **{**kw, "issue_chunks": 2})
    import unittest.mock as um
    with um.patch.object(indexer_loop, "block_scores_loop_call", wrong):
        try:
            got = _token_rows(args, loop=True)
        except Exception:  # noqa: BLE001  (an out-of-plan read failing loudly also counts as caught)
            return
    assert any(not np.array_equal(g, s) for g, s in zip(got, served))


def test_prologue_without_cs(monkeypatch):
    from vllm_torchtpu.kernels.experimental.mkb import prologue
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", C4_IDX)
    cfg = cases.smoke(pages_per_seq=256)
    t = 8
    (sl, bt, cu, dist), pages = cases.step_meta(t, cfg, 0)
    kv = jax.ShapeDtypeStruct((pages, S // 8, 4, 2 * D), jnp.uint8)
    idx = jax.ShapeDtypeStruct((pages, S // 8 + 1, 4, D), jnp.uint8)
    meta = prologue.StepMeta(seq_lens=jnp.asarray(sl), block_tables=jnp.asarray(bt), query_start_loc=jnp.asarray(cu),
                             request_distribution=jnp.asarray(dist), positions=jnp.zeros((t,), jnp.int32),
                             dcp_rank=jnp.zeros((1,), jnp.int32), cos_sin_cache=jnp.zeros((t, 64), jnp.bfloat16))
    pcfg = prologue.PrologueCfg(kv_cache=kv, index_cache=idx)
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT", "rows+mt+pk+rp+et+rls+one+pv1+g32")
    plan = prologue.prologue(meta, T=t, cfg=pcfg)
    assert plan.pages_per_step == 256 and plan.sp.shape[0] >= 4
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT", "rows+mt+pk+ai")
    with pytest.raises(NotImplementedError):
        prologue.prologue(meta, T=t, cfg=pcfg)


@pytest.fixture
def restore_env():
    import os
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)
    jax.clear_caches()


def test_c4_cases(restore_env):
    """The c4 factories set the c4 env and the pair shares its operands: every MKB operand is a served operand or
    built from served operands (stacks / load-time casts), and every layer's caches are compared. (The full chain
    does not run in the CPU interpreter - the stages' barrier rounds use remote semaphore signals - so the bitwise
    check of the pair is the TPU bench, CHAIN.md: j-9d6aacf5 bitwise T8/16/24 with the negative control caught.)"""
    import os
    from vllm_torchtpu.kernels.experimental.mkb import c4_chain
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    cfg = cases.served(layers=57)
    served = c4_chain.served_c4(8, cfg)
    mkb = c4_chain.mkb_c4(8, cfg)
    neg = c4_chain.mkb_c4_negctl(8, cfg)
    assert os.environ["TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"] == c4_chain.C4_ENV["TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"]
    assert not any(k in os.environ for k in c4_chain.C4_UNSET)
    names = set(served.names())
    for o in mkb.operands:
        srcs = o.stack or (o.derive[1] if o.derive else ())
        assert o.name in names or (srcs and {x.name for x in srcs} <= names) or o.name == "s_table", o.name
    want = {f"{k}_{l:02d}" for k in ("kv", "idx") for l in range(57)} | {"qkv", "residual"}
    assert want <= set(served.compare) and want <= set(mkb.compare)
    assert neg.name == "mkb_c4_negctl" and neg.fn is not mkb.fn
    assert c4_chain._exposure(cases.served(probe="oproj_zero+xch")).probe == "oproj_zero"
    assert os.environ["TPU_MINIMAX_M3_DCP_FUSED_DECODE_PROBE"] == "noxin+noxout+nobar"


# ---- the candidates form (LayerGeom.cands, TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS) ----

def _cand_inputs(t, cols, seed):
    """Block scores [T, cols] and positions like a c4 decode step (8 rows per request, long and short contexts)."""
    rng = np.random.default_rng(seed)
    ctx = rng.integers(200, cols * 2 * 128 - 16, size=t // 8)
    ctx[0] = 150  # a request seeing fewer blocks than topk
    pos = np.concatenate([c + np.arange(8) for c in ctx]).astype(np.int32)
    scores = rng.standard_normal((t, cols)).astype(np.float32)
    scores[:, 5] = scores[:, 7]  # ties: lower column first
    return jnp.asarray(scores), jnp.asarray(pos)


def _stage_candidates(scores, pos, rank, **kw):
    """The MKB candidates stage (stage.run of layer.cands_parts) in one gridless parent call (interpret)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from vllm_torchtpu.kernels.experimental.mkb import layer as ly, stage
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp
    t, cols = scores.shape
    cc = ly.cands_config(num_rows=t, num_cols=cols, **kw)
    kern, scr = ly.cands_parts(cc)
    p = jnp.pad(pos, (0, msa_dcp._SLOT_ROWS - t), constant_values=-kw["block_size"])[None]  # = StepPlan.attn_pos

    def parent(rank_s, pos_hbm, sc_hbm, out_hbm):
        def body(pos_v, sc_v, out_v, sem):
            for i, (a, b) in enumerate(((pos_hbm, pos_v), (sc_hbm, sc_v))):
                c = pltpu.make_async_copy(a, b, sem.at[i]); c.start(); c.wait()
            # as layers_call: positions and scores already in the parent's VMEM, the output a VMEM scratch
            stage.run(kern, [pos_v, sc_v], [out_v], scr, lead=(rank_s.at[pl.ds(0, 1)],))
            c = pltpu.make_async_copy(out_v, out_hbm, sem.at[0]); c.start(); c.wait()
        pl.run_scoped(body, pltpu.VMEM(p.shape, jnp.int32), pltpu.VMEM((t, cols), jnp.float32),
                      pltpu.VMEM((t, 2 * kw["topk"]), jnp.float32), pltpu.SemaphoreType.DMA((2,)))

    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        parent, interpret=True,
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, grid=(1,), in_specs=[anyspec] * 2,
                                               out_specs=anyspec),
        out_shape=jax.ShapeDtypeStruct((t, 2 * kw["topk"]), jnp.float32))(
            jnp.asarray([rank, 0, 0, 0], jnp.int32), p, scores)


CAND_KW = dict(block_size=128, topk=16, init_blocks=0, local_blocks=1, dcp=2, depth=6)


@pytest.mark.parametrize("T", [8, 16, 24])
@pytest.mark.parametrize("rank", [0, 1])
def test_cands_stage_bitwise_to_served_call(T, rank):
    """The MKB candidates stage == the served separate candidates call (msa_dcp.decode_candidates_packed) bit for
    bit, and both == pack_candidates(local_candidates(...)), at the c4 decode buckets."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp
    scores, pos = _cand_inputs(T, 256, seed=T + rank)
    got = np.asarray(_stage_candidates(scores, pos, rank, **CAND_KW))
    served = np.asarray(msa_dcp.decode_candidates_packed(scores[:, None], pos, rank=rank, interpret=True,
                                                         **CAND_KW))
    np.testing.assert_array_equal(got, served)
    kw = {k: v for k, v in CAND_KW.items() if k != "depth"}
    ref = msa_dcp.pack_candidates(*msa_dcp.local_candidates(scores[:, None], pos, rank=rank, interpret=True, **kw))
    np.testing.assert_array_equal(got, np.asarray(ref))
    assert (got[:, 16:] >= 0).any()  # real picks, not an all-empty list


def test_cands_stage_negative_control():
    """A perturbed score (row 9's best visible block dropped) must change the stage's candidates: the comparison
    above can fail."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp
    scores, pos = _cand_inputs(16, 256, seed=3)
    served = np.asarray(msa_dcp.decode_candidates_packed(scores[:, None], pos, rank=0, interpret=True, **CAND_KW))
    top = int(served[9, 16])  # row 9's first picked block (packed: scores then blocks)
    col = top // 2  # rank 0 holds the even blocks: local column
    bad = scores.at[9, col].set(-1e30)
    got = np.asarray(_stage_candidates(bad, pos, 0, **CAND_KW))
    assert not np.array_equal(got, served)
    np.testing.assert_array_equal(np.delete(got, 9, 0), np.delete(served, 9, 0))


def test_cands_config_refuses():
    from vllm_torchtpu.kernels.experimental.mkb import layer as ly
    with pytest.raises(ValueError):
        ly.cands_config(num_rows=8, num_cols=200, **CAND_KW)  # not whole 128-column chunks
    with pytest.raises(ValueError):
        ly.cands_config(num_rows=136, num_cols=256, **CAND_KW)  # more than one 128-row block
    kw = dict(ly.cands_config(num_rows=24, num_cols=256, **CAND_KW))
    assert kw["pair"] == 2 and kw["depth"] == 6 and kw["num_rows"] == 24


def test_c4_cands_cases(restore_env):
    """mkb_c4_cands switches the form through TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS and keeps the pair's operands;
    its negative control perturbs the residual."""
    import os
    from vllm_torchtpu.kernels.experimental.mkb import c4_chain
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    os.environ.pop(c4_chain.CANDS_ENV, None)
    cfg = cases.served(layers=57)
    served = c4_chain.served_c4(8, cfg)
    cs = c4_chain.mkb_c4(8, cfg)
    assert c4_chain.CANDS_ENV not in os.environ and "_cands" not in cs.fn.func.__name__ + str(cs.fn.keywords)
    assert cs.fn.keywords["cands"] is False
    mkb = c4_chain.mkb_c4_cands(8, cfg)
    neg = c4_chain.mkb_c4_cands_negctl(8, cfg)
    assert os.environ[c4_chain.CANDS_ENV] == "1"
    assert mkb.name == "mkb_c4_cands" and mkb.fn.keywords["cands"] is True
    assert neg.name == "mkb_c4_cands_negctl" and neg.fn.keywords["inner"].keywords["cands"] is True
    assert c4_chain.mkb_c4_cands_nl4(8, cfg).fn.keywords["nl"] == 4
    names = set(served.names())
    for o in mkb.operands:
        srcs = o.stack or (o.derive[1] if o.derive else ())
        assert o.name in names or (srcs and {x.name for x in srcs} <= names) or o.name == "s_table", o.name
    assert set(mkb.compare) == set(cs.compare)
