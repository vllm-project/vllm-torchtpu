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
