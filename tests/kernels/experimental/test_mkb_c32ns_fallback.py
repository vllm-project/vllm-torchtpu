# SPDX-License-Identifier: Apache-2.0
"""The c32ns layer op body (mkb_backbone ATTN_KIND=c32ns: padded ns_prologue op body -> ns_layer_core =
lax.cond(small_ok, c32_ns_layer, the served non-split composition with a write-through write)) vs the served c32
non-split composition (mkb.c32_attn.served_c32_nosplit) on the mb case operands (c32 env, 8 ranks, DCP 2), CPU
interpret mode: attention output and the three caches bitwise, xa within the CPU interpreter's o_proj dot bound
(test_mkb_c32_split.XA_MIXED_*).

The non-split indexer has one index head: its large class is a request of more than msa_indexer.DEFAULT_BLOCK_Q =
128 rows, so a 40-row prefill tail at T64 is still the small class (the MKB branch); the natural fallback needs
T > 128 (T160 with a 136-row request). The fallback branch is also checked at T64 by forcing small_ok to 0.
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

# c32_attn first: it applies the c32 env before the kernels read it.
from vllm_torchtpu.kernels.experimental.mkb import c32_attn as M  # noqa: E402,I001
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import harness  # noqa: E402
from tests.kernels.experimental import test_mkb_c32_nosplit as NS  # noqa: E402
from tests.kernels.experimental import test_mkb_c32_split as S  # noqa: E402

N = S.N


@pytest.fixture(autouse=True)
def _devices(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "0")  # the c32ns serving env


def _op_body(cfg, mesh, case, ops, max_tokens, force_fallback=False):
    """The c32ns layer op body per rank on the case operands -> (outputs dict, small_ok per rank)."""
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    sn = C._scale_name(cfg, 0)
    names = case.names()
    t = ops["qkv"].shape[0] // N
    st = dict(dcp=C.DCP, topk=C.TOPK, decode_rows=C.ROWS, q_heads=C.HQ)
    c = mb.C32Cfg(axis="x", n=N, dcp=C.DCP, hq=C.HQ, d=C.D, topk=C.TOPK, decode_rows=C.ROWS, eps=1e-6,
                  row0=M._row0(cfg), interpret=True, debug=True)
    old = mb.MAX_TOKENS
    mb.MAX_TOKENS = max_tokens  # the padded prologue's static sizes (padding exercised when > T)
    try:
        pro = mb.ns_prologue_padded(mb._ns_prologue_fn(**st))
        core = mb.ns_layer_core(c)

        def body(*arrs):
            o = dict(zip(names, arrs))
            me = jax.lax.axis_index("x").astype(jnp.int32).reshape(1)
            meta = dict(seq_lens=o["seq_lens"], block_tables=o["block_tables"], query_start_loc=o["cu_q_lens"],
                        request_distribution=o["distribution"], positions=jnp.arange(t, dtype=jnp.int32),
                        dcp_rank=me % C.DCP, cos_sin_cache=o["cos_sin"], hadamard=o["hadamard"], kv0=o["kv_00"],
                        idx0=o["idx_00"], sc0=o[sn])
            p = dict(zip(mb.NS_PLAN_OUT, pro(*[meta[nm] for nm in mb.NS_META_IN])))
            ok = p["small_ok"]
            if force_fallback:
                p["small_ok"] = jnp.zeros_like(ok)
            la = dict(p, qkv=o["qkv"], sl=o["seq_lens"], bt=o["block_tables"], cu=o["cu_q_lens"],
                      dist=o["distribution"], tp_rank=me.reshape(1, 1), qk_tab=o["qkt_00"], kv=o["kv_00"],
                      idx=o["idx_00"], sc=o[sn],
                      o_w=o["wo_00"], o_s=o["so_00"])
            xa, kv, idx, sc, attn = core(*[la[nm] for nm in mb.NS_LAYER_ARGS])
            return xa, kv, idx, sc, attn[None], ok

        f = jax.shard_map(body, mesh=mesh, in_specs=tuple(harness.specs(case)), out_specs=(P("x"),) * 6,
                          check_vma=False)
        xa, kv, idx, sc, attn, ok = jax.jit(f)(*[ops[n] for n in names])
    finally:
        mb.MAX_TOKENS = old
    return dict(xa=xa.reshape(N, -1, xa.shape[-1]), kv_00=kv, idx_00=idx, sc=sc, attn=attn), np.asarray(ok)


def _check(want, got):
    assert np.abs(np.asarray(want["xa"], np.float32)).max() > 0
    bad = S._compare_xa_caches(want, got)
    assert not bad, bad


@pytest.mark.parametrize("force", [False, True])
def test_c32ns_op_mixed_t64_40row(monkeypatch, force):
    """T64, one 40-row prefill tail + 3 decodes: the small class for one index head (small_ok 1, the MKB branch);
    force=True runs the fallback branch on the same step. Both give the served composition's xa and caches."""
    monkeypatch.setattr(C, "step_meta", S._mixed_meta)
    cfg, mesh, case, ops = NS._setup(64)
    assert np.diff(np.asarray(ops["cu_q_lens"])).max() == S.BIG
    want = NS._nosplit(cfg, mesh, case, ops)
    got, ok = _op_body(cfg, mesh, case, ops, max_tokens=96, force_fallback=force)
    assert (ok == 1).all(), ok
    _check(want, got)


def test_c32ns_op_mixed_t160_large_class_falls_back(monkeypatch):
    """T160, one 136-row request (> 128 rows: the large class) + 3 decodes: small_ok 0 on every rank and the op
    body (the fallback) gives the served composition's xa and caches; the MKB layer alone does not."""
    monkeypatch.setattr(C, "step_meta", functools.partial(S._mixed_meta, big=136))
    cfg, mesh, case, ops = NS._setup(160, ctx=(2000, 6000))
    assert np.diff(np.asarray(ops["cu_q_lens"])).max() == 136
    want = NS._nosplit(cfg, mesh, case, ops)
    got, ok = _op_body(cfg, mesh, case, ops, max_tokens=224)
    assert (ok == 0).all(), ok
    _check(want, got)
    from tests.kernels.experimental import test_mkb_c32_nsx as X
    mkb = X._mkb(cfg, mesh, case, ops)  # negative control: the small-class MKB layer alone
    assert np.any(S._bits(mkb["attn"]) != S._bits(want["attn"]))


def test_c32ns_op_decode_t32_takes_mkb():
    """Pure decode T32: small_ok 1, the op body (MKB branch) gives the served composition's xa and caches."""
    cfg, mesh, case, ops = NS._setup(32)
    want = NS._nosplit(cfg, mesh, case, ops)
    got, ok = _op_body(cfg, mesh, case, ops, max_tokens=64)
    assert (ok == 1).all(), ok
    _check(want, got)


# ---- the mb bench arms (c32_attn.mkb_c32ns_mixed / served_c32_nosplit_mixed, mkb_c32ns_op) -------------------------

def _arm_body(cfg, mesh, case):
    """An arm's per-rank fn through shard_map on the 8-rank mesh (what mb runs; the fused body sits in a parent
    call, so the CPU interpreter runs it) -> outputs keyed as served."""
    names = case.names()
    sn = C._scale_name(cfg, 0)

    def body(*arrs):
        out = case.fn(dict(zip(names, arrs)))
        return out["xa"], out["kv_00"], out["idx_00"], out[sn]

    f = jax.shard_map(body, mesh=mesh, in_specs=tuple(harness.specs(case)), out_specs=(P("x"),) * 4,
                      check_vma=False)
    return f


@pytest.mark.parametrize("t,arm,ref", [(160, "mkb_c32ns_mixed", "served_c32_nosplit_mixed"),
                                       (32, "mkb_c32ns_op", "served_c32_nosplit"),
                                       (32, "c32ns_nocond", "served_c32_nosplit"),
                                       (32, "c32ns_unpad", "served_c32_nosplit"),
                                       (32, "c32ns_hoisted", "served_c32_nosplit"),
                                       (32, "c32ns_fb_zeros", "served_c32_nosplit"),
                                       (128, "c32ns_cf_co", "served_c32_nosplit"),
                                       (160, "c32ns_mixed_cf_co", "served_c32_nosplit_mixed")])
def test_c32ns_bench_arm_bitwise(t, arm, ref):
    """The mb pair's arms: same operands as their served reference (so mb --pairs compares them), and the c32ns
    arm's xa / caches equal the served non-split composition (computed per DCP pair, NS._nosplit) bitwise."""
    import numpy as _np
    from jax.sharding import Mesh

    ctx = (2000, 6000) if t > 128 else S.CTX
    cfg = C.served(layers=1, interpret=True, ctx=ctx)
    mesh = Mesh(_np.array(jax.devices()[:N]), ("x",))
    case, rcase = getattr(M, arm)(t, cfg), getattr(M, ref)(t, cfg)
    # the same operands (c32ns_hoisted: + the precomputed plan "p_*" after them)
    k = len(rcase.operands)
    assert [(o.name, o.shape, o.dtype) for o in case.operands[:k]] == [(o.name, o.shape, o.dtype)
                                                                        for o in rcase.operands]
    assert all(o.name.startswith("p_") for o in case.operands[k:])
    pool = harness.Pool(mesh, seed=0)
    ops = {n: _np.asarray(a) for n, a in zip(case.names(), pool.args(case))}
    rops = {n: _np.asarray(a) for n, a in zip(rcase.names(), harness.Pool(mesh, seed=0).args(rcase))}
    assert all(_np.array_equal(ops[n], rops[n]) for n in rops)
    if "mixed" in arm:
        assert (_np.diff(ops["cu_q_lens"]) > 128).any()  # the large class: the op's fallback branch
    want = NS._nosplit(cfg, mesh, rcase, ops)
    xa, kv, idx, sc = jax.jit(_arm_body(cfg, mesh, case))(*[ops[n] for n in case.names()])
    got = dict(xa=_np.asarray(xa).reshape(N, -1, xa.shape[-1]), kv_00=kv, idx_00=idx, sc=sc)
    bad = S._compare(want, got, keys=("xa", "kv_00", "idx_00", "sc"), xa_frac=S.XA_MIXED_MAX_FRAC,
                     xa_ulp=S.XA_MIXED_MAX_ULP)
    assert not bad, bad
