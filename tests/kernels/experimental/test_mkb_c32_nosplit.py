# SPDX-License-Identifier: Apache-2.0
"""mkb.c32_attn.served_c32_nosplit: the served c32 attention past the index-split window (ops/msa.py's non-split
branch, one KV head per DCP pair: msa_write_and_candidates_dcp -> fused call at T <= 256 / msa_dcp.attend_and_merge
above -> served o_proj), CPU interpret mode on the mb case operands (8 ranks: DCP 2, 4 lanes).

- route: under the c32 env T256 takes the fused call and T288 attend_and_merge (fused MAX_TOKENS 256).
- split == non-split: with the index keys / index cache / scale pages the same on the 4 lanes of a DCP rank (as
  served: one index-key head, replicated over TP), the non-split composition is bit for bit the served split
  composition (served_c32: group gather, split_candidates, all-to-all, fused "ip") at T inside the split window,
  on both routes (attend_and_merge forced by a lower FUSED_DECODE_MAX_TOKENS): raising the split window changes no
  bits as long as the split stays bitwise to the unsplit op.
- T256 / T288 run with finite outputs (slow on CPU).
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

# c32_attn first: it applies the c32 env before the kernels read it.
from vllm_torchtpu.kernels.experimental.mkb import c32_attn as M  # noqa: E402,I001
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import harness  # noqa: E402
from tests.kernels.experimental import test_mkb_c32_split as S  # noqa: E402

N = S.N
served_interp = S.served_interp  # the served group exchange in the TPU-semantic interpreter


def _setup(t, ctx=S.CTX):
    cfg = C.served(layers=1, interpret=True, ctx=ctx)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    case = M.served_c32_nosplit(t, cfg)
    args = harness.Pool(mesh, seed=0).args(case)
    ops = {n: np.asarray(a) for n, a in zip(case.names(), args)}
    # Served state: the index-key head is replicated over TP, so the 4 lanes of a DCP rank hold the same index cache
    # (and index scale rows); the bench pool draws them per rank. Copy DCP rank r's block to its lanes.
    sn = C._scale_name(cfg, 0)

    def lanes_alike(x, cols=None):
        b = x.reshape(N, -1, *x.shape[1:]).copy()
        for r in range(2, N):
            if cols is None:
                b[r] = b[r % 2]
            else:
                b[r][..., cols] = b[r % 2][..., cols]
        return b.reshape(x.shape)

    ops["qkv"] = lanes_alike(ops["qkv"], slice(-C.D, None))  # index_k: the last head of qkv
    ops["idx_00"] = lanes_alike(ops["idx_00"])
    ops[sn] = lanes_alike(ops[sn])
    return cfg, mesh, case, ops


def _nosplit(cfg, mesh, case, ops):
    """served_c32_nosplit, its attention call per DCP pair on a 2-rank mesh (the CPU interpreter's fused call
    needs a bare 1-D axis; attend_and_merge takes the same axis)."""
    sn = C._scale_name(cfg, 0)
    names = case.names()
    row0 = M._row0(cfg)

    def front(*arrs):
        o = dict(zip(names, arrs))
        meta = (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])
        qr, cand, kv, idx, sc = M.served_nosplit_front(o["qkv"], o["cos_sin"], o["qkt_00"], o["kv_00"],
                                                       o["idx_00"], o[sn], row0, meta, cfg)
        return qr[None], cand[None], kv, idx, sc

    f = jax.shard_map(front, mesh=mesh, in_specs=tuple(harness.specs(case)), out_specs=(P("x"),) * 5,
                      check_vma=False)
    qr, cand, kv, idx, sc = (np.asarray(x) for x in jax.jit(f)(*[ops[n] for n in names]))
    blk = lambda x, r: x.reshape(N, -1, *x.shape[1:])[r]  # noqa: E731
    mesh2 = Mesh(np.array(jax.devices()[:2]), ("dcp",))

    def attend(rank, q, k, c, s, sl, bt, cu, had):
        return M.served_nosplit_attend(rank, q[0], k, c[0], s, row0, (sl, bt, cu), had, cfg, axis="dcp")[None]

    g = jax.jit(jax.shard_map(attend, mesh=mesh2, in_specs=(P("dcp"),) * 5 + (P(),) * 4, out_specs=P("dcp"),
                              check_vma=False))
    att = []
    for p in range(N // 2):
        rs = (2 * p, 2 * p + 1)
        pair = lambda x: np.concatenate([blk(x, r) for r in rs])  # noqa: E731
        att.append(g(np.arange(2, dtype=np.int32), qr[2 * p:2 * p + 2], pair(kv), cand[2 * p:2 * p + 2], pair(sc),
                     ops["seq_lens"], ops["block_tables"], ops["cu_q_lens"], ops["hadamard"]))
    att = np.concatenate([np.asarray(a) for a in att])
    oproj = jax.jit(functools.partial(M.served_c32_oproj, cfg=cfg))
    xa = np.stack([np.asarray(oproj(att[r], blk(ops["wo_00"], r), blk(ops["so_00"], r))) for r in range(N)])
    return dict(xa=xa, kv_00=kv, idx_00=idx, sc=sc, cand=cand, attn=att)


def test_nosplit_route_c32_env():
    assert M.nosplit_route(224) == "fused"
    assert M.nosplit_route(256) == "fused"
    assert M.nosplit_route(288) == "attend_merge"


@pytest.mark.parametrize("t,fused_max", [(32, None), (64, None), (32, "16")])
def test_nosplit_equals_split_served(served_interp, monkeypatch, t, fused_max):
    if fused_max is not None:  # attend_and_merge at T32 (the T288 route)
        monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS", fused_max)
        assert M.nosplit_route(t) == "attend_merge"
    cfg, mesh, case, ops = _setup(t)
    got = _nosplit(cfg, mesh, case, ops)
    want = S._served(cfg, mesh, case, ops)  # served_c32's split composition on the same operands
    assert np.isfinite(np.asarray(got["xa"], np.float32)).all()
    assert np.isfinite(got["cand"][..., :C.TOPK]).any(axis=-1).all()
    bad = S._compare(want, got, keys=("attn", "xa", "kv_00", "idx_00", "sc"), xa_frac=0, xa_ulp=0)
    assert not bad, bad


@pytest.mark.parametrize("t", [256, 288])
def test_nosplit_runs_t256_t288(served_interp, t):
    cfg, mesh, case, ops = _setup(t, ctx=(2000, 6000))
    got = _nosplit(cfg, mesh, case, ops)
    xa = np.asarray(got["xa"], np.float32)
    assert np.isfinite(xa).all() and np.abs(xa).max() > 0
    assert np.isfinite(got["cand"][..., :C.TOPK]).any(axis=-1).all()
