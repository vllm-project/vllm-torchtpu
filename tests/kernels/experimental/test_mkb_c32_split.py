# SPDX-License-Identifier: Apache-2.0
"""MKB-B c32 split layer (mkb.c32_prologue + mkb.c32_layer.c32_split_layer, one parent call) vs the c32 served
composition (mkb.c32_attn.served_attention_c32 + o_proj) on the mb case operands (c32 env, 8 ranks: DCP 2, 4 lanes),
CPU interpret mode, bitwise: o_proj partial xa, the three caches, and the localization outputs (exchanged candidate
parts, fused attention output).

The reference runs the served functions themselves: the front (rope, group gather, write, split_candidates, group
all-to-all, q rotation) under the 8-rank mesh, with the group exchange in the TPU-semantic interpreter; the fused
call per DCP pair on a 2-rank mesh (the discharge interpreter it needs addresses remote copies by a bare index of a
1-D mesh axis, so it cannot take the 8-rank partner callable); o_proj in XLA.
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import functools
import re

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

# c32_attn first: it applies the c32 env before the kernels read it.
from vllm_torchtpu.kernels.experimental.mkb import c32_attn as M  # noqa: E402,I001
from vllm_torchtpu.kernels.collectives import tp_all_reduce as tar  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import c32_layer  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import harness  # noqa: E402

N = 8
# Short contexts keep the interpreter fast (a lane's pages are 1 / 8 of a request's); 8 rows per request.
CTX = (2000, 30000)


class _InterpretPl:
    """tp_all_reduce's `pl` with pallas_call in the TPU-semantic interpreter (the served group exchange)."""

    def __getattr__(self, name):
        if name == "pallas_call":
            return functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams())
        return getattr(pl, name)


@pytest.fixture
def served_interp(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setattr(tar, "pl", _InterpretPl())
    tar._group_call.cache_clear()
    yield
    tar._group_call.cache_clear()


def _bits(x):
    x = np.asarray(x)
    if x.dtype.itemsize == 2:
        return x.view(np.uint16)
    if x.dtype.itemsize == 4:
        return x.view(np.uint32)
    return x.view(np.uint8)


def _setup(t):
    cfg = C.served(layers=1, interpret=True, ctx=CTX)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    case = M.mkb_c32_split(t, cfg)
    args = harness.Pool(mesh, seed=0).args(case)
    return cfg, mesh, case, dict(zip(case.names(), args))


def _served(cfg, mesh, case, ops):
    sn = C._scale_name(cfg, 0)
    names = case.names()
    row0 = M._row0(cfg)

    def front(*arrs):
        o = dict(zip(names, arrs))
        meta = (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])
        qr, cand, kv, idx, sc = M.served_c32_front(o["qkv"], o["cos_sin"], o["qkt_00"], o["kv_00"], o["idx_00"],
                                                   o[sn], row0, meta, cfg)
        return qr[None], cand[None], kv, idx, sc

    f = jax.shard_map(front, mesh=mesh, in_specs=tuple(harness.specs(case)), out_specs=(P("x"),) * 5,
                      check_vma=False)
    qr, cand, kv, idx, sc = jax.jit(f)(*[ops[n] for n in names])
    # host copies: the per-pair calls below run on another mesh
    qr, cand, kv, sc = (np.asarray(x) for x in (qr, cand, kv, sc))
    rep = {n: np.asarray(ops[n]) for n in ("seq_lens", "block_tables", "cu_q_lens", "hadamard", "wo_00", "so_00")}

    # the fused call per DCP pair (flat ranks 2p, 2p + 1)
    mesh2 = Mesh(np.array(jax.devices()[:2]), ("dcp",))
    blk = lambda x, r: x.reshape(N, -1, *x.shape[1:])[r]  # noqa: E731  rank r's block of a sharded array

    def fused(rank, q, k, c, s, sl, bt, cu, had):
        return M.served_c32_fused(rank, q[0], k, c[0], s, row0, (sl, bt, cu), had, cfg, axis="dcp")[None]

    g = jax.jit(jax.shard_map(fused, mesh=mesh2, in_specs=(P("dcp"),) * 5 + (P(),) * 4, out_specs=P("dcp"),
                              check_vma=False))
    att = []
    for p in range(N // 2):
        rs = (2 * p, 2 * p + 1)
        pair = lambda x: np.concatenate([blk(x, r) for r in rs])  # noqa: E731
        att.append(g(np.arange(2, dtype=np.int32), qr[2 * p:2 * p + 2], pair(kv), cand[2 * p:2 * p + 2], pair(sc),
                     rep["seq_lens"], rep["block_tables"], rep["cu_q_lens"], rep["hadamard"]))
    att = np.concatenate([np.asarray(a) for a in att])  # [N, T, Hl D]
    xa = np.stack([np.asarray(jax.jit(C.o_proj)(att[r], blk(rep["wo_00"], r), blk(rep["so_00"], r)))
                   for r in range(N)])
    return dict(xa=xa, kv_00=kv, idx_00=idx, sc=sc, cand=cand, attn=att)


def _mkb(cfg, mesh, case, ops):
    sn = C._scale_name(cfg, 0)
    names = case.names()

    def body(*arrs):
        out = M.mkb_attn_split(dict(zip(names, arrs)), cfg, debug=True)
        return (out["xa"], out["kv_00"], out["idx_00"], out[sn], out["cand"][None], out["attn"][None])

    f = jax.shard_map(body, mesh=mesh, in_specs=tuple(harness.specs(case)), out_specs=(P("x"),) * 6,
                      check_vma=False)
    xa, kv, idx, sc, cand, attn = jax.jit(f)(*[ops[n] for n in names])
    return dict(xa=xa.reshape(N, -1, xa.shape[-1]), kv_00=kv, idx_00=idx, sc=sc, cand=cand, attn=attn)


# o_proj: the in-kernel split-e4m3 dot runs, in the CPU discharge interpreter, as an XLA:CPU fp8 dot inside the
# interpreted kernel, whose f32 accumulation order can differ from the standalone XLA dot's: ~1 bf16 ulp on a few
# elements in 10^6 (T32: 4 of 1.57M), whole rows equal otherwise (so not the row scale). The same oproj_split jitted
# alone is bitwise to the served op on CPU, and the stage is TPU-bitwise (mkb/oproj_stage.py, glue tests); the
# interpreter cannot prove MXU bits either way, so xa gets this bound here and its bits come from TPU.
XA_MAX_ULP, XA_MAX_FRAC = 1, 1e-5


def _ulps_bf16(w, g):
    """|ordered-integer difference| of bf16 bit patterns (finite values)."""
    def key(b):
        b = b.astype(np.int32)
        return np.where(b & 0x8000, 0x8000 - (b & 0x7FFF), 0x8000 + b)
    return np.abs(key(w) - key(g))


def _compare(want, got, keys=("cand", "attn", "xa", "kv_00", "idx_00", "sc"), xa_frac=XA_MAX_FRAC,
             xa_ulp=XA_MAX_ULP):
    bad = []
    for k in keys:
        w, g = _bits(want[k]).reshape(-1), _bits(got[k]).reshape(-1)
        assert w.shape == g.shape, (k, w.shape, g.shape)
        n = int(np.sum(w != g))
        if k == "xa" and n:
            ulp = int(_ulps_bf16(w, g).max())
            if ulp <= xa_ulp and n <= xa_frac * w.size:
                print(f"xa: {n} of {w.size} differ by <= {ulp} ulp (CPU interpreter dot order, see XA_MAX_ULP)")
                continue
        if n:
            extra = f" (max {int(_ulps_bf16(w, g).max())} ulp)" if k == "xa" else ""
            bad.append(f"{k}: {n} of {w.size} differ{extra}")
    return bad


@pytest.mark.parametrize("t", [32, 64])
def test_c32_split_layer_bitwise(served_interp, t):
    cfg, mesh, case, ops = _setup(t)
    want = _served(cfg, mesh, case, ops)
    got = _mkb(cfg, mesh, case, ops)
    assert np.isfinite(np.asarray(want["xa"], np.float32)).all() and np.abs(np.asarray(want["xa"], np.float32)).max() > 0
    # live candidates on every rank (the selection is exercised)
    s = np.asarray(want["cand"])[..., :C.TOPK]
    assert np.isfinite(s).any(axis=-1).all()
    bad = _compare(want, got)
    assert not bad, bad


def test_c32_split_layer_negctl(served_interp):
    """A one-element change of one rank's index cache must change the MKB result (the comparison sees the
    indexer)."""
    t = 32
    cfg, mesh, case, ops = _setup(t)
    want = _mkb(cfg, mesh, case, ops)
    sl = np.asarray(ops["seq_lens"])
    bt = np.asarray(ops["block_tables"]).reshape(sl.shape[0], -1)
    # a page of request 0 that rank 0 / lane 0 scores: logical DCP-0 page 0 of request 0 (part 0's column 0)
    page = int(bt[0, 0])
    idx = np.asarray(ops["idx_00"]).copy()
    per = idx.shape[0] // N
    idx[page, :4] ^= 0xFF  # rank 0's block: nibbles of the first index rows flipped
    assert page < per
    ops = dict(ops, idx_00=jax.device_put(jnp.asarray(idx), ops["idx_00"].sharding))
    got = _mkb(cfg, mesh, case, ops)
    assert np.any(_bits(want["cand"]) != _bits(got["cand"]))


def test_c32_split_layer_structure():
    """The traced layer: one parent pallas_call per layer, no call barrier semaphore (each barrier round on its own
    REGULAR semaphore), no remote-DMA kernel with input_output_aliases on TPU (write-through)."""
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    cfg = C.served(layers=1, ctx=CTX)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    case = M.mkb_c32_split(32, cfg)
    one, *_ = harness.programs(case, mesh)
    txt = str(jax.make_jaxpr(one)(*harness.abstract_args(case, mesh)))
    calls = re.findall(r"input_output_aliases=(\S*)\s+interpret=\S+\s+jaxpr=(\S+)", txt)
    assert [c for c in calls if c[1] == "mkb_c32_split-t32"] == [("()", "mkb_c32_split-t32")], calls
    assert len(calls) == 1, calls  # the whole layer: one Pallas call (the prologue is XLA)
    assert "get_barrier_semaphore" not in txt
    assert tar.BARRIER_OVERRIDE[0] is None
    assert c32_layer.msa_dcp_fused.BARRIER_OVERRIDE[0] is None


def _pallas_calls(jaxpr):
    from jax._src import core as jcore
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "pallas_call":
            yield eqn
        for sub in jcore.jaxprs_in_params(eqn.params):
            yield from _pallas_calls(sub)


def _cache_spaces(case, mesh, name):
    """Memory spaces of the kv / idx / scale cache operands (the 4-D u8 and [pages, 8, 128] f32 ones) of the
    traced pallas_call `name`."""
    one, *_ = harness.programs(case, mesh)
    jx = jax.make_jaxpr(one)(*harness.abstract_args(case, mesh))
    (eqn,) = [e for e in _pallas_calls(jx.jaxpr) if e.params["name"] == name]
    caches = [v.aval for v in eqn.invars
              if (v.aval.dtype == jnp.uint8 and v.aval.ndim == 4) or (v.aval.dtype == jnp.float32 and v.aval.ndim == 3
                                                                     and v.aval.shape[1:] == (8, 128))]
    assert len(caches) == 3, caches
    return [getattr(a, "memory_space", None) for a in caches]


def test_c32_split_layer_caches_pinned_hbm(monkeypatch):
    """Write-through caches must reach the call as HBM-constrained operands. An unaliased operand is read-only to
    XLA, whose memory-space assignment then may prefetch a small one into VMEM (copy-start / copy-done before the
    call) and hand the kernel that copy: the in-kernel writes are lost (TPU j-ba91450c: the [pages, 8, 128] scale
    cache at T16 / T32, 2 / 4 MiB per rank; kv / idx were too big to prefetch). The CPU interpreter cannot show it
    (it aliases the caches), so the check is on the traced operands. Negative control: unpinned when aliased."""
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    cfg = C.served(layers=1, ctx=CTX)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    case = M.mkb_c32_split(16, cfg)
    assert _cache_spaces(case, mesh, "mkb_c32_split-t16") == [pltpu.HBM] * 3
    monkeypatch.setattr(c32_layer, "hbm_caches", lambda caches, alias: list(caches))  # the pre-fix operands
    assert pltpu.HBM not in _cache_spaces(case, mesh, "mkb_c32_split-t16")


# ---- the indexer's large class: the c32split layer op body's in-op fallback (mkb_backbone.c32_layer_core) ----------

BIG = 40  # query rows of the mixed step's prefill-tail request: 4 * 40 = 160 folded rows > 128 (the large class)


def _mixed_meta(t, cfg, seed, big=BIG):
    """A mixed decode step of T rows: (T - big) / 8 verify requests of 8 rows, then one request's big-row prefill
    tail (vLLM's order: decode, verify, mixed). Same layout rules as cases.step_meta."""
    rng = np.random.default_rng(seed + 1000 * t)
    ndec = (t - big) // C.ROWS
    assert ndec * C.ROWS + big == t
    rows = np.array([C.ROWS] * ndec + [big])
    reqs = len(rows)
    lo, hi = cfg.ctx
    seq = rng.integers(lo, hi + 1, reqs) + rows
    logical = -(-seq // (C.DCP * C.PAGE))
    max_seqs = max(cfg.max_seqs, reqs)
    pps = max(cfg.pages_per_seq, int(logical.max()))
    pages = int(logical.sum()) + 2
    tables = np.zeros((max_seqs, pps), np.int32)
    perm = rng.permutation(np.arange(1, pages))
    at = 0
    for j in range(reqs):
        tables[j, :logical[j]] = perm[at:at + logical[j]]
        at += logical[j]
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq
    cu = np.full(max_seqs + 1, t, np.int32)
    cu[:reqs + 1] = np.concatenate([[0], np.cumsum(rows)])
    dist = np.array([0, ndec, reqs], np.int32)
    return (sl, tables.reshape(-1), cu, dist), pages


def _op_body(cfg, mesh, case, ops, max_tokens):
    """The c32split layer op body (padded c32 prologue op body -> c32_layer_core) per rank on the case operands ->
    (outputs dict, small_ok per rank)."""
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    sn = C._scale_name(cfg, 0)
    names = case.names()
    t = ops["qkv"].shape[0] // N
    st = dict(lanes=N // C.DCP, dcp=C.DCP, topk=C.TOPK, decode_rows=C.ROWS, q_heads=C.HQ)
    c = mb.C32Cfg(axis="x", n=N, dcp=C.DCP, hq=C.HQ, d=C.D, topk=C.TOPK, decode_rows=C.ROWS, eps=1e-6,
                  row0=M._row0(cfg), interpret=True, debug=True)
    old = mb.MAX_TOKENS
    mb.MAX_TOKENS = max_tokens  # the padded prologue's static sizes (padding exercised when > T)
    try:
        pro = mb.c32_prologue_padded(mb._c32_prologue_fn(**st))
        core = mb.c32_layer_core(c)

        def body(*arrs):
            o = dict(zip(names, arrs))
            me = jax.lax.axis_index("x").astype(jnp.int32).reshape(1)
            meta = dict(seq_lens=o["seq_lens"], block_tables=o["block_tables"], query_start_loc=o["cu_q_lens"],
                        request_distribution=o["distribution"], positions=jnp.arange(t, dtype=jnp.int32),
                        dcp_rank=me % C.DCP, dcp_lane=me // C.DCP, cos_sin_cache=o["cos_sin"],
                        hadamard=o["hadamard"], kv0=o["kv_00"], idx0=o["idx_00"], sc0=o[sn])
            p = dict(zip(mb.C32_PLAN_OUT, pro(*[meta[nm] for nm in mb.C32_META_IN])))
            la = dict(p, qkv=o["qkv"], sl=o["seq_lens"], bt=o["block_tables"], cu=o["cu_q_lens"],
                      dist=o["distribution"], qk_tab=o["qkt_00"], kv=o["kv_00"], idx=o["idx_00"], sc=o[sn],
                      o_w=o["wo_00"], o_s=o["so_00"])
            xa, kv, idx, sc, attn = core(*[la[nm] for nm in mb.C32_LAYER_ARGS])
            return xa, kv, idx, sc, attn[None], p["small_ok"]

        f = jax.shard_map(body, mesh=mesh, in_specs=tuple(harness.specs(case)), out_specs=(P("x"),) * 6,
                          check_vma=False)
        xa, kv, idx, sc, attn, ok = jax.jit(f)(*[ops[n] for n in names])
    finally:
        mb.MAX_TOKENS = old
    return dict(xa=xa.reshape(N, -1, xa.shape[-1]), kv_00=kv, idx_00=idx, sc=sc, attn=attn), np.asarray(ok)


# The fallback's o_proj is the served XLA split_e4m3_matmul traced inside the layer op's shard_map + cond, the
# reference's the same function jitted alone per rank: XLA:CPU may order the fp8 dot's f32 accumulation differently
# in the two programs (CPU: T64 mixed 36 of 3.1M elements at 1 ulp, T96 46 of 4.7M at <= 2 ulp; the MKB branch's
# in-kernel dot on the T32 mixed step 14 of 1.6M at <= 3 ulp, a few ulp where a row's output is small next to its
# terms). The attention output is compared bitwise, so any xa difference is the o_proj dot alone; its TPU bits
# come from TPU (oproj_stage is TPU-bitwise).
XA_MIXED_MAX_ULP, XA_MIXED_MAX_FRAC = 4, 3e-5


def _compare_xa_caches(want, got):
    return _compare(want, got, keys=("attn", "xa", "kv_00", "idx_00", "sc"), xa_frac=XA_MIXED_MAX_FRAC,
                    xa_ulp=XA_MIXED_MAX_ULP)


@pytest.mark.parametrize("t", [64, 96])
def test_c32_layer_op_mixed_step_falls_back_to_served(served_interp, monkeypatch, t):
    """A mixed step with a BIG-row request (the indexer's large class): small_ok is 0 on every rank and the layer op
    body (lax.cond -> the served composition, write-through write) gives the served composition's xa and caches."""
    monkeypatch.setattr(C, "step_meta", _mixed_meta)
    cfg, mesh, case, ops = _setup(t)
    cu = np.asarray(ops["cu_q_lens"])
    assert (np.diff(cu) * (N // C.DCP) > 128).any()  # a request in the large class
    want = _served(cfg, mesh, case, ops)
    got, ok = _op_body(cfg, mesh, case, ops, max_tokens=t + 32)
    assert (ok == 0).all(), ok
    assert np.abs(np.asarray(want["xa"], np.float32)).max() > 0
    bad = _compare_xa_caches(want, got)
    assert not bad, bad
    # negative control: the MKB layer alone (small class only) is not the served result on this step
    mkb = _mkb(cfg, mesh, case, ops)
    assert np.any(_bits(mkb["cand"]) != _bits(want["cand"]))


def test_c32_layer_op_decode_step_unchanged(served_interp):
    """A pure decode step: small_ok is 1 on every rank and the layer op body equals the MKB layer call bit for bit
    (xa and caches: the same c32_split_layer call)."""
    t = 64
    cfg, mesh, case, ops = _setup(t)
    want = _mkb(cfg, mesh, case, ops)
    got, ok = _op_body(cfg, mesh, case, ops, max_tokens=t + 32)
    assert (ok == 1).all(), ok
    for k in ("xa", "kv_00", "idx_00", "sc", "attn"):
        assert np.array_equal(_bits(want[k]), _bits(got[k])), k


@pytest.mark.parametrize("t,big", [(32, 24)])
def test_c32_layer_op_mixed_small_request_takes_mkb(served_interp, monkeypatch, t, big):
    """A mixed step whose prefill-tail request has big <= 32 rows (4 * big <= 128 folded rows: the small class):
    small_ok is 1 and the MKB branch (c32_split_layer) gives the served composition's xa and caches, i.e. the MKB
    layer handles non-decode requests of up to 32 rows, not only 8-row decodes."""
    monkeypatch.setattr(C, "step_meta", functools.partial(_mixed_meta, big=big))
    cfg, mesh, case, ops = _setup(t)
    cu = np.asarray(ops["cu_q_lens"])
    assert np.diff(cu).max() == big and big * (N // C.DCP) <= 128
    want = _served(cfg, mesh, case, ops)
    got, ok = _op_body(cfg, mesh, case, ops, max_tokens=t + 32)
    assert (ok == 1).all(), ok
    assert np.abs(np.asarray(want["xa"], np.float32)).max() > 0
    bad = _compare_xa_caches(want, got)
    assert not bad, bad
