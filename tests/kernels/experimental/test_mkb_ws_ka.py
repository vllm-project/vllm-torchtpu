# SPDX-License-Identifier: Apache-2.0
"""MKB whole-step period program with a Kernel A segment (ws_period_call(ka=ws_ka.KaSeg)): the mixed layout (KA layers
then EP layers, the KA -> EP switch inside a period as served 25 -> 26) in ONE program vs the chain of per-layer
calls (c32_split_layer, then Kernel A with its own TP-dense experts = the MODE=full KA body (ws_ka.ka_moe) or the EP
block (ep_layer.ep_moe)), CPU interpret mode, 8 ranks: qkv carry, residual, KV / index / scale caches, bitwise.
Reduced geometry (H 1024, TP-dense fs 256, EP F 512), flat AR (the hier / RH kernels have no interpreter path).
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import functools
import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import c32_attn as M  # noqa: E402,I001,F401
from vllm_torchtpu.kernels.collectives import tp_all_reduce as tar  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import ws_ka, ws_mb, ws_period  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import harness  # noqa: E402

N = 8
CTX = (2000, 30000)
NL, NKA = 8, 6  # 2 periods: p0 all KA, p1 = KA KA EP EP (the switch at j = 2, as served layer 26 = base 4 + 22)


class _InterpretPl:
    def __getattr__(self, name):
        if name == "pallas_call":
            return functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams())
        return getattr(pl, name)


def _np_bitcast(x, dtype):
    """state.utils.bitcast (the TPU ref bitcast: the second-minor dim scales by the bitwidth ratio) in numpy."""
    dtype = np.dtype(dtype)
    xb, yb = x.dtype.itemsize * 8, dtype.itemsize * 8
    shape = list(x.shape)
    shape[-2] = shape[-2] * xb // yb
    x = np.ascontiguousarray(x)
    if xb < yb:
        r = yb // xb
        x = np.ascontiguousarray(x.reshape(*x.shape[:-2], x.shape[-2] // r, r, x.shape[-1]).swapaxes(-1, -2))
        return x.view(dtype)[..., 0]
    if xb > yb:
        y = x[..., None].view(dtype)  # [..., a, b, r]
        return np.ascontiguousarray(y.swapaxes(-1, -2)).reshape(shape)
    return x.view(dtype)


def _bitcast_aware_interpreter(monkeypatch):
    """The TPU-semantic interpreter (InterpretParams) of this jax has no ref .bitcast in load / store
    ('BitcastTransform' / 'ReshapeTransform' object has no attribute 'indices': the msa fp4 write's
    in_buf.bitcast(uint32)[...] and reshaped views, so every ws program fails in it, test_mkb_ws_period included). Teach its get / swap callbacks the discharge interpreter's
    semantics (state.discharge.transform_array / transform_swap_array: index, then bitcast, then index): read the
    pre-bitcast window, bitcast it in numpy, index / update it, write it back. The per-layer chain runs under the
    discharge interpreter (interpret=True), so both sides then share one definition of the bitcast."""
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax._src.pallas.mosaic.interpret import utils as iu
    from jax._src.state import indexing
    from jax._src.state.types import BitcastTransform, ReshapeTransform

    og, osw, ost = ipc.get, ipc.swap, ipc.store

    def split(tr):
        """(leading NDIndexers, the rest from the first bitcast / reshape) or None (indexers only)."""
        tr = list(tr)
        for i, x in enumerate(tr):
            if not isinstance(x, indexing.NDIndexer):
                return tuple(tr[:i]), tuple(jax.tree.map(int, tr[i:]))
        return None

    def fwd(x, rest):  # state.discharge.transform_array in numpy; returns every intermediate
        xs = [x]
        for t in rest:
            if isinstance(t, BitcastTransform):
                x = _np_bitcast(x, t.dtype)
            elif isinstance(t, ReshapeTransform):
                x = np.ascontiguousarray(x).reshape(t.shape)
            else:
                assert isinstance(t, indexing.NDIndexer), t
                x = x[iu.to_range((t,))]
            xs.append(x)
        return xs

    def bwd(xs, rest, new):  # transform_swap_array's write phase: new value of the base window
        for x, t in zip(reversed(xs[:-1]), reversed(rest)):
            if isinstance(t, BitcastTransform):
                new = _np_bitcast(np.asarray(new), x.dtype)
            elif isinstance(t, ReshapeTransform):
                new = np.asarray(new).reshape(x.shape)
            else:
                y = np.array(x)
                y[iu.to_range((t,))] = new
                new = y
        return new

    def make_get(og):
        def get(token, device_id, local_core_id, memory_space, buffer_id, transforms, *a, **kw):
            sp = split(transforms)
            if sp is None:
                return og(token, device_id, local_core_id, memory_space, buffer_id, transforms, *a, **kw)
            pre, rest = sp
            token, x = og(token, device_id, local_core_id, memory_space, buffer_id, pre, *a, **kw)
            return token, np.ascontiguousarray(fwd(np.asarray(x), rest)[-1])
        return get

    def make_swap(og, osw):
        def swap(token, device_id, local_core_id, memory_space, buffer_id, transforms, val, mask, **kw):
            sp = split(transforms)
            if sp is None:
                return osw(token, device_id, local_core_id, memory_space, buffer_id, transforms, val, mask, **kw)
            pre, rest = sp
            token, x = og(token, device_id, local_core_id, memory_space, buffer_id, pre, **kw)
            xs = fwd(np.asarray(x), rest)
            old = np.array(xs[-1])
            val = np.asarray(val)
            new = val if mask is None else np.where(np.asarray(mask), val, old)
            token, _ = osw(token, device_id, local_core_id, memory_space, buffer_id, pre, bwd(xs, rest, new), None,
                           **kw)
            return token, old
        return swap

    def make_store(og, ost):
        def store(token, device_id, local_core_id, memory_space, buffer_id, transforms, val, *a, **kw):
            sp = split(transforms)
            if sp is None:
                return ost(token, device_id, local_core_id, memory_space, buffer_id, transforms, val, *a, **kw)
            pre, rest = sp
            _, x = og(token, device_id, local_core_id, memory_space, buffer_id, pre)
            xs = fwd(np.asarray(x), rest)
            return ost(token, device_id, local_core_id, memory_space, buffer_id, pre, bwd(xs, rest, np.asarray(val)),
                       *a, **kw)
        return store

    # the DMA engine calls get.__wrapped__ / store.__wrapped__ (the undecorated bodies): patch both levels
    get = make_get(og)
    get.__wrapped__ = make_get(og.__wrapped__)
    swap = make_swap(og, osw)
    swap.__wrapped__ = make_swap(og.__wrapped__, osw.__wrapped__)
    store = make_store(og.__wrapped__, ost)
    store.__wrapped__ = make_store(og.__wrapped__, ost.__wrapped__)
    monkeypatch.setattr(ipc, "get", get)
    monkeypatch.setattr(ipc, "swap", swap)
    monkeypatch.setattr(ipc, "store", store)


@pytest.fixture
def served_interp(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    _bitcast_aware_interpreter(monkeypatch)
    monkeypatch.setattr(tar, "pl", _InterpretPl())
    tar._group_call.cache_clear()
    yield
    tar._group_call.cache_clear()


def _bits(x):
    x = np.asarray(x)
    return x.view({1: np.uint8, 2: np.uint16, 4: np.uint32}[x.dtype.itemsize])


def _run(case, mesh, pool):
    one, _, outs, _ = harness.programs(case, mesh, donate=False)
    return dict(zip(outs, one(*pool.args(case))))


def _small(monkeypatch):
    monkeypatch.setattr(ws_mb.B, "F_EP", 512)
    monkeypatch.setattr(ws_mb, "KA_FS", 256)
    monkeypatch.setattr(ws_mb, "KA_N", str(NKA))
    return C.served(layers=1, interpret=True, ctx=CTX, h=1024, is_=128)


def _check_prologue(t):
    """T8 / T24: the c32 prologue's 16-row padded write (the c16 small-T buckets' work) must be in the tree."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_prologue
    import inspect
    src = inspect.getsource(c32_prologue.c32_prologue)
    if t % 16 and "fp4 write path of whole 16-row tiles" in src:
        pytest.skip(f"T{t}: c32_prologue takes T % 16 == 0 only (16-row padded write not in this tree)")


@pytest.mark.parametrize("opt", [False, True], ids=["plain", "bskip_pre"])
@pytest.mark.parametrize("t", [8, 16, 24, 32])
def test_ws_period_ka_matches_layer_chain(served_interp, monkeypatch, t, opt):
    _check_prologue(t)
    cfg = _small(monkeypatch)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    pool = harness.Pool(mesh, seed=0)
    ref = _run(ws_mb.ws_seq_ka(t, cfg, nl=NL), mesh, pool)
    case = ws_mb.ws_period(t, cfg, nl=NL, moe="mix", bskip=opt, pre=opt)
    got = _run(case, mesh, pool)
    sn = C._scale_name(ws_mb._cfg(cfg), 0)
    for k in ("qkv", "residual"):
        assert np.isfinite(np.asarray(ref[k], np.float32)).all()
        assert np.array_equal(_bits(ref[k]), _bits(got[k])), k
    nsc = -(-NL // 4)
    scs = np.asarray(got[f"{sn}_stk"]).reshape(N, nsc, -1)
    # the chain carries one scale row (its layers all write row 0's page group in this reduced case): the last one
    assert np.array_equal(_bits(np.asarray(ref[sn]).reshape(N, -1)), _bits(scs[:, -1])), sn
    kv, idx = np.asarray(got["kv_stk"]), np.asarray(got["idx_stk"])
    for l in range(NL):
        assert np.array_equal(_bits(kv.reshape(N, NL, -1)[:, l]),
                              _bits(np.asarray(ref[f"kv_{l:02d}"]).reshape(N, -1))), l
        assert np.array_equal(_bits(idx.reshape(N, NL, -1)[:, l]),
                              _bits(np.asarray(ref[f"idx_{l:02d}"]).reshape(N, -1))), l


@pytest.mark.parametrize("t", [8, 32])
def test_ws_period_kall_matches_layer_chain(served_interp, monkeypatch, t):
    """The ws-c4 form (moe="kall": every program layer Kernel A + its TP-dense experts, EP tail body not traced, 1-row
    EP stand-ins) equals the per-layer chain (c32_split_layer + ws_ka.ka_moe) bitwise: qkv, residual, caches."""
    _check_prologue(t)
    cfg = _small(monkeypatch)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    pool = harness.Pool(mesh, seed=0)
    ref = _run(ws_mb.ws_seq_kall(t, cfg, nl=NL), mesh, pool)
    case = ws_mb.ws_period_kall_opt(t, cfg, nl=NL)
    assert {o.name: o.shape[0] for o in case.operands}["ep_w13_stk"] == 1
    got = _run(case, mesh, pool)
    for k in ("qkv", "residual"):
        assert np.isfinite(np.asarray(ref[k], np.float32)).all()
        assert np.array_equal(_bits(ref[k]), _bits(got[k])), k
    kv, idx = np.asarray(got["kv_stk"]), np.asarray(got["idx_stk"])
    for l in range(NL):
        assert np.array_equal(_bits(kv.reshape(N, NL, -1)[:, l]),
                              _bits(np.asarray(ref[f"kv_{l:02d}"]).reshape(N, -1))), l
        assert np.array_equal(_bits(idx.reshape(N, NL, -1)[:, l]),
                              _bits(np.asarray(ref[f"idx_{l:02d}"]).reshape(N, -1))), l


# layers of the hybrid tests: one period (the interpreter takes ~28 min for T8 + its negative control at 4 layers);
# MKB_WS_C4_TEST_NL=8 for two periods
NL_C4 = int(os.environ.get("MKB_WS_C4_TEST_NL", "4"))


@pytest.fixture
def c4_env(monkeypatch):
    """The attn="c4" factories set ws_mb.C4_ATTN_ENV for the process: restore it after the test."""
    for k in ws_mb.C4_ATTN_ENV:
        monkeypatch.setenv(k, os.environ.get(k, ""))
    yield


@pytest.mark.parametrize("t", [8, 32])
def test_ws_period_kall_c4_matches_layer_chain(served_interp, c4_env, monkeypatch, t):
    """The hybrid (ws_period_call(attn="c4"), moe="kall": every program layer layers_call's c4 attention + Kernel A
    with its TP-dense experts, one program) equals the per-layer chain (layers_call attention-only on the same
    C4Plan, then ws_ka.ka_moe) bitwise: qkv, residual, caches. T8: also a negative control (one residual row
    perturbed before the first layer must change the outputs)."""
    cfg = _small(monkeypatch)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    pool = harness.Pool(mesh, seed=0)
    ref = _run(ws_mb.ws_seq_kall_c4(t, cfg, nl=NL_C4), mesh, pool)
    assert os.environ["TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"] == ws_mb.C4_ATTN_ENV["TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"]
    case = ws_mb.ws_period_kall_c4(t, cfg, nl=NL_C4)
    got = _run(case, mesh, pool)
    sn = C._scale_name(ws_mb._cfg(cfg), 0)
    for k in ("qkv", "residual"):
        assert np.isfinite(np.asarray(ref[k], np.float32)).all()
        assert np.array_equal(_bits(ref[k]), _bits(got[k])), k
    nsc = -(-NL_C4 // 4)
    scs = np.asarray(got[f"{sn}_stk"]).reshape(N, nsc, -1)
    assert np.array_equal(_bits(np.asarray(ref[sn]).reshape(N, -1)), _bits(scs[:, -1])), sn
    kv, idx = np.asarray(got["kv_stk"]), np.asarray(got["idx_stk"])
    for l in range(NL_C4):
        assert np.array_equal(_bits(kv.reshape(N, NL_C4, -1)[:, l]),
                              _bits(np.asarray(ref[f"kv_{l:02d}"]).reshape(N, -1))), l
        assert np.array_equal(_bits(idx.reshape(N, NL_C4, -1)[:, l]),
                              _bits(np.asarray(ref[f"idx_{l:02d}"]).reshape(N, -1))), l
    if t == 8:
        neg = _run(ws_mb.ws_period_kall_c4_negctl(t, cfg, nl=NL_C4), mesh, pool)
        assert not np.array_equal(_bits(ref["residual"]), _bits(neg["residual"]))
        assert not np.array_equal(_bits(ref["qkv"]), _bits(neg["qkv"]))


@pytest.mark.parametrize("neg", [False, True], ids=["bitwise", "negctl"])
def test_ws_period_ep_c4_matches_layer_chain(served_interp, c4_env, monkeypatch, neg):
    """The hybrid on the EP tail (ws_period_call(attn="c4"), moe="ep": layers_call's c4 attention + Kernel A + EP
    routed, one program; the served c16 / c32 MoE form) equals the per-layer chain (c4 attention, then
    ep_layer.ep_moe) bitwise at T8: qkv, residual, caches. negctl: one residual row perturbed must differ. Two tests
    (each run of the interpreter is ~10 min); the served buckets T16 / T32 are checked on chip (ep4mb ep4pair)."""
    t = 8
    cfg = _small(monkeypatch)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    pool = harness.Pool(mesh, seed=0)
    ref = _run(ws_mb.ws_seq_ep_c4(t, cfg, nl=NL_C4), mesh, pool)
    if neg:
        got = _run(ws_mb.ws_period_ep_c4_negctl(t, cfg, nl=NL_C4), mesh, pool)
        assert not np.array_equal(_bits(ref["residual"]), _bits(got["residual"]))
        return
    got = _run(ws_mb.ws_period_ep_c4(t, cfg, nl=NL_C4), mesh, pool)
    for k in ("qkv", "residual"):
        assert np.isfinite(np.asarray(ref[k], np.float32)).all()
        assert np.array_equal(_bits(ref[k]), _bits(got[k])), k
    kv, idx = np.asarray(got["kv_stk"]), np.asarray(got["idx_stk"])
    for l in range(NL_C4):
        assert np.array_equal(_bits(kv.reshape(N, NL_C4, -1)[:, l]),
                              _bits(np.asarray(ref[f"kv_{l:02d}"]).reshape(N, -1))), l
        assert np.array_equal(_bits(idx.reshape(N, NL_C4, -1)[:, l]),
                              _bits(np.asarray(ref[f"idx_{l:02d}"]).reshape(N, -1))), l


@pytest.mark.parametrize("moe", ["kall", "ep"])
def test_ws_period_c4_splitbar_matches_layer_chain(served_interp, c4_env, monkeypatch, moe):
    """Kernel A's split round under the c4 form (ka_barrier_skip="split": signal at layer entry, wait at Kernel A
    entry, call-lifetime AR scratch, Kernel A traced with BARRIER_SKIP) equals the per-layer chain bitwise at T8 on
    both MoE forms (qkv, residual, caches). The interpreter runs the remote signals / waits; the race stress (jitter +
    TPU_MKB_WS_KA_NEGCTL) is on chip (kit c4ws/sbmb)."""
    t = 8
    cfg = _small(monkeypatch)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    pool = harness.Pool(mesh, seed=0)
    seq = ws_mb.ws_seq_kall_c4 if moe == "kall" else ws_mb.ws_seq_ep_c4
    per = ws_mb.ws_period_kall_c4_sb if moe == "kall" else ws_mb.ws_period_ep_c4_sb
    ref = _run(seq(t, cfg, nl=NL_C4), mesh, pool)
    got = _run(per(t, cfg, nl=NL_C4), mesh, pool)
    for k in ("qkv", "residual"):
        assert np.isfinite(np.asarray(ref[k], np.float32)).all()
        assert np.array_equal(_bits(ref[k]), _bits(got[k])), k
    kv, idx = np.asarray(got["kv_stk"]), np.asarray(got["idx_stk"])
    for l in range(NL_C4):
        assert np.array_equal(_bits(kv.reshape(N, NL_C4, -1)[:, l]),
                              _bits(np.asarray(ref[f"kv_{l:02d}"]).reshape(N, -1))), l


def test_ws_period_splitbar_gate():
    """ka_barrier_skip="split" is a c4-form knob: the c32 split attention refuses it (its own skip argument holds);
    the env spec is ONEBAR's ("1" / "+" list of T)."""
    with pytest.raises(AssertionError, match="split"):
        ws_period.ws_period_call(*[None] * 15, period=None, geom=None, ep=None, ka_barrier_skip="split",
                                 attn="c32split")
    assert ws_period._onebar_on("8+16", 8) and not ws_period._onebar_on("8+16", 32)


def test_c4_plan_matches_prologue(c4_env, monkeypatch):
    """ws_period.c4_plan carries prologue.prologue's tables and layer_adapter.write_plan's run tables (T8: the
    16-row-padded write; T16: the prologue's own runs), and refuses the c32 fused env (no pk)."""
    from vllm_torchtpu.kernels.experimental.mkb import layer_adapter, prologue
    ws_mb.c4_attn_env()
    cfg = C.smoke(pages_per_seq=256)
    for t in (8, 16):
        (sl, bt, cu, dist), pages = C.step_meta(t, cfg, 0)
        sl, bt, cu, dist = (jnp.asarray(x) for x in (sl, bt, cu, dist))
        kv = jax.ShapeDtypeStruct((pages, 16, 4, 256), jnp.uint8)
        idx = jax.ShapeDtypeStruct((pages, 17, 4, 128), jnp.uint8)
        dr = jnp.zeros((1,), jnp.int32)
        p = ws_period.c4_plan(sl, bt, cu, dist, dr, kv, idx, t=t, dcp=2, topk=16, decode_rows=8, from_scores=C.FROM)
        meta = prologue.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                                 positions=jnp.zeros((t,), jnp.int32), dcp_rank=dr,
                                 cos_sin_cache=jnp.zeros((t, 64), jnp.bfloat16))
        sp = prologue.prologue(meta, T=t, cfg=prologue.PrologueCfg(kv_cache=kv, index_cache=idx, dcp=2, topk=16,
                                                                    decode_rows=8))
        wpl = layer_adapter.write_plan(sp, pages, sl.shape[0])
        assert p.num_tokens == t and p.pages_per_step == 256 and p.block_q == 8 and p.max_runs == wpl["max_runs"]
        assert p.from_scores == tuple(sorted(C.FROM.items()))
        for a, b in zip(p.runs, wpl["tables"]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        for name in ("work", "tile_info", "seq_pages", "nwork", "col", "sp", "words", "attn_pos", "table"):
            np.testing.assert_array_equal(np.asarray(getattr(p, name)), np.asarray(getattr(sp, name)), name)
        assert (t % 16 == 0) == sp.write_fp4
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT", "pair+rows+mt+rls+one+pv1+g32+ip+pes")
    with pytest.raises(NotImplementedError):
        ws_period.c4_plan(sl, bt, cu, dist, dr, kv, idx, t=16, dcp=2, topk=16, decode_rows=8, from_scores=C.FROM)


def test_ws_period_attn_gate():
    """ws_period_call's attn forms: an unknown form and a plan of the other form are refused before tracing."""
    assert ws_period.ATTN_FORMS == ("c32split", "c4")
    with pytest.raises(AssertionError):
        ws_period.ws_period_call(None, None, None, None, None, None, None, None, None, None, None, None, None, {}, {},
                                 period=None, geom=None, ep=None, attn="c5")


@pytest.mark.parametrize("t", [8, 16, 24, 32])
def test_ka_moe_ws_form_matches_full_form(served_interp, t):
    """The KA segment's Kernel A build (qkvn_late: the qkv weight in a scope after the routed experts) equals the
    MODE=full KA build (qkv weight in Kernel A's scratch) bitwise, at every c16 decode bucket (no c32 prologue)."""
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    h, e, fs, is_, nq = 1024, 128, 256, 128, 1536
    rows, srows = h + (h // (2 * fs)) * fs, h // 128 + (h // (2 * fs)) * (fs // 128)
    ks = iter(jax.random.split(jax.random.PRNGKey(t), 16))
    nrm = lambda shp, s=1.0: (s * jax.random.normal(next(ks), shp)).astype(jnp.float32)  # noqa: E731
    xa = nrm((N * t, h)).astype(jnp.bfloat16)
    res = nrm((N * t, h)).astype(jnp.bfloat16)
    nw = 1.0 + nrm((h,), 0.1)
    gate = nrm((e, h), 0.05).astype(jnp.bfloat16)
    bias = nrm((e,), 0.01)
    w1 = (64.0 * nrm((N * h, 2 * is_))).astype(jnp.float8_e4m3fn)
    s1 = jnp.full((N * 2 * is_,), 2.0 ** -10, jnp.float32)
    w2 = (64.0 * nrm((N * is_, h))).astype(jnp.float8_e4m3fn)
    s2 = jnp.full((N * h,), 2.0 ** -10, jnp.float32)
    tw = (2.0 * nrm((N, 2, e, rows, 2 * fs))).astype(jnp.float4_e2m1fn).reshape(N * 2, e, rows, 2 * fs)
    ts = jax.random.uniform(next(ks), (N * 2, e, srows, 2 * fs), jnp.float32, 0.002, 0.008)
    nw2 = 1.0 + nrm((h,), 0.1)
    wq = (64.0 * nrm((N * h, nq))).astype(jnp.float8_e4m3fn)
    sq = jnp.full((N * nq,), 2.0 ** -12, jnp.float32)

    def run(late):
        def f(xa, res, w1, s1, w2, s2, tw, ts, wq, sq):
            return ws_ka.ka_moe(xa, res, nw, gate, bias, w1, s1, w2, s2, tw, ts, jnp.int32(1), n=N, rank_axis="x",
                                qkv_next=(nw2, wq, sq), interpret=True, qkvn_late=late)
        sm = jax.shard_map(f, mesh=mesh, in_specs=(P("x"),) * 10, out_specs=(P("x"), P("x")), check_vma=False)
        return jax.jit(sm)(xa, res, w1, s1, w2, s2, tw, ts, wq, sq)

    a, b = run(False), run(True)
    for x, y in zip(a, b):
        assert np.isfinite(np.asarray(x, np.float32)).all()
        assert np.array_equal(_bits(x), _bits(y))


def test_ka_remote_scratch_layouts():
    """The KA segment's peer-written scratch (barrier skip) has the EP tail's shapes: the program shares one set."""
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer
    h, e, nq, t = 1024, 128, 1536, 32
    ka = ws_ka.ka_stage(n=N, t=t, h=h, e=e, is2=256, rows=1536, srows=12, f2=512, lo=0, hi=1, rank_axis="x", nq=nq,
                        interpret=True)
    ep = ep_layer.ep_stage(n=N, t=t, h=h, f=512, e=e, is2=256, num_experts=128, local=16, groups=18, num_moves=16,
                           rank_axis="x", nq=nq, gate_dtype=jnp.bfloat16, qkvn_late=True, interpret=True)
    ki = ws_period.ka_remote_scratch(ka.parts, routed=False)
    ei = ws_period.ka_remote_scratch(ep.ka_parts)
    sig = lambda p, ix: [(tuple(p.scratch[i].shape), str(getattr(p.scratch[i], "dtype", p.scratch[i]))) for i in ix]  # noqa: E731
    assert sig(ka.parts, ki) == sig(ep.ka_parts, ei)
    assert len(ka.parts.scratch) == len(ep.ka_parts.scratch) + 7


@pytest.mark.parametrize("fill", [False, True], ids=["zeros", "real"])
@pytest.mark.parametrize("src,dst", [(24, 32), (8, 16)], ids=["pad24_32", "pad8_16"])
def test_ws_pad_ka_valid_rows_match_chain(served_interp, monkeypatch, src, dst, fill):
    """TPU_MINIMAX_M3_MK_WS_PAD + TPU_MKB_WS_VALID_MASK with the KA segment: a src-T step (the src operands, cu_q_lens
    ending at src) on the dst-T mixed program (KA + EP layers) over padded rows equals the per-layer chain of the
    same padded step (zero rows: the model's pad op; the src-T chain itself cannot run, the c32 prologue takes
    T % 16 == 0 only) on the valid rows (qkv carry, residual) and on every cache, bitwise. fill="real": the
    program's padding rows hold real data instead of zeros and the bits still equal the zero-padded chain: Kernel A
    (both kinds) masks rows >= cu_q_lens[-1] (zero router weights), so padding rows change no real row, no real
    row's routing and no cache entry (test_ka_valid_mask_zeroes_padding_routes: their routes are all zero)."""
    from vllm_torchtpu.kernels.experimental.mkb import ws_pad_mb

    cfg = _small(monkeypatch)
    monkeypatch.setattr(ws_pad_mb, "DST", dst)
    monkeypatch.setenv("TPU_MKB_WS_VALID_MASK", "1")
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    pool = harness.Pool(mesh, seed=0)
    def padded_case(base, f):
        def fn(o):
            r = base.fn(ws_pad_mb.padded(o, f))
            return {k: (v[:src] if k in ("qkv", "residual") else v) for k, v in r.items()}
        return C.Case(base.name + "_pad", src, base.cfg, base.operands, fn, base.outputs, base.carry,
                      compare=base.compare, family=base.family, meta=base.meta)

    ref = _run(padded_case(ws_mb.ws_seq_ka(src, cfg, nl=NL), False), mesh, pool)
    got = _run(padded_case(ws_mb.ws_period(src, cfg, nl=NL, moe="mix", bskip=True, pre=True), fill), mesh, pool)
    sn = C._scale_name(ws_mb._cfg(cfg), 0)
    for k in ("qkv", "residual"):
        assert np.isfinite(np.asarray(ref[k], np.float32)).all()
        assert np.array_equal(_bits(ref[k]), _bits(got[k])), k
    nsc = -(-NL // 4)
    scs = np.asarray(got[f"{sn}_stk"]).reshape(N, nsc, -1)
    assert np.array_equal(_bits(np.asarray(ref[sn]).reshape(N, -1)), _bits(scs[:, -1])), sn
    kv, idx = np.asarray(got["kv_stk"]), np.asarray(got["idx_stk"])
    for l in range(NL):
        assert np.array_equal(_bits(kv.reshape(N, NL, -1)[:, l]),
                              _bits(np.asarray(ref[f"kv_{l:02d}"]).reshape(N, -1))), l
        assert np.array_equal(_bits(idx.reshape(N, NL, -1)[:, l]),
                              _bits(np.asarray(ref[f"idx_{l:02d}"]).reshape(N, -1))), l


@pytest.mark.parametrize("src,dst", [(24, 32), (8, 16)])
def test_ka_valid_mask_zeroes_padding_routes(served_interp, src, dst):
    """Kernel A's TP-dense body (the KA segment's) with the valid mask of a padded step: the routing table's padding
    rows are all zero (no expert picked for them, so the TP-dense hit list is the src step's) and the real rows'
    outputs equal the src-T call bitwise."""
    from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk

    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    h, e, fs, is_ = 1024, 128, 256, 128
    rows, srows = h + (h // (2 * fs)) * fs, h // 128 + (h // (2 * fs)) * (fs // 128)
    ks = iter(jax.random.split(jax.random.PRNGKey(dst), 16))
    nrm = lambda shp, s=1.0: (s * jax.random.normal(next(ks), shp)).astype(jnp.float32)  # noqa: E731
    xa = nrm((N, dst, h)).astype(jnp.bfloat16)
    res = nrm((N, dst, h)).astype(jnp.bfloat16)
    nw = 1.0 + nrm((h,), 0.1)
    gate = nrm((e, h), 0.05).astype(jnp.bfloat16)
    bias = nrm((e,), 0.01)
    w1 = (64.0 * nrm((N * h, 2 * is_))).astype(jnp.float8_e4m3fn)
    s1 = jnp.full((N * 2 * is_,), 2.0 ** -10, jnp.float32)
    w2 = (64.0 * nrm((N * is_, h))).astype(jnp.float8_e4m3fn)
    s2 = jnp.full((N * h,), 2.0 ** -10, jnp.float32)
    tw = (2.0 * nrm((N * e, rows, 2 * fs))).astype(jnp.float4_e2m1fn)
    ts = jax.random.uniform(next(ks), (N * e, srows, 2 * fs), jnp.float32, 0.002, 0.008)

    def call(t, mask):
        def f(xa, res, w1, s1, w2, s2, tw, ts):
            rm = None if mask is None else (jnp.arange(t) < src).astype(jnp.int32)
            return mk.mega_moe(xa[0, :t], res[0, :t], nw, gate, bias, w1, s1, w2, s2, tw, ts, jnp.int32(0), rm, n=N,
                               rank_axis="x", wdma=True, debug=True, interpret=pltpu.InterpretParams())
        sm = jax.shard_map(f, mesh=mesh, in_specs=(P("x"),) * 8, out_specs=P("x"), check_vma=False)
        return jax.jit(sm)(xa.reshape(N * dst, h).reshape(N, dst, h), res, w1, s1, w2, s2, tw, ts)

    out_s, res_s, dbg_s = call(src, None)
    out_p, res_p, dbg_p = call(dst, True)
    g_p = np.asarray(dbg_p[1]).reshape(N, dst, e)
    assert not g_p[:, src:].any(), "padding rows picked experts"
    assert g_p[:, :src].any()
    for a, b in ((out_s, out_p), (res_s, res_p)):
        a, b = np.asarray(a).reshape(N, src, h), np.asarray(b).reshape(N, dst, h)[:, :src]
        assert np.array_equal(_bits(a), _bits(b))


def test_ws_period_kall_router_t_gcol_body_matches_layer_chain(served_interp, monkeypatch):
    """The ws-c4 form with the KA segment's router_t + gcol_body Kernel A options (TPU_MINIMAX_M3_MEGA_MOE_OPTS rtt / gcb)
    equals the per-layer chain on the plain Kernel A bitwise (same bits, the persistent scratch layout unchanged)."""
    cfg = _small(monkeypatch)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    pool = harness.Pool(mesh, seed=0)
    ref = _run(ws_mb.ws_seq_kall(8, cfg, nl=NL), mesh, pool)
    monkeypatch.setattr(ws_ka, "ka_stage", functools.partial(ws_ka.ka_stage, router_t="t", gcol_body=True))
    got = _run(ws_mb.ws_period_kall_opt(8, cfg, nl=NL), mesh, pool)
    for k in ("qkv", "residual"):
        assert np.isfinite(np.asarray(ref[k], np.float32)).all()
        assert np.array_equal(_bits(ref[k]), _bits(got[k])), k
