# SPDX-License-Identifier: Apache-2.0
"""MKB c48 / c56 full layer in one call (S6): the DCP 4 attention layer (mkb.dcp4_layer.attn_layer) with the EP MoE
block as its tail (dcp4_layer.ep_tail: ep_layer.ep_moe's body, no redundant experts, row chunks rc96 / rc128, KA scope
o+a+y, the next layer's qkv in the bucket's served form) = attn_layer alone followed by ep_layer.ep_moe on its o_proj
partial, bit for bit (next qkv, next residual, the written caches), at T96 / T128 / T192 / T256 / T288. The parts are
checked against the served ops elsewhere: the attention bit for bit (test_mkb_dcp4_attn.py), the EP block within
REL_L2 2e-2 of the served composition (Kernel A numerics, GSM-gated: test_mkb_c32_ep_numerics / test_mkb_ka_scope),
the next-layer qkv bit for bit in the served forms (test_mkb_qkvn_served.py).

8 CPU devices = the TP8 mesh (2 DCP lanes), Pallas interpret, served c48 env + S0 flags, reduced MoE sizes (H 1024,
F 512, 128 experts = 8 x 16, shared slice 128, flat in-kernel all-reduces). Interpreter limit: the routed experts'
stream is skipped in both arms (see _env); the call's own routed path is covered by AOT and the ep_moe tests."""

import contextlib
import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh, PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import dcp4_layer, ep_layer, layer  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import ep_routed as epr  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import prologue as pro  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import cases_dcp4 as K  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import served_env  # noqa: E402

F32, BF16, I32, U8 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.uint8
FP4, E4M3 = jnp.float4_e2m1fn, jnp.float8_e4m3fn
N, D, HL, G, DCP, NQ = 8, 128, 8, 2, 4, 1536
H, F, IS, E = 1024, 512, 128, 128
LOCAL = E // N
SC = "x+a+g+r+p+k"  # MKB_EP_SCOPE of the c48 arm (no c768 stream chunk; chunk = F here)
KA = "96=o+y;128=o+y;192=o+y;*=o+a+y"  # MKB_KA_SCOPE per bucket (da exos mb 12-18)
S0 = {"TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS": "256", "TPU_MINIMAX_M3_FP4_SCORE_GLUE_OPT": "1",
      "TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES": "65536",
      "TPU_MINIMAX_M3_FP8_WIDEN_LINEARS": "qkv_proj@97-512;o_proj@97-512"}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    if len(jax.devices()) < N:
        pytest.skip("needs 8 host devices")
    for k, v in {**served_env.C48, **S0}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("TPU_MINIMAX_M3_INDEX_HEADS_FOLDED_SCALES", raising=False)
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    # The routed experts' weight stream (gmm_decode_stream: DMAs of dynamic size) runs only under the TPU-semantic
    # interpreter, the DCP 4 stage only under the discharge one: in one call the routed step is skipped in both arms
    # (MKB_EP_PROBE=routed_off; the same ep_routed code runs in both on TPU). Everything else of the EP block runs:
    # AR1, residual add, norm, router, shared expert, AR2, the served-form next qkv.
    monkeypatch.setenv("MKB_EP_PROBE", "routed_off")
    monkeypatch.setattr(mk, "SHARED_CN", 512)
    monkeypatch.setattr(epr, "GC_COLS", 256)
    served_env.configure_max_free("c48")
    mk._build.cache_clear()
    jax.clear_caches()
    yield
    mk._build.cache_clear()


@contextlib.contextmanager
def legacy_remote_shim():
    """CPU harness only: the one call holds the DCP 4 stage (whose ref bitcasts need the discharge interpreter,
    pallas_call(interpret=True)) and Kernel A (written for TPU device ids and the TPU-semantic interpreter). Under the
    discharge interpreter a remote copy takes a bare device index on the 1-D mesh, its waits trace only as local
    descriptors of the same size on the same semaphore, and there is no remote signal (the ranks run in lockstep:
    a barrier round's n signals land on the rank itself). This maps Kernel A's forms to those while the test traces;
    the kernels' TPU code is unchanged."""
    real_copy, real_signal = pltpu.make_async_remote_copy, pl.semaphore_signal

    class _Remote:
        def __init__(self, src, dst, ssem, rsem, c):
            self.src, self.dst, self.ssem, self.rsem, self.c = src, dst, ssem, rsem, c

        def start(self, *a, **k):
            self.c.start(*a, **k)

        def wait_send(self):
            pltpu.make_async_copy(self.src, self.src, self.ssem).wait()

        def wait_recv(self):
            pltpu.make_async_copy(self.dst, self.dst, self.rsem).wait()

        def wait(self):
            self.wait_send()
            self.wait_recv()

    def copy(src, dst, send_sem, recv_sem, device_id, device_id_type=None):
        if isinstance(device_id, tuple) and len(device_id) == 1:
            device_id = device_id[0]
        c = real_copy(src, dst, send_sem, recv_sem, device_id=device_id, device_id_type=device_id_type)
        return _Remote(src, dst, send_sem, recv_sem, c)

    def signal(sem, inc=1, *, device_id=None, device_id_type=None, **kw):
        return real_signal(sem, inc, **kw)

    pltpu.make_async_remote_copy, pl.semaphore_signal = copy, signal
    try:
        yield
    finally:
        pltpu.make_async_remote_copy, pl.semaphore_signal = real_copy, real_signal


def rc_for(t):
    """The c48 / c56 row chunk of the routed experts: 96 where it divides T, else 128 (T128: one chunk)."""
    return 96 if t % 96 == 0 else 128


def _inputs(t, seed=0):
    cfg = K.smoke()
    (sl, bt, cu, dist), pages = K.step_meta(t, cfg, seed)
    rng = np.random.default_rng(seed + 11 * t)
    g = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C
    w = dict(
        qkv=jnp.asarray(g(N * t, NQ), BF16), cos_sin=jnp.asarray(rng.uniform(-1, 1, (t, 64)), BF16),
        qkt=jnp.asarray(1.0 + 0.1 * g(HL + 3, D), F32),
        kv=jnp.asarray(rng.integers(0, 256, (N * pages, 16, 4, 2 * G * D)), U8),
        idx=C.index_cache_init()(jax.random.key(seed + t), (N * pages, 17, 4, D), U8),
        sc=jnp.asarray(rng.uniform(0.02, 0.1, (N * pages, 8, 128)), F32),
        o_w=jnp.asarray(g(HL * D, H) * 0.5).astype(E4M3), o_s=jnp.asarray(2.0 ** rng.integers(-9, -5, (H,)), F32),
        rank=jnp.arange(N, dtype=I32),
        res=jnp.asarray(g(N * t, H), BF16), norm_w=jnp.asarray(1 + 0.1 * g(H), F32),
        gate_w=jnp.asarray(g(E, H) * 0.05, BF16), bias=jnp.asarray(g(E) * 0.01, F32),
        sh_w1=jnp.asarray(g(N * H, 2 * IS) * 64).astype(E4M3),
        sh_s1=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, 2 * IS)), BF16),
        sh_w2=jnp.asarray(g(N * IS, H) * 64).astype(E4M3),
        sh_s2=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, H)), BF16),
        w13=jnp.asarray(g(N, LOCAL, H, 2 * F) * 2).astype(FP4),
        s13=jnp.asarray(rng.uniform(0.002, 0.008, (N, LOCAL, H // 128, 1, 2 * F)), F32),
        w2=jnp.asarray(g(N, LOCAL, F, H) * 2).astype(FP4),
        s2=jnp.asarray(rng.uniform(0.002, 0.008, (N, LOCAL, F // 128, 1, H)), F32),
        nw2=jnp.asarray(1 + 0.1 * g(H), F32), wq=jnp.asarray(g(N * H, NQ) * 64).astype(E4M3),
        sq=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, NQ)), F32))
    return w, tuple(jnp.asarray(x) for x in (sl, bt, cu, dist))


ROWS = ("qkv", "kv", "idx", "sc", "rank", "res", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "w13", "s13", "w2", "s2",
        "wq", "sq")
ORDER = ("qkv", "cos_sin", "qkt", "kv", "idx", "sc", "o_w", "o_s", "rank", "res", "norm_w", "gate_w", "bias",
         "sh_w1", "sh_s1", "sh_w2", "sh_s2", "w13", "s13", "w2", "s2", "nw2", "wq", "sq")


@functools.lru_cache(maxsize=None)
def _run(t, row0, seed=0):
    w, meta = _inputs(t, seed)
    sl, bt, cu, dist = meta
    rc = rc_for(t)

    def body(*a):
        d = {nm: (x[0] if nm in ("w13", "s13", "w2", "s2") else x) for nm, x in zip(ORDER, a)}
        me = d["rank"]
        dr = jax.lax.rem(me, DCP)
        cfg = pro.PrologueCfg(kv_cache=d["kv"], index_cache=d["idx"], dcp=DCP, dcp4=True, index_heads=G)
        m = pro.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                         positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=d["cos_sin"])
        plan = pro.prologue(m, T=t, cfg=cfg)
        geom = dcp4_layer.Dcp4Geom(t=t, h=H)
        att = dict(plan=plan, meta=(sl, bt, cu), qkv=d["qkv"], cos_sin=d["cos_sin"], qk_tab=d["qkt"], kv=d["kv"],
                   idx=d["idx"], sc=d["sc"], o_w=d["o_w"], o_s=d["o_s"], me=me, dcp_rank=dr, row0=row0)
        moe = (d["norm_w"], d["gate_w"], d["bias"], d["sh_w1"], d["sh_s1"][0], d["sh_w2"], d["sh_s2"][0],
               d["w13"][None], d["s13"][None], d["w2"][None], d["s2"][None])
        nxt = (d["nw2"], d["wq"], d["sq"][0])
        ekw = dict(n=N, rank_axis="x", num_experts=E, local=LOCAL, chunk=F, interpret=True, overlap="a,b2,d",
                   scope=SC, row_chunk=rc if rc < t else None, ka_scope=KA)
        # one call: attention + EP + next qkv
        tail = dcp4_layer.ep_tail(t, d["res"], *moe, jnp.zeros((), I32), nxt, **ekw)
        with legacy_remote_shim():
            q1, r1, kv1, idx1, sc1 = layer.layers_call(geom, 1, moe=layer.ATTN_DCP4, interpret=True,
                                                       dcp4=dict(att, tail=tail))
        # reference: attention alone, then ep_moe on its o_proj partial
        xa, kv2, idx2, sc2 = layer.layers_call(geom, 1, moe=layer.ATTN_DCP4, interpret=True, dcp4=att)
        ekw2 = dict(ekw, groups=LOCAL, skip_padded=True)
        ekw2.pop("chunk")
        q2, r2 = ep_layer.ep_moe(xa, d["res"], *moe[:7], *moe[7:], None, jnp.zeros((), I32), chunk=F,
                                 qkv_next=nxt, qkvn_form=ep_layer.serving_qkvn_form(t, NQ, H), **ekw2)
        return (q1, r1, kv1, idx1, sc1), (q2, r2, kv2, idx2, sc2)

    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    sp = tuple(P("x") if nm in ROWS else P() for nm in ORDER)
    sp = tuple(P("x") if nm in ("w13", "s13", "w2", "s2") else s for nm, s in zip(ORDER, sp))
    outs = ((P("x"),) * 5, (P("x"),) * 5)
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=sp, out_specs=outs, check_vma=False))
    a, b = f(*[w[nm] for nm in ORDER])
    return [np.asarray(x) for x in a], [np.asarray(x) for x in b]


def _bits(x):
    x = np.ascontiguousarray(x)
    return x.view({1: np.uint8, 2: np.uint16, 4: np.uint32}[x.dtype.itemsize])


@pytest.mark.parametrize("t", (96, 128, 192, 256, 288))
def test_layer_ep_one_call_bitwise(t):
    a, b = _run(t, 4 if t % 64 else 0)
    names = ("qkv_next", "res_next", "kv", "idx", "sc")
    assert np.isfinite(a[0].astype(np.float32)).all()
    bad = {n: int((_bits(x) != _bits(y)).sum()) for n, x, y in zip(names, a, b) if (_bits(x) != _bits(y)).any()}
    assert not bad, bad


@functools.lru_cache(maxsize=None)
def _run_nl2(t, seed=0):
    """Two layers (scale rows 0 and 4, own caches, the same weights) in one layers_dcp4 call vs two one-layer calls,
    the second on the first's next qkv / residual."""
    w, meta = _inputs(t, seed)
    w2_, _ = _inputs(t, seed + 1)
    sl, bt, cu, dist = meta
    rc = rc_for(t)
    order2 = ORDER + ("kv2", "idx2")
    w = dict(w, kv2=w2_["kv"], idx2=w2_["idx"])

    def body(*a):
        d = {nm: (x[0] if nm in ("w13", "s13", "w2", "s2") else x) for nm, x in zip(order2, a)}
        me = d["rank"]
        dr = jax.lax.rem(me, DCP)
        cfg = pro.PrologueCfg(kv_cache=d["kv"], index_cache=d["idx"], dcp=DCP, dcp4=True, index_heads=G)
        m = pro.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                         positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=d["cos_sin"])
        plan = pro.prologue(m, T=t, cfg=cfg)
        geom = dcp4_layer.Dcp4Geom(t=t, h=H)
        moe = (d["norm_w"], d["gate_w"], d["bias"], d["sh_w1"], d["sh_s1"][0], d["sh_w2"], d["sh_s2"][0],
               d["w13"][None], d["s13"][None], d["w2"][None], d["s2"][None])
        nxt = (d["nw2"], d["wq"], d["sq"][0])
        ekw = dict(n=N, rank_axis="x", num_experts=E, local=LOCAL, chunk=F, interpret=True, overlap="a,b2,d",
                   scope=SC, row_chunk=rc if rc < t else None, ka_scope=KA)

        def att(qkv, kv, idx, row0, res):
            return dict(plan=plan, meta=(sl, bt, cu), qkv=qkv, cos_sin=d["cos_sin"], qk_tab=d["qkt"], kv=kv,
                        idx=idx, sc=d["sc"], o_w=d["o_w"], o_s=d["o_s"], me=me, dcp_rank=dr, row0=row0,
                        tail=dcp4_layer.ep_tail(t, res, *moe, jnp.zeros((), I32), nxt, **ekw))
        with legacy_remote_shim():
            one = dcp4_layer.layers_dcp4([att(d["qkv"], d["kv"], d["idx"], 0, d["res"]),
                                          att(d["qkv"], d["kv2"], d["idx2"], 4, d["res"])], geom=geom,
                                         interpret=True)
            q1, r1, *c1 = layer.layers_call(geom, 1, moe=layer.ATTN_DCP4, interpret=True,
                                            dcp4=att(d["qkv"], d["kv"], d["idx"], 0, d["res"]))
            q2, r2, *c2 = layer.layers_call(geom, 1, moe=layer.ATTN_DCP4, interpret=True,
                                            dcp4=att(q1, d["kv2"], d["idx2"], 4, r1))
        return tuple(one[:2]), (q2, r2)

    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    sp = tuple(P("x") if nm in ROWS or nm in ("w13", "s13", "w2", "s2", "kv2", "idx2") else P() for nm in order2)
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=sp, out_specs=((P("x"),) * 2, (P("x"),) * 2),
                              check_vma=False))
    a, b = f(*[w[nm] for nm in order2])
    return [np.asarray(x) for x in a], [np.asarray(x) for x in b]


def test_layers_dcp4_nl2_t96():
    a, b = _run_nl2(96)
    bad = {n: int((_bits(x) != _bits(y)).sum()) for n, x, y in zip(("qkv", "res"), a, b) if (_bits(x) != _bits(y)).any()}
    assert not bad, bad
