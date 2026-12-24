# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_WS_ATTN_C4 (the hybrid: ws_period attn="c4" in the served MODE=ws program), dispatch / env side:
the flag parse and env refusals, the flag-off config / operand list / trace env (unchanged), the scoped fused /
indexer trace env (set during the c4 op's trace only, restored after, also under freeze_envs), and the op body of a
c4 program (C4Plan from the step meta, me = the c32 prologue's vrank, ws_period_call(attn="c4")) with the heavy
stages mocked. The numerics of the hybrid program are tests/kernels/experimental/test_mkb_ws_ka.py
(test_ws_period_kall_c4_matches_layer_chain)."""

import os
import types

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from tests.models.minimax_m3.test_mkb_ws_ka_glue import C16E_KA
from vllm_torchtpu import envs
from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb
from vllm_torchtpu.models.minimax_m3 import mkb_ws

# c16e + the KA segment on both WS programs, the T16 program with the c4 attention
C16E_KA_C4 = dict(C16E_KA, TPU_MINIMAX_M3_MK_WS_KA_BUCKETS="16+32", TPU_MINIMAX_M3_MK_WS_ATTN_C4="16")
BASE = dict(t=16, axis="x", n=8, dcp=2, hq=8, d=128, topk=16, decode_rows=8, eps=1e-6, first=4, layers=56,
            rows0=(0, 2, 4, 6), sc_share=4, offs=(), aux_rows=(), ar=None, moe="ep",
            ka=(4, 60, ("dsc",)), ep=(256, 32, 8, 1, False, 1536, 3))
FROM = (("depth", 6), ("init_blocks", 0), ("local_blocks", 1))
SERVED_FUSED = "pair+rows+mt+rls+one+pv1+g32+ip+pes"
SERVED_IDX = "noclamp+defer+lanes+ds+spread+pages128+even"


def test_parse():
    assert mb.ws_attn_c4_buckets("") == () and mb.ws_attn_c4_buckets(" ") == ()
    assert mb.ws_attn_c4_buckets("16") == (16,) and mb.ws_attn_c4_buckets("32+16") == (16, 32)
    assert mb.ws_attn_c4_buckets("16,32") == (16, 32)
    with pytest.raises(ValueError, match="WS_ATTN_C4"):
        mb.ws_attn_c4_buckets("1x")


def test_parse_reads_envs(monkeypatch):
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_WS_ATTN_C4", raising=False)
    assert envs.TPU_MINIMAX_M3_MK_WS_ATTN_C4 == "" and mb.ws_attn_c4_buckets() == ()
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_WS_ATTN_C4", "16+32")
    assert mb.ws_attn_c4_buckets() == (16, 32)


def test_refusals():
    assert mb.ws_attn_c4_refusals({}) == []
    assert mb.ws_attn_c4_refusals(C16E_KA) == []  # flag off: nothing checked
    assert mb.ws_attn_c4_refusals(C16E_KA_C4) == []
    assert mb.ws_attn_c4_refusals(dict(C16E_KA_C4, TPU_MINIMAX_M3_MK_WS_ATTN_C4="16+32")) == []
    # the EP tail (served c16 / c32: no KA segment, or the bucket not a KA program): arm_ws checks the MoE form
    assert mb.ws_attn_c4_refusals(dict(C16E_KA_C4, TPU_MINIMAX_M3_MK_WS_KA_LAYERS="")) == []
    assert mb.ws_attn_c4_refusals(dict(C16E_KA_C4, TPU_MINIMAX_M3_MK_WS_KA_BUCKETS="32")) == []
    bad = {
        "pad src": (dict(C16E_KA_C4, TPU_MINIMAX_M3_MK_WS_ATTN_C4="24"), "not a TPU_MINIMAX_M3_MK_WS_PAD src"),
        "not WS": (dict(C16E_KA_C4, TPU_MINIMAX_M3_MK_WS_ATTN_C4="48"), "must be a WS bucket"),
        "> 128": (dict(C16E_KA_C4, TPU_MINIMAX_M3_MK_WS_BUCKETS="16+24+32+160", TPU_MINIMAX_M3_MK_WS_KA_BUCKETS="160",
                       TPU_MINIMAX_M3_MK_WS_ATTN_C4="160"), "> 128 rows"),
        "fused opt no pk": (dict(C16E_KA_C4, TPU_MINIMAX_M3_MK_WS_ATTN_C4_FUSED_OPT="pair+rows+mt+ip+pes"),
                            "needs pk"),
        "splitbar not c4": (dict(C16E_KA_C4, MKB_WS_KA_SPLITBAR="16+32"), "MKB_WS_KA_SPLITBAR"),
        "c4 onebar not c4": (dict(C16E_KA_C4, MKB_WS_C4_ONEBAR="24"), "MKB_WS_C4_ONEBAR"),
        "spec": (dict(C16E_KA_C4, TPU_MINIMAX_M3_MK_WS_ATTN_C4="x"), "WS bucket list"),
    }
    for name, (env, needle) in bad.items():
        out = mb.ws_attn_c4_refusals(env)
        assert any(needle in r for r in out), (name, out)
    # TPU_MKB_WS_ATT_ONEBAR does not reach the c4 programs (MKB_WS_C4_ONEBAR is theirs): any value is fine
    assert mb.ws_attn_c4_refusals(dict(C16E_KA_C4, TPU_MKB_WS_ATT_ONEBAR="32")) == []
    assert mb.ws_attn_c4_refusals(dict(C16E_KA_C4, TPU_MKB_WS_ATT_ONEBAR="1")) == []
    c4 = mb.ws_attn_c4_buckets(C16E_KA_C4["TPU_MINIMAX_M3_MK_WS_ATTN_C4"])
    sub = "+".join(str(b) for b in c4)
    assert mb.ws_attn_c4_refusals(dict(C16E_KA_C4, MKB_WS_KA_SPLITBAR=sub, MKB_WS_C4_ONEBAR="1")) == []


def test_opt_scope_overrides_env(monkeypatch):
    """msa_dcp_fused / msa_indexer opt_scope: the trace reads the scoped options, not os.environ (c32hyb2 j-05205a63:
    the ws_t32 c4 trace saw the served fused OPT), per thread, nested scopes restore."""
    import threading

    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_indexer
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, "pair+rows+mt+ip+pes")
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "noclamp")
    assert "pk" not in msa_dcp_fused.fused_opt()
    seen = {}
    with msa_dcp_fused.opt_scope(mkb_ws.C4_FUSED_OPT), msa_indexer.opt_scope(mkb_ws.C4_INDEXER_OPT):
        assert "pk" in msa_dcp_fused.fused_opt() and "pair" not in msa_dcp_fused.fused_opt()
        assert msa_indexer.decode_opt().spread and msa_indexer.decode_opt().pages == 256
        # os.environ rewritten mid-trace (another writer): the scope still wins
        monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, "rows")
        assert "pk" in msa_dcp_fused.fused_opt()
        with msa_dcp_fused.opt_scope("rows+mt"):
            assert msa_dcp_fused.fused_opt() == frozenset({"rows", "mt"})
        assert "pk" in msa_dcp_fused.fused_opt()
        # another thread does not see this thread's scope
        th = threading.Thread(target=lambda: seen.update(opt=msa_dcp_fused.fused_opt()))
        th.start()
        th.join()
    assert seen["opt"] == frozenset({"rows"})
    assert msa_dcp_fused.fused_opt() == frozenset({"rows"})
    assert not msa_indexer.decode_opt().spread


def test_arm_refusals():
    """arm_ws' checks against the armed program: WS program buckets, the EP tail, and a verified MoE form per c4
    bucket (EP tail on every layer, or the all-KA program 4..59); a partial KA segment is refused."""
    ka = (4, 60, ("dsc",))
    assert mkb_ws.c4_arm_refusals((16,), (16, 32), ka, (16, 32), 4, 56) == []      # all-KA
    assert mkb_ws.c4_arm_refusals((16, 32), (16, 32), (), (), 4, 56) == []        # EP tail (served c16 / c32)
    assert mkb_ws.c4_arm_refusals((16,), (16, 32), ka, (32,), 4, 56) == []        # T16 not a KA program: EP tail
    assert mkb_ws.c4_arm_refusals((16,), (16, 32), (4, 26, ()), (32,), 4, 56) == []  # partial KA elsewhere only
    bad = {
        "not a program": (((24,), (16, 32), ka, (16, 24, 32), 4, 56), "not a WS program"),
        "KA partial": (((16,), (16, 32), (4, 26, ()), (16,), 4, 56), "a partial KA segment"),
        "dual": (((16,), (16, 32), (), (), 4, 56, "tp"), "needs the EP tail"),
    }
    for name, (args, needle) in bad.items():
        out = mkb_ws.c4_arm_refusals(*args)
        assert any(needle in r for r in out), (name, out)


def test_env_refusals_include_c4():
    assert mb.env_refusals(C16E_KA_C4) == []
    out = mb.env_refusals(dict(C16E_KA_C4, TPU_MINIMAX_M3_MK_WS_ATTN_C4="48"))
    assert any("TPU_MINIMAX_M3_MK_WS_ATTN_C4" in r for r in out), out


def test_flag_off_config_and_args():
    """Flag off: the op's operand list and config are the old ones (no dist, c4=(), equal WsCfg)."""
    assert mkb_ws.ws_args("ep") == mkb_ws.WS_ARGS_EP and mkb_ws.ws_args("tp") == mkb_ws.WS_ARGS
    assert mkb_ws.ws_args("ep", True) == mkb_ws.WS_ARGS_EP + ("ka_tw", "ka_ts")
    assert mkb_ws.ws_args("ep", True, True) == mkb_ws.WS_ARGS_EP + ("ka_tw", "ka_ts", "dist")
    assert mkb_ws.WsCfg.__dataclass_fields__["c4"].default == ()
    assert mkb_ws.WsCfg.__dataclass_fields__["c4_env"].default == ()
    over = mkb_ws.c4_trace_env()
    assert mkb_ws.program_c4(32, (), FROM, over) == {} and mkb_ws.program_c4(32, (16,), FROM, over) == {}
    assert mkb_ws.WsCfg(**dict(BASE, t=32), **mkb_ws.program_c4(32, (16,), FROM, over)) == mkb_ws.WsCfg(
        **dict(BASE, t=32))
    on = mkb_ws.WsCfg(**BASE, **mkb_ws.program_c4(16, (16,), FROM, over))
    assert on != mkb_ws.WsCfg(**BASE) and on.c4 == FROM and dict(on.c4_env) == over


def test_trace_env_defaults_and_overrides(monkeypatch):
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_WS_ATTN_C4_FUSED_OPT", raising=False)
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_WS_ATTN_C4_INDEXER_OPT", raising=False)
    over = mkb_ws.c4_trace_env()
    assert over == {"TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT": "rows+mt+pk+rp+et+rls+one+pv1+g32",
                    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": "noclamp+defer+lanes+ds+spread+pages256+even"}
    assert mkb_ws.c4_env_refusals(over) == []
    # the mb arm's values (ws_mb.C4_ATTN_ENV) are the served defaults (text check: importing ws_mb sets the c32 env)
    with open(os.path.join(os.path.dirname(mkb_ws.__file__), "..", "..", "kernels", "experimental", "mkb",
                           "ws_mb.py")) as f:
        src = f.read()
    for k, v in over.items():
        assert f'"{k}": "{v}"' in src, k
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_WS_ATTN_C4_FUSED_OPT", "rows+mt+pk+rp+et")
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_WS_ATTN_C4_INDEXER_OPT", "noclamp+defer+lanes+ds+spread+pages128+even")
    over = mkb_ws.c4_trace_env()
    assert over["TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"] == "rows+mt+pk+rp+et"
    assert over["TPU_MINIMAX_M3_INDEXER_DECODE_OPT"].endswith("pages128+even")
    assert mkb_ws.c4_env_refusals(over) == []
    for spec, needle in ((SERVED_FUSED, "needs pk"), ("rows+mt+pk+cs", "needs pk"), ("rows+zz", "unknown items")):
        out = mkb_ws.c4_env_refusals(dict(over, TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT=spec))
        assert any(needle in r for r in out), (spec, out)


@pytest.fixture
def served_env(monkeypatch):
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT", SERVED_FUSED)
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", SERVED_IDX)
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_WS_ATTN_C4_FUSED_OPT", raising=False)
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_WS_ATTN_C4_INDEXER_OPT", raising=False)
    envs.unfreeze_envs()
    yield
    envs.unfreeze_envs()


def _readers():
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_indexer
    return msa_dcp_fused.fused_opt(), msa_indexer.decode_opt().pages


@pytest.mark.parametrize("frozen", [False, True], ids=["live", "frozen"])
def test_scope_sets_and_restores(served_env, frozen):
    """The c4 op's trace scope (mb._scoped(body, over), as _jax_op wraps body and fake): the kernels' readers see
    the c4 values inside, the served values before and after (os.environ restored); under freeze_envs too (a read
    before the scope stored the served value as an envs global)."""
    fused, pages = _readers()
    assert "ip" in fused and "pk" not in fused and pages == 128
    if frozen:
        envs.freeze_envs()
        assert envs.TPU_MINIMAX_M3_INDEXER_DECODE_OPT == SERVED_IDX
        assert "TPU_MINIMAX_M3_INDEXER_DECODE_OPT" in vars(envs)  # stored
    over = mkb_ws.c4_trace_env()
    seen = {}

    def body(x):
        seen["in"] = _readers()
        seen["env"] = (os.environ["TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"], os.environ["TPU_MINIMAX_M3_INDEXER_DECODE_OPT"])
        return x + 1

    assert mb._scoped(body, over)(1) == 2
    fused_in, pages_in = seen["in"]
    assert "pk" in fused_in and "ip" not in fused_in and "pair" not in fused_in and pages_in == 256
    assert seen["env"] == (over["TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"], over["TPU_MINIMAX_M3_INDEXER_DECODE_OPT"])
    assert os.environ["TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"] == SERVED_FUSED
    assert os.environ["TPU_MINIMAX_M3_INDEXER_DECODE_OPT"] == SERVED_IDX
    fused, pages = _readers()
    assert "ip" in fused and pages == 128
    assert envs.TPU_MINIMAX_M3_INDEXER_DECODE_OPT == SERVED_IDX


def test_scope_restores_on_error(served_env):
    def body():
        raise KeyError("boom")

    with pytest.raises(KeyError):
        mb._scoped(body, mkb_ws.c4_trace_env())()
    assert os.environ["TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"] == SERVED_FUSED
    assert _readers()[1] == 128


def test_flag_off_scope_is_identity():
    def body():
        return 0

    assert mb._scoped(body, {}) is body


def test_build_op_over_and_args(monkeypatch):
    """build_ws_op: a c4 program's op is traced under the c4 env (over=) and takes dist last; the flag-off program
    keeps over={} (the process env) and the old operand list."""
    seen = {}

    def fake_jax_op(name, mesh, body, names, in_specs, out_specs, fake, list_names=(), over=None):
        seen[name] = (names, over, len(in_specs))
        return object()

    monkeypatch.setattr(mb, "_jax_op", fake_jax_op)
    over = mkb_ws.c4_trace_env()
    mkb_ws.build_ws_op(None, mkb_ws.WsCfg(**dict(BASE, t=32)), "off")
    mkb_ws.build_ws_op(None, mkb_ws.WsCfg(**BASE, **mkb_ws.program_c4(16, (16,), FROM, over)), "on")
    names, o, n = seen["off"]
    assert o == {} and names == mb.C32_PLAN_OUT + mkb_ws.ws_args("ep", True) and n == len(names)
    names, o, n = seen["on"]
    assert o == over and names == mb.C32_PLAN_OUT + mkb_ws.ws_args("ep", True) + ("dist",) and n == len(names)


# ---------------------------------------------------------------------------------------- op body (stages mocked)
T, H, NQ, TMAX = 16, 256, 1536, 32


def _body_args(c):
    p = {nm: jnp.zeros((1,), jnp.int32) for nm in mb.C32_PLAN_OUT}
    p["cos_sin"] = jnp.arange(TMAX * 64, dtype=jnp.float32).reshape(TMAX, 64).astype(jnp.bfloat16)
    p["vrank"] = jnp.asarray([5], jnp.int32)  # lane 2, DCP rank 1
    L = 60
    o = dict(qkv0=jnp.zeros((T, NQ), jnp.bfloat16), res0=jnp.zeros((T, H), jnp.bfloat16),
             sl=jnp.zeros((8,), jnp.int32), bt=jnp.zeros((8 * 4,), jnp.int32), cu=jnp.zeros((9,), jnp.int32),
             kv=jnp.zeros((L, 4, 16, 2, 128), jnp.uint8), idx=jnp.zeros((L, 4, 16, 1, 128), jnp.uint8),
             sc=jnp.zeros((L // 4, 4, 16), jnp.float32), qkt=jnp.zeros((L, 11, 128), jnp.float32),
             o_w=jnp.zeros((L, 1024, H), jnp.float8_e4m3fn), o_s=jnp.zeros((L, H), jnp.float32),
             norms=jnp.zeros((2 * L, H), jnp.float32), bias=jnp.zeros((L, 32), jnp.float32),
             s1=jnp.zeros((L, 64), jnp.float32), s2=jnp.zeros((L, H), jnp.float32),
             gate=jnp.zeros((L, 32, H), jnp.bfloat16), w1s=jnp.zeros((L, H, 64), jnp.bfloat16),
             w2s=jnp.zeros((L, 32, H), jnp.bfloat16), w13=jnp.zeros((L, 4, 8), jnp.uint8),
             s13=jnp.zeros((L, 4, 8), jnp.float32), w2=jnp.zeros((L, 4, 8, 8), jnp.uint8),
             s2e=jnp.zeros((L, 4, 8), jnp.float32), moves=jnp.zeros((L, 8), jnp.int32),
             wq=jnp.zeros((L, H, NQ), jnp.float8_e4m3fn), sq=jnp.zeros((L, NQ), jnp.float32),
             ka_tw=jnp.zeros((56, 32, 16, 8), jnp.uint8), ka_ts=jnp.zeros((56, 32, 4, 8), jnp.float32),
             dist=jnp.asarray([8, 0, 8], jnp.int32))
    names = mkb_ws.ws_args(c.moe, bool(c.ka), bool(c.c4))
    return [p[nm] for nm in mb.C32_PLAN_OUT] + [o[nm] for nm in names], p, o


@pytest.fixture
def mocked(monkeypatch):
    from vllm_torchtpu.kernels.experimental.mkb import (
        ep_layer,
        layer_adapter,
        ws_ka,
        ws_period,
    )
    calls = {}
    monkeypatch.setattr(ep_layer, "ep_stage", lambda **kw: "EP")
    monkeypatch.setattr(ws_ka, "ka_stage", lambda **kw: "KA")
    monkeypatch.setattr(layer_adapter, "_s_table", lambda interpret: jnp.zeros((4, 128), jnp.float32))

    def c4_plan(*args, **kw):
        calls["c4_plan"] = (args, kw)
        return "C4PLAN"

    def call(plan, meta, qkv0, res0, cos_sin, *rest, **kw):
        from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_indexer
        calls["call"] = (plan, cos_sin, rest, kw)
        calls["opts"] = (msa_dcp_fused.fused_opt(), msa_indexer.decode_opt())
        return qkv0, res0, None, None, None

    monkeypatch.setattr(ws_period, "c4_plan", c4_plan)
    monkeypatch.setattr(ws_period, "ws_period_call", call)
    return calls


def test_body_c4_program(mocked, monkeypatch):
    """A c4 program's body: the C4Plan from the step meta (dist operand, DCP rank = vrank % dcp, one layer's caches,
    the arm's from_scores), me = the c32 prologue's vrank, cos_sin = its rows [:T], ws_period_call(attn="c4") with
    the KA barrier round kept (B2)."""
    c = mkb_ws.WsCfg(**BASE, **mkb_ws.program_c4(16, (16,), FROM, mkb_ws.c4_trace_env()))
    args, p, o = _body_args(c)
    # the served c32 fused env in os.environ (no env_scope here): the body still traces with the c4 options
    monkeypatch.setenv(mkb_ws.FUSED_OPT_ENV, "pair+rows+mt+rls+one+pv1+g32+ip+pes")
    qkv, resid, aux = mkb_ws.ws_body(c)(*args)
    fo, io = mocked["opts"]
    assert "pk" in fo
    assert "pair" not in fo and io.spread and io.pages == 256
    assert qkv.shape == (T, NQ) and resid.shape == (T, H) and aux.shape == (1, T, H)
    (sl, bt, cu, dist, dr, kv1, idx1), kw = mocked["c4_plan"]
    assert sl is o["sl"] and bt is o["bt"] and cu is o["cu"] and dist is o["dist"]
    assert np.asarray(dr).tolist() == [1]
    assert kv1.shape == o["kv"].shape[1:] and idx1.shape == o["idx"].shape[1:]
    assert kw == dict(t=T, dcp=2, topk=16, decode_rows=8, from_scores=dict(FROM))
    plan, cos_sin, rest, kw = mocked["call"]
    assert plan == "C4PLAN"
    assert np.array_equal(np.asarray(cos_sin, np.float32), np.asarray(p["cos_sin"][:T], np.float32))
    me = rest[7]  # (qk_tab, kv, idx, sc, o_w, o_s, s_table, me, ...)
    assert np.asarray(me).tolist() == [5]
    assert kw["attn"] == "c4" and kw["ka_barrier_skip"] is None and kw["ka"] == "KA" and kw["ep"] == "EP"


def test_body_flag_off_program(mocked, monkeypatch):
    """The flag-off body: the c32 plan cut, me = plan.vrank, ws_period_call without attn and with the KA barrier
    skip (the old call), and no C4Plan."""
    import jax

    names = mb.C32_PLAN_OUT[1:-1]

    @jax.tree_util.register_pytree_node_class
    class _Plan:
        def __init__(self, *leaves):
            self.leaves = leaves
            self.vrank = leaves[0]

        def tree_flatten(self):
            return self.leaves, None

        @classmethod
        def tree_unflatten(cls, aux, leaves):
            return cls(*leaves)

    def plan_fn(*a):
        t = a[4].shape[0]
        return jnp.zeros((t, 64), jnp.bfloat16), _Plan(*([jnp.zeros((1,), jnp.int32)] * len(names)),
                                                       jnp.zeros((), jnp.bool_))

    monkeypatch.setattr(mb, "_c32_plan_fn", lambda *a: plan_fn)
    c = mkb_ws.WsCfg(**BASE)
    args, p, o = _body_args(c)
    mkb_ws.ws_body(c)(*args)
    assert "c4_plan" not in mocked
    plan, cos_sin, rest, kw = mocked["call"]
    assert isinstance(plan, _Plan) and "attn" not in kw and kw["ka_barrier_skip"] is True
    assert cos_sin.shape == (T, 64) and np.asarray(rest[7]).tolist() == [5]


# ------------------------------------------------------------------------------------------- operands / forward
@pytest.fixture
def served(monkeypatch):
    from vllm import forward_context

    from vllm_torchtpu.layers.adapter import mkb_layout
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    md = types.SimpleNamespace(seq_lens=torch.zeros(8), block_tables=torch.zeros(32), query_start_loc=torch.zeros(9),
                               request_distribution=torch.tensor([8, 0, 8], dtype=torch.int32))
    monkeypatch.setattr(forward_context, "get_forward_context",
                        lambda: types.SimpleNamespace(attn_metadata={"l4": md}))
    cache = lambda: types.SimpleNamespace(kv_cache=torch.zeros(1), prefix="l4")  # noqa: E731
    attn = types.SimpleNamespace(kv_cache=cache(), index_cache=cache(), scale_cache=cache())
    ly = types.SimpleNamespace(self_attn=attn, post_attention_layernorm=None,
                               block_sparse_moe=types.SimpleNamespace(
                                   experts=types.SimpleNamespace(routed_experts=None)))
    inner = types.SimpleNamespace(layers=[None] * 4 + [ly])
    monkeypatch.setattr(mkb_ws, "_norm_row", lambda m, b: ("k", 0))
    stacks = {k: torch.randn(60, 16) for k in ("oproj_w", "oproj_s", "ep_bias", "sh_gu_s", "sh_dn_s", "ep_gate",
                                               "sh_gu_w", "sh_dn_w", "ep_rx_moves", "qkv_w", "qkv_s", "ka_tw",
                                               "ka_ts")}
    monkeypatch.setattr(mkb_layout, "_STACKS", stacks)
    ep = tuple(torch.zeros(1) for _ in range(4))
    monkeypatch.setattr(mkb_layout, "ep_operands", lambda r: ep)
    monkeypatch.setattr(norm_hoist, "_STACKS", {"k": torch.randn(120, 16)})
    plan = types.SimpleNamespace(ws_cfg={"first": 4, "moe": "ep", "aux": (), "ka_programs": (16, 32),
                                         "c4_programs": (16,)})
    step = {"p": {nm: torch.zeros(1) for nm in mb.C32_PLAN_OUT}}
    mkb_ws._R3.clear()
    yield types.SimpleNamespace(inner=inner, plan=plan, step=step, md=md, stacks=stacks, norm=norm_hoist._STACKS)
    mkb_ws._R3.clear()


@pytest.mark.parametrize("r3", [False, True], ids=["r3off", "r3on"])
def test_operands_c4(served, monkeypatch, r3):
    """A c4 program's operands: the old list + the request distribution last; R3_STACKS substitutes the same small
    stacks either way."""
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_WS_R3_STACKS", "1" if r3 else "0")
    S = served.stacks
    if r3:
        mkb_ws.r3_build([S["oproj_s"], served.norm["k"], S["ep_bias"], S["sh_gu_s"], S["sh_dn_s"], S["qkv_s"]])
    q, r = torch.zeros(16, 4), torch.zeros(16, 4)
    off = mkb_ws.operands(served.inner, served.plan, served.step, q, r, ka=True)
    on = mkb_ws.operands(served.inner, served.plan, served.step, q, r, ka=True, c4=True)
    assert len(off) == len(mb.C32_PLAN_OUT + mkb_ws.ws_args("ep", True))
    assert len(on) == len(mb.C32_PLAN_OUT + mkb_ws.ws_args("ep", True, True))
    assert all(a is b for a, b in zip(on[:-1], off)) and on[-1] is served.md.request_distribution
    names = mb.C32_PLAN_OUT + mkb_ws.ws_args("ep", True, True)
    o_s = on[names.index("o_s")]
    assert (o_s.shape == (60, 1, 16) and o_s.dtype == torch.float32) if r3 else o_s is S["oproj_s"]


def test_forward_routes_c4(served, monkeypatch):
    """forward: the T16 step (a c4 program) passes c4=True, the T32 step c4=False."""
    seen = []
    monkeypatch.setattr(mb, "_front", lambda ly, h, r, t: (h, r))
    monkeypatch.setattr(mb, "ws_windows", lambda: ((12, 20), (28, 36)))
    monkeypatch.setattr(mb, "ws_buckets", lambda: (16, 32))
    monkeypatch.setattr(mb, "ws_pad_map", lambda: {})

    def fake_operands(inner, plan, step, q, r, ka=False, c4=False):
        seen.append((q.shape[0], ka, c4))
        return []

    monkeypatch.setattr(mkb_ws, "operands", fake_operands)
    op = lambda *a: (None, torch.zeros(1), None)  # noqa: E731
    served.plan.ws_ops = {16: op, 32: op}
    served.inner.norm = lambda x: x
    for t in (16, 32):
        mkb_ws.forward(served.inner, served.plan, served.step, torch.zeros(t, 4), torch.zeros(t, 4), [])
    assert seen == [(16, True, True), (32, True, False)]


# ------------------------------------------------------------------------- B1: the real C4Plan under the served env
def _meta(t, pps=256, max_seqs=4, seed=0):
    """A served-like decode step (tools/cases.step_meta's construction: R = T / 8 requests, DCP 2, 128-token pages)."""
    rng = np.random.default_rng(seed + 1000 * t)
    reqs = t // 8
    seq = rng.integers(200, 901, reqs) + 8
    logical = -(-seq // (2 * 128))
    max_seqs = max(max_seqs, reqs)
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
    cu[:reqs + 1] = np.arange(reqs + 1) * 8
    return [jnp.asarray(x) for x in (sl, tables.reshape(-1), cu, np.array([0, 0, reqs], np.int32))], pages


@pytest.mark.parametrize("t", [16, 32])
def test_c4_plan_needs_the_scope(served_env, t):
    """B1 end to end: under the served c32 env (fused ip, no pk) the C4Plan the c4 program builds is refused; inside
    the c4 program's trace scope it builds (pages256 groups, the cs from_scores statics), from the stacked caches'
    layer 0 and DCP rank vrank % dcp, as ws_body calls it; the env is the served one again after."""
    import jax

    from vllm_torchtpu.kernels.experimental.mkb import ws_period
    (sl, bt, cu, dist), pages = _meta(t)
    kv = jax.ShapeDtypeStruct((60, pages, 16, 4, 256), jnp.uint8)
    idx = jax.ShapeDtypeStruct((60, pages, 17, 4, 128), jnp.uint8)
    vrank = jnp.asarray([5], jnp.int32)

    def build(kv, idx):
        return ws_period.c4_plan(sl, bt, cu, dist, vrank % 2, kv[0], idx[0], t=t, dcp=2, topk=16, decode_rows=8,
                                 from_scores=dict(FROM))

    with pytest.raises(NotImplementedError):
        jax.eval_shape(build, kv, idx)
    out = {}

    def traced():
        out["plan"] = build(jnp.zeros(kv.shape, kv.dtype), jnp.zeros(idx.shape, idx.dtype))

    mb._scoped(traced, mkb_ws.c4_trace_env())()
    p = out["plan"]
    assert isinstance(p, ws_period.C4Plan) and p.num_tokens == t and p.pages_per_step == 256
    assert p.from_scores == FROM and np.asarray(p.dcp_rank).tolist() == [1]
    assert p.col.shape == (t,) and p.words.shape == (t, 3) and p.attn_pos.shape == (1, 128)
    with pytest.raises(NotImplementedError):
        jax.eval_shape(build, kv, idx)
