# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND=c32ns (models/minimax_m3/mkb_backbone.py, mode attn) on CPU: the padded
c32 non-split step prologue op body and the c32ns layer op body (lax.cond(small_ok, c32_ns_layer, served
non-split fallback)) trace at the c32 per-rank shapes (8 ranks, DCP 2, fp4 caches) at T16..T224 under the c32
served env with the index split off; arming refuses with a reason outside its contract; applies() honours
TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS; env_refusals covers the c32ns items.

Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import types

import pytest

jax = pytest.importorskip("jax")

# c32_attn first: it applies the c32 served env (C32_ENV) before the kernels read it.
from vllm_torchtpu.kernels.experimental.mkb import c32_attn  # noqa: E402,I001
import jax.numpy as jnp  # noqa: E402
import torch  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb  # noqa: E402
from tests.models.minimax_m3 import test_mkb_c32split as CS  # noqa: E402

N = CS.N
H = CS.H
F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
STATICS = dict(dcp=2, topk=16, decode_rows=8, q_heads=8)


@pytest.fixture(autouse=True)
def _c32ns(monkeypatch):
    from jax.experimental.pallas import tpu as pltpu

    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1))
    for k, v in c32_attn.C32_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "0")
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND", "c32ns")
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV", raising=False)
    monkeypatch.setattr(mb, "MAX_TOKENS", 224)
    monkeypatch.setattr(mb, "MIN_TOKENS", 0)
    monkeypatch.setattr(mb, "SKIP_TOKENS", frozenset())
    cc = getattr(mb.envs.__getattr__, "cache_clear", None)
    if cc is not None:
        cc()
    yield
    if cc is not None:
        cc()


def _prologue(t):
    meta = CS._meta(t)
    ins = [CS._sds(*meta[nm]) for nm in mb.NS_META_IN]
    pro = mb.ns_prologue_padded(mb._ns_prologue_fn(**STATICS))
    outs = jax.eval_shape(CS._local(pro, len(ins), tuple(P("x") for _ in mb.NS_PLAN_OUT)), *ins)
    return ins, dict(zip(mb.NS_PLAN_OUT, outs))


@pytest.mark.parametrize("t", [16, 32, 48, 64, 96, 128, 160, 192, 224])
def test_c32ns_prologue_and_layer_body_trace(t):
    ins, p = _prologue(t)
    _, p_max = _prologue(mb.MAX_TOKENS)
    assert {k: (v.shape, v.dtype) for k, v in p.items()} == {k: (v.shape, v.dtype) for k, v in p_max.items()}
    assert p["cos_sin"].shape == (mb.MAX_TOKENS * N, 64)
    assert p["small_ok"].shape == (N,) and p["small_ok"].dtype == I32
    args = _layer_args(t, ins, p)
    assert len(args) == len(mb.NS_LAYER_ARGS) <= 64
    xa = jax.eval_shape(CS._local(mb.ns_layer_body(CS._cfg()), len(args), P("x")), *args)
    assert xa.shape == (t * N, H) and xa.dtype == BF16


def _layer_args(t, ins, p):
    fixed = dict(p, qkv=CS._sds((t, 1536), BF16), sl=ins[0], bt=ins[1], cu=ins[2], dist=ins[3],
                 tp_rank=CS._sds((1, 1), I32))
    return [fixed[nm] for nm in mb.NS_LAYER_ARGS[:-len(mb.C32_PER)]] + [CS._sds(*CS.PER[nm]) for nm in mb.C32_PER]


@pytest.mark.parametrize("t", [32, 160])
def test_c32ns_op_bodies_have_no_partition_id(t):
    """No lax.axis_index outside a Pallas kernel in the c32ns prologue / layer op bodies (an HLO partition-id: the
    served GSPMD graph cannot partition it; the c32split boot failure). The rank is the tp_rank operand."""
    from tests.models.minimax_m3.test_mkb_no_partition_id import _axis_index_outside_kernels

    mesh = CS._mesh()
    meta = CS._meta(t)
    ins = [CS._sds(*meta[nm]) for nm in mb.NS_META_IN]
    pro = jax.shard_map(mb.ns_prologue_padded(mb._ns_prologue_fn(**STATICS)), mesh=mesh,
                        in_specs=tuple(P("x") for _ in ins), out_specs=tuple(P("x") for _ in mb.NS_PLAN_OUT),
                        check_vma=False)
    assert not _axis_index_outside_kernels(jax.make_jaxpr(pro)(*ins))
    _, p = _prologue(t)
    args = _layer_args(t, ins, p)
    body = jax.shard_map(mb.ns_layer_body(CS._cfg()), mesh=mesh, in_specs=tuple(P("x") for _ in args),
                         out_specs=P("x"), check_vma=False)
    bad = _axis_index_outside_kernels(jax.make_jaxpr(body)(*args))
    assert not bad, bad


def test_c32ns_prologue_leaves_match_plan_out():
    """NS_PLAN_OUT names the NsPlan data leaves in tree order (cos_sin first, small_ok last)."""
    import dataclasses

    from vllm_torchtpu.kernels.experimental.mkb import c32_ns

    data = [f.name for f in dataclasses.fields(c32_ns.NsPlan) if not f.metadata.get("static")]
    assert data[-1] == "small_ok"
    sizes = dict(runs=5, fsp=3)
    assert sum(sizes.get(nm, 1) for nm in data) == len(mb.NS_PLAN_OUT) - 1
    assert mb.NS_PLAN_OUT[-1] == "small_ok"
    assert mb.NS_META_IN == tuple(nm for nm in mb.C32_META_IN if nm != "dcp_lane")


def test_c32ns_site_refusals():
    a = CS._attn
    assert mb._c32_site_refusal(a(), N, "c32ns") is None
    assert mb._c32_site_refusal(a(dcp_lane=None), N, "c32ns") is None  # no lane: the split is off
    assert "dcp_lane" in mb._c32_site_refusal(a(dcp_lane=None), N, "c32split")
    assert "DCP 2" in mb._c32_site_refusal(a(dcp_size=4), N, "c32ns")
    assert "DCP 2" in mb._c32_site_refusal(a(scale_cache=None), N, "c32ns")  # not int4
    assert "sharded index" in mb._c32_site_refusal(a(index_shards=2), N, "c32ns")
    assert "index reuse" in mb._c32_site_refusal(a(msa_op=types.SimpleNamespace(index_reuse=True)), N, "c32ns")
    assert "msa_config" in mb._c32_site_refusal(a(msa_config=(128 ** -0.5, 16, 1, 1)), N, "c32ns")
    assert "o_proj" in mb._c32_site_refusal(a(o_proj=types.SimpleNamespace(
        weight=torch.zeros((8, 1024, 16), dtype=torch.float8_e4m3fn))), N, "c32ns")
    assert mb._c32_site_refusal(a(decode_rows=40), N, "c32ns") is None  # one index head: up to 128 rows
    assert "decode rows" in mb._c32_site_refusal(a(decode_rows=136), N, "c32ns")


def test_c32ns_step_refusals(monkeypatch):
    from vllm_torchtpu.layers.adapter import mkb_layout

    monkeypatch.setattr(mkb_layout, "has", lambda g: False)
    assert mb._c32_step_refusals(N, "c32ns") == []
    # the split window must not reach the MKB window
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "224")
    assert any("index split" in r for r in mb._c32_step_refusals(N, "c32ns"))
    assert mb._c32_step_refusals(N, "c32split") == []
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "32")
    assert any("index split" in r for r in mb._c32_step_refusals(N, "c32ns"))
    monkeypatch.setattr(mb, "MIN_TOKENS", 48)  # split 1..32, MKB 48..224: disjoint
    assert mb._c32_step_refusals(N, "c32ns") == []
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS", "256")
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "512")
    monkeypatch.setattr(mb, "MIN_TOKENS", 0)
    assert mb._c32_step_refusals(N, "c32ns") == []
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "0")
    # the served route must be the fused call at every T of the window
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS", "128")
    assert any("attend_and_merge" in r and "160" in r for r in mb._c32_step_refusals(N, "c32ns"))
    monkeypatch.setattr(mb, "MAX_TOKENS", 128)
    assert mb._c32_step_refusals(N, "c32ns") == []
    monkeypatch.setattr(mb, "MAX_TOKENS", 224)
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS", "256")
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV", "TPU_MINIMAX_M3_INDEX_FOLD_OPT=")
    assert any("TRACE_ENV" in r for r in mb._c32_step_refusals(N, "c32ns"))
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV")
    monkeypatch.setattr(mkb_layout, "has", lambda g: g == "oproj_w")
    assert any("XLA stacks" in r for r in mb._c32_step_refusals(N, "c32ns"))


def test_c32ns_arm_raises_with_reasons(monkeypatch):
    from vllm_torchtpu.layers.adapter import mkb_layout

    monkeypatch.setattr(mkb_layout, "has", lambda g: False)
    layers = [types.SimpleNamespace(self_attn=CS._attn(dcp_size=4 if i == 1 else 2)) for i in range(3)]
    armed = types.SimpleNamespace(mesh=types.SimpleNamespace(axis_names=("x",)))
    with pytest.raises(RuntimeError, match="c32ns: layers not armable: .*DCP 2"):
        mb._arm_attn(types.SimpleNamespace(), layers, armed, N, 0.0)
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "224")
    with pytest.raises(RuntimeError, match="c32ns: .*index split"):
        mb._arm_attn(types.SimpleNamespace(), layers, armed, N, 0.0)
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "0")
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV", "TPU_MINIMAX_M3_INDEX_FOLD_OPT=")
    with pytest.raises(RuntimeError, match="c32ns: .*TRACE_ENV"):
        mb._arm_attn(types.SimpleNamespace(), layers, armed, N, 0.0)


def _model(kind="c32ns"):
    attn = types.SimpleNamespace(kv_cache=types.SimpleNamespace(prefix="l0", kv_cache=torch.ones(1)), decode_rows=8)
    plan = types.SimpleNamespace(mode="attn", attn_kind=kind,
                                 sites=[types.SimpleNamespace(layer=types.SimpleNamespace(self_attn=attn))])
    model = types.SimpleNamespace()
    model.__dict__[mb.PLAN_ATTR] = plan
    return model


def test_applies_skip_tokens(monkeypatch):
    from vllm import forward_context

    from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

    md = {"l0": types.SimpleNamespace(seq_lens=torch.zeros(32))}
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: types.SimpleNamespace(attn_metadata=md))
    monkeypatch.setattr(msa_indexer, "is_prefill_step", lambda t, s, r: False)
    ts = (16, 32, 48, 64, 96, 128, 224, 256)
    model = _model()
    assert [t for t in ts if mb.applies(model, t)] == [16, 32, 48, 64, 96, 128, 224]
    monkeypatch.setattr(mb, "SKIP_TOKENS", mb.skip_tokens("48"))
    assert [t for t in ts if mb.applies(model, t)] == [16, 32, 64, 96, 128, 224]
    monkeypatch.setattr(mb, "SKIP_TOKENS", mb.skip_tokens("48, 96,"))
    assert [t for t in ts if mb.applies(model, t)] == [16, 32, 64, 128, 224]
    assert [t for t in ts if mb.applies(_model("c32split"), t)] == [16, 32, 64, 128, 224]  # any kind


def test_skip_tokens_parse(monkeypatch):
    assert mb.skip_tokens("") == frozenset()
    assert mb.skip_tokens("48") == {48}
    assert mb.skip_tokens("48,96;160") == {48, 96, 160}
    with pytest.raises(ValueError, match="SKIP_TOKENS"):
        mb.skip_tokens("t48")
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS", "48")
    cc = getattr(mb.envs.__getattr__, "cache_clear", None)
    if cc is not None:
        cc()
    assert mb.skip_tokens() == {48}


_DESC = ("EXTRA_VLLM_ARGS=--decode-context-parallel-size=2 EXTRA_SERVER_ENV=TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES=589824,"
         "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST=1,TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS=1,"
         "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS=224,TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS=256 "
         "KV_CACHE_DTYPE=int4_per_token_head\n")
_MK = ("TPU_MINIMAX_M3_MK_BACKBONE=1", "TPU_MINIMAX_M3_MK_BACKBONE_MODE=attn",
       "TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND=c32ns", "TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS=224",
       "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS=0")


def test_env_gate_c32ns():
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate

    assert env_gate.check(_DESC, _MK) == []
    assert env_gate.check(_DESC, _MK + ("TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS=48",)) == []
    bad = env_gate.check(_DESC, _MK[:-1])  # the dash env's split window 1..224 left on
    assert any("c32ns needs the served index split" in b for b in bad), bad
    bad = env_gate.check(_DESC, _MK[:-1] + ("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS=32",
                                            "TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS=48"))
    assert bad == [], bad  # split 1..32 below the MKB window 48..224
    bad = env_gate.check(_DESC.replace("FUSED_DECODE_MAX_TOKENS=256", "FUSED_DECODE_MAX_TOKENS=128"), _MK)
    assert any("fused DCP call" in b for b in bad), bad
    bad = env_gate.check(_DESC, _MK + ("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV=X=1",))
    assert any("TRACE_ENV" in b for b in bad), bad
    bad = env_gate.check(_DESC, _MK + ("TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS=t48",))
    assert any("SKIP_TOKENS" in b for b in bad), bad
    bad = env_gate.check(_DESC.replace("KV_CACHE_DTYPE=int4_per_token_head", ""), _MK)
    assert any("int4_per_token_head" in b for b in bad), bad
    bad = env_gate.check(_DESC.replace("--decode-context-parallel-size=2", ""), _MK)
    assert any("decode-context-parallel-size" in b for b in bad), bad
    # c32split keeps its own check
    split = _MK[:2] + ("TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND=c32split", _MK[3])
    assert env_gate.check(_DESC, split) == []
    assert any("split window" in b for b in env_gate.check(_DESC, split + _MK[-1:]))
