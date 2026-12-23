# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND=c32split (models/minimax_m3/mkb_backbone.py, mode attn) on CPU: the padded
c32 step prologue op body and the c32 split layer op body trace at the c32 per-rank shapes (8 ranks, DCP 2, 4
lanes, fp4 caches) at the c32 MKB decode buckets T16..T224 under the c32 served env; arming refuses with a reason
outside its contract; applies() takes MIN_TOKENS..MAX_TOKENS = 0..224.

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

N = 8
S, PPS, NB, H = 32, 4096, 508, 6144
F32, BF16, I32, U8, E4M3 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.uint8, jnp.float8_e4m3fn
STATICS = dict(lanes=4, dcp=2, topk=16, decode_rows=8, q_heads=8)
_MESH = []


@pytest.fixture(autouse=True)
def _c32(monkeypatch):
    from jax.experimental.pallas import tpu as pltpu

    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1))
    for k, v in c32_attn.C32_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV", raising=False)
    monkeypatch.setattr(mb, "MAX_TOKENS", 224)
    monkeypatch.setattr(mb, "MIN_TOKENS", 0)
    cc = getattr(mb.envs.__getattr__, "cache_clear", None)
    if cc is not None:
        cc()
    yield
    if cc is not None:
        cc()


def _mesh():
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    if not _MESH:
        _MESH.append(jax.make_mesh((N,), ("x",)))
    return _MESH[0]


def _sds(shape, dt):
    return jax.ShapeDtypeStruct((shape[0] * N, *shape[1:]), dt, sharding=jax.sharding.NamedSharding(_mesh(), P("x")))


def _meta(t):
    return dict(seq_lens=((S,), I32), block_tables=((S * PPS,), I32), query_start_loc=((S + 1,), I32),
                request_distribution=((3,), I32), positions=((t,), I32), dcp_rank=((1,), I32), dcp_lane=((1,), I32),
                cos_sin_cache=((8192, 64), BF16), hadamard=((128, 128), BF16), kv0=((NB, 16, 4, 256), U8),
                idx0=((NB, 17, 4, 128), U8), sc0=((NB, 8, 128), F32))


PER = dict(qk_tab=((11, 128), F32), kv=((NB, 16, 4, 256), U8), idx=((NB, 17, 4, 128), U8), sc=((NB, 8, 128), F32),
           o_w=((1024, H), E4M3), o_s=((H,), BF16))


def _local(fn, nin, out_specs):
    return jax.jit(jax.shard_map(fn, mesh=_mesh(), in_specs=tuple(P("x") for _ in range(nin)), out_specs=out_specs,
                                 check_vma=False))


def _prologue(t):
    meta = _meta(t)
    ins = [_sds(*meta[nm]) for nm in mb.C32_META_IN]
    pro = mb.c32_prologue_padded(mb._c32_prologue_fn(**STATICS))
    outs = jax.eval_shape(_local(pro, len(ins), tuple(P("x") for _ in mb.C32_PLAN_OUT)), *ins)
    return ins, dict(zip(mb.C32_PLAN_OUT, outs))


def _cfg(row0=6):
    return mb.C32Cfg(axis="x", n=N, dcp=2, hq=8, d=128, topk=16, decode_rows=8, eps=1e-6, row0=row0)


@pytest.mark.parametrize("t", [8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224])
def test_c32_prologue_and_layer_body_trace(t):
    ins, p = _prologue(t)
    _, p_max = _prologue(mb.MAX_TOKENS)
    # static from MAX_TOKENS: the padded outputs do not depend on this step's T
    assert {k: (v.shape, v.dtype) for k, v in p.items()} == {k: (v.shape, v.dtype) for k, v in p_max.items()}
    assert p["cos_sin"].shape == (mb.MAX_TOKENS * N, 64)
    assert p["small_ok"].shape == (N,) and p["small_ok"].dtype == I32
    fixed = dict(p, qkv=_sds((t, 1536), BF16), sl=ins[0], bt=ins[1], cu=ins[2], dist=ins[3])
    args = [fixed[nm] for nm in mb.C32_LAYER_ARGS[:-len(mb.C32_PER)]] + [_sds(*PER[nm]) for nm in mb.C32_PER]
    assert len(args) == len(mb.C32_LAYER_ARGS) <= 64
    xa = jax.eval_shape(_local(mb.c32_layer_body(_cfg()), len(args), P("x")), *args)
    assert xa.shape == (t * N, H) and xa.dtype == BF16


def test_c32_prologue_leaves_match_plan_out():
    """C32_PLAN_OUT names the C32Plan data leaves in tree order (cos_sin first, small_ok last)."""
    import dataclasses

    from vllm_torchtpu.kernels.experimental.mkb import c32_prologue

    data = [f.name for f in dataclasses.fields(c32_prologue.C32Plan) if not f.metadata.get("static")]
    assert data[-1] == "small_ok"
    sizes = dict(runs=5, fsp=3)
    assert sum(sizes.get(nm, 1) for nm in data) == len(mb.C32_PLAN_OUT) - 1
    assert mb.C32_PLAN_OUT[-1] == "small_ok"


def _attn(**kw):
    a = types.SimpleNamespace(
        dcp_size=2, scale_cache=object(), index_shards=1, dcp_lane=torch.zeros(1, dtype=torch.int32), msa_op=None,
        msa_config=(128 ** -0.5, 16, 0, 1), head_dim=128, num_heads=8, decode_rows=8, scale_row0=0,
        o_proj=types.SimpleNamespace(weight=torch.zeros((1024, 16), dtype=torch.float8_e4m3fn)))
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    setattr(a, norm_hoist.QK_TABLE, torch.zeros(1))
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_c32_site_refusals():
    assert mb._c32_site_refusal(_attn(), N) is None
    assert "dcp_lane" in mb._c32_site_refusal(_attn(dcp_lane=None), N)
    assert "DCP 2" in mb._c32_site_refusal(_attn(dcp_size=4), N)
    assert "DCP 2" in mb._c32_site_refusal(_attn(scale_cache=None), N)  # not int4
    assert "o_proj" in mb._c32_site_refusal(_attn(o_proj=types.SimpleNamespace(
        weight=torch.zeros((8, 1024, 16), dtype=torch.float8_e4m3fn))), N)
    assert "decode rows" in mb._c32_site_refusal(_attn(decode_rows=40), N)
    assert "msa_config" in mb._c32_site_refusal(_attn(msa_config=(128 ** -0.5, 16, 1, 1)), N)


def test_c32_site_refuses_unmirrored_oproj(monkeypatch):
    """The layer mirrors the served o_proj form per bucket (oproj_stage.served_oproj_form): a bucket in the window
    whose served o_proj is not mirrored (W8A8 here) refuses the site; outside the window it does not matter."""
    monkeypatch.setattr(mb, "MIN_TOKENS", 16)
    monkeypatch.setattr(mb, "MAX_TOKENS", 224)
    monkeypatch.setenv("TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS", "96")
    assert mb._c32_site_refusal(_attn(), N) is None
    monkeypatch.setenv("TPU_MINIMAX_M3_FP8_W8A8_MIN_ROWS", "200")
    monkeypatch.setenv("TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS", "256")
    assert "W8A8" in mb._c32_site_refusal(_attn(), N)
    monkeypatch.setattr(mb, "MAX_TOKENS", 192)
    assert mb._c32_site_refusal(_attn(), N) is None


def test_c32_step_refusals(monkeypatch):
    from vllm_torchtpu.layers.adapter import mkb_layout

    monkeypatch.setattr(mkb_layout, "has", lambda g: False)
    assert mb._c32_step_refusals(N) == []
    for lo in (16, 32, 48):  # no floor: the T <= 32 scale bug is fixed (HBM-pinned write-through caches)
        monkeypatch.setattr(mb, "MIN_TOKENS", lo)
        assert mb._c32_step_refusals(N) == []
    monkeypatch.setattr(mb, "MIN_TOKENS", 300)
    assert any("empty window" in r for r in mb._c32_step_refusals(N))
    monkeypatch.setattr(mb, "MIN_TOKENS", 0)
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "96")
    assert any("index split" in r for r in mb._c32_step_refusals(N))
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "0")
    assert any("index split" in r for r in mb._c32_step_refusals(N))
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "224")
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS", "64")
    assert any("index split" in r for r in mb._c32_step_refusals(N))
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS", "1")
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV", "TPU_MINIMAX_M3_INDEX_FOLD_OPT=")
    assert any("TRACE_ENV" in r for r in mb._c32_step_refusals(N))
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV")
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT", "pair+rows+mt+rls+one+pv1+g32")
    assert any("OPT ip" in r for r in mb._c32_step_refusals(N))


def test_c32_arm_raises_with_reasons(monkeypatch):
    from vllm_torchtpu.layers.adapter import mkb_layout

    monkeypatch.setattr(mkb_layout, "has", lambda g: False)
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND", "c32split")
    layers = [types.SimpleNamespace(self_attn=_attn(dcp_lane=None if i == 1 else torch.zeros(1))) for i in range(3)]
    armed = types.SimpleNamespace(mesh=types.SimpleNamespace(axis_names=("x",)))
    with pytest.raises(RuntimeError, match="c32split: layers not armable: .*dcp_lane"):
        mb._arm_attn(types.SimpleNamespace(), layers, armed, N, 0.0)
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV", "TPU_MINIMAX_M3_INDEX_FOLD_OPT=")
    with pytest.raises(RuntimeError, match="TRACE_ENV"):
        mb._arm_attn(types.SimpleNamespace(), layers, armed, N, 0.0)
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV")
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND", "c99")
    with pytest.raises(ValueError, match="ATTN_KIND"):
        mb._arm_attn(types.SimpleNamespace(), layers, armed, N, 0.0)


def test_applies_window_0_224(monkeypatch):
    from vllm import forward_context

    from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

    attn = types.SimpleNamespace(kv_cache=types.SimpleNamespace(prefix="l0", kv_cache=torch.ones(1)), decode_rows=8)
    plan = types.SimpleNamespace(mode="attn", attn_kind="c32split",
                                 sites=[types.SimpleNamespace(layer=types.SimpleNamespace(self_attn=attn))])
    model = types.SimpleNamespace()
    model.__dict__[mb.PLAN_ATTR] = plan
    md = {"l0": types.SimpleNamespace(seq_lens=torch.zeros(32))}
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: types.SimpleNamespace(attn_metadata=md))
    monkeypatch.setattr(msa_indexer, "is_prefill_step", lambda t, s, r: False)
    assert [t for t in (16, 32, 40, 48, 64, 128, 224, 240, 256) if mb.applies(model, t)] == [16, 32, 40, 48, 64, 128, 224]


@pytest.mark.parametrize("pps,ok", [(256, False), (512, True), (1024, True), (4096, True)])
def test_c32_prologue_fake_block_table_geometry(pps, ok):
    """The prologue op's fake at the per-rank step shapes of --max-model-len = pps * 128 * DCP 2: the mkb_ab
    harness default 65536 (256 pages per rank, 64 per split part < the indexer's 128-page groups) has no table-runs
    decode tiles, so c32split cannot run there; the fake names the geometry (RuntimeError) instead of the indexer's
    NotImplementedError. The served 1048576 (4096) and >= 131072 trace."""
    meta = dict(_meta(mb.MAX_TOKENS), block_tables=((S * pps,), I32), cos_sin_cache=((pps * 256, 64), BF16))
    shapes = [jax.ShapeDtypeStruct(*meta[nm]) for nm in mb.C32_META_IN]
    raw = mb._c32_prologue_fn(**STATICS)
    if ok:
        res = mb.c32_prologue_shapes(raw, shapes, "c32split")
        assert len(res) == len(mb.C32_PLAN_OUT)
    else:
        with pytest.raises(RuntimeError, match="max-model-len"):
            mb.c32_prologue_shapes(raw, shapes, "c32split")


@pytest.mark.parametrize("t", [16, 64])
def test_c32_entry_barrier_one_round(monkeypatch, t):
    """TPU_MINIMAX_M3_MK_C32_ENTRY_BARRIER: the split layer call signals its 4 lane-group ranks and its DCP partner
    once (5 signals, one wait) instead of a round per exchanging stage (gather 4 + all-to-all 4 + fused 1 = 9
    signals, 3 waits); the copies are the same. Off is the negative control."""
    import re

    def counts():
        ins, p = _prologue(t)
        fixed = dict(p, qkv=_sds((t, 1536), BF16), sl=ins[0], bt=ins[1], cu=ins[2], dist=ins[3])
        args = [fixed[nm] for nm in mb.C32_LAYER_ARGS[:-len(mb.C32_PER)]] + [_sds(*PER[nm]) for nm in mb.C32_PER]
        txt = str(jax.make_jaxpr(_local(mb.c32_layer_body(_cfg()), len(args), P("x")))(*args))
        return (len(re.findall(r"semaphore_signal", txt)), len(re.findall(r"semaphore_wait", txt)),
                len(re.findall(r"dma_start", txt)))

    monkeypatch.setattr(mb.envs, "TPU_MINIMAX_M3_MK_C32_ENTRY_BARRIER", False, raising=False)
    off = counts()
    monkeypatch.setattr(mb.envs, "TPU_MINIMAX_M3_MK_C32_ENTRY_BARRIER", True, raising=False)
    on = counts()
    # One split layer call; at T64 the size-class cond also traces the large-class fallback (its own stages and
    # rounds, 9 more signals, unchanged by the flag).
    assert off[0] in (9, 18), off
    assert off[0] - on[0] == 4, (off, on)  # 9 -> 5 in the split call
    assert off[1] - on[1] == 2, (off, on)  # 3 waits -> 1
    assert on[2] == off[2], (off, on)  # same copies (remote and local)
