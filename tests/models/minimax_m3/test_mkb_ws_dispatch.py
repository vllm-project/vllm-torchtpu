# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws, runner / dispatch side: which decode steps run the whole-step program
(ws_step: bound comparisons on the WS buckets' open windows, so each WS bucket is a trace of its own under a
dynamic token dim), the arm-time checks against the runner's buckets (arm_ws), the warmup check (no WS bucket
left to a first-request compile), the env gate items, and the tally / large-class bound in ws mode."""

import types

import pytest
import torch

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

# The c32 dash buckets up to 224 (default ladder + TPU_TOKEN_BUCKET_EXTRA 48,96,160,192,224).
PADDINGS = (8, 16, 24, 32, 40, 48, 56, 64, 96, 128, 160, 192, 224, 256, 512)
WS = (32, 64, 96)


def _plan(mode="ws", ws_ops=None):
    attn = types.SimpleNamespace(kv_cache=types.SimpleNamespace(prefix="l0", kv_cache=torch.ones(1)), decode_rows=8)
    return types.SimpleNamespace(mode=mode, attn_kind="c32split", first=mb.WS_FIRST,
                                 ws_ops={t: object() for t in WS} if ws_ops is None else ws_ops, ops={},
                                 sites=[types.SimpleNamespace(layer=types.SimpleNamespace(self_attn=attn))])


@pytest.fixture
def model(monkeypatch):
    """A holder of a ws plan; the dash c32 window (MAX_TOKENS 112, SKIP 48), 32 decode requests."""
    from vllm import forward_context

    from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

    m = types.SimpleNamespace()
    m.__dict__[mb.PLAN_ATTR] = _plan()
    ctx = types.SimpleNamespace(attn_metadata={"l0": types.SimpleNamespace(seq_lens=torch.zeros(32))})
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(msa_indexer, "is_prefill_step", lambda t, s, r: t > s * r)
    monkeypatch.setattr(mb, "MAX_TOKENS", 112)
    monkeypatch.setattr(mb, "MIN_TOKENS", 0)
    monkeypatch.setattr(mb, "SKIP_TOKENS", frozenset({48}))
    monkeypatch.setattr(mb.envs, "TPU_MINIMAX_M3_MK_WS_BUCKETS", "32,64,96", raising=False)
    monkeypatch.setitem(mb.PADDINGS, "p", PADDINGS)
    mb._WS_WARM.clear()
    return m


def test_ws_windows(model):
    assert mb.ws_windows() == ((28, 36), (60, 80), (80, 112))
    assert mb.ws_windows((32,), (16, 32, 64)) == ((24, 48),)
    assert mb.ws_windows((32,), ()) == ((28, 36),)
    # skip_windows unchanged by the shared helper
    assert mb.skip_windows({48}, PADDINGS) == ((40, 56),)


def test_ws_step_concrete(model):
    plan = mb.plan_of(model)
    assert [t for t in PADDINGS if mb.applies(model, t)] == [8, 16, 24, 32, 40, 56, 64, 96]
    assert [t for t in PADDINGS if mb.ws_applies(model, t)] == [32, 64, 96]
    # the other MKB-window buckets keep the c32 attention path (applies, not ws_step)
    assert [t for t in PADDINGS if mb.applies(model, t) and not mb.ws_step(plan, t)] == [8, 16, 24, 40, 56]
    assert not mb.ws_step(_plan(mode="attn"), 32)


def test_ws_needs_decode_step(model, monkeypatch):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

    monkeypatch.setattr(msa_indexer, "is_prefill_step", lambda t, s, r: True)
    assert not any(mb.ws_applies(model, t) for t in WS)


@pytest.mark.parametrize("hint", [8, 24, 32, 40, 48, 56, 64, 96, 128, 160])
def test_ws_dynamic_token_dim(model, hint):
    """Under vLLM's dynamic token dim the ws branch keeps T symbolic (no ConstraintViolation) and the trace at a
    WS bucket serves that bucket alone: each WS bucket is its own shape variant at warmup."""
    seen = {}
    plan = mb.plan_of(model)

    def backend(gm, example_inputs):
        seen["env"] = shape_variants.trace_shape_env(gm)
        return gm.forward

    def fwd(input_ids):
        t = input_ids.shape[0]
        if mb.applies(model, t):
            return input_ids * (5 if mb.ws_step(plan, t) else 2)
        return input_ids * 3

    def branch(t):
        return 5 if mb.ws_applies(model, t) else (2 if mb.applies(model, t) else 3)

    torch._dynamo.reset()
    x = torch.arange(hint, dtype=torch.int32)
    torch._dynamo.mark_dynamic(x, 0)
    out = torch.compile(fwd, backend=backend, fullgraph=True)(x)
    assert torch.equal(out, x * branch(hint))
    served = [b for b in PADDINGS if shape_variants.unsupported_reason(seen["env"], b) is None]
    assert served and all(branch(b) == branch(hint) for b in served), served
    if hint in WS:
        assert served == [hint]


def test_ws_refusals():
    kw = dict(min_tokens=0, max_tokens=112, skip=frozenset({48}))
    ops = {t: object() for t in WS}
    assert mb.ws_refusals(WS, PADDINGS, ops=ops, route_bound=32, **kw) == []
    bad = mb.ws_refusals((32, 72), PADDINGS, ops=ops, route_bound=32, **kw)
    assert any("72 is not a compile bucket" in b for b in bad) and any("72 has no" in b for b in bad), bad
    assert any("outside the MKB window" in b for b in mb.ws_refusals((48,), PADDINGS, route_bound=32, **kw))
    assert any("outside the MKB window" in b for b in mb.ws_refusals((128,), PADDINGS, route_bound=32, **kw))
    assert any("ROUTE_LARGE" in b for b in mb.ws_refusals(WS, PADDINGS, ops=ops, route_bound=None, **kw))
    assert any("empty" in b for b in mb.ws_refusals((), PADDINGS, route_bound=32, **kw))


def test_arm_ws(model):
    assert mb.arm_ws(model, PADDINGS, 32) == WS
    assert mb.arm_ws(types.SimpleNamespace(**{mb.PLAN_ATTR: _plan(mode="attn")}), PADDINGS, None) == ()
    with pytest.raises(RuntimeError, match="ROUTE_LARGE"):
        mb.arm_ws(model, PADDINGS, None)
    model.__dict__[mb.PLAN_ATTR] = _plan(ws_ops={32: object()})
    with pytest.raises(RuntimeError, match="64 has no whole-step program"):
        mb.arm_ws(model, PADDINGS, 32)


def test_warmup_check(model):
    for t in PADDINGS[:8]:  # the ladder up to 64: 96 never warmed
        mb.note_warmup(model, t)
    assert mb._WS_WARM == {32, 64}
    with pytest.raises(RuntimeError, match=r"WS buckets \[96\]"):
        mb.check_ws_warmed(model)
    mb.note_warmup(model, 96)
    mb.check_ws_warmed(model)
    mb.check_ws_warmed(types.SimpleNamespace(**{mb.PLAN_ATTR: _plan(mode="attn")}))  # not ws: no-op


def test_large_q_bound_ws():
    cfg = mb.C32Cfg(axis="x", n=8, dcp=2, hq=8, d=128, topk=16, decode_rows=8, eps=1e-6, row0=0)
    plan = types.SimpleNamespace(mode="ws", attn_kind="c32split", ops={("c32split", cfg): object()})
    assert mb.large_q_bound(plan) == 32


def test_tally_counts_ws(model, monkeypatch):
    monkeypatch.setitem(mb._TALLY, "ws", {})
    monkeypatch.setitem(mb._TALLY, "mkb", {})
    monkeypatch.setitem(mb._TALLY, "served", {})
    for t in (32, 40, 64, 128):
        mb.tally(model, t)
    assert mb._TALLY["ws"] == {32: 1, 64: 1}
    assert mb._TALLY["mkb"] == {32: 1, 40: 1, 64: 1}
    assert mb._TALLY["served"] == {128: 1}


# ------------------------------------------------------------------------------------------------- env gate
_C32 = ("EXTRA_VLLM_ARGS=--decode-context-parallel-size=2 EXTRA_SERVER_ENV=TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES=589824,"
        "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST=1,TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS=1,"
        "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS=224,TPU_SHAPE_VARIANTS_STRICT_KEY=1 "
        "KV_CACHE_DTYPE=int4_per_token_head\n")
_WS_MK = ("TPU_MINIMAX_M3_MK_BACKBONE=1", "TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws",
          "TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND=c32split", "TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS=112",
          "TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS=48", "TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE=1",
          "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK=1", "TPU_MOE_EXPERT_LAYOUT=dual")


def _check(env=_C32, extra=()):
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate

    return env_gate.check(env, _WS_MK + tuple(extra))


def test_env_gate_ws_ok():
    """ws needs no Kernel A MODE=full items (MEGA_MOE / qkvn); it takes the c32 attention checks."""
    assert _check() == []


@pytest.mark.parametrize("drop,needle", [
    ("TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK=1", "KV_STACK=1"),
    ("TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE=1", "ROUTE_LARGE=1"),
    ("TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND=c32split", "ATTN_KIND=c32split"),
])
def test_env_gate_ws_missing(drop, needle):
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate

    bad = env_gate.check(_C32, tuple(x for x in _WS_MK if x != drop))
    assert any(needle in b for b in bad), bad


@pytest.mark.parametrize("extra,needle", [
    (("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP=48,64",), "refuses TPU_MINIMAX_M3_MK_BACKBONE_C32_EP"),
    (("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_ONECALL=48",), "refuses TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_ONECALL"),
    (("TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS=ka",), "SEGMENTS=ka"),
    (("TPU_MINIMAX_M3_MK_WS_BUCKETS=32,48",), "48 must be"),
    (("TPU_MINIMAX_M3_MK_WS_BUCKETS=36",), "36 must be"),
    (("TPU_MINIMAX_M3_MK_WS_BUCKETS=128",), "128 must be"),
    (("TPU_MINIMAX_M3_MK_WS_BUCKETS=",), "empty"),
])
def test_env_gate_ws_refuses(extra, needle):
    bad = _check(extra=extra)
    assert any(needle in b for b in bad), bad


def test_env_gate_ws_strict_key_and_split_window():
    bad = _check(_C32.replace(",TPU_SHAPE_VARIANTS_STRICT_KEY=1", ""))
    assert any("STRICT_KEY" in b for b in bad), bad
    bad = _check(_C32.replace("SPLIT_MAX_TOKENS=224", "SPLIT_MAX_TOKENS=64"))
    assert any("split window" in b for b in bad), bad


# The c32 dash server's logged ladder ("Using token paddings", j-d7625762).
DASH = (16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 512, 1024, 2048, 4096, 8192)


@pytest.mark.parametrize("hint", DASH[:8])
def test_ws_dash_ladder(model, monkeypatch, hint):
    """On the dash ladder (SKIP 48, MAX 112) T16 keeps the c32 attention path, T32 / 64 / 96 each trace the
    whole-step branch alone, and no trace pins the token dim."""
    monkeypatch.setitem(mb.PADDINGS, "p", DASH)
    plan = mb.plan_of(model)
    assert [t for t in DASH if mb.ws_applies(model, t)] == [32, 64, 96]
    assert [t for t in DASH if mb.applies(model, t) and not mb.ws_step(plan, t)] == [16]
    assert mb.arm_ws(model, DASH, 32) == WS
    seen = {}

    def backend(gm, example_inputs):
        seen["env"] = shape_variants.trace_shape_env(gm)
        return gm.forward

    def fwd(input_ids):
        t = input_ids.shape[0]
        if mb.applies(model, t):
            return input_ids * (5 if mb.ws_step(plan, t) else 2)
        return input_ids * 3

    torch._dynamo.reset()
    x = torch.arange(hint, dtype=torch.int32)
    torch._dynamo.mark_dynamic(x, 0)
    torch.compile(fwd, backend=backend, fullgraph=True)(x)
    served = [b for b in DASH if shape_variants.unsupported_reason(seen["env"], b) is None]
    branch = [(mb.ws_applies(model, b), mb.applies(model, b)) for b in served]
    assert served and len(set(branch)) == 1, (served, branch)
    if hint in WS:
        assert served == [hint]


def test_env_gate_ws_expert_layout():
    """ws runs the EP tail (layout ep, the default) or the TP stream (dual); a TP-only layout is refused."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate

    base = tuple(x for x in _WS_MK if not x.startswith("TPU_MOE_EXPERT_LAYOUT="))
    assert env_gate.check(_C32, base) == []
    assert env_gate.check(_C32, base + ("TPU_MOE_EXPERT_LAYOUT=dual",)) == []
    assert any("EXPERT_LAYOUT" in b for b in env_gate.check(_C32, base + ("TPU_MOE_EXPERT_LAYOUT=tp",)))


_WS_NATIVE8 = tuple(x for x in _WS_MK if "MAX_TOKENS" not in x and "SKIP_TOKENS" not in x) + (
    "TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS=32", "TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS=8",
    "TPU_MINIMAX_M3_MK_WS_BUCKETS=8+16+24+32")


def test_env_gate_ws_native_t8_t24():
    """Native T8 / T24 whole-step programs (c32_prologue's 16-row padded write): buckets 8+16+24+32 without
    TPU_MINIMAX_M3_MK_WS_PAD pass the gate when the served split window starts at <= 8; a split from 16 refuses T8
    (the c32 attention of layers 0-3 runs the split path at the step's own rows)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate

    assert env_gate.check(_C32.replace("SPLIT_MIN_TOKENS=1", "SPLIT_MIN_TOKENS=8"), _WS_NATIVE8) == []
    bad = env_gate.check(_C32.replace("SPLIT_MIN_TOKENS=1", "SPLIT_MIN_TOKENS=16"), _WS_NATIVE8)
    assert any("split window" in b for b in bad), bad
    assert mb.ws_split_pad_refusals((8, 16, 24, 32), 8, 8) == []
    assert mb.ws_split_pad_refusals((8, 16, 24, 32), 8, 16)  # T8 below a T16 split, unpadded
