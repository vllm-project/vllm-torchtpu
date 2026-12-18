# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_WS_KA_LAYERS (the whole-step program's Kernel A segment, mkb/ws_ka.py), dispatch / env side:
the flag parse, its env refusals, the c16e env with the flag (no refusal; the path per decode T: 8 the full@1-8 extra
plan, 16 / 32 their own WS program, 24 padded to the T32 program; optional 8:16), why MEGA_MOE_MAX_TOKENS stays 8,
and the flag-off op signature. The real-model arm at served shapes (KA rows, ops built) is the arm_fixture run in
ws_kA/LEDGER.md; the numerics are tests/kernels/experimental/test_mkb_ws_ka.py."""

import types

import pytest

from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb
from vllm_torchtpu.models.minimax_m3 import mkb_ws

from tests.models.minimax_m3.test_mkb_plans import C16D2

PADDINGS = (4, 8, 16, 24, 32, 40, 48, 64, 80, 96, 128)
# c16e (b2's ws_c16e, EP tail) + da's T24 pad + the KA segment on the c16 lean split
C16E_KA = dict(C16D2, TPU_MOE_EXPERT_LAYOUT="ep", TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS="",
               TPU_MINIMAX_M3_MK_WS_BUCKETS="16+24+32", TPU_MINIMAX_M3_MK_WS_PAD="24:32", TPU_MKB_WS_VALID_MASK="1",
               TPU_MINIMAX_M3_MK_WS_KA_LAYERS="4-25")
# optional (env only, lead A/B): T8 on the T16 program too
C16E_KA_8 = dict(C16E_KA, TPU_MINIMAX_M3_MK_WS_BUCKETS="8+16+24+32", TPU_MINIMAX_M3_MK_WS_PAD="8:16+24:32",
                 TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS="8", TPU_MINIMAX_M3_MK_BACKBONE_PLANS="full@1-4")


def test_ka_layers_parse():
    assert mb.ws_ka_layers("") is None
    assert mb.ws_ka_layers("4-25") == (4, 25)
    assert mb.ws_ka_layers(" 4-4 ") == (4, 4)
    for bad in ("4", "4:25", "a-25", "25-4"):
        with pytest.raises(ValueError, match="WS_KA_LAYERS"):
            mb.ws_ka_layers(bad)


def test_ka_refusals():
    assert mb.ws_ka_refusals({}) == []
    assert mb.ws_ka_refusals(C16E_KA) == []
    bad = {
        "TPU_MOE_EXPERT_LAYOUT=dual": (dict(C16E_KA, TPU_MOE_EXPERT_LAYOUT="dual"), "EXPERT_LAYOUT=ep"),
        "lo < WS_FIRST": (dict(C16E_KA, TPU_MINIMAX_M3_MK_WS_KA_LAYERS="3-25"), "starts at layer 4"),
        "outside dense": (dict(C16E_KA, TPU_MINIMAX_M3_MK_WS_KA_LAYERS="4-26"), "outside TPU_MOE_TP_DENSE_FP4_LAYERS"),
        "no dense copy": (dict(C16E_KA, TPU_MOE_TP_DENSE_FP4_MAX_TOKENS="0"), "TP_DENSE_FP4_MAX_TOKENS > 0"),
        "spec": (dict(C16E_KA, TPU_MINIMAX_M3_MK_WS_KA_LAYERS="4:25"), "'<lo>-<hi>'"),
    }
    for name, (env, needle) in bad.items():
        out = mb.ws_ka_refusals(env)
        assert any(needle in r for r in out), (name, out)


@pytest.mark.parametrize("env", [C16E_KA, C16E_KA_8], ids=["c16e_ka", "c16e_ka_pad8"])
def test_env_c16e_ka_no_refusals(env):
    assert mb.env_refusals(env) == []
    # the KA segment keeps the c16e MEGA_MOE_MAX_TOKENS: the non-WS paths' Kernel A / LOCAL_Q choices are unchanged
    assert env["TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS"] == "8"


def test_env_c16e_mega32_refused():
    """Why the glue does not raise MEGA_MOE_MAX_TOKENS: 32 makes T 16..32 take Kernel A qkvn and the index split
    (LOCAL_Q refusal); the program's KA segment never reads MEGA_MOE_MAX_TOKENS."""
    out = mb.env_refusals(dict(C16E_KA, TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS="32"))
    assert any("T 16..32 take both Kernel A qkvn and the index split" in r for r in out), out


def test_env_pad8_needs_its_pad():
    """MIN 8 without 8:16 would put a T8 c32 step under the T16 split window: still refused."""
    env = dict(C16E_KA_8, TPU_MINIMAX_M3_MK_WS_PAD="24:32", TPU_MINIMAX_M3_MK_WS_BUCKETS="8+16+24+32")
    assert any("split window" in r for r in mb.env_refusals(env))
    # and full@1-8 overlaps the main window once T8 is a WS bucket
    assert any("overlaps the main plan" in r for r in
               mb.env_refusals(dict(C16E_KA_8, TPU_MINIMAX_M3_MK_BACKBONE_PLANS="full@1-8")))


def _globals(monkeypatch, env):
    monkeypatch.setattr(mb, "MAX_TOKENS", int(env["TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS"]))
    monkeypatch.setattr(mb, "MIN_TOKENS", int(env["TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS"]))
    monkeypatch.setattr(mb, "SKIP_TOKENS", frozenset())
    for k in ("TPU_MINIMAX_M3_MK_WS_BUCKETS", "TPU_MINIMAX_M3_MK_WS_PAD", "TPU_MINIMAX_M3_MK_WS_KA_LAYERS"):
        monkeypatch.setattr(mb.envs, k, env[k], raising=False)
    monkeypatch.setitem(mb.PADDINGS, "p", PADDINGS)
    return types.SimpleNamespace(mode="ws")


@pytest.mark.parametrize("env,want", [
    # T: (WS step, program rows): 8 -> not WS (full@1-8 extra plan, MEGA 8 Kernel A), 24 -> the T32 program
    (C16E_KA, {8: (False, None), 16: (True, 16), 24: (True, 32), 32: (True, 32)}),
    (C16E_KA_8, {4: (False, None), 8: (True, 16), 16: (True, 16), 24: (True, 32), 32: (True, 32)}),
], ids=["c16e_ka", "c16e_ka_pad8"])
def test_path_per_t(monkeypatch, env, want):
    plan = _globals(monkeypatch, env)
    got = {t: (mb.ws_step(plan, t), (mb.ws_pad_target(plan, t) or t) if mb.ws_step(plan, t) else None) for t in want}
    assert got == want
    assert mb.ws_ka_layers() == (4, 25)
    # one program per non-padded WS bucket; each carries the KA segment
    assert set(mb.ws_program_buckets()) == {w[1] for w in want.values() if w[0]}


def test_flag_off_signature():
    """Flag off: the op's operand list and config are the pre-KA ones (no ka_tw / ka_ts, ka=())."""
    assert mkb_ws.ws_args("ep") == mkb_ws.WS_ARGS_EP and mkb_ws.ws_args("tp") == mkb_ws.WS_ARGS
    assert mkb_ws.ws_args("ep", True) == mkb_ws.WS_ARGS_EP + ("ka_tw", "ka_ts")
    assert mkb_ws.WsCfg.__dataclass_fields__["ka"].default == ()


def test_split_lo_only_with_full_pad():
    """The c32split window's lower bound moves to the split only when MIN and every WS bucket below the split pad to
    >= it (the non-WS c32 path still takes T % 16 == 0 only)."""
    assert mb.ws_split_lo(C16E_KA_8, 8, 16) == 16
    assert mb.ws_split_lo(dict(C16E_KA_8, TPU_MINIMAX_M3_MK_WS_PAD="24:32"), 8, 16) == 8      # 8 not padded
    assert mb.ws_split_lo(dict(C16E_KA_8, TPU_MINIMAX_M3_MK_WS_BUCKETS="16+24+32",
                               TPU_MINIMAX_M3_MK_WS_PAD="24:32"), 8, 16) == 8                 # 8 not a WS bucket
    assert mb.ws_split_lo(dict(C16E_KA_8, TPU_MINIMAX_M3_MK_WS_BUCKETS="8+12+16+24+32",
                               TPU_MINIMAX_M3_MK_WS_PAD="8:16+24:32"), 8, 16) == 8           # 12 below, unpadded
    assert mb.ws_split_lo(C16E_KA, 16, 16) == 16


def test_split_pad_refusals_arm(monkeypatch):
    monkeypatch.setattr(mb.envs, "TPU_MINIMAX_M3_MK_WS_PAD", "8:16+24:32", raising=False)
    assert mb.ws_split_pad_refusals(PADDINGS, 8, 16) == []
    assert any("compile bucket 12" in r for r in mb.ws_split_pad_refusals(PADDINGS + (12,), 8, 16))
    monkeypatch.setattr(mb.envs, "TPU_MINIMAX_M3_MK_WS_PAD", "24:32", raising=False)
    assert any("compile bucket 8" in r for r in mb.ws_split_pad_refusals(PADDINGS, 8, 16))
    assert mb.ws_split_pad_refusals(PADDINGS, 16, 16) == []  # the default c16e window: nothing below the split


def test_pad8_small_batches(monkeypatch):
    """Optional 8:16: a batch of T real rows is padded to the smallest compile bucket >= T (the runner's token
    ladder); T1..4 -> bucket 4 = the full@1-4 extra plan, T5..8 -> bucket 8 = a WS step on the T16 program."""
    import bisect
    plan = _globals(monkeypatch, C16E_KA_8)
    four = mb.plan_buckets(1, 4, PADDINGS)
    for t in range(1, 9):
        b = PADDINGS[bisect.bisect_left(PADDINGS, t)]
        if t <= 4:
            assert b == 4 and b in four and not mb.ws_step(plan, b), t
        else:
            assert b == 8 and mb.ws_step(plan, b) and mb.ws_pad_target(plan, b) == 16, t


def test_ka_buckets_selector():
    assert mb.ws_ka_buckets("16") == (16,) and mb.ws_ka_buckets("16+32") == (16, 32) and mb.ws_ka_buckets("") == ()
    with pytest.raises(ValueError, match="WS_KA_BUCKETS"):
        mb.ws_ka_buckets("x")
    assert mb.ws_ka_refusals(dict(C16E_KA, TPU_MINIMAX_M3_MK_WS_KA_BUCKETS="16")) == []
    assert mb.ws_ka_refusals(dict(C16E_KA, TPU_MINIMAX_M3_MK_WS_KA_BUCKETS="16+32")) == []
    for spec, needle in (("24", "not a TPU_MINIMAX_M3_MK_WS_PAD src"), ("48", "must be a WS bucket"),
                         ("", "is empty"), ("1x", "WS bucket list")):
        out = mb.ws_ka_refusals(dict(C16E_KA, TPU_MINIMAX_M3_MK_WS_KA_BUCKETS=spec))
        assert any(needle in r for r in out), (spec, out)
    # the optional 8:16 path: 8 runs the T16 program, so 8 itself is not a KA program bucket
    assert any("not a TPU_MINIMAX_M3_MK_WS_PAD src" in r
               for r in mb.ws_ka_refusals(dict(C16E_KA_8, TPU_MINIMAX_M3_MK_WS_KA_BUCKETS="8")))
    assert mb.ws_ka_refusals(C16E_KA_8) == []


def test_program_ka_default():
    """Default selector "16": the T16 program carries the KA segment, the T32 program (also T24's via 24:32) gets
    ka=() = the flag-off WsCfg (equal config -> equal op body / HLO; flag-off identity is test_flag_off_signature +
    the kernel-level lowering check in ws_kA/LEDGER.md)."""
    cfg = (4, 26, ("dsc",))
    kb = mb.ws_ka_buckets("16")
    assert mkb_ws.program_ka(16, cfg, kb) == cfg
    assert mkb_ws.program_ka(32, cfg, kb) == ()
    assert mkb_ws.program_ka(16, (), kb) == ()
    base = dict(t=32, axis="x", n=8, dcp=2, hq=8, d=128, topk=16, decode_rows=8, eps=1e-6, first=4, layers=56,
                rows0=(0, 2, 4, 6), sc_share=4, offs=(), aux_rows=(), ar="hier_full", moe="ep")
    assert mkb_ws.WsCfg(**base, ka=mkb_ws.program_ka(32, cfg, kb)) == mkb_ws.WsCfg(**base)
    assert mkb_ws.WsCfg(**dict(base, t=16), ka=mkb_ws.program_ka(16, cfg, kb)) != mkb_ws.WsCfg(**dict(base, t=16))
