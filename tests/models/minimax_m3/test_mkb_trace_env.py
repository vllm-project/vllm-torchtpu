# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV: the MKB ops trace under their own kernel options (c32: c16 fused / indexer
options at T <= MAX_TOKENS) while the process environment, read by the served ops, is unchanged."""

import os

import pytest

pytest.importorskip("jax")

from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_indexer  # noqa: E402

FUSED = "TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT"
DECODE = "TPU_MINIMAX_M3_INDEXER_DECODE_OPT"
FOLD = "TPU_MINIMAX_M3_INDEX_FOLD_OPT"
C32_MKB = f"{FUSED}=rows+mt+pk+rp+et+cs; {DECODE}=noclamp+defer+lanes; {FOLD}="


def test_parse(monkeypatch):
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV", C32_MKB)
    assert mb.trace_env() == {FUSED: "rows+mt+pk+rp+et+cs", DECODE: "noclamp+defer+lanes", FOLD: None}
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV", "")
    assert mb.trace_env() == {}
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV", "NOVALUE")
    with pytest.raises(ValueError):
        mb.trace_env()


def test_scope_applies_and_restores(monkeypatch):
    monkeypatch.setenv(FUSED, "pair+rows+mt+rls+one+pv1+g32+ip")
    monkeypatch.setenv(DECODE, "noclamp+defer+lanes+ds+spread+pages256+even")
    monkeypatch.setenv(FOLD, "gather+compose+lookup+heads")
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV", C32_MKB)
    seen = {}

    def body():  # what a kernel builder reads at trace time
        seen["fused"] = msa_dcp_fused.effective_opt(32)
        seen["decode"] = msa_indexer.decode_opt()
        seen["fold"] = os.environ.get(FOLD)
        return 1

    assert mb._scoped(body, mb.trace_env())() == 1
    assert {"pk", "cs"} <= seen["fused"] and "ip" not in seen["fused"]
    assert seen["decode"].defer and not seen["decode"].dyn_slot and not seen["decode"].even_counts
    assert seen["fold"] is None
    # the served ops' environment is back
    assert os.environ[FUSED] == "pair+rows+mt+rls+one+pv1+g32+ip"
    assert os.environ[FOLD] == "gather+compose+lookup+heads"
    assert msa_indexer.decode_opt().dyn_slot and "ip" in msa_dcp_fused.effective_opt(32)


def test_scope_restores_on_error(monkeypatch):
    monkeypatch.setenv(FUSED, "pair")
    with pytest.raises(RuntimeError):
        with mb.env_scope({FUSED: "cs"}):
            assert os.environ[FUSED] == "cs"
            raise RuntimeError
    assert os.environ[FUSED] == "pair"


def test_no_override_is_identity():
    def f():
        return 3

    assert mb._scoped(f, {}) is f


def test_applies_token_window(monkeypatch):
    """TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS..MAX_TOKENS: decode steps outside the window stay served."""
    import types

    import torch
    from vllm import forward_context

    from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

    attn = types.SimpleNamespace(kv_cache=types.SimpleNamespace(prefix="l0", kv_cache=torch.ones(1)), decode_rows=8)
    plan = types.SimpleNamespace(mode="attn", sites=[types.SimpleNamespace(layer=types.SimpleNamespace(self_attn=attn))])
    model = types.SimpleNamespace()
    model.__dict__[mb.PLAN_ATTR] = plan
    md = {"l0": types.SimpleNamespace(seq_lens=torch.zeros(8))}
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: types.SimpleNamespace(attn_metadata=md))
    monkeypatch.setattr(msa_indexer, "is_prefill_step", lambda t, s, r: False)
    monkeypatch.setattr(mb, "MAX_TOKENS", 64)
    monkeypatch.setattr(mb, "MIN_TOKENS", 48)
    assert [t for t in (8, 16, 32, 40, 48, 56, 64, 72, 96) if mb.applies(model, t)] == [48, 56, 64]
    monkeypatch.setattr(mb, "MIN_TOKENS", 0)
    assert [t for t in (0, 8, 64, 72) if mb.applies(model, t)] == [8, 64]


def test_tally(monkeypatch, caplog):
    """The per-bucket step tally: MKB vs served counts per padded T, one log line every TALLY_EVERY steps."""
    import types

    model = types.SimpleNamespace()
    monkeypatch.setattr(mb, "_TALLY", {"mkb": {}, "served": {}, "n": 0})
    mb.tally(model, 48)  # not armed: nothing counted
    assert mb._TALLY["n"] == 0
    model.__dict__[mb.PLAN_ATTR] = object()
    monkeypatch.setattr(mb, "applies", lambda m, t: 48 <= t <= 64)
    monkeypatch.setattr(mb, "TALLY_EVERY", 4)
    lines = []
    monkeypatch.setattr(mb.logger, "warning", lambda fmt, *a: lines.append(fmt % a))
    for t in (32, 48, 64, 64):
        mb.tally(model, t)
    assert mb._TALLY["mkb"] == {48: 1, 64: 2} and mb._TALLY["served"] == {32: 1}
    assert lines == ["[mkb] step tally after 4 steps: mkb {48: 1, 64: 2} served {32: 1}"]
