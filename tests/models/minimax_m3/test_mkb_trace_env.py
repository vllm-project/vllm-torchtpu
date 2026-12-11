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
