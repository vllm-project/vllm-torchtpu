# SPDX-License-Identifier: Apache-2.0
"""ws_mb's bf16 router copy is built by the pool at load time (Operand.derive), as the served bf16 gate stack, so the
timed ws programs carry no per-call f32 -> bf16 convert of the [L, E, H] gate stack (21.5 us/step at T8 NL56)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from vllm_torchtpu.kernels.experimental.mkb import ws_mb  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402

CTX = (2000, 30000)


def _ops(case):
    return {o.name: o for o in case.operands}


def _derived(op):
    fn, srcs = op.derive
    rng = np.random.default_rng(0)
    xs = [rng.standard_normal(s.shape).astype(np.float32) for s in srcs]
    return np.asarray(fn(*[jnp.asarray(x) for x in xs])), xs


def test_period_mix_gate_bf16_stack(monkeypatch):
    monkeypatch.setattr(ws_mb, "KA_N", "4")
    case = ws_mb.ws_period(8, C.served(layers=1, ctx=CTX, h=1024, is_=128), nl=8, moe="mix")
    ops = _ops(case)
    g, src = ops["gate_bf16_stk"], ops["gate_w_stk"]
    assert g.dtype == jnp.bfloat16 and g.shape == src.shape and g.stacked and g.weight
    assert [s.name for s in g.derive[1]] == [f"gate_w_{l:02d}" for l in range(8)]
    got, xs = _derived(g)
    want = np.stack([np.asarray(jnp.asarray(x).astype(jnp.bfloat16)) for x in xs])
    assert got.dtype == want.dtype and np.array_equal(got.view(np.uint16), want.view(np.uint16))


@pytest.mark.parametrize("flag,present", [("1", True), ("0", False)])
def test_period_ep_gate_bf16_follows_flag(monkeypatch, flag, present):
    monkeypatch.setenv("WS_GATE_BF16", flag)
    case = ws_mb.ws_period(8, C.served(layers=1, ctx=CTX, h=1024, is_=128), nl=4, moe="ep")
    assert ("gate_bf16_stk" in _ops(case)) is present
    assert ws_mb.gate_bf16_on("ep") is present and ws_mb.gate_bf16_on("mix") and not ws_mb.gate_bf16_on("tp")


def test_seq_ka_gate_bf16_only_on_ka_layers(monkeypatch):
    monkeypatch.setattr(ws_mb, "KA_N", "4")
    case = ws_mb.ws_seq_ka(8, C.served(layers=1, ctx=CTX, h=1024, is_=128), nl=8)
    ops = _ops(case)
    assert [n for n in ops if n.startswith("gate_bf16_")] == [f"gate_bf16_{l:02d}" for l in range(4)]
    g = ops["gate_bf16_02"]
    assert g.dtype == jnp.bfloat16 and g.shape == ops["gate_w_02"].shape and not g.stacked
    assert g.derive[1][0].name == "gate_w_02"
    got, xs = _derived(g)
    assert np.array_equal(got.view(np.uint16), np.asarray(jnp.asarray(xs[0]).astype(jnp.bfloat16)).view(np.uint16))


def test_r3_pre_operands(monkeypatch):
    # WS_R3_PRE: the [L, 1, N] f32 small stacks are load-time derived operands (the mb side of
    # TPU_MINIMAX_M3_MK_WS_R3_STACKS), same values as the in-program reshape + cast
    monkeypatch.setattr(ws_mb, "R3_PRE", True)
    monkeypatch.setattr(ws_mb, "KA_N", "4")
    case = ws_mb.ws_period(8, C.served(layers=1, ctx=CTX, h=1024, is_=128), nl=8, moe="mix")
    ops = _ops(case)
    for fam in ws_mb.R3_FAMS:
        g, src = ops[f"{fam}_r3"], ops[f"{fam}_stk"]
        n = int(np.prod(src.shape[1:]))
        assert g.shape == (8, 1, n) and g.dtype == jnp.float32 and g.stacked, fam
    got, xs = _derived(ops["norm_w_r3"])
    want = np.stack([np.asarray(jnp.asarray(x).reshape(1, -1).astype(jnp.float32)) for x in xs])
    assert np.array_equal(got, want)


def test_kall_operands():
    # the ws-c4 form: every layer KA (tw / ts stacks over all layers), EP stacks are 1-row stand-ins, bf16 gate copy
    case = ws_mb.ws_period_kall_opt(8, C.served(layers=1, ctx=CTX, h=1024, is_=128), nl=8)
    ops = _ops(case)
    assert ops["tw_stk"].shape[0] == 8 and ops["ts_stk"].shape[0] == 8
    assert all(o.shape[0] == 1 for n, o in ops.items() if n.startswith("ep_") and n.endswith("_stk"))
    assert ops["gate_bf16_stk"].shape[0] == 8 and ops["gate_bf16_stk"].dtype == jnp.bfloat16
    assert ws_mb.nka_of("kall", 8) == 8 and ws_mb._moe_of("kall", 7, 8) == "ka"
