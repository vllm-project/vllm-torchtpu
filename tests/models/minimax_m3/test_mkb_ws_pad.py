# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_WS_PAD (MODE=ws, c16 T24 on the T32 program), dispatch side: the pad map and its refusals, the
trace-time pad target (bound comparisons on the WS windows only), the arm-time ops check (a src bucket needs its
dst's program), the env gate, the pad / unpad op bodies, the runner's padding-mask rows, and a Dynamo trace of the
model.forward pad pattern with a dynamic token dim (no pinned T, no SymInt graph input from the pad).
The numerics (padded rows vs the served T24 step, KV untouched) are tests/kernels/experimental/test_mkb_ws_pad.py."""

import types

import pytest
import torch

from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

# the c16 buckets (default ladder + TPU_TOKEN_BUCKET_EXTRA 4,8,24,40,48,...)
PADDINGS = (4, 8, 16, 24, 32, 40, 48, 64, 80, 96, 128)


@pytest.fixture
def c16(monkeypatch):
    monkeypatch.setattr(mb, "MAX_TOKENS", 32)
    monkeypatch.setattr(mb, "MIN_TOKENS", 16)
    monkeypatch.setattr(mb, "SKIP_TOKENS", frozenset())
    monkeypatch.setattr(mb.envs, "TPU_MINIMAX_M3_MK_WS_BUCKETS", "16+24+32", raising=False)
    monkeypatch.setattr(mb.envs, "TPU_MINIMAX_M3_MK_WS_PAD", "24:32", raising=False)
    monkeypatch.setitem(mb.PADDINGS, "p", PADDINGS)
    return types.SimpleNamespace(mode="ws")


def test_pad_map_parse():
    assert mb.ws_pad_map("") == {}
    assert mb.ws_pad_map("24:32") == {24: 32}
    assert mb.ws_pad_map("24:32+48:64") == {24: 32, 48: 64}
    assert mb.ws_pad_map("24:32;48:64") == {24: 32, 48: 64}
    for bad in ("24", "24:x", "a:32"):
        with pytest.raises(ValueError, match="src:dst"):
            mb.ws_pad_map(bad)


def test_pad_refusals():
    assert mb.ws_pad_refusals({24: 32}, (16, 24, 32)) == []
    assert any("both must be" in r for r in mb.ws_pad_refusals({24: 40}, (16, 24, 32)))
    assert any("larger" in r for r in mb.ws_pad_refusals({32: 24}, (16, 24, 32)))
    assert any("chains" in r for r in mb.ws_pad_refusals({16: 24, 24: 32}, (16, 24, 32)))


def test_pad_target_and_program_buckets(c16):
    assert mb.ws_program_buckets() == (16, 32)
    assert mb.ws_windows() == ((12, 20), (20, 28), (28, 36))
    assert {t: mb.ws_pad_target(c16, t) for t in (8, 16, 24, 32, 40)} == {8: None, 16: None, 24: 32, 32: None,
                                                                         40: None}
    # the padded bucket stays a WS step on the host side (tally / warmup check count it as ws)
    assert [t for t in PADDINGS if mb.ws_step(c16, t)] == [16, 24, 32]
    assert mb.ws_pad_target(types.SimpleNamespace(mode="attn"), 24) is None


def test_pad_target_off(c16, monkeypatch):
    monkeypatch.setattr(mb.envs, "TPU_MINIMAX_M3_MK_WS_PAD", "", raising=False)
    assert mb.ws_pad_target(c16, 24) is None
    assert mb.ws_program_buckets() == (16, 24, 32)


def test_ws_refusals_ops(c16):
    ok = dict(min_tokens=16, max_tokens=32, skip=frozenset(), route_bound=32)
    assert mb.ws_refusals((16, 24, 32), PADDINGS, ops={16: 1, 32: 1}, **ok) == []
    bad = mb.ws_refusals((16, 24, 32), PADDINGS, ops={16: 1}, **ok)
    assert any("WS bucket 24 has no whole-step program" in r for r in bad)
    assert any("WS bucket 32 has no whole-step program" in r for r in bad)


def _env(**kw):
    env = {"TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK": "1", "TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE": "1",
           "TPU_SHAPE_VARIANTS_STRICT_KEY": "1", "TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND": "c32split",
           "TPU_MINIMAX_M3_MK_WS_BUCKETS": "16+24+32", "TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS": "16",
           "TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS": "32", "TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS": "",
           "TPU_MINIMAX_M3_MK_WS_PAD": "24:32"}
    env.update(kw)
    return env


def test_env_refusals():
    assert mb.ws_env_refusals(_env()) == []
    assert any("both must be" in r for r in mb.ws_env_refusals(_env(TPU_MINIMAX_M3_MK_WS_PAD="24:40")))
    assert any("src:dst" in r for r in mb.ws_env_refusals(_env(TPU_MINIMAX_M3_MK_WS_PAD="24")))
    # the old c16e form (24 skipped) is still accepted without a pad
    assert mb.ws_env_refusals(_env(TPU_MINIMAX_M3_MK_WS_BUCKETS="16+32", TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS="24",
                                   TPU_MINIMAX_M3_MK_WS_PAD="")) == []


def test_pad_bodies():
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.models.minimax_m3 import mkb_ws

    x = jnp.arange(24 * 3, dtype=jnp.float32).reshape(24, 3) + 1
    y = mkb_ws.pad_rows_body(x, rows=32)
    assert y.shape == (32, 3) and bool((y[24:] == 0).all()) and bool((y[:24] == x).all())
    assert bool((mkb_ws.unpad_rows_body(y, x) == x).all())
    p = mkb_ws.pad_rows_body(jnp.arange(24, dtype=jnp.int32), rows=32)
    assert p.dtype == jnp.int32 and p.shape == (32,) and int(p[24:].sum()) == 0
    with pytest.raises(ValueError):
        mkb_ws.pad_rows_body(jnp.zeros((40, 3)), rows=32)


def test_runner_padding_rows(monkeypatch):
    from vllm_torchtpu.runner import tpu_runner as tr

    monkeypatch.setattr(tr.envs, "TPU_MINIMAX_M3_MK_BACKBONE", True, raising=False)
    monkeypatch.setattr(tr.envs, "TPU_MINIMAX_M3_MK_BACKBONE_MODE", "ws", raising=False)
    monkeypatch.setattr(mb.envs, "TPU_MINIMAX_M3_MK_WS_PAD", "24:32", raising=False)
    tr._mkb_ws_pad_rows.cache_clear()
    try:
        assert tr._mkb_ws_pad_rows() == {24: 32}
        seen = []
        runner = types.SimpleNamespace(
            _token_padding_state=types.SimpleNamespace(update=lambda v, p: seen.append((v, p))),
            _last_sequence_layout_plan=None)
        for t in (16, 24, 32):
            tr.TPUModelRunner._token_padding_update(runner, t)
        # a T24 step marks rows 24..31 as padding too (its backbone runs on 32 rows); other buckets unchanged
        assert seen == [(16, 16), (24, 32), (32, 32)]
        tr._mkb_ws_pad_rows.cache_clear()
        monkeypatch.setattr(tr.envs, "TPU_MINIMAX_M3_MK_BACKBONE_MODE", "attn", raising=False)
        assert tr._mkb_ws_pad_rows() == {}
    finally:
        tr._mkb_ws_pad_rows.cache_clear()


# ---- Dynamo: the model.forward pad pattern under a dynamic token dim -------------------------------------------
_LIB = torch.library.Library("mkb_ws_pad_test", "DEF")
_LIB.define("pad(Tensor x) -> Tensor")
_LIB.define("unpad(Tensor y, Tensor like) -> Tensor")
_LIB.define("prog(Tensor x) -> Tensor")


@torch.library.impl(_LIB, "pad", "CompositeExplicitAutograd")
def _pad(x):
    return torch.nn.functional.pad(x, (0, 0, 0, 32 - x.shape[0]))


@torch.library.register_fake("mkb_ws_pad_test::pad")
def _pad_fake(x):
    return x.new_empty((32,) + tuple(x.shape[1:]))


@torch.library.impl(_LIB, "unpad", "CompositeExplicitAutograd")
def _unpad(y, like):
    return y[:like.shape[0]].clone()


@torch.library.register_fake("mkb_ws_pad_test::unpad")
def _unpad_fake(y, like):
    return y.new_empty((like.shape[0],) + tuple(y.shape[1:]))


@torch.library.impl(_LIB, "prog", "CompositeExplicitAutograd")
def _prog(x):
    return x * 2


@torch.library.register_fake("mkb_ws_pad_test::prog")
def _prog_fake(x):
    return x.new_empty(x.shape)


def test_dynamo_pad_pattern(c16):
    """The pad as model.forward writes it (ws_pad_target, then custom ops whose fakes give dst / like's T) keeps the
    token dim dynamic over the T24 window and adds no SymInt graph input: the T24 trace's inputs equal the T32 trace's
    (shape_variants hands a bucket's executable over only between traces of the same inputs)."""
    graphs = {}

    def backend(gm, example_inputs):
        graphs[gm.meta_t] = gm
        return gm.forward

    def fwd(x):
        t = x.shape[0]
        pad_to = mb.ws_pad_target(c16, t)
        if pad_to is not None:
            y = torch.ops.mkb_ws_pad_test.prog(torch.ops.mkb_ws_pad_test.pad(x))
            return torch.ops.mkb_ws_pad_test.unpad(y, x)
        return torch.ops.mkb_ws_pad_test.prog(x) if mb.ws_step(c16, t) else x + 1

    for t in (24, 32):
        torch._dynamo.reset()
        x = torch.randn(t, 4)
        torch._dynamo.mark_dynamic(x, 0)

        def be(gm, ex, t=t):
            gm.meta_t = t
            return backend(gm, ex)

        out = torch.compile(fwd, fullgraph=True, backend=be)(x)
        assert out.shape == x.shape and torch.equal(out, x * 2)
    ins = {t: [n for n in g.graph.nodes if n.op == "placeholder"] for t, g in graphs.items()}
    assert len(ins[24]) == len(ins[32]), (ins[24], ins[32])
    assert any("mkb_ws_pad_test.pad" in str(n.target) for n in graphs[24].graph.nodes), list(graphs[24].graph.nodes)
