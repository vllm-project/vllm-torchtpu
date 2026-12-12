# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS under a Dynamo trace with the token dim dynamic (vLLM's mark_dynamic on
input_ids): mkb_backbone.applies() must not pin the symbolic T. The old test `s <= T <= s` raised
"Constraints violated (L['input_ids'].size()[0])" on the trace at hint T = s (mkb_ab c32ns-lowc, SKIP_TOKENS=48);
skip_windows' open interval between the neighbour buckets keeps T dynamic and the trace still serves bucket s
alone (shape_variants partitions the buckets by the trace's guards)."""

import types

import pytest
import torch

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

PADDINGS = (8, 16, 24, 32, 40, 48, 56, 64, 96, 128, 160, 192, 224, 256, 512)


@pytest.fixture
def model(monkeypatch):
    from vllm import forward_context

    from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer

    attn = types.SimpleNamespace(kv_cache=types.SimpleNamespace(prefix="l0", kv_cache=torch.ones(1)), decode_rows=8)
    plan = types.SimpleNamespace(mode="attn", attn_kind="c32ns",
                                 sites=[types.SimpleNamespace(layer=types.SimpleNamespace(self_attn=attn))])
    m = types.SimpleNamespace()
    m.__dict__[mb.PLAN_ATTR] = plan
    md = {"l0": types.SimpleNamespace(seq_lens=torch.zeros(32))}
    ctx = types.SimpleNamespace(attn_metadata=md)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(msa_indexer, "is_prefill_step", lambda t, s, r: t > s * r)
    monkeypatch.setattr(mb, "MAX_TOKENS", 224)
    monkeypatch.setattr(mb, "MIN_TOKENS", 0)
    skip = frozenset({48})
    monkeypatch.setattr(mb, "SKIP_TOKENS", skip)
    monkeypatch.setitem(mb.PADDINGS, "p", PADDINGS)
    return m


def test_skip_windows():
    assert mb.skip_windows({48}, PADDINGS) == ((40, 56),)
    assert mb.skip_windows({48, 96}, PADDINGS) == ((40, 56), (64, 128))
    assert mb.skip_windows({48}, ()) == ((40, 56),)


def test_arm_route_large_records_paddings(monkeypatch):
    monkeypatch.setattr(mb, "SKIP_TOKENS", frozenset({48}))
    monkeypatch.setitem(mb.PADDINGS, "p", ())
    monkeypatch.setattr(mb.envs, "TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE", False, raising=False)
    assert mb.arm_route_large(types.SimpleNamespace(), [8, 32, 48, 96]) is None
    assert mb.skip_windows() == ((32, 96),)


def test_applies_concrete(model):
    assert [t for t in PADDINGS if mb.applies(model, t)] == [8, 16, 24, 32, 40, 56, 64, 96, 128, 160, 192, 224]


@pytest.mark.parametrize("hint", [40, 48, 56, 224, 256])
def test_applies_dynamic_token_dim(model, hint):
    envs_seen = {}

    def backend(gm, example_inputs):
        envs_seen["env"] = shape_variants.trace_shape_env(gm)
        return gm.forward

    def fwd(input_ids):
        if mb.applies(model, input_ids.shape[0]):
            return input_ids * 2
        return input_ids * 3

    torch._dynamo.reset()
    x = torch.arange(hint, dtype=torch.int32)
    torch._dynamo.mark_dynamic(x, 0)
    out = torch.compile(fwd, backend=backend, fullgraph=True)(x)  # old form: ConstraintViolationError at hint 48
    assert torch.equal(out, x * (2 if mb.applies(model, hint) else 3))
    env = envs_seen["env"]
    assert env is not None
    served = [b for b in PADDINGS if shape_variants.unsupported_reason(env, b) is None]
    # the trace serves exactly the buckets that take its branch
    assert served and all(mb.applies(model, b) == mb.applies(model, hint) for b in served)
    if hint == 48:
        assert served == [48]
