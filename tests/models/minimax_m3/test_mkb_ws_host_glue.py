# SPDX-License-Identifier: Apache-2.0
"""MODE=ws host-side glue flags: TPU_MINIMAX_M3_MK_WS_PRESHAPE (the per-row stacks widened once on the host, the
same values ws_body's r3 builds in the program) and TPU_MINIMAX_M3_MK_WS_AUX_COPY (aux hidden states as their own
tensors, so the fused warm-up stops shaping its dummies as views)."""

import types

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.models.minimax_m3 import mkb_ws
from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3Model


def _r3(x: np.ndarray) -> np.ndarray:
    """ws_body's r3 on the device side."""
    return np.asarray(jnp.asarray(x).reshape(x.shape[0], 1, -1).astype(jnp.float32))


@pytest.mark.parametrize("shape", [(57, 768), (60, 1536), (57, 6144)])
def test_preshape_is_r3(shape):
    dtype = torch.bfloat16
    g = torch.Generator().manual_seed(0)
    t = (torch.randn(shape, generator=g) * 3).to(dtype)
    got = mkb_ws._preshape(t)
    assert got.dtype == torch.float32 and tuple(got.shape) == (shape[0], 1, shape[1])
    assert got.is_contiguous()
    assert got.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()  # never a view of the stack
    want = _r3(jnp.asarray(t.float().numpy(), dtype=jnp.bfloat16))
    np.testing.assert_array_equal(got.numpy().view(np.uint32), want.view(np.uint32))
    # -0.0 and inf survive the widening
    z = mkb_ws._preshape(torch.tensor([[-0.0, float("inf"), float("-inf")]], dtype=dtype))
    assert torch.signbit(z[0, 0, 0]) and z[0, 0, 1] == float("inf") and z[0, 0, 2] == float("-inf")
    # the check sees a one-ulp change
    bad = got.clone()
    bad.view(torch.int32)[3, 0, 5] += 1
    assert not np.array_equal(bad.numpy().view(np.uint32), want.view(np.uint32))


def test_preshape_refuses_f32():
    # an f32 stack's [R, 1, N] copy would stay a view on torch_tpu
    with pytest.raises(ValueError, match="_preshape_f32"):
        mkb_ws._preshape(torch.zeros(4, 128))


@pytest.mark.parametrize("shape", [(57, 128), (121, 6144)])
def test_preshape_f32_is_r3(shape):
    """TPU_MINIMAX_M3_MK_WS_PRESHAPE_F32: the f32 stacks' [R, 1, N] copies hold r3's bits (-0.0, inf and a NaN
    payload included) in their own storage."""
    g = torch.Generator().manual_seed(1)
    t = torch.randn(shape, generator=g) * 3
    t[0, :4] = torch.tensor([-0.0, float("inf"), float("-inf"), 0.0])
    t.view(torch.int32)[1, 0] = 0x7FC00123  # a NaN with a payload
    got = mkb_ws._preshape_f32(t)
    assert got.dtype == torch.float32 and tuple(got.shape) == (shape[0], 1, shape[1])
    assert got.is_contiguous() and got.device == t.device
    assert got.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()
    want = _r3(t.numpy())
    np.testing.assert_array_equal(got.numpy().view(np.uint32), want.view(np.uint32))
    with pytest.raises(ValueError, match="f32 stack"):
        mkb_ws._preshape_f32(t.to(torch.bfloat16))


def _operands_world(monkeypatch, derived: dict):
    """operands()'s inputs on CPU: one program layer whose norms / bias are the stacks `norms` / `ep_bias`, plus
    the `derived` mkb_layout groups."""
    from vllm_torchtpu.layers.adapter import mkb_layout
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    ns = types.SimpleNamespace
    md = ns(seq_lens="sl", block_tables="bt", query_start_loc="cu")
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: ns(attn_metadata={"L4": md}))
    stacks = {g: torch.zeros(1) for g in ("oproj_w", "oproj_s", "ep_bias", "sh_gu_s", "sh_dn_s", "ep_gate",
                                          "sh_gu_w", "sh_dn_w", "qkv_w", "qkv_s")}
    stacks.update(derived)
    monkeypatch.setattr(mkb_layout, "_STACKS", stacks)
    monkeypatch.setattr(mkb_layout, "tp_operands", lambda routed: ("tw1", "ts1", "tw2", "ts2"))
    monkeypatch.setattr(norm_hoist, "_STACKS", {"qk": torch.zeros(1), "nw": torch.zeros(2)})
    attn = ns(kv_cache=ns(prefix="L4", kv_cache="kv"), index_cache=ns(kv_cache="idx"),
              scale_cache=ns(kv_cache="sc"))
    attn.__dict__[norm_hoist._ROW] = {norm_hoist.QK_TABLE: ("qk", 0)}
    post = ns()
    post.__dict__[norm_hoist._ROW] = {norm_hoist._WEIGHT: ("nw", 0)}
    ly = ns(self_attn=attn, post_attention_layernorm=post,
            block_sparse_moe=ns(experts=ns(routed_experts="routed")))
    plan = ns(ws_cfg={"first": 0, "moe": "tp"})
    step = {"p": {nm: nm for nm in mb.C32_PLAN_OUT}}
    args = mkb_ws.operands(ns(layers=[ly]), plan, step, "qkv0", "res0")
    names = mb.C32_PLAN_OUT + mkb_ws.ws_args("tp")
    return dict(zip(names, args, strict=True)), stacks, norm_hoist._STACKS


def test_operands_take_the_preshaped_f32_stacks(monkeypatch):
    pre_n, pre_b = torch.zeros(3, 1, 4), torch.zeros(5, 1, 2)
    ops, _, _ = _operands_world(monkeypatch, {mkb_ws.PRESHAPE_GROUP.format("norms"): pre_n,
                                              mkb_ws.PRESHAPE_GROUP.format("bias"): pre_b})
    assert ops["norms"] is pre_n and ops["bias"] is pre_b
    # without the groups (flag off) the stacks themselves
    ops, stacks, norm_stacks = _operands_world(monkeypatch, {})
    assert ops["norms"] is norm_stacks["nw"] and ops["bias"] is stacks["ep_bias"]


def test_aux_copy_reports_no_stacked_views(monkeypatch):
    from vllm_torchtpu.models.minimax_m3 import model as model_mod

    monkeypatch.setattr(model_mod.envs, "TPU_MINIMAX_M3_MK_WS_AUX_COPY", True, raising=False)
    picked = []
    monkeypatch.setattr(model_mod.mkb_backbone, "pick", lambda *a: picked.append(a))
    assert MiniMaxM3Model.stacked_aux_hidden_states(types.SimpleNamespace(), 32) == 0
    assert not picked
