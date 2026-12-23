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


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("shape", [(57, 768), (60, 1536), (57, 6144)])
def test_preshape_is_r3(dtype, shape):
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
    with pytest.raises(ValueError, match="f32 stack"):
        mkb_ws._preshape(torch.zeros(4, 128))


def test_aux_copy_reports_no_stacked_views(monkeypatch):
    from vllm_torchtpu.models.minimax_m3 import model as model_mod

    monkeypatch.setattr(model_mod.envs, "TPU_MINIMAX_M3_MK_WS_AUX_COPY", True, raising=False)
    picked = []
    monkeypatch.setattr(model_mod.mkb_backbone, "pick", lambda *a: picked.append(a))
    assert MiniMaxM3Model.stacked_aux_hidden_states(types.SimpleNamespace(), 32) == 0
    assert not picked
