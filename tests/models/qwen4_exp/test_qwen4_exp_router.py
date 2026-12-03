# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the Qwen4Exp sort-free MoE router adapter."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from transformers import Qwen4ExpTextConfig
from vllm.config import (
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.platforms import current_platform

from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config
from vllm_torchtpu.models.qwen4_exp.adapter import router as router_adapter
from vllm_torchtpu.models.qwen4_exp.adapter.router import (
    _softmax_topk_jax,
    softmax_topk,
)
from vllm_torchtpu.models.qwen4_exp.layers import moe as moe_layer_mod


def _reference_softmax_topk(
    router_logits: torch.Tensor, *, k: int, renormalize: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = router_logits.float().softmax(dim=-1)
    weights, ids = torch.topk(scores, k=k, dim=-1)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights, ids.to(torch.int32)


def _patch_jax_op_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Routes `_softmax_topk_op` to `_softmax_topk_jax` for CPU numeric checks."""

    def _cpu_op(
        router_logits: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = jnp.bfloat16 if router_logits.dtype == torch.bfloat16 else jnp.float32
        arr = jnp.asarray(router_logits.detach().float().numpy(), dtype=dtype)
        weights, ids = _softmax_topk_jax(arr, k)
        return (
            torch.from_numpy(np.asarray(weights).copy()),
            torch.from_numpy(np.asarray(ids).copy()),
        )

    monkeypatch.setattr(router_adapter, "_softmax_topk_op", _cpu_op)


def _assert_valid_topk_outputs(
    weights: torch.Tensor,
    ids: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    k: int,
    renormalize: bool,
    atol: float = 1e-6,
) -> None:
    tokens, experts = router_logits.shape
    assert weights.shape == (tokens, k)
    assert weights.dtype == torch.float32
    assert ids.shape == (tokens, k)
    assert ids.dtype == torch.int32
    assert ((ids >= 0) & (ids < experts)).all()
    assert all(len(set(row.tolist())) == k for row in ids)

    ref_scores = router_logits.float().softmax(dim=-1)
    ref_w, _ = _reference_softmax_topk(router_logits, k=k, renormalize=renormalize)
    torch.testing.assert_close(weights, ref_w, rtol=atol, atol=atol)

    gathered = torch.gather(ref_scores, 1, ids.long())
    if renormalize:
        gathered = gathered / gathered.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(
            weights.sum(dim=-1), torch.ones(tokens), rtol=atol, atol=atol
        )
    torch.testing.assert_close(gathered, weights, rtol=atol, atol=atol)


@pytest.mark.parametrize("tokens", [1, 8, 16, 17, 64, 512, 1000])
def test_softmax_topk_jax_matches_torch_topk(tokens: int) -> None:
    """JAX router_topk agrees with float32 softmax + torch.topk on real rows."""
    experts, k = 512, 10
    rng = np.random.default_rng(1000 + tokens)
    logits_t = torch.from_numpy(
        rng.standard_normal((tokens, experts), dtype=np.float32)
    )
    logits_bf16 = logits_t.to(torch.bfloat16)

    got_w_j, got_i_j = _softmax_topk_jax(
        jnp.asarray(logits_bf16.float().numpy(), jnp.bfloat16), k
    )
    _assert_valid_topk_outputs(
        torch.from_numpy(np.asarray(got_w_j).copy()),
        torch.from_numpy(np.asarray(got_i_j).copy()),
        logits_bf16,
        k=k,
        renormalize=False,
    )

    # Without ties on float32 inputs, expert indices agree bit-for-bit.
    got_w_f32, got_i_f32 = _softmax_topk_jax(jnp.asarray(logits_t.numpy()), k)
    ref_w_f32, ref_i_f32 = _reference_softmax_topk(logits_t, k=k, renormalize=False)
    np.testing.assert_array_equal(np.asarray(got_i_f32), ref_i_f32.numpy())
    np.testing.assert_allclose(
        np.asarray(got_w_f32), ref_w_f32.numpy(), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize(("experts", "k"), [(16, 1), (16, 16)])
def test_softmax_topk_handles_k_boundaries(
    monkeypatch: pytest.MonkeyPatch, experts: int, k: int
) -> None:
    """Extreme k=1 and k=num_experts produce valid sorted weights and distinct ids."""
    _patch_jax_op_on_cpu(monkeypatch)
    rng = np.random.default_rng(200 + k)
    logits = torch.from_numpy(rng.standard_normal((5, experts), dtype=np.float32))
    got_w, got_i = softmax_topk(logits, k=k, renormalize=True)
    _assert_valid_topk_outputs(got_w, got_i, logits, k=k, renormalize=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("renormalize", [False, True])
def test_softmax_topk_renormalize_matches_reference(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, renormalize: bool
) -> None:
    """Public softmax_topk applies float32 softmax, top-k, and renormalization."""
    _patch_jax_op_on_cpu(monkeypatch)
    rng = np.random.default_rng(42)
    logits = torch.from_numpy(rng.standard_normal((17, 512), dtype=np.float32)).to(
        dtype
    )
    got_w, got_i = softmax_topk(logits, k=10, renormalize=renormalize)
    _assert_valid_topk_outputs(got_w, got_i, logits, k=10, renormalize=renormalize)


def test_softmax_topk_jax_breaks_ties_to_lowest_expert_id() -> None:
    """Identical router logits resolve ties to the lowest expert index."""
    experts, k = 32, 4
    logits = np.zeros((2, experts), dtype=np.float32)
    tied = [3, 9, 14, 21, 28]
    logits[0, tied] = 2.0
    # Row 1 has all equal scores; lowest k experts [0, 1, 2, 3] must win.
    got_w, got_i = _softmax_topk_jax(jnp.asarray(logits), k)
    np.testing.assert_array_equal(np.asarray(got_i)[0], np.array([3, 9, 14, 21]))
    np.testing.assert_array_equal(np.asarray(got_i)[1], np.array([0, 1, 2, 3]))
    assert np.isfinite(np.asarray(got_w)).all()


@pytest.mark.parametrize("renormalize", [False, True])
def test_softmax_topk_handles_masked_and_poisoned_rows(
    monkeypatch: pytest.MonkeyPatch, renormalize: bool
) -> None:
    """Masked -inf experts never win over finite ones; poisoned rows stay NaN."""
    _patch_jax_op_on_cpu(monkeypatch)
    experts, k = 32, 4
    logits = torch.full((3, experts), float("-inf"), dtype=torch.float32)
    logits[0, 16:] = torch.arange(16, dtype=torch.float32) * 0.1
    logits[2, :] = float("nan")

    got_w, got_i = softmax_topk(logits, k=k, renormalize=renormalize)

    assert (got_i[0] >= 16).all()
    assert torch.isfinite(got_w[0]).all()
    assert torch.isnan(got_w[1:]).all()
    assert all(row.tolist() == list(range(k)) for row in got_i[1:])


@pytest.mark.usefixtures("cpu_model_tests")
@pytest.mark.parametrize("renormalize", [False, True])
def test_moe_block_routes_via_softmax_topk(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    renormalize: bool,
) -> None:
    """Qwen4ExpSparseMoeBlock.forward routes gate logits through softmax_topk."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")
    _patch_jax_op_on_cpu(monkeypatch)

    text_cfg = Qwen4ExpTextConfig(
        vocab_size=32,
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        num_experts=8,
        num_experts_per_tok=3,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        norm_topk_prob=renormalize,
    )
    model_cfg = cast(
        "ModelConfig",
        SimpleNamespace(
            hf_text_config=text_cfg,
            hf_config=text_cfg,
            dtype=torch.bfloat16,
            max_model_len=128,
        ),
    )
    quant_cfg = VllmFp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }
    )
    vllm_cfg = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=1, enable_expert_parallel=True
        ),
        device_config=DeviceConfig(device="cpu"),
        quant_config=quant_cfg,
    )
    vllm_cfg.model_config = model_cfg
    quant_cfg.vllm_config = vllm_cfg
    quant_cfg.ignored_layers = [
        "model.layers.0.mlp.shared_expert.gate_up_proj",
        "model.layers.0.mlp.shared_expert.down_proj",
    ]

    recorded: dict[str, torch.Tensor] = {}

    def _fake_moe(
        *,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        **_: object,
    ) -> torch.Tensor:
        recorded["topk_weights"] = topk_weights
        recorded["topk_ids"] = topk_ids
        return torch.zeros_like(hidden_states)

    monkeypatch.setattr(
        moe_layer_mod,
        "build_mesh",
        lambda axis_name: SimpleNamespace(axis_names=(axis_name,), size=1),
    )
    monkeypatch.setattr(moe_layer_mod, "build_moe", lambda **_: (_fake_moe, True))

    with set_current_vllm_config(vllm_cfg):
        block = moe_layer_mod.Qwen4ExpSparseMoeBlock(
            vllm_cfg, prefix="model.layers.0.mlp"
        )
    gen = torch.Generator().manual_seed(7)
    block.gate.to(torch.bfloat16)
    gate_weight = block.gate.weight
    assert isinstance(gate_weight, torch.Tensor)
    with torch.no_grad():
        gate_weight.copy_(
            torch.randn(8, 128, generator=gen, dtype=torch.float32) * 0.05
        )
    block.shared_expert_gate.to(torch.bfloat16)
    assert block.shared_expert is not None
    block.shared_expert.to(torch.bfloat16)
    for linear in (
        block.shared_expert.gate_up_proj,
        block.shared_expert.down_proj,
        block.shared_expert_gate,
    ):
        linear.quant_method.process_weights_after_loading(linear)

    x = torch.randn(2, 4, 128, generator=gen, dtype=torch.bfloat16)
    with torch.no_grad():
        out = block(x)
        router_logits, _ = block.gate(x.view(-1, 128))

    ref_w, ref_i = _reference_softmax_topk(router_logits, k=3, renormalize=renormalize)
    assert out.shape == (2, 4, 128)
    assert out.dtype == torch.bfloat16
    assert recorded["topk_ids"].dtype == torch.int32
    assert torch.equal(recorded["topk_ids"], ref_i)
    assert recorded["topk_weights"].dtype == torch.bfloat16
    torch.testing.assert_close(
        recorded["topk_weights"], ref_w.to(torch.bfloat16), rtol=1e-2, atol=1e-2
    )


@pytest.mark.usefixtures("cpu_model_tests")
@pytest.mark.parametrize("renormalize", [False, True])
def test_softmax_topk_traces_with_symbolic_fake_tensors(renormalize: bool) -> None:
    """Static jax_op registration traces cleanly under symbolic FakeTensorMode."""
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        num_tokens = shape_env.create_unbacked_symint()
        router_logits = torch.empty((num_tokens, 512), dtype=torch.bfloat16)
        weights, ids = softmax_topk(router_logits, k=10, renormalize=renormalize)
        assert weights.shape == (num_tokens, 10)
        assert weights.dtype == torch.float32
        assert ids.shape == (num_tokens, 10)
        assert ids.dtype == torch.int32


def test_softmax_topk_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match=r"\[tokens, experts\]"):
        softmax_topk(torch.empty(4, 8, 512), k=10, renormalize=True)
    with pytest.raises(ValueError, match="tokens >= 1"):
        softmax_topk(torch.empty(0, 16), k=4, renormalize=True)
    with pytest.raises(ValueError, match="k must be in"):
        softmax_topk(torch.empty(4, 16), k=0, renormalize=True)
    with pytest.raises(ValueError, match="k must be in"):
        softmax_topk(torch.empty(4, 16), k=17, renormalize=True)


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [1, 1000])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("renormalize", [False, True])
def test_softmax_topk_compiles_on_tpu(
    tokens: int, dtype: torch.dtype, renormalize: bool
) -> None:
    """Compiled TPU path matches reference softmax + top-k weights."""
    device = torch.device("tpu")
    gen = torch.Generator().manual_seed(0)
    logits_cpu = torch.randn(tokens, 512, dtype=torch.float32, generator=gen) * 0.5
    logits_cpu = logits_cpu.to(dtype)
    logits = logits_cpu.to(device)
    compiled = torch.compile(softmax_topk, backend="tpu", fullgraph=True)
    got_w, got_i = compiled(logits, k=10, renormalize=renormalize)
    got_w_cpu = got_w.cpu()
    got_i_cpu = got_i.cpu()
    _assert_valid_topk_outputs(
        got_w_cpu, got_i_cpu, logits_cpu, k=10, renormalize=renormalize, atol=1e-5
    )
    if dtype == torch.float32:
        _, ref_i = _reference_softmax_topk(logits_cpu, k=10, renormalize=renormalize)
        assert torch.equal(got_i_cpu, ref_i)
