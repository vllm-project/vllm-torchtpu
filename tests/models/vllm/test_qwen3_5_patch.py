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
"""Unit tests for Qwen3.5 attention-to-MoE collective overlap."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
)
from vllm.model_executor.models.qwen3_next import Qwen3NextDecoderLayer

from tests.tp_collective_test_utils import TPCollectiveMock
from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.layers.adapter import dense_sequence_parallel
from vllm_torchtpu.models.vllm import qwen3_5_patch


class _CpuRMSNorm(Qwen3_5RMSNorm):
    """Qwen3_5RMSNorm using PyTorch-native implementation for CPU tests."""

    def dispatch_forward(self, compile_native: bool = False):
        return self.forward_native


def test_maybe_patch_waits_for_model_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies patch registration returns and class method patching."""
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", False)
    assert qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(None) is None

    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", False)
    assert qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(None) is False

    cfg_dense = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="qwen3_5_text")
    )
    assert qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(cfg_dense) is False

    cfg_moe = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text")
    )
    orig_init = Qwen3_5DecoderLayer.__init__
    had_fwd = "forward" in Qwen3_5DecoderLayer.__dict__
    orig_fwd = Qwen3_5DecoderLayer.forward
    try:
        assert qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(cfg_moe) is None
        assert Qwen3_5DecoderLayer.__init__ is qwen3_5_patch._patched_init
        assert Qwen3_5DecoderLayer.forward is qwen3_5_patch._overlap_forward
    finally:
        Qwen3_5DecoderLayer.__init__ = orig_init
        if had_fwd:
            Qwen3_5DecoderLayer.forward = orig_fwd
        else:
            del Qwen3_5DecoderLayer.forward


def test_maybe_patch_rejects_fused_ep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ValueError when USE_MOE_FUSED_EP_KERNEL=True."""
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", True)
    cfg_moe = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text")
    )
    with pytest.raises(ValueError, match="USE_MOE_FUSED_EP_KERNEL=False"):
        qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(cfg_moe)


def test_maybe_patch_rejects_routing_moe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ValueError when TPU_USE_ROUTING_MOE=True."""
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", False)
    monkeypatch.setattr(envs, "TPU_USE_ROUTING_MOE", True)
    cfg_moe = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text")
    )
    with pytest.raises(ValueError, match="TPU_USE_ROUTING_MOE=False"):
        qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(cfg_moe)


def test_maybe_patch_rejects_sequence_parallel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ValueError when TPU_MOE_SEQUENCE_PARALLEL=True, leaving class unpatched."""
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", False)
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", True)
    cfg_moe = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text")
    )
    with pytest.raises(ValueError, match="TPU_MOE_SEQUENCE_PARALLEL=False"):
        qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(cfg_moe)
    assert Qwen3_5DecoderLayer.__init__ is qwen3_5_patch._orig_init
    assert "forward" not in Qwen3_5DecoderLayer.__dict__


@pytest.mark.parametrize(
    ("hidden_size", "tp_size", "element_size", "expected"),
    [
        (4096, 8, 2, 8192),
        (4096, 2, 2, 2048),
        (8192, 8, 2, 4096),
    ],
)
def test_overlap_min_tokens(
    hidden_size: int,
    tp_size: int,
    element_size: int,
    expected: int,
) -> None:
    """Verifies token threshold derivation from 8 MiB per-chip activation floor."""
    assert (
        qwen3_5_patch._overlap_min_tokens(hidden_size, tp_size, element_size)
        == expected
    )


def test_configure_layer() -> None:
    """Layer configuration sets expected flags and gate."""
    # Full attention
    layer = SimpleNamespace(use_attn_reduce_scatter_for_moe=False)
    proj = SimpleNamespace(reduce_results=True)
    dummy_gate = object()
    moe_config = SimpleNamespace(skip_final_all_reduce=False)
    layer.self_attn = SimpleNamespace(o_proj=proj)
    layer.linear_attn = None
    layer.layer_type = "full_attention"
    layer.mlp = SimpleNamespace(
        tp_size=2,
        replicate_shared_expert=False,
        experts=SimpleNamespace(gate=dummy_gate, moe_config=moe_config),
    )
    qwen3_5_patch._configure_layer(layer)
    assert proj.reduce_results is False
    assert layer.mlp.experts.gate is None
    assert moe_config.skip_final_all_reduce is True

    # Linear attention
    proj_lin = SimpleNamespace(reduce_results=True)
    layer.layer_type = "linear_attention"
    layer.linear_attn = SimpleNamespace(out_proj=proj_lin)
    layer.self_attn = None
    qwen3_5_patch._configure_layer(layer)
    assert proj_lin.reduce_results is False

    # TP=1 raises ValueError
    layer.mlp.tp_size = 1
    with pytest.raises(ValueError, match="TP > 1"):
        qwen3_5_patch._configure_layer(layer)
    layer.mlp.tp_size = 2

    # Sequence-parallel MoE raises ValueError
    layer.use_attn_reduce_scatter_for_moe = True
    with pytest.raises(ValueError, match="sequence-parallel MoE"):
        qwen3_5_patch._configure_layer(layer)
    layer.use_attn_reduce_scatter_for_moe = False

    # Replicate shared expert raises ValueError
    layer.mlp.replicate_shared_expert = True
    with pytest.raises(ValueError, match="replicate_shared_expert"):
        qwen3_5_patch._configure_layer(layer)


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("tp", [2, 8])
@pytest.mark.parametrize("with_residual", [True, False])
@pytest.mark.parametrize("layer_scale", [False, True])
@pytest.mark.parametrize("layer_type", ["full_attention", "linear_attention"])
def test_forward_matches_upstream(
    monkeypatch: pytest.MonkeyPatch,
    overlap: bool,
    tp: int,
    with_residual: bool,
    layer_scale: bool,
    layer_type: str,
) -> None:
    """Multi-rank test verifying forward output equivalence against upstream."""
    monkeypatch.setattr(qwen3_5_patch, "_MIN_PER_CHIP_SIZE_MB", 0 if overlap else 1024)
    torch.manual_seed(42)
    n = 16
    d = 64
    x = torch.randn(n, d, dtype=torch.float32)
    res = torch.randn(n, d, dtype=torch.float32) if with_residual else None
    pos = torch.arange(n)

    input_norm = _CpuRMSNorm(d)
    post_norm = _CpuRMSNorm(d)
    gate_linear = nn.Linear(d, 8, bias=False)

    def gate(h: torch.Tensor) -> tuple[torch.Tensor, None]:
        return gate_linear(h), None

    attn_projs = [nn.Linear(d, d, bias=False) for _ in range(tp)]
    expert_projs = [nn.Linear(d, d, bias=False) for _ in range(tp)]

    attn_ls = torch.tensor([0.1])
    ffn_ls = torch.tensor([0.2])

    # Upstream layer reference
    up_layer = Qwen3NextDecoderLayer.__new__(Qwen3NextDecoderLayer)
    nn.Module.__init__(up_layer)
    up_layer.input_layernorm = input_norm
    up_layer.post_attention_layernorm = post_norm
    up_layer.use_attn_reduce_scatter_for_moe = False
    up_layer.layer_type = layer_type
    up_layer.layer_scale = layer_scale
    if layer_scale:
        up_layer.attn_layer_scale = attn_ls
        up_layer.ffn_layer_scale = ffn_ls
    if layer_type == "linear_attention":
        up_layer.linear_attn = lambda hidden_states: sum(
            p(hidden_states) for p in attn_projs
        )
        up_layer.self_attn = None
    else:
        up_layer.self_attn = lambda hidden_states, positions: sum(
            p(hidden_states) for p in attn_projs
        )
        up_layer.linear_attn = None
    up_layer.mlp = lambda h: sum(
        ep(h) * (gate(h)[0].sum(-1, keepdim=True) * 0.01 + 1.0) for ep in expert_projs
    )

    up_out, up_res = Qwen3NextDecoderLayer.forward(
        up_layer, x.clone(), res.clone() if res is not None else None, pos
    )

    # Overlap ranks simulation
    mock = TPCollectiveMock(tp)
    monkeypatch.setattr(
        qwen3_5_patch,
        "tensor_model_parallel_reduce_scatter",
        mock.reduce_scatter,
    )
    monkeypatch.setattr(
        dense_sequence_parallel, "tensor_model_parallel_all_gather", mock.all_gather
    )
    monkeypatch.setattr(
        qwen3_5_patch, "tensor_model_parallel_all_reduce", mock.all_reduce
    )

    rank_outs: list[torch.Tensor | None] = [None] * tp
    rank_residuals: list[torch.Tensor | None] = [None] * tp
    errors: list[Exception | None] = [None] * tp

    def worker(rank: int) -> None:
        try:
            mock.rank.value = rank
            rank_layer = SimpleNamespace()
            rank_layer.uses_sharded_residual = False
            rank_layer.input_layernorm = input_norm
            rank_layer.post_attention_layernorm = post_norm
            rank_layer.layer_type = layer_type
            rank_layer.layer_scale = layer_scale
            if layer_scale:
                rank_layer.attn_layer_scale = attn_ls
                rank_layer.ffn_layer_scale = ffn_ls
            if layer_type == "linear_attention":
                rank_layer.linear_attn = lambda hidden_states: attn_projs[rank](
                    hidden_states
                )
                rank_layer.self_attn = None
            else:
                rank_layer.self_attn = lambda hidden_states, positions: attn_projs[
                    rank
                ](hidden_states)
                rank_layer.linear_attn = None
            rank_layer.mlp = SimpleNamespace(
                tp_size=tp,
                gate=gate,
                experts=lambda hidden_states, router_logits: (
                    expert_projs[rank](hidden_states)
                    * (router_logits.sum(-1, keepdim=True) * 0.01 + 1.0)
                ),
            )

            x_in = x.clone()
            input_residual = res.clone() if res is not None else None
            out, ret_res = qwen3_5_patch._overlap_forward(
                rank_layer, x_in, input_residual, pos
            )
            rank_outs[rank] = out
            rank_residuals[rank] = ret_res
            assert ret_res is not None
            if overlap and not with_residual:
                assert ret_res is x_in
        except Exception as e:
            errors[rank] = e
            mock.barrier.abort()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    if any(errors):
        raise next(e for e in errors if e is not None)

    first_rank_out = rank_outs[0]
    assert first_rank_out is not None
    for r in range(tp):
        out_r = rank_outs[r]
        res_r = rank_residuals[r]
        assert out_r is not None
        assert res_r is not None
        assert torch.allclose(out_r + res_r, up_out + up_res, atol=1e-5)
        assert torch.allclose(out_r, first_rank_out, atol=1e-6)


def test_overlap_disabled_when_compiling_outside_shape_variants_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compiling outside shape_variants.warmup() skips the token-count branch."""

    monkeypatch.setattr(qwen3_5_patch, "_MIN_PER_CHIP_SIZE_MB", 0)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    calls: list[str] = []
    monkeypatch.setattr(
        qwen3_5_patch,
        "tensor_model_parallel_reduce_scatter",
        lambda x, dim=0: (calls.append("rs"), x)[1],
    )
    monkeypatch.setattr(
        dense_sequence_parallel,
        "tensor_model_parallel_all_gather",
        lambda x, dim=0: (calls.append("ag"), x)[1],
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "tensor_model_parallel_all_reduce",
        lambda x: (calls.append("ar"), x)[1],
    )

    d = 16
    layer = SimpleNamespace(
        uses_sharded_residual=False,
        input_layernorm=_CpuRMSNorm(d),
        post_attention_layernorm=_CpuRMSNorm(d),
        layer_type="full_attention",
        layer_scale=False,
        self_attn=lambda hidden_states, positions: hidden_states,
        linear_attn=None,
        mlp=SimpleNamespace(
            tp_size=2,
            gate=lambda h: (torch.zeros((h.shape[0], 4)), None),
            experts=lambda hidden_states, router_logits: hidden_states,
        ),
    )

    x = torch.ones((16, d), dtype=torch.float32)
    out, res = qwen3_5_patch._overlap_forward(layer, x, None, torch.arange(16))
    assert out.shape == (16, d)
    assert res is not None
    assert calls == ["ar", "ar"]

    calls.clear()
    with shape_variants.warmup():
        qwen3_5_patch._overlap_forward(layer, x, None, torch.arange(16))
    assert calls == ["rs", "ag", "ag", "ar"]


def test_patched_init_configures_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """_patched_init runs _orig_init and configures layer attributes."""
    init_calls: list[tuple[object, str, str]] = []

    def fake_orig_init(
        self: Qwen3_5DecoderLayer,
        vllm_config: object,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        init_calls.append((vllm_config, layer_type, prefix))
        self.use_attn_reduce_scatter_for_moe = False
        self.layer_type = layer_type
        self.self_attn = SimpleNamespace(o_proj=SimpleNamespace(reduce_results=True))
        self.linear_attn = None
        self.mlp = SimpleNamespace(
            tp_size=2,
            replicate_shared_expert=False,
            experts=SimpleNamespace(
                gate=object(),
                moe_config=SimpleNamespace(skip_final_all_reduce=False),
            ),
        )

    monkeypatch.setattr(qwen3_5_patch, "_orig_init", fake_orig_init)
    dummy_layer = SimpleNamespace()
    qwen3_5_patch._patched_init(
        dummy_layer,  # type: ignore[arg-type]
        "cfg",
        "full_attention",
        prefix="model.layers.0",
    )
    assert init_calls == [("cfg", "full_attention", "model.layers.0")]
    assert dummy_layer.self_attn.o_proj.reduce_results is False
    assert dummy_layer.mlp.experts.gate is None
    assert dummy_layer.mlp.experts.moe_config.skip_final_all_reduce is True


def test_overlap_forward_collective_schedule_by_token_regime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default 8 MiB floor dispatches < min_tokens to AR and >= min_tokens to RS+AG."""
    calls: list[str] = []
    gate_rows: list[int] = []
    tp_size = 2
    d = 4096  # min_tokens = (8 * 1024 * 1024 * 2) // (4096 * 2) = 2048
    monkeypatch.setattr(
        qwen3_5_patch,
        "tensor_model_parallel_reduce_scatter",
        lambda x, dim=0: (calls.append("rs"), x[: x.shape[0] // tp_size])[1],
    )
    monkeypatch.setattr(
        dense_sequence_parallel,
        "tensor_model_parallel_all_gather",
        lambda x, dim=0: (calls.append("ag"), torch.cat([x] * tp_size, dim=0))[1],
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "tensor_model_parallel_all_reduce",
        lambda x: (calls.append("ar"), x)[1],
    )
    norm = _CpuRMSNorm(d).to(torch.bfloat16)
    layer = SimpleNamespace(
        uses_sharded_residual=False,
        input_layernorm=norm,
        post_attention_layernorm=norm,
        layer_type="full_attention",
        layer_scale=False,
        self_attn=lambda hidden_states, positions: hidden_states,
        linear_attn=None,
        mlp=SimpleNamespace(
            tp_size=tp_size,
            gate=lambda h: (
                gate_rows.append(h.shape[0]),
                torch.zeros((h.shape[0], 4), dtype=h.dtype),
                None,
            )[1:],
            experts=lambda hidden_states, router_logits: hidden_states,
        ),
    )

    x_small = torch.ones((2047, d), dtype=torch.bfloat16)
    qwen3_5_patch._overlap_forward(layer, x_small, None, torch.arange(2047))
    assert calls == ["ar", "ar"]
    assert gate_rows == [2047]

    calls.clear()
    gate_rows.clear()
    x_large = torch.ones((2048, d), dtype=torch.bfloat16)
    qwen3_5_patch._overlap_forward(layer, x_large, None, torch.arange(2048))
    assert calls == ["rs", "ag", "ag", "ar"]
    assert gate_rows == [1024]


def test_overlap_forward_narrows_padded_all_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Padded all_gather outputs are narrowed to num_tokens before experts run."""
    monkeypatch.setattr(qwen3_5_patch, "_MIN_PER_CHIP_SIZE_MB", 0)
    monkeypatch.setattr(
        qwen3_5_patch,
        "tensor_model_parallel_reduce_scatter",
        lambda x, dim=0: x[:4],
    )
    monkeypatch.setattr(
        dense_sequence_parallel,
        "tensor_model_parallel_all_gather",
        lambda x, dim=0: torch.cat([x, x], dim=0),  # 8 rows > num_tokens=6
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "tensor_model_parallel_all_reduce",
        lambda x: x,
    )
    seen_shapes: list[tuple[torch.Size, torch.Size]] = []
    d = 16
    layer = SimpleNamespace(
        uses_sharded_residual=False,
        input_layernorm=_CpuRMSNorm(d),
        post_attention_layernorm=_CpuRMSNorm(d),
        layer_type="full_attention",
        layer_scale=False,
        self_attn=lambda hidden_states, positions: hidden_states,
        linear_attn=None,
        mlp=SimpleNamespace(
            tp_size=2,
            gate=lambda h: (torch.zeros((h.shape[0], 4)), None),
            experts=lambda hidden_states, router_logits: (
                seen_shapes.append((hidden_states.shape, router_logits.shape)),
                hidden_states,
            )[1],
        ),
    )
    x = torch.ones((6, d), dtype=torch.float32)
    out, _ = qwen3_5_patch._overlap_forward(layer, x, None, torch.arange(6))
    assert seen_shapes == [(torch.Size([6, d]), torch.Size([6, 4]))]
    assert out.shape == (6, d)


def test_maybe_patch_routing_moe_unreduced_optin_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TPU_ROUTING_MOE_UNREDUCED=1 allows TPU_USE_ROUTING_MOE with overlap and
    validates TPU_SUBGROUP_REDUCE_SCATTER dependency."""
    cfg_moe = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text")
    )
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", False)
    monkeypatch.setattr(envs, "TPU_ROUTING_MOE_UNREDUCED", True)
    with pytest.raises(ValueError, match="TPU_ATTN_MOE_OVERLAP=True"):
        qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(cfg_moe)

    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", False)
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", False)
    monkeypatch.setattr(envs, "TPU_USE_ROUTING_MOE", False)
    with pytest.raises(ValueError, match="TPU_USE_ROUTING_MOE=True"):
        qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(cfg_moe)

    monkeypatch.setattr(envs, "TPU_USE_ROUTING_MOE", True)
    monkeypatch.setattr(envs, "TPU_SUBGROUP_REDUCE_SCATTER", True)
    monkeypatch.setattr(envs, "TPU_ROUTING_MOE_UNREDUCED", False)
    with pytest.raises(ValueError, match="TPU_USE_ROUTING_MOE=False"):
        qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(cfg_moe)

    monkeypatch.setattr(envs, "TPU_ROUTING_MOE_UNREDUCED", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER", False)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_SHARDED_RESIDUAL", False)
    monkeypatch.setattr(Qwen3_5DecoderLayer, "__init__", qwen3_5_patch._orig_init)
    orig_has_forward = "forward" in Qwen3_5DecoderLayer.__dict__
    orig_forward = Qwen3_5DecoderLayer.__dict__.get("forward")
    try:
        assert qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(cfg_moe) is None
    finally:
        if orig_has_forward:
            Qwen3_5DecoderLayer.forward = orig_forward
        elif "forward" in Qwen3_5DecoderLayer.__dict__:
            delattr(Qwen3_5DecoderLayer, "forward")

    moe_config = SimpleNamespace(skip_final_all_reduce=False)
    routed_experts = SimpleNamespace()
    experts = SimpleNamespace(
        gate=object(), moe_config=moe_config, routed_experts=routed_experts
    )
    layer = SimpleNamespace(
        layer_type="full_attention",
        use_attn_reduce_scatter_for_moe=False,
        self_attn=SimpleNamespace(o_proj=SimpleNamespace(reduce_results=True)),
        mlp=SimpleNamespace(tp_size=8, replicate_shared_expert=False, experts=experts),
    )
    qwen3_5_patch._configure_layer(layer)
    assert experts.gate is None
    assert moe_config.skip_final_all_reduce is True
    assert routed_experts._tpu_routing_moe_unreduced_overlap is True


def test_overlap_min_tokens_pallas_3d_bf16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "TPU_SGRS_MODE", "pallas_3d_bf16")
    assert qwen3_5_patch._overlap_min_tokens(4096, 8, 2) == 2048


def test_overlap_min_tokens_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """a2a_* defaults to 2048; TPU_ATTN_MOE_OVERLAP_MIN_TOKENS overrides (>512)."""
    assert qwen3_5_patch._overlap_min_tokens(8192, 32, 2) == 16384
    monkeypatch.setattr(envs, "TPU_SGRS_MODE", "a2a_int8_e8m0_pallas")
    assert qwen3_5_patch._overlap_min_tokens(8192, 32, 2) == 2048
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_MIN_TOKENS", 1024)
    assert qwen3_5_patch._overlap_min_tokens(8192, 32, 2) == 1024
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_MIN_TOKENS", 512)
    with pytest.raises(ValueError, match="> 512"):
        qwen3_5_patch._overlap_min_tokens(8192, 32, 2)


@pytest.mark.parametrize("sharded_residual", [False, True])
def test_p13c_fp8_ag_with_routing_moe_unreduced_modes(
    monkeypatch: pytest.MonkeyPatch,
    sharded_residual: bool,
) -> None:
    """Supports Phase 1a (sharded_residual=False: FP8 AG_h + MoE AR) and
    Phase 1b (sharded_residual=True: full sharded residual + RS + FP8 AG)."""
    from vllm.model_executor.models.qwen3_5 import Qwen3_5Model

    cfg_moe = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text")
    )
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    monkeypatch.setattr(envs, "TPU_USE_ROUTING_MOE", True)
    monkeypatch.setattr(envs, "TPU_ROUTING_MOE_UNREDUCED", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_SHARDED_RESIDUAL", sharded_residual)
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", False)
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", False)
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)

    orig_init = Qwen3_5DecoderLayer.__init__
    had_fwd = "forward" in Qwen3_5DecoderLayer.__dict__
    orig_fwd = Qwen3_5DecoderLayer.__dict__.get("forward")
    had_model_init = "__init__" in Qwen3_5Model.__dict__
    orig_model_init = Qwen3_5Model.__dict__.get("__init__")
    had_model_fwd = "forward" in Qwen3_5Model.__dict__
    orig_model_fwd = Qwen3_5Model.__dict__.get("forward")
    try:
        assert qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(cfg_moe) is None
        if sharded_residual:
            assert Qwen3_5Model.__init__ is qwen3_5_patch._patched_model_init
            assert Qwen3_5Model.forward is qwen3_5_patch._overlap_model_forward
        else:
            assert Qwen3_5Model.__init__ is not qwen3_5_patch._patched_model_init
            assert Qwen3_5Model.forward is not qwen3_5_patch._overlap_model_forward
    finally:
        Qwen3_5DecoderLayer.__init__ = orig_init
        if had_fwd:
            Qwen3_5DecoderLayer.forward = orig_fwd
        elif "forward" in Qwen3_5DecoderLayer.__dict__:
            delattr(Qwen3_5DecoderLayer, "forward")
        if had_model_init:
            Qwen3_5Model.__init__ = orig_model_init
        elif "__init__" in Qwen3_5Model.__dict__:
            delattr(Qwen3_5Model, "__init__")
        if had_model_fwd:
            Qwen3_5Model.forward = orig_model_fwd
        elif "forward" in Qwen3_5Model.__dict__:
            delattr(Qwen3_5Model, "forward")

    events: list[str] = []
    tp, m, d = 2, 4, 8
    monkeypatch.setattr(qwen3_5_patch, "_MIN_PER_CHIP_SIZE_MB", 0)
    monkeypatch.setattr(qwen3_5_patch, "get_tp_group", lambda: object())
    monkeypatch.setattr(
        qwen3_5_patch,
        "_tp_reduce_scatter_dim0",
        lambda x, **_kw: (events.append("rs"), x[: x.shape[0] // tp])[1],
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "tensor_model_parallel_all_reduce",
        lambda x: (events.append("ar"), x)[1],
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "quantized_all_gather_fp8",
        lambda x, _g: (
            events.append("fp8_ag"),
            (
                torch.zeros((x.shape[0] * tp, x.shape[1]), dtype=torch.uint8),
                torch.ones((x.shape[0] * tp, 1), dtype=torch.float32),
            ),
        )[1],
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "_dequant_fp8_rows",
        lambda q, _s, dt: torch.zeros(q.shape, dtype=dt),
    )
    monkeypatch.setattr(
        qwen3_5_patch.dense_sequence_parallel,
        "all_gather_tokens",
        lambda x, _n: (events.append("bf16_ag"), x.repeat(tp, 1))[1],
    )

    def _norm(x, res=None):
        if res is None:
            return x
        return x, x + res

    layer = SimpleNamespace(
        layer_type="full_attention",
        layer_scale=False,
        uses_sharded_residual=sharded_residual,
        fp8_overlap_min_tokens=0 if sharded_residual else None,
        input_layernorm=_norm,
        post_attention_layernorm=_norm,
        self_attn=lambda hidden_states, positions: (
            events.append("attn"),
            hidden_states,
        )[1],
        linear_attn=None,
        mlp=SimpleNamespace(
            tp_size=tp,
            gate=lambda h: (torch.zeros((h.shape[0], 4)), None),
            experts=lambda hidden_states, router_logits: (
                events.append("experts"),
                hidden_states,
            )[1],
        ),
    )
    x = torch.ones((m, d), dtype=torch.bfloat16)
    res = torch.full((m // tp if sharded_residual else m, d), 2.0, dtype=torch.bfloat16)
    pos = torch.arange(m)
    out, out_res = qwen3_5_patch._overlap_forward(
        layer, x[: m // tp] if sharded_residual else x, res, pos
    )
    if sharded_residual:
        assert events == ["fp8_ag", "attn", "rs", "bf16_ag", "fp8_ag", "experts", "rs"]
        assert out.shape == (m // tp, d)
        assert out_res.shape == (m // tp, d)
    else:
        assert events == ["attn", "rs", "bf16_ag", "fp8_ag", "experts", "ar"]
        assert out.shape == (m, d)
        assert out_res.shape == (m, d)
        assert torch.equal(out_res, x + res)


def test_p13c_phase2_direct_prequantized_attn_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct prequantized FP8 input modes skip dequant+requant on attention."""
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    def _fake_fp8(
        *,
        w8a16_max_rows: int = 32,
        keep_vllm_layout: bool = False,
        weight_flipped: bool = True,
        k: int = 8,
        n: int = 16,
    ):
        qm = object.__new__(VllmFp8LinearMethodTPU)
        qm.w8a16_max_rows = w8a16_max_rows
        qm.online_fp8 = False
        qm.online_fp8_policy = None
        qm._linear_quant_config = (None, torch.float8_e4m3fn, None, False)
        layer = SimpleNamespace(
            prefix="fake",
            quant_method=qm,
            bias=None,
            weight=torch.zeros(
                (n, k) if keep_vllm_layout else (k, n), dtype=torch.float8_e4m3fn
            ),
            weight_scale=torch.ones((n,), dtype=torch.float32),
        )
        setattr(layer, qwen3_5_patch.KEEP_VLLM_LAYOUT_ATTR, keep_vllm_layout)
        setattr(layer, qwen3_5_patch.WEIGHT_FLIPPED_ATTR, weight_flipped)
        return layer

    events: list[str] = []
    tp, m, d = 2, 8, 8
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)
    monkeypatch.setattr(qwen3_5_patch, "get_tp_group", lambda: object())
    monkeypatch.setattr(
        qwen3_5_patch,
        "quantized_all_gather_fp8",
        lambda x, _g: (
            events.append("packed_ag"),
            (
                torch.zeros((x.shape[0] * tp, x.shape[1]), dtype=torch.uint8),
                torch.ones((x.shape[0] * tp, 1), dtype=torch.float32),
            ),
        )[1],
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "_dequant_fp8_rows",
        lambda q, _s, dt: (events.append("dequant"), torch.zeros(q.shape, dtype=dt))[1],
    )
    monkeypatch.setattr(
        qwen3_5_patch.fp8_linear_op,
        "prequantized_fp8_matmul",
        lambda x_q, _xs, w, _ws: (
            events.append(f"pqmm:{tuple(w.shape)}"),
            torch.zeros((x_q.shape[0], w.shape[1]), dtype=torch.bfloat16),
        )[1],
    )
    monkeypatch.setattr(
        qwen3_5_patch, "_tp_reduce_scatter_dim0", lambda x, **_kw: x[: x.shape[0] // tp]
    )
    monkeypatch.setattr(
        qwen3_5_patch.dense_sequence_parallel,
        "all_gather_tokens",
        lambda x, _n: x.repeat(tp, 1),
    )

    class _BaCallable:
        def __init__(self, src):
            self.__dict__.update(src.__dict__)

        def __call__(self, x):
            events.append("ba_bf16")
            return torch.zeros((x.shape[0], 4), dtype=torch.bfloat16), None

    class _FakeGdn:
        _pcp_streaming_configured = False
        head_k_dim = 4
        head_v_dim = 4
        value_dim = 8
        tp_size = 1
        tp_head_geometry = SimpleNamespace(local_conv_dim=lambda _k, _v: 8)

        def __init__(self, ba_w8a16_max: int) -> None:
            self.in_proj_qkvz = _fake_fp8(
                keep_vllm_layout=True, weight_flipped=False, k=d, n=16
            )
            self.in_proj_ba = _BaCallable(
                _fake_fp8(w8a16_max_rows=ba_w8a16_max, k=d, n=4)
            )

        def forward_projected(self, mixed_qkv, _z, _b, _a):
            events.append("gdn_proj")
            return torch.zeros((mixed_qkv.shape[0], d), dtype=torch.bfloat16)

    def _norm(x, res=None):
        return x if res is None else (x, x + res)

    def _run_gdn_mode(ba_w8a16_max: int, expected_mode: str) -> list[str]:
        events.clear()
        gdn = _FakeGdn(ba_w8a16_max)
        layer = SimpleNamespace(
            layer_type="linear_attention",
            layer_scale=False,
            uses_sharded_residual=True,
            fp8_overlap_min_tokens=4,
            linear_attn=gdn,
            self_attn=None,
            input_layernorm=_norm,
            post_attention_layernorm=_norm,
            mlp=SimpleNamespace(
                tp_size=tp,
                gate=lambda h: (torch.zeros((h.shape[0], 4)), None),
                experts=lambda hidden_states, router_logits: hidden_states,
            ),
        )
        mode = qwen3_5_patch._resolve_overlap_attn_fp8_mode(layer, min_tokens=4096)
        assert mode == expected_mode
        layer._tpu_overlap_attn_fp8_mode = mode
        x_loc = torch.ones((m // tp, d), dtype=torch.bfloat16)
        qwen3_5_patch._overlap_forward(layer, x_loc, x_loc, torch.arange(m))
        return list(events)

    assert _run_gdn_mode(32, "fp8_only") == [
        "packed_ag",
        "pqmm:(8, 16)",
        "pqmm:(8, 4)",
        "gdn_proj",
        "packed_ag",
        "dequant",
    ]
    assert _run_gdn_mode(4096, "fp8_and_bf16") == [
        "packed_ag",
        "dequant",
        "pqmm:(8, 16)",
        "ba_bf16",
        "gdn_proj",
        "packed_ag",
        "dequant",
    ]

    events.clear()
    full_attn = SimpleNamespace(
        qkv_proj=_fake_fp8(k=d, n=32),
        _project_qkv_gate=lambda qkv, _pos: (
            qkv[:, :d],
            qkv[:, d : 2 * d],
            qkv[:, 2 * d : 3 * d],
            None,
        ),
        attn=lambda q, _k, _v: q,
        o_proj=lambda x: (x, None),
    )
    full_layer = SimpleNamespace(
        layer_type="full_attention",
        layer_scale=False,
        uses_sharded_residual=True,
        fp8_overlap_min_tokens=4,
        self_attn=full_attn,
        linear_attn=None,
        input_layernorm=_norm,
        post_attention_layernorm=_norm,
        mlp=SimpleNamespace(
            tp_size=tp,
            gate=lambda h: (torch.zeros((h.shape[0], 4)), None),
            experts=lambda hidden_states, router_logits: hidden_states,
        ),
    )
    assert (
        qwen3_5_patch._resolve_overlap_attn_fp8_mode(full_layer, min_tokens=4096)
        == "fp8_only"
    )
    full_layer._tpu_overlap_attn_fp8_mode = "fp8_only"
    x_loc = torch.ones((m // tp, d), dtype=torch.bfloat16)
    qwen3_5_patch._overlap_forward(full_layer, x_loc, x_loc, torch.arange(m))
    assert events == ["packed_ag", "pqmm:(8, 32)", "packed_ag", "dequant"]


def test_w13_combo_unloaded_weights_admitted_and_attn_gate_fp8_no_ar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Init-time admission works on unloaded bf16 weights, and fused attn-gate
    FP8 keeps reduce_results=False on overlap full_attention layers."""
    from vllm_torchtpu.layers.adapter.quantization.fp8 import (
        ATTN_OUT_FENCE_OP_ATTR,
        VllmFp8LinearMethodTPU,
    )

    def _unloaded_fp8(*, w8a16_max_rows: int = 32):
        qm = object.__new__(VllmFp8LinearMethodTPU)
        qm.w8a16_max_rows = w8a16_max_rows
        qm.online_fp8 = False
        qm.online_fp8_policy = None
        qm._linear_quant_config = (None, torch.float8_e4m3fn, None, False)
        return SimpleNamespace(
            prefix="unloaded",
            quant_method=qm,
            bias=None,
            weight=torch.zeros((16, 8), dtype=torch.bfloat16),
            weight_scale=torch.ones((16, 1), dtype=torch.float32),
            input_is_parallel=True,
            reduce_results=False,
            tp_size=8,
        )

    gdn_layer = SimpleNamespace(
        layer_type="linear_attention",
        linear_attn=SimpleNamespace(
            _pcp_streaming_configured=False,
            in_proj_qkvz=_unloaded_fp8(),
            in_proj_ba=_unloaded_fp8(),
        ),
    )
    assert (
        qwen3_5_patch._resolve_overlap_attn_fp8_mode(gdn_layer, min_tokens=4096)
        == "fp8_only"
    )

    o_proj = _unloaded_fp8()
    o_proj.weight = torch.zeros((8, 16), dtype=torch.float8_e4m3fn)
    o_proj.weight_scale = torch.ones((16,), dtype=torch.float32)
    setattr(o_proj, qwen3_5_patch.WEIGHT_FLIPPED_ATTR, True)
    qkv_proj = _unloaded_fp8()
    qkv_proj.weight = torch.zeros((8, 32), dtype=torch.float8_e4m3fn)
    qkv_proj.weight_scale = torch.ones((32,), dtype=torch.float32)
    setattr(qkv_proj, qwen3_5_patch.WEIGHT_FLIPPED_ATTR, True)
    events: list[str] = []
    setattr(o_proj, ATTN_OUT_FENCE_OP_ATTR, lambda x: (events.append("fence"), x)[1])
    attn = SimpleNamespace(
        attn_output_gate=True,
        use_fused_output_gate=False,
        qkv_proj=qkv_proj,
        o_proj=o_proj,
        _project_qkv_gate=lambda qkv, _p: (
            qkv[:, :8],
            qkv[:, 8:16],
            qkv[:, 16:24],
            qkv[:, 24:32],
        ),
        attn=lambda q, _k, _v: q,
    )
    full_layer = SimpleNamespace(layer_type="full_attention", self_attn=attn)
    monkeypatch.setattr(envs, "TPU_ATTN_GATE_FP8_QUANT", True, raising=False)
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)
    assert (
        qwen3_5_patch._resolve_overlap_attn_fp8_mode(full_layer, min_tokens=4096)
        == "fp8_only"
    )
    assert (
        qwen3_5_patch._resolve_attn_gate_fp8_enabled(full_layer, min_tokens=512) is True
    )
    monkeypatch.setattr(
        qwen3_5_patch.fp8_linear_op,
        "attn_gate_fp8_quant",
        lambda a, _g: (
            events.append("attn_gate_fp8"),
            (
                torch.zeros(a.shape, dtype=torch.uint8),
                torch.ones((a.shape[0], 1), dtype=torch.float32),
            ),
        )[1],
        raising=False,
    )
    monkeypatch.setattr(
        qwen3_5_patch.fp8_linear_op,
        "prequantized_fp8_matmul",
        lambda x_q, _xs, w, _ws: (
            events.append(f"pqmm:{tuple(w.shape)}"),
            torch.zeros((x_q.shape[0], w.shape[1]), dtype=torch.bfloat16),
        )[1],
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "tensor_model_parallel_all_reduce",
        lambda x: (events.append("all_reduce"), x)[1],
    )
    qwen3_5_patch._forward_full_attn_prequantized(
        attn,
        torch.zeros((1024, 8), dtype=torch.uint8),
        torch.ones((1024, 1), dtype=torch.float32),
        torch.arange(1024),
        fuse_attn_gate_fp8=True,
    )
    assert events == ["pqmm:(8, 32)", "fence", "attn_gate_fp8", "pqmm:(8, 16)"]


def test_pack_router_logits_and_l0_gdn_prequant_and_shared_prequant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers TPU_MOE_PACK_ROUTER_LOGITS, TPU_L0_GDN_PREQUANT_FP8, and
    TPU_SHARED_EXPERT_PREQUANT_FP8 stack push/pop around mlp.experts."""
    from vllm_torchtpu.layers.adapter.quantization.fp8 import _ACTIVE_SHARED_PREQUANT

    tp, m, d = 2, 16, 8
    events: list[tuple[str, object]] = []
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)
    monkeypatch.setattr(envs, "TPU_MOE_PACK_ROUTER_LOGITS", True)
    monkeypatch.setattr(envs, "TPU_L0_GDN_PREQUANT_FP8", True)
    monkeypatch.setattr(envs, "TPU_SHARED_EXPERT_PREQUANT_FP8", True)
    monkeypatch.setattr(qwen3_5_patch, "get_tp_group", lambda: object())
    monkeypatch.setattr(
        qwen3_5_patch,
        "_tp_reduce_scatter_dim0",
        lambda x, **_kw: x[: x.shape[0] // tp],
    )
    monkeypatch.setattr(
        qwen3_5_patch.fp8_linear_op, "_ops", {"quantize": object(), "matmul": object()}
    )
    monkeypatch.setattr(
        qwen3_5_patch.fp8_linear_op,
        "quantize_fp8_activations",
        lambda x: (
            events.append(("l0_quant", tuple(x.shape))),
            (
                torch.zeros(x.shape, dtype=torch.uint8),
                torch.ones((x.shape[0], 1), dtype=torch.float32),
            ),
        )[1],
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "quantized_all_gather_fp8",
        lambda x, _g, extra_payload=None: (
            events.append(
                (
                    "ag_fp8",
                    tuple(x.shape),
                    None if extra_payload is None else tuple(extra_payload.shape),
                )
            ),
            (
                torch.zeros((x.shape[0] * tp, x.shape[1]), dtype=torch.uint8),
                torch.ones((x.shape[0] * tp, 1), dtype=torch.float32),
                extra_payload.repeat(tp, 1),
            ),
        )[1],
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "_dequant_fp8_rows",
        lambda q, _s, dt: torch.zeros(q.shape, dtype=dt),
    )

    class _FakeTpuTensor:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t
            self.device = SimpleNamespace(type="tpu")
            self.ndim = t.ndim
            self.dtype = t.dtype
            self.shape = t.shape

        def __truediv__(self, other):
            return self._t / other

        def __radd__(self, other):
            return other + self._t

        def __add__(self, other):
            return self._t + other

    class _FakeGdn:
        head_k_dim = 4
        head_v_dim = 4
        value_dim = 8
        tp_size = 1
        tp_head_geometry = SimpleNamespace(local_conv_dim=lambda _k, _v: 8)
        in_proj_qkvz = SimpleNamespace(
            prefix="qkvz",
            weight=torch.zeros((d, 16), dtype=torch.float8_e4m3fn),
            weight_scale=torch.ones((16,), dtype=torch.float32),
            _tpu_weight_flipped=True,
        )
        in_proj_ba = SimpleNamespace(
            prefix="ba",
            weight=torch.zeros((d, 4), dtype=torch.float8_e4m3fn),
            weight_scale=torch.ones((4,), dtype=torch.float32),
            _tpu_weight_flipped=True,
        )

        def forward_projected(self, mixed_qkv, _z, _b, _a):
            events.append(("gdn_proj", tuple(mixed_qkv.shape)))
            return torch.zeros((mixed_qkv.shape[0], d), dtype=torch.bfloat16)

    monkeypatch.setattr(
        qwen3_5_patch.fp8_linear_op,
        "prequantized_fp8_matmul",
        lambda x_q, _xs, w, _ws: torch.zeros(
            (x_q.shape[0], w.shape[1]), dtype=torch.bfloat16
        ),
    )

    def _experts(hidden_states, router_logits):
        events.append(("active_shared", len(_ACTIVE_SHARED_PREQUANT)))
        assert len(_ACTIVE_SHARED_PREQUANT) == 1
        assert _ACTIVE_SHARED_PREQUANT[-1][0].shape == (m, d)
        return hidden_states

    # Simulate TPU tensor check via FakeTensor-like device type on normed output.
    def _input_norm(x):
        return _FakeTpuTensor(x)

    layer = SimpleNamespace(
        layer_type="linear_attention",
        layer_scale=False,
        uses_sharded_residual=True,
        fp8_overlap_min_tokens=4,
        _tpu_overlap_attn_fp8_mode="fp8_only",
        _tpu_shared_expert_prequant_fp8=True,
        input_layernorm=_input_norm,
        post_attention_layernorm=lambda x: x,
        linear_attn=_FakeGdn(),
        self_attn=None,
        mlp=SimpleNamespace(
            tp_size=tp,
            gate=lambda h: (torch.ones((h.shape[0], 4), dtype=torch.bfloat16), None),
            experts=_experts,
        ),
    )
    x = torch.ones((m, d), dtype=torch.bfloat16)
    assert not _ACTIVE_SHARED_PREQUANT
    out, _ = qwen3_5_patch._overlap_forward(layer, x, None, torch.arange(m))
    assert not _ACTIVE_SHARED_PREQUANT
    assert out.shape == (m // tp, d)
    assert ("l0_quant", (m, d)) in events
    assert ("ag_fp8", (m // tp, d), (m // tp, 4)) in events
    assert ("active_shared", 1) in events


def test_rs3d_fuse_shared_down_unreduced_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TPU_RS3D_FUSE_SHARED_DOWN=1 fuses shared_experts.down_proj into RS3D
    on eligible token counts and falls back cleanly otherwise."""
    from vllm_torchtpu.layers.adapter import moe_routing
    from vllm_torchtpu.layers.adapter import routing_moe as routing_moe_mod

    monkeypatch.setattr(envs, "TPU_RS3D_FUSE_SHARED_DOWN", True)
    monkeypatch.setattr(envs, "TPU_USE_ROUTING_MOE", True)
    monkeypatch.setattr(envs, "TPU_ROUTING_MOE_UNREDUCED", True)
    monkeypatch.setattr(qwen3_5_patch, "_MIN_PER_CHIP_SIZE_MB", 0)
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_divisor", 8)
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_min_tokens", 0)
    monkeypatch.setattr(
        qwen3_5_patch,
        "_subgroup_rs_op",
        lambda x: x[: x.shape[0] // 8],
    )
    shdn_calls: list[tuple[tuple[int, ...], bool]] = []
    monkeypatch.setattr(
        qwen3_5_patch,
        "_subgroup_rs_shdn_sg1_op",
        lambda r, sa, wd, wsc, sg: (
            shdn_calls.append((tuple(r.shape), True)),
            r[: r.shape[0] // 8],
        )[1],
    )
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_shdn_sg0_op", None)
    monkeypatch.setattr(
        dense_sequence_parallel,
        "tensor_model_parallel_all_gather",
        lambda x, dim=0: x.repeat(8, 1),
    )
    monkeypatch.setattr(
        moe_routing,
        "route",
        lambda _layer, h, *_a, **_kw: (
            torch.ones((h.shape[0], 1)),
            torch.zeros((h.shape[0], 1), dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        routing_moe_mod,
        "routing_moe",
        lambda _qm, _r, h, *_a: h.clone(),
    )

    d = 128
    down_proj = type(
        "_Down",
        (),
        {
            "bias": None,
            "weight": torch.zeros((64, d), dtype=torch.float8_e4m3fn),
            "weight_scale": torch.ones((d,), dtype=torch.float32),
            "_tpu_keep_vllm_weight_layout": False,
            "__call__": lambda self, sa: (
                torch.ones((sa.shape[0], d), dtype=torch.bfloat16),
                None,
            ),
        },
    )()
    shared_layer = SimpleNamespace(
        expert_gate=lambda h: (
            torch.zeros((h.shape[0], 1), dtype=torch.bfloat16),
            None,
        ),
        gate_up_proj=lambda h: (
            torch.ones((h.shape[0], 64), dtype=torch.bfloat16),
            None,
        ),
        act_fn=lambda x: x,
        down_proj=down_proj,
    )
    routed_experts = SimpleNamespace(
        quant_method=SimpleNamespace(_routing_moe_op=object())
    )
    experts = SimpleNamespace(
        shared_experts=shared_layer,
        routed_experts=routed_experts,
        gate=None,
        routed_scaling_factor=1.0,
        routed_input_transform=None,
        routed_output_transform=None,
        zero_expert_type=None,
        _fused_moe_decode_armed=False,
    )
    layer = SimpleNamespace(
        uses_sharded_residual=True,
        fp8_overlap_min_tokens=128,
        input_layernorm=_CpuRMSNorm(d),
        post_attention_layernorm=_CpuRMSNorm(d),
        layer_type="full_attention",
        layer_scale=False,
        self_attn=lambda hidden_states, positions: hidden_states,
        linear_attn=None,
        mlp=SimpleNamespace(
            tp_size=8,
            gate=lambda h: (torch.zeros((h.shape[0], 4), dtype=torch.bfloat16), None),
            experts=experts,
        ),
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "quantized_all_gather_fp8",
        lambda x, _g: (
            torch.zeros((x.shape[0] * 8, x.shape[1]), dtype=torch.uint8),
            torch.ones((x.shape[0] * 8, 1), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "_dequant_fp8_rows",
        lambda q, _s, dt: torch.ones(q.shape, dtype=dt),
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=8),
    )
    # 1024 % (128 * 8) == 0 -> uses fused RS3D shared_down op.
    x = torch.ones((1024, d), dtype=torch.bfloat16)
    out, _ = qwen3_5_patch._overlap_forward(layer, x, None, torch.arange(1024))
    assert out.shape == (128, d)
    assert shdn_calls == [((1024, d), True)]

    # 512 % (128 * 8) != 0 -> falls back cleanly to unfused down_proj + RS op.
    shdn_calls.clear()
    x_small = torch.ones((512, d), dtype=torch.bfloat16)
    out_small, _ = qwen3_5_patch._overlap_forward(
        layer, x_small, None, torch.arange(512)
    )
    assert out_small.shape == (64, d)
    assert shdn_calls == []

    # Per-tensor weight_scale (shape (1,)) stays on the unfused path.
    shdn_calls.clear()
    down_proj.weight_scale = torch.ones((1,), dtype=torch.float32)
    out_pt, _ = qwen3_5_patch._overlap_forward(layer, x, None, torch.arange(1024))
    assert out_pt.shape == (128, d)
    assert shdn_calls == []


def test_configure_sharded_residual_layers_sets_fp8_overlap_and_prequant_attrs(
    monkeypatch,
):
    """Both backbone and MTP draft callers of configure_sharded_residual_layers
    receive identical FP8 overlap and shared-expert prequant attributes."""
    monkeypatch.setattr(qwen3_5_patch.envs, "TPU_SHARED_EXPERT_PREQUANT_FP8", True)
    monkeypatch.setattr(qwen3_5_patch, "_overlap_min_tokens", lambda _h, _tp, _b: 128)
    monkeypatch.setattr(
        qwen3_5_patch, "_resolve_overlap_attn_fp8_mode", lambda _l, **_k: "full"
    )
    monkeypatch.setattr(
        qwen3_5_patch, "_resolve_attn_gate_fp8_enabled", lambda _l, **_k: True
    )
    monkeypatch.setattr(
        qwen3_5_patch, "_prequantized_fp8_reject_reason", lambda _p, **_k: None
    )

    shared_gu = SimpleNamespace()
    layer = SimpleNamespace(
        layer_idx=10,
        layer_type="full_attention",
        mlp=SimpleNamespace(
            tp_size=8,
            experts=SimpleNamespace(
                shared_experts=SimpleNamespace(gate_up_proj=shared_gu)
            ),
        ),
    )
    cfg = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
    min_tokens = qwen3_5_patch.configure_sharded_residual_layers(
        [layer], cfg, hidden_size=4096
    )
    assert min_tokens == 128
    assert layer.uses_sharded_residual is True
    assert layer.fp8_overlap_min_tokens == 128
    assert layer._tpu_overlap_attn_fp8_mode == "full"
    assert layer._tpu_attn_gate_fp8 is True
    assert layer._tpu_shared_expert_prequant_fp8 is True
    assert getattr(shared_gu, qwen3_5_patch.SHARED_EXPERT_PREQUANT_ATTR) is True
