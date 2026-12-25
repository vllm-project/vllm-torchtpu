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


def test_maybe_patch_accepts_routing_moe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TPU_USE_ROUTING_MOE=True is supported via reduce_output=False."""
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", False)
    monkeypatch.setattr(envs, "TPU_USE_ROUTING_MOE", True)
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", False)
    cfg_moe = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text")
    )
    orig_init = Qwen3_5DecoderLayer.__init__
    had_fwd = "forward" in Qwen3_5DecoderLayer.__dict__
    orig_fwd = Qwen3_5DecoderLayer.forward
    try:
        assert qwen3_5_patch.maybe_patch_qwen3_5_attn_moe_overlap(cfg_moe) is None
        assert Qwen3_5DecoderLayer.forward is qwen3_5_patch._overlap_forward
    finally:
        Qwen3_5DecoderLayer.__init__ = orig_init
        if had_fwd:
            Qwen3_5DecoderLayer.forward = orig_fwd
        else:
            del Qwen3_5DecoderLayer.forward


def test_resolve_overlap_min_tokens_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TPU_ATTN_MOE_OVERLAP_MIN_TOKENS overrides the 8 MiB per-chip default."""
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_MIN_TOKENS", 0)
    assert qwen3_5_patch._resolve_overlap_min_tokens(8192, 32, 2) == 16384
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_MIN_TOKENS", 256)
    assert qwen3_5_patch._resolve_overlap_min_tokens(8192, 32, 2) == 256


@pytest.mark.parametrize("fp8_overlap", [True, False])
def test_pipelined_moe_reduce_matches_unchunked(
    monkeypatch: pytest.MonkeyPatch,
    fp8_overlap: bool,
) -> None:
    """2-chunk pipelined MoE+RS/AR matches unchunked output bit-for-bit,
    including routed-expert capture and token-padding masks."""
    torch.manual_seed(0)
    tp_size = 4
    num_tokens = 32
    hidden = 16
    num_experts = 8
    num_chunks = 2

    h = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
    logits = torch.randn(num_tokens, num_experts, dtype=torch.bfloat16)
    attn_per_rank = [
        torch.randn(num_tokens, hidden, dtype=torch.bfloat16) for _ in range(tp_size)
    ]
    w_per_rank = [
        torch.randn(hidden, hidden, dtype=torch.bfloat16) * 0.1
        for _ in range(tp_size)
    ]

    mock = TPCollectiveMock(tp_size=tp_size)

    def run_variant(chunked: bool):
        results: list[torch.Tensor | None] = [None] * tp_size
        captures: list[torch.Tensor | None] = [None] * tp_size
        errors: list[BaseException] = []

        def worker(rank: int) -> None:
            try:
                mock.rank.value = rank
                captured: list[torch.Tensor] = []

                class _ExpertsCallable:
                    def __init__(self):
                        self.capture_fn = captured.append

                    def __call__(self, hidden_states, router_logits):
                        topk_ids = router_logits.topk(2, dim=-1).indices
                        if self.capture_fn is not None:
                            self.capture_fn(topk_ids)
                        return hidden_states @ w_per_rank[rank]

                mlp = SimpleNamespace(experts=_ExpertsCallable())
                if chunked:
                    out = qwen3_5_patch._pipelined_moe_reduce(
                        mlp,
                        h,
                        logits,
                        num_tokens=num_tokens,
                        tp_size=tp_size,
                        fp8_overlap=fp8_overlap,
                        overlap=True,
                        attn_partial=attn_per_rank[rank],
                        layer_scale=False,
                        ffn_layer_scale=None,
                        num_chunks=num_chunks,
                    )
                else:
                    out = mlp.experts(hidden_states=h, router_logits=logits)
                    if fp8_overlap:
                        out = mock.reduce_scatter(out, dim=0)
                    else:
                        out = mock.all_reduce(out + attn_per_rank[rank])
                results[rank] = out
                captures[rank] = captured[0]
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        monkeypatch.setattr(qwen3_5_patch, "get_tp_group", lambda: SimpleNamespace())
        monkeypatch.setattr(
            qwen3_5_patch,
            "tensor_model_parallel_reduce_scatter",
            lambda t, dim=0: mock.reduce_scatter(t, dim=dim),
        )
        monkeypatch.setattr(
            qwen3_5_patch,
            "tensor_model_parallel_all_reduce",
            lambda t: mock.all_reduce(t),
        )

        threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        return results, captures

    ref_res, ref_cap = run_variant(chunked=False)
    got_res, got_cap = run_variant(chunked=True)
    for r in range(tp_size):
        assert torch.equal(got_res[r], ref_res[r])
        assert torch.equal(got_cap[r], ref_cap[r])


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
