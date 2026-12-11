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
"""CPU unit tests for ForkPrefillRunner."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
    set_forward_context,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

from vllm_torchtpu import utils
from vllm_torchtpu.core.fork_plan import (
    ForkGroup,
    ForkSchedulerOutput,
    ForkStepPlan,
    build_fork_step_plan,
)
from vllm_torchtpu.core.prefix_fork_scheduler import _build_fork_scheduler_output
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl
from vllm_torchtpu.layers.adapter.custom_ops import (
    fork_attention_op,
    gdn_attention_op,
)
from vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op import (
    VllmGatedDeltaNetAttention,
)
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_mxfp4 import (  # noqa: E501
    VllmCompressedTensorsW4ANMxfp4MoEMethod,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_vllm_model_wrapper_context,
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.runner import fork_runner as fork_runner_mod
from vllm_torchtpu.runner.fork_runner import (
    ForkPrefillRunner,
    check_model_compatibility,
    stage_fork_plan,
)
from vllm_torchtpu.runner.tpu_runner import (
    ExecuteModelState,
    TPUModelRunner,
    _get_padded_num_reqs_with_upper_limit,
)


class _MockRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            x = x + residual
            new_res = x
        else:
            new_res = None
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (normed * (1.0 + self.weight.float())).to(x.dtype)
        return out if new_res is None else (out, new_res)


class _MockLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, *, bias: bool = False) -> None:
        super().__init__()
        self.linear = nn.Linear(in_f, out_f, bias=bias)
        self.reduce_results = True

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self.linear(x), None


class _MockMRotaryEmbedding(nn.Module):
    """Lightweight RoPE module that validates and applies 1D or (3, T) positions."""

    def __init__(self, head_dim: int, *, expect_mrope: bool = True) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.expect_mrope = expect_mrope
        self.seen_position_shapes: list[tuple[int, ...]] = []
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rotate(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        seq_len = x.shape[0]
        xh = x.view(seq_len, -1, self.head_dim)
        x1 = xh[..., : self.head_dim // 2]
        x2 = xh[..., self.head_dim // 2 :]
        c = cos[:, None, :].to(x.dtype)
        s = sin[:, None, :].to(x.dtype)
        return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).reshape_as(x)

    def forward(
        self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        compiling = torch.compiler.is_compiling()
        if not compiling:
            self.seen_position_shapes.append(tuple(positions.shape))
        if self.expect_mrope:
            assert positions.ndim == 2 and positions.shape[0] == 3
            if not compiling:
                assert torch.equal(positions[0], positions[1])
                assert torch.equal(positions[0], positions[2])
            pos_1d = positions[0]
        else:
            assert positions.ndim == 1
            pos_1d = positions
        freqs = torch.outer(pos_1d.float(), self.inv_freq)
        cos = torch.cos(freqs)
        sin = torch.sin(freqs)
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin)


def _make_real_pallas_impl(
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    scale: float,
) -> PallasAttentionBackendImpl:
    """Create a real ``PallasAttentionBackendImpl`` without TPU device setup."""
    impl = PallasAttentionBackendImpl.__new__(PallasAttentionBackendImpl)
    impl.num_heads = num_heads
    impl.num_kv_heads = num_kv_heads
    impl.head_size = head_size
    impl.scale = float(scale)
    impl.sliding_window = None
    impl.logits_soft_cap = None
    impl.sinks = None
    impl.kv_sharing_target_layer_name = None
    impl.use_causal_mask = True
    return impl


class _MockVllmAttention(nn.Module):
    """Minimal ``Attention`` wrapper exercising real ``PallasAttentionBackendImpl``."""

    def __init__(
        self,
        layer_name: str,
        num_heads: int,
        num_kv_heads: int,
        head_size: int,
        scale: float,
    ) -> None:
        super().__init__()
        self.layer_name = layer_name
        self.use_direct_call = True
        self.sliding_window = None
        self.kv_sharing_target_layer_name = None
        self.impl = _make_real_pallas_impl(num_heads, num_kv_heads, head_size, scale)
        self.register_buffer("_empty_kv", torch.empty(0), persistent=False)

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        attn_metadata = get_forward_context().attn_metadata
        if isinstance(attn_metadata, dict):
            attn_metadata = attn_metadata[self.layer_name]
        output = torch.empty_like(query)
        return self.impl.forward(
            self,  # type: ignore[arg-type]
            query,
            key,
            value,
            self._empty_kv,
            attn_metadata,
            output=output,
        )


AttentionLayerBase.register(_MockVllmAttention)


class _MockFullAttn(nn.Module):
    """Full-attention module matching upstream vLLM attention forward wiring."""

    def __init__(
        self,
        layer_name: str,
        hidden: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        expect_mrope: bool = True,
        attn_output_gate: bool = False,
        apply_qk_norm: bool = True,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_size = num_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        self.scaling = head_dim**-0.5
        self.attn_output_gate = attn_output_gate
        self.apply_qk_norm = apply_qk_norm
        q_proj_dim = self.q_size * (2 if attn_output_gate else 1)
        self.qkv_proj = _MockLinear(
            hidden, q_proj_dim + 2 * self.kv_size, bias=qkv_bias
        )
        self.o_proj = _MockLinear(self.q_size, hidden)
        if apply_qk_norm:
            self.q_norm = _MockRMSNorm(head_dim)
            self.k_norm = _MockRMSNorm(head_dim)
        self.rotary_emb = _MockMRotaryEmbedding(head_dim, expect_mrope=expect_mrope)
        self.attn = _MockVllmAttention(
            layer_name, num_heads, num_kv_heads, head_dim, self.scaling
        )

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        if self.attn_output_gate:
            q_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], -1)
            q, gate = q_gate.view(-1, self.num_heads, 2 * self.head_dim).chunk(
                2, dim=-1
            )
            q = q.reshape(-1, self.q_size)
            gate = gate.reshape(-1, self.q_size)
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], -1)
            gate = None

        if self.apply_qk_norm:
            q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).reshape(
                -1, self.q_size
            )
            k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).reshape(
                -1, self.kv_size
            )

        q, k = self.rotary_emb(positions, q, k)
        attn_out = self.attn(q, k, v)
        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate)
        out, _ = self.o_proj(attn_out)
        return out


class _MockQwen35GdnAttn(VllmGatedDeltaNetAttention):
    """GDN attention subclass exercising real ``VllmGatedDeltaNetAttention.forward``."""

    def __init__(
        self, prefix: str, hidden: int, n_kq: int, n_v: int, d_k: int, d_v: int
    ) -> None:
        nn.Module.__init__(self)
        self.prefix = prefix
        self.kv_cache = None
        self.num_k_heads = n_kq
        self.num_v_heads = n_v
        self.head_k_dim = d_k
        self.head_v_dim = d_v
        self.tp_size = 1
        conv_dim = 2 * n_kq * d_k + n_v * d_v
        self.in_proj_qkv = _MockLinear(hidden, conv_dim)
        self.in_proj_z = _MockLinear(hidden, n_v * d_v)
        self.in_proj_ba = _MockLinear(hidden, 2 * n_v)
        self.conv1d = nn.Conv1d(
            conv_dim, conv_dim, kernel_size=4, groups=conv_dim, bias=False
        )
        self.A_log = nn.Parameter(torch.randn(n_v) * 0.2 - 1.0)
        self.dt_bias = nn.Parameter(torch.randn(n_v) * 0.1)
        self.out_proj = _MockLinear(n_v * d_v, hidden)
        self._mock_tp_head_geometry = SimpleNamespace(
            local_num_kq_heads=self.num_k_heads,
            local_num_v_heads=self.num_v_heads,
        )

    @property
    def tp_head_geometry(self):
        return self._mock_tp_head_geometry

    def _has_active_pooled_pcp_state(self, kv_cache) -> bool:
        return False

    def _project_inputs(self, hidden_states: torch.Tensor):
        mixed_qkv, _ = self.in_proj_qkv(hidden_states)
        z, _ = self.in_proj_z(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)
        b, a = ba.chunk(2, dim=-1)
        z_view = z.view(hidden_states.size(0), self.num_v_heads, self.head_v_dim)
        return mixed_qkv, z_view, b.contiguous(), a.contiguous()

    def _apply_output_projection(
        self, core_attn_out: torch.Tensor, z: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        out_3d = core_attn_out.view(num_tokens, self.num_v_heads, self.head_v_dim)
        gated = out_3d * F.silu(z)
        out, _ = self.out_proj(gated.reshape(num_tokens, -1))
        return out


class _MockDecoderLayer(nn.Module):
    """Generic decoder layer matching upstream ``(positions, hidden, residual)`` API."""

    def __init__(
        self,
        layer_idx: int,
        hidden: int,
        layer_type: str,
        *,
        expect_mrope: bool = True,
        layer_scale: bool = False,
        attn_output_gate: bool = True,
        apply_qk_norm: bool = True,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 8,
        qkv_bias: bool = False,
        mlp: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.input_layernorm = _MockRMSNorm(hidden)
        self.post_attention_layernorm = _MockRMSNorm(hidden)
        self.mlp = (
            mlp
            if mlp is not None
            else nn.Sequential(
                nn.Linear(hidden, hidden * 2, bias=False),
                nn.SiLU(),
                nn.Linear(hidden * 2, hidden, bias=False),
            )
        )
        if layer_type == "linear_attention":
            self.linear_attn = _MockQwen35GdnAttn(
                f"layers.{layer_idx}.linear_attn",
                hidden,
                n_kq=2,
                n_v=4,
                d_k=8,
                d_v=8,
            )
        else:
            self.self_attn = _MockFullAttn(
                f"layers.{layer_idx}.self_attn.attn",
                hidden,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                expect_mrope=expect_mrope,
                attn_output_gate=attn_output_gate,
                apply_qk_norm=apply_qk_norm,
                qkv_bias=qkv_bias,
            )
        self.layer_scale = layer_scale
        if layer_scale:
            self.attn_layer_scale = nn.Parameter(torch.full((1, 1, hidden), 0.1))
            self.ffn_layer_scale = nn.Parameter(torch.full((1, 1, hidden), -0.05))

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states)
        else:
            attn_out = self.self_attn(positions, hidden_states)

        if self.layer_scale:
            attn_out = attn_out * (self.attn_layer_scale.to(attn_out.dtype)[0] + 1)

        hidden_states, residual = self.post_attention_layernorm(attn_out, residual)
        hidden_states = self.mlp(hidden_states)
        if self.layer_scale:
            hidden_states = hidden_states * (
                self.ffn_layer_scale.to(hidden_states.dtype)[0] + 1
            )
        return hidden_states, residual


def _independent_mock_backbone_forward(
    backbone: nn.Module,
    token_ids: list[int],
    *,
    uses_mrope: bool,
) -> torch.Tensor:
    """Plain-PyTorch single-sequence reference forward independent of fork code."""
    seq_len = len(token_ids)
    ids = torch.tensor(token_ids, dtype=torch.int32)
    pos_1d = torch.arange(seq_len, dtype=torch.int32)
    positions = (
        pos_1d.unsqueeze(0).expand(3, seq_len).contiguous() if uses_mrope else pos_1d
    )

    h = backbone.embed_tokens(ids)
    residual: torch.Tensor | None = None
    for layer in backbone.layers:
        if residual is None:
            residual = h
            h = layer.input_layernorm(h)
        else:
            h, residual = layer.input_layernorm(h, residual)

        if layer.layer_type == "linear_attention":
            gdn = layer.linear_attn
            mixed_qkv, _ = gdn.in_proj_qkv(h)
            z_raw, _ = gdn.in_proj_z(h)
            ba, _ = gdn.in_proj_ba(h)
            b_in, a_in = ba.chunk(2, dim=-1)
            k_sz = gdn.conv1d.weight.shape[-1]
            conv_in = F.pad(mixed_qkv.float().T.unsqueeze(0), (k_sz - 1, 0))
            conv_out = F.conv1d(
                conv_in,
                gdn.conv1d.weight.float(),
                gdn.conv1d.bias.float() if gdn.conv1d.bias is not None else None,
                groups=mixed_qkv.shape[-1],
            )
            qkv_act = F.silu(conv_out.squeeze(0).T)
            n_kq, n_v = gdn.num_k_heads, gdn.num_v_heads
            d_k, d_v = gdn.head_k_dim, gdn.head_v_dim
            q_flat, k_flat, v_flat = qkv_act.split(
                [n_kq * d_k, n_kq * d_k, n_v * d_v], dim=-1
            )
            q_h = q_flat.view(seq_len, n_kq, d_k)
            k_h = k_flat.view(seq_len, n_kq, d_k)
            v_h = v_flat.view(seq_len, n_v, d_v)
            q_h = q_h * torch.rsqrt((q_h * q_h).sum(dim=-1, keepdim=True) + 1e-6)
            k_h = k_h * torch.rsqrt((k_h * k_h).sum(dim=-1, keepdim=True) + 1e-6)
            rep = n_v // n_kq
            q_h = q_h.repeat_interleave(rep, dim=1) * (d_k**-0.5)
            k_h = k_h.repeat_interleave(rep, dim=1)
            g_gate = -torch.exp(gdn.A_log.float()) * F.softplus(
                a_in.float() + gdn.dt_bias.float()
            )
            beta = torch.sigmoid(b_in.float())
            state = torch.zeros((n_v, d_k, d_v), dtype=torch.float32)
            outs = []
            for t in range(seq_len):
                state = state * torch.exp(g_gate[t]).view(n_v, 1, 1)
                kv_pred = torch.einsum("hkd,hk->hd", state, k_h[t])
                delta = (v_h[t] - kv_pred) * beta[t].unsqueeze(-1)
                state = state + torch.einsum("hk,hd->hkd", k_h[t], delta)
                outs.append(torch.einsum("hkd,hk->hd", state, q_h[t]))
            y = torch.stack(outs, dim=0).to(h.dtype)
            z_3d = z_raw.view(seq_len, n_v, d_v)
            attn_out, _ = gdn.out_proj((y * F.silu(z_3d)).reshape(seq_len, -1))
        else:
            attn = layer.self_attn
            qkv, _ = attn.qkv_proj(h)
            if attn.attn_output_gate:
                q_gate, k, v = qkv.split(
                    [attn.q_size * 2, attn.kv_size, attn.kv_size], dim=-1
                )
                q, gate = q_gate.view(seq_len, attn.num_heads, 2 * attn.head_dim).chunk(
                    2, dim=-1
                )
                q = q.reshape(seq_len, attn.q_size)
                gate = gate.reshape(seq_len, attn.q_size)
            else:
                q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
                gate = None
            if attn.apply_qk_norm:
                q = attn.q_norm(q.view(seq_len, attn.num_heads, attn.head_dim)).reshape(
                    seq_len, attn.q_size
                )
                k = attn.k_norm(
                    k.view(seq_len, attn.num_kv_heads, attn.head_dim)
                ).reshape(seq_len, attn.kv_size)
            q, k = attn.rotary_emb(positions, q, k)
            q_4d = (
                q.view(seq_len, attn.num_heads, attn.head_dim)
                .transpose(0, 1)
                .unsqueeze(0)
            )
            k_4d = (
                k.view(seq_len, attn.num_kv_heads, attn.head_dim)
                .repeat_interleave(attn.num_heads // attn.num_kv_heads, dim=1)
                .transpose(0, 1)
                .unsqueeze(0)
            )
            v_4d = (
                v.view(seq_len, attn.num_kv_heads, attn.head_dim)
                .repeat_interleave(attn.num_heads // attn.num_kv_heads, dim=1)
                .transpose(0, 1)
                .unsqueeze(0)
            )
            sdpa = F.scaled_dot_product_attention(
                q_4d.float(),
                k_4d.float(),
                v_4d.float(),
                is_causal=True,
                scale=attn.scaling,
            )
            attn_out = (
                sdpa.squeeze(0)
                .transpose(0, 1)
                .reshape(seq_len, attn.q_size)
                .to(h.dtype)
            )
            if gate is not None:
                attn_out = attn_out * torch.sigmoid(gate)
            attn_out, _ = attn.o_proj(attn_out)

        if layer.layer_scale:
            attn_out = attn_out * (layer.attn_layer_scale.to(attn_out.dtype)[0] + 1)
        h, residual = layer.post_attention_layernorm(attn_out, residual)
        h = layer.mlp(h)
        if layer.layer_scale:
            h = h * (layer.ffn_layer_scale.to(h.dtype)[0] + 1)

    assert residual is not None
    h, _ = backbone.norm(h, residual)
    return h[-1]


class _MockQwen35DecoderLayer(_MockDecoderLayer):
    """Matches ``Qwen3NextDecoderLayer.forward(hidden_states, residual, positions)``.

    Deliberately swaps the positional argument order relative to Llama/Qwen2/
    Qwen3 so any regression back to positional calling fails CPU CI immediately.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return super().forward(
            positions=positions,
            hidden_states=hidden_states,
            residual=residual,
        )


class _MockQwen35Backbone(nn.Module):
    def __init__(
        self,
        vocab: int = 256,
        hidden: int = 32,
        *,
        expect_mrope: bool = True,
        layer_scale: bool = True,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            [
                _MockQwen35DecoderLayer(
                    0,
                    hidden,
                    "linear_attention",
                    expect_mrope=expect_mrope,
                    layer_scale=layer_scale,
                ),
                _MockQwen35DecoderLayer(
                    1,
                    hidden,
                    "full_attention",
                    expect_mrope=expect_mrope,
                    layer_scale=layer_scale,
                    attn_output_gate=True,
                    apply_qk_norm=True,
                ),
            ]
        )
        self.norm = _MockRMSNorm(hidden)
        self.start_layer = 0
        self.end_layer = 2


class _MockQwen35ForConditionalGeneration(nn.Module):
    """Mirrors Qwen3_5ForConditionalGeneration's language_model.model nesting."""

    def __init__(
        self,
        vocab: int = 256,
        hidden: int = 32,
        *,
        expect_mrope: bool = True,
        layer_scale: bool = True,
    ) -> None:
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.model = _MockQwen35Backbone(
            vocab=vocab,
            hidden=hidden,
            expect_mrope=expect_mrope,
            layer_scale=layer_scale,
        )
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)


def _mock_vllm_config(
    hidden: int = 32,
    *,
    pp_size: int = 1,
    tp_size: int = 1,
    num_layers: int = 2,
    max_model_len: int = 2048,
    architectures: list[str] | None = None,
    model_type: str = "qwen3_5",
    dtype: torch.dtype = torch.float32,
) -> SimpleNamespace:
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            nnodes=1,
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            data_parallel_size=1,
            use_sequence_parallel_moe=False,
        ),
        compilation_config=SimpleNamespace(
            fast_moe_cold_start=False,
            compile_sizes=None,
            static_forward_context={},
        ),
        scheduler_config=SimpleNamespace(
            async_scheduling=True,
            max_num_batched_tokens=max_model_len,
            policy="fcfs",
        ),
        aux_output_config=SimpleNamespace(enabled=False),
        additional_config={},
        lora_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        cache_config=SimpleNamespace(
            kv_offloading_size=None,
            cache_dtype="auto",
            enable_prefix_caching=False,
        ),
        model_config=SimpleNamespace(
            dtype=dtype,
            runner_type="generate",
            max_model_len=max_model_len,
            get_hidden_size=lambda: hidden,
            get_num_layers=lambda _pc: num_layers,
            hf_config=SimpleNamespace(
                architectures=(
                    ["Qwen3_5ForConditionalGeneration"]
                    if architectures is None
                    else architectures
                ),
                model_type=model_type,
            ),
        ),
    )


def test_qwen35_vlm_weight_sharing_zero_duplication_and_adapter_dispatch():
    torch.manual_seed(7)
    model = _MockQwen35ForConditionalGeneration(
        vocab=256, hidden=32, expect_mrope=True, layer_scale=True
    )
    vllm_config = _mock_vllm_config(hidden=32)

    ok, reason = check_model_compatibility(model, vllm_config)
    assert ok, reason

    fork_runner = ForkPrefillRunner(
        vllm_config,
        torch.device("cpu"),
        max_num_reqs=8,
        uses_mrope=True,
        enforce_eager=True,
        bucket_ladder=(128, 256),
    )
    fork_runner.bind_model(model)
    assert fork_runner.supported
    assert fork_runner._embed_tokens is model.language_model.model.embed_tokens
    assert fork_runner._norm is model.language_model.model.norm
    assert fork_runner._layers == list(model.language_model.model.layers)

    # Zero weight duplication: every parameter inside bound layers shares
    # exact tensor identity with the loaded model.
    model_param_ids = {id(p) for p in model.parameters()}
    for layer in fork_runner._layers:
        for p in layer.parameters():
            assert id(p) in model_param_ids

    prefix = [5 + (i % 60) for i in range(48)]
    sfx_a = [100, 101, 102, 103]
    sfx_b = [120, 121, 122]
    plan = ForkStepPlan(
        groups=[
            ForkGroup(
                prefix_token_ids=prefix,
                branch_req_ids=["a", "b"],
                branch_suffix_token_ids=[sfx_a, sfx_b],
            )
        ],
        total_packed_tokens=len(prefix) + len(sfx_a) + len(sfx_b),
        num_reqs=2,
    )
    staged_fork = stage_fork_plan(
        plan, ["a", "b"], bucket_len=128, uses_mrope=True, r_max=8
    )
    out_fork = fork_runner._run_compiled_backbone(staged_fork, 128)
    assert model.language_model.model.layers[
        1
    ].self_attn.rotary_emb.seen_position_shapes == [(3, 128)]

    for row_idx, full_seq in enumerate((prefix + sfx_a, prefix + sfx_b)):
        indep_ref = _independent_mock_backbone_forward(
            model.language_model.model, full_seq, uses_mrope=True
        )
        solo_plan = ForkStepPlan(
            groups=[
                ForkGroup(
                    prefix_token_ids=full_seq,
                    branch_req_ids=["solo"],
                    branch_suffix_token_ids=[[]],
                )
            ],
            total_packed_tokens=len(full_seq),
            num_reqs=1,
        )
        staged_solo = stage_fork_plan(
            solo_plan, ["solo"], bucket_len=128, uses_mrope=True, r_max=8
        )
        out_solo = fork_runner._run_compiled_backbone(staged_solo, 128)
        assert (out_solo[0] - indep_ref).abs().max().item() < 1e-4
        assert (out_fork[row_idx] - out_solo[0]).abs().max().item() < 1e-4


def test_fork_runner_execute_reuses_runner_select_sample_hidden_states():
    torch.manual_seed(13)
    vocab, hidden, max_num_reqs = 256, 32, 16
    model = _MockQwen35ForConditionalGeneration(
        vocab=vocab, hidden=hidden, expect_mrope=True, layer_scale=False
    )
    vllm_config = _mock_vllm_config(hidden=hidden)
    fork_runner = ForkPrefillRunner(
        vllm_config,
        torch.device("cpu"),
        max_num_reqs=max_num_reqs,
        uses_mrope=True,
        enforce_eager=True,
        bucket_ladder=(128, 256),
    )
    fork_runner.bind_model(model)
    assert fork_runner.supported

    prefix = [10 + (i % 50) for i in range(40)]
    sfx_0 = [70, 71, 72]
    sfx_1 = [80, 81, 82, 83]
    sfx_2 = [90, 91]
    plan = ForkStepPlan(
        groups=[
            ForkGroup(
                prefix_token_ids=prefix,
                branch_req_ids=["r0", "r1", "r2"],
                branch_suffix_token_ids=[sfx_0, sfx_1, sfx_2],
            )
        ],
        total_packed_tokens=len(prefix) + len(sfx_0) + len(sfx_1) + len(sfx_2),
        num_reqs=3,
    )
    sched_out = _build_fork_scheduler_output(
        scheduled_new_reqs=[],
        num_scheduled_tokens={"r0": 43, "r1": 44, "r2": 42},
        total_num_scheduled_tokens=129,
        finished_req_ids=set(),
        preempted_req_ids=None,
        fork_plan=plan,
    )

    req_order = ["r2", "r0", "r1"]
    seen_hidden_shapes: list[tuple[int, ...]] = []
    select_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _select_sample(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        select_calls.append((tuple(h.shape), tuple(idx.shape)))
        return torch.index_select(h, 0, idx)

    def _compute_logits(hidden_padded: torch.Tensor) -> torch.Tensor:
        seen_hidden_shapes.append(tuple(hidden_padded.shape))
        return model.compute_logits(hidden_padded)

    fake_runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=3, req_ids=req_order + [None] * 13),
        max_num_reqs=max_num_reqs,
        select_sample_hidden_states=_select_sample,
        compute_logits_from_hidden_states=_compute_logits,
        execute_model_state=None,
    )

    ret = fork_runner.execute(fake_runner, sched_out)
    assert ret is None

    expected_padded = _get_padded_num_reqs_with_upper_limit(3, max_num_reqs)
    assert select_calls == [((max_num_reqs, hidden), (expected_padded,))]
    assert seen_hidden_shapes == [(expected_padded, hidden)]

    state = fake_runner.execute_model_state
    assert isinstance(state, ExecuteModelState)
    assert state.scheduler_output is sched_out
    assert state.num_reqs_list == [3]
    assert len(state.logits_list) == 1
    assert state.logits_list[0].shape == (expected_padded, vocab)

    seqs_by_id = {"r0": prefix + sfx_0, "r1": prefix + sfx_1, "r2": prefix + sfx_2}
    for row_idx, req_id in enumerate(req_order):
        indep_hidden = _independent_mock_backbone_forward(
            model.language_model.model, seqs_by_id[req_id], uses_mrope=True
        )
        indep_logits = model.compute_logits(indep_hidden.unsqueeze(0))[0]
        assert (state.logits_list[0][row_idx] - indep_logits).abs().max().item() < 1e-4


def test_tpu_runner_execute_model_routes_fork_plan_and_guards_missing_runner():
    plan = ForkStepPlan(
        groups=[
            ForkGroup(
                prefix_token_ids=[1, 2, 3],
                branch_req_ids=["r0"],
                branch_suffix_token_ids=[[]],
            )
        ],
        total_packed_tokens=3,
        num_reqs=1,
    )
    fork_sched_out = _build_fork_scheduler_output(
        scheduled_new_reqs=[],
        num_scheduled_tokens={"r0": 3},
        total_num_scheduled_tokens=3,
        finished_req_ids=set(),
        preempted_req_ids=None,
        fork_plan=plan,
    )
    assert isinstance(fork_sched_out, ForkSchedulerOutput)

    def _make_stub_runner():
        runner = TPUModelRunner.__new__(TPUModelRunner)
        runner.execute_model_state = None
        runner._adaptive_verification = None
        runner._update_states = MagicMock()
        runner._routed_experts = None
        runner.scheduler_config = SimpleNamespace(async_scheduling=False)
        runner._mtp_prefill_only = False
        runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
        runner._dp_lockstep_enabled = MagicMock(return_value=False)
        runner._fork_runner = MagicMock()
        runner._fork_runner.execute.return_value = None
        runner._reorder_batch_for_rpa = MagicMock(side_effect=RuntimeError("rpa_path"))
        return runner

    runner_ok = _make_stub_runner()
    assert TPUModelRunner.execute_model(runner_ok, fork_sched_out) is None
    runner_ok._update_states.assert_called_once_with(fork_sched_out)
    runner_ok._fork_runner.execute.assert_called_once_with(runner_ok, fork_sched_out)
    runner_ok._reorder_batch_for_rpa.assert_not_called()

    runner_missing = _make_stub_runner()
    runner_missing._fork_runner = None
    with pytest.raises(RuntimeError, match="ForkPrefillRunner is not initialized"):
        TPUModelRunner.execute_model(runner_missing, fork_sched_out)
    runner_missing._reorder_batch_for_rpa.assert_not_called()


def test_tpu_model_runner_fork_initialization_disabled_and_enabled():
    """Verify real TPUModelRunner._init_fork_runner / _bind_fork_runner hooks."""

    def _make_runner(cfg):
        runner = TPUModelRunner.__new__(TPUModelRunner)
        runner.vllm_config = cfg
        runner.cache_config = cfg.cache_config
        runner.device = torch.device("cpu")
        runner.max_num_reqs = 4
        runner.uses_mrope = True
        runner.enforce_eager = True
        runner.mesh = None
        runner.lora_slot_write_hbm_bytes = MagicMock(return_value=0)
        runner.pp_handoff_hbm_reserve_bytes = MagicMock(return_value=0)
        runner.num_tokens_paddings = []
        runner.num_reqs_max_model_len = 1
        return runner

    # 1. Disabled: _fork_runner stays None and HBM reserve is 0.
    cfg_off = _mock_vllm_config(hidden=32)
    cfg_off.additional_config = {}
    runner_off = _make_runner(cfg_off)
    runner_off._init_fork_runner(cfg_off)
    assert runner_off._fork_runner is None
    assert runner_off.post_profile_hbm_reserves().fork_prefill == 0

    # 2. Prefix caching enabled: _fork_runner stays None (no dead HBM/precompile).
    cfg_pc = _mock_vllm_config(hidden=32)
    cfg_pc.additional_config = {"tpu_fork_prefill": True}
    cfg_pc.cache_config.enable_prefix_caching = True
    runner_pc = _make_runner(cfg_pc)
    runner_pc._init_fork_runner(cfg_pc)
    assert runner_pc._fork_runner is None
    assert runner_pc.post_profile_hbm_reserves().fork_prefill == 0

    # 3. Enabled without prefix caching: _init_fork_runner creates it and
    # _bind_fork_runner binds the loaded model in place.
    cfg_on = _mock_vllm_config(hidden=32)
    cfg_on.additional_config = {"tpu_fork_prefill": True}
    model = _MockQwen35ForConditionalGeneration(vocab=128, hidden=32)
    runner_on = _make_runner(cfg_on)
    runner_on._init_fork_runner(cfg_on)
    assert isinstance(runner_on._fork_runner, ForkPrefillRunner)
    runner_on.model = model
    runner_on._bind_fork_runner()
    assert runner_on._fork_runner.supported is True
    assert len(runner_on._fork_runner._layers) == 2
    assert runner_on.post_profile_hbm_reserves().fork_prefill > 0


def test_fork_runner_strict_compatibility_and_rmax1_precompile_and_compile_trace(
    monkeypatch,
):
    torch.manual_seed(19)
    vllm_config = _mock_vllm_config(hidden=32)

    for bad_arch, bad_type in (
        ("Gemma4ForConditionalGeneration", "gemma4"),
        ("DeepseekV3ForCausalLM", "deepseek_v3"),
        ("Qwen2VLForConditionalGeneration", "qwen2"),
        ("LlamaForSequenceClassification", "llama"),
        ("Qwen3_5MoeForConditionalGeneration", "qwen3_5_moe"),
    ):
        bad_cfg = _mock_vllm_config(
            hidden=32,
            architectures=[bad_arch],
            model_type=bad_type,
        )
        ok_arch, reason_arch = check_model_compatibility(
            _MockQwen35ForConditionalGeneration(vocab=128, hidden=32), bad_cfg
        )
        assert not ok_arch and "SUPPORTED_FORK_ARCHITECTURES" in reason_arch

    mxfp4_model = _MockQwen35ForConditionalGeneration(vocab=128, hidden=32)
    experts_mod = nn.Module()
    experts_mod.quant_method = VllmCompressedTensorsW4ANMxfp4MoEMethod.__new__(
        VllmCompressedTensorsW4ANMxfp4MoEMethod
    )
    mxfp4_model.language_model.model.layers[1].mlp.experts = experts_mod
    ok_mx, reason_mx = check_model_compatibility(mxfp4_model, vllm_config)
    assert not ok_mx and "MXFP4" in reason_mx

    for attr_path, value, match in (
        ("sliding_window", 4096, "sliding_window"),
        ("logits_soft_cap", 30.0, "logits_soft_cap"),
        ("sinks", torch.zeros(4), "sinks"),
        ("kv_sharing_target_layer_name", "layers.0", "KV sharing"),
        ("use_causal_mask", False, "non-causal"),
    ):
        bad_model = _MockQwen35ForConditionalGeneration(vocab=128, hidden=32)
        setattr(
            bad_model.language_model.model.layers[1].self_attn.attn.impl,
            attr_path,
            value,
        )
        bad_runner = ForkPrefillRunner(
            vllm_config,
            torch.device("cpu"),
            max_num_reqs=4,
            uses_mrope=True,
            enforce_eager=True,
            bucket_ladder=(512,),
        )
        with pytest.raises(NotImplementedError, match=match):
            bad_runner.bind_model(bad_model)

    # Layer with no supported attention/GDN module fails fast.
    bad_cls_model = _MockQwen35ForConditionalGeneration(vocab=128, hidden=32)
    bad_cls_model.language_model.model.layers[1] = nn.Module()
    ok_cls, reason_cls = check_model_compatibility(bad_cls_model, vllm_config)
    assert not ok_cls and "no supported Pallas attention or GDN" in reason_cls

    # Non-Pallas attention backend fails fast.
    bad_backend_model = _MockQwen35ForConditionalGeneration(vocab=128, hidden=32)
    bad_backend_model.language_model.model.layers[
        1
    ].self_attn.attn.impl = SimpleNamespace()
    ok_be, reason_be = check_model_compatibility(bad_backend_model, vllm_config)
    assert not ok_be and "unsupported attention backend" in reason_be

    # use_direct_call=False fails fast.
    bad_direct_model = _MockQwen35ForConditionalGeneration(vocab=128, hidden=32)
    bad_direct_model.language_model.model.layers[
        1
    ].self_attn.attn.use_direct_call = False
    ok_dc, reason_dc = check_model_compatibility(bad_direct_model, vllm_config)
    assert not ok_dc and "use_direct_call=False" in reason_dc

    # r_max=1 precompiles cleanly under fullgraph=True with pure-tensor kernel
    # boundaries (matching TPU ops) through the real adapter dispatch paths.
    model = _MockQwen35ForConditionalGeneration(vocab=128, hidden=32)
    runner_r1 = ForkPrefillRunner(
        vllm_config,
        torch.device("cpu"),
        max_num_reqs=1,
        uses_mrope=True,
        enforce_eager=False,
        bucket_ladder=(32,),
    )
    assert runner_r1.p_max == 1
    assert runner_r1.b_max == 1
    runner_r1.bind_model(model)
    assert runner_r1.supported

    monkeypatch.setattr(
        fork_attention_op,
        "fork_attention",
        lambda q, k, v, ranges, scaling, tpu_op=None: q,
    )
    monkeypatch.setattr(
        gdn_attention_op,
        "gdn_fork_forward",
        lambda qkv, *args, n_v, d_v, **kwargs: torch.zeros(
            qkv.shape[0], n_v, d_v, dtype=qkv.dtype, device=qkv.device
        ),
    )
    runner_r1._compiled_backbone = torch.compile(
        runner_r1._fork_forward_backbone, backend="eager", fullgraph=True
    )
    runner_r1.precompile(
        [1],
        hidden_states_dtype=torch.float32,
        select_sample_hidden_states=lambda h, idx: torch.index_select(h, 0, idx),
    )
    assert 32 in runner_r1._compiled_buckets


@pytest.mark.parametrize(
    ("arch", "model_type", "apply_qk_norm", "use_qkv_bias_padded"),
    [
        ("Qwen3ForCausalLM", "qwen3", True, False),
        ("Qwen2ForCausalLM", "qwen2", True, False),
        ("Qwen2ForCausalLM", "qwen2", False, False),
        ("Qwen2ForCausalLM", "qwen2", False, True),
        ("LlamaForCausalLM", "llama", False, False),
    ],
)
def test_fork_runner_pure_full_attention_dense_models_cpu_parity(
    arch: str,
    model_type: str,
    apply_qk_norm: bool,
    use_qkv_bias_padded: bool,
):
    """Validate pure full-attention dense models via real Pallas adapter dispatch."""
    torch.manual_seed(41)
    vocab, hidden, d = 128, 32, 8
    hq = 6 if use_qkv_bias_padded else 4
    hkv = 2

    class _PureModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, hidden)
            self.model.layers = nn.ModuleList(
                [
                    _MockDecoderLayer(
                        i,
                        hidden,
                        "full_attention",
                        expect_mrope=False,
                        attn_output_gate=False,
                        apply_qk_norm=apply_qk_norm,
                        num_heads=hq,
                        num_kv_heads=hkv,
                        head_dim=d,
                        qkv_bias=use_qkv_bias_padded,
                    )
                    for i in range(2)
                ]
            )
            self.model.norm = _MockRMSNorm(hidden)
            self.model.start_layer = 0
            self.model.end_layer = 2

    cfg = _mock_vllm_config(hidden=hidden, architectures=[arch], model_type=model_type)
    model = _PureModel()
    ok, reason = check_model_compatibility(model, cfg)
    assert ok, reason

    runner = ForkPrefillRunner(
        cfg,
        torch.device("cpu"),
        max_num_reqs=4,
        uses_mrope=False,
        enforce_eager=True,
        bucket_ladder=(128,),
    )
    runner.bind_model(model)
    assert len(runner._full_attn_bindings) == 2
    assert len(runner._gdn_bindings) == 0

    prefix = [1 + (i % 50) for i in range(36)]
    sfx_a, sfx_b = [60, 61, 62, 63], [70, 71, 72]
    plan = ForkStepPlan(
        groups=[
            ForkGroup(
                prefix_token_ids=prefix,
                branch_req_ids=["a", "b"],
                branch_suffix_token_ids=[sfx_a, sfx_b],
            )
        ],
        total_packed_tokens=len(prefix) + len(sfx_a) + len(sfx_b),
        num_reqs=2,
    )
    staged_fork = stage_fork_plan(
        plan, ["a", "b"], bucket_len=128, uses_mrope=False, r_max=4
    )
    out_fork = runner._run_compiled_backbone(staged_fork, 128)
    for idx, full in enumerate((prefix + sfx_a, prefix + sfx_b)):
        indep_ref = _independent_mock_backbone_forward(
            model.model, full, uses_mrope=False
        )
        assert (out_fork[idx] - indep_ref).abs().max().item() < 1e-4

    if arch == "Qwen2ForCausalLM":
        model.model.layers[0].self_attn.dual_chunk_attention_config = {
            "chunk_size": 4096
        }
        ok_dc, reason_dc = check_model_compatibility(model, cfg)
        assert not ok_dc and "dual_chunk_attention" in reason_dc


def test_fork_runner_sparse_moe_context_parity_and_guards():
    """Validate sparse MoE models receive active forward & model-wrapper contexts."""
    arch, model_type = "Qwen3MoeForCausalLM", "qwen3_moe"
    torch.manual_seed(53)
    vocab, hidden = 128, 32
    seen_contexts: list[tuple[bool, object]] = []

    class _MockSparseMoeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(hidden, 4, bias=False)
            self.experts_w1 = nn.ModuleList(
                [nn.Linear(hidden, hidden, bias=False) for _ in range(4)]
            )
            self.shared_expert = nn.Linear(hidden, hidden, bias=False)
            self.experts = SimpleNamespace(
                moe_config=SimpleNamespace(is_sequence_parallel=False)
            )
            self.is_sequence_parallel = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if not torch.compiler.is_compiling():
                wctx = get_vllm_model_wrapper_context()
                seen_contexts.append((is_forward_context_available(), wctx.mesh))
            probs = torch.softmax(self.gate(x), dim=-1)
            top_w, top_i = torch.topk(probs, k=2, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
            out = self.shared_expert(x)
            for e_idx, exp in enumerate(self.experts_w1):
                mask = (top_i == e_idx).to(x.dtype)
                weight = (top_w * mask).sum(dim=-1, keepdim=True)
                out = out + weight * F.silu(exp(x))
            return out

    class _MockMoeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            backbone = nn.Module()
            backbone.embed_tokens = nn.Embedding(vocab, hidden)
            backbone.layers = nn.ModuleList(
                [
                    _MockDecoderLayer(
                        i,
                        hidden,
                        "full_attention",
                        expect_mrope=False,
                        attn_output_gate=False,
                        apply_qk_norm=True,
                        mlp=_MockSparseMoeBlock(),
                    )
                    for i in range(2)
                ]
            )
            backbone.norm = _MockRMSNorm(hidden)
            backbone.start_layer = 0
            backbone.end_layer = 2
            self.model = backbone
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

    cfg = _mock_vllm_config(hidden=hidden, architectures=[arch], model_type=model_type)
    model = _MockMoeModel()
    ok, reason = check_model_compatibility(model, cfg)
    assert ok, reason

    sentinel_mesh = object()
    runner = ForkPrefillRunner(
        cfg,
        torch.device("cpu"),
        max_num_reqs=4,
        uses_mrope=False,
        enforce_eager=True,
        bucket_ladder=(64,),
        mesh=sentinel_mesh,
    )
    runner.bind_model(model)
    runner.enforce_eager = False
    select_warmed: list[int] = []
    runner.precompile(
        [2, 4],
        hidden_states_dtype=torch.float32,
        select_sample_hidden_states=lambda h, idx: (
            select_warmed.append(int(idx.shape[0])) or torch.index_select(h, 0, idx)
        ),
    )
    assert 64 in runner._compiled_buckets
    assert select_warmed == [2]
    assert seen_contexts and all(
        avail and m is sentinel_mesh for avail, m in seen_contexts
    )
    precompile_count = len(seen_contexts)

    # Verify fullgraph torch.compile traces cleanly through real adapter
    # dispatch and triggers zero Dynamo guard-miss recompilations across
    # distinct fork plans on the same bucket.
    from torch._dynamo.testing import CompileCounter

    counter = CompileCounter()
    compiled_runner = ForkPrefillRunner(
        cfg,
        torch.device("cpu"),
        max_num_reqs=4,
        uses_mrope=False,
        enforce_eager=False,
        bucket_ladder=(64,),
        mesh=sentinel_mesh,
    )
    compiled_runner.bind_model(model)
    compiled_runner._compiled_backbone = torch.compile(
        compiled_runner._fork_forward_backbone,
        backend=counter,
        fullgraph=True,
        dynamic=False,
    )
    compiled_runner.precompile([2, 4], hidden_states_dtype=torch.float32)
    assert 64 in compiled_runner._compiled_buckets
    assert counter.frame_count == 1

    # Execute a second and third distinct fork plan on the same bucket:
    # frame_count must remain 1 (0 Dynamo guard-miss recompilations).
    plan_step2 = ForkStepPlan(
        groups=[
            ForkGroup(
                prefix_token_ids=[3, 4, 5, 6, 7, 8],
                branch_req_ids=["s0", "s1"],
                branch_suffix_token_ids=[[9, 10], [11, 12, 13]],
            )
        ],
        total_packed_tokens=11,
        num_reqs=2,
    )
    staged_step2 = stage_fork_plan(
        plan_step2, ["s0", "s1"], bucket_len=64, uses_mrope=False, r_max=4
    )
    compiled_runner._run_compiled_backbone(staged_step2, 64)
    assert counter.frame_count == 1

    plan_step3 = ForkStepPlan(
        groups=[
            ForkGroup(
                prefix_token_ids=[15, 16, 17, 18, 19],
                branch_req_ids=["t0"],
                branch_suffix_token_ids=[[]],
            )
        ],
        total_packed_tokens=5,
        num_reqs=1,
    )
    staged_step3 = stage_fork_plan(
        plan_step3, ["t0"], bucket_len=64, uses_mrope=False, r_max=4
    )
    compiled_runner._run_compiled_backbone(staged_step3, 64)
    assert counter.frame_count == 1

    prefix = [1 + (i % 40) for i in range(28)]
    sfx_a, sfx_b = [50, 51, 52], [60, 61]
    plan = ForkStepPlan(
        groups=[
            ForkGroup(
                prefix_token_ids=prefix,
                branch_req_ids=["r0", "r1"],
                branch_suffix_token_ids=[sfx_a, sfx_b],
            )
        ],
        total_packed_tokens=len(prefix) + len(sfx_a) + len(sfx_b),
        num_reqs=2,
    )
    sched_out = _build_fork_scheduler_output(
        scheduled_new_reqs=[],
        num_scheduled_tokens={
            "r0": len(prefix) + len(sfx_a),
            "r1": len(prefix) + len(sfx_b),
        },
        total_num_scheduled_tokens=len(prefix) + len(sfx_a) + len(sfx_b),
        finished_req_ids=set(),
        preempted_req_ids=None,
        fork_plan=plan,
    )
    fake_tpu_runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=2, req_ids=["r0", "r1"]),
        max_num_reqs=4,
        select_sample_hidden_states=lambda h, idx: torch.index_select(h, 0, idx),
        compute_logits_from_hidden_states=lambda h: model.lm_head(h),
        execute_model_state=None,
    )
    runner.execute(fake_tpu_runner, sched_out)
    assert len(seen_contexts) > precompile_count
    assert all(avail and m is sentinel_mesh for avail, m in seen_contexts)
    assert isinstance(fake_tpu_runner.execute_model_state, ExecuteModelState)
    fork_logits = fake_tpu_runner.execute_model_state.logits_list[0]

    for idx, full in enumerate((prefix + sfx_a, prefix + sfx_b)):
        with (
            set_forward_context(None, cfg, num_tokens=len(full)),
            set_vllm_model_wrapper_context(
                mesh=sentinel_mesh, vllm_config=cfg, kv_cache_bundle=None
            ),
        ):
            indep_hidden = _independent_mock_backbone_forward(
                model.model, full, uses_mrope=False
            )
        indep_logits = model.lm_head(indep_hidden.unsqueeze(0))
        assert (fork_logits[idx] - indep_logits[0]).abs().max().item() < 1e-4

    # Negative controls: MoE guards fail fast.
    cfg_sp = _mock_vllm_config(
        hidden=hidden, architectures=[arch], model_type=model_type
    )
    cfg_sp.parallel_config.use_sequence_parallel_moe = True
    ok_sp, reason_sp = check_model_compatibility(model, cfg_sp)
    assert not ok_sp and "sequence-parallel MoE" in reason_sp

    cfg_aux = _mock_vllm_config(
        hidden=hidden, architectures=[arch], model_type=model_type
    )
    cfg_aux.aux_output_config.enabled = True
    ok_aux, reason_aux = check_model_compatibility(model, cfg_aux)
    assert not ok_aux and "aux_output_config" in reason_aux

    first_layer = model.model.layers[0]
    first_layer.use_attn_reduce_scatter_for_moe = True
    ok_rs, reason_rs = check_model_compatibility(model, cfg)
    assert not ok_rs and "use_attn_reduce_scatter_for_moe" in reason_rs
    first_layer.use_attn_reduce_scatter_for_moe = False

    first_layer.uses_sharded_residual = True
    ok_sr, reason_sr = check_model_compatibility(model, cfg)
    assert not ok_sr and "uses_sharded_residual" in reason_sr
    first_layer.uses_sharded_residual = False

    first_layer.mlp.is_sequence_parallel = True
    ok_mlp_sp, reason_mlp_sp = check_model_compatibility(model, cfg)
    assert not ok_mlp_sp and "sequence-parallel MoE" in reason_mlp_sp
    first_layer.mlp.is_sequence_parallel = False

    first_layer.mlp.experts.moe_config.is_sequence_parallel = True
    ok_exp_sp, reason_exp_sp = check_model_compatibility(model, cfg)
    assert not ok_exp_sp and "sequence-parallel MoE" in reason_exp_sp


def test_stage_fork_plan_mrope_and_req_id_ordering():
    shared = list(range(300))
    reqs = [
        SimpleNamespace(request_id="req_a", prompt_token_ids=shared + [10, 11]),
        SimpleNamespace(request_id="req_b", prompt_token_ids=shared + [20, 21, 22]),
    ]
    plan, _ = build_fork_step_plan(reqs, max_tokens=1024, max_reqs=8)
    assert len(plan.groups) == 1

    staged = stage_fork_plan(
        plan,
        ["req_b", "req_a"],
        bucket_len=512,
        uses_mrope=True,
        r_max=8,
    )
    assert staged["positions"].shape == (3, 512)
    np.testing.assert_array_equal(staged["positions"][0], staged["positions"][1])
    np.testing.assert_array_equal(staged["positions"][0], staged["positions"][2])
    assert int(staged["reads"][0]) == 304
    assert int(staged["reads"][1]) == 301
    assert staged["positions"][0, 300:302].tolist() == [300, 301]
    assert staged["positions"][0, 302:305].tolist() == [300, 301, 302]


def test_fork_runner_hbm_reserve_scaling_and_tpu_runner_hooks():
    with pytest.raises(TypeError):
        utils.HbmReserves(  # type: ignore[call-arg]
            kv_connector=1, lora_slot_write=2, pp_handoff=3, routed_experts=4
        )
    r_fork = utils.HbmReserves(
        kv_connector=1,
        lora_slot_write=2,
        pp_handoff=3,
        routed_experts=4,
        fork_prefill=5,
    )
    assert sum(r_fork) == 15

    # Small dense model (Qwen3-0.6B scale) stays well under 512 MiB total at
    # 4k, and eager mode still reserves peak single-step activation scratch.
    small_cfg = _mock_vllm_config(
        hidden=1024,
        num_layers=28,
        dtype=torch.bfloat16,
        architectures=["Qwen3ForCausalLM"],
        model_type="qwen3",
    )
    small_compiled = ForkPrefillRunner(
        small_cfg,
        torch.device("cpu"),
        max_num_reqs=64,
        uses_mrope=False,
        enforce_eager=False,
        bucket_ladder=(512, 1024, 2048, 4096),
    )
    small_eager = ForkPrefillRunner(
        small_cfg,
        torch.device("cpu"),
        max_num_reqs=64,
        uses_mrope=False,
        enforce_eager=True,
        bucket_ladder=(512, 1024, 2048, 4096),
    )
    assert small_eager.hbm_reserve_bytes() > 0
    assert small_compiled.hbm_reserve_bytes() > small_eager.hbm_reserve_bytes()
    # Qwen3-0.6B scale stays well under 512 MiB total across the 4k ladder.
    assert small_compiled.hbm_reserve_bytes() < 512 * 1024 * 1024

    # Larger model / GDN scratch increases reserve proportionally.
    big_cfg = _mock_vllm_config(
        hidden=5120,
        num_layers=64,
        tp_size=2,
        dtype=torch.bfloat16,
    )
    big_compiled = ForkPrefillRunner(
        big_cfg,
        torch.device("cpu"),
        max_num_reqs=64,
        uses_mrope=True,
        enforce_eager=False,
        bucket_ladder=(512, 1024, 2048, 4096),
    )
    assert big_compiled.hbm_reserve_bytes() > small_compiled.hbm_reserve_bytes()

    # Binding a model with GDN layers adds the (p_max + 1) GDN state scratch.
    gdn_model = _MockQwen35ForConditionalGeneration(vocab=128, hidden=32)
    gdn_cfg = _mock_vllm_config(hidden=32, num_layers=2, dtype=torch.bfloat16)
    gdn_runner = ForkPrefillRunner(
        gdn_cfg,
        torch.device("cpu"),
        max_num_reqs=8,
        uses_mrope=True,
        enforce_eager=True,
        bucket_ladder=(512,),
    )
    before_bind = gdn_runner.hbm_reserve_bytes()
    gdn_runner.bind_model(gdn_model)
    after_bind = gdn_runner.hbm_reserve_bytes()
    assert after_bind > before_bind

    # TPUModelRunner.post_profile_hbm_reserves() forwards _fork_runner reserve.
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.vllm_config = small_cfg
    runner.lora_slot_write_hbm_bytes = MagicMock(return_value=0)
    runner.pp_handoff_hbm_reserve_bytes = MagicMock(return_value=0)
    runner.num_tokens_paddings = []
    runner.max_num_reqs = 4
    runner.num_reqs_max_model_len = 1

    runner._fork_runner = None
    assert runner.post_profile_hbm_reserves().fork_prefill == 0
    runner._fork_runner = small_eager
    assert runner.post_profile_hbm_reserves().fork_prefill == (
        small_eager.hbm_reserve_bytes()
    )
    runner._fork_runner = small_compiled
    assert runner.post_profile_hbm_reserves().fork_prefill == (
        small_compiled.hbm_reserve_bytes()
    )

    # TPUModelRunner._precompile_fork_prefill() warms logits helper + fork
    # buckets and passes runner.select_sample_hidden_states.
    runner._fork_runner = MagicMock(supported=True)
    runner.get_pcp_planner = MagicMock(
        return_value=SimpleNamespace(uses_selected_logits_hidden_states=False)
    )
    runner._precompile_compute_logits_from_hidden_states = MagicMock()
    runner._precompile_timed = MagicMock(return_value=nullcontext())
    runner.num_reqs_paddings = [2, 4]
    runner._hidden_states_dtype = torch.bfloat16
    runner._precompile_fork_prefill()
    runner._precompile_compute_logits_from_hidden_states.assert_called_once()
    runner._fork_runner.precompile.assert_called_once_with(
        [2, 4],
        hidden_states_dtype=torch.bfloat16,
        select_sample_hidden_states=runner.select_sample_hidden_states,
    )


def test_fork_runner_precompile_clamps_positions_below_max_model_len():
    torch.manual_seed(29)
    cfg = _mock_vllm_config(hidden=32, max_model_len=64)
    model = _MockQwen35ForConditionalGeneration(vocab=128, hidden=32, expect_mrope=True)
    runner = ForkPrefillRunner(
        cfg,
        torch.device("cpu"),
        max_num_reqs=4,
        uses_mrope=True,
        enforce_eager=False,
        bucket_ladder=(512,),
    )
    # Bypass resolve_fork_bucket_ladder's >= 512 check in bind_model for this
    # synthetic max_model_len=64 position-clamping unit test.
    with patch.object(
        fork_runner_mod, "resolve_fork_bucket_ladder", return_value=(512,)
    ):
        runner.bind_model(model)

    seen_max_positions: list[int] = []

    def _capture_backbone(input_ids, positions, reads):
        seen_max_positions.append(int(positions.max().item()))
        return torch.zeros((runner.r_max, 32), dtype=torch.float32)

    runner._compiled_backbone = _capture_backbone
    runner.precompile([2, 4], hidden_states_dtype=torch.float32)
    assert 512 in runner._compiled_buckets
    assert seen_max_positions and all(pos < 64 for pos in seen_max_positions)


def test_fork_runner_multi_group_and_empty_suffix_parity():
    torch.manual_seed(37)
    cfg = _mock_vllm_config(hidden=32)
    model = _MockQwen35ForConditionalGeneration(vocab=256, hidden=32, expect_mrope=True)
    runner = ForkPrefillRunner(
        cfg,
        torch.device("cpu"),
        max_num_reqs=8,
        uses_mrope=True,
        enforce_eager=True,
        bucket_ladder=(128,),
    )
    runner.bind_model(model)

    p0 = [1 + (i % 40) for i in range(24)]
    p1 = [50 + (i % 40) for i in range(20)]
    sfx_1a = [100, 101, 102]
    sfx_1b = [110, 111]
    plan = ForkStepPlan(
        groups=[
            ForkGroup(
                prefix_token_ids=p0,
                branch_req_ids=["g0_a", "g0_b"],
                branch_suffix_token_ids=[[], []],
            ),
            ForkGroup(
                prefix_token_ids=p1,
                branch_req_ids=["g1_a", "g1_b"],
                branch_suffix_token_ids=[sfx_1a, sfx_1b],
            ),
        ],
        total_packed_tokens=len(p0) + len(p1) + len(sfx_1a) + len(sfx_1b),
        num_reqs=4,
    )
    req_order = ["g1_b", "g0_a", "g1_a", "g0_b"]
    staged = stage_fork_plan(plan, req_order, bucket_len=128, uses_mrope=True, r_max=8)
    out_fork = runner._run_compiled_backbone(staged, 128)

    expected_seqs = {
        "g0_a": p0,
        "g0_b": p0,
        "g1_a": p1 + sfx_1a,
        "g1_b": p1 + sfx_1b,
    }
    for row_idx, req_id in enumerate(req_order):
        indep_hidden = _independent_mock_backbone_forward(
            model.language_model.model, expected_seqs[req_id], uses_mrope=True
        )
        assert (out_fork[row_idx] - indep_hidden).abs().max().item() < 1e-4


def test_bind_model_selects_fallback_tiles_on_16mib_vmem(monkeypatch):
    """On 16 MiB VMEM with groups=16, head_dim=256, bf16, bind_model selects
    fallback (128, 512) tiles via select_fork_attention_block_sizes."""
    from vllm_torchtpu.kernels.fork_attention import kernel as fk

    hidden, hq, hkv, d = 32, 16, 1, 256

    class _BigGqaModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(64, hidden)
            self.model.layers = nn.ModuleList(
                [
                    _MockDecoderLayer(
                        0,
                        hidden,
                        "full_attention",
                        expect_mrope=False,
                        attn_output_gate=False,
                        apply_qk_norm=False,
                        num_heads=hq,
                        num_kv_heads=hkv,
                        head_dim=d,
                        mlp=nn.Identity(),
                    )
                ]
            )
            self.model.norm = _MockRMSNorm(hidden)
            self.model.start_layer = 0
            self.model.end_layer = 1

    cfg = _mock_vllm_config(
        hidden=hidden,
        architectures=["LlamaForCausalLM"],
        model_type="llama",
        dtype=torch.bfloat16,
    )

    monkeypatch.setattr(fk.jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(
        fk.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            vmem_capacity_bytes=16 * 1024 * 1024,
            smem_capacity_bytes=1 * 1024 * 1024,
        ),
        raising=False,
    )
    op_tiles: list[tuple[int, int]] = []
    observed_seq_lens: list[int | None] = []
    orig_select = fork_attention_op.select_fork_attention_block_sizes

    def _spy_select(*args, **kwargs):
        observed_seq_lens.append(kwargs.get("seq_len"))
        tiles = orig_select(*args, **kwargs)
        op_tiles.append(tiles)
        return tiles

    def _spy_shared_op(op_prefix, key, wrapped_fn, out_shape_tail, *, donate_argnums):
        del op_prefix, wrapped_fn, out_shape_tail, donate_argnums
        assert key[1:3] == (128, 512)
        return lambda q, k, v, r: q

    monkeypatch.setattr(
        fork_attention_op, "select_fork_attention_block_sizes", _spy_select
    )
    monkeypatch.setattr(fork_attention_op, "get_shared_mamba_jax_op", _spy_shared_op)

    runner = ForkPrefillRunner(
        cfg,
        SimpleNamespace(type="tpu"),  # type: ignore[arg-type]
        max_num_reqs=4,
        uses_mrope=False,
        enforce_eager=True,
        bucket_ladder=(512, 20480),
    )
    runner.bind_model(_BigGqaModel())
    assert observed_seq_lens == [20480]
    assert op_tiles == [(128, 512)]
