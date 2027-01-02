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
"""Phase-2 Modeling V2 tests for GLM-Loop Decode DCP backbone, explicit SSA
EphemeralGkv dataflow (zero layer.__dict__ mutations), TP0/TP1 _dcp_is_rank0
graph identity, Decode EP32 SharedFeatures.moe_exchange_module, and retirement
of legacy models/vllm/glm_loop/."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn
from torch.fx.experimental.proxy_tensor import make_fx
from vllm.config.compilation import CompilationMode

import vllm_torchtpu
from scripts.glm54_bench.prepare import build_config
from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import cp_mla_attention
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import VllmTPUMLAAttention
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import (
    _moe_exchange_is_monolithic,
    _moe_exchange_shared_supported,
)
from vllm_torchtpu.models.glm_loop.experimental import (
    modeling_decode_dcp as decode_mod,
)
from vllm_torchtpu.models.glm_loop.experimental import (
    plan as glm_plan,
)
from vllm_torchtpu.models.glm_loop.experimental.adapter import (
    decode_dcp_mla as decode_mla_mod,
)
from vllm_torchtpu.models.glm_loop.experimental.adapter.decode_dcp_mla import (
    DecodeDCPCycle0MLAAttention,
    DecodeDCPCycle1MLAAttention,
)
from vllm_torchtpu.models.glm_loop.experimental.adapter.mla_common import EphemeralGkv
from vllm_torchtpu.models.glm_loop.experimental.parallel import (
    dcp_decode,
    moe_exchange,
)
from vllm_torchtpu.models.glm_loop.model import (
    GlmLoopForCausalLM,
    resolve_glm_loop_backbone_cls,
)

_SRC = Path(vllm_torchtpu.__file__).resolve().parent


class _Norm(nn.Module):
    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            return x
        return x + residual, x + residual


class _FakeMlaCore(VllmTPUMLAAttention):
    """Lightweight CPU subclass of VllmTPUMLAAttention for Decode SSA tests."""

    def __init__(self, slot: int) -> None:
        nn.Module.__init__(self)
        self.layer_name = f"model.layers.{slot}.self_attn.mla_attn"
        self.slot = slot
        self.mla_kv_spec = ()

    def forward(self, q, kv_c_normed, k_pe, output=None, *, prefix_gkv=None, **kwargs):
        del kv_c_normed, k_pe, output, prefix_gkv, kwargs
        return q[0]


def _make_decode_v2_builder(monkeypatch: pytest.MonkeyPatch):
    """Build GlmLoopDecodeDCPModel and GlmLoopGenericModel on CPU without MoE."""
    from vllm_torchtpu.models.glm_loop import layers as glm_layers
    from vllm_torchtpu.models.glm_loop import model as glm_model
    from vllm_torchtpu.models.glm_loop import modeling_generic as generic_mod

    pp = SimpleNamespace(
        rank_in_group=0, world_size=1, is_first_rank=True, is_last_rank=True
    )
    for mod in (generic_mod, glm_model):
        monkeypatch.setattr(mod, "get_pp_group", lambda: pp)
    for mod in (decode_mod, generic_mod):
        monkeypatch.setattr(mod, "current_platform", SimpleNamespace(device_type="cpu"))
        monkeypatch.setattr(mod, "RMSNorm", lambda *a, **k: _Norm())
        monkeypatch.setattr(mod, "VocabParallelEmbedding", nn.Identity)
    monkeypatch.setattr(glm_model, "ParallelLMHead", nn.Identity)
    monkeypatch.setattr(glm_model, "LogitsProcessor", nn.Identity)

    ssa_trace: list[tuple[str, int, EphemeralGkv | None]] = []

    class _FakeAttnWrapper(nn.Module):
        def __init__(self, slot: int, table: torch.Tensor, *, anchor: int = 0) -> None:
            super().__init__()
            self.slot = slot
            self.table = table
            self.anchor = anchor
            self.mla_attn = _FakeMlaCore(slot)

        def _assert_clean_dict(self) -> None:
            for forbidden in (
                "_loop_gkv_slot_ctx",
                "_capture_loop_gathered_kv",
                "_captured_loop_gathered_kv",
                "loop_source_mla_attn",
                "is_loop_source_mla_attn",
            ):
                assert forbidden not in self.mla_attn.__dict__, (
                    f"Forbidden side-channel key {forbidden} found on slot {self.slot}"
                )

        def forward(
            self,
            positions: torch.Tensor,
            hidden: torch.Tensor,
            _llama4: object = None,
        ) -> torch.Tensor:
            self._assert_clean_dict()
            rows = self.table[: hidden.shape[0]]
            if self.anchor:
                rows.copy_(positions[:, None] + self.anchor)
            return rows[:, :1].float() / 100

    def fake_cycle0_wrapper(wrapper, positions, hidden_states):
        out = wrapper(positions, hidden_states)
        gkv = EphemeralGkv(
            nope=torch.full(
                (positions.shape[0], 4, 2),
                int(positions[0].item()) * 100 + wrapper.slot,
                dtype=torch.int32,
            ),
            rope=torch.ones((positions.shape[0], 1, 2), dtype=torch.int32),
            kv_lens=torch.full(
                (positions.shape[0],), positions.shape[0], dtype=torch.int32
            ),
        )
        ssa_trace.append(("export", wrapper.slot, gkv))
        return out, gkv

    def fake_cycle1_wrapper(wrapper, positions, hidden_states, *, prefix_gkv):
        out = wrapper(positions, hidden_states)
        ssa_trace.append(("consume", wrapper.slot, prefix_gkv))
        return out

    monkeypatch.setattr(
        decode_mod, "forward_decode_cycle0_mla_wrapper", fake_cycle0_wrapper
    )
    monkeypatch.setattr(
        decode_mod, "forward_decode_cycle1_mla_wrapper", fake_cycle1_wrapper
    )

    class _FakeSourceAttn(nn.Module):
        def __init__(self, slot: int, table: torch.Tensor, *, anchor: int = 0) -> None:
            super().__init__()
            self.mla_attn = _FakeAttnWrapper(slot, table, anchor=anchor)

        def forward(self, positions, hidden_states, *_args):
            return self.mla_attn(positions, hidden_states)

    class _FakeLaterAttn(nn.Module):
        def __init__(
            self,
            *,
            source,
            prefix,
            topk_indices_buffer,
            window,
            bind_later_cycle_mla=None,
            **_kwargs,
        ) -> None:
            super().__init__()
            slot = int(prefix.split(".")[2])
            self.mla_attn = _FakeAttnWrapper(slot, topk_indices_buffer)
            if bind_later_cycle_mla is not None:
                bind_later_cycle_mla(
                    self.mla_attn.mla_attn,
                    source_mla=source.mla_attn.mla_attn,
                    window_size=window,
                    swa_kv_cache=True,
                    dcp_sharded=False,
                )

        def forward(self, positions, hidden_states, *_args):
            return self.mla_attn(positions, hidden_states)

    class _FakeSourceLayer(nn.Module):
        def __init__(self, *, config, prefix, topk_indices_buffer, **_kwargs) -> None:
            super().__init__()
            self.hidden_size = config.hidden_size
            self.routed_scaling_factor = 1.0
            self.layer_idx = int(prefix.rsplit(".", 1)[1])
            anchor = (
                self.layer_idx + 1
                if config.index_topk_pattern[self.layer_idx] == "F"
                else 0
            )
            self.self_attn = _FakeSourceAttn(
                self.layer_idx, topk_indices_buffer, anchor=anchor
            )
            self.input_layernorm = _Norm()
            self.post_attention_layernorm = _Norm()
            self.mlp = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            nn.init.constant_(self.mlp.weight, 0.01)

        def forward(self, positions, hidden_states, residual):
            if residual is None:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
            else:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)
            hidden_states = self.self_attn(positions, hidden_states)
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual
            )
            hidden_states = self.mlp(hidden_states)
            return hidden_states, residual

    monkeypatch.setattr(glm_layers, "DeepseekV2DecoderLayer", _FakeSourceLayer)
    monkeypatch.setattr(glm_layers, "DeepseekV2MLAAttention", _FakeSourceAttn)
    monkeypatch.setattr(glm_layers, "GlmLoopLaterCycleMLAAttention", _FakeLaterAttn)

    def make_layers_cpu(count, layer_fn, prefix):
        return (
            0,
            count,
            nn.ModuleList(layer_fn(prefix=f"{prefix}.{i}") for i in range(count)),
        )

    for mod in (decode_mod, generic_mod):
        monkeypatch.setattr(mod, "make_layers", make_layers_cpu)

    def build(*, profile: str, max_tokens: int = 1024) -> GlmLoopForCausalLM:
        cfg = SimpleNamespace(**build_config(full=False))
        cfg.hidden_size, cfg.rms_norm_eps = 4, 1e-6
        vllm_cfg = SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=["GlmLoopForCausalLM"], hf_text_config=cfg
            ),
            quant_config=None,
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1,
                data_parallel_size=4,
                decode_context_parallel_size=2,
                eplb_config=SimpleNamespace(num_redundant_experts=0),
            ),
            speculative_config=SimpleNamespace(method="mtp"),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=max_tokens),
            compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
            additional_config={"model_plan": {"profile": profile}},
        )
        lm = GlmLoopForCausalLM(vllm_config=vllm_cfg)
        for i, gate in enumerate(lm.model.loop_damp_gates):
            nn.init.constant_(gate.weight, 0.1)
            nn.init.constant_(gate.bias, i - 0.5)
        return lm

    return build, ssa_trace


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("tokens", [48, 160, 161, 1024])
@torch.no_grad()
def test_decode_dcp_ssa_ephemeral_gkv_and_zero_dict_mutations(
    monkeypatch: pytest.MonkeyPatch, tokens: int, enabled: bool
) -> None:
    """GlmLoopDecodeDCPModel passes EphemeralGkv via explicit SSA dataflow
    only when enabled and T <= 160, matches Generic bit-exact, and performs
    ZERO layer.__dict__ side-channel mutations."""
    monkeypatch.setattr(envs, "TPU_GLM_LOOP_SHARE_GATHER_KV", enabled)
    build, ssa_trace = _make_decode_v2_builder(monkeypatch)

    decode_lm = build(profile="decode-dcp2-dp16-mtp5", max_tokens=tokens)
    generic_lm = build(profile="baseline", max_tokens=tokens)
    assert isinstance(decode_lm.model, decode_mod.GlmLoopDecodeDCPModel)

    # Verify Cycle-0 and Cycle-1 layers bound cleanly to Decode V2 adapters.
    for slot in range(4, 10):
        core0 = decode_mod._mla_core_of(decode_lm.model.layers[slot])
        assert isinstance(core0, DecodeDCPCycle0MLAAttention)
    for slot in range(10, 16):
        core1 = decode_mod._mla_core_of(decode_lm.model.layers[slot])
        assert isinstance(core1, DecodeDCPCycle1MLAAttention)

    pos = torch.arange(1, tokens + 1)
    embeds = torch.ones((tokens, 4)) * 0.25
    ssa_trace.clear()
    out_decode = decode_lm(None, pos, inputs_embeds=embeds)
    out_generic = generic_lm(None, pos, inputs_embeds=embeds)
    torch.testing.assert_close(out_decode, out_generic, rtol=0, atol=0)

    exports = [(slot, gkv) for kind, slot, gkv in ssa_trace if kind == "export"]
    consumes = [(slot, gkv) for kind, slot, gkv in ssa_trace if kind == "consume"]
    expected = enabled and tokens <= 160
    assert len(consumes) == 6
    if expected:
        assert [s for s, _ in exports] == list(range(4, 10))
        assert [s for s, _ in consumes] == list(range(10, 16))
        for (_, g_exp), (_, g_con) in zip(exports, consumes, strict=True):
            assert g_con is g_exp
    else:
        assert exports == []
        assert all(gkv is None for _, gkv in consumes)

    # Post-forward audit: zero side-channel attributes on any layer/MLA core.
    for layer in decode_lm.model.layers:
        core = decode_mod._mla_core_of(layer)
        for obj in (layer, core):
            if obj is None:
                continue
            for forbidden in (
                "_loop_gkv_slot_ctx",
                "_capture_loop_gathered_kv",
                "_captured_loop_gathered_kv",
                "loop_source_mla_attn",
            ):
                assert forbidden not in obj.__dict__


def test_tp0_vs_tp1_dcp_is_rank0_graph_fingerprint_identical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TP0 (_dcp_is_rank0=True) and TP1 (_dcp_is_rank0=False) produce identical
    FX graphs for peer-replayed parallel precompile."""
    monkeypatch.setattr(
        dcp_decode, "get_dcp_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    buf_r0 = dcp_decode.make_dcp_is_rank0_buffer(torch.device("cpu"))
    monkeypatch.setattr(
        dcp_decode, "get_dcp_group", lambda: SimpleNamespace(rank_in_group=1)
    )
    buf_r1 = dcp_decode.make_dcp_is_rank0_buffer(torch.device("cpu"))

    assert buf_r0.shape == buf_r1.shape == ()
    assert buf_r0.dtype == buf_r1.dtype == torch.bool
    assert bool(buf_r0.item()) is True
    assert bool(buf_r1.item()) is False

    # Trace merge_rank0_window_lse on TP0 vs TP1 and assert identical FX graph.
    t, h, d = 8, 16, 32
    p_out = torch.randn(t, h, d)
    p_lse = torch.randn(t, h)
    w_out = torch.randn(t, h, d)
    w_lse = torch.randn(t, h)

    gm_r0 = make_fx(cp_mla_attention.merge_rank0_window_lse)(
        buf_r0, p_out, p_lse, w_out, w_lse
    )
    gm_r1 = make_fx(cp_mla_attention.merge_rank0_window_lse)(
        buf_r1, p_out, p_lse, w_out, w_lse
    )
    assert gm_r0.code == gm_r1.code


@pytest.mark.parametrize("dcp_size", [1, 2])
@pytest.mark.parametrize("dcp_rank0", [True, False])
def test_decode_cycle1_fused_dual_bank_and_fallback_dispatch(
    monkeypatch: pytest.MonkeyPatch, dcp_size: int, dcp_rank0: bool
) -> None:
    """DecodeDCPCycle1MLAAttention routes eligible Decode buckets to the fused
    single-softmax dual-bank op via explicit EphemeralGkv, and cleanly falls
    back to prefix_read + window_lse when prefix_gkv is None."""
    if dcp_size == 1 and not dcp_rank0:
        pytest.skip("DCP=1 always includes window")
    monkeypatch.setattr(envs, "TPU_GLM_LOOP_FUSED_DECODE_DUAL_BANK", True)

    t, h_loc, qk_nope, qk_rope, kv_lora, v_dim = 16, 8, 128, 64, 512, 128
    impl = SimpleNamespace(
        dcp_size=dcp_size,
        dcp_interleave_size=4,
        pcp_kv_gather=False,
        _quantized_kv_latents=lambda _layer, kc, kr: (kc, kr),
    )

    src_mla = VllmTPUMLAAttention.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(src_mla)
    src_mla.layer_name = "model.layers.4.self_attn.attn"

    dst_mla = VllmTPUMLAAttention.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(dst_mla)
    dst_mla.layer_name = "model.layers.10.self_attn.attn"
    dst_mla.num_heads = h_loc
    dst_mla.kv_lora_rank = kv_lora
    dst_mla.qk_rope_head_dim = qk_rope
    dst_mla.v_head_dim = v_dim
    dst_mla.impl = impl
    dst_mla.W_UK_T = torch.randn(h_loc, qk_nope, kv_lora) * 0.02
    dst_mla.W_UV = torch.randn(h_loc, kv_lora, v_dim) * 0.02

    DecodeDCPCycle1MLAAttention.bind(
        dst_mla,
        source_mla=src_mla,
        window_size=128,
        swa_kv_cache=True,
        dcp_sharded=dcp_size <= 1,
        fused_dual_bank=True,
        dcp_window_split=True,
    )
    dst_mla.register_buffer(
        "_always_include_window", torch.tensor(True, dtype=torch.bool), persistent=False
    )
    dst_mla.register_buffer(
        "_dcp_is_rank0", torch.tensor(dcp_rank0, dtype=torch.bool), persistent=False
    )

    # page_size=256 -> 256 * 9 // 8 = 288 physical rows per page.
    unified_cache = (torch.zeros((2, 288, 128), dtype=torch.int32),)
    meta = SimpleNamespace(
        seq_lens=torch.zeros((8,), dtype=torch.int32),
        block_tables=torch.zeros((8,), dtype=torch.int32),
        query_start_loc=torch.tensor([0, t], dtype=torch.int32),
        request_distribution=torch.tensor([0, 1, 1], dtype=torch.int32),
    )
    monkeypatch.setattr(
        decode_mla_mod,
        "get_attention_context",
        lambda _name: (meta, None, unified_cache, None),
    )

    q_nope = torch.randn(t, h_loc, qk_nope)
    q_pe = torch.randn(t, h_loc, qk_rope)
    kv_c = torch.randn(t, kv_lora)
    k_pe = torch.randn(t, qk_rope)
    topk = torch.zeros((t, 64), dtype=torch.int32)
    op_out = torch.randn(t, h_loc, kv_lora)
    dcp_out = op_out.repeat(1, dcp_size, 1)
    lse_zeros = torch.zeros((t, h_loc * dcp_size), dtype=torch.float32)

    if dcp_size == 1:
        gkv = EphemeralGkv(
            nope=tuple(torch.ones((t, 8, 128), dtype=torch.int32) for _ in range(8)),
            rope=tuple(torch.ones((t, 2, 128), dtype=torch.int32) for _ in range(8)),
            kv_lens=torch.full((t,), 64, dtype=torch.int32),
        )
        fused_mock = MagicMock(return_value=(op_out, lse_zeros))
        dst_mla._decode_dual_bank_slots_op = fused_mock
        dst_mla._decode_window_lse_op = MagicMock(
            side_effect=AssertionError("separate window op must not run")
        )
        dst_mla._decode_gathered_prefix_op = MagicMock(
            side_effect=AssertionError("separate gathered prefix op must not run")
        )
        out = dst_mla((q_nope, q_pe), kv_c, k_pe, topk_indices=topk, prefix_gkv=gkv)
        assert out.shape == (t, h_loc * v_dim)
        fused_mock.assert_called_once()
        assert bool(fused_mock.call_args.args[-1].item()) is True
    else:
        gkv = EphemeralGkv(
            nope=torch.ones((t, 64, 128), dtype=torch.int32),
            rope=torch.ones((t, 16, 128), dtype=torch.int32),
            kv_lens=torch.full((t,), 32, dtype=torch.int32),
        )
        monkeypatch.setattr(
            decode_mla_mod,
            "gather_dcp_queries",
            lambda qn, qp, *_a, **_kw: (
                qn.repeat(1, dcp_size, 1),
                qp.repeat(1, dcp_size, 1),
            ),
        )
        merge_mock = MagicMock(return_value=op_out)
        monkeypatch.setattr(decode_mla_mod, "merge_dcp_decode_outputs", merge_mock)
        fused_mock = MagicMock(return_value=(dcp_out, lse_zeros))
        dst_mla._decode_dual_bank_op = fused_mock
        dst_mla._decode_window_lse_op = MagicMock(
            side_effect=AssertionError("separate window op must not run")
        )
        out = dst_mla((q_nope, q_pe), kv_c, k_pe, topk_indices=topk, prefix_gkv=gkv)
        assert out.shape == (t, h_loc * v_dim)
        fused_mock.assert_called_once()
        assert bool(fused_mock.call_args.args[-1].item()) is dcp_rank0
        merge_mock.assert_called_once()

        # Fallback when prefix_gkv is None (e.g. T=1024 bucket on Decode server).
        prefix_read_mock = MagicMock(return_value=(dcp_out, lse_zeros))
        win_mock = MagicMock(return_value=(dcp_out, lse_zeros))
        dst_mla._decode_prefix_read_op = prefix_read_mock
        dst_mla._decode_window_lse_op = win_mock
        out_fb = dst_mla((q_nope, q_pe), kv_c, k_pe, topk_indices=topk, prefix_gkv=None)
        assert out_fb.shape == (t, h_loc * v_dim)
        prefix_read_mock.assert_called_once()
        win_mock.assert_called_once()


def test_decode_ep32_moe_exchange_wiring_and_shared_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SharedFeatures.moe_exchange_module arms Decode EP32 with
    routed_output_scale=2.5 + shared_partial (glm52_moe.decode on T=16/32/48,
    fused_ep_moe_v2 on T=1024) and declines EP8 / non-GLM shapes."""
    from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME
    from vllm_torchtpu.kernels.experimental.glm52_moe import decode as glm52_decode
    from vllm_torchtpu.kernels.fused_moe import v2
    from vllm_torchtpu.layers.adapter import fused_moe_ep as ep_bridge
    from vllm_torchtpu.models.glm_loop.experimental.adapter import (
        decode_ep32_moe_ops,
    )

    monkeypatch.setattr(decode_ep32_moe_ops, "_DECODE_EP32_OPS", {})
    monkeypatch.setattr(moe_exchange, "_DECODE_EP32_SHARED_OPS", {})
    monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", True)
    monkeypatch.setattr(envs, "TPU_GLM52_SGL_MOE_DECODE", True)
    monkeypatch.setattr(envs, "MOE_FUSED_EP_SORTED_GATHER", False)
    monkeypatch.setattr(envs, "MOE_FUSED_EP_KERNEL_MIN_TOKENS", 0)
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", False)

    built_ops: list[tuple[str, object, tuple]] = []

    def fake_jax_op(name, fn, **kwargs):
        op = MagicMock(name=name)
        op._fn = fn
        built_ops.append((name, fn, kwargs["input_partition_specs"]))
        return op

    monkeypatch.setattr(decode_ep32_moe_ops, "jax_op", fake_jax_op)
    monkeypatch.setattr(
        moe_exchange,
        "build_ep_mesh",
        lambda: SimpleNamespace(shape={EP_AXIS_NAME: 32}, size=32),
    )
    monkeypatch.setattr(moe_exchange, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(
        moe_exchange,
        "ep_token_replica_groups",
        lambda **_kw: tuple((2 * i, 2 * i + 1) for i in range(16)),
    )
    monkeypatch.setattr(ep_bridge, "_mesh_expert_order", lambda ep: None)
    monkeypatch.setattr(ep_bridge, "_max_node_tokens", lambda ep, pcp: 16384)
    monkeypatch.setattr(ep_bridge, "_smem_capacity_bytes", lambda: 10**9)

    layer = SimpleNamespace(
        moe_config=SimpleNamespace(
            experts_per_token=8,
            is_sequence_parallel=False,
            moe_parallel_config=SimpleNamespace(
                use_ep=True,
                ep_size=32,
                dp_size=16,
                tp_size=1,
                pcp_size=1,
                is_sequence_parallel=False,
            ),
        ),
        global_num_experts=256,
        renormalize=True,
        scoring_func="sigmoid",
        e_score_correction_bias=torch.zeros(256, dtype=torch.float32),
        routed_scaling_factor=2.5,
        _tpu_runner_routed_scaling_factor=2.5,
        custom_routing_function=None,
        use_grouped_topk=False,
        num_expert_group=1,
        topk_group=1,
        w13_weight=torch.empty((8, 6144, 4096), dtype=torch.float8_e4m3fn),
        w2_weight=torch.empty((8, 2048, 6144), dtype=torch.float8_e4m3fn),
        w13_weight_scale_inv=torch.ones((8, 1, 1, 4096), dtype=torch.float32),
        w2_weight_scale_inv=torch.ones((8, 1, 1, 6144), dtype=torch.float32),
        register_buffer=lambda name, tensor, persistent=False: setattr(
            layer, name, tensor
        ),
    )
    method = SimpleNamespace(_moe_exchange_module=None)

    try:
        glm_plan.unbind()
        assert moe_exchange.offer_fp8(layer, method, activation="silu") is True
        method._moe_exchange_module = moe_exchange
        assert _moe_exchange_is_monolithic(method) is True
        assert _moe_exchange_shared_supported(method) is True
        assert len(built_ops) == 2
        assert all(
            name.startswith("pallas::glm_loop_decode_ep32_moe")
            for name, _, _ in built_ops
        )

        # Verify shared-partial closure invokes glm52_moe.decode with
        # routed_output_scale=2.5 on T=48, and falls back to fused_ep_moe_v2 on T=1024.
        sgl_calls: list[dict] = []
        v2_calls: list[dict] = []
        monkeypatch.setattr(
            glm52_decode,
            "decode",
            lambda x, *a, **kw: sgl_calls.append(kw) or x,
        )
        monkeypatch.setattr(
            v2,
            "fused_ep_moe_v2",
            lambda x, *a, **kw: v2_calls.append(kw) or x,
        )
        shared_fn = built_ops[1][1]
        w1_g = SimpleNamespace(shape=(256, 6144, 4096))
        gating = SimpleNamespace(astype=lambda _dt: "g_f32")
        bias = SimpleNamespace(astype=lambda _dt: "b_f32")
        shared_p = object()

        x48 = SimpleNamespace(shape=(48 * 32, 6144))
        assert (
            shared_fn(x48, w1_g, None, None, None, gating, None, bias, shared_p) is x48
        )
        assert len(sgl_calls) == 1
        assert sgl_calls[0]["routed_output_scale"] == 2.5
        assert sgl_calls[0]["scale"] == 2.5
        assert sgl_calls[0]["shared_partial"] is shared_p
        assert len(v2_calls) == 0

        x1024 = SimpleNamespace(shape=(1024 * 32, 6144))
        assert (
            shared_fn(x1024, w1_g, None, None, None, gating, None, bias, shared_p)
            is x1024
        )
        assert len(v2_calls) == 1
        assert v2_calls[0]["routed_output_scale"] == 2.5
        assert v2_calls[0]["shared_partial"] is shared_p

        # Verify forward_monolithic routes shared_partial to the companion shared op.
        base_op = getattr(method, moe_exchange._DECODE_EP32_ATTR)
        shared_op = moe_exchange._DECODE_EP32_SHARED_OPS[id(base_op)]
        x_in = torch.zeros((48, 6144), dtype=torch.bfloat16)
        logits_in = torch.zeros((48, 256), dtype=torch.bfloat16)
        shared_in = torch.zeros((48, 6144), dtype=torch.bfloat16)
        moe_exchange.forward_monolithic(
            method, layer, x_in, logits_in, shared_partial=shared_in
        )
        shared_op.assert_called_once()
        base_op.assert_not_called()

        # Verify EP8 (4-chip) is cleanly declined so standard fused_moe_ep serves it.
        monkeypatch.setattr(
            moe_exchange,
            "build_ep_mesh",
            lambda: SimpleNamespace(shape={EP_AXIS_NAME: 8}, size=8),
        )
        ep8_method = SimpleNamespace()
        assert moe_exchange.offer_fp8(layer, ep8_method, activation="silu") is False
    finally:
        glm_plan.unbind()


def test_legacy_vllm_glm_loop_deleted_and_shared_files_clean() -> None:
    """Legacy models/vllm/glm_loop/ is deleted, models/glm_loop/ is the sole
    registered owner, and shared files contain zero GLM-5.4 dead branches."""
    assert not (_SRC / "models" / "vllm" / "glm_loop").exists()

    vllm_init = (_SRC / "models" / "vllm" / "__init__.py").read_text()
    assert "GlmLoop" not in vllm_init
    assert "glm_loop" not in vllm_init

    fused_ep_src = (_SRC / "layers" / "adapter" / "fused_moe_ep.py").read_text()
    assert "glm52_moe" not in fused_ep_src
    assert "TPU_GLM52_SGL_MOE_DECODE" not in fused_ep_src

    attn_src = (_SRC / "layers" / "adapter" / "attention.py").read_text()
    for dead_symbol in (
        "_loop_gkv_slot_ctx",
        "_capture_loop_gathered_kv",
        "_captured_loop_gathered_kv",
        "loop_source_mla_attn",
        "TPU_GLM_LOOP_LOCAL_HEAD_SWA",
        "TPU_GLM_LOOP_FUSED_DECODE_DUAL_BANK",
    ):
        assert dead_symbol not in attn_src

    decode_cfg = SimpleNamespace(
        model_config=SimpleNamespace(architectures=["GlmLoopForCausalLM"]),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            data_parallel_size=16,
            decode_context_parallel_size=2,
        ),
        speculative_config=SimpleNamespace(method="mtp"),
        additional_config={},
    )
    assert resolve_glm_loop_backbone_cls(decode_cfg) is decode_mod.GlmLoopDecodeDCPModel
