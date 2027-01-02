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
from vllm_torchtpu.layers.adapter.cp_mla_attention import merge_attn_lse_pair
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
    DecodeDCPStandardMLAAttention,
    _SplitFp8QkvAProj,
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

    def fake_standard_wrapper(wrapper, positions, hidden_states):
        out = wrapper(positions, hidden_states)
        ssa_trace.append(("standard", wrapper.slot, None))
        return out

    monkeypatch.setattr(
        decode_mod, "forward_decode_standard_mla_wrapper", fake_standard_wrapper
    )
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

    # Verify Prelude/Coda, Cycle-0, and Cycle-1 slots bind to Decode V2 adapters.
    for slot in (*range(0, 4), 16, 17):
        core_std = decode_mod._mla_core_of(decode_lm.model.layers[slot])
        assert isinstance(core_std, DecodeDCPStandardMLAAttention)
        assert not isinstance(core_std, DecodeDCPCycle0MLAAttention)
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
@pytest.mark.parametrize(
    ("tokens", "topk", "expect_export"),
    [(16, 32, True), (7, 32, False), (16, 16, False)],
)
def test_decode_cycle0_export_gkv_and_wrappers(
    monkeypatch: pytest.MonkeyPatch,
    dcp_size: int,
    tokens: int,
    topk: int,
    expect_export: bool,
) -> None:
    """DecodeDCPCycle0MLAAttention.forward_export_gkv enforces the can_export
    gate (T % 8, topk % 32, unified cache), routes DCP=1 vs DCP=2 export ops,
    falls back to super().forward returning None on ineligible inputs, and the
    wrapper helpers execute _prepare_decode_qkv_and_topk + SSA handoff."""
    h_loc, qk_nope, qk_rope, kv_lora, v_dim = 8, 128, 64, 512, 128
    impl = SimpleNamespace(
        dcp_size=dcp_size,
        dcp_interleave_size=4,
        pcp_kv_gather=False,
        _quantized_kv_latents=lambda _layer, kc, kr: (kc, kr),
    )

    mla = VllmTPUMLAAttention.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(mla)
    mla.layer_name = "model.layers.4.self_attn.attn"
    mla.num_heads = h_loc
    mla.kv_lora_rank = kv_lora
    mla.qk_rope_head_dim = qk_rope
    mla.v_head_dim = v_dim
    mla.impl = impl
    mla.W_UK_T = torch.randn(h_loc, qk_nope, kv_lora) * 0.02
    mla.W_UV = torch.randn(h_loc, kv_lora, v_dim) * 0.02
    DecodeDCPCycle0MLAAttention.bind(mla)

    unified_cache = (torch.zeros((2, 288, 128), dtype=torch.int32),)
    meta = SimpleNamespace(
        seq_lens=torch.zeros((8,), dtype=torch.int32),
        block_tables=torch.zeros((8,), dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        request_distribution=torch.tensor([0, 1, 1], dtype=torch.int32),
    )
    monkeypatch.setattr(
        decode_mla_mod,
        "get_attention_context",
        lambda _name: (meta, None, unified_cache, None),
    )

    q_nope = torch.randn(tokens, h_loc, qk_nope)
    q_pe = torch.randn(tokens, h_loc, qk_rope)
    kv_c = torch.randn(tokens, kv_lora)
    k_pe = torch.randn(tokens, qk_rope)
    topk_idx = torch.zeros((tokens, topk), dtype=torch.int32)

    fallback_out = torch.full((tokens, h_loc * v_dim), 7.0)
    fallback_mock = MagicMock(return_value=fallback_out)
    monkeypatch.setattr(VllmTPUMLAAttention, "forward", fallback_mock)

    if dcp_size == 1:
        gkv_sentinel = EphemeralGkv(
            nope=tuple(
                torch.ones((tokens, 4, 128), dtype=torch.int32) for _ in range(8)
            ),
            rope=tuple(
                torch.ones((tokens, 1, 128), dtype=torch.int32) for _ in range(8)
            ),
            kv_lens=torch.full((tokens,), topk, dtype=torch.int32),
        )
        export_mock = MagicMock(
            return_value=(torch.randn(tokens, h_loc, kv_lora), gkv_sentinel)
        )
        mla._decode_export_op = export_mock
        mla._decode_dcp_export_op = None
    else:
        gkv_sentinel = EphemeralGkv(
            nope=torch.ones((tokens, topk, 128), dtype=torch.int32),
            rope=torch.ones((tokens, max(1, topk // 4), 128), dtype=torch.int32),
            kv_lens=torch.full((tokens,), topk, dtype=torch.int32),
        )
        dcp_out = torch.randn(tokens, h_loc * dcp_size, kv_lora)
        dcp_lse = torch.zeros((tokens, h_loc * dcp_size), dtype=torch.float32)
        export_mock = MagicMock(return_value=(dcp_out, dcp_lse, gkv_sentinel))
        mla._decode_dcp_export_op = export_mock
        mla._decode_export_op = None
        monkeypatch.setattr(
            decode_mla_mod,
            "gather_dcp_queries",
            lambda qn, qp, *_a, **_kw: (
                qn.repeat(1, dcp_size, 1),
                qp.repeat(1, dcp_size, 1),
            ),
        )
        monkeypatch.setattr(
            decode_mla_mod,
            "merge_dcp_decode_outputs",
            lambda *_a, **_kw: torch.randn(tokens, h_loc, kv_lora),
        )

    out, gkv = mla.forward_export_gkv((q_nope, q_pe), kv_c, k_pe, topk_indices=topk_idx)
    assert out.shape == (tokens, h_loc * v_dim)
    if expect_export:
        export_mock.assert_called_once()
        fallback_mock.assert_not_called()
        assert gkv is gkv_sentinel
    else:
        export_mock.assert_not_called()
        fallback_mock.assert_called_once()
        assert out is fallback_out
        assert gkv is None

    # Exercise real forward_decode_cycle0_mla_wrapper (_prepare_decode_qkv_and_topk)
    # and forward_decode_cycle1_mla_wrapper SSA handoff on a compact wrapper.
    if dcp_size == 1 and expect_export:
        h_dim = 16
        q_total = h_loc * (qk_nope + qk_rope)
        kv_total = kv_lora + qk_rope

        class _FakeWrapper:
            num_heads = h_loc
            dcp_group_size = 1
            qk_nope_head_dim = qk_nope
            qk_rope_head_dim = qk_rope
            kv_lora_rank = kv_lora
            qk_head_dim = qk_nope + qk_rope
            v_head_dim = v_dim
            is_sparse = True
            skip_topk = False
            dcp_q_replicate = False
            indexer_rope_emb = None
            g_proj = None
            q_a_layernorm = staticmethod(lambda x: x)
            _project_qkv_a = staticmethod(
                lambda x: (
                    torch.ones(x.shape[0], 32),
                    torch.ones(x.shape[0], kv_total),
                    None,
                )
            )
            _split_kv_lora = staticmethod(lambda kv: (kv[:, :kv_lora], kv[:, kv_lora:]))
            q_b_proj = staticmethod(lambda x: (torch.ones(x.shape[0], q_total), None))
            rotary_emb = staticmethod(lambda _pos, qp, kp: (qp, kp))
            indexer = staticmethod(lambda _hs, _qc, _pos, _i: topk_idx)
            o_proj = staticmethod(lambda x: (x[:, :h_dim], None))
            mla_attn = mla

        wrapper = _FakeWrapper()
        pos = torch.arange(tokens, dtype=torch.int32)
        hs = torch.ones((tokens, h_dim))
        c0_out, c0_gkv = decode_mla_mod.forward_decode_cycle0_mla_wrapper(
            wrapper, pos, hs
        )
        assert c0_out.shape == (tokens, h_dim)
        assert c0_gkv is gkv_sentinel

        seen_gkv: list[EphemeralGkv | None] = []

        def _fake_c1_attn(
            q,
            kv,
            kp,
            output_shape=None,
            topk_indices=None,
            q_dcp_replicated=None,
            prefix_gkv=None,
        ):
            del q, kv, kp, topk_indices, q_dcp_replicated
            seen_gkv.append(prefix_gkv)
            return torch.zeros(output_shape or (tokens, h_loc * v_dim))

        wrapper.mla_attn = _fake_c1_attn
        c1_out = decode_mla_mod.forward_decode_cycle1_mla_wrapper(
            wrapper, pos, hs, prefix_gkv=c0_gkv
        )
        assert c1_out.shape == (tokens, h_dim)
        assert seen_gkv == [gkv_sentinel]


@pytest.mark.parametrize("dcp_size", [1, 2])
@pytest.mark.parametrize("dcp_rank0", [True, False])
@pytest.mark.parametrize("case", ["fused_gkv", "non_fused_gkv_t80", "no_gkv"])
def test_decode_cycle1_fused_dual_bank_and_fallback_dispatch(
    monkeypatch: pytest.MonkeyPatch, dcp_size: int, dcp_rank0: bool, case: str
) -> None:
    """DecodeDCPCycle1MLAAttention routes T<=64 GKV to fused dual-bank,
    T=80 (65..160) GKV to gathered-prefix + window merge, and prefix_gkv=None
    to prefix_read + window merge with exact LSE math and _dcp_is_rank0."""
    if dcp_size == 1 and not dcp_rank0:
        pytest.skip("DCP=1 always includes window")
    monkeypatch.setattr(envs, "TPU_GLM_LOOP_FUSED_DECODE_DUAL_BANK", True)

    t = 80 if case == "non_fused_gkv_t80" else 16
    h_loc, qk_nope, qk_rope, kv_lora, v_dim = 8, 128, 64, 512, 128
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

    # Distinct Cycle-0 vs Cycle-1 caches (non-shared bank) with page_size=256.
    src_cache = (torch.zeros((2, 288, 128), dtype=torch.int32),)
    dst_cache = (torch.zeros((2, 288, 128), dtype=torch.int32),)
    meta = SimpleNamespace(
        seq_lens=torch.zeros((8,), dtype=torch.int32),
        block_tables=torch.zeros((8,), dtype=torch.int32),
        query_start_loc=torch.tensor([0, t], dtype=torch.int32),
        request_distribution=torch.tensor([0, 1, 1], dtype=torch.int32),
    )
    monkeypatch.setattr(
        decode_mla_mod,
        "get_attention_context",
        lambda name: (
            meta,
            None,
            src_cache if name == src_mla.layer_name else dst_cache,
            None,
        ),
    )

    q_nope = torch.randn(t, h_loc, qk_nope)
    q_pe = torch.randn(t, h_loc, qk_rope)
    kv_c = torch.randn(t, kv_lora)
    k_pe = torch.randn(t, qk_rope)
    topk = torch.zeros((t, 64), dtype=torch.int32)

    # Distinct prefix vs window outputs and LSEs so dropping either bank fails.
    p_out = torch.full((t, h_loc * dcp_size, kv_lora), 2.0)
    p_lse = torch.full((t, h_loc * dcp_size), 1.5, dtype=torch.float32)
    w_out = torch.full((t, h_loc * dcp_size, kv_lora), 5.0)
    w_lse = torch.full((t, h_loc * dcp_size), 0.5, dtype=torch.float32)
    expected_merged_r0, expected_lse_r0 = merge_attn_lse_pair(
        p_out, p_lse, w_out, w_lse
    )

    if dcp_size == 1:
        gkv = EphemeralGkv(
            nope=tuple(torch.ones((t, 8, 128), dtype=torch.int32) for _ in range(8)),
            rope=tuple(torch.ones((t, 2, 128), dtype=torch.int32) for _ in range(8)),
            kv_lens=torch.full((t,), 64, dtype=torch.int32),
        )
        if case == "fused_gkv":
            fused_mock = MagicMock(return_value=(p_out, p_lse))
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
        elif case == "non_fused_gkv_t80":
            dst_mla._decode_dual_bank_slots_op = MagicMock(
                side_effect=AssertionError("fused op must not run for T=80")
            )
            gathered_mock = MagicMock(return_value=(p_out, p_lse))
            prefix_read_mock = MagicMock(
                side_effect=AssertionError("prefix_read must not run when GKV present")
            )
            win_prior_seen: list[tuple[torch.Tensor, torch.Tensor]] = []

            def _win_with_prior(*_args, prior=None):
                assert prior is not None
                win_prior_seen.append(prior)
                return merge_attn_lse_pair(prior[0], prior[1], w_out, w_lse)

            dst_mla._decode_gathered_prefix_op = gathered_mock
            dst_mla._decode_prefix_read_op = prefix_read_mock
            dst_mla._decode_window_lse_op = MagicMock(side_effect=_win_with_prior)
            out = dst_mla((q_nope, q_pe), kv_c, k_pe, topk_indices=topk, prefix_gkv=gkv)
            gathered_mock.assert_called_once()
            prefix_read_mock.assert_not_called()
            assert len(win_prior_seen) == 1
            torch.testing.assert_close(win_prior_seen[0][0], p_out)
            torch.testing.assert_close(win_prior_seen[0][1], p_lse)
            ref_out = torch.einsum(
                "thk,hkv->thv", expected_merged_r0, dst_mla.W_UV
            ).reshape(t, h_loc * v_dim)
            torch.testing.assert_close(out, ref_out)
        else:
            dst_mla._decode_dual_bank_slots_op = MagicMock(
                side_effect=AssertionError("fused op must not run when prefix_gkv=None")
            )
            prefix_read_mock = MagicMock(return_value=(p_out, p_lse))
            win_mock = MagicMock(
                side_effect=lambda *_a, prior=None: merge_attn_lse_pair(
                    prior[0], prior[1], w_out, w_lse
                )
            )
            dst_mla._decode_prefix_read_op = prefix_read_mock
            dst_mla._decode_window_lse_op = win_mock
            out = dst_mla(
                (q_nope, q_pe), kv_c, k_pe, topk_indices=topk, prefix_gkv=None
            )
            prefix_read_mock.assert_called_once()
            win_mock.assert_called_once()
            ref_out = torch.einsum(
                "thk,hkv->thv", expected_merged_r0, dst_mla.W_UV
            ).reshape(t, h_loc * v_dim)
            torch.testing.assert_close(out, ref_out)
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
        merge_dcp_seen: list[tuple[torch.Tensor, torch.Tensor]] = []

        def _capture_merge_dcp(partial, lse, **_kw):
            merge_dcp_seen.append((partial, lse))
            return partial[:, :h_loc, :]

        monkeypatch.setattr(
            decode_mla_mod, "merge_dcp_decode_outputs", _capture_merge_dcp
        )
        if case == "fused_gkv":
            fused_mock = MagicMock(return_value=(p_out, p_lse))
            dst_mla._decode_dual_bank_op = fused_mock
            dst_mla._decode_window_lse_op = MagicMock(
                side_effect=AssertionError("separate window op must not run")
            )
            out = dst_mla((q_nope, q_pe), kv_c, k_pe, topk_indices=topk, prefix_gkv=gkv)
            assert out.shape == (t, h_loc * v_dim)
            fused_mock.assert_called_once()
            assert fused_mock.call_args.args[-1] is dst_mla._dcp_is_rank0
            assert len(merge_dcp_seen) == 1
        else:
            rank0_spy_args: list[tuple] = []
            orig_merge_rank0 = cp_mla_attention.merge_rank0_window_lse

            def _spy_merge_rank0(is_rank0, po, pl, wo, wl):
                rank0_spy_args.append((is_rank0, po, pl, wo, wl))
                return orig_merge_rank0(is_rank0, po, pl, wo, wl)

            monkeypatch.setattr(
                decode_mla_mod,
                "merge_rank0_window_lse",
                _spy_merge_rank0,
            )
            win_mock = MagicMock(return_value=(w_out, w_lse))
            dst_mla._decode_window_lse_op = win_mock
            if case == "non_fused_gkv_t80":
                dst_mla._decode_dual_bank_op = MagicMock(
                    side_effect=AssertionError("fused op must not run for T=80")
                )
                gathered_mock = MagicMock(return_value=(p_out, p_lse))
                prefix_read_mock = MagicMock(
                    side_effect=AssertionError("prefix_read must not run with GKV")
                )
                dst_mla._decode_gathered_prefix_op = gathered_mock
                dst_mla._decode_prefix_read_op = prefix_read_mock
                out = dst_mla(
                    (q_nope, q_pe), kv_c, k_pe, topk_indices=topk, prefix_gkv=gkv
                )
                gathered_mock.assert_called_once()
                prefix_read_mock.assert_not_called()
            else:
                prefix_read_mock = MagicMock(return_value=(p_out, p_lse))
                dst_mla._decode_prefix_read_op = prefix_read_mock
                out = dst_mla(
                    (q_nope, q_pe), kv_c, k_pe, topk_indices=topk, prefix_gkv=None
                )
                prefix_read_mock.assert_called_once()
            win_mock.assert_called_once()
            assert len(rank0_spy_args) == 1
            assert rank0_spy_args[0][0] is dst_mla._dcp_is_rank0
            assert len(merge_dcp_seen) == 1
            expected_o, expected_l = (
                (expected_merged_r0, expected_lse_r0) if dcp_rank0 else (p_out, p_lse)
            )
            torch.testing.assert_close(merge_dcp_seen[0][0], expected_o)
            torch.testing.assert_close(merge_dcp_seen[0][1], expected_l)
            assert out.shape == (t, h_loc * v_dim)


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
    monkeypatch.setattr(moe_exchange, "_DECODE_EP32_RANK_BUFFER", None)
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

        # Verify forward_monolithic routes shared_partial to the companion shared op,
        # shared_partial=None to the 8-argument base_op, and masks padded logits
        # when TPU_MOE_SKIP_PADDED_TOKENS=True.
        base_op = getattr(method, moe_exchange._DECODE_EP32_ATTR)
        shared_op = moe_exchange._DECODE_EP32_SHARED_OPS[id(base_op)]
        x_in = torch.zeros((48, 6144), dtype=torch.bfloat16)
        logits_in = torch.zeros((48, 256), dtype=torch.bfloat16)
        shared_in = torch.zeros((48, 6144), dtype=torch.bfloat16)
        moe_exchange.forward_monolithic(
            method, layer, x_in, logits_in, shared_partial=shared_in
        )
        shared_op.assert_called_once()
        assert len(shared_op.call_args.args) == 9
        base_op.assert_not_called()

        shared_op.reset_mock()
        moe_exchange.forward_monolithic(
            method, layer, x_in, logits_in, shared_partial=None
        )
        base_op.assert_called_once()
        assert len(base_op.call_args.args) == 8
        shared_op.assert_not_called()

        base_op.reset_mock()
        masked_logits = torch.full((48, 256), -1.0, dtype=torch.bfloat16)
        mask_mock = MagicMock(return_value=masked_logits)
        monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True)
        monkeypatch.setattr(
            moe_exchange.token_padding, "mask_router_logits_for_padding", mask_mock
        )
        moe_exchange.forward_monolithic(
            method, layer, x_in, logits_in, shared_partial=None
        )
        mask_mock.assert_called_once_with(logits_in, False)
        base_op.assert_called_once()
        assert base_op.call_args.args[5] is masked_logits
        monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", False)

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


@pytest.mark.parametrize(
    ("profile", "expected_builder"),
    [
        ("decode-dcp2-dp16-mtp5", "decode_ep32"),
        ("prefill-pp4-dp4", "paired_ep4"),
        ("baseline", None),
    ],
)
def test_moe_exchange_offer_fp8_mode_gating_and_refusal_warning(
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    expected_builder: str | None,
) -> None:
    """offer_fp8 routes strictly to the builder selected by the bound plan's
    moe_exchange slot, skips both for 'off', and logs a warning_once when
    decode_ep32 declines a layer."""
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=4 if profile == "prefill-pp4-dp4" else 1,
            decode_context_parallel_size=2 if profile == "decode-dcp2-dp16-mtp5" else 1,
        ),
        speculative_config=(
            SimpleNamespace(method="mtp")
            if profile == "decode-dcp2-dp16-mtp5"
            else None
        ),
        additional_config={"model_plan": {"profile": profile}},
    )
    decode_calls: list[str] = []
    paired_calls: list[str] = []
    monkeypatch.setattr(
        moe_exchange,
        "_prebuild_decode_ep32_moe_with_reason",
        lambda _layer, act: (decode_calls.append(act) or "decode_op", None),
    )
    monkeypatch.setattr(
        moe_exchange,
        "prebuild_paired_moe",
        lambda _layer, act: paired_calls.append(act) or "paired_op",
    )
    try:
        glm_plan.bind(cfg)
        method = SimpleNamespace()
        claimed = moe_exchange.offer_fp8(SimpleNamespace(), method, activation="silu")
        if expected_builder == "decode_ep32":
            assert claimed is True
            assert decode_calls == ["silu"]
            assert paired_calls == []
        elif expected_builder == "paired_ep4":
            assert claimed is True
            assert paired_calls == ["silu"]
            assert decode_calls == []
        else:
            assert claimed is False
            assert decode_calls == []
            assert paired_calls == []

        if expected_builder == "decode_ep32":
            warn_mock = MagicMock()
            monkeypatch.setattr(moe_exchange.logger, "warning_once", warn_mock)
            monkeypatch.setattr(
                moe_exchange,
                "_prebuild_decode_ep32_moe_with_reason",
                lambda _layer, _act: (None, "mesh.size=8 != 32"),
            )
            declined = moe_exchange.offer_fp8(
                SimpleNamespace(), SimpleNamespace(), activation="silu"
            )
            assert declined is False
            warn_mock.assert_called_once()
            assert "mesh.size=8 != 32" in str(warn_mock.call_args.args)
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


def test_split_fp8_qkv_a_proj_build_frees_fused_and_preserves_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_SplitFp8QkvAProj slices canonical per-channel FP8 fused_qkv_a_proj into
    w_q_a / w_kv_a, frees the original fused buffers (zero duplicate HBM), and
    _prepare_decode_qkv_and_topk emits kv_a_proj + k_pe RoPE before q_a_proj
    + q_pe RoPE with a single shared activation quantization call."""
    from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    q_lora, kv_dim, k_dim = 16, 12, 8
    fake_qm = VllmFp8LinearMethodTPU.__new__(VllmFp8LinearMethodTPU)
    fake_qm.validate_prequantized_config = lambda _layer: None

    w_fused = torch.randn(k_dim, q_lora + kv_dim, dtype=torch.float32).to(
        torch.float8_e4m3fn
    )
    s_fused = torch.arange(1, q_lora + kv_dim + 1, dtype=torch.float32)
    w_q_ref = w_fused[:, :q_lora].clone()
    w_kv_ref = w_fused[:, q_lora:].clone()
    s_q_ref = s_fused[:q_lora].clone()
    s_kv_ref = s_fused[q_lora:].clone()

    fused_linear = nn.Module()
    fused_linear.quant_method = fake_qm
    fused_linear.weight = nn.Parameter(w_fused, requires_grad=False)
    fused_linear.weight_scale = nn.Parameter(s_fused, requires_grad=False)

    # Unflipped weight is safely declined without touching tensors.
    assert (
        _SplitFp8QkvAProj.try_build_from_fused(fused_linear, q_lora, require_tpu=False)
        is None
    )
    assert fused_linear.weight.numel() == k_dim * (q_lora + kv_dim)

    setattr(fused_linear, WEIGHT_FLIPPED_ATTR, True)
    monkeypatch.setattr(fp8_linear_op, "register_fp8_linear_ops", lambda: None)
    split_mod = _SplitFp8QkvAProj.try_build_from_fused(
        fused_linear, q_lora, require_tpu=False
    )
    assert split_mod is not None
    assert torch.equal(split_mod.w_q_a.view(torch.uint8), w_q_ref.view(torch.uint8))
    assert torch.equal(split_mod.w_kv_a.view(torch.uint8), w_kv_ref.view(torch.uint8))
    torch.testing.assert_close(split_mod.s_q_a, s_q_ref)
    torch.testing.assert_close(split_mod.s_kv_a, s_kv_ref)
    # Original fused weight & scale buffers are freed (0 duplicate HBM).
    assert fused_linear.weight.numel() == 0
    assert fused_linear.weight_scale.numel() == 0

    # Verify execution order inside _prepare_decode_qkv_and_topk:
    # quantize -> project_kv -> kv_norm -> k_pe RoPE -> project_q -> q_b -> q_pe RoPE.
    events: list[str] = []

    def fake_quant(x: torch.Tensor):
        events.append("quantize")
        return x.to(torch.uint8), torch.ones((x.shape[0], 1), dtype=torch.float32)

    def fake_matmul(x_q, _x_s, w, _s):
        tag = "kv_a" if w is split_mod.w_kv_a else "q_a"
        events.append(tag)
        return torch.ones((x_q.shape[0], w.shape[1]), dtype=torch.bfloat16)

    monkeypatch.setattr(fp8_linear_op, "quantize_fp8_activations", fake_quant)
    monkeypatch.setattr(fp8_linear_op, "prequantized_fp8_matmul", fake_matmul)

    tokens, h_loc, qk_nope, qk_rope, kv_lora = 4, 2, 4, 4, 8
    topk_buf = torch.zeros((tokens, 8), dtype=torch.int32)

    class _FakeSharedWrapper:
        num_heads = h_loc
        dcp_group_size = 1
        qk_nope_head_dim = qk_nope
        qk_rope_head_dim = qk_rope
        kv_lora_rank = kv_lora
        qk_head_dim = qk_nope + qk_rope
        v_head_dim = 4
        is_sparse = True
        indexer = None
        skip_topk = True
        dcp_q_replicate = False
        topk_indices_buffer = topk_buf
        indexer_rope_emb = None
        g_proj = None

        @staticmethod
        def _split_kv_lora(kv):
            events.append("kv_norm")
            return kv[:, :kv_lora], kv[:, kv_lora:]

        @staticmethod
        def q_a_layernorm(qc):
            events.append("q_norm")
            return qc

        @staticmethod
        def q_b_proj(qc):
            events.append("q_b")
            return (
                torch.ones(
                    (qc.shape[0], h_loc * (qk_nope + qk_rope)), dtype=torch.bfloat16
                ),
                None,
            )

        @staticmethod
        def rotary_emb(_pos, q, k=None):
            assert k is not None
            events.append("k_rope" if q.shape[1] == 1 else "q_rope")
            return q, k

    def fake_rotator(_rope, _pos, _ref):
        events.append("rope_cos_sin")

        def _apply(x: torch.Tensor) -> torch.Tensor:
            events.append("k_rope" if x.shape[1] == 1 else "q_rope")
            return x

        return _apply

    monkeypatch.setattr(decode_mla_mod, "_make_single_tensor_rotator", fake_rotator)

    hs = torch.ones((tokens, k_dim), dtype=torch.bfloat16)
    pos = torch.arange(tokens, dtype=torch.int32)
    prep = decode_mla_mod._prepare_decode_qkv_and_topk(
        _FakeSharedWrapper(), pos, hs, split_qkv_a=split_mod
    )
    assert events == [
        "quantize",
        "kv_a",
        "kv_norm",
        "rope_cos_sin",
        "k_rope",
        "q_a",
        "q_norm",
        "q_b",
        "q_rope",
    ]
    assert prep.num_tokens == tokens
    assert prep.output_gate is None

    # When hoist_kv=False (Cycle-1 Dual-Bank twin), rotary_emb runs once jointly.
    events.clear()
    prep_c1 = decode_mla_mod._prepare_decode_qkv_and_topk(
        _FakeSharedWrapper(), pos, hs, split_qkv_a=split_mod, hoist_kv=False
    )
    assert events == [
        "quantize",
        "kv_a",
        "kv_norm",
        "q_a",
        "q_norm",
        "q_b",
        "q_rope",
    ]
    assert prep_c1.num_tokens == tokens


def test_decode_dcp2_bucket_matcher_covers_t32_and_t48(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_matches_decode_dcp2_bucket admits T=32 (256K C64) and T=48 (90K C128)
    while excluding T=16, T=64, and T=1024."""
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.mla.sparse import native_sc_gather
    from vllm_torchtpu.models.glm_loop.experimental.ops import (
        dual_bank_decode as db_ops,
    )

    monkeypatch.setattr(
        native_sc_gather, "supports_quarter_batches", lambda n: (4 * n) % 32 == 0
    )
    for t, want in ((16, False), (32, True), (48, True), (64, False), (1024, False)):
        qn = jnp.zeros((t, 64, 512), dtype=jnp.bfloat16)
        qp = jnp.zeros((t, 64, 64), dtype=jnp.bfloat16)
        tk = jnp.zeros((t, 2048), dtype=jnp.int32)
        assert db_ops._matches_decode_dcp2_bucket(qn, qp, tk) is want

    # Hardware guard: non-gen7 hardware rejecting quarter batches must disable tuning.
    monkeypatch.setattr(native_sc_gather, "supports_quarter_batches", lambda _n: False)
    for t in (32, 48):
        qn = jnp.zeros((t, 64, 512), dtype=jnp.bfloat16)
        qp = jnp.zeros((t, 64, 64), dtype=jnp.bfloat16)
        tk = jnp.zeros((t, 2048), dtype=jnp.int32)
        assert db_ops._matches_decode_dcp2_bucket(qn, qp, tk) is False


def test_split_fp8_qkv_a_proj_skips_online_fp8_and_logs_rejection_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """online_fp8 layers must keep fused_qkv_a_proj intact for startup
    validation, and declined shared-indexer layers log a warning_once."""
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    q_lora, kv_dim, k_dim = 16, 12, 32
    quant_method = VllmFp8LinearMethodTPU.__new__(VllmFp8LinearMethodTPU)
    quant_method.online_fp8 = True
    quant_method.validate_prequantized_config = lambda _layer: None  # type: ignore[method-assign]

    w_raw = torch.ones((k_dim, q_lora + kv_dim), dtype=torch.float8_e4m3fn)
    s_raw = torch.ones((q_lora + kv_dim,), dtype=torch.float32)
    fused_linear = SimpleNamespace(
        quant_method=quant_method,
        weight=nn.Parameter(w_raw.clone(), requires_grad=False),
        weight_scale=nn.Parameter(s_raw.clone(), requires_grad=False),
    )
    setattr(fused_linear, WEIGHT_FLIPPED_ATTR, True)

    core = VllmTPUMLAAttention.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(core)
    core.layer_name = "model.layers.3.self_attn.attn"
    DecodeDCPStandardMLAAttention.bind(
        core,
        fused_qkv_a_proj=fused_linear,
        q_lora_rank=q_lora,
        is_shared_indexer=True,
    )
    warn_mock = MagicMock()
    monkeypatch.setattr(decode_mla_mod.logger, "warning_once", warn_mock)

    core._init_split_qkv_a_proj()
    assert core._split_qkv_a_proj is None
    # Fused weight & scale must remain untouched so validate_online_fp8 succeeds.
    assert fused_linear.weight.shape == (k_dim, q_lora + kv_dim)
    assert fused_linear.weight_scale.shape == (q_lora + kv_dim,)
    warn_mock.assert_called_once()
    assert "online_fp8" in str(warn_mock.call_args.args)


def test_split_qkv_a_cycle0_and_bound_cycle1_wrappers_never_call_fused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once Cycle 0 splits and frees fused_qkv_a_proj, Cycle 0 (standard and
    export) and its bound Cycle 1 twin (prefix_gkv=None and non-None) all run
    project_kv/project_q and never touch _project_qkv_a."""
    from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
    from vllm_torchtpu.models.glm_loop.experimental.adapter.decode_dcp_mla import (
        _SplitFp8QkvAProj,
    )

    tokens, k_dim, q_lora, kv_lora, qk_rope, qk_nope, h_loc, v_dim = (
        4,
        32,
        16,
        8,
        4,
        4,
        2,
        4,
    )
    kv_dim = kv_lora + qk_rope
    quant_method = VllmFp8LinearMethodTPU.__new__(VllmFp8LinearMethodTPU)
    quant_method.online_fp8 = False
    quant_method.validate_prequantized_config = lambda _layer: None  # type: ignore[method-assign]
    fused_linear = SimpleNamespace(
        quant_method=quant_method,
        weight=nn.Parameter(
            torch.ones((k_dim, q_lora + kv_dim), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        ),
        weight_scale=nn.Parameter(
            torch.ones((q_lora + kv_dim,), dtype=torch.float32), requires_grad=False
        ),
    )
    setattr(fused_linear, WEIGHT_FLIPPED_ATTR, True)
    monkeypatch.setattr(fp8_linear_op, "register_fp8_linear_ops", lambda: None)

    split_mod = _SplitFp8QkvAProj.try_build_from_fused(
        fused_linear, q_lora, require_tpu=False
    )
    assert split_mod is not None
    assert fused_linear.weight.numel() == 0

    calls: list[str] = []
    monkeypatch.setattr(
        fp8_linear_op,
        "quantize_fp8_activations",
        lambda x: (x.to(torch.uint8), torch.ones((x.shape[0], 1), dtype=torch.float32)),
    )
    monkeypatch.setattr(
        fp8_linear_op,
        "prequantized_fp8_matmul",
        lambda x_q, _s, w, _ws: (
            calls.append("kv" if w is split_mod.w_kv_a else "q")
            or torch.ones((x_q.shape[0], w.shape[1]), dtype=torch.bfloat16)
        ),
    )

    core0 = VllmTPUMLAAttention.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(core0)
    core0.layer_name = "model.layers.5.self_attn.attn"
    DecodeDCPCycle0MLAAttention.bind(core0)
    core0._split_qkv_a_proj = split_mod
    core0.forward = lambda *_a, **_kw: torch.ones(
        (tokens, h_loc * v_dim), dtype=torch.bfloat16
    )
    core0.forward_export_gkv = lambda *_a, **_kw: (
        torch.ones((tokens, h_loc * v_dim), dtype=torch.bfloat16),
        gkv,
    )

    core1 = VllmTPUMLAAttention.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(core1)
    core1.layer_name = "model.layers.11.self_attn.attn"
    DecodeDCPCycle1MLAAttention.bind(
        core1,
        source_mla=core0,
        window_size=128,
        swa_kv_cache=True,
        dcp_sharded=False,
    )
    core1.forward = lambda *_a, **_kw: torch.ones(
        (tokens, h_loc * v_dim), dtype=torch.bfloat16
    )

    def _make_wrapper(core):
        def _forbid_fused(_x):
            raise AssertionError("_project_qkv_a must never run after split")

        return SimpleNamespace(
            mla_attn=core,
            num_heads=h_loc,
            dcp_group_size=1,
            qk_nope_head_dim=qk_nope,
            qk_rope_head_dim=qk_rope,
            kv_lora_rank=kv_lora,
            qk_head_dim=qk_nope + qk_rope,
            v_head_dim=v_dim,
            is_sparse=True,
            indexer=None,
            skip_topk=True,
            dcp_q_replicate=False,
            topk_indices_buffer=torch.zeros((tokens, 8), dtype=torch.int32),
            indexer_rope_emb=None,
            g_proj=None,
            rotary_emb=lambda _p, q, k: (q, k),
            _project_qkv_a=_forbid_fused,
            _split_kv_lora=lambda kv: (kv[:, :kv_lora], kv[:, kv_lora:]),
            q_a_layernorm=lambda qc: qc,
            q_b_proj=lambda qc: (
                torch.ones(
                    (qc.shape[0], h_loc * (qk_nope + qk_rope)), dtype=torch.bfloat16
                ),
                None,
            ),
            o_proj=lambda x: (x, None),
        )

    hs = torch.ones((tokens, k_dim), dtype=torch.bfloat16)
    pos = torch.arange(tokens, dtype=torch.int32)
    gkv = EphemeralGkv(
        nope=torch.zeros((tokens, 8, 128), dtype=torch.int32),
        rope=torch.zeros((tokens, 2, 128), dtype=torch.int32),
        kv_lens=torch.full((tokens,), 8, dtype=torch.int32),
    )

    decode_mla_mod.forward_decode_standard_mla_wrapper(_make_wrapper(core0), pos, hs)
    assert calls == ["kv", "q"]

    calls.clear()
    _out_c0, got_gkv = decode_mla_mod.forward_decode_cycle0_mla_wrapper(
        _make_wrapper(core0), pos, hs
    )
    assert got_gkv is gkv
    assert calls == ["kv", "q"]

    calls.clear()
    decode_mla_mod.forward_decode_cycle1_mla_wrapper(
        _make_wrapper(core1), pos, hs, prefix_gkv=None
    )
    assert calls == ["kv", "q"]

    calls.clear()
    decode_mla_mod.forward_decode_cycle1_mla_wrapper(
        _make_wrapper(core1), pos, hs, prefix_gkv=gkv
    )
    assert calls == ["kv", "q"]


@pytest.mark.parametrize("is_neox_style", [False, True])
def test_single_tensor_rotator_matches_real_rope_modules_bit_exact(
    is_neox_style: bool,
) -> None:
    """_make_single_tensor_rotator matches real TpuRotaryEmbedding (table and
    in-graph spec) and VllmDeepseekScalingRotaryEmbedding bit-for-bit."""
    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_torchtpu import rope_in_graph
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmDeepseekScalingRotaryEmbedding,
    )
    from vllm_torchtpu.layers.adapter.rotary_embedding import TpuRotaryEmbedding

    torch.manual_seed(7)
    tokens, num_heads, head_size = 16, 8, 64
    positions = torch.tensor([0, 1, 5, 17, 63, 128, 255, 511] * 2, dtype=torch.int64)
    q_pe = torch.randn((tokens, num_heads, head_size), dtype=torch.bfloat16)
    k_pe = torch.randn((tokens, 1, head_size), dtype=torch.bfloat16)

    with set_current_vllm_config(VllmConfig()):
        # 1. TpuRotaryEmbedding (table cache)
        tpu_rope = TpuRotaryEmbedding(
            head_size=head_size,
            rotary_dim=head_size,
            max_position_embeddings=1024,
            base=10000.0,
            is_neox_style=is_neox_style,
            dtype=torch.bfloat16,
        )
        ref_q, ref_k = tpu_rope(positions, q_pe, k_pe)
        rotator = decode_mla_mod._make_single_tensor_rotator(tpu_rope, positions, k_pe)
        assert rotator is not None
        assert ref_k is not None
        assert torch.equal(rotator(q_pe), ref_q)
        assert torch.equal(rotator(k_pe), ref_k)

        # 2. TpuRotaryEmbedding (Tier-1 in-graph spec)
        tpu_rope_ig = TpuRotaryEmbedding(
            head_size=head_size,
            rotary_dim=head_size,
            max_position_embeddings=1024,
            base=10000.0,
            is_neox_style=is_neox_style,
            dtype=torch.bfloat16,
        )
        spec = rope_in_graph.spec_from_module(tpu_rope_ig)
        assert spec is not None
        tpu_rope_ig._in_graph_spec = spec
        ref_q_ig, ref_k_ig = tpu_rope_ig(positions, q_pe, k_pe)
        rotator_ig = decode_mla_mod._make_single_tensor_rotator(
            tpu_rope_ig, positions, k_pe
        )
        assert rotator_ig is not None
        assert ref_k_ig is not None
        assert torch.equal(rotator_ig(q_pe), ref_q_ig)
        assert torch.equal(rotator_ig(k_pe), ref_k_ig)

        # 3. VllmDeepseekScalingRotaryEmbedding
        ds_rope = VllmDeepseekScalingRotaryEmbedding(
            head_size=head_size,
            rotary_dim=head_size,
            max_position_embeddings=1024,
            base=10000,
            is_neox_style=is_neox_style,
            scaling_factor=4.0,
            dtype=torch.bfloat16,
            beta_fast=32,
            beta_slow=1,
            mscale=1.0,
            mscale_all_dim=0.0,
        )
        ref_q_ds, ref_k_ds = ds_rope.forward_native(positions, q_pe, k_pe)
        rotator_ds = decode_mla_mod._make_single_tensor_rotator(
            ds_rope, positions, k_pe
        )
        assert rotator_ds is not None
        assert ref_k_ds is not None
        assert torch.equal(rotator_ds(q_pe), ref_q_ds)
        assert torch.equal(rotator_ds(k_pe), ref_k_ds)


@pytest.mark.tpu_test
@pytest.mark.parametrize("m", [4, 8, 16, 48, 128])
def test_split_fp8_qkv_a_proj_matches_fused_on_tpu(m: int) -> None:
    """On live TPU, _SplitFp8QkvAProj produces bit-exact outputs compared to
    VllmFp8LinearMethodTPU.apply across decode buckets and fallback sizes."""
    import jax

    if jax.devices()[0].platform != "tpu":
        pytest.skip("requires a TPU device")

    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
    from vllm_torchtpu.models.glm_loop.experimental.adapter.decode_dcp_mla import (
        _SplitFp8QkvAProj,
    )

    device = torch.device("tpu")
    torch.manual_seed(11 + m)
    k_dim, q_lora, kv_dim = 6144, 2048, 576
    n_total = q_lora + kv_dim
    x = (torch.randn((m, k_dim), dtype=torch.bfloat16) * 0.25).to(device)
    w_tpu = (
        (torch.randn((k_dim, n_total), dtype=torch.float32) * 0.1)
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    s_tpu = (torch.rand((n_total,), dtype=torch.float32) * 0.5 + 0.5).to(device)

    method = VllmFp8LinearMethodTPU(Fp8Config(is_checkpoint_fp8_serialized=True))
    fused_layer = nn.Module()
    fused_layer.prefix = "model.layers.3.self_attn.fused_qkv_a_proj"
    fused_layer.quant_method = method
    fused_layer.weight = nn.Parameter(w_tpu, requires_grad=False)
    fused_layer.weight_scale = nn.Parameter(s_tpu, requires_grad=False)
    fused_layer.bias = None
    fused_layer.input_scale = None
    setattr(fused_layer, WEIGHT_FLIPPED_ATTR, True)

    fp8_linear_op.register_fp8_linear_ops()
    w_cpu_bytes = w_tpu.cpu().view(torch.uint8)
    ref_out = method.apply(fused_layer, x).cpu()
    x_q, x_scale = fp8_linear_op.quantize_fp8_activations(x)
    ref_preq = method.apply_prequantized(fused_layer, x_q, x_scale).cpu()

    split_mod = _SplitFp8QkvAProj.try_build_from_fused(fused_layer, q_lora)
    assert split_mod is not None
    assert fused_layer.weight.numel() == 0
    assert torch.equal(split_mod.w_q_a.cpu().view(torch.uint8), w_cpu_bytes[:, :q_lora])
    assert torch.equal(
        split_mod.w_kv_a.cpu().view(torch.uint8), w_cpu_bytes[:, q_lora:]
    )

    got_q = split_mod.project_q(x_q, x_scale)
    got_kv = split_mod.project_kv(x_q, x_scale)
    assert torch.equal(got_q.cpu(), ref_preq[:, :q_lora])
    got_out = torch.cat([got_q, got_kv], dim=-1).cpu()
    assert torch.equal(got_out, ref_preq)
    assert torch.equal(got_out, ref_out)

    # Verify _project_q_b_hbm_or_default (HBM-streaming Pallas DMA ring) matches
    # VllmFp8LinearMethodTPU.apply bit-for-bit across decode buckets and fallback
    # sizes, and lowers to tpu_custom_call iff tuned TPU7x and aligned M <= 128.
    import jax.numpy as jnp

    from vllm_torchtpu.models.glm_loop.experimental.ops.dual_bank_decode import (
        _on_hbm_fp8_tuned_generation,
        prequantized_fp8_matmul_hbm,
    )

    qb_n = 8192
    w_qb_tpu = (
        (torch.randn((q_lora, qb_n), dtype=torch.float32) * 0.1)
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    s_qb_tpu = (torch.rand((qb_n,), dtype=torch.float32) * 0.5 + 0.5).to(device)
    qb_layer = nn.Module()
    qb_layer.prefix = "model.layers.3.self_attn.q_b_proj"
    qb_layer.quant_method = method
    qb_layer.weight = nn.Parameter(w_qb_tpu, requires_grad=False)
    qb_layer.weight_scale = nn.Parameter(s_qb_tpu, requires_grad=False)
    qb_layer.bias = None
    qb_layer.input_scale = None
    qb_layer.gather_output = False
    qb_layer.forward = lambda inp: (method.apply(qb_layer, inp), None)
    setattr(qb_layer, WEIGHT_FLIPPED_ATTR, True)

    ref_qb = method.apply(qb_layer, got_q).cpu()
    got_qb = decode_mla_mod._project_q_b_hbm_or_default(qb_layer, got_q).cpu()
    assert torch.equal(got_qb, ref_qb)

    w_j = jax.ShapeDtypeStruct((q_lora, qb_n), jnp.float8_e4m3fn)
    ws_j = jax.ShapeDtypeStruct((qb_n,), jnp.float32)
    ir_m = str(
        jax.jit(prequantized_fp8_matmul_hbm)
        .lower(
            jax.ShapeDtypeStruct((m, q_lora), jnp.uint8),
            jax.ShapeDtypeStruct((m, 1), jnp.float32),
            w_j,
            ws_j,
        )
        .compiler_ir()
    )
    expect_pallas = _on_hbm_fp8_tuned_generation() and m % 8 == 0
    assert ("tpu_custom_call" in ir_m) == expect_pallas
    if m == 48:
        ir_1024 = str(
            jax.jit(prequantized_fp8_matmul_hbm)
            .lower(
                jax.ShapeDtypeStruct((1024, q_lora), jnp.uint8),
                jax.ShapeDtypeStruct((1024, 1), jnp.float32),
                w_j,
                ws_j,
            )
            .compiler_ir()
        )
        assert "tpu_custom_call" not in ir_1024


@pytest.mark.multichip
@pytest.mark.parametrize("num_tokens", [32, 48])
def test_dcp2_standard_and_export_t32_t48_parity_on_tpu(num_tokens: int) -> None:
    """DCP=2 sparse_mla_dcp_standard_unified (T in {32, 48}) and
    sparse_mla_dcp_export_gathered_unified + sparse_mla_dcp_from_gathered_kv
    (T=32) match untuned sparse_mla_attention_dcp_unified on live TPU."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    if jax.devices()[0].platform != "tpu" or len(jax.local_devices()) < 2:
        pytest.skip("requires at least 2 TPU devices")

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME
    from vllm_torchtpu.kernels.mla.kv_cache_utils import (
        KVCacheLayout,
        KVCacheType,
        SparseMLAKVCacheSpec,
    )
    from vllm_torchtpu.layers.core import attention_interface
    from vllm_torchtpu.models.glm_loop.experimental.ops import (
        dual_bank_decode as db_ops,
    )

    dcp_size, interleave_size = 2, 4
    topk, num_heads, lkv_dim, rope_dim = 2048, 64, 512, 64
    page_size, num_pages = 1024, 8
    sm_scale, k_scale = 0.08, 0.5
    spec = SparseMLAKVCacheSpec.create(
        KVCacheType.UNIFIED,
        KVCacheLayout.SPARSECORE,
        num_pages,
        page_size,
        lkv_dim + rope_dim,
        4,
        rope_dim=rope_dim,
    )
    mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:dcp_size]), (DCP_AXIS_NAME,))
    sharded = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(DCP_AXIS_NAME)
    )
    sharded_2d = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(DCP_AXIS_NAME, None)
    )
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    rng = np.random.default_rng(20270102 + num_tokens)
    raw_cache = rng.integers(
        0, 100, size=(dcp_size * spec.shape[0], *spec.shape[1:]), dtype=np.uint32
    )
    kv_cache = jax.device_put(raw_cache, sharded)
    ql_nope = jax.device_put(
        jnp.asarray(
            rng.standard_normal((num_tokens, num_heads, lkv_dim)).astype(np.float32),
            dtype=jnp.bfloat16,
        ),
        rep,
    )
    q_pe = jax.device_put(
        jnp.asarray(
            rng.standard_normal((num_tokens, num_heads, rope_dim)).astype(np.float32),
            dtype=jnp.bfloat16,
        ),
        rep,
    )
    kv_c = jax.device_put(
        jnp.asarray(
            rng.standard_normal((num_tokens, lkv_dim)).astype(np.float32) * 0.25,
            dtype=jnp.float8_e4m3fn,
        ),
        rep,
    )
    k_pe = jax.device_put(
        jnp.asarray(
            rng.standard_normal((num_tokens, rope_dim)).astype(np.float32) * 0.25,
            dtype=jnp.float8_e4m3fn,
        ),
        rep,
    )
    seq_lens = jax.device_put(jnp.array([4096], dtype=jnp.int32), rep)
    block_tables = jax.device_put(jnp.arange(num_pages, dtype=jnp.int32), rep)
    q_loc = jax.device_put(jnp.array([0, num_tokens], dtype=jnp.int32), rep)
    r_dist = jax.device_put(jnp.array([0, 1, 1], dtype=jnp.int32), rep)

    local_topk_np = np.full((dcp_size * num_tokens, topk), -1, dtype=np.int32)
    for r in range(dcp_size):
        for t in range(num_tokens):
            row = r * num_tokens + t
            if r == 1 and t == num_tokens - 1:
                continue  # 0-owned-topk row -> -inf LSE
            cnt = 960 + (t % 7) * 16
            local_topk_np[row, :cnt] = rng.choice(2048, size=cnt, replace=False)
    local_topk = jax.device_put(local_topk_np, sharded_2d)

    ref_cache, ref_out, ref_lse = attention_interface.sparse_mla_attention_dcp_unified(
        ql_nope,
        q_pe,
        kv_c,
        k_pe,
        kv_cache,
        local_topk,
        seq_lens,
        block_tables,
        q_loc,
        r_dist,
        mesh,
        spec,
        sm_scale=sm_scale,
        k_scale=k_scale,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
        tune_glm52=False,
    )
    std_cache, std_out, std_lse = db_ops.sparse_mla_dcp_standard_unified(
        ql_nope,
        q_pe,
        kv_c,
        k_pe,
        kv_cache,
        local_topk,
        seq_lens,
        block_tables,
        q_loc,
        r_dist,
        mesh,
        spec,
        sm_scale=sm_scale,
        k_scale=k_scale,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
        tune_glm52=True,
    )
    np.testing.assert_array_equal(np.asarray(std_cache), np.asarray(ref_cache))
    owned = np.isfinite(np.asarray(ref_lse))
    np.testing.assert_allclose(
        np.asarray(std_out, dtype=np.float32)[owned],
        np.asarray(ref_out, dtype=np.float32)[owned],
        atol=2e-2,
        rtol=2e-2,
    )
    np.testing.assert_allclose(
        np.asarray(std_lse)[owned], np.asarray(ref_lse)[owned], atol=2e-2, rtol=2e-2
    )
    assert np.all(np.isneginf(np.asarray(std_lse)[~owned]))

    # Also verify Cycle-0 export + Cycle-1 gathered-KV consumer parity at T=32.
    if num_tokens == 32:
        exp_cache, exp_out, exp_lse, g_nope, g_rope, g_lens = (
            db_ops.sparse_mla_dcp_export_gathered_unified(
                ql_nope,
                q_pe,
                kv_c,
                k_pe,
                kv_cache,
                local_topk,
                seq_lens,
                block_tables,
                q_loc,
                r_dist,
                mesh,
                spec,
                sm_scale=sm_scale,
                k_scale=k_scale,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                tune_glm52=True,
            )
        )
        np.testing.assert_array_equal(np.asarray(exp_cache), np.asarray(ref_cache))
        np.testing.assert_allclose(
            np.asarray(exp_out, dtype=np.float32)[owned],
            np.asarray(ref_out, dtype=np.float32)[owned],
            atol=2e-2,
            rtol=2e-2,
        )
        np.testing.assert_allclose(
            np.asarray(exp_lse)[owned], np.asarray(ref_lse)[owned], atol=2e-2, rtol=2e-2
        )
        assert np.all(np.isneginf(np.asarray(exp_lse)[~owned]))
        c1_out, c1_lse = db_ops.sparse_mla_dcp_from_gathered_kv(
            ql_nope,
            q_pe,
            g_nope,
            g_rope,
            g_lens,
            q_loc,
            r_dist,
            mesh,
            sm_scale=sm_scale,
            k_scale=k_scale,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            tune_glm52=True,
        )
        np.testing.assert_allclose(
            np.asarray(c1_out, dtype=np.float32)[owned],
            np.asarray(ref_out, dtype=np.float32)[owned],
            atol=2e-2,
            rtol=2e-2,
        )
        np.testing.assert_allclose(
            np.asarray(c1_lse)[owned], np.asarray(ref_lse)[owned], atol=2e-2, rtol=2e-2
        )
        assert np.all(np.isneginf(np.asarray(c1_lse)[~owned]))


def test_decode_standard_mla_dcp2_dispatch_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DecodeDCPStandardMLAAttention routes DCP>1 unified caches through
    _decode_dcp_attn_op and falls back to super().forward on DCP=1."""
    tokens, h_loc, qk_nope, qk_rope, kv_lora, v_dim = 32, 8, 128, 64, 512, 128
    dcp_size = 2
    impl = SimpleNamespace(
        dcp_size=dcp_size,
        dcp_interleave_size=4,
        pcp_kv_gather=False,
        _quantized_kv_latents=lambda _layer, kc, kr: (kc, kr),
    )

    mla = VllmTPUMLAAttention.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(mla)
    mla.layer_name = "model.layers.3.self_attn.attn"
    mla.num_heads = h_loc
    mla.kv_lora_rank = kv_lora
    mla.qk_rope_head_dim = qk_rope
    mla.v_head_dim = v_dim
    mla.impl = impl
    mla.W_UK_T = torch.randn(h_loc, qk_nope, kv_lora) * 0.02
    mla.W_UV = torch.randn(h_loc, kv_lora, v_dim) * 0.02
    DecodeDCPStandardMLAAttention.bind(mla)

    unified_cache = (torch.zeros((2, 288, 128), dtype=torch.int32),)
    meta = SimpleNamespace(
        seq_lens=torch.zeros((8,), dtype=torch.int32),
        block_tables=torch.zeros((8,), dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        request_distribution=torch.tensor([0, 1, 1], dtype=torch.int32),
    )
    monkeypatch.setattr(
        decode_mla_mod,
        "get_attention_context",
        lambda _name: (meta, None, unified_cache, None),
    )
    attn_mock = MagicMock(
        return_value=(
            torch.randn(tokens, h_loc * dcp_size, kv_lora),
            torch.zeros((tokens, h_loc * dcp_size), dtype=torch.float32),
        )
    )
    mla._decode_dcp_attn_op = attn_mock
    monkeypatch.setattr(
        decode_mla_mod,
        "gather_dcp_queries",
        lambda qn, qp, *_a, **_kw: (
            qn.repeat(1, dcp_size, 1),
            qp.repeat(1, dcp_size, 1),
        ),
    )
    monkeypatch.setattr(
        decode_mla_mod,
        "merge_dcp_decode_outputs",
        lambda *_a, **_kw: torch.randn(tokens, h_loc, kv_lora),
    )
    fallback_mock = MagicMock(return_value=torch.zeros((tokens, h_loc * v_dim)))
    monkeypatch.setattr(VllmTPUMLAAttention, "forward", fallback_mock)

    q_nope = torch.randn(tokens, h_loc, qk_nope)
    q_pe = torch.randn(tokens, h_loc, qk_rope)
    kv_c = torch.randn(tokens, kv_lora)
    k_pe = torch.randn(tokens, qk_rope)
    topk = torch.zeros((tokens, 2048), dtype=torch.int32)

    out = mla((q_nope, q_pe), kv_c, k_pe, topk_indices=topk)
    assert out.shape == (tokens, h_loc * v_dim)
    attn_mock.assert_called_once()
    fallback_mock.assert_not_called()

    # DCP=1 falls back to super().forward.
    impl.dcp_size = 1
    mla((q_nope, q_pe), kv_c, k_pe, topk_indices=topk)
    fallback_mock.assert_called_once()
