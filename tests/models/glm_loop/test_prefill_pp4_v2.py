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
"""Phase-1 Modeling V2 tests for GLM-Loop experimental plan, PP4 backbone,
explicit GkvSlotHandle dataflow (zero layer.__dict__ mutations),
PipelinePhaseDriver, and FP8 SharedFeatures.moe_exchange_module."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from vllm.config.compilation import CompilationMode
from vllm.sequence import IntermediateTensors

from scripts.glm54_bench.prepare import build_config
from vllm_torchtpu import model_features
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import VllmTPUMLAAttention
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU
from vllm_torchtpu.models.glm_loop import shared_features
from vllm_torchtpu.models.glm_loop.experimental import (
    hooks as glm_hooks,
)
from vllm_torchtpu.models.glm_loop.experimental import (
    modeling_prefill_pp4 as pp4_mod,
)
from vllm_torchtpu.models.glm_loop.experimental import (
    plan as glm_plan,
)
from vllm_torchtpu.models.glm_loop.experimental.adapter.mla_common import (
    GkvSlotHandle,
)
from vllm_torchtpu.models.glm_loop.experimental.adapter.prefill_pp4_mla import (
    PrefillPP4Cycle0MLAAttention,
    PrefillPP4Cycle1MLAAttention,
)
from vllm_torchtpu.models.glm_loop.experimental.parallel import (
    moe_exchange,
    pp4_driver,
    pp4_gkv_pool,
)
from vllm_torchtpu.models.glm_loop.layers import GlmLoopLaterCycleDecoderLayer
from vllm_torchtpu.models.glm_loop.model import (
    GlmLoopForCausalLM,
    GlmLoopGenericModel,
)


def _vllm_cfg(
    *,
    arch: str = "GlmLoopForCausalLM",
    pp: int = 1,
    dp: int = 1,
    dcp: int = 1,
    spec: object = None,
    additional: dict | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(architectures=[arch]),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp,
            data_parallel_size=dp,
            decode_context_parallel_size=dcp,
        ),
        speculative_config=spec,
        additional_config=additional or {},
    )


def test_plan_auto_selection_overrides_and_shared_features() -> None:
    """Topology auto-selects the matching profile and gates moe_exchange_module."""
    pp4_cfg = _vllm_cfg(pp=4, dp=4)
    p_pp4 = glm_plan.resolve_glm_loop_plan(pp4_cfg)
    assert p_pp4.profile == "prefill-pp4-dp4"
    assert p_pp4.share_gather_kv is True
    assert p_pp4.use_slot_gkv is True
    assert p_pp4.compact_swa128 is True
    assert p_pp4.paired_moe_fold_shared_experts is True
    assert shared_features(pp4_cfg) == {
        "moe_exchange_module": (
            "vllm_torchtpu.models.glm_loop.experimental.parallel.moe_exchange"
        )
    }

    decode_cfg = _vllm_cfg(pp=1, dp=4, dcp=2, spec=SimpleNamespace(method="mtp"))
    p_dec = glm_plan.resolve_glm_loop_plan(decode_cfg)
    assert p_dec.profile == "decode-dcp2-dp16-mtp5"
    assert p_dec.share_gather_kv is True
    assert p_dec.use_slot_gkv is False
    assert p_dec.fused_decode_dual_bank is True
    assert p_dec.dcp_window_split is True
    assert p_dec.moe_exchange == "decode_ep32"
    assert shared_features(decode_cfg) == {
        "moe_exchange_module": (
            "vllm_torchtpu.models.glm_loop.experimental.parallel.moe_exchange"
        )
    }

    base_cfg = _vllm_cfg(pp=1, dp=1, dcp=1)
    assert glm_plan.resolve_glm_loop_plan(base_cfg).profile == "baseline"
    assert shared_features(base_cfg) == {}

    # Unrelated architecture returns empty features.
    other_cfg = _vllm_cfg(arch="DeepseekV3ForCausalLM", pp=4, dp=4)
    assert shared_features(other_cfg) == {}
    try:
        model_features.reset()
        model_features.configure(pp4_cfg)
        assert model_features.current().moe_exchange_module.endswith(
            "glm_loop.experimental.parallel.moe_exchange"
        )
        model_features.reset()
        model_features.configure(decode_cfg)
        assert model_features.current().moe_exchange_module.endswith(
            "glm_loop.experimental.parallel.moe_exchange"
        )
        model_features.reset()
        model_features.configure(base_cfg)
        assert model_features.current().moe_exchange_module == ""
    finally:
        model_features.reset()

    # Explicit additional_config profile selection works and rejects unknown keys/names.
    explicit_cfg = _vllm_cfg(
        pp=1,
        dp=4,
        dcp=2,
        additional={"model_plan": {"profile": "baseline"}},
    )
    p_explicit = glm_plan.resolve_glm_loop_plan(explicit_cfg)
    assert p_explicit.profile == "baseline"
    assert p_explicit.share_gather_kv is False

    bad_key_cfg = _vllm_cfg(
        pp=4,
        additional={"model_plan": {"profile": "prefill-pp4-dp4", "extra": "x"}},
    )
    with pytest.raises(ValueError, match="model_plan"):
        glm_plan.resolve_glm_loop_plan(bad_key_cfg)

    bad_name_cfg = _vllm_cfg(
        pp=4,
        additional={"model_plan": {"profile": "does-not-exist"}},
    )
    with pytest.raises(ValueError, match="Unknown GLM-Loop profile"):
        glm_plan.resolve_glm_loop_plan(bad_name_cfg)


def test_plan_bind_compile_key_factors_and_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """setup_runner binds plan, registers compile key, and hooks install PP4 driver."""
    registered: list[tuple[str, tuple[str, ...]]] = []
    monkeypatch.setattr(
        "vllm_torchtpu.compilation.tpu_compiler.register_compile_cache_key",
        lambda name, *, paths=(), env_factors=None: registered.append(
            (name, tuple(paths))
        ),
    )
    try:
        glm_hooks.setup_runner(_vllm_cfg(pp=4, dp=4))
        factors = glm_plan.compile_key_factors()
        assert factors["glm_loop_profile"] == "prefill-pp4-dp4"
        assert factors["glm_loop_plan"]["moe_exchange"] == "paired_ep4"
        assert registered and registered[-1][0] == "glm_loop"

        hooks = glm_hooks.make_hooks(SimpleNamespace())
        armed: list[object] = []
        monkeypatch.setattr(
            moe_exchange, "arm_shared_experts", lambda m: armed.append(m) or 1
        )
        fake_model = SimpleNamespace(
            model=MagicMock(spec=pp4_mod.GlmLoopPrefillPP4Model)
        )
        fake_runner = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=4),
            model=fake_model,
        )
        hooks.on_load(fake_runner)
        assert armed == [fake_model]
        driver = hooks.get_pipeline_driver(fake_runner)
        assert isinstance(driver, pp4_driver.FoldedPP4PhaseDriver)
    finally:
        glm_plan.unbind()


class _Norm(nn.Module):
    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            return x
        return x + residual, x + residual


class _FakeMlaCore(VllmTPUMLAAttention):
    """Lightweight CPU subclass of VllmTPUMLAAttention recording gkv_slot."""

    def __init__(self, slot: int) -> None:
        nn.Module.__init__(self)
        self.layer_name = f"model.layers.{slot}.self_attn.mla_attn"
        self.slot = slot
        self.mla_kv_spec = ()

    def forward(self, q, kv_c_normed, k_pe, output=None, *, gkv_slot=None, **kwargs):
        del kv_c_normed, k_pe, output, kwargs
        return q[0]


def _make_pp4_v2_stage_builder(monkeypatch: pytest.MonkeyPatch, *, full: bool = False):
    """Build PP1 (GlmLoopGenericModel) and PP4 (GlmLoopPrefillPP4Model) on CPU."""
    from vllm_torchtpu.models.glm_loop import layers as glm_layers
    from vllm_torchtpu.models.glm_loop import model as glm_model
    from vllm_torchtpu.models.glm_loop import modeling_generic as generic_mod

    pp = SimpleNamespace()
    for mod in (pp4_mod, generic_mod, glm_model):
        monkeypatch.setattr(mod, "get_pp_group", lambda: pp)
    for mod in (pp4_mod, generic_mod):
        monkeypatch.setattr(mod, "current_platform", SimpleNamespace(device_type="cpu"))
        monkeypatch.setattr(mod, "RMSNorm", lambda *a, **k: _Norm())
        monkeypatch.setattr(mod, "VocabParallelEmbedding", nn.Identity)
    monkeypatch.setattr(glm_model, "ParallelLMHead", nn.Identity)
    monkeypatch.setattr(glm_model, "LogitsProcessor", nn.Identity)

    slot_trace: list[tuple[str, int, int | None, int | None]] = []

    class _FakeAttnWrapper(nn.Module):
        def __init__(self, slot: int, table: torch.Tensor, *, anchor: int = 0) -> None:
            super().__init__()
            self.slot = slot
            self.table = table
            self.anchor = anchor
            self.mla_attn = _FakeMlaCore(slot)

        def forward(
            self,
            positions: torch.Tensor,
            hidden: torch.Tensor,
            _llama4: object = None,
            *,
            gkv_slot: GkvSlotHandle | None = None,
        ) -> torch.Tensor:
            rows = self.table[: hidden.shape[0]]
            if self.anchor:
                rows.copy_(positions[:, None] + self.anchor)
            core = self.mla_attn
            # Strictly verify ZERO layer.__dict__ side-channel keys ever exist.
            for forbidden in (
                "_loop_gkv_slot_ctx",
                "_capture_loop_gathered_kv",
                "_captured_loop_gathered_kv",
            ):
                assert forbidden not in core.__dict__, (
                    f"Forbidden side-channel key {forbidden} found on slot {self.slot}"
                )
            if gkv_slot is not None and isinstance(core, PrefillPP4Cycle0MLAAttention):
                idx = core._pp4_slot_layer_idx
                base = idx * gkv_slot.chunk_cap
                marker = int(positions[0].item()) * 100 + self.slot
                gkv_slot.nope_chunks[0][base : base + positions.shape[0]].fill_(marker)
                gkv_slot.kv_lens[idx, : positions.shape[0]].fill_(positions.shape[0])
                slot_trace.append(("write", self.slot, idx, marker))
            elif gkv_slot is not None and isinstance(
                core, PrefillPP4Cycle1MLAAttention
            ):
                idx = core._pp4_slot_layer_idx
                base = idx * gkv_slot.chunk_cap
                marker = int(gkv_slot.nope_chunks[0][base, 0, 0].item())
                assert int(gkv_slot.kv_lens[idx, 0].item()) == positions.shape[0]
                slot_trace.append(("read", self.slot, idx, marker))
            return rows[:, :1].float() / 100

    def fake_forward_wrapper(wrapper, positions, hidden_states, *, gkv_slot=None):
        return wrapper(positions, hidden_states, gkv_slot=gkv_slot)

    monkeypatch.setattr(pp4_mod, "forward_pp4_mla_wrapper", fake_forward_wrapper)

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
                    dcp_sharded=True,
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

    class _FakeLaterLayer(GlmLoopLaterCycleDecoderLayer):
        def __init__(
            self,
            *,
            vllm_config,
            prefix,
            source,
            topk_indices_buffer,
            window,
            bind_later_cycle_mla=None,
        ) -> None:
            nn.Module.__init__(self)
            self.hidden_size = source.hidden_size
            self.layer_idx = int(prefix.rsplit(".", 1)[1])
            self.routed_scaling_factor = source.routed_scaling_factor
            self.self_attn = _FakeLaterAttn(
                source=source.self_attn,
                prefix=f"{prefix}.self_attn",
                topk_indices_buffer=topk_indices_buffer,
                window=window,
                bind_later_cycle_mla=bind_later_cycle_mla,
            )
            self.input_layernorm = source.input_layernorm
            self.post_attention_layernorm = source.post_attention_layernorm
            self.mlp = source.mlp

    monkeypatch.setattr(glm_layers, "DeepseekV2DecoderLayer", _FakeSourceLayer)
    monkeypatch.setattr(glm_layers, "GlmLoopLaterCycleDecoderLayer", _FakeLaterLayer)

    def make_layers(count, layer_fn, prefix):
        bounds = (0, 26, 54, 82, 106) if full else (0, 4, 8, 16, 18)
        if pp.world_size == 1:
            bounds = (0, count)
        start, end = bounds[pp.rank_in_group : pp.rank_in_group + 2]
        return (
            start,
            end,
            nn.ModuleList(
                layer_fn(prefix=f"{prefix}.{i}")
                if start <= i < end
                else pp4_mod.PPMissingLayer()
                for i in range(count)
            ),
        )

    monkeypatch.setattr(pp4_mod, "make_layers", make_layers)
    monkeypatch.setattr(generic_mod, "make_layers", make_layers)

    def build(rank: int, size: int = 4, *, max_tokens: int = 16):
        pp.rank_in_group, pp.world_size = rank, size
        pp.is_first_rank, pp.is_last_rank = rank == 0, rank == size - 1
        cfg = SimpleNamespace(**build_config(full=full))
        cfg.hidden_size, cfg.rms_norm_eps = 4, 1e-6
        vllm_cfg = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=cfg, architectures=["GlmLoopForCausalLM"]
            ),
            quant_config=None,
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=size,
                data_parallel_size=4 if size == 4 else 1,
                decode_context_parallel_size=1,
                eplb_config=SimpleNamespace(num_redundant_experts=0),
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=max_tokens),
            compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
            speculative_config=None,
            additional_config={},
        )
        lm = GlmLoopForCausalLM(vllm_config=vllm_cfg)
        if size == 4:
            assert isinstance(lm.model, pp4_mod.GlmLoopPrefillPP4Model)
        else:
            assert isinstance(lm.model, GlmLoopGenericModel)
        for i, gate in enumerate(lm.model.loop_damp_gates):
            nn.init.constant_(gate.weight, 0.1)
            nn.init.constant_(gate.bias, i - 0.5)
        return lm

    return build, slot_trace


def _pack(x: torch.Tensor, gate: IntermediateTensors | None = None):
    data = {"hidden_states": x, "residual": torch.zeros_like(x)}
    if gate is not None:
        data.update(cycle_input=gate["cycle_input"], beta=gate["beta"])
    return IntermediateTensors(data)


def _sum(out: IntermediateTensors) -> torch.Tensor:
    return out["hidden_states"] + out["residual"]


@pytest.mark.parametrize("full", [False, True])
@torch.no_grad()
def test_prefill_pp4_v2_pingpong_matches_generic_pp1(
    monkeypatch: pytest.MonkeyPatch, full: bool
) -> None:
    """GlmLoopPrefillPP4Model depth-2 ping-pong matches GlmLoopGenericModel."""
    build, _ = _make_pp4_v2_stage_builder(monkeypatch, full=full)
    pos_a = torch.arange(8)
    x_a = torch.arange(32).reshape(8, 4).float() / 10
    pos_b = torch.arange(10, 18)
    x_b = (torch.arange(32).reshape(8, 4).float() + 3.0) / 10

    pp1 = build(0, 1)
    expected_a = pp1(None, pos_a, inputs_embeds=x_a)
    expected_b = pp1(None, pos_b, inputs_embeds=x_b)

    s0, s1, s2, s3 = build(0), build(1), build(2), build(3)
    in_a = s0(None, pos_a, inputs_embeds=x_a)
    in_b = s0(None, pos_b, inputs_embeds=x_b)

    out_1a_a, saved_1a_a = s1.model.forward_phase0(None, pos_a, in_a)
    btopk_a = out_1a_a["boundary_topk"].clone()
    s2.model.topk_indices_buffer[:8].copy_(btopk_a)
    out_2a_a, saved_2a_a = s2.model.forward_phase0(None, pos_a, _pack(_sum(out_1a_a)))

    out_1a_b, saved_1a_b = s1.model.forward_phase0(None, pos_b, in_b)

    s1.model.restore_topk(saved_1a_a, 8)
    out_1b_a = s1.model.forward_phase1(pos_a, _pack(_sum(out_2a_a), out_1a_a))

    btopk_b = out_1a_b["boundary_topk"].clone()
    s2.model.topk_indices_buffer[:8].copy_(btopk_b)
    out_2a_b, saved_2a_b = s2.model.forward_phase0(None, pos_b, _pack(_sum(out_1a_b)))

    s2.model.restore_topk(saved_2a_a, 8, boundary_topk=btopk_a)
    out_2b_a = s2.model.forward_phase1(pos_a, _pack(_sum(out_1b_a), out_1b_a))

    s1.model.restore_topk(saved_1a_b, 8)
    out_1b_b = s1.model.forward_phase1(pos_b, _pack(_sum(out_2a_b), out_1a_b))

    s2.model.restore_topk(saved_2a_b, 8, boundary_topk=btopk_b)
    out_2b_b = s2.model.forward_phase1(pos_b, _pack(_sum(out_1b_b), out_1b_b))

    torch.testing.assert_close(s3(None, pos_a, out_2b_a), expected_a)
    torch.testing.assert_close(s3(None, pos_b, out_2b_b), expected_b)


@torch.no_grad()
def test_explicit_gkv_slot_dataflow_zero_dict_mutations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persistent GkvSlotHandle flows explicitly into Cycle 0 & Cycle 1 with
    zero layer.__dict__ side-channel keys and exact HBM reserve accounting."""
    from vllm_torchtpu.kernels.mla.kv_cache_utils import KVCacheType

    build, slot_trace = _make_pp4_v2_stage_builder(monkeypatch, full=False)
    s1 = build(1, max_tokens=16)
    s1.model.config.index_topk = 32
    s1.model.gkv_pool._index_topk = 32

    prebuild_calls: list[tuple[str, int, int, int, int]] = []
    for core in s1.model.gkv_pool._source_mlas:
        core.mla_kv_spec = (
            SimpleNamespace(cache_type=KVCacheType.UNIFIED, torch_dtype=torch.int32),
        )
        core.prebuild_slot_export_op = (
            lambda *, num_slot_chunks, layer_idx, chunk_cap, s=core.slot: (
                prebuild_calls.append(
                    ("export", s, num_slot_chunks, layer_idx, chunk_cap)
                )
            )
        )
    for _, core in s1.model.gkv_pool._target_mlas:
        core.prebuild_slot_prefix_op = (
            lambda *, num_slot_chunks, layer_idx, chunk_cap, s=core.slot: (
                prebuild_calls.append(
                    ("prefix", s, num_slot_chunks, layer_idx, chunk_cap)
                )
            )
        )

    alloc_bytes = s1.model.gkv_pool.allocate(16, 2, torch.device("cpu"))
    expected_bytes = 2 * 2 * 16 * (32 * 640 + 4)
    assert alloc_bytes == expected_bytes
    assert (
        s1.model.gkv_pool.reserve_bytes(
            max_tokens=16, depth=2, block_size=1024, head_size=576, cache_dtype="fp8"
        )
        == expected_bytes
    )
    assert prebuild_calls == [
        ("export", 4, 1, 0, 16),
        ("export", 5, 1, 1, 16),
        ("prefix", 10, 1, 0, 16),
        ("prefix", 11, 1, 1, 16),
    ]

    idx0, slot0 = s1.model.gkv_pool.next_slot()
    idx1, slot1 = s1.model.gkv_pool.next_slot()
    assert (idx0, idx1) == (0, 1)
    assert isinstance(slot0, GkvSlotHandle) and isinstance(slot1, GkvSlotHandle)
    assert slot0 is not slot1

    pos_a = torch.arange(1, 17)
    pos_b = torch.arange(20, 28)
    out_a, topk_a = s1.model.forward_phase0(
        None, pos_a, _pack(torch.ones((16, 4))), gkv_slot=slot0
    )
    out_b, topk_b = s1.model.forward_phase0(
        None, pos_b, _pack(torch.ones((8, 4))), gkv_slot=slot1
    )
    # Zero _loop_gkv_* side-band keys in IntermediateTensors.
    assert not any(k.startswith("_loop_gkv_") for k in out_a.tensors)
    assert not any(k.startswith("_loop_gkv_") for k in out_b.tensors)

    s1.model.restore_topk(topk_a, 16)
    s1.model.forward_phase1(pos_a, _pack(_sum(out_a), out_a), gkv_slot=slot0)
    s1.model.restore_topk(topk_b, 8)
    s1.model.forward_phase1(pos_b, _pack(_sum(out_b), out_b), gkv_slot=slot1)

    assert slot_trace == [
        ("write", 4, 0, 104),
        ("write", 5, 1, 105),
        ("write", 4, 0, 2004),
        ("write", 5, 1, 2005),
        ("read", 10, 0, 104),
        ("read", 11, 1, 105),
        ("read", 10, 0, 2004),
        ("read", 11, 1, 2005),
    ]
    s1.model.gkv_pool.release()
    assert s1.model.gkv_pool.get(0) is None
    assert isinstance(
        pp4_gkv_pool.GlmLoopPP4GkvPool(source_mlas=[], target_mlas=[], index_topk=32),
        pp4_gkv_pool.GlmLoopPP4GkvPool,
    )


def test_fp8_moe_exchange_module_seam_dispatch() -> None:
    """SharedFeatures.moe_exchange_module drives VllmFp8MoEMethodTPU without
    hard-coded model checks in fp8.py."""
    calls: list[str] = []
    expected = torch.zeros((4, 8), dtype=torch.bfloat16)

    class _FakeExchange:
        @staticmethod
        def offer_fp8(layer, method, *, activation):
            calls.append(f"offer:{activation}")
            return True

        @staticmethod
        def prebuild(layer, method, *, activation, scaled=True):
            calls.append(f"prebuild:{activation}:{scaled}")

        @staticmethod
        def prepare_router_logits(layer, method, router_logits):
            calls.append("prepare_logits")
            return router_logits

        @staticmethod
        def forward(
            layer,
            x,
            topk_weights,
            topk_ids,
            *,
            activation,
            w1_scale,
            w2_scale,
        ):
            calls.append(f"forward:{activation}")
            return expected

    method = object.__new__(VllmFp8MoEMethodTPU)
    method._use_adaptive_fused_moe = False
    method._tpu_activation_str = "silu"
    method._tpu_topk_weights_float32 = False
    method._moe_exchange_module = _FakeExchange
    assert method.supports_internal_mk is True

    layer = MagicMock()
    layer.quant_method = method
    layer.moe_config.experts_per_token = 2
    layer.renormalize = True
    layer.scoring_func = "softmax"
    layer.routed_scaling_factor = 1.0
    layer.e_score_correction_bias = None
    layer.custom_routing_function = None
    layer.hash_indices_table = None
    layer.use_grouped_topk = False
    layer.capture_fn = None
    layer._tpu_routing_counts = None
    layer.w13_weight_scale_inv = torch.ones((1,))
    layer.w2_weight_scale_inv = torch.ones((1,))

    out = VllmFp8MoEMethodTPU.apply_monolithic(
        method,
        layer,
        torch.zeros((4, 8), dtype=torch.bfloat16),
        torch.zeros((4, 4), dtype=torch.float32),
    )
    assert out is expected

    # Monolithic exchange path (Decode EP32): preempts FUSED_MOE_EP_OP_ATTR and
    # never invokes prepare_router_logits or paired forward.
    from vllm_torchtpu.layers.adapter import fused_moe_ep, routing_moe

    monolithic_sentinel = torch.ones((4, 8), dtype=torch.bfloat16)
    mono_calls: list[bool] = []

    class _FakeMonolithicExchange:
        @staticmethod
        def offer_fp8(layer, method, *, activation):
            return True

        @staticmethod
        def prebuild(layer, method, *, activation, scaled=True):
            return None

        @staticmethod
        def is_monolithic_exchange(_method) -> bool:
            return True

        @staticmethod
        def prepare_router_logits(*_a, **_kw):
            raise AssertionError("prepare_router_logits must not run for monolithic")

        @staticmethod
        def forward(*_a, **_kw):
            raise AssertionError("paired forward must not run for monolithic")

        @staticmethod
        def forward_monolithic(
            _method,
            _layer,
            _x,
            _logits,
            *,
            is_sequence_parallel: bool = False,
            shared_partial=None,
        ):
            mono_calls.append(is_sequence_parallel)
            return monolithic_sentinel

    mono_method = object.__new__(VllmFp8MoEMethodTPU)
    mono_method._use_adaptive_fused_moe = False
    mono_method._tpu_activation_str = "silu"
    mono_method._tpu_topk_weights_float32 = False
    mono_method._moe_exchange_module = _FakeMonolithicExchange
    setattr(mono_method, fused_moe_ep.FUSED_MOE_EP_OP_ATTR, object())
    layer.moe_config.is_sequence_parallel = False

    out_mono = VllmFp8MoEMethodTPU.apply_monolithic(
        mono_method,
        layer,
        torch.zeros((4, 8), dtype=torch.bfloat16),
        torch.zeros((4, 4), dtype=torch.float32),
    )
    assert out_mono is monolithic_sentinel
    assert mono_calls == [False]

    # Tail of process_weights_after_loading must skip generic fused-EP and
    # routing-MoE prebuilds and leave both attrs None once a monolithic
    # exchange is armed.
    load_method = object.__new__(VllmFp8MoEMethodTPU)
    load_method._tpu_topk_weights_float32 = False
    load_method._moe_exchange_module = None
    with (
        patch.object(
            load_method,
            "_offer_moe_exchange",
            side_effect=lambda *_a, **_kw: setattr(
                load_method, "_moe_exchange_module", _FakeMonolithicExchange
            ),
        ),
        patch.object(
            fused_moe_ep,
            "prebuild_fused_moe_ep",
            side_effect=AssertionError("prebuild_fused_moe_ep must not run"),
        ),
        patch.object(
            routing_moe,
            "prebuild_routing_moe",
            side_effect=AssertionError("prebuild_routing_moe must not run"),
        ),
    ):
        load_method._prebuild_ep_and_exchange_ops(layer, "silu")
    assert getattr(load_method, fused_moe_ep.FUSED_MOE_EP_OP_ATTR) is None
    assert getattr(load_method, routing_moe.ROUTING_MOE_OP_ATTR) is None
    assert calls == ["prepare_logits", "forward:silu"]


def test_fp8_offer_moe_exchange_weight_load_arming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_offer_moe_exchange imports moe_exchange_module, calls offer_fp8 and
    prebuild, and respects offer=False, empty feature, and collective guards."""
    import sys
    import types

    from vllm_torchtpu import envs

    calls: list[str] = []
    accept = {"value": True}
    fake_mod = types.ModuleType("_fake_glm_moe_exchange")

    def _offer_fp8(layer, method, *, activation):
        calls.append(f"offer:{activation}")
        return accept["value"]

    def _prebuild(layer, method, *, activation):
        calls.append(f"prebuild:{activation}")

    fake_mod.offer_fp8 = _offer_fp8  # type: ignore[attr-defined]
    fake_mod.prebuild = _prebuild  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_fake_glm_moe_exchange", fake_mod)
    monkeypatch.setattr(envs, "TPU_MOE_FP8_ALL_GATHER", False)

    def _fresh_method() -> VllmFp8MoEMethodTPU:
        m = object.__new__(VllmFp8MoEMethodTPU)
        m._tpu_topk_weights_float32 = False
        m._moe_exchange_module = None
        return m

    try:
        # 1. Active feature + offer_fp8 True -> prebuild runs and module is stored.
        model_features._current = model_features.SharedFeatures(
            moe_exchange_module="_fake_glm_moe_exchange"
        )
        m1 = _fresh_method()
        m1._offer_moe_exchange(MagicMock(), "silu")
        assert m1._moe_exchange_module is fake_mod
        assert calls == ["offer:silu", "prebuild:silu"]

        # 2. offer_fp8 False -> prebuild skipped, _moe_exchange_module stays None.
        calls.clear()
        accept["value"] = False
        m2 = _fresh_method()
        m2._offer_moe_exchange(MagicMock(), "silu")
        assert m2._moe_exchange_module is None
        assert calls == ["offer:silu"]

        # 3. Empty feature -> nothing imported or armed.
        calls.clear()
        accept["value"] = True
        model_features._current = model_features.SharedFeatures()
        m3 = _fresh_method()
        m3._offer_moe_exchange(MagicMock(), "silu")
        assert m3._moe_exchange_module is None
        assert calls == []

        # 4. TPU_MOE_FP8_ALL_GATHER=True (moe_owns_collectives) -> declined.
        model_features._current = model_features.SharedFeatures(
            moe_exchange_module="_fake_glm_moe_exchange"
        )
        monkeypatch.setattr(envs, "TPU_MOE_FP8_ALL_GATHER", True)
        m4 = _fresh_method()
        m4._offer_moe_exchange(MagicMock(), "silu")
        assert m4._moe_exchange_module is None
        assert calls == []
    finally:
        model_features.reset()


def test_pp4_config_rejects_non_pp4_plan_and_non_unified_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PP4 refuses non-prefill_pp4 plans and non-unified sparse MLA KV caches."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.glm_loop.config import GlmLoopTextConfig
    from vllm_torchtpu.models.glm_loop.entry import TPUGlmLoopConfig
    from vllm_torchtpu.models.glm_loop.layout import expand_glm_loop_config

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "4,4,8,2")
    monkeypatch.setenv("TPU_PP_HANDOFF_DEPTH", "2")
    monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", "0")
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
    monkeypatch.setenv("TPU_MOE_SEQUENCE_PARALLEL", "0")
    monkeypatch.setattr(envs, "TPU_SPARSE_MLA_UNIFIED_CACHE", True)

    def _pp4_cfg(*, additional=None, cache_dtype="fp8"):
        hf = GlmLoopTextConfig(**build_config())
        expand_glm_loop_config(hf)
        return SimpleNamespace(
            additional_config=additional or {},
            model_config=SimpleNamespace(hf_text_config=hf),
            load_config=SimpleNamespace(load_format="dummy"),
            cache_config=SimpleNamespace(block_size=1024, cache_dtype=cache_dtype),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=4,
                tensor_parallel_size=1,
                data_parallel_size=2,
                data_parallel_size_local=2,
                enable_expert_parallel=True,
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
                nnodes=1,
            ),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=1024,
                enable_chunked_prefill=True,
                async_scheduling=False,
            ),
            speculative_config=None,
            kv_transfer_config=None,
        )

    TPUGlmLoopConfig.verify_and_update_config(_pp4_cfg())
    with pytest.raises(NotImplementedError, match="baseline"):
        TPUGlmLoopConfig.verify_and_update_config(
            _pp4_cfg(additional={"model_plan": {"profile": "baseline"}})
        )
    with pytest.raises(NotImplementedError, match="decode-dcp2-dp16-mtp5"):
        TPUGlmLoopConfig.verify_and_update_config(
            _pp4_cfg(additional={"model_plan": {"profile": "decode-dcp2-dp16-mtp5"}})
        )
    monkeypatch.setattr(envs, "TPU_SPARSE_MLA_UNIFIED_CACHE", False)
    with pytest.raises(NotImplementedError, match="unified sparse MLA"):
        TPUGlmLoopConfig.verify_and_update_config(_pp4_cfg())


@torch.no_grad()
def test_prefill_pp4_forward_with_exchange_depth1_and_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """forward_with_exchange matches GlmLoopGenericModel (depth-1) and handles
    loop_exchange=None warmup on both PP1 and PP2."""
    build, _ = _make_pp4_v2_stage_builder(monkeypatch, full=False)
    pos = torch.arange(8)
    x = torch.arange(32).reshape(8, 4).float() / 10
    expected = build(0, 1)(None, pos, inputs_embeds=x)

    s0, s1, s2, s3 = build(0), build(1), build(2), build(3)
    in_s1 = s0(None, pos, inputs_embeds=x)

    # Standalone warmup / profile path (loop_exchange=None) executes both phases.
    w1 = s1(None, pos, in_s1)
    assert isinstance(w1, IntermediateTensors)
    assert {"hidden_states", "residual", "cycle_input", "beta"} <= set(w1.tensors)
    s2.model.topk_indices_buffer.fill_(-1)
    w2 = s2(None, pos, in_s1)
    assert isinstance(w2, IntermediateTensors)
    assert set(w2.tensors) == {"hidden_states", "residual"}

    # Full depth-1 round trip with explicit loop_exchange callbacks matches PP1.
    sent: dict[str, IntermediateTensors] = {}

    def exchange1(out: IntermediateTensors) -> IntermediateTensors:
        btopk = out["boundary_topk"]
        s2.model.topk_indices_buffer[:8].copy_(btopk)
        sent["in_s2"] = _pack(_sum(out))
        sent["out_s2_p0"] = s2.model(None, pos, sent["in_s2"])
        return _pack(_sum(sent["out_s2_p0"]), out)

    repeat = s1(None, pos, in_s1, loop_exchange=exchange1)

    def exchange2(out: IntermediateTensors) -> IntermediateTensors:
        torch.testing.assert_close(_sum(out), _sum(sent["out_s2_p0"]))
        return _pack(_sum(repeat), repeat)

    final = s2(None, pos, sent["in_s2"], loop_exchange=exchange2)
    assert set(final.tensors) == {"hidden_states", "residual"}
    torch.testing.assert_close(s3(None, pos, final), expected)


@pytest.mark.parametrize("mode", ["slot", "fallback_distinct", "fallback_shared"])
@torch.no_grad()
def test_prefill_pp4_mla_adapters_forward_slot_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """PrefillPP4Cycle0MLAAttention and PrefillPP4Cycle1MLAAttention execute
    export/prefix/window ops in the right order and copy_ into the window cache."""
    from vllm_torchtpu.models.glm_loop.experimental.adapter import (
        prefill_pp4_mla as mla_mod,
    )

    T, H, qk_nope_dim, rope_dim, lkv_dim, v_dim = 4, 2, 4, 2, 6, 5
    calls: list[str] = []

    def _make_stub_core(name: str) -> VllmTPUMLAAttention:
        core = object.__new__(VllmTPUMLAAttention)
        nn.Module.__init__(core)
        core.layer_name = name
        core.num_heads = H
        core.kv_lora_rank = lkv_dim
        core.qk_rope_head_dim = rope_dim
        core.v_head_dim = v_dim
        core.W_UK_T = torch.randn(H, qk_nope_dim, lkv_dim)
        core.W_UV = torch.randn(H, lkv_dim, v_dim)
        core.impl = SimpleNamespace(
            _quantized_kv_latents=lambda _s, kv_c, k_pe: (kv_c, k_pe)
        )
        return core

    c0 = PrefillPP4Cycle0MLAAttention.bind(
        _make_stub_core("layers.0.mla"), slot_layer_idx=0
    )
    c1 = PrefillPP4Cycle1MLAAttention.bind(
        _make_stub_core("layers.1.mla"),
        source_mla=c0,
        window_size=128,
        swa_kv_cache=True,
        slot_layer_idx=0,
    )

    src_cache = torch.zeros(2, 4)
    win_cache = src_cache if mode == "fallback_shared" else torch.zeros(2, 4)
    updated_win = torch.full_like(win_cache, 7.0)
    meta = SimpleNamespace(
        seq_lens=torch.tensor([4]),
        block_tables=torch.tensor([[0]]),
        query_start_loc=torch.tensor([0, 4]),
        request_distribution=torch.tensor([0, 1, 1]),
    )
    contexts = {
        c0.layer_name: (meta, None, (src_cache,), None),
        c1.layer_name: (meta, None, (win_cache,), None),
    }
    monkeypatch.setattr(mla_mod, "get_attention_context", lambda n: contexts[n])

    latent_out = torch.randn(T, H, lkv_dim)
    lse = torch.zeros(T, H)
    c0._pp4_export_slot_ops[1] = lambda *_a: (calls.append("c0_export"), latent_out)[1]
    c1._pp4_prefix_slot_ops[1] = lambda *_a: (
        calls.append("c1_prefix_slot"),
        (latent_out, lse),
    )[1]
    c1._pp4_prefix_read_lse_op = lambda *_a: (
        calls.append("c1_prefix_read"),
        (latent_out, lse),
    )[1]
    c1._pp4_window_prior_op = lambda *_a: (
        calls.append("c1_win_prior"),
        (updated_win, latent_out),
    )[1]
    c1._pp4_window_lse_op = lambda *_a: (
        calls.append("c1_win_lse"),
        (updated_win, latent_out, lse),
    )[1]

    q = (torch.randn(T, H, qk_nope_dim), torch.randn(T, H, rope_dim))
    kv_c = torch.randn(T, lkv_dim)
    k_pe = torch.randn(T, 1, rope_dim)
    topk = torch.zeros((T, 4), dtype=torch.int32)
    slot = (
        GkvSlotHandle(
            nope_chunks=(torch.zeros(4, 2, 2),),
            rope_chunks=(torch.zeros(4, 1, 2),),
            kv_lens=torch.zeros(1, 4, dtype=torch.int32),
            chunk_cap=4,
        )
        if mode == "slot"
        else None
    )

    if mode == "slot":
        out0 = c0.forward(q, kv_c, k_pe, topk_indices=topk, gkv_slot=slot)
        assert out0.shape == (T, H * v_dim)
    out1 = c1.forward(q, kv_c, k_pe, topk_indices=topk, gkv_slot=slot)
    assert out1.shape == (T, H * v_dim)
    torch.testing.assert_close(win_cache, updated_win)
    if mode == "slot":
        assert calls == ["c0_export", "c1_prefix_slot", "c1_win_prior"]
    elif mode == "fallback_distinct":
        assert calls == ["c1_prefix_read", "c1_win_prior"]
    else:
        assert calls == ["c1_win_lse", "c1_prefix_read"]


@pytest.mark.parametrize("shared_indexer", [True, False])
@torch.no_grad()
def test_forward_pp4_mla_wrapper_early_chunk0_ordering(
    monkeypatch: pytest.MonkeyPatch, shared_indexer: bool
) -> None:
    """Shared-Indexer Cycle-0 layers launch KV scatter + Chunk-0 SC gather
    before q_a_layernorm / q_b_proj and anchor before attend_from_chunk0;
    non-shared Indexer layers keep the standard path."""
    from vllm_torchtpu.kernels.mla.kv_cache_utils import KVCacheType
    from vllm_torchtpu.models.glm_loop.experimental.adapter import (
        prefill_pp4_mla as mla_mod,
    )

    T, H, qk_nope_dim, rope_dim, lkv_dim, v_dim = 8, 2, 4, 2, 6, 5
    events: list[str] = []

    core = object.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(core)
    core.layer_name = "layers.27.mla"
    core.num_heads = H
    core.kv_lora_rank = lkv_dim
    core.qk_rope_head_dim = rope_dim
    core.v_head_dim = v_dim
    core.mla_kv_spec = (SimpleNamespace(cache_type=KVCacheType.UNIFIED),)
    c0 = PrefillPP4Cycle0MLAAttention.bind(core, slot_layer_idx=1)

    c0_nope = torch.zeros(8, 2, 2)
    c0_rope = torch.zeros(8, 1, 2)
    kv_lens = torch.zeros(T, dtype=torch.int32)
    phys_idx = torch.zeros(T, 4, dtype=torch.int32)
    bar_qn = torch.full((T, H, qk_nope_dim), 11.0, dtype=torch.bfloat16)
    bar_qp = torch.full((T, H, rope_dim), 12.0, dtype=torch.bfloat16)
    bar_cn = torch.full_like(c0_nope, 13.0)
    bar_cr = torch.full_like(c0_rope, 14.0)
    seen_barrier: list[tuple[torch.Tensor, ...]] = []
    seen_attend: list[tuple[torch.Tensor, ...]] = []

    def _prepare_chunk0(*_a, **_kw):
        events.append("prepare_chunk0")
        return c0_nope, c0_rope, kv_lens, phys_idx

    def _attend_from_chunk0(_cache, q, cn, cr, *_a, **_kw):
        events.append("attend_from_chunk0")
        seen_attend.append((q[0], q[1], cn, cr))
        return torch.zeros(T, H * v_dim, dtype=torch.bfloat16)

    def _std_forward(*_a, **_kw):
        events.append("std_forward")
        return torch.zeros(T, H * v_dim, dtype=torch.bfloat16)

    c0.prepare_chunk0 = _prepare_chunk0  # type: ignore[method-assign]
    c0.attend_from_chunk0 = _attend_from_chunk0  # type: ignore[method-assign]
    c0.forward = _std_forward  # type: ignore[method-assign]

    monkeypatch.setattr(
        mla_mod,
        "get_attention_context",
        lambda _n: (SimpleNamespace(), None, (torch.zeros(2, 4),), None),
    )

    def _fake_barrier(qn, qp, cn, cr):
        events.append("c0_barrier")
        seen_barrier.append((qn, qp, cn, cr))
        return bar_qn, bar_qp, bar_cn, bar_cr

    monkeypatch.setattr(mla_mod, "_C0_BARRIER_OP", _fake_barrier)

    wrapper = SimpleNamespace(
        mla_attn=c0,
        is_sparse=True,
        indexer=None
        if shared_indexer
        else (lambda *_a: torch.zeros(T, 4, dtype=torch.int32)),
        indexer_rope_emb=None,
        skip_topk=shared_indexer,
        topk_indices_buffer=torch.zeros(T, 4, dtype=torch.int32),
        num_heads=H,
        dcp_group_size=1,
        qk_head_dim=qk_nope_dim + rope_dim,
        qk_nope_head_dim=qk_nope_dim,
        qk_rope_head_dim=rope_dim,
        v_head_dim=v_dim,
        rotary_emb=None,
        g_proj=None,
        _project_qkv_a=lambda x: (
            torch.zeros(T, 8, dtype=torch.bfloat16),
            torch.zeros(T, lkv_dim + rope_dim, dtype=torch.bfloat16),
            None,
        ),
        _split_kv_lora=lambda kv: (kv[:, :lkv_dim], kv[:, lkv_dim:]),
        q_a_layernorm=lambda q_c: (events.append("q_a_layernorm"), q_c)[1],
        q_b_proj=lambda q_c: (
            events.append("q_b_proj"),
            (torch.zeros(T, H * (qk_nope_dim + rope_dim), dtype=torch.bfloat16), None),
        )[1],
        o_proj=lambda out: (events.append("o_proj"), (out, None))[1],
    )

    slot = GkvSlotHandle(
        nope_chunks=(torch.zeros(8, 2, 2),),
        rope_chunks=(torch.zeros(8, 1, 2),),
        kv_lens=torch.zeros(2, T, dtype=torch.int32),
        chunk_cap=8,
    )
    out = mla_mod.forward_pp4_mla_wrapper(
        wrapper,
        torch.arange(T, dtype=torch.int32),
        torch.zeros(T, 16, dtype=torch.bfloat16),
        gkv_slot=slot,
    )
    assert out.shape == (T, H * v_dim)
    if shared_indexer:
        assert events == [
            "prepare_chunk0",
            "q_a_layernorm",
            "q_b_proj",
            "c0_barrier",
            "attend_from_chunk0",
            "o_proj",
        ]
        assert seen_barrier[0][2] is c0_nope
        assert seen_barrier[0][3] is c0_rope
        assert seen_attend[0] == (bar_qn, bar_qp, bar_cn, bar_cr)
    else:
        assert events == ["q_a_layernorm", "q_b_proj", "std_forward", "o_proj"]


@pytest.mark.parametrize("is_neox", [False, True])
@torch.no_grad()
def test_forward_pp4_mla_wrapper_early_chunk0_rope_and_fallback(
    monkeypatch: pytest.MonkeyPatch, is_neox: bool
) -> None:
    """Split-RoPE early Chunk-0 path rotates k_pe and q_pe identically to
    wrapper.rotary_emb(positions, q_pe, k_pe), and falls back cleanly when
    extract_rotary_cos_sin returns None (e.g., 2-D positions)."""
    from vllm_torchtpu.kernels.mla.kv_cache_utils import KVCacheType
    from vllm_torchtpu.models.glm_loop.experimental.adapter import (
        prefill_pp4_mla as mla_mod,
    )
    from vllm_torchtpu.rope_in_graph import rotate_fp32

    torch.manual_seed(7)
    T, H, qk_nope_dim, rope_dim, lkv_dim, v_dim = 8, 2, 4, 8, 6, 5
    cos_sin_cache = torch.randn(32, rope_dim, dtype=torch.float32)

    class _StubRotary:
        def __init__(self) -> None:
            self.head_size = rope_dim
            self.rotary_dim = rope_dim
            self.is_neox_style = is_neox
            self.cos_sin_cache = cos_sin_cache

        def __call__(
            self, pos: torch.Tensor, q: torch.Tensor, k: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            cos, sin = self.cos_sin_cache.index_select(0, pos.flatten()).chunk(
                2, dim=-1
            )
            return (
                rotate_fp32(
                    q,
                    cos,
                    sin,
                    num_tokens=q.shape[0],
                    head_size=self.head_size,
                    rotary_dim=self.rotary_dim,
                    is_neox_style=self.is_neox_style,
                ),
                rotate_fp32(
                    k,
                    cos,
                    sin,
                    num_tokens=k.shape[0],
                    head_size=self.head_size,
                    rotary_dim=self.rotary_dim,
                    is_neox_style=self.is_neox_style,
                ),
            )

    rotary = _StubRotary()
    raw_kv = torch.randn(T, lkv_dim + rope_dim, dtype=torch.bfloat16)
    raw_q = torch.randn(T, H * (qk_nope_dim + rope_dim), dtype=torch.bfloat16)
    positions = torch.arange(T, dtype=torch.int32)

    core = object.__new__(VllmTPUMLAAttention)
    nn.Module.__init__(core)
    core.layer_name = "layers.27.mla"
    core.num_heads = H
    core.kv_lora_rank = lkv_dim
    core.qk_rope_head_dim = rope_dim
    core.v_head_dim = v_dim
    core.mla_kv_spec = (SimpleNamespace(cache_type=KVCacheType.UNIFIED),)
    c0 = PrefillPP4Cycle0MLAAttention.bind(core, slot_layer_idx=1)

    got_k_pe: list[torch.Tensor] = []
    got_q_pe: list[torch.Tensor] = []
    std_called: list[bool] = []

    def _prepare_chunk0(_cache, _kv_c, k_pe, *_a, **_kw):
        got_k_pe.append(k_pe.clone())
        return (
            torch.zeros(8, 2, 2),
            torch.zeros(8, 1, 2),
            torch.zeros(T, dtype=torch.int32),
            torch.zeros(T, 4, dtype=torch.int32),
        )

    def _attend_from_chunk0(*_a, **_kw):
        return torch.zeros(T, H * v_dim, dtype=torch.bfloat16)

    def _std_forward(*_a, **_kw):
        std_called.append(True)
        return torch.zeros(T, H * v_dim, dtype=torch.bfloat16)

    c0.prepare_chunk0 = _prepare_chunk0  # type: ignore[method-assign]
    c0.attend_from_chunk0 = _attend_from_chunk0  # type: ignore[method-assign]
    c0.forward = _std_forward  # type: ignore[method-assign]

    monkeypatch.setattr(
        mla_mod,
        "get_attention_context",
        lambda _n: (SimpleNamespace(), None, (torch.zeros(2, 4),), None),
    )

    def _capture_barrier(qn, qp, cn, cr):
        got_q_pe.append(qp.clone())
        return qn, qp, cn, cr

    monkeypatch.setattr(mla_mod, "_C0_BARRIER_OP", _capture_barrier)

    wrapper = SimpleNamespace(
        mla_attn=c0,
        is_sparse=True,
        indexer=None,
        indexer_rope_emb=None,
        skip_topk=True,
        topk_indices_buffer=torch.zeros(T, 4, dtype=torch.int32),
        num_heads=H,
        dcp_group_size=1,
        qk_head_dim=qk_nope_dim + rope_dim,
        qk_nope_head_dim=qk_nope_dim,
        qk_rope_head_dim=rope_dim,
        v_head_dim=v_dim,
        rotary_emb=rotary,
        g_proj=None,
        _project_qkv_a=lambda _x: (
            torch.zeros(T, 8, dtype=torch.bfloat16),
            raw_kv,
            None,
        ),
        _split_kv_lora=lambda kv: (kv[:, :lkv_dim], kv[:, lkv_dim:]),
        q_a_layernorm=lambda q_c: q_c,
        q_b_proj=lambda _q_c: (raw_q, None),
        o_proj=lambda out: (out, None),
    )
    slot = GkvSlotHandle(
        nope_chunks=(torch.zeros(8, 2, 2),),
        rope_chunks=(torch.zeros(8, 1, 2),),
        kv_lens=torch.zeros(2, T, dtype=torch.int32),
        chunk_cap=8,
    )

    # 1. Early Chunk-0 split-RoPE path matches rotary_emb(positions, q_pe, k_pe).
    mla_mod.forward_pp4_mla_wrapper(
        wrapper, positions, torch.zeros(T, 16, dtype=torch.bfloat16), gkv_slot=slot
    )
    assert not std_called
    exp_q_pe_in = raw_q.view(T, H, qk_nope_dim + rope_dim).split(
        [qk_nope_dim, rope_dim], dim=-1
    )[1]
    exp_k_pe_in = raw_kv[:, lkv_dim:].unsqueeze(1)
    exp_q_pe, exp_k_pe = rotary(positions, exp_q_pe_in, exp_k_pe_in)
    assert torch.equal(got_k_pe[0], exp_k_pe.to(torch.bfloat16))
    assert torch.equal(got_q_pe[0], exp_q_pe.to(torch.bfloat16))

    # 2. Unsupported 2-D positions cause extract_rotary_cos_sin -> None fallback.
    mla_mod.forward_pp4_mla_wrapper(
        wrapper,
        positions.unsqueeze(0),
        torch.zeros(T, 16, dtype=torch.bfloat16),
        gkv_slot=slot,
    )
    assert std_called == [True]


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens,cu_q,dist,num_chunks,chunk_cap,layer_idx",
    [
        (1024, [0, 1024], [0, 1, 1], 8, 128, 2),
        (1024, [0, 300, 750, 1024], [0, 3, 3], 8, 128, 1),
        (1024, [0, 500], [0, 1, 1], 8, 128, 1),
        (64, [0, 40, 64], [0, 2, 2], 1, 64, 1),
    ],
)
def test_prepare_chunk0_and_attend_bit_exact_tpu(
    num_tokens: int,
    cu_q: list[int],
    dist: list[int],
    num_chunks: int,
    chunk_cap: int,
    layer_idx: int,
) -> None:
    """Split prepare_chunk0_gathered_kv + sparse_ragged_paged_attention_from_chunk0
    matches monolithic sparse_ragged_paged_attention bit-for-bit across full,
    packed multi-request, padded live-gather, and single-chunk batches with
    non-zero slot offsets."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.kernels.mla.kv_cache_utils import (
        KVCacheLayout,
        KVCacheType,
        SparseMLAKVCacheSpec,
    )
    from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla_kernel

    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU")

    rng = np.random.default_rng(31 + layer_idx)
    num_pages, page_size, topk = 60, 256, 2048
    spec = SparseMLAKVCacheSpec(
        cache_type=KVCacheType.UNIFIED,
        layout=KVCacheLayout.SPARSECORE,
        num_pages=num_pages,
        page_size=page_size,
        head_dim=576,
        kv_packing=4,
        rope_dim=64,
    )
    # Keep FP8 bytes strictly finite (< 0x60).
    kv_bytes = rng.integers(0, 0x60, size=(*spec.shape, 4), dtype=np.uint8)
    kv_cache = jnp.asarray(kv_bytes.view(np.uint32).reshape(spec.shape))
    q_nope = jnp.asarray(
        rng.standard_normal((num_tokens, 64, 512)).astype(np.float32) * 0.1,
        jnp.bfloat16,
    )
    q_pe = jnp.asarray(
        rng.standard_normal((num_tokens, 64, 64)).astype(np.float32) * 0.1,
        jnp.bfloat16,
    )
    num_seqs = len(cu_q) - 1
    max_seq_tokens = (num_pages // num_seqs) * page_size
    topk_np = rng.integers(
        0, max_seq_tokens - 1, size=(num_tokens, topk), dtype=np.int32
    )
    # Exercise valid-length masking with -1 tail entries.
    topk_np[:, 1500:] = -1
    topk_idx = jnp.asarray(topk_np)
    page_indices = jnp.arange(num_pages, dtype=jnp.int32)
    cu_q_lens = jnp.asarray(cu_q, dtype=jnp.int32)
    r_dist = jnp.asarray(dist, dtype=jnp.int32)
    num_layers = 4
    slot_rows = num_layers * chunk_cap
    nope_bufs = tuple(
        jnp.zeros((slot_rows, topk, 128), jnp.uint32) for _ in range(num_chunks)
    )
    rope_bufs = tuple(
        jnp.zeros((slot_rows, topk // 4, 128), jnp.uint32) for _ in range(num_chunks)
    )
    kv_off = jnp.int32(layer_idx * chunk_cap)
    chunk_sz = 128 if num_chunks > 1 else num_tokens

    ref_out, ref_n, ref_r = sparse_mla_kernel.sparse_ragged_paged_attention(
        q_nope,
        kv_cache,
        None,
        topk_idx,
        page_indices,
        cu_q_lens,
        r_dist,
        sm_scale=0.0625,
        k_scale=1.0,
        return_lse=False,
        cache_layout=sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT,
        return_gathered_kv=True,
        out_nope_bufs=nope_bufs,
        out_rope_bufs=rope_bufs,
        kv_token_offset=kv_off,
        gather_and_attention_chunk_size=chunk_sz,
        attention_kernel_batch_size=8,
        sparsecore_gather_ring_slots=4,
        q_pe=q_pe,
    )

    c0_n, c0_r, kv_lens, phys_idx = sparse_mla_kernel.prepare_chunk0_gathered_kv(
        kv_cache,
        topk_idx,
        page_indices,
        cu_q_lens,
        r_dist,
        out_nope_buf=nope_bufs[0],
        out_rope_buf=rope_bufs[0],
        kv_token_offset=kv_off,
        gather_and_attention_chunk_size=chunk_sz,
        attention_kernel_batch_size=8,
        cache_layout=sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT,
        sparsecore_gather_ring_slots=4,
    )
    split_out, split_n, split_r = (
        sparse_mla_kernel.sparse_ragged_paged_attention_from_chunk0(
            q_nope,
            kv_cache,
            kv_lens,
            phys_idx,
            cu_q_lens,
            r_dist,
            out_nope_bufs=(c0_n, *nope_bufs[1:]),
            out_rope_bufs=(c0_r, *rope_bufs[1:]),
            kv_token_offset=kv_off,
            sm_scale=0.0625,
            k_scale=1.0,
            gather_and_attention_chunk_size=chunk_sz,
            attention_kernel_batch_size=8,
            cache_layout=sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT,
            sparsecore_gather_ring_slots=4,
            q_pe=q_pe,
        )
    )
    np.testing.assert_array_equal(np.asarray(split_out), np.asarray(ref_out))
    for i in range(num_chunks):
        np.testing.assert_array_equal(np.asarray(split_n[i]), np.asarray(ref_n[i]))
        np.testing.assert_array_equal(np.asarray(split_r[i]), np.asarray(ref_r[i]))
