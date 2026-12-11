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
"""Unit and TPU tests for DeepSeek-V4.1 CED replay and MoE modules."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

from vllm_torchtpu.layers.core.attention_metadata import HostScheduleSnapshot
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    DecoderReplayPlan,
    DeepseekV41MoE,
    build_decoder_inverse_rows,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    ced as ced_mod,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    moe as moe_mod,
)


def test_should_validate_prefix_replay_flags_and_decoder_replay_metadata() -> None:
    def _cfg(
        *,
        prefix_caching: bool = True,
        bounded_replay: bool = True,
        pcp_size: int = 1,
    ) -> Any:
        return SimpleNamespace(
            cache_config=SimpleNamespace(
                enable_prefix_caching=prefix_caching,
                swa_bounded_replay=bounded_replay,
            ),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size),
        )

    assert ced_mod.prefix_replay_enabled(_cfg()) is True
    assert ced_mod.prefix_replay_enabled(_cfg(), ced_enabled=False) is False
    assert ced_mod.prefix_replay_enabled(_cfg(prefix_caching=False)) is False
    assert ced_mod.prefix_replay_enabled(_cfg(bounded_replay=False)) is False
    assert ced_mod.prefix_replay_enabled(_cfg(pcp_size=2)) is False

    assert (
        ced_mod.plan_decoder_replay(
            SimpleNamespace(host_schedule=None),
            4,
            8,
            (4, 8),
        )
        is None
    )
    bad_meta = SimpleNamespace(
        host_schedule=HostScheduleSnapshot(
            query_start_loc=(0, 10),
            seq_lens=(4,),
            prompt_lens=(4,),
            replay_starts=cast(Any, None),
        )
    )
    with pytest.raises(ValueError, match="Invalid decoder replay scheduling"):
        ced_mod.plan_decoder_replay(bad_meta, 4, 8, (4, 8))
    bad_q = SimpleNamespace(
        host_schedule=HostScheduleSnapshot(
            query_start_loc=(0, 5),
            seq_lens=(3,),
            prompt_lens=(3,),
            replay_starts=(0,),
        )
    )
    with pytest.raises(ValueError, match="Invalid scheduled query"):
        ced_mod.plan_decoder_replay(bad_q, 4, 8, (4, 8))


def test_should_sync_dp_replay_plans_and_scatter_any_rank_without_conflicts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meta = SimpleNamespace(
        host_schedule=HostScheduleSnapshot(
            query_start_loc=cast(Any, torch.tensor([0, 6, 7], dtype=torch.int32)),
            seq_lens=cast(Any, torch.tensor([6, 10], dtype=torch.int32)),
            prompt_lens=cast(Any, torch.tensor([6, 9], dtype=torch.int32)),
            replay_starts=cast(Any, None),
        ),
        seq_lens=torch.tensor([6, 10], dtype=torch.int32),
    )
    plan = ced_mod.plan_decoder_replay(
        meta, window=4, num_tokens=8, compile_sizes=[4, 8]
    )
    assert plan is not None and plan.indices == (2, 3, 4, 5, 6)
    assert plan.padded_num_tokens == 8 and not plan.is_identity

    meta_hit = SimpleNamespace(
        host_schedule=HostScheduleSnapshot(
            query_start_loc=(0, 6),
            seq_lens=(6,),
            prompt_lens=(6,),
            replay_starts=(4,),
        ),
        seq_lens=torch.tensor([6], dtype=torch.int32),
    )
    plan_hit = ced_mod.plan_decoder_replay(
        meta_hit, window=4, num_tokens=8, compile_sizes=[2, 4, 8]
    )
    assert plan_hit is not None
    assert plan_hit.ced_replay_starts == (4,)
    assert plan_hit.indices == (4, 5)
    assert plan_hit.padded_num_tokens == 2

    meta_skip = SimpleNamespace(
        host_schedule=HostScheduleSnapshot(
            query_start_loc=(0, 4),
            seq_lens=(4,),
            prompt_lens=(20,),
            replay_starts=(0,),
        )
    )
    plan_skip = ced_mod.plan_decoder_replay(
        meta_skip, window=4, num_tokens=8, compile_sizes=[4, 8]
    )
    assert plan_skip is not None
    assert plan_skip.indices == () and plan_skip.padded_num_tokens == 0

    meta_id = SimpleNamespace(
        host_schedule=HostScheduleSnapshot(
            query_start_loc=(0, 4),
            seq_lens=(4,),
            prompt_lens=(4,),
            replay_starts=(0,),
        )
    )
    plan_id = ced_mod.plan_decoder_replay(meta_id, 4, 4, [4])
    assert plan_id is not None and plan_id.is_identity

    assert ced_mod.sync_decoder_replay_plan(plan, meta, 8, None) is plan

    reduce_calls: list[Any] = []
    peer_state = [1, 8]

    def _peer_all_reduce(buf: torch.Tensor, op: Any = None, group: Any = None) -> None:
        del group
        reduce_calls.append(op)
        peer = torch.tensor(peer_state, dtype=buf.dtype)
        if op == ced_mod.dist.ReduceOp.MAX:
            torch.maximum(buf, peer, out=buf)
        elif op == ced_mod.dist.ReduceOp.MIN:
            torch.minimum(buf, peer, out=buf)
        else:
            raise AssertionError(f"Unexpected ReduceOp: {op}")

    monkeypatch.setattr(ced_mod.dist, "all_reduce", _peer_all_reduce)
    s_fast_active = ced_mod.sync_decoder_replay_plan(
        plan, meta, 4, object(), window=4, prefix_replay=False, compile_sizes=(4, 8)
    )
    s_fast_idle = ced_mod.sync_decoder_replay_plan(
        None, meta, 4, object(), window=4, prefix_replay=False, compile_sizes=(4, 8)
    )
    assert reduce_calls == []
    assert s_fast_active is not None and s_fast_active.padded_num_tokens == 4
    assert s_fast_idle is not None and s_fast_idle.padded_num_tokens == 4

    peer_state = [1, 8]
    s_upgraded = ced_mod.sync_decoder_replay_plan(
        plan_hit, meta_hit, 8, object(), prefix_replay=True
    )
    assert s_upgraded is not None and s_upgraded.padded_num_tokens == 8
    s_none = ced_mod.sync_decoder_replay_plan(
        None, meta, 8, object(), prefix_replay=True
    )
    assert isinstance(s_none, DecoderReplayPlan) and s_none.padded_num_tokens == 8

    peer_state = [1, 4]
    assert (
        ced_mod.sync_decoder_replay_plan(plan, meta, 8, object(), prefix_replay=True)
        is plan
    )

    peer_state = [0, 0]
    assert (
        ced_mod.sync_decoder_replay_plan(None, meta, 8, object(), prefix_replay=True)
        is None
    )

    inv = build_decoder_inverse_rows((1, 3), padded=4, total=5, device="cpu")
    assert inv.tolist() == [4, 0, 4, 1, 4]

    narrow_1d = torch.arange(4, dtype=torch.float32) + 1.0
    scattered_1d = ced_mod.scatter_decoder_outputs(narrow_1d, inv)
    assert torch.equal(scattered_1d, torch.tensor([0.0, 1.0, 0.0, 2.0, 0.0]))

    narrow_2d = torch.arange(4 * 2, dtype=torch.float32).reshape(4, 2) + 1.0
    scattered_2d = ced_mod.scatter_decoder_outputs(narrow_2d, inv)
    assert scattered_2d.shape == (5, 2)
    assert torch.equal(scattered_2d[0], torch.zeros(2))
    assert torch.equal(scattered_2d[1], narrow_2d[0])
    assert torch.equal(scattered_2d[3], narrow_2d[1])

    narrow_3d = torch.arange(4 * 3 * 2, dtype=torch.float32).reshape(4, 3, 2) + 1.0
    scattered_3d = ced_mod.scatter_decoder_outputs(narrow_3d, inv)
    assert scattered_3d.shape == (5, 3, 2)
    assert torch.equal(scattered_3d[0], torch.zeros((3, 2)))
    assert torch.equal(scattered_3d[1], narrow_3d[0])
    assert torch.equal(scattered_3d[2], torch.zeros((3, 2)))
    assert torch.equal(scattered_3d[3], narrow_3d[1])
    assert torch.equal(scattered_3d[4], torch.zeros((3, 2)))

    inv_3d_id = build_decoder_inverse_rows((0, 1), padded=2, total=2, device="cpu")
    narrow_3d_id = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4) + 1.0
    scattered_3d_id = ced_mod.scatter_decoder_outputs(narrow_3d_id, inv_3d_id)
    assert scattered_3d_id.shape == (2, 3, 4)
    assert torch.equal(scattered_3d_id, narrow_3d_id)

    with pytest.raises(ValueError, match="at least a 1D tensor"):
        ced_mod.scatter_decoder_outputs(torch.tensor(1.0), inv)


def test_should_build_self_contained_v41_moe_and_slice_ep_gate_inputs(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")

    def _make_stub_cfg(eplb: bool = False, backend: str = "auto") -> Any:
        return SimpleNamespace(
            parallel_config=SimpleNamespace(enable_eplb=eplb),
            kernel_config=SimpleNamespace(moe_backend=backend),
            model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        )

    with pytest.raises(NotImplementedError, match="EPLB"):
        DeepseekV41MoE(_make_stub_cfg(eplb=True))
    with pytest.raises(NotImplementedError, match="native V4 MoE"):
        DeepseekV41MoE(_make_stub_cfg(backend="deep_gemm_mega_moe"))

    def _make_real_vcfg(text_overrides: dict[str, Any]) -> VllmConfig:
        base = {
            "hidden_size": 16,
            "num_hidden_layers": 40,
            "n_routed_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 8,
            "n_shared_experts": None,
            "swiglu_limit": None,
            "norm_topk_prob": True,
            "hidden_act": "silu",
            "vocab_size": 32,
        }
        base.update(text_overrides)
        hf_cfg = DeepseekV41Config(text_config=base)
        vcfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
        vcfg.model_config = SimpleNamespace(
            hf_config=hf_cfg,
            dtype=torch.bfloat16,
            max_model_len=64,
        )
        vcfg.quant_config = None
        return vcfg

    # Non-silu shared MLP activation fails fast.
    bad_act_vcfg = _make_real_vcfg({"n_shared_experts": 1, "hidden_act": "gelu"})
    with (
        set_current_vllm_config(bad_act_vcfg),
        pytest.raises(ValueError, match="Unsupported activation"),
    ):
        DeepseekV41MoE(bad_act_vcfg, prefix="layers.0.ffn")

    # Routed experts not divisible by TP size fails fast.
    bad_tp_vcfg = _make_real_vcfg({"n_routed_experts": 3})
    with (
        monkeypatch.context() as mp,
        set_current_vllm_config(bad_tp_vcfg),
        pytest.raises(ValueError, match="divisible by tp_size"),
    ):
        mp.setattr(moe_mod, "get_tensor_model_parallel_world_size", lambda: 2)
        DeepseekV41MoE(bad_tp_vcfg, prefix="layers.0.ffn")

    # Shared experts with clamp + noaux_tc correction bias + draft layer override.
    shared_clamped_vcfg = _make_real_vcfg(
        {
            "n_shared_experts": 1,
            "swiglu_limit": 7.0,
            "topk_method": "noaux_tc",
            "dspark_n_routed_experts": 4,
            "dspark_num_experts_per_tok": 2,
        }
    )
    with set_current_vllm_config(shared_clamped_vcfg):
        m_draft = DeepseekV41MoE(
            shared_clamped_vcfg, prefix="layers.40.ffn", reduce_results=False
        )
    assert m_draft.use_native_mega_moe is False
    assert m_draft.n_redundant_experts == 0
    assert m_draft.reduce_results is False
    assert m_draft.experts.moe_config.skip_final_all_reduce is True
    assert m_draft.n_routed_experts == 4
    assert m_draft.gate.e_score_correction_bias is not None
    assert m_draft.shared_experts is not None
    shared_out = m_draft.shared_experts(torch.ones((2, 16), dtype=torch.float32))
    assert shared_out.shape == (2, 16)

    # Shared experts without clamp (SiluAndMul) on backbone layer.
    shared_plain_vcfg = _make_real_vcfg({"n_shared_experts": 1, "swiglu_limit": None})
    with set_current_vllm_config(shared_plain_vcfg):
        m_shared = DeepseekV41MoE(shared_plain_vcfg, prefix="layers.2.ffn")
    assert m_shared.shared_experts is not None
    assert m_shared.gate.e_score_correction_bias is None
    assert m_shared.shared_experts(torch.ones((2, 16), dtype=torch.float32)).shape == (
        2,
        16,
    )

    # No shared experts + EP / DP gate slicing.
    real_vcfg = _make_real_vcfg({})
    with set_current_vllm_config(real_vcfg):
        m = DeepseekV41MoE(real_vcfg, prefix="layers.0.ffn")

    assert m.use_native_mega_moe is False
    assert m.n_redundant_experts == 0
    assert m.shared_experts is None
    assert m.experts.gate is None

    seen_gate_inputs: list[torch.Tensor] = []

    class _SpyGate(torch.nn.Module):
        def forward(self, gate_in: torch.Tensor) -> tuple[torch.Tensor, None]:
            seen_gate_inputs.append(gate_in.clone())
            return gate_in[:, :2], None

    class _StubExperts(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe_config = SimpleNamespace(
                dp_size=1, pcp_size=1, moe_parallel_config=SimpleNamespace(use_ep=True)
            )
            self.routed_experts = SimpleNamespace(
                quant_method=SimpleNamespace(
                    is_monolithic=True, supports_internal_mk=False
                ),
                custom_routing_function=None,
            )

        def forward(
            self,
            *,
            hidden_states: torch.Tensor,
            router_logits: torch.Tensor,
            input_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del router_logits, input_ids
            return torch.ones_like(hidden_states)

    fake_experts = _StubExperts()
    m.gate = _SpyGate()
    m.experts = fake_experts

    monkeypatch.setattr(
        moe_mod, "get_ep_group", lambda: SimpleNamespace(world_size=2, rank_in_group=1)
    )
    x = torch.arange(64, dtype=torch.bfloat16).reshape(4, 16)
    out = m(x)
    assert out.shape == (4, 16)
    assert torch.equal(seen_gate_inputs[-1], x[2:4])

    with pytest.raises(ValueError, match="divisible by group size"):
        m(x[:3])

    fake_experts.moe_config.dp_size = 2
    monkeypatch.setattr(
        moe_mod, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    )
    out_dp = m(x)
    assert out_dp.shape == (4, 16)
    assert torch.equal(seen_gate_inputs[-1], x)


@pytest.mark.tpu_test
def test_tpu_should_scatter_decoder_outputs_on_tpu() -> None:
    import torch_tpu  # noqa: F401

    dev = torch.device("tpu:0")
    inv = build_decoder_inverse_rows((1, 3), padded=4, total=5, device=dev)
    narrow = (
        torch.arange(4 * 2, dtype=torch.float32, device=dev).reshape(4, 2).bfloat16()
    )
    out = ced_mod.scatter_decoder_outputs(narrow, inv).cpu()
    assert out.shape == (5, 2)
    assert torch.allclose(out[1], narrow[0].cpu())
    assert torch.allclose(out[3], narrow[1].cpu())
    assert torch.all(out[0] == 0)

    def _compile_scatter(x: torch.Tensor) -> torch.Tensor:
        return ced_mod.scatter_decoder_outputs(x, inv)

    compiled_scatter = torch.compile(_compile_scatter, backend="tpu", fullgraph=True)
    assert torch.allclose(compiled_scatter(narrow).cpu(), out)
