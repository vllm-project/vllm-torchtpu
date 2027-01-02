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
from typing import Any

import pytest
import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.fused_moe import RoutedScaleMode
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

from vllm_torchtpu.layers.core.attention_metadata import HostScheduleSnapshot
from vllm_torchtpu.models.deepseek_v41 import ced as ced_mod
from vllm_torchtpu.models.deepseek_v41.ced import (
    DecoderReplayPlan,
    build_decoder_inverse_rows,
)
from vllm_torchtpu.models.deepseek_v41.moe import DeepseekV41MoE


def test_should_validate_prefix_replay_flags_and_decoder_replay_metadata() -> None:
    def _cfg(
        *,
        prefix_caching: bool = True,
        bounded_replay: bool = True,
        pcp_size: int = 1,
    ) -> VllmConfig:
        cfg = VllmConfig(
            cache_config=CacheConfig(
                enable_prefix_caching=prefix_caching,
                swa_bounded_replay=bounded_replay,
            ),
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
        )
        # Assign real ParallelConfig after VllmConfig validation so pcp_size > 1
        # does not probe physical TPU devices on CPU-only test runners.
        cfg.parallel_config = ParallelConfig(prefill_context_parallel_size=pcp_size)
        return cfg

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


@pytest.mark.parametrize(
    ("window", "num_tokens", "schedule", "match"),
    [
        (
            0,
            8,
            HostScheduleSnapshot(
                query_start_loc=(0, 4),
                seq_lens=(4,),
                prompt_lens=(4,),
                replay_starts=(0,),
            ),
            "Invalid decoder replay scheduling",
        ),
        (
            4,
            8,
            HostScheduleSnapshot(
                query_start_loc=(1, 4),
                seq_lens=(4,),
                prompt_lens=(4,),
                replay_starts=(0,),
            ),
            "Invalid decoder replay scheduling",
        ),
        (
            4,
            8,
            HostScheduleSnapshot(
                query_start_loc=(0, 4, 6),
                seq_lens=(4,),
                prompt_lens=(4,),
                replay_starts=(0,),
            ),
            "Invalid decoder replay scheduling",
        ),
        (
            4,
            8,
            HostScheduleSnapshot(
                query_start_loc=(0, 4),
                seq_lens=(4,),
                prompt_lens=(4, 4),
                replay_starts=(0,),
            ),
            "Invalid decoder replay scheduling",
        ),
        (
            4,
            8,
            HostScheduleSnapshot(
                query_start_loc=(0, 4),
                seq_lens=(4,),
                prompt_lens=(4,),
                replay_starts=(0, 0),
            ),
            "Invalid decoder replay scheduling",
        ),
        (
            4,
            8,
            HostScheduleSnapshot(
                query_start_loc=(0, 10),
                seq_lens=(4,),
                prompt_lens=(4,),
                replay_starts=(0,),
            ),
            "Invalid decoder replay scheduling",
        ),
        (
            4,
            8,
            HostScheduleSnapshot(
                query_start_loc=(0, 3, 2),
                seq_lens=(3, 2),
                prompt_lens=(3, 2),
                replay_starts=(0, 0),
            ),
            "Invalid scheduled query",
        ),
        (
            4,
            8,
            HostScheduleSnapshot(
                query_start_loc=(0, 5),
                seq_lens=(3,),
                prompt_lens=(3,),
                replay_starts=(0,),
            ),
            "Invalid scheduled query",
        ),
        (
            4,
            8,
            HostScheduleSnapshot(
                query_start_loc=(0, 4),
                seq_lens=(4,),
                prompt_lens=(-1,),
                replay_starts=(0,),
            ),
            "Invalid scheduled query",
        ),
    ],
)
def test_should_reject_invalid_decoder_replay_schedules(
    window: int,
    num_tokens: int,
    schedule: HostScheduleSnapshot,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        ced_mod.plan_decoder_replay(
            SimpleNamespace(host_schedule=schedule), window, num_tokens, (4, 8)
        )


def test_should_sync_dp_replay_plans_and_scatter_any_rank_without_conflicts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meta = SimpleNamespace(
        host_schedule=HostScheduleSnapshot(
            query_start_loc=(0, 6, 7),
            seq_lens=(6, 10),
            prompt_lens=(6, 9),
            replay_starts=(0, 0),
        ),
        seq_lens=torch.tensor([6, 10], dtype=torch.int32),
    )
    plan = ced_mod.plan_decoder_replay(
        meta, window=4, num_tokens=8, compile_sizes=[4, 8]
    )
    assert plan is not None
    assert plan.indices == (2, 3, 4, 5, 6)
    assert plan.query_start_loc == (0, 4, 5)
    assert plan.ced_replay_starts == (2, 5)
    assert plan.padded_num_tokens == 8 and not plan.is_identity

    # Padded inactive request slots (trailing zeros) + straddling second prefill
    # chunk (`chunk_start_pos=6 > 0` straddling `ced_replay_start=8`).
    meta_straddle_padded = SimpleNamespace(
        host_schedule=HostScheduleSnapshot(
            query_start_loc=(0, 6, 6, 6),
            seq_lens=(12, 0, 0),
            prompt_lens=(12, 0, 0),
            replay_starts=(0, 0, 0),
        ),
        seq_lens=torch.tensor([12, 0, 0], dtype=torch.int32),
    )
    plan_straddle = ced_mod.plan_decoder_replay(
        meta_straddle_padded, window=4, num_tokens=8, compile_sizes=[4, 8]
    )
    assert plan_straddle is not None
    assert plan_straddle.indices == (2, 3, 4, 5)
    assert plan_straddle.query_start_loc == (0, 4, 4, 4)
    assert plan_straddle.ced_replay_starts == (8, 0, 0)
    assert plan_straddle.padded_num_tokens == 4 and not plan_straddle.is_identity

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
    assert plan_hit.query_start_loc == (0, 2)
    assert plan_hit.indices == (4, 5)
    assert plan_hit.padded_num_tokens == 2 and not plan_hit.is_identity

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
    assert plan_skip.indices == ()
    assert plan_skip.query_start_loc == (0, 0)
    assert plan_skip.ced_replay_starts == (16,)
    assert plan_skip.padded_num_tokens == 0 and not plan_skip.is_identity

    meta_id = SimpleNamespace(
        host_schedule=HostScheduleSnapshot(
            query_start_loc=(0, 4),
            seq_lens=(4,),
            prompt_lens=(4,),
            replay_starts=(0,),
        )
    )
    plan_id = ced_mod.plan_decoder_replay(meta_id, 4, 4, [4])
    assert plan_id is not None
    assert plan_id.indices == (0, 1, 2, 3)
    assert plan_id.query_start_loc == (0, 4)
    assert plan_id.ced_replay_starts == (0,)
    assert plan_id.padded_num_tokens == 4 and plan_id.is_identity

    # All tokens kept, narrowed to smaller bucket (4 < 8) -> is_identity=False
    # until DP sync upgrades target_tokens back to num_tokens (8).
    plan_narrow_all = ced_mod.plan_decoder_replay(meta_id, 4, 8, [4, 8])
    assert plan_narrow_all is not None
    assert plan_narrow_all.indices == (0, 1, 2, 3)
    assert plan_narrow_all.query_start_loc == (0, 4)
    assert plan_narrow_all.ced_replay_starts == (0,)
    assert plan_narrow_all.padded_num_tokens == 4 and not plan_narrow_all.is_identity

    assert ced_mod.sync_decoder_replay_plan(plan, meta, 8, None) is plan

    reduce_calls: list[Any] = []
    peer_state = [1, 8]

    def _peer_all_reduce(buf: torch.Tensor, op: Any = None, group: Any = None) -> None:
        del group
        reduce_calls.append(op)
        assert op == ced_mod.dist.ReduceOp.MAX, f"Unexpected ReduceOp: {op}"
        peer = torch.tensor(peer_state, dtype=buf.dtype)
        torch.maximum(buf, peer, out=buf)

    monkeypatch.setattr(ced_mod.dist, "all_reduce", _peer_all_reduce)

    peer_state = [1, 8]
    s_upgraded = ced_mod.sync_decoder_replay_plan(plan_hit, meta_hit, 8, object())
    assert s_upgraded == DecoderReplayPlan(
        indices=(4, 5),
        query_start_loc=(0, 2),
        ced_replay_starts=(4,),
        padded_num_tokens=8,
        is_identity=False,
    )
    s_id_upgraded = ced_mod.sync_decoder_replay_plan(
        plan_narrow_all, meta_id, 8, object()
    )
    assert s_id_upgraded == DecoderReplayPlan(
        indices=(0, 1, 2, 3),
        query_start_loc=(0, 4),
        ced_replay_starts=(0,),
        padded_num_tokens=8,
        is_identity=True,
    )
    # Upgrading an all-kept narrowed plan to an intermediate peer bucket
    # (4 -> 8 < num_tokens=16) must keep is_identity=False.
    s_mid_upgraded = ced_mod.sync_decoder_replay_plan(
        plan_narrow_all, meta_id, 16, object()
    )
    assert s_mid_upgraded == DecoderReplayPlan(
        indices=(0, 1, 2, 3),
        query_start_loc=(0, 4),
        ced_replay_starts=(0,),
        padded_num_tokens=8,
        is_identity=False,
    )
    s_none = ced_mod.sync_decoder_replay_plan(None, meta, 8, object())
    assert s_none == DecoderReplayPlan(
        indices=(),
        query_start_loc=(0, 0, 0),
        ced_replay_starts=(0, 0),
        padded_num_tokens=8,
        is_identity=False,
    )
    s_none_idle = ced_mod.sync_decoder_replay_plan(None, None, 8, object())
    assert s_none_idle == DecoderReplayPlan(
        indices=(),
        query_start_loc=(0,),
        ced_replay_starts=(),
        padded_num_tokens=8,
        is_identity=False,
    )

    peer_state = [1, 4]
    assert ced_mod.sync_decoder_replay_plan(plan, meta, 8, object()) is plan

    peer_state = [0, 0]
    assert ced_mod.sync_decoder_replay_plan(None, meta, 8, object()) is None
    assert reduce_calls == [ced_mod.dist.ReduceOp.MAX] * 7

    for bad_indices, bad_padded, bad_total in (
        ((0, 1, 2), 2, 4),
        ((), -1, 4),
        ((), 2, -1),
    ):
        with pytest.raises(ValueError, match="Invalid decoder inverse row"):
            build_decoder_inverse_rows(
                bad_indices, padded=bad_padded, total=bad_total, device="cpu"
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


def test_should_build_self_contained_v41_moe_and_delegate_gate_to_runner(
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

    # Invalid expert counts and negative n_shared_experts fail fast.
    for bad_overrides, match in (
        ({"n_routed_experts": 2, "num_experts_per_tok": 0}, "n_activated_experts"),
        ({"n_routed_experts": 2, "num_experts_per_tok": 3}, "n_activated_experts"),
        ({"n_shared_experts": -1}, "n_shared_experts"),
    ):
        bad_vcfg = _make_real_vcfg(bad_overrides)
        with (
            set_current_vllm_config(bad_vcfg),
            pytest.raises(ValueError, match=match),
        ):
            DeepseekV41MoE(bad_vcfg, prefix="layers.0.ffn")

    # n_shared_experts=0 disables shared_experts without building a 0-width MLP.
    zero_shared_vcfg = _make_real_vcfg({"n_shared_experts": 0})
    with set_current_vllm_config(zero_shared_vcfg):
        m_zero_shared = DeepseekV41MoE(zero_shared_vcfg, prefix="layers.0.ffn")
    assert m_zero_shared.shared_experts is None

    # Shared experts with clamp + noaux_tc correction bias + non-default scaling
    # factor + draft layer override.
    shared_clamped_vcfg = _make_real_vcfg(
        {
            "n_shared_experts": 1,
            "swiglu_limit": 7.0,
            "topk_method": "noaux_tc",
            "routed_scaling_factor": 2.5,
            "scoring_func": "sqrtsoftplus",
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
    assert m_draft.experts.moe_config.experts_per_token == 2
    assert m_draft.gate.e_score_correction_bias is not None
    assert (
        m_draft.experts.routed_experts.e_score_correction_bias
        is m_draft.gate.e_score_correction_bias
    )
    assert m_draft.experts.routed_experts.scoring_func == "sqrtsoftplus"
    assert m_draft.experts.routed_scaling_factor == 2.5
    assert m_draft.experts.routed_scale_mode is RoutedScaleMode.OUTPUT
    assert m_draft.experts.routed_experts.routed_scaling_factor == 1.0
    assert m_draft.shared_experts is not None
    assert m_draft.shared_experts.down_proj.reduce_results is False
    assert isinstance(m_draft.shared_experts.act_fn, SiluAndMulWithClamp)
    # Verify SwiGLU clamping matches SiluAndMulWithClamp(7.0) within tolerance
    # (a wrong smaller limit like 1.0 would fail).
    clamp_in = torch.tensor([[100.0, 100.0]], dtype=torch.float32)
    clamped_act = m_draft.shared_experts.act_fn(clamp_in)
    with set_current_vllm_config(shared_clamped_vcfg):
        expected_clamped = SiluAndMulWithClamp(7.0)(clamp_in)
    assert torch.allclose(clamped_act, expected_clamped, atol=1e-5, rtol=1e-5)
    shared_out = m_draft.shared_experts(torch.ones((2, 16), dtype=torch.float32))
    assert shared_out.shape == (2, 16)

    # Shared experts without clamp (SiluAndMul) and alternate scoring_func.
    shared_plain_vcfg = _make_real_vcfg(
        {"n_shared_experts": 1, "swiglu_limit": None, "scoring_func": "sigmoid"}
    )
    with set_current_vllm_config(shared_plain_vcfg):
        m_shared = DeepseekV41MoE(shared_plain_vcfg, prefix="layers.2.ffn")
    assert m_shared.shared_experts is not None
    assert m_shared.shared_experts.down_proj.reduce_results is False
    assert m_shared.experts.moe_config.experts_per_token == 1
    assert m_shared.experts.routed_experts.scoring_func == "sigmoid"
    assert type(m_shared.shared_experts.act_fn) is SiluAndMul
    assert m_shared.gate.e_score_correction_bias is None
    assert m_shared.experts.routed_experts.e_score_correction_bias is None
    assert m_shared.shared_experts(torch.ones((2, 16), dtype=torch.float32)).shape == (
        2,
        16,
    )

    # No shared experts + direct delegation to MoERunner (which holds self.gate).
    real_vcfg = _make_real_vcfg({})
    with set_current_vllm_config(real_vcfg):
        m = DeepseekV41MoE(real_vcfg, prefix="layers.0.ffn")

    assert m.use_native_mega_moe is False
    assert m.n_redundant_experts == 0
    assert m.shared_experts is None
    assert m.experts.gate is m.gate

    seen_gate_calls = 0
    seen_expert_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []

    class _SpyGate(torch.nn.Module):
        def forward(self, gate_in: torch.Tensor) -> tuple[torch.Tensor, None]:
            nonlocal seen_gate_calls
            seen_gate_calls += 1
            return gate_in[:, :2], None

    class _StubExperts(torch.nn.Module):
        def forward(
            self,
            *,
            hidden_states: torch.Tensor,
            router_logits: torch.Tensor,
            input_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            seen_expert_calls.append((hidden_states, router_logits, input_ids))
            return torch.ones_like(hidden_states).reshape(-1)

    m.gate = _SpyGate()
    m.experts = _StubExperts()

    x = torch.arange(64, dtype=torch.bfloat16).reshape(4, 16)
    token_ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    out = m(x, input_ids=token_ids)
    assert out.shape == (4, 16)
    assert seen_gate_calls == 0
    assert len(seen_expert_calls) == 1
    hs_arg, rl_arg, ids_arg = seen_expert_calls[0]
    assert hs_arg is x
    assert rl_arg is x
    assert ids_arg is token_ids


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
    assert torch.all(out[2] == 0)
    assert torch.all(out[4] == 0)

    def _compile_scatter(x: torch.Tensor) -> torch.Tensor:
        return ced_mod.scatter_decoder_outputs(x, inv)

    compiled_scatter = torch.compile(_compile_scatter, backend="tpu", fullgraph=True)
    assert torch.allclose(compiled_scatter(narrow).cpu(), out)
