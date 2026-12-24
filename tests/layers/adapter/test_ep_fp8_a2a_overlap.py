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
"""Unit tests for FP8 EP packed dispatch, all-to-all combine, and overlap."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed import collectives
from vllm_torchtpu.distributed.collectives import (
    packed_fp8_all_gather_dispatch,
    quantized_all_to_all_combine,
)


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.double().reshape(-1)
    bf = b.double().reshape(-1)
    denom = af.norm() * bf.norm()
    if float(denom.item()) == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(af, bf).item() / denom.item())


class _MultiRankDispatchGroup:
    """Simulated multi-rank group that concatenates distinct per-rank payloads."""

    def __init__(self, world_size: int, peer_tensors: list[dict[int, torch.Tensor]]):
        self.world_size = world_size
        self._peer_tensors = peer_tensors
        self.calls: list[tuple[tuple[int, ...], torch.dtype, int]] = []

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        call_idx = len(self.calls)
        self.calls.append((tuple(tensor.shape), tensor.dtype, dim))
        # Repeat rank-0 tensor when no explicit peer overrides are supplied.
        if call_idx >= len(self._peer_tensors):
            return torch.cat([tensor] * self.world_size, dim=dim)
        peers = [self._peer_tensors[call_idx][r] for r in range(self.world_size)]
        return torch.cat(peers, dim=dim)


class _SimpleRepeatGroup:
    """Stand-in collective group recording call shapes, dtypes, and dims."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.calls: list[tuple[tuple[int, ...], torch.dtype, int]] = []
        self.device_group = None

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        self.calls.append((tuple(tensor.shape), tensor.dtype, dim))
        return torch.cat([tensor] * self.world_size, dim=dim)


@pytest.mark.parametrize(
    ("ep_size", "tokens", "hidden", "topk", "weights_dtype"),
    [
        (2, 1024, 6144, 8, torch.bfloat16),  # Prefill 4-chip EP2
        (4, 256, 6144, 8, torch.bfloat16),  # Prefill 8-chip EP4 (scaled T)
        (8, 48, 6144, 8, torch.bfloat16),  # Decode 4-chip EP8
        (32, 48, 6144, 8, torch.float32),  # Decode 16-chip EP32 w/ f32 weights
    ],
)
@pytest.mark.parametrize("packed", [True, False])
def test_packed_fp8_all_gather_dispatch_shapes_wire_and_parity(
    ep_size: int,
    tokens: int,
    hidden: int,
    topk: int,
    weights_dtype: torch.dtype,
    packed: bool,
) -> None:
    """Packed dispatch uses 1 collective (split uses 2) with strict FP8 parity."""
    torch.manual_seed(ep_size * 100 + tokens)
    hs = (torch.randn(tokens, hidden) * 1.5).to(torch.bfloat16)
    hs[0].zero_()
    topk_weights = torch.rand(tokens, topk, dtype=weights_dtype)
    topk_ids = torch.randint(0, 256, (tokens, topk), dtype=torch.int32)
    group = _SimpleRepeatGroup(world_size=ep_size)

    ag_hs, ag_w, ag_ids = packed_fp8_all_gather_dispatch(
        hs, topk_weights, topk_ids, group, packed=packed
    )

    if packed:
        assert len(group.calls) == 1
        shape, dtype, dim = group.calls[0]
        assert dtype == torch.int8
        assert dim == 0
        assert shape[0] == tokens
        assert shape[1] == hidden + 128
        assert shape[1] % 128 == 0
    else:
        assert len(group.calls) == 2
        assert group.calls[0] == ((tokens, hidden), torch.int8, 0)
        assert group.calls[1][1] == torch.int32
        assert group.calls[1][2] == 0

    assert ag_hs.shape == (ep_size * tokens, hidden)
    assert ag_hs.dtype == torch.bfloat16
    assert torch.isfinite(ag_hs).all()
    assert torch.equal(ag_hs[0], torch.zeros_like(ag_hs[0]))
    assert ag_w is not None and torch.equal(ag_w, topk_weights.repeat(ep_size, 1))
    assert ag_ids is not None and torch.equal(ag_ids, topk_ids.repeat(ep_size, 1))

    ref_hs = hs.repeat(ep_size, 1)
    cos = _cosine_similarity(ag_hs, ref_hs)
    rel_l2 = float((ag_hs.double() - ref_hs.double()).norm() / ref_hs.double().norm())
    # Per-row FP8 E4M3 (3 mantissa bits) has ~0.99945 cosine on iid Gaussian.
    assert cos >= 0.9993, f"cosine={cos}"
    assert rel_l2 < 0.04, f"rel_l2={rel_l2}"


@pytest.mark.parametrize(
    ("ep_size", "tokens", "hidden", "sparse_zero_frac"),
    [
        (2, 1024, 6144, 0.0),  # Prefill EP2
        (4, 256, 6144, 0.25),  # Prefill EP4
        (8, 48, 6144, 0.5),  # Decode EP8 (sparse local hits)
        (32, 48, 6144, 0.75),  # Decode EP32 (<=8/32 ranks active per token)
    ],
)
@pytest.mark.parametrize("packed", [True, False])
def test_quantized_all_to_all_combine_matches_reduce_scatter(
    ep_size: int,
    tokens: int,
    hidden: int,
    sparse_zero_frac: float,
    packed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-rank FP8 all-to-all combine matches BF16 reduce-scatter semantics."""
    torch.manual_seed(ep_size * 17 + tokens)
    # Build distinct rank partial outputs: rank r produces [EP, T, H].
    rank_partials = []
    for r in range(ep_size):
        p = (torch.randn(ep_size, tokens, hidden) * (0.5 + 0.1 * (r % 4))).to(
            torch.bfloat16
        )
        if sparse_zero_frac > 0.0:
            mask = torch.rand(ep_size, tokens, 1) >= sparse_zero_frac
            p = p * mask.to(p.dtype)
        # Keep token 0 exact zero on all ranks to verify zero-row stability.
        p[:, 0, :].zero_()
        rank_partials.append(p)

    # Exact BF16 reduce-scatter reference for every destination rank d:
    # sum_{r=0..EP-1} rank_partials[r][d].
    ref_per_rank = [
        torch.stack([rank_partials[r][d].float() for r in range(ep_size)], dim=0)
        .sum(dim=0)
        .to(torch.bfloat16)
        for d in range(ep_size)
    ]

    # Run all ranks through quantized_all_to_all_combine using an exact
    # cross-rank transpose mock for collectives.all_to_all.
    captured_sends: list[list[torch.Tensor]] = []
    a2a_dtypes: list[torch.dtype] = []

    def _run_all_ranks() -> list[torch.Tensor]:
        # First pass: collect sends from every rank by intercepting all_to_all.
        num_calls = 1 if packed else 2
        sends_by_call: list[list[torch.Tensor]] = [[] for _ in range(num_calls)]
        per_rank_call_idx = [0]

        def _capture_a2a(x: torch.Tensor, _group: object) -> torch.Tensor:
            idx = per_rank_call_idx[0]
            per_rank_call_idx[0] += 1
            sends_by_call[idx].append(x.clone())
            a2a_dtypes.append(x.dtype)
            return torch.zeros_like(x)

        group = SimpleNamespace(world_size=ep_size)
        monkeypatch.setattr(collectives, "all_to_all", _capture_a2a)
        for r in range(ep_size):
            per_rank_call_idx[0] = 0
            quantized_all_to_all_combine(
                rank_partials[r].reshape(ep_size * tokens, hidden),
                group,  # type: ignore[arg-type]
                packed=packed,
            )
        captured_sends.extend(sends_by_call)

        # Second pass: deliver real transposed peer blocks to each rank d.
        outputs: list[torch.Tensor] = []
        for d in range(ep_size):
            per_rank_call_idx[0] = 0

            def _deliver_a2a(
                _x: torch.Tensor, _group: object, dst: int = d
            ) -> torch.Tensor:
                idx = per_rank_call_idx[0]
                per_rank_call_idx[0] += 1
                return torch.stack(
                    [sends_by_call[idx][src][dst] for src in range(ep_size)], dim=0
                )

            monkeypatch.setattr(collectives, "all_to_all", _deliver_a2a)
            out_d = quantized_all_to_all_combine(
                rank_partials[d].reshape(ep_size * tokens, hidden),
                group,  # type: ignore[arg-type]
                packed=packed,
            )
            outputs.append(out_d)
        return outputs

    got_per_rank = _run_all_ranks()

    if packed:
        assert len(captured_sends) == 1
        assert all(dt == torch.int8 for dt in a2a_dtypes)
        assert captured_sends[0][0].shape == (ep_size, tokens, hidden + 128)
    else:
        assert len(captured_sends) == 2
        assert captured_sends[0][0].shape == (ep_size, tokens, hidden)
        assert captured_sends[0][0].dtype == torch.int8
        assert captured_sends[1][0].shape == (ep_size, tokens, 1)
        assert captured_sends[1][0].dtype == torch.float32

    for d in range(ep_size):
        got = got_per_rank[d]
        ref = ref_per_rank[d]
        assert got.shape == (tokens, hidden)
        assert got.dtype == torch.bfloat16
        assert torch.isfinite(got).all()
        assert torch.equal(got[0], torch.zeros_like(got[0]))
        cos = _cosine_similarity(got, ref)
        rel_l2 = float((got.double() - ref.double()).norm() / ref.double().norm())
        assert cos >= 0.9993, f"rank={d} cosine={cos}"
        assert rel_l2 < 0.04, f"rank={d} rel_l2={rel_l2}"


@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_shared_expert_overlap_c1_and_c1b_parity(scale: float) -> None:
    """Verify C1b captures post-scale outputs once (never double-scaling)."""
    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import (
        VllmMoERunner,
        run_shared_expert_overlap_decoder_layer,
    )

    torch.manual_seed(11)
    tokens, hidden = 16, 128
    hidden_in = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    residual_in = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    shared_val = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    routed_raw = torch.randn(tokens, hidden, dtype=torch.bfloat16)

    barrier_calls = []

    def fake_barrier(x: torch.Tensor) -> torch.Tensor:
        barrier_calls.append(tuple(x.shape))
        return x.clone()

    runner = VllmMoERunner.__new__(VllmMoERunner)
    torch.nn.Module.__init__(runner)
    runner._shared_experts = SimpleNamespace()
    runner.moe_config = SimpleNamespace(ep_size=2)
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner.router = object()
    runner.routed_scaling_factor = scale
    runner._tpu_shared_overlap_slot = [None, False]
    runner._tpu_shared_barrier_op = fake_barrier

    layer = SimpleNamespace(
        mlp=SimpleNamespace(experts=runner),
        use_sequence_parallel_moe=False,
    )

    def orig_forward(_pos, _h, res, _l4=None):
        # Mirror upstream MoERunner.forward: _maybe_apply_routed_scale_to_output
        # scales fused_output in-place by routed_scaling_factor before adding.
        s_out, r_out = runner._maybe_apply_routed_scale_to_output(
            shared_val.clone(), routed_raw.clone()
        )
        assert s_out is not None
        return r_out + s_out, res

    with (
        patch.object(envs, "TPU_MOE_SHARED_EXPERT_OVERLAP", 2),
        patch(
            "vllm.distributed.get_tensor_model_parallel_world_size",
            return_value=1,
        ),
    ):
        routed_out, res_out = run_shared_expert_overlap_decoder_layer(
            layer, orig_forward, torch.arange(tokens), hidden_in, residual_in
        )

    assert barrier_calls == [(tokens, hidden)]
    assert runner._tpu_shared_overlap_slot == [None, False]
    # Next layer computes routed_out + res_out == (routed*scale + shared) + residual.
    combined_c1b = (routed_out + res_out).float()
    combined_ref = ((routed_raw * scale + shared_val) + residual_in).float()
    cos = _cosine_similarity(combined_c1b, combined_ref)
    assert cos >= 0.99999, f"cosine={cos}"
    torch.testing.assert_close(combined_c1b, combined_ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    ("ep_size", "tokens", "hidden", "inter", "topk", "packed_disp"),
    [
        (2, 1024, 512, 256, 8, False),  # Prefill EP2 T=1024 split
        (4, 256, 512, 256, 8, True),  # Prefill EP4 packed
        (8, 48, 512, 256, 8, False),  # Decode EP8 T=48 split (winning path)
        (32, 48, 512, 256, 8, False),  # Decode EP32 T=48 split
    ],
)
def test_fp8_weight_moe_dispatch_overlap_end_to_end_parity(
    ep_size: int,
    tokens: int,
    hidden: int,
    inter: int,
    topk: int,
    packed_disp: bool,
) -> None:
    """End-to-end FP8-weight MoE + shared-expert parity (cos >= 0.9995 & greedy)."""
    torch.manual_seed(ep_size * 31 + tokens)
    # Use small-rank realistic activations & FP8-quantized weights.
    x_bf16 = (torch.randn(tokens, hidden) * 0.5).to(torch.bfloat16)
    residual = (torch.randn(tokens, hidden) * 0.5).to(torch.bfloat16)
    topk_weights = torch.softmax(torch.randn(tokens, topk), dim=-1).to(torch.bfloat16)
    topk_ids = torch.randint(0, 64, (tokens, topk), dtype=torch.int32)

    # Quantize gate_up/down weights to FP8 E4M3 with per-channel scales.
    w1_fp32 = torch.randn(hidden, 2 * inter) * (1.0 / hidden**0.5)
    w1_scale = w1_fp32.abs().amax(dim=0, keepdim=True).clamp_min(1e-6) / 448.0
    w1_fp8 = (w1_fp32 / w1_scale).to(torch.float8_e4m3fn)
    w1_deq = (w1_fp8.float() * w1_scale).to(torch.bfloat16)

    w2_fp32 = torch.randn(inter, hidden) * (1.0 / inter**0.5)
    w2_scale = w2_fp32.abs().amax(dim=0, keepdim=True).clamp_min(1e-6) / 448.0
    w2_fp8 = (w2_fp32 / w2_scale).to(torch.float8_e4m3fn)
    w2_deq = (w2_fp8.float() * w2_scale).to(torch.bfloat16)

    w_sh = (torch.randn(hidden, hidden) * (1.0 / hidden**0.5)).to(torch.bfloat16)
    lm_head = (torch.randn(hidden, 64) * 1.5).to(torch.bfloat16)

    def _swiglu_mlp(inp: torch.Tensor) -> torch.Tensor:
        gu = inp.float() @ w1_deq.float()
        gate, up = gu.chunk(2, dim=-1)
        act = torch.nn.functional.silu(gate) * up
        return (act @ w2_deq.float()).to(torch.bfloat16)

    # Reference BF16 dispatch + serial shared expert + residual add.
    group_ref = _SimpleRepeatGroup(world_size=ep_size)
    ag_x_ref = group_ref.all_gather(x_bf16, dim=0)
    routed_ref = _swiglu_mlp(ag_x_ref[:tokens]) * 2.5
    shared_ref = (x_bf16.float() @ w_sh.float()).to(torch.bfloat16)
    out_ref = (routed_ref + shared_ref) + residual

    # Candidate FP8 dispatch + C1b reassociated residual add.
    group_cand = _SimpleRepeatGroup(world_size=ep_size)
    ag_x_fp8, ag_w, ag_ids = packed_fp8_all_gather_dispatch(
        x_bf16, topk_weights, topk_ids, group_cand, packed=packed_disp
    )
    assert ag_w is not None and torch.equal(ag_w[:tokens], topk_weights)
    assert ag_ids is not None and torch.equal(ag_ids[:tokens], topk_ids)
    routed_cand = _swiglu_mlp(ag_x_fp8[:tokens]) * 2.5
    out_cand = routed_cand + (shared_ref + residual)

    cos = _cosine_similarity(out_cand, out_ref)
    rel_l2 = float(
        (out_cand.double() - out_ref.double()).norm() / out_ref.double().norm()
    )
    max_abs = float((out_cand.float() - out_ref.float()).abs().max())
    assert cos >= 0.9995, f"cosine={cos}"
    assert rel_l2 < 0.03, f"rel_l2={rel_l2}"
    assert max_abs < 0.25, f"max_abs={max_abs}"

    # Greedy argmax parity on synthetic LM head.
    logits_ref = out_ref.float() @ lm_head.float()
    logits_cand = out_cand.float() @ lm_head.float()
    match_rate = float(
        (logits_ref.argmax(dim=-1) == logits_cand.argmax(dim=-1)).float().mean()
    )
    assert match_rate >= 0.95, f"greedy argmax match_rate={match_rate}"


def test_glm_loop_cycle0_fused_layer_preserves_c1b_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GlmLoopCycle0DecoderLayer fused path must still invoke C1b overlap hook."""
    from vllm_torchtpu.models.vllm.glm_loop import model as glm_model

    called: list[str] = []

    def _fake_overlap(layer, orig_fn, positions, hidden_states, residual, l4=None):
        called.append("overlap")
        return orig_fn(positions, hidden_states, residual, l4)

    def _fake_fused(layer, positions, hidden_states, residual, l4=None):
        called.append("fused")
        return hidden_states, residual if residual is not None else hidden_states

    monkeypatch.setattr(
        glm_model, "run_shared_expert_overlap_decoder_layer", _fake_overlap
    )
    monkeypatch.setattr(glm_model, "_forward_glm_loop_decoder_layer", _fake_fused)

    layer = object.__new__(glm_model.GlmLoopCycle0DecoderLayer)
    layer._tpu_fused_mlp_mode = "moe_shared"
    x = torch.zeros(4, 16, dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.int32)
    out, res = glm_model.GlmLoopCycle0DecoderLayer.forward(layer, pos, x, x)
    assert called == ["overlap", "fused"]
    assert torch.equal(out, x) and torch.equal(res, x)
