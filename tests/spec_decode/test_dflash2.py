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
"""CPU and TPU tests for the model-agnostic greedy DFlash2 proposer."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
from vllm.model_executor.models.registry import ModelRegistry

from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dflash2 import (
    DFLASH2_DRAFT_ARCHITECTURES,
    UNSUPPORTED_DFLASH2_ARCHITECTURES,
    DFlash2Proposer,
    selector_bellman_walk,
    selector_walk,
)
from vllm_torchtpu.spec_decode.dflash2_layers import CandidateSelector, score_edges

VOCAB = 64
HIDDEN = 32
RANK = 16
TOP_K = 4
INTERMEDIATE = 128


class _FakeHFConfig:
    def __init__(self, d: dict):
        self._d = d
        for k, v in d.items():
            setattr(self, k, v)

    def to_dict(self):
        return dict(self._d)


def _make_proposer(
    num_speculative_tokens: int = 3,
    *,
    draft_tp: int = 1,
    target_tp: int = 1,
    target_dtype: torch.dtype = torch.bfloat16,
    **spec_fields,
) -> DFlash2Proposer:
    fields = dict(
        draft_sample_method="greedy",
        enable_adaptive_verification=False,
    )
    fields.update(spec_fields)
    hf_dict = {
        "intermediate_size": INTERMEDIATE,
        "dflash_config": {
            "mask_token_id": 0,
            "target_layer_ids": [1, 3],
            # Intentionally differs from TOP_K so reserve tests pin selector.top_k.
            "selector_top_k": TOP_K + 2,
            "selector_rank": RANK,
        },
    }
    speculative_config = SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens,
        draft_tensor_parallel_size=draft_tp,
        draft_model_config=SimpleNamespace(hf_config=_FakeHFConfig(hf_dict)),
        **fields,
    )
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        model_config=SimpleNamespace(max_model_len=2048, dtype=target_dtype),
        compilation_config=SimpleNamespace(
            static_forward_context={},
            fast_moe_cold_start=False,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=target_tp,
            is_moe_model=False,
            use_sequence_parallel_moe=False,
        ),
    )
    runner = mock.MagicMock()
    runner.device = torch.device("cpu")
    return DFlash2Proposer(runner=runner, vllm_config=vllm_config)


class _ToyBackbone(nn.Module):
    def __init__(
        self,
        vocab: int,
        hidden: int,
        rank: int,
        top_k: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden, dtype=dtype)
        self.candidate_selector = CandidateSelector(
            hidden_size=hidden,
            vocab_size=vocab,
            rank=rank,
            top_k=top_k,
            params_dtype=dtype,
            prefix="selector",
        )

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        pos_scale = (positions.float().unsqueeze(-1) + 1.0) * 0.05
        return (self.embed(input_ids).float() + pos_scale).to(self.embed.weight.dtype)


class _ToyDrafter(nn.Module):
    def __init__(
        self,
        vocab: int = VOCAB,
        hidden: int = HIDDEN,
        rank: int = RANK,
        top_k: int = TOP_K,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.model = _ToyBackbone(vocab, hidden, rank, top_k, dtype=dtype)
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=dtype)
        self.lm_head.num_embeddings_per_partition = vocab
        self._top_k = top_k

    def compute_candidates(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = hidden.float() @ self.lm_head.weight.float().T
        values, indices = logits.topk(self._top_k, dim=-1)
        return indices.to(torch.int64), values


def _build_toy_drafter(seed: int = 0) -> _ToyDrafter:
    gen = torch.Generator().manual_seed(seed)
    drafter = _ToyDrafter()
    with torch.no_grad():
        drafter.model.embed.weight.copy_(
            torch.randn(VOCAB, HIDDEN, generator=gen) * 0.2
        )
        drafter.lm_head.weight.copy_(torch.randn(VOCAB, HIDDEN, generator=gen) * 0.2)
        sel = drafter.model.candidate_selector
        # Scale codebooks so selector transitions flip choices while unary matters.
        sel.predecessor_codebook.copy_(torch.randn(VOCAB, RANK, generator=gen) * 0.5)
        sel.successor_codebook.copy_(torch.randn(VOCAB, RANK, generator=gen) * 0.5)
        sel.hidden_projection.weight.copy_(
            torch.randn(RANK, HIDDEN, generator=gen) * 0.5
        )
    return drafter


def _reference_draft_step(
    drafter: _ToyDrafter,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    block_size: int,
    *,
    include_unary: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = drafter.model(input_ids=input_ids, positions=positions)
    reqs = hidden.shape[0] // block_size
    mask_hidden = hidden[: reqs * block_size].view(reqs, block_size, -1)[:, 1:]
    cand_ids, unary = drafter.compute_candidates(mask_hidden.flatten(0, 1))
    cand_ids = cand_ids.view(reqs, block_size - 1, -1)
    unary = (
        unary.view_as(cand_ids)
        if include_unary
        else torch.zeros_like(cand_ids, dtype=torch.float32)
    )
    anchors = input_ids[: reqs * block_size].view(reqs, block_size)[:, 0]
    sel = drafter.model.candidate_selector
    edges = score_edges(
        sel.predecessor_codebook,
        sel.successor_codebook,
        cand_ids,
        unary,
        sel.hidden_projection(mask_hidden),
        anchors,
    )
    out = []
    for r in range(reqs):
        prev = 0
        row_tokens = []
        for s in range(block_size - 1):
            idx = int(edges[r, s, prev].argmax().item())
            row_tokens.append(cand_ids[r, s, idx])
            prev = idx
        out.append(torch.stack(row_tokens))
    return torch.stack(out), cand_ids[..., 0]


def _toy_setup(
    seed: int = 0,
) -> tuple[DFlash2Proposer, torch.Tensor, torch.Tensor, int]:
    proposer = _make_proposer(num_speculative_tokens=3)
    proposer.draft_model = _build_toy_drafter(seed=seed)
    block_size = proposer.block_size
    input_ids = torch.arange(2 * block_size, dtype=torch.int64) % VOCAB
    positions = torch.arange(2 * block_size, dtype=torch.int64)
    return proposer, input_ids, positions, block_size


@pytest.mark.usefixtures("tensor_parallel_group")
def test_draft_step_matches_reference_and_selector_changes_choices():
    proposer, input_ids, positions, block_size = _toy_setup()

    draft_ids, _ = DFlash2Proposer._dflash_forward_and_sample.__wrapped__(
        proposer, input_ids, positions, block_size
    )
    ref_ids, unary_top1 = _reference_draft_step(
        proposer.draft_model, input_ids, positions, block_size
    )
    pairwise_only_ids, _ = _reference_draft_step(
        proposer.draft_model, input_ids, positions, block_size, include_unary=False
    )
    assert torch.equal(draft_ids, ref_ids)
    assert not torch.equal(draft_ids, unary_top1)
    assert not torch.equal(draft_ids, pairwise_only_ids)


def test_selector_walk_follows_predecessor_row_and_breaks_ties_low():
    # R=1, N=3, k=3: step 0 reads row 0 -> argmax tie (10.0 at idx 1 and 2) -> idx 1.
    # Step 1 reads row 1 -> max at idx 2. Step 2 reads row 2 -> max at idx 0
    # (rows 0 and 1 peak at idx 2 so reading the wrong row would fail).
    edges = torch.full((1, 3, 3, 3), -100.0)
    edges[0, 0, 0] = torch.tensor([1.0, 10.0, 10.0])
    edges[0, 1, 1] = torch.tensor([0.0, 2.0, 5.0])
    edges[0, 2, 0] = torch.tensor([0.0, 0.0, 50.0])
    edges[0, 2, 1] = torch.tensor([0.0, 0.0, 50.0])
    edges[0, 2, 2] = torch.tensor([9.0, 3.0, 1.0])
    cand_ids = torch.tensor(
        [[[10, 11, 12], [20, 21, 22], [30, 31, 32]]], dtype=torch.int64
    )

    draft_ids = selector_walk(edges, cand_ids)
    assert torch.equal(draft_ids, torch.tensor([[11, 22, 30]], dtype=torch.int64))


@pytest.mark.usefixtures("tensor_parallel_group")
def test_padded_bucket_preserves_live_rows():
    proposer = _make_proposer(num_speculative_tokens=3)
    proposer.draft_model = _build_toy_drafter(seed=7)
    block_size = proposer.block_size

    live_ids = torch.tensor([3, 0, 0, 0, 11, 0, 0, 0], dtype=torch.int64)
    live_pos = torch.arange(2 * block_size, dtype=torch.int64)
    live_drafts, _ = DFlash2Proposer._dflash_forward_and_sample.__wrapped__(
        proposer, live_ids, live_pos, block_size
    )

    # Extra padded request row + 2 trailing tokens that do not form a full block.
    padded_ids = torch.cat([live_ids, torch.zeros(block_size + 2, dtype=torch.int64)])
    padded_pos = torch.cat([live_pos, torch.zeros(block_size + 2, dtype=torch.int64)])
    padded_drafts, _ = DFlash2Proposer._dflash_forward_and_sample.__wrapped__(
        proposer, padded_ids, padded_pos, block_size
    )
    assert padded_drafts.shape == (3, 3)
    assert torch.equal(padded_drafts[:2], live_drafts)


@pytest.mark.parametrize(
    "fake_draft, expected_msg",
    [
        (
            SimpleNamespace(model=SimpleNamespace(candidate_selector=None)),
            "compute_candidates",
        ),
        (
            SimpleNamespace(
                compute_candidates=lambda h: (h, h), model=SimpleNamespace()
            ),
            "candidate_selector",
        ),
        (
            SimpleNamespace(
                compute_candidates=lambda h: (h, h),
                model=SimpleNamespace(candidate_selector=SimpleNamespace()),
            ),
            "top_k",
        ),
    ],
)
def test_load_model_checks_drafter_contract(monkeypatch, fake_draft, expected_msg):
    proposer = _make_proposer()

    def _fake_super_load(self, target_model):
        self.draft_model = fake_draft

    monkeypatch.setattr(DFlashProposer, "load_model", _fake_super_load)
    with pytest.raises(RuntimeError, match=expected_msg):
        proposer.load_model(target_model=None)


@pytest.mark.usefixtures("tensor_parallel_group")
def test_load_model_accepts_valid_drafter(monkeypatch):
    proposer = _make_proposer()
    valid_draft = _build_toy_drafter()

    def _fake_super_load(self, target_model):
        self.draft_model = valid_draft

    monkeypatch.setattr(DFlashProposer, "load_model", _fake_super_load)
    proposer.load_model(target_model=None)
    assert proposer.draft_model is valid_draft


@pytest.mark.parametrize(
    "spec_override, match",
    [
        ({"draft_sample_method": "probabilistic"}, "draft_sample_method"),
        ({"enable_adaptive_verification": True}, "enable_adaptive_verification"),
    ],
)
def test_init_rejects_unsupported_sampling_and_av(spec_override, match):
    with pytest.raises(NotImplementedError, match=match):
        _make_proposer(**spec_override)


@pytest.mark.usefixtures("tensor_parallel_group")
def test_draft_step_hbm_bytes_matches_formula_and_scales():
    def _reserve(
        bucket: int,
        n_spec: int,
        *,
        draft_tp: int = 1,
        target_tp: int = 1,
        target_dtype: torch.dtype = torch.bfloat16,
    ) -> int:
        proposer = _make_proposer(
            num_speculative_tokens=n_spec,
            draft_tp=draft_tp,
            target_tp=target_tp,
            target_dtype=target_dtype,
        )
        proposer.draft_model = _build_toy_drafter()
        proposer.draft_forward_buckets = lambda: [bucket // 2, bucket]
        return proposer.draft_step_hbm_bytes()

    small = _reserve(bucket=16, n_spec=3)
    expected = (
        12 * VOCAB * 2
        + 16 * 2 * INTERMEDIATE * 2
        + 12 * TOP_K * TOP_K * 4
        + 2 * 12 * TOP_K * RANK * 4
    )
    assert small == expected
    assert _reserve(bucket=32, n_spec=3) > small
    assert _reserve(bucket=20, n_spec=4) > small
    assert _reserve(bucket=16, n_spec=3, draft_tp=1, target_tp=2) == small
    assert _reserve(bucket=16, n_spec=3, draft_tp=2, target_tp=2) == (
        small - 16 * INTERMEDIATE * 2
    )
    # Activation terms scale with model_config.dtype even when lm_head is BF16.
    assert _reserve(bucket=16, n_spec=3, target_dtype=torch.float32) == (
        small + 12 * VOCAB * 2 + 16 * 2 * INTERMEDIATE * 2
    )


def test_dflash2_architectures_match_upstream_registry():
    supported = set(ModelRegistry.get_supported_archs())
    assert supported >= (
        DFLASH2_DRAFT_ARCHITECTURES | UNSUPPORTED_DFLASH2_ARCHITECTURES
    )


@pytest.mark.usefixtures("tensor_parallel_group")
def test_draft_step_compiles_with_fullgraph():
    proposer, input_ids, positions, block_size = _toy_setup()

    compiled = torch.compile(
        DFlash2Proposer._dflash_forward_and_sample.__wrapped__,
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )
    eager_ids, _ = DFlash2Proposer._dflash_forward_and_sample.__wrapped__(
        proposer, input_ids, positions, block_size
    )
    comp_ids, _ = compiled(proposer, input_ids, positions, block_size)
    assert torch.equal(comp_ids, eager_ids)


@pytest.mark.tpu_test
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_draft_step_on_tpu_matches_cpu(compiled, device, tensor_parallel_group):
    proposer, input_ids, positions, block_size = _toy_setup()

    cpu_ids, _ = DFlash2Proposer._dflash_forward_and_sample.__wrapped__(
        proposer, input_ids, positions, block_size
    )

    proposer.draft_model = proposer.draft_model.to(device)
    fn = (
        proposer._dflash_forward_and_sample
        if compiled
        else DFlash2Proposer._dflash_forward_and_sample.__wrapped__.__get__(
            proposer, DFlash2Proposer
        )
    )
    tpu_ids, _ = fn(input_ids.to(device), positions.to(device), block_size)
    assert torch.equal(tpu_ids.cpu(), cpu_ids)


def test_selector_bellman_walk_matches_brute_force_expected_tau():
    gen = torch.Generator().manual_seed(7)
    num_reqs, num_steps, top_k = 4, 4, 4
    edges = torch.randn(num_reqs, num_steps, top_k, top_k, generator=gen)
    # Step 0 rows all hold the anchor score, matching score_edges().
    edges[:, 0] = edges[:, 0, :1].expand(-1, top_k, -1)
    candidate_ids = torch.arange(num_reqs * num_steps * top_k, dtype=torch.int64).view(
        num_reqs, num_steps, top_k
    )

    got = selector_bellman_walk(edges, candidate_ids)
    probs = torch.softmax(edges.float(), dim=-1)

    for r in range(num_reqs):
        best_val = -1.0
        best_path: tuple[int, ...] = ()
        for i0 in range(top_k):
            p0 = float(probs[r, 0, 0, i0])
            for i1 in range(top_k):
                p1 = p0 * float(probs[r, 1, i0, i1])
                for i2 in range(top_k):
                    p2 = p1 * float(probs[r, 2, i1, i2])
                    for i3 in range(top_k):
                        p3 = p2 * float(probs[r, 3, i2, i3])
                        exp_tau = p0 + p1 + p2 + p3
                        if exp_tau > best_val:
                            best_val = exp_tau
                            best_path = (i0, i1, i2, i3)
        expected = torch.tensor(
            [candidate_ids[r, s, best_path[s]] for s in range(num_steps)],
            dtype=torch.int64,
        )
        assert torch.equal(got[r], expected)


def test_selector_bellman_walk_beats_greedy_on_lookahead_chain():
    # Step 0: candidate 0 has p=0.52 (greedy picks it), candidate 1 has p=0.48.
    # Step 1: candidate 0 leads to uniform continuations (max p=0.50, E[tau]=0.78);
    #         candidate 1 leads to a near-certain token (p=0.99, E[tau]=0.955).
    p0 = torch.tensor([0.52, 0.48])
    p1 = torch.tensor([[0.50, 0.50], [0.01, 0.99]])
    edges = torch.zeros(1, 2, 2, 2, dtype=torch.float32)
    edges[0, 0] = p0.log().unsqueeze(0).expand(2, 2)
    edges[0, 1] = p1.log()
    candidate_ids = torch.tensor([[[10, 20], [30, 40]]], dtype=torch.int64)

    greedy = selector_walk(edges, candidate_ids)
    bellman = selector_bellman_walk(edges, candidate_ids)
    assert greedy[0, 0].item() == 10
    assert bellman[0].tolist() == [20, 40]


def test_selector_bellman_walk_reduces_to_greedy_when_independent_or_single_step():
    gen = torch.Generator().manual_seed(11)
    # Single step
    edges_1 = torch.randn(3, 1, 5, 5, generator=gen)
    edges_1[:, 0] = edges_1[:, 0, :1].expand(-1, 5, -1)
    cand_1 = torch.arange(15, dtype=torch.int64).view(3, 1, 5)
    assert torch.equal(
        selector_bellman_walk(edges_1, cand_1), selector_walk(edges_1, cand_1)
    )

    # Predecessor-independent multi-step edges
    unary = torch.randn(3, 4, 5, generator=gen)
    edges_indep = unary.unsqueeze(2).expand(-1, -1, 5, -1).contiguous()
    cand_indep = torch.arange(60, dtype=torch.int64).view(3, 4, 5)
    assert torch.equal(
        selector_bellman_walk(edges_indep, cand_indep),
        selector_walk(edges_indep, cand_indep),
    )


@pytest.mark.usefixtures("tensor_parallel_group")
def test_bellman_proposer_compiles_with_fullgraph_and_rejects_invalid_mode():
    with pytest.raises(ValueError, match="Unsupported walk_mode"):
        DFlash2Proposer(
            runner=mock.MagicMock(),
            vllm_config=mock.MagicMock(),
            walk_mode="viterbi",  # type: ignore[arg-type]
        )

    proposer, input_ids, positions, block_size = _toy_setup()
    proposer._walk_mode = "bellman"

    compiled = torch.compile(
        DFlash2Proposer._dflash_forward_and_sample.__wrapped__,
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )
    eager_ids, _ = DFlash2Proposer._dflash_forward_and_sample.__wrapped__(
        proposer, input_ids, positions, block_size
    )
    comp_ids, _ = compiled(proposer, input_ids, positions, block_size)
    assert torch.equal(comp_ids, eager_ids)
