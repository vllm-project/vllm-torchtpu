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

import pytest
import torch
import torch.nn as nn
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.models.registry import ModelRegistry

from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dflash2 import DFlash2Proposer, selector_walk
from vllm_torchtpu.spec_decode.dflash2_architectures import (
    CANDIDATE_HEAD_DRAFT_ARCHITECTURES,
)
from vllm_torchtpu.spec_decode.dflash2_layers import CandidateSelector, score_edges

from .proposer_test_utils import make_dflash_proposer

VOCAB = 64
HIDDEN = 32
RANK = 16
TOP_K = 4
INTERMEDIATE = 128


def _make_proposer(
    num_speculative_tokens: int = 3,
    *,
    draft_tp: int = 1,
    target_tp: int = 1,
    target_dtype: torch.dtype = torch.bfloat16,
    head_dtype: torch.dtype = torch.bfloat16,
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
            # Intentionally differ from TOP_K/RANK so reserve tests pin selector attrs.
            "selector_top_k": TOP_K + 2,
            "selector_rank": RANK + 4,
        },
    }
    return make_dflash_proposer(
        DFlash2Proposer,
        hf_dict,
        num_speculative_tokens=num_speculative_tokens,
        draft_tp=draft_tp,
        target_tp=target_tp,
        target_dtype=target_dtype,
        head_dtype=head_dtype,
        **fields,
    )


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

    def candidate_head_hbm_bytes(self, num_tokens: int, head_bytes: int) -> int:
        # Distinct from 1 * V * head_bytes to prove the proposer calls this hook.
        return 3 * num_tokens * self.lm_head.num_embeddings_per_partition * head_bytes


def _build_toy_drafter(seed: int = 0) -> _ToyDrafter:
    gen = torch.Generator().manual_seed(seed)
    no_compile = CompilationConfig(mode=CompilationMode.NONE)
    with set_current_vllm_config(
        VllmConfig(device_config=DeviceConfig("cpu"), compilation_config=no_compile)
    ):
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
                compute_candidates=lambda h: (h, h),
                model=SimpleNamespace(candidate_selector=None),
            ),
            "candidate_head_hbm_bytes",
        ),
        (
            SimpleNamespace(
                compute_candidates=lambda h: (h, h),
                candidate_head_hbm_bytes=lambda n, b: n * b,
                model=SimpleNamespace(),
            ),
            "candidate_selector",
        ),
        (
            SimpleNamespace(
                compute_candidates=lambda h: (h, h),
                candidate_head_hbm_bytes=lambda n, b: n * b,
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
        head_dtype: torch.dtype = torch.bfloat16,
    ) -> int:
        proposer = _make_proposer(
            num_speculative_tokens=n_spec,
            draft_tp=draft_tp,
            target_tp=target_tp,
            target_dtype=target_dtype,
            head_dtype=head_dtype,
        )
        proposer.draft_model = _build_toy_drafter()
        proposer.draft_forward_buckets = lambda: [bucket // 2, bucket]
        return proposer.draft_step_hbm_bytes()

    small = _reserve(bucket=16, n_spec=3)
    expected = (
        3 * 12 * VOCAB * 2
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
    # MLP uses model_config.dtype; candidate-head logits use head_dtype.
    assert _reserve(bucket=16, n_spec=3, target_dtype=torch.float32) == (
        small + 16 * 2 * INTERMEDIATE * 2
    )
    assert _reserve(bucket=16, n_spec=3, head_dtype=torch.float32) == (
        small + 3 * 12 * VOCAB * 2
    )


def test_dflash2_architectures_match_upstream_registry():
    supported = set(ModelRegistry.get_supported_archs())
    assert supported >= CANDIDATE_HEAD_DRAFT_ARCHITECTURES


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
