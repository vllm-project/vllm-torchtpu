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
"""CPU and TPU tests for the model-agnostic DFlash2 proposer."""

from __future__ import annotations

import contextlib
import inspect
from types import MethodType, SimpleNamespace
from unittest import mock

import numpy as np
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

from vllm_torchtpu.layers.adapter.sample import (
    rejection_sampler as rejection_sampler_module,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    RejectionSampler,
    SparseDraftProbs,
)
from vllm_torchtpu.spec_decode import dflash as dflash_module
from vllm_torchtpu.spec_decode import dflash2 as dflash2_module
from vllm_torchtpu.spec_decode import draft_probs_store as store_module
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dflash2 import (
    DFlash2Proposer,
    selector_walk,
)
from vllm_torchtpu.spec_decode.dflash2_architectures import (
    CANDIDATE_HEAD_DRAFT_ARCHITECTURES,
)
from vllm_torchtpu.spec_decode.dflash2_layers import CandidateSelector, score_edges
from vllm_torchtpu.spec_decode.draft_probs_store import SamplingDrafter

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


def _enable_probabilistic(monkeypatch) -> None:
    monkeypatch.setattr(dflash2_module, "_PROBABILISTIC_ENABLED", True)


def _patch_super_load(monkeypatch, draft) -> None:
    def _fake_super_load(self, target_model):
        self.draft_model = draft

    monkeypatch.setattr(DFlashProposer, "load_model", _fake_super_load)


@contextlib.contextmanager
def _recording_context(events: list[str]):
    events.append("enter")
    yield
    events.append("exit")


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
    num_reqs: int = 2,
    **spec_fields,
) -> tuple[DFlash2Proposer, torch.Tensor, torch.Tensor, int]:
    proposer = _make_proposer(num_speculative_tokens=3, **spec_fields)
    proposer.draft_model = _build_toy_drafter(seed=seed)
    block_size = proposer.block_size
    input_ids = torch.arange(num_reqs * block_size, dtype=torch.int64) % VOCAB
    positions = torch.arange(num_reqs * block_size, dtype=torch.int64)
    return proposer, input_ids, positions, block_size


def _walk_fixture() -> tuple[torch.Tensor, torch.Tensor]:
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
    return edges, cand_ids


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


@pytest.mark.parametrize("mode", ["greedy", "t0_adversarial", "zero_noise"])
def test_selector_walk_follows_predecessor_row_and_breaks_ties_low(mode):
    edges, cand_ids = _walk_fixture()
    if mode == "greedy":
        temps, uniform = None, None
    elif mode == "t0_adversarial":
        temps = torch.zeros(1, dtype=torch.float32)
        uniform = torch.full((1, 3, 3), 0.1)
        uniform[:, :, 0] = 1.0 - 1e-7
    else:
        temps = torch.tensor([0.7], dtype=torch.float32)
        uniform = torch.full((1, 3, 3), 0.5)

    draft_ids, q = selector_walk(edges, cand_ids, temps, uniform)
    assert (q is None) is (mode == "greedy")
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
    _patch_super_load(monkeypatch, fake_draft)
    with pytest.raises(RuntimeError, match=expected_msg):
        proposer.load_model(target_model=None)


@pytest.mark.usefixtures("tensor_parallel_group")
def test_load_model_accepts_valid_drafter(monkeypatch):
    proposer = _make_proposer()
    valid_draft = _build_toy_drafter()
    _patch_super_load(monkeypatch, valid_draft)
    proposer.load_model(target_model=None)
    assert proposer.draft_model is valid_draft


@pytest.mark.parametrize(
    "spec_override, match",
    [
        ({"draft_sample_method": "probabilistic"}, "end-to-end verification"),
        ({"enable_adaptive_verification": True}, "enable_adaptive_verification"),
    ],
)
def test_init_rejects_unsupported_sampling_and_av(spec_override, match):
    with pytest.raises(NotImplementedError, match=match):
        _make_proposer(**spec_override)


@pytest.mark.usefixtures("tensor_parallel_group")
def test_replicated_and_lockstep_drafters_fall_back_to_greedy(monkeypatch):
    _enable_probabilistic(monkeypatch)
    rep_warn = mock.MagicMock()
    lock_warn = mock.MagicMock()
    monkeypatch.setattr(dflash_module.logger, "warning", rep_warn)
    monkeypatch.setattr(dflash2_module.logger, "warning_once", lock_warn)
    replicated = _make_proposer(
        draft_sample_method="probabilistic", draft_tp=1, target_tp=2
    )
    assert replicated.probabilistic is False
    rep_warn.assert_called_once()
    assert "DFlash2" in rep_warn.call_args.args[1]

    lockstep = _make_proposer(
        draft_sample_method="probabilistic", draft_tp=2, target_tp=2
    )
    lockstep.runner._dp_lockstep_enabled = lambda: True
    _patch_super_load(monkeypatch, _build_toy_drafter())
    lockstep.load_model(target_model=None)
    assert lockstep.probabilistic is False
    lock_warn.assert_called_once()


@pytest.mark.usefixtures("tensor_parallel_group")
def test_draft_step_hbm_bytes_matches_formula_and_scales(monkeypatch):
    _enable_probabilistic(monkeypatch)

    def _reserve(
        bucket: int,
        n_spec: int,
        *,
        draft_tp: int = 1,
        target_tp: int = 1,
        target_dtype: torch.dtype = torch.bfloat16,
        head_dtype: torch.dtype = torch.bfloat16,
        **spec_fields,
    ) -> int:
        proposer = _make_proposer(
            num_speculative_tokens=n_spec,
            draft_tp=draft_tp,
            target_tp=target_tp,
            target_dtype=target_dtype,
            head_dtype=head_dtype,
            **spec_fields,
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
    assert _reserve(bucket=16, n_spec=3, draft_sample_method="probabilistic") == (
        small + 2 * 12 * TOP_K * 4
    )


def test_dflash2_architectures_match_upstream_registry():
    supported = set(ModelRegistry.get_supported_archs())
    assert supported >= CANDIDATE_HEAD_DRAFT_ARCHITECTURES


@pytest.mark.usefixtures("tensor_parallel_group")
@pytest.mark.parametrize(
    "probabilistic", [False, True], ids=["greedy", "probabilistic"]
)
def test_draft_step_compiles_with_fullgraph(monkeypatch, probabilistic):
    if probabilistic:
        _enable_probabilistic(monkeypatch)
        proposer, input_ids, positions, block_size = _toy_setup(
            draft_sample_method="probabilistic"
        )
        fn = DFlash2Proposer._dflash_forward_and_sample_probabilistic.__wrapped__
        args = (
            proposer,
            input_ids,
            positions,
            block_size,
            torch.tensor([0.0, 0.8], dtype=torch.float32),
            torch.rand(2, 3, TOP_K, generator=torch.Generator().manual_seed(5)),
        )
    else:
        proposer, input_ids, positions, block_size = _toy_setup()
        fn = DFlash2Proposer._dflash_forward_and_sample.__wrapped__
        args = (proposer, input_ids, positions, block_size)

    compiled = torch.compile(fn, backend="eager", fullgraph=True, dynamic=False)
    eager_leaves = torch.utils._pytree.tree_leaves(fn(*args))
    comp_leaves = torch.utils._pytree.tree_leaves(compiled(*args))
    assert len(comp_leaves) == len(eager_leaves)
    for comp, eager in zip(comp_leaves, eager_leaves):
        assert torch.equal(comp, eager)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "probabilistic", [False, True], ids=["greedy", "probabilistic"]
)
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_draft_step_on_tpu_matches_cpu(
    monkeypatch, probabilistic, compiled, device, tensor_parallel_group
):
    if probabilistic:
        _enable_probabilistic(monkeypatch)
        proposer, input_ids, positions, block_size = _toy_setup(
            draft_sample_method="probabilistic"
        )
        raw_fn = DFlash2Proposer._dflash_forward_and_sample_probabilistic.__wrapped__
        bound_fn = (
            proposer._dflash_forward_and_sample_probabilistic
            if compiled
            else raw_fn.__get__(proposer, DFlash2Proposer)
        )
        temps = torch.tensor([0.0, 0.8], dtype=torch.float32)
        uniform = torch.rand(2, 3, TOP_K, generator=torch.Generator().manual_seed(5))
        cpu_ids, (cpu_cands, cpu_q) = raw_fn(
            proposer, input_ids, positions, block_size, temps, uniform
        )
        proposer.draft_model = proposer.draft_model.to(device)
        tpu_ids, (tpu_cands, tpu_q) = bound_fn(
            input_ids.to(device),
            positions.to(device),
            block_size,
            temps.to(device),
            uniform.to(device),
        )
        assert torch.equal(tpu_ids.cpu(), cpu_ids)
        assert tpu_cands.dtype == torch.int32
        assert torch.equal(tpu_cands.cpu(), cpu_cands)
        assert tpu_q.dtype == torch.float32
        torch.testing.assert_close(tpu_q.cpu(), cpu_q, atol=1e-5, rtol=1e-5)
    else:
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


def test_selector_walk_joint_frequencies_match_q():
    # [1, 2, 4] problem with distinct step-1 rows so reading row 0 every step
    # fails both the exact q check and the joint distribution check.
    edge_gen = torch.Generator().manual_seed(3)
    edges = torch.randn(1, 2, 4, 4, generator=edge_gen) * 1.5
    edges[:, 0] = edges[:, 0, :1]
    cand_ids = torch.tensor([[[0, 1, 2, 3], [0, 1, 2, 3]]], dtype=torch.int64)
    temperature = 0.7
    draws = 5000
    uniform = torch.rand(draws, 2, 4, generator=torch.Generator().manual_seed(0))
    temps = torch.full((draws,), temperature, dtype=torch.float32)

    draft_ids, q = selector_walk(
        edges.expand(draws, -1, -1, -1),
        cand_ids.expand(draws, -1, -1),
        temps,
        uniform,
    )
    assert q is not None

    q0_expected = torch.softmax(edges[0, 0, 0] / temperature, dim=-1)
    q1_expected = torch.softmax(edges[0, 1] / temperature, dim=-1)
    torch.testing.assert_close(q[:, 0], q0_expected.expand(draws, -1))
    torch.testing.assert_close(q[:, 1], q1_expected[draft_ids[:, 0]])

    joint_expected = q0_expected[:, None] * q1_expected
    flat_idx = draft_ids[:, 0] * 4 + draft_ids[:, 1]
    freq = torch.bincount(flat_idx, minlength=16).float().view(4, 4) / draws
    sigma = torch.sqrt(joint_expected * (1.0 - joint_expected) / draws)
    mask = joint_expected >= 0.01
    assert (torch.abs(freq - joint_expected)[mask] <= 4.0 * sigma[mask]).all()


def _stub_host_store_ops(monkeypatch) -> list[tuple[int, int]]:
    writes: list[tuple[int, int]] = []

    def write(buffer, rows, start):
        start_idx = int(start[0])
        buffer[start_idx : start_idx + rows.shape[0]] = rows
        writes.append((start_idx, rows.shape[0]))

    monkeypatch.setattr(store_module, "write_draft_probs_rows", write)
    monkeypatch.setattr(
        store_module,
        "_gather_draft_probs",
        inspect.unwrap(store_module._gather_draft_probs),
    )
    return writes


def _probabilistic_setup(
    monkeypatch,
    *,
    temps: list[float] | None = None,
    all_greedy: bool = False,
    num_reqs: int = 2,
    max_num_reqs: int = 8,
    max_bucket_reqs: int | None = None,
    req_ids: list[str] | None = None,
) -> tuple[DFlash2Proposer, torch.Generator, torch.Tensor, torch.Tensor]:
    _enable_probabilistic(monkeypatch)
    _stub_host_store_ops(monkeypatch)
    proposer, input_ids, positions, block_size = _toy_setup(
        num_reqs=num_reqs, draft_sample_method="probabilistic"
    )
    assert proposer.probabilistic is True
    proposer._dflash_forward_and_sample = MethodType(
        DFlash2Proposer._dflash_forward_and_sample.__wrapped__, proposer
    )
    proposer._dflash_forward_and_sample_probabilistic = MethodType(
        DFlash2Proposer._dflash_forward_and_sample_probabilistic.__wrapped__, proposer
    )
    bucket_reqs = max_bucket_reqs if max_bucket_reqs is not None else max(num_reqs, 4)
    proposer.draft_forward_buckets = lambda: [bucket_reqs * block_size]
    gen = torch.Generator().manual_seed(17)
    proposer.runner.max_num_reqs = max_num_reqs
    proposer.runner._max_spec_verify_len = lambda: max_num_reqs * 4
    proposer.runner._dp_lockstep_enabled = lambda: False
    proposer.runner._registered_h2d_sources = set()
    proposer.runner._unfenced_h2d_sources = []
    proposer.runner._get_sampling_generator = lambda: gen
    temp_vals = temps if temps is not None else [0.8, 0.0]
    ids = req_ids if req_ids is not None else [f"r{i}" for i in range(len(temp_vals))]
    proposer.runner.input_batch = SimpleNamespace(
        all_greedy=all_greedy,
        temperature_cpu_tensor=torch.tensor(temp_vals, dtype=torch.float32),
        req_ids=ids,
    )
    return proposer, gen, input_ids, positions


@pytest.mark.usefixtures("tensor_parallel_group")
def test_probabilistic_draft_forward_temperatures(monkeypatch):
    proposer, gen, input_ids, positions = _probabilistic_setup(
        monkeypatch, temps=[0.9, 0.0, 1e-6, 0.7, 1.3], num_reqs=5
    )
    chunk = SimpleNamespace(start_index=1, num_reqs=3)
    events: list[str] = []
    prob_fn = proposer._dflash_forward_and_sample_probabilistic
    proposer._dflash_forward_and_sample_probabilistic = lambda *a: (
        events.append("call"),
        prob_fn(*a),
    )[1]

    state_before = gen.get_state()
    draft_ids, aux = proposer._draft_forward(
        lambda: _recording_context(events), input_ids, positions, chunk
    )
    assert events == ["enter", "call", "exit"]
    assert not torch.equal(gen.get_state(), state_before)
    assert isinstance(aux, tuple)
    cand_ids, q = aux
    assert cand_ids.dtype == torch.int32 and cand_ids.shape == (5, 3, TOP_K)
    assert q.dtype == torch.float32 and q.shape == (5, 3, TOP_K)
    assert draft_ids.shape == (5, 3)

    # Chunk starts at index 1 ([0.0, 1e-6, 0.7]) with 2 padding rows.
    # Live temperatures are copied through without clamping; padding rows are 0.0.
    staged_temps, _ = proposer.runner._unfenced_h2d_sources[0]
    assert torch.equal(
        staged_temps, torch.tensor([0.0, 1e-6, 0.7, 0.0, 0.0], dtype=torch.float32)
    )


@pytest.mark.usefixtures("tensor_parallel_group")
@pytest.mark.parametrize(
    "probabilistic, has_chunk, warmup, all_greedy, expected_calls",
    [
        (True, True, False, True, (0, 1)),
        (True, False, False, False, (0, 1)),
        (True, False, True, True, (0, 1)),
        (False, True, False, False, (1, 0)),
        (False, False, True, False, (1, 0)),
    ],
    ids=[
        "all_greedy",
        "padding",
        "warmup",
        "greedy_mode_live",
        "greedy_mode_warmup",
    ],
)
def test_probabilistic_greedy_and_warmup_routing(
    monkeypatch, probabilistic, has_chunk, warmup, all_greedy, expected_calls
):
    temps = [0.0, 0.0] if all_greedy else [0.8, 0.0]
    proposer, gen, input_ids, positions = _probabilistic_setup(
        monkeypatch, temps=temps, all_greedy=all_greedy
    )
    proposer.probabilistic = probabilistic
    chunk = SimpleNamespace(start_index=0, num_reqs=2) if has_chunk else None
    greedy_spy = mock.MagicMock(wraps=proposer._dflash_forward_and_sample)
    prob_spy = mock.MagicMock(wraps=proposer._dflash_forward_and_sample_probabilistic)
    proposer._dflash_forward_and_sample = greedy_spy
    proposer._dflash_forward_and_sample_probabilistic = prob_spy

    state_before = gen.get_state()
    _, aux = proposer._draft_forward(
        contextlib.nullcontext, input_ids, positions, chunk, warmup=warmup
    )
    assert torch.equal(gen.get_state(), state_before)
    assert (greedy_spy.call_count, prob_spy.call_count) == expected_calls
    if probabilistic:
        _, _, _, temps_arg, uniform_arg = prob_spy.call_args.args
        assert torch.equal(temps_arg, torch.zeros(2, dtype=torch.float32))
        assert torch.equal(uniform_arg, torch.zeros(2, 3, TOP_K, dtype=torch.float32))
        if warmup and not has_chunk:
            # Warmup compiles the buffer write at row 0 (no temperature upload).
            assert [t.tolist() for t, _ in proposer.runner._unfenced_h2d_sources] == [
                [0]
            ]
        else:
            assert not proposer.runner._unfenced_h2d_sources
        cached_t, cached_u = proposer._zero_sampling_inputs(2, (2, 3, TOP_K))
        assert temps_arg is cached_t and uniform_arg is cached_u
    else:
        assert isinstance(aux, torch.Tensor)


@pytest.mark.usefixtures("tensor_parallel_group")
@pytest.mark.parametrize(
    "sync, warmup",
    [(True, True), (True, False), (False, False)],
    ids=["precompile_warmup", "profile_sync", "no_sync_padding"],
)
def test_dummy_draft_forward_uses_single_probabilistic_program(
    monkeypatch, sync, warmup
):
    proposer, gen, _, _ = _probabilistic_setup(monkeypatch, temps=[0.8, 0.0])
    proposer.runner.mesh = None
    proposer.runner._dp_num_tokens_across_dp = lambda num_tokens: None
    proposer._build_attn_metadata_for_draft = mock.MagicMock(return_value={})
    monkeypatch.setattr(dflash_module, "synchronize_tensors", lambda *a, **k: None)
    greedy_spy = mock.MagicMock(wraps=proposer._dflash_forward_and_sample)
    prob_spy = mock.MagicMock(wraps=proposer._dflash_forward_and_sample_probabilistic)
    proposer._dflash_forward_and_sample = greedy_spy
    proposer._dflash_forward_and_sample_probabilistic = prob_spy

    state_before = gen.get_state()
    proposer._dummy_draft_forward(
        num_tokens=2 * proposer.block_size,
        use_max_model_len=True,
        sync=sync,
        warmup=warmup,
    )
    assert torch.equal(gen.get_state(), state_before)
    assert (greedy_spy.call_count, prob_spy.call_count) == (0, 1)
    _, _, _, temps_arg, uniform_arg = prob_spy.call_args.args
    assert torch.equal(temps_arg, torch.zeros(2, dtype=torch.float32))
    assert torch.equal(uniform_arg, torch.zeros(2, 3, TOP_K, dtype=torch.float32))


@pytest.mark.usefixtures("tensor_parallel_group")
def test_two_chunk_record_and_gather_order(monkeypatch):
    proposer, _, input_ids, positions = _probabilistic_setup(
        monkeypatch,
        temps=[0.7, 0.9, 0.1, 0.5, 0.8],
        num_reqs=5,
        max_num_reqs=6,
        max_bucket_reqs=2,
        req_ids=["r0", "r1", "r2", "r3", "r4"],
    )
    bs = proposer.block_size
    chunk0 = SimpleNamespace(start_index=0, num_reqs=2)
    # Start chunk1 past next_row (2) to verify stored rows follow next_row,
    # not batch start_index.
    chunk1 = SimpleNamespace(start_index=3, num_reqs=2)

    _, (c0, q0) = proposer._draft_forward(
        contextlib.nullcontext, input_ids[: 2 * bs], positions[: 2 * bs], chunk0
    )
    _, (c1, q1) = proposer._draft_forward(
        contextlib.nullcontext, input_ids[3 * bs :], positions[3 * bs :], chunk1
    )

    # Verify in a shuffled order with different draft lengths + padding token.
    req_ids = ["r4", "r0", "r3"]
    draft_lengths = np.array([2, 3, 1], dtype=np.int32)
    # segment_ids: 0->r4 (2 toks), 1->r0 (3 toks), 2->r3 (1 tok), 3->padding (1 tok)
    segment_ids = torch.tensor([0, 0, 1, 1, 1, 2, 3], dtype=torch.int64)
    group_indices = torch.tensor([0, 1, 0, 1, 2, 0, 0], dtype=torch.int32)

    gathered = proposer.gather_draft_probs(
        req_ids, draft_lengths, segment_ids, group_indices
    )
    assert isinstance(gathered, SparseDraftProbs)
    assert gathered.token_ids.shape == (7, TOP_K)
    assert gathered.probs.shape == (7, TOP_K)
    assert gathered.token_ids.dtype == torch.int32
    assert gathered.probs.dtype == torch.float32

    expected_c = torch.stack(
        [c1[1, 0], c1[1, 1], c0[0, 0], c0[0, 1], c0[0, 2], c1[0, 0]]
    )
    expected_q = torch.stack(
        [q1[1, 0], q1[1, 1], q0[0, 0], q0[0, 1], q0[0, 2], q1[0, 0]]
    )
    assert torch.equal(gathered.token_ids[:6], expected_c)
    assert torch.equal(gathered.probs[:6], expected_q)
    # Padding slot reads row 0 of the store (finite values).
    assert torch.isfinite(gathered.probs[6]).all()


@pytest.mark.usefixtures("tensor_parallel_group")
def test_gather_fallbacks_and_over_cap_warning(monkeypatch):
    proposer, gen, input_ids, positions = _probabilistic_setup(
        monkeypatch,
        temps=[0.7, 0.8],
        num_reqs=2,
        max_num_reqs=4,
        max_bucket_reqs=1,
        req_ids=["r0", "r1"],
    )
    writes = _stub_host_store_ops(monkeypatch)
    seg = torch.tensor([0, 0, 1], dtype=torch.int64)
    grp = torch.tensor([0, 1, 0], dtype=torch.int32)

    # Before any draft forward, store is absent -> None.
    assert (
        proposer.gather_draft_probs(
            ["r0", "r1"], np.array([2, 1], dtype=np.int32), seg, grp
        )
        is None
    )

    # Over-cap chunk (> max_rows=1) logs warning once, skips RNG and write.
    warn = mock.MagicMock()
    monkeypatch.setattr(dflash_module.logger, "warning", warn)
    chunk_big = SimpleNamespace(start_index=0, num_reqs=2)
    state_before = gen.get_state()
    proposer._draft_forward(contextlib.nullcontext, input_ids, positions, chunk_big)
    warn.assert_called_once()
    assert torch.equal(gen.get_state(), state_before)
    assert writes == []
    assert proposer._draft_probs_store is None
    assert (
        proposer.gather_draft_probs(
            ["r0", "r1"], np.array([2, 1], dtype=np.int32), seg, grp
        )
        is None
    )

    # Over-cap warmup also skips buffer write and leaves the store unallocated.
    proposer._draft_forward(
        contextlib.nullcontext, input_ids, positions, None, warmup=True
    )
    assert torch.equal(gen.get_state(), state_before)
    assert writes == []
    assert proposer._draft_probs_store is None

    # A second over-cap chunk does not emit another warning.
    proposer._draft_forward(contextlib.nullcontext, input_ids, positions, chunk_big)
    warn.assert_called_once()

    # Record a single valid request within max_rows.
    bs = proposer.block_size
    chunk_ok = SimpleNamespace(start_index=0, num_reqs=1)
    proposer._draft_forward(
        contextlib.nullcontext, input_ids[:bs], positions[:bs], chunk_ok
    )
    assert proposer._probs_store().request_rows == {"r0": 0}
    # Missing buffer row for "r1" -> None.
    assert (
        proposer.gather_draft_probs(
            ["r0", "r1"], np.array([2, 1], dtype=np.int32), seg, grp
        )
        is None
    )
    # n > K (4 > 3) -> None.
    seg_long = torch.tensor([0, 0, 0, 0], dtype=torch.int64)
    grp_long = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    assert (
        proposer.gather_draft_probs(
            ["r0"], np.array([4], dtype=np.int32), seg_long, grp_long
        )
        is None
    )

    # all_greedy records nothing after a reset.
    proposer._probs_store().reset()
    proposer.runner.input_batch.all_greedy = True
    proposer._draft_forward(
        contextlib.nullcontext, input_ids[:bs], positions[:bs], chunk_ok
    )
    assert (
        proposer.gather_draft_probs(
            ["r0"], np.array([2], dtype=np.int32), seg[:2], grp[:2]
        )
        is None
    )


@pytest.mark.usefixtures("tensor_parallel_group")
def test_warmup_write_and_propose_resets_store(monkeypatch):
    proposer, gen, input_ids, positions = _probabilistic_setup(
        monkeypatch, temps=[0.8, 0.7], num_reqs=2, req_ids=["r0", "r1"]
    )
    writes = _stub_host_store_ops(monkeypatch)

    state_before = gen.get_state()
    proposer._draft_forward(
        contextlib.nullcontext, input_ids, positions, None, warmup=True
    )
    assert torch.equal(gen.get_state(), state_before)
    # Warmup compiles buffer write at row 0 for both buffers (cand_ids, q)
    # without recording request rows.
    assert writes == [(0, 2), (0, 2)]
    assert proposer._probs_store().request_rows == {}

    seg = torch.tensor([0, 0, 1], dtype=torch.int64)
    grp = torch.tensor([0, 1, 0], dtype=torch.int32)
    warm = proposer.warmup_draft_probs(seg, grp)
    assert isinstance(warm, SparseDraftProbs)
    assert warm.token_ids.shape == (3, TOP_K)
    assert warm.probs.shape == (3, TOP_K)

    # Record live rows, then confirm propose() resets the row table.
    chunk = SimpleNamespace(start_index=0, num_reqs=2)
    proposer._draft_forward(contextlib.nullcontext, input_ids, positions, chunk)
    assert set(proposer._probs_store().request_rows) == {"r0", "r1"}

    proposer.runner.input_batch.num_reqs = 0
    proposer.propose(None, [], None, None)
    assert proposer._probs_store().request_rows == {}
    assert proposer._probs_store().next_row == 0


@pytest.mark.usefixtures("tensor_parallel_group")
def test_probabilistic_hbm_reserve_bytes_and_protocol(monkeypatch):
    greedy = _make_proposer(num_speculative_tokens=3)
    greedy.draft_model = _build_toy_drafter()
    assert isinstance(greedy, SamplingDrafter)
    assert greedy.probabilistic_hbm_reserve_bytes() == 0

    _enable_probabilistic(monkeypatch)
    prob = _make_proposer(num_speculative_tokens=3, draft_sample_method="probabilistic")
    prob.draft_model = _build_toy_drafter()
    prob.runner.max_num_reqs = 6
    prob.runner._max_spec_verify_len = lambda: 16
    prob.draft_forward_buckets = lambda: [4 * prob.block_size]

    assert isinstance(prob, SamplingDrafter)
    entry_bytes = torch.int32.itemsize + torch.float32.itemsize
    store_rows = 6 + 4
    expected = store_rows * 3 * TOP_K * entry_bytes + 16 * TOP_K * entry_bytes
    assert prob.probabilistic_hbm_reserve_bytes() == expected
    # Raising draft_forward_buckets after first read keeps the cap latched.
    prob.draft_forward_buckets = lambda: [12 * prob.block_size]
    assert prob._max_draft_rows() == 4
    assert prob.probabilistic_hbm_reserve_bytes() == expected


@pytest.mark.usefixtures("tensor_parallel_group")
def test_sparse_draft_probs_matches_dense_in_rejection_sampler(monkeypatch):
    proposer, _, input_ids, positions = _probabilistic_setup(
        monkeypatch,
        temps=[0.8, 0.6],
        num_reqs=2,
        max_num_reqs=4,
        max_bucket_reqs=2,
        req_ids=["r0", "r1"],
    )
    chunk = SimpleNamespace(start_index=0, num_reqs=2)
    draft_ids, _ = proposer._draft_forward(
        contextlib.nullcontext, input_ids, positions, chunk
    )

    draft_lengths = np.array([3, 2], dtype=np.int32)
    segment_ids = torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32)
    group_indices = torch.tensor([0, 1, 2, 0, 1], dtype=torch.int32)
    flat_drafts = torch.cat([draft_ids[0, :3], draft_ids[1, :2]]).to(torch.int32)

    sparse_q = proposer.gather_draft_probs(
        ["r0", "r1"], draft_lengths, segment_ids, group_indices
    )
    assert isinstance(sparse_q, SparseDraftProbs)

    dense_q = torch.zeros((5, VOCAB), dtype=torch.float32)
    dense_q.scatter_add_(1, sparse_q.token_ids.to(torch.int64), sparse_q.probs)

    gen = torch.Generator().manual_seed(123)
    target_logits = torch.randn(5, VOCAB, generator=gen, dtype=torch.float32)
    bonus_token_ids = torch.tensor([1, 2], dtype=torch.int32)
    num_draft_tokens = torch.tensor([3, 2], dtype=torch.int32)
    temperatures = torch.tensor(
        [[0.8], [0.8], [0.8], [0.6], [0.6]], dtype=torch.float32
    )
    top_k = torch.full((5, 1), VOCAB, dtype=torch.int32)
    top_p = torch.ones((5, 1), dtype=torch.float32)
    accept_u = torch.rand(5, generator=gen, dtype=torch.float32)
    recover_u = torch.rand(5, VOCAB, generator=gen, dtype=torch.float32)

    monkeypatch.setattr(
        rejection_sampler_module,
        "_random_rejection_sample_with_segment",
        inspect.unwrap(rejection_sampler_module._random_rejection_sample_with_segment),
    )
    sampler = RejectionSampler()
    common = dict(
        draft_token_ids=flat_drafts,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=3,
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
        accept_u=accept_u,
        recover_u=recover_u,
        do_sampling=True,
    )
    sparse_out = sampler(**common, draft_probs=sparse_q)
    dense_out = sampler(**common, draft_probs=dense_q)
    assert torch.equal(sparse_out, dense_out)
