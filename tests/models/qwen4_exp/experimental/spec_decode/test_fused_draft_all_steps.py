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
"""CPU unit tests for VLLM_TPU_FUSED_DRAFT_ALL_STEPS (FDAS)."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from vllm_torchtpu.models.qwen4_exp.experimental import envs
from vllm_torchtpu.models.qwen4_exp.experimental.mtp import Qwen4ExpMTP
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
    Eagle3Proposer,
)
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.mtp_fused_loop import (
    _MtpFusedAllStepsCapacityRows,
    _MtpFusedAllStepsDecodeRows,
)


class _FakeMtp(nn.Module):
    """Records every step's arguments and emits deterministic hidden/logits."""

    def __init__(self, vocab: int = 32):
        super().__init__()
        self.vocab = vocab
        self.calls: list[dict] = []

    def forward(
        self,
        input_ids,
        positions,
        hidden_states,
        intermediate_tensors=None,
        inputs_embeds=None,
        spec_step_idx: int = 0,
        draft_rows=None,
        query_start_loc=None,
        seq_lens=None,
    ):
        self.calls.append(
            {
                "step": spec_step_idx,
                "input_ids": input_ids.clone(),
                "positions": positions.clone(),
                "draft_rows": None if draft_rows is None else draft_rows.clone(),
                "query_start_loc": (
                    None if query_start_loc is None else query_start_loc.clone()
                ),
                "seq_lens": None if seq_lens is None else seq_lens.clone(),
            }
        )
        if draft_rows is not None:
            r = draft_rows.clamp_min(0)
            pos = positions[r]
            hid = hidden_states[r]
        else:
            pos = positions
            hid = hidden_states
        # Deterministic token per (step, position) via one-hot peak in compute_logits.
        next_hid = hid + 1.0
        last_hid = pos.to(torch.float32).unsqueeze(-1) + spec_step_idx
        return last_hid, next_hid

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        idx = hidden_states.squeeze(-1).to(torch.int64) % self.vocab
        logits = torch.full(
            (hidden_states.shape[0], self.vocab), -10.0, dtype=torch.float32
        )
        logits.scatter_(1, idx.unsqueeze(-1), 10.0)
        return logits


def test_flag_default_off_and_mtp_explicit_metadata_attr(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_FUSED_DRAFT_ALL_STEPS", raising=False)
    assert envs.VLLM_TPU_FUSED_DRAFT_ALL_STEPS is False
    assert Qwen4ExpMTP.supports_explicit_step_metadata is True


def test_all_steps_capacity_rows_advances_positions_and_seq_lens(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_DRAFT_SHARD_ARGMAX", raising=False)
    monkeypatch.delenv("VLLM_TPU_DRAFT_TOP_TOKENS", raising=False)
    mtp = _FakeMtp(vocab=64)
    mod = _MtpFusedAllStepsCapacityRows(
        vllm_config=SimpleNamespace(),  # type: ignore[arg-type]
        prefix="test",
        mtp=mtp,
        num_steps=3,
        tokens_per_request=0,
    )
    input_ids = torch.arange(16, dtype=torch.int32)
    positions = torch.arange(10, 26, dtype=torch.int32)
    hidden = torch.zeros(16, 4, dtype=torch.float32)
    draft_rows = torch.tensor([3, 7, 11, -1], dtype=torch.int32)
    step0_seq_lens = torch.tensor([20, 30, 40, 0], dtype=torch.int32)
    num_rejected = torch.tensor([1, 0, 2, 0], dtype=torch.int32)
    loop_qsl = torch.arange(5, dtype=torch.int32)

    (tokens,) = mod.forward(
        input_ids,
        positions,
        hidden,
        draft_rows,
        step0_seq_lens,
        num_rejected,
        loop_qsl,
    )
    assert tokens.shape == (4, 3)
    assert len(mtp.calls) == 3
    # Step 0 keeps forward-context metadata (None explicit overrides) and draft_rows.
    assert mtp.calls[0]["step"] == 0
    assert mtp.calls[0]["draft_rows"].tolist() == [3, 7, 11, -1]
    assert mtp.calls[0]["query_start_loc"] is None
    assert mtp.calls[0]["seq_lens"] is None
    # Step 1 gets explicit loop_qsl, positions + 1 (with -1 clamped to row 0),
    # and seq_lens = step0_seq_lens + 1 - num_rejected.
    assert mtp.calls[1]["step"] == 1
    assert mtp.calls[1]["draft_rows"] is None
    assert mtp.calls[1]["query_start_loc"].tolist() == [0, 1, 2, 3, 4]
    assert mtp.calls[1]["positions"].tolist() == [14, 18, 22, 11]
    assert mtp.calls[1]["seq_lens"].tolist() == [20, 31, 39, 1]
    # Step 2 advances positions and seq_lens by 1 again, never mutating step0_seq_lens.
    assert mtp.calls[2]["step"] == 2
    assert mtp.calls[2]["positions"].tolist() == [15, 19, 23, 12]
    assert mtp.calls[2]["seq_lens"].tolist() == [21, 32, 40, 2]
    assert step0_seq_lens.tolist() == [20, 30, 40, 0]
    # Token progression matches deterministic step outputs.
    assert tokens[:, 0].tolist() == [13, 17, 21, 10]
    assert tokens[:, 1].tolist() == [15, 19, 23, 12]
    assert tokens[:, 2].tolist() == [17, 21, 25, 14]


def test_all_steps_decode_rows_slices_to_decode_rows_count(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_DRAFT_SHARD_ARGMAX", raising=False)
    monkeypatch.delenv("VLLM_TPU_DRAFT_TOP_TOKENS", raising=False)
    mtp = _FakeMtp(vocab=64)
    mod = _MtpFusedAllStepsDecodeRows(
        vllm_config=SimpleNamespace(),  # type: ignore[arg-type]
        prefix="test",
        mtp=mtp,
        num_steps=3,
        tokens_per_request=4,
    )
    # T=32, tokens_per_request=4 -> decode_rows_count(32, 4) = 16 rows.
    input_ids = torch.arange(32, dtype=torch.int32)
    positions = torch.arange(32, dtype=torch.int32)
    hidden = torch.zeros(32, 4, dtype=torch.float32)
    draft_rows = torch.arange(32, dtype=torch.int32)
    step0_seq_lens = torch.full((16,), 50, dtype=torch.int32)
    num_rejected = torch.zeros(16, dtype=torch.int32)
    loop_qsl = torch.arange(17, dtype=torch.int32)

    (tokens,) = mod.forward(
        input_ids,
        positions,
        hidden,
        draft_rows,
        step0_seq_lens,
        num_rejected,
        loop_qsl,
    )
    assert tokens.shape == (16, 3)
    assert mtp.calls[0]["draft_rows"].shape == (16,)


def test_build_mtp_fused_all_steps_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_FUSED_DRAFT_ALL_STEPS", raising=False)
    proposer = object.__new__(Eagle3Proposer)
    proposer._mtp_fused_all_steps_decode = None
    proposer._mtp_fused_all_steps_capacity = None
    proposer._build_mtp_fused_all_steps()
    assert proposer._mtp_fused_all_steps_decode is None
    assert proposer._mtp_fused_all_steps_capacity is None
