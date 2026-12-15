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
"""Unit tests for Eagle3 speculative decoding with multimodal (M-RoPE) targets."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.spec_decode.eagle3 import DraftChunkInputs

from .proposer_test_utils import make_proposer


@pytest.mark.tpu_test
def test_eagle3_propose_preserves_and_advances_mrope_positions(device):
    """Multi-step Eagle3 propose keeps [3, N] M-RoPE positions aligned.

    Step 0 forwards the full chunk's [3, padded_tokens] positions. Step 0's
    compiled gather selects each request's accepted-prefix column along dim 1
    into the [3, loop_bucket] carry, which later draft steps advance across all
    three M-RoPE axes.
    """
    padded_tokens = 16
    loop_bucket = 8
    hidden_size = 4
    num_spec_tokens = 3

    proposer = make_proposer(draft_tp=1, method="eagle3")
    proposer.speculative_config.num_speculative_tokens = num_spec_tokens
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=2, req_ids=["mm-req-0", "mm-req-1"]),
        max_num_reqs=loop_bucket,
        num_reqs_max_model_len=loop_bucket,
        num_reqs_most_model_len=loop_bucket,
        num_tokens_paddings=[loop_bucket, padded_tokens],
        device=device,
        requests={},
        uses_mrope=True,
        _dp_lockstep_enabled=lambda: False,
    )

    base = torch.arange(padded_tokens, dtype=torch.int32, device=device)
    mrope_positions = torch.stack([base, base + 100, base + 200], dim=0)
    input_ids = torch.arange(10, 10 + padded_tokens, dtype=torch.int32, device=device)
    # req 0 spans [0, 1, 2] with 1 draft rejected -> accepted prefix ends at 1.
    # req 1 spans [3, 4] with 0 drafts rejected -> accepted prefix ends at 4.
    chunk = DraftChunkInputs(
        input_ids=input_ids,
        position_ids=mrope_positions,
        query_start_loc_np=np.array([0, 3, 5], dtype=np.int32),
        attn_ctx=SimpleNamespace(use_max_model_len=True),
        start_index=0,
        num_reqs=2,
        aux_hidden_states=[
            torch.zeros((padded_tokens, hidden_size), device=device) for _ in range(3)
        ],
        draft_lengths=None,
    )
    proposer.draft_chunks = [chunk]
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(use_aux_hidden_state=True)
    )
    proposer._draft_combine_hidden_states = lambda a, b, c: a

    recorded: list[tuple[int, torch.Tensor]] = []

    def fake_forward(*, step_idx, positions, num_tokens_padded, **_kw):
        recorded.append((step_idx, positions.detach().cpu().clone()))
        out = (
            torch.arange(num_tokens_padded, dtype=torch.float32, device=device)
            .unsqueeze(1)
            .expand(num_tokens_padded, hidden_size)
            .contiguous()
            + 100.0 * step_idx
        )
        return out, out

    proposer._forward_draft = fake_forward
    proposer._draft_propose_token = lambda last_hidden: last_hidden[:, 0].to(
        torch.int32
    )

    drafts = proposer.propose(
        sampled_token_ids=[[501], [502]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=np.array([1, 0], dtype=np.int32),
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )

    assert len(recorded) == num_spec_tokens
    step0_idx, step0_pos = recorded[0]
    assert step0_idx == 0
    assert torch.equal(step0_pos, mrope_positions.cpu())

    accepted = torch.tensor([[1, 4], [101, 104], [201, 204]], dtype=torch.int32)
    for step in range(1, num_spec_tokens):
        step_idx, step_pos = recorded[step]
        assert step_idx == step
        assert step_pos.shape == (3, loop_bucket)
        assert torch.equal(step_pos[:, :2], accepted + step)

    assert drafts == [[1, 100, 200], [4, 101, 201]]
