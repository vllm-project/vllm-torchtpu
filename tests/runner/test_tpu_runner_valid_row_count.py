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
"""The runner's padding state tracks the valid-row count exactly when fused
EP v3 is armed with padded-row skipping, the count's one reader
(``tpu_runner._make_token_padding_state``)."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter import fused_moe_ep_v3, token_padding
from vllm_torchtpu.runner import tpu_runner

pytestmark = pytest.mark.cpu_test


def _runner() -> SimpleNamespace:
    parallel_config = SimpleNamespace(use_sequence_parallel_moe=False)
    return SimpleNamespace(
        vllm_config=SimpleNamespace(parallel_config=parallel_config), device="cpu"
    )


@pytest.mark.parametrize(
    ("armed", "skip_padded", "tracked"),
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, False),
    ],
    ids=["v3_skipping_padding", "v3_without_skipping", "no_v3_op", "neither"],
)
def test_the_padding_state_tracks_the_count_only_for_fused_ep_v3(
    monkeypatch, armed, skip_padded, tracked
):
    monkeypatch.setattr(fused_moe_ep_v3, "_OP", object() if armed else None)
    monkeypatch.setattr(fused_moe_ep_v3, "_SKIP_PADDED_TOKENS", skip_padded)
    state = tpu_runner._make_token_padding_state(_runner(), 8)
    assert tuple(state.local_padding_mask.shape) == (8,)
    assert (state.get_local_valid_tokens() is not None) is tracked


def test_fused_ep_v3_reads_the_count_the_runner_tracks(monkeypatch):
    """With the count tracked, the op's graph inputs take it instead of
    raising for a padding state without one."""
    monkeypatch.setattr(fused_moe_ep_v3, "_OP", object())
    monkeypatch.setattr(fused_moe_ep_v3, "_SKIP_PADDED_TOKENS", True)
    monkeypatch.setattr(fused_moe_ep_v3, "_RANK_BUFFER", None)
    monkeypatch.setattr(fused_moe_ep_v3, "_EXPERT_ORDER", None)
    state = tpu_runner._make_token_padding_state(_runner(), 8)
    out = torch.ones(4, 2)
    with token_padding.use_padding_state(state):
        torch.testing.assert_close(
            fused_moe_ep_v3.retain_fused_ep_graph_inputs(out), out
        )
