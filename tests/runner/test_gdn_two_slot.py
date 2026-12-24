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
"""Two-slot GDN checkpoints on the runner side: when the mode is on, what
startup refuses, and what each verify chunk's read code update gets."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from model_features_test_utils import turn_on
from runner_output_test_utils import plain_step_runner, run_sample_tokens

from vllm_torchtpu.runner import gdn_two_slot


@pytest.mark.parametrize("unified", [True, False])
def test_two_slot_checkpoints_need_only_the_unified_pool(monkeypatch, unified):
    monkeypatch.setattr(gdn_two_slot, "unified_kv_layout_enabled", lambda _: unified)
    if unified:
        gdn_two_slot.check_supported(SimpleNamespace())
    else:
        with pytest.raises(ValueError, match="gdn_two_slot_ckpts"):
            gdn_two_slot.check_supported(SimpleNamespace())


@pytest.mark.parametrize(
    "setting,num_spec,on,warned",
    [
        (False, 3, False, False),
        (True, 3, True, False),
        (True, 2, True, False),
        (True, 1, False, True),
        (True, 0, False, True),
    ],
)
def test_the_mode_needs_two_drafts_and_says_when_the_setting_does_nothing(
    monkeypatch, setting, num_spec, on, warned
):
    turn_on(monkeypatch, gdn_two_slot_ckpts=setting)
    monkeypatch.setattr(gdn_two_slot, "unified_kv_layout_enabled", lambda _: True)
    warning = MagicMock()
    monkeypatch.setattr(gdn_two_slot.logger, "warning_once", warning)
    assert gdn_two_slot.enabled(SimpleNamespace(), num_spec) is on
    assert warning.called is warned
    if warned:
        assert "gdn_two_slot_ckpts" in warning.call_args.args[0]
        assert warning.call_args.args[1] == num_spec


def test_the_mode_is_refused_without_the_unified_pool(monkeypatch):
    turn_on(monkeypatch, gdn_two_slot_ckpts=True)
    monkeypatch.setattr(gdn_two_slot, "unified_kv_layout_enabled", lambda _: False)
    with pytest.raises(ValueError, match="unified KV pool"):
        gdn_two_slot.enabled(SimpleNamespace(), 3)


def test_the_megakernel_is_refused():
    gdn_two_slot.check_megakernel(None)
    with pytest.raises(ValueError, match="megakernel"):
        gdn_two_slot.check_megakernel(object())


@pytest.mark.parametrize("two_slot", [False, True])
def test_sample_tokens_hands_each_verify_chunk_its_drafts_and_boundaries(two_slot):
    """Two verify chunks: each read-offset update gets its own chunk's draft
    counts and window boundary positions under two-slot checkpoints (read
    codes), and no draft counts otherwise (checkpoint positions)."""
    runner = plain_step_runner(torch.zeros(1, 8))
    st = runner.execute_model_state
    st.scheduler_output.num_scheduled_tokens = {"r0": 2, "r1": 2}
    st.logits_list = [torch.zeros(2, 8), torch.zeros(2, 8)]
    st.num_reqs_list = [1, 1]
    st.spec_decode_metadata_list = [
        SimpleNamespace(draft_lengths=torch.tensor([drafts])) for drafts in (1, 0)
    ]
    st.mamba_state_indices_list = [[torch.tensor([block])] for block in (1, 3)]
    st.mamba_window_boundaries = [torch.tensor([pos]) for pos in (1, -1)]
    batch = runner.input_batch
    batch.num_reqs, batch.req_ids = 2, ["r0", "r1"]
    batch.req_id_to_index = {"r0": 0, "r1": 1}
    batch.num_tokens_no_spec = [1, 1]
    batch.token_ids_cpu = np.zeros((2, 8), dtype=np.int32)
    runner.requests["r1"] = SimpleNamespace(
        num_computed_tokens=0, num_tokens=1, output_token_ids=[]
    )
    runner.speculative_config = SimpleNamespace(
        method="ngram", num_speculative_tokens=1
    )
    runner._sample_spec_verify_chunk = lambda *_args: torch.tensor([[7, -1]])
    runner._two_slot_ckpts = two_slot
    updates = []
    runner._update_mamba_slot_read_offsets = lambda *args: updates.append(args)

    run_sample_tokens(runner)

    assert len(updates) == 2
    for args, indices, md, boundary in zip(
        updates,
        st.mamba_state_indices_list,
        st.spec_decode_metadata_list,
        st.mamba_window_boundaries,
        strict=True,
    ):
        assert args[0] is indices
        assert args[2] == 1
        assert args[3] is (md.draft_lengths if two_slot else None)
        assert args[4] is boundary


@pytest.mark.parametrize("two_slot", [False, True])
def test_hook_read_offsets_are_refused_under_two_slot_checkpoints(two_slot):
    """A sample_verify_chunk hook that also wrote the read offsets replaces the
    runner's update, except under two-slot checkpoints: the buffer then holds
    read codes, which the hook's checkpoint positions would corrupt."""
    runner = plain_step_runner(torch.zeros(1, 8))
    st = runner.execute_model_state
    st.scheduler_output.num_scheduled_tokens = {"r0": 2}
    st.logits_list = [torch.zeros(2, 8)]
    st.spec_decode_metadata_list = [SimpleNamespace(draft_lengths=torch.tensor([1]))]
    st.mamba_state_indices_list = [[torch.tensor([1])]]
    st.mamba_window_boundaries = [torch.tensor([-1])]
    runner.speculative_config = SimpleNamespace(
        method="ngram", num_speculative_tokens=1
    )
    owned = torch.tensor([0], dtype=torch.int32)
    runner._sample_spec_verify_chunk = lambda *_args: (torch.tensor([[7, -1]]), owned)
    runner._two_slot_ckpts = two_slot
    updates = []
    runner._update_mamba_slot_read_offsets = lambda *args: updates.append(args)

    if two_slot:
        with pytest.raises(RuntimeError, match="sample_verify_chunk hook"):
            run_sample_tokens(runner)
    else:
        run_sample_tokens(runner)
    assert updates == []
