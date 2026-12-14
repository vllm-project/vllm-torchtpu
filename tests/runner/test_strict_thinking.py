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
"""Strict thinking on the TPU runner's min_tokens mask."""

from types import SimpleNamespace

import pytest
import torch
from runner_output_test_utils import plain_step_runner, run_sample_tokens

from vllm_torchtpu.runner import min_tokens
from vllm_torchtpu.runner.strict_thinking import StrictThinkingTracker, merge_states

START, END, EOS, OTHER_SPECIAL = 6, 7, 3, 1


def _tracker() -> StrictThinkingTracker:
    tokenizer = SimpleNamespace(
        convert_tokens_to_ids=lambda token: {"<s>": START, "</s>": END}[token],
        all_special_ids=[EOS],
        added_tokens_decoder={
            i: SimpleNamespace(special=i != 5) for i in (OTHER_SPECIAL, 5, START, END)
        },
    )
    return StrictThinkingTracker.from_tokenizer(tokenizer, "<s>", "</s>")


def test_special_ids_come_from_the_tokenizer():
    tracker = _tracker()
    assert (tracker.start_id, tracker.end_id) == (START, END)
    assert tracker.excluded_ids == (OTHER_SPECIAL, EOS, START)


def test_structured_rows_can_get_their_logits_back():
    tracker = _tracker()
    tracker.add("r", [START], structured=True)
    assert tracker.batch_state({"r": 0}, lambda _id: [4], {})[0][3] is True


def test_tracks_only_prompts_that_open_reasoning():
    tracker = _tracker()
    tracker.add("open", [0, START])
    tracker.add("closed", [0, START, END])
    tracker.add("none", None)
    assert list(tracker.requests) == ["open"]


def test_masks_while_open_and_the_end_token_while_empty():
    tracker = _tracker()
    tracker.add("r", [0, START])
    outputs = {"r": []}
    state = tracker.batch_state({"r": 2}, outputs.get, {})
    # First token: no special, not even the end token.
    assert state == {2: (1, 0, (OTHER_SPECIAL, EOS, START, END), False)}
    outputs["r"] = [4]
    assert tracker.batch_state({"r": 2}, outputs.get, {}) == {
        2: (2, 1, (OTHER_SPECIAL, EOS, START), False)
    }
    outputs["r"] = [4, END]
    assert tracker.batch_state({"r": 2}, outputs.get, {}) == {}
    assert not tracker


def test_placeholders_are_checked_once_settled():
    """An async placeholder (token 0) for the end token keeps masking until the
    real token replaces it."""
    tracker = _tracker()
    tracker.add("r", [START])
    outputs = {"r": [4, 0]}
    assert 0 in tracker.batch_state({"r": 0}, outputs.get, {"r": 1})
    assert tracker.requests["r"].scanned == 1
    outputs["r"] = [4, END, 0]
    assert tracker.batch_state({"r": 0}, outputs.get, {"r": 1}) == {}


def test_requests_outside_the_batch_stay_tracked():
    tracker = _tracker()
    tracker.add("r", [START])
    assert tracker.batch_state({}, lambda _id: [], {}) == {}
    assert tracker.batch_state({"r": 0}, lambda _id: None, {}) == {}
    assert "r" in tracker.requests
    tracker.discard(["r"])
    assert not tracker


def test_merge_masks_the_union_of_both_states():
    merged = merge_states({0: (5, 1, (3,), True)}, {0: (2, 1, (1, 6), False)})
    assert merged == {0: (5, 1, (1, 3, 6), True)}
    assert merge_states({}, {1: (2, 1, (1,), False)}) == {1: (2, 1, (1,), False)}


@pytest.mark.parametrize(
    "outputs, expected",
    [
        ([], 5),  # empty block: neither EOS nor the end token
        ([5], END),  # the end token is the only special allowed
        ([5, END], EOS),  # closed: nothing masked
    ],
)
def test_plain_step_never_samples_a_special_token_while_reasoning(outputs, expected):
    logits = torch.zeros(1, 8)
    logits[0, EOS], logits[0, END], logits[0, 5] = 4.0, 3.0, 2.0
    runner = plain_step_runner(logits)
    runner._strict_thinking = _tracker()
    runner._strict_thinking.add("r0", [0, START])
    runner.requests["r0"].output_token_ids = outputs
    runner.input_batch.req_output_token_ids = [outputs]
    assert run_sample_tokens(runner).sampled_token_ids == [[expected]]


def test_stop_table_covers_all_excluded_ids():
    tracker = _tracker()
    tracker.add("r", [START])
    state = tracker.batch_state({"r": 0}, lambda _id: [], {})
    stop_ids, _ = min_tokens.build_stop_table(
        state, min_tokens.plain_rows(state, 0, 1), 1
    )
    assert set(stop_ids[0].tolist()) == {OTHER_SPECIAL, EOS, START, END}
