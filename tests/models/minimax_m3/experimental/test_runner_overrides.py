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
"""MiniMaxM3Runner overrides keep the base runner's signatures, so the base
runner's call sites reach them unchanged."""

import inspect

import pytest

from vllm_torchtpu.models.minimax_m3.experimental.runner import MiniMaxM3Runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

OVERRIDES = [
    "_assemble_async_spec_substitution",
    "_build_padded_sampling_params",
    "_chunk_input_ids",
    "_init_speculative_decoding",
    "_install_spec_token_room_guard",
    "_precompile_compute_selected_logits",
    "_precompile_rejection_sampler",
    "_precompile_sample_from_logits",
    "_precompile_spec_logprobs",
    "_sample_spec_verify_chunk",
    "_spec_verify_chunk_logits",
    "_stage_block_tables",
    "load_model",
]


@pytest.mark.parametrize("name", OVERRIDES)
def test_override_keeps_base_signature(name):
    base = inspect.signature(getattr(TPUModelRunner, name))
    sub = inspect.signature(getattr(MiniMaxM3Runner, name))
    assert list(sub.parameters) == list(base.parameters)
    for p, q in zip(sub.parameters.values(), base.parameters.values()):
        assert (p.kind, p.default) == (q.kind, q.default), (name, p.name)


def test_sample_from_logits_wrapper_takes_base_arguments():
    base = list(inspect.signature(TPUModelRunner.sample_from_logits).parameters)
    sub = list(inspect.signature(MiniMaxM3Runner._sample_from_logits_top_k).parameters)
    assert sub[: len(base)] == base
    assert sub[len(base) :] == ["apply_top_k"]
