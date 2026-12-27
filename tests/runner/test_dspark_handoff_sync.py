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
"""A DSpark PD producer's wait after the draft context: the whole device
by default, only the draft KV caches for a register-ahead pipeline."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _runner(names, context):
    runner = object.__new__(TPUModelRunner)
    runner.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=context)
    )
    runner.drafter = SimpleNamespace(_draft_attn_layer_names=set(names))
    return runner


def _context():
    return {
        "model.layers.60.self_attn.attn": SimpleNamespace(kv_cache=[torch.zeros(4)]),
        "draft.layers.0.attn": SimpleNamespace(kv_cache=[torch.ones(4)]),
    }


def test_default_keeps_the_whole_device_sync(monkeypatch):
    monkeypatch.setattr(tc, "_minimax_pipeline_registers_ahead", lambda _c: False)
    runner = _runner({"draft.layers.0.attn"}, _context())
    assert runner._dspark_handoff_sync_tensors() is None


def test_register_ahead_pipeline_waits_for_draft_caches_only(monkeypatch):
    monkeypatch.setattr(tc, "_minimax_pipeline_registers_ahead", lambda _c: True)
    context = _context()
    runner = _runner({"draft.layers.0.attn"}, context)
    (cache,) = runner._dspark_handoff_sync_tensors()
    assert cache is context["draft.layers.0.attn"].kv_cache[0]
    # Resolved once.
    monkeypatch.setattr(tc, "_minimax_pipeline_registers_ahead", lambda _c: False)
    assert runner._dspark_handoff_sync_tensors() == [cache]


@pytest.mark.parametrize("names", [set(), {"missing.attn"}])
def test_no_draft_cache_falls_back_to_the_whole_device(monkeypatch, names):
    monkeypatch.setattr(tc, "_minimax_pipeline_registers_ahead", lambda _c: True)
    runner = _runner(names, _context())
    assert runner._dspark_handoff_sync_tensors() is None


@pytest.mark.parametrize(
    ("rows", "ahead", "knob", "expected"),
    [
        (8192, True, True, True),
        (8192, True, False, False),
        (8192, False, True, False),
        (0, True, True, False),
    ],
)
def test_handoff_enqueue_only_needs_knob_ahead_and_packed_rows(
    monkeypatch, rows, ahead, knob, expected
):
    from vllm_torchtpu.platforms import pp_validation

    monkeypatch.setattr(tc, "pd_staging_rows", lambda _c: rows)
    monkeypatch.setattr(tc, "_minimax_pipeline_registers_ahead", lambda _c: ahead)
    monkeypatch.setattr(pp_validation, "pp_dspark_handoff_async", lambda _c: knob)
    runner = _runner(set(), _context())
    assert runner._dspark_handoff_enqueue_only() is expected
