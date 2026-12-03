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
import threading
import time

import torch

from vllm_torchtpu import envs, model_features
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState


class _SlowEvent:
    def __init__(self):
        self.calls = 0

    def synchronize(self):
        self.calls += 1
        time.sleep(0.05)


def test_serialized_wait_synchronizes_once_across_threads(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_TPU_SERIALIZE_COPY_WAIT", True, raising=False)
    event = _SlowEvent()
    state = AsyncTPUCopyState([torch.zeros(2)], [2], event)
    threads = [threading.Thread(target=state.wait) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert event.calls == 1 and state.completed


def _patch_pinned_cpu(monkeypatch):
    from vllm_torchtpu.runner import tpu_runner_async_output as mod

    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(pinned_token_copy=True),
    )
    monkeypatch.setattr(mod, "_pinned_free", {})
    real_empty = torch.empty
    monkeypatch.setattr(
        mod.torch, "empty", lambda *a, pin_memory=False, **k: real_empty(*a, **k)
    )

    class _Event:
        def record(self):
            pass

        def synchronize(self):
            pass

    monkeypatch.setattr(
        mod.torch, "tpu", type("T", (), {"Event": _Event}), raising=False
    )
    return mod


def test_pinned_copy_reuses_pool_and_copies_tokens_out(monkeypatch):
    mod = _patch_pinned_cpu(monkeypatch)
    states = []
    for step in range(mod._PINNED_RING + 2):
        src = torch.full((6,), step, dtype=torch.int32)
        state = mod.AsyncTPUCopyState.from_device_chunks([src], [4])
        state.wait()
        states.append((step, state.sampled_token_ids_cpu))
    # Sequential steps reuse a single pooled buffer; tokens read out stay intact.
    assert len(mod._pinned_free[((6,), torch.int32)]) == 1
    for step, tokens in states:
        assert tokens.tolist() == [step] * 4


def test_pinned_copy_handles_more_than_ring_chunks_in_one_step(monkeypatch):
    mod = _patch_pinned_cpu(monkeypatch)
    n_chunks = mod._PINNED_RING + 3
    srcs = [torch.full((6,), i, dtype=torch.int32) for i in range(n_chunks)]
    state = mod.AsyncTPUCopyState.from_device_chunks(srcs, [2] * n_chunks)
    state.wait()
    expected = [i for i in range(n_chunks) for _ in range(2)]
    assert state.sampled_token_ids_cpu.tolist() == expected
    assert len(mod._pinned_free[((6,), torch.int32)]) == mod._PINNED_RING


def test_pinned_copy_overlapping_steps_do_not_clobber_in_flight(monkeypatch):
    mod = _patch_pinned_cpu(monkeypatch)
    n_steps = mod._PINNED_RING + 2
    pending = [
        (
            step,
            mod.AsyncTPUCopyState.from_device_chunks(
                [torch.full((6,), step, dtype=torch.int32)], [4]
            ),
        )
        for step in range(n_steps)
    ]
    for step, state in pending:
        state.wait()
        assert state.sampled_token_ids_cpu.tolist() == [step] * 4
    assert len(mod._pinned_free[((6,), torch.int32)]) == mod._PINNED_RING
