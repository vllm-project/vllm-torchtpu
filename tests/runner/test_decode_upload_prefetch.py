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
"""Next-step position and seq_lens uploads prepared after a pure-decode step
(`TPUModelRunner.prefetch_decode_uploads` / `_take_prefetched_upload`)."""

from types import SimpleNamespace

import torch

from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _runner(positions, seq_lens, plan):
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        positions_cpu=torch.tensor(positions, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        _decode_prefetch_plan=plan,
        _h2d_prefetch=None,
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
    )
    runner._take_prefetched_upload = lambda slot, host: (
        TPUModelRunner._take_prefetched_upload(runner, slot, host)
    )
    return runner


def _prefetch(runner):
    TPUModelRunner.prefetch_decode_uploads(runner)


def test_next_decode_step_uses_the_prefetched_uploads():
    # 3 requests in a bucket of 4 tokens; seq_lens padded to 4 requests.
    runner = _runner([10, 20, 30, 7], [11, 21, 31, 0], (slice(0, 4), 4, 3))
    _prefetch(runner)
    assert runner._decode_prefetch_plan is None
    pos_dev = runner._h2d_prefetch["positions"][1]
    seq_dev = runner._h2d_prefetch["seq_lens"][1]
    # The host prepares the next step: every request one token further.
    runner.positions_cpu[:3] += 1
    runner.seq_lens_cpu[:3] += 1
    pos = runner._take_prefetched_upload("positions", runner.positions_cpu[0:4])
    seq = runner._take_prefetched_upload("seq_lens", runner.seq_lens_cpu[:4])
    assert pos is pos_dev and seq is seq_dev
    assert pos.tolist() == [11, 21, 31, 7]
    assert seq.tolist() == [12, 22, 32, 0]
    assert not runner._h2d_prefetch
    # The host sources stay alive until a later input-staging fence.
    assert len(runner._unfenced_h2d_sources) == 2


def test_a_different_next_step_uploads_its_own_values():
    runner = _runner([10, 20, 30, 7], [11, 21, 31, 0], (slice(0, 4), 4, 3))
    _prefetch(runner)
    pos_dev = runner._h2d_prefetch["positions"][1]
    # A request finished: the next step's values differ from the prediction.
    runner.positions_cpu[:] = torch.tensor([21, 31, 31, 7], dtype=torch.int32)
    pos = runner._take_prefetched_upload("positions", runner.positions_cpu[0:4])
    assert pos is not pos_dev
    assert pos.tolist() == [21, 31, 31, 7]


def test_no_plan_no_prefetch_and_stale_entries_dropped():
    runner = _runner([10, 20], [11, 21], (slice(0, 2), 2, 2))
    _prefetch(runner)
    assert set(runner._h2d_prefetch) == {"positions", "seq_lens"}
    # A step that was not single-chunk pure decode leaves no plan.
    _prefetch(runner)
    assert runner._h2d_prefetch is None
    pos = runner._take_prefetched_upload("positions", runner.positions_cpu[0:2])
    assert pos.tolist() == [10, 20]
