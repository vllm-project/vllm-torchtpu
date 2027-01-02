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
import inspect
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner.speculative_decoding_manager import (
    SpeculativeDecodingManager,
)
from vllm_torchtpu.spec_decode import draft_probs_store as store_module
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.draft_probs_store import (
    DraftProbsStore,
    SamplingDrafter,
    sampling_drafter,
)


@pytest.fixture(autouse=True)
def _host_draft_probs_ops(monkeypatch):
    def write(buffer, rows, start):
        buffer[int(start[0]) : int(start[0]) + rows.shape[0]] = rows

    monkeypatch.setattr(store_module, "write_draft_probs_rows", write)
    monkeypatch.setattr(
        store_module,
        "_gather_draft_probs",
        inspect.unwrap(store_module._gather_draft_probs),
    )


def _make_runner(max_num_reqs=8):
    runner = mock.MagicMock()
    runner.device = torch.device("cpu")
    runner.max_num_reqs = max_num_reqs
    runner._registered_h2d_sources = set()
    runner._unfenced_h2d_sources = []
    return runner


def _verify_md(draft_lengths, paddings=(8, 16)):
    runner = mock.MagicMock()
    runner.device = torch.device("cpu")
    runner.arange_np = np.arange(64, dtype=np.int32)
    runner.num_tokens_paddings = list(paddings)
    num_draft_tokens = np.asarray(draft_lengths, dtype=np.int32)
    cu_num_scheduled = np.cumsum(num_draft_tokens + 1, dtype=np.int32)
    runner.input_ids_cpu = torch.zeros(int(cu_num_scheduled[-1]), dtype=torch.int32)
    return SpeculativeDecodingManager(runner).get_spec_decode_metadata(
        num_draft_tokens, cu_num_scheduled, padded_num_reqs=len(draft_lengths)
    )


class _CustomSamplingDrafter:
    def __init__(self, probabilistic: bool):
        self.probabilistic = probabilistic

    def gather_draft_probs(
        self, req_ids, draft_lengths_cpu, segment_ids, group_indices
    ):
        return None

    def warmup_draft_probs(self, segment_ids, group_indices):
        return torch.zeros(1)

    def probabilistic_hbm_reserve_bytes(self) -> int:
        return 123


def test_sampling_drafter_protocol_and_helper():
    sampling = _CustomSamplingDrafter(probabilistic=True)
    greedy = _CustomSamplingDrafter(probabilistic=False)
    assert isinstance(sampling, SamplingDrafter)
    assert isinstance(greedy, SamplingDrafter)
    assert sampling_drafter(sampling) is sampling
    assert sampling_drafter(greedy) is None
    assert sampling_drafter(object.__new__(DFlashProposer)) is None
    assert sampling_drafter(SimpleNamespace(probabilistic=True)) is None
    assert sampling_drafter(None) is None


def test_two_tensor_store_write_record_gather_warmup_reset():
    K, top_k = 3, 4
    runner = _make_runner(max_num_reqs=6)
    store = DraftProbsStore(
        runner=runner,
        num_steps=K,
        max_rows=5,
        specs=(((top_k,), torch.int32), ((top_k,), torch.float32)),
    )
    assert store.buffer_rows == 11
    ids_buf, probs_buf = store.buffers()
    assert ids_buf.shape == (11, K, top_k) and ids_buf.dtype == torch.int32
    assert probs_buf.shape == (11, K, top_k) and probs_buf.dtype == torch.float32

    req_ids = [f"r{i}" for i in range(4)]
    c0_ids = torch.arange(4 * K * top_k, dtype=torch.int32).view(4, K, top_k)
    c0_probs = torch.arange(4 * K * top_k, dtype=torch.float32).view(4, K, top_k)
    c1_ids = (torch.arange(2 * K * top_k, dtype=torch.int32) + 100).view(2, K, top_k)
    c1_probs = (torch.arange(2 * K * top_k, dtype=torch.float32) + 100).view(
        2, K, top_k
    )

    store.record(
        SimpleNamespace(start_index=0, num_reqs=2),
        req_ids,
        (c0_ids, c0_probs),
        label="Test",
    )
    store.record(
        SimpleNamespace(start_index=2, num_reqs=1),
        req_ids,
        (c1_ids, c1_probs),
        label="Test",
    )
    assert store.request_rows == {"r0": 0, "r1": 1, "r2": 2}
    assert torch.equal(ids_buf[0:2], c0_ids[:2])
    assert torch.equal(probs_buf[0:2], c0_probs[:2])
    assert torch.equal(ids_buf[2:4], c1_ids)
    assert torch.equal(probs_buf[2:4], c1_probs)

    # One start-row upload per chunk (shared across both buffers).
    start_uploads = [host.tolist() for host, _ in runner._unfenced_h2d_sources]
    assert start_uploads == [[0], [2]]

    # Gather reuses one request_rows upload across both buffers.
    uploads_before = len(runner._unfenced_h2d_sources)
    md = _verify_md([2, 0, 3])
    gathered = store.gather(
        ["r2", "r0", "r1"], md.draft_lengths_cpu, md.segment_ids, md.group_indices
    )
    assert gathered is not None
    g_ids, g_probs = gathered
    assert g_ids.shape == (8, top_k) and g_ids.dtype == torch.int32
    assert g_probs.shape == (8, top_k) and g_probs.dtype == torch.float32
    rows, steps = [2, 2, 1, 1, 1], [0, 1, 0, 1, 2]
    assert torch.equal(g_ids[:5], ids_buf[rows, steps])
    assert torch.equal(g_probs[:5], probs_buf[rows, steps])
    assert torch.equal(g_ids[5:], ids_buf[0, 0].expand(3, top_k))
    assert torch.equal(g_probs[5:], probs_buf[0, 0].expand(3, top_k))
    ((table, _),) = runner._unfenced_h2d_sources[uploads_before:]
    assert table.tolist() == [2, 0, 1] + [0] * 4

    # Missing row, n > K, or zero drafts return None.
    assert store.gather(["r9"], np.array([1]), md.segment_ids, md.group_indices) is None
    assert (
        store.gather(["r0"], np.array([K + 1]), md.segment_ids, md.group_indices)
        is None
    )
    assert store.gather(["r0"], np.array([0]), md.segment_ids, md.group_indices) is None

    # Warmup gathers row 0 from every buffer.
    w_ids, w_probs = store.warmup(
        torch.zeros(4, dtype=torch.int64), torch.zeros(4, dtype=torch.int32)
    )
    assert w_ids.shape == (4, top_k) and torch.equal(
        w_ids, ids_buf[0, 0].expand(4, top_k)
    )
    assert w_probs.shape == (4, top_k) and torch.equal(
        w_probs, probs_buf[0, 0].expand(4, top_k)
    )

    # Reset clears the table and row cursor.
    store.reset()
    assert store.request_rows == {}
    assert store.next_row == 0
    assert store.gather(["r0"], np.array([1]), md.segment_ids, md.group_indices) is None


def test_store_record_warns_once_past_buffer():
    K, top_k = 3, 2
    runner = _make_runner(max_num_reqs=4)
    store = DraftProbsStore(
        runner=runner,
        num_steps=K,
        max_rows=5,
        specs=(((top_k,), torch.int32), ((top_k,), torch.float32)),
    )
    req_ids = [f"r{i}" for i in range(6)]
    chunk_ids = torch.ones((5, K, top_k), dtype=torch.int32)
    chunk_probs = torch.ones((5, K, top_k), dtype=torch.float32)
    with mock.patch.object(store_module, "logger") as log:
        for start_index, num_reqs in ((0, 4), (4, 1), (5, 1)):
            store.record(
                SimpleNamespace(start_index=start_index, num_reqs=num_reqs),
                req_ids,
                (chunk_ids, chunk_probs),
                label="Test",
            )
    log.warning_once.assert_called_once()
    assert store.request_rows == {f"r{i}": i for i in range(5)}


def test_store_rejects_mismatched_tensor_count():
    K, top_k = 3, 2
    runner = _make_runner(max_num_reqs=4)
    store = DraftProbsStore(
        runner=runner,
        num_steps=K,
        max_rows=2,
        specs=(((top_k,), torch.int32), ((top_k,), torch.float32)),
    )
    one_tensor = (torch.zeros((2, K, top_k), dtype=torch.int32),)
    with pytest.raises(ValueError, match="Expected 2 draft-probs tensors, got 1"):
        store.write(0, one_tensor)
    with pytest.raises(ValueError, match="Expected 2 draft-probs tensors, got 1"):
        store.record(
            SimpleNamespace(start_index=0, num_reqs=2),
            ["r0", "r1"],
            one_tensor,
            label="Test",
        )
    assert store.next_row == 0
    assert store.request_rows == {}
