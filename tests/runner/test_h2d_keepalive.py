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
"""Host-only tests of the runner's uploads from temporaries: none is uploaded
non_blocking outside the staged path (the spec-decode metadata's uploads,
whose index tensors later steps reuse, are staged too), and the runner's
cached uploads of temporaries are synchronous. The staged path's keep-alive
until the input-staging fence is tested in
tests/layers/core/test_attention_metadata.py.
"""

import pathlib
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.bounded_cache import BoundedCache
from vllm_torchtpu.runner.speculative_decoding_manager import (
    SpeculativeDecodingManager,
)
from vllm_torchtpu.runner.tpu_runner import (
    SUBTRACT_INDEX_CACHE_SIZE,
    TPUModelRunner,
    _rejected_count_indices,
)

SRC = (
    pathlib.Path(__file__).resolve().parents[2]
    / "src/vllm_torchtpu/runner/tpu_runner.py"
)


def test_no_non_blocking_upload_of_a_temporary_remains():
    root = SRC.parents[1]
    src = "".join(
        (root / f).read_text()
        for f in (
            "runner/tpu_runner.py",
            "runner/speculative_decoding_manager.py",
            "layers/core/attention_metadata.py",
        )
    )
    # Any device expression: self.device, device, self.runner.device, ...
    pat = re.compile(
        r"torch\.(?:tensor|from_numpy)\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)"
        r"\s*\.to\(\s*[^,()]+,\s*non_blocking=True",
        re.S,
    )
    assert not pat.findall(src)
    assert "- 1\n                ).to(self.device, non_blocking=True)" not in src
    assert (
        "reshape(-1).to(\n                runner.device, non_blocking=True" not in src
    )
    assert "unsqueeze(1).to(logits.device, non_blocking=True)" not in src


def test_rejected_count_indices_mark_each_requests_rows_and_are_cached():
    """Each request with a previous-step position gets it in its request row
    and in each of its token rows; the rest, padding included, get -1. A
    repeated layout returns the cached tensors; a full cache evicts the
    layout it stored first."""
    cache = BoundedCache(SUBTRACT_INDEX_CACHE_SIZE)
    cpu = torch.device("cpu")
    pairs = ((0, 2), (None, 3), (1, 1))
    seq_idx, pos_idx, mask = _rejected_count_indices(cache, cpu, pairs, 4, 8)
    assert seq_idx.tolist() == [0, -1, 1, -1]
    assert pos_idx.tolist() == [0, 0, -1, -1, -1, 1, -1, -1]
    assert mask.tolist() == [True, False, True]
    again = _rejected_count_indices(cache, cpu, pairs, 4, 8)
    assert again[0] is seq_idx and again[1] is pos_idx and again[2] is mask
    # Another padded size is another layout.
    assert _rejected_count_indices(cache, cpu, pairs, 4, 16)[1].tolist() == (
        [0, 0, -1, -1, -1, 1] + [-1] * 10
    )

    cache = BoundedCache(SUBTRACT_INDEX_CACHE_SIZE)
    for k in range(260):
        _rejected_count_indices(cache, cpu, ((k, 1),), 1, 1)
    assert len(cache) == SUBTRACT_INDEX_CACHE_SIZE == 256
    assert (1, 1, ((3, 1),)) not in cache
    assert (1, 1, ((4, 1),)) in cache and (1, 1, ((259, 1),)) in cache


def test_padded_sampling_params_pad_neutrally():
    """Rows past the active requests get temperature 1, no top-k and top-p 1;
    a top-k at or above the vocabulary is no top-k. The rows are copied
    synchronously (`test_no_non_blocking_upload_of_a_temporary_remains`)."""
    runner = SimpleNamespace(
        vocab_size=100,
        input_batch=SimpleNamespace(
            temperature_cpu_tensor=torch.tensor([0.5, 0.6, 0.7, 0.8]),
            top_k_cpu_tensor=torch.tensor([5, 100, 7, 8], dtype=torch.int32),
            top_p_cpu_tensor=torch.tensor([0.9, 0.95, 0.99, 1.0]),
        ),
    )
    logits = torch.zeros(4, 3, dtype=torch.float32)

    temps, top_k, top_p = TPUModelRunner._build_padded_sampling_params(
        runner, 1, 3, logits, padded_num_reqs=5
    )
    assert temps.flatten().tolist() == pytest.approx([0.6, 0.7, 1.0, 1.0, 1.0])
    assert top_k.flatten().tolist() == [0, 7, 0, 0, 0]
    assert top_p.flatten().tolist() == pytest.approx([0.95, 0.99, 1.0, 1.0, 1.0])
    assert [tuple(t.shape) for t in (temps, top_k, top_p)] == [(5, 1)] * 3
    assert [t.dtype for t in (temps, top_k, top_p)] == [
        torch.float32,
        torch.int32,
        torch.float32,
    ]

    # Without a size, one row per logits row.
    temps, _, _ = TPUModelRunner._build_padded_sampling_params(runner, 0, 4, logits)
    assert temps.flatten().tolist() == pytest.approx([0.5, 0.6, 0.7, 0.8])


def _staging_runner(input_ids):
    return SimpleNamespace(
        device=torch.device("cpu"),
        arange_np=np.arange(100, dtype=np.int32),
        num_tokens_paddings=[8, 16, 32, 64],
        input_ids_cpu=input_ids,
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
    )


@pytest.mark.parametrize("defer", [False, True])
def test_spec_decode_metadata_uploads_are_staged(defer):
    """Every host array the spec-decode metadata uploads is staged until the
    next input-staging fence: the 6 index tensors (cached for later steps) and
    the drafts, on the uncached and the cached path and when a deferred
    upload is made."""
    input_ids = torch.arange(1, 11, dtype=torch.int32)
    runner = _staging_runner(input_ids)
    manager = SpeculativeDecodingManager(runner)
    layout = (np.array([3, 2], dtype=np.int32), np.array([4, 7], dtype=np.int32), 4)

    fresh = manager.get_spec_decode_metadata(*layout, defer_draft_token_ids=defer)
    staged = [host for host, _ in runner._unfenced_h2d_sources]
    assert len(staged) == (6 if defer else 7)
    device_tensors = [
        fresh.draft_lengths,
        fresh.target_logits_indices,
        fresh.bonus_logits_indices,
        fresh.final_logits_indices,
        fresh.segment_ids,
        fresh.group_indices,
    ]
    if not defer:
        device_tensors.insert(0, fresh.draft_token_ids)
    for host, dev in zip(staged, device_tensors, strict=True):
        assert torch.equal(host, dev)

    runner._unfenced_h2d_sources.clear()
    manager.get_spec_decode_metadata(*layout, defer_draft_token_ids=defer)
    assert len(runner._unfenced_h2d_sources) == (0 if defer else 1)
    if defer:
        uploaded = fresh.upload_deferred_draft_token_ids(runner)
        assert len(runner._unfenced_h2d_sources) == 1
        assert torch.equal(runner._unfenced_h2d_sources[0][0], uploaded)
