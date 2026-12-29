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
"""Unit tests for opt-in TPU_LOGITS_AG_CHUNK_ROWS."""

from __future__ import annotations

import pytest
import torch
from vllm.model_executor.layers import logits_processor as lp_mod

from vllm_torchtpu import envs, logits_ag_chunk


def test_default_off_and_install_noop(monkeypatch):
    assert envs.TPU_LOGITS_AG_CHUNK_ROWS == 0
    monkeypatch.setattr(envs, "TPU_LOGITS_AG_CHUNK_ROWS", 0)
    assert logits_ag_chunk.install_patch() is False


@pytest.mark.parametrize("rows", [64, 128, 130])
def test_chunked_gather_matches_reference_bitwise_with_ties_and_trim(monkeypatch, rows):
    tp_size = 8
    org_vocab = 240
    padded_vocab = 256
    shard_vocab = padded_vocab // tp_size
    gen = torch.Generator().manual_seed(17 + rows)
    shards = [
        torch.randn(rows, shard_vocab, generator=gen, dtype=torch.bfloat16)
        for _ in range(tp_size)
    ]
    # Inject exact ties across ranks and non-zero values in padded tail columns.
    shards[2][0, 3] = torch.tensor(1.5, dtype=torch.bfloat16)
    shards[5][0, 3] = torch.tensor(1.5, dtype=torch.bfloat16)
    shards[-1][:, -4:] = torch.tensor(9.0, dtype=torch.bfloat16)

    seen_shapes: list[tuple[int, int]] = []

    def fake_all_gather(t: torch.Tensor) -> torch.Tensor:
        seen_shapes.append(tuple(t.shape))
        # Match TP vocab gather across ranks using the same row slice of every shard.
        row_count = t.shape[0]
        # Identify slice offset by matching against shard 0.
        for start in range(0, rows, row_count):
            if torch.equal(t, shards[0][start : start + row_count]):
                return torch.cat([s[start : start + row_count] for s in shards], dim=-1)
        raise AssertionError(f"unexpected slice shape {tuple(t.shape)}")

    orig_gather = lp_mod.LogitsProcessor._gather_logits
    orig_ag = lp_mod.tensor_model_parallel_all_gather
    try:
        monkeypatch.setattr(lp_mod, "tensor_model_parallel_all_gather", fake_all_gather)
        proc = lp_mod.LogitsProcessor.__new__(lp_mod.LogitsProcessor)
        proc.use_all_gather = True
        proc.org_vocab_size = org_vocab
        proc.soft_cap = 30.0
        proc.scale = 0.5

        ref_gathered = proc._gather_logits(shards[0])
        ref_trimmed = ref_gathered[:, :org_vocab]
        ref_tokens = torch.argmax(ref_trimmed, dim=-1)

        seen_shapes.clear()
        monkeypatch.setattr(envs, "TPU_LOGITS_AG_CHUNK_ROWS", 64)
        assert logits_ag_chunk.install_patch() is True
        got_gathered = proc._gather_logits(shards[0])
        got_trimmed = got_gathered[:, :org_vocab]
        got_tokens = torch.argmax(got_trimmed, dim=-1)

        assert torch.equal(got_gathered, ref_gathered)
        assert torch.equal(got_trimmed, ref_trimmed)
        assert torch.equal(got_tokens, ref_tokens)
        if rows == 64:
            assert seen_shapes == [(64, shard_vocab)]
        elif rows == 128:
            assert seen_shapes == [(64, shard_vocab), (64, shard_vocab)]
        else:
            assert seen_shapes == [
                (64, shard_vocab),
                (64, shard_vocab),
                (2, shard_vocab),
            ]

        # Non-bf16 or chunk_rows=0 stays untouched.
        seen_shapes.clear()
        fp32_x = torch.randn(128, shard_vocab, dtype=torch.float32)
        orig_lp_ag = lp_mod.tensor_model_parallel_all_gather
        fp32_calls = []
        monkeypatch.setattr(
            lp_mod,
            "tensor_model_parallel_all_gather",
            lambda t: (fp32_calls.append(tuple(t.shape)) or t),
        )
        assert torch.equal(proc._gather_logits(fp32_x), fp32_x)
        assert fp32_calls == [(128, shard_vocab)]

        fp32_calls.clear()
        monkeypatch.setattr(envs, "TPU_LOGITS_AG_CHUNK_ROWS", 0)
        assert torch.equal(proc._gather_logits(shards[0]), shards[0])
        assert fp32_calls == [(rows, shard_vocab)]
        monkeypatch.setattr(lp_mod, "tensor_model_parallel_all_gather", orig_lp_ag)
    finally:
        lp_mod.LogitsProcessor._gather_logits = orig_gather
        lp_mod.tensor_model_parallel_all_gather = orig_ag
