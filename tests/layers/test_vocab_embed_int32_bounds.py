# SPDX-License-Identifier: Apache-2.0
"""The vocab-embedding patch masks int32 ids with int32 shard bounds: same
masked ids and mask as int64, and the embedding takes the int32 ids as is."""

import pytest
import torch
import vllm.model_executor.layers.vocab_parallel_embedding as vpe

import vllm_torchtpu


@pytest.fixture(scope="module")
def masked():
    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()
    assert vpe.VocabParallelEmbedding._tpu_vocab_parallel_embedding_patch
    return vpe.get_masked_input_and_mask


# (org_start, org_end, padding, added_start, added_end) for a 2-rank shard.
BOUNDS = [(0, 1000, 24, 4000, 4010), (1000, 2000, 24, 4010, 4020)]


@pytest.mark.parametrize("bounds", BOUNDS)
def test_int32_bounds_match_int64(masked, bounds):
    ids = torch.tensor([0, 5, 999, 1000, 1500, 1999, 2000, 4000, 4009, 4015, 4019])
    b32 = [torch.tensor(v, dtype=torch.int32) for v in bounds]
    b64 = [torch.tensor(v, dtype=torch.int64) for v in bounds]
    out32, mask32 = masked(ids.to(torch.int32), *b32)
    out64, mask64 = masked(ids.to(torch.int64), *b64)
    assert out32.dtype == torch.int32
    assert torch.equal(out32.long(), out64)
    assert torch.equal(mask32, mask64)
    # Python-int bounds (no buffers registered) give the same values too.
    out_int, mask_int = masked(ids.to(torch.int32), *bounds)
    assert torch.equal(out_int, out32) and torch.equal(mask_int, mask32)


def test_embedding_takes_int32_ids():
    weight = torch.randn(64, 8)
    ids = torch.tensor([[0, 3, 63], [7, 7, 1]])
    a = torch.nn.functional.embedding(ids.to(torch.int32), weight)
    b = torch.nn.functional.embedding(ids.long(), weight)
    assert torch.equal(a, b)
