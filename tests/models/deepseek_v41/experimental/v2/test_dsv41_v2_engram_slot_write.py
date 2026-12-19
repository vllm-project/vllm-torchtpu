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
"""TPU_DEEPSEEK_V41_ENGRAM_INT32_SLOT_WRITE: same slots and cache contents."""

from types import SimpleNamespace

import jax
import numpy as np
import pytest
import torch

from vllm_torchtpu import model_features
from vllm_torchtpu.models.deepseek_v41.experimental.v2 import cache as v2_cache
from vllm_torchtpu.models.deepseek_v41.experimental.v2 import engram as v2_engram
from vllm_torchtpu.models.deepseek_v41.experimental.v2.attention import _cache_slots

REQS, TOKENS, PAGE, COLS, PAGES = 48, 288, 64, 64, 8192


def _metadata(device, live_tokens=TOKENS - 6):
    gen = torch.Generator().manual_seed(0)
    seq = torch.randint(PAGE, PAGE * COLS, (REQS,), generator=gen)
    positions = torch.cat([torch.arange(s - 6, s) for s in seq.tolist()]).int()
    qsl = torch.arange(0, TOKENS + 1, 6, dtype=torch.int32)
    qsl[-1] = live_tokens
    tables = torch.randperm(PAGES, generator=gen)[: REQS * COLS].int()
    metadata = SimpleNamespace(
        block_tables=tables.to(device),
        seq_lens=seq.int().to(device),
        query_start_loc=qsl.to(device),
    )
    return metadata, positions.to(device)


@pytest.mark.tpu_test
@pytest.mark.parametrize("onehot", [True, False])
def test_int32_slots_match_int64(device, monkeypatch, onehot):
    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(onehot_table_lookup=onehot),
    )
    metadata, positions = _metadata(device)
    kv_cache = torch.empty((PAGES, PAGE), dtype=torch.int8, device=device)
    ref = _cache_slots(kv_cache, metadata, positions)
    out = v2_engram.engram_cache_slots(kv_cache, metadata, positions)
    assert out.dtype == torch.int32
    assert torch.equal(out.cpu().long(), ref.cpu())
    assert (out.cpu()[-6:] == -1).all()


@pytest.mark.tpu_test
@pytest.mark.parametrize("tile_scatter", [False, True])
def test_int32_slot_write_matches_write_cache(
    device, monkeypatch, plan_features, tile_scatter
):
    if device.type != "tpu":
        pytest.skip("the cache write op runs on TPU")
    from vllm_torchtpu.models.vllm import vllm_model_wrapper_context

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("tp",))
    monkeypatch.setattr(
        vllm_model_wrapper_context,
        "get_vllm_model_wrapper_context",
        lambda: SimpleNamespace(mesh=mesh),
    )
    v2_cache.initialize_cache_ops()
    plan_features(TPU_DEEPSEEK_V41_ENGRAM_TILE_SCATTER=tile_scatter)
    metadata, positions = _metadata(device)
    kv_cache = torch.empty((PAGES, PAGE), dtype=torch.int8, device=device)
    gen = torch.Generator().manual_seed(1)
    token_map = torch.randint(0, 1 << 20, (4096,), generator=gen).int().to(device)
    input_ids = torch.randint(0, 4096, (TOKENS,), generator=gen).int().to(device)
    dead = (torch.rand(TOKENS, generator=gen) < 0.1).to(device)
    initial = torch.randint(0, 1 << 20, (PAGES * PAGE,), generator=gen).int()

    ref_cache = initial.to(device)
    slots = _cache_slots(kv_cache, metadata, positions)
    mapped = token_map[input_ids.long()].masked_fill(dead, v2_engram.upstream.DEAD_ID)
    v2_cache.write_cache(ref_cache, slots, mapped, slots >= 0)

    state = SimpleNamespace(token_map=token_map)
    new_cache = initial.to(device)
    slots32 = v2_engram.engram_cache_slots(kv_cache, metadata, positions)
    v2_engram.NgramHashState.write_token_ids(state, new_cache, slots32, input_ids, dead)
    assert torch.equal(new_cache.cpu(), ref_cache.cpu())
    assert not torch.equal(new_cache.cpu(), initial)


def test_live_token_mapping_matches_explicit_mask():
    # TPU_DEEPSEEK_V41_ENGRAM_MASKS_IN_HASH: the write derives the image-sentinel
    # dead mask from the ids; same mapped values as the eager mask.
    sentinel = v2_engram.common.IMAGE_SENTINEL_BASE_ID
    gen = torch.Generator().manual_seed(2)
    token_map = torch.randint(0, 1 << 20, (sentinel + 16,), generator=gen).int()
    input_ids = torch.randint(0, sentinel + 16, (TOKENS,), generator=gen).int()
    input_ids[::7] = sentinel
    dead_id = v2_engram.upstream.DEAD_ID
    given = v2_engram._mapped_token_ids(
        token_map, input_ids, input_ids == sentinel, dead_id
    )
    derived = v2_engram._mapped_live_token_ids(token_map, input_ids, sentinel, dead_id)
    assert torch.equal(given, derived)
    assert (derived[::7] == dead_id).all()
