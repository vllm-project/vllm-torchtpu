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
"""Unit test for TPURaidenOffloadingConnector.register_kv_caches.

The override canonicalizes the TPU unified KV pool itself instead of
delegating to OffloadingConnectorWorker.register_kv_caches, whose per-layer
canonicalization assumes GPU layouts (since vLLM v0.26.1rc0 a mamba layer
must be one flat int8 byte-tensor) and crashes on the TPU runner's hybrid
registration, where a mamba layer is a list of state tensors that are
strided views into shared pool tensors.

Runs on CPU tensors: the canonicalization is pure storage arithmetic.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

NUM_BLOCKS = 4


def _fake_connector(num_groups: int, offloaded_group_ids=None):
    """Connector stand-in with just the attributes the override touches."""
    captured: list = []
    if offloaded_group_ids is None:
        offloaded_group_ids = tuple(range(num_groups))
    worker = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            num_blocks=NUM_BLOCKS,
            kv_cache_groups=[object() for _ in range(num_groups)],
            hisparse_host_num_blocks=None,
            prefix_cacheable_group_ids=offloaded_group_ids,
        ),
        _init_worker=captured.append,
    )
    return SimpleNamespace(connector_worker=worker), captured


def test_register_kv_caches_canonicalizes_unified_pool():
    # Two pool allocations of 512 bytes each: 4 scheduler blocks x 128-byte
    # pages. Layer entries mimic the TPU unified layout: attention layers are
    # tensor views sharing pool0's storage; the mamba layer is a LIST of two
    # strided state views into pool1 (the second at a non-zero offset).
    pool0 = torch.zeros(8, 16, dtype=torch.float32)
    pool1 = torch.zeros(16, 8, dtype=torch.float32)
    kv_caches = {
        "model.layers.0.attn": pool0.view(4, 2, 16),
        "model.layers.1.attn": pool0.view(8, 4, 4),
        "model.layers.2.mamba": [pool1[:, :4], pool1[:, 4:]],
    }

    fake, captured = _fake_connector(num_groups=2)
    TPURaidenOffloadingConnector.register_kv_caches(fake, kv_caches)

    assert len(captured) == 1
    canonical = captured[0]

    # One canonical tensor per unique pool storage, in first-seen layer order.
    assert len(canonical.tensors) == 2
    for entry, pool in zip(canonical.tensors, (pool0, pool1)):
        assert entry.tensor.dtype == torch.int8
        assert entry.tensor.shape == (NUM_BLOCKS, 128)
        assert entry.page_size_bytes == 128
        assert (
            entry.tensor.untyped_storage().data_ptr()
            == pool.untyped_storage().data_ptr()
        )

    # The canonical view aliases the pool: bytes written through the pool
    # tensor are visible through the registered int8 view.
    pool1.view(torch.int8)[0, 0] = 42
    assert canonical.tensors[1].tensor[0, 0].item() == 42

    # One ref per canonical tensor for each KV cache group.
    assert len(canonical.group_data_refs) == 2
    for refs in canonical.group_data_refs:
        assert [(r.tensor_idx, r.page_size_bytes) for r in refs] == [(0, 128), (1, 128)]


def test_register_kv_caches_builds_refs_for_offloaded_groups_only():
    # vLLM pairs the refs with the offloaded groups only; a group that is not
    # prefix-cacheable (the DSv4 HCA compressor state) gets no ref list.
    pool = torch.zeros(8, 16, dtype=torch.float32)
    fake, captured = _fake_connector(num_groups=3, offloaded_group_ids=(0, 2))
    TPURaidenOffloadingConnector.register_kv_caches(fake, {"attn": pool})

    assert len(captured[0].group_data_refs) == 2


def test_register_kv_caches_ds_v4_alias_groups():
    """DSv4's overlay: SWA and compressor-state caches alias MLA arrays.

    What the Raiden worker consumes is `tensors`, so this pins the shape that
    matters: four layer entries -- one of them a (NoPE, RoPE) tuple, two of
    them aliases of arrays an earlier layer already bound -- collapse to three
    canonical arrays of three different page sizes, in first-seen order, each
    aliasing the model's own storage rather than copying it.
    """
    # uint8, [num_blocks, ...]: NoPE 256 B/page, RoPE 64 B/page,
    # indexer 128 B/page -- the shape family _initialize_ds_v4_kv_cache builds.
    nope = torch.zeros(NUM_BLOCKS, 8, 4, 8, dtype=torch.uint8)
    rope = torch.zeros(NUM_BLOCKS, 2, 4, 8, dtype=torch.uint8)
    indexer = torch.zeros(NUM_BLOCKS, 2, 4, 16, dtype=torch.uint8)

    kv_caches = {
        # A CSA layer binds a (NoPE, RoPE) pair under one block table.
        "csa.attn": (nope, rope),
        "csa.attn.indexer_k_cache": indexer,
        # The SWA cache overlays the CSA NoPE array.
        "swa.0.attn": nope,
        # The compressor state is written through its own KV layer's buffer.
        "csa.attn.compressor_state": nope,
    }

    # Groups: (CSA main + indexer), (SWA), (compressor state).
    fake, captured = _fake_connector(num_groups=3)
    TPURaidenOffloadingConnector.register_kv_caches(fake, kv_caches)

    canonical = captured[0]

    # Aliases collapse: four layer entries, three distinct arrays.
    assert len(canonical.tensors) == 3
    assert [t.page_size_bytes for t in canonical.tensors] == [256, 64, 128]


def test_register_kv_caches_layer_major_stack_rows():
    # TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: every layer binds the same
    # [L, NB * split, ...] stack; each row registers as its own block-major
    # array (not one storage viewed as [num_blocks, L * page], which would mix
    # the rows), next to an ordinary per-layer cache.
    stack = torch.zeros(3, NUM_BLOCKS * 2, 8, dtype=torch.uint8)  # 3 rows x 64 bytes
    plain = torch.zeros(NUM_BLOCKS, 16, dtype=torch.float32)  # 4 x 64 bytes
    kv_caches = {f"model.layers.{i}.attn": stack for i in range(3)}
    kv_caches["model.layers.0.drafter_like"] = plain
    fake, captured = _fake_connector(num_groups=1)
    # Raiden's raw transfer refuses a row view of a stack (it takes whole
    # block-major storages only): stacks offload through staging rows.
    fake._staging_blocks = 0
    with pytest.raises(RuntimeError, match="need staging rows"):
        TPURaidenOffloadingConnector.register_kv_caches(fake, kv_caches)

    fake, captured = _fake_connector(num_groups=1)
    fake._staging_blocks = 8
    staged = {}

    def _init_staging(pools, num_blocks):
        staged["pools"] = pools
        return SimpleNamespace(tensor=torch.zeros(num_blocks, 1, dtype=torch.int8), page_size_bytes=1)

    fake._init_staging = _init_staging
    TPURaidenOffloadingConnector.register_kv_caches(fake, kv_caches)
    assert len(captured[0].tensors) == 1  # Raiden sees only the staging rows
    assert len(staged["pools"]) == 1 + 3

    tensors = fake._pool_sync_tensors
    assert len(tensors) == 1 + 3
    assert tensors[0].untyped_storage().data_ptr() == plain.untyped_storage().data_ptr()
    for r, t in enumerate(tensors[1:]):
        entry = SimpleNamespace(tensor=t, page_size_bytes=t.shape[1])
        assert entry.tensor.dtype == torch.int8
        assert entry.tensor.shape == (NUM_BLOCKS, 16) and entry.page_size_bytes == 16
        # block b of row r is stack[r, 2 b : 2 b + 2] (the row's split = 2)
        stack[r, 2 * 3 + 1, 5] = 10 + r
        assert entry.tensor[3, 8 + 5].item() == 10 + r
        assert entry.tensor.untyped_storage().data_ptr() == stack.untyped_storage().data_ptr()
    assert [x.tensor_idx for x in captured[0].group_data_refs[0]] == [0]
