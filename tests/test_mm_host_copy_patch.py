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
"""The pooled host copies give the arena and the batch upstream's bytes."""

import hashlib
import inspect
from unittest import mock

import pytest
import torch
from vllm.distributed.device_communicators import shm_tensor_arena
from vllm.multimodal import inputs

from vllm_torchtpu import host_parallel
from vllm_torchtpu import mm_host_copy_patch as patch_mod

PINNED_SOURCE_HASHES = {
    "write_tensor": (
        "b68dfda05bea53ee9522e65519f14519d6a0c2cff2f393fc3717bd2b2e23afee"
    ),
    "_reduce_data": (
        "962c5b6c7dcfb6c39c8c269d8f3e0ed1bbc8592485861b929b3ea100fd8a39b6"
    ),
}


@pytest.mark.parametrize(
    ("name", "fn"),
    [
        ("write_tensor", patch_mod.UPSTREAM_WRITE_TENSOR),
        ("_reduce_data", patch_mod.UPSTREAM_FLAT_REDUCE_DATA),
    ],
)
def test_upstream_sources_unchanged(name, fn):
    """Fail when upstream changes what the pooled copies reproduce."""
    digest = hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()
    assert digest == PINNED_SOURCE_HASHES[name], (
        f"Upstream {name} has drifted; re-sync src/vllm_torchtpu/mm_host_copy_patch.py."
    )


def _batch(rows, dtype, contiguous=True):
    gen = torch.Generator().manual_seed(0)
    batch = [torch.randint(0, 256, (n, 1536), generator=gen).to(dtype) for n in rows]
    return batch if contiguous else [x.t().contiguous().t() for x in batch]


# Under the pool threshold, over it with items that end mid-chunk, and over it
# with an item upstream concatenates on its own (non-contiguous).
@pytest.mark.parametrize(
    ("rows", "contiguous"),
    [((5, 7), True), ((3001, 11, 9000), True), ((3001, 9000), False)],
)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16])
def test_pooled_copies_match_upstream(monkeypatch, rows, contiguous, dtype):
    """Entered through vLLM's own calls once the patch is installed."""
    batch = _batch(rows, dtype, contiguous)
    field = inputs.MultiModalFlatField(slices=[], dim=0)
    elems = [inputs.MultiModalFieldElem(data=x, field=field) for x in batch]
    # Restored after the test.
    monkeypatch.setattr(
        shm_tensor_arena.ShmTensorArena, "write_tensor", patch_mod.UPSTREAM_WRITE_TENSOR
    )
    monkeypatch.setattr(
        inputs.MultiModalFlatField, "_reduce_data", patch_mod.UPSTREAM_FLAT_REDUCE_DATA
    )
    want = field.reduce_data(elems)
    pooled = want.nbytes >= patch_mod.MIN_PARALLEL_BYTES
    patch_mod.patch_mm_host_copies()

    with mock.patch.object(
        host_parallel, "run_all", wraps=host_parallel.run_all
    ) as run_all:
        got = field.reduce_data(elems)
        assert got.dtype == want.dtype and torch.equal(got, want)
        assert run_all.called is (pooled and contiguous)
        run_all.reset_mock()
        # Upstream's write, then the installed one, each into its own one-slot
        # arena: two of the largest at once would not fit Docker's 64 MB /dev/shm.
        states = []
        for write in (
            patch_mod.UPSTREAM_WRITE_TENSOR,
            shm_tensor_arena.ShmTensorArena.write_tensor,
        ):
            arena = shm_tensor_arena.ShmTensorArena(
                n_reader=1, slot_bytes=want.nbytes, n_slots=1
            )
            idx = write(arena, want)
            slot, meta = arena._slot(idx, want.nbytes), arena._meta(idx)
            try:
                view = torch.frombuffer(slot, dtype=dtype).view(want.shape)
                # The slot is now written and unread, so the next write finds
                # no free slot.
                states.append(
                    (
                        idx,
                        torch.equal(view, want),
                        bytes(meta),
                        arena._next_slot,
                        write(arena, want),
                    )
                )
                del view
            finally:
                slot.release()
                meta.release()
            del arena
    assert states[0] == states[1]
    assert states[1][:2] == (0, True) and states[1][-1] is None
    assert run_all.call_count == pooled
