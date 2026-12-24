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

from vllm_torchtpu.multimodal import host_parallel
from vllm_torchtpu.multimodal import mm_host_copy_patch as patch_mod

PINNED_SOURCE_HASHES = {
    "write_tensor": (
        "b68dfda05bea53ee9522e65519f14519d6a0c2cff2f393fc3717bd2b2e23afee"
    ),
    "_reduce_data": (
        "aacb020fc65c22fb2cc535328d80518f1d30df48e0e78846d5b6d1b474efb9ec"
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
        f"Upstream {name} has drifted; re-sync "
        "src/vllm_torchtpu/multimodal/mm_host_copy_patch.py."
    )


def _items(*specs, contiguous=True):
    """One random CPU tensor per `(rows, cols, dtype)` spec."""
    gen = torch.Generator().manual_seed(0)
    items = [
        torch.randint(0, 256, (n, cols), generator=gen).to(dtype)
        for n, cols, dtype in specs
    ]
    return items if contiguous else [x.t().contiguous().t() for x in items]


def _leaves(x):
    return [x] if isinstance(x, torch.Tensor) else x


U8, BF16 = torch.uint8, torch.bfloat16
# (items, dim, pooled): only contiguous items of one dtype and row shape,
# concatenated on dim 0 and filling `MIN_PARALLEL_BYTES`, take the pool. The
# other batches over the threshold each break one of those conditions and must
# take upstream's path.
CASES = {
    "small-u8": (lambda: _items((5, 1536, U8), (7, 1536, U8)), 0, False),
    "small-bf16": (lambda: _items((5, 1536, BF16), (7, 1536, BF16)), 0, False),
    # Items that end mid-chunk.
    "mid-chunk-u8": (
        lambda: _items((3001, 1536, U8), (11, 1536, U8), (9000, 1536, U8)),
        0,
        True,
    ),
    "mid-chunk-bf16": (
        lambda: _items((3001, 1536, BF16), (11, 1536, BF16), (9000, 1536, BF16)),
        0,
        True,
    ),
    "non-contiguous": (
        lambda: _items((3001, 1536, BF16), (9000, 1536, BF16), contiguous=False),
        0,
        False,
    ),
    "dim-1": (lambda: _items((3001, 1536, BF16), (3001, 1536, BF16)), 1, False),
    "single-item": (lambda: _items((9000, 1536, BF16)), 0, False),
    "mixed-dtype": (lambda: _items((3001, 1536, BF16), (3001, 1536, U8)), 0, False),
    "row-shape": (lambda: _items((3001, 1536, BF16), (3001, 1024, BF16)), 0, False),
    "non-tensor": (lambda: [*_items((3001, 1536, BF16)), [torch.ones(3)]], 0, False),
}


@pytest.mark.parametrize(("items", "dim", "pooled"), CASES.values(), ids=CASES)
def test_pooled_copies_match_upstream(monkeypatch, items, dim, pooled):
    """Entered through vLLM's own calls once the patch is installed."""
    field = inputs.MultiModalFlatField(slices=[], dim=dim)
    elems = [inputs.MultiModalFieldElem(data=x, field=field) for x in items()]
    # Restored after the test.
    monkeypatch.setattr(
        shm_tensor_arena.ShmTensorArena, "write_tensor", patch_mod.UPSTREAM_WRITE_TENSOR
    )
    monkeypatch.setattr(
        inputs.MultiModalFlatField, "_reduce_data", patch_mod.UPSTREAM_FLAT_REDUCE_DATA
    )
    want = field.reduce_data(elems)
    patch_mod.patch_mm_host_copies()

    run_all = mock.Mock(wraps=host_parallel.run_all)
    monkeypatch.setattr(host_parallel, "run_all", run_all)
    upstream = mock.Mock(wraps=patch_mod.UPSTREAM_FLAT_REDUCE_DATA)
    monkeypatch.setattr(patch_mod, "UPSTREAM_FLAT_REDUCE_DATA", upstream)
    got = field.reduce_data(elems)
    assert type(got) is type(want) and len(_leaves(got)) == len(_leaves(want))
    for g, w in zip(_leaves(got), _leaves(want)):
        assert g.dtype == w.dtype and torch.equal(g, w)
    assert run_all.called is pooled
    assert upstream.called is not pooled
    if not isinstance(want, torch.Tensor):
        return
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
            view = torch.frombuffer(slot, dtype=want.dtype).view(want.shape)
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
    assert run_all.call_count == (want.nbytes >= patch_mod.MIN_PARALLEL_BYTES)
