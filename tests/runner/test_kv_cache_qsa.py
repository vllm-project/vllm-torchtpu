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
"""Tests for the runner side of sparse QSA indexer caches (kv_cache_qsa.py)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_torchtpu.runner import kv_cache_qsa
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager
from vllm_torchtpu.runner.kv_cache_qsa import (
    NO_RING_SLOT,
    QsaSideCacheOwner,
    QsaSideCaches,
    qsa_ring_size,
    qsa_side_caches,
)
from vllm_torchtpu.runner.min_tokens import MinTokensTracker
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner

INDEX_HEAD_DIM = 16
COMPRESS_RATIO = 4
MAX_NUM_REQS = 4


class _QsaLayer(torch.nn.Module):
    """What the runner needs of a sparse QSA layer, without a model import."""

    def __init__(self) -> None:
        super().__init__()
        self.index_head_dim = INDEX_HEAD_DIM
        self.compress_ratio = COMPRESS_RATIO
        self.index_pool: torch.Tensor | None = None
        self.raw_ring: torch.Tensor | None = None

    def bind_side_caches(self, *, index_pool=None, raw_ring=None) -> None:
        if index_pool is not None:
            self.index_pool = index_pool
        if raw_ring is not None:
            self.raw_ring = raw_ring


def _side_caches(
    num_layers: int = 2, max_num_reqs: int = MAX_NUM_REQS, num_spec: int = 0
) -> QsaSideCaches:
    return QsaSideCaches(
        [_QsaLayer() for _ in range(num_layers)],
        max_num_reqs=max_num_reqs,
        num_speculative_tokens=num_spec,
    )


def _ring_slots(
    side_caches: QsaSideCaches,
    batch_req_ids: list[str],
    *,
    start_index: int = 0,
    num_reqs: int | None = None,
    target_num_reqs: int = MAX_NUM_REQS,
) -> list[int]:
    """The ring slots `fill_ring_slots` writes for one chunk of the batch."""
    out = torch.zeros(target_num_reqs, dtype=torch.int32)
    if num_reqs is None:
        num_reqs = len(batch_req_ids) - start_index
    side_caches.fill_ring_slots(out, batch_req_ids, start_index, num_reqs)
    return out.tolist()


@pytest.mark.parametrize(
    ("compress_ratio", "num_spec", "expected"),
    [(4, 0, 4), (4, 1, 8), (4, 3, 8), (4, 4, 8), (4, 5, 12), (1, 0, 1), (1, 3, 4)],
)
def test_ring_size_is_the_smallest_multiple_covering_block_and_drafts(
    compress_ratio, num_spec, expected
):
    ring_size = qsa_ring_size(compress_ratio, num_spec)
    assert ring_size == expected
    assert ring_size % compress_ratio == 0
    assert ring_size - compress_ratio < compress_ratio + num_spec <= ring_size


@pytest.mark.parametrize(("num_spec", "ring_size"), [(None, 4), (3, 8)])
def test_for_runner_finds_sparse_qsa_layers_structurally(num_spec, ring_size):
    layers = [_QsaLayer(), _QsaLayer()]
    assert all(isinstance(layer, QsaSideCacheOwner) for layer in layers)
    runner = SimpleNamespace(
        model=torch.nn.Sequential(torch.nn.Linear(2, 2), *layers),
        max_num_reqs=MAX_NUM_REQS,
        speculative_config=(
            None if num_spec is None else SimpleNamespace(num_speculative_tokens=3)
        ),
    )
    side_caches = QsaSideCaches.for_runner(runner)
    assert side_caches is not None
    assert all(a is b for a, b in zip(side_caches.owners, layers, strict=True))
    assert side_caches.raw_ring_shape(layers[0]) == (
        MAX_NUM_REQS + 1,
        ring_size,
        INDEX_HEAD_DIM,
    )


def test_runner_without_sparse_qsa_layers_has_no_side_caches():
    # Only the model is read: nothing else is needed without sparse QSA.
    runner = SimpleNamespace(model=torch.nn.Linear(2, 2))
    assert QsaSideCaches.for_runner(runner) is None
    assert qsa_side_caches(runner) is None
    # A runner stand-in whose attributes are all mocks has none either.
    assert qsa_side_caches(MagicMock(spec=TPUModelRunner)) is None
    runner._qsa_side_caches = _side_caches()
    assert qsa_side_caches(runner) is runner._qsa_side_caches


@pytest.mark.parametrize(("num_spec", "ring_size"), [(0, 4), (3, 8)])
def test_allocate_raw_rings_binds_one_flushed_ring_per_layer(num_spec, ring_size):
    side_caches = _side_caches(num_spec=num_spec)
    with patch.object(kv_cache_qsa, "synchronize_tensors") as synchronize:
        side_caches.allocate_raw_rings(torch.device("cpu"))

    assert len(side_caches.raw_rings) == len(side_caches.owners)
    for owner, raw_ring in zip(side_caches.owners, side_caches.raw_rings, strict=True):
        assert owner.raw_ring is raw_ring
        # One slot per request, plus the allocator's unused null slot 0.
        assert raw_ring.shape == (MAX_NUM_REQS + 1, ring_size, INDEX_HEAD_DIM)
        assert raw_ring.dtype == torch.bfloat16
        assert not raw_ring.any()
    # PJRT only donates quiescent buffers, so the zero-fill is flushed.
    synchronize.assert_called_once_with(side_caches.raw_rings)


def test_cache_hit_alignment_must_be_a_multiple_of_the_compress_ratio():
    side_caches = _side_caches()
    side_caches.check_cache_hit_alignment(None)
    side_caches.check_cache_hit_alignment(4 * COMPRESS_RATIO)
    with pytest.raises(ValueError, match="multiple of compress_ratio=4"):
        side_caches.check_cache_hit_alignment(COMPRESS_RATIO + 2)


class TestRingSlots:
    """A wrong ring slot silently pools another request's raw keys."""

    def test_live_rows_get_distinct_slots_and_padding_gets_none(self):
        side_caches = _side_caches()
        slots = _ring_slots(side_caches, ["a", "b"])
        assert sorted(slots[:2]) == [1, 2]
        assert slots[2:] == [NO_RING_SLOT, NO_RING_SLOT]

    def test_slot_follows_the_request_through_reordering_and_chunking(self):
        side_caches = _side_caches()
        slot = dict(zip("abc", _ring_slots(side_caches, ["a", "b", "c"]), strict=False))
        # The batch is reordered, and a later chunk starts at row 1.
        assert _ring_slots(side_caches, ["c", "a", "b"])[:3] == [
            slot["c"],
            slot["a"],
            slot["b"],
        ]
        assert _ring_slots(side_caches, ["c", "a", "b"], start_index=1)[:2] == [
            slot["a"],
            slot["b"],
        ]

    def test_unscheduled_request_keeps_its_slot_at_full_capacity(self):
        side_caches = _side_caches(max_num_reqs=2)
        slot_a, slot_b = _ring_slots(side_caches, ["a", "b"], target_num_reqs=2)
        # "b" is live but not scheduled for a step: it keeps its slot.
        side_caches.release_stale({"a", "b"})
        assert _ring_slots(side_caches, ["a"], target_num_reqs=2) == [slot_a, -1]
        assert _ring_slots(side_caches, ["b", "a"], target_num_reqs=2) == [
            slot_b,
            slot_a,
        ]
        with pytest.raises(RuntimeError, match="RequestSlotAllocator is full"):
            _ring_slots(side_caches, ["c"], target_num_reqs=2)

    def test_released_slots_are_reused(self):
        side_caches = _side_caches(max_num_reqs=2)
        slot_a, slot_b = _ring_slots(side_caches, ["a", "b"], target_num_reqs=2)
        # "a" finished or was preempted; "b" is no longer live at all.
        side_caches.release(["a"])
        side_caches.release_stale(set())
        assert sorted(_ring_slots(side_caches, ["c", "d"], target_num_reqs=2)) == (
            sorted([slot_a, slot_b])
        )

    def test_idle_dp_rank_rows_get_no_slot(self):
        """An idle DP rank replays a peer's shape with an empty batch."""
        side_caches = _side_caches()
        assert _ring_slots(side_caches, [], num_reqs=MAX_NUM_REQS) == (
            [NO_RING_SLOT] * MAX_NUM_REQS
        )
        # No slot was consumed: every request still gets one.
        assert sorted(_ring_slots(side_caches, ["a", "b", "c", "d"])) == [1, 2, 3, 4]

    def test_partially_filled_batch_assigns_only_the_live_prefix(self):
        side_caches = _side_caches()
        slots = _ring_slots(side_caches, ["a"], num_reqs=MAX_NUM_REQS)
        assert slots[0] == 1
        assert slots[1:] == [NO_RING_SLOT] * (MAX_NUM_REQS - 1)


class TestRunnerRingIndices:
    """`TPUModelRunner` keeps each request's ring slot while it is live."""

    def _make_runner(self) -> MagicMock:
        runner = MagicMock(spec=TPUModelRunner)
        runner.device = torch.device("cpu")
        runner._qsa_side_caches = _side_caches()
        runner._unfenced_h2d_sources = []
        runner._free_h2d_sources = {}
        runner._registered_h2d_sources = set()
        runner.input_batch = MagicMock()
        runner._build_qsa_raw_ring_indices = (
            TPUModelRunner._build_qsa_raw_ring_indices.__get__(runner)
        )
        return runner

    def _set_batch(self, runner, req_ids, live_req_ids=None):
        runner.requests = {rid: object() for rid in live_req_ids or req_ids}
        runner.input_batch.req_ids = list(req_ids)

    def test_indices_are_staged_int32_with_unslotted_padding(self):
        runner = self._make_runner()
        self._set_batch(runner, ["a", "b"])
        indices = runner._build_qsa_raw_ring_indices(0, 2, MAX_NUM_REQS)
        assert indices.dtype == torch.int32
        assert indices.tolist()[2:] == [NO_RING_SLOT, NO_RING_SLOT]
        assert sorted(indices.tolist()[:2]) == [1, 2]
        # The host buffer stays alive until the next input-staging fence.
        assert len(runner._unfenced_h2d_sources) == 1

    def test_scheduling_gap_keeps_the_slot_and_a_dropped_request_frees_it(self):
        runner = self._make_runner()

        def slots(num_reqs: int) -> list[int]:
            indices = runner._build_qsa_raw_ring_indices(0, num_reqs, MAX_NUM_REQS)
            return indices.tolist()[:num_reqs]

        self._set_batch(runner, ["a", "b"])
        slot_a, slot_b = slots(2)
        # "b" is live but skipped this step, then scheduled again in row 0.
        self._set_batch(runner, ["a"], live_req_ids=["a", "b"])
        assert slots(1) == [slot_a]
        self._set_batch(runner, ["b", "a"])
        assert slots(2) == [slot_b, slot_a]
        # "b" left the runner without a finish or preemption notice.
        self._set_batch(runner, ["a", "c"])
        assert slots(2) == [slot_a, slot_b]

    @pytest.mark.parametrize("transition", ["finish", "preempt", "continue"])
    def test_update_states_releases_finished_and_preempted_requests(self, transition):
        runner = object.__new__(TPUModelRunner)
        runner._qsa_side_caches = _side_caches()
        slot_a, slot_b = _ring_slots(runner._qsa_side_caches, ["a", "b"])[:2]
        runner._min_tokens = MinTokensTracker()
        runner.requests = {"a": SimpleNamespace(), "b": SimpleNamespace()}
        runner._pre_async_results = None
        runner._install_spec_token_room_guard = lambda: None
        runner._mamba_state_pos = {}
        runner._mamba_offset_seeded = set()
        runner._mamba_slot_by_req_id = {}
        runner._free_mamba_slots = []
        output = SchedulerOutput.make_empty()
        output.finished_req_ids = {"a"} if transition == "finish" else set()
        output.preempted_req_ids = {"a"} if transition == "preempt" else None

        with patch.object(GPUModelRunner, "_update_states"):
            runner._update_states(output)

        # A released slot is the next one leased; "b" keeps its own.
        slots = _ring_slots(runner._qsa_side_caches, ["b", "c"])
        assert slots[0] == slot_b
        assert (slots[1] == slot_a) is (transition != "continue")


def test_kv_cache_manager_allocates_the_rings_with_the_kv_caches():
    runner = MagicMock(spec=TPUModelRunner)
    runner.device = torch.device("cpu")
    runner._qsa_side_caches = _side_caches()
    manager = KVCacheManager(runner)
    kv_cache_config = SimpleNamespace(cache_hit_alignment_tokens=COMPRESS_RATIO + 1)
    with pytest.raises(ValueError, match="multiple of compress_ratio"):
        manager._initialize_qsa_side_caches(kv_cache_config)
    assert runner._qsa_side_caches.raw_rings == []

    kv_cache_config.cache_hit_alignment_tokens = 4 * COMPRESS_RATIO
    with patch.object(kv_cache_qsa, "synchronize_tensors"):
        manager._initialize_qsa_side_caches(kv_cache_config)
    assert all(owner.raw_ring is not None for owner in runner._qsa_side_caches.owners)

    # A model without sparse QSA layers allocates nothing.
    runner._qsa_side_caches = None
    manager._initialize_qsa_side_caches(kv_cache_config)
