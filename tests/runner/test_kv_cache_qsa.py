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

import itertools
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.core.sched.output import SchedulerOutput

from tests.log_capture import captured_records
from tests.runner.runner_input_test_utils import attention_layer_mock
from tests.runner.test_kv_cache_manager import _build_mock_cpu_runner
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner import kv_cache_qsa
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager
from vllm_torchtpu.runner.kv_cache_qsa import (
    NO_RING_SLOT,
    QsaSideCacheOwner,
    QsaSideCaches,
    index_pool_shape,
    kv_pool_budget,
    qsa_ring_size,
    qsa_side_caches,
    reserve_qsa_side_cache_hbm,
)
from vllm_torchtpu.runner.min_tokens import MinTokensTracker
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner

INDEX_HEAD_DIM = 16
COMPRESS_RATIO = 4
MAX_NUM_REQS = 4
# Tokens of one KV page, and of one scheduler block of PAGE_SPLIT pages.
PAGE_SIZE = 4 * COMPRESS_RATIO
PAGE_SPLIT = 2
BLOCK_SIZE = PAGE_SPLIT * PAGE_SIZE
BF16_BYTES = torch.bfloat16.itemsize


class _QsaLayer(torch.nn.Module):
    """What the runner needs of a sparse QSA layer, without a model import."""

    def __init__(self, layer_index: int = 0) -> None:
        super().__init__()
        self.index_head_dim = INDEX_HEAD_DIM
        self.compress_ratio = COMPRESS_RATIO
        self.main_attn_layer_name = f"layers.{layer_index}.self_attn.attn"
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
        [_QsaLayer(layer_index) for layer_index in range(num_layers)],
        max_num_reqs=max_num_reqs,
        num_speculative_tokens=num_spec,
    )


def _main_pools(side_caches: QsaSideCaches, num_blocks: int) -> dict[str, torch.Tensor]:
    """A KV pool per layer: PAGE_SPLIT pages of PAGE_SIZE tokens per block."""
    return {
        owner.main_attn_layer_name: torch.zeros(num_blocks * PAGE_SPLIT, PAGE_SIZE, 2)
        for owner in side_caches.owners
    }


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


def test_for_runner_includes_draft_model_qsa_layer():
    target_layers = [_QsaLayer(0), _QsaLayer(1)]
    draft_layer = _QsaLayer(2)
    draft_layer.main_attn_layer_name = "mtp.layers.0.self_attn.attn"
    runner = SimpleNamespace(
        model=torch.nn.Sequential(torch.nn.Linear(2, 2), *target_layers),
        drafter=SimpleNamespace(draft_model=torch.nn.Sequential(draft_layer)),
        max_num_reqs=MAX_NUM_REQS,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    side_caches = QsaSideCaches.for_runner(runner)
    assert side_caches is not None
    expected = [*target_layers, draft_layer]
    assert all(a is b for a, b in zip(side_caches.owners, expected, strict=True))
    assert side_caches.raw_ring_shape(draft_layer) == (
        MAX_NUM_REQS + 1,
        8,
        INDEX_HEAD_DIM,
    )


def test_for_runner_deduplicates_shared_qsa_layer():
    shared_layer = _QsaLayer(0)
    draft_only = _QsaLayer(1)
    runner = SimpleNamespace(
        model=torch.nn.Sequential(shared_layer),
        drafter=SimpleNamespace(
            draft_model=torch.nn.Sequential(shared_layer, draft_only)
        ),
        max_num_reqs=MAX_NUM_REQS,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    side_caches = QsaSideCaches.for_runner(runner)
    assert side_caches is not None
    assert len(side_caches.owners) == 2
    assert side_caches.owners[0] is shared_layer
    assert side_caches.owners[1] is draft_only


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


def test_index_pool_has_one_page_of_paired_keys_per_main_pool_page():
    owner = _QsaLayer()
    num_pages = 6
    main_pool = torch.empty(num_pages, PAGE_SIZE, 3, 2, 8)
    blocks_per_page = PAGE_SIZE // COMPRESS_RATIO
    assert index_pool_shape(owner, main_pool) == (
        num_pages,
        blocks_per_page // 2,
        2,
        INDEX_HEAD_DIM,
    )


@pytest.mark.parametrize(
    "main_pool_shape",
    [
        (6, PAGE_SIZE + COMPRESS_RATIO, 2),  # an odd number of compressed keys
        (6, PAGE_SIZE + 1, 2),  # a page that splits a compressed key
        (6, COMPRESS_RATIO, 2),  # a single compressed key
        (0, PAGE_SIZE, 2),
        (6, 0, 2),
    ],
)
def test_index_pool_needs_main_pool_pages_of_whole_key_pairs(main_pool_shape):
    with pytest.raises(ValueError, match="page_size is a multiple of 8 tokens"):
        index_pool_shape(_QsaLayer(), torch.empty(main_pool_shape))


def test_allocate_index_pools_binds_one_flushed_pool_per_layer():
    side_caches = _side_caches()
    first, second = side_caches.owners
    # Each layer's index pool follows its own KV pool.
    kv_caches = {
        first.main_attn_layer_name: torch.zeros(6, PAGE_SIZE, 2),
        second.main_attn_layer_name: torch.zeros(10, 2 * PAGE_SIZE, 2),
        "layers.0.linear_attn": [torch.zeros(3)],
    }
    with patch.object(kv_cache_qsa, "synchronize_tensors") as synchronize:
        side_caches.allocate_index_pools(kv_caches, torch.device("cpu"))

    assert [tuple(pool.shape) for pool in side_caches.index_pools] == [
        (6, 2, 2, INDEX_HEAD_DIM),
        (10, 4, 2, INDEX_HEAD_DIM),
    ]
    for owner, pool in zip(side_caches.owners, side_caches.index_pools, strict=True):
        assert owner.index_pool is pool
        assert owner.raw_ring is None
        assert pool.dtype == torch.bfloat16
        assert not pool.any()
    # PJRT only donates quiescent buffers, so the zero-fill is flushed.
    synchronize.assert_called_once_with(side_caches.index_pools)

    kv_caches[first.main_attn_layer_name] = [torch.zeros(6, PAGE_SIZE, 2)]
    with pytest.raises(AssertionError, match="single-tensor KV pool"):
        side_caches.allocate_index_pools(kv_caches, torch.device("cpu"))


def test_side_cache_bytes_match_the_allocated_tensors():
    """The budget reserves exactly what the allocation takes."""
    side_caches = _side_caches(num_spec=3)
    num_blocks = 5
    with patch.object(kv_cache_qsa, "synchronize_tensors"):
        side_caches.allocate_raw_rings(torch.device("cpu"))
        side_caches.allocate_index_pools(
            _main_pools(side_caches, num_blocks), torch.device("cpu")
        )

    assert side_caches.raw_ring_bytes() == sum(r.nbytes for r in side_caches.raw_rings)
    block_sizes = {o.main_attn_layer_name: BLOCK_SIZE for o in side_caches.owners}
    index_block_bytes = side_caches.index_block_bytes(block_sizes)
    keys_per_block = BLOCK_SIZE // COMPRESS_RATIO
    assert index_block_bytes == (
        len(side_caches.owners) * keys_per_block * INDEX_HEAD_DIM * BF16_BYTES
    )
    assert num_blocks * index_block_bytes == sum(
        pool.nbytes for pool in side_caches.index_pools
    )


class TestKvPoolBudget:
    """The KV pool, the index pools and the raw rings share one budget."""

    @pytest.mark.parametrize(
        ("raw_ring_bytes", "main_block_bytes", "index_block_bytes"),
        list(itertools.product([0, 640], [4096, 1000], [0, 64, 96, 4096])),
    )
    def test_gives_the_largest_block_count_that_fits(
        self, raw_ring_bytes, main_block_bytes, index_block_bytes
    ):
        block_bytes = main_block_bytes + index_block_bytes
        for available in range(raw_ring_bytes + 1, raw_ring_bytes + 3 * block_bytes):
            budget = kv_pool_budget(
                available,
                raw_ring_bytes=raw_ring_bytes,
                main_block_bytes=main_block_bytes,
                index_block_bytes=index_block_bytes,
            )
            # vLLM's planner turns the budget into this many blocks.
            num_blocks = budget // main_block_bytes
            assert num_blocks * block_bytes + raw_ring_bytes <= available
            assert (num_blocks + 1) * block_bytes + raw_ring_bytes > available

    def test_without_side_caches_the_pool_takes_the_whole_budget(self):
        assert (
            kv_pool_budget(
                12345, raw_ring_bytes=0, main_block_bytes=100, index_block_bytes=0
            )
            == 12345
        )

    @pytest.mark.parametrize("available", [640, 100, 0, -5])
    def test_rings_that_leave_no_room_for_the_pool_are_rejected(self, available):
        with pytest.raises(ValueError, match="raw-key rings take 640 bytes"):
            kv_pool_budget(
                available,
                raw_ring_bytes=640,
                main_block_bytes=4096,
                index_block_bytes=64,
            )


class TestReserveSideCacheHbm:
    """`reserve_qsa_side_cache_hbm` with a given block plan; the test after
    this class runs it against vLLM's planner."""

    MAIN_BLOCK_BYTES = 4096

    def _runner(self, num_gpu_blocks_override=None) -> SimpleNamespace:
        return SimpleNamespace(
            _qsa_side_caches=_side_caches(),
            cache_config=SimpleNamespace(
                num_gpu_blocks_override=num_gpu_blocks_override
            ),
        )

    @staticmethod
    def _index_block_bytes(side_caches: QsaSideCaches) -> int:
        keys_per_block = BLOCK_SIZE // COMPRESS_RATIO
        return len(side_caches.owners) * keys_per_block * INDEX_HEAD_DIM * BF16_BYTES

    def _plan(self, runner):
        block_sizes = {
            owner.main_attn_layer_name: BLOCK_SIZE
            for owner in runner._qsa_side_caches.owners
        }
        return patch.object(
            kv_cache_qsa,
            "_scheduler_block_plan",
            return_value=(self.MAIN_BLOCK_BYTES, block_sizes),
        )

    def test_model_without_sparse_qsa_keeps_the_whole_budget(self):
        runner = MagicMock(spec=TPUModelRunner)
        assert reserve_qsa_side_cache_hbm(runner, 12345) == 12345
        # Nothing is planned or read for such a model.
        runner.get_kv_cache_spec.assert_not_called()

    def test_side_caches_come_out_of_the_budget(self):
        runner = self._runner()
        side_caches = runner._qsa_side_caches
        ring_bytes = side_caches.raw_ring_bytes()
        index_block_bytes = self._index_block_bytes(side_caches)
        num_blocks = 7
        # Room for exactly `num_blocks` blocks and their index pages.
        available = ring_bytes + num_blocks * (
            self.MAIN_BLOCK_BYTES + index_block_bytes
        )
        with self._plan(runner):
            budget = reserve_qsa_side_cache_hbm(runner, available)
            short = reserve_qsa_side_cache_hbm(runner, available - 1)
        assert budget // self.MAIN_BLOCK_BYTES == num_blocks
        assert short // self.MAIN_BLOCK_BYTES == num_blocks - 1

    def test_pinned_block_count_keeps_the_budget_and_says_so(self):
        runner = self._runner(num_gpu_blocks_override=1000)
        side_caches = runner._qsa_side_caches
        index_block_bytes = self._index_block_bytes(side_caches)
        with self._plan(runner), captured_records(kv_cache_qsa.logger) as records:
            assert reserve_qsa_side_cache_hbm(runner, 12345) == 12345
        (record,) = records
        message = record.getMessage()
        assert "num_gpu_blocks_override=1000" in message
        assert "on top of it" in message
        assert f"{1000 * index_block_bytes} bytes of index pools" in message
        assert f"{side_caches.raw_ring_bytes()} bytes of raw-key rings" in message


@pytest.mark.parametrize("unified", [False, True], ids=["per-layer", "unified"])
@pytest.mark.parametrize(
    ("spare_bytes", "pinned_blocks"),
    [(0, None), (-1, None), (0, 9)],
    ids=["exact_fit", "one_byte_short", "pinned"],
)
def test_side_caches_fit_the_kv_budget_at_the_planners_block_count(
    unified, spare_bytes, pinned_blocks
):
    """The KV pools, index pools and raw rings share the KV cache budget.

    vLLM's planner turns the reserved budget into a block count, and what the
    runner allocates for that count must fit in the original budget: a budget
    with room for exactly `fit_blocks` blocks gets them all, and one byte less
    gets one block less. A pinned block count keeps the budget: the side
    caches come on top of the pinned pool.
    """
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )

    fit_blocks = 6
    runner = _build_mock_cpu_runner(block_size=BLOCK_SIZE)
    runner._unified_kv_layout = unified
    runner._resolve_tpu_group_backend.return_value = PallasAttentionBackend
    runner.cache_config.num_gpu_blocks_override = pinned_blocks
    side_caches = _side_caches(max_num_reqs=runner.max_num_reqs)
    runner._qsa_side_caches = side_caches
    layers = {
        owner.main_attn_layer_name: attention_layer_mock(num_kv_heads=2, head_size=128)
        for owner in side_caches.owners
    }
    with (
        patch.object(
            TpuPlatform, "_find_non_ssm_backend", return_value=PallasAttentionBackend
        ),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config",
            return_value=layers,
        ),
    ):
        specs = runner.get_kv_cache_spec()
        # The planner's own numbers: a block takes one page of every layer.
        main_block_bytes = sum(spec.page_size_bytes for spec in specs.values())
        index_block_bytes = side_caches.index_block_bytes(
            {name: spec.block_size for name, spec in specs.items()}
        )
        ring_bytes = side_caches.raw_ring_bytes()
        available = (
            ring_bytes + fit_blocks * (main_block_bytes + index_block_bytes)
        ) + spare_bytes
        budget = reserve_qsa_side_cache_hbm(runner, available)
    groups = get_kv_cache_groups(runner.vllm_config, specs)
    config = get_kv_cache_config_from_groups(runner.vllm_config, groups, budget)
    runner.vllm_config.compilation_config.static_forward_context = {}
    runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
    runner.input_batch = SimpleNamespace(
        block_table=[
            SimpleNamespace(
                max_num_blocks_per_req=config.num_blocks,
                get_cpu_tensor=lambda: runner.block_table_cpu,
            )
            for _ in groups
        ]
    )
    with (
        patch.object(
            TpuPlatform, "_find_non_ssm_backend", return_value=PallasAttentionBackend
        ),
        patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as bind,
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
            return_value=False,
        ),
    ):
        runner.initialize_kv_cache(config)

    kv_pools = bind.call_args.args[0]
    for owner in side_caches.owners:
        main_pool = kv_pools[owner.main_attn_layer_name]
        assert owner.index_pool.shape == index_pool_shape(owner, main_pool)
        assert owner.raw_ring.shape == side_caches.raw_ring_shape(owner)
    # What is allocated is what the budget was split by.
    num_blocks = config.num_blocks
    assert sum(pool.nbytes for pool in kv_pools.values()) == (
        num_blocks * main_block_bytes
    )
    assert sum(pool.nbytes for pool in side_caches.index_pools) == (
        num_blocks * index_block_bytes
    )
    assert sum(ring.nbytes for ring in side_caches.raw_rings) == ring_bytes
    assert index_block_bytes > 0
    assert ring_bytes > 0
    if pinned_blocks is not None:
        assert budget == available
        assert num_blocks == pinned_blocks
        return
    assert num_blocks == fit_blocks - (1 if spare_bytes else 0)
    allocated = num_blocks * (main_block_bytes + index_block_bytes) + ring_bytes
    assert allocated <= available
    assert allocated + main_block_bytes + index_block_bytes > available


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


def test_kv_cache_manager_allocates_the_side_caches_with_the_kv_caches():
    runner = MagicMock(spec=TPUModelRunner)
    runner.device = torch.device("cpu")
    side_caches = runner._qsa_side_caches = _side_caches()
    kv_caches = _main_pools(side_caches, num_blocks=3)
    manager = KVCacheManager(runner)
    kv_cache_config = SimpleNamespace(cache_hit_alignment_tokens=COMPRESS_RATIO + 1)
    with pytest.raises(ValueError, match="multiple of compress_ratio"):
        manager._initialize_qsa_side_caches(kv_cache_config, kv_caches)
    assert side_caches.raw_rings == side_caches.index_pools == []

    kv_cache_config.cache_hit_alignment_tokens = 4 * COMPRESS_RATIO
    with patch.object(kv_cache_qsa, "synchronize_tensors"):
        manager._initialize_qsa_side_caches(kv_cache_config, kv_caches)
    for owner in side_caches.owners:
        assert owner.raw_ring is not None
        main_pool = kv_caches[owner.main_attn_layer_name]
        assert owner.index_pool.shape == index_pool_shape(owner, main_pool)

    # A model without sparse QSA layers allocates nothing.
    runner._qsa_side_caches = None
    manager._initialize_qsa_side_caches(kv_cache_config, kv_caches)
