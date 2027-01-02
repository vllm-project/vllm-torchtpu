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
from vllm.utils.math_utils import round_up
from vllm.v1.core.sched.output import SchedulerOutput

from tests.log_capture import captured_records
from tests.runner.runner_input_test_utils import (
    _make_runner,
    _scheduler_output,
    attention_layer_mock,
)
from tests.runner.test_kv_cache_manager import _build_mock_cpu_runner
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner import kv_cache_qsa
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager
from vllm_torchtpu.runner.kv_cache_qsa import (
    NO_RING_SLOT,
    QsaSideCacheOwner,
    QsaSideCaches,
    kv_pool_budget,
    qsa_side_caches,
    reserve_qsa_side_cache_hbm,
)
from vllm_torchtpu.runner.min_tokens import MinTokensTracker
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner

INDEX_HEAD_DIM = 16
COMPRESS_RATIO = 4
INDEX_PACKING = 2
MAX_NUM_REQS = 4
# Tokens of one KV page, and of one scheduler block of PAGE_SPLIT pages.
PAGE_SIZE = 4 * COMPRESS_RATIO
PAGE_SPLIT = 2
BLOCK_SIZE = PAGE_SPLIT * PAGE_SIZE
BF16_BYTES = torch.bfloat16.itemsize


class _QsaLayer(torch.nn.Module):
    """Test double implementing `QsaSideCacheOwner` without a model import."""

    def __init__(
        self,
        layer_index: int = 0,
        *,
        index_head_dim: int = INDEX_HEAD_DIM,
        compress_ratio: int = COMPRESS_RATIO,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.index_head_dim = index_head_dim
        self.compress_ratio = compress_ratio
        self.dtype = dtype
        self.main_attn_layer_name = f"layers.{layer_index}.self_attn.attn"
        self.index_pool: torch.Tensor | None = None
        self.raw_ring: torch.Tensor | None = None

    @property
    def cache_hit_alignment_divisor(self) -> int:
        return self.compress_ratio

    def index_pool_spec(
        self, main_pool_shape: tuple[int, ...]
    ) -> tuple[tuple[int, int, int, int], torch.dtype]:
        num_pages, page_size = main_pool_shape[:2]
        tokens_per_pair = self.compress_ratio * INDEX_PACKING
        if num_pages <= 0 or page_size <= 0 or page_size % tokens_per_pair:
            raise ValueError(
                f"page_size must be a positive multiple of {tokens_per_pair}"
            )
        return (
            (
                num_pages,
                page_size // tokens_per_pair,
                INDEX_PACKING,
                self.index_head_dim,
            ),
            self.dtype,
        )

    def index_bytes_per_block(self, block_size: int) -> int:
        return (
            (block_size // self.compress_ratio)
            * self.index_head_dim
            * self.dtype.itemsize
        )

    def raw_ring_spec(
        self, num_slots: int, num_speculative_tokens: int
    ) -> tuple[tuple[int, int, int], torch.dtype]:
        ring_size = round_up(
            self.compress_ratio + num_speculative_tokens, self.compress_ratio
        )
        return (num_slots, ring_size, self.index_head_dim), self.dtype

    def bind_side_caches(self, *, index_pool=None, raw_ring=None) -> None:
        if index_pool is not None:
            self.index_pool = index_pool
        if raw_ring is not None:
            self.raw_ring = raw_ring

    def unbind_side_caches(
        self, *, index_pool: bool = False, raw_ring: bool = False
    ) -> None:
        if index_pool:
            self.index_pool = None
        if raw_ring:
            self.raw_ring = None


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


@pytest.mark.parametrize(("num_spec", "ring_size"), [(None, 4), (3, 8)])
def test_for_runner_finds_sparse_qsa_layers_structurally(num_spec, ring_size):
    layers = [_QsaLayer(0), _QsaLayer(1)]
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
    assert side_caches.raw_ring_spec(layers[0]) == (
        (MAX_NUM_REQS, ring_size, INDEX_HEAD_DIM),
        torch.bfloat16,
    )
    assert side_caches.owns_any_layer(["layers.0.self_attn.attn", "other"])
    assert not side_caches.owns_any_layer(["other.0", "other.1"])


def test_side_caches_delegate_layout_and_dtype_to_owner():
    """`QsaSideCaches` does not hardcode QSA dtype, packing, or alignment."""
    owner = _QsaLayer(0, index_head_dim=8, compress_ratio=2, dtype=torch.float16)
    side_caches = QsaSideCaches([owner], max_num_reqs=3, num_speculative_tokens=1)
    kv_caches = {owner.main_attn_layer_name: torch.zeros(4, 8, 2)}
    with patch.object(kv_cache_qsa, "synchronize_tensors") as sync:
        side_caches.allocate_and_bind(kv_caches, torch.device("cpu"))
    assert owner.index_pool is not None and owner.raw_ring is not None
    assert owner.index_pool.shape == (4, 2, 2, 8)
    assert owner.index_pool.dtype == torch.float16
    assert owner.raw_ring.shape == (3, 4, 8)
    assert owner.raw_ring.dtype == torch.float16
    # Index pools and raw rings flush together in a single synchronization.
    sync.assert_called_once_with([owner.index_pool, owner.raw_ring])
    assert side_caches.raw_ring_bytes() == owner.raw_ring.nbytes
    side_caches.check_cache_hit_alignment(2)
    with pytest.raises(ValueError, match="multiple of 2"):
        side_caches.check_cache_hit_alignment(3)


@pytest.mark.parametrize("with_target_qsa", [True, False])
def test_load_model_discovers_qsa_after_loading_mtp(monkeypatch, with_target_qsa):
    """The draft owns an indexer even if the target has no sparse layer."""
    from tests.runner.test_model_hooks import patch_load_model_deps
    from vllm_torchtpu.layers.adapter import moe_routing_counts
    from vllm_torchtpu.runner import tpu_runner

    target = _QsaLayer(0) if with_target_qsa else torch.nn.Linear(2, 2)
    draft = _QsaLayer(1)
    drafter = SimpleNamespace(draft_model=None)
    patch_load_model_deps(monkeypatch, target, [])
    monkeypatch.setattr(tpu_runner.envs, "TPU_GREEDY_TOP_TOKENS", False)
    monkeypatch.setattr(moe_routing_counts, "setup", lambda *args: None)

    def load_draft():
        assert runner.model is target
        drafter.draft_model = draft

    runner = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="ToyQsaForCausalLM", quantization=None
        ),
        device_config=SimpleNamespace(),
        vllm_config=SimpleNamespace(additional_config={}),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        kv_cache_manager=SimpleNamespace(),
        max_num_reqs=MAX_NUM_REQS,
        load_config=None,
        mesh=None,
        lora_config=None,
        is_pooling_model=False,
        _pp_is_last=True,
        drafter=drafter,
        _is_async_drafter=True,
        _two_slot_ckpts=False,
        _async_drafter=drafter,
        _load_async_drafter=load_draft,
        _relayout_tables=lambda model: None,
        _get_sampling_generator=lambda: None,
        _resolve_bf16_moe_skip_policy=lambda: None,
        _prompt_logprobs_unsupported_reason=lambda: None,
        _init_token_lookback=lambda: None,
        _initialize_pallas_kernels=lambda: None,
        _install_model_all_reduce=lambda: None,
        _arm_hier_reduce_scatter=lambda: None,
        _update_num_xla_graphs=lambda case: None,
    )
    TPUModelRunner.load_model(runner)
    caches = qsa_side_caches(runner)
    assert caches is not None
    assert caches.owners == ([target, draft] if with_target_qsa else [draft])
    assert caches.raw_ring_spec(draft) == (
        (MAX_NUM_REQS, 8, INDEX_HEAD_DIM),
        torch.bfloat16,
    )


def test_mtp_budgets_and_binds_each_distinct_qsa_layer_once():
    target, draft = _QsaLayer(0), _QsaLayer(1)
    runner = SimpleNamespace(
        model=torch.nn.Sequential(target),
        max_num_reqs=MAX_NUM_REQS,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    caches = QsaSideCaches.for_runner(runner, torch.nn.Sequential(target, draft))
    assert caches is not None
    assert caches.owners == [target, draft]
    pools = _main_pools(caches, num_blocks=3)
    with patch.object(kv_cache_qsa, "synchronize_tensors"):
        caches.allocate_and_bind(pools, torch.device("cpu"))

    assert draft.index_pool is not target.index_pool
    assert draft.raw_ring is not target.raw_ring
    assert draft.raw_ring.shape == (MAX_NUM_REQS, 8, INDEX_HEAD_DIM)
    sizes = dict.fromkeys(pools, BLOCK_SIZE)
    assert 3 * caches.index_block_bytes(sizes) == (
        target.index_pool.nbytes + draft.index_pool.nbytes
    )
    assert caches.raw_ring_bytes() == target.raw_ring.nbytes + draft.raw_ring.nbytes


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
        # 0-based slots 0..max_num_reqs - 1, no dead slot 0.
        assert raw_ring.shape == (MAX_NUM_REQS, ring_size, INDEX_HEAD_DIM)
        assert raw_ring.dtype == torch.bfloat16
        assert not raw_ring.any()
    # PJRT only donates quiescent buffers, so the zero-fill is flushed.
    synchronize.assert_called_once_with(side_caches.raw_rings)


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


def test_allocate_index_pools_is_atomic_on_validation_failure():
    """A bad spec or missing layer on owner 1 must leave owner 0 untouched."""
    side_caches = _side_caches()
    first, second = side_caches.owners
    bad_shape_caches = {
        first.main_attn_layer_name: torch.zeros(6, PAGE_SIZE, 2),
        second.main_attn_layer_name: torch.zeros(6, PAGE_SIZE + 1, 2),
    }
    with (
        patch.object(kv_cache_qsa, "synchronize_tensors") as sync,
        pytest.raises(ValueError, match="positive multiple"),
    ):
        side_caches.allocate_index_pools(bad_shape_caches, torch.device("cpu"))
    assert side_caches.index_pools == []
    assert first.index_pool is None and second.index_pool is None
    sync.assert_not_called()

    missing_layer_caches = {first.main_attn_layer_name: torch.zeros(6, PAGE_SIZE, 2)}
    with (
        patch.object(kv_cache_qsa, "synchronize_tensors") as sync,
        pytest.raises(ValueError, match="no bound KV pool"),
    ):
        side_caches.allocate_index_pools(missing_layer_caches, torch.device("cpu"))
    assert side_caches.index_pools == []
    assert first.index_pool is None and second.index_pool is None
    sync.assert_not_called()


def test_allocate_and_bind_is_atomic_on_ring_spec_and_sync_faults():
    """A failure in raw_ring_spec or synchronize_tensors leaves zero dirty state."""
    side_caches = _side_caches()
    first, second = side_caches.owners
    kv_caches = _main_pools(side_caches, num_blocks=2)

    with (
        patch.object(second, "raw_ring_spec", side_effect=RuntimeError("ring fail")),
        patch.object(kv_cache_qsa, "synchronize_tensors") as sync,
        pytest.raises(RuntimeError, match="ring fail"),
    ):
        side_caches.allocate_and_bind(kv_caches, torch.device("cpu"))
    assert side_caches.index_pools == [] and side_caches.raw_rings == []
    assert first.index_pool is None and first.raw_ring is None
    assert second.index_pool is None and second.raw_ring is None
    sync.assert_not_called()

    with (
        patch.object(
            kv_cache_qsa, "synchronize_tensors", side_effect=RuntimeError("sync fail")
        ),
        pytest.raises(RuntimeError, match="sync fail"),
    ):
        side_caches.allocate_and_bind(kv_caches, torch.device("cpu"))
    assert side_caches.index_pools == [] and side_caches.raw_rings == []
    assert first.index_pool is None and first.raw_ring is None
    assert second.index_pool is None and second.raw_ring is None


def test_allocate_and_bind_rolls_back_earlier_owners_when_bind_fails():
    """A bind failure on owner 1 rolls back owner 0 on both initial and re-bind."""
    side_caches = _side_caches()
    first, second = side_caches.owners
    kv_caches = _main_pools(side_caches, num_blocks=2)

    with (
        patch.object(kv_cache_qsa, "synchronize_tensors"),
        patch.object(second, "bind_side_caches", side_effect=RuntimeError("bind fail")),
        pytest.raises(RuntimeError, match="bind fail"),
    ):
        side_caches.allocate_and_bind(kv_caches, torch.device("cpu"))
    assert side_caches.index_pools == [] and side_caches.raw_rings == []
    assert first.index_pool is None and first.raw_ring is None
    assert second.index_pool is None and second.raw_ring is None

    # After a successful bind, a failing re-bind restores the prior tensors.
    with patch.object(kv_cache_qsa, "synchronize_tensors"):
        side_caches.allocate_and_bind(kv_caches, torch.device("cpu"))
    old_pools = list(side_caches.index_pools)
    old_rings = list(side_caches.raw_rings)
    with (
        patch.object(kv_cache_qsa, "synchronize_tensors"),
        patch.object(
            second, "bind_side_caches", side_effect=RuntimeError("rebind fail")
        ),
        pytest.raises(RuntimeError, match="rebind fail"),
    ):
        side_caches.allocate_and_bind(
            _main_pools(side_caches, num_blocks=3), torch.device("cpu")
        )
    assert side_caches.index_pools == old_pools
    assert side_caches.raw_rings == old_rings
    assert first.index_pool is old_pools[0] and first.raw_ring is old_rings[0]
    assert second.index_pool is old_pools[1] and second.raw_ring is old_rings[1]


def test_index_block_bytes_rejects_missing_layer_in_block_plan():
    side_caches = _side_caches()
    first = side_caches.owners[0]
    with pytest.raises(ValueError, match="missing from the KV cache block plan"):
        side_caches.index_block_bytes({first.main_attn_layer_name: BLOCK_SIZE})


def test_side_cache_bytes_match_the_allocated_tensors():
    """The budget reserves exactly what the allocation takes."""
    side_caches = _side_caches(num_spec=3)
    num_blocks = 5
    with patch.object(kv_cache_qsa, "synchronize_tensors"):
        side_caches.allocate_and_bind(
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

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            (
                {"raw_ring_bytes": 0, "main_block_bytes": 0, "index_block_bytes": 0},
                "main_block_bytes must be positive",
            ),
            (
                {"raw_ring_bytes": 0, "main_block_bytes": -1, "index_block_bytes": 0},
                "main_block_bytes must be positive",
            ),
            (
                {"raw_ring_bytes": 0, "main_block_bytes": 64, "index_block_bytes": -1},
                "non-negative",
            ),
            (
                {"raw_ring_bytes": -1, "main_block_bytes": 64, "index_block_bytes": 0},
                "non-negative",
            ),
        ],
    )
    def test_invalid_block_or_ring_sizes_are_rejected(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            kv_pool_budget(1024, **kwargs)


class TestReserveSideCacheHbm:
    """`reserve_qsa_side_cache_hbm` with a given block plan; the tests after
    this class run it against vLLM's planner."""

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
        with (
            self._plan(runner) as mock_plan,
            captured_records(kv_cache_qsa.logger) as records,
        ):
            assert reserve_qsa_side_cache_hbm(runner, 12345) == 12345
        # Pinned counts skip the 1-block probe for main_block_bytes.
        assert mock_plan.call_args.kwargs["need_main_block_bytes"] is False
        (record,) = records
        message = record.getMessage()
        assert "num_gpu_blocks_override=1000" in message
        assert "on top of it" in message
        assert f"{1000 * index_block_bytes} bytes of index pools" in message
        assert f"{side_caches.raw_ring_bytes()} bytes of raw-key rings" in message


def test_finalize_kv_cache_budget_reuses_cached_kv_cache_spec():
    """`finalize_kv_cache_budget` must not re-enter `runner.get_kv_cache_spec()`."""
    runner = _build_mock_cpu_runner(block_size=BLOCK_SIZE)
    runner._unified_kv_layout = True
    runner._resolve_tpu_group_backend.return_value = PallasAttentionBackend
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
    assert runner.kv_cache_manager._last_kv_cache_spec == specs

    with patch.object(
        runner, "get_kv_cache_spec", side_effect=AssertionError("re-entered!")
    ):
        available = 64 * 1024 * 1024
        budget = runner.kv_cache_manager.finalize_kv_cache_budget(available)
    assert 0 < budget < available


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
        budget = runner.kv_cache_manager.finalize_kv_cache_budget(available)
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
        assert (owner.index_pool.shape, owner.index_pool.dtype) == (
            owner.index_pool_spec(tuple(main_pool.shape))
        )
        assert (owner.raw_ring.shape, owner.raw_ring.dtype) == (
            side_caches.raw_ring_spec(owner)
        )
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


@pytest.mark.parametrize("num_spec", [0, 3])
def test_hybrid_mamba_qsa_mtp_budget_matches_materialized_allocation(num_spec):
    """End-to-end CPU hybrid planner + materializer + QSA side-cache bytes.

    Verifies that a hybrid Mamba + QSA (+ optional MTP) KVCacheConfig's
    actual materialized unified pool bytes plus allocated QSA index pools and
    raw-key rings match the reserved HBM budget exactly.
    """
    from vllm.v1.core.kv_cache_planning import (
        DefaultKVCacheConfigBuilder,
        get_kv_cache_config_from_groups,
    )
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    from tests.models.qwen4_exp.test_qwen4_exp import (
        _hybrid_kv_specs,
        _kv_grouping_vllm_config,
    )
    from vllm_torchtpu.kv_cache_materializer import materialize_kv_cache_tensors

    # FP8 attention page matching `_hybrid_kv_specs` (1 kv head, head_size=256).
    page_tokens = 16
    block_size = 32  # 2 kernel pages per scheduler block.
    page_bytes = PallasAttentionBackend.get_kv_cache_page_size_bytes(
        block_size, 1, 256, torch.float8_e4m3fn
    )
    config = _kv_grouping_vllm_config(num_spec=num_spec)
    num_draft = int(num_spec > 0)
    num_attn = 4 + num_draft
    specs = _hybrid_kv_specs(
        num_mamba=8,
        num_attn=num_attn,
        num_draft_attn=num_draft,
        block_size=block_size,
        page_size_padded=page_bytes,
        num_spec=num_spec,
    )
    caches = _side_caches(num_layers=num_attn, num_spec=num_spec)
    attn_names = [
        name for name, spec in specs.items() if isinstance(spec, FullAttentionSpec)
    ]
    for layer, name in zip(caches.owners, attn_names, strict=True):
        layer.main_attn_layer_name = name
        layer.index_head_dim = 64
    runner = SimpleNamespace(
        vllm_config=config,
        cache_config=config.cache_config,
        get_kv_cache_spec=lambda: dict(specs),
        _qsa_side_caches=caches,
    )
    available = 8 * 1024 * 1024
    budget = reserve_qsa_side_cache_hbm(runner, available)
    groups = DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, dict(specs))
    plan = get_kv_cache_config_from_groups(config, groups, budget)
    assert any(set(group.layer_names) == set(attn_names) for group in groups)

    attn_groups = [
        [
            SimpleNamespace(
                backend=PallasAttentionBackend,
                kv_cache_spec=group.kv_cache_spec,
                layer_names=list(group.layer_names),
                kv_cache_group_id=gid,
            )
        ]
        for gid, group in enumerate(plan.kv_cache_groups)
    ]
    materialized = materialize_kv_cache_tensors(
        kv_cache_config=plan,
        attn_groups=attn_groups,
        kernel_block_sizes=[page_tokens] * len(plan.kv_cache_groups),
        device=torch.device("cpu"),
        cache_dtype=torch.float8_e4m3fn,
        block_major=False,
    )
    with patch.object(kv_cache_qsa, "synchronize_tensors"):
        caches.allocate_and_bind(materialized.kv_caches, torch.device("cpu"))

    main_allocated = sum(raw.nbytes for raw in materialized.raw_tensors)
    index_allocated = sum(pool.nbytes for pool in caches.index_pools)
    ring_allocated = sum(ring.nbytes for ring in caches.raw_rings)
    index_bytes_per_block = num_attn * (block_size // 4) * 64 * BF16_BYTES
    assert index_allocated == plan.num_blocks * index_bytes_per_block
    assert ring_allocated == caches.raw_ring_bytes()
    total_allocated = main_allocated + index_allocated + ring_allocated
    main_block_bytes = main_allocated // plan.num_blocks
    assert total_allocated <= available
    assert total_allocated + main_block_bytes + index_bytes_per_block > available


def test_cache_hit_alignment_must_be_a_multiple_of_the_compress_ratio():
    side_caches = _side_caches()
    side_caches.check_cache_hit_alignment(None)
    side_caches.check_cache_hit_alignment(4 * COMPRESS_RATIO)
    with pytest.raises(ValueError, match="multiple of 4"):
        side_caches.check_cache_hit_alignment(COMPRESS_RATIO + 2)


class TestRingSlots:
    """A wrong ring slot silently pools another request's raw keys."""

    def test_live_rows_get_distinct_zero_based_slots_and_padding_gets_none(self):
        side_caches = _side_caches()
        slots = _ring_slots(side_caches, ["a", "b"])
        assert sorted(slots[:2]) == [0, 1]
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
        assert sorted(_ring_slots(side_caches, ["a", "b", "c", "d"])) == [0, 1, 2, 3]

    def test_partially_filled_batch_assigns_only_the_live_prefix(self):
        side_caches = _side_caches()
        slots = _ring_slots(side_caches, ["a"], num_reqs=MAX_NUM_REQS)
        assert slots[0] == 0
        assert slots[1:] == [NO_RING_SLOT] * (MAX_NUM_REQS - 1)

    def test_fill_ring_slots_rejects_invalid_inputs_without_leaking_slots(self):
        side_caches = _side_caches(max_num_reqs=2)
        short_out = torch.full((1,), 7, dtype=torch.int32)
        with pytest.raises(ValueError, match="cannot hold 2 live requests"):
            side_caches.fill_ring_slots(short_out, ["a", "b"], 0, 2)
        assert short_out.tolist() == [7]
        assert not side_caches._slots.allocated_req_ids()

        with pytest.raises(ValueError, match="1-D int32"):
            side_caches.fill_ring_slots(torch.zeros(2, dtype=torch.int64), ["a"], 0, 1)
        with pytest.raises(ValueError, match="non-negative"):
            side_caches.fill_ring_slots(torch.zeros(2, dtype=torch.int32), ["a"], -1, 1)
        with pytest.raises(ValueError, match="non-negative"):
            side_caches.fill_ring_slots(torch.zeros(2, dtype=torch.int32), ["a"], 0, -1)
        out = torch.full((2,), 9, dtype=torch.int32)
        with pytest.raises(ValueError, match="Missing request ID"):
            side_caches.fill_ring_slots(out, ["a", None], 0, 2)
        assert out.tolist() == [9, 9]
        assert not side_caches._slots.allocated_req_ids()

    def test_fill_ring_slots_rolls_back_partial_leases_when_allocator_full(self):
        side_caches = _side_caches(max_num_reqs=2)
        (slot_a,) = _ring_slots(side_caches, ["a"], target_num_reqs=1)
        out = torch.full((2,), 5, dtype=torch.int32)
        with pytest.raises(RuntimeError, match="RequestSlotAllocator is full"):
            side_caches.fill_ring_slots(out, ["b", "c"], 0, 2)
        # "b" was rolled back so the remaining free slot is still available.
        assert out.tolist() == [5, 5]
        assert set(side_caches._slots.allocated_req_ids()) == {"a"}
        assert _ring_slots(side_caches, ["a", "d"], target_num_reqs=2) == [
            slot_a,
            1 - slot_a,
        ]

    def test_draft_ring_indices_validates_presence_shape_and_dtype(self):
        side_caches = _side_caches(max_num_reqs=4)
        valid = torch.tensor([0, -1, -1, -1], dtype=torch.int32)
        assert (
            side_caches.draft_ring_indices(
                SimpleNamespace(qsa_raw_ring_indices=valid), 4
            )
            is valid
        )
        for bad in (
            None,
            torch.tensor([0, -1], dtype=torch.int32),
            torch.tensor([0, -1, -1, -1], dtype=torch.int64),
        ):
            with pytest.raises(ValueError, match="int32 ring slot per padded row"):
                side_caches.draft_ring_indices(
                    SimpleNamespace(qsa_raw_ring_indices=bad), 4
                )


class TestRunnerRingIndices:
    """`QsaSideCaches` and `TPUModelRunner` keep each request's ring slot live."""

    def _make_runner(self) -> MagicMock:
        runner = MagicMock(spec=TPUModelRunner)
        runner.device = torch.device("cpu")
        runner._qsa_side_caches = _side_caches()
        runner._unfenced_h2d_sources = []
        runner._free_h2d_sources = {}
        runner._registered_h2d_sources = set()
        runner.input_batch = MagicMock()
        return runner

    def _set_batch(self, runner, req_ids, live_req_ids=None):
        runner.requests = {rid: object() for rid in live_req_ids or req_ids}
        runner.input_batch.req_ids = list(req_ids)

    def test_indices_are_staged_int32_with_unslotted_padding(self):
        runner = self._make_runner()
        self._set_batch(runner, ["a", "b"])
        indices = runner._qsa_side_caches.build_chunk_ring_indices(
            runner, 0, 2, MAX_NUM_REQS
        )
        assert indices.dtype == torch.int32
        assert indices.tolist()[2:] == [NO_RING_SLOT, NO_RING_SLOT]
        assert sorted(indices.tolist()[:2]) == [0, 1]
        # The host buffer stays alive until the next input-staging fence.
        assert len(runner._unfenced_h2d_sources) == 1

    def test_dummy_indices_are_staged_all_no_ring_slot(self):
        runner = self._make_runner()
        indices = runner._qsa_side_caches.build_dummy_ring_indices(runner, MAX_NUM_REQS)
        assert indices.dtype == torch.int32
        assert indices.tolist() == [NO_RING_SLOT] * MAX_NUM_REQS
        assert len(runner._unfenced_h2d_sources) == 1

    def test_scheduling_gap_keeps_the_slot_and_a_dropped_request_frees_it(self):
        runner = self._make_runner()

        def slots(num_reqs: int) -> list[int]:
            indices = runner._qsa_side_caches.build_chunk_ring_indices(
                runner, 0, num_reqs, MAX_NUM_REQS
            )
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

    def _upload_as_device_copies(self, monkeypatch) -> list[torch.Tensor]:
        """Uploads return a copy, as on a real device; returns the copies made."""
        uploads: list[torch.Tensor] = []
        real_stage = kv_cache_qsa.stage_h2d_upload

        def stage(runner, host):
            real_stage(runner, host)
            uploads.append(host.clone())
            return uploads[-1]

        monkeypatch.setattr(kv_cache_qsa, "stage_h2d_upload", stage)
        return uploads

    def test_unchanged_batch_reuses_the_uploaded_indices(self, monkeypatch):
        runner = self._make_runner()
        uploads = self._upload_as_device_copies(monkeypatch)
        side_caches = runner._qsa_side_caches
        self._set_batch(runner, ["a", "b"])
        first = side_caches.build_chunk_ring_indices(runner, 0, 2, MAX_NUM_REQS)
        second = side_caches.build_chunk_ring_indices(runner, 0, 2, MAX_NUM_REQS)
        assert second is first
        assert len(uploads) == 1
        assert sorted(first.tolist()[:2]) == [0, 1]
        assert first.tolist()[2:] == [NO_RING_SLOT, NO_RING_SLOT]

    def test_changed_batch_uploads_new_indices(self, monkeypatch):
        runner = self._make_runner()
        uploads = self._upload_as_device_copies(monkeypatch)
        side_caches = runner._qsa_side_caches

        def indices() -> torch.Tensor:
            return side_caches.build_chunk_ring_indices(runner, 0, 2, MAX_NUM_REQS)

        self._set_batch(runner, ["a", "b"])
        a_b = indices()
        slot_a, slot_b = a_b.tolist()[:2]
        self._set_batch(runner, ["b", "a"])
        b_a = indices()
        assert b_a is not a_b
        assert b_a.tolist()[:2] == [slot_b, slot_a]
        # "b" left and "c" took its slot: the same values as the first upload,
        # which was not rewritten in the meantime, so it is reused.
        self._set_batch(runner, ["a", "c"])
        a_c = indices()
        assert a_c is a_b
        assert a_c.tolist() == [slot_a, slot_b, NO_RING_SLOT, NO_RING_SLOT]
        assert len(uploads) == 2

    def test_uploaded_indices_kept_for_reuse_are_bounded(self, monkeypatch):
        runner = self._make_runner()
        uploads = self._upload_as_device_copies(monkeypatch)
        side_caches = runner._qsa_side_caches
        req_ids = ["a", "b", "c", "d"]
        self._set_batch(runner, req_ids)
        slot_of = dict(
            zip(
                req_ids,
                side_caches.build_chunk_ring_indices(
                    runner, 0, 4, MAX_NUM_REQS
                ).tolist(),
                strict=True,
            )
        )
        orders = list(itertools.permutations(req_ids))
        assert len(orders) > kv_cache_qsa._MAX_STAGED_RING_INDICES
        for order in orders:
            self._set_batch(runner, order)
            indices = side_caches.build_chunk_ring_indices(runner, 0, 4, MAX_NUM_REQS)
            assert indices.tolist() == [slot_of[req_id] for req_id in order]
            assert (
                len(side_caches._staged_ring_indices)
                <= kv_cache_qsa._MAX_STAGED_RING_INDICES
            )
        # Every order but the first was new when it was built.
        assert len(uploads) == len(orders)

    def test_host_buffer_returned_by_a_cpu_upload_is_not_kept(self):
        """On a CPU device the upload is the host buffer, which gets recycled."""
        runner = self._make_runner()
        side_caches = runner._qsa_side_caches
        self._set_batch(runner, ["a", "b"])
        first = side_caches.build_chunk_ring_indices(runner, 0, 2, MAX_NUM_REQS)
        second = side_caches.build_chunk_ring_indices(runner, 0, 2, MAX_NUM_REQS)
        assert second is not first
        assert second.tolist() == first.tolist()
        assert not side_caches._staged_ring_indices
        assert len(runner._unfenced_h2d_sources) == 2

    def test_prepare_inputs_wires_qsa_raw_ring_indices_across_chunks(self):
        """`_prepare_inputs` passes the chunk's `start_index` slice to QSA."""
        scheduled = [4, 4, 4]
        runner = _make_runner(
            num_computed_tokens=[0, 0, 0],
            prompt_tokens=scheduled,
            scheduled_tokens=scheduled,
            token_paddings=[64],
            pcp_size=1,
            pcp_rank=0,
        )
        runner._qsa_side_caches = None
        TPUModelRunner._prepare_inputs(runner, _scheduler_output(scheduled), 0, 0)
        assert runner._attn_metadata_builder_ctx.qsa_raw_ring_indices is None

        # Enable sparse QSA and run chunk 0 (start_index=0) and chunk 1 (start_index=2).
        runner._qsa_side_caches = _side_caches(max_num_reqs=runner.max_num_reqs)
        runner.requests = {rid: object() for rid in runner.input_batch.req_ids}
        TPUModelRunner._prepare_inputs(runner, _scheduler_output(scheduled), 0, 0)
        chunk0 = runner._attn_metadata_builder_ctx.qsa_raw_ring_indices
        assert chunk0 is not None
        assert chunk0.dtype == torch.int32
        assert chunk0.tolist()[:3] == [0, 1, 2]
        assert chunk0.tolist()[3:] == [NO_RING_SLOT] * (
            runner.num_reqs_max_model_len - 3
        )

        # A second chunk starting at request index 2 must see only req 2's slot.
        TPUModelRunner._prepare_inputs(runner, _scheduler_output(scheduled), 2, 0)
        chunk1 = runner._attn_metadata_builder_ctx.qsa_raw_ring_indices
        assert chunk1 is not None
        assert chunk1.tolist()[0] == 2
        assert chunk1.tolist()[1:] == [NO_RING_SLOT] * (
            runner.num_reqs_max_model_len - 1
        )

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
    with pytest.raises(ValueError, match="multiple of 4"):
        manager._initialize_qsa_side_caches(kv_cache_config, kv_caches)
    assert side_caches.raw_rings == side_caches.index_pools == []

    kv_cache_config.cache_hit_alignment_tokens = 4 * COMPRESS_RATIO
    with patch.object(kv_cache_qsa, "synchronize_tensors") as sync:
        manager._initialize_qsa_side_caches(kv_cache_config, kv_caches)
    sync.assert_called_once_with([*side_caches.index_pools, *side_caches.raw_rings])
    for owner in side_caches.owners:
        assert owner.raw_ring is not None
        main_pool = kv_caches[owner.main_attn_layer_name]
        assert (owner.index_pool.shape, owner.index_pool.dtype) == (
            owner.index_pool_spec(tuple(main_pool.shape))
        )

    # A model without sparse QSA layers allocates nothing.
    runner._qsa_side_caches = None
    manager._initialize_qsa_side_caches(kv_cache_config, kv_caches)


def test_finalize_kv_cache_budget_rejects_compact_mamba_with_sparse_qsa():
    runner = MagicMock(spec=TPUModelRunner)
    runner._qsa_side_caches = _side_caches()
    manager = KVCacheManager(runner)
    manager._compact_mamba_sizing = object()
    with pytest.raises(NotImplementedError, match="compact Mamba KV layout"):
        manager.finalize_kv_cache_budget(64 * 1024 * 1024)
