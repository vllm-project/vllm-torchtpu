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
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm import SamplingParams
from vllm.config import set_current_vllm_config
from vllm.utils.hashing import sha256
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_manager import KVCacheManager as SchedulerKVCacheManager
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec, MLAAttentionSpec
from vllm.v1.request import Request

from tests.log_capture import captured_records
from tests.runner.runner_input_test_utils import attention_layer_mock
from tests.runner.test_kv_cache_manager import DummyMamba, _build_mock_cpu_runner
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
from vllm_torchtpu.models.qwen4_exp.layers.attention.qsa import (
    QsaIndexCache,
    QsaIndexCacheBackend,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner import kv_cache_qsa
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager
from vllm_torchtpu.runner.kv_cache_qsa import (
    NO_RING_SLOT,
    QsaSideCacheOwner,
    QsaSideCaches,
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
# Tokens of one KV block, and so of one index block.
BLOCK_SIZE = 8 * COMPRESS_RATIO
BF16_BYTES = torch.bfloat16.itemsize
# Bytes one block ID takes in one layer's index pool.
INDEX_BLOCK_BYTES = BLOCK_SIZE // COMPRESS_RATIO * INDEX_HEAD_DIM * BF16_BYTES


class _IndexCache:
    """The shape of a layer's index pool: a bf16 key per COMPRESS_RATIO tokens."""

    def kv_cache_shape(self, num_blocks: int) -> tuple[int, int, int, int]:
        return (num_blocks, BLOCK_SIZE // COMPRESS_RATIO // 2, 2, INDEX_HEAD_DIM)


class _QsaLayer(torch.nn.Module):
    """What the runner needs of a sparse QSA layer."""

    def __init__(self, index_cache: object | None = None) -> None:
        super().__init__()
        self.index_head_dim = INDEX_HEAD_DIM
        self.compress_ratio = COMPRESS_RATIO
        self.index_cache = _IndexCache() if index_cache is None else index_cache
        self.raw_ring: torch.Tensor | None = None

    def bind_side_caches(self, *, raw_ring: torch.Tensor) -> None:
        self.raw_ring = raw_ring


def _side_caches(
    num_layers: int = 2, max_num_reqs: int = MAX_NUM_REQS, num_spec: int = 0
) -> QsaSideCaches:
    return QsaSideCaches(
        [_QsaLayer() for _ in range(num_layers)],
        max_num_reqs=max_num_reqs,
        num_speculative_tokens=num_spec,
    )


class _Gdn(DummyMamba):
    """A GDN layer whose state follows the block table, as Qwen's do."""

    def get_kv_cache_spec(self, vllm_config):
        return MambaSpec(
            block_size=vllm_config.cache_config.block_size,
            shapes=((4, 128), (8, 64, 32)),
            dtypes=(torch.bfloat16, torch.float32),
            page_size_padded=vllm_config.cache_config.mamba_page_size_padded,
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            mamba_cache_mode="align",
        )


# Tokens of a KV block of the hybrid pool: its page holds a `_Gdn` state.
POOL_BLOCK_SIZE = 128


def _hybrid_runner(num_qsa_layers: int = 2, num_gdn_layers: int = 2):
    """A CPU runner on the unified pool of a model with GDN and sparse QSA
    layers, whose index pools are real `QsaIndexCache` KV cache layers.

    Returns the runner and its KV cache layers by name.
    """
    runner = _build_mock_cpu_runner(block_size=POOL_BLOCK_SIZE)
    runner._unified_kv_layout = True
    vllm_config = runner.vllm_config
    vllm_config.cache_config.mamba_cache_mode = "align"
    vllm_config.cache_config.enable_prefix_caching = True
    layers: dict[str, object] = {
        f"layers.{i}.linear_attn": _Gdn() for i in range(num_gdn_layers)
    }
    owners = []
    with set_current_vllm_config(vllm_config):
        for i in range(num_gdn_layers, num_gdn_layers + num_qsa_layers):
            prefix = f"layers.{i}.self_attn"
            layers[f"{prefix}.attn"] = attention_layer_mock(
                num_kv_heads=2, head_size=128
            )
            index_cache = QsaIndexCache(
                prefix=f"{prefix}.index_cache",
                index_head_dim=INDEX_HEAD_DIM,
                compress_ratio=COMPRESS_RATIO,
            )
            layers[index_cache.layer_name] = index_cache
            owners.append(_QsaLayer(index_cache))
    runner._qsa_side_caches = QsaSideCaches(
        owners, max_num_reqs=runner.max_num_reqs, num_speculative_tokens=0
    )
    runner._resolve_tpu_group_backend = lambda layer_names, _spec: (
        QsaIndexCacheBackend
        if isinstance(layers[layer_names[0]], QsaIndexCache)
        else PallasAttentionBackend
    )
    return runner, layers


@contextmanager
def _model_layers(layers):
    """Makes `layers` the KV cache layers the KV cache manager finds."""
    with (
        patch.object(
            TpuPlatform, "_find_non_ssm_backend", return_value=PallasAttentionBackend
        ),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config",
            return_value=layers,
        ),
    ):
        yield


def _initialize_kv_cache(runner, layers, config) -> dict[str, object]:
    """Runs the runner's KV cache init; returns the caches bound per layer."""
    runner.vllm_config.compilation_config.static_forward_context.update(layers)
    runner.block_table_cpu = torch.zeros((1, 1), dtype=torch.int32)
    runner.input_batch = SimpleNamespace(
        block_table=[
            SimpleNamespace(
                max_num_blocks_per_req=config.num_blocks,
                get_cpu_tensor=lambda: runner.block_table_cpu,
            )
            for _ in config.kv_cache_groups
        ]
    )
    with (
        _model_layers(layers),
        patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as bind,
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
            return_value=False,
        ),
    ):
        runner.initialize_kv_cache(config)
    return bind.call_args.args[0]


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


def test_side_cache_bytes_match_the_tensors():
    """The budget reserves exactly what the allocations take."""
    side_caches = _side_caches(num_spec=3)
    with patch.object(kv_cache_qsa, "synchronize_tensors"):
        side_caches.allocate_raw_rings(torch.device("cpu"))

    assert side_caches.raw_ring_bytes() == sum(r.nbytes for r in side_caches.raw_rings)
    # One row per block ID in every layer's index pool.
    assert side_caches.index_block_bytes() == (
        len(side_caches.owners) * INDEX_BLOCK_BYTES
    )
    num_blocks = 5
    index_pools = [
        torch.zeros(owner.index_cache.kv_cache_shape(num_blocks), dtype=torch.bfloat16)
        for owner in side_caches.owners
    ]
    assert num_blocks * side_caches.index_block_bytes() == sum(
        pool.nbytes for pool in index_pools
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
            # vLLM's planner turns the budget into this many block IDs.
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
    """`reserve_qsa_side_cache_hbm` with a given planner block size; the test
    after this class runs it against vLLM's planner."""

    MAIN_BLOCK_BYTES = 4096

    def _runner(self, num_gpu_blocks_override=None) -> SimpleNamespace:
        return SimpleNamespace(
            _qsa_side_caches=_side_caches(),
            cache_config=SimpleNamespace(
                num_gpu_blocks_override=num_gpu_blocks_override
            ),
        )

    def _planner(self):
        return patch.object(
            kv_cache_qsa, "_pool_block_bytes", return_value=self.MAIN_BLOCK_BYTES
        )

    def test_model_without_sparse_qsa_keeps_the_whole_budget(self):
        runner = MagicMock(spec=TPUModelRunner)
        assert reserve_qsa_side_cache_hbm(runner, 12345) == 12345
        # Nothing is planned or read for such a model.
        runner.get_kv_cache_spec.assert_not_called()

    def test_indexer_caches_come_out_of_the_budget(self):
        runner = self._runner()
        side_caches = runner._qsa_side_caches
        block_bytes = self.MAIN_BLOCK_BYTES + side_caches.index_block_bytes()
        num_blocks = 7
        # Room for exactly `num_blocks` block IDs and the rings.
        available = side_caches.raw_ring_bytes() + num_blocks * block_bytes
        with self._planner():
            budget = reserve_qsa_side_cache_hbm(runner, available)
            short = reserve_qsa_side_cache_hbm(runner, available - 1)
        assert budget // self.MAIN_BLOCK_BYTES == num_blocks
        assert short // self.MAIN_BLOCK_BYTES == num_blocks - 1

    def test_pinned_block_count_keeps_the_budget_and_says_so(self):
        runner = self._runner(num_gpu_blocks_override=1000)
        side_caches = runner._qsa_side_caches
        with self._planner(), captured_records(kv_cache_qsa.logger) as records:
            assert reserve_qsa_side_cache_hbm(runner, 12345) == 12345
        (record,) = records
        message = record.getMessage()
        assert "num_gpu_blocks_override=1000" in message
        assert "on top of it" in message
        index_bytes = 1000 * side_caches.index_block_bytes()
        assert f"{index_bytes} bytes of index pools" in message
        assert f"{side_caches.raw_ring_bytes()} bytes of raw-key rings" in message


def test_index_pools_get_their_own_kv_cache_group_in_the_hybrid_pool():
    """vLLM plans each index pool as a KV cache group of its own, at the KV
    block size, and the runner allocates it next to the pool."""
    runner, layers = _hybrid_runner()
    with _model_layers(layers):
        specs = runner.get_kv_cache_spec()
    index_layers = [n for n, m in layers.items() if isinstance(m, QsaIndexCache)]
    attn_layers = [n for n in layers if n.endswith(".attn")]
    pool_page = specs[attn_layers[0]].page_size_bytes
    for name in index_layers:
        spec = specs[name]
        assert isinstance(spec, MLAAttentionSpec)
        assert spec.block_size == POOL_BLOCK_SIZE
        assert spec.tokens_per_state == COMPRESS_RATIO
        # vLLM plans the group with the pool's page; a block of the index
        # pool itself takes fewer bytes.
        assert spec.page_size_bytes == pool_page
        assert spec.unpadded_page_size_bytes == (
            POOL_BLOCK_SIZE // COMPRESS_RATIO * INDEX_HEAD_DIM * BF16_BYTES
        )

    groups = get_kv_cache_groups(runner.vllm_config, dict(specs))
    group_layers = [sorted(group.layer_names) for group in groups]
    assert sorted(index_layers) in group_layers
    assert sorted(attn_layers) in group_layers
    # Every group keeps the KV block size, so prefix-cache hits land where
    # they do without the index group.
    assert {group.kv_cache_spec.block_size for group in groups} == {POOL_BLOCK_SIZE}

    num_blocks = 5
    config = get_kv_cache_config_from_groups(
        runner.vllm_config, groups, num_blocks * len(attn_layers) * pool_page
    )
    assert config.num_blocks == num_blocks
    caches = _initialize_kv_cache(runner, layers, config)

    index_gid = group_layers.index(sorted(index_layers))
    attn_gid = group_layers.index(sorted(attn_layers))
    # The attention kernels keep reading the main attention group's table.
    assert runner._attention_kv_cache_group_id == attn_gid
    # An index block is one page: its block table holds manager block IDs.
    kernel_block_sizes = runner.may_reinitialize_input_batch.call_args.args[1]
    assert kernel_block_sizes[index_gid] == POOL_BLOCK_SIZE
    assert runner.attn_groups[index_gid][0].backend is QsaIndexCacheBackend
    for name in index_layers:
        index_pool = caches[name]
        assert index_pool.shape == layers[name].kv_cache_shape(num_blocks)
        assert index_pool.dtype == torch.bfloat16
        assert not index_pool.any()
        assert all(index_pool is not raw for raw in runner.kv_cache_raw_tensors)
    assert [id(t) for t in runner.kv_cache_owned_tensors] == [
        id(caches[name]) for name in index_layers
    ]
    # The main attention layers still read the attention-shaped pool.
    for name in attn_layers:
        assert any(caches[name] is raw for raw in runner.kv_cache_raw_tensors)


def test_index_pools_are_rejected_on_the_block_major_pool():
    """The merged block-major pool has no place for a model-owned tensor."""
    runner, layers = _hybrid_runner()
    with _model_layers(layers):
        specs = runner.get_kv_cache_spec()
    groups = get_kv_cache_groups(runner.vllm_config, dict(specs))
    pool_page = next(iter(specs.values())).page_size_bytes
    config = get_kv_cache_config_from_groups(
        runner.vllm_config, groups, 4 * 2 * pool_page
    )
    with (
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.unified_block_major_enabled",
            return_value=True,
        ),
        pytest.raises(NotImplementedError, match="model-owned KV caches"),
    ):
        _initialize_kv_cache(runner, layers, config)


@pytest.mark.parametrize(
    ("spare_bytes", "pinned_blocks"),
    [(0, None), (-1, None), (0, 9)],
    ids=["exact_fit", "one_byte_short", "pinned"],
)
def test_indexer_caches_fit_the_kv_budget_at_the_planners_block_count(
    spare_bytes, pinned_blocks
):
    """The KV pool, the index pools and the raw rings share the KV budget.

    vLLM's planner turns the reserved budget into a block count, and what the
    runner allocates for that count must fit in the original budget: a budget
    with room for exactly `fit_blocks` block IDs gets them all, and one byte
    less gets one fewer. A pinned block count keeps the budget: the indexer
    caches come on top of the pinned pool.
    """
    fit_blocks = 6
    runner, layers = _hybrid_runner()
    runner.cache_config.num_gpu_blocks_override = pinned_blocks
    side_caches = qsa_side_caches(runner)
    with _model_layers(layers):
        specs = runner.get_kv_cache_spec()
        groups = get_kv_cache_groups(runner.vllm_config, dict(specs))
        # The planner's own numbers: a block ID takes one pool page in each
        # layer position of a group, and vLLM overlays the groups.
        pool_page = next(iter(specs.values())).page_size_bytes
        main_block_bytes = max(len(group.layer_names) for group in groups) * pool_page
        index_block_bytes = side_caches.index_block_bytes()
        ring_bytes = side_caches.raw_ring_bytes()
        available = (
            ring_bytes + fit_blocks * (main_block_bytes + index_block_bytes)
        ) + spare_bytes
        budget = reserve_qsa_side_cache_hbm(runner, available)
    config = get_kv_cache_config_from_groups(runner.vllm_config, groups, budget)
    _initialize_kv_cache(runner, layers, config)

    # What is allocated is what the budget was split by.
    num_blocks = config.num_blocks
    assert sum(raw.nbytes for raw in runner.kv_cache_raw_tensors) == (
        num_blocks * main_block_bytes
    )
    assert sum(pool.nbytes for pool in runner.kv_cache_owned_tensors) == (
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


def test_vllm_allocates_caches_and_frees_index_blocks_like_any_group():
    """The index pool is a KV cache group to vLLM's scheduler: a request gets
    index blocks of its own, a prefix-cache hit shares the cached ones, and
    freeing the request returns them. Nothing in the runner has to make an
    index page follow a KV block."""
    runner, layers = _hybrid_runner(num_qsa_layers=1, num_gdn_layers=1)
    vllm_config = runner.vllm_config
    with _model_layers(layers):
        specs = runner.get_kv_cache_spec()
    groups = get_kv_cache_groups(vllm_config, dict(specs))
    # The scheduler needs the groups and a block count, not the placement.
    config = KVCacheConfig(num_blocks=32, kv_cache_tensors=[], kv_cache_groups=groups)
    scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
        config, vllm_config
    )
    config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
        config, vllm_config, scheduler_block_size, hash_block_size
    )
    # The index group leaves the scheduler's block sizes at the KV block size.
    assert scheduler_block_size == hash_block_size == POOL_BLOCK_SIZE
    assert config.cache_hit_alignment_tokens == POOL_BLOCK_SIZE
    qsa_side_caches(runner).check_cache_hit_alignment(config.cache_hit_alignment_tokens)
    init_none_hash(sha256)
    manager = SchedulerKVCacheManager(
        config,
        max_model_len=runner.max_model_len,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        enable_caching=True,
    )
    index_gid, attn_gid = (
        next(
            gid
            for gid, group in enumerate(groups)
            if any(name.endswith(suffix) for name in group.layer_names)
        )
        for suffix in (".index_cache", ".attn")
    )

    def admit(request_id: str, num_tokens: int) -> tuple[Request, int]:
        request = Request(
            request_id,
            list(range(num_tokens)),
            SamplingParams(max_tokens=1),
            None,
            block_hasher=get_request_block_hasher(hash_block_size, sha256),
        )
        blocks, num_hit_tokens = manager.get_computed_blocks(request)[:2]
        assert manager.allocate_slots(
            request, num_tokens - num_hit_tokens, num_hit_tokens, blocks
        )
        return request, num_hit_tokens

    free_blocks = manager.block_pool.get_num_free_blocks()
    prefix_tokens = 2 * POOL_BLOCK_SIZE
    first, hit = admit("first", prefix_tokens)
    assert hit == 0
    first_ids = manager.get_block_ids("first")
    # Two index blocks of its own, apart from the two KV blocks.
    assert len(first_ids[index_gid]) == len(first_ids[attn_gid]) == 2
    assert set(first_ids[index_gid]).isdisjoint(first_ids[attn_gid])
    # The step computes the prompt and samples a token; the next step gives
    # the request a block for it, which caches the GDN state of the prompt.
    first.num_computed_tokens = first.num_tokens
    first.append_output_token_ids(0)
    assert manager.allocate_slots(first, 1)

    manager.new_step_starts()
    second, hit = admit("second", prefix_tokens + COMPRESS_RATIO)
    assert hit == prefix_tokens
    second_ids = manager.get_block_ids("second")
    # The hit shares the cached index blocks, as it shares the KV blocks.
    assert second_ids[index_gid][:2] == first_ids[index_gid]
    assert second_ids[attn_gid][:2] == first_ids[attn_gid]
    assert second_ids[index_gid][2] not in manager.get_block_ids("first")[index_gid]

    manager.free(first)
    manager.free(second)
    assert manager.block_pool.get_num_free_blocks() == free_blocks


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
