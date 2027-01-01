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
"""Tests for page-local prefix-cache copy-on-write block copies."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.sched.output import SchedulerOutput

import vllm_torchtpu
import vllm_torchtpu.runner.tpu_runner as runner_mod
from vllm_torchtpu.runner.min_tokens import MinTokensTracker
from vllm_torchtpu.runner.model_adapters import ModelHooks
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner
from vllm_torchtpu.utils import tpu_bind_kv_cache


def _runner_with_raw_tensors(raw_tensors):
    runner = object.__new__(TPUModelRunner)
    runner.requests = {}
    runner._mamba_state_pos = {}
    runner._mamba_offset_seeded = set()
    runner._pre_async_results = None
    runner._min_tokens = MinTokensTracker()
    runner._unified_kv_layout = bool(raw_tensors)
    runner.kv_cache_raw_tensors = raw_tensors
    runner._install_spec_token_room_guard = lambda: None
    runner._unfenced_h2d_sources = []
    runner._registered_h2d_sources = set()
    return runner


def test_update_states_routes_pooled_copies_away_from_generic_path(monkeypatch):
    """Verify that CoW block copies in a unified pool bypass generic GPU copy.

    When unified KV pool is active (`kv_cache_raw_tensors` present),
    `TPUModelRunner._update_states` must:
    1. Intercept `scheduler_output.kv_cache_block_copies` and pass
       `kv_cache_block_copies=None` to `super()._update_states()`, avoiding
       upstream vLLM's generic GPU in-place copy (`blocks[dst] = blocks[src]`
       and `blocks.set_(storage)`) which triggers PyTorch/XLA OOM on TPU.
    2. Retain all other fields (e.g., `new_block_ids_to_zero`) for base updates.
    3. Route the copies to `_apply_kv_cache_block_copies` after base state updates.
    """
    base_outputs = []
    events = []
    result_marker = object()

    def base_update(_runner, scheduler_output):
        events.append("base_state_update")
        base_outputs.append(scheduler_output)
        return result_marker

    monkeypatch.setattr(GPUModelRunner, "_update_states", base_update)
    runner = _runner_with_raw_tensors([torch.empty(1)])
    local_copies = []

    def apply_page_local(copies):
        events.append("page_local_copy")
        local_copies.append(copies)

    runner._apply_kv_cache_block_copies = apply_page_local

    scheduler_output = SchedulerOutput.make_empty()
    copies = [KVCacheBlockCopy(src_block_id=6, dst_block_id=7)]
    scheduler_output.kv_cache_block_copies = copies
    scheduler_output.new_block_ids_to_zero = [7]

    result = TPUModelRunner._update_states(runner, scheduler_output)

    assert result is result_marker
    assert len(base_outputs) == 1
    assert base_outputs[0] is not scheduler_output
    assert base_outputs[0].kv_cache_block_copies is None
    assert base_outputs[0].new_block_ids_to_zero == [7]
    assert scheduler_output.kv_cache_block_copies == copies
    assert local_copies == [copies]
    assert events == ["base_state_update", "page_local_copy"]


def test_update_states_keeps_generic_copy_for_non_pooled_layout(monkeypatch):
    """Verify fallback to generic copy when unified KV pool is not active.

    If `kv_cache_raw_tensors` is empty (non-pooled layout), `_update_states`
    must pass `scheduler_output` intact to `super()._update_states()` and must
    not invoke `_apply_kv_cache_block_copies`.
    """
    base_outputs = []
    monkeypatch.setattr(
        GPUModelRunner,
        "_update_states",
        lambda _runner, scheduler_output: base_outputs.append(scheduler_output),
    )
    runner = _runner_with_raw_tensors([])
    local_copies = []
    runner._apply_kv_cache_block_copies = local_copies.append

    scheduler_output = SchedulerOutput.make_empty()
    copies = [KVCacheBlockCopy(src_block_id=6, dst_block_id=7)]
    scheduler_output.kv_cache_block_copies = copies

    TPUModelRunner._update_states(runner, scheduler_output)

    assert base_outputs == [scheduler_output]
    assert local_copies == []


def _page_local_runner(raw_tensors, *, split, read_offsets=None):
    """A stand-in runner for `_apply_kv_cache_block_copies` on the unified pool,
    with the attributes it reads, including the H2D staging lists."""
    fake = SimpleNamespace(
        kv_cache_raw_tensors=raw_tensors,
        _unified_kv_layout=True,
        is_unified_pool_used=lambda: True,
        _pool_block_split=split,
        _pad_to_bucket=TPUModelRunner._pad_to_bucket,
        device="cpu",
        mamba_slot_read_offsets=read_offsets,
        bm_pool_layout=None,
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
    )
    fake._copy_mamba_state_blocks = TPUModelRunner._copy_mamba_state_blocks.__get__(
        fake
    )
    return fake


def test_page_local_copy_expands_split_and_updates_every_pool(monkeypatch):
    """Verify manager block fan-out, bucket padding, and pool kernel invocation.

    In the unified pool:
    1. A logical scheduler manager block may span `_pool_block_split` physical
       kernel-granular blocks. Verifies each `(src, dst)` pair is fanned out
       by `_pool_block_split`.
    2. Pairs are padded to a power-of-4 bucket ladder with `(0, 0)` null-copies
       to prevent TPU shape recompilations.
    3. `copy_mamba_state_blocks` is called on `kv_cache_raw_tensors`, copying
       the memory in-place across all raw buffers.
    """
    raw_tensors = [
        torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4),
        torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4) + 1000,
    ]
    before = [raw.clone() for raw in raw_tensors]
    fake = _page_local_runner(raw_tensors, split=3)
    calls = []

    def cpu_page_copy(raws, src, dst):
        calls.append((id(raws), src.tolist(), dst.tolist()))
        for raw in raws:
            raw[dst.long()] = raw[src.long()]

    monkeypatch.setattr(runner_mod, "copy_mamba_state_blocks", cpu_page_copy)

    TPUModelRunner._apply_kv_cache_block_copies(
        fake, [KVCacheBlockCopy(src_block_id=6, dst_block_id=7)]
    )

    assert len(calls) == 1
    assert calls[0][0] == id(raw_tensors)
    assert calls[0][1] == [18, 19, 20, 0, 0, 0, 0, 0]
    assert calls[0][2] == [21, 22, 23, 0, 0, 0, 0, 0]
    for raw, old in zip(raw_tensors, before):
        torch.testing.assert_close(raw[21:24], old[18:21])
        torch.testing.assert_close(raw[24], old[24])


def test_tpu_bind_kv_cache_unpacks_lists():
    """Verify that `tpu_bind_kv_cache` flattens nested lists and tuples in
    `runner_kv_caches`.

    Hybrid models (e.g. Attention + GDN/Mamba) store recurrent layer states
    as lists or tuples of tensors `[conv_state, ssm_state]`. If appended directly,
    `runner.kv_caches` would contain nested sequences, breaking downstream callers
    expecting `list[torch.Tensor]` with `AttributeError: 'list' object has no
    attribute 'device'`.

    This test verifies that:
    1. `runner_kv_caches` receives flat `torch.Tensor` objects only (unpacks both lists
       and tuples).
    2. `forward_context` retains the original sequence structure for model layers.
    """
    t1 = torch.empty(1)
    t2 = torch.empty(1)
    t3 = torch.empty(1)
    t4 = torch.empty(1)
    kv_caches = {
        "layer.0": t1,
        "layer.1": [t2],
        "layer.2": (t3, t4),
    }
    forward_context = {
        "layer.0": SimpleNamespace(kv_cache=None),
        "layer.1": SimpleNamespace(kv_cache=None),
        "layer.2": SimpleNamespace(kv_cache=None),
    }
    runner_kv_caches = []
    tpu_bind_kv_cache(kv_caches, forward_context, runner_kv_caches)

    assert runner_kv_caches == [t1, t2, t3, t4]
    assert all(isinstance(t, torch.Tensor) for t in runner_kv_caches)
    assert forward_context["layer.1"].kv_cache == [t2]
    assert forward_context["layer.2"].kv_cache == (t3, t4)


def test_apply_kv_cache_block_copies_migrates_mamba_offsets(monkeypatch):
    """Verify that speculative decoding mamba read offsets are migrated
    during CoW copy."""
    offsets = torch.arange(10, dtype=torch.long)
    fake = _page_local_runner([torch.zeros(32, 4)], split=2, read_offsets=offsets)
    migrated = []

    def mock_migrate(read_offsets, src_t, dst_t):
        migrated.append((src_t.tolist(), dst_t.tolist()))
        read_offsets[dst_t] = read_offsets[src_t]

    monkeypatch.setattr(runner_mod, "_rollback_offsets_migrate", mock_migrate)
    monkeypatch.setattr(runner_mod, "copy_mamba_state_blocks", lambda *args: None)

    copies = [KVCacheBlockCopy(src_block_id=3, dst_block_id=5)]
    TPUModelRunner._apply_kv_cache_block_copies(fake, copies)

    assert len(migrated) == 1
    assert migrated[0][0] == [3, 0, 0, 0, 0, 0, 0, 0]
    assert migrated[0][1] == [5, 0, 0, 0, 0, 0, 0, 0]
    assert offsets[5].item() == 3


def _staged_hosts(runner):
    return [host for host, _ in runner._unfenced_h2d_sources]


def _ids(tensors):
    return {id(t) for t in tensors}


def test_page_local_copy_stages_every_index_upload(monkeypatch):
    """A non-blocking upload reads its host tensor after the call returns, so
    each index upload goes through `stage_h2d_upload`, which keeps the host
    tensor until the next input-staging fence. On CPU an upload returns the
    host tensor itself, so the copy programs must receive staged tensors."""
    fake = _page_local_runner(
        [torch.zeros(32, 4)], split=2, read_offsets=torch.zeros(16, dtype=torch.long)
    )
    received = []
    monkeypatch.setattr(
        runner_mod,
        "_rollback_offsets_migrate",
        lambda _o, s, d: received.extend((s, d)),
    )
    monkeypatch.setattr(
        runner_mod, "copy_mamba_state_blocks", lambda _r, s, d: received.extend((s, d))
    )

    TPUModelRunner._apply_kv_cache_block_copies(
        fake, [KVCacheBlockCopy(src_block_id=3, dst_block_id=5)]
    )

    staged = _staged_hosts(fake)
    assert len(received) == len(staged) == 4
    assert _ids(received) == _ids(staged)  # each staged tensor, none twice
    assert [t.tolist() for t in received] == [
        [3] + [0] * 7,
        [5] + [0] * 7,
        [6, 7] + [0] * 6,
        [10, 11] + [0] * 6,
    ]


def test_dense_copy_stages_every_index_upload(monkeypatch):
    """The dense copy's index uploads are staged too (see
    `test_page_local_copy_stages_every_index_upload`)."""
    num_blocks = 8
    latent = torch.zeros(num_blocks, 3)
    indexer = torch.zeros(num_blocks * 2, 5, dtype=torch.uint8)
    runner = _dense_runner(monkeypatch, [latent, indexer], num_blocks=num_blocks)
    received = []
    monkeypatch.setattr(
        runner_mod, "copy_pool_blocks", lambda _p, s, d: received.extend((s, d))
    )

    TPUModelRunner._apply_dense_kv_cache_block_copies(
        runner, [KVCacheBlockCopy(src_block_id=2, dst_block_id=5)]
    )

    staged = _staged_hosts(runner)
    assert len(received) == len(staged) == 4
    assert _ids(received) == _ids(staged)  # each staged tensor, none twice


def test_precompile_mamba_state_seed_copies_covers_all_groups_and_raw_tensors(
    monkeypatch,
):
    """Verify precompilation includes raw_tensors and scales limit to all kv groups."""
    raw1 = torch.zeros(16, 4)
    raw2 = torch.zeros(16, 4)
    kv_raw = [raw1, raw2]
    copy_plan = [(0, [raw1])]

    @contextmanager
    def mock_timed(_name):
        yield

    fake = SimpleNamespace(
        _mamba_copy_plan=copy_plan,
        kv_cache_raw_tensors=kv_raw,
        kv_cache_config=SimpleNamespace(kv_cache_groups=[object(), object()]),
        max_num_reqs=3,
        _pool_block_split=2,
        _bucket_len=TPUModelRunner._bucket_len,
        _precompile_timed=mock_timed,
        device="cpu",
        bm_pool_layout=None,
    )
    fake._copy_mamba_state_blocks = TPUModelRunner._copy_mamba_state_blocks.__get__(
        fake
    )
    fake._mamba_seed_copy_bucket_limit = (
        TPUModelRunner._mamba_seed_copy_bucket_limit.__get__(fake)
    )
    compiled_raws = []
    compiled_lens = []

    def mock_copy(raws, src, dst):
        compiled_raws.append(tuple(id(r) for r in raws))
        compiled_lens.append(len(src))

    monkeypatch.setattr(runner_mod, "copy_mamba_state_blocks", mock_copy)
    monkeypatch.setattr(runner_mod, "synchronize_tensors", lambda *args: None)

    TPUModelRunner._precompile_mamba_state_seed_copies(fake)

    assert tuple(id(r) for r in [raw1]) in compiled_raws
    assert tuple(id(r) for r in kv_raw) in compiled_raws
    # With len(copy_plan)=1, len(kv_groups)=2, max_num_reqs=3, split=2:
    # Old single-group formula gave _bucket_len(1 * 3 * 2 = 6) = 8.
    # New multi-group formula gives _bucket_len(2 * 3 * 2 = 12) = 32.
    assert max(compiled_lens) == 32


def test_is_unified_pool_used():
    """Verify is_unified_pool_used checks whether kv_cache_raw_tensors
    is present and non-empty."""
    runner = object.__new__(TPUModelRunner)
    # Attribute missing
    assert not runner.is_unified_pool_used()

    # Raw tensors empty (non-pooled layout)
    runner.kv_cache_raw_tensors = []
    assert not runner.is_unified_pool_used()

    # Raw tensors allocated (unified pool active)
    runner.kv_cache_raw_tensors = [torch.empty(1)]
    assert runner.is_unified_pool_used()


def _dense_runner(
    monkeypatch, kv_caches, num_blocks, has_mamba_layers=False, fine_unit=256
):
    """A non-pooled runner; ``fine_unit`` fakes the DCP fine-prefix gate."""
    runner = _runner_with_raw_tensors([])
    runner.kv_cache_config = SimpleNamespace(
        num_blocks=num_blocks, has_mamba_layers=has_mamba_layers
    )
    runner.vllm_config = None
    runner.kv_caches = kv_caches
    runner.device = "cpu"
    monkeypatch.setattr(
        vllm_torchtpu, "_dcp_fine_prefix_match_unit", lambda *_: fine_unit
    )
    return runner


def test_update_states_routes_dense_copies_for_attention_only(monkeypatch):
    """Per-layer (non-pooled) attention caches bypass the generic copy.

    DCP fine-grained prefix hits on an attention-only model (GLM-5 MLA +
    indexer) emit CoW copies without a unified pool. The base advanced-index
    copy must be hidden and the dense per-layer copy run instead.
    """
    events = []
    base_outputs = []

    def base_update(_runner, scheduler_output):
        events.append("base")
        base_outputs.append(scheduler_output)

    monkeypatch.setattr(GPUModelRunner, "_update_states", base_update)
    runner = _dense_runner(monkeypatch, [torch.zeros(8, 4)], num_blocks=8)
    runner._apply_dense_kv_cache_block_copies = lambda c: events.append(("dense", c))
    runner._apply_kv_cache_block_copies = lambda c: events.append(("pool", c))

    scheduler_output = SchedulerOutput.make_empty()
    copies = [KVCacheBlockCopy(src_block_id=2, dst_block_id=5)]
    scheduler_output.kv_cache_block_copies = copies

    TPUModelRunner._update_states(runner, scheduler_output)

    assert base_outputs[0].kv_cache_block_copies is None
    assert events == ["base", ("dense", copies)]


def test_update_states_keeps_generic_copy_with_mamba_without_pool(monkeypatch):
    base_outputs = []
    monkeypatch.setattr(
        GPUModelRunner,
        "_update_states",
        lambda _runner, scheduler_output: base_outputs.append(scheduler_output),
    )
    runner = _dense_runner(
        monkeypatch, [torch.zeros(8, 4)], num_blocks=8, has_mamba_layers=True
    )
    runner._apply_dense_kv_cache_block_copies = pytest.fail

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.kv_cache_block_copies = [
        KVCacheBlockCopy(src_block_id=2, dst_block_id=5)
    ]
    TPUModelRunner._update_states(runner, scheduler_output)

    assert base_outputs == [scheduler_output]


def test_update_states_keeps_generic_copy_without_fine_prefix_hits(monkeypatch):
    """Copies from any other emitter keep the generic path.

    The dense copy is precompiled only for DCP fine-grained prefix hits, so
    it must not pick up copies when that feature is inactive.
    """
    base_outputs = []
    monkeypatch.setattr(
        GPUModelRunner,
        "_update_states",
        lambda _runner, scheduler_output: base_outputs.append(scheduler_output),
    )
    runner = _dense_runner(
        monkeypatch, [torch.zeros(8, 4)], num_blocks=8, fine_unit=None
    )
    runner._apply_dense_kv_cache_block_copies = pytest.fail

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.kv_cache_block_copies = [
        KVCacheBlockCopy(src_block_id=2, dst_block_id=5)
    ]
    TPUModelRunner._update_states(runner, scheduler_output)

    assert base_outputs == [scheduler_output]


def test_dense_copy_fans_out_per_split_dedupes_and_pads(monkeypatch):
    """Each unique cache is copied once, grouped by its manager-block split.

    ``latent`` stands in for the MLA cache (kernel blocks == manager blocks)
    and is aliased twice in ``kv_caches`` (shared KV); ``indexer`` stands in
    for a uint8 DSA indexer cache with 2 kernel blocks per manager block.
    """
    num_blocks = 8
    latent = torch.arange(num_blocks * 3, dtype=torch.float32).reshape(num_blocks, 3)
    indexer = torch.arange(num_blocks * 2 * 5, dtype=torch.uint8).reshape(
        num_blocks * 2, 5
    )
    before_latent, before_indexer = latent.clone(), indexer.clone()
    runner = _dense_runner(
        monkeypatch, [latent, indexer, latent], num_blocks=num_blocks
    )
    calls = []

    def cpu_copy(pools, src, dst):
        calls.append(([id(p) for p in pools], src.tolist(), dst.tolist()))
        for pool in pools:
            pool[dst.long()] = pool[src.long()]

    monkeypatch.setattr(runner_mod, "copy_pool_blocks", cpu_copy)

    TPUModelRunner._apply_dense_kv_cache_block_copies(
        runner, [KVCacheBlockCopy(src_block_id=2, dst_block_id=5)]
    )

    assert calls == [
        ([id(latent)], [2, 0, 0, 0, 0, 0, 0, 0], [5, 0, 0, 0, 0, 0, 0, 0]),
        ([id(indexer)], [4, 5, 0, 0, 0, 0, 0, 0], [10, 11, 0, 0, 0, 0, 0, 0]),
    ]
    torch.testing.assert_close(latent[5], before_latent[2])
    torch.testing.assert_close(latent[4], before_latent[4])
    torch.testing.assert_close(indexer[10:12], before_indexer[4:6])
    torch.testing.assert_close(indexer[12], before_indexer[12])


class _SideBufferHooks(ModelHooks):
    """Hooks whose model keeps per-block side buffers outside the KV cache."""

    def __init__(self, side):
        self.side = side

    def connector_kv_caches(self, runner):
        del runner
        return self.side


@pytest.mark.parametrize("path", ["pool", "dense", "generic"])
def test_update_states_copies_side_buffers_on_every_copy_path(monkeypatch, path):
    """A partial prefix-cache hit copies the shared tail block. The model's
    per-block side buffers get the same row copies after the KV copy, on the
    unified-pool, dense and generic KV copy paths."""
    events = []
    monkeypatch.setattr(
        GPUModelRunner, "_update_states", lambda _r, _o: events.append("base")
    )
    num_blocks = 8
    runner = _dense_runner(
        monkeypatch,
        [torch.zeros(num_blocks, 4)],
        num_blocks=num_blocks,
        fine_unit=256 if path == "dense" else None,
    )
    if path == "pool":
        runner.kv_cache_raw_tensors = [torch.empty(1)]
    runner._apply_kv_cache_block_copies = lambda _c: events.append("pool")
    runner._apply_dense_kv_cache_block_copies = lambda _c: events.append("dense")
    tail = torch.arange(num_blocks * 6, dtype=torch.float32).reshape(num_blocks, 2, 3)
    pool = torch.arange(num_blocks * 4, dtype=torch.int32).reshape(num_blocks, 4)
    before = [tail.clone(), pool.clone()]
    runner.model_hooks = _SideBufferHooks({"m.tail": tail, "m.pool": pool})

    def cpu_pool_copy(pools, src, dst):
        events.append("side")
        for p in pools:
            p[dst.long()] = p[src.long()]

    monkeypatch.setattr(runner_mod, "copy_pool_blocks", cpu_pool_copy)
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.kv_cache_block_copies = [
        KVCacheBlockCopy(src_block_id=2, dst_block_id=5)
    ]

    TPUModelRunner._update_states(runner, scheduler_output)

    kv_copy = {"pool": ["pool"], "dense": ["dense"], "generic": []}[path]
    assert events == ["base", *kv_copy, "side"]
    rest = [i for i in range(num_blocks) if i != 5]
    for now, old in zip((tail, pool), before):
        torch.testing.assert_close(now[5], old[2])
        torch.testing.assert_close(now[rest], old[rest])


def test_update_states_skips_the_side_copy_without_side_buffers(monkeypatch):
    monkeypatch.setattr(GPUModelRunner, "_update_states", lambda _r, _o: None)
    runner = _dense_runner(
        monkeypatch, [torch.zeros(8, 4)], num_blocks=8, fine_unit=None
    )
    monkeypatch.setattr(runner_mod, "copy_pool_blocks", pytest.fail)
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.kv_cache_block_copies = [
        KVCacheBlockCopy(src_block_id=2, dst_block_id=5)
    ]

    TPUModelRunner._update_states(runner, scheduler_output)


def test_side_buffer_copy_pads_pairs_and_stages_uploads(monkeypatch):
    """The pairs are padded to the copy bucket ladder with (0, 0) no-ops, and
    both index uploads are staged (see
    `test_page_local_copy_stages_every_index_upload`)."""
    runner = _dense_runner(monkeypatch, [], num_blocks=8, fine_unit=None)
    runner.model_hooks = _SideBufferHooks({"m.pool": torch.zeros(8, 4)})
    received = []
    monkeypatch.setattr(
        runner_mod, "copy_pool_blocks", lambda _p, s, d: received.extend((s, d))
    )

    TPUModelRunner._apply_side_buffer_block_copies(
        runner,
        [
            KVCacheBlockCopy(src_block_id=2, dst_block_id=5),
            KVCacheBlockCopy(src_block_id=3, dst_block_id=6),
        ],
    )

    staged = _staged_hosts(runner)
    assert len(received) == len(staged) == 2
    assert _ids(received) == _ids(staged)
    assert [t.tolist() for t in received] == [[2, 3] + [0] * 6, [5, 6] + [0] * 6]


def _side_precompile_runner(monkeypatch, side, caching=True):
    runner = _dense_runner(monkeypatch, [], num_blocks=8, fine_unit=None)
    runner.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=caching)
    )
    runner.model_hooks = _SideBufferHooks(side)
    runner.max_num_reqs = 20
    runner._precompile_timed = lambda _name: nullcontext()
    monkeypatch.setattr(runner_mod, "synchronize_tensors", lambda *_: None)
    return runner


@pytest.mark.parametrize("caching", [True, False])
def test_side_buffers_need_one_row_per_block(monkeypatch, caching):
    runner = _side_precompile_runner(
        monkeypatch, {"m.pool": torch.zeros(16, 4)}, caching=caching
    )
    monkeypatch.setattr(runner_mod, "copy_pool_blocks", pytest.fail)
    config = SimpleNamespace(num_blocks=8, kv_cache_groups=[object()])

    with pytest.raises(ValueError, match="one row per KV block"):
        TPUModelRunner._precompile_side_buffer_block_copies(runner, config)


@pytest.mark.parametrize(
    "caching,has_side,groups,lengths",
    [
        (True, True, 1, [8, 32]),
        (True, True, 2, [8, 32, 128]),
        (False, True, 1, []),
        (True, False, 1, []),
    ],
)
def test_precompile_side_buffer_copies_covers_every_group(
    monkeypatch, caching, has_side, groups, lengths
):
    """With prefix caching on, the warm-up compiles the side copy at every
    bucket length up to one pair per request and KV cache group (each group's
    manager can copy one block per request in a step)."""
    side = {"m.pool": torch.zeros(8, 4)} if has_side else {}
    runner = _side_precompile_runner(monkeypatch, side, caching=caching)
    compiled = []
    monkeypatch.setattr(
        runner_mod, "copy_pool_blocks", lambda _p, s, _d: compiled.append(len(s))
    )
    config = SimpleNamespace(num_blocks=8, kv_cache_groups=[object()] * groups)

    TPUModelRunner._precompile_side_buffer_block_copies(runner, config)

    assert compiled == lengths


@pytest.mark.tpu_test
def test_side_buffer_copy_moves_rows_on_tpu(monkeypatch):
    import torch_tpu  # noqa: F401

    device = torch.device("tpu")
    num_blocks = 8
    tail = torch.randn(num_blocks, 16, 128).to(torch.bfloat16)
    pool = torch.randint(0, 256, (num_blocks, 32, 128), dtype=torch.uint8)
    before = [tail.clone(), pool.clone()]
    side = {"m.tail": tail.to(device), "m.pool": pool.to(device)}
    runner = _dense_runner(monkeypatch, [], num_blocks=num_blocks, fine_unit=None)
    runner.device = device
    runner._free_h2d_sources = {}
    runner.model_hooks = _SideBufferHooks(side)

    TPUModelRunner._apply_side_buffer_block_copies(
        runner,
        [
            KVCacheBlockCopy(src_block_id=2, dst_block_id=5),
            KVCacheBlockCopy(src_block_id=7, dst_block_id=1),
        ],
    )

    for got, old in zip(side.values(), before):
        want = old.clone()
        want[5] = old[2]
        want[1] = old[7]
        assert torch.equal(got.cpu(), want)
