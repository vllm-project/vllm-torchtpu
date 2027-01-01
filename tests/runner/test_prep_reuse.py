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
"""Tests for TPU_HOST_PREP_REUSE and TPU_HOST_PREP_REUSE_VERSION
(BlockTable row versioning and pre-pack staged block-table upload reuse)."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.worker.block_table import BlockTable

from vllm_torchtpu import envs
from vllm_torchtpu.layers.core import attention_metadata
from vllm_torchtpu.runner import kernel_block_table


def _make_block_table(max_reqs=8, max_blocks=8, block_size=128):
    params = inspect.signature(BlockTable.__init__).parameters
    kwargs = dict(
        block_size=block_size,
        max_num_reqs=max_reqs,
        max_num_blocks_per_req=max_blocks,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
    )
    if "kernel_block_size" in params:
        kwargs["kernel_block_size"] = block_size
    if "cp_kv_cache_interleave_size" in params:
        kwargs["cp_kv_cache_interleave_size"] = 1
    return BlockTable(**kwargs)


def _make_runner_and_ctx(block_table, *, num_reqs=2, start_index=0, dummy=False):
    class _Builder:
        kv_cache_group_id = 0
        is_mamba_group = False
        target_block_size = 128

        def _block_table_geometry(self, ctx):
            return block_table, block_table.max_num_blocks_per_req

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        attn_groups=[[SimpleNamespace(metadata_builders=[_Builder()])]],
        _registered_h2d_sources=set(),
        _free_h2d_sources={},
        _unfenced_h2d_sources=[],
        _unified_kv_layout=False,
    )
    ctx = attention_metadata.AttentionMetadataBuilderContext(
        num_reqs=num_reqs,
        start_index=start_index,
        use_max_model_len=True,
        seq_lens=torch.ones((4,), dtype=torch.int32),
        query_start_loc=torch.zeros((5,), dtype=torch.int32),
        request_distribution=torch.zeros((3,), dtype=torch.int32),
        position_ids_override=torch.zeros((4,), dtype=torch.int32) if dummy else None,
    )
    return runner, ctx


@pytest.fixture()
def restore_block_table():
    orig = {
        name: BlockTable.__dict__[name] for name in kernel_block_table._ROW_MUTATORS
    }
    had_flag = "_tpu_rows_versioned" in BlockTable.__dict__
    orig_flag = BlockTable.__dict__.get("_tpu_rows_versioned")
    yield
    for name, fn in orig.items():
        setattr(BlockTable, name, fn)
    if had_flag:
        BlockTable._tpu_rows_versioned = orig_flag  # type: ignore[attr-defined]
    elif "_tpu_rows_versioned" in BlockTable.__dict__:
        delattr(BlockTable, "_tpu_rows_versioned")


def test_install_block_table_versions_and_all_mutators(restore_block_table):
    bt = _make_block_table()
    # Disabled: stays unversioned.
    kernel_block_table.install_block_table_versions(enabled=False)
    assert kernel_block_table.block_table_version(bt) is None

    kernel_block_table.install_block_table_versions(enabled=True)
    # Idempotent: calling twice does not double-wrap.
    wrapped_append = BlockTable.__dict__["append_row"]
    kernel_block_table.install_block_table_versions(enabled=True)
    assert BlockTable.__dict__["append_row"] is wrapped_append

    # Non-BlockTable objects always return None (safe fallback to byte hashing).
    assert kernel_block_table.block_table_version(SimpleNamespace()) is None

    assert kernel_block_table.block_table_version(bt) == 0
    prev = 0
    for mut in (
        lambda: bt.add_row([1, 2], 0),
        lambda: bt.append_row([3], 0),
        lambda: bt.move_row(0, 1),
        lambda: bt.swap_row(0, 1),
        lambda: bt.clear_row(0),
        lambda: bt.clear(),
    ):
        mut()
        cur = kernel_block_table.block_table_version(bt)
        assert cur is not None and cur > prev
        prev = cur

    # KernelBlockTable inherits the version bump via super().append_row().
    if "kernel_block_size" not in inspect.signature(BlockTable.__init__).parameters:
        kbt = kernel_block_table.KernelBlockTable.from_block_table(
            _make_block_table(block_size=256), kernel_block_size=128
        )
    else:
        kbt = kernel_block_table.KernelBlockTable(
            block_size=128,
            max_num_reqs=8,
            max_num_blocks_per_req=16,
            max_num_batched_tokens=64,
            pin_memory=False,
            device=torch.device("cpu"),
            kernel_block_size=128,
            cp_kv_cache_interleave_size=1,
        )
        kbt.kv_cache_block_size = 256
        kbt.blocks_per_kv_block = 2
    assert kernel_block_table.block_table_version(kbt) == 0
    kbt.append_row([5], 0)
    assert kernel_block_table.block_table_version(kbt) == 1
    # Empty append_row returns early without bumping.
    kbt.append_row([], 0)
    assert kernel_block_table.block_table_version(kbt) == 1


def test_fast_reuse_live_bytes_mode(monkeypatch, restore_block_table):
    monkeypatch.setattr(envs, "TPU_REUSE_UNCHANGED_BLOCK_TABLES", True)
    monkeypatch.setattr(envs, "TPU_HOST_PREP_REUSE", True)
    monkeypatch.setattr(envs, "TPU_HOST_PREP_REUSE_VERSION", False)

    bt = _make_block_table(max_reqs=4, max_blocks=4)
    bt.add_row([10, 11], 0)
    bt.add_row([20], 1)

    alloc_calls = 0
    orig_zeros = attention_metadata.zeros_h2d_source

    def counting_zeros(runner, numel, *a, **kw):
        nonlocal alloc_calls
        alloc_calls += 1
        return orig_zeros(runner, numel, *a, **kw)

    monkeypatch.setattr(attention_metadata, "zeros_h2d_source", counting_zeros)

    runner, ctx1 = _make_runner_and_ctx(bt, num_reqs=2)
    attention_metadata.stage_block_table_uploads(runner, ctx1, num_reqs_padded=4)
    assert alloc_calls == 1
    t1 = ctx1.staged_block_tables[0]

    # Identical state -> fast-reuse hit skips zeros_h2d_source & H2D upload!
    _, ctx2 = _make_runner_and_ctx(bt, num_reqs=2)
    attention_metadata.stage_block_table_uploads(runner, ctx2, num_reqs_padded=4)
    assert alloc_calls == 1
    assert ctx2.staged_block_tables[0].data_ptr() == t1.data_ptr()

    # Mutating a live row -> miss, new upload reflects updated block id.
    bt.append_row([12], 0)
    _, ctx3 = _make_runner_and_ctx(bt, num_reqs=2)
    attention_metadata.stage_block_table_uploads(runner, ctx3, num_reqs_padded=4)
    assert alloc_calls == 2
    assert ctx3.staged_block_tables[0].view(4, 4)[0, 2].item() == 12

    # Dummy run vs real run must not alias.
    _, ctx_dummy = _make_runner_and_ctx(bt, num_reqs=2, dummy=True)
    attention_metadata.stage_block_table_uploads(runner, ctx_dummy, num_reqs_padded=4)
    assert alloc_calls == 3
    assert int(ctx_dummy.staged_block_tables[0].sum().item()) == 0


def test_fast_reuse_version_mode_and_bypasses(monkeypatch, restore_block_table):
    monkeypatch.setattr(envs, "TPU_REUSE_UNCHANGED_BLOCK_TABLES", True)
    monkeypatch.setattr(envs, "TPU_HOST_PREP_REUSE", True)
    monkeypatch.setattr(envs, "TPU_HOST_PREP_REUSE_VERSION", True)
    kernel_block_table.install_block_table_versions(enabled=True)

    bt = _make_block_table(max_reqs=4, max_blocks=4)
    bt.add_row([1, 2], 0)

    alloc_calls = 0
    orig_zeros = attention_metadata.zeros_h2d_source

    def counting_zeros(runner, numel, *a, **kw):
        nonlocal alloc_calls
        alloc_calls += 1
        return orig_zeros(runner, numel, *a, **kw)

    monkeypatch.setattr(attention_metadata, "zeros_h2d_source", counting_zeros)

    runner, ctx1 = _make_runner_and_ctx(bt, num_reqs=1)
    attention_metadata.stage_block_table_uploads(runner, ctx1, num_reqs_padded=4)
    assert alloc_calls == 1
    first_ptr = ctx1.staged_block_tables[0].data_ptr()

    # Unchanged version hits without re-allocating.
    _, ctx2 = _make_runner_and_ctx(bt, num_reqs=1)
    attention_metadata.stage_block_table_uploads(runner, ctx2, num_reqs_padded=4)
    assert alloc_calls == 1
    assert ctx2.staged_block_tables[0].data_ptr() == first_ptr

    # Every mutator bumps version and forces fresh upload.
    bt.append_row([7], 0)
    _, ctx3 = _make_runner_and_ctx(bt, num_reqs=1)
    attention_metadata.stage_block_table_uploads(runner, ctx3, num_reqs_padded=4)
    assert alloc_calls == 2
    assert ctx3.staged_block_tables[0].view(4, 4)[0, 2].item() == 7

    # Changing num_reqs, num_reqs_padded, or target_num_blocks must miss.
    _, ctx_nreqs = _make_runner_and_ctx(bt, num_reqs=2)
    attention_metadata.stage_block_table_uploads(runner, ctx_nreqs, num_reqs_padded=4)
    assert alloc_calls == 3

    _, ctx_pad = _make_runner_and_ctx(bt, num_reqs=2)
    attention_metadata.stage_block_table_uploads(runner, ctx_pad, num_reqs_padded=8)
    assert alloc_calls == 4

    orig_geom = runner.attn_groups[0][0].metadata_builders[0]._block_table_geometry
    runner.attn_groups[0][0].metadata_builders[0]._block_table_geometry = (
        lambda c: (bt, 2)
    )
    _, ctx_tnb = _make_runner_and_ctx(bt, num_reqs=2)
    attention_metadata.stage_block_table_uploads(runner, ctx_tnb, num_reqs_padded=8)
    assert alloc_calls == 5
    runner.attn_groups[0][0].metadata_builders[0]._block_table_geometry = orig_geom

    # LUT-only and cache_tag-only must each bypass fast reuse independently.
    _, ctx_base = _make_runner_and_ctx(bt, num_reqs=1)
    attention_metadata.stage_block_table_uploads(runner, ctx_base, num_reqs_padded=4)
    assert alloc_calls == 6

    lut = np.arange(32, dtype=np.int32) + 100
    _, ctx_lut_only = _make_runner_and_ctx(bt, num_reqs=1)
    attention_metadata.stage_block_table_uploads(
        runner, ctx_lut_only, num_reqs_padded=4, block_id_lut=lut, cache_tag=""
    )
    assert alloc_calls == 7
    assert ctx_lut_only.staged_block_tables[0].view(4, 4)[0, 0].item() == 101

    _, ctx_tag_only = _make_runner_and_ctx(bt, num_reqs=1)
    attention_metadata.stage_block_table_uploads(
        runner, ctx_tag_only, num_reqs_padded=4, block_id_lut=None, cache_tag="draft"
    )
    assert alloc_calls == 8

    # Raw walk still hits its cached entry (untouched by LUT/tag walks).
    _, ctx4 = _make_runner_and_ctx(bt, num_reqs=1)
    attention_metadata.stage_block_table_uploads(runner, ctx4, num_reqs_padded=4)
    assert alloc_calls == 8
    assert ctx4.staged_block_tables[0].view(4, 4)[0, 0].item() == 1

    # Changing start_index misses even with same version.
    _, ctx5 = _make_runner_and_ctx(bt, num_reqs=1, start_index=1)
    attention_metadata.stage_block_table_uploads(runner, ctx5, num_reqs_padded=4)
    assert alloc_calls == 9

    # Replacing with a distinct BlockTable instance must miss fast reuse.
    bt2 = _make_block_table(max_reqs=4, max_blocks=4)
    runner.attn_groups[0][0].metadata_builders[0]._block_table_geometry = (
        lambda c: (bt2, bt2.max_num_blocks_per_req)
    )
    _, ctx_bt2 = _make_runner_and_ctx(bt2, num_reqs=1, start_index=1)
    attention_metadata.stage_block_table_uploads(runner, ctx_bt2, num_reqs_padded=4)
    assert alloc_calls == 10

    # Turning TPU_HOST_PREP_REUSE off disables fast reuse cleanly.
    monkeypatch.setattr(envs, "TPU_HOST_PREP_REUSE", False)
    _, ctx6 = _make_runner_and_ctx(bt2, num_reqs=1, start_index=1)
    attention_metadata.stage_block_table_uploads(runner, ctx6, num_reqs_padded=4)
    assert alloc_calls == 11
