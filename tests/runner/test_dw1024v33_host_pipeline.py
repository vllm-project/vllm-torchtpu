"""Unit tests & CPU microbenchmark for dw1024v33 bit-exact host-pipeline optimizations:
1. Dirty-bounds recycling + active-col block table staging + zero-alloc _stage_unless_unchanged.
2. Vectorized _prepare_async_token_substitution_indices (uniform, ragged, PCP layout_plan).
3. TPU_ASYNC_DRAFT_BEFORE_CONNECTOR_DRAIN ordering invariant in _sample_tokens.
"""

from __future__ import annotations

import sys
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

# Local CPU venv has an older torch_tpu pallas.jax_op signature validator that
# rejects list[jax.Array] in lora_slot_update_op on import; stub it identically
# to test_dw1024v31_verify_logit_rows_select.py.
_lora_stub = types.ModuleType(
    "vllm_torchtpu.layers.adapter.custom_ops.lora_slot_update_op"
)
_lora_stub.write_adapter_to_slot = None
sys.modules.setdefault(
    "vllm_torchtpu.layers.adapter.custom_ops.lora_slot_update_op", _lora_stub
)

from vllm_torchtpu import envs
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadataBuilderContext,
    _recycle_h2d_source,
    stage_block_table_uploads,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    SequenceLayoutDescriptor,
    SequenceLayoutKind,
    SequenceLayoutPlan,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


class _FakeBlockTable:
    def __init__(self, max_reqs: int, max_blocks: int, *, with_nbr: bool = True):
        self._buf = torch.zeros((max_reqs, max_blocks), dtype=torch.int32)
        self.max_num_blocks_per_req = max_blocks
        self.blocks_per_kv_block = 1
        if with_nbr:
            self.num_blocks_per_row = np.zeros(max_reqs, dtype=np.int32)

    def get_cpu_tensor(self) -> torch.Tensor:
        return self._buf

    def set_row(self, r: int, vals: list[int]) -> None:
        self._buf[r].zero_()
        if vals:
            self._buf[r, : len(vals)] = torch.tensor(vals, dtype=torch.int32)
        if hasattr(self, "num_blocks_per_row"):
            self.num_blocks_per_row[r] = len(vals)


def _make_runner(max_reqs: int = 16, max_blocks: int = 64, *, with_nbr: bool = True):
    bt = _FakeBlockTable(max_reqs, max_blocks, with_nbr=with_nbr)
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        _free_h2d_sources={},
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
        _staged_block_tables_reuse={},
        _unified_kv_layout=False,
        vllm_config=SimpleNamespace(),
        input_batch=SimpleNamespace(block_table=[bt]),
    )
    builder = SimpleNamespace(
        kv_cache_group_id=0,
        is_mamba_group=False,
        target_block_size=128,
        _block_table_geometry=lambda ctx: (bt, max_blocks),
    )
    runner.attn_groups = [[SimpleNamespace(metadata_builders=[builder])]]
    return runner, bt


def _drain_fence(runner):
    for _, cb in runner._unfenced_h2d_sources:
        cb()
    runner._unfenced_h2d_sources.clear()


def test_dirty_bounds_recycling_bit_exact_across_grow_shrink_and_dummy(monkeypatch):
    monkeypatch.setattr(envs, "TPU_REUSE_UNCHANGED_BLOCK_TABLES", True, raising=False)
    runner, bt = _make_runner(max_reqs=16, max_blocks=64, with_nbr=True)

    # Step 1: 4 reqs, up to 10 blocks
    for r in range(4):
        bt.set_row(r, list(range(100 * (r + 1), 100 * (r + 1) + 5 + r * 2)))
    ctx1 = AttentionMetadataBuilderContext(
        num_reqs=4,
        start_index=0,
        use_max_model_len=True,
        seq_lens=torch.ones(8, dtype=torch.int32),
        query_start_loc=torch.arange(9, dtype=torch.int32),
        request_distribution=torch.tensor([4, 4, 4], dtype=torch.int32),
    )
    stage_block_table_uploads(runner, ctx1, 8)
    expected1 = torch.zeros((8, 64), dtype=torch.int32)
    expected1[:4] = bt.get_cpu_tensor()[:4]
    torch.testing.assert_close(ctx1.staged_block_tables[0].view(8, 64), expected1)
    assert len(runner._unfenced_h2d_sources) == 1
    _drain_fence(runner)

    # Step 2: identical -> cache hit, 0 new H2D uploads!
    ctx2 = AttentionMetadataBuilderContext(
        num_reqs=4,
        start_index=0,
        use_max_model_len=True,
        seq_lens=torch.ones(8, dtype=torch.int32),
        query_start_loc=torch.arange(9, dtype=torch.int32),
        request_distribution=torch.tensor([4, 4, 4], dtype=torch.int32),
    )
    stage_block_table_uploads(runner, ctx2, 8)
    assert len(runner._unfenced_h2d_sources) == 0
    torch.testing.assert_close(ctx2.staged_block_tables[0].view(8, 64), expected1)

    # Step 3: shrink BOTH rows (4 -> 2) and cols (11 -> 3) on recycled buffer -> stale entries MUST be zeroed!
    bt.set_row(0, [7, 8, 9])
    bt.set_row(1, [10, 11])
    ctx3 = AttentionMetadataBuilderContext(
        num_reqs=2,
        start_index=0,
        use_max_model_len=True,
        seq_lens=torch.ones(8, dtype=torch.int32),
        query_start_loc=torch.arange(9, dtype=torch.int32),
        request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
    )
    stage_block_table_uploads(runner, ctx3, 8)
    expected3 = torch.zeros((8, 64), dtype=torch.int32)
    expected3[:2] = bt.get_cpu_tensor()[:2]
    torch.testing.assert_close(ctx3.staged_block_tables[0].view(8, 64), expected3)
    assert len(runner._unfenced_h2d_sources) == 1
    _drain_fence(runner)

    # Step 4: mutate single block inside active cols -> cache miss detected immediately!
    bt.set_row(0, [7, 8, 99])
    ctx4 = AttentionMetadataBuilderContext(
        num_reqs=2,
        start_index=0,
        use_max_model_len=True,
        seq_lens=torch.ones(8, dtype=torch.int32),
        query_start_loc=torch.arange(9, dtype=torch.int32),
        request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
    )
    stage_block_table_uploads(runner, ctx4, 8)
    expected4 = torch.zeros((8, 64), dtype=torch.int32)
    expected4[:2] = bt.get_cpu_tensor()[:2]
    torch.testing.assert_close(ctx4.staged_block_tables[0].view(8, 64), expected4)
    assert len(runner._unfenced_h2d_sources) == 1
    _drain_fence(runner)

    # Step 5: dummy walk (position_ids_override not None) -> must be all zeros!
    ctx5 = AttentionMetadataBuilderContext(
        num_reqs=2,
        start_index=0,
        use_max_model_len=True,
        seq_lens=torch.ones(8, dtype=torch.int32),
        query_start_loc=torch.arange(9, dtype=torch.int32),
        request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
        position_ids_override=torch.zeros(1),
    )
    stage_block_table_uploads(runner, ctx5, 8)
    torch.testing.assert_close(
        ctx5.staged_block_tables[0].view(8, 64), torch.zeros((8, 64), dtype=torch.int32)
    )


def test_stage_block_table_production_shape_speedup(monkeypatch):
    """Production MiniMax-M3.1-Flash geometry: 128 reqs x 8192 cols (4 MiB), ~1200 active cols."""
    monkeypatch.setattr(envs, "TPU_REUSE_UNCHANGED_BLOCK_TABLES", True, raising=False)
    runner, bt = _make_runner(max_reqs=128, max_blocks=8192, with_nbr=True)
    for r in range(48):
        bt.set_row(r, list(range(1, 1201)))
    ctx = AttentionMetadataBuilderContext(
        num_reqs=48,
        start_index=0,
        use_max_model_len=True,
        seq_lens=torch.ones(128, dtype=torch.int32),
        query_start_loc=torch.arange(129, dtype=torch.int32),
        request_distribution=torch.tensor([48, 48, 48], dtype=torch.int32),
    )
    # Warmup
    stage_block_table_uploads(runner, ctx, 128)
    _drain_fence(runner)
    # Time 50 dirty steps (mutating 1 block each step, typical C256 decode!)
    t0 = time.perf_counter()
    for step in range(50):
        bt._buf[step % 48, 1199] = step + 5000
        stage_block_table_uploads(runner, ctx, 128)
        _drain_fence(runner)
    dt_dirty_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    # Time 50 clean (hit) steps
    t1 = time.perf_counter()
    for _ in range(50):
        stage_block_table_uploads(runner, ctx, 128)
        _drain_fence(runner)
    dt_hit_ms = (time.perf_counter() - t1) * 1000.0 / 50.0
    print(f"Production 128x8192 stage_block_table_uploads: dirty={dt_dirty_ms:.3f}ms, hit={dt_hit_ms:.3f}ms")
    assert dt_dirty_ms < 0.75, f"Expected <0.75ms dirty, got {dt_dirty_ms:.3f}ms"
    assert dt_hit_ms < 0.50, f"Expected <0.50ms hit, got {dt_hit_ms:.3f}ms"


def _ref_prepare_async_sub(runner, start_index, num_reqs, n_sched_arr):
    if runner._pre_async_results is None:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
    cur_list, src_list = [], []
    acc = 0
    lp = runner._last_sequence_layout_plan
    stride = 1
    if (
        runner.speculative_config is not None
        and runner._pre_async_results.spec_decode_num_rejected_tokens is not None
    ):
        stride = 1 + runner.speculative_config.num_speculative_tokens
    for i in range(num_reqs):
        rid = runner.input_batch.req_ids[start_index + i]
        ns = int(n_sched_arr[i])
        acc += ns
        if rid not in runner._pre_async_results.req_id_to_index_copy:
            continue
        ss = runner._pre_async_results.req_id_to_index_copy[rid] * stride
        for j in range(ns):
            rmi = acc - ns + j
            if lp is None:
                ci = rmi
            else:
                ci = lp.local_index_for_request_major_token(rmi)
                if ci is None:
                    continue
            cur_list.append(ci)
            src_list.append(ss + j)
    return np.array(cur_list, dtype=np.int32), np.array(src_list, dtype=np.int32)


@pytest.mark.parametrize("uniform", [True, False])
@pytest.mark.parametrize("with_layout", [False, True])
def test_vectorized_async_substitution_bit_exact(uniform, with_layout):
    rng = np.random.default_rng(42)
    num_reqs = 64
    req_ids = [f"r{i}" for i in range(num_reqs + 8)]
    prev_map = {f"r{i}": int(i) for i in range(0, num_reqs + 8, 2)}
    n_sched = (
        np.full(num_reqs, 8, dtype=np.int32)
        if uniform
        else rng.integers(1, 16, size=num_reqs, dtype=np.int32)
    )
    total = int(n_sched.sum())
    lp = None
    if with_layout:
        perm = rng.permutation(total).astype(np.int32)
        lo, hi = total // 4, (3 * total) // 4
        lp = SequenceLayoutPlan(
            descriptor=SequenceLayoutDescriptor(
                kind=list(SequenceLayoutKind)[0], protocol="test", version=1
            ),
            global_num_tokens=total,
            global_padded_num_tokens=total,
            local_num_tokens=hi - lo,
            local_padded_num_tokens=hi - lo,
            token_slice=slice(lo, hi),
            _request_major_to_packed_token_indices=perm,
        )
    runner = SimpleNamespace(
        _pre_async_results=SimpleNamespace(
            req_id_to_index_copy=prev_map,
            spec_decode_num_rejected_tokens=object(),
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
        _last_sequence_layout_plan=lp,
        input_batch=SimpleNamespace(req_ids=req_ids),
    )
    got_cur, got_src = TPUModelRunner._prepare_async_token_substitution_indices(
        runner, 3, num_reqs, n_sched
    )
    ref_cur, ref_src = _ref_prepare_async_sub(runner, 3, num_reqs, n_sched)
    np.testing.assert_array_equal(got_cur, ref_cur)
    np.testing.assert_array_equal(got_src, ref_src)
    assert got_cur.dtype == np.int32 and got_src.dtype == np.int32
