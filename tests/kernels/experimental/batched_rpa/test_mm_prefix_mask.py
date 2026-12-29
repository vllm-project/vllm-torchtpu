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
"""CPU tests for batched RPA's mm ranges: QK mask, KV-block bound, and admission.

The full kernel needs a TPU; these cover the pure-JAX pieces that decide which
KV positions each query sees. The expected masks follow upstream vLLM's
mm_prefix rule, `(causal OR same range) AND not before the sliding window`.
"""

import types

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from tests.kernels.experimental.batched_rpa.batched_rpa_test_utils import (
    BKV_SZ,
    BQ_SZ,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    make_cfgs,
    patch_tpu_7x_info,
    validate_inputs,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs,
    kernel,
    schedule,
    wrapper,
)

MAX_RANGES = 3
_EMPTY = (-1, -1)

# (q_base, k_id, total_kv_len, mm ranges) per batch element:
# - a range that starts before the Q block (cached prefix) and runs past the tile;
# - the same Q block against a later tile, which only the range reaches;
# - two ranges that start inside one Q block, around an empty slot;
# - no range at all;
# - a range that runs past the sequence's last, partial tile;
# - a Q block before a later tile (q_base < k_id) whose range starts mid-Q-block,
#   so queries before the range must keep kv_iota == 0 masked (reach == -1).
_SEQS = [
    (32, 32, 128, [(24, 100), _EMPTY, _EMPTY]),
    (32, 96, 128, [(24, 100), _EMPTY, _EMPTY]),
    (64, 64, 96, [(66, 70), _EMPTY, (74, 90)]),
    (48, 32, 64, [_EMPTY, _EMPTY, _EMPTY]),
    (96, 96, 112, [(100, 120), _EMPTY, _EMPTY]),
    (32, 64, 128, [(42, 80), _EMPTY, _EMPTY]),
]


def _make_cfgs(**kwargs) -> configs.RpaConfigs:
    kwargs.setdefault("max_mm_ranges", MAX_RANGES)
    return make_cfgs(len(_SEQS), **kwargs)


def _sees(q_pos, k_pos, ranges, total, sliding_window):
    """Whether the query at q_pos attends to the key at k_pos."""
    sees = k_pos <= q_pos
    for start, end in ranges:
        if start < end:
            q_in = (start <= q_pos) & (q_pos <= end)
            k_in = (start <= k_pos) & (k_pos <= end)
            sees = sees | (q_in & k_in)
    sees = sees & (k_pos < total)
    if sliding_window is not None:
        sees = sees & (q_pos - k_pos < sliding_window)
    return sees


def _mm_ranges_ref():
    return jnp.asarray([x for *_, rs in _SEQS for r in rs for x in r], jnp.int32)


def _schedule_ref():
    q_idx = [q_base // BQ_SZ for q_base, *_ in _SEQS]
    k_idx = [k_id // BKV_SZ for _, k_id, *_ in _SEQS]
    return types.SimpleNamespace(
        s_idx=jnp.arange(len(_SEQS), dtype=jnp.int32)[None],
        q_idx=jnp.asarray([q_idx], jnp.int32),
        k_idx=jnp.asarray([k_idx], jnp.int32),
    )


def _masks(cfgs, bq_start):
    zeros = jnp.zeros((len(_SEQS),), jnp.int32)
    step_meta = kernel.fetch_compute_metadata(
        0, _schedule_ref(), zeros, zeros, _mm_ranges_ref(), cfgs=cfgs
    )
    counts = [min(max(total - k_id, 0), BKV_SZ) for _, k_id, total, _ in _SEQS]
    stitch_meta = kernel.StitchMetadata(
        bkv_sz_frm_cache=[jnp.int32(0) for _ in counts],
        bkv_sz_frm_new=[jnp.int32(c) for c in counts],
        new_kv_len_start=[jnp.int32(0) for _ in counts],
    )
    rows = (BQ_SZ - bq_start) * cfgs.aligned_num_q_heads_per_kv_head
    return kernel.generate_mask(
        (len(_SEQS), NUM_KV_HEADS, rows, BKV_SZ),
        bq_start=bq_start,
        step_meta=step_meta,
        stitch_meta=stitch_meta,
        cfgs=cfgs,
    )


# Windows that cut through the first range (77 positions), one that covers
# every range whole, and none.
@pytest.mark.parametrize("sliding_window", [None, 4, 20, 1000])
@pytest.mark.parametrize("bq_start", [0, 8])
def test_generate_mask(bq_start, sliding_window):
    cfgs = _make_cfgs(sliding_window=sliding_window)
    heads = cfgs.aligned_num_q_heads_per_kv_head
    masks = _masks(cfgs, bq_start)
    for actual, (q_base, k_id, total, ranges) in zip(masks, _SEQS):
        rows = (BQ_SZ - bq_start) * heads
        q_pos = q_base + bq_start + np.arange(rows)[:, None] // heads
        k_pos = k_id + np.arange(BKV_SZ)[None, :]
        want = _sees(q_pos, k_pos, ranges, total, sliding_window)
        np.testing.assert_array_equal(
            np.asarray(actual), np.broadcast_to(want, (NUM_KV_HEADS, rows, BKV_SZ))
        )


def test_mask_reaches_later_keys_only_inside_a_range():
    mm_mask = np.asarray(_masks(_make_cfgs(), bq_start=0)[2])[0]
    causal_mask = np.asarray(_masks(_make_cfgs(max_mm_ranges=0), bq_start=0)[2])[0]
    assert not np.array_equal(mm_mask, causal_mask)
    heads = _make_cfgs().aligned_num_q_heads_per_kv_head
    row = lambda q_pos: mm_mask[(q_pos - 64) * heads]  # noqa: E731
    assert row(65)[:2].all() and not row(65)[2:].any()  # before both: causal
    assert row(66)[:7].all() and not row(66)[7:].any()  # (66, 70): keys to 70
    assert row(72)[:9].all() and not row(72)[9:].any()  # between: causal
    assert row(74)[:27].all() and not row(74)[27:].any()  # (74, 90): keys to 90


def test_no_ranges_matches_the_causal_mask():
    with_ranges = _masks(_make_cfgs(), bq_start=0)[3]
    without = _masks(_make_cfgs(max_mm_ranges=0), bq_start=0)[3]
    np.testing.assert_array_equal(np.asarray(with_ranges), np.asarray(without))


@pytest.mark.parametrize("seed", range(20))
def test_end_k_idx_covers_exactly_the_keys_the_mask_allows(seed):
    rng = np.random.default_rng(seed)
    cfgs = _make_cfgs()
    total = int(rng.integers(BQ_SZ, 12 * BKV_SZ))
    # Sorted, disjoint ranges inside the sequence, in random slots.
    cuts = np.sort(rng.choice(total, size=2 * MAX_RANGES, replace=False))
    ranges = [(int(cuts[2 * i]), int(cuts[2 * i + 1])) for i in range(MAX_RANGES)]
    for i in rng.choice(MAX_RANGES, size=int(rng.integers(0, 3)), replace=False):
        ranges[i] = _EMPTY
    table = np.full((len(_SEQS), MAX_RANGES, 2), -1, np.int32)
    s_idx = int(rng.integers(len(_SEQS)))
    table[s_idx] = ranges
    computer = schedule.BaseMetadataComputer(
        None, None, None, cfgs=cfgs, extra_refs=(jnp.asarray(table.reshape(-1)),)
    )
    num_k = -(-total // BKV_SZ)
    for q_first in range(0, total, BQ_SZ):
        q_sz_task = min(BQ_SZ, total - q_first)
        q_pos = q_first + np.arange(q_sz_task)[:, None]
        k_pos = np.arange(num_k * BKV_SZ)[None, :]
        last_key = np.nonzero(_sees(q_pos, k_pos, ranges, total, None).any(0))[0][-1]
        mm_reach = computer.mm_reach(s_idx, q_first, q_first + q_sz_task - 1)
        end_k_idx = schedule.get_end_k_idx(
            q_offset=0,
            q_idx=q_first // BQ_SZ,
            q_sz_task=q_sz_task,
            num_k=num_k,
            cfgs=cfgs,
            mm_reach=mm_reach,
        )
        assert int(end_k_idx) == last_key // BKV_SZ + 1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(causal=False),
        dict(cp_group_size=2, attention_scope=configs.AttentionScope.CACHE_ONLY),
        dict(attention_scope=configs.AttentionScope.CACHE_ONLY),
        dict(attention_scope=configs.AttentionScope.NEW_TOKENS_ONLY),
    ],
    ids=["noncausal", "cp", "cache_only", "new_tokens_only"],
)
def test_mm_ranges_reject_unsupported_features(kwargs):
    with pytest.raises(NotImplementedError, match="mm ranges"):
        validate_inputs(_make_cfgs(**kwargs))
    validate_inputs(_make_cfgs(max_mm_ranges=0, **kwargs))


def test_mm_ranges_reject_negative_count():
    with pytest.raises(ValueError, match="max_mm_ranges >= 0"):
        validate_inputs(_make_cfgs(max_mm_ranges=-1))


def test_mm_ranges_pass_validation_with_a_sliding_window():
    validate_inputs(_make_cfgs(sliding_window=1024))


def test_mm_ranges_reject_smem_overflow():
    # At 1024 sequences, 34 ranges still fit (>= 128 steps); 35 ranges leave
    # fewer than num_lanes (128) positive steps (pinning the lane threshold,
    # not just <= 0); and 41 ranges exhaust the schedule SMEM budget outright.
    validate_inputs(make_cfgs(1024, max_mm_ranges=34, batch_size=2))
    below_lane = make_cfgs(1024, max_mm_ranges=35, batch_size=2)
    with patch_tpu_7x_info():
        num_lanes = pltpu.get_tpu_info().num_lanes
        assert 1 <= below_lane._raw_max_steps_ub(below_lane.mm_ranges) < num_lanes
    with pytest.raises(ValueError, match="SMEM"):
        validate_inputs(below_lane)
    with pytest.raises(ValueError, match="SMEM"):
        validate_inputs(make_cfgs(1024, max_mm_ranges=41, batch_size=2))


@pytest.mark.parametrize("max_mm_ranges", [16, 32])
def test_mm_ranges_preserve_twice_causal_schedule_hbm_capacity(max_mm_ranges):
    kw = dict(
        batch_size=2,
        bkv_sz=256,
        page_size=128,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
    )
    causal = make_cfgs(1024, max_mm_ranges=0, **kw)
    mm = make_cfgs(1024, max_mm_ranges=max_mm_ranges, **kw)
    decode_causal = make_cfgs(1024, max_mm_ranges=0, mode=configs.RpaCase.DECODE, **kw)
    decode_mm = make_cfgs(
        1024, max_mm_ranges=max_mm_ranges, mode=configs.RpaCase.DECODE, **kw
    )
    with patch_tpu_7x_info():
        assert mm.max_steps_ub < causal.max_steps_ub
        assert decode_mm.max_steps_ub == decode_causal.max_steps_ub
        causal_cap = causal.max_steps_ub * causal.max_schedule_size_multiplier
        mm_cap = mm.max_steps_ub * mm.max_schedule_size_multiplier
        if max_mm_ranges == 16:
            # Non-divisible case: fails if floor division replaces pl.cdiv.
            assert (2 * causal_cap) % mm.max_steps_ub != 0
        assert mm_cap >= 2 * causal_cap
    validate_inputs(mm)


@pytest.mark.parametrize(
    ("bad_shape", "bad_dtype"),
    [
        ((len(_SEQS), 2), jnp.int32),
        ((len(_SEQS) + 1, MAX_RANGES, 2), jnp.int32),
        ((len(_SEQS), MAX_RANGES, 3), jnp.int32),
        ((len(_SEQS), MAX_RANGES, 2), jnp.float32),
    ],
    ids=["2d", "wrong_seqs", "wrong_last_dim", "wrong_dtype"],
)
def test_wrapper_rejects_malformed_mm_prefix_ranges(bad_shape, bad_dtype):
    seqs = len(_SEQS)
    q = jnp.zeros((seqs * BQ_SZ, NUM_Q_HEADS, 128), jnp.bfloat16)
    k = jnp.zeros((seqs * BQ_SZ, NUM_KV_HEADS, 128), jnp.bfloat16)
    kv_cache = jnp.zeros((4, 16, 2, 2, 128), jnp.bfloat16)
    with patch_tpu_7x_info(), pytest.raises(ValueError, match="mm_prefix_ranges"):
        wrapper.ragged_paged_attention(
            q,
            k,
            k,
            kv_cache,
            jnp.zeros((seqs,), jnp.int32),
            jnp.zeros((2 * seqs,), jnp.int32),
            jnp.zeros((seqs + 1,), jnp.int32),
            jnp.zeros((3,), jnp.int32),
            vmem_limit_bytes=64 * 1024 * 1024,
            mm_prefix_ranges=jnp.zeros(bad_shape, bad_dtype),
        )


def test_only_mixed_reads_mm_ranges():
    decode = _make_cfgs(mode=configs.RpaCase.DECODE)
    mixed = _make_cfgs()
    assert decode.mm_ranges == 0 and mixed.mm_ranges == MAX_RANGES
    with patch_tpu_7x_info():
        base = _make_cfgs(max_mm_ranges=0).max_schedule_size_multiplier
        assert decode.max_schedule_size_multiplier == base
        assert mixed.max_schedule_size_multiplier == 2 * base
    assert "-mm" not in kernel.get_kernel_name(decode)
    assert kernel.get_kernel_name(mixed).endswith(f"-mm{MAX_RANGES}")
