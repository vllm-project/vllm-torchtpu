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
"""Interior decode steps: no masks, no stitch, static page copies.

Each kernel case runs the batched kernel on the same inputs with the options
off (masks, stitches and per-page copy lookups on every step) and on. Outputs
and KV caches must be bitwise equal. A control poisons each option's fast
branch and checks that the outputs change, so the branch runs.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.qwen3_5.experimental.kernels.batched_rpa import (
    bref_override,
    configs,
    kernel,
    wrapper,
)

_FP8 = jnp.dtype("float8_e4m3fn")
_VERIFY = configs.BlockSizes(bq_sz=4, bq_c_sz=4, bkv_sz=3072, batch_size=4)
_ONE = configs.BlockSizes(bq_sz=1, bq_c_sz=1, bkv_sz=3072, batch_size=4)
_ALL_ON = {
    "unmasked_interior_blocks": True,
    "static_full_block_copies": True,
}

# Histories around the 3072-token block edges, short ones and 128K contexts.
_HIST = [
    131068,
    3068,
    3069,
    70000,
    255,
    131000,
    6140,
    1,
    9000,
    120001,
    4093,
    50000,
    132099,
    3072,
    6144,
    0,
    128,
    129,
    9215,
    9216,
    9217,
    40000,
    132099,
]


def _run(
    *,
    histories,
    q_lens,
    live,
    page_size=128,
    block=_VERIFY,
    window=4,
    num_q_heads=16,
    num_kv_heads=1,
    head_dim=256,
    dtype=_FP8,
    layout=configs.KVLayout.SEQ_ALONG_LANE,
    sm_scale=1 / 16,
    k_scale=1.0,
    v_scale=1.0,
    pages_per_seq=None,
):
    num_seqs = len(histories)
    used = [(h + q + page_size - 1) // page_size for h, q in zip(histories, q_lens)]
    total_pages = sum(used) + 1
    if pages_per_seq is None:
        pages_per_seq = max(used) + 1
    shape = wrapper.get_kv_cache_shape(
        total_pages, page_size, num_kv_heads, head_dim, dtype, kv_layout=layout
    )
    rng = np.random.default_rng(1)
    table = np.zeros((num_seqs, pages_per_seq), np.int32)
    perm = rng.permutation(total_pages).astype(np.int32)
    start = 0
    for s in range(num_seqs):
        table[s, : used[s]] = perm[start : start + used[s]]
        start += used[s]
    keys = jax.random.split(jax.random.key(2), 4)
    tokens = max(int(sum(q_lens)), 1)
    cache = jax.random.normal(keys[0], shape, jnp.float32).astype(dtype)
    q = (jax.random.normal(keys[1], (tokens, num_q_heads, head_dim)) * 3).astype(
        jnp.bfloat16
    )
    k = jax.random.normal(keys[2], (tokens, num_kv_heads, head_dim)).astype(dtype)
    v = jax.random.normal(keys[3], (tokens, num_kv_heads, head_dim)).astype(dtype)
    cu = jnp.asarray(np.concatenate(([0], np.cumsum(q_lens))), jnp.int32)
    kv_lens = jnp.asarray(np.asarray(histories) + np.asarray(q_lens), jnp.int32)
    dist = jnp.array([live] * 3, jnp.int32)

    def call(options):
        out, new_cache = wrapper.ragged_paged_attention(
            q,
            k,
            v,
            cache.copy(),
            kv_lens,
            jnp.asarray(table.ravel()),
            cu,
            dist,
            sm_scale=sm_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            kv_layout=layout,
            decode_query_size=window,
            decode_block_sizes=block,
            **options,
        )
        jax.block_until_ready((out, new_cache))
        live_tokens = int(cu[live])
        return np.asarray(out[:live_tokens]), np.asarray(new_cache)

    return call


def _assert_same(call, options=None):
    on_out, on_cache = call(_ALL_ON if options is None else options)
    ref_out, ref_cache = call({})
    np.testing.assert_array_equal(on_out.view(np.uint16), ref_out.view(np.uint16))
    np.testing.assert_array_equal(on_cache.view(np.uint8), ref_cache.view(np.uint8))


@pytest.fixture
def tpu():
    if jax.default_backend() != "tpu":
        pytest.skip("batched RPA Pallas kernels require a TPU")


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "options", [{name: True} for name in _ALL_ON] + [None], ids=[*_ALL_ON, "all"]
)
def test_full_verify_windows(tpu, options):
    n = len(_HIST)
    _assert_same(_run(histories=_HIST, q_lens=[4] * n, live=n), options)


@pytest.mark.tpu_test
def test_mixed_windows_and_partial_batch(tpu):
    n = len(_HIST)
    q_lens = [1 + s % 4 for s in range(n)]
    _assert_same(_run(histories=_HIST, q_lens=q_lens, live=17))


@pytest.mark.tpu_test
def test_one_query_kernel(tpu):
    n = len(_HIST)
    call = _run(histories=_HIST, q_lens=[1] * n, live=n, block=_ONE, window=1)
    _assert_same(call)


@pytest.mark.tpu_test
def test_256_token_pages(tpu):
    n = len(_HIST)
    call = _run(histories=_HIST, q_lens=[4] * n, live=n, page_size=256)
    _assert_same(call)


@pytest.mark.tpu_test
def test_served_page_table_width(tpu):
    # 1M-token table (8194 columns), which the schedule kernel copies in windows.
    hist = [132099] * 23
    call = _run(histories=hist, q_lens=[4] * 23, live=23, pages_per_seq=8194)
    _assert_same(call)


@pytest.mark.tpu_test
def test_other_scales(tpu):
    n = len(_HIST)
    call = _run(
        histories=_HIST, q_lens=[4] * n, live=n, sm_scale=0.1, k_scale=0.5, v_scale=2.0
    )
    _assert_same(call)


@pytest.mark.tpu_test
def test_head_along_sublane(tpu):
    hist = [5000, 4095, 4096, 300, 9000, 1, 12000, 8191]
    block = configs.BlockSizes(bq_sz=4, bq_c_sz=4, bkv_sz=1024, batch_size=4)
    call = _run(
        histories=hist,
        q_lens=[4] * 8,
        live=8,
        block=block,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=128,
        dtype=jnp.bfloat16,
        layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        sm_scale=128**-0.5,
        k_scale=None,
        v_scale=None,
    )
    _assert_same(call)


def _poison_interior_steps(monkeypatch):
    """Interior steps compute with twice the softmax scale."""
    load_and_compute = kernel._load_and_compute

    def poisoned(*args, cfgs, masked, **kwargs):
        if not masked:
            model = dataclasses.replace(cfgs.model, sm_scale=2 * cfgs.model.sm_scale)
            cfgs = dataclasses.replace(cfgs, model=model)
        return load_and_compute(*args, cfgs=cfgs, masked=masked, **kwargs)

    monkeypatch.setattr(kernel, "_load_and_compute", poisoned)


class _NextPage:
    """A cache-page table whose page ids point at the next pool page."""

    def __init__(self, table, num_pages):
        self._table = table
        self._num_pages = num_pages

    def __getitem__(self, indices):
        return (self._table[indices] + 1) % self._num_pages


def _poison_full_block_copies(monkeypatch):
    """Static full-block copies read the next pool page."""
    lane_ref = bref_override.KVBufferedRefSeqAlongLane
    copy_pages = lane_ref._copy_pages

    def poisoned(self, kv_cache_hbm, new_kv_hbm, schedule_ref, *args, full_blocks):
        if full_blocks:
            table = _NextPage(schedule_ref.dma_kv_cache, kv_cache_hbm.shape[0])
            schedule_ref = dataclasses.replace(schedule_ref, dma_kv_cache=table)
        return copy_pages(
            self, kv_cache_hbm, new_kv_hbm, schedule_ref, *args, full_blocks=full_blocks
        )

    monkeypatch.setattr(lane_ref, "_copy_pages", poisoned)


_POISON = {
    "unmasked_interior_blocks": _poison_interior_steps,
    "static_full_block_copies": _poison_full_block_copies,
}


@pytest.mark.tpu_test
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("option", list(_ALL_ON))
def test_the_fast_branch_runs(tpu, monkeypatch, option, enabled):
    # Every lane reads full cache blocks for its first 16 KV blocks.
    hist = [131068, 70000, 120001, 50000] * 2
    call = _run(histories=hist, q_lens=[4] * 8, live=8)
    ref_out, _ = call({})
    _POISON[option](monkeypatch)
    # Trace the poisoned branch, and drop its program afterwards.
    jax.clear_caches()
    try:
        out, _ = call({option: enabled})
    finally:
        jax.clear_caches()
    # Only the option's branch runs the poisoned code.
    same = np.array_equal(out.view(np.uint16), ref_out.view(np.uint16))
    assert same is not enabled


def _cfgs(**serve):
    base = configs.ServingConfigs(
        num_seqs=8,
        page_size=128,
        total_q_tokens=32,
        num_page_indices=8 * 64,
        dtype_q=jnp.bfloat16,
        dtype_kv=_FP8,
        dtype_out=jnp.bfloat16,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=4,
        unmasked_interior_blocks=True,
    )
    return configs.RpaConfigs(
        block=_VERIFY,
        model=configs.ModelConfigs(
            num_q_heads=16,
            num_kv_heads=1,
            head_dim=256,
            mask_value=-1.0,
            sm_scale=1 / 16,
        ),
        serve=dataclasses.replace(base, **serve),
        mode=configs.RpaCase.DECODE,
        vmem_limit_bytes=1 << 26,
    )


def test_masks_kept_where_full_blocks_can_hold_queries():
    assert kernel._skips_masks_on_interior_blocks(_cfgs())
    assert not kernel._skips_masks_on_interior_blocks(
        _cfgs(unmasked_interior_blocks=False)
    )
    assert not kernel._skips_masks_on_interior_blocks(_cfgs(skip_kv_update=True))
    assert not kernel._skips_masks_on_interior_blocks(
        _cfgs(attention_scope=configs.AttentionScope.CACHE_ONLY)
    )
    assert not kernel._skips_masks_on_interior_blocks(_cfgs(cp_group_size=2))
    mixed = dataclasses.replace(_cfgs(), mode=configs.RpaCase.MIXED)
    assert not kernel._skips_masks_on_interior_blocks(mixed)
    windowed = dataclasses.replace(
        _cfgs(), model=dataclasses.replace(_cfgs().model, sliding_window=1024)
    )
    assert not kernel._skips_masks_on_interior_blocks(windowed)
