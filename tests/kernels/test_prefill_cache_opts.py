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
"""CPU parity and tracing tests for DCP MIXED CACHE_ONLY prefill opts."""

from __future__ import annotations

import dataclasses
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs,
    kernel,
    wrapper,
)

_FAKE_TPU_INFO = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


@pytest.fixture(autouse=True)
def _mock_tpu_info(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: _FAKE_TPU_INFO)


def _make_cfgs(
    *,
    mode: configs.RpaCase = configs.RpaCase.MIXED,
    scope: configs.AttentionScope = configs.AttentionScope.CACHE_ONLY,
    cp_group_size: int | None = 2,
    page_size: int = 128,
    bq_sz: int = 512,
    bkv_sz: int = 512,
    batch_size: int = 2,
    mixed_cache_skip_masks: bool = False,
    sliding_window: int | None = None,
    causal: bool = True,
    skip_kv_update: bool = False,
) -> configs.RpaConfigs:
    model = configs.ModelConfigs(
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=256,
        mask_value=-1e30,
        sliding_window=sliding_window,
        causal=causal,
    )
    serve = configs.ServingConfigs(
        num_seqs=8,
        page_size=page_size,
        total_q_tokens=2048,
        num_page_indices=8 * 16,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.bfloat16),
        dtype_out=jnp.dtype(jnp.bfloat16),
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        cp_group_size=cp_group_size,
        attention_scope=scope,
        skip_kv_update=skip_kv_update,
        mixed_cache_skip_masks=mixed_cache_skip_masks,
    )
    block = configs.BlockSizes(
        bq_sz=bq_sz,
        bq_c_sz=min(bq_sz, 64),
        bkv_sz=bkv_sz,
        batch_size=batch_size,
    )
    return configs.RpaConfigs(
        block=block,
        model=model,
        serve=serve,
        mode=mode,
        vmem_limit_bytes=128 * 1024 * 1024,
    )


def test_mixed_cache_skip_masks_default_off_and_guards():
    assert envs.TPU_BATCHED_RPA_MIXED_CACHE_SKIP_MASKS is False
    assert _make_cfgs(mixed_cache_skip_masks=False).use_mixed_cache_skip_masks is False
    ok = _make_cfgs(mixed_cache_skip_masks=True)
    assert ok.use_mixed_cache_skip_masks is True
    assert kernel._skips_masks_on_interior_blocks(ok) is True
    for kwargs in (
        dict(mode=configs.RpaCase.DECODE),
        dict(scope=configs.AttentionScope.NEW_TOKENS_ONLY),
        dict(scope=configs.AttentionScope.FULL),
        dict(cp_group_size=None),
        dict(cp_group_size=1),
        dict(sliding_window=128),
        dict(causal=False),
        dict(skip_kv_update=True),
        dict(bq_sz=1),
    ):
        c = _make_cfgs(mixed_cache_skip_masks=True, **kwargs)
        assert c.use_mixed_cache_skip_masks is False
    assert (
        dataclasses.replace(
            ok,
            serve=dataclasses.replace(
                ok.serve, kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE
            ),
        ).use_mixed_cache_skip_masks
        is False
    )


@pytest.mark.parametrize(
    "s_idx,q_sz,c_tok,n_tok,is_last_k,do_wb,expected",
    [
        ([0, 1], [512, 256], [512, 512], [0, 0], [0, 0], [0, 0], True),
        # Exact-full last tile stays masked.
        ([0, 1], [512, 256], [512, 512], [0, 0], [1, 0], [0, 0], False),
        # Writeback tile stays masked.
        ([0, 1], [512, 256], [512, 512], [0, 0], [0, 0], [0, 1], False),
        # Invalid lane stays masked.
        ([0, -1], [512, 0], [512, 512], [0, 0], [0, 0], [0, 0], False),
        # Zero-length q lane stays masked.
        ([0, 1], [512, 0], [512, 512], [0, 0], [0, 0], [0, 0], False),
        # Partial cache tail stays masked.
        ([0, 1], [512, 256], [512, 511], [0, 0], [0, 0], [0, 0], False),
        # Any new token stays masked.
        ([0, 1], [512, 256], [512, 512], [0, 1], [0, 0], [0, 0], False),
    ],
)
def test_is_interior_block_mixed_cache_only_conditions(
    s_idx, q_sz, c_tok, n_tok, is_last_k, do_wb, expected
):
    cfgs = _make_cfgs(mixed_cache_skip_masks=True)
    sched = types.SimpleNamespace(
        s_idx=jnp.asarray([s_idx], dtype=jnp.int32),
        is_last_k=jnp.asarray([is_last_k], dtype=jnp.int32),
        do_writeback=jnp.asarray([do_wb], dtype=jnp.int32),
        get_dma_q=lambda _step, b: (
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(q_sz[b], dtype=jnp.int32),
        ),
    )
    stitch = kernel.StitchMetadata(
        bkv_sz_frm_cache=jnp.asarray(c_tok, dtype=jnp.int32),
        new_kv_len_start=jnp.zeros((2,), dtype=jnp.int32),
        bkv_sz_frm_new=jnp.asarray(n_tok, dtype=jnp.int32),
    )
    got = bool(kernel._is_interior_block(0, sched, stitch, cfgs))
    assert got is expected


@pytest.mark.parametrize("cp,page_size", [(2, 128), (4, 256), (8, 128)])
def test_mixed_cache_skip_masks_boundary_parity_and_nan_safety(
    monkeypatch, cp, page_size
):
    from vllm_torchtpu.kernels.experimental.batched_rpa import (
        flash_attention,
        schedule,
        schedule_cp,
    )
    from vllm_torchtpu.kernels.experimental.batched_rpa import (
        utils as rpa_utils,
    )

    global_lens = np.array(
        [0, 1, 127, 128, 255, 256, 511, 512, 513, 1024, 1536, 12288], dtype=np.int32
    )
    q_lens = np.array(
        [128, 512, 256, 512, 64, 512, 512, 512, 512, 512, 512, 512], dtype=np.int32
    )
    num_seqs = len(global_lens)
    pages_per_seq = 16
    cfgs = _make_cfgs(
        page_size=page_size,
        cp_group_size=cp,
        mixed_cache_skip_masks=True,
    )
    cfgs = dataclasses.replace(
        cfgs,
        serve=dataclasses.replace(
            cfgs.serve,
            num_seqs=num_seqs,
            total_q_tokens=int(np.sum(q_lens)),
            num_page_indices=num_seqs * pages_per_seq,
        ),
    )
    cu_q_lens = jnp.asarray(np.concatenate([[0], np.cumsum(q_lens)]), dtype=jnp.int32)
    local_lens = rpa_utils.cp_local_cache_len(
        jnp.asarray(global_lens), cp, 0, page_size
    )
    kv_new_lens = jnp.zeros((num_seqs,), dtype=jnp.int32)
    dist = jnp.asarray([0, num_seqs, num_seqs], dtype=jnp.int32)
    pi = jnp.arange(num_seqs * pages_per_seq, dtype=jnp.int32)
    extra = (jnp.asarray([0], dtype=jnp.int32),)
    sched = schedule.generate_rpa_metadata(
        cu_q_lens,
        local_lens,
        local_lens,
        kv_new_lens,
        dist,
        pi,
        cfgs=cfgs,
        computer_cls=schedule_cp.CPMetadataComputer,
        extra_scalars=extra,
        interpret=True,
    )
    steps = int(sched.actual_steps[0])
    seen_interior = 0
    seen_masked = 0

    def _cpu_bitcast(arr, dtype):
        lo = jnp.right_shift(arr, 0).astype(jnp.uint16)
        hi = jnp.right_shift(arr, 16).astype(jnp.uint16)
        paired = jnp.stack([lo, hi], axis=1).reshape(arr.shape[0] * 2, *arr.shape[1:])
        return jax.lax.bitcast_convert_type(paired, jnp.dtype(dtype))

    monkeypatch.setattr(pltpu, "bitcast", _cpu_bitcast)
    monkeypatch.setattr(
        kernel.utils,
        "strided_load",
        lambda x, start, count, stride: x[start : start + count * stride : stride],
    )

    def _pack_u32(bf16_slice):
        # bf16_slice shape: (pack_dim, packing=2, lanes) -> (pack_dim, lanes) uint32
        u16 = jax.lax.bitcast_convert_type(bf16_slice, jnp.uint16).astype(jnp.uint32)
        return u16[..., 0, :] | jnp.left_shift(u16[..., 1, :], 16)

    class _FakeIdx:
        def __init__(self, arr):
            self._arr = arr

        def bitcast(self, dtype):
            del dtype
            return _pack_u32(self._arr)

    class _FakeKVRef:
        def __init__(self, arr):
            self._arr = arr

        @property
        def at(self):
            outer = self

            class _At:
                def __getitem__(self, idx):
                    return _FakeIdx(outer._arr[idx])

            return _At()

    pack_dim = cfgs.aligned_kv_head_dim // cfgs.serve.packing_kv
    q_p = cfgs.aligned_num_q_heads_per_kv_head
    t_total = cfgs.bq_c_sz * q_p
    kv_lanes = cfgs.kv_vmem_lanes
    q_tok = jnp.ones(
        (cfgs.batch_size, cfgs.model.num_kv_heads, t_total, cfgs.aligned_kv_head_dim),
        jnp.float32,
    )
    m_prev = jnp.full((cfgs.model.num_kv_heads, t_total, 128), -1.0, jnp.float32)
    l_prev = jnp.ones_like(m_prev)
    o_prev = jnp.zeros(
        (cfgs.model.num_kv_heads, t_total, cfgs.aligned_kv_head_dim), jnp.float32
    )
    is_last_k = jnp.zeros((1, cfgs.batch_size), jnp.int32)
    tok_iota = jax.lax.broadcasted_iota(
        jnp.int32, (pack_dim, cfgs.serve.packing_kv, kv_lanes), 2
    )

    for step in range(steps):
        st = kernel.fetch_stitch_metadata(
            step, sched, cu_q_lens, local_lens, kv_new_lens, cfgs=cfgs
        )
        cm = kernel.fetch_compute_metadata(
            step, sched, local_lens, local_lens, cfgs=cfgs
        )
        interior = bool(kernel._is_interior_block(step, sched, st, cfgs))
        if interior:
            seen_interior += 1
            for bq_start in range(0, cfgs.bq_sz, cfgs.bq_c_sz):

                def _eval_mask(bq_s=bq_start, cm=cm, st=st):
                    return kernel.generate_mask(
                        shape=(
                            cfgs.batch_size,
                            cfgs.model.num_kv_heads,
                            cfgs.bq_c_sz * cfgs.aligned_num_q_heads_per_kv_head,
                            cfgs.bkv_sz,
                        ),
                        bq_start=bq_s,
                        step_meta=cm,
                        stitch_meta=st,
                        cfgs=cfgs,
                    )

                masks = jax.jit(_eval_mask)()
                for m in masks:
                    assert bool(jnp.all(m))
        else:
            seen_masked += 1

        # Build VMEM KV with NaN in invalid tail slots and run the real
        # _load_seq_along_lane_side + flash_attention path with skip_masks on vs off.
        slots = []
        kv_shape = (
            cfgs.model.num_kv_heads * 2,
            pack_dim,
            cfgs.serve.packing_kv,
            kv_lanes,
        )
        for b_idx in range(cfgs.batch_size):
            valid = jnp.logical_and(
                tok_iota < cfgs.bkv_sz,
                kernel._compute_valid_kv_mask(tok_iota, b_idx, st, cm),
            )
            row_bf16 = jnp.where(valid, jnp.bfloat16(1.0), jnp.bfloat16(jnp.nan))
            slots.append(jnp.broadcast_to(row_bf16[None, ...], kv_shape))
        kv_ref = _FakeKVRef(jnp.stack(slots, axis=0))
        cfgs_ref = dataclasses.replace(
            cfgs, serve=dataclasses.replace(cfgs.serve, mixed_cache_skip_masks=False)
        )
        k_opt = kernel._load_seq_along_lane_side(
            kv_ref,
            is_v=False,
            cfgs=cfgs,
            step_meta=cm,
            stitch_meta=st,
            masked=not interior,
        )
        v_opt = kernel._load_seq_along_lane_side(
            kv_ref,
            is_v=True,
            cfgs=cfgs,
            step_meta=cm,
            stitch_meta=st,
            masked=not interior,
        )
        k_ref = kernel._load_seq_along_lane_side(
            kv_ref, is_v=False, cfgs=cfgs_ref, step_meta=cm, stitch_meta=st, masked=True
        )
        v_ref = kernel._load_seq_along_lane_side(
            kv_ref, is_v=True, cfgs=cfgs_ref, step_meta=cm, stitch_meta=st, masked=True
        )
        assert bool(jnp.all(jnp.isfinite(v_opt)))
        assert bool(jnp.all(jnp.isfinite(v_ref)))
        np.testing.assert_array_equal(v_opt, v_ref)
        mask_step = (
            None
            if interior
            else kernel.generate_mask(
                shape=(
                    cfgs.batch_size,
                    cfgs.model.num_kv_heads,
                    cfgs.bq_c_sz * q_p,
                    cfgs.bkv_sz,
                ),
                bq_start=0,
                step_meta=cm,
                stitch_meta=st,
                cfgs=cfgs,
            )
        )
        mask_ref = kernel.generate_mask(
            shape=(
                cfgs.batch_size,
                cfgs.model.num_kv_heads,
                cfgs.bq_c_sz * q_p,
                cfgs.bkv_sz,
            ),
            bq_start=0,
            step_meta=cm,
            stitch_meta=st,
            cfgs=cfgs_ref,
        )
        p_opt, a_opt, *_ = flash_attention.flash_attention_qk_softmax(
            0,
            q_tok,
            k_opt.astype(jnp.float32),
            m_prev,
            l_prev,
            is_last_k,
            custom_mask=mask_step,
            cfgs=cfgs,
            bq_start=0,
        )
        p_ref, a_ref, *_ = flash_attention.flash_attention_qk_softmax(
            0,
            q_tok,
            k_ref.astype(jnp.float32),
            m_prev,
            l_prev,
            is_last_k,
            custom_mask=mask_ref,
            cfgs=cfgs_ref,
            bq_start=0,
        )
        _, out_opt = flash_attention.flash_attention_pv(
            p_opt, v_opt.astype(jnp.float32), a_opt, o_prev, 0, is_last_k, cfgs
        )
        _, out_ref = flash_attention.flash_attention_pv(
            p_ref,
            v_ref.astype(jnp.float32),
            a_ref,
            o_prev,
            0,
            is_last_k,
            cfgs_ref,
        )
        assert bool(jnp.all(jnp.isfinite(out_opt)))
        np.testing.assert_array_equal(out_opt, out_ref)

    assert seen_masked > 0
    assert seen_interior > 0


@pytest.mark.tpu_test
def test_mixed_cache_skip_masks_tpu_nan_garbage_parity():
    """On TPU, garbage NaNs in unused KV slots match bit-identically with skip_masks."""
    rng = np.random.default_rng(7)
    num_seqs, cp, page_size, pages_per_seq = 4, 2, 128, 16
    global_lens = np.array([256, 1536, 4096, 8192], dtype=np.int32)
    q_lens = np.array([512, 512, 512, 512], dtype=np.int32)
    total_q = int(np.sum(q_lens))
    q = jnp.asarray(
        rng.normal(size=(total_q, 16, 256)).astype(np.float32), jnp.bfloat16
    )
    k = jnp.zeros((total_q, 1, 256), jnp.bfloat16)
    v = jnp.zeros((total_q, 1, 256), jnp.bfloat16)
    kv_cache = jnp.full(
        (num_seqs * pages_per_seq, 2, 128, 2, page_size), jnp.bfloat16(jnp.nan)
    )
    # Populate valid cached tokens with finite data.
    kv_cache = kv_cache.at[:, :, :, :, :].set(
        jnp.where(jnp.arange(page_size) < 64, jnp.bfloat16(0.25), jnp.bfloat16(jnp.nan))
    )
    cu_q = jnp.asarray(np.concatenate([[0], np.cumsum(q_lens)]), jnp.int32)
    kv_lens = jnp.asarray(global_lens + q_lens, jnp.int32)
    pi = jnp.arange(num_seqs * pages_per_seq, dtype=jnp.int32)
    dist = jnp.asarray([0, num_seqs, num_seqs], jnp.int32)
    cp_rank = jnp.asarray([0], jnp.int32)
    out_ref, _, lse_ref = wrapper.ragged_paged_attention(
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        pi,
        cu_q,
        dist,
        sm_scale=256**-0.5,
        cp_group_size=cp,
        cp_rank=cp_rank,
        attention_scope=configs.AttentionScope.CACHE_ONLY,
        decode_query_size=4,
        return_lse=True,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        mixed_cache_skip_masks=False,
    )
    out_opt, _, lse_opt = wrapper.ragged_paged_attention(
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        pi,
        cu_q,
        dist,
        sm_scale=256**-0.5,
        cp_group_size=cp,
        cp_rank=cp_rank,
        attention_scope=configs.AttentionScope.CACHE_ONLY,
        decode_query_size=4,
        return_lse=True,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        mixed_cache_skip_masks=True,
    )
    assert bool(jnp.all(jnp.isfinite(out_opt)))
    assert bool(jnp.all(jnp.isfinite(lse_opt)))
    np.testing.assert_array_equal(np.asarray(out_opt), np.asarray(out_ref))
    np.testing.assert_array_equal(np.asarray(lse_opt), np.asarray(lse_ref))


@pytest.mark.parametrize(
    "cp,page_size,scope,sw,expect_mixed",
    [
        (2, 128, configs.AttentionScope.CACHE_ONLY, None, True),
        (4, 256, configs.AttentionScope.CACHE_ONLY, None, True),
        (8, 128, configs.AttentionScope.CACHE_ONLY, None, True),
        (2, 128, configs.AttentionScope.NEW_TOKENS_ONLY, None, False),
        (None, 128, configs.AttentionScope.FULL, 128, False),
    ],
)
def test_ragged_paged_attention_traces_mixed_cache_skip_masks(
    monkeypatch, cp, page_size, scope, sw, expect_mixed
):
    high_vmem_info = dataclasses.replace(
        _FAKE_TPU_INFO, vmem_capacity_bytes=256 * 1024 * 1024
    )
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: high_vmem_info)

    seen = []
    orig_kern = kernel.rpa_kernel

    def spy_kern(*args, **kwargs):
        cfgs = kwargs["cfgs"]
        seen.append((cfgs.mode, cfgs.use_mixed_cache_skip_masks))
        return orig_kern(*args, **kwargs)

    monkeypatch.setattr(kernel, "rpa_kernel", spy_kern)

    num_seqs = 8
    pages_per_seq = 16
    num_pages = num_seqs * pages_per_seq
    q = jax.ShapeDtypeStruct((64, 16, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((64, 1, 256), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((64, 1, 256), jnp.bfloat16)
    kv_cache = jax.ShapeDtypeStruct((num_pages, 2, 128, 2, page_size), jnp.bfloat16)
    kv_lens = jax.ShapeDtypeStruct((num_seqs,), jnp.int32)
    page_indices = jax.ShapeDtypeStruct((num_pages,), jnp.int32)
    cu_q_lens = jax.ShapeDtypeStruct((num_seqs + 1,), jnp.int32)
    dist = jax.ShapeDtypeStruct((3,), jnp.int32)
    if cp is not None:
        cp_rank = jax.ShapeDtypeStruct((1,), jnp.int32)
        jax.make_jaxpr(
            lambda q, k, v, kv, kl, pi, cu, d, r: wrapper.ragged_paged_attention(
                q,
                k,
                v,
                kv,
                kl,
                pi,
                cu,
                d,
                sm_scale=256**-0.5,
                sliding_window=sw,
                cp_group_size=cp,
                cp_rank=r,
                attention_scope=scope,
                decode_query_size=4,
                return_lse=True,
                kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
                cache_run_ratio=1,
                mixed_cache_skip_masks=True,
            )
        )(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist, cp_rank)
    else:
        jax.make_jaxpr(
            lambda q, k, v, kv, kl, pi, cu, d: wrapper.ragged_paged_attention(
                q,
                k,
                v,
                kv,
                kl,
                pi,
                cu,
                d,
                sm_scale=256**-0.5,
                sliding_window=sw,
                cp_group_size=None,
                cp_rank=None,
                attention_scope=scope,
                decode_query_size=4,
                return_lse=True,
                kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
                cache_run_ratio=1,
                mixed_cache_skip_masks=True,
            )
        )(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist)

    assert (configs.RpaCase.DECODE, False) in seen
    assert (configs.RpaCase.MIXED, expect_mixed) in seen
