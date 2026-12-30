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
"""CPU parity, guard, and trace tests for TPU_BATCHED_RPA_MIXED_CACHE_CARRY_ONLY."""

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
    flash_attention,
    kernel,
    wrapper,
)

_FAKE_TPU_INFO = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


@pytest.fixture(autouse=True)
def _mock_tpu_info(monkeypatch):
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: _FAKE_TPU_INFO)


class _TrackingRef:
    """In-memory ref recording reads/writes for scratch & output checks."""

    def __init__(self, arr: np.ndarray):
        self.arr = np.asarray(arr).copy()
        self.reads: list[object] = []
        self.writes: list[object] = []

    @property
    def shape(self):
        return self.arr.shape

    @property
    def dtype(self):
        return self.arr.dtype

    def __getitem__(self, idx):
        self.reads.append(idx)
        return jnp.asarray(self.arr[idx])

    def __setitem__(self, idx, val):
        self.writes.append(idx)
        self.arr[idx] = np.asarray(val)


def _make_cfgs(
    *,
    mode: configs.RpaCase = configs.RpaCase.MIXED,
    scope: configs.AttentionScope = configs.AttentionScope.CACHE_ONLY,
    cp_group_size: int | None = 2,
    bq_sz: int = 8,
    bkv_sz: int = 16,
    bq_c_sz: int = 4,
    batch_size: int = 2,
    mixed_cache_skip_masks: bool = True,
    mixed_cache_carry_only: bool = True,
    sliding_window: int | None = None,
    causal: bool = True,
    skip_kv_update: bool = False,
    return_lse: bool = True,
    kv_layout: configs.KVLayout = configs.KVLayout.SEQ_ALONG_LANE,
    dtype_kv=jnp.bfloat16,
    fp8_mode: str = "off",
) -> configs.RpaConfigs:
    model = configs.ModelConfigs(
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=128,
        sm_scale=128**-0.5,
        sliding_window=sliding_window,
        causal=causal,
        mask_value=-3.38953e38,
    )
    serve = configs.ServingConfigs(
        num_seqs=4,
        num_page_indices=64,
        total_q_tokens=64,
        dtype_q=jnp.bfloat16,
        dtype_kv=dtype_kv,
        dtype_out=jnp.bfloat16,
        page_size=16,
        kv_layout=kv_layout,
        cp_group_size=cp_group_size,
        attention_scope=scope,
        return_lse=return_lse,
        skip_kv_update=skip_kv_update,
        fp8_mode=fp8_mode,
        mixed_cache_skip_masks=mixed_cache_skip_masks,
        mixed_cache_carry_only=mixed_cache_carry_only,
    )
    block = configs.BlockSizes(
        batch_size=batch_size,
        bq_sz=bq_sz,
        bkv_sz=bkv_sz,
        bq_c_sz=bq_c_sz,
    )
    return configs.RpaConfigs(
        block=block,
        model=model,
        serve=serve,
        vmem_limit_bytes=128 * 1024 * 1024,
        mode=mode,
    )


def test_carry_only_default_off_and_guards():
    assert envs.TPU_BATCHED_RPA_MIXED_CACHE_CARRY_ONLY is False
    assert (
        _make_cfgs(
            mixed_cache_skip_masks=True, mixed_cache_carry_only=False
        ).use_mixed_cache_carry_only
        is False
    )
    assert (
        _make_cfgs(
            mixed_cache_skip_masks=False, mixed_cache_carry_only=True
        ).use_mixed_cache_carry_only
        is False
    )
    ok = _make_cfgs(mixed_cache_skip_masks=True, mixed_cache_carry_only=True)
    assert ok.use_mixed_cache_carry_only is True
    for kw in (
        dict(mode=configs.RpaCase.DECODE),
        dict(scope=configs.AttentionScope.NEW_TOKENS_ONLY),
        dict(scope=configs.AttentionScope.FULL),
        dict(cp_group_size=None),
        dict(cp_group_size=1),
        dict(sliding_window=128),
        dict(causal=False),
        dict(skip_kv_update=True),
        dict(bq_sz=1),
        dict(kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE),
    ):
        assert _make_cfgs(**kw).use_mixed_cache_carry_only is False


class _PoisonedIsLastK:
    """Raises if carry_only reads schedule_ref.is_last_k."""

    def __init__(self, arr: np.ndarray, *, poison: bool):
        self._arr = jnp.asarray(arr, dtype=jnp.int32)
        self._poison = poison

    def __getitem__(self, idx):
        if self._poison:
            raise AssertionError(f"is_last_k read on carry_only path: {idx}")
        return self._arr[idx]


def _run_attend_sequence(
    monkeypatch,
    *,
    cfgs: configs.RpaConfigs,
    q_data: np.ndarray,
    k_steps: list[np.ndarray],
    v_steps: list[np.ndarray],
    masked_flags: list[bool],
    is_last_k_arr: np.ndarray,
    init_m: np.ndarray,
    init_l: np.ndarray,
    init_acc: np.ndarray,
    poison_last_k_on_interior: bool,
):
    q_p = cfgs.aligned_num_q_heads_per_kv_head
    t_total = cfgs.bq_sz * q_p
    m_ref = _TrackingRef(init_m)
    l_ref = _TrackingRef(init_l)
    acc_ref = _TrackingRef(init_acc)
    o_ref = _TrackingRef(
        np.full(
            (
                cfgs.batch_size,
                cfgs.model.num_kv_heads,
                t_total,
                cfgs.aligned_q_head_dim,
            ),
            -7.0,
            dtype=np.float32,
        )
    )
    lse_ref = _TrackingRef(
        np.full(
            (cfgs.batch_size, cfgs.model.num_kv_heads, t_total, 128),
            -9.0,
            dtype=np.float32,
        )
    )
    kv_cache_lens_ref = _TrackingRef(np.array([64, 64, 64, 64], dtype=np.int32))
    q_offsets_ref = _TrackingRef(np.array([0, 0, 0, 0], dtype=np.int32))
    out_calls = []

    monkeypatch.setattr(
        kernel.utils,
        "strided_load",
        lambda *_args, **_kwargs: jnp.asarray(q_data),
    )
    current_step = {"i": 0}
    monkeypatch.setattr(
        kernel,
        "_load_seq_along_lane_side",
        lambda *_args, is_v, **_kwargs: jnp.asarray(
            v_steps[current_step["i"]] if is_v else k_steps[current_step["i"]]
        ),
    )
    monkeypatch.setattr(
        kernel,
        "fetch_compute_metadata",
        lambda *_args, **_kwargs: kernel.ComputeMetadata(
            causal_offset=[jnp.int32(-1000)] * cfgs.batch_size,
            local_k_start=None,
            local_k_end=None,
        ),
    )
    monkeypatch.setattr(
        kernel,
        "generate_mask",
        lambda shape, **_kwargs: [
            jnp.ones(shape[1:], dtype=jnp.bool_) for _ in range(shape[0])
        ],
    )
    monkeypatch.setattr(
        kernel.pl,
        "when",
        lambda _cond: (lambda fn: None),
    )
    monkeypatch.setattr(
        kernel,
        "calculate_and_store_out",
        lambda step,
        _sched,
        acc_next,
        l_next,
        m_next,
        _o,
        _lse,
        **_kw: out_calls.append(
            (
                int(step),
                np.asarray(acc_next).copy(),
                np.asarray(l_next).copy(),
                np.asarray(m_next).copy(),
            )
        ),
    )

    class _DummyQRef:
        def bitcast(self, _dtype):
            return self

        def reshape(self, *_shape):
            return self

    class _DummyKVRef:
        pass

    step_history = []
    for step_idx, is_masked in enumerate(masked_flags):
        current_step["i"] = step_idx
        m_ref.reads.clear()
        l_ref.reads.clear()
        acc_ref.reads.clear()
        use_poison = poison_last_k_on_interior and not is_masked
        sched = types.SimpleNamespace(
            is_last_k=_PoisonedIsLastK(is_last_k_arr, poison=use_poison),
        )
        stitch = kernel.StitchMetadata(
            bkv_sz_frm_cache=[jnp.int32(cfgs.bkv_sz)] * cfgs.batch_size,
            bkv_sz_frm_new=[jnp.int32(0)] * cfgs.batch_size,
            new_kv_len_start=[jnp.int32(0)] * cfgs.batch_size,
        )
        kernel._attend(
            jnp.int32(step_idx),
            _DummyQRef(),
            _DummyKVRef(),
            o_ref,
            lse_ref,
            sched,
            m_ref,
            l_ref,
            acc_ref,
            q_offsets_ref=q_offsets_ref,
            kv_cache_lens_ref=kv_cache_lens_ref,
            stitch_meta=stitch,
            cfgs=cfgs,
            start_next_fetch=lambda: None,
            start_kv_writeback=lambda: None,
            masked=is_masked,
        )
        step_history.append(
            {
                "m": m_ref.arr.copy(),
                "l": l_ref.arr.copy(),
                "acc": acc_ref.arr.copy(),
                "m_reads": list(m_ref.reads),
                "l_reads": list(l_ref.reads),
                "acc_reads": list(acc_ref.reads),
                "out_calls": len(out_calls),
            }
        )
    return step_history, out_calls


@pytest.mark.parametrize("return_lse", [False, True])
def test_carry_only_matches_baseline_across_interior_and_final_steps(
    monkeypatch, return_lse
):
    rng = np.random.default_rng(123)
    cfgs_ref = _make_cfgs(
        mixed_cache_skip_masks=True,
        mixed_cache_carry_only=False,
        return_lse=return_lse,
    )
    cfgs_opt = _make_cfgs(
        mixed_cache_skip_masks=True,
        mixed_cache_carry_only=True,
        return_lse=return_lse,
    )
    b = cfgs_ref.batch_size
    kv_h = cfgs_ref.model.num_kv_heads
    q_p = cfgs_ref.aligned_num_q_heads_per_kv_head
    t_total = cfgs_ref.bq_sz * q_p
    d = cfgs_ref.aligned_q_head_dim
    s = cfgs_ref.bkv_sz

    q_data = rng.normal(size=(b, kv_h, t_total, d)).astype(np.float32)
    k_steps = [rng.normal(size=(b, kv_h, d, s)).astype(np.float32) for _ in range(3)]
    v_steps = [rng.normal(size=(b, kv_h, d, s)).astype(np.float32) for _ in range(3)]
    # Inject NaNs on step 2 (masked final) only in the tail that won't corrupt
    # interior carry, confirming no NaN leaks across interior steps.
    init_m = rng.normal(size=(kv_h, t_total, 128)).astype(np.float32)
    init_l = np.abs(rng.normal(size=(kv_h, t_total, 128)).astype(np.float32)) + 0.5
    init_acc = rng.normal(size=(kv_h, t_total, d)).astype(np.float32)
    # Steps 0 & 1 are full interior (is_last_k=0 on both lanes); step 2 is final
    # on lane 1 only (partial/final lane).
    is_last_k = np.array([[0, 0], [0, 0], [0, 1]], dtype=np.int32)
    masked_flags = [False, False, True]

    ref_hist, ref_outs = _run_attend_sequence(
        monkeypatch,
        cfgs=cfgs_ref,
        q_data=q_data,
        k_steps=k_steps,
        v_steps=v_steps,
        masked_flags=masked_flags,
        is_last_k_arr=is_last_k,
        init_m=init_m,
        init_l=init_l,
        init_acc=init_acc,
        poison_last_k_on_interior=False,
    )
    opt_hist, opt_outs = _run_attend_sequence(
        monkeypatch,
        cfgs=cfgs_opt,
        q_data=q_data,
        k_steps=k_steps,
        v_steps=v_steps,
        masked_flags=masked_flags,
        is_last_k_arr=is_last_k,
        init_m=init_m,
        init_l=init_l,
        init_acc=init_acc,
        poison_last_k_on_interior=True,
    )

    for s_idx in range(3):
        np.testing.assert_array_equal(opt_hist[s_idx]["m"], ref_hist[s_idx]["m"])
        np.testing.assert_array_equal(opt_hist[s_idx]["l"], ref_hist[s_idx]["l"])
        np.testing.assert_array_equal(opt_hist[s_idx]["acc"], ref_hist[s_idx]["acc"])

    # Interior steps (0, 1): zero full-scratch reads (sliced JIT) and zero out calls.
    for s_idx in (0, 1):
        assert opt_hist[s_idx]["out_calls"] == 0
        assert ref_hist[s_idx]["out_calls"] == s_idx + 1
        assert Ellipsis not in opt_hist[s_idx]["m_reads"]
        assert Ellipsis not in opt_hist[s_idx]["l_reads"]
        assert Ellipsis not in opt_hist[s_idx]["acc_reads"]
        assert len(opt_hist[s_idx]["m_reads"]) == 2
        assert len(opt_hist[s_idx]["l_reads"]) == 2
        assert len(opt_hist[s_idx]["acc_reads"]) == 2

    # Final masked step (2): emits identical output/LSE inputs to
    # calculate_and_store_out.
    assert opt_hist[2]["out_calls"] == 1
    assert len(opt_outs) == 1
    np.testing.assert_array_equal(opt_outs[0][1], ref_outs[2][1])
    np.testing.assert_array_equal(opt_outs[0][2], ref_outs[2][2])
    if return_lse:
        np.testing.assert_array_equal(opt_outs[0][3], ref_outs[2][3])


def test_decode_unmasked_never_uses_carry_only(monkeypatch):
    cfgs = _make_cfgs(
        mode=configs.RpaCase.DECODE,
        scope=configs.AttentionScope.CACHE_ONLY,
        mixed_cache_skip_masks=True,
        mixed_cache_carry_only=True,
    )
    assert cfgs.use_mixed_cache_carry_only is False
    rng = np.random.default_rng(7)
    q_p = cfgs.aligned_num_q_heads_per_kv_head
    t_total = cfgs.bq_sz * q_p
    hist, outs = _run_attend_sequence(
        monkeypatch,
        cfgs=cfgs,
        q_data=rng.normal(size=(2, 1, t_total, 128)).astype(np.float32),
        k_steps=[rng.normal(size=(2, 1, 128, 16)).astype(np.float32)],
        v_steps=[rng.normal(size=(2, 1, 128, 16)).astype(np.float32)],
        masked_flags=[False],
        is_last_k_arr=np.array([[1, 0]], dtype=np.int32),
        init_m=np.full((1, t_total, 128), -1.0, dtype=np.float32),
        init_l=np.ones((1, t_total, 128), dtype=np.float32),
        init_acc=np.zeros((1, t_total, 128), dtype=np.float32),
        poison_last_k_on_interior=False,
    )
    assert hist[0]["out_calls"] == 1
    assert len(outs) == 1
    assert Ellipsis in hist[0]["m_reads"]


def test_flash_attention_carry_only_ignores_is_last_k_even_with_nan():
    cfgs = _make_cfgs(mixed_cache_skip_masks=True, mixed_cache_carry_only=True)
    rng = np.random.default_rng(19)
    q = jnp.asarray(rng.normal(size=(2, 1, 64, 128)).astype(np.float32))
    k = jnp.asarray(rng.normal(size=(2, 1, 128, 16)).astype(np.float32))
    v = jnp.asarray(rng.normal(size=(2, 1, 128, 16)).astype(np.float32))
    m_prev = jnp.full((1, 64, 128), -1.0, dtype=jnp.float32)
    l_prev = jnp.ones((1, 64, 128), dtype=jnp.float32)
    o_prev = jnp.zeros((1, 64, 128), dtype=jnp.float32)
    poison = _PoisonedIsLastK(np.array([[1, 1]], dtype=np.int32), poison=True)
    ref_last_k = jnp.zeros((1, 2), dtype=jnp.int32)

    p_ref, a_ref, m_ref, l_ref, mc_ref, lc_ref = (
        flash_attention.flash_attention_qk_softmax(
            0, q, k, m_prev, l_prev, ref_last_k, custom_mask=None, cfgs=cfgs, bq_start=0
        )
    )
    p_opt, a_opt, m_opt, l_opt, mc_opt, lc_opt = (
        flash_attention.flash_attention_qk_softmax(
            0,
            q,
            k,
            m_prev,
            l_prev,
            poison,
            custom_mask=None,
            cfgs=cfgs,
            bq_start=0,
            carry_only=True,
        )
    )
    np.testing.assert_array_equal(p_opt, p_ref)
    np.testing.assert_array_equal(m_opt, m_ref)
    np.testing.assert_array_equal(l_opt, l_ref)
    np.testing.assert_array_equal(mc_opt, mc_ref)
    np.testing.assert_array_equal(lc_opt, lc_ref)

    _, oc_ref = flash_attention.flash_attention_pv(
        p_ref, v, a_ref, o_prev, 0, ref_last_k, cfgs
    )
    _, oc_opt = flash_attention.flash_attention_pv(
        p_opt, v, a_opt, o_prev, 0, poison, cfgs, carry_only=True
    )
    np.testing.assert_array_equal(oc_opt, oc_ref)


@pytest.mark.parametrize("cp,page_size", [(2, 128), (4, 256), (8, 128)])
def test_ragged_paged_attention_traces_carry_only_static_arg(
    monkeypatch, cp, page_size
):
    high_vmem_info = dataclasses.replace(
        _FAKE_TPU_INFO, vmem_capacity_bytes=256 * 1024 * 1024
    )
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: high_vmem_info)

    seen = []
    orig_kern = kernel.rpa_kernel

    def spy_kern(*args, **kwargs):
        cfgs = kwargs["cfgs"]
        seen.append((cfgs.mode, cfgs.use_mixed_cache_carry_only))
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
            cp_group_size=cp,
            cp_rank=r,
            attention_scope=configs.AttentionScope.CACHE_ONLY,
            decode_query_size=4,
            return_lse=True,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            cache_run_ratio=1,
            mixed_cache_skip_masks=True,
            mixed_cache_carry_only=True,
        )
    )(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist, cp_rank)

    assert (configs.RpaCase.DECODE, False) in seen
    assert (configs.RpaCase.MIXED, True) in seen
