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
"""CPU guard and trace tests for TPU_BATCHED_RPA_MIXED_CACHE_QC64."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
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
    batch_size: int = 2,
    bq_sz: int = 512,
    bkv_sz: int = 512,
    bq_c_sz: int = 128,
    num_q_heads: int = 16,
    num_kv_heads: int = 1,
    head_dim: int = 256,
    dtype_q=jnp.bfloat16,
    dtype_out=jnp.bfloat16,
    dtype_kv=jnp.float8_e4m3fn,
    fp8_mode: str = "prefill",
    mixed_cache_skip_masks: bool = True,
    mixed_cache_carry_only: bool = False,
    mixed_cache_qc64: bool = True,
) -> configs.RpaConfigs:
    model = configs.ModelConfigs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sm_scale=head_dim**-0.5,
        sliding_window=None,
        causal=True,
        mask_value=-3.38953e38,
    )
    serve = configs.ServingConfigs(
        num_seqs=8,
        num_page_indices=128,
        total_q_tokens=8192,
        dtype_q=dtype_q,
        dtype_kv=dtype_kv,
        dtype_out=dtype_out,
        page_size=128,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        cp_group_size=cp_group_size,
        attention_scope=scope,
        return_lse=True,
        fp8_mode=fp8_mode,
        mixed_cache_skip_masks=mixed_cache_skip_masks,
        mixed_cache_carry_only=mixed_cache_carry_only,
        mixed_cache_qc64=mixed_cache_qc64,
    )
    block = configs.BlockSizes(
        batch_size=batch_size, bq_sz=bq_sz, bkv_sz=bkv_sz, bq_c_sz=bq_c_sz
    )
    return configs.RpaConfigs(
        block=block,
        model=model,
        serve=serve,
        vmem_limit_bytes=128 * 1024 * 1024,
        mode=mode,
    )


def test_mixed_cache_qc64_default_off_and_guards():
    assert envs.TPU_BATCHED_RPA_MIXED_CACHE_QC64 is False
    ok = _make_cfgs()
    assert ok.should_use_mixed_cache_qc64(prefill_block_sizes_explicit=False) is True
    assert ok.use_mixed_cache_carry_only is False
    # Explicit caller override blocks qc64.
    assert ok.should_use_mixed_cache_qc64(prefill_block_sizes_explicit=True) is False
    for kw in (
        dict(mixed_cache_qc64=False),
        dict(mixed_cache_skip_masks=False),
        dict(mode=configs.RpaCase.DECODE),
        dict(scope=configs.AttentionScope.NEW_TOKENS_ONLY),
        dict(fp8_mode="off"),
        dict(bq_sz=1024, bkv_sz=1024),
        dict(bq_c_sz=64),
        dict(batch_size=4),
        dict(num_q_heads=8),
        dict(num_kv_heads=2),
        dict(head_dim=128),
        dict(dtype_kv=jnp.bfloat16),
        dict(dtype_q=jnp.float32),
        dict(dtype_out=jnp.float32),
        dict(cp_group_size=None),
    ):
        c = _make_cfgs(**kw)
        assert (
            c.should_use_mixed_cache_qc64(prefill_block_sizes_explicit=False) is False
        ), kw


@pytest.mark.parametrize("cp,page_size", [(2, 128), (4, 256), (8, 128)])
@pytest.mark.parametrize("qc64_flag", [False, True])
def test_ragged_paged_attention_traces_qc64_override(
    monkeypatch, cp, page_size, qc64_flag
):
    high_vmem_info = dataclasses.replace(
        _FAKE_TPU_INFO, vmem_capacity_bytes=256 * 1024 * 1024
    )
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: high_vmem_info)

    # Force default prefill block to (2, 512, 512, 128) while keeping decode default.
    orig_calc = wrapper.calculate_block_sizes

    def fake_calc(*args, **kwargs):
        dec, _ = orig_calc(*args, **kwargs)
        return dec, configs.BlockSizes(batch_size=2, bq_sz=512, bkv_sz=512, bq_c_sz=128)

    monkeypatch.setattr(wrapper, "calculate_block_sizes", fake_calc)

    seen = []
    orig_kern = kernel.rpa_kernel

    def spy_kern(*args, **kwargs):
        cfgs = kwargs["cfgs"]
        seen.append(
            (cfgs.mode, cfgs.block.bq_sz, cfgs.block.bkv_sz, cfgs.block.bq_c_sz)
        )
        return orig_kern(*args, **kwargs)

    monkeypatch.setattr(kernel, "rpa_kernel", spy_kern)

    num_seqs = 8
    pages_per_seq = 16
    num_pages = num_seqs * pages_per_seq
    q = jax.ShapeDtypeStruct((8192, 16, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((8192, 1, 256), jnp.float8_e4m3fn)
    v = jax.ShapeDtypeStruct((8192, 1, 256), jnp.float8_e4m3fn)
    kv_cache = jax.ShapeDtypeStruct((num_pages, 2, 64, 4, page_size), jnp.float8_e4m3fn)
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
            fp8_mode="prefill",
            mixed_cache_skip_masks=True,
            mixed_cache_qc64=qc64_flag,
        )
    )(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist, cp_rank)

    expected_qc = 64 if qc64_flag else 128
    assert (configs.RpaCase.MIXED, 512, 512, expected_qc) in seen
    # DECODE never gets overridden to qc=64 by this flag.
    for mode, bq, bkv, qc in seen:
        if mode == configs.RpaCase.DECODE:
            assert not (bq == 512 and bkv == 512 and qc == 64)


def test_explicit_prefill_block_sizes_bypass_qc64(monkeypatch):
    high_vmem_info = dataclasses.replace(
        _FAKE_TPU_INFO, vmem_capacity_bytes=256 * 1024 * 1024
    )
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: high_vmem_info)

    seen = []
    orig_kern = kernel.rpa_kernel

    def spy_kern(*args, **kwargs):
        cfgs = kwargs["cfgs"]
        if cfgs.mode == configs.RpaCase.MIXED:
            seen.append(cfgs.block.bq_c_sz)
        return orig_kern(*args, **kwargs)

    monkeypatch.setattr(kernel, "rpa_kernel", spy_kern)

    num_seqs = 8
    pages_per_seq = 16
    num_pages = num_seqs * pages_per_seq
    q = jax.ShapeDtypeStruct((8192, 16, 256), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((8192, 1, 256), jnp.float8_e4m3fn)
    v = jax.ShapeDtypeStruct((8192, 1, 256), jnp.float8_e4m3fn)
    kv_cache = jax.ShapeDtypeStruct((num_pages, 2, 64, 4, 128), jnp.float8_e4m3fn)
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
            cp_group_size=2,
            cp_rank=r,
            attention_scope=configs.AttentionScope.CACHE_ONLY,
            decode_query_size=4,
            prefill_block_sizes=configs.BlockSizes(
                batch_size=2, bq_sz=512, bkv_sz=512, bq_c_sz=128
            ),
            return_lse=True,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            cache_run_ratio=1,
            fp8_mode="prefill",
            mixed_cache_skip_masks=True,
            mixed_cache_qc64=True,
        )
    )(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist, cp_rank)

    assert seen == [128]
