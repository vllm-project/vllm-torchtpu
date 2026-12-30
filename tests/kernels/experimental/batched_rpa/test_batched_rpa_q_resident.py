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
"""Tests for batched RPA trims, q_resident, half_width_decode, and merged_phases."""

import jax
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs,
    kernel,
    wrapper,
)


def test_schedule_read_size_aligns_to_128_and_caps():
    assert kernel.schedule_read_size(4, 1, 1024) == 128
    assert kernel.schedule_read_size(4, 33, 1024) == 256
    assert kernel.schedule_read_size(8, 200, 1024) == 1024


def test_rpa_config_cache_only_trims_and_q_resident(monkeypatch):
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType

    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(configs.pltpu, "get_tpu_info", lambda: info)
    mesh = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", 1, "tpu"),
    )
    serve_cache = configs.ServingConfigs(
        num_seqs=16,
        num_page_indices=64,
        total_q_tokens=64,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        page_size=128,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        attention_scope=configs.AttentionScope.CACHE_ONLY,
        q_resident_enabled=True,
    )
    vmem_limit = info.vmem_capacity_bytes
    with jax.sharding.use_abstract_mesh(mesh):
        decode_cfg = configs.RpaConfigs(
            block=configs.BlockSizes(bq_sz=4, bq_c_sz=4, bkv_sz=256, batch_size=8),
            model=configs.ModelConfigs(
                num_q_heads=16,
                num_kv_heads=1,
                head_dim=256,
                mask_value=-1e9,
                sliding_window=None,
                sm_scale=1.0,
            ),
            serve=serve_cache,
            mode=configs.RpaCase.DECODE,
            vmem_limit_bytes=vmem_limit,
        )
        assert decode_cfg.reads_new_kv is False
        assert decode_cfg.stitches_new_kv is False
        assert decode_cfg.zeroes_kv_window is False
        assert decode_cfg.q_resident is True
        assert decode_cfg.q_resident_shape[1] == 64 + 4

        prefill_cfg = configs.RpaConfigs(
            block=configs.BlockSizes(bq_sz=4, bq_c_sz=4, bkv_sz=256, batch_size=2),
            model=decode_cfg.model,
            serve=serve_cache,
            mode=configs.RpaCase.MIXED,
            vmem_limit_bytes=vmem_limit,
        )
        assert prefill_cfg.q_resident is False


def test_init_lse_false_rejects_sliding_window(monkeypatch):
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType

    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(wrapper.pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(kernel.pltpu, "get_tpu_info", lambda: info)
    mesh = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", 1, "tpu"),
    )
    with (
        jax.sharding.use_abstract_mesh(mesh),
        pytest.raises(ValueError, match="sliding window"),
    ):
        wrapper.ragged_paged_attention(
            queries=jnp.zeros((8, 4, 128), jnp.bfloat16),
            keys=jnp.zeros((8, 1, 128), jnp.bfloat16),
            values=jnp.zeros((8, 1, 128), jnp.bfloat16),
            kv_cache=jnp.zeros((8, 128, 2, 1, 128), jnp.bfloat16),
            kv_lens=jnp.ones((4,), jnp.int32),
            page_indices=jnp.zeros((8,), jnp.int32),
            cu_q_lens=jnp.arange(5, dtype=jnp.int32),
            distribution=jnp.array([4, 4, 4], dtype=jnp.int32),
            sliding_window=128,
            return_lse=True,
            init_lse=False,
        )


@pytest.mark.parametrize("cp,h_loc,page,t", [(2, 8, 256, 128), (4, 4, 640, 256)])
def test_q_resident_fp8_export(monkeypatch, cp, h_loc, page, t) -> None:
    """q_resident + merged_phases + half_width_decode export with FP8 Q/KV."""
    from jax import export
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType

    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(wrapper.pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(kernel.pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setenv("TPU_BATCHED_RPA_Q_RESIDENT", "1")
    monkeypatch.setenv("TPU_BATCHED_RPA_MERGED_PHASES", "1")
    monkeypatch.setenv("TPU_BATCHED_RPA_HALF_WIDTH_DECODE", "1")

    seq = configs.KVLayout.SEQ_ALONG_LANE
    fp8, bf16 = jnp.float8_e4m3fn, jnp.bfloat16
    pool_shape = wrapper.get_kv_cache_shape(128, page, 1, 256, fp8, seq)
    mesh = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", 1, "tpu"),
    )

    def fn(q, k, v, pool, kv_lens, pages, cu, dist, cp_rank):
        return wrapper.ragged_paged_attention.__wrapped__(
            q,
            k,
            v,
            pool,
            kv_lens,
            pages,
            cu,
            dist,
            sm_scale=256**-0.5,
            k_scale=1.0,
            v_scale=1.0,
            cp_group_size=cp,
            cp_rank=cp_rank,
            attention_scope=configs.AttentionScope.CACHE_ONLY,
            decode_query_size=4,
            return_lse=True,
            compact_lse=False,
            kv_layout=seq,
            init_lse=False,
            out_dtype=bf16,
        )

    with jax.sharding.use_abstract_mesh(mesh):
        exp = export.export(jax.jit(fn), platforms=["tpu"])(
            jax.ShapeDtypeStruct((t, cp * h_loc, 256), fp8),
            jax.ShapeDtypeStruct((t, 1, 256), fp8),
            jax.ShapeDtypeStruct((t, 1, 256), fp8),
            jax.ShapeDtypeStruct(pool_shape, fp8),
            jax.ShapeDtypeStruct((64,), jnp.int32),
            jax.ShapeDtypeStruct((256,), jnp.int32),
            jax.ShapeDtypeStruct((65,), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        )
    assert len(exp.mlir_module_serialized) > 0
