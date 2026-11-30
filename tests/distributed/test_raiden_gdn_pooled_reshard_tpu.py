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
"""Raiden GDN pooled resharding vs dense reference."""

import functools
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden import seq_on_lane as sol
from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import RegionSpec
from vllm_torchtpu.gdn_pool_layout import (
    packed_fp8_ssm_rows,
    pooled_gdn_ssm_state_bytes,
)
from vllm_torchtpu.kernels.gdn.v3 import recurrent_state as recurrent_state_lib
from vllm_torchtpu.kernels.gdn.v3 import wrapper
from vllm_torchtpu.kernels.gdn.v3.config import GDNConfig
from vllm_torchtpu.layers.core import gdn_attention

from .test_raiden_fa_layout_calibration_tpu import _apply_xla_tiled_layout
from .tpu_test_utils import run_in_isolated_process

try:
    from kernels.gdn.v3.gdn_pool_state_utils import (
        read_states,
        write_states,
    )
except ImportError:
    from tests.kernels.gdn.v3.gdn_pool_state_utils import (
        read_states,
        write_states,
    )

pytestmark = pytest.mark.tpu_test

TOL = dict(rtol=1e-3, atol=1e-3)


def test_qk_pair_layout_rejected_for_pooled_gdn(monkeypatch):
    monkeypatch.setenv("TPU_GDN_CONV_QK_PAIR_LAYOUT", "1")
    geometry = rpm.GdnHeadGeometry(
        local_key_heads=2,
        local_value_heads=8,
        key_head_dim=128,
        value_head_dim=128,
        conv_kernel_size=4,
    )
    with pytest.raises(
        rpm.ManifestError, match="TPU_GDN_CONV_QK_PAIR_LAYOUT is not readable"
    ):
        rpm._gdn_conv_regions(
            conv_shape=(1, 3, 1536),
            itemsize=4,
            geometry=geometry,
        )


# The solver block size follows the local value-head count, so a head shard
# and the full-width reference would sum in a different order. Pin it so both
# sides run the same arithmetic and only the transfer is under test.
@mock.patch.object(GDNConfig, "triangular_block_size", property(lambda self: 16))
def _run_reshard_prefill_then_decode(
    ssm_dtype,
    degree,
    carrier_bytes,
    *,
    pair_blocked: bool,
    recurrent_state_format: str | None = None,
):
    is_fp8 = recurrent_state_format == "fp8"
    ssm_itemsize = 4 if (is_fp8 or ssm_dtype == jnp.float32) else 2

    n_kq = 16
    n_v = 64
    d_k = 128
    d_v = 128
    kernel_size = 4
    dim = n_kq * d_k * 2 + n_v * d_v
    kbs = 256
    lanes = carrier_bytes // 4
    pool_block_tokens = 4352 * (1024 // carrier_bytes)
    split = pool_block_tokens // kbs
    num_mgr = 2
    pool_shape = (num_mgr * split, kbs, 1, 4, lanes)
    block_shape = (split, kbs, 1, 4, lanes)
    block_bytes = split * kbs * 1 * 4 * lanes

    keys = iter(jax.random.split(jax.random.key(20261002), 12))

    def normal(shape, scale, dtype=jnp.bfloat16):
        val = jax.random.normal(next(keys), shape, dtype=dtype)
        return val * jnp.asarray(scale, dtype=dtype)

    qkv_prefill = normal((16, dim), 0.5)
    b_prefill = normal((16, n_v), 0.5)
    a_prefill = normal((16, n_v), 0.5)

    qkv_decode = normal((1, dim), 0.5)
    b_decode = normal((1, n_v), 0.5)
    a_decode = normal((1, n_v), 0.5)

    conv_weight = normal((dim, 1, kernel_size), 0.5)
    conv_bias = normal((dim,), 0.1)
    a_log = normal((n_v,), 0.02, dtype=jnp.float32)
    dt_bias = normal((n_v,), 0.02, dtype=jnp.float32) - 2.0

    init_conv = normal((1, kernel_size - 1, dim), 0.5, dtype=jnp.float32)
    init_recurrent = normal(
        (1, n_v, d_k, d_v), 0.5, dtype=jnp.float32 if is_fp8 else ssm_dtype
    )
    init_recurrent_dense = (
        recurrent_state_lib.pack_state(init_recurrent, "fp8")
        if is_fp8
        else init_recurrent
    )

    # 1. Dense tuple reference: prefill 16 tokens -> decode 1 token
    (dense_prefill_conv, dense_prefill_ssm), _ = wrapper.fused_conv1d_gdn(
        qkv=qkv_prefill,
        b=b_prefill,
        a=a_prefill,
        states=(jnp.copy(init_conv), jnp.copy(init_recurrent_dense)),
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=a_log,
        dt_bias=dt_bias,
        query_start_loc=jnp.array([0, 16], dtype=jnp.int32),
        state_indices=jnp.array([0], dtype=jnp.int32),
        distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
        seq_lens=jnp.array([20], dtype=jnp.int32),
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        recurrent_state_format=recurrent_state_format,
    )

    (dense_decode_conv, dense_decode_ssm), dense_decode_out = wrapper.fused_conv1d_gdn(
        qkv=qkv_decode,
        b=b_decode,
        a=a_decode,
        states=(jnp.copy(dense_prefill_conv), jnp.copy(dense_prefill_ssm)),
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=a_log,
        dt_bias=dt_bias,
        query_start_loc=jnp.array([0, 1], dtype=jnp.int32),
        state_indices=jnp.array([0], dtype=jnp.int32),
        distribution=jnp.array([0, 0, 1], dtype=jnp.int32),
        seq_lens=jnp.array([21], dtype=jnp.int32),
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        recurrent_state_format=recurrent_state_format,
    )
    if is_fp8:
        dense_decode_ssm = recurrent_state_lib.unpack_state(
            dense_decode_ssm, "fp8", n_v=n_v, d_k=d_k
        )

    # 2. Producer shards: prefill 16 tokens into head-sharded local pools
    n_kq_local = n_kq // degree
    n_v_local = n_v // degree
    local_dim = 2 * n_kq_local * d_k + n_v_local * d_v
    geom_local = rpm.GdnHeadGeometry(
        local_key_heads=n_kq_local,
        local_value_heads=n_v_local,
        key_head_dim=d_k,
        value_head_dim=d_v,
        conv_kernel_size=kernel_size,
    )

    row_stride = local_dim * 4
    key_bytes = d_k * 4
    value_bytes = d_v * 4

    ssm_dtype_tag = "torch.float32" if ssm_dtype == jnp.float32 else "torch.bfloat16"
    src_ssm_bytes = pooled_gdn_ssm_state_bytes(
        num_v_heads=n_v_local,
        head_k_dim=d_k,
        head_v_dim=d_v,
        dtype=ssm_dtype_tag,
        recurrent_state_format=recurrent_state_format,
    )
    dst_ssm_bytes = pooled_gdn_ssm_state_bytes(
        num_v_heads=n_v,
        head_k_dim=d_k,
        head_v_dim=d_v,
        dtype=ssm_dtype_tag,
        recurrent_state_format=recurrent_state_format,
    )

    # Garbage-fill on packed FP8 so any unread trailing scale pad or missed live
    # byte holds NaN bits rather than hiding behind zero-initialization.
    dst_phys = np.full(block_bytes, 0xFF if is_fp8 else 0, dtype=np.uint8)

    for r in range(degree):
        q_slice = slice(r * n_kq_local * d_k, (r + 1) * n_kq_local * d_k)
        k_slice = slice(
            n_kq * d_k + r * n_kq_local * d_k, n_kq * d_k + (r + 1) * n_kq_local * d_k
        )
        v_slice = slice(
            2 * n_kq * d_k + r * n_v_local * d_v,
            2 * n_kq * d_k + (r + 1) * n_v_local * d_v,
        )

        qkv_r = jnp.concatenate(
            [qkv_prefill[:, q_slice], qkv_prefill[:, k_slice], qkv_prefill[:, v_slice]],
            axis=-1,
        )
        b_r = b_prefill[:, r * n_v_local : (r + 1) * n_v_local]
        a_r = a_prefill[:, r * n_v_local : (r + 1) * n_v_local]
        conv_weight_r = jnp.concatenate(
            [conv_weight[q_slice], conv_weight[k_slice], conv_weight[v_slice]], axis=0
        )
        conv_bias_r = jnp.concatenate(
            [conv_bias[q_slice], conv_bias[k_slice], conv_bias[v_slice]], axis=0
        )
        a_log_r = a_log[r * n_v_local : (r + 1) * n_v_local]
        dt_bias_r = dt_bias[r * n_v_local : (r + 1) * n_v_local]

        init_conv_r = jnp.concatenate(
            [
                init_conv[:, :, q_slice],
                init_conv[:, :, k_slice],
                init_conv[:, :, v_slice],
            ],
            axis=-1,
        )
        init_recurrent_r = init_recurrent[:, r * n_v_local : (r + 1) * n_v_local]

        pool_r = jnp.zeros(pool_shape, dtype=jnp.int8)
        pool_r = write_states(
            pool_r,
            init_recurrent_r,
            init_conv_r,
            np.array([1], dtype=np.int32),
            split=split,
            recurrent_dtype=ssm_dtype,
            recurrent_state_format=recurrent_state_format,
        )

        pool_r, _ = gdn_attention.run_jax_gdn_attention_pooled_local(
            mixed_qkv=qkv_r,
            b=b_r,
            a=a_r,
            recurrent_state=pool_r,
            conv_weight=conv_weight_r,
            conv_bias=conv_bias_r,
            A_log=a_log_r,
            dt_bias=dt_bias_r,
            query_start_loc=jnp.array([0, 16], dtype=jnp.int32),
            state_indices=jnp.array([1], dtype=jnp.int32),
            distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
            seq_lens=jnp.array([20], dtype=jnp.int32),
            n_kq=n_kq_local,
            n_v=n_v_local,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            pool_block_tokens=pool_block_tokens,
            recurrent_state_dtype=ssm_dtype,
            recurrent_state_format=recurrent_state_format,
        )

        # 3. Transfer: Lower spans and copy physical bytes into destination
        if pair_blocked:
            conv_regions = (
                RegionSpec(
                    "gdn_conv_qk", 0, row_stride, 2 * n_kq_local * key_bytes, 3, 1
                ),
                RegionSpec(
                    "gdn_conv_v",
                    2 * n_kq_local * key_bytes,
                    row_stride,
                    value_bytes,
                    3,
                    n_v_local,
                ),
            )
        else:
            conv_regions = rpm._gdn_conv_regions(
                conv_shape=(1, kernel_size - 1, local_dim),
                itemsize=4,
                geometry=geom_local,
            )
        ssm_shape = (
            (1, packed_fp8_ssm_rows(n_v_local, d_k), d_v)
            if is_fp8
            else (1, n_v_local, d_v, d_k)
        )
        ssm_regions = rpm._gdn_ssm_regions(
            ssm_shape=ssm_shape,
            itemsize=ssm_itemsize,
            geometry=geom_local,
            recurrent_state_format=recurrent_state_format,
        )

        reg_ssm = sol.lower_gdn_state_shard_spans_sol(
            tag="gdn.ssm.l0",
            block_id=0,
            transfer_rank=r,
            parallelism=degree,
            regions=ssm_regions,
            dst_shards=1,
            physical_granule_bytes=carrier_bytes,
        )
        reg_conv = sol.lower_gdn_state_shard_spans_sol(
            tag="gdn.conv.l0",
            block_id=0,
            transfer_rank=r,
            parallelism=degree,
            regions=conv_regions,
            dst_shards=1,
            physical_granule_bytes=carrier_bytes,
        )

        block1_slice_r = np.asarray(pool_r[1 * split : 2 * split]).view(np.uint8)
        raw_src_r = _apply_xla_tiled_layout(
            block1_slice_r, (4, 3, 2, 1, 0), ((4, 128), (4, 1))
        )

        for span in reg_ssm.spans:
            for i in range(span.count):
                s_off = span.src_offset_bytes + i * span.src_stride_bytes
                d_off = span.dst_offset_bytes + i * span.dst_stride_bytes
                dst_phys[d_off : d_off + span.size_bytes] = raw_src_r[
                    s_off : s_off + span.size_bytes
                ]

        for span in reg_conv.spans:
            for i in range(span.count):
                s_off = (
                    src_ssm_bytes + span.src_offset_bytes + i * span.src_stride_bytes
                )
                d_off = (
                    dst_ssm_bytes + span.dst_offset_bytes + i * span.dst_stride_bytes
                )
                dst_phys[d_off : d_off + span.size_bytes] = raw_src_r[
                    s_off : s_off + span.size_bytes
                ]

    # 4. Un-tile destination block 1 back into destination pool
    idx = _apply_xla_tiled_layout(
        np.arange(block_bytes).reshape(block_shape), (4, 3, 2, 1, 0), ((4, 128), (4, 1))
    )
    dst_block1_logical = np.empty(block_bytes, dtype=np.uint8)
    dst_block1_logical[idx] = dst_phys
    dst_pool = jnp.zeros(pool_shape, dtype=jnp.int8)
    dst_pool = dst_pool.at[1 * split : 2 * split].set(
        dst_block1_logical.reshape(block_shape).view(jnp.int8)
    )

    # Read back states before decode
    _, pre_decode_conv = read_states(
        dst_pool,
        np.array([1], dtype=np.int32),
        split=split,
        recurrent_shape=(n_v, d_k, d_v),
        conv_shape=(kernel_size - 1, dim),
        recurrent_dtype=ssm_dtype,
        recurrent_state_format=recurrent_state_format,
    )

    # 5. Full-width decode on destination pool
    dst_pool, pooled_decode_out = gdn_attention.run_jax_gdn_attention_pooled_local(
        mixed_qkv=qkv_decode,
        b=b_decode,
        a=a_decode,
        recurrent_state=dst_pool,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        A_log=a_log,
        dt_bias=dt_bias,
        query_start_loc=jnp.array([0, 1], dtype=jnp.int32),
        state_indices=jnp.array([1], dtype=jnp.int32),
        distribution=jnp.array([0, 0, 1], dtype=jnp.int32),
        seq_lens=jnp.array([21], dtype=jnp.int32),
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        pool_block_tokens=pool_block_tokens,
        recurrent_state_dtype=ssm_dtype,
        recurrent_state_format=recurrent_state_format,
    )

    final_ssm, final_conv = read_states(
        dst_pool,
        np.array([1], dtype=np.int32),
        split=split,
        recurrent_shape=(n_v, d_k, d_v),
        conv_shape=(kernel_size - 1, dim),
        recurrent_dtype=ssm_dtype,
        recurrent_state_format=recurrent_state_format,
    )

    return (
        pre_decode_conv,
        dense_prefill_conv,
        pooled_decode_out,
        dense_decode_out,
        final_conv,
        dense_decode_conv,
        final_ssm,
        dense_decode_ssm,
    )


def _check_reshard_matches_dense(ssm_dtype_name, degree, carrier_bytes):
    if ssm_dtype_name == "fp8":
        ssm_dtype = jnp.uint32
        recurrent_state_format = "fp8"
    else:
        ssm_dtype = jnp.float32 if ssm_dtype_name == "float32" else jnp.bfloat16
        recurrent_state_format = None
    (
        pre_decode_conv,
        dense_prefill_conv,
        pooled_decode_out,
        dense_decode_out,
        final_conv,
        dense_decode_conv,
        final_ssm,
        dense_decode_ssm,
    ) = _run_reshard_prefill_then_decode(
        ssm_dtype,
        degree,
        carrier_bytes,
        pair_blocked=False,
        recurrent_state_format=recurrent_state_format,
    )

    assert bool(jnp.allclose(pre_decode_conv[0], dense_prefill_conv[0], **TOL))
    assert bool(jnp.allclose(pooled_decode_out, dense_decode_out, **TOL))
    assert bool(jnp.allclose(final_conv[0], dense_decode_conv[0], **TOL))
    assert bool(jnp.allclose(final_ssm[0], dense_decode_ssm[0], **TOL))


def _check_qk_pair_layout_scrambles():
    (
        pre_decode_conv,
        dense_prefill_conv,
        pooled_decode_out,
        dense_decode_out,
        final_conv,
        dense_decode_conv,
        final_ssm,
        dense_decode_ssm,
    ) = _run_reshard_prefill_then_decode(jnp.float32, 8, 1024, pair_blocked=True)

    # Scramble checks: pair-blocked lowering scrambles conv state
    # and corrupts decode output
    assert not bool(jnp.allclose(pre_decode_conv[0], dense_prefill_conv[0], **TOL))
    assert not bool(jnp.allclose(pooled_decode_out, dense_decode_out, **TOL))
    assert not bool(jnp.allclose(final_conv[0], dense_decode_conv[0], **TOL))
    assert not bool(jnp.allclose(final_ssm[0], dense_decode_ssm[0], **TOL))


# Both tests run JAX on the TPU; keep that runtime out of the pytest process
# so later tests that start their own engine or worker group can still claim
# the chips.
@pytest.mark.parametrize("ssm_dtype_name", ["float32", "bfloat16", "fp8"])
@pytest.mark.parametrize("degree", [2, 8])
@pytest.mark.parametrize("carrier_bytes", [512, 1024])
def test_pooled_gdn_state_reshard_matches_dense(ssm_dtype_name, degree, carrier_bytes):
    run_in_isolated_process(
        functools.partial(
            _check_reshard_matches_dense, ssm_dtype_name, degree, carrier_bytes
        )
    )


def test_qk_pair_layout_scrambles_pooled_gdn_decode():
    run_in_isolated_process(_check_qk_pair_layout_scrambles)


@mock.patch.object(GDNConfig, "triangular_block_size", property(lambda self: 16))
def _check_fp8_trailing_pad_garbage_reshard():
    # n_kq=8, n_v=16, degree=4 -> n_kq_local=2 (1024 B Q/K), n_v_local=4 (4
    # trailing scale pad rows = 2048 B at [67584:69632) before conv).
    n_kq, n_v, d_k, d_v, kernel_size, degree = 8, 16, 128, 128, 4, 4
    n_kq_local, n_v_local = n_kq // degree, n_v // degree
    dim = (2 * n_kq + n_v) * d_k
    local_dim = (2 * n_kq_local + n_v_local) * d_k
    carrier_bytes = 1024
    kbs = 256
    lanes = carrier_bytes // 4
    pool_block_tokens = 1024
    split = pool_block_tokens // kbs
    pool_shape = (2 * split, kbs, 1, 4, lanes)
    block_shape = (split, kbs, 1, 4, lanes)
    block_bytes = split * kbs * 1 * 4 * lanes

    keys = iter(jax.random.split(jax.random.key(20261130), 12))

    def normal(shape, scale, dtype=jnp.bfloat16):
        return jax.random.normal(next(keys), shape, dtype=dtype) * jnp.asarray(
            scale, dtype=dtype
        )

    qkv_prefill = normal((16, dim), 0.5)
    b_prefill = normal((16, n_v), 0.5)
    a_prefill = normal((16, n_v), 0.5)
    qkv_decode = normal((1, dim), 0.5)
    b_decode = normal((1, n_v), 0.5)
    a_decode = normal((1, n_v), 0.5)
    conv_weight = normal((dim, 1, kernel_size), 0.5)
    conv_bias = normal((dim,), 0.1)
    a_log = normal((n_v,), 0.02, dtype=jnp.float32)
    dt_bias = normal((n_v,), 0.02, dtype=jnp.float32) - 2.0
    init_conv = normal((1, kernel_size - 1, dim), 0.5, dtype=jnp.float32)
    init_recurrent = normal((1, n_v, d_k, d_v), 0.5, dtype=jnp.float32)

    # Full-width dense FP8 reference: prefill 16 tokens -> decode 1 token.
    init_packed = recurrent_state_lib.pack_state(init_recurrent, "fp8")
    (dense_prefill_conv, dense_prefill_ssm), _ = wrapper.fused_conv1d_gdn(
        qkv=qkv_prefill,
        b=b_prefill,
        a=a_prefill,
        states=(jnp.copy(init_conv), jnp.copy(init_packed)),
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=a_log,
        dt_bias=dt_bias,
        query_start_loc=jnp.array([0, 16], dtype=jnp.int32),
        state_indices=jnp.array([0], dtype=jnp.int32),
        distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
        seq_lens=jnp.array([20], dtype=jnp.int32),
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        recurrent_state_format="fp8",
    )
    (_, dense_decode_ssm), dense_decode_out = wrapper.fused_conv1d_gdn(
        qkv=qkv_decode,
        b=b_decode,
        a=a_decode,
        states=(jnp.copy(dense_prefill_conv), jnp.copy(dense_prefill_ssm)),
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=a_log,
        dt_bias=dt_bias,
        query_start_loc=jnp.array([0, 1], dtype=jnp.int32),
        state_indices=jnp.array([0], dtype=jnp.int32),
        distribution=jnp.array([0, 0, 1], dtype=jnp.int32),
        seq_lens=jnp.array([21], dtype=jnp.int32),
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        recurrent_state_format="fp8",
    )
    dense_decode_ssm = recurrent_state_lib.unpack_state(
        dense_decode_ssm, "fp8", n_v=n_v, d_k=d_k
    )

    idx = _apply_xla_tiled_layout(
        np.arange(block_bytes).reshape(block_shape), (4, 3, 2, 1, 0), ((4, 128), (4, 1))
    )

    def _untile_into_pool(phys: np.ndarray) -> jax.Array:
        logical = np.empty(block_bytes, dtype=np.uint8)
        logical[idx] = phys
        pool = jnp.zeros(pool_shape, dtype=jnp.int8)
        return pool.at[split : 2 * split].set(
            logical.reshape(block_shape).view(jnp.int8)
        )

    def _slice_qkv(arr, r, *, axis):
        q = slice(r * n_kq_local * d_k, (r + 1) * n_kq_local * d_k)
        k = slice(
            n_kq * d_k + r * n_kq_local * d_k, n_kq * d_k + (r + 1) * n_kq_local * d_k
        )
        v = slice(
            2 * n_kq * d_k + r * n_v_local * d_v,
            2 * n_kq * d_k + (r + 1) * n_v_local * d_v,
        )
        if axis == -1:
            return jnp.concatenate([arr[..., q], arr[..., k], arr[..., v]], axis=-1)
        return jnp.concatenate([arr[q], arr[k], arr[v]], axis=0)

    geom_local = rpm.GdnHeadGeometry(
        local_key_heads=n_kq_local,
        local_value_heads=n_v_local,
        key_head_dim=d_k,
        value_head_dim=d_v,
        conv_kernel_size=kernel_size,
    )
    geom_full = rpm.GdnHeadGeometry(
        local_key_heads=n_kq,
        local_value_heads=n_v,
        key_head_dim=d_k,
        value_head_dim=d_v,
        conv_kernel_size=kernel_size,
    )
    src_ssm_bytes = pooled_gdn_ssm_state_bytes(
        num_v_heads=n_v_local,
        head_k_dim=d_k,
        head_v_dim=d_v,
        recurrent_state_format="fp8",
    )
    full_ssm_bytes = pooled_gdn_ssm_state_bytes(
        num_v_heads=n_v, head_k_dim=d_k, head_v_dim=d_v, recurrent_state_format="fp8"
    )
    live_local_ssm = n_v_local * (16_384 + 512)
    assert src_ssm_bytes - live_local_ssm == 2048  # 4 trailing scale pad rows

    # A. Fan-in (4 -> 16): poison trailing 4 pad rows on each source and all
    # destination bytes with 0xFF garbage before transferring live spans.
    dst_full_phys = np.full(block_bytes, 0xFF, dtype=np.uint8)
    for r in range(degree):
        pool_r = write_states(
            jnp.zeros(pool_shape, dtype=jnp.int8),
            init_recurrent[:, r * n_v_local : (r + 1) * n_v_local],
            _slice_qkv(init_conv, r, axis=-1),
            np.array([1], dtype=np.int32),
            split=split,
            recurrent_dtype=jnp.uint32,
            recurrent_state_format="fp8",
        )
        pool_r, _ = gdn_attention.run_jax_gdn_attention_pooled_local(
            mixed_qkv=_slice_qkv(qkv_prefill, r, axis=-1),
            b=b_prefill[:, r * n_v_local : (r + 1) * n_v_local],
            a=a_prefill[:, r * n_v_local : (r + 1) * n_v_local],
            recurrent_state=pool_r,
            conv_weight=_slice_qkv(conv_weight, r, axis=0),
            conv_bias=_slice_qkv(conv_bias, r, axis=0),
            A_log=a_log[r * n_v_local : (r + 1) * n_v_local],
            dt_bias=dt_bias[r * n_v_local : (r + 1) * n_v_local],
            query_start_loc=jnp.array([0, 16], dtype=jnp.int32),
            state_indices=jnp.array([1], dtype=jnp.int32),
            distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
            seq_lens=jnp.array([20], dtype=jnp.int32),
            n_kq=n_kq_local,
            n_v=n_v_local,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            pool_block_tokens=pool_block_tokens,
            recurrent_state_dtype=jnp.uint32,
            recurrent_state_format="fp8",
        )
        raw_src = _apply_xla_tiled_layout(
            np.asarray(pool_r[split : 2 * split]).view(np.uint8),
            (4, 3, 2, 1, 0),
            ((4, 128), (4, 1)),
        ).copy()
        raw_src[live_local_ssm:src_ssm_bytes] = 0xFF
        reg_ssm = sol.lower_gdn_state_shard_spans_sol(
            tag="gdn.ssm.l0",
            block_id=0,
            transfer_rank=r,
            parallelism=degree,
            regions=rpm._gdn_ssm_regions(
                ssm_shape=(1, packed_fp8_ssm_rows(n_v_local, d_k), d_v),
                itemsize=4,
                geometry=geom_local,
                recurrent_state_format="fp8",
            ),
            dst_shards=1,
            physical_granule_bytes=carrier_bytes,
        )
        reg_conv = sol.lower_gdn_state_shard_spans_sol(
            tag="gdn.conv.l0",
            block_id=0,
            transfer_rank=r,
            parallelism=degree,
            regions=rpm._gdn_conv_regions(
                conv_shape=(1, kernel_size - 1, local_dim),
                itemsize=4,
                geometry=geom_local,
            ),
            dst_shards=1,
            physical_granule_bytes=carrier_bytes,
        )
        for span in reg_ssm.spans:
            for i in range(span.count):
                s0 = span.src_offset_bytes + i * span.src_stride_bytes
                d0 = span.dst_offset_bytes + i * span.dst_stride_bytes
                dst_full_phys[d0 : d0 + span.size_bytes] = raw_src[
                    s0 : s0 + span.size_bytes
                ]
        for span in reg_conv.spans:
            for i in range(span.count):
                s0 = src_ssm_bytes + span.src_offset_bytes + i * span.src_stride_bytes
                d0 = full_ssm_bytes + span.dst_offset_bytes + i * span.dst_stride_bytes
                dst_full_phys[d0 : d0 + span.size_bytes] = raw_src[
                    s0 : s0 + span.size_bytes
                ]

    dst_full_pool = _untile_into_pool(dst_full_phys)
    dst_full_pool_after, fanin_decode_out = (
        gdn_attention.run_jax_gdn_attention_pooled_local(
            mixed_qkv=qkv_decode,
            b=b_decode,
            a=a_decode,
            recurrent_state=dst_full_pool,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            A_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=jnp.array([0, 1], dtype=jnp.int32),
            state_indices=jnp.array([1], dtype=jnp.int32),
            distribution=jnp.array([0, 0, 1], dtype=jnp.int32),
            seq_lens=jnp.array([21], dtype=jnp.int32),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            pool_block_tokens=pool_block_tokens,
            recurrent_state_dtype=jnp.uint32,
            recurrent_state_format="fp8",
        )
    )
    fanin_ssm, _ = read_states(
        dst_full_pool_after,
        np.array([1], dtype=np.int32),
        split=split,
        recurrent_shape=(n_v, d_k, d_v),
        conv_shape=(kernel_size - 1, dim),
        recurrent_dtype=jnp.uint32,
        recurrent_state_format="fp8",
    )
    assert bool(jnp.allclose(fanin_decode_out, dense_decode_out, **TOL))
    assert bool(jnp.allclose(fanin_ssm[0], dense_decode_ssm[0], **TOL))

    # B. Full-width split (16 -> 4): poison every destination shard (including
    # its 4 trailing scale pad rows) with 0xFF garbage, copy only live spans,
    # and confirm decode on every 4-head shard matches dense decode.
    reg_split_ssm = sol.lower_gdn_state_shard_spans_sol(
        tag="gdn.ssm.l0",
        block_id=0,
        transfer_rank=0,
        parallelism=1,
        regions=rpm._gdn_ssm_regions(
            ssm_shape=(1, packed_fp8_ssm_rows(n_v, d_k), d_v),
            itemsize=4,
            geometry=geom_full,
            recurrent_state_format="fp8",
        ),
        dst_shards=degree,
        physical_granule_bytes=carrier_bytes,
    )
    reg_split_conv = sol.lower_gdn_state_shard_spans_sol(
        tag="gdn.conv.l0",
        block_id=0,
        transfer_rank=0,
        parallelism=1,
        regions=rpm._gdn_conv_regions(
            conv_shape=(1, kernel_size - 1, dim), itemsize=4, geometry=geom_full
        ),
        dst_shards=degree,
        physical_granule_bytes=carrier_bytes,
    )
    dst_shards_phys = [
        np.full(block_bytes, 0xFF, dtype=np.uint8) for _ in range(degree)
    ]
    for span in reg_split_ssm.spans:
        assert span.dst_unit_ordinal is not None
        for i in range(span.count):
            s0 = span.src_offset_bytes + i * span.src_stride_bytes
            d0 = span.dst_offset_bytes + i * span.dst_stride_bytes
            dst_shards_phys[span.dst_unit_ordinal][d0 : d0 + span.size_bytes] = (
                dst_full_phys[s0 : s0 + span.size_bytes]
            )
    for span in reg_split_conv.spans:
        assert span.dst_unit_ordinal is not None
        for i in range(span.count):
            s0 = full_ssm_bytes + span.src_offset_bytes + i * span.src_stride_bytes
            d0 = src_ssm_bytes + span.dst_offset_bytes + i * span.dst_stride_bytes
            dst_shards_phys[span.dst_unit_ordinal][d0 : d0 + span.size_bytes] = (
                dst_full_phys[s0 : s0 + span.size_bytes]
            )
    split_outs = []
    for r in range(degree):
        # Trailing 4 scale pad rows remain 0xFF garbage on every shard.
        assert np.all(dst_shards_phys[r][live_local_ssm:src_ssm_bytes] == 0xFF)
        shard_pool = _untile_into_pool(dst_shards_phys[r])
        _, shard_out = gdn_attention.run_jax_gdn_attention_pooled_local(
            mixed_qkv=_slice_qkv(qkv_decode, r, axis=-1),
            b=b_decode[:, r * n_v_local : (r + 1) * n_v_local],
            a=a_decode[:, r * n_v_local : (r + 1) * n_v_local],
            recurrent_state=shard_pool,
            conv_weight=_slice_qkv(conv_weight, r, axis=0),
            conv_bias=_slice_qkv(conv_bias, r, axis=0),
            A_log=a_log[r * n_v_local : (r + 1) * n_v_local],
            dt_bias=dt_bias[r * n_v_local : (r + 1) * n_v_local],
            query_start_loc=jnp.array([0, 1], dtype=jnp.int32),
            state_indices=jnp.array([1], dtype=jnp.int32),
            distribution=jnp.array([0, 0, 1], dtype=jnp.int32),
            seq_lens=jnp.array([21], dtype=jnp.int32),
            n_kq=n_kq_local,
            n_v=n_v_local,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            pool_block_tokens=pool_block_tokens,
            recurrent_state_dtype=jnp.uint32,
            recurrent_state_format="fp8",
        )
        split_outs.append(shard_out)
    assert bool(
        jnp.allclose(jnp.concatenate(split_outs, axis=1), dense_decode_out, **TOL)
    )


def test_pooled_gdn_fp8_reshard_ignores_trailing_scale_pad_garbage():
    run_in_isolated_process(_check_fp8_trailing_pad_garbage_reshard)
