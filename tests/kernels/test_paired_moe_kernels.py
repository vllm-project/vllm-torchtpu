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
"""JAX kernel contracts for the EP4 prefill MoE dispatch and combine path."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import NamedSharding, PartitionSpec

from vllm_torchtpu.kernels.collectives.paired_reduce_scatter import (
    paired_reduce_scatter,
    paired_reduce_scatter_f32_masked,
)
from vllm_torchtpu.kernels.megablox import packed_lhs
from vllm_torchtpu.kernels.sparse_core import ragged_gather_v2 as dispatch
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import (
    config,
    kernel,
    wrapper,
)


@pytest.fixture
def v7x_info():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


@pytest.fixture
def v7x():
    if (
        jax.default_backend() != "tpu"
        or pltpu.get_tpu_info().chip_version != pltpu.ChipVersion.TPU_7X
    ):
        pytest.skip("Requires TPU7x")


def test_block_quantization():
    x = jnp.array([[0, 0, 0], [1, -448, 128], [-2, 0, 0]], jnp.bfloat16)
    dtype = jnp.dtype(jnp.float8_e4m3fn)
    q, scale = packed_lhs.quantize_block(x, dtype, 448.0)
    np.testing.assert_array_equal(scale[:, 0], jnp.array([0, 1, 2 / 448], jnp.bfloat16))
    np.testing.assert_array_equal(
        q.astype(jnp.float32), [[0, 0, 0], [1, -448, 128], [-448, 0, 0]]
    )


@pytest.mark.parametrize("stride", [3072, 3201])
def test_stride_must_cover_payload_and_align(monkeypatch, stride, v7x_info):
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v7x_info)
    monkeypatch.setattr(dispatch, "get_sparse_core_info", lambda: v7x_info.sparse_core)
    index = jnp.zeros((1,), jnp.int32)
    with pytest.raises(ValueError, match="output_stride"):
        dispatch.ragged_gather_v2(
            jnp.zeros((16, 3200), jnp.bfloat16),
            index,
            index,
            index,
            output_stride=stride,
        )


@pytest.mark.tpu_test
def test_packed_rows_are_independently_addressable(v7x):
    rows, width = 128, packed_lhs.HIDDEN
    x = jax.random.normal(jax.random.key(30), (1024, width), jnp.bfloat16)
    x = x.at[0].set(0).at[1, ::512].set(64).at[-1].set(jnp.nan)
    order = (jnp.arange(rows) * 71) % 1023
    words = packed_lhs.pack(x)[order]

    # Re-quantize the independently permuted source with the native GMM
    # arithmetic. Include all blocks so scale and lane swaps are visible.
    def compare(src, payload, out):
        for k in range(0, width, packed_lhs.BLOCK):
            dtype = jnp.dtype(jnp.float8_e4m3fn)
            q, s = packed_lhs.quantize_block(
                src[:, k : k + packed_lhs.BLOCK], dtype, 448.0
            )
            got, scale = packed_lhs.unpack_block(payload[...], k)
            out[:, k : k + packed_lhs.BLOCK] = jnp.where(
                (q.astype(jnp.bfloat16) == got.astype(jnp.bfloat16)) & (s == scale),
                jnp.int32(0),
                jnp.int32(1),
            )

    diff = pl.pallas_call(
        compare, out_shape=jax.ShapeDtypeStruct((rows, width), jnp.int32)
    )(x[order], words)
    np.testing.assert_array_equal(diff, 0)


def _config(info, **kwargs):
    fields = dict(
        input_size=32768,
        source_rows=32768,
        hidden_size=6144,
        reduce_group_size=8,
        in_dtype=jnp.bfloat16,
        core_axis_name="core",
        subcore_axis_name="subcore",
        tpu_info=info,
    )
    return config.Config(**(fields | kwargs))


def test_final_row_scatter_shape(v7x_info):
    cfg = _config(v7x_info)
    assert cfg.use_final_row_scatter
    assert (cfg.col_chunk_size, cfg.num_col_chunks) == (768, 4)


@pytest.mark.parametrize(
    "fields",
    [
        {"hidden_size": 4096},
        {"reduce_group_size": 4},
        {"in_dtype": jnp.float32},
        {"input_size": 512, "source_rows": 512},
        {"input_size": 32767, "source_rows": 32767},
        {"input_size": 32769, "source_rows": 32769},
        {"input_size": 32776, "source_rows": 32776},
        {"input_size": 32769},
        {"source_rows": 32769},
    ],
)
def test_final_row_scatter_requires_exact_shape(v7x_info, fields):
    cfg = _config(v7x_info, **fields)
    assert not cfg.use_final_row_scatter
    if cfg.input_size != cfg.source_rows:
        assert cfg.col_chunk_size == 1024


@pytest.mark.parametrize("count", [0, 1, 15, 16, 17, 63, 64, 65, 128, 155])
def test_only_final_valid_lane_writes(monkeypatch, count, v7x_info):
    # Use NumPy arrays for scratch storage, and emulate SC gather on the host.
    monkeypatch.setattr(kernel.pl, "ds", lambda pos, n: slice(int(pos), int(pos) + n))
    monkeypatch.setattr(
        kernel.plsc, "load_gather", lambda ref, indices: ref[indices[0]]
    )
    cfg = _config(v7x_info)
    # Three routes per token cross 16-lane and 64-row boundaries. Padding
    # repeats the last destination to exercise the end-of-valid-prefix case.
    rows = np.arange(cfg.window_size, dtype=np.int32)
    ids = np.minimum(rows, max(count - 1, 0)) // 3
    sorted_rows = ids * 8 + rows % 3
    outputs = []
    for block in range(max(1, (count + 63) // 64)):
        dst = jnp.asarray(ids[block * 64 : (block + 1) * 64])
        result = np.full((64,), -2, dtype=np.int32)
        scratch = SimpleNamespace(
            dst_indices_vmem=dst,
            sorted_by_validity_vmem=sorted_rows,
            next_window_first_row_vmem=np.zeros((16,), dtype=np.int32),
            dma_dst_row_vmem=result,
        )
        kernel._stage_scatter_rows(
            SimpleNamespace(scratch=scratch),
            cfg,
            list(dst.reshape(4, 16)),
            jnp.int32(count),
            jnp.int32(block),
            jnp.int32(block),
            jnp.int32((count + 63) // 64),
        )
        outputs.extend(result.tolist())

    expected = [cfg.output_size] * len(outputs)
    for i in range(count):
        if i + 1 == count or ids[i] != ids[i + 1]:
            expected[i] = ids[i]
    assert outputs == expected


@pytest.mark.tpu_test
def test_empty_tokens_and_nonfinite_unused_rows(v7x):
    # Only the valid prefix of the source buffer is initialized by GMM.
    counts = np.tile([0, 1, 2, 3, 4, 5, 1, 0], 512)
    valid = (np.arange(8)[None, :] < counts[:, None]).ravel()
    indices = np.where(
        valid, np.cumsum(valid) - 1, valid.sum() + np.cumsum(~valid) - 1
    ).astype(np.int32)
    rows = jnp.where(
        jnp.arange(valid.size)[:, None] < int(valid.sum()),
        jnp.bfloat16(1),
        jnp.bfloat16(jnp.nan),
    )
    actual = wrapper.ragged_gather_reduce_v2(
        jnp.broadcast_to(rows, (valid.size, 6144)),
        jnp.asarray(indices),
        jnp.ones((valid.size,), dtype=jnp.bfloat16),
        jnp.asarray(valid),
        reduce_group_size=8,
    )
    np.testing.assert_array_equal(
        np.asarray(actual).astype(np.float32),
        np.broadcast_to(counts[:, None], actual.shape),
    )


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_reduce_scatter_matches_bf16_tree(v7x):
    devices = sorted(
        jax.local_devices(), key=lambda d: (tuple(d.coords), d.core_on_chip)
    )
    if len(devices) < 4:
        pytest.skip("Requires four local ranks")
    mesh = jax.sharding.Mesh(
        np.array(devices[:4]), ("ep",), axis_types=(jax.sharding.AxisType.Auto,)
    )
    spec = PartitionSpec("ep")
    rng = np.random.default_rng(4)
    sharding = NamedSharding(mesh, spec)

    def reduce(values):
        values = jax.lax.optimization_barrier(jnp.broadcast_to(values, (4096, 6144)))
        return paired_reduce_scatter(values, axis_name="ep")

    fn = jax.jit(
        jax.shard_map(reduce, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)
    )
    # Queue all rounds before reading any result. Mark every destination
    # block in every round so a stale remote partial sum cannot pass.
    src = rng.standard_normal((6, 4, 4096, 1), dtype=np.float32).astype(jnp.bfloat16)
    for step, rows in enumerate(src):
        rows[:, ::1024, 0] = 4 * step + np.arange(4)[:, None]
    inputs = [jax.device_put(rows.reshape(-1, 1), sharding) for rows in src]
    values = [fn(x) for x in inputs]
    for rows, y in zip(src, values, strict=True):
        expected = (rows[0] + rows[1]) + (rows[2] + rows[3])
        np.testing.assert_array_equal(y, np.broadcast_to(expected, (4096, 6144)))


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_reduce_scatter_f32_masked_matches_bf16_tree(v7x):
    """Fused mask + FP32->BF16 + paired_reduce_scatter matches masked BF16
    paired_reduce_scatter bit-for-bit, including NaN-poisoned masked rows."""
    devices = sorted(
        jax.local_devices(), key=lambda d: (tuple(d.coords), d.core_on_chip)
    )
    if len(devices) < 4:
        pytest.skip("Requires four local ranks")
    mesh = jax.sharding.Mesh(
        np.array(devices[:4]), ("ep",), axis_types=(jax.sharding.AxisType.Auto,)
    )
    spec = PartitionSpec("ep")
    sharding = NamedSharding(mesh, spec)
    rng = np.random.default_rng(19)

    raw = rng.standard_normal((4, 4097, 6144)).astype(np.float32) * 0.25
    mask_np = rng.uniform(0, 1, (4, 4096)) < 0.7
    # Poison masked-out rows and the extra garbage row with NaN to ensure
    # masking happens before BF16 cast and reduction.
    for r in range(4):
        raw[r, :4096][~mask_np[r]] = np.nan
        raw[r, 4096] = np.nan

    x_sh = jax.device_put(jnp.asarray(raw.reshape(4 * 4097, 6144)), sharding)
    m_sh = jax.device_put(jnp.asarray(mask_np.reshape(4 * 4096)), sharding)

    def ref_fn(xf, mf):
        masked = jnp.where(mf[:4096, None], xf[:4096], jnp.float32(0.0)).astype(
            jnp.bfloat16
        )
        return paired_reduce_scatter(masked, axis_name="ep")

    def fused_fn(xf, mf):
        return paired_reduce_scatter_f32_masked(xf, mf, axis_name="ep")

    j_ref = jax.jit(
        jax.shard_map(
            ref_fn, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )
    )
    j_fus = jax.jit(
        jax.shard_map(
            fused_fn, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )
    )
    np.testing.assert_array_equal(
        np.asarray(j_fus(x_sh, m_sh)), np.asarray(j_ref(x_sh, m_sh))
    )
