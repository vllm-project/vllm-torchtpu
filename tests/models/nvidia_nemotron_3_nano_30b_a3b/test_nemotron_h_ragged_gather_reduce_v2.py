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
"""The directory's ragged_gather_reduce_v2 copy (`kernels/`): config and kernel."""

import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import (
    config as shared_config,
)
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.kernels import (
    ragged_gather_reduce_v2 as rgr_v2,
)


def _config(cls, hidden_size):
    # Partitioning reads the lane counts and SparseCore VMEM (tpu7x): 2
    # SparseCores x 16 subcores, 16 SIMD lanes, 128-lane TensorCore tiles.
    tpu_info = SimpleNamespace(
        num_lanes=128,
        sparse_core=SimpleNamespace(
            num_cores=2, num_subcores=16, num_lanes=16, vmem_capacity_bytes=512 << 10
        ),
    )
    return cls(
        input_size=6 * 8192,
        hidden_size=hidden_size,
        source_rows=6 * 8192,
        reduce_group_size=6,
        in_dtype=jnp.bfloat16,
        core_axis_name="core",
        subcore_axis_name="subcore",
        tpu_info=tpu_info,
    )


@pytest.mark.parametrize("hidden_size", [768, 2048, 4096, 7168])
def test_config_matches_the_shared_config_where_that_is_legal(hidden_size):
    shared = _config(shared_config.Config, hidden_size)
    cfg = _config(rgr_v2.Config, hidden_size)

    assert cfg.num_column_partitions == shared.num_column_partitions
    assert cfg.num_row_partitions == shared.num_row_partitions
    assert cfg.aligned_hidden_size == shared.aligned_hidden_size == hidden_size


def test_config_partitions_an_odd_lane_tile_hidden_size():
    """2688 = 21 x 128: the shared config keeps 32 row partitions for 16 SIMD
    lanes; the copy splits the columns in two and pads them to 2 x 1408,
    gathered as one chunk per partition."""
    with pytest.raises(AssertionError):
        _ = _config(shared_config.Config, 2688).num_row_partitions
    cfg = _config(rgr_v2.Config, 2688)

    assert cfg.num_column_partitions == 2
    assert cfg.num_row_partitions == 16
    assert cfg.aligned_hidden_size == 2816
    assert cfg.col_size == 1408 and cfg.num_col_chunks == 1
    assert cfg.col_loop_unroll == 4 and cfg.skip_garbage_writes
    shared = _config(shared_config.Config, 2048)
    assert shared.col_loop_unroll == 1 and not shared.skip_garbage_writes
    # The pipelined body stages a row partition's whole sort window at once.
    assert cfg.window_size == cfg.row_partition_size == 3072
    assert cfg.row_partition_size_padded == 3072


def _reference_ragged_gather_reduce(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    reduce_group_size: int,
) -> jax.Array:
    """Reference implementation of ragged gather reduce."""
    out = x[indices] * topk_weights[:, None].astype(jnp.float32)
    out = jnp.where(valid_rows_mask[:, None], out, 0)
    out = out.reshape(-1, reduce_group_size, out.shape[-1])
    out = jnp.sum(out, axis=1).astype(jnp.bfloat16)
    return out


@pytest.mark.tpu_test
def test_sc_ragged_gather_reduce_v2_odd_lane_tile_hidden():
    """v2 is correct at a hidden size of an odd number of lane tiles
    (2688 = 21 x 128, Nemotron-3-Nano), which no power-of-two column split
    divides: the columns are padded to the partitioned width."""
    out_size, hidden, rgs = 49152, 2688, 6
    start, end = 6144, 12288
    key = jax.random.key(0)
    x = jax.random.normal(key, (out_size, hidden), jnp.float32)
    x = x.astype(jnp.bfloat16)
    indices = jax.random.permutation(key, out_size)
    topk_weights = jax.random.normal(key, (out_size,), jnp.bfloat16)
    valid_rows_mask = jnp.logical_and(start <= indices, indices < end)
    cfg = rgr_v2.Config(
        input_size=indices.size,
        hidden_size=hidden,
        source_rows=out_size,
        reduce_group_size=rgs,
        in_dtype=x.dtype,
        core_axis_name="core",
        subcore_axis_name="subcore",
        tpu_info=pltpu.get_tpu_info(),
    )
    if get_sparse_core_info(cfg.tpu_info) is None:
        pytest.skip("no SparseCore on this TPU")
    assert not cfg.should_fallback
    assert cfg.num_row_partitions <= cfg.sc_info.num_lanes
    assert cfg.aligned_hidden_size > hidden
    desired = _reference_ragged_gather_reduce(
        x, indices, topk_weights, valid_rows_mask, rgs
    )
    actual = rgr_v2.ragged_gather_reduce_v2(
        x, indices, topk_weights, valid_rows_mask, rgs
    )
    np.testing.assert_allclose(actual, desired, atol=1e-2, rtol=1e-2)


@pytest.mark.tpu_test
def test_sc_ragged_gather_reduce_v2_gathers_a_prepadded_x_as_is():
    """An x already at the partitioned width (the down projection's output
    allocated 2816 wide) runs unpadded; its extra columns, never written by
    the GEMM (NaN here), reach only output columns past the hidden size."""
    out_size, hidden, width, rgs = 49152, 2688, 2816, 6
    key = jax.random.key(1)
    x = jax.random.normal(key, (out_size, hidden), jnp.float32).astype(jnp.bfloat16)
    indices = jax.random.permutation(key, out_size)
    topk_weights = jax.random.normal(key, (out_size,), jnp.bfloat16)
    valid_rows_mask = jnp.logical_and(indices >= 6144, indices < 12288)
    if get_sparse_core_info(pltpu.get_tpu_info()) is None:
        pytest.skip("no SparseCore on this TPU")
    assert rgr_v2.unpadded_input_width(hidden, out_size, x.dtype) == width
    wide = jnp.pad(x, ((0, 0), (0, width - hidden)), constant_values=jnp.nan)

    expected = rgr_v2.ragged_gather_reduce_v2(
        x, indices, topk_weights, valid_rows_mask, rgs
    )
    actual = rgr_v2.ragged_gather_reduce_v2(
        wide, indices, topk_weights, valid_rows_mask, rgs
    )

    assert actual.shape == (out_size // rgs, width)
    np.testing.assert_array_equal(
        np.asarray(actual[:, :hidden], np.float32), np.asarray(expected, np.float32)
    )


@pytest.mark.tpu_test
def test_sc_ragged_gather_reduce_v2_runs_its_rows_in_several_windows(monkeypatch):
    """Two-block (128-row) windows: the reduction carry, the group that goes
    on into the next window and a short last window give the single-window
    result bit for bit, under skewed routing."""
    out_size, hidden, rgs = 49152, 2688, 6
    key = jax.random.key(2)
    x = jax.random.normal(key, (out_size, hidden), jnp.float32).astype(jnp.bfloat16)
    indices = jax.random.permutation(key, out_size)
    topk_weights = jax.random.normal(key, (out_size,), jnp.bfloat16)
    # Most routes of the first token partitions are local, few of the rest.
    route = jnp.arange(out_size)
    valid_rows_mask = jnp.where(
        route < out_size // 4, indices % 4 != 0, indices % 9 == 0
    )
    if get_sparse_core_info(pltpu.get_tpu_info()) is None:
        pytest.skip("no SparseCore on this TPU")
    expected = rgr_v2.ragged_gather_reduce_v2(
        x, indices, topk_weights, valid_rows_mask, rgs
    )

    monkeypatch.setattr(rgr_v2.Config, "max_window", property(lambda self: 2))
    small_windows = jax.jit(
        rgr_v2.ragged_gather_reduce_v2.__wrapped__,
        static_argnames=("reduce_group_size",),
    )
    actual = small_windows(x, indices, topk_weights, valid_rows_mask, rgs)

    np.testing.assert_array_equal(
        np.asarray(actual, np.float32), np.asarray(expected, np.float32)
    )


@pytest.mark.tpu_test
def test_sc_ragged_gather_reduce_v2_pipelined_body_equals_the_shared_body(
    monkeypatch,
):
    """The pipelined body computes the shared body's sums in its order."""
    out_size, hidden, rgs = 49152, 2688, 6
    key = jax.random.key(3)
    x = jax.random.normal(key, (out_size, hidden), jnp.float32).astype(jnp.bfloat16)
    indices = jax.random.permutation(key, out_size)
    topk_weights = jax.random.normal(key, (out_size,), jnp.bfloat16)
    valid_rows_mask = indices % 8 < 3
    if get_sparse_core_info(pltpu.get_tpu_info()) is None:
        pytest.skip("no SparseCore on this TPU")
    pipelined = rgr_v2.ragged_gather_reduce_v2(
        x, indices, topk_weights, valid_rows_mask, rgs
    )

    monkeypatch.setattr(rgr_v2.Config, "pipelined", property(lambda self: False))
    shared_body = jax.jit(
        rgr_v2.ragged_gather_reduce_v2.__wrapped__,
        static_argnames=("reduce_group_size",),
    )
    shared = shared_body(x, indices, topk_weights, valid_rows_mask, rgs)

    np.testing.assert_array_equal(
        np.asarray(pipelined, np.float32), np.asarray(shared, np.float32)
    )


@functools.partial(jax.jit, static_argnums=(4, 5))
def _scaled_reference(x, indices, topk_weights, valid_rows_mask, rgs, hidden):
    """The pass the packed body replaces, compiled as one program as serving
    compiles it: XLA fuses the combine's mask/convert/slice with the scale,
    and the fusion rounds once, after the scale."""
    out = rgr_v2.ragged_gather_reduce_v2(x, indices, topk_weights, valid_rows_mask, rgs)
    return rgr_v2.scale_bf16(out[:, :hidden], 2.5)


def _as_bits(a):
    return np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16))


@pytest.mark.tpu_test
@pytest.mark.parametrize("routing", ["uniform", "skewed", "sparse"])
def test_sc_ragged_gather_reduce_v2_scaled_writes_the_scaled_bf16_output(routing):
    """The packed body writes scale_bf16 of the combine's hidden columns bit
    for bit from the down projection's 2816-wide output (NaN past hidden):
    every word row once, a token's value beside its row partner's, zeros for
    tokens with no valid row (many under sparse routing, whole word rows
    and runs of them included)."""
    out_size, hidden, width, rgs = 49152, 2688, 2816, 6
    if get_sparse_core_info(pltpu.get_tpu_info()) is None:
        pytest.skip("no SparseCore on this TPU")
    key = jax.random.key(4)
    x = jax.random.normal(key, (out_size, hidden), jnp.float32).astype(jnp.bfloat16)
    x = jnp.pad(x, ((0, 0), (0, width - hidden)), constant_values=jnp.nan)
    indices = jax.random.permutation(key, out_size)
    topk_weights = jax.random.uniform(key, (out_size,), jnp.bfloat16, -1.0, 1.0)
    route = jnp.arange(out_size)
    valid_rows_mask = {
        "uniform": indices % 8 == 0,
        "skewed": jnp.where(route < out_size // 3, indices % 3 != 0, indices % 13 == 0),
        "sparse": indices % 40 == 0,
    }[routing]
    # Zero products of either sign: a zero sum keeps the sign the served
    # pass gives it.
    x = x.at[: out_size // 16].multiply(0.0)

    expected = _scaled_reference(x, indices, topk_weights, valid_rows_mask, rgs, hidden)
    actual = rgr_v2.ragged_gather_reduce_v2_scaled(
        x, indices, topk_weights, valid_rows_mask, rgs, scale=2.5, hidden_size=hidden
    )

    assert actual.shape == expected.shape == (out_size // rgs, hidden)
    np.testing.assert_array_equal(_as_bits(actual), _as_bits(expected))


@pytest.mark.tpu_test
def test_sc_ragged_gather_reduce_v2_scaled_in_several_windows(monkeypatch):
    """Two-block windows: a token's row partner and a group that go on into
    the next window give the single-window result bit for bit."""
    out_size, hidden, rgs = 49152, 2688, 6
    if get_sparse_core_info(pltpu.get_tpu_info()) is None:
        pytest.skip("no SparseCore on this TPU")
    key = jax.random.key(5)
    x = jax.random.normal(key, (out_size, hidden), jnp.float32).astype(jnp.bfloat16)
    indices = jax.random.permutation(key, out_size)
    topk_weights = jax.random.normal(key, (out_size,), jnp.bfloat16)
    route = jnp.arange(out_size)
    valid_rows_mask = jnp.where(
        route < out_size // 4, indices % 4 != 0, indices % 9 == 0
    )
    expected = _scaled_reference(x, indices, topk_weights, valid_rows_mask, rgs, hidden)

    monkeypatch.setattr(rgr_v2.Config, "max_window", property(lambda self: 2))
    small_windows = jax.jit(
        rgr_v2.ragged_gather_reduce_v2_scaled.__wrapped__,
        static_argnames=("reduce_group_size", "scale", "hidden_size"),
    )
    actual = small_windows(
        x, indices, topk_weights, valid_rows_mask, rgs, scale=2.5, hidden_size=hidden
    )

    np.testing.assert_array_equal(_as_bits(actual), _as_bits(expected))
