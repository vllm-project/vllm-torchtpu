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
"""Check final-writer selection for the SparseCore segmented prefix sum."""

import dataclasses
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import (
    config,
    kernel,
    wrapper,
)


def _config(tokens=4096, hidden=6144, topk=8, dtype=jnp.bfloat16):
    return config.Config(
        input_size=tokens * topk,
        source_rows=tokens * topk,
        hidden_size=hidden,
        reduce_group_size=topk,
        in_dtype=dtype,
        core_axis_name="core",
        subcore_axis_name="subcore",
        tpu_info=pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )


def test_final_row_scatter_shape():
    assert _config().use_final_row_scatter
    assert _config().col_chunk_size == 768
    assert _config().num_col_chunks == 4
    assert not _config(tokens=64).use_final_row_scatter
    assert not _config(hidden=4096).use_final_row_scatter
    assert not _config(topk=4).use_final_row_scatter
    assert not _config(dtype=jnp.float32).use_final_row_scatter


@pytest.mark.parametrize("rows", range(32767, 32777))
def test_final_row_scatter_requires_exact_rows(rows):
    cfg = dataclasses.replace(_config(), input_size=rows, source_rows=rows)
    assert cfg.use_final_row_scatter is (rows == 32768)


@pytest.mark.parametrize("input_size,source_rows", [(32768, 32769), (32769, 32768)])
def test_final_row_scatter_rejects_mismatched_rows(input_size, source_rows):
    cfg = dataclasses.replace(_config(), input_size=input_size, source_rows=source_rows)
    assert cfg.use_final_row_scatter is False
    assert cfg.col_chunk_size == 1024


@pytest.mark.parametrize("count", [0, 1, 15, 16, 17, 63, 64, 65, 128, 155])
def test_only_final_valid_lane_writes(monkeypatch, count):
    # Use NumPy arrays for scratch storage, and emulate SC gather on the host.
    monkeypatch.setattr(kernel.pl, "ds", lambda pos, n: slice(int(pos), int(pos) + n))
    monkeypatch.setattr(
        kernel.plsc, "load_gather", lambda ref, indices: ref[indices[0]]
    )
    cfg = _config()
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
def test_empty_tokens_and_nonfinite_unused_rows():
    if jax.default_backend() != "tpu":
        pytest.skip("requires a TPU")
    if pltpu.get_tpu_info().chip_version != pltpu.ChipVersion.TPU_7X:
        pytest.skip("final-row DMA is enabled on TPU7x")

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
