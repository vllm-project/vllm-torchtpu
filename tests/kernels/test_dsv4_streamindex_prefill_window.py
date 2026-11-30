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
"""CPU unit and deviceless TPU7x lowering tests for prefill page windowing."""

import re
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    KVLayout,
    get_kv_cache_shape,
    select_with_prefill_page_window,
    streamindex_topk,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    config as streamidx_config,
)


@pytest.mark.parametrize(
    ("pages", "page_size", "window_pages", "lengths", "distribution", "expected_pages"),
    [
        # Prefill at inclusive boundary (64 * 1024 = 65536) with stale inactive slot.
        (1024, 1024, 64, [65536, 49152, 1048576], [0, 0, 2], 64),
        # Mixed decode + prefill at boundary with stale inactive slot.
        (1024, 1024, 64, [49152, 65536, 1048576], [1, 1, 2], 64),
        (1024, 1024, 64, [49152, 65537, 0], [0, 0, 2], 1024),
        (1024, 1024, 64, [1048576, 49152, 0], [1, 1, 2], 1024),
        (1024, 1024, 64, [49152, 49152, 0], [2, 2, 2], 1024),
        (32, 1024, 64, [16000, 32000, 0], [0, 0, 2], 32),
        # Non-default page_size / window_pages drive the token cutoff.
        (128, 256, 32, [4096, 8192, 0], [0, 0, 2], 32),
        (128, 256, 32, [4096, 8193, 0], [0, 0, 2], 128),
    ],
)
def test_select_with_prefill_page_window(
    pages, page_size, window_pages, lengths, distribution, expected_pages
):
    num_seqs = len(lengths)
    # Distinct physical IDs expose slicing the flattened table across requests.
    table = (
        np.random.default_rng(42).permutation(num_seqs * pages).reshape(num_seqs, pages)
    )

    def probe(page_ids):
        view = page_ids.reshape(num_seqs, -1)
        return jnp.pad(view, ((0, 0), (0, pages - view.shape[1])), constant_values=-1)

    @jax.jit
    def run(page_ids, seq_lens, partitions):
        return select_with_prefill_page_window(
            probe,
            page_ids,
            seq_lens,
            partitions,
            page_size=page_size,
            window_pages=window_pages,
        )

    actual = run(
        jnp.asarray(table.ravel()), jnp.array(lengths), jnp.array(distribution)
    )
    expected = table.copy()
    expected[:, expected_pages:] = -1
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(("page_size", "window_pages"), [(0, 64), (1024, 0), (-1, 64)])
def test_select_with_prefill_page_window_rejects_non_positive_dims(
    page_size, window_pages
):
    with pytest.raises(ValueError, match="must be positive"):
        select_with_prefill_page_window(
            lambda x: x,
            jnp.zeros((8,), dtype=jnp.int32),
            jnp.zeros((2,), dtype=jnp.int32),
            jnp.array([0, 0, 2], dtype=jnp.int32),
            page_size=page_size,
            window_pages=window_pages,
        )


def _export_windowed_streamidx(
    num_tokens: int,
    *,
    chunk_tokens: int | None = None,
    full_slot: int | None = None,
    window_slot: int | None = None,
):
    page_size, window_pages, pages_per_seq, num_seqs, topk = 1024, 64, 128, 4, 2048
    cache_shape = get_kv_cache_shape(
        num_seqs * pages_per_seq, page_size, 128, KVLayout.SEQ_ALONG_LANE
    )
    args = (
        jax.ShapeDtypeStruct((num_tokens, 4, 128), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((num_tokens, 4), jnp.float32),
        jax.ShapeDtypeStruct(cache_shape, jnp.uint8),
        jax.ShapeDtypeStruct((num_seqs,), jnp.int32),
        jax.ShapeDtypeStruct((num_seqs * pages_per_seq,), jnp.int32),
        jax.ShapeDtypeStruct((num_seqs + 1,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
    )

    def _fn(q, weights, cache_kv, seq_lens, page_indices, cu_q_lens, distribution):
        select = partial(
            streamindex_topk,
            q,
            weights,
            cache_kv,
            seq_lens,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            k=topk,
            compression_ratio=1,
            num_kv_pages_per_block=(2, 2, 2),
            num_queries_per_block=(1, 128, 128),
            enable_early_exit=chunk_tokens is None,
            kv_layout=KVLayout.SEQ_ALONG_LANE,
            chunk_tokens=chunk_tokens,
            scheduling_group_slot=full_slot,
        )
        select_window = (
            partial(select, scheduling_group_slot=window_slot)
            if window_slot is not None
            else None
        )
        return select_with_prefill_page_window(
            select,
            page_indices,
            seq_lens,
            distribution,
            page_size=page_size,
            window_pages=window_pages,
            select_window=select_window,
        )

    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        return export.export(jax.jit(_fn), platforms=("tpu",))(*args)


@pytest.mark.parametrize("num_tokens", [256, 1024])
def test_select_with_prefill_page_window_lowers_on_tpu7x(num_tokens):
    """Both narrow (64-page) and full-width branches lower for TPU7x with the
    original [num_tokens, 2048] int32 output shape."""
    exported = _export_windowed_streamidx(num_tokens)
    mlir = exported.mlir_module()
    assert "tpu_custom_call" in mlir
    assert "stablehlo.case" in mlir
    assert len(exported.out_avals) == 1
    assert exported.out_avals[0].shape == (num_tokens, 2048)
    assert exported.out_avals[0].dtype == jnp.int32


def test_prefill_page_window_chunked_branches_use_disjoint_scheduling_groups():
    """With chunked pipelining on, paired scheduling slots keep the narrow and
    full-width lax.cond branches on disjoint _scheduling_group_id sets."""
    full_slot = 7
    window_slot = streamidx_config.MAX_SCHEDULING_GROUP_SLOT - full_slot
    mlir = _export_windowed_streamidx(
        256, chunk_tokens=128, full_slot=full_slot, window_slot=window_slot
    ).mlir_module()
    ids = set(map(int, re.findall(r'_scheduling_group_id\s*=\s*"?(\d+)', mlir)))
    expected_full = streamidx_config.slot_scheduling_group_ids(full_slot, 1)
    expected_window = streamidx_config.slot_scheduling_group_ids(window_slot, 1)
    assert expected_full != expected_window
    assert ids == {expected_full, expected_window}
