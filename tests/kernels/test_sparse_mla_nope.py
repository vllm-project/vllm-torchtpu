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
"""CPU tests for the GLM-5.3 dsa sparse MLA path.

The SparseCore gather picks an atom count that divides every multiple-of-16
compile bucket at GLM's 2176-wide top-k rows, and the NoPE-only
(``qk_rope_head_dim=0``) gather, cache writer and attention kernel trace and
lower for TPU v7x (2 SparseCores x 16 subcores) on CPU via ``jax.export``.
"""

import contextlib
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src import tpu_info as src_tpu_info
from jax._src.pallas.mosaic import tpu_info
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel
from vllm_torchtpu.kernels.mla.sparse import native_sc_gather

# GLM-5.3 dsa rows: 512 selected pools of 4 tokens plus the 3-token tail,
# padded to a multiple of 128.
GLM_TOPK = 2176
CHUNKS = (16, 32, 48, 64, 80, 96, 128, 256, 512, 2048)
NUM_OWNERS = 2 * 16  # TPU v7x SparseCores x subcores
ROWS_PER_OWNER_ATOM = NUM_OWNERS * native_sc_gather.OCCURRENCES_PER_ATOM
PAGES, PAGE_SIZE = 8, 1024


@contextlib.contextmanager
def _tpu7x():
    info = src_tpu_info.get_tpu_info_for_chip(src_tpu_info.ChipVersion.TPU_7X, 1)
    assert info.sparse_core.num_cores * info.sparse_core.num_subcores == NUM_OWNERS
    with (
        mock.patch.object(src_tpu_info, "get_tpu_info", return_value=info),
        mock.patch.object(src_tpu_info, "is_tpu_device", return_value=True),
        mock.patch.object(tpu_info, "get_tpu_info", return_value=info),
        mock.patch.object(tpu_info, "is_tpu_device", return_value=True),
        mock.patch.object(pltpu, "get_tpu_info", return_value=info),
        pl.pallas_export_experimental(dynamic_shapes=False),
    ):
        yield


def _export(fn, *args):
    with _tpu7x():
        return str(
            jax.export.export(jax.jit(fn), platforms=["tpu"])(*args).mlir_module()
        )


def test_gather_atoms_step_down_to_a_divisor():
    pick = native_sc_gather.gather_atoms_per_batch
    # Requests that divide (or exceed) the total are kept (or clamped).
    assert pick(32, 16) == 16 and pick(16, 16) == 16 and pick(8, 16) == 8
    # Otherwise the largest divisor at most the request.
    assert pick(17, 16) == 1 and pick(34, 16) == 2 and pick(51, 16) == 3
    assert pick(68, 16) == 4 and pick(136, 16) == 8 and pick(272, 16) == 16
    assert pick(20, 16) == 10 and pick(0, 16) == 16 and pick(5, 0) == 0


@pytest.mark.parametrize("chunk", CHUNKS)
def test_glm_topk_divides_every_bucket(chunk):
    out_size = chunk * GLM_TOPK
    assert out_size % ROWS_PER_OWNER_ATOM == 0
    total_atoms = out_size // ROWS_PER_OWNER_ATOM
    for requested in (1, 16):
        atoms = native_sc_gather.gather_atoms_per_batch(total_atoms, requested)
        assert 1 <= atoms <= requested and total_atoms % atoms == 0
        assert out_size % (ROWS_PER_OWNER_ATOM * atoms) == 0


def _nope_cache():
    return jax.ShapeDtypeStruct((PAGES, PAGE_SIZE, 128), jnp.uint32)


@pytest.mark.parametrize("chunk", CHUNKS)
def test_native_sc_gathers_lower_for_every_bucket(chunk):
    """Both the (nope, rope) and the NoPE-only gather accept every bucket."""
    out_size = chunk * GLM_TOPK
    idx = jax.ShapeDtypeStruct((chunk, GLM_TOPK), jnp.int32)
    live = jax.ShapeDtypeStruct((), jnp.int32)

    def nope_only(nope, indices, num_live):
        return native_sc_gather.dsa_gather_native_sc_nope(
            nope,
            indices,
            out_size=out_size,
            atoms_per_batch=16,
            num_live_indices=num_live,
            live_multiple=GLM_TOPK,
        )

    mlir = _export(nope_only, _nope_cache(), idx, live)
    assert "sc_native_sc_gather_nope" in mlir
    assert "AllocateBuffer" not in mlir

    def with_rope(nope, rope, indices):
        return native_sc_gather.dsa_gather_native_sc(
            nope, rope, indices, out_size=out_size, atoms_per_batch=16
        )

    rope = jax.ShapeDtypeStruct((PAGES, PAGE_SIZE // 8, 128), jnp.uint32)
    assert "sc_native_sc_gather_a" in _export(with_rope, _nope_cache(), rope, idx)


def _seq_inputs(chunk):
    num_seqs = 4
    return (
        jax.ShapeDtypeStruct((chunk, 8, 512), jnp.bfloat16),
        _nope_cache(),
        jax.ShapeDtypeStruct((chunk, GLM_TOPK), jnp.int32),
        jax.ShapeDtypeStruct((num_seqs * PAGES,), jnp.int32),
        jax.ShapeDtypeStruct((num_seqs + 1,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
    )


@pytest.mark.parametrize("chunk", CHUNKS)
@pytest.mark.parametrize(
    "ring_slots,skip,gather",
    [
        (4, False, 'sc_native_sc_gather_nope_t128_ring4_live"'),
        (4, True, "sc_native_sc_gather_nope_t128_ring4_live_skip"),
        (0, True, "_pipe"),
    ],
)
def test_nope_only_sparse_attention_lowers_for_every_bucket(
    chunk, ring_slots, skip, gather
):
    def attend(q, nope, topk, pages, cu_q_lens, distribution):
        return sparse_kernel.sparse_ragged_paged_attention(
            q,
            nope,
            None,
            topk,
            pages,
            cu_q_lens,
            distribution,
            sm_scale=0.0625,
            cache_layout=sparse_kernel.SPARSECORE_CACHE_LAYOUT,
            gather_and_attention_chunk_size=chunk,
            sparsecore_gather_ring_slots=ring_slots,
            skip_dead_gather_atoms=skip,
        )

    mlir = _export(attend, *_seq_inputs(chunk))
    assert "sc_native_sc_gather_nope" in mlir and gather in mlir
    assert "MLA-sparsecore-p_nope" in mlir


@pytest.mark.parametrize("chunk", (256, 2048))
@pytest.mark.parametrize(
    "max_keys,dense", [(0, 'MLA-dense-nope"'), (8192, "MLA-dense-nope-masked")]
)
def test_nope_only_sparse_attention_dense_rows_lower(chunk, max_keys, dense):
    def attend(q, nope, topk, pages, cu_q_lens, distribution):
        return sparse_kernel.sparse_ragged_paged_attention(
            q,
            nope,
            None,
            topk,
            pages,
            cu_q_lens,
            distribution,
            sm_scale=0.0625,
            cache_layout=sparse_kernel.SPARSECORE_CACHE_LAYOUT,
            gather_and_attention_chunk_size=256,
            skip_dead_gather_atoms=True,
            causal_dense_rows=True,
            masked_dense_max_keys=max_keys,
        )

    mlir = _export(attend, *_seq_inputs(chunk))
    assert dense in mlir
    assert ("sc_selection_bitmap" in mlir) == bool(max_keys)
    assert "sc_native_sc_gather_nope_t128_ring4_live_skip" in mlir


@pytest.mark.parametrize("out_size,atom_rows", [(16 * GLM_TOPK, 128), (192, 64)])
@pytest.mark.parametrize("skip", [False, True])
def test_nope_ring_gather_lowers(out_size, atom_rows, skip):
    def gather(nope, indices, num_live):
        return native_sc_gather.dsa_gather_native_sc_nope_ring(
            nope,
            indices,
            out_size=out_size,
            atom_rows=atom_rows,
            num_live_indices=num_live,
            skip_dead_atoms=skip,
        )

    idx = jax.ShapeDtypeStruct((out_size,), jnp.int32)
    live = jax.ShapeDtypeStruct((), jnp.int32)
    mlir = _export(gather, _nope_cache(), idx, live)
    name = f"sc_native_sc_gather_nope_t{atom_rows}_ring4_live"
    assert (name + ("_skip" if skip else '"')) in mlir
    assert "AllocateBuffer" not in mlir


def test_nope_ring_gather_validation():
    nope = jnp.zeros((PAGES, PAGE_SIZE, 128), jnp.uint32)
    idx = jnp.zeros((256,), jnp.int32)
    gather = native_sc_gather.dsa_gather_native_sc_nope_ring
    with pytest.raises(ValueError, match="atom_rows"):
        gather(nope, idx, out_size=256, atom_rows=24)
    with pytest.raises(ValueError, match="ring_slots"):
        gather(nope, idx, out_size=256, atom_rows=128, ring_slots=3)
    with pytest.raises(ValueError, match="256 values"):
        gather(nope, idx[:128], out_size=256, atom_rows=128)


def test_nope_only_sparse_attention_capped_and_lse_lower():
    def attend(q, nope, topk, pages, cu_q_lens, distribution):
        return sparse_kernel.sparse_ragged_paged_attention(
            q,
            nope,
            None,
            topk,
            pages,
            cu_q_lens,
            distribution,
            cache_layout=sparse_kernel.SPARSECORE_CACHE_LAYOUT,
            gather_and_attention_chunk_size=64,
            topk_cap=128,
            return_lse=True,
        )

    assert "MLA-sparsecore-p_nope" in _export(attend, *_seq_inputs(64))


def test_nope_only_validation():
    q = jnp.zeros((16, 8, 512), jnp.bfloat16)
    nope = jnp.zeros((PAGES, PAGE_SIZE, 128), jnp.uint32)
    topk = jnp.zeros((16, GLM_TOPK), jnp.int32)
    args = (topk, None, jnp.zeros((2,), jnp.int32), jnp.zeros((3,), jnp.int32))
    with pytest.raises(NotImplementedError, match="sparsecore layout"):
        sparse_kernel.sparse_ragged_paged_attention(
            q, jnp.zeros((PAGES, PAGE_SIZE, 4, 128), jnp.uint8), None, *args
        )
    with pytest.raises(ValueError, match="takes no q_pe"):
        sparse_kernel.sparse_ragged_paged_attention(
            q,
            nope,
            None,
            *args,
            cache_layout=sparse_kernel.SPARSECORE_CACHE_LAYOUT,
            q_pe=jnp.zeros((16, 8, 64), jnp.bfloat16),
        )
    with pytest.raises(ValueError, match="512-wide latent"):
        sparse_kernel.sparse_ragged_paged_attention(
            jnp.zeros((16, 8, 576), jnp.bfloat16),
            nope,
            None,
            *args,
            cache_layout=sparse_kernel.SPARSECORE_CACHE_LAYOUT,
        )


def test_nope_only_cache_update_matches_the_split_writer():
    """The NoPE-only writer stores exactly the latent rows of the split one."""
    num_blocks, block = 4, 64
    spec = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE, KVCacheLayout.SPARSECORE, num_blocks, block, 512, 4
    )
    rope_spec = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE, KVCacheLayout.SPARSECORE, num_blocks, block, 64, 4
    )
    rng = np.random.default_rng(0)
    tokens = 6
    latent = jnp.asarray(rng.standard_normal((tokens, 512)), jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    k_pe = jnp.zeros((tokens, 64), jnp.float8_e4m3fn)
    seq_lens = jnp.asarray([70, 3], jnp.int32)
    block_tables = jnp.asarray([2, 1, 3, 0], jnp.int32)
    query_start_loc = jnp.asarray([0, 4, 6], jnp.int32)
    nope = jnp.zeros(spec.shape, spec.jax_dtype)
    rope = jnp.zeros(rope_spec.shape, rope_spec.jax_dtype)
    got = kv_cache_utils.update_sparse_mla_nope_cache_jax(
        nope, latent, seq_lens, block_tables, query_start_loc, nope_spec=spec
    )
    want, _ = kv_cache_utils.update_sparse_mla_kv_cache_jax(
        nope,
        rope,
        latent,
        k_pe,
        seq_lens,
        block_tables,
        query_start_loc,
        nope_spec=spec,
        rope_spec=rope_spec,
    )
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    assert int(jnp.count_nonzero(got)) > 0
