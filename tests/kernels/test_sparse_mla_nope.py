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
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.kernels.mla.sparse import causal_dense, native_sc_gather
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel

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
        (4, False, "sc_native_sc_gather_nope_t128_ring4_live"),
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
    # The skip only serves the DMA ring.
    assert ("_skip" in mlir) == (skip and ring_slots > 0)
    assert "MLA-sparsecore-p_nope" in mlir


@pytest.mark.parametrize("chunk", (4, 16))
@pytest.mark.parametrize("batch", (1, 2))
def test_nope_only_decode_chunks_lower_at_each_batch(chunk, batch):
    # Decode chunks attend `batch` rows a grid step; at two rows the kernel
    # also takes the live end (a batch's last row past it is skipped).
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
            small_chunk_batch_size=batch,
        )

    mlir = _export(attend, *_seq_inputs(chunk))
    assert f"MLA-sparsecore-p_nope-bz_{batch}-gcz_{chunk}" in mlir


@pytest.mark.parametrize("chunk,decode", [(16, True), (64, True), (256, False)])
def test_nope_only_decode_chunks_declare_their_cost(chunk, decode):
    # Decode chunks carry a cost estimate (and right-sized VMEM) so XLA can
    # prefetch the next projections' weights across the call; larger ones not.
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
        )

    mlir = _export(attend, *_seq_inputs(chunk))
    assert ("cost_estimate" in mlir) == decode


@pytest.mark.parametrize("heads", (8, 16, 32))  # per device at TP8, TP4, TP2
@pytest.mark.parametrize("tokens,chunk", [(16, 16), (32, 16), (64, 64)])
def test_nope_only_decode_vmem_compiles(heads, tokens, chunk):
    # The VMEM need of decode chunks must hold what Mosaic allocates: compile
    # for tpu7x without a chip, as the warm-up would, with the declaration
    # bare (no capacity floor) so the need rule itself is what compiles.
    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    rep = NamedSharding(Mesh(topo.devices[:1], ("x",)), P())
    shapes = (
        ((tokens, heads, 512), jnp.bfloat16),
        ((PAGES, PAGE_SIZE, 128), jnp.uint32),
        ((tokens, GLM_TOPK), jnp.int32),
        ((4 * PAGES,), jnp.int32),
        ((5,), jnp.int32),
        ((3,), jnp.int32),
    )
    args = [jax.ShapeDtypeStruct(s, d, sharding=rep) for s, d in shapes]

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
        )

    no_floor = mock.patch.object(
        sparse_kernel, "SMALL_CHUNK_VMEM_RESERVE_BYTES", 1 << 40
    )
    with jax.set_mesh(rep.mesh), no_floor:
        hlo = jax.jit(attend).lower(*args).compile().as_text()
    assert "MLA-sparsecore-p_nope" in hlo


@pytest.mark.parametrize("chunk", (256, 2048))
@pytest.mark.parametrize(
    "max_keys,dense", [(0, "MLA-dense-nope"), (8192, "MLA-dense-nope-masked")]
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
    assert ("MLA-dense-nope-masked" in mlir) == bool(max_keys)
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
    assert name in mlir and (name + "_skip" in mlir) == skip
    assert "AllocateBuffer" not in mlir


def test_nope_ring_gather_with_a_wide_ring_lowers():
    # Decode chunks: 4 x 128-row atoms for a few live rows, 3 x 272 from four on.
    out_size = 16 * GLM_TOPK

    def gather(nope, indices, num_live):
        return native_sc_gather.dsa_gather_native_sc_nope_ring(
            nope,
            indices,
            out_size=out_size,
            atom_rows=128,
            num_live_indices=num_live,
            wide=(GLM_TOPK // 8, 3),
            wide_min_indices=4 * GLM_TOPK,
        )

    idx = jax.ShapeDtypeStruct((out_size,), jnp.int32)
    live = jax.ShapeDtypeStruct((), jnp.int32)
    mlir = _export(gather, _nope_cache(), idx, live)
    assert "sc_native_sc_gather_nope_t128_ring4_w272x3_live" in mlir


def test_nope_ring_gather_validation():
    nope = jnp.zeros((PAGES, PAGE_SIZE, 128), jnp.uint32)
    idx = jnp.zeros((256,), jnp.int32)
    gather = native_sc_gather.dsa_gather_native_sc_nope_ring
    with pytest.raises(ValueError, match="atom_rows"):
        gather(nope, idx, out_size=256, atom_rows=24)
    with pytest.raises(ValueError, match="ring_slots"):
        gather(nope, idx, out_size=256, atom_rows=128, ring_slots=1)
    with pytest.raises(ValueError, match="wide ring"):
        gather(nope, idx, out_size=256, atom_rows=128, wide=(64, 3))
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


def _kpool_rows(positions, rng, topk=GLM_TOPK, pools=512, kpool=4):
    """GLM-5.3 indexer rows: `pools` sorted random visible pools, then the tail."""
    out = np.full((len(positions), topk), -1, np.int32)
    for r, p in enumerate(positions):
        visible = (p + 1) // kpool
        chosen = np.sort(rng.choice(visible, min(pools, visible), replace=False))
        row = np.concatenate(
            [(chosen[:, None] * kpool + np.arange(kpool)).reshape(-1)]
            + [np.arange(visible * kpool, p + 1)]
        )
        out[r, : len(row)] = row
    return out


def _plan(segments, chunk=256, max_keys=0, rows=None, edit=None):
    """`plan_dense_rows` on rows of `segments` [(q_len, first position)]."""
    rng = np.random.default_rng(3)
    positions = np.concatenate([np.arange(s, s + n) for n, s in segments])
    topk = _kpool_rows(positions, rng)
    if edit is not None:
        edit(topk)
    rows = rows or len(positions)
    topk = np.pad(topk, ((0, rows - len(positions)), (0, 0)), constant_values=-1)
    cu = np.zeros(33, np.int32)
    cu[1 : len(segments) + 1] = np.cumsum([n for n, _ in segments])
    cu[len(segments) + 1 :] = cu[len(segments)]
    plan = causal_dense.plan_dense_rows(
        jnp.asarray(topk),
        jnp.sum(jnp.asarray(topk) != -1, axis=1),
        jnp.asarray(cu),
        jnp.int32(len(positions)),
        chunk_size=chunk,
        row_align=16,
        max_keys=max_keys,
    )
    return [np.asarray(x) for x in plan]


def _starts(sparse_end, chunk=256):
    """Each chunk's first dense row, relative to the chunk (chunk: none)."""
    return (sparse_end - np.arange(len(sparse_end)) * chunk).tolist()


def test_dense_plan_all_keys_rows():
    # 31 decodes, then a prefill from position 0: rows below position 2051
    # select every key. Chunk 0 is dense from its first 16-row batch past the
    # decodes; chunk 8's all-keys rows are not a suffix, so it stays sparse.
    sparse_end, first, num, bound = _plan([(1, 8623)] * 31 + [(8161, 0)])
    assert _starts(sparse_end) == [32] + [0] * 7 + [256] * 24
    assert (first[31], num[31], bound[31]) == (32, 2048 - 32, 32 - 31 + 1)
    assert num.sum() == 2048 - 32


def test_dense_plan_masked_rows():
    # Below 8192 keys every prefill row qualifies; decode rows (8623) do not.
    sparse_end, first, num, bound = _plan([(1, 8623)] * 31 + [(8161, 0)], max_keys=8192)
    assert _starts(sparse_end) == [32] + [0] * 31
    assert (first[31], num[31]) == (32, 8192 - 32)
    # The bound is one past the row's position: its tail holds the row itself.
    assert bound[31] == 32 - 31 + 1
    # Keys past max_keys keep their rows sparse.
    sparse_end, *_ = _plan([(1, 8623)] * 31 + [(8161, 0)], max_keys=4096)
    assert _starts(sparse_end) == [32] + [0] * 15 + [256] * 16


def test_dense_plan_rows_of_two_sequences_share_a_chunk():
    sparse_end, first, num, bound = _plan([(1, 3000)] * 15 + [(1000, 0), (1033, 1500)])
    # Positions 1500..2050 of the second prefill still select every key.
    assert _starts(sparse_end) == [16, 0, 0, 0, 0, 0, 256, 256]
    assert (first[15], num[15], bound[15]) == (16, 1015 - 16, 16 - 15 + 1)
    assert (first[16], num[16], bound[16]) == (1015, 1536 - 1015, 1501)


def test_dense_plan_keeps_short_sequences_and_odd_rows_sparse():
    # A 100-row prefill is below DENSE_MIN_SEQ_ROWS.
    sparse_end, _, num, _ = _plan([(100, 0)] * 2 + [(56, 0)], chunk=256)
    assert _starts(sparse_end) == [256] and not num.any()

    def drop_one_key(topk):  # row 300 skips key 0: not all keys
        topk[300, :-1] = topk[300, 1:]
        topk[300, -1] = -1

    # Rows up to its batch stay sparse, which splits the sequence's dense rows
    # in two runs: one run per sequence is attended densely, so none is.
    sparse_end, _, num, _ = _plan([(1024, 0)], edit=drop_one_key)
    assert _starts(sparse_end) == [256] * 4 and not num.any()
    sparse_end, _, num, _ = _plan([(1024, 0)], edit=drop_one_key, max_keys=8192)
    assert _starts(sparse_end) == [0] * 4 and num[0] == 1024


def test_dense_plan_needs_consecutive_positions():
    def reverse(topk):  # rows 256..511 hold the keys of positions in reverse
        topk[256:512] = topk[256:512][::-1]

    sparse_end, _, num, _ = _plan([(1024, 0)], edit=reverse)
    assert _starts(sparse_end) == [256] * 4 and not num.any()
