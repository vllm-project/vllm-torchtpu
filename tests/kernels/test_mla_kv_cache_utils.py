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
"""Insert-layout tests for the sparse-MLA KV cache writers.

Pure jnp scatter, no Pallas: these run on CPU. `test_mla_kv_cache_scatter.py`
checks the SparseCore Pallas writer against the same layout contract.
"""

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import parameterized

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    OOB_PAGE,
    SKIP_ROW,
    WORD_BYTES,
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
    _row_positions,
    as_token_bytes,
    get_dst_rows,
    get_page_and_slot,
    pack_tokens,
    token_seq_ids,
    update_sparse_mla_kv_cache_dcp_jax,
    update_sparse_mla_kv_cache_jax,
)
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla_kernel
from vllm_torchtpu.kernels.mla.sparse import native_sc_cache_layout, native_sc_gather

LKV_DIM = 512
ROPE_DIM = 64
PAGE_SIZE = 32
PAGES_PER_SEQ = 4
TOTAL_PAGES = 16

# Layouts pinned explicitly rather than read from the environment: these
# tests check the exact geometry dsa_gather is written against.
KV_PACKING = sparse_mla_kernel.get_dtype_packing(jnp.float8_e4m3fn)
NOPE_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.NOPE,
    KVCacheLayout.TENSORCORE,
    TOTAL_PAGES,
    PAGE_SIZE,
    LKV_DIM,
    KV_PACKING,
)
ROPE_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.ROPE,
    KVCacheLayout.TENSORCORE,
    TOTAL_PAGES,
    PAGE_SIZE,
    ROPE_DIM,
    KV_PACKING,
)


def _empty(spec: SparseMLAKVCacheSpec) -> jax.Array:
    return jnp.zeros(spec.shape, spec.jax_dtype)


def unpack4(words_u32: np.ndarray) -> np.ndarray:
    """Unpack uint32 words `[..., n]` into four uint8 bands `[..., 4, n]`."""
    w = np.asarray(words_u32).astype(np.uint32)
    bands = [((w >> (8 * b)) & 0xFF).astype(np.uint8) for b in range(4)]
    return np.stack(bands, axis=-2)


def token_bytes(cache: jax.Array, spec: SparseMLAKVCacheSpec) -> np.ndarray:
    """Decode any layout to `[num_pages, page_size, token_bytes]` uint8.

    Decoding is written from the layout contract, not from the writer: a
    sparsecore word `j` holds byte `b` of band `b`, so `unpack4`'s band axis
    lands directly in front of the word axis and flattens back to token-major
    with no transpose. A writer that packed in any other order fails the
    comparisons below.
    """
    rows = np.asarray(cache).reshape(spec.num_pages, spec.page_size, -1)
    if spec.layout is KVCacheLayout.SPARSECORE:
        # nope [P, S, 128] u32 and rope [P, S // tokens_per_row, 128] u32.
        rows = unpack4(rows)
    # TENSORCORE nope [P, S, 4, 128] and rope [P, S // 4, 4, 128] are already
    # byte images -- the reshape above is the whole decode.
    return rows.reshape(spec.num_pages, spec.page_size, spec.token_bytes)


def _quantize_fp8(x: np.ndarray, k_scale: float) -> jax.Array:
    return jnp.asarray(x / k_scale).astype(jnp.float8_e4m3fn)


class UpdateSparseMLAKvCacheTest(parameterized.TestCase):
    """Insert-layout unit test; pure jnp scatter, runs on CPU too."""

    @parameterized.named_parameters(
        dict(
            testcase_name="nope_sc_rope_tc",
            nope_layout=KVCacheLayout.SPARSECORE,
            rope_layout=KVCacheLayout.TENSORCORE,
        ),
        dict(
            testcase_name="nope_sc_rope_sc",
            nope_layout=KVCacheLayout.SPARSECORE,
            rope_layout=KVCacheLayout.SPARSECORE,
        ),
        dict(
            testcase_name="nope_tc_rope_sc",
            nope_layout=KVCacheLayout.TENSORCORE,
            rope_layout=KVCacheLayout.SPARSECORE,
        ),
        dict(
            testcase_name="nope_tc_rope_tc",
            nope_layout=KVCacheLayout.TENSORCORE,
            rope_layout=KVCacheLayout.TENSORCORE,
        ),
    )
    def test_rows_land_at_page_slot(self, nope_layout, rope_layout):
        """Every layout combination puts a token's bytes at the same
        (page, slot); only the address arithmetic differs."""
        nope_spec = SparseMLAKVCacheSpec.create(
            KVCacheType.NOPE, nope_layout, TOTAL_PAGES, PAGE_SIZE, LKV_DIM, KV_PACKING
        )
        rope_spec = SparseMLAKVCacheSpec.create(
            KVCacheType.ROPE, rope_layout, TOTAL_PAGES, PAGE_SIZE, ROPE_DIM, KV_PACKING
        )
        rng = np.random.default_rng(7)
        q_lens, seq_lens = [5, 3], [37, 3]  # seq 0 appends across a page edge
        total = sum(q_lens)
        kv_c = _quantize_fp8(
            rng.standard_normal((total, LKV_DIM)).astype(np.float32), 1.0
        )
        k_pe = _quantize_fp8(
            rng.standard_normal((total, ROPE_DIM)).astype(np.float32), 1.0
        )
        block_tables = np.full((2, PAGES_PER_SEQ), 7, np.int32)
        block_tables[0, :2] = [5, 2]
        block_tables[1, 0] = 9

        nope_cache, rope_cache = update_sparse_mla_kv_cache_jax(
            _empty(nope_spec),
            _empty(rope_spec),
            kv_c,
            k_pe,
            jnp.asarray(seq_lens, jnp.int32),
            jnp.asarray(block_tables.reshape(-1)),
            jnp.asarray([0, 5, 8], jnp.int32),
            nope_spec=nope_spec,
            rope_spec=rope_spec,
        )

        # Every layout is token-major once decoded to [page, slot, bytes].
        nope_rows = token_bytes(nope_cache, nope_spec)
        rope_rows = token_bytes(rope_cache, rope_spec)
        exp_nope = np.asarray(jax.lax.bitcast_convert_type(kv_c, jnp.uint8))
        exp_rope = np.asarray(jax.lax.bitcast_convert_type(k_pe, jnp.uint8))
        # seq 0: positions 32..36 -> page 2 slots 0..4; seq 1: page 9 slots 0..2.
        placements = [(2, i, i) for i in range(5)]
        placements += [(9, i, 5 + i) for i in range(3)]
        touched = np.zeros((TOTAL_PAGES, PAGE_SIZE), bool)
        for page, slot, token in placements:
            np.testing.assert_array_equal(nope_rows[page, slot], exp_nope[token])
            np.testing.assert_array_equal(
                rope_rows[page, slot, :ROPE_DIM], exp_rope[token]
            )
            # Pad tail is never written (zero fill).
            self.assertEqual(int(np.count_nonzero(rope_rows[page, slot, ROPE_DIM:])), 0)
            touched[page, slot] = True
        self.assertEqual(int(np.count_nonzero(nope_rows[~touched])), 0)
        self.assertEqual(int(np.count_nonzero(rope_rows[~touched])), 0)

    def test_padded_batch_is_dropped(self):
        """Padded tokens (valid=False) must be dropped, never written."""
        rng = np.random.default_rng(42)
        total_tokens, valid_tokens = 16, 6
        kv_c = _quantize_fp8(
            rng.standard_normal((total_tokens, LKV_DIM)).astype(np.float32), 1.0
        )
        k_pe = _quantize_fp8(
            rng.standard_normal((total_tokens, ROPE_DIM)).astype(np.float32), 1.0
        )
        block_tables = np.full((2, PAGES_PER_SEQ), 7, np.int32)
        block_tables[0, 0] = 1
        block_tables[1, 0] = 2

        nope_cache, rope_cache = update_sparse_mla_kv_cache_jax(
            _empty(NOPE_SPEC),
            _empty(ROPE_SPEC),
            kv_c,
            k_pe,
            jnp.asarray([4, 2], jnp.int32),
            jnp.asarray(block_tables.reshape(-1)),
            jnp.asarray([0, 4, valid_tokens], jnp.int32),
            nope_spec=NOPE_SPEC,
            rope_spec=ROPE_SPEC,
        )

        nope_rows = token_bytes(nope_cache, NOPE_SPEC).reshape(-1, LKV_DIM)
        rope_rows = token_bytes(rope_cache, ROPE_SPEC).reshape(
            -1, ROPE_SPEC.token_bytes
        )
        # Exactly the valid tokens landed, nothing else.
        self.assertEqual(int(nope_rows.any(axis=1).sum()), valid_tokens)
        self.assertEqual(int(rope_rows.any(axis=1).sum()), valid_tokens)

    @parameterized.named_parameters(
        dict(testcase_name="nope", cache_type=KVCacheType.NOPE, head_dim=LKV_DIM),
        dict(testcase_name="rope", cache_type=KVCacheType.ROPE, head_dim=ROPE_DIM),
    )
    def test_sparsecore_words_are_little_endian_pack4(self, cache_type, head_dim):
        """Each sparsecore word is pack4 of the token's four byte bands."""
        specs = {
            layout: SparseMLAKVCacheSpec.create(
                cache_type, layout, TOTAL_PAGES, PAGE_SIZE, head_dim, KV_PACKING
            )
            for layout in KVCacheLayout
        }
        is_nope = cache_type is KVCacheType.NOPE
        rng = np.random.default_rng(11)
        num_tokens = 6
        kv_c = _quantize_fp8(
            rng.standard_normal((num_tokens, LKV_DIM)).astype(np.float32), 1.0
        )
        k_pe = _quantize_fp8(
            rng.standard_normal((num_tokens, ROPE_DIM)).astype(np.float32), 1.0
        )
        values = kv_c if is_nope else k_pe
        block_tables = np.full((1, PAGES_PER_SEQ), 3, np.int32)

        caches = {}
        for layout, spec in specs.items():
            nope_spec = spec if is_nope else NOPE_SPEC
            rope_spec = ROPE_SPEC if is_nope else spec
            nope, rope = update_sparse_mla_kv_cache_jax(
                _empty(nope_spec),
                _empty(rope_spec),
                kv_c,
                k_pe,
                jnp.asarray([num_tokens], jnp.int32),
                jnp.asarray(block_tables.reshape(-1)),
                jnp.asarray([0, num_tokens], jnp.int32),
                nope_spec=nope_spec,
                rope_spec=rope_spec,
            )
            caches[layout] = nope if is_nope else rope

        # Reference: pack the four bands of each written token by hand.
        sc_spec = specs[KVCacheLayout.SPARSECORE]
        sc_words = np.asarray(caches[KVCacheLayout.SPARSECORE]).reshape(
            TOTAL_PAGES, PAGE_SIZE, -1
        )
        raw = np.asarray(jax.lax.bitcast_convert_type(values, jnp.uint8))
        padded = np.zeros((num_tokens, sc_spec.token_bytes), np.uint8)
        padded[:, : raw.shape[1]] = raw
        bands = padded.reshape(num_tokens, WORD_BYTES, -1).astype(np.uint32)
        expected = (
            bands[:, 0] | (bands[:, 1] << 8) | (bands[:, 2] << 16) | (bands[:, 3] << 24)
        )
        for token in range(num_tokens):
            np.testing.assert_array_equal(sc_words[3, token], expected[token])

        # ...and the two layouts hold the same logical bytes, differing only in
        # how the 32-bit packing is expressed (and TC's 128B zero-padded tail).
        sc_bytes = token_bytes(
            caches[KVCacheLayout.SPARSECORE], specs[KVCacheLayout.SPARSECORE]
        )
        tc_bytes = token_bytes(
            caches[KVCacheLayout.TENSORCORE], specs[KVCacheLayout.TENSORCORE]
        )
        np.testing.assert_array_equal(sc_bytes, tc_bytes[..., : sc_bytes.shape[-1]])
        self.assertEqual(int(np.count_nonzero(tc_bytes[..., sc_bytes.shape[-1] :])), 0)


class PackingTest(parameterized.TestCase):
    """The byte-packing helpers both writers share."""

    def test_pack_tokens_round_trips_through_unpack4(self):
        raw = jnp.arange(16, dtype=jnp.uint8).reshape(1, 16)
        packed = pack_tokens(raw, token_bytes=16)
        self.assertEqual(packed.shape, (1, 4))
        # word j == bytes {j, 4 + j, 8 + j, 12 + j}, little-endian.
        np.testing.assert_array_equal(
            np.asarray(packed),
            np.array([[0x0C080400, 0x0D090501, 0x0E0A0602, 0x0F0B0703]], np.uint32),
        )
        np.testing.assert_array_equal(
            unpack4(np.asarray(packed)).reshape(1, 16), np.asarray(raw)
        )

    def test_as_token_bytes_zero_pads_the_tail(self):
        raw = jnp.full((3, 64), 0xAB, jnp.uint8)
        out = np.asarray(
            as_token_bytes(
                jax.lax.bitcast_convert_type(raw, jnp.float8_e4m3fn), token_bytes=128
            )
        )
        self.assertEqual(out.shape, (3, 128))
        np.testing.assert_array_equal(out[:, :64], np.asarray(raw))
        self.assertEqual(int(np.count_nonzero(out[:, 64:])), 0)

    @parameterized.named_parameters(
        dict(testcase_name="nope", cache_type=KVCacheType.NOPE, head_dim=LKV_DIM),
        dict(testcase_name="rope", cache_type=KVCacheType.ROPE, head_dim=ROPE_DIM),
    )
    def test_spec_shape_is_a_retiling_of_token_bytes(self, cache_type, head_dim):
        """Every layout reserves exactly `token_bytes` per token slot."""
        for layout in KVCacheLayout:
            spec = SparseMLAKVCacheSpec.create(
                cache_type, layout, TOTAL_PAGES, PAGE_SIZE, head_dim, KV_PACKING
            )
            cache = _empty(spec)
            self.assertEqual(
                cache.nbytes,
                spec.num_pages * spec.page_size * spec.token_bytes,
                msg=f"{cache_type} {layout} {spec.shape} {spec.jax_dtype}",
            )

    def test_get_dst_rows_flattens_page_and_slot(self):
        """`dst_rows` is `page * page_size + slot`, and SKIP_ROW past the end."""
        block_tables = np.full((2, PAGES_PER_SEQ), 7, np.int32)
        block_tables[0, 1] = 5
        block_tables[1, 0] = 9
        # seq 0: len 37, 5 new tokens -> positions 32..36 on page 5 (idx 1).
        # seq 1: len 3, 3 new tokens -> positions 0..2 on page 9.
        dst_rows = np.asarray(
            get_dst_rows(
                num_tokens=10,
                seq_lens=jnp.asarray([37, 3], jnp.int32),
                block_tables=jnp.asarray(block_tables.reshape(-1)),
                query_start_loc=jnp.asarray([0, 5, 8], jnp.int32),
                page_size=PAGE_SIZE,
            )
        )
        expected = [5 * PAGE_SIZE + i for i in range(5)]
        expected += [9 * PAGE_SIZE + i for i in range(3)]
        expected += [SKIP_ROW, SKIP_ROW]  # tokens 8, 9 are batch padding
        np.testing.assert_array_equal(dst_rows, np.array(expected, np.int32))


def _interleave_placement(
    pos: np.ndarray, dcp_size: int, interleave_size: int, page_size: int
) -> tuple[np.ndarray, ...]:
    """Where the documented interleave says global position `pos` lives.

    Written from the contract in the docstring rather than from the writer, so
    the two are independent: rank `r` owns the `interleave_size`-wide chunk at
    offset `r * interleave_size` in every `dcp_size * interleave_size` cycle,
    and the positions a rank owns keep their global order inside its shard.
    Splitting that rank-local index by `page_size` is what has to come out
    equal to the (virtual page, slot) the writer computes.

    Returns `(owner, virtual_page, slot)`.
    """
    owner = (pos // interleave_size) % dcp_size
    rank_local = (
        pos // (dcp_size * interleave_size)
    ) * interleave_size + pos % interleave_size
    return owner, rank_local // page_size, rank_local % page_size


class UpdateSparseMLAKvCacheDcpTest(parameterized.TestCase):
    """Ownership masking for the DCP position-sharded writer.

    No `shard_map` and no second device: `dcp_rank` is a plain argument, so a
    DCP group is simulated by calling the writer once per rank in one process,
    each call against its own freshly-zeroed shard pair and the *same*
    replicated rows. That is exactly what each shard sees under `shard_map`,
    and it is only possible because the writer reaches for no group state.
    """

    # Pages are per rank here; the global cache is `dcp_size` times this.
    PAGES_PER_SEQ = 4

    def _inputs(
        self, dcp_size, interleave_size, seed=3, pad=6, out_of_range_ordinal=True
    ):
        """Two sequences whose positions cover every rank several times.

        Sequence 0 is a chunked-prefill continuation -- it starts partway into
        a cycle rather than at zero -- which is where a writer that derives
        `pos` from the token index instead of `seq_lens` goes wrong.
        """
        vps = PAGE_SIZE * dcp_size  # positions per virtual page
        cycle = dcp_size * interleave_size
        seq_lens = np.asarray([3 * vps + 11, cycle + 3], np.int32)
        q_lens = np.asarray([2 * cycle + 5, cycle + 3], np.int32)
        query_start_loc = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
        num_valid = int(query_start_loc[-1])

        pos = np.concatenate(
            [
                np.arange(seq_lens[i] - q_lens[i], seq_lens[i], dtype=np.int64)
                for i in range(len(q_lens))
            ]
        )
        seq_of = np.repeat(np.arange(len(q_lens)), q_lens)

        # Virtual page ordinals. Distinct mod TOTAL_PAGES so no two virtual
        # pages alias, and one deliberately >= TOTAL_PAGES to pin that the
        # writer resolves it into the local shard the way the readers do.
        block_tables = np.zeros((2, self.PAGES_PER_SEQ), np.int32)
        block_tables[0] = [5, 2, 7, 1]
        block_tables[1] = [9 + TOTAL_PAGES * out_of_range_ordinal, 3, 0, 4]

        rng = np.random.default_rng(seed)
        total = num_valid + pad
        kv_c = _quantize_fp8(
            rng.standard_normal((total, LKV_DIM)).astype(np.float32), 1.0
        )
        k_pe = _quantize_fp8(
            rng.standard_normal((total, ROPE_DIM)).astype(np.float32), 1.0
        )
        return dict(
            kv_c=kv_c,
            k_pe=k_pe,
            seq_lens=jnp.asarray(seq_lens),
            block_tables=jnp.asarray(block_tables.reshape(-1)),
            query_start_loc=jnp.asarray(query_start_loc),
            pos=pos,
            seq_of=seq_of,
            num_valid=num_valid,
            block_tables_2d=block_tables,
        )

    def _run_group(
        self, inputs, dcp_size, interleave_size, nope_spec, rope_spec, num_seqs=None
    ):
        """Every rank's shards after the whole group has written."""
        return [
            update_sparse_mla_kv_cache_dcp_jax(
                _empty(nope_spec),
                _empty(rope_spec),
                inputs["kv_c"],
                inputs["k_pe"],
                inputs["seq_lens"],
                inputs["block_tables"],
                inputs["query_start_loc"],
                jnp.int32(rank),
                nope_spec=nope_spec,
                rope_spec=rope_spec,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                num_seqs=num_seqs,
            )
            for rank in range(dcp_size)
        ]

    @parameterized.named_parameters(
        dict(testcase_name="d2_i4_tc", dcp_size=2, interleave_size=4),
        dict(testcase_name="d2_i32_tc", dcp_size=2, interleave_size=32),
        dict(testcase_name="d4_i4_tc", dcp_size=4, interleave_size=4),
        dict(testcase_name="d4_i8_tc", dcp_size=4, interleave_size=8),
        dict(
            testcase_name="d4_i8_sc",
            dcp_size=4,
            interleave_size=8,
            layout=KVCacheLayout.SPARSECORE,
        ),
        dict(
            testcase_name="d8_i16_sc",
            dcp_size=8,
            interleave_size=16,
            layout=KVCacheLayout.SPARSECORE,
        ),
        dict(
            testcase_name="d8_i4_sc",
            dcp_size=8,
            interleave_size=4,
            layout=KVCacheLayout.SPARSECORE,
        ),
        dict(
            testcase_name="d4_i8_sc_128b_rope",
            dcp_size=4,
            interleave_size=8,
            layout=KVCacheLayout.SPARSECORE,
            rope_dim=128,
        ),
    )
    def test_rows_land_where_the_interleave_says(
        self,
        dcp_size,
        interleave_size,
        layout=KVCacheLayout.TENSORCORE,
        rope_dim=ROPE_DIM,
    ):
        """Each row reaches exactly one rank, at the reference (page, slot).

        The count check is the other half: matching every token proves nothing
        was dropped or misplaced, and the total proves nothing was written
        twice -- together that is ownership being a partition, which is what
        the indexer's owner-filtered return leg assumes.
        """
        nope_spec = SparseMLAKVCacheSpec.create(
            KVCacheType.NOPE, layout, TOTAL_PAGES, PAGE_SIZE, LKV_DIM, KV_PACKING
        )
        rope_spec = SparseMLAKVCacheSpec.create(
            KVCacheType.ROPE,
            layout,
            TOTAL_PAGES,
            PAGE_SIZE,
            rope_dim,
            KV_PACKING,
        )
        inputs = self._inputs(dcp_size, interleave_size)
        shards = self._run_group(
            inputs, dcp_size, interleave_size, nope_spec, rope_spec
        )

        nope_rows = [token_bytes(n, nope_spec) for n, _ in shards]
        rope_rows = [token_bytes(r, rope_spec) for _, r in shards]
        exp_nope = np.asarray(jax.lax.bitcast_convert_type(inputs["kv_c"], jnp.uint8))
        exp_rope = np.asarray(jax.lax.bitcast_convert_type(inputs["k_pe"], jnp.uint8))

        owner, virtual_page, slot = _interleave_placement(
            inputs["pos"], dcp_size, interleave_size, PAGE_SIZE
        )
        seen_ranks = set()
        for token in range(inputs["num_valid"]):
            r = int(owner[token])
            page = int(
                inputs["block_tables_2d"][inputs["seq_of"][token], virtual_page[token]]
                % TOTAL_PAGES
            )
            s = int(slot[token])
            np.testing.assert_array_equal(nope_rows[r][page, s], exp_nope[token])
            np.testing.assert_array_equal(
                rope_rows[r][page, s, :ROPE_DIM], exp_rope[token]
            )
            seen_ranks.add(r)
        self.assertEqual(
            seen_ranks, set(range(dcp_size)), "the sample must exercise every rank"
        )

        written = sum(
            int(rows.reshape(-1, rows.shape[-1]).any(axis=1).sum())
            for rows in nope_rows
        )
        self.assertEqual(written, inputs["num_valid"])

    def test_stale_trailing_query_start_loc_ignored_with_num_seqs(self):
        """Trailing slots >= num_seqs must not corrupt active DCP writes."""
        dcp_size, interleave_size = 4, 8
        nope_spec = SparseMLAKVCacheSpec.create(
            KVCacheType.NOPE,
            KVCacheLayout.SPARSECORE,
            TOTAL_PAGES,
            PAGE_SIZE,
            LKV_DIM,
            KV_PACKING,
        )
        rope_spec = SparseMLAKVCacheSpec.create(
            KVCacheType.ROPE,
            KVCacheLayout.SPARSECORE,
            TOTAL_PAGES,
            PAGE_SIZE,
            ROPE_DIM,
            KV_PACKING,
        )
        base = self._inputs(dcp_size, interleave_size)
        # Pad from 2 active sequences to 5 slots. Slot 2 (seq_idx == num_seqs)
        # holds a non-empty increasing interval [q_end, q_end + 2) covering
        # padded tokens, and slot 4 holds a stale overlapping interval [0, q0).
        q0 = int(base["query_start_loc"][1])
        q_end = int(base["query_start_loc"][2])
        seq_lens = jnp.concatenate(
            [base["seq_lens"], jnp.asarray([17, 13, 19], jnp.int32)]
        )
        stale_bt = np.zeros((3, self.PAGES_PER_SEQ), np.int32)
        stale_bt[0] = [10, 11, 12, 13]
        stale_bt[1] = [14, 15, 6, 8]
        stale_bt[2] = [16, 17, 18, 19]
        block_tables = jnp.asarray(
            np.concatenate([base["block_tables_2d"], stale_bt], axis=0).reshape(-1)
        )
        stale_inputs = dict(
            base,
            seq_lens=seq_lens,
            block_tables=block_tables,
            query_start_loc=jnp.asarray([0, q0, q_end, q_end + 2, 0, q0], jnp.int32),
        )
        ref_inputs = dict(
            base,
            seq_lens=seq_lens,
            block_tables=block_tables,
            query_start_loc=jnp.asarray([0, q0, q_end, q_end, q_end, q_end], jnp.int32),
        )
        got = self._run_group(
            stale_inputs,
            dcp_size,
            interleave_size,
            nope_spec,
            rope_spec,
            num_seqs=jnp.int32(2),
        )
        ref = self._run_group(
            ref_inputs, dcp_size, interleave_size, nope_spec, rope_spec
        )
        for (got_n, got_r), (ref_n, ref_r) in zip(got, ref, strict=True):
            np.testing.assert_array_equal(np.asarray(got_n), np.asarray(ref_n))
            np.testing.assert_array_equal(np.asarray(got_r), np.asarray(ref_r))

    @parameterized.named_parameters(
        dict(testcase_name="i4", interleave_size=4),
        dict(testcase_name="i32", interleave_size=32),
    )
    def test_a_group_of_one_is_the_plain_writer(self, interleave_size):
        """At `dcp_size=1` the mask is vacuous, so the twins must agree.

        Bit-for-bit, for any legal interleave -- the sharded path collapses to
        the same (page, slot) arithmetic rather than to something that merely
        holds the same tokens. Both goldens here; the SparseCore writers are
        checked against them in `test_mla_kv_cache_scatter.py`.

        Every ordinal is kept in range, because that is the one place the two
        genuinely differ: `block_tables` holds *virtual* ordinals here, so an
        ordinal past the end of the shard is wrapped into a live page rather
        than dropped as out of bounds the way the unsharded writer drops it.
        """
        inputs = self._inputs(1, interleave_size, out_of_range_ordinal=False)
        args = (
            _empty(NOPE_SPEC),
            _empty(ROPE_SPEC),
            inputs["kv_c"],
            inputs["k_pe"],
            inputs["seq_lens"],
            inputs["block_tables"],
            inputs["query_start_loc"],
        )
        plain = update_sparse_mla_kv_cache_jax(
            *args, nope_spec=NOPE_SPEC, rope_spec=ROPE_SPEC
        )
        sharded = update_sparse_mla_kv_cache_dcp_jax(
            *args,
            jnp.int32(0),
            nope_spec=NOPE_SPEC,
            rope_spec=ROPE_SPEC,
            dcp_size=1,
            interleave_size=interleave_size,
        )
        for got, want in zip(sharded, plain):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

    def test_padded_rows_are_dropped_on_every_rank(self):
        """A padded row belongs to no position, so no rank may claim it.

        `owner` is computed from `pos`, which is garbage for a padded row, so
        without the validity term some rank would find itself the owner.
        """
        dcp_size, interleave_size = 4, 8
        inputs = self._inputs(dcp_size, interleave_size, pad=11)
        shards = self._run_group(
            inputs, dcp_size, interleave_size, NOPE_SPEC, ROPE_SPEC
        )
        written = sum(
            int(token_bytes(n, NOPE_SPEC).reshape(-1, LKV_DIM).any(axis=1).sum())
            for n, _ in shards
        )
        self.assertEqual(written, inputs["num_valid"])

    @parameterized.named_parameters(
        dict(testcase_name="d2_i4", dcp_size=2, interleave_size=4, num_tokens=512),
        dict(testcase_name="d4_i32", dcp_size=4, interleave_size=32, num_tokens=1024),
        dict(testcase_name="d8_i8", dcp_size=8, interleave_size=8, num_tokens=768),
        # Not a multiple of the search block: takes the flat search.
        dict(testcase_name="d16_i4", dcp_size=16, interleave_size=4, num_tokens=300),
    )
    def test_compaction_keeps_each_ranks_rows_in_order(
        self, dcp_size, interleave_size, num_tokens
    ):
        """The compacted step is the rows a rank owns, in order, then skips.

        Every sequence starts halfway into a chunk of rank 0, so a rank's
        rows open with a partial chunk, which the bound has to allow for.
        """
        num_seqs = 3
        cycle = dcp_size * interleave_size
        q_lens = np.asarray([cycle + interleave_size, 5, num_tokens // 2], np.int32)
        seq_lens = interleave_size // 2 + q_lens
        query_start_loc = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
        self.assertLess(int(query_start_loc[-1]), num_tokens)  # a padded tail
        pages_per_seq = int(seq_lens.max()) // (PAGE_SIZE * dcp_size) + 1
        spec = SparseMLAKVCacheSpec.create(
            KVCacheType.NOPE,
            KVCacheLayout.SPARSECORE,
            num_seqs * pages_per_seq,
            PAGE_SIZE,
            LKV_DIM,
            KV_PACKING,
        )
        kv_c = jnp.arange(num_tokens * 3, dtype=jnp.int32).reshape(num_tokens, 3)
        k_pe = -jnp.arange(num_tokens * 2, dtype=jnp.int32).reshape(num_tokens, 2)
        layout = dict(
            num_seqs=num_seqs, dcp_size=dcp_size, interleave_size=interleave_size
        )
        cap = kv_cache_utils._dcp_owned_rows_bound(num_tokens, **layout)
        self.assertLess(cap, num_tokens)
        total_owned = 0
        for rank in range(dcp_size):
            page, slot = kv_cache_utils._get_dcp_page_and_slot(
                num_tokens,
                jnp.asarray(seq_lens),
                jnp.arange(num_seqs * pages_per_seq, dtype=jnp.int32),
                jnp.asarray(query_start_loc),
                jnp.int32(rank),
                nope_spec=spec,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
            )
            owned = np.asarray(page) < kv_cache_utils.OOB_PAGE
            num_owned = int(owned.sum())
            self.assertLessEqual(num_owned, cap)
            total_owned += num_owned
            got_kv, got_pe, got_page, got_slot = (
                np.asarray(a)
                for a in kv_cache_utils._compact_dcp_rows(
                    kv_c, k_pe, page, slot, **layout
                )
            )
            self.assertEqual(got_kv.shape[0], cap)
            np.testing.assert_array_equal(got_kv[:num_owned], np.asarray(kv_c)[owned])
            np.testing.assert_array_equal(got_pe[:num_owned], np.asarray(k_pe)[owned])
            np.testing.assert_array_equal(got_page[:num_owned], np.asarray(page)[owned])
            np.testing.assert_array_equal(got_slot[:num_owned], np.asarray(slot)[owned])
            np.testing.assert_array_equal(got_page[num_owned:], kv_cache_utils.OOB_PAGE)
        self.assertEqual(total_owned, int(query_start_loc[-1]))

    def test_compaction_leaves_a_step_its_bound_does_not_shorten(self):
        """Many sequence slots on a small step: the bound exceeds the rows."""
        rows = jnp.zeros((64, 4), jnp.int32)
        page = jnp.zeros((64,), jnp.int32)
        got = kv_cache_utils._compact_dcp_rows(
            rows, rows, page, page, num_seqs=8, dcp_size=4, interleave_size=8
        )
        for g, w in zip(got, (rows, rows, page, page)):
            self.assertIs(g, w)

    def test_an_interleave_that_splits_a_rope_tile_is_rejected(self):
        """A rope tile is `WORD_BYTES` tokens; it cannot span two ranks."""
        inputs = self._inputs(2, 4)
        with self.assertRaisesRegex(ValueError, "WORD_BYTES"):
            self._run_group(inputs, 2, WORD_BYTES + 2, NOPE_SPEC, ROPE_SPEC)

    def test_an_interleave_that_straddles_a_page_is_rejected(self):
        """The guard that makes the reference placement above correct.

        `owner = (pos // interleave) % dcp_size` only agrees with the writer's
        within-virtual-page arithmetic when the interleave divides the page,
        so this is load-bearing rather than tidiness.
        """
        self.assertTrue(PAGE_SIZE % 12)
        inputs = self._inputs(2, 4)
        with self.assertRaisesRegex(ValueError, "must divide"):
            self._run_group(inputs, 2, 12, NOPE_SPEC, ROPE_SPEC)

    def test_a_cache_that_does_not_match_its_spec_is_rejected(self):
        """Both writers validate identically; the DCP one used to check less."""
        inputs = self._inputs(2, 4)
        with self.assertRaisesRegex(AssertionError, "nope cache"):
            update_sparse_mla_kv_cache_dcp_jax(
                jnp.zeros(NOPE_SPEC.shape, jnp.bfloat16),
                _empty(ROPE_SPEC),
                inputs["kv_c"],
                inputs["k_pe"],
                inputs["seq_lens"],
                inputs["block_tables"],
                inputs["query_start_loc"],
                jnp.int32(0),
                nope_spec=NOPE_SPEC,
                rope_spec=ROPE_SPEC,
                dcp_size=2,
                interleave_size=4,
            )


def _emulate_native_rope_gather(
    cache: jax.Array, spec: SparseMLAKVCacheSpec, flat_indices: np.ndarray
) -> np.ndarray:
    """CPU model of `dsa_gather_native_sc`'s ROPE output.

    The kernel reads each selected token's `token_bytes // WORD_BYTES` words,
    runs `transpose_quad` on every four consecutive selections, stores band
    `b` at lanes `[b * words, (b + 1) * words)` and zeroes the lanes past
    them. Everything but the indirect DMA, which is exact row addressing.
    """
    words = spec.token_bytes // WORD_BYTES
    rows = np.asarray(cache).reshape(-1, words)[flat_indices]
    quads = rows.reshape(-1, native_sc_gather.ROPE_PACKING, words)
    bands = native_sc_gather.transpose_quad(
        [jnp.asarray(quads[:, t]) for t in range(native_sc_gather.ROPE_PACKING)]
    )
    out = np.zeros((quads.shape[0], 128), np.uint32)
    for band, data in enumerate(bands):
        out[:, band * words : (band + 1) * words] = np.asarray(data)
    return out


class SparseCoreRopePackingTest(parameterized.TestCase):
    """Generic SparseCore RoPE packing: 64B/token (8 tokens/row) by default."""

    PACKED = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE,
        KVCacheLayout.SPARSECORE,
        TOTAL_PAGES,
        PAGE_SIZE,
        ROPE_DIM,
        KV_PACKING,
    )
    PADDED = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE,
        KVCacheLayout.SPARSECORE,
        TOTAL_PAGES,
        PAGE_SIZE,
        128,
        KV_PACKING,
    )
    NOPE = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE,
        KVCacheLayout.SPARSECORE,
        TOTAL_PAGES,
        PAGE_SIZE,
        LKV_DIM,
        KV_PACKING,
    )

    def test_default_sparsecore_spec_halves_the_rope_cache(self):
        self.assertEqual(self.PACKED.token_bytes, ROPE_DIM)
        self.assertEqual(self.PACKED.tokens_per_row, 8)
        self.assertEqual(self.PACKED.shape, (TOTAL_PAGES, PAGE_SIZE // 8, 128))
        self.assertEqual(self.PADDED.token_bytes, 128)
        self.assertEqual(self.PADDED.tokens_per_row, 4)
        self.assertEqual(self.PADDED.shape, (TOTAL_PAGES, PAGE_SIZE // 4, 128))
        packed, padded = _empty(self.PACKED), _empty(self.PADDED)
        self.assertEqual(packed.nbytes, TOTAL_PAGES * PAGE_SIZE * ROPE_DIM)
        self.assertEqual(2 * packed.nbytes, padded.nbytes)
        # The latent: 512 + 128 = 640 B/token padded, 512 + 64 = 576 packed.
        nope = _empty(self.NOPE).nbytes
        self.assertEqual(
            (nope + packed.nbytes) // (TOTAL_PAGES * PAGE_SIZE), LKV_DIM + ROPE_DIM
        )
        self.assertEqual(
            (nope + padded.nbytes) // (TOTAL_PAGES * PAGE_SIZE), LKV_DIM + 128
        )

    def test_generic_alignment_and_xla_tile_fallback(self):
        """Narrower RoPE dims align up to 64B and zero-pad their tail; pages
        whose 8-token row count would be XLA-tile-padded fall back to 128B."""
        spec_32 = SparseMLAKVCacheSpec.create(
            KVCacheType.ROPE,
            KVCacheLayout.SPARSECORE,
            TOTAL_PAGES,
            PAGE_SIZE,
            32,
            KV_PACKING,
        )
        self.assertEqual((spec_32.token_bytes, spec_32.tokens_per_row), (64, 8))
        raw = np.full((4, 32), 0x5A, np.uint8)
        k_pe = jax.lax.bitcast_convert_type(jnp.asarray(raw), jnp.float8_e4m3fn)
        kv_c = jnp.zeros((4, LKV_DIM), jnp.float8_e4m3fn)
        _, rope_32 = update_sparse_mla_kv_cache_jax(
            _empty(self.NOPE),
            _empty(spec_32),
            kv_c,
            k_pe,
            jnp.asarray([4], jnp.int32),
            jnp.asarray([1], jnp.int32),
            jnp.asarray([0, 4], jnp.int32),
            nope_spec=self.NOPE,
            rope_spec=spec_32,
        )
        decoded = token_bytes(rope_32, spec_32)[1, :4]
        np.testing.assert_array_equal(decoded[:, :32], raw)
        self.assertEqual(int(np.count_nonzero(decoded[:, 32:])), 0)

        for fallback_page in (4, 96):
            spec_fb = SparseMLAKVCacheSpec.create(
                KVCacheType.ROPE,
                KVCacheLayout.SPARSECORE,
                TOTAL_PAGES,
                fallback_page,
                ROPE_DIM,
                KV_PACKING,
            )
            self.assertEqual(
                (spec_fb.token_bytes, spec_fb.tokens_per_row),
                (128, 4),
            )
            self.assertEqual(spec_fb.shape, (TOTAL_PAGES, fallback_page // 4, 128))

    def test_invalid_sparsecore_rope_shapes_rejected(self):
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            SparseMLAKVCacheSpec.create(
                KVCacheType.ROPE,
                KVCacheLayout.SPARSECORE,
                TOTAL_PAGES,
                PAGE_SIZE,
                192,
                KV_PACKING,
            )
        with self.assertRaisesRegex(ValueError, "page_size"):
            SparseMLAKVCacheSpec.create(
                KVCacheType.ROPE,
                KVCacheLayout.SPARSECORE,
                TOTAL_PAGES,
                2,
                ROPE_DIM,
                kv_packing=1,
            )

    def test_packed_writer_matches_the_host_layout(self):
        """The jnp writer lays tokens out exactly as `pack_rope_packed`, the
        byte contract the native gather is tested against on TPU."""
        num_tokens = PAGE_SIZE * 2
        rng = np.random.default_rng(3)
        raw = rng.integers(0, 256, (num_tokens, ROPE_DIM), np.uint8)
        k_pe = jax.lax.bitcast_convert_type(jnp.asarray(raw), jnp.float8_e4m3fn)
        kv_c = jnp.zeros((num_tokens, LKV_DIM), jnp.float8_e4m3fn)
        block_tables = np.array([6, 2, 0, 0], np.int32)
        _, rope = update_sparse_mla_kv_cache_jax(
            _empty(self.NOPE),
            _empty(self.PACKED),
            kv_c,
            k_pe,
            jnp.asarray([num_tokens], jnp.int32),
            jnp.asarray(block_tables),
            jnp.asarray([0, num_tokens], jnp.int32),
            nope_spec=self.NOPE,
            rope_spec=self.PACKED,
        )
        expected = native_sc_cache_layout.pack_rope_packed(
            raw.reshape(2, PAGE_SIZE, ROPE_DIM)
        )
        rope = np.asarray(rope)
        np.testing.assert_array_equal(rope[6], expected[0])
        np.testing.assert_array_equal(rope[2], expected[1])
        self.assertEqual(int(np.count_nonzero(np.delete(rope, [2, 6], axis=0))), 0)

    def test_packed_and_padded_round_trip_through_the_gather(self):
        """Write then gather: the packed cache yields the same rows the padded
        one does, which are the selected tokens' rope with a zero tail."""
        rng = np.random.default_rng(7)
        q_lens = [5, 3, 1, 23]
        seq_lens = np.array([37, 3, 90, 64], np.int32)
        num_tokens = sum(q_lens)
        query_start_loc = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
        block_tables = rng.permutation(TOTAL_PAGES).astype(np.int32)
        raw = rng.integers(0, 256, (num_tokens, ROPE_DIM), np.uint8)
        k_pe = jax.lax.bitcast_convert_type(jnp.asarray(raw), jnp.float8_e4m3fn)
        kv_c = jnp.zeros((num_tokens, LKV_DIM), jnp.float8_e4m3fn)
        caches = {}
        for name, spec in (("packed", self.PACKED), ("padded", self.PADDED)):
            _, caches[name] = update_sparse_mla_kv_cache_jax(
                _empty(self.NOPE),
                _empty(spec),
                kv_c,
                k_pe,
                jnp.asarray(seq_lens),
                jnp.asarray(block_tables),
                jnp.asarray(query_start_loc),
                nope_spec=self.NOPE,
                rope_spec=spec,
            )
        rows = get_dst_rows(
            num_tokens,
            jnp.asarray(seq_lens),
            jnp.asarray(block_tables),
            jnp.asarray(query_start_loc),
            PAGE_SIZE,
        )
        rows = np.asarray(rows)
        # Every written token, repeated and shuffled, plus never-written rows.
        picks = rng.integers(0, num_tokens, 4 * 64)
        selected = rows[picks].copy()
        selected[::7] = rng.integers(0, TOTAL_PAGES * PAGE_SIZE, selected[::7].size)
        expected_u8 = np.zeros((selected.size, 128), np.uint8)
        written = dict(zip(rows.tolist(), raw))
        for i, row in enumerate(selected.tolist()):
            if row in written:
                expected_u8[i, :ROPE_DIM] = written[row]

        got = {
            name: _emulate_native_rope_gather(caches[name], spec, selected)
            for name, spec in (("packed", self.PACKED), ("padded", self.PADDED))
        }
        np.testing.assert_array_equal(got["packed"], got["padded"])
        np.testing.assert_array_equal(
            got["padded"],
            native_sc_cache_layout.pack_selected_rope_for_tc(expected_u8),
        )
        # The attention body bitcasts each row to four tokens' uint8 rows.
        tokens_u8 = unpack4(got["packed"]).reshape(-1, 128)
        np.testing.assert_array_equal(tokens_u8, expected_u8)


class RaggedAddressingMembershipMaskTest(parameterized.TestCase):
    """Membership-mask token->sequence mapping matches searchsorted/repeat
    without lowering to HLO while loops."""

    @parameterized.named_parameters(
        dict(
            testcase_name="single_seq_padded",
            num_tokens=16,
            seq_lens=[45],
            cu_q_lens=[0, 9],
        ),
        dict(
            testcase_name="mixed_decode_and_chunked_prefill",
            num_tokens=32,
            seq_lens=[120, 7, 300, 18],
            cu_q_lens=[0, 1, 5, 25, 28],
        ),
        dict(
            testcase_name="empty_leading_middle_trailing_slots",
            num_tokens=24,
            seq_lens=[0, 64, 0, 128, 0],
            cu_q_lens=[0, 0, 6, 6, 17, 17],
        ),
        dict(
            testcase_name="all_padding_dummy_step",
            num_tokens=16,
            seq_lens=[0, 0, 0, 0],
            cu_q_lens=[0, 0, 0, 0, 0],
        ),
    )
    def test_row_positions_and_token_seq_ids_match_reference(
        self,
        num_tokens: int,
        seq_lens: list[int],
        cu_q_lens: list[int],
    ):
        seq_lens_jnp = jnp.asarray(seq_lens, jnp.int32)
        cu_q_lens_jnp = jnp.asarray(cu_q_lens, jnp.int32)
        num_seqs = len(seq_lens)

        tok, seq_id, pos, valid = _row_positions(
            num_tokens, seq_lens_jnp, cu_q_lens_jnp
        )
        ref_tok = np.arange(num_tokens, dtype=np.int32)
        ref_valid = ref_tok < cu_q_lens[-1]
        ref_seq = np.minimum(
            np.searchsorted(cu_q_lens[1:], ref_tok, side="right"), num_seqs - 1
        ).astype(np.int32)
        cu_np = np.asarray(cu_q_lens, np.int32)
        seq_np = np.asarray(seq_lens, np.int32)
        ref_q_len = cu_np[ref_seq + 1] - cu_np[ref_seq]
        ref_pos = seq_np[ref_seq] - ref_q_len + (ref_tok - cu_np[ref_seq])

        np.testing.assert_array_equal(np.asarray(tok), ref_tok)
        np.testing.assert_array_equal(np.asarray(valid), ref_valid)
        np.testing.assert_array_equal(np.asarray(seq_id)[ref_valid], ref_seq[ref_valid])
        np.testing.assert_array_equal(np.asarray(pos)[ref_valid], ref_pos[ref_valid])
        self.assertTrue(
            np.all((np.asarray(seq_id) >= 0) & (np.asarray(seq_id) < num_seqs))
        )

        # Unused padding rows must map to OOB_PAGE in get_page_and_slot.
        block_tables = jnp.arange(num_seqs * PAGES_PER_SEQ, dtype=jnp.int32)
        page, _ = get_page_and_slot(
            num_tokens, seq_lens_jnp, block_tables, cu_q_lens_jnp, PAGE_SIZE
        )
        np.testing.assert_array_equal(
            np.asarray(page)[~ref_valid],
            np.full(int(np.sum(~ref_valid)), OOB_PAGE, np.int32),
        )

        # token_seq_ids must agree on every active token and stay in bounds.
        got_seq_ids = np.asarray(token_seq_ids(cu_q_lens_jnp, num_tokens))
        tokens_per_seq = cu_np[1:] - cu_np[:-1]
        ref_repeat = np.repeat(np.arange(num_seqs, dtype=np.int32), tokens_per_seq)
        np.testing.assert_array_equal(got_seq_ids[: len(ref_repeat)], ref_repeat)
        self.assertTrue(np.all((got_seq_ids >= 0) & (got_seq_ids < num_seqs)))

    def test_token_seq_ids_ignores_stale_trailing_cu_q_lens(self):
        # Active sequences [0, 5) and [5, 10); slot 2 (seq_idx == num_seqs) holds
        # a non-empty increasing stale interval [10, 12) (catching a <= off-by-one),
        # and slot 4 holds an overlapping stale interval [6, 8).
        cu_q_lens = jnp.asarray([0, 5, 10, 12, 6, 8], jnp.int32)
        got = np.asarray(token_seq_ids(cu_q_lens, 16, num_seqs=jnp.int32(2)))
        expected = np.asarray([0] * 5 + [1] * 5 + [0] * 6, dtype=np.int32)
        np.testing.assert_array_equal(got, expected)

    def test_get_page_and_slot_ignores_stale_trailing_query_start_loc(self):
        # Same 5-slot stale layout as above: slot 2 covers [10, 12) on padding
        # tokens and slot 4 overlaps active tokens [6, 8).
        num_tokens, num_seqs = 16, 2
        query_start_loc = jnp.asarray([0, 5, 10, 12, 6, 8], jnp.int32)
        seq_lens = jnp.asarray([5, 9, 7, 3, 4], jnp.int32)
        block_tables = jnp.arange(5 * PAGES_PER_SEQ, dtype=jnp.int32)
        page, slot = get_page_and_slot(
            num_tokens,
            seq_lens,
            block_tables,
            query_start_loc,
            PAGE_SIZE,
            num_seqs=jnp.int32(num_seqs),
        )
        # Reference: the same live sequences with monotonic tail padding.
        page_ref, slot_ref = get_page_and_slot(
            num_tokens,
            seq_lens,
            block_tables,
            jnp.asarray([0, 5, 10, 10, 10, 10], jnp.int32),
            PAGE_SIZE,
        )
        np.testing.assert_array_equal(np.asarray(page), np.asarray(page_ref))
        np.testing.assert_array_equal(np.asarray(slot), np.asarray(slot_ref))
        self.assertTrue(np.all(np.asarray(page)[10:] == OOB_PAGE))

    def test_overlapping_intervals_keep_seq_id_in_bounds(self):
        # Slots 1 and 3 both cover [4, 8), so their raw id sum is 4 (> max slot 3)
        # and would go out of bounds without the clamp in _sequence_membership.
        query_start_loc = jnp.asarray([0, 4, 8, 4, 8], jnp.int32)
        _, seq_id, _, _ = _row_positions(
            8, jnp.asarray([4, 4, 4, 4], jnp.int32), query_start_loc
        )
        self.assertTrue(np.all((np.asarray(seq_id) >= 0) & (np.asarray(seq_id) < 4)))

    def test_row_positions_rejects_mismatched_seq_lens_length(self):
        with self.assertRaises(ValueError):
            _row_positions(
                8,
                jnp.asarray([4], jnp.int32),
                jnp.asarray([0, 4, 8, 8, 8], jnp.int32),
            )

    def test_compiled_hlo_contains_no_while_loops(self):
        @jax.jit
        def fn(seq_lens, cu_q_lens, num_seqs):
            _, seq_id, pos, valid = _row_positions(1024, seq_lens, cu_q_lens)
            seg_all = token_seq_ids(cu_q_lens, 1024)
            seg_bounded = token_seq_ids(cu_q_lens, 1024, num_seqs=num_seqs)
            return seq_id, pos, valid, seg_all, seg_bounded

        lowered = fn.lower(
            jax.ShapeDtypeStruct((64,), jnp.int32),
            jax.ShapeDtypeStruct((65,), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
        )
        stablehlo = lowered.as_text()
        hlo = lowered.compile().as_text()
        # Covers both regressions on CPU: jnp.searchsorted compiles to while(,
        # while jnp.repeat(..., total_repeat_length=...) lowers via cumsum
        # (stablehlo.reduce_window) + non-unique scatter.
        self.assertNotIn("reduce_window", stablehlo)
        self.assertNotIn("scatter", stablehlo)
        self.assertNotIn("while(", hlo)
        self.assertNotIn("scatter", hlo)
