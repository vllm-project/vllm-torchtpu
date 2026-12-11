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
"""Byte-exact TPU test for the combined native-SC gather."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import absltest

from vllm_torchtpu.kernels.mla.sparse import native_sc_cache_layout, native_sc_gather

pytestmark = pytest.mark.tpu_test


class NativeScGatherTest(absltest.TestCase):
    def test_combined_gather_is_byte_exact(self):
        if jax.devices()[0].platform != "tpu":
            self.skipTest("native-SC gather requires a TPU SparseCore")

        pages, page_size = 128, 256
        cache_tokens = pages * page_size
        query_tokens, topk = 128, 256
        count = query_tokens * topk
        rng = np.random.default_rng(20260830)
        nope_u8 = rng.integers(0, 256, (pages, page_size, 4, 128), np.uint8)
        rope_u8 = rng.integers(0, 0x7E, (pages, page_size // 4, 4, 128), np.uint8)
        rope_u8[..., 64:] = 0
        nope_i32 = native_sc_cache_layout.pack_nope(nope_u8)
        rope_i32 = native_sc_cache_layout.pack_rope_banded(rope_u8)
        flat_nope = native_sc_cache_layout.flatten_nope_rows(nope_i32)
        flat_rope_u8 = rope_u8.reshape(-1, 128)

        patterns = {
            "uniform_unsorted": rng.integers(0, cache_tokens, count, dtype=np.int32),
            "repeated": np.full(count, 37, np.int32),
            "strided": (np.arange(count, dtype=np.int32) * 257) % cache_tokens,
        }
        for name, flat_indices in patterns.items():
            with self.subTest(name=name):
                indices = flat_indices.reshape(query_tokens, topk)
                gathered_nope, gathered_rope = native_sc_gather.dsa_gather_native_sc(
                    jnp.asarray(nope_i32),
                    jnp.asarray(rope_i32),
                    jnp.asarray(indices),
                    out_size=count,
                    atoms_per_batch=16,
                )
                gathered_nope, gathered_rope = jax.block_until_ready(
                    (gathered_nope, gathered_rope)
                )

                np.testing.assert_array_equal(
                    np.asarray(gathered_nope), flat_nope[flat_indices]
                )
                expected_rope = native_sc_cache_layout.pack_selected_rope_for_tc(
                    flat_rope_u8[flat_indices]
                )
                np.testing.assert_array_equal(np.asarray(gathered_rope), expected_rope)

    def test_packed_rope_gather_matches_the_padded_cache(self):
        """``packed_rope``: a 64-byte-per-token ROPE cache gathers to the same
        rows as the padded one, rope tail zeroed, with and without a live
        bound."""
        if jax.devices()[0].platform != "tpu":
            self.skipTest("native-SC gather requires a TPU SparseCore")

        pages, page_size = 64, 1024
        cache_tokens = pages * page_size
        query_tokens, topk = 16, 2048
        count = query_tokens * topk
        rng = np.random.default_rng(20261018)
        nope_u8 = rng.integers(0, 256, (pages, page_size, 4, 128), np.uint8)
        rope_u8 = rng.integers(0, 256, (pages, page_size // 4, 4, 128), np.uint8)
        rope_u8[..., 64:] = 0
        nope_i32 = jnp.asarray(native_sc_cache_layout.pack_nope(nope_u8))
        flat_rope_u8 = rope_u8.reshape(-1, 128)
        packed_rope_i32 = jnp.asarray(
            native_sc_cache_layout.pack_rope_packed(
                flat_rope_u8[:, :64].reshape(pages, page_size, 64)
            )
        )
        self.assertEqual(packed_rope_i32.shape, (pages, page_size // 8, 128))
        flat_indices = rng.integers(0, cache_tokens, count, dtype=np.int32)
        expected_rope = native_sc_cache_layout.pack_selected_rope_for_tc(
            flat_rope_u8[flat_indices]
        )

        for atoms, live_kwargs in (
            (16, {}),
            (1, dict(num_live_indices=jnp.int32(5 * topk), live_multiple=topk)),
        ):
            with self.subTest(atoms=atoms, live=bool(live_kwargs)):
                _, gathered_rope = jax.block_until_ready(
                    native_sc_gather.dsa_gather_native_sc(
                        nope_i32,
                        packed_rope_i32,
                        jnp.asarray(flat_indices.reshape(query_tokens, topk)),
                        out_size=count,
                        atoms_per_batch=atoms,
                        packed_rope=True,
                        **live_kwargs,
                    )
                )
                groups = (
                    count if not live_kwargs else 5 * topk
                ) // native_sc_gather.ROPE_PACKING
                np.testing.assert_array_equal(
                    np.asarray(gathered_rope)[:groups], expected_rope[:groups]
                )

    def test_live_bounded_gather_is_byte_exact_on_live_rows(self):
        """The decode bucket (16 tokens x topk 2048) with a traced live count.

        Only the rows below ``num_live_indices`` are promised; the rest are
        left unwritten. Whole-token counts (``live_multiple`` = topk) take the
        unguarded grid; a ragged count exercises the per-owner tail guard.
        """
        if jax.devices()[0].platform != "tpu":
            self.skipTest("native-SC gather requires a TPU SparseCore")

        pages, page_size = 64, 1024
        cache_tokens = pages * page_size
        query_tokens, topk = 16, 2048
        count = query_tokens * topk
        rng = np.random.default_rng(20260925)
        nope_u8 = rng.integers(0, 256, (pages, page_size, 4, 128), np.uint8)
        rope_u8 = rng.integers(0, 0x7E, (pages, page_size // 4, 4, 128), np.uint8)
        rope_u8[..., 64:] = 0
        nope_i32 = native_sc_cache_layout.pack_nope(nope_u8)
        rope_i32 = native_sc_cache_layout.pack_rope_banded(rope_u8)
        flat_nope = native_sc_cache_layout.flatten_nope_rows(nope_i32)
        flat_rope_u8 = rope_u8.reshape(-1, 128)
        flat_indices = rng.integers(0, cache_tokens, count, dtype=np.int32)
        indices = jnp.asarray(flat_indices.reshape(query_tokens, topk))

        # Zero live rows first (an idle rank's dummy batch): the zero-trip
        # path must start no DMA it does not wait, or every later launch in
        # this process fails.
        cases = [
            (0, topk),
            (0, 1),
            (1 * topk, topk),
            (5 * topk, topk),
            (16 * topk, topk),
            (1000, 1),
        ]
        for num_live, live_multiple in cases:
            with self.subTest(num_live=num_live, live_multiple=live_multiple):
                gathered_nope, gathered_rope = native_sc_gather.dsa_gather_native_sc(
                    jnp.asarray(nope_i32),
                    jnp.asarray(rope_i32),
                    indices,
                    out_size=count,
                    atoms_per_batch=1,
                    num_live_indices=jnp.int32(num_live),
                    live_multiple=live_multiple,
                )
                gathered_nope, gathered_rope = jax.block_until_ready(
                    (gathered_nope, gathered_rope)
                )
                live = flat_indices[:num_live]
                np.testing.assert_array_equal(
                    np.asarray(gathered_nope)[:num_live], flat_nope[live]
                )
                # ROPE rows pack four tokens each; compare whole groups only.
                groups = num_live // native_sc_gather.ROPE_PACKING
                expected_rope = native_sc_cache_layout.pack_selected_rope_for_tc(
                    flat_rope_u8[flat_indices]
                )
                np.testing.assert_array_equal(
                    np.asarray(gathered_rope)[:groups], expected_rope[:groups]
                )

    def test_row_live_gather_is_byte_exact_on_live_atoms(self):
        """``row_live_atoms``: live atoms byte-exact for 512/256-slot rows, whole or
        split over batches, 0/1/all live, alone and under ``num_live_indices``."""
        if jax.devices()[0].platform != "tpu":
            self.skipTest("native-SC gather requires a TPU SparseCore")
        pages, page_size = 64, 1024
        rng = np.random.default_rng(20261014)
        nope_u8 = rng.integers(0, 256, (pages, page_size, 4, 128), np.uint8)
        rope_u8 = rng.integers(0, 0x7E, (pages, page_size // 4, 4, 128), np.uint8)
        rope_u8[..., 64:] = 0
        nope_i32 = jnp.asarray(native_sc_cache_layout.pack_nope(nope_u8))
        rope_i32 = jnp.asarray(native_sc_cache_layout.pack_rope_banded(rope_u8))
        flat_nope = native_sc_cache_layout.flatten_nope_rows(
            native_sc_cache_layout.pack_nope(nope_u8)
        )
        flat_rope_u8 = rope_u8.reshape(-1, 128)
        atom = native_sc_gather.OCCURRENCES_PER_ATOM

        cases = [
            # (rows, row_len, atoms_per_batch, profile, num_live rows or None)
            (256, 512, 16, "mixed", None),
            (256, 512, 16, "zero", None),
            (256, 512, 16, "full", None),
            (256, 512, 16, "mixed", 128 * 512),
            (512, 256, 16, "mixed", None),
            (64, 512, 1, "mixed", None),
        ]
        for rows, row_len, apb, profile, num_live in cases:
            with self.subTest(rows=rows, row_len=row_len, apb=apb, p=profile):
                row_atoms = row_len // atom
                count = rows * row_len
                flat_indices = rng.integers(0, pages * page_size, count, np.int32)
                if profile == "zero":
                    live = np.zeros(rows, np.int32)
                elif profile == "full":
                    live = np.full(rows, row_atoms, np.int32)
                else:
                    live = rng.integers(0, row_atoms + 1, rows).astype(np.int32)
                    live[:3] = [0, 1, row_atoms]
                kwargs = {}
                if num_live is not None:
                    kwargs = dict(
                        num_live_indices=jnp.int32(num_live), live_multiple=16 * 512
                    )
                nope, rope = jax.block_until_ready(
                    native_sc_gather.dsa_gather_native_sc(
                        nope_i32,
                        rope_i32,
                        jnp.asarray(flat_indices.reshape(rows, row_len)),
                        out_size=count,
                        atoms_per_batch=apb,
                        row_live_atoms=jnp.asarray(live),
                        **kwargs,
                    )
                )
                slot_live = (
                    np.arange(row_len)[None, :] < (live * atom)[:, None]
                ).reshape(-1)
                if num_live is not None:
                    slot_live &= np.arange(count) < num_live
                np.testing.assert_array_equal(
                    np.asarray(nope)[slot_live], flat_nope[flat_indices[slot_live]]
                )
                expected_rope = native_sc_cache_layout.pack_selected_rope_for_tc(
                    flat_rope_u8[flat_indices]
                )
                group_live = slot_live[:: native_sc_gather.ROPE_PACKING]
                np.testing.assert_array_equal(
                    np.asarray(rope)[group_live], expected_rope[group_live]
                )

    def test_ring_gather_matches_the_pipelined_gather(self):
        """``ring_buffers``: the same rows in the same output slots as the
        pipelined gather, for each index pattern, rope output layout and
        live bound (rows past a partial live bound are not compared)."""
        if jax.devices()[0].platform != "tpu":
            self.skipTest("native-SC gather requires a TPU SparseCore")

        pages, page_size = 64, 1024
        cache_tokens = pages * page_size
        query_tokens, topk = 64, 2048
        count = query_tokens * topk
        rng = np.random.default_rng(20261210)
        nope_u8 = rng.integers(0, 256, (pages, page_size, 4, 128), np.uint8)
        rope_u8 = rng.integers(0, 256, (pages, page_size, 64), np.uint8)
        nope_i32 = jnp.asarray(native_sc_cache_layout.pack_nope(nope_u8))
        rope_i32 = jnp.asarray(native_sc_cache_layout.pack_rope_packed(rope_u8))
        patterns = {
            "uniform_unsorted": rng.integers(0, cache_tokens, count, dtype=np.int32),
            "repeated": np.full(count, 37, np.int32),
            "strided": (np.arange(count, dtype=np.int32) * 257) % cache_tokens,
        }
        lives = (None, count, 5 * topk + 1000)
        for (name, flat), packed_out, live, (atoms, buffers) in itertools.product(
            patterns.items(), (False, True), lives, ((16, 4), (16, 8), (32, 4))
        ):
            with self.subTest(
                name=name, packed_out=packed_out, live=live, atoms=atoms, ring=buffers
            ):
                kw = dict(
                    out_size=count,
                    atoms_per_batch=atoms,
                    packed_rope=True,
                    packed_out=packed_out,
                )
                if live is not None:
                    kw.update(num_live_indices=jnp.int32(live), live_multiple=1)
                indices = jnp.asarray(flat.reshape(query_tokens, topk))
                want = native_sc_gather.dsa_gather_native_sc(
                    nope_i32, rope_i32, indices, **kw
                )
                got = native_sc_gather.dsa_gather_native_sc(
                    nope_i32, rope_i32, indices, ring_buffers=buffers, **kw
                )
                rows = (live or count) // native_sc_gather.OCCURRENCES_PER_ATOM
                rows *= native_sc_gather.OCCURRENCES_PER_ATOM
                keys_per_rope_row = native_sc_gather.ROPE_PACKING * (
                    2 if packed_out else 1
                )
                np.testing.assert_array_equal(
                    np.asarray(got[0])[:rows], np.asarray(want[0])[:rows]
                )
                np.testing.assert_array_equal(
                    np.asarray(got[1])[: rows // keys_per_rope_row],
                    np.asarray(want[1])[: rows // keys_per_rope_row],
                )

    def test_window_pieces_gather_matches_the_ring_gather(self):
        """``window_cache`` with ``window_pieces``: every live slot of a window
        list (window, HBM and skipped streams) gets the ring gather's bytes for
        its decoded row, with and without a live bound."""
        if jax.devices()[0].platform != "tpu":
            self.skipTest("native-SC gather requires a TPU SparseCore")

        pages, page_size = 64, 1024
        cache_tokens = pages * page_size
        query_tokens, topk = 64, 2048
        count = query_tokens * topk
        lanes = native_sc_gather.NUM_LANES
        rng = np.random.default_rng(20261211)
        nope_u8 = rng.integers(0, 256, (pages, page_size, 4, 128), np.uint8)
        rope_u8 = rng.integers(0, 256, (pages, page_size, 64), np.uint8)
        nope_i32 = jnp.asarray(native_sc_cache_layout.pack_nope(nope_u8))
        rope_i32 = jnp.asarray(native_sc_cache_layout.pack_rope_packed(rope_u8))
        piece_rows = native_sc_gather.WINDOW_PIECE_ROWS
        pieces = np.zeros(128, np.int32)
        pieces[: native_sc_gather.WINDOW_PIECES] = (
            rng.permutation(cache_tokens // piece_rows)[
                : native_sc_gather.WINDOW_PIECES
            ]
            * piece_rows
        )
        window_rows = (
            pieces[: native_sc_gather.WINDOW_PIECES, None] + np.arange(piece_rows)
        ).reshape(-1)
        rows = rng.integers(0, cache_tokens, count, dtype=np.int32)
        offsets = rng.integers(0, native_sc_gather.WINDOW_ROWS, count, dtype=np.int32)
        live = rng.random(count) < 0.9
        source = rng.choice(3, count // lanes, p=[0.5, 0.4, 0.1])  # window, HBM, skip
        slot_source = np.repeat(source, lanes)
        live &= slot_source != 2
        encoded = np.where(
            slot_source == 0,
            native_sc_gather.WINDOW_SPMEM | np.where(live, offsets, 0),
            np.where(slot_source == 2, native_sc_gather.WINDOW_SKIP, rows),
        ).astype(np.int32)
        decoded = np.where(slot_source == 0, window_rows[offsets], rows)
        for live_bound in (None, 5 * topk + 1000):
            with self.subTest(live=live_bound):
                kw = dict(out_size=count, packed_rope=True, packed_out=True)
                if live_bound is not None:
                    kw.update(num_live_indices=jnp.int32(live_bound), live_multiple=1)
                want = native_sc_gather.dsa_gather_native_sc(
                    nope_i32,
                    rope_i32,
                    jnp.asarray(decoded.reshape(query_tokens, topk)),
                    ring_buffers=4,
                    **kw,
                )
                got = native_sc_gather.dsa_gather_native_sc(
                    nope_i32,
                    rope_i32,
                    jnp.asarray(encoded.reshape(query_tokens, topk)),
                    linear_indices=True,
                    window_cache=True,
                    window_pieces=jnp.asarray(pieces),
                    **kw,
                )
                atoms = (live_bound or count) // native_sc_gather.OCCURRENCES_PER_ATOM
                slot = live & (
                    np.arange(count) < atoms * native_sc_gather.OCCURRENCES_PER_ATOM
                )
                np.testing.assert_array_equal(
                    np.asarray(got[0])[slot], np.asarray(want[0])[slot]
                )
                # Packed rope rows hold 8 keys: compare rows whose keys are all live.
                rope_slot = slot.reshape(-1, 2 * native_sc_gather.ROPE_PACKING)
                quads = native_sc_gather.QUADS_PER_ATOM
                half = native_sc_gather.PACKED_OUT_ROWS
                # Row p of an atom holds quads p and p + 8 (`packed_out`).
                quad_live = rope_slot.reshape(
                    -1, quads, native_sc_gather.ROPE_PACKING
                ).all(-1)
                row_live = (quad_live[:, :half] & quad_live[:, half:]).reshape(-1)
                np.testing.assert_array_equal(
                    np.asarray(got[1])[row_live], np.asarray(want[1])[row_live]
                )

    def test_live_vec_geometry_steps_down_by_gcd(self):
        atom = native_sc_gather.OCCURRENCES_PER_ATOM
        topk = 2048
        row_atoms = topk // atom
        for tokens, want_apb in ((8, 8), (72, 8), (80, 16), (88, 8), (96, 16)):
            out_size = tokens * topk
            nc, nsc, apb, occ, nb = native_sc_gather.live_vec_geometry(out_size, 16)
            self.assertEqual(apb, want_apb)
            self.assertEqual(out_size % (nc * nsc * occ), 0)
            self.assertEqual(row_atoms % apb, 0)
            lanes = native_sc_gather.live_atom_lanes(
                jnp.full((tokens,), row_atoms, jnp.int32), nb, apb, row_atoms
            )
            self.assertEqual(lanes.shape[0], nb)


if __name__ == "__main__":
    absltest.main()
