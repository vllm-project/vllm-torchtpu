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
"""Staged multi-shape KV offload (`raiden_staging`), on CPU.

1. Exactness: a block saved and loaded through staging rows lands with the
   same bytes as through today's one-slot-per-array path, for every array
   shape a sparse-attention model registers (sparse K/V int4 G=1 / G=4 with
   folded scales, fp8 token-sharded, bf16 index keys, fp8 drafter K/V with
   several kernel rows per block), at DCP2 and DCP8 per-rank geometries.
   Raiden is modelled as a raw byte copy between a device row and a host
   slot. Fault controls
   show the comparison catches a corrupted row, a shifted page offset and a
   swapped array order.
2. Scheduler: rows are the device ids Raiden sees, a load ships its unpack
   in the step it is echoed finished, rows come back only after every rank
   acks, failures give back rows and pins, a flushed store is never drained.
"""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
import torch

from tests.offload import test_raiden_store_offload as base
from tests.offload.test_raiden_store_offload import (
    FakeKVCacheStore,
    _key,
    make_manager,
    seed_host_entries,
    sub_hashes,
)
from vllm_torchtpu.offload import raiden_staging as rs

NUM_BLOCKS = 12


def _multi_shape_geometries(tokens: int) -> list[tuple[tuple[int, ...], str]]:
    """Per-rank arrays of one sparse-attention layer pair, `tokens` per block."""
    return [
        # MSA K/V int4, G=1, scales folded in one extra word row.
        ((NUM_BLOCKS, tokens // 8 + 1, 4, 256), "uint8"),
        # MSA K/V int4, G=4.
        ((NUM_BLOCKS, tokens // 8 + 1, 4, 1024), "uint8"),
        # Index keys int4 without folded scales.
        ((NUM_BLOCKS, tokens // 8, 4, 128), "uint8"),
        # MSA K/V fp8, token-sharded (4 tokens per 32-bit word).
        ((NUM_BLOCKS, tokens // 4, 4, 512), "float8_e4m3fn"),
        # Index keys bf16.
        ((NUM_BLOCKS, tokens, 128), "bfloat16"),
        # Drafter K/V fp8, two kernel rows per scheduler block.
        ((NUM_BLOCKS * 2, tokens // 2, 2, 1, 128), "float8_e4m3fn"),
    ]


def _random_pool(shape, dtype, rng) -> np.ndarray:
    raw = rng.integers(
        0,
        256,
        size=(
            int(np.prod(shape)) * np.dtype(getattr(ml_dtypes, dtype, dtype)).itemsize,
        ),
        dtype=np.uint8,
    )
    return raw.view(getattr(ml_dtypes, dtype, np.dtype(dtype))).reshape(shape)


def _layout(pools: list[np.ndarray], rows: int) -> rs.StagingLayout:
    return rs.StagingLayout(
        num_blocks=NUM_BLOCKS,
        rows=rows,
        pools=tuple(
            rs.PoolGeometry(shape=p.shape, dtype=str(p.dtype), itemsize=p.itemsize)
            for p in pools
        ),
    )


def _block_bytes(pool: np.ndarray, block: int) -> bytes:
    split = pool.shape[0] // NUM_BLOCKS
    return pool[block * split : (block + 1) * split].tobytes()


class _LegacyPath:
    """Today's path: one host slot per array per block, raw page copies."""

    def __init__(self, pools: list[np.ndarray]):
        self.pools = pools
        self.host: dict[int, list[bytes]] = {}

    def save(self, blocks, slots):
        for block, slot in zip(blocks, slots):
            self.host[slot] = [_block_bytes(p, block) for p in self.pools]

    def load(self, dst_pools, slots, blocks):
        out = []
        for i, pool in enumerate(dst_pools):
            pool = pool.copy()
            split = pool.shape[0] // NUM_BLOCKS
            for slot, block in zip(slots, blocks):
                page = np.frombuffer(self.host[slot][i], dtype=pool.dtype)
                pool[block * split : (block + 1) * split] = page.reshape(
                    (split,) + pool.shape[1:]
                )
            out.append(pool)
        return out


class _StagedPath:
    """Staging rows; Raiden copies a whole row's raw bytes to a host slot."""

    def __init__(self, pools: list[np.ndarray], rows: int, layout=None):
        self.layout = layout or _layout(pools, rows)
        self.pack = jax.jit(rs.make_pack_fn(self.layout))
        self.unpack = jax.jit(rs.make_unpack_fn(self.layout))
        self.staging = jnp.zeros(self.layout.staging_shape, jnp.int8)
        self.host: dict[int, bytes] = {}

    def save(self, pools, blocks, slots, rows):
        b, r = rs.pad_pairs(blocks, rows)
        self.staging = self.pack(
            self.staging,
            [jnp.asarray(p) for p in pools],
            jnp.asarray(b, jnp.int32),
            jnp.asarray(r, jnp.int32),
        )
        staging = np.asarray(self.staging)
        for row, slot in zip(rows, slots):
            self.host[slot] = staging[row].tobytes()

    def load(self, dst_pools, slots, blocks, rows):
        staging = np.asarray(self.staging).copy()
        for row, slot in zip(rows, slots):
            staging[row] = np.frombuffer(self.host[slot], np.int8).reshape(
                staging.shape[1:]
            )
        self.staging = jnp.asarray(staging)
        r, b = rs.pad_pairs(rows, blocks)
        out = self.unpack(
            [jnp.asarray(p) for p in dst_pools],
            self.staging,
            jnp.asarray(r, jnp.int32),
            jnp.asarray(b, jnp.int32),
        )
        return [np.asarray(p) for p in out]


class TestStagingExactness(unittest.TestCase):
    def _pools(self, tokens, seed=0):
        rng = np.random.default_rng(seed)
        return [_random_pool(s, d, rng) for s, d in _multi_shape_geometries(tokens)]

    def _assert_same_bytes(self, got, want):
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertEqual(g.dtype, w.dtype)
            self.assertEqual(g.shape, w.shape)
            self.assertEqual(g.tobytes(), w.tobytes())

    def _round_trip(self, tokens, src_blocks, dst_blocks, rows_cap=8):
        pools = self._pools(tokens)
        # Destination: other content everywhere, so an unwritten page shows.
        dst = self._pools(tokens, seed=1)
        slots = [100 + i for i in range(len(src_blocks))]
        legacy = _LegacyPath(pools)
        legacy.save(src_blocks, slots)
        want = legacy.load(dst, slots, dst_blocks)

        staged = _StagedPath(pools, rows_cap)
        rows = list(range(len(src_blocks)))[::-1]
        staged.save(pools, src_blocks, slots, rows)
        # Load through different rows than the save used.
        load_rows = [(r + 3) % rows_cap for r in range(len(src_blocks))]
        got = staged.load(dst, slots, dst_blocks, load_rows)
        return pools, dst, want, got

    def test_matches_legacy_dcp2(self):
        # DCP2: 64 tokens per rank-local block.
        _, dst, want, got = self._round_trip(64, [3, 7, 1], [5, 9, 2])
        self._assert_same_bytes(got, want)

    def test_matches_legacy_dcp8(self):
        # DCP8: 16 tokens per rank-local block.
        _, _, want, got = self._round_trip(16, [11, 4], [6, 10])
        self._assert_same_bytes(got, want)

    def test_single_block_and_bucket_padding(self):
        # One pair pads to a bucket of 8 by repeating itself.
        pools, dst, want, got = self._round_trip(64, [2], [8])
        self._assert_same_bytes(got, want)
        # Pages of every other block, the null block 0 included, untouched.
        for g, d in zip(got, dst):
            for block in range(NUM_BLOCKS):
                if block != 8:
                    self.assertEqual(_block_bytes(g, block), _block_bytes(d, block))

    def test_loaded_pages_equal_source_pages(self):
        pools, _, _, got = self._round_trip(64, [3, 7, 1], [5, 9, 2])
        for g, p in zip(got, pools):
            for s, d in zip([3, 7, 1], [5, 9, 2]):
                self.assertEqual(_block_bytes(g, d), _block_bytes(p, s))

    def test_row_layout_is_pages_back_to_back(self):
        pools = self._pools(64)
        staged = _StagedPath(pools, 4)
        staged.save(pools, [5], [0], [2])
        row = staged.host[0]
        layout = staged.layout
        self.assertEqual(len(row), layout.row_bytes)
        self.assertEqual(layout.row_bytes % (32 * 128), 0)
        for pool, off, page in zip(pools, layout.offsets, layout.page_bytes):
            self.assertEqual(row[off : off + page], _block_bytes(pool, 5))
        self.assertEqual(
            row[layout.payload_bytes :], bytes(layout.row_bytes - layout.payload_bytes)
        )

    # -- fault controls: the comparison above can fail ----------------------

    def test_fault_corrupted_host_row_is_caught(self):
        pools = self._pools(64)
        dst = self._pools(64, seed=1)
        legacy = _LegacyPath(pools)
        legacy.save([3], [0])
        want = legacy.load(dst, [0], [5])
        staged = _StagedPath(pools, 4)
        staged.save(pools, [3], [0], [0])
        row = bytearray(staged.host[0])
        row[staged.layout.offsets[4] + 7] ^= 0x01
        staged.host[0] = bytes(row)
        got = staged.load(dst, [0], [5], [1])
        self.assertNotEqual(got[4].tobytes(), want[4].tobytes())
        for i in (0, 1, 2, 3, 5):
            self.assertEqual(got[i].tobytes(), want[i].tobytes())

    def test_fault_shifted_offset_is_caught(self):
        pools = self._pools(64)
        dst = self._pools(64, seed=1)
        legacy = _LegacyPath(pools)
        legacy.save([3], [0])
        want = legacy.load(dst, [0], [5])
        staged = _StagedPath(pools, 4)
        staged.save(pools, [3], [0], [0])
        # Unpack with page offsets one byte off.
        bad = _StagedPath(pools, 4)
        bad.host = staged.host
        layout = bad.layout
        object.__setattr__(
            layout, "offsets", tuple(o + 1 if o else o for o in layout.offsets)
        )
        bad.unpack = jax.jit(rs.make_unpack_fn(layout))
        got = bad.load(dst, [0], [5], [1])
        self.assertNotEqual([g.tobytes() for g in got], [w.tobytes() for w in want])

    def test_fault_swapped_array_order_is_caught(self):
        pools = self._pools(64)
        dst = self._pools(64, seed=1)
        staged = _StagedPath(pools, 4)
        staged.save(pools, [3], [0], [0])
        # A reader that orders the two MSA arrays the other way round.
        bad = _StagedPath([pools[1], pools[0], *pools[2:]], 4)
        bad.host = staged.host
        got = bad.load([dst[1], dst[0], *dst[2:]], [0], [5], [1])
        self.assertNotEqual(_block_bytes(got[0], 5), _block_bytes(pools[1], 3))
        self.assertNotEqual(_block_bytes(got[1], 5), _block_bytes(pools[0], 3))


class TestStagingKernelsTrace(unittest.TestCase):
    """The DMA staging pack/unpack programs trace on any host."""

    def test_dma_pack_and_unpack_trace_wide_pages(self):
        geoms = [
            ((NUM_BLOCKS, 16, 4, 1024), jnp.uint8),
            ((NUM_BLOCKS, 17, 4, 128), jnp.uint8),
            ((NUM_BLOCKS, 8, 128), jnp.float32),
            ((NUM_BLOCKS, 128, 2, 4, 128), jnp.float8_e4m3fn),
        ]
        pool_geoms = tuple(
            rs.PoolGeometry(
                shape=s, dtype=jnp.dtype(d).name, itemsize=jnp.dtype(d).itemsize
            )
            for s, d in geoms
        )
        # Wide 1024-lane 1-byte page requires wide_pages=True for DMA form.
        self.assertIsNone(
            rs.StagingLayout(
                num_blocks=NUM_BLOCKS,
                rows=8,
                pools=pool_geoms,
                dma=True,
                wide_pages=False,
            ).dma_plan
        )
        layout = rs.StagingLayout(
            num_blocks=NUM_BLOCKS, rows=8, pools=pool_geoms, dma=True, wide_pages=True
        )
        self.assertIsNotNone(layout.dma_plan)
        pack_fn, unpack_fn = rs.make_dma_programs(layout, interpret=True)
        pools = [jax.ShapeDtypeStruct(s, d) for s, d in geoms]
        staging = jax.ShapeDtypeStruct(layout.staging_shape, jnp.int8)
        ids = jax.ShapeDtypeStruct((8,), jnp.int32)
        jax.make_jaxpr(pack_fn)(staging, pools, ids, ids)
        jax.make_jaxpr(unpack_fn)(pools, staging, ids, ids)

    def test_dma_pack_and_unpack_roundtrip_bit_exact(self):
        """Interpret-mode DMA pack -> unpack reproduces packed pages bit-for-bit
        and leaves untouched blocks zero across wide, half, quarter, and f32 pages."""
        nb = 6
        cases = {
            "mm3_like_wide": [
                ((nb, 16, 4, 1024), jnp.uint8),
                ((nb, 17, 4, 128), jnp.uint8),
                ((nb, 8, 128), jnp.float32),
                ((nb, 128, 2, 4, 128), jnp.float8_e4m3fn),
            ],
            "half_and_quarter_groups": [
                ((nb, 3, 4, 256), jnp.int8),
                ((nb, 3, 4, 256), jnp.int8),
                ((nb, 3, 4, 256), jnp.int8),
                ((nb, 5, 4, 128), jnp.uint8),
                ((nb, 5, 4, 128), jnp.uint8),
                ((nb, 2, 128), jnp.float32),
                ((nb, 4, 4, 512), jnp.uint8),
            ],
        }
        rng = np.random.default_rng(0)
        packed_blocks = (4, 1, 5, 0)
        blocks = jnp.asarray(packed_blocks, jnp.int32)
        rows = jnp.asarray([2, 0, 4, 1], jnp.int32)
        for name, geoms in cases.items():
            pool_geoms = tuple(
                rs.PoolGeometry(
                    shape=s, dtype=jnp.dtype(d).name, itemsize=jnp.dtype(d).itemsize
                )
                for s, d in geoms
            )
            layout = rs.StagingLayout(
                num_blocks=nb, rows=5, pools=pool_geoms, dma=True, wide_pages=True
            )
            self.assertIsNotNone(layout.dma_plan, name)
            pools = []
            for s, d in geoms:
                if jnp.dtype(d).itemsize == 4:
                    raw = rng.integers(0, 2**32, size=s, dtype=np.uint32).view(
                        np.float32
                    )
                    pools.append(jnp.asarray(raw))
                else:
                    raw = rng.integers(0, 256, size=s, dtype=np.uint8)
                    arr = jnp.asarray(raw)
                    pools.append(
                        jax.lax.bitcast_convert_type(arr, d) if d != jnp.uint8 else arr
                    )
            pack_fn, unpack_fn = rs.make_dma_programs(layout, interpret=True)
            staging = pack_fn(
                jnp.zeros(layout.staging_shape, jnp.int8), pools, blocks, rows
            )
            out = unpack_fn([jnp.zeros_like(p) for p in pools], staging, rows, blocks)
            for k, (src, dst) in enumerate(zip(pools, out)):
                sb = np.asarray(jax.lax.bitcast_convert_type(src, jnp.uint8))
                db = np.asarray(jax.lax.bitcast_convert_type(dst, jnp.uint8))
                for b in range(nb):
                    want = sb[b] if b in packed_blocks else np.zeros_like(sb[b])
                    self.assertTrue(
                        np.array_equal(db[b], want), f"{name} pool {k} block {b}"
                    )

    def test_offload_namespace_salts_xla_dma_and_wide_dma(self):
        import os
        from types import SimpleNamespace
        from unittest.mock import patch

        from vllm_torchtpu.offload.raiden_store import derive_offload_namespace

        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                model="m", revision=None, quantization="fp8", dtype="bfloat16"
            ),
            cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
        )
        base_kw = dict(
            vllm_config=vllm_config,
            kernel_block_size=128,
            per_block_shape=(16, 4, 1024),
            kv_dtype="uint8",
            device_block_size=128,
            world_size=8,
            num_kv_cache_groups=1,
            num_kv_cache_tensors=1,
            cp_geometry=(1, 8, 128),
            staged_rows=True,
        )
        with patch.dict(
            os.environ,
            {"TPU_RAIDEN_STAGING_DMA": "0", "TPU_RAIDEN_STAGING_WIDE_PAGE_DMA": "0"},
        ):
            ns_xla = derive_offload_namespace(**base_kw)
        with patch.dict(
            os.environ,
            {"TPU_RAIDEN_STAGING_DMA": "1", "TPU_RAIDEN_STAGING_WIDE_PAGE_DMA": "0"},
        ):
            ns_dma = derive_offload_namespace(**base_kw)
        with patch.dict(
            os.environ,
            {
                "TPU_RAIDEN_STAGING_DMA": "1",
                "TPU_RAIDEN_STAGING_WIDE_PAGE_DMA": "1",
                "TPU_RAIDEN_STAGING_CONTIGUOUS_LEFTOVER_DMA": "0",
            },
        ):
            ns_wide = derive_offload_namespace(**base_kw)
        with patch.dict(
            os.environ,
            {
                "TPU_RAIDEN_STAGING_DMA": "1",
                "TPU_RAIDEN_STAGING_WIDE_PAGE_DMA": "1",
                "TPU_RAIDEN_STAGING_CONTIGUOUS_LEFTOVER_DMA": "1",
            },
        ):
            ns_contig = derive_offload_namespace(**base_kw)
        self.assertEqual(len({ns_xla, ns_dma, ns_wide, ns_contig}), 4)

    def test_dma_num_valid_skips_padded_entries_and_roundtrips(self):
        """Passing num_valid < bucket copies only [0, num_valid) and leaves
        padded tail destination rows and blocks untouched."""
        nb = 10
        geoms = [
            ((nb, 4, 4, 512), jnp.uint8),
            ((nb, 5, 4, 128), jnp.uint8),
            ((nb, 4, 128), jnp.float32),
        ]
        pool_geoms = tuple(
            rs.PoolGeometry(
                shape=s, dtype=jnp.dtype(d).name, itemsize=jnp.dtype(d).itemsize
            )
            for s, d in geoms
        )
        layout = rs.StagingLayout(
            num_blocks=nb,
            rows=10,
            pools=pool_geoms,
            dma=True,
            wide_pages=True,
            contiguous_leftover=True,
        )
        rng = np.random.default_rng(7)
        src_pools = []
        for s, d in geoms:
            if jnp.dtype(d).itemsize == 4:
                raw = rng.integers(0, 2**32, size=s, dtype=np.uint32).view(np.float32)
                src_pools.append(jnp.asarray(raw))
            else:
                src_pools.append(
                    jnp.asarray(rng.integers(0, 256, size=s, dtype=np.uint8))
                )

        pack_fn, unpack_fn = rs.make_dma_programs(layout, interpret=True)
        pad_block, pad_row = 9, 9
        for n_valid in (0, 1, 2, 3, 5, 8):
            real_blocks = list(range(n_valid))
            real_rows = list(range(n_valid))
            blocks = jnp.asarray(
                real_blocks + [pad_block] * (8 - n_valid), dtype=jnp.int32
            )
            rows = jnp.asarray(real_rows + [pad_row] * (8 - n_valid), dtype=jnp.int32)
            valid = jnp.asarray([n_valid], dtype=jnp.int32)

            init_staging = jnp.zeros(layout.staging_shape, jnp.int8)
            init_staging = init_staging.at[pad_row].set(jnp.int8(0x5A))
            staging = pack_fn(init_staging, src_pools, blocks, rows, valid)
            if n_valid < 8:
                # Padded tail slot must not touch pad_row.
                self.assertTrue(
                    np.all(np.asarray(staging[pad_row]) == np.int8(0x5A)),
                    f"pack touched padded row for n_valid={n_valid}",
                )

            dst_pools = []
            for p in src_pools:
                z = jnp.zeros_like(p)
                sentinel = (
                    jnp.float32(3.25) if p.dtype == jnp.float32 else jnp.uint8(0xA5)
                )
                dst_pools.append(z.at[pad_block].set(sentinel))
            out = unpack_fn(dst_pools, staging, rows, blocks, valid)
            for k, (src, dst) in enumerate(zip(src_pools, out)):
                sb = np.asarray(jax.lax.bitcast_convert_type(src, jnp.uint8))
                db = np.asarray(jax.lax.bitcast_convert_type(dst, jnp.uint8))
                for b in real_blocks:
                    self.assertTrue(
                        np.array_equal(db[b], sb[b]),
                        f"n_valid={n_valid} pool={k} block={b}",
                    )
                if n_valid < 8:
                    want_pad = np.asarray(
                        jax.lax.bitcast_convert_type(dst_pools[k][pad_block], jnp.uint8)
                    )
                    self.assertTrue(
                        np.array_equal(db[pad_block], want_pad),
                        f"unpack touched padded block for n_valid={n_valid} pool={k}",
                    )

    def test_contiguous_leftover_dma_minimax_plan_and_roundtrip(self):
        """Contiguous leftover DMAs cut MiniMax M3's plan from 500 -> 248 DMAs
        with identical row units and bit-exact pack/unpack round-trip."""
        mm3_pools = (
            tuple(rs.PoolGeometry((16, 16, 4, 1024), "uint8", 1) for _ in range(60))
            + tuple(rs.PoolGeometry((16, 17, 4, 128), "uint8", 1) for _ in range(60))
            + tuple(rs.PoolGeometry((16, 8, 128), "float32", 4) for _ in range(60))
            + tuple(
                rs.PoolGeometry((16, 128, 2, 4, 128), "float8_e4m3fn", 1)
                for _ in range(5)
            )
        )
        legacy = rs.StagingLayout(
            num_blocks=16,
            rows=8,
            pools=mm3_pools,
            dma=True,
            wide_pages=True,
            contiguous_leftover=False,
        )
        contig = rs.StagingLayout(
            num_blocks=16,
            rows=8,
            pools=mm3_pools,
            dma=True,
            wide_pages=True,
            contiguous_leftover=True,
        )
        self.assertIsNotNone(legacy.dma_plan)
        self.assertIsNotNone(contig.dma_plan)
        assert legacy.dma_plan is not None and contig.dma_plan is not None
        self.assertEqual(len(legacy.dma_plan), 500)
        self.assertEqual(len(contig.dma_plan), 248)
        legacy_units = max(c.unit + c.units for c in legacy.dma_plan)
        contig_units = max(c.unit + c.units for c in contig.dma_plan)
        self.assertEqual(legacy_units, 2615)
        self.assertEqual(contig_units, 2615)
        self.assertNotEqual(legacy.signature(), contig.signature())

        # Bit-exact interpret-mode round-trip covering divisible (16),
        # non-divisible (7), half-width (6), and f32 (8) leftovers.
        nb = 4
        geoms = [
            ((nb, 4, 4, 1024), jnp.uint8),
            ((nb, 8, 2, 4, 128), jnp.float8_e4m3fn),
            ((nb, 8, 2, 4, 128), jnp.float8_e4m3fn),
            ((nb, 8, 2, 4, 128), jnp.float8_e4m3fn),
            ((nb, 8, 2, 4, 128), jnp.float8_e4m3fn),
            ((nb, 8, 2, 4, 128), jnp.float8_e4m3fn),
            ((nb, 7, 4, 128), jnp.uint8),
            ((nb, 6, 4, 256), jnp.int8),
            ((nb, 8, 128), jnp.float32),
        ]
        pool_geoms = tuple(
            rs.PoolGeometry(
                shape=s, dtype=jnp.dtype(d).name, itemsize=jnp.dtype(d).itemsize
            )
            for s, d in geoms
        )
        l_off = rs.StagingLayout(
            num_blocks=nb,
            rows=4,
            pools=pool_geoms,
            dma=True,
            wide_pages=True,
            contiguous_leftover=False,
        )
        l_on = rs.StagingLayout(
            num_blocks=nb,
            rows=4,
            pools=pool_geoms,
            dma=True,
            wide_pages=True,
            contiguous_leftover=True,
        )
        assert l_off.dma_plan is not None and l_on.dma_plan is not None
        self.assertLess(len(l_on.dma_plan), len(l_off.dma_plan))
        self.assertLessEqual(
            max(c.unit + c.units for c in l_on.dma_plan),
            max(c.unit + c.units for c in l_off.dma_plan),
        )
        rng = np.random.default_rng(11)
        pools = []
        for s, d in geoms:
            if jnp.dtype(d).itemsize == 4:
                raw = rng.integers(0, 2**32, size=s, dtype=np.uint32).view(np.float32)
                pools.append(jnp.asarray(raw))
            else:
                arr = jnp.asarray(rng.integers(0, 256, size=s, dtype=np.uint8))
                pools.append(
                    jax.lax.bitcast_convert_type(arr, d) if d != jnp.uint8 else arr
                )
        pack_fn, unpack_fn = rs.make_dma_programs(l_on, interpret=True)
        blocks = jnp.asarray([3, 1, 0, 0, 0, 0, 0, 0], jnp.int32)
        rows = jnp.asarray([2, 0, 1, 1, 1, 1, 1, 1], jnp.int32)
        valid = jnp.asarray([3], jnp.int32)
        staging = pack_fn(
            jnp.zeros(l_on.staging_shape, jnp.int8), pools, blocks, rows, valid
        )
        out = unpack_fn(
            [jnp.zeros_like(p) for p in pools], staging, rows, blocks, valid
        )
        for k, (src, dst) in enumerate(zip(pools, out)):
            sb = np.asarray(jax.lax.bitcast_convert_type(src, jnp.uint8))
            db = np.asarray(jax.lax.bitcast_convert_type(dst, jnp.uint8))
            for b in range(nb):
                want = sb[b] if b in (3, 1, 0) else np.zeros_like(sb[b])
                self.assertTrue(np.array_equal(db[b], want), f"pool={k} block={b}")

    def test_staging_buffer_passes_num_valid_to_five_arg_programs(self):
        """StagingBuffer passes cached device num_valid tensors to DMA
        programs across pack, unpack, and precompile."""
        seen_pack: list[tuple[int, int, torch.Tensor]] = []
        seen_unpack: list[tuple[int, int, torch.Tensor]] = []

        def spy_five_arg(_layout):
            def run_pack(staging, pools, blocks, rows, num_valid):
                seen_pack.append(
                    (int(blocks.shape[0]), int(num_valid.item()), num_valid)
                )

            def run_unpack(pools, staging, rows, blocks, num_valid):
                seen_unpack.append(
                    (int(rows.shape[0]), int(num_valid.item()), num_valid)
                )

            return run_pack, run_unpack

        pool = torch.zeros((16, 4, 4, 512), dtype=torch.uint8)
        buf = rs.StagingBuffer(
            [pool],
            num_blocks=16,
            rows=16,
            device=torch.device("cpu"),
            programs=spy_five_arg,
            dma=True,
            wide=True,
        )
        buf.pack([1, 2, 3], [0, 1, 2])
        buf.pack([4, 5, 6], [3, 4, 5])
        buf.unpack([0, 1, 2, 3, 4, 5, 6, 7, 8], [0, 1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual([(b, v) for b, v, _ in seen_pack], [(8, 3), (8, 3)])
        # Repeated count reuses the exact cached device tensor (zero per-call H2D).
        self.assertIs(seen_pack[0][2], seen_pack[1][2])
        self.assertEqual([(r, v) for r, v, _ in seen_unpack], [(32, 9)])
        seen_pack.clear()
        seen_unpack.clear()
        orig_to = torch.Tensor.to
        non_blocking_flags: list[bool] = []

        def spy_to(tensor_self, *args, **kwargs):
            if tensor_self.dtype == torch.int32 and tuple(tensor_self.shape) == (1,):
                non_blocking_flags.append(bool(kwargs.get("non_blocking", False)))
            return orig_to(tensor_self, *args, **kwargs)

        with unittest.mock.patch.object(torch.Tensor, "to", spy_to):
            buf.precompile(max_pairs=16)
        self.assertEqual([(b, v) for b, v, _ in seen_pack], [(8, 8), (32, 16)])
        self.assertEqual([(r, v) for r, v, _ in seen_unpack], [(8, 8), (32, 16)])
        self.assertIs(seen_pack[0][2], seen_unpack[0][2])
        # precompile pre-populates all counts 1..16 via blocking uploads.
        self.assertTrue(set(range(1, 17)).issubset(buf._valid_count_tensors))
        self.assertTrue(non_blocking_flags and not any(non_blocking_flags))
        cached_five = buf._valid_count_tensors[5]
        seen_pack.clear()
        buf.pack([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
        self.assertIs(seen_pack[0][2], cached_five)


class TestStagingHelpers(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(rs.parse_staging_blocks({}), 0)
        self.assertEqual(rs.parse_staging_blocks({"staging_blocks": 128}), 128)
        self.assertEqual(rs.parse_staging_blocks({"staging_blocks": "64"}), 64)
        for bad in (-1, "x", True, 1.5, "1.5"):
            with self.assertRaises(ValueError):
                rs.parse_staging_blocks({"staging_blocks": bad})

    def test_buckets(self):
        self.assertEqual(rs.bucket_len(1), 8)
        self.assertEqual(rs.bucket_len(9), 32)
        self.assertEqual(rs.bucket_lengths(100), [8, 32, 128])
        self.assertEqual(
            rs.pad_pairs([4, 5], [1, 2]), ([4, 5] + [4] * 6, [1, 2] + [1] * 6)
        )

    def test_max_staging_chunk_pairs(self):
        # Typical multi-pool row (~5.11 MiB): 128 rows = ~654 MiB <= 1 GiB.
        self.assertEqual(rs.max_staging_chunk_pairs(5_357_568), 128)
        # Exact 1 GiB / 128 boundary stays at 128; one align step above drops to 32.
        self.assertEqual(rs.max_staging_chunk_pairs(8 << 20), 128)
        self.assertEqual(rs.max_staging_chunk_pairs((8 << 20) + 4096), 32)
        # Even if STAGING_MAX_CHUNK_PAIRS is raised above 128, ~5.11 MiB rows
        # are still bounded by the 1 GiB / int32 bucket ceiling (never 512).
        with patch.object(rs, "STAGING_MAX_CHUNK_PAIRS", 256):
            self.assertEqual(rs.max_staging_chunk_pairs(5_357_568), 128)
        # Even if both soft budgets are raised above INT32_MAX, the hard int32
        # clamp still caps ~5.11 MiB rows at bucket 128 (never 512).
        with (
            patch.object(rs, "STAGING_MAX_CHUNK_PAIRS", 512),
            patch.object(rs, "STAGING_MAX_INTERMEDIATE_BYTES", 4 << 30),
        ):
            self.assertEqual(rs.max_staging_chunk_pairs(5_357_568), 128)
        # Larger rows step down to the largest power-of-4 bucket within budget.
        self.assertEqual(rs.max_staging_chunk_pairs(10 << 20), 32)
        self.assertEqual(rs.max_staging_chunk_pairs(50 << 20), 8)
        # Between 1 GiB / 8 and INT32_MAX / 8 floors at minimum bucket (8).
        self.assertEqual(rs.max_staging_chunk_pairs(150 << 20), 8)
        # Even minimum bucket exceeding INT32_MAX fails fast.
        with self.assertRaises(ValueError):
            rs.max_staging_chunk_pairs(300 << 20)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                rs.max_staging_chunk_pairs(bad)

    def test_rows_never_double_allocated(self):
        rows = rs.StagingRows(4)
        a = rows.take(3)
        self.assertIsNone(rows.take(2))
        b = rows.take(1)
        self.assertEqual(sorted(a + b), [0, 1, 2, 3])
        rows.give(a)
        with self.assertRaises(AssertionError):
            rows.give(a)


def _torch_programs(layout):
    """Stand-in for the torch_tpu programs: the same JAX functions, run on
    CPU over byte views of the torch tensors, written back in place."""

    def to_jax(t: torch.Tensor):
        name = str(t.dtype).removeprefix("torch.")
        dtype = getattr(ml_dtypes, name, None) or np.dtype(name)
        raw = t.contiguous().view(torch.uint8).numpy()
        return jnp.asarray(raw.view(dtype).reshape(t.shape))

    def write_back(t: torch.Tensor, arr) -> None:
        raw = np.array(arr).view(np.uint8).reshape(t.view(torch.uint8).shape)
        t.view(torch.uint8).copy_(torch.from_numpy(raw))

    pack_fn = rs.make_pack_fn(layout)
    unpack_fn = rs.make_unpack_fn(layout)

    def run_pack(staging, pools, blocks, rows):
        new = pack_fn(
            to_jax(staging),
            [to_jax(p) for p in pools],
            jnp.asarray(blocks.numpy()),
            jnp.asarray(rows.numpy()),
        )
        write_back(staging, new)

    def run_unpack(pools, staging, rows, blocks):
        new = unpack_fn(
            [to_jax(p) for p in pools],
            to_jax(staging),
            jnp.asarray(rows.numpy()),
            jnp.asarray(blocks.numpy()),
        )
        for p, n in zip(pools, new):
            write_back(p, n)

    return run_pack, run_unpack


class TestStagingBuffer(unittest.TestCase):
    def _pools(self, seed):
        g = torch.Generator().manual_seed(seed)
        shapes = [
            ((NUM_BLOCKS, 9, 4, 256), torch.uint8),
            ((NUM_BLOCKS, 16, 4, 512), torch.float8_e4m3fn),
            ((NUM_BLOCKS, 64, 128), torch.bfloat16),
            ((NUM_BLOCKS * 2, 32, 2, 1, 128), torch.float8_e4m3fn),
        ]
        out = []
        for shape, dtype in shapes:
            n = int(np.prod(shape)) * torch.empty(0, dtype=dtype).element_size()
            raw = torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g)
            out.append(raw.view(dtype).reshape(shape))
        return out

    def test_pack_unpack_moves_exact_pages(self):
        src = self._pools(0)
        buf = rs.StagingBuffer(
            src,
            num_blocks=NUM_BLOCKS,
            rows=16,
            device=torch.device("cpu"),
            programs=_torch_programs,
        )
        self.assertEqual(buf.tensor.shape, buf.layout.staging_shape)
        buf.pack([4, 9, 2], [10, 0, 5])
        # Another engine's pools receive the rows (Raiden moved the bytes).
        dst = self._pools(1)
        before = [p.clone() for p in dst]
        other = rs.StagingBuffer(
            dst,
            num_blocks=NUM_BLOCKS,
            rows=16,
            device=torch.device("cpu"),
            programs=_torch_programs,
        )
        other.tensor.copy_(buf.tensor)
        other.unpack([10, 0, 5], [1, 6, 11])
        for s, d, b in zip(src, dst, before):
            split = s.shape[0] // NUM_BLOCKS
            for sb, db in ((4, 1), (9, 6), (2, 11)):
                self.assertTrue(
                    torch.equal(
                        d[db * split : (db + 1) * split].view(torch.uint8),
                        s[sb * split : (sb + 1) * split].view(torch.uint8),
                    )
                )
            for blk in set(range(NUM_BLOCKS)) - {1, 6, 11}:
                self.assertTrue(
                    torch.equal(
                        d[blk * split : (blk + 1) * split].view(torch.uint8),
                        b[blk * split : (blk + 1) * split].view(torch.uint8),
                    )
                )

    def test_precompile_changes_nothing(self):
        pools = self._pools(0)
        before = [p.clone() for p in pools]
        calls = []

        def programs(layout):
            run_pack, run_unpack = _torch_programs(layout)

            def pack(staging, p, blocks, rows):
                calls.append(("pack", blocks.numel()))
                run_pack(staging, p, blocks, rows)

            def unpack(p, staging, rows, blocks):
                calls.append(("unpack", rows.numel()))
                run_unpack(p, staging, rows, blocks)

            return pack, unpack

        buf = rs.StagingBuffer(
            pools,
            num_blocks=NUM_BLOCKS,
            rows=40,
            device=torch.device("cpu"),
            programs=programs,
        )
        buf.precompile()
        self.assertEqual(
            calls,
            [
                ("pack", 8),
                ("unpack", 8),
                ("pack", 32),
                ("unpack", 32),
                ("pack", 128),
                ("unpack", 128),
            ],
        )
        for p, b in zip(pools, before):
            self.assertTrue(torch.equal(p.view(torch.uint8), b.view(torch.uint8)))

    def _small_pools(self, num_blocks: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        shapes = [
            ((num_blocks, 4, 128), torch.uint8),
            ((num_blocks, 2, 128), torch.bfloat16),
        ]
        out = []
        for shape, dtype in shapes:
            n = int(np.prod(shape)) * torch.empty(0, dtype=dtype).element_size()
            raw = torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g)
            out.append(raw.view(dtype).reshape(shape))
        return out

    def test_rows_256_precompile_and_chunked_pack_unpack_never_exceed_128(self):
        num_blocks = 260
        src = self._small_pools(num_blocks, seed=10)
        dst = self._small_pools(num_blocks, seed=11)
        before_dst = [p.clone() for p in dst]
        pack_calls: list[int] = []
        unpack_calls: list[int] = []

        def tracking_programs(layout):
            run_pack, run_unpack = _torch_programs(layout)

            def pack(staging, p, blocks, rows):
                pack_calls.append(blocks.numel())
                run_pack(staging, p, blocks, rows)

            def unpack(p, staging, rows, blocks):
                unpack_calls.append(rows.numel())
                run_unpack(p, staging, rows, blocks)

            return pack, unpack

        buf = rs.StagingBuffer(
            src,
            num_blocks=num_blocks,
            rows=256,
            device=torch.device("cpu"),
            programs=tracking_programs,
        )
        # Precompile with rows=256 must cap at bucket 128 (never compile 512).
        buf.precompile()
        self.assertEqual(pack_calls, [8, 32, 128])
        self.assertEqual(unpack_calls, [8, 32, 128])

        # Explicit max_pairs=256 is also capped at max_chunk_pairs (128).
        pack_calls.clear()
        unpack_calls.clear()
        buf.precompile(max_pairs=256)
        self.assertEqual(pack_calls, [8, 32, 128])
        self.assertEqual(unpack_calls, [8, 32, 128])

        # Packing and unpacking 192 pairs (> 128) chunks into <= 128-pair calls
        # and transfers every block bit-identically.
        pack_calls.clear()
        unpack_calls.clear()
        src_blocks = list(range(10, 202))
        staging_rows = list(reversed(range(30, 222)))
        dst_blocks = list(range(50, 242))
        buf.pack(src_blocks, staging_rows)
        self.assertEqual(pack_calls, [128, 128])

        other = rs.StagingBuffer(
            dst,
            num_blocks=num_blocks,
            rows=256,
            device=torch.device("cpu"),
            programs=tracking_programs,
        )
        other.tensor.copy_(buf.tensor)
        other.unpack(staging_rows, dst_blocks)
        self.assertEqual(unpack_calls, [128, 128])

        for s, d, b in zip(src, dst, before_dst):
            for sb, db in zip(src_blocks, dst_blocks):
                self.assertTrue(
                    torch.equal(d[db].view(torch.uint8), s[sb].view(torch.uint8))
                )
            for blk in set(range(num_blocks)) - set(dst_blocks):
                self.assertTrue(
                    torch.equal(d[blk].view(torch.uint8), b[blk].view(torch.uint8))
                )

    def test_byte_budget_caps_precompile_and_runtime_chunks(self):
        num_blocks = 24
        src = self._small_pools(num_blocks, seed=20)
        dst = self._small_pools(num_blocks, seed=21)
        calls: list[tuple[str, int]] = []

        def tracking_programs(layout):
            run_pack, run_unpack = _torch_programs(layout)

            def pack(staging, p, blocks, rows):
                calls.append(("pack", blocks.numel()))
                run_pack(staging, p, blocks, rows)

            def unpack(p, staging, rows, blocks):
                calls.append(("unpack", rows.numel()))
                run_unpack(p, staging, rows, blocks)

            return pack, unpack

        # Set byte budget so 8 rows fit but 32 rows exceed budget.
        layout = rs.layout_from_tensors(src, num_blocks, rows=20)
        budget = layout.row_bytes * 16
        with patch.object(rs, "STAGING_MAX_INTERMEDIATE_BYTES", budget):
            buf = rs.StagingBuffer(
                src,
                num_blocks=num_blocks,
                rows=20,
                device=torch.device("cpu"),
                programs=tracking_programs,
            )
            other = rs.StagingBuffer(
                dst,
                num_blocks=num_blocks,
                rows=20,
                device=torch.device("cpu"),
                programs=tracking_programs,
            )
        self.assertEqual(buf.max_chunk_pairs, 8)
        buf.precompile()
        self.assertEqual(calls, [("pack", 8), ("unpack", 8)])

        calls.clear()
        src_blocks = list(range(14))
        staging_rows = list(range(2, 16))
        dst_blocks = list(range(6, 20))
        buf.pack(src_blocks, staging_rows)
        other.tensor.copy_(buf.tensor)
        other.unpack(staging_rows, dst_blocks)
        self.assertEqual(
            calls, [("pack", 8), ("pack", 8), ("unpack", 8), ("unpack", 8)]
        )
        for s, d in zip(src, dst):
            for sb, db in zip(src_blocks, dst_blocks):
                self.assertTrue(
                    torch.equal(d[db].view(torch.uint8), s[sb].view(torch.uint8))
                )

    def test_pack_unpack_validation_and_cross_chunk_duplicates(self):
        num_blocks = 160
        pools = self._small_pools(num_blocks, seed=30)
        invoked = []

        def spy_programs(layout):
            def pack(*args):
                invoked.append("pack")

            def unpack(*args):
                invoked.append("unpack")

            return pack, unpack

        buf = rs.StagingBuffer(
            pools,
            num_blocks=num_blocks,
            rows=160,
            device=torch.device("cpu"),
            programs=spy_programs,
        )
        with self.assertRaises(ValueError):
            buf.pack([], [0])
        with self.assertRaises(ValueError):
            buf.pack([0, 1], [0])
        with self.assertRaises(ValueError):
            buf.unpack([0], [])
        with self.assertRaises(ValueError):
            buf.unpack([0, 1], [0])
        # Duplicate target across chunk boundary (index 0 and index 130).
        dup_rows = list(range(131))
        dup_rows[130] = 0
        with self.assertRaises(ValueError):
            buf.pack(list(range(131)), dup_rows)
        dup_blocks = list(range(131))
        dup_blocks[130] = 0
        with self.assertRaises(ValueError):
            buf.unpack(list(range(131)), dup_blocks)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                buf.precompile(max_pairs=bad)
        self.assertEqual(invoked, [])


# -- scheduler side ------------------------------------------------------------


def _staged(store=None, rows=4, num_workers=2):
    store = store or FakeKVCacheStore()
    manager = make_manager(store, device_block_size_factor=1, num_blocks=64)
    return store, manager, rs.StagedTransferScheduler(manager, rows, num_workers)


def _step(staged):
    out = rs.StagedStepOutput()
    staged.step(out)
    return out


class TestStagedLoads(unittest.TestCase):
    def _prepared(self, store, manager, n):
        keys = [_key(i) for i in range(n)]
        for k in keys:
            seed_host_entries(store, k, 1)
        spec = manager.prepare_load(keys, SimpleNamespace(req_id="r"))
        return keys, spec

    def test_load_uses_rows_unpacks_on_finish_frees_after_all_acks(self):
        store, manager, staged = _staged(rows=4)
        keys, spec = self._prepared(store, manager, 2)
        staged.add_load_job(7, keys, [30, 31], "r", pinned=spec.pinned)
        out = _step(staged)
        (load,) = store.calls_named("load")
        rows = load.args[1]
        self.assertEqual(sorted(rows), sorted(set(rows)))
        self.assertTrue(all(0 <= r < 4 for r in rows))
        self.assertEqual(out.unpacks, {})
        self.assertEqual(out.finished_load_jobs, {})

        store.complete_load(load.args[0])
        out = _step(staged)
        ((part_id, (unpack_rows, blocks)),) = out.unpacks.items()
        self.assertEqual((unpack_rows, blocks), (rows, [30, 31]))
        self.assertEqual(out.finished_load_jobs, {7: "r"})
        self.assertEqual(out.failed_load_req_ids, set())
        self.assertEqual(staged.rows.num_free, 2)
        staged.on_unpacked({part_id: 1})
        self.assertEqual(staged.rows.num_free, 2)
        staged.on_unpacked({part_id: 1})
        self.assertEqual(staged.rows.num_free, 4)
        self.assertEqual(store.pinned_hashes(), {})
        self.assertFalse(staged.has_pending_work())

    def test_long_load_runs_in_parts_and_finishes_once(self):
        store, manager, staged = _staged(rows=4)  # parts of 2
        keys, spec = self._prepared(store, manager, 5)
        staged.add_load_job(1, keys, [10, 11, 12, 13, 14], "r")
        _step(staged)
        loads = store.calls_named("load")
        self.assertEqual([len(c.args[0]) for c in loads], [2, 2])
        finished = {}
        unpacked = {}
        for _ in range(6):
            for c in store.calls_named("load"):
                if any(h in store._loading for h in c.args[0]):
                    store.complete_load(c.args[0])
            out = _step(staged)
            finished.update(out.finished_load_jobs)
            for pid, (rows, blocks) in out.unpacks.items():
                unpacked[pid] = blocks
                staged.on_unpacked({pid: 2})
        self.assertEqual(finished, {1: "r"})
        self.assertEqual(
            sorted(b for v in unpacked.values() for b in v), [10, 11, 12, 13, 14]
        )
        self.assertEqual(staged.rows.num_free, 4)
        self.assertEqual(store.pinned_hashes(), {})

    def test_failed_part_frees_rows_and_abandons_queued_parts(self):
        store, manager, staged = _staged(rows=2)  # parts of 1
        keys, spec = self._prepared(store, manager, 4)
        staged.add_load_job(1, keys, [10, 11, 12, 13], "r")
        _step(staged)
        loads = store.calls_named("load")
        self.assertEqual(len(loads), 2)
        store.complete_load(loads[0].args[0], success=False)
        store.complete_load(loads[1].args[0])
        out = _step(staged)
        self.assertEqual(out.finished_load_jobs, {1: "r"})
        self.assertEqual(out.failed_load_req_ids, {"r"})
        self.assertEqual(out.unpacks, {})
        self.assertEqual(staged.rows.num_free, 2)
        # The queued parts never launched and hold no pins.
        self.assertEqual(len(store.calls_named("load")), 2)
        self.assertEqual(store.pinned_hashes(), {})

    def test_unpinned_load_fails_without_rows(self):
        store, manager, staged = _staged(rows=2)
        staged.add_load_job(3, [_key(1)], [9], "r", pinned=False)
        out = _step(staged)
        self.assertEqual(out.finished_load_jobs, {3: "r"})
        self.assertEqual(out.failed_load_req_ids, {"r"})
        self.assertEqual(store.calls_named("load"), [])
        self.assertEqual(staged.rows.num_free, 2)

    def test_remote_part_reads_into_rows(self):
        store, manager, staged = _staged(rows=4)
        key = _key(5)
        (h,) = sub_hashes(key, 1)
        store.storage_entries.add(h)
        manager.lookup(key, SimpleNamespace(req_id="r"))
        spec = manager.prepare_load([key], SimpleNamespace(req_id="r"))
        staged.add_load_job(2, [key], [20], "r", pinned=spec.pinned)
        _step(staged)
        (read,) = store.calls_named("read_remote")
        self.assertTrue(0 <= read.args[2][0] < 4)
        store.complete_remote_read([h])
        out = _step(staged)
        self.assertEqual(list(out.unpacks.values()), [(read.args[2], [20])])


class TestStagedStores(unittest.TestCase):
    def test_store_packs_then_saves_rows_after_all_fences(self):
        store, manager, staged = _staged(rows=4)
        keys = [_key(1), _key(2)]
        manager.prepare_store(keys, SimpleNamespace(req_id="r"))
        staged.add_store_job(5, keys, [40, 41])
        out = _step(staged)
        ((part_id, (blocks, rows)),) = out.packs.items()
        self.assertEqual(blocks, [40, 41])
        self.assertEqual(store.calls_named("insert"), [])
        staged.on_fenced({part_id: 1})
        self.assertEqual(store.calls_named("insert"), [])
        staged.on_fenced({part_id: 1})
        (insert,) = store.calls_named("insert")
        self.assertEqual([s.device_block_id for s in insert.args[1]], rows)
        (save,) = store.calls_named("save")
        store.complete_save(save.args[0])
        out = _step(staged)
        self.assertEqual(out.finished_store_job_ids, [5])
        self.assertEqual(staged.rows.num_free, 4)

    def test_loads_take_rows_before_stores(self):
        store, manager, staged = _staged(rows=2)
        staged.add_store_job(5, [_key(1)], [40])
        key = _key(9)
        seed_host_entries(store, key, 1)
        manager.prepare_load([key], SimpleNamespace(req_id="r"))
        staged.add_load_job(6, [key], [50], "r")
        out = _step(staged)
        self.assertEqual(len(store.calls_named("load")), 1)
        self.assertEqual(len(out.packs), 1)
        self.assertEqual(staged.rows.num_free, 0)

    def test_flush_cancels_unlaunched_and_never_drains_launched(self):
        store, manager, staged = _staged(rows=2)  # parts of 1
        keys = [_key(i) for i in range(3)]
        manager.prepare_store(keys, SimpleNamespace(req_id="r"))
        staged.add_store_job(5, keys, [40, 41, 42])
        out = _step(staged)
        (p_launch, p_fence) = sorted(out.packs)
        staged.on_fenced({p_launch: 2})
        self.assertEqual(len(store.calls_named("save")), 1)
        # Part 3 is still queued (no rows); part 2 is fencing.
        with patch.object(manager, "drain_jobs") as drain:
            out = rs.StagedStepOutput()
            staged.flush({5}, out)
        drain.assert_not_called()
        self.assertEqual(out.finished_store_job_ids, [])
        self.assertNotIn(keys[1], manager._inflight_store_keys)
        self.assertNotIn(keys[2], manager._inflight_store_keys)
        # The fencing part's rows return only once its pack retired everywhere.
        self.assertEqual(staged.rows.num_free, 0)
        staged.on_fenced({p_fence: 2})
        self.assertEqual(staged.rows.num_free, 1)
        self.assertEqual(len(store.calls_named("save")), 1)
        # The launched save completes normally, then the job is finished.
        (save,) = store.calls_named("save")
        store.complete_save(save.args[0])
        out = _step(staged)
        self.assertEqual(out.finished_store_job_ids, [5])
        self.assertEqual(staged.rows.num_free, 2)

    def test_rescue_flush_keeps_parts_without_reallocated_blocks(self):
        """TPU_RAIDEN_STAGED_RESCUE: a flush names the whole job; only the
        part holding a reallocated block is affected, and with free rows it
        packs before the forward instead of being cancelled."""
        store, manager, staged = _staged(rows=4)  # parts of 2
        keys = [_key(i) for i in range(6)]
        manager.prepare_store(keys, SimpleNamespace(req_id="r"))
        staged.rows.take(2)  # a load holds 2 rows
        staged.add_store_job(5, keys, [40, 41, 42, 43, 44, 45])
        out = rs.StagedStepOutput()
        staged.flush({5}, out, reallocated={44})
        # Part [44, 45] took the 2 free rows as an urgent pack; [40, 41] and
        # [42, 43] stay queued; nothing is cancelled.
        ((pid, (blocks, rows)),) = out.urgent_packs.items()
        self.assertEqual(blocks, [44, 45])
        self.assertEqual(len(rows), 2)
        self.assertEqual(out.finished_store_job_ids, [])
        for k in keys:
            self.assertIn(k, manager._inflight_store_keys)
        self.assertEqual(staged.stats["store_rescued_urgent_parts"], 1)
        self.assertEqual(staged.stats["store_kept_queued_parts"], 2)
        # The urgent part saves from its rows once every rank fenced it.
        staged.on_fenced({pid: 2})
        (insert,) = store.calls_named("insert")
        self.assertEqual([s.device_block_id for s in insert.args[1]], rows)

    def test_rescue_flush_cancels_reallocated_part_without_rows(self):
        store, manager, staged = _staged(rows=4)
        keys = [_key(i) for i in range(4)]
        manager.prepare_store(keys, SimpleNamespace(req_id="r"))
        staged.rows.take(4)  # loads hold every row
        staged.add_store_job(5, keys, [40, 41, 42, 43])
        out = rs.StagedStepOutput()
        staged.flush({5}, out, reallocated={41})
        self.assertEqual(out.urgent_packs, {})
        self.assertNotIn(keys[0], manager._inflight_store_keys)
        self.assertNotIn(keys[1], manager._inflight_store_keys)
        self.assertIn(keys[2], manager._inflight_store_keys)
        self.assertEqual(staged.stats["store_cancelled_queued_parts"], 1)
        # The kept part packs once rows come back.
        staged.rows.give(staged.rows._taken.copy())
        out = _step(staged)
        ((pid, (blocks, _)),) = out.packs.items()
        self.assertEqual(blocks, [42, 43])

    def test_rescue_flush_keeps_packed_part(self):
        """A part packed in an earlier step keeps its save: its rows were
        filled before this step's forward can overwrite the blocks."""
        store, manager, staged = _staged(rows=2)
        keys = [_key(1)]
        manager.prepare_store(keys, SimpleNamespace(req_id="r"))
        staged.add_store_job(5, keys, [40])
        out = _step(staged)
        ((pid, _),) = out.packs.items()
        out = rs.StagedStepOutput()
        staged.flush({5}, out, reallocated={40})
        self.assertEqual(staged.stats["store_rescued_packed_parts"], 1)
        self.assertEqual(staged.stats["store_cancelled_parts"], 0)
        staged.on_fenced({pid: 2})
        (save,) = store.calls_named("save")
        store.complete_save(save.args[0])
        out = _step(staged)
        self.assertEqual(out.finished_store_job_ids, [5])
        self.assertEqual(staged.rows.num_free, 2)

    def test_store_reserve_leaves_rows_for_stores(self):
        store = FakeKVCacheStore()
        manager = make_manager(store, device_block_size_factor=1, num_blocks=64)
        staged = rs.StagedTransferScheduler(manager, 4, 2, store_reserve=1)
        self.assertEqual(staged.store_reserve, 1)
        keys = [_key(10 + i) for i in range(4)]
        for k in keys:
            seed_host_entries(store, k, 1)
        manager.prepare_load(keys, SimpleNamespace(req_id="r"))
        staged.add_load_job(6, keys, [50, 51, 52, 53], "r")  # parts of 2
        manager.prepare_store([_key(1)], SimpleNamespace(req_id="w"))
        staged.add_store_job(5, [_key(1)], [40])
        out = _step(staged)
        # One load part (2 rows) fits with 1 row reserved; the second does
        # not, and queued stores still wait behind it (loads first).
        self.assertEqual(len(store.calls_named("load")), 1)
        self.assertEqual(staged.rows.num_free, 2)
        self.assertEqual(out.packs, {})
        # A rescue finds the reserved rows even while a load waits.
        out = rs.StagedStepOutput()
        staged.flush({5}, out, reallocated={40})
        self.assertEqual(len(out.urgent_packs), 1)
        # The reserve never blocks a full load part on an idle pool.
        clamped = rs.StagedTransferScheduler(manager, 4, 2, store_reserve=9)
        self.assertEqual(clamped.store_reserve, 2)

    def test_rescue_split_packs_only_reallocated_blocks(self):
        """TPU_RAIDEN_STAGED_RESCUE_SPLIT: only the reallocated blocks of a
        queued part pack before the forward; the rest stays queued."""
        store = FakeKVCacheStore()
        manager = make_manager(store, device_block_size_factor=1, num_blocks=64)
        staged = rs.StagedTransferScheduler(manager, 8, 2, rescue_split=True)
        keys = [_key(i) for i in range(4)]  # one part of 4
        manager.prepare_store(keys, SimpleNamespace(req_id="r"))
        taken = staged.rows.take(7)  # loads hold 7 of 8 rows: the part cannot fit
        staged.add_store_job(5, keys, [40, 41, 42, 43])
        out = rs.StagedStepOutput()
        staged.flush({5}, out, reallocated={43})
        ((pid, (blocks, rows)),) = out.urgent_packs.items()
        self.assertEqual(blocks, [43])
        self.assertEqual(len(rows), 1)
        self.assertEqual(out.finished_store_job_ids, [])
        for k in keys:
            self.assertIn(k, manager._inflight_store_keys)
        self.assertEqual(staged.stats["store_rescued_urgent_blocks"], 1)
        self.assertEqual(staged.stats["store_split_queued_parts"], 1)
        self.assertEqual(staged.stats["store_cancelled_queued_parts"], 0)
        # The urgent part saves from its row; the rest packs once rows return.
        staged.on_fenced({pid: 2})
        (insert,) = store.calls_named("insert")
        self.assertEqual([s.device_block_id for s in insert.args[1]], rows)
        staged.rows.give(taken)
        out = _step(staged)
        ((pid2, (blocks2, _)),) = out.packs.items()
        self.assertEqual(blocks2, [40, 41, 42])

    def test_rescue_split_cancels_only_blocks_without_rows(self):
        store = FakeKVCacheStore()
        manager = make_manager(store, device_block_size_factor=1, num_blocks=64)
        staged = rs.StagedTransferScheduler(manager, 8, 2, rescue_split=True)
        keys = [_key(i) for i in range(4)]
        manager.prepare_store(keys, SimpleNamespace(req_id="r"))
        staged.rows.take(7)
        staged.add_store_job(5, keys, [40, 41, 42, 43])
        out = rs.StagedStepOutput()
        staged.flush({5}, out, reallocated={41, 43})
        ((pid, (blocks, _)),) = out.urgent_packs.items()
        self.assertEqual(blocks, [41])
        self.assertNotIn(keys[3], manager._inflight_store_keys)
        for k in keys[:3]:
            self.assertIn(k, manager._inflight_store_keys)
        self.assertEqual(staged.stats["store_cancelled_queued_blocks"], 1)
        # A second flush of the same job leaves the urgent part alone and
        # keeps the queued remainder [40, 42] (no reallocated block).
        out = rs.StagedStepOutput()
        staged.flush({5}, out, reallocated={41})
        self.assertEqual(out.urgent_packs, {})
        self.assertEqual(staged.stats["store_kept_queued_parts"], 1)

    def test_rescue_split_whole_part_reallocated_without_rows(self):
        """Every block reallocated and no free rows: the part is cancelled and
        the job finishes, as without the split."""
        store = FakeKVCacheStore()
        manager = make_manager(store, device_block_size_factor=1, num_blocks=64)
        staged = rs.StagedTransferScheduler(manager, 4, 2, rescue_split=True)
        keys = [_key(i) for i in range(2)]
        manager.prepare_store(keys, SimpleNamespace(req_id="r"))
        staged.rows.take(4)
        staged.add_store_job(5, keys, [40, 41])
        out = rs.StagedStepOutput()
        staged.flush({5}, out, reallocated={40, 41})
        self.assertEqual(out.urgent_packs, {})
        self.assertEqual(out.finished_store_job_ids, [5])
        for k in keys:
            self.assertNotIn(k, manager._inflight_store_keys)
        self.assertFalse(staged.has_pending_work())

    def test_rescue_split_job_finishes_after_urgent_and_queued_parts(self):
        store = FakeKVCacheStore()
        manager = make_manager(store, device_block_size_factor=1, num_blocks=64)
        staged = rs.StagedTransferScheduler(manager, 8, 2, rescue_split=True)
        keys = [_key(i) for i in range(3)]
        manager.prepare_store(keys, SimpleNamespace(req_id="r"))
        taken = staged.rows.take(7)
        staged.add_store_job(5, keys, [40, 41, 42])
        out = rs.StagedStepOutput()
        staged.flush({5}, out, reallocated={40})
        ((pid, _),) = out.urgent_packs.items()
        staged.on_fenced({pid: 2})
        staged.rows.give(taken)
        out = _step(staged)
        ((pid2, _),) = out.packs.items()
        staged.on_fenced({pid2: 2})
        for save in store.calls_named("save"):
            store.complete_save(save.args[0])
        out = _step(staged)
        self.assertEqual(out.finished_store_job_ids, [5])
        self.assertEqual(staged.rows.num_free, 8)

    def test_flush_without_rescue_still_cancels_whole_job(self):
        store, manager, staged = _staged(rows=4)
        keys = [_key(i) for i in range(4)]
        manager.prepare_store(keys, SimpleNamespace(req_id="r"))
        staged.rows.take(4)
        staged.add_store_job(5, keys, [40, 41, 42, 43])
        out = rs.StagedStepOutput()
        staged.flush({5}, out)
        self.assertEqual(out.finished_store_job_ids, [5])
        for k in keys:
            self.assertNotIn(k, manager._inflight_store_keys)

    def test_store_created_and_flushed_same_step(self):
        store, manager, staged = _staged(rows=2)
        staged.add_store_job(5, [_key(1)], [40])
        out = rs.StagedStepOutput()
        staged.flush({5}, out)
        staged.step(out)
        self.assertEqual(out.finished_store_job_ids, [5])
        self.assertEqual(out.packs, {})
        self.assertEqual(staged.rows.num_free, 2)


class TestStagedConnector(unittest.TestCase):
    """The connector's staged build_connector_meta and ack routing."""

    _make_scheduler = base.TestSchedulerFenceFlow._make_scheduler
    _stock_meta = base.TestSchedulerFenceFlow._stock_meta
    _store_job = base.TestSchedulerFenceFlow._store_job
    _load_job = base.TestSchedulerFenceFlow._load_job
    _build_meta = base.TestSchedulerFenceFlow._build_meta

    def _make_staged_scheduler(self, rows=4):
        store = FakeKVCacheStore()
        manager = make_manager(store, device_block_size_factor=1, num_blocks=64)
        sched = self._make_scheduler(manager)
        sched._staged = rs.StagedTransferScheduler(manager, rows, 2)
        return store, manager, sched

    def test_meta_ships_packs_as_fences_and_unpacks_with_finish(self):
        from vllm_torchtpu.offload.raiden_connector import (
            RaidenOffloadingWorkerMetadata,
        )

        store, manager, sched = self._make_staged_scheduler()
        key = _key(3)
        seed_host_entries(store, key, 1)
        manager.prepare_load([key], SimpleNamespace(req_id="r2"))
        manager.prepare_store([_key(1)], SimpleNamespace(req_id="r1"))
        meta = self._build_meta(
            sched,
            self._stock_meta(
                store_jobs={1: self._store_job([_key(1)], [40], "r1")},
                load_jobs={2: self._load_job([key], [50], "r2")},
            ),
        )
        self.assertEqual(meta.fence_job_ids, set(meta.staging_packs))
        self.assertEqual(len(meta.staging_packs), 1)
        (load,) = store.calls_named("load")
        store.complete_load(load.args[0])
        meta = self._build_meta(sched, self._stock_meta())
        self.assertEqual(meta.finished_load_jobs, {2: "r2"})
        ((pid, (rows, blocks)),) = meta.staging_unpacks.items()
        self.assertEqual((rows, blocks), (load.args[1], [50]))
        # Worker acks reach the staging scheduler.
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
            OffloadingConnectorScheduler,
        )

        out = SimpleNamespace(
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                unpacked_jobs={pid: 2}
            )
        )
        free = sched._staged.rows.num_free
        with patch.object(OffloadingConnectorScheduler, "update_connector_output"):
            sched.update_connector_output(out)
        self.assertEqual(sched._staged.rows.num_free, free + 1)

    def test_worker_meta_aggregates_unpacked(self):
        from vllm_torchtpu.offload.raiden_connector import (
            RaidenOffloadingWorkerMetadata,
        )

        a = RaidenOffloadingWorkerMetadata(unpacked_jobs={1: 1})
        b = RaidenOffloadingWorkerMetadata(unpacked_jobs={1: 1, 2: 1})
        self.assertEqual(a.aggregate(b).unpacked_jobs, {1: 2, 2: 1})


class TestStagedWorkerConnector(unittest.TestCase):
    def _conn(self):
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

        conn = object.__new__(TPURaidenOffloadingConnector)
        conn.connector_worker = MagicMock()
        conn._fenced_jobs = {}
        conn._completed_jobs = {}
        conn._pool_sync_tensors = [MagicMock()]
        conn._pending_fences = []
        conn._unpacked_jobs = {}
        conn._pending_unpacks = []
        conn._staging = MagicMock()
        return conn

    def _meta(self, **kwargs):
        from vllm_torchtpu.offload.raiden_connector import (
            RaidenOffloadingConnectorMetadata,
        )

        return RaidenOffloadingConnectorMetadata(load_jobs={}, store_jobs={}, **kwargs)

    def test_unpack_before_echo_and_pack_before_fence(self):
        conn = self._conn()
        order = []
        conn._staging.unpack.side_effect = lambda r, b: order.append(("unpack", r, b))
        conn._staging.pack.side_effect = lambda b, r: order.append(("pack", b, r))
        conn._connector_metadata = self._meta(
            fence_job_ids={9},
            staging_packs={9: ([40], [1])},
            staging_unpacks={8: ([0, 3], [50, 51])},
            finished_load_jobs={2: "r"},
        )
        events = iter(["unpack-ev", "fence-ev"])
        with (
            patch(
                "vllm_torchtpu.offload.raiden_connector._enqueue_pool_writes",
                side_effect=lambda t: order.append("enqueue"),
            ),
            patch(
                "vllm_torchtpu.offload.raiden_connector._record_fence_event",
                side_effect=lambda: (order.append("record"), next(events))[1],
            ),
            patch(
                "vllm_torchtpu.offload.raiden_connector._event_is_retired",
                return_value=False,
            ),
        ):
            results = conn.get_transfer_results(set())
        self.assertEqual(results.finished_recving, {"r"})
        self.assertEqual(
            order,
            [
                ("unpack", [0, 3], [50, 51]),
                "enqueue",
                "record",
                "enqueue",
                ("pack", [40], [1]),
                "enqueue",
                "record",
            ],
        )
        self.assertEqual(conn._pending_unpacks, [({8}, "unpack-ev")])
        self.assertEqual(conn._unpacked_jobs, {})
        conn._connector_metadata = self._meta()
        with patch(
            "vllm_torchtpu.offload.raiden_connector._event_is_retired",
            return_value=True,
        ):
            conn.get_transfer_results(set())
        self.assertEqual(conn._unpacked_jobs, {8: 1})
        self.assertEqual(conn._fenced_jobs, {9: 1})
        meta = conn.build_connector_worker_meta()
        self.assertEqual(meta.unpacked_jobs, {8: 1})
        self.assertEqual(conn._unpacked_jobs, {})


class TestStagedNamespaceAndSpec(unittest.TestCase):
    def test_namespace_salted_only_when_staged(self):
        from vllm_torchtpu.offload.raiden_store import derive_offload_namespace

        cfg = SimpleNamespace(
            model_config=SimpleNamespace(model="m", revision=None, quantization=None),
            cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
        )
        kw = dict(
            kernel_block_size=64,
            per_block_shape={(1, 1, 8)},
            kv_dtype={torch.uint8},
            device_block_size=64,
            world_size=8,
            num_kv_cache_groups=1,
            num_kv_cache_tensors=3,
        )
        plain = derive_offload_namespace(cfg, **kw)
        self.assertEqual(plain, derive_offload_namespace(cfg, staged_rows=False, **kw))
        self.assertNotEqual(
            plain, derive_offload_namespace(cfg, staged_rows=True, **kw)
        )

    def test_spec_off_by_default_and_refused_for_single_shape(self):
        self.assertEqual(base._build_spec({}).staging_blocks, 0)
        with self.assertRaisesRegex(ValueError, "multi-shape"):
            base._build_spec({"staging_blocks": 8})


if __name__ == "__main__":
    unittest.main()


# -- HBM budget: the staging rows are reserved before the KV pool is sized -----


def _mla(page_width: int, dtype=torch.uint8):
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    return MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=page_width, dtype=dtype
    )


def _draft():
    from vllm.v1.kv_cache_interface import SlidingWindowSpec

    return SlidingWindowSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        sliding_window=128,
    )


_SPECS = {
    "l0.kv": _mla(640),
    "l0.index": _mla(80),
    "l1.kv": _mla(640),
    "l1.index": _mla(80),
    "draft.attn": _draft(),
}


def _offload_config(extra, connector="TPURaidenOffloadingConnector"):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector=connector, kv_connector_extra_config=extra
        )
    )


class TestStagingHbmReserve(unittest.TestCase):
    def test_exact_bytes(self):
        payload = sum(s.page_size_bytes for s in _SPECS.values())
        row = rs.padded_row_bytes(payload)
        self.assertGreaterEqual(row, payload)
        self.assertEqual(row % (32 * 128), 0)
        cfg = _offload_config({"staging_blocks": 128})
        self.assertEqual(rs.staging_hbm_reserve_bytes(cfg, _SPECS), 128 * row)

    def test_skip_draft_kv_leaves_drafter_out(self):
        payload = sum(s.page_size_bytes for n, s in _SPECS.items() if n != "draft.attn")
        cfg = _offload_config({"staging_blocks": 8, "skip_draft_kv": True})
        self.assertEqual(
            rs.staging_hbm_reserve_bytes(cfg, _SPECS), 8 * rs.padded_row_bytes(payload)
        )

    def test_child_of_multi_connector(self):
        cfg = _offload_config(
            {
                "connectors": [
                    {"kv_connector": "Other"},
                    {
                        "kv_connector": "TPURaidenOffloadingConnector",
                        "kv_connector_extra_config": {"staging_blocks": 4},
                    },
                ]
            },
            connector="TPUMultiConnector",
        )
        payload = sum(s.page_size_bytes for s in _SPECS.values())
        self.assertEqual(
            rs.staging_hbm_reserve_bytes(cfg, _SPECS), 4 * rs.padded_row_bytes(payload)
        )

    def test_zero_when_off(self):
        for cfg in (
            SimpleNamespace(kv_transfer_config=None),
            _offload_config({}),
            _offload_config({"staging_blocks": 0}),
            _offload_config({"staging_blocks": 64}, connector="OffloadingConnector"),
        ):
            self.assertEqual(rs.staging_hbm_reserve_bytes(cfg, _SPECS), 0)

    def test_matches_the_rows_the_worker_allocates(self):
        """The reserve is the bytes of the staging buffer built from arrays
        of these specs' pages."""
        num_blocks = 6
        pools = [
            torch.zeros((num_blocks, s.page_size_bytes), dtype=torch.int8)
            for s in _SPECS.values()
        ]
        layout = rs.layout_from_tensors(pools, num_blocks, 32)
        cfg = _offload_config({"staging_blocks": 32})
        self.assertEqual(
            rs.staging_hbm_reserve_bytes(cfg, _SPECS), layout.rows * layout.row_bytes
        )


def _runner(extra):
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    runner = object.__new__(TPUModelRunner)
    runner.vllm_config = (
        _offload_config(extra)
        if extra is not None
        else (SimpleNamespace(kv_transfer_config=None))
    )
    runner.get_kv_cache_spec = lambda: dict(_SPECS)
    runner.lora_slot_write_hbm_bytes = lambda: 0
    runner.pp_handoff_hbm_reserve_bytes = lambda: 0
    return runner


def _reserves(extra):
    with patch(
        "vllm_torchtpu.utils.estimate_kv_connector_hbm_reserve", return_value=1000
    ):
        return _runner(extra).post_profile_hbm_reserves()


def test_runner_reserves_staging_bytes_exactly():
    staged = _reserves({"staging_blocks": 128})
    plain = _reserves({})
    payload = sum(s.page_size_bytes for s in _SPECS.values())
    assert staged.kv_connector - plain.kv_connector == 128 * rs.padded_row_bytes(
        payload
    )
    assert plain.kv_connector == 1000
    assert _reserves(None).kv_connector == 1000


def test_kv_pool_shrinks_by_exactly_the_staging_bytes(monkeypatch):
    from tests.worker import test_tpu_worker as tw
    from vllm_torchtpu import utils

    def available(extra):
        worker = tw._ep_dp_worker(
            monkeypatch,
            dp_size=1,
            expert_parallel=False,
            local=40 * utils.GBYTES,
            peer=40 * utils.GBYTES,
        )
        runner = _runner(extra)
        worker.model_runner.post_profile_hbm_reserves.side_effect = (
            runner.post_profile_hbm_reserves
        )
        with patch(
            "vllm_torchtpu.utils.estimate_kv_connector_hbm_reserve", return_value=0
        ):
            return worker.determine_available_memory()

    payload = sum(s.page_size_bytes for s in _SPECS.values())
    staging_bytes = 128 * rs.padded_row_bytes(payload)
    unset = available({})
    assert unset == 40 * utils.GBYTES
    assert available(None) == unset
    assert available({"staging_blocks": 0}) == unset
    assert unset - available({"staging_blocks": 128}) == staging_bytes


def test_worker_refuses_rows_the_budget_did_not_reserve():
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

    num_blocks = 6
    specs = dict(_SPECS)
    pools = [
        torch.zeros((num_blocks, s.page_size_bytes), dtype=torch.int8)
        for s in specs.values()
    ]
    conn = object.__new__(TPURaidenOffloadingConnector)
    conn._staging_blocks = 16
    group = SimpleNamespace(
        kv_cache_spec=UniformTypeKVCacheSpecs(block_size=64, kv_cache_specs=specs),
        layer_names=list(specs),
    )
    conn.connector_worker = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=[group])
    )
    # Reserved for fewer rows than the worker is about to allocate.
    conn._vllm_config = _offload_config({"staging_blocks": 8})
    with (
        patch("vllm_torchtpu.offload.raiden_connector.StagingBuffer") as buf,
        pytest.raises(RuntimeError, match="uncounted"),
    ):
        conn._init_staging(pools, num_blocks)
    buf.assert_not_called()


# -- logging: proof in the server log that the staged path ran -----------------


def test_init_log_reports_rows_bytes_reserve_and_arrays():
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

    num_blocks = 6
    specs = dict(_SPECS)
    pools = [
        torch.zeros((num_blocks, s.page_size_bytes), dtype=torch.int8)
        for s in specs.values()
    ]
    conn = object.__new__(TPURaidenOffloadingConnector)
    conn._staging_blocks = 16
    group = SimpleNamespace(
        kv_cache_spec=UniformTypeKVCacheSpecs(block_size=64, kv_cache_specs=specs),
        layer_names=list(specs),
    )
    conn.connector_worker = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=[group])
    )
    conn._vllm_config = _offload_config({"staging_blocks": 16})
    real = rs.StagingBuffer

    def cpu_buffer(*args, **kwargs):
        return real(*args, programs=_torch_programs, **kwargs)

    with (
        patch("vllm_torchtpu.offload.raiden_connector.StagingBuffer", cpu_buffer),
        patch("vllm_torchtpu.utils.synchronize_tensors"),
        patch("vllm_torchtpu.offload.raiden_connector.logger") as log,
    ):
        canonical = conn._init_staging(pools, num_blocks)
    payload = sum(s.page_size_bytes for s in specs.values())
    row = rs.padded_row_bytes(payload)
    assert canonical.page_size_bytes == row
    (call,) = [c for c in log.info.call_args_list if "staged offload on" in c.args[0]]
    rows, row_bytes, payload_bytes, alloc_mib, reserved_mib, arrays, _, _ = call.args[
        1:
    ]
    assert (rows, row_bytes, payload_bytes, arrays) == (16, row, payload, len(pools))
    assert alloc_mib == reserved_mib == 16 * row / (1 << 20)


def test_periodic_stats_log():
    now = [0.0]
    store, manager, _ = _staged(rows=4)
    staged = rs.StagedTransferScheduler(
        manager, 4, 2, row_bytes=1 << 20, log_interval_s=60.0, clock=lambda: now[0]
    )
    keys = [_key(i) for i in range(2)]
    for k in keys:
        seed_host_entries(store, k, 1)
    manager.prepare_load(keys, SimpleNamespace(req_id="r"))
    staged.add_load_job(1, keys, [30, 31], "r")
    skeys = [_key(10)]
    manager.prepare_store(skeys, SimpleNamespace(req_id="s"))
    staged.add_store_job(2, skeys, [40])
    with patch("vllm_torchtpu.offload.raiden_staging.logger") as log:
        out = _step(staged)
        (part_id,) = out.packs
        staged.on_fenced({part_id: 2})
        (load,) = store.calls_named("load")
        now[0] = 0.5
        store.complete_load(load.args[0])
        _step(staged)
        log.info.assert_not_called()  # within the interval
        now[0] = 61.0
        _step(staged)
        (call,) = log.info.call_args_list
        args = call.args[1:]
        assert args[1:6] == (1, 2, 2.0, 0, 2 * (1 << 20) / 0.5 / 1e9)
        assert args[6:9] == (1, 1, 1.0)
        assert args[9] == 0
        # Nothing moved in the next interval: no line.
        now[0] = 130.0
        _step(staged)
        assert len(log.info.call_args_list) == 1


def test_connector_staged_256_init_and_multipart_steps_stay_within_128():
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    from vllm_torchtpu.offload.raiden_connector import (
        RaidenOffloadingConnectorMetadata,
        TPURaidenOffloadingConnector,
    )

    num_blocks = 260
    specs = dict(_SPECS)
    pools = [
        torch.zeros((num_blocks, s.page_size_bytes), dtype=torch.int8)
        for s in specs.values()
    ]
    conn = object.__new__(TPURaidenOffloadingConnector)
    conn._staging_blocks = 256
    group = SimpleNamespace(
        kv_cache_spec=UniformTypeKVCacheSpecs(block_size=64, kv_cache_specs=specs),
        layer_names=list(specs),
    )
    conn.connector_worker = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=[group]),
        start_kv_transfers=lambda meta: None,
    )
    conn._vllm_config = _offload_config({"staging_blocks": 256})
    conn._pool_sync_tensors = list(pools)
    conn._pending_unpacks = []
    conn._pending_fences = []
    conn._fenced_jobs = {}
    conn._unpacked_jobs = {}

    seen_calls: list[tuple[str, int]] = []
    real_buffer = rs.StagingBuffer

    def tracking_programs(layout):
        def pack(staging, p, blocks, rows):
            seen_calls.append(("pack", int(blocks.numel())))

        def unpack(p, staging, rows, blocks):
            seen_calls.append(("unpack", int(rows.numel())))

        return pack, unpack

    def cpu_buffer(*args, **kwargs):
        return real_buffer(*args, programs=tracking_programs, **kwargs)

    def record_fence():
        seen_calls.append(("fence", 0))
        return object()

    with (
        patch("vllm_torchtpu.offload.raiden_connector.StagingBuffer", cpu_buffer),
        patch("vllm_torchtpu.utils.synchronize_tensors"),
        patch("vllm_torchtpu.offload.raiden_connector._enqueue_pool_writes"),
        patch(
            "vllm_torchtpu.offload.raiden_connector._record_fence_event",
            side_effect=record_fence,
        ),
        patch(
            "vllm_torchtpu.offload.raiden_connector._event_is_retired",
            return_value=True,
        ),
    ):
        conn._init_staging(pools, num_blocks)
        assert [n for op, n in seen_calls if op == "pack"] == [8, 32, 128]
        assert [n for op, n in seen_calls if op == "unpack"] == [8, 32, 128]

        # Multi-part step landing 192 rows (> 128) across unpack, urgent pack,
        # and regular pack must chunk within bucket 128 (never reach 512), with
        # each fence recorded only after every chunk completes.
        seen_calls.clear()
        meta = RaidenOffloadingConnectorMetadata(
            load_jobs={},
            store_jobs={},
            staging_urgent_packs={
                1: (list(range(0, 128)), list(range(0, 128))),
                2: (list(range(128, 192)), list(range(128, 192))),
            },
            staging_unpacks={
                3: (list(range(0, 128)), list(range(0, 128))),
                4: (list(range(128, 192)), list(range(128, 192))),
            },
            staging_packs={
                5: (list(range(0, 128)), list(range(0, 128))),
                6: (list(range(128, 192)), list(range(128, 192))),
            },
            fence_job_ids={1, 2, 5, 6},
        )
        conn._connector_metadata = meta
        conn.start_load_kv(forward_context=None)
        conn.get_transfer_results(set())

    assert seen_calls == [
        ("pack", 128),
        ("pack", 128),
        ("unpack", 128),
        ("unpack", 128),
        ("fence", 0),
        ("pack", 128),
        ("pack", 128),
        ("fence", 0),
    ]
    assert conn._fenced_jobs == {1: 1, 2: 1, 5: 1, 6: 1}
    assert conn._unpacked_jobs == {3: 1, 4: 1}


@pytest.mark.parametrize("is_pack", [True, False])
@pytest.mark.parametrize("has_num_valid", [True, False])
def test_build_staging_fx_lints_and_preserves_arg_order(is_pack, has_num_valid):
    """_build_staging_fx builds a valid 1-op GraphModule with exact arg order."""
    recorded: list[tuple[Any, ...]] = []

    def fake_op(*args):
        recorded.append(args)
        if is_pack:
            staging_arg = args[0]
            rows_arg = args[3]
            return staging_arg + 1, rows_arg[0]
        pools_arg = args[0]
        blocks_arg = args[3]
        return [p + (i + 1) for i, p in enumerate(pools_arg)], blocks_arg[0]

    gm = rs._build_staging_fx(
        fake_op, num_pools=3, is_pack=is_pack, has_num_valid=has_num_valid
    )

    staging = torch.zeros((4, 8), dtype=torch.int8)
    pools = [
        torch.full((4, 2), 10, dtype=torch.uint8),
        torch.full((4, 2), 20.0, dtype=torch.float32),
        torch.full((4, 2), 30.0, dtype=torch.bfloat16),
    ]
    blocks = torch.tensor([1, 3, 5, 7], dtype=torch.int32)
    rows = torch.tensor([0, 2, 4, 6], dtype=torch.int32)
    num_valid = torch.tensor([4], dtype=torch.int32)
    extra = (num_valid,) if has_num_valid else ()

    if is_pack:
        outs = gm(staging, *pools, blocks, rows, *extra)
        assert len(outs) == 2
        assert torch.equal(outs[0], staging + 1)
        assert int(outs[1]) == int(rows[0])
        assert recorded[0][0] is staging
        assert list(recorded[0][1]) == pools
        assert recorded[0][2] is blocks
        assert recorded[0][3] is rows
    else:
        outs = gm(*pools, staging, rows, blocks, *extra)
        assert len(outs) == 4
        for idx, pool in enumerate(pools):
            assert torch.equal(outs[idx], pool + (idx + 1))
        assert int(outs[-1]) == int(blocks[0])
        assert list(recorded[0][0]) == pools
        assert recorded[0][1] is staging
        assert recorded[0][2] is rows
        assert recorded[0][3] is blocks
    if has_num_valid:
        assert recorded[0][4] is num_valid


def test_make_static_runners_caches_per_bucket_and_updates_in_place(monkeypatch):
    """_make_static_runners compiles a fresh GraphModule once per bucket length,
    invokes unboxed executables, and updates mixed-dtype pools in place."""
    from torch_tpu._internal.compile import compiler as tpu_compiler_mod

    compiled_calls: list[tuple[str, int, int]] = []

    class FakeStaticCompiler:
        def __call__(self, gm, example_inputs, *, is_fwd=True, module_name=""):
            assert is_fwd is True
            gm.graph.lint()
            compiled_calls.append((module_name, id(gm), len(example_inputs)))

            def _exe(*args):
                return gm(*args)

            return _exe

    monkeypatch.setattr(tpu_compiler_mod, "StaticCompiler", FakeStaticCompiler)

    def _pack_target(staging, pools, blocks, rows, num_valid):
        # Encode blocks[0] and rows[0] distinctly so swapping them fails.
        out = staging.clone()
        out[0, 0] = int(blocks[0]) + 10
        out[0, 1] = int(rows[0]) + 20
        out[0, 2] = int(num_valid[0])
        return out, rows[0]

    def _unpack_target(pools, staging, rows, blocks, num_valid):
        # Distinct marker per pool (and verify rows vs blocks order).
        delta = int(rows[0]) * 2 + int(blocks[0]) + int(num_valid[0])
        updated = [
            torch.full_like(p, float(i + 1 + delta))
            if p.is_floating_point()
            else torch.full_like(p, (i + 1 + delta) & 0xFF)
            for i, p in enumerate(pools)
        ]
        return updated, blocks[0]

    fake_pack_op = SimpleNamespace(_opoverload=_pack_target)
    fake_unpack_op = SimpleNamespace(_opoverload=_unpack_target)

    run_pack, run_unpack = rs._make_static_runners(
        fake_pack_op,
        fake_unpack_op,
        tag="deadbeef1234",
        num_pools=4,
        has_num_valid=True,
    )

    staging = torch.zeros((4, 8), dtype=torch.int8)
    pools = [
        torch.zeros((4, 2), dtype=torch.uint8),
        torch.zeros((4, 2), dtype=torch.float32),
        torch.zeros((4, 2), dtype=torch.bfloat16),
        torch.zeros((4, 2), dtype=torch.float8_e4m3fn),
    ]
    storage_ptrs = [p.untyped_storage().data_ptr() for p in pools]

    for bucket in (8, 32, 128, 8, 32):
        blocks = torch.arange(1, bucket + 1, dtype=torch.int32)
        rows = torch.arange(5, bucket + 5, dtype=torch.int32)
        nv = torch.tensor([6], dtype=torch.int32)
        marker_p = run_pack(staging, pools, blocks, rows, nv)
        assert int(marker_p) == 5
        assert int(staging[0, 0]) == 11
        assert int(staging[0, 1]) == 25
        assert int(staging[0, 2]) == 6

        marker_u = run_unpack(pools, staging, rows, blocks, nv)
        assert int(marker_u) == 1
        delta = 5 * 2 + 1 + 6
        for i, p in enumerate(pools):
            assert p.untyped_storage().data_ptr() == storage_ptrs[i]
            expected = (
                torch.full_like(p, float(i + 1 + delta))
                if p.is_floating_point()
                else torch.full_like(p, (i + 1 + delta) & 0xFF)
            )
            assert torch.equal(p, expected)

    # Exactly 3 unique buckets (8, 32, 128) compiled for pack and 3 for unpack,
    # each receiving a distinct GraphModule object and exact flat arg arity.
    pack_mods = [c for c in compiled_calls if "_pack_" in c[0]]
    unpack_mods = [c for c in compiled_calls if "_unpack_" in c[0]]
    assert [c[0] for c in pack_mods] == [
        "raiden_staging_pack_deadbeef1234_n8",
        "raiden_staging_pack_deadbeef1234_n32",
        "raiden_staging_pack_deadbeef1234_n128",
    ]
    assert [c[0] for c in unpack_mods] == [
        "raiden_staging_unpack_deadbeef1234_n8",
        "raiden_staging_unpack_deadbeef1234_n32",
        "raiden_staging_unpack_deadbeef1234_n128",
    ]
    assert all(c[2] == len(pools) + 4 for c in compiled_calls)
    assert len({c[1] for c in compiled_calls}) == 6


def test_make_static_runners_rejects_bad_output_arity_without_caching(monkeypatch):
    """A compiled executable returning wrong output arity raises and is not cached."""
    from torch_tpu._internal.compile import compiler as tpu_compiler_mod

    compile_count = 0

    class BrokenStaticCompiler:
        def __call__(self, gm, example_inputs, *, is_fwd=True, module_name=""):
            nonlocal compile_count
            compile_count += 1
            return lambda *args: (args[0],)

    monkeypatch.setattr(tpu_compiler_mod, "StaticCompiler", BrokenStaticCompiler)

    dummy_op = SimpleNamespace(_opoverload=lambda *args: (args[0], args[-1]))
    run_pack, run_unpack = rs._make_static_runners(
        dummy_op, dummy_op, tag="badarity", num_pools=2, has_num_valid=False
    )
    staging = torch.zeros((4, 8), dtype=torch.int8)
    pools = [torch.zeros((4, 2), dtype=torch.uint8) for _ in range(2)]
    idx = torch.zeros(8, dtype=torch.int32)

    with pytest.raises(RuntimeError, match="expected 2 outputs"):
        run_pack(staging, pools, idx, idx)
    with pytest.raises(RuntimeError, match="expected 2 outputs"):
        run_pack(staging, pools, idx, idx)
    with pytest.raises(RuntimeError, match="expected 3 outputs"):
        run_unpack(pools, staging, idx, idx)
    assert compile_count == 3


def test_staging_buffer_rejects_non_contiguous_or_offset_tpu_storage():
    """StagingBuffer fails fast on TPU when staging or pool tensors do not own
    full contiguous storage starting at offset 0."""
    base = torch.zeros((8, 4, 4), dtype=torch.uint8)
    non_contig = base.transpose(1, 2)
    offset_view = base[2:]
    sliced_storage = base[:4]
    valid = torch.zeros((4, 4, 4), dtype=torch.uint8)

    rs._require_full_contiguous_storage("valid", valid)
    for bad_name, bad_tensor in (
        ("non_contig", non_contig),
        ("offset_view", offset_view),
        ("sliced_storage", sliced_storage),
    ):
        with pytest.raises(ValueError, match="contiguous with storage_offset 0"):
            rs._require_full_contiguous_storage(bad_name, bad_tensor)

    # Also verify StagingBuffer.__init__ enforces this when device.type != "cpu"
    # and programs is None (default device path).
    layout = rs.layout_from_tensors([valid], num_blocks=4, rows=4, dma=False)
    staging_ok = torch.zeros(layout.staging_shape, dtype=torch.int8)
    fake_tpu_device = SimpleNamespace(type="tpu")

    with pytest.raises(ValueError, match="staging pool\\[0\\]"):
        rs.StagingBuffer(
            [offset_view],
            num_blocks=6,
            rows=4,
            device=fake_tpu_device,  # type: ignore[arg-type]
            dma=False,
            tensor=staging_ok,
        )

    staging_sliced = torch.zeros(
        (layout.staging_shape[0] + 2, *layout.staging_shape[1:]), dtype=torch.int8
    )[: layout.staging_shape[0]]
    with pytest.raises(ValueError, match="staging tensor"):
        rs.StagingBuffer(
            [valid],
            num_blocks=4,
            rows=4,
            device=fake_tpu_device,  # type: ignore[arg-type]
            dma=False,
            tensor=staging_sliced,
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize("dma", [False, True])
def test_device_programs_static_compiler_bit_exact_and_preserves_storage(
    dma: bool,
) -> None:
    """On-device TPU gate for _make_static_runners across DMA and XLA paths:
    precompile(), 8 -> 32 -> 128 -> 8 bucket round-trips, bit-exactness across
    mixed dtypes, and storage-identity stability."""
    from vllm_torchtpu.utils import synchronize_tensors

    device = torch.device("tpu")
    num_blocks = 160
    rows = 128
    specs: list[tuple[tuple[int, ...], torch.dtype]] = [
        ((num_blocks, 4, 4, 1024), torch.uint8),
        ((num_blocks, 8, 2, 4, 128), torch.float8_e4m3fn),
        ((num_blocks, 4, 4, 256), torch.int8),
        ((num_blocks, 4, 128), torch.float32),
    ]
    if not dma:
        specs.append(((num_blocks, 4, 128), torch.bfloat16))

    rng = np.random.default_rng(2026)
    ref_pools: list[torch.Tensor] = []
    tpu_pools: list[torch.Tensor] = []
    for shape, dtype in specs:
        if dtype == torch.float32:
            t = torch.from_numpy(
                rng.integers(-1000, 1000, size=shape, dtype=np.int32).astype(np.float32)
            )
        else:
            nbytes = int(np.prod(shape)) * torch.empty(0, dtype=dtype).element_size()
            raw = torch.from_numpy(rng.integers(0, 256, size=(nbytes,), dtype=np.uint8))
            t = raw.view(dtype).reshape(shape)
        ref_pools.append(t.clone())
        tpu_pools.append(t.to(device))

    buf = rs.StagingBuffer(
        tpu_pools,
        num_blocks=num_blocks,
        rows=rows,
        device=device,
        dma=dma,
        wide=True,
    )
    assert buf.layout.dma is dma

    with torch.no_grad():
        buf.precompile()
    synchronize_tensors([buf.tensor, *tpu_pools])

    staging_ptr = buf.tensor.untyped_storage().data_ptr()
    pool_ptrs = [p.untyped_storage().data_ptr() for p in tpu_pools]

    # Exercise buckets 8 -> 32 -> 128 -> 8 with non-trivial num_valid < bucket
    # and distinct source blocks, staging rows, and destination blocks.
    rounds = [
        (5, 0, 7, 40),
        (19, 10, 31, 60),
        (100, 20, 13, 55),
        (7, 140, 3, 120),
    ]
    for count, src_start, row_start, dst_start in rounds:
        src_blocks = [(src_start + i) % num_blocks for i in range(count)]
        staging_rows = [(row_start + i) % rows for i in range(count)]
        dst_blocks = [(dst_start + i) % num_blocks for i in range(count)]

        buf.pack(src_blocks, staging_rows)
        buf.unpack(staging_rows, dst_blocks)
        synchronize_tensors([buf.tensor, *tpu_pools])

        assert buf.tensor.untyped_storage().data_ptr() == staging_ptr
        assert [p.untyped_storage().data_ptr() for p in tpu_pools] == pool_ptrs

        for ref in ref_pools:
            staged_copies = [ref[s].clone() for s in src_blocks]
            for d, data in zip(dst_blocks, staged_copies):
                ref[d].copy_(data)

        for pool_idx, (tp, ref) in enumerate(zip(tpu_pools, ref_pools)):
            got_b = tp.cpu().view(torch.uint8).numpy()
            want_b = ref.view(torch.uint8).numpy()
            assert np.array_equal(got_b, want_b), (
                f"dma={dma} count={count} pool={pool_idx} bit mismatch"
            )
