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
from collections import Counter
from types import SimpleNamespace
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


class TestStagingHelpers(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(rs.parse_staging_blocks({}), 0)
        self.assertEqual(rs.parse_staging_blocks({"staging_blocks": 128}), 128)
        self.assertEqual(rs.parse_staging_blocks({"staging_blocks": "64"}), 64)
        for bad in (-1, "x", True, 1.5, "1.5"):
            with self.assertRaises(ValueError):
                rs.parse_staging_blocks({"staging_blocks": bad})

    def test_parse_env_fallback(self):
        # The config wins; TPU_RAIDEN_STAGING_BLOCKS fills in only when the config omits the key.
        with patch.dict("os.environ", {"TPU_RAIDEN_STAGING_BLOCKS": "128"}):
            self.assertEqual(rs.parse_staging_blocks({}), 128)
            self.assertEqual(rs.parse_staging_blocks({"staging_blocks": ""}), 128)
            self.assertEqual(rs.parse_staging_blocks({"staging_blocks": 64}), 64)
            self.assertEqual(rs.parse_staging_blocks({"staging_blocks": 0}), 0)
        with patch.dict("os.environ", {"TPU_RAIDEN_STAGING_BLOCKS": ""}):
            self.assertEqual(rs.parse_staging_blocks({}), 0)

    def test_buckets(self):
        self.assertEqual(rs.bucket_len(1), 8)
        self.assertEqual(rs.bucket_len(9), 32)
        self.assertEqual(rs.bucket_lengths(100), [8, 32, 128])
        self.assertEqual(
            rs.pad_pairs([4, 5], [1, 2]), ([4, 5] + [4] * 6, [1, 2] + [1] * 6)
        )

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


def _c64_dma_geometries() -> list[tuple[tuple[int, ...], str]]:
    """Per-rank arrays of the served c64 MiniMax-M3 staging (one block per
    page): MSA K/V int4 G=4, index keys, shared scales on every other layer;
    5 layers so that every placement kind (full lanes, 4-to-a-region quarter
    lanes, leftover one-unit rows of both views) occurs."""
    out = []
    for layer in range(5):
        out.append(((NUM_BLOCKS, 16, 4, 512), "uint8"))
        out.append(((NUM_BLOCKS, 17, 4, 128), "uint8"))
        if layer % 2 == 0:
            out.append(((NUM_BLOCKS, 8, 128), "float32"))
    return out


def _c32_dma_geometries() -> list[tuple[tuple[int, ...], str]]:
    """Per-rank arrays of the served c32 staging: K/V pages are half-lane
    ([16, 4, 256]) and shared scales sit on every fourth layer; 5 layers so
    that half-lane regions, quarter-lane regions and leftovers of both widths
    occur."""
    out = []
    for layer in range(5):
        out.append(((NUM_BLOCKS, 16, 4, 256), "uint8"))
        out.append(((NUM_BLOCKS, 17, 4, 128), "uint8"))
        if layer % 4 == 0:
            out.append(((NUM_BLOCKS, 8, 128), "float32"))
    return out


class _DmaStagedPath(_StagedPath):
    """`_StagedPath` through the TPU_RAIDEN_STAGING_DMA kernels (interpret)."""

    def __init__(self, pools: list[np.ndarray], rows: int):
        geoms = tuple(
            rs.PoolGeometry(shape=p.shape, dtype=str(p.dtype), itemsize=p.itemsize)
            for p in pools
        )
        self.layout = rs.StagingLayout(
            num_blocks=NUM_BLOCKS, rows=rows, pools=geoms, dma=True
        )
        assert self.layout.dma_plan is not None
        pack, unpack = rs.make_dma_programs(self.layout, interpret=True)
        self.pack = jax.jit(pack)
        self.unpack = jax.jit(unpack)
        self.staging = jnp.zeros(self.layout.staging_shape, jnp.int8)
        self.host = {}


class TestStagingDma(unittest.TestCase):
    def _pools(self, seed):
        rng = np.random.default_rng(seed)
        return [_random_pool(s, d, rng) for s, d in _c64_dma_geometries()]

    def test_plan_fits_served_c64_row(self):
        geoms = []
        for layer in range(60):
            geoms.append(rs.PoolGeometry((20998, 16, 4, 512), "uint8", 1))
            geoms.append(rs.PoolGeometry((20998, 17, 4, 128), "uint8", 1))
            if layer % 2 == 0:
                geoms.append(rs.PoolGeometry((20998, 8, 128), "float32", 4))
        dma = rs.StagingLayout(num_blocks=20998, rows=128, pools=tuple(geoms), dma=True)
        xla = rs.StagingLayout(num_blocks=20998, rows=128, pools=tuple(geoms))
        plan = dma.dma_plan
        self.assertIsNotNone(plan)
        # Same row bytes as the XLA layout, so the same HBM reserve and host pool.
        self.assertEqual(dma.row_bytes, xla.row_bytes)
        self.assertEqual(dma.staging_shape, (128, xla.row_bytes // 2048, 4, 512))
        self.assertNotEqual(dma.signature(), xla.signature())
        # Every page's bytes are placed exactly once, without overlap.
        cells = set()
        placed = Counter()
        for c in plan:
            q = c.width // 128
            for u in range(c.unit, c.unit + c.units):
                for lane in range(c.lane // 128, c.lane // 128 + q):
                    self.assertNotIn((u, lane), cells)
                    cells.add((u, lane))
            placed[c.pool] += c.units * (c.width // 128) * 512
        for i, g in enumerate(geoms):
            self.assertEqual(placed[i], g.page_bytes(20998))

    def test_round_trip_equals_legacy(self):
        pools, dst = self._pools(0), self._pools(1)
        src_blocks, dst_blocks = [3, 0, 11, 5, 7], [9, 2, 4, 10, 1]
        slots = [100 + i for i in range(len(src_blocks))]
        legacy = _LegacyPath(pools)
        legacy.save(src_blocks, slots)
        want = legacy.load(dst, slots, dst_blocks)
        staged = _DmaStagedPath(pools, 8)
        staged.save(pools, src_blocks, slots, [4, 3, 2, 1, 0])
        got = staged.load(dst, slots, dst_blocks, [7, 6, 5, 4, 3])
        for g, w in zip(got, want):
            self.assertEqual(g.tobytes(), w.tobytes())

    def test_fault_corrupted_host_row_is_caught(self):
        pools, dst = self._pools(0), self._pools(1)
        staged = _DmaStagedPath(pools, 8)
        staged.save(pools, [3], [100], [0])
        row = bytearray(staged.host[100])
        row[len(row) // 2] ^= 0xFF
        staged.host[100] = bytes(row)
        got = staged.load(dst, [100], [9], [1])
        self.assertTrue(
            any(_block_bytes(g, 9) != _block_bytes(p, 3) for g, p in zip(got, pools))
        )

    def test_no_placement_falls_back_to_xla(self):
        tensors = [
            torch.zeros(s, dtype=getattr(torch, d))
            for s, d in _multi_shape_geometries(128)
            if d != "float8_e4m3fn"
        ]
        layout = rs.layout_from_tensors(tensors, NUM_BLOCKS, 8, dma=True)
        self.assertFalse(layout.dma)
        self.assertEqual(len(layout.staging_shape), 3)


class TestStagingDmaHalfLane(unittest.TestCase):
    """c32 geometry: half-lane K/V pages (two to a region)."""

    def test_plan_fits_served_c32_row(self):
        geoms = []
        for layer in range(60):
            geoms.append(rs.PoolGeometry((31318, 16, 4, 256), "uint8", 1))
            geoms.append(rs.PoolGeometry((31318, 17, 4, 128), "uint8", 1))
            if layer % 4 == 0:
                geoms.append(rs.PoolGeometry((31318, 8, 128), "float32", 4))
        dma = rs.StagingLayout(num_blocks=31318, rows=128, pools=tuple(geoms), dma=True)
        xla = rs.StagingLayout(num_blocks=31318, rows=128, pools=tuple(geoms))
        plan = dma.dma_plan
        self.assertIsNotNone(plan)
        self.assertEqual(dma.row_bytes, xla.row_bytes)
        self.assertEqual(xla.row_bytes, 1568768)  # served c32 log: 128 rows x 1568768 bytes
        cells = set()
        placed = Counter()
        for c in plan:
            for u in range(c.unit, c.unit + c.units):
                for lane in range(c.lane // 128, c.lane // 128 + c.width // 128):
                    self.assertNotIn((u, lane), cells)
                    cells.add((u, lane))
            placed[c.pool] += c.units * (c.width // 128) * 512
        for i, g in enumerate(geoms):
            self.assertEqual(placed[i], g.page_bytes(31318))

    def test_round_trip_equals_legacy(self):
        rng = np.random.default_rng(0)
        pools = [_random_pool(s, d, rng) for s, d in _c32_dma_geometries()]
        dst = [_random_pool(s, d, rng) for s, d in _c32_dma_geometries()]
        src_blocks, dst_blocks = [3, 0, 11, 5, 7], [9, 2, 4, 10, 1]
        slots = [100 + i for i in range(len(src_blocks))]
        legacy = _LegacyPath(pools)
        legacy.save(src_blocks, slots)
        want = legacy.load(dst, slots, dst_blocks)
        staged = _DmaStagedPath(pools, 8)
        staged.save(pools, src_blocks, slots, [4, 3, 2, 1, 0])
        got = staged.load(dst, slots, dst_blocks, [7, 6, 5, 4, 3])
        for g, w in zip(got, want):
            self.assertEqual(g.tobytes(), w.tobytes())


class TestStagingPathLog(unittest.TestCase):
    """layout_from_tensors logs the chosen path once (DMA / XLA / loud fallback)."""

    def _pools(self, kv):
        import torch

        out = []
        for layer in range(4):
            out.append(torch.zeros(NUM_BLOCKS, 16, 4, kv, dtype=torch.uint8))
            out.append(torch.zeros(NUM_BLOCKS, 17, 4, 128, dtype=torch.uint8))
            if layer % 4 == 0:
                out.append(torch.zeros(NUM_BLOCKS, 8, 128))
        return out

    def test_path_lines(self):
        cases = ((512, True, "info", "DMA (TPU_RAIDEN_STAGING_DMA=1)"),
                 (256, True, "info", "DMA (TPU_RAIDEN_STAGING_DMA=1)"),
                 (192, True, "warning", "XLA FALLBACK"),
                 (256, False, "info", "XLA (TPU_RAIDEN_STAGING_DMA off)"))
        for kv, dma, level, text in cases:
            with patch.object(rs, "logger") as log:
                lay = rs.layout_from_tensors(self._pools(kv), NUM_BLOCKS, 8, dma=dma)
            calls = getattr(log, level).call_args_list
            self.assertEqual(len(calls), 1, (kv, dma))
            self.assertIn(text, calls[0].args[0] % calls[0].args[1:])
            self.assertEqual(lay.dma, dma and kv != 192)


# -- KV stacks (TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK): rows of [L, NB, ...] -----

_STACK_LAYERS = 5


def _stacks(rng):
    """c32-shaped layer-major stacks: K/V and index for 5 layers, shared
    scales for layers 0 and 4 (the served share of one in four)."""
    return [
        _random_pool((_STACK_LAYERS, NUM_BLOCKS, 16, 4, 256), "uint8", rng),
        _random_pool((_STACK_LAYERS, NUM_BLOCKS, 17, 4, 128), "uint8", rng),
        _random_pool((2, NUM_BLOCKS, 8, 128), "float32", rng),
    ]


def _stack_layout(stacks, rows, dma):
    """The registration order of `register_kv_caches`: every row of each
    stack, stack after stack."""
    members = tuple((b, r) for b, s in enumerate(stacks) for r in range(s.shape[0]))

    def geom(shape, a):
        return rs.PoolGeometry(tuple(shape), str(a.dtype), a.itemsize)

    return rs.StagingLayout(
        num_blocks=NUM_BLOCKS,
        rows=rows,
        pools=tuple(geom(stacks[b].shape[1:], stacks[b]) for b, _ in members),
        dma=dma,
        members=members,
        bases=tuple(geom(s.shape, s) for s in stacks),
    )


def _flat(stacks):
    """The same arrays as one owning array per row (the non-stacked path)."""
    return [np.ascontiguousarray(s[r]) for s in stacks for r in range(s.shape[0])]


@pytest.mark.parametrize("dma", [False, True])
def test_stack_rows_stage_like_separate_arrays(dma):
    rng = np.random.default_rng(7)
    stacks, dst = _stacks(rng), _stacks(rng)
    src_blocks, dst_blocks = [3, 0, 11, 5, 7], [9, 2, 4, 10, 1]
    slots = [100 + i for i in range(len(src_blocks))]
    flat_layout = rs.StagingLayout(
        num_blocks=NUM_BLOCKS,
        rows=8,
        pools=_stack_layout(stacks, 8, dma).pools,
        dma=dma,
    )
    path = _DmaStagedPath if dma else _StagedPath
    flat = path.__new__(path)
    _StagedPath.__init__(flat, _flat(stacks), 8, layout=flat_layout)
    stacked = path.__new__(path)
    _StagedPath.__init__(stacked, stacks, 8, layout=_stack_layout(stacks, 8, dma))
    if dma:
        for p in (flat, stacked):
            pack, unpack = rs.make_dma_programs(p.layout, interpret=True)
            p.pack, p.unpack = jax.jit(pack), jax.jit(unpack)
    flat.save(_flat(stacks), src_blocks, slots, [4, 3, 2, 1, 0])
    stacked.save(stacks, src_blocks, slots, [4, 3, 2, 1, 0])
    # Same row bytes in the host store ...
    for s in slots:
        assert stacked.host[s] == flat.host[s]
    want = flat.load(_flat(dst), slots, dst_blocks, [7, 6, 5, 4, 3])
    got = stacked.load(dst, slots, dst_blocks, [7, 6, 5, 4, 3])
    # ... and the same bytes land in every row of every stack; the rest of
    # each stack (other blocks) is untouched.
    assert [g.tobytes() for g in _flat(got)] == [w.tobytes() for w in want]
    for g, d in zip(_flat(got), _flat(dst)):
        keep = [b for b in range(NUM_BLOCKS) if b not in dst_blocks]
        assert g[keep].tobytes() == d[keep].tobytes()


def test_stack_negative_control_wrong_row_is_caught():
    rng = np.random.default_rng(8)
    stacks = _stacks(rng)
    layout = _stack_layout(stacks, 8, False)
    swapped = list(layout.members)
    swapped[0], swapped[1] = swapped[1], swapped[0]  # rows 0/1 of the K/V stack
    bad = rs.StagingLayout(
        num_blocks=NUM_BLOCKS, rows=8, pools=layout.pools,
        members=tuple(swapped), bases=layout.bases,
    )
    good_path = _StagedPath(stacks, 8, layout=layout)
    bad_path = _StagedPath(stacks, 8, layout=bad)
    good_path.save(stacks, [3], [100], [0])
    bad_path.save(stacks, [3], [100], [0])
    assert good_path.host[100] != bad_path.host[100]


def test_layout_from_tensors_resolves_stack_rows():
    kv = torch.zeros((_STACK_LAYERS, NUM_BLOCKS, 16, 4, 256), dtype=torch.uint8)
    sc = torch.zeros((2, NUM_BLOCKS, 8, 128), dtype=torch.float32)
    own = torch.zeros((NUM_BLOCKS, 17, 4, 128), dtype=torch.uint8)
    pools = [rs.StackRow(kv, r) for r in range(_STACK_LAYERS)] + [own] + [
        rs.StackRow(sc, r) for r in range(2)
    ]
    for dma in (False, True):
        lay = rs.layout_from_tensors(pools, NUM_BLOCKS, 8, dma=dma)
        want = tuple((0, r) for r in range(5)) + ((1, -1), (2, 0), (2, 1))
        assert lay.members == want
        assert [b.shape for b in lay.bases] == [kv.shape, own.shape, sc.shape]
        flat = rs.layout_from_tensors(
            [kv[r] for r in range(5)] + [own] + [sc[r] for r in range(2)],
            NUM_BLOCKS, 8, dma=dma,
        )
        assert flat.members == () and lay.pools == flat.pools
        assert lay.row_bytes == flat.row_bytes and lay.dma == flat.dma == dma
        assert lay.dma_plan == flat.dma_plan
        assert lay.signature() != flat.signature()
    geoms, members, bases, tensors = rs.resolve_pools(pools)
    assert [t is x for t, x in zip(tensors, (kv, own, sc))] == [True] * 3


def test_layout_rejects_member_outside_its_base():
    g = rs.PoolGeometry((NUM_BLOCKS, 8, 128), "float32", 4)
    base = rs.PoolGeometry((2, NUM_BLOCKS, 8, 128), "float32", 4)
    with pytest.raises(ValueError, match="not in base"):
        rs.StagingLayout(
            num_blocks=NUM_BLOCKS, rows=2, pools=(g,), members=((0, 2),), bases=(base,)
        )
    with pytest.raises(ValueError, match="go together"):
        rs.StagingLayout(num_blocks=NUM_BLOCKS, rows=2, pools=(g,), members=((0, 0),))


def test_init_staging_takes_stack_rows_and_checks_bases():
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

    kv = torch.zeros((_STACK_LAYERS, NUM_BLOCKS, 16, 4, 256), dtype=torch.uint8)
    sc = torch.zeros((2, NUM_BLOCKS, 8, 128), dtype=torch.float32)
    pools = [rs.StackRow(kv, r) for r in range(_STACK_LAYERS)] + [
        rs.StackRow(sc, r) for r in range(2)
    ]
    conn = object.__new__(TPURaidenOffloadingConnector)
    conn._staging_blocks = 4
    conn.connector_worker = SimpleNamespace(kv_cache_config=SimpleNamespace())
    conn._vllm_config = None
    real = rs.StagingBuffer
    made = {}

    def cpu_buffer(*args, **kwargs):
        made["buf"] = real(*args, programs=_torch_programs, **kwargs)
        return made["buf"]

    with (
        patch("vllm_torchtpu.offload.raiden_connector.StagingBuffer", cpu_buffer),
        patch("vllm_torchtpu.offload.raiden_connector.kv_cache_config_leaves"),
        patch(
            "vllm_torchtpu.offload.raiden_connector.staging_hbm_reserve_bytes",
            return_value=1 << 40,
        ),
        patch("vllm_torchtpu.utils.synchronize_tensors"),
    ):
        canonical = conn._init_staging(pools, NUM_BLOCKS)
    buf = made["buf"]
    assert buf.pools[0] is kv and buf.pools[1] is sc and len(buf.pools) == 2
    assert canonical.page_size_bytes == buf.layout.row_bytes
    # A stack that does not own its storage (a view into a bigger buffer) is refused.
    big = torch.zeros((_STACK_LAYERS + 1, NUM_BLOCKS, 16, 4, 256), dtype=torch.uint8)
    with pytest.raises(AssertionError, match="own its storage"):
        conn._init_staging([rs.StackRow(big[1:], 0)], NUM_BLOCKS)


# -- TPU_RAIDEN_STAGING_CONTIG_ROWS ---------------------------------------------


def _contig_staged(rows=8, num_workers=2, f=1, contig=True):
    store = FakeKVCacheStore()
    manager = make_manager(store, device_block_size_factor=f, num_blocks=256)
    staged = rs.StagedTransferScheduler(
        manager, rows, num_workers, contig_rows=contig
    )
    return store, manager, staged


class _ByteMover:
    """Moves real bytes the way the staged path does, driven by the calls the
    scheduler and the manager make: packs copy KV blocks into staging rows,
    Raiden saves/loads copy sub-rows to/from host slots (keyed by sub-hash),
    unpacks copy staging rows into KV blocks. Device ids Raiden sees are
    sub-rows (`row * f + i`)."""

    def __init__(self, store, staged, f, rows, width=16):
        self.store, self.staged, self.f = store, staged, f
        self.staging = np.zeros((rows * f, width), np.uint8)
        self.host: dict[bytes, np.ndarray] = {}
        self._seen = 0

    def _sub(self, block):
        return [block * self.f + i for i in range(self.f)]

    def drive(self, pool, max_steps=50):
        """Step until the scheduler is idle; KV blocks live in `pool`
        (`[num_blocks * f, width]`)."""
        workers = self.staged._num_workers
        for _ in range(max_steps):
            out = rs.StagedStepOutput()
            self.staged.step(out)
            self._raiden(pool)
            for pid, (rows, blocks) in out.unpacks.items():
                for row, block in zip(rows, blocks):
                    pool[self._sub(block)] = self.staging[self._sub(row)]
                self.staged.on_unpacked({pid: workers})
            for pid, (blocks, rows) in {**out.urgent_packs, **out.packs}.items():
                for block, row in zip(blocks, rows):
                    self.staging[self._sub(row)] = pool[self._sub(block)]
                self.staged.on_fenced({pid: workers})
            self._raiden(pool)
            if not self.staged.has_pending_work():
                return
        raise AssertionError("staged transfers never finished")

    def _raiden(self, pool):
        calls = self.store.calls[self._seen :]
        self._seen = len(self.store.calls)
        dev_of: dict[bytes, int] = {}
        for c in calls:
            if c.name == "insert":
                for h, sl in zip(c.args[0], c.args[1]):
                    dev_of[h] = sl.device_block_id
            elif c.name == "save":
                for h in c.args[0]:
                    self.host[h] = self.staging[dev_of[h]].copy()
                self.store.complete_save(c.args[0])
            elif c.name == "load":
                for h, dev in zip(c.args[0], c.args[1]):
                    self.staging[dev] = self.host[h]
                self.store.complete_load(c.args[0])


def _host_ids_for(keys, host_of, f):
    return [host_of[k] * f + i for k in keys for i in range(f)]


class TestContiguousStagingRows(unittest.TestCase):
    def test_best_fit_contiguous_ascending(self):
        rows = rs.StagingRows(8, contiguous=True)
        self.assertEqual(rows.take(3), [0, 1, 2])
        self.assertEqual(rows.take(2), [3, 4])
        rows.give([0, 1, 2])
        # Free runs [0..2] and [5..7]: equal fit, lowest start wins.
        self.assertEqual(rows.take(2), [0, 1])
        # Runs [2] and [5..7]: the 1-row run is the best fit for one row.
        self.assertEqual(rows.take(1), [2])
        self.assertEqual(rows.take(3), [5, 6, 7])
        self.assertEqual(rows.num_free, 0)

    def test_fragmented_takes_longest_runs_ascending(self):
        rows = rs.StagingRows(8, contiguous=True)
        rows.take(8)
        rows.give([0, 2, 3, 4, 7])
        # No run of 4: longest run [2..4] first, then the lowest single row.
        self.assertEqual(rows.take(4), [0, 2, 3, 4])
        self.assertEqual(rows.take(1), [7])
        self.assertIsNone(rows.take(1))
        with self.assertRaises(AssertionError):
            rows.give([5, 5])

    def test_default_allocator_unchanged(self):
        # LIFO free list, as before: rows given back are reused first, in
        # whatever order they came back.
        rows = rs.StagingRows(6)
        a = rows.take(4)
        self.assertEqual(a, [0, 1, 2, 3])
        rows.give([3, 0])
        self.assertEqual(rows.take(3), [0, 3, 4])

    def test_flag_default_off(self):
        import os

        from vllm_torchtpu import envs

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TPU_RAIDEN_STAGING_CONTIG_ROWS", None)
            self.assertFalse(envs.TPU_RAIDEN_STAGING_CONTIG_ROWS)
            os.environ["TPU_RAIDEN_STAGING_CONTIG_ROWS"] = "1"
            self.assertTrue(envs.TPU_RAIDEN_STAGING_CONTIG_ROWS)
        _, _, staged = _staged()
        self.assertFalse(staged.contig_rows)
        self.assertFalse(staged.rows.contiguous)


class TestContiguousStagedLoads(unittest.TestCase):
    def _seed(self, store, manager, keys, f=1):
        for k in keys:
            seed_host_entries(store, k, f)
        spec = manager.prepare_load(keys, SimpleNamespace(req_id="r"))
        self.assertTrue(spec.pinned)

    def _loads(self, store, host_of_hash):
        out = []
        for c in store.calls_named("load"):
            out.append(([host_of_hash[h] for h in c.args[0]], list(c.args[1])))
        return out

    def test_loads_split_in_host_order(self):
        from vllm_torchtpu.offload.raiden_store import load_copies

        hosts = [7, 0, 5, 2, 6, 1, 4, 3]
        keys = [_key(i) for i in range(8)]
        host_of = dict(zip(keys, hosts))
        host_of_hash = {sub_hashes(k, 1)[0]: host_of[k] for k in keys}
        copies = {}
        for contig in (False, True):
            store, manager, staged = _contig_staged(rows=8, contig=contig)  # parts of 4
            self._seed(store, manager, keys)
            staged.add_load_job(
                1, keys, list(range(20, 28)), "r",
                host_block_ids=_host_ids_for(keys, host_of, 1),
            )
            _step(staged)
            loads = self._loads(store, host_of_hash)
            self.assertEqual([len(h) for h, _ in loads], [4, 4])
            copies[contig] = sum(load_copies(h, d) for h, d in loads)
            if contig:
                self.assertEqual([sorted(h) for h, _ in loads], [[0, 1, 2, 3], [4, 5, 6, 7]])
                # The manager is handed the part's host blocks for _dma_order.
                self.assertEqual(sorted(staged.rows._taken), list(range(8)))
        # One copy per part instead of a copy per block.
        self.assertEqual(copies, {False: 8, True: 2})

    def test_pack_host_runs_used_when_it_saves_copies(self):
        from vllm_torchtpu.offload.raiden_store import load_copies

        store, manager, staged = _contig_staged(rows=8)
        manager.note_load_packing = MagicMock()
        staged.rows.take(8)
        staged.rows.give([0, 2, 3, 4])  # rows 1, 5, 6, 7 stay busy
        keys = [_key(i) for i in range(4)]
        host_of = dict(zip(keys, [30, 10, 12, 11]))
        host_of_hash = {sub_hashes(k, 1)[0]: host_of[k] for k in keys}
        self._seed(store, manager, keys)
        staged.add_load_job(
            1, keys, [40, 41, 42, 43], "r",
            host_block_ids=_host_ids_for(keys, host_of, 1),
        )
        _step(staged)
        ((hosts, devs),) = self._loads(store, host_of_hash)
        # Ascending rows [0, 2, 3, 4] in host order would take 3 copies;
        # the run 10..12 lands in rows 2..4 instead: 2 copies.
        self.assertEqual(load_copies(hosts, devs), 2)
        self.assertEqual(dict(zip(hosts, devs)), {10: 2, 11: 3, 12: 4, 30: 0})
        manager.note_load_packing.assert_called_once_with(3, 2)

    def test_peer_or_storage_part_keeps_ascending_rows(self):
        store, manager, staged = _contig_staged(rows=8)
        staged.rows.take(8)
        staged.rows.give([0, 2, 3, 4])
        keys = [_key(i) for i in range(4)]
        self._seed(store, manager, keys)
        with patch.object(rs, "_pack_helpers") as helpers:
            staged.add_load_job(
                1, keys, [40, 41, 42, 43], "r", host_block_ids=[30, -1, 12, 11]
            )
            _step(staged)
        helpers.assert_not_called()
        (load,) = store.calls_named("load")
        self.assertEqual(sorted(load.args[1]), [0, 2, 3, 4])

    def test_off_ignores_host_ids(self):
        keys = [_key(i) for i in range(6)]
        hosts = [5, 3, 1, 0, 2, 4]
        calls = []
        for host_ids in (None, hosts):
            store, manager, staged = _contig_staged(rows=4, contig=False)
            self._seed(store, manager, keys)
            staged.add_load_job(
                1, keys, list(range(10, 16)), "r", host_block_ids=host_ids
            )
            _step(staged)
            calls.append([c.args for c in store.calls_named("load")])
            self.assertTrue(
                all(p.host_block_ids is None for p in staged._parts.values())
            )
        self.assertEqual(calls[0], calls[1])

    def _load_round_trip(self, contig, f, keys, host_of, dst_blocks, busy):
        rng = np.random.default_rng(7)
        store, manager, staged = _contig_staged(rows=8, f=f, contig=contig)
        mover = _ByteMover(store, staged, f, rows=8)
        content = {}
        for k in keys:
            for h in sub_hashes(k, f):
                content[h] = rng.integers(0, 256, 16, dtype=np.uint8)
                mover.host[h] = content[h]
        self._seed(store, manager, keys, f)
        if busy:
            staged.rows.take(8)
            staged.rows.give([r for r in range(8) if r not in busy])
        staged.add_load_job(
            1, keys, dst_blocks, "r", host_block_ids=_host_ids_for(keys, host_of, f)
        )
        pool = np.zeros((64 * f, 16), np.uint8)
        if busy:
            # Busy rows come back after the first step.
            out = rs.StagedStepOutput()
            staged.step(out)
            mover._raiden(pool)
            staged.rows.give(busy)
        mover.drive(pool)
        for k, block in zip(keys, dst_blocks):
            for i, h in enumerate(sub_hashes(k, f)):
                np.testing.assert_array_equal(pool[block * f + i], content[h])
        return pool

    def test_loaded_kv_bitwise_identical(self):
        import random

        for seed in range(12):
            rnd = random.Random(seed)
            f = rnd.choice([1, 2])
            n = rnd.randrange(1, 14)
            keys = [_key(100 + i) for i in range(n)]
            host_ids = rnd.sample(range(40), n)
            if rnd.random() < 0.5:  # consecutive host runs, shuffled
                base = rnd.randrange(10)
                host_ids = [base + i for i in range(n)]
                rnd.shuffle(host_ids)
            host_of = dict(zip(keys, host_ids))
            dst = rnd.sample(range(1, 64), n)
            busy = rnd.sample(range(8), rnd.choice([0, 2, 3]))
            with self.subTest(seed=seed, f=f, n=n):
                off = self._load_round_trip(False, f, keys, host_of, dst, busy)
                on = self._load_round_trip(True, f, keys, host_of, dst, busy)
                np.testing.assert_array_equal(on, off)


class TestContiguousStagedStores(unittest.TestCase):
    def _store_round_trip(self, contig, f, n, src_blocks, busy):
        rng = np.random.default_rng(11)
        store, manager, staged = _contig_staged(rows=8, f=f, contig=contig)
        mover = _ByteMover(store, staged, f, rows=8)
        pool = rng.integers(0, 256, (64 * f, 16), dtype=np.uint8)
        keys = [_key(200 + i) for i in range(n)]
        manager.prepare_store(keys, SimpleNamespace(req_id="r"))
        if busy:
            staged.rows.take(8)
            staged.rows.give([r for r in range(8) if r not in busy])
        staged.add_store_job(1, keys, src_blocks)
        if busy:
            out = rs.StagedStepOutput()
            staged.step(out)
            for pid, (blocks, rows) in out.packs.items():
                for block, row in zip(blocks, rows):
                    mover.staging[mover._sub(row)] = pool[mover._sub(block)]
                staged.on_fenced({pid: 2})
            mover._raiden(pool)
            staged.rows.give(busy)
        mover.drive(pool)
        for k, block in zip(keys, src_blocks):
            for i, h in enumerate(sub_hashes(k, f)):
                np.testing.assert_array_equal(mover.host[h], pool[block * f + i])
        # And back: load every key into fresh blocks.
        dst = list(range(64 - n, 64))
        for k in keys:
            for h in sub_hashes(k, f):
                store.entries[h].status = base.FakeBlockStatus.HOST
        manager.prepare_load(keys, SimpleNamespace(req_id="r2"))
        host_of = {k: 50 - i for i, k in enumerate(keys)}
        staged.add_load_job(
            2, keys, dst, "r2", host_block_ids=_host_ids_for(keys, host_of, f)
        )
        out_pool = np.zeros_like(pool)
        mover.drive(out_pool)
        for k, s_block, d_block in zip(keys, src_blocks, dst):
            np.testing.assert_array_equal(
                out_pool[d_block * f : (d_block + 1) * f],
                pool[s_block * f : (s_block + 1) * f],
            )
        return {h: v.tobytes() for h, v in mover.host.items()}, out_pool

    def test_stored_and_reloaded_kv_bitwise_identical(self):
        import random

        for seed in range(10):
            rnd = random.Random(seed)
            f = rnd.choice([1, 2])
            n = rnd.randrange(1, 12)
            src = rnd.sample(range(0, 64 - 12), n)
            busy = rnd.sample(range(8), rnd.choice([0, 2, 3]))
            with self.subTest(seed=seed, f=f, n=n):
                host_off, pool_off = self._store_round_trip(False, f, n, src, busy)
                host_on, pool_on = self._store_round_trip(True, f, n, src, busy)
                self.assertEqual(host_on, host_off)
                np.testing.assert_array_equal(pool_on, pool_off)

    def test_store_rows_ascend_with_prompt_order(self):
        store, manager, staged = _contig_staged(rows=8)
        staged.rows.take(8)
        staged.rows.give([6, 1, 7, 0, 5, 4])  # free runs [0..1], [4..7]
        keys = [_key(i) for i in range(3)]
        manager.prepare_store(keys, SimpleNamespace(req_id="r"))
        staged.add_store_job(1, keys, [30, 31, 32])
        out = _step(staged)
        ((_, (blocks, rows)),) = out.packs.items()
        self.assertEqual((blocks, rows), ([30, 31, 32], [4, 5, 6]))


class TestContiguousRowsConnector(unittest.TestCase):
    def test_hbm_block_alignment_skipped_with_contiguous_rows(self):
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        for contig in (False, True):
            s = object.__new__(TPURaidenOffloadingScheduler)
            s._staged = SimpleNamespace(contig_rows=contig)
            s._req_status = MagicMock()
            s._req_status.get.return_value = None
            s._align_load_blocks_to_host_order(SimpleNamespace(request_id="r"), None)
            self.assertEqual(s._req_status.get.called, not contig)

    def test_staged_meta_passes_host_block_ids(self):
        from vllm.v1.kv_offload.base import GPULoadStoreSpec

        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
        from vllm_torchtpu.offload.raiden_store import RaidenLoadStoreSpec

        s = object.__new__(TPURaidenOffloadingScheduler)
        staged = MagicMock()
        src = RaidenLoadStoreSpec([_key(1), _key(2)], host_block_ids=[9, 3])
        dst = GPULoadStoreSpec([5, 6], group_sizes=[2], block_indices=[0])
        meta = SimpleNamespace(
            store_jobs={},
            load_jobs={4: SimpleNamespace(src_spec=src, dst_spec=dst, req_id="r")},
            jobs_to_flush=set(),
        )
        s._build_staged_meta(meta, staged)
        staged.add_load_job.assert_called_once_with(
            4, src.keys, [5, 6], "r", pinned=True, host_block_ids=[9, 3]
        )
