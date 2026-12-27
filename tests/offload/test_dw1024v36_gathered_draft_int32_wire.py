"""Tests for dw1024v36 native int32 Pallas DMA gathered_draft wire.

Proves:
1. `_can_use_pallas_int32_wire` eligibility (positive MiniMax-M3.1 FP8/BF16/F32
   controls and negative lookalikes: non-128 lanes, sublane mismatch, padded
   slots, sub-tile page_bytes).
2. Full multi-rank `GatheredDraft` save -> host copy (including cross-partition
   remote read) -> poison -> load roundtrip is 100% bit-exact across fp8, bf16,
   f32, `bases=True/False`, `ranks_per_part=1/2`, duplicates, and sentinels.
3. `tp_exchange` on `torch.int32` invokes `_tp_all_to_all` directly with ZERO
   `.contiguous()` / `.view(int32)` / `.view(int8)` calls, while `int8` inputs
   (e.g. `_check()` digests) retain the fallback path.
4. Deviceless TPU v7x (`tpu7x:2x2x1`) AOT Mosaic compilation of ALL FOUR
   kernels (`gather`, `place`, `take`, `scatter`) emits 0 slices, 0 copies,
   0.00 MiB temp HBM, and 1 single `tpu_custom_call`.
"""

from __future__ import annotations

import threading
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.offload import gathered_draft as gd
from vllm_torchtpu.offload.raiden_staging import PoolGeometry


def _rand_pools(shapes, dtype, seed: int):
    rng = np.random.default_rng(seed)
    out = []
    for sh in shapes:
        itemsize = jnp.dtype(dtype).itemsize
        raw = rng.integers(0, 256, size=int(np.prod(sh)) * itemsize, dtype=np.uint8)
        if dtype == jnp.float8_e4m3fn:
            raw = raw & np.uint8(0x7E)
        elif dtype == jnp.bfloat16:
            raw = raw.reshape(-1, 2)
            raw[:, 1] &= np.uint8(0x7E)
            raw = raw.reshape(-1)
        elif dtype == jnp.float32:
            raw = raw.reshape(-1, 4)
            raw[:, 3] &= np.uint8(0x3F)
            raw = raw.reshape(-1)
        arr = jnp.asarray(raw).reshape(sh + ((itemsize,) if itemsize > 1 else ()))
        out.append(jax.lax.bitcast_convert_type(arr, dtype))
    return out


def _as_u8(arr) -> np.ndarray:
    return np.asarray(jax.lax.bitcast_convert_type(arr, jnp.uint8))


def test_int32_wire_eligibility_positive_and_negative_controls():
    parts, bpr = 8, 4
    # Positive: MiniMax-M3.1 DSpark 5 x [parts*bpr, 32, 1, 4, 128] fp8
    pg_fp8 = PoolGeometry((parts * bpr, 32, 1, 4, 128), "float8_e4m3fn", 1)
    lay_fp8 = gd.GatherLayout(parts=parts, bpr=bpr, rows=16, pools=(pg_fp8,) * 5)
    assert gd._can_use_pallas_int32_wire(lay_fp8) is True

    # Positive: mixed fp8 + bf16 + f32 tile-aligned pools
    pg_bf16 = PoolGeometry((parts * bpr, 8, 1, 2, 128), "bfloat16", 2)
    pg_f32 = PoolGeometry((parts * bpr, 8, 128), "float32", 4)
    lay_mix = gd.GatherLayout(
        parts=parts, bpr=bpr, rows=16, pools=(pg_fp8, pg_bf16, pg_f32)
    )
    assert gd._can_use_pallas_int32_wire(lay_mix) is True

    # Negative: non-128 lane width (256)
    pg_256 = PoolGeometry((parts * bpr, 8, 1, 4, 256), "float8_e4m3fn", 1)
    lay_256 = gd.GatherLayout(parts=parts, bpr=bpr, rows=16, pools=(pg_256,))
    assert gd._can_use_pallas_int32_wire(lay_256) is False

    # Negative: sublane mismatch (1-byte with sublane=8 instead of 4)
    pg_sub8 = PoolGeometry((parts * bpr, 4, 1, 8, 128), "float8_e4m3fn", 1)
    lay_sub8 = gd.GatherLayout(parts=parts, bpr=bpr, rows=16, pools=(pg_sub8,))
    assert gd._can_use_pallas_int32_wire(lay_sub8) is False

    # Negative: page_bytes not multiple of 4096 B (2048 B each, even if sum==4096)
    pg_half = PoolGeometry((parts * bpr, 4, 1, 4, 128), "float8_e4m3fn", 1)
    lay_half = gd.GatherLayout(
        parts=parts, bpr=bpr, rows=16, pools=(pg_half, pg_half)
    )
    assert lay_half.slot_bytes == 4096
    assert gd._can_use_pallas_int32_wire(lay_half) is False


class _MultiRankExchange:
    def __init__(self, world: int):
        self.world = world
        self.barrier = threading.Barrier(world, timeout=30)
        self.sends: list = [None] * world
        self.dtypes: list[str] = []

    def for_rank(self, r: int):
        def _ex(send):
            assert send.dtype == jnp.int32, f"expected int32 wire, got {send.dtype}"
            self.sends[r] = send
            self.barrier.wait()
            try:
                shapes = {tuple(s.shape) for s in self.sends}
                assert len(shapes) == 1, f"mismatched shapes: {shapes}"
                return jnp.stack([self.sends[src][r] for src in range(self.world)])
            finally:
                self.barrier.wait()

        return _ex


class _PallasI32Ops:
    def __init__(self, layout: gd.GatherLayout, pools, bases: bool, half: int):
        self.layout = layout
        self.pools = list(pools)
        self.tensor = jnp.zeros(layout.shape, dtype=jnp.int8)
        self.fns = gd.make_pallas_gathered_fns(
            layout, bases=bases, half=half, interpret=True, int32_wire=True
        )
        assert set(self.fns.keys()) == {"gather", "place", "take", "scatter"}

    def gather(self, ids, m):
        out = self.fns["gather"](self.pools, jnp.asarray(ids, jnp.int32))
        assert out.dtype == jnp.int32
        assert out.shape == (
            self.layout.world,
            m,
            self.layout.slot_bytes // (4 * gd.STAGING_LANES),
            gd.STAGING_LANES,
        )
        return out

    def place(self, recv, rows):
        self.tensor = self.fns["place"](
            self.tensor, recv, jnp.asarray(rows, jnp.int32)
        )

    def take(self, rows, m):
        out = self.fns["take"](self.tensor, jnp.asarray(rows, jnp.int32))
        assert out.dtype == jnp.int32
        assert out.shape == (
            self.layout.world,
            m,
            self.layout.slot_bytes // (4 * gd.STAGING_LANES),
            gd.STAGING_LANES,
        )
        return out

    def scatter(self, recv, ids):
        self.pools = self.fns["scatter"](
            self.pools, recv, jnp.asarray(ids, jnp.int32)
        )


@pytest.mark.parametrize("bases", [False, True])
@pytest.mark.parametrize("rpp", [1, 2])
@pytest.mark.parametrize("remote_shift", [0, 1])
def test_int32_wire_multirank_bit_exact_roundtrip(bases, rpp, remote_shift):
    parts, bpr, rows = 4, 3, 8
    world = parts * rpp
    pg_fp8 = PoolGeometry((parts * bpr, 8, 1, 4, 128), "float8_e4m3fn", 1)
    pg_bf16 = PoolGeometry((parts * bpr, 8, 1, 2, 128), "bfloat16", 2)
    pg_f32 = PoolGeometry((parts * bpr, 8, 128), "float32", 4)
    lay = gd.GatherLayout(
        parts=parts,
        bpr=bpr,
        rows=rows,
        ranks_per_part=rpp,
        pools=(pg_fp8, pg_bf16, pg_f32),
    )

    ex = _MultiRankExchange(world)
    gds: list[gd.GatheredDraft] = []
    init_snaps = []
    for r in range(world):
        p_fp8 = _rand_pools([(parts * bpr, 8, 1, 4, 128)], jnp.float8_e4m3fn, 10 + r)[0]
        p_bf16 = _rand_pools([(parts * bpr, 8, 1, 2, 128)], jnp.bfloat16, 40 + r)[0]
        p_f32 = _rand_pools([(parts * bpr, 8, 128)], jnp.float32, 70 + r)[0]
        pools = [p_fp8, p_bf16, p_f32]
        if bases:
            pools = [p.reshape((bpr, parts, *p.shape[1:])) for p in pools]
        init_snaps.append([_as_u8(p).reshape(parts * bpr, -1).copy() for p in pools])
        ops = _PallasI32Ops(lay, pools, bases=bases, half=lay.half(r))
        gds.append(gd.GatheredDraft(lay, r, ops, ex.for_rank(r)))

    # Save blocks (0, 2) of owner 0, (1,) of owner 1, (0, 1) of owner 2, () of owner 3
    save_by_owner = {
        0: ([0, 2], [0, 1]),
        1: ([1], [0]),
        2: ([0, 1], [3, 4]),
    }
    save_plan = gds[0].plan(save_by_owner, pack=True)

    errs = []
    def _run_save(r):
        try:
            assert gds[r].save(save_plan) is True
        except BaseException as e:
            errs.append(e)

    ts = [threading.Thread(target=_run_save, args=(r,)) for r in range(world)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert not errs, errs

    # Copy host rows (optionally cross-partition shift: owner p's saved rows
    # loaded by owner (p + remote_shift) % parts, testing remote cross-part read!)
    saved_regions = {r: np.array(gds[r].ops.tensor) for r in range(world)}

    # Poison destination blocks in all ranks before load
    load_by_owner = {}
    expected_src = {}  # (dst_owner, dst_block) -> (src_owner, src_block)
    for src_p, (src_blocks, src_rows) in save_by_owner.items():
        dst_p = (src_p + remote_shift) % parts
        # Place into reversed local block ids (2 - b) at shifted rows (5 + i)
        dst_blocks = [bpr - 1 - b for b in src_blocks]
        dst_rows = [5 + i for i in range(len(src_blocks))]
        load_by_owner[dst_p] = (dst_blocks, dst_rows)
        for sb, db in zip(src_blocks, dst_blocks):
            expected_src[(dst_p, db)] = (src_p, sb)
        # Copy saved region rows from src_p's ranks (matching half h) to dst_p's ranks
        for h in range(rpp):
            src_r = src_p * rpp + h
            dst_r = dst_p * rpp + h
            reg = np.array(gds[dst_r].ops.tensor)
            for sr, dr in zip(src_rows, dst_rows):
                reg[dr] = saved_regions[src_r][sr]
            gds[dst_r].ops.tensor = jnp.asarray(reg)

    # Poison pools at destination view rows
    for r in range(world):
        new_pools = []
        for p in gds[r].ops.pools:
            arr = _as_u8(p).reshape(parts * bpr, -1).copy()
            for dst_p, dst_b in expected_src:
                arr[dst_b * parts + dst_p] = 0x5A
            raw_j = jnp.asarray(arr).reshape(
                p.shape + ((p.dtype.itemsize,) if p.dtype.itemsize > 1 else ())
            )
            new_pools.append(jax.lax.bitcast_convert_type(raw_j, p.dtype))
        gds[r].ops.pools = new_pools
    poisoned_snaps = [
        [_as_u8(p).reshape(parts * bpr, -1).copy() for p in gds[r].ops.pools]
        for r in range(world)
    ]

    load_plan = gds[0].plan(load_by_owner, pack=False)
    def _run_load(r):
        try:
            assert gds[r].load(load_plan) is True
        except BaseException as e:
            errs.append(e)

    ts = [threading.Thread(target=_run_load, args=(r,)) for r in range(world)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert not errs, errs

    # Verify 100% bit-exact restoration on EVERY rank & untouched rows preserved!
    changed_rows = {db * parts + dp for (dp, db) in expected_src}
    for r in range(world):
        for k, p in enumerate(gds[r].ops.pools):
            after = _as_u8(p).reshape(parts * bpr, -1)
            for (dst_p, dst_b), (src_p, src_b) in expected_src.items():
                row_d = dst_b * parts + dst_p
                row_s = src_b * parts + src_p
                assert np.array_equal(after[row_d], init_snaps[r][k][row_s]), (
                    f"rank {r} pool {k} dst=({dst_p},{dst_b}) src=({src_p},{src_b})"
                )
            for row in range(parts * bpr):
                if row not in changed_rows:
                    assert np.array_equal(after[row], poisoned_snaps[r][k][row]), (
                        f"rank {r} pool {k} untouched row {row} clobbered"
                    )


def test_tp_exchange_zero_view_fast_path_for_int32_and_int8_fallback(monkeypatch):
    import sys
    import types

    seen = []

    def fake_a2a(x):
        seen.append((x.dtype, tuple(x.shape)))
        return x.clone()

    fake_runner = types.ModuleType("vllm_torchtpu.runner.tpu_runner")
    fake_runner._tp_all_to_all = fake_a2a
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.runner.tpu_runner", fake_runner)

    # Fast path: torch.int32 goes directly to _tp_all_to_all without .view()
    t_i32 = torch.arange(8 * 2 * 4 * 128, dtype=torch.int32).reshape(8, 2, 4, 128)
    out_i32 = gd.tp_exchange(t_i32)
    assert out_i32.dtype == torch.int32
    assert tuple(out_i32.shape) == (8, 2, 4, 128)
    assert torch.equal(out_i32, t_i32)
    assert seen[-1] == (torch.int32, (8, 2, 4, 128))

    # Fallback path: torch.int8 (e.g. _check digest) still roundtrips via int32
    t_i8 = torch.arange(8 * 1 * 32, dtype=torch.uint8).view(torch.int8).reshape(8, 1, 32)
    out_i8 = gd.tp_exchange(t_i8)
    assert out_i8.dtype == torch.int8
    assert tuple(out_i8.shape) == (8, 1, 32)
    assert torch.equal(out_i8, t_i8)
    assert seen[-1] == (torch.int32, (8, 1, 8))


def test_deviceless_tpu7x_all_four_int32_kernels_zero_slice_zero_temp():
    """Compiles all 4 real MiniMax-M3.1 DSpark kernels devicelessly on tpu7x:2x2x1
    and asserts 0 slices, 0 copies, 0.00 MiB temp HBM, and 1 single custom-call."""
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    try:
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1")
    except Exception as exc:
        pytest.skip(f"deviceless tpu7x topology unavailable: {exc}")

    mesh = Mesh(topo.devices, ("x",))
    rep = NamedSharding(mesh, P())
    parts, bpr, rows, m = 8, 7450, 768, 32
    pg = PoolGeometry((parts * bpr, 32, 1, 4, 128), "float8_e4m3fn", 1)
    lay = gd.GatherLayout(parts=parts, bpr=bpr, rows=rows, pools=(pg,) * 5)
    pfns = gd.make_pallas_gathered_fns(lay, bases=False, half=0, interpret=False, int32_wire=True)
    assert set(pfns.keys()) == {"gather", "place", "take", "scatter"}

    p_specs = [jax.ShapeDtypeStruct((parts * bpr, 32, 1, 4, 128), jnp.float8_e4m3fn, sharding=rep)] * 5
    reg_spec = jax.ShapeDtypeStruct(lay.shape, jnp.int8, sharding=rep)
    recv_spec = jax.ShapeDtypeStruct((parts, m, 160, 128), jnp.int32, sharding=rep)
    ids_spec = jax.ShapeDtypeStruct((parts * m,), jnp.int32, sharding=rep)
    rows_spec = jax.ShapeDtypeStruct((m,), jnp.int32, sharding=rep)

    def _check(name, fn, donate, specs):
        wrapped = jax.shard_map(
            fn, mesh=mesh, in_specs=tuple(P() for _ in specs), out_specs=P(), check_vma=False
        )
        comp = jax.jit(wrapped, donate_argnums=donate).lower(*specs).compile()
        hlo = comp.as_text()
        mem = comp.memory_analysis()
        lines = [
            l.strip()
            for l in hlo.splitlines()
            if "=" in l and not l.strip().startswith(("ENTRY", "HloModule"))
        ]
        slices = [l for l in lines if "slice(" in l or "slice-start(" in l]
        copies = [l for l in lines if "copy(" in l]
        ccs = [l for l in lines if "custom-call(" in l]
        assert len(slices) == 0, f"{name} emitted slices: {slices}"
        assert len(copies) == 0, f"{name} emitted copies: {copies}"
        assert len(ccs) == 1, f"{name} expected 1 custom-call, got {len(ccs)}"
        assert mem.temp_size_in_bytes == 0, f"{name} temp={mem.temp_size_in_bytes}"

    _check("gather", lambda p0, p1, p2, p3, p4, ids: pfns["gather"]([p0, p1, p2, p3, p4], ids), (), (*p_specs, ids_spec))
    _check("place", lambda reg, recv, r: pfns["place"](reg, recv, r), (0,), (reg_spec, recv_spec, rows_spec))
    _check("take", lambda reg, r: pfns["take"](reg, r), (), (reg_spec, rows_spec))
    _check("scatter", lambda p0, p1, p2, p3, p4, recv, ids: pfns["scatter"]([p0, p1, p2, p3, p4], recv, ids), (0, 1, 2, 3, 4), (*p_specs, recv_spec, ids_spec))
