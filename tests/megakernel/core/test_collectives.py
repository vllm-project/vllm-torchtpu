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
"""Standalone Pallas interpret tests for `vllm_torchtpu.megakernel.core.collectives`."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.core import AllReduceRing, collectives
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.megakernel.core.ops import BF16, F32, I32

_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_CHILD_TIMEOUT_S = 540
_TINY_TILES = Tiles(bank=128 << 10, nbd=10, nbe=6, ebank=256 << 10, vmem_mib=32)


class _BadPeerOffsetRing(AllReduceRing):
    """Negative-control ring using linearly dependent peer offsets `{5, 2, 5}`."""

    def ar_copies(self, slot, rnd_i: int):
        off = 5 if rnd_i in (0, 2) else (1 << rnd_i)
        bit = lax.rem(self.me >> rnd_i, 2)
        return [
            pltpu.make_async_remote_copy(
                src_ref=self.scr["send"].at[rnd_i, slot],
                dst_ref=self.scr["recv"].at[rnd_i, slot, bit],
                send_sem=self.scr["ar_ssem"].at[rnd_i, slot, 0],
                recv_sem=self.scr["ar_rsem"].at[rnd_i, slot, 0],
                device_id=(self.me ^ jnp.int32(off),),
                device_id_type=pl.DeviceIdType.MESH,
            )
        ]


def _spawn_with_cpu_devices(R: int, tag: str) -> None:
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        MALLOC_ARENA_MAX="2",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}={R}"]),
    )
    out = subprocess.run(
        [sys.executable or "python3", __file__, tag],
        env=env,
        capture_output=True,
        text=True,
        timeout=_CHILD_TIMEOUT_S,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]


def _stage_round_count(cp: collectives.CommParams) -> int:
    """Count intermediate BF16 roundings inside one `AllReduceRing.allreduce`."""
    if cp.HIER == collectives.HIER_AR2D:
        return 3
    if cp.HIER == collectives.HIER_EXACT_WIDTH:
        return 1
    if cp.HIER == 6:
        return 2 if cp.R == 8 else 3
    if cp.HIER == 3:
        return cp.N_HIER3 - 1
    if cp.HIER == 2:
        return 2
    if cp.HIER == 1 or cp.RSAG:
        return 1
    return 0


def _bf16_2layer_2slot_bound(
    x0_f64: np.ndarray, x1_f64: np.ndarray, n_stage: int
) -> float:
    """Derive worst-case `max_abs` error bound vs `float64` across 4 reductions.

    Each of 4 reductions applies `n_stage` BF16 roundings (`u = 2^-8`) at magnitude
    at most `step_bound`, and 4 `add_residual` calls round running sums bounded by
    `1, 2, 3, 4` times `step_bound` (`1 + 2 + 3 + 4 = 10`).
    """
    u_bf16 = 2.0**-8
    step_bound = float(
        max(
            np.max(np.sum(np.abs(x0_f64), axis=0)),
            np.max(np.sum(np.abs(x1_f64), axis=0)),
        )
    )
    return (4 * n_stage + 10) * u_bf16 * step_bound


def _execute_2layer_2slot_ring(
    R: int,
    *,
    hier: int,
    rsag: bool,
    war: int = 1,
    H: int = 1024,
    B: int = 4,
    seed: int = 42,
    heavy_tail: bool = False,
    traced_slot: bool = False,
    detect_races: bool = False,
    interpret: bool = True,
    ar2d_any16: bool = False,
    ar2d_single_slot: bool = False,
    skip: frozenset[str] = frozenset(),
    ring_cls: type[AllReduceRing] = AllReduceRing,
):
    """Run a 2-layer, 2-slot alternating schedule and drain all sends."""
    backend = "cpu" if interpret else "tpu"
    devs = jax.devices(backend)
    assert len(devs) >= R, (
        f"Expected >= {R} {backend.upper()} devices, found {len(devs)}"
    )

    tiles = dataclasses.replace(
        _TINY_TILES,
        hier=hier,
        rsag=rsag,
        war=war,
        mb8=2,
        ar2d_any16=ar2d_any16,
        ar2d_single_slot=ar2d_single_slot,
    )
    ex = ExecSpec(B=B, T=1, R=R, ctx=128, tiles=tiles, interpret=interpret)
    pc = H // 2 if war == 0 else None
    cp = collectives.comm_params(ex, tiles, H=H, PC=pc)
    scratch = {
        "res": pltpu.VMEM((ex.MB, H), F32),
        **collectives.ring_scratch(cp),
        **collectives.stage_scratch(cp),
    }
    s_names = list(scratch.keys())

    def pallas_body(x0_ref, x1_ref, out_ref, *scr_refs):
        scr = dict(zip(s_names, scr_refs))
        me = lax.axis_index("tp").astype(I32)
        ar = ring_cls(cp, scr, me, skip=skip)

        if ar.comm:
            barrier = pltpu.get_barrier_semaphore()
            for off in range(1, R):
                pl.semaphore_signal(
                    barrier,
                    1,
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(barrier, R - 1)

        scr["res"][...] = jnp.zeros((ex.MB, H), F32)
        if traced_slot:

            def _loop_body(step_idx, _):
                layer = lax.div(step_idx, 2)
                slot = lax.rem(step_idx, 2)
                src = lax.select(slot == 0, x0_ref[...], x1_ref[...])
                tot = ar.allreduce(slot, src, layer == 0)
                ar.add_residual(tot)
                return None

            lax.fori_loop(0, 4, _loop_body, None)
        else:
            for step_idx in range(4):
                layer = step_idx // 2
                slot = step_idx % 2
                first = jnp.bool_(layer == 0)
                src = x0_ref[...] if slot == 0 else x1_ref[...]
                tot = ar.allreduce(slot, src, first)
                ar.add_residual(tot)

        ar.drain_sends()
        out_ref[...] = scr["res"][...]

    call = pl.pallas_call(
        pallas_body,
        out_shape=jax.ShapeDtypeStruct((ex.MB, H), F32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[scratch[k] for k in s_names],
        compiler_params=pltpu.CompilerParams(collective_id=0),
        interpret=(
            pltpu.InterpretParams(detect_races=detect_races) if interpret else False
        ),
    )

    mesh = Mesh(np.array(devs[:R]), ("tp",))
    sharding = NamedSharding(mesh, P("tp"))
    step = jax.jit(
        jax.shard_map(
            lambda x0, x1: call(x0[0], x1[0])[None],
            mesh=mesh,
            in_specs=(P("tp"), P("tp")),
            out_specs=P("tp"),
            check_vma=False,
        )
    )

    k0, k1, kt = jax.random.split(jax.random.PRNGKey(seed), 3)
    x0 = jax.random.normal(k0, (R, ex.MB, H), dtype=BF16).astype(F32)
    x1 = jax.random.normal(k1, (R, ex.MB, H), dtype=BF16).astype(F32)
    if heavy_tail:
        sp = jax.random.bernoulli(kt, 0.05, (R, ex.MB, H)).astype(F32) * 8.0
        x0 = (x0 + sp).astype(BF16).astype(F32)
        x1 = (x1 - sp).astype(BF16).astype(F32)
        if ex.B < ex.MB:
            x0 = x0.at[:, ex.B :].set(F32(77.0))
            x1 = x1.at[:, ex.B :].set(F32(-55.0))
    if not interpret:
        x0 = jax.device_put(x0, sharding)
        x1 = jax.device_put(x1, sharding)
    out = np.asarray(jax.device_get(step(x0, x1)), dtype=np.float64)
    return (
        np.asarray(jax.device_get(x0[:, : ex.B]), dtype=np.float64),
        np.asarray(jax.device_get(x1[:, : ex.B]), dtype=np.float64),
        out[:, : ex.B],
        ex,
        cp,
        scratch,
    )


def _check_r8_modes_in_process() -> None:
    modes = [
        (0, False, 1, 1024),
        (0, True, 1, 1024),
        (0, True, 0, 2048),
        (1, False, 1, 1024),
        (2, False, 1, 1024),
        (3, False, 1, 1024),
        (6, False, 1, 1024),
        (6, False, 0, 2048),
    ]
    for hier, rsag, war, H in modes:
        for seed in (0, 17, 42):
            x0_f64, x1_f64, out_f64, _, cp, _ = _execute_2layer_2slot_ring(
                8, hier=hier, rsag=rsag, war=war, H=H, seed=seed, heavy_tail=True
            )
            host_sum_f64 = 2.0 * (np.sum(x0_f64, axis=0) + np.sum(x1_f64, axis=0))
            bound = _bf16_2layer_2slot_bound(x0_f64, x1_f64, _stage_round_count(cp))
            for r in range(8):
                max_abs = float(np.max(np.abs(out_f64[r] - host_sum_f64)))
                assert max_abs <= bound, (
                    f"seed={seed} hier={hier} rsag={rsag} war={war} rank={r}: "
                    f"max_abs={max_abs:.4e} > bound={bound:.4e}"
                )
    for b_odd in (1, 3, 5):
        for hier, rsag, war, H in (
            (0, True, 1, 1024),
            (0, True, 0, 2048),
            (3, False, 1, 1024),
            (6, False, 1, 1024),
        ):
            x0_f64, x1_f64, out_f64, _, cp, _ = _execute_2layer_2slot_ring(
                8, hier=hier, rsag=rsag, war=war, H=H, B=b_odd, seed=17, heavy_tail=True
            )
            host_sum_f64 = 2.0 * (np.sum(x0_f64, axis=0) + np.sum(x1_f64, axis=0))
            bound = _bf16_2layer_2slot_bound(x0_f64, x1_f64, _stage_round_count(cp))
            for r in range(8):
                assert float(np.max(np.abs(out_f64[r] - host_sum_f64))) <= bound
    # Traced-slot parity and DMA race detection for hier=6 on R=8 (4-round torus).
    _, _, out_py, _, _, _ = _execute_2layer_2slot_ring(
        8, hier=6, rsag=False, war=1, H=1024, B=4, seed=7, traced_slot=False
    )
    _, _, out_tr, _, _, _ = _execute_2layer_2slot_ring(
        8,
        hier=6,
        rsag=False,
        war=1,
        H=1024,
        B=4,
        seed=7,
        traced_slot=True,
        detect_races=True,
    )
    np.testing.assert_array_equal(out_tr, out_py)
    assert ipc.races is not None and not ipc.races.races_found

    for hier, rsag, war, H in (
        (0, False, 1, 1024),
        (0, True, 1, 1024),
        (3, False, 1, 1024),
    ):
        x0_f64, x1_f64, out_f64, _, cp, _ = _execute_2layer_2slot_ring(
            4, hier=hier, rsag=rsag, war=war, H=H, seed=23, heavy_tail=True
        )
        host_sum_f64 = 2.0 * (np.sum(x0_f64, axis=0) + np.sum(x1_f64, axis=0))
        bound = _bf16_2layer_2slot_bound(x0_f64, x1_f64, _stage_round_count(cp))
        for r in range(4):
            assert float(np.max(np.abs(out_f64[r] - host_sum_f64))) <= bound


def _check_r16_r32_hier6_in_process() -> None:
    """Verify multi-host 3-level torus RS+AG (`hier=6`) at R=16 and R=32."""
    for R, H in ((16, 1024), (32, 4096)):
        x0_f64, x1_f64, out_f64, _, cp, _ = _execute_2layer_2slot_ring(
            R,
            hier=6,
            rsag=False,
            war=1,
            H=H,
            B=3,
            seed=31,
            heavy_tail=True,
            detect_races=True,
        )
        assert ipc.races is not None and not ipc.races.races_found
        host_sum_f64 = 2.0 * (np.sum(x0_f64, axis=0) + np.sum(x1_f64, axis=0))
        bound = _bf16_2layer_2slot_bound(x0_f64, x1_f64, _stage_round_count(cp))
        for r in range(R):
            max_abs = float(np.max(np.abs(out_f64[r] - host_sum_f64)))
            assert max_abs <= bound, (
                f"R={R} hier=6 rank={r}: max_abs={max_abs:.4e} > bound={bound:.4e}"
            )


def _check_negative_control_in_process() -> None:
    x0_f64, x1_f64, bad_out, _, cp, _ = _execute_2layer_2slot_ring(
        8, hier=3, rsag=False, ring_cls=_BadPeerOffsetRing
    )
    assert np.all(np.isfinite(bad_out))
    host_sum_f64 = 2.0 * (np.sum(x0_f64, axis=0) + np.sum(x1_f64, axis=0))
    bound = _bf16_2layer_2slot_bound(x0_f64, x1_f64, _stage_round_count(cp))
    max_abs = float(np.max(np.abs(bad_out[0] - host_sum_f64)))
    assert max_abs > 10.0 * bound, (
        f"Negative control did not exceed bound: max_abs={max_abs:.4e} <= {bound:.4e}"
    )


def _check_r2_traced_slot_and_group_copies_in_process() -> None:
    for hier, rsag in ((0, False), (0, True), (3, False)):
        _, _, out_py, _, _, _ = _execute_2layer_2slot_ring(
            2, hier=hier, rsag=rsag, war=1, H=512, B=4, seed=7, traced_slot=False
        )
        _, _, out_tr, _, _, _ = _execute_2layer_2slot_ring(
            2, hier=hier, rsag=rsag, war=1, H=512, B=4, seed=7, traced_slot=True
        )
        np.testing.assert_array_equal(out_tr, out_py)

    devs = jax.devices("cpu")[:2]
    tiles = dataclasses.replace(_TINY_TILES, hier=0, rsag=False, war=1, mb8=2)
    ex = ExecSpec(B=4, T=1, R=2, ctx=128, tiles=tiles, interpret=True)
    cp = collectives.comm_params(ex, tiles, H=256)
    scr_shapes = [
        pltpu.VMEM((8, 128), BF16),
        pltpu.VMEM((8, 128), BF16),
        pltpu.SemaphoreType.DMA((1,)),
        pltpu.SemaphoreType.DMA((1,)),
    ]

    def _group_body(in_ref, out_ref, send_ref, recv_ref, ssem, rsem):
        me = lax.axis_index("tp").astype(I32)
        ar = AllReduceRing(cp, {}, me)
        send_ref[...] = in_ref[...]
        descs = ar.group_copies(lambda _off: send_ref, recv_ref, ssem, rsem, G=2)
        ar.exchange(descs)
        out_ref[...] = recv_ref[...]

    call = pl.pallas_call(
        _group_body,
        out_shape=jax.ShapeDtypeStruct((8, 128), BF16),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=scr_shapes,
        compiler_params=pltpu.CompilerParams(collective_id=1),
        interpret=pltpu.InterpretParams(),
    )
    step = jax.jit(
        jax.shard_map(
            lambda x: call(x[0])[None],
            mesh=Mesh(devs, ("tp",)),
            in_specs=(P("tp"),),
            out_specs=P("tp"),
            check_vma=False,
        )
    )
    x = jax.random.normal(jax.random.PRNGKey(19), (2, 8, 128), dtype=BF16)
    got, exp = np.asarray(step(x), dtype=np.float32), np.asarray(x, dtype=np.float32)
    np.testing.assert_array_equal(got[0], exp[1])
    np.testing.assert_array_equal(got[1], exp[0])

    # Negative control: reusing slot 0 on every layer triggers a DMA race.
    racy_scr = {
        "res": pltpu.VMEM((ex.MB, 256), F32),
        **collectives.ring_scratch(cp),
        **collectives.stage_scratch(cp),
    }
    racy_names = list(racy_scr.keys())

    def _racy_body(x_ref, out_ref, *scr_refs):
        scr = dict(zip(racy_names, scr_refs))
        me = lax.axis_index("tp").astype(I32)
        ar = AllReduceRing(cp, scr, me)
        barrier = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(
            barrier, 1, device_id=(me ^ 1,), device_id_type=pl.DeviceIdType.MESH
        )
        pl.semaphore_wait(barrier, 1)
        scr["res"][...] = jnp.zeros((ex.MB, 256), F32)

        def _layer_fn(lyr, _):
            val = (x_ref[...] * (lyr + 1).astype(F32)).astype(BF16).astype(F32)
            tot = ar.allreduce(0, val, lyr == 0)
            ar.add_residual(tot)
            return 0

        lax.fori_loop(0, 2, _layer_fn, 0)
        ar.drain_sends()
        out_ref[...] = scr["res"][...]

    racy_call = pl.pallas_call(
        _racy_body,
        out_shape=jax.ShapeDtypeStruct((ex.MB, 256), F32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[racy_scr[k] for k in racy_names],
        compiler_params=pltpu.CompilerParams(collective_id=0),
        interpret=pltpu.InterpretParams(detect_races=True, on_race="warn"),
    )
    racy_step = jax.jit(
        jax.shard_map(
            lambda x: racy_call(x[0])[None],
            mesh=Mesh(devs, ("tp",)),
            in_specs=(P("tp"),),
            out_specs=P("tp"),
            check_vma=False,
        )
    )
    x_racy = jax.random.normal(jax.random.PRNGKey(11), (2, ex.MB, 256), dtype=BF16)
    _ = jax.block_until_ready(racy_step(x_racy.astype(F32)))
    assert ipc.races is not None and ipc.races.races_found


def test_allreduce_ring_r1_and_skip_comm():
    """Verify `not self.comm` path (`R=1` and `skip={'comm'}`) rounds in-process."""
    for war in (1, 0):
        x0_f64, x1_f64, out_f64, _, cp, _ = _execute_2layer_2slot_ring(
            1, hier=0, rsag=False, war=war, H=512, B=3, seed=13
        )
        host_sum_f64 = 2.0 * (x0_f64[0] + x1_f64[0])
        bound = _bf16_2layer_2slot_bound(x0_f64, x1_f64, _stage_round_count(cp))
        assert float(np.max(np.abs(out_f64[0] - host_sum_f64))) <= bound

    x0_skip, x1_skip, out_skip, _, cp_skip, _ = _execute_2layer_2slot_ring(
        1,
        hier=0,
        rsag=False,
        war=1,
        H=512,
        B=4,
        seed=19,
        skip=frozenset({"comm"}),
    )
    host_sum_skip = 2.0 * (x0_skip[0] + x1_skip[0])
    bound_skip = _bf16_2layer_2slot_bound(x0_skip, x1_skip, _stage_round_count(cp_skip))
    assert float(np.max(np.abs(out_skip[0] - host_sum_skip))) <= bound_skip


def _execute_2layer_2slot_ar0s(
    *,
    H: int = 1024,
    B: int = 8,
    seed: int = 79,
    detect_races: bool = False,
    interpret: bool = True,
):
    """Run 2-layer, 2-slot `ar0s_start` + `ar0s_finish` at R=8 (`hier=2, war=1`)."""
    R = 8
    backend = "cpu" if interpret else "tpu"
    devs = jax.devices(backend)
    assert len(devs) >= R, (
        f"Expected >= {R} {backend.upper()} devices, found {len(devs)}"
    )
    tiles = dataclasses.replace(_TINY_TILES, hier=2, rsag=False, war=1, mb8=2)
    ex = ExecSpec(B=B, T=1, R=R, ctx=128, tiles=tiles, interpret=interpret)
    cp = collectives.comm_params(ex, tiles, H=H)
    scratch = {
        "res": pltpu.VMEM((ex.MB, H), F32),
        **collectives.ring_scratch(cp),
        **collectives.stage_scratch(cp),
    }
    s_names = list(scratch.keys())

    def pallas_body(x0_ref, x1_ref, out_ref, *scr_refs):
        scr = dict(zip(s_names, scr_refs))
        me = lax.axis_index("tp").astype(I32)
        ar = AllReduceRing(cp, scr, me)
        barrier = pltpu.get_barrier_semaphore()
        for off in range(1, R):
            pl.semaphore_signal(
                barrier, 1, device_id=(me ^ off,), device_id_type=pl.DeviceIdType.MESH
            )
        pl.semaphore_wait(barrier, R - 1)
        scr["res"][...] = jnp.zeros((ex.MB, H), F32)
        c_idx = lax.rem(me, 2)
        for step_idx in range(4):
            layer = step_idx // 2
            slot = step_idx % 2
            first = jnp.bool_(layer == 0)
            src_ref = x0_ref if slot == 0 else x1_ref
            for k in (0, 1):

                @pl.when(c_idx == k)
                def _(slot=slot, src_ref=src_ref, first=first, k=k):
                    ar.ar0s_start(slot, src_ref, first, k)

            tot = ar.ar0s_finish(slot, src_ref[...])
            ar.add_residual(ar.unfold(tot))
        ar.drain_sends()
        out_ref[...] = scr["res"][...]

    call = pl.pallas_call(
        pallas_body,
        out_shape=jax.ShapeDtypeStruct((ex.MB, H), F32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[scratch[k] for k in s_names],
        compiler_params=pltpu.CompilerParams(collective_id=0),
        interpret=(
            pltpu.InterpretParams(detect_races=detect_races) if interpret else False
        ),
    )
    mesh = Mesh(np.array(devs[:R]), ("tp",))
    sharding = NamedSharding(mesh, P("tp"))
    step = jax.jit(
        jax.shard_map(
            lambda x0, x1: call(x0[0], x1[0])[None],
            mesh=mesh,
            in_specs=(P("tp"), P("tp")),
            out_specs=P("tp"),
            check_vma=False,
        )
    )
    k0, k1, kt = jax.random.split(jax.random.PRNGKey(seed), 3)
    x0 = jax.random.normal(k0, (R, ex.MB, H), dtype=BF16).astype(F32)
    x1 = jax.random.normal(k1, (R, ex.MB, H), dtype=BF16).astype(F32)
    sp = jax.random.bernoulli(kt, 0.05, (R, ex.MB, H)).astype(F32) * 8.0
    x0 = (x0 + sp).astype(BF16).astype(F32)
    x1 = (x1 - sp).astype(BF16).astype(F32)
    if ex.B < ex.MB:
        x0 = x0.at[:, ex.B :].set(F32(77.0))
        x1 = x1.at[:, ex.B :].set(F32(-55.0))
    if not interpret:
        x0 = jax.device_put(x0, sharding)
        x1 = jax.device_put(x1, sharding)
    out = np.asarray(jax.device_get(step(x0, x1)), dtype=np.float64)
    return (
        np.asarray(jax.device_get(x0[:, : ex.B]), dtype=np.float64),
        np.asarray(jax.device_get(x1[:, : ex.B]), dtype=np.float64),
        out[:, : ex.B],
        cp,
    )


def _check_r8_ar0s_and_unfold_in_process() -> None:
    """Verify `ar0s_start` + `ar0s_finish` at R=8 (`hier=2, war=1`) and `unfold`."""
    R, H, B, seed = 8, 1024, 8, 79
    _, _, out_ar0s, _ = _execute_2layer_2slot_ar0s(
        H=H, B=B, seed=seed, detect_races=True, interpret=True
    )
    assert ipc.races is not None and not ipc.races.races_found

    x0_f64, x1_f64, out_ref, _, cp_ref, _ = _execute_2layer_2slot_ring(
        R, hier=2, rsag=False, war=1, H=H, B=B, seed=seed, heavy_tail=True
    )
    np.testing.assert_array_equal(out_ar0s, out_ref)
    host_sum_f64 = 2.0 * (np.sum(x0_f64, axis=0) + np.sum(x1_f64, axis=0))
    bound = _bf16_2layer_2slot_bound(x0_f64, x1_f64, _stage_round_count(cp_ref))
    for r in range(R):
        assert float(np.max(np.abs(out_ar0s[r] - host_sum_f64))) <= bound

    # Verify `unfold` on folded (`war=0`) and wide (`war=1`) payloads.
    tiles_fold = dataclasses.replace(_TINY_TILES, hier=0, rsag=False, war=0, mb8=2)
    ex_fold = ExecSpec(B=5, T=1, R=1, ctx=128, tiles=tiles_fold, interpret=True)
    cp_fold = collectives.comm_params(ex_fold, tiles_fold, H=1024, PC=512)
    ring_fold = AllReduceRing(cp_fold, {}, jnp.int32(0))
    raw = jnp.arange(5 * 1024, dtype=F32).reshape(5, 1024)
    folded = jnp.concatenate(
        [raw[:, :512], raw[:, 512:], jnp.zeros((cp_fold.PR - 10, 512), F32)], axis=0
    )
    np.testing.assert_array_equal(np.asarray(ring_fold.unfold(folded)), np.asarray(raw))


def _check_r8_ar2d_and_exact_width_in_process() -> None:
    """Verify `HIER_EXACT_WIDTH=5`, `HIER_AR2D=4` (`ar2d_any16`, `ar2d_single_slot`),
    and `AR0S-T` (`ar0s_start`/`ar0s_finish`) at R=8."""
    cases = [
        # (hier, war, H, B, ar2d_any16)
        (collectives.HIER_EXACT_WIDTH, 1, 1280, 8, False),  # [256x2, 128x6] uneven
        (collectives.HIER_EXACT_WIDTH, 1, 2560, 8, False),  # [384x4, 256x4] wide
        (collectives.HIER_EXACT_WIDTH, 0, 2560, 8, False),  # folded PC=1280
        (collectives.HIER_AR2D, 1, 1024, 64, False),  # MR%64==0
        (collectives.HIER_AR2D, 1, 1024, 48, True),  # ar2d_any16 MR=48 (pad_r)
        (collectives.HIER_AR2D, 1, 1024, 32, True),  # ar2d_any16 MR=32 (pad_q)
        (collectives.HIER_AR2D, 1, 1024, 80, True),  # ar2d_any16 MR=80 (pad_r + pad_q)
        (collectives.HIER_AR2D, 0, 2048, 16, True),  # folded PR=32, PC=1024 (pad_q)
    ]
    for hier, war, H, B, any16 in cases:
        seed = 71 + hier + war * 100 + B
        x0_f64, x1_f64, out_f64, _, cp, _ = _execute_2layer_2slot_ring(
            8,
            hier=hier,
            rsag=False,
            war=war,
            H=H,
            B=B,
            seed=seed,
            heavy_tail=True,
            ar2d_any16=any16,
        )
        host_sum_f64 = 2.0 * (np.sum(x0_f64, axis=0) + np.sum(x1_f64, axis=0))
        bound = _bf16_2layer_2slot_bound(x0_f64, x1_f64, _stage_round_count(cp))
        for r in range(8):
            max_abs = float(np.max(np.abs(out_f64[r] - host_sum_f64)))
            assert max_abs <= bound, (
                f"hier={hier} war={war} H={H} B={B} any16={any16} rank={r}: "
                f"max_abs={max_abs:.4e} > bound={bound:.4e}"
            )
        if hier == collectives.HIER_AR2D:
            _, _, out_single, _, cp_single, _ = _execute_2layer_2slot_ring(
                8,
                hier=hier,
                rsag=False,
                war=war,
                H=H,
                B=B,
                seed=seed,
                heavy_tail=True,
                detect_races=True,
                ar2d_any16=any16,
                ar2d_single_slot=True,
            )
            assert cp_single.AR2D_SINGLE_SLOT is True
            assert ipc.races is not None and not ipc.races.races_found
            np.testing.assert_array_equal(out_single, out_f64)
    _check_r8_ar0s_and_unfold_in_process()


def test_allreduce_ring_ar2d_and_exact_width_vs_float64():
    """Verify `HIER_EXACT_WIDTH=5`, `HIER_AR2D=4`, and `AR0S-T` at R=8."""
    if len(jax.devices("cpu")) < 8:
        _spawn_with_cpu_devices(8, "r8_ar2d_exact")
        return
    _check_r8_ar2d_and_exact_width_in_process()


def test_allreduce_ring_modes_vs_float64_host_sum():
    """Verify flat, RS+AG, and hier 1/2/3/6 at R=4 and R=8 against `numpy.float64`."""
    if len(jax.devices("cpu")) < 8:
        _spawn_with_cpu_devices(8, "r8_modes")
        return
    _check_r8_modes_in_process()


def test_allreduce_ring_hier6_multihost_vs_float64():
    """Verify 3-level torus RS+AG (`hier=6`) at R=16 (5 rounds) and R=32 (6 rounds)."""
    if len(jax.devices("cpu")) < 32:
        _spawn_with_cpu_devices(32, "r32_hier6")
        return
    _check_r16_r32_hier6_in_process()


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_allreduce_ring_hier6_r8_on_tpu():
    """Compile and execute `hier=6` via Mosaic (`interpret=False`) on 8 TPU devices."""
    devs = jax.devices("tpu")
    if len(devs) < 8:
        pytest.skip(f"Requires >= 8 TPU devices, found {len(devs)}")
    for war, H, B in ((1, 1024, 4), (0, 2048, 5)):
        x0_f64, x1_f64, out_f64, _, cp, _ = _execute_2layer_2slot_ring(
            8,
            hier=6,
            rsag=False,
            war=war,
            H=H,
            B=B,
            seed=29,
            heavy_tail=True,
            interpret=False,
        )
        host_sum_f64 = 2.0 * (np.sum(x0_f64, axis=0) + np.sum(x1_f64, axis=0))
        bound = _bf16_2layer_2slot_bound(x0_f64, x1_f64, _stage_round_count(cp))
        for r in range(8):
            max_abs = float(np.max(np.abs(out_f64[r] - host_sum_f64)))
            assert max_abs <= bound, (
                f"TPU R=8 hier=6 war={war} H={H} B={B} rank={r}: "
                f"max_abs={max_abs:.4e} > bound={bound:.4e}"
            )


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_allreduce_ring_ar2d_and_exact_width_r8_on_tpu():
    """Compile and execute `HIER_EXACT_WIDTH` and `HIER_AR2D` via Mosaic on 8 TPUs."""
    devs = jax.devices("tpu")
    if len(devs) < 8:
        pytest.skip(f"Requires >= 8 TPU devices, found {len(devs)}")
    cases = [
        (collectives.HIER_EXACT_WIDTH, 1, 1280, 8, False, False),
        (collectives.HIER_EXACT_WIDTH, 1, 2560, 8, False, False),
        (collectives.HIER_AR2D, 1, 1024, 64, False, False),
        (collectives.HIER_AR2D, 1, 1024, 48, True, False),
        (collectives.HIER_AR2D, 1, 1024, 32, True, True),
    ]
    for hier, war, H, B, any16, single_slot in cases:
        x0_f64, x1_f64, out_f64, _, cp, _ = _execute_2layer_2slot_ring(
            8,
            hier=hier,
            rsag=False,
            war=war,
            H=H,
            B=B,
            seed=37 + hier + B,
            heavy_tail=True,
            interpret=False,
            ar2d_any16=any16,
            ar2d_single_slot=single_slot,
        )
        host_sum_f64 = 2.0 * (np.sum(x0_f64, axis=0) + np.sum(x1_f64, axis=0))
        bound = _bf16_2layer_2slot_bound(x0_f64, x1_f64, _stage_round_count(cp))
        for r in range(8):
            max_abs = float(np.max(np.abs(out_f64[r] - host_sum_f64)))
            assert max_abs <= bound, (
                f"TPU R=8 hier={hier} war={war} H={H} B={B} any16={any16} "
                f"single_slot={single_slot} rank={r}: "
                f"max_abs={max_abs:.4e} > bound={bound:.4e}"
            )


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_allreduce_ring_ar0s_r8_on_tpu():
    """Compile and execute `ar0s_start` + `ar0s_finish` via Mosaic on 8 TPUs."""
    devs = jax.devices("tpu")
    if len(devs) < 8:
        pytest.skip(f"Requires >= 8 TPU devices, found {len(devs)}")
    x0_f64, x1_f64, out_f64, cp = _execute_2layer_2slot_ar0s(
        H=1024, B=8, seed=79, interpret=False
    )
    host_sum_f64 = 2.0 * (np.sum(x0_f64, axis=0) + np.sum(x1_f64, axis=0))
    bound = _bf16_2layer_2slot_bound(x0_f64, x1_f64, _stage_round_count(cp))
    for r in range(8):
        max_abs = float(np.max(np.abs(out_f64[r] - host_sum_f64)))
        assert max_abs <= bound, (
            f"TPU R=8 hier=2 war=1 ar0s rank={r}: "
            f"max_abs={max_abs:.4e} > bound={bound:.4e}"
        )


def test_allreduce_ring_wrong_peer_offset_negative_control():
    """Verify a wrong peer offset in `AllReduceRing` fails the `float64` bound."""
    if len(jax.devices("cpu")) < 8:
        _spawn_with_cpu_devices(8, "neg_ctrl")
        return
    _check_negative_control_in_process()


def test_allreduce_traced_slot_parity_and_group_copies():
    """Verify traced `slot` parity, 2-rank `group_copies`, and slot-reuse race check."""
    if len(jax.devices("cpu")) < 2:
        _spawn_with_cpu_devices(2, "r2_checks")
        return
    _check_r2_traced_slot_and_group_copies_in_process()


def test_comm_module_import_preserves_host_xla_flags():
    """Importing `collectives` or `test_collectives` must not mutate `XLA_FLAGS`."""
    sentinel = "--xla_cpu_enable_fast_math=false"
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS=sentinel)
    code = (
        "import importlib.util, os, sys; "
        "import vllm_torchtpu.megakernel.core.collectives; "
        "p = sys.argv[1]; "
        "spec = importlib.util.spec_from_file_location('tc_probe', p); "
        "assert spec is not None and spec.loader is not None; "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "got = os.environ.get('XLA_FLAGS', ''); "
        "assert got == sys.argv[2], f'XLA_FLAGS mutated to {got!r}'"
    )
    out = subprocess.run(
        [sys.executable or "python3", "-c", code, __file__, sentinel],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stdout + out.stderr


@pytest.mark.parametrize(
    "R,H,B,PC,want_war",
    [
        (32, 4096, 4, None, True),
        (32, 4096, 4, 16, True),
        (16, 4096, 4, None, False),
        (8, 4096, 4, None, False),
        (8, 4096, 4, 512, True),
        (8, 4096, 20, None, True),
        (8, 2048, 4, None, True),
    ],
)
def test_comm_params_hier6_auto_war(
    R: int, H: int, B: int, PC: int | None, want_war: bool
) -> None:
    """Verify automatic `WAR` selection (`war=-1`) for `hier=6` across R=8/16/32."""
    tiles = dataclasses.replace(_TINY_TILES, hier=6, rsag=False, war=-1, mb8=2)
    ex = ExecSpec(B=B, T=1, R=R, ctx=128, tiles=tiles, interpret=True)
    cp = collectives.comm_params(ex, tiles, H=H, PC=PC)
    assert cp.WAR is want_war


def test_comm_params_hier4_auto_war_prefers_valid_layout() -> None:
    """Auto `war=-1` for `hier=4` picks folded when only folded AR2D is valid."""
    tiles = dataclasses.replace(
        _TINY_TILES, hier=collectives.HIER_AR2D, rsag=False, war=-1, mb8=2
    )
    # B=16, H=2048, PC=512: MR=16 (invalid for ar2d_any16=False) vs PR=64 (valid),
    # with equal payload MR*H == PR*PC == 32768.
    ex = ExecSpec(B=16, T=1, R=8, ctx=128, tiles=tiles, interpret=True)
    cp = collectives.comm_params(ex, tiles, H=2048, PC=512)
    assert cp.WAR is False
    assert (cp.AR_R, cp.AR_C) == (64, 512)

    # B=64, H=2048, PC=256: only wide AR2D (MR=64, H=2048) is valid.
    ex_wide = ExecSpec(B=64, T=1, R=8, ctx=128, tiles=tiles, interpret=True)
    cp_wide = collectives.comm_params(ex_wide, tiles, H=2048, PC=256)
    assert cp_wide.WAR is True
    assert (cp_wide.AR_R, cp_wide.AR_C) == (64, 2048)


@pytest.mark.parametrize(
    "R,hier,rsag,war,H,PR,PC,match",
    [
        (8, 0, True, 1, 512, 4, 512, "multiple of 128"),
        (8, 0, True, 0, 512, None, None, "multiple of 128"),
        (8, 6, False, 1, 512, 4, 512, "positive multiple of 1024"),
        (8, 6, False, 0, 512, None, None, "positive multiple of 1024"),
        (8, 6, False, 1, 1028, None, 1028, "positive multiple of 1024"),
        (32, 6, False, 1, 2048, None, None, "positive multiple of 4096"),
        (32, 6, False, 1, 16, None, 16, "positive multiple of 4096"),
        (32, 6, False, 1, 4100, None, 4100, "positive multiple of 4096"),
        (4, 6, False, 1, 1024, None, None, "unsupported all-reduce"),
        (6, 6, False, 1, 768, None, None, "unsupported all-reduce"),
        (64, 6, False, 1, 8192, None, None, "unsupported all-reduce"),
        (3, 0, False, 1, 768, None, None, "unsupported all-reduce"),
        (3, 0, True, 1, 768, None, None, "unsupported all-reduce"),
        (6, 0, False, 1, 768, None, None, "unsupported all-reduce"),
        (6, 3, False, 1, 768, None, None, "unsupported all-reduce"),
        (4, 1, False, 1, 1024, None, None, "unsupported all-reduce"),
        (4, 2, False, 1, 1024, None, None, "unsupported all-reduce"),
        (8, -1, False, 1, 1024, None, None, "unsupported all-reduce"),
        (8, 7, False, 1, 1024, None, None, "unsupported all-reduce"),
        (8, 99, False, 1, 1024, None, None, "unsupported all-reduce"),
        (
            8,
            collectives.HIER_EXACT_WIDTH,
            False,
            1,
            512,
            None,
            None,
            "divisible by 128",
        ),
        (8, collectives.HIER_AR2D, False, 1, 512, None, None, "aligned"),
        (
            4,
            collectives.HIER_AR2D,
            False,
            1,
            1024,
            None,
            None,
            "unsupported all-reduce",
        ),
        (8, 2, False, 1, 128, None, None, "hier=2 requires HC2=64 divisible by 128"),
        (8, 0, False, 1, 512, None, 300, "divisible by column chunk PC=300"),
        (8, 0, False, 0, 1024, 4, 512, "folded rows PR=4 must be >= B \\* HPC = 8"),
    ],
)
def test_comm_params_invalid_raises_config_error(
    R: int,
    hier: int,
    rsag: bool,
    war: int,
    H: int,
    PR: int | None,
    PC: int | None,
    match: str,
) -> None:
    tiles = dataclasses.replace(_TINY_TILES, hier=hier, rsag=rsag, war=war, mb8=2)
    ex = ExecSpec(B=4, T=1, R=R, ctx=128, tiles=tiles, interpret=True)
    with pytest.raises(MegakernelConfigError, match=match):
        collectives.comm_params(ex, tiles, H=H, PR=PR, PC=PC)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "r8_modes":
            _check_r8_modes_in_process()
        elif sys.argv[1] == "neg_ctrl":
            _check_negative_control_in_process()
        elif sys.argv[1] == "r2_checks":
            _check_r2_traced_slot_and_group_copies_in_process()
        elif sys.argv[1] == "r32_hier6":
            _check_r16_r32_hier6_in_process()
        elif sys.argv[1] == "r8_ar2d_exact":
            _check_r8_ar2d_and_exact_width_in_process()
