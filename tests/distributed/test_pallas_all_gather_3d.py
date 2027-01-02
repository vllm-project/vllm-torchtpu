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
"""CPU & TPU-export unit tests for 4-color micro-batched open-line 3D AG."""

import os
import subprocess
import sys
from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.distributed import ep_mesh
from vllm_torchtpu.distributed import pallas_all_gather_3d as pag

_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_RAN_CPU_BY_N: dict[int, subprocess.CompletedProcess[str]] = {}


def _spawn_cpu_pytest(n: int, target: str) -> subprocess.CompletedProcess[str]:
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}={n}"]),
        _VLLM_CPU_CHILD=str(n),
    )
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=short", target],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _require_cpu_devices(
    n: int, request: pytest.FixtureRequest
) -> list[jax.Device] | None:
    devs = jax.devices("cpu")
    if len(devs) == n:
        return devs
    child_target = os.environ.get("_VLLM_CPU_CHILD")
    if child_target is not None:
        if child_target == str(n):
            raise RuntimeError(
                f"Expected {n} CPU devices in child process, got {len(devs)}"
            )
        pytest.skip(f"Child targeted {child_target} CPU devices; test requires {n}")
    if request.config.option.keyword or len(request.session.items) <= 4:
        proc = _spawn_cpu_pytest(n, f"{__file__}::{request.node.name}")
    else:
        proc = _RAN_CPU_BY_N.get(n)
        if proc is None:
            proc = _spawn_cpu_pytest(n, __file__)
            _RAN_CPU_BY_N[n] = proc
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-5000:]
    return None


def _coords(n: int, extents: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    ex, ey, ez = extents
    return [(i % ex, (i // ex) % ey, i // (ex * ey)) for i in range(n)]


def _simulate_event_schedule(
    x_by_rank: np.ndarray, plan: pag.AG3DPlan, row_unit: int
) -> tuple[np.ndarray, float]:
    """Bit-exact numpy simulator mirroring _kernel's exact event schedule."""
    n, m_loc, k = x_by_rank.shape
    splits, active_orders = pag.assign_row_splits(
        m_loc, plan.weights, plan.orders, row_unit=row_unit
    )
    events, num_slots, wall = pag.build_ag3d_schedule(
        plan.extents, active_orders, splits, row_unit=row_unit
    )
    out = np.zeros((n, n, m_loc, k), dtype=x_by_rank.dtype)
    for me in range(n):
        out[me, me] = x_by_rank[me]

    extents = plan.extents
    dev_at = plan.dev_at
    # Track exact writes per (rank, src_rank, r_start, r_width).
    written = {(me, me, ev.r_start, ev.r_width) for me in range(n) for ev in events}
    in_flight: dict[int, list[tuple[int, int, int, int, int]]] = {}

    def _drain(slot: int) -> None:
        for peer, s_rank, r0, r1, sender in in_flight.pop(slot, []):
            key = (peer, s_rank, r0, r1 - r0)
            assert key not in written, f"duplicate write to {key} from {sender}"
            out[peer, s_rank, r0:r1, :] = out[sender, s_rank, r0:r1, :]
            written.add(key)

    for ev in events:
        if ev.slot in in_flight:
            _drain(ev.slot)
        d = ev.axis
        ext = extents[d]
        s = ev.step
        r0, r1 = ev.r_start, ev.r_start + ev.r_width
        pending: list[tuple[int, int, int, int, int]] = []
        for me in range(n):
            mc = plan.coords_table[me]
            for direction in (1, -1):
                if direction == 1:
                    can_send = mc[d] < ext - 1 and mc[d] - s >= 0
                    src_d = mc[d] - s
                else:
                    can_send = mc[d] > 0 and mc[d] + s < ext
                    src_d = mc[d] + s
                if not can_send:
                    continue
                pc = list(mc)
                pc[d] = mc[d] + direction
                peer = dev_at[pc[0]][pc[1]][pc[2]]
                for pref in ev.prefixes:
                    sc = list(mc)
                    for pd, pv in zip(ev.processed, pref):
                        sc[pd] = pv
                    sc[d] = src_d
                    s_rank = dev_at[sc[0]][sc[1]][sc[2]]
                    assert (me, s_rank, ev.r_start, ev.r_width) in written, (
                        f"sender {me} missing ({s_rank}, {ev.r_start}:{ev.r_width}) "
                        f"at slot={ev.slot} p={ev.phase} s={ev.step}"
                    )
                    pending.append((peer, s_rank, r0, r1, me))
        in_flight[ev.slot] = pending

    for slot in range(num_slots):
        _drain(slot)

    assert len(written) == n * n * num_slots
    return out.reshape(n, n * m_loc, k), wall


@pytest.mark.parametrize(
    "n,extents,m_loc,row_unit,min_eff",
    [
        (8, (2, 2, 2), 1024, 16, 0.90),
        (16, (2, 2, 4), 512, 16, 0.75),
        (16, (2, 2, 4), 256, 16, 0.75),
        (32, (2, 4, 4), 256, 16, 0.75),
        (32, (2, 4, 4), 64, 16, 0.65),
    ],
)
def test_plan_balance_efficiency_and_exact_rank_order(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    row_unit: int,
    min_eff: float,
) -> None:
    canon = _coords(n, extents)
    rng = np.random.default_rng(17)
    scrambled = list(canon)
    rng.shuffle(scrambled)
    for coords in (canon, scrambled):
        plan, _ = pag.make_ag3d_plan(coords)
        assert plan is not None
        assert plan.extents == extents
        # Exact theoretical 3.00x link balance on ideal weights.
        ideal = [(0, w) for w in plan.weights]
        loads = pag.compute_link_loads(extents, plan.orders, ideal)
        assert loads[0] == loads[1] == loads[2]
        assert (n - 1) * sum(plan.weights) / loads[0] == pytest.approx(3.0)

        # Bit-exact simulation + efficiency vs ideal 3-link corner roof.
        k = 128
        x = (
            (np.arange(n * m_loc * k, dtype=np.int32) % 113 - 56)
            .astype(np.int8)
            .reshape(n, m_loc, k)
        )
        got, wall = _simulate_event_schedule(x, plan, row_unit)
        want = np.broadcast_to(x.reshape(1, n * m_loc, k), (n, n * m_loc, k))
        assert np.array_equal(got, want)
        ideal_roof = ((n - 1) * m_loc) / 3.0
        eff = ideal_roof / wall
        assert eff >= min_eff, (
            f"n={n} m_loc={m_loc} eff={eff:.3f} < {min_eff} "
            f"(wall={wall}, roof={ideal_roof})"
        )


def test_make_ag3d_plan_rejects_bad_topology() -> None:
    assert pag.make_ag3d_plan([(0, 0, 0)] * 4)[0] is None
    bad = _coords(16, (2, 2, 4))
    bad[0] = bad[1]
    assert pag.make_ag3d_plan(bad)[0] is None
    assert pag.make_ag3d_plan([(i, 0, 0) for i in range(16)])[0] is None


@pytest.mark.parametrize(
    "n,extents,m_loc",
    [
        (8, (2, 2, 2), 1024),
        (8, (2, 2, 2), 512),
        (8, (2, 2, 2), 256),
        (16, (2, 2, 4), 512),
        (16, (2, 2, 4), 256),
        (16, (2, 2, 4), 128),
        (32, (2, 4, 4), 256),
        (32, (2, 4, 4), 128),
        (32, (2, 4, 4), 64),
    ],
)
def test_default_ag3d_i8_64_row_alignment(
    n: int, extents: tuple[int, int, int], m_loc: int
) -> None:
    """Every default event slice must satisfy Mosaic's 64-row i8 tile alignment."""
    plan, _ = pag.make_ag3d_plan(_coords(n, extents))
    assert plan is not None
    row_unit = pag._select_row_unit(m_loc, 1, extents)
    assert row_unit == 64
    splits = pag.compute_row_splits(m_loc, plan.weights, row_unit=row_unit)
    num_mb = pag._select_micro_batches(splits, row_unit, extents)
    events, _, _ = pag.build_ag3d_schedule(
        extents,
        plan.orders[: len(splits)],
        splits,
        row_unit=row_unit,
        num_mb=num_mb,
    )
    assert events
    for ev in events:
        assert ev.r_start % 64 == 0, (
            f"unaligned r_start={ev.r_start} for n={n} m_loc={m_loc}"
        )
        assert ev.r_width % 64 == 0, (
            f"unaligned r_width={ev.r_width} for n={n} m_loc={m_loc}"
        )


@pytest.mark.parametrize(
    "n,extents,m_loc",
    [
        (8, (2, 2, 2), 1024),
        (16, (2, 2, 4), 512),
        (32, (2, 4, 4), 256),
    ],
)
def test_ag3d_prefix_run_coalescing_exact(
    n: int, extents: tuple[int, int, int], m_loc: int
) -> None:
    ex, ey, ez = extents
    x_minor = [(i % ex, (i // ex) % ey, i // (ex * ey)) for i in range(n)]
    z_minor = [(i // (ey * ez), (i // ez) % ey, i % ez) for i in range(n)]
    for coords in (x_minor, z_minor):
        plan, _ = pag.make_ag3d_plan(coords)
        assert plan is not None
        strides = pag._find_axis_strides(plan)
        assert strides is not None
        ru = pag._select_row_unit(m_loc, 1, plan.extents)
        splits = pag.compute_row_splits(m_loc, plan.weights, row_unit=ru)
        nmb = pag._select_micro_batches(splits, ru, plan.extents)
        events, _, _ = pag.build_ag3d_schedule(
            plan.extents,
            plan.orders[: len(splits)],
            splits,
            row_unit=ru,
            num_mb=nmb,
        )
        old_calls = 0
        new_calls = 0
        for ev in events:
            runs = pag._event_prefix_runs(ev, strides)
            old_calls += len(ev.prefixes)
            new_calls += len(runs)
            # Verify exact set bijection for every (me, src_d) rank.
            for me in range(n):
                mc = plan.coords_table[me]
                for axis_val in range(plan.extents[ev.axis]):
                    want = set()
                    for pref in ev.prefixes:
                        sc = list(mc)
                        for pd, pv in zip(ev.processed, pref):
                            sc[pd] = pv
                        sc[ev.axis] = axis_val
                        want.add(plan.dev_at[sc[0]][sc[1]][sc[2]])
                    bc = list(mc)
                    for pd in ev.processed:
                        bc[pd] = 0
                    bc[ev.axis] = axis_val
                    base_rank = plan.dev_at[bc[0]][bc[1]][bc[2]]
                    got = []
                    for off0, k_ranks in runs:
                        got.extend(range(base_rank + off0, base_rank + off0 + k_ranks))
                    assert len(got) == len(want)
                    assert set(got) == want
        assert new_calls < old_calls

    # Scrambled coordinates must safely return None (single-rank fallback).
    rng = np.random.default_rng(7)
    scrambled = list(x_minor)
    rng.shuffle(scrambled)
    splan, _ = pag.make_ag3d_plan(scrambled)
    assert splan is not None
    assert pag._find_axis_strides(splan) is None


@pytest.mark.parametrize(
    "n,extents,m_loc",
    [
        (8, (2, 2, 2), 1024),
        (16, (2, 2, 4), 512),
        (32, (2, 4, 4), 256),
    ],
)
def test_ag3d_work_hbm_perm_and_contiguous_dma_exact(
    n: int, extents: tuple[int, int, int], m_loc: int
) -> None:
    ex, ey, ez = extents
    x_minor = [(i % ex, (i // ex) % ey, i // (ex * ey)) for i in range(n)]
    z_minor = [(i // (ey * ez), (i // ez) % ey, i % ez) for i in range(n)]
    rng = np.random.default_rng(13)
    scrambled = list(x_minor)
    rng.shuffle(scrambled)
    for coords in (x_minor, z_minor, scrambled):
        plan, _ = pag.make_ag3d_plan(coords)
        assert plan is not None
        ru = pag._select_row_unit(m_loc, 1, plan.extents)
        splits = pag.compute_row_splits(m_loc, plan.weights, row_unit=ru)
        nmb = pag._select_micro_batches(splits, ru, plan.extents)
        orders = plan.orders[: len(splits)]
        events, _, _ = pag.build_ag3d_schedule(
            plan.extents, orders, splits, row_unit=ru, num_mb=nmb
        )
        rank_of_pos, pos_of_rank = pag.build_ag3d_slot_perm_tables(plan, orders)
        for c, order in enumerate(orders):
            o0, o1, o2 = order
            e0, e1 = plan.extents[o0], plan.extents[o1]
            # Exact inverse permutation.
            for r in range(n):
                assert rank_of_pos[c, pos_of_rank[c, r]] == r
            for ev in events:
                if ev.color != c:
                    continue
                for me in range(n):
                    mc = plan.coords_table[me]
                    for d_coord in range(plan.extents[ev.axis]):
                        want = set()
                        for pref in ev.prefixes:
                            sc = list(mc)
                            for pd, pv in zip(ev.processed, pref):
                                sc[pd] = pv
                            sc[ev.axis] = d_coord
                            want.add(plan.dev_at[sc[0]][sc[1]][sc[2]])
                        if ev.phase == 0:
                            pos0 = mc[o2] * (e1 * e0) + mc[o1] * e0 + d_coord
                            k_ranks = 1
                        elif ev.phase == 1:
                            pos0 = mc[o2] * (e1 * e0) + d_coord * e0
                            k_ranks = e0
                        else:
                            pos0 = d_coord * (e1 * e0)
                            k_ranks = e1 * e0
                        got = [
                            int(rank_of_pos[c, p]) for p in range(pos0, pos0 + k_ranks)
                        ]
                        assert len(got) == len(want)
                        assert set(got) == want


@pytest.mark.parametrize(
    "n,extents,m_loc,k,dtype",
    [
        (8, (2, 2, 2), 1024, 8320, jnp.int8),
        (16, (2, 2, 4), 512, 8320, jnp.int8),
        (16, (2, 2, 4), 512, 8192, jnp.bfloat16),
        (32, (2, 4, 4), 256, 8320, jnp.int8),
        (32, (2, 4, 4), 256, 8192, jnp.bfloat16),
    ],
)
def test_pallas_3d_all_gather_work_hbm_tpu_export(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    k: int,
    dtype: jnp.dtype,
    request: pytest.FixtureRequest,
) -> None:
    devs = _require_cpu_devices(n, request)
    if devs is None:
        return
    plan, _ = pag.make_ag3d_plan(_coords(n, extents))
    assert plan is not None
    mesh = Mesh(np.array(devs), ("ep",))
    sharded_fn = jax.shard_map(
        lambda x: pag.pallas_3d_all_gather_jax(x, "ep", plan, work_hbm_override=True),
        mesh=mesh,
        in_specs=(P("ep", None),),
        out_specs=P("ep", None),
        check_vma=False,
    )
    exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
        jax.ShapeDtypeStruct((n * m_loc, k), dtype)
    )
    assert exp.out_avals[0].shape == (n * n * m_loc, k)
    assert exp.out_avals[0].dtype == dtype


@pytest.mark.parametrize(
    "n,extents,m_loc,k,dtype",
    [
        (8, (2, 2, 2), 1024, 8320, jnp.int8),
        (16, (2, 2, 4), 512, 8320, jnp.int8),
        (16, (2, 2, 4), 512, 8192, jnp.bfloat16),
        (32, (2, 4, 4), 256, 8320, jnp.int8),
        (32, (2, 4, 4), 64, 8320, jnp.int8),
        (32, (2, 4, 4), 256, 8192, jnp.bfloat16),
    ],
)
def test_pallas_3d_all_gather_tpu_export(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    k: int,
    dtype: jnp.dtype,
    request: pytest.FixtureRequest,
) -> None:
    devs = _require_cpu_devices(n, request)
    if devs is None:
        return
    plan, _ = pag.make_ag3d_plan(_coords(n, extents))
    assert plan is not None
    mesh = Mesh(np.array(devs), ("ep",))
    sharded_fn = jax.shard_map(
        lambda x: pag.pallas_3d_all_gather_jax(x, "ep", plan),
        mesh=mesh,
        in_specs=(P("ep", None),),
        out_specs=P("ep", None),
        check_vma=False,
    )
    exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
        jax.ShapeDtypeStruct((n * m_loc, k), dtype)
    )
    assert exp.out_avals[0].shape == (n * n * m_loc, k)
    assert exp.out_avals[0].dtype == dtype


def test_ag3d_i8_unaligned_m_loc_falls_back_to_all_gather(
    request: pytest.FixtureRequest,
) -> None:
    devs = _require_cpu_devices(16, request)
    if devs is None:
        return
    plan, _ = pag.make_ag3d_plan(_coords(16, (2, 2, 4)))
    assert plan is not None
    mesh = Mesh(np.array(devs), ("ep",))
    sharded_fn = jax.shard_map(
        lambda x: pag.pallas_3d_all_gather_jax(x, "ep", plan),
        mesh=mesh,
        in_specs=(P("ep", None),),
        out_specs=P("ep", None),
        check_vma=False,
    )
    # 5632 / 16 = 352 -> width 96 (% 64 != 0) must fall back to all_gather.
    exp_fb = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
        jax.ShapeDtypeStruct((16 * 352, 8320), jnp.int8)
    )
    mlir_fb = exp_fb.mlir_module()
    assert "tpu_custom_call" not in mlir_fb
    assert "all_gather" in mlir_fb
    # 5120 / 16 = 320 -> widths [64,64,128,64] stays on AG3D custom call.
    exp_ok = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
        jax.ShapeDtypeStruct((16 * 320, 8320), jnp.int8)
    )
    assert "tpu_custom_call" in exp_ok.mlir_module()


def test_ag3d_16ch_3c_plan_eff_and_vmem() -> None:
    base, _ = pag.make_ag3d_plan(_coords(16, (2, 2, 4)))
    assert base is not None
    p3 = pag._resolve_effective_ag3d_plan(base, use_16ch_3c=True)
    assert p3.orders == ((0, 1, 2), (2, 0, 1), (2, 1, 0))
    assert p3.weights == (2, 3, 3)

    sp = pag.compute_row_splits(512, p3.weights, row_unit=64)
    assert [w for _, w in sp] == [128, 192, 192]
    evs, ns, wall = pag.build_ag3d_schedule(
        (2, 2, 4), p3.orders, sp, row_unit=64, num_mb=3
    )
    eff = ((16 - 1) * 512 / 3.0) / wall
    assert eff >= 0.92, f"eff={eff:.4f} < 0.92"
    assert ns == 8
    slot_meta = {}
    for ev in evs:
        slot_meta.setdefault(ev.slot, (ev.color, ev.r_start, ev.r_width))
    rop, _ = pag.build_ag3d_slot_perm_tables(p3, p3.orders)
    assert np.array_equal(rop[0], np.arange(16, dtype=np.int32))
    non_id_rows = sum(rw for c, _, rw in slot_meta.values() if c != 0)
    assert non_id_rows == 384
    assert 16 * non_id_rows * 8320 * 1 / (1024 * 1024) == pytest.approx(48.75)
    assert 16 * non_id_rows * 8192 * 2 / (1024 * 1024) == pytest.approx(96.0)

    for ext in ((4, 2, 2), (2, 4, 2)):
        pp, _ = pag.make_ag3d_plan(_coords(16, ext))
        assert pp is not None
        p_alt = pag._resolve_effective_ag3d_plan(pp, use_16ch_3c=True)
        assert p_alt.weights == (2, 3, 3)
        assert len({o[0] for o in p_alt.orders}) == 2

    for tok in (2048, 4096, 5120, 6144):
        sp_t = pag.compute_row_splits(tok // 16, p3.weights, row_unit=64)
        assert all(s % 64 == 0 and w % 64 == 0 for s, w in sp_t)


def test_ag3d_work_vmem_scatter_runs_exact() -> None:
    plan, _ = pag.make_ag3d_plan(_coords(32, (2, 4, 4)))
    assert plan is not None
    rop, _ = pag.build_ag3d_slot_perm_tables(plan, plan.orders)
    total_runs = 0
    for c in range(1, len(plan.orders)):
        runs = pag._build_scatter_runs(rop[c])
        total_runs += len(runs)
        out = np.empty(32, dtype=np.int32)
        for pos0, dst0, run_len in runs:
            out[pos0 : pos0 + run_len] = np.arange(dst0, dst0 + run_len, dtype=np.int32)
        assert np.array_equal(out, rop[c])
    assert total_runs == 80


@pytest.mark.parametrize(
    "n,extents,m_loc,k,dtype,use_3c,want_limit",
    [
        (8, (2, 2, 2), 1024, 8320, jnp.int8, False, 96 * 1024 * 1024),
        (8, (2, 2, 2), 1024, 8192, jnp.bfloat16, False, 96 * 1024 * 1024),
        (16, (2, 2, 4), 512, 8320, jnp.int8, False, 96 * 1024 * 1024),
        (16, (2, 2, 4), 512, 8192, jnp.bfloat16, False, None),  # 128 MiB -> fallback
        (16, (2, 2, 4), 512, 8320, jnp.int8, True, 96 * 1024 * 1024),
        (16, (2, 2, 4), 512, 8192, jnp.bfloat16, True, 104 * 1024 * 1024),
        (32, (2, 4, 4), 256, 8320, jnp.int8, False, 96 * 1024 * 1024),
        (32, (2, 4, 4), 64, 8320, jnp.int8, False, 96 * 1024 * 1024),
        (32, (2, 4, 4), 256, 8192, jnp.bfloat16, False, 104 * 1024 * 1024),
    ],
)
def test_pallas_3d_all_gather_work_vmem_tpu_export(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    k: int,
    dtype: jnp.dtype,
    use_3c: bool,
    want_limit: int | None,
    request: pytest.FixtureRequest,
) -> None:
    devs = _require_cpu_devices(n, request)
    if devs is None:
        return
    plan, _ = pag.make_ag3d_plan(_coords(n, extents))
    assert plan is not None
    mesh = Mesh(np.array(devs), ("ep",))
    sharded_fn = jax.shard_map(
        lambda x: pag.pallas_3d_all_gather_jax(
            x,
            "ep",
            plan,
            work_vmem_override=True,
            use_16ch_3c_override=use_3c,
        ),
        mesh=mesh,
        in_specs=(P("ep", None),),
        out_specs=P("ep", None),
        check_vma=False,
    )
    exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
        jax.ShapeDtypeStruct((n * m_loc, k), dtype)
    )
    assert exp.out_avals[0].shape == (n * n * m_loc, k)
    assert exp.out_avals[0].dtype == dtype
    mlir_s = exp.mlir_module()
    assert "tpu_custom_call" in mlir_s
    if want_limit is not None:
        assert str(want_limit) in mlir_s
    else:
        assert "109051904" not in mlir_s
        assert "117440512" not in mlir_s


def test_ag3d_ici_recv_unique_per_event_no_aliasing(
    request: pytest.FixtureRequest,
) -> None:
    devs = _require_cpu_devices(16, request)
    if devs is None:
        return
    plan, _ = pag.make_ag3d_plan(_coords(16, (2, 2, 4)))
    assert plan is not None
    sp = pag.compute_row_splits(512, plan.weights, row_unit=64)
    evs, ns, _ = pag.build_ag3d_schedule(
        (2, 2, 4), plan.orders, sp, row_unit=64, num_mb=2
    )
    assert len(evs) == 30 and ns == 6
    # Every event maps to a distinct (color, mb, phase, axis, step, r_start,
    # r_width) tuple, and each slot holds events for a single (color, mb,
    # r_start, r_width) slice with no cross-slice aliasing.
    ev_keys = [
        (ev.color, ev.mb, ev.phase, ev.axis, ev.step, ev.r_start, ev.r_width)
        for ev in evs
    ]
    assert len(ev_keys) == len(set(ev_keys)) == 30
    slot_slices: dict[int, tuple[int, int, int, int]] = {}
    for ev in evs:
        sl = (ev.color, ev.mb, ev.r_start, ev.r_width)
        assert slot_slices.setdefault(ev.slot, sl) == sl
    assert len(slot_slices) == ns

    mesh = Mesh(np.array(devs), ("ep",))
    for use_wv in (False, True):
        sharded_fn = jax.shard_map(
            lambda x, use_wv=use_wv: pag.pallas_3d_all_gather_jax(
                x, "ep", plan, work_vmem_override=use_wv
            ),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
        jaxpr = (
            jax.jit(sharded_fn)
            .trace(jax.ShapeDtypeStruct((16 * 512, 8320), jnp.int8))
            .jaxpr
        )
        txt = str(jaxpr)
        assert f"dma_sem[{len(evs)},2]" in txt or f"({len(evs)}, 2)" in txt
        assert f"dma_sem[{ns},2]" in txt or f"({ns}, 2)" in txt
        # Ensure at least one REGULAR semaphore is allocated for double_barrier.
        assert "sem[]" in txt or "SemaphoreType.REGULAR" in txt or "sem<" in txt


@pytest.mark.parametrize("m_loc", [24, 152])
def test_ag3d_bf16_unaligned_m_loc_falls_back_to_all_gather(
    m_loc: int,
    request: pytest.FixtureRequest,
) -> None:
    """32ch M=768 (m_loc=24) and M=4864 (m_loc=152) must avoid mb=8 BoundsCheck."""
    devs = _require_cpu_devices(32, request)
    if devs is None:
        return
    coords = [(i // 16, (i // 4) % 4, i % 4) for i in range(32)]
    plan, _ = pag.make_ag3d_plan(coords)
    assert plan is not None
    assert pag._select_row_unit(m_loc, 2, plan.extents) is None
    assert (
        pag._select_ag3d_wave_ack_params(
            plan,
            m_loc,
            8192,
            2,
            ring_depth=2,
            double_buf=False,
            direct_vmem=True,
            allow_mb128=False,
        )
        is None
    )
    mesh = Mesh(np.array(devs), ("ep",))
    sharded_fn = jax.shard_map(
        lambda x: pag.pallas_3d_all_gather_jax(
            x,
            "ep",
            plan,
            wave_ack_override=True,
            wave_ack_rd_override=2,
            wave_ack_db_override=False,
            wave_ack_early_store_override=True,
            wave_ack_direct_vmem_override=True,
            wave_ack_neighbor_sync_override=True,
            wave_ack_mb128_override=False,
        ),
        mesh=mesh,
        in_specs=(P("ep", None),),
        out_specs=P("ep", None),
        check_vma=False,
    )
    exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
        jax.ShapeDtypeStruct((32 * m_loc, 8192), jnp.bfloat16)
    )
    assert exp.out_avals[0].shape == (32 * 32 * m_loc, 8192)
    assert "pallas_3d_ag_wave_ack" not in exp.mlir_module()


@pytest.mark.parametrize(
    "n,extents,m_loc,expected_peak_units",
    [
        (16, (2, 2, 4), 192, 17),
        (32, (2, 4, 4), 192, 39),
    ],
)
def test_assign_row_splits_preserves_color_orders_when_weight_drops(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    expected_peak_units: int,
) -> None:
    """Dropping zero-unit color 1 must keep original orders (0, 2, 3)."""
    plan, _ = pag.make_ag3d_plan(_coords(n, extents))
    assert plan is not None
    splits, active_orders = pag.assign_row_splits(
        m_loc, plan.weights, plan.orders, row_unit=64
    )
    assert len(splits) == 3
    assert active_orders == (plan.orders[0], plan.orders[2], plan.orders[3])
    loads = pag.compute_link_loads(plan.extents, active_orders, splits)
    assert max(loads) == expected_peak_units * 64


@pytest.mark.parametrize(
    "path_kwargs",
    [
        pytest.param({}, id="direct"),
        pytest.param({"work_vmem_override": True}, id="work_vmem"),
        pytest.param({"wave_ack_override": True}, id="wave_ack"),
        pytest.param(
            {
                "wave_ack_override": True,
                "wave_ack_direct_vmem_override": True,
                "wave_ack_neighbor_sync_override": True,
            },
            id="wave_ack_direct_vmem",
        ),
        pytest.param(
            {
                "wave_ack_override": True,
                "wave_ack_direct_vmem_override": True,
                "wave_ack_db_override": True,
                "wave_ack_neighbor_sync_override": True,
            },
            id="wave_ack_direct_vmem_db",
        ),
        pytest.param(
            {
                "wave_ack_override": True,
                "wave_ack_direct_vmem_override": True,
                "wave_ack_db_override": True,
                "wave_ack_neighbor_sync_override": False,
            },
            id="wave_ack_direct_vmem_db_barrier",
        ),
        pytest.param(
            {
                "wave_ack_override": True,
                "wave_ack_db_override": True,
                "wave_ack_early_store_override": True,
                "wave_ack_rd_override": 2,
            },
            id="wave_ack_db_early_rd2",
        ),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.int8])
def test_pallas_3d_all_gather_interpret_matches_lax(
    path_kwargs: dict[str, object],
    dtype: jnp.dtype,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """Execute each VMEM/direct 3D AG kernel body via Pallas CPU interpreter.

    Note: ``work_hbm`` allocates ``pltpu.HBM`` scratch buffers, which JAX 0.12
    CPU ``interpret_pallas_call`` does not support (``assert is_input ^
    is_output`` even with ``allow_hbm_allocation_in_run_scoped=True``);
    ``work_hbm`` is covered by ``tpu_export`` and permutation tests.
    """
    devs = _require_cpu_devices(8, request)
    if devs is None:
        return
    plan, _ = pag.make_ag3d_plan(_coords(8, (2, 2, 2)))
    assert plan is not None
    mesh = Mesh(np.array(devs), ("ep",))
    rng = np.random.default_rng(42)
    # m_loc=576 gives iters=3 per color (mb_rows=64, 192 rows/color) so
    # mi=1 exercises _neighbor_wave_sync() and t=1 waits on slot 0's prior
    # store before loading t=2 in the double-buffered pipeline.
    m_loc, k = 576, 128
    if dtype == jnp.int8:
        raw = rng.integers(-64, 64, size=(8 * m_loc, k), dtype=np.int8)
    else:
        raw = rng.normal(size=(8 * m_loc, k)).astype(np.float32)
    x = jnp.asarray(raw, dtype=dtype)
    ref = np.asarray(
        jax.jit(
            jax.shard_map(
                lambda t: jax.lax.all_gather(t, "ep", axis=0, tiled=True),
                mesh=mesh,
                in_specs=(P("ep", None),),
                out_specs=P("ep", None),
                check_vma=False,
            )
        )(x)
    )
    fallback_spy = Mock(side_effect=AssertionError("unexpected jax.lax.all_gather"))
    monkeypatch.setattr(jax.lax, "all_gather", fallback_spy)
    got = np.asarray(
        jax.jit(
            jax.shard_map(
                lambda t: pag.pallas_3d_all_gather_jax(
                    t,
                    "ep",
                    plan,
                    interpret=pltpu.InterpretParams(),
                    **path_kwargs,
                ),
                mesh=mesh,
                in_specs=(P("ep", None),),
                out_specs=P("ep", None),
                check_vma=False,
            )
        )(x)
    )
    fallback_spy.assert_not_called()
    assert np.array_equal(got, ref)


@pytest.mark.parametrize(
    "n,extents",
    [(8, (2, 2, 2)), (16, (2, 2, 4)), (32, (2, 4, 4))],
)
@pytest.mark.parametrize("ring_depth,max_group", [(1, 8), (2, 4)])
def test_build_ag3d_wave_dispatch_plan_causal_and_bounded(
    n: int,
    extents: tuple[int, int, int],
    ring_depth: int,
    max_group: int,
) -> None:
    plan, _ = pag.make_ag3d_plan(_coords(n, extents))
    assert plan is not None
    actions = pag.build_ag3d_wave_dispatch_plan(
        extents, plan.orders, ring_depth=ring_depth, max_group=max_group
    )
    # Build the complete expected stage/key map per color from orders/extents.
    stage_keys: list[list[set[tuple[int, int, int, int]]]] = []
    expected_all: set[tuple[int, int, int, int]] = set()
    for c, order in enumerate(plan.orders):
        c_stages: list[set[tuple[int, int, int, int]]] = []
        held = 1
        for p, d in enumerate(order):
            offsets = list(range(0, held, max_group))
            for s in range(extents[d] - 1):
                keys = {(c, p, s, g_off) for g_off in offsets}
                c_stages.append(keys)
                expected_all.update(keys)
            held *= extents[d]
        stage_keys.append(c_stages)

    inflight: dict[tuple[int, int, int, int], tuple[int, int, int]] = {}
    axis_inflight = [0, 0, 0]
    drained_by_color: list[set[tuple[int, int, int, int]]] = [
        set() for _ in plan.orders
    ]
    completed = []
    for kind, op in actions:
        assert 0 <= op.buf < ring_depth
        assert 1 <= op.g_size <= max_group
        key = (op.color, op.phase, op.step, op.g_off)
        if kind == "start":
            assert key not in inflight
            for prev_stage in stage_keys[op.color]:
                if key in prev_stage:
                    break
                assert prev_stage <= drained_by_color[op.color], (
                    f"started {key} before earlier stage {prev_stage} drained"
                )
            axis_inflight[op.axis] += 1
            assert axis_inflight[op.axis] <= ring_depth
            inflight[key] = (op.axis, op.buf, op.g_size)
        else:
            assert kind == "drain"
            assert key in inflight
            del inflight[key]
            axis_inflight[op.axis] -= 1
            drained_by_color[op.color].add(key)
            completed.append(key)
    assert not inflight
    assert axis_inflight == [0, 0, 0]
    assert len(completed) == len(expected_all)
    assert set(completed) == expected_all


def test_resolve_mesh_device_coords_real_coords_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Dev:
        def __init__(self, dev_id: int | None):
            if dev_id is not None:
                self.id = dev_id

    monkeypatch.setenv("TPU_PALLAS_3D_REAL_COORDS", "ture")
    with pytest.raises(ValueError, match="TPU_PALLAS_3D_REAL_COORDS"):
        pag.resolve_mesh_device_coords([_Dev(0), _Dev(1)])

    monkeypatch.setenv("TPU_PALLAS_3D_REAL_COORDS", "0")
    coords, src = pag.resolve_mesh_device_coords([_Dev(0), _Dev(1)])
    assert coords == [None, None]
    assert src == "disabled_no_coords"

    monkeypatch.setenv("TPU_PALLAS_3D_REAL_COORDS", "1")
    monkeypatch.setattr(
        ep_mesh, "_GATHERED_DEVICE_COORDS", {0: (0, 0, 0), 1: (1, 0, 0)}
    )
    coords, src = pag.resolve_mesh_device_coords([_Dev(0), _Dev(1)])
    assert coords == [(0, 0, 0), (1, 0, 0)]
    assert src == "ep_mesh_gathered"

    monkeypatch.setattr(ep_mesh, "_GATHERED_DEVICE_COORDS", {})
    from torch_tpu._internal.distributed import tpu_distributed

    monkeypatch.setattr(
        tpu_distributed,
        "global_device_attributes",
        lambda: [
            type("A", (), {"id": 10, "coords": (0, 1, 0)})(),
            type("A", (), {"id": 11, "coords": (1, 1, 0)})(),
        ],
    )
    coords, src = pag.resolve_mesh_device_coords([_Dev(10), _Dev(11)])
    assert coords == [(0, 1, 0), (1, 1, 0)]
    assert src == "global_device_attributes"

    with pytest.raises(RuntimeError, match="missing 3D coords"):
        pag.resolve_mesh_device_coords([_Dev(10), _Dev(99)])

    with pytest.raises(RuntimeError, match="require.*`.id`"):
        pag.resolve_mesh_device_coords([_Dev(10), _Dev(None)])


def test_ag3d_wave_ack_rd_validation_and_fallback_warnings(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    for bad in ("0", "3", "-1"):
        monkeypatch.setenv("TPU_PALLAS_AG3D_WAVE_ACK_RD", bad)
        with pytest.raises(ValueError, match="between 1 and 2"):
            _ = envs.TPU_PALLAS_AG3D_WAVE_ACK_RD
    for good in ("1", "2"):
        monkeypatch.setenv("TPU_PALLAS_AG3D_WAVE_ACK_RD", good)
        assert int(good) == envs.TPU_PALLAS_AG3D_WAVE_ACK_RD

    warn = Mock()
    monkeypatch.setattr(pag.logger, "warning_once", warn)
    devs = _require_cpu_devices(8, request)
    if devs is None:
        return
    plan, _ = pag.make_ag3d_plan(_coords(8, (2, 2, 2)))
    assert plan is not None
    mesh = Mesh(np.array(devs), ("ep",))
    sharded = jax.shard_map(
        lambda x: pag.pallas_3d_all_gather_jax(x, "ep", plan),
        mesh=mesh,
        in_specs=(P("ep", None),),
        out_specs=P("ep", None),
        check_vma=False,
    )
    export.export(jax.jit(sharded), platforms=("tpu",))(
        jax.ShapeDtypeStruct((8 * 64, 64), jnp.bfloat16)
    )
    assert warn.called


def test_build_pallas_3d_all_gather_op_cache_and_rank_agreement(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    devs = _require_cpu_devices(8, request)
    if devs is None:
        return
    from torch.tpu import pallas

    from vllm_torchtpu.distributed import hier_reduce_scatter as hrs

    monkeypatch.setattr(pag, "_OP_CACHE", {})
    created = []

    def _fake_jax_op(name, fn, **kwargs):
        obj = type(
            "FakeOp", (), {"name": name, "register_fake": lambda self, f: None}
        )()
        created.append(name)
        return obj

    monkeypatch.setattr(pallas, "jax_op", _fake_jax_op)
    mesh = Mesh(np.array(devs), ("ep",))
    coords_a = _coords(8, (2, 2, 2))
    coords_b = list(reversed(coords_a))

    monkeypatch.setattr(
        pag, "resolve_mesh_device_coords", lambda _d: (coords_a, "stub_a")
    )
    op1 = pag.build_pallas_3d_all_gather_op(mesh, "ep")
    op1_cached = pag.build_pallas_3d_all_gather_op(mesh, "ep")
    assert op1 is op1_cached
    assert len(created) == 1

    monkeypatch.setattr(
        pag, "resolve_mesh_device_coords", lambda _d: (coords_b, "stub_b")
    )
    op2 = pag.build_pallas_3d_all_gather_op(mesh, "ep")
    assert op2 is not op1
    assert len(created) == 2
    assert created[0] != created[1]

    monkeypatch.setattr(hrs, "agreed_refusal_reason", lambda _r: "ranks disagree")
    assert pag.build_pallas_3d_all_gather_op(mesh, "ep") is None
