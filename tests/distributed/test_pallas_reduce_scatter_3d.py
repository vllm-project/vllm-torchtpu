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
"""CPU & TPU-export unit tests for 4-color open-line Pallas 3D bf16 RS."""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.distributed import pallas_all_gather_3d as pag
from vllm_torchtpu.distributed import pallas_reduce_scatter_3d as prs

_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_RAN_CPU_BY_N: dict[int, subprocess.CompletedProcess[str]] = {}
_CONCRETE_8_EXPR = (
    "test_build_subgroup_rs_prequant_op_executes"
    " or test_rs3d_unfused_scope_override_distinct_op_names"
    " or test_rs3d_fuse_shared_unaligned_runs_xla_shared_down"
    " or test_rs3d_single_dma_sub8192_odd_row_scales_interpret"
)


def _spawn_cpu_pytest(
    n: int, target: str, *, k_expr: str | None = None
) -> subprocess.CompletedProcess[str]:
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}={n}"]),
        _VLLM_CPU_CHILD="1",
    )
    cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", target]
    if k_expr:
        cmd.extend(["-k", k_expr])
    return subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def _abstract_ep_mesh(n: int) -> jax.sharding.AbstractMesh:
    return jax.sharding.AbstractMesh(
        (n,),
        ("ep",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )


def _require_cpu_devices(
    n: int, request: pytest.FixtureRequest, *, batch: bool = True
) -> list[jax.Device] | None:
    devs = jax.devices("cpu")
    if len(devs) == n:
        return devs
    if os.environ.get("_VLLM_CPU_CHILD") == "1":
        return None
    if not batch or request.config.option.keyword or len(request.session.items) <= 4:
        proc = _spawn_cpu_pytest(n, f"{__file__}::{request.node.name}")
    else:
        proc = _RAN_CPU_BY_N.get(n)
        if proc is None:
            k_expr = _CONCRETE_8_EXPR if n == 8 else None
            proc = _spawn_cpu_pytest(n, __file__, k_expr=k_expr)
            _RAN_CPU_BY_N[n] = proc
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-5000:]
    return None


def _coords(n: int, extents: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    ex, ey, ez = extents
    return [(i % ex, (i // ex) % ey, i // (ex * ey)) for i in range(n)]


def _simulate_rs3d(
    x_by_rank: np.ndarray, plan: pag.AG3DPlan, row_unit: int
) -> tuple[np.ndarray, float]:
    """Bit-exact float32 simulator mirroring _kernel's exact inward schedule."""
    n, total_m, h = x_by_rank.shape
    m_loc = total_m // n
    splits = pag.compute_row_splits(m_loc, plan.weights, row_unit=row_unit)
    events, num_slots, wall = prs.build_rs3d_schedule(
        plan.extents, plan.orders[: len(splits)], splits, row_unit=row_unit
    )
    work = x_by_rank.astype(np.float64).reshape(n, n, m_loc, h).copy()
    extents = plan.extents
    dev_at = plan.dev_at
    in_flight: dict[int, list[tuple[int, int, int, int, int]]] = {}

    def _drain(slot: int) -> None:
        buf: list[tuple[int, int, int, int, np.ndarray]] = []
        for peer, t_rank, r0, r1, sender in in_flight.pop(slot, []):
            buf.append((peer, t_rank, r0, r1, work[sender, t_rank, r0:r1, :].copy()))
        for peer, t_rank, r0, r1, val in buf:
            work[peer, t_rank, r0:r1, :] += val

    for ev in events:
        if ev.slot in in_flight:
            _drain(ev.slot)
        d = ev.axis
        ext = extents[d]
        dist = ev.dist
        r0, r1 = ev.r_start, ev.r_start + ev.r_width
        pending: list[tuple[int, int, int, int, int]] = []
        for me in range(n):
            mc = plan.coords_table[me]
            for direction in (1, -1):
                if direction == 1:
                    can_send = mc[d] < ext - 1 and mc[d] + dist < ext
                    send_t = mc[d] + dist
                else:
                    can_send = mc[d] > 0 and mc[d] - dist >= 0
                    send_t = mc[d] - dist
                if not can_send:
                    continue
                pc = list(mc)
                pc[d] = mc[d] + direction
                peer = dev_at[pc[0]][pc[1]][pc[2]]
                for rc_vals in ev.rem_coords:
                    tc = list(mc)
                    for rd, rv in zip(ev.remaining, rc_vals):
                        tc[rd] = rv
                    tc[d] = send_t
                    t_rank = dev_at[tc[0]][tc[1]][tc[2]]
                    pending.append((peer, t_rank, r0, r1, me))
        in_flight[ev.slot] = pending

    for slot in range(num_slots):
        _drain(slot)

    out = np.stack([work[me, me] for me in range(n)], axis=0)
    return out, wall


def _simulate_rs3d_dispatch_plan(
    x_by_rank: np.ndarray,
    plan: pag.AG3DPlan,
    mb_rows: int,
    *,
    max_group: int = 4,
    ring_depth: int = 2,
    dispatch_mode: str = "legacy",
) -> tuple[np.ndarray, int, float, int]:
    """Simulate exact v4 coalesced (start|drain) actions with hazard checks."""
    n, total_m, h = x_by_rank.shape
    m_loc = total_m // n
    splits = pag.compute_row_splits(m_loc, plan.weights, row_unit=mb_rows)
    num_colors = len(splits)
    counts = [w // mb_rows for _, w in splits]
    base_starts = [s for s, _ in splits]
    extents = plan.extents
    rank_of_pos, pos_of_rank = prs.build_color_perm_tables(
        plan, plan.orders[:num_colors]
    )
    out = np.zeros((n, m_loc, h), dtype=x_by_rank.dtype)
    x_3d = x_by_rank.reshape(n, n, m_loc, h)

    peak_axes = 0
    total_starts = 0
    multi_axis_starts = 0

    def _pos_start(
        order: tuple[int, int, int],
        mc: tuple[int, ...],
        phase: int,
        t_d: int,
        g_off: int,
    ) -> int:
        o0, o1, o2 = order
        e1 = extents[o1]
        e2 = extents[o2]
        if phase == 0:
            return t_d * (e1 * e2) + g_off
        if phase == 1:
            return mc[o0] * (e1 * e2) + t_d * e2 + g_off
        return mc[o0] * (e1 * e2) + mc[o1] * e2 + t_d

    done = [0] * num_colors
    while any(done[c] < counts[c] for c in range(num_colors)):
        active = tuple(c for c in range(num_colors) if done[c] < counts[c])
        iters = min(counts[c] - done[c] for c in active)
        offsets = tuple(base_starts[c] + done[c] * mb_rows for c in active)
        sub_orders = tuple(plan.orders[c] for c in active)
        actions = prs.build_rs3d_dispatch_plan(
            extents,
            sub_orders,
            ring_depth=ring_depth,
            max_group=max_group,
            dispatch_mode=dispatch_mode,
        )
        for mi in range(iters):
            work = np.zeros((n, len(active), n, mb_rows, h), dtype=x_by_rank.dtype)
            for ci, (c, off) in enumerate(zip(active, offsets)):
                r0 = off + mi * mb_rows
                for pos in range(n):
                    src_r = int(rank_of_pos[c, pos])
                    work[:, ci, pos] = x_3d[:, src_r, r0 : r0 + mb_rows, :]

            ack = np.ones((n, 3, 2, ring_depth), dtype=np.int32)
            recv_buf: dict[tuple[int, int, int, int], np.ndarray] = {}
            inflight_ops: dict[tuple[int, int], prs.RS3DMicroOp] = {}
            inflight_reads: dict[tuple[int, int, int], int] = {}

            for kind, op in actions:
                ci = op.color
                order = sub_orders[ci]
                d = op.axis
                ext = extents[d]
                dist = op.dist
                buf = op.buf
                g_size = op.g_size
                if kind == "start":
                    total_starts += 1
                    for d_idx, direction in ((0, 1), (1, -1)):
                        for me in range(n):
                            mc = plan.coords_table[me]
                            if direction == 1:
                                can_send = mc[d] < ext - 1 and mc[d] + dist < ext
                                send_t = mc[d] + dist
                            else:
                                can_send = mc[d] > 0 and mc[d] - dist >= 0
                                send_t = mc[d] - dist
                            if not can_send:
                                continue
                            assert ack[me, d, d_idx, buf] == 1, (
                                f"ack underflow rank={me} ax={d} d={d_idx} buf={buf}"
                            )
                            ack[me, d, d_idx, buf] -= 1
                            pc = list(mc)
                            pc[d] = mc[d] + direction
                            peer = plan.dev_at[pc[0]][pc[1]][pc[2]]
                            pos0 = _pos_start(order, mc, op.phase, send_t, op.g_off)
                            assert pos0 >= 0 and pos0 + g_size <= n
                            rkey = (peer, d, d_idx, buf)
                            assert rkey not in recv_buf, f"recv_vmem collision {rkey}"
                            for p_idx in range(pos0, pos0 + g_size):
                                wkey = (me, ci, p_idx)
                                inflight_reads[wkey] = inflight_reads.get(wkey, 0) + 1
                            recv_buf[rkey] = work[me, ci, pos0 : pos0 + g_size].copy()
                    assert (d, buf) not in inflight_ops, f"slot busy {(d, buf)}"
                    inflight_ops[(d, buf)] = op
                    active_axes = len({k[0] for k in inflight_ops})
                    peak_axes = max(peak_axes, active_axes)
                    if active_axes >= min(3, len(active)):
                        multi_axis_starts += 1
                else:
                    assert inflight_ops.pop((d, buf)) == op
                    for d_idx, direction in ((0, 1), (1, -1)):
                        for me in range(n):
                            mc = plan.coords_table[me]
                            if direction == 1:
                                can_send = mc[d] < ext - 1 and mc[d] + dist < ext
                                send_t = mc[d] + dist
                                can_recv = mc[d] > 0 and mc[d] - 1 + dist < ext
                                recv_t = mc[d] - 1 + dist
                            else:
                                can_send = mc[d] > 0 and mc[d] - dist >= 0
                                send_t = mc[d] - dist
                                can_recv = mc[d] < ext - 1 and mc[d] + 1 - dist >= 0
                                recv_t = mc[d] + 1 - dist
                            if can_send:
                                pos0 = _pos_start(order, mc, op.phase, send_t, op.g_off)
                                for p_idx in range(pos0, pos0 + g_size):
                                    wkey = (me, ci, p_idx)
                                    inflight_reads[wkey] -= 1
                                    if inflight_reads[wkey] == 0:
                                        del inflight_reads[wkey]
                            if can_recv:
                                pos0 = _pos_start(order, mc, op.phase, recv_t, op.g_off)
                                assert pos0 >= 0 and pos0 + g_size <= n
                                for p_idx in range(pos0, pos0 + g_size):
                                    wkey = (me, ci, p_idx)
                                    assert wkey not in inflight_reads, (
                                        f"write-during-inflight-read hazard {wkey}"
                                    )
                                rkey = (me, d, d_idx, buf)
                                work[me, ci, pos0 : pos0 + g_size] += recv_buf.pop(rkey)
                                sc = list(mc)
                                sc[d] = mc[d] - direction
                                sender = plan.dev_at[sc[0]][sc[1]][sc[2]]
                                ack[sender, d, d_idx, buf] += 1
            assert not inflight_ops
            assert not recv_buf
            assert not inflight_reads
            assert np.all(ack == 1)
            for ci, (c, off) in enumerate(zip(active, offsets)):
                r0 = off + mi * mb_rows
                for me in range(n):
                    me_pos = int(pos_of_rank[c, me])
                    out[me, r0 : r0 + mb_rows, :] = work[me, ci, me_pos]
        for c in active:
            done[c] += iters

    return out, peak_axes, multi_axis_starts / max(total_starts, 1), total_starts


@pytest.mark.parametrize(
    "n,extents,m_loc,mb_rows,max_group,min_peak_axes",
    [
        (8, (2, 2, 2), 128, 32, 4, 3),
        (8, (2, 2, 2), 128, 32, 2, 3),
        (16, (2, 2, 4), 128, 16, 4, 3),
        (16, (2, 2, 4), 128, 16, 2, 3),
        (32, (2, 4, 4), 64, 16, 4, 3),
    ],
)
def test_rs3d_v4_coalesced_dispatch_race_free_and_exact(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    mb_rows: int,
    max_group: int,
    min_peak_axes: int,
) -> None:
    rng = np.random.default_rng(41)
    base = _coords(n, extents)
    scrambled = list(base)
    rng.shuffle(scrambled)
    for coords in (base, scrambled):
        plan, _ = prs.make_rs3d_plan(coords)
        assert plan is not None
        h = 16
        x = rng.integers(-20, 21, size=(n, n * m_loc, h), dtype=np.int32).astype(
            np.float64
        )
        got, peak_axes, multi_frac, _ = _simulate_rs3d_dispatch_plan(
            x, plan, mb_rows, max_group=max_group
        )
        want = x.sum(axis=0).reshape(n, m_loc, h)
        assert np.array_equal(got, want)
        assert peak_axes >= min_peak_axes, (
            f"n={n} g={max_group} peak_axes={peak_axes} < {min_peak_axes} "
            f"(multi_frac={multi_frac:.2f})"
        )
        if max_group <= 2:
            assert multi_frac > 0.5, f"n={n} g={max_group} multi_frac={multi_frac:.2f}"


@pytest.mark.parametrize(
    "n,extents,m_loc,row_unit,min_eff",
    [
        (8, (2, 2, 2), 1024, 16, 0.90),
        (16, (2, 2, 4), 512, 16, 0.50),
        (32, (2, 4, 4), 256, 16, 0.65),
        (32, (2, 4, 4), 64, 16, 0.65),
    ],
)
def test_rs3d_balance_efficiency_and_exact_sum(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    row_unit: int,
    min_eff: float,
) -> None:
    base = [
        (
            i % extents[0] + 3,
            (i // extents[0]) % extents[1] + 7,
            i // (extents[0] * extents[1]) + 2,
        )
        for i in range(n)
    ]
    rng = np.random.default_rng(29)
    scrambled = list(base)
    rng.shuffle(scrambled)
    for coords in (base, scrambled):
        plan, _ = prs.make_rs3d_plan(coords)
        assert plan is not None
        ideal = [(0, w) for w in plan.weights]
        loads = prs.compute_rs_link_loads(extents, plan.orders, ideal)
        assert loads[0] == loads[1] == loads[2]
        assert (n - 1) * sum(plan.weights) / loads[0] == pytest.approx(3.0)

        h = 128
        # Unique deterministic integers per (rank, row, col) so any double-add
        # or missed rank fails loudly!
        x = rng.integers(-50, 51, size=(n, n * m_loc, h), dtype=np.int32).astype(
            np.float64
        )
        got, wall = _simulate_rs3d(x, plan, row_unit)
        want = x.sum(axis=0).reshape(n, m_loc, h)
        assert np.array_equal(got, want)
        ideal_roof = ((n - 1) * m_loc) / 3.0
        eff = ideal_roof / wall
        assert eff >= min_eff, (
            f"n={n} m_loc={m_loc} eff={eff:.3f} < {min_eff} "
            f"(wall={wall}, roof={ideal_roof})"
        )


def test_rs3d_build_load_runs_exact_and_coalesced() -> None:
    expected_runs = {
        (8, (2, 2, 2)): 17,
        (16, (2, 2, 4)): 56,
        (32, (2, 4, 4)): 81,
    }
    rng = np.random.default_rng(7)
    for (n, extents), want_total in expected_runs.items():
        base = _coords(n, extents)
        scrambled = list(base)
        rng.shuffle(scrambled)
        for is_base, coords in ((True, base), (False, scrambled)):
            plan, _ = prs.make_rs3d_plan(coords)
            assert plan is not None
            rop, _ = prs.build_color_perm_tables(plan, plan.orders)
            total_runs = 0
            for c in range(len(plan.orders)):
                runs = prs.build_load_runs(rop[c])
                total_runs += len(runs)
                reconstructed = np.empty(n, dtype=np.int32)
                for pos0, src0, run_len in runs:
                    assert run_len >= 1
                    reconstructed[pos0 : pos0 + run_len] = np.arange(
                        src0, src0 + run_len, dtype=np.int32
                    )
                assert np.array_equal(reconstructed, rop[c])
            if is_base:
                assert total_runs == want_total


def test_rs3d_v5_single_buf_config_selection() -> None:
    # Default double_buf=True preserves v4 choices.
    assert prs._select_vmem_mb_rows(256, (2, 4, 4), double_buf=True) == 16
    assert prs._select_coalesce_group(4, 32, 256, 16, 8192, 2, 2, double_buf=True) == (
        4,
        80.0,
    )
    assert prs._select_vmem_mb_rows(512, (2, 2, 4), double_buf=True) == 16
    assert prs._select_coalesce_group(4, 16, 512, 16, 8192, 2, 2, double_buf=True) == (
        4,
        52.0,
    )

    # Single-buf unlocks mb=32, g=4 on 16ch and 32ch with zero wave-1 tail on 32ch.
    assert prs._select_vmem_mb_rows(256, (2, 4, 4), double_buf=False) == 32
    assert prs._select_coalesce_group(4, 32, 256, 32, 8192, 2, 2, double_buf=False) == (
        4,
        92.0,
    )
    assert prs._select_vmem_mb_rows(64, (2, 4, 4), double_buf=False) == 32
    assert prs._select_coalesce_group(2, 32, 64, 32, 8192, 2, 2, double_buf=False) == (
        4,
        57.0,
    )
    assert prs._select_vmem_mb_rows(512, (2, 2, 4), double_buf=False) == 32
    assert prs._select_coalesce_group(4, 16, 512, 32, 8192, 2, 2, double_buf=False) == (
        4,
        64.0,
    )
    assert prs._select_vmem_mb_rows(1024, (2, 2, 2), double_buf=False) == 32
    assert prs._select_coalesce_group(3, 8, 1024, 32, 8192, 2, 2, double_buf=False) == (
        4,
        52.0,
    )


def test_rs3d_eft_dispatch_exact_and_eliminates_starvation() -> None:
    def _wire_us(ext, orders, weights, m_loc, mb, g, mode):
        splits = pag.compute_row_splits(m_loc, weights, row_unit=mb)
        counts = [w // mb for _, w in splits]
        done = [0] * len(counts)
        t_ax = [0.0, 0.0, 0.0]
        while any(done[c] < counts[c] for c in range(len(counts))):
            active = tuple(c for c in range(len(counts)) if done[c] < counts[c])
            iters = min(counts[c] - done[c] for c in active)
            acts = prs.build_rs3d_dispatch_plan(
                ext,
                [orders[c] for c in active],
                ring_depth=2,
                max_group=g,
                dispatch_mode=mode,
            )
            ax_t = [0.0, 0.0, 0.0]
            inflight = {}
            stage_end = {}
            for k, op in acts:
                if k == "start":
                    dt = op.g_size * mb * 8192 * 2 / 186.6e9 * 1e6
                    t0 = max(
                        ax_t[op.axis],
                        stage_end.get((op.color, op.phase, op.step - 1), 0.0),
                        stage_end.get((op.color, op.phase - 1), 0.0),
                    )
                    t1 = t0 + dt
                    ax_t[op.axis] = t1
                    inflight[(op.axis, op.buf)] = (t1, op)
                else:
                    t1, op = inflight.pop((op.axis, op.buf))
                    stage_end[(op.color, op.phase, op.step)] = max(
                        stage_end.get((op.color, op.phase, op.step), 0.0), t1
                    )
                    stage_end[(op.color, op.phase)] = max(
                        stage_end.get((op.color, op.phase), 0.0), t1
                    )
            for ax in range(3):
                t_ax[ax] += iters * ax_t[ax]
            for c in active:
                done[c] += iters
        return max(t_ax)

    rng = np.random.default_rng(73)
    for n, extents, m_loc, mb in (
        (8, (2, 2, 2), 128, 32),
        (16, (2, 2, 4), 128, 16),
        (32, (2, 4, 4), 64, 16),
    ):
        plan, _ = prs.make_rs3d_plan(_coords(n, extents))
        assert plan is not None
        x = rng.integers(-20, 21, size=(n, n * m_loc, 16), dtype=np.int32).astype(
            np.float64
        )
        got, _, _, _ = _simulate_rs3d_dispatch_plan(
            x, plan, mb, max_group=4, dispatch_mode="eft"
        )
        assert np.array_equal(got, x.sum(axis=0).reshape(n, m_loc, 16))

    plan32, _ = prs.make_rs3d_plan(_coords(32, (2, 4, 4)))
    assert plan32 is not None
    w_leg = _wire_us((2, 4, 4), plan32.orders, plan32.weights, 256, 32, 4, "legacy")
    w_eft = _wire_us((2, 4, 4), plan32.orders, plan32.weights, 256, 32, 4, "eft")
    assert w_leg >= 530.0
    assert w_eft <= 265.0


def test_rs3d_16ch_3c_plan_and_vmem_selection() -> None:
    base, _ = prs.make_rs3d_plan(_coords(16, (2, 2, 4)))
    assert base is not None
    plan3c = prs._resolve_effective_plan(base, use_16ch_3c=True)
    assert plan3c.orders == ((2, 1, 0), (1, 0, 2), (0, 1, 2))
    assert plan3c.weights == (1, 1, 1)
    assert len({o[0] for o in plan3c.orders}) == 3
    rop, _ = prs.build_color_perm_tables(plan3c, plan3c.orders)
    assert prs.build_load_runs(rop[0]) == ((0, 0, 16),)

    # Permuted extents also start on all 3 axes.
    for ext in ((4, 2, 2), (2, 4, 2)):
        p_perm, _ = prs.make_rs3d_plan(_coords(16, ext))
        assert p_perm is not None
        p3 = prs._resolve_effective_plan(p_perm, use_16ch_3c=True)
        assert len({o[0] for o in p3.orders}) == 3

    # Exact race-free simulation at m_loc=512, mb=64, g=4 (counts=[3,3,2]).
    rng = np.random.default_rng(19)
    x = rng.integers(-10, 11, size=(16, 16 * 512, 8), dtype=np.int32).astype(np.float64)
    got, peak_axes, _, total_starts = _simulate_rs3d_dispatch_plan(
        x, plan3c, 64, max_group=4, dispatch_mode="eft"
    )
    assert np.array_equal(got, x.sum(axis=0).reshape(16, 512, 8))
    assert peak_axes == 3
    assert total_starts == 45

    # VMEM selection & expanded limits.
    assert (
        prs._select_vmem_mb_rows(512, (2, 2, 4), double_buf=False, use_16ch_3c=True)
        == 64
    )
    assert (
        prs._select_vmem_mb_rows(256, (2, 2, 4), double_buf=False, use_16ch_3c=True)
        == 64
    )
    assert (
        prs._select_vmem_mb_rows(128, (2, 2, 4), double_buf=False, use_16ch_3c=True)
        == 32
    )
    assert prs._select_coalesce_group(3, 16, 512, 64, 8192, 2, 2, double_buf=False) == (
        4,
        104.0,
    )
    assert prs._select_vmem_limit_bytes(104.0) == 112 * 1024 * 1024
    assert prs._select_coalesce_group(
        3, 16, 512, 64, 8192, 2, 2, override=2, double_buf=False
    ) == (2, 80.0)
    assert prs._select_vmem_limit_bytes(80.0) == 96 * 1024 * 1024
    assert prs._select_vmem_limit_bytes(92.0) == 104 * 1024 * 1024


@pytest.mark.parametrize("double_buf", [True, False])
@pytest.mark.parametrize(
    "n,extents,m_loc,h",
    [
        (8, (2, 2, 2), 1024, 8192),
        (16, (2, 2, 4), 512, 8192),
        (32, (2, 4, 4), 256, 8192),
        (32, (2, 4, 4), 64, 8192),
    ],
)
def test_pallas_3d_rs_tpu_export(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    h: int,
    double_buf: bool,
) -> None:
    plan, _ = prs.make_rs3d_plan(_coords(n, extents))
    assert plan is not None
    mesh = _abstract_ep_mesh(n)
    with jax.sharding.use_abstract_mesh(mesh):
        sharded_fn = jax.shard_map(
            lambda x: prs.pallas_3d_reduce_scatter_jax(
                x, "ep", plan, double_buf_override=double_buf
            ),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((n * n * m_loc, h), jnp.bfloat16)
        )
    assert exp.out_avals[0].shape == (n * m_loc, h)
    assert exp.out_avals[0].dtype == jnp.bfloat16


@pytest.mark.parametrize(
    "n,extents,m_loc,h,use_3c,coalesce_g,want_limit",
    [
        (8, (2, 2, 2), 1024, 8192, False, 4, 96 * 1024 * 1024),
        (16, (2, 2, 4), 512, 8192, True, 4, 112 * 1024 * 1024),
        (16, (2, 2, 4), 512, 8192, True, 2, 96 * 1024 * 1024),
        (32, (2, 4, 4), 256, 8192, False, 4, 104 * 1024 * 1024),
    ],
)
def test_pallas_3d_rs_v6_eft_per_color_export(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    h: int,
    use_3c: bool,
    coalesce_g: int,
    want_limit: int,
) -> None:
    plan, _ = prs.make_rs3d_plan(_coords(n, extents))
    assert plan is not None
    mesh = _abstract_ep_mesh(n)
    with jax.sharding.use_abstract_mesh(mesh):
        sharded_fn = jax.shard_map(
            lambda x: prs.pallas_3d_reduce_scatter_jax(
                x,
                "ep",
                plan,
                double_buf_override=False,
                dispatch_mode_override="eft",
                use_16ch_3c_override=use_3c,
                coalesce_g_override=coalesce_g,
                per_color_load_override=True,
            ),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((n * n * m_loc, h), jnp.bfloat16)
        )
    assert exp.out_avals[0].shape == (n * m_loc, h)
    assert exp.out_avals[0].dtype == jnp.bfloat16
    assert str(want_limit) in exp.mlir_module()


def test_rs3d_fp8_wire_env_default_and_cache_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_PALLAS_RS3D_FP8_WIRE", raising=False)
    assert envs.TPU_PALLAS_RS3D_FP8_WIRE == "off"
    for val in ("off", "raw", "row_bf16", "ROW_BF16"):
        monkeypatch.setenv("TPU_PALLAS_RS3D_FP8_WIRE", val)
        assert envs.TPU_PALLAS_RS3D_FP8_WIRE.lower() == val.lower()
    monkeypatch.setenv("TPU_PALLAS_RS3D_FP8_WIRE", "bogus")
    with pytest.raises(ValueError, match="TPU_PALLAS_RS3D_FP8_WIRE"):
        _ = envs.TPU_PALLAS_RS3D_FP8_WIRE
    monkeypatch.delenv("TPU_PALLAS_RS3D_FP8_WIRE", raising=False)

    repo_root = Path(__file__).resolve().parents[2]
    plat_src = (
        repo_root / "src" / "vllm_torchtpu" / "platforms" / "tpu_platform.py"
    ).read_text()
    assert '"TPU_PALLAS_RS3D_FP8_WIRE"' in plat_src
    assert '"TPU_PALLAS_RS3D_FP8_WIRE_SCOPE"' in plat_src
    monkeypatch.delenv("TPU_PALLAS_RS3D_FP8_WIRE_SCOPE", raising=False)
    assert envs.TPU_PALLAS_RS3D_FP8_WIRE_SCOPE == "all"
    for val in ("all", "attn", "moe", "ATTN"):
        monkeypatch.setenv("TPU_PALLAS_RS3D_FP8_WIRE_SCOPE", val)
        assert envs.TPU_PALLAS_RS3D_FP8_WIRE_SCOPE.lower() == val.lower()
    monkeypatch.setenv("TPU_PALLAS_RS3D_FP8_WIRE_SCOPE", "invalid")
    with pytest.raises(ValueError, match="TPU_PALLAS_RS3D_FP8_WIRE_SCOPE"):
        _ = envs.TPU_PALLAS_RS3D_FP8_WIRE_SCOPE
    monkeypatch.delenv("TPU_PALLAS_RS3D_FP8_WIRE_SCOPE", raising=False)


def test_rs3d_fp8_row_quant_dequant_accuracy_and_edges() -> None:
    rng = np.random.default_rng(123)
    x_zero = jnp.zeros((16, 256), dtype=jnp.bfloat16)
    qz, sz = prs._fp8_row_quant_dequant_bf16(x_zero)
    rz = qz.astype(jnp.bfloat16) * sz
    assert np.all(np.isfinite(np.asarray(rz, dtype=np.float32)))
    assert np.all(np.asarray(rz, dtype=np.float32) == 0.0)

    x_huge = jnp.asarray(rng.normal(size=(16, 256)) * 20000.0, dtype=jnp.bfloat16)
    qh, sh = prs._fp8_row_quant_dequant_bf16(x_huge)
    rh = np.asarray(qh.astype(jnp.bfloat16) * sh, dtype=np.float32)
    ref_h = np.asarray(x_huge, dtype=np.float32)
    rel_l2 = np.linalg.norm(rh - ref_h) / np.linalg.norm(ref_h)
    cos = np.sum(rh * ref_h) / (np.linalg.norm(rh) * np.linalg.norm(ref_h))
    assert np.all(np.isfinite(rh))
    assert rel_l2 < 0.06
    assert cos > 0.998
    # Unscaled raw e4m3fn overflows to NaN/clips badly above +-448.
    raw_h = np.asarray(
        x_huge.astype(jnp.float8_e4m3fn).astype(jnp.bfloat16), dtype=np.float32
    )
    raw_rel = np.linalg.norm(raw_h - ref_h) / np.linalg.norm(ref_h)
    assert (not np.all(np.isfinite(raw_h))) or raw_rel > 0.95

    x_chan = rng.normal(size=(32, 512)).astype(np.float32)
    x_chan[:, :4] *= 20.0
    x_chan_bf = jnp.asarray(x_chan, dtype=jnp.bfloat16)
    qc, sc = prs._fp8_row_quant_dequant_bf16(x_chan_bf)
    rc = np.asarray(qc.astype(jnp.bfloat16) * sc, dtype=np.float32)
    ref_c = np.asarray(x_chan_bf, dtype=np.float32)
    cos_c = np.sum(rc * ref_c) / (np.linalg.norm(rc) * np.linalg.norm(ref_c))
    assert cos_c > 0.998


def test_rs3d_fp8_wire_invalid_mode_raises() -> None:
    plan, _ = prs.make_rs3d_plan(_coords(8, (2, 2, 2)))
    assert plan is not None
    mesh = _abstract_ep_mesh(8)
    with jax.sharding.use_abstract_mesh(mesh):
        sharded_fn = jax.shard_map(
            lambda x: prs.pallas_3d_reduce_scatter_jax(
                x, "ep", plan, fp8_wire_mode_override="int8_bad"
            ),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
        with pytest.raises(ValueError, match="fp8_wire_mode"):
            export.export(jax.jit(sharded_fn), platforms=("tpu",))(
                jax.ShapeDtypeStruct((8 * 1024, 8192), jnp.bfloat16)
            )


def test_rs3d_int8_b128_quant_accuracy_and_edges() -> None:
    rng = np.random.default_rng(42)
    x_zero = jnp.zeros((16, 8192), dtype=jnp.bfloat16)
    for use_e8m0 in (True, False):
        qz, sz = prs._int8_b128_quant_bf16(x_zero, use_e8m0=use_e8m0)
        rz = (qz.astype(jnp.bfloat16).reshape(16, 64, 128) * sz[:, :, None]).reshape(
            16, 8192
        )
        assert np.all(np.isfinite(np.asarray(rz, dtype=np.float32)))
        assert np.all(np.asarray(rz, dtype=np.float32) == 0.0)

    x_g = jnp.asarray(rng.normal(size=(32, 8192)) * 0.5, dtype=jnp.bfloat16)
    ref = np.asarray(x_g, dtype=np.float32)
    for use_e8m0, max_rl2 in ((True, 0.015), (False, 0.010)):
        q, s = prs._int8_b128_quant_bf16(x_g, use_e8m0=use_e8m0)
        assert q.dtype == jnp.int8
        rec = np.asarray(
            (q.astype(jnp.bfloat16).reshape(32, 64, 128) * s[:, :, None]).reshape(
                32, 8192
            ),
            dtype=np.float32,
        )
        assert np.all(np.isfinite(rec))
        rl2 = np.linalg.norm(rec - ref) / np.linalg.norm(ref)
        assert rl2 < max_rl2

    x_out = np.asarray(x_g, dtype=np.float32)
    x_out[:, :1] *= 100.0
    x_out_bf = jnp.asarray(x_out, dtype=jnp.bfloat16)
    ref_out = np.asarray(x_out_bf, dtype=np.float32)
    for use_e8m0, max_rl2 in ((True, 0.05), (False, 0.035)):
        q, s = prs._int8_b128_quant_bf16(x_out_bf, use_e8m0=use_e8m0)
        rec = np.asarray(
            (q.astype(jnp.bfloat16).reshape(32, 64, 128) * s[:, :, None]).reshape(
                32, 8192
            ),
            dtype=np.float32,
        )
        assert np.all(np.isfinite(rec))
        assert np.linalg.norm(rec - ref_out) / np.linalg.norm(ref_out) < max_rl2


@pytest.mark.parametrize(
    "fp8_wire_mode",
    ["off", "raw", "row_bf16", "int8_e8m0_b128", "int8_b128_bf16"],
)
@pytest.mark.parametrize("double_buf", [True, False])
@pytest.mark.parametrize(
    "n,extents,m_loc,h,use_3c,per_color,disp",
    [
        (8, (2, 2, 2), 1024, 8192, False, False, "legacy"),
        (16, (2, 2, 4), 512, 8192, False, False, "legacy"),
        (16, (2, 2, 4), 512, 8192, True, True, "eft"),
        (32, (2, 4, 4), 256, 8192, False, False, "legacy"),
    ],
)
def test_rs3d_fp8_wire_tpu_export(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    h: int,
    use_3c: bool,
    per_color: bool,
    disp: str,
    double_buf: bool,
    fp8_wire_mode: str,
) -> None:
    plan, _ = prs.make_rs3d_plan(_coords(n, extents))
    assert plan is not None
    mesh = _abstract_ep_mesh(n)
    with jax.sharding.use_abstract_mesh(mesh):
        sharded_fn = jax.shard_map(
            lambda x: prs.pallas_3d_reduce_scatter_jax(
                x,
                "ep",
                plan,
                double_buf_override=double_buf,
                dispatch_mode_override=disp,
                use_16ch_3c_override=use_3c,
                per_color_load_override=per_color,
                fp8_wire_mode_override=fp8_wire_mode,
            ),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((n * n * m_loc, h), jnp.bfloat16)
        )
    assert exp.out_avals[0].shape == (n * m_loc, h)
    assert exp.out_avals[0].dtype == jnp.bfloat16
    mlir = exp.mlir_module()
    want_name = (
        f"pallas_3d_rs_bf16_n{n}"
        if fp8_wire_mode == "off"
        else f"pallas_3d_rs_fp8_{fp8_wire_mode}_n{n}"
    )
    assert want_name in mlir


@pytest.mark.parametrize("fp8_wire_mode", ["raw", "row_bf16"])
@pytest.mark.parametrize("has_sg", [True, False])
@pytest.mark.parametrize(
    "n,extents,m_loc,h,i_loc,double_buf,use_3c",
    [
        (8, (2, 2, 2), 1024, 8192, 512, True, False),
        (16, (2, 2, 4), 512, 8192, 512, True, False),
        (16, (2, 2, 4), 512, 8192, 512, False, True),
        (32, (2, 4, 4), 256, 8192, 512, True, False),
        (32, (2, 4, 4), 256, 8192, 512, False, False),
    ],
)
def test_rs3d_fp8_wire_fuse_shared_tpu_export(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    h: int,
    i_loc: int,
    double_buf: bool,
    use_3c: bool,
    has_sg: bool,
    fp8_wire_mode: str,
) -> None:
    plan, _ = prs.make_rs3d_plan(_coords(n, extents))
    assert plan is not None
    abs_mesh = _abstract_ep_mesh(n)
    total_m = n * n * m_loc
    if has_sg:
        sharded_fn = jax.shard_map(
            lambda x, sa, wd, wsc, sg: prs.pallas_3d_reduce_scatter_jax(
                x,
                "ep",
                plan,
                double_buf_override=double_buf,
                dispatch_mode_override="eft" if use_3c else "legacy",
                use_16ch_3c_override=use_3c,
                per_color_load_override=use_3c and not double_buf,
                shared_act=sa,
                shared_w=wd,
                shared_w_scale=wsc,
                shared_gate=sg,
                fp8_wire_mode_override=fp8_wire_mode,
            ),
            mesh=abs_mesh,
            in_specs=(
                P("ep", None),
                P("ep", None),
                P("ep", None),
                P(None),
                P("ep", None),
            ),
            out_specs=P("ep", None),
            check_vma=False,
        )
        args = (
            jax.ShapeDtypeStruct((total_m, h), jnp.bfloat16),
            jax.ShapeDtypeStruct((total_m, i_loc), jnp.bfloat16),
            jax.ShapeDtypeStruct((n * i_loc, h), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((h,), jnp.float32),
            jax.ShapeDtypeStruct((total_m, 1), jnp.bfloat16),
        )
    else:
        sharded_fn = jax.shard_map(
            lambda x, sa, wd, wsc: prs.pallas_3d_reduce_scatter_jax(
                x,
                "ep",
                plan,
                double_buf_override=double_buf,
                dispatch_mode_override="eft" if use_3c else "legacy",
                use_16ch_3c_override=use_3c,
                per_color_load_override=use_3c and not double_buf,
                shared_act=sa,
                shared_w=wd,
                shared_w_scale=wsc,
                shared_gate=None,
                fp8_wire_mode_override=fp8_wire_mode,
            ),
            mesh=abs_mesh,
            in_specs=(P("ep", None), P("ep", None), P("ep", None), P(None)),
            out_specs=P("ep", None),
            check_vma=False,
        )
        args = (
            jax.ShapeDtypeStruct((total_m, h), jnp.bfloat16),
            jax.ShapeDtypeStruct((total_m, i_loc), jnp.bfloat16),
            jax.ShapeDtypeStruct((n * i_loc, h), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((h,), jnp.float32),
        )
    with jax.sharding.use_abstract_mesh(abs_mesh):
        exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(*args)
    assert exp.out_avals[0].shape == (n * m_loc, h)
    assert exp.out_avals[0].dtype == jnp.bfloat16
    mlir = exp.mlir_module()
    assert f"fp8_{fp8_wire_mode}_n{n}" in mlir


def test_rs3d_fp8_wire_mb8_falls_back_to_bf16() -> None:
    plan, _ = prs.make_rs3d_plan(_coords(8, (2, 2, 2)))
    assert plan is not None
    mesh = _abstract_ep_mesh(8)
    with jax.sharding.use_abstract_mesh(mesh):
        sharded_fn = jax.shard_map(
            lambda x: prs.pallas_3d_reduce_scatter_jax(
                x,
                "ep",
                plan,
                mb_rows_override=8,
                fp8_wire_mode_override="row_bf16",
            ),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((8 * 1024, 8192), jnp.bfloat16)
        )
    mlir = exp.mlir_module()
    assert "pallas_3d_rs_bf16_n8" in mlir
    assert "fp8_row_bf16" not in mlir


@pytest.mark.parametrize(
    "fp8_wire_mode", ["row_bf16", "int8_e8m0_b128", "int8_b128_bf16"]
)
@pytest.mark.parametrize(
    "n,extents,m_loc,h,use_3c,per_color,disp",
    [
        (8, (2, 2, 2), 1024, 8192, False, False, "legacy"),
        (16, (2, 2, 4), 512, 8192, True, True, "eft"),
        (32, (2, 4, 4), 256, 8192, False, False, "legacy"),
    ],
)
def test_rs3d_prequant_hbm_input_tpu_export(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    h: int,
    use_3c: bool,
    per_color: bool,
    disp: str,
    fp8_wire_mode: str,
) -> None:
    plan, _ = prs.make_rs3d_plan(_coords(n, extents))
    assert plan is not None
    mesh = _abstract_ep_mesh(n)
    q_dt = jnp.float8_e4m3fn if fp8_wire_mode == "row_bf16" else jnp.int8
    total_m = n * n * m_loc
    with jax.sharding.use_abstract_mesh(mesh):
        sharded_fn = jax.shard_map(
            lambda x_q, x_s: prs.pallas_3d_reduce_scatter_jax(
                x_q,
                "ep",
                plan,
                double_buf_override=False,
                dispatch_mode_override=disp,
                use_16ch_3c_override=use_3c,
                per_color_load_override=per_color,
                fp8_wire_mode_override=fp8_wire_mode,
                x_wire_scale=x_s,
            ),
            mesh=mesh,
            in_specs=(P("ep", None), P("ep", None)),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((total_m, h), q_dt),
            jax.ShapeDtypeStruct((total_m, 128), jnp.bfloat16),
        )
    assert exp.out_avals[0].shape == (n * m_loc, h)
    assert exp.out_avals[0].dtype == jnp.bfloat16
    assert f"pallas_3d_rs_fp8_{fp8_wire_mode}_pq_n{n}" in exp.mlir_module()


def test_rs3d_prequant_hbm_input_validation_errors() -> None:
    plan, _ = prs.make_rs3d_plan(_coords(8, (2, 2, 2)))
    assert plan is not None
    mesh = _abstract_ep_mesh(8)
    bad_cases = [
        (True, "row_bf16", jnp.float8_e4m3fn, "double_buf"),
        (False, "raw", jnp.float8_e4m3fn, "scaled wire"),
        (False, "row_bf16", jnp.int8, "x.dtype"),
        (False, "int8_e8m0_b128", jnp.float8_e4m3fn, "x.dtype"),
    ]
    with jax.sharding.use_abstract_mesh(mesh):
        for db, mode, q_dt, msg in bad_cases:
            sharded_fn = jax.shard_map(
                lambda x_q, x_s, db=db, mode=mode: prs.pallas_3d_reduce_scatter_jax(
                    x_q,
                    "ep",
                    plan,
                    double_buf_override=db,
                    fp8_wire_mode_override=mode,
                    x_wire_scale=x_s,
                ),
                mesh=mesh,
                in_specs=(P("ep", None), P("ep", None)),
                out_specs=P("ep", None),
                check_vma=False,
            )
            with pytest.raises(ValueError, match=msg):
                export.export(jax.jit(sharded_fn), platforms=("tpu",))(
                    jax.ShapeDtypeStruct((8 * 1024, 8192), q_dt),
                    jax.ShapeDtypeStruct((8 * 1024, 128), jnp.bfloat16),
                )


@pytest.mark.parametrize(
    "fp8_wire_mode", ["row_bf16", "int8_e8m0_b128", "int8_b128_bf16"]
)
@pytest.mark.parametrize("prequant", [False, True])
@pytest.mark.parametrize(
    "n,extents,m_loc,h,use_3c,per_color,disp",
    [
        (8, (2, 2, 2), 1024, 8192, False, False, "legacy"),
        (16, (2, 2, 4), 512, 8192, True, True, "eft"),
        (32, (2, 4, 4), 256, 8192, False, False, "legacy"),
    ],
)
def test_rs3d_single_dma_tpu_export(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    h: int,
    use_3c: bool,
    per_color: bool,
    disp: str,
    prequant: bool,
    fp8_wire_mode: str,
) -> None:
    plan, _ = prs.make_rs3d_plan(_coords(n, extents))
    assert plan is not None
    mesh = _abstract_ep_mesh(n)
    total_m = n * n * m_loc
    with jax.sharding.use_abstract_mesh(mesh):
        if prequant:
            q_dt = jnp.float8_e4m3fn if fp8_wire_mode == "row_bf16" else jnp.int8
            sharded_fn = jax.shard_map(
                lambda x_q, x_s: prs.pallas_3d_reduce_scatter_jax(
                    x_q,
                    "ep",
                    plan,
                    double_buf_override=False,
                    dispatch_mode_override=disp,
                    use_16ch_3c_override=use_3c,
                    per_color_load_override=per_color,
                    fp8_wire_mode_override=fp8_wire_mode,
                    x_wire_scale=x_s,
                    single_dma_override=True,
                ),
                mesh=mesh,
                in_specs=(P("ep", None), P("ep", None)),
                out_specs=P("ep", None),
                check_vma=False,
            )
            exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
                jax.ShapeDtypeStruct((total_m, h), q_dt),
                jax.ShapeDtypeStruct((total_m, 128), jnp.bfloat16),
            )
            want = f"pallas_3d_rs_fp8_{fp8_wire_mode}_pq_sdma_n{n}"
        else:
            sharded_fn = jax.shard_map(
                lambda x: prs.pallas_3d_reduce_scatter_jax(
                    x,
                    "ep",
                    plan,
                    double_buf_override=False,
                    dispatch_mode_override=disp,
                    use_16ch_3c_override=use_3c,
                    per_color_load_override=per_color,
                    fp8_wire_mode_override=fp8_wire_mode,
                    single_dma_override=True,
                ),
                mesh=mesh,
                in_specs=(P("ep", None),),
                out_specs=P("ep", None),
                check_vma=False,
            )
            exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
                jax.ShapeDtypeStruct((total_m, h), jnp.bfloat16),
            )
            want = f"pallas_3d_rs_fp8_{fp8_wire_mode}_sdma_n{n}"
    assert exp.out_avals[0].shape == (n * m_loc, h)
    assert exp.out_avals[0].dtype == jnp.bfloat16
    assert want in exp.mlir_module()


def test_rs3d_single_dma_roundtrip_packing() -> None:
    rng = np.random.default_rng(99)
    src = jnp.asarray(rng.normal(size=(64, 8192)) * 0.5, dtype=jnp.bfloat16)
    g_size, mb_rows, h = 2, 32, 8192
    n_h_blk = h // 128
    # int8 single-DMA round-trip matches 2-DMA bit-for-bit
    for use_e8m0 in (True, False):
        q, s_2d = prs._int8_b128_quant_bf16(src, use_e8m0=use_e8m0)
        s_sd = s_2d.reshape(g_size, mb_rows // 2, 2 * n_h_blk).reshape(
            g_size * mb_rows, 64
        )
        s_2dma = jnp.tile(s_2d, (1, 128 // n_h_blk))
        rec_sd = (
            q.astype(jnp.bfloat16).reshape(-1, n_h_blk, 128) * s_sd[:, :n_h_blk, None]
        ).reshape(64, h)
        rec_2d = (
            q.astype(jnp.bfloat16).reshape(-1, n_h_blk, 128) * s_2dma[:, :n_h_blk, None]
        ).reshape(64, h)
        assert np.array_equal(
            np.asarray(rec_sd, dtype=np.float32),
            np.asarray(rec_2d, dtype=np.float32),
        )
    # row_bf16 single-DMA round-trip matches 2-DMA bit-for-bit
    qf, sf = prs._fp8_row_quant_dequant_bf16(src)
    sf_sd = jnp.repeat(sf.reshape(g_size, mb_rows // 2, 2), 64, axis=-1).reshape(
        g_size * mb_rows, 64
    )
    assert np.array_equal(
        np.asarray(qf.astype(jnp.bfloat16) * sf_sd[:, :1], dtype=np.float32),
        np.asarray(qf.astype(jnp.bfloat16) * sf, dtype=np.float32),
    )


def test_build_subgroup_rs_prequant_op_executes(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    import types

    import torch

    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import subgroup_reduce_scatter as sgrs

    devs = _require_cpu_devices(8, request)
    if devs is None:
        return
    mesh = Mesh(np.array(devs), ("ep",))
    captured: dict[str, object] = {}

    class _FakeOp:
        def __init__(self, name, fn, **_kw):
            self.name = name
            self.fn = fn

        def register_fake(self, fake_fn):
            self.fake_fn = fake_fn
            captured["fake_fn"] = fake_fn

    fake_pallas = types.SimpleNamespace(
        jax_op=lambda name, fn, **kw: _FakeOp(name, fn, **kw)
    )
    fake_tpu_mod = types.SimpleNamespace(pallas=fake_pallas)
    monkeypatch.setattr(torch, "tpu", fake_tpu_mod, raising=False)
    import sys

    monkeypatch.setitem(sys.modules, "torch.tpu", fake_tpu_mod)
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.pallas_all_gather_3d.resolve_mesh_device_coords",
        lambda _devs: (_coords(8, (2, 2, 2)), "mock"),
    )
    monkeypatch.setattr(envs, "TPU_PALLAS_RS3D_FP8_WIRE", "int8_b128_bf16")
    monkeypatch.setattr(envs, "TPU_PALLAS_RS3D_DOUBLE_BUF", False)
    op, mode = sgrs.build_subgroup_rs_prequant_op(mesh, "ep")
    assert op is not None
    assert mode == "int8_b128_bf16"
    assert op.name == "pallas::subgroup_rs3d_prequant_tp8_int8_b128_bf16"
    out = captured["fake_fn"](
        torch.empty((8192, 8192), dtype=torch.int8),
        torch.empty((8192, 128), dtype=torch.bfloat16),
    )
    assert out.shape == (1024, 8192)
    assert out.dtype == torch.bfloat16
    # int8_col_bf16 supports prequant HBM input with per-rank (8, H) bf16 scale.
    monkeypatch.setattr(envs, "TPU_PALLAS_RS3D_FP8_WIRE", "int8_col_bf16")
    op_col, mode_col = sgrs.build_subgroup_rs_prequant_op(mesh, "ep")
    assert op_col is not None
    assert mode_col == "int8_col_bf16"
    assert op_col.name == "pallas::subgroup_rs3d_prequant_tp8_int8_col_bf16"
    out_col = captured["fake_fn"](
        torch.empty((8192, 8192), dtype=torch.int8),
        torch.empty((8, 8192), dtype=torch.bfloat16),
    )
    assert out_col.shape == (1024, 8192)
    assert out_col.dtype == torch.bfloat16


@pytest.mark.parametrize("fp8_wire_mode", ["int8_col_bf16", "int8_16sl_bf16"])
@pytest.mark.parametrize("double_buf", [True, False])
@pytest.mark.parametrize(
    "n,extents,m_loc,h,use_3c,per_color,disp",
    [
        (8, (2, 2, 2), 1024, 8192, False, False, "legacy"),
        (16, (2, 2, 4), 512, 8192, True, True, "eft"),
        (32, (2, 4, 4), 256, 8192, False, False, "legacy"),
    ],
)
def test_rs3d_strict_2d_int8_tpu_export(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    h: int,
    use_3c: bool,
    per_color: bool,
    disp: str,
    double_buf: bool,
    fp8_wire_mode: str,
) -> None:
    plan, _ = prs.make_rs3d_plan(_coords(n, extents))
    assert plan is not None
    mesh = _abstract_ep_mesh(n)
    with jax.sharding.use_abstract_mesh(mesh):
        sharded_fn = jax.shard_map(
            lambda x: prs.pallas_3d_reduce_scatter_jax(
                x,
                "ep",
                plan,
                double_buf_override=double_buf,
                dispatch_mode_override=disp,
                use_16ch_3c_override=use_3c,
                per_color_load_override=per_color,
                fp8_wire_mode_override=fp8_wire_mode,
            ),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((n * n * m_loc, h), jnp.bfloat16)
        )
    assert exp.out_avals[0].shape == (n * m_loc, h)
    assert exp.out_avals[0].dtype == jnp.bfloat16
    assert f"pallas_3d_rs_fp8_{fp8_wire_mode}_n{n}" in exp.mlir_module()


def test_rs3d_16sl_and_col_prequant_tpu_export() -> None:
    plan, _ = prs.make_rs3d_plan(_coords(8, (2, 2, 2)))
    assert plan is not None
    mesh = _abstract_ep_mesh(8)
    with jax.sharding.use_abstract_mesh(mesh):
        ok_fn = jax.shard_map(
            lambda x_q, x_s: prs.pallas_3d_reduce_scatter_jax(
                x_q,
                "ep",
                plan,
                double_buf_override=False,
                fp8_wire_mode_override="int8_16sl_bf16",
                x_wire_scale=x_s,
            ),
            mesh=mesh,
            in_specs=(P("ep", None), P("ep", None)),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(ok_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((8 * 1024, 8192), jnp.int8),
            jax.ShapeDtypeStruct((8 * 1024, 128), jnp.bfloat16),
        )
        assert "pallas_3d_rs_fp8_int8_16sl_bf16_pq_n8" in exp.mlir_module()

        col_fn = jax.shard_map(
            lambda x_q, x_s: prs.pallas_3d_reduce_scatter_jax(
                x_q,
                "ep",
                plan,
                double_buf_override=False,
                fp8_wire_mode_override="int8_col_bf16",
                x_wire_scale=x_s,
            ),
            mesh=mesh,
            in_specs=(P("ep", None), P("ep", None)),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp_col = export.export(jax.jit(col_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((8 * 1024, 8192), jnp.int8),
            jax.ShapeDtypeStruct((8 * 8, 8192), jnp.bfloat16),
        )
        assert exp_col.out_avals[0].shape == (1024, 8192)
        assert exp_col.out_avals[0].dtype == jnp.bfloat16
        assert "pallas_3d_rs_fp8_int8_col_bf16_pq_n8" in exp_col.mlir_module()

        with pytest.raises(ValueError, match=r"bf16 \(8, 8192\)"):
            export.export(jax.jit(col_fn), platforms=("tpu",))(
                jax.ShapeDtypeStruct((8 * 1024, 8192), jnp.int8),
                jax.ShapeDtypeStruct((8 * 1024, 128), jnp.bfloat16),
            )


@pytest.mark.parametrize(
    "n,extents,m_loc,h,use_3c,per_color,disp",
    [
        (8, (2, 2, 2), 1024, 8192, False, False, "legacy"),
        (16, (2, 2, 4), 512, 8192, True, True, "eft"),
        (32, (2, 4, 4), 256, 8192, False, False, "legacy"),
    ],
)
def test_rs3d_int8_col_prequant_multi_topo_tpu_export(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    h: int,
    use_3c: bool,
    per_color: bool,
    disp: str,
) -> None:
    plan, _ = prs.make_rs3d_plan(_coords(n, extents))
    assert plan is not None
    mesh = _abstract_ep_mesh(n)
    with jax.sharding.use_abstract_mesh(mesh):
        col_fn = jax.shard_map(
            lambda x_q, x_s: prs.pallas_3d_reduce_scatter_jax(
                x_q,
                "ep",
                plan,
                double_buf_override=False,
                dispatch_mode_override=disp,
                use_16ch_3c_override=use_3c,
                per_color_load_override=per_color,
                fp8_wire_mode_override="int8_col_bf16",
                x_wire_scale=x_s,
            ),
            mesh=mesh,
            in_specs=(P("ep", None), P("ep", None)),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(col_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((n * n * m_loc, h), jnp.int8),
            jax.ShapeDtypeStruct((n * 8, h), jnp.bfloat16),
        )
    assert exp.out_avals[0].shape == (n * m_loc, h)
    assert exp.out_avals[0].dtype == jnp.bfloat16
    assert f"pallas_3d_rs_fp8_int8_col_bf16_pq_n{n}" in exp.mlir_module()


@pytest.mark.parametrize(
    "n,extents,m_loc,h",
    [
        (8, (2, 2, 2), 1024, 8192),
        (16, (2, 2, 4), 512, 8192),
        (32, (2, 4, 4), 256, 8192),
    ],
)
def test_rs3d_pure_prefill_cond_tpu_export(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    h: int,
) -> None:
    plan, _ = prs.make_rs3d_plan(_coords(n, extents))
    assert plan is not None
    mesh = _abstract_ep_mesh(n)

    def cond_fn(x: jax.Array, req_dist: jax.Array) -> jax.Array:
        return jax.lax.cond(
            req_dist[0] == 0,
            lambda t: prs.pallas_3d_reduce_scatter_jax(
                t, "ep", plan, fp8_wire_mode_override="int8_col_bf16"
            ),
            lambda t: prs.pallas_3d_reduce_scatter_jax(
                t, "ep", plan, fp8_wire_mode_override="off"
            ),
            x,
        )

    with jax.sharding.use_abstract_mesh(mesh):
        sharded = jax.shard_map(
            cond_fn,
            mesh=mesh,
            in_specs=(P("ep", None), P(None)),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(sharded), platforms=("tpu",))(
            jax.ShapeDtypeStruct((n * n * m_loc, h), jnp.bfloat16),
            jax.ShapeDtypeStruct((3,), jnp.int32),
        )
    mlir = exp.mlir_module()
    assert exp.out_avals[0].shape == (n * m_loc, h)
    assert "stablehlo.case" in mlir or "stablehlo.if" in mlir
    assert f"pallas_3d_rs_fp8_int8_col_bf16_n{n}" in mlir
    assert f"pallas_3d_rs_bf16_n{n}" in mlir


def test_rs3d_unfused_scope_override_distinct_op_names(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    import sys
    import types

    import torch

    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import subgroup_reduce_scatter as sgrs

    devs = _require_cpu_devices(8, request)
    if devs is None:
        return
    mesh = Mesh(np.array(devs), ("ep",))

    class _FakeOp:
        def __init__(self, name, fn, **_kw):
            self.name = name
            self.fn = fn

        def register_fake(self, _fake_fn):
            pass

    fake_tpu_mod = types.SimpleNamespace(
        pallas=types.SimpleNamespace(
            jax_op=lambda name, fn, **kw: _FakeOp(name, fn, **kw)
        )
    )
    monkeypatch.setattr(torch, "tpu", fake_tpu_mod, raising=False)
    monkeypatch.setitem(sys.modules, "torch.tpu", fake_tpu_mod)
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.pallas_all_gather_3d.resolve_mesh_device_coords",
        lambda _devs: (_coords(8, (2, 2, 2)), "mock"),
    )
    monkeypatch.setattr(envs, "TPU_PALLAS_RS3D_FP8_WIRE", "int8_col_bf16")
    monkeypatch.setattr(envs, "TPU_PALLAS_RS3D_FP8_WIRE_SCOPE", "attn")
    op_attn = sgrs.build_subgroup_reduce_scatter_op(
        mesh, "ep", mode="pallas_3d_bf16", fp8_wire_override="int8_col_bf16"
    )
    op_moe = sgrs.build_subgroup_reduce_scatter_op(
        mesh, "ep", mode="pallas_3d_bf16", fp8_wire_override="off"
    )
    assert op_attn is not None and op_moe is not None
    assert op_attn.name != op_moe.name
    assert "fp8_int8_col_bf16" in op_attn.name
    assert "fp8_" not in op_moe.name


@pytest.mark.parametrize("m_loc", [24, 152])
def test_rs3d_bf16_unaligned_m_loc_falls_back_to_psum_scatter(m_loc: int) -> None:
    """32ch M=768 (m_loc=24) and M=4864 (m_loc=152) must avoid auto mb=8."""
    plan, _ = prs.make_rs3d_plan(_coords(32, (2, 4, 4)))
    assert plan is not None
    assert prs._select_vmem_mb_rows(m_loc, plan.extents, double_buf=False) is None
    assert prs._select_vmem_mb_rows(m_loc, plan.extents, double_buf=True) is None
    mesh = _abstract_ep_mesh(32)
    with jax.sharding.use_abstract_mesh(mesh):
        sharded_fn = jax.shard_map(
            lambda x: prs.pallas_3d_reduce_scatter_jax(
                x, "ep", plan, double_buf_override=False
            ),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((32 * 32 * m_loc, 8192), jnp.bfloat16)
        )
    assert exp.out_avals[0].shape == (32 * m_loc, 8192)
    assert "pallas_3d_rs_" not in exp.mlir_module()


@pytest.mark.parametrize(
    "n,extents,m_loc",
    [
        (16, (2, 2, 4), 512),
        (32, (2, 4, 4), 256),
    ],
)
def test_rs3d_shdn_stream_tpu_export(
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
) -> None:
    """Streaming shared_down (~6 MiB extra VMEM) exports cleanly on 16ch/32ch."""
    from vllm_torchtpu import envs

    assert envs.TPU_RS3D_SHDN_STREAM is False
    plan, _ = prs.make_rs3d_plan(_coords(n, extents))
    assert plan is not None
    abs_mesh = _abstract_ep_mesh(n)
    with jax.sharding.use_abstract_mesh(abs_mesh):
        fn = jax.shard_map(
            lambda x, sa, sw, sws, sg: prs.pallas_3d_reduce_scatter_jax(
                x,
                "ep",
                plan,
                double_buf_override=False,
                use_16ch_3c_override=False,
                per_color_load_override=True,
                dispatch_mode_override="eft",
                shared_act=sa,
                shared_w=sw,
                shared_w_scale=sws,
                shared_gate=sg,
                shdn_stream_override=True,
            ),
            mesh=abs_mesh,
            in_specs=(
                P("ep", None),
                P("ep", None),
                P(None, None),
                P(
                    None,
                ),
                P("ep", None),
            ),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((n * n * m_loc, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((n * n * m_loc, 1024), jnp.bfloat16),
            jax.ShapeDtypeStruct((1024, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((n * n * m_loc, 1), jnp.bfloat16),
        )
    assert exp.out_avals[0].shape == (n * m_loc, 8192)
    assert f"pallas_3d_rs_shdn_stream_n{n}" in exp.mlir_module()


@pytest.mark.parametrize(
    "n,extents,m_loc,use_3c",
    [
        (16, (2, 2, 4), 512, True),
        (32, (2, 4, 4), 256, False),
    ],
)
def test_build_subgroup_rs_shared_down_op_streams_with_16ch_3c(
    monkeypatch: pytest.MonkeyPatch,
    n: int,
    extents: tuple[int, int, int],
    m_loc: int,
    use_3c: bool,
    request: pytest.FixtureRequest,
) -> None:
    """build_subgroup_rs_shared_down_op must emit shdn_stream even with 16CH_3C=1."""
    import sys
    import types

    import torch
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType, use_abstract_mesh

    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import subgroup_reduce_scatter as sgrs

    devs = _require_cpu_devices(n, request, batch=False)
    if devs is None:
        return
    mesh = Mesh(np.array(devs), ("ep",))

    class _FakeOp:
        def __init__(self, name, fn, **_kw):
            self.name = name
            self.fn = fn

        def register_fake(self, _fake_fn):
            pass

    fake_tpu_mod = types.SimpleNamespace(
        pallas=types.SimpleNamespace(
            jax_op=lambda name, fn, **kw: _FakeOp(name, fn, **kw)
        )
    )
    monkeypatch.setattr(torch, "tpu", fake_tpu_mod, raising=False)
    monkeypatch.setitem(sys.modules, "torch.tpu", fake_tpu_mod)
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.pallas_all_gather_3d.resolve_mesh_device_coords",
        lambda _devs: (_coords(n, extents), "mock"),
    )
    monkeypatch.setattr(envs, "TPU_PALLAS_RS3D_16CH_3C", use_3c)
    monkeypatch.setattr(envs, "TPU_PALLAS_RS3D_DOUBLE_BUF", False)
    monkeypatch.setattr(envs, "TPU_PALLAS_RS3D_MB_ROWS", 0)
    monkeypatch.setattr(envs, "TPU_PALLAS_RS3D_PER_COLOR_LOAD", True)
    monkeypatch.setattr(envs, "TPU_PALLAS_RS3D_DISPATCH_MODE", "eft")
    monkeypatch.setattr(envs, "TPU_RS3D_SHDN_STREAM", True)
    monkeypatch.setattr(envs, "TPU_PALLAS_RS3D_FP8_WIRE", "int8_col_bf16")
    monkeypatch.setattr(envs, "TPU_PALLAS_RS3D_FP8_WIRE_SCOPE", "attn")
    sgrs._OP_CACHE.clear()

    shdn_op = sgrs.build_subgroup_rs_shared_down_op(mesh, "ep", has_sg=True)
    attn_op = sgrs.build_subgroup_reduce_scatter_op(
        mesh, "ep", mode="pallas_3d_bf16", fp8_wire_override="int8_col_bf16"
    )
    assert shdn_op is not None and attn_op is not None
    assert "fp8_" not in shdn_op.name
    assert "fp8_int8_col_bf16" in attn_op.name

    abs_mesh = AbstractMesh(
        (n,),
        ("ep",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", 1, "tpu"),
    )
    with use_abstract_mesh(abs_mesh):
        # Re-export the exact lambda body produced by build_subgroup_rs_shared_down_op.
        plan, _ = prs.make_rs3d_plan(_coords(n, extents))
        assert plan is not None
        sharded_fn = jax.shard_map(
            lambda x, sa, wd, wsc, sg: prs.pallas_3d_reduce_scatter_jax(
                x,
                "ep",
                plan,
                shared_act=sa,
                shared_w=wd,
                shared_w_scale=wsc,
                shared_gate=sg,
                fp8_wire_mode_override="off",
            ),
            mesh=abs_mesh,
            in_specs=(
                P("ep", None),
                P("ep", None),
                P(None, None),
                P(
                    None,
                ),
                P("ep", None),
            ),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((n * n * m_loc, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((n * n * m_loc, 1024), jnp.bfloat16),
            jax.ShapeDtypeStruct((1024, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((n * n * m_loc, 1), jnp.bfloat16),
        )
    assert f"pallas_3d_rs_shdn_stream_n{n}" in exp.mlir_module()
    # On 16CH_3C=1, shdn_stream must shrink coalesce g=4->2 (86.05 MiB) while
    # keeping mb_rows=64 instead of falling back to mb_rows=32 or unfused.
    eff_plan = prs._resolve_effective_plan(plan, use_16ch_3c=use_3c)
    want_mb = 64 if (n == 16 and use_3c) else 32
    assert (
        prs._select_vmem_mb_rows(
            m_loc, eff_plan.extents, double_buf=False, use_16ch_3c=use_3c
        )
        == want_mb
    )


@pytest.mark.parametrize(
    "n,extents,db,rd,use_3c,pcl,want_name,want_g,want_mb",
    [
        (32, (4, 4, 2), False, 2, False, False, "pallas_3d_rs_shdn_rt1024_n32", 4, 32),
        (32, (4, 4, 2), False, 2, False, True, "pallas_3d_rs_shdn_rt1024_n32", 4, 32),
        (16, (2, 4, 2), False, 2, False, False, "pallas_3d_rs_shdn_n16", 4, 32),
        (16, (2, 4, 2), False, 2, True, True, "pallas_3d_rs_shdn_rt4096_n16", 2, 64),
        (16, (2, 4, 2), False, 1, True, True, "pallas_3d_rs_shdn_rt4096_n16", 4, 64),
        (8, (2, 2, 2), True, 1, False, False, "pallas_3d_rs_shdn_n8", 4, 64),
    ],
)
def test_shdn_res_tiled_tpu_export(
    caplog, n, extents, db, rd, use_3c, pcl, want_name, want_g, want_mb
):
    import logging
    from pathlib import Path

    from jax import export
    from jax.sharding import (
        AbstractDevice,
        AbstractMesh,
        NamedSharding,
        use_abstract_mesh,
    )
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu import envs

    assert envs.TPU_RS3D_SHDN_RES_TILED is False
    tpu_platform_src = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "vllm_torchtpu"
        / "platforms"
        / "tpu_platform.py"
    ).read_text()
    assert '"TPU_RS3D_SHDN_RES_TILED"' in tpu_platform_src

    plan, summary = prs.make_rs3d_plan(_coords(n, extents))
    assert plan is not None, summary
    abs_mesh = AbstractMesh(
        (n,), ("ep",), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
    )
    h, i_loc = 8192, 64
    with caplog.at_level(logging.INFO), use_abstract_mesh(abs_mesh):
        s_ep = NamedSharding(abs_mesh, P("ep"))
        s_ep2 = NamedSharding(abs_mesh, P("ep", None))
        s_r = NamedSharding(abs_mesh, P())
        sharded_fn = jax.shard_map(
            lambda x, sa, wd, wsc, sg: prs.pallas_3d_reduce_scatter_jax(
                x,
                axis_name="ep",
                plan=plan,
                barrier=True,
                shared_act=sa,
                shared_w=wd,
                shared_w_scale=wsc,
                shared_gate=sg,
                double_buf_override=db,
                ring_depth_override=rd,
                use_16ch_3c_override=use_3c,
                mb_rows_override=0,
                coalesce_g_override=0,
                dispatch_mode_override="legacy",
                per_color_load_override=pcl,
                fp8_wire_mode_override="off",
                single_dma_override=False,
                shdn_stream_override=False,
                shdn_res_tiled_override=True,
            ),
            mesh=abs_mesh,
            in_specs=(P("ep", None), P("ep", None), P(), P(), P("ep")),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(sharded_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((n * 8192, h), jnp.bfloat16, sharding=s_ep2),
            jax.ShapeDtypeStruct((n * 8192, i_loc), jnp.bfloat16, sharding=s_ep2),
            jax.ShapeDtypeStruct((i_loc, h), jnp.float8_e4m3fn, sharding=s_r),
            jax.ShapeDtypeStruct((h,), jnp.float32, sharding=s_r),
            jax.ShapeDtypeStruct((n * 8192,), jnp.bfloat16, sharding=s_ep),
        )
    assert want_name in exp.mlir_module()
    if (n == 32) or (n == 16 and use_3c):
        assert f"mb_rows={want_mb}" in caplog.text
        assert f"g={want_g}" in caplog.text


@pytest.mark.parametrize("m_loc,h", [(12, 128), (16, 64)])
def test_rs3d_fuse_shared_unaligned_runs_xla_shared_down(
    m_loc: int,
    h: int,
    request: pytest.FixtureRequest,
) -> None:
    """fuse_shared must not be silently dropped when falling back to psum_scatter."""
    devs = _require_cpu_devices(8, request)
    if devs is None:
        return
    n = 8
    plan, _ = prs.make_rs3d_plan(_coords(n, (2, 2, 2)))
    assert plan is not None
    rng = np.random.default_rng(11)
    total_m = n * n * m_loc
    i_loc = 32
    x = rng.standard_normal((total_m, h)).astype(np.float32)
    sa = rng.standard_normal((total_m, i_loc)).astype(np.float32)
    wd = rng.standard_normal((i_loc, h)).astype(np.float32)
    wsc = rng.uniform(0.5, 1.5, size=(h,)).astype(np.float32)
    sg = rng.standard_normal((total_m, 1)).astype(np.float32)

    mesh = Mesh(np.array(devs), ("ep",))
    fn = jax.jit(
        jax.shard_map(
            lambda x_, sa_, wd_, wsc_, sg_: prs.pallas_3d_reduce_scatter_jax(
                x_,
                "ep",
                plan,
                shared_act=sa_,
                shared_w=wd_,
                shared_w_scale=wsc_,
                shared_gate=sg_,
                fp8_wire_mode_override="off",
            ),
            mesh=mesh,
            in_specs=(
                P("ep", None),
                P("ep", None),
                P(None, None),
                P(None),
                P("ep", None),
            ),
            out_specs=P("ep", None),
            check_vma=False,
        )
    )
    got = np.asarray(
        fn(
            jnp.asarray(x, dtype=jnp.bfloat16),
            jnp.asarray(sa, dtype=jnp.bfloat16),
            jnp.asarray(wd, dtype=jnp.bfloat16),
            jnp.asarray(wsc, dtype=jnp.float32),
            jnp.asarray(sg, dtype=jnp.bfloat16),
        ),
        dtype=np.float32,
    )
    x_bf = np.asarray(jnp.asarray(x, dtype=jnp.bfloat16), dtype=np.float32)
    sa_bf = np.asarray(jnp.asarray(sa, dtype=jnp.bfloat16), dtype=np.float32)
    wd_bf = np.asarray(jnp.asarray(wd, dtype=jnp.bfloat16), dtype=np.float32)
    sg_bf = np.asarray(jnp.asarray(sg, dtype=jnp.bfloat16), dtype=np.float32)
    sh = (sa_bf @ wd_bf) * (1.0 / (1.0 + np.exp(-sg_bf))) * wsc[None, :]
    want = (x_bf + sh).reshape(n, n * m_loc, h).sum(axis=0)
    np.testing.assert_allclose(got, want, rtol=3e-2, atol=0.15)


@pytest.mark.parametrize("h", [128, 384])
def test_rs3d_fuse_shared_odd_128_h_falls_back_cleanly(
    h: int,
    request: pytest.FixtureRequest,
) -> None:
    """Resident fused shared_down uses h_tile>=256; odd 128*k H must not corrupt."""
    from jax.experimental.pallas import tpu as pltpu

    devs = _require_cpu_devices(8, request)
    if devs is None:
        return
    n, m_loc, i_loc = 8, 128, 128
    plan, _ = prs.make_rs3d_plan(_coords(n, (2, 2, 2)))
    assert plan is not None
    rng = np.random.default_rng(17)
    total_m = n * n * m_loc
    x = rng.standard_normal((total_m, h)).astype(np.float32) * 0.25
    sa = rng.standard_normal((total_m, i_loc)).astype(np.float32) * 0.25
    wd = rng.standard_normal((i_loc, h)).astype(np.float32) * 0.25
    wsc = rng.uniform(0.5, 1.5, size=(h,)).astype(np.float32)
    sg = rng.standard_normal((total_m, 1)).astype(np.float32)

    mesh = Mesh(np.array(devs), ("ep",))
    fn = jax.jit(
        jax.shard_map(
            lambda x_, sa_, wd_, wsc_, sg_: prs.pallas_3d_reduce_scatter_jax(
                x_,
                "ep",
                plan,
                interpret=pltpu.InterpretParams(),
                shared_act=sa_,
                shared_w=wd_,
                shared_w_scale=wsc_,
                shared_gate=sg_,
                fp8_wire_mode_override="off",
                shdn_stream_override=False,
            ),
            mesh=mesh,
            in_specs=(
                P("ep", None),
                P("ep", None),
                P(None, None),
                P(None),
                P("ep", None),
            ),
            out_specs=P("ep", None),
            check_vma=False,
        )
    )
    got = np.asarray(
        fn(
            jnp.asarray(x, dtype=jnp.bfloat16),
            jnp.asarray(sa, dtype=jnp.bfloat16),
            jnp.asarray(wd, dtype=jnp.bfloat16),
            jnp.asarray(wsc, dtype=jnp.float32),
            jnp.asarray(sg, dtype=jnp.bfloat16),
        ),
        dtype=np.float32,
    )
    x_bf = np.asarray(jnp.asarray(x, dtype=jnp.bfloat16), dtype=np.float32)
    sa_bf = np.asarray(jnp.asarray(sa, dtype=jnp.bfloat16), dtype=np.float32)
    wd_bf = np.asarray(jnp.asarray(wd, dtype=jnp.bfloat16), dtype=np.float32)
    sg_bf = np.asarray(jnp.asarray(sg, dtype=jnp.bfloat16), dtype=np.float32)
    sh = (sa_bf @ wd_bf) * (1.0 / (1.0 + np.exp(-sg_bf))) * wsc[None, :]
    want = (x_bf + sh).reshape(n, n * m_loc, h).sum(axis=0)
    np.testing.assert_allclose(got, want, rtol=3e-2, atol=0.15)


@pytest.mark.parametrize(
    "h,fp8_wire_mode",
    [(2048, "int8_b128_bf16"), (4096, "int8_e8m0_b128")],
)
def test_rs3d_single_dma_sub8192_odd_row_scales_interpret(
    h: int,
    fp8_wire_mode: str,
    request: pytest.FixtureRequest,
) -> None:
    """Single-DMA scale packing with n_h_blk < 64 must keep odd-row scales intact."""
    from jax.experimental.pallas import tpu as pltpu

    devs = _require_cpu_devices(8, request)
    if devs is None:
        return
    n, m_loc = 8, 32
    plan, _ = prs.make_rs3d_plan(_coords(n, (2, 2, 2)))
    assert plan is not None
    rng = np.random.default_rng(7)
    x = rng.standard_normal((n * n * m_loc, h)).astype(np.float32) * 0.1
    # Amplify odd rows 500x so leaking even-row scale into odd rows fails loudly.
    x[1::2, :] *= 500.0
    x_bf = jnp.asarray(x, dtype=jnp.bfloat16)

    mesh = Mesh(np.array(devs), ("ep",))
    fn = jax.jit(
        jax.shard_map(
            lambda inp: prs.pallas_3d_reduce_scatter_jax(
                inp,
                "ep",
                plan,
                barrier=False,
                mb_rows_override=16,
                coalesce_g_override=1,
                ring_depth_override=1,
                double_buf_override=False,
                fp8_wire_mode_override=fp8_wire_mode,
                single_dma_override=True,
            ),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
    )
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
        got = np.asarray(fn(x_bf), dtype=np.float32)
    want = np.asarray(x_bf, dtype=np.float32).reshape(n, n * m_loc, h).sum(axis=0)
    odd_got = got[1::2]
    odd_want = want[1::2]
    odd_cos = float(
        np.dot(odd_got.ravel(), odd_want.ravel())
        / (np.linalg.norm(odd_got.ravel()) * np.linalg.norm(odd_want.ravel()))
    )
    odd_rl2 = float(np.linalg.norm(odd_got - odd_want) / np.linalg.norm(odd_want))
    assert odd_cos > 0.999, f"odd_cos={odd_cos}"
    assert odd_rl2 < 0.03, f"odd_rl2={odd_rl2}"


def test_quant_for_rs3d_prequant_int8_col_bf16_accuracy() -> None:
    import torch

    from vllm_torchtpu.models.vllm import qwen3_5_patch

    torch.manual_seed(0)
    m_local, h = 8192, 8192
    x = torch.randn((m_local, h), dtype=torch.bfloat16)
    q, s_8h = qwen3_5_patch._quant_for_rs3d_prequant(x, "int8_col_bf16")
    assert q.dtype == torch.int8
    assert q.shape == (m_local, h)
    assert s_8h.dtype == torch.bfloat16
    assert s_8h.shape == (8, h)
    assert torch.equal(s_8h, s_8h[:1, :].expand_as(s_8h))
    deq = q.to(torch.bfloat16) * s_8h[:1, :]
    rl2 = ((deq.float() - x.float()).norm() / x.float().norm()).item()
    assert rl2 < 0.02, f"unexpected int8_col_bf16 rl2={rl2}"


def test_quant_for_rs3d_prequant_int8_col_matches_op_contract() -> None:
    import torch

    from vllm_torchtpu.models.vllm import qwen3_5_patch

    n, m_loc, h = 8, 1024, 8192
    x = torch.randn((n * m_loc, h), dtype=torch.bfloat16)
    q, s_8h = qwen3_5_patch._quant_for_rs3d_prequant(x, "int8_col_bf16")
    assert q.shape == (n * m_loc, h) and s_8h.shape == (8, h)
    plan, _ = prs.make_rs3d_plan(_coords(n, (2, 2, 2)))
    assert plan is not None
    mesh = _abstract_ep_mesh(n)
    with jax.sharding.use_abstract_mesh(mesh):
        col_fn = jax.shard_map(
            lambda x_q, x_s: prs.pallas_3d_reduce_scatter_jax(
                x_q,
                "ep",
                plan,
                double_buf_override=False,
                fp8_wire_mode_override="int8_col_bf16",
                x_wire_scale=x_s,
            ),
            mesh=mesh,
            in_specs=(P("ep", None), P("ep", None)),
            out_specs=P("ep", None),
            check_vma=False,
        )
        exp = export.export(jax.jit(col_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((n * q.shape[0], q.shape[1]), jnp.int8),
            jax.ShapeDtypeStruct((n * s_8h.shape[0], s_8h.shape[1]), jnp.bfloat16),
        )
    assert exp.out_avals[0].shape == (n * m_loc, h)
    assert "pallas_3d_rs_fp8_int8_col_bf16_pq_n8" in exp.mlir_module()


def test_tp_reduce_scatter_prefill_cond_prefers_mamba_dist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import torch

    from vllm_torchtpu.models.vllm import qwen3_5_patch

    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        qwen3_5_patch,
        "_subgroup_rs_op",
        lambda x: (calls.append(("bf16", None)), x[:1])[1],
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "_subgroup_rs_attn_op",
        lambda x: (calls.append(("bf16_attn", None)), x[:1])[1],
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "_subgroup_rs_moe_op",
        lambda x: (calls.append(("bf16_moe", None)), x[:1])[1],
    )
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_prequant_op", None)
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_divisor", 8)
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_min_tokens", 0)
    monkeypatch.setattr(
        qwen3_5_patch,
        "_subgroup_rs_prefill_cond_op",
        lambda x, d: (calls.append(("cond", tuple(d.tolist()))), x[:1])[1],
    )
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_prefill_cond_scope", "attn")

    req_dist = torch.tensor([0, 2, 2], dtype=torch.int32)
    mamba_dist = torch.tensor([2, 2, 2], dtype=torch.int32)
    monkeypatch.setattr(
        "vllm.forward_context.get_forward_context",
        lambda: types.SimpleNamespace(
            attn_metadata={
                "l0": types.SimpleNamespace(
                    request_distribution=req_dist,
                    mamba_request_distribution=mamba_dist,
                )
            }
        ),
    )
    x = torch.zeros((8, 128), dtype=torch.bfloat16)
    qwen3_5_patch._tp_reduce_scatter_dim0(x, callsite="attn")
    qwen3_5_patch._tp_reduce_scatter_dim0(x, callsite="moe")
    assert calls == [("cond", (2, 2, 2)), ("bf16_moe", None)]

    calls.clear()
    monkeypatch.setattr(
        "vllm.forward_context.get_forward_context",
        lambda: types.SimpleNamespace(
            attn_metadata={
                "l0": types.SimpleNamespace(
                    request_distribution=req_dist,
                    mamba_request_distribution=None,
                )
            }
        ),
    )
    qwen3_5_patch._tp_reduce_scatter_dim0(x, callsite="attn")
    assert calls == [("cond", (0, 2, 2))]

    calls.clear()
    monkeypatch.setattr(
        "vllm.forward_context.get_forward_context",
        lambda: types.SimpleNamespace(attn_metadata=None),
    )
    qwen3_5_patch._tp_reduce_scatter_dim0(x, callsite="attn")
    assert calls == [("bf16_attn", None)]
