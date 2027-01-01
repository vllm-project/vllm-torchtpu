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
"""TP all-reduce of small bf16 activations with a Pallas kernel
(TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES; kernels/collectives/tp_all_reduce.py).

`arm` runs once at the end of TPUModelRunner.load_model. It is collective over
the TP group: it builds the op's mesh (the EP mesh, which must span the same
ranks as the TP group and the whole world, so every Pallas kernel in a module
shares one device assignment), checks that every rank armed with a distinct
mesh index, and runs the kernel once on inputs whose sums are exact. After
that, TpuDeviceCommunicator.all_reduce of the TP group sends every 2-D bf16
tensor through one torch op. Inside it the token count is static (torch_tpu
exports one program per count): the kernel serves views up to the byte cap,
and a larger tensor (a prefill chunk) takes a psum over the same mesh, which
XLA lowers as it lowers the usual all-reduce. The kernel's output bits can
differ from XLA's all-reduce: it sums in f32 in rank order and rounds once;
every rank gets the same bits.

With TPU_MINIMAX_M3_SP_QRS (and a rank-ordered mesh), `arm` also builds a row
reduce-scatter op for the sequence-parallel steps (`reduce_scatter`): steps of
>= TPU_MINIMAX_M3_SP_QRS_MIN_TOKENS rows run qar_reduce_scatter (int8 ICI
payload), smaller ones XLA's reduce-scatter (psum_scatter) over the same mesh.
"""

import dataclasses
import faulthandler
import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax import lax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas
from vllm.distributed import parallel_state

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.dcp import get_dcp_world_size
from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh, ep_mesh_index, get_ep_group
from vllm_torchtpu.kernels.collectives import pair_reduce_scatter
from vllm_torchtpu.kernels.collectives import qar_all_reduce as qar
from vllm_torchtpu.kernels.collectives import qar_reduce_scatter as qrs
from vllm_torchtpu.kernels.collectives import tp_all_reduce as kernel
from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier_ar
from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh_ar
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# A wrong rank or mesh hangs the self-test's barrier: dump every stack and exit.
SELFTEST_TIMEOUT_S = 300
_SELFTEST_ROWS = (8, 24, 32)


@dataclasses.dataclass(frozen=True)
class _Armed:
    ranks: tuple[int, ...]
    op: Any
    rank: torch.Tensor  # this rank's mesh index, int32 [1, 1]
    # Every rank's mesh index equals its group rank (decided once, from all
    # ranks' indices, so the answer is the same on every rank).
    rank_ordered: bool = False
    # Row reduce-scatter op (TPU_MINIMAX_M3_SP_QRS, TPU_MINIMAX_M3_SP_HIER_RS
    # or TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES), or None.
    rs_op: Any = None
    # When rs_op is qar_reduce_scatter: its layout table and minimum rows
    # (kernels that fold that reduce-scatter in, `qrs_armed_for`).
    qrs_tab: np.ndarray | None = None
    qrs_min_rows: int = 0
    # The chip-pairs-first reduce-scatter (bf16) for the MoE output's last
    # column blocks (TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS), or None.
    pair_rs_op: Any = None
    # Small 32- or 16-bit all-gather op (TPU_TP_PALLAS_SMALL_ALL_GATHER), or None.
    gather_op: Any = None
    # Its group forms over the DCP groups' lanes (`tp_group_exchange`): the
    # stride (the DCP size) and the (gather, all-to-all) ops, or None.
    group_stride: int = 0
    group_ops: tuple | None = None
    # All-to-all over the whole TP group (`tp_all_to_all`), or None.
    a2a_op: Any = None
    # The op's mesh and byte cap, for kernels that run over the same mesh
    # (`armed_for`).
    mesh: Any = None
    max_bytes: int = 0
    # The op's `_make_op` arguments (`reduce_body`).
    op_args: tuple = ()
    # The all-reduce the draft model's forward takes (`draft_scope`): `op`
    # without the int8 payload modes (qar, qdq, RH i8 / i8rs -> bf16), so the
    # draft keeps the precision it ships in. `op` itself when `op` has none.
    draft_op: Any = None


_ARMED: _Armed | None = None
# Set while the draft model's forward runs (`enter_draft_scope`): its
# all-reduces take `_Armed.draft_op`. Read at trace time, so each compiled
# program bakes in one op.
_DRAFT_SCOPE = False
_QAR_TRACED: set[int] = set()
_QRS_TRACED: set[int] = set()
_RH_EXT_TRACED: set[int] = set()


def _qdq(x: jax.Array) -> jax.Array:
    """bf16 [rows, hidden] -> int8 with one absmax scale per (32 rows, lane) ->
    bf16: the payload rounding of kernels/collectives/qar_all_reduce.py."""
    rows = x.shape[0]
    t = qar.padded_rows(rows)
    xf = jnp.pad(x.astype(jnp.float32), ((0, t - rows), (0, 0)))
    return qar.dequantize(*qar.quantize(xf))[:rows].astype(x.dtype)


def _body(n: int, max_bytes: int, axis: str, direct_rows: int = 0,
          qdq_min_rows: int = 0, qar_min_rows: int = 0,
          qar_tab: np.ndarray | None = None, hier_rows: int = 0,
          hier_tab: np.ndarray | None = None, hier_mode: str = "ag",
          hier_min_rows: int = 0, rh_tab: np.ndarray | None = None,
          rh_min_rows: int = 0, rh_mode: str = "f32", rh_parts: int = 2,
          rh_max_rows: int = 0, estimate: bool = False, rh_estimate: bool = False):
    """``estimate``: the flat and RH kernel calls state their duration to XLA
    (`kernel.cost_estimate`; the two-level kernel always does). ``rh_estimate``:
    the RH kernel calls only, in every RH mode
    (TPU_TP_PALLAS_ALL_REDUCE_RH_COST_ESTIMATE). The RH kernel's transport and
    parts per bucket: `rh_transport`."""

    def body(x, rank):
        rows, hidden = x.shape
        rh_min = rh_min_rows if rh_tab is not None else 0
        # Static per bucket: decided at trace time inside the op. Buckets the
        # int8 RH modes take above the byte cap (rh_max_rows) go before qar.
        if (qar_tab is not None and 0 < qar_min_rows <= rows
                and not rh_extended(rows, hidden, n, rh_min, rh_max_rows, rh_mode)):
            if rows not in _QAR_TRACED:
                # JAX trace time (once per bucket), not the torch forward.
                _QAR_TRACED.add(rows)
                logger.warning("tp_all_reduce: qar_all_reduce lowered for [%d, %d], %d row parts",
                               rows, hidden, qar.parts_for_rows(rows))
            return qar.all_reduce_v2(x, rank, qar_tab)
        qdq = 0 < qdq_min_rows <= rows
        if qdq:
            x = _qdq(x)
        hier = hier_takes(rows, hidden, n, max_bytes, direct_rows, hier_tab, hier_rows,
                          hier_min_rows)
        if not hier and rh_applies(rows, hidden, n, rh_min, rh_max_rows, rh_mode):
            if (rows not in _RH_EXT_TRACED
                    and (rows * hidden * 2 > kernel.MAX_VIEW_BYTES
                         or (qar_tab is not None and 0 < qar_min_rows <= rows))
                    and rh_extended(rows, hidden, n, rh_min, rh_max_rows, rh_mode)):
                _RH_EXT_TRACED.add(rows)
                logger.warning("tp_all_reduce: tp_all_reduce_rh %s lowered for [%d, %d]"
                               " (qar or byte-cap range, TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS)",
                               rh_mode, rows, hidden)
            # Its own range (up to the kernel's VMEM cap), independent of the
            # flat kernel's byte cap.
            q_min = _rh_q_group_min_rows()
            xchg, parts = rh_transport(rows, hidden, rh_parts, rh_mode)
            out = rh_ar.all_reduce(x, rank, rh_tab, rh_mode, parts,
                                   estimate or rh_estimate,
                                   q_min, xchg)
        elif 0 < kernel.view_bytes(rows, hidden, n) <= max_bytes:
            if hier:
                out = hier_ar.all_reduce(x, rank, hier_tab, direct_rows, hier_mode)
            else:
                out = kernel.all_reduce(x, rank, n, direct_rows, estimate)
        else:
            out = lax.psum(x, axis)
        return _qdq(out) if qdq else out

    return body


def parse_rh_plan(spec: str) -> tuple[tuple[int, int, bool, int], ...]:
    """TPU_TP_PALLAS_ALL_REDUCE_RH_PLAN: comma-separated LO-HI:TRANSPORT:PARTS
    entries, TRANSPORT rh or xchg (e.g. "96-192:xchg:3,224-512:xchg:2"), in
    `tp_all_reduce_rh.PLANS`' form; "none" is the empty plan."""
    plan = []
    for entry in filter(None, (e.strip() for e in spec.split(","))):
        if entry == "none":
            continue
        try:
            span, transport, parts = entry.split(":")
            lo, hi = (int(v) for v in span.split("-"))
            parts = int(parts)
        except ValueError as e:
            raise ValueError(f"TPU_TP_PALLAS_ALL_REDUCE_RH_PLAN entry {entry!r}: "
                             "want LO-HI:TRANSPORT:PARTS") from e
        if transport not in ("rh", "xchg") or not 0 < lo <= hi or parts < 1:
            raise ValueError(f"TPU_TP_PALLAS_ALL_REDUCE_RH_PLAN entry {entry!r}: "
                             "TRANSPORT rh or xchg, 0 < LO <= HI, PARTS >= 1")
        plan.append((lo, hi, transport == "xchg", parts))
    return tuple(plan)


def rh_plan(hidden: int) -> tuple[tuple[int, int, bool, int], ...]:
    """The RH kernel's bf16 / f32 plan for this hidden size:
    TPU_TP_PALLAS_ALL_REDUCE_RH_PLAN when set, else `tp_all_reduce_rh.PLANS`."""
    spec = envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PLAN
    return parse_rh_plan(spec) if spec else rh_ar.PLANS.get(hidden, ())


def rh_transport(rows: int, hidden: int, parts: int,
                 mode: str = "bf16") -> tuple[bool, int]:
    """(xchg, parts) of the RH kernel's call of [rows, hidden] in ``mode``:
    - bf16 / f32 (and payload-mode rows that fall back to bf16 because
      `q_supported` is false): `rh_plan(hidden)` (or default transport with
      ``parts``).
    - float8_e4m3fn modes (`e4m3` / `e4m3rs`) on `q_supported` rows:
      bidirectional third-level `xchg=True` (0-bit rank-symmetric `sym_deq_add`)
      for `rows >= TPU_TP_PALLAS_ALL_REDUCE_RH_F8_XCHG_MIN_ROWS` (0 disables).
    - int8 modes (`i8` / `i8rs`) on `q_supported` rows: default transport
      (`False, parts`)."""
    q_min = _rh_q_group_min_rows()
    if mode in rh_ar.PAYLOAD_MODES and rh_ar.q_supported(rows, q_min):
        if mode in rh_ar.F8_MODES:
            f8_min = envs.TPU_TP_PALLAS_ALL_REDUCE_RH_F8_XCHG_MIN_ROWS
            return (0 < f8_min <= rows), parts
        return False, parts
    return rh_ar.planned(rows, rh_plan(hidden)) or (False, parts)


def rh_applies(rows: int, hidden: int, n: int, rh_min_rows: int, rh_max_rows: int = 0,
               rh_mode: str = "f32") -> bool:
    """Whether a Pallas all-reduce of [rows, hidden] runs the recursive-halving
    kernel (TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS): at least rh_min_rows > 0
    rows, 8 ranks, 8 lane-aligned column chunks of x's own layout, and at
    most the kernel cap (MAX_VIEW_BYTES) of bf16, or `rh_extended`.
    TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES does not bound it: it keeps capping
    the flat/two-level kernels, so other shapes keep their psum fallback."""
    if not (0 < rh_min_rows <= rows and n == 8 and rh_ar.supported(rows, hidden)):
        return False
    return (rows * hidden * 2 <= kernel.MAX_VIEW_BYTES
            or rh_extended(rows, hidden, n, rh_min_rows, rh_max_rows, rh_mode))


# Scoped VMEM the RH kernel may ask for above the byte cap (a tpu7x
# TensorCore has 64 MiB).
RH_EXT_VMEM_BYTES = 48 << 20
# Mode bf16 takes TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS up to this many rows
# (TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS raises it, `_rh_bf16_cap`).
RH_EXT_BF16_MAX_ROWS = 512


def _rh_bf16_rows() -> int:
    """TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS in whole 8-row tiles (0: off)."""
    return max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS, 0) // 8 * 8


def _rh_bf16_cap() -> int:
    """The most rows mode bf16 takes above the byte cap: RH_EXT_BF16_MAX_ROWS,
    or TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS above it."""
    return max(RH_EXT_BF16_MAX_ROWS, _rh_bf16_rows())


def _rh_max_rows(rh_mode: str) -> int:
    """TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS; in mode bf16 (and the e4m3 wire
    that replaces it, `target_rh_mode`) raised to
    TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS (the int8 modes keep the env
    value)."""
    env_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS, 0)
    if rh_mode == "bf16" or rh_mode in rh_ar.F8_MODES:
        return max(env_rows, _rh_bf16_rows())
    return env_rows


def target_rh_mode() -> str:
    """The target op's RH mode: TPU_TP_PALLAS_ALL_REDUCE_RH_MODE, or the
    e4m3 wire (TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE) in place of mode bf16."""
    mode = envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE
    wire = envs.TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE
    return wire if mode == "bf16" and wire in rh_ar.F8_MODES else mode


def rh_selftest_bound(rh_mode: str) -> float:
    """rel L2 bound of the RH arming self-test (`_qar_selftest`, 8 N(0, 1)
    bf16 partials): bf16 / f32 0.01, the int8 modes 0.03 (qar's), the e4m3
    modes 0.05 (3 mantissa bits: three roundings per element in e4m3, ~3.5%
    on the host model)."""
    if rh_mode in rh_ar.F8_MODES:
        return 0.05
    return 0.03 if rh_mode in rh_ar.Q_MODES else 0.01
# Default minimum row count for 32-row scale groups (multiples of 32 that are
# not multiples of 64); overridable via
# TPU_TP_PALLAS_ALL_REDUCE_RH_Q_GROUP_MIN_ROWS (floored at 32).
RH_Q_GROUP_MIN_ROWS = 128


def _rh_q_group_min_rows() -> int:
    """Effective 32-row scale group minimum:
    TPU_TP_PALLAS_ALL_REDUCE_RH_Q_GROUP_MIN_ROWS (default `RH_Q_GROUP_MIN_ROWS`),
    floored at 32."""
    return max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_Q_GROUP_MIN_ROWS, 32)


def rh_extended(rows: int, hidden: int, n: int, rh_min_rows: int, rh_max_rows: int,
                rh_mode: str) -> bool:
    """Whether [rows, hidden] is within TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS:
    payload modes (rows a multiple of 64, or of 32 from `_rh_q_group_min_rows()`)
    and bf16 (at most `_rh_bf16_cap` rows), VMEM within RH_EXT_VMEM_BYTES;
    it may be above the byte cap. Such buckets take the RH kernel before qar
    (TPU_TP_QAR_MIN_TOKENS). The e4m3 modes run mode bf16 on rows they do
    not tile (`rh_ar.all_reduce`), so those rows take bf16's range."""
    if not (0 < rh_min_rows <= rows and n == 8 and rh_ar.supported(rows, hidden)):
        return False
    q_min = _rh_q_group_min_rows()
    if rh_mode in rh_ar.F8_MODES and not rh_ar.q_supported(rows, q_min):
        rh_mode = "bf16"
    if rh_mode in rh_ar.PAYLOAD_MODES:
        q_ag = rh_mode in ("i8", "e4m3")
        ok = rh_ar.q_supported(rows, q_min)
        xchg, _ = rh_transport(rows, hidden, 1, rh_mode)
        vmem = rh_ar.q_vmem_bytes(rows, hidden, q_ag, xchg=xchg)
        total_ok = (
            rh_ar.q_vmem_total_bytes(rows, hidden, 1, q_ag, xchg=xchg)
            <= rh_ar.Q_VMEM_TOTAL_BYTES
        )
    elif rh_mode == "bf16":
        rh_max_rows = min(rh_max_rows, _rh_bf16_cap())
        ok = True
        xchg, _ = rh_transport(rows, hidden, 1)
        vmem = rh_ar.vmem_bytes(rows, hidden, rh_mode, False, xchg)
        total_ok = True
    else:
        return False
    return (
        ok
        and total_ok
        and rows <= rh_max_rows
        and vmem + (4 << 20) <= RH_EXT_VMEM_BYTES
    )


def _rh_table(mesh, n: int) -> np.ndarray | None:
    """The recursive-halving kernel's layout table when
    TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS is set and the mesh is 4 chips x 2
    cores, else None."""
    if envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS <= 0:
        return None
    if n != 8:
        logger.warning("tp_all_reduce_rh: not armed: %d ranks", n)
        return None
    try:
        return rh_ar.layout_table(_qar_devices(mesh))
    except ValueError as e:
        logger.warning("tp_all_reduce_rh: not armed: %s", e)
        return None


def hier_takes(rows: int, hidden: int, n: int, max_bytes: int, direct_rows: int,
               hier_tab: np.ndarray | None, hier_rows: int, hier_min_rows: int) -> bool:
    """Whether `_body` runs the two-level kernel on [rows, hidden]: armed, rows in
    [hier_min_rows, hier_rows] within the Pallas byte cap. It comes before the RH
    kernel where both ranges hold: at 64 rows of 6144 it took 15.8 us per call
    against the RH kernel's 16.9-17.4 on an 8-TensorCore tpu7x bench."""
    return (hier_tab is not None and rows >= hier_min_rows
            and 0 < kernel.view_bytes(rows, hidden, n) <= max_bytes
            and hier_applies_ar(rows, hidden, n, hier_rows, direct_rows))


def hier_applies_ar(rows: int, hidden: int, n: int, hier_rows: int,
                    direct_rows: int = 0) -> bool:
    """Whether a Pallas all-reduce of [rows, hidden] runs the two-level kernel
    (TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS): at most hier_rows rows, 8 ranks, and
    a kernel layout that splits into 8 lane-aligned chunks."""
    if not (0 < rows <= hier_rows and n == 8):
        return False
    if kernel.direct_ok(rows, hidden, n, direct_rows):
        return hier_ar.supported(rows, hidden)
    _, m, w = kernel.view_shape(rows, hidden, n)
    return hier_ar.supported(m, w)


def _qdq_min_rows() -> int:
    """TPU_TP_AR_QDQ_ROWS > 0 emulates the int8 all-reduce payload (accuracy
    only, no speedup) on all-reduces of >= max(1, TPU_TP_AR_QDQ_MIN_TOKENS)
    rows; 0 = off."""
    if envs.TPU_TP_AR_QDQ_ROWS <= 0:
        return 0
    return max(1, envs.TPU_TP_AR_QDQ_MIN_TOKENS)


@dataclasses.dataclass(frozen=True)
class _ChipCore:
    id: int
    coords: tuple[int, int, int]
    core_on_chip: int


def _qar_devices(mesh) -> list[_ChipCore]:
    """The mesh's devices with chip coordinates and core index, in mesh order.

    The serving mesh holds torch_tpu's compile-only abstract devices, which
    carry only an id; the coordinates come from the PJRT attributes every rank
    reported at init. Without them, the tpu7x id layout is assumed (id = 2 *
    chip + core, chips in x-major order over the 2x2 grid)."""
    ids = [int(d.id) for d in mesh.devices.flat]
    if all(hasattr(d, "coords") and hasattr(d, "core_on_chip") for d in mesh.devices.flat):
        return [
            _ChipCore(int(d.id), tuple(int(c) for c in d.coords[:3]), int(d.core_on_chip))
            for d in mesh.devices.flat
        ]
    by_id: dict[int, _ChipCore] = {}
    try:
        from torch_tpu._internal.distributed import tpu_distributed

        for a in tpu_distributed.global_device_attributes():
            c = tuple(int(x) for x in (a.coords or ())) + (0, 0, 0)
            by_id[int(a.id)] = _ChipCore(int(a.id), c[:3], int(a.core_on_chip or 0))
    except Exception as e:  # noqa: BLE001 - fall back to the id layout below
        logger.warning("qar_all_reduce: no PJRT device attributes (%s)", e)
    if all(i in by_id for i in ids):
        source = "pjrt"
        out = [by_id[i] for i in ids]
    else:
        source = "id-layout"
        out = [_ChipCore(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in ids]
    logger.warning(
        "qar_all_reduce: device layout from %s: %s",
        source,
        [(d.id, d.coords[:2], d.core_on_chip) for d in out],
    )
    return out


def device_layout(mesh) -> list[_ChipCore]:
    """The mesh's devices with chip coordinates and core index, in mesh order
    (`_qar_devices`), for other kernels' layout tables."""
    return _qar_devices(mesh)


def _hier_table(mesh, n: int, hidden: int) -> np.ndarray | None:
    """The two-level kernel's layout table when TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS
    is set and the mesh is 4 chips x 2 cores, else None (flat kernel)."""
    if envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS <= 0:
        return None
    if n != 8:
        logger.warning("tp_all_reduce_hier: not armed: %d ranks", n)
        return None
    try:
        return hier_ar.layout_table(_qar_devices(mesh))
    except ValueError as e:
        logger.warning("tp_all_reduce_hier: not armed: %s", e)
        return None


def _op_body(mesh, max_bytes: int, direct_rows: int = 0,
             qdq_min_rows: int = 0, qar_min_rows: int = 0,
             hier_tab: np.ndarray | None = None,
             rh_tab: np.ndarray | None = None,
             rh_mode: str | None = None, estimate: bool = False):
    """The op's per-device body over (x, rank) (`_make_op`'s arguments).
    `rh_mode` overrides `target_rh_mode` (the draft op). Its
    RH calls state their duration with TPU_TP_PALLAS_ALL_REDUCE_RH_COST_ESTIMATE
    (`_rh_estimate`)."""
    axis = mesh.axis_names[0]
    qar_tab = qar.layout_table(_qar_devices(mesh)) if qar_min_rows else None
    hier_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS, 0) if hier_tab is not None else 0
    return _body(int(mesh.size), max_bytes, axis, direct_rows, qdq_min_rows,
                 qar_min_rows, qar_tab, hier_rows, hier_tab,
                 envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE,
                 envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS, rh_tab,
                 max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, 0),
                 rh_mode or target_rh_mode(),
                 max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS, 1),
                 _rh_max_rows(rh_mode or target_rh_mode()),
                 estimate, _rh_estimate(rh_tab))


def _rh_estimate(rh_tab: np.ndarray | None) -> bool:
    """TPU_TP_PALLAS_ALL_REDUCE_RH_COST_ESTIMATE with the RH kernel armed."""
    return bool(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_COST_ESTIMATE) and rh_tab is not None


def _make_op(mesh, max_bytes: int, direct_rows: int = 0,
             qdq_min_rows: int = 0, qar_min_rows: int = 0,
             hier_tab: np.ndarray | None = None,
             rh_tab: np.ndarray | None = None,
             rh_mode: str | None = None, tag: str = "", estimate: bool = False):
    axis = mesh.axis_names[0]
    rh_mode = rh_mode or target_rh_mode()
    hier_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS, 0) if hier_tab is not None else 0
    specs = (P(axis), P(axis))
    sharded = jax.shard_map(
        _op_body(mesh, max_bytes, direct_rows, qdq_min_rows, qar_min_rows,
                 hier_tab, rh_tab, rh_mode, estimate),
        mesh=mesh,
        in_specs=specs,
        out_specs=P(axis),
        check_vma=False,
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        args = (x, rank)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # PartitionSpecs, as other jax_op call sites pass them (torch_tpu's
    # annotation is narrower).
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        "pallas::tp_all_reduce"
        + ("_qdq" if qdq_min_rows else "")
        + ("_qar" if qar_min_rows else "")
        + (f"_hier_{envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE}" if hier_rows else "")
        + (f"_rh_{rh_mode}" if rh_tab is not None else "")
        + ("_est" if estimate else "")
        + ("_rhest" if _rh_estimate(rh_tab) and not estimate else "")
        + tag,
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(lambda x, rank: torch.empty_like(x))
    return op


def qrs_applies(rows: int, hidden: int, min_rows: int) -> bool:
    """Whether a [rows, hidden] row reduce-scatter runs qar_reduce_scatter."""
    return 0 < min_rows <= rows and rows % 8 == 0 and hidden % 512 == 0


def _rs_body(axis: str, min_rows: int, tab: np.ndarray):
    def body(x, rank):
        rows, hidden = x.shape
        # Static per bucket: decided at trace time inside the op.
        if qrs_applies(rows, hidden, min_rows):
            if rows not in _QRS_TRACED:
                _QRS_TRACED.add(rows)
                logger.warning("tp_reduce_scatter: qar_reduce_scatter lowered for [%d, %d]",
                               rows, hidden)
            return qrs.reduce_scatter(x, rank, tab, parts=envs.TPU_MINIMAX_M3_SP_QRS_PARTS)
        return lax.psum_scatter(x, axis, scatter_dimension=0, tiled=True)

    return body


def hier_applies(rows: int, hidden: int, min_rows: int) -> bool:
    """Whether a [rows, hidden] bf16 row reduce-scatter over 8 ranks runs
    hierrs_tc (row-streaming kernel from 24 MiB, micro-batched below)."""
    from vllm_torchtpu.kernels.collectives.hierrs_tc import dispatch, wrapper

    if not (0 < min_rows <= rows and wrapper.is_supported_by_hierrs_tc(8, rows, hidden)):
        return False
    return not (rows * hidden * 2 >= dispatch.STREAM_MIN_BYTES) or dispatch.supports_stream(
        rows, hidden, 2
    )


def _chip_perm(devices) -> tuple[int, ...] | None:
    """hierrs_tc's chip_perm for a mesh in ``devices`` order (``_ChipCore``):
    ``perm[k]`` is the mesh chip (mesh indices 2m, 2m + 1) on physical chip k,
    chips sorted by ICI coordinates; None when that is the identity. Raises if
    mesh indices 2m, 2m + 1 are not one chip's two cores."""
    chips = sorted({d.coords for d in devices})
    mesh_chips = []
    for m in range(len(devices) // 2):
        a, b = devices[2 * m], devices[2 * m + 1]
        if a.coords != b.coords or a.core_on_chip == b.core_on_chip:
            raise ValueError(f"mesh indices {2 * m}, {2 * m + 1} are not one chip: {devices}")
        mesh_chips.append(chips.index(a.coords))
    perm = tuple(mesh_chips.index(k) for k in range(len(mesh_chips)))
    return None if perm == tuple(range(len(perm))) else perm


def _hier_rs_body(axis: str, min_rows: int, chip_perm):
    from vllm_torchtpu.kernels.collectives.hierrs_tc import dispatch

    local = dispatch.make_reduce_scatter_fn(
        None, tuple(range(8)), axis_name=axis, chip_perm=chip_perm
    ).local

    def body(x, rank):
        del rank
        rows, hidden = x.shape
        if hier_applies(rows, hidden, min_rows):
            if rows not in _QRS_TRACED:
                _QRS_TRACED.add(rows)
                logger.warning("tp_reduce_scatter: hierrs_tc lowered for [%d, %d]", rows, hidden)
            return local(x)
        return lax.psum_scatter(x, axis, scatter_dimension=0, tiled=True)

    return body


def _pair_rs_body(
    n: int, min_bytes: int, axis: str, table, wire: str, estimate: bool = False
):
    """TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES: the chip-pairs-first kernel (its
    `wire`) from min_bytes of x where it takes the shape, else psum_scatter."""

    def body(x, rank):
        rows, hidden = x.shape
        # Static per bucket: decided at trace time inside the op.
        chunk = pair_reduce_scatter.chunk_rows(rows, hidden, n, wire)
        if chunk is not None and x.size * x.dtype.itemsize >= min_bytes:
            if rows not in _QRS_TRACED:
                _QRS_TRACED.add(rows)
                logger.warning("tp_reduce_scatter: pair_reduce_scatter (%s) lowered for"
                               " [%d, %d]", wire, rows, hidden)
            return pair_reduce_scatter.reduce_scatter(
                x, rank, table, chunk, wire, estimate=estimate
            )
        return lax.psum_scatter(x, axis, scatter_dimension=0, tiled=True)

    return body


def _make_rs_op(
    mesh,
    min_rows: int,
    hier: bool = False,
    pair_wire: str | None = None,
    tag: str = "",
    estimate: bool = False,
):
    """The row reduce-scatter op: qar_reduce_scatter, hierrs_tc (`hier`), or
    with `pair_wire` the chip-pairs-first kernel from `min_rows` bytes
    (`estimate`: with its cost estimate). `tag` keeps the op's name apart from
    another op of the same kernel."""
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    if pair_wire is not None:
        table = pair_reduce_scatter.topology_table(d.id for d in mesh.devices.flat)
        body = _pair_rs_body(n, min_rows, axis, table, pair_wire, estimate)
        name = f"pallas::tp_pair_reduce_scatter_{pair_wire}{tag}"
    elif hier:
        body = _hier_rs_body(axis, min_rows, _chip_perm(_qar_devices(mesh)))
        name = "pallas::tp_hier_reduce_scatter"
    else:
        body = _rs_body(axis, min_rows, qrs.layout_table(_qar_devices(mesh)))
        name = "pallas::tp_qar_reduce_scatter"
    specs = (P(axis), P(axis))
    sharded = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=specs,
        out_specs=P(axis),
        check_vma=False,
    )

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        args = (x, rank)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(lambda x, rank: x.new_empty((x.shape[0] // n, x.shape[1])))
    return op


def _pair_rs_selftest(op, rank, mesh_index: int, n: int, rows: int, hidden: int,
                      device, tol: float) -> bool:
    """Whether the pair reduce-scatter op gives this rank the sum of its rows
    block within tol (the sums are integers: a misplaced chunk is off by more)."""
    x = _selftest_inputs(n, rows, hidden)
    block = rows // n
    want = x.sum(0)[mesh_index * block : (mesh_index + 1) * block]
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        mine = torch.from_numpy(x[mesh_index]).to(torch.bfloat16).to(device)
        got = op(mine, rank).to(torch.float32).cpu().numpy()
    finally:
        faulthandler.cancel_dump_traceback_later()
    return bool(np.max(np.abs(got - want)) <= tol)


def _qrs_selftest(op, rank, n: int, hidden: int, device, rows: int) -> dict:
    """One row reduce-scatter of known partials: rel L2 of this rank's chunk
    against the exact sum of its rows (a chunk in the wrong place shows)."""
    gen = torch.Generator().manual_seed(4321)
    parts = torch.randn((n, rows, hidden), generator=gen).to(torch.bfloat16)
    me = int(rank.reshape(-1)[0].item())
    out = op(parts[me].to(device), rank).float().cpu()
    c = rows // n
    exact = parts.double().sum(0)[me * c : (me + 1) * c]
    rel = float((out.double() - exact).norm() / exact.norm())
    return dict(rank=me, rel=rel)


def _hier_selftest(op, rank, n: int, hidden: int, device, rows: int) -> dict:
    """Integer partials (exact in bf16 in any order: chunk placement must be
    bitwise) and random partials (rel L2 of this rank's chunk)."""
    me = int(rank.reshape(-1)[0].item())
    c = rows // n
    ints = _selftest_inputs(n, rows, hidden)
    got = op(torch.from_numpy(ints[me]).to(torch.bfloat16).to(device), rank)
    exact_ok = bool(np.array_equal(got.float().cpu().numpy(), ints.sum(0)[me * c : (me + 1) * c]))
    out = _qrs_selftest(op, rank, n, hidden, device, rows)
    return dict(rank=me, rel=out["rel"], exact=exact_ok)


def _make_gather_op(mesh):
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    specs = (P(axis), P(axis))
    sharded = jax.shard_map(
        lambda x, rank: kernel.all_gather_small(x, rank, n),
        mesh=mesh,
        in_specs=specs,
        out_specs=P(axis),
        check_vma=False,
    )

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        args = (x, rank)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        "pallas::tp_all_gather_small",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    op.register_fake(lambda x, rank: x.new_empty((n * x.shape[0], *x.shape[1:])))
    return op


def _make_group_op(mesh, stride: int, gather: bool):
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    g = n // stride
    specs = (P(axis), P(axis))
    sharded = jax.shard_map(
        lambda x, rank: kernel.group_exchange(x, rank, n, stride, gather),
        mesh=mesh,
        in_specs=specs,
        out_specs=P(axis),
        check_vma=False,
    )

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        args = (x, rank)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    name = "gather" if gather else "all_to_all"
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::tp_group_{name}_s{stride}",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )
    if gather:
        op.register_fake(lambda x, rank: x.new_empty((g * x.shape[0], *x.shape[1:])))
    else:
        op.register_fake(lambda x, rank: x.new_empty(x.shape))
    return op


def _group_selftest(ops, rank: torch.Tensor, mesh_index: int, n: int, stride: int,
                    device) -> bool:
    """Whether the group ops move every member's distinct blocks to the right
    rank and slot."""
    g, rows = n // stride, 64
    a, b = divmod(mesh_index, stride)
    vals = np.arange(n * g * rows, dtype=np.float32).reshape(n, g, rows, 1)
    vals16 = _bf16_selftest_values((n, g, rows, 2))
    members = [b + j * stride for j in range(g)]
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        gathered = ops[0](torch.from_numpy(vals[mesh_index, 0]).to(device), rank)
        exchanged = ops[1](torch.from_numpy(vals[mesh_index]).to(device), rank)
        gathered, exchanged = gathered.cpu().numpy(), exchanged.cpu().numpy()
        gathered16 = ops[0](vals16[mesh_index, 0].to(device), rank).float().cpu()
        exchanged16 = ops[1](vals16[mesh_index].to(device), rank).float().cpu()
    finally:
        faulthandler.cancel_dump_traceback_later()
    want_gather = np.concatenate([vals[m, 0] for m in members])
    want_exchange = np.stack([vals[m, a] for m in members]).reshape(exchanged.shape)
    want_gather16 = torch.cat([vals16[m, 0] for m in members]).float()
    want_exchange16 = torch.stack([vals16[m, a] for m in members]).float()
    return bool(
        np.array_equal(gathered, want_gather)
        and np.array_equal(exchanged, want_exchange)
        and torch.equal(gathered16, want_gather16)
        and torch.equal(exchanged16, want_exchange16.reshape(exchanged16.shape))
    )


def _refusal() -> str | None:
    tp = parallel_state.get_tp_group()
    ep = get_ep_group()
    if ep is None:
        return "no EP group"
    tp_ranks = tuple(int(r) for r in tp.ranks)
    if tp_ranks != tuple(int(r) for r in ep.ranks):
        return f"TP ranks {tp_ranks} != EP ranks {tuple(ep.ranks)}"
    world = torch.distributed.get_world_size()
    if len(tp_ranks) != world:
        return f"the TP group has {len(tp_ranks)} of {world} ranks"
    return None


def _selftest_inputs(n: int, rows: int, hidden: int) -> np.ndarray:
    """[n, rows, hidden] partials whose sums are small integers, exact in bf16,
    and differ between lane blocks and rows, so a chunk in the wrong place shows."""
    d = np.arange(n)[:, None, None]
    r = np.arange(rows)[None, :, None]
    c = np.arange(hidden)[None, None, :] // 128
    return (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(np.float32)


def _selftest(
    op, rank: torch.Tensor, mesh_index: int, n: int, hidden: int, device
) -> list:
    failures = []
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for rows in _SELFTEST_ROWS:
            x = _selftest_inputs(n, rows, hidden)
            mine = torch.from_numpy(x[mesh_index]).to(torch.bfloat16).to(device)
            got = op(mine, rank).to(torch.float32).cpu().numpy()
            if not np.array_equal(got, x.sum(0)):
                failures.append(rows)
    finally:
        faulthandler.cancel_dump_traceback_later()
    return failures


def _rh_selftest_rows(
    rh_first: int,
    rh_min: int,
    rh_mode: str,
    hidden: int,
    n: int,
    max_bytes: int,
    direct_rows: int,
    hier_tab: np.ndarray | None,
    hier_rows: int,
    hier_min_rows: int,
) -> tuple[int, int | None, int | None]:
    """Select `(base_rows, q32_rows, xchg_rows)` for the RH arming self-test.

    `rh_first` is the first row count `_body` gives to the RH kernel (past
    `hier_takes`).
    - `base_rows`: `rh_first` rounded up to a 64-row payload multiple when
      quantized (falling back to `rh_first` if that exceeds `rh_applies`).
    - `q32_rows`: smallest 32-row-group row count (odd multiple of 32)
      `>= max(_rh_q_group_min_rows(), rh_first)` admitted by `rh_applies` and
      not taken by `hier_takes`, or `None`.
    - `xchg_rows`: for `F8_MODES` with `0 < RH_F8_XCHG_MIN_ROWS`, if neither
      `base_rows`, `q32_rows`, nor the extended cap (`ext`) already exercises
      `xchg=True`, the smallest `q_supported` row count that does, else `None`.
    """
    quantized = rh_mode in rh_ar.PAYLOAD_MODES
    rh_max = _rh_max_rows(rh_mode)
    base_rows = rh_first
    if quantized:
        step = 8 * rh_ar.QSCALE_ROWS
        cand = -(-rh_first // step) * step
        while hier_takes(
            cand, hidden, n, max_bytes, direct_rows, hier_tab,
            hier_rows, hier_min_rows,
        ):
            cand += step
        if rh_applies(cand, hidden, n, rh_min, rh_max, rh_mode):
            base_rows = cand
    q_min = _rh_q_group_min_rows()
    q32_rows: int | None = None
    if quantized:
        q32 = (max(q_min, rh_first) + 31) // 64 * 64 + 32
        while hier_takes(
            q32, hidden, n, max_bytes, direct_rows, hier_tab,
            hier_rows, hier_min_rows,
        ):
            q32 += 64
        if rh_applies(q32, hidden, n, rh_min, rh_max, rh_mode):
            q32_rows = q32
    xchg_rows: int | None = None
    if rh_mode in rh_ar.F8_MODES:
        f8_min = envs.TPU_TP_PALLAS_ALL_REDUCE_RH_F8_XCHG_MIN_ROWS
        if f8_min > 0:
            covered = [r for r in (base_rows, q32_rows) if r is not None]
            ext = rh_max // 64 * 64
            if (
                ext > 0
                and rh_extended(ext, hidden, n, rh_min, ext, rh_mode)
                and not hier_takes(
                    ext, hidden, n, max_bytes, direct_rows, hier_tab,
                    hier_rows, hier_min_rows,
                )
            ):
                covered.append(ext)
            if not any(
                rh_ar.q_supported(r, q_min)
                and rh_transport(r, hidden, 1, rh_mode)[0]
                for r in covered
            ):
                start = -(-max(f8_min, rh_first) // 32) * 32
                cap = max(rh_max, kernel.MAX_VIEW_BYTES // max(hidden * 2, 1))
                for cand in range(start, cap + 1, 32):
                    if (
                        rh_ar.q_supported(cand, q_min)
                        and not hier_takes(
                            cand, hidden, n, max_bytes, direct_rows, hier_tab,
                            hier_rows, hier_min_rows,
                        )
                        and rh_applies(cand, hidden, n, rh_min, rh_max, rh_mode)
                        and rh_transport(cand, hidden, 1, rh_mode)[0]
                    ):
                        xchg_rows = cand
                        break
    return base_rows, q32_rows, xchg_rows


def _qar_selftest(op, rank, n: int, hidden: int, device, rows: int) -> dict:
    """One qar all-reduce of known partials: rel L2 against the exact sum and a
    digest of the bits (the caller requires every rank's digest to agree)."""
    # Host-side math in numpy: ATen's CPU thread pool is invalid in some
    # worker processes (forward_run twins: "Invalid thread pool").
    rng = np.random.default_rng(1234)
    u = rng.standard_normal((n, rows, hidden), dtype=np.float32).view(np.uint32)
    bits = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # bf16, RNE
    parts = (bits.astype(np.uint32) << 16).view(np.float32)
    me = int(rank.reshape(-1)[0].item())
    mine = torch.from_numpy(bits[me].view(np.int16)).view(torch.bfloat16)
    out = op(mine.to(device), rank).cpu().view(torch.int16).numpy().view(np.uint16)
    out = (out.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    exact = parts.astype(np.float64).sum(0)
    rel = float(np.linalg.norm(out - exact) / np.linalg.norm(exact))
    digest = float((out.reshape(-1) * np.arange(1, out.size + 1, dtype=np.float64)).sum())
    return dict(rank=me, rel=rel, digest=digest)


def _bf16_selftest_values(shape) -> torch.Tensor:
    """Distinct-enough normal bf16 values (exact in f32) for the 16-bit cases."""
    bits = np.random.default_rng(0).integers(0x3C00, 0x4800, size=shape, dtype=np.int16)
    return torch.from_numpy(bits).view(torch.bfloat16)


def _gather_selftest(op, rank: torch.Tensor, mesh_index: int, n: int, device) -> bool:
    """Whether the gather op returns every rank's distinct rows in rank order,
    for 32-bit and 16-bit tensors."""
    rows = 512
    want = np.arange(n * rows, dtype=np.float32).reshape(n * rows, 1)
    want16 = _bf16_selftest_values((n * rows, 2))
    mine = slice(mesh_index * rows, (mesh_index + 1) * rows)
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        got = op(torch.from_numpy(want[mine]).to(device), rank).cpu().numpy()
        got16 = op(want16[mine].to(device), rank).float().cpu()
    finally:
        faulthandler.cancel_dump_traceback_later()
    return bool(np.array_equal(got, want)) and torch.equal(got16, want16.float())


def _gather(obj) -> list:
    tp = parallel_state.get_tp_group()
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, obj, group=tp.cpu_group)
    return seen


# libtpu flags that decide which all-reduces the kernel competes with: below
# the SparseCore offload minimum, XLA's all-reduce runs on the TensorCore.
_COLLECTIVE_FLAGS = (
    "xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes",
    "xla_tpu_enable_sparse_core_collective_offload_reduce_scatter",
    "xla_tpu_enable_sparse_core_hierarchical_all_reduce",
)


def collective_flags(libtpu_args: str) -> dict[str, str]:
    """The last value of each of _COLLECTIVE_FLAGS in LIBTPU_INIT_ARGS (the
    one libtpu uses), "default" when absent."""
    found = dict.fromkeys(_COLLECTIVE_FLAGS, "default")
    for arg in libtpu_args.split():
        name, _, value = arg.lstrip("-").partition("=")
        if name in found:
            found[name] = value
    return found


def arm(hidden: int, device: torch.device) -> bool:
    """Route the TP group's small bf16 all-reduces through the kernel; returns
    whether it armed. Collective over the TP group."""
    global _ARMED
    max_bytes = min(envs.TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES, kernel.MAX_VIEW_BYTES)
    tp = parallel_state.get_tp_group()
    moe_pair_rs = envs.TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS > 0
    if max_bytes <= 0 or tp.world_size == 1:
        return False
    refusal = _refusal()
    mesh = None if refusal else build_ep_mesh()  # collective
    mesh_index = -1 if mesh is None else ep_mesh_index()
    seen = _gather(dict(refusal=refusal, mesh_index=mesh_index))
    if any(s["refusal"] for s in seen):
        if moe_pair_rs:
            raise RuntimeError(
                "TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS: the Pallas TP collectives refuse"
                f" this group: {[s['refusal'] for s in seen]}"
            )
        logger.warning("tp_all_reduce: not armed: %s", [s["refusal"] for s in seen])
        return False
    if sorted(s["mesh_index"] for s in seen) != list(range(tp.world_size)):
        raise RuntimeError(f"tp_all_reduce: mesh indices are not 0..n-1: {seen}")
    # Decided from every rank's index, so the answer is the same on every rank.
    rank_ordered = all(s["mesh_index"] == i for i, s in enumerate(seen))
    n = int(mesh.size)
    direct_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS, 0)
    hier_tab = _hier_table(mesh, n, hidden)
    rh_tab = _rh_table(mesh, n)
    op_args = (mesh, max_bytes, direct_rows, 0, 0, hier_tab, rh_tab)
    op = _make_op(*op_args, estimate=envs.TPU_TP_PALLAS_ALL_REDUCE_COST_ESTIMATE)
    rank = torch.tensor([[mesh_index]], dtype=torch.int32, device=device)
    failures = _gather(_selftest(op, rank, mesh_index, n, hidden, device))
    if any(failures):
        raise RuntimeError(
            f"tp_all_reduce: self-test failed (rows per rank): {failures}"
        )
    if envs.TPU_TP_PALLAS_ALL_REDUCE_COST_ESTIMATE:
        logger.info("tp_all_reduce: flat / RH calls state their duration"
                    " (TPU_TP_PALLAS_ALL_REDUCE_COST_ESTIMATE)")
    if hier_tab is not None:
        hier_test_rows = max(min(32, envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS) // 8 * 8, 8,
                             -(-envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS // 8) * 8)
        seen = _gather(_qar_selftest(op, rank, n, hidden, device, hier_test_rows))
        if len({r["digest"] for r in seen}) != 1 or max(r["rel"] for r in seen) >= 0.01:
            raise RuntimeError(f"tp_all_reduce_hier: self-test failed: {seen}")
        logger.info(
            "tp_all_reduce: two-level kernel (mode %s) on Pallas all-reduces of <= %d"
            " rows (TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS); self-test passed: rel %s",
            envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE, envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS,
            [round(r["rel"], 5) for r in seen],
        )
    if rh_tab is not None:
        rh_mode = target_rh_mode()
        rh_rows = max(-(-envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS // 8) * 8, 8)
        hier_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS, 0) if hier_tab is not None else 0
        # Test the RH kernel on the first rows `_body` gives it, past the
        # two-level kernel's range where the two overlap.
        rh_min = rh_rows
        while hier_takes(rh_rows, hidden, n, max_bytes, direct_rows, hier_tab, hier_rows,
                         envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS):
            rh_rows += 8
        if not rh_applies(rh_rows, hidden, n, rh_min):
            logger.warning(
                "tp_all_reduce_rh: TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS=%d unused: [%d, %d]"
                " is above the kernel cap %d or not 8 lane-aligned chunks",
                envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, rh_rows, hidden,
                kernel.MAX_VIEW_BYTES)
        else:
            # The payload modes are not exact on integers (`rh_selftest_bound`).
            quantized = rh_mode in rh_ar.PAYLOAD_MODES
            # A malformed TPU_TP_PALLAS_ALL_REDUCE_RH_PLAN raises here.
            plan = rh_plan(hidden)
            # The first planned bucket too: the plan's transport and parts.
            exact_rows = [rh_rows] + [
                lo for lo, *_ in plan[:1] if lo != rh_rows
                and rh_applies(lo, hidden, n, rh_min)
                and not hier_takes(lo, hidden, n, max_bytes, direct_rows, hier_tab,
                                   hier_rows, envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS)]
            for rows in exact_rows if not quantized else ():
                ints = _selftest_inputs(n, rows, hidden)
                mine = torch.from_numpy(ints[mesh_index]).to(torch.bfloat16)
                got = op(mine.to(device), rank).to(torch.float32).cpu().numpy()
                seen = _gather(dict(rank=mesh_index, rows=rows,
                                    exact=bool(np.array_equal(got, ints.sum(0)))))
                if not all(r["exact"] for r in seen):
                    raise RuntimeError(
                        f"tp_all_reduce_rh: self-test failed (exact): {seen}")
            rh_first = rh_rows
            rh_rows, q32, xchg_rows = _rh_selftest_rows(
                rh_first, rh_min, rh_mode, hidden, n, max_bytes, direct_rows,
                hier_tab, hier_rows, envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS,
            )
            seen = _gather(_qar_selftest(op, rank, n, hidden, device, rh_rows))
            bound = rh_selftest_bound(rh_mode)
            if len({r["digest"] for r in seen}) != 1 or max(r["rel"] for r in seen) >= bound:
                raise RuntimeError(f"tp_all_reduce_rh: self-test failed: {seen}")
            # The smallest 32-row-group row count the payload gate admits (e.g.
            # 96 with RH_Q_GROUP_MIN_ROWS=96, or 160 with default 128): its own
            # scale layout (rh_ar.qscale_rows).
            q_min = _rh_q_group_min_rows()
            if q32 is not None:
                q32_seen = _gather(_qar_selftest(op, rank, n, hidden, device, q32))
                if (len({r["digest"] for r in q32_seen}) != 1
                        or max(r["rel"] for r in q32_seen) >= bound):
                    raise RuntimeError(
                        f"tp_all_reduce_rh: 32-row-group self-test failed: {q32_seen}")
            if xchg_rows is not None:
                xchg_seen = _gather(
                    _qar_selftest(op, rank, n, hidden, device, xchg_rows)
                )
                if (len({r["digest"] for r in xchg_seen}) != 1
                        or max(r["rel"] for r in xchg_seen) >= bound):
                    raise RuntimeError(
                        f"tp_all_reduce_rh: f8 xchg self-test failed: {xchg_seen}")
            logger.info(
                "tp_all_reduce: recursive-halving kernel (mode %s, %d parts, plan %s)"
                " on Pallas all-reduces of >= %d rows"
                " (TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, up to %d B); self-test at %d"
                " rows passed: rel %s",
                rh_mode,
                envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS, plan,
                envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, kernel.MAX_VIEW_BYTES,
                rh_rows, [round(r["rel"], 5) for r in seen],
            )
            ext = _rh_max_rows(rh_mode)
            if rh_mode == "bf16":
                ext = min(ext, _rh_bf16_cap()) // 8 * 8
            else:
                ext = ext // 64 * 64
            hier_min = envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS
            ext_ok = (
                ext > 0
                and rh_extended(ext, hidden, n, rh_min, ext, rh_mode)
                and not hier_takes(
                    ext, hidden, n, max_bytes, direct_rows, hier_tab,
                    hier_rows, hier_min,
                )
            )
            if ext > 0 and not ext_ok:
                logger.warning(
                    "tp_all_reduce_rh: TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS=%d unused (needs"
                    " mode i8/i8rs/e4m3 on multiples of 64 (of 32 from %d) or bf16 up to %d"
                    " rows, VMEM <= %d B)",
                    envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS, q_min,
                    _rh_bf16_cap(), RH_EXT_VMEM_BYTES)
            elif ext_ok:
                seen = _gather(_qar_selftest(op, rank, n, hidden, device, ext))
                ext_bound = rh_selftest_bound(rh_mode)
                if (len({r["digest"] for r in seen}) != 1
                        or max(r["rel"] for r in seen) >= ext_bound):
                    raise RuntimeError(f"tp_all_reduce_rh: extended self-test failed: {seen}")
                logger.warning(
                    "tp_all_reduce_rh: mode %s on buckets up to %d rows (TPU_TP_PALLAS_ALL_REDUCE_"
                    "RH_MAX_ROWS, above the byte cap too), ahead of qar; self-test"
                    " at %d rows passed: rel %s", rh_mode, ext,
                    ext, [round(r["rel"], 5) for r in seen])
                # The top 32-row-group bucket the dispatcher admits (e.g. 480).
                top_q32 = (_rh_max_rows(rh_mode) - 32) // 64 * 64 + 32
                if (
                    quantized
                    and top_q32 >= q_min
                    and rh_extended(
                        top_q32, hidden, n, rh_min, _rh_max_rows(rh_mode),
                        rh_mode,
                    )
                    and not hier_takes(
                        top_q32, hidden, n, max_bytes, direct_rows, hier_tab,
                        hier_rows, hier_min,
                    )
                ):
                    top_seen = _gather(
                        _qar_selftest(op, rank, n, hidden, device, top_q32)
                    )
                    if (len({r["digest"] for r in top_seen}) != 1
                            or max(r["rel"] for r in top_seen) >= ext_bound):
                        raise RuntimeError(
                            f"tp_all_reduce_rh: 32-row-group self-test failed: {top_seen}")
    qar_min_rows = envs.TPU_TP_QAR_MIN_TOKENS
    if qar_min_rows > 0:
        op_args = (mesh, max_bytes, direct_rows, _qdq_min_rows(), qar_min_rows,
                   hier_tab, rh_tab)
        op = _make_op(*op_args, estimate=envs.TPU_TP_PALLAS_ALL_REDUCE_COST_ESTIMATE)
        seen = _gather(_qar_selftest(op, rank, n, hidden, device, qar_min_rows))
        if len({r["digest"] for r in seen}) != 1 or max(r["rel"] for r in seen) >= 0.03:
            raise RuntimeError(f"qar_all_reduce: self-test failed: {seen}")
        logger.info(
            "tp_all_reduce: qar_all_reduce (int8 ICI payload) on all-reduces of >= %d"
            " rows (TPU_TP_QAR_MIN_TOKENS); self-test passed",
            qar_min_rows,
        )
    qdq_min_rows = _qdq_min_rows()
    if qdq_min_rows and qar_min_rows <= 0:
        # The self-test checks exact sums; the emulation rounds, so it runs on
        # the plain op above and serving gets the rounding one.
        op_args = (mesh, max_bytes, direct_rows, qdq_min_rows, 0, hier_tab, rh_tab)
        op = _make_op(*op_args, estimate=envs.TPU_TP_PALLAS_ALL_REDUCE_COST_ESTIMATE)
        logger.info(
            "tp_all_reduce: int8 payload emulation ON (TPU_TP_AR_QDQ_ROWS=%d) on"
            " all-reduces of >= %d rows",
            envs.TPU_TP_AR_QDQ_ROWS,
            qdq_min_rows,
        )
    rs_op = None
    qrs_tab, qrs_min_rows = None, 0
    if envs.TPU_MINIMAX_M3_SP_QRS:
        rs_min = envs.TPU_MINIMAX_M3_SP_QRS_MIN_TOKENS
        test_rows = max(-(-rs_min // 8) * 8, 8 * qrs.TILE)
        if not rank_ordered:
            logger.warning("tp_reduce_scatter: qar_reduce_scatter not armed: mesh index"
                           " != TP rank on some rank")
        elif n != 8 or not qrs_applies(test_rows, hidden, rs_min):
            logger.warning("tp_reduce_scatter: qar_reduce_scatter not armed: %d ranks,"
                           " hidden %d, min rows %d", n, hidden, rs_min)
        else:
            rs_op = _make_rs_op(mesh, rs_min)
            seen = _gather(_qrs_selftest(rs_op, rank, n, hidden, device, test_rows))
            if max(r["rel"] for r in seen) >= 0.03:
                raise RuntimeError(f"qar_reduce_scatter: self-test failed: {seen}")
            qrs_tab, qrs_min_rows = qrs.layout_table(_qar_devices(mesh)), rs_min
            logger.info(
                "tp_reduce_scatter: qar_reduce_scatter (int8 ICI payload) on SP row"
                " reduce-scatters of >= %d rows (TPU_MINIMAX_M3_SP_QRS_MIN_TOKENS);"
                " self-test passed: %s", rs_min, [round(r["rel"], 4) for r in seen],
            )
    if envs.TPU_MINIMAX_M3_SP_HIER_RS:
        rs_min = envs.TPU_MINIMAX_M3_SP_HIER_RS_MIN_TOKENS
        test_rows = max(-(-rs_min // 1024) * 1024, 1024)
        if rs_op is not None:
            raise ValueError("TPU_MINIMAX_M3_SP_HIER_RS and TPU_MINIMAX_M3_SP_QRS are exclusive")
        if not rank_ordered:
            logger.warning("tp_reduce_scatter: hierrs_tc not armed: mesh index != TP rank"
                           " on some rank")
        elif n != 8 or not hier_applies(test_rows, hidden, rs_min):
            logger.warning("tp_reduce_scatter: hierrs_tc not armed: %d ranks, hidden %d,"
                           " min rows %d", n, hidden, rs_min)
        else:
            rs_op = _make_rs_op(mesh, rs_min, hier=True)
            seen = _gather(_hier_selftest(rs_op, rank, n, hidden, device, test_rows))
            if not all(r["exact"] for r in seen) or max(r["rel"] for r in seen) >= 0.01:
                raise RuntimeError(f"hierrs_tc reduce-scatter: self-test failed: {seen}")
            logger.info(
                "tp_reduce_scatter: hierrs_tc (hierarchical TensorCore, bf16) on SP row"
                " reduce-scatters of >= %d rows (TPU_MINIMAX_M3_SP_HIER_RS_MIN_TOKENS);"
                " self-test passed: %s", rs_min, [round(r["rel"], 5) for r in seen],
            )
    rs_min_bytes = envs.TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES
    if rs_min_bytes > 0:
        if rs_op is not None:
            raise ValueError("TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES is exclusive with"
                             " TPU_MINIMAX_M3_SP_QRS and TPU_MINIMAX_M3_SP_HIER_RS")
        # The kernel gives mesh index i rows block i; the group's
        # reduce-scatter gives it to group rank i.
        if not rank_ordered:
            raise RuntimeError("TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES needs a rank-ordered"
                               " mesh (mesh index == TP rank)")
        wire = envs.TPU_TP_PAIR_REDUCE_SCATTER_WIRE
        # Raises on a mesh that is not a tpu7x 2x2x1 (the flag asks for it).
        rs_op = _make_rs_op(mesh, rs_min_bytes, pair_wire=wire)
        # The smallest kernel shape at the byte floor (whole chunks).
        unit = n * pair_reduce_scatter.CHUNK_ROWS
        test_rows = unit * max(1, -(-rs_min_bytes // (unit * hidden * 2)))
        # int8: each hop's sums (|s| <= 20) are off by up to 20 / 254, and the
        # bf16 partial and output sums (|s| <= 40) by up to 1/8.
        tol = 0.0 if wire == "bf16" else 0.75
        ok = _pair_rs_selftest(rs_op, rank, mesh_index, n, test_rows, hidden, device, tol)
        if not all(_gather(ok)):
            raise RuntimeError(f"tp_reduce_scatter: pair self-test failed at {test_rows} rows")
        logger.info(
            "tp_reduce_scatter: pair_reduce_scatter (wire %s) on TP reduce-scatters of"
            " >= %d B (TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES); self-test at %d rows passed",
            wire, rs_min_bytes, test_rows,
        )
    pair_rs_op = None
    if moe_pair_rs:
        pair_rs_op = _arm_moe_pair_rs(
            mesh, rank, mesh_index, n, hidden, device, rank_ordered
        )
    gather_op = a2a_op = None
    group_stride, group_ops = 0, None
    if envs.TPU_TP_PALLAS_SMALL_ALL_GATHER:
        if not rank_ordered:
            # Blocks land at their mesh index; callers pair them with
            # group-rank-ordered gathers.
            logger.warning("tp_all_gather_small: not armed: mesh index != TP rank"
                           " on some rank")
        else:
            gather_op = _make_gather_op(mesh)
            if not all(_gather(_gather_selftest(gather_op, rank, mesh_index, n, device))):
                raise RuntimeError("tp_all_gather_small: self-test failed")
            logger.info("tp_all_gather_small: armed (TPU_TP_PALLAS_SMALL_ALL_GATHER);"
                        " self-test passed")
            stride = get_dcp_world_size()
            if 1 < stride < n and n % stride == 0:
                group_ops = (
                    _make_group_op(mesh, stride, True),
                    _make_group_op(mesh, stride, False),
                )
                ok = _group_selftest(group_ops, rank, mesh_index, n, stride, device)
                if not all(_gather(ok)):
                    raise RuntimeError("tp_group_exchange: self-test failed")
                group_stride = stride
                logger.info("tp_group_exchange: armed over groups of stride %d;"
                            " self-test passed", stride)
            # The whole TP group as one group (stride 1): its all-to-all.
            ops = (_make_group_op(mesh, 1, True), _make_group_op(mesh, 1, False))
            if not all(_gather(_group_selftest(ops, rank, mesh_index, n, 1, device))):
                raise RuntimeError("tp_all_to_all: self-test failed")
            a2a_op = ops[1]
            logger.info("tp_all_to_all: armed (TPU_TP_PALLAS_SMALL_ALL_GATHER);"
                        " self-test passed")
    draft_op = _make_draft_op(op, op_args, rank, mesh_index, n, hidden, device)
    _ARMED = _Armed(
        ranks=tuple(int(r) for r in tp.ranks),
        op=op,
        rank=rank,
        rank_ordered=rank_ordered,
        rs_op=rs_op,
        qrs_tab=qrs_tab,
        qrs_min_rows=qrs_min_rows,
        pair_rs_op=pair_rs_op,
        gather_op=gather_op,
        group_stride=group_stride,
        group_ops=group_ops,
        a2a_op=a2a_op,
        mesh=mesh,
        max_bytes=max_bytes,
        op_args=op_args,
        draft_op=draft_op,
    )
    logger.info(
        "tp_all_reduce: armed over %d ranks (mesh index %d), Pallas up to %d B views"
        " (TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES=%d, kernel cap %d); libtpu %s",
        n,
        mesh_index,
        max_bytes,
        envs.TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES,
        kernel.MAX_VIEW_BYTES,
        collective_flags(os.environ.get("LIBTPU_INIT_ARGS", "")),
    )
    if direct_rows:
        logger.info(
            "tp_all_reduce: TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS=%d: rows that are a"
            " multiple of it all-reduce on their own [rows, %d] layout (no view copy)",
            direct_rows,
            hidden,
        )
    return True


def _arm_moe_pair_rs(
    mesh, rank, mesh_index: int, n: int, hidden: int, device, rank_ordered: bool
):
    """TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS: the bf16 chip-pairs-first reduce-scatter
    op for the MoE output's column blocks (hidden / TPU_MOE_COMBINE_COL_BLOCKS
    columns), self-tested at that width. Raises where it cannot run: the knob
    asks for it."""
    if not rank_ordered:
        raise RuntimeError(
            "TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS needs a rank-ordered mesh"
            " (mesh index == TP rank)"
        )
    if envs.TPU_MOE_COMBINE_COL_BLOCKS <= 1:
        raise RuntimeError(
            "TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS needs the MoE output in column blocks"
            " (TPU_MOE_COMBINE_COL_BLOCKS > 1)"
        )
    width = hidden // envs.TPU_MOE_COMBINE_COL_BLOCKS
    test_rows = n * pair_reduce_scatter.CHUNK_ROWS
    if pair_reduce_scatter.chunk_rows(test_rows, width, n, "bf16") is None:
        raise RuntimeError(
            "TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS: pair_reduce_scatter does not take"
            f" [{test_rows}, {width}] over {n} ranks"
        )
    # Raises on a mesh that is not a tpu7x 2x2x1.
    # The cost estimate keeps the earlier blocks' SparseCore reduce-scatters in
    # flight across the call: without it XLA schedules the call as free.
    op = _make_rs_op(mesh, 1, pair_wire="bf16", tag="_moe", estimate=True)
    ok = _pair_rs_selftest(op, rank, mesh_index, n, test_rows, width, device, 0.0)
    if not all(_gather(ok)):
        raise RuntimeError(
            f"moe pair reduce-scatter: self-test failed at [{test_rows}, {width}]"
        )
    logger.info(
        "moe reduce-scatter: the last %d column blocks of the SP MoE output take"
        " pair_reduce_scatter (bf16; TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS); self-test"
        " at [%d, %d] passed",
        envs.TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS,
        test_rows,
        width,
    )
    return op


def draft_rh_mode(rh_mode: str) -> str:
    """The RH kernel mode of the draft op: bf16 in place of the payload modes
    (int8 and the e4m3 wire)."""
    return "bf16" if rh_mode in rh_ar.PAYLOAD_MODES else rh_mode


def draft_op_args(op_args: tuple) -> tuple:
    """`_make_op` arguments of the draft op from the target op's: no qdq, no
    qar (the int8 payload paths)."""
    mesh, max_bytes, direct_rows, _qdq, _qar, hier_tab, rh_tab = op_args
    return (mesh, max_bytes, direct_rows, 0, 0, hier_tab, rh_tab)


def target_ar_quantized(op_args: tuple, rh_mode: str) -> bool:
    """Whether the target op takes a quantized payload at some size: qdq, qar,
    or an int8 / e4m3 RH mode with the RH kernel armed."""
    _mesh, _bytes, _direct, qdq_min_rows, qar_min_rows, _hier, rh_tab = op_args
    return bool(qdq_min_rows or qar_min_rows
                or (rh_tab is not None and rh_mode in rh_ar.PAYLOAD_MODES))


def _make_draft_op(op, op_args: tuple, rank, mesh_index: int, n: int, hidden: int, device):
    """The draft model's all-reduce (`draft_scope`). InferenceX serves the
    draft at the precision it ships in, so it never takes the int8 payload
    modes the target may use (TPU_TP_QAR_MIN_TOKENS, TPU_TP_AR_QDQ_ROWS,
    TPU_TP_PALLAS_ALL_REDUCE_RH_MODE=i8/i8rs, TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE):
    the same op with those off and the RH kernel in bf16. With TPU_TP_PALLAS_ALL_REDUCE_DRAFT_COST_ESTIMATE
    its kernel calls also state their duration (`_body` ``estimate``). The
    target op is unchanged."""
    rh_mode = target_rh_mode()
    estimate = envs.TPU_TP_PALLAS_ALL_REDUCE_DRAFT_COST_ESTIMATE
    if not (estimate or target_ar_quantized(op_args, rh_mode)):
        logger.info("draft AR: %s (the target all-reduce has no int8 payload mode;"
                    " the draft shares it)", "bf16" if op_args[6] is None else
                    f"bf16 wire, RH {rh_mode}")
        return op
    draft_op = _make_op(*draft_op_args(op_args), rh_mode=draft_rh_mode(rh_mode),
                        tag="_draft", estimate=estimate)
    failures = _gather(_selftest(draft_op, rank, mesh_index, n, hidden, device))
    if any(failures):
        raise RuntimeError(f"tp_all_reduce (draft): self-test failed (rows per rank): {failures}")
    if not target_ar_quantized(op_args, rh_mode):
        logger.info("draft AR: the target's kernels with cost estimates"
                    " (TPU_TP_PALLAS_ALL_REDUCE_DRAFT_COST_ESTIMATE); self-test passed")
        return draft_op
    logger.info(
        "draft AR: bf16 (excluded from quantized AR): target keeps qar >= %d rows,"
        " qdq >= %d rows, RH %s; draft RH %s, no qar/qdq, cost estimates %s;"
        " self-test passed",
        op_args[4], op_args[3], rh_mode, draft_rh_mode(rh_mode), estimate,
    )
    return draft_op


def enter_draft_scope() -> bool:
    """Route this rank's all-reduces to the draft op until `exit_draft_scope`;
    returns the previous state. Called by the draft model's forward."""
    global _DRAFT_SCOPE
    prev = _DRAFT_SCOPE
    _DRAFT_SCOPE = True
    return prev


def exit_draft_scope(prev: bool) -> None:
    global _DRAFT_SCOPE
    _DRAFT_SCOPE = prev


def all_reduce(ranks, x: torch.Tensor) -> torch.Tensor | None:
    """The armed op's all-reduce of x over the group of `ranks`, or None when
    this group or tensor is not armed (the caller takes its usual path)."""
    armed = _ARMED
    if armed is None or tuple(ranks) != armed.ranks:
        return None
    if x.dtype != torch.bfloat16 or x.dim() != 2:
        return None
    # Every size goes to the op, which decides on the static size inside: a
    # branch here would give the model's Dynamo traces different graphs (and
    # inputs) per bucket, which shape_variants refuses to hand buckets between.
    # The draft scope is fixed per program (the draft forward sets it), not
    # per bucket.
    op = armed.draft_op if _DRAFT_SCOPE and armed.draft_op is not None else armed.op
    return op(x, armed.rank)


def reduce_scatter(ranks, x: torch.Tensor) -> torch.Tensor | None:
    """Row reduce-scatter of x over the group of `ranks` with the armed
    row reduce-scatter op (qar_reduce_scatter, hierrs_tc or
    pair_reduce_scatter; rank r gets rows [r T/n, (r + 1) T/n) of the sum),
    or None when it is not armed for this group or tensor (the caller takes
    its usual path). Sizes below the op's minimum take a psum_scatter inside
    the op, so every bucket traces the same graph."""
    armed = _ARMED
    if armed is None or armed.rs_op is None or tuple(ranks) != armed.ranks:
        return None
    if x.dtype != torch.bfloat16 or x.dim() != 2:
        return None
    return armed.rs_op(x, armed.rank)


def moe_pair_reduce_scatter(ranks, x: torch.Tensor) -> torch.Tensor:
    """Row reduce-scatter of bf16 x over the group of `ranks` with the armed
    chip-pairs-first op (TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS; rank r gets rows
    [r T/n, (r + 1) T/n) of the sum). Shapes the kernel does not take run a
    psum_scatter inside the op. Raises when the op is not armed for this group."""
    armed = _ARMED
    if armed is None or armed.pair_rs_op is None or tuple(ranks) != armed.ranks:
        raise RuntimeError(
            "TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS: the pair reduce-scatter is not armed"
            " for this group (needs TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0)"
        )
    if x.dtype != torch.bfloat16 or x.dim() != 2:
        raise ValueError(
            "pair reduce-scatter takes bf16 [rows, cols],"
            f" got {x.dtype} {tuple(x.shape)}"
        )
    return armed.pair_rs_op(x.contiguous(), armed.rank)


def armed_rank(ranks) -> torch.Tensor | None:
    """This rank's index in the group of `ranks` as an int32 [1, 1] tensor:
    the armed op's mesh index, when the op is armed for that group and every
    rank's mesh index is its group rank (the same answer on every rank), so
    callers can index rank-ordered blocks by it."""
    armed = _ARMED
    if armed is None or tuple(ranks) != armed.ranks or not armed.rank_ordered:
        return None
    return armed.rank


# Bytes one rank sends through `all_gather_small`: the gathered tensor sits in
# VMEM (n x this).
_SMALL_GATHER_MAX_BYTES = 256 << 10


def all_gather_small(ranks, x: torch.Tensor) -> torch.Tensor | None:
    """The armed Pallas all-gather (rows, rank order) of a small 32- or 16-bit x
    over the group of `ranks`, or None when it is not armed for this group or
    tensor (the caller takes its usual all-gather)."""
    armed = _ARMED
    if armed is None or armed.gather_op is None or tuple(ranks) != armed.ranks:
        return None
    # Blocks land at their mesh index; callers pair them with group-rank-ordered
    # gathers.
    if not armed.rank_ordered:
        return None
    # The kernel holds the gathered tensor (n x x) in VMEM.
    if (
        kernel.gather_view(x.numel(), x.element_size()) is None
        or x.numel() * x.element_size() > _SMALL_GATHER_MAX_BYTES
    ):
        return None
    return armed.gather_op(x.contiguous(), armed.rank)


def tp_all_gather(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """`tensor_model_parallel_all_gather(x, dim)`, by the armed Pallas
    all-gather (`all_gather_small`, `TPU_TP_PALLAS_SMALL_ALL_GATHER`) when x
    is a small 32- or 16-bit tensor (copied as it is: no packing of 16-bit
    pairs into words, which cost XLA strided slices and a pack fusion),
    else vLLM's. The same concatenation in rank order. The size test picks
    the path per traced shape: call it from programs compiled per bucket
    (dynamic=False), not from the backbone's shared trace (shape_variants)."""
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather

    gathered = None
    if _ARMED is not None:
        gathered = all_gather_small(get_tp_group().ranks, x)
    if gathered is None:
        return tensor_model_parallel_all_gather(x, dim)
    blocks = gathered.view(-1, *x.shape)  # [n, *x.shape]
    dim = dim % x.dim()
    return torch.cat(blocks.unbind(0), dim=dim) if dim else blocks.flatten(0, 1)


def tp_group_exchange(
    x: torch.Tensor, stride: int, gather: bool
) -> torch.Tensor | None:
    """The armed group exchange (`kernel.group_exchange`) over the TP ranks
    sharing ``rank % stride`` (the members of the DCP groups at one DCP rank,
    when stride is the DCP size): `gather` gives every member's x as [g,
    *x.shape] in group order; else x [g, ...] sends block j to member j and
    returns block j from member j. A small 32- or 16-bit x, copied as it is.
    None when no group op is armed for this stride or x does not fit it (the
    caller takes its all-gather)."""
    armed = _ARMED
    if armed is None or armed.group_ops is None or armed.group_stride != stride:
        return None
    g = len(armed.ranks) // stride
    if not gather and x.shape[0] != g:
        raise ValueError(f"tp_group_exchange: {x.shape[0]} blocks for a group of {g}")
    numel = x.numel() if gather else x.numel() // g
    if (
        kernel.gather_view(numel, x.element_size()) is None
        or numel * x.element_size() > _SMALL_GATHER_MAX_BYTES
    ):
        return None
    out = armed.group_ops[0 if gather else 1](x.contiguous(), armed.rank)
    if gather:
        return out.view(g, *x.shape)
    return out.view(x.shape)


# Most bytes of x `tp_all_to_all` takes: the kernel holds x's n blocks and
# the n it receives in VMEM, under the default scoped limit.
_SMALL_A2A_MAX_BYTES = 4 << 20


def tp_all_to_all(x: torch.Tensor) -> torch.Tensor | None:
    """The armed Pallas all-to-all over the TP group (`kernel.group_exchange`
    with one group of every rank): x [tp, ...] sends block j to TP rank j and
    returns block j from TP rank j, as `all_to_all_single` over the TP group
    does. A 32- or 16-bit x, copied as it is. None when it is not armed or a
    block does not fit (the caller takes its all-to-all)."""
    armed = _ARMED
    if armed is None or armed.a2a_op is None:
        return None
    n = len(armed.ranks)
    if x.shape[0] != n:
        raise ValueError(f"tp_all_to_all: {x.shape[0]} blocks for {n} ranks")
    numel = x.numel() // n
    if (
        kernel.gather_view(numel, x.element_size()) is None
        or x.numel() * x.element_size() > _SMALL_A2A_MAX_BYTES
    ):
        return None
    return armed.a2a_op(x.contiguous(), armed.rank).view(x.shape)


def reduce_body(armed: _Armed):
    """The armed op's per-device all-reduce of (x, rank), for use under
    shard_map over `armed.mesh`: for kernels that fold this all-reduce in
    (TPU_MINIMAX_M3_FUSED_RESIDUAL_AR)."""
    return _op_body(*armed.op_args)


def qrs_armed_for(ranks, rows: int, hidden: int) -> _Armed | None:
    """The armed op's record when its row reduce-scatter op is
    qar_reduce_scatter for the group of `ranks` and takes a [rows, hidden]
    reduce-scatter (`qrs_applies`), else None: for kernels that fold that
    reduce-scatter in and must give the same rows."""
    armed = armed_for(ranks)
    if armed is None or armed.qrs_tab is None:
        return None
    if not qrs_applies(rows, hidden, armed.qrs_min_rows):
        return None
    return armed


def ring_layout_table(armed: _Armed) -> np.ndarray | None:
    """The 8-core 2x2x1 ring layout table (`qar_reduce_scatter.layout_table`)
    over `armed.mesh`, independent of whether TPU_MINIMAX_M3_SP_QRS is on, for
    collectives that reuse that ring (models/minimax_m3/sp_ag_qkv.py)."""
    if armed.mesh is None or not armed.rank_ordered or len(armed.ranks) != 8:
        return None
    if armed.qrs_tab is not None:
        return armed.qrs_tab
    try:
        return qrs.layout_table(_qar_devices(armed.mesh))
    except ValueError as e:
        logger.warning("tp_ring_layout_table: unavailable: %s", e)
        return None


def draft_reduce_body(armed: _Armed):
    """`reduce_body` of the draft op (`_make_draft_op`): no int8 payload
    modes, the RH kernel in `draft_rh_mode`, cost estimates as the draft op
    states them. The target op's body when the target has no int8 mode."""
    return _op_body(*draft_op_args(armed.op_args),
                    rh_mode=draft_rh_mode(target_rh_mode()),
                    estimate=envs.TPU_TP_PALLAS_ALL_REDUCE_DRAFT_COST_ESTIMATE)


def rh_args(armed: _Armed, rows: int, hidden: int) -> dict | None:
    """The RH kernel's arguments (`tab`, `mode`, `parts`, `q_group_min_rows`,
    and optional `xchg=True`) when the armed op's body reduces [rows, hidden]
    with it (`_body`'s routing: not qar, not qdq), else None: for kernels that
    run that same all-reduce with an epilogue (models/minimax_m3/ar_norm.py).
    The payload modes take only `rh_ar.q_supported` rows; other rows run mode
    bf16 (`rh_ar.all_reduce`)."""
    mesh, max_bytes, direct, qdq_min_rows, qar_min_rows, hier_tab, rh_tab = armed.op_args
    mode = target_rh_mode()
    if rh_tab is None or 0 < qdq_min_rows <= rows:
        return None
    n = int(mesh.size)
    hier_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS, 0) if hier_tab is not None else 0
    if hier_takes(rows, hidden, n, max_bytes, direct, hier_tab, hier_rows,
                  envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS):
        return None
    rh_min = max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, 0)
    rh_max = _rh_max_rows(mode)
    if 0 < qar_min_rows <= rows and not rh_extended(rows, hidden, n, rh_min, rh_max, mode):
        return None
    if not rh_applies(rows, hidden, n, rh_min, rh_max, mode):
        return None
    q_min = _rh_q_group_min_rows()
    base_parts = max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS, 1)
    xchg, parts = rh_transport(rows, hidden, base_parts, mode)
    out = {
        "tab": rh_tab,
        "mode": mode,
        "parts": parts,
        "q_group_min_rows": q_min,
    }
    if xchg:
        out["xchg"] = True
    return out


def armed_for(ranks) -> _Armed | None:
    """The armed op's record (mesh, mesh index, byte cap) when it serves the
    group of `ranks`, else None: for kernels that run over its mesh."""
    armed = _ARMED
    if armed is None or tuple(ranks) != armed.ranks:
        return None
    return armed
