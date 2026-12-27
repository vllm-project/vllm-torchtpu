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
from vllm_torchtpu.kernels.collectives import rows_all_to_all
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
    # Small 32- or 16-bit all-gather op (TPU_TP_PALLAS_SMALL_ALL_GATHER), or None.
    gather_op: Any = None
    # Its group forms over the DCP groups' lanes (`tp_group_exchange`): the
    # stride (the DCP size) and the (gather, all-to-all) ops, or None.
    group_stride: int = 0
    group_ops: tuple | None = None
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
    # HBM row-block all-to-all op (TPU_MINIMAX_M3_SP_A2A_PALLAS), or None.
    a2a_op: Any = None


_ARMED: _Armed | None = None
# Set while the draft model's forward runs (`enter_draft_scope`): its
# all-reduces take `_Armed.draft_op`. Read at trace time, so each compiled
# program bakes in one op.
_DRAFT_SCOPE = False
_QAR_TRACED: set[int] = set()
_QRS_TRACED: set[int] = set()
_RH_EXT_TRACED: set[int] = set()
_RH_PAD_TRACED: set[int] = set()
_RH_F4_TRACED: set[int] = set()
# The 4-bit RH modes' row floor: below it the accuracy probe failed (real AL
# -1.7% with every decode bucket quantized vs -0.2% at 256..512 rows).
RH_F4_MIN_ROWS_FLOOR = 256


def rh_f4_min_rows() -> int:
    """TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS, refused below
    RH_F4_MIN_ROWS_FLOOR (0 = off)."""
    rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS, 0)
    if 0 < rows < RH_F4_MIN_ROWS_FLOOR:
        raise ValueError(
            f"TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS={rows}: the 4-bit all-reduce is"
            f" validated only on buckets of >= {RH_F4_MIN_ROWS_FLOOR} rows")
    return rows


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
          rh_max_rows: int = 0, rh_pad_q: bool = False,
          rh_pad64_min_rows: int = 0):
    # "i8f4" (the target op with TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS):
    # mode i8, and mode e2m1 on the buckets of at least that many rows.
    f4_min_rows, f4_codec = 0, envs.TPU_TP_PALLAS_ALL_REDUCE_RH_F4_CODEC or "e2m1"
    if f4_codec not in rh_ar.F4_MODES:
        raise ValueError(f"TPU_TP_PALLAS_ALL_REDUCE_RH_F4_CODEC {f4_codec!r} not in"
                         f" {rh_ar.F4_MODES}")
    if rh_mode == "i8f4":
        rh_mode, f4_min_rows = "i8", rh_f4_min_rows()

    def body(x, rank):
        rows, hidden = x.shape
        # The 4-bit buckets (rows >= f4_min_rows) keep their own route; a padded
        # bucket below them stays int8 even when the padded size reaches them.
        if (0 < rh_pad64_min_rows <= rows and rh_tab is not None
                and not 0 < qdq_min_rows <= rows and not 0 < f4_min_rows <= rows):
            padded = rh_pad64_rows(rows, hidden, n, rh_min_rows, rh_max_rows, rh_mode)
            if padded:
                if rows not in _RH_PAD_TRACED:
                    _RH_PAD_TRACED.add(rows)
                    logger.warning("tp_all_reduce: tp_all_reduce_rh %s lowered for [%d, %d]"
                                   " padded to %d rows (TPU_TP_PALLAS_ALL_REDUCE_RH_PAD64_"
                                   "MIN_ROWS)",
                                   rh_mode, rows, hidden, padded)
                xp = jnp.pad(x, ((0, padded - rows), (0, 0)))
                return _route(xp, rank, no_f4=True)[:rows]
        return _route(x, rank)

    def _route(x, rank, no_f4=False):
        rows, hidden = x.shape
        mode = rh_rows_mode(rows, rh_mode)
        rh_min = rh_min_rows if rh_tab is not None else 0
        # Static per bucket: decided at trace time inside the op. Buckets the
        # int8 RH modes take above the byte cap (rh_max_rows) go before qar.
        if (qar_tab is not None and 0 < qar_min_rows <= rows
                and not rh_extended(rows, hidden, n, rh_min, rh_max_rows, mode)):
            if rows not in _QAR_TRACED:
                # JAX trace time (once per bucket), not the torch forward.
                _QAR_TRACED.add(rows)
                logger.warning("tp_all_reduce: qar_all_reduce lowered for [%d, %d], %d row parts",
                               rows, hidden, qar.parts_for_rows(rows))
            return qar.all_reduce_v2(x, rank, qar_tab)
        qdq = 0 < qdq_min_rows <= rows
        if qdq:
            x = _qdq(x)
        padded = rh_pad_rows(rows, hidden, n, rh_min, rh_max_rows, mode) if rh_pad_q else 0
        if padded:
            if rows not in _RH_PAD_TRACED:
                _RH_PAD_TRACED.add(rows)
                logger.warning("tp_all_reduce: tp_all_reduce_rh %s on [%d, %d] padded to %d rows"
                               " (TPU_TP_PALLAS_ALL_REDUCE_RH_PAD_Q)", mode, rows, hidden, padded)
            xp = jnp.pad(x, ((0, padded - rows), (0, 0)))
            out = rh_ar.all_reduce(xp, rank, rh_tab, mode, rh_parts)[:rows]
        elif rh_applies(rows, hidden, n, rh_min, rh_max_rows, mode):
            if (rows not in _RH_EXT_TRACED
                    and (rows * hidden * 2 > kernel.MAX_VIEW_BYTES
                         or (qar_tab is not None and 0 < qar_min_rows <= rows))
                    and rh_extended(rows, hidden, n, rh_min, rh_max_rows, mode)):
                _RH_EXT_TRACED.add(rows)
                logger.warning("tp_all_reduce: tp_all_reduce_rh %s lowered for [%d, %d]"
                               " (qar or byte-cap range, TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS)",
                               mode, rows, hidden)
            # Its own range (up to the kernel's VMEM cap), independent of the
            # flat kernel's byte cap.
            if not no_f4 and 0 < f4_min_rows <= rows and rh_ar.f4_supported(rows):
                mode = f4_codec
                if rows not in _RH_F4_TRACED:
                    _RH_F4_TRACED.add(rows)
                    logger.warning("tp_all_reduce: tp_all_reduce_rh %s lowered for [%d, %d]"
                                   " (TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS)", mode, rows, hidden)
            out = rh_ar.all_reduce(x, rank, rh_tab, mode, rh_parts)
        elif 0 < kernel.view_bytes(rows, hidden, n) <= max_bytes:
            if (hier_tab is not None and rows >= hier_min_rows
                    and hier_applies_ar(rows, hidden, n, hier_rows, direct_rows)):
                out = hier_ar.all_reduce(x, rank, hier_tab, direct_rows, hier_mode)
            else:
                cost_min_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS, 0)
                out = (
                    kernel.all_reduce(x, rank, n, direct_rows, cost_min_rows)
                    if cost_min_rows
                    else kernel.all_reduce(x, rank, n, direct_rows)
                )
        else:
            out = lax.psum(x, axis)
        return _qdq(out) if qdq else out

    return body


def _parse_mode_rows(spec: str) -> tuple[tuple[str, int, int], ...]:
    out = []
    for item in filter(None, (t.strip() for t in spec.split(";"))):
        mode, _, span = item.partition("@")
        lo, _, hi = span.partition("-")
        if (mode not in rh_ar.Q_MODES or not lo.isdigit() or not hi.isdigit()
                or int(lo) > int(hi)):
            raise ValueError(f"TPU_TP_PALLAS_ALL_REDUCE_RH_MODE_ROWS: bad item {item!r}"
                             f" (want <{'|'.join(rh_ar.Q_MODES)}>@<lo>-<hi>)")
        out.append((mode, int(lo), int(hi)))
    return tuple(out)


def rh_rows_mode(rows: int, rh_mode: str) -> str:
    """The RH mode an all-reduce of `rows` rows takes: an int8 op's
    TPU_TP_PALLAS_ALL_REDUCE_RH_MODE_ROWS range holding rows names another
    int8 mode; else (and for non-int8 ops, such as the draft's) rh_mode."""
    if rh_mode not in rh_ar.Q_MODES:
        return rh_mode
    for mode, lo, hi in _parse_mode_rows(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE_ROWS):
        if lo <= rows <= hi:
            return mode
    return rh_mode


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
# Mode bf16 takes TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS up to this many rows.
RH_EXT_BF16_MAX_ROWS = 384


def rh_pad_rows(rows: int, hidden: int, n: int, rh_min_rows: int, rh_max_rows: int,
                rh_mode: str) -> int:
    """TPU_TP_PALLAS_ALL_REDUCE_RH_PAD_Q: the row count (next multiple of
    rh_ar.QSCALE_ROWS * 8) a bucket the int8 RH mode cannot tile is padded to
    so it takes that mode, or 0 (already tiled, not an int8 mode, below
    TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, or the padded rows do not fit the
    RH kernel)."""
    if (rh_mode not in rh_ar.Q_MODES or rows < max(rh_min_rows, 1)
            or rh_ar.q_supported(rows, rh_mode)):
        return 0
    if not rh_applies(rows, hidden, n, rh_min_rows, rh_max_rows, rh_mode):
        return 0
    q = rh_ar.QSCALE_ROWS * 8
    t = -(-rows // q) * q
    if not rh_ar.q_supported(t, rh_mode):
        return 0
    return t if rh_applies(t, hidden, n, rh_min_rows, rh_max_rows, rh_mode) else 0


def rh_extended(rows: int, hidden: int, n: int, rh_min_rows: int, rh_max_rows: int,
                rh_mode: str) -> bool:
    """Whether [rows, hidden] is within TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS:
    modes i8 / i8rs (rows a multiple of 64) and bf16 (at most
    RH_EXT_BF16_MAX_ROWS rows), VMEM within RH_EXT_VMEM_BYTES; it may be
    above the byte cap. Such buckets take the RH kernel before qar
    (TPU_TP_QAR_MIN_TOKENS)."""
    if rh_mode in rh_ar.Q_MODES:
        ok = rh_ar.q_supported(rows, rh_mode)
        vmem = rh_ar.mode_vmem_bytes(rows, hidden, rh_mode)
    elif rh_mode == "bf16":
        rh_max_rows = min(rh_max_rows, RH_EXT_BF16_MAX_ROWS)
        ok = True
        vmem = rh_ar.vmem_bytes(rows, hidden, rh_mode, False)
    else:
        return False
    return (ok and 0 < rh_min_rows <= rows <= rh_max_rows and n == 8
            and rh_ar.supported(rows, hidden) and vmem + (4 << 20) <= RH_EXT_VMEM_BYTES)


def rh_pad64_rows(rows: int, hidden: int, n: int, rh_min_rows: int, rh_max_rows: int,
                  rh_mode: str) -> int:
    """TPU_TP_PALLAS_ALL_REDUCE_RH_PAD64_MIN_ROWS: the next multiple of 64 above rows
    when [rows, hidden] would not run the int8 RH kernel (rows not a multiple
    of 64) and [that, hidden] is an int8 RH bucket (`rh_extended`), else 0.
    Zero rows do not change any (rows / QSCALE_ROWS, lane) absmax scale of
    the real rows' groups beyond the regrouping, and sum to zero."""
    if rh_mode not in rh_ar.Q_MODES or rows <= 0 or rh_ar.q_supported(rows):
        return 0
    if rows % 8 or rows < rh_min_rows:
        return 0
    padded = -(-rows // 64) * 64
    if not rh_extended(padded, hidden, n, rh_min_rows, rh_max_rows, rh_mode):
        return 0
    return padded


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


def chip_cores(mesh) -> list[_ChipCore]:
    """`_qar_devices`, for kernels outside this module that lay out their
    transfers over the armed op's mesh."""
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
             rh_mode: str | None = None):
    """The op's per-device body over (x, rank) (`_make_op`'s arguments).
    `rh_mode` overrides TPU_TP_PALLAS_ALL_REDUCE_RH_MODE (the draft op)."""
    axis = mesh.axis_names[0]
    qar_tab = qar.layout_table(_qar_devices(mesh)) if qar_min_rows else None
    hier_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS, 0) if hier_tab is not None else 0
    return _body(int(mesh.size), max_bytes, axis, direct_rows, qdq_min_rows,
                 qar_min_rows, qar_tab, hier_rows, hier_tab,
                 envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE,
                 envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS, rh_tab,
                 max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, 0),
                 rh_mode or envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE,
                 max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS, 1),
                 max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS, 0),
                 envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PAD_Q,
                 max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PAD64_MIN_ROWS, 0))


def _make_op(mesh, max_bytes: int, direct_rows: int = 0,
             qdq_min_rows: int = 0, qar_min_rows: int = 0,
             hier_tab: np.ndarray | None = None,
             rh_tab: np.ndarray | None = None,
             rh_mode: str | None = None, tag: str = ""):
    axis = mesh.axis_names[0]
    rh_mode = rh_mode or envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE
    hier_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS, 0) if hier_tab is not None else 0
    specs = (P(axis), P(axis))
    sharded = jax.shard_map(
        _op_body(mesh, max_bytes, direct_rows, qdq_min_rows, qar_min_rows,
                 hier_tab, rh_tab, rh_mode),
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
        + (f"_pad64m{envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PAD64_MIN_ROWS}"
           if (envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PAD64_MIN_ROWS > 0 and rh_tab is not None
               and rh_mode in rh_ar.Q_MODES) else "")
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
    return 0 < min_rows <= rows and rows % 8 == 0 and hidden % 256 == 0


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


def _pair_rs_body(n: int, min_bytes: int, axis: str, table, wire: str):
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
            return pair_reduce_scatter.reduce_scatter(x, rank, table, chunk, wire)
        return lax.psum_scatter(x, axis, scatter_dimension=0, tiled=True)

    return body


def _make_rs_op(mesh, min_rows: int, hier: bool = False, pair_wire: str | None = None):
    """The row reduce-scatter op: qar_reduce_scatter, hierrs_tc (`hier`), or
    with `pair_wire` the chip-pairs-first kernel from `min_rows` bytes."""
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    if pair_wire is not None:
        table = pair_reduce_scatter.topology_table(d.id for d in mesh.devices.flat)
        body = _pair_rs_body(n, min_rows, axis, table, pair_wire)
        name = f"pallas::tp_pair_reduce_scatter_{pair_wire}"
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


def _make_a2a_op(mesh):
    """(q [n, R, K], s [n, R2, 128], rank) -> the same shapes, block j of each
    to mesh rank j (`rows_all_to_all`); bytes unchanged."""
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    specs = (P(axis), P(axis), P(axis))
    sharded = jax.shard_map(
        lambda q, s, rank: rows_all_to_all.all_to_all((q, s), rank, n),
        mesh=mesh,
        in_specs=specs,
        out_specs=(P(axis), P(axis)),
        check_vma=False,
    )

    def fn(q: jax.Array, s: jax.Array, rank: jax.Array) -> tuple[jax.Array, jax.Array]:
        args = (q, s, rank)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, sp)) for a, sp in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        "pallas::tp_rows_all_to_all",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(P(axis), P(axis)),
    )
    op.register_fake(lambda q, s, rank: (q.new_empty(q.shape), s.new_empty(s.shape)))
    return op


def _a2a_selftest(op, rank: torch.Tensor, mesh_index: int, n: int, device) -> bool:
    """Whether block j of every rank reaches rank j unchanged (f32 blocks of
    100 * sender + j; an e4m3 block alongside, also routed)."""
    s = np.array([[100 * mesh_index + j] * 128 for j in range(n)], np.float32)
    s = s.reshape(n, 1, 128)
    q = torch.full((n, 32, 128), float(mesh_index), dtype=torch.float32)
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        q_out, s_out = op(
            q.to(torch.float8_e4m3fn).to(device), torch.from_numpy(s).to(device), rank
        )
        q_out, s_out = q_out.float().cpu().numpy(), s_out.cpu().numpy()
    finally:
        faulthandler.cancel_dump_traceback_later()
    want_s = np.array([[100 * src + mesh_index] * 128 for src in range(n)], np.float32)
    want_q = np.broadcast_to(np.arange(n, dtype=np.float32)[:, None, None], (n, 32, 128))
    return bool(np.array_equal(s_out.reshape(n, 128), want_s)) and bool(
        np.array_equal(q_out, want_q)
    )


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


def _make_lane_op(mesh, lane: int):
    """(local [m, wl], shared [m, ws], rank) -> (local_all [lane, m, wl],
    shared_all [n, m, ws]) (`kernel.lane_gather`)."""
    axis = mesh.axis_names[0]
    n = int(mesh.size)
    specs = (P(axis), P(axis), P(axis))
    sharded = jax.shard_map(
        lambda loc, sh, rank: kernel.lane_gather(loc, sh, rank, n, lane),
        mesh=mesh,
        in_specs=specs,
        out_specs=(P(axis), P(axis)),
        check_vma=False,
    )

    def fn(loc: jax.Array, sh: jax.Array, rank: jax.Array) -> tuple[jax.Array, jax.Array]:
        args = (loc, sh, rank)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, sp)) for a, sp in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::tp_lane_gather_l{lane}",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(P(axis), P(axis)),
    )
    op.register_fake(
        lambda loc, sh, rank: (
            loc.new_empty((lane, *loc.shape)),
            sh.new_empty((n, *sh.shape)),
        )
    )
    return op


def _group_selftest(ops, rank: torch.Tensor, mesh_index: int, n: int, stride: int,
                    device) -> bool:
    """Whether the group ops move every member's distinct blocks to the right
    rank and slot (and the lane gather, ``ops[2]``, every lane mate's local
    block and every rank's shared one)."""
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
        lane16 = _bf16_selftest_values((n, 16, 3 * 128))
        loc, sh = (
            t.float().cpu()
            for t in ops[2](
                lane16[mesh_index, :, :256].contiguous().to(device),
                lane16[mesh_index, :, 256:].contiguous().to(device),
                rank,
            )
        )
    finally:
        faulthandler.cancel_dump_traceback_later()
    mates = range(a * stride, (a + 1) * stride)
    want_gather = np.concatenate([vals[m, 0] for m in members])
    want_exchange = np.stack([vals[m, a] for m in members]).reshape(exchanged.shape)
    want_gather16 = torch.cat([vals16[m, 0] for m in members]).float()
    want_exchange16 = torch.stack([vals16[m, a] for m in members]).float()
    return bool(
        np.array_equal(gathered, want_gather)
        and np.array_equal(exchanged, want_exchange)
        and torch.equal(gathered16, want_gather16)
        and torch.equal(exchanged16, want_exchange16.reshape(exchanged16.shape))
        and torch.equal(loc, lane16[list(mates), :, :256].float())
        and torch.equal(sh, lane16[:, :, 256:].float())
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


def _rh_mode_rows_selftest(op, rank, n: int, hidden: int, device):
    """Self-test the first row count each TPU_TP_PALLAS_ALL_REDUCE_RH_MODE_ROWS
    range sends to its mode, routed as `_body` routes it (with an int8
    RH_MODE this also parses the spec at arm time)."""
    rh_min = max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, 0)
    rh_max = max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS, 0)
    for mode, lo, hi in _parse_mode_rows(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE_ROWS):
        rows = next((r for r in range(-(-lo // 8) * 8, hi + 1, 8)
                     if rh_applies(r, hidden, n, rh_min, rh_max, mode)
                     and rh_ar.q_supported(r, mode)), None)
        if rows is None:
            logger.warning("tp_all_reduce_rh: TPU_TP_PALLAS_ALL_REDUCE_RH_MODE_ROWS %s@%d-%d"
                           " unused: no RH row count there takes mode %s", mode, lo, hi, mode)
            continue
        seen = _gather(_qar_selftest(op, rank, n, hidden, device, rows))
        if len({r["digest"] for r in seen}) != 1 or max(r["rel"] for r in seen) >= 0.03:
            raise RuntimeError(f"tp_all_reduce_rh: {mode}@{lo}-{hi} self-test failed: {seen}")
        logger.info("tp_all_reduce_rh: mode %s on %d..%d rows (TPU_TP_PALLAS_ALL_REDUCE_RH_"
                    "MODE_ROWS); self-test at %d rows passed: rel %s", mode, lo, hi, rows,
                    [round(r["rel"], 5) for r in seen])


def arm(hidden: int, device: torch.device) -> bool:
    """Route the TP group's small bf16 all-reduces through the kernel; returns
    whether it armed. Collective over the TP group."""
    global _ARMED
    max_bytes = min(envs.TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES, kernel.MAX_VIEW_BYTES)
    tp = parallel_state.get_tp_group()
    if max_bytes <= 0 or tp.world_size == 1:
        return False
    refusal = _refusal()
    mesh = None if refusal else build_ep_mesh()  # collective
    mesh_index = -1 if mesh is None else ep_mesh_index()
    seen = _gather(dict(refusal=refusal, mesh_index=mesh_index))
    if any(s["refusal"] for s in seen):
        logger.warning("tp_all_reduce: not armed: %s", [s["refusal"] for s in seen])
        return False
    if sorted(s["mesh_index"] for s in seen) != list(range(tp.world_size)):
        raise RuntimeError(f"tp_all_reduce: mesh indices are not 0..n-1: {seen}")
    # Decided from every rank's index, so the answer is the same on every rank.
    rank_ordered = all(s["mesh_index"] == i for i, s in enumerate(seen))
    n = int(mesh.size)
    direct_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS, 0)
    cost_min_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS, 0)
    if cost_min_rows > 0:
        logger.info(
            "tp_all_reduce: TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS=%d: cost model ON"
            " for Pallas all-reduces of >= %d rows within byte cap",
            cost_min_rows, cost_min_rows
        )
    hier_tab = _hier_table(mesh, n, hidden)
    rh_tab = _rh_table(mesh, n)
    op_args = (mesh, max_bytes, direct_rows, 0, 0, hier_tab, rh_tab)
    op = _make_op(*op_args)
    rank = torch.tensor([[mesh_index]], dtype=torch.int32, device=device)
    failures = _gather(_selftest(op, rank, mesh_index, n, hidden, device))
    if any(failures):
        raise RuntimeError(
            f"tp_all_reduce: self-test failed (rows per rank): {failures}"
        )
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
        rh_rows = max(-(-envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS // 8) * 8, 8)
        if not rh_applies(rh_rows, hidden, n, rh_rows):
            logger.warning(
                "tp_all_reduce_rh: TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS=%d unused: [%d, %d]"
                " is above the kernel cap %d or not 8 lane-aligned chunks",
                envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, rh_rows, hidden,
                kernel.MAX_VIEW_BYTES)
        else:
            # The int8 modes are not exact on integers (qar's 0.03 bound).
            quantized = envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE in rh_ar.Q_MODES
            if not quantized:
                ints = _selftest_inputs(n, rh_rows, hidden)
                got = op(torch.from_numpy(ints[mesh_index]).to(torch.bfloat16).to(device), rank)
                seen = _gather(dict(rank=mesh_index, exact=bool(np.array_equal(
                    got.to(torch.float32).cpu().numpy(), ints.sum(0)))))
                if not all(r["exact"] for r in seen):
                    raise RuntimeError(f"tp_all_reduce_rh: self-test failed (exact): {seen}")
            if quantized:  # a row count the int8 path takes
                rh_rows = -(-rh_rows // (8 * rh_ar.QSCALE_ROWS)) * 8 * rh_ar.QSCALE_ROWS
            seen = _gather(_qar_selftest(op, rank, n, hidden, device, rh_rows))
            bound = 0.03 if quantized else 0.01
            if len({r["digest"] for r in seen}) != 1 or max(r["rel"] for r in seen) >= bound:
                raise RuntimeError(f"tp_all_reduce_rh: self-test failed: {seen}")
            logger.info(
                "tp_all_reduce: recursive-halving kernel (mode %s, %d parts) on Pallas"
                " all-reduces of >= %d rows (TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, up to"
                " %d B); self-test at %d rows (mode %s there) passed: rel %s",
                envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE, envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS,
                envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, kernel.MAX_VIEW_BYTES, rh_rows,
                rh_rows_mode(rh_rows, envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE),
                [round(r["rel"], 5) for r in seen],
            )
            if quantized:
                _rh_mode_rows_selftest(op, rank, n, hidden, device)
            elif envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE_ROWS:
                logger.warning("tp_all_reduce_rh: TPU_TP_PALLAS_ALL_REDUCE_RH_MODE_ROWS=%r unused:"
                               " RH_MODE %s is not an int8 mode",
                               envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE_ROWS,
                               envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE)
            ext = envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS
            if envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE == "bf16":
                ext = min(ext, RH_EXT_BF16_MAX_ROWS) // 8 * 8
            else:
                ext = ext // 64 * 64
            if ext > 0 and not rh_extended(ext, hidden, n, rh_rows, ext,
                                           envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE):
                logger.warning(
                    "tp_all_reduce_rh: TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS=%d unused (needs"
                    " mode i8/i8rs on multiples of 64 or bf16 up to 384 rows, VMEM <= %d B)",
                    envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS, RH_EXT_VMEM_BYTES)
            elif ext > 0:
                seen = _gather(_qar_selftest(op, rank, n, hidden, device, ext))
                ext_bound = 0.03 if quantized else 0.01
                if (len({r["digest"] for r in seen}) != 1
                        or max(r["rel"] for r in seen) >= ext_bound):
                    raise RuntimeError(f"tp_all_reduce_rh: extended self-test failed: {seen}")
                logger.warning(
                    "tp_all_reduce_rh: mode %s on buckets up to %d rows (TPU_TP_PALLAS_ALL_REDUCE_"
                    "RH_MAX_ROWS, above the byte cap too), ahead of qar; self-test"
                    " at %d rows passed: rel %s", envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE, ext,
                    ext, [round(r["rel"], 5) for r in seen])
                pad_min = envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PAD64_MIN_ROWS
                # Below the 4-bit range when TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS is
                # set (its buckets keep the 4-bit route, not pad64).
                pad_rows = min(ext, rh_f4_min_rows() or ext) - 32
                padded = rh_pad64_rows(pad_rows, hidden, n, rh_rows, ext,
                                       envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE)
                if 0 < pad_min <= pad_rows and padded:
                    seen = _gather(_qar_selftest(op, rank, n, hidden, device, pad_rows))
                    if (len({r["digest"] for r in seen}) != 1
                            or max(r["rel"] for r in seen) >= ext_bound):
                        raise RuntimeError(f"tp_all_reduce_rh: pad64 self-test failed: {seen}")
                    logger.warning(
                        "tp_all_reduce_rh: TPU_TP_PALLAS_ALL_REDUCE_RH_PAD64_MIN_ROWS=%d: mode %s"
                        " on buckets of %d..%d rows, rows %% 64 != 0 padded to the next multiple"
                        " of 64; self-test at %d -> %d rows passed: rel %s", pad_min,
                        envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE, pad_min, ext, pad_rows, padded,
                        [round(r["rel"], 5) for r in seen])
                elif pad_min > 0:
                    logger.warning("tp_all_reduce_rh: TPU_TP_PALLAS_ALL_REDUCE_RH_PAD64_MIN_ROWS=%d"
                                   " unused (needs mode i8/i8rs and RH_MAX_ROWS >= it + 32)",
                                   pad_min)
    qar_min_rows = envs.TPU_TP_QAR_MIN_TOKENS
    if qar_min_rows > 0:
        op_args = (mesh, max_bytes, direct_rows, _qdq_min_rows(), qar_min_rows,
                   hier_tab, rh_tab)
        op = _make_op(*op_args)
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
        op = _make_op(*op_args)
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
    gather_op = None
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
                    _make_lane_op(mesh, stride),
                )
                ok = _group_selftest(group_ops, rank, mesh_index, n, stride, device)
                if not all(_gather(ok)):
                    raise RuntimeError("tp_group_exchange: self-test failed")
                group_stride = stride
                logger.info("tp_group_exchange: armed over groups of stride %d;"
                            " self-test passed", stride)
    a2a_op = None
    if envs.TPU_MINIMAX_M3_SP_A2A_PALLAS:
        if not rank_ordered:
            logger.warning("tp_rows_all_to_all: not armed: mesh index != TP rank"
                           " on some rank")
        else:
            a2a_op = _make_a2a_op(mesh)
            if not all(_gather(_a2a_selftest(a2a_op, rank, mesh_index, n, device))):
                raise RuntimeError("tp_rows_all_to_all: self-test failed")
            logger.info("tp_rows_all_to_all: armed (TPU_MINIMAX_M3_SP_A2A_PALLAS);"
                        " self-test passed")
    f4_rows = rh_f4_min_rows()
    if f4_rows and rh_tab is not None and envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE == "i8":
        # The serving target op; the self-tests above ran without e2m1 (its
        # ~10% rel L2 is far off their bounds). The draft op never takes it.
        op = _make_op(*op_args, rh_mode="i8f4", tag="_f4")
        test_rows = max(-(-f4_rows // 128) * 128, 128)
        seen = _gather(_qar_selftest(op, rank, n, hidden, device, test_rows))
        if len({r["digest"] for r in seen}) != 1 or max(r["rel"] for r in seen) >= 0.2:
            raise RuntimeError(f"tp_all_reduce_rh e2m1: self-test failed: {seen}")
        logger.warning(
            "tp_all_reduce_rh: mode %s on target all-reduces of >= %d rows (multiples of"
            " 128, TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS), i8 below; self-test at %d rows"
            " passed: rel %s", envs.TPU_TP_PALLAS_ALL_REDUCE_RH_F4_CODEC or "e2m1", f4_rows,
            test_rows, [round(r["rel"], 4) for r in seen])
    elif f4_rows:
        logger.warning("TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS=%d unused: needs the RH kernel"
                       " armed in mode i8", f4_rows)
    draft_op = _make_draft_op(op, op_args, rank, mesh_index, n, hidden, device)
    _ARMED = _Armed(
        ranks=tuple(int(r) for r in tp.ranks),
        op=op,
        rank=rank,
        rank_ordered=rank_ordered,
        rs_op=rs_op,
        qrs_tab=qrs_tab,
        qrs_min_rows=qrs_min_rows,
        gather_op=gather_op,
        group_stride=group_stride,
        group_ops=group_ops,
        mesh=mesh,
        max_bytes=max_bytes,
        op_args=op_args,
        draft_op=draft_op,
        a2a_op=a2a_op,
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


def draft_rh_mode(rh_mode: str) -> str:
    """The RH kernel mode of the draft op: bf16 in place of the int8 / e2m1
    modes (and of the target's "i8f4")."""
    return "bf16" if rh_mode in rh_ar.Q_MODES or rh_mode == "i8f4" else rh_mode


def draft_op_args(op_args: tuple) -> tuple:
    """`_make_op` arguments of the draft op from the target op's: no qdq, no
    qar (the int8 payload paths)."""
    mesh, max_bytes, direct_rows, _qdq, _qar, hier_tab, rh_tab = op_args
    return (mesh, max_bytes, direct_rows, 0, 0, hier_tab, rh_tab)


def target_ar_quantized(op_args: tuple, rh_mode: str) -> bool:
    """Whether the target op takes an int8 payload at some size: qdq, qar, or
    an int8 RH mode with the RH kernel armed."""
    _mesh, _bytes, _direct, qdq_min_rows, qar_min_rows, _hier, rh_tab = op_args
    return bool(qdq_min_rows or qar_min_rows
                or (rh_tab is not None and rh_mode in rh_ar.Q_MODES))


def _make_draft_op(op, op_args: tuple, rank, mesh_index: int, n: int, hidden: int, device):
    """The draft model's all-reduce (`draft_scope`). InferenceX serves the
    draft at the precision it ships in, so it never takes the int8 payload
    modes the target may use (TPU_TP_QAR_MIN_TOKENS, TPU_TP_AR_QDQ_ROWS,
    TPU_TP_PALLAS_ALL_REDUCE_RH_MODE=i8/i8rs): the same op with those off and
    the RH kernel in bf16. The target op is unchanged."""
    rh_mode = envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE
    if not target_ar_quantized(op_args, rh_mode):
        logger.info("draft AR: %s (the target all-reduce has no int8 payload mode;"
                    " the draft shares it)", "bf16" if op_args[6] is None else
                    f"bf16 wire, RH {rh_mode}")
        return op
    draft_op = _make_op(*draft_op_args(op_args), rh_mode=draft_rh_mode(rh_mode),
                        tag="_draft")
    failures = _gather(_selftest(draft_op, rank, mesh_index, n, hidden, device))
    if any(failures):
        raise RuntimeError(f"tp_all_reduce (draft): self-test failed (rows per rank): {failures}")
    logger.info(
        "draft AR: bf16 (excluded from quantized AR): target keeps qar >= %d rows,"
        " qdq >= %d rows, RH %s; draft RH %s, no qar/qdq; self-test passed",
        op_args[4], op_args[3], rh_mode, draft_rh_mode(rh_mode),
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


def rows_all_to_all_op(ranks):
    """(op, rank) of the armed HBM row all-to-all for the group of `ranks`
    (TPU_MINIMAX_M3_SP_A2A_PALLAS), or None."""
    armed = _ARMED
    if armed is None or armed.a2a_op is None or tuple(ranks) != armed.ranks:
        return None
    return armed.a2a_op, armed.rank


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
def flat_sums(op_args: tuple, rows: int, hidden: int) -> bool:
    """Whether the op built from `op_args` (`_make_op`'s arguments) all-reduces
    [rows, hidden] with the flat kernel's bits: `_body`'s choice for that
    shape is the flat kernel, or the two-level one in mode "ag" (whose
    reduce-scatter is the flat kernel's). False for qar, qdq, RH, the
    two-level mode "full" and psum, which sum in other orders."""
    mesh, max_bytes, direct_rows, qdq_min_rows, qar_min_rows, hier_tab, rh_tab = (
        op_args[:7]
    )
    rh_mode = rh_rows_mode(rows, (op_args[7] if len(op_args) > 7 else None) or (
        envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE
    ))
    n = int(mesh.size)
    rh_min = max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, 0) if rh_tab is not None else 0
    rh_max = max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS, 0)
    if 0 < qar_min_rows <= rows and not rh_extended(
        rows, hidden, n, rh_min, rh_max, rh_mode
    ):
        return False
    if 0 < qdq_min_rows <= rows:
        return False
    if rh_applies(rows, hidden, n, rh_min, rh_max, rh_mode):
        return False
    if not 0 < kernel.view_bytes(rows, hidden, n) <= max_bytes:
        return False
    hier_rows = max(envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS, 0) if hier_tab is not None else 0
    return not (
        hier_tab is not None
        and rows >= envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS
        and hier_applies_ar(rows, hidden, n, hier_rows, direct_rows)
        and envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE != "ag"
    )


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


def tp_lane_gather(
    local: torch.Tensor, shared: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The armed lane gather (`kernel.lane_gather`): ``local [m, wl]`` of the
    TP ranks of this rank's lane (the DCP group: the ``stride`` consecutive
    ranks from ``rank // stride * stride``) as ``[stride, m, wl]`` and
    ``shared [m, ws]`` of every TP rank as ``[n, m, ws]``, in rank order, by
    one barrier round. None when no group op is armed or the blocks do not
    fit it (the caller takes its all-gather)."""
    armed = _ARMED
    if armed is None or armed.group_ops is None or local.dtype != shared.dtype:
        return None
    rows, view = local.shape[0], kernel.gather_view(1, local.element_size())
    if (
        view is None
        or shared.shape[0] != rows
        or rows % view[0]
        or local.shape[1] % view[1]
        or shared.shape[1] % view[1]
        or (local.numel() + shared.numel()) * local.element_size()
        > _SMALL_GATHER_MAX_BYTES
    ):
        return None
    return armed.group_ops[2](local.contiguous(), shared.contiguous(), armed.rank)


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


def armed_for(ranks) -> _Armed | None:
    """The armed op's record (mesh, mesh index, byte cap) when it serves the
    group of `ranks`, else None: for kernels that run over its mesh."""
    armed = _ARMED
    if armed is None or tuple(ranks) != armed.ranks:
        return None
    return armed
