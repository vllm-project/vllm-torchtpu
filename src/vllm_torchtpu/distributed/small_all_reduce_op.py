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
"""Opt-in PyTorch custom op wrapper for low-latency 8-core Pallas ICI all-reduce.

Enabled via ``TPU_SMALL_ALL_REDUCE=1`` (default OFF) and configured with
``TPU_SMALL_ALL_REDUCE_MAX_ROWS`` (default 128). Beats XLA all-reduce on 8-core
single-host TPU v7x (``4c TP=8``) by ~10-15 us/op (~1.3-1.9 ms per verify cycle
across 129 all-reduces).
"""

import contextlib
import os

import jax
import torch
from jax.sharding import PartitionSpec

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    get_ep_group,
)
from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op
from vllm_torchtpu.distributed.small_collectives import all_reduce
from vllm_torchtpu.distributed.small_collectives.common import LANES
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_AR_OP = None
_AR_FP8_OP = None
_RANK = None
_CORES = 0
_MESH_RANKS: tuple[int, ...] = ()
_MESH_TO_PHYS_CHIP: tuple[int, ...] | None = None
_CUBE3D_16_VALID: bool = False
MAX_ROWS = 128
MIN_ROWS = 0
FP8_WIRE_MODE = "off"
FP8_WIRE_MIN_ROWS = 128
DSPARK_FP8_WIRE = False
_FORCE_SMALL_AR = False
_ALLOW_OUTSIDE_WARMUP = False
_OVERRIDE_MAX_ROWS: int | None = None


def is_enabled() -> bool:
    return os.environ.get("TPU_SMALL_ALL_REDUCE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _configured_max_rows() -> int:
    raw = os.environ.get("TPU_SMALL_ALL_REDUCE_MAX_ROWS", "128").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 128


def _configured_min_rows() -> int:
    """Blocks with fewer rows keep XLA (default 0: none). E.g. 10 on 32 cores
    keeps the 9-row attention ARs, where in-graph XLA already ties, on XLA."""
    raw = os.environ.get("TPU_SMALL_ALL_REDUCE_MIN_ROWS", "0").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def allow_32_cores() -> bool:
    """Opt-in (default OFF) arming on 32 cores (tpu7x 2x2x4, 16 chips)."""
    return os.environ.get("TPU_SMALL_ALL_REDUCE_ALLOW_32", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _configured_dspark_fp8_wire() -> bool:
    """Opt-in (default OFF) clip-free E8M0 dynamic FP8 wire for DSpark drafter
    ``small_all_reduce`` calls (``11x`` ARs per decode cycle at ``T=320..640``).
    Only activates when ``FP8_WIRE_MODE`` is dynamic (``all_dyn`` / ``routed_dyn``);
    never uses static-scale FP8 wire on DSpark."""
    return os.environ.get("TPU_DSPARK_SMALL_AR_FP8_WIRE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _configured_form_16() -> str:
    raw = os.environ.get("TPU_SMALL_ALL_REDUCE_FORM_16", "").strip().lower()
    if not raw:
        return all_reduce.FORM_16
    if raw not in all_reduce.FORMS_16:
        raise ValueError(
            f"TPU_SMALL_ALL_REDUCE_FORM_16={raw!r} must be one of "
            f"{all_reduce.FORMS_16}"
        )
    return raw


def _configured_fp8_wire_mode() -> str:
    """Opt-in cross-chip FP8 wire mode for hier_3stage (default 'off').

    - ``off`` / ``0``     : disabled (strictly 0-ULP BF16 everywhere).
    - ``routed``          : static FP8 ONLY inside ``all_reduce_routed()``.
    - ``routed_dyn``      : in-band E8M0 dynamic FP8 ONLY inside ``all_reduce_routed()``.
    - ``all``             : static FP8 for all backbone ``hier_3stage`` ARs at
                            ``rows >= FP8_WIRE_MIN_ROWS`` (excludes DSpark).
    - ``all_dyn`` / ``dyn``: in-band E8M0 dynamic FP8 for all backbone
                            ``hier_3stage`` ARs (safe for ``wo``, ``dense``,
                            and ``routed``; excludes DSpark drafter ARs).
    """
    raw = os.environ.get("TPU_SMALL_ALL_REDUCE_HIER3_FP8_WIRE", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw in ("routed", "moe", "moe_routed"):
        return "routed"
    if raw in ("routed_dyn", "moe_dyn"):
        return "routed_dyn"
    if raw in ("all_dyn", "dynamic", "dyn"):
        return "all_dyn"
    if raw in ("1", "true", "yes", "on", "all"):
        return "all"
    raise ValueError(
        f"TPU_SMALL_ALL_REDUCE_HIER3_FP8_WIRE={raw!r} must be one of "
        "('0', 'off', 'routed', 'routed_dyn', 'all', 'all_dyn')"
    )


def _configured_fp8_wire_min_rows() -> int:
    """Minimum row count for cross-chip FP8 wire (default 128 so accuracy at
    T=144 exercises the exact FP8 kernel during validation)."""
    raw = os.environ.get("TPU_SMALL_ALL_REDUCE_HIER3_FP8_MIN_ROWS", "128").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 128


def _configured_form_32() -> str:
    raw = os.environ.get("TPU_SMALL_ALL_REDUCE_FORM_32", "").strip().lower()
    if not raw:
        return all_reduce.FORM_32
    if raw not in all_reduce.FORMS_32:
        raise ValueError(
            f"TPU_SMALL_ALL_REDUCE_FORM_32={raw!r} must be one of "
            f"{all_reduce.FORMS_32}"
        )
    return raw


def _planes_are_contiguous(mesh, plane_chips: int = 4) -> bool:
    """Return True if every 2*plane_chips-core slice sits on one constant Z plane
    and matches (x, y) across Z planes (guaranteed on 2x2x2 with DCP=1/PCP=1,
    false under DCP=2 rank-ordered meshes)."""
    try:
        devs = list(mesh.devices.flat)
    except Exception:
        return False
    stride = 2 * plane_chips
    if not devs or len(devs) % stride != 0 or len(devs) // stride < 2:
        return False
    try:
        coords = [tuple(getattr(d, "coords")) for d in devs]
    except Exception:
        # Abstract devices from torch.tpu.pallas.get_pallas_mesh() expose .id
        # (not .coords). When DCP=1 and PCP=1, ep_mesh guarantees ascending
        # device IDs [0..N-1] correspond to contiguous Z planes on 2x2x2.
        try:
            ids = [int(getattr(d, "id")) for d in devs]
        except Exception:
            return False
        if ids != list(range(len(ids))):
            return False
        try:
            from vllm_torchtpu.distributed.dcp import get_dcp_world_size
            from vllm_torchtpu.distributed.pcp import get_pcp_world_size

            return get_dcp_world_size() == 1 and get_pcp_world_size() == 1
        except Exception:
            return False
    if len(coords[0]) < 3:
        return False
    num_planes = len(coords) // stride
    base_xy = [c[:2] for c in coords[:stride]]
    for p in range(num_planes):
        sl = coords[p * stride : (p + 1) * stride]
        if len({c[2] for c in sl}) != 1:
            return False
        if [c[:2] for c in sl] != base_xy:
            return False
    return True


def _log_chip_pairs(mesh) -> None:
    """Best-effort check that mesh indices (2k, 2k+1) share a chip, which the
    hierarchical forms assume for speed (never for correctness)."""
    try:
        devs = list(mesh.devices.flat)
        coords = [tuple(getattr(d, "coords")) for d in devs]
    except Exception:  # abstract devices may not expose coords
        logger.info("Small all-reduce: mesh devices expose no coords; skipped.")
        return
    split = [k for k in range(0, len(coords) - 1, 2) if coords[k] != coords[k + 1]]
    if split:
        logger.warning(
            "Small all-reduce: mesh index pairs %s are not on one chip; the "
            "intra-chip stages will cross ICI (still correct, slower).",
            split,
        )


@contextlib.contextmanager
def force_small_all_reduce(enabled: bool = True):
    global _FORCE_SMALL_AR
    prev = _FORCE_SMALL_AR
    _FORCE_SMALL_AR = bool(enabled)
    try:
        yield
    finally:
        _FORCE_SMALL_AR = prev


@contextlib.contextmanager
def allow_small_all_reduce(max_rows: int | None = None):
    """Allow ``all_reduce_or`` to fire inside compiled graphs outside
    ``shape_variants`` warmup (e.g., DSpark draft forward & sharded ``fc``),
    while still respecting ``MIN_ROWS`` and ``min(MAX_ROWS, max_rows)``."""
    global _ALLOW_OUTSIDE_WARMUP, _OVERRIDE_MAX_ROWS
    prev_allow = _ALLOW_OUTSIDE_WARMUP
    prev_cap = _OVERRIDE_MAX_ROWS
    _ALLOW_OUTSIDE_WARMUP = True
    _OVERRIDE_MAX_ROWS = max_rows
    try:
        yield
    finally:
        _ALLOW_OUTSIDE_WARMUP = prev_allow
        _OVERRIDE_MAX_ROWS = prev_cap


def reset() -> None:
    """Drop cached op/rank state when a communicator is torn down."""
    global _AR_OP, _AR_FP8_OP, _RANK, _CORES, _MESH_RANKS, _MESH_TO_PHYS_CHIP, _CUBE3D_16_VALID
    global FP8_WIRE_MODE, FP8_WIRE_MIN_ROWS, DSPARK_FP8_WIRE, MAX_ROWS, MIN_ROWS
    _AR_OP = None
    _AR_FP8_OP = None
    _RANK = None
    _CORES = 0
    _MESH_RANKS = ()
    _MESH_TO_PHYS_CHIP = None
    _CUBE3D_16_VALID = False
    FP8_WIRE_MODE = "off"
    FP8_WIRE_MIN_ROWS = 128
    DSPARK_FP8_WIRE = False
    MAX_ROWS = 128
    MIN_ROWS = 0
    all_reduce.FORM_16 = "hier_2stage"
    all_reduce.FORM_32 = "hier_2stage"


def _resolve_mesh_to_phys_chip_16(mesh) -> tuple[bool, tuple[int, ...] | None]:
    """Validate 16-core TPU7x 2x2x2 chip pairing and return ``(valid, m2p)``."""
    try:
        from vllm_torchtpu.distributed.chip_topology import get_chip_topology
        from vllm_torchtpu.kernels.collectives.hierrs_tc.wrapper import (
            mesh_to_phys_chip_from_device_ids,
        )

        topo = get_chip_topology()
        if topo is not None and not (topo.num_chips == 8 and topo.cores_per_chip == 2):
            return False, None
        ids = tuple(int(d.id) for d in mesh.devices.flat)
        if len(ids) != 16:
            return False, None
        m2p = mesh_to_phys_chip_from_device_ids(ids)
        return True, m2p
    except Exception as exc:
        logger.warning("ERGO_SMALL_AR_CUBE3D_16 topology check failed (%s).", exc)
        return False, None


def _build_all_reduce(
    mesh,
    *,
    fp8_wire: bool = False,
    fp8_dynamic: bool = False,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    allow_cube3d: bool = False,
):
    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)
    dyn = bool(fp8_wire and fp8_dynamic)

    def body(block, rank):
        if block.shape[0] > MAX_ROWS:
            return jax.lax.psum(block, axis_name=EP_AXIS_NAME)
        use_c3d = (
            allow_cube3d
            and n == 16
            and all_reduce.FORM_16 in ("hier_3stage", "cube3d", "auto")
            and all_reduce.can_use_cube3d_16(
                block.shape[0],
                block.shape[1],
                num_cores=n,
                use_fp8_wire=fp8_wire,
                fp8_dynamic=dyn,
            )
        )
        form = "cube3d" if use_c3d else None
        return all_reduce.small_all_reduce(
            block,
            num_cores=n,
            axis=EP_AXIS_NAME,
            rank=rank,
            form=form,
            use_fp8_wire=fp8_wire,
            fp8_dynamic=dyn,
            mesh_to_phys_chip=mesh_to_phys_chip if use_c3d else None,
            allow_cube3d=use_c3d,
        )

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )(x, rank)

    def fake(x, rank):
        return torch.empty_like(x)

    c3d_suffix = "_cube3d" if allow_cube3d else ""
    if dyn:
        op_name = f"pallas::small_all_reduce_fp8_dyn{c3d_suffix}"
    elif fp8_wire:
        op_name = f"pallas::small_all_reduce_fp8{c3d_suffix}"
    else:
        op_name = f"pallas::small_all_reduce{c3d_suffix}"
    return sharded_jax_op(
        op_name,
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
        fake=fake,
    )


def prebuild() -> bool:
    """Build the Pallas small all-reduce op outside traced regions.

    No-op unless ``TPU_SMALL_ALL_REDUCE=1``. Only arms when the EP mesh equals
    the TP group and has ``num_cores in (8, 16)`` (tpu7x 4c/8c), or 32 cores
    (tpu7x 2x2x4) with ``TPU_SMALL_ALL_REDUCE_ALLOW_32=1`` (form chosen by
    ``TPU_SMALL_ALL_REDUCE_FORM_32``, default hier_2stage), so other
    topologies safely keep XLA all-reduce.
    """
    global _AR_OP, _AR_FP8_OP, _RANK, _CORES, _MESH_RANKS, _MESH_TO_PHYS_CHIP, _CUBE3D_16_VALID
    global MAX_ROWS, MIN_ROWS, FP8_WIRE_MODE, FP8_WIRE_MIN_ROWS, DSPARK_FP8_WIRE
    if not is_enabled():
        return False
    if _AR_OP is not None:
        return True
    MAX_ROWS = _configured_max_rows()
    MIN_ROWS = _configured_min_rows()
    FP8_WIRE_MODE = _configured_fp8_wire_mode()
    FP8_WIRE_MIN_ROWS = _configured_fp8_wire_min_rows()
    DSPARK_FP8_WIRE = _configured_dspark_fp8_wire()
    mesh = build_ep_mesh()
    if mesh is None:
        logger.warning("TPU_SMALL_ALL_REDUCE=1 skipped: no EP mesh available.")
        return False
    from vllm.distributed.parallel_state import get_tp_group

    cores = mesh.shape[EP_AXIS_NAME]
    ep_ranks = tuple(int(r) for r in get_ep_group().ranks)
    tp_ranks = tuple(int(r) for r in get_tp_group().ranks)
    if tp_ranks != ep_ranks:
        logger.info(
            "TPU_SMALL_ALL_REDUCE=1 skipped: TP group (%d) != EP mesh (%d).",
            len(tp_ranks),
            len(ep_ranks),
        )
        return False
    if cores == 32 and allow_32_cores():
        all_reduce.FORM_32 = _configured_form_32()
        _log_chip_pairs(mesh)
    elif cores == 16:
        form_16 = _configured_form_16()
        if form_16 == "auto" and not _planes_are_contiguous(
            mesh, all_reduce.PLANE_CHIPS
        ):
            logger.info(
                "TPU_SMALL_ALL_REDUCE_FORM_16=auto: mesh is not Z-plane "
                "contiguous (e.g. DCP>1); keeping hier_2stage."
            )
            form_16 = "hier_2stage"
        want_cube3d = (
            form_16 in ("hier_3stage", "cube3d", "auto")
            and ((form_16 == "cube3d") or all_reduce.cube3d_16_enabled())
        )
        if want_cube3d:
            cube3d_ok, m2p = _resolve_mesh_to_phys_chip_16(mesh)
            _CUBE3D_16_VALID = cube3d_ok
            _MESH_TO_PHYS_CHIP = m2p if cube3d_ok else None
            if not cube3d_ok and form_16 == "cube3d":
                logger.warning(
                    "TPU_SMALL_ALL_REDUCE_FORM_16=cube3d skipped (invalid 2x2x2 "
                    "chip-paired mesh); falling back to hier_3stage."
                )
                form_16 = "hier_3stage"
        else:
            _CUBE3D_16_VALID = False
            _MESH_TO_PHYS_CHIP = None
        all_reduce.FORM_16 = form_16
        _log_chip_pairs(mesh)
    elif cores != 8:
        logger.info(
            "TPU_SMALL_ALL_REDUCE=1 skipped: optimized for 8c/16c TPU v7x "
            "(got %d cores; 32 needs TPU_SMALL_ALL_REDUCE_ALLOW_32=1).",
            cores,
        )
        return False

    _CORES = cores
    _MESH_RANKS = ep_ranks
    _RANK = torch.tensor([ep_mesh_index()], dtype=torch.int32, device="tpu")
    use_cube3d = bool(cores == 16 and _CUBE3D_16_VALID)
    _AR_OP = _build_all_reduce(
        mesh,
        fp8_wire=False,
        mesh_to_phys_chip=_MESH_TO_PHYS_CHIP,
        allow_cube3d=use_cube3d,
    )
    _AR_FP8_OP = (
        _build_all_reduce(
            mesh,
            fp8_wire=True,
            fp8_dynamic=FP8_WIRE_MODE in ("routed_dyn", "all_dyn"),
            mesh_to_phys_chip=_MESH_TO_PHYS_CHIP,
            allow_cube3d=use_cube3d,
        )
        if FP8_WIRE_MODE != "off" and cores in (16, 32)
        else None
    )
    logger.info(
        "Small collectives armed | cores=%d | rows=[%d, %d] | one_shot_max_bytes=%d"
        " | form_16=%s | cube3d_16=%s (m2p=%s) | form_32=%s | fp8_wire=%s (min_rows=%d, dspark_e8m0=%s)",
        _CORES,
        MIN_ROWS,
        MAX_ROWS,
        all_reduce.ONE_SHOT_MAX_BYTES,
        all_reduce.FORM_16 if cores == 16 else "-",
        use_cube3d,
        _MESH_TO_PHYS_CHIP,
        all_reduce.FORM_32 if cores == 32 else "-",
        FP8_WIRE_MODE if _AR_FP8_OP is not None else "off",
        FP8_WIRE_MIN_ROWS,
        DSPARK_FP8_WIRE and FP8_WIRE_MODE in ("all_dyn", "routed_dyn"),
    )
    return True


def _in_warmup() -> bool:
    return shape_variants.aot_cache_tag() is not None


def _fits(
    x: torch.Tensor, width_multiple: int, *, allow_forced: bool = False
) -> bool:
    return (
        torch.compiler.is_compiling()
        and (
            _in_warmup()
            or _ALLOW_OUTSIDE_WARMUP
            or (allow_forced and _FORCE_SMALL_AR)
        )
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.shape[1] % width_multiple == 0
    )


def retain(out: torch.Tensor) -> torch.Tensor:
    """Keep the rank buffer lifted across shape-variant traces at zero runtime
    cost (integer ``v - v`` folds away in XLA, unlike IEEE-754 float ``v - v``)."""
    if _RANK is None or not _in_warmup():
        return out
    value = _RANK[0]
    return out + (value - value).to(out.dtype)


def _should_use_fp8_wire(rows, *, routed: bool = False) -> bool:
    if _AR_FP8_OP is None or FP8_WIRE_MODE == "off":
        return False
    # Never apply static-scale FP8 wire inside DSpark drafter; opt-in clip-free
    # E8M0 dynamic FP8 wire via TPU_DSPARK_SMALL_AR_FP8_WIRE=1 (default off).
    if _ALLOW_OUTSIDE_WARMUP:
        if not (DSPARK_FP8_WIRE and FP8_WIRE_MODE in ("all_dyn", "routed_dyn")):
            return False
    if rows < FP8_WIRE_MIN_ROWS or rows % 16 != 0:
        return False
    if FP8_WIRE_MODE in ("all", "all_dyn"):
        return True
    if _ALLOW_OUTSIDE_WARMUP and DSPARK_FP8_WIRE and FP8_WIRE_MODE == "routed_dyn":
        return True
    return FP8_WIRE_MODE in ("routed", "routed_dyn") and routed


def all_reduce_routed(x: torch.Tensor, ranks=None) -> torch.Tensor | None:
    """Run FP8-wire small_all_reduce for post-RMSNorm routed MoE outputs when
    ``TPU_SMALL_ALL_REDUCE_HIER3_FP8_WIRE`` is ``routed`` or ``all``; else
    return ``None`` so the caller falls through to standard TP all-reduce.

    Dynamo-safe (zero global state mutation inside traced graphs) and strictly
    separated from ``packed_ar`` (``torch.cat([routed, shared])``) and DSpark.
    """
    if _AR_FP8_OP is None or FP8_WIRE_MODE == "off":
        return None
    if ranks is not None and tuple(ranks) != _MESH_RANKS:
        return None
    if not _fits(x, _CORES * LANES, allow_forced=True):
        return None
    eff_max = (
        min(MAX_ROWS, _OVERRIDE_MAX_ROWS)
        if _OVERRIDE_MAX_ROWS is not None
        else MAX_ROWS
    )
    if (_FORCE_SMALL_AR or MIN_ROWS <= x.shape[0] <= eff_max) and _should_use_fp8_wire(
        x.shape[0], routed=True
    ):
        return _AR_FP8_OP(x, _RANK)
    return None


def all_reduce_or(x: torch.Tensor, ranks, fallback) -> torch.Tensor:
    """Run Pallas small_all_reduce when eligible, else ``fallback(x)``."""
    if _AR_OP is None or tuple(ranks) != _MESH_RANKS:
        return fallback(x)
    if not _fits(x, _CORES * LANES, allow_forced=True):
        return fallback(x)
    eff_max = (
        min(MAX_ROWS, _OVERRIDE_MAX_ROWS)
        if _OVERRIDE_MAX_ROWS is not None
        else MAX_ROWS
    )
    if _FORCE_SMALL_AR or MIN_ROWS <= x.shape[0] <= eff_max:
        if _should_use_fp8_wire(x.shape[0], routed=False):
            assert _AR_FP8_OP is not None
            return _AR_FP8_OP(x, _RANK)
        return _AR_OP(x, _RANK)
    return retain(fallback(x))
