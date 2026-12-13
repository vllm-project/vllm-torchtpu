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
"""Torch bridge for kernels/collectives/tp_all_reduce (TPU_TP_PALLAS_ALL_REDUCE).

Armed, the TP group's `all_reduce` sends every bf16 activation whose last dim
splits into lane-aligned blocks over the TP ranks through one torch op, a
Pallas kernel per call that reduce-scatters and all-gathers in one launch.
Each exported program has a static token count; at counts the kernel does not
take (rows not a multiple of its row tile) the op's body is a psum, so one op
serves every bucket. Other dtypes and shapes keep the group's own all-reduce.

The form follows the flag: "direct" exchanges with every peer in one level,
"grouped" first within groups of ranks whose chips share every coordinate but
the first (one row of the chip grid), then across groups, "nested" first
between the cores of a chip, then between the chips of a row, then across
rows, and "auto" takes direct up to TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS rows
and grouped above.

`arm` runs once at the end of TPUModelRunner.load_model. It is collective
over the TP group: the ranks gather their device coordinates, agree on the
groups, and run the kernel on known inputs at every form and a few row counts
before the first forward is traced. The op's mesh is the world in rank order
(torch_tpu's Pallas mesh), the order every other Pallas kernel of the model
uses, so one compiled module keeps one DeviceAssignment.
"""

import collections
import faulthandler
import os
from typing import Any

import jax
import numpy as np
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas
from vllm.distributed import parallel_state

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.collectives import tp_all_reduce as kernel
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

AXIS = "tp"
# A wrong rank or mesh hangs the self-test's barrier: dump every stack and
# exit instead.
SELFTEST_TIMEOUT_S = 300
SELFTEST_ROWS = (16, 128, 256)

_STATE: dict[str, Any] = {}


def _rank_coords() -> tuple[tuple[int, ...], int, str] | None:
    """This rank's chip coordinates, core on the chip and where they came
    from, or None: the PJRT device's attributes, else the device properties,
    else the global device id under TORCH_TPU_TOPOLOGY ("x,y,z,cores"), with
    ids chip-major and a chip's cores adjacent."""
    sources = []
    try:
        attrs = torch.get_device_module("tpu")._get_local_device_attributes()
        sources.append(("attributes", attrs.get("coords"), attrs.get("core_on_chip")))
    except Exception as error:  # noqa: BLE001 - optional capability probe
        logger.debug("tp_all_reduce: no device attributes (%s)", error)
    try:
        props = torch.tpu.get_device_properties()
        coords = getattr(props, "coords", None)
        core = getattr(props, "core_on_chip", None)
        sources.append(
            (
                "properties",
                coords() if callable(coords) else coords,
                core() if callable(core) else core,
            )
        )
    except Exception as error:  # noqa: BLE001 - optional capability probe
        logger.debug("tp_all_reduce: no device properties (%s)", error)
    for name, coords, core in sources:
        if coords is not None and core is not None:
            return tuple(int(c) for c in coords), int(core), name
    dims = os.environ.get("TORCH_TPU_TOPOLOGY", "")
    try:
        x, y, z, cores = (int(v) for v in dims.split(","))
    except ValueError:
        return None
    from vllm_torchtpu.distributed.mesh_utils import _get_tpu_global_device_id

    device = _get_tpu_global_device_id()
    chip, core = divmod(device, cores)
    return (chip % x, chip // x % y, chip // (x * y)), core, "device id"


def row_groups(seen: list) -> list[list[int]] | None:
    """Ranks grouped by the chip coordinates after the first (one row of the
    chip grid), members ordered by (first coordinate, core); None unless every
    rank reported and the groups have one size and are at least two."""
    if any(s is None for s in seen):
        return None
    rows: dict[tuple, list] = collections.defaultdict(list)
    for rank, (coords, core, *_) in enumerate(seen):
        rows[coords[1:]].append((coords[0], core, rank))
    groups = [[r for *_, r in sorted(rows[key])] for key in sorted(rows)]
    if len(groups) < 2 or len({len(g) for g in groups}) != 1 or len(groups[0]) < 2:
        return None
    return groups


def nested_index(seen: list) -> tuple[list[tuple[int, int, int]], tuple] | None:
    """(core, chip in its row, row) per rank with the level sizes, from the
    same rows as `row_groups`; None unless every row holds the same chips and
    every chip the same cores."""
    groups = row_groups(seen)
    if groups is None:
        return None
    chips = sorted({seen[r][0][0] for r in groups[0]})
    cores = sorted({seen[r][1] for r in groups[0]})
    index = []
    for rank, (coords, core, *_) in enumerate(seen):
        row = next(i for i, g in enumerate(groups) if rank in g)
        if coords[0] not in chips or core not in cores:
            return None
        index.append((cores.index(core), chips.index(coords[0]), row))
    sizes = (len(cores), len(chips), len(groups))
    if len(set(index)) != len(index) or len(index) != sizes[0] * sizes[1] * sizes[2]:
        return None
    return index, sizes


def _levels_for(rows: int) -> kernel.Levels:
    mode = _STATE["mode"]
    if mode == "auto":
        mode = (
            "direct" if rows <= envs.TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS else "grouped"
        )
    return _STATE.get(mode) or _STATE["direct"]


def _build_op(mesh, name: str, choose):
    """A jax_op running the kernel at the levels choose(rows) picks."""
    specs = (P(AXIS), P(AXIS))

    def body(x, rank):
        return kernel.all_reduce(x, rank, choose(x.shape[0]), AXIS)

    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P(AXIS), check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return sharded(
            *(
                jax.device_put(a, NamedSharding(mesh, s))
                for a, s in zip((x, rank), specs)
            )
        )

    # The output specs go in as a one-element tuple: torch_tpu broadcasts a
    # bare spec only when it is a tuple of axis names, and a PartitionSpec is
    # not a tuple in the jax the serving image pins.
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(P(AXIS),),
    )
    op.register_fake(lambda x, *args, **kwargs: torch.empty_like(x))
    return op


def _selftest(mesh, me: int, rank: torch.Tensor, n: int, h: int, device) -> list:
    """This rank's failing (form, rows), each form the flag can pick run on
    its own op over the serving op's mesh and rank operand."""
    failures = []
    forms = [
        (name, _STATE[name]) for name in ("direct", "grouped", "nested") if _STATE[name]
    ]
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for name, levels in forms:
            op = _build_op(
                mesh,
                f"pallas::tp_all_reduce_selftest_{name}",
                lambda rows, lv=levels: lv,
            )
            for m in SELFTEST_ROWS:
                x = kernel.selftest_inputs(n, m, h)
                mine = torch.from_numpy(x[me]).to(torch.bfloat16).to(device)
                out = op(mine, rank).to(torch.float32).cpu().numpy()
                if not np.array_equal(out, x.sum(0)):
                    failures.append((name, m))
    finally:
        faulthandler.cancel_dump_traceback_later()
    return failures


def arm(hidden_size: int, device: torch.device) -> bool:
    """Route the TP group's bf16 all-reduces through the op; collective over
    the TP group. Returns whether it armed."""
    mode = envs.TPU_TP_PALLAS_ALL_REDUCE
    if not mode or _STATE:
        return bool(_STATE)
    tp = parallel_state.get_tp_group()
    n = int(tp.world_size)
    world = int(torch.distributed.get_world_size())
    why = None
    if n < 2:
        why = "the TP group has one rank"
    elif n != world or tuple(int(r) for r in tp.ranks) != tuple(range(world)):
        why = f"the TP group (ranks {list(tp.ranks)}) is not the whole world of {world}"
    elif not kernel.supported(kernel.TILE_ROWS, hidden_size, kernel.direct_levels(n)):
        why = f"hidden size {hidden_size} does not split into {n} lane-aligned blocks"
    if why is not None:
        logger.warning("tp_all_reduce: not armed: %s", why)
        return False

    seen: list = [None] * n
    torch.distributed.all_gather_object(seen, _rank_coords(), group=tp.cpu_group)
    groups = row_groups(seen)
    nested = nested_index(seen)
    candidates = {
        "grouped": kernel.grouped_levels(groups) if groups is not None else None,
        "nested": kernel.indexed_levels(*nested) if nested is not None else None,
    }
    usable = {
        name: lv
        for name, lv in candidates.items()
        if lv is not None and kernel.supported(kernel.TILE_ROWS, hidden_size, lv)
    }
    wanted = {"grouped": ("grouped",), "nested": ("nested",), "auto": ("grouped",)}
    missing = [f for f in wanted.get(mode, ()) if f not in usable]
    if missing:
        logger.warning(
            "tp_all_reduce: no %s levels from the device coordinates %s; those "
            "row counts run direct",
            missing,
            seen,
        )

    from torch_tpu._internal.pallas import get_pallas_mesh

    mesh = get_pallas_mesh(axis_names=(AXIS,))
    me = int(tp.rank_in_group)
    rank = torch.tensor([[me]], dtype=torch.int32, device=device)
    _STATE.update(
        mode=mode,
        direct=kernel.direct_levels(n),
        grouped=usable.get("grouped"),
        nested=usable.get("nested"),
        rank=rank,
        n=n,
    )
    failures = _selftest(mesh, me, rank, n, hidden_size, device)
    every = [None] * n
    torch.distributed.all_gather_object(every, failures, group=tp.cpu_group)
    if any(every):
        _STATE.clear()
        raise RuntimeError(
            "tp_all_reduce: the self-test failed (per rank: failing (form, "
            f"rows)): {every}"
        )
    _STATE["op"] = _build_op(mesh, "pallas::tp_all_reduce", _levels_for)
    original = tp.all_reduce

    def all_reduce(input_: torch.Tensor) -> torch.Tensor:
        out = _maybe_all_reduce(input_)
        return original(input_) if out is None else out

    tp.all_reduce = all_reduce
    logger.info(
        "tp_all_reduce: armed (%s; direct up to %d rows under auto; row groups %s; "
        "nested sizes %s; coordinates from %s)",
        mode,
        envs.TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS,
        groups,
        nested[1] if nested is not None else None,
        sorted({s[2] for s in seen if s is not None}),
    )
    return True


def _maybe_all_reduce(x: torch.Tensor) -> torch.Tensor | None:
    """The op's all-reduce of x, or None where it does not apply."""
    op = _STATE.get("op")
    if op is None or x.dtype != torch.bfloat16 or x.dim() < 2:
        return None
    h = x.shape[-1]
    if not isinstance(h, int) or h % (_STATE["n"] * kernel.LANES):
        return None
    out = op(x.reshape(-1, h), _STATE["rank"])
    return out.reshape(x.shape)
