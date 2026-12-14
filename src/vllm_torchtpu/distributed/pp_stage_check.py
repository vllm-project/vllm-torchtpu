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
"""Start-up checks of pipeline stages that hold several devices.

torch_tpu compiles a process group's programs for the group's own devices, so
each pipeline stage launches its collectives while the other stages launch
theirs; when the group's devices are all cores of a box of chips, for that TPU
subslice. Two things have gone wrong there, both only once the stages run
different programs, which warmup does not do:

* A torch_tpu that compiles a subgroup's collectives over the whole world
  stalls: a stage's program waits at XLA's start-of-program barrier for the
  devices of stages that are idle.
* A torch_tpu that builds a subslice without the core dimension of a
  two-core chip fails to compile any program of a group wider than one chip
  ("... is not a supported slice topology").

`check_pipeline_stages` logs where each stage's devices sit, then has stage `s`
run `s + 1` all-reduces on each of its groups, which is the serving pattern,
under a watchdog that dumps every thread's stack and exits on a stall.
"""

from __future__ import annotations

import faulthandler
import os
from collections.abc import Sequence
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# XLA's refusal of a subslice whose per-host bounds lack the core dimension.
_SUBSLICE_ERROR = "is not a supported slice topology"


def parse_topology(value: str | None) -> tuple[int, ...] | None:
    """`TORCH_TPU_TOPOLOGY` as `(x, y, z, cores)`, or None if unusable."""
    if not value:
        return None
    try:
        dims = tuple(int(d) for d in value.split(","))
    except ValueError:
        return None
    if len(dims) == 3:
        dims = (*dims, 1)
    if len(dims) != 4 or min(dims) < 1:
        return None
    return dims


def device_chip(device_id: int, topology: Sequence[int]) -> tuple[int, int, int, int]:
    """`(x, y, z, core)` of a global device id, for logs.

    The id runs over the cores of a chip first, then over the chips in x, y, z
    order.
    """
    x_dim, y_dim, _, cores = topology
    chip, core = divmod(device_id, cores)
    x = chip % x_dim
    y = (chip // x_dim) % y_dim
    z = chip // (x_dim * y_dim)
    return x, y, z, core


def fills_chip_box(device_ids: Sequence[int], topology: Sequence[int]) -> bool:
    """Whether the devices are all cores of a box of chips."""
    chips = [device_chip(d, topology)[:3] for d in device_ids]
    box = 1
    for axis in range(3):
        values = [chip[axis] for chip in chips]
        box *= max(values) - min(values) + 1
    return box * topology[3] == len(set(device_ids))


def describe_devices(device_ids: Sequence[int], topology: Sequence[int] | None) -> str:
    """The devices with their chips, and whether they fill a box of chips."""
    if topology is None:
        return f"devices {list(device_ids)}"
    chips = sorted({device_chip(d, topology)[:3] for d in device_ids})
    shape = "a box of chips" if fills_chip_box(device_ids, topology) else "no box"
    return f"devices {list(device_ids)} on chips {chips} ({shape})"


def probe_rounds(stage: int) -> int:
    """All-reduces stage `stage` runs on each of its groups in the probe."""
    return stage + 1


def _log_stage_devices(stage_size: int, topology: tuple[int, ...] | None) -> None:
    from vllm.distributed.parallel_state import get_pp_group, get_world_group

    from vllm_torchtpu.distributed.mesh_utils import (
        _collect_rank_to_device_id,
        _get_current_global_rank,
        _get_tpu_global_device_id,
    )

    world = get_world_group()
    rank_to_device = _collect_rank_to_device_id(
        world, _get_current_global_rank(), _get_tpu_global_device_id()
    )
    # Stage s holds ranks [s * stage_size, (s + 1) * stage_size) of one engine;
    # a world of several data-parallel engines is not laid out that way.
    stages = get_pp_group().world_size
    if world.rank_in_group != 0 or world.world_size != stage_size * stages:
        return
    for stage in range(stages):
        ranks = range(stage * stage_size, (stage + 1) * stage_size)
        logger.info(
            "Pipeline stage %d: ranks %d-%d, %s",
            stage,
            ranks[0],
            ranks[-1],
            describe_devices([rank_to_device[r] for r in ranks], topology),
        )


def _probe(groups: list[tuple[str, Any]], rounds: int) -> None:
    import torch
    import torch.distributed as dist

    for name, group in groups:
        value = torch.ones(8, dtype=torch.float32, device="tpu")
        for _ in range(rounds):
            dist.all_reduce(value, group=group.device_group)
        expected = float(group.world_size**rounds)
        got = value.cpu()
        if not bool((got == expected).all()):
            raise RuntimeError(
                f"Pipeline stage probe: {rounds} all-reduces on the {name} group "
                f"of {group.world_size} gave {got.tolist()}, not {expected}."
            )


def check_pipeline_stages(parallel_config: Any) -> None:
    """Logs each stage's devices and probes that stages run independently.

    Every rank must call this at the same point of start-up, after the
    model-parallel groups exist: it gathers over the world group.
    """
    from vllm_torchtpu import envs

    stages = parallel_config.pipeline_parallel_size
    stage_size = parallel_config.world_size // stages
    if stages <= 1 or stage_size <= 1:
        return
    topology = parse_topology(os.environ.get("TORCH_TPU_TOPOLOGY"))
    _log_stage_devices(stage_size, topology)

    if parallel_config.tensor_parallel_size <= 1 or not envs.TPU_PP_STAGE_PROBE:
        return
    import torch.distributed as dist
    from vllm.distributed.parallel_state import (
        get_pcp_group,
        get_pp_group,
        get_tp_group,
        get_world_group,
    )

    groups = [("tensor-parallel", get_tp_group())]
    if parallel_config.prefill_context_parallel_size > 1:
        groups.append(("context-parallel", get_pcp_group()))
    stage = get_pp_group().rank_in_group
    rounds = probe_rounds(stage)
    timeout_s = envs.TPU_PP_STAGE_PROBE_TIMEOUT_S
    logger.info(
        "Pipeline stage probe: stage %d runs %d all-reduce(s) on each of its %s "
        "groups. A torch_tpu that cannot launch one stage's collectives while "
        "the other stages idle stalls here; the worker then dumps every "
        "thread's stack and exits after %d s (TPU_PP_STAGE_PROBE_TIMEOUT_S).",
        stage,
        rounds,
        "/".join(name for name, _ in groups),
        timeout_s,
    )
    faulthandler.dump_traceback_later(timeout_s, exit=True)
    try:
        _probe(groups, rounds)
    except RuntimeError as error:
        if _SUBSLICE_ERROR not in str(error):
            raise
        raise RuntimeError(
            "This torch_tpu cannot compile a program for a process group whose "
            "devices are all cores of a box of two-core chips: it builds the "
            "TPU subslice without the core dimension. A pipeline stage that "
            "fills whole hosts is such a group. It needs a torch_tpu with "
            "google-pytorch/torch_tpu 733369db4 (0.3.0 or a nightly from "
            "2026-11-04 on)."
        ) from error
    finally:
        faulthandler.cancel_dump_traceback_later()
    dist.barrier(group=get_world_group().cpu_group)
    logger.info("Pipeline stage probe passed on stage %d.", stage)
