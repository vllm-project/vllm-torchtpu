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
"""Options of the TPU worker, from ``additional_config["tpu_worker"]``.

    --additional-config '{"tpu_worker": {"numa_bind": true}}'

Every option defaults to off, which leaves the worker where its launcher put
it. The options only place the worker process on the host and never change a
compiled program, so the section stays out of the compile-cache key
(``HASH_IGNORED_ADDITIONAL_CONFIG_KEYS``). Parse once at init with :func:`get`.
"""

from dataclasses import dataclass
from typing import Any

from vllm_torchtpu import config_section
from vllm_torchtpu.worker import cpu_pinning

SECTION = "tpu_worker"


@dataclass(frozen=True)
class WorkerOptions:
    numa_bind: bool = False
    """Before the TPU runtime starts, narrow each worker's CPU set to the NUMA
    node its chip is attached to and prefer that node's memory (see
    ``vllm_torchtpu.worker.numa_bind``). The node of each TPU device is read
    from sysfs, so no per-host node list is needed. Rank r runs on the host's
    r-th TPU device, so the bind applies only when this engine and its
    host-local DP engines (dense or expert-parallel) run one worker on each
    of the host's devices: the platform's device count, but at least one per
    TPU PCI function. An engine on part of a host is left alone, and so is an
    engine whose ranks are moved to other devices (TPU_LOCAL_RANK_OFFSET,
    DEBUG_TPU_LOCAL_RANK_OFFSET, VLLM_TPU_DEVICE_ORDER, or
    TPU_MULTIHOST_BACKEND=ray, which runs each worker on the chip Ray assigned
    it). The inherited CPU set is only ever narrowed. Cannot be combined with
    vLLM's ``--numa-bind``, which binds the same workers through numactl.

    ``tpu_cpu_pinning`` (``vllm_torchtpu.worker.cpu_pinning``) in its
    ``numa`` mode (or ``true``) also limits each worker to its chip's node,
    but only after warmup, so that compiles use every host CPU, and it finds
    the node from the worker's open VFIO group rather than from the TPU PCI
    functions. With this option on, the worker skips that pinning, as it
    does under ``--numa-bind``, so a model directory that turns
    ``tpu_cpu_pinning`` on by default does not bind its workers twice,
    possibly to two different nodes. It skips it also for a worker this bind
    leaves where it is. The other ``tpu_cpu_pinning`` settings, ``slice`` or
    ``core`` mode, ``engine`` and ``migrate``, are refused together with
    this option at startup (:func:`check`). Off by default."""


def parse(raw: Any) -> WorkerOptions:
    """The ``tpu_worker`` section as options (see ``config_section.parse``)."""
    return config_section.parse(WorkerOptions, SECTION, raw)


def get(vllm_config: Any) -> WorkerOptions:
    """The engine's worker options."""
    return config_section.get(WorkerOptions, SECTION, vllm_config)


def check(vllm_config: Any) -> WorkerOptions:
    """The engine's worker options, refusing ``numa_bind`` together with
    vLLM's ``--numa-bind`` or with a ``tpu_cpu_pinning`` setting that this
    bind would silently drop.

    vLLM's ``--numa-bind`` starts each worker under ``numactl --membind``,
    and this bind would then replace that strict memory policy with a
    preferred one, possibly for another node.

    A bound worker skips ``tpu_cpu_pinning``, so its ``slice`` and ``core``
    modes and ``migrate`` would not run, while EngineCore and the API server
    would still be pinned to cores (``engine``, or ``core`` mode) that the
    bound workers also use. Only ``numa`` mode, whose pinning the bind
    already does, is allowed with it.
    """
    options = get(vllm_config)
    if not options.numa_bind:
        return options
    if vllm_config.parallel_config.numa_bind:
        raise ValueError(
            f"additional_config.{SECTION}.numa_bind and --numa-bind both bind "
            "each TPU worker to a NUMA node; turn one of them off."
        )
    pinning = cpu_pinning.options(vllm_config)
    refused = []
    if pinning.mode in ("slice", "core"):
        refused.append(f"mode={pinning.mode!r}")
    if pinning.engine.strip() not in ("", "off"):
        refused.append(f"engine={pinning.engine.strip()!r}")
    if pinning.migrate:
        refused.append("migrate=true")
    if refused:
        raise ValueError(
            f"additional_config.{SECTION}.numa_bind cannot be combined with "
            f"additional_config.{cpu_pinning.KEY} {', '.join(refused)}: the "
            "bind places each TPU worker on its chip's NUMA node before "
            "warmup, and the worker then skips CPU pinning. Turn numa_bind "
            f"off, or set {cpu_pinning.KEY} to true or to mode 'numa' "
            "without engine and migrate."
        )
    return options
