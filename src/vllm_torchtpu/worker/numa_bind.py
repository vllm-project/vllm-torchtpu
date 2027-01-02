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
"""Bind a TPU worker to the NUMA node its chip is attached to.

The CPU set (sched_setaffinity) and the memory policy (numa_set_preferred)
apply to the calling thread and to threads it starts afterwards, not to threads
that already run. TPUWorker.init_device binds before the TPU runtime starts, so
the runtime's threads inherit both and its host buffers prefer the node's
memory; a thread started earlier in the worker process keeps its placement. The
inherited CPU set is only ever narrowed, so a launcher's reservation (taskset,
numactl, a cgroup) stays in force. On a host with one NUMA node nothing changes
in effect: the node holds every CPU of the inherited set and all of the memory.
"""

import ctypes
import glob
import os

from vllm_torchtpu import tpu_info
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.tpu_info import get_num_chips
from vllm_torchtpu.tpu_vfio import TPU_PCI_VENDOR_ID
from vllm_torchtpu.worker.cpu_pinning import _read, node_cpus

logger = init_logger(__name__)

# The sysfs reader and the node CPU lookup are tpu_cpu_pinning's
# (worker/cpu_pinning.py), and the TPU vendor ID is the one it takes from
# tpu_vfio, so both read the host one way.
_PCI_DEVICES = "/sys/bus/pci/devices"
# PCI class prefix of the TPU accelerator function.
_TPU_CLASS_PREFIX = "0xff00"


def tpu_pci_devices() -> list[str]:
    """PCI addresses of this host's TPU accelerator functions, in PCI address
    order, which need not be libtpu's chip order (chip_pci_address). A tpu7x
    host lists one function per device, 8 in all."""
    devices = []
    for path in glob.glob(os.path.join(_PCI_DEVICES, "*")):
        try:
            vendor = _read(os.path.join(path, "vendor"))
            pci_class = _read(os.path.join(path, "class"))
        except OSError:
            continue
        if vendor == TPU_PCI_VENDOR_ID and pci_class.startswith(_TPU_CLASS_PREFIX):
            devices.append(os.path.basename(path))
    return sorted(devices)


def chip_pci_address(chip: int, devices: list[str]) -> str | None:
    """PCI address of libtpu's chip `chip`; `devices` are tpu_pci_devices().

    libtpu indexes the chips by their /dev/vfio/<group> paths, so on a v6e
    host its index order can differ from the PCI address order (tpu_info.py,
    "Which physical chip a local rank takes"). Where
    tpu_info.get_ordered_chip_ids() orders the chips, chip `chip` is the
    function at the position that order gives it. Where it does not
    (/dev/accel devices, several functions per chip), the chip is taken to be
    the `chip`-th function in PCI address order. None when that order counts
    another number of chips than `devices`.
    """
    order = tpu_info.get_ordered_chip_ids()
    if order is None:
        return devices[chip]
    if len(order) != len(devices):
        return None
    return devices[order.index(chip)]


def host_tpu_device_count(num_chips: int) -> int:
    """This host's TPU devices: the platform's device count
    (TpuPlatform.device_count), but at least one per TPU PCI function, since
    a tpu7x host lists one function per device. A host whose functions each
    hold several devices reports more devices than functions."""
    try:
        count = get_num_chips()
    except OSError:
        count = 0
    return max(count, num_chips)


def chip_for_local_rank(
    local_rank: int, local_ranks: int, num_chips: int, num_devices: int
) -> int | None:
    """The chip (TPU PCI function) a host-local rank runs on: rank r runs on
    the host's r-th device, and the devices are spread evenly over the chips
    (8 devices on 4 chips -> 0,0,1,1,2,2,3,3). None unless the host's ranks
    run one on each of its `num_devices` devices: ranks on part of a host are
    left alone. None also if the devices do not divide over the chips."""
    if (
        num_chips <= 0
        or local_ranks != num_devices
        or num_devices % num_chips
        or not 0 <= local_rank < local_ranks
    ):
        return None
    return local_rank // (num_devices // num_chips)


def pci_numa_node(device: str) -> int | None:
    """NUMA node of a PCI device, None if sysfs does not say."""
    try:
        node = int(_read(os.path.join(_PCI_DEVICES, device, "numa_node")))
    except OSError:
        return None
    return node if node >= 0 else None


def _prefer_node_memory(node: int) -> str:
    """Prefer NUMA node `node`'s memory for the calling thread's allocations
    through libnuma, and say what the memory policy is now. libnuma requires
    numa_available() to be called first and to not return -1 before any other
    call; without the library, or where it returns -1, the policy is left as
    it was."""
    try:
        libnuma = ctypes.CDLL("libnuma.so.1")
    except OSError:
        return "memory policy unchanged (libnuma unavailable)"
    if libnuma.numa_available() == -1:
        return "memory policy unchanged (libnuma reports no NUMA support)"
    libnuma.numa_set_preferred(ctypes.c_int(node))
    return "memory preferred there"


def bind_to_chip_numa_node(device: int, local_ranks: int) -> None:
    """Narrow the calling thread's CPU set to its chip's NUMA node and prefer
    the node's memory for its allocations; threads it starts afterwards inherit
    both. `device` is the TPU device this worker opens, by libtpu's index, and
    `local_ranks` the number of the host's workers. A failure before the CPU
    set is narrowed is logged and leaves placement unchanged. Without libnuma,
    or where libnuma reports no NUMA support, the CPU set is still narrowed and
    only the memory policy is left as it was, which the log line says."""
    devices = tpu_pci_devices()
    num_devices = host_tpu_device_count(len(devices))
    chip = chip_for_local_rank(device, local_ranks, len(devices), num_devices)
    if chip is None:
        logger.info(
            "NUMA bind: device %d among %d host workers does not map onto "
            "%d TPU devices on %d TPU chips; placement unchanged",
            device,
            local_ranks,
            num_devices,
            len(devices),
        )
        return
    address = chip_pci_address(chip, devices)
    if address is None:
        logger.info(
            "NUMA bind: libtpu's chip order does not cover chip %d of %d TPU "
            "PCI functions; placement unchanged",
            chip,
            len(devices),
        )
        return
    node = pci_numa_node(address)
    if node is None:
        logger.info(
            "NUMA bind: chip %d (%s) has no NUMA node; placement unchanged",
            chip,
            address,
        )
        return
    try:
        inherited = os.sched_getaffinity(0)
        cpus = node_cpus(node) & inherited
        if cpus:
            os.sched_setaffinity(0, cpus)
        else:
            # The launcher left no CPU on this node: keep its set and let only
            # the memory policy follow the chip.
            logger.info(
                "NUMA bind: chip %d (%s) node %d shares no CPU with the "
                "inherited set of %d; CPU set unchanged",
                chip,
                address,
                node,
                len(inherited),
            )
            cpus = inherited
    except (OSError, ValueError) as e:
        logger.warning(
            "NUMA bind: chip %d (%s) node %d: CPU set not applied (%s)",
            chip,
            address,
            node,
            e,
        )
        return
    memory = _prefer_node_memory(node)
    logger.info(
        "NUMA bind: chip %d (%s) -> node %d, %d CPUs, %s",
        chip,
        address,
        node,
        len(cpus),
        memory,
    )
