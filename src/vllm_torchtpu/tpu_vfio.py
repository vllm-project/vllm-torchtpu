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
"""Pure-Python VFIO / sysfs TPU device and generation detection.

Kept free of ``torch``, ``jax``, and ``requests`` imports so both
``env_override.py`` (before ``libtpu`` loads) and ``tpu_info.py`` can share the
same hardware detection without claiming a TPU device.
"""

import os
import stat
from collections.abc import Callable, Iterator
from enum import StrEnum

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

TPU_PCI_VENDOR_ID = "0x1ae0"

# Google TPU PCI device IDs mapped to canonical accelerator prefixes (matching
# public generations in jax/_src/hardware_utils.py; omits 0x0056 / plc which
# has no public name and falls through to the unknown-Google legacy fallback).
TPU_PCI_DEVICE_ID_TO_TYPE: dict[str, str] = {
    "0x0027": "v3",
    "0x005e": "v4",
    "0x0062": "v5p",
    "0x0063": "v5litepod",
    "0x006f": "v6e",
    "0x0076": "tpu7x",
    "0x007c": "tpu8t",
    "0x0083": "tpu8i",
}

# Bare-metal-verified SR-IOV application VF counts per physical function
# (virtfn0 .. virtfn{k-1}) when host sysfs exposes ``physfn`` alongside ICI
# management VFs. Only 0x0076 (TPU7x) is bare-metal verified here. GCE/GKE
# guest VMs pass through VFs without ``physfn`` in guest sysfs, so every VF
# there is counted. A VF under a ``physfn`` whose device ID has no entry is
# also counted, as ``TPU_COMPUTE_UNVERIFIED_VF``.
TPU_VFIO_MAX_APP_VFS_PER_PF: dict[str, int] = {
    "0x0076": 2,
}


class _VfioGroupKind(StrEnum):
    SYSFS_UNREADABLE = "sysfs_unreadable"
    TPU_COMPUTE = "tpu_compute"
    TPU_COMPUTE_UNVERIFIED_VF = "tpu_compute_unverified_vf"
    TPU_EXCLUDED = "tpu_excluded"
    UNKNOWN_GOOGLE = "unknown_google"
    NON_GOOGLE = "non_google"


_TPU_COMPUTE_KINDS = (
    _VfioGroupKind.TPU_COMPUTE,
    _VfioGroupKind.TPU_COMPUTE_UNVERIFIED_VF,
)


def _classify_tpu_pci_function(
    dev_dir: str, bdf: str, device_id: str
) -> _VfioGroupKind:
    """Classify one PCI function that has a recognized TPU device ID.

    Excludes a physical function that has virtual functions and, for a device
    ID with a verified application VF count, the management VFs past that
    count.
    """
    if os.path.exists(os.path.join(dev_dir, "virtfn0")):
        return _VfioGroupKind.TPU_EXCLUDED
    physfn_dir = os.path.join(dev_dir, "physfn")
    if not os.path.exists(physfn_dir):
        return _VfioGroupKind.TPU_COMPUTE
    max_app_vfs = TPU_VFIO_MAX_APP_VFS_PER_PF.get(device_id)
    if max_app_vfs is None:
        return _VfioGroupKind.TPU_COMPUTE_UNVERIFIED_VF
    for vf_idx in range(max_app_vfs):
        try:
            target = os.readlink(os.path.join(physfn_dir, f"virtfn{vf_idx}"))
        except OSError:
            continue
        if os.path.basename(target) == bdf:
            return _VfioGroupKind.TPU_COMPUTE
    return _VfioGroupKind.TPU_EXCLUDED


def _classify_sysfs_iommu_group(group: int) -> tuple[_VfioGroupKind, str | None]:
    """Inspect ``/sys/kernel/iommu_groups/<group>/devices`` without opening VFIO."""
    kind, device_id, _ = _classify_sysfs_iommu_group_function(group)
    return kind, device_id


def _classify_sysfs_iommu_group_function(
    group: int,
) -> tuple[_VfioGroupKind, str | None, str | None]:
    """``_classify_sysfs_iommu_group`` plus the PCI address of the function that
    makes the group a TPU compute one (None for every other kind)."""
    sysfs_root = f"/sys/kernel/iommu_groups/{group}/devices"
    try:
        devices = os.listdir(sysfs_root)
    except OSError:
        return _VfioGroupKind.SYSFS_UNREADABLE, None, None

    saw_readable = False
    saw_excluded_tpu = False
    unknown_google_id: str | None = None
    for bdf in devices:
        dev_dir = os.path.join(sysfs_root, bdf)
        try:
            with open(os.path.join(dev_dir, "vendor"), encoding="ascii") as vf:
                vendor = vf.read().strip().lower()
            saw_readable = True
            if vendor != TPU_PCI_VENDOR_ID:
                continue
            with open(os.path.join(dev_dir, "device"), encoding="ascii") as df:
                device_id = df.read().strip().lower()
        except (OSError, UnicodeDecodeError):
            continue

        if device_id in TPU_PCI_DEVICE_ID_TO_TYPE:
            function_kind = _classify_tpu_pci_function(dev_dir, bdf, device_id)
            if function_kind is not _VfioGroupKind.TPU_EXCLUDED:
                return function_kind, device_id, bdf
            saw_excluded_tpu = True
        elif unknown_google_id is None:
            unknown_google_id = device_id

    if saw_excluded_tpu:
        return _VfioGroupKind.TPU_EXCLUDED, None, None
    if unknown_google_id is not None:
        return _VfioGroupKind.UNKNOWN_GOOGLE, unknown_google_id, None
    if saw_readable:
        return _VfioGroupKind.NON_GOOGLE, None, None
    return _VfioGroupKind.SYSFS_UNREADABLE, None, None


def _is_accessible_vfio_char_device(group: int) -> bool:
    vfio_path = f"/dev/vfio/{group}"
    try:
        if not stat.S_ISCHR(os.stat(vfio_path).st_mode):
            return False
    except OSError:
        return False
    return os.access(vfio_path, os.R_OK | os.W_OK)


def _iter_accessible_vfio_groups() -> Iterator[
    tuple[int, _VfioGroupKind, str | None, str | None]
]:
    """Yield (group, kind, device ID, PCI address) for each accessible VFIO group.

    The groups are the numeric ``/dev/vfio/<group>`` char devices the current
    process can read and write, in group number order. The device ID and the
    PCI address are as ``_classify_sysfs_iommu_group_function`` returns them.
    Raises ``OSError`` when ``/dev/vfio`` cannot be listed.
    """
    vfio_entries = os.listdir("/dev/vfio")
    for group in sorted(int(entry) for entry in vfio_entries if entry.isdigit()):
        if _is_accessible_vfio_char_device(group):
            yield (group, *_classify_sysfs_iommu_group_function(group))


def detect_vfio_tpu_type() -> str | None:
    """Infer TPU accelerator prefix from IOMMU sysfs without VFIO R/W access.

    Checks the groups bound to VFIO first and then every IOMMU group, so a
    host whose ``/dev/vfio`` is missing or holds no TPU compute group is still
    detected. Must not log: ``env_override`` calls this before ``libtpu`` may
    load, and this package's logger imports ``vllm`` on first use.
    """
    for groups_dir in ("/dev/vfio", "/sys/kernel/iommu_groups"):
        try:
            entries = os.listdir(groups_dir)
        except OSError:
            continue
        for group in sorted(int(entry) for entry in entries if entry.isdigit()):
            kind, device_id = _classify_sysfs_iommu_group(group)
            if kind in _TPU_COMPUTE_KINDS and device_id is not None:
                return TPU_PCI_DEVICE_ID_TO_TYPE.get(device_id)
    return None


def resolve_tpu_type(
    fetch_metadata: Callable[[], str | None],
) -> str | None:
    """Resolve the TPU accelerator type in canonical order.

    Checks ``TPU_ACCELERATOR_TYPE``, then local VFIO/IOMMU sysfs, then
    ``fetch_metadata`` (for GCE metadata). Empty or whitespace-only values are
    treated as unset. Must not log: ``env_override`` calls this before
    ``libtpu`` may load, and this package's logger imports ``vllm`` on first
    use.
    """
    tpu_type = (envs.TPU_ACCELERATOR_TYPE or "").strip()
    if tpu_type:
        return tpu_type
    tpu_type = detect_vfio_tpu_type()
    if tpu_type:
        return tpu_type
    return (fetch_metadata() or "").strip() or None


def list_vfio_tpu_compute_functions() -> tuple[list[tuple[int, str]], list[int]]:
    """The accessible TPU compute VFIO groups, and the unreadable ones.

    The first list is the (VFIO group, PCI address) of each group
    ``count_vfio_tpu_chips`` counts as a TPU compute device, from the same walk
    (``_iter_accessible_vfio_groups``), in group number order. It is empty when
    there is none, including the hosts where that count falls back to the
    number of accessible VFIO groups.

    The second list is the accessible groups whose sysfs entry cannot be read.
    Any of them may be a TPU compute group, so the first list is known to be
    complete only when the second is empty.
    """
    try:
        groups = list(_iter_accessible_vfio_groups())
    except OSError:
        return [], []
    functions: list[tuple[int, str]] = []
    unreadable: list[int] = []
    for group, kind, _, bdf in groups:
        if kind is _VfioGroupKind.SYSFS_UNREADABLE:
            unreadable.append(group)
        elif kind in _TPU_COMPUTE_KINDS and bdf is not None:
            functions.append((group, bdf))
    return functions, unreadable


def count_vfio_tpu_chips() -> int:
    """Count accessible local TPU compute VFIO groups.

    Returns 0 when no numeric ``/dev/vfio/<group>`` is readable/writable by the
    current process. Falls back to the accessible numeric VFIO count when IOMMU
    sysfs metadata is hidden/unreadable or exposes only unrecognized Google PCI
    device IDs. Warns once when the count includes SR-IOV VFs whose device ID
    has no verified application VF count.
    """
    try:
        groups = list(_iter_accessible_vfio_groups())
    except FileNotFoundError as e:
        logger.warning("Failed to detect number of TPUs: %s", e)
        return 0

    accessible_count = len(groups)
    sysfs_readable_count = 0
    tpu_compute_count = 0
    tpu_excluded_count = 0
    unknown_google_ids: set[str] = set()
    unverified_vf_ids: set[str] = set()

    for _, kind, device_id, _ in groups:
        if kind is _VfioGroupKind.SYSFS_UNREADABLE:
            continue
        sysfs_readable_count += 1
        if kind in _TPU_COMPUTE_KINDS:
            tpu_compute_count += 1
            if (
                kind is _VfioGroupKind.TPU_COMPUTE_UNVERIFIED_VF
                and device_id is not None
            ):
                unverified_vf_ids.add(device_id)
        elif kind is _VfioGroupKind.TPU_EXCLUDED:
            tpu_excluded_count += 1
        elif kind is _VfioGroupKind.UNKNOWN_GOOGLE and device_id is not None:
            unknown_google_ids.add(device_id)

    if accessible_count == 0:
        return 0
    if sysfs_readable_count == 0:
        return accessible_count
    # The warnings below use scope="process". The default scope imports
    # vllm.distributed.parallel_state, and this function also runs while vLLM
    # resolves its platform (_log_tpu_info), when that import either fails or
    # resolves the platform a second time.
    if tpu_compute_count > 0:
        if unverified_vf_ids:
            logger.warning_once(
                "tpu_vfio | TPU PCI device ID(s) %s have no verified SR-IOV "
                "application VF count; counting each of their virtual "
                "functions as a TPU compute device.",
                ", ".join(sorted(unverified_vf_ids)),
                scope="process",
            )
        return tpu_compute_count
    if unknown_google_ids and tpu_excluded_count == 0:
        logger.warning_once(
            "tpu_vfio | Found accessible Google PCI device(s) %s with no "
            "recognized TPU compute device ID; falling back to legacy VFIO "
            "count %d.",
            ", ".join(sorted(unknown_google_ids)),
            accessible_count,
            scope="process",
        )
        return accessible_count
    return 0
