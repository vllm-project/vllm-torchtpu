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
import functools
import glob
import hashlib
import importlib.util
import os
import re
import socket
from importlib import metadata as importlib_metadata

import requests
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.tpu_vfio import count_vfio_tpu_chips, resolve_tpu_type

logger = init_logger(__name__)

GCE_TPU_ACCELERATOR_ENDPOINT = (
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/"
)
GCE_TPU_HEADERS = {"Metadata-Flavor": "Google"}


def get_tpu_metadata(key: str = "") -> str:
    try:
        accelerator_type_request = requests.get(
            os.path.join(GCE_TPU_ACCELERATOR_ENDPOINT, key),
            headers=GCE_TPU_HEADERS,
        )
        if (
            accelerator_type_request.status_code == 200
            and accelerator_type_request.text
        ):
            return accelerator_type_request.text
        else:
            logger.error(
                "Unable to poll TPU GCE Metadata. Got status code: %s and content: %s",
                accelerator_type_request.status_code,
                accelerator_type_request.text,
            )
    except requests.RequestException as e:
        logger.error("Unable to poll the TPU GCE Metadata: %s", e)
    return None


def get_tpu_type() -> str | None:
    return resolve_tpu_type(lambda: get_tpu_metadata(key="accelerator-type"))


def parse_chip_version(accelerator_type: str) -> pltpu.ChipVersion:
    """The chip an accelerator type names ("tpu7x-8", "v6e").

    Raises ValueError for a type that names no chip. For a caller that must
    not guess the chip; `get_chip_version` falls back to TPU7x instead.
    """
    # ChipVersion's values are bare chip names ("7x", "v6e"); accelerator types
    # add a chip-count suffix and sometimes a "tpu" prefix ("tpu7x", "v6e-8").
    name = accelerator_type.strip().lower().split("-")[0].removeprefix("tpu")
    # v5litepod and v7x are the only two that still differ after stripping.
    name = {"v5litepod": "v5e", "v7x": "7x"}.get(name, name)
    try:
        return pltpu.ChipVersion(name)
    except ValueError:
        raise ValueError(
            f"Unrecognized TPU accelerator type {accelerator_type!r}"
        ) from None


@functools.cache
def get_chip_version(accelerator_type: str | None = None) -> pltpu.ChipVersion:
    """Resolves the TPU chip version without initializing a TPU client.

    `pltpu.get_tpu_info()` would initialize PJRT and claim the chips, so
    host-side callers (the scheduler, KV offloading connectors) resolve the
    chip from `TPU_ACCELERATOR_TYPE` instead. Falls back to TPU7x with a
    warning when the accelerator type is unrecognized.
    """
    accelerator_type = accelerator_type or get_tpu_type() or ""
    try:
        return parse_chip_version(accelerator_type)
    except ValueError:
        logger.warning(
            "Unrecognized TPU accelerator type %r; defaulting to TPU7x "
            "static geometry.",
            accelerator_type,
        )
        return pltpu.ChipVersion.TPU_7X


def get_libtpu_version() -> str | None:
    """Version of the pip ``libtpu`` package, or None if it is not installed.

    Some environments load ``libtpu.so`` directly through ``TPU_LIBRARY_PATH``
    (for example container images that ship a prebuilt library) and have no
    ``libtpu`` package metadata.
    """
    try:
        return importlib_metadata.version("libtpu")
    except importlib_metadata.PackageNotFoundError:
        return None


def _pip_libtpu_library_path() -> str | None:
    """``libtpu.so`` shipped by the pip ``libtpu`` package, if installed.

    Located with ``find_spec`` rather than an import: importing ``libtpu`` sets
    ``TPU_LIBRARY_PATH`` to this path when it is unset.
    """
    spec = importlib.util.find_spec("libtpu")
    if spec is None or not spec.origin:
        return None
    return os.path.join(os.path.dirname(spec.origin), "libtpu.so")


def get_tpu_library_path() -> str | None:
    """Custom ``libtpu.so`` from ``TPU_LIBRARY_PATH``, if one is in use.

    JAX loads ``TPU_LIBRARY_PATH`` in preference to the pip ``libtpu`` package
    (``jax/_src/cloud_tpu_init.py``). Like JAX, a path that is just the pip
    package's own library (which ``import libtpu`` exports) is not custom.
    Returns None when the variable is unset, names a missing file, or names the
    pip package's library.
    """
    path = envs.TPU_LIBRARY_PATH or ""
    if not path or not os.path.isfile(path):
        return None
    package_library = _pip_libtpu_library_path()
    if (
        package_library is not None
        and os.path.isfile(package_library)
        and os.path.samefile(path, package_library)
    ):
        return None
    return path


@functools.cache
def _libtpu_file_fingerprint(path: str, size: int, mtime_ns: int) -> str:
    # Hash the size and the first/last MiB: cheap for a ~700 MB library, and
    # it distinguishes builds even when images reset mtimes. This assumes the
    # ELF header and the .note.gnu.build-id note, which differ between builds,
    # lie within the first MiB of libtpu.so; a build that differed only in the
    # middle of the file would not change the fingerprint.
    digest = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        digest.update(f.read(1 << 20))
        if size > (1 << 20):
            f.seek(max(size - (1 << 20), 1 << 20))
            digest.update(f.read(1 << 20))
    return digest.hexdigest()[:16]


def get_libtpu_cache_key() -> str:
    """Identify the libtpu build in use, for compilation and layout cache keys.

    Uses a fingerprint of a custom library at ``TPU_LIBRARY_PATH`` (JAX loads
    it instead of the pip package; see ``get_tpu_library_path``), otherwise
    the ``libtpu`` package version, otherwise ``"unpackaged-unknown"``.
    """
    path = get_tpu_library_path()
    if path is not None:
        st = os.stat(path)
        return "unpackaged-" + _libtpu_file_fingerprint(
            path, st.st_size, st.st_mtime_ns
        )
    libtpu_version = get_libtpu_version()
    if libtpu_version is not None:
        return libtpu_version
    return "unpackaged-unknown"


def get_node_name() -> str:
    tpu_name = envs.TPU_NAME
    if not tpu_name and (envs.LWS_LEADER_ADDRESS or envs.LWS_WORKER_INDEX is not None):
        return socket.gethostname()
    if not tpu_name:
        tpu_name = get_tpu_metadata(key="instance-id")
    return tpu_name or socket.gethostname()


def get_node_worker_id() -> int:
    """For multi-host TPU VM, this returns the worker id for the current node."""
    worker_id = envs.TPU_WORKER_ID
    if worker_id:
        return int(worker_id)
    if envs.LWS_WORKER_INDEX is not None:
        return envs.LWS_WORKER_INDEX
    if envs.LWS_LEADER_ADDRESS:
        return 0
    worker_id = get_tpu_metadata(key="agent-worker-number")
    if worker_id is None:
        return 0
    return int(worker_id)


def get_num_cores_per_chip() -> int:
    """Physical tensor cores per chip of the detected accelerator type.

    Raises ValueError when no type is detected or the type names no chip.
    """
    # Not get_chip_version(): _log_tpu_info() calls this during `import vllm`,
    # before a Ray worker receives the driver's TPU_ACCELERATOR_TYPE, and that
    # cache would keep the import-time chip for the rest of the process.
    chip_version = parse_chip_version(get_tpu_type() or "")
    return int(chip_version.num_physical_tensor_cores_per_chip)


def get_num_chips() -> int:
    # Linux DRM accel / NVIDIA >= 570.x drivers expose /dev/accel as a
    # directory (/dev/accel/accel0), whereas TPU nodes expose char devices
    # (/dev/accel0, ...).
    accel_files = [p for p in glob.glob("/dev/accel*") if not os.path.isdir(p)]
    if accel_files:
        return len(accel_files)
    return count_vfio_tpu_chips()


# Which physical chip a local rank takes when a server uses part of a host.
#
# A worker of local rank r takes chip r, by libtpu's index. libtpu indexes the
# chips in the sorted order of their /dev/vfio/<group> paths, and the guest
# numbers those groups as it probes the PCI bus, so the index order need not be
# the PCI address order: a ct6e-standard-8t (2x4) pod showed chips 0..3 at
# 0000:00:0e.0, 0c.0, 0b.0, 0d.0. A TP4 server there takes chips 0..3 and calls
# them a "2,2,1" slice, which libtpu can abort on at startup ("Check failed:
# client_devices.size() >= num_addressable_devices").
#
# So when a single engine uses fewer chips than the host has, its ranks take the
# chips in PCI address order. VLLM_TPU_DEVICE_ORDER, when set, is used as given.
# This applies on v6e only, the one generation the order has been run on; other
# generations keep chip r until a run on them shows the PCI order starts.
#
# The scan follows tpu-inference's tpu_info.get_ordered_chip_ids()
# (tpu-inference #4000), without its NUMA key: on the hosts seen, each tray's
# chips share a PCI bus, so the address alone keeps a tray together.

_GOOGLE_PCI_VENDOR_ID = 0x1AE0
# The chip generations whose partial-host engines take the PCI address order.
_PCI_ORDERED_CHIP_VERSIONS = frozenset({pltpu.ChipVersion.TPU_V6E})
_PCI_BDF_RE = re.compile(
    r"^(?:([0-9a-fA-F]+):)?([0-9a-fA-F]+):([0-9a-fA-F]+)\.([0-9a-fA-F]+)$"
)


class ChipScanError(RuntimeError):
    """The host's chips could not be read well enough to order them."""


def _parse_pci_bdf(bdf: str) -> tuple[int, int, int, int]:
    match = _PCI_BDF_RE.match(bdf)
    if not match:
        raise ChipScanError(f"{bdf!r} is not a PCI address")
    domain, bus, slot, func = match.groups()
    return (
        int(domain, 16) if domain else 0,
        int(bus, 16),
        int(slot, 16),
        int(func, 16),
    )


def scan_chips(
    vfio_glob: str = "/dev/vfio/[0-9]*",
    iommu_root: str = "/sys/kernel/iommu_groups",
    pci_root: str = "/sys/bus/pci/devices",
) -> list[dict]:
    """The TPU chips under /dev/vfio, in libtpu's index order.

    Each is {"index", "group", "bdf"}; "index" is the position among the TPU
    entries of the sorted paths, which is the number TPU_VISIBLE_CHIPS takes.
    """
    chips: list[dict] = []
    # A string sort, as libtpu's own path match does: group 10 is before 9.
    for path in sorted(glob.glob(vfio_glob)):
        group = os.path.basename(path)
        if not group.isdigit() or not os.access(path, os.R_OK):
            continue
        devices_dir = os.path.join(iommu_root, group, "devices")
        try:
            devices = sorted(os.listdir(devices_dir))
        except OSError as e:
            raise ChipScanError(f"cannot list {devices_dir}: {e}") from e
        if not devices:
            raise ChipScanError(f"{devices_dir} is empty")
        bdf = devices[0]
        try:
            with open(os.path.join(pci_root, bdf, "vendor"), encoding="utf-8") as f:
                if int(f.read().strip(), 16) != _GOOGLE_PCI_VENDOR_ID:
                    continue
        except FileNotFoundError:
            # Without a vendor file the device cannot be ruled out, so it
            # counts as a chip.
            pass
        except (OSError, ValueError) as e:
            raise ChipScanError(f"cannot read the vendor of {bdf}: {e}") from e
        chips.append({"index": len(chips), "group": group, "bdf": bdf})
    return chips


def pci_order(chips: list[dict]) -> list[int] | None:
    """libtpu chip indices sorted by PCI address.

    None when several devices share a (domain, bus, slot): a chip there has
    several functions (tpu7x), a rank's device is one of its cores, and this
    ordering of whole chips does not apply.
    """
    addresses = [_parse_pci_bdf(chip["bdf"]) for chip in chips]
    if len({address[:3] for address in addresses}) < len(chips):
        return None
    ordered = sorted(zip(addresses, (chip["index"] for chip in chips), strict=True))
    return [index for _, index in ordered]


@functools.cache
def get_ordered_chip_ids() -> tuple[int, ...] | None:
    """This host's chips in PCI address order, or None to keep the index order.

    None for /dev/accel* devices, a host with several functions per chip, no
    chip at all, and a scan that failed (logged). Read once per process.
    """
    if glob.glob("/dev/accel*"):
        return None
    try:
        chips = scan_chips()
        order = pci_order(chips)
    except ChipScanError as e:
        logger.warning(
            "Cannot order the TPU chips by PCI address (%s); ranks take the "
            "chips in libtpu's index order.",
            e,
        )
        return None
    if not chips or order is None:
        return None
    logger.info(
        "TPU chips in libtpu's index order: %s; in PCI address order: %s",
        ", ".join(
            f"{chip['index']}=/dev/vfio/{chip['group']}@{chip['bdf']}" for chip in chips
        ),
        ",".join(map(str, order)),
    )
    return tuple(order)


def pci_ordered_device(
    *,
    local_rank: int,
    local_world_size: int,
    local_rank_offset: int = 0,
    dp_size: int = 1,
    order: tuple[int, ...] | None = None,
) -> int | None:
    """The chip a local rank takes in PCI address order, or None for chip r.

    None, which leaves the native binding alone, unless a single engine
    (dp_size 1) on a v6e host uses fewer chips than the host has and the PCI
    address order differs from the index order. `local_rank` and
    `local_world_size` are the binding's, so both include `local_rank_offset`.
    `order` defaults to this host's.
    """
    if dp_size > 1:
        # Dense DP workers pick their own chip later (tpu_worker.py), and EP
        # across replicas uses the whole DP*TP slice.
        return None
    if order is None:
        order = get_ordered_chip_ids()
    if order is None or list(order) == list(range(len(order))):
        return None
    if local_world_size - local_rank_offset >= len(order):
        return None
    if not 0 <= local_rank < len(order):
        return None
    # Last: resolving the chip version may query the GCE metadata server.
    if get_chip_version() not in _PCI_ORDERED_CHIP_VERSIONS:
        return None
    return order[local_rank]
