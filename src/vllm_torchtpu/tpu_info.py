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
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from typing import Any

import requests
from jax.experimental.pallas import tpu as pltpu
from jax.typing import DTypeLike

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.tpu_vfio import (
    count_vfio_tpu_chips,
    list_vfio_tpu_compute_functions,
    resolve_tpu_type,
)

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
    # v5litepod, v7x, and v8i differ from bare ChipVersion values after stripping.
    name = {"v5litepod": "v5e", "v7x": "7x", "v8i": "8i"}.get(name, name)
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


# On TPU 8i, compile-time VMEM sweeps show XLA reserves 16 KiB just below the
# top of VMEM for the all-bank store/load barrier sequence in addition to the
# 2 MiB SparseCore VMEM carve-out.
_TPU_8I_XLA_BARRIER_RESERVED_BYTES = 16 * 1024


def get_vmem_reserved_bytes(info: pltpu.TpuInfo | None = None) -> int:
    """Returns top-of-VMEM bytes reserved by XLA before scoped kernel allocation.

    Mirrors Tokamax's ExtendedTpuInfo pattern for XLA VMEM reservations:
    - TPU 8i: SparseCore VMEM carve-out reserved in TensorCore VMEM (2 MiB),
      plus 16 KiB XLA barrier scratch measured via compile-time VMEM sweeps on
      TPU 8i (total 2,113,536 B, leaving 199,213,056 B = 189.984 MiB usable).
    - Other chips (including v5e, v5p, v6e, and 7x, as well as TPU 8t until
      measured with a compile-time sweep): 16 * (num_sublanes, num_lanes) f32
      chunks (64 KiB on v5e, v5p, v6e, and 7x).
    """
    info = info or pltpu.get_tpu_info()
    if info.chip_version == pltpu.ChipVersion.TPU_8I:
        sc = info.sparse_core
        sc_bytes = (
            sc.num_cores * sc.num_subcores * sc.vmem_capacity_bytes
            if sc is not None
            else 0
        )
        return sc_bytes + _TPU_8I_XLA_BARRIER_RESERVED_BYTES
    return 16 * info.num_sublanes * info.num_lanes * 4


def get_vmem_budget_bytes(info: pltpu.TpuInfo | None = None) -> int:
    """Returns TensorCore VMEM bytes allocatable to a kernel after XLA reserves."""
    info = info or pltpu.get_tpu_info()
    return info.vmem_capacity_bytes - get_vmem_reserved_bytes(info)


def is_matmul_supported(
    tpu_type: str | None, lhs_dtype: DTypeLike, rhs_dtype: DTypeLike
) -> bool:
    """Whether an accelerator type names a chip whose MXU multiplies the dtypes.

    Asks JAX's static per-chip table (`TpuInfo.is_matmul_supported`), so
    host-side callers can check without initializing a TPU client. False for a
    missing or unrecognized type; an invalid dtype raises.
    """
    if not tpu_type:
        return False
    try:
        chip = parse_chip_version(tpu_type)
    except ValueError:
        return False
    return bool(
        pltpu.get_tpu_info_for_chip(chip, 1).is_matmul_supported(lhs_dtype, rhs_dtype)
    )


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


def _accel_device_files() -> list[str]:
    # Linux DRM accel / NVIDIA >= 570.x drivers expose /dev/accel as a
    # directory (/dev/accel/accel0), whereas TPU nodes expose char devices
    # (/dev/accel0, ...).
    return [p for p in glob.glob("/dev/accel*") if not os.path.isdir(p)]


# TODO(https://github.com/ray-project/ray/issues/68548): remove this override,
# `parse_num_chips_override`, `configure_num_chips`, and its
# `HASH_IGNORED_ADDITIONAL_CONFIG_KEYS` entry once Ray excludes SR-IOV PFs and
# non-compute management VFs, `count_vfio_tpu_chips()` covers every
# bare-metal SR-IOV/container `/dev/accel*` and `/dev/vfio*` layout where
# visible device nodes differ from allocated compute chips, and host-local
# callers no longer rely on `get_num_chips()` (`_validate_driver_ray_tpu_device_count`
# in `executors/ray_distributed_executor_v2.py` needs the node's compute chip
# count, while `TpuPlatform.device_count()` in `platforms/tpu_platform.py` for
# the same-host rank check and `device_id_to_physical_device_id()` wrap needs
# the host-local rank count, which `pp_slices.py` already takes from
# `parallel_config.local_world_size`).
TPU_NUM_CHIPS_KEY = "tpu_num_chips"
_num_chips_override: int | None = None


def parse_num_chips_override(vllm_config: Any) -> int | None:
    """Parse and validate ``additional_config['tpu_num_chips']`` if set."""
    if vllm_config is None:
        return None
    extra = vllm_config.additional_config
    if not isinstance(extra, dict) or TPU_NUM_CHIPS_KEY not in extra:
        return None
    value = extra[TPU_NUM_CHIPS_KEY]
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(
            f"additional_config[{TPU_NUM_CHIPS_KEY!r}] must be a positive int, "
            f"got {value!r}"
        )
    return value


def configure_num_chips(vllm_config: Any) -> int | None:
    """Apply ``additional_config['tpu_num_chips']`` to this process."""
    global _num_chips_override
    if vllm_config is None:
        return _num_chips_override
    _num_chips_override = parse_num_chips_override(vllm_config)
    return _num_chips_override


def reset_num_chips_override() -> None:
    """Clear the process-local chip-count override (for tests)."""
    global _num_chips_override
    _num_chips_override = None


def get_num_chips() -> int:
    num_chips = _num_chips_override
    if num_chips is not None:
        # scope="process": callers can invoke get_num_chips() before
        # vllm.distributed.parallel_state is initialized.
        logger.warning_once(
            "tpu_info | Using additional_config[%r]=%d override; skipping "
            "/dev/accel* and /dev/vfio* device detection.",
            TPU_NUM_CHIPS_KEY,
            num_chips,
            scope="process",
        )
        return num_chips
    accel_files = _accel_device_files()
    if accel_files:
        return len(accel_files)
    return count_vfio_tpu_chips()


# Which physical chip a local rank takes when a server uses part of a host.
#
# A worker of local rank r takes chip r, by libtpu's index. libtpu indexes the
# chips in the sorted order of their /dev/vfio/<group> paths, and the guest
# numbers those groups as it probes the PCI bus, so the index order need not be
# the PCI address order: on a ct6e-standard-8t (2x4) host, chips 0..3 can be at
# 0000:00:0e.0, 0c.0, 0b.0, 0d.0. A TP4 server there takes chips 0..3 and calls
# them a "2,2,1" slice, which libtpu can abort on at startup ("Check failed:
# client_devices.size() >= num_addressable_devices").
#
# So when a slice has fewer chips than the host, its ranks take the chips in PCI
# address order: sorted by (domain, bus, slot, function) and by nothing else.
# The slice is a single engine's, each replica's under dense data parallel, or
# the one the replicas of expert-parallel data parallel run together;
# worker/tpu_rank_binding.py resolves the chip for each. A slice of one chip
# takes its chip in this order too, though one chip is a slice whichever chip
# it is: servers that share a host each take a range of positions, and two
# ranges share no chip only when every server maps a position to its chip the
# same way. Three things are used as given instead: VLLM_TPU_DEVICE_ORDER when
# set, a chip the environment of a one-rank engine names already
# (TpuWorkerBinding.chip_inherited), and a binding the executor assigned
# (TORCH_TPU_SLICE_*). This applies on v6e only, the generation the abort is
# known on; other generations keep chip r.

# TODO(https://github.com/vllm-project/vllm-torchtpu/issues/4657): this rule
# works around a libtpu defect, and the fix belongs in libtpu. Delete it (the
# PCI ordering here and TpuWorkerBinding.chip in worker/tpu_rank_binding.py)
# once libtpu starts a partial-host slice whatever the VFIO group numbering is.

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


@dataclass(frozen=True)
class TpuChip:
    """A TPU chip under /dev/vfio."""

    # libtpu's chip index: the position among the TPU entries of the sorted
    # /dev/vfio paths, which is the number TPU_VISIBLE_CHIPS takes.
    index: int
    # The VFIO group, as named under /dev/vfio.
    group: str
    # The PCI address, "[domain:]bus:slot.function".
    bdf: str


def scan_chips() -> list[TpuChip]:
    """The TPU chips under /dev/vfio, in libtpu's index order.

    The chips are the groups get_num_chips() counts on a vfio host
    (tpu_vfio.list_vfio_tpu_compute_functions).

    Raises ChipScanError when a group's sysfs entry cannot be read: the group
    may be a chip, and leaving it out would move every later chip's index.
    """
    functions, unreadable = list_vfio_tpu_compute_functions()
    if unreadable:
        raise ChipScanError(
            f"cannot read the PCI devices of {len(unreadable)} VFIO group(s) "
            f"({', '.join(map(str, unreadable))}); {len(functions)} other "
            "group(s) are TPU chips"
        )
    # A string sort, as libtpu's own path match does: group 10 is before 9.
    functions = sorted(functions, key=lambda function: str(function[0]))
    return [
        TpuChip(index=index, group=str(group), bdf=bdf)
        for index, (group, bdf) in enumerate(functions)
    ]


def pci_order(chips: list[TpuChip]) -> list[int] | None:
    """libtpu chip indices sorted by PCI address.

    None when several devices share a (domain, bus, slot): a chip there has
    several functions (tpu7x), a rank's device is one of its cores, and this
    ordering of whole chips does not apply.
    """
    addresses = [_parse_pci_bdf(chip.bdf) for chip in chips]
    if len({address[:3] for address in addresses}) < len(chips):
        return None
    ordered = sorted(zip(addresses, (chip.index for chip in chips), strict=True))
    return [index for _, index in ordered]


@functools.cache
def get_ordered_chip_ids() -> tuple[int, ...] | None:
    """This host's chips in PCI address order, or None to keep the index order.

    None for /dev/accel* devices, a host with several functions per chip and
    no TPU compute group under /dev/vfio. Also None, with a warning, when a
    VFIO group's sysfs entry cannot be read or a PCI address cannot be parsed.
    Read once per process.
    """
    if _accel_device_files():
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
        ", ".join(f"{chip.index}=/dev/vfio/{chip.group}@{chip.bdf}" for chip in chips),
        ",".join(map(str, order)),
    )
    return tuple(order)


def pci_ordered_device(
    *,
    position: int,
    slice_size: int,
    order: tuple[int, ...] | None = None,
) -> int | None:
    """The chip at `position` of the PCI address order, or None for chip `position`.

    `position` is the chip a worker takes on this host by libtpu's index, and
    `slice_size` the number of this host's chips in the worker's slice. None,
    which leaves the native binding alone, unless the slice has fewer chips
    than a v6e host and the PCI address order differs from the index order.
    Which workers this applies to is decided by the caller
    (worker/tpu_rank_binding.py). `order` defaults to this host's.
    """
    if order is None:
        order = get_ordered_chip_ids()
    if order is None or list(order) == list(range(len(order))):
        return None
    if slice_size >= len(order):
        return None
    if not 0 <= position < len(order):
        return None
    # Last: resolving the chip version may query the GCE metadata server.
    if get_chip_version() not in _PCI_ORDERED_CHIP_VERSIONS:
        return None
    return order[position]
