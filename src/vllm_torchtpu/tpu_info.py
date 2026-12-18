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
import socket
from importlib import metadata as importlib_metadata

import requests
from jax._src import xla_bridge
from jax.experimental.pallas import tpu as pltpu
from jax.typing import DTypeLike

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.tpu_vfio import (
    count_vfio_tpu_chips,
    detect_vfio_tpu_type,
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


def get_mxu_column_size(default: int = 128) -> int:
    """Return the active TPU chip's matrix column width without claiming chips.

    Queries ``pltpu.get_tpu_info()`` only when JAX already has an initialized
    TPU backend, so a live TPU overrides a stale or unrecognized
    ``TPU_ACCELERATOR_TYPE`` without initializing PJRT or failing under
    ``JAX_PLATFORMS=cpu``. Otherwise resolves ``TPU_ACCELERATOR_TYPE`` (warning
    and returning ``default`` when set to an unrecognized string) or local VFIO
    sysfs via ``detect_vfio_tpu_type()`` when unset, returning ``default`` on
    CPU-only hosts.

    Args:
        default: Floor column width returned on CPU-only hosts or when
            the accelerator type is unset or unrecognized.

    Returns:
        Active chip MXU column size, at least ``default``.
    """
    if (
        xla_bridge.backends_are_initialized()
        and xla_bridge.get_backend().platform == "tpu"
    ):
        return max(default, int(pltpu.get_tpu_info().mxu_column_size))
    env_accel = (envs.TPU_ACCELERATOR_TYPE or "").strip()
    accel = env_accel or detect_vfio_tpu_type()
    if accel:
        try:
            chip = parse_chip_version(accel)
        except ValueError:
            if env_accel:
                logger.warning_once(
                    "Unrecognized TPU_ACCELERATOR_TYPE=%r; using %d MXU column "
                    "size floor.",
                    env_accel,
                    default,
                )
            else:
                logger.warning_once(
                    "Unrecognized TPU accelerator type %r; using %d MXU column "
                    "size floor.",
                    accel,
                    default,
                )
            return default
        return max(default, int(pltpu.get_tpu_info_for_chip(chip, 1).mxu_column_size))
    return default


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
