# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JIT loader and pinned-host pointer extraction for ``csrc/host_row_channel.cc``."""

from __future__ import annotations

import ctypes as ct
import hashlib
import importlib
import os
import re
import subprocess
from functools import cache
from pathlib import Path

import torch

_SOURCE_PATH = Path(__file__).resolve().parents[3] / "csrc" / "host_row_channel.cc"


@cache
def load_host_row_library() -> ct.CDLL:
    """Compile (if uncached) and load ``csrc/host_row_channel.cc``."""
    digest = hashlib.sha256(_SOURCE_PATH.read_bytes()).hexdigest()[:16]
    cache_dir = Path.home() / ".cache" / "vllm_torchtpu"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"host_row_channel_{digest}.so"
    if not so_path.is_file():
        tmp_path = cache_dir / f".host_row_channel_{digest}_{os.getpid()}.so"
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            "-pthread",
            str(_SOURCE_PATH),
            "-ldl",
            "-o",
            str(tmp_path),
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"[HostRowChannel] Failed to compile {_SOURCE_PATH} "
                f"(exit={proc.returncode}): {proc.stderr.strip()}"
            )
        tmp_path.replace(so_path)

    lib = ct.CDLL(str(so_path))
    lib.AdviseHostRowHugePages.argtypes = [ct.c_void_p, ct.c_size_t]
    lib.AdviseHostRowHugePages.restype = ct.c_int
    lib.ExtractPinnedHostPtr.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_char_p]
    lib.ExtractPinnedHostPtr.restype = ct.c_size_t
    lib.WritePinnedHostWord.argtypes = [ct.c_size_t, ct.c_int32]
    lib.WritePinnedHostWord.restype = None
    lib.RegisterHostRowChannelPtrs.argtypes = [
        ct.c_void_p,
        ct.c_int64,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_int64,
        ct.c_int,
    ]
    lib.RegisterHostRowChannelPtrs.restype = ct.c_void_p
    lib.UnregisterHostRowChannel.argtypes = [ct.c_void_p]
    lib.UnregisterHostRowChannel.restype = None
    lib.HostRowChannelInvalidCount.argtypes = [ct.c_void_p]
    lib.HostRowChannelInvalidCount.restype = ct.c_int64
    lib.PublishHostRowRequest.argtypes = [ct.c_void_p, ct.c_int32]
    lib.PublishHostRowRequest.restype = None
    lib.ReadHostRowResponse.argtypes = [ct.c_void_p]
    lib.ReadHostRowResponse.restype = ct.c_int32
    lib.StopAllHostRowWorkers.argtypes = []
    lib.StopAllHostRowWorkers.restype = None
    return lib


def advise_hugepages(table: torch.Tensor) -> None:
    """Advise the Linux kernel to back ``table`` with 2 MiB transparent hugepages."""
    if table.device.type != "cpu" or not table.is_contiguous() or table.numel() == 0:
        return
    load_host_row_library().AdviseHostRowHugePages(
        ct.c_void_p(table.data_ptr()), table.nbytes
    )


@cache
def find_torch_tpu_libs() -> tuple[str, str]:
    """Locate ``torch_tpu``'s common glue library and ``libxla_base.so``."""
    torch_tpu = importlib.import_module("torch_tpu")
    if torch_tpu.__file__ is None:
        raise FileNotFoundError("[HostRowChannel] torch_tpu.__file__ is None")
    raw_pkg = Path(torch_tpu.__file__).parent
    pkgs = [raw_pkg]
    if raw_pkg.resolve() != raw_pkg:
        pkgs.append(raw_pkg.resolve())
    commons = [p / "common" for p in pkgs] + [p / "csrc" / "common" for p in pkgs]

    torch_ver = re.match(r"(\d+)\.(\d+)\.(\d+)", torch.__version__)
    running_suffix = (
        f"{torch_ver.group(1)}_{torch_ver.group(2)}_{torch_ver.group(3)}"
        if torch_ver is not None
        else ""
    )

    for common in commons:
        xla_so = common / "libxla_base.so"
        xla_path = str(xla_so) if xla_so.is_file() else ""
        direct = common / "libpywrap_torch_tpu_common.so"
        if direct.is_file():
            return str(direct), xla_path
        built = sorted(
            m.group(1)
            for d in common.glob("glue_*")
            if (m := re.match(r"glue_(\d+_\d+_\d+)$", d.name)) is not None
        )
        if built:
            suffix = running_suffix if running_suffix in built else built[-1]
            glue_so = common / f"glue_{suffix}" / f"libpywrap_{suffix}_common.so"
            if glue_so.is_file():
                return str(glue_so), xla_path

    raise FileNotFoundError(
        "[HostRowChannel] Could not locate torch_tpu common shared library "
        f"under {[str(c) for c in commons]}"
    )


def extract_pinned_host_ptr(buf: torch.Tensor) -> int:
    """Extract the live host address of a ``pinned_host`` TorchTPU tensor."""
    common_so, xla_so = find_torch_tpu_libs()
    ptr = int(
        load_host_row_library().ExtractPinnedHostPtr(
            ct.c_void_p(id(buf)),
            common_so.encode(),
            xla_so.encode(),
        )
    )
    if ptr == 0:
        raise RuntimeError(
            "[HostRowChannel] Failed to extract pinned_host data pointer "
            f"(common_so={common_so}, xla_so={xla_so})"
        )
    return ptr
