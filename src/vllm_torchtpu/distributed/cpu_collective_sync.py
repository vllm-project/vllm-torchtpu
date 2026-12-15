"""TPU_CPU_COLLECTIVE_DEVICE_SYNC: device sync before gloo collectives (launch-barrier probe).

With libtpu's enhanced launch barrier, a rank that launches a device program
blocks on the host until every rank has launched it. If rank A launches a
program while rank B is in a host-side gloo collective that waits for A, the
two deadlock (gloo times out after 1800 s). This module wraps the
torch.distributed collectives so that, on a gloo group, each rank first waits
for its outstanding TPU programs (torch.accelerator.synchronize) and logs the
call site. Off by default; when off nothing is wrapped.
"""

from __future__ import annotations

import contextlib
import functools
import sys
from collections.abc import Iterator

import torch
import torch.distributed as dist

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Collectives that take a ``group=`` and run on the host for gloo groups.
_NAMES = (
    "all_gather",
    "all_gather_object",
    "all_reduce",
    "broadcast",
    "broadcast_object_list",
    "barrier",
    "gather_object",
    "all_gather_into_tensor",
)
_originals: dict[str, object] = {}
_count = 0


def mode() -> str:
    m = envs.TPU_CPU_COLLECTIVE_DEVICE_SYNC
    if m not in ("", "0", "load", "all"):
        raise ValueError(f"TPU_CPU_COLLECTIVE_DEVICE_SYNC={m!r}: want '', 'load' or 'all'")
    return "" if m == "0" else m


def _is_gloo(group) -> bool:
    try:
        return dist.get_backend(group) == "gloo"
    except Exception:  # noqa: BLE001 (not initialized / not a member)
        return False


def _site() -> str:
    f = sys._getframe(2)  # 0 _site, 1 wrapped, 2 the caller
    return f"{f.f_code.co_filename.rsplit('/', 2)[-1]}:{f.f_lineno}"


def _sync() -> None:
    torch.accelerator.synchronize()


def _wrap(name: str, fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        global _count
        group = kwargs.get("group")
        if _is_gloo(group):
            _count += 1
            site = _site()
            logger.info("[cpu-sync] #%d %s at %s: device sync", _count, name, site)
            _sync()
            logger.info("[cpu-sync] #%d %s at %s: synced, entering gloo", _count, name, site)
        return fn(*args, **kwargs)

    wrapped.__cpu_sync_wrapped__ = True
    return wrapped


def install() -> bool:
    """Wrap the collectives (idempotent). Returns True if installed."""
    if _originals:
        return True
    for n in _NAMES:
        fn = getattr(dist, n, None)
        if fn is None or getattr(fn, "__cpu_sync_wrapped__", False):
            continue
        _originals[n] = fn
        setattr(dist, n, _wrap(n, fn))
    logger.warning("[cpu-sync] TPU_CPU_COLLECTIVE_DEVICE_SYNC=%s: device sync before gloo collectives", mode())
    return True


def uninstall() -> None:
    for n, fn in _originals.items():
        setattr(dist, n, fn)
    if _originals:
        logger.warning("[cpu-sync] removed after %d synced gloo calls", _count)
    _originals.clear()


@contextlib.contextmanager
def during_load() -> Iterator[None]:
    """Around the worker's load_model: installs for "load" (and removes after), for "all" installs for good."""
    m = mode()
    if m:
        install()
    try:
        yield
    finally:
        if m == "load":
            uninstall()
