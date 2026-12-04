# SPDX-License-Identifier: Apache-2.0
"""Serialize vLLM's object-storage config pull across processes.

When the model is streamed from object storage (``gs://``, ``s3://``), every
process that builds a ``ModelConfig`` calls ``ObjectStorageModel.pull_files``,
which copies the checkpoint's config and tokenizer files into one directory per
model URL, without a lock. With ``--api-server-count N`` that is N processes
writing the same files at once, so one of them can parse ``config.json`` or
``tokenizer.json`` while another is rewriting it, and the server fails to start.

``install`` wraps ``pull_files`` so that it holds an exclusive file lock on the
directory and leaves a completion marker per (path, patterns): the first process
pulls, the others wait for the lock and then reuse its files. A pull that fails
leaves no marker, so the next process pulls again.

The wrapper is installed when ``vllm.transformers_utils.runai_utils`` is first
imported (or at once, if it already is), so installing never imports vLLM
modules itself; the platform entry point calls ``install`` while ``vllm`` may
still be importing.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.abc
import importlib.util
import json
import os
import sys
from collections.abc import Sequence
from types import ModuleType
from typing import Any

_TARGET = "vllm.transformers_utils.runai_utils"
_WRAPPED_FLAG = "_vllm_torchtpu_pull_lock"


def _marker_name(
    model_path: str,
    allow_pattern: Sequence[str] | None,
    ignore_pattern: Sequence[str] | None,
) -> str:
    key = json.dumps(
        [
            model_path,
            None if allow_pattern is None else list(allow_pattern),
            None if ignore_pattern is None else list(ignore_pattern),
        ]
    )
    return ".pulled-" + hashlib.sha256(key.encode()).hexdigest()[:16]


def _locked(original: Any) -> Any:
    def pull_files(
        self: Any,
        model_path: str = "",
        allow_pattern: list[str] | None = None,
        ignore_pattern: list[str] | None = None,
    ) -> None:
        directory = str(self.dir)
        os.makedirs(directory, exist_ok=True)
        marker = os.path.join(
            directory, _marker_name(model_path, allow_pattern, ignore_pattern)
        )
        with open(directory.rstrip(os.sep) + ".lock", "a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                if os.path.exists(marker):
                    return
                original(self, model_path, allow_pattern, ignore_pattern)
                partial = f"{marker}.{os.getpid()}.tmp"
                with open(partial, "w"):
                    pass
                os.replace(partial, marker)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    setattr(pull_files, _WRAPPED_FLAG, True)
    pull_files.__wrapped__ = original  # type: ignore[attr-defined]
    pull_files.__doc__ = original.__doc__
    return pull_files


def _patch(module: ModuleType) -> bool:
    cls = getattr(module, "ObjectStorageModel", None)
    original = getattr(cls, "pull_files", None)
    if cls is None or original is None:
        return False
    if not getattr(original, _WRAPPED_FLAG, False):
        cls.pull_files = _locked(original)
    return True


class _PatchOnImport(importlib.abc.MetaPathFinder):
    """Wraps ``pull_files`` right after the target module is executed."""

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname != _TARGET:
            return None
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        loader = None if spec is None else spec.loader
        exec_module = getattr(loader, "exec_module", None)
        if exec_module is None:
            return spec

        def exec_and_patch(module: ModuleType) -> None:
            exec_module(module)
            _patch(module)

        loader.exec_module = exec_and_patch  # type: ignore[union-attr]
        return spec


def install() -> None:
    """Wrap ``ObjectStorageModel.pull_files`` in this process (idempotent)."""
    module = sys.modules.get(_TARGET)
    if module is not None:
        _patch(module)
        return
    if not any(isinstance(f, _PatchOnImport) for f in sys.meta_path):
        sys.meta_path.insert(0, _PatchOnImport())
