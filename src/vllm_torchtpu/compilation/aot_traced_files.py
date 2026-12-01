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
"""Give a warm AOT load the piecewise cache dir its cold compile wrote.

vLLM keys the piecewise ``torch_compile_cache/<hash>`` dir partly on a hash of
``compilation_config.traced_files``, and fills that set two different ways:
the first compile records every file Dynamo inlines a function from, while an
AOT load records the module file of each of the artifact's
``inlined_sources``. The two sets can differ while every file is unchanged, so
a warm start that loads the AOT artifact hashes into a new dir and traces and
compiles every range of the model again.

The cold compile now leaves the traced-file list it hashed beside its AOT
artifact (one file per rank, written atomically, rewritten by every cold
compile that follows a missed load). A warm load whose source check passed
hashes that list only if it is non-empty, every file in it is readable, and it
contains every file the source check covered. The hash then still covers the
current contents of all the artifact's source files that vLLM tracks, so a
change to any of them still moves the dir. Any other list (absent, unreadable,
empty, or missing one of those files, as a list from another layout may be) is
ignored and today's set is hashed, which can cost a recompile. A list left by
an earlier compile that still passes these checks is replayed; its hash reads
the files' current contents, so it does not reuse a dir hashed over other
contents of those files.

The list is saved as strings and compared as strings. vLLM 0.29 fills
``traced_files`` with strings, later versions with ``Path`` objects; a replayed
list is put back in the set's own element type.
"""

import contextvars
import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path, PurePath
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_SUFFIX = ".traced_files.json"
# The AOT artifact path while vLLM loads it: tells the backend hook it runs
# inside a warm load, and the source-check hook which saved list to replay.
_LOADING_PATH: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "tpu_aot_loading_path", default=None
)
# The AOT artifact path of a load that missed: the cold compile that follows in
# the same call saves its list there. Unset when the compile cache is off, since
# vLLM then never tries a load.
_COLD_PATH: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "tpu_aot_cold_path", default=None
)


def traced_files_path(aot_compilation_path: str) -> str:
    return aot_compilation_path + _SUFFIX


def write_traced_files(
    aot_compilation_path: str, files: Iterable[str | os.PathLike[str]]
) -> None:
    path = traced_files_path(aot_compilation_path)
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=directory, prefix=os.path.basename(path) + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(sorted(str(name) for name in files), f)
        # mkstemp makes the file 0600; a restored cache may be read by another
        # uid.
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def read_traced_files(aot_compilation_path: str) -> list[str] | None:
    """The saved list, or None if it is absent or unreadable."""
    try:
        with open(traced_files_path(aot_compilation_path)) as f:
            files = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(files, list) or not all(isinstance(x, str) for x in files):
        return None
    return files


def replayable(files: list[str], covered: set[str]) -> str | None:
    """Why the saved list must not be hashed, or None if it may be.

    ``covered`` is the traced set after the AOT source check: every source
    file of the artifact. A list missing one of them could hash equal for an
    artifact built from different sources, and a list naming files this host
    cannot read would hash paths only."""
    if not files:
        return "empty"
    if not covered.issubset(files):
        return "does not contain every source file of the artifact"
    for name in files:
        if name != "<string>" and not os.access(name, os.R_OK):
            return f"{name} is not readable"
    return None


def _in_set_type(traced_files: set[Any], names: list[str]) -> set[Any]:
    """``names`` as elements of the same type as ``traced_files``'."""
    if any(isinstance(name, PurePath) for name in traced_files):
        return {Path(name) for name in names}
    return set(names)


def patch_vllm_aot_traced_files() -> None:
    """Persist the cold traced-file list and hash it again on AOT load.

    TODO: vLLM 0.29 fills ``compilation_config.traced_files`` from Dynamo's
    inlined code objects on the first compile and from the artifact's
    ``inlined_sources`` modules on an AOT load, so the two can hash to
    different piecewise dirs. Remove this patch once vLLM hashes the same set
    on both paths: https://github.com/vllm-project/vllm/issues/71164
    """
    from vllm.compilation import decorators
    from vllm.compilation.backends import VllmBackend

    marker = "_tpu_aot_traced_files_patch"
    if getattr(decorators._try_load_aot_compiled_fn, marker, False):
        return

    orig_try_load = decorators._try_load_aot_compiled_fn
    orig_verify = decorators._verify_source_unchanged
    orig_backend_call = VllmBackend.__call__

    def try_load(model: Any, aot_compilation_path: str) -> Any:
        traced_files = model.vllm_config.compilation_config.traced_files
        snapshot = set(traced_files)
        token = _LOADING_PATH.set(aot_compilation_path)
        loaded = None
        try:
            loaded = orig_try_load(model, aot_compilation_path)
        finally:
            _LOADING_PATH.reset(token)
            if loaded is None:
                # A failed load must not leave the artifact's files in the set
                # the fallback compile hashes.
                traced_files.clear()
                traced_files.update(snapshot)
                _COLD_PATH.set(aot_compilation_path)
        return loaded

    def verify(source_info: Any, vllm_config: Any) -> None:
        orig_verify(source_info, vllm_config)
        path = _LOADING_PATH.get()
        if path is None:
            return
        files = read_traced_files(path)
        if files is None:
            reason = (
                "unreadable or not a list of paths"
                if os.path.exists(traced_files_path(path))
                else "absent"
            )
            logger.info(
                "Not hashing %s (%s); hashing the artifact's sources.",
                traced_files_path(path),
                reason,
            )
            return
        traced_files = vllm_config.compilation_config.traced_files
        reason = replayable(files, {str(name) for name in traced_files})
        if reason is not None:
            logger.info(
                "Not hashing %s (%s); hashing the artifact's sources.",
                traced_files_path(path),
                reason,
            )
            return
        logger.info(
            "Hashing the cold compile's traced files from %s.", traced_files_path(path)
        )
        replay = _in_set_type(traced_files, files)
        traced_files.clear()
        traced_files.update(replay)

    def backend_call(self: Any, graph: Any, example_inputs: Any) -> Any:
        path = _COLD_PATH.get()
        if path is not None and _LOADING_PATH.get() is None:
            _COLD_PATH.set(None)
            traced_files = self.compilation_config.traced_files
            # Only the compile of the model whose load missed: its AOT hash dir
            # (<dir>/rank_<r>_<dp>/model) is still the backend's cache dir.
            aot_dir = os.path.dirname(os.path.dirname(path))
            if traced_files and self.compilation_config.local_cache_dir == aot_dir:
                try:
                    write_traced_files(path, traced_files)
                except Exception as e:
                    # Never fail the compile over the list: without it the next
                    # warm load hashes today's set.
                    logger.warning("Could not save %s: %s", traced_files_path(path), e)
        return orig_backend_call(self, graph, example_inputs)

    setattr(try_load, marker, True)
    decorators._try_load_aot_compiled_fn = try_load
    decorators._verify_source_unchanged = verify
    VllmBackend.__call__ = backend_call
    logger.info("Applied TPU patch: AOT loads hash the cold compile's traced files.")
