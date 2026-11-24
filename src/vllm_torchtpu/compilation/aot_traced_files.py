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
compile). A warm load whose source check passed hashes that same list. The
hash still reads the files' current contents, and any source change fails the
AOT source check first, which compiles cold and rewrites the list.
"""

import contextvars
import json
import os
import tempfile
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_SUFFIX = ".traced_files.json"
# The AOT artifact path while vLLM loads it: tells the backend hook it runs
# inside a warm load, and the source-check hook which list to restore.
_LOADING_PATH: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "tpu_aot_loading_path", default=None
)


def traced_files_path(aot_compilation_path: str) -> str:
    return aot_compilation_path + _SUFFIX


def write_traced_files(aot_compilation_path: str, files: set[str]) -> None:
    path = traced_files_path(aot_compilation_path)
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=directory, prefix=os.path.basename(path) + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(sorted(files), f)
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


def _aot_compilation_path(vllm_config: Any) -> str | None:
    """The per-rank AOT artifact path the decorator uses, if the backend is
    compiling the AOT model (``local_cache_dir`` is still the AOT hash dir)."""
    cache_dir = vllm_config.compilation_config.local_cache_dir
    if not cache_dir:
        return None
    if os.path.basename(os.path.dirname(os.path.normpath(cache_dir))) != (
        "torch_aot_compile"
    ):
        return None
    parallel_config = vllm_config.parallel_config
    rank_dir = f"rank_{parallel_config.rank}_{parallel_config.data_parallel_index}"
    return os.path.join(cache_dir, rank_dir, "model")


def patch_vllm_aot_traced_files() -> None:
    """Persist the cold traced-file list and hash it again on AOT load."""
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
        try:
            loaded = orig_try_load(model, aot_compilation_path)
        finally:
            _LOADING_PATH.reset(token)
        if loaded is None:
            # A failed load must not leave the artifact's files in the set
            # the fallback compile hashes.
            traced_files.clear()
            traced_files.update(snapshot)
        return loaded

    def verify(source_info: Any, vllm_config: Any) -> None:
        orig_verify(source_info, vllm_config)
        path = _LOADING_PATH.get()
        if path is None:
            return
        files = read_traced_files(path)
        if files is None:
            return
        traced_files = vllm_config.compilation_config.traced_files
        traced_files.clear()
        traced_files.update(files)

    def backend_call(self: Any, graph: Any, example_inputs: Any) -> Any:
        if _LOADING_PATH.get() is None:
            path = _aot_compilation_path(self.vllm_config)
            traced_files = self.compilation_config.traced_files
            if path is not None and traced_files:
                try:
                    write_traced_files(path, set(traced_files))
                except OSError as e:
                    logger.warning("Could not save %s: %s", traced_files_path(path), e)
        return orig_backend_call(self, graph, example_inputs)

    for fn in (try_load, verify):
        setattr(fn, marker, True)
    decorators._try_load_aot_compiled_fn = try_load
    decorators._verify_source_unchanged = verify
    VllmBackend.__call__ = backend_call
    logger.info("Applied TPU patch: AOT loads hash the cold compile's traced files.")
