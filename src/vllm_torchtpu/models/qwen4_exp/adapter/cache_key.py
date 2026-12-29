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
"""Content-hashed jax_op naming for TPU compile-cache invalidation."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from types import ModuleType

_HASH_CHARS = 12


def _resolve_path(source: Path | ModuleType) -> Path:
    if isinstance(source, ModuleType):
        assert source.__file__ is not None
        return Path(source.__file__)
    return source


def hashed_op_name(base: str, *sources: Path | ModuleType) -> str:
    """Appends a short SHA-256 of the caller file and ``sources`` to ``base``."""
    frame = inspect.currentframe()
    assert frame is not None
    assert frame.f_back is not None
    caller_path = Path(frame.f_back.f_code.co_filename)
    del frame
    digest = hashlib.sha256()
    for src in (caller_path, *sources):
        path = _resolve_path(src)
        files = sorted(path.rglob("*.py")) if path.is_dir() else [path]
        for file_path in files:
            digest.update(file_path.read_bytes())
    return f"{base}_{digest.hexdigest()[:_HASH_CHARS]}"
