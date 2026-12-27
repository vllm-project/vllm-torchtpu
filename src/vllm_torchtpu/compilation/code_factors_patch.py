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
"""Exclude synthetic `<...>` virtual filenames from vLLM's compile `code_hash`.

During a cold Dynamo compile, `vllm/compilation/decorators.py` adds every
inlined `code.co_filename` to `compilation_config.traced_files`, including
synthetic virtual filenames such as `<string>` (from `exec()`) or
`<frozen ...>`. On a warm `torch_aot_compile` reload,
`_verify_source_unchanged()` reconstructs `traced_files` solely from
`source_info.inlined_sources` via `inspect.getfile(sys.modules[module])`, which
never produces `<...>` paths.

Upstream `vllm.compilation.caching.get_code_factors` skips hashing `<...>`
paths (since they have no readable file), yet still appends `{"path": "<...>"}`
to the returned factor list. The resulting `code_hash` therefore differs
between cold compile and warm AOT reload, causing a 100% piecewise cache miss
on every warm restart. Filtering synthetic `<...>` entries out of
`get_code_factors` keeps cold and warm `code_hash` identical while preserving
strict hash validation for every real source file.

TODO(vllm-project/vllm): Remove this patch once upstream
`vllm.compilation.caching.get_code_factors` omits synthetic `<...>` virtual
filenames from its returned code factors.
"""

import functools
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_MARKER = "_tpu_filter_virtual_code_factors_patch"


def _is_virtual_filename(path: Path) -> bool:
    """Return whether `path` is a synthetic Python virtual filename (`<...>`)."""
    return str(path).startswith("<")


def _rebind_backends_get_code_factors(
    expected_orig: Callable[..., Any],
    patched: Callable[..., Any],
) -> None:
    """Rebind `vllm.compilation.backends.get_code_factors` if already imported."""
    backends: Any = sys.modules.get("vllm.compilation.backends")
    if (
        backends is not None
        and getattr(backends, "get_code_factors", None) is expected_orig
    ):
        backends.get_code_factors = patched


def patch_vllm_filter_virtual_code_factors() -> None:
    """Filter synthetic `<...>` filenames from `caching.get_code_factors`."""
    from vllm.compilation import caching

    orig = caching.get_code_factors
    if orig.__dict__.get(_PATCH_MARKER, False):
        wrapped = getattr(orig, "__wrapped__", None)
        if wrapped is not None:
            _rebind_backends_get_code_factors(wrapped, orig)
        return

    @functools.wraps(orig)
    def filtered_get_code_factors(
        contents: Mapping[Path, str | None],
    ) -> list[dict[str, str]]:
        real_contents = {
            path: content
            for path, content in contents.items()
            if not _is_virtual_filename(path)
        }
        return orig(real_contents)

    filtered_get_code_factors.__dict__[_PATCH_MARKER] = True
    caching.get_code_factors = filtered_get_code_factors
    _rebind_backends_get_code_factors(orig, filtered_get_code_factors)

    logger.info(
        "Applied TPU patch: exclude synthetic virtual filenames from "
        "vLLM compile cache code_hash."
    )
