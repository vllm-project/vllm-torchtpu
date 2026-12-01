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
"""--kv-cache-dtype values that model directories register for their
architectures. Framework-free, so a model directory's import-free
`register()` can call it at plugin load in every process.

Off by default: nothing is registered, and such a dtype is unsupported. A
model registering a format owns the caches it stores in that format; every
other attention cache of the model (e.g. a draft's plain attention layers) is
laid out in the registered storage dtype (`layers/adapter/attention.py`
`TPU_STR_DTYPE_TO_TORCH_DTYPE`).
"""

import sys

# name -> (torch storage dtype name, architectures)
_REGISTERED: dict[str, tuple[str, frozenset[str]]] = {}

_ATTENTION = "vllm_torchtpu.layers.adapter.attention"


def register_model_kv_cache_dtype(
    name: str, storage_dtype: str, *architectures: str
) -> None:
    """Accept ``--kv-cache-dtype name`` for ``architectures``; plain attention
    caches store ``torch.<storage_dtype>``."""
    if not architectures:
        raise ValueError(
            f"register_model_kv_cache_dtype({name!r}) names no architecture"
        )
    prev = _REGISTERED.get(name)
    if prev is not None and prev[0] != storage_dtype:
        raise ValueError(f"KV cache dtype {name!r} already stores {prev[0]}")
    archs = (prev[1] if prev else frozenset()) | frozenset(architectures)
    _REGISTERED[name] = (storage_dtype, archs)
    attention = sys.modules.get(_ATTENTION)
    if attention is not None:
        attention.merge_model_kv_cache_dtypes()


def storage_dtypes() -> dict[str, str]:
    """Registered name -> torch storage dtype name."""
    return {name: dtype for name, (dtype, _) in _REGISTERED.items()}


def supported(name: str, architectures) -> bool:
    """Whether ``name`` is registered for one of ``architectures``."""
    entry = _REGISTERED.get(name)
    return entry is not None and any(a in entry[1] for a in architectures or ())
