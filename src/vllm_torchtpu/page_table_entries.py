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
"""SMEM bytes of one block-table entry, per served architecture.

Import-free (a model's ``register()`` calls `register_page_table_entry_bytes`
at plugin load); the registered ``"module:attr"`` function is imported on
first use. Unregistered architectures read 4 bytes (int32 page ids).
"""

import importlib
from typing import Any

# Architecture -> "module:attr" of fn(vllm_config) -> int.
_PAGE_TABLE_ENTRY_BYTES: dict[str, str] = {}


def register_page_table_entry_bytes(target: str, *architectures: str) -> None:
    """Let `architectures` size their block-table entries with `target`."""
    for arch in architectures:
        _PAGE_TABLE_ENTRY_BYTES[arch] = target


def page_table_entry_bytes(vllm_config: Any) -> int:
    """SMEM bytes per block-table entry: the served architecture's registered
    function (MiniMax M3: 2 with 16-bit page ids), else 4."""
    for arch in vllm_config.model_config.architectures or ():
        target = _PAGE_TABLE_ENTRY_BYTES.get(arch)
        if target is not None:
            module, _, attr = target.partition(":")
            return getattr(importlib.import_module(module), attr)(vllm_config)
    return 4


# Architecture -> SMEM bytes an int32 per-step page table may take, or the
# "module:attr" of fn(vllm_config) -> bytes.
_PAGE_TABLE_SMEM_BYTES: dict[str, int | str] = {}


def register_page_table_smem_bytes(nbytes: int | str, *architectures: str) -> None:
    """Let `architectures` size int32 per-step page tables up to `nbytes`
    (bytes, or the ``"module:attr"`` of a function of the vllm config)."""
    for arch in architectures:
        _PAGE_TABLE_SMEM_BYTES[arch] = nbytes


def page_table_smem_bytes(vllm_config: Any) -> int | None:
    """The served architecture's registered int32 page-table SMEM budget, else
    None (the caller's default). Configs without a model read None."""
    model_config = getattr(vllm_config, "model_config", None)
    for arch in getattr(model_config, "architectures", None) or ():
        nbytes = _PAGE_TABLE_SMEM_BYTES.get(arch)
        if isinstance(nbytes, str):
            module, _, attr = nbytes.partition(":")
            return int(getattr(importlib.import_module(module), attr)(vllm_config))
        if nbytes is not None:
            return nbytes
    return None
