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
"""PyTorch dtype helpers shared across model layers and TPU runtime modules."""

from __future__ import annotations

from typing import Literal

import torch

TURBOQUANT_KV_CACHE_DTYPES: tuple[Literal["turboquant_4bit_nc"], ...] = (
    "turboquant_4bit_nc",
)


def is_turboquant_kv_cache_dtype(cache_dtype: object) -> bool:
    """Return whether `cache_dtype` is a supported TurboQuant KV-cache preset."""
    return (
        isinstance(cache_dtype, str)
        and cache_dtype.lower().strip() in TURBOQUANT_KV_CACHE_DTYPES
    )


# TPU supports fp8 as a storage dtype, but it does not support converting from
# uint8 to fp32 directly. Because of this, TPU uses a different dtype mapping
# than GPU.
TPU_STR_DTYPE_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    "half": torch.half,
    "bfloat16": torch.bfloat16,
    "float": torch.float,
    "fp8": torch.float8_e4m3fn,
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_hadamard": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
    "fp8_ds_mla": torch.uint8,
    "int8": torch.int8,
    "uint8": torch.uint8,
    **dict.fromkeys(TURBOQUANT_KV_CACHE_DTYPES, torch.uint8),
}
_BUILTIN_KV_CACHE_DTYPES = frozenset(TPU_STR_DTYPE_TO_TORCH_DTYPE) | {"auto"}
_VLLM_EXTRA_BUILTIN_KV_CACHE_DTYPES: dict[str, torch.dtype] = {
    "fp8_hadamard": torch.float8_e4m3fn,
}


def register_builtin_kv_cache_dtypes() -> None:
    """Register TPU built-in ``--kv-cache-dtype`` names that vLLM does not list."""
    from vllm.config import cache as vllm_cache
    from vllm.v1.kv_cache_interface import KVQuantMode

    is_known = getattr(vllm_cache, "is_known_kv_cache_dtype", None)
    register = getattr(vllm_cache, "register_kv_cache_dtype", None)
    if is_known is None or register is None:
        return

    for name, dtype in _VLLM_EXTRA_BUILTIN_KV_CACHE_DTYPES.items():
        if is_known(name):
            continue

        class _BuiltinKVCacheDType:
            name: str

            def torch_dtype(self, dtype=dtype) -> torch.dtype:
                return dtype

            def quant_mode(self) -> KVQuantMode:
                return KVQuantMode.FP8_PER_TENSOR

        _BuiltinKVCacheDType.name = name
        register(name)(_BuiltinKVCacheDType)


def to_torch_dtype(dtype: str | torch.dtype) -> torch.dtype:
    """Converts a TPU dtype name or ``torch.dtype`` to a ``torch.dtype``."""
    if isinstance(dtype, torch.dtype):
        return dtype
    resolved = TPU_STR_DTYPE_TO_TORCH_DTYPE.get(dtype.lower().strip())
    if resolved is None:
        raise ValueError(f"Unsupported TPU dtype string: {dtype!r}")
    return resolved


def _merge_storage_dtypes() -> dict[str, torch.dtype]:
    """Add the --kv-cache-dtype values model directories registered
    (`vllm_torchtpu.kv_cache_dtypes`) to `TPU_STR_DTYPE_TO_TORCH_DTYPE`.

    Raises for a built-in name or a storage dtype that is not a ``torch.dtype``.
    """
    from vllm_torchtpu import kv_cache_dtypes

    resolved: dict[str, torch.dtype] = {}
    for name, dtype_name in kv_cache_dtypes.storage_dtypes().items():
        if name in _BUILTIN_KV_CACHE_DTYPES:
            raise ValueError(
                f"KV cache dtype {name!r} is built in; a model directory "
                "cannot register it"
            )
        dtype = getattr(torch, dtype_name, None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(
                f"KV cache dtype {name!r}: storage dtype {dtype_name!r} is not "
                "a torch.dtype"
            )
        resolved[name] = dtype
    TPU_STR_DTYPE_TO_TORCH_DTYPE.update(resolved)
    return resolved


def merge_model_kv_cache_dtypes() -> None:
    """Merge the registered --kv-cache-dtype values (`_merge_storage_dtypes`),
    and register each name vLLM does not list with vLLM's
    `register_kv_cache_dtype()`, so `CacheConfig` accepts it.

    `register_model_kv_cache_dtype()` calls this once this module is loaded.
    At plugin load it is: `vllm_torchtpu.layers` imports the attention layers,
    and so this module, before it runs the model directories' `register()`.
    """
    resolved = _merge_storage_dtypes()
    if not resolved:
        return
    from vllm.config.cache import is_known_kv_cache_dtype, register_kv_cache_dtype
    from vllm.v1.kv_cache_interface import KVQuantMode

    for name, dtype in resolved.items():
        if is_known_kv_cache_dtype(name):
            continue

        class _ModelKVCacheDType:
            # The model directory's own kernels read and write the format.
            def torch_dtype(self, dtype=dtype) -> torch.dtype:
                return dtype

            def quant_mode(self) -> KVQuantMode:
                return KVQuantMode.CUSTOM

        _ModelKVCacheDType.name = name
        register_kv_cache_dtype(name)(_ModelKVCacheDType)


# Names registered before this import. vLLM is not imported here: this module
# can load while `vllm.config.cache` is itself still importing.
_merge_storage_dtypes()
