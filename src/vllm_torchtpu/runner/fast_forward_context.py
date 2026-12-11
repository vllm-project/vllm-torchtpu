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
"""Cached vLLM forward context for steady decode steps.

`vllm.forward_context.set_forward_context` rebuilds the same ForwardContext on
every call: DP metadata (a CPU tensor assert, `DPMetadata.make`), the platform's
`set_additional_forward_context` (a host `.item()` / `.tolist()` plus a dict
lookup) and the dataclass itself. At decode batch 1-2 the worker runs it three
times per step (target, draft step 0, draft loop) for ~0.06 ms each, all host
time on the critical path.

`fast_set_forward_context` builds that context once per
(vllm_config, num_tokens, num_tokens_across_dp) and on later calls installs a
shallow copy carrying the new `attn_metadata`. Every other field of the cached
context is a function of the key only; the copy starts its own MoE layer
counter, and the fields it shares with the cached context are never written
during a forward at the pinned vLLM. Batch-size tracking
(VLLM_LOG_BATCHSIZE_INTERVAL) and every non-default argument (the cudagraph
mode, a batch descriptor, slot mappings, ...) fall back to the stock path, so
they need no place in the key.

Each entry keeps its `vllm_config` and serves only that same object, so a
config at the address of a freed one never gets the freed one's context.
`set_enabled`, which ``runner.host_trims`` calls whenever a runner is built,
drops every entry, so a later engine in the process starts empty and the
earlier engine's layers (each context holds its `no_compile_layers`) are not
kept alive. Off by default; ``runner.host_trims`` turns it on under the
batch-1 rule (:func:`set_enabled`).
"""

from __future__ import annotations

import contextlib
import copy
from typing import Any

import torch
import vllm.forward_context as _fc

_ENABLED = False
# key -> (the vllm_config it was built for, the cached context)
_CACHE: dict[tuple, tuple[Any, Any]] = {}
_MAX = 256


def enabled() -> bool:
    """Whether call sites should use fast_set_forward_context. Off, they call
    vLLM's set_forward_context exactly as before."""
    return _ENABLED


def set_enabled(enabled: bool) -> None:
    """Turn the cached context on or off for this process. Either way the
    cached contexts are dropped: each runner calls this when it is built."""
    global _ENABLED
    _ENABLED = bool(enabled)
    _CACHE.clear()


def _key(
    vllm_config: Any, num_tokens: int | None, num_tokens_across_dp: Any
) -> tuple | None:
    if num_tokens_across_dp is None:
        dp = None
    elif isinstance(num_tokens_across_dp, torch.Tensor):
        if (
            num_tokens_across_dp.device.type != "cpu"
            or num_tokens_across_dp.numel() > 64
        ):
            return None
        dp = tuple(num_tokens_across_dp.tolist())
    else:
        return None
    return (id(vllm_config), num_tokens, dp)


@contextlib.contextmanager
def _stock(attn_metadata, vllm_config, num_tokens, num_tokens_across_dp, **kwargs):
    with _fc.set_forward_context(
        attn_metadata,
        vllm_config,
        num_tokens=num_tokens,
        num_tokens_across_dp=num_tokens_across_dp,
        **kwargs,
    ):
        yield


def fast_set_forward_context(
    attn_metadata: Any,
    vllm_config: Any,
    num_tokens: int | None = None,
    num_tokens_across_dp: Any = None,
    **kwargs: Any,
):
    """Drop-in for `set_forward_context(attn_metadata, vllm_config, num_tokens=...,
    num_tokens_across_dp=...)`; any other keyword argument takes the stock path."""
    if not _ENABLED or kwargs or _fc.track_batchsize:
        return _stock(
            attn_metadata, vllm_config, num_tokens, num_tokens_across_dp, **kwargs
        )
    key = _key(vllm_config, num_tokens, num_tokens_across_dp)
    if key is None:
        return _stock(attn_metadata, vllm_config, num_tokens, num_tokens_across_dp)
    entry = _CACHE.get(key)
    if entry is None or entry[0] is not vllm_config:
        return _build_and_cache(
            key, attn_metadata, vllm_config, num_tokens, num_tokens_across_dp
        )
    fc = copy.copy(entry[1])
    fc.attn_metadata = attn_metadata
    return _fc.override_forward_context(fc)


@contextlib.contextmanager
def _build_and_cache(key, attn_metadata, vllm_config, num_tokens, num_tokens_across_dp):
    with _fc.set_forward_context(
        attn_metadata,
        vllm_config,
        num_tokens=num_tokens,
        num_tokens_across_dp=num_tokens_across_dp,
    ):
        fc = _fc.get_forward_context()
        if key not in _CACHE and len(_CACHE) >= _MAX:
            _CACHE.pop(next(iter(_CACHE)))
        # Every later call sets its own attn_metadata on a copy, so the cached
        # context does not keep this call's metadata tensors alive.
        cached: Any = copy.copy(fc)
        cached.attn_metadata = None
        _CACHE[key] = (vllm_config, cached)
        yield
