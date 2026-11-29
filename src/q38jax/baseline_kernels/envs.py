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
"""The baseline kernels' env knobs, read from os.environ at access (trace) time.

Defaults are the q38mm baseline measurement's settings, not the baseline repo's
defaults.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from typing import ParamSpec, TypeVar

import jax

_DEFAULTS: dict[str, int] = {
    "VLLM_TPU_QSA_PREFILL_UNION_KV_TILE": 512,
    "VLLM_TPU_QSA_PREFILL_BITSET_RANGE": 1,
    "VLLM_TPU_QSA_PREFILL_BITSET_OWNED": 1,
    "VLLM_TPU_QSA_PREFILL_BITSET_KERNEL": 1,
    "VLLM_TPU_QSA_PREFILL_BF16_MXU": 0,
    "VLLM_TPU_QSA_PREFILL_EXP2": 1,
    "VLLM_TPU_QSA_PREFILL_FP8_MXU": 0,
    "VLLM_TPU_QSA_PREFILL_BF16_SOFTMAX": 1,
    "VLLM_TPU_QSA_PREFILL_FOS": 2,
    "VLLM_TPU_QSA_PREFILL_LEAN_TILE": 1,
    "VLLM_TPU_QSA_PREFILL_MXU_ROWSUM": 0,
    "VLLM_TPU_QSA_PREFILL_LEAN": 1,
    "VLLM_TPU_QSA_PREFILL_ALIGN_GATHER": 1,
    "VLLM_TPU_QSA_PREFILL_ALIGNED_STARTS": 1,
    "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED": 1,
    "VLLM_TPU_QSA_BF16_REDUCE_PRECISION": 0,
    "Q38JAX_COMPACT_COUNT": 1,  # q38jax: _compact_active without the scatter
    # q38jax: active tiles flagged by the direct bitset kernel
    "Q38JAX_BITSET_TILE_FLAGS": 1,
    "Q38JAX_QSA_FP8_QK": 1,  # q38jax: fp8 x fp8 QK on the fp8-rounded queries
    "Q38JAX_QSA_LANE_SUM": 1,  # q38jax: softmax row sum with bf16 lane-block partials
    # q38jax: P.V of each unit issued after the next unit's softmax
    "Q38JAX_QSA_PIPE": 1,
}


def __getattr__(name: str) -> int:
    if name not in _DEFAULTS:
        raise AttributeError(name)
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return _DEFAULTS[name]
    if raw.lower() in ("true", "false"):
        return int(raw.lower() == "true")
    return int(raw)


# q38jax knobs the baseline kernels read outside the VLLM_TPU_* set.
_EXTRA = ("Q38JAX_BITSET_DIRECT",)

_P = ParamSpec("_P")
_R = TypeVar("_R")


def snapshot() -> tuple[int | str | None, ...]:
    """Every knob's value as the kernels will read it."""
    return tuple(__getattr__(n) for n in _DEFAULTS) + tuple(
        os.environ.get(n) for n in _EXTRA
    )


def jit_on_env(
    static_argnames: tuple[str, ...],
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """jax.jit whose cache is also keyed on snapshot(): a changed knob retraces instead
    of reusing a trace that read the old value."""

    def deco(fn: Callable[_P, _R]) -> Callable[_P, _R]:
        def keyed(*args, env_key, **kwargs):
            del env_key
            return fn(*args, **kwargs)

        keyed.__name__ = keyed.__qualname__ = (
            fn.__name__
        )  # profile scope jit(<fn>) as before
        jitted = jax.jit(keyed, static_argnames=static_argnames + ("env_key",))

        @functools.wraps(fn)
        def call(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            return jitted(*args, env_key=snapshot(), **kwargs)

        return call

    return deco
