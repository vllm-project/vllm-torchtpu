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
"""Torch custom op wrapping ``jax.lax.optimization_barrier`` (XLA fusion fence).

It lives under layers/adapter/custom_ops so the compile-cache key hashes it,
and it is a generic XLA fence, not Omni-specific.
"""

from functools import cache as run_once
from typing import Any

import jax
import torch
from torch_tpu._internal import pallas


@run_once
def optimization_barrier_op() -> Any:
    """Build the ``pallas::optimization_barrier`` custom op on first TPU use."""

    def _optimization_barrier(x: jax.Array) -> jax.Array:
        return jax.lax.optimization_barrier(x)

    op = pallas.jax_op("pallas::optimization_barrier", _optimization_barrier)
    op.register_fake(lambda x: torch.empty_like(x))
    return op


def optimization_barrier(x: torch.Tensor) -> torch.Tensor:
    """Block XLA fusion passes from fusing across ``x``."""
    return optimization_barrier_op()(x)



# The pair op, built eagerly (`build_optimization_barrier_pair`, outside any
# traced forward: building a jax_op under Dynamo fails on its signature
# inspection) and called from the traced code through this holder.
_PAIR: list[Any] = [None]


def build_optimization_barrier_pair() -> Any:
    """Build ``pallas::optimization_barrier_pair`` once (call outside the
    traced forward): one barrier over two tensors, so neither leaves it
    before both are computed (ties an async collective's result to a value
    consumed later)."""
    if _PAIR[0] is None:

        def _optimization_barrier_pair(
            a: jax.Array, b: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return jax.lax.optimization_barrier((a, b))

        op = pallas.jax_op(
            "pallas::optimization_barrier_pair", _optimization_barrier_pair
        )
        op.register_fake(lambda a, b: (torch.empty_like(a), torch.empty_like(b)))
        _PAIR[0] = op
    return _PAIR[0]


def optimization_barrier_pair(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(a, b)`` unchanged, through one XLA optimization barrier (the op
    must have been built by `build_optimization_barrier_pair`)."""
    op = _PAIR[0]
    if op is None:
        raise RuntimeError("optimization_barrier_pair: op not built before the trace")
    return op(a, b)
