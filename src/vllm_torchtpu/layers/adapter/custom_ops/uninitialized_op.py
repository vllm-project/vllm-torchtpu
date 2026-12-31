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
"""Torch custom op for an uninitialized device buffer (``jax.lax.empty``).

torch_tpu materializes ``torch.empty`` as a constant fill, so a buffer that is
then filled piecewise by slice assignment costs a write of the whole buffer
before the first piece: XLA folds the fill and the first piece into a ``pad``.
``jax.lax.empty`` lowers to XLA's ``AllocateBuffer``, which writes nothing, and
every piece's write stays an in-place dynamic-update-slice.
"""

from typing import Any

import jax
import torch
from torch_tpu._internal import pallas

# The op, built once outside torch.compile tracing (Dynamo cannot build a
# jax_op inside a graph).
_ops: dict[str, Any] = {}


def _uninitialized_rows(like: jax.Array, repeats: int) -> jax.Array:
    return jax.lax.empty((repeats * like.shape[0], *like.shape[1:]), like.dtype)


def prebuild_uninitialized_rows_op() -> None:
    """Build and cache the op outside compile-time tracing."""
    if "uninitialized_rows" in _ops:
        return
    op = pallas.jax_op("pallas::uninitialized_rows", _uninitialized_rows)
    op.register_fake(
        lambda like, repeats: like.new_empty((repeats * like.shape[0], *like.shape[1:]))
    )
    _ops["uninitialized_rows"] = op


def uninitialized_rows(like: torch.Tensor, repeats: int) -> torch.Tensor:
    """An uninitialized buffer of ``repeats`` times ``like``'s rows, with its
    trailing shape and dtype; reads nothing of ``like``. The caller writes
    every row before reading any, and calls ``prebuild_uninitialized_rows_op``
    first."""
    return _ops["uninitialized_rows"](like, repeats)
