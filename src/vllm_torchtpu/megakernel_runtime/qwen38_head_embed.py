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
"""The token embedding's and the PLE raw rows' TP all-reduce as one torch op.

`VLLM_TPU_MK_PLE_TRIM` merges the two collectives only on steps of at most
`MERGE_MAX_ROWS` tokens (`merged_embed_all_reduce`: the raw bytes ride the
embedding all-reduce as integer-valued BF16 lanes, which doubles their payload).
The whole-step program is one trace over every decode bucket, so a branch on
the token count there is rejected (ShapeSpecializationError). This op makes
the choice per compiled bucket instead: torch_tpu exports one program per
concrete shape, so the row count is static inside it.

Exact on both paths: every embedding element and every raw byte has one
non-zero owner, so any summation order returns the owner's bits. That also makes
VLLM_TPU_TP_ONESHOT_AR_PALLAS's one-shot gather and local sum exact here.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.collectives.oneshot_all_gather import oneshot_all_gather

# Measured (v7x, 8 ranks, merged_embed_all_reduce): one merged all-reduce wins at
# 4 rows (19 -> 11 us) and loses from 16 rows on (36 -> 45 us).
MERGE_MAX_ROWS = 8


def _bytes(x: Any) -> Any:
    """`x`'s bytes as a flat uint8 vector."""
    return lax.bitcast_convert_type(x, jnp.uint8).reshape(-1)


def _from_bytes(b: Any, like: Any) -> Any:
    size = like.dtype.itemsize
    b = b.reshape(*like.shape, size) if size > 1 else b.reshape(like.shape)
    return lax.bitcast_convert_type(b, like.dtype)


def reduce_shard(
    part: Any, raw: Any, axis: str, gather: Callable[[Any], Any] | None = None
) -> tuple[Any, Any]:
    """This rank's `(embedding, raw)` after the TP sum (inside `shard_map`).

    `gather`: `x -> [ranks, *x.shape]`; the merged sum (at most `MERGE_MAX_ROWS`
    rows) is then taken locally over the gathered blocks (exact, see the module
    docstring) instead of by `psum`. Measured (twin, 8 ranks): 10.1 -> 7.8 us at 4
    rows, 14.3 -> 10.8 at 8; two gathers and their sums cost as much as the two
    psums at 16 rows, so the unmerged path keeps `psum`."""

    def tp_sum(x: Any) -> Any:
        if gather is None:
            return lax.psum(x, axis)
        return gather(x).sum(0, dtype=x.dtype)

    n, width = part.shape
    raw_b = _bytes(raw)
    nbytes = raw_b.shape[0]
    if n > MERGE_MAX_ROWS:
        # Unmerged: the raw rows summed in their own dtype, as `PLEParallel.combine` does.
        return lax.psum(part, axis), lax.psum(raw, axis)
    lanes = jnp.pad(raw_b.astype(part.dtype), (0, -nbytes % width)).reshape(-1, width)
    out = tp_sum(jnp.concatenate([part, lanes]))
    tail = out[n:].reshape(-1)[:nbytes].astype(jnp.uint8)
    return out[:n], _from_bytes(tail, raw)


class HeadEmbedReduce:
    """`op(part, raw) -> [embedding, raw]`: this rank's masked embedding lookup
    `part` [T, H] (BF16) and its raw PLE rows `raw` (one byte per element), each
    summed over the TP mesh, merged at <= `MERGE_MAX_ROWS` rows."""

    def __init__(
        self, mesh: Any, name: str = "qwen38_mk::head_embed_reduce", oneshot: int = 0
    ) -> None:
        """`oneshot`: the merged sum over a one-shot remote-DMA all-gather
        (`oneshot_all_gather`, see `reduce_shard`) for steps of at most `oneshot`
        rows (VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS); 0: psum."""
        self.mesh = mesh
        self.oneshot = oneshot
        self._calls: dict[tuple, Any] = {}

        @torch.library.custom_op(name, mutates_args=())
        def op(part: torch.Tensor, raw: torch.Tensor) -> list[torch.Tensor]:
            key = (tuple(part.shape), tuple(raw.shape))
            return list(self.callable_for(*key)(part, raw))

        @op.register_fake
        def _(part, raw):
            return [torch.empty_like(part), torch.empty_like(raw)]

        self.op = op

    def callable_for(self, part_shape: tuple, raw_shape: tuple) -> Any:
        key = (part_shape, raw_shape)
        if key not in self._calls:
            from .exported_bridge import sharded_jax_callable

            axis = self.mesh.axis_names[0]
            tp = P(axis)
            gather = (
                functools.partial(oneshot_all_gather, axis=axis, size=self.mesh.size)
                if part_shape[0] <= self.oneshot
                else None
            )
            sharded = jax.shard_map(
                lambda part, raw: reduce_shard(part, raw, axis, gather),
                mesh=self.mesh,
                in_specs=(tp, tp),
                out_specs=(tp, tp),
                check_vma=False,
            )

            # JaxCallable reads the operand types from these annotations.
            def fn(part: jax.Array, raw: jax.Array) -> tuple[jax.Array, jax.Array]:
                return sharded(part, raw)

            rows = part_shape[0]
            self._calls[key] = sharded_jax_callable(
                f"qwen38_mk::head_embed_reduce_t{rows}_r{raw_shape[0]}",
                fn,
                mesh=self.mesh,
                input_partition_specs=(tp, tp),
                output_partition_specs=(tp, tp),
            )
        return self._calls[key]

    def __call__(self, part: torch.Tensor, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb, out = self.op(part, raw)
        return emb, out
