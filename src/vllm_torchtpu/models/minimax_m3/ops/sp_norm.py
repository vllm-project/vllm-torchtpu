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
"""Torch entry point for the fused SP shard add + norm + e4m3 quantize."""

import functools
from collections.abc import Callable

import jax
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.models.minimax_m3.kernels import fp4_rows, sp_norm


def _fake(
    shard: torch.Tensor,
    *,
    words: bool,
    fp4: bool,
    res: bool,
    rows: bool,
    rows_vmem: bool,
    ep_rows: bool,
) -> tuple[torch.Tensor, ...]:
    n, hidden = shard.shape
    out = []
    if res:
        out.append(torch.empty_like(shard))
    if rows:
        out.append(shard.new_empty(shard.shape, dtype=torch.float8_e4m3fn))
        out.append(shard.new_empty((n, 1), dtype=torch.float32))
    if ep_rows:
        out.append(
            shard.new_empty(sp_norm.ep_rows_shape(n, hidden), dtype=torch.float8_e4m3fn)
        )
    if words:
        out.append(shard.new_empty((n, hidden // 4), dtype=torch.int32))
    if fp4:
        out.append(
            shard.new_empty((n // 2, fp4_rows.packed_lanes(hidden)), dtype=torch.int32)
        )
        out.append(shard.new_empty((n, 1), dtype=torch.float32))
    return tuple(out)


@functools.cache
def get_add_norm_quant_op(
    eps: float,
    words: bool = False,
    fp4: bool = False,
    res: bool = True,
    rows: bool = True,
    blocks: bool = False,
    ep_rows: bool = False,
    rows_vmem: bool = False,
) -> Callable[..., tuple[torch.Tensor, ...]]:
    """`sp_norm.add_norm_quant` as a torch op, built once per (eps, outputs)
    from module ``__init__`` (as `ops.msa.get_msa_op`); its outputs come as
    a tuple, a single one too (the op's schema returns a tensor list).
    ``blocks``: the op takes the update as a list of column blocks."""
    outputs = dict(
        words=words,
        fp4=fp4,
        res=res,
        rows=rows,
        rows_vmem=rows_vmem,
        ep_rows=ep_rows,
    )

    def _jax(
        shard: jax.Array, update: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, ...]:
        return tuple(sp_norm.add_norm_quant(shard, update, weight, eps=eps, **outputs))

    def _jax_blocks(
        shard: jax.Array, update: list[jax.Array], weight: jax.Array
    ) -> tuple[jax.Array, ...]:
        return tuple(sp_norm.add_norm_quant(shard, update, weight, eps=eps, **outputs))

    name = f"pallas::minimax_m3_sp_add_norm_quant_e{eps!r}"
    name += "_colwords" if words else ""
    name += "_fp4" if fp4 else ""
    name += "" if res else "_nores"
    name += "" if rows else "_norows"
    name += "_eprows" if ep_rows else ""
    name += "_blocks" if blocks else ""
    name += "_rowsvmem" if rows_vmem else ""
    op = pallas.jax_op(
        name.replace(".", "p").replace("-", "m"), _jax_blocks if blocks else _jax
    )
    op.register_fake(lambda shard, update, weight: _fake(shard, **outputs))
    return op


@functools.cache
def get_fp4_words_op() -> Callable[[torch.Tensor], torch.Tensor]:
    """`sp_norm.fp4_words` as a torch op."""

    def _jax(packed: jax.Array) -> jax.Array:
        return sp_norm.fp4_words(packed)

    op = pallas.jax_op("pallas::minimax_m3_sp_fp4_words", _jax)
    op.register_fake(
        lambda packed: packed.new_empty(
            (2 * packed.shape[0], packed.shape[1] - fp4_rows.LANES)
        )
    )
    return op
