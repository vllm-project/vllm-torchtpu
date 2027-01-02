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
"""The ops of Hy4-Flash's Engram: the n-gram hash and its carry over verify
windows, the host-table row gather, the projection and the gated update
(`engram.py`, `model.py`, `hooks.py`).
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.models.hy_v4_flash.kernels import engram as engram_kernel
from vllm_torchtpu.models.hy_v4_flash.kernels import engram_gather
from vllm_torchtpu.models.hy_v4_flash.kernels import engram_hash as engram_hash_kernel
from vllm_torchtpu.models.hy_v4_flash.kernels.engram_hash import (
    EngramStaging,
    engram_carry,
)

_FP32_EPS = float(torch.finfo(torch.float32).eps)


# Token blocks of the projection of every head's rows: its 47 MB weight
# stays in VMEM, and taller blocks keep the MXU busier (on a v6e, 108.5
# instead of 161.3 us for 1,024 tokens with 64-token blocks). The branch on
# the token count needs every trace to take the same inputs: see
# `either_project_op`.
GATHER_BLOCK_TOKENS = 256


@functools.cache
def project_op(head_dim: int):
    """The Engram projection op (`engram_kernel.engram_project`) for
    `head_dim`-lane heads."""

    def run(
        rows: jax.Array,
        lookup_norm: jax.Array,
        weight: jax.Array,
        bias: jax.Array,
        indices: jax.Array,
    ) -> jax.Array:
        return engram_kernel.engram_project(
            rows, lookup_norm, weight, bias, indices, head_dim=head_dim, eps=_FP32_EPS
        )

    op = pallas.jax_op(f"pallas::hy4_flash_engram_project_h{head_dim}", run)
    op.register_fake(
        lambda rows, lookup_norm, weight, *args: rows.new_empty(
            rows.shape[0], weight.shape[1]
        )
    )
    return op


@functools.cache
def either_project_op(head_dim: int, gathered: bool):
    """The projection op of a layer that also keeps the whole weights.

    Both sides of its token-count branch take this chip's weights, the whole
    weights, the stacks' indices and the layer's `own_columns` (which the
    ops leave unread) in one order, so the traces of every token count take
    the same inputs (`compilation/shape_variants.py`). The
    `gathered` op projects every head's rows with the whole weights, in
    `GATHER_BLOCK_TOKENS`-token blocks; the other one this chip's heads' rows
    with its own.
    """
    blocks = {"block_tokens": GATHER_BLOCK_TOKENS} if gathered else {}

    def run(
        rows: jax.Array,
        lookup_norm: jax.Array,
        weight: jax.Array,
        bias: jax.Array,
        full_lookup_norm: jax.Array,
        full_weight: jax.Array,
        full_bias: jax.Array,
        indices: jax.Array,
        columns: jax.Array,
    ) -> jax.Array:
        del columns
        if gathered:
            lookup_norm, weight, bias = full_lookup_norm, full_weight, full_bias
        return engram_kernel.engram_project(
            rows,
            lookup_norm,
            weight,
            bias,
            indices[2:] if gathered else indices[:2],
            head_dim=head_dim,
            eps=_FP32_EPS,
            **blocks,
        )

    side = "gathered" if gathered else "local"
    op = pallas.jax_op(f"pallas::hy4_flash_engram_project_h{head_dim}_{side}", run)
    op.register_fake(
        lambda rows, lookup_norm, weight, *args: rows.new_empty(
            rows.shape[0], weight.shape[1]
        )
    )
    return op


@functools.cache
def update_op(out_norm_eps: float):
    """The Engram update op (`engram_kernel.engram_update`), after adding the
    previous block's output normalized with epsilon `out_norm_eps`."""

    def run(
        hidden: jax.Array,
        out: jax.Array,
        post: jax.Array,
        out_norm: jax.Array,
        proj: jax.Array,
        live: jax.Array,
        key_norm: jax.Array,
        query_norm: jax.Array,
        hc_scale: jax.Array,
        gamma: jax.Array,
        indices: jax.Array,
    ) -> jax.Array:
        return engram_kernel.engram_update(
            hidden,
            out,
            post,
            out_norm,
            proj,
            live,
            key_norm,
            query_norm,
            hc_scale,
            gamma,
            indices,
            eps=_FP32_EPS,
            out_norm_eps=out_norm_eps,
        )

    key = f"pallas::hy4_flash_engram_update_e{out_norm_eps:.3g}"
    op = pallas.jax_op(key.replace(".", "p").replace("-", "m"), run)
    op.register_fake(lambda hidden, *args: torch.empty_like(hidden))
    return op


@functools.cache
def gather_op(head_dim: int, sparse_core: bool):
    """The host-table row gather op (`engram_gather.engram_gather`)."""

    def run(
        rows: jax.Array,
        live: jax.Array,
        tables: Sequence[jax.Array],
        probes: Sequence[jax.Array],
        after: jax.Array,
    ) -> jax.Array:
        # `probes` only mark `tables` as pinned host inputs (see `gather`).
        del probes
        return engram_gather.engram_gather(
            rows, live, tables, head_dim=head_dim, sparse_core=sparse_core, after=after
        )

    key = f"pallas::hy4_flash_engram_gather_h{head_dim}_sc{int(sparse_core)}"
    op = pallas.jax_op(key, run)
    op.register_fake(
        lambda rows, *args: rows.new_empty(
            rows.shape[0], rows.shape[1] * head_dim, dtype=torch.bfloat16
        )
    )
    return op


def hash_op(
    layout: engram_hash_kernel.EngramStaging,
    columns: tuple[int, ...],
    layers: int,
    pad_row: int,
):
    """The Engram hash op (`engram_hash.engram_hash`): every local head's
    rows and the live tokens of a chunk, `[C', T']`."""

    def run(
        staged: jax.Array, ids: jax.Array, table: jax.Array, heads: jax.Array
    ) -> jax.Array:
        return engram_hash_kernel.engram_hash(
            staged,
            ids,
            table,
            heads,
            layout=layout,
            columns=columns,
            layers=layers,
            pad_row=pad_row,
        )

    key = "_".join(
        [
            "pallas::hy4_flash_engram_hash",
            f"t{layout.max_tokens}",
            f"r{layout.max_reqs}",
            f"o{layout.orders}",
            f"l{layers}",
            f"p{pad_row}",
            "c" + "".join(map(str, columns)),
        ]
    )
    op = pallas.jax_op(key, run)
    block = engram_hash_kernel.BLOCK
    op.register_fake(
        lambda staged, ids, table, heads: heads.new_empty(
            (heads.shape[0], -(-ids.shape[0] // block) * block)
        )
    )
    return op


def carry_op(layout: EngramStaging, width: int):
    """`engram_hash.engram_carry` as an op of `(staged, windows, rejected,
    ids)`."""

    def run(
        staged: jax.Array, windows: jax.Array, rejected: jax.Array, ids: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return engram_carry(staged, windows, rejected, ids, layout=layout, width=width)

    key = (
        f"pallas::hy4_flash_engram_carry_t{layout.max_tokens}_r{layout.max_reqs}"
        f"_o{layout.orders}_w{width}"
    )
    op = pallas.jax_op(key, run)
    op.register_fake(
        lambda staged, windows, rejected, ids: (
            staged.new_empty(layout.max_reqs * layout.orders),
            windows.new_empty(windows.shape),
        )
    )
    return op
