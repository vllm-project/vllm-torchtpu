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
"""TorchTPU ``pallas.jax_op`` custom-op bridge for two-pass state-forking GDN."""

from __future__ import annotations

from collections.abc import Callable

import jax
import torch

from vllm_torchtpu.layers.adapter.custom_ops.mamba_op_utils import (
    get_shared_mamba_jax_op,
)
from vllm_torchtpu.layers.adapter.gdn_fork_ref import gdn_fork_ref
from vllm_torchtpu.layers.core.gdn_fork import jax_gdn_fork_two_pass_v3


def get_fork_gdn_op(
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
) -> Callable[..., torch.Tensor]:
    """Return a cached rank-local TPU ``pallas.jax_op`` for two-pass fork GDN."""

    def _wrapped(
        qkv: jax.Array,
        b: jax.Array,
        a: jax.Array,
        conv_weight: jax.Array,
        a_log: jax.Array,
        dt_bias: jax.Array,
        prefix_cu: jax.Array,
        n_prefixes: jax.Array,
        branch_cu: jax.Array,
        branch_parent_idx: jax.Array,
        n_branches: jax.Array,
        conv_bias: jax.Array | None = None,
    ) -> jax.Array:
        return jax_gdn_fork_two_pass_v3(
            qkv,
            b,
            a,
            conv_weight,
            a_log,
            dt_bias,
            prefix_cu,
            n_prefixes,
            branch_cu,
            branch_parent_idx,
            n_branches,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            conv_bias=conv_bias,
        )

    return get_shared_mamba_jax_op(
        "vllm_gdn_fork",
        (n_kq, n_v, d_k, d_v, kernel_size),
        _wrapped,
        out_shape_tail=(n_v, d_v),
        donate_argnums=(),
    )


def gdn_fork_forward(
    qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    prefix_cu: torch.Tensor,
    n_prefixes: torch.Tensor,
    branch_cu: torch.Tensor,
    branch_parent_idx: torch.Tensor,
    n_branches: torch.Tensor,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    tpu_op: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Two-pass fork-safe GDN + Conv1D on packed stream ``[T, conv_dim]``.

    Data contract:
      - ``qkv``: ``[T, 2*n_kq*d_k + n_v*d_v]`` laid out as
        ``[prefixes][branches][pad]``.
      - ``conv_weight``: ``[conv_dim, 1, K]`` (``K >= 2``).
      - ``tpu_op``: optional pre-resolved ``get_fork_gdn_op(...)`` handle so
        compiled callers avoid cache lookup during ``torch.compile`` tracing.
      - Returns ``[T, n_v, d_v]`` in ``qkv.dtype``.
    """
    if qkv.device.type == "tpu":
        op = tpu_op or get_fork_gdn_op(
            n_kq,
            n_v,
            d_k,
            d_v,
            int(conv_weight.shape[-1]),
        )
        return op(
            qkv,
            b,
            a,
            conv_weight,
            a_log,
            dt_bias,
            prefix_cu,
            n_prefixes,
            branch_cu,
            branch_parent_idx,
            n_branches,
            conv_bias,
        )
    if qkv.device.type != "cpu":
        raise ValueError(
            f"gdn_fork_forward supports only 'tpu' and 'cpu' devices, got {qkv.device}"
        )

    return gdn_fork_ref(
        qkv,
        b,
        a,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        prefix_cu,
        n_prefixes,
        branch_cu,
        branch_parent_idx,
        n_branches,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
    )
