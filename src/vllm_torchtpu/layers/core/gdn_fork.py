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
"""JAX-only two-pass fork-safe Gated DeltaNet (GDN) + Causal Conv1D.

Executes packed shared-prefix / multi-branch token streams without reading or
mutating persistent Mamba/GDN KV-cache pools:
  - Pass 1 (Prefixes): runs all ``n_prefixes`` prefix segments from fresh zero
    state into ephemeral ``(P_MAX + 1)`` scratch slots (slot 0 is the null/sink
    block; slots ``1..P_MAX`` hold prefix final states).
  - Pass 2 (Branches): reads each branch's parent prefix state directly from
    ``(pre_conv, pre_rec)`` via ``ckpt_indices[s, read_offsets[s]]`` with
    ``num_spec_tokens=1`` (``read_offsets=1``, ``ckpt_indices[:, 1] = parent + 1``)
    and directs discarded ``PER_SEQ`` final writes to sink slot 0
    (``ckpt_indices[:, 0] = 0``), eliminating ``B_MAX``-slot state copies.
    Runs unconditionally to avoid per-layer ``lax.cond`` XLA barriers and
    merges prefix/branch outputs by ``pos < prefix_end``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import wrapper as gdn_v3_wrapper

_DEFAULT_TPU_NUM_LANES = 128


def jax_gdn_fork_two_pass_v3(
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
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    conv_bias: jax.Array | None = None,
) -> jax.Array:
    """Rank-local two-pass GDN forking backed by ``gdn.v3.fused_conv1d_gdn``.

    Data contract:
      - ``qkv``: ``[T, 2*n_kq*d_k + n_v*d_v]`` packed ``[prefixes][branches][pad]``.
      - ``conv_weight``: ``[conv_dim, 1, kernel_size]`` (``kernel_size >= 2``).
      - ``prefix_cu``: ``[P_MAX + 1]``, ``branch_cu``: ``[B_MAX + 1]``,
        ``branch_parent_idx``: ``[B_MAX]``, ``n_prefixes``/``n_branches``: ``[1]``.
      - Returns ``[T, n_v, d_v]`` in ``qkv.dtype`` (zeros on padded tail slots).
    """
    if qkv.ndim != 2:
        raise ValueError(f"qkv must be 2D [T, conv_dim], got shape {qkv.shape}")
    seq_len, conv_dim = qkv.shape
    expected_conv_dim = 2 * n_kq * d_k + n_v * d_v
    if conv_dim != expected_conv_dim:
        raise ValueError(
            f"qkv.shape[1] ({conv_dim}) != 2*n_kq*d_k + n_v*d_v ({expected_conv_dim})"
        )
    if n_kq <= 0 or n_v <= 0 or n_v % n_kq != 0:
        raise ValueError(f"n_v ({n_v}) must be a positive multiple of n_kq ({n_kq})")
    if kernel_size < 2:
        raise ValueError(f"kernel_size must be >= 2, got {kernel_size}")
    # Non-TPU fallback exists only so CPU unit tests can run without a TPU
    # backend; gdn/v3 itself always queries pltpu.get_tpu_info() on TPU.
    num_lanes = (
        int(pltpu.get_tpu_info().num_lanes)
        if jax.default_backend() == "tpu"
        else _DEFAULT_TPU_NUM_LANES
    )
    if d_k <= 0 or d_k % num_lanes != 0 or d_v <= 0 or d_v % num_lanes != 0:
        raise ValueError(
            f"d_k ({d_k}) and d_v ({d_v}) must be positive multiples of "
            f"TPU num_lanes ({num_lanes}) for gdn/v3"
        )
    if prefix_cu.ndim != 1 or branch_cu.ndim != 1:
        raise ValueError(
            f"prefix_cu and branch_cu must be 1D, got {prefix_cu.shape}, "
            f"{branch_cu.shape}"
        )
    p_max = int(prefix_cu.shape[0]) - 1
    b_max = int(branch_cu.shape[0]) - 1
    if p_max < 1 or b_max < 1:
        raise ValueError(
            f"p_max and b_max must be >= 1, got p_max={p_max}, b_max={b_max}"
        )
    if branch_parent_idx.shape != (b_max,):
        raise ValueError(
            f"branch_parent_idx must have shape {(b_max,)}, "
            f"got {branch_parent_idx.shape}"
        )
    if n_prefixes.shape != (1,) or n_branches.shape != (1,):
        raise ValueError(
            f"n_prefixes and n_branches must have shape (1,), got "
            f"{n_prefixes.shape}, {n_branches.shape}"
        )

    prefix_lens = prefix_cu[1:] - prefix_cu[:-1]
    branch_lens = branch_cu[1:] - branch_cu[:-1]

    # Slot 0 is the sink/null slot; active prefix final states live in 1..P_MAX.
    zero_conv = jnp.zeros((p_max + 1, kernel_size - 1, conv_dim), dtype=jnp.float32)
    zero_rec = jnp.zeros((p_max + 1, n_v, d_k, d_v), dtype=jnp.float32)

    # Pass 1: Prefixes (PER_SEQ prefill mode, seq_lens == query_lens -> zero init).
    pre_dist = jnp.array([0, 0, n_prefixes[0]], dtype=jnp.int32)
    pre_state_idx = jnp.arange(1, p_max + 1, dtype=jnp.int32)
    (pre_conv, pre_rec), out_pre = gdn_v3_wrapper.fused_conv1d_gdn(
        qkv=qkv,
        b=b,
        a=a,
        states=(zero_conv, zero_rec),
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=a_log,
        dt_bias=dt_bias,
        query_start_loc=prefix_cu,
        state_indices=pre_state_idx,
        distribution=pre_dist,
        seq_lens=prefix_lens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        prefill_only=True,
        zero_initialize_out=True,
    )

    # Pass 2: Branches read directly from parent slots 1..P_MAX via
    # ckpt_indices[s, read_offsets[s]] (read_offsets=1, num_spec_tokens=1) and
    # write discarded PER_SEQ final states to sink slot 0 (ckpt_indices[:, 0]=0),
    # keeping scratch states at P_MAX + 1 instead of copying B_MAX slots.
    br_dist = jnp.array([0, 0, n_branches[0]], dtype=jnp.int32)
    br_state_idx = jnp.zeros((b_max,), dtype=jnp.int32)
    br_read_offsets = jnp.ones((b_max,), dtype=jnp.int32)
    br_ckpt_indices = jnp.stack(
        [jnp.zeros((b_max,), dtype=jnp.int32), branch_parent_idx + 1],
        axis=1,
    )
    # seq_lens > query_lens forces has_initial_state = True on active slots;
    # keep inactive slots explicitly at 0 alongside gdn/v3's zero-tile handling.
    br_seq_lens = jnp.where(branch_lens > 0, branch_lens + 1, 0)
    _, out_br = gdn_v3_wrapper.fused_conv1d_gdn(
        qkv=qkv,
        b=b,
        a=a,
        states=(pre_conv, pre_rec),
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a_log=a_log,
        dt_bias=dt_bias,
        query_start_loc=branch_cu,
        state_indices=br_state_idx,
        distribution=br_dist,
        seq_lens=br_seq_lens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        num_spec_tokens=1,
        read_offsets=br_read_offsets,
        ckpt_indices=br_ckpt_indices,
        prefill_only=True,
        zero_initialize_out=True,
    )

    prefix_end = prefix_cu[n_prefixes[0]]
    pos = jnp.arange(seq_len, dtype=jnp.int32)[:, None]
    merged = jnp.where(pos < prefix_end, out_pre, out_br)
    return merged.reshape(seq_len, n_v, d_v).astype(qkv.dtype)
