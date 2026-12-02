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
"""Shared 3-state metadata & eligibility helpers for N14a GDN deferred replay.

Single source of truth between ``TPUModelRunner`` (PyTorch, per-step metadata
updates) and ``kernels/gdn/v3/wrapper.py`` (JAX, kernel gating).

Slot-indexed ``mamba_slot_replay_meta`` holds one ``int32`` per base block
``B0 = state_indices[s]`` (index 0 is the null block, always pinned to 0),
and is READ-ONLY across all GDN layers within a forward pass:

  * ``0`` (``REPLAY_META_MATERIALIZED``): standard materialized state; the
    start state (SSM + conv) sits at ``ckpt_indices[s, read_offsets[s]]``.
  * ``1`` (``REPLAY_META_BASE0_END3``): deferred ping-pong with ``S_{-1}`` in
    ``B0 = ckpt[0]``, ``S_3`` in ``B3 = ckpt[3]``, and the ``K=3`` raw replay
    tuple inside ``B1 = ckpt[1]`` (unused SSM region, offset 0).
  * ``2`` (``REPLAY_META_BASE3_END0``): deferred ping-pong with ``S_{-1}`` in
    ``B3 = ckpt[3]``, ``S_3`` in ``B0 = ckpt[0]``, and the ``K=3`` raw replay
    tuple inside ``B1 = ckpt[1]``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch

from vllm_torchtpu import envs

REPLAY_META_MATERIALIZED: int = 0
REPLAY_META_BASE0_END3: int = 1
REPLAY_META_BASE3_END0: int = 2

SUPPORTED_NUM_SPEC_TOKENS: int = 3
SUPPORTED_WINDOW_SIZE: int = SUPPORTED_NUM_SPEC_TOKENS + 1
SUPPORTED_KERNEL_SIZE: int = 4

# Bucket IDs matching the Step 0 contract (shared with spec_deferred_replay.py).
BUCKET_ACC_1R1W: int = 0
BUCKET_REJ_1R2W: int = 1
BUCKET_MAT_1R4W: int = 2


def deferred_replay_mode() -> str:
    """Return validated ``TPU_GDN_SPEC_DEFERRED_REPLAY`` mode: off|wy|rec."""
    return envs.TPU_GDN_SPEC_DEFERRED_REPLAY


def deferred_replay_enabled() -> bool:
    """Whether opt-in GDN speculative deferred replay is active."""
    return deferred_replay_mode() != "off"


def min_replay_storage_bytes(
    dim: int,
    aligned_num_v_heads: int,
    qkv_itemsize: int,
) -> int:
    """Conservative upper bound on bytes needed in ``B1``'s SSM region.

    Accounts for ``(8, 128)``-aligned storage of ``K=3`` raw pre-conv ``qkv``
    rows (in ``qkv.dtype``) plus ``b`` and ``a`` rows (in ``float32``).
    """
    return 8 * dim * qkv_itemsize + 16 * aligned_num_v_heads * 4


def should_materialize_row(
    computed_cpu: int,
    scheduled: int,
    col_stride: int,
    slack: int,
    window_size: int = SUPPORTED_WINDOW_SIZE,
) -> bool:
    """Whether a row must materialize all ``window_size`` checkpoints this step.

    Guards **both** consumers of intermediate checkpoint blocks ``B0..B3``:
      1. ``spec_boundary_state.copy_states`` (post-sampling on step ``t`` when
         the verify window reaches a ``col_stride`` block boundary).
      2. ``TPUModelRunner._collect_mamba_state_seed_copies`` (pre-forward on
         step ``t + 1`` when ``end_position // col_stride`` advances and calls
         ``_spec_seed_sources`` against step ``t``'s ``[B0, B1, B2, B3]``).

    With ``slack = num_spec_tokens`` under async scheduling and one lookahead
    ``window_size`` above, this spans ``slack + 2 * window_size`` tokens per
    ``col_stride`` block (~0.66% of steps at ``col_stride=1664``) and requires
    zero changes to ``spec_boundary_state.py`` or ``_spec_seed_sources``.
    """
    if col_stride <= 0 or scheduled != window_size or computed_cpu <= 0:
        return True
    lo_block = max(computed_cpu - slack - 1, 0) // col_stride
    hi_block = (computed_cpu + scheduled + window_size - 1) // col_stride
    return lo_block != hi_block


def fill_must_materialize_cpu(
    out_cpu: torch.Tensor,
    req_ids: Sequence[str | None],
    num_computed_cpu: np.ndarray,
    num_scheduled_tokens: Mapping[str, int],
    *,
    start_index: int,
    num_reqs: int,
    col_stride: int,
    slack: int,
    window_size: int = SUPPORTED_WINDOW_SIZE,
) -> None:
    """Populate ``out_cpu[:target_num_reqs]`` (int32: 0=may defer, 1=materialize)."""
    out_cpu.zero_()
    out_np = out_cpu.numpy()
    limit = min(num_reqs, out_cpu.shape[0], max(0, len(req_ids) - start_index))
    for i in range(limit):
        req_id = req_ids[start_index + i]
        if req_id is None:
            continue
        computed = int(num_computed_cpu[start_index + i])
        scheduled = int(num_scheduled_tokens.get(req_id, 0))
        if should_materialize_row(
            computed, scheduled, col_stride, slack, window_size=window_size
        ):
            out_np[i] = 1


def compute_can_defer_torch(
    ckpt_indices: torch.Tensor,
    must_materialize: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    end_seq: torch.Tensor,
    window_size: int = SUPPORTED_WINDOW_SIZE,
) -> torch.Tensor:
    """Deterministic per-sequence eligibility mask ``(num_seqs,)`` bool.

    Must match the exact condition inside ``spec_deferred_replay.py``:
      ``s < end_seq`` and ``must_materialize[s] == 0`` and ``r_size == 4``
      and ``seq_lens[s] > r_size`` (``has_initial_state``) and all four blocks
      ``B0, B1, B2, B3`` are strictly positive and pairwise distinct.
    """
    num_seqs = ckpt_indices.shape[0]
    s_idx = torch.arange(num_seqs, device=ckpt_indices.device, dtype=torch.int32)
    in_batched = s_idx < end_seq.to(torch.int32)
    r_size = query_start_loc[1 : num_seqs + 1] - query_start_loc[:num_seqs]
    has_init = seq_lens[:num_seqs] > r_size
    b0 = ckpt_indices[:, 0]
    b1 = ckpt_indices[:, 1]
    b2 = ckpt_indices[:, 2]
    b3 = ckpt_indices[:, 3]
    distinct_ok = (
        (b0 > 0)
        & (b1 > 0)
        & (b2 > 0)
        & (b3 > 0)
        & (b0 != b1)
        & (b0 != b2)
        & (b0 != b3)
        & (b1 != b2)
        & (b1 != b3)
        & (b2 != b3)
    )
    return (
        in_batched
        & (must_materialize[:num_seqs] == 0)
        & (r_size == window_size)
        & has_init
        & distinct_ok
    )


def compute_next_replay_meta_torch(
    old_meta: torch.Tensor,
    old_read_offsets: torch.Tensor,
    can_defer: torch.Tensor,
    last_ckpt_offset: int = SUPPORTED_NUM_SPEC_TOKENS,
) -> torch.Tensor:
    """Exact 3-state transition ``{0, 1, 2} -> {0, 1, 2}`` using OLD read offsets.

    - ``!can_defer`` -> ``0`` (``MATERIALIZED``).
    - ``old_meta == 0``: ``acc == 3 -> 2`` (read B3, write S_3->B0),
      ``acc in {0,1,2} -> 1`` (base=B0, end=B3).
    - ``old_meta == 1``: ``acc == 3 -> 2``, ``acc in {0,1,2} -> 1``.
    - ``old_meta == 2``: ``acc == 3 -> 1``, ``acc in {0,1,2} -> 2``.
    """
    is_full_accept = old_read_offsets == last_ckpt_offset
    next_from_0_or_1 = torch.where(
        is_full_accept, REPLAY_META_BASE3_END0, REPLAY_META_BASE0_END3
    )
    next_from_2 = torch.where(
        is_full_accept, REPLAY_META_BASE0_END3, REPLAY_META_BASE3_END0
    )
    deferred_next = torch.where(
        old_meta == REPLAY_META_BASE3_END0, next_from_2, next_from_0_or_1
    )
    return torch.where(can_defer, deferred_next, REPLAY_META_MATERIALIZED).to(
        torch.int32
    )


def update_slot_replay_meta_impl(
    slot_replay_meta: torch.Tensor,
    slot_read_offsets: torch.Tensor,
    state_indices: torch.Tensor,
    ckpt_indices: torch.Tensor,
    must_materialize: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    mamba_distribution: torch.Tensor,
) -> None:
    """In-place post-forward update of ``slot_replay_meta`` for one mamba group.

    MUST run strictly AFTER all GDN layers of the chunk complete and strictly
    BEFORE ``_update_mamba_slot_read_offsets`` overwrites ``slot_read_offsets``
    with the chunk's newly sampled acceptance offsets.

    Null block 0 (padded rows) always receives 0. Sequences ``s >= end_seq``
    (``PER_SEQ`` prefill/mixed segment) have ``can_defer == False`` and are
    reset to 0.
    """
    base_slots = state_indices.long()
    old_meta = slot_replay_meta[base_slots]
    old_acc = slot_read_offsets[base_slots]
    can_defer = compute_can_defer_torch(
        ckpt_indices=ckpt_indices,
        must_materialize=must_materialize,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        end_seq=mamba_distribution[0],
    )
    # Never leave a non-zero meta on null block 0 even under synthetic inputs.
    valid_slot = state_indices > 0
    new_meta = torch.where(
        valid_slot,
        compute_next_replay_meta_torch(old_meta, old_acc, can_defer),
        torch.zeros_like(old_meta),
    )
    slot_replay_meta.index_put_((base_slots,), new_meta)


_update_slot_replay_meta_compiled = torch.compile(
    backend="tpu", fullgraph=True, dynamic=False
)(update_slot_replay_meta_impl)


def update_slot_replay_meta(
    slot_replay_meta: torch.Tensor,
    slot_read_offsets: torch.Tensor,
    state_indices: torch.Tensor,
    ckpt_indices: torch.Tensor,
    must_materialize: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    mamba_distribution: torch.Tensor,
) -> None:
    """Dispatch compiled (TPU) or eager (CPU) ``slot_replay_meta`` update."""
    fn = (
        _update_slot_replay_meta_compiled
        if slot_replay_meta.device.type == "tpu"
        else update_slot_replay_meta_impl
    )
    fn(
        slot_replay_meta,
        slot_read_offsets,
        state_indices,
        ckpt_indices,
        must_materialize,
        query_start_loc,
        seq_lens,
        mamba_distribution,
    )


def update_slot_replay_meta_multi_impl(
    slot_replay_meta: torch.Tensor,
    slot_read_offsets: torch.Tensor,
    state_indices_tuple: tuple[torch.Tensor, ...],
    ckpt_indices_tuple: tuple[torch.Tensor, ...],
    must_materialize: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    mamba_distribution: torch.Tensor,
) -> None:
    """Fused in-place ``slot_replay_meta`` update across multiple mamba groups.

    Groups allocate distinct physical blocks (and padded null block 0 always
    receives 0), so concatenating across groups and issuing a single scatter is
    value-identical to calling ``update_slot_replay_meta_impl`` per group.
    """
    end_seq = mamba_distribution[0]
    all_states = torch.cat(state_indices_tuple, dim=0)
    all_base = all_states.long()
    old_meta = slot_replay_meta[all_base]
    old_acc = slot_read_offsets[all_base]
    can_defer_list = [
        compute_can_defer_torch(
            ckpt_indices=ck,
            must_materialize=must_materialize,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            end_seq=end_seq,
        )
        for ck in ckpt_indices_tuple
    ]
    all_can_defer = torch.cat(can_defer_list, dim=0)
    new_meta = torch.where(
        all_states > 0,
        compute_next_replay_meta_torch(old_meta, old_acc, all_can_defer),
        torch.zeros_like(old_meta),
    )
    slot_replay_meta.index_put_((all_base,), new_meta)


_update_slot_replay_meta_multi_compiled = torch.compile(
    backend="tpu", fullgraph=True, dynamic=False
)(update_slot_replay_meta_multi_impl)


def update_slot_replay_meta_multi(
    slot_replay_meta: torch.Tensor,
    slot_read_offsets: torch.Tensor,
    state_indices_list: list[torch.Tensor],
    ckpt_indices_list: list[torch.Tensor],
    must_materialize: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    mamba_distribution: torch.Tensor,
) -> None:
    """Dispatch fused multi-group ``slot_replay_meta`` update (TPU or CPU)."""
    fn = (
        _update_slot_replay_meta_multi_compiled
        if slot_replay_meta.device.type == "tpu"
        else update_slot_replay_meta_multi_impl
    )
    fn(
        slot_replay_meta,
        slot_read_offsets,
        tuple(state_indices_list),
        tuple(ckpt_indices_list),
        must_materialize,
        query_start_loc,
        seq_lens,
        mamba_distribution,
    )


def classify_sequence_step_py(
    old_meta: int,
    acc: int,
    ckpt_row: tuple[int, int, int, int],
    must_materialize: int,
    r_size: int,
    seq_len: int,
    in_batched: bool = True,
) -> dict[str, int]:
    """Reference single-sequence decision table matching Step 0 contract (#343).

    Used by unit tests to verify the torch update rule and kernel routing agree
    on every ``(old_meta, acc, must_materialize, r_size, has_init, distinct)``
    combination.
    """
    b0, b1, b2, b3 = ckpt_row
    has_init = seq_len > r_size
    distinct_ok = (b0 > 0 and b1 > 0 and b2 > 0 and b3 > 0) and len(
        {b0, b1, b2, b3}
    ) == 4
    can_defer = (
        in_batched
        and (must_materialize == 0)
        and (r_size == 4)
        and has_init
        and distinct_ok
    )
    if not can_defer:
        if not has_init:
            read_block, rlen = 0, 0
        elif old_meta == REPLAY_META_MATERIALIZED:
            read_block, rlen = ckpt_row[acc], 0
        elif old_meta == REPLAY_META_BASE0_END3:
            read_block, rlen = (b3, 0) if acc == 3 else (b0, acc + 1)
        else:
            read_block, rlen = (b0, 0) if acc == 3 else (b3, acc + 1)
        return {
            "bucket": BUCKET_MAT_1R4W,
            "read_block": read_block,
            "replay_block": b1 if rlen > 0 else 0,
            "replay_len": rlen,
            "commit_block": 0,
            "end_block": b0,
            "new_meta": REPLAY_META_MATERIALIZED,
        }
    if old_meta == REPLAY_META_MATERIALIZED:
        if acc == 0:
            return {
                "bucket": BUCKET_ACC_1R1W,
                "read_block": b0,
                "replay_block": 0,
                "replay_len": 0,
                "commit_block": 0,
                "end_block": b3,
                "new_meta": REPLAY_META_BASE0_END3,
            }
        if acc == 3:
            return {
                "bucket": BUCKET_ACC_1R1W,
                "read_block": b3,
                "replay_block": 0,
                "replay_len": 0,
                "commit_block": 0,
                "end_block": b0,
                "new_meta": REPLAY_META_BASE3_END0,
            }
        return {
            "bucket": BUCKET_REJ_1R2W,
            "read_block": ckpt_row[acc],
            "replay_block": 0,
            "replay_len": 0,
            "commit_block": b0,
            "end_block": b3,
            "new_meta": REPLAY_META_BASE0_END3,
        }
    if old_meta == REPLAY_META_BASE0_END3:
        if acc == 3:
            return {
                "bucket": BUCKET_ACC_1R1W,
                "read_block": b3,
                "replay_block": 0,
                "replay_len": 0,
                "commit_block": 0,
                "end_block": b0,
                "new_meta": REPLAY_META_BASE3_END0,
            }
        return {
            "bucket": BUCKET_REJ_1R2W,
            "read_block": b0,
            "replay_block": b1,
            "replay_len": acc + 1,
            "commit_block": b0,
            "end_block": b3,
            "new_meta": REPLAY_META_BASE0_END3,
        }
    # old_meta == REPLAY_META_BASE3_END0
    if acc == 3:
        return {
            "bucket": BUCKET_ACC_1R1W,
            "read_block": b0,
            "replay_block": 0,
            "replay_len": 0,
            "commit_block": 0,
            "end_block": b3,
            "new_meta": REPLAY_META_BASE0_END3,
        }
    return {
        "bucket": BUCKET_REJ_1R2W,
        "read_block": b3,
        "replay_block": b1,
        "replay_len": acc + 1,
        "commit_block": b3,
        "end_block": b0,
        "new_meta": REPLAY_META_BASE3_END0,
    }
