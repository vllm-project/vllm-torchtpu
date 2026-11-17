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
"""Torch bridge for candidate-based non-greedy verify sampling
(``tpu_vocab_parallel_sampling="all"`` with speculative decoding,
``layers.core.candidate_sampling``).

A TP group that is the whole world runs one program per verify chunk on a mesh
of the group, from each rank's logits shard; a smaller one (torch_tpu refuses
a program mesh smaller than the world) runs it on each rank alone, from the
all-gathered logits. Every rank runs it on the same draws, so the bonus tokens
and the accept/recover decisions are replicated. Each candidate width ``kc``
(candidates per shard) is a program of its own, named ``..._k{kc}_...``."""

import functools
from typing import NamedTuple

import jax
import torch
from jax.sharding import PartitionSpec
from torch.tpu import pallas

from vllm_torchtpu.layers.core.candidate_sampling import (
    NUM_RESULTS,
    candidate_verify,
    level1_lanes,
    verify_gathered,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

TP_AXIS = "tp"
# Operands of the mesh program (`candidate_verify_decisions`).
NUM_OPERANDS = 16


class CandidateLogits(NamedTuple):
    """A verify chunk's logits for the candidate verify: this rank's [rows,
    vocab shard], or for a TP group smaller than the world the [rows,
    vocabulary] all-gathered over it; and the candidates per shard its step
    samples from."""

    logits: torch.Tensor
    width: int


@functools.cache
def get_tp_mesh():
    """A one-axis mesh over this engine's TP group, partition = TP rank."""
    from vllm.distributed.parallel_state import get_tp_group

    from vllm_torchtpu.distributed.mesh_utils import get_cp_group_layout, get_group_mesh

    group = get_tp_group()
    layout = get_cp_group_layout(group)
    mesh = get_group_mesh((TP_AXIS,), (layout.world_size,), group, layout.device_ids)
    logger.info(
        "Candidate sampling mesh | tp=%d ranks=%s devices=%s",
        group.world_size,
        tuple(group.ranks),
        tuple(int(d.id) for d in mesh.devices.flat),
    )
    return mesh


@functools.cache
def _get_op(vocab_size: int, kc: int, synthetic: bool):
    mesh = get_tp_mesh()
    run = functools.partial(
        candidate_verify,
        mesh=mesh,
        axis=TP_AXIS,
        kc=kc,
        vocab_size=vocab_size,
        synthetic=synthetic,
    )

    # torch_tpu infers static argnums from annotations: every operand is jax.Array.
    def fn(
        logits: jax.Array,
        bonus_idx: jax.Array,
        target_idx: jax.Array,
        bounds: jax.Array,
        draft: jax.Array,
        temps_b: jax.Array,
        top_k_b: jax.Array,
        top_p_b: jax.Array,
        temps_t: jax.Array,
        top_k_t: jax.Array,
        top_p_t: jax.Array,
        bonus_u: jax.Array,
        accept_u: jax.Array,
        recover_u: jax.Array,
        rates: jax.Array,
        seed: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        # shard_map returns the body's four outputs as one tuple.
        # pyrefly: ignore[bad-return]
        return run(
            logits,
            bonus_idx,
            target_idx,
            bounds,
            draft,
            temps_b,
            top_k_b,
            top_p_b,
            temps_t,
            top_k_t,
            top_p_t,
            bonus_u,
            accept_u,
            recover_u,
            rates,
            seed,
        )

    spec = PartitionSpec(TP_AXIS)
    op = pallas.jax_op(
        f"pallas::candidate_verify_v{vocab_size}_tp{mesh.size}_k{kc}_s{int(synthetic)}",
        fn,
        mesh=mesh,
        input_partition_specs=(spec,) * NUM_OPERANDS,
        output_partition_specs=(spec,) * NUM_RESULTS,
    )
    logger.info(
        "Candidate sampling armed | vocab=%d tp=%d candidates per shard=%d "
        "synthetic=%s",
        vocab_size,
        mesh.size,
        kc,
        synthetic,
    )
    return op


def shard_width_supported(shard_width: int, kc: int) -> bool:
    """Whether a vocab shard spans at least ``kc`` chunks of 16 columns, the
    narrowest the candidate selection's first level takes."""
    return level1_lanes(shard_width, kc) > 0


def candidate_verify_decisions(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    vocab_bounds: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temps_b: torch.Tensor,
    top_k_b: torch.Tensor,
    top_p_b: torch.Tensor,
    temps_t: torch.Tensor,
    top_k_t: torch.Tensor,
    top_p_t: torch.Tensor,
    bonus_u: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    rates_t: torch.Tensor,
    seed: torch.Tensor,
    *,
    vocab_size: int,
    kc: int,
    synthetic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bonus ids [B], accepted [T] (int32), recovered ids [T] and the
    candidates-exact flag [] for one verify chunk, from this rank's shard of
    the chunk's logits [L, Vl] and the indices of its bonus rows [B] and
    verified rows [T]; ``kc`` candidates per shard, merged to ``kc``, whose
    draws are bonus_u [B, kc] and recover_u [T, kc]."""
    op = _get_op(vocab_size, kc, synthetic)
    operands = (
        logits,
        bonus_logits_indices,
        target_logits_indices,
        vocab_bounds,
        draft_token_ids,
        temps_b,
        top_k_b,
        top_p_b,
        temps_t,
        top_k_t,
        top_p_t,
        bonus_u,
        accept_u,
        recover_u,
        rates_t,
        seed,
    )
    outs = op(*(t.reshape(1, *t.shape) for t in operands))
    bonus, accepted, recovered, exact = (o[0] for o in outs)
    return bonus, accepted, recovered, exact


@functools.cache
def _get_gathered_op(
    vocab_size: int, num_shards: int, shard_width: int, kc: int, synthetic: bool
):
    run = functools.partial(
        verify_gathered,
        num_shards=num_shards,
        shard_width=shard_width,
        kc=kc,
        vocab_size=vocab_size,
        synthetic=synthetic,
    )

    # torch_tpu infers static argnums from annotations: every operand is jax.Array.
    def fn(
        logits: jax.Array,
        bonus_idx: jax.Array,
        target_idx: jax.Array,
        draft: jax.Array,
        temps_b: jax.Array,
        top_k_b: jax.Array,
        top_p_b: jax.Array,
        temps_t: jax.Array,
        top_k_t: jax.Array,
        top_p_t: jax.Array,
        bonus_u: jax.Array,
        accept_u: jax.Array,
        recover_u: jax.Array,
        rates: jax.Array,
        seed: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return run(
            logits,
            bonus_idx,
            target_idx,
            draft,
            temps_b,
            top_k_b,
            top_p_b,
            temps_t,
            top_k_t,
            top_p_t,
            bonus_u,
            accept_u,
            recover_u,
            rates,
            seed,
        )

    # No mesh: the program runs on this rank's device alone.
    op = pallas.jax_op(
        f"pallas::candidate_verify_gathered_v{vocab_size}_n{num_shards}"
        f"_w{shard_width}_k{kc}_s{int(synthetic)}",
        fn,
    )
    logger.info(
        "Candidate sampling armed | vocab=%d shards=%d shard=%d candidates per "
        "shard=%d synthetic=%s, from the logits gathered over the TP group",
        vocab_size,
        num_shards,
        shard_width,
        kc,
        synthetic,
    )
    return op


def gathered_verify_decisions(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temps_b: torch.Tensor,
    top_k_b: torch.Tensor,
    top_p_b: torch.Tensor,
    temps_t: torch.Tensor,
    top_k_t: torch.Tensor,
    top_p_t: torch.Tensor,
    bonus_u: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    rates_t: torch.Tensor,
    seed: torch.Tensor,
    *,
    vocab_size: int,
    num_shards: int,
    shard_width: int,
    kc: int,
    synthetic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``candidate_verify_decisions`` for a TP group smaller than the world,
    from the chunk's logits all-gathered over it [L, vocab_size] and the
    indices of its bonus rows [B] and verified rows [T]; ``num_shards``
    blocks of ``shard_width`` columns are the ranks' vocab shards."""
    op = _get_gathered_op(vocab_size, num_shards, shard_width, kc, synthetic)
    bonus, accepted, recovered, exact = op(
        logits,
        bonus_logits_indices,
        target_logits_indices,
        draft_token_ids,
        temps_b,
        top_k_b,
        top_p_b,
        temps_t,
        top_k_t,
        top_p_t,
        bonus_u,
        accept_u,
        recover_u,
        rates_t,
        seed,
    )
    return bonus, accepted, recovered, exact
