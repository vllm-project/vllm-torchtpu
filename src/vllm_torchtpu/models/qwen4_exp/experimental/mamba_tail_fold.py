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
# pyrefly: ignore-errors
# Provenance: copied from src/vllm_torchtpu/core/mamba_tail_fold.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65 (the served reference config).
"""Fold a prefill's tail into its last Mamba-aligned chunk (env-gated).

In Mamba "align" mode a reusable GDN / short-conv state exists only at block
boundaries, and the state is written at the end of a step. So the scheduler
ends a request's last prefill chunk at its last block boundary and runs the
rest, up to a block of tokens, as one more prefill step of its own, which
stalls every decode in the batch.

A Mamba layer config whose ``MambaManager.Params`` set
``num_prefill_checkpoint_blocks=1`` instead makes vLLM's scheduler keep the
tail in the chunk and its ``MambaManager`` reserve a block for the state at
the checkpoint inside the step; the backend writes that state.
``VLLM_TPU_MAMBA_TAIL_FOLD=1`` turns it on for this model:

- ``with_prefill_checkpoint`` sets those params on the pooled Mamba layer
  configs (GDN and PLE groups, ``pool_layout.py``), aligned to the fold unit
  (``VLLM_TPU_MAMBA_TAIL_FOLD_UNIT``; ``config._apply_tail_fold_unit`` makes
  it the prefix-match unit).
- The runner computes each request's checkpoint offset with vLLM's own rule
  (``compute_mamba_prefill_checkpoints``, through the shared
  ``PrefillCheckpointUnits``; ``RunnerSteps.on_kv_cache_config``)
  and the shared metadata resolves each group's block
  (``mamba_prefill_ckpt_offsets`` / ``mamba_prefill_ckpt_indices``).
- ``prefill_checkpoint_of`` hands them to the GDN kernel, which writes the
  state after the tile ending at the offset, and to the PLE layer, which
  writes the short-conv history before it.

vLLM 0.34's scheduler and manager implement the internal checkpoint
natively, so the reference's engine-core patch of the vLLM 0.32 scheduler
(its geometry guard, fold counters and the ``..._NOBOUNDARY`` variant, which
the served config leaves off) is not copied.
"""

from dataclasses import replace

import torch

from vllm_torchtpu.logger import init_logger

from . import plan

logger = init_logger(__name__)


def gdn_max_prefill_tile() -> int:
    """Largest GDN PER_SEQ prefill tile (rows) the kernel can pick.

    Dynamic tiling picks at most 128 rows (``tiling.MIXED_TILE_SIZES``), the
    static default is 64, and ``TPU_GDN_CHUNK_PAIR`` doubles the tile.
    """
    return 256 if plan.value("TPU_GDN_CHUNK_PAIR") else 128


def fold_unit(block_size: int) -> int:
    """Checkpoint / prefix-hit granularity of the fold for a Mamba block.

    ``VLLM_TPU_MAMBA_TAIL_FOLD_UNIT`` (0: the block itself, the original
    geometry). A finer unit must divide the block, so a hit still maps to one
    state block, and be a multiple of the largest GDN prefill tile, so the
    checkpoint offset always ends a tile and the kernel needs no change.
    """
    unit = plan.value("VLLM_TPU_MAMBA_TAIL_FOLD_UNIT")
    if unit <= 0 or unit == block_size:
        return block_size
    tile = gdn_max_prefill_tile()
    if block_size % unit or unit % tile:
        raise ValueError(
            f"VLLM_TPU_MAMBA_TAIL_FOLD_UNIT={unit} must divide the Mamba block "
            f"({block_size}) and be a multiple of the largest GDN prefill tile "
            f"({tile}{', TPU_GDN_CHUNK_PAIR=1' if tile == 256 else ''})."
        )
    return unit


_DCP_LOGGED: set[str] = set()


def fold_blocked_by_context_parallel(cfg, main_kv_dcp: int) -> str | None:
    """Why the fold must stay off for this deployment (None: allowed).

    By default any context parallelism turns it off: vLLM DCP / PCP, or the
    Qwen4Exp main-KV DCP (``VLLM_TPU_QSA_MAIN_KV_DCP``). Leaving the
    checkpoint off the Mamba layer configs keeps the scheduler, the manager
    and the worker off together. ``VLLM_TPU_MAMBA_TAIL_FOLD_DCP=1`` allows
    main-KV DCP: it shards only the target QSA main KV (2B-token entries);
    the Mamba specs keep block B, their tables and states are not sharded,
    and the scheduler geometry (hash B, partial hits on the 2B scheduler block) is
    the one the scheduler guard accepts. vLLM DCP / PCP stay off. Logged
    once per reason and process.
    """
    p = getattr(cfg, "parallel_config", None)
    reason = None
    if main_kv_dcp > 1 and not plan.value("VLLM_TPU_MAMBA_TAIL_FOLD_DCP"):
        reason = f"VLLM_TPU_QSA_MAIN_KV_DCP={main_kv_dcp}"
    elif int(getattr(p, "decode_context_parallel_size", 1) or 1) > 1:
        reason = f"decode_context_parallel_size={p.decode_context_parallel_size}"
    elif int(getattr(p, "prefill_context_parallel_size", 1) or 1) > 1:
        reason = f"prefill_context_parallel_size={p.prefill_context_parallel_size}"
    if reason is not None and reason not in _DCP_LOGGED:
        _DCP_LOGGED.add(reason)
        logger.warning(
            "VLLM_TPU_MAMBA_TAIL_FOLD: disabled, %s (context parallelism); the "
            "Mamba layer configs carry no prefill checkpoint block and "
            "prefills keep the block-aligned tail split.",
            reason,
        )
    return reason


def with_prefill_checkpoint(config):
    """Mamba layer ``config`` with one internal prefill checkpoint block per
    request.

    The alignment is the fold unit (``fold_unit``; the spec's block size by
    default). The scheduler only keeps a tail when the chunk starts on a hash
    block, and the guard requires the hash block to equal the unit, so the
    checkpoint offset is always a whole number of units. That makes it a
    multiple of every GDN prefill tile (at most 256 rows).
    """
    return replace(
        config,
        manager_config=config.manager_config.replace_params(
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=fold_unit(config.spec.block_size),
        ),
    )


def prefill_checkpoint_of(md, num_reqs: int):
    """In the compiled forward: this step's per-request (offset, destination
    block), int32, from the shared metadata's internal prefill checkpoints
    (``mamba_prefill_ckpt_offsets`` and the group's resolved
    ``mamba_prefill_ckpt_indices``, -1 for none), or None when the step has
    none. Rows without a checkpoint get block 0, which the writers skip."""
    offsets = getattr(md, "mamba_prefill_ckpt_offsets", None)
    ids = getattr(md, "mamba_prefill_ckpt_indices", None)
    if offsets is None or ids is None:
        return None
    offsets = offsets[:num_reqs].to(torch.int32)
    ids = ids[:num_reqs].to(torch.int32)
    live = (offsets > 0) & (ids >= 0)
    blocks = torch.where(live, ids, torch.zeros_like(ids))
    return torch.where(live, offsets, torch.zeros_like(offsets)), blocks
