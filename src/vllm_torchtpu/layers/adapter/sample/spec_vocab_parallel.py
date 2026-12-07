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
"""Speculative-decoding verification from tensor-parallel LM head shards.

The full-logits verify path all-gathers ``[rows, vocab]`` logits, draws a
``[rows, vocab]`` uniform for the residual resample and runs the rejection
sampler's softmax over the whole vocabulary. Here every rank works on its
``[rows, V / tp]`` shard and only per-row scalars cross ranks:

- target (draft-slot) rows: the shard's greedy ``(max, argmax)``, its
  logsumexp of ``logits / T``, the draft token's scaled logit if this rank
  owns it, and one residual sample (draft token removed) with the residual's
  shard logsumexp;
- bonus rows: the greedy pair, a sample of ``softmax(logits / T)`` and its
  shard logsumexp.

Samples use a two-level Gumbel-max inside the shard (a block of 128 logits by
its logsumexp, then a token inside it) and pick the winning shard with
``argmax(shard_lse + Gumbel)``. All ranks share the uniforms: only the winning
shard's in-shard draw is observed and the cross-shard draw is independent of
it, so each sample is exactly distributed as the full-vocabulary one (the same
argument as layers/adapter/sample/distributed_sampling.py upstream).

Decisions match the full-logits rejection sampler with a greedy draft (q one
hot at the draft token x): accept iff ``u < p(x)``; otherwise recover from p
with x removed; greedy rows accept iff x is the target argmax and recover the
argmax. Greedy argmax ties resolve to the lowest token id, exactly as
``torch.argmax`` over the full logits: the shard max keeps the first index and
the cross-rank pick keeps the first rank, which owns the lower ids.

Sampled-token logprobs (``gather_logprobs`` with no top-k) are the raw logit
minus the full-vocabulary logsumexp, and the rank counts the logits >= the
token's, summed over ranks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

BLOCK = 128
# The full-logits rejection sampler's temperature epsilon.
TEMPERATURE_EPS = 1e-9
SAMPLING_EPS = 1e-5


def rng_width(shard_vocab: int, tp_size: int) -> int:
    """Uniforms per row for one shard sample: cross-shard + block + token."""
    return tp_size + -(-shard_vocab // BLOCK) + BLOCK


def gumbel(u: torch.Tensor) -> torch.Tensor:
    tiny = torch.finfo(torch.float32).tiny
    eps = torch.finfo(torch.float32).eps
    u = torch.clamp(u.to(torch.float32), min=tiny, max=1.0 - eps)
    return -torch.log(-torch.log(u))


def resolve_owner(
    model: torch.nn.Module, dp_lockstep: bool
) -> tuple[torch.nn.Module | None, str | None]:
    """The module holding the target's ``lm_head`` and ``logits_processor``
    when verify can run on its shards, else ``(None, reason)``."""
    from vllm_torchtpu.runner import greedy_top_tokens

    try:
        owner = greedy_top_tokens.resolve_head_owner(model, dp_lockstep)
    except NotImplementedError as exc:
        return None, str(exc)
    processor = owner.logits_processor
    head = owner.lm_head
    if get_tensor_model_parallel_world_size() <= 1 or head.tp_size <= 1:
        return None, "the LM head is not tensor-parallel"
    if head.shard_indices.num_added_elements > 0:
        return None, "the LM head has added vocabulary"
    if (
        getattr(processor, "scale", 1.0) != 1.0
        or getattr(processor, "soft_cap", None) is not None
    ):
        return None, "the logits processor scales or soft-caps the logits"
    if getattr(processor, "use_all_gather", True) is False:
        return None, "the logits processor gathers to one rank"
    return owner, None


# Per-rank shard geometry, as buffers on the head owner: graph inputs, so
# every rank traces the same program (a per-rank Python constant would give
# each rank its own program and mismatched collective channels).
START_ATTR = "_vp_vocab_start"
VALID_ATTR = "_vp_valid_cols"


def register_shard_buffers(owner: torch.nn.Module, device: torch.device) -> None:
    """Store this rank's first global id and number of real (non-padding)
    columns on ``owner`` as int32 ``[1]`` buffers. Load time."""
    head = cast("VocabParallelEmbedding", owner.lm_head)
    start = int(head.shard_indices.org_vocab_start_index)
    shard = int(head.num_embeddings_per_partition)
    valid = shard - int(head.shard_indices.num_org_vocab_padding)
    if not hasattr(owner, START_ATTR):
        owner.register_buffer(
            START_ATTR,
            torch.tensor([start], dtype=torch.int32, device=device),
            persistent=False,
        )
        owner.register_buffer(
            VALID_ATTR,
            torch.tensor([valid], dtype=torch.int32, device=device),
            persistent=False,
        )


def vocab_start(owner: torch.nn.Module) -> torch.Tensor:
    """This rank's first global id (int32 ``[1]`` buffer)."""
    return cast(torch.Tensor, getattr(owner, START_ATTR))


def shard_logits(owner: torch.nn.Module, hidden: torch.Tensor):
    """``[rows, V / tp]`` logits of this rank's LM head shard (vocab padding
    at -inf) and the global id of its first column (int32 ``[1]``)."""
    processor = cast("LogitsProcessor", owner.logits_processor)
    head = cast("VocabParallelEmbedding", owner.lm_head)
    logits = processor(head, hidden, getattr(head, "bias", None), skip_gather=True)
    assert logits is not None
    shard = logits.shape[-1]
    valid = cast(torch.Tensor, getattr(owner, VALID_ATTR))
    cols = torch.arange(shard, dtype=torch.int32, device=logits.device)
    logits = torch.where(
        cols.unsqueeze(0) < valid.view(1, 1),
        logits,
        torch.full_like(logits, float("-inf")),
    )
    return logits, vocab_start(owner)


def top_tokens(owner: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """The greedy token of each row (``[rows]`` int32), from the shards: the
    first max of each shard, then the first rank holding the largest (lowest
    ids win ties, as ``torch.argmax`` over the full logits)."""
    tp = get_tensor_model_parallel_world_size()
    logits, start = shard_logits(owner, hidden)
    vals, cols = torch.max(logits, dim=-1, keepdim=True)
    pair = torch.cat([_f2i(vals), cols.to(torch.int32) + start], dim=-1)
    g = _gather(pair, tp)
    return _select(g[:, :, 1], torch.argmax(_i2f(g[:, :, 0]), -1, keepdim=True))


def _blocks(x: torch.Tensor) -> torch.Tensor:
    rows, shard = x.shape
    nb = -(-shard // BLOCK)
    pad = nb * BLOCK - shard
    if pad:
        x = torch.nn.functional.pad(x, (0, pad), value=float("-inf"))
    return x.view(rows, nb, BLOCK)


def _sample_in_shard(scaled: torch.Tensor, u_local: torch.Tensor):
    """Two-level Gumbel-max over a ``[rows, V_shard]`` f32 shard: the shard's
    logsumexp ``[rows, 1]`` and the sampled local column ``[rows, 1]``."""
    blocks = _blocks(scaled)
    nb = blocks.shape[1]
    block_lse = torch.logsumexp(blocks, dim=-1)
    shard_lse = torch.logsumexp(block_lse, dim=-1, keepdim=True)
    block = torch.argmax(block_lse + gumbel(u_local[:, :nb]), dim=-1, keepdim=True)
    ids = torch.arange(nb, dtype=block.dtype, device=scaled.device)
    in_block = torch.where(
        ids.view(1, nb, 1) == block.unsqueeze(-1),
        blocks,
        torch.full_like(blocks, float("-inf")),
    ).amax(dim=1)
    offset = torch.argmax(
        in_block + gumbel(u_local[:, nb : nb + BLOCK]), dim=-1, keepdim=True
    )
    return shard_lse, (block * BLOCK + offset).to(torch.int32)


def _f2i(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32).contiguous().view(torch.int32)


def _i2f(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.float32)


def _gather(payload: torch.Tensor, tp: int) -> torch.Tensor:
    rows, width = payload.shape
    return tensor_model_parallel_all_gather(payload, dim=-1).reshape(rows, tp, width)


def _select(table: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
    """``table[row, col[row]]`` (int32 ``[rows]``) without an HLO gather."""
    cols = torch.arange(table.shape[1], dtype=col.dtype, device=table.device)
    picked = torch.where(cols.unsqueeze(0) == col, table, torch.zeros_like(table))
    return picked.sum(dim=-1, dtype=torch.int32)


def verify(
    logits: torch.Tensor,
    vocab_start: torch.Tensor,
    target_rows: torch.Tensor,
    bonus_rows: torch.Tensor,
    draft_token_ids: torch.Tensor,
    target_temps: torch.Tensor,
    bonus_temps: torch.Tensor,
    u: torch.Tensor,
):
    """Per-slot decisions from shard logits.

    logits: ``[rows, V_shard]``; target_rows ``[T]`` / bonus_rows ``[B]``:
    row indices of the draft slots and the bonus slots; draft_token_ids
    ``[T]``; target_temps ``[T, 1]`` and bonus_temps ``[B, 1]``; u: shared
    uniforms ``[T + B, 1 + rng_width]`` (column 0: the accept test of draft
    slots).

    Returns ``accepted [T] bool``, ``recovered [T] int32``, ``bonus [B]
    int32``, ``target_argmax [T] int32``.
    """
    tp = get_tensor_model_parallel_world_size()
    shard = logits.shape[-1]
    t_rows = target_rows.shape[0]
    tl = torch.index_select(logits, 0, target_rows)
    bl = torch.index_select(logits, 0, bonus_rows)
    u_t = u[:t_rows]
    u_b = u[t_rows:]

    # Target rows.
    t_max, t_arg = torch.max(tl, dim=-1, keepdim=True)
    t_scaled = tl.to(torch.float32) / (target_temps.to(torch.float32) + TEMPERATURE_EPS)
    draft = draft_token_ids.to(torch.int32).view(-1, 1)
    local = draft - vocab_start
    owned = (draft >= 0) & (local >= 0) & (local < shard)
    cols = torch.arange(shard, dtype=torch.int32, device=logits.device).unsqueeze(0)
    is_draft = owned & (cols == local)
    neg_inf = torch.full_like(t_scaled, float("-inf"))
    draft_logit = torch.where(is_draft, t_scaled, neg_inf).amax(dim=-1, keepdim=True)
    full_lse = torch.logsumexp(t_scaled, dim=-1, keepdim=True)
    resid_lse, resid_col = _sample_in_shard(
        torch.where(is_draft, neg_inf, t_scaled), u_t[:, 1 + tp :]
    )
    t_payload = torch.cat(
        [
            _f2i(t_max),
            t_arg.to(torch.int32) + vocab_start,
            _f2i(full_lse),
            _f2i(draft_logit),
            _f2i(resid_lse),
            resid_col + vocab_start,
        ],
        dim=-1,
    )

    # Bonus rows: softmax(logits / T), T == 0 rows greedy.
    b_max, b_arg = torch.max(bl, dim=-1, keepdim=True)
    b_temps = bonus_temps.to(torch.float32)
    b_scaled = bl.to(torch.float32) / torch.where(b_temps <= SAMPLING_EPS, 1.0, b_temps)
    b_lse, b_col = _sample_in_shard(b_scaled, u_b[:, 1 + tp :])
    b_payload = torch.cat(
        [
            _f2i(b_max),
            b_arg.to(torch.int32) + vocab_start,
            _f2i(b_lse),
            b_col + vocab_start,
            torch.zeros_like(b_col),
            torch.zeros_like(b_col),
        ],
        dim=-1,
    )

    g = _gather(torch.cat([t_payload, b_payload], dim=0), tp)  # [T + B, tp, 6]
    gt, gb = g[:t_rows], g[t_rows:]

    # Greedy argmax: first max over ranks (lowest ids on ties).
    t_greedy = _select(gt[:, :, 1], torch.argmax(_i2f(gt[:, :, 0]), -1, keepdim=True))
    lse = torch.logsumexp(_i2f(gt[:, :, 2]), dim=-1)
    p_draft = torch.exp(_i2f(gt[:, :, 3]).amax(dim=-1) - lse)
    is_greedy = target_temps.view(-1) == 0
    valid = draft.view(-1) >= 0
    accepted = (
        torch.where(is_greedy, draft.view(-1) == t_greedy, u_t[:, 0] < p_draft) & valid
    )
    r_lse = _i2f(gt[:, :, 4])
    winner = torch.argmax(r_lse + gumbel(u_t[:, 1 : 1 + tp]), dim=-1, keepdim=True)
    recovered = _select(gt[:, :, 5], winner)
    has_mass = torch.any(r_lse > float("-inf"), dim=-1)
    recovered = torch.where(is_greedy | ~has_mass, t_greedy, recovered)

    b_greedy = _select(gb[:, :, 1], torch.argmax(_i2f(gb[:, :, 0]), -1, keepdim=True))
    b_winner = torch.argmax(
        _i2f(gb[:, :, 2]) + gumbel(u_b[:, 1 : 1 + tp]), dim=-1, keepdim=True
    )
    bonus = torch.where(
        b_temps.view(-1) <= SAMPLING_EPS, b_greedy, _select(gb[:, :, 3], b_winner)
    )
    return accepted, recovered, bonus, t_greedy


def token_logprobs(
    logits: torch.Tensor,
    vocab_start: torch.Tensor,
    token_ids: torch.Tensor,
    num_top: int = 0,
):
    """``gather_logprobs`` from shard logits. Per row: the token's raw logprob
    (logit minus the full-vocabulary logsumexp, in f32) and its rank (logits
    >= the token's), then the ``num_top`` largest logits' ids and logprobs
    (each rank's top ``num_top``, merged). token_ids: ``[rows, 1]``.

    Returns ``ids [rows, 1 + num_top] int32``, ``logprobs [rows, 1 + num_top]
    f32``, ``ranks [rows] int32``, the layout of the full-logits path."""
    tp = get_tensor_model_parallel_world_size()
    rows, shard = logits.shape
    tok = token_ids.to(torch.int32).view(-1, 1)
    local = tok - vocab_start
    owned = (local >= 0) & (local < shard)
    cols = torch.arange(shard, dtype=torch.int32, device=logits.device).unsqueeze(0)
    is_tok = owned & (cols == local)
    tok_logit = torch.where(
        is_tok,
        logits.to(torch.float32),
        torch.full_like(logits, float("-inf"), dtype=torch.float32),
    ).amax(dim=-1, keepdim=True)
    lse = torch.logsumexp(logits.to(torch.float32), dim=-1, keepdim=True)
    parts = [_f2i(tok_logit), _f2i(lse)]
    if num_top > 0:
        top_vals, top_cols = torch.topk(logits, num_top, dim=-1)
        parts += [_f2i(top_vals), top_cols.to(torch.int32) + vocab_start]
    g = _gather(torch.cat(parts, dim=-1), tp)
    tok_logit = _i2f(g[:, :, 0]).amax(dim=-1, keepdim=True)
    full_lse = torch.logsumexp(_i2f(g[:, :, 1]), dim=-1, keepdim=True)
    # The token's logit is a bf16 value: compare in the logits' dtype, as the
    # full-logits rank does.
    ge = (logits >= tok_logit.to(logits.dtype)).sum(dim=-1, dtype=torch.int32)
    ranks = tensor_model_parallel_all_reduce(ge)
    ids = tok
    logprobs = tok_logit - full_lse
    if num_top > 0:
        # Rank-major candidates: rank r holds ids [r V/tp, (r + 1) V/tp), each
        # rank's in descending order.
        cand_vals = _i2f(g[:, :, 2 : 2 + num_top].contiguous()).reshape(rows, -1)
        cand_ids = g[:, :, 2 + num_top : 2 + 2 * num_top].reshape(rows, -1)
        vals, pick = torch.topk(cand_vals, num_top, dim=-1)
        picked = torch.gather(cand_ids, -1, pick.to(torch.int64))
        ids = torch.cat([tok, picked], dim=-1)
        logprobs = torch.cat([logprobs, vals - full_lse], dim=-1)
    return ids, logprobs, ranks
