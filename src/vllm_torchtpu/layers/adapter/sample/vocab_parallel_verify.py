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
"""Non-greedy speculative verify on this rank's vocabulary shard.

With ``TPU_SAMPLER_VOCAB_PARALLEL_TARGET`` the target LM head returns each
rank's [rows, V/tp] shard of the logits and every full-vocabulary pass of the
verify runs on that shard. Only per-row values cross ranks:

1. the softmax statistics, all-gathered as f32[rows, 4]: the local max and
   the local sum of exp(z - local max) of the temperature-scaled row, and
   the raw logits' (max, global id) pair for the greedy fallback;
2. the top-p threshold search, one all-reduce of f32[2**radix_bits - 1,
   rows] per round (`top_k_top_p.vocab_parallel_topp_threshold`);
3. under real acceptance, one all-reduce of f32[2, draft rows]: the target
   probability of each draft (from the rank that owns its column) and the
   mass kept by top-p;
4. the draw, an exponential race on every shard whose (value, id) pairs go
   through the f32 pair exchange of `spec_decode.utils.vocab_parallel_argmax`.

Recovered rows (one a draft slot) and bonus rows (one a request) run as one
batch. Every rank draws the full-vocabulary uniforms of the default path from
the shared generator and slices its own columns, so each global column has its
own uniform, the same one on every rank, and the race over the union of the
shards is the full-vocabulary race. The accept decisions and the output
assembly are the rejection sampler's (`rejection_sampler.accepted_drafts`,
`rejection_sampler.assemble_rejection_output`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm_torchtpu.runner.vocab_parallel_target import VocabShardHead

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    TEMPERATURE_EPS,
    accepted_drafts,
    assemble_rejection_output,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    vocab_parallel_topp_threshold,
)
from vllm_torchtpu.layers.adapter.small_all_reduce_op import (
    small_all_gather_f32_or,
    small_all_reduce_f32_or,
)
from vllm_torchtpu.spec_decode.utils import (
    VocabParallelArgmax,
    _local_max,
    vocab_parallel_max_argmax,
)

# Threefry-2x32-20 constants (Salmon et al., SC'11 / Random123).
_THREEFRY_C240 = 0x1BD11BDA
_THREEFRY_ROTS = (13, 15, 26, 6, 17, 29, 16, 24)
_INV_2POW24 = 1.0 / 16777216.0


def shard_uniforms_threefry(
    rows: int,
    width: int,
    vocab_start: torch.Tensor,
    key_bits: torch.Tensor,
) -> torch.Tensor:
    """Stateless per-shard uniform f32 draws in [0, 1) of shape [rows, width].

    Uses Threefry-2x32-20 keyed by 4 shared int32 words (identical across TP
    ranks) and counter (row_id, global_col_pair), so each rank generates ONLY
    its own [rows, V/tp] columns (saving the full [rows, V] RNG materialization
    and cross-column slice) while every global column gets an independent draw
    invariant to TP partitioning whenever ``width`` is even.
    """
    device = key_bits.device
    half = (width + 1) // 2
    # Each float32 uniform in [0, 1) has 23 uniform mantissa bits in [0..22];
    # shifting one word left by 9 and XORing yields 32 uniform bits per key.
    k0 = (key_bits[0] << 9) ^ key_bits[1]
    k1 = (key_bits[2] << 9) ^ key_bits[3]
    k2 = k0 ^ k1 ^ _THREEFRY_C240
    ks = (k0, k1, k2)

    row_id = torch.arange(rows, dtype=torch.int32, device=device).unsqueeze(1)
    col = (
        vocab_start.to(torch.int32).reshape(())
        + torch.arange(half, dtype=torch.int32, device=device)
    ).unsqueeze(0)

    x0 = row_id + k0
    x1 = col + k1
    for r in range(20):
        rot = _THREEFRY_ROTS[r & 7]
        mask = (1 << rot) - 1
        x0 = x0 + x1
        x1 = ((x1 << rot) | ((x1 >> (32 - rot)) & mask)) ^ x0
        if (r & 3) == 3:
            s = (r + 1) >> 2
            x0 = x0 + ks[s % 3]
            x1 = x1 + ks[(s + 1) % 3] + s

    u0 = ((x0 >> 8) & 0x00FFFFFF).to(torch.float32) * _INV_2POW24
    u1 = ((x1 >> 8) & 0x00FFFFFF).to(torch.float32) * _INV_2POW24
    # Concat halves instead of interleaving (stack+reshape) to avoid XLA
    # layout-relayout copies across [rows, width] on TPU while keeping every
    # (row, column) uniform i.i.d. across all shards.
    u = torch.cat((u0, u1), dim=-1)
    if 2 * half > width:
        u = u[:, :width]
    return u


def _find_dynamic_slice():
    """torch_tpu's dynamic slice op (tpu::dynamic_slice, tpu::_dynamic_slice
    from torch_tpu 0.2.0), or None without torch_tpu."""
    for name in ("dynamic_slice", "_dynamic_slice"):
        try:
            return getattr(torch.ops.tpu, name)
        except (AttributeError, RuntimeError):
            continue
    return None


def register_dynamic_slice_fake() -> None:
    """Gives torch_tpu's dynamic slice op the fake kernel Dynamo traces with
    (torch_tpu registers only its TPU kernel) and resolves `_DYNAMIC_SLICE`.

    A no-op without torch_tpu and when a fake kernel is already registered."""
    global _DYNAMIC_SLICE
    _DYNAMIC_SLICE = _find_dynamic_slice()
    if _DYNAMIC_SLICE is None:
        return
    try:

        @torch.library.register_fake(_DYNAMIC_SLICE._qualified_op_name)
        def _(input, start_indices, slice_sizes):
            return input.new_empty(list(slice_sizes))

    except RuntimeError:
        pass


_DYNAMIC_SLICE = None
register_dynamic_slice_fake()


def _columns_from(u: torch.Tensor, start: torch.Tensor, width: int) -> torch.Tensor:
    """u[:, start:start + width] for a 0-d or one-element int ``start``: a
    dynamic slice of the last dimension (a gather of those columns when
    torch_tpu has no dynamic slice op)."""
    if u.device.type == "cpu":
        return u.narrow(1, int(start), width)
    start = start.to(torch.int32).reshape(())
    if _DYNAMIC_SLICE is None:
        columns = start + torch.arange(width, dtype=torch.int32, device=u.device)
        return torch.index_select(u, 1, columns)
    return _DYNAMIC_SLICE(u, [torch.zeros_like(start), start], [u.shape[0], width])


def shard_columns(
    u: torch.Tensor,
    vocab_start: torch.Tensor,
    width: int,
    tp_size: int,
    minor_slice: bool = False,
) -> torch.Tensor:
    """This rank's columns [vocab_start, vocab_start + width) of a [rows, V]
    full-vocabulary draw, V <= tp_size * width (columns past V, the padding
    of the last shards, come back as 0.5).

    ``vocab_start`` is a device int32 scalar (`utils.with_device_vocab_start`),
    so the program is the same on every rank. ``minor_slice``
    (TPU_SAMPLER_VP_UNIFORM_SLICE) takes the columns with a dynamic slice of
    the last dimension instead of the [rows, tp_size, width] view, which XLA
    relayouts when width is not a multiple of 128; same values."""
    rows, vocab = u.shape
    if vocab < tp_size * width:
        u = torch.nn.functional.pad(u, (0, tp_size * width - vocab), value=0.5)
    if minor_slice:
        return _columns_from(u, vocab_start, width)
    rank = (vocab_start // width).to(torch.int64).view(1)
    return torch.index_select(u.view(rows, tp_size, width), 1, rank).view(rows, width)


def race_on_shard(
    probs: torch.Tensor,
    kept: torch.Tensor | None,
    excluded: torch.Tensor,
    u: torch.Tensor,
    vocab_start: torch.Tensor,
    num_org_local: int,
    tp_size: int,
    use_small_coll: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The exponential race of the rejection sampler's recovered token,
    p / E with E = -log(u), over the kept columns of every shard with the
    ``excluded`` id (-1: none) left out. ``probs``/``kept``/``u`` are this
    rank's [rows, V/tp] columns. Returns the winning value (f32 [rows], 0 when
    no column has mass) and its global id (int32 [rows]), ties to the lowest
    id."""
    f32 = torch.float32
    tiny = torch.finfo(f32).tiny
    width = probs.shape[-1]
    u = torch.clamp(u, min=tiny, max=1.0 - torch.finfo(f32).eps)
    exp_noise = -torch.log(u)
    column = torch.arange(width, device=probs.device).unsqueeze(0)
    not_excluded = column != (excluded - vocab_start).unsqueeze(-1)
    mask = not_excluded if kept is None else (kept & not_excluded)
    residual = torch.where(mask, probs, 0.0)
    info = VocabParallelArgmax(
        org_vocab_start=vocab_start, num_org_local=num_org_local, tp_size=tp_size
    )
    scores = residual / (exp_noise + tiny)
    if use_small_coll:
        from vllm.distributed import tensor_model_parallel_all_gather

        local_max, local_idx = _local_max(scores, info)
        rows = local_max.shape[0]
        pair = torch.cat(
            [local_max.float(), (local_idx + info.org_vocab_start).float()], dim=-1
        )
        gathered = small_all_gather_f32_or(
            pair,
            tp_size,
            lambda t: tensor_model_parallel_all_gather(t, dim=0),
        ).view(tp_size, rows, 2)
        best_rank = torch.argmax(gathered[..., 0], dim=0, keepdim=True)
        best = torch.gather(gathered, 0, best_rank.unsqueeze(-1).expand(1, rows, 2))
        return best[0, :, 0], best[0, :, 1].to(torch.int32)
    return vocab_parallel_max_argmax(scores, info)


def sample_on_shard(
    logits: torch.Tensor,
    divisor: torch.Tensor,
    top_p: torch.Tensor,
    excluded: torch.Tensor,
    is_greedy: torch.Tensor,
    uniforms: Sequence[torch.Tensor],
    vocab_start: torch.Tensor,
    num_org_local: int,
    tp_size: int,
    radix_bits: int,
    draft_rows: int | None = None,
    uniforms_on_shard: bool = False,
    need_top_p: bool = True,
    topp_low_skip_bits: int = 0,
    use_small_coll: bool = False,
    precomputed_stats: torch.Tensor | None = None,
    probs_padded256: bool = False,
    rng_key: torch.Tensor | None = None,
    verify_meta: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """One token a row from this rank's [rows, V/tp] logit shard; the same
    tokens on every rank.

    Each row samples p = softmax(logits / divisor) restricted to its top-p set
    with its ``excluded`` id (-1: none) left out, by the exponential race on
    ``uniforms``: full-vocabulary draws whose rows, stacked, are the logits
    rows, of which this rank uses its own columns. A greedy row, and a row
    with no mass left, takes the raw logits' argmax.

    With ``draft_rows``, the first that many rows are draft slots whose
    ``excluded`` id is their draft, and the second return value is the
    target probability of each draft after top-p, renormalised over the kept
    set (0 for a placeholder draft or one outside the set).

    With ``uniforms_on_shard`` the ``uniforms`` are already this rank's
    [rows, V/tp] columns.
    """
    from vllm.distributed import (
        tensor_model_parallel_all_gather,
        tensor_model_parallel_all_reduce,
    )

    f32 = torch.float32
    width = logits.shape[-1]
    device = logits.device
    if precomputed_stats is not None:
        payload = precomputed_stats
        scaled = None
    else:
        scaled = logits.to(f32) / divisor.unsqueeze(-1)
        raw = logits
        if num_org_local < width:
            real = torch.arange(width, device=device) < num_org_local
            scaled = torch.where(real, scaled, float("-inf"))
            raw = torch.where(real, raw, float("-inf"))

        # Softmax statistics and the raw (max, id) pair, one exchange.
        local_max = scaled.amax(dim=-1)
        local_sum = torch.sum(torch.exp(scaled - local_max.unsqueeze(-1)), dim=-1)
        local_sum = torch.where(local_max == float("-inf"), 0.0, local_sum)
        raw_idx = torch.argmax(raw, dim=-1, keepdim=True)
        raw_max = torch.gather(raw, -1, raw_idx).to(f32)
        payload = torch.cat(
            [
                local_max.unsqueeze(-1),
                local_sum.unsqueeze(-1),
                raw_max,
                (raw_idx + vocab_start).to(f32),
            ],
            dim=-1,
        )
    rows = payload.shape[0]
    if use_small_coll:
        stats = small_all_gather_f32_or(
            payload,
            tp_size,
            lambda t: tensor_model_parallel_all_gather(t, dim=0),
        ).view(tp_size, rows, 4)
    else:
        stats = tensor_model_parallel_all_gather(payload, dim=0).view(tp_size, rows, 4)
    row_max = stats[..., 0].amax(dim=0)
    safe_row_max = torch.where(
        row_max == float("-inf"), torch.zeros_like(row_max), row_max
    )
    row_sum = torch.sum(stats[..., 1] * torch.exp(stats[..., 0] - safe_row_max), dim=0)
    best_rank = torch.argmax(stats[..., 2], dim=0, keepdim=True)
    raw_argmax = torch.gather(stats[..., 3], 0, best_rank).view(rows).to(torch.int32)
    if scaled is None:
        safe_row_sum = torch.where(row_sum == 0, torch.ones_like(row_sum), row_sum)
        probs = torch.exp(
            logits.to(f32) / divisor.unsqueeze(-1) - safe_row_max.unsqueeze(-1)
        ) / safe_row_sum.unsqueeze(-1)
    else:
        probs = torch.exp(scaled - row_max.unsqueeze(-1)) / row_sum.unsqueeze(-1)

    # Top-p; rows with top_p >= 1 keep every column.
    threshold: torch.Tensor | None = None
    if need_top_p:
        threshold = vocab_parallel_topp_threshold(
            probs,
            top_p,
            radix_bits,
            low_skip_bits=topp_low_skip_bits,
            use_small_coll=use_small_coll,
            probs_padded256=probs_padded256,
        )

    if (
        use_small_coll
        and device.type == "tpu"
        and torch.compiler.is_compiling()
        and rng_key is not None
    ):
        from vllm_torchtpu.kernels.vp_spec_verify_pallas import MAX_N_PAD
        from vllm_torchtpu.layers.adapter.sample.vp_spec_verify_ops import (
            get_vp_post_topp_race_and_mass_op,
        )

        rem = probs.shape[-1] % 256
        probs_256 = (
            probs
            if (probs_padded256 and rem == 0) or rem == 0
            else torch.nn.functional.pad(probs, (0, 256 - rem))
        )
        if 0 < probs_256.shape[-1] <= MAX_N_PAD:
            if threshold is not None:
                eff_thr = torch.where(
                    top_p >= 1.0,
                    torch.full_like(threshold, float("-inf")),
                    threshold,
                )
            else:
                eff_thr = torch.full((rows,), float("-inf"), dtype=f32, device=device)
            excl_i32 = excluded.to(torch.int32)
            excl_raw = excl_i32 - vocab_start.to(torch.int32).reshape(())
            excl_owned = (excl_i32 >= 0) & (excl_raw >= 0) & (excl_raw < num_org_local)
            local_excl = torch.where(
                excl_owned, excl_raw, torch.full_like(excl_raw, -1)
            )
            if verify_meta is not None and verify_meta.shape[0] >= 3:
                meta3 = verify_meta[:3]
            else:
                vs_1d = vocab_start.to(torch.int32).reshape(1)
                meta3 = torch.cat(
                    [
                        torch.full_like(vs_1d, num_org_local),
                        vs_1d,
                        torch.full_like(vs_1d, width),
                    ]
                )
            post_payload = get_vp_post_topp_race_and_mass_op()(
                probs_256, eff_thr, local_excl, rng_key, meta3
            )
            gathered = small_all_gather_f32_or(
                post_payload,
                tp_size,
                lambda t: tensor_model_parallel_all_gather(t, dim=0),
            ).view(tp_size, rows, 4)
            best_race_rank = torch.argmax(gathered[..., 2], dim=0, keepdim=True)
            race_max = torch.gather(gathered[..., 2], 0, best_race_rank).squeeze(0)
            race_id = (
                torch.gather(gathered[..., 3], 0, best_race_rank)
                .squeeze(0)
                .to(torch.int32)
            )
            target_token_probs: torch.Tensor | None = None
            if draft_rows is not None:
                sum_draft = torch.sum(gathered[:, :draft_rows, 0], dim=0)
                if need_top_p:
                    sum_mass = torch.sum(gathered[:, :draft_rows, 1], dim=0)
                    target_token_probs = sum_draft / sum_mass
                else:
                    target_token_probs = sum_draft
            sampled = torch.where(is_greedy | ~(race_max > 0), raw_argmax, race_id)
            return sampled, target_token_probs

    if threshold is not None:
        kept: torch.Tensor | None = (probs >= threshold.unsqueeze(-1)) | (
            top_p >= 1.0
        ).unsqueeze(-1)
    else:
        kept = None

    target_token_probs = None
    if draft_rows is not None:
        drafts = excluded[:draft_rows]
        local_col = drafts - vocab_start
        owned = (drafts >= 0) & (local_col >= 0) & (local_col < num_org_local)
        safe_col = local_col.clamp(min=0, max=width - 1).unsqueeze(-1)
        draft_probs = probs[:draft_rows]
        if kept is None:
            draft_prob = torch.where(
                owned,
                torch.gather(draft_probs, -1, safe_col).squeeze(-1),
                0.0,
            )
            if use_small_coll:
                target_token_probs = small_all_reduce_f32_or(
                    draft_prob, tensor_model_parallel_all_reduce
                )
            else:
                target_token_probs = tensor_model_parallel_all_reduce(draft_prob)
        else:
            draft_kept = kept[:draft_rows]
            draft_prob = torch.where(
                owned & torch.gather(draft_kept, -1, safe_col).squeeze(-1),
                torch.gather(draft_probs, -1, safe_col).squeeze(-1),
                0.0,
            )
            kept_mass = torch.sum(torch.where(draft_kept, draft_probs, 0.0), dim=-1)
            stacked = torch.stack([draft_prob, kept_mass])
            if use_small_coll:
                summed = small_all_reduce_f32_or(
                    stacked, tensor_model_parallel_all_reduce
                )
            else:
                summed = tensor_model_parallel_all_reduce(stacked)
            target_token_probs = summed[0] / summed[1]

    if uniforms_on_shard:
        u = uniforms[0] if len(uniforms) == 1 else torch.cat(list(uniforms))
    else:
        u = torch.cat([shard_columns(x, vocab_start, width, tp_size) for x in uniforms])
    race_max, race_id = race_on_shard(
        probs,
        kept,
        excluded,
        u,
        vocab_start,
        num_org_local,
        tp_size,
        use_small_coll=use_small_coll,
    )
    sampled = torch.where(is_greedy | ~(race_max > 0), raw_argmax, race_id)
    return sampled, target_token_probs


def vocab_parallel_spec_verify(
    shard_logits: torch.Tensor,
    target_logits_indices: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor | None,
    bonus_u: torch.Tensor | None,
    vocab_start: torch.Tensor,
    num_org_local: int,
    tp_size: int,
    max_draft_tokens: int,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    radix_bits: int,
    bonus_greedy_temperature: float,
    verify_rows: int = 0,
    uniform_slice: bool = False,
    need_top_p: bool = True,
    topp_low_skip_bits: int = 0,
    use_small_coll: bool = False,
    rng_key: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bonus sampling and draft rejection of one verify chunk from this rank's
    logit shard; the rejection sampler's [requests, max_draft_tokens + 1]
    output, the same on every rank.

    Args:
      shard_logits: [logits rows, V/tp] this rank's columns of the chunk's
        logits, padding columns (past ``num_org_local``) included.
      target_logits_indices / bonus_logits_indices: the draft slots' and the
        requests' rows of ``shard_logits``.
      draft_token_ids, segment_ids, group_indices: per draft slot.
      num_draft_tokens: per request.
      temperatures / top_p: [requests, 1] per request.
      accept_u: [draft slots] uniforms of the accept test.
      recover_u / bonus_u: [draft slots, V] and [requests, V] full-vocabulary
        uniforms; this rank uses its own columns. May be None when ``rng_key``
        is given (per-shard Threefry uniforms).
      vocab_start: device int32 scalar, the global id of local column 0.
      num_org_local: local columns that are real vocabulary.
      tp_size: ranks the vocabulary is split over.
      synthetic_conditional_rates / synthetic_mode: synthetic acceptance.
      radix_bits: bits of the top-p threshold resolved per round.
      bonus_greedy_temperature: a bonus row at or below this temperature is
        greedy (SAMPLING_EPS of the default bonus sampler); a recovered row is
        greedy at temperature 0, as in the rejection sampler.
      verify_rows: static (TPU_SAMPLER_VERIFY_TRIM_ROWS); keep only the first
        that many draft slots, which hold every real one.
      uniform_slice: static (TPU_SAMPLER_VP_UNIFORM_SLICE); take this rank's
        uniform columns by a dynamic slice of the last dimension
        (`shard_columns`), before the verify_rows trim of ``recover_u``: a row
        slice of the full draw first would copy the trimmed rows at full width.
      need_top_p: static; when False, skip the top-p threshold search.
      topp_low_skip_bits: static (TPU_SAMPLER_VP_TOPP_LOW_SKIP_BITS); low f32
        mantissa bits skipped in the top-p radix search.
      use_small_coll: static (TPU_SAMPLER_VP_SMALL_COLL); route tiny f32
        collectives through the Pallas VMEM small collectives when armed.
      rng_key: optional int32[4] shared key; when given, draw only this rank's
        [num_slots + batch_size, V/tp] uniforms via ``shard_uniforms_threefry``.
    """
    if verify_rows:
        target_logits_indices = target_logits_indices[:verify_rows]
        draft_token_ids = draft_token_ids[:verify_rows]
        segment_ids = segment_ids[:verify_rows]
        group_indices = group_indices[:verify_rows]
        accept_u = accept_u[:verify_rows]
        if not uniform_slice and recover_u is not None:
            recover_u = recover_u[:verify_rows]
    num_slots = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    f32 = torch.float32

    draft_token_ids = draft_token_ids.to(torch.int64)
    # A padding slot's segment id may be the request count.
    safe_segment_ids = segment_ids.to(torch.int64).clamp(min=0, max=batch_size - 1)
    req_temperatures = temperatures.squeeze(-1)
    req_top_p = top_p.squeeze(-1).to(f32)
    slot_temperatures = req_temperatures[safe_segment_ids]

    # One row a draft slot (its recovered token), then one a request (its
    # bonus token), with the rejection sampler's and the bonus sampler's
    # temperature scaling and greedy rule.
    logits = torch.index_select(
        shard_logits, 0, torch.cat([target_logits_indices, bonus_logits_indices])
    )
    divisor = torch.cat(
        [
            slot_temperatures.to(f32) + TEMPERATURE_EPS,
            torch.where(
                req_temperatures == 0,
                torch.ones_like(req_temperatures),
                req_temperatures,
            ).to(f32),
        ]
    )
    is_greedy = torch.cat(
        [slot_temperatures == 0, req_temperatures <= bonus_greedy_temperature]
    )
    excluded = torch.cat(
        [
            draft_token_ids.clamp(min=-1),
            torch.full(
                (batch_size,), -1, dtype=torch.int64, device=draft_token_ids.device
            ),
        ]
    )
    if rng_key is not None:
        if (
            use_small_coll
            and shard_logits.device.type == "tpu"
            and torch.compiler.is_compiling()
        ):
            uniforms: tuple[torch.Tensor, ...] = ()
            use_on_shard = True
        else:
            width = shard_logits.shape[-1]
            uniforms = (
                shard_uniforms_threefry(
                    num_slots + batch_size, width, vocab_start, rng_key
                ),
            )
            use_on_shard = True
    else:
        assert recover_u is not None
        assert bonus_u is not None
        uniforms = (recover_u, bonus_u)
        if uniform_slice:
            width = shard_logits.shape[-1]
            uniforms = (
                shard_columns(recover_u, vocab_start, width, tp_size, True)[:num_slots],
                shard_columns(bonus_u, vocab_start, width, tp_size, True),
            )
        use_on_shard = uniform_slice
    sampled, target_token_probs = sample_on_shard(
        logits,
        divisor,
        torch.cat([req_top_p[safe_segment_ids], req_top_p]),
        excluded,
        is_greedy,
        uniforms,
        vocab_start,
        num_org_local,
        tp_size,
        radix_bits,
        draft_rows=None if synthetic_mode else num_slots,
        uniforms_on_shard=use_on_shard,
        need_top_p=need_top_p,
        topp_low_skip_bits=topp_low_skip_bits,
        use_small_coll=use_small_coll,
        rng_key=rng_key,
    )
    # The raw argmax of a greedy draft row is its sampled token.
    accepted = accepted_drafts(
        draft_token_ids,
        is_greedy[:num_slots],
        sampled[:num_slots],
        target_token_probs,
        accept_u,
        group_indices,
        synthetic_conditional_rates,
        synthetic_mode,
    )
    return assemble_rejection_output(
        draft_token_ids,
        accepted,
        sampled[:num_slots],
        num_draft_tokens,
        sampled[num_slots:],
        segment_ids,
        group_indices,
        max_draft_tokens,
    )


def vocab_parallel_spec_verify_from_hidden(
    hidden_states: torch.Tensor,
    logits_row_map: torch.Tensor,
    target_logits_indices: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor | None,
    bonus_u: torch.Tensor | None,
    head: VocabShardHead,
    max_draft_tokens: int,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    radix_bits: int,
    bonus_greedy_temperature: float,
    verify_rows: int = 0,
    uniform_slice: bool = False,
    need_top_p: bool = True,
    topp_low_skip_bits: int = 0,
    use_small_coll: bool = False,
    rng_key: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused target ``lm_head`` + vocabulary-parallel speculative verification
    directly from ``hidden_states`` and ``logits_row_map``."""
    from vllm_torchtpu.runner.vocab_parallel_target import (
        shard_logits_and_verify_stats,
    )

    if verify_rows:
        target_logits_indices = target_logits_indices[:verify_rows]
        draft_token_ids = draft_token_ids[:verify_rows]
        segment_ids = segment_ids[:verify_rows]
        group_indices = group_indices[:verify_rows]
        accept_u = accept_u[:verify_rows]
        if not uniform_slice and recover_u is not None:
            recover_u = recover_u[:verify_rows]
    num_slots = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    f32 = torch.float32

    draft_token_ids = draft_token_ids.to(torch.int64)
    safe_segment_ids = segment_ids.to(torch.int64).clamp(min=0, max=batch_size - 1)
    req_temperatures = temperatures.squeeze(-1)
    req_top_p = top_p.squeeze(-1).to(f32)
    slot_temperatures = req_temperatures[safe_segment_ids]

    slot_and_bonus = torch.cat([target_logits_indices, bonus_logits_indices])
    mapped_rows = torch.index_select(
        logits_row_map,
        0,
        slot_and_bonus.clamp(0, logits_row_map.shape[0] - 1),
    ).clamp(0, hidden_states.shape[0] - 1)
    x_rows = torch.index_select(hidden_states, 0, mapped_rows)

    divisor = torch.cat(
        [
            slot_temperatures.to(f32) + TEMPERATURE_EPS,
            torch.where(
                req_temperatures == 0,
                torch.ones_like(req_temperatures),
                req_temperatures,
            ).to(f32),
        ]
    )
    is_greedy = torch.cat(
        [slot_temperatures == 0, req_temperatures <= bonus_greedy_temperature]
    )
    excluded = torch.cat(
        [
            draft_token_ids.clamp(min=-1),
            torch.full(
                (batch_size,), -1, dtype=torch.int64, device=draft_token_ids.device
            ),
        ]
    )

    logits_pad, stats_payload = shard_logits_and_verify_stats(head, x_rows, divisor)
    pad_width = logits_pad.shape[-1]

    if rng_key is not None:
        if (
            use_small_coll
            and logits_pad.device.type == "tpu"
            and torch.compiler.is_compiling()
        ):
            uniforms: tuple[torch.Tensor, ...] = ()
            use_on_shard = True
        else:
            uniforms = (
                shard_uniforms_threefry(
                    num_slots + batch_size, pad_width, head.vocab_start, rng_key
                ),
            )
            use_on_shard = True
    else:
        assert recover_u is not None
        assert bonus_u is not None
        u_rec = shard_columns(
            recover_u, head.vocab_start, head.width, head.tp_size, uniform_slice
        )[:num_slots]
        u_bon = shard_columns(
            bonus_u, head.vocab_start, head.width, head.tp_size, uniform_slice
        )
        u_cat = torch.cat([u_rec, u_bon], dim=0)
        if pad_width > head.width:
            u_cat = torch.nn.functional.pad(
                u_cat, (0, pad_width - head.width), value=0.5
            )
        uniforms = (u_cat,)
        use_on_shard = True

    sampled, target_token_probs = sample_on_shard(
        logits_pad,
        divisor,
        torch.cat([req_top_p[safe_segment_ids], req_top_p]),
        excluded,
        is_greedy,
        uniforms,
        head.vocab_start,
        head.num_org_local,
        head.tp_size,
        radix_bits,
        draft_rows=None if synthetic_mode else num_slots,
        uniforms_on_shard=use_on_shard,
        need_top_p=need_top_p,
        topp_low_skip_bits=topp_low_skip_bits,
        use_small_coll=use_small_coll,
        precomputed_stats=stats_payload,
        probs_padded256=True,
        rng_key=rng_key,
        verify_meta=head.verify_meta,
    )
    accepted = accepted_drafts(
        draft_token_ids,
        is_greedy[:num_slots],
        sampled[:num_slots],
        target_token_probs,
        accept_u,
        group_indices,
        synthetic_conditional_rates,
        synthetic_mode,
    )
    return assemble_rejection_output(
        draft_token_ids,
        accepted,
        sampled[:num_slots],
        num_draft_tokens,
        sampled[num_slots:],
        segment_ids,
        group_indices,
        max_draft_tokens,
    )
