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
"""Pure stateless PyTorch ops for Qwen4Exp n-gram PLE."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_MASK64 = (1 << 64) - 1
MAX_INT64 = (1 << 63) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PLE_LAYER_PRIME = 10007
_SMALLEST_PRIME = 2


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def layer_multipliers(
    vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> list[int]:
    """Odd hash multipliers small enough that token * multiplier fits int64.

    Same values as upstream's ``Qwen4ExpNGramEmbedding._make_layer_multipliers``.
    """
    half_bound = max(1, MAX_INT64 // max(vocab_size, 1) // 2)
    base_seed = seed + _PLE_LAYER_PRIME * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return multipliers


def _is_prime(value: int) -> bool:
    if value < _SMALLEST_PRIME:
        return False
    if value % _SMALLEST_PRIME == 0:
        return value == _SMALLEST_PRIME
    return all(value % divisor for divisor in range(3, math.isqrt(value) + 1, 2))


def head_vocab_sizes(
    ngram_vocab_size_base: int, ngram_heads: int, ple_layer_index: int
) -> list[int]:
    """Each head hashes into its own prime-sized slice of the table.

    Same values as upstream's ``Qwen4ExpNGramEmbedding._make_vocab_layout``,
    with trial division in place of its Miller-Rabin test: the primes sit just
    above ngram_vocab_size_base (2e7 in the released checkpoint).
    """
    sizes = []
    prime = ngram_vocab_size_base - 1
    for _ in range((ple_layer_index + 1) * ngram_heads):
        prime += 1
        while not _is_prime(prime):
            prime += 1
        sizes.append(prime)
    return sizes[ple_layer_index * ngram_heads :]


def token_requests(
    query_start_loc: torch.Tensor, num_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each token's request and its offset within that request's chunk.

    Marks the interior request starts and takes a cumsum, the form
    layers/core/mamba_utils.token_sequence_ids measured as cheaper on TPU than a
    [num_tokens, num_reqs] comparison. Starts at or past ``num_tokens`` land
    in a dropped overflow slot, and batch padding maps to the last request.
    """
    num_reqs = query_start_loc.numel() - 1
    query_start_loc = query_start_loc.to(torch.int32)
    starts = query_start_loc[1:num_reqs].clamp(max=num_tokens)
    marks = torch.zeros(
        num_tokens + 1, dtype=torch.int32, device=query_start_loc.device
    )
    marks.index_add_(0, starts, torch.ones_like(starts))
    request = marks[:num_tokens].cumsum(0, dtype=torch.int32).clamp(max=num_reqs - 1)
    positions = torch.arange(
        num_tokens, dtype=torch.int32, device=query_start_loc.device
    )
    return request, positions - query_start_loc[request]


def ngram_ids(
    input_ids: torch.Tensor,
    ngram_context: torch.Tensor,
    request: torch.Tensor,
    chunk_pos: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    *,
    eos_token_id: int,
    heads_per_ngram: int,
) -> torch.Tensor:
    """Table rows for every head of every token, shape [num_tokens, heads].

    ``ngram_context[r]`` holds the tokens just before request ``r``'s chunk,
    oldest first, with EOS where the request has none; ``request`` and
    ``chunk_pos`` come from token_requests. Follows upstream's
    ``_ple_ngram_ids_kernel``, reading in-step predecessors as static shifts.
    """
    tokens = input_ids.long()
    context = ngram_context.long()
    num_tokens = tokens.shape[0]
    context_len = context.shape[-1]

    # Walk predecessors from newest to oldest. Everything behind an EOS reads
    # as EOS, which is how the reference resets the n-gram history.
    eos = torch.full_like(tokens, eos_token_id)
    crossed = torch.zeros_like(tokens, dtype=torch.bool)
    mixed = tokens * multipliers[0]
    blocks = []
    for shift in range(1, context_len + 1):
        from_step = F.pad(tokens, (shift, 0))[:num_tokens]
        from_context = context[
            request, (context_len - shift + chunk_pos).clamp(0, context_len - 1)
        ]
        token = torch.where(chunk_pos >= shift, from_step, from_context)
        token = torch.where(crossed, eos, token)
        crossed = crossed | (token == eos_token_id)
        # Each product fits int64 (see layer_multipliers), so the XOR stays
        # non-negative and the remainder matches the reference.
        mixed = torch.bitwise_xor(mixed, token * multipliers[shift])
        heads = slice((shift - 1) * heads_per_ngram, shift * heads_per_ngram)
        blocks.append(
            torch.remainder(mixed.unsqueeze(-1), vocab_sizes[heads]) + offsets[heads]
        )
    return torch.cat(blocks, dim=-1)


def ragged_tail(
    rows: torch.Tensor,
    history: torch.Tensor,
    query_start_loc: torch.Tensor,
    ends: torch.Tensor,
) -> torch.Tensor:
    """Returns each request's trailing history rows updated with its chunk.

    Takes the last ``history.shape[1]`` rows of each request's history followed
    by the first ``ends[r]`` rows of its chunk. ``rows`` is [num_tokens, ...]
    and ``history`` is [num_reqs, length, ...], oldest first. With ``ends`` as
    the query lengths this is the history the next chunk starts from.
    """
    num_tokens = rows.shape[0]
    num_reqs, length = history.shape[:2]
    starts = query_start_loc[:-1].to(torch.int32)
    steps = torch.arange(length, dtype=torch.int32, device=rows.device)
    source = ends.to(torch.int32).unsqueeze(1) - length + steps
    from_step = rows[(starts.unsqueeze(1) + source).clamp(0, num_tokens - 1)]
    from_history = history[
        torch.arange(num_reqs, dtype=torch.int32, device=rows.device).unsqueeze(1),
        (length + source).clamp(0, length - 1),
    ]
    valid = (source >= 0).view(*source.shape, *([1] * (rows.dim() - 1)))
    return torch.where(valid, from_step.to(history.dtype), from_history)


def dilated_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    dilation: int,
    windows: torch.Tensor,
    query_start_loc: torch.Tensor,
    request: torch.Tensor,
    chunk_pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs depthwise causal conv over a ragged batch with carried windows.

    ``weight`` is [channels, kernel]. ``windows[r]`` holds request ``r``'s last
    (kernel - 1) * dilation inputs, oldest first, and must be zero when the
    request has no history. Taps that reach back past the chunk start read the
    window instead of ``x``. Returns the conv output before its activation and
    each request's new window. Follows the taps and window shift of upstream's
    ``ple_conv`` prefill kernel and write-back, without touching storage.
    """
    num_tokens, channels = x.shape
    kernel = weight.shape[-1]
    history = (kernel - 1) * dilation
    num_reqs = query_start_loc.numel() - 1
    if windows.shape != (num_reqs, history, channels):
        raise ValueError(
            f"PLE conv windows have shape {tuple(windows.shape)}; expected "
            f"(num_reqs, (kernel - 1) * dilation, channels) = "
            f"({num_reqs}, {history}, {channels})."
        )
    query_start_loc = query_start_loc.to(torch.int32)

    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for tap in range(kernel):
        back = history - tap * dilation
        source = chunk_pos - back
        from_step = F.pad(x, (0, 0, back, 0))[:num_tokens]
        from_window = windows[request, (history + source).clamp(0, history - 1)]
        rows = torch.where((source >= 0).unsqueeze(-1), from_step, from_window)
        out = out + rows.float() * weight[:, tap].float()

    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    return out.to(x.dtype), ragged_tail(x, windows, query_start_loc, query_lens)


def ple_spec_read_blocks(
    state_blocks: torch.Tensor,
    checkpoint_blocks: torch.Tensor,
    slot_read_offsets: torch.Tensor,
) -> torch.Tensor:
    """Block each request resumes its PLE state from under speculative decoding.

    Under speculative decoding each request owns one checkpoint block per
    verify-window position and resumes from the slot its last verify step
    accepted, matching the GDN kernel (``kernels/gdn/v3/metadata.py``).
    """
    accepted = (
        slot_read_offsets[state_blocks]
        .to(torch.int64)
        .clamp(0, checkpoint_blocks.shape[1] - 1)
    )
    return checkpoint_blocks.gather(1, accepted.unsqueeze(1)).squeeze(1)


def ple_checkpoint_plan(
    checkpoint_blocks: torch.Tensor,
    query_lens: torch.Tensor,
    num_windowed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Speculative PLE checkpoint writes as (blocks, ends), each [slots, num_reqs].

    Slot ``t`` of a request takes its state after ``ends[t]`` query tokens.
    A decode or verify window checkpoints after each of its tokens; a prefill
    chunk only after its last one, in slot 0. Any slot the request does not
    fill writes the pool's null block 0, matching ``StateOutBufferedRef`` in
    ``kernels/gdn/v3/memory_ref.py``.
    """
    num_reqs = query_lens.shape[0]
    blocks = checkpoint_blocks[:num_reqs].T
    slots = torch.arange(
        blocks.shape[0], dtype=query_lens.dtype, device=query_lens.device
    ).unsqueeze(1)
    requests = torch.arange(num_reqs, dtype=query_lens.dtype, device=query_lens.device)
    # Windowed requests (decodes, then verify windows) lead the batch.
    is_window = requests < num_windowed
    ends = torch.where(is_window, (slots + 1).minimum(query_lens), query_lens)
    filled = torch.where(is_window, slots < query_lens, (slots == 0) & (query_lens > 0))
    return torch.where(filled, blocks, 0), ends
