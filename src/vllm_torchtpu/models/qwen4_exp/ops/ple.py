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
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class _HashNumerics:
    """SplitMix64 and prime-sizing constants for Qwen4Exp n-gram hashing."""

    mask64: int = (1 << 64) - 1
    max_int64: int = (1 << 63) - 1
    gamma: int = 0x9E3779B97F4A7C15
    m1: int = 0xBF58476D1CE4E5B9
    m2: int = 0x94D049BB133111EB
    layer_prime: int = 10007
    smallest_prime: int = 2

    def splitmix64(self, value: int) -> int:
        value = (value + self.gamma) & self.mask64
        value = ((value ^ (value >> 30)) * self.m1) & self.mask64
        value = ((value ^ (value >> 27)) * self.m2) & self.mask64
        return (value ^ (value >> 31)) & self.mask64


def layer_multipliers(
    vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> list[int]:
    """Odd hash multipliers small enough that token * multiplier fits int64.

    Same values as upstream's ``Qwen4ExpNGramEmbedding._make_layer_multipliers``.
    """
    num = _HashNumerics()
    half_bound = max(1, num.max_int64 // max(vocab_size, 1) // 2)
    base_seed = seed + num.layer_prime * ple_layer_index
    return [
        2
        * (num.splitmix64((base_seed + num.gamma * (i + 1)) & num.mask64) % half_bound)
        + 1
        for i in range(ngram_size)
    ]


def _is_prime(value: int) -> bool:
    smallest_prime = _HashNumerics().smallest_prime
    if value < smallest_prime:
        return False
    if value % smallest_prime == 0:
        return value == smallest_prime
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
    *,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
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


class PackedTableSpec(NamedTuple):
    """Layout metadata for a lane-packed i32 PLE embedding table."""

    num_rows: int
    rows_per_pack: int
    words_per_row: int
    dtype: torch.dtype


def pack_table(
    weight: torch.Tensor, *, num_lanes: int
) -> tuple[torch.Tensor, PackedTableSpec] | None:
    """Packs [N, D] rows into i32[ceil(N / K), num_lanes] (e.g. 3 FP8 rows + 32 B pad).

    Mirrors tokamax's ``ple_layer.pack_table``: packing into 32-bit lane-wide
    rows keeps XLA row-major with zero per-step HBM relayout and fits 40M FP8
    rows in a single 32-bit-indexed gather (1.7B elements < 2^31).
    """
    pack_bytes = num_lanes * 4
    num_rows, embedding_dim = weight.shape
    row_bytes = embedding_dim * weight.element_size()
    if row_bytes % 4 != 0 or row_bytes > pack_bytes:
        return None
    rows_per_pack = pack_bytes // row_bytes
    num_packs = (num_rows + rows_per_pack - 1) // rows_per_pack
    max_gather = torch.iinfo(torch.int32).max
    packed_numel = num_packs * num_lanes
    if packed_numel > max_gather:
        raise ValueError(
            f"Packed PLE table has {packed_numel} elements, exceeding "
            f"32-bit TPU gather limit {max_gather}."
        )
    pad_rows = (-num_rows) % rows_per_pack
    padded = weight
    if pad_rows:
        padded = weight.new_zeros((num_rows + pad_rows, embedding_dim))
        padded[:num_rows].copy_(weight)
    raw = padded.contiguous().view(torch.uint8).reshape(-1, rows_per_pack * row_bytes)
    pad_bytes = pack_bytes - rows_per_pack * row_bytes
    if pad_bytes:
        raw = F.pad(raw, (0, pad_bytes))
    packed = raw.contiguous().view(torch.int32).reshape(-1, num_lanes)
    spec = PackedTableSpec(
        num_rows=num_rows,
        rows_per_pack=rows_per_pack,
        words_per_row=row_bytes // 4,
        dtype=weight.dtype,
    )
    return packed, spec


def lookup_packed(
    packed_table: torch.Tensor,
    ids: torch.Tensor,
    spec: PackedTableSpec,
    *,
    row_start: int | torch.Tensor | None = None,
    row_end: int | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Gathers rows in ``spec.dtype`` and returns ``(rows, owned_mask)``.

    Mirrors tokamax's ``ple_layer.lookup``: wraps non-owned rows instead of
    clamping to row 0 (avoiding hot-row serialization) and keeps ``[T, H, ...]``
    unflattened through the unpack.
    """
    local = ids.to(torch.int32)
    owned: torch.Tensor | None = None
    if row_start is not None and row_end is not None:
        owned = (local >= row_start) & (local < row_end)
        local = local - row_start
    local = torch.remainder(local, spec.num_rows)
    packed = F.embedding(
        torch.div(local, spec.rows_per_pack, rounding_mode="floor"),
        packed_table,
    )
    slot = torch.remainder(local, spec.rows_per_pack)
    k, words = spec.rows_per_pack, spec.words_per_row
    max_where_slots = 4
    if k <= max_where_slots:
        row = packed[..., (k - 1) * words : k * words]
        slot_exp = slot.unsqueeze(-1)
        for i in range(k - 2, -1, -1):
            row = torch.where(
                slot_exp == i, packed[..., i * words : (i + 1) * words], row
            )
    else:
        slots = packed[..., : k * words].unflatten(-1, (k, words))
        idx = slot.unsqueeze(-1).unsqueeze(-1).expand(*slot.shape, 1, words)
        row = slots.gather(-2, idx).squeeze(-2)
    return row.contiguous().view(spec.dtype), owned


def ple_spec_read_blocks(
    state_blocks: torch.Tensor,
    checkpoint_blocks: torch.Tensor,
    slot_read_offsets: torch.Tensor,
) -> torch.Tensor:
    """Block each request resumes its PLE state from under speculative decoding."""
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
    """Speculative PLE checkpoint writes as ``(blocks, ends)``, each ``[R, C]``.

    Slot ``c`` of a windowed (decode or verify) request saves its state after
    ``c + 1`` query tokens; a prefill chunk saves only after its last token in
    slot 0. Unfilled or null-block-0 slots are marked ``-1`` so ``ple_gate_conv``
    skips their DMA.
    """
    num_reqs = query_lens.shape[0]
    blocks = checkpoint_blocks[:num_reqs]
    slots = torch.arange(
        blocks.shape[1], dtype=query_lens.dtype, device=query_lens.device
    ).unsqueeze(0)
    requests = torch.arange(
        num_reqs, dtype=query_lens.dtype, device=query_lens.device
    ).unsqueeze(1)
    qlen_col = query_lens.unsqueeze(1)
    is_window = requests < num_windowed
    ends = torch.where(is_window, (slots + 1).minimum(qlen_col), qlen_col)
    filled = torch.where(is_window, slots < qlen_col, (slots == 0) & (qlen_col > 0))
    return torch.where(filled & (blocks > 0), blocks, -1), ends
