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
"""N-gram PLE: the hashed n-gram embedding Qwen4Exp adds at one decoder layer.

Ported from upstream vllm/models/qwen4_exp (nvidia/ngram_embedding.py,
nvidia/ple_layer.py and the Triton kernels in nvidia/ops/ple.py) and checked
against the HF reference (``Qwen4ExpTextNGramEmbedding``,
``Qwen4ExpTextPLELayer``). The kernels become torch ops, and each function
names what it follows. The n-gram ids are computed on the device from this
step's input ids plus the tokens that precede each request's chunk, so async
scheduling does not need the newest sampled token on the host. The conv
state is passed in and returned, so the caller decides where it is stored.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed import (
    GroupCoordinator,
    tensor_model_parallel_all_reduce,
)

from vllm_torchtpu import envs
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.models.qwen4_exp.common.hyperconnection import GroupedGemmaRMSNorm
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLEFp8EmbeddingMethod,
)
from vllm.models.qwen4_exp.common.ple import PLEVocabParallelEmbedding

from vllm_torchtpu import envs
from vllm_torchtpu.megakernel_runtime.qwen38_glue_cuts import glue_cut

try:
    from transformers import Qwen4ExpTextConfig
except ImportError:
    from vllm.transformers_utils.configs.qwen4_exp import Qwen4ExpTextConfig

_MASK64 = (1 << 64) - 1
_MAX_INT64 = (1 << 63) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PLE_LAYER_PRIME = 10007
_DEFAULT_SEED = 1234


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
    half_bound = max(1, _MAX_INT64 // max(vocab_size, 1) // 2)
    base_seed = seed + _PLE_LAYER_PRIME * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return multipliers


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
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


# VLLM_TPU_GLUE_CUTS=plelookupsel: the torch-side per-request reads are traced once for
# all the buckets of a program, so they choose by the table size only: selects up to
# this many requests.
SELECT_MAX_REQUESTS = 16


def request_rows(
    table: torch.Tensor, request: torch.Tensor, column: torch.Tensor | None = None
) -> torch.Tensor:
    """``table[request]`` (``table[request, column]``) for in-range per-token
    indices. VLLM_TPU_GLUE_CUTS=plelookupsel: compare-selects over up to
    ``SELECT_MAX_REQUESTS`` rows (gathers from larger tables), which fuse with
    their consumers. Exactly one entry is picked either way."""
    num_reqs = table.shape[0]
    if not glue_cut("plelookupsel") or num_reqs > SELECT_MAX_REQUESTS:
        return table[request] if column is None else table[request, column]
    hit = request[:, None] == torch.arange(
        num_reqs, dtype=request.dtype, device=request.device
    )
    rows = _pick(hit.view(hit.shape + (1,) * (table.dim() - 1)), table.unsqueeze(0))
    if column is None:
        return rows
    columns = torch.arange(rows.shape[1], dtype=column.dtype, device=column.device)
    return _pick(column[:, None] == columns, rows)


def _pick(hit: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """The one entry of ``values`` per row that ``hit`` marks along dim 1."""
    if values.dtype == torch.bool:
        return (hit & values).any(dim=1)
    return torch.where(hit, values, 0).sum(dim=1, dtype=values.dtype)


def token_requests(
    query_start_loc: torch.Tensor, num_tokens: int, *, compare: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each token's request and its offset within that request's chunk.

    Marks the interior request starts and takes a cumsum, the form
    kda_attention_op._token_sequence_ids measured as cheaper on TPU than a
    [num_tokens, num_reqs] comparison. Starts at or past ``num_tokens`` land
    in a dropped overflow slot, and batch padding maps to the last request.

    ``compare`` (VLLM_TPU_MK_IO_LEAN=ple, the megakernel programs' small decode
    steps): the same request ids as one [num_tokens, num_reqs - 1] comparison
    and row sum, ``min(#{r >= 1: start_r <= t}, num_reqs - 1)``, instead of a
    scatter, a scan and their index ops. Equal for every input: token ``t`` is
    below ``num_tokens``, so a start clamped to ``num_tokens`` lands at or
    before ``t`` exactly when the unclamped one does, and the cumsum of the
    marks at ``t`` counts those starts (repeats included).
    """
    num_reqs = query_start_loc.numel() - 1
    query_start_loc = query_start_loc.to(torch.int32)
    # VLLM_TPU_GLUE_CUTS=plelookupsel: the comparison up to SELECT_MAX_REQUESTS
    # requests in every program (it counts the same starts), and the offsets by select.
    if glue_cut("plelookupsel") and 0 < num_reqs <= SELECT_MAX_REQUESTS:
        compare = True
    if compare:
        positions = torch.arange(
            num_tokens, dtype=torch.int32, device=query_start_loc.device
        )
        request = (
            (query_start_loc[1:num_reqs].unsqueeze(0) <= positions.unsqueeze(1))
            .sum(-1, dtype=torch.int32)
            .clamp(max=num_reqs - 1)
        )
        return request, positions - request_rows(query_start_loc[:num_reqs], request)
    starts = query_start_loc[1:num_reqs].clamp(max=num_tokens)
    # Keep the overflow slot inside a tensor op: a symbolic `num_tokens + 1`
    # would otherwise escape as a scalar output across the host PLE boundary.
    marks = F.pad(
        torch.zeros(num_tokens, dtype=torch.int32, device=query_start_loc.device),
        (0, 1),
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
    multipliers: torch.Tensor | Sequence[int],
    vocab_sizes: torch.Tensor | Sequence[int],
    offsets: torch.Tensor | Sequence[int],
    *,
    eos_token_id: int,
    heads_per_ngram: int,
    narrow_context: bool = False,
) -> torch.Tensor:
    """Table rows for every head of every token, shape [num_tokens, heads].

    ``ngram_context[r]`` holds the tokens just before request ``r``'s chunk,
    oldest first, with EOS where the request has none; ``request`` and
    ``chunk_pos`` come from token_requests. Follows upstream's
    ``_ple_ngram_ids_kernel``, reading in-step predecessors as static shifts.
    """
    tokens = input_ids.long()
    # `narrow_context` (VLLM_TPU_MK_IO_LEAN=ple): gather the int32 context, then
    # widen the gathered tokens (the same values as widening first).
    context = ngram_context if narrow_context else ngram_context.long()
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
        from_context = request_rows(
            context, request, (context_len - shift + chunk_pos).clamp(0, context_len - 1)
        )
        if narrow_context:
            from_context = from_context.long()
        token = torch.where(chunk_pos >= shift, from_step, from_context)
        token = torch.where(crossed, eos, token)
        crossed = crossed | (token == eos_token_id)
        # Each product fits int64 (see layer_multipliers), so the XOR stays
        # non-negative and the remainder matches the reference.
        mixed = torch.bitwise_xor(mixed, token * multipliers[shift])
        heads = slice((shift - 1) * heads_per_ngram, shift * heads_per_ngram)
        if isinstance(vocab_sizes, torch.Tensor):
            blocks.append(
                torch.remainder(mixed.unsqueeze(-1), vocab_sizes[heads]) + offsets[heads]
            )
        else:  # Python-int constants, one remainder per head: same int64 math
            blocks.append(
                torch.stack(
                    [
                        torch.remainder(mixed, size) + offset
                        for size, offset in zip(
                            vocab_sizes[heads], offsets[heads], strict=True
                        )
                    ],
                    dim=-1,
                )
            )
    return torch.cat(blocks, dim=-1)


def merged_embed_all_reduce(
    embed: torch.Tensor,
    raws: Sequence[torch.Tensor],
    all_reduce,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """One all-reduce for the token embedding and PLE raw n-gram rows.

    ``embed`` is this rank's masked vocab-parallel lookup [tokens, width] (zeros
    for tokens it does not own) and each ``raws[i]`` its raw rows before
    ``PLEParallel.combine`` (zeros for rows it does not own), first dim tokens.
    Every token's embedding row and every raw word has exactly one non-zero
    owner, so an integer sum returns the owner's bits. Each token's embedding
    pairs and raw bytes travel as int32 words of one [tokens, words] row: the
    same bytes as the two separate collectives, in one.

    The separate float all-reduce adds the owner's value to +0.0 from every
    other rank, which turns an owned -0.0 into +0.0 and leaves every other
    value as it is; the integer sum keeps -0.0, so it is mapped to +0.0 after.
    """
    if embed.dtype != torch.bfloat16:
        raise ValueError("merged_embed_all_reduce carries BF16 embedding pairs")
    tokens, width = embed.shape
    if width % 2:
        raise ValueError(f"embedding width {width} is not a whole number of int32 words")
    parts = [embed.contiguous().view(torch.int32)]
    sizes = []
    for raw in raws:
        if raw.shape[0] != tokens:
            raise ValueError(f"raw rows {tuple(raw.shape)} do not have {tokens} tokens")
        flat = raw.contiguous().view(torch.uint8).reshape(tokens, -1)
        sizes.append(flat.shape[1])
        pad = (-flat.shape[1]) % 4
        if pad:
            flat = F.pad(flat, (0, pad))
        parts.append(flat.view(torch.int32))
    out = all_reduce(torch.cat(parts, dim=1))
    words = width // 2
    embedding = out[:, :words].contiguous().view(torch.bfloat16)
    embedding = torch.where(embedding == 0, torch.zeros_like(embedding), embedding)
    combined, start = [], words
    for raw, size, part in zip(raws, sizes, parts[1:], strict=True):
        n = part.shape[1]
        flat = out[:, start : start + n].contiguous().view(torch.uint8)[:, :size]
        combined.append(flat.contiguous().view(raw.dtype).reshape(raw.shape))
        start += n
    return embedding, combined


def dilated_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    dilation: int,
    windows: torch.Tensor,
    query_start_loc: torch.Tensor,
    request: torch.Tensor,
    chunk_pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal conv over a ragged batch that carries each request's
    window between steps.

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

    # The new window is each request's last `history` inputs.
    starts = query_start_loc[:-1]
    query_lens = query_start_loc[1:] - starts
    steps = torch.arange(history, dtype=torch.int32, device=x.device)
    source = query_lens.unsqueeze(1) - history + steps
    from_step = x[(starts.unsqueeze(1) + source).clamp(0, num_tokens - 1)]
    from_window = windows[
        torch.arange(num_reqs, dtype=torch.int32, device=x.device).unsqueeze(1),
        (history + source).clamp(0, history - 1),
    ]
    new_windows = torch.where((source >= 0).unsqueeze(-1), from_step, from_window)
    return out.to(x.dtype), new_windows


@dataclass(frozen=True)
class PLEInputs:
    """Per-step token inputs for one batch.

    Attributes:
        input_ids: [num_tokens] token ids of this step.
        query_start_loc: [num_reqs + 1] chunk boundaries in ``input_ids``.
        ngram_context: [num_reqs, ngram_size - 1] tokens before each chunk,
            oldest first, with EOS where the request has none.
    """

    input_ids: torch.Tensor
    query_start_loc: torch.Tensor
    ngram_context: torch.Tensor


class Qwen4ExpPLETable(PLEVocabParallelEmbedding):
    """N-gram table split by rows across TP ranks.

    Rows are dequantized right after the lookup (FP8 tables have one global
    scale), so the cross-rank sum runs in the activation dtype.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        embedding_method: Qwen4ExpPLEEmbeddingMethod,
        padding_size: int,
        prefix: str,
        parallel_group: GroupCoordinator | None = None,
    ) -> None:
        super().__init__(
            num_embeddings,
            embedding_dim,
            padding_size=padding_size,
            prefix=prefix,
            quant_method=embedding_method,
            parallel_group=parallel_group,
        )
        self.embedding_method = embedding_method
        self.output_dtype = torch.get_default_dtype()

    def allocate_embedding_weight(
        self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """Storage for this rank's rows, called by the embedding method."""
        return torch.empty(num_embeddings, embedding_dim, dtype=dtype)

    def local_rows(self, ids: torch.Tensor) -> torch.Tensor:
        """Rows owned by this rank; rows of other ranks come back as zeros."""
        flat = ids.reshape(-1).long()
        owned = None
        if self.tp_size > 1:
            # The table has no added or padding rows, so each rank owns one
            # row range. vllm-torchtpu registers its bounds as buffers so that
            # every TP rank compiles the same graph; without that patch (CPU
            # tests) the ints are used.
            start = getattr(
                self, "org_vocab_start_index", self.shard_indices.org_vocab_start_index
            )
            end = getattr(
                self, "org_vocab_end_index", self.shard_indices.org_vocab_end_index
            )
            owned = (flat >= start) & (flat < end)
            flat = torch.where(owned, flat - start, 0)
        rows = self.embedding_method.embedding(self, flat)
        rows = self.embedding_method.dequantize(self, rows, self.output_dtype)
        if owned is not None:
            rows = rows.masked_fill(~owned.unsqueeze(-1), 0)
        return rows.reshape(*ids.shape, self.embedding_dim)

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        rows = self.local_rows(input_)
        if self.tp_size > 1:
            rows = (
                tensor_model_parallel_all_reduce(rows)
                if self.parallel_group is None
                else self.parallel_group.all_reduce(rows)
            )
        return rows


class PLETableFactory(Protocol):
    """Choose storage before the embedding method allocates the table."""

    def __call__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        embedding_method: Qwen4ExpPLEEmbeddingMethod,
        padding_size: int,
        prefix: str,
    ) -> Qwen4ExpPLETable: ...


class Qwen4ExpNGramEmbedding(nn.Module):
    """Hashes each token's bigram and trigram into the PLE table."""

    layer_multipliers: torch.Tensor
    ngram_heads_vocab_sizes: torch.Tensor
    ngram_heads_offsets: torch.Tensor

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_layer_index: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
        *,
        table_factory: PLETableFactory = Qwen4ExpPLETable,
    ) -> None:
        super().__init__()
        ngram_heads = (config.ngram_size - 1) * config.heads_per_ngram
        if embedding_dim % ngram_heads:
            raise ValueError(
                f"ple_embed_dim ({embedding_dim}) must be divisible by the "
                f"{ngram_heads} n-gram heads."
            )
        eos_token_id = config.eos_token_id
        if not isinstance(eos_token_id, int):
            raise ValueError(
                "Qwen4Exp PLE resets its n-gram history at a single EOS token, "
                f"but the text config has eos_token_id={eos_token_id!r}."
            )
        self.eos_token_id = eos_token_id
        self.ngram_size = config.ngram_size
        self.heads_per_ngram = config.heads_per_ngram
        self.vocab_size = config.vocab_size
        # Optional checkpoint fields, with upstream's defaults. The released
        # checkpoint sets split_ngram_parts only.
        self.split_ngram_parts = int(getattr(config, "split_ngram_parts", 512))
        seed = getattr(config, "seed", None)
        multipliers = layer_multipliers(
            config.vocab_size,
            config.ngram_size,
            ple_layer_index,
            _DEFAULT_SEED if seed is None else int(seed),
        )
        sizes = head_vocab_sizes(
            config.ngram_vocab_size_base, ngram_heads, ple_layer_index
        )
        offsets = [sum(sizes[:head]) for head in range(ngram_heads)]
        self.register_buffer("layer_multipliers", torch.tensor(multipliers))
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(sizes))
        self.register_buffer("ngram_heads_offsets", torch.tensor(offsets))
        divisor = config.make_ngram_vocab_size_divisible_by
        table_prefix = f"{prefix}.ngram_embedding"
        self.ngram_embedding = table_factory(
            math.ceil(sum(sizes) / divisor) * divisor,
            embedding_dim // ngram_heads,
            embedding_method=Qwen4ExpPLEEmbeddingMethod.from_quant_config(
                quant_config,
                table_prefix,
                getattr(config, "ple_embedding_dtype", None),
            ),
            padding_size=divisor,
            prefix=table_prefix,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        ngram_context: torch.Tensor,
        request: torch.Tensor,
        chunk_pos: torch.Tensor,
    ) -> torch.Tensor:
        ids = self.compute_ids(input_ids, ngram_context, request, chunk_pos)
        return self.ngram_embedding(ids).flatten(-2)

    def compute_ids(
        self,
        input_ids: torch.Tensor,
        ngram_context: torch.Tensor,
        request: torch.Tensor,
        chunk_pos: torch.Tensor,
        *,
        lean: bool = False,
    ) -> torch.Tensor:
        """Hash rows independently of resident or host table lookup.

        ``lean`` (VLLM_TPU_MK_IO_LEAN=ple): the hash constants as trace-time ints
        and the n-gram context in int32 (no int64 operands to split per step);
        the same int64 hash math and the same ids."""
        if ngram_context.shape[-1] != self.ngram_size - 1:
            raise ValueError(
                f"ngram_context has {ngram_context.shape[-1]} tokens per "
                f"request; ngram_size={self.ngram_size} needs "
                f"{self.ngram_size - 1}."
            )
        consts = getattr(self, "_hash_constants", None)
        if lean and ngram_context.dtype == torch.int64:
            # Token ids (EOS included) are below the vocabulary size, < 2**31: the
            # int32 copy is exact and the gathers below read one word per token.
            ngram_context = ngram_context.to(torch.int32)
        if (envs.VLLM_TPU_MK_PLE_TRIM or lean) and consts is not None:
            # Built at trace time: HLO constants rather than int64 operands (nothing to
            # split per step), with the stock path's vectorized per-head remainder.
            multipliers, sizes, offsets = (
                torch.tensor(c, dtype=torch.int64, device=input_ids.device) for c in consts
            )
        else:
            multipliers, sizes, offsets = (
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
            )
        return ngram_ids(
            input_ids,
            ngram_context,
            request,
            chunk_pos,
            multipliers,
            sizes,
            offsets,
            eos_token_id=self.eos_token_id,
            heads_per_ngram=self.heads_per_ngram,
            narrow_context=ngram_context.dtype == torch.int32 and lean,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the hash buffers, the table scale and the split table rows.

        Can be called several times, each with part of the weights.
        """
        table = self.ngram_embedding
        table_is_fp8 = isinstance(table.embedding_method, Qwen4ExpPLEFp8EmbeddingMethod)
        shard_rows = math.ceil(table.org_vocab_size / self.split_ngram_parts)
        shard_prefix = "ngram_embedding.shard_"
        loaded: set[str] = set()
        for name, tensor in weights:
            if name in (
                "layer_multipliers",
                "ngram_heads_vocab_sizes",
                "ngram_heads_offsets",
            ):
                buffer = self.get_buffer(name)
                if buffer.shape != tensor.shape:
                    raise ValueError(
                        f"{name} has shape {tuple(tensor.shape)} in the checkpoint "
                        f"but the config implies {tuple(buffer.shape)}."
                    )
                buffer.copy_(tensor)
            elif name == "ngram_embedding.weight_scale" and table_is_fp8:
                scale = table.get_parameter("weight_scale")
                scale.data.copy_(tensor.reshape(scale.shape))
            elif name.startswith(shard_prefix) and name.endswith(".weight"):
                index_text = name[len(shard_prefix) : -len(".weight")]
                if not index_text.isdigit():
                    raise ValueError(
                        f"Unexpected PLE table weight {name!r}; table shards are "
                        "named ngram_embedding.shard_<index>.weight."
                    )
                index = int(index_text)
                if index >= self.split_ngram_parts:
                    raise ValueError(
                        f"PLE table shard {index} is out of range for the "
                        f"config's split_ngram_parts={self.split_ngram_parts}."
                    )
                start = index * shard_rows
                rows = min(shard_rows, table.org_vocab_size - start)
                if tensor.shape != (rows, table.embedding_dim):
                    raise ValueError(
                        f"PLE table shard {index} has shape {tuple(tensor.shape)}; "
                        f"split_ngram_parts={self.split_ngram_parts} implies "
                        f"({rows}, {table.embedding_dim})."
                    )
                table.weight_loader(
                    table.get_parameter("weight"), tensor, checkpoint_start=start
                )
                name = "ngram_embedding.weight"
            else:
                raise ValueError(f"Unexpected PLE embedding weight {name!r}.")
            loaded.add(name)
        # The loaded hash buffers as Python ints: VLLM_TPU_MK_PLE_TRIM traces them
        # as constants (no int64 operands to split per step).
        self._hash_constants = tuple(
            [int(v) for v in self.get_buffer(n).cpu().tolist()]
            for n in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
        )
        max_multiplier = int(self.layer_multipliers.max())
        if max_multiplier * (self.vocab_size - 1) > _MAX_INT64:
            raise ValueError(
                f"PLE hash multiplier {max_multiplier} overflows int64 for a "
                f"vocabulary of {self.vocab_size} tokens."
            )
        return loaded


class Qwen4ExpPLELayer(nn.Module):
    """Adds gated n-gram features, then a dilated short conv, to every stream."""

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        ple_layer_index: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
        *,
        table_factory: PLETableFactory = Qwen4ExpPLETable,
    ) -> None:
        super().__init__()
        if config.ple_conv_kernel_size < 2:
            raise NotImplementedError(
                "Qwen4Exp PLE on TPU needs ple_conv_kernel_size >= 2, got "
                f"{config.ple_conv_kernel_size}."
            )
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        hc_hidden_size = config.hidden_size * config.hc_count
        embed_dim = (
            config.hidden_size
            if config.ple_embed_dim is None
            else int(config.ple_embed_dim)
        )
        self.conv_dilation = config.ngram_size
        self.conv_state_len = (config.ple_conv_kernel_size - 1) * self.conv_dilation
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            embed_dim,
            ple_layer_index,
            quant_config,
            prefix=f"{prefix}.ple_embedding",
            table_factory=table_factory,
        )
        self.key_proj = ReplicatedLinear(
            embed_dim,
            hc_hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key_proj",
        )
        self.value_proj = ReplicatedLinear(
            embed_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.value_proj",
        )
        dtype = torch.get_default_dtype()
        self.norm_key, self.norm_query, self.norm_conv = (
            GroupedGemmaRMSNorm(
                hc_hidden_size, config.rms_norm_eps, config.hidden_size, dtype
            )
            for _ in range(3)
        )
        # VLLM_TPU_PLE_FUSED_GATE: the gate dot as one Pallas kernel (TPU only).
        self.gate_dot = None
        if envs.VLLM_TPU_PLE_FUSED_GATE:
            from vllm_torchtpu.layers.adapter.custom_ops.ple_op import (
                build_normalized_gate_dot_dispatch,
            )

            self.gate_dot = build_normalized_gate_dot_dispatch(
                self.hc_count, config.hidden_size
            )
        # Holds the checkpoint's [channels, 1, kernel] weight; forward runs the
        # conv with dilated_short_conv to carry state across steps.
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            config.ple_conv_kernel_size,
            groups=hc_hidden_size,
            dilation=self.conv_dilation,
            bias=False,
            dtype=dtype,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        inputs: PLEInputs,
        conv_windows: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the term to add to the hc_count * hidden_size residual, and
        each request's new conv window (see dilated_short_conv)."""
        num_tokens = hidden_states.shape[0]
        if inputs.input_ids.shape[0] != num_tokens:
            raise ValueError(
                f"PLE got {inputs.input_ids.shape[0]} input ids for "
                f"{num_tokens} hidden states."
            )
        request, chunk_pos = token_requests(inputs.query_start_loc, num_tokens)
        embeddings = self.ple_embedding(
            inputs.input_ids, inputs.ngram_context, request, chunk_pos
        )
        gated_value = self.gated_values(hidden_states, embeddings)
        conv_output, new_windows = dilated_short_conv(
            self.norm_conv(gated_value),
            self.conv1d.weight[:, 0, :],
            self.conv_dilation,
            conv_windows,
            inputs.query_start_loc,
            request,
            chunk_pos,
        )
        return gated_value + F.silu(conv_output), new_windows

    def gated_values(
        self,
        hidden_states: torch.Tensor,
        embeddings: torch.Tensor,
        sequence_parallel_tokens=None,
    ) -> torch.Tensor:
        """PLE values before convolution; storage and history remain caller-owned.

        With ``sequence_parallel_tokens`` (the step's token count),
        ``hidden_states`` holds only this TP rank's rows while ``embeddings``
        covers every token: the key and the gate dot product run on this
        rank's rows and only the [tokens, hc] dot is all-gathered, so the
        values (and the convolution after them) stay complete on every rank.
        """
        if sequence_parallel_tokens is not None:
            from . import sequence_parallel as sp

            key, _ = self.key_proj(sp.shard(embeddings))
        else:
            key, _ = self.key_proj(embeddings)
        value, _ = self.value_proj(embeddings)
        if self.gate_dot is not None:
            dot = self.gate_dot(key, hidden_states, self.norm_key, self.norm_query)
        else:
            streams = (self.hc_count, self.hidden_size)
            key = self.norm_key(key).unflatten(-1, streams)
            query = self.norm_query(hidden_states).unflatten(-1, streams)
            # As in upstream's gate kernel, the products are rounded to the
            # activation dtype and then summed in fp32.
            dot = (key * query).float().sum(dim=-1, keepdim=True).to(key.dtype)
        if sequence_parallel_tokens is not None:
            from . import sequence_parallel as sp

            dot = sp.gather(dot.flatten(-2), sequence_parallel_tokens).unsqueeze(-1)
        gate = dot / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        return gated_value
