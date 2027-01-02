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
"""Hy4-Flash Engram: frozen hashed n-gram embeddings in pinned host memory.

Upstream vLLM's `hy_v4_flash/common/engram*.py` semantics:

- For each token, the n-grams ending at it (orders 2 and 3) are hashed with a
  rolling XOR of `token_map[id] * multiplier[shift]` (int64, wrapping); a
  missing history position (before the sequence start) blocks the rest of the
  n-gram, which then hashes the pad id. Each of 8 heads per order takes the
  hash modulo its own prime, offset into one flat table per layer
  (`[sum(primes), 96]`, about 31.7 GB in bf16 for each of the 4 layers).
- Tokens equal to `engram_pad_id` get no buckets and pass through.
- The rows are RMS-normalized per head, projected to `hc_mult` keys plus one
  value (`[hc+1, hidden]`), and gate a per-stream update of the iHC residual:
  two Pallas kernels (`models/hy_v4_flash/kernels/engram.py`) around the TP
  all-reduce of the projection.

The tables do not fit in HBM, so each TP rank keeps its heads' rows (the
upstream `head_range` split) in pinned host memory, where the TensorCore's
DMAs read them (`models/hy_v4_flash/kernels/engram_gather.py`). The forward hashes
on the device, so no step waits for the tokens earlier steps sampled: one
kernel (`models/hy_v4_flash/kernels/engram_hash.py`) reads each token's id and the
ids at its older n-gram positions (earlier tokens of its chunk, or its
request's lookback before the chunk, which the runner hook `hooks.py`
stages), their terms (`EngramHasher.token_terms`, `older_terms`), and gives
every layer's rows.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import numpy as np
import torch

# Registers `torch.ops.ao` (activation offloading): `ao.offload` puts a
# compiled program's output in pinned host memory, and the source of an
# `ao.reload` is a pinned host input of its program.
import torch._functorch._activation_offloading.offload_ops  # noqa: F401
from torch import nn
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.models.hy_v4_flash import sequence_parallel as seqpar
from vllm_torchtpu.models.hy_v4_flash import settings
from vllm_torchtpu.models.hy_v4_flash.config import HYV4FlashTextConfig
from vllm_torchtpu.models.hy_v4_flash.kernels import engram_gather
from vllm_torchtpu.models.hy_v4_flash.ops import engram as engram_ops
from vllm_torchtpu.models.hy_v4_flash.param_bank import stacked_entries

# Steps of at least this many tokens all-gather every head's rows and
# project them with the whole weights; smaller steps all-reduce the
# projection of their own heads' rows. On a v6e-8, per Engram layer: 1,024
# tokens move 3 MB of rows instead of 30 MB of projection (the ring
# all-reduce took 317 us), for a 47 MB weight read and 8x the projection's
# matmul; 64 tokens or fewer gain nothing from the smaller collective.
GATHER_TOKENS = 256


def head_range(sizes: Sequence[int], tp: int, rank: int) -> tuple[int, int]:
    """Upstream's balanced split of hash heads over TP ranks."""
    if not 1 <= tp <= len(sizes) or not 0 <= rank < tp:
        raise ValueError("Engram requires at least one complete hash head per TP rank")
    prefix = np.cumsum([0, *sizes]).tolist()
    boundaries = [0]
    for r in range(1, tp):
        target = prefix[-1] * r / tp
        candidates = range(boundaries[-1] + 1, len(sizes) - (tp - r) + 1)
        boundaries.append(min(candidates, key=lambda i: abs(prefix[i] - target)))
    boundaries.append(len(sizes))
    return boundaries[rank], boundaries[rank + 1]


class EngramHasher:
    """Host-side n-gram buckets for every Engram layer."""

    def __init__(self, config: HYV4FlashTextConfig) -> None:
        self.layer_ids = tuple(config.engram_layer_ids or ())
        self.max_ngram = config.engram_max_ngram_size
        self.heads = config.engram_n_head_per_ngram
        self.pad_token_id = config.engram_pad_id
        self.vocab_size = config.vocab_size
        self.seed = config.engram_seed
        groups = config.engram_layer_head_vocab_sizes
        self.sizes = [
            [p for order in groups.get(str(i), groups.get(i)) for p in order]
            for i in self.layer_ids
        ]
        self.primes = np.array(self.sizes, dtype=np.int64)
        self.offsets = np.array(
            [np.cumsum([0, *sizes[:-1]]) for sizes in self.sizes], dtype=np.int64
        )
        self.token_map: np.ndarray | None = None
        self.multipliers: np.ndarray | None = None
        self.pad_id = 0

    def load_lookup(self, lookup: np.ndarray) -> None:
        lookup = np.asarray(lookup, dtype=np.int64)
        if self.token_map is not None:
            if not np.array_equal(self.token_map[: lookup.shape[0]], lookup):
                raise ValueError("Engram layers must share the same token map")
            return
        compressed = int(lookup.max()) + 1
        pad = int(lookup[self.pad_token_id])
        token_map = np.full(self.vocab_size, pad, dtype=np.int64)
        token_map[: lookup.shape[0]] = lookup
        self.token_map = token_map
        self.pad_id = pad
        bound = max(1, (np.iinfo(np.int64).max // compressed) // 2)
        self.multipliers = np.stack(
            [
                np.random.default_rng(self.seed + 10007 * layer).integers(
                    0, bound, size=self.max_ngram, dtype=np.int64
                )
                * 2
                + 1
                for layer in self.layer_ids
            ]
        )

    @property
    def ready(self) -> bool:
        return self.token_map is not None

    def token_terms(self) -> np.ndarray:
        """`[layers, vocab]` int64: each token's own term of every n-gram
        hash ending at it, `token_map[id] * multiplier[0]` (wrapping)."""
        assert self.token_map is not None and self.multipliers is not None
        with np.errstate(over="ignore"):
            return self.token_map[None, :] * self.multipliers[:, :1]

    def older_terms(self) -> np.ndarray:
        """`[max_ngram - 1, layers, vocab]` int64: a token's term at `k + 1`
        positions before the newest, `token_map[id] * multiplier[k + 1]`
        (wrapping). A blocked position (`buckets`) takes `engram_pad_id`'s."""
        assert self.token_map is not None and self.multipliers is not None
        with np.errstate(over="ignore"):
            return self.token_map[None, None, :] * self.multipliers.T[1:, :, None]

    def buckets(self, history: np.ndarray) -> np.ndarray:
        """Global buckets of each token's n-grams.

        Args:
            history: `[T, max_ngram]` int64 ids at positions `p, p-1, ...`;
                `-1` where the position is before the sequence start.

        Returns:
            `[layers, T, (max_ngram - 1) * heads]` int64 buckets, `-1` for
            tokens that get none.
        """
        assert self.token_map is not None and self.multipliers is not None
        own = history[:, 0]
        skip = (own < 0) | (own >= self.vocab_size) | (own == self.pad_token_id)
        # A missing id blocks itself and every older position of the n-gram.
        blocked = np.logical_or.accumulate(
            (history < 0) | (history >= self.vocab_size), axis=1
        )
        source = self.token_map[np.clip(history, 0, self.vocab_size - 1)]
        value = np.where(blocked, self.pad_id, source)
        layers, orders = len(self.layer_ids), self.max_ngram - 1
        with np.errstate(over="ignore"):
            # `[layers, T, max_ngram]` rolling XOR hash, int64 wrapping.
            rolling = np.bitwise_xor.accumulate(
                value[None] * self.multipliers[:, None, :], axis=2
            )
        primes = self.primes.reshape(layers, 1, orders, self.heads)
        offsets = self.offsets.reshape(layers, 1, orders, self.heads)
        out = np.mod(rolling[:, :, 1:, None], primes) + offsets
        out = out.reshape(layers, history.shape[0], orders * self.heads)
        out[:, skip, :] = -1
        return out


@functools.cache
def _to_host():
    """A compiled `[tiles, 8, 128]` device array -> `[8, tiles * 128]` copy in
    pinned host memory (`engram_gather`'s table layout)."""

    def move(tiles: torch.Tensor) -> torch.Tensor:
        return torch.ops.ao.offload(tiles.transpose(0, 1).reshape(8, -1))

    return tpu_compile(move)


class HostEngramTable:
    """One Engram layer's local hash heads, each head's rows in pinned host
    memory as `engram_gather` tiles."""

    def __init__(self, sizes: Sequence[int], dim: int, heads_per_order: int) -> None:
        tp = get_tensor_model_parallel_world_size()
        self.head_start, self.head_end = head_range(
            sizes, tp, get_tensor_model_parallel_rank()
        )
        offsets = np.cumsum([0, *sizes]).tolist()
        heads = range(self.head_start, self.head_end)
        self.primes = tuple(int(sizes[h]) for h in heads)
        self.row_starts = tuple(int(offsets[h]) for h in heads)
        # Each head's n-gram order: 0 for 2-grams, 1 for 3-grams.
        self.orders = tuple(h // heads_per_order for h in heads)
        self.num_embeddings = int(offsets[-1])
        self.dim = dim

    @property
    def num_local_heads(self) -> int:
        return self.head_end - self.head_start

    def load(self, value: torch.Tensor, tiles: int, device: torch.device):
        """Each local head's rows of the checkpoint's `[rows, dim]` bf16 table,
        `tiles` host tiles per head (at least the head's)."""
        if tuple(value.shape) != (self.num_embeddings, self.dim):
            raise ValueError(f"Invalid Engram table shape {tuple(value.shape)}")
        if value.dtype != torch.bfloat16:
            raise ValueError(f"Only bf16 Engram tables are supported: {value.dtype}")
        tables = []
        for start, prime in zip(self.row_starts, self.primes):
            # Two bf16 values a 32-bit word: the tiles hold words.
            words = value[start : start + prime].view(torch.int32).numpy()
            packed = torch.from_numpy(engram_gather.pack_tiles(words, tiles))
            tables.append(_to_host()(packed.to(device)))
        return tables


class FlashEngram(nn.Module):
    """Device side of one Engram layer: gather, normalize, project, gated
    update."""

    def __init__(
        self,
        config: HYV4FlashTextConfig,
        sizes: Sequence[int],
        prefix: str,
        tiles: int,
    ) -> None:
        """`tiles`: host tiles per head table, the same for every head of
        every layer so that one compiled program fills them all."""
        super().__init__()
        self.prefix = prefix
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        head_dim = config.engram_n_embed_per_ngram // config.engram_n_head_per_ngram
        self.table = HostEngramTable(sizes, head_dim, config.engram_n_head_per_ngram)
        self.tiles = tiles
        self.head_dim = head_dim
        local_heads = self.table.num_local_heads
        # Each local head's host table (`HostEngramTable.load`); empty until
        # the checkpoint's table loads.
        for head in range(local_heads):
            self.register_buffer(
                f"host_rows_{head}", torch.empty(0, dtype=torch.int32), persistent=False
            )
        self.local_width = local_heads * head_dim
        self.total_width = len(sizes) * head_dim
        self.rank = get_tensor_model_parallel_rank()
        # The gathered rows are each rank's in turn: every rank must hold as
        # many heads.
        tp = get_tensor_model_parallel_world_size()
        self.gathers = tp > 1 and all(
            end - start == local_heads
            for start, end in (head_range(sizes, tp, rank) for rank in range(tp))
        )
        hidden, hc = self.hidden_size, self.hc_mult

        def param(*shape: int) -> nn.Parameter:
            return nn.Parameter(
                torch.zeros(shape, dtype=torch.bfloat16), requires_grad=False
            )

        # `[in, out]`: the keys then the value along the 128-lane dimension,
        # which the local heads' width (192 on 8 chips) would not fill.
        self.proj_weight = param(self.local_width, (hc + 1) * hidden)
        self.proj_bias = param(hc + 1, hidden)
        # Flat, each head's `head_dim` values in turn: the layers' copies
        # stack into rows of this chip's width, which the kernel reads.
        self.lookup_norm_weight = param(self.local_width)
        if self.gathers:
            # Every head's: the projection of the gathered rows.
            self.full_proj_weight = param(self.total_width, (hc + 1) * hidden)
            self.full_proj_bias = param(hc + 1, hidden)
            self.full_lookup_norm_weight = param(self.total_width)
            # 1 in this rank's columns of the gathered rows, as data, so that
            # every chip compiles the same program (`update`).
            columns = torch.zeros(1, tp * self.local_width, dtype=torch.bfloat16)
            first = self.rank * self.local_width
            columns[:, first : first + self.local_width] = 1
            self.register_buffer("own_columns", columns, persistent=False)
        self.key_norm_weight = param(hc, hidden)
        self.query_norm_weight = param(hc, hidden)
        self.hc_scale_weight = param(hc, hidden)
        self.unified_pre_gamma = param(hidden)
        # Prefill chunks copy their tiles on the SparseCores only where the
        # copies overlap the TensorCore.
        self._gather_op = engram_ops.gather_op(
            head_dim, settings.active().sparse_core_overlap
        )
        self._project_op = engram_ops.project_op(head_dim)
        self._local_project_op = engram_ops.either_project_op(head_dim, gathered=False)
        self._gathered_project_op = engram_ops.either_project_op(
            head_dim, gathered=True
        )
        self._update_op = engram_ops.update_op(float(config.rms_norm_eps))

    def load_weight(self, name: str, value: torch.Tensor) -> bool:
        """Load one checkpoint tensor (`name` relative to `engram_layer.`).

        Returns False for a tensor this rank does not keep.
        """
        if name == "multi_head_embedding.embedding.weight":
            device = self.proj_weight.device
            for head, rows in enumerate(self.table.load(value, self.tiles, device)):
                setattr(self, f"host_rows_{head}", rows)
            return True
        family, _, rest = name.partition(".")
        hc = self.hc_mult
        targets = {
            "key_projs": "proj",
            "value_proj": "proj",
            "norm_key": "key_norm_weight",
            "norm_query": "query_norm_weight",
            "unified_per_hc_scales": "hc_scale_weight",
            "lookup_per_head_norms": "lookup_norm_weight",
        }
        if family == "unified_pre_gamma":
            self.unified_pre_gamma.data.copy_(value.to(torch.bfloat16))
            return True
        if family not in targets:
            raise ValueError(f"Unknown Engram weight {name}")
        if family == "value_proj":
            index, leaf = hc, rest
        else:
            number, _, leaf = rest.partition(".")
            index = int(number)
        if family in ("key_projs", "value_proj"):
            if leaf == "weight":
                if tuple(value.shape) != (self.hidden_size, self.total_width):
                    raise ValueError(f"Engram projection shape {tuple(value.shape)}")
                start = self.table.head_start * self.head_dim
                columns = slice(
                    index * self.hidden_size, (index + 1) * self.hidden_size
                )
                self.proj_weight.data[:, columns].copy_(
                    value[:, start : start + self.local_width].T.to(torch.bfloat16)
                )
                if self.gathers:
                    self.full_proj_weight.data[:, columns].copy_(
                        value.T.to(torch.bfloat16)
                    )
            else:
                bias = value if self.rank == 0 else torch.zeros_like(value)
                self.proj_bias.data[index].copy_(bias.to(torch.bfloat16))
                if self.gathers:
                    self.full_proj_bias.data[index].copy_(value.to(torch.bfloat16))
            return True
        if family == "lookup_per_head_norms":
            if self.gathers:
                lanes = self.full_lookup_norm_weight.data[
                    index * self.head_dim : (index + 1) * self.head_dim
                ]
                lanes.copy_(value.to(torch.bfloat16))
            if not self.table.head_start <= index < self.table.head_end:
                return self.gathers
            start = (index - self.table.head_start) * self.head_dim
            lanes = self.lookup_norm_weight.data[start : start + self.head_dim]
            lanes.copy_(value.to(torch.bfloat16))
            return True
        getattr(self, targets[family]).data[index].copy_(value.to(torch.bfloat16))
        return True

    def densify(self) -> None:
        """Rebuild each parameter as one dense device buffer.

        `load_weight` fills them row by row; on TPU that leaves each one a
        strided view, which the runtime re-materializes before every forward.
        """
        for param in self.parameters():
            param.data = param.data.cpu().to(param.device)

    def host_rows(self) -> list[torch.Tensor]:
        return [
            getattr(self, f"host_rows_{head}")
            for head in range(self.table.num_local_heads)
        ]

    @property
    def loaded(self) -> bool:
        return all(rows.numel() for rows in self.host_rows())

    def gather(
        self,
        rows: torch.Tensor,
        live: torch.Tensor,
        after: torch.Tensor | None = None,
        heads: slice | None = None,
    ) -> torch.Tensor:
        """`[T, heads * head_dim]` table rows of this chip's `heads`
        (zero for tokens that are not `live`).

        Args:
            rows: `[T, local_heads]` int32, each token's row in each local
                head's table (`engram_hash.engram_hash`).
            live: `[T]` bool, the tokens that have buckets.
            after: A tensor the copies start after where the SparseCores
                make them (`engram_gather.engram_gather`).
            heads: The local heads to read (default all).
        """
        heads = slice(None) if heads is None else heads
        tables = self.host_rows()[heads]
        # A program reads a tensor from pinned host memory only if the
        # compiler marks it so, which it does for the source of an
        # `ao.reload`: one 4 KiB tile of each table.
        probes = [torch.ops.ao.reload(t[:, :128], t.device) for t in tables]
        return self._gather_op(
            rows[:, heads], live, tables, probes, live if after is None else after
        )

    def forward(
        self,
        hidden: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, nn.Module],
        rows: torch.Tensor,
        live: torch.Tensor,
    ) -> torch.Tensor:
        """`update` with the rows `gather` read and `[T]` bool live tokens."""
        return self.update(hidden, pending, rows, live.to(torch.bfloat16)[:, None])

    def update(
        self,
        hidden: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, nn.Module],
        rows: torch.Tensor,
        live: torch.Tensor,
    ) -> torch.Tensor:
        """The streams after adding `pending` and the gated update.

        Args:
            hidden: `[T, hc * hidden]` iHC residual streams.
            pending: The previous block's output before its RMSNorm, its
                post gates `[T, hc]` and that RMSNorm (its `weight`).
            rows: `[T, local_heads * head_dim]` this chip's heads' table rows
                (zero for missing buckets).
            live: `[T, 1]`, 1 for tokens that have buckets, else 0.
        """
        # A branch on the token count: each side gets its own trace
        # (`compilation/shape_variants.py`).
        if self.gathers:
            # Both sides take every weight, in one order.
            (norm, bias, full_norm, full_bias), indices = stacked_entries(
                rows.device,
                (self, "lookup_norm_weight"),
                (self, "proj_bias"),
                (self, "full_lookup_norm_weight"),
                (self, "full_proj_bias"),
            )
            weights = (
                norm,
                self.proj_weight,
                bias,
                full_norm,
                self.full_proj_weight,
                full_bias,
                indices,
                self.own_columns,
            )
            if (
                rows.shape[0] >= GATHER_TOKENS
                and shape_variants.can_branch_on_token_count()
            ):
                if seqpar.active():
                    # This rank's tokens of every chip's heads: each chip's
                    # rows in its own columns, zeros in the others, summed
                    # over the chips by a reduce-scatter, which only adds
                    # zeros. An all-gather of all the tokens moves the same
                    # bytes, then on a v6e-8 the TensorCore spent about 80 us
                    # on relayout copies before taking this rank's tokens.
                    columns = weights[-1]
                    repeats = columns.shape[-1] // rows.shape[1]
                    rows = seqpar.reduce(rows.repeat(1, repeats) * columns)
                else:
                    rows = tensor_model_parallel_all_gather(rows, dim=-1)
                proj = self._gathered_project_op(rows, *weights)
            else:
                proj = self._local_project_op(rows, *weights)
                proj = seqpar.take(tensor_model_parallel_all_reduce(proj))
        else:
            # The layer's small weights as their banks' stacks and its indices.
            (lookup_norm, bias), indices = stacked_entries(
                rows.device, (self, "lookup_norm_weight"), (self, "proj_bias")
            )
            proj = self._project_op(rows, lookup_norm, self.proj_weight, bias, indices)
            proj = seqpar.take(tensor_model_parallel_all_reduce(proj))
        live = seqpar.take(live)
        out, post, out_norm = pending
        stacks, indices = stacked_entries(
            hidden.device,
            (out_norm, "weight"),
            (self, "key_norm_weight"),
            (self, "query_norm_weight"),
            (self, "hc_scale_weight"),
            (self, "unified_pre_gamma"),
        )
        out_norm_weight, *stacks = stacks
        return self._update_op(
            hidden, out, post, out_norm_weight, proj, live, *stacks, indices
        )
