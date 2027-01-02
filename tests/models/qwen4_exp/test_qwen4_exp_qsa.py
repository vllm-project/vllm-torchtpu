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
"""Tests for Qwen4Exp QSA against the HF reference math."""

from __future__ import annotations

import inspect
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from transformers import Qwen4ExpTextConfig
from vllm.config import (
    CacheConfig,
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers import rotary_embedding as rope_lib
from vllm.model_executor.layers.attention import Attention
from vllm.platforms import current_platform

import vllm_torchtpu.layers.adapter.rotary_embedding  # noqa: F401
from vllm_torchtpu import rope_in_graph, rope_in_graph_flag
from vllm_torchtpu.models.qwen4_exp.adapter import qsa as qsa_adapter
from vllm_torchtpu.models.qwen4_exp.adapter.qsa import qsa_attention
from vllm_torchtpu.models.qwen4_exp.kernels.qsa import (
    _write_ring,
)
from vllm_torchtpu.models.qwen4_exp.kernels.qsa import (
    qsa_attention as qsa_attention_kernel,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention import Qwen4ExpAttention
from vllm_torchtpu.models.qwen4_exp.layers.attention.qsa import qsa_ring_size
from vllm_torchtpu.models.qwen4_exp.qsa_limits import dense_max_model_len
from vllm_torchtpu.runner.kv_cache_qsa import QsaSideCacheOwner

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence


def _apply_partial_rope(x: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    """NeoX RoPE on ``x`` [T, heads, dim] with per-token ``cos_sin`` rows."""
    rotary_dim = cos_sin.shape[-1]
    cos, sin = cos_sin.float().unsqueeze(1).chunk(2, dim=-1)
    rot, rest = x[..., :rotary_dim].float(), x[..., rotary_dim:]
    x1, x2 = rot.chunk(2, dim=-1)
    rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return torch.cat([rot.to(x.dtype), rest], dim=-1)


H, KVH, D, DI, IH = 4, 2, 32, 16, 3
RATIO, TOPK = 4, 2
# Two compressed blocks per main page, the smallest an index page can hold.
PAGE, PAGES_PER_REQ = 2 * RATIO, 5
BLOCKS_PER_PAGE = PAGE // RATIO
ROTARY = 8
SCALE = D**-0.5
_MAIN_PAGE_SHAPE = (PAGE, 2 * KVH, 1, 128)
_QSA_KWARGS = {
    "num_kv_heads": KVH,
    "compress_ratio": RATIO,
    "topk_blocks": TOPK,
    "scale": SCALE,
    "norm_eps": 1e-6,
}


def _index_pool(num_pages: int, blocks_per_page: int = BLOCKS_PER_PAGE) -> jax.Array:
    return jnp.zeros((num_pages, blocks_per_page // 2, 2, DI), jnp.bfloat16)


def _raw_ring(num_slots: int, ring_size: int = RATIO) -> jax.Array:
    return jnp.zeros((num_slots, ring_size, DI), jnp.bfloat16)


def _bf16(x: torch.Tensor) -> torch.Tensor:
    """``x`` after a round trip through the indexer cache's bfloat16."""
    return x.to(torch.bfloat16).float()


def _to_torch(x: jax.Array) -> torch.Tensor:
    return torch.from_numpy(np.asarray(x, dtype=np.float32).copy())


def _cos_sin(max_pos: int) -> torch.Tensor:
    inv_freq = 1.0 / (1e4 ** (torch.arange(0, ROTARY, 2).float() / ROTARY))
    freqs = torch.arange(max_pos).float()[:, None] * inv_freq
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


def _cos_sin_rows(
    cos_sin: torch.Tensor, positions: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """(index, pooled) per-token rows the model gathers for ``_qsa_attention``."""
    table = jnp.asarray(cos_sin.numpy())
    return table[positions], table[jnp.maximum(positions - (RATIO - 1), 0)]


def _gemma_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + weight)


def _reference_pooled_keys(
    seq: dict[str, torch.Tensor],
    num_blocks: int,
    k_norm_weight: torch.Tensor,
    cos_sin: torch.Tensor,
) -> torch.Tensor:
    """Compressed keys as cached: bf16 raw keys pooled in fp32, stored in bf16."""
    raw = _bf16(seq["raw"][: num_blocks * RATIO]).view(num_blocks, RATIO, DI)
    pooled = _gemma_norm(raw.mean(1), k_norm_weight)
    starts = torch.arange(num_blocks) * RATIO
    return _bf16(_apply_partial_rope(pooled[:, None], cos_sin[starts])[:, 0])


def _cached_keys(
    index_pool: jax.Array,
    table: torch.Tensor,
    num_blocks: int,
    blocks_per_page: int = BLOCKS_PER_PAGE,
) -> torch.Tensor:
    """The first ``num_blocks`` compressed keys of the request with ``table``."""
    pool = _to_torch(index_pool)
    keys = torch.empty(num_blocks, DI)
    for b in range(num_blocks):
        offset = b % blocks_per_page
        keys[b] = pool[table[b // blocks_per_page], offset // 2, offset % 2]
    return keys


def _reference(
    seq: dict[str, torch.Tensor],
    p: int,
    keys: torch.Tensor,
    cos_sin: torch.Tensor,
) -> torch.Tensor:
    """HF's indexer and masked attention for the query at position p.

    ``keys`` are the cached compressed keys of the request's complete blocks.
    Selecting with them rather than recomputed ones keeps a near-tie between
    two blocks from flipping on a bfloat16 rounding difference; the cached
    keys are checked against ``_reference_pooled_keys`` separately.
    """
    visible = p + 1
    num_blocks = visible // RATIO
    selected = list(range(visible))
    if num_blocks > 0:
        keys = keys[:num_blocks]
        iq_roped = _apply_partial_rope(seq["iq"][p : p + 1], cos_sin[p : p + 1])[0]
        scores = torch.relu(iq_roped @ keys.T).sum(0) / math.sqrt(DI)
        # ReLU leaves exact ties at 0; like the kernel, prefer earlier blocks.
        order = torch.sort(scores, descending=True, stable=True).indices
        top = order[: min(TOPK, num_blocks)]
        selected = [b * RATIO + i for b in top.tolist() for i in range(RATIO)]
        selected += list(range(num_blocks * RATIO, visible))
    idx = torch.tensor(sorted(selected))
    k = seq["k"][idx].repeat_interleave(H // KVH, dim=1)  # [S, H, D]
    v = seq["v"][idx].repeat_interleave(H // KVH, dim=1)
    logits = torch.einsum("hd,shd->hs", seq["q"][p], k) * SCALE
    return torch.einsum("hs,shd->hd", logits.softmax(-1), v)


def _dense(seq: dict[str, torch.Tensor], p: int) -> torch.Tensor:
    k = seq["k"][: p + 1].repeat_interleave(H // KVH, dim=1)
    v = seq["v"][: p + 1].repeat_interleave(H // KVH, dim=1)
    logits = torch.einsum("hd,shd->hs", seq["q"][p], k) * SCALE
    return torch.einsum("hs,shd->hd", logits.softmax(-1), v)


def _write_main(
    pool: torch.Tensor,
    tables: torch.Tensor,
    req: int,
    positions: Sequence[int],
    seq: dict[str, torch.Tensor],
) -> None:
    """What ragged paged attention writes: K/V of each kv head at 2h / 2h+1."""
    for p in positions:
        page = tables[req, p // PAGE]
        for h in range(KVH):
            pool[page, p % PAGE, 2 * h, 0, :D] = seq["k"][p, h]
            pool[page, p % PAGE, 2 * h + 1, 0, :D] = seq["v"][p, h]


class _Sim:
    """Feeds ``qsa_attention_kernel`` step by step and keeps its indexer cache.

    Request ``r`` owns main pages ``1 + r, 1 + r + num_reqs, ...``; page 0 is
    the null page. ``ring_slots[r]`` is its raw-key ring slot (default ``r``).
    """

    def __init__(
        self,
        lengths: Sequence[int],
        *,
        ring_size: int = RATIO,
        ring_slots: Sequence[int] | None = None,
    ) -> None:
        torch.manual_seed(0)
        num_reqs = len(lengths)
        self.seqs = [
            {
                "q": torch.randn(n, H, D),
                "k": torch.randn(n, KVH, D),
                "v": torch.randn(n, KVH, D),
                "iq": torch.randn(n, IH, DI),
                "raw": torch.randn(n, DI),
                # Raw keys of speculative tokens that are rejected later.
                "junk": torch.randn(n, DI),
            }
            for n in lengths
        ]
        self.k_norm_weight = torch.randn(DI) * 0.1
        self.cos_sin = _cos_sin(64)
        self.num_pages = 1 + num_reqs * PAGES_PER_REQ
        self.tables = torch.tensor(
            [
                [1 + r + num_reqs * i for i in range(PAGES_PER_REQ)]
                for r in range(num_reqs)
            ]
        )
        self.main_pool = torch.zeros(self.num_pages, *_MAIN_PAGE_SHAPE)
        self.ring_slots = list(range(num_reqs) if ring_slots is None else ring_slots)
        self.raw_ring = _raw_ring(max(self.ring_slots) + 1, ring_size)
        self.index_pool = _index_pool(self.num_pages, BLOCKS_PER_PAGE)
        self.seq_lens = [0] * num_reqs

    def step(
        self,
        rows: Sequence[Sequence[int]],
        *,
        order: Sequence[int] | None = None,
        junk: Collection[tuple[int, int]] = (),
        block_tile: int = 4096,
        tables: torch.Tensor | None = None,
    ) -> dict[tuple[int, int], torch.Tensor]:
        """Runs one step and returns the attention output of each token.

        ``rows[r]`` lists the consecutive positions request ``r`` computes,
        ``order`` the batch row of each request, ``junk`` the ``(request,
        position)`` tokens whose raw key is a rejected draft's, and ``tables``
        overrides the block tables the kernel sees.
        """
        order = list(range(len(rows)) if order is None else order)
        for r, positions in enumerate(rows):
            _write_main(self.main_pool, self.tables, r, positions, self.seqs[r])
            if positions:
                self.seq_lens[r] = positions[-1] + 1
        flat = [(r, p) for r in order for p in rows[r]]
        pad = 3

        def padded(values: list[torch.Tensor]) -> jax.Array:
            padding = [torch.zeros_like(values[0])] * pad
            return jnp.asarray(torch.stack(values + padding).numpy())

        def tokens(name: str) -> jax.Array:
            return padded([self.seqs[r][name][p] for r, p in flat])

        raw = [self.seqs[r]["junk" if (r, p) in junk else "raw"][p] for r, p in flat]
        positions = jnp.asarray([p for _, p in flat] + [0] * pad, jnp.int32)
        index_cos_sin, pooled_cos_sin = _cos_sin_rows(self.cos_sin, positions)
        tables = self.tables if tables is None else tables
        out, self.index_pool, self.raw_ring = qsa_attention_kernel(
            q=tokens("q"),
            index_q=tokens("iq"),
            raw_keys=padded(raw),
            dense_out=padded([_dense(self.seqs[r], p) for r, p in flat]),
            positions=positions,
            query_start_loc=jnp.asarray(
                np.cumsum([0] + [len(rows[r]) for r in order]), jnp.int32
            ),
            seq_lens=jnp.asarray([self.seq_lens[r] for r in order], jnp.int32),
            block_tables=jnp.asarray(tables[order].reshape(-1).numpy(), jnp.int32),
            main_pool=jnp.asarray(self.main_pool.numpy()),
            index_pool=self.index_pool,
            raw_ring=self.raw_ring,
            index_cos_sin=index_cos_sin,
            pooled_cos_sin=pooled_cos_sin,
            k_norm_weight=jnp.asarray(self.k_norm_weight.numpy()),
            kv_scales=jnp.ones(2, jnp.float32),
            **_QSA_KWARGS,
            raw_ring_indices=jnp.asarray(
                [self.ring_slots[r] for r in order], jnp.int32
            ),
            token_batch=4,
            block_tile=block_tile,
        )
        out = _to_torch(out)
        return {token: out[i] for i, token in enumerate(flat)}

    def check_outputs(self, outs: dict[tuple[int, int], torch.Tensor]) -> None:
        """Every output matches the reference, and so do the keys it used."""
        for r, seq_len in enumerate(self.seq_lens):
            self.check_cached_keys(r, seq_len)
        for (r, p), out in outs.items():
            keys = self.cached_keys(r, (p + 1) // RATIO)
            expected = _reference(self.seqs[r], p, keys, self.cos_sin)
            torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)

    def cached_keys(self, req: int, num_blocks: int) -> torch.Tensor:
        """The index pool's compressed keys of ``req``'s first ``num_blocks``."""
        return _cached_keys(
            self.index_pool,
            self.tables[req],
            num_blocks,
            BLOCKS_PER_PAGE,
        )

    def check_cached_keys(self, req: int, num_tokens: int) -> None:
        """Every block completed within ``num_tokens`` holds the reference key."""
        num_blocks = num_tokens // RATIO
        expected = _reference_pooled_keys(
            self.seqs[req], num_blocks, self.k_norm_weight, self.cos_sin
        )
        # One bfloat16 ulp: the pooling sums are not bit-reproducible.
        torch.testing.assert_close(
            self.cached_keys(req, num_blocks), expected, rtol=1e-2, atol=1e-3
        )

    def check_ring(self, req: int, positions: Sequence[int]) -> None:
        """The ring slot of ``req`` holds the raw keys of ``positions``."""
        ring = _to_torch(self.raw_ring)[self.ring_slots[req]]
        for p in positions:
            assert torch.equal(ring[p % ring.shape[0]], _bf16(self.seqs[req]["raw"][p]))


def _rows_per_step(chunks: Sequence[Sequence[int]]) -> list[list[list[int]]]:
    """Per step, the positions each request computes given its chunk lengths."""
    done = [0] * len(chunks)
    steps = []
    for step in range(max(map(len, chunks))):
        rows = []
        for r, chunk in enumerate(chunks):
            n = chunk[step] if step < len(chunk) else 0
            rows.append(list(range(done[r], done[r] + n)))
            done[r] += n
        steps.append(rows)
    return steps


@pytest.mark.parametrize("block_tile", [4096, 3], ids=["single_tile", "multi_tile"])
@pytest.mark.parametrize(
    "chunks",
    [[[23], [30]], [[11, 1, 1, 10], [7, 9, 1, 13]], [[1] * 23, [20, 10]]],
    ids=["one_step", "mixed", "decode"],
)
def test_any_chunking_matches_reference_math(
    chunks: list[list[int]], block_tile: int
) -> None:
    """Blocks that straddle decode steps or prefill chunks pool the same keys."""
    sim = _Sim([sum(c) for c in chunks])
    with jax.default_matmul_precision("highest"):
        for rows in _rows_per_step(chunks):
            sim.check_outputs(sim.step(rows, block_tile=block_tile))
    for r, chunk in enumerate(chunks):
        sim.check_cached_keys(r, sum(chunk))
    # Padding tokens and padded requests never write the null page.
    assert not np.asarray(sim.index_pool[0], dtype=np.float32).any()


def test_write_ring_masks_non_tail_tokens_and_respects_request_boundaries() -> None:
    """Only the last ``ring_size`` tokens of each request are scattered.

    On TPU, duplicate scatter indices have undefined write order; masking out
    tokens before each request's tail guarantees distinct ``(slot, pos % R)``
    writes. Using non-overwriting positions in the tail detects any missing
    tail mask even on CPU where scatter executes sequentially.
    """
    ring_size = 4
    # Req 0 has 6 tokens: tokens 0..1 (pos 0, 1) are outside the 4-token tail
    # and must be dropped; tokens 2..5 (pos 2, 3, 6, 7 -> mod 4 = 2, 3, 2, 3)
    # never touch ring positions 0 or 1. Req 1 has 2 tokens right after req 0,
    # ensuring req 0's tail tokens (2..5) are not masked by req 1.
    request = jnp.asarray([0, 0, 0, 0, 0, 0, 1, 1], jnp.int32)
    valid = jnp.ones((8,), jnp.bool_)
    positions = jnp.asarray([0, 1, 2, 3, 6, 7, 0, 1], jnp.int32)
    ring_slots = jnp.asarray([0, 0, 0, 0, 0, 0, 1, 1], jnp.int32)
    raw_k = jnp.arange(1, 9, dtype=jnp.bfloat16)[:, None] * jnp.ones(
        (1, DI), jnp.bfloat16
    )
    updated = _write_ring(
        _raw_ring(2, ring_size),
        raw_k,
        ring_slots,
        request=request,
        valid=valid,
        positions=positions,
    )
    ring_np = np.asarray(updated, dtype=np.float32)
    # Tokens 0 and 1 were masked out by the tail guard, leaving slots 0..1 zero.
    assert not ring_np[0, 0].any()
    assert not ring_np[0, 1].any()
    # Req 0's tail wrote slots 2 and 3, and req 1 wrote its own slots 0 and 1.
    assert np.all(ring_np[0, 2] > 0)
    assert np.all(ring_np[0, 3] > 0)
    assert np.all(ring_np[1, 0] == 7.0)
    assert np.all(ring_np[1, 1] == 8.0)


def test_padding_tokens_at_block_boundary_never_write_index_pool() -> None:
    """Padding rows carrying block-closing positions must not write index_pool."""
    num_pages = 1 + PAGES_PER_REQ
    # 1 real token at pos 0, followed by 3 padding tokens whose positions land
    # on block boundaries (3, 7, 11) and one large stale position (999).
    positions = jnp.asarray([0, RATIO - 1, 2 * RATIO - 1, 999], jnp.int32)
    index_cos_sin, pooled_cos_sin = _cos_sin_rows(
        _cos_sin(1024), jnp.minimum(positions, 1023)
    )
    _, index_pool, raw_ring = qsa_attention_kernel(
        q=jnp.ones((4, H, D), jnp.bfloat16),
        index_q=jnp.ones((4, IH, DI), jnp.bfloat16),
        raw_keys=jnp.ones((4, DI), jnp.bfloat16),
        dense_out=jnp.zeros((4, H, D), jnp.bfloat16),
        positions=positions,
        query_start_loc=jnp.asarray([0, 1], jnp.int32),
        seq_lens=jnp.asarray([1], jnp.int32),
        block_tables=jnp.arange(1, num_pages, dtype=jnp.int32),
        main_pool=jnp.zeros((num_pages, *_MAIN_PAGE_SHAPE), jnp.bfloat16),
        index_pool=_index_pool(num_pages),
        raw_ring=_raw_ring(1),
        index_cos_sin=index_cos_sin,
        pooled_cos_sin=pooled_cos_sin,
        k_norm_weight=jnp.zeros(DI, jnp.bfloat16),
        kv_scales=jnp.ones(2, jnp.float32),
        raw_ring_indices=jnp.zeros((1,), jnp.int32),
        **_QSA_KWARGS,
        token_batch=4,
    )
    assert not np.asarray(index_pool, dtype=np.float32).any()
    ring_np = np.asarray(raw_ring, dtype=np.float32)
    assert np.all(ring_np[0, 0] == 1.0)
    assert not ring_np[0, 1:].any()


def test_ring_slots_follow_requests_across_batch_reordering() -> None:
    """A request keeps its ring slot when its batch row changes between steps."""
    chunks = [[5, 1, 2, 1, 3], [2, 3, 1, 2, 1]]
    sim = _Sim([sum(c) for c in chunks], ring_slots=[2, 0])
    with jax.default_matmul_precision("highest"):
        for step, rows in enumerate(_rows_per_step(chunks)):
            sim.check_outputs(sim.step(rows, order=[1, 0] if step % 2 else [0, 1]))
    for r, chunk in enumerate(chunks):
        sim.check_cached_keys(r, sum(chunk))
        sim.check_ring(r, range(sum(chunk) - RATIO, sum(chunk)))
    # No request owns slot 1.
    assert not np.asarray(sim.raw_ring[1], dtype=np.float32).any()


def test_prefill_longer_than_the_ring_keeps_its_last_raw_keys() -> None:
    """Only the last ring_size raw keys of a long step are kept, uncollided."""
    num_prefill, num_tokens = 22, 25
    sim = _Sim([num_tokens])
    sim.step([list(range(num_prefill))])
    sim.check_cached_keys(0, num_prefill)
    sim.check_ring(0, range(num_prefill - RATIO, num_prefill))
    # The next step closes the block the prefill left open from the ring.
    sim.step([list(range(num_prefill, num_tokens))])
    sim.check_cached_keys(0, num_tokens)
    sim.check_ring(0, range(num_tokens - RATIO, num_tokens))


@pytest.mark.parametrize("tail", range(RATIO))
def test_verify_recovery_at_every_compression_boundary(tail: int) -> None:
    """Verify K=3 with 0..3 accepted drafts in one batch, then reorder it."""
    start = 2 * PAGE + tail
    # Each row commits the input token and a different number of drafts.
    committed = [start + 1 + accepted for accepted in range(4)]
    end = 3 * PAGE
    sim = _Sim([end] * 4, ring_size=2 * RATIO, ring_slots=[2, 4, 1, 3])
    with jax.default_matmul_precision("highest"):
        sim.step([range(start)] * 4)
        rejected = {
            (r, pos)
            for r, stop in enumerate(committed)
            for pos in range(stop, start + 4)
        }
        sim.step([range(start, start + 4)] * 4, junk=rejected)
        for r, stop in enumerate(committed):
            # Ignore rejected positions, but not a committed unfinished block.
            sim.check_cached_keys(r, stop)
            sim.check_ring(r, range(stop - stop % RATIO, stop))
        resumed = sim.step([range(stop, end) for stop in committed], order=[3, 0, 2, 1])
        sim.check_outputs(resumed)


def test_aligned_prefix_reuses_remapped_pages_without_old_ring() -> None:
    """A restored prefix uses new physical pages and an unrelated ring slot."""
    prefix = 2 * PAGE
    sim = _Sim([prefix + RATIO], ring_slots=[1])
    sim.step([range(prefix)])
    # Move both buffers, invalidate the source and leave the new slot dirty.
    src, dst = [1, 2], [3, 4]
    sim.main_pool[dst] = sim.main_pool[src]
    sim.main_pool[src] = torch.nan
    ids = jnp.array(src)
    sim.index_pool = sim.index_pool.at[jnp.array(dst)].set(sim.index_pool[ids])
    sim.index_pool = sim.index_pool.at[ids].set(jnp.nan)
    sim.tables[0, :3] = torch.tensor([3, 4, 5])
    sim.ring_slots = [0]
    sim.raw_ring = jnp.full_like(sim.raw_ring, jnp.nan)
    with jax.default_matmul_precision("highest"):
        for pos in range(prefix, prefix + RATIO):
            sim.check_outputs(sim.step([[pos]]))
    sim.check_ring(0, range(prefix, prefix + RATIO))


def test_rejected_drafts_are_rewritten_before_they_are_read() -> None:
    """A ring covering the open block plus the drafts needs no rollback."""
    num_drafts = RATIO - 1
    ring_size = 2 * RATIO  # Smallest multiple of RATIO >= RATIO + num_drafts.
    num_tokens = 4 * RATIO
    sim = _Sim([num_tokens], ring_size=ring_size)
    # Block 2 is open with one committed raw key (position 8).
    sim.step([list(range(9))])
    # A verify window: positions 9 and 10 are accepted, 11 and 12 rejected.
    # It closes block 2 with a rejected key and writes rejected raw keys.
    window = list(range(9, 9 + 1 + num_drafts))
    sim.step([window], junk={(0, 11), (0, 12)})
    block2 = sim.cached_keys(0, 3)[2].clone()
    # The next window recomputes from position 11 and closes block 2 again.
    sim.step([list(range(11, 11 + 1 + num_drafts))])
    sim.check_cached_keys(0, 3 * RATIO)
    assert not torch.equal(sim.cached_keys(0, 3)[2], block2)
    # Block 3 then closes from ring keys the recomputed window rewrote.
    sim.step([[15]])
    sim.check_cached_keys(0, num_tokens)


@pytest.mark.parametrize("slot", [-1, 1], ids=["negative", "past_the_ring"])
def test_requests_without_a_ring_slot_drop_ring_writes_and_straddling_blocks(
    slot: int,
) -> None:
    sim = _Sim([2 * RATIO], ring_slots=[0])
    sim.ring_slots = [slot]
    # Block 0 is complete within the step, so it needs no ring.
    sim.step([list(range(RATIO + 2))])
    sim.check_cached_keys(0, RATIO)
    # Block 1 needs positions 4 and 5 from an earlier step: it is not written.
    sim.step([[RATIO + 2, RATIO + 3]])
    assert not sim.cached_keys(0, 2)[1].any()
    assert not np.asarray(sim.raw_ring, dtype=np.float32).any()


@pytest.mark.parametrize("page", [-1, 1 + PAGES_PER_REQ], ids=["negative", "too_large"])
def test_out_of_range_pages_are_not_written(page: int) -> None:
    sim = _Sim([2 * RATIO])
    sim.step([list(range(2 * RATIO))], tables=torch.full_like(sim.tables, page))
    assert not np.asarray(sim.index_pool, dtype=np.float32).any()


@pytest.mark.parametrize("page", [-1, 1 + PAGES_PER_REQ])
def test_unmapped_pages_do_not_contribute_to_sparse_attention(page: int) -> None:
    # Three complete blocks trigger sparse attention. If the first page is
    # unmapped, only the last block may contribute, even though top-k is two.
    n = PAGE + RATIO
    sim = _Sim([n])
    sim.seqs[0]["v"].fill_(9)
    sim.seqs[0]["v"][PAGE:].fill_(1)
    tables = sim.tables.clone()
    tables[0, 0] = page
    out = sim.step([list(range(n))], tables=tables)[0, n - 1]
    torch.testing.assert_close(out, torch.ones_like(out))
    # All selected slots are masked. Never return NaNs or a clamped KV row.
    tables.fill_(page)
    out = sim.step([list(range(n))], tables=tables)[0, n - 1]
    torch.testing.assert_close(out, torch.zeros_like(out))


def test_unmapped_page_zero_nan_in_index_pool_cannot_poison_output() -> None:
    """NaNs in unmapped index_pool page 0 must be zeroed before top-k scoring."""
    n = PAGE + RATIO
    sim = _Sim([n])
    sim.index_pool = sim.index_pool.at[0].set(jnp.nan)
    sim.seqs[0]["v"].fill_(9)
    sim.seqs[0]["v"][PAGE:].fill_(1)
    tables = sim.tables.clone()
    tables[0, 0] = -1
    out = sim.step([list(range(n))], tables=tables)[0, n - 1]
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.ones_like(out))


def test_indexer_head_dim_larger_than_head_dim_matches_reference() -> None:
    """The compact side caches allow ``indexer_head_dim > head_dim``."""
    torch.manual_seed(7)
    d_small, di_large = 16, 48
    n = 23
    seq = {
        "q": torch.randn(n, H, d_small),
        "k": torch.randn(n, KVH, d_small),
        "v": torch.randn(n, KVH, d_small),
        "iq": torch.randn(n, IH, di_large),
        "raw": torch.randn(n, di_large),
    }
    k_norm_weight = torch.randn(di_large) * 0.1
    cos_sin = _cos_sin(64)
    num_pages = 1 + PAGES_PER_REQ
    tables = torch.arange(1, num_pages, dtype=torch.int32)
    main_pool = torch.zeros(num_pages, PAGE, 2 * KVH, 1, 128)
    for p in range(n):
        page = tables[p // PAGE]
        for h in range(KVH):
            main_pool[page, p % PAGE, 2 * h, 0, :d_small] = seq["k"][p, h]
            main_pool[page, p % PAGE, 2 * h + 1, 0, :d_small] = seq["v"][p, h]
    positions = jnp.arange(n, dtype=jnp.int32)
    index_cos_sin, pooled_cos_sin = _cos_sin_rows(cos_sin, positions)
    dense_out = torch.stack(
        [
            torch.einsum(
                "hs,shd->hd",
                (
                    torch.einsum(
                        "hd,shd->hs",
                        seq["q"][p],
                        seq["k"][: p + 1].repeat_interleave(H // KVH, dim=1),
                    )
                    * (d_small**-0.5)
                ).softmax(-1),
                seq["v"][: p + 1].repeat_interleave(H // KVH, dim=1),
            )
            for p in range(n)
        ]
    )
    with jax.default_matmul_precision("highest"):
        out, index_pool, _ = qsa_attention_kernel(
            q=jnp.asarray(seq["q"].numpy()),
            index_q=jnp.asarray(seq["iq"].numpy()),
            raw_keys=jnp.asarray(seq["raw"].numpy()),
            dense_out=jnp.asarray(dense_out.numpy()),
            positions=positions,
            query_start_loc=jnp.asarray([0, n], jnp.int32),
            seq_lens=jnp.asarray([n], jnp.int32),
            block_tables=jnp.asarray(tables.numpy(), jnp.int32),
            main_pool=jnp.asarray(main_pool.numpy()),
            index_pool=jnp.zeros(
                (num_pages, BLOCKS_PER_PAGE // 2, 2, di_large), jnp.bfloat16
            ),
            raw_ring=jnp.zeros((1, RATIO, di_large), jnp.bfloat16),
            index_cos_sin=index_cos_sin,
            pooled_cos_sin=pooled_cos_sin,
            k_norm_weight=jnp.asarray(k_norm_weight.numpy()),
            kv_scales=jnp.ones(2, jnp.float32),
            raw_ring_indices=jnp.zeros((1,), jnp.int32),
            num_kv_heads=KVH,
            compress_ratio=RATIO,
            topk_blocks=TOPK,
            scale=d_small**-0.5,
            norm_eps=1e-6,
            token_batch=4,
        )
    num_blocks = n // RATIO
    raw_ref = _bf16(seq["raw"][: num_blocks * RATIO]).view(num_blocks, RATIO, di_large)
    pooled_ref = _gemma_norm(raw_ref.mean(1), k_norm_weight)
    expected_keys = _bf16(
        _apply_partial_rope(
            pooled_ref[:, None], cos_sin[torch.arange(num_blocks) * RATIO]
        )[:, 0]
    )
    pool_t = _to_torch(index_pool)
    cached = torch.stack(
        [
            pool_t[
                tables[b // BLOCKS_PER_PAGE],
                (b % BLOCKS_PER_PAGE) // 2,
                (b % BLOCKS_PER_PAGE) % 2,
            ]
            for b in range(num_blocks)
        ]
    )
    torch.testing.assert_close(cached, expected_keys, rtol=1e-2, atol=1e-3)
    out_t = _to_torch(out)
    for p in range((TOPK + 1) * RATIO - 1, n):
        visible = p + 1
        nb = visible // RATIO
        iq_roped = _apply_partial_rope(seq["iq"][p : p + 1], cos_sin[p : p + 1])[0]
        scores = torch.relu(iq_roped @ cached[:nb].T).sum(0) / math.sqrt(di_large)
        top = torch.sort(scores, descending=True, stable=True).indices[:TOPK]
        selected = [b * RATIO + i for b in top.tolist() for i in range(RATIO)]
        selected += list(range(nb * RATIO, visible))
        idx = torch.tensor(sorted(selected))
        k = seq["k"][idx].repeat_interleave(H // KVH, dim=1)
        v = seq["v"][idx].repeat_interleave(H // KVH, dim=1)
        logits = torch.einsum("hd,shd->hs", seq["q"][p], k) * (d_small**-0.5)
        expected = torch.einsum("hs,shd->hd", logits.softmax(-1), v)
        torch.testing.assert_close(out_t[p], expected, rtol=1e-5, atol=1e-5)


def test_short_queries_return_dense_output_unchanged() -> None:
    """Steps whose queries all see at most TOPK complete blocks skip the
    sparse path and return dense_out unchanged."""
    torch.manual_seed(1)
    n = (TOPK + 1) * RATIO - 1
    dense = torch.randn(n, H, D)
    positions = jnp.arange(n, dtype=jnp.int32)
    index_cos_sin, pooled_cos_sin = _cos_sin_rows(_cos_sin(64), positions)
    out, _, _ = qsa_attention_kernel(
        q=jnp.zeros((n, H, D)),
        index_q=jnp.zeros((n, IH, DI)),
        raw_keys=jnp.zeros((n, DI)),
        dense_out=jnp.asarray(dense.numpy()),
        positions=positions,
        query_start_loc=jnp.asarray([0, n], jnp.int32),
        seq_lens=jnp.asarray([n], jnp.int32),
        block_tables=jnp.arange(1, 1 + PAGES_PER_REQ, dtype=jnp.int32),
        main_pool=jnp.zeros((1 + PAGES_PER_REQ, *_MAIN_PAGE_SHAPE)),
        index_pool=_index_pool(1 + PAGES_PER_REQ),
        raw_ring=_raw_ring(1),
        index_cos_sin=index_cos_sin,
        pooled_cos_sin=pooled_cos_sin,
        k_norm_weight=jnp.zeros(DI),
        kv_scales=jnp.ones(2, jnp.float32),
        raw_ring_indices=jnp.zeros((1,), jnp.int32),
        **_QSA_KWARGS,
        token_batch=4,
    )
    np.testing.assert_array_equal(np.asarray(out), dense.numpy())


def test_nan_in_unwritten_tail_does_not_reach_output() -> None:
    """Uninitialized fp8 NaNs in masked-out tail slots must not poison output."""
    n = (TOPK + 1) * RATIO
    main_pool = jnp.full(
        (1 + PAGES_PER_REQ, *_MAIN_PAGE_SHAPE), jnp.nan, dtype=jnp.float8_e4m3fn
    )
    # Write finite values only to the [0, n) positions used by the request.
    slots = jnp.arange(PAGE, PAGE + n)
    flat = main_pool.reshape(-1, *_MAIN_PAGE_SHAPE[1:])
    main_pool = (
        flat.at[slots]
        .set(jnp.ones((n, *_MAIN_PAGE_SHAPE[1:]), dtype=jnp.float8_e4m3fn))
        .reshape(main_pool.shape)
    )
    positions = jnp.arange(n, dtype=jnp.int32)
    index_cos_sin, pooled_cos_sin = _cos_sin_rows(_cos_sin(64), positions)
    out, _, _ = qsa_attention_kernel(
        q=jnp.ones((n, H, D), dtype=jnp.bfloat16),
        index_q=jnp.ones((n, IH, DI), dtype=jnp.bfloat16),
        raw_keys=jnp.ones((n, DI), dtype=jnp.bfloat16),
        dense_out=jnp.zeros((n, H, D), dtype=jnp.bfloat16),
        positions=positions,
        query_start_loc=jnp.asarray([0, n], jnp.int32),
        seq_lens=jnp.asarray([n], jnp.int32),
        block_tables=jnp.arange(1, 1 + PAGES_PER_REQ, dtype=jnp.int32),
        main_pool=main_pool,
        index_pool=_index_pool(1 + PAGES_PER_REQ),
        raw_ring=_raw_ring(1),
        index_cos_sin=index_cos_sin,
        pooled_cos_sin=pooled_cos_sin,
        k_norm_weight=jnp.zeros(DI, dtype=jnp.bfloat16),
        kv_scales=jnp.ones(2, jnp.float32),
        raw_ring_indices=jnp.zeros((1,), jnp.int32),
        **_QSA_KWARGS,
        token_batch=4,
    )
    assert np.isfinite(np.asarray(out, dtype=np.float32)).all()


def test_short_block_table_smaller_than_topk_compiles_under_jit() -> None:
    """Short most_model_len buckets with total_blocks < topk_blocks compile."""
    topk_blocks = 4
    num_pages = 2  # page 0 sentinel + 1 mapped page -> total_blocks == 2 < 4.
    n = RATIO
    jitted = jax.jit(
        qsa_attention_kernel,
        static_argnames=(
            "num_kv_heads",
            "compress_ratio",
            "topk_blocks",
            "scale",
            "norm_eps",
            "token_batch",
            "block_tile",
        ),
    )
    rows = jnp.zeros((n, ROTARY), dtype=jnp.float32)
    dense_out = jnp.ones((n, H, D), dtype=jnp.bfloat16)
    base = {
        "q": jnp.ones((n, H, D), dtype=jnp.bfloat16),
        "index_q": jnp.ones((n, IH, DI), dtype=jnp.bfloat16),
        "raw_keys": jnp.ones((n, DI), dtype=jnp.bfloat16),
        "dense_out": dense_out,
        "query_start_loc": jnp.asarray([0, n], jnp.int32),
        "seq_lens": jnp.asarray([n], jnp.int32),
        "block_tables": jnp.asarray([1], jnp.int32),
        "main_pool": jnp.ones((num_pages, *_MAIN_PAGE_SHAPE), dtype=jnp.bfloat16),
        "index_pool": _index_pool(num_pages),
        "raw_ring": _raw_ring(1),
        "index_cos_sin": rows,
        "pooled_cos_sin": rows,
        "k_norm_weight": jnp.zeros(DI, dtype=jnp.bfloat16),
        "kv_scales": jnp.ones(2, jnp.float32),
        "raw_ring_indices": jnp.zeros((1,), jnp.int32),
        "num_kv_heads": KVH,
        "compress_ratio": RATIO,
        "topk_blocks": topk_blocks,
        "scale": SCALE,
        "norm_eps": 1e-6,
        "token_batch": 4,
        "block_tile": 8,
    }
    # Dense positions trace the sparse branch under jax.lax.cond and return dense_out.
    out_dense, _, _ = jitted(**base, positions=jnp.arange(n, dtype=jnp.int32))
    np.testing.assert_array_equal(
        np.asarray(out_dense, dtype=np.float32),
        np.asarray(dense_out, dtype=np.float32),
    )
    # Even if a sparse position executes against a short block table, output is finite.
    sparse_pos = jnp.arange(
        (topk_blocks + 1) * RATIO, (topk_blocks + 2) * RATIO, dtype=jnp.int32
    )
    out_sparse, _, _ = jitted(**base, positions=sparse_pos)
    assert np.isfinite(np.asarray(out_sparse, dtype=np.float32)).all()


def test_compress_ratio_one_matches_reference() -> None:
    """compress_ratio=1 skips raw_ring reads and matches dense/sparse reference."""
    torch.manual_seed(7)
    ratio = 1
    topk = 4
    page_tokens = 2  # Two 1-token compressed blocks per page.
    pages_per_req = 6
    n = 10
    seq = {
        "q": torch.randn(n, H, D),
        "k": torch.randn(n, KVH, D),
        "v": torch.randn(n, KVH, D),
        "iq": torch.randn(n, IH, DI),
        "raw": torch.randn(n, DI),
    }
    k_norm_weight = torch.randn(DI) * 0.1
    cos_sin = _cos_sin(32)
    num_pages = 1 + pages_per_req
    tables = torch.arange(1, num_pages, dtype=torch.int32)
    main_pool = torch.zeros(num_pages, page_tokens, 2 * KVH, 1, 128)
    for pos in range(n):
        page = int(tables[pos // page_tokens])
        offset = pos % page_tokens
        for kv_h in range(KVH):
            main_pool[page, offset, 2 * kv_h, 0, :D] = seq["k"][pos, kv_h]
            main_pool[page, offset, 2 * kv_h + 1, 0, :D] = seq["v"][pos, kv_h]

    index_pool = jnp.zeros((num_pages, 1, 2, DI), jnp.bfloat16)
    raw_ring = jnp.zeros((1, 1, DI), jnp.bfloat16)
    dense_out = torch.zeros(n, H, D)
    outputs: list[torch.Tensor] = []
    # Run prefill [0..5) then 1-token decode steps [5..10).
    steps = [range(5), *(range(p, p + 1) for p in range(5, n))]
    for step in steps:
        pos = torch.tensor(list(step), dtype=torch.int32)
        cs = jnp.asarray(cos_sin[pos].numpy())
        with jax.default_matmul_precision("highest"):
            out, index_pool, raw_ring = qsa_attention_kernel(
                q=jnp.asarray(seq["q"][pos].numpy()),
                index_q=jnp.asarray(seq["iq"][pos].numpy()),
                raw_keys=jnp.asarray(seq["raw"][pos].numpy()),
                dense_out=jnp.asarray(dense_out[pos].numpy()),
                positions=jnp.asarray(pos.numpy()),
                query_start_loc=jnp.asarray([0, len(step)], jnp.int32),
                seq_lens=jnp.asarray([step[-1] + 1], jnp.int32),
                block_tables=jnp.asarray(tables.numpy()),
                main_pool=jnp.asarray(main_pool.numpy()),
                index_pool=index_pool,
                raw_ring=raw_ring,
                index_cos_sin=cs,
                pooled_cos_sin=cs,
                k_norm_weight=jnp.asarray(k_norm_weight.numpy()),
                kv_scales=jnp.ones(2, jnp.float32),
                raw_ring_indices=jnp.zeros((1,), jnp.int32),
                num_kv_heads=KVH,
                compress_ratio=ratio,
                topk_blocks=topk,
                scale=SCALE,
                norm_eps=1e-6,
                token_batch=4,
            )
        outputs.append(_to_torch(out))

    out_all = torch.cat(outputs, dim=0)
    # Pooled keys for compress_ratio=1 are norm(raw_k) + RoPE at each position.
    expected_keys = _bf16(
        _apply_partial_rope(
            _gemma_norm(seq["raw"], k_norm_weight)[:, None, :], cos_sin[:n]
        )[:, 0, :]
    )
    stored = _to_torch(index_pool)[tables.long()].reshape(-1, DI)[:n]
    torch.testing.assert_close(stored, expected_keys, rtol=1e-2, atol=1e-3)
    # Positions >= topk (i.e. (pos + 1) // 1 > topk -> pos >= topk) take sparse path.
    iq_rot = _apply_partial_rope(seq["iq"], cos_sin[:n])
    for p in range(topk, n):
        visible = p + 1
        dots = torch.einsum("hd,bd->hb", iq_rot[p], stored[:visible])
        scores = dots.clamp_min(0.0).sum(dim=0) / math.sqrt(DI)
        top = scores.topk(topk).indices
        k = seq["k"][top].repeat_interleave(H // KVH, dim=1)
        v = seq["v"][top].repeat_interleave(H // KVH, dim=1)
        logits = torch.einsum("hd,shd->hs", seq["q"][p], k) * SCALE
        expected = torch.einsum("hs,shd->hd", logits.softmax(-1), v)
        torch.testing.assert_close(out_all[p], expected, rtol=1e-4, atol=1e-4)


def _valid_kernel_inputs(n: int = RATIO) -> dict[str, object]:
    """Inputs ``qsa_attention_kernel`` accepts; tests override one at a time."""
    rows = jnp.zeros((n, ROTARY), dtype=jnp.float32)
    return {
        "q": jnp.zeros((n, H, D)),
        "index_q": jnp.zeros((n, IH, DI)),
        "raw_keys": jnp.zeros((n, DI)),
        "dense_out": jnp.zeros((n, H, D)),
        "positions": jnp.arange(n, dtype=jnp.int32),
        "query_start_loc": jnp.asarray([0, n], jnp.int32),
        "seq_lens": jnp.asarray([n], jnp.int32),
        "block_tables": jnp.arange(1, 1 + PAGES_PER_REQ, dtype=jnp.int32),
        "main_pool": jnp.zeros((1 + PAGES_PER_REQ, *_MAIN_PAGE_SHAPE)),
        "index_pool": _index_pool(1 + PAGES_PER_REQ),
        "raw_ring": _raw_ring(1),
        "index_cos_sin": rows,
        "pooled_cos_sin": rows,
        "k_norm_weight": jnp.zeros(DI),
        "kv_scales": jnp.ones(2, jnp.float32),
        "raw_ring_indices": jnp.zeros((1,), jnp.int32),
        **_QSA_KWARGS,
    }


def test_mismatched_input_shapes_are_rejected() -> None:
    n = RATIO
    one_row = jnp.zeros((1, ROTARY), dtype=jnp.float32)
    for match, override in (
        ("q and dense_out", {"dense_out": jnp.zeros((n, H, D + 1))}),
        ("index_cos_sin", {"index_cos_sin": one_row}),
        ("pooled_cos_sin", {"pooled_cos_sin": one_row}),
    ):
        with pytest.raises(ValueError, match=match):
            qsa_attention_kernel(**{**_valid_kernel_inputs(n), **override})


# Arrays are built inside the test: creating one here would initialize the JAX
# backend during collection.
@pytest.mark.parametrize(
    ("match", "name", "shape", "dtype"),
    [
        ("index_pool must be bfloat16", "index_pool", (6, 1, 2, DI), "float32"),
        ("index_pool must be a non-empty", "index_pool", (6, PAGE, 4, 1, 128), "bf16"),
        ("index_pool must be a non-empty", "index_pool", (6, 1, 2, DI + 1), "bf16"),
        ("at least 6 pages", "index_pool", (PAGES_PER_REQ, 1, 2, DI), "bf16"),
        ("blocks_per_index_page must be 2", "index_pool", (6, 2, 2, DI), "bf16"),
        # A main page must hold whole compressed blocks, and an even number.
        ("multiple of 2 compressed", "main_pool", (6, PAGE + 1, 4, 1, 128), "float32"),
        ("multiple of 2 compressed", "main_pool", (6, 3 * RATIO, 4, 1, 128), "float32"),
        ("raw_ring must be bfloat16", "raw_ring", (1, RATIO, DI), "float32"),
        (r"raw_ring must be \[num_ring_slots", "raw_ring", (RATIO, DI), "bf16"),
        ("positive multiple of compress_ratio", "raw_ring", (1, RATIO + 1, DI), "bf16"),
        (r"raw_ring_indices must be int32 \[1\]", "raw_ring_indices", (1,), "float32"),
        (r"raw_ring_indices must be int32 \[1\]", "raw_ring_indices", (2,), "int32"),
    ],
)
def test_invalid_indexer_cache_is_rejected(
    match: str, name: str, shape: tuple[int, ...], dtype: str
) -> None:
    jax_dtype = jnp.bfloat16 if dtype == "bf16" else jnp.dtype(dtype)
    inputs = {**_valid_kernel_inputs(), name: jnp.zeros(shape, jax_dtype)}
    with pytest.raises(ValueError, match=match):
        qsa_attention_kernel(**inputs)


def test_fp8_main_pool_with_kv_scales_matches_reference() -> None:
    """Sparse QSA dequantizes fp8 main_pool K/V with kv_scales accurately."""
    torch.manual_seed(2)
    n = 23
    k_scale, v_scale = 0.5, 0.25
    seq = {
        "q": torch.randn(n, H, D, dtype=torch.bfloat16),
        "k": (torch.randn(n, KVH, D) * 2.0).to(torch.float8_e4m3fn),
        "v": (torch.randn(n, KVH, D) * 2.0).to(torch.float8_e4m3fn),
        "iq": torch.randn(n, IH, DI, dtype=torch.bfloat16),
        "raw": torch.randn(n, DI, dtype=torch.bfloat16),
    }
    k_norm_weight = torch.randn(DI, dtype=torch.bfloat16) * 0.1
    cos_sin = _cos_sin(64)
    num_pages = 1 + PAGES_PER_REQ
    tables = torch.arange(1, num_pages, dtype=torch.int32)
    main_pool = torch.zeros(num_pages, *_MAIN_PAGE_SHAPE, dtype=torch.float8_e4m3fn)
    _write_main(main_pool, tables[None], 0, range(n), seq)

    positions = jnp.arange(n, dtype=jnp.int32)
    index_cos_sin, pooled_cos_sin = _cos_sin_rows(cos_sin, positions)
    with jax.default_matmul_precision("highest"):
        out, index_pool, _ = qsa_attention_kernel(
            q=jnp.asarray(seq["q"].float().numpy(), jnp.bfloat16),
            index_q=jnp.asarray(seq["iq"].float().numpy(), jnp.bfloat16),
            raw_keys=jnp.asarray(seq["raw"].float().numpy(), jnp.bfloat16),
            dense_out=jnp.zeros((n, H, D), jnp.bfloat16),
            positions=positions,
            query_start_loc=jnp.asarray([0, n], jnp.int32),
            seq_lens=jnp.asarray([n], jnp.int32),
            block_tables=jnp.asarray(tables.numpy(), jnp.int32),
            main_pool=jnp.asarray(main_pool.view(torch.uint8).numpy()).view(
                jnp.float8_e4m3fn
            ),
            index_pool=_index_pool(num_pages),
            raw_ring=_raw_ring(1),
            index_cos_sin=index_cos_sin,
            pooled_cos_sin=pooled_cos_sin,
            k_norm_weight=jnp.asarray(k_norm_weight.float().numpy(), jnp.bfloat16),
            kv_scales=jnp.asarray([k_scale, v_scale], jnp.float32),
            raw_ring_indices=jnp.zeros((1,), jnp.int32),
            **_QSA_KWARGS,
            token_batch=4,
        )
    # The index pool stays bfloat16 whatever the main pool's dtype is.
    assert index_pool.dtype == jnp.bfloat16
    ref_seq = {
        "q": seq["q"].float(),
        "k": seq["k"].float() * k_scale,
        "v": seq["v"].float() * v_scale,
        "iq": seq["iq"].float(),
        "raw": seq["raw"].float(),
    }
    keys = _cached_keys(index_pool, tables, n // RATIO)
    torch.testing.assert_close(
        keys,
        _reference_pooled_keys(ref_seq, n // RATIO, k_norm_weight.float(), cos_sin),
        rtol=1e-2,
        atol=1e-3,
    )
    out_t = _to_torch(out)
    # Positions >= (TOPK + 1) * RATIO - 1 take the sparse path.
    first_sparse = (TOPK + 1) * RATIO - 1
    for p in range(first_sparse, n):
        expected = _reference(ref_seq, p, keys, cos_sin)
        torch.testing.assert_close(out_t[p], expected, rtol=2e-2, atol=2e-2)


def test_qsa_op_donates_only_the_indexer_cache() -> None:
    """``donate_argnums`` names index_pool and raw_ring, never main_pool."""
    kernel = qsa_adapter._qsa_op._init_fn
    params = list(inspect.signature(kernel).parameters)
    assert [params[i] for i in kernel.donate_argnums] == ["index_pool", "raw_ring"]
    assert tuple(kernel.donate_argnums) == (
        qsa_adapter.INDEX_POOL_ARGNUM,
        qsa_adapter.RAW_RING_ARGNUM,
    )


def test_qsa_attention_adapter_updates_index_pool_and_raw_ring_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adapter copies both donated outputs back into the caller's buffers."""
    num_tokens = 4
    num_pages = 1 + PAGES_PER_REQ
    index_pool = torch.zeros(
        (num_pages, BLOCKS_PER_PAGE // 2, 2, DI), dtype=torch.bfloat16
    )
    raw_ring = torch.zeros((2, RATIO, DI), dtype=torch.bfloat16)
    expected_out = torch.full((num_tokens, H, D), 3.0, dtype=torch.bfloat16)
    expected_pool = torch.full_like(index_pool, 5.0)
    expected_ring = torch.full_like(raw_ring, 7.0)
    seen_dtypes: list[torch.dtype] = []

    def fake_op(*args: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Positions, query_start_loc, seq_lens, block_tables, raw_ring_indices.
        for idx in (4, 5, 6, 7, 15):
            arg = args[idx]
            assert isinstance(arg, torch.Tensor)
            seen_dtypes.append(arg.dtype)
        return expected_out, expected_pool, expected_ring

    monkeypatch.setattr(qsa_adapter, "_qsa_op", fake_op)
    out = qsa_attention(
        q=torch.zeros((num_tokens, H, D), dtype=torch.bfloat16),
        index_q=torch.zeros((num_tokens, IH, DI), dtype=torch.bfloat16),
        raw_keys=torch.zeros((num_tokens, DI), dtype=torch.bfloat16),
        dense_out=torch.zeros((num_tokens, H, D), dtype=torch.bfloat16),
        positions=torch.arange(num_tokens, dtype=torch.int64),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int64),
        seq_lens=torch.tensor([num_tokens], dtype=torch.int64),
        block_tables=torch.ones((PAGES_PER_REQ,), dtype=torch.int64),
        main_pool=torch.zeros((num_pages, *_MAIN_PAGE_SHAPE), dtype=torch.bfloat16),
        index_pool=index_pool,
        raw_ring=raw_ring,
        index_cos_sin=torch.zeros((num_tokens, ROTARY), dtype=torch.float32),
        pooled_cos_sin=torch.zeros((num_tokens, ROTARY), dtype=torch.float32),
        k_norm_weight=torch.zeros((DI,), dtype=torch.bfloat16),
        kv_scales=torch.ones((2,), dtype=torch.float32),
        raw_ring_indices=torch.tensor([0], dtype=torch.int64),
        **_QSA_KWARGS,
    )
    assert torch.equal(out, expected_out)
    assert torch.equal(index_pool, expected_pool)
    assert torch.equal(raw_ring, expected_ring)
    assert seen_dtypes == [torch.int32] * 5


def test_qsa_attention_op_traces_with_symbolic_fake_tensors() -> None:
    """Static jax_op registration traces cleanly under symbolic FakeTensorMode."""
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        num_tokens = shape_env.create_unbacked_symint()
        q = torch.empty((num_tokens, H, D), dtype=torch.bfloat16)
        dense_out = torch.empty((num_tokens, H, D), dtype=torch.bfloat16)
        num_pages = 1 + PAGES_PER_REQ
        index_pool = torch.empty(
            (num_pages, BLOCKS_PER_PAGE // 2, 2, DI), dtype=torch.bfloat16
        )
        raw_ring = torch.empty((1, RATIO, DI), dtype=torch.bfloat16)
        out = qsa_attention(
            q=q,
            index_q=torch.empty((num_tokens, IH, DI), dtype=torch.bfloat16),
            raw_keys=torch.empty((num_tokens, DI), dtype=torch.bfloat16),
            dense_out=dense_out,
            positions=torch.empty((num_tokens,), dtype=torch.int32),
            query_start_loc=torch.empty((2,), dtype=torch.int32),
            seq_lens=torch.empty((1,), dtype=torch.int32),
            block_tables=torch.empty((PAGES_PER_REQ,), dtype=torch.int32),
            main_pool=torch.empty((num_pages, *_MAIN_PAGE_SHAPE), dtype=torch.bfloat16),
            index_pool=index_pool,
            raw_ring=raw_ring,
            index_cos_sin=torch.empty((num_tokens, ROTARY), dtype=torch.float32),
            pooled_cos_sin=torch.empty((num_tokens, ROTARY), dtype=torch.float32),
            k_norm_weight=torch.empty((DI,), dtype=torch.bfloat16),
            kv_scales=torch.empty((2,), dtype=torch.float32),
            raw_ring_indices=torch.empty((1,), dtype=torch.int64),
            **_QSA_KWARGS,
        )
        assert out.shape == (num_tokens, H, D)
        assert out.dtype == torch.bfloat16
        # The donated caches are written back in place, keeping their layout.
        assert index_pool.shape == (num_pages, BLOCKS_PER_PAGE // 2, 2, DI)
        assert raw_ring.shape == (1, RATIO, DI)


def _sparse_attention_layer(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    *,
    in_graph: bool,
    head_dim: int = 16,
    indexer_head_dim: int = 16,
) -> Qwen4ExpAttention:
    """A one-layer Qwen4ExpAttention on CPU whose context is long enough for QSA."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    # Resolve dist_ctx after monkeypatching current_platform so distributed
    # initialization sees the CPU platform rather than TPU.
    request.getfixturevalue("dist_ctx")
    monkeypatch.setattr(rope_lib, "_ROPE_DICT", {})
    text_cfg = Qwen4ExpTextConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=head_dim,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=indexer_head_dim,
        indexer_budget=8,
        indexer_compress_ratio=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
        },
        max_position_embeddings=64,
        dtype="float32",
    )
    vllm_cfg = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        cache_config=CacheConfig(block_size=16),
        additional_config={rope_in_graph_flag.KEY: in_graph},
    )
    vllm_cfg.model_config = SimpleNamespace(
        max_model_len=64,
        hf_config=text_cfg,
        hf_text_config=text_cfg,
        dtype=torch.float32,
        multimodal_config=None,
        is_mm_prefix_lm=False,
        rswa_window=None,
    )  # type: ignore[assignment]
    vllm_cfg.compilation_config.mode = CompilationMode.NONE

    with set_current_vllm_config(vllm_cfg):
        return Qwen4ExpAttention(
            text_cfg,
            model_config=vllm_cfg.model_config,
            cache_config=vllm_cfg.cache_config,
            quant_config=None,
            prefix="model.layers.0.self_attn",
        )


_LAYER_NUM_TOKENS = 8


def _run_qsa(
    layer: Qwen4ExpAttention,
    dense_out: torch.Tensor,
    main_pool: torch.Tensor,
    raw_ring_indices: torch.Tensor | None,
) -> torch.Tensor:
    """Calls the layer's QSA core on ``_LAYER_NUM_TOKENS`` tokens of one request."""
    qsa = layer.indexer
    assert qsa is not None
    num_tokens = _LAYER_NUM_TOKENS
    bound = main_pool.numel() > 0
    return qsa(
        q=torch.zeros(num_tokens, layer.num_heads, layer.head_dim),
        kv=(
            torch.zeros(num_tokens, layer.num_kv_heads, layer.head_dim),
            torch.zeros(num_tokens, layer.num_kv_heads, layer.head_dim),
        ),
        positions=torch.arange(num_tokens, dtype=torch.int64),
        hidden_states=torch.zeros(num_tokens, qsa.index_qk_proj.input_size),
        main_pool=main_pool,
        metadata=(
            SimpleNamespace(
                query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
                seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
                block_tables=torch.tensor([[1, 2]], dtype=torch.int32),
                qsa_raw_ring_indices=raw_ring_indices,
            )
            if bound
            else None
        ),
        kv_scales=torch.ones(2) if bound else None,
        cos_sin_cache=layer.rotary_emb.cos_sin_cache,
        dense_attn=lambda _q, _k, _v: dense_out,
    )


@pytest.mark.parametrize("in_graph", [False, True], ids=["tensor_table", "in_graph"])
def test_qwen4_exp_qsa_gathers_cos_sin_rows_in_both_rope_modes(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    cpu_model_tests: object,  # noqa: ARG001
    in_graph: bool,
) -> None:
    """Qwen4ExpQSA hands qsa_attention per-token rows in both RoPE modes."""
    layer = _sparse_attention_layer(monkeypatch, request, in_graph=in_graph)
    qsa = layer.indexer
    assert qsa is not None
    cos_sin_cache = layer.rotary_emb.cos_sin_cache
    if in_graph:
        assert isinstance(cos_sin_cache, rope_in_graph.InGraphCosSinCache)
    else:
        assert isinstance(cos_sin_cache, torch.Tensor)

    captured: dict[str, object] = {}

    def _fake_qsa_attention(**kwargs: object) -> torch.Tensor:
        dense_arg = kwargs["dense_out"]
        assert isinstance(dense_arg, torch.Tensor)
        captured.update(kwargs)
        return dense_arg.clone()

    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen4_exp.layers.attention.qsa.qsa_attention",
        _fake_qsa_attention,
    )

    num_tokens = _LAYER_NUM_TOKENS
    dense_out = torch.randn(
        num_tokens,
        layer.num_heads * layer.head_dim,
        generator=torch.Generator().manual_seed(0),
    )
    index_pool = torch.zeros(2, 2, 2, qsa.index_head_dim, dtype=torch.bfloat16)
    raw_ring = torch.zeros(1, qsa.compress_ratio, qsa.index_head_dim).bfloat16()
    raw_ring_indices = torch.zeros(1, dtype=torch.int32)
    qsa.bind_side_caches(index_pool=index_pool, raw_ring=raw_ring)
    out = _run_qsa(layer, dense_out, torch.zeros(2, 16, 2, 1, 16), raw_ring_indices)

    assert torch.equal(out, dense_out.view(-1, layer.num_heads, layer.head_dim))
    # The bound caches and the step's ring slots reach the op unchanged.
    assert captured["index_pool"] is index_pool
    assert captured["raw_ring"] is raw_ring
    assert captured["raw_ring_indices"] is raw_ring_indices
    rows_shape = (num_tokens, layer.rotary_emb.rotary_dim)
    positions = torch.arange(num_tokens, dtype=torch.int64)
    for name, row_positions in (
        ("index_cos_sin", positions),
        # A literal list also rules out unshifted positions.
        ("pooled_cos_sin", torch.tensor([0, 0, 0, 0, 1, 2, 3, 4])),
    ):
        rows = captured[name]
        assert isinstance(rows, torch.Tensor)
        assert rows.shape == rows_shape
        assert torch.equal(rows, cos_sin_cache[row_positions])


def test_qwen4_exp_qsa_keeps_its_indexer_cache_out_of_the_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    cpu_model_tests: object,  # noqa: ARG001
) -> None:
    """The indexer cache is plain tensors the runner binds, not a KV layer."""
    layer = _sparse_attention_layer(monkeypatch, request, in_graph=False)
    qsa = layer.indexer
    assert qsa is not None
    # The main attention is the layer's only vLLM KV cache layer.
    kv_layers = [n for n, m in layer.named_modules() if isinstance(m, Attention)]
    assert kv_layers == ["attn"]
    # The runner finds the layer through this structural protocol, and sizes
    # the index pool from the KV pool of the layer's main attention.
    assert isinstance(qsa, QsaSideCacheOwner)
    assert qsa.main_attn_layer_name == layer.attn.layer_name
    assert qsa.index_pool.numel() == 0
    assert qsa.raw_ring.numel() == 0

    index_pool = torch.zeros(2, 2, 2, qsa.index_head_dim, dtype=torch.bfloat16)
    raw_ring = torch.zeros(1, qsa.compress_ratio, qsa.index_head_dim).bfloat16()
    qsa.bind_side_caches(raw_ring=raw_ring)
    assert qsa.raw_ring is raw_ring
    assert qsa.index_pool.numel() == 0
    qsa.bind_side_caches(index_pool=index_pool)
    assert qsa.index_pool is index_pool
    assert qsa.raw_ring is raw_ring

    assert not any("index_pool" in k or "raw_ring" in k for k in layer.state_dict())
    assert all(b is not index_pool and b is not raw_ring for b in layer.buffers())
    with pytest.raises(ValueError, match="index_pool must be a non-empty bfloat16"):
        qsa.bind_side_caches(index_pool=index_pool.float())
    with pytest.raises(ValueError, match="index_pool must be a non-empty bfloat16"):
        qsa.bind_side_caches(
            index_pool=torch.zeros(2, 2, 3, qsa.index_head_dim, dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="index_pool must be a non-empty bfloat16"):
        qsa.bind_side_caches(
            index_pool=torch.zeros(2, 4, qsa.index_head_dim, dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="raw_ring must be bfloat16"):
        qsa.bind_side_caches(raw_ring=raw_ring[..., 1:])
    with pytest.raises(ValueError, match="raw_ring must be bfloat16"):
        qsa.bind_side_caches(
            raw_ring=torch.zeros(
                1, qsa.compress_ratio + 1, qsa.index_head_dim, dtype=torch.bfloat16
            )
        )
    with pytest.raises(ValueError, match="raw_ring must be bfloat16"):
        qsa.bind_side_caches(
            raw_ring=torch.zeros(
                qsa.compress_ratio, qsa.index_head_dim, dtype=torch.bfloat16
            )
        )
    # Binding both together is atomic: an invalid raw_ring must not bind index_pool.
    qsa.unbind_side_caches(index_pool=True, raw_ring=True)
    assert qsa.index_pool.numel() == 0
    assert qsa.raw_ring.numel() == 0
    with pytest.raises(ValueError, match="raw_ring must be bfloat16"):
        qsa.bind_side_caches(index_pool=index_pool, raw_ring=raw_ring[..., 1:])
    assert qsa.index_pool.numel() == 0
    assert qsa.raw_ring.numel() == 0


def test_dense_max_model_len_validation() -> None:
    def _cfg(ratio: int | None, budget: int | None) -> Qwen4ExpTextConfig:
        return cast(
            "Qwen4ExpTextConfig",
            SimpleNamespace(indexer_compress_ratio=ratio, indexer_budget=budget),
        )

    assert dense_max_model_len(_cfg(4, 0)) == 3
    assert dense_max_model_len(_cfg(4, 2048)) == 2051
    for ratio, budget, match in (
        (None, 2048, "requires indexer_compress_ratio"),
        (4, None, "requires indexer_compress_ratio"),
        (0, 2048, "indexer_compress_ratio > 0"),
        (-4, 2048, "indexer_compress_ratio > 0"),
        (4, -1, "indexer_budget >= 0"),
    ):
        with pytest.raises(ValueError, match=match):
            dense_max_model_len(_cfg(ratio, budget))


@pytest.mark.parametrize(
    ("compress_ratio", "num_spec", "expected"),
    [(4, 0, 4), (4, 1, 8), (4, 3, 8), (4, 4, 8), (4, 5, 12), (1, 0, 1), (1, 3, 4)],
)
def test_qsa_ring_size_is_smallest_multiple_covering_block_and_drafts(
    compress_ratio: int, num_spec: int, expected: int
) -> None:
    ring_size = qsa_ring_size(compress_ratio, num_spec)
    assert ring_size == expected
    assert ring_size % compress_ratio == 0
    assert ring_size - compress_ratio < compress_ratio + num_spec <= ring_size


def test_qwen4_exp_qsa_declares_side_cache_specs_including_wide_indexer_dim(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    cpu_model_tests: object,  # noqa: ARG001
) -> None:
    """Qwen4ExpQSA owns its pool/ring shapes, bytes per block, and wide DI > D."""
    layer = _sparse_attention_layer(
        monkeypatch, request, in_graph=False, head_dim=16, indexer_head_dim=32
    )
    qsa = layer.indexer
    assert qsa is not None
    assert isinstance(qsa, QsaSideCacheOwner)
    assert qsa.cache_hit_alignment_divisor == 4
    assert qsa.index_pool_spec((6, 16, 3, 2, 8)) == (
        (6, 2, 2, 32),
        torch.bfloat16,
    )
    assert qsa.index_bytes_per_block(32) == (32 // 4) * 32 * torch.bfloat16.itemsize
    assert qsa.raw_ring_spec(4, 3) == ((4, 8, 32), torch.bfloat16)
    for bad_shape in ((6, 20, 2), (6, 17, 2), (6, 4, 2), (0, 16, 2), (6, 0, 2), (6,)):
        with pytest.raises(ValueError, match="needs a KV pool"):
            qsa.index_pool_spec(bad_shape)
    for bad_block_size in (0, 4, 12, 15):
        with pytest.raises(ValueError, match="positive multiple of 8"):
            qsa.index_bytes_per_block(bad_block_size)
    with pytest.raises(ValueError, match="num_slots > 0"):
        qsa.raw_ring_spec(0, 0)


def test_qwen4_exp_qsa_needs_its_indexer_cache_only_with_a_bound_main_pool(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    cpu_model_tests: object,  # noqa: ARG001
) -> None:
    layer = _sparse_attention_layer(monkeypatch, request, in_graph=False)
    dense_out = torch.randn(_LAYER_NUM_TOKENS, layer.num_heads * layer.head_dim)
    # Memory profiling runs before any cache is allocated: dense output only.
    out = _run_qsa(layer, dense_out, torch.empty(0), None)
    assert torch.equal(out, dense_out.view(-1, layer.num_heads, layer.head_dim))
    main_pool = torch.zeros(2, 16, 2, 1, 16)
    with pytest.raises(AssertionError, match="bind_side_caches"):
        _run_qsa(layer, dense_out, main_pool, torch.zeros(1, dtype=torch.int32))
    # Bound caches still need the runner's per-request ring slots.
    qsa = layer.indexer
    assert qsa is not None
    qsa.bind_side_caches(
        index_pool=torch.zeros(2, 2, 2, qsa.index_head_dim, dtype=torch.bfloat16),
        raw_ring=torch.zeros(1, qsa.compress_ratio, qsa.index_head_dim).bfloat16(),
    )
    with pytest.raises(AssertionError):
        _run_qsa(layer, dense_out, main_pool, None)
