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
"""Tests for the Qwen4Exp PLE state kept in the unified KV pool."""

from __future__ import annotations

from dataclasses import dataclass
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
from vllm.model_executor import parameter as vllm_parameter
from vllm.model_executor.layers import linear as vllm_linear
from vllm.model_executor.layers import vocab_parallel_embedding as vpe
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.layers.core.attention_metadata import _staged_walk_products
from vllm_torchtpu.models.qwen4_exp.adapter.ple_state import (
    read_ple_state,
    write_ple_state,
)

# The pure-JAX kernel behind PLEStateCache; the adapter wrapper itself is
# covered end to end by test_qwen4_exp_tiny_e2e.py.
from vllm_torchtpu.models.qwen4_exp.kernels.ple_state import (
    pages_per_block,
    read_states,
    write_states,
)
from vllm_torchtpu.models.qwen4_exp.layers import ple as qwen4_ple
from vllm_torchtpu.models.qwen4_exp.layers.ple import (
    PLEInputs,
    PLEOutput,
    PLEStateCache,
    Qwen4ExpPLELayer,
)
from vllm_torchtpu.models.qwen4_exp.ops.ple import (
    ple_checkpoint_plan,
    ple_spec_read_blocks,
    ragged_tail,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.mamba.abstract import MambaBase

# Two 16-token pages per block of a [pages, 16, 1, 4, 128] fp8 pool: 16 KiB
# per block, enough for a 9 x 512 bf16 window and two token ids.
_POOL_SHAPE = (18, 16, 1, 4, 128)
_PAGES_PER_BLOCK = 3
_WINDOW = (9, 512)


def _random_pool(dtype: jnp.dtype) -> jnp.ndarray:
    """A pool of _POOL_SHAPE in ``dtype`` with random bytes."""
    itemsize = jnp.dtype(dtype).itemsize
    shape = (*_POOL_SHAPE[:-1], _POOL_SHAPE[-1] * itemsize)
    raw = np.random.default_rng(0).integers(0, 255, size=shape, dtype=np.uint8)
    return jnp.asarray(raw).view(dtype)


_POOL_DTYPES = pytest.mark.parametrize(
    "pool_dtype", [jnp.float8_e4m3fn, jnp.bfloat16], ids=["fp8_pool", "bf16_pool"]
)


def _write_three_states(
    pool: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Writes 3 states to blocks [3, 5, 0]; row 2 owns no block (null block 0)."""
    rng = np.random.default_rng(1)
    window = jnp.asarray(rng.standard_normal((3, *_WINDOW)), jnp.bfloat16)
    context = jnp.asarray([[7, 8], [9, 10], [11, 12]], jnp.int32)
    blocks = jnp.asarray([3, 5, 0], jnp.int32)
    new_pool = write_states(
        pool=pool,
        block_ids=blocks,
        window=window,
        context=context,
        pages_per_block=_PAGES_PER_BLOCK,
    )
    return new_pool, blocks, window, context


def _read(pool: jax.Array, blocks: jax.Array) -> tuple[jax.Array, jax.Array]:
    return read_states(
        pool=pool,
        block_ids=blocks,
        pages_per_block=_PAGES_PER_BLOCK,
        window_shape=_WINDOW,
        window_dtype=jnp.bfloat16,
        context_len=2,
    )


@_POOL_DTYPES
def test_round_trip_is_bit_exact(pool_dtype: jnp.dtype) -> None:
    new_pool, blocks, window, context = _write_three_states(_random_pool(pool_dtype))
    got_window, got_context = _read(new_pool, blocks[:2])
    np.testing.assert_array_equal(
        np.asarray(got_window, np.float32), np.asarray(window[:2], np.float32)
    )
    np.testing.assert_array_equal(np.asarray(got_context), np.asarray(context[:2]))


@_POOL_DTYPES
def test_write_touches_only_the_given_blocks(pool_dtype: jnp.dtype) -> None:
    pool = _random_pool(pool_dtype)
    new_pool, *_ = _write_three_states(pool)
    assert new_pool.shape == pool.shape
    assert new_pool.dtype == pool.dtype
    num_blocks = _POOL_SHAPE[0] // _PAGES_PER_BLOCK
    before = np.asarray(pool.view(jnp.uint8)).reshape(num_blocks, -1)
    after = np.asarray(new_pool.view(jnp.uint8)).reshape(num_blocks, -1)
    for block in (1, 2, 4):
        np.testing.assert_array_equal(after[block], before[block])


def test_mismatched_state_shapes_are_rejected() -> None:
    pool = _random_pool(jnp.bfloat16)
    blocks = jnp.asarray([3, 5], jnp.int32)
    window = jnp.zeros((2, *_WINDOW), jnp.bfloat16)
    with pytest.raises(ValueError, match="ngram_context"):
        write_states(
            pool=pool,
            block_ids=blocks,
            window=window,
            context=jnp.zeros((2, 2), jnp.float32),
            pages_per_block=_PAGES_PER_BLOCK,
        )
    with pytest.raises(ValueError, match="conv_window"):
        write_states(
            pool=pool,
            block_ids=blocks,
            window=window[:1],
            context=jnp.zeros((2, 2), jnp.int32),
            pages_per_block=_PAGES_PER_BLOCK,
        )


def test_state_larger_than_a_block_is_rejected() -> None:
    with pytest.raises(ValueError, match="state block has"):
        read_states(
            pool=_random_pool(jnp.float8_e4m3fn),
            block_ids=jnp.asarray([1], jnp.int32),
            pages_per_block=1,
            window_shape=_WINDOW,
            window_dtype=jnp.bfloat16,
            context_len=2,
        )


def test_pages_per_block_requires_whole_pages_of_a_5d_pool() -> None:
    assert pages_per_block(pool_shape=_POOL_SHAPE, block_size=48, is_lbhnc=False) == 3
    assert (
        pages_per_block(pool_shape=(18, 4, 32, 4, 16), block_size=48, is_lbhnc=True)
        == 3
    )
    with pytest.raises(ValueError, match="multiple"):
        pages_per_block(pool_shape=_POOL_SHAPE, block_size=24)
    with pytest.raises(NotImplementedError, match="5-D"):
        pages_per_block(pool_shape=(6, 2, 16, 1, 4, 128), block_size=32)


def _tail(
    rows: torch.Tensor,
    history: torch.Tensor,
    chunks: list[tuple[int, int]],
    ends: list[int],
) -> torch.Tensor:
    """Reference: per request, the last len(history[r]) rows of history[r]
    followed by the first ends[r] rows of its chunk."""
    out = []
    for r, (start, _) in enumerate(chunks):
        seq = torch.cat([history[r], rows[start : start + ends[r]]])
        out.append(seq[-history.shape[1] :])
    return torch.stack(out)


@pytest.mark.parametrize("ends_kind", ["query_lens", "checkpoint_offsets"])
def test_ragged_tail_is_last_history_rows_then_chunk_prefix(ends_kind: str) -> None:
    torch.manual_seed(0)
    # Chunks of 5, 0, 1 and 7 tokens, then padding up to 16 tokens.
    chunks = [(0, 5), (5, 5), (5, 6), (6, 13)]
    query_start_loc = torch.tensor([0, 5, 5, 6, 13])
    rows = torch.randn(16, 3)
    history = torch.randn(4, 4, 3)
    query_lens = torch.tensor([5, 0, 1, 7])
    ends = query_lens if ends_kind == "query_lens" else torch.tensor([2, 0, 0, 6])
    torch.testing.assert_close(
        ragged_tail(rows, history, query_start_loc, ends),
        _tail(rows, history, chunks, ends.tolist()),
        rtol=0,
        atol=0,
    )


def test_ple_state_ops_trace_with_symbolic_fake_tensors() -> None:
    """Static jax_op registrations trace cleanly under symbolic FakeTensorMode."""
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        num_reqs = shape_env.create_unbacked_symint()
        pool = torch.empty(_POOL_SHAPE, dtype=torch.bfloat16)
        block_ids = torch.empty((num_reqs,), dtype=torch.int32)
        window, context = read_ple_state(
            pool=pool,
            block_ids=block_ids,
            block_size=48,
            is_lbhnc=False,
            window_shape=_WINDOW,
            window_dtype=torch.bfloat16,
            context_len=2,
        )
        assert window.shape == (num_reqs, *_WINDOW)
        assert window.dtype == torch.bfloat16
        assert context.shape == (num_reqs, 2)
        assert context.dtype == torch.int32
        write_ple_state(
            pool=pool,
            block_ids=block_ids,
            conv_window=window,
            ngram_context=context,
            block_size=48,
            is_lbhnc=False,
        )


# PLEStateCache: the block a step reads and the blocks it writes.

_PLE_PREFIX = "model.layers.1.ple"
_NUM_BLOCKS = 32
_SEQ_LEN = 40
_WRONG_TOKEN = 250
_WRONG_HIDDEN = -7.0
_STALE_SEQ_LEN = 9


@dataclass
class _Request:
    """One request's true sequence and the blocks the runner gave it.

    ``blocks[t]`` is checkpoint slot ``t``; slot 0 is also the request's
    state block. The pool hands blocks out in no particular order.
    """

    blocks: tuple[int, ...]
    ids: torch.Tensor
    hidden: torch.Tensor
    expected: torch.Tensor
    done: int = 0

    def chunk(self, length: int) -> tuple[_Request, torch.Tensor, torch.Tensor]:
        """The next ``length`` true tokens."""
        end = self.done + length
        return self, self.ids[self.done : end], self.hidden[self.done : end]


class _StateCacheHarness:
    """A real Qwen4ExpPLELayer and PLEStateCache over a dict of state blocks.

    ``step`` builds the attention metadata the runner would build for the
    batch, runs read, the layer and write, and records the blocks written.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, num_spec: int) -> None:
        monkeypatch.setattr(qwen4_ple, "tensor_model_parallel_all_reduce", lambda x: x)
        for module in (vllm_linear, vllm_parameter, vpe):
            monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
            monkeypatch.setattr(
                module, "get_tensor_model_parallel_world_size", lambda: 1
            )
        self.num_spec = num_spec
        config = Qwen4ExpTextConfig(
            vocab_size=256,
            hidden_size=16,
            hc_count=2,
            ple_layer_ids=[2],
            ple_embed_dim=16,
            ngram_size=3,
            heads_per_ngram=2,
            ngram_vocab_size_base=97,
            make_ngram_vocab_size_divisible_by=8,
            split_ngram_parts=2,
            ple_conv_kernel_size=4,
            eos_token_id=2,
        )
        self.layer = Qwen4ExpPLELayer(config, 0, None, prefix=_PLE_PREFIX)
        self.layer.to(torch.bfloat16).eval()
        # The layer allocates its parameters uninitialized. An explicit
        # generator avoids opening a TPU device via torch.manual_seed.
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for param in self.layer.parameters():
                param.normal_(0.0, 0.5, generator=generator)
        channels = config.hidden_size * config.hc_count
        self.window_shape = (self.layer.conv_state_len, channels)
        self.context_len = config.ngram_size - 1
        self.eos_token_id = config.eos_token_id
        self.cache = PLEStateCache(
            prefix=_PLE_PREFIX,
            vllm_config=cast(
                "VllmConfig",
                SimpleNamespace(
                    cache_config=SimpleNamespace(
                        block_size=32,
                        get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
                    ),
                    compilation_config=SimpleNamespace(static_forward_context={}),
                ),
            ),
            state_spec_layer=cast("MambaBase", SimpleNamespace()),
            window_shape=self.window_shape,
            window_dtype=torch.bfloat16,
            context_len=self.context_len,
            eos_token_id=self.eos_token_id,
        )
        # read() and write() only check that a pool is bound. The state lives
        # in self.blocks, behind the stand-ins for the pool ops below.
        self.cache.kv_cache = (torch.ones(1),)
        self.blocks: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # Blocks the current step wrote, without null block 0.
        self.written: set[int] = set()
        monkeypatch.setattr(qwen4_ple, "read_ple_state", self._read_blocks)
        monkeypatch.setattr(qwen4_ple, "write_ple_state", self._write_blocks)
        self._metadata: dict[str, SimpleNamespace] = {}
        monkeypatch.setattr(
            qwen4_ple,
            "get_forward_context",
            lambda: SimpleNamespace(attn_metadata=self._metadata),
        )
        # Slot each state block's request resumes from: accepted tokens - 1.
        self.accepted_slot = torch.zeros(_NUM_BLOCKS, dtype=torch.int32)

    @staticmethod
    def _block_list(block_ids: torch.Tensor) -> list[int]:
        blocks = block_ids.tolist()
        assert all(0 <= block < _NUM_BLOCKS for block in blocks), blocks
        return blocks

    def _read_blocks(
        self,
        pool: torch.Tensor,
        block_ids: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stand-in for read_ple_state where unwritten blocks hold NaN."""
        del pool, kwargs
        unwritten = (
            torch.full(self.window_shape, torch.nan, dtype=torch.bfloat16),
            torch.full((self.context_len,), _WRONG_TOKEN, dtype=torch.int32),
        )
        windows, contexts = zip(
            *(
                self.blocks.get(block, unwritten)
                for block in self._block_list(block_ids)
            ),
            strict=True,
        )
        return torch.stack(windows), torch.stack(contexts)

    def _write_blocks(
        self,
        pool: torch.Tensor,
        block_ids: torch.Tensor,
        conv_window: torch.Tensor,
        ngram_context: torch.Tensor,
        **kwargs: object,
    ) -> None:
        """Stand-in for write_ple_state, a scatter with no defined order."""
        del pool, kwargs
        blocks = self._block_list(block_ids)
        assert conv_window.shape == (len(blocks), *self.window_shape)
        assert ngram_context.shape == (len(blocks), self.context_len)
        assert ngram_context.dtype == torch.int32
        real = [block for block in blocks if block]
        assert len(real) == len(set(real)), f"a block is written twice: {real}"
        self.blocks.update(
            zip(blocks, zip(conv_window, ngram_context, strict=True), strict=True)
        )
        self.written.update(real)

    def new_request(self, blocks: tuple[int, ...], seed: int) -> _Request:
        generator = torch.Generator().manual_seed(seed)
        ids = torch.randint(3, 250, (_SEQ_LEN,), generator=generator, dtype=torch.int32)
        hidden = torch.randn(_SEQ_LEN, self.window_shape[1], generator=generator).to(
            torch.bfloat16
        )
        with torch.no_grad():
            expected = self.layer(
                hidden,
                PLEInputs(
                    ids,
                    torch.tensor([0, _SEQ_LEN], dtype=torch.int32),
                    torch.full((1, self.context_len), self.eos_token_id),
                ),
                torch.zeros(1, *self.window_shape, dtype=torch.bfloat16),
            ).output
        return _Request(blocks, ids, hidden, expected)

    def step(
        self,
        chunks: list[tuple[_Request | None, torch.Tensor, torch.Tensor]],
        *,
        num_windowed: int,
        prefill_checkpoints: dict[int, tuple[int, int]] | None = None,
    ) -> list[torch.Tensor]:
        """Runs one batch and returns each chunk's PLE output."""
        slots = self.num_spec + 1
        null_blocks = (0,) * slots
        blocks = [
            request.blocks[:slots] if request else null_blocks
            for request, _, _ in chunks
        ]
        lengths = [len(ids) for _, ids, _ in chunks]
        bounds = np.cumsum([0, *lengths]).tolist()
        speculative = self.num_spec > 0
        offsets = indices = None
        if prefill_checkpoints is not None:
            offsets, indices = (
                torch.tensor(
                    [
                        prefill_checkpoints.get(row, (0, -1))[field]
                        for row in range(len(chunks))
                    ],
                    dtype=torch.int32,
                )
                for field in (0, 1)
            )
        self._metadata[_PLE_PREFIX] = SimpleNamespace(
            query_start_loc=torch.tensor(bounds, dtype=torch.int32),
            # The runner leaves a padded row's length from an earlier step.
            seq_lens=torch.tensor(
                [
                    request.done + length if request else _STALE_SEQ_LEN
                    for (request, _, _), length in zip(chunks, lengths, strict=True)
                ],
                dtype=torch.int32,
            ),
            mamba_state_indices=torch.tensor(
                [row[0] for row in blocks], dtype=torch.int32
            ),
            mamba_slot_read_offsets=self.accepted_slot if speculative else None,
            mamba_ckpt_indices=torch.tensor(blocks, dtype=torch.int32)
            if speculative
            else None,
            mamba_request_distribution=torch.tensor(
                [num_windowed, num_windowed, len(chunks)], dtype=torch.int32
            )
            if speculative
            else None,
            mamba_prefill_ckpt_offsets=offsets,
            mamba_prefill_ckpt_indices=indices,
        )
        ids = torch.cat([ids for _, ids, _ in chunks])
        hidden = torch.cat([hidden for _, _, hidden in chunks])
        _, _, output = self.run_with_metadata(
            self._metadata[_PLE_PREFIX], hidden, ids, write=True
        )
        return [
            output.output[bounds[row] : bounds[row + 1]] for row in range(len(chunks))
        ]

    def run_with_metadata(
        self,
        metadata: SimpleNamespace,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        *,
        write: bool = True,
    ) -> tuple[PLEInputs, torch.Tensor, PLEOutput]:
        """Runs read -> layer -> optional write under explicit metadata."""
        self._metadata[_PLE_PREFIX] = metadata
        self.written = set()
        with torch.no_grad():
            inputs, windows = self.cache.read(hidden, ids)
            output = self.layer(hidden, inputs, windows)
            if write:
                self.cache.write(inputs, windows, output)
        return inputs, windows, output

    def verify_window(
        self, request: _Request, accepted: int
    ) -> tuple[_Request, torch.Tensor, torch.Tensor]:
        """A full verify window whose first ``accepted`` drafts are right."""
        _, ids, hidden = request.chunk(self.num_spec + 1)
        ids, hidden = ids.clone(), hidden.clone()
        ids[accepted + 1 :] = _WRONG_TOKEN
        hidden[accepted + 1 :] = _WRONG_HIDDEN
        return request, ids, hidden

    def commit(
        self, request: _Request, output: torch.Tensor, kept: int, *, slot: int
    ) -> None:
        """Checks the ``kept`` leading outputs and advances the request."""
        torch.testing.assert_close(
            output[:kept],
            request.expected[request.done : request.done + kept],
            rtol=0,
            atol=0,
        )
        request.done += kept
        self.accepted_slot[request.blocks[0]] = slot


@pytest.mark.parametrize("num_spec", [0, 1, 3])
def test_state_cache_follows_the_gdn_checkpoint_rules(
    monkeypatch: pytest.MonkeyPatch, num_spec: int
) -> None:
    """PLE matches whole-sequence outputs and writes exact GDN checkpoint sets."""
    harness = _StateCacheHarness(monkeypatch, num_spec)
    slots = num_spec + 1
    a, b, c = (
        harness.new_request(blocks, seed)
        for seed, blocks in enumerate([(1, 9, 4, 17), (8, 3, 21, 12), (14, 30, 6, 23)])
    )

    def window_blocks(request: _Request, length: int) -> set[int]:
        return set(request.blocks[:length])

    # Prefill; A also checkpoints after 6 tokens for the prefix cache.
    outputs = harness.step(
        [a.chunk(10), b.chunk(8)], num_windowed=0, prefill_checkpoints={0: (6, 20)}
    )
    assert harness.written == {a.blocks[0], b.blocks[0], 20}
    harness.commit(a, outputs[0], 10, slot=0)
    harness.commit(b, outputs[1], 8, slot=0)

    # Verify windows covering every acceptance count 0..K.
    counts = [min(count, num_spec) for count in (0, 1, 2, 3, 0, 1)]
    for accepted_a, accepted_b in zip(counts, counts[2:] + counts[:2], strict=True):
        outputs = harness.step(
            [
                harness.verify_window(a, accepted_a),
                harness.verify_window(b, accepted_b),
            ],
            num_windowed=2,
        )
        assert harness.written == window_blocks(a, slots) | window_blocks(b, slots)
        harness.commit(a, outputs[0], accepted_a + 1, slot=accepted_a)
        harness.commit(b, outputs[1], accepted_b + 1, slot=accepted_b)

    # A window shorter than 1 + K fills only its own slots.
    short = min(2, slots)
    outputs = harness.step([a.chunk(short)], num_windowed=1)
    assert harness.written == window_blocks(a, short)
    harness.commit(a, outputs[0], short, slot=short - 1)

    # Mixed batch: decode, verify window, prefill with checkpoint, padded row.
    accepted_b = min(1, num_spec)
    empty = torch.empty(0, dtype=torch.int32), a.hidden[:0]
    outputs = harness.step(
        [a.chunk(1), harness.verify_window(b, accepted_b), c.chunk(6), (None, *empty)],
        num_windowed=2,
        prefill_checkpoints={2: (4, 26)},
    )
    assert harness.written == {a.blocks[0]} | window_blocks(b, slots) | {
        c.blocks[0],
        26,
    }
    harness.commit(a, outputs[0], 1, slot=0)
    harness.commit(b, outputs[1], accepted_b + 1, slot=accepted_b)
    harness.commit(c, outputs[2], 6, slot=0)

    outputs = harness.step([a.chunk(1), b.chunk(1), c.chunk(1)], num_windowed=3)
    assert harness.written == {a.blocks[0], b.blocks[0], c.blocks[0]}
    for request, output in zip((a, b, c), outputs, strict=True):
        harness.commit(request, output, 1, slot=0)

    # Prefix-cache hits resume from the prefill checkpoint blocks.
    for source, offset, blocks, end in (
        (a, 6, (20, 27, 28, 29), 10),
        (c, 4, (26, 5, 7, 10), 6),
    ):
        resumed = _Request(blocks, source.ids, source.hidden, source.expected, offset)
        outputs = harness.step([resumed.chunk(end - offset)], num_windowed=0)
        harness.commit(resumed, outputs[0], end - offset, slot=0)


@pytest.mark.parametrize("num_spec", [0, 3])
def test_padded_row_with_stale_seq_len_does_not_read_null_block(
    monkeypatch: pytest.MonkeyPatch, num_spec: int
) -> None:
    """A padded row with stale seq_lens > 0 resets to zeros and EOS, not block 0."""
    harness = _StateCacheHarness(monkeypatch, num_spec)
    req = harness.new_request((5, 9, 11, 13), seed=4)
    _, ids_req, hidden_req = req.chunk(3)
    # Add two batch-padding tokens routed to the trailing padded request row.
    ids = torch.cat([ids_req, torch.zeros(2, dtype=torch.int32)])
    hidden = torch.cat(
        [hidden_req, torch.zeros(2, harness.window_shape[1], dtype=torch.bfloat16)]
    )
    speculative = num_spec > 0
    slots = num_spec + 1
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3, 3], dtype=torch.int32),
        seq_lens=torch.tensor([3, _STALE_SEQ_LEN], dtype=torch.int32),
        mamba_state_indices=torch.tensor([5, 0], dtype=torch.int32),
        mamba_slot_read_offsets=harness.accepted_slot if speculative else None,
        mamba_ckpt_indices=torch.tensor(
            [list(req.blocks[:slots]), [0] * slots], dtype=torch.int32
        )
        if speculative
        else None,
        mamba_request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32)
        if speculative
        else None,
        mamba_prefill_ckpt_offsets=None,
        mamba_prefill_ckpt_indices=None,
    )
    inputs, windows, output = harness.run_with_metadata(
        metadata, hidden, ids, write=False
    )
    assert torch.equal(windows[1], torch.zeros_like(windows[1]))
    assert torch.equal(
        inputs.ngram_context[1],
        torch.full((harness.context_len,), harness.eos_token_id, dtype=torch.int32),
    )
    assert torch.isfinite(output.output).all()
    torch.testing.assert_close(output.output[:3], req.expected[:3], rtol=0, atol=0)


def test_ple_spec_ops_clamp_offsets_and_mask_empty_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec ops clamp out-of-range read slots and mask zero-len/invalid ckpts."""
    state_blocks = torch.tensor([1, 2], dtype=torch.int32)
    ckpts = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32)
    offsets = torch.tensor([0, -1, 9], dtype=torch.int32)
    assert ple_spec_read_blocks(state_blocks, ckpts, offsets).tolist() == [10, 22]

    blocks, _ = ple_checkpoint_plan(
        ckpts,
        query_lens=torch.tensor([3, 0], dtype=torch.int32),
        num_windowed=torch.tensor(0, dtype=torch.int32),
    )
    # Trailing zero-token row writes null block 0 even with stale block IDs.
    assert blocks[:, 1].tolist() == [0, 0, 0]

    # Out-of-range prefill checkpoint offsets (>= query_len) are ignored.
    harness = _StateCacheHarness(monkeypatch, num_spec=0)
    req = harness.new_request((5,), seed=7)
    harness.step([req.chunk(4)], num_windowed=0, prefill_checkpoints={0: (4, 19)})
    assert 19 not in harness.written
    # So is an unset offset (0), even with a real block ID.
    harness.step([req.chunk(4)], num_windowed=0, prefill_checkpoints={0: (0, 19)})
    assert harness.written == {5}
    # So is a relocated block (-1), even with an in-range offset.
    harness.step([req.chunk(4)], num_windowed=0, prefill_checkpoints={0: (2, -1)})
    assert harness.written == {5}


def test_state_cache_reads_and_writes_staged_walk_products(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metadata built by _staged_walk_products drives PLEStateCache at K=3."""
    harness = _StateCacheHarness(monkeypatch, num_spec=3)
    req_a = harness.new_request((3, 7, 11, 15), seed=10)
    req_b = harness.new_request((4, 8, 12, 16), seed=11)
    staged_dev = torch.tensor(
        [
            [3, 7, 11, 15, 0, 0],
            [4, 8, 12, 16, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
    ).reshape(-1)
    table_geom = ((0, 3, 6),)
    mamba_geom = ((0, 6, 32, None),)

    def _run_walk_step(
        walk_seq_lens: list[int],
        query_start_loc: list[int],
        seq_lens: list[int],
        dist: list[int],
        hidden: torch.Tensor,
        ids: torch.Tensor,
    ) -> PLEOutput:
        _, state, ckpt = _staged_walk_products(
            staged_dev,
            torch.tensor(walk_seq_lens, dtype=torch.int32),
            table_geom,
            mamba_geom,
            ckpt_window=4,
        )
        metadata = SimpleNamespace(
            query_start_loc=torch.tensor(query_start_loc, dtype=torch.int32),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            mamba_state_indices=state,
            mamba_slot_read_offsets=harness.accepted_slot,
            mamba_ckpt_indices=ckpt,
            mamba_request_distribution=torch.tensor(dist, dtype=torch.int32),
            mamba_prefill_ckpt_offsets=None,
            mamba_prefill_ckpt_indices=None,
        )
        _, _, out = harness.run_with_metadata(metadata, hidden, ids)
        return out

    # Step 1: prefill req_a (10 tokens) and req_b (8 tokens) + padded row.
    _, ids_a1, hid_a1 = req_a.chunk(10)
    _, ids_b1, hid_b1 = req_b.chunk(8)
    out_1 = _run_walk_step(
        [10, 8, 0],
        [0, 10, 18, 18],
        [10, 8, _STALE_SEQ_LEN],
        [0, 0, 2],
        torch.cat([hid_a1, hid_b1]),
        torch.cat([ids_a1, ids_b1]),
    )
    assert harness.written == {3, 4}
    harness.commit(req_a, out_1.output[:10], 10, slot=0)
    harness.commit(req_b, out_1.output[10:18], 8, slot=0)

    # Step 2: verify window of 4 tokens on req_a (accept 2 -> slot 2 = block 11).
    _, ids_a2, hid_a2 = harness.verify_window(req_a, accepted=2)
    out_2 = _run_walk_step(
        [14, 0, 0],
        [0, 4, 4, 4],
        [14, _STALE_SEQ_LEN, _STALE_SEQ_LEN],
        [1, 1, 1],
        hid_a2,
        ids_a2,
    )
    assert harness.written == {3, 7, 11, 15}
    harness.commit(req_a, out_2.output[:4], 3, slot=2)

    # Step 3: next decode resumes from slot 2 (block 11) and matches reference.
    _, ids_a3, hid_a3 = req_a.chunk(1)
    out_3 = _run_walk_step(
        [14, 0, 0],
        [0, 1, 1, 1],
        [14, _STALE_SEQ_LEN, _STALE_SEQ_LEN],
        [1, 1, 1],
        hid_a3,
        ids_a3,
    )
    assert harness.written == {3}
    harness.commit(req_a, out_3.output[:1], 1, slot=0)
