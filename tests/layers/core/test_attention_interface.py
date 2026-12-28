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
"""Tests for the parts of `attention_interface.py` that can run without a
real TPU kernel.

Most of `attention_interface.py` is glue around Pallas kernels: it reshapes
inputs, picks kernel parameters, checks arguments, and then hands off to a
kernel. The kernels themselves are tested in their own files under
`tests/kernels/`. This file covers the glue:

* writing new tokens into the KV cache (`update_cache`), which is ordinary
  array reshaping and scattering with no kernel involved;
* the SMEM-overflow guard around paged attention, which decides whether to
  call the kernel once or split the batch into smaller pieces;
* the request rows the RPA entries hand their kernel; and
* the up-front argument checks that raise a clear error before any kernel
  is ever called.

Because none of these tests dispatch a kernel, they run the same way on any
TPU generation and on CPU.
"""

import contextlib
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import parameterized

from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla_kernel
from vllm_torchtpu.layers.core import attention_interface
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

# Sparse-MLA head dimensions. These are the only sizes the fp8 gather kernel
# accepts (see the assert in `sparse_mla_attention`), so the layout test below
# has to use them to get past the size check and reach the layout check.
LKV_DIM = 512
ROPE_DIM = 64
KV_PACKING = sparse_mla_kernel.get_dtype_packing(jnp.float8_e4m3fn)
# Two cache specs in the TensorCore layout and one in the SparseCore layout,
# so a test can hand `sparse_mla_attention` a mismatched pair.
NOPE_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.NOPE, KVCacheLayout.TENSORCORE, 16, 32, LKV_DIM, KV_PACKING
)
ROPE_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.ROPE, KVCacheLayout.TENSORCORE, 16, 32, ROPE_DIM, KV_PACKING
)
ROPE_SC_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.ROPE, KVCacheLayout.SPARSECORE, 16, 32, ROPE_DIM, KV_PACKING
)


class UpdateCacheTest(parameterized.TestCase):
    """`update_cache` writes freshly computed keys or values into the paged
    KV cache.

    The cache is laid out as `(kv_heads, num_blocks, block_size, head_dim)`.
    The function has two very different code paths depending on whether it
    is handling a prefill (many tokens per sequence, written a whole block
    at a time) or a decode step (one token per sequence, written one slot at
    a time). Each test below builds a small cache, calls the function, and
    compares the result to the same update written out by hand.
    """

    def test_decode_writes_one_token_per_sequence(self):
        """Decode: each sequence contributes one new token, and it lands at
        the flat slot index given for that sequence. Every other slot in the
        cache must be left untouched."""
        K, L, S, H = 2, 3, 4, 5
        cache = jnp.zeros((K, L, S, H))
        operand = jnp.arange(2 * K * H, dtype=jnp.float32).reshape(2, K, 1, H)
        indices = jnp.array([1, 5], dtype=jnp.int32)

        updated = attention_interface.update_cache(False, cache, indices, operand)

        flat = updated.reshape(K, L * S, H)
        for b in range(2):
            for k in range(K):
                np.testing.assert_array_equal(flat[k, indices[b]], operand[b, k, 0])
        # Everything else stays zero.
        mask = jnp.ones((L * S,), dtype=bool).at[indices].set(False)
        for k in range(K):
            np.testing.assert_array_equal(flat[k, mask], 0)

    def test_prefill_writes_whole_blocks(self):
        """Prefill: the new tokens for a sequence are split into block-sized
        chunks and each chunk is written to the block it was assigned. With
        T=4 tokens and a block size of 2 that is two blocks."""
        B, K, T, H = 1, 2, 4, 3
        S = 2
        L = 4
        cache = jnp.zeros((K, L, S, H))
        operand = jnp.arange(B * K * T * H, dtype=jnp.float32).reshape(B, K, T, H)
        indices = jnp.array([0, 1], dtype=jnp.int32)

        updated = attention_interface.update_cache(True, cache, indices, operand)

        expected = cache.at[:, indices, :, :].set(
            jnp.swapaxes(operand, 0, 1).reshape(K, B * T // S, S, H)
        )
        np.testing.assert_array_equal(updated, expected)

    def test_prefill_sliding_window_keeps_only_the_tail(self):
        """Prefill with a sliding window: when a prompt is longer than the
        window, only the most recent `sliding_window` tokens are kept. The
        earlier tokens must not be written to the cache at all."""
        B, K, T, H = 1, 2, 6, 3
        sliding_window = 4
        S = 2
        L = 4
        cache = jnp.zeros((K, L, S, H))
        operand = jnp.arange(B * K * T * H, dtype=jnp.float32).reshape(B, K, T, H)
        indices = jnp.array([0, 1], dtype=jnp.int32)

        updated = attention_interface.update_cache(
            True,
            cache,
            indices,
            operand,
            prefill_seq_len=jnp.array(T),
            sliding_window=sliding_window,
        )

        # start = max(0, T - sliding_window) = 2: only the last 4 tokens land
        # in the cache, not the first two.
        tail = operand[:, :, T - sliding_window :, :]
        expected = cache.at[:, indices, :, :].set(
            jnp.swapaxes(tail, 0, 1).reshape(K, sliding_window // S, S, H)
        )
        np.testing.assert_array_equal(updated, expected)


class PagedAttentionGuardedSmemTest(parameterized.TestCase):
    """`paged_attention_with_guarded_smem` protects the paged attention
    kernel from running out of SMEM.

    The kernel keeps every sequence's page table in SMEM, which is small
    and fixed in size. When the total number of page indices is under
    `MAX_ALLOWED_PAGE_INDICES_N`, the function just calls the kernel once.
    When it is over, the function splits the batch into equal-sized smaller
    batches, runs the kernel on each one, and stitches the outputs back
    together.

    The real kernel is replaced with a stub that records how it was called
    and returns `q + 1`. The splitting logic does not depend on what the
    kernel computes, so the stub is enough to check it.
    """

    def test_small_batch_calls_kernel_directly(self):
        """A batch under the limit is passed straight to the kernel in a
        single call, with the page table unchanged."""
        calls = []

        def fake_kernel(q, k_pages, v_pages, lengths, page_indices):
            calls.append(page_indices.shape)
            return q + 1.0

        q = jnp.zeros((4, 2, 8))
        lengths = jnp.zeros((4,), jnp.int32)
        page_indices = jnp.zeros((4, 2), jnp.int32)

        out = attention_interface.paged_attention_with_guarded_smem(
            fake_kernel, q, q, q, lengths, page_indices
        )

        self.assertEqual(calls, [(4, 2)])
        np.testing.assert_array_equal(out, jnp.ones_like(q))

    def test_oversized_batch_splits_into_minibatches(self):
        """A batch over the limit is split up: the kernel is called more
        than once, each time on a slice of the page table, and the combined
        output has the same shape as the input.

        This runs with `jax.disable_jit()`. The split is plain Python (a
        `for` loop and some reshapes), which is all this test is checking.
        Compiling the split for a real TPU at the size needed to trigger it
        is a separate concern for the kernel owners, and on some hosts it
        currently crashes the XLA compiler.
        """
        calls = []

        def fake_kernel(q, k_pages, v_pages, lengths, page_indices):
            calls.append(page_indices.shape)
            return q + 1.0

        max_n = attention_interface.MAX_ALLOWED_PAGE_INDICES_N
        batch_size = 4
        blocks_per_seq = max_n // batch_size + 1  # size > max_n
        self.assertGreater(batch_size * blocks_per_seq, max_n)

        q = jnp.zeros((batch_size, 1, 1))
        lengths = jnp.zeros((batch_size,), jnp.int32)
        page_indices = jnp.zeros((batch_size, blocks_per_seq), jnp.int32)

        with jax.disable_jit():
            out = attention_interface.paged_attention_with_guarded_smem(
                fake_kernel, q, q, q, lengths, page_indices
            )

        self.assertGreater(len(calls), 1)
        self.assertEqual(out.shape, q.shape)
        np.testing.assert_array_equal(out, jnp.ones_like(q))


class ShardedRaggedPagedAttentionValidationTest(parameterized.TestCase):
    """Argument checks in `sharded_ragged_paged_attention` that fail fast,
    before the function builds the sharded kernel call."""

    def test_attention_sink_requires_hd64(self):
        """Attention sinks are only implemented in the head_dim=64 kernel
        variant. Passing one with any other head size must raise a clear
        `NotImplementedError` rather than a confusing kernel failure. The
        check happens before `mesh` or `kv_cache` are read, so both can be
        placeholders here."""
        head_dim = 32  # != 64, so use_hd64 is False
        q = jnp.zeros((4, 2, head_dim))
        kv_lens = jnp.zeros((1,), jnp.int32)
        page_indices = jnp.zeros((1,), jnp.int32)
        cu_q_lens = jnp.zeros((1,), jnp.int32)
        distribution = jnp.zeros((3,), jnp.int32)
        attention_sink = jnp.zeros((2,))

        with self.assertRaisesRegex(NotImplementedError, "head_dim==64"):
            attention_interface.sharded_ragged_paged_attention(
                None,  # mesh: unused before the raise
                q,
                q,
                q,
                jnp.zeros((1,)),  # kv_cache: unused before the raise
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                attention_sink,
                sm_scale=1.0,
            )


class LiveRowsReachTheKernelTest(parameterized.TestCase):
    """An 8-token step out of 16 request rows: the kernels that scalar-prefetch
    the page table (RPA v3, hd64, bundled) get 8 rows and a distribution
    clamped to them; the batched kernel gets all 16."""

    max_num_seqs, num_tokens, pages_per_seq = 16, 8, 4

    def _metadata(self):
        n = self.max_num_seqs
        return (
            jnp.zeros((n,), jnp.int32),
            jnp.zeros((n * self.pages_per_seq,), jnp.int32),
            jnp.zeros((n + 1,), jnp.int32),
            jnp.array([n, n, n], jnp.int32),
        )

    @staticmethod
    def _fake_kernel(seen):
        def fake(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist, *_, **__):
            seen.update(rows=kv_lens.shape[0], pages=page_indices.shape[0])
            seen.update(cu=cu_q_lens.shape[0])
            if not isinstance(dist, jax.core.Tracer):
                seen.update(dist=dist.tolist())
            return q, kv_cache

        return fake

    def _expect(self, seen, rows, dist=True):
        expected = {"rows": rows, "pages": rows * self.pages_per_seq, "cu": rows + 1}
        if dist:
            expected["dist"] = [rows] * 3
        self.assertEqual(seen, expected)

    @parameterized.named_parameters(
        ("v3", 128, "ragged_paged_attention", 8),
        ("hd64", 64, "ragged_paged_attention_hd64", 8),
        ("batched", 128, None, 16),
    )
    def test_sharded_entry(self, head_dim, kernel_name, rows):
        seen = {}
        fake = self._fake_kernel(seen)
        q = jnp.zeros((self.num_tokens, 2, head_dim))
        patch = (
            mock.patch.object(attention_interface, kernel_name, fake)
            if kernel_name
            else contextlib.nullcontext()
        )
        with patch:
            attention_interface.sharded_ragged_paged_attention(
                None,
                q,
                q,
                q,
                jnp.zeros((1,)),
                *self._metadata(),
                None,
                sm_scale=1.0,
                rpa_func=fake,
                shard=False,
            )
        self._expect(seen, rows)

    def test_bundled(self):
        seen = {}
        fake = self._fake_kernel(seen)

        def fake_bundled(q, k, v, bundle, layer_idx, *meta, **kwargs):
            return fake(q, k, v, bundle, *meta)

        kv_lens, page_indices, cu_q_lens, dist = self._metadata()
        q = jnp.zeros((self.num_tokens, 2, 128))
        mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("model",))
        with mock.patch(
            "vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel."
            "ragged_paged_attention_bundled",
            fake_bundled,
        ):
            attention_interface.attention_bundled(
                jnp.zeros((1, 1, 1, 1, 1, 1)),
                jnp.int32(0),
                q,
                q,
                q,
                AttentionMetadata(
                    input_positions=None,
                    block_tables=page_indices,
                    seq_lens=kv_lens,
                    query_start_loc=cu_q_lens,
                    request_distribution=dist,
                ),
                mesh,
            )
        # The kernel runs under shard_map, so only shapes are concrete here.
        self._expect(seen, self.num_tokens, dist=False)


class ShardedRaggedPagedAttentionPrefillStageTest(parameterized.TestCase):
    """`chunk_prefill_size` reaches RPA v3 (with a capped PREFILL block) and
    the hd64 kernel."""

    def _call(self, chunk_prefill_size, head_dim=128):
        q = jnp.zeros((16, 4, head_dim))
        k = jnp.zeros((16, 2, head_dim))
        kv_cache = jnp.zeros((8, 16, 2, 2, head_dim))
        seen = {}

        def fake_rpa(*args, **kwargs):
            seen.update(kwargs)
            return args[0], args[3]

        default_blocks = {"bq_sz": 32, "bkv_sz": 4096, "bq_csz": 32, "bkv_csz": 2048}
        with mock.patch.object(
            attention_interface.rpa_default,
            "get_default_block_sizes",
            return_value=default_blocks,
        ):
            attention_interface.sharded_ragged_paged_attention(
                None,  # mesh: unused on the local (shard=False) path
                q,
                k,
                k,
                kv_cache,
                jnp.zeros((8,), jnp.int32),
                jnp.zeros((8,), jnp.int32),
                jnp.zeros((9,), jnp.int32),
                jnp.zeros((3,), jnp.int32),
                None,
                sm_scale=1.0,
                rpa_func=fake_rpa,
                shard=False,
                kv_block_cap=1024,
                chunk_prefill_size=chunk_prefill_size,
            )
        return seen

    def test_local_path_forwards_size_and_caps_prefill_block(self):
        seen = self._call(chunk_prefill_size=16)
        self.assertEqual(seen["chunk_prefill_size"], 16)
        # bkv capped to 1024 tokens like the DECODE and MIXED stages.
        self.assertEqual(seen["p_block_sizes"], (32, 1024, 32, 1024))
        self.assertEqual(seen["d_block_sizes"], (32, 1024, 32, 1024))

    def test_without_size_the_prefill_stage_stays_out(self):
        seen = self._call(chunk_prefill_size=None)
        self.assertNotIn("chunk_prefill_size", seen)
        self.assertNotIn("p_block_sizes", seen)

    def test_hd64_gets_the_size_without_rpa_v3_block_sizes(self):
        seen = {}

        def fake_hd64(*args, **kwargs):
            seen.update(kwargs)
            return args[0], args[3]

        with mock.patch.object(
            attention_interface, "ragged_paged_attention_hd64", fake_hd64
        ):
            self._call(chunk_prefill_size=16, head_dim=64)
        self.assertEqual(seen["chunk_prefill_size"], 16)
        # The hd64 kernel sizes its own blocks.
        self.assertNotIn("p_block_sizes", seen)


class ShardedRaggedPagedAttentionTransposedPvTest(parameterized.TestCase):
    """`VLLM_TPU_RPA_TRANSPOSED_PV` reaches only default RPA v3 and bundled."""

    def _call_sharded(
        self,
        *,
        enabled: bool,
        head_dim: int = 128,
        is_default_rpa: bool = True,
        shard: bool = False,
    ):
        q = jnp.zeros((16, 4, head_dim))
        k = jnp.zeros((16, 2, head_dim))
        kv_cache = jnp.zeros((8, 16, 2, 2, head_dim))
        mesh = (
            jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("model",))
            if shard
            else None
        )
        seen = {}

        def fake_rpa(*args, **kwargs):
            seen.update(kwargs)
            return args[0], args[3]

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(
                    attention_interface.envs,
                    "VLLM_TPU_RPA_TRANSPOSED_PV",
                    enabled,
                )
            )
            if head_dim == 64:
                stack.enter_context(
                    mock.patch.object(
                        attention_interface,
                        "ragged_paged_attention_hd64",
                        fake_rpa,
                    )
                )
            elif is_default_rpa:
                stack.enter_context(
                    mock.patch.object(
                        attention_interface,
                        "ragged_paged_attention",
                        fake_rpa,
                    )
                )
            attention_interface.sharded_ragged_paged_attention(
                mesh,
                q,
                k,
                k,
                kv_cache,
                jnp.zeros((8,), jnp.int32),
                jnp.zeros((8,), jnp.int32),
                jnp.zeros((9,), jnp.int32),
                jnp.zeros((3,), jnp.int32),
                None,
                sm_scale=1.0,
                rpa_func=fake_rpa,
                shard=shard,
            )
        return seen

    @parameterized.parameters(False, True)
    def test_default_off_omits_flag(self, shard):
        seen = self._call_sharded(enabled=False, shard=shard)
        self.assertNotIn("use_transposed_pv", seen)

    @parameterized.parameters(False, True)
    def test_enabled_forwards_to_default_rpa_v3(self, shard):
        seen = self._call_sharded(enabled=True, shard=shard)
        self.assertIs(seen.get("use_transposed_pv"), True)

    def test_enabled_skips_hd64_and_non_default_rpa(self):
        self.assertNotIn(
            "use_transposed_pv", self._call_sharded(enabled=True, head_dim=64)
        )
        self.assertNotIn(
            "use_transposed_pv",
            self._call_sharded(enabled=True, is_default_rpa=False),
        )

    @parameterized.parameters(False, True)
    def test_bundled_forwards_flag(self, enabled):
        seen = {}

        def fake_bundled(q, k, v, bundle, layer_idx, *meta, **kwargs):
            seen.update(kwargs)
            return q, bundle

        q = jnp.zeros((4, 2, 128))
        mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("model",))
        with (
            mock.patch.object(
                attention_interface.envs, "VLLM_TPU_RPA_TRANSPOSED_PV", enabled
            ),
            mock.patch(
                "vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel."
                "ragged_paged_attention_bundled",
                fake_bundled,
            ),
        ):
            attention_interface.attention_bundled(
                jnp.zeros((1, 1, 1, 1, 1, 1)),
                jnp.int32(0),
                q,
                q,
                q,
                AttentionMetadata(
                    input_positions=None,
                    block_tables=jnp.zeros((4,), jnp.int32),
                    seq_lens=jnp.zeros((4,), jnp.int32),
                    query_start_loc=jnp.zeros((5,), jnp.int32),
                    request_distribution=jnp.zeros((3,), jnp.int32),
                ),
                mesh,
            )
        self.assertIs(seen.get("use_transposed_pv"), enabled)

    @parameterized.parameters(False, True)
    def test_capped_block_sizes_forward_tpv_gating_args(self, enabled):
        q = jnp.zeros((16, 4, 128))
        k = jnp.zeros((16, 2, 128))
        kv_cache = jnp.zeros((8, 16, 2, 2, 128))
        default_blocks = {"bq_sz": 32, "bkv_sz": 4096, "bq_csz": 32, "bkv_csz": 512}

        def fake_rpa(*args, **kwargs):
            return args[0], args[3]

        with (
            mock.patch.object(
                attention_interface.envs, "VLLM_TPU_RPA_TRANSPOSED_PV", enabled
            ),
            mock.patch.object(attention_interface, "ragged_paged_attention", fake_rpa),
            mock.patch.object(
                attention_interface.rpa_default,
                "get_default_block_sizes",
                return_value=default_blocks,
            ) as mock_bs,
        ):
            attention_interface.sharded_ragged_paged_attention(
                None,
                q,
                k,
                k,
                kv_cache,
                jnp.zeros((8,), jnp.int32),
                jnp.zeros((8,), jnp.int32),
                jnp.zeros((9,), jnp.int32),
                jnp.zeros((3,), jnp.int32),
                None,
                sm_scale=1.0,
                rpa_func=fake_rpa,
                shard=False,
                kv_block_cap=1024,
                chunk_prefill_size=16,
                kv_update_only=True,
            )
        by_case = {c.kwargs["case"]: c.kwargs for c in mock_bs.call_args_list}
        expected_static = {
            attention_interface.rpa_default.RpaCase.DECODE: 1,
            attention_interface.rpa_default.RpaCase.PREFILL: 16,
            attention_interface.rpa_default.RpaCase.MIXED: None,
        }
        self.assertEqual(set(by_case), set(expected_static))
        for case, static_q in expected_static.items():
            self.assertEqual(by_case[case]["static_q_len"], static_q)
            self.assertIs(by_case[case]["kv_update_only"], True)
            self.assertIs(by_case[case]["use_transposed_pv"], enabled)


class SparseMlaAttentionLayoutValidationTest(parameterized.TestCase):
    """Argument checks in `sparse_mla_attention` that fail fast, before the
    function builds the sharded kernel call."""

    def test_mismatched_layouts_raise(self):
        """The NoPE and RoPE caches must use the same memory layout (both
        TensorCore or both SparseCore). Handing the function one of each
        must raise a `ValueError` naming both layouts. All the array
        arguments here are zeros of the right shape; only the two layout
        specs matter for this check."""
        mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("x",))

        with self.assertRaisesRegex(ValueError, "matching NoPE and RoPE layouts"):
            attention_interface.sparse_mla_attention(
                jnp.zeros((1, 2, LKV_DIM), jnp.bfloat16),
                jnp.zeros((1, 2, ROPE_DIM), jnp.bfloat16),
                jnp.zeros((1, LKV_DIM), jnp.float8_e4m3fn),
                jnp.zeros((1, ROPE_DIM), jnp.float8_e4m3fn),
                jnp.zeros(NOPE_SPEC.shape, NOPE_SPEC.jax_dtype),
                jnp.zeros(ROPE_SC_SPEC.shape, ROPE_SC_SPEC.jax_dtype),
                jnp.zeros((1, 1), jnp.int32),
                jnp.zeros((1,), jnp.int32),
                jnp.zeros((4,), jnp.int32),
                jnp.zeros((2,), jnp.int32),
                jnp.zeros((3,), jnp.int32),
                mesh,
                NOPE_SPEC,
                ROPE_SC_SPEC,
            )


class SparseMlaSupportsSplitQTest(parameterized.TestCase):
    def test_supports_split_q(self):
        """`supports_split_q` enforces the kernel's `q_pe=` envelope."""
        q_ok = jnp.ones((4, 2, LKV_DIM), jnp.bfloat16)
        pe_ok = jnp.ones((4, 2, ROPE_DIM), jnp.bfloat16)
        self.assertTrue(sparse_mla_kernel.supports_split_q(q_ok, pe_ok))
        # Non-3D inputs.
        self.assertFalse(sparse_mla_kernel.supports_split_q(q_ok[0], pe_ok[0]))
        # Unpacked bf16 head count (1 < packing 2).
        self.assertFalse(
            sparse_mla_kernel.supports_split_q(q_ok[:, :1, :], pe_ok[:, :1, :])
        )
        # Nope dim not a multiple of 128 (e.g. 448 = 3 * 128 + 64).
        self.assertFalse(sparse_mla_kernel.supports_split_q(q_ok[..., :448], pe_ok))
        # Mismatched leading shape or dtype.
        self.assertFalse(sparse_mla_kernel.supports_split_q(q_ok[:2], pe_ok))
        self.assertFalse(
            sparse_mla_kernel.supports_split_q(q_ok, pe_ok.astype(jnp.float32))
        )


def _call_sparse_mla(dcp: bool, ql_nope, q_pe, **kwargs):
    """Runs the non-DCP or DCP entry point on minimal inputs; returns (out, lse)."""
    tokens = ql_nope.shape[0]
    common = (
        jnp.zeros((tokens, LKV_DIM), jnp.float8_e4m3fn),
        jnp.zeros((tokens, ROPE_DIM), jnp.float8_e4m3fn),
    )
    tail = (
        jnp.ones((1,), jnp.int32),
        jnp.zeros((tokens,), jnp.int32),
        jnp.array([0, tokens], jnp.int32),
        jnp.array([0, 0, 1], jnp.int32),
    )
    if not dcp:
        mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("x",))
        _, _, out = attention_interface.sparse_mla_attention(
            ql_nope,
            q_pe,
            *common,
            jnp.zeros(NOPE_SPEC.shape, NOPE_SPEC.jax_dtype),
            jnp.zeros(ROPE_SPEC.shape, ROPE_SPEC.jax_dtype),
            jnp.zeros((tokens, 1), jnp.int32),
            *tail,
            mesh,
            NOPE_SPEC,
            ROPE_SPEC,
            **kwargs,
        )
        return out, None
    dcp_size = 2
    devices = jax.local_devices()
    if len(devices) < dcp_size:
        pytest.skip(f"needs {dcp_size} local devices, got {len(devices)}")
    mesh = jax.sharding.Mesh(np.array(devices[:dcp_size]), ("dcp",))
    _, _, out, lse = attention_interface.sparse_mla_attention_dcp(
        ql_nope,
        q_pe,
        *common,
        jnp.zeros(
            (dcp_size * NOPE_SPEC.shape[0], *NOPE_SPEC.shape[1:]), NOPE_SPEC.jax_dtype
        ),
        jnp.zeros(
            (dcp_size * ROPE_SPEC.shape[0], *ROPE_SPEC.shape[1:]), ROPE_SPEC.jax_dtype
        ),
        jnp.zeros((dcp_size * tokens, 1), jnp.int32),
        *tail,
        mesh,
        NOPE_SPEC,
        ROPE_SPEC,
        dcp_axis_name="dcp",
        dcp_size=dcp_size,
        interleave_size=1,
        **kwargs,
    )
    return out, lse


@pytest.mark.parametrize(
    "dcp",
    [
        pytest.param(False, id="non_dcp"),
        pytest.param(True, marks=pytest.mark.tpu_test, id="dcp"),
    ],
)
@pytest.mark.parametrize(
    "split_q, num_heads, expect_split",
    [
        (False, 2, False),
        (False, 1, False),
        (True, 2, True),
        # Unpacked per-device head count (1 < bf16 packing 2) falls back to the
        # concat path (`prepare_q_inputs` pads heads) instead of raising in
        # `static_validate_inputs`.
        (True, 1, False),
    ],
)
def test_split_q_plumbing(dcp: bool, split_q: bool, num_heads: int, expect_split: bool):
    """Both sparse MLA entry points pass `q_pe` separately when
    `TPU_MLA_SPARSE_SPLIT_Q` is on and heads are packed (DCP also exporting a
    lane-dense lse), and otherwise concat `[ql_nope, q_pe]`, warning once when
    the flag asked for a split the shapes cannot take."""
    tokens = 4
    ql_nope = jnp.ones((tokens, num_heads, LKV_DIM), jnp.bfloat16)
    q_pe = jnp.ones((tokens, num_heads, ROPE_DIM), jnp.bfloat16)
    recorded: dict[str, object] = {}

    def fake_kernel(q, kv_nope, kv_rope, *args, **kwargs):
        del kv_nope, kv_rope, args
        recorded["q_shape"] = q.shape
        recorded["q_pe_shape"] = kwargs["q_pe"].shape if "q_pe" in kwargs else None
        recorded["lse_lane_dense"] = kwargs.get("lse_lane_dense", False)
        if dcp:
            return q, jnp.zeros((q.shape[0], num_heads), jnp.float32)
        return q

    kernel_target = (
        (attention_interface.sparse_mla_kernel, "sparse_ragged_paged_attention")
        if dcp
        else (attention_interface, "sparse_mla_ragged_paged_attention")
    )
    writer = "update_sparse_mla_kv_cache_dcp" if dcp else "update_sparse_mla_kv_cache"
    with (
        mock.patch.object(attention_interface.envs, "TPU_MLA_SPARSE_SPLIT_Q", split_q),
        mock.patch.object(*kernel_target, side_effect=fake_kernel),
        mock.patch.object(
            attention_interface,
            writer,
            side_effect=lambda nope, rope, *a, **kw: (nope, rope),
        ),
        mock.patch.object(attention_interface.logger, "warning_once") as mock_warn,
    ):
        out, lse = _call_sparse_mla(dcp, ql_nope, q_pe)

    rows = 2 * tokens if dcp else tokens
    assert out.shape == (rows, num_heads, LKV_DIM)
    if dcp:
        assert lse.shape == (rows, num_heads)
        assert recorded["lse_lane_dense"] == expect_split
    if expect_split:
        assert recorded["q_shape"] == (tokens, num_heads, LKV_DIM)
        assert recorded["q_pe_shape"] == (tokens, num_heads, ROPE_DIM)
    else:
        assert recorded["q_pe_shape"] is None
        assert recorded["q_shape"] == (tokens, num_heads, LKV_DIM + ROPE_DIM)
    if split_q and not expect_split:
        mock_warn.assert_called_once()
        assert mock_warn.call_args.args[1] == (num_heads, LKV_DIM)
        assert mock_warn.call_args.args[3] == (num_heads, ROPE_DIM)
    else:
        mock_warn.assert_not_called()


def _call_sparse_mla_pcp_prefill(sparsecore_gather_ring: bool):
    """Runs the split-prefill entry point on minimal inputs (2 DCP ranks)."""
    dcp_size, tokens, heads = 2, 4, 2
    devices = jax.local_devices()
    if len(devices) < dcp_size:
        pytest.skip(f"needs {dcp_size} local devices, got {len(devices)}")
    mesh = jax.sharding.Mesh(np.array(devices[:dcp_size]), ("dcp",))
    ws_pages = 2

    def per_rank(shape, dtype=jnp.int32):
        return jnp.zeros((dcp_size * shape[0], *shape[1:]), dtype)

    return attention_interface.sparse_mla_attention_pcp_prefill(
        per_rank(NOPE_SPEC.shape, NOPE_SPEC.jax_dtype),
        per_rank(ROPE_SPEC.shape, ROPE_SPEC.jax_dtype),
        per_rank((tokens, heads, LKV_DIM), jnp.bfloat16),
        per_rank((tokens, heads, ROPE_DIM), jnp.bfloat16),
        per_rank((tokens, 1)),
        jnp.zeros((1, NOPE_SPEC.num_pages), jnp.int32),
        jnp.zeros((ws_pages,), jnp.int32),
        jnp.zeros((ws_pages,), jnp.int32),
        per_rank((2,)),
        per_rank((2,)),
        per_rank((3,)),
        jnp.ones((1,), jnp.int32),
        jnp.ones((1,), jnp.int32),
        mesh,
        NOPE_SPEC,
        ROPE_SPEC,
        dcp_axis_name="dcp",
        dcp_size=dcp_size,
        interleave_size=1,
        chunk_pages=1,
        sparsecore_gather_ring=sparsecore_gather_ring,
    )


@pytest.mark.parametrize(
    "entry_point",
    [
        pytest.param("non_dcp", id="non_dcp"),
        pytest.param("dcp", marks=pytest.mark.tpu_test, id="dcp"),
        pytest.param("pcp_prefill", marks=pytest.mark.tpu_test, id="pcp_prefill"),
    ],
)
@pytest.mark.parametrize("ring", [True, False])
def test_sparsecore_gather_ring_plumbing(entry_point: str, ring: bool):
    """Every sparse MLA entry point hands the kernel the DMA-ring depth: the
    kernel default when `sparsecore_gather_ring` is on, and 0 when it is off."""
    tokens, heads = 4, 2
    ql_nope = jnp.ones((tokens, heads, LKV_DIM), jnp.bfloat16)
    q_pe = jnp.ones((tokens, heads, ROPE_DIM), jnp.bfloat16)
    ring_slots: list[int] = []

    def fake_kernel(q, kv_nope, kv_rope, *args, **kwargs):
        del kv_nope, kv_rope, args
        ring_slots.append(kwargs["sparsecore_gather_ring_slots"])
        if entry_point == "dcp":
            return q, jnp.zeros((q.shape[0], heads), jnp.float32)
        return q

    kernel_target = (
        (attention_interface, "sparse_mla_ragged_paged_attention")
        if entry_point == "non_dcp"
        else (attention_interface.sparse_mla_kernel, "sparse_ragged_paged_attention")
    )
    with (
        mock.patch.object(*kernel_target, side_effect=fake_kernel),
        mock.patch.object(
            attention_interface,
            "update_sparse_mla_kv_cache",
            side_effect=lambda nope, rope, *a, **kw: (nope, rope),
        ),
        mock.patch.object(
            attention_interface,
            "update_sparse_mla_kv_cache_dcp",
            side_effect=lambda nope, rope, *a, **kw: (nope, rope),
        ),
    ):
        if entry_point == "pcp_prefill":
            _call_sparse_mla_pcp_prefill(ring)
        else:
            _call_sparse_mla(
                entry_point == "dcp", ql_nope, q_pe, sparsecore_gather_ring=ring
            )

    expected = sparse_mla_kernel.DEFAULT_SPARSECORE_GATHER_RING_SLOTS if ring else 0
    assert ring_slots
    assert set(ring_slots) == {expected}
