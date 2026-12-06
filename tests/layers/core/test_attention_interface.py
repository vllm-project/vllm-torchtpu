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
import os
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import parameterized

from vllm_torchtpu import envs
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


def _call_sparse_mla(dcp: bool, ql_nope, q_pe):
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


class MergePiecesMinTokensTest(parameterized.TestCase):
    """The V-space merge's chunks in the 1024-token bucket come from their own
    kernel buffers: a chunk sliced out of one buffer is a T(16,128) copy its
    matmul reads ~2x slower (48 us copy + 2x47 us per layer vs 2x25)."""

    def _env(self, **values):
        env = {k: v for k, v in os.environ.items() if k not in values}
        env.update({k: v for k, v in values.items() if v is not None})
        return mock.patch.dict(os.environ, env, clear=True)

    SERVED = dict(
        TPU_DCP_MLA_MERGE_PIECES_VSPACE="1",
        TPU_DCP_MLA_MERGE_PIECES_MIN_TOKENS="2048",
        TPU_DCP_MLA_UV_BEFORE_MERGE="1",
        TPU_DCP_MLA_UV_BEFORE_MERGE_MIN_TOKENS="1024",
        TPU_DCP_MERGE_RS_BF16="0",
        TPU_DCP_LSE_MERGE_A2A="1",
        TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS="32",
    )

    def _edge(self, num_tokens=1024, **values):
        with self._env(**{**self.SERVED, **values}):
            return envs.bucket_gate_edge(
                attention_interface.merge_pieces_min_tokens(num_tokens)
            )

    def test_vspace_lowers_to_the_uv_gate(self):
        edge = self._edge(TPU_DCP_MERGE_VSPACE_FUSED="1")
        self.assertGreater(1024, edge)  # the 1024-token bucket now takes pieces
        self.assertLessEqual(512, edge)  # the 512-token bucket (unchunked) does not

    @parameterized.parameters(
        dict(TPU_DCP_MERGE_VSPACE_FUSED="0"),
        dict(TPU_DCP_MERGE_VSPACE_FUSED="1", TPU_DCP_MLA_UV_BEFORE_MERGE="0"),
        # Buckets `vspace_fused_applies` rejects keep the latent merge's gate.
        dict(TPU_DCP_MERGE_VSPACE_FUSED="1", TPU_DCP_MERGE_RS_BF16="2"),
        dict(TPU_DCP_MERGE_VSPACE_FUSED="1", TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS="1024"),
    )
    def test_latent_merge_keeps_its_gate(self, **values):
        edge = self._edge(**values)
        self.assertLessEqual(1024, edge)
        self.assertGreater(2048, edge)

    def test_a2a_gate_is_per_bucket(self):
        edge = self._edge(
            num_tokens=2048,
            TPU_DCP_MERGE_VSPACE_FUSED="1",
            TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS="1024",
        )
        self.assertGreater(1024, edge)

    def test_never_raises_the_pieces_gate(self):
        edge = self._edge(
            TPU_DCP_MERGE_VSPACE_FUSED="1",
            TPU_DCP_MLA_MERGE_PIECES_MIN_TOKENS="512",
            TPU_DCP_MLA_UV_BEFORE_MERGE_MIN_TOKENS="2048",
        )
        self.assertEqual(edge, envs.bucket_gate_edge(512))

    def test_uv_gate_zero_is_every_bucket(self):
        edge = self._edge(
            TPU_DCP_MERGE_VSPACE_FUSED="1", TPU_DCP_MLA_UV_BEFORE_MERGE_MIN_TOKENS="0"
        )
        self.assertEqual(edge, 0)

    @parameterized.parameters("0", None)
    def test_gate_off_keeps_the_latent_gate(self, gate):
        """TPU_DCP_MLA_MERGE_PIECES_VSPACE off (or unset, the default): the
        V-space merge's buckets keep TPU_DCP_MLA_MERGE_PIECES_MIN_TOKENS."""
        edge = self._edge(
            TPU_DCP_MLA_MERGE_PIECES_VSPACE=gate, TPU_DCP_MERGE_VSPACE_FUSED="1"
        )
        self.assertEqual(edge, envs.bucket_gate_edge(2048))


class DcpMlaTopkCapTest(parameterized.TestCase):
    """The capped sparse-MLA defaults #1510 shipped for GLM-5.2 AgentX: a
    512 cap (from DCP16 there; from DCP8 since the trial-4 E2E served DCP8
    with it) and a 256-token gather chunk (512 since trial 6). The port first
    kept main's 0 (off), which left the DCP16 path slower than #1510."""

    def _env(self, **values):
        """Patch the real environment: `envs` reads it lazily, so setting the
        module attribute would outlive the test."""
        env = {k: v for k, v in os.environ.items() if k not in values}
        env.update({k: v for k, v in values.items() if v is not None})
        return mock.patch.dict(os.environ, env, clear=True)

    @parameterized.parameters((1, 0), (2, 0), (4, 0), (8, 512), (16, 512), (32, 512))
    def test_default_is_512_from_dcp8(self, dcp_size, cap):
        with self._env(TPU_DCP_MLA_TOPK_CAP=None):
            self.assertEqual(attention_interface.dcp_mla_topk_cap(dcp_size), cap)

    @parameterized.parameters(2, 16)
    def test_explicit_value_applies_at_any_dcp_size(self, dcp_size):
        with self._env(TPU_DCP_MLA_TOPK_CAP="512"):
            self.assertEqual(attention_interface.dcp_mla_topk_cap(dcp_size), 512)
        with self._env(TPU_DCP_MLA_TOPK_CAP="0"):
            self.assertEqual(attention_interface.dcp_mla_topk_cap(dcp_size), 0)

    def test_default_chunk_is_512(self):
        # 256 under #1510; 512 since the trial-6 E2E (bit-identical outputs).
        with self._env(TPU_DCP_MLA_TOPK_CAP_CHUNK=None):
            self.assertEqual(envs.TPU_DCP_MLA_TOPK_CAP_CHUNK, 512)
