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
  call the kernel once or split the batch into smaller pieces; and
* the up-front argument checks that raise a clear error before any kernel
  is ever called.

Because none of these tests dispatch a kernel, they run the same way on any
TPU generation and on CPU.
"""

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import parameterized

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla_kernel
from vllm_torchtpu.layers.core import attention_interface

# Sparse-MLA head dimensions. These are the only sizes the fp8 gather kernel
# accepts (see the assert in `sparse_mla_attention`), so the layout test below
# has to use them to get past the size check and reach the layout check.
LKV_DIM = 512
ROPE_DIM = 64
KV_PACKING = sparse_mla_kernel.get_dtype_packing(jnp.float8_e4m3fn)
# Cache specs in the TensorCore and SparseCore layouts. A test can hand
# `sparse_mla_attention` a mismatched pair, or the DCP entry point a
# SparseCore pair (the layout of the capped top-k path).
NOPE_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.NOPE, KVCacheLayout.TENSORCORE, 16, 32, LKV_DIM, KV_PACKING
)
ROPE_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.ROPE, KVCacheLayout.TENSORCORE, 16, 32, ROPE_DIM, KV_PACKING
)
ROPE_SC_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.ROPE, KVCacheLayout.SPARSECORE, 16, 32, ROPE_DIM, KV_PACKING
)
NOPE_SC_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.NOPE, KVCacheLayout.SPARSECORE, 16, 32, LKV_DIM, KV_PACKING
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


@pytest.mark.parametrize(
    "token_bytes, value_bytes", [(LKV_DIM, LKV_DIM), (64, ROPE_DIM), (128, ROPE_DIM)]
)
def test_pack_lane_dense_matches_pack_tokens(token_bytes, value_bytes):
    """The 128-lane pack of the in-gather KV write holds `pack_tokens`' words,
    then zeros: nope, packed 64 B rope and padded 128 B rope tokens."""
    rng = np.random.default_rng(token_bytes)
    values = jnp.asarray(rng.integers(0, 256, (20, value_bytes), np.uint8))
    want = np.asarray(kv_cache_utils.pack_tokens(values, token_bytes))
    got = np.asarray(attention_interface._pack_lane_dense(values, token_bytes))
    assert got.shape == (20, 128)
    np.testing.assert_array_equal(got[:, : want.shape[1]], want)
    assert not got[:, want.shape[1] :].any()


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [4, 1])
@pytest.mark.parametrize("kv_write_in_gather", [False, True])
def test_dcp_kv_write_in_gather_plumbing(kv_write_in_gather: bool, tokens: int):
    """With TPU_MLA_KV_WRITE_IN_GATHER on a fused-prep decode bucket, the DCP
    entry point skips the cache writer, hands the kernel this rank's packed
    rows and returns the caches the kernel returns. Off, or on a 1-token
    bucket (which the kernel's fused prep does not serve), the writer runs
    and the kernel gets no `kv_write`."""
    dcp_size, topk = 2, 1024
    write_in_gather = kv_write_in_gather and tokens >= 2
    devices = jax.local_devices()
    if len(devices) < dcp_size:
        pytest.skip(f"needs {dcp_size} local devices, got {len(devices)}")
    mesh = jax.sharding.Mesh(np.array(devices[:dcp_size]), ("dcp",))
    recorded = []

    def fake_kernel(q, kv_nope, kv_rope, *args, **kwargs):
        del args
        recorded.append(kwargs["kv_write"])
        lse = jnp.zeros((q.shape[0], q.shape[1]), jnp.float32)
        if kwargs["kv_write"] is None:
            return q, lse
        return q, lse, kv_nope + 1, kv_rope + 1

    writer = mock.Mock(side_effect=lambda nope, rope, *a, **kw: (nope, rope))
    envs = attention_interface.envs
    with (
        mock.patch.object(envs, "TPU_DCP_MLA_TOPK_CAP", 512),
        mock.patch.object(envs, "TPU_DCP_MLA_MASK_IN_KERNEL", True),
        mock.patch.object(envs, "TPU_DCP_MLA_FUSED_PREP", True),
        mock.patch.object(envs, "TPU_MLA_KV_WRITE_IN_GATHER", kv_write_in_gather),
        mock.patch.object(
            attention_interface.sparse_mla_kernel,
            "sparse_ragged_paged_attention",
            side_effect=fake_kernel,
        ),
        mock.patch.object(
            attention_interface, "update_sparse_mla_kv_cache_dcp", writer
        ),
    ):
        nope, rope, _, _ = attention_interface.sparse_mla_attention_dcp(
            jnp.ones((tokens, 2, LKV_DIM), jnp.bfloat16),
            jnp.ones((tokens, 2, ROPE_DIM), jnp.bfloat16),
            jnp.zeros((tokens, LKV_DIM), jnp.float8_e4m3fn),
            jnp.zeros((tokens, ROPE_DIM), jnp.float8_e4m3fn),
            jnp.zeros(
                (dcp_size * NOPE_SC_SPEC.shape[0], *NOPE_SC_SPEC.shape[1:]), jnp.uint32
            ),
            jnp.zeros(
                (dcp_size * ROPE_SC_SPEC.shape[0], *ROPE_SC_SPEC.shape[1:]), jnp.uint32
            ),
            jnp.full((dcp_size * tokens, topk), -1, jnp.int32),
            jnp.full((1,), tokens, jnp.int32),
            jnp.zeros((4,), jnp.int32),
            jnp.array([0, tokens], jnp.int32),
            jnp.array([0, 0, 1], jnp.int32),
            mesh,
            NOPE_SC_SPEC,
            ROPE_SC_SPEC,
            dcp_axis_name="dcp",
            dcp_size=dcp_size,
            interleave_size=4,
        )

    assert writer.called != write_in_gather
    (kv_write,) = recorded
    if not write_in_gather:
        assert kv_write is None
        assert not np.asarray(nope).any()
        return
    assert kv_write.shape == (3 * 16, 128) and kv_write.dtype == jnp.uint32
    assert (np.asarray(nope) == 1).all() and (np.asarray(rope) == 1).all()


def _call_dcp_capped_gate(tokens: int, topk_width: int):
    """Runs `sparse_mla_attention_dcp` on SparseCore caches with a fake kernel.

    Each rank's top-k has `topk_width` slots. Row 0 of every rank is empty
    (all -1, the rank owns none of that token's top-k); every other row holds
    the valid positions 1 to `topk_width`.

    Returns:
      `(recorded, out, lse)`. `recorded` holds the static keyword arguments
      the kernel received. The fake kernel writes `topk_idx[:, 0]` of each row
      into every element of that row's output, so `out[:, 0, 0]` shows the
      first top-k slot the kernel was handed. It returns lse 0.
    """
    dcp_size = 2
    devices = jax.local_devices()
    if len(devices) < dcp_size:
        pytest.skip(f"needs {dcp_size} local devices, got {len(devices)}")
    mesh = jax.sharding.Mesh(np.array(devices[:dcp_size]), ("dcp",))
    recorded: dict[str, object] = {}

    def fake_kernel(q, kv_nope, kv_rope, topk_idx, *args, **kwargs):
        del kv_nope, kv_rope, args
        recorded["topk_cap"] = kwargs.get("topk_cap")
        recorded["lse_mask_empty"] = kwargs.get("lse_mask_empty", False)
        recorded["fused_window_prep"] = kwargs.get("fused_window_prep", False)
        first = topk_idx[:, 0].astype(q.dtype)[:, None, None]
        return (
            jnp.broadcast_to(first, q.shape),
            jnp.zeros(q.shape[:2], jnp.float32),
        )

    one_rank = np.tile(np.arange(1, topk_width + 1, dtype=np.int32), (tokens, 1))
    one_rank[0] = -1
    local_topk = jnp.asarray(np.concatenate([one_rank] * dcp_size))
    with (
        mock.patch.object(
            attention_interface.sparse_mla_kernel,
            "sparse_ragged_paged_attention",
            side_effect=fake_kernel,
        ),
        mock.patch.object(
            attention_interface,
            "update_sparse_mla_kv_cache_dcp",
            side_effect=lambda nope, rope, *a, **kw: (nope, rope),
        ),
    ):
        _, _, out, lse = attention_interface.sparse_mla_attention_dcp(
            jnp.ones((tokens, 1, LKV_DIM), jnp.bfloat16),
            jnp.ones((tokens, 1, ROPE_DIM), jnp.bfloat16),
            jnp.zeros((tokens, LKV_DIM), jnp.float8_e4m3fn),
            jnp.zeros((tokens, ROPE_DIM), jnp.float8_e4m3fn),
            jnp.zeros(
                (dcp_size * NOPE_SC_SPEC.shape[0], *NOPE_SC_SPEC.shape[1:]),
                NOPE_SC_SPEC.jax_dtype,
            ),
            jnp.zeros(
                (dcp_size * ROPE_SC_SPEC.shape[0], *ROPE_SC_SPEC.shape[1:]),
                ROPE_SC_SPEC.jax_dtype,
            ),
            local_topk,
            jnp.ones((1,), jnp.int32),
            jnp.zeros((tokens,), jnp.int32),
            jnp.array([0, tokens], jnp.int32),
            jnp.array([0, 0, 1], jnp.int32),
            mesh,
            NOPE_SC_SPEC,
            ROPE_SC_SPEC,
            dcp_axis_name="dcp",
            dcp_size=dcp_size,
            interleave_size=1,
        )
    return recorded, out, lse


@pytest.mark.tpu_test
@pytest.mark.parametrize("mask_env", [False, True])
@pytest.mark.parametrize("fused_env", [False, True])
@pytest.mark.parametrize("cap", [0, 128])
@pytest.mark.parametrize("tokens", [4, 32, 40])
def test_dcp_mask_in_kernel_gate(
    mask_env: bool, fused_env: bool, cap: int, tokens: int
):
    """`sparse_mla_attention_dcp` turns on the in-kernel empty-row mask only on
    the capped path (`TPU_DCP_MLA_TOPK_CAP` below the top-k width) for
    buckets of at most 32 tokens, and the fused prep only together with it.

    With the mask, an empty row reaches the kernel as all -1. Without it, the
    row gets the dummy key 0 and the wrapper sets its lse to -inf.
    """
    if fused_env and not mask_env:
        pytest.skip("covered by test_dcp_fused_prep_requires_mask_in_kernel")
    with (
        mock.patch.object(
            attention_interface.envs, "TPU_DCP_MLA_MASK_IN_KERNEL", mask_env
        ),
        mock.patch.object(
            attention_interface.envs, "TPU_DCP_MLA_FUSED_PREP", fused_env
        ),
        mock.patch.object(attention_interface.envs, "TPU_DCP_MLA_TOPK_CAP", cap),
    ):
        recorded, out, lse = _call_dcp_capped_gate(tokens, topk_width=256)

    expect_mask = mask_env and cap > 0 and tokens <= 32
    assert recorded["topk_cap"] == (cap or None)
    assert recorded["lse_mask_empty"] == expect_mask
    assert recorded["fused_window_prep"] == (expect_mask and fused_env)
    first = np.asarray(out[:, 0, 0], np.float32).reshape(2, tokens)
    # Row 0 of each rank is empty; the other rows keep their first entry, 1.
    np.testing.assert_array_equal(first[:, 0], -1.0 if expect_mask else 0.0)
    np.testing.assert_array_equal(first[:, 1:], 1.0)
    lse = np.asarray(lse).reshape(2, tokens, -1)
    # The fake kernel does not mask, so -inf here comes from the wrapper.
    np.testing.assert_array_equal(lse[:, 0], 0.0 if expect_mask else -np.inf)
    np.testing.assert_array_equal(lse[:, 1:], 0.0)


@pytest.mark.tpu_test
def test_dcp_fused_prep_requires_mask_in_kernel():
    """TPU_DCP_MLA_FUSED_PREP without TPU_DCP_MLA_MASK_IN_KERNEL raises instead
    of silently serving the unfused prep."""
    with (
        mock.patch.object(
            attention_interface.envs, "TPU_DCP_MLA_MASK_IN_KERNEL", False
        ),
        mock.patch.object(attention_interface.envs, "TPU_DCP_MLA_FUSED_PREP", True),
        mock.patch.object(attention_interface.envs, "TPU_DCP_MLA_TOPK_CAP", 128),
        pytest.raises(ValueError, match="TPU_DCP_MLA_MASK_IN_KERNEL"),
    ):
        _call_dcp_capped_gate(4, topk_width=256)
