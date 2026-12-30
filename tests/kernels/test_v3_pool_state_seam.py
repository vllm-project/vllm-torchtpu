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
"""GDN V3 pooled state seam: byte compatibility and equivalence.

The source-hygiene test is pure Python/CPU. The remaining classes execute
Pallas kernels and run on TPU (same gating as test_pool_adapters.py).
"""

import functools
import importlib
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.gdn.v3.gdn_pool_state_utils import (
    GRANULE,
    WORDS_PER_GRANULE,
    on_cpu,
    pack_bf16_rows,
    put_words,
    read_states,
    state_words,
    unpack_bf16_rows,
    words_to_pool,
    write_states,
)
from tests.kernels.gdn.v3.kernel_package import V3

# 35B-like slice: manager block = 3 kernel blocks; ssm = 2 whole kernel
# blocks (one contiguous 512 KB DMA per slot); the fp32 conv state starts
# the third kernel block.
N_KQ, N_V, D_K, D_V = 2, 8, 128, 128
KERNEL_SIZE = 4
DIM = N_KQ * D_K * 2 + N_V * D_V  # 1536
SPLIT, KBS, LANES = 3, 256, 256
PAYLOAD = (1, 2)
TOK_BYTES = 2 * LANES * 2  # bf16 pool
NUM_MGR = 5  # null block + 4 slots

# Granule extent of the conv region. The kernel is not told it -- it rederives
# the conv region's start from the pool's own geometry -- so this exists for
# the tests to place and read bytes with. The region is a plain byte range, so
# its extent follows from the state dtype alone.
CONV_GRANULES = (KERNEL_SIZE - 1) * DIM * 4 // GRANULE  # 36
# Pool tokens the conv region covers, from the start of its kernel block.
CONV_END_TOK = CONV_GRANULES * GRANULE // TOK_BYTES  # 18


class TestKernelPackageStaysPoolAgnostic:
    # The GDN v3 package under test (tests/kernels/gdn/v3/kernel_package.py).
    kernel = V3

    def test_v3_kernel_package_stays_pool_agnostic(self):
        """The kernel package under test addresses state by granule offset only
        and never imports the pool adapters (pool knowledge lives in the pooled
        caller)."""
        package = importlib.import_module(self.kernel.package)

        for path in pathlib.Path(list(package.__path__)[0]).glob("*.py"):
            assert "pool_adapters" not in path.read_text(), path


# --------------------------------------------------------------------
# TPU tests below: byte-compat and end-to-end equivalence of the seam
# against the pre-seam round trip (gather -> dense kernel on identity
# indices -> scatter), rebuilt here from the surviving adapters.
# --------------------------------------------------------------------


def _garbage_pool(seed, num_mgr: int = NUM_MGR):
    rng = np.random.default_rng(seed)
    shape = (num_mgr * SPLIT, KBS) + PAYLOAD + (LANES,)
    return jnp.asarray(rng.standard_normal(shape), dtype=jnp.bfloat16)


_STATE_SHAPES = dict(recurrent_shape=(N_V, D_K, D_V), conv_shape=(KERNEL_SIZE - 1, DIM))


def _write_states(pool, ssm, conv, idx, split=SPLIT, ssm_dtype=jnp.float32):
    return write_states(pool, ssm, conv, idx, split=split, recurrent_dtype=ssm_dtype)


def _read_states(pool, idx, split=SPLIT, ssm_dtype=jnp.float32):
    return read_states(
        pool, idx, split=split, recurrent_dtype=ssm_dtype, **_STATE_SHAPES
    )


def _rand_inputs(seed, num_tokens):
    rngs = iter(jax.random.split(jax.random.key(seed), 8))
    return dict(
        qkv=jax.random.normal(next(rngs), (num_tokens, DIM)),
        b=jax.random.normal(next(rngs), (num_tokens, N_V)),
        a=jax.random.normal(next(rngs), (num_tokens, N_V)),
        conv_weight=jax.random.normal(next(rngs), (DIM, 1, KERNEL_SIZE)),
        conv_bias=jax.random.normal(next(rngs), (DIM,)),
        a_log=jax.random.normal(next(rngs), (N_V,)),
        dt_bias=jax.random.normal(next(rngs), (N_V,)),
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D_K,
        d_v=D_V,
        kernel_size=KERNEL_SIZE,
    )


def _run_roundtrip(pool, idx, kwargs, *, kernel):
    """The pre-seam pooled V3 path."""
    ssm, conv = _read_states(pool, idx)
    identity = jnp.arange(idx.shape[0], dtype=jnp.int32)
    (new_conv, new_ssm), out = kernel.wrapper.fused_conv1d_gdn(
        states=(conv, ssm), state_indices=identity, **kwargs
    )
    return _write_states(pool, new_ssm, new_conv, idx), out


def _merge(pool, split=SPLIT):
    """Kernel blocks -> manager blocks, as the pooled caller does."""
    return pool.reshape(pool.shape[0] // split, split * pool.shape[1], *pool.shape[2:])


def _split(pool, shape):
    return pool.reshape(shape)


def _run_seam(pool, idx, kwargs, split=SPLIT, *, kernel):
    out_pool, out = kernel.wrapper.fused_conv1d_gdn(
        states=_merge(pool, split),
        state_indices=idx,
        conv_dtype=jnp.float32,
        recurrent_dtype=jnp.float32,
        **kwargs,
    )
    return _split(out_pool, pool.shape), out


@pytest.mark.tpu_test
class TestSeamMatchesRoundTrip:
    # The GDN v3 package under test (tests/kernels/gdn/v3/kernel_package.py).
    kernel = V3

    def _compare(self, pool, idx, kwargs):
        pool_rt, out_rt = _run_roundtrip(
            jnp.copy(pool), idx, kwargs, kernel=self.kernel
        )
        pool_seam, out_seam = _run_seam(jnp.copy(pool), idx, kwargs, kernel=self.kernel)

        # The two paths lay the state out differently in VMEM, so the
        # f32 accumulations reassociate: outputs and states agree to a
        # couple of bf16 ulps (operand precision), not bitwise.
        tol = dict(rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(np.asarray(out_seam), np.asarray(out_rt), **tol)
        ssm_rt, conv_rt = _read_states(pool_rt, idx)
        ssm_seam, conv_seam = _read_states(pool_seam, idx)
        np.testing.assert_allclose(np.asarray(ssm_seam), np.asarray(ssm_rt), **tol)
        np.testing.assert_allclose(
            np.asarray(conv_seam, dtype=np.float32),
            np.asarray(conv_rt, dtype=np.float32),
            rtol=2e-2,
            atol=2e-2,
        )
        # Blocks neither path addresses must stay byte-identical; the
        # addressed windows are covered by the logical compares above and
        # the write-layout tests (seam bytes == granule-offset bytes for
        # identical values).
        touched = set()
        for mgr in np.asarray(idx):
            touched.update(range(int(mgr) * SPLIT, int(mgr) * SPLIT + SPLIT))
        for kb in range(pool_seam.shape[0]):
            if kb not in touched:
                assert jnp.array_equal(
                    pool_seam[kb].view(jnp.int16), pool_rt[kb].view(jnp.int16)
                ), kb

    def test_decode_continuation(self):
        n = 4
        idx = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
        keys = iter(jax.random.split(jax.random.key(10), 2))
        pool = _write_states(
            _garbage_pool(0),
            jax.random.normal(next(keys), (n, N_V, D_K, D_V)),
            jax.random.normal(next(keys), (n, KERNEL_SIZE - 1, DIM)).astype(
                jnp.bfloat16
            ),
            idx,
        )
        kwargs = _rand_inputs(1, n) | dict(
            query_start_loc=jnp.arange(n + 1),
            distribution=jnp.array([n, n, n], dtype=jnp.int32),
            seq_lens=jnp.full((n,), 9, dtype=jnp.int32),
        )
        self._compare(pool, idx, kwargs)

    def test_per_ckpt_read_selects_the_named_block(self):
        """Rollback must resume from `ckpt_indices[s, read_offsets[s]]`.

        With per-checkpoint indices the group is scattered across ordinary
        pool blocks, so selecting checkpoint `r` means indexing the block
        named at column `r` — not adding an affine pitch to a base block.
        Checked as an equivalence through the *same* kernel path: reading
        column `r` of a pool whose columns hold unrelated states must equal
        reading column 0 of a pool that has state `r` there. Comparing one
        path against itself keeps float reassociation out of the result.
        """
        n, num_spec = 2, 3
        window = num_spec + 1
        # Deliberately non-contiguous columns, so no affine base + pitch
        # map could reproduce this addressing.
        # Distinct, non-contiguous block per (seq, checkpoint): reusing a
        # block across slots would let one sequence's write clobber
        # another's, which is a property of the addressing, not the kernel.
        ckpt_blocks = jnp.asarray(
            np.array([[1, 3, 5, 7], [8, 6, 4, 2]], dtype=np.int32)
        )
        num_mgr = 9
        keys = iter(jax.random.split(jax.random.key(77), 2 * window))
        states = []
        pool = _garbage_pool(11, num_mgr)
        for t in range(window):
            ssm_t = jax.random.normal(next(keys), (n, N_V, D_K, D_V))
            conv_t = jax.random.normal(next(keys), (n, KERNEL_SIZE - 1, DIM)).astype(
                jnp.bfloat16
            )
            states.append((ssm_t, conv_t))
            pool = _write_states(pool, ssm_t, conv_t, ckpt_blocks[:, t])

        kwargs = _rand_inputs(12, n) | dict(
            query_start_loc=jnp.arange(n + 1),
            distribution=jnp.array([n, n, n], dtype=jnp.int32),
            seq_lens=jnp.full((n,), 9, dtype=jnp.int32),
        )

        def _run(src, read_ckpt):
            return self.kernel.wrapper.fused_conv1d_gdn(
                states=_merge(jnp.copy(src)),
                state_indices=jnp.zeros((n,), dtype=jnp.int32),
                conv_dtype=jnp.float32,
                recurrent_dtype=jnp.float32,
                read_offsets=jnp.full((n,), read_ckpt, dtype=jnp.int32),
                ckpt_indices=ckpt_blocks,
                num_spec_tokens=num_spec,
                **kwargs,
            )[1]

        for r in range(window):
            ssm_r, conv_r = states[r]
            # Same states, but the one the offset names now sits at column 0.
            at_col0 = _write_states(
                _garbage_pool(11, num_mgr), ssm_r, conv_r, ckpt_blocks[:, 0]
            )
            np.testing.assert_allclose(
                np.asarray(_run(pool, r)),
                np.asarray(_run(at_col0, 0)),
                rtol=1e-6,
                atol=1e-6,
                err_msg=f"checkpoint {r}",
            )

    def test_per_ckpt_writes_only_touch_named_blocks(self):
        """Checkpoint `t` is written to `ckpt_indices[:, t]`; nothing else
        in the pool may change."""
        n, num_spec = 2, 3
        window = num_spec + 1
        ckpt_blocks = np.array([[1, 3, 5, 7], [8, 6, 4, 2]], dtype=np.int32)
        num_mgr = 9
        pool = _garbage_pool(13, num_mgr)
        kwargs = _rand_inputs(14, n * window) | dict(
            query_start_loc=jnp.arange(0, n * window + 1, window),
            distribution=jnp.array([n, n, n], dtype=jnp.int32),
            seq_lens=jnp.full((n,), 9, dtype=jnp.int32),
        )
        before = np.asarray(pool.view(jnp.int16))
        out_pool, _ = self.kernel.wrapper.fused_conv1d_gdn(
            states=_merge(jnp.copy(pool)),
            state_indices=jnp.zeros((n,), dtype=jnp.int32),
            conv_dtype=jnp.float32,
            recurrent_dtype=jnp.float32,
            read_offsets=jnp.zeros((n,), dtype=jnp.int32),
            ckpt_indices=jnp.asarray(ckpt_blocks),
            num_spec_tokens=num_spec,
            **kwargs,
        )
        out_pool = _split(out_pool, pool.shape)

        named = set(int(m) for m in ckpt_blocks.reshape(-1))
        touched_kb = {kb for m in named for kb in range(m * SPLIT, m * SPLIT + SPLIT)}
        after = np.asarray(out_pool.view(jnp.int16))
        changed = {
            kb
            for kb in range(after.shape[0])
            if not np.array_equal(after[kb], before[kb])
        }
        assert changed, "the run wrote no state at all"
        assert changed <= touched_kb, sorted(changed - touched_kb)

    def test_fresh_prefill_on_garbage_pool(self):
        idx = jnp.array([2, 4], dtype=jnp.int32)
        kwargs = _rand_inputs(2, 128) | dict(
            query_start_loc=jnp.array([0, 64, 128]),
            distribution=jnp.array([0, 2, 2], dtype=jnp.int32),
            seq_lens=jnp.array([64, 64], dtype=jnp.int32),
        )
        self._compare(_garbage_pool(3), idx, kwargs)

    def test_chunked_prefill_continuation(self):
        idx = jnp.array([1, 3], dtype=jnp.int32)
        keys = iter(jax.random.split(jax.random.key(11), 2))
        pool = _write_states(
            _garbage_pool(4),
            jax.random.normal(next(keys), (2, N_V, D_K, D_V)),
            jax.random.normal(next(keys), (2, KERNEL_SIZE - 1, DIM)).astype(
                jnp.bfloat16
            ),
            idx,
        )
        kwargs = _rand_inputs(5, 112) | dict(
            query_start_loc=jnp.array([0, 64, 112]),
            distribution=jnp.array([0, 2, 2], dtype=jnp.int32),
            seq_lens=jnp.array([96, 80], dtype=jnp.int32),
        )
        self._compare(pool, idx, kwargs)

    def test_mixed_decode_and_prefill(self):
        idx = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
        keys = iter(jax.random.split(jax.random.key(12), 2))
        decode_idx = idx[:2]
        pool = _write_states(
            _garbage_pool(6),
            jax.random.normal(next(keys), (2, N_V, D_K, D_V)),
            jax.random.normal(next(keys), (2, KERNEL_SIZE - 1, DIM)).astype(
                jnp.bfloat16
            ),
            decode_idx,
        )
        kwargs = _rand_inputs(7, 130) | dict(
            query_start_loc=jnp.array([0, 1, 2, 66, 130]),
            distribution=jnp.array([2, 4, 4], dtype=jnp.int32),
            seq_lens=jnp.array([7, 9, 64, 64], dtype=jnp.int32),
        )
        self._compare(pool, idx, kwargs)


@pytest.mark.tpu_test
class TestSeamSkipsInvalidSlots:
    # The GDN v3 package under test (tests/kernels/gdn/v3/kernel_package.py).
    kernel = V3

    def test_padded_slots_and_null_block_untouched(self):
        # 2 active decodes on manager blocks 2 and 4; rows 2..3 padded to
        # the null block. Only the active windows' state regions may move.
        idx = jnp.array([2, 4, 0, 0], dtype=jnp.int32)
        keys = iter(jax.random.split(jax.random.key(13), 2))
        pool = _write_states(
            _garbage_pool(8),
            jax.random.normal(next(keys), (2, N_V, D_K, D_V)),
            jax.random.normal(next(keys), (2, KERNEL_SIZE - 1, DIM)).astype(
                jnp.bfloat16
            ),
            idx[:2],
        )
        before = jnp.copy(pool)
        kwargs = _rand_inputs(9, 2) | dict(
            query_start_loc=jnp.array([0, 1, 2, 2, 2]),
            distribution=jnp.array([2, 2, 2], dtype=jnp.int32),
            seq_lens=jnp.array([5, 5, 0, 0], dtype=jnp.int32),
        )
        after, _ = _run_seam(pool, idx, kwargs, kernel=self.kernel)

        def b16(x):
            return x.view(jnp.int16)

        # Null manager block and non-addressed manager blocks: untouched.
        for kb in (0, 1, 2, 3, 4, 5, 9, 10, 11):
            assert jnp.array_equal(b16(after[kb]), b16(before[kb])), kb
        for mgr in (2, 4):
            # ssm blocks written...
            assert not jnp.array_equal(
                b16(after[mgr * SPLIT]), b16(before[mgr * SPLIT])
            ), mgr
            # ...and the conv block's rows outside the conv region kept.
            conv_kb = mgr * SPLIT + 2
            assert jnp.array_equal(
                b16(after[conv_kb, CONV_END_TOK:]), b16(before[conv_kb, CONV_END_TOK:])
            ), mgr


@pytest.mark.tpu_test
class TestPooledSpecWindows:
    """Speculative verify windows on the pooled path.

    Each checkpoint is its own pool block, named by `ckpt_indices`, and the
    read offset picks which one a sequence resumes from. Reference is the
    dense SPEC kernel (validated token-by-token in test_gdn_attention_v3)
    on compact slot groups, fed byte-equal initial states: matching outputs
    across multi-step schedules prove the pooled DMA wrote each window
    position's checkpoint to the block the next step's read offset names.
    Runs with fp32 and bf16 SSM state; bf16 SSM with verify windows is the
    MTP serving configuration.
    """

    # The GDN v3 package under test (tests/kernels/gdn/v3/kernel_package.py).
    kernel = V3

    NUM_SPEC = 1
    WINDOW = NUM_SPEC + 1
    N = 3

    def _pool(self, split):
        shape = (
            (NUM_MGR * self.WINDOW * split, KBS) + PAYLOAD + (LANES,)
            if split > 1
            else (NUM_MGR * self.WINDOW, 1280) + PAYLOAD + (LANES,)
        )
        rng = np.random.default_rng(20)
        return jnp.asarray(rng.standard_normal(shape), dtype=jnp.bfloat16)

    def _steps(self):
        """Three-step schedule; every step's per-seq read offsets pick a
        checkpoint the previous step wrote."""
        n = self.N
        return [
            # Verify windows (2, 1, 2 tokens), resuming from checkpoint 0.
            dict(
                num_tokens=5,
                query_start_loc=jnp.array([0, 2, 3, 5]),
                distribution=jnp.array([n, n, n], dtype=jnp.int32),
                seq_lens=jnp.array([10, 7, 9], dtype=jnp.int32),
                read_offsets=jnp.zeros((n,), dtype=jnp.int32),
            ),
            # Mixed acceptance: seqs 0/2 roll back to checkpoint 1, seq 1
            # to checkpoint 0.
            dict(
                num_tokens=5,
                query_start_loc=jnp.array([0, 2, 4, 5]),
                distribution=jnp.array([n, n, n], dtype=jnp.int32),
                seq_lens=jnp.array([12, 9, 10], dtype=jnp.int32),
                read_offsets=jnp.array([1, 0, 1], dtype=jnp.int32),
            ),
            # PER_SEQ resume with a non-zero read offset: seq 0 stays a
            # 1-token window, seq 1 becomes a 5-token prefill continuation
            # resuming from checkpoint 1 (the prefix-cache-resume shape);
            # seq 2 idles.
            dict(
                num_tokens=6,
                query_start_loc=jnp.array([0, 1, 6, 6]),
                distribution=jnp.array([1, 1, n], dtype=jnp.int32),
                seq_lens=jnp.array([14, 14, 0], dtype=jnp.int32),
                read_offsets=jnp.array([0, 1, 0], dtype=jnp.int32),
            ),
        ]

    @pytest.mark.parametrize(
        "ssm_dtype", [jnp.float32, jnp.bfloat16], ids=["fp32_ssm", "bf16_ssm"]
    )
    @pytest.mark.parametrize("split", [6, 1], ids=["kernel_grained", "manager"])
    def test_pooled_spec_matches_dense(self, split, ssm_dtype):
        n, window = self.N, self.WINDOW
        pool = self._pool(split)
        # Checkpoint 0 is the request's state block; the rest are ordinary
        # pool blocks elsewhere, deliberately *not* adjacent, so a stray
        # affine base + offset would land on the wrong state.
        pool_idx = jnp.array([4, 1, 3], dtype=jnp.int32)
        ckpt_indices = jnp.array([[4, 7], [1, 9], [3, 5]], dtype=jnp.int32)

        keys = iter(jax.random.split(jax.random.key(21), 2))
        ssm0 = jax.random.normal(next(keys), (n, N_V, D_K, D_V)).astype(ssm_dtype)
        conv0 = jax.random.normal(next(keys), (n, KERNEL_SIZE - 1, DIM))
        pool = _write_states(
            pool, ssm0, conv0, pool_idx, split=split, ssm_dtype=ssm_dtype
        )

        # Dense reference: compact slot groups of `window` consecutive
        # slots, byte-equal initial states at each group's base. Garbage in
        # the other slots must never be read.
        rng = np.random.default_rng(22)
        num_slots = 1 + n * window
        dense_base = jnp.array([1 + i * window for i in range(n)], dtype=jnp.int32)
        dense_conv = jnp.asarray(
            rng.standard_normal((num_slots, KERNEL_SIZE - 1, DIM)), dtype=jnp.float32
        )
        dense_rec = jnp.asarray(
            rng.standard_normal((num_slots, N_V, D_K, D_V)), dtype=ssm_dtype
        )
        dense_conv = dense_conv.at[dense_base].set(conv0)
        dense_rec = dense_rec.at[dense_base].set(ssm0)

        for step_num, step in enumerate(self._steps()):
            kwargs = _rand_inputs(30 + step_num, step["num_tokens"]) | dict(
                query_start_loc=step["query_start_loc"],
                distribution=step["distribution"],
                seq_lens=step["seq_lens"],
                num_spec_tokens=self.NUM_SPEC,
                read_offsets=step["read_offsets"],
            )
            (dense_conv, dense_rec), out_dense = self.kernel.wrapper.fused_conv1d_gdn(
                states=(dense_conv, dense_rec), state_indices=dense_base, **kwargs
            )
            pool_shape = pool.shape
            pool, out_pooled = self.kernel.wrapper.fused_conv1d_gdn(
                states=_merge(pool, split),
                state_indices=pool_idx,
                ckpt_indices=ckpt_indices,
                conv_dtype=jnp.float32,
                recurrent_dtype=ssm_dtype,
                **kwargs,
            )
            pool = _split(pool, pool_shape)
            np.testing.assert_allclose(
                np.asarray(out_pooled),
                np.asarray(out_dense),
                rtol=2e-2,
                atol=2e-2,
                err_msg=f"step {step_num}",
            )


_write_states_bf16 = functools.partial(_write_states, ssm_dtype=jnp.bfloat16)
_read_states_bf16 = functools.partial(_read_states, ssm_dtype=jnp.bfloat16)


def _bits(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.int16))


@pytest.mark.tpu_test
class TestPooledBf16Recurrent:
    """bf16 recurrent state with an fp32 conv state.

    The kernel upcasts the recurrent state once on load and rounds it once on
    store. Against the fp32 kernel fed the same bf16-representable values, the
    recurrent state is bit-exact; against the tuple path it stays within 32
    bf16 ULPs, and conv state and output stay within standard float tolerance.
    """

    # The GDN v3 package under test (tests/kernels/gdn/v3/kernel_package.py).
    kernel = V3

    def _states(self, seed, n):
        keys = iter(jax.random.split(jax.random.key(seed), 2))
        ssm = jax.random.normal(next(keys), (n, N_V, D_K, D_V)).astype(jnp.bfloat16)
        conv = jax.random.normal(next(keys), (n, KERNEL_SIZE - 1, DIM))
        return ssm, conv

    def _tuple(self, ssm, conv, kwargs):
        ident = jnp.arange(ssm.shape[0], dtype=jnp.int32)
        (new_conv, new_ssm), out = self.kernel.wrapper.fused_conv1d_gdn(
            states=(conv, ssm), state_indices=ident, **kwargs
        )
        return new_ssm, new_conv, out

    def _pooled(self, ssm, conv, idx, kwargs, write=_write_states_bf16):
        pool = write(_garbage_pool(0), ssm, conv, idx)
        out_pool, out = self.kernel.wrapper.fused_conv1d_gdn(
            states=_merge(pool),
            state_indices=idx,
            conv_dtype=jnp.float32,
            recurrent_dtype=jnp.bfloat16,
            **kwargs,
        )
        new_ssm, new_conv = _read_states_bf16(_split(out_pool, pool.shape), idx)
        return new_ssm, new_conv, out

    def _assert_same(self, got, want, ssm_ulps=0):
        # Recurrent state: bf16 bit patterns may differ by at most `ssm_ulps`
        # units in the last place; 0 means bit-exact.
        diff = np.abs(_bits(got[0]).astype(np.int32) - _bits(want[0]).astype(np.int32))
        assert int(diff.max()) <= ssm_ulps
        np.testing.assert_allclose(
            np.asarray(got[1]), np.asarray(want[1]), rtol=2e-2, atol=2e-2
        )
        np.testing.assert_allclose(
            np.asarray(got[2]), np.asarray(want[2]), rtol=2e-2, atol=2e-2
        )

    def _mixed_kwargs(self, seed):
        # Two decodes (BATCHED) plus two 64-token continuations (PER_SEQ).
        return _rand_inputs(seed, 130) | dict(
            query_start_loc=jnp.array([0, 1, 2, 66, 130]),
            distribution=jnp.array([2, 4, 4], dtype=jnp.int32),
            seq_lens=jnp.array([7, 9, 96, 80], dtype=jnp.int32),
        )

    def test_pooled_bf16_recurrent_matches_tuple_path(self):
        idx = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
        ssm, conv = self._states(40, 4)
        kwargs = self._mixed_kwargs(41)
        # The pooled and tuple paths compile to different programs, so their
        # fp32 results can differ in the last bits and round to adjacent bf16
        # values. Conv state and output stay within standard tolerance.
        self._assert_same(
            self._pooled(ssm, conv, idx, kwargs),
            self._tuple(ssm, conv, kwargs),
            ssm_ulps=32,
        )

    def test_bf16_recurrent_matches_fp32_on_bf16_values(self):
        ssm, conv = self._states(42, 4)
        kwargs = self._mixed_kwargs(43)
        # The kernel donates `states`, so each call gets its own buffers.
        ssm32, conv32 = ssm.astype(jnp.float32), conv.copy()
        got = self._tuple(ssm, conv, kwargs)
        new_ssm, new_conv, out = self._tuple(ssm32, conv32, kwargs)
        self._assert_same(got, (new_ssm.astype(jnp.bfloat16), new_conv, out))

    def test_multi_tile_prefill_with_bf16_recurrent_keeps_fp32_carry(self):
        # 200 tokens span 4 PER_SEQ tiles of 64: the carry between tiles must
        # stay fp32, so only the final state is rounded.
        ssm, conv = self._states(44, 1)
        kwargs = _rand_inputs(45, 200) | dict(
            query_start_loc=jnp.array([0, 200]),
            distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
            seq_lens=jnp.array([230], dtype=jnp.int32),
        )
        ssm32, conv32 = ssm.astype(jnp.float32), conv.copy()
        got = self._tuple(ssm, conv, kwargs)
        new_ssm, new_conv, out = self._tuple(ssm32, conv32, kwargs)
        self._assert_same(got, (new_ssm.astype(jnp.bfloat16), new_conv, out))

    def test_spec_windows_with_bf16_recurrent_match_fp32_on_bf16_values(self):
        # Reuses the pooled spec schedule on the tuple path. Rounding the
        # fp32 arm between steps mirrors the bf16 store/load round trip.
        spec = TestPooledSpecWindows
        n, window = spec.N, spec.WINDOW
        base = jnp.array([1 + i * window for i in range(n)], dtype=jnp.int32)
        rng = np.random.default_rng(46)
        num_slots = 1 + n * window
        conv = jnp.asarray(
            rng.standard_normal((num_slots, KERNEL_SIZE - 1, DIM)), jnp.float32
        )
        rec = jnp.asarray(rng.standard_normal((num_slots, N_V, D_K, D_V)), jnp.bfloat16)
        conv16, rec16 = conv, rec
        conv32, rec32 = conv.copy(), rec.astype(jnp.float32)
        for step_num, step in enumerate(spec._steps(spec)):
            kwargs = _rand_inputs(47 + step_num, step["num_tokens"]) | dict(
                query_start_loc=step["query_start_loc"],
                distribution=step["distribution"],
                seq_lens=step["seq_lens"],
                num_spec_tokens=spec.NUM_SPEC,
                read_offsets=step["read_offsets"],
            )
            (conv16, rec16), out16 = self.kernel.wrapper.fused_conv1d_gdn(
                states=(conv16, rec16), state_indices=base, **kwargs
            )
            (conv32, rec32), out32 = self.kernel.wrapper.fused_conv1d_gdn(
                states=(conv32, rec32), state_indices=base, **kwargs
            )
            rec32 = rec32.astype(jnp.bfloat16)
            self._assert_same((rec16, conv16, out16), (rec32, conv32, out32))
            rec32 = rec32.astype(jnp.float32)

    def test_conv_first_pool_layout_is_detected(self):
        """Negative control: regions written in the other order must not match."""

        def write_conv_first(pool, ssm, conv, idx, split=SPLIT):
            def build(pool, ssm, conv, idx):
                words = state_words(pool, split)
                words = put_words(words, idx, 0, jnp.asarray(conv, jnp.float32))
                body = pack_bf16_rows(ssm).reshape(idx.shape[0], -1)
                start = CONV_GRANULES * WORDS_PER_GRANULE
                words = words.at[idx, start : start + body.shape[1]].set(body)
                return words_to_pool(words, pool)

            return on_cpu(build, pool, ssm, conv, idx)

        idx = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
        ssm, conv = self._states(48, 4)
        kwargs = _rand_inputs(49, 4) | dict(
            query_start_loc=jnp.arange(5),
            distribution=jnp.array([4, 4, 4], dtype=jnp.int32),
            seq_lens=jnp.full((4,), 9, dtype=jnp.int32),
        )
        got = self._pooled(ssm, conv, idx, kwargs, write=write_conv_first)
        want = self._tuple(ssm, conv, kwargs)
        assert not np.array_equal(np.asarray(got[2]), np.asarray(want[2]))

    def test_bf16_conv_state_is_rejected(self):
        ssm, conv = self._states(50, 1)
        kwargs = _rand_inputs(51, 1) | dict(
            query_start_loc=jnp.arange(2),
            distribution=jnp.array([1, 1, 1], dtype=jnp.int32),
            seq_lens=jnp.array([3], dtype=jnp.int32),
        )
        with pytest.raises(NotImplementedError, match="fp32 conv state"):
            self._tuple(ssm, conv.astype(jnp.bfloat16), kwargs)


def _mgr_bytes(pool, mgr, split=SPLIT):
    """Raw bytes of manager block `mgr` (all of its kernel blocks)."""
    return np.asarray(pool[mgr * split : (mgr + 1) * split].view(jnp.int16))


def _rows(inputs, start, end):
    """`inputs` restricted to batch rows [start, end)."""
    return inputs | {k: inputs[k][start:end] for k in ("qkv", "b", "a")}


@pytest.mark.tpu_test
class TestPooledPrefillCheckpoint:
    """Internal prefill checkpoints match a standalone prefix prefill."""

    # The GDN v3 package under test (tests/kernels/gdn/v3/kernel_package.py).
    kernel = V3

    NUM_MGR = 12

    @classmethod
    def _run(
        cls,
        pool,
        inputs,
        qsl,
        seq_lens,
        state_indices,
        distribution,
        ckpt=None,
        ssm_dtype=jnp.float32,
        split=SPLIT,
        **kernel_kwargs,
    ):
        extra = dict(kernel_kwargs)
        if ckpt is not None:
            extra |= dict(
                prefill_ckpt_offsets=jnp.asarray(ckpt[0], dtype=jnp.int32),
                prefill_ckpt_indices=jnp.asarray(ckpt[1], dtype=jnp.int32),
            )
        out_pool, out = cls.kernel.wrapper.fused_conv1d_gdn(
            states=_merge(jnp.copy(pool), split),
            conv_dtype=jnp.float32,
            recurrent_dtype=ssm_dtype,
            query_start_loc=jnp.asarray(qsl, dtype=jnp.int32),
            seq_lens=jnp.asarray(seq_lens, dtype=jnp.int32),
            state_indices=jnp.asarray(state_indices, dtype=jnp.int32),
            distribution=jnp.asarray(distribution, dtype=jnp.int32),
            **inputs,
            **extra,
        )
        return _split(out_pool, pool.shape), out

    def _fresh_prefix(self, pool, inputs, start, num_tokens, block, **kernel_kwargs):
        """A fresh prefill of rows [start, start + num_tokens) into `block`."""
        return self._run(
            pool,
            _rows(inputs, start, start + num_tokens),
            qsl=[0, num_tokens],
            seq_lens=[num_tokens],
            state_indices=[block],
            distribution=[0, 1, 1],
            **kernel_kwargs,
        )

    def _check_checkpoint_export(
        self,
        runs,
        state_block,
        ckpt_block,
        *,
        not_ckpt=(),
        ssm_dtype=jnp.float32,
    ):
        """Checks a checkpoint export. `runs` holds the checkpoint run, the
        run without a checkpoint and the reference run, each as (pool, out).
        The checkpoint block matches the reference byte for byte. The rest of
        the run stays within tolerance of the run without a checkpoint, a
        tolerance that covers an off-grid checkpoint row splitting the tile
        schedule."""
        (pool_ckpt, out_ckpt), (pool_plain, out_plain), (pool_split, _) = runs
        read = functools.partial(_read_states, ssm_dtype=ssm_dtype)
        np.testing.assert_array_equal(
            _mgr_bytes(pool_ckpt, ckpt_block), _mgr_bytes(pool_split, ckpt_block)
        )
        # The checkpoint is not the final state or any state in `not_ckpt`,
        # so the comparison above cannot pass by reading the wrong block.
        ckpt_ssm, _ = read(pool_ckpt, jnp.array([ckpt_block]))
        final_ssm, final_conv = read(pool_ckpt, jnp.array([state_block]))
        for other in (*not_ckpt, final_ssm):
            assert not np.allclose(
                np.asarray(ckpt_ssm, dtype=np.float32),
                np.asarray(other, dtype=np.float32),
                atol=1e-2,
            )

        tol = dict(rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(np.asarray(out_ckpt), np.asarray(out_plain), **tol)
        plain_ssm, plain_conv = read(pool_plain, jnp.array([state_block]))
        np.testing.assert_allclose(
            np.asarray(final_ssm, dtype=np.float32),
            np.asarray(plain_ssm, dtype=np.float32),
            **tol,
        )
        np.testing.assert_allclose(
            np.asarray(final_conv), np.asarray(plain_conv), rtol=2e-2, atol=2e-2
        )
        for mgr in range(self.NUM_MGR):
            if mgr not in (state_block, ckpt_block):
                np.testing.assert_array_equal(
                    _mgr_bytes(pool_ckpt, mgr),
                    _mgr_bytes(pool_plain, mgr),
                    f"block {mgr}",
                )

    @pytest.mark.parametrize(
        "ssm_dtype", [jnp.float32, jnp.bfloat16], ids=["fp32_ssm", "bf16_ssm"]
    )
    def test_checkpoint_matches_two_call_split(self, ssm_dtype):
        length, offset, state_block, ckpt_block = 192, 128, 2, 5
        pool = _garbage_pool(50, self.NUM_MGR)
        inputs = _rand_inputs(51, length)
        one_shot = dict(
            qsl=[0, length],
            seq_lens=[length],
            state_indices=[state_block],
            distribution=[0, 1, 1],
            ssm_dtype=ssm_dtype,
        )

        pool_ckpt, out_ckpt = self._run(
            pool, inputs, **one_shot, ckpt=([offset], [ckpt_block])
        )
        pool_plain, out_plain = self._run(pool, inputs, **one_shot)
        pool_split, _ = self._fresh_prefix(
            pool, inputs, 0, offset, ckpt_block, ssm_dtype=ssm_dtype
        )

        ckpt_idx = jnp.array([ckpt_block], dtype=jnp.int32)
        ssm_ckpt, conv_ckpt = _read_states(pool_ckpt, ckpt_idx, ssm_dtype=ssm_dtype)
        ssm_split, conv_split = _read_states(pool_split, ckpt_idx, ssm_dtype=ssm_dtype)
        np.testing.assert_array_equal(np.asarray(conv_ckpt), np.asarray(conv_split))
        np.testing.assert_array_equal(
            np.asarray(ssm_ckpt, dtype=np.float32),
            np.asarray(ssm_split, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            _mgr_bytes(pool_ckpt, ckpt_block), _mgr_bytes(pool_split, ckpt_block)
        )

        # The export leaves the computation alone: outputs and every other
        # block match the run without a checkpoint.
        np.testing.assert_array_equal(np.asarray(out_ckpt), np.asarray(out_plain))
        for mgr in range(self.NUM_MGR):
            if mgr != ckpt_block:
                np.testing.assert_array_equal(
                    _mgr_bytes(pool_ckpt, mgr),
                    _mgr_bytes(pool_plain, mgr),
                    f"block {mgr}",
                )

    def test_dense_states_checkpoint_matches_two_call_split(self):
        """Dense (conv, ssm) states take the same export as the pool."""
        length, offset, state_slot, ckpt_slot, num_slots = 192, 100, 1, 3, 4
        inputs = _rand_inputs(59, length)
        keys = iter(jax.random.split(jax.random.key(60), 2))
        states = (
            jax.random.normal(next(keys), (num_slots, KERNEL_SIZE - 1, DIM)),
            jax.random.normal(next(keys), (num_slots, N_V, D_K, D_V)),
        )

        def run(rows, slot, ckpt=None):
            extra = {}
            if ckpt is not None:
                extra = dict(
                    prefill_ckpt_offsets=jnp.asarray([ckpt[0]], dtype=jnp.int32),
                    prefill_ckpt_indices=jnp.asarray([ckpt[1]], dtype=jnp.int32),
                )
            return self.kernel.wrapper.fused_conv1d_gdn(
                states=jax.tree.map(jnp.copy, states),
                query_start_loc=jnp.asarray([0, rows], dtype=jnp.int32),
                seq_lens=jnp.asarray([rows], dtype=jnp.int32),
                state_indices=jnp.asarray([slot], dtype=jnp.int32),
                distribution=jnp.asarray([0, 1, 1], dtype=jnp.int32),
                **_rows(inputs, 0, rows),
                **extra,
            )

        (conv_ckpt, ssm_ckpt), _ = run(length, state_slot, (offset, ckpt_slot))
        (conv_split, ssm_split), _ = run(offset, ckpt_slot)

        np.testing.assert_array_equal(
            np.asarray(conv_ckpt[ckpt_slot]), np.asarray(conv_split[ckpt_slot])
        )
        np.testing.assert_array_equal(
            np.asarray(ssm_ckpt[ckpt_slot]), np.asarray(ssm_split[ckpt_slot])
        )
        for slot in (0, 2):
            np.testing.assert_array_equal(
                np.asarray(ssm_ckpt[slot]), np.asarray(states[1][slot])
            )

    @pytest.mark.parametrize(
        "mixed_tile_size, length, offset",
        [
            # The largest dynamic tile: the checkpoint row is mid-tile on
            # the 128-row grid of the request. Each offset is above the tile
            # size, so the reference prefill runs the same tile size.
            (128, 320, 192),
            (128, 384, 320),
            # Offsets off the grid of the default and of a smaller tile.
            (64, 192, 100),
            (32, 160, 40),
        ],
    )
    def test_checkpoint_off_the_tile_grid_matches_two_call_split(
        self, mixed_tile_size, length, offset
    ):
        """Off-grid checkpoint offsets split the tile schedule at the checkpoint
        row, matching a standalone prefix prefill byte for byte while keeping
        full-sequence outputs within numerical tolerance."""
        state_block, ckpt_block = 2, 5
        pool = _garbage_pool(57, self.NUM_MGR)
        inputs = _rand_inputs(58, length)
        one_shot = dict(
            qsl=[0, length],
            seq_lens=[length],
            state_indices=[state_block],
            distribution=[0, 1, 1],
            mixed_tile_size=mixed_tile_size,
        )

        runs = (
            self._run(pool, inputs, **one_shot, ckpt=([offset], [ckpt_block])),
            self._run(pool, inputs, **one_shot),
            self._fresh_prefix(
                pool, inputs, 0, offset, ckpt_block, mixed_tile_size=mixed_tile_size
            ),
        )
        self._check_checkpoint_export(runs, state_block, ckpt_block)

    def test_resume_from_checkpoint_continues_the_sequence(self):
        """A prefix-cache hit on the checkpoint resumes like a real split."""
        length, offset, state_block, ckpt_block, split_block = 256, 192, 3, 7, 9
        pool = _garbage_pool(52, self.NUM_MGR)
        inputs = _rand_inputs(53, length)
        tail = dict(
            qsl=[0, length - offset],
            seq_lens=[length],
            distribution=[0, 1, 1],
        )

        pool_ckpt, _ = self._run(
            pool,
            inputs,
            qsl=[0, length],
            seq_lens=[length],
            state_indices=[state_block],
            distribution=[0, 1, 1],
            ckpt=([offset], [ckpt_block]),
        )
        _, out_resumed = self._run(
            pool_ckpt,
            _rows(inputs, offset, length),
            state_indices=[ckpt_block],
            **tail,
        )

        pool_split, _ = self._fresh_prefix(pool, inputs, 0, offset, split_block)
        _, out_split = self._run(
            pool_split,
            _rows(inputs, offset, length),
            state_indices=[split_block],
            **tail,
        )
        np.testing.assert_array_equal(np.asarray(out_resumed), np.asarray(out_split))

    @pytest.mark.parametrize(
        "ssm_dtype", [jnp.float32, jnp.bfloat16], ids=["fp32_ssm", "bf16_ssm"]
    )
    @pytest.mark.parametrize(
        "prefix, length, offset",
        [
            # On the 64-row tile grid of the chunk.
            (64, 256, 128),
            # Chunked prefill at a 208-token block with 2048-token chunks: the
            # second chunk of a 2507-token prompt, and the last chunk of a
            # 6007-token one. Both checkpoint rows are off the tile grid.
            # tests/test_gdn_prefill_checkpoint.py
            # (test_chunk_plan_at_a_208_token_block) pins this chunk plan.
            (1872, 635, 624),
            (5616, 391, 208),
        ],
    )
    def test_resumed_chunk_checkpoint_matches_two_call_split(
        self, prefix, length, offset, ssm_dtype
    ):
        """A chunk that resumes from a previous chunk's state exports the
        state after its first `offset` rows, byte for byte, as a resume over
        only those rows would. A later prefix-cache hit resumes from such a
        checkpoint (test_resume_from_checkpoint_continues_the_sequence)."""
        state_block, ckpt_block = 2, 5
        keys = iter(jax.random.split(jax.random.key(61), 2))
        ssm0 = jax.random.normal(next(keys), (1, N_V, D_K, D_V)).astype(ssm_dtype)
        conv0 = jax.random.normal(next(keys), (1, KERNEL_SIZE - 1, DIM))
        write = functools.partial(_write_states, ssm_dtype=ssm_dtype)
        garbage = _garbage_pool(62, self.NUM_MGR)
        pool = write(garbage, ssm0, conv0, jnp.array([state_block]))
        inputs = _rand_inputs(63, length)
        resumed = dict(
            qsl=[0, length],
            seq_lens=[prefix + length],
            state_indices=[state_block],
            distribution=[0, 1, 1],
            ssm_dtype=ssm_dtype,
        )

        runs = (
            self._run(pool, inputs, **resumed, ckpt=([offset], [ckpt_block])),
            self._run(pool, inputs, **resumed),
            # Reference: the same initial state, resumed in the checkpoint
            # block over only the first `offset` rows.
            self._run(
                write(pool, ssm0, conv0, jnp.array([ckpt_block])),
                _rows(inputs, 0, offset),
                qsl=[0, offset],
                seq_lens=[prefix + offset],
                state_indices=[ckpt_block],
                distribution=[0, 1, 1],
                ssm_dtype=ssm_dtype,
            ),
        )
        self._check_checkpoint_export(
            runs, state_block, ckpt_block, not_ckpt=(ssm0,), ssm_dtype=ssm_dtype
        )

    def test_mixed_batch_writes_only_requested_blocks(self):
        """Verifies checkpoint export in a mixed batch where a continuation's
        pipelined state copy-in overlaps the previous row's final-state copy-out."""
        query_lens = [1, 1, 192, 128, 256, 64, 0]
        seq_lens = [9, 9, 192, 200, 256, 300, 0]
        state_indices = [1, 2, 3, 4, 5, 10, 0]
        # Row 3 names a block with offset 0 and the padded row 6 carries a
        # stale request: neither may write.
        offsets = [0, 0, 64, 0, 192, 0, 64]
        indices = [-1, -1, 6, 7, 8, -1, 9]
        distribution = [2, 6, 6]
        qsl = np.concatenate([[0], np.cumsum(query_lens)]).tolist()

        resumed = jnp.array([1, 2, 4, 10], dtype=jnp.int32)
        keys = iter(jax.random.split(jax.random.key(54), 2))
        pool = _write_states(
            _garbage_pool(55, self.NUM_MGR),
            jax.random.normal(next(keys), (4, N_V, D_K, D_V)),
            jax.random.normal(next(keys), (4, KERNEL_SIZE - 1, DIM)),
            resumed,
        )
        inputs = _rand_inputs(56, qsl[-1])
        batch = dict(
            qsl=qsl,
            seq_lens=seq_lens,
            state_indices=state_indices,
            distribution=distribution,
        )

        pool_ckpt, out_ckpt = self._run(pool, inputs, **batch, ckpt=(offsets, indices))
        pool_plain, out_plain = self._run(pool, inputs, **batch)

        np.testing.assert_array_equal(np.asarray(out_ckpt), np.asarray(out_plain))
        for mgr in range(self.NUM_MGR):
            if mgr not in (6, 8):
                np.testing.assert_array_equal(
                    _mgr_bytes(pool_ckpt, mgr),
                    _mgr_bytes(pool_plain, mgr),
                    f"block {mgr}",
                )
        for mgr in (0, 7, 9, 11):
            np.testing.assert_array_equal(
                _mgr_bytes(pool_ckpt, mgr), _mgr_bytes(pool, mgr), f"block {mgr}"
            )

        for row, ckpt_block in ((2, 6), (4, 8)):
            pool_split, _ = self._fresh_prefix(
                pool, inputs, qsl[row], offsets[row], ckpt_block
            )
            np.testing.assert_array_equal(
                _mgr_bytes(pool_ckpt, ckpt_block),
                _mgr_bytes(pool_split, ckpt_block),
                f"row {row}",
            )


@pytest.mark.tpu_test
class TestPooledCallerV3:
    # The GDN v3 package under test (tests/kernels/gdn/v3/kernel_package.py).
    kernel = V3

    def test_fp32_ssm_round_trips_through_fp8_pool(self):
        """The pool's own element type is irrelevant: the DMA moves bytes."""
        gdn_attention = pytest.importorskip("vllm_torchtpu.layers.core.gdn_attention")
        n = 4
        pool_idx = jnp.arange(1, n + 1, dtype=jnp.int32)
        dense_idx = jnp.arange(n, dtype=jnp.int32)
        recurrent = jax.random.normal(jax.random.key(41), (n, N_V, D_K, D_V))
        conv = jnp.zeros((n, KERNEL_SIZE - 1, DIM), dtype=jnp.float32)
        pool = jnp.zeros((NUM_MGR * SPLIT, KBS, 1, 4, LANES), dtype=jnp.float8_e4m3fn)
        nwords = recurrent.size // n

        def _seed(pool, recurrent, pool_idx):
            body = recurrent.reshape(n, -1).view(jnp.uint32)
            words = state_words(pool, SPLIT).at[pool_idx, 0:nwords].set(body)
            return words_to_pool(words, pool)

        pool = on_cpu(_seed, pool, recurrent, pool_idx)
        kwargs = _rand_inputs(42, n) | dict(
            query_start_loc=jnp.arange(n + 1),
            distribution=jnp.array([n, n, n], dtype=jnp.int32),
            seq_lens=jnp.full((n,), 9, dtype=jnp.int32),
        )

        conv_init, recurrent_init = conv.copy(), recurrent.copy()
        (_, dense_ssm), dense_out = self.kernel.wrapper.fused_conv1d_gdn(
            states=(conv, recurrent), state_indices=dense_idx, **kwargs
        )
        pooled = functools.partial(
            gdn_attention.run_jax_gdn_attention_pooled_local,
            kernel_module=self.kernel.wrapper_module,
            mixed_qkv=kwargs["qkv"],
            b=kwargs["b"],
            a=kwargs["a"],
            conv_weight=kwargs["conv_weight"],
            conv_bias=kwargs["conv_bias"],
            A_log=kwargs["a_log"],
            dt_bias=kwargs["dt_bias"],
            query_start_loc=kwargs["query_start_loc"],
            state_indices=pool_idx,
            distribution=kwargs["distribution"],
            seq_lens=kwargs["seq_lens"],
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D_K,
            d_v=D_V,
            kernel_size=KERNEL_SIZE,
            pool_block_tokens=SPLIT * KBS,
            seq_along_lane_pool=False,
        )
        new_pool, pooled_out = pooled(recurrent_state=pool)

        def _read(new_pool, pool_idx):
            return (
                state_words(new_pool, SPLIT)[pool_idx, 0:nwords]
                .view(jnp.float32)
                .reshape(n, N_V, D_K, D_V)
            )

        pooled_ssm = on_cpu(_read, new_pool, pool_idx)

        np.testing.assert_allclose(
            np.asarray(pooled_out), np.asarray(dense_out), rtol=5e-2, atol=5e-2
        )
        np.testing.assert_allclose(
            np.asarray(pooled_ssm), np.asarray(dense_ssm), rtol=5e-2, atol=5e-2
        )

        # A bf16 SSM cache takes the same caller path, two rows per word.
        recurrent16 = recurrent_init.astype(jnp.bfloat16)

        def _seed16(pool, recurrent16, pool_idx):
            body = pack_bf16_rows(recurrent16).reshape(n, -1)
            words = state_words(pool, SPLIT).at[pool_idx, 0 : body.shape[1]].set(body)
            return words_to_pool(words, pool)

        def _read16(new_pool, pool_idx):
            words = state_words(new_pool, SPLIT)[pool_idx, 0 : nwords // 2]
            return unpack_bf16_rows(words.reshape(n, N_V, D_K // 2, D_V))

        pool16 = on_cpu(_seed16, jnp.zeros_like(pool), recurrent16, pool_idx)
        (_, dense_ssm16), dense_out16 = self.kernel.wrapper.fused_conv1d_gdn(
            states=(conv_init, recurrent16), state_indices=dense_idx, **kwargs
        )
        new_pool16, pooled_out16 = pooled(
            recurrent_state=pool16, recurrent_state_dtype=jnp.bfloat16
        )
        pooled_ssm16 = on_cpu(_read16, new_pool16, pool_idx)

        np.testing.assert_allclose(
            np.asarray(pooled_out16, np.float32),
            np.asarray(dense_out16, np.float32),
            rtol=5e-2,
            atol=5e-2,
        )
        np.testing.assert_allclose(
            np.asarray(pooled_ssm16, np.float32),
            np.asarray(dense_ssm16, np.float32),
            rtol=5e-2,
            atol=5e-2,
        )

    def test_caller_matches_roundtrip(self):
        gdn_attention = pytest.importorskip("vllm_torchtpu.layers.core.gdn_attention")
        n = 4
        idx = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
        keys = iter(jax.random.split(jax.random.key(14), 2))
        pool = _write_states(
            _garbage_pool(15),
            jax.random.normal(next(keys), (n, N_V, D_K, D_V)),
            jax.random.normal(next(keys), (n, KERNEL_SIZE - 1, DIM)).astype(
                jnp.bfloat16
            ),
            idx,
        )
        kwargs = _rand_inputs(16, n) | dict(
            query_start_loc=jnp.arange(n + 1),
            distribution=jnp.array([n, n, n], dtype=jnp.int32),
            seq_lens=jnp.full((n,), 9, dtype=jnp.int32),
        )
        pool_rt, out_rt = _run_roundtrip(
            jnp.copy(pool), idx, kwargs, kernel=self.kernel
        )

        new_pool, out = gdn_attention.run_jax_gdn_attention_pooled_local(
            kernel_module=self.kernel.wrapper_module,
            mixed_qkv=kwargs["qkv"],
            b=kwargs["b"],
            a=kwargs["a"],
            recurrent_state=jnp.copy(pool),
            conv_weight=kwargs["conv_weight"],
            conv_bias=kwargs["conv_bias"],
            A_log=kwargs["a_log"],
            dt_bias=kwargs["dt_bias"],
            query_start_loc=kwargs["query_start_loc"],
            state_indices=idx,
            distribution=kwargs["distribution"],
            seq_lens=kwargs["seq_lens"],
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D_K,
            d_v=D_V,
            kernel_size=KERNEL_SIZE,
            pool_block_tokens=SPLIT * KBS,
            seq_along_lane_pool=False,
        )

        np.testing.assert_allclose(
            np.asarray(out), np.asarray(out_rt), rtol=1e-5, atol=1e-5
        )
        assert jnp.array_equal(new_pool.view(jnp.int16), pool_rt.view(jnp.int16))

    @pytest.mark.parametrize("page_size", [128, 256, 512])
    @pytest.mark.parametrize(
        ("num_kv_heads", "kv_packing", "head_dim", "pool_dtype"),
        [
            (1, 4, 256, jnp.float8_e4m3fn),
            (1, 2, 256, jnp.bfloat16),
            (2, 2, 256, jnp.bfloat16),
            (4, 4, 256, jnp.float8_e4m3fn),
        ],
    )
    def test_caller_matches_dense_with_native_seq_along_lane_pool(
        self, page_size, num_kv_heads, kv_packing, head_dim, pool_dtype
    ):
        gdn_attention = pytest.importorskip("vllm_torchtpu.layers.core.gdn_attention")
        n = 4
        pool_idx = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
        dense_idx = jnp.arange(n, dtype=jnp.int32)

        # A 1536-token manager block holds the state for every geometry here:
        # the smallest token row (one fp8 KV head pair, 512 B) needs
        # SSM=1024 + Conv=64 tokens.
        split = 1536 // page_size
        pool = jnp.zeros(
            (
                NUM_MGR * split,
                num_kv_heads * 2,
                head_dim // kv_packing,
                kv_packing,
                page_size,
            ),
            dtype=pool_dtype,
        )
        conv = jnp.zeros((n, KERNEL_SIZE - 1, DIM), dtype=jnp.float32)
        recurrent_f32 = jnp.zeros((n, N_V, D_K, D_V), dtype=jnp.float32)

        kwargs = _rand_inputs(17, n) | dict(
            query_start_loc=jnp.arange(n + 1),
            distribution=jnp.array([n, n, n], dtype=jnp.int32),
            seq_lens=jnp.full((n,), 9, dtype=jnp.int32),
        )
        (dense_conv, dense_ssm), dense_out = self.kernel.wrapper.fused_conv1d_gdn(
            states=(conv, recurrent_f32),
            state_indices=dense_idx,
            **kwargs,
        )

        new_pool, pooled_out = gdn_attention.run_jax_gdn_attention_pooled_local(
            kernel_module=self.kernel.wrapper_module,
            mixed_qkv=kwargs["qkv"],
            b=kwargs["b"],
            a=kwargs["a"],
            recurrent_state=pool,
            conv_weight=kwargs["conv_weight"],
            conv_bias=kwargs["conv_bias"],
            A_log=kwargs["a_log"],
            dt_bias=kwargs["dt_bias"],
            query_start_loc=kwargs["query_start_loc"],
            state_indices=pool_idx,
            distribution=kwargs["distribution"],
            seq_lens=kwargs["seq_lens"],
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D_K,
            d_v=D_V,
            kernel_size=KERNEL_SIZE,
            pool_block_tokens=split * page_size,
            seq_along_lane_pool=True,
            recurrent_state_dtype=jnp.float32,
        )
        assert new_pool.shape == pool.shape
        np.testing.assert_allclose(
            np.asarray(pooled_out), np.asarray(dense_out), rtol=1e-5, atol=1e-5
        )

        # state update by feeding next token into both dense
        kwargs2 = kwargs | dict(
            qkv=jax.random.normal(jax.random.key(18), (n, DIM)),
            b=jax.random.normal(jax.random.key(19), (n, N_V)),
            a=jax.random.normal(jax.random.key(20), (n, N_V)),
            seq_lens=jnp.full((n,), 10, dtype=jnp.int32),
        )
        (_, _), dense_out2 = self.kernel.wrapper.fused_conv1d_gdn(
            states=(dense_conv, dense_ssm),
            state_indices=dense_idx,
            **kwargs2,
        )

        new_pool2, pooled_out2 = gdn_attention.run_jax_gdn_attention_pooled_local(
            kernel_module=self.kernel.wrapper_module,
            mixed_qkv=kwargs2["qkv"],
            b=kwargs2["b"],
            a=kwargs2["a"],
            recurrent_state=new_pool,
            conv_weight=kwargs2["conv_weight"],
            conv_bias=kwargs2["conv_bias"],
            A_log=kwargs2["a_log"],
            dt_bias=kwargs2["dt_bias"],
            query_start_loc=kwargs2["query_start_loc"],
            state_indices=pool_idx,
            distribution=kwargs2["distribution"],
            seq_lens=kwargs2["seq_lens"],
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D_K,
            d_v=D_V,
            kernel_size=KERNEL_SIZE,
            pool_block_tokens=split * page_size,
            seq_along_lane_pool=True,
            recurrent_state_dtype=jnp.float32,
        )
        assert new_pool2.shape == pool.shape
        np.testing.assert_allclose(
            np.asarray(pooled_out2), np.asarray(dense_out2), rtol=1e-3, atol=1e-3
        )


# Wide value heads (d_v > 128) on the unified pool: the recurrent state stays
# row-major in the pool and compact in VMEM, and every load and store,
# including the internal prefill checkpoint export, is one DMA per state.
# Two heads, so a wrong per-head checkpoint offset shows up too.
_WIDE_N, _WIDE_D_K, _WIDE_D_V = 2, 128, 256
_WIDE_DIM = _WIDE_N * (2 * _WIDE_D_K + _WIDE_D_V)
# One 512-byte granule per bf16 pool token; the manager block (2 x 272
# tokens) holds the 512 SSM granules plus the 24 fp32 conv granules.
_WIDE_SPLIT, _WIDE_KBS, _WIDE_NUM_MGR = 2, 272, 8
_WIDE_STATE_SHAPES = dict(
    recurrent_shape=(_WIDE_N, _WIDE_D_K, _WIDE_D_V),
    conv_shape=(KERNEL_SIZE - 1, _WIDE_DIM),
)


def _wide_inputs(seed, num_tokens, *, kernel):
    rngs = iter(jax.random.split(jax.random.key(seed), 8))
    return dict(
        qkv=jax.random.normal(next(rngs), (num_tokens, _WIDE_DIM)),
        b=jax.random.normal(next(rngs), (num_tokens, _WIDE_N)),
        a=jax.random.normal(next(rngs), (num_tokens, _WIDE_N * _WIDE_D_K)),
        conv_weight=jax.random.normal(next(rngs), (_WIDE_DIM, 1, KERNEL_SIZE)),
        conv_bias=None,
        a_log=jax.random.normal(next(rngs), (_WIDE_N,)),
        dt_bias=jax.random.normal(next(rngs), (_WIDE_N, _WIDE_D_K)),
        n_kq=_WIDE_N,
        n_v=_WIDE_N,
        d_k=_WIDE_D_K,
        d_v=_WIDE_D_V,
        kernel_size=KERNEL_SIZE,
        attention_mode=kernel.config.AttentionMode.KDA,
        gate_lower_bound=-5.0,
    )


@pytest.mark.tpu_test
def test_wide_value_head_prefill_checkpoint_matches_two_call_split():
    """A wide-d_v prefill checkpoint holds the state of a prefix-only prefill,
    and exporting it changes neither the outputs nor any other block."""
    length, offset, state_block, ckpt_block = 192, 128, 2, 5
    rng = np.random.default_rng(70)
    pool = jnp.asarray(
        rng.standard_normal((_WIDE_NUM_MGR * _WIDE_SPLIT, _WIDE_KBS, 1, 2, 128)),
        dtype=jnp.bfloat16,
    )
    inputs = _wide_inputs(71, length, kernel=TestPooledPrefillCheckpoint.kernel)

    def run(rows, block, ckpt=None):
        return TestPooledPrefillCheckpoint._run(
            pool,
            _rows(inputs, 0, rows),
            qsl=[0, rows],
            seq_lens=[rows],
            state_indices=[block],
            distribution=[0, 1, 1],
            ckpt=ckpt,
            split=_WIDE_SPLIT,
        )

    pool_ckpt, out_ckpt = run(length, state_block, ([offset], [ckpt_block]))
    pool_plain, out_plain = run(length, state_block)
    pool_split, _ = run(offset, ckpt_block)

    idx = jnp.asarray([ckpt_block], dtype=jnp.int32)
    ssm_ckpt, conv_ckpt = read_states(
        pool_ckpt, idx, split=_WIDE_SPLIT, **_WIDE_STATE_SHAPES
    )
    ssm_split, conv_split = read_states(
        pool_split, idx, split=_WIDE_SPLIT, **_WIDE_STATE_SHAPES
    )
    np.testing.assert_array_equal(np.asarray(conv_ckpt), np.asarray(conv_split))
    # Both states go through store_compact_rows, so this checks the checkpoint
    # offset and block, not the conversion itself; the tolerance only allows
    # for the prefix-only call compiling a different tile.
    np.testing.assert_allclose(
        np.asarray(ssm_ckpt), np.asarray(ssm_split), rtol=1e-4, atol=1e-5
    )

    np.testing.assert_array_equal(np.asarray(out_ckpt), np.asarray(out_plain))
    for mgr in range(_WIDE_NUM_MGR):
        if mgr != ckpt_block:
            np.testing.assert_array_equal(
                _mgr_bytes(pool_ckpt, mgr, _WIDE_SPLIT),
                _mgr_bytes(pool_plain, mgr, _WIDE_SPLIT),
                f"block {mgr}",
            )


@pytest.mark.tpu_test
def test_wide_value_head_bf16_state_matches_fp32_on_bf16_values():
    """A wide bf16 pool state goes through the compact window like fp32.

    Both runs resume from the same bf16-representable states, so the bf16 run
    stores the fp32 run's state rounded to bf16 (within 1 ULP, or a tiny
    absolute error near zero, since the two dtypes may pick different tiles);
    conv state is bitwise equal and output agrees.
    """
    idx = jnp.asarray([1, 2, 3], dtype=jnp.int32)
    qsl, seq_lens, distribution = [0, 1, 2, 66], [7, 9, 96], [2, 3, 3]
    rng = np.random.default_rng(80)
    garbage = jnp.asarray(
        rng.standard_normal((_WIDE_NUM_MGR * _WIDE_SPLIT, _WIDE_KBS, 1, 2, 128)),
        dtype=jnp.bfloat16,
    )
    keys = iter(jax.random.split(jax.random.key(81), 2))
    recurrent_shape = _WIDE_STATE_SHAPES["recurrent_shape"]
    ssm = 0.1 * jax.random.normal(next(keys), (idx.shape[0], *recurrent_shape))
    ssm = ssm.astype(jnp.bfloat16)
    conv = jax.random.normal(
        next(keys), (idx.shape[0], *_WIDE_STATE_SHAPES["conv_shape"])
    )
    inputs = _wide_inputs(82, qsl[-1], kernel=TestPooledPrefillCheckpoint.kernel)

    def run(ssm_dtype):
        pool = write_states(
            garbage,
            ssm.astype(ssm_dtype),
            conv,
            idx,
            split=_WIDE_SPLIT,
            recurrent_dtype=ssm_dtype,
        )
        out_pool, out = TestPooledPrefillCheckpoint._run(
            pool,
            inputs,
            qsl=qsl,
            seq_lens=seq_lens,
            state_indices=idx,
            distribution=distribution,
            ssm_dtype=ssm_dtype,
            split=_WIDE_SPLIT,
        )
        new_ssm, new_conv = read_states(
            out_pool,
            idx,
            split=_WIDE_SPLIT,
            recurrent_dtype=ssm_dtype,
            **_WIDE_STATE_SHAPES,
        )
        return new_ssm, new_conv, out

    ssm16, conv16, out16 = run(jnp.bfloat16)
    ssm32, conv32, out32 = run(jnp.float32)

    # Per element: within 1 bf16 ULP, or a tiny absolute error near zero
    # (where one ULP is a very small step).
    ulps = np.abs(
        _bits(ssm16).astype(np.int32)
        - _bits(ssm32.astype(jnp.bfloat16)).astype(np.int32)
    )
    abs_err = np.abs(np.asarray(ssm16, np.float32) - np.asarray(ssm32, np.float32))
    assert np.all((ulps <= 1) | (abs_err <= 1e-6)), int(ulps.max())
    # The conv state does not depend on the recurrent dtype.
    np.testing.assert_array_equal(np.asarray(conv16), np.asarray(conv32))
    np.testing.assert_allclose(
        np.asarray(out16, np.float32),
        np.asarray(out32, np.float32),
        rtol=2e-2,
        atol=2e-2,
    )
