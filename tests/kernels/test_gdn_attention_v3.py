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

import dataclasses
import itertools
import sys
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import parameterized
from jax._src.state import indexing
from jax._src.state import types as state_types
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
from kernels.gdn.v3.vmem_test_utils import (
    get_vmem_declared_bytes,
    weight_refs_vmem_bytes,
)

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.gdn_pcp_fused import (
    compute_gdn as pcp_compute_gdn,
)
from vllm_torchtpu.kernels.experimental.gdn_pcp_fused import (
    config as pcp_config,
)
from vllm_torchtpu.kernels.gdn.v3 import (
    compute_gdn,
    config,
    memory_ref,
    tiling,
    wrapper,
)


def _l2_normalize(x: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    x_f32 = x.astype(jnp.float32)
    norm = jnp.sqrt(jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 / norm).astype(x.dtype)


def gdn_attention_ref(
    qkv: jnp.ndarray,
    b: jnp.ndarray,
    a: jnp.ndarray,
    states: tuple[jnp.ndarray, jnp.ndarray],
    conv_weight: jnp.ndarray,
    conv_bias: jnp.ndarray | None,
    a_log: jnp.ndarray,
    dt_bias: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    state_indices: jnp.ndarray,
    distribution: jnp.ndarray,
    seq_lens: jnp.ndarray,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """Runs reference GDN attention sequence-by-sequence in eager mode.

    Bypasses XLA ragged masking complexity required for jax.jit by slicing
    sequence chunks directly in Python loop using query_start_loc boundaries.
    """

    conv_state, recurrent_state = states
    num_tokens = qkv.shape[0]
    num_valid_seqs = int(distribution[2])

    out_mixed_qkv = jnp.zeros_like(qkv)
    new_conv_state = jnp.array(conv_state)
    new_recurrent_state = jnp.array(recurrent_state)
    output = jnp.zeros((num_tokens, n_v * d_v), dtype=qkv.dtype)

    for req_idx in range(num_valid_seqs):
        s = int(state_indices[req_idx])
        start = int(query_start_loc[req_idx])
        end = int(query_start_loc[req_idx + 1])
        query_len = end - start
        if query_len <= 0:
            continue

        has_init = bool((seq_lens[req_idx] - query_len) > 0)
        if has_init:
            c_state = new_conv_state[s]
        else:
            c_state = jnp.zeros_like(new_conv_state[s])
            new_recurrent_state = new_recurrent_state.at[s].set(
                jnp.zeros_like(new_recurrent_state[s])
            )

        # Part 1: Conv1D
        X = qkv[start:end]
        x_full = jnp.concatenate([c_state, X], axis=0)
        acc = jnp.zeros((query_len, qkv.shape[-1]), dtype=jnp.float32)
        for k in range(kernel_size):
            acc += (
                x_full[k : k + query_len].astype(jnp.float32)
                * conv_weight[:, 0, k].astype(jnp.float32)[None, :]
            )
        if conv_bias is not None:
            acc += conv_bias.astype(jnp.float32)[None, :]
        conv_out = acc.astype(qkv.dtype)
        new_conv_state = new_conv_state.at[s].set(x_full[-(kernel_size - 1) :])
        out_mixed_qkv = out_mixed_qkv.at[start:end].set(conv_out)

    out_mixed_qkv = jax.nn.silu(out_mixed_qkv)

    for req_idx in range(num_valid_seqs):
        s = int(state_indices[req_idx])
        start = int(query_start_loc[req_idx])
        end = int(query_start_loc[req_idx + 1])
        query_len = end - start
        if query_len <= 0:
            continue

        r_state = new_recurrent_state[s]
        qkv_seq = out_mixed_qkv[start:end]
        key_dim = n_kq * d_k
        q_seq = qkv_seq[:, :key_dim].reshape(query_len, n_kq, d_k)
        k_seq = qkv_seq[:, key_dim : key_dim * 2].reshape(query_len, n_kq, d_k)
        v_seq = qkv_seq[:, key_dim * 2 :].reshape(query_len, n_v, d_v)

        repeat_factor = n_v // n_kq
        if repeat_factor > 1:
            q_seq = jnp.repeat(q_seq, repeat_factor, axis=1)
            k_seq = jnp.repeat(k_seq, repeat_factor, axis=1)

        q_seq = _l2_normalize(q_seq)
        k_seq = _l2_normalize(k_seq)
        v_seq = v_seq.astype(jnp.float32)

        b_seq = b[start:end]
        a_seq = a[start:end]

        beta_seq = jax.nn.sigmoid(b_seq.astype(jnp.float32))
        g_seq = -jnp.exp(a_log.astype(jnp.float32))[None, :] * jax.nn.softplus(
            a_seq.astype(jnp.float32) + dt_bias.astype(jnp.float32)[None, :]
        )

        def step_fn(carry_state, xs):
            q_t, k_t, v_t, beta_t, g_t = xs
            q_t = q_t * (d_k**-0.5)
            exp_g = jnp.exp(g_t)

            k_state = jnp.einsum("hd, hdm -> hm", k_t, carry_state)
            v_diff = v_t - exp_g[:, None] * k_state
            v_new = beta_t[:, None] * v_diff

            q_state = jnp.einsum("hd, hdm -> hm", q_t, carry_state)
            q_k = jnp.sum(q_t * k_t, axis=-1, keepdims=True)
            out_step = exp_g[:, None] * q_state + q_k * v_new

            k_v_new = jnp.einsum("hd, hm -> hdm", k_t, v_new)
            new_state = carry_state * exp_g[:, None, None] + k_v_new

            return new_state.astype(recurrent_state.dtype), out_step.astype(qkv.dtype)

        final_r_state, out_seq = jax.lax.scan(
            step_fn, r_state, (q_seq, k_seq, v_seq, beta_seq, g_seq)
        )
        new_recurrent_state = new_recurrent_state.at[s].set(final_r_state)
        output = output.at[start:end].set(out_seq.reshape(query_len, n_v * d_v))

    return (new_conv_state, new_recurrent_state), output


def gdn_attention_spec_ref(
    qkv: jnp.ndarray,
    b: jnp.ndarray,
    a: jnp.ndarray,
    states: tuple[jnp.ndarray, jnp.ndarray],
    conv_weight: jnp.ndarray,
    conv_bias: jnp.ndarray | None,
    a_log: jnp.ndarray,
    dt_bias: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    state_indices: jnp.ndarray,
    read_offsets: jnp.ndarray,
    num_spec_seqs: int,
    seq_lens: jnp.ndarray,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """Reference for SPEC mode: per-token state checkpoints with read offsets.

    Sequence s reads its initial state from slot
    `state_indices[s] + read_offsets[s]` and writes the state after window
    position t to slot `state_indices[s] + t`.
    """
    conv_state, recurrent_state = states
    num_tokens = qkv.shape[0]
    new_conv_state = jnp.array(conv_state)
    new_recurrent_state = jnp.array(recurrent_state)
    output = jnp.zeros((num_tokens, n_v * d_v), dtype=qkv.dtype)

    for req_idx in range(num_spec_seqs):
        base = int(state_indices[req_idx])
        read_slot = base + int(read_offsets[req_idx])
        start = int(query_start_loc[req_idx])
        end = int(query_start_loc[req_idx + 1])
        query_len = end - start
        if query_len <= 0:
            continue

        has_init = bool((seq_lens[req_idx] - query_len) > 0)
        c_state = (
            conv_state[read_slot] if has_init else jnp.zeros_like(conv_state[read_slot])
        )
        r_state = (
            recurrent_state[read_slot]
            if has_init
            else jnp.zeros_like(recurrent_state[read_slot])
        )

        # Conv1D with per-token windows.
        X = qkv[start:end]
        x_full = jnp.concatenate([c_state, X], axis=0)
        acc = jnp.zeros((query_len, qkv.shape[-1]), dtype=jnp.float32)
        for k in range(kernel_size):
            acc += (
                x_full[k : k + query_len].astype(jnp.float32)
                * conv_weight[:, 0, k].astype(jnp.float32)[None, :]
            )
        if conv_bias is not None:
            acc += conv_bias.astype(jnp.float32)[None, :]
        conv_out = jax.nn.silu(acc).astype(qkv.dtype)
        for t in range(query_len):
            new_conv_state = new_conv_state.at[base + t].set(
                x_full[t + 1 : t + kernel_size]
            )

        # Recurrent GDN with per-token states.
        key_dim = n_kq * d_k
        q_seq = conv_out[:, :key_dim].reshape(query_len, n_kq, d_k)
        k_seq = conv_out[:, key_dim : key_dim * 2].reshape(query_len, n_kq, d_k)
        v_seq = conv_out[:, key_dim * 2 :].reshape(query_len, n_v, d_v)

        repeat_factor = n_v // n_kq
        if repeat_factor > 1:
            q_seq = jnp.repeat(q_seq, repeat_factor, axis=1)
            k_seq = jnp.repeat(k_seq, repeat_factor, axis=1)

        q_seq = _l2_normalize(q_seq)
        k_seq = _l2_normalize(k_seq)
        v_seq = v_seq.astype(jnp.float32)

        beta_seq = jax.nn.sigmoid(b[start:end].astype(jnp.float32))
        g_seq = -jnp.exp(a_log.astype(jnp.float32))[None, :] * jax.nn.softplus(
            a[start:end].astype(jnp.float32) + dt_bias.astype(jnp.float32)[None, :]
        )

        def step_fn(carry_state, xs):
            q_t, k_t, v_t, beta_t, g_t = xs
            q_t = q_t * (d_k**-0.5)
            exp_g = jnp.exp(g_t)

            k_state = jnp.einsum("hd, hdm -> hm", k_t, carry_state)
            v_diff = v_t - exp_g[:, None] * k_state
            v_new = beta_t[:, None] * v_diff

            q_state = jnp.einsum("hd, hdm -> hm", q_t, carry_state)
            q_k = jnp.sum(q_t * k_t, axis=-1, keepdims=True)
            out_step = exp_g[:, None] * q_state + q_k * v_new

            k_v_new = jnp.einsum("hd, hm -> hdm", k_t, v_new)
            new_state = carry_state * exp_g[:, None, None] + k_v_new
            new_state = new_state.astype(recurrent_state.dtype)

            return new_state, (out_step.astype(qkv.dtype), new_state)

        _, (out_seq, states_seq) = jax.lax.scan(
            step_fn, r_state, (q_seq, k_seq, v_seq, beta_seq, g_seq)
        )
        for t in range(query_len):
            new_recurrent_state = new_recurrent_state.at[base + t].set(states_seq[t])
        output = output.at[start:end].set(out_seq.reshape(query_len, n_v * d_v))

    return (new_conv_state, new_recurrent_state), output


class GDNAttentionTileSelectionTest(parameterized.TestCase):
    """Selects optimal (decode_tile, mixed_tile) across Qwen3.5-397B parallelisms."""

    def test_qwen3_5_397b_parallelism_tile_selection(self):
        d_k, d_v, kernel_size = 128, 128, 4
        f32 = jnp.dtype(jnp.float32)
        bf16 = jnp.dtype(jnp.bfloat16)

        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            limit_w1 = config.GDNConfig.get_vmem_limit_bytes(1)
            limit_w4 = config.GDNConfig.get_vmem_limit_bytes(4)
            mixed_limit = config.GDNConfig.get_vmem_limit_bytes()

            # (label, n_kq, n_v, b, n, w, state_dtype, expected)
            cases = [
                # TP8 + DCP=4 (n_kq=2, n_v=8, W=4 for MTP=3): warmup & verify buckets
                ("tp8_dcp4_c16_b4", 2, 8, 4, 16, 4, f32, (2, 4)),
                ("tp8_dcp4_c16_b8", 2, 8, 8, 16, 4, f32, (4, 8)),
                ("tp8_dcp4_c16_b16", 2, 8, 16, 16, 4, f32, (4, 16)),
                ("tp8_dcp4_c16_b32", 2, 8, 32, 16, 4, f32, (4, 32)),
                ("tp8_dcp4_c16_b64", 2, 8, 64, 16, 4, f32, (4, 64)),
                ("tp8_dcp4_c32_b128", 2, 8, 128, 32, 4, f32, (8, 128)),
                ("tp8_dcp4_c64_b256", 2, 8, 256, 64, 4, f32, (8, 128)),
                # TP8 + DCP=1 (n_kq=2, n_v=8, W=1 and W=4) and padded slot table
                ("tp8_dcp1_c8_mtp3_b32", 2, 8, 32, 8, 4, f32, (4, 32)),
                ("tp8_dcp1_c32_b16", 2, 8, 16, 32, 1, f32, (4, 16)),
                ("tp8_dcp1_c64_b64", 2, 8, 64, 64, 1, f32, (8, 64)),
                ("tp8_padded_n512_b64", 2, 8, 64, 512, 1, bf16, (8, 64)),
                # PCP8 + TP1 disagg prefill (n_kq=2, n_v=8, W=1)
                ("pcp8_prefill_b4096", 2, 8, 4096, 16, 1, f32, (4, 128)),
                # Qwen3.5/3.6-27B + TP2 (n_kq=8, n_v=24): 3 head groups
                ("qwen27b_tp2_c32_b32", 8, 24, 32, 32, 1, f32, (4, 32)),
                ("qwen27b_tp2_c32_b2048", 8, 24, 2048, 32, 1, f32, (4, 128)),
                # DP4 + TP2 + EP8 (n_kq=8, n_v=32, W=1 and W=4)
                ("dp4tp2_c64_b8", 8, 32, 8, 32, 1, f32, (2, 8)),
                ("dp4tp2_c64_b32", 8, 32, 32, 32, 1, f32, (4, 32)),
                ("dp4tp2_c64_b2048", 8, 32, 2048, 32, 1, f32, (4, 128)),
                ("dp4tp2_mtp3_c16_b64_f32", 8, 32, 64, 16, 4, f32, (2, 64)),
                ("dp4tp2_mtp3_c32_b128_f32", 8, 32, 128, 32, 4, f32, (2, 128)),
                ("dp4tp2_mtp3_c32_b128_bf16", 8, 32, 128, 32, 4, bf16, (4, 128)),
                # DP8 + TP1 + EP8 (n_kq=16, n_v=64, W=1 and W=4)
                ("dp8_c128_b8", 16, 64, 8, 16, 1, f32, (1, 8)),
                ("dp8_c128_b16", 16, 64, 16, 16, 1, f32, (2, 16)),
                ("dp8_c256_b32_f32", 16, 64, 32, 32, 1, f32, (2, 32)),
                ("dp8_c256_b32_bf16", 16, 64, 32, 32, 1, bf16, (2, 32)),
                ("dp8_c256_b320_f32", 16, 64, 320, 32, 1, f32, (2, 64)),
                ("dp8_mtp3_c32_b128_f32", 16, 64, 128, 32, 4, f32, (1, 64)),
                ("dp8_mtp3_c32_b128_bf16", 16, 64, 128, 32, 4, bf16, (2, 64)),
            ]
            for label, n_kq, n_v, b, n, w, state_dtype, expected in cases:
                with self.subTest(label=label):
                    dim = 2 * n_kq * d_k + n_v * d_v
                    got = tiling.get_tile_sizes(
                        batch_size=b,
                        num_seqs=n,
                        padded_batch_size=b,
                        n_kq=n_kq,
                        n_v=n_v,
                        d_k=d_k,
                        d_v=d_v,
                        kernel_size=kernel_size,
                        conv_state_dim_size=dim,
                        act_out_dtype=bf16,
                        recurrent_state_dtype=state_dtype,
                        num_lanes=128,
                        decode_vmem_limit_bytes=limit_w4 if w > 1 else limit_w1,
                        mixed_vmem_limit_bytes=mixed_limit,
                        window_size=w,
                    )
                    self.assertEqual(got, expected, msg=label)
                    _, mixed_tile = got
                    cfg = self._gdn_config(n_v, mixed_tile)
                    tri_b = min(cfg.triangular_block_size, mixed_tile)
                    self.assertEqual(mixed_tile % tri_b, 0, msg=label)

    def _gdn_config(self, n_v, chunk_size, attention_mode=None, cfg_mod=config):
        if attention_mode is None:
            attention_mode = cfg_mod.AttentionMode.GDN
        n_kq = max(1, n_v // 4)
        return cfg_mod.GDNConfig(
            mode=cfg_mod.GDNMode.PER_SEQ,
            dtypes=cfg_mod.Dtypes(
                act_in=jnp.dtype(jnp.bfloat16),
                act_out=jnp.dtype(jnp.bfloat16),
                compute=jnp.dtype(jnp.float32),
                recurrent_state=jnp.dtype(jnp.float32),
                conv_state=jnp.dtype(jnp.bfloat16),
            ),
            batch_size=chunk_size,
            dim_size=2 * n_kq * 128 + n_v * 128,
            kernel_size=4,
            tile_size=chunk_size,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            kq_head_dim=128,
            v_head_dim=128,
            attention_mode=attention_mode,
        )

    def test_triangular_block_size_divides_every_chunk(self):
        """B is a power of two dividing every mixed tile size, for any head count.

        Regression for Qwen3.5/3.6-27B at TP=2 (24 local value heads): the
        exact quotient 16 // 3 = 5 does not divide 128 (or PCP's 64), truncating
        the intra-chunk inverse and failing startup with
        "array split does not result in an equal division: rest is 1".
        Covers both `kernels/gdn/v3` and its `kernels/experimental/gdn_pcp_fused`
        fork.
        """
        from vllm_torchtpu.kernels.experimental.gdn_pcp_fused import (
            config as pcp_config,
        )

        expected_gdn = {8: 16, 16: 8, 24: 4, 32: 4, 40: 2, 48: 2, 64: 2}
        for fork_name, cfg_mod in (("v3", config), ("gdn_pcp_fused", pcp_config)):
            for n_v in (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 96, 128):
                for attention_mode in cfg_mod.AttentionMode:
                    for chunk_size in tiling.MIXED_TILE_SIZES:
                        with self.subTest(
                            fork=fork_name,
                            n_v=n_v,
                            mode=attention_mode,
                            chunk_size=chunk_size,
                        ):
                            cfg = self._gdn_config(
                                n_v, chunk_size, attention_mode, cfg_mod=cfg_mod
                            )
                            b = cfg.triangular_block_size
                            self.assertGreaterEqual(b, 2)
                            self.assertEqual(b & (b - 1), 0, f"B={b} not a power of 2")
                            effective = min(b, cfg.chunk_size)
                            self.assertEqual(cfg.chunk_size % effective, 0)
                if n_v in expected_gdn:
                    with self.subTest(
                        fork=fork_name, n_v=n_v, expected_b=expected_gdn[n_v]
                    ):
                        cfg = self._gdn_config(n_v, 128, cfg_mod=cfg_mod)
                        self.assertEqual(
                            cfg.triangular_block_size,
                            expected_gdn[n_v],
                            (fork_name, n_v),
                        )

    def test_invert_triangular_matrix_rejects_non_dividing_block(self):
        """Negative control: a block size that does not divide the chunk
        fails at the solve instead of returning a truncated inverse."""
        from vllm_torchtpu.kernels.experimental.gdn_pcp_fused import (
            compute_gdn as pcp_compute_gdn,
        )
        from vllm_torchtpu.kernels.gdn.v3 import compute_gdn, compute_kda

        t = jnp.tril(jnp.ones((2, 128, 128), dtype=jnp.float32))
        for fork_name, mod in (
            ("v3", compute_gdn),
            ("gdn_pcp_fused", pcp_compute_gdn),
        ):
            with self.subTest(fork=fork_name):
                with self.assertRaisesRegex(AssertionError, "divisible"):
                    mod.invert_triangular_matrix(t, block_size=5)
                # Divisors still work and the inverse keeps the full chunk.
                for block_size in (16, 8, 4, 2):
                    inv = mod.invert_triangular_matrix(t, block_size=block_size)
                    self.assertEqual(inv.shape, t.shape)

        with self.subTest(fork="v3_kda"):
            kda_bad_cfg = self._gdn_config(
                8, 24, attention_mode=config.AttentionMode.KDA
            )
            self.assertEqual(kda_bad_cfg.triangular_block_size, 16)
            with self.assertRaisesRegex(AssertionError, "divisible"):
                compute_kda.chunked_kda_per_seq(
                    q_large=jnp.zeros((2, 24, 128), dtype=jnp.float32),
                    k_large=jnp.zeros((2, 24, 128), dtype=jnp.float32),
                    v_large=jnp.zeros((8, 24, 128), dtype=jnp.float32),
                    gating_log=jnp.zeros((8, 24, 128), dtype=jnp.float32),
                    beta=jnp.zeros((1, 24, 8), dtype=jnp.float32),
                    state_prev=jnp.zeros((8, 128, 128), dtype=jnp.float32),
                    cfg=kda_bad_cfg,
                )
            kda_ok_cfg = self._gdn_config(
                8, 32, attention_mode=config.AttentionMode.KDA
            )
            out, state = compute_kda.chunked_kda_per_seq(
                q_large=jnp.zeros((2, 32, 128), dtype=jnp.float32),
                k_large=jnp.zeros((2, 32, 128), dtype=jnp.float32),
                v_large=jnp.zeros((8, 32, 128), dtype=jnp.float32),
                gating_log=jnp.zeros((8, 32, 128), dtype=jnp.float32),
                beta=jnp.zeros((1, 32, 8), dtype=jnp.float32),
                state_prev=jnp.zeros((8, 128, 128), dtype=jnp.float32),
                cfg=kda_ok_cfg,
            )
            self.assertEqual(out.shape, (8, 32, 128))
            self.assertEqual(state.shape, (8, 128, 128))

    def test_mixed_tile_clip_rounds_down_to_power_of_two(self):
        """Small non-power-of-two token buckets round mixed_tile_size down to a
        power of two so triangular_block_size divides the chunk on static/KDA
        paths and under explicit overrides."""
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        d_k, d_v, kernel_size = 128, 128, 4
        n_kq, n_v = 2, 8
        dim = 2 * n_kq * d_k + n_v * d_v

        with use_abstract_mesh(mesh):
            limit = config.GDNConfig.get_vmem_limit_bytes(1)
            _, mixed_override = tiling.get_tile_sizes(
                batch_size=24,
                num_seqs=1,
                padded_batch_size=24,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                conv_state_dim_size=dim,
                act_out_dtype=jnp.dtype(jnp.bfloat16),
                recurrent_state_dtype=jnp.dtype(jnp.float32),
                num_lanes=128,
                decode_vmem_limit_bytes=limit,
                mixed_vmem_limit_bytes=limit,
                mixed_tile_size=64,
            )
            self.assertEqual(mixed_override, 16)

            seen_cfgs = []

            def _fake_pallas_call(kernel_fn, *, out_shape, **_kwargs):
                seen_cfgs.append(kernel_fn.keywords["cfg"])
                out_spec, states_spec = out_shape
                return lambda *_args: (
                    jnp.zeros(out_spec.shape, dtype=out_spec.dtype),
                    states_spec,
                )

            for batch_size, expected_chunk in (
                (1, 1),
                (3, 2),
                (5, 4),
                (12, 8),
                (24, 16),
                (48, 32),
            ):
                with self.subTest(batch_size=batch_size):
                    seen_cfgs.clear()

                    with (
                        mock.patch.object(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", False),
                        mock.patch.object(wrapper.pl, "pallas_call", _fake_pallas_call),
                    ):
                        wrapper.fused_conv1d_gdn.__wrapped__(
                            qkv=jnp.zeros((batch_size, dim), dtype=jnp.bfloat16),
                            b=jnp.zeros((batch_size, n_v), dtype=jnp.bfloat16),
                            a=jnp.zeros((batch_size, n_v), dtype=jnp.bfloat16),
                            states=(
                                jnp.zeros((2, kernel_size - 1, dim), dtype=jnp.float32),
                                jnp.zeros((2, n_v, d_k, d_v), dtype=jnp.float32),
                            ),
                            conv_weight=jnp.zeros(
                                (dim, 1, kernel_size), dtype=jnp.bfloat16
                            ),
                            conv_bias=None,
                            a_log=jnp.zeros((n_v,), dtype=jnp.float32),
                            dt_bias=jnp.zeros((n_v,), dtype=jnp.float32),
                            query_start_loc=jnp.array([0, batch_size], dtype=jnp.int32),
                            state_indices=jnp.array([1], dtype=jnp.int32),
                            distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
                            seq_lens=jnp.array([batch_size], dtype=jnp.int32),
                            n_kq=n_kq,
                            n_v=n_v,
                            d_k=d_k,
                            d_v=d_v,
                            kernel_size=kernel_size,
                            prefill_only=True,
                        )
                    self.assertEqual(len(seen_cfgs), 1)
                    per_seq_cfg = seen_cfgs[0]
                    self.assertEqual(per_seq_cfg.chunk_size, expected_chunk)
                    effective_b = min(
                        per_seq_cfg.triangular_block_size, per_seq_cfg.chunk_size
                    )
                    self.assertEqual(per_seq_cfg.chunk_size % effective_b, 0)

    def test_invert_triangular_matrix_block_sizes_agree(self):
        """Every power-of-two block size inverts the same matrix identically,
        so moving 24 heads from B=5 to B=4 only changes the schedule."""
        from vllm_torchtpu.kernels.gdn.v3 import compute_gdn

        rng = jax.random.key(7)
        # Unit lower-triangular, as the chunked solve produces.
        strict = jnp.tril(jax.random.normal(rng, (3, 128, 128)) * 0.1, k=-1)
        t = strict + jnp.eye(128)[None]
        # The off-diagonal blocks are f32 dots; TPU's default matmul precision
        # rounds their inputs to bf16, which is below this test's resolution.
        with jax.default_matmul_precision("highest"):
            reference = jnp.linalg.inv(t)
            for block_size in (16, 8, 4, 2):
                with self.subTest(block_size=block_size):
                    inv = compute_gdn.invert_triangular_matrix(t, block_size=block_size)
                    np.testing.assert_allclose(inv, reference, rtol=1e-4, atol=1e-4)
                    np.testing.assert_allclose(
                        jnp.einsum("bij,bjk->bik", t, inv),
                        jnp.broadcast_to(jnp.eye(128), t.shape),
                        rtol=1e-4,
                        atol=1e-4,
                    )

    def test_tile_sizes_with_shared_state_slots_at_w1(self) -> None:
        """W=1 fp32 decode tiles stay VMEM-bounded under 3-slot (2, 2) buffering."""
        d_k, d_v, kernel_size = 128, 128, 4
        bf16 = jnp.dtype(jnp.bfloat16)
        f32 = jnp.dtype(jnp.float32)
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            limit_w1 = config.GDNConfig.get_vmem_limit_bytes(1)
            # Two state slots per sequence would pick T=8 and T=4 here.
            cases = [
                ("dp4tp2_c128_b128_f32", 8, 32, 128, 128, (4, 128)),
                ("dp8_c64_b64_f32", 16, 64, 64, 64, (2, 64)),
            ]
            for label, n_kq, n_v, b, n, expected in cases:
                with self.subTest(label=label):
                    got = tiling.get_tile_sizes(
                        batch_size=b,
                        num_seqs=n,
                        padded_batch_size=b,
                        n_kq=n_kq,
                        n_v=n_v,
                        d_k=d_k,
                        d_v=d_v,
                        kernel_size=kernel_size,
                        conv_state_dim_size=2 * n_kq * d_k + n_v * d_v,
                        act_out_dtype=bf16,
                        recurrent_state_dtype=f32,
                        num_lanes=128,
                        decode_vmem_limit_bytes=limit_w1,
                        mixed_vmem_limit_bytes=limit_w1,
                        window_size=1,
                    )
                    self.assertEqual(got, expected, msg=label)

    def test_gdn_vmem_declared_bytes_matches_create_allocs(self) -> None:
        """Verify 0 B delta between declared VMEM bytes and create_allocs."""
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            d_k = d_v = 128
            kernel_size = 4
            tpu_info = pltpu.get_tpu_info()
            num_lanes = tpu_info.num_lanes
            num_sublanes = tpu_info.num_sublanes
            f32 = jnp.dtype(jnp.float32)
            bf16 = jnp.dtype(jnp.bfloat16)
            dummy_meta = memory_ref.MetadataRef(
                num_tiles=None,
                p_id_to_s_idx=None,
                p_id_to_r_base=None,
                p_id_to_r_size=None,
                p_id_is_first_tile=None,
                p_id_is_last_tile=None,
                s_idx_has_initial_state=None,
                s_idx_to_state_indices=None,
                s_idx_to_read_offset=None,
                s_idx_to_ckpt_indices=None,
            )
            cases = [
                (mode, n_kq, n_v, tile_size, window_size)
                for mode in (config.GDNMode.BATCHED, config.GDNMode.PER_SEQ)
                for n_kq, n_v, tile_size, window_size in (
                    (2, 8, 8, 1),
                    (2, 8, 8, 4),
                    (8, 32, 4, 1),
                    (16, 64, 32, 1),
                )
                if not (mode == config.GDNMode.PER_SEQ and window_size > 1)
            ]
            for mode, n_kq, n_v, tile_size, window_size in cases:
                dim_size = 2 * n_kq * d_k + n_v * d_v
                cfg = config.GDNConfig(
                    mode=mode,
                    dtypes=config.Dtypes(
                        act_in=f32,
                        act_out=bf16,
                        compute=f32,
                        recurrent_state=f32,
                        conv_state=f32,
                    ),
                    batch_size=512,
                    dim_size=dim_size,
                    kernel_size=kernel_size,
                    tile_size=tile_size,
                    num_kq_heads=n_kq,
                    num_v_heads=n_v,
                    kq_head_dim=d_k,
                    v_head_dim=d_v,
                    attention_mode=config.AttentionMode.GDN,
                    window_size=window_size,
                )
                allocs = memory_ref.create_allocs(
                    metadata_ref=dummy_meta,
                    qkv_ref=f32,
                    b_ref=f32,
                    a_ref=f32,
                    out_ref=bf16,
                    conv_state_ref=f32,
                    recurrent_state_ref=f32,
                    cfg=cfg,
                )
                alloc_bytes = sum(
                    int(np.prod(a.window_ref.shape))
                    * jnp.dtype(a.window_ref.dtype).itemsize
                    for a in allocs
                    if a is not None and a.window_ref is not None
                )
                scratch_bytes = sum(
                    int(np.prod(s.shape)) * jnp.dtype(s.dtype).itemsize
                    for s in cfg.get_scratch_shape_dict().values()
                    if s is not None
                )
                weights_bytes = weight_refs_vmem_bytes(cfg, num_lanes, num_sublanes)
                declared = get_vmem_declared_bytes(
                    cfg,
                    conv_state_dim_size=dim_size,
                    num_lanes=num_lanes,
                    num_sublanes=num_sublanes,
                )
                self.assertEqual(declared, alloc_bytes + scratch_bytes + weights_bytes)

    def test_w1_shared_buffer_restores_bf16_decode_tiles(self) -> None:
        """W=1 (2, 2) buffering restores bf16 decode tiles and isolates slot math."""
        d_k, d_v, kernel_size = 128, 128, 4
        bf16 = jnp.dtype(jnp.bfloat16)
        f32 = jnp.dtype(jnp.float32)
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            limit_w1 = config.GDNConfig.get_vmem_limit_bytes(1)
            limit_w2 = config.GDNConfig.get_vmem_limit_bytes(2)
            limit_w4 = config.GDNConfig.get_vmem_limit_bytes(4)
            cases = [
                ("dp8_bf16_n64_w1", 16, 64, 64, 64, 1, bf16, limit_w1, (4, 64)),
                ("dp8_bf16_n256_w1", 16, 64, 256, 256, 1, bf16, limit_w1, (4, 64)),
                ("dp4tp2_bf16_n128_w1", 8, 32, 128, 128, 1, bf16, limit_w1, (8, 128)),
                ("tp8_16v_bf16_n256_w1", 4, 16, 256, 256, 1, bf16, limit_w1, (16, 128)),
                ("dp8_f32_n64_w1", 16, 64, 64, 64, 1, f32, limit_w1, (2, 64)),
                ("dp4tp2_f32_n128_w1", 8, 32, 128, 128, 1, f32, limit_w1, (4, 128)),
                ("dp8_bf16_n64_w2", 16, 64, 64, 64, 2, bf16, limit_w2, (2, 64)),
                ("dp8_bf16_n128_w4", 16, 64, 128, 128, 4, bf16, limit_w4, (2, 64)),
            ]
            for label, n_kq, n_v, b, n, w, s_dtype, d_lim, expected in cases:
                with self.subTest(label=label):
                    got = tiling.get_tile_sizes(
                        batch_size=b,
                        num_seqs=n,
                        padded_batch_size=b,
                        n_kq=n_kq,
                        n_v=n_v,
                        d_k=d_k,
                        d_v=d_v,
                        kernel_size=kernel_size,
                        conv_state_dim_size=2 * n_kq * d_k + n_v * d_v,
                        act_out_dtype=bf16,
                        recurrent_state_dtype=s_dtype,
                        num_lanes=128,
                        decode_vmem_limit_bytes=d_lim,
                        mixed_vmem_limit_bytes=limit_w1,
                        window_size=w,
                    )
                    self.assertEqual(got, expected, msg=label)

            # Itemsize-difference isolation: only recurrent state buffers scale
            # with rec_state_bytes, isolating total_state_slots_per_seq(w).
            tile_b = 2
            n_kq, n_v = 8, 32
            dim_size = 2 * n_kq * d_k + n_v * d_v
            f32_bytes = f32.itemsize
            bf16_bytes = bf16.itemsize
            for window_size in (1, 2, 4):
                with self.subTest(slot_isolation_w=window_size):
                    est_f32 = tiling.get_vmem_estimate_bytes(
                        tile_b=tile_b,
                        chunk_sz=window_size,
                        n_kq=n_kq,
                        n_v=n_v,
                        d_k=d_k,
                        d_v=d_v,
                        kernel_size=kernel_size,
                        act_out_bytes=bf16_bytes,
                        rec_state_bytes=f32_bytes,
                        num_lanes=128,
                        conv_state_dim_size=dim_size,
                        is_decode=True,
                        window_size=window_size,
                    )
                    est_bf16 = tiling.get_vmem_estimate_bytes(
                        tile_b=tile_b,
                        chunk_sz=window_size,
                        n_kq=n_kq,
                        n_v=n_v,
                        d_k=d_k,
                        d_v=d_v,
                        kernel_size=kernel_size,
                        act_out_bytes=bf16_bytes,
                        rec_state_bytes=bf16_bytes,
                        num_lanes=128,
                        conv_state_dim_size=dim_size,
                        is_decode=True,
                        window_size=window_size,
                    )
                    expected_slots = {1: 3, 2: 6, 4: 10}[window_size]
                    expected_delta = (
                        tile_b
                        * expected_slots
                        * n_v
                        * d_v
                        * d_k
                        * (f32_bytes - bf16_bytes)
                    )
                    self.assertEqual(est_f32 - est_bf16, expected_delta)

    def _assert_state_allocs_layout(
        self,
        allocs: tuple[object, ...],
        window_size: int,
        num_buffers: int,
    ) -> None:
        """Assert state BufferedRef types and window/semaphore shapes."""
        _qkv, _b, _a, conv_in, rec_in, _out, conv_out, rec_out = allocs
        if window_size == 1:
            expected_slots = 2 * num_buffers - 1
            self.assertIsNone(conv_out)
            self.assertIsNone(rec_out)
            for ref in (conv_in, rec_in):
                self.assertEqual(ref.buffer_type, pltpu.BufferType.INPUT_OUTPUT)
                self.assertEqual(ref.window_ref.shape[0], expected_slots)
                self.assertEqual(ref.sem_recvs.shape, (expected_slots,))
                self.assertEqual(ref.sem_sends.shape, (expected_slots,))
                self.assertIsInstance(ref, memory_ref.StateBufferedRef)
            return
        for in_ref, out_ref in ((conv_in, conv_out), (rec_in, rec_out)):
            self.assertIsNotNone(out_ref)
            self.assertEqual(in_ref.buffer_type, pltpu.BufferType.INPUT)
            self.assertEqual(out_ref.buffer_type, pltpu.BufferType.OUTPUT)
            self.assertEqual(in_ref.window_ref.shape[0], num_buffers)
            self.assertEqual(in_ref.window_ref.shape[2], 1)
            self.assertEqual(out_ref.window_ref.shape[0], num_buffers)
            self.assertEqual(out_ref.window_ref.shape[2], window_size)

    def _assert_declared_vmem_matches_allocs(
        self,
        cfg: config.GDNConfig,
        allocs: tuple[object, ...],
        num_lanes: int,
        num_sublanes: int,
    ) -> None:
        """Assert 0 B delta between declared VMEM bytes and create_allocs."""
        alloc_bytes = sum(
            int(np.prod(a.window_ref.shape)) * jnp.dtype(a.window_ref.dtype).itemsize
            for a in allocs
            if a is not None and a.window_ref is not None
        )
        scratch_bytes = sum(
            int(np.prod(s.shape)) * jnp.dtype(s.dtype).itemsize
            for s in cfg.get_scratch_shape_dict().values()
            if s is not None
        )
        weights_bytes = weight_refs_vmem_bytes(cfg, num_lanes, num_sublanes)
        declared = get_vmem_declared_bytes(
            cfg,
            conv_state_dim_size=cfg.dim_size,
            num_lanes=num_lanes,
            num_sublanes=num_sublanes,
        )
        self.assertEqual(declared, alloc_bytes + scratch_bytes + weights_bytes)

    def test_create_allocs_layout_grid_across_window_sizes(self) -> None:
        """Verify W==1 shared INPUT_OUTPUT refs, W>=2 split refs, and 0 B VMEM delta."""
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        f32 = jnp.dtype(jnp.float32)
        bf16 = jnp.dtype(jnp.bfloat16)
        d_k = d_v = 128
        kernel_size = 4
        dummy_meta = memory_ref.MetadataRef(
            num_tiles=None,
            p_id_to_s_idx=None,
            p_id_to_r_base=None,
            p_id_to_r_size=None,
            p_id_is_first_tile=None,
            p_id_is_last_tile=None,
            s_idx_has_initial_state=None,
            s_idx_to_state_indices=None,
            s_idx_to_read_offset=None,
            s_idx_to_ckpt_indices=None,
        )
        grid = [
            (mode, window_size, attn_mode, num_buffers)
            for mode, window_size, attn_mode, num_buffers in itertools.product(
                (config.GDNMode.BATCHED, config.GDNMode.PER_SEQ),
                (1, 2, 4),
                (config.AttentionMode.GDN, config.AttentionMode.KDA),
                (2, 3),
            )
            if not (mode == config.GDNMode.PER_SEQ and window_size > 1)
        ]
        with use_abstract_mesh(mesh):
            tpu_info = pltpu.get_tpu_info()
            num_lanes = tpu_info.num_lanes
            num_sublanes = tpu_info.num_sublanes
            for mode, window_size, attn_mode, num_buffers in grid:
                n_kq = 4
                n_v = 4 if attn_mode == config.AttentionMode.KDA else 8
                dim_size = 2 * n_kq * d_k + n_v * d_v
                cfg = config.GDNConfig(
                    mode=mode,
                    dtypes=config.Dtypes(
                        act_in=f32,
                        act_out=bf16,
                        compute=f32,
                        recurrent_state=bf16,
                        conv_state=f32,
                    ),
                    batch_size=64,
                    dim_size=dim_size,
                    kernel_size=kernel_size,
                    tile_size=4,
                    num_kq_heads=n_kq,
                    num_v_heads=n_v,
                    kq_head_dim=d_k,
                    v_head_dim=d_v,
                    num_buffers=num_buffers,
                    attention_mode=attn_mode,
                    window_size=window_size,
                )
                with self.subTest(
                    mode=mode, w=window_size, attn=attn_mode, num_buffers=num_buffers
                ):
                    allocs = memory_ref.create_allocs(
                        metadata_ref=dummy_meta,
                        qkv_ref=f32,
                        b_ref=f32,
                        a_ref=f32,
                        out_ref=bf16,
                        conv_state_ref=f32,
                        recurrent_state_ref=bf16,
                        cfg=cfg,
                    )
                    self._assert_state_allocs_layout(allocs, window_size, num_buffers)
                    self._assert_declared_vmem_matches_allocs(
                        cfg, allocs, num_lanes, num_sublanes
                    )

        for window_size, nb in itertools.product((1, 2, 4), (1, 2, 3)):
            expected = (2 * nb - 1) if window_size == 1 else nb * (1 + window_size)
            self.assertEqual(
                tiling.total_state_slots_per_seq(window_size, nb),
                expected,
                msg=f"w={window_size}, nb={nb}",
            )
        with self.assertRaises(ValueError):
            tiling.total_state_slots_per_seq(0, 2)
        with self.assertRaises(ValueError):
            tiling.total_state_slots_per_seq(1, 0)

    def test_static_decode_tile_clamp_at_w1_and_w4(self) -> None:
        """Verify default-off static clamp uses 3 slots at W=1 and keeps W>=2."""
        d_k = d_v = 128
        kernel_size = 4
        default_tile = 4
        bf16 = jnp.dtype(jnp.bfloat16)
        f32 = jnp.dtype(jnp.float32)
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            # Trace the real default-off wrapper path for DP8 bf16 W=1:
            # 3-slot (2, 2) buffering clamps decode_tile_size=4 -> 3 (was 2).
            n_kq_dp8, n_v_dp8 = 16, 64
            dim_dp8 = 2 * n_kq_dp8 * d_k + n_v_dp8 * d_v
            num_seqs_dp8 = 16
            traced_args = (
                jax.ShapeDtypeStruct((num_seqs_dp8, dim_dp8), bf16),
                jax.ShapeDtypeStruct((num_seqs_dp8, n_v_dp8), bf16),
                jax.ShapeDtypeStruct((num_seqs_dp8, n_v_dp8), bf16),
                (
                    jax.ShapeDtypeStruct((num_seqs_dp8, kernel_size - 1, dim_dp8), f32),
                    jax.ShapeDtypeStruct((num_seqs_dp8, n_v_dp8, d_k, d_v), bf16),
                ),
                jax.ShapeDtypeStruct((dim_dp8, 1, kernel_size), bf16),
                jax.ShapeDtypeStruct((n_v_dp8,), f32),
                jax.ShapeDtypeStruct((n_v_dp8,), f32),
                jax.ShapeDtypeStruct((num_seqs_dp8 + 1,), jnp.int32),
                jax.ShapeDtypeStruct((num_seqs_dp8,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
                jax.ShapeDtypeStruct((num_seqs_dp8,), jnp.int32),
            )

            def _trace_dp8_static(
                inputs: tuple[jax.Array | tuple[jax.Array, jax.Array], ...],
            ) -> tuple[jax.Array | tuple[jax.Array, jax.Array], jax.Array]:
                """Invoke fused_conv1d_gdn.__wrapped__ on DP8 bf16 W=1."""
                (
                    qkv,
                    b,
                    a,
                    states,
                    conv_weight,
                    a_log,
                    dt_bias,
                    query_start_loc,
                    state_indices,
                    distribution,
                    seq_lens,
                ) = inputs
                return wrapper.fused_conv1d_gdn.__wrapped__(
                    qkv=qkv,
                    b=b,
                    a=a,
                    states=states,
                    conv_weight=conv_weight,
                    conv_bias=None,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    query_start_loc=query_start_loc,
                    state_indices=state_indices,
                    distribution=distribution,
                    seq_lens=seq_lens,
                    n_kq=n_kq_dp8,
                    n_v=n_v_dp8,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    decode_tile_size=default_tile,
                    batched_only=True,
                    recurrent_dtype=bf16,
                )

            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", False)
                traced = jax.make_jaxpr(_trace_dp8_static)(traced_args)
            kernel_names = [
                eqn.params["name"]
                for eqn in traced.jaxpr.eqns
                if "pallas" in eqn.primitive.name
            ]
            self.assertEqual(kernel_names, ["fused_conv1d_gdn_batched_b3_c1"])

            # Direct rule-over-grid check on tiling.clamp_static_decode_tile_size.
            limits = {w: config.GDNConfig.get_vmem_limit_bytes(w) for w in (1, 2, 4)}
            expected_map = {
                ("dp8", bf16, 1): 3,
                ("dp8", bf16, 2): 2,
                ("dp8", bf16, 4): 1,
                ("dp8", f32, 1): 2,
                ("dp8", f32, 2): 1,
                ("dp8", f32, 4): 1,
                ("dp4tp2", bf16, 1): 4,
                ("dp4tp2", bf16, 2): 4,
                ("dp4tp2", bf16, 4): 2,
                ("dp4tp2", f32, 1): 4,
                ("dp4tp2", f32, 2): 2,
                ("dp4tp2", f32, 4): 1,
                ("tp8_16v", bf16, 1): 4,
                ("tp8_16v", bf16, 2): 4,
                ("tp8_16v", bf16, 4): 4,
                ("tp8_16v", f32, 1): 4,
                ("tp8_16v", f32, 2): 4,
                ("tp8_16v", f32, 4): 2,
            }
            topologies = (
                ("dp8", 16, 64),
                ("dp4tp2", 8, 32),
                ("tp8_16v", 4, 16),
            )
            for (topo, n_kq, n_v), s_dtype, w in itertools.product(
                topologies, (bf16, f32), (1, 2, 4)
            ):
                dim_size = 2 * n_kq * d_k + n_v * d_v
                spec = tiling.VmemTileSpec(
                    tile_b=default_tile,
                    chunk_sz=w,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    act_out_bytes=bf16.itemsize,
                    rec_state_bytes=s_dtype.itemsize,
                    num_lanes=128,
                    conv_state_dim_size=dim_size,
                    is_decode=True,
                    window_size=w,
                )
                got = tiling.clamp_static_decode_tile_size(
                    spec=spec,
                    decode_vmem_limit_bytes=limits[w],
                )
                self.assertEqual(
                    got,
                    expected_map[(topo, s_dtype, w)],
                    msg=f"{topo} {s_dtype} W={w}",
                )
            self._assert_static_clamp_edge_cases(limits[1])

    def _assert_static_clamp_edge_cases(self, limit_w1: int) -> None:
        """Verify num_buffers, act_out_bytes, kernel_size=1, and KDA clamp edges."""
        dp8_spec = tiling.VmemTileSpec(
            tile_b=4,
            chunk_sz=1,
            n_kq=16,
            n_v=64,
            d_k=128,
            d_v=128,
            kernel_size=4,
            act_out_bytes=2,
            rec_state_bytes=2,
            num_lanes=128,
            conv_state_dim_size=2 * 16 * 128 + 64 * 128,
            is_decode=True,
            window_size=1,
            num_buffers=2,
        )
        # (a) num_buffers=3 (5 slots/seq) clamps DP8 bf16 W=1 from 4->2 vs 3 at nb=2.
        self.assertEqual(tiling.clamp_static_decode_tile_size(dp8_spec, limit_w1), 3)
        self.assertEqual(
            tiling.clamp_static_decode_tile_size(
                dataclasses.replace(dp8_spec, num_buffers=3), limit_w1
            ),
            2,
        )
        # (b) act_out_bytes=4 (f32) clamps tight limit 2->1 vs act_out_bytes=2 (bf16).
        tight_act_out_limit = 27_467_776
        self.assertEqual(
            tiling.clamp_static_decode_tile_size(dp8_spec, tight_act_out_limit), 2
        )
        self.assertEqual(
            tiling.clamp_static_decode_tile_size(
                dataclasses.replace(dp8_spec, act_out_bytes=4), tight_act_out_limit
            ),
            1,
        )
        # (c) kernel_size=1 has 0 conv-state bytes and never subtracts below 0.
        dp8_k1 = dataclasses.replace(dp8_spec, kernel_size=1)
        self.assertEqual(tiling.clamp_static_decode_tile_size(dp8_k1, limit_w1), 4)
        tight_k1_floor = 25_698_302
        self.assertEqual(
            tiling.clamp_static_decode_tile_size(dp8_k1, tight_k1_floor), 1
        )
        self.assertEqual(
            tiling.clamp_static_decode_tile_size(
                dataclasses.replace(dp8_spec, kernel_size=0), tight_k1_floor
            ),
            1,
        )
        # (d) KDA's per-channel gate width clamps 2->1 where GDN fits T=2.
        kda_gdn_base = tiling.VmemTileSpec(
            tile_b=4,
            chunk_sz=1,
            n_kq=8,
            n_v=32,
            d_k=128,
            d_v=128,
            kernel_size=4,
            act_out_bytes=2,
            rec_state_bytes=2,
            num_lanes=128,
            conv_state_dim_size=2 * 8 * 128 + 32 * 128,
            is_decode=True,
            window_size=1,
            attention_mode=config.AttentionMode.GDN,
        )
        tight_kda_limit = 13_737_984
        self.assertEqual(
            tiling.clamp_static_decode_tile_size(kda_gdn_base, tight_kda_limit), 2
        )
        self.assertEqual(
            tiling.clamp_static_decode_tile_size(
                dataclasses.replace(
                    kda_gdn_base, attention_mode=config.AttentionMode.KDA
                ),
                tight_kda_limit,
            ),
            1,
        )


class GDNStatePipelineRaceTest(parameterized.TestCase):
    """CPU interpret-mode checks of the state DMA pipeline."""

    def test_state_pipeline_has_no_dma_race(self) -> None:
        """Pallas interpret-mode vector-clock detector finds zero DMA races."""
        n_kq, n_v, d_k, d_v, kernel_size = 1, 2, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        # 8 decode sequences, then 4 one-token prefill sequences (one PER_SEQ tile
        # each), so both kernels wrap all 3 slots and reuse slot 0 on step 3.
        num_decode = 8
        num_prefill = 4
        num_seqs = num_decode + num_prefill
        # 4 pipeline steps (p_id=0..3): step 3 reuses step 0's slot under 3-slot
        # (2, 2) buffering.
        decode_tile = 2

        rngs = iter(jax.random.split(jax.random.key(0), 9))
        qkv = jax.random.normal(next(rngs), (num_seqs, dim), dtype=jnp.bfloat16)
        b = jax.random.normal(next(rngs), (num_seqs, n_v), dtype=jnp.bfloat16)
        a = jax.random.normal(next(rngs), (num_seqs, n_v), dtype=jnp.bfloat16)
        conv_w = jax.random.normal(
            next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
        )
        conv_b = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
        a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        init_conv = jax.random.normal(
            next(rngs), (num_seqs, kernel_size - 1, dim), dtype=jnp.float32
        )
        init_rec = jax.random.normal(
            next(rngs), (num_seqs, n_v, d_k, d_v), dtype=jnp.float32
        )

        q_loc = jnp.arange(num_seqs + 1, dtype=jnp.int32)
        state_indices = jnp.arange(num_seqs, dtype=jnp.int32)
        distribution = jnp.array([num_decode, num_seqs, num_seqs], dtype=jnp.int32)
        seq_lens = jnp.full((num_seqs,), 11, dtype=jnp.int32)

        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        pltpu.reset_tpu_interpret_mode_state()
        try:
            with (
                use_abstract_mesh(mesh),
                pytest.MonkeyPatch.context() as mp,
                pltpu.force_tpu_interpret_mode(
                    pltpu.InterpretParams(
                        detect_races=True,
                        on_race="raise",
                        dma_execution_mode="eager",
                        skip_floating_point_ops=False,
                        vector_clock_size=128,
                    )
                ),
            ):
                self._patch_interpret_runtime(mp)
                (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
                    qkv=qkv,
                    b=b,
                    a=a,
                    states=(init_conv, init_rec),
                    conv_weight=conv_w,
                    conv_bias=conv_b,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    query_start_loc=q_loc,
                    state_indices=state_indices,
                    distribution=distribution,
                    seq_lens=seq_lens,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    decode_tile_size=decode_tile,
                    # CPU interpret mode does not support ref.reshape on the C > 1
                    # chunked prefill path; each 1-token prefill is one tile at C = 1.
                    mixed_tile_size=1,
                )
                jax.block_until_ready((conv_out, rec_out, out))
            self.assertEqual(out.shape, (num_seqs, n_v * d_v))
            self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
            self.assertTrue(bool(jnp.all(jnp.isfinite(conv_out))))
            self.assertTrue(bool(jnp.all(jnp.isfinite(rec_out))))
        finally:
            pltpu.reset_tpu_interpret_mode_state()

    @staticmethod
    def _compose_ranges(
        base: tuple[slice | int, ...],
        sub: tuple[slice | int, ...],
    ) -> tuple[slice | int, ...]:
        """Compose two normalized tuples of int/slice indices without private APIs."""
        if not base:
            return sub
        out: list[slice | int] = []
        sub_iter = iter(sub)
        for elem in base:
            if isinstance(elem, int):
                out.append(elem)
                continue
            step = 1 if elem.step is None else elem.step
            start = 0 if elem.start is None else elem.start
            nxt = next(sub_iter)
            if isinstance(nxt, slice):
                n_step = 1 if nxt.step is None else nxt.step
                n_start = 0 if nxt.start is None else nxt.start
                out.append(
                    slice(
                        start + n_start * step,
                        start + nxt.stop * step,
                        step * n_step,
                    )
                )
            else:
                out.append(start + nxt * step)
        out.extend(sub_iter)
        return tuple(out)

    @staticmethod
    def _build_prefill_ckpt_race_fixture() -> dict[str, object]:
        """Build decode + prefill-checkpoint inputs and eager CPU references."""
        n_kq, n_v, d_k, d_v, kernel_size = 1, 2, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        num_decode, num_prefill = 8, 4
        num_seqs = num_decode + num_prefill
        num_blocks = num_seqs + 3
        query_lens = [1] * num_decode + [2] * num_prefill
        total_tokens = sum(query_lens)

        rngs = iter(jax.random.split(jax.random.key(17), 9))
        qkv = jax.random.normal(next(rngs), (total_tokens, dim), dtype=jnp.bfloat16)
        b = jax.random.normal(next(rngs), (total_tokens, n_v), dtype=jnp.bfloat16)
        a = jax.random.normal(next(rngs), (total_tokens, n_v), dtype=jnp.bfloat16)
        conv_w = jax.random.normal(
            next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
        )
        conv_b = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
        a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        init_conv = jax.random.normal(
            next(rngs), (num_blocks, kernel_size - 1, dim), dtype=jnp.float32
        )
        init_rec = jax.random.normal(
            next(rngs), (num_blocks, n_v, d_k, d_v), dtype=jnp.float32
        )
        q_loc = jnp.asarray(np.concatenate([[0], np.cumsum(query_lens)]), jnp.int32)
        state_indices = jnp.arange(num_seqs, dtype=jnp.int32)
        distribution = jnp.array([num_decode, num_seqs, num_seqs], dtype=jnp.int32)
        seq_lens = jnp.full((num_seqs,), 12, dtype=jnp.int32)
        common = {
            "states": (init_conv, init_rec),
            "conv_weight": conv_w,
            "conv_bias": conv_b,
            "a_log": a_log,
            "dt_bias": dt_bias,
            "state_indices": state_indices,
            "distribution": distribution,
            "seq_lens": seq_lens,
            "n_kq": n_kq,
            "n_v": n_v,
            "d_k": d_k,
            "d_v": d_v,
            "kernel_size": kernel_size,
        }
        (conv_ref, rec_ref), out_ref = gdn_attention_ref(
            qkv=qkv, b=b, a=a, query_start_loc=q_loc, **common
        )
        ckpt_tok_idx = jnp.array(
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14], dtype=jnp.int32
        )
        (ckpt_conv_ref, ckpt_rec_ref), _ = gdn_attention_ref(
            qkv=qkv[ckpt_tok_idx],
            b=b[ckpt_tok_idx],
            a=a[ckpt_tok_idx],
            query_start_loc=jnp.arange(num_seqs + 1, dtype=jnp.int32),
            **common,
        )
        return {
            "num_seqs": num_seqs,
            "sentinel_conv": np.asarray(init_conv[14]),
            "sentinel_rec": np.asarray(init_rec[14]),
            "conv_ref": conv_ref,
            "rec_ref": rec_ref,
            "out_ref": out_ref,
            "ckpt_conv_ref": ckpt_conv_ref,
            "ckpt_rec_ref": ckpt_rec_ref,
            "kernel_kwargs": {
                **common,
                "qkv": qkv,
                "b": b,
                "a": a,
                "query_start_loc": q_loc,
                "decode_tile_size": 2,
                "mixed_tile_size": 1,
                "prefill_ckpt_offsets": jnp.array([0] * 8 + [1, 1, 0, 0], jnp.int32),
                "prefill_ckpt_indices": jnp.array(
                    [-1] * 8 + [12, 13, -1, -1], jnp.int32
                ),
            },
        }

    @staticmethod
    def _is_empty_range(rnge: tuple[slice | int, ...]) -> bool:
        """Return True when any axis slice has zero length (0-byte DMA)."""
        return any(
            isinstance(r, slice)
            and r.start is not None
            and r.stop is not None
            and r.start >= r.stop
            for r in rnge
        )

    @classmethod
    def _resolve_granule_range(
        cls,
        orig_to_range: object,
        transforms: tuple[object, ...],
    ) -> tuple[slice | int, ...]:
        """Resolve granule_view bitcast/reshape transforms on lead axes."""
        ret: tuple[slice | int, ...] = ()
        viewed = False
        for transform in transforms:
            if isinstance(transform, indexing.NDIndexer):
                idx = orig_to_range((transform,))
                if viewed:
                    full = tuple(slice(0, d, 1) for d in transform.shape[-3:])
                    assert idx[-3:] == full, f"partial-state ref: {idx}"
                    idx = idx[:-3]
                ret = cls._compose_ranges(ret, idx)
            elif isinstance(
                transform,
                (state_types.BitcastTransform, state_types.ReshapeTransform),
            ):
                if not viewed:
                    ret, viewed = ret[:-3], True
            else:
                msg = f"unsupported ref transform: {transform}"
                raise NotImplementedError(msg)
        return ret

    @classmethod
    def _patch_interpret_runtime(cls, mp: pytest.MonkeyPatch) -> None:
        """Install interpret-mode patches for granule_view and 0-byte DMAs."""
        mosaic_interpret = sys.modules[pltpu.reset_tpu_interpret_mode_state.__module__]
        interpret_utils = mosaic_interpret.interpret_utils
        shared_memory = sys.modules[f"{mosaic_interpret.__package__}.shared_memory"]
        race_mod = sys.modules[f"{mosaic_interpret.__package__}.race_detection_state"]
        orig_to_range = interpret_utils.to_range
        orig_store = shared_memory.SharedMemory.store_buffer_content
        orig_check_write = race_mod.RaceDetectionState.check_write
        orig_check_read = race_mod.RaceDetectionState.check_read

        def _store_buffer_content(
            buf_self: object,
            key: object,
            rnge: object,
            value: np.ndarray,
            *args: object,
            **kwargs: object,
        ) -> object:
            """View equal-width bitcast DMA payloads as destination buffer dtype."""
            buff_dtype = buf_self.mem[key].dtype
            assert value.itemsize == buff_dtype.itemsize, (value.dtype, buff_dtype)
            return orig_store(
                buf_self, key, rnge, value.view(buff_dtype), *args, **kwargs
            )

        def _wrap_race_check(orig_fn: object) -> object:
            """Skip JAX interpret race checks on 0-byte empty DMA slices."""

            def _checked(
                state_self: object,
                thread: object,
                clock: object,
                buffer_key: object,
                rnge: tuple[slice | int, ...],
                *args: object,
                **kwargs: object,
            ) -> None:
                """Delegate to `orig_fn` only when the DMA range is non-empty."""
                if cls._is_empty_range(rnge):
                    return
                orig_fn(state_self, thread, clock, buffer_key, rnge, *args, **kwargs)

            return _checked

        mp.setattr(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", False)
        mp.setattr(
            interpret_utils,
            "to_range",
            lambda transforms: cls._resolve_granule_range(orig_to_range, transforms),
        )
        mp.setattr(
            shared_memory.SharedMemory,
            "store_buffer_content",
            _store_buffer_content,
        )
        mp.setattr(
            race_mod.RaceDetectionState,
            "check_write",
            _wrap_race_check(orig_check_write),
        )
        mp.setattr(
            race_mod.RaceDetectionState,
            "check_read",
            _wrap_race_check(orig_check_read),
        )

    def test_state_pipeline_has_no_dma_race_with_prefill_checkpoints(
        self,
    ) -> None:
        """Verify 0 DMA races and parity across decode and prefill checkpoints."""
        fixture = self._build_prefill_ckpt_race_fixture()
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        pltpu.reset_tpu_interpret_mode_state()
        try:
            with (
                use_abstract_mesh(mesh),
                pytest.MonkeyPatch.context() as mp,
                pltpu.force_tpu_interpret_mode(
                    pltpu.InterpretParams(
                        detect_races=True,
                        on_race="raise",
                        dma_execution_mode="eager",
                        skip_floating_point_ops=False,
                        vector_clock_size=128,
                    )
                ),
            ):
                self._patch_interpret_runtime(mp)
                (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
                    **fixture["kernel_kwargs"]
                )
                jax.block_until_ready((conv_out, rec_out, out))
        finally:
            pltpu.reset_tpu_interpret_mode_state()

        num_seqs = fixture["num_seqs"]
        np.testing.assert_allclose(out, fixture["out_ref"], rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(
            conv_out[:num_seqs], fixture["conv_ref"][:num_seqs], rtol=2e-2, atol=2e-2
        )
        np.testing.assert_allclose(
            rec_out[:num_seqs], fixture["rec_ref"][:num_seqs], rtol=2e-2, atol=2e-2
        )
        np.testing.assert_allclose(
            conv_out[12:14], fixture["ckpt_conv_ref"][8:10], rtol=2e-2, atol=2e-2
        )
        np.testing.assert_allclose(
            rec_out[12:14], fixture["ckpt_rec_ref"][8:10], rtol=2e-2, atol=2e-2
        )
        np.testing.assert_array_equal(conv_out[14], fixture["sentinel_conv"])
        np.testing.assert_array_equal(rec_out[14], fixture["sentinel_rec"])


class GDNL2NormTest(parameterized.TestCase):
    def test_l2_norm_bf16_accumulates_in_fp32(self):
        x = (jax.random.normal(jax.random.key(0), (32, 256)) * 5.0).astype(jnp.bfloat16)
        out = compute_gdn.l2_norm(x)
        ref = compute_gdn.l2_norm(x.astype(jnp.float32))
        self.assertEqual(out.dtype, jnp.bfloat16)
        np.testing.assert_array_equal(out, ref.astype(jnp.bfloat16))


class GDNRecurrentDecodeFusionTest(parameterized.TestCase):
    """CPU checks for fused [k, q] recurrent GDN contractions."""

    @staticmethod
    def _per_seq_token_loop_oracle(
        qkv: tuple[jax.Array, jax.Array, jax.Array],
        gates: tuple[jax.Array, jax.Array],
        state: jax.Array,
        cfgs: config.GDNConfig,
    ) -> tuple[jax.Array, jax.Array]:
        """Run un-fused per-sequence 2-dot reference recurrence."""
        q_seq, k_seq, v_seq = qkv
        gating_seq, beta_seq = gates
        out_list = []
        state_list = []
        for c_idx in range(cfgs.chunk_size):
            q_curr = jnp.repeat(q_seq[:, c_idx], cfgs.v_per_kq_head, axis=0)
            k_curr = jnp.repeat(k_seq[:, c_idx], cfgs.v_per_kq_head, axis=0)
            v_curr = v_seq[:, c_idx]
            k_curr_t = compute_gdn.fused_transpose_broadcast(
                k_curr, src_dim=2, dst_dim=1
            )
            beta_curr = beta_seq[:, c_idx]
            gating_curr = gating_seq[:, c_idx]

            state_updated = state * gating_curr
            v_updated = jax.lax.dot(
                k_curr,
                state_updated,
                dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            ).astype(cfgs.dtypes.compute)
            v_new = beta_curr * (v_curr - v_updated)
            state = state_updated + k_curr_t * v_new
            out = jax.lax.dot(
                q_curr,
                state,
                dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            ).astype(cfgs.dtypes.compute)
            out_list.append(out[:, 0, :])
            if c_idx >= cfgs.chunk_size - cfgs.window_size:
                state_list.append(state)
        return jnp.stack(out_list, axis=0), jnp.stack(state_list, axis=0)

    @classmethod
    def _run_per_seq_reference(
        cls,
        inputs: dict[str, jax.Array],
        cfg: config.GDNConfig,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute per-sequence 2-dot reference outputs and checkpoints."""
        compute_dtype = cfg.dtypes.compute
        mask_dtype = compute_gdn.get_mask_dtype(compute_dtype)
        iota = jax.lax.broadcasted_iota(
            mask_dtype, (cfg.seq_tile_size, 1, cfg.chunk_size, 1, 1), 2
        )
        mask = iota < inputs["real_sizes"].reshape(-1, 1, 1, 1, 1).astype(mask_dtype)
        q_masked = compute_gdn.l2_norm(
            jnp.where(mask, inputs["q_compact"].astype(compute_dtype), 0)
        ) * (cfg.kq_head_dim**-0.5)
        k_masked = compute_gdn.l2_norm(
            jnp.where(mask, inputs["k_compact"].astype(compute_dtype), 0)
        )
        v_masked = jnp.where(mask, inputs["v_compact"].astype(compute_dtype), 0)
        beta_ref = compute_gdn.fused_transpose_broadcast(
            jnp.where(
                mask, jax.nn.sigmoid(inputs["b_compact"].astype(compute_dtype)), 0
            ),
            src_dim=4,
            dst_dim=1,
        )[:, : cfg.num_v_heads]
        a_log_view = inputs["a_log"].reshape(1, 1, 1, 1, -1).astype(compute_dtype)
        dt_bias_view = inputs["dt_bias"].reshape(1, 1, 1, 1, -1).astype(compute_dtype)
        gating_ref = compute_gdn.fused_transpose_broadcast(
            jnp.exp(
                jnp.where(
                    mask,
                    -jnp.exp(a_log_view)
                    * jax.nn.softplus(
                        inputs["a_compact"].astype(compute_dtype) + dt_bias_view
                    ),
                    0,
                )
            ),
            src_dim=4,
            dst_dim=1,
        )[:, : cfg.num_v_heads]
        ref_outs, ref_states = [], []
        for seq_idx in range(cfg.seq_tile_size):
            out_seq, state_seq = cls._per_seq_token_loop_oracle(
                (q_masked[seq_idx], k_masked[seq_idx], v_masked[seq_idx]),
                (gating_ref[seq_idx], beta_ref[seq_idx]),
                inputs["state_prev"][seq_idx],
                cfg,
            )
            ref_outs.append(out_seq)
            ref_states.append(state_seq)
        return jnp.stack(ref_outs, axis=0), jnp.stack(ref_states, axis=0)

    def test_recurrent_gdn_fused_qk_decode_contraction(self):
        """Decode recurrence fuses [k, q] state contractions into one dot_general."""
        seq_tile = 4
        n_kq, n_v, d_k, d_v = 2, 8, 128, 128
        dim = 2 * n_kq * d_k + n_v * d_v
        dtypes = config.Dtypes(
            act_in=jnp.dtype(jnp.float32),
            act_out=jnp.dtype(jnp.bfloat16),
            compute=jnp.dtype(jnp.float32),
            recurrent_state=jnp.dtype(jnp.float32),
            conv_state=jnp.dtype(jnp.float32),
        )
        cfg = config.GDNConfig(
            mode=config.GDNMode.BATCHED,
            dtypes=dtypes,
            batch_size=seq_tile,
            dim_size=dim,
            kernel_size=4,
            tile_size=seq_tile,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            kq_head_dim=d_k,
            v_head_dim=d_v,
            window_size=1,
        )
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh), jax.default_matmul_precision("highest"):
            aligned_v = cfg.aligned_num_v_heads
            rngs = iter(jax.random.split(jax.random.key(7), 8))
            real_sizes = jnp.array([1, 1, 0, 1], dtype=jnp.int32)
            q_compact = jax.random.normal(
                next(rngs), (seq_tile, n_kq, 1, 1, d_k), dtype=jnp.float32
            )
            k_compact = jax.random.normal(
                next(rngs), (seq_tile, n_kq, 1, 1, d_k), dtype=jnp.float32
            )
            v_compact = jax.random.normal(
                next(rngs), (seq_tile, n_v, 1, 1, d_v), dtype=jnp.float32
            )
            b_compact = jax.random.normal(
                next(rngs), (seq_tile, 1, 1, 1, aligned_v), dtype=jnp.float32
            )
            a_compact = jax.random.normal(
                next(rngs), (seq_tile, 1, 1, 1, aligned_v), dtype=jnp.float32
            )
            state_prev = jax.random.normal(
                next(rngs), (seq_tile, n_v, d_k, d_v), dtype=jnp.float32
            )
            a_log = jax.random.normal(next(rngs), (aligned_v,), dtype=jnp.float32)
            dt_bias = jax.random.normal(next(rngs), (aligned_v,), dtype=jnp.float32)
            args = (
                real_sizes,
                q_compact,
                k_compact,
                v_compact,
                b_compact,
                a_compact,
                state_prev,
                a_log,
                dt_bias,
                cfg,
            )

            jaxpr = jax.make_jaxpr(compute_gdn.recurrent_gdn, static_argnums=(9,))(
                *args
            )
            dot_eqns = [
                eqn for eqn in jaxpr.jaxpr.eqns if eqn.primitive.name == "dot_general"
            ]
            self.assertLen(dot_eqns, 1)
            self.assertEqual(dot_eqns[0].invars[0].aval.shape, (seq_tile * n_v, 2, d_k))
            self.assertEqual(
                dot_eqns[0].invars[1].aval.shape, (seq_tile * n_v, d_k, d_v)
            )

            out_fused, state_fused = compute_gdn.recurrent_gdn(*args)

            mask = (real_sizes > 0).reshape(seq_tile, 1, 1, 1, 1)
            q_m = compute_gdn.l2_norm(jnp.where(mask, q_compact, 0.0)) * (d_k**-0.5)
            k_m = compute_gdn.l2_norm(jnp.where(mask, k_compact, 0.0))
            v_m = jnp.where(mask, v_compact, 0.0)
            beta = jnp.where(mask, jax.nn.sigmoid(b_compact), 0.0)
            gating_log = jnp.exp(
                jnp.where(
                    mask,
                    -jnp.exp(a_log.reshape(1, 1, 1, 1, -1))
                    * jax.nn.softplus(a_compact + dt_bias.reshape(1, 1, 1, 1, -1)),
                    0.0,
                )
            )
            beta = compute_gdn.fused_transpose_broadcast(beta, src_dim=4, dst_dim=1)[
                :, :n_v
            ]
            gating_log = compute_gdn.fused_transpose_broadcast(
                gating_log, src_dim=4, dst_dim=1
            )[:, :n_v]

            ref_outs, ref_states = [], []
            for idx in range(seq_tile):
                o_i, s_i = self._per_seq_token_loop_oracle(
                    (q_m[idx], k_m[idx], v_m[idx]),
                    (gating_log[idx], beta[idx]),
                    state_prev[idx],
                    cfg,
                )
                ref_outs.append(o_i)
                ref_states.append(s_i)
            out_ref = jnp.stack(ref_outs, axis=0)
            state_ref = jnp.stack(ref_states, axis=0)

            np.testing.assert_allclose(out_fused, out_ref, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(state_fused, state_ref, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(out_fused[2], 0.0, rtol=0.0, atol=0.0)
            np.testing.assert_allclose(
                state_fused[2, 0], state_prev[2], rtol=0.0, atol=0.0
            )

    def test_recurrent_gdn_batched_multi_token_window_with_ragged_masks(self) -> None:
        """Batched recurrent_gdn matches 2-dot reference and emits rank-3 dots."""
        spec_window_size = 4
        kq_head_dim = v_head_dim = 128
        seq_tile_size = 8
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        # Tolerances bound rounding differences between two sequential matmuls
        # and the fused [k, q] matmul plus rank-1 output correction (1e-4 in f32,
        # 2e-2 in bf16 with 7-bit mantissa across 4 sequential steps).
        cases = [
            (1, 2, 8, jnp.float32, 1e-4),
            (1, 2, 8, jnp.bfloat16, 2e-2),
            (spec_window_size, 2, 6, jnp.float32, 1e-4),
            (spec_window_size, 2, 8, jnp.float32, 1e-4),
            (spec_window_size, 2, 8, jnp.bfloat16, 2e-2),
        ]
        with use_abstract_mesh(mesh), jax.default_matmul_precision("highest"):
            for window_size, num_kq_heads, num_v_heads, compute_dtype, tol in cases:
                dim_size = 2 * num_kq_heads * kq_head_dim + num_v_heads * v_head_dim
                cfg = config.GDNConfig(
                    mode=config.GDNMode.BATCHED,
                    dtypes=config.Dtypes(
                        act_in=jnp.dtype(compute_dtype),
                        act_out=jnp.dtype(compute_dtype),
                        compute=jnp.dtype(compute_dtype),
                        recurrent_state=jnp.dtype(jnp.float32),
                        conv_state=jnp.dtype(jnp.float32),
                    ),
                    batch_size=seq_tile_size * window_size,
                    dim_size=dim_size,
                    kernel_size=4,
                    tile_size=seq_tile_size,
                    num_kq_heads=num_kq_heads,
                    num_v_heads=num_v_heads,
                    kq_head_dim=kq_head_dim,
                    v_head_dim=v_head_dim,
                    num_buffers=2,
                    window_size=window_size,
                    attention_mode=config.AttentionMode.GDN,
                )
                aligned_v_heads = cfg.aligned_num_v_heads
                real_sizes = jnp.array(
                    [
                        window_size,
                        max(1, window_size - 1),
                        window_size,
                        1,
                        window_size,
                        window_size,
                        0,
                        window_size,
                    ],
                    dtype=jnp.int32,
                )
                inputs = {
                    "real_sizes": real_sizes,
                    "q_compact": jax.random.normal(
                        jax.random.key(42),
                        (seq_tile_size, num_kq_heads, window_size, 1, kq_head_dim),
                        dtype=compute_dtype,
                    ),
                    "k_compact": jax.random.normal(
                        jax.random.key(43),
                        (seq_tile_size, num_kq_heads, window_size, 1, kq_head_dim),
                        dtype=compute_dtype,
                    ),
                    "v_compact": jax.random.normal(
                        jax.random.key(44),
                        (seq_tile_size, num_v_heads, window_size, 1, v_head_dim),
                        dtype=compute_dtype,
                    ),
                    "b_compact": jax.random.normal(
                        jax.random.key(45),
                        (seq_tile_size, 1, window_size, 1, aligned_v_heads),
                        dtype=compute_dtype,
                    ),
                    "a_compact": jax.random.normal(
                        jax.random.key(46),
                        (seq_tile_size, 1, window_size, 1, aligned_v_heads),
                        dtype=compute_dtype,
                    ),
                    "state_prev": jax.random.normal(
                        jax.random.key(47),
                        (seq_tile_size, num_v_heads, kq_head_dim, v_head_dim),
                        dtype=jnp.float32,
                    ),
                    "a_log": jax.random.normal(
                        jax.random.key(48), (aligned_v_heads,), dtype=jnp.float32
                    ),
                    "dt_bias": jax.random.normal(
                        jax.random.key(49), (aligned_v_heads,), dtype=jnp.float32
                    ),
                }
                call_args = (
                    inputs["real_sizes"],
                    inputs["q_compact"],
                    inputs["k_compact"],
                    inputs["v_compact"],
                    inputs["b_compact"],
                    inputs["a_compact"],
                    inputs["state_prev"],
                    inputs["a_log"],
                    inputs["dt_bias"],
                    cfg,
                )
                jaxpr = jax.make_jaxpr(compute_gdn.recurrent_gdn, static_argnums=(9,))(
                    *call_args
                )
                dot_eqns = [
                    eqn
                    for eqn in jaxpr.jaxpr.eqns
                    if eqn.primitive.name == "dot_general"
                ]
                self.assertLen(dot_eqns, window_size)
                for eqn in dot_eqns:
                    self.assertEqual(
                        eqn.invars[0].aval.shape,
                        (seq_tile_size * num_v_heads, 2, kq_head_dim),
                    )
                    self.assertEqual(
                        eqn.invars[1].aval.shape,
                        (seq_tile_size * num_v_heads, kq_head_dim, v_head_dim),
                    )

                out, state = compute_gdn.recurrent_gdn(*call_args)
                ref_out, ref_state = self._run_per_seq_reference(inputs, cfg)

                np.testing.assert_allclose(
                    np.asarray(out, np.float32),
                    np.asarray(ref_out, np.float32),
                    rtol=tol,
                    atol=tol,
                )
                np.testing.assert_allclose(
                    np.asarray(state, np.float32),
                    np.asarray(ref_state, np.float32),
                    rtol=tol,
                    atol=tol,
                )
                # Masked-out rows and trailing checkpoints are bit-exact.
                np.testing.assert_allclose(
                    np.asarray(out[6], np.float32), 0.0, rtol=0.0, atol=0.0
                )
                np.testing.assert_allclose(
                    np.asarray(state[6, -1], np.float32),
                    np.asarray(inputs["state_prev"][6], np.float32),
                    rtol=0.0,
                    atol=0.0,
                )
                if window_size == spec_window_size:
                    np.testing.assert_allclose(
                        np.asarray(state[1, 3], np.float32),
                        np.asarray(state[1, 2], np.float32),
                        rtol=0.0,
                        atol=0.0,
                    )
                    np.testing.assert_allclose(
                        np.asarray(state[3, 3], np.float32),
                        np.asarray(state[3, 0], np.float32),
                        rtol=0.0,
                        atol=0.0,
                    )


_CHUNKED_IMPLS = (
    ("v3", compute_gdn, config),
    ("pcp_fused", pcp_compute_gdn, pcp_config),
)


def _recurrent_gdn_per_seq_ref(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    gating_log: jax.Array,
    beta: jax.Array,
    state_prev: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Reference token-by-token GDN recurrence matching `chunked_gdn_per_seq`."""
    v_per_kq = v.shape[0] // q.shape[0]
    q_rep = jnp.repeat(q, v_per_kq, axis=0)
    k_rep = jnp.repeat(k, v_per_kq, axis=0)
    gating = jnp.exp(gating_log[0])
    beta_t = beta[0]
    state = state_prev
    outs = []
    for t in range(q.shape[1]):
        state_upd = state * gating[t, :, None, None]
        v_pred = jnp.einsum("hd,hdm->hm", k_rep[:, t], state_upd)
        v_new = beta_t[t, :, None] * (v[:, t] - v_pred)
        state = state_upd + jnp.einsum("hd,hm->hdm", k_rep[:, t], v_new)
        outs.append(jnp.einsum("hd,hdm->hm", q_rep[:, t], state))
    return jnp.stack(outs, axis=1), state


class GDNChunkedComputeTest(parameterized.TestCase):
    @parameterized.named_parameters(
        dict(
            testcase_name=f"{impl_name}_{case_name}",
            compute_mod=compute_mod,
            config_mod=config_mod,
            n_kq=n_kq,
            n_v=n_v,
            valid_len=valid_len,
        )
        for impl_name, compute_mod, config_mod in _CHUNKED_IMPLS
        for case_name, n_kq, n_v, valid_len in (
            ("ratio_1", 2, 2, 16),
            ("ratio_2", 2, 4, 16),
            ("ratio_4", 2, 8, 16),
            ("even_v_per_kq_paired", 2, 16, 16),
            ("odd_v_per_kq_unpaired", 2, 6, 16),
            ("partial_chunk_zero_trailing_beta", 2, 16, 11),
        )
    )
    def test_chunked_gdn_per_seq_shared_kq_heads_matches_recurrent_ref(
        self, compute_mod, config_mod, n_kq: int, n_v: int, valid_len: int
    ):
        chunk, d = 16, 128
        k0, k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(41), 6)
        q = compute_mod.l2_norm(jax.random.normal(k0, (n_kq, chunk, d))) * (d**-0.5)
        k = compute_mod.l2_norm(jax.random.normal(k1, (n_kq, chunk, d)))
        v = jax.random.normal(k2, (n_v, chunk, d))
        gating_log = -jnp.abs(jax.random.normal(k3, (1, chunk, n_v))) * 0.1
        beta = jax.nn.sigmoid(jax.random.normal(k4, (1, chunk, n_v)))
        if valid_len < chunk:
            valid_mask = (jnp.arange(chunk) < valid_len)[None, :, None]
            gating_log = jnp.where(valid_mask, gating_log, 0.0)
            beta = jnp.where(valid_mask, beta, 0.0)
        state_prev = jax.random.normal(k5, (n_v, d, d))
        f32 = jnp.dtype(jnp.float32)
        cfg = config_mod.GDNConfig(
            mode=config_mod.GDNMode.PER_SEQ,
            dtypes=config_mod.Dtypes(f32, f32, f32, f32, f32),
            batch_size=chunk,
            dim_size=(2 * n_kq + n_v) * d,
            kernel_size=4,
            tile_size=chunk,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            kq_head_dim=d,
            v_head_dim=d,
        )

        with jax.default_matmul_precision("float32"):
            out, state = compute_mod.chunked_gdn_per_seq(
                q, k, v, gating_log, beta, state_prev, cfg
            )
            ref_out, ref_state = _recurrent_gdn_per_seq_ref(
                q, k, v, gating_log, beta, state_prev
            )

        np.testing.assert_allclose(out, ref_out, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(state, ref_state, rtol=1e-5, atol=1e-5)

    @parameterized.named_parameters(
        dict(
            testcase_name=f"{impl_name}_kq{n_kq}_v{n_v}",
            compute_mod=compute_mod,
            n_kq=n_kq,
            n_v=n_v,
        )
        for impl_name, compute_mod, _ in _CHUNKED_IMPLS
        for n_kq, n_v in ((8, 64), (1, 2))
    )
    def test_pack_unpack_v_head_pairs_roundtrip(self, compute_mod, n_kq: int, n_v: int):
        """Packing pairs sibling V heads per KQ group and unpacks bit-exactly."""
        d_k, d_v = 128, 128
        v_per_kq = n_v // n_kq
        half_v = v_per_kq // 2
        x = jax.random.normal(jax.random.key(53), (n_v, d_k, d_v))
        packed = compute_mod._pack_v_head_pairs(x, v_per_kq)
        self.assertEqual(packed.shape, (n_v // 2, d_k, 2 * d_v))
        for group_idx in range(n_kq):
            for j in range(half_v):
                pair_idx = group_idx * half_v + j
                np.testing.assert_array_equal(
                    packed[pair_idx, :, :d_v], x[group_idx * v_per_kq + j]
                )
                np.testing.assert_array_equal(
                    packed[pair_idx, :, d_v:],
                    x[group_idx * v_per_kq + half_v + j],
                )
        unpacked = compute_mod._unpack_v_head_pairs(packed, v_per_kq)
        self.assertEqual(unpacked.shape, x.shape)
        self.assertEqual(float(jnp.max(jnp.abs(unpacked - x))), 0.0)

    @parameterized.named_parameters(
        dict(
            testcase_name=f"{impl_name}_{case_name}",
            compute_mod=compute_mod,
            config_mod=config_mod,
            n_kq=n_kq,
            n_v=n_v,
            d_v=d_v,
            mxu_cols=mxu_cols,
            expect_paired=expect_paired,
        )
        for impl_name, compute_mod, config_mod in _CHUNKED_IMPLS
        for case_name, n_kq, n_v, d_v, mxu_cols, expect_paired in (
            ("even_d128_mxu256_paired", 2, 16, 128, 256, True),
            ("odd_v_per_kq_unpaired", 2, 6, 128, 256, False),
            ("unaligned_d64_unpaired", 2, 4, 64, 256, False),
            ("wide_d256_mxu256_unpaired", 2, 4, 256, 256, False),
            ("narrow_mxu128_unpaired", 2, 16, 128, 128, False),
        )
    )
    def test_dot_kq_with_v_heads_pairing_gate_and_jaxpr_shape(
        self,
        compute_mod,
        config_mod,
        n_kq: int,
        n_v: int,
        d_v: int,
        mxu_cols: int,
        expect_paired: bool,
    ):
        """`pair_v_heads` controls traced dot RHS width and preserves exact math."""
        chunk, d_k = 16, 128
        f32 = jnp.dtype(jnp.float32)
        cfg = config_mod.GDNConfig(
            mode=config_mod.GDNMode.PER_SEQ,
            dtypes=config_mod.Dtypes(f32, f32, f32, f32, f32),
            batch_size=chunk,
            dim_size=(2 * n_kq) * d_k + n_v * d_v,
            kernel_size=4,
            tile_size=chunk,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            kq_head_dim=d_k,
            v_head_dim=d_v,
            num_lanes=128,
            mxu_column_size=mxu_cols,
        )
        self.assertEqual(cfg.pair_v_heads, expect_paired)

        k0, k1 = jax.random.split(jax.random.key(71), 2)
        kq_op = jax.random.normal(k0, (n_kq, 2 * chunk, d_k))
        state_prev = jax.random.normal(k1, (n_v, d_k, d_v))
        dim_nums = (((2,), (1,)), ((0,), (0,)))

        def fn(lhs, rhs):
            return compute_mod._dot_kq_with_v_heads(
                lhs, rhs, dim_nums, pair_v_heads=cfg.pair_v_heads
            )

        jaxpr = jax.make_jaxpr(fn)(kq_op, state_prev)
        dot_eqns = [eqn for eqn in jaxpr.eqns if eqn.primitive.name == "dot_general"]
        self.assertLen(dot_eqns, 1)
        expected_rhs_shape = (
            (n_v // 2, d_k, 2 * d_v) if expect_paired else (n_v, d_k, d_v)
        )
        rhs_aval = dot_eqns[0].invars[1].aval
        self.assertIsInstance(rhs_aval, jax.core.ShapedArray)
        self.assertEqual(rhs_aval.shape, expected_rhs_shape)

        with jax.default_matmul_precision("float32"):
            actual = fn(kq_op, state_prev)
            ref = jax.lax.dot(
                jnp.repeat(kq_op, n_v // n_kq, axis=0),
                state_prev,
                dimension_numbers=dim_nums,
                preferred_element_type=jnp.float32,
            )
        np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.tpu_test
class GDNAttentionTest(parameterized.TestCase):
    @parameterized.named_parameters(
        dict(
            testcase_name="prefill",
            max_reqs=1,
            lengths=[8192],
            q_loc=[0, 8192],
            distribution=[0, 0, 3],
        ),
        dict(
            testcase_name="mixed",
            max_reqs=3,
            lengths=[256, 128, 128],
            q_loc=[0, 256, 384, 512],
            distribution=[0, 3, 3],
        ),
        dict(
            testcase_name="decode_only",
            max_reqs=64,
            lengths=[1] * 64,
            q_loc=list(range(65)),
            distribution=[64, 64, 64],
        ),
        dict(
            testcase_name="mixed_prefill_decode",
            max_reqs=11,
            lengths=[1] * 8 + [128, 128, 256],
            q_loc=[0, 1, 2, 3, 4, 5, 6, 7, 8, 136, 264, 520],
            distribution=[8, 11, 11],
        ),
        dict(
            testcase_name="padded_mixed_prefill",
            max_reqs=16,
            lengths=[128, 64, 32, 16, 8],
            q_loc=[0, 128, 192, 224, 240, 248] + [1] * 11,
            distribution=[0, 5, 5],
        ),
        dict(
            testcase_name="padded_decode_only",
            max_reqs=512,
            lengths=[1] * 64,
            q_loc=list(range(65)) + [1] * 448,
            distribution=[64, 64, 64],
        ),
        dict(
            testcase_name="prefill_fused",
            max_reqs=1,
            lengths=[8192],
            q_loc=[0, 8192],
            distribution=[0, 0, 3],
        ),
        dict(
            testcase_name="mixed_fused",
            max_reqs=3,
            lengths=[256, 128, 128],
            q_loc=[0, 256, 384, 512],
            distribution=[0, 3, 3],
        ),
    )
    def test_run_jax_gdn_attention_local(self, max_reqs, lengths, q_loc, distribution):
        kq_head_dim = 128
        v_head_dim = 128
        n_kq = 2
        n_v = 8
        kernel_size = 4

        num_tokens = sum(lengths)

        q_loc = jnp.array(q_loc)
        distribution = jnp.array(distribution, dtype=jnp.int32)

        # recurrent_state[0] and conv_state[0] are reserved for null blocks
        # (invalid / padded tokens). so start with index 1
        state_indices = jnp.arange(1, max_reqs + 1)
        num_blocks = max_reqs + 1

        rngs = iter(jax.random.split(jax.random.key(0), 12))

        query = jax.random.normal(next(rngs), (num_tokens, n_kq * kq_head_dim))
        key = jax.random.normal(next(rngs), (num_tokens, n_kq * kq_head_dim))
        value = jax.random.normal(next(rngs), (num_tokens, n_v * v_head_dim))
        b = jax.random.normal(next(rngs), (num_tokens, n_v))
        a = jax.random.normal(next(rngs), (num_tokens, n_v))

        conv_state_q = jnp.zeros((num_blocks, kernel_size - 1, n_kq * kq_head_dim))
        conv_state_k = jnp.zeros((num_blocks, kernel_size - 1, n_kq * kq_head_dim))
        conv_state_v = jnp.zeros((num_blocks, kernel_size - 1, n_v * v_head_dim))
        recurrent_state = jnp.zeros((num_blocks, n_v, kq_head_dim, v_head_dim))

        conv_weight_q = jax.random.normal(
            next(rngs), (n_kq * kq_head_dim, 1, kernel_size)
        )
        conv_weight_k = jax.random.normal(
            next(rngs), (n_kq * kq_head_dim, 1, kernel_size)
        )
        conv_weight_v = jax.random.normal(
            next(rngs), (n_v * v_head_dim, 1, kernel_size)
        )

        conv_bias_q = jax.random.normal(next(rngs), (n_kq * kq_head_dim,))
        conv_bias_k = jax.random.normal(next(rngs), (n_kq * kq_head_dim,))
        conv_bias_v = jax.random.normal(next(rngs), (n_v * v_head_dim,))

        A_log = jax.random.normal(next(rngs), (n_v,))
        dt_bias = jax.random.normal(jax.random.key(0), (n_v,))

        mixed_qkv = jnp.concatenate([query, key, value], axis=-1)
        conv_state = jnp.concatenate(
            [conv_state_q, conv_state_k, conv_state_v], axis=-1
        )
        conv_weight = jnp.concatenate(
            [conv_weight_q, conv_weight_k, conv_weight_v], axis=0
        )
        conv_bias = jnp.concatenate([conv_bias_q, conv_bias_k, conv_bias_v], axis=-1)

        gdn_attention_jitted = jax.jit(
            wrapper.fused_conv1d_gdn,
            static_argnames=["n_kq", "n_v", "d_k", "d_v", "kernel_size"],
        )

        # All sequences in this test start from a fresh slot; the existing
        # parametrizations don't exercise prefix-cache-hit / chunked-prefill
        # continuation. ``seq_lens == query_lens`` (context_len = 0)
        # reproduces the prior behavior (zero initial state regardless of
        # slot contents).
        seq_lens = jnp.asarray(
            q_loc[1 : max_reqs + 1] - q_loc[:max_reqs], dtype=jnp.int32
        )

        common_kwargs = dict(
            qkv=mixed_qkv,
            b=b,
            a=a,
            states=(conv_state, recurrent_state),
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=A_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            distribution=distribution,
            seq_lens=seq_lens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=kq_head_dim,
            d_v=v_head_dim,
            kernel_size=kernel_size,
        )

        # Run ref
        new_states_ref, output_ref = gdn_attention_ref(**common_kwargs)

        # Run chunked
        new_states_chunked, output_chunked = gdn_attention_jitted(**common_kwargs)

        # Compare results
        np.testing.assert_allclose(output_chunked, output_ref, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(
            new_states_chunked[0], new_states_ref[0], rtol=2e-2, atol=2e-2
        )
        np.testing.assert_allclose(
            new_states_chunked[1], new_states_ref[1], rtol=2e-2, atol=2e-2
        )

    @parameterized.named_parameters(
        dict(
            testcase_name="spec_windows",
            # 3 verify windows: full (5), partial drafts (3), no drafts (1).
            spec_lengths=[5, 3, 1],
            read_offsets=[2, 0, 4],
            prefill_lengths=[],
        ),
        dict(
            testcase_name="spec_windows_padded",
            # More windows than one tile (decode_tile_size=4).
            spec_lengths=[5, 1, 3, 2, 4],
            read_offsets=[0, 1, 2, 3, 4],
            prefill_lengths=[],
        ),
        dict(
            testcase_name="spec_and_prefill",
            spec_lengths=[5, 2],
            read_offsets=[3, 1],
            prefill_lengths=[64],
        ),
    )
    def test_spec_mode_checkpoints(self, spec_lengths, read_offsets, prefill_lengths):
        """SPEC mode: initial state comes from `base + read_offset` and one
        state checkpoint per window position lands at `base + t`, matching a
        token-by-token eager reference. Prefill sequences in the same batch
        keep the original PER_SEQ behavior (read/write the base slot)."""
        kq_head_dim = 128
        v_head_dim = 128
        n_kq = 2
        n_v = 8
        kernel_size = 4
        num_spec_tokens = 4
        window = num_spec_tokens + 1

        lengths = list(spec_lengths) + list(prefill_lengths)
        num_seqs = len(lengths)
        num_spec_seqs = len(spec_lengths)
        num_tokens = sum(lengths)
        q_loc = jnp.array(np.concatenate([[0], np.cumsum(lengths)]), dtype=jnp.int32)
        distribution = jnp.array(
            [num_spec_seqs, num_spec_seqs, num_seqs], dtype=jnp.int32
        )

        # Slot groups of `window` consecutive slots per sequence; slot 0 is
        # the null block.
        state_indices = jnp.array(
            [1 + i * window for i in range(num_seqs)], dtype=jnp.int32
        )
        num_blocks = 1 + num_seqs * window
        read_offsets_arr = jnp.array(
            list(read_offsets) + [0] * len(prefill_lengths), dtype=jnp.int32
        )

        rngs = iter(jax.random.split(jax.random.key(3), 12))
        conv_dim = (n_kq * kq_head_dim) * 2 + n_v * v_head_dim

        mixed_qkv = jax.random.normal(next(rngs), (num_tokens, conv_dim))
        b = jax.random.normal(next(rngs), (num_tokens, n_v))
        a = jax.random.normal(next(rngs), (num_tokens, n_v))

        # Every slot holds a distinct random state so a read from the wrong
        # slot (or a write to the wrong slot) is caught.
        conv_state = jax.random.normal(
            next(rngs), (num_blocks, kernel_size - 1, conv_dim)
        )
        recurrent_state = jax.random.normal(
            next(rngs), (num_blocks, n_v, kq_head_dim, v_head_dim)
        )

        conv_weight = jax.random.normal(next(rngs), (conv_dim, 1, kernel_size))
        conv_bias = jax.random.normal(next(rngs), (conv_dim,))
        A_log = jax.random.normal(next(rngs), (n_v,))
        dt_bias = jax.random.normal(next(rngs), (n_v,))

        # All sequences continue an existing context (has_initial=True) for
        # the spec windows; prefills start fresh (context_len = 0).
        seq_lens = jnp.array(
            [16 + sl for sl in spec_lengths] + list(prefill_lengths), dtype=jnp.int32
        )

        run_jitted = jax.jit(
            wrapper.fused_conv1d_gdn,
            static_argnames=[
                "n_kq",
                "n_v",
                "d_k",
                "d_v",
                "kernel_size",
                "num_spec_tokens",
            ],
        )

        (new_conv, new_rec), output = run_jitted(
            mixed_qkv,
            b,
            a,
            (conv_state, recurrent_state),
            conv_weight,
            conv_bias,
            A_log,
            dt_bias,
            q_loc,
            state_indices,
            distribution,
            seq_lens,
            read_offsets_arr,
            n_kq=n_kq,
            n_v=n_v,
            d_k=kq_head_dim,
            d_v=v_head_dim,
            kernel_size=kernel_size,
            num_spec_tokens=num_spec_tokens,
        )

        # Reference: spec windows token-by-token with checkpoints.
        (ref_conv, ref_rec), ref_output = gdn_attention_spec_ref(
            qkv=mixed_qkv,
            b=b,
            a=a,
            states=(conv_state, recurrent_state),
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=A_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            read_offsets=read_offsets_arr,
            num_spec_seqs=num_spec_seqs,
            seq_lens=seq_lens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=kq_head_dim,
            d_v=v_head_dim,
            kernel_size=kernel_size,
        )
        # Reference for the prefill tail: original eager reference over the
        # same buffers (spec sequences excluded via the distribution).
        if prefill_lengths:
            spec_token_end = int(q_loc[num_spec_seqs])
            (ref_conv, ref_rec), prefill_output = gdn_attention_ref(
                qkv=mixed_qkv[spec_token_end:],
                b=b[spec_token_end:],
                a=a[spec_token_end:],
                states=(ref_conv, ref_rec),
                conv_weight=conv_weight,
                conv_bias=conv_bias,
                a_log=A_log,
                dt_bias=dt_bias,
                query_start_loc=q_loc[num_spec_seqs:] - q_loc[num_spec_seqs],
                state_indices=state_indices[num_spec_seqs:],
                distribution=jnp.array(
                    [0, 0, num_seqs - num_spec_seqs], dtype=jnp.int32
                ),
                seq_lens=seq_lens[num_spec_seqs:],
                n_kq=n_kq,
                n_v=n_v,
                d_k=kq_head_dim,
                d_v=v_head_dim,
                kernel_size=kernel_size,
            )
            ref_output = ref_output.at[spec_token_end:].set(prefill_output)

        np.testing.assert_allclose(output, ref_output, rtol=2e-2, atol=2e-2)

        # Verify every written checkpoint slot; untouched slots must keep
        # their original contents.
        touched = set()
        for i, sl in enumerate(spec_lengths):
            base = int(state_indices[i])
            touched.update(range(base, base + sl))
        for i in range(len(prefill_lengths)):
            touched.add(int(state_indices[num_spec_seqs + i]))
        for slot in range(num_blocks):
            expected_conv = ref_conv[slot] if slot in touched else conv_state[slot]
            expected_rec = ref_rec[slot] if slot in touched else (recurrent_state[slot])
            np.testing.assert_allclose(
                new_conv[slot],
                expected_conv,
                rtol=2e-2,
                atol=2e-2,
                err_msg=f"conv checkpoint mismatch at slot {slot}",
            )
            np.testing.assert_allclose(
                new_rec[slot],
                expected_rec,
                rtol=2e-2,
                atol=2e-2,
                err_msg=f"recurrent checkpoint mismatch at slot {slot}",
            )

    def test_has_initial_state_zeros_stale_slot(self):
        """Ensure stale states are ignore by new request.

        A new prefill landing on a slot whose previous tenant left
        non-zero state must produce the same output and final state as it
        would on a fresh-zero slot. This exercises the production bug fixed
        by the `has_initial_state` plumbing: vLLM's mamba pool reuses
        freed slots without clearing them, and previously the TPU GDN
        kernel consumed the stale state, silently corrupting the new
        request's recurrent trajectory.
        """
        kq_head_dim = 128
        v_head_dim = 128
        n_kq = 2
        n_v = 8
        kernel_size = 4

        # Two requests, one prefill of 64 tokens each.
        max_reqs = 2
        lengths = [64, 64]
        q_loc = jnp.array([0, 64, 128])
        distribution = jnp.array([0, 2, 2], dtype=jnp.int32)
        num_tokens = sum(lengths)

        state_indices = jnp.arange(1, max_reqs + 1)
        num_blocks = max_reqs + 1

        rngs = iter(jax.random.split(jax.random.key(7), 12))
        query = jax.random.normal(next(rngs), (num_tokens, n_kq * kq_head_dim))
        key = jax.random.normal(next(rngs), (num_tokens, n_kq * kq_head_dim))
        value = jax.random.normal(next(rngs), (num_tokens, n_v * v_head_dim))
        b = jax.random.normal(next(rngs), (num_tokens, n_v))
        a = jax.random.normal(next(rngs), (num_tokens, n_v))

        conv_dim = (n_kq * kq_head_dim) * 2 + n_v * v_head_dim
        conv_state_fresh = jnp.zeros((num_blocks, kernel_size - 1, conv_dim))
        recurrent_state_fresh = jnp.zeros((num_blocks, n_v, kq_head_dim, v_head_dim))

        # Build a "stale" pair where the slots that the two new requests
        # land on are filled with arbitrary nonzero values (simulating a
        # prior request that finished without the pool clearing the slot).
        stale_conv = jax.random.normal(
            next(rngs), (num_blocks, kernel_size - 1, conv_dim)
        )
        stale_recurrent = jax.random.normal(
            next(rngs), (num_blocks, n_v, kq_head_dim, v_head_dim)
        )
        # Slot 0 is the null block; leave it zero.
        conv_state_stale = conv_state_fresh.at[1:].set(stale_conv[1:])
        recurrent_state_stale = recurrent_state_fresh.at[1:].set(stale_recurrent[1:])

        conv_weight = jax.random.normal(next(rngs), (conv_dim, 1, kernel_size))
        conv_bias = jax.random.normal(next(rngs), (conv_dim,))
        A_log = jax.random.normal(next(rngs), (n_v,))
        dt_bias = jax.random.normal(next(rngs), (n_v,))

        mixed_qkv = jnp.concatenate([query, key, value], axis=-1)

        run_jitted = jax.jit(
            wrapper.fused_conv1d_gdn,
            static_argnames=["n_kq", "n_v", "d_k", "d_v", "kernel_size"],
        )

        # Both requests are brand new: no prior context. seq_lens equals
        # query_lens so context_len = 0, which gives has_initial_state = False.
        seq_lens_new = jnp.asarray(lengths, dtype=jnp.int32)

        common_kwargs = dict(
            qkv=mixed_qkv,
            b=b,
            a=a,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=A_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            distribution=distribution,
            seq_lens=seq_lens_new,
            n_kq=n_kq,
            n_v=n_v,
            d_k=kq_head_dim,
            d_v=v_head_dim,
            kernel_size=kernel_size,
        )

        # Reference run: fresh-zero slots.
        (new_conv_fresh, new_rec_fresh), output_fresh = run_jitted(
            states=(conv_state_fresh, recurrent_state_fresh),
            **common_kwargs,
        )
        # Stale-slot run: same inputs, but the slots already contain a
        # prior request's state. With the fix, has_initial_state=False
        # masks that out; outputs and the writeback at the active slots
        # must match the fresh-zero run.
        (new_conv_stale, new_rec_stale), output_stale = run_jitted(
            states=(conv_state_stale, recurrent_state_stale),
            **common_kwargs,
        )

        np.testing.assert_allclose(output_fresh, output_stale, rtol=1e-5, atol=1e-5)
        # Compare the active slots (1..max_reqs+1); slot 0 (null) is
        # untouched in both runs and inactive slots are unused.
        np.testing.assert_allclose(
            new_conv_fresh[1 : max_reqs + 1],
            new_conv_stale[1 : max_reqs + 1],
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            new_rec_fresh[1 : max_reqs + 1],
            new_rec_stale[1 : max_reqs + 1],
            rtol=1e-5,
            atol=1e-5,
        )

    def test_has_initial_state_preserves_continuation(self):
        """Ensure existing slots are read during multi-step execution.

        When `has_initial_state[i]` is True, the kernel must use the
        slot's existing state as the prefill's initial state. This is the
        chunked-prefill / prefix-cache continuation path: a prior step
        wrote a recurrent/conv state to the slot, and the next prefill
        chunk for the same request must continue from that state, not
        from zero. Compares against running the equivalent single-shot
        prefill on the concatenated token stream from a zero state.
        """

        kq_head_dim = 128
        v_head_dim = 128
        n_kq = 2
        n_v = 8
        kernel_size = 4

        # One request, prefill split into two halves of 32 tokens each.
        # Step A: tokens [0, 32) starting from zero state.
        # Step B: tokens [32, 64) starting from Step A's final state.
        # Reference: tokens [0, 64) in a single shot from zero state.
        half = 32
        full = 64
        state_indices = jnp.array([1])
        num_blocks = 2

        rngs = iter(jax.random.split(jax.random.key(11), 12))
        query = jax.random.normal(next(rngs), (full, n_kq * kq_head_dim))
        key = jax.random.normal(next(rngs), (full, n_kq * kq_head_dim))
        value = jax.random.normal(next(rngs), (full, n_v * v_head_dim))
        b = jax.random.normal(next(rngs), (full, n_v))
        a = jax.random.normal(next(rngs), (full, n_v))

        conv_dim = (n_kq * kq_head_dim) * 2 + n_v * v_head_dim
        conv_weight = jax.random.normal(next(rngs), (conv_dim, 1, kernel_size))
        conv_bias = jax.random.normal(next(rngs), (conv_dim,))
        A_log = jax.random.normal(next(rngs), (n_v,))
        dt_bias = jax.random.normal(next(rngs), (n_v,))

        mixed_qkv_full = jnp.concatenate([query, key, value], axis=-1)
        mixed_qkv_a = mixed_qkv_full[:half]
        mixed_qkv_b = mixed_qkv_full[half:]

        conv_state_zero = jnp.zeros((num_blocks, kernel_size - 1, conv_dim))
        recurrent_state_zero = jnp.zeros((num_blocks, n_v, kq_head_dim, v_head_dim))

        run_jitted = jax.jit(
            wrapper.fused_conv1d_gdn,
            static_argnames=["n_kq", "n_v", "d_k", "d_v", "kernel_size"],
        )
        common_static = dict(
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=A_log,
            dt_bias=dt_bias,
            state_indices=state_indices,
            n_kq=n_kq,
            n_v=n_v,
            d_k=kq_head_dim,
            d_v=v_head_dim,
            kernel_size=kernel_size,
        )

        # Single-shot reference (all 64 tokens, zero state, has_initial=False
        # encoded as seq_lens == query_lens == [full]).
        (_, _), output_ref = run_jitted(
            qkv=mixed_qkv_full,
            b=b,
            a=a,
            states=(conv_state_zero, recurrent_state_zero),
            query_start_loc=jnp.array([0, full]),
            distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
            seq_lens=jnp.array([full], dtype=jnp.int32),
            **common_static,
        )

        # Step A: first 32 tokens, zero state, has_initial=False.
        (conv_after_a, rec_after_a), output_a = run_jitted(
            qkv=mixed_qkv_a,
            b=b[:half],
            a=a[:half],
            states=(conv_state_zero, recurrent_state_zero),
            query_start_loc=jnp.array([0, half]),
            distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
            seq_lens=jnp.array([half], dtype=jnp.int32),
            **common_static,
        )

        # Step B: next 32 tokens, slot now holds Step A's state.
        # seq_lens=[full] with query_lens=[half] gives context_len=half>0,
        # i.e., has_initial=True so the kernel continues from that state.
        (_, _), output_b = run_jitted(
            qkv=mixed_qkv_b,
            b=b[half:],
            a=a[half:],
            states=(conv_after_a, rec_after_a),
            query_start_loc=jnp.array([0, half]),
            distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
            seq_lens=jnp.array([full], dtype=jnp.int32),
            **common_static,
        )

        # Step A's output must match the first half of the single-shot
        # reference; Step B (continuation) must match the second half.
        np.testing.assert_allclose(output_a, output_ref[:half], rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(output_b, output_ref[half:], rtol=2e-2, atol=2e-2)

    def test_kernel_storage_dtypes_match_reference(self):
        """Storage dtype overrides match the float32 eager reference."""
        d_k, d_v, n_kq, n_v, kernel_size = 128, 128, 2, 8, 4
        lengths = [1] * 8 + [128, 128, 256]
        max_reqs = len(lengths)
        num_tokens = sum(lengths)
        dim = 2 * n_kq * d_k + n_v * d_v
        num_blocks = max_reqs + 1

        rngs = iter(jax.random.split(jax.random.key(5), 10))
        q_loc = jnp.array(np.cumsum([0] + lengths), dtype=jnp.int32)
        kwargs = dict(
            qkv=jax.random.normal(next(rngs), (num_tokens, dim)),
            b=jax.random.normal(next(rngs), (num_tokens, n_v)),
            a=jax.random.normal(next(rngs), (num_tokens, n_v)),
            states=(
                jax.random.normal(next(rngs), (num_blocks, kernel_size - 1, dim)) * 0.5,
                jax.random.normal(next(rngs), (num_blocks, n_v, d_k, d_v)) * 0.1,
            ),
            conv_weight=jax.random.normal(next(rngs), (dim, 1, kernel_size)),
            conv_bias=jax.random.normal(next(rngs), (dim,)),
            a_log=jax.random.normal(next(rngs), (n_v,)),
            dt_bias=jax.random.normal(next(rngs), (n_v,)),
            query_start_loc=q_loc,
            state_indices=jnp.arange(1, max_reqs + 1, dtype=jnp.int32),
            distribution=jnp.array([8, max_reqs, max_reqs], jnp.int32),
            seq_lens=(q_loc[1:] - q_loc[:-1] + 16).astype(jnp.int32),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )

        with self.assertRaisesRegex(ValueError, "kernel_act_dtype"):
            wrapper.fused_conv1d_gdn(
                **kwargs,
                kernel_act_dtype=jnp.dtype(jnp.bfloat16),
            )

        states_ref, output_ref = gdn_attention_ref(**kwargs)
        states, output = wrapper.fused_conv1d_gdn(
            **kwargs,
            kernel_conv_weight_dtype=jnp.dtype(jnp.bfloat16),
        )
        np.testing.assert_allclose(output, output_ref, rtol=2e-2, atol=2e-2)
        for state, state_ref in zip(states, states_ref, strict=True):
            np.testing.assert_allclose(state, state_ref, rtol=2e-2, atol=2e-2)

    def test_dynamic_tiling_with_mixed_and_decode_parity(self):
        """Verifies dynamic tiling matches static output and state."""

        d_k, d_v, kernel_size = 128, 128, 4
        query_lens = [1] * 32 + [128, 160]
        num_reqs = len(query_lens)
        total_tokens = sum(query_lens)
        num_blocks = num_reqs + 4

        qsl = jnp.array([0] + list(np.cumsum(query_lens)), dtype=jnp.int32)
        state_indices = jnp.arange(1, num_reqs + 1, dtype=jnp.int32)
        distribution = jnp.array([32, num_reqs, num_reqs], dtype=jnp.int32)
        seq_lens = jnp.array([64] * 32 + [128, 224], dtype=jnp.int32)

        # (8, 24) is Qwen3.5/3.6-27B at TP=2: 3 head groups, B must divide C.
        for n_kq, n_v in [(2, 8), (8, 24), (8, 32), (16, 64)]:
            rngs = iter(jax.random.split(jax.random.key(99), 16))
            conv_dim = 2 * n_kq * d_k + n_v * d_v
            qkv = jax.random.normal(
                next(rngs), (total_tokens, conv_dim), dtype=jnp.bfloat16
            )
            b = jax.random.normal(next(rngs), (total_tokens, n_v), dtype=jnp.bfloat16)
            a = jax.random.normal(next(rngs), (total_tokens, n_v), dtype=jnp.bfloat16)
            conv_state = jax.random.normal(
                next(rngs), (num_blocks, kernel_size - 1, conv_dim), dtype=jnp.float32
            )
            recurrent_state = jax.random.normal(
                next(rngs), (num_blocks, n_v, d_k, d_v), dtype=jnp.float32
            )
            conv_weight = jax.random.normal(
                next(rngs), (conv_dim, 1, kernel_size), dtype=jnp.bfloat16
            )
            conv_bias = jax.random.normal(next(rngs), (conv_dim,), dtype=jnp.bfloat16)
            a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
            dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)

            kwargs = dict(
                qkv=qkv,
                b=b,
                a=a,
                states=(conv_state, recurrent_state),
                conv_weight=conv_weight,
                conv_bias=conv_bias,
                a_log=a_log,
                dt_bias=dt_bias,
                query_start_loc=qsl,
                state_indices=state_indices,
                distribution=distribution,
                seq_lens=seq_lens,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
            )
            with mock.patch.object(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", False):
                fn_static = jax.jit(
                    wrapper.fused_conv1d_gdn.__wrapped__,
                    static_argnames=["n_kq", "n_v", "d_k", "d_v", "kernel_size"],
                )
                (conv_static, rec_static), out_static = fn_static(**kwargs)

            with mock.patch.object(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", True):
                fn_dyn = jax.jit(
                    wrapper.fused_conv1d_gdn.__wrapped__,
                    static_argnames=["n_kq", "n_v", "d_k", "d_v", "kernel_size"],
                )
                (conv_dyn, rec_dyn), out_dyn = fn_dyn(**kwargs)

            np.testing.assert_allclose(out_dyn, out_static, rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(conv_dyn, conv_static, rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(rec_dyn, rec_static, rtol=1e-2, atol=1e-2)

    def test_gdn_v3_dynamic_tiling_spec_verify_matches_static(self):
        """Dynamic tiling at num_spec_tokens=3 (W=4) matches flag-off tiling."""

        d_k, d_v, kernel_size = 128, 128, 4
        num_spec_tokens = 3
        window = num_spec_tokens + 1
        spec_lengths = [window] * 4
        num_seqs = len(spec_lengths)
        num_tokens = sum(spec_lengths)
        num_blocks = 1 + num_seqs * window
        qsl = jnp.array([0] + list(np.cumsum(spec_lengths)), dtype=jnp.int32)
        state_indices = jnp.array(
            [1 + i * window for i in range(num_seqs)], dtype=jnp.int32
        )
        distribution = jnp.array([num_seqs, num_seqs, num_seqs], dtype=jnp.int32)
        seq_lens = jnp.array([16 + sl for sl in spec_lengths], dtype=jnp.int32)
        read_offsets = jnp.zeros(num_seqs, dtype=jnp.int32)

        n_kq, n_v = 2, 8
        rngs = iter(jax.random.split(jax.random.key(123), 12))
        conv_dim = (n_kq * d_k) * 2 + n_v * d_v

        mixed_qkv = jax.random.normal(next(rngs), (num_tokens, conv_dim))
        b = jax.random.normal(next(rngs), (num_tokens, n_v))
        a = jax.random.normal(next(rngs), (num_tokens, n_v))
        conv_state = jax.random.normal(
            next(rngs), (num_blocks, kernel_size - 1, conv_dim)
        )
        recurrent_state = jax.random.normal(next(rngs), (num_blocks, n_v, d_k, d_v))
        conv_weight = jax.random.normal(next(rngs), (conv_dim, 1, kernel_size))
        conv_bias = jax.random.normal(next(rngs), (conv_dim,))
        a_log = jax.random.normal(next(rngs), (n_v,))
        dt_bias = jax.random.normal(next(rngs), (n_v,))

        kwargs = dict(
            qkv=mixed_qkv,
            b=b,
            a=a,
            states=(conv_state, recurrent_state),
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=qsl,
            state_indices=state_indices,
            distribution=distribution,
            seq_lens=seq_lens,
            read_offsets=read_offsets,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            num_spec_tokens=num_spec_tokens,
        )

        with mock.patch.object(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", False):
            fn_static = jax.jit(
                wrapper.fused_conv1d_gdn.__wrapped__,
                static_argnames=[
                    "n_kq",
                    "n_v",
                    "d_k",
                    "d_v",
                    "kernel_size",
                    "num_spec_tokens",
                ],
            )
            (conv_static, rec_static), out_static = fn_static(**kwargs)

        with mock.patch.object(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", True):
            fn_dyn = jax.jit(
                wrapper.fused_conv1d_gdn.__wrapped__,
                static_argnames=[
                    "n_kq",
                    "n_v",
                    "d_k",
                    "d_v",
                    "kernel_size",
                    "num_spec_tokens",
                ],
            )
            (conv_dyn, rec_dyn), out_dyn = fn_dyn(**kwargs)

        np.testing.assert_allclose(out_dyn, out_static, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(conv_dyn, conv_static, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(rec_dyn, rec_static, rtol=1e-2, atol=1e-2)

    def _run_batched_decode_initial_state_parity(self, state_dtype: jnp.dtype):
        """Multi-tile batched decode preserves per-sequence initial states."""
        n_kq, n_v, d_k, d_v, kernel_size = 16, 64, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        num_seqs = 256
        decode_tile, _ = tiling.get_tile_sizes(
            batch_size=num_seqs,
            num_seqs=num_seqs,
            padded_batch_size=num_seqs,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            conv_state_dim_size=dim,
            act_out_dtype=jnp.dtype(jnp.bfloat16),
            recurrent_state_dtype=state_dtype,
            num_lanes=pltpu.get_tpu_info().num_lanes,
            decode_vmem_limit_bytes=config.GDNConfig.get_vmem_limit_bytes(1),
            mixed_vmem_limit_bytes=config.GDNConfig.get_vmem_limit_bytes(),
        )
        steps = num_seqs // decode_tile
        self.assertGreaterEqual(steps, 4)

        block_ids = jnp.arange(1, num_seqs + 1, dtype=jnp.float32)
        init_conv = jnp.broadcast_to(
            block_ids[:, None, None] * jnp.float32(1e-2),
            (num_seqs, kernel_size - 1, dim),
        ).astype(jnp.float32)
        init_rec = jnp.broadcast_to(
            block_ids[:, None, None, None] * jnp.float32(1e-2),
            (num_seqs, n_v, d_k, d_v),
        ).astype(state_dtype)

        qkv = jnp.zeros((num_seqs, dim), dtype=jnp.bfloat16)
        b = jnp.full((num_seqs, n_v), -20.0, dtype=jnp.bfloat16)
        a = jnp.full((num_seqs, n_v), -20.0, dtype=jnp.bfloat16)
        conv_weight = jnp.zeros((dim, 1, kernel_size), dtype=jnp.bfloat16)
        conv_bias = jnp.zeros((dim,), dtype=jnp.bfloat16)
        a_log = jnp.full((n_v,), -20.0, dtype=jnp.float32)
        dt_bias = jnp.full((n_v,), -20.0, dtype=jnp.float32)

        q_loc = jnp.arange(num_seqs + 1, dtype=jnp.int32)
        state_indices = jnp.arange(num_seqs, dtype=jnp.int32)
        distribution = jnp.array([num_seqs, num_seqs, num_seqs], dtype=jnp.int32)
        seq_lens = jnp.full((num_seqs,), 11, dtype=jnp.int32)

        (conv_ref, rec_ref), out_ref = gdn_attention_ref(
            qkv=qkv,
            b=b,
            a=a,
            states=(init_conv, init_rec),
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            distribution=distribution,
            seq_lens=seq_lens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )

        for rep in range(3):
            (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
                qkv=qkv,
                b=b,
                a=a,
                states=(init_conv.copy(), init_rec.copy()),
                conv_weight=conv_weight,
                conv_bias=conv_bias,
                a_log=a_log,
                dt_bias=dt_bias,
                query_start_loc=q_loc,
                state_indices=state_indices,
                distribution=distribution,
                seq_lens=seq_lens,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                decode_tile_size=decode_tile,
            )
            rec_np = np.asarray(rec_out, dtype=np.float32)
            ref_np = np.asarray(rec_ref, dtype=np.float32)
            init_np = np.asarray(init_rec, dtype=np.float32)
            bad_blocks = np.where(
                np.max(np.abs(rec_np - ref_np), axis=(1, 2, 3)) > 1e-5
            )[0]
            if bad_blocks.size > 0:
                blk = int(bad_blocks[0])
                src_blk = blk + 2 * decode_tile
                corrupted_mask = np.abs(rec_np[blk] - ref_np[blk]) > 1e-5
                hit = (
                    float(
                        np.mean(
                            rec_np[blk][corrupted_mask]
                            == init_np[src_blk][corrupted_mask]
                        )
                    )
                    if src_blk < num_seqs and np.any(corrupted_mask)
                    else 0.0
                )
                self.fail(
                    f"rep={rep} state_dtype={state_dtype} tile={decode_tile}: "
                    f"{bad_blocks.size}/{num_seqs} blocks corrupted "
                    f"(blocks={bad_blocks.tolist()}); block {blk} matches "
                    f"init_rec[{src_blk}] on {hit:.1%} of corrupted elements "
                    f"({int(np.sum(corrupted_mask))} elements)."
                )
            np.testing.assert_allclose(conv_out, conv_ref, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(out, out_ref, rtol=1e-5, atol=1e-5)

    # The flag-off clamp would shrink `decode_tile` below the tiling pick.
    @mock.patch.object(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", True)
    def test_batched_decode_initial_state_parity_fp32(self):
        self._run_batched_decode_initial_state_parity(jnp.dtype(jnp.float32))

    @mock.patch.object(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", True)
    def test_batched_decode_initial_state_parity_bf16(self):
        self._run_batched_decode_initial_state_parity(jnp.dtype(jnp.bfloat16))

    def test_spec_window_checkpoints_multi_tile(self):
        """Multi-tile spec verify (W=4) matches reference across repeats."""
        n_kq, n_v, d_k, d_v, kernel_size = 4, 8, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        window = 4
        num_seqs = 12
        batch_size = num_seqs * window
        num_blocks = num_seqs * window + 8

        decode_tile, _ = tiling.get_tile_sizes(
            batch_size=batch_size,
            num_seqs=num_seqs,
            padded_batch_size=batch_size,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            conv_state_dim_size=dim,
            act_out_dtype=jnp.dtype(jnp.bfloat16),
            recurrent_state_dtype=jnp.dtype(jnp.float32),
            num_lanes=pltpu.get_tpu_info().num_lanes,
            decode_vmem_limit_bytes=config.GDNConfig.get_vmem_limit_bytes(window),
            mixed_vmem_limit_bytes=config.GDNConfig.get_vmem_limit_bytes(),
            window_size=window,
        )
        self.assertGreaterEqual(decode_tile, 2)
        self.assertGreaterEqual((num_seqs + decode_tile - 1) // decode_tile, 3)

        rngs = iter(jax.random.split(jax.random.key(314), 10))
        qkv = jax.random.normal(next(rngs), (batch_size, dim), dtype=jnp.bfloat16)
        b = jax.random.normal(next(rngs), (batch_size, n_v), dtype=jnp.bfloat16)
        a = jax.random.normal(next(rngs), (batch_size, n_v), dtype=jnp.bfloat16)
        conv_w = jax.random.normal(
            next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
        )
        conv_b = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
        a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        init_conv = jax.random.normal(
            next(rngs), (num_blocks, kernel_size - 1, dim), dtype=jnp.float32
        )
        init_rec = jax.random.normal(
            next(rngs), (num_blocks, n_v, d_k, d_v), dtype=jnp.float32
        )

        q_loc = jnp.arange(0, batch_size + 1, window, dtype=jnp.int32)
        state_indices = jnp.arange(num_seqs, dtype=jnp.int32) * window
        read_offsets = jnp.array([s % window for s in range(num_seqs)], dtype=jnp.int32)
        distribution = jnp.array([num_seqs, num_seqs, num_seqs], dtype=jnp.int32)
        seq_lens = jnp.full((num_seqs,), window + 10, dtype=jnp.int32)

        (conv_ref, rec_ref), out_ref = gdn_attention_spec_ref(
            qkv=qkv,
            b=b,
            a=a,
            states=(init_conv, init_rec),
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            read_offsets=read_offsets,
            num_spec_seqs=num_seqs,
            seq_lens=seq_lens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )

        for _ in range(3):
            (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
                qkv=qkv,
                b=b,
                a=a,
                states=(init_conv.copy(), init_rec.copy()),
                conv_weight=conv_w,
                conv_bias=conv_b,
                a_log=a_log,
                dt_bias=dt_bias,
                query_start_loc=q_loc,
                state_indices=state_indices,
                distribution=distribution,
                seq_lens=seq_lens,
                read_offsets=read_offsets,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                num_spec_tokens=window - 1,
            )
            np.testing.assert_allclose(out, out_ref, rtol=1e-2, atol=1e-2)
            for s in range(num_seqs):
                base = int(state_indices[s])
                np.testing.assert_allclose(
                    conv_out[base : base + window],
                    conv_ref[base : base + window],
                    rtol=1e-2,
                    atol=1e-2,
                )
                np.testing.assert_allclose(
                    rec_out[base : base + window],
                    rec_ref[base : base + window],
                    rtol=1e-2,
                    atol=1e-2,
                )

    def test_per_seq_boundary_read_after_write(self):
        """PER_SEQ multi-tile sequences preserve initial state and final writeback."""
        n_kq, n_v, d_k, d_v, kernel_size = 4, 8, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        # One-tile sequences between two-tile ones put a store at tile p and a
        # load at tile p + 2 on the same slot of the old shared ring.
        lengths = [64, 32, 64, 32, 64, 32]
        num_seqs = len(lengths)
        batch_size = sum(lengths)

        rngs = iter(jax.random.split(jax.random.key(2718), 10))
        qkv = jax.random.normal(next(rngs), (batch_size, dim), dtype=jnp.bfloat16)
        b = jax.random.normal(next(rngs), (batch_size, n_v), dtype=jnp.bfloat16)
        a = jax.random.normal(next(rngs), (batch_size, n_v), dtype=jnp.bfloat16)
        conv_w = jax.random.normal(
            next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
        )
        conv_b = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
        a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        init_conv = jax.random.normal(
            next(rngs), (num_seqs, kernel_size - 1, dim), dtype=jnp.float32
        )
        init_rec = jax.random.normal(
            next(rngs), (num_seqs, n_v, d_k, d_v), dtype=jnp.float32
        )

        q_loc = jnp.array([0, *np.cumsum(lengths)], dtype=jnp.int32)
        state_indices = jnp.arange(num_seqs, dtype=jnp.int32)
        distribution = jnp.array([0, num_seqs, num_seqs], dtype=jnp.int32)
        seq_lens = jnp.array(lengths, dtype=jnp.int32) + 10

        (conv_ref, rec_ref), out_ref = gdn_attention_ref(
            qkv=qkv,
            b=b,
            a=a,
            states=(init_conv, init_rec),
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            distribution=distribution,
            seq_lens=seq_lens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )

        for _ in range(3):
            (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
                qkv=qkv,
                b=b,
                a=a,
                states=(init_conv.copy(), init_rec.copy()),
                conv_weight=conv_w,
                conv_bias=conv_b,
                a_log=a_log,
                dt_bias=dt_bias,
                query_start_loc=q_loc,
                state_indices=state_indices,
                distribution=distribution,
                seq_lens=seq_lens,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                mixed_tile_size=32,
            )
            np.testing.assert_allclose(out, out_ref, rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(conv_out, conv_ref, rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(rec_out, rec_ref, rtol=1e-2, atol=1e-2)

    def test_qwen3_5_397b_parallelism_execution(self):
        """Executes dynamic-tiled GDN across Qwen3.5-397B head splits and DCP=4."""
        d_k, d_v, kernel_size = 128, 128, 4
        rng = jax.random.key(42)

        for n_kq, n_v, num_seqs, num_spec_tokens, prefill_len, num_decodes in [
            (2, 8, 16, 3, 16, 0),  # TP8 DCP=4 c=16 MTP=3: 16-tok prefill in B=16
            (2, 8, 16, 3, 0, 16),  # TP8 DCP=4 c=16 MTP=3 warmup: 16 decodes, B=16
            (8, 24, 16, 0, 12, 4),  # 27B TP2: 24 heads -> B=4 (was 5, truncated C)
            (8, 32, 16, 0, 12, 4),  # DP4TP2: 4 decodes + 12-tok prefill in B=16
            (16, 64, 16, 0, 12, 4),  # DP8: 4 decodes + 12-tok prefill in B=16
        ]:
            with self.subTest(n_kq=n_kq, n_v=n_v, num_spec_tokens=num_spec_tokens):
                dim = 2 * n_kq * d_k + n_v * d_v
                window = num_spec_tokens + 1
                batch_size = num_decodes + prefill_len
                num_blocks = num_seqs * window + 4
                k1, k2, k3, k4, k5, k6, k7, k8, k9, rng = jax.random.split(rng, 10)
                init_conv = jax.random.normal(
                    k8, (num_blocks, kernel_size - 1, dim), dtype=jnp.float32
                )
                init_rec = jax.random.normal(
                    k9, (num_blocks, n_v, d_k, d_v), dtype=jnp.float32
                )
                active_seqs = num_decodes + (1 if prefill_len > 0 else 0)
                state_indices = jnp.arange(num_seqs, dtype=jnp.int32) * window
                common_kwargs = dict(
                    qkv=jax.random.normal(k1, (batch_size, dim), dtype=jnp.bfloat16),
                    b=jax.random.normal(k2, (batch_size, n_v), dtype=jnp.bfloat16),
                    a=jax.random.normal(k3, (batch_size, n_v), dtype=jnp.bfloat16),
                    conv_weight=jax.random.normal(
                        k4, (dim, 1, kernel_size), dtype=jnp.bfloat16
                    ),
                    conv_bias=jax.random.normal(k5, (dim,), dtype=jnp.bfloat16),
                    a_log=jax.random.normal(k6, (n_v,), dtype=jnp.float32),
                    dt_bias=jax.random.normal(k7, (n_v,), dtype=jnp.float32),
                    query_start_loc=jnp.array(
                        list(range(num_decodes + 1))
                        + [batch_size] * (num_seqs - num_decodes),
                        dtype=jnp.int32,
                    ),
                    state_indices=state_indices,
                    distribution=jnp.array(
                        [num_decodes, num_decodes, active_seqs], dtype=jnp.int32
                    ),
                    seq_lens=jnp.array(
                        [10] * num_decodes
                        + ([prefill_len + 10] if prefill_len > 0 else [])
                        + [0] * (num_seqs - active_seqs),
                        dtype=jnp.int32,
                    ),
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                )
                (conv_ref, rec_ref), out_ref = gdn_attention_ref(
                    states=(init_conv, init_rec),
                    **common_kwargs,
                )
                with mock.patch.object(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", True):
                    # Fresh jit: the shared jitted wrapper caches by static
                    # args and shapes, not by the flag it reads at trace time.
                    fn_dyn = jax.jit(
                        wrapper.fused_conv1d_gdn.__wrapped__,
                        static_argnames=[
                            "n_kq",
                            "n_v",
                            "d_k",
                            "d_v",
                            "kernel_size",
                            "num_spec_tokens",
                        ],
                    )
                    (conv_out, rec_out), out = fn_dyn(
                        states=(init_conv.copy(), init_rec.copy()),
                        read_offsets=(
                            jnp.zeros((num_seqs,), dtype=jnp.int32)
                            if num_spec_tokens > 0
                            else None
                        ),
                        num_spec_tokens=num_spec_tokens,
                        **common_kwargs,
                    )
                np.testing.assert_allclose(out, out_ref, rtol=2e-2, atol=2e-2)
                for s in range(active_seqs):
                    slot = int(state_indices[s])
                    np.testing.assert_allclose(
                        conv_out[slot], conv_ref[slot], rtol=2e-2, atol=2e-2
                    )
                    np.testing.assert_allclose(
                        rec_out[slot], rec_ref[slot], rtol=3e-2, atol=3e-2
                    )
