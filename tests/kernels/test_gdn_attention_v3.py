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
from types import SimpleNamespace
from typing import Any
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
    window_tile,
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

    def test_tile_sizes_with_split_state_slots_at_w1(self):
        """W=1 decode tiles count 1 input and 1 output state slot per sequence."""
        d_k, d_v, kernel_size = 128, 128, 4
        bf16 = jnp.dtype(jnp.bfloat16)
        f32 = jnp.dtype(jnp.float32)
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            limit_w1 = config.GDNConfig.get_vmem_limit_bytes(1)
            # One state slot per sequence would pick T=8 and T=4 here.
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
                    if a.window_ref is not None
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

    def test_window_tile_scope_and_vmem_invariance(self) -> None:
        """Checks use_window_tile gating and VMEM estimate invariance."""
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            dtypes = config.Dtypes(
                act_in=jnp.dtype(jnp.float32),
                act_out=jnp.dtype(jnp.bfloat16),
                compute=jnp.dtype(jnp.float32),
                recurrent_state=jnp.dtype(jnp.float32),
                conv_state=jnp.dtype(jnp.float32),
            )

            def _make_cfg(**overrides: object) -> config.GDNConfig:
                """Builds a baseline GDNConfig with overrides."""
                base_kw: dict[str, Any] = {
                    "mode": config.GDNMode.BATCHED,
                    "dtypes": dtypes,
                    "batch_size": 16,
                    "dim_size": 5120,
                    "kernel_size": 4,
                    "tile_size": 4,
                    "num_kq_heads": 8,
                    "num_v_heads": 24,
                    "kq_head_dim": 128,
                    "v_head_dim": 128,
                    "window_size": 4,
                    "attention_mode": config.AttentionMode.GDN,
                }
                base_kw.update(overrides)
                return config.GDNConfig(**base_kw)

            tpu_info = pltpu.get_tpu_info()
            num_lanes = tpu_info.num_lanes
            num_sublanes = tpu_info.num_sublanes
            for active_overrides in ({}, {"attention_mode": config.AttentionMode.KDA}):
                cfg_active = _make_cfg(**active_overrides)
                self.assertTrue(cfg_active.use_window_tile)
                scratch_dict = cfg_active.get_scratch_shape_dict()
                self.assertNotIn("window_state_scratch_ref", scratch_dict)
                self.assertIsNone(scratch_dict["carry_recurrent_scratch_ref"])
                self.assertIsNone(scratch_dict["carry_conv_scratch_ref"])
                spec_active = tiling.VmemTileSpec.from_config(
                    cfg=cfg_active,
                    conv_state_dim_size=cfg_active.dim_size,
                    num_lanes=num_lanes,
                )
                self.assertEqual(
                    tiling.get_declared_vmem_bytes(spec_active),
                    get_vmem_declared_bytes(
                        cfg_active,
                        conv_state_dim_size=cfg_active.dim_size,
                        num_lanes=num_lanes,
                        num_sublanes=num_sublanes,
                    ),
                )

            for overrides in (
                {"window_size": 1},
                {"kq_head_dim": 64},
                {"v_head_dim": 64},
                {"mode": config.GDNMode.PER_SEQ},
            ):
                cfg_off = _make_cfg(**overrides)
                self.assertFalse(cfg_off.use_window_tile)
                self.assertNotIn(
                    "window_state_scratch_ref", cfg_off.get_scratch_shape_dict()
                )

            d_k, d_v, kernel_size, window = 128, 128, 4, 4
            head_configs = [
                *(
                    (config.AttentionMode.GDN, pair)
                    for pair in ((2, 8), (8, 24), (8, 32), (16, 64))
                ),
                *(
                    (config.AttentionMode.KDA, pair)
                    for pair in ((3, 3), (4, 4), (12, 12), (32, 32))
                ),
            ]
            for (attn_mode, (n_kq, n_v)), state_dtype, dec_tile in itertools.product(
                head_configs, (jnp.bfloat16, jnp.float32), (1, 2, 4, 8)
            ):
                dim = 2 * n_kq * d_k + n_v * d_v
                rec_bytes = jnp.dtype(state_dtype).itemsize
                common: dict[str, Any] = {
                    "tile_b": dec_tile,
                    "chunk_sz": window,
                    "n_kq": n_kq,
                    "n_v": n_v,
                    "d_k": d_k,
                    "d_v": d_v,
                    "kernel_size": kernel_size,
                    "act_out_bytes": 2,
                    "rec_state_bytes": rec_bytes,
                    "num_lanes": num_lanes,
                    "conv_state_dim_size": dim,
                    "is_decode": True,
                    "window_size": window,
                    "attention_mode": attn_mode,
                }
                spec_w1 = tiling.VmemTileSpec(
                    **{**common, "chunk_sz": 1, "window_size": 1}
                )
                spec_w2 = tiling.VmemTileSpec(
                    **{**common, "chunk_sz": 2, "window_size": 2}
                )
                spec_w4 = tiling.VmemTileSpec(**common)
                decl_w1 = tiling.get_declared_vmem_bytes(spec_w1)
                decl_w2 = tiling.get_declared_vmem_bytes(spec_w2)
                decl_w4 = tiling.get_declared_vmem_bytes(spec_w4)
                self.assertEqual(decl_w4 - decl_w2, 2 * (decl_w2 - decl_w1))

    def test_window_tile_rejects_per_seq_mode(self) -> None:
        """Fails closed when window_tile.run is called with GDNMode.PER_SEQ."""
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            dtypes = config.Dtypes(
                act_in=jnp.dtype(jnp.float32),
                act_out=jnp.dtype(jnp.bfloat16),
                compute=jnp.dtype(jnp.float32),
                recurrent_state=jnp.dtype(jnp.float32),
                conv_state=jnp.dtype(jnp.float32),
            )
            cfg = config.GDNConfig(
                mode=config.GDNMode.PER_SEQ,
                dtypes=dtypes,
                batch_size=1,
                dim_size=384,
                kernel_size=4,
                tile_size=4,
                num_kq_heads=1,
                num_v_heads=1,
                kq_head_dim=128,
                v_head_dim=128,
                window_size=4,
            )
            dummy: Any = SimpleNamespace()
            slot_refs = window_tile.WindowSlotRefs(
                qkv=dummy,
                b=dummy,
                a=dummy,
                rec_in=dummy,
                out=dummy,
                rec_out=dummy,
                metadata=dummy,
            )
            weight_args = window_tile.WindowWeightArgs(
                a_log=jnp.zeros((1,), dtype=jnp.float32),
                dt_bias=jnp.zeros((1,), dtype=jnp.float32),
            )
            with self.assertRaisesRegex(ValueError, "GDNMode.BATCHED"):
                window_tile.run(
                    slot_refs,
                    weight_args,
                    cfg=cfg,
                    p_id=jnp.array(0, dtype=jnp.int32),
                )


class GDNStatePipelineRaceTest(parameterized.TestCase):
    """CPU interpret-mode checks of the state DMA pipeline."""

    def test_state_pipeline_has_no_dma_race(self):
        """Pallas interpret-mode vector-clock detector finds zero DMA races."""
        n_kq, n_v, d_k, d_v, kernel_size = 1, 2, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        # 6 decode sequences, then 3 one-token prefill sequences (one PER_SEQ tile
        # each), so both kernels reuse a slot two steps later.
        num_decode = 6
        num_seqs = 9
        decode_tile = 2  # 3 pipeline steps: step 2 reuses step 0's slot.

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

        # OSS jax 0.11.x has no InterpretParams.on_race, so read the detector's
        # verdict before each pallas_call clears the shared state. Also resolve
        # granule_view's BitcastTransform and ReshapeTransform in CPU interpret
        # mode, which otherwise assumes NDIndexer-only DMA transforms. Delete the
        # shim once JAX interpret mode resolves bitcast and reshape refs.
        mosaic_interpret = sys.modules[pltpu.reset_tpu_interpret_mode_state.__module__]
        interpret_utils = mosaic_interpret.interpret_utils
        shared_memory = sys.modules[f"{mosaic_interpret.__package__}.shared_memory"]
        races_per_call: list[bool] = []
        orig_clear = mosaic_interpret._clear_shared_memory
        orig_store = shared_memory.SharedMemory.store_buffer_content

        def _record_and_clear():
            races = getattr(mosaic_interpret, "races", None)
            if races is not None:
                races_per_call.append(bool(races.races_found))
            orig_clear()

        # granule_view = ref.bitcast(uint32).reshape(*lead, -1, 1, 128) over the
        # 3 state dims. Resolve ref ranges on the lead axes only: drop the state
        # dims at the first view and the granule dims after it, requiring a
        # full-state block; Buffer._normalize_range re-expands the state dims.
        def _resolve_to_range(transforms):
            ret, viewed = (), False
            for t in transforms:
                if isinstance(t, indexing.NDIndexer):
                    idx = tuple(
                        interpret_utils._transform_slice_or_index(i) for i in t.indices
                    )
                    if viewed:
                        full = tuple(slice(0, d, 1) for d in t.shape[-3:])
                        assert idx[-3:] == full, f"partial-state ref: {idx}"
                        idx = idx[:-3]
                    ret = interpret_utils._compose_slice_or_index(ret, idx)
                elif isinstance(
                    t, (state_types.BitcastTransform, state_types.ReshapeTransform)
                ):
                    if not viewed:
                        ret, viewed = ret[:-3], True
                else:
                    raise NotImplementedError(f"unsupported ref transform: {t}")
            return ret

        def _store_buffer_content(buf_self, key, rnge, value, *args, **kwargs):
            # Bitcast DMAs move raw bits between equal-width dtypes only.
            buff_dtype = buf_self.mem[key].dtype
            assert value.itemsize == buff_dtype.itemsize, (value.dtype, buff_dtype)
            return orig_store(
                buf_self, key, rnge, value.view(buff_dtype), *args, **kwargs
            )

        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        pltpu.reset_tpu_interpret_mode_state()
        mosaic_interpret._clear_shared_memory = _record_and_clear
        try:
            with (
                use_abstract_mesh(mesh),
                mock.patch.object(envs, "TPU_ENABLE_GDN_DYNAMIC_TILING", False),
                mock.patch.object(interpret_utils, "to_range", _resolve_to_range),
                mock.patch.object(
                    shared_memory.SharedMemory,
                    "store_buffer_content",
                    _store_buffer_content,
                ),
                pltpu.force_tpu_interpret_mode(
                    pltpu.InterpretParams(
                        detect_races=True,
                        dma_execution_mode="eager",
                        skip_floating_point_ops=False,
                        vector_clock_size=128,
                    )
                ),
            ):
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
            self.assertTrue(races_per_call)
            self.assertFalse(
                any(races_per_call),
                f"DMA race detected across pallas_call phases: {races_per_call}",
            )
        finally:
            mosaic_interpret._clear_shared_memory = orig_clear
            pltpu.reset_tpu_interpret_mode_state()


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


_SEQ_LEN_OFFSETS = (16, 12, 8, 0)


@dataclasses.dataclass(frozen=True)
class _VerifySpec:
    """Geometry and precision bundle for two-step verify-window test inputs."""

    seed: int
    n_kq: int
    n_v: int
    window: int
    state_dtype: jnp.dtype
    attention_mode: config.AttentionMode = config.AttentionMode.GDN
    gate_lower_bound: float | None = None
    beta_scale: float = 1.0
    compute_precision: jnp.dtype = jnp.float32
    include_zero_len: bool = False


@dataclasses.dataclass(frozen=True)
class _InterpretCase:
    """Test case bundle for CPU Pallas interpret=True parity tests."""

    attention_mode: config.AttentionMode
    compute_precision: jnp.dtype
    beta_scale: float
    include_zero_len: bool


def _build_verify_inputs(
    spec: _VerifySpec,
) -> tuple[dict[str, Any], dict[str, Any], tuple[jax.Array, jax.Array]]:
    """Builds two-step ragged verify-window inputs with non-zero states."""
    d_k, d_v, kernel_size = 128, 128, 4
    is_kda = spec.attention_mode == config.AttentionMode.KDA
    gate_dim = spec.n_v * d_k if is_kda else spec.n_v
    dt_bias_shape = (spec.n_v, d_k) if is_kda else (spec.n_v,)
    num_spec_tokens = spec.window - 1
    second_len = 0 if spec.include_zero_len else 1
    spec_lengths_1 = [
        spec.window,
        second_len,
        max(1, spec.window - 1),
        max(1, spec.window // 2),
    ]
    spec_lengths_2 = [max(1, spec.window - 1), spec.window, 1, spec.window]
    num_seqs = len(spec_lengths_1)
    num_blocks = 1 + num_seqs * spec.window
    conv_dim = 2 * spec.n_kq * d_k + spec.n_v * d_v

    state_indices = jnp.array(
        [1 + i * spec.window for i in range(num_seqs)], dtype=jnp.int32
    )
    read_offsets_1 = jnp.array(
        [(i + 1) % spec.window for i in range(num_seqs)], dtype=jnp.int32
    )
    read_offsets_2 = jnp.array(
        [
            read_offsets_1[i] if length == 0 else length - 1
            for i, length in enumerate(spec_lengths_1)
        ],
        dtype=jnp.int32,
    )
    seq_lens_1 = jnp.array(
        [_SEQ_LEN_OFFSETS[i] + spec_lengths_1[i] for i in range(num_seqs)],
        dtype=jnp.int32,
    )
    seq_lens_2 = seq_lens_1 + jnp.array(spec_lengths_2, dtype=jnp.int32)
    distribution = jnp.array([num_seqs, num_seqs, num_seqs], dtype=jnp.int32)

    rngs = iter(jax.random.split(jax.random.key(spec.seed), 16))
    conv_state = jax.random.normal(
        next(rngs), (num_blocks, kernel_size - 1, conv_dim), dtype=jnp.float32
    )
    recurrent_state = jax.random.normal(
        next(rngs), (num_blocks, spec.n_v, d_k, d_v), dtype=spec.state_dtype
    )
    conv_weight = jax.random.normal(
        next(rngs), (conv_dim, 1, kernel_size), dtype=jnp.bfloat16
    )
    conv_bias = jax.random.normal(next(rngs), (conv_dim,), dtype=jnp.bfloat16)
    a_log = jax.random.normal(next(rngs), (spec.n_v,), dtype=jnp.float32)
    dt_bias = jax.random.normal(next(rngs), dt_bias_shape, dtype=jnp.float32)

    def _step_kwargs(
        lengths: list[int],
        read_offsets: jax.Array,
        seq_lens: jax.Array,
    ) -> dict[str, Any]:
        """Builds per-step activation and metadata kwargs."""
        num_tokens = sum(lengths)
        q_loc = jnp.array(np.concatenate([[0], np.cumsum(lengths)]), dtype=jnp.int32)
        return {
            "qkv": jax.random.normal(
                next(rngs), (num_tokens, conv_dim), dtype=jnp.bfloat16
            ),
            "b": jax.random.normal(
                next(rngs), (num_tokens, spec.n_v), dtype=jnp.bfloat16
            ),
            "a": jax.random.normal(
                next(rngs), (num_tokens, gate_dim), dtype=jnp.bfloat16
            ),
            "conv_weight": conv_weight,
            "conv_bias": conv_bias,
            "a_log": a_log,
            "dt_bias": dt_bias,
            "query_start_loc": q_loc,
            "state_indices": state_indices,
            "distribution": distribution,
            "seq_lens": seq_lens,
            "read_offsets": read_offsets,
            "n_kq": spec.n_kq,
            "n_v": spec.n_v,
            "d_k": d_k,
            "d_v": d_v,
            "kernel_size": kernel_size,
            "num_spec_tokens": num_spec_tokens,
            "compute_precision": spec.compute_precision,
            "attention_mode": spec.attention_mode,
            "gate_lower_bound": spec.gate_lower_bound,
            "beta_scale": spec.beta_scale,
        }

    kwargs_1 = _step_kwargs(spec_lengths_1, read_offsets_1, seq_lens_1)
    kwargs_2 = _step_kwargs(spec_lengths_2, read_offsets_2, seq_lens_2)
    return kwargs_1, kwargs_2, (conv_state, recurrent_state)


def _run_interpret_inner_kernel(
    cfg: config.GDNConfig,
    inputs: tuple[jax.Array, ...],
    metadata: memory_ref.MetadataRef,
    weight_refs: memory_ref.WeightRefs,
    *,
    use_window: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Runs wrapper.inner_kernel inside Pallas interpret=True."""
    pl = jax.experimental.pallas
    qkv, b, a, conv_in, rec_in_u32 = inputs
    vmem_spec = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
    slot_refs_in = (qkv, b, a, conv_in, rec_in_u32)

    def _kern(
        slot_tuple: tuple[Any, ...],
        meta_ref: memory_ref.MetadataRef,
        weights_r: memory_ref.WeightRefs,
        out_ref: jax.Ref,
        state_out_tuple: tuple[jax.Ref, jax.Ref],
    ) -> None:
        """Executes full wrapper.inner_kernel on VMEM slots."""
        qkv_r, b_r, a_r, conv_in_r, rec_in_r = slot_tuple
        conv_out_ref, rec_out_ref = state_out_tuple
        wrapper.inner_kernel(
            qkv_slot_ref=qkv_r,
            b_slot_ref=b_r,
            a_slot_ref=a_r,
            conv_state_in_slot_ref=conv_in_r,
            recurrent_in_slot_ref=rec_in_r,
            out_slot_ref=out_ref,
            conv_state_out_slot_ref=conv_out_ref,
            recurrent_out_slot_ref=rec_out_ref,
            metadata_ref=meta_ref,
            weights_ref=weights_r,
            carry_conv_scratch_ref=None,
            carry_recurrent_scratch_ref=None,
            cfg=cfg,
            p_id=jnp.array(0, dtype=jnp.int32),
        )

    out_shapes = (
        jax.ShapeDtypeStruct(
            (cfg.seq_tile_size, cfg.chunk_size, cfg.num_v_heads, cfg.v_head_dim),
            jnp.bfloat16,
        ),
        (
            jax.ShapeDtypeStruct(
                (
                    cfg.seq_tile_size,
                    cfg.window_size,
                    cfg.prev_kernel_size,
                    1,
                    cfg.dim_size,
                ),
                jnp.float32,
            ),
            jax.ShapeDtypeStruct(
                (
                    cfg.seq_tile_size,
                    cfg.chunk_size,
                    cfg.num_v_heads,
                    cfg.kq_head_dim,
                    cfg.v_head_dim,
                ),
                jnp.uint32,
            ),
        ),
    )
    in_specs = (
        tuple(vmem_spec for _ in slot_refs_in),
        jax.tree.map(
            lambda _: pl.BlockSpec(memory_space=pltpu.MemorySpace.SMEM),
            metadata,
        ),
        jax.tree.map(lambda _: vmem_spec, weight_refs),
    )
    call_fn = pl.pallas_call(
        _kern,
        out_shape=out_shapes,
        in_specs=in_specs,
        out_specs=(vmem_spec, (vmem_spec, vmem_spec)),
        interpret=True,
    )
    if use_window:
        with mock.patch.object(
            wrapper.window_tile, "run", wraps=wrapper.window_tile.run
        ) as run_spy_win:
            out_a, (conv_a, rec_a) = call_fn(slot_refs_in, metadata, weight_refs)
            if run_spy_win.call_count < 1:
                msg = "expected window_tile.run to be called when use_window=True"
                raise AssertionError(msg)
            return out_a, conv_a, rec_a
    with (
        mock.patch.object(
            config.GDNConfig,
            "use_window_tile",
            new=property(lambda _: False),
        ),
        mock.patch.object(
            wrapper.window_tile, "run", wraps=wrapper.window_tile.run
        ) as run_spy_base,
    ):
        out_b, (conv_b, rec_b) = call_fn(slot_refs_in, metadata, weight_refs)
        if run_spy_base.call_count != 0:
            msg = "expected window_tile.run not to be called when use_window=False"
            raise AssertionError(msg)
        return out_b, conv_b, rec_b


class GDNWindowTileInterpretTest(parameterized.TestCase):
    """CPU Pallas interpret=True parity checks through wrapper.inner_kernel."""

    @parameterized.parameters(
        _InterpretCase(
            config.AttentionMode.GDN, jnp.float32, 1.0, include_zero_len=False
        ),
        _InterpretCase(
            config.AttentionMode.GDN, jnp.bfloat16, 1.0, include_zero_len=True
        ),
        _InterpretCase(
            config.AttentionMode.KDA, jnp.float32, 2.0, include_zero_len=False
        ),
        _InterpretCase(
            config.AttentionMode.KDA, jnp.bfloat16, 2.0, include_zero_len=True
        ),
    )
    def test_window_tile_cpu_interpret_parity_gdn_kda_bf16_and_zero_len(
        self,
        case: _InterpretCase,
    ) -> None:
        """Verifies wrapper.inner_kernel parity with window_tile on/off on CPU."""
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            n_kq, n_v, d_k, d_v, window, tile_b = 1, 2, 128, 128, 3, 2
            kernel_size = 4
            is_kda = case.attention_mode == config.AttentionMode.KDA
            dim = 2 * n_kq * d_k + n_v * d_v
            cfg = config.GDNConfig(
                mode=config.GDNMode.BATCHED,
                dtypes=config.Dtypes(
                    act_in=jnp.dtype(jnp.bfloat16),
                    act_out=jnp.dtype(jnp.bfloat16),
                    compute=jnp.dtype(case.compute_precision),
                    recurrent_state=jnp.dtype(jnp.float32),
                    conv_state=jnp.dtype(jnp.float32),
                ),
                batch_size=tile_b * window,
                dim_size=dim,
                kernel_size=kernel_size,
                tile_size=tile_b,
                num_kq_heads=n_kq,
                num_v_heads=n_v,
                kq_head_dim=d_k,
                v_head_dim=d_v,
                window_size=window,
                attention_mode=case.attention_mode,
                beta_scale=case.beta_scale,
                gate_lower_bound=-5.0 if is_kda else None,
            )

            gate_dim = n_v * d_k if is_kda else cfg.aligned_num_v_heads
            rngs = iter(jax.random.split(jax.random.key(42 if not is_kda else 99), 10))
            rec_in = jax.random.normal(
                next(rngs), (tile_b, 1, n_v, d_k, d_v), dtype=jnp.float32
            )
            dt_shape = (n_v, d_k) if is_kda else (n_v,)
            inputs = (
                jax.random.normal(
                    next(rngs), (tile_b, window, 1, dim), dtype=jnp.bfloat16
                ),
                jax.random.normal(
                    next(rngs),
                    (tile_b, window, 1, cfg.aligned_num_v_heads),
                    dtype=jnp.bfloat16,
                ),
                jax.random.normal(
                    next(rngs), (tile_b, window, 1, gate_dim), dtype=jnp.bfloat16
                ),
                jax.random.normal(
                    next(rngs),
                    (tile_b, 1, kernel_size - 1, 1, dim),
                    dtype=jnp.float32,
                ),
                jax.lax.bitcast_convert_type(rec_in, jnp.uint32),
            )
            weight_refs = memory_ref.WeightRefs(
                conv=memory_ref.ConvWeightsRef(
                    weight=jax.random.normal(
                        next(rngs), (kernel_size, 1, dim), dtype=jnp.bfloat16
                    ),
                    bias=jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16),
                ),
                gdn=memory_ref.GDNWeightsRef(
                    a_log=jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32),
                    dt_bias=jax.random.normal(next(rngs), dt_shape, dtype=jnp.float32),
                ),
            )
            r_sizes = jnp.array(
                [window, 0 if case.include_zero_len else 2], dtype=jnp.int32
            )
            metadata = memory_ref.MetadataRef(
                num_tiles=jnp.array([1], dtype=jnp.int32),
                p_id_to_s_idx=jnp.array([[0, 1]], dtype=jnp.int32),
                p_id_to_r_base=jnp.array([[0, 0]], dtype=jnp.int32),
                p_id_to_r_size=r_sizes.reshape(1, tile_b),
                p_id_is_first_tile=jnp.array([[True, True]], dtype=jnp.bool_),
                p_id_is_last_tile=jnp.array([[True, True]], dtype=jnp.bool_),
                s_idx_has_initial_state=jnp.array([True, True], dtype=jnp.bool_),
                s_idx_to_state_indices=jnp.array([0, 1], dtype=jnp.int32),
                s_idx_to_read_offset=jnp.array([0, 0], dtype=jnp.int32),
            )

            out_win, conv_win, rec_win = _run_interpret_inner_kernel(
                cfg, inputs, metadata, weight_refs, use_window=True
            )
            out_ref, conv_ref, rec_ref = _run_interpret_inner_kernel(
                cfg, inputs, metadata, weight_refs, use_window=False
            )
            np.testing.assert_array_equal(np.asarray(conv_win), np.asarray(conv_ref))
            # Pallas CPU interpret differs slightly from XLA TPU on bf16 FMA.
            tol = 1e-5 if case.compute_precision == jnp.float32 else 2e-2
            for idx, r_sz in enumerate(r_sizes.tolist()):
                if r_sz == 0:
                    np.testing.assert_array_equal(
                        np.asarray(out_win[idx, 0]), np.asarray(out_ref[idx, 0])
                    )
                    np.testing.assert_array_equal(
                        np.asarray(rec_win[idx, 0]), np.asarray(rec_ref[idx, 0])
                    )
                    continue
                np.testing.assert_allclose(
                    np.asarray(out_win[idx, :r_sz], dtype=np.float32),
                    np.asarray(out_ref[idx, :r_sz], dtype=np.float32),
                    rtol=tol,
                    atol=tol,
                )
                w_rec = jax.lax.bitcast_convert_type(rec_win[idx, :r_sz], jnp.float32)
                r_rec = jax.lax.bitcast_convert_type(rec_ref[idx, :r_sz], jnp.float32)
                np.testing.assert_allclose(
                    np.asarray(w_rec, dtype=np.float32),
                    np.asarray(r_rec, dtype=np.float32),
                    rtol=tol,
                    atol=tol,
                )

    def test_inner_kernel_rejects_window_tile_with_carry_scratch(self) -> None:
        """Fails closed when wrapper.inner_kernel gets carry_recurrent_scratch."""
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            cfg = config.GDNConfig(
                mode=config.GDNMode.BATCHED,
                dtypes=config.Dtypes(
                    act_in=jnp.dtype(jnp.float32),
                    act_out=jnp.dtype(jnp.bfloat16),
                    compute=jnp.dtype(jnp.float32),
                    recurrent_state=jnp.dtype(jnp.float32),
                    conv_state=jnp.dtype(jnp.float32),
                ),
                batch_size=4,
                dim_size=384,
                kernel_size=4,
                tile_size=1,
                num_kq_heads=1,
                num_v_heads=1,
                kq_head_dim=128,
                v_head_dim=128,
                window_size=4,
            )
            dummy: Any = SimpleNamespace()
            with self.assertRaisesRegex(ValueError, "carry_recurrent_scratch_ref"):
                wrapper.inner_kernel(
                    qkv_slot_ref=dummy,
                    b_slot_ref=dummy,
                    a_slot_ref=dummy,
                    conv_state_in_slot_ref=dummy,
                    recurrent_in_slot_ref=dummy,
                    out_slot_ref=dummy,
                    conv_state_out_slot_ref=dummy,
                    recurrent_out_slot_ref=dummy,
                    metadata_ref=dummy,
                    weights_ref=dummy,
                    carry_conv_scratch_ref=None,
                    carry_recurrent_scratch_ref=dummy,
                    cfg=cfg,
                    p_id=jnp.array(0, dtype=jnp.int32),
                )


@pytest.mark.tpu_test
class GDNWindowTileTest(parameterized.TestCase):
    """Tests per-head window_tile recurrence for speculative verify windows."""

    def setUp(self) -> None:
        """Skips the test unless running on TPU."""
        super().setUp()
        if jax.default_backend() != "tpu":
            self.skipTest("Requires TPU backend")

    def _assert_bytes_equal(self, got: object, want: object, what: str) -> None:
        """Asserts that every array leaf in got and want is byte-identical."""
        got_leaves = jax.tree.leaves(got)
        want_leaves = jax.tree.leaves(want)
        self.assertLen(got_leaves, len(want_leaves), msg=what)
        for idx, (g_arr, w_arr) in enumerate(zip(got_leaves, want_leaves)):
            g_bytes = np.asarray(g_arr).view(np.uint8)
            w_bytes = np.asarray(w_arr).view(np.uint8)
            np.testing.assert_array_equal(
                g_bytes, w_bytes, err_msg=f"{what} leaf {idx}"
            )

    def _run_batched_and_window(
        self,
        kwargs: dict[str, Any],
        states: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[Any, jax.Array], tuple[Any, jax.Array]]:
        """Runs fused_conv1d_gdn with batched recurrence and with window_tile."""
        jax.clear_caches()
        with (
            mock.patch.object(
                config.GDNConfig,
                "use_window_tile",
                new=property(lambda _: False),
            ),
            mock.patch.object(
                wrapper.window_tile, "run", wraps=wrapper.window_tile.run
            ) as run_spy_base,
        ):
            fn_base = jax.jit(
                wrapper.fused_conv1d_gdn.__wrapped__,
                donate_argnames=("states",),
                static_argnames=wrapper.FUSED_CONV1D_GDN_STATIC_ARGNAMES,
            )
            res_base = fn_base(states=jax.tree.map(jnp.copy, states), **kwargs)
            jax.block_until_ready(res_base)
            self.assertEqual(run_spy_base.call_count, 0)
        jax.clear_caches()
        with mock.patch.object(
            wrapper.window_tile, "run", wraps=wrapper.window_tile.run
        ) as run_spy_win:
            res_win = wrapper.fused_conv1d_gdn(
                states=jax.tree.map(jnp.copy, states), **kwargs
            )
            jax.block_until_ready(res_win)
            self.assertGreaterEqual(run_spy_win.call_count, 1)
        return res_base, res_win

    # Exclude ((16, 64), float32, window=8): baseline batched recurrence exceeds
    # VMEM capacity on that configuration.
    @parameterized.parameters(
        *[
            (heads, state_dtype, window)
            for heads, state_dtype, window in itertools.product(
                ((2, 8), (8, 24), (8, 32), (16, 64)),
                (jnp.bfloat16, jnp.float32),
                (2, 4, 8),
            )
            if (heads, state_dtype, window) != ((16, 64), jnp.float32, 8)
        ]
    )
    def test_window_tile_is_bitwise_equal_to_batched_recurrence(
        self,
        heads: tuple[int, int],
        state_dtype: jnp.dtype,
        window: int,
    ) -> None:
        """Verifies window_tile is byte-identical to batched recurrence."""
        n_kq, n_v = heads
        kwargs_1, kwargs_2, states_0 = _build_verify_inputs(
            _VerifySpec(
                seed=101 + window + n_v,
                n_kq=n_kq,
                n_v=n_v,
                window=window,
                state_dtype=state_dtype,
            )
        )
        (states_base_1, out_base_1), (states_win_1, out_win_1) = (
            self._run_batched_and_window(kwargs_1, states_0)
        )
        self._assert_bytes_equal(out_win_1, out_base_1, "step1_out")
        self._assert_bytes_equal(states_win_1, states_base_1, "step1_states")

        (states_base_2, out_base_2), (states_win_2, out_win_2) = (
            self._run_batched_and_window(kwargs_2, states_base_1)
        )
        self._assert_bytes_equal(out_win_2, out_base_2, "step2_out")
        self._assert_bytes_equal(states_win_2, states_base_2, "step2_states")

    def test_window_tile_bf16_compute_and_zero_len_parity(self) -> None:
        """Verifies GDN window_tile parity with bf16 compute and zero-len seqs."""
        kwargs_1, kwargs_2, states_0 = _build_verify_inputs(
            _VerifySpec(
                seed=409,
                n_kq=2,
                n_v=8,
                window=4,
                state_dtype=jnp.float32,
                compute_precision=jnp.bfloat16,
                include_zero_len=True,
            )
        )
        (states_base_1, out_base_1), (states_win_1, out_win_1) = (
            self._run_batched_and_window(kwargs_1, states_0)
        )
        self._assert_bytes_equal(out_win_1, out_base_1, "bf16_step1_out")
        self._assert_bytes_equal(states_win_1, states_base_1, "bf16_step1_states")

        (states_base_2, out_base_2), (states_win_2, out_win_2) = (
            self._run_batched_and_window(kwargs_2, states_base_1)
        )
        self._assert_bytes_equal(out_win_2, out_base_2, "bf16_step2_out")
        self._assert_bytes_equal(states_win_2, states_base_2, "bf16_step2_states")

    def test_bitwise_compare_detects_one_flipped_byte(self) -> None:
        """Negative control: flipping a single byte in a state tensor raises."""
        kwargs_1, _, states_0 = _build_verify_inputs(
            _VerifySpec(
                seed=501,
                n_kq=2,
                n_v=8,
                window=2,
                state_dtype=jnp.float32,
            )
        )
        states_win, _ = wrapper.fused_conv1d_gdn(
            states=jax.tree.map(jnp.copy, states_0), **kwargs_1
        )
        corrupted_rec = np.array(states_win[1], copy=True)
        corrupted_bytes = corrupted_rec.view(np.uint8)
        corrupted_bytes.flat[0] ^= np.uint8(1)
        with self.assertRaises(AssertionError):
            self._assert_bytes_equal(
                (states_win[0], corrupted_rec), states_win, "negative_control"
            )

    @parameterized.product(
        heads=((3, 3), (4, 4), (12, 12), (32, 32)),
        state_dtype=(jnp.bfloat16, jnp.float32),
        window=(2, 4, 8),
        gate_lower_bound=(None, -5.0),
    )
    def test_kda_window_tile_is_bitwise_equal_to_batched_recurrence(
        self,
        heads: tuple[int, int],
        state_dtype: jnp.dtype,
        window: int,
        gate_lower_bound: float | None,
    ) -> None:
        """Verifies KDA window_tile is byte-identical to batched recurrence."""
        n_kq, n_v = heads
        kwargs_1, kwargs_2, states_0 = _build_verify_inputs(
            _VerifySpec(
                seed=211 + window + n_v + (0 if gate_lower_bound is None else 17),
                n_kq=n_kq,
                n_v=n_v,
                window=window,
                state_dtype=state_dtype,
                attention_mode=config.AttentionMode.KDA,
                gate_lower_bound=gate_lower_bound,
            )
        )
        (states_base_1, out_base_1), (states_win_1, out_win_1) = (
            self._run_batched_and_window(kwargs_1, states_0)
        )
        self._assert_bytes_equal(out_win_1, out_base_1, "kda_step1_out")
        self._assert_bytes_equal(states_win_1, states_base_1, "kda_step1_states")

        (states_base_2, out_base_2), (states_win_2, out_win_2) = (
            self._run_batched_and_window(kwargs_2, states_base_1)
        )
        self._assert_bytes_equal(out_win_2, out_base_2, "kda_step2_out")
        self._assert_bytes_equal(states_win_2, states_base_2, "kda_step2_states")

    @parameterized.parameters(
        (1.0, jnp.bfloat16),
        (2.0, jnp.float32),
        (2.0, jnp.bfloat16),
    )
    def test_kda_window_tile_beta_scale_and_bf16_compute_parity(
        self,
        beta_scale: float,
        compute_precision: jnp.dtype,
    ) -> None:
        """Verifies KDA window_tile parity with beta_scale and bf16 compute."""
        kwargs_1, kwargs_2, states_0 = _build_verify_inputs(
            _VerifySpec(
                seed=733,
                n_kq=4,
                n_v=4,
                window=4,
                state_dtype=jnp.float32,
                attention_mode=config.AttentionMode.KDA,
                gate_lower_bound=-5.0,
                beta_scale=beta_scale,
                compute_precision=compute_precision,
                include_zero_len=True,
            )
        )
        (states_base_1, out_base_1), (states_win_1, out_win_1) = (
            self._run_batched_and_window(kwargs_1, states_0)
        )
        self._assert_bytes_equal(out_win_1, out_base_1, "kda_edge_step1_out")
        self._assert_bytes_equal(states_win_1, states_base_1, "kda_edge_step1_states")

        (states_base_2, out_base_2), (states_win_2, out_win_2) = (
            self._run_batched_and_window(kwargs_2, states_base_1)
        )
        self._assert_bytes_equal(out_win_2, out_base_2, "kda_edge_step2_out")
        self._assert_bytes_equal(states_win_2, states_base_2, "kda_edge_step2_states")
