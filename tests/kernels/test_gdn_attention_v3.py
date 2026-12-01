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
    triangular_solve,
    wrapper,
)
from vllm_torchtpu.kernels.gdn.v3 import recurrent_state as recurrent_state_lib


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
        expected_gdn = {8: 16, 16: 8, 24: 8, 32: 8, 40: 8, 48: 8, 64: 8, 128: 8}
        expected_kda = {8: 16, 16: 8, 24: 8, 32: 8, 40: 4, 64: 4, 128: 4}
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
                if n_v in expected_kda:
                    with self.subTest(
                        fork=fork_name,
                        mode="kda",
                        n_v=n_v,
                        expected_b=expected_kda[n_v],
                    ):
                        cfg = self._gdn_config(
                            n_v, 128, cfg_mod.AttentionMode.KDA, cfg_mod=cfg_mod
                        )
                        self.assertEqual(
                            cfg.triangular_block_size,
                            expected_kda[n_v],
                            (fork_name, n_v),
                        )

    def test_triangular_solve_non_dividing_block(self):
        """GDN solve_triangular_rhs handles non-dividing blocks without truncating;
        KDA still rejects a block size that does not divide the chunk."""
        from vllm_torchtpu.kernels.gdn.v3 import compute_kda

        strict = jnp.tril(jnp.ones((2, 128, 128), dtype=jnp.float32), k=-1)
        rhs = jnp.ones((2, 128, 128), dtype=jnp.float32)

        for fork_name, mod in (
            ("v3", triangular_solve),
            ("gdn_pcp_fused", pcp_compute_gdn),
        ):
            with self.subTest(fork=fork_name):
                for block_size in (16, 8, 5, 4, 2):
                    solved = mod.solve_triangular_rhs(
                        strict, rhs, block_size=block_size
                    )
                    self.assertEqual(solved.shape, rhs.shape)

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

    def test_solve_triangular_rhs_block_sizes_agree(self):
        """Every block size solves the same triangular system identically,
        so changing 24 heads from B=4 to B=8 only changes the schedule."""
        rng = jax.random.key(7)
        # Unit lower-triangular, as the chunked solve produces.
        strict = jnp.tril(jax.random.normal(rng, (3, 128, 128)) * 0.1, k=-1)
        eye = jnp.broadcast_to(jnp.eye(128), strict.shape)
        t = strict + eye
        # The off-diagonal blocks are f32 dots; TPU's default matmul precision
        # rounds their inputs to bf16, which is below this test's resolution.
        with jax.default_matmul_precision("highest"):
            reference = jnp.linalg.inv(t)
            for fork_name, solve_mod in (
                ("v3", triangular_solve),
                ("pcp_fused", pcp_compute_gdn),
            ):
                for block_size in (16, 8, 5, 4, 2):
                    with self.subTest(fork=fork_name, block_size=block_size):
                        inv = solve_mod.solve_triangular_rhs(
                            strict, eye, block_size=block_size
                        )
                        np.testing.assert_allclose(inv, reference, rtol=1e-4, atol=1e-4)
                        np.testing.assert_allclose(
                            jnp.einsum("bij,bjk->bik", t, inv),
                            eye,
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

    def test_mixed_tile_target_caps_chunk_at_64(self):
        """Caps mixed chunks at 64 when < 256 prefill tokens remain."""
        # (label, batch_size, active_num_seqs, window_size, expected)
        cases = [
            # Exact 255 / 256 threshold boundary at w=1 (n=16 -> 15 decodes).
            ("threshold_255_caps", 270, 16, 1, 64),
            ("threshold_256_uncapped", 271, 16, 1, 128),
            # Exact has_prefill_tokens boundary: batch_size == n * w vs +1.
            ("decode_exact_w1", 16, 16, 1, 128),
            ("decode_plus_one_w1", 17, 16, 1, 64),
            ("verify_exact_w4", 64, 16, 4, 128),
            ("verify_plus_one_w4", 65, 16, 4, 64),
            # Fragmented mixed batches (< 256 remaining prefill tokens).
            ("ragged_b248_n16", 248, 16, 1, 64),  # 233 < 256
            ("mixed_b512_n280", 512, 280, 1, 64),  # 233 < 256
            # Verify bucket: 63 verify windows + 132-token prefill.
            ("verify_w4_b384_n64", 384, 64, 4, 64),  # 132 < 256
            ("verify_w4_b1024_n64", 1024, 64, 4, 128),  # 772 >= 256
            # Mixed batches with >= 256 remaining prefill tokens stay at 128.
            ("mixed_b1024_n64", 1024, 64, 1, 128),  # 961 >= 256
            ("mixed_b1024_n329", 1024, 329, 1, 128),  # 696 >= 256
            ("mixed_b2048_n32", 2048, 32, 1, 128),  # 2017 >= 256
            # In an 8-slot bucket, b=256 (249 < 256) caps at 64; b >= 384 stays 128.
            ("lone_b256_n8_caps", 256, 8, 1, 64),  # 249 < 256
            ("lone_b384_n8_uncapped", 384, 8, 1, 128),  # 377 >= 256
            ("lone_b768_n8_uncapped", 768, 8, 1, 128),  # 761 >= 256
            # Single-sequence prefills and pure decode/verify buckets stay at 128.
            ("single_b256", 256, 1, 1, 128),
            ("single_b1024", 1024, 1, 1, 128),
            ("decode_b64_n64", 64, 64, 1, 128),
            ("verify_w4_b256_n64", 256, 64, 4, 128),
        ]
        for label, b, n, w, expected in cases:
            with self.subTest(label=label):
                got = tiling.mixed_tile_target(b, n, w)
                self.assertEqual(got, expected, msg=label)

    def test_get_tile_sizes_takes_min_of_vmem_fit_and_mixed_tile_target(self):
        """mixed_tile_size = min(mixed_tile_target, VMEM fit) unless overridden."""
        d_k, d_v, kernel_size = 128, 128, 4
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            limit_64mib = config.GDNConfig.get_vmem_limit_bytes()

            def mixed_tile(n_kq, n_v, b, n, w=1, override=None):
                return tiling.get_tile_sizes(
                    batch_size=b,
                    num_seqs=n,
                    padded_batch_size=b,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    conv_state_dim_size=2 * n_kq * d_k + n_v * d_v,
                    act_out_dtype=jnp.dtype(jnp.bfloat16),
                    recurrent_state_dtype=jnp.dtype(jnp.float32),
                    num_lanes=128,
                    decode_vmem_limit_bytes=config.GDNConfig.get_vmem_limit_bytes(w),
                    mixed_vmem_limit_bytes=limit_64mib,
                    window_size=w,
                    mixed_tile_size=override,
                )[1]

            # Fragmented mixed step: VMEM fits 128, but target caps at 64 (w=1 & w=4).
            self.assertEqual(mixed_tile(2, 8, 248, 16, w=1), 64)
            self.assertEqual(mixed_tile(8, 32, 384, 64, w=4), 64)
            # High head count on 64 MiB VMEM: VMEM caps at 64 even when target is 128.
            self.assertEqual(mixed_tile(8, 64, 8192, 1, w=1), 64)
            # Unfragmented batch where VMEM fits 128 stays at 128.
            self.assertEqual(mixed_tile(2, 8, 1024, 64, w=1), 128)
            # Explicit mixed_tile_size bypasses the heuristic.
            self.assertEqual(mixed_tile(2, 8, 248, 16, w=1, override=128), 128)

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
        """Decode recurrence fuses [k, q] state contractions per streamed head pair."""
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
            # Default sub_block_heads=2 streams value heads in pairs per sequence,
            # issuing one fused [k, q] contraction per head pair.
            self.assertLen(dot_eqns, seq_tile * (n_v // 2))
            for eqn in dot_eqns:
                self.assertEqual(eqn.invars[0].aval.shape, (2, 2, d_k))
                self.assertEqual(eqn.invars[1].aval.shape, (2, d_k, d_v))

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

    @parameterized.named_parameters(
        dict(
            testcase_name="decode_ratio_1",
            n_kq=4,
            n_v=4,
            window_size=1,
            real_sizes=(1, 0),
        ),
        dict(
            testcase_name="decode_ratio_2",
            n_kq=2,
            n_v=4,
            window_size=1,
            real_sizes=(1, 1),
        ),
        dict(
            testcase_name="decode_ratio_4",
            n_kq=1,
            n_v=4,
            window_size=1,
            real_sizes=(1, 0),
        ),
        dict(
            testcase_name="decode_ratio_8",
            n_kq=1,
            n_v=8,
            window_size=1,
            real_sizes=(1, 1),
        ),
        dict(
            testcase_name="decode_odd_v_heads_tail_sub_block",
            n_kq=1,
            n_v=5,
            window_size=1,
            real_sizes=(1, 1),
        ),
        dict(
            testcase_name="verify_window_4_ragged",
            n_kq=2,
            n_v=8,
            window_size=4,
            real_sizes=(4, 2),
        ),
        dict(
            testcase_name="verify_window_4_bf16",
            n_kq=2,
            n_v=8,
            window_size=4,
            real_sizes=(4, 2),
            compute_dtype=jnp.bfloat16,
        ),
    )
    def test_recurrent_gdn_streamed_callbacks_bit_identical_to_in_memory(
        self, n_kq, n_v, window_size, real_sizes, compute_dtype=jnp.float32
    ):
        """Callback streaming matches in-memory state_prev and two-dot reference."""
        seq_tile = len(real_sizes)
        d_k, d_v = 32, 32
        f32 = jnp.dtype(jnp.float32)
        comp = jnp.dtype(compute_dtype)
        cfg = config.GDNConfig(
            mode=config.GDNMode.BATCHED,
            dtypes=config.Dtypes(f32, jnp.dtype(jnp.bfloat16), comp, f32, f32),
            batch_size=seq_tile * window_size,
            dim_size=2 * n_kq * d_k + n_v * d_v,
            kernel_size=4,
            tile_size=seq_tile,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            kq_head_dim=d_k,
            v_head_dim=d_v,
            window_size=window_size,
        )
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with use_abstract_mesh(mesh):
            aligned_v = cfg.aligned_num_v_heads
            rngs = iter(jax.random.split(jax.random.key(19 + n_v + window_size), 8))
            rs_arr = jnp.array(real_sizes, dtype=jnp.int32)
            q_c = jax.random.normal(
                next(rngs), (seq_tile, n_kq, window_size, 1, d_k), dtype=jnp.float32
            )
            k_c = jax.random.normal(
                next(rngs), (seq_tile, n_kq, window_size, 1, d_k), dtype=jnp.float32
            )
            v_c = jax.random.normal(
                next(rngs), (seq_tile, n_v, window_size, 1, d_v), dtype=jnp.float32
            )
            b_c = jax.random.normal(
                next(rngs), (seq_tile, 1, window_size, 1, aligned_v), dtype=jnp.float32
            )
            a_c = jax.random.normal(
                next(rngs), (seq_tile, 1, window_size, 1, aligned_v), dtype=jnp.float32
            )
            state_prev = jax.random.normal(
                next(rngs), (seq_tile, n_v, d_k, d_v), dtype=jnp.float32
            )
            a_log = jax.random.normal(next(rngs), (aligned_v,), dtype=jnp.float32)
            dt_bias = jax.random.normal(next(rngs), (aligned_v,), dtype=jnp.float32)

            out_mem, states_mem = compute_gdn.recurrent_gdn(
                rs_arr, q_c, k_c, v_c, b_c, a_c, state_prev, a_log, dt_bias, cfg
            )

            stored: dict[tuple[int, int, int], jax.Array] = {}
            visit_order: list[tuple[int, int, int]] = []

            def _store(s: int, v: int, w: int, val: jax.Array) -> None:
                visit_order.append((s, w, v))
                stored[s, w, v] = val

            out_cb, states_none = compute_gdn.recurrent_gdn(
                rs_arr,
                q_c,
                k_c,
                v_c,
                b_c,
                a_c,
                None,
                a_log,
                dt_bias,
                cfg,
                load_head_fn=lambda s, v: state_prev[s, v],
                store_ckpt_head_fn=_store,
            )
            self.assertIsNone(states_none)
            states_cb = jnp.stack(
                [
                    jnp.stack(
                        [
                            jnp.stack([stored[s, w, v] for v in range(n_v)], axis=0)
                            for w in range(window_size)
                        ],
                        axis=0,
                    )
                    for s in range(seq_tile)
                ],
                axis=0,
            )
            np.testing.assert_array_equal(np.asarray(out_cb), np.asarray(out_mem))
            np.testing.assert_array_equal(np.asarray(states_cb), np.asarray(states_mem))
            # Heads are written in ascending order within each (seq, window).
            for s in range(seq_tile):
                for w in range(window_size):
                    heads_sw = [v for (si, wi, v) in visit_order if si == s and wi == w]
                    self.assertEqual(heads_sw, list(range(n_v)))

            # Also verify against the independent two-dot token-loop oracle.
            mask_dtype = compute_gdn.get_mask_dtype(comp)
            iota = jax.lax.broadcasted_iota(
                mask_dtype, (seq_tile, 1, window_size, 1, 1), 2
            )
            mask = iota < rs_arr.reshape(-1, 1, 1, 1, 1).astype(mask_dtype)
            q_m = compute_gdn.l2_norm(jnp.where(mask, q_c.astype(comp), 0)) * (
                d_k**-0.5
            )
            k_m = compute_gdn.l2_norm(jnp.where(mask, k_c.astype(comp), 0))
            v_m = jnp.where(mask, v_c.astype(comp), 0)
            beta_ref = compute_gdn.fused_transpose_broadcast(
                jnp.where(mask, jax.nn.sigmoid(b_c.astype(comp)), 0),
                src_dim=4,
                dst_dim=1,
            )[:, :n_v]
            glog_ref = compute_gdn.fused_transpose_broadcast(
                jnp.exp(
                    jnp.where(
                        mask,
                        -jnp.exp(a_log.reshape(1, 1, 1, 1, -1).astype(comp))
                        * jax.nn.softplus(
                            a_c.astype(comp)
                            + dt_bias.reshape(1, 1, 1, 1, -1).astype(comp)
                        ),
                        0,
                    )
                ),
                src_dim=4,
                dst_dim=1,
            )[:, :n_v]
            ref_outs, ref_states = [], []
            for s in range(seq_tile):
                o_s, st_s = self._per_seq_token_loop_oracle(
                    (q_m[s], k_m[s], v_m[s]),
                    (glog_ref[s], beta_ref[s]),
                    state_prev[s],
                    cfg,
                )
                ref_outs.append(o_s)
                ref_states.append(st_s)
            tol = 1e-4 if comp == f32 else 2e-2
            np.testing.assert_allclose(
                np.asarray(out_mem, dtype=np.float32),
                np.asarray(jnp.stack(ref_outs, axis=0), dtype=np.float32),
                rtol=tol,
                atol=tol,
            )
            np.testing.assert_allclose(
                np.asarray(states_mem, dtype=np.float32),
                np.asarray(jnp.stack(ref_states, axis=0), dtype=np.float32),
                rtol=tol,
                atol=tol,
            )

    def test_recurrent_gdn_callback_validation_errors(self):
        f32 = jnp.dtype(jnp.float32)
        cfg = config.GDNConfig(
            mode=config.GDNMode.BATCHED,
            dtypes=config.Dtypes(f32, f32, f32, f32, f32),
            batch_size=1,
            dim_size=384,
            kernel_size=4,
            tile_size=1,
            num_kq_heads=1,
            num_v_heads=1,
            kq_head_dim=128,
            v_head_dim=128,
        )
        z = jnp.zeros((1, 1, 1, 1, 128), dtype=jnp.float32)
        rs_arr = jnp.ones((1,), dtype=jnp.int32)
        st = jnp.zeros((1, 1, 128, 128), dtype=jnp.float32)
        w = jnp.zeros((128,), dtype=jnp.float32)
        for bad_sub in (0, -1):
            with self.assertRaisesRegex(ValueError, "sub_block_heads"):
                compute_gdn.recurrent_gdn(
                    rs_arr, z, z, z, z, z, st, w, w, cfg, sub_block_heads=bad_sub
                )
        with self.assertRaisesRegex(ValueError, "load_head_fn"):
            compute_gdn.recurrent_gdn(rs_arr, z, z, z, z, z, None, w, w, cfg)

        def loader(s, v):
            return st[s, v]

        with self.assertRaisesRegex(ValueError, "load_head_fn"):
            compute_gdn.recurrent_gdn(  # pyrefly: ignore[no-matching-overload]
                rs_arr, z, z, z, z, z, None, w, w, cfg, load_head_fn=loader
            )
        with self.assertRaisesRegex(ValueError, "cannot be combined with state_prev"):
            compute_gdn.recurrent_gdn(  # pyrefly: ignore[no-matching-overload]
                rs_arr, z, z, z, z, z, st, w, w, cfg, load_head_fn=loader
            )
        cfg_bad_win = config.GDNConfig(
            mode=config.GDNMode.PER_SEQ,
            dtypes=config.Dtypes(f32, f32, f32, f32, f32),
            batch_size=1,
            dim_size=384,
            kernel_size=4,
            tile_size=1,
            num_kq_heads=1,
            num_v_heads=1,
            kq_head_dim=128,
            v_head_dim=128,
            window_size=2,
        )
        with self.assertRaisesRegex(ValueError, "window_size"):
            compute_gdn.recurrent_gdn(rs_arr, z, z, z, z, z, st, w, w, cfg_bad_win)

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
                if window_size == 1:
                    self.assertLen(dot_eqns, seq_tile_size * (num_v_heads // 2))
                    expected_batch = 2
                else:
                    self.assertLen(dot_eqns, seq_tile_size * window_size)
                    expected_batch = num_v_heads
                for eqn in dot_eqns:
                    self.assertEqual(
                        eqn.invars[0].aval.shape,
                        (expected_batch, 2, kq_head_dim),
                    )
                    self.assertEqual(
                        eqn.invars[1].aval.shape,
                        (expected_batch, kq_head_dim, v_head_dim),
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
        for g in range(n_kq):
            for j in range(half_v):
                p = g * half_v + j
                np.testing.assert_array_equal(packed[p, :, :d_v], x[g * v_per_kq + j])
                np.testing.assert_array_equal(
                    packed[p, :, d_v:], x[g * v_per_kq + half_v + j]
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

        def fn(a, b):
            return compute_mod._dot_kq_with_v_heads(
                a, b, dim_nums, pair_v_heads=cfg.pair_v_heads
            )

        jaxpr = jax.make_jaxpr(fn)(kq_op, state_prev)
        dot_eqns = [e for e in jaxpr.eqns if e.primitive.name == "dot_general"]
        self.assertLen(dot_eqns, 1)
        expected_rhs_shape = (
            (n_v // 2, d_k, 2 * d_v) if expect_paired else (n_v, d_k, d_v)
        )
        self.assertEqual(dot_eqns[0].invars[1].aval.shape, expected_rhs_shape)

        with jax.default_matmul_precision("float32"):
            actual = fn(kq_op, state_prev)
            ref = jax.lax.dot(
                jnp.repeat(kq_op, n_v // n_kq, axis=0),
                state_prev,
                dimension_numbers=dim_nums,
                preferred_element_type=jnp.float32,
            )
        np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=1e-5)

    @parameterized.named_parameters(
        dict(
            testcase_name=f"{impl_name}_{case_name}",
            compute_mod=compute_mod,
            chunk=chunk,
            block_size=block_size,
            strict_dtype=strict_dtype,
        )
        for impl_name, compute_mod, _ in _CHUNKED_IMPLS
        for case_name, chunk, block_size, strict_dtype in (
            ("b2", 32, 2, jnp.float32),
            ("b4", 32, 4, jnp.float32),
            ("b8", 32, 8, jnp.float32),
            ("b16", 32, 16, jnp.float32),
            ("non_multiple_b8", 23, 8, jnp.float32),
            ("non_multiple_b16", 23, 16, jnp.float32),
            ("remainder_one_b8", 17, 8, jnp.float32),
            ("bf16_b8", 32, 8, jnp.bfloat16),
        )
    )
    def test_solve_triangular_rhs_matches_linalg_solve(
        self, compute_mod, chunk: int, block_size: int, strict_dtype
    ):
        """solve_triangular_rhs on L matches the exact solve of (I + L) x = rhs."""
        k0, k1 = jax.random.split(jax.random.key(67))
        num_heads, d_v = 8, 128
        raw = jax.random.normal(k0, (num_heads, chunk, chunk), dtype=jnp.float32)
        strict_lower = jnp.tril(raw * 0.05, k=-1).astype(strict_dtype)
        t = (
            strict_lower.astype(jnp.float32)
            + jnp.eye(chunk, dtype=jnp.float32)[None, :, :]
        )
        rhs = jax.random.normal(k1, (num_heads, chunk, d_v), dtype=jnp.float32)

        solve_mod = triangular_solve if compute_mod is compute_gdn else compute_mod
        with jax.default_matmul_precision("float32"):
            solved = solve_mod.solve_triangular_rhs(
                strict_lower, rhs, block_size=block_size
            )
            ref = jnp.linalg.solve(t, rhs)

        self.assertEqual(solved.shape, rhs.shape)
        self.assertEqual(solved.dtype, jnp.dtype(strict_dtype))
        tol = 2e-2 if strict_dtype == jnp.bfloat16 else 1e-5
        self.assertLess(float(jnp.max(jnp.abs(solved.astype(jnp.float32) - ref))), tol)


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
            np.testing.assert_allclose(out, out_ref, rtol=2e-2, atol=2e-2)
            np.testing.assert_allclose(conv_out, conv_ref, rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(rec_out, rec_ref, rtol=2e-2, atol=2e-2)

    def test_qwen3_5_397b_parallelism_execution(self):
        """Executes dynamic-tiled GDN across Qwen3.5-397B head splits and DCP=4."""
        d_k, d_v, kernel_size = 128, 128, 4
        rng = jax.random.key(42)

        for n_kq, n_v, num_seqs, num_spec_tokens, prefill_len, num_decodes in [
            (2, 8, 16, 3, 16, 0),  # TP8 DCP=4 c=16 MTP=3: 16-tok prefill in B=16
            (2, 8, 16, 3, 0, 16),  # TP8 DCP=4 c=16 MTP=3 warmup: 16 decodes, B=16
            (8, 24, 16, 0, 12, 4),  # 27B TP2: 24 heads -> B=8 (was 5, truncated C)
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

    @parameterized.named_parameters(
        dict(testcase_name="even_cols_padded", n_kq=2, n_v=8),
        dict(testcase_name="odd_cols_fallback", n_kq=3, n_v=3),
    )
    def test_qkv_pad_scratch_padded_and_fallback_prefill(self, n_kq: int, n_v: int):
        """Chunked GDN prefill matches reference with and without odd-col spacer."""
        rng = np.random.default_rng(109 + n_v)
        d_k, d_v, kernel_size, tok = 128, 128, 4, 32
        dim = (2 * n_kq + n_v) * d_k
        qkv = jnp.asarray(rng.standard_normal((tok, dim)), jnp.bfloat16)
        b = jnp.asarray(rng.standard_normal((tok, n_v)), jnp.bfloat16)
        a = jnp.asarray(rng.standard_normal((tok, n_v)), jnp.bfloat16)
        conv_init = jnp.asarray(
            rng.standard_normal((2, kernel_size - 1, dim)), jnp.float32
        )
        rec_init = jnp.asarray(rng.standard_normal((2, n_v, d_k, d_v)), jnp.float32)
        conv_w = jnp.asarray(rng.standard_normal((dim, 1, kernel_size)), jnp.float32)
        conv_b = jnp.asarray(rng.standard_normal((dim,)), jnp.float32)
        a_log = jnp.asarray(rng.uniform(0.0, 1.0, (n_v,)), jnp.float32)
        dt_bias = jnp.asarray(rng.uniform(-3.0, -1.0, (n_v,)), jnp.float32)
        common = dict(
            qkv=qkv,
            b=b,
            a=a,
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=jnp.array([0, tok], dtype=jnp.int32),
            state_indices=jnp.array([1], dtype=jnp.int32),
            distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
            seq_lens=jnp.array([tok + 16], dtype=jnp.int32),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )
        (conv_ref, rec_ref), out_ref = gdn_attention_ref(
            states=(conv_init, rec_init), **common
        )
        (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
            states=(conv_init.copy(), rec_init.copy()),
            mixed_tile_size=16,
            **common,
        )
        np.testing.assert_allclose(out, out_ref, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(conv_out[1], conv_ref[1], rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(rec_out[1], rec_ref[1], rtol=3e-2, atol=3e-2)

    def test_streamed_recurrent_gdn_nan_init_carry_and_odd_heads(self):
        """Tests live-VMEM NaN masking, tile carry, and odd n_v in streamed GDN."""
        rng = np.random.default_rng(113)
        n_kq, n_v, d_k, d_v, kernel_size = 1, 5, 128, 128, 4
        dim = (2 * n_kq + n_v) * d_k
        # With decode_tile_size=1 and 2-slot double buffering:
        # - Seq 0 (tile 0, VMEM slot 0): has_initial_state=True reads NaNs from HBM
        #   into VMEM slot 0 so live NaN bits sit in VMEM.
        # - Seq 1 (tile 1, VMEM slot 1): has_initial_state=True reads finite state.
        # - Seq 2 (tile 2, VMEM slot 0): has_initial_state=False skips DMA and
        #   reuses VMEM slot 0, so the kernel must mask the live NaNs in VMEM.
        # - Seq 3 (PER_SEQ, 3 tokens at mixed_tile_size=1): exercises carry_ref.
        lengths = [1, 1, 1, 3]
        tok = sum(lengths)
        qkv = jnp.asarray(rng.standard_normal((tok, dim)), jnp.bfloat16)
        b = jnp.asarray(rng.standard_normal((tok, n_v)), jnp.bfloat16)
        a = jnp.asarray(rng.standard_normal((tok, n_v)), jnp.bfloat16)
        conv_init = jnp.zeros((5, kernel_size - 1, dim), jnp.float32)
        finite_state = jnp.asarray(rng.standard_normal((n_v, d_k, d_v)), jnp.float32)
        rec_ref_init = (
            jnp.zeros((5, n_v, d_k, d_v), jnp.float32).at[2].set(finite_state)
        )
        # Slot 1 holds NaNs (DMA'd into VMEM slot 0 by Seq 0); slots 3 & 4 also
        # hold NaNs as stale HBM slots for fresh Seqs 2 & 3.
        rec_poison = (
            jnp.full((5, n_v, d_k, d_v), jnp.nan, jnp.float32).at[2].set(finite_state)
        )
        conv_w = jnp.asarray(rng.standard_normal((dim, 1, kernel_size)), jnp.float32)
        conv_b = jnp.asarray(rng.standard_normal((dim,)), jnp.float32)
        a_log = jnp.asarray(rng.uniform(0.0, 1.0, (n_v,)), jnp.float32)
        dt_bias = jnp.asarray(rng.uniform(-3.0, -1.0, (n_v,)), jnp.float32)
        common = dict(
            qkv=qkv,
            b=b,
            a=a,
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=jnp.array([0, 1, 2, 3, tok], dtype=jnp.int32),
            state_indices=jnp.array([1, 2, 3, 4], dtype=jnp.int32),
            distribution=jnp.array([3, 4, 4], dtype=jnp.int32),
            seq_lens=jnp.array([5, 5, 1, 3], dtype=jnp.int32),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )
        (conv_ref, rec_ref), out_ref = gdn_attention_ref(
            states=(conv_init, rec_ref_init), **common
        )
        (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
            states=(conv_init.copy(), rec_poison.copy()),
            decode_tile_size=1,
            mixed_tile_size=1,
            **common,
        )
        # Seq 0 intentionally consumed NaN initial state; Seqs 1, 2, 3 must be
        # finite and match reference (proving Seq 2 masked VMEM slot 0's NaNs).
        self.assertTrue(bool(jnp.all(jnp.isfinite(out[1:]))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(rec_out[2:]))))
        np.testing.assert_allclose(out[1:], out_ref[1:], rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(conv_out[2:], conv_ref[2:], rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(rec_out[2:], rec_ref[2:], rtol=3e-2, atol=3e-2)

    @staticmethod
    def _rel_l2(ref_x: jax.Array, act_x: jax.Array) -> float:
        r = np.asarray(ref_x, dtype=np.float32)
        y = np.asarray(act_x, dtype=np.float32)
        return float(np.linalg.norm(r - y) / (np.linalg.norm(r) + 1e-12))

    @parameterized.named_parameters(
        dict(
            testcase_name="paired_streamed_4_32",
            n_kq=4,
            n_v=32,
            check_outlier=True,
        ),
        # 3 V heads per KQ head cannot pair, and 24 is not a multiple of 16.
        dict(
            testcase_name="unpaired_unstreamed_8_24",
            n_kq=8,
            n_v=24,
            check_outlier=False,
        ),
    )
    def test_block_doubling_bf16_and_fp8_modes(
        self, n_kq: int, n_v: int, check_outlier: bool
    ):
        """Fused block-doubling BF16 and FP8 modes match the sequential kernel."""
        rng = np.random.default_rng(77)
        d_k, d_v, kernel_size = 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        tok = 200
        qkv_bf16 = jnp.asarray(rng.standard_normal((tok, dim)), jnp.bfloat16)
        b = jnp.asarray(rng.standard_normal((tok, n_v)), jnp.bfloat16)
        a = jnp.asarray(rng.standard_normal((tok, n_v)), jnp.bfloat16)
        conv_init = jnp.asarray(
            rng.standard_normal((3, kernel_size - 1, dim)), jnp.float32
        )
        rec_init = jnp.asarray(rng.standard_normal((3, n_v, d_k, d_v)), jnp.float32)
        conv_w = jnp.asarray(rng.standard_normal((dim, 1, kernel_size)), jnp.float32)
        conv_b = jnp.asarray(rng.standard_normal((dim,)), jnp.float32)
        a_log = jnp.asarray(rng.uniform(0.0, 2.0, (n_v,)), jnp.float32)
        dt_bias = jnp.asarray(rng.uniform(-3.0, -1.0, (n_v,)), jnp.bfloat16)
        qsl = jnp.array([0, tok], dtype=jnp.int32)
        sidx = jnp.array([1], dtype=jnp.int32)
        dist = jnp.array([0, 1, 1], dtype=jnp.int32)
        slens = jnp.array([tok + 128], dtype=jnp.int32)
        ckpt_offsets = jnp.array([128], dtype=jnp.int32)
        ckpt_indices = jnp.array([2], dtype=jnp.int32)

        def run(
            mode: config.GDNPrefillMode,
            *,
            act_dtype=jnp.bfloat16,
            rec_state=rec_init,
            with_prefill_ckpt: bool = False,
        ):
            return wrapper.fused_conv1d_gdn(
                qkv=qkv_bf16.astype(act_dtype),
                b=b.astype(act_dtype),
                a=a.astype(act_dtype),
                states=(conv_init.copy(), rec_state.copy()),
                conv_weight=conv_w,
                conv_bias=conv_b,
                a_log=a_log,
                dt_bias=dt_bias,
                query_start_loc=qsl,
                state_indices=sidx,
                distribution=dist,
                seq_lens=slens,
                prefill_ckpt_offsets=ckpt_offsets if with_prefill_ckpt else None,
                prefill_ckpt_indices=ckpt_indices if with_prefill_ckpt else None,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                gdn_prefill_mode=mode,
                mixed_tile_size=128,
            )

        for act_dt in (jnp.bfloat16, jnp.float32):
            rec_st = rec_init.astype(act_dt)
            (c_ref, r_ref), o_ref = run(
                config.GDNPrefillMode.SEQUENTIAL,
                act_dtype=act_dt,
                rec_state=rec_st,
                with_prefill_ckpt=True,
            )
            (c_db, r_db), o_db = run(
                config.GDNPrefillMode.BLOCK_DOUBLING_BF16,
                act_dtype=act_dt,
                rec_state=rec_st,
                with_prefill_ckpt=True,
            )
            np.testing.assert_allclose(c_db[1], c_ref[1], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(c_db[2], c_ref[2], rtol=1e-5, atol=1e-5)
            self.assertTrue(bool(jnp.all(jnp.isfinite(o_db))))
            self.assertTrue(bool(jnp.all(jnp.isfinite(r_db[1]))))
            o_db_err = self._rel_l2(o_ref, o_db)
            self.assertGreater(o_db_err, 0.0)
            self.assertLess(o_db_err, 1.5e-2)
            self.assertLess(self._rel_l2(r_ref[1], r_db[1]), 1.5e-2)
            self.assertLess(self._rel_l2(r_ref[2], r_db[2]), 1.5e-2)

        e4m3 = jnp.dtype(jnp.float8_e4m3fn)
        if pltpu.get_tpu_info().is_matmul_supported(e4m3, e4m3):
            max_rel_30db = 10.0 ** (-30.0 / 20.0)
            (c_ref, r_ref), o_ref = run(
                config.GDNPrefillMode.SEQUENTIAL,
                rec_state=rec_init.astype(jnp.bfloat16),
                with_prefill_ckpt=True,
            )
            (c_f8, r_f8), o_f8 = run(
                config.GDNPrefillMode.BLOCK_DOUBLING_FP8,
                rec_state=rec_init.astype(jnp.bfloat16),
                with_prefill_ckpt=True,
            )
            np.testing.assert_allclose(c_f8[1], c_ref[1], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(c_f8[2], c_ref[2], rtol=1e-5, atol=1e-5)
            o_f8_err = self._rel_l2(o_ref, o_f8)
            self.assertGreater(o_f8_err, 0.0)
            self.assertLessEqual(o_f8_err, max_rel_30db)
            self.assertLessEqual(self._rel_l2(r_ref[1], r_f8[1]), max_rel_30db)
            self.assertLessEqual(self._rel_l2(r_ref[2], r_f8[2]), max_rel_30db)

            if check_outlier:
                rec_outlier = rec_init * jnp.float32(1000.0)
                (_, r_out_ref), o_out_ref = run(
                    config.GDNPrefillMode.SEQUENTIAL, rec_state=rec_outlier
                )
                (_, r_vs), o_vs = run(
                    config.GDNPrefillMode.BLOCK_DOUBLING_FP8, rec_state=rec_outlier
                )
                self.assertTrue(bool(jnp.all(jnp.isfinite(o_vs))))
                self.assertTrue(bool(jnp.all(jnp.isfinite(r_vs[1]))))
                self.assertGreater(self._rel_l2(o_out_ref, o_vs), 0.0)
                self.assertLessEqual(self._rel_l2(o_out_ref, o_vs), max_rel_30db)
                self.assertLessEqual(self._rel_l2(r_out_ref[1], r_vs[1]), max_rel_30db)

    def test_block_doubling_multi_seq_nan_init_and_intermediate_tile(self):
        """Tests NaN stale init, 3-tile carry, 2 sequences, and tile_size=64."""
        rng = np.random.default_rng(83)
        n_kq, n_v, d_k, d_v, kernel_size = 4, 32, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        # Seq 0: fresh 180-token sequence (3 tiles at tile_size=64; middle tile
        # has is_first_tile=False and should_flush=False) with NaN stale slot.
        # Seq 1: resumed 70-token sequence (2 tiles) with valid initial state.
        lengths = [180, 70]
        tok = sum(lengths)
        qkv = jnp.asarray(rng.standard_normal((tok, dim)), jnp.bfloat16)
        b = jnp.asarray(rng.standard_normal((tok, n_v)), jnp.bfloat16)
        a = jnp.asarray(rng.standard_normal((tok, n_v)), jnp.bfloat16)
        conv_init = jnp.asarray(
            rng.standard_normal((3, kernel_size - 1, dim)), jnp.float32
        )
        rec_ref_init = jnp.asarray(rng.standard_normal((3, n_v, d_k, d_v)), jnp.float32)
        rec_ref_init = rec_ref_init.at[1].set(0.0)
        rec_poison = rec_ref_init.at[1].set(jnp.nan)
        conv_w = jnp.asarray(rng.standard_normal((dim, 1, kernel_size)), jnp.float32)
        conv_b = jnp.asarray(rng.standard_normal((dim,)), jnp.float32)
        a_log = jnp.asarray(rng.uniform(0.0, 2.0, (n_v,)), jnp.float32)
        dt_bias = jnp.asarray(rng.uniform(-3.0, -1.0, (n_v,)), jnp.bfloat16)
        common = dict(
            qkv=qkv,
            b=b,
            a=a,
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=jnp.array([0, lengths[0], tok], dtype=jnp.int32),
            state_indices=jnp.array([1, 2], dtype=jnp.int32),
            distribution=jnp.array([0, 2, 2], dtype=jnp.int32),
            seq_lens=jnp.array([lengths[0], lengths[1] + 64], dtype=jnp.int32),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            mixed_tile_size=64,
        )
        (c_ref, r_ref), o_ref = wrapper.fused_conv1d_gdn(
            states=(conv_init.copy(), rec_ref_init.copy()),
            gdn_prefill_mode=config.GDNPrefillMode.SEQUENTIAL,
            **common,
        )
        (c_db, r_db), o_db = wrapper.fused_conv1d_gdn(
            states=(conv_init.copy(), rec_poison.copy()),
            gdn_prefill_mode=config.GDNPrefillMode.BLOCK_DOUBLING_BF16,
            **common,
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(o_db))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(r_db[1:]))))
        np.testing.assert_allclose(c_db[1:], c_ref[1:], rtol=1e-5, atol=1e-5)
        self.assertGreater(self._rel_l2(o_ref, o_db), 0.0)
        self.assertLess(self._rel_l2(o_ref, o_db), 1.5e-2)
        self.assertLess(self._rel_l2(r_ref[1], r_db[1]), 1.5e-2)
        self.assertLess(self._rel_l2(r_ref[2], r_db[2]), 1.5e-2)

    def test_fp8_recurrent_state_decode_prefill_and_restrictions(self):
        """Packed FP8 state matches independent reference on decode & prefill."""
        rng = np.random.default_rng(91)
        n_kq, n_v, d_k, d_v, kernel_size = 2, 8, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        lengths = [1, 1, 150]
        tok = sum(lengths)
        qkv = jnp.asarray(rng.standard_normal((tok, dim)), jnp.float32)
        b = jnp.asarray(0.1 * rng.standard_normal((tok, n_v)), jnp.float32)
        a = jnp.asarray(0.1 * rng.standard_normal((tok, n_v)), jnp.float32)
        conv_init = jnp.asarray(
            rng.standard_normal((5, kernel_size - 1, dim)), jnp.float32
        )
        rec_init = jnp.asarray(rng.standard_normal((5, n_v, d_k, d_v)), jnp.float32)
        rec_packed = recurrent_state_lib.pack_state(rec_init, "fp8")
        rec_ref_init = recurrent_state_lib.unpack_state(
            rec_packed, "fp8", n_v=n_v, d_k=d_k
        )
        conv_w = jnp.asarray(rng.standard_normal((dim, 1, kernel_size)), jnp.float32)
        conv_b = jnp.asarray(rng.standard_normal((dim,)), jnp.float32)
        a_log = jnp.asarray(rng.uniform(0.0, 1.0, (n_v,)), jnp.float32)
        dt_bias = jnp.asarray(rng.uniform(-3.0, -1.0, (n_v,)), jnp.float32)
        qsl = jnp.array([0, 1, 2, tok], dtype=jnp.int32)
        sidx = jnp.array([1, 2, 3], dtype=jnp.int32)
        dist = jnp.array([2, 3, 3], dtype=jnp.int32)
        slens = jnp.array([65, 65, 214], dtype=jnp.int32)
        ckpt_offsets = jnp.array([0, 0, 64], dtype=jnp.int32)
        ckpt_indices = jnp.array([-1, -1, 4], dtype=jnp.int32)

        common = dict(
            qkv=qkv,
            b=b,
            a=a,
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=qsl,
            state_indices=sidx,
            distribution=dist,
            seq_lens=slens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )

        with self.assertRaisesRegex(NotImplementedError, "not supported for KDA"):
            wrapper.fused_conv1d_gdn(
                **common,
                states=(conv_init, rec_packed),
                attention_mode=config.AttentionMode.KDA,
                recurrent_state_format="fp8",
            )

        with self.assertRaisesRegex(NotImplementedError, "block-doubling"):
            wrapper.fused_conv1d_gdn(
                **common,
                states=(conv_init, rec_packed),
                gdn_prefill_mode="sequential",
                recurrent_state_format="fp8",
            )

        # Independent float32 reference for full batch and 64-token checkpoint.
        (c_ref, r_ref), o_ref = gdn_attention_ref(
            **common, states=(conv_init, rec_ref_init)
        )
        (c_ckpt_ref, r_ckpt_ref), _ = gdn_attention_ref(
            qkv=qkv[2 : 2 + 64],
            b=b[2 : 2 + 64],
            a=a[2 : 2 + 64],
            states=(conv_init, rec_ref_init),
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=jnp.array([0, 64], dtype=jnp.int32),
            state_indices=jnp.array([3], dtype=jnp.int32),
            distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
            seq_lens=jnp.array([64 + 64], dtype=jnp.int32),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )

        (c_fp8, r_fp8), o_fp8 = jax.jit(
            lambda cs, rs: wrapper.fused_conv1d_gdn(
                **common,
                states=(cs, rs),
                prefill_ckpt_offsets=ckpt_offsets,
                prefill_ckpt_indices=ckpt_indices,
                recurrent_state_format="fp8",
            )
        )(conv_init, rec_packed)

        r_fp8_unpacked = recurrent_state_lib.unpack_state(
            r_fp8, "fp8", n_v=n_v, d_k=d_k
        )
        # Check decode, prefill, final states, and checkpoint separately.
        np.testing.assert_allclose(c_fp8[1:4], c_ref[1:4], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(c_fp8[4], c_ckpt_ref[3], rtol=1e-4, atol=1e-4)
        self.assertLess(self._rel_l2(o_ref[:2], o_fp8[:2]), 1.5e-2)
        self.assertLess(self._rel_l2(o_ref[2:], o_fp8[2:]), 1.5e-2)
        self.assertLess(self._rel_l2(r_ref[1:3], r_fp8_unpacked[1:3]), 5e-2)
        self.assertLess(self._rel_l2(r_ref[3], r_fp8_unpacked[3]), 5e-2)
        self.assertLess(self._rel_l2(r_ckpt_ref[3], r_fp8_unpacked[4]), 5e-2)

        # Multi-tile small prefill (24 tokens at mixed_tile_size=8 -> 3 tiles)
        # routes through the streamed recurrent scan with carry_ref & flush_cond.
        small_tok = 24
        small_common = {
            **common,
            "qkv": qkv[:small_tok],
            "b": b[:small_tok],
            "a": a[:small_tok],
            "query_start_loc": jnp.array([0, small_tok], dtype=jnp.int32),
            "state_indices": jnp.array([1], dtype=jnp.int32),
            "distribution": jnp.array([0, 1, 1], dtype=jnp.int32),
            "seq_lens": jnp.array([small_tok + 64], dtype=jnp.int32),
        }
        (_, r_sm_ref), o_sm_ref_flat = gdn_attention_ref(
            **small_common, states=(conv_init, rec_ref_init)
        )
        (_, r_sm_fp8), o_sm_fp8 = jax.jit(
            lambda cs, rs: wrapper.fused_conv1d_gdn(
                **small_common,
                states=(cs, rs),
                mixed_tile_size=8,
                recurrent_state_format="fp8",
            )
        )(conv_init, rec_packed)
        r_sm_unpacked = recurrent_state_lib.unpack_state(
            r_sm_fp8, "fp8", n_v=n_v, d_k=d_k
        )
        self.assertLess(self._rel_l2(o_sm_ref_flat, o_sm_fp8), 1.5e-2)
        self.assertLess(self._rel_l2(r_sm_ref[1], r_sm_unpacked[1]), 5e-2)

    def test_fp8_recurrent_state_edge_paths(self):
        """Tests FP8 state with NaN uninit, n_v=6, bf16 I/O, verify, and FP8 MXU."""
        rng = np.random.default_rng(97)
        n_kq, n_v, d_k, d_v, kernel_size = 2, 6, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v

        # 1) Uninitialized (has_init=False) with 0xFFFFFFFF NaN poison, non-8
        #    multiple n_v=6, and bfloat16 activations.
        lengths = [1, 70]
        tok = sum(lengths)
        qkv = jnp.asarray(rng.standard_normal((tok, dim)), jnp.bfloat16)
        b = jnp.asarray(0.1 * rng.standard_normal((tok, n_v)), jnp.bfloat16)
        a = jnp.asarray(0.1 * rng.standard_normal((tok, n_v)), jnp.bfloat16)
        conv_init = jnp.asarray(
            rng.standard_normal((3, kernel_size - 1, dim)), jnp.float32
        )
        rec_ref_init = jnp.zeros((3, n_v, d_k, d_v), jnp.float32)
        packed_rows = recurrent_state_lib.packed_rows(
            config.RecurrentStateFormat.FP8, n_v, d_k
        )
        rec_poison = jnp.full((3, packed_rows, d_v), 0xFFFFFFFF, dtype=jnp.uint32)
        conv_w = jnp.asarray(rng.standard_normal((dim, 1, kernel_size)), jnp.float32)
        conv_b = jnp.asarray(rng.standard_normal((dim,)), jnp.float32)
        a_log = jnp.asarray(rng.uniform(0.0, 1.0, (n_v,)), jnp.float32)
        dt_bias = jnp.asarray(rng.uniform(-3.0, -1.0, (n_v,)), jnp.bfloat16)
        common = dict(
            qkv=qkv,
            b=b,
            a=a,
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=jnp.array([0, 1, tok], dtype=jnp.int32),
            state_indices=jnp.array([1, 2], dtype=jnp.int32),
            distribution=jnp.array([1, 2, 2], dtype=jnp.int32),
            # seq_lens == query_lens -> has_init=False for both sequences.
            seq_lens=jnp.array([1, 70], dtype=jnp.int32),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )
        (_, r_ref), o_ref = gdn_attention_ref(
            **common, states=(conv_init, rec_ref_init)
        )
        (_, r_fp8), o_fp8 = wrapper.fused_conv1d_gdn(
            **common,
            states=(conv_init.copy(), rec_poison.copy()),
            mixed_tile_size=64,
            recurrent_state_format="fp8",
        )
        r_fp8_unpacked = recurrent_state_lib.unpack_state(
            r_fp8, "fp8", n_v=n_v, d_k=d_k
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(o_fp8))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(r_fp8_unpacked[1:]))))
        self.assertLess(self._rel_l2(o_ref[:1], o_fp8[:1]), 2e-2)
        self.assertLess(self._rel_l2(o_ref[1:], o_fp8[1:]), 2e-2)
        self.assertLess(self._rel_l2(r_ref[1], r_fp8_unpacked[1]), 6e-2)
        self.assertLess(self._rel_l2(r_ref[2], r_fp8_unpacked[2]), 6e-2)

        # 2) Speculative verify (window_size=4) with packed FP8 state.
        spec_len = 4
        spec_qkv = qkv[:spec_len]
        spec_b = b[:spec_len]
        spec_a = a[:spec_len]
        spec_conv = jnp.asarray(
            rng.standard_normal((6, kernel_size - 1, dim)), jnp.float32
        )
        spec_rec_init = jnp.asarray(
            rng.standard_normal((6, n_v, d_k, d_v)), jnp.float32
        )
        spec_rec_packed = recurrent_state_lib.pack_state(spec_rec_init, "fp8")
        spec_rec_ref_init = recurrent_state_lib.unpack_state(
            spec_rec_packed, "fp8", n_v=n_v, d_k=d_k
        )
        spec_qsl = jnp.array([0, spec_len], dtype=jnp.int32)
        spec_sidx = jnp.array([1], dtype=jnp.int32)
        spec_read_off = jnp.array([1], dtype=jnp.int32)
        spec_slens = jnp.array([spec_len + 32], dtype=jnp.int32)
        (_, r_spec_ref), o_spec_ref_flat = gdn_attention_spec_ref(
            qkv=spec_qkv,
            b=spec_b,
            a=spec_a,
            states=(spec_conv, spec_rec_ref_init),
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=spec_qsl,
            state_indices=spec_sidx,
            read_offsets=spec_read_off,
            num_spec_seqs=1,
            seq_lens=spec_slens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )
        (_, r_spec_fp8), o_spec_fp8 = wrapper.fused_conv1d_gdn(
            qkv=spec_qkv,
            b=spec_b,
            a=spec_a,
            states=(spec_conv.copy(), spec_rec_packed.copy()),
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=spec_qsl,
            state_indices=spec_sidx,
            distribution=jnp.array([1, 1, 1], dtype=jnp.int32),
            seq_lens=spec_slens,
            read_offsets=spec_read_off,
            num_spec_tokens=spec_len - 1,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            recurrent_state_format="fp8",
        )
        r_spec_unpacked = recurrent_state_lib.unpack_state(
            r_spec_fp8, "fp8", n_v=n_v, d_k=d_k
        )
        self.assertLess(self._rel_l2(o_spec_ref_flat, o_spec_fp8), 2e-2)
        self.assertLess(
            self._rel_l2(
                r_spec_ref[1 : 1 + spec_len], r_spec_unpacked[1 : 1 + spec_len]
            ),
            6e-2,
        )

        # 3) block_doubling_fp8 + packed FP8 state on chips with FP8 MXU.
        e4m3 = jnp.dtype(jnp.float8_e4m3fn)
        if pltpu.get_tpu_info().is_matmul_supported(e4m3, e4m3):
            (_, r_f8_fp8), o_f8_fp8 = wrapper.fused_conv1d_gdn(
                **common,
                states=(conv_init.copy(), rec_poison.copy()),
                mixed_tile_size=64,
                gdn_prefill_mode="block_doubling_fp8",
                recurrent_state_format="fp8",
            )
            r_f8_unpacked = recurrent_state_lib.unpack_state(
                r_f8_fp8, "fp8", n_v=n_v, d_k=d_k
            )
            self.assertLess(self._rel_l2(o_ref[1:], o_f8_fp8[1:]), 4e-2)
            self.assertLess(self._rel_l2(r_ref[2], r_f8_unpacked[2]), 8e-2)

    def test_fp8_bf16_single_token_decode_update(self):
        """Dedicated TPU test for direct-bfloat16 1-token FP8 decode update."""
        rng = np.random.default_rng(103)
        n_kq, n_v, d_k, d_v, kernel_size = 2, 10, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        n_seq = 4
        conv_w = jnp.asarray(rng.standard_normal((dim, 1, kernel_size)), jnp.float32)
        conv_b = jnp.asarray(rng.standard_normal((dim,)), jnp.float32)
        a_log = jnp.asarray(rng.uniform(-2.0, 0.5, (n_v,)), jnp.float32)
        dt_bias = jnp.asarray(rng.uniform(-3.0, -1.0, (n_v,)), jnp.bfloat16)
        conv_init = jnp.asarray(
            rng.standard_normal((n_seq + 1, kernel_size - 1, dim)), jnp.float32
        )
        rec_init = jnp.asarray(
            rng.standard_normal((n_seq + 1, n_v, d_k, d_v)), jnp.float32
        )
        rec_packed = recurrent_state_lib.pack_state(rec_init, "fp8")
        # Fill slot 1 with 0xFFFFFFFF to verify stale HBM slot is never read
        # when has_init=False (VMEM NaN masking is covered by CPU unit tests).
        rec_packed = rec_packed.at[1].set(jnp.uint32(0xFFFFFFFF))
        rec_ref = (
            recurrent_state_lib.unpack_state(rec_packed, "fp8", n_v=n_v, d_k=d_k)
            .at[1]
            .set(0.0)
        )
        conv_ref = conv_init
        conv_fp8 = conv_init
        qsl = jnp.arange(n_seq + 1, dtype=jnp.int32)
        sidx = jnp.arange(1, n_seq + 1, dtype=jnp.int32)
        dist = jnp.array([n_seq, n_seq, n_seq], dtype=jnp.int32)

        # Run 4 consecutive 1-token decode steps (seq 0 starts fresh, seqs 1..3
        # resume) and verify outputs and packed states against gdn_attention_ref.
        with mock.patch.object(
            recurrent_state_lib,
            "RecurrentStateStream",
            wraps=recurrent_state_lib.RecurrentStateStream,
        ) as stream_spy:
            for step in range(4):
                qkv = jnp.asarray(rng.standard_normal((n_seq, dim)), jnp.bfloat16)
                b = jnp.asarray(0.2 * rng.standard_normal((n_seq, n_v)), jnp.bfloat16)
                a = jnp.asarray(0.2 * rng.standard_normal((n_seq, n_v)), jnp.bfloat16)
                # Step 0 has seq_lens=1 for seq 0 (has_init=False), >1 thereafter.
                slens = jnp.array(
                    [1 + step, 64 + step, 64 + step, 64 + step], jnp.int32
                )
                (conv_ref, rec_ref), o_ref_flat = gdn_attention_ref(
                    qkv=qkv,
                    b=b,
                    a=a,
                    states=(conv_ref, rec_ref),
                    conv_weight=conv_w,
                    conv_bias=conv_b,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    query_start_loc=qsl,
                    state_indices=sidx,
                    distribution=dist,
                    seq_lens=slens,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                )
                (conv_fp8, rec_packed), o_fp8 = wrapper.fused_conv1d_gdn(
                    qkv=qkv,
                    b=b,
                    a=a,
                    states=(conv_fp8, rec_packed),
                    conv_weight=conv_w,
                    conv_bias=conv_b,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    query_start_loc=qsl,
                    state_indices=sidx,
                    distribution=dist,
                    seq_lens=slens,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    batched_only=True,
                    recurrent_state_format="fp8",
                )
                rec_unpacked = recurrent_state_lib.unpack_state(
                    rec_packed, "fp8", n_v=n_v, d_k=d_k
                )
                self.assertTrue(bool(jnp.all(jnp.isfinite(o_fp8))))
                self.assertTrue(bool(jnp.all(jnp.isfinite(rec_unpacked[1:]))))
                self.assertLess(self._rel_l2(o_ref_flat, o_fp8), 6e-2)
                self.assertLess(self._rel_l2(rec_ref[1:], rec_unpacked[1:]), 1e-1)
        self.assertGreaterEqual(stream_spy.call_count, 1)
        self.assertEqual(
            stream_spy.call_args_list[0].kwargs["load_dtype"], jnp.bfloat16
        )

    @parameterized.named_parameters(
        dict(testcase_name="bf16_pool", pool_dtype=jnp.bfloat16, packing=2),
        dict(testcase_name="fp8_pool", pool_dtype=jnp.float8_e4m3fn, packing=4),
    )
    def test_fp8_recurrent_state_unified_pool_parity(self, pool_dtype, packing):
        """Unified-pool FP8 state matches int32 separate FP8 and gdn_attention_ref."""
        from kernels.gdn.v3.gdn_pool_state_utils import read_states, write_states

        # Deferred from module top so CPU test collection without vllm succeeds.
        from vllm_torchtpu.layers.core import gdn_attention

        rng = np.random.default_rng(107)
        n_kq, n_v, d_k, d_v, kernel_size = 2, 8, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        tok = 1 + 128
        qkv = jnp.asarray(rng.standard_normal((tok, dim)), jnp.bfloat16)
        b = jnp.asarray(0.2 * rng.standard_normal((tok, n_v)), jnp.bfloat16)
        a = jnp.asarray(0.2 * rng.standard_normal((tok, n_v)), jnp.bfloat16)
        conv_w = jnp.asarray(rng.standard_normal((dim, 1, kernel_size)), jnp.float32)
        conv_b = jnp.asarray(rng.standard_normal((dim,)), jnp.float32)
        a_log = jnp.asarray(rng.uniform(-2.0, 0.5, (n_v,)), jnp.float32)
        dt_bias = jnp.asarray(rng.uniform(-3.0, -1.0, (n_v,)), jnp.bfloat16)

        num_blocks, split, block_tokens = 5, 2, 256
        pool_shape = (num_blocks * split, block_tokens, 1, packing, 128)
        pool_bytes = rng.integers(
            0,
            256,
            size=(*pool_shape[:-1], 128 * jnp.dtype(pool_dtype).itemsize),
            dtype=np.uint8,
        )
        pool_init = jnp.asarray(
            pool_bytes.view(jnp.dtype(pool_dtype)).reshape(pool_shape)
        )
        conv_init = jnp.asarray(
            rng.standard_normal((num_blocks, kernel_size - 1, dim)), jnp.float32
        )
        rec_init = jnp.asarray(
            rng.standard_normal((num_blocks, n_v, d_k, d_v)), jnp.float32
        )
        # Exercise the int32 carrier used by PyTorch/torch_tpu separate caches.
        rec_packed_i32 = recurrent_state_lib.pack_state(rec_init, "fp8").view(jnp.int32)
        active_idx = jnp.array([1, 2], dtype=jnp.int32)
        pool = write_states(
            pool_init,
            rec_init[active_idx],
            conv_init[active_idx],
            active_idx,
            split=split,
            recurrent_state_format="fp8",
        )

        qsl = jnp.array([0, 1, tok], dtype=jnp.int32)
        dist = jnp.array([1, 2, 2], dtype=jnp.int32)
        slens = jnp.array([33, 128], dtype=jnp.int32)
        ckpt_offsets = jnp.array([0, 64], dtype=jnp.int32)
        ckpt_indices = jnp.array([-1, 3], dtype=jnp.int32)

        (_, rec_ref), ref_out = gdn_attention_ref(
            qkv=qkv,
            b=b,
            a=a,
            states=(conv_init, rec_init),
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=qsl,
            state_indices=active_idx,
            distribution=dist,
            seq_lens=slens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )
        (dense_conv, dense_rec), dense_out = wrapper.fused_conv1d_gdn(
            qkv=qkv,
            b=b,
            a=a,
            states=(conv_init.copy(), rec_packed_i32.copy()),
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=qsl,
            state_indices=active_idx,
            distribution=dist,
            seq_lens=slens,
            prefill_ckpt_offsets=ckpt_offsets,
            prefill_ckpt_indices=ckpt_indices,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            recurrent_state_format="fp8",
        )
        self.assertEqual(dense_rec.dtype, jnp.int32)
        new_pool, pooled_out = gdn_attention.run_jax_gdn_attention_pooled_local(
            mixed_qkv=qkv,
            b=b,
            a=a,
            recurrent_state=jnp.copy(pool),
            conv_weight=conv_w,
            conv_bias=conv_b,
            A_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=qsl,
            state_indices=active_idx,
            distribution=dist,
            seq_lens=slens,
            prefill_ckpt_offsets=ckpt_offsets,
            prefill_ckpt_indices=ckpt_indices,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            pool_block_tokens=split * block_tokens,
            recurrent_state_format="fp8",
        )

        np.testing.assert_allclose(
            np.asarray(pooled_out, np.float32),
            np.asarray(dense_out, np.float32),
            rtol=1e-5,
            atol=1e-5,
        )
        self.assertLess(self._rel_l2(ref_out.reshape(tok, n_v, d_v), pooled_out), 6e-2)
        check_idx = jnp.array([1, 2, 3], dtype=jnp.int32)
        pooled_ssm, pooled_conv = read_states(
            new_pool,
            check_idx,
            split=split,
            recurrent_shape=(n_v, d_k, d_v),
            conv_shape=(kernel_size - 1, dim),
            recurrent_state_format="fp8",
        )
        dense_ssm = recurrent_state_lib.unpack_state(
            dense_rec[check_idx].view(jnp.uint32), "fp8", n_v=n_v, d_k=d_k
        )
        np.testing.assert_array_equal(np.asarray(pooled_ssm), np.asarray(dense_ssm))
        self.assertLess(self._rel_l2(rec_ref[active_idx], pooled_ssm[:2]), 1e-1)
        np.testing.assert_array_equal(
            np.asarray(pooled_conv), np.asarray(dense_conv[check_idx])
        )
        new_bytes = np.asarray(jax.device_get(new_pool)).view(np.uint8)
        old_bytes = np.asarray(jax.device_get(pool)).view(np.uint8)
        for untouched in (0, 4):
            rows = slice(untouched * split, (untouched + 1) * split)
            np.testing.assert_array_equal(new_bytes[rows], old_bytes[rows])
