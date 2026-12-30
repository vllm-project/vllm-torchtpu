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
"""Tests for KDA padded-tail clearing and deterministic Mamba slot freeing."""

import functools
from types import SimpleNamespace
from unittest import mock

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.layers.adapter.custom_ops import kda_attention_op
from vllm_torchtpu.layers.adapter.custom_ops.kda_attention_op import _build_fused_core
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

HEAD_DIM = 128
NUM_HEADS = 8
KERNEL_SIZE = 4
LOWER_BOUND = -5.0
EPS = 1e-5


def _bf16(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 1.0):
    return jnp.asarray(rng.standard_normal(shape) * scale, jnp.float32).astype(
        jnp.bfloat16
    )


@pytest.mark.parametrize("num_spec_tokens", [0, 3], ids=["plain", "spec3"])
def test_fused_core_zeros_uninitialized_padded_tail_rows(monkeypatch, num_spec_tokens):
    """Padded bucket rows `[query_start_loc[-1], num_tokens)` left uninitialized
    by the fused kernel (e.g. NaN / Inf recycled HBM bytes) must come out of
    the output norm as zeros. With more tokens than requests the norm is the
    Pallas pass (`gdn_output_norm.gated_output_norm`), in interpret mode here:
    the op's own for verify windows, the wrapper's otherwise (the stand-in
    applies it when handed the gate, as `fused_conv1d_gdn` does)."""
    h, d = NUM_HEADS, HEAD_DIM
    rng = np.random.default_rng(17)
    real_tokens, padded_tokens = 5, 8

    def _fake_fused_conv1d_gdn(
        *, qkv, states, output_gate=None, norm_weight=None, norm_eps=0.0, **kwargs
    ):
        del qkv
        valid = jnp.ones((real_tokens, h * d), dtype=jnp.bfloat16) * 2.0
        poison = jnp.full((padded_tokens - real_tokens, h * d), jnp.nan, jnp.bfloat16)
        out = jnp.concatenate([valid, poison], axis=0)
        if output_gate is not None:
            total = jnp.minimum(kwargs["query_start_loc"][-1], padded_tokens)
            out = kda_attention_op.gdn_output_norm.gated_output_norm(
                out.reshape(padded_tokens, h, d),
                output_gate,
                norm_weight,
                norm_eps,
                total,
            ).reshape(padded_tokens, h * d)
        return states, out

    monkeypatch.setattr(
        kda_attention_op.gdn_wrapper, "fused_conv1d_gdn", _fake_fused_conv1d_gdn
    )
    norm_pl = kda_attention_op.gdn_output_norm.pl
    monkeypatch.setattr(
        norm_pl, "pallas_call", functools.partial(norm_pl.pallas_call, interpret=True)
    )
    core = _build_fused_core(LOWER_BOUND, EPS, num_spec_tokens=num_spec_tokens)

    mixed_qkv = _bf16(rng, (padded_tokens, 3 * h * d), 0.5)
    raw_gate = _bf16(rng, (padded_tokens, h * d), 1.0)
    beta = _bf16(rng, (padded_tokens, h), 1.0)
    gate_real = _bf16(rng, (real_tokens, h * d), 1.0)
    gate_tail = jnp.full((padded_tokens - real_tokens, h * d), jnp.nan, jnp.bfloat16)
    output_gate = jnp.concatenate([gate_real, gate_tail], axis=0)

    conv_buf = jnp.zeros((2, KERNEL_SIZE - 1, 3 * h * d), dtype=jnp.float32)
    ssm_buf = jnp.zeros((2, h, d, d), dtype=jnp.float32)
    conv_weight = _bf16(rng, (3 * h * d, 1, KERNEL_SIZE), 0.2)
    a_log = jnp.zeros((h,), dtype=jnp.float32)
    dt_bias = jnp.zeros((h * d,), dtype=jnp.float32)
    norm_weight = jnp.ones((d,), dtype=jnp.float32)
    query_start_loc = jnp.asarray([0, real_tokens], dtype=jnp.int32)
    state_indices = jnp.asarray([1], dtype=jnp.int32)
    seq_lens = jnp.asarray([real_tokens], dtype=jnp.int32)
    dist = jnp.asarray([0, 0, 1], dtype=jnp.int32)
    offsets = jnp.zeros((2,), dtype=jnp.int32) if num_spec_tokens else None

    out, _, _ = core(
        mixed_qkv,
        raw_gate,
        beta,
        output_gate,
        conv_buf,
        ssm_buf,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        query_start_loc,
        state_indices,
        seq_lens,
        dist,
        dist,
        offsets,
    )
    assert out.shape == (padded_tokens, h, d)
    assert bool(jnp.all(jnp.isfinite(out)))
    np.testing.assert_array_equal(
        np.asarray(out[real_tokens:].astype(jnp.float32)),
        np.zeros((padded_tokens - real_tokens, h, d), dtype=np.float32),
    )


def test_update_states_frees_mamba_slots_in_sorted_req_id_order():
    """TP workers have independent PYTHONHASHSEEDs; freeing Mamba slots in
    sorted request-id order keeps every worker's `_free_mamba_slots` stack
    aligned."""
    runner = object.__new__(TPUModelRunner)
    runner._mamba_state_pos = {"req-c": 10, "req-a": 20, "req-b": 30, "req-keep": 40}
    runner._mamba_slot_by_req_id = {"req-c": 3, "req-a": 1, "req-b": 2, "req-keep": 4}
    runner._free_mamba_slots = []
    runner._mamba_offset_seeded = {"req-a", "req-b", "req-c", "req-keep"}
    runner._pre_async_results = SimpleNamespace(
        req_id_to_index_copy={"req-c": 0, "req-keep": 1},
        request_seq_lens=[
            (0, None, 10, "req-c"),
            (1, None, 40, "req-keep"),
            (2, None, 20, "req-a"),
        ],
    )
    runner.requests = {}
    runner._install_spec_token_room_guard = lambda: None
    runner._min_tokens = SimpleNamespace(discard=lambda _: None, add=lambda *_: None)
    runner._thinking_budget = None

    sched_out = SimpleNamespace(
        finished_req_ids={"req-c", "req-b"},
        preempted_req_ids={"req-a"},
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()),
        kv_cache_block_copies=None,
        scheduled_new_reqs=[],
    )

    with mock.patch(
        "vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner.GPUModelRunner._update_states"
    ):
        TPUModelRunner._update_states(runner, sched_out)

    assert runner._free_mamba_slots == [1, 2, 3]
    assert runner._mamba_slot_by_req_id == {"req-keep": 4}
    assert runner._mamba_offset_seeded == {"req-keep"}
    assert runner._pre_async_results.req_id_to_index_copy == {"req-keep": 1}
    assert [r[3] for r in runner._pre_async_results.request_seq_lens] == ["req-keep"]
