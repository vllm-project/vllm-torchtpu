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
"""The model's per-step GDN metadata and the optional metadata / checkpoint
inputs of `run_jax_gdn_attention_pooled` (CPU: the per-rank kernel call is
replaced by a recorder, so only the plumbing around it runs)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.qwen4_exp.experimental import gdn_attention
from vllm_torchtpu.models.qwen4_exp.experimental.gdn_attention import (
    gdn_step_metadata,
    run_jax_gdn_attention_pooled,
)


# Built per test (module-level arrays would start a JAX backend at collection).
def _slot_read_offsets(dtype=jnp.int16):
    return jnp.array([0, 3, 1, 2, 0, 1], dtype)


def _state_indices():
    return jnp.array([1, 3, 5, 2], jnp.int32)


def _qsl():
    return jnp.array([0, 2, 4, 6, 8], jnp.int32)


def _seq_lens():
    return jnp.array([9, 7, 5, 3], jnp.int32)


def _ckpt(dtype=jnp.int16):
    return jnp.arange(8, dtype=dtype).reshape(4, 2)


def test_gdn_step_metadata_is_the_per_layer_index_math():
    dist = jnp.array([1, 3, 4], jnp.int32)
    read, ckpt, qsl, seq_lens, state, read_rolled, ckpt_rolled = gdn_step_metadata(
        _slot_read_offsets(), _state_indices(), _qsl(), _seq_lens(), dist, _ckpt()
    )
    assert read.dtype == ckpt.dtype == jnp.int32
    np.testing.assert_array_equal(read, [3, 2, 1, 1])
    np.testing.assert_array_equal(ckpt, np.arange(8).reshape(4, 2))
    # PER_SEQ roll: sequence distribution[0] first; checkpoints roll by row.
    np.testing.assert_array_equal(qsl, [2, 4, 6, 8, 0])
    np.testing.assert_array_equal(seq_lens, [7, 5, 3, 9])
    np.testing.assert_array_equal(state, [3, 5, 2, 1])
    np.testing.assert_array_equal(read_rolled, [2, 1, 1, 3])
    np.testing.assert_array_equal(ckpt_rolled, [[2, 3], [4, 5], [6, 7], [0, 1]])


_TOKENS, _N_V, _D = 8, 2, 4


def _run(monkeypatch, **kwargs):
    """Call `run_jax_gdn_attention_pooled` on a 1-device CPU mesh; returns
    (outputs, the per-rank call's extra positional args, its keywords)."""
    seen = {"extra": ()}  # replaced by the host callback when there are inputs

    def fake_local(*args, **kw):
        # Traced inside shard_map: read the array inputs back on the host.
        arrays = {k: kw.pop(k) for k in ("prefill_ckpt", "packed_metadata") if k in kw}
        seen["kw"] = kw
        leaves, treedef = jax.tree.flatten((args[12:], arrays))

        def record(*values):
            extra, got = jax.tree.unflatten(treedef, [np.asarray(v) for v in values])
            seen["extra"] = extra
            seen["kw"] = {**seen["kw"], **got}

        jax.debug.callback(record, *leaves)
        if kw.get("metadata_only"):
            return jnp.zeros((kw["packed_size"],), jnp.int32)
        return args[3], jnp.zeros((_TOKENS, _N_V * _D), jnp.float32)

    monkeypatch.setattr(gdn_attention, "run_jax_gdn_attention_pooled_local", fake_local)
    mesh = jax.sharding.Mesh(np.array(jax.devices("cpu")[:1]), ("model",))
    out = run_jax_gdn_attention_pooled(
        jnp.zeros((_TOKENS, 3 * _N_V * _D), jnp.bfloat16),
        jnp.zeros((_TOKENS, _N_V), jnp.bfloat16),
        jnp.zeros((_TOKENS, _N_V), jnp.bfloat16),
        jnp.zeros((6, 16, 2, 128), jnp.bfloat16),
        jnp.zeros((3 * _N_V * _D, 1, 4), jnp.bfloat16),
        None,
        jnp.zeros((_N_V,), jnp.float32),
        jnp.zeros((_N_V,), jnp.float32),
        _state_indices(),
        _qsl(),
        jnp.array([0, 4, 4], jnp.int32),
        _seq_lens(),
        n_kq=_N_V,
        n_v=_N_V,
        d_k=_D,
        d_v=_D,
        kernel_size=4,
        pool_block_tokens=16,
        mesh=mesh,
        **kwargs,
    )
    jax.block_until_ready(out)
    return out, seen["extra"], seen["kw"]


def test_slot_read_offsets_are_gathered_per_sequence(monkeypatch):
    _, extra, kw = _run(
        monkeypatch,
        slot_read_offsets=_slot_read_offsets(jnp.int32),
        ckpt_indices=_ckpt(jnp.int32),
    )
    assert len(extra) == 2
    np.testing.assert_array_equal(extra[0], [3, 2, 1, 1])
    np.testing.assert_array_equal(extra[1], np.arange(8).reshape(4, 2))
    assert "prefill_ckpt" not in kw and "packed_metadata" not in kw


def test_step_metadata_replaces_the_per_layer_inputs(monkeypatch):
    meta = gdn_step_metadata(
        _slot_read_offsets(),
        _state_indices(),
        _qsl(),
        _seq_lens(),
        jnp.array([0, 4, 4], jnp.int32),
        _ckpt(),
    )
    _, extra, _ = _run(monkeypatch, step_metadata=meta)
    read, ckpt, per_seq = extra
    np.testing.assert_array_equal(read, meta[0])
    np.testing.assert_array_equal(ckpt, meta[1])
    assert len(per_seq) == 5
    for got, want in zip(per_seq, meta[2:]):
        np.testing.assert_array_equal(got, want)
    with pytest.raises(AssertionError, match="step_metadata replaces"):
        _run(
            monkeypatch,
            step_metadata=meta,
            slot_read_offsets=_slot_read_offsets(jnp.int32),
        )


def test_prefill_checkpoints_reach_the_local_call(monkeypatch):
    offsets = jnp.array([0, 1, 0, 2], jnp.int32)
    blocks = jnp.array([0, 4, 0, 5], jnp.int32)
    _, extra, kw = _run(
        monkeypatch,
        slot_read_offsets=_slot_read_offsets(jnp.int32),
        prefill_ckpt=(offsets, blocks),
    )
    assert len(extra) == 1
    got_offsets, got_blocks = kw["prefill_ckpt"]
    np.testing.assert_array_equal(got_offsets, offsets)
    np.testing.assert_array_equal(got_blocks, blocks)


def test_packed_metadata_and_metadata_only(monkeypatch):
    packed = jnp.arange(16, dtype=jnp.int32)
    _, extra, kw = _run(monkeypatch, packed_metadata=packed, packed_size=16)
    assert extra == ()
    np.testing.assert_array_equal(kw["packed_metadata"], packed)
    assert kw["metadata_only"] is False and kw["packed_size"] == 16
    out, _, kw = _run(monkeypatch, metadata_only=True, packed_size=16)
    assert kw["metadata_only"] is True
    assert out.shape == (16,)
    with pytest.raises(AssertionError):
        _run(
            monkeypatch,
            packed_metadata=packed,
            prefill_ckpt=(jnp.zeros(4, jnp.int32),) * 2,
        )
