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
"""State-storage selection and verifier rounding at decode token boundaries."""

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.megakernel import backend
from vllm_torchtpu.megakernel.config import MegakernelEngineConfig
from vllm_torchtpu.megakernel.kimi_k3 import program

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "setting,expected",
    [("auto", "float32"), ("float32", "float32"), ("bfloat16", "bfloat16")],
)
def test_engine_config_passes_state_dtype_to_decoder(monkeypatch, setting, expected):
    from vllm_torchtpu.megakernel.kimi_k3 import decode, decode_ops

    monkeypatch.setattr(backend, "role", lambda _: "decode")
    monkeypatch.setattr(backend, "attention_dp", lambda _: 2)
    monkeypatch.setattr(backend, "synthetic_acceptance_lengths", lambda _: None)
    monkeypatch.setattr(backend, "synthetic_indexer", lambda _: None)
    config = MegakernelEngineConfig.from_vllm_config(
        SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=32,
                decode_context_parallel_size=16,
                cp_kv_cache_interleave_size=256,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
            ),
            scheduler_config=SimpleNamespace(
                max_num_seqs=128, max_num_batched_tokens=128, async_scheduling=True
            ),
            model_config=SimpleNamespace(max_model_len=139264),
            cache_config=SimpleNamespace(
                block_size=256, cache_dtype="auto", mamba_ssm_cache_dtype=setting
            ),
            speculative_config=None,
        )
    )
    monkeypatch.setattr(
        decode_ops, "DecodeOps", lambda path, **kw: SimpleNamespace(**kw)
    )
    monkeypatch.setattr(decode, "KimiDecoder", lambda config, ops, draft, **kw: ops)
    ops = program.build(config, Path("unused"), tp_rank=0)
    assert ops.mamba_ssm_cache_dtype == setting
    assert program.recurrent_state_dtype(ops.mamba_ssm_cache_dtype) == expected


@pytest.mark.parametrize("setting", ["float16", "fp8", "invalid"])
def test_unsupported_state_dtype_rejected_before_allocation(setting):
    from vllm_torchtpu.megakernel.kimi_k3.decode_ops import DecodeOps

    with pytest.raises(ValueError, match="mamba-ssm-cache-dtype"):
        DecodeOps(Path("unused"), num_slots=2, mamba_ssm_cache_dtype=setting)


def kda_recurrence_call(projected, history, state, sequence_rows, *, interpret=True):
    """Actual KDA function with fixed projections, excluding cross-rank work."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as kernel

    batch = projected.shape[0]

    def body(
        projected_ref,
        history_ref,
        state_ref,
        feature_ref,
        next_history,
        next_state,
        output,
    ):
        # No projection DMA: these small constant weights supply the gate and
        # normalization; the per-token input projections are supplied directly.
        no_copy = SimpleNamespace(wait=lambda: None)
        weights = SimpleNamespace(
            gate_projection=jnp.zeros((128, 128), jnp.bfloat16),
            input_projection=jnp.zeros((128, 1664), jnp.bfloat16),
            feature_gate_projection_vmem=feature_ref,
            exp_log_decay_rate=jnp.zeros((3, 1), jnp.float32),
            time_step_bias=jnp.full((3, 128), -3.0, jnp.float32),
            convolution_filter=jnp.full((4, 3, 3, 128), 0.25, jnp.bfloat16),
            output_normalization=jnp.ones((128,), jnp.bfloat16),
            make_projection_copies=lambda: SimpleNamespace(
                gate=no_copy, feature_gate=no_copy
            ),
        )
        kernel.kda(
            jnp.zeros((batch, 128), jnp.bfloat16),
            jnp.zeros((batch, 128), jnp.bfloat16),
            next_history,
            next_state,
            weights=weights,
            convolution_history_ref=history_ref,
            recurrent_state_ref=state_ref,
            communication_workspace=SimpleNamespace(
                reduction_phase=jnp.array([0], jnp.int32)
            ),
            synchronize_devices=False,
            weights_are_prefetched=True,
            sequence_rows=sequence_rows,
            shard_index=0,
            first_call=False,
            attended_out=output,
            gate_features_vmem=jnp.zeros((batch, 128), jnp.bfloat16),
            projected_rows=projected_ref[...],
        )

    return pl.pallas_call(
        body,
        out_shape=(
            jax.ShapeDtypeStruct(history.shape, history.dtype),
            jax.ShapeDtypeStruct(state.shape, state.dtype),
            jax.ShapeDtypeStruct((batch, 384), jnp.bfloat16),
        ),
        interpret=interpret,
    )(projected, history, state, jnp.zeros((128, 384), jnp.bfloat16))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("width", [4, 8])
def test_verifier_state_matches_sequential_decode(dtype, width):
    rng = np.random.default_rng(413)
    requests = 2
    projected = jnp.asarray(rng.normal(size=(requests, width, 1664)), jnp.bfloat16)
    history = jnp.asarray(rng.normal(size=(requests, 3, 3, 4, 128)), jnp.bfloat16)
    state = jnp.asarray(rng.normal(size=(requests, 3, 128, 128)), dtype)
    batched = kda_recurrence_call(
        projected.reshape(-1, 1664),
        jnp.repeat(history, width, axis=0),
        jnp.repeat(state, width, axis=0),
        width,
    )
    for offset in range(width):
        history, state, attended = kda_recurrence_call(
            projected[:, offset], history, state, 1
        )
        # Only the three real conv heads are written (the fourth is padding).
        np.testing.assert_array_equal(
            batched[0][offset::width, :, :, :3], history[:, :, :, :3]
        )
        np.testing.assert_array_equal(batched[1][offset::width], state)
        np.testing.assert_array_equal(batched[2][offset::width], attended)


def test_sublane_broadcasts_are_bit_exact():
    """The verify recurrence's MXU broadcasts equal ``vector[:, None]`` bit for bit,
    over a wide exponent range and more vectors than one transpose carries."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as kernel

    count = 50
    rng = np.random.default_rng(29)
    vectors = rng.normal(size=(count, 128)) * np.exp(rng.normal(size=(count, 1)) * 8)
    vectors = vectors.astype(np.float32)
    vectors[0, :4] = [1.0, -1.0, 3.0e38, 1.0e-30]

    def body(vectors_ref, output_ref):
        for index, broadcast in enumerate(
            kernel._sublane_broadcasts([vectors_ref[i] for i in range(count)])
        ):
            output_ref[index] = broadcast

    broadcasts = pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((count, 128, 128), jnp.float32),
        interpret=True,
    )(jnp.asarray(vectors))
    expected = np.broadcast_to(vectors[:, :, None], (count, 128, 128))
    np.testing.assert_array_equal(
        np.asarray(broadcasts).view(np.int32), expected.view(np.int32)
    )


def rolled_verify_kda_call(
    projected, history, state, chunk, by_head, lane_keys=False, post_states=False
):
    """The DP2 verify's rolled, streamed KDA recurrence (4-row sequences) on one
    held shard; ``lane_keys`` gives every chunk one (empty) fused item and
    lane-broadcast keys; ``post_states``: separate post-state buffers."""
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as kernel

    batch, sequence_rows = projected.shape[0], 4
    rng = np.random.default_rng(5)
    gate = jnp.asarray(rng.normal(size=(batch, 128)), jnp.bfloat16)
    feature = jnp.asarray(rng.normal(size=(128, 384)) * 0.1, jnp.bfloat16)

    def body(
        phase_ref,
        slots_ref,
        projected_ref,
        gate_ref,
        feature_ref,
        history_hbm,
        state_hbm,
        next_history,
        next_state,
        output,
        history_chunks,
        state_chunks,
        reads,
        writes,
        *posts,
    ):
        no_copy = SimpleNamespace(wait=lambda: None)
        weights = SimpleNamespace(
            gate_projection=jnp.zeros((128, 128), jnp.bfloat16),
            input_projection=jnp.zeros((128, 1664), jnp.bfloat16),
            feature_gate_projection_vmem=feature_ref,
            exp_log_decay_rate=jnp.full((3, 1), 0.1, jnp.float32),
            time_step_bias=jnp.full((3, 128), -1.0, jnp.float32),
            convolution_filter=jnp.full((4, 3, 3, 128), 0.25, jnp.bfloat16),
            output_normalization=jnp.ones((128,), jnp.bfloat16),
            make_projection_copies=lambda: SimpleNamespace(
                gate=no_copy, feature_gate=no_copy
            ),
        )
        stream = kernel.KdaStateStream(
            history_hbm,
            state_hbm,
            next_history,
            next_state,
            history_chunks,
            state_chunks,
            reads,
            writes,
            chunk=chunk,
            chunks=batch // chunk,
            slots=slots_ref,
            sequence_rows=sequence_rows,
            post_states=posts or None,
        )
        stream.prime()
        kernel.kda(
            jnp.zeros((batch, 128), jnp.bfloat16),
            jnp.zeros((batch, 128), jnp.bfloat16),
            next_history,
            next_state,
            weights=weights,
            convolution_history_ref=history_hbm,
            recurrent_state_ref=state_hbm,
            communication_workspace=SimpleNamespace(reduction_phase=phase_ref),
            synchronize_devices=False,
            weights_are_prefetched=True,
            sequence_rows=sequence_rows,
            shard_index=0,
            first_call=False,
            attended_out=output,
            gate_features_vmem=gate_ref,
            projected_rows=projected_ref[...],
            stage_projections=True,
            rolled_chunk_rows=(batch,),
            state_stream=stream,
            chunk_by_head=by_head,
            **(
                dict(
                    fused_chunk_work=SimpleNamespace(
                        counts=(1,),
                        count=lambda index: jnp.int32(1),
                        wait=lambda index, item: None,
                        work=lambda index, item: None,
                    ),
                    lane_key_dots=1,
                )
                if lane_keys
                else {}
            ),
        )
        stream.finish_rolled()

    hbm = pl.BlockSpec(memory_space=pl.ANY)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    return pl.pallas_call(
        body,
        in_specs=[smem, smem, vmem, vmem, vmem, hbm, hbm],
        out_specs=(hbm, hbm, vmem),
        out_shape=(
            jax.ShapeDtypeStruct(history.shape, history.dtype),
            jax.ShapeDtypeStruct(state.shape, state.dtype),
            jax.ShapeDtypeStruct((batch, 384), jnp.bfloat16),
        ),
        scratch_shapes=[
            pltpu.VMEM((3, chunk, *history.shape[1:]), history.dtype),
            pltpu.VMEM(
                (3, chunk // sequence_rows if post_states else chunk, *state.shape[1:]),
                state.dtype,
            ),
            pltpu.SemaphoreType.DMA((3, 2)),
            pltpu.SemaphoreType.DMA((3, 2)),
            *(
                (
                    pltpu.VMEM(
                        (kernel.KDA_POST_STATE_BUFFERS, chunk, *state.shape[1:]),
                        state.dtype,
                    ),
                    pltpu.SemaphoreType.DMA((kernel.KDA_POST_STATE_BUFFERS,)),
                )
                if post_states
                else ()
            ),
        ],
        interpret=True,
    )(
        jnp.zeros((1,), jnp.int32),
        jnp.arange(batch, dtype=jnp.int32),
        projected,
        gate,
        feature,
        history,
        state,
    )


@pytest.mark.parametrize("chunk,lane_keys", [(8, False), (16, False), (16, True)])
def test_verify_recurrence_by_head_matches_by_sequence(chunk, lane_keys):
    """The DP2 verify's KDA chunks by head (chunk_by_head), with MXU or lane-broadcast
    keys, equal the whole-sequence form bit for bit."""
    rng = np.random.default_rng(7)
    batch = 32
    projected = jnp.asarray(rng.normal(size=(batch, 1664)), jnp.bfloat16)
    history = jnp.asarray(rng.normal(size=(batch, 3, 3, 4, 128)), jnp.bfloat16)
    state = jnp.asarray(rng.normal(size=(batch, 3, 128, 128)) * 0.3, jnp.float32)
    by_sequence = rolled_verify_kda_call(
        projected, history, state, chunk, by_head=False
    )
    by_head = rolled_verify_kda_call(
        projected, history, state, chunk, by_head=True, lane_keys=lane_keys
    )
    # Only the three real conv heads are written (the fourth is padding).
    np.testing.assert_array_equal(by_head[0][:, :, :, :3], by_sequence[0][:, :, :, :3])
    np.testing.assert_array_equal(by_head[1], by_sequence[1])
    np.testing.assert_array_equal(by_head[2], by_sequence[2])


@pytest.mark.parametrize("chunk", [8, 16])
def test_verify_recurrence_with_post_state_buffers_matches(chunk):
    """The DP2 verify's KDA chunks by head with separate post-state buffers
    (KDA_POST_STATE_SHAPES) equal the in-place form bit for bit."""
    rng = np.random.default_rng(11)
    batch = 64
    projected = jnp.asarray(rng.normal(size=(batch, 1664)), jnp.bfloat16)
    history = jnp.asarray(rng.normal(size=(batch, 3, 3, 4, 128)), jnp.bfloat16)
    state = jnp.asarray(rng.normal(size=(batch, 3, 128, 128)) * 0.3, jnp.float32)
    in_place = rolled_verify_kda_call(projected, history, state, chunk, by_head=True)
    separate = rolled_verify_kda_call(
        projected, history, state, chunk, by_head=True, post_states=True
    )
    for ours, theirs in zip(separate, in_place, strict=True):
        np.testing.assert_array_equal(np.asarray(ours), np.asarray(theirs))


def test_prefill_rejects_bf16_instead_of_ignoring_the_flag():
    config = MegakernelEngineConfig(
        role="prefill",
        tensor_parallel_size=32,
        decode_context_parallel_size=32,
        block_size=256,
        max_num_seqs=1,
        max_model_len=8192,
        max_num_batched_tokens=8192,
        mamba_ssm_cache_dtype="bfloat16",
    )
    with pytest.raises(NotImplementedError, match="decode-only"):
        program.check(config)
