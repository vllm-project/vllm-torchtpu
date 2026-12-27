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

import contextlib
import dataclasses
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from runner_input_test_utils import _fake_tpu_events, _make_runner, _scheduler_output

from vllm_torchtpu.runner.pcp.sharding_plan import PcpDraftLayout
from vllm_torchtpu.runner.speculative_decoding_manager import SpeculativeDecodingManager
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncPreResults


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize(
    "computed,prompt,scheduled,pcp_size,mtp_enabled,rejected",
    [
        (8, 8, 1, 2, True, True),  # Decode without a draft.
        (8, 8, 2, 2, True, True),  # K=1 target verification.
        (7, 8, 2, 2, True, True),  # A chunk crossing the prompt boundary.
        (9, 8, 1, 2, True, True),  # A resumed request already past prefill.
        (0, 8, 4, 2, True, False),  # Intermediate prefill chunk.
        (7, 8, 1, 2, True, False),  # Final prompt token produces the first output.
        (0, 8, 8, 2, True, False),  # Unchunked prefill.
        (8, 8, 2, 2, False, False),  # PCP without MTP.
        (8, 8, 2, 1, True, False),  # MTP without PCP.
        (8, 8, 2, 1, False, False),  # Neither PCP nor MTP.
    ],
)
def test_execute_model_pcp_mtp_prefill_only_boundary(
    computed, prompt, scheduled, pcp_size, mtp_enabled, rejected, async_scheduling
):
    # Put a valid prefill first so validation must cover the whole batch.
    scheduled_tokens = [4, scheduled]
    runner = _make_runner(
        num_computed_tokens=[0, computed],
        prompt_tokens=[8, prompt],
        scheduled_tokens=scheduled_tokens,
        token_paddings=[256],
        mtp_enabled=mtp_enabled,
        pcp_size=pcp_size,
    )
    runner.execute_model_state = None
    runner.scheduler_config.async_scheduling = async_scheduling
    # The fixture already represents the batch after the scheduler update.
    runner._update_states = lambda _: None
    runner._unmap_disjoint_async_results = lambda: None

    class ForwardBoundaryReached(Exception):
        pass

    def stop_before_forward(_):
        raise ForwardBoundaryReached

    runner._reorder_batch_for_rpa = stop_before_forward
    if rejected:
        with pytest.raises(RuntimeError, match="Prefill-only MTP.*req1"):
            TPUModelRunner.execute_model(runner, _scheduler_output(scheduled_tokens))
    else:
        with pytest.raises(ForwardBoundaryReached):
            TPUModelRunner.execute_model(runner, _scheduler_output(scheduled_tokens))


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_execute_model_pcp_mtp_prefill_only_strips_placeholder_padding(
    async_scheduling,
):
    """`execute_model` strips all-`-1` placeholder rows crossing a prompt
    boundary before the prefill-only MTP check runs, so the step reaches
    forward instead of raising RuntimeError."""
    scheduled_tokens = [4, 2]
    runner = _make_runner(
        num_computed_tokens=[0, 7],
        prompt_tokens=[8, 8],
        scheduled_tokens=scheduled_tokens,
        token_paddings=[256],
        mtp_enabled=True,
        pcp_size=2,
    )
    runner.execute_model_state = None
    runner.scheduler_config.async_scheduling = async_scheduling
    runner._update_states = lambda _: None
    runner._unmap_disjoint_async_results = lambda: None

    class ForwardBoundaryReached(Exception):
        pass

    seen: list[object] = []

    def stop_before_forward(sched):
        seen.append(sched)
        raise ForwardBoundaryReached

    @dataclasses.dataclass
    class _FakeSchedulerOutput:
        total_num_scheduled_tokens: int
        num_scheduled_tokens: dict[str, int]
        scheduled_new_reqs: list
        scheduled_cached_reqs: object
        scheduled_spec_decode_tokens: dict[str, list[int]]
        scheduled_encoder_inputs: dict

    runner._reorder_batch_for_rpa = stop_before_forward
    sched = _FakeSchedulerOutput(
        total_num_scheduled_tokens=sum(scheduled_tokens),
        num_scheduled_tokens={"req0": 4, "req1": 2},
        scheduled_new_reqs=[
            SimpleNamespace(req_id="req1", num_computed_tokens=7, prompt_len=8)
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req0"], num_computed_tokens=[0]
        ),
        scheduled_spec_decode_tokens={"req1": [-1]},
        scheduled_encoder_inputs={},
    )
    with pytest.raises(ForwardBoundaryReached):
        TPUModelRunner.execute_model(runner, sched)
    assert seen[0].num_scheduled_tokens["req1"] == 1
    assert seen[0].scheduled_spec_decode_tokens == {}


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_strip_prefill_only_padding_real_scheduler_rollback(
    tmp_path, async_scheduling
):
    """Strip a real padded step emitted by `Scheduler` / `AsyncScheduler` and
    verify `update_from_output` rolls `num_computed_tokens` back to the prompt
    length and clears `num_output_placeholders`."""
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        SpeculativeConfig,
        VllmConfig,
    )
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request
    from vllm.v1.structured_output import StructuredOutputManager

    from vllm_torchtpu.runner.prefill_only_padding import strip_prefill_only_padding

    block_size = 16
    num_blocks = 16
    num_spec_tokens = 2
    model_dir = tmp_path / "opt_config"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["OPTForCausalLM"],
                "model_type": "opt",
                "hidden_size": 64,
                "num_attention_heads": 2,
                "num_hidden_layers": 2,
                "ffn_dim": 128,
                "max_position_embeddings": 2048,
                "vocab_size": 1000,
            }
        )
    )
    model_config = ModelConfig(
        model=str(model_dir),
        tokenizer=str(model_dir),
        skip_tokenizer_init=True,
        dtype="float16",
        seed=42,
        max_model_len=2048,
    )
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=64,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=async_scheduling,
        ),
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=block_size,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
        speculative_config=SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=num_spec_tokens,
            prompt_lookup_max=4,
        ),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer0"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=32,
                    dtype=torch.float16,
                ),
            )
        ],
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    scheduler_cls = AsyncScheduler if async_scheduling else Scheduler
    scheduler = scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=block_size,
    )
    init_none_hash(sha256)
    hasher = get_request_block_hasher(block_size, sha256)

    prompt = list(range(1, block_size + 2))
    seed_params = SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False)
    seed_req = Request("req_seed", prompt, seed_params, None, block_hasher=hasher)
    scheduler.add_request(seed_req)
    seed_out = scheduler.schedule()
    scheduler.update_from_output(
        seed_out,
        ModelRunnerOutput(
            req_ids=["req_seed"],
            sampled_token_ids=[[42]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None],
        ),
    )

    params = SamplingParams(max_tokens=4, ignore_eos=True, detokenize=False)
    req = Request("req1", prompt, params, None, block_hasher=hasher)
    scheduler.add_request(req)
    sched_out = scheduler.schedule()
    assert [nrd.req_id for nrd in sched_out.scheduled_new_reqs] == ["req1"]
    assert sched_out.scheduled_spec_decode_tokens == {"req1": [-1] * num_spec_tokens}
    assert sched_out.num_scheduled_tokens["req1"] == 1 + num_spec_tokens

    trimmed = strip_prefill_only_padding(sched_out)
    assert trimmed is not sched_out
    assert trimmed.num_scheduled_tokens["req1"] == 1
    assert trimmed.total_num_scheduled_tokens == 1
    assert trimmed.scheduled_spec_decode_tokens == {}
    assert sched_out.num_scheduled_tokens["req1"] == 1 + num_spec_tokens
    assert sched_out.scheduled_spec_decode_tokens == {"req1": [-1] * num_spec_tokens}

    scheduler.update_from_output(
        sched_out,
        ModelRunnerOutput(
            req_ids=["req1"],
            sampled_token_ids=[[99]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None],
        ),
    )
    assert req.num_computed_tokens == len(prompt)
    assert req.num_output_placeholders == 0
    assert req.output_token_ids == [99]


@pytest.mark.parametrize("bucket", [1, 4])
@pytest.mark.parametrize("chunk_size", [1, 2, 8])
@pytest.mark.parametrize("hybrid", [False, True])
def test_prepare_inputs_routes_reordered_verify_per_chunk(bucket, chunk_size, hybrid):
    """Protect the real prepare-inputs boundary, not a hand-made distribution.

    Both RPA routes must keep prefill in MIXED. Hybrid GDN always includes
    verification, independently of whether the RPA bucket is widened.
    """
    scheduled = [16, 3, 1, 3, 1]
    runner = _make_runner(
        num_computed_tokens=[0, 8, 8, 8, 8],
        prompt_tokens=[16, 8, 8, 8, 8],
        scheduled_tokens=scheduled,
        token_paddings=[256],
        pcp_size=1,
    )
    runner.reorder_batch_threshold = bucket
    runner.num_reqs_max_model_len = chunk_size
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=2)
    runner.spec_decode_manager = SpeculativeDecodingManager(runner)
    if hybrid:
        runner.mamba_slot_read_offsets = torch.zeros(8, dtype=torch.int32)
        runner._combined_request_distribution_cpu = torch.zeros(6, dtype=torch.int32)
    sched = _scheduler_output(scheduled)
    sched.scheduled_spec_decode_tokens = {"req1": [1, 2], "req3": [3, 4]}
    batch = runner.input_batch

    def swap_states(i, j):
        batch.req_ids[i], batch.req_ids[j] = batch.req_ids[j], batch.req_ids[i]
        batch.req_id_to_index[batch.req_ids[i]] = i
        batch.req_id_to_index[batch.req_ids[j]] = j
        for array in (
            batch.num_computed_tokens_cpu,
            batch.num_prompt_tokens,
            batch.token_ids_cpu,
        ):
            array[[i, j]] = array[[j, i]]
        table = batch.block_table[0]._table
        table[[i, j]] = table[[j, i]]

    batch.swap_states = swap_states
    num_decode, num_windowed = TPUModelRunner._reorder_batch_for_rpa(runner, sched)
    assert (num_decode, num_windowed) == (2, 4)
    assert [sched.num_scheduled_tokens[r] for r in batch.req_ids] == [1, 1, 3, 3, 16]
    # Independent per-request expectations in the reordered batch.
    rpa_membership = [True, True, bucket > 1, bucket > 1, False]
    gdn_membership = [True, True, True, True, False]
    start = 0
    while start < 5:
        prepared = TPUModelRunner._prepare_inputs(
            runner, sched, start, num_decode, num_windowed
        )
        metadata = prepared[0]["layer.0"]
        end = prepared[4]
        expected_decode = sum(rpa_membership[start:end])
        assert metadata.request_distribution.tolist() == [
            expected_decode,
            expected_decode,
            end - start,
        ]
        expected_lengths = [1, 1, 3, 3, 16][start:end]
        assert (
            torch.diff(metadata.query_start_loc)[: end - start].tolist()
            == expected_lengths
        )
        if hybrid:
            expected_windowed = sum(gdn_membership[start:end])
            assert (
                runner._attn_metadata_builder_ctx.mamba_request_distribution.tolist()
                == [expected_windowed, expected_windowed, end - start]
            )
        start = end


def _run_dummy_run(monkeypatch, runner, *, num_tokens=256):
    _fake_tpu_events(monkeypatch)

    def capture_forward_context(attn_metadata, *_args, **_kwargs):
        runner._captured_dummy_attn_metadata = attn_metadata
        return contextlib.nullcontext()

    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.set_forward_context",
        capture_forward_context,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context",
        lambda *_args, **_kwargs: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.synchronize_tensors",
        lambda *_args, **_kwargs: None,
    )

    runner.maybe_select_dummy_loras = lambda *_args, **_kwargs: contextlib.nullcontext()
    runner.model_adapter = None
    runner.forward_model = MagicMock(
        side_effect=lambda input_ids,
        positions,
        inputs_embeds,
        intermediate_tensors=None: (
            torch.zeros((positions.shape[-1], 4), dtype=torch.float32),
            None,
        )
    )

    TPUModelRunner._dummy_run(
        runner,
        num_tokens,
        runner.num_reqs_max_model_len,
        runner.input_batch.block_table[0].max_num_blocks_per_req,
        use_max_model_len=True,
    )
    return getattr(runner, "_attn_metadata_builder_ctx", None)


def test_prepare_inputs_builds_rank_local_partial_layout():
    scheduled = [32]
    runner = _make_runner(
        num_computed_tokens=[0],
        prompt_tokens=scheduled,
        scheduled_tokens=scheduled,
        token_paddings=[256],
        pcp_size=2,
        pcp_rank=1,
    )

    attn_metadata, logits_indices, *_ = TPUModelRunner._prepare_inputs(
        runner, _scheduler_output(scheduled), 0, 0
    )

    md = attn_metadata["layer.0"]
    assert runner.input_ids.shape[0] == 256
    assert runner.position_ids.shape[0] == 256
    torch.testing.assert_close(
        runner.input_ids[:16].cpu(), torch.arange(116, 132, dtype=torch.int32)
    )
    torch.testing.assert_close(
        runner.input_ids[16:].cpu(), torch.zeros(240, dtype=torch.int32)
    )
    torch.testing.assert_close(
        runner.position_ids[:16].cpu(), torch.arange(16, 32, dtype=torch.int32)
    )
    torch.testing.assert_close(
        runner.position_ids[16:].cpu(), torch.zeros(240, dtype=torch.int32)
    )
    assert not hasattr(
        runner._attn_metadata_builder_ctx, "pcp_attention_metadata_by_gid"
    )
    assert md.use_pcp_streaming is True
    torch.testing.assert_close(
        logits_indices.cpu(), torch.tensor([271] + [-1] * 7, dtype=torch.int32)
    )


def test_prepare_inputs_pcp_long_context_step_is_not_bounded():
    # One 64K-token step of one request: far past the batched kernel's SMEM
    # schedule, which no layer here runs.
    scheduled = [65536]
    runner = _make_runner(
        num_computed_tokens=[0],
        prompt_tokens=scheduled,
        scheduled_tokens=scheduled,
        token_paddings=[65536],
        pcp_size=2,
        pcp_rank=0,
    )

    attn_metadata, *_ = TPUModelRunner._prepare_inputs(
        runner, _scheduler_output(scheduled), 0, 0
    )

    assert runner._attention_schedule_capacity() is None
    md = attn_metadata["layer.0"]
    assert md.use_pcp_streaming is True
    assert runner.seq_lens_np[0] == 65536


def test_prepare_inputs_pcp_mtp_snapshots_request_major_tokens_before_pack():
    scheduled = [25]
    runner = _make_runner(
        num_computed_tokens=[0],
        prompt_tokens=scheduled,
        scheduled_tokens=scheduled,
        token_paddings=[256],
        mtp_enabled=True,
        pcp_size=2,
        pcp_rank=1,
    )

    prepared = TPUModelRunner._prepare_inputs(
        runner, _scheduler_output(scheduled), 0, 0
    )

    request_major_input_ids, pcp_draft_layout = prepared[-2:]
    assert isinstance(pcp_draft_layout, PcpDraftLayout)
    assert request_major_input_ids is not None
    assert request_major_input_ids.shape == (512,)
    torch.testing.assert_close(
        request_major_input_ids[:25].cpu(), torch.arange(100, 125, dtype=torch.int32)
    )
    torch.testing.assert_close(
        request_major_input_ids[25:].cpu(), torch.zeros(487, dtype=torch.int32)
    )
    # The target input still owns the packed rank-local representation.
    torch.testing.assert_close(
        runner.input_ids[:9].cpu(), torch.arange(116, 125, dtype=torch.int32)
    )


def test_prepare_inputs_pcp_mtp_returns_each_chunks_own_plan():
    scheduled = [17, 25]
    runner = _make_runner(
        num_computed_tokens=[0, 0],
        prompt_tokens=scheduled,
        scheduled_tokens=scheduled,
        token_paddings=[32],
        mtp_enabled=True,
        pcp_size=2,
        pcp_rank=0,
    )
    runner.num_reqs_max_model_len = 1

    first_prepared = TPUModelRunner._prepare_inputs(
        runner, _scheduler_output(scheduled), 0, 0
    )
    first_input_ids, first_draft = first_prepared[-2:]
    assert isinstance(first_draft, PcpDraftLayout)
    first_req_to_packed = first_draft.padded_request_to_packed.copy()

    second_prepared = TPUModelRunner._prepare_inputs(
        runner, _scheduler_output(scheduled), 1, 0
    )
    second_input_ids, second_draft = second_prepared[-2:]

    assert isinstance(second_draft, PcpDraftLayout)
    assert first_draft is not second_draft
    assert first_draft.padded_request_to_packed.shape == (64,)
    assert second_draft.padded_request_to_packed.shape == (64,)
    assert not np.array_equal(
        first_draft.padded_request_to_packed,
        second_draft.padded_request_to_packed,
    )
    np.testing.assert_array_equal(
        first_draft.padded_request_to_packed,
        first_req_to_packed,
    )
    torch.testing.assert_close(
        first_input_ids[:17].cpu(), torch.arange(100, 117, dtype=torch.int32)
    )
    torch.testing.assert_close(
        second_input_ids[:25].cpu(), torch.arange(200, 225, dtype=torch.int32)
    )


def test_prepare_inputs_builds_rank_local_multi_request_partial_layout():
    scheduled = [512, 512]
    runner = _make_runner(
        num_computed_tokens=[0, 0],
        prompt_tokens=scheduled,
        scheduled_tokens=scheduled,
        token_paddings=[512],
        pcp_size=2,
        pcp_rank=1,
    )

    attn_metadata, logits_indices, *_ = TPUModelRunner._prepare_inputs(
        runner, _scheduler_output(scheduled), 0, 0
    )

    md = attn_metadata["layer.0"]
    assert runner.input_ids.shape[0] == 512
    assert runner.position_ids.shape[0] == 512
    torch.testing.assert_close(
        runner.input_ids[:16].cpu(), torch.arange(116, 132, dtype=torch.int32)
    )
    torch.testing.assert_close(
        runner.input_ids[256:272].cpu(), torch.arange(216, 232, dtype=torch.int32)
    )
    torch.testing.assert_close(
        runner.position_ids[:16].cpu(), torch.arange(16, 32, dtype=torch.int32)
    )
    torch.testing.assert_close(
        runner.position_ids[256:272].cpu(), torch.arange(16, 32, dtype=torch.int32)
    )
    assert md.use_pcp_streaming is True
    torch.testing.assert_close(
        logits_indices.cpu(),
        torch.tensor([767, 1023] + [-1] * 6, dtype=torch.int32),
    )


def test_prepare_inputs_builds_rank_local_unaligned_partial_layout():
    scheduled = [25]
    runner = _make_runner(
        num_computed_tokens=[0],
        prompt_tokens=scheduled,
        scheduled_tokens=scheduled,
        token_paddings=[256],
        pcp_size=2,
        pcp_rank=1,
    )

    attn_metadata, logits_indices, *_ = TPUModelRunner._prepare_inputs(
        runner, _scheduler_output(scheduled), 0, 0
    )

    md = attn_metadata["layer.0"]
    assert runner.input_ids.shape[0] == 256
    torch.testing.assert_close(
        runner.input_ids[:9].cpu(), torch.arange(116, 125, dtype=torch.int32)
    )
    torch.testing.assert_close(
        runner.input_ids[9:].cpu(), torch.zeros(247, dtype=torch.int32)
    )
    torch.testing.assert_close(
        runner.position_ids[:9].cpu(), torch.arange(16, 25, dtype=torch.int32)
    )
    assert md.use_pcp_streaming is True
    torch.testing.assert_close(
        logits_indices.cpu(),
        torch.tensor([264] + [-1] * 7, dtype=torch.int32),
    )


def test_prepare_inputs_pcp_mrope_keeps_rank_major_real_positions():
    scheduled = [25]
    runner = _make_runner(
        num_computed_tokens=[0],
        prompt_tokens=scheduled,
        scheduled_tokens=scheduled,
        token_paddings=[256],
        uses_mrope=True,
        pcp_size=2,
        pcp_rank=1,
    )

    attn_metadata, *_ = TPUModelRunner._prepare_inputs(
        runner, _scheduler_output(scheduled), 0, 0
    )

    md = attn_metadata["layer.0"]
    assert runner.position_ids.shape == (3, 256)
    expected = torch.stack(
        (
            torch.arange(16, 25, dtype=torch.int32),
            torch.arange(1016, 1025, dtype=torch.int32),
            torch.arange(2016, 2025, dtype=torch.int32),
        )
    )
    torch.testing.assert_close(runner.position_ids[:, :9].cpu(), expected)
    torch.testing.assert_close(
        runner.position_ids[:, 9:].cpu(), torch.zeros((3, 247), dtype=torch.int32)
    )
    assert md.use_pcp_streaming is True


def test_dummy_run_partial_layout_decode_like_metadata_routes_to_streaming(monkeypatch):
    runner = _make_runner(
        num_computed_tokens=[0],
        prompt_tokens=[512],
        scheduled_tokens=[32],
        token_paddings=[256],
    )

    ctx = _run_dummy_run(monkeypatch, runner)

    assert ctx.use_pcp_streaming is True
    torch.testing.assert_close(
        ctx.request_distribution.cpu(), torch.tensor([8, 8, 8], dtype=torch.int32)
    )
    torch.testing.assert_close(
        ctx.query_start_loc.cpu(), torch.arange(9, dtype=torch.int32)
    )
    torch.testing.assert_close(ctx.seq_lens.cpu(), torch.ones(8, dtype=torch.int32))
    assert runner.forward_model.call_args.kwargs["input_ids"].shape == (256,)
    torch.testing.assert_close(
        runner.forward_model.call_args.kwargs["positions"][:16].cpu(),
        torch.zeros(16, dtype=torch.int32),
    )


def test_dummy_run_marks_inactive_request_rows_after_cache_init(monkeypatch):
    runner = _make_runner(
        num_computed_tokens=[0],
        prompt_tokens=[64],
        scheduled_tokens=[1],
        token_paddings=[256],
    )

    ctx = _run_dummy_run(monkeypatch, runner, num_tokens=3)
    md = runner._captured_dummy_attn_metadata["layer.0"]

    assert ctx is not None
    torch.testing.assert_close(
        md.query_start_loc.cpu(),
        torch.tensor([0, 1, 2, 3, 3, 3, 3, 3, 3], dtype=torch.int32),
    )
    torch.testing.assert_close(
        md.request_distribution.cpu(), torch.tensor([3, 3, 3], dtype=torch.int32)
    )


def test_dummy_run_marks_inactive_request_rows_before_cache_init(monkeypatch):
    runner = _make_runner(
        num_computed_tokens=[0],
        prompt_tokens=[64],
        scheduled_tokens=[1],
        token_paddings=[256],
    )
    runner.kv_cache_config = None
    runner._attn_layer_names = ["layer.0"]

    ctx = _run_dummy_run(monkeypatch, runner, num_tokens=3)
    md = runner._captured_dummy_attn_metadata["layer.0"]

    assert ctx is None
    torch.testing.assert_close(
        md.query_start_loc.cpu(),
        torch.tensor([0, 1, 2, 3, 3, 3, 3, 3, 3], dtype=torch.int32),
    )
    torch.testing.assert_close(
        md.request_distribution.cpu(), torch.tensor([3, 3, 3], dtype=torch.int32)
    )
    assert md.use_pcp_streaming is True


def test_dummy_run_preinit_and_postinit_share_metadata_pytree(monkeypatch):
    import jax

    def make_runner():
        return _make_runner(
            num_computed_tokens=[0],
            prompt_tokens=[64],
            scheduled_tokens=[1],
            token_paddings=[256],
        )

    postinit_runner = make_runner()
    _run_dummy_run(monkeypatch, postinit_runner, num_tokens=3)
    postinit_md = postinit_runner._captured_dummy_attn_metadata["layer.0"]

    preinit_runner = make_runner()
    preinit_runner.kv_cache_config = None
    preinit_runner._attn_layer_names = ["layer.0"]
    _run_dummy_run(monkeypatch, preinit_runner, num_tokens=3)
    preinit_md = preinit_runner._captured_dummy_attn_metadata["layer.0"]

    assert jax.tree_util.tree_structure(preinit_md) == (
        jax.tree_util.tree_structure(postinit_md)
    )
    for field in (
        "input_positions",
        "block_tables",
        "seq_lens",
        "query_start_loc",
        "request_distribution",
    ):
        preinit_value = getattr(preinit_md, field)
        postinit_value = getattr(postinit_md, field)
        assert preinit_value.shape == postinit_value.shape
        assert preinit_value.dtype == postinit_value.dtype


def test_prepare_inputs_batch_flat_decode_can_leave_rank_with_only_padding():
    scheduled = [1, 1]
    runner = _make_runner(
        num_computed_tokens=[16, 16],
        prompt_tokens=[16, 16],
        scheduled_tokens=scheduled,
        token_paddings=[2],
        pcp_size=2,
        pcp_rank=1,
    )

    attn_metadata, logits_indices, *_ = TPUModelRunner._prepare_inputs(
        runner, _scheduler_output(scheduled), 0, 2
    )

    md = attn_metadata["layer.0"]
    assert runner.input_ids.shape[0] == 2
    assert runner.position_ids.shape[0] == 2
    torch.testing.assert_close(
        runner.input_ids.cpu(), torch.zeros(2, dtype=torch.int32)
    )
    torch.testing.assert_close(
        runner.position_ids.cpu(), torch.zeros(2, dtype=torch.int32)
    )
    assert md.use_pcp_streaming is True
    torch.testing.assert_close(
        md.request_distribution.cpu(), torch.tensor([2, 2, 2], dtype=torch.int32)
    )
    torch.testing.assert_close(
        logits_indices.cpu(), torch.tensor([0, 1] + [-1] * 6, dtype=torch.int32)
    )


def test_prepare_inputs_pcp_owner_does_not_rotate_with_absolute_q_start():
    scheduled = [1]
    runner = _make_runner(
        num_computed_tokens=[16],
        prompt_tokens=[64],
        scheduled_tokens=scheduled,
        token_paddings=[8],
        pcp_size=2,
        pcp_rank=0,
    )

    _, logits_indices, *_ = TPUModelRunner._prepare_inputs(
        runner, _scheduler_output(scheduled), 0, 1
    )
    torch.testing.assert_close(
        logits_indices.cpu(), torch.tensor([0] + [-1] * 7, dtype=torch.int32)
    )
    torch.testing.assert_close(
        runner.position_ids.cpu()[:1], torch.tensor([16], dtype=torch.int32)
    )

    runner.input_batch.num_computed_tokens_cpu[0] = 32
    _, logits_indices, *_ = TPUModelRunner._prepare_inputs(
        runner, _scheduler_output(scheduled), 0, 1
    )

    torch.testing.assert_close(
        logits_indices.cpu(), torch.tensor([0] + [-1] * 7, dtype=torch.int32)
    )
    torch.testing.assert_close(
        runner.position_ids.cpu()[:1], torch.tensor([32], dtype=torch.int32)
    )


def test_prepare_inputs_batch_flat_owner_preserves_history_positions_and_logits():
    scheduled = [25, 23]
    runner = _make_runner(
        num_computed_tokens=[100, 200],
        prompt_tokens=[125, 223],
        scheduled_tokens=scheduled,
        token_paddings=[32],
        pcp_size=2,
        pcp_rank=1,
    )

    attn_metadata, logits_indices, *_ = TPUModelRunner._prepare_inputs(
        runner, _scheduler_output(scheduled), 0, 0
    )

    expected_ids = torch.cat(
        (
            torch.arange(216, 225, dtype=torch.int32),
            torch.arange(400, 407, dtype=torch.int32),
            torch.zeros(16, dtype=torch.int32),
        )
    )
    expected_positions = torch.cat(
        (
            torch.arange(116, 125, dtype=torch.int32),
            torch.arange(200, 207, dtype=torch.int32),
            torch.zeros(16, dtype=torch.int32),
        )
    )
    torch.testing.assert_close(runner.input_ids.cpu(), expected_ids)
    torch.testing.assert_close(runner.position_ids.cpu(), expected_positions)
    torch.testing.assert_close(
        logits_indices.cpu(),
        torch.tensor([40, 31] + [-1] * 6, dtype=torch.int32),
    )

    md = attn_metadata["layer.0"]
    torch.testing.assert_close(
        md.query_start_loc.cpu()[:3], torch.tensor([0, 25, 48], dtype=torch.int32)
    )
    torch.testing.assert_close(
        md.seq_lens.cpu()[:2], torch.tensor([125, 223], dtype=torch.int32)
    )
    assert not hasattr(runner._attn_metadata_builder_ctx, "token_owner_start_offsets")


def _make_attention_capacity_runner(monkeypatch, pcp_size):
    from jax.experimental.pallas import tpu as pltpu
    from vllm.config import CacheConfig

    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl

    # Run the real capacity arithmetic using JAX's static chip specification;
    # neither the runner nor this fixture initializes a TPU device.
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    impl = MagicMock(spec=PallasAttentionBackendImpl)
    impl.runs_batched_rpa_schedule.return_value = pcp_size == 1
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.get_layers_from_vllm_config",
        lambda _config, _layer_type: {"layer.0": SimpleNamespace(impl=impl)},
    )
    runner = object.__new__(TPUModelRunner)
    runner._attention_runs_batched_kernel = None
    runner._attention_capacity = {}
    runner.parallel_config = SimpleNamespace(prefill_context_parallel_size=pcp_size)
    runner.vllm_config = SimpleNamespace(parallel_config=runner.parallel_config)
    runner.cache_config = CacheConfig(block_size=256)
    runner.cache_config.kv_cache_layout = "LBNHC"
    runner._attention_kernel_block_size = 256
    runner.model_config = SimpleNamespace(
        dtype=torch.bfloat16, get_num_attention_heads=lambda _: 32
    )
    runner.num_kv_heads = 2
    runner.head_size = 256
    runner.max_num_reqs = 64
    runner.num_reqs_max_model_len = 64
    runner.max_model_len = 262144
    runner.most_model_len = None
    runner.num_reqs_most_model_len = None
    runner._attention_kv_cache_group_id = None
    runner.kv_cache_dtype = torch.float8_e4m3fn
    return runner


@pytest.mark.parametrize(
    "q_lens,kv_lens,num_decode",
    [
        ([32768], [32768], 0),
        ([32768], [65536], 0),
        ([1, 32768], [262144, 65536], 1),
        ([1] * 64, [262144] * 64, 64),
    ],
    ids=["prefill", "history", "mixed", "decode"],
)
def test_pcp_streaming_does_not_use_batched_smem_capacity(
    monkeypatch, q_lens, kv_lens, num_decode
):
    runner = _make_attention_capacity_runner(monkeypatch, pcp_size=8)
    runner.seq_lens_np = np.asarray(kv_lens, dtype=np.int32)
    runner._check_attention_schedule(len(q_lens), np.asarray(q_lens), num_decode)
    # The backend also serves ordinary RPA, but PCP dispatches the distinct
    # compact streaming schedule for every request distribution.
    assert runner._attention_schedule_capacity() is None
    assert runner._attention_runs_batched_kernel is False


@pytest.mark.parametrize("uses_mrope", [False, True])
def test_prepare_inputs_pcp_ignores_unmapped_async_spec_results(uses_mrope):
    """Async spec results that no request continues, kept for their copy, must
    not be applied.

    _unmap_disjoint_async_results() keeps results whose req_id_to_index_copy is
    empty (nothing committed, or every request left the batch) until
    sample_tokens() waits on their D2H copy. A PCP prefill step that
    follows must skip the rejected-token subtraction: no request maps, and its
    index arrays are sized by the global padded token count while position_ids
    holds only this rank's shard (qwen35-pcp4-dp4-disagg-correctness crashed
    with a 4096 vs 16384 shape mismatch).
    """
    scheduled = [32]
    runner = _make_runner(
        num_computed_tokens=[0],
        prompt_tokens=scheduled,
        scheduled_tokens=scheduled,
        token_paddings=[256],
        uses_mrope=uses_mrope,
        mtp_enabled=True,
        pcp_size=2,
        pcp_rank=1,
    )
    runner.scheduler_config.async_scheduling = True
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=1)
    runner.spec_decode_manager = SpeculativeDecodingManager(runner)
    runner._pre_async_results = AsyncPreResults(
        req_ids=["req-finished"],
        next_tokens_tpu=torch.tensor([[7, 8]], dtype=torch.int32),
        request_seq_lens=[],
        discard_sampled_tokens_req_indices=[0],
        req_id_to_index_copy={},
        spec_decode_num_rejected_tokens=torch.tensor([1], dtype=torch.int32),
    )

    TPUModelRunner._prepare_inputs(runner, _scheduler_output(scheduled), 0, 0)

    # Positions are this rank's shard, unchanged by any subtraction.
    assert runner.position_ids.shape[-1] == 256
    if not uses_mrope:
        torch.testing.assert_close(
            runner.position_ids[:16].cpu(), torch.arange(16, 32, dtype=torch.int32)
        )


def test_non_pcp_vs_pcp_zero_pad_tail_and_token_padding_update():
    non_pcp = _make_runner(
        num_computed_tokens=[0],
        prompt_tokens=[10],
        scheduled_tokens=[10],
        token_paddings=[32],
        uses_mrope=True,
        pcp_size=1,
    )
    assert non_pcp.pcp_manager is None
    non_pcp.input_ids_cpu.fill_(999)
    non_pcp._calc_mrope_positions = lambda _so: non_pcp.mrope_positions.cpu.fill_(777)
    non_pcp._token_padding_state = SimpleNamespace(update=MagicMock())

    TPUModelRunner._prepare_inputs(non_pcp, _scheduler_output([10]), 0, 0)
    assert non_pcp._last_non_pcp_local_num_tokens == 10
    assert torch.all(non_pcp.input_ids[10:32] == 0)
    assert torch.all(non_pcp.position_ids[:, 10:32] == 0)
    TPUModelRunner._token_padding_update(non_pcp, 32)
    non_pcp._token_padding_state.update.assert_called_once_with(10, 32)

    pcp = _make_runner(
        num_computed_tokens=[0],
        prompt_tokens=[10],
        scheduled_tokens=[10],
        token_paddings=[32],
        pcp_size=2,
        pcp_rank=0,
    )
    assert pcp.pcp_manager is not None
    pcp._token_padding_state = SimpleNamespace(update=MagicMock())

    pcp._last_non_pcp_local_num_tokens = 12
    TPUModelRunner._prepare_inputs(pcp, _scheduler_output([10]), 0, 0)
    assert pcp._last_non_pcp_local_num_tokens is None
    TPUModelRunner._token_padding_update(pcp, 32)
    pcp._token_padding_state.update.assert_called_once_with(32, 32)
