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
"""Timed prefill-shaped dummy runs behind the pipeline chunk scheduler."""

import contextlib
import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.config import CacheConfig
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.core.pp_chunk_scheduler import TpuPipelineChunkScheduler
from vllm_torchtpu.core.pp_chunks import StepCostModel, schedule_pairs
from vllm_torchtpu.kernels.experimental.batched_rpa import wrapper as rpa_batched
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackendImpl,
    PallasBatchedRPAAttentionBackendImpl,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

# The CPU runner harness of the PCP integration tests builds a runner whose
# metadata path is real down to the attention builder.
_harness = importlib.import_module("test_pcp_runner_integration")


def _profile_run(monkeypatch, runner, num_tokens, prefix, first_stage=True):
    _harness._fake_tpu_events(monkeypatch)
    seen = {}

    def capture_forward_context(attn_metadata, *_args, **_kwargs):
        seen["metadata"] = attn_metadata
        return contextlib.nullcontext()

    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.set_forward_context", capture_forward_context
    )
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context",
        lambda *_args, **_kwargs: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.synchronize_tensors",
        lambda tensors=None, **_kwargs: seen.setdefault("synced", []).append(tensors),
    )
    runner.maybe_select_dummy_loras = lambda *_args, **_kwargs: contextlib.nullcontext()
    runner.model_adapter = None
    runner._pp_is_first = first_stage
    runner.vocab_size = 1000
    runner._profile_inputs = {}
    runner._profile_input = TPUModelRunner._profile_input.__get__(runner)
    runner._pp_intermediate_template = {
        "hidden_states": ((4,), torch.float32),
        "residual": ((4,), torch.float32),
    }
    runner._pp_intermediate_tensors = TPUModelRunner._pp_intermediate_tensors.__get__(
        runner
    )

    def forward(input_ids, positions, inputs_embeds, intermediate_tensors):
        seen["input_ids"] = input_ids
        seen["intermediate"] = intermediate_tensors
        rows = positions.shape[-1]
        if first_stage:
            return torch.zeros((rows, 4)), None
        return IntermediateTensors({"hidden_states": torch.zeros((rows, 4))}), None

    runner.forward_model = MagicMock(side_effect=forward)
    elapsed = TPUModelRunner._dummy_run(
        runner,
        num_tokens,
        runner.num_reqs_max_model_len,
        runner.input_batch.block_table[0].max_num_blocks_per_req,
        use_max_model_len=True,
        profile_prefix=prefix,
    )
    return elapsed, seen["metadata"]["layer.0"], seen


def _runner(max_model_len=4096):
    runner = _harness._make_runner(
        num_computed_tokens=[0],
        prompt_tokens=[32],
        scheduled_tokens=[32],
        token_paddings=[256],
    )
    runner.max_model_len = max_model_len
    # A dense model: no shared sparse index table rides the hand-off.
    runner._pp_topk_buffer = None
    runner._pp_take_topk_indices = TPUModelRunner._pp_take_topk_indices.__get__(runner)
    return runner


def test_profile_run_is_one_prefill_request_behind_the_prefix(monkeypatch):
    elapsed, md, seen = _profile_run(monkeypatch, _runner(), 256, 512)

    assert isinstance(elapsed, float) and elapsed >= 0.0
    assert md.query_start_loc.tolist() == [0] + [256] * 8
    assert md.seq_lens.tolist() == [768] + [1] * 7
    assert md.request_distribution.tolist() == [0, 0, 1]
    # Token ids vary so rows route on their own.
    assert len(set(seen["input_ids"].tolist())) > 1


def test_profile_run_marks_every_row_valid(monkeypatch):
    runner = _runner()
    runner._token_padding_state = SimpleNamespace(
        update=MagicMock(), local_padding_mask=torch.zeros(256)
    )
    _profile_run(monkeypatch, runner, 256, 0)
    runner._token_padding_state.update.assert_called_once_with(256, 256)
    _profile_run(monkeypatch, runner, 256, None)
    runner._token_padding_state.update.assert_called_with(0, 256)


def test_profile_run_splits_a_bucket_longer_than_the_model(monkeypatch):
    elapsed, md, _ = _profile_run(monkeypatch, _runner(max_model_len=100), 256, 0)
    assert isinstance(elapsed, float)
    assert md.query_start_loc.tolist() == [0, 100, 200, 256] + [256] * 5
    assert md.seq_lens.tolist() == [100, 100, 56] + [1] * 5
    assert md.request_distribution.tolist() == [0, 0, 3]


def test_profile_run_on_a_later_stage_times_random_hidden_states(monkeypatch):
    elapsed, _, seen = _profile_run(monkeypatch, _runner(), 256, 512, first_stage=False)
    assert isinstance(elapsed, float) and elapsed >= 0.0
    hidden = seen["intermediate"]["hidden_states"]
    assert hidden.shape == (256, 4) and hidden.abs().sum() > 0
    # Inputs are materialized before the clock starts; the hand-off output
    # is synchronized after the forward.
    assert [len(t) for t in seen["synced"]] == [3, 1]


def test_plain_dummy_run_keeps_the_decode_shape_and_returns_nothing(monkeypatch):
    elapsed, md, seen = _profile_run(monkeypatch, _runner(), 256, None)

    assert elapsed is None
    assert md.query_start_loc.tolist() == list(range(9))
    assert md.seq_lens.tolist() == [1] * 8
    assert md.request_distribution.tolist() == [8, 8, 8]
    assert seen["input_ids"].abs().sum() == 0


def _bucket_runner(paddings, block_size, mamba_layers, mode, pp=8, cls=None, pcp=1):
    from vllm_torchtpu.core.pp_chunk_scheduler import SCHEDULER_CLS

    runner = MagicMock(spec=TPUModelRunner)
    runner._pcp_enabled = pcp > 1
    runner.num_tokens_paddings = list(paddings)
    runner.max_num_tokens = paddings[-1]
    runner.max_model_len = 65536
    runner.num_reqs_max_model_len = 8
    runner.max_num_blocks_per_req = 16
    runner._pp_chunk_granularity = None
    runner.drafter = None
    runner.kv_cache_config = SimpleNamespace(has_mamba_layers=mamba_layers)
    runner.cache_config = SimpleNamespace(block_size=block_size, mamba_cache_mode=mode)
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp),
        scheduler_config=SimpleNamespace(
            scheduler_cls=SCHEDULER_CLS if cls is None else cls
        ),
        compilation_config=SimpleNamespace(compile_sizes=list(paddings)),
    )
    runner._add_pipeline_chunk_buckets = (
        TPUModelRunner._add_pipeline_chunk_buckets.__get__(runner)
    )
    return runner


def test_chunk_buckets_follow_the_final_block_when_aligned():
    runner = _bucket_runner([16, 4096, 8192, 16384], 4352, True, "align")
    runner._add_pipeline_chunk_buckets()
    assert runner._pp_chunk_granularity == 4352
    assert runner.num_tokens_paddings == [16, 4096, 4352, 8192, 8704, 13056, 16384]
    assert runner.vllm_config.compilation_config.compile_sizes == (
        runner.num_tokens_paddings
    )
    # Idempotent.
    runner._add_pipeline_chunk_buckets()
    assert runner.num_tokens_paddings.count(4352) == 1


def test_chunk_buckets_follow_the_block_without_a_mamba_slot_pool():
    # Under the unified block pool the runner keeps no mamba slot pool, but
    # the scheduler still clips chunks at mamba block boundaries.
    runner = _bucket_runner([16, 4096, 8192, 16384], 2176, True, "align")
    runner._has_mamba_state = False
    runner._add_pipeline_chunk_buckets()
    assert runner._pp_chunk_granularity == 2176


def test_chunk_buckets_use_an_eighth_step_without_mamba_layers():
    runner = _bucket_runner([16, 4096, 8192, 16384], 2176, False, "align")
    runner._add_pipeline_chunk_buckets()
    assert runner._pp_chunk_granularity == 2048


def test_chunk_buckets_use_an_eighth_step_without_alignment():
    runner = _bucket_runner([16, 4096, 8192, 16384], 4352, True, "none")
    runner._add_pipeline_chunk_buckets()
    assert runner._pp_chunk_granularity == 2048
    assert runner.num_tokens_paddings == [
        16,
        2048,
        4096,
        6144,
        8192,
        10240,
        12288,
        14336,
        16384,
    ]


def test_chunk_buckets_hold_whole_query_blocks_under_context_parallelism():
    # An eighth of a 2048-row step is 256 rows, half a query block.
    runner = _bucket_runner([512, 1024, 2048], 4096, False, "none", pp=2, pcp=4)
    runner._add_pipeline_chunk_buckets()
    assert runner._pp_chunk_granularity == 512
    assert runner.num_tokens_paddings == [512, 1024, 1536, 2048]


def test_chunk_buckets_reach_the_draft_compilation_config():
    from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

    runner = _bucket_runner([512, 1024, 2048, 4096], 4096, False, "none", pp=4, pcp=8)
    drafter = MagicMock(spec=Eagle3Proposer)
    drafter.draft_vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(compile_sizes=[512, 1024, 2048, 4096])
    )
    runner.drafter = drafter
    runner._add_pipeline_chunk_buckets()
    assert runner.num_tokens_paddings == [
        512,
        1024,
        1536,
        2048,
        2560,
        3072,
        3584,
        4096,
    ]
    assert drafter.draft_vllm_config.compilation_config.compile_sizes == (
        runner.num_tokens_paddings
    )
    assert runner.vllm_config.compilation_config.compile_sizes == (
        runner.num_tokens_paddings
    )


def _draft_bucket_runner(draft_sizes):
    from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

    runner = _bucket_runner([512, 1024, 2048, 4096], 4096, False, "none", pp=4, pcp=8)
    drafter = MagicMock(spec=Eagle3Proposer)
    drafter.draft_vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(compile_sizes=list(draft_sizes))
    )
    runner.drafter = drafter
    runner._check_draft_buckets = TPUModelRunner._check_draft_buckets.__get__(runner)
    return runner


def test_draft_bucket_check_passes_once_chunk_buckets_reach_the_draft():
    runner = _draft_bucket_runner([512, 1024, 2048, 4096])
    runner._add_pipeline_chunk_buckets()
    runner._check_draft_buckets()


def test_draft_bucket_check_refuses_a_bucket_the_draft_never_compiles():
    runner = _draft_bucket_runner([512, 1024, 2048, 4096])
    runner.num_tokens_paddings = [512, 1024, 1536, 2048, 2560, 3072, 3584, 4096]
    with pytest.raises(RuntimeError, match=r"\[1536, 2560, 3072, 3584\]"):
        runner._check_draft_buckets()


def test_draft_bucket_check_skips_a_stage_without_a_drafter():
    runner = _draft_bucket_runner([512])
    runner.drafter = None
    runner._check_draft_buckets()


def test_capture_model_checks_draft_buckets_after_the_mtp_warmup(monkeypatch):
    from vllm_torchtpu.runner import tpu_runner

    monkeypatch.setattr(
        tpu_runner, "maybe_create_mm_encoder_manager", lambda *_args: None
    )
    runner = MagicMock(spec=TPUModelRunner)
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    runner.enforce_eager = False
    runner.lora_config = None
    runner.vllm_config = runner.device = runner.model = None
    runner.model_adapter = None
    runner._mtp_prefill_only = True
    runner._is_async_drafter = False
    runner._megakernel = None
    calls = []
    runner._warmup_mtp_prefill.side_effect = lambda: calls.append("warmup")
    runner._check_draft_buckets.side_effect = lambda: calls.append("check")
    TPUModelRunner.capture_model(runner)
    assert calls == ["warmup", "check"]


def test_chunk_buckets_are_skipped_without_dynamic_chunks():
    runner = _bucket_runner([16, 16384], 4096, False, "none", cls="x.Y")
    runner._add_pipeline_chunk_buckets()
    assert runner._pp_chunk_granularity is None
    assert runner.num_tokens_paddings == [16, 16384]


def test_profile_pipeline_chunks_times_every_point_twice_and_keeps_faster():
    runner = MagicMock(spec=TPUModelRunner)
    runner.num_tokens_paddings = [16, 4096, 8192, 16384]
    runner.max_num_tokens = 16384
    runner.max_model_len = 65536
    runner.num_reqs_max_model_len = 8
    runner.max_num_blocks_per_req = 16
    runner._pp_chunk_granularity = 2048
    runner.parallel_config = SimpleNamespace(prefill_context_parallel_size=1)
    runner.scheduler_config = SimpleNamespace(max_num_batched_tokens=16384)
    calls = []

    def dummy_run(tokens, num_reqs, num_blocks, use_max_model_len, profile_prefix):
        calls.append((tokens, profile_prefix))
        return 100.0 - (len(calls) % 2 == 0)

    runner._dummy_run = dummy_run
    runner._attention_schedule_capacity = lambda: None
    runner._attention_schedule_plans = lambda: None
    runner.pipeline_chunk_limits = lambda: TPUModelRunner.pipeline_chunk_limits(runner)
    report = TPUModelRunner.profile_pipeline_chunks(runner)

    points = [(t, p) for t, p, _ in report["samples"]]
    assert points == [
        (16, 0),
        (4096, 0),
        (4096, 16384),
        (4096, 32768),
        (8192, 0),
        (8192, 16384),
        (8192, 32768),
        (16384, 0),
        (16384, 16384),
        (16384, 32768),
    ]
    assert calls == [p for p in points for _ in range(2)]
    assert report["samples"][0][:2] == (16, 0)
    # The faster of the two runs is kept.
    assert report["samples"][0][2] == 99.0
    assert report["granularity"] == 2048
    assert report["schedule"] is None


def _profile_runner(paddings, max_tokens, capacity, pcp=1):
    runner = MagicMock(spec=TPUModelRunner)
    runner.num_tokens_paddings = paddings
    runner.max_num_tokens = max_tokens
    runner.parallel_config = SimpleNamespace(prefill_context_parallel_size=pcp)
    runner.scheduler_config = SimpleNamespace(max_num_batched_tokens=max_tokens * pcp)
    runner.max_model_len = 262144
    runner.num_reqs_max_model_len = 64
    runner.max_num_blocks_per_req = 64
    runner._pp_chunk_granularity = max_tokens // 8
    runner._dummy_run = lambda *args, **kwargs: 1.0
    runner._attention_schedule_capacity = lambda: capacity
    runner._attention_schedule_plans = lambda: (
        None if capacity is None else {mode: [c] for mode, c in capacity.items()}
    )
    runner.pipeline_chunk_limits = lambda: TPUModelRunner.pipeline_chunk_limits(runner)
    return runner


def test_profile_skips_points_past_the_schedule_capacity():
    capacity = {"decode": (3912, 1, 1792), "mixed": (13436, 256, 256)}
    runner = _profile_runner([16, 8192, 16384, 32768], 32768, capacity)
    report = TPUModelRunner.profile_pipeline_chunks(runner)
    points = [(t, p) for t, p, _ in report["samples"]]
    # 16K behind 32K needs 10,272 pairs of 256x256 tiles; behind 64K it
    # needs 18,464, and any 32K chunk behind a prefix needs more.
    assert points == [
        (16, 0),
        (8192, 0),
        (8192, 32768),
        (8192, 65536),
        (16384, 0),
        (16384, 32768),
        (32768, 0),
    ]
    assert report["schedule"] == (13436, 256, 256)


def test_profile_reports_step_tokens_under_context_parallelism():
    """A bucket counts one rank's rows, the scheduler counts tokens: a bucket
    of 4096 rows on each of two ranks is a step of 8192 tokens."""
    runner = _profile_runner([512, 4096, 8192], 8192, None, pcp=2)
    # The largest bucket is a spare: two ranks of 8192 rows exceed the step.
    runner.scheduler_config.max_num_batched_tokens = 8192
    calls = []
    runner._dummy_run = lambda tokens, *args, **kwargs: calls.append(tokens) or 1.0
    report = TPUModelRunner.profile_pipeline_chunks(runner)
    assert sorted(set(calls)) == [512, 4096]
    assert sorted({t for t, _, _ in report["samples"]}) == [1024, 8192]


def test_profile_refuses_a_step_one_request_cannot_run():
    capacity = {"decode": (3912, 1, 1792), "mixed": (13436, 256, 256)}
    runner = _profile_runner([16, 32768, 65536], 65536, capacity)
    with pytest.raises(RuntimeError, match="32896 .* holds 13436"):
        TPUModelRunner.profile_pipeline_chunks(runner)


def test_chunk_limits_report_the_granule_and_capacity_without_timing():
    capacity = {"decode": (3912, 1, 1792), "mixed": (13436, 256, 256)}
    runner = _profile_runner([16, 8192, 16384, 32768], 32768, capacity, pcp=2)
    runner._dummy_run = MagicMock()
    report = TPUModelRunner.pipeline_chunk_limits(runner)
    # A granule of 4096 rows on each of two ranks is 8192 tokens.
    assert report == {"granularity": 8192, "schedule": (13436, 256, 256)}
    runner._dummy_run.assert_not_called()


def test_chunk_limits_refuse_a_step_one_request_cannot_run():
    capacity = {"decode": (3912, 1, 1792), "mixed": (13436, 256, 256)}
    runner = _profile_runner([16, 32768, 65536], 65536, capacity)
    with pytest.raises(RuntimeError, match="32896 .* holds 13436"):
        TPUModelRunner.pipeline_chunk_limits(runner)


def _capacity_runner():
    """A runner shaped like Qwen3.5-397B-A17B-FP8 served with DP8 (TP1) on
    tpu7x at 262K context with the HND KV layout: 32 query heads, 2 KV
    heads, head_dim 256, fp8 KV, 4224-token blocks paged at 128 tokens.
    Most tests stub the kernel's sizing."""
    runner = MagicMock(spec=TPUModelRunner)
    runner._attention_capacity = {}
    runner._draft_attention_capacity = {}
    runner._attention_runs_batched_kernel = None
    runner.parallel_config = SimpleNamespace()
    runner.vllm_config = SimpleNamespace(parallel_config=runner.parallel_config)
    runner.head_size = 256
    runner.num_kv_heads = 2
    # The kernel is called with the bucket's request cap and the block
    # table's width, not with the engine-wide maxima.
    runner.max_num_reqs = 64
    runner.max_model_len = 262144
    runner.max_num_tokens = 4096
    runner.num_reqs_max_model_len = 8
    runner.most_model_len = None
    runner.num_reqs_most_model_len = None
    runner._attention_kernel_block_size = 128
    runner._attention_kv_cache_group_id = 0
    runner.input_batch = SimpleNamespace(
        block_table=[SimpleNamespace(max_num_blocks_per_req=2079)]
    )
    runner.cache_config = CacheConfig(block_size=4224)
    runner.cache_config.kv_cache_layout = "LBHNC"
    runner.model_config = SimpleNamespace(
        dtype=torch.bfloat16, get_num_attention_heads=lambda _config: 32
    )
    runner.kv_cache_dtype = torch.float8_e4m3fn
    runner._attention_kernel_shapes = TPUModelRunner._attention_kernel_shapes.__get__(
        runner
    )
    runner._attention_call_tokens = TPUModelRunner._attention_call_tokens.__get__(
        runner
    )
    runner._draft_attention_calls = TPUModelRunner._draft_attention_calls.__get__(
        runner
    )
    runner._attention_schedule_plans = TPUModelRunner._attention_schedule_plans.__get__(
        runner
    )
    return runner


# The kernel's own sizing for the runner above, as logged on tpu7x:
# (pairs, query tile, KV tile) per mode.
_MEASURED_CAPACITY = {"decode": (2672, 1, 1536), "mixed": (8444, 256, 256)}


def _attention_layers(monkeypatch, batched, capacity=None):
    """Stub the model's attention layers; ``batched`` says per layer whether
    its kernel keeps the batched SMEM schedule. Returns the schedule sizings
    the runner asked the kernel for. ``capacity`` replaces the stub's
    per-mode sizing when given."""
    layers = {}
    for i, runs_batched in enumerate(batched):
        impl = MagicMock(spec=PallasAttentionBackendImpl)
        impl.runs_batched_rpa_schedule.return_value = runs_batched
        impl.decode_query_size = 1
        impl.num_heads, impl.num_kv_heads, impl.head_size = 32, 2, 256
        impl.use_causal_mask = True
        impl.tuned_tiles = False
        layers[f"layer.{i}"] = SimpleNamespace(impl=impl)
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.get_layers_from_vllm_config",
        lambda _config, _layer_type: layers,
    )
    sized = []

    def schedule_capacity(*, mode, **kwargs):
        sized.append(
            (
                mode.name,
                kwargs["num_seqs"],
                kwargs["pages_per_seq"],
                kwargs["page_size"],
            )
        )
        if capacity is not None:
            return capacity[mode.name.lower()]
        return (100 + kwargs["num_seqs"], 256, 256)

    monkeypatch.setattr(rpa_batched, "schedule_capacity", schedule_capacity)
    return sized


def test_schedule_capacity_comes_from_the_batched_kernel(monkeypatch):
    # One layer on the batched kernel is enough to bound the step.
    sized = _attention_layers(monkeypatch, [False, True])
    runner = _capacity_runner()
    capacity = TPUModelRunner._attention_schedule_capacity(runner)
    assert capacity == {"decode": (108, 256, 256), "mixed": (108, 256, 256)}
    # Sized by the max-model-len bucket's 8 sequences and the block table's
    # 2079 kernel pages, not by 64 requests x 262144 / 128.
    assert sized == [("DECODE", 8, 2079, 128), ("MIXED", 8, 2079, 128)]
    assert runner._attention_runs_batched_kernel
    # Cached per bucket shape.
    assert TPUModelRunner._attention_schedule_capacity(runner) is capacity
    assert len(sized) == 2


def test_schedule_capacity_follows_the_most_model_len_bucket(monkeypatch):
    sized = _attention_layers(monkeypatch, [True])
    runner = _capacity_runner()
    runner.most_model_len = 65536
    runner.num_reqs_most_model_len = 32
    capacity = TPUModelRunner._attention_schedule_capacity(
        runner, use_max_model_len=False
    )
    assert capacity == {"decode": (132, 256, 256), "mixed": (132, 256, 256)}
    assert sized == [("DECODE", 32, 512, 128), ("MIXED", 32, 512, 128)]
    # The max bucket keeps its own entry.
    TPUModelRunner._attention_schedule_capacity(runner, use_max_model_len=True)
    assert sized[2:] == [("DECODE", 8, 2079, 128), ("MIXED", 8, 2079, 128)]


@pytest.mark.parametrize("bound", [True, False], ids=["bound", "unbound"])
def test_schedule_capacity_sizes_a_layer_at_its_page_head_width(monkeypatch, bound):
    """A draft layer of head size 128 in a target pool of head size 256 runs
    the kernel on q/k/v padded to 256 (forward), so the runner sizes its
    schedule at 256 once the KV cache is bound. Before that it has no page
    and is sized at its head size. The two sizings differ at this shape."""
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
    from vllm_torchtpu.runner import tpu_runner

    fp8 = torch.float8_e4m3fn
    _batched_layer(monkeypatch, shape=(32, 2, 128))
    layers = tpu_runner.get_layers_from_vllm_config(None, None)
    layer = layers["layer.0"]
    layer.impl._pool_is_seq_along_lane = False
    if bound:
        layer.kv_cache = torch.zeros(
            PallasAttentionBackend.get_kv_cache_shape(4, 128, 2, 256, fp8),
            dtype=fp8,
        )
    else:
        layer.kv_cache = torch.tensor([])
    widths = []
    real = rpa_batched.schedule_capacity

    def schedule_capacity(**kwargs):
        widths.append(kwargs["head_dim"])
        return real(**kwargs)

    monkeypatch.setattr(rpa_batched, "schedule_capacity", schedule_capacity)
    runner = _capacity_runner()
    capacity = TPUModelRunner._attention_schedule_capacity(runner)
    width = 256 if bound else 128
    assert set(widths) == {width}
    assert [shape[:3] for shape in runner._attention_layer_shapes] == [(32, 2, width)]
    other = 128 if bound else 256
    widths.clear()
    _batched_layer(monkeypatch, shape=(32, 2, other))
    elsewhere = TPUModelRunner._attention_schedule_capacity(_capacity_runner())
    assert set(widths) == {other}
    assert elsewhere != capacity


@pytest.mark.parametrize("bound", [True, False], ids=["bound", "unbound"])
def test_a_head_size_64_layer_on_a_wider_page_is_checked(monkeypatch, bound):
    """A head-size-64 draft layer in a target pool of head size 128 runs
    the batched kernel on q/k/v padded to 128 (forward), not the hd64
    kernel, so the runner counts its steps and its drafter's calls at
    width 128. Before its KV cache is bound it has width 64, the hd64
    kernel's, and is not counted."""
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
    from vllm_torchtpu.runner import tpu_runner

    _batched_layer(monkeypatch, shape=(32, 4, 64))
    layer = tpu_runner.get_layers_from_vllm_config(None, None)["layer.0"]
    layer.impl._pool_is_seq_along_lane = False
    if bound:
        layer.kv_cache = torch.zeros(
            PallasAttentionBackend.get_kv_cache_shape(2, 16, 4, 128, torch.bfloat16),
            dtype=torch.bfloat16,
        )
    else:
        layer.kv_cache = torch.tensor([])
    widths = []

    def schedule_capacity(**kwargs):
        widths.append(kwargs["head_dim"])
        return (1, 256, 256)

    monkeypatch.setattr(rpa_batched, "schedule_capacity", schedule_capacity)
    runner = _capacity_runner()
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    runner.drafter = _dflash_drafter(
        "decode", block=16, max_rows=8, draft_layers=("layer.0",)
    )
    capacity = runner._attention_schedule_capacity()
    calls = TPUModelRunner._draft_attention_calls(runner)
    if bound:
        assert capacity == {"decode": (1, 256, 256), "mixed": (1, 256, 256)}
        assert [shape[:3] for shape in runner._attention_layer_shapes] == [(32, 4, 128)]
        assert set(widths) == {128}
        assert [call[0] for call in calls] == ["draft forward"]
    else:
        assert capacity is None
        assert widths == []
        assert calls == []


def test_a_head_size_64_layer_on_a_wider_page_is_sized_without_tuned_tiles(
    monkeypatch,
):
    """A head-size-64 layer on a head size 128 page runs the batched kernel
    at width 128, but its entry gets no tuned tiles (_build_rpa_kernel
    binds none for head size 64), so the runner sizes it without them."""
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
    from vllm_torchtpu.runner import tpu_runner

    _batched_layer(monkeypatch, shape=(32, 4, 64), tuned_tiles=True)
    layer = tpu_runner.get_layers_from_vllm_config(None, None)["layer.0"]
    layer.impl._pool_is_seq_along_lane = False
    layer.kv_cache = torch.zeros(
        PallasAttentionBackend.get_kv_cache_shape(2, 16, 4, 128, torch.bfloat16),
        dtype=torch.bfloat16,
    )
    tuned = []

    def schedule_capacity(**kwargs):
        tuned.append(kwargs["tile_options"].tuned_tiles)
        return (1, 256, 256)

    monkeypatch.setattr(rpa_batched, "schedule_capacity", schedule_capacity)
    runner = _capacity_runner()
    assert TPUModelRunner._attention_schedule_capacity(runner) is not None
    assert [shape[2:] for shape in runner._attention_layer_shapes] == [(128, 1, False)]
    assert set(tuned) == {False}


def test_schedule_capacity_is_unbounded_when_no_layer_runs_the_batched_kernel(
    monkeypatch,
):
    sized = _attention_layers(monkeypatch, [False, False])
    runner = _capacity_runner()
    assert TPUModelRunner._attention_schedule_capacity(runner) is None
    assert sized == []
    assert runner._attention_runs_batched_kernel is False


def test_check_refuses_a_long_context_step_on_the_batched_kernel(monkeypatch):
    # DP8 prefill of one request in 4096-token steps at the measured
    # capacity: the step behind 131,072 tokens needs 8,328 pairs and runs;
    # the next one, behind 135,168 tokens, needs 8,584 and is refused
    # before it could truncate the kernel's schedule.
    _attention_layers(monkeypatch, [True], capacity=_MEASURED_CAPACITY)
    runner = _capacity_runner()
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    step = np.array([4096], dtype=np.int32)
    runner.seq_lens_np = np.array([131072 + 4096], dtype=np.int32)
    TPUModelRunner._check_attention_schedule(runner, 1, step, 0)
    runner.seq_lens_np = np.array([135168 + 4096], dtype=np.int32)
    with pytest.raises(RuntimeError, match="needs 8584 .* holds 8444"):
        TPUModelRunner._check_attention_schedule(runner, 1, step, 0)


def _batched_layer(
    monkeypatch,
    decode_query_size=1,
    sliding_windows=(None,),
    shape=(32, 2, 256),
    causal=None,
    tuned_tiles=False,
):
    """Attention layers on the batched kernel, one per entry of
    ``sliding_windows`` (None for full attention), with ``shape`` = (q heads,
    KV heads, head size), whose verify window is ``decode_query_size``, and
    TPU7x's chip info for the kernel's own schedule_capacity. ``causal``
    gives each layer's use_causal_mask (all causal by default), and every
    layer takes ``tuned_tiles``."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda *args, **kwargs: info)
    if causal is None:
        causal = (True,) * len(sliding_windows)
    layers = {}
    for i, (window, is_causal) in enumerate(zip(sliding_windows, causal, strict=True)):
        impl = object.__new__(PallasBatchedRPAAttentionBackendImpl)
        impl._pcp_streaming, impl.dcp_world_size = False, 1
        impl.kv_replicated_over_dcp = False
        impl.sharded_draft_dcp = None
        impl.num_heads, impl.num_kv_heads, impl.head_size = shape
        impl.decode_query_size = decode_query_size
        impl.sliding_window = window
        impl.use_causal_mask = is_causal
        impl.tuned_tiles = tuned_tiles
        layers[f"layer.{i}"] = SimpleNamespace(impl=impl)
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.get_layers_from_vllm_config",
        lambda _config, _layer_type: layers,
    )


def test_a_batched_layer_refuses_only_a_step_past_its_hbm_schedule(monkeypatch):
    """A layer on the batched RPA kernel reports its schedule, and the
    runner sizes the step from the kernel's own schedule_capacity (on
    TPU7x's chip info), not a stub. With 131,072-token steps a step of this
    bucket can overflow, so the runner counts each one: a mixed step that
    needs exactly the capacity's pairs runs, and the same step with one KV
    block more is refused."""
    _batched_layer(monkeypatch)
    runner = _capacity_runner()
    runner.max_num_tokens = 131072
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    pairs, bq, bkv = runner._attention_schedule_capacity()["mixed"]
    assert runner._attention_schedule_capacity(binding_only=True) is not None
    # A chunk of n q blocks at the end of a full block table, as long as the
    # capacity allows, and one short request with the pairs left over.
    table = 2079 * 128
    chunk = max(
        n * bq
        for n in range(1, runner.max_num_tokens // bq + 1)
        if schedule_pairs([n * bq], [table], bq, bkv) <= pairs
    )
    rest = pairs - schedule_pairs([chunk], [table], bq, bkv)
    q_lens = np.array([chunk, bq], dtype=np.int32)
    seq_lens = np.array([table, rest * bkv], dtype=np.int32)
    assert rest * bkv > 0 and bq <= bkv and chunk + bq <= runner.max_num_tokens
    runner.seq_lens_np = seq_lens
    TPUModelRunner._check_attention_schedule(runner, 2, q_lens, 0)
    runner.seq_lens_np = seq_lens + np.array([0, 1], dtype=np.int32)
    with pytest.raises(RuntimeError, match=f"needs {pairs + 1} .* holds {pairs} "):
        TPUModelRunner._check_attention_schedule(runner, 2, q_lens, 0)


def test_a_sliding_window_layer_does_not_bound_the_step(monkeypatch):
    """A layer under a 4,096-token sliding window runs the batched kernel,
    but the window bounds the KV blocks the kernel schedules for each q
    block, so the runner does not count its steps over the whole block
    table. A step whose count over the table is past the capacity runs when
    every layer has the window, and the kernel's worst case for the bucket
    under the window fits its schedule. With one full-attention layer in the
    model, that layer bounds the step, and the same step is refused."""
    window = 4096
    _batched_layer(monkeypatch, sliding_windows=(window,))
    runner = _capacity_runner()
    runner.max_num_tokens = 131072
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    # One request's step of max_num_tokens at the end of a full block table.
    q_lens = np.array([runner.max_num_tokens], dtype=np.int32)
    runner.seq_lens_np = np.array([2079 * 128], dtype=np.int32)
    assert runner._attention_schedule_capacity() is None
    TPUModelRunner._check_attention_schedule(runner, 1, q_lens, 0)

    _batched_layer(monkeypatch, sliding_windows=(window, None))
    runner._attention_runs_batched_kernel = None
    pairs, bq, bkv = runner._attention_schedule_capacity()["mixed"]
    assert schedule_pairs(q_lens, runner.seq_lens_np, bq, bkv) > pairs
    # The windowed layer's worst case in this bucket: each of its rows and
    # bq-token blocks over the most KV blocks a window spans
    # (worst_case_schedule_chunks).
    q_blocks = runner.num_reqs_max_model_len + runner.max_num_tokens // bq
    assert q_blocks * (-(-(window + bq - 2) // bkv) + 1) <= pairs
    with pytest.raises(RuntimeError, match=f"holds {pairs} "):
        TPUModelRunner._check_attention_schedule(runner, 1, q_lens, 0)


def test_a_non_causal_layer_counts_every_kv_block(monkeypatch):
    """A non-causal batched layer, such as a DFlash draft layer that runs
    on the target step's metadata, pairs every q block of a step with every
    KV block of its sequence (the kernel's get_end_k_idx). One request's
    131,072-token chunk behind a prefix fits the causal count but not that
    one: with a non-causal layer beside a causal one, the runner counts the
    kernel's pairs and refuses the step; with both layers causal, it runs."""
    _batched_layer(monkeypatch, sliding_windows=(None, None), causal=(True, False))
    runner = _capacity_runner()
    runner.max_num_tokens = 131072
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    pairs, bq, bkv = runner._attention_schedule_capacity()["mixed"]
    chunk, table = runner.max_num_tokens, 2079 * 128

    def full(prefix):
        return -(-chunk // bq) * -(-(prefix + chunk) // bkv)

    # The shortest prefix, in whole KV blocks, past which the full count
    # exceeds the capacity.
    prefix = next(p for p in range(0, table - chunk, bkv) if full(p) > pairs)
    q_lens = np.array([chunk], dtype=np.int32)
    runner.seq_lens_np = np.array([prefix + chunk], dtype=np.int32)
    assert schedule_pairs(q_lens, runner.seq_lens_np, bq, bkv) <= pairs
    with pytest.raises(RuntimeError, match=f"needs {full(prefix)} .* holds {pairs} "):
        TPUModelRunner._check_attention_schedule(runner, 1, q_lens, 0)

    _batched_layer(monkeypatch, sliding_windows=(None, None))
    runner._attention_runs_batched_kernel = None
    assert runner._attention_schedule_capacity()["mixed"] == (pairs, bq, bkv)
    TPUModelRunner._check_attention_schedule(runner, 1, q_lens, 0)


@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "num_seqs", "max_tokens", "decode_query_size"),
    [(16, 1, 28, 2048, 4), (32, 2, 32, 8192, 1)],
    ids=["dp4tp2-decode-mtp", "pp8-prefill"],
)
def test_no_step_is_counted_where_none_can_overflow(
    monkeypatch, q_heads, kv_heads, num_seqs, max_tokens, decode_query_size
):
    """The Qwen3.5-397B-A17B DP4xTP2 decode leg (verify windows of 4) and
    PP8 prefill leg, with 262,144-token block tables of 128-token fp8 HND
    pages: the most pairs any step can need fit the kernel's schedule, so
    the runner counts no step at all. The capacity is still reported, and
    its DECODE query tile is the verify window."""
    _batched_layer(monkeypatch, decode_query_size, shape=(q_heads, kv_heads, 256))
    runner = _capacity_runner()
    runner.num_reqs_max_model_len = num_seqs
    runner.max_num_tokens = max_tokens
    runner.input_batch = SimpleNamespace(
        block_table=[SimpleNamespace(max_num_blocks_per_req=2048)]
    )
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )

    def count(*args):
        raise AssertionError("counted a step that cannot overflow")

    monkeypatch.setattr("vllm_torchtpu.core.pp_chunks.schedule_pairs", count)
    capacity = runner._attention_schedule_capacity()
    assert capacity is not None and capacity["decode"][1] == decode_query_size
    assert runner._attention_schedule_capacity(binding_only=True) is None
    # Every row at the end of a full block table, the rows holding all the
    # step's tokens.
    q_lens = np.full(num_seqs, max_tokens // num_seqs, dtype=np.int32)
    runner.seq_lens_np = np.full(num_seqs, 2048 * 128, dtype=np.int32)
    TPUModelRunner._check_attention_schedule(runner, num_seqs, q_lens, 0)


def test_the_decode_capacity_is_sized_for_the_verify_window(monkeypatch):
    """With speculative decoding the DECODE kernel's query tile is the
    verify window (decode_query_size 4 for 3 draft tokens), and the runner
    asks for its capacity with it: at the DP4xTP2 decode shape (16 q / 1 KV
    head of 256, 28 sequences, 262,144-token tables of 128-token fp8 HND
    pages), the runner's check counts a step of 28 four-token rows as one q
    block per row, as the kernel schedules them, not four. Its bucket of
    131,072-token steps can overflow, so the check does count."""
    _batched_layer(monkeypatch, decode_query_size=4, shape=(16, 1, 256))
    runner = _capacity_runner()
    runner.num_reqs_max_model_len = 28
    runner.max_num_tokens = 131072
    runner.input_batch = SimpleNamespace(
        block_table=[SimpleNamespace(max_num_blocks_per_req=2048)]
    )
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    capacity = runner._attention_schedule_capacity()
    _, bq, bkv = capacity["decode"]
    assert capacity["decode"] == rpa_batched.schedule_capacity(
        mode=rpa_batched.configs.RpaCase.DECODE,
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=256,
        num_seqs=28,
        pages_per_seq=2048,
        page_size=128,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        kv_layout=rpa_batched.configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=4,
    )
    assert bq == 4
    assert runner._attention_schedule_capacity(binding_only=True) is not None
    counted = []

    def count(q_lens, kv_lens, q_tile, kv_tile, causal=True):
        need = schedule_pairs(q_lens, kv_lens, q_tile, kv_tile, causal=causal)
        counted.append((q_tile, kv_tile, causal, need))
        return need

    monkeypatch.setattr("vllm_torchtpu.core.pp_chunks.schedule_pairs", count)
    runner.seq_lens_np = np.full(28, 262144, dtype=np.int32)
    TPUModelRunner._check_attention_schedule(
        runner, 28, np.full(28, 4, dtype=np.int32), 28
    )
    assert counted == [(4, bkv, True, 28 * -(-262144 // bkv))]


def test_the_check_takes_the_layers_tuned_tiles_and_their_decode_lanes(monkeypatch):
    """A layer whose kernel runs with the tuned tiles at the shape of the
    tuned decode lanes' TPU7x entry (16 q / 1 KV head of 256, an fp8 cache,
    4-token verify windows) gets 4 decode lanes from calculate_block_sizes,
    and with them another HBM schedule than the defaults' 8 lanes: fewer
    DECODE pairs, with a larger KV tile. The runner sizes its check with the
    layer's own options and verify window, as the kernel entry passes them,
    and refuses a step of 4-token decode rows at the end of full block
    tables that this schedule cannot hold but the defaults' would; one row
    fewer runs."""
    _batched_layer(
        monkeypatch, decode_query_size=4, shape=(16, 1, 256), tuned_tiles=True
    )
    runner = _capacity_runner()
    runner.num_reqs_max_model_len = 1024
    runner.max_num_tokens = 4096
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    capacity = runner._attention_schedule_capacity()
    shape = dict(
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=256,
        num_seqs=1024,
        pages_per_seq=2079,
        page_size=128,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        kv_layout=rpa_batched.configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=4,
    )
    for mode in ("decode", "mixed"):
        tuned = dict(mode=rpa_batched.configs.RpaCase[mode.upper()], **shape)
        assert capacity[mode] == rpa_batched.schedule_capacity(
            tile_options=rpa_batched.configs.TileOptions(tuned_tiles=True),
            total_q_tokens=4096,
            **tuned,
        )
        # The tuned tiles at this shape are the tuned tiles with 4 lanes.
        assert capacity[mode] == rpa_batched.schedule_capacity(
            tile_options=rpa_batched.configs.TileOptions(
                decode_batch_size=4, tuned_tiles=True
            ),
            total_q_tokens=4096,
            **tuned,
        )
    pairs, bq, bkv = capacity["decode"]
    default_pairs, _, default_bkv = rpa_batched.schedule_capacity(
        mode=rpa_batched.configs.RpaCase.DECODE, **shape
    )
    assert pairs < default_pairs
    assert runner._attention_schedule_capacity(binding_only=True) is not None
    # 4-token decode rows at the end of the longest context the block table
    # holds, one query block each: one more than the layer's schedule holds.
    kv = 2079 * 128
    rows = pairs // -(-kv // bkv) + 1
    q_lens = np.full(rows, 4, dtype=np.int32)
    runner.seq_lens_np = np.full(rows, kv, dtype=np.int32)
    assert bq == 4 and rows <= 1024
    assert schedule_pairs(q_lens, runner.seq_lens_np, 4, default_bkv) <= default_pairs
    need = rows * -(-kv // bkv)
    with pytest.raises(RuntimeError, match=f"needs {need} .* holds {pairs} "):
        TPUModelRunner._check_attention_schedule(runner, rows, q_lens, rows)
    TPUModelRunner._check_attention_schedule(runner, rows - 1, q_lens, rows - 1)


def test_layers_with_their_own_tiles_are_each_sized(monkeypatch):
    """Two batched layers of one shape, one with the tuned tiles and a
    4-token verify window, are each sized with their own options, their own
    verify window (with which calculate_block_sizes resolves the tuned
    decode lanes) and the step's token count; the capacity takes the fewest
    pairs and the smallest tiles of the two, and each layer's own plan is
    kept."""
    impls = {}
    for i, (tuned, window) in enumerate([(False, 1), (True, 4)]):
        impl = MagicMock(spec=PallasAttentionBackendImpl)
        impl.runs_batched_rpa_schedule.return_value = True
        impl.decode_query_size = window
        impl.num_heads, impl.num_kv_heads, impl.head_size = 16, 1, 256
        impl.use_causal_mask = True
        impl.tuned_tiles = tuned
        impls[f"layer.{i}"] = SimpleNamespace(impl=impl)
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.get_layers_from_vllm_config",
        lambda _config, _layer_type: impls,
    )
    sized = []

    def schedule_capacity(
        *,
        mode,
        tile_options=rpa_batched.configs.DEFAULT_TILE_OPTIONS,
        total_q_tokens=0,
        decode_query_size=1,
        **kwargs,
    ):
        assert tile_options.decode_batch_size == 8
        tuned = tile_options.tuned_tiles
        sized.append((mode.name, tuned, decode_query_size, total_q_tokens))
        return (1000, 256, 512) if tuned else (2000, 512, 256)

    monkeypatch.setattr(rpa_batched, "schedule_capacity", schedule_capacity)
    runner = _capacity_runner()
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    capacity = runner._attention_schedule_capacity()
    assert sorted(sized) == [
        ("DECODE", False, 1, 4096),
        ("DECODE", True, 4, 4096),
        ("MIXED", False, 1, 4096),
        ("MIXED", True, 4, 4096),
    ]
    assert capacity == {"decode": (1000, 256, 256), "mixed": (1000, 256, 256)}
    plans = [(1000, 256, 512), (2000, 512, 256)]
    assert runner._attention_schedule_plans() == {"decode": plans, "mixed": plans}


def test_a_step_is_counted_against_each_layers_own_plan(monkeypatch):
    """A layer with the tuned tiles plans MIXED tiles of 512 x 768 and a
    layer of the same shape without them 768 x 768. The smallest tiles of
    the two (512 x 768) count 3 pairs for a row of 1,000 tokens behind 1,
    where the 768 x 768 layer schedules 4 (2 KV blocks for each of its 2
    query blocks). Each layer's schedule holds 7 pairs: two such rows fit
    the smallest tiles' count (6) but not the untuned layer's (8), so the
    runner counts the step against each layer's own plan and refuses it;
    one row runs."""
    impls = {}
    for i, tuned in enumerate([True, False]):
        impl = MagicMock(spec=PallasAttentionBackendImpl)
        impl.runs_batched_rpa_schedule.return_value = True
        impl.decode_query_size = 1
        impl.num_heads, impl.num_kv_heads, impl.head_size = 6, 1, 256
        impl.use_causal_mask = True
        impl.tuned_tiles = tuned
        impls[f"layer.{i}"] = SimpleNamespace(impl=impl)
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.get_layers_from_vllm_config",
        lambda _config, _layer_type: impls,
    )

    def schedule_capacity(
        *, mode, tile_options=rpa_batched.configs.DEFAULT_TILE_OPTIONS, **kwargs
    ):
        if mode.name == "DECODE":
            return (100, 1, 768)
        return (7, 512 if tile_options.tuned_tiles else 768, 768)

    monkeypatch.setattr(rpa_batched, "schedule_capacity", schedule_capacity)
    runner = _capacity_runner()
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    assert runner._attention_schedule_capacity()["mixed"] == (7, 512, 768)
    assert runner._attention_schedule_plans()["mixed"] == [
        (7, 512, 768),
        (7, 768, 768),
    ]
    q_lens = np.array([1000, 1000], dtype=np.int32)
    runner.seq_lens_np = np.array([1001, 1001], dtype=np.int32)
    assert schedule_pairs(q_lens, runner.seq_lens_np, 512, 768) == 6
    with pytest.raises(
        RuntimeError, match=r"mixed attention needs 8 .* holds 7 \(tiles 768x768\)"
    ):
        TPUModelRunner._check_attention_schedule(runner, 2, q_lens, 0)
    TPUModelRunner._check_attention_schedule(runner, 1, q_lens[:1], 0)


def _two_mixed_plans(monkeypatch, pairs, kv_tile):
    """Two batched layers of one shape whose MIXED plans hold ``pairs``
    pairs each, with query tiles of 512 (the tuned one) and 768 and KV tiles
    of ``kv_tile``, on the DP8 runner. Returns the runner."""
    impls = {}
    for i, tuned in enumerate([True, False]):
        impl = MagicMock(spec=PallasAttentionBackendImpl)
        impl.runs_batched_rpa_schedule.return_value = True
        impl.decode_query_size = 1
        impl.num_heads, impl.num_kv_heads, impl.head_size = 6, 1, 256
        impl.use_causal_mask = True
        impl.tuned_tiles = tuned
        impls[f"layer.{i}"] = SimpleNamespace(impl=impl)
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.get_layers_from_vllm_config",
        lambda _config, _layer_type: impls,
    )

    def schedule_capacity(
        *, mode, tile_options=rpa_batched.configs.DEFAULT_TILE_OPTIONS, **kwargs
    ):
        if mode.name == "DECODE":
            return (100, 1, kv_tile)
        return (pairs, 512 if tile_options.tuned_tiles else 768, kv_tile)

    monkeypatch.setattr(rpa_batched, "schedule_capacity", schedule_capacity)
    runner = _capacity_runner()
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    runner.parallel_config = SimpleNamespace(prefill_context_parallel_size=1)
    return runner


def test_the_chunk_scheduler_gets_a_schedule_that_bounds_every_plan(monkeypatch):
    """Two layers plan MIXED tiles of 512 x 768 and 768 x 768, each holding
    7 pairs. The pipeline chunk scheduler gets (7, 256, 768): its query tile
    divides both, so its count bounds both plans'. For a request 1,792
    tokens in, chunks cut in granules of 512 and a step of 1,536 tokens, the
    scheduler (lone-prompt and equal-cost) admits a chunk of 512, whose step
    the runner's per-step check passes. The smallest tiles of the plans
    (7, 512, 768), which the scheduler got before, admit 1,024 tokens: 7
    pairs at 512 x 768, but the 768 x 768 layer schedules 8, and the check
    refuses that step."""
    runner = _two_mixed_plans(monkeypatch, 7, 768)
    runner.max_num_tokens = 1536
    runner._pp_chunk_granularity = 512
    assert runner._attention_schedule_plans()["mixed"] == [
        (7, 512, 768),
        (7, 768, 768),
    ]
    limits = TPUModelRunner.pipeline_chunk_limits(runner)
    assert limits == {"granularity": 512, "schedule": (7, 256, 768)}
    smallest = runner._attention_schedule_capacity()["mixed"]
    assert smallest == (7, 512, 768)

    def scheduled_chunk(schedule):
        lone = TpuPipelineChunkScheduler._chunk_cap(
            SimpleNamespace(
                _cost=None,
                _step_limit=None,
                _step_tokens=0,
                _schedule=schedule,
                _step_schedule=0,
            ),
            1792,
            1536,
            512,
        )
        model = StepCostModel(
            buckets=[512, 1024, 1536],
            linear_ms={512: 1.0, 1024: 1.0, 1536: 1.0},
            attn_ms_per_token_pair=0.0,
            target_ms=10.0,
            granularity=512,
            schedule=schedule,
        )
        assert model.chunk(1792, 4096, 0, 0.0, 0.0) == lone
        return lone

    def check(chunk):
        runner.seq_lens_np = np.array([1792 + chunk], dtype=np.int32)
        TPUModelRunner._check_attention_schedule(
            runner, 1, np.array([chunk], dtype=np.int32), 0
        )

    assert scheduled_chunk(limits["schedule"]) == 512
    check(512)
    assert scheduled_chunk(smallest) == 1024
    with pytest.raises(
        RuntimeError, match=r"mixed attention needs 8 .* holds 7 \(tiles 768x768\)"
    ):
        check(1024)


def test_the_chunk_limits_refuse_a_full_step_that_overruns_any_plan(monkeypatch):
    """A full step of 1,024 tokens from one request counts 3 pairs at the
    smallest tiles of two layers' MIXED plans (512 x 512), which their
    schedules of 3 pairs hold, but the 768 x 512 layer schedules 4: the
    limits refuse the step, naming that layer's tiles."""
    runner = _two_mixed_plans(monkeypatch, 3, 512)
    runner.max_num_tokens = 1024
    runner._pp_chunk_granularity = 128
    assert runner._attention_schedule_capacity()["mixed"] == (3, 512, 512)
    with pytest.raises(
        RuntimeError,
        match=r"1024 tokens from one request needs 4 .* holds 3 \(tiles 768x512\)",
    ):
        TPUModelRunner.pipeline_chunk_limits(runner)


def test_the_mixed_tile_is_planned_for_a_draft_forwards_tokens(monkeypatch):
    """The tuned tiles clamp the MIXED query tile to schedule_capacity's
    total_q_tokens, which must bound the tokens of every call it plans
    for. A DFlash draft forward pads past max_num_tokens: here blocks of 16
    for up to 1,024 requests, 16,384 tokens against 4,096. The runner plans
    every layer with the draft's largest bucket, and with max_num_tokens
    where every draft bucket is smaller (up to 64 requests, 1,024 tokens)
    and without a drafter."""
    impl = MagicMock(spec=PallasAttentionBackendImpl)
    impl.runs_batched_rpa_schedule.return_value = True
    impl.decode_query_size = 16
    impl.num_heads, impl.num_kv_heads, impl.head_size = 16, 1, 256
    impl.use_causal_mask = False
    impl.tuned_tiles = True
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.get_layers_from_vllm_config",
        lambda _config, _layer_type: {"layer.0": SimpleNamespace(impl=impl)},
    )
    sized = []

    def schedule_capacity(*, mode, total_q_tokens=0, **kwargs):
        sized.append((mode.name, total_q_tokens))
        return (1000, 256, 512)

    monkeypatch.setattr(rpa_batched, "schedule_capacity", schedule_capacity)
    runner = _capacity_runner()
    runner.drafter = _dflash_drafter("decode", block=16, max_rows=1024)
    TPUModelRunner._attention_schedule_capacity(runner)
    assert sorted(sized) == [("DECODE", 16384), ("MIXED", 16384)]
    sized.clear()
    runner._attention_capacity = {}
    runner.drafter = _dflash_drafter("decode", block=16, max_rows=64)
    assert max(runner.drafter.draft_forward_buckets()) == 1024
    TPUModelRunner._attention_schedule_capacity(runner)
    assert sorted(sized) == [("DECODE", 4096), ("MIXED", 4096)]
    sized.clear()
    runner._attention_capacity = {}
    runner.drafter = None
    TPUModelRunner._attention_schedule_capacity(runner)
    assert sorted(sized) == [("DECODE", 4096), ("MIXED", 4096)]


def _shaped_layers(monkeypatch, layers):
    """Stub the model's attention layers: ``layers`` = [(runs_batched, (q heads,
    KV heads, head size))]. Returns the shapes the runner asked the kernel
    to size, per mode; the stub's capacity is (pairs, bq, bkv) =
    (head size + 10 * KV heads, 512 // KV heads, head size)."""
    impls = {}
    for i, (runs_batched, shape) in enumerate(layers):
        impl = MagicMock(spec=PallasAttentionBackendImpl)
        impl.runs_batched_rpa_schedule.return_value = runs_batched
        impl.decode_query_size = 1
        impl.num_heads, impl.num_kv_heads, impl.head_size = shape
        impl.use_causal_mask = True
        impl.tuned_tiles = False
        impls[f"layer.{i}"] = SimpleNamespace(impl=impl)
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.get_layers_from_vllm_config",
        lambda _config, _layer_type: impls,
    )
    sized = []

    def schedule_capacity(*, mode, num_q_heads, num_kv_heads, head_dim, **kwargs):
        sized.append((mode.name, num_q_heads, num_kv_heads, head_dim))
        return (head_dim + 10 * num_kv_heads, 512 // num_kv_heads, head_dim)

    monkeypatch.setattr(rpa_batched, "schedule_capacity", schedule_capacity)
    return sized


def test_the_capacity_is_sized_from_the_batched_layers_shape(monkeypatch):
    """A model whose layers differ in shape, like Gemma 4 with its
    full-attention layers' `global_head_dim`, has the largest head size and
    KV heads over all its layers as its model-wide values. Here those are 4
    KV heads of 512, from a sliding-window layer that reports no schedule;
    the full-attention layer that does has 16 q heads (the model config
    says 32) and 2 KV heads of 256, and the capacity is sized from it."""
    sized = _shaped_layers(monkeypatch, [(False, (32, 4, 512)), (True, (16, 2, 256))])
    runner = _capacity_runner()
    runner.head_size, runner.num_kv_heads = 512, 4
    capacity = TPUModelRunner._attention_schedule_capacity(runner)
    assert sized == [("DECODE", 16, 2, 256), ("MIXED", 16, 2, 256)]
    assert capacity == {"decode": (276, 256, 256), "mixed": (276, 256, 256)}


def test_layers_of_two_shapes_take_the_fewest_pairs_and_smallest_tiles(
    monkeypatch,
):
    """Two batched layers of different shapes are each sized; the capacity
    takes the fewest pairs and the smallest query and KV tiles, each on its
    own, so its count is at least what either layer schedules and its pairs
    at most what either holds."""
    sized = _shaped_layers(monkeypatch, [(True, (32, 4, 512)), (True, (32, 1, 128))])
    runner = _capacity_runner()
    capacity = TPUModelRunner._attention_schedule_capacity(runner)
    assert sorted(sized) == [
        ("DECODE", 32, 1, 128),
        ("DECODE", 32, 4, 512),
        ("MIXED", 32, 1, 128),
        ("MIXED", 32, 4, 512),
    ]
    # (138, 512, 128) and (552, 128, 512): no one layer's capacity is it.
    assert capacity == {"decode": (138, 128, 128), "mixed": (138, 128, 128)}


def test_check_passes_a_long_context_step_without_the_batched_kernel(monkeypatch):
    _attention_layers(monkeypatch, [False])
    runner = _capacity_runner()
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    # A 64K-token request behind a 192K prefix: far past the batched
    # kernel's SMEM schedule.
    runner.seq_lens_np = np.array([262144], dtype=np.int32)
    TPUModelRunner._check_attention_schedule(
        runner, 1, np.array([65536], dtype=np.int32), 0
    )


def _dflash_drafter(stage, block=4, draft_layers=("layer.1",), max_rows=1024):
    """A DFlash proposer whose draft layers are ``draft_layers``, whose
    draft forward runs rows of ``block`` queries in ``stage`` ("decode", or
    None for MIXED), at draft token buckets of 1 to ``max_rows`` rows."""
    drafter = MagicMock(spec=DFlashProposer)
    drafter._draft_attn_layer_names = set(draft_layers)
    drafter.block_size = block
    drafter._draft_fixed_length_stage.return_value = stage
    drafter.draft_forward_buckets.return_value = [
        block << i for i in range(max_rows.bit_length())
    ]
    return drafter


def _eagle_drafter(k, draft_layers=("layer.1",), advance=True):
    """An Eagle or MTP proposer of ``k`` draft tokens whose draft layers
    are ``draft_layers``."""
    drafter = MagicMock(spec=Eagle3Proposer)
    drafter._draft_attn_layer_names = set(draft_layers)
    drafter.speculative_config = SimpleNamespace(num_speculative_tokens=k)
    drafter.advance_draft_positions = advance
    return drafter


@pytest.mark.parametrize(
    ("kind", "stage", "case"),
    [
        ("dflash", "decode", "prefill-row"),
        ("dflash", "decode", "kv-tile"),
        ("dflash", None, "verify-rows"),
        ("eagle", None, "prefill-row"),
        ("eagle", None, "kv-tile"),
    ],
    ids=[
        "dflash-decode-stage-prefill-row",
        "dflash-decode-stage-past-a-kv-tile",
        "dflash-mixed-stage",
        "eagle-later-steps-prefill-row",
        "eagle-later-steps-past-a-kv-tile",
    ],
)
def test_the_drafters_own_calls_are_counted_in_their_own_mode(
    monkeypatch, kind, stage, case
):
    """A DFlash draft forward and the draft steps after an Eagle draft's
    first do not run on the target step's metadata: each puts every request
    of the chunk in one kernel mode, as a row that ends past the request's
    tokens (a DFlash block of queries, a block past them; one Eagle token,
    up to K - 1 past them). At the DP8 runner's shape with 1,024 sequences
    (3 DFlash draft tokens in blocks of 4 with a non-causal draft layer,
    or 4 Eagle draft tokens with a causal one), each step below passes the
    target step's own count, and the drafter's call needs more pairs than
    the kernel's schedule holds:
    - verify rows and one one-token prefill row at the end of
      max_model_len: the target counts the prefill row in MIXED, the
      drafter's call counts it in its own mode (DECODE);
    - verify rows only, at a KV tile boundary: the drafter's rows reach
      one KV tile further;
    - for a DFlash draft whose kernels have no DECODE stage for a block,
      verify rows only: the MIXED tiles count each row far higher.
    The runner refuses each step and runs it with one row fewer; without
    the drafter it runs each step."""
    if kind == "dflash":
        verify, q, extra, causal = 4, 4, 4, (True, False)
        drafter = _dflash_drafter(stage)
        what = "draft forward"
    else:
        verify, q, extra, causal = 5, 1, 3, (True, True)
        drafter = _eagle_drafter(4)
        what = "later draft steps"
    _batched_layer(
        monkeypatch,
        decode_query_size=verify,
        sliding_windows=(None, None),
        causal=causal,
    )
    runner = _capacity_runner()
    runner.num_reqs_max_model_len = 1024
    runner.max_num_tokens = 8192
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    runner._draft_attention_calls = TPUModelRunner._draft_attention_calls.__get__(
        runner
    )
    runner.drafter = drafter
    target = runner._attention_schedule_capacity()
    calls = runner._draft_attention_calls()
    assert len(calls) == 1
    call_what, mode, call_q, call_extra, capped, call_causal, tiles = calls[0]
    pairs, bq, bkv = tiles
    want_mode = "decode" if kind == "eagle" or stage else "mixed"
    assert (call_what, mode, call_q, call_extra) == (what, want_mode, q, extra)
    # Only the DFlash drafter clamps its rows' KV at max_model_len.
    assert capped == (kind == "dflash")
    assert call_causal == causal[1]
    if kind == "dflash":
        # Every draft bucket's sequence count was sized.
        for rows in (1, 2, 512, 1024):
            assert (rows, 2079) in runner._attention_capacity
    longest = runner.max_model_len - extra
    seq = longest if case != "kv-tile" else longest // bkv * bkv
    per_row = -(-q // bq) * -(-(seq + extra) // bkv)
    rows = pairs // per_row + 1
    num_decode = rows - 1 if case == "prefill-row" else rows
    q_lens = np.array([verify] * num_decode + [1] * (rows - num_decode), dtype=np.int32)
    seq_lens = np.full(rows, seq, dtype=np.int32)
    assert q_lens.sum() <= runner.max_num_tokens
    assert rows <= runner.num_reqs_max_model_len
    for m, lo, hi in (("decode", 0, num_decode), ("mixed", num_decode, rows)):
        t_pairs, t_bq, t_bkv = target[m]
        need = schedule_pairs(
            q_lens[lo:hi], seq_lens[lo:hi], t_bq, t_bkv, causal=all(causal)
        )
        assert need <= t_pairs, (m, need, t_pairs)
    runner.seq_lens_np = seq_lens
    with pytest.raises(
        RuntimeError,
        match=f"{mode} attention in its {what} needs {rows * per_row} .* "
        f"holds {pairs} ",
    ):
        TPUModelRunner._check_attention_schedule(runner, rows, q_lens, num_decode)
    # One verify row fewer runs.
    runner.seq_lens_np = seq_lens[1:]
    TPUModelRunner._check_attention_schedule(
        runner, rows - 1, q_lens[1:], num_decode - 1
    )
    runner.seq_lens_np = seq_lens
    runner.drafter = None
    TPUModelRunner._check_attention_schedule(runner, rows, q_lens, num_decode)


def test_the_drafters_calls_are_sized_at_their_own_sequence_counts(monkeypatch):
    """A DFlash draft forward pads to as many sequences as its token bucket
    holds blocks, so its capacity is sized at each of those counts (here 1,
    2, 4 and 8 rows of 16 queries) and takes the fewest pairs and smallest
    tiles. The later steps of an Eagle draft run at the bucket's own count
    (8), and a one-token Eagle draft has none; a two-token one has one, a
    token past the request. Nothing is counted for a drafter whose layers
    do not run the batched kernel, nor where no call can need more pairs
    than its schedule holds."""
    sized = _attention_layers(monkeypatch, [True, True, False])
    runner = _capacity_runner()
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    runner.drafter = _dflash_drafter("decode", block=16, max_rows=8)
    calls = TPUModelRunner._draft_attention_calls(runner)
    assert calls == [("draft forward", "decode", 16, 16, True, True, (101, 256, 256))]
    assert {(m, n) for m, n, _, _ in sized} == {
        (m, n) for m in ("DECODE", "MIXED") for n in (1, 2, 4, 8)
    }
    # Cached per bucket shape.
    assert TPUModelRunner._draft_attention_calls(runner) is calls

    runner._draft_attention_capacity = {}
    runner.drafter = _eagle_drafter(4)
    assert TPUModelRunner._draft_attention_calls(runner) == [
        ("later draft steps", "decode", 1, 3, False, True, (108, 256, 256))
    ]
    runner._draft_attention_capacity = {}
    runner.drafter = _eagle_drafter(4, advance=False)
    assert TPUModelRunner._draft_attention_calls(runner)[0][3] == 0
    runner._draft_attention_capacity = {}
    runner.drafter = _eagle_drafter(2)
    assert TPUModelRunner._draft_attention_calls(runner) == [
        ("later draft steps", "decode", 1, 1, False, True, (108, 256, 256))
    ]
    runner._draft_attention_capacity = {}
    runner.drafter = _eagle_drafter(1)
    assert TPUModelRunner._draft_attention_calls(runner) == []

    runner._draft_attention_capacity = {}
    runner.drafter = _dflash_drafter("decode", draft_layers=("layer.2",))
    assert TPUModelRunner._draft_attention_calls(runner) == []

    # 8 rows of the whole 2,079-page table need 8 x 1,040 pairs.
    _attention_layers(
        monkeypatch,
        [True, True],
        capacity={"decode": (8320, 256, 256), "mixed": (8320, 256, 256)},
    )
    runner._attention_capacity = {}
    runner._draft_attention_capacity = {}
    runner.drafter = _dflash_drafter("decode", block=16, max_rows=8)
    assert TPUModelRunner._draft_attention_calls(runner) == []


def _per_seqs_capacity(monkeypatch, pairs):
    """Stub the kernel's sizing: (``pairs(num_seqs)``, 8, 256) for DECODE and
    (``pairs(num_seqs)``, 256, 256) for MIXED, so a call's tiles are fixed and
    its schedule depends only on its sequence count."""

    def schedule_capacity(*, mode, num_seqs, **kwargs):
        bq = 8 if mode.name == "DECODE" else 256
        return (pairs(num_seqs), bq, 256)

    monkeypatch.setattr(rpa_batched, "schedule_capacity", schedule_capacity)


@pytest.mark.parametrize(
    ("kind", "pages", "rows"),
    [("eagle", 2079, 7), ("dflash", 2079, 7), ("eagle", 2048, 8)],
    ids=["eagle", "dflash", "eagle-table-of-max-model-len"],
)
def test_the_later_eagle_steps_are_counted_past_max_model_len(
    monkeypatch, kind, pages, rows
):
    """A step can end a request one token short of max_model_len (262,144
    here, 1,024 KV tiles of 256). The later steps of a 4-token Eagle draft
    then reach two tokens past it, into a 1,025th KV tile, since the Eagle
    loop does not clamp its seq_lens: with a schedule of 1,024 pairs a row,
    the runner refuses the step, and runs it with one row fewer. A DFlash
    draft forward clamps its seq_lens at max_model_len, so its rows stay in
    1,024 tiles and the same step runs; its 7 rows are not a draft bucket's
    row count (the bucket of 32 tokens holds 8 rows of 4), and the padding
    row follows them in the kernel's schedule, so it is not counted. With a
    block table of exactly max_model_len, 8 rows over the whole table fill
    the schedule, so the Eagle call is counted only because its rows can
    reach past the table. Every step passes the target step's own count."""
    _attention_layers(monkeypatch, [True, True])
    _per_seqs_capacity(monkeypatch, lambda num_seqs: rows * 1024)
    runner = _capacity_runner()
    runner.input_batch.block_table[0].max_num_blocks_per_req = pages
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    if kind == "eagle":
        runner.drafter, verify = _eagle_drafter(4), 5
    else:
        runner.drafter, verify = _dflash_drafter("decode", block=4, max_rows=8), 4
    assert runner.max_model_len == 1024 * 256
    assert runner._draft_attention_calls()
    q_lens = np.full(rows, verify, dtype=np.int32)
    runner.seq_lens_np = np.full(rows, runner.max_model_len - 1, dtype=np.int32)
    # The target step counts 1,024 KV tiles per row.
    target = runner._attention_schedule_capacity(binding_only=True)
    assert target["decode"] == (rows * 1024, 8, 256)
    assert schedule_pairs(q_lens, runner.seq_lens_np, 8, 256) == rows * 1024
    if kind == "dflash":
        TPUModelRunner._check_attention_schedule(runner, rows, q_lens, rows)
        return
    with pytest.raises(
        RuntimeError,
        match=f"decode attention in its later draft steps needs {rows * 1025} .* "
        f"holds {rows * 1024} .* fewer long-context requests per step: a "
        "smaller --max-num-seqs or a shorter --max-model-len",
    ):
        TPUModelRunner._check_attention_schedule(runner, rows, q_lens, rows)
    runner.seq_lens_np = runner.seq_lens_np[1:]
    TPUModelRunner._check_attention_schedule(runner, rows - 1, q_lens[1:], rows - 1)


def test_a_drafter_call_is_counted_where_no_target_step_can_overflow(monkeypatch):
    """The target bucket's 8 sequences leave its schedule room for any step
    (30,000 pairs against the 24,960 the most a step can need), so the
    target count is skipped. A DFlash draft forward also runs at buckets of
    more sequences (up to 32 rows of 4 queries), whose schedule holds fewer
    pairs (7,168 here), and its count still runs: 8 rows a token short of
    max_model_len need 8,192 pairs and are refused, with advice that fits a
    drafter call; 7 rows run."""
    _attention_layers(monkeypatch, [True, True])
    _per_seqs_capacity(monkeypatch, lambda num_seqs: 30000 if num_seqs <= 8 else 7168)
    runner = _capacity_runner()
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    runner.drafter = _dflash_drafter("decode", block=4, max_rows=32)
    assert runner._attention_schedule_capacity(binding_only=True) is None
    assert runner._draft_attention_calls() == [
        ("draft forward", "decode", 4, 4, True, True, (7168, 8, 256))
    ]
    rows = runner.num_reqs_max_model_len
    q_lens = np.full(rows, 4, dtype=np.int32)
    runner.seq_lens_np = np.full(rows, runner.max_model_len - 1, dtype=np.int32)
    with pytest.raises(
        RuntimeError,
        match=r"decode attention in its draft forward needs 8192 .* holds 7168 "
        r".* a smaller --max-num-seqs \(which also drops the draft forward's "
        r"largest buckets\) or a shorter --max-model-len",
    ):
        TPUModelRunner._check_attention_schedule(runner, rows, q_lens, rows)
    runner.seq_lens_np = runner.seq_lens_np[1:]
    TPUModelRunner._check_attention_schedule(runner, rows - 1, q_lens[1:], rows - 1)


def test_a_draft_forward_in_the_most_model_len_bucket_reaches_past_its_table(
    monkeypatch,
):
    """In the most-model-len bucket (65,536 of a 262,144-token max_model_len,
    a 512-page table) a DFlash draft forward's rows still end a block past
    the request's tokens: the drafter clamps them at max_model_len, not at
    the bucket's table. With 64 rows of 4 queries and a schedule of 16,384
    pairs, the rows of 64 requests at the end of the table reach a 257th KV
    tile of 256 and need 16,448 pairs, so the draft forward is counted, and
    the step is refused although the target step fits; 63 rows run."""
    _attention_layers(monkeypatch, [True, True])
    _per_seqs_capacity(monkeypatch, lambda num_seqs: 16384)
    runner = _capacity_runner()
    runner.most_model_len = 65536
    runner.num_reqs_most_model_len = 64
    runner.kv_cache_config = None
    runner._attention_schedule_capacity = (
        TPUModelRunner._attention_schedule_capacity.__get__(runner)
    )
    runner.drafter = _dflash_drafter("decode", block=4, max_rows=64)
    assert runner._attention_kernel_shapes(False) == (64, 512, 128)
    assert runner._draft_attention_calls(False) == [
        ("draft forward", "decode", 4, 4, True, True, (16384, 8, 256))
    ]
    rows = 64
    q_lens = np.full(rows, 4, dtype=np.int32)
    runner.seq_lens_np = np.full(rows, runner.most_model_len, dtype=np.int32)
    assert schedule_pairs(q_lens, runner.seq_lens_np, 8, 256) == 16384
    with pytest.raises(
        RuntimeError,
        match=r"decode attention in its draft forward needs 16448 .* holds 16384 ",
    ):
        TPUModelRunner._check_attention_schedule(
            runner, rows, q_lens, rows, use_max_model_len=False
        )
    runner.seq_lens_np = runner.seq_lens_np[1:]
    TPUModelRunner._check_attention_schedule(
        runner, rows - 1, q_lens[1:], rows - 1, use_max_model_len=False
    )
