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
import copy
import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
import torch
from vllm.config import (
    CacheConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer import kv_transfer_state
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from vllm_torchtpu.distributed.kv_transfer.tpu_connector_stats import (
    TpuKVConnectorStats,
)
from vllm_torchtpu.kernels.mla import dispatch as mla_dispatch
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
from vllm_torchtpu.layers.adapter.sample.fused_greedy_head import RowTokenIds
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionMetadataBuilderContext,
    _noop_release,
    stage_h2d_upload,
    zeros_h2d_source,
)
from vllm_torchtpu.platforms.tpu_platform import FUSED_TARGET_HEAD_KEY, TpuPlatform
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner import utils as runner_utils_module
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID


def test_idle_dp_rank_encodes_before_decoder_pairing():
    order = []
    runner = SimpleNamespace(
        _execute_dp_mm_encoder=lambda: order.append("encoder"),
        _run_dp_dummy_chunk=lambda bucket: order.append(("decoder", bucket)),
        speculative_config=SimpleNamespace(use_eagle=lambda: True),
        _async_drafter=SimpleNamespace(
            run_dp_dummy_draft=lambda chunks: order.append(("draft", chunks))
        ),
    )
    TPUModelRunner._run_dp_idle_pairing(runner, 8, 2)
    assert runner._dp_target_bucket == 8
    assert order == ["encoder", ("decoder", 8), ("decoder", 8), ("draft", 2)]


@pytest.mark.parametrize("propose_tokens", [False, True])
def test_idle_dflash_rank_pairs_context_before_optional_proposals(propose_tokens):
    order = []
    drafter = tpu_runner.DFlashProposer.__new__(tpu_runner.DFlashProposer)
    drafter.draft_model = SimpleNamespace()
    drafter._dp_lockstep_sharded = lambda: True
    drafter._dp_dummy_kv_update = lambda: order.append("context")
    drafter._dp_dummy_forward = lambda: order.append("proposal")
    runner = SimpleNamespace(
        _execute_dp_mm_encoder=lambda: None,
        _run_dp_dummy_chunk=lambda bucket: order.append("target"),
        speculative_config=SimpleNamespace(use_eagle=lambda: True),
        _async_drafter=drafter,
        _draft_proposals_needed=propose_tokens,
    )
    TPUModelRunner._run_dp_idle_pairing(runner, 2048, 2)
    assert order == ["target", "target", "context", "context"] + (
        ["proposal", "proposal"] if propose_tokens else []
    )


@pytest.mark.parametrize(
    "computed,scheduled,prompts,needed",
    [
        ([0], [2048], [4096], False),
        ([2048], [2048], [4096], True),
        ([4096], [6], [4096], True),
        ([0, 4096], [2048, 6], [4096, 4096], True),
        ([0, 1024], [2048, 2048], [4096, 4096], False),
    ],
)
def test_dflash_proposes_only_at_prompt_boundary_or_decode(
    computed, scheduled, prompts, needed
):
    ids = [str(i) for i in range(len(computed))]
    runner = SimpleNamespace(
        drafter=tpu_runner.DFlashProposer.__new__(tpu_runner.DFlashProposer),
        input_batch=SimpleNamespace(
            req_id_to_index={key: i for i, key in enumerate(ids)},
            num_computed_tokens_cpu=np.array(computed),
            num_prompt_tokens=np.array(prompts),
        ),
    )
    output = SimpleNamespace(
        num_scheduled_tokens=dict(zip(ids, scheduled, strict=True))
    )
    assert TPUModelRunner._needs_draft_proposals(runner, output) is needed


@pytest.mark.parametrize("peer_needs_draft", [False, True])
def test_dp_draft_decision_includes_ready_peers_and_idle_ranks(peer_needs_draft):
    runner = SimpleNamespace(
        _dp_lockstep_enabled=lambda: True,
        num_tokens_paddings=[128, 2048],
        _expert_relayout=None,
        _dp_step_index=0,
        _dp_step_reduce=False,  # a multi-host group: the gloo all-reduce
    )
    runner._dp_step_max = lambda t, g: TPUModelRunner._dp_step_max(runner, t, g)

    def reduce(tensor, **kwargs):
        assert tensor.tolist() == [0] * 10 + [-1, 0, 0]
        tensor.copy_(
            torch.tensor(
                [2048, 2, 1, 0, int(peer_needs_draft), 0, 0, 0, 0, 0, -1, 0, 0]
            )
        )

    with (
        patch("vllm.distributed.parallel_state.get_dp_group") as group,
        patch.object(torch.distributed, "all_reduce", side_effect=reduce) as collective,
    ):
        group.return_value.cpu_group = "cpu-group"
        result = TPUModelRunner._dp_coordinated_step(
            runner, 0, 0, needs_draft_proposals=False
        )
    assert result == (2048, 2)
    assert runner._draft_proposals_needed is peer_needs_draft
    collective.assert_called_once()


def test_dp_step_carries_the_relayout_fields_and_calls_the_controller():
    seen = []

    class Controller:
        padded_rows_counted = True

        def fields(self):
            return (0x5A5A, -0x5A5A, -3)

        def on_step(self, step, reduced, phase):
            seen.append((step, reduced, phase))

    runner = SimpleNamespace(
        _dp_lockstep_enabled=lambda: True,
        num_tokens_paddings=[128, 2048],
        _expert_relayout=Controller(),
        _dp_step_index=41,
        max_num_reqs=1,
        _dp_step_reduce=False,
    )
    runner._dp_step_max = lambda t, g: TPUModelRunner._dp_step_max(runner, t, g)

    def reduce(tensor, **kwargs):
        assert tensor.tolist()[5:] == [0x5A5A, -0x5A5A, -3, 0, 0, -1, 0, 0]
        tensor.copy_(
            torch.tensor([128, 1, 1, 0, 1, 0x5A5A, -0x5A5A, -2, -128, -1, -1, 0, 0])
        )

    with (
        patch("vllm.distributed.parallel_state.get_dp_group") as group,
        patch.object(torch.distributed, "all_reduce", side_effect=reduce),
    ):
        group.return_value.cpu_group = "cpu-group"
        TPUModelRunner._dp_coordinated_step(runner, 0, 0)
    assert runner._dp_step_index == 42
    assert seen == [(42, (0x5A5A, -0x5A5A, -2), "decode")]


@pytest.mark.parametrize("peer_eligible", [False, True])
def test_dp_step_samples_on_the_slices_only_when_every_rank_can(peer_eligible):
    runner = SimpleNamespace(
        _dp_lockstep_enabled=lambda: True,
        num_tokens_paddings=[16, 2048],
        _expert_relayout=None,
        _dp_step_index=0,
        _dp_step_reduce=False,
    )
    runner._dp_step_max = lambda t, g: TPUModelRunner._dp_step_max(runner, t, g)

    def reduce(tensor, **kwargs):
        assert tensor.tolist()[10] == -1  # this rank can
        tensor[10] = -1 if peer_eligible else 0

    with (
        patch("vllm.distributed.parallel_state.get_dp_group") as group,
        patch.object(torch.distributed, "all_reduce", side_effect=reduce),
    ):
        group.return_value.cpu_group = "cpu-group"
        TPUModelRunner._dp_coordinated_step(runner, 12, 1, shard_samples=True)
    assert runner._dp_step_shard_samples is peer_eligible


@pytest.mark.parametrize(
    "peer_prompt_rows,chunks,expected", [(0, 1, 14), (1, 1, None), (0, 2, None)]
)
def test_dp_step_agrees_decode_only_rows(peer_prompt_rows, chunks, expected):
    runner = SimpleNamespace(
        _dp_lockstep_enabled=lambda: True,
        num_tokens_paddings=[16, 2048],
        _expert_relayout=None,
        _dp_step_index=0,
        _dp_step_reduce=False,
    )
    runner._dp_step_max = lambda t, g: TPUModelRunner._dp_step_max(runner, t, g)

    def reduce(tensor, **kwargs):
        assert tensor.tolist()[12] == 0  # this rank schedules decode rows only
        tensor[0], tensor[1], tensor[12] = 14, chunks, peer_prompt_rows

    with (
        patch("vllm.distributed.parallel_state.get_dp_group") as group,
        patch.object(torch.distributed, "all_reduce", side_effect=reduce),
    ):
        group.return_value.cpu_group = "cpu-group"
        TPUModelRunner._dp_coordinated_step(runner, 12, 1, has_prompt_rows=False)
    assert runner._dp_step_decode_only_rows == expected


@pytest.mark.parametrize(
    "computed,prompts,scheduled,expected",
    [
        ([300, 90], [300, 90], [6, 6], False),  # decode rows only
        ([300, 40], [300, 90], [6, 50], True),  # one request still in its prompt
        ([300, 40], [300, 90], [6, 0], False),  # the prompt request is not scheduled
    ],
)
def test_schedules_prompt_rows(computed, prompts, scheduled, expected):
    ids = [str(i) for i in range(len(computed))]
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(
            req_id_to_index={key: i for i, key in enumerate(ids)},
            num_computed_tokens_cpu=np.array(computed),
            num_prompt_tokens=np.array(prompts),
        )
    )
    output = SimpleNamespace(
        num_scheduled_tokens={
            key: n for key, n in zip(ids, scheduled, strict=True) if n
        }
    )
    assert TPUModelRunner._schedules_prompt_rows(runner, output) is expected


def _shard_samples_runner(**batch):
    fields = dict(
        num_reqs=2,
        max_num_logprobs=None,
        all_greedy=False,
        top_k_cpu_tensor=torch.tensor([0, 129280, 7], dtype=torch.int32),
        top_p_cpu_tensor=torch.tensor([1.0, 1.0, 0.5]),
    )
    fields.update(batch)
    runner = SimpleNamespace(
        _vocab_parallel_model=SimpleNamespace(
            vocab_parallel_heads=SimpleNamespace(fp8=True)
        ),
        rejection_sampler=SimpleNamespace(synthetic_mode=True),
        vocab_size=129280,
        input_batch=SimpleNamespace(**fields),
    )
    runner._samples_on_slices = lambda: TPUModelRunner._samples_on_slices(runner)
    return runner


def _spec_output(drafts=((1, 2),), structured=False):
    return SimpleNamespace(
        has_structured_output_requests=structured,
        scheduled_spec_decode_tokens=dict(enumerate(drafts)),
    )


def test_shard_samples_need_a_verify_chunk_without_full_row_consumers():
    """Rows sample on the (FP8) vocabulary slices only when nothing reads a
    full logits row: no grammar, logprobs or top-k/top-p (row 2's filters are
    outside the 2 active requests), and synthetic or greedy acceptance."""
    eligible = TPUModelRunner._shard_samples_eligible
    assert eligible(_shard_samples_runner(), _spec_output(), 1)
    assert not eligible(_shard_samples_runner(), _spec_output(), 2)
    assert not eligible(_shard_samples_runner(), _spec_output(drafts=((),)), 1)
    assert not eligible(_shard_samples_runner(), _spec_output(structured=True), 1)
    assert not eligible(_shard_samples_runner(max_num_logprobs=0), _spec_output(), 1)
    assert not eligible(_shard_samples_runner(num_reqs=3), _spec_output(), 1)
    runner = _shard_samples_runner()
    runner.rejection_sampler.synthetic_mode = False
    assert not eligible(runner, _spec_output(), 1)
    runner.input_batch.all_greedy = True
    assert eligible(runner, _spec_output(), 1)
    runner._vocab_parallel_model.vocab_parallel_heads.fp8 = False
    assert not eligible(runner, _spec_output(), 1)
    runner._vocab_parallel_model = None
    assert not eligible(runner, _spec_output(), 1)


def test_target_row_params_follow_the_verify_rows():
    """Each request's draft rows, then its bonus row: the request's BF16
    temperature (0 for greedy) and the draft slot a row's draw skips (-1 for
    a bonus row). Padding rows are greedy."""
    runner = SimpleNamespace(
        _target_row_params=None,
        device="cpu",
        input_batch=SimpleNamespace(
            temperature_cpu_tensor=torch.tensor([9.0, 1.0, 0.0, 0.7])
        ),
    )
    metadata = SimpleNamespace(draft_lengths_cpu=np.array([2, 0, 3], np.int32))
    params = TPUModelRunner._target_row_params_for(runner, metadata, 1, 3, 8)
    temperature = params[0].view(torch.float32)
    bf16_07 = torch.tensor(0.7).to(torch.bfloat16).float().item()
    assert temperature.tolist() == [1.0, 1.0, 1.0, 0.0] + [bf16_07] * 4
    assert params[1].tolist() == [0, 1, -1, -1, 2, 3, 4, -1]
    padded = TPUModelRunner._target_row_params_for(runner, metadata, 1, 3, 16)
    assert padded[1, 8:].tolist() == [-1] * 8
    assert padded[0, 8:].tolist() == [0] * 8
    assert TPUModelRunner._target_row_params_for(runner, metadata, 1, 3, 16) is padded


def _fused_head_runner(*, with_head=True, shard_samples=True, max_reqs=2):
    """A runner stub whose model's fused encoder-tail + decoder program samples
    the target rows (TPU_DEEPSEEK_V41_CED_FUSED_TARGET_HEAD)."""
    owner = SimpleNamespace(sizes=frozenset({16}) if with_head else (), samples=None)
    owner.fused_target_head_sizes = lambda: owner.sizes

    def take():
        samples, owner.samples = owner.samples, None
        return samples

    owner.take_fused_target_samples = take
    heads = SimpleNamespace(fp8=True, supports_target_rows=lambda rows: True)
    runner = SimpleNamespace(
        _vocab_parallel_model=SimpleNamespace(vocab_parallel_heads=heads, model=owner),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
        num_tokens_paddings=[16, 32, 64, 128, 144, 256, 512, 1024],
        max_num_reqs=64,
        _dp_step_max_reqs=max_reqs,
        _dp_step_shard_samples=shard_samples,
        _dp_step_busy_ranks=2,
        _shard_rng_state=torch.tensor([[7, 3]], dtype=torch.int32),
        _target_row_params=None,
        _idle_target_head_inputs={},
        _fused_verify_inputs=False,
        _verify_rng_state=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        rejection_sampler=SimpleNamespace(
            synthetic_mode=True, synthetic_conditional_rates=torch.ones(5)
        ),
        device="cpu",
        input_batch=SimpleNamespace(
            temperature_cpu_tensor=torch.tensor([1.0, 0.5, 0.0, 0.0])
        ),
    )
    for name in (
        "_samples_on_slices",
        "_dp_logits_rows",
        "_fused_target_head_owner",
        "_fused_target_head_step",
        "_target_row_params_for",
        "_take_fused_target_samples",
        "_get_shard_rng_state",
        "_get_verify_rng_state",
        "_fused_verify_inputs_for",
        "_idle_target_head_inputs_for",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    return runner, owner


def test_fused_target_head_step_is_decided_from_dp_agreed_values():
    """Every rank of a step hands the fused program its target-head inputs or
    none does: only the knob, the DP-agreed slice sampling, the busy-rank
    count from the reduce and the DP-wide head rows equal to the smallest
    token bucket decide it."""
    runner, owner = _fused_head_runner()
    step = TPUModelRunner._fused_target_head_step
    assert step(runner, 16)  # 2 requests x 6 rows -> 16-row head at bucket 16
    assert not step(runner, 32)
    runner._dp_step_max_reqs = 3  # 18 rows -> a 32-row head
    assert not step(runner, 16)
    runner._dp_step_max_reqs = 2
    runner._dp_step_shard_samples = False
    assert not step(runner, 16)
    runner._dp_step_shard_samples = True
    # More busy ranks than the limit, an all-idle step, or no count (a gloo
    # reduce) keep the separate head program.
    limit = tpu_runner.envs.TPU_DEEPSEEK_V41_CED_FUSED_TARGET_HEAD_MAX_BUSY_RANKS
    for busy in (limit + 1, 0, None):
        runner._dp_step_busy_ranks = busy
        assert not step(runner, 16)
    runner._dp_step_busy_ranks = limit
    assert step(runner, 16)
    # Only the smallest token bucket folds, whatever sizes the model offers.
    owner.sizes = frozenset({16, 32})
    runner._dp_step_max_reqs = 4  # 24 rows -> a 32-row head
    assert not step(runner, 32)
    runner, _ = _fused_head_runner(with_head=False)
    assert not step(runner, 16)
    runner._vocab_parallel_model = None
    assert not step(runner, 16)


def test_dp_step_counts_busy_ranks_only_where_the_fused_head_serves():
    """The step reduce's payload is the base one; the busy-rank count comes
    from the shared-memory rows, only on slice-sampling steps at a fused head
    bucket."""
    owner = SimpleNamespace(fused_target_head_sizes=lambda: frozenset({16}))
    from vllm_torchtpu.distributed.host_allreduce import HostMaxAllReduce

    reducer = MagicMock(spec=HostMaxAllReduce, side_effect=lambda t: t.clone())
    reducer.count_positive.return_value = 2
    runner = SimpleNamespace(
        _dp_lockstep_enabled=lambda: True,
        num_tokens_paddings=[16, 32, 2048],
        _expert_relayout=None,
        _dp_step_index=0,
        _dp_step_reduce=reducer,
        _fused_target_head_owner=lambda: owner,
    )
    runner._dp_step_max = lambda t, g: TPUModelRunner._dp_step_max(runner, t, g)
    runner._count_dp_busy_ranks = TPUModelRunner._count_dp_busy_ranks.__get__(runner)
    with patch("vllm.distributed.parallel_state.get_dp_group") as group:
        group.return_value.cpu_group = "cpu-group"
        TPUModelRunner._dp_coordinated_step(runner, 12, 1, shard_samples=True)
        assert len(reducer.call_args.args[0]) == 13
        assert runner._dp_step_busy_ranks == 2
        reducer.count_positive.assert_called_once_with(0)
        TPUModelRunner._dp_coordinated_step(runner, 24, 1, shard_samples=True)
        assert runner._dp_step_busy_ranks is None  # bucket 32: no fused head
        TPUModelRunner._dp_coordinated_step(runner, 12, 1, shard_samples=False)
        assert runner._dp_step_busy_ranks is None
    assert reducer.count_positive.call_count == 1


def test_fused_target_head_inputs_are_the_steps_own():
    """The fused program takes the step's own logits indices, row params,
    drafts and draw state; a step it does not fold gets none."""
    runner, _ = _fused_head_runner()
    metadata = _fused_verify_metadata(16, reqs=16)
    indices = torch.arange(16, dtype=torch.int32)
    context = SimpleNamespace(additional_kwargs={})
    with patch(
        "vllm_torchtpu.runner.tpu_runner.get_forward_context", return_value=context
    ):
        TPUModelRunner._set_fused_target_head(runner, 16, indices, metadata, 0, 2)
        got_indices, params, drafts, state, *verify = context.additional_kwargs[
            FUSED_TARGET_HEAD_KEY
        ]
        # Fresh views of the row inputs (the stage marks their row dims).
        assert got_indices is not indices and got_indices._base is indices
        assert drafts._base is metadata.draft_token_ids
        assert state is runner._shard_rng_state
        assert params[1, :12].tolist() == [0, 1, 2, 3, 4, -1, 5, 6, 7, 8, 9, -1]
        assert params[1, 12:].tolist() == [-1] * 4
        # 16 padded requests: the verify runs on its own, on zero inputs here.
        assert not runner._fused_verify_inputs
        assert [tuple(t.shape) for t in verify[:5]] == [(8,), (16,), (8,), (16,), (16,)]
        assert not any(t.any() for t in verify)
        context.additional_kwargs.clear()
        TPUModelRunner._set_fused_target_head(runner, 32, indices, metadata, 0, 2)
    assert FUSED_TARGET_HEAD_KEY not in context.additional_kwargs


def test_idle_rank_hands_the_fused_head_greedy_zero_rows():
    runner, _ = _fused_head_runner()
    context = SimpleNamespace(additional_kwargs={})
    with patch(
        "vllm_torchtpu.runner.tpu_runner.get_forward_context", return_value=context
    ):
        TPUModelRunner._set_idle_fused_target_head(runner, 16)
        first = context.additional_kwargs[FUSED_TARGET_HEAD_KEY]
        TPUModelRunner._set_idle_fused_target_head(runner, 16)
    inputs = context.additional_kwargs[FUSED_TARGET_HEAD_KEY]
    indices, params, drafts, state, *verify = inputs
    assert [t.shape for t in (indices, params, drafts)] == [(16,), (2, 16), (16,)]
    assert state is runner._shard_rng_state
    zeros = (indices, params, drafts, *verify)
    assert not any(t.any() for t in zeros) and len({id(t) for t in zeros}) == 10
    assert all(a is b for a, b in zip(first, inputs))
    assert not runner._fused_verify_inputs


def test_target_output_takes_the_fused_samples_and_their_draw_state():
    """A forward whose fused program sampled returns its tokens (cut to the
    rank's rows) and advances the draw state; no separate head runs."""
    runner, owner = _fused_head_runner()
    runner._dp_step_shard_samples = True
    runner.compute_tokens_vocab_parallel = MagicMock()
    next_state = torch.tensor([[7, 4]], dtype=torch.int32)
    selected, verify_state = torch.zeros(8, 6), torch.ones(4)
    owner.samples = (torch.arange(16), next_state, selected, verify_state)
    hidden = torch.zeros(16, 8)
    out = TPUModelRunner._compute_target_output(
        runner, hidden, torch.arange(16, dtype=torch.int32), None, 0, 2
    )
    assert isinstance(out, RowTokenIds)
    assert out.token_ids.tolist() == list(range(16)) and out.verified is None
    assert runner._shard_rng_state is next_state
    runner.compute_tokens_vocab_parallel.assert_not_called()
    assert owner.samples is None
    runner._fused_verify_inputs = True
    owner.samples = (torch.arange(16), next_state, selected, verify_state)
    out = TPUModelRunner._compute_target_output(
        runner, hidden, torch.arange(16, dtype=torch.int32), None, 0, 2
    )
    assert out.verified == (selected, verify_state)


def _fused_verify_metadata(rows, reqs=8):
    return SimpleNamespace(
        draft_lengths_cpu=np.array([5, 5], np.int32),
        draft_token_ids=torch.arange(rows, dtype=torch.int32) + 100,
        bonus_logits_indices=torch.arange(reqs, dtype=torch.int32),
        target_logits_indices=torch.arange(rows, dtype=torch.int32),
        draft_lengths=torch.full((reqs,), 5, dtype=torch.int32),
        segment_ids=torch.zeros(rows, dtype=torch.int64),
        group_indices=torch.zeros(rows, dtype=torch.int32),
    )


def test_fused_verify_takes_the_rows_only_when_they_fill_the_bucket():
    """The fused program verifies a rank's rows when they need no padding
    (rows == bucket, FUSED_VERIFY_REQS requests) under synthetic acceptance;
    the verify then reuses the step's own metadata, draw state and rates."""
    runner, _ = _fused_head_runner()
    metadata = _fused_verify_metadata(16)
    context = SimpleNamespace(additional_kwargs={})
    indices = torch.arange(16, dtype=torch.int32)
    with patch(
        "vllm_torchtpu.runner.tpu_runner.get_forward_context", return_value=context
    ):
        TPUModelRunner._set_fused_target_head(runner, 16, indices, metadata, 0, 2)
        verify = context.additional_kwargs[FUSED_TARGET_HEAD_KEY][4:]
        assert runner._fused_verify_inputs
        assert verify[0] is metadata.bonus_logits_indices
        assert verify[3]._base is metadata.segment_ids
        assert verify[5] is runner._verify_rng_state
        assert verify[6] is runner.rejection_sampler.synthetic_conditional_rates
        runner.rejection_sampler.synthetic_mode = False
        TPUModelRunner._set_fused_target_head(runner, 16, indices, metadata, 0, 2)
        assert not runner._fused_verify_inputs
        runner.rejection_sampler.synthetic_mode = True
        wide = _fused_verify_metadata(16, reqs=16)
        TPUModelRunner._set_fused_target_head(runner, 16, indices, wide, 0, 2)
        assert not runner._fused_verify_inputs


@pytest.mark.parametrize("with_head", [True, False])
def test_fused_target_head_is_traced_again_after_the_warmup_retraces(with_head):
    """A warmup forward per head bucket after the spec-decode warmup, so the
    fused head stage is traced before the worker freezes the heap."""
    runner, _ = _fused_head_runner(with_head=with_head)
    runner._precompile_timed = lambda _label: contextlib.nullcontext()
    runner.num_reqs_max_model_len = 1
    runner.max_num_blocks_per_req = 4096
    runner._dummy_run = MagicMock()
    TPUModelRunner._warm_fused_target_head(runner)
    expected = [
        call(n, 1, 4096, use_max_model_len=True) for n in ([16] if with_head else [])
    ]
    assert runner._dummy_run.call_args_list == expected


@pytest.mark.parametrize("one_host", [True, False])
def test_dp_step_max_reduces_through_shared_memory_on_one_host(one_host):
    runner = SimpleNamespace(_dp_step_reduce=None)
    t = torch.tensor([3, -3], dtype=torch.int64)
    host_reduce = MagicMock(return_value=torch.tensor([5, -1]))
    with (
        patch(
            "vllm_torchtpu.distributed.host_allreduce.usable",
            return_value=one_host,
        ),
        patch(
            "vllm_torchtpu.distributed.host_allreduce.HostMaxAllReduce",
            return_value=host_reduce,
        ) as make,
        patch.object(torch.distributed, "all_reduce") as gloo,
        patch.object(torch.distributed, "get_world_size", return_value=8),
    ):
        for _ in range(2):
            TPUModelRunner._dp_step_max(runner, t, "cpu-group")
    assert make.call_count == int(one_host)
    assert host_reduce.call_count == 2 * int(one_host)
    assert gloo.call_count == 2 * int(not one_host)


def test_dp_token_counts_are_one_host_tensor_per_bucket(monkeypatch):
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
    runner = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=8, enable_expert_parallel=True
        ),
        _dp_lockstep_enabled=lambda: True,
    )
    counts = TPUModelRunner._dp_num_tokens_across_dp(runner, 16)
    assert counts.dtype == torch.int32 and counts.tolist() == [16] * 8
    assert TPUModelRunner._dp_num_tokens_across_dp(runner, 16) is counts
    assert TPUModelRunner._dp_num_tokens_across_dp(runner, 32).tolist() == [32] * 8
    runner._dp_lockstep_enabled = lambda: False
    assert TPUModelRunner._dp_num_tokens_across_dp(runner, 16) is None


def test_dp_logits_rows_cover_every_rank_with_a_supported_head_shape():
    """The vocab-parallel head runs one DP-wide row count: the step's max
    per-chunk requests x (1 + K) sampled rows, padded like a logits count."""
    heads = SimpleNamespace(supports_target_rows=lambda rows: rows in (8, 16, 32, 64))
    runner = SimpleNamespace(
        _vocab_parallel_model=SimpleNamespace(vocab_parallel_heads=heads),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
        num_tokens_paddings=[16, 32, 64, 128, 144, 256, 512, 1024],
        max_num_reqs=64,
        _dp_step_max_reqs=2,
    )
    rows = TPUModelRunner._dp_logits_rows
    assert rows(runner, 16) == 16
    runner._dp_step_max_reqs = 0  # an all-idle step still pairs one row
    assert rows(runner, 0) == 16
    runner._dp_step_max_reqs = 3
    assert rows(runner, 8) == 32
    runner._dp_step_max_reqs = 11  # 128 rows: the replicated head on every rank
    assert rows(runner, 64) is None
    runner._dp_step_max_reqs = 2
    with pytest.raises(AssertionError):
        rows(runner, 32)
    runner._vocab_parallel_model = None
    assert rows(runner, 16) is None


def test_non_lockstep_partial_prefill_skips_proposals():
    runner = SimpleNamespace(_dp_lockstep_enabled=lambda: False)
    assert TPUModelRunner._dp_coordinated_step(
        runner, 2048, 1, needs_draft_proposals=False
    ) == (None, 1)
    assert not runner._draft_proposals_needed


def test_spec_warmup_all_token_ids_matches_current_sequence_lengths():
    all_token_ids = tpu_runner._spec_warmup_all_token_ids(
        ["request-0", "request-1"], [7, 12]
    )

    assert all_token_ids == {
        "request-0": [0] * 8,
        "request-1": [0] * 13,
    }


def test_suspend_kv_transfer_group_restores_agent_after_failure():
    connector = object()

    with patch.object(kv_transfer_state, "_KV_CONNECTOR_AGENT", connector):
        with (
            pytest.raises(RuntimeError, match="synthetic warmup failed"),
            tpu_runner._suspend_kv_transfer_group(),
        ):
            assert kv_transfer_state._KV_CONNECTOR_AGENT is None
            raise RuntimeError("synthetic warmup failed")

        assert kv_transfer_state._KV_CONNECTOR_AGENT is connector


@pytest.mark.parametrize(
    ("outcomes", "raises_after_retry"),
    [
        ([False, True], False),
        ([False, False], True),
    ],
)
def test_pcp_mtp_prefill_warmup_retries_once(outcomes, raises_after_retry):
    attempts = MagicMock(side_effect=outcomes)
    runner = SimpleNamespace(
        enforce_eager=False,
        _is_async_drafter=True,
        input_batch=SimpleNamespace(num_reqs=0),
        num_tokens_paddings=[4096],
        max_model_len=262144,
        num_xla_graphs=7,
        _precompile_timed=lambda _label: contextlib.nullcontext(),
        _warmup_one_pcp_mtp_prefill=attempts,
    )

    expectation = (
        pytest.raises(RuntimeError, match="PCP MTP prefill warmup failed after retry")
        if raises_after_retry
        else contextlib.nullcontext()
    )
    with (
        patch.object(
            tpu_runner,
            "_suspend_kv_transfer_group",
            return_value=contextlib.nullcontext(),
        ),
        expectation,
    ):
        TPUModelRunner._warmup_pcp_mtp_prefill(runner)

    assert attempts.call_args_list == [
        ((4096,), {"quiet": True}),
        ((4096,), {}),
    ]


def test_one_pcp_mtp_warmup_builds_prefill_without_decode():
    executed = []
    runner = SimpleNamespace(
        max_model_len=64,
        kv_cache_config=SimpleNamespace(
            num_blocks=100,
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16)),
                SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=8)),
            ],
        ),
        execute_model=MagicMock(side_effect=lambda so: executed.append(so)),
        sample_tokens=MagicMock(),
        take_draft_token_ids=MagicMock(),
        _warmup_spec_decode_cleanup=MagicMock(return_value=True),
    )

    assert TPUModelRunner._warmup_one_pcp_mtp_prefill(runner, 31) is True

    assert len(executed) == 1
    scheduler_output = executed[0]
    assert scheduler_output.total_num_scheduled_tokens == 31
    assert scheduler_output.num_scheduled_tokens == {"__pcp_mtp_warmup__": 31}
    assert len(scheduler_output.scheduled_new_reqs) == 1
    request = scheduler_output.scheduled_new_reqs[0]
    assert request.req_id == "__pcp_mtp_warmup__"
    assert len(request.prompt_token_ids) == 31
    assert request.block_ids == ([98, 99], [96, 97, 98, 99])
    assert scheduler_output.scheduled_cached_reqs.req_ids == []
    runner.sample_tokens.assert_called_once_with(None)
    runner.take_draft_token_ids.assert_called_once_with()
    runner._warmup_spec_decode_cleanup.assert_called_once_with("__pcp_mtp_warmup__")


def test_spec_warmup_clamps_circular_buffer_group_blocks():
    executed = []
    ring_spec = CircularBufferSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
    )
    attn_group = SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=256))
    ring_group = SimpleNamespace(kv_cache_spec=ring_spec)
    runner = SimpleNamespace(
        max_model_len=8192,
        max_num_tokens=2048,
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
        kv_cache_config=SimpleNamespace(
            num_blocks=100,
            kv_cache_groups=[attn_group, ring_group],
        ),
        execute_model=MagicMock(side_effect=lambda so: executed.append(so) and None),
        sample_tokens=MagicMock(),
        take_draft_token_ids=MagicMock(return_value=None),
        _warmup_spec_decode_cleanup=MagicMock(return_value=True),
    )

    assert tpu_runner._spec_warmup_group_num_blocks(runner, attn_group, 2060) == 9
    assert tpu_runner._spec_warmup_group_num_blocks(runner, ring_group, 2060) == 1
    # Block-outer layouts wrap the ring layers in a uniform-type group spec.
    uniform_ring = SimpleNamespace(
        kv_cache_spec=UniformTypeKVCacheSpecs(
            block_size=8, kv_cache_specs={"ring0": ring_spec, "ring1": ring_spec}
        )
    )
    assert tpu_runner._spec_warmup_group_num_blocks(runner, uniform_ring, 2060) == 1

    assert TPUModelRunner._warmup_one_spec_request(runner, 2048, idx=0) is True
    first_prefill = executed[0].scheduled_new_reqs[0]
    assert first_prefill.block_ids == (list(range(1, 10)), [1])

    executed.clear()
    TPUModelRunner._warmup_spec_batch(runner, R=2, P=2048, greedy=True)
    req0 = executed[0].scheduled_new_reqs[0]
    req1 = executed[1].scheduled_new_reqs[0]
    assert req0.block_ids == (list(range(1, 10)), [1])
    assert req1.block_ids == (list(range(10, 19)), [10])


def _sub_indices(req_id_to_index_copy, req_ids, num_scheduled, spec_k=None):
    """Run _prepare_async_token_substitution_indices with a minimal fake self.
    req_id_to_index_copy holds each request's *position*; with spec_k set the
    builder uses a `1+spec_k` source stride. Returns (cur, source) index lists."""
    fake = SimpleNamespace(
        _pre_async_results=SimpleNamespace(
            req_id_to_index_copy=req_id_to_index_copy,
            spec_decode_num_rejected_tokens=(None if spec_k is None else object()),
            has_spec_rejections=spec_k is not None,
        ),
        speculative_config=(
            None if spec_k is None else SimpleNamespace(num_speculative_tokens=spec_k)
        ),
        _last_sequence_layout_plan=None,
        input_batch=SimpleNamespace(req_ids=req_ids),
    )
    cur, src = TPUModelRunner._prepare_async_token_substitution_indices(
        fake,
        start_index=0,
        num_reqs=len(req_ids),
        num_scheduled_tokens_per_req=np.array(num_scheduled, dtype=np.int32),
    )
    return cur.tolist(), src.tolist()


def test_async_sub_indices_non_spec():
    # num_scheduled == 1 per request → one placeholder slot each (the original
    # single-token decode behaviour, unchanged).
    cur, src = _sub_indices({"r0": 0, "r1": 1}, ["r0", "r1"], [1, 1])
    assert cur == [0, 1]
    assert src == [0, 1]


def test_async_sub_indices_spec_1plusk():
    # K=3 → stride 4. Positions r0=0, r1=1 → source spans at 0*4 and 1*4; each
    # request occupies 4 input slots ([bonus, draft_1..3]).
    cur, src = _sub_indices({"r0": 0, "r1": 1}, ["r0", "r1"], [4, 4], spec_k=3)
    assert cur == [0, 1, 2, 3, 4, 5, 6, 7]
    assert src == [0, 1, 2, 3, 4, 5, 6, 7]


def test_async_sub_indices_skips_new_req():
    # r0 is new (no source span) → skipped, but its scheduled tokens still
    # advance the running input offset for r1. K=3 → stride 4, r1 position 0.
    cur, src = _sub_indices({"r1": 0}, ["r0", "r1"], [3, 4], spec_k=3)
    assert cur == [3, 4, 5, 6]
    assert src == [0, 1, 2, 3]


def _spec_bucket_runner(spec_k):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=spec_k),
        num_tokens_paddings=[32, 64, 128, 256, 384, 512, 768],
        num_reqs_paddings=[8, 16, 32, 64, 128, 192],
    )


@pytest.mark.parametrize("spec_k", [1, 3, 7])
def test_spec_verify_bucket_reachable_keeps_every_real_step(spec_k):
    # n requests sample between n and n * (K + 1) logits positions; the
    # padded bucket pair of every such step must survive the pruning.
    runner = _spec_bucket_runner(spec_k)

    def pad(value, paddings):
        return next((p for p in paddings if p >= value), None)

    for n in range(1, runner.num_reqs_paddings[-1] + 1):
        for length in range(n, n * (spec_k + 1) + 1):
            num_tokens = pad(length, runner.num_tokens_paddings)
            if num_tokens is None:
                break
            num_reqs = pad(n, runner.num_reqs_paddings)
            assert TPUModelRunner._spec_verify_bucket_reachable(
                runner, num_tokens, num_reqs
            ), (n, length, num_tokens, num_reqs)


def test_spec_verify_bucket_reachable_prunes_impossible_pairs():
    runner = _spec_bucket_runner(3)
    reachable = {
        num_tokens: [
            num_reqs
            for num_reqs in runner.num_reqs_paddings
            if TPUModelRunner._spec_verify_bucket_reachable(
                runner, num_tokens, num_reqs
            )
        ]
        for num_tokens in runner.num_tokens_paddings
    }
    assert reachable == {
        32: [8, 16, 32],
        64: [16, 32, 64],
        128: [32, 64, 128],
        256: [64, 128, 192],
        384: [128, 192],
        512: [128, 192],
        768: [192],
    }


@pytest.mark.parametrize(
    "stats_type", [None, OffloadingConnectorStats, TpuKVConnectorStats]
)
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("has_samples", [False, True])
def test_get_finished_kv_transfers_drains_invalid_block_ids(
    stats_type, nested, has_samples
):
    leaf_stats = stats_type() if stats_type is not None else None
    if isinstance(leaf_stats, OffloadingConnectorStats):
        leaf_stats.increase_counter("offload_transfers", 1)
    unrelated_stats = OffloadingConnectorStats()
    unrelated_stats.increase_counter("offload_transfers", 2)
    original_unrelated_data = copy.deepcopy(unrelated_stats.data)
    stats = leaf_stats
    if nested:
        stats = MultiKVConnectorStats(
            data={
                "MultiConnector": MultiKVConnectorStats(
                    data={"child": leaf_stats} if leaf_stats is not None else {}
                ),
                "OffloadingConnector": unrelated_stats,
            }
        )
    original_stats = copy.deepcopy(stats)
    cpu_samples = [("0", "main_forward", 0.1)] if has_samples else []
    device_samples = [("0", "main_forward", 0.2)] if has_samples else []
    connector = MagicMock()
    connector.get_finished.return_value = ({"sent"}, {"loaded"})
    connector.get_block_ids_with_load_errors.return_value = {41, 43}
    connector.get_block_ids_with_load_errors_group_index.return_value = 2
    connector.build_connector_worker_meta.return_value = {"jobs": []}
    connector.get_kv_connector_stats.return_value = stats
    runner = SimpleNamespace(_stage_timing=MagicMock())
    runner._stage_timing.take_samples.return_value = (cpu_samples, device_samples)
    scheduler_output = SimpleNamespace(finished_req_ids={"finished"})

    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group", return_value=True
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.get_kv_transfer_group",
            return_value=connector,
        ),
    ):
        result = TPUModelRunner.get_finished_kv_transfers(runner, scheduler_output)

    assert result == ({"sent"}, {"loaded"}, {"jobs": []}, {41, 43}, 2, stats)
    assert result[-1] is stats
    if isinstance(leaf_stats, TpuKVConnectorStats):
        assert leaf_stats.data["runner_cpu_issue_seconds"] == cpu_samples
        assert leaf_stats.data["runner_device_elapsed_seconds"] == device_samples
    else:
        assert stats == original_stats
    assert unrelated_stats.data == original_unrelated_data
    runner._stage_timing.take_samples.assert_called_once_with()
    connector.get_finished.assert_called_once_with({"finished"})
    connector.get_block_ids_with_load_errors.assert_called_once_with()
    connector.get_block_ids_with_load_errors_group_index.assert_called_once_with()
    connector.clear_connector_metadata.assert_called_once_with()


def test_no_forward_output_preserves_invalid_block_ids():
    runner = SimpleNamespace(
        maybe_setup_kv_connector=MagicMock(),
        get_finished_kv_transfers=MagicMock(
            return_value=(set(), {"failed-load"}, None, {41, 43}, 2, None)
        ),
    )
    scheduler_output = SimpleNamespace()
    vllm_config = SimpleNamespace()

    with patch(
        "vllm_torchtpu.runner.tpu_runner.dist_utils.get_raiden_inline_load",
        return_value=False,
    ):
        output = TPUModelRunner.kv_connector_no_forward(
            runner, scheduler_output, vllm_config
        )

    assert output.kv_connector_output.finished_recving == {"failed-load"}
    assert output.kv_connector_output.invalid_block_ids == {41, 43}
    if tpu_runner._KV_CONNECTOR_OUTPUT_SUPPORTS_INVALID_BLOCK_GROUP:
        assert output.kv_connector_output.invalid_block_group_index == 2


def test_build_kv_connector_output_supports_vllm_023():
    with (
        patch.object(
            tpu_runner,
            "_KV_CONNECTOR_OUTPUT_SUPPORTS_INVALID_BLOCK_GROUP",
            False,
        ),
        patch.object(tpu_runner, "KVConnectorOutput") as output_cls,
    ):
        tpu_runner._build_kv_connector_output(
            finished_sending={"sent"},
            finished_recving=None,
            kv_connector_worker_meta=None,
            invalid_block_ids=set(),
            invalid_block_group_index=None,
        )

    output_cls.assert_called_once_with(
        finished_sending={"sent"},
        finished_recving=None,
        kv_connector_worker_meta=None,
        invalid_block_ids=set(),
        kv_connector_stats=None,
    )


def test_build_kv_connector_output_forwards_invalid_block_ids_for_hybrid_recovery():
    with patch.object(
        tpu_runner,
        "_KV_CONNECTOR_OUTPUT_SUPPORTS_INVALID_BLOCK_GROUP",
        False,
    ):
        out = tpu_runner._build_kv_connector_output(
            finished_sending=None,
            finished_recving={"failed-load"},
            kv_connector_worker_meta=None,
            invalid_block_ids={41, 43},
            invalid_block_group_index=2,
        )
        assert out.finished_recving == {"failed-load"}
        assert out.invalid_block_ids == {41, 43}


def _fake_phased_runner(
    additional_config=None,
    torch_profiler_dir="/tmp/phased",
    max_iterations=0,
    delay_iterations=0,
    profiler_rank=2,
    profiler_world_size=4,
):
    """A stand-in for TPUModelRunner carrying only what phased profiling reads.

    No parallel_config: the phased profiler must not reach for it.
    """
    return SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config=additional_config
            if additional_config is not None
            else {},
            profiler_config=SimpleNamespace(
                torch_profiler_dir=torch_profiler_dir,
                max_iterations=max_iterations,
                delay_iterations=delay_iterations,
            ),
        ),
        _profiler_rank=profiler_rank,
        _profiler_world_size=profiler_world_size,
    )


def _init_phased_runner(monkeypatch, phased_enabled=True, **runner_kwargs):
    """Build a fake runner and run _init_phased_profiling over it.

    `phased_enabled` drives only the env var, independently of the trace
    directory, so a test can exercise either guard in isolation.
    """
    if phased_enabled:
        monkeypatch.setenv("USE_PHASED_PROFILER", "true")
    else:
        monkeypatch.delenv("USE_PHASED_PROFILER", raising=False)
    runner = _fake_phased_runner(**runner_kwargs)
    TPUModelRunner._init_phased_profiling(runner)
    return runner


class TestInitPhasedProfiling:
    """Verify _init_phased_profiling is selected by USE_PHASED_PROFILER and
    reads its directory from profiler_config. It only resolves the directory;
    start_phased_profiling/stop_phased_profiling (below) own arming the
    profiler itself, since that is now triggered from TPUWorker.profile()."""

    def test_disabled_when_env_not_set(self, monkeypatch):
        runner = _init_phased_runner(monkeypatch, phased_enabled=False)
        assert runner.phased_profiling_dir == ""
        assert runner.phase_based_profiler is None

    def test_disabled_when_dir_not_set(self, monkeypatch):
        """The env var alone is not enough; traces need somewhere to go."""
        runner = _init_phased_runner(monkeypatch, torch_profiler_dir="")
        assert runner.phased_profiling_dir == ""
        assert runner.phase_based_profiler is None

    def test_enabled_resolves_dir_without_arming(self, monkeypatch):
        runner = _init_phased_runner(monkeypatch)
        assert runner.phased_profiling_dir == "/tmp/phased"
        assert runner.phase_based_profiler is None

    def test_profiler_rank_kwargs_have_no_default(self):
        """Guards the reason they are required.

        A default here can only come from parallel_config, which is the wrong
        scope for DP and fails silently: every replica reports rank 0 and the
        merge keeps one trace out of N. Better to fail loudly at a new call
        site than to lose traces at one.
        """
        params = inspect.signature(TPUModelRunner.__init__).parameters
        for name in ("profiler_rank", "profiler_world_size"):
            assert params[name].default is inspect.Parameter.empty
            assert params[name].kind is inspect.Parameter.KEYWORD_ONLY


class TestStartStopPhasedProfiling:
    """start_phased_profiling/stop_phased_profiling arm/disarm the phase
    profiler; TPUWorker.profile() is the only caller, mirroring how it
    start/stops the standard torch profiler."""

    def test_start_when_dir_not_set_warns_and_noops(self, monkeypatch):
        """Phased mode is on, but there is nowhere to write traces."""
        runner = _init_phased_runner(monkeypatch, torch_profiler_dir="")
        with patch(
            "vllm_torchtpu.runner.tpu_runner.runner_utils.PhaseBasedProfiler"
        ) as mock_profiler_cls:
            TPUModelRunner.start_phased_profiling(runner)

        mock_profiler_cls.assert_not_called()
        assert runner.phase_based_profiler is None

    def test_start_uses_config_values(self, monkeypatch):
        runner = _init_phased_runner(
            monkeypatch,
            additional_config={
                "phased_profiler_decode_only_kv_len_threshold": 128,
                "phased_profiler_prefill_only_kv_len_threshold": 4096,
            },
            max_iterations=20,
            delay_iterations=3,
        )
        with patch(
            "vllm_torchtpu.runner.tpu_runner.runner_utils.PhaseBasedProfiler"
        ) as mock_profiler_cls:
            TPUModelRunner.start_phased_profiling(runner)

        mock_profiler_cls.assert_called_once_with(
            "/tmp/phased",
            worker_rank=2,
            world_size=4,
            num_steps_to_profile_for=20,
            num_decode_steps_to_skip=3,
            decode_kv_len_threshold=128,
            prefill_kv_len_threshold=4096,
            standard_opts={
                "host_tracer_level": 2,
                "device_tracer_level": 1,
                "python_tracer_level": 1,
            },
            advanced_opts={
                "tpu_trace_mode": "TRACE_COMPUTE",
                "tpu_num_sparse_cores_to_trace": 1,
                "tpu_num_sparse_core_tiles_to_trace": 1,
            },
        )
        assert runner.phase_based_profiler is mock_profiler_cls.return_value

    def test_profile_prefix_scopes_the_phase_dirs(self, monkeypatch):
        """Same scoping the standard profiler gives /start_profile's prefix:
        it names the run, and the phase subdirectories sit beneath it."""
        runner = _init_phased_runner(monkeypatch)
        with patch(
            "vllm_torchtpu.runner.tpu_runner.runner_utils.PhaseBasedProfiler"
        ) as mock_profiler_cls:
            TPUModelRunner.start_phased_profiling(runner, "decode")

        assert mock_profiler_cls.call_args.args[0] == "/tmp/phased/decode"

    def test_profiler_kwargs_overrides_options(self, monkeypatch):
        runner = _init_phased_runner(monkeypatch)
        with patch(
            "vllm_torchtpu.runner.tpu_runner.runner_utils.PhaseBasedProfiler"
        ) as mock_profiler_cls:
            TPUModelRunner.start_phased_profiling(
                runner,
                "decode",
                profiler_kwargs={
                    "host_tracer_level": 3,
                    "e2e_enable_fw_throttle_event": True,
                },
            )

        assert mock_profiler_cls.call_args.args[0] == "/tmp/phased/decode"
        assert (
            mock_profiler_cls.call_args.kwargs["standard_opts"]["host_tracer_level"]
            == 3
        )
        assert (
            mock_profiler_cls.call_args.kwargs["advanced_opts"][
                "e2e_enable_fw_throttle_event"
            ]
            is True
        )

    def test_start_twice_is_a_noop(self, monkeypatch):
        """Already armed; a second /start_profile must not replace it and
        lose the phases it has already marked as seen."""
        runner = _init_phased_runner(monkeypatch)
        with patch(
            "vllm_torchtpu.runner.tpu_runner.runner_utils.PhaseBasedProfiler"
        ) as mock_profiler_cls:
            TPUModelRunner.start_phased_profiling(runner)
            first_profiler = runner.phase_based_profiler
            TPUModelRunner.start_phased_profiling(runner)

        mock_profiler_cls.assert_called_once()
        assert runner.phase_based_profiler is first_profiler

    def test_uses_worker_supplied_slice_global_rank(self, monkeypatch):
        """parallel_config.rank is TPxPP-scoped: every DP replica calls itself
        rank 0, so their traces would collide. The worker passes the
        slice-global rank instead, and it is the only source."""
        runner = _init_phased_runner(
            monkeypatch, profiler_rank=9, profiler_world_size=16
        )
        with patch(
            "vllm_torchtpu.runner.tpu_runner.runner_utils.PhaseBasedProfiler"
        ) as mock_profiler_cls:
            TPUModelRunner.start_phased_profiling(runner)

        assert mock_profiler_cls.call_args.kwargs["worker_rank"] == 9
        assert mock_profiler_cls.call_args.kwargs["world_size"] == 16

    def test_falls_back_to_default_num_steps_when_max_iterations_unset(
        self, monkeypatch
    ):
        runner = _init_phased_runner(monkeypatch, max_iterations=0, delay_iterations=0)
        with patch(
            "vllm_torchtpu.runner.tpu_runner.runner_utils.PhaseBasedProfiler"
        ) as mock_profiler_cls:
            TPUModelRunner.start_phased_profiling(runner)

        assert (
            mock_profiler_cls.call_args.kwargs["num_steps_to_profile_for"]
            == runner_utils_module.PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR
        )
        assert (
            mock_profiler_cls.call_args.kwargs["decode_kv_len_threshold"]
            == runner_utils_module.PHASED_PROFILER_DECODE_ONLY_KV_LEN_THRESHOLD
        )

    def test_stop_finishes_and_clears_the_profiler(self, monkeypatch):
        runner = _init_phased_runner(monkeypatch)
        with patch(
            "vllm_torchtpu.runner.tpu_runner.runner_utils.PhaseBasedProfiler"
        ) as mock_profiler_cls:
            TPUModelRunner.start_phased_profiling(runner)
            armed_profiler = mock_profiler_cls.return_value

            TPUModelRunner.stop_phased_profiling(runner)

        armed_profiler.finish.assert_called_once_with()
        assert runner.phase_based_profiler is None

    def test_stop_when_not_running_warns_and_noops(self, monkeypatch):
        runner = _init_phased_runner(monkeypatch)

        TPUModelRunner.stop_phased_profiling(runner)

        assert runner.phase_based_profiler is None


class TestTPURunner:
    def setup_method(self):
        self.mock_device = torch.device("cpu")

        model_config = ModelConfig(
            tokenizer_mode="auto",
            trust_remote_code=False,
            seed=0,
            dtype=torch.bfloat16,
        )
        cache_config = CacheConfig(
            block_size=16,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
        )
        scheduler_config = SchedulerConfig(
            max_num_seqs=16,
            max_model_len=1024,
            is_encoder_decoder=False,
        )
        parallel_config = ParallelConfig(
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
        )
        vllm_config = VllmConfig(
            model_config=model_config,
            cache_config=cache_config,
            scheduler_config=scheduler_config,
            parallel_config=parallel_config,
            observability_config={},
            additional_config={},
        )

        self.runner = MagicMock(spec=TPUModelRunner)
        self.runner.device = self.mock_device
        self.runner.block_size = 16
        self.runner.kv_cache_dtype = torch.bfloat16
        self.runner.use_spmd = False
        self.runner.vllm_config = vllm_config
        self.runner.cache_config = vllm_config.cache_config
        self.runner.scheduler_config = vllm_config.scheduler_config
        self.runner._hybrid_uniform_page_size_bytes = None
        self.runner.max_num_reqs = 16
        self.runner.max_model_len = 1024
        self.runner.max_num_tokens = 2048
        self.runner.pin_memory = False
        self.runner.model_config = vllm_config.model_config
        self.runner.enforce_eager = False
        self.runner.speculative_config = None

        self._find_non_ssm_backend_patcher = patch.object(
            TpuPlatform, "_find_non_ssm_backend", return_value=PallasAttentionBackend
        )
        self._find_non_ssm_backend_patcher.start()

    def teardown_method(self):
        self._find_non_ssm_backend_patcher.stop()

    def test_maybe_setup_kv_connector_fences_preemptions_before_bind(self):
        """Upstream parity: handle_preemptions must run before
        bind_connector_metadata / start_load_kv so connectors with async
        saves (OffloadingConnector jobs_to_flush) can fence in-flight
        stores before the forward overwrites their source blocks."""
        self.runner.maybe_setup_kv_connector = (
            TPUModelRunner.maybe_setup_kv_connector.__get__(self.runner)
        )
        connector = MagicMock()
        scheduler_output = MagicMock()
        meta = scheduler_output.kv_connector_metadata

        with (
            patch(
                "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group",
                return_value=True,
            ),
            patch(
                "vllm_torchtpu.runner.tpu_runner.get_kv_transfer_group",
                return_value=connector,
            ),
        ):
            self.runner.maybe_setup_kv_connector(scheduler_output)

        connector.handle_preemptions.assert_called_once_with(meta)
        connector.bind_connector_metadata.assert_called_once_with(meta)
        connector.start_load_kv.assert_called_once_with(None)
        names = [c[0] for c in connector.mock_calls]
        assert (
            names.index("handle_preemptions")
            < names.index("bind_connector_metadata")
            < names.index("start_load_kv")
        )

    def test_mrope_positions_buffer_is_int32(self):
        """Run the real TPUModelRunner.__init__ (with parent's __init__ and
        a few heavy TPU-only helpers patched out) on the setup_method mock
        and verify the uses_mrope override block produces an int32 buffer
        — not just that _make_buffer respects an int32 dtype on its own."""
        self.runner.dtype = torch.bfloat16
        self.runner.parallel_config = self.runner.vllm_config.parallel_config
        self.runner.uses_mrope = True
        self.runner.supports_mm_inputs = False
        self.runner.vllm_config.compilation_config.compile_sizes = [16, 2048]
        self.runner._make_buffer = GPUModelRunner._make_buffer.__get__(self.runner)

        with (
            patch.object(GPUModelRunner, "__init__", return_value=None),
            patch(
                "vllm_torchtpu.runner.tpu_runner._torch_tpu_wrapper",
                side_effect=lambda: contextlib.nullcontext(),
            ),
            patch("vllm_torchtpu.runner.tpu_runner._validate_libtpu_version"),
            patch.object(
                TPUModelRunner, "_create_mesh_for_parallelism", return_value=MagicMock()
            ),
        ):
            TPUModelRunner.__init__(
                self.runner,
                self.runner.vllm_config,
                self.mock_device,
                profiler_rank=0,
                profiler_world_size=1,
            )

        assert self.runner.mrope_positions.cpu.dtype == torch.int32
        assert self.runner.mrope_positions.cpu.shape == (
            3,
            self.runner.max_num_tokens + 1,
        )
        assert self.runner.mrope_positions.np.dtype == np.int32


class TestAttentionMetadataBuilder:
    """Direct tests for AttentionMetadataBuilder.build, exercising the
    runner-state path used in _prepare_inputs and the position_ids_override
    path used in _dummy_run."""

    def _make_runner_mock(
        self,
        most_model_len=None,
        num_groups=1,
        max_num_blocks_per_req=4,
        max_num_reqs=4,
    ):
        runner = MagicMock()
        runner.device = torch.device("cpu")
        runner.block_size = 16
        runner.max_num_reqs = max_num_reqs
        runner.most_model_len = most_model_len
        runner._unified_kv_layout = False
        runner.position_ids = torch.full((8,), 42, dtype=torch.int32)
        runner._unfenced_h2d_sources = []
        runner._free_h2d_sources = {}
        runner._registered_h2d_sources = set()

        block_tables = []
        for gid in range(num_groups):
            bt = MagicMock()
            bt.max_num_blocks_per_req = max_num_blocks_per_req
            bt.get_cpu_tensor.return_value = (
                torch.arange(
                    max_num_reqs * max_num_blocks_per_req, dtype=torch.int32
                ).reshape(max_num_reqs, max_num_blocks_per_req)
                + gid * 100
            )
            block_tables.append(bt)
        runner.input_batch.block_table = block_tables
        return runner

    def _make_builder(self, runner, kv_cache_group_id=0, spec=None):
        if spec is None:
            spec = FullAttentionSpec(
                block_size=16,
                num_kv_heads=2,
                head_size=128,
                dtype=torch.bfloat16,
                page_size_padded=16384,
            )
        return AttentionMetadataBuilder(
            kv_cache_spec=spec,
            layer_names=["attn.0"],
            vllm_config=MagicMock(),
            device=runner.device,
            runner=runner,
            kv_cache_group_id=kv_cache_group_id,
        )

    def _make_cm(self, num_reqs):
        """Minimal CommonAttentionMetadata stand-in — build() only reads
        num_reqs off it (everything else still comes from ctx because TPU
        bypasses parent's CpuGpuBuffers)."""
        cm = MagicMock()
        cm.num_reqs = num_reqs
        return cm

    def test_build_runner_state_path(self):
        """Normal _prepare_inputs path: copy from the right per-group block
        table at the right start_index, pad remaining rows, and reuse
        runner.position_ids. target_num_reqs is sourced from cm.num_reqs
        (the only field we currently read from common_attn_metadata)."""
        runner = self._make_runner_mock(num_groups=2)
        # Build for group 1 to cover the per-group block_table lookup too.
        builder = self._make_builder(runner, kv_cache_group_id=1)

        target_num_reqs, num_reqs, start_index = 4, 2, 1
        seq_lens = torch.tensor([10, 12, 0, 0], dtype=torch.int32)
        query_start_loc = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32)
        request_distribution = torch.tensor([2, 2, 2], dtype=torch.int32)
        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=num_reqs,
            start_index=start_index,
            use_max_model_len=True,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
        )

        meta = builder.build(
            common_prefix_len=0, common_attn_metadata=self._make_cm(target_num_reqs)
        )

        assert isinstance(meta, AttentionMetadata)
        assert meta.input_positions is runner.position_ids
        assert meta.seq_lens is seq_lens
        assert meta.query_start_loc is query_start_loc
        assert meta.request_distribution is request_distribution

        # Group 1 (not 0) should have been read; group 0 untouched.
        runner.input_batch.block_table[0].get_cpu_tensor.assert_not_called()
        runner.input_batch.block_table[1].get_cpu_tensor.assert_called_once()

        # Flattened (target_num_reqs * max_num_blocks_per_req,); first
        # num_reqs rows from the source slice, rest zero-padded.
        max_num_blocks = runner.input_batch.block_table[1].max_num_blocks_per_req
        block_tables_2d = meta.block_tables.reshape(target_num_reqs, max_num_blocks)
        src = runner.input_batch.block_table[1].get_cpu_tensor.return_value
        assert torch.equal(
            block_tables_2d[:num_reqs], src[start_index : start_index + num_reqs]
        )
        assert torch.equal(
            block_tables_2d[num_reqs:],
            torch.zeros(
                (target_num_reqs - num_reqs, max_num_blocks), dtype=torch.int32
            ),
        )

    def test_build_position_ids_override(self):
        """_dummy_run path: position_ids_override is forwarded as-is and the
        block-table copy is skipped (no read from input_batch)."""
        runner = self._make_runner_mock()
        builder = self._make_builder(runner)

        override = torch.zeros((3, 8), dtype=torch.int32)
        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=4,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.ones((4,), dtype=torch.int32),
            query_start_loc=torch.arange(5, dtype=torch.int32),
            request_distribution=torch.tensor([4, 4, 4], dtype=torch.int32),
            position_ids_override=override,
        )

        meta = builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))

        assert meta.input_positions is override
        runner.input_batch.block_table[0].get_cpu_tensor.assert_not_called()
        assert torch.equal(meta.block_tables, torch.zeros((4 * 4,), dtype=torch.int32))

    def test_build_most_model_len_shrinks_block_table(self):
        """When use_max_model_len is False, target_num_blocks =
        cdiv(most_model_len, block_size) — smaller than the per-group
        max_num_blocks_per_req, so the H2D copy is shorter."""
        runner = self._make_runner_mock(most_model_len=32, max_num_blocks_per_req=8)
        builder = self._make_builder(runner)

        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=2,
            start_index=0,
            use_max_model_len=False,
            seq_lens=torch.tensor([8, 16, 0, 0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32),
            request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
        )

        meta = builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))

        # cdiv(32, 16) = 2; flattened length = target_num_reqs * 2 = 8.
        assert meta.block_tables.shape == (4 * 2,)

    def test_unified_mamba_state_indices_derive_from_block_table(self):
        runner = self._make_runner_mock(max_num_blocks_per_req=4)
        runner._unified_kv_layout = True
        mamba_spec = MambaSpec(
            block_size=16,
            shapes=[(2, 8)],
            dtypes=[torch.bfloat16],
            page_size_padded=256,
        )
        builder = self._make_builder(runner, spec=mamba_spec)

        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=2,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.tensor([1, 33, 0, 0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32),
            request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
        )

        meta = builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))

        assert torch.equal(
            meta.mamba_state_indices, torch.tensor([0, 6, 0, 0], dtype=torch.int32)
        )

    def test_unified_mamba_state_indices_use_cp_adjusted_block_size(self):
        runner = self._make_runner_mock(max_num_blocks_per_req=4)
        runner._unified_kv_layout = True
        mamba_spec = MambaSpec(
            block_size=16,
            shapes=[(2, 8)],
            dtypes=[torch.bfloat16],
            page_size_padded=256,
        )
        with patch(
            "vllm_torchtpu.layers.core.attention_metadata.get_pcp_group"
        ) as mock_pcp:
            mock_pcp.return_value.world_size = 4
            builder = self._make_builder(runner, spec=mamba_spec)

        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=2,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.tensor([64, 65, 0, 0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32),
            request_distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
        )

        meta = builder.build(common_prefix_len=0, common_attn_metadata=self._make_cm(4))

        assert builder.target_block_size == 64
        assert torch.equal(
            meta.mamba_state_indices, torch.tensor([0, 5, 0, 0], dtype=torch.int32)
        )

    def test_unified_mamba_state_indices_dcp_does_not_scale_block_size(self):
        """Regression test for #1233: DCP must not scale mamba target_block_size."""
        runner = self._make_runner_mock(max_num_blocks_per_req=4)
        runner._unified_kv_layout = True
        mamba_spec = MambaSpec(
            block_size=16,
            shapes=[(2, 8)],
            dtypes=[torch.bfloat16],
            page_size_padded=256,
        )
        with (
            patch("vllm.distributed.get_dcp_group") as mock_dcp,
            patch(
                "vllm_torchtpu.layers.core.attention_metadata.get_pcp_group"
            ) as mock_pcp,
        ):
            mock_dcp.return_value.world_size = 4
            mock_pcp.return_value.world_size = 1
            builder = self._make_builder(runner, spec=mamba_spec)

        assert builder.target_block_size == 16


class TestCompactMambaSlotPool:
    """Unit tests for the compact-mamba recurrent-slot allocator
    (_init_mamba_slot_pool + _build_mamba_state_indices). The slot index is
    correctness-critical: a wrong slot = silent recurrent-state corruption."""

    def _make_runner(self, max_num_reqs=4, mamba_num_blocks=5, slot_stride=1):
        runner = MagicMock(spec=TPUModelRunner)
        runner.device = torch.device("cpu")
        runner.max_num_reqs = max_num_reqs
        # Slots per request: 1 without spec decode, num_spec + 1 with it.
        runner._mamba_slot_stride = slot_stride
        runner._mamba_offset_seeded = set()
        runner._unfenced_h2d_sources = []
        runner._free_h2d_sources = {}
        runner._registered_h2d_sources = set()
        runner.input_batch = MagicMock()
        # Bind the real methods.
        runner._init_mamba_slot_pool = TPUModelRunner._init_mamba_slot_pool.__get__(
            runner
        )
        runner._build_mamba_state_indices = (
            TPUModelRunner._build_mamba_state_indices.__get__(runner)
        )
        return runner

    def _set_batch(self, runner, req_ids):
        """Set the persistent batch to the given ordered req_ids."""
        runner.input_batch.req_ids = list(req_ids)
        runner.input_batch.req_id_to_index = {r: i for i, r in enumerate(req_ids)}

    def test_unique_slots_and_null_tail(self):
        runner = self._make_runner(max_num_reqs=4, mamba_num_blocks=5)
        runner._init_mamba_slot_pool(5)  # usable slots 1..4, slot 0 = null
        self._set_batch(runner, ["a", "b"])

        idx = runner._build_mamba_state_indices(
            start_index=0, num_reqs=2, target_num_reqs=4
        ).cpu()
        # Two active requests get distinct non-null slots.
        assert idx[0] != 0 and idx[1] != 0
        assert idx[0] != idx[1]
        # Padded tail points at the null slot (0).
        assert idx[2] == 0 and idx[3] == 0

    def test_idle_dp_rank_gets_all_null_slots(self):
        """An idle DP rank asks for the coordinated shape with an empty batch.

        `run_dp_dummy_draft` replays a busy peer's collective trace using
        `num_reqs_max_model_len`, but the idle rank has no scheduled
        requests. Walking the real `req_ids` for that many positions used to
        raise `IndexError: list index out of range` inside the dummy draft
        and kill the engine (compact layout only -- the unified pool builds
        its indices from the block table and never reaches this code).
        """
        runner = self._make_runner(max_num_reqs=4, mamba_num_blocks=5)
        runner._init_mamba_slot_pool(5)
        self._set_batch(runner, [])  # idle rank: nothing scheduled

        idx = runner._build_mamba_state_indices(
            start_index=0, num_reqs=4, target_num_reqs=4
        ).cpu()
        # Every position is the null slot: no real request to address, and
        # the dummy forward must not touch a live request's state.
        assert [int(v) for v in idx] == [0, 0, 0, 0]
        # No slots were consumed, so a later real request still gets one.
        assert len(runner._free_mamba_slots) == 4

    def test_partially_filled_batch_assigns_only_live_prefix(self):
        """Coordinated `num_reqs` above the live count keeps the tail null."""
        runner = self._make_runner(max_num_reqs=4, mamba_num_blocks=5)
        runner._init_mamba_slot_pool(5)
        self._set_batch(runner, ["a"])

        # Peer coordinated 4; this rank only has 1 request.
        idx = runner._build_mamba_state_indices(0, 4, 4).cpu()
        assert int(idx[0]) != 0
        assert [int(v) for v in idx[1:]] == [0, 0, 0]

    def test_slot_follows_req_id_through_condense(self):
        """A request keeps its slot even when its persistent-batch position
        changes (upstream condense moves it to a lower index)."""
        runner = self._make_runner(max_num_reqs=4, mamba_num_blocks=5)
        runner._init_mamba_slot_pool(5)
        self._set_batch(runner, ["a", "b"])
        idx0 = runner._build_mamba_state_indices(0, 2, 4).cpu()
        slot_b = int(idx0[1])

        # "a" finishes; "b" condenses to position 0.
        self._set_batch(runner, ["b"])
        idx1 = runner._build_mamba_state_indices(0, 1, 4).cpu()
        assert int(idx1[0]) == slot_b  # same physical slot as before

    def test_freed_slot_is_reused(self):
        runner = self._make_runner(max_num_reqs=4, mamba_num_blocks=5)
        runner._init_mamba_slot_pool(5)
        self._set_batch(runner, ["a", "b", "c", "d"])
        idx0 = runner._build_mamba_state_indices(0, 4, 4).cpu()
        used = {int(x) for x in idx0}
        assert used == {1, 2, 3, 4}  # all usable slots allocated, none null

        # All finish; a fresh request must reuse a freed slot (pool not
        # exhausted, no out-of-range index).
        self._set_batch(runner, ["e"])
        idx1 = runner._build_mamba_state_indices(0, 1, 4).cpu()
        assert 1 <= int(idx1[0]) <= 4

    def test_chunked_build_allocates_all(self):
        """Two chunks in one step: each chunk allocates its own requests; all
        get distinct slots, uploaded from distinct host buffers."""
        runner = self._make_runner(max_num_reqs=4, mamba_num_blocks=5)
        runner._init_mamba_slot_pool(5)
        self._set_batch(runner, ["a", "b", "c", "d"])

        idx_chunk0 = runner._build_mamba_state_indices(0, 2, 4)
        idx_chunk1 = runner._build_mamba_state_indices(2, 2, 4)
        slots = {
            int(idx_chunk0[0]),
            int(idx_chunk0[1]),
            int(idx_chunk1[0]),
            int(idx_chunk1[1]),
        }
        assert slots == {1, 2, 3, 4}
        # No shared staging buffer: the second chunk must not overwrite the
        # first chunk's in-flight upload, and both stay alive until the fence.
        assert idx_chunk0.data_ptr() != idx_chunk1.data_ptr()
        assert runner._unfenced_h2d_sources[0][0] is idx_chunk0
        assert runner._unfenced_h2d_sources[1][0] is idx_chunk1

    def test_spec_decode_stride_allocates_group_bases(self):
        """With speculative decoding each request owns a group of `stride`
        consecutive slots; the pool hands out only the group *bases*."""
        # num_spec = 2 -> stride 3; max_num_reqs = 3 -> 3*3 + 1 = 10 blocks.
        runner = self._make_runner(max_num_reqs=3, mamba_num_blocks=10, slot_stride=3)
        runner._init_mamba_slot_pool(10)
        # Group bases are 1, 4, 7 (slot 0 is the null block); the interior
        # checkpoint slots (2,3,5,6,8,9) are never handed out directly.
        assert sorted(runner._free_mamba_slots) == [1, 4, 7]

        self._set_batch(runner, ["a", "b", "c"])
        idx = runner._build_mamba_state_indices(0, 3, 3).cpu()
        assert sorted(int(x) for x in idx) == [1, 4, 7]

    def test_spec_decode_stride_one_matches_plain_layout(self):
        """stride 1 (spec decode disabled) reproduces the dense layout."""
        runner = self._make_runner(max_num_reqs=4, mamba_num_blocks=5, slot_stride=1)
        runner._init_mamba_slot_pool(5)
        assert sorted(runner._free_mamba_slots) == [1, 2, 3, 4]


class TestReorderBatchForRpa:
    """Unit tests for the RPA batch reordering. With spec decode the batch is
    partitioned into three contiguous segments [decode][verify][prefill]; the
    returned (num_decode, num_windowed) split is fed to both RPA (decode-only
    front) and the GDN windowed kernel (decode + verify)."""

    def _make_runner(self, groups_requests=False):
        runner = MagicMock(spec=TPUModelRunner)
        runner.input_batch = MagicMock()
        runner._masked_dense_groups_requests = groups_requests
        runner._reorder_batch_for_rpa = TPUModelRunner._reorder_batch_for_rpa.__get__(
            runner
        )
        return runner

    def _batch(self, runner, req_ids, computed=None):
        ib = runner.input_batch
        ib.req_ids = list(req_ids)
        ib.num_reqs = len(req_ids)
        ib.num_computed_tokens_cpu = list(computed or [0] * len(req_ids))

        def swap_states(i, j):
            ib.req_ids[i], ib.req_ids[j] = ib.req_ids[j], ib.req_ids[i]
            ib.num_computed_tokens_cpu[i], ib.num_computed_tokens_cpu[j] = (
                ib.num_computed_tokens_cpu[j],
                ib.num_computed_tokens_cpu[i],
            )

        ib.swap_states.side_effect = swap_states

    def _sched(self, num_scheduled, spec_reqs=()):
        return SimpleNamespace(
            num_scheduled_tokens=num_scheduled,
            scheduled_spec_decode_tokens={r: object() for r in spec_reqs},
        )

    def test_empty_batch(self):
        runner = self._make_runner()
        self._batch(runner, [])
        assert runner._reorder_batch_for_rpa(self._sched({})) == (0, 0)

    def test_no_spec_decode_first_and_windowed_equal(self):
        """Without spec decode, num_decode == num_windowed and only the
        1-token decodes move to the front."""
        runner = self._make_runner()
        self._batch(runner, ["p", "d1", "p2", "d2"])
        sched = self._sched({"p": 8, "d1": 1, "p2": 5, "d2": 1})
        num_decode, num_windowed = runner._reorder_batch_for_rpa(sched)
        assert num_decode == 2
        assert num_windowed == 2
        # Both decode requests are in the front two positions.
        assert set(runner.input_batch.req_ids[:2]) == {"d1", "d2"}

    def test_three_segments_decode_verify_prefill(self):
        """Spec decode yields [decode][verify][prefill] with the split at
        num_decode and num_windowed."""
        runner = self._make_runner()
        self._batch(runner, ["pf", "vr", "dc", "vr2", "dc2"])
        # dc, dc2: 1-token decode; vr, vr2: multi-token spec verify; pf: prefill
        sched = self._sched(
            {"pf": 16, "vr": 3, "dc": 1, "vr2": 3, "dc2": 1}, spec_reqs=("vr", "vr2")
        )
        num_decode, num_windowed = runner._reorder_batch_for_rpa(sched)
        assert num_decode == 2
        assert num_windowed == 4
        ids = runner.input_batch.req_ids
        assert set(ids[:2]) == {"dc", "dc2"}  # decode segment
        assert set(ids[2:4]) == {"vr", "vr2"}  # verify segment
        assert ids[4] == "pf"  # prefill/mixed tail

    def test_all_verify_no_plain_decode(self):
        """Verify windows with no 1-token decodes: decode segment empty,
        windowed segment covers all verify requests."""
        runner = self._make_runner()
        self._batch(runner, ["pf", "vr", "vr2"])
        sched = self._sched({"pf": 10, "vr": 3, "vr2": 3}, spec_reqs=("vr", "vr2"))
        num_decode, num_windowed = runner._reorder_batch_for_rpa(sched)
        assert num_decode == 0
        assert num_windowed == 2
        assert set(runner.input_batch.req_ids[:2]) == {"vr", "vr2"}
        assert runner.input_batch.req_ids[2] == "pf"

    def test_masked_dense_orders_by_kv_length(self):
        runner = self._make_runner(groups_requests=True)
        self._batch(
            runner,
            ["short", "long", "decode", "medium"],
            computed=[1000, 7000, 9000, 3000],
        )
        sched = self._sched(
            {
                "short": 512,
                "long": 32,
                "decode": 1,
                "medium": 256,
            }
        )
        assert runner._reorder_batch_for_rpa(sched) == (1, 1)
        assert runner.input_batch.req_ids == ["decode", "long", "medium", "short"]

    def test_ordering_moves_request_state_and_keeps_ties(self):
        runner = self._make_runner(groups_requests=True)
        self._batch(
            runner,
            ["short", "decode", "tie_a", "tie_b"],
            computed=[2500, 9000, 3900, 3400],
        )
        sched = self._sched(
            {
                "short": 100,
                "decode": 1,
                "tie_a": 100,
                "tie_b": 600,
            }
        )
        assert runner._reorder_batch_for_rpa(sched) == (1, 1)
        ids = runner.input_batch.req_ids
        assert ids[0] == "decode"
        assert ids[-1] == "short"
        assert set(ids[1:3]) == {"tie_a", "tie_b"}
        assert dict(zip(ids, runner.input_batch.num_computed_tokens_cpu)) == {
            "short": 2500,
            "decode": 9000,
            "tie_a": 3900,
            "tie_b": 3400,
        }

    @pytest.mark.parametrize("groups_requests", [False, None])
    def test_order_kept_unless_grouping_applies(self, groups_requests):
        runner = self._make_runner(groups_requests=groups_requests)
        self._batch(runner, ["short", "long"], computed=[1000, 7000])
        assert runner._reorder_batch_for_rpa(
            self._sched({"short": 512, "long": 32})
        ) == (0, 0)
        assert runner.input_batch.req_ids == ["short", "long"]

    def test_speculative_step_keeps_existing_segments(self):
        runner = self._make_runner(groups_requests=True)
        self._batch(runner, ["short", "verify", "long"], computed=[1000, 9000, 7000])
        sched = self._sched(
            {"short": 32, "verify": 3, "long": 32}, spec_reqs=("verify",)
        )
        assert runner._reorder_batch_for_rpa(sched) == (0, 1)
        assert runner.input_batch.req_ids == ["verify", "short", "long"]

    def test_speculative_configuration_keeps_order_without_spec_tokens(self):
        """Admission rejects a speculative configuration outright, so even a
        step that schedules no draft tokens keeps its request order."""
        hf_config = SimpleNamespace(
            model_type="glm_moe_dsa",
            architectures=["GlmMoeDsaForCausalLM"],
            num_attention_heads=64,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            index_topk=2048,
        )
        parallel_config = SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        )
        layer = SimpleNamespace(
            num_heads=64,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            indexer=SimpleNamespace(topk_tokens=2048),
        )
        specs = [SimpleNamespace(layout=SimpleNamespace(value="tensorcore"))] * 2
        runner = self._make_runner(groups_requests=None)
        self._batch(runner, ["short", "long"], computed=[1000, 7000])
        with (
            patch.object(tpu_runner.envs, "TPU_MLA_MASKED_DENSE_ENABLED", True),
            patch.object(mla_dispatch, "masked_dense_limits", return_value=(0, 6144)),
        ):
            for speculative_config in (None, object()):
                runner.vllm_config = SimpleNamespace(
                    model_config=SimpleNamespace(hf_config=hf_config),
                    parallel_config=parallel_config,
                    cache_config=SimpleNamespace(kv_offloading_size=None),
                    speculative_config=speculative_config,
                    kv_transfer_config=None,
                )
                runner._masked_dense_groups_requests = None
                mla_dispatch.admit_layer(runner, layer, specs, 1024)
                assert runner._masked_dense_groups_requests is (
                    speculative_config is None
                )
            assert runner._reorder_batch_for_rpa(
                self._sched({"short": 512, "long": 32})
            ) == (0, 0)
        assert runner.input_batch.req_ids == ["short", "long"]


class TestInitializeAttentionKernelsThreshold:
    """`reorder_batch_threshold` is the smallest DECODE query width across all
    target and draft kernels `_initialize_attention_kernels` builds.

    The drafter's first pass (`step_idx == 0`) reuses the target's
    `request_distribution`, so every draft layer must be at least as wide as
    `reorder_batch_threshold`. Sharded drafts keep their K+1-wide decode tile;
    replicated (`draft_tensor_parallel_size == 1`) drafts relocated to the
    local RPA kernel are pinned to 1, which pulls the shared threshold down
    to 1."""

    def _make_runner(self, widths, draft_names=(), draft_tp=2):
        from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl

        runner = MagicMock(spec=TPUModelRunner)
        runner._attention_kernels_initialized = False
        runner.model = None
        runner.mesh = MagicMock()
        runner.vllm_config = MagicMock()
        runner.reorder_batch_threshold = 1
        runner.drafter = SimpleNamespace(_draft_attn_layer_names=set(draft_names))
        runner.speculative_config = SimpleNamespace(draft_tensor_parallel_size=draft_tp)
        runner._initialize_attention_kernels = (
            TPUModelRunner._initialize_attention_kernels.__get__(runner)
        )
        layers = {}
        for name, width in widths.items():
            impl = MagicMock(spec=PallasAttentionBackendImpl)
            impl.decode_query_size = width
            layers[name] = SimpleNamespace(impl=impl)
        return runner, layers

    def _run(self, runner, layers):
        with (
            patch(
                "vllm_torchtpu.runner.tpu_runner.get_layers_from_vllm_config",
                return_value=layers,
            ),
            patch("vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context"),
        ):
            runner._initialize_attention_kernels()

    def test_uniform_width(self):
        runner, layers = self._make_runner({"a": 4, "b": 4})
        self._run(runner, layers)
        assert runner.reorder_batch_threshold == 4
        for layer in layers.values():
            layer.impl.initialize_kernel.assert_called_once()

    def test_min_across_layers(self):
        runner, layers = self._make_runner({"a": 4, "b": 1})
        self._run(runner, layers)
        assert runner.reorder_batch_threshold == 1

    def test_replicated_draft_relocated_and_pinned_to_one_token(self):
        runner, layers = self._make_runner(
            {"target": 4, "draft": 4}, draft_names=("draft",), draft_tp=1
        )
        self._run(runner, layers)
        assert layers["draft"].impl.decode_query_size == 1
        assert layers["target"].impl.decode_query_size == 4
        # The drafter's first pass attends with the target's distribution, so
        # a 1-wide draft must hold the threshold at 1: K+1-token verify windows
        # must not reach its DECODE stage.
        assert runner.reorder_batch_threshold == 1

    def test_sharded_draft_keeps_verify_width(self):
        """Regression: pinning a sharded draft to 1 while the threshold stayed
        at K+1 sent K+1-token verify windows into the draft's 1-wide DECODE
        stage on the drafter's first pass (it reuses the target's
        request_distribution). Qwen3.5 DCP4 + MTP3 acceptance fell to ~0.5%."""
        runner, layers = self._make_runner(
            {"target": 4, "draft": 4}, draft_names=("draft",), draft_tp=2
        )
        self._run(runner, layers)
        assert layers["draft"].impl.decode_query_size == 4
        assert layers["target"].impl.decode_query_size == 4
        assert runner.reorder_batch_threshold == 4

    def test_narrow_draft_caps_threshold(self):
        """A draft whose tile is narrower than the target's (e.g. an impl that
        never widens) caps the threshold at the draft's width."""
        runner, layers = self._make_runner(
            {"target": 4, "draft": 1}, draft_names=("draft",), draft_tp=2
        )
        self._run(runner, layers)
        assert layers["target"].impl.decode_query_size == 4
        assert runner.reorder_batch_threshold == 1

    def test_no_pallas_layers(self):
        runner, layers = self._make_runner({})
        self._run(runner, layers)
        assert runner.reorder_batch_threshold == 1


class TestMambaSlotReadOffsets:
    """Unit tests for the per-slot mamba read-offset scatter used to roll back
    rejected speculative tokens by *selection* (base_slot + offset)."""

    def _make_runner(self, num_blocks=8):
        runner = MagicMock(spec=TPUModelRunner)
        runner.mamba_slot_read_offsets = torch.zeros(num_blocks, dtype=torch.int32)
        runner._update_mamba_slot_read_offsets = (
            TPUModelRunner._update_mamba_slot_read_offsets.__get__(runner)
        )
        return runner

    def test_noop_when_offsets_disabled(self):
        """No slot buffer (spec decode disabled) -> nothing to scatter."""
        runner = MagicMock(spec=TPUModelRunner)
        runner.mamba_slot_read_offsets = None
        runner._update_mamba_slot_read_offsets = (
            TPUModelRunner._update_mamba_slot_read_offsets.__get__(runner)
        )
        # Must not raise even with real-looking args.
        runner._update_mamba_slot_read_offsets(
            [torch.tensor([1, 4])], torch.tensor([[10, -1]]), 2
        )

    def test_verify_offsets_are_num_accepted_minus_one(self):
        """offset = (#valid tokens) - 1: full accept -> k, all-rejected -> 0."""
        runner = self._make_runner(num_blocks=8)
        state_indices = torch.tensor([1, 4], dtype=torch.int32)
        # req at slot 1 accepted 3 tokens (2 drafts + bonus); req at slot 4
        # accepted only the bonus (both drafts rejected).
        next_tokens = torch.tensor(
            [[10, 11, 12], [20, INVALID_TOKEN_ID, INVALID_TOKEN_ID]]
        )
        runner._update_mamba_slot_read_offsets([state_indices], next_tokens, 2)
        assert int(runner.mamba_slot_read_offsets[1]) == 2  # 3 valid - 1
        assert int(runner.mamba_slot_read_offsets[4]) == 0  # 1 valid - 1

    def test_non_verify_chunk_resets_offsets(self):
        """A None next_tokens (prefill / plain decode) resets to 0, so the
        next step resumes from the group base checkpoint."""
        runner = self._make_runner(num_blocks=8)
        runner.mamba_slot_read_offsets[1] = 2
        runner.mamba_slot_read_offsets[4] = 1
        runner._update_mamba_slot_read_offsets(
            [torch.tensor([1, 4], dtype=torch.int32)], None, 2
        )
        assert int(runner.mamba_slot_read_offsets[1]) == 0
        assert int(runner.mamba_slot_read_offsets[4]) == 0

    def test_padded_tail_writes_to_null_slot(self):
        """Padded positions carry slot 0 (the null block); their reset writes
        land there harmlessly and never touch an active group base."""
        runner = self._make_runner(num_blocks=8)
        runner.mamba_slot_read_offsets[1] = 2
        # num_reqs = 1 active (slot 1); position 1 is padding -> slot 0.
        state_indices = torch.tensor([1, 0], dtype=torch.int32)
        next_tokens = torch.tensor([[10, 11], [INVALID_TOKEN_ID, INVALID_TOKEN_ID]])
        runner._update_mamba_slot_read_offsets([state_indices], next_tokens, 1)
        assert int(runner.mamba_slot_read_offsets[1]) == 1  # 2 valid - 1
        # Null slot only ever gets 0; active groups untouched by the tail.
        assert int(runner.mamba_slot_read_offsets[0]) == 0

    def test_unified_per_group_indices_all_scattered(self):
        """Unified pool: each mamba group has its own state block per
        request; the same offsets land at every group's blocks."""
        runner = self._make_runner(num_blocks=16)
        group0 = torch.tensor([3, 7], dtype=torch.int32)
        group1 = torch.tensor([11, 5], dtype=torch.int32)
        next_tokens = torch.tensor(
            [[10, 11, 12], [20, INVALID_TOKEN_ID, INVALID_TOKEN_ID]]
        )
        runner._update_mamba_slot_read_offsets([group0, group1], next_tokens, 2)
        for block, expected in ((3, 2), (7, 0), (11, 2), (5, 0)):
            assert int(runner.mamba_slot_read_offsets[block]) == expected

    def test_unified_empty_group_list_is_noop(self):
        runner = self._make_runner(num_blocks=8)
        runner._update_mamba_slot_read_offsets([], torch.tensor([[1, 2]]), 1)
        assert int(runner.mamba_slot_read_offsets.sum()) == 0


class TestReadOffsetsClearedOnReallocation:
    """A recycled slot/block must not carry a read offset into its next owner.

    `mamba_slot_read_offsets` is indexed by slot/block id, not by request.
    When a request leaves mid-verify-window its `num_accepted - 1` stays in
    the buffer, and both layouts hand that storage to the next request --
    compact via `_free_mamba_slots`, unified via the block manager. The new
    owner's first forward would then resume from a checkpoint belonging to
    the previous conversation: silent GDN state corruption, no crash.
    """

    def _make_runner(self, num_blocks=8, width=2, lockstep=False):
        runner = MagicMock(spec=TPUModelRunner)
        runner.mamba_slot_read_offsets = torch.zeros(num_blocks, dtype=torch.int32)
        runner._mamba_offset_seeded = set()
        runner._read_offset_scratch = {}
        runner._dp_lockstep_enabled = lambda: lockstep
        runner.input_batch = MagicMock()
        runner._mamba_state_index_groups = (
            TPUModelRunner._mamba_state_index_groups.__get__(runner)
        )
        runner._read_offset_reset_scratch = (
            TPUModelRunner._read_offset_reset_scratch.__get__(runner)
        )
        runner._reset_read_offsets_for_new_requests = (
            TPUModelRunner._reset_read_offsets_for_new_requests.__get__(runner)
        )
        return runner

    def _set_batch(self, runner, req_ids, state_indices):
        runner.input_batch.req_ids = list(req_ids)
        runner.input_batch.req_id_to_index = {r: i for i, r in enumerate(req_ids)}
        runner.requests = dict.fromkeys(req_ids)
        ctx = MagicMock()
        ctx.mamba_state_indices = torch.tensor(state_indices, dtype=torch.int32)
        ctx.unified_mamba_state_indices = None
        runner._attn_metadata_builder_ctx = ctx

    def test_recycled_slot_does_not_inherit_stale_offset(self):
        runner = self._make_runner()
        # Request "a" owns slot 5 and ended a verify step having accepted 3
        # tokens, so slot 5 carries offset 2.
        self._set_batch(runner, ["a"], [5, 0])
        runner._reset_read_offsets_for_new_requests(0, 1)
        runner.mamba_slot_read_offsets[5] = 2

        # "a" leaves; a new conversation "b" is handed the same slot.
        self._set_batch(runner, ["b"], [5, 0])
        runner._reset_read_offsets_for_new_requests(0, 1)

        assert int(runner.mamba_slot_read_offsets[5]) == 0, (
            "new request inherited the previous request's checkpoint"
        )

    def test_continuing_request_keeps_its_offset(self):
        """The reset must not clobber a request still mid-window."""
        runner = self._make_runner()
        self._set_batch(runner, ["a"], [5, 0])
        runner._reset_read_offsets_for_new_requests(0, 1)
        runner.mamba_slot_read_offsets[5] = 2

        # Same request, next step: its offset is still live.
        runner._reset_read_offsets_for_new_requests(0, 1)
        assert int(runner.mamba_slot_read_offsets[5]) == 2

    def test_null_slot_absorbs_padded_and_seen_rows(self):
        runner = self._make_runner()
        self._set_batch(runner, ["a", "b"], [5, 6])
        runner._reset_read_offsets_for_new_requests(0, 2)
        runner.mamba_slot_read_offsets[5] = 2
        runner.mamba_slot_read_offsets[6] = 1

        # "a" stays, "c" replaces "b" on slot 6.
        self._set_batch(runner, ["a", "c"], [5, 6])
        runner._reset_read_offsets_for_new_requests(0, 2)
        assert int(runner.mamba_slot_read_offsets[5]) == 2  # untouched
        assert int(runner.mamba_slot_read_offsets[6]) == 0  # cleared
        assert int(runner.mamba_slot_read_offsets[0]) == 0  # null stays 0

    @pytest.mark.parametrize("lockstep", [False, True])
    def test_all_seen_batch_skips_device_work_unless_lockstep(
        self, monkeypatch, lockstep
    ):
        """A batch with no new request has nothing to reset. One engine's TP
        ranks all see that batch, so they skip the upload and launches
        together. Under EP-DP lockstep, where "new" is rank-local, every rank
        still issues them."""
        calls = []
        real = tpu_runner._reset_read_offsets

        def counting(*args):
            calls.append(args)
            real(*args)

        monkeypatch.setattr(tpu_runner, "_reset_read_offsets", counting)
        runner = self._make_runner(lockstep=lockstep)
        self._set_batch(runner, ["a"], [5, 0])
        runner._reset_read_offsets_for_new_requests(0, 1)
        runner._reset_read_offsets_for_new_requests(0, 1)
        assert len(calls) == (2 if lockstep else 1)

        # A new request is always reset.
        self._set_batch(runner, ["a", "b"], [5, 6])
        runner._reset_read_offsets_for_new_requests(0, 2)
        assert len(calls) == (3 if lockstep else 2)

        # "a" leaves; the all-old batch is skipped without lockstep.
        self._set_batch(runner, ["b"], [6, 0])
        runner._reset_read_offsets_for_new_requests(0, 1)
        assert len(calls) == (4 if lockstep else 2)

        # "a" comes back on a recycled slot carrying a stale offset. It was
        # forgotten when it left, so it counts as new and its slot is cleared.
        runner.mamba_slot_read_offsets[5] = 2
        self._set_batch(runner, ["b", "a"], [6, 5])
        runner._reset_read_offsets_for_new_requests(0, 2)
        assert len(calls) == (5 if lockstep else 3)
        assert int(runner.mamba_slot_read_offsets[5]) == 0


class TestUnifiedReadOffsetMigration:
    """The align-mode seed-copy collector must migrate the per-block read
    offsets together with the state when a request's state block moves.

    These pin the no-checkpoint-group gate (`_mamba_ckpt_window == 1`),
    where the offset simply follows the state block. With a checkpoint
    group the group slides with the state column and the contract is
    different -- the resumed checkpoint moves and the offset resets to 0;
    that is covered in tests/runner/test_mamba_state_seed_copies.py.
    """

    def _make_runner(
        self, *, block_table, computed, scheduled, block_size=4, ckpt_window=1
    ):
        runner = MagicMock(spec=TPUModelRunner)
        runner.cache_config = MagicMock()
        runner.cache_config.block_size = block_size
        runner._mamba_ckpt_window = ckpt_window
        runner._bucket_len = TPUModelRunner._bucket_len
        runner._pad_to_bucket = TPUModelRunner._pad_to_bucket
        for name in ("_pad_dev_to_bucket", "_expand_pool_split", "_spec_seed_sources"):
            setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
        # The collector strides the mamba block tables by the mamba groups'
        # spec block size (times the cp world), not by the attention block
        # size; with cp=1 the two coincide here.
        runner._mamba_state_block_size = block_size
        runner.device = torch.device("cpu")
        runner.mamba_slot_read_offsets = torch.zeros(16, dtype=torch.int32)
        runner._mamba_state_pos = {}
        runner._pool_block_split = 1
        runner._pending_mamba_state_copies = []
        runner._unfenced_h2d_sources = []
        runner._registered_h2d_sources = set()
        raw = torch.zeros(16, 2)
        runner._mamba_copy_plan = [(0, [raw])]
        runner.input_batch = MagicMock()
        req_ids = [f"r{i}" for i in range(len(computed))]
        runner._mamba_offset_seeded = set(req_ids)
        runner.input_batch.req_ids = req_ids
        runner.input_batch.req_id_to_index = {rid: i for i, rid in enumerate(req_ids)}
        runner.input_batch.num_computed_tokens_cpu = np.array(computed)
        bt_obj = MagicMock()
        bt_obj.get_cpu_tensor.return_value = torch.tensor(
            block_table, dtype=torch.int32
        )
        runner.input_batch.block_table = {0: bt_obj}
        runner._collect_mamba_state_seed_copies = (
            TPUModelRunner._collect_mamba_state_seed_copies.__get__(runner)
        )
        scheduler_output = MagicMock()
        scheduler_output.num_scheduled_tokens = {
            rid: s for rid, s in zip(req_ids, scheduled)
        }
        return runner, scheduler_output

    def test_offsets_follow_state_block_on_crossing(self):
        # block_size=4: req r0 computed=7 scheduled=2 -> state block moves
        # from position 1 (block id 5) to position 2 (block id 9).
        runner, scheduler_output = self._make_runner(
            block_table=[[2, 5, 9, 0]], computed=[7], scheduled=[2]
        )
        runner.mamba_slot_read_offsets[5] = 3
        runner._collect_mamba_state_seed_copies(scheduler_output, 0, 1)
        assert int(runner.mamba_slot_read_offsets[9]) == 3
        # The state seed copy itself was staged for the same pair.
        assert len(runner._pending_mamba_state_copies) == 1
        _, src_t, dst_t = runner._pending_mamba_state_copies[0]
        assert int(src_t[0]) == 5 and int(dst_t[0]) == 9
        # Both offset migration and seed copy tensors were staged via stage_h2d_upload.
        assert len(runner._unfenced_h2d_sources) == 4
        assert runner._unfenced_h2d_sources[-2][0] is src_t
        assert runner._unfenced_h2d_sources[-1][0] is dst_t
        assert runner._unfenced_h2d_sources[-2][1] is _noop_release
        assert runner._unfenced_h2d_sources[-1][1] is _noop_release

    def test_no_crossing_leaves_offsets_alone(self):
        runner, scheduler_output = self._make_runner(
            block_table=[[2, 5, 9, 0]], computed=[5], scheduled=[2]
        )
        runner.mamba_slot_read_offsets[5] = 3
        runner._collect_mamba_state_seed_copies(scheduler_output, 0, 1)
        assert int(runner.mamba_slot_read_offsets[5]) == 3
        assert int(runner.mamba_slot_read_offsets[9]) == 0
        assert not runner._pending_mamba_state_copies

    def test_checkpoint_group_crossing_seeds_the_resumed_checkpoint(self):
        # With a checkpoint group the whole group slides with the state
        # column, so the block to carry over is the checkpoint the request
        # resumes from -- not the old state block, which would leave it
        # resuming one checkpoint late. It lands as checkpoint 0, so the
        # offset resets.
        runner, scheduler_output = self._make_runner(
            block_table=[[2, 5, 9, 11]], computed=[7], scheduled=[2], ckpt_window=3
        )
        # Pre-crossing group is columns 1..3 = blocks (5, 9, 11).
        runner.mamba_slot_read_offsets[5] = 2
        runner._collect_mamba_state_seed_copies(scheduler_output, 0, 1)
        _, src_t, dst_t = runner._pending_mamba_state_copies[0]
        assert int(src_t[0]) == 11 and int(dst_t[0]) == 9
        assert int(runner.mamba_slot_read_offsets[9]) == 0

    def test_rollback_crossing_migrates_offsets_backward(self):
        # A rejected verify window can pull the state position back into the
        # previous block: prev tracked position 2 (block 9), current step
        # lands in position 1 (block 5) -> offsets follow backward.
        runner, scheduler_output = self._make_runner(
            block_table=[[2, 5, 9, 0]], computed=[6], scheduled=[1]
        )
        runner._mamba_state_pos["r0"] = 2
        runner.mamba_slot_read_offsets[9] = 1
        runner._collect_mamba_state_seed_copies(scheduler_output, 0, 1)
        assert int(runner.mamba_slot_read_offsets[5]) == 1


def _block_size_for(architecture, backend_page_size=256, preferred=None):
    """Run update_block_size_for_backend for one model architecture.

    `preferred` mimics a backend whose get_preferred_block_size ignores its
    argument, as DeepseekSparseSWABackend's hardcoded 256 does.
    """
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=16,
            user_specified_block_size=False,
            block_size_unaligned=16,
        ),
        model_config=SimpleNamespace(
            use_mla=True,
            is_hybrid=False,
            architecture=architecture,
            hf_config=SimpleNamespace(architectures=[architecture]),
        ),
    )
    backend_mock = MagicMock()
    backend_mock.get_min_page_size.return_value = 1
    backend_mock.get_page_size.return_value = backend_page_size
    backend_mock.get_preferred_block_size.side_effect = (
        (lambda d: preferred) if preferred is not None else (lambda d: d)
    )
    with patch.object(TpuPlatform, "_find_non_ssm_backend", return_value=backend_mock):
        TpuPlatform.update_block_size_for_backend(vllm_config)
    return vllm_config.cache_config.block_size


def test_block_size_resolution_needs_no_ambient_config(monkeypatch):
    """`update_block_size_for_backend` runs before vLLM makes the config
    current, so anything it reaches that resolves the KV layout has to
    establish the context itself.

    Deliberately takes no `vllm_config_context` and uses the real backend
    rather than a MagicMock: with either of those in place the call resolves
    the layout against an ambient config and the gap stays hidden. Missing it
    both ways is what let this reach CI as an `AssertionError: Current vLLM
    config is not set` at server startup."""
    from vllm.config import CacheConfig
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

    from vllm_torchtpu.layers.adapter.attention import PallasBatchedRPAAttentionBackend

    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    vllm_config = SimpleNamespace(
        cache_config=CacheConfig(),
        model_config=SimpleNamespace(
            use_mla=False,
            is_hybrid=False,
            max_model_len=1024,
            architecture="Qwen3ForCausalLM",
            get_head_size=lambda: 128,
            hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"]),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        parallel_config=ParallelConfig(
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
        ),
        kv_transfer_config=None,
    )
    resolve_kv_cache_layout(vllm_config, [["LBNHC", "LBHNC"]])
    with patch.object(
        TpuPlatform,
        "_find_non_ssm_backend",
        return_value=PallasBatchedRPAAttentionBackend,
    ):
        TpuPlatform.update_block_size_for_backend(vllm_config)
    assert vllm_config.cache_config.block_size in (128, 256)


def test_tpu_platform_block_size_override_is_dsv4_only(vllm_config_context):
    """Only DSv4 takes the MLA page size; other MLA models keep vLLM's path.

    DSv4's own backend does not define get_page_size, so its size comes from
    PallasMLAttentionBackend. Applying that to every `use_mla` model would
    silently re-size DeepSeek-V2/V3 caches too.
    """
    assert _block_size_for("DeepseekV4ForCausalLM") == 1024
    assert _block_size_for("DeepseekV2ForCausalLM") == 256
    assert _block_size_for("DeepseekV32ForCausalLM") == 256

    # DSv4's own backend hardcodes get_preferred_block_size to 256, which does
    # not fit the packed latent record; DSv4 must not be clamped by it.
    assert _block_size_for("DeepseekV4ForCausalLM", preferred=256) == 1024


def test_spec_token_room_guard_caps_writes_at_context_limit():
    """The wrapped update_req_spec_token_ids clamps the staged write to the
    remaining token-buffer room (unclamped it overflows and kills the engine
    near max_model_len) while leaving the scheduled draft count untouched.

    The count has to survive: num_scheduled_tokens is already fixed at 1+K and
    get_spec_decode_metadata anchors the logits window at the end of each
    request's query, so a trimmed count slides the verify window forward and
    the sampler validates the wrong drafts.
    """
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(
            token_ids_cpu=np.zeros((4, 2048), dtype=np.int32),
            num_tokens_no_spec=np.array([10, 2038, 2048, 0], dtype=np.int32),
            req_id_to_index={"roomy": 0, "edge": 1, "full": 2},
            spec_token_ids=[[] for _ in range(4)],
        ),
        requests={},
    )
    calls = []
    runner.input_batch.update_req_spec_token_ids = lambda request, scheduled: (
        calls.append((request.req_id, list(scheduled[request.req_id])))
    )
    TPUModelRunner._install_spec_token_room_guard(runner)

    scheduled = {"roomy": [1] * 15, "edge": [2] * 15, "full": [3] * 15}
    requests = {
        rid: SimpleNamespace(req_id=rid, prev_num_draft_len=0)
        for rid in ("roomy", "edge", "full")
    }
    for rid in ("roomy", "edge", "full"):
        runner.input_batch.update_req_spec_token_ids(requests[rid], scheduled)

    # Only what fits is staged into token_ids_cpu.
    assert [(r, len(ids)) for r, ids in calls] == [
        ("roomy", 15),
        ("edge", 10),
        ("full", 0),
    ]
    # ...and the clamped write keeps the first drafts, not the last.
    assert calls[1][1] == [2] * 10
    # The scheduler's counts are restored, so the verify window stays aligned
    # with num_scheduled_tokens.
    assert [len(scheduled[r]) for r in ("roomy", "edge", "full")] == [15, 15, 15]
    assert [requests[r].prev_num_draft_len for r in ("roomy", "edge", "full")] == [
        0,
        15,
        15,
    ]
    assert [len(runner.input_batch.spec_token_ids[i]) for i in (1, 2)] == [15, 15]


class TestBuildAttentionMetadataForLayers:
    """Tests TPUModelRunner.build_attention_metadata_for_layers."""

    @staticmethod
    def _group(gid, layer_names):
        builder = MagicMock()
        builder.build.return_value = SimpleNamespace(tag=gid)
        return SimpleNamespace(
            layer_names=layer_names, kv_cache_group_id=gid, metadata_builders=[builder]
        )

    def _runner(self, groups):
        runner = MagicMock()
        runner.attn_groups = [[g] for g in groups]
        return runner

    def test_builds_only_the_groups_owning_the_requested_layers(self):
        wanted = self._group(0, ["draft.0", "draft.1"])
        other = self._group(1, ["target.0"])
        runner = self._runner([wanted, other])

        out = TPUModelRunner.build_attention_metadata_for_layers(
            runner, {"draft.0", "draft.1"}, 8
        )

        assert set(out) == {"draft.0", "draft.1"}
        # One build per group, shared by that group's layers.
        wanted.metadata_builders[0].build.assert_called_once()
        assert out["draft.0"] is out["draft.1"]
        # The untouched group costs nothing -- that is the whole point.
        other.metadata_builders[0].build.assert_not_called()

    def test_passes_the_padded_request_count_through(self):
        group = self._group(0, ["draft.0"])
        runner = self._runner([group])

        TPUModelRunner.build_attention_metadata_for_layers(runner, ["draft.0"], 32)

        kwargs = group.metadata_builders[0].build.call_args.kwargs
        assert kwargs["common_attn_metadata"].num_reqs == 32
        assert kwargs["common_prefix_len"] == 0

    def test_partial_overlap_returns_only_the_requested_layers(self):
        # A group can own layers the caller did not ask for; they must not
        # leak into the forward context.
        group = self._group(0, ["draft.0", "draft.1"])
        runner = self._runner([group])

        out = TPUModelRunner.build_attention_metadata_for_layers(runner, {"draft.0"}, 8)

        assert set(out) == {"draft.0"}

    def test_no_matching_layers_builds_nothing(self):
        group = self._group(0, ["target.0"])
        runner = self._runner([group])

        out = TPUModelRunner.build_attention_metadata_for_layers(runner, {"draft.0"}, 8)

        assert out == {}
        group.metadata_builders[0].build.assert_not_called()


class _FakeTpuEvent:
    instances: list["_FakeTpuEvent"] = []

    def __init__(self):
        self.recorded = False
        self.synchronized = 0
        _FakeTpuEvent.instances.append(self)

    def record(self):
        self.recorded = True

    def synchronize(self):
        self.synchronized += 1


class TestInputStagingFence:
    """A chunk records a fence after uploading from the reusable host staging
    tensors; the next chunk synchronizes on it before rewriting them, once."""

    def test_record_then_wait_synchronizes_once(self, monkeypatch):
        _FakeTpuEvent.instances.clear()
        monkeypatch.setattr(
            torch, "tpu", SimpleNamespace(Event=_FakeTpuEvent), raising=False
        )
        runner = SimpleNamespace(
            _input_staging_fence=None,
            _unfenced_h2d_sources=[],
            _fenced_h2d_sources=[],
            _free_h2d_sources={},
            _registered_h2d_sources=set(),
        )
        TPUModelRunner._record_input_staging_fence(runner)
        fence = runner._input_staging_fence
        assert fence is _FakeTpuEvent.instances[-1]
        assert fence.recorded
        TPUModelRunner._wait_input_staging_fence(runner)
        assert fence.synchronized == 1
        assert runner._input_staging_fence is None
        TPUModelRunner._wait_input_staging_fence(runner)
        assert fence.synchronized == 1

    def test_wait_without_fence_is_noop(self, monkeypatch):
        monkeypatch.setattr(
            torch, "tpu", SimpleNamespace(Event=_FakeTpuEvent), raising=False
        )
        runner = SimpleNamespace(_input_staging_fence=None)
        TPUModelRunner._wait_input_staging_fence(runner)
        assert runner._input_staging_fence is None

    def test_staged_h2d_sources_live_until_their_fence_is_waited(self, monkeypatch):
        """A host source uploaded before a record is released by the wait on
        that fence via its tuple callback (recycling registered `zeros_h2d_source`
        buffers into `_free_h2d_sources` and using a no-op callback for one-off
        tensors); one uploaded after it (a draft walk) must survive that wait
        and only go with the next fence cycle."""
        monkeypatch.setattr(
            torch, "tpu", SimpleNamespace(Event=_FakeTpuEvent), raising=False
        )
        runner = SimpleNamespace(
            device=torch.device("cpu"),
            _input_staging_fence=None,
            _unfenced_h2d_sources=[],
            _fenced_h2d_sources=[],
            _free_h2d_sources={},
            _registered_h2d_sources=set(),
        )
        target_buf = zeros_h2d_source(runner, 4).fill_(1)
        assert id(target_buf) in runner._registered_h2d_sources
        target = stage_h2d_upload(runner, target_buf)
        target_ptr = target.data_ptr()

        one_off_buf = torch.tensor([1, 2, 3], dtype=torch.long)
        assert id(one_off_buf) not in runner._registered_h2d_sources
        one_off = stage_h2d_upload(runner, one_off_buf)

        TPUModelRunner._record_input_staging_fence(runner)
        draft_buf = zeros_h2d_source(runner, 4).fill_(2)
        draft = stage_h2d_upload(runner, draft_buf)

        assert len(runner._fenced_h2d_sources) == 2
        assert runner._fenced_h2d_sources[0][0] is target
        assert runner._fenced_h2d_sources[0][1] is not _noop_release
        assert runner._fenced_h2d_sources[1] == (one_off, _noop_release)
        assert runner._unfenced_h2d_sources[0][0] is draft

        TPUModelRunner._wait_input_staging_fence(runner)
        assert runner._fenced_h2d_sources == []
        # Only the registered `zeros_h2d_source` buffer is recycled into
        # `_free_h2d_sources`; the one-off tensor's dummy callback is a no-op.
        assert runner._free_h2d_sources == {(4, torch.int32): [target]}
        assert runner._unfenced_h2d_sources[0][0] is draft

        reused = zeros_h2d_source(runner, 4, torch.int32)
        assert reused.data_ptr() == target_ptr
        assert reused.tolist() == [0, 0, 0, 0]
        assert runner._free_h2d_sources[(4, torch.int32)] == []

        TPUModelRunner._record_input_staging_fence(runner)
        TPUModelRunner._wait_input_staging_fence(runner)
        assert runner._fenced_h2d_sources == []
        assert runner._unfenced_h2d_sources == []
        assert runner._free_h2d_sources[(4, torch.int32)] == [draft]

    def test_wait_input_staging_fence_executes_tuple_callbacks_directly(
        self, monkeypatch
    ):
        """`_wait_input_staging_fence` only invokes each fenced entry's callback
        and clears `_fenced_h2d_sources`, without inspecting the buffer."""
        monkeypatch.setattr(
            torch, "tpu", SimpleNamespace(Event=_FakeTpuEvent), raising=False
        )
        called: list[str] = []
        buf_a = torch.zeros(2, dtype=torch.int32)
        buf_b = torch.zeros(3, dtype=torch.int64)
        runner = SimpleNamespace(
            _input_staging_fence=None,
            _unfenced_h2d_sources=[
                (buf_a, lambda: called.append("a")),
                (buf_b, lambda: called.append("b")),
            ],
            _fenced_h2d_sources=[],
        )
        TPUModelRunner._record_input_staging_fence(runner)
        assert runner._unfenced_h2d_sources == []
        assert len(runner._fenced_h2d_sources) == 2

        TPUModelRunner._wait_input_staging_fence(runner)
        assert called == ["a", "b"]
        assert runner._fenced_h2d_sources == []

    def test_zeros_h2d_source_max_buffers_evicts_lru_and_unregisters(self, monkeypatch):
        """When `max_buffers` is reached, `zeros_h2d_source` pops the
        least-recently-used buffer from `_free_h2d_sources`, removes its
        registration from `_registered_h2d_sources`, and registers the new
        buffer."""
        monkeypatch.setattr(
            torch, "tpu", SimpleNamespace(Event=_FakeTpuEvent), raising=False
        )
        runner = SimpleNamespace(
            device=torch.device("cpu"),
            _input_staging_fence=None,
            _unfenced_h2d_sources=[],
            _fenced_h2d_sources=[],
            _free_h2d_sources={},
            _registered_h2d_sources=set(),
        )
        # Step 1: allocate and recycle 2 buffers (reaching max_buffers=2).
        b1 = zeros_h2d_source(runner, 4, max_buffers=2)
        b2 = zeros_h2d_source(runner, 8, max_buffers=2)
        stage_h2d_upload(runner, b1)
        stage_h2d_upload(runner, b2)
        TPUModelRunner._record_input_staging_fence(runner)
        TPUModelRunner._wait_input_staging_fence(runner)
        assert runner._registered_h2d_sources == {id(b1), id(b2)}
        assert list(runner._free_h2d_sources.keys()) == [
            (4, torch.int32),
            (8, torch.int32),
        ]

        # Step 2: reuse b1 (shape 4) so b2 (shape 8) becomes the oldest free
        # buffer after the fence wait.
        reused_b1 = zeros_h2d_source(runner, 4, max_buffers=2)
        assert reused_b1 is b1
        stage_h2d_upload(runner, reused_b1)
        TPUModelRunner._record_input_staging_fence(runner)
        TPUModelRunner._wait_input_staging_fence(runner)
        assert list(runner._free_h2d_sources.keys()) == [
            (8, torch.int32),
            (4, torch.int32),
        ]

        # Step 3: allocate a new shape (16) with max_buffers=2 -> evicts and
        # unregisters b2 (the LRU buffer in _free_h2d_sources), and registers b3.
        b3 = zeros_h2d_source(runner, 16, max_buffers=2)
        assert id(b2) not in runner._registered_h2d_sources
        assert (8, torch.int32) not in runner._free_h2d_sources
        assert runner._registered_h2d_sources == {id(b1), id(b3)}

        stage_h2d_upload(runner, b3)
        TPUModelRunner._record_input_staging_fence(runner)
        TPUModelRunner._wait_input_staging_fence(runner)
        assert runner._free_h2d_sources == {
            (4, torch.int32): [b1],
            (16, torch.int32): [b3],
        }

    def test_dummy_run_fences_its_uploads_before_the_forward(self, monkeypatch):
        """Warmup and idle-DP dummy runs stage block tables too: each run must
        release the previous run's host sources and fence its own before the
        forward, so repeated runs neither accumulate buffers nor make the next
        wait block on a dummy forward."""
        _FakeTpuEvent.instances.clear()
        monkeypatch.setattr(
            torch, "tpu", SimpleNamespace(Event=_FakeTpuEvent), raising=False
        )
        monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **kw: None)
        for name in ("set_forward_context", "set_vllm_model_wrapper_context"):
            monkeypatch.setattr(
                tpu_runner, name, lambda *a, **kw: contextlib.nullcontext()
            )
        from vllm_torchtpu.layers.core.sequence_layout import (
            DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR,
        )

        def forward_model(**kw):
            # The fence must already cover this run's uploads.
            assert runner._input_staging_fence is _FakeTpuEvent.instances[-1]
            assert runner._unfenced_h2d_sources == []
            return torch.zeros((4, 8), dtype=torch.float32), None

        runner = SimpleNamespace(
            device=torch.device("cpu"),
            max_model_len=64,
            max_num_tokens=64,
            max_num_reqs=4,
            max_num_blocks_per_req=4,
            most_model_len=None,
            block_size=16,
            uses_mrope=False,
            supports_mm_inputs=False,
            _pp_is_first=True,
            _pp_wave=None,
            _pp_topk_buffer=None,
            _kv_cache_bundle=None,
            lora_config=None,
            vllm_config=MagicMock(),
            mesh=MagicMock(),
            kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
            _has_mamba_state=False,
            mamba_slot_read_offsets=None,
            _mamba_ckpt_window=1,
            _unified_kv_layout=False,
            empty_slot_mappings={},
            position_ids=torch.zeros(64, dtype=torch.int32),
            _input_staging_fence=None,
            _unfenced_h2d_sources=[],
            _fenced_h2d_sources=[],
            _free_h2d_sources={},
            _registered_h2d_sources=set(),
            _token_padding_state=None,
            _dp_idle_inputs={},
            sequence_layout_planner=SimpleNamespace(
                prepare_dummy=lambda **kw: SimpleNamespace(
                    descriptor=DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR
                )
            ),
            maybe_select_dummy_loras=lambda *a, **kw: contextlib.nullcontext(),
            _dp_num_tokens_across_dp=lambda n: None,
            # a0567106's _dummy_run also asks whether DP lockstep is on.
            _dp_lockstep_enabled=lambda: False,
            _dp_step_decode_only_rows=None,
            forward_model=forward_model,
            compute_selected_logits=lambda out, idx: out,
            _dp_logits_rows=lambda rows: None,
            _set_idle_fused_target_head=lambda num_tokens: None,
            _take_fused_target_samples=lambda rows: None,
        )
        for name in (
            "_build_attention_metadata",
            "_dummy_run_inputs",
            "_record_input_staging_fence",
            "_wait_input_staging_fence",
            "_pp_take_topk_indices",
            "_set_dp_decode_only_rows",
        ):
            setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
        bt = MagicMock()
        bt.max_num_blocks_per_req = 4
        bt.get_cpu_tensor.return_value = torch.zeros((4, 4), dtype=torch.int32)
        runner.input_batch = SimpleNamespace(block_table=[bt])
        builder = AttentionMetadataBuilder(
            kv_cache_spec=FullAttentionSpec(
                block_size=16,
                num_kv_heads=2,
                head_size=128,
                dtype=torch.bfloat16,
                page_size_padded=16384,
            ),
            layer_names=["attn.0"],
            vllm_config=MagicMock(),
            device=runner.device,
            runner=runner,
            kv_cache_group_id=0,
        )
        group = MagicMock()
        group.metadata_builders = [builder]
        group.layer_names = ["attn.0"]
        runner.attn_groups = [[group]]

        for dp_lockstep in (False, True, False):
            TPUModelRunner._dummy_run(
                runner, num_tokens=16, num_reqs=4, num_blocks=4, dp_lockstep=dp_lockstep
            )
            # An idle DP participant runs one placeholder row; warmup fills
            # the batch with one-token requests.
            expected = [0, 1, 1, 1, 1] if dp_lockstep else [0, 1, 2, 3, 4]
            ctx = runner._attn_metadata_builder_ctx
            assert ctx.query_start_loc.tolist() == expected
            # Only this run's staged table is still held, by its own fence.
            assert runner._unfenced_h2d_sources == []
            assert len(runner._fenced_h2d_sources) == 1
            assert runner._input_staging_fence is _FakeTpuEvent.instances[-1]
        assert len(_FakeTpuEvent.instances) == 3
        assert all(fence.synchronized == 1 for fence in _FakeTpuEvent.instances[:-1])

        # A later idle step of the same shape reuses the idle inputs: the same
        # builder context and metadata, and no new staged host source.
        idle_ctx = next(iter(runner._dp_idle_inputs.values()))[3]
        TPUModelRunner._dummy_run(
            runner, num_tokens=16, num_reqs=4, num_blocks=4, dp_lockstep=True
        )
        assert runner._attn_metadata_builder_ctx is idle_ctx
        assert len(runner._dp_idle_inputs) == 1
        assert runner._unfenced_h2d_sources == []
        assert runner._fenced_h2d_sources == []

        # With through_handoff=True, the fence must be recorded before
        # _pp_wave.start_forward so the next wait never blocks on the receive.
        handoff_checked = []

        def start_forward(n):
            assert runner._input_staging_fence is _FakeTpuEvent.instances[-1]
            assert runner._unfenced_h2d_sources == []
            handoff_checked.append(n)
            return None

        runner._pp_wave = SimpleNamespace(
            step=contextlib.nullcontext,
            start_forward=start_forward,
            end_forward=lambda *a: None,
        )
        TPUModelRunner._dummy_run(
            runner, num_tokens=16, num_reqs=4, num_blocks=4, through_handoff=True
        )
        assert handoff_checked == [16]


class TestAsyncSpecDecodeTokenAccounting:
    """Verifies that async speculative decoding token accounting properly rolls
    back optimistic draft counts, writes accepted tokens contiguously to token_ids_cpu
    without holes or overwriting prior tokens, and prevents runaway drift of
    num_tokens_no_spec across multi-step sequences."""

    def _setup_runner(self, max_num_reqs=4, max_model_len=64):
        runner = MagicMock()
        runner.max_model_len = max_model_len
        runner.input_batch = SimpleNamespace(
            token_ids_cpu=np.zeros((max_num_reqs, max_model_len), dtype=np.int32),
            num_tokens_no_spec=np.zeros((max_num_reqs,), dtype=np.int32),
            req_id_to_index={},
        )
        runner.requests = {}
        return runner

    def test_single_request_multi_step_acceptance_and_rejection(self):
        """Simulate a 4-step sequence:
        Step 0: Prefill 10 tokens -> proposes K=3 drafts. Prefill bonus 100 sampled.
        Step 1: Prefill token committed (100). Step 1 proposes K=3 drafts.
        Step 2: Step 1 drafts verified -> 2 drafts accepted (101, 102) +
            1 bonus (103) = 3 tokens committed.
        Step 3: Step 2 drafts verified -> all drafts rejected, 1 bonus (108) committed.
        """
        runner = self._setup_runner()
        req_id = "req-0"
        prompt_len = 10
        prompt_tokens = list(range(1, 11))

        req_state = SimpleNamespace(
            req_id=req_id,
            output_token_ids=[],
            num_computed_tokens=prompt_len,
        )
        runner.requests[req_id] = req_state
        runner.input_batch.req_id_to_index[req_id] = 0
        runner.input_batch.num_tokens_no_spec[0] = prompt_len
        runner.input_batch.token_ids_cpu[0, :prompt_len] = prompt_tokens

        # Step 0: Prefill proposes K=3 drafts for the next step, but verifies
        # none in this step: only its sampled bonus gets an output placeholder.
        request_seq_lens_0 = [(0, req_state, prompt_len, req_id)]
        num_draft_0 = {0: 0}
        next_token_indices = {0: 0}
        TPUModelRunner._update_placeholder(
            runner,
            discard_sampled_tokens_req_indices=[],
            request_seq_lens=request_seq_lens_0,
            next_token_indices=next_token_indices,
            num_draft_per_req=num_draft_0,
        )
        assert runner.input_batch.num_tokens_no_spec[0] == 11
        assert req_state.output_token_ids == [0]

        # Step 1: Start of Decode Step 1. _modify_prev_results for Prefill result.
        # Prefill only had 1 sampled bonus token: [100].
        copy_mock_0 = MagicMock()
        copy_mock_0.wait_for_copy.return_value = torch.tensor(
            [[100]], dtype=torch.int32
        )
        runner._pre_async_results = SimpleNamespace(
            req_ids=[req_id],
            request_seq_lens=request_seq_lens_0,
            discard_sampled_tokens_req_indices=[],
            num_draft_per_req=num_draft_0,
            wait_for_copy=copy_mock_0.wait_for_copy,
        )
        TPUModelRunner._modify_prev_results(runner)

        # Rollback check:
        # Replace the single placeholder with the sampled bonus.
        assert req_state.output_token_ids == [100]
        # num_tokens_no_spec stays at 11 - 1 + 1 = 11.
        assert runner.input_batch.num_tokens_no_spec[0] == 11
        # token_ids_cpu slot 10 should be 100
        assert runner.input_batch.token_ids_cpu[0, 10] == 100
        assert np.array_equal(
            runner.input_batch.token_ids_cpu[0, :11], prompt_tokens + [100]
        )

        # Step 1: End of Decode Step 1. _update_placeholder called with K=3 drafts
        request_seq_lens_1 = [(0, req_state, 14, req_id)]
        num_draft_1 = {0: 3}
        TPUModelRunner._update_placeholder(
            runner,
            discard_sampled_tokens_req_indices=[],
            request_seq_lens=request_seq_lens_1,
            next_token_indices=next_token_indices,
            num_draft_per_req=num_draft_1,
        )
        # num_tokens_no_spec should advance from committed (11) + 4 = 15,
        # NOT seq_len (14) + 4 = 18!
        assert runner.input_batch.num_tokens_no_spec[0] == 15
        assert req_state.output_token_ids == [100, 0, 0, 0, 0]

        # Step 2: Start of Decode Step 2. _modify_prev_results for Step 1 result.
        # Step 1 accepted 2 drafts (101, 102) + bonus (103) = 3 tokens.
        copy_mock_1 = MagicMock()
        copy_mock_1.wait_for_copy.return_value = torch.tensor(
            [[101, 102, 103, INVALID_TOKEN_ID]], dtype=torch.int32
        )
        runner._pre_async_results = SimpleNamespace(
            req_ids=[req_id],
            request_seq_lens=request_seq_lens_1,
            discard_sampled_tokens_req_indices=[],
            num_draft_per_req=num_draft_1,
            wait_for_copy=copy_mock_1.wait_for_copy,
        )
        TPUModelRunner._modify_prev_results(runner)

        # Rollback check:
        # output_token_ids should drop 4 zeros and add [101, 102, 103]
        assert req_state.output_token_ids == [100, 101, 102, 103]
        # num_tokens_no_spec: 15 - 4 + 3 = 14
        assert runner.input_batch.num_tokens_no_spec[0] == 14
        # token_ids_cpu should have contiguous committed tokens at [10, 11, 12, 13]
        # Previous token 100 at index 10 MUST NOT BE OVERWRITTEN!
        # Slots 11, 12, 13 must contain 101, 102, 103!
        expected_committed = prompt_tokens + [100, 101, 102, 103]
        assert np.array_equal(
            runner.input_batch.token_ids_cpu[0, :14], expected_committed
        )

        # Step 2: End of Decode Step 2. _update_placeholder with K=3 drafts
        request_seq_lens_2 = [(0, req_state, 18, req_id)]
        num_draft_2 = {0: 3}
        TPUModelRunner._update_placeholder(
            runner,
            discard_sampled_tokens_req_indices=[],
            request_seq_lens=request_seq_lens_2,
            next_token_indices=next_token_indices,
            num_draft_per_req=num_draft_2,
        )
        # Advance from committed 14 + 4 = 18
        assert runner.input_batch.num_tokens_no_spec[0] == 18
        assert req_state.output_token_ids == [100, 101, 102, 103, 0, 0, 0, 0]

        # Step 3: Start of Decode Step 3. _modify_prev_results for Step 2 result.
        # Step 2 rejected all 3 drafts, only bonus token produced: [108].
        copy_mock_2 = MagicMock()
        copy_mock_2.wait_for_copy.return_value = torch.tensor(
            [[108, INVALID_TOKEN_ID, INVALID_TOKEN_ID, INVALID_TOKEN_ID]],
            dtype=torch.int32,
        )
        runner._pre_async_results = SimpleNamespace(
            req_ids=[req_id],
            request_seq_lens=request_seq_lens_2,
            discard_sampled_tokens_req_indices=[],
            num_draft_per_req=num_draft_2,
            wait_for_copy=copy_mock_2.wait_for_copy,
        )
        TPUModelRunner._modify_prev_results(runner)

        # Rollback check:
        # output_token_ids: drops 4 zeros and adds [108]
        assert req_state.output_token_ids == [100, 101, 102, 103, 108]
        # num_tokens_no_spec: 18 - 4 + 1 = 15
        assert runner.input_batch.num_tokens_no_spec[0] == 15
        # token_ids_cpu slots 10..15 must be [100, 101, 102, 103, 108]
        expected_committed_step3 = prompt_tokens + [100, 101, 102, 103, 108]
        assert np.array_equal(
            runner.input_batch.token_ids_cpu[0, :15], expected_committed_step3
        )

    def test_multi_request_concurrency_accounting(self):
        """Test two requests in flight with different acceptance lengths."""
        runner = self._setup_runner(max_num_reqs=2)
        req_id_0 = "req-0"
        req_id_1 = "req-1"

        state_0 = SimpleNamespace(req_id=req_id_0, output_token_ids=[0] * 4)
        state_1 = SimpleNamespace(req_id=req_id_1, output_token_ids=[0] * 4)

        runner.requests = {req_id_0: state_0, req_id_1: state_1}
        runner.input_batch.req_id_to_index = {req_id_0: 0, req_id_1: 1}
        # Both staged at 14
        runner.input_batch.num_tokens_no_spec[0] = 14
        runner.input_batch.num_tokens_no_spec[1] = 14

        # Req 0 accepted 4 tokens [10, 11, 12, 13]
        # Req 1 accepted 1 token [20]
        copy_mock = MagicMock()
        copy_mock.wait_for_copy.return_value = torch.tensor(
            [
                [10, 11, 12, 13],
                [20, INVALID_TOKEN_ID, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
            ],
            dtype=torch.int32,
        )

        runner._pre_async_results = SimpleNamespace(
            req_ids=[req_id_0, req_id_1],
            request_seq_lens=[(0, state_0, 10, req_id_0), (1, state_1, 10, req_id_1)],
            discard_sampled_tokens_req_indices=[],
            num_draft_per_req={0: 3, 1: 3},
            wait_for_copy=copy_mock.wait_for_copy,
        )

        TPUModelRunner._modify_prev_results(runner)

        assert runner.input_batch.num_tokens_no_spec[0] == 14  # 14 - 4 + 4
        assert runner.input_batch.num_tokens_no_spec[1] == 11  # 14 - 4 + 1
        assert np.array_equal(
            runner.input_batch.token_ids_cpu[0, 10:14], [10, 11, 12, 13]
        )
        assert np.array_equal(runner.input_batch.token_ids_cpu[1, 10:11], [20])

    def test_non_spec_async_decode_preserved(self):
        """Test non-speculative async single-token decode is preserved."""
        runner = self._setup_runner(max_num_reqs=1)
        req_id = "req-0"
        state = SimpleNamespace(req_id=req_id, output_token_ids=[0])
        runner.requests = {req_id: state}
        runner.input_batch.req_id_to_index = {req_id: 0}
        runner.input_batch.num_tokens_no_spec[0] = 11

        copy_mock = MagicMock()
        copy_mock.wait_for_copy.return_value = torch.tensor([[42]], dtype=torch.int32)
        runner._pre_async_results = SimpleNamespace(
            req_ids=[req_id],
            request_seq_lens=[(0, state, 10, req_id)],
            discard_sampled_tokens_req_indices=[],
            num_draft_per_req=None,
            wait_for_copy=copy_mock.wait_for_copy,
        )

        TPUModelRunner._modify_prev_results(runner)

        assert state.output_token_ids == [42]
        assert runner.input_batch.num_tokens_no_spec[0] == 11
        assert runner.input_batch.token_ids_cpu[0, 10] == 42

        # Staging next non-spec placeholder
        TPUModelRunner._update_placeholder(
            runner,
            discard_sampled_tokens_req_indices=[],
            request_seq_lens=[(0, state, 11, req_id)],
            next_token_indices={0: 0},
            num_draft_per_req=None,
        )
        assert runner.input_batch.num_tokens_no_spec[0] == 12
        assert state.output_token_ids == [42, 0]

    def test_request_row_reordering_across_steps(self):
        """Test a request changing row index in input_batch across decode steps."""
        runner = self._setup_runner(max_num_reqs=2)
        req_id = "req-dynamic"
        prompt_len = 10
        prompt_tokens = list(range(1, 11))

        req_state = SimpleNamespace(
            req_id=req_id,
            output_token_ids=[],
            num_computed_tokens=prompt_len,
        )
        runner.requests[req_id] = req_state

        # Step 0: Request starts at row 0
        runner.input_batch.req_id_to_index = {req_id: 0}
        runner.input_batch.num_tokens_no_spec[0] = prompt_len
        runner.input_batch.token_ids_cpu[0, :prompt_len] = prompt_tokens

        # Prefill finishes, stages 4 placeholders at row 0
        TPUModelRunner._update_placeholder(
            runner,
            discard_sampled_tokens_req_indices=[],
            request_seq_lens=[(0, req_state, prompt_len, req_id)],
            next_token_indices={0: 0},
            num_draft_per_req={0: 3},
        )
        assert runner.input_batch.num_tokens_no_spec[0] == 14

        # Step 1: Request moves to row 1 (another request was assigned row 0)
        # Prefill token 100 commits
        runner.input_batch.req_id_to_index = {req_id: 1, "other-req": 0}
        runner.input_batch.num_tokens_no_spec[1] = 14
        runner.input_batch.token_ids_cpu[1, :prompt_len] = prompt_tokens

        copy_mock = MagicMock()
        copy_mock.wait_for_copy.return_value = torch.tensor([[100]], dtype=torch.int32)
        runner._pre_async_results = SimpleNamespace(
            req_ids=[req_id],
            request_seq_lens=[(0, req_state, prompt_len, req_id)],  # pre_req_idx was 0
            discard_sampled_tokens_req_indices=[],
            num_draft_per_req={0: 3},
            wait_for_copy=copy_mock.wait_for_copy,
        )
        TPUModelRunner._modify_prev_results(runner)

        # Committed correctly at row 1, NOT row 0
        assert runner.input_batch.num_tokens_no_spec[1] == 11
        assert runner.input_batch.token_ids_cpu[1, 10] == 100
        assert np.array_equal(
            runner.input_batch.token_ids_cpu[1, :11], prompt_tokens + [100]
        )
        assert runner.input_batch.num_tokens_no_spec[0] == 14
        assert runner.input_batch.token_ids_cpu[0, 10] == 0

        # Stage next step at row 1 (req_idx in request_seq_lens is now 1)
        TPUModelRunner._update_placeholder(
            runner,
            discard_sampled_tokens_req_indices=[],
            request_seq_lens=[(1, req_state, 14, req_id)],
            next_token_indices={1: 0},
            num_draft_per_req={1: 3},
        )
        assert runner.input_batch.num_tokens_no_spec[1] == 15

    def test_modify_prev_results_drains_copy_state_when_request_seq_lens_empty(
        self,
    ):
        """When request_seq_lens is empty:
        - Partial prefill sets copy_state=None -> skips wait_for_copy.
        - A finished decode step invalidated by _update_states (copy_state!=None,
          spec_logprobs=None) or a partial prefill with spec_logprobs MUST drain
          wait_for_copy so in-flight PCIe D2H buffers are not freed early."""
        runner = self._setup_runner(max_num_reqs=1)
        wait_partial_prefill = MagicMock()
        runner._pre_async_results = SimpleNamespace(
            req_ids=["req-0"],
            request_seq_lens=[],
            discard_sampled_tokens_req_indices=[0],
            num_draft_per_req=None,
            copy_state=None,
            wait_for_copy=wait_partial_prefill,
        )
        TPUModelRunner._modify_prev_results(runner)
        wait_partial_prefill.assert_not_called()

        wait_invalidated_decode = MagicMock(return_value=None)
        runner._pre_async_results = SimpleNamespace(
            req_ids=["req-0"],
            request_seq_lens=[],
            discard_sampled_tokens_req_indices=[],
            num_draft_per_req=None,
            copy_state=SimpleNamespace(spec_logprobs=None),
            wait_for_copy=wait_invalidated_decode,
        )
        TPUModelRunner._modify_prev_results(runner)
        wait_invalidated_decode.assert_called_once_with()

        wait_with_spec = MagicMock(return_value=None)
        runner._pre_async_results = SimpleNamespace(
            req_ids=["req-0"],
            request_seq_lens=[],
            discard_sampled_tokens_req_indices=[0],
            num_draft_per_req=None,
            copy_state=SimpleNamespace(spec_logprobs=object()),
            wait_for_copy=wait_with_spec,
        )
        TPUModelRunner._modify_prev_results(runner)
        wait_with_spec.assert_called_once_with()


@pytest.mark.parametrize("start_index", [0, 1])
@pytest.mark.parametrize("num_computed", [0, 17])
@pytest.mark.parametrize("num_scheduled", [4, 32])
def test_prepare_inputs_single_req_fast_path_matches_general_path(
    start_index, num_computed, num_scheduled
):
    """Verify TPUModelRunner._prepare_inputs num_reqs==1 fast path produces
    identical input_ids and position_ids as the general multi-req path."""
    max_num_reqs = 4
    max_model_len = 128
    rng = np.random.default_rng(1234 + start_index * 100 + num_computed)
    token_ids_cpu = rng.integers(
        1, 50000, size=(max_num_reqs, max_model_len), dtype=np.int32
    )

    def _make_fake_runner(batch_num_reqs):
        token_ids_copy = token_ids_cpu.copy()
        num_computed_np = np.array([5, 11, 9, 3], dtype=np.int32)
        num_computed_np[start_index] = num_computed
        positions_cpu = torch.full((max_model_len,), -1, dtype=torch.int32)
        query_start_loc_cpu = torch.zeros(max_num_reqs + 1, dtype=torch.int32)
        seq_lens_cpu = torch.zeros(max_num_reqs, dtype=torch.int32)
        from vllm_torchtpu.layers.core.sequence_layout import (
            AllSequenceLayoutPlanner,
        )

        return SimpleNamespace(
            reorder_batch_threshold=1,
            _replay_starts={},
            sequence_layout_planner=AllSequenceLayoutPlanner(),
            _dp_target_bucket=None,
            input_batch=SimpleNamespace(
                num_reqs=batch_num_reqs,
                req_ids=[f"req-{i}" for i in range(max_num_reqs)],
                num_computed_tokens_cpu=num_computed_np,
                token_ids_cpu=token_ids_copy,
                token_ids_cpu_tensor=torch.from_numpy(token_ids_copy),
                num_prompt_tokens=np.full(max_num_reqs, 64, dtype=np.int32),
            ),
            _wait_input_staging_fence=lambda: None,
            most_model_len=None,
            num_reqs_max_model_len=max_num_reqs,
            num_reqs_most_model_len=max_num_reqs,
            max_num_reqs=max_num_reqs,
            uses_mrope=False,
            arange_np=np.arange(max_model_len, dtype=np.int32),
            positions_cpu=positions_cpu,
            positions_np=positions_cpu.numpy(),
            input_ids_cpu=torch.full((max_model_len,), -1, dtype=torch.int32),
            query_start_loc_cpu=query_start_loc_cpu,
            query_start_loc_np=query_start_loc_cpu.numpy(),
            seq_lens_cpu=seq_lens_cpu,
            seq_lens_np=seq_lens_cpu.numpy(),
            _check_attention_schedule=lambda *a: None,
            _pcp_enabled=False,
            _mtp_enabled=False,
            device=torch.device("cpu"),
            scheduler_config=SimpleNamespace(async_scheduling=False),
            speculative_config=None,
            _pre_async_results=None,
            _decode_device_cache_key=None,
            _unfenced_h2d_sources=[],
            _registered_h2d_sources=set(),
            _request_distribution_cpu=torch.zeros(3, dtype=torch.int32),
            _has_mamba_state=False,
            mamba_slot_read_offsets=None,
            _mamba_ckpt_window=1,
            _unified_kv_layout=False,
            empty_slot_mappings=None,
            _build_attention_metadata=lambda **kw: ({}, None),
            lora_config=None,
            _prepare_async_token_substitution_indices=lambda *a: (
                np.array([], dtype=np.int32),
                np.array([], dtype=np.int32),
            ),
            _collect_mamba_state_seed_copies=lambda *a: None,
            num_tokens_paddings=[16, 64, 128],
            pcp_size=1,
            dcp_size=1,
        )

    # 1) Single-request slice [start_index : start_index + 1] -> `elif num_reqs == 1:`
    runner_fast = _make_fake_runner(start_index + 1)
    sched_fast = SimpleNamespace(
        total_num_scheduled_tokens=num_scheduled,
        num_scheduled_tokens={f"req-{start_index}": num_scheduled},
    )
    TPUModelRunner._prepare_inputs(
        runner_fast, sched_fast, start_index=start_index, num_decode_reqs=0
    )

    # 2) Two-request slice [start_index : start_index + 2] -> general `else:` path
    runner_gen = _make_fake_runner(start_index + 2)
    sched_gen = SimpleNamespace(
        total_num_scheduled_tokens=num_scheduled + 2,
        num_scheduled_tokens={
            f"req-{start_index}": num_scheduled,
            f"req-{start_index + 1}": 2,
        },
    )
    TPUModelRunner._prepare_inputs(
        runner_gen, sched_gen, start_index=start_index, num_decode_reqs=0
    )

    assert torch.equal(
        runner_fast.input_ids[:num_scheduled],
        runner_gen.input_ids[:num_scheduled],
    )
    assert torch.equal(
        runner_fast.position_ids[:num_scheduled],
        runner_gen.position_ids[:num_scheduled],
    )
    assert int(runner_fast.seq_lens_np[0]) == num_computed + num_scheduled
    assert int(runner_fast.seq_lens_np[0]) == int(runner_gen.seq_lens_np[0])


def test_init_num_reqs_caps_deepseek_v41_v2_vs_rpa(monkeypatch):
    """Verify DeepSeek-V4.1 v2 bypasses PallasAttentionBackend SMEM cap."""
    runner = object.__new__(TPUModelRunner)
    runner.max_model_len = 103424
    runner.most_model_len = 90000
    runner.block_size = 16
    runner.max_num_reqs = 64
    runner.max_num_tokens = 8192
    runner.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["DeepseekV41ForCausalLM"])
    )

    monkeypatch.setenv("TPU_DEEPSEEK_V41_IMPL", "v2")
    runner._init_num_reqs_caps()
    assert runner.num_reqs_max_model_len == 64
    assert runner.num_reqs_most_model_len == 64

    runner.most_model_len = None
    runner.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
    )
    runner._init_num_reqs_caps()
    assert runner.num_reqs_max_model_len == 20
    assert runner.num_reqs_most_model_len is None


def _runner(K: int, block: int, max_reqs: int, budget: int, paddings: list[int]):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        drafter=SimpleNamespace(block_size=block),
        max_num_reqs=max_reqs,
        max_num_tokens=budget,
        num_tokens_paddings=paddings,
    )


def _step_keys(runner, R: int, mixed: bool) -> set[tuple]:
    """The program buckets of a verify step with R decoders (and, with
    ``mixed``, one more request prefilling a token), as the runner keys them."""
    K = runner.speculative_config.num_speculative_tokens
    block = runner.drafter.block_size
    pads = runner.num_tokens_paddings
    max_reqs = runner.max_num_reqs

    def tok_bucket(n: int) -> int:
        return tpu_runner._get_padded_token_len(pads, n) if n <= pads[-1] else pads[-1]

    keys = set()
    if runner.max_num_tokens >= R * (1 + K):
        keys.add(
            (
                "decode",
                tpu_runner._get_padded_num_reqs_with_upper_limit(R, max_reqs),
                tok_bucket(R * (1 + K)),
                tok_bucket(R * block),
            )
        )
    if mixed and max_reqs >= R + 1 and runner.max_num_tokens >= R * (1 + K) + 1:
        keys.add(
            (
                "mixed",
                tpu_runner._get_padded_num_reqs_with_upper_limit(R + 1, max_reqs),
                tok_bucket(R * (1 + K) + 1),
                tok_bucket((R + 1) * block),
            )
        )
    return keys


FLASH = dict(
    K=5, block=5, max_reqs=64, budget=1024, paddings=[16, 32, 64, 128, 256, 512, 1024]
)
AGENTX = dict(K=5, block=5, max_reqs=8, budget=256, paddings=[16, 32, 64, 128, 256])
# 8 decoders x 6 rows = 48 > a 32-token budget: counts above 5 have no step.
TIGHT = dict(K=5, block=5, max_reqs=8, budget=32, paddings=[16, 32])


@pytest.mark.parametrize(
    "cfg", [FLASH, AGENTX, TIGHT], ids=["flash", "agentx", "tight"]
)
@pytest.mark.parametrize("mixed", [False, True])
def test_grid_covers_every_bucket_combination_once(cfg, mixed):
    runner = _runner(**cfg)
    grid = TPUModelRunner._spec_warmup_bucket_grid(runner, mixed=mixed)

    assert grid == sorted(set(grid))
    assert all(1 <= R <= cfg["max_reqs"] for R in grid)
    # Every bucket combination a serving step can take is warmed ...
    covered = set().union(*(_step_keys(runner, R, mixed) for R in grid))
    needed = set().union(
        *(_step_keys(runner, R, mixed) for R in range(1, cfg["max_reqs"] + 1))
    )
    assert covered == needed
    # ... by one count each: every grid entry brings a bucket no earlier one had.
    seen: set[tuple] = set()
    for R in grid:
        keys = _step_keys(runner, R, mixed)
        assert keys - seen, f"count {R} adds no new bucket"
        seen |= keys


@pytest.mark.parametrize("verify", [False, True])
def test_bucketed_drafts_preserve_real_request_offsets_across_chunks(verify):
    runner = object.__new__(TPUModelRunner)
    runner.drafter = SimpleNamespace(bucketed_drafts=True)
    drafts = [torch.full((8, 2), 11), torch.full((4, 2), 22)]
    selected = [torch.tensor([7, 0, 0, 0]), torch.tensor([8, 0])]
    if verify:
        next_tokens = [
            torch.stack([s, torch.full_like(s, -1), torch.full_like(s, -1)], dim=1)
            for s in selected
        ]
        state = SimpleNamespace(
            num_reqs_list=[1, 1],
            spec_decode_metadata_list=[
                SimpleNamespace(
                    draft_lengths=torch.tensor([2, 0, 0, 0]),
                    draft_lengths_cpu=np.array([2]),
                ),
                None,
            ],
        )
        chunks, indices, rejected, counts, deferred = (
            runner._assemble_async_spec_substitution(drafts, next_tokens, state)
        )
        assert deferred is None  # two chunks: computed in this step
    else:
        chunks, indices, rejected, counts = runner._assemble_async_prefill_bootstrap(
            drafts, selected, [1, 1]
        )
    assert indices == {0: 0, 1: 4}
    assert [c.numel() for c in chunks] == [12, 6]
    source = torch.cat(chunks).reshape(-1, 3)
    assert source[indices[0]].tolist() == [7, 11, 11]
    assert source[indices[1]].tolist() == [8, 22, 22]
    assert rejected.tolist() == ([2, 0, 0, 0, 0, 0] if verify else [0] * 6)
    assert counts == ({0: 2} if verify else {0: 0, 1: 0})


def test_lone_verify_chunk_defers_its_next_inputs_to_the_next_step():
    from vllm_torchtpu.runner.tpu_runner_async_output import spec_chunk_next_inputs

    runner = object.__new__(TPUModelRunner)
    runner.drafter = SimpleNamespace(bucketed_drafts=True)
    runner.max_num_reqs = 4
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=2)
    drafts = [torch.full((4, 2), 11)]
    next_tokens = [torch.tensor([[7, 9, -1], [0, -1, -1], [0, -1, -1], [0, -1, -1]])]
    draft_lengths = torch.tensor([2, 0, 0, 0])
    state = SimpleNamespace(
        num_reqs_list=[1],
        spec_decode_metadata_list=[
            SimpleNamespace(
                draft_lengths=draft_lengths, draft_lengths_cpu=np.array([2])
            )
        ],
    )
    chunks, indices, rejected, counts, deferred = (
        runner._assemble_async_spec_substitution(drafts, next_tokens, state)
    )
    assert chunks == [] and rejected is None
    assert indices == {0: 0} and counts == {0: 2}
    src, num_rejected = deferred.compute()
    want_src, want_rejected = spec_chunk_next_inputs(
        next_tokens[0], drafts[0], draft_lengths, 4, None, 4 * 3
    )
    assert torch.equal(src, want_src) and torch.equal(num_rejected, want_rejected)
    assert src.tolist()[:3] == [9, 11, 11]


def test_spec_step_input_pairs_warm_every_previous_and_current_shape(monkeypatch):
    """Every previous-step shape is compiled with every step shape the warmup
    saw, except pairs already compiled; the in-place input ids are copies."""
    previous = {
        rows: (torch.zeros(rows, 3), torch.zeros(rows, 2), torch.zeros(rows))
        + (rows, None, 12)
        for rows in (2, 4)
    }
    # seq_lens, positions, two index tensors, input ids, four index tensors.
    current = {n: tuple(torch.zeros(n) for _ in range(9)) for n in (8, 16)}
    calls = []

    class Program:
        num_specializations = 0

        def compiled_for(self, *args):
            return args[3] == 2 and args[6].shape[0] == 8

        def __call__(self, *args):
            calls.append(args)
            return args

    monkeypatch.setattr(tpu_runner, "_spec_step_inputs", Program())
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    runner = SimpleNamespace(_precompile_timed=lambda name: contextlib.nullcontext())
    TPUModelRunner._warm_spec_step_input_pairs(runner, previous, current)
    assert sorted((a[3], a[6].shape[0]) for a in calls) == [(2, 16), (4, 8), (4, 16)]
    for args in calls:
        assert all(args[10] is not cur[4] for cur in current.values())


@pytest.mark.cpu_test
@pytest.mark.parametrize("raw_tokens", [False, True])
def test_multimodal_model_inputs_keep_raw_token_ids_when_required(raw_tokens):
    input_ids = torch.arange(4)
    embeds = torch.zeros(4, 2)
    runner = SimpleNamespace(
        supports_mm_inputs=True,
        model=SimpleNamespace(
            requires_raw_input_tokens=raw_tokens,
            embed_input_ids=lambda ids, multimodal_embeddings, is_multimodal: embeds,
        ),
    )

    ids, inputs_embeds = TPUModelRunner._get_model_inputs(runner, input_ids, None)

    assert inputs_embeds is embeds
    assert ids is (input_ids if raw_tokens else None)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("max_logprobs", [0, 3])
def test_gather_logprobs_preserves_normalization_precision(dtype, max_logprobs):
    """Covers bf16 and fp32 inputs, large-offset logits, a sampled token outside
    the top-k, and a row with a single finite logit."""
    runner = SimpleNamespace(model_config=SimpleNamespace(max_logprobs=max_logprobs))
    logits = torch.tensor(
        [
            [20, 16, 15, 13, 12],
            [84, 80, 79, 77, 76],
            [20, -float("inf"), -float("inf"), -float("inf"), -float("inf")],
        ],
        dtype=dtype,
    )
    original_logits = logits.clone()
    sampled_tokens = torch.tensor([[0], [4], [0]])

    with torch.compiler.set_stance("force_eager"):
        result = TPUModelRunner.gather_logprobs(runner, logits, sampled_tokens)

    # log(1 + exp(-4) + exp(-5) + exp(-7) + exp(-8)), independently in FP64.
    log_normalizer = 0.02596100830585109
    expected = torch.tensor(
        [
            [-log_normalizer - gap for gap in [0, 4, 5, 7, 8]],
            [-log_normalizer - gap for gap in [0, 4, 5, 7, 8]],
            [0, -float("inf"), -float("inf"), -float("inf"), -float("inf")],
        ],
        dtype=torch.float64,
    )
    assert result.logprobs.dtype == torch.float32
    assert result.logprobs.shape == (3, max_logprobs + 1)
    assert result.logprob_token_ids[:, 0].tolist() == [0, 4, 0]
    assert result.selected_token_ranks.tolist() == [1, 5, 1]
    if max_logprobs:
        assert result.logprob_token_ids[:2, 1:].tolist() == [[0, 1, 2], [0, 1, 2]]
    torch.testing.assert_close(
        result.logprobs.double(),
        expected.gather(-1, result.logprob_token_ids.long()),
        rtol=1e-6,
        atol=1e-5,
    )
    torch.testing.assert_close(logits, original_logits, rtol=0, atol=0)


def test_sample_from_logits_float32_noise_preserves_gumbel_tail():
    """Uniform noise `u` in float32 preserves the upper Gumbel tail above the
    bfloat16 ceiling (-log(-log(1 - 2^-7)) ~= 4.85) when logits are bfloat16."""
    runner = SimpleNamespace()
    sample_fn = TPUModelRunner.sample_from_logits.__wrapped__

    logits = torch.tensor([[6.0, 0.0]], dtype=torch.bfloat16)
    temperatures = torch.tensor([[1.0]], dtype=torch.bfloat16)
    top_k = torch.tensor([[0]], dtype=torch.int32)
    top_p = torch.tensor([[1.0]], dtype=torch.float32)

    # With float32 u = 0.9995, -log(-log(0.9995)) ~= 7.60 > 6.0 + 0.37, so
    # token 1 is sampled. In bfloat16, 1 - eps = 0.9921875 clamps Gumbel noise
    # to <= 4.85, making token 1 impossible to sample.
    u_fp32 = torch.tensor([[0.5, 0.9995]], dtype=torch.float32)
    out_fp32 = sample_fn(runner, logits, temperatures, u_fp32, top_k, top_p)
    assert int(out_fp32.item()) == 1

    u_bf16 = u_fp32.to(torch.bfloat16)
    out_bf16 = sample_fn(runner, logits, temperatures, u_bf16, top_k, top_p)
    assert int(out_bf16.item()) == 0


def test_runner_sampling_paths_draw_float32_uniform_noise(monkeypatch):
    """All TPUModelRunner call sites into sample_from_logits_func must draw
    uniform random noise `u` in float32 even when logits are bfloat16."""
    monkeypatch.setattr(
        torch, "tpu", SimpleNamespace(Event=_FakeTpuEvent), raising=False
    )
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(
        tpu_runner, "has_kv_transfer_group", lambda: False, raising=False
    )

    seen_u_dtypes: list[torch.dtype] = []

    def fake_sample_from_logits(
        logits,
        temperatures,
        u,
        top_k,
        top_p,
        all_greedy=False,
        topk_candidates=0,
    ):
        seen_u_dtypes.append(u.dtype)
        return torch.zeros((logits.shape[0], 1), dtype=torch.int32)

    bf16_logits = torch.zeros((2, 16), dtype=torch.bfloat16)
    sampling_params = (
        torch.ones((2, 1), dtype=torch.bfloat16),
        torch.zeros((2, 1), dtype=torch.int32),
        torch.ones((2, 1), dtype=torch.float32),
    )

    # 1. _precompile_sample_from_logits
    precompile_runner = SimpleNamespace(
        num_reqs_paddings=[2],
        _hidden_states_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        _dummy_logits=lambda n: torch.zeros((n, 16), dtype=torch.bfloat16),
        _topk_candidate_blocks=lambda: 0,
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        sample_from_logits_func=fake_sample_from_logits,
    )
    TPUModelRunner._precompile_sample_from_logits(precompile_runner)
    assert seen_u_dtypes == [torch.float32] * 3
    seen_u_dtypes.clear()

    # 2. _sample_spec_verify_chunk: the fused verify draws its own uniforms
    # (uniform_draws, float32 by construction) from the runner's RNG state
    # and hands back the next state, which the runner keeps.
    state = torch.zeros(4, dtype=torch.int32)
    next_state = torch.ones(4, dtype=torch.int32)
    seen_states: list[torch.Tensor] = []

    def fake_sample_and_verify(*args):
        # The RNG state, then the probabilistic drafter's draft rows (none here).
        *_, rng_state, draft_logits, draft_valid = args
        assert draft_logits is None and draft_valid is None
        seen_states.append(rng_state)
        return torch.zeros((2, 2), dtype=torch.int32), next_state

    spec_runner = SimpleNamespace(
        _build_padded_sampling_params=(
            lambda start, end, logits, padded_num_reqs=None: sampling_params
        ),
        _sampler_topk_candidates=lambda start, end, grammar: 0,
        sample_from_logits_func=fake_sample_from_logits,
        speculative_config=SimpleNamespace(num_speculative_tokens=1),
        _get_verify_rng_state=lambda: state,
        _sampled_draft_rows=lambda md, start, end: (None, None),
    )
    spec_runner.rejection_sampler = SimpleNamespace(
        synthetic_mode=False, sample_and_verify=fake_sample_and_verify
    )
    md = SimpleNamespace(
        bonus_logits_indices=torch.tensor([0, 1], dtype=torch.int32),
        target_logits_indices=torch.tensor([0, 1], dtype=torch.int32),
        draft_token_ids=torch.zeros((2,), dtype=torch.int32),
        draft_lengths=torch.ones((2,), dtype=torch.int32),
        segment_ids=torch.tensor([0, 1], dtype=torch.int32),
        group_indices=torch.tensor([[0], [1]], dtype=torch.int32),
    )
    TPUModelRunner._sample_spec_verify_chunk(
        spec_runner,
        bf16_logits,
        md,
        cur_start_idx=0,
        cur_end_idx=2,
        all_greedy=False,
        grammar_output=None,
        scheduler_output=SimpleNamespace(),
        sampling_generator=None,
    )
    assert seen_states == [state]
    assert spec_runner._verify_rng_state is next_state
    assert seen_u_dtypes == []

    # 3 & 4. sample_tokens (both non-speculative and speculative non-verify chunk)
    for spec_method in (None, "ngram"):
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={"r0": 1, "r1": 1},
            finished_req_ids=set(),
            has_structured_output_requests=False,
        )
        runner = SimpleNamespace(
            execute_model_state=SimpleNamespace(
                scheduler_output=scheduler_output,
                draft_chunks=[],
                logits_list=[bf16_logits],
                num_reqs_list=[2],
                spec_decode_metadata_list=[None],
                mamba_state_indices_list=None,
                pooler_output_list=[],
                top_tokens=False,
            ),
            input_batch=SimpleNamespace(
                max_num_logprobs=None,
                num_reqs=2,
                req_ids=["r0", "r1"],
                req_id_to_index={"r0": 0, "r1": 1},
                all_greedy=False,
                num_tokens_no_spec=[1, 1],
                token_ids_cpu=np.zeros((2, 8), dtype=np.int32),
            ),
            requests={
                "r0": SimpleNamespace(
                    num_computed_tokens=0, num_tokens=1, output_token_ids=[]
                ),
                "r1": SimpleNamespace(
                    num_computed_tokens=0, num_tokens=1, output_token_ids=[]
                ),
            },
            speculative_config=(
                None
                if spec_method is None
                else SimpleNamespace(method=spec_method, num_speculative_tokens=1)
            ),
            scheduler_config=SimpleNamespace(async_scheduling=False),
            _is_async_drafter=False,
            is_pooling_model=False,
            drafter=SimpleNamespace(),
            spec_decode_manager=SimpleNamespace(
                propose_draft_token_ids=lambda **kw: None
            ),
            _get_sampling_generator=lambda: None,
            _build_padded_sampling_params=lambda start, end, logits: sampling_params,
            _sampler_topk_candidates=lambda start, end, grammar: 0,
            sample_from_logits_func=fake_sample_from_logits,
            _update_mamba_slot_read_offsets=lambda *_args: None,
            _update_num_xla_graphs=lambda *_args: None,
            _stage_timing=MagicMock(),
        )
        runner._stage_timing.take_samples.return_value = ([], [])
        for name in ("maybe_wait_for_kv_save", "get_finished_kv_transfers"):
            setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))

        TPUModelRunner.sample_tokens(runner, None)

    assert seen_u_dtypes == [torch.float32, torch.float32]


def test_padded_sampling_params_reuse_the_last_upload():
    temps = torch.tensor([0.7, 1.0, 0.0])
    runner = SimpleNamespace(
        vocab_size=100,
        input_batch=SimpleNamespace(
            temperature_cpu_tensor=temps,
            top_k_cpu_tensor=torch.tensor([5, 100, 0], dtype=torch.int32),
            top_p_cpu_tensor=torch.tensor([0.9, 1.0, 1.0]),
        ),
        _padded_sampling_params={},
    )
    logits = torch.zeros(4, 8)
    build = TPUModelRunner._build_padded_sampling_params

    first = build(runner, 0, 3, logits)
    assert first[0].view(-1).tolist() == pytest.approx([0.7, 1.0, 0.0, 1.0])
    assert first[1].view(-1).tolist() == [5, 0, 0, 0]
    assert all(a is b for a, b in zip(build(runner, 0, 3, logits), first))

    temps[0] = 0.5
    changed = build(runner, 0, 3, logits)
    assert changed[0] is not first[0]
    assert changed[0].view(-1).tolist() == pytest.approx([0.5, 1.0, 0.0, 1.0])

    # Fewer active rows under the same padding: a miss, re-padded.
    fewer = build(runner, 0, 2, logits)
    assert fewer[0] is not changed[0]
    assert fewer[0].view(-1).tolist() == pytest.approx([0.5, 1.0, 1.0, 1.0])
    assert fewer[1].view(-1).tolist() == [5, 0, 0, 0]


@pytest.mark.parametrize(
    "top_k, top_p, padded_top_k",
    [
        ([100, 0], [1.0, 1.0], None),
        ([5, 0], [1.0, 1.0], [5, 0, 0, 0]),
        ([0, 100], [1.0, 0.9], [0, 0, 0, 0]),
    ],
)
def test_padded_sampling_params_skip_filters_no_row_uses(top_k, top_p, padded_top_k):
    """top-k >= vocab and top-p == 1 filter nothing; when no active row filters,
    both come back None so the samplers skip their searches."""
    runner = SimpleNamespace(
        vocab_size=100,
        input_batch=SimpleNamespace(
            temperature_cpu_tensor=torch.ones(2),
            top_k_cpu_tensor=torch.tensor(top_k, dtype=torch.int32),
            top_p_cpu_tensor=torch.tensor(top_p),
        ),
        _padded_sampling_params={},
    )
    _, k, p = TPUModelRunner._build_padded_sampling_params(
        runner, 0, 2, torch.zeros(4, 8)
    )
    if padded_top_k is None:
        assert k is None and p is None
    else:
        assert k.view(-1).tolist() == padded_top_k
        assert p.view(-1).tolist() == pytest.approx(top_p + [1.0, 1.0])


def test_upload_unchanged_reuses_the_device_copy_until_values_change():
    from vllm_torchtpu.runner.tpu_runner import _upload_unchanged

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
    )
    values = np.array([0, 6, 12], dtype=np.int32)
    first = _upload_unchanged(runner, "qsl", values)
    # The host buffer is rewritten in place each step; the cache owns a copy.
    values[:] = [0, 6, 12]
    assert _upload_unchanged(runner, "qsl", values) is first
    values[2] = 13
    changed = _upload_unchanged(runner, "qsl", values)
    assert changed is not first
    assert first.tolist() == [0, 6, 12] and changed.tolist() == [0, 6, 13]
    # Same values under another dtype or slot are uploaded on their own.
    as_int64 = _upload_unchanged(runner, "qsl", values.astype(np.int64))
    assert as_int64 is not changed and as_int64.dtype == torch.int64
    assert _upload_unchanged(runner, "other", values) is not changed
    # Every upload's private host copy stays alive until the staging fence.
    assert len(runner._unfenced_h2d_sources) == 4


def test_spec_verify_takes_the_fused_programs_verified_tokens():
    """Rows the fused decode program already verified skip the verify program
    and hand on its draw state."""
    runner = SimpleNamespace(
        rejection_sampler=MagicMock(synthetic_mode=True),
        _verify_rng_state=None,
    )
    selected, state = torch.zeros(8, 6), torch.ones(4)
    out = TPUModelRunner._sample_spec_verify_chunk(
        runner,
        RowTokenIds(torch.zeros(16), (selected, state)),
        SimpleNamespace(),
        None,
        None,
        0,
        2,
        False,
        None,
    )
    assert out is selected and runner._verify_rng_state is state
    runner.rejection_sampler.synthetic_from_head_ids.assert_not_called()
