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
import dataclasses
import inspect
import weakref
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch
from runner_input_test_utils import _FakeTpuEvent, _make_runner, attention_layer_mock
from runner_output_test_utils import (
    _assert_same_logprobs_lists,
    _blocking_logprobs_lists,
    _sample_tokens_runner,
)
from vllm.config import (
    CacheConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer import kv_transfer_state
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from tests.scheduler_test_utils import (
    _GLM4_MOE_MTP,
    _build_real_scheduler,
    _local_model_config,
    _make_real_request,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector_stats import (
    TpuKVConnectorStats,
)
from vllm_torchtpu.kernels.mla import dispatch as mla_dispatch
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasMLAttentionBackend,
)
from vllm_torchtpu.layers.adapter.sample.distributed_sampling import (
    MAX_DISTRIBUTED_TOPK,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    apply_top_k_top_p,
    random_sampler_variants,
    topk_candidate_blocks,
)
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionMetadataBuilderContext,
    _noop_release,
    stage_h2d_upload,
    zeros_h2d_source,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner import spec_warmup, tpu_runner
from vllm_torchtpu.runner import utils as runner_utils_module
from vllm_torchtpu.runner.candidate_sampling import NARROW_MAX_TOPK
from vllm_torchtpu.runner.model_adapters import ModelHooks
from vllm_torchtpu.runner.prefill_only_padding import strip_prefill_only_padding
from vllm_torchtpu.runner.speculative_decoding_manager import (
    SpeculativeDecodingManager,
    skipped_draft_token_id,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner, _dflash_proposer_cls
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncPreResults,
    AsyncTPUModelRunnerOutput,
)
from vllm_torchtpu.runner.vllm_v1.spec_decode.ngram_proposer import NgramProposer
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner
from vllm_torchtpu.spec_decode import proposer_registry
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dflash2 import DFlash2Proposer
from vllm_torchtpu.spec_decode.dspark import DSparkProposer
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer


def _warmup_requests():
    return defaultdict(lambda: SimpleNamespace(output_token_ids=[]))


@pytest.mark.parametrize("pp_is_last", [True, False])
def test_idle_dp_rank_encodes_before_decoder_pairing(pp_is_last):
    """Encoder, target forwards, the prompt-logprob logits calls (on the last
    pipeline stage only), then draft forwards: the order busy engines run them
    in."""
    order = []
    runner = SimpleNamespace(
        _is_dspark_pd_producer=False,
        _execute_dp_mm_encoder=lambda: order.append("encoder"),
        _run_dp_dummy_chunk=lambda bucket: order.append(("decoder", bucket)),
        speculative_config=SimpleNamespace(use_eagle=lambda: True),
        _is_async_drafter=True,
        _async_drafter=SimpleNamespace(
            run_dp_dummy_draft=lambda chunks: order.append(("draft", chunks))
        ),
        _dp_prompt_logprob_calls=lambda bucket, chunks: 3,
        _dp_prompt_logprob_dummies=lambda n, bucket: order.append(("logits", n)),
        _pp_is_last=pp_is_last,
    )
    TPUModelRunner._run_dp_idle_pairing(runner, 8, 2)
    assert runner._dp_target_bucket == 8
    logits = [("logits", 3)] if pp_is_last else []
    assert order == ["encoder", ("decoder", 8), ("decoder", 8), *logits, ("draft", 2)]


@pytest.mark.parametrize("dcp_size,expected_blocks", [(1, 65), (8, 9)])
def test_spec_warmup_request_counts_blocks_in_block_table_units(
    dcp_size, expected_blocks
):
    spec = FullAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp_size)
    )
    captured = []
    runner = SimpleNamespace(
        max_model_len=40960,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        kv_cache_config=SimpleNamespace(
            num_blocks=4096, kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]
        ),
        vllm_config=config,
        execute_model=lambda so: captured.append(so),
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda rids: True,
        requests=_warmup_requests(),
    )

    assert TPUModelRunner._warmup_one_spec_request(runner, 8192, idx=0)

    (block_ids,) = captured[0].scheduled_new_reqs[0].block_ids
    # Five decode steps of 1 + K tokens follow the 8192-token prefill, so the
    # request reaches position 8200; a row of the DCP8 block table covers
    # 40960 tokens in 40 entries of 1024, and the ids must fit that row.
    assert block_ids == list(range(1, 1 + expected_blocks))
    assert len(block_ids) <= spec.max_num_blocks_per_req(config, 40960)


def test_spec_warmup_request_verifies_k_drafts_under_dynamic_schedule():
    """Each warmup decode step verifies the K drafts the step before proposed,
    also when a dynamic speculative decoding schedule cuts host drafts."""
    spec = FullAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    drafter = MagicMock(spec=Eagle3Proposer)
    drafter.propose.return_value = [[7, 8, 9]]
    captured = []
    runner = SimpleNamespace(
        max_model_len=4096,
        speculative_config=SimpleNamespace(
            method="eagle3",
            num_speculative_tokens=3,
            uses_dynamic_speculative_decoding=lambda: True,
        ),
        kv_cache_config=SimpleNamespace(
            num_blocks=64, kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
        input_batch=SimpleNamespace(num_reqs=1, req_ids=["__spec_warmup_0__"]),
        _is_async_drafter=True,
        _async_drafter=drafter,
        execute_model=lambda so: captured.append(so),
        _warmup_spec_decode_cleanup=lambda rids: True,
        requests=_warmup_requests(),
    )
    manager = SpeculativeDecodingManager(runner)
    runner.sample_tokens = lambda _: manager.propose_draft_token_ids(
        sampled_token_ids=None,
        scheduler_output=captured[-1],
        next_tokens_per_chunk=[None],
    )
    runner.take_draft_token_ids = manager.take_draft_token_ids

    assert TPUModelRunner._warmup_one_spec_request(runner, 128, idx=0)

    decode_steps = captured[1:]
    assert decode_steps
    for so in decode_steps:
        assert so.scheduled_spec_decode_tokens == {"__spec_warmup_0__": [7, 8, 9]}


class _BlockTables(list):
    """A list of block tables with `MultiGroupBlockTable.block_tables`."""

    @property
    def block_tables(self):
        return self


def test_spec_warmup_request_gives_groups_disjoint_blocks():
    """In a unified pool a block id is one pool page for every kv-cache group;
    the warmup request's groups (block sizes 1024, 512, 1024) must not share
    pages, as serving's block pool never does."""
    main = FullAttentionSpec(
        block_size=1024, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    other = FullAttentionSpec(
        block_size=512, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1)
    )
    captured = []
    runner = SimpleNamespace(
        max_model_len=262144,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        kv_cache_config=SimpleNamespace(
            num_blocks=122418,
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=spec) for spec in (main, other, main)
            ],
        ),
        vllm_config=config,
        execute_model=lambda so: captured.append(so),
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda rids: True,
        requests=_warmup_requests(),
    )

    assert TPUModelRunner._warmup_one_spec_request(runner, 4096, idx=0)

    groups = captured[0].scheduled_new_reqs[0].block_ids
    # 4096 + 5 verify steps of 4 tokens reach position 4120.
    assert [len(ids) for ids in groups] == [5, 9, 5]
    flat = [i for ids in groups for i in ids]
    assert len(set(flat)) == len(flat) and min(flat) == 1
    assert max(flat) < runner.kv_cache_config.num_blocks
    # Later decode steps reuse the request's blocks; none adds new ones.
    assert all(not s.scheduled_new_reqs for s in captured[1:])


def test_spec_warmup_block_ids_lay_groups_back_to_back():
    assert spec_warmup.spec_warmup_block_ids([2, 3, 1], 7) == (
        [7, 8],
        [9, 10, 11],
        [12],
    )


def _smem_runner(dcp_size=8, kernel_page_size=384, most_model_len=65536):
    spec = FullAttentionSpec(
        block_size=384, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp_size),
        compilation_config=SimpleNamespace(
            static_forward_context={"attn.0": attention_layer_mock()}
        ),
    )
    split = 384 // kernel_page_size
    pages = spec.max_num_blocks_per_req(config, 1048576) * split
    table = SimpleNamespace(
        block_size=384,
        max_num_blocks_per_req=pages,
        blocks_per_kv_block=split,
        get_cpu_tensor=lambda: torch.zeros((64, pages), dtype=torch.int32),
    )
    runner = SimpleNamespace(
        max_model_len=1048576,
        max_num_reqs=64,
        max_num_local_reqs=64,
        max_num_tokens=256,
        block_size=384,
        max_num_blocks_per_req=pages,
        most_model_len=most_model_len,
        input_batch=SimpleNamespace(block_table=_BlockTables([table])),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=spec, layer_names=["attn.0"])
            ]
        ),
        vllm_config=config,
        _attention_capacity={"stale": object()},
        _decode_device_cache_key=("stale",),
        _attention_kernel_block_size=kernel_page_size,
        _attention_kv_cache_group_id=0,
    )
    runner._refresh_smem_request_caps = (
        TPUModelRunner._refresh_smem_request_caps.__get__(runner)
    )
    return runner


@pytest.mark.parametrize(
    "dcp_size,kernel_page_size,expected_cap,expected_pages,most_pages",
    [(1, 384, 47, 2731, 171), (8, 384, 64, 342, 22), (8, 16, 15, 8208, 528)],
)
@pytest.mark.parametrize(
    "uniform_group,kernel_sized_builder",
    [(False, False), (False, True), (True, False)],
)
def test_smem_caps_match_metadata_and_schedule_geometry(
    dcp_size,
    kernel_page_size,
    expected_cap,
    expected_pages,
    most_pages,
    uniform_group,
    kernel_sized_builder,
):
    runner = _smem_runner(dcp_size, kernel_page_size)
    if uniform_group:
        group = runner.kv_cache_config.kv_cache_groups[0]
        group.kv_cache_spec = UniformTypeKVCacheSpecs(
            block_size=384, kv_cache_specs={"attn.0": group.kv_cache_spec}
        )
    runner._refresh_smem_request_caps()
    assert runner.num_reqs_max_model_len == expected_cap
    assert runner.num_reqs_most_model_len == 64
    assert runner.num_blocks_per_most_len_req == most_pages
    assert runner._attention_capacity == {}
    assert runner._decode_device_cache_key is None

    builder_spec = runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec
    if kernel_sized_builder:
        builder_spec = builder_spec.copy_with_new_block_size(kernel_page_size)
    builder = AttentionMetadataBuilder(
        builder_spec,
        ["attn.0"],
        runner.vllm_config,
        torch.device("cpu"),
        runner,
        0,
    )
    for use_max, pages in [(True, expected_pages), (False, most_pages)]:
        _, metadata_pages = builder._block_table_geometry(use_max, mamba_ckpt_window=1)
        assert metadata_pages == pages
        seqs, schedule_pages, page_size = TPUModelRunner._attention_kernel_shapes(
            runner, use_max
        )
        assert schedule_pages == metadata_pages
        assert page_size == kernel_page_size
        assert seqs == (expected_cap if use_max else 64)


def test_smem_caps_follow_widest_attention_group():
    runner = _smem_runner()
    runner.input_batch.block_table.extend(
        [
            SimpleNamespace(max_num_blocks_per_req=4096),
            SimpleNamespace(max_num_blocks_per_req=100000),
        ]
    )
    runner.kv_cache_config.kv_cache_groups.extend(
        [
            SimpleNamespace(
                kv_cache_spec=runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec,
                layer_names=["attn.0"],
            ),
            SimpleNamespace(
                kv_cache_spec=MambaSpec(
                    block_size=384, shapes=((1, 128),), dtypes=(torch.float32,)
                )
            ),
        ]
    )
    runner._refresh_smem_request_caps()
    assert runner.num_reqs_max_model_len == 32


def test_smem_caps_skip_groups_whose_backend_opts_out(monkeypatch):
    class _NoRpaSmemBackend:
        uses_rpa_smem_page_table = False

    assert PallasAttentionBackend.uses_rpa_smem_page_table is True
    assert PallasMLAttentionBackend.uses_rpa_smem_page_table is True

    logged: list[tuple[object, ...]] = []
    orig_info_once = tpu_runner.logger.info_once

    def _spy_info_once(msg, *args, **kwargs):
        orig_info_once(msg, *args, **kwargs)
        logged.append((msg, *args))

    monkeypatch.setattr(tpu_runner.logger, "info_once", _spy_info_once)

    # 1. All attention groups opt out -> uncapped by SMEM page-table budget.
    # With kernel_page_size=16, the table width is 4104 (SMEM cap 31 < 64),
    # whereas the fallback cdiv(65536, 384) is 171, so both all_opted_out
    # and target_groups are exercised.
    runner = _smem_runner(dcp_size=1, kernel_page_size=16, most_model_len=65536)
    runner.kv_cache_config.kv_cache_groups[0].layer_names = ["attn.0"]
    runner.vllm_config.compilation_config = SimpleNamespace(
        static_forward_context={"attn.0": attention_layer_mock(_NoRpaSmemBackend)}
    )
    runner._refresh_smem_request_caps()
    assert runner.num_reqs_max_model_len == 64
    assert runner.num_reqs_most_model_len == 64
    assert runner.num_blocks_per_most_len_req == 4104
    assert runner._attention_capacity == {}
    assert runner._decode_device_cache_key is None
    assert len(logged) == 1
    assert logged[0][1:] == ((0,), 64, 64)

    # 2. Mixed groups (e.g., opt-out target + RPA drafter) -> cap only from RPA group.
    # Opted-out target uses kernel_page_size=16 (most_model_len width 4104,
    # SMEM cap 31 < 64), while the RPA drafter uses block_size=384 with split=1
    # (most_model_len width 171, uncapped at 64) and max_num_blocks_per_req=4096.
    runner_mixed = _smem_runner(dcp_size=1, kernel_page_size=16, most_model_len=65536)
    runner_mixed.input_batch.block_table[0] = SimpleNamespace(
        block_size=384,
        max_num_blocks_per_req=8192,
        blocks_per_kv_block=24,
    )
    runner_mixed.input_batch.block_table.append(
        SimpleNamespace(
            block_size=384,
            max_num_blocks_per_req=4096,
            blocks_per_kv_block=1,
        )
    )
    draft_spec = FullAttentionSpec(
        block_size=384, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    runner_mixed.kv_cache_config.kv_cache_groups[0].layer_names = ["target.0"]
    runner_mixed.kv_cache_config.kv_cache_groups.append(
        SimpleNamespace(kv_cache_spec=draft_spec, layer_names=["draft.0"])
    )
    runner_mixed.vllm_config.compilation_config = SimpleNamespace(
        static_forward_context={
            "target.0": attention_layer_mock(_NoRpaSmemBackend),
            "draft.0": attention_layer_mock(PallasAttentionBackend),
        }
    )
    runner_mixed._refresh_smem_request_caps()
    expected_mixed_cap = PallasAttentionBackend.get_max_num_seqs_for_pages(4096)
    assert runner_mixed.num_reqs_max_model_len == expected_mixed_cap
    assert runner_mixed.num_reqs_most_model_len == 64
    assert runner_mixed.num_blocks_per_most_len_req == 171
    assert len(logged) == 2
    assert logged[1][1:] == ((0,), expected_mixed_cap, 64)

    # 3. Single group mixing opt-out and RPA layers stays conservatively capped.
    runner_partial = _smem_runner(dcp_size=1, kernel_page_size=384, most_model_len=None)
    runner_partial.kv_cache_config.kv_cache_groups[0].layer_names = [
        "attn.0",
        "attn.1",
    ]
    runner_partial.vllm_config.compilation_config = SimpleNamespace(
        static_forward_context={
            "attn.0": attention_layer_mock(_NoRpaSmemBackend),
            "attn.1": attention_layer_mock(PallasAttentionBackend),
        }
    )
    runner_partial._refresh_smem_request_caps()
    assert runner_partial.num_reqs_max_model_len == 47
    assert len(logged) == 2


def test_smem_caps_refresh_after_placeholder_table_rebuild(monkeypatch):
    runner = _smem_runner(most_model_len=None)
    final_table = runner.input_batch.block_table[0]
    runner.input_batch.block_table[0] = SimpleNamespace(
        block_size=384, max_num_blocks_per_req=2731
    )
    runner.max_num_blocks_per_req = 2731
    runner.block_table_cpu = torch.zeros((64, 2731), dtype=torch.int32)
    runner._refresh_smem_request_caps()
    assert runner.num_reqs_max_model_len == 47

    def rebuild(_self, _config):
        runner.input_batch.block_table[0] = final_table

    monkeypatch.setattr(GPUModelRunner, "may_reinitialize_input_batch", rebuild)
    # super() requires a TPUModelRunner instance, but no device initialization.
    real_runner = object.__new__(TPUModelRunner)
    real_runner.__dict__.update(runner.__dict__)
    real_runner._refresh_smem_request_caps = (
        TPUModelRunner._refresh_smem_request_caps.__get__(real_runner)
    )
    TPUModelRunner.may_reinitialize_input_batch(
        real_runner, runner.kv_cache_config, [384]
    )
    assert real_runner.num_reqs_max_model_len == 64
    assert real_runner.max_num_blocks_per_req == 342
    assert real_runner.block_table_cpu.shape == (64, 342)
    assert real_runner.num_reqs_most_model_len is None


def test_smem_caps_refresh_after_backend_block_size_update():
    runner = SimpleNamespace(
        max_model_len=32768,
        max_num_reqs=256,
        max_num_local_reqs=256,
        max_num_tokens=8192,
        block_size=16,
        max_num_blocks_per_req=2048,
        most_model_len=16384,
        num_blocks_per_most_len_req=1024,
        num_reqs_max_model_len=64,
        num_reqs_most_model_len=128,
        cache_config=SimpleNamespace(block_size=264),
        kv_cache_config=None,
        _attention_capacity={"stale": object()},
        _decode_device_cache_key=("stale",),
    )
    runner._refresh_smem_request_caps = (
        TPUModelRunner._refresh_smem_request_caps.__get__(runner)
    )
    runner._refresh_smem_request_caps()
    assert runner.block_size == 264
    assert runner.max_num_blocks_per_req == 125
    assert runner.num_reqs_max_model_len == 256
    assert runner.num_blocks_per_most_len_req == 63
    assert runner.num_reqs_most_model_len == 256
    assert runner._attention_capacity == {}
    assert runner._decode_device_cache_key is None


def test_smem_caps_refresh_keeps_block_table_width_when_block_size_unchanged():
    """With no final cache groups yet and an unchanged block size, the refresh
    must keep `max_num_blocks_per_req` as synced from the placeholder block
    table in `__init__` (which may be wider than `cdiv(max_model_len,
    block_size)`), not re-derive it."""
    runner = SimpleNamespace(
        max_model_len=1000,
        max_num_reqs=256,
        max_num_local_reqs=256,
        max_num_tokens=8192,
        block_size=16,
        max_num_blocks_per_req=64,  # placeholder table width, > cdiv(1000, 16)
        most_model_len=None,
        num_blocks_per_most_len_req=None,
        num_reqs_max_model_len=0,
        num_reqs_most_model_len=None,
        cache_config=SimpleNamespace(block_size=16),
        kv_cache_config=None,
        _attention_capacity={},
        _decode_device_cache_key=None,
    )
    TPUModelRunner._refresh_smem_request_caps(runner)
    assert runner.block_size == 16
    assert runner.max_num_blocks_per_req == 64
    assert runner.num_reqs_max_model_len == min(
        PallasAttentionBackend.get_max_num_seqs_for_pages(64), 256, 8192
    )


def test_smem_caps_refresh_keeps_block_size_until_platform_finalizes_it():
    """`cache_config.block_size` is unset until the platform picks one (and
    lightweight harnesses omit it); the runner must keep its own value."""
    runner = SimpleNamespace(
        max_model_len=32768,
        max_num_reqs=256,
        max_num_local_reqs=256,
        max_num_tokens=8192,
        block_size=384,
        max_num_blocks_per_req=86,
        most_model_len=None,
        num_blocks_per_most_len_req=None,
        num_reqs_max_model_len=0,
        num_reqs_most_model_len=None,
        cache_config=SimpleNamespace(block_size=None),
        kv_cache_config=None,
        _attention_capacity={},
        _decode_device_cache_key=None,
    )
    TPUModelRunner._refresh_smem_request_caps(runner)
    assert runner.block_size == 384
    assert runner.max_num_blocks_per_req == 86


def test_may_reinitialize_input_batch_requires_kernel_block_sizes():
    # Without them, split groups would hand manager block ids to the kernels.
    runner = object.__new__(TPUModelRunner)
    with pytest.raises(ValueError, match="kernel_block_sizes is required"):
        TPUModelRunner.may_reinitialize_input_batch(runner, SimpleNamespace())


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
def test_mtp_prefill_warmup_retries_once(outcomes, raises_after_retry):
    attempts = MagicMock(side_effect=outcomes)
    runner = SimpleNamespace(
        enforce_eager=False,
        speculative_config=object(),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        input_batch=SimpleNamespace(num_reqs=0),
        num_tokens_paddings=[4096],
        max_model_len=262144,
        num_xla_graphs=7,
        _precompile_timed=lambda _label: contextlib.nullcontext(),
        _pp_warmup_barrier=lambda _what="hand-off warmup": None,
        _warmup_one_mtp_prefill=attempts,
    )

    expectation = (
        pytest.raises(
            RuntimeError, match="MTP prefill warmup failed at P=4096 after retry"
        )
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
        TPUModelRunner._warmup_mtp_prefill(runner)

    assert attempts.call_args_list == [
        ((4096,), {"quiet": True}),
        ((4096,), {}),
    ]


@pytest.mark.parametrize("succeeds", [True, False])
def test_mtp_prefill_warmup_on_a_pipeline_runs_once_on_every_stage(succeeds):
    # Every stage runs the synthetic prefill through the hand-off in step,
    # so a stage never retries on its own.
    attempts = MagicMock(return_value=succeeds)
    runner = SimpleNamespace(
        enforce_eager=False,
        speculative_config=object(),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=4, prefill_context_parallel_size=1
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        input_batch=SimpleNamespace(num_reqs=0),
        num_tokens_paddings=[4096],
        max_model_len=262144,
        num_xla_graphs=7,
        _precompile_timed=lambda _label: contextlib.nullcontext(),
        _pp_warmup_barrier=lambda _what="hand-off warmup": None,
        _warmup_one_mtp_prefill=attempts,
    )
    expectation = (
        contextlib.nullcontext()
        if succeeds
        else pytest.raises(RuntimeError, match="MTP prefill warmup failed")
    )
    with (
        patch.object(
            tpu_runner,
            "_suspend_kv_transfer_group",
            return_value=contextlib.nullcontext(),
        ),
        expectation,
    ):
        TPUModelRunner._warmup_mtp_prefill(runner)

    assert attempts.call_args_list == [((4096,), {})]


def test_mtp_prefill_warmup_fills_every_bucket():
    # Buckets are per rank: a PCP8 prompt of 8 x 512 tokens pads to 512 per
    # rank. Prompts above one scheduler step collapse onto its size.
    attempts = MagicMock(return_value=True)
    runner = SimpleNamespace(
        enforce_eager=False,
        speculative_config=object(),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=4, prefill_context_parallel_size=8
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32768),
        input_batch=SimpleNamespace(num_reqs=0),
        num_tokens_paddings=[512, 1024, 1536, 2048, 4096, 8192],
        max_model_len=262144,
        num_xla_graphs=7,
        _precompile_timed=lambda _label: contextlib.nullcontext(),
        _pp_warmup_barrier=lambda _what="hand-off warmup": None,
        _warmup_one_mtp_prefill=attempts,
    )
    with patch.object(
        tpu_runner, "_suspend_kv_transfer_group", return_value=contextlib.nullcontext()
    ):
        TPUModelRunner._warmup_mtp_prefill(runner)

    assert attempts.call_args_list == [
        ((4096,), {}),
        ((8192,), {}),
        ((12288,), {}),
        ((16384,), {}),
        ((32768,), {}),
    ]


@pytest.mark.parametrize("bucketed", [False, True])
@pytest.mark.parametrize("candidates", [False, True])
@pytest.mark.parametrize("async_scheduling", [True, False])
def test_spec_decode_warmup_sweeps_batches_at_the_shortest_and_longest_prompt(
    async_scheduling, candidates, bucketed
):
    """Every request size and prompt bucket runs greedy and non-greedy
    requests and, with a candidate head, non-greedy requests at each
    candidate width's top_k cap (NARROW_MAX_TOPK, MAX_DISTRIBUTED_TOPK). A
    bucketed-draft proposer runs its bucket grid's request counts at the
    shortest prompt."""
    one = MagicMock(return_value=True)
    batch = MagicMock()
    runner = SimpleNamespace(
        enforce_eager=False,
        _is_async_drafter=True,
        _candidate_head=object() if candidates else None,
        input_batch=SimpleNamespace(num_reqs=0),
        num_tokens_paddings=[16, 32, 64, 128, 4096, 8192, 16384],
        num_reqs_paddings=[1, 8, 16, 32],
        max_model_len=8192,
        scheduler_config=SimpleNamespace(
            max_num_seqs=32, async_scheduling=async_scheduling
        ),
        num_xla_graphs=3,
        _precompile_timed=lambda _label: contextlib.nullcontext(),
        _warmup_one_spec_request=one,
        _warmup_spec_batch=batch,
    )
    if bucketed:
        # A drafter with bucketed drafts (DFlash).
        runner.drafter = SimpleNamespace(bucketed_drafts=True)
        runner._spec_warmup_bucket_grid = lambda mixed: [2, 5]
    plan = {0: [], 2: [[3]], 5: []}
    with (
        patch.object(tpu_runner.envs, "SPEC_WARMUP", True),
        patch.object(
            tpu_runner,
            "_suspend_kv_transfer_group",
            return_value=contextlib.nullcontext(),
        ),
        patch.object(spec_warmup, "spec_warmup_mixed_plan", return_value=plan),
    ):
        TPUModelRunner._warmup_spec_decode(runner)

    arms = [{"greedy": True}, {"greedy": False}]
    if candidates:
        arms += [
            {"greedy": False, "top_k": NARROW_MAX_TOPK},
            {"greedy": False, "top_k": MAX_DISTRIBUTED_TOPK},
        ]
    # One request per prompt bucket within max_model_len and sampling arm.
    assert [(c.args[0], c.kwargs) for c in one.call_args_list] == [
        (P, {"quiet": True, "idx": i, **arm})
        for i, P in enumerate((16, 32, 64, 128, 4096, 8192))
        for arm in arms
    ]
    if bucketed:
        # A short decode run with mixed steps per bucket-grid request count,
        # each count with its planned extra steps.
        assert batch.call_args_list == [
            ((R, 16), {"short": True, "mixed": True, "extra": plan[R], **arm})
            for R in (2, 5)
            for arm in arms
        ]
        return
    # Every request count (async) or the request paddings (sync) at the
    # shortest prompt bucket, then the paddings at the longest one, nr > 1.
    counts = range(2, 33) if async_scheduling else (8, 16, 32)
    assert batch.call_args_list == [((R, 16), arm) for R in counts for arm in arms] + [
        ((R, 8192), arm) for R in (8, 16, 32) for arm in arms
    ]


@pytest.mark.parametrize("candidates", [False, True])
def test_adaptive_verification_warmup_runs_every_sampling_arm(candidates):
    """Each forced (requests, drafts) budget runs greedy and non-greedy
    requests and, with a candidate head, non-greedy requests at each
    candidate width's top_k cap (NARROW_MAX_TOPK, MAX_DISTRIBUTED_TOPK)."""
    manager = SimpleNamespace(forced_budget=None)
    budgets = []
    batch = MagicMock(
        side_effect=lambda *_args, **_kwargs: budgets.append(manager.forced_budget)
    )
    runner = SimpleNamespace(
        _adaptive_verification=manager,
        _candidate_head=object() if candidates else None,
        num_tokens_paddings=[16, 32],
        num_xla_graphs=3,
        _precompile_timed=lambda _label: contextlib.nullcontext(),
        _warmup_spec_batch=batch,
    )
    plan = [(2, 1), (4, 3)]
    with (
        patch.object(tpu_runner.envs, "SPEC_WARMUP", True),
        patch.object(
            tpu_runner,
            "_suspend_kv_transfer_group",
            return_value=contextlib.nullcontext(),
        ),
    ):
        spec_warmup.warmup_adaptive_verification(runner, plan)

    arms = [{"greedy": True}, {"greedy": False}]
    if candidates:
        arms += [
            {"greedy": False, "top_k": NARROW_MAX_TOPK},
            {"greedy": False, "top_k": MAX_DISTRIBUTED_TOPK},
        ]
    assert batch.call_args_list == [
        ((R, 16), {"short": True, **arm}) for R, _ in plan for arm in arms
    ]
    assert budgets == [budget for _, budget in plan for _ in arms]
    assert manager.forced_budget is None


def _runner(K: int, block: int, max_seqs: int, budget: int, paddings: list[int]):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        drafter=SimpleNamespace(block_size=block),
        scheduler_config=SimpleNamespace(max_num_seqs=max_seqs),
        # As in TPUModelRunner.__init__: raised to MIN_NUM_SEQS for padding.
        max_num_reqs=max(max_seqs, tpu_runner.MIN_NUM_SEQS),
        max_num_tokens=budget,
        num_tokens_paddings=paddings,
    )


def _step_keys(runner, R: int, mixed: bool) -> set[tuple]:
    """The program buckets of a verify step with R decoders (and, with
    ``mixed``, one more request prefilling a token), as the runner keys them."""
    K = runner.speculative_config.num_speculative_tokens
    block = runner.drafter.block_size
    pads = runner.num_tokens_paddings
    max_seqs = runner.scheduler_config.max_num_seqs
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
    if mixed and max_seqs >= R + 1 and runner.max_num_tokens >= R * (1 + K) + 1:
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
    K=5, block=5, max_seqs=64, budget=1024, paddings=[16, 32, 64, 128, 256, 512, 1024]
)
AGENTX = dict(K=5, block=5, max_seqs=8, budget=256, paddings=[16, 32, 64, 128, 256])
# 8 decoders x 6 rows = 48 > a 32-token budget: counts above 5 have no step.
TIGHT = dict(K=5, block=5, max_seqs=8, budget=32, paddings=[16, 32])
# The nightly DSpark bs4 engine: max_num_seqs sits below MIN_NUM_SEQS, so the
# runner's padded request bound (8) is above any count a step can hold.
DSPARK_BS4 = dict(K=7, block=7, max_seqs=4, budget=256, paddings=[16, 32, 64, 128, 256])


@pytest.mark.parametrize(
    "cfg",
    [FLASH, AGENTX, TIGHT, DSPARK_BS4],
    ids=["flash", "agentx", "tight", "dspark-bs4"],
)
@pytest.mark.parametrize("mixed", [False, True])
def test_grid_covers_every_bucket_combination_once(cfg, mixed):
    runner = _runner(**cfg)
    grid = TPUModelRunner._spec_warmup_bucket_grid(runner, mixed=mixed)

    assert grid == sorted(set(grid))
    assert all(1 <= R <= cfg["max_seqs"] for R in grid)
    # Every bucket combination a serving step can take is warmed ...
    covered = set().union(*(_step_keys(runner, R, mixed) for R in grid))
    needed = set().union(
        *(_step_keys(runner, R, mixed) for R in range(1, cfg["max_seqs"] + 1))
    )
    assert covered == needed
    # ... by one count each: every grid entry brings a bucket no earlier one had.
    seen: set[tuple] = set()
    for R in grid:
        keys = _step_keys(runner, R, mixed)
        assert keys - seen, f"count {R} adds no new bucket"
        seen |= keys


@pytest.mark.parametrize("R", [1, 2, 3])
def test_spec_batch_warmup_holds_at_most_max_num_seqs_requests(R):
    # The input batch holds max_num_seqs requests, below the runner's padded
    # max_num_reqs here. The mixed steps add one, then two, prefill requests
    # beside the R decoders; a step past max_num_seqs fails add_request.
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    live: set[str] = set()
    sizes: list[int] = []

    def execute_model(so):
        live.difference_update(so.finished_req_ids)
        live.update(r.req_id for r in so.scheduled_new_reqs)
        sizes.append(len(live))

    runner = SimpleNamespace(
        max_model_len=256,
        max_num_tokens=256,
        num_tokens_paddings=[16, 32, 64, 128, 256],
        max_num_reqs=tpu_runner.MIN_NUM_SEQS,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
        kv_cache_config=SimpleNamespace(
            num_blocks=4096, kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
        execute_model=execute_model,
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda rids: True,
        requests=_warmup_requests(),
    )

    TPUModelRunner._warmup_spec_batch(runner, R, 16, short=True, mixed=True)

    # Each mixed variant that fits ran: the peak is R decoders plus two
    # prefills, capped at max_num_seqs, so a swallowed failure shows here too.
    assert max(sizes) == min(R + 2, 4)


@pytest.mark.parametrize(
    "greedy,top_k",
    [(True, 0), (False, 0), (False, NARROW_MAX_TOPK), (False, MAX_DISTRIBUTED_TOPK)],
)
def test_spec_warmup_requests_sample_with_their_arm(greedy, top_k):
    """Every synthetic request of the one-request and batch warmups carries
    its arm's temperature and top_k, so the arms with top_k <= NARROW_MAX_TOPK
    and top_k <= MAX_DISTRIBUTED_TOPK reach both candidate widths."""
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    new_reqs: list = []

    def execute_model(so):
        new_reqs.extend(so.scheduled_new_reqs)

    runner = SimpleNamespace(
        max_model_len=256,
        max_num_tokens=256,
        max_num_reqs=tpu_runner.MIN_NUM_SEQS,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        kv_cache_config=SimpleNamespace(
            num_blocks=4096, kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
        execute_model=execute_model,
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda rids: True,
        requests=_warmup_requests(),
    )

    assert TPUModelRunner._warmup_one_spec_request(
        runner, 16, idx=0, greedy=greedy, top_k=top_k
    )
    TPUModelRunner._warmup_spec_batch(
        runner, 2, 16, greedy=greedy, short=True, mixed=True, top_k=top_k
    )

    # The one request, then two decoders and the mixed prefill extras.
    assert len(new_reqs) == 1 + 2 + 3
    for req in new_reqs:
        assert req.sampling_params.temperature == (0.0 if greedy else 1.0)
        assert req.sampling_params.top_k == top_k


@pytest.mark.parametrize("R", [1, 2])
def test_spec_batch_warmup_gives_groups_and_requests_disjoint_blocks(R):
    """With kv-cache groups of different block sizes, every synthetic request
    of the batch warmup (decoders and the mixed prefill extras) takes its own
    block ids for each group: no id repeats across groups or requests, and
    every id is inside the pool."""
    main = FullAttentionSpec(
        block_size=32, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    other = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    new_reqs: list = []

    def execute_model(so):
        new_reqs.extend(so.scheduled_new_reqs)

    runner = SimpleNamespace(
        max_model_len=256,
        max_num_tokens=256,
        max_num_reqs=tpu_runner.MIN_NUM_SEQS,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
        kv_cache_config=SimpleNamespace(
            num_blocks=4096,
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=spec) for spec in (main, other, main)
            ],
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
        execute_model=execute_model,
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda rids: True,
        requests=_warmup_requests(),
    )

    TPUModelRunner._warmup_spec_batch(runner, R, 16, short=True, mixed=True)

    # R decoders plus the mixed extras (one, then two prefill requests).
    assert len(new_reqs) == R + 3
    flat = [i for r in new_reqs for ids in r.block_ids for i in ids]
    assert len(set(flat)) == len(flat)
    assert min(flat) >= 1 and max(flat) < runner.kv_cache_config.num_blocks


def _dispatch_runner(
    K, block, max_seqs, budget, paddings, max_len=2048, num_blocks=1_000_000
):
    """A runner whose spec-decode warm-up runs the real sweep, batch and
    prompt steps, recording each step's (request count, token count, whether
    it verifies drafts)."""
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    steps: list[tuple[int, int, bool]] = []

    def execute_model(so):
        n = len(so.scheduled_new_reqs) + len(so.scheduled_cached_reqs.req_ids)
        steps.append(
            (n, so.total_num_scheduled_tokens, bool(so.scheduled_spec_decode_tokens))
        )

    runner = SimpleNamespace(
        enforce_eager=False,
        _is_async_drafter=True,
        input_batch=SimpleNamespace(num_reqs=0),
        num_xla_graphs=0,
        _precompile_timed=lambda _label: contextlib.nullcontext(),
        num_tokens_paddings=paddings,
        max_model_len=max_len,
        scheduler_config=SimpleNamespace(max_num_seqs=max_seqs, async_scheduling=True),
        drafter=None,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        max_num_tokens=budget,
        max_num_reqs=max(max_seqs, tpu_runner.MIN_NUM_SEQS),
        num_reqs_max_model_len=max(max_seqs, tpu_runner.MIN_NUM_SEQS),
        num_reqs_most_model_len=None,
        kv_cache_config=SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)],
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
        execute_model=execute_model,
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        requests=_warmup_requests(),
        _warmup_spec_decode_cleanup=lambda rids: True,
        _candidate_head=None,
        steps=steps,
    )
    # DFlash drafts 1 + K rows a request; DSpark's dense layout drafts K.
    if block == K + 1:
        drafter = DFlashProposer.__new__(DFlashProposer)
    else:
        assert block == K
        drafter = DSparkProposer.__new__(DSparkProposer)
        drafter.sample_from_anchor = True
    drafter.runner = runner
    drafter.speculative_config = runner.speculative_config
    runner.drafter = drafter
    for name in (
        "_warmup_one_spec_request",
        "_spec_warmup_bucket_grid",
        "_warmup_spec_batch",
    ):
        method = getattr(TPUModelRunner, name)
        setattr(runner, name, lambda *a, _m=method, **kw: _m(runner, *a, **kw))
    return runner


def _draft_input_key(runner, n: int, tokens: int) -> tuple[int, int, int]:
    """The (token bucket, request pad, draft-row bucket) that keys a bucketed
    drafter's input program for a step of n requests and `tokens` tokens."""
    pads = runner.num_tokens_paddings
    drafter = runner.drafter
    tok = (
        tpu_runner._get_padded_token_len(pads, tokens)
        if tokens <= pads[-1]
        else pads[-1]
    )
    return (
        tok,
        tpu_runner._get_padded_num_reqs_with_upper_limit(n, runner.max_num_reqs),
        drafter._get_padded_len(n * drafter.block_size),
    )


# DFLASH_K15 is Qwen3-4B with a DFlash b16 drafter
# (scripts/vllm/benchmarking/configs). DFLASH_K5 and DFLASH_K7 are DFlash
# drafters at other K, with blocks of K + 1.
DFLASH_K15 = dict(
    K=15, block=16, max_seqs=64, budget=1024, paddings=[16 << i for i in range(7)]
)
DFLASH_K5 = dict(
    K=5, block=6, max_seqs=64, budget=1024, paddings=[16 << i for i in range(7)]
)
DFLASH_K7 = dict(
    K=7,
    block=8,
    max_seqs=64,
    budget=8192,
    paddings=[16 << i for i in range(10)],
    max_len=8192,
)
# Budgets above max_model_len: a bucket's steps may hold only its lower
# token counts, and at max_model_len 512 a key that 3 prompts reach also
# takes 1 verify window and 3 prompts.
LONG_BUDGET = dict(
    K=15,
    block=16,
    max_seqs=4,
    budget=8192,
    paddings=[16 << i for i in range(10)],
    max_len=2048,
)
SHORT_MODEL = dict(
    K=7,
    block=8,
    max_seqs=64,
    budget=2048,
    paddings=[16 << i for i in range(8)],
    max_len=512,
)


@pytest.mark.parametrize(
    "cfg",
    [DFLASH_K15, DFLASH_K5, DFLASH_K7, TIGHT, DSPARK_BS4, LONG_BUDGET, SHORT_MODEL],
    ids=[
        "dflash-k15",
        "dflash-k5",
        "dflash-k7",
        "tight",
        "dspark-bs4",
        "long-budget",
        "short-model",
    ],
)
def test_spec_decode_warmup_reaches_every_draft_input_bucket(cfg):
    """A served step of n requests that verifies drafts holds R verify
    windows and n - R prompts: K + n tokens and up to max_num_tokens, or as
    many as the windows and prompts of the longest length that drafts hold.
    The warm-up's verify steps reach every (token bucket, request pad,
    draft-row bucket) those steps can take. A step without a verify window
    builds the seed-path program, so it doesn't count for them: the
    single-request sweep reaches every key of one prompt, and the steps of
    prompts alone every key of several prompts that no verify step takes."""
    runner = _dispatch_runner(**cfg)
    with (
        patch.object(tpu_runner.envs, "SPEC_WARMUP", True),
        patch.object(
            tpu_runner,
            "_suspend_kv_transfer_group",
            return_value=contextlib.nullcontext(),
        ),
    ):
        spec_warmup.warmup_spec_decode(runner)

    K = cfg["K"]
    budget = runner.max_num_tokens
    # A prompt drafts after its prefill, writing up to its length plus K.
    longest = runner.max_model_len - 1 - K
    verify = {_draft_input_key(runner, n, t) for n, t, v in runner.steps if v}
    seed = {_draft_input_key(runner, n, t) for n, t, v in runner.steps if not v}
    single = min(budget, runner.max_model_len)
    one_prompt = {_draft_input_key(runner, 1, t) for t in range(1, single + 1)}
    assert one_prompt <= seed, sorted(one_prompt - seed)
    reachable = {_draft_input_key(runner, 1, 1 + K)}
    prompts_only = set()
    for n in range(2, cfg["max_seqs"] + 1):
        most = max(R * (1 + K) + (n - R) * longest for R in range(1, n + 1))
        for t in range(K + n, min(budget, most) + 1):
            reachable.add(_draft_input_key(runner, n, t))
        for t in range(n, min(budget, n * longest) + 1):
            prompts_only.add(_draft_input_key(runner, n, t))
    assert reachable <= verify, sorted(reachable - verify)
    seed_only = prompts_only - reachable
    assert seed_only <= seed, sorted(seed_only - seed)


@pytest.mark.parametrize("cfg", [DFLASH_K5, DFLASH_K7], ids=["dflash-k5", "dflash-k7"])
def test_spec_decode_warmup_reaches_token_bucket_16_with_draft_bucket_32(cfg):
    """K=5: two verify windows (12 tokens) and a 4-token prompt fill bucket
    16, while 3 x 6 draft rows need bucket 32. K=7: one window and two
    prompts within 8 tokens do the same with 3 x 8 rows."""
    runner = _dispatch_runner(**cfg)
    with (
        patch.object(tpu_runner.envs, "SPEC_WARMUP", True),
        patch.object(
            tpu_runner,
            "_suspend_kv_transfer_group",
            return_value=contextlib.nullcontext(),
        ),
    ):
        spec_warmup.warmup_spec_decode(runner)

    verify = {_draft_input_key(runner, n, t) for n, t, v in runner.steps if v}
    assert (16, 8, 32) in verify


def _many_bucket_warmup_runner(
    execute_model,
    num_blocks=100_000,
    *,
    num_groups=1,
    max_model_len=8192,
    max_num_tokens=8192,
    paddings=None,
    K=7,
):
    """A runner for `_warmup_spec_batch` with 16-token blocks, by default
    K=7 and the buckets 16 to 8,192."""
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    runner = SimpleNamespace(
        max_model_len=max_model_len,
        max_num_tokens=max_num_tokens,
        num_tokens_paddings=paddings or [16 << i for i in range(10)],
        max_num_reqs=64,
        num_reqs_max_model_len=64,
        num_reqs_most_model_len=None,
        scheduler_config=SimpleNamespace(max_num_seqs=64),
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        drafter=None,
        kv_cache_config=SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)] * num_groups,
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
        execute_model=execute_model,
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda rids: True,
        requests=_warmup_requests(),
    )
    runner.drafter = DFlashProposer.__new__(DFlashProposer)
    runner.drafter.runner = runner
    runner.drafter.speculative_config = runner.speculative_config
    return runner


@pytest.mark.parametrize("num_groups", [1, 3])
def test_mixed_warmup_packs_each_prompts_own_blocks(num_groups):
    """Each mixed-step prompt takes the blocks of its own length (prompt,
    then a draft block of 1 + K), right after the previous request's: the
    ids stay disjoint and end where the requests' blocks add up to."""
    reqs: list = []

    def record(so):
        reqs.extend(so.scheduled_new_reqs)

    runner = _many_bucket_warmup_runner(record, num_groups=num_groups)
    grid = TPUModelRunner._spec_warmup_bucket_grid(runner, mixed=True)
    plan = spec_warmup.spec_warmup_mixed_plan(runner, grid, 16)
    R = 2
    assert plan[R]
    TPUModelRunner._warmup_spec_batch(
        runner, R, 16, short=True, mixed=True, extra=plan[R]
    )

    flat = [i for r in reqs for ids in r.block_ids for i in ids]
    assert len(set(flat)) == len(flat)
    decoder_blocks = sum(len(ids) for r in reqs[:R] for ids in r.block_ids)
    for r in reqs[R:]:
        need = -(-min(len(r.prompt_token_ids) + 8, 8192) // 16)
        assert [len(ids) for ids in r.block_ids] == [need] * num_groups
    assert sorted(flat) == list(range(1, 1 + len(flat)))
    assert decoder_blocks < len(flat)


@pytest.mark.parametrize("R", [1, 2])
def test_spec_batch_warmup_decoder_blocks_cover_every_verify_step(R):
    """Each mixed step is one more verify step of the R decoders. With many
    planned steps they outnumber the decode steps' spare positions, and the
    decoders' blocks must still hold every position a verify step writes
    (nct to nct + K), or they write into reserved block 0."""
    blocks: dict[str, list[int]] = {}
    steps: list[dict[str, int]] = []

    def execute_model(so):
        for r in so.scheduled_new_reqs:
            blocks[r.req_id] = r.block_ids[0]
        cached = so.scheduled_cached_reqs
        if cached.req_ids:
            steps.append(dict(zip(cached.req_ids, cached.num_computed_tokens)))

    runner = _many_bucket_warmup_runner(execute_model, K=3)
    TPUModelRunner._warmup_spec_batch(
        runner, R, 16, short=True, mixed=True, extra=[[1]] * 12
    )

    # 3 decode steps, then more mixed steps than the K * 2 = 6 spare
    # positions of the decode steps' sizing.
    assert len(steps) > 3 + 6
    for step in steps:
        for rid, nct in step.items():
            assert nct + 1 + 3 <= 16 * len(blocks[rid]), (rid, nct)


def test_spec_batch_warmup_blocks_cover_mixed_steps_without_decode_steps():
    """With no room for decode steps (max_model_len 32, P 4, K 15), the mixed
    steps are the decoder's only verify steps. Its blocks still hold every
    position those steps write (nct to nct + K), past the first block."""
    blocks: dict[str, list[int]] = {}
    steps: list[dict[str, int]] = []

    def execute_model(so):
        for r in so.scheduled_new_reqs:
            blocks[r.req_id] = r.block_ids[0]
        cached = so.scheduled_cached_reqs
        if cached.req_ids:
            steps.append(dict(zip(cached.req_ids, cached.num_computed_tokens)))

    runner = _many_bucket_warmup_runner(
        execute_model, max_model_len=32, max_num_tokens=32, paddings=[16, 32], K=15
    )
    TPUModelRunner._warmup_spec_batch(
        runner, 1, 4, short=True, mixed=True, extra=[[1], [1]]
    )

    # Every step is a mixed one: the first verifies at nct = P = 4.
    assert steps and steps[0] == {"__spec_warmup_b1_0__": 4}
    for step in steps:
        for rid, nct in step.items():
            assert nct + 1 + 15 <= 16 * len(blocks[rid]), (rid, nct)


def test_spec_batch_warmup_skips_mixed_steps_past_max_model_len():
    """With max_model_len 20, P 16 and K 7, no mixed step fits (its verify
    window would pass position 19): the warm-up skips them all, logs it,
    and schedules only the decoder."""
    new_reqs: list = []
    steps: list = []

    def execute_model(so):
        new_reqs.extend(so.scheduled_new_reqs)
        if so.scheduled_cached_reqs.req_ids:
            steps.append(so)

    runner = _many_bucket_warmup_runner(
        execute_model, max_model_len=20, max_num_tokens=64, paddings=[16, 32, 64]
    )
    log = MagicMock()
    with patch.object(spec_warmup, "logger", log):
        TPUModelRunner._warmup_spec_batch(
            runner, 1, 16, short=True, mixed=True, extra=[[4]]
        )

    assert [r.req_id for r in new_reqs] == ["__spec_warmup_b1_0__"]
    assert steps == []
    assert any("mixed steps skipped" in c.args[0] for c in log.warning.call_args_list)


def test_spec_batch_warmup_runs_the_mixed_step_that_fits_max_model_len():
    """With max_model_len 25, P 16 and K 7, one mixed step fits: at nct 16
    its verify window writes positions 16 to 23, and its decoder commits at
    most 16 + 1 + 8 = 25 token ids. The warm-up runs it, skips the rest and
    logs it."""
    steps: list = []

    def execute_model(so):
        cached = so.scheduled_cached_reqs
        if cached.req_ids:
            steps.append(dict(zip(cached.req_ids, cached.num_computed_tokens)))

    runner = _many_bucket_warmup_runner(
        execute_model, max_model_len=25, max_num_tokens=64, paddings=[16, 32, 64]
    )
    log = MagicMock()
    with patch.object(spec_warmup, "logger", log):
        TPUModelRunner._warmup_spec_batch(
            runner, 1, 16, short=True, mixed=True, extra=[[4]]
        )

    assert steps == [{"__spec_warmup_b1_0__": 16}]
    assert any("mixed steps skipped" in c.args[0] for c in log.warning.call_args_list)


def test_spec_batch_warmup_stops_the_mixed_steps_at_the_block_budget():
    """With the pool ending at the last planned step's last block, and the
    warm-up keeping two blocks spare, the warm-up runs the others, stops,
    logs it, and every block id stays in the pool."""
    reqs: list = []

    def record(so):
        reqs.extend(so.scheduled_new_reqs)

    extra = [[20], [30], [40]]
    probe = _many_bucket_warmup_runner(record, max_num_tokens=64, paddings=[16, 32, 64])
    TPUModelRunner._warmup_spec_batch(probe, 1, 16, short=True, mixed=True, extra=extra)
    # The decoder, the full-budget steps' 1 + 2 prompts, then the planned
    # steps' prompts: block ids end after the last one.
    assert len(reqs) == 1 + 3 + 3
    end = max(i for r in reqs for ids in r.block_ids for i in ids) + 1
    reqs.clear()
    runner = _many_bucket_warmup_runner(
        record, num_blocks=end, max_num_tokens=64, paddings=[16, 32, 64]
    )
    log = MagicMock()
    with patch.object(spec_warmup, "logger", log):
        TPUModelRunner._warmup_spec_batch(
            runner, 1, 16, short=True, mixed=True, extra=extra
        )

    assert len(reqs) == 1 + 3 + 2
    flat = [i for r in reqs for ids in r.block_ids for i in ids]
    assert max(flat) < end
    assert any("not enough kv blocks" in c.args[0] for c in log.warning.call_args_list)


def test_prompt_steps_finish_each_step_in_the_next():
    """Steps of prompts alone: each step's prompts finish in the next one,
    every prompt takes its own blocks, and the warm-up tears all down."""
    seen: list = []
    torn_down: list = []

    def execute_model(so):
        seen.append(so)

    runner = _many_bucket_warmup_runner(execute_model)
    runner._warmup_spec_decode_cleanup = lambda rids: torn_down.extend(rids)
    spec_warmup.warmup_spec_prompt_steps(runner, [[8, 8], [3, 3, 2]])

    assert [len(so.scheduled_new_reqs) for so in seen] == [2, 3]
    assert [so.total_num_scheduled_tokens for so in seen] == [16, 8]
    assert all(not so.scheduled_cached_reqs.req_ids for so in seen)
    first = {r.req_id for r in seen[0].scheduled_new_reqs}
    assert seen[1].finished_req_ids == first
    flat = [
        i
        for so in seen
        for r in so.scheduled_new_reqs
        for ids in r.block_ids
        for i in ids
    ]
    assert len(set(flat)) == len(flat) and min(flat) >= 1
    assert len(torn_down) == 5


def test_prompt_steps_stop_at_the_block_budget():
    """With a pool that holds the first step and the two blocks the warm-up
    keeps spare, the prompt steps run that step, stop, log it, and every
    block id stays in the pool."""
    seen: list = []
    steps = [[8, 8], [3, 3, 2]]
    spec_warmup.warmup_spec_prompt_steps(_many_bucket_warmup_runner(seen.append), steps)
    first = seen[0].scheduled_new_reqs
    num_blocks = max(i for r in first for ids in r.block_ids for i in ids) + 1 + 2
    seen.clear()
    runner = _many_bucket_warmup_runner(seen.append, num_blocks=num_blocks)
    log = MagicMock()
    with patch.object(spec_warmup, "logger", log):
        spec_warmup.warmup_spec_prompt_steps(runner, steps)

    assert [len(so.scheduled_new_reqs) for so in seen] == [2]
    flat = [
        i
        for so in seen
        for r in so.scheduled_new_reqs
        for ids in r.block_ids
        for i in ids
    ]
    assert max(flat) < num_blocks
    assert any("not enough kv blocks" in c.args[0] for c in log.warning.call_args_list)


def test_spec_warmup_keeps_optimistic_output_placeholders():
    captured = []
    requests = _warmup_requests()
    spec = SimpleNamespace(max_num_blocks_per_req=lambda _config, _max_pos: 1)

    def execute_model(so):
        if so.scheduled_cached_reqs.req_ids:
            captured.append(list(so.scheduled_cached_reqs.num_output_tokens))
        rid = "__spec_warmup_0__"
        requests[rid].output_token_ids.extend([0] * 8)

    runner = SimpleNamespace(
        max_model_len=256,
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
        kv_cache_config=SimpleNamespace(
            num_blocks=4096, kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]
        ),
        vllm_config=SimpleNamespace(),
        execute_model=execute_model,
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda rids: True,
        requests=requests,
    )

    assert TPUModelRunner._warmup_one_spec_request(runner, 1, idx=0)

    assert captured == [[8 * (t + 1)] for t in range(9)]


def test_mtp_prefill_warmup_retries_each_bucket_without_a_pipeline():
    attempts = MagicMock(side_effect=[False, True, True])
    runner = SimpleNamespace(
        enforce_eager=False,
        speculative_config=object(),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=16
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=65536),
        input_batch=SimpleNamespace(num_reqs=0),
        num_tokens_paddings=[512, 4096],
        max_model_len=139264,
        num_xla_graphs=7,
        _precompile_timed=lambda _label: contextlib.nullcontext(),
        _pp_warmup_barrier=lambda _what="hand-off warmup": None,
        _warmup_one_mtp_prefill=attempts,
    )
    with patch.object(
        tpu_runner, "_suspend_kv_transfer_group", return_value=contextlib.nullcontext()
    ):
        TPUModelRunner._warmup_mtp_prefill(runner)

    assert attempts.call_args_list == [
        ((8192,), {"quiet": True}),
        ((8192,), {}),
        ((65536,), {"quiet": True}),
    ]


def _spec(method="mtp", eagle=True):
    return SimpleNamespace(method=method, use_eagle=lambda: eagle)


def test_only_the_last_pipeline_stage_hosts_a_drafter():
    spec = _spec()
    # A non-DSv4 model: the static verify length stays None either way.
    vllm_config = SimpleNamespace(speculative_config=spec, model_config=None)
    last = SimpleNamespace(speculative_config=spec, _pp_is_last=True)
    middle = SimpleNamespace(
        speculative_config=spec, _pp_is_last=False, vllm_config=vllm_config
    )
    assert TPUModelRunner._is_async_drafter.fget(last) is True
    assert TPUModelRunner._is_async_drafter.fget(middle) is False

    TPUModelRunner._init_speculative_decoding(middle)
    assert middle.drafter is None and middle.rejection_sampler is None
    assert middle._static_verify_q_len is None


@pytest.mark.parametrize(
    "archs, expected_cls",
    [
        (["DFlash2DraftModel"], DFlash2Proposer),
        (["DFlash2BeamDraftModel"], DFlash2Proposer),
        (["DFlash2DraftModel", "DFlash2BeamDraftModel"], DFlash2Proposer),
        (["DFlashQwen3ForCausalLM"], DFlashProposer),
        ([], DFlashProposer),
        (None, DFlashProposer),
    ],
)
def test_dflash_proposer_cls_dispatches_by_architecture(archs, expected_cls):
    assert _dflash_proposer_cls(archs) is expected_cls


@pytest.mark.parametrize(
    "archs",
    [
        ["DFlash2RicursiveDraftModel"],
        ["LiLiCorrDraftModel"],
        ["DFlash2DraftModel", "LiLiCorrDraftModel"],
        ["DFlash2BeamDraftModel", "DFlashQwen3ForCausalLM"],
    ],
)
def test_dflash_proposer_cls_rejects_unsupported_and_mixed_dflash2(archs):
    with pytest.raises(NotImplementedError, match="DFlash2"):
        _dflash_proposer_cls(archs)


def test_init_speculative_decoding_dispatches_dflash_and_dspark(monkeypatch):
    # The shared proposers only: a model directory's register() may have
    # added factories in this process.
    monkeypatch.setattr(proposer_registry, "_FACTORIES", {})
    monkeypatch.setattr(tpu_runner, "RejectionSampler", MagicMock())
    dflash_cls = MagicMock()
    dflash2_cls = MagicMock()
    dspark_cls = MagicMock()
    monkeypatch.setattr(tpu_runner, "DFlashProposer", dflash_cls)
    monkeypatch.setattr(tpu_runner, "DFlash2Proposer", dflash2_cls)
    monkeypatch.setattr(tpu_runner, "DSparkProposer", dspark_cls)

    def _run(method, draft_cfg):
        spec = SimpleNamespace(
            method=method,
            draft_model_config=draft_cfg,
            num_speculative_tokens=4,
            enable_adaptive_verification=False,
        )
        runner = SimpleNamespace(
            speculative_config=spec,
            vllm_config=SimpleNamespace(speculative_config=spec, model_config=None),
            _pp_is_last=True,
            device="cpu",
        )
        TPUModelRunner._init_speculative_decoding(runner)
        return runner.drafter

    assert (
        _run("dflash", SimpleNamespace(architectures=["DFlash2DraftModel"]))
        is dflash2_cls.return_value
    )
    assert (
        _run("dflash", SimpleNamespace(architectures=["DFlashQwen3ForCausalLM"]))
        is dflash_cls.return_value
    )
    assert _run("dflash", None) is dflash_cls.return_value
    assert (
        _run("dspark", SimpleNamespace(architectures=["DFlashQwen3ForCausalLM"]))
        is dspark_cls.return_value
    )
    with pytest.raises(NotImplementedError, match="DFlash2"):
        _run("dflash", SimpleNamespace(architectures=["LiLiCorrDraftModel"]))


def test_post_profile_hbm_reserves_counts_each_draft_reserve_for_its_proposer(
    monkeypatch,
):
    monkeypatch.setattr(
        tpu_runner.utils, "estimate_kv_connector_hbm_reserve", lambda _cfg: 0
    )
    monkeypatch.setattr(
        tpu_runner.routed_experts, "hbm_reserve_bytes", lambda *_, **__: 0
    )
    monkeypatch.setattr(tpu_runner.mm_encoder_rows, "hbm_reserve_bytes", lambda _: 0)

    def _reserves(drafter, pcp_streaming: int = 0):
        runner = SimpleNamespace(
            vllm_config=SimpleNamespace(),
            num_tokens_paddings=[8],
            max_num_reqs=4,
            num_reqs_max_model_len=1,
            lora_slot_write_hbm_bytes=lambda: 0,
            _raiden_staging_hbm_reserve_bytes=lambda: 0,
            pp_handoff_hbm_reserve_bytes=lambda: 0,
            megakernel_hbm_reserve_bytes=lambda: 0,
            pcp_streaming_hbm_reserve_bytes=lambda: pcp_streaming,
            drafter=drafter,
        )
        return TPUModelRunner.post_profile_hbm_reserves(runner)

    assert _reserves(None).draft_step == 0
    assert _reserves(None).draft_probs == 0
    assert _reserves(None, pcp_streaming=4096).pcp_streaming == 4096
    mock_drafter = MagicMock()
    mock_drafter.draft_step_hbm_bytes.return_value = 999
    mock_drafter.probabilistic_hbm_reserve_bytes.return_value = 777
    assert _reserves(mock_drafter).draft_step == 0
    assert _reserves(mock_drafter).draft_probs == 0

    dflash1 = object.__new__(DFlashProposer)
    assert _reserves(dflash1).draft_step == 0
    assert _reserves(dflash1).draft_probs == 0

    dflash2 = object.__new__(DFlash2Proposer)
    dflash2.draft_step_hbm_bytes = lambda: 12345
    assert _reserves(dflash2).draft_step == 12345
    assert _reserves(dflash2).draft_probs == 0

    # The q buffer reserve, which the KV cache would otherwise take.
    dspark = object.__new__(DSparkProposer)
    dspark.probabilistic_hbm_reserve_bytes = lambda: 777
    assert _reserves(dspark).draft_probs == 777
    assert _reserves(dspark).draft_step == 0


def test_dp_idle_pairing_replays_the_draft_only_where_a_drafter_lives():
    def runner(is_drafter):
        return SimpleNamespace(
            _is_dspark_pd_producer=False,
            _execute_dp_mm_encoder=MagicMock(),
            _run_dp_dummy_chunk=MagicMock(),
            _is_async_drafter=is_drafter,
            _async_drafter=MagicMock(),
            speculative_config=_spec(),
            drafter=None,
            _dp_prompt_logprob_calls=lambda bucket, chunks: 0,
            _dp_prompt_logprob_dummies=lambda num_calls, bucket: None,
            _pp_is_last=True,
        )

    middle = runner(False)
    TPUModelRunner._run_dp_idle_pairing(middle, 1024, 3)
    assert middle._run_dp_dummy_chunk.call_count == 3
    middle._async_drafter.run_dp_dummy_draft.assert_not_called()

    last = runner(True)
    TPUModelRunner._run_dp_idle_pairing(last, 1024, 3)
    last._async_drafter.run_dp_dummy_draft.assert_called_once_with(3)


def _attn_spec(block_size):
    return FullAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )


def _mtp_prefill_runner(num_blocks):
    return SimpleNamespace(
        max_model_len=64,
        kv_cache_config=SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=_attn_spec(16)),
                SimpleNamespace(kv_cache_spec=_attn_spec(8)),
            ],
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
        execute_model=MagicMock(),
        sample_tokens=MagicMock(),
        take_draft_token_ids=MagicMock(),
        _warmup_spec_decode_cleanup=MagicMock(return_value=True),
    )


def test_one_mtp_prefill_warmup_builds_prefill_without_decode():
    executed = []
    runner = _mtp_prefill_runner(100)
    runner.execute_model.side_effect = executed.append

    assert TPUModelRunner._warmup_one_mtp_prefill(runner, 31) is True

    assert len(executed) == 1
    scheduler_output = executed[0]
    assert scheduler_output.total_num_scheduled_tokens == 31
    assert scheduler_output.num_scheduled_tokens == {"__mtp_prefill_warmup__": 31}
    assert len(scheduler_output.scheduled_new_reqs) == 1
    request = scheduler_output.scheduled_new_reqs[0]
    assert request.req_id == "__mtp_prefill_warmup__"
    assert len(request.prompt_token_ids) == 31
    # One unified pool page per id: the groups' ranges must not overlap.
    assert request.block_ids == ([94, 95], [96, 97, 98, 99])
    assert scheduler_output.scheduled_cached_reqs.req_ids == []
    runner.sample_tokens.assert_called_once_with(None)
    runner.take_draft_token_ids.assert_called_once_with()
    runner._warmup_spec_decode_cleanup.assert_called_once_with("__mtp_prefill_warmup__")


def test_one_mtp_prefill_warmup_needs_every_groups_blocks():
    """The synthetic request takes 2 + 4 blocks (one disjoint range per
    group), plus the reserved block 0: a pool of 7 raises before any forward,
    a pool of 8 runs."""
    runner = _mtp_prefill_runner(7)
    with pytest.raises(RuntimeError, match="required>7"):
        TPUModelRunner._warmup_one_mtp_prefill(runner, 31)
    runner.execute_model.assert_not_called()

    runner = _mtp_prefill_runner(8)
    assert TPUModelRunner._warmup_one_mtp_prefill(runner, 31) is True
    runner.execute_model.assert_called_once()


def _spec_warmup_runner(num_blocks, *, max_model_len, block_sizes, k):
    return SimpleNamespace(
        max_model_len=max_model_len,
        max_num_tokens=256,
        max_num_reqs=tpu_runner.MIN_NUM_SEQS,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        speculative_config=SimpleNamespace(num_speculative_tokens=k),
        kv_cache_config=SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=_attn_spec(bs)) for bs in block_sizes
            ],
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
        execute_model=MagicMock(return_value=None),
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda rids: True,
        requests=_warmup_requests(),
    )


def test_one_spec_warmup_request_skips_below_every_groups_blocks():
    """At 4096 + 5 verify steps the groups need 5 + 9 + 5 blocks, plus the
    reserved block 0: a pool of 20 skips the bucket with no forward, a pool of
    21 runs it."""
    kwargs = dict(max_model_len=262144, block_sizes=(1024, 512, 1024), k=3)
    runner = _spec_warmup_runner(20, **kwargs)
    assert TPUModelRunner._warmup_one_spec_request(runner, 4096, idx=0) is False
    runner.execute_model.assert_not_called()

    runner = _spec_warmup_runner(21, **kwargs)
    assert TPUModelRunner._warmup_one_spec_request(runner, 4096, idx=0) is True
    runner.execute_model.assert_called()


def test_spec_batch_warmup_skips_below_every_groups_blocks():
    """One decoder at P=16 and 3 verify steps of 8 tokens reaches position 40:
    2 + 3 + 2 blocks, plus the reserved block 0. A pool of 8 skips the batch
    with no forward, a pool of 9 runs it."""
    kwargs = dict(max_model_len=256, block_sizes=(32, 16, 32), k=7)
    runner = _spec_warmup_runner(8, **kwargs)
    TPUModelRunner._warmup_spec_batch(runner, 1, 16, short=True, mixed=False)
    runner.execute_model.assert_not_called()

    runner = _spec_warmup_runner(9, **kwargs)
    TPUModelRunner._warmup_spec_batch(runner, 1, 16, short=True, mixed=False)
    runner.execute_model.assert_called()


def _sub_indices(req_id_to_index_copy, req_ids, num_scheduled, spec_k=None):
    """Run _prepare_async_token_substitution_indices with a minimal fake self.
    req_id_to_index_copy holds each request's *position*; with spec_k set the
    builder uses a `1+spec_k` source stride. Returns (cur, source) index lists."""
    fake = SimpleNamespace(
        _pre_async_results=SimpleNamespace(
            req_id_to_index_copy=req_id_to_index_copy,
            spec_decode_num_rejected_tokens=(None if spec_k is None else object()),
        ),
        speculative_config=(
            None if spec_k is None else SimpleNamespace(num_speculative_tokens=spec_k)
        ),
        pcp_manager=None,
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
    connector.get_transfer_results.return_value = KVConnectorTransferResults(
        finished_sending={"sent"},
        finished_recving={"loaded", "failed"},
        failed_recving={"failed"},
    )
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

    assert result == (
        {"sent"},
        {"loaded", "failed"},
        {"failed"},
        {"jobs": []},
        {41, 43},
        2,
        stats,
    )
    assert result[-1] is stats
    if isinstance(leaf_stats, TpuKVConnectorStats):
        assert leaf_stats.data["runner_cpu_issue_seconds"] == cpu_samples
        assert leaf_stats.data["runner_device_elapsed_seconds"] == device_samples
    else:
        assert stats == original_stats
    assert unrelated_stats.data == original_unrelated_data
    runner._stage_timing.take_samples.assert_called_once_with()
    connector.get_transfer_results.assert_called_once_with({"finished"})
    connector.get_finished.assert_not_called()
    connector.get_block_ids_with_load_errors.assert_called_once_with()
    connector.get_block_ids_with_load_errors_group_index.assert_called_once_with()
    connector.clear_connector_metadata.assert_called_once_with()


def test_no_forward_output_preserves_invalid_block_ids():
    runner = SimpleNamespace(
        maybe_setup_kv_connector=MagicMock(),
        get_finished_kv_transfers=MagicMock(
            return_value=(
                set(),
                {"failed-load"},
                {"failed-load"},
                None,
                {41, 43},
                2,
                None,
            )
        ),
    )
    runner._build_kv_connector_output = (
        TPUModelRunner._build_kv_connector_output.__get__(runner)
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
    assert output.kv_connector_output.failed_recving == {"failed-load"}
    assert output.kv_connector_output.invalid_block_ids == {41, 43}
    if tpu_runner._KV_CONNECTOR_OUTPUT_SUPPORTS_INVALID_BLOCK_GROUP:
        assert output.kv_connector_output.invalid_block_group_index == 2


def test_no_forward_output_is_empty_without_transfers():
    # What get_finished_kv_transfers returns when nothing finished.
    runner = SimpleNamespace(
        maybe_setup_kv_connector=MagicMock(),
        get_finished_kv_transfers=MagicMock(
            return_value=(None, None, set(), None, set(), None, None)
        ),
    )
    runner._build_kv_connector_output = (
        TPUModelRunner._build_kv_connector_output.__get__(runner)
    )

    with patch(
        "vllm_torchtpu.runner.tpu_runner.dist_utils.get_raiden_inline_load",
        return_value=False,
    ):
        output = TPUModelRunner.kv_connector_no_forward(
            runner, SimpleNamespace(), SimpleNamespace()
        )

    assert output is tpu_runner.EMPTY_MODEL_RUNNER_OUTPUT


def test_make_kv_connector_output_omits_unsupported_group_index():
    with (
        patch.object(
            tpu_runner,
            "_KV_CONNECTOR_OUTPUT_SUPPORTS_INVALID_BLOCK_GROUP",
            False,
        ),
        patch.object(tpu_runner, "KVConnectorOutput") as output_cls,
    ):
        tpu_runner._make_kv_connector_output(
            finished_sending={"sent"},
            finished_recving=None,
            failed_recving=set(),
            kv_connector_worker_meta=None,
            invalid_block_ids=set(),
            invalid_block_group_index=None,
        )

    output_cls.assert_called_once_with(
        finished_sending={"sent"},
        finished_recving=None,
        failed_recving=set(),
        kv_connector_worker_meta=None,
        invalid_block_ids=set(),
        kv_connector_stats=None,
    )


def test_make_kv_connector_output_forwards_invalid_block_ids_for_hybrid_recovery():
    with patch.object(
        tpu_runner,
        "_KV_CONNECTOR_OUTPUT_SUPPORTS_INVALID_BLOCK_GROUP",
        False,
    ):
        out = tpu_runner._make_kv_connector_output(
            finished_sending=None,
            finished_recving={"failed-load"},
            failed_recving=set(),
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


@pytest.mark.tpu_test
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
        self.runner._subpage_kernel_block_size = None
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
        self.runner.input_batch = SimpleNamespace()
        # The spec'd mock stubs methods; run the real buffer allocation.
        for name in (
            "_init_token_buckets_and_host_buffers",
            "_backbone_token_paddings",
        ):
            setattr(
                self.runner, name, getattr(TPUModelRunner, name).__get__(self.runner)
            )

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

    @pytest.mark.parametrize(
        ("pp_is_last", "runner_type", "expect_tracker"),
        [
            (True, "generate", True),
            (False, "generate", False),
            (True, "pooling", False),
        ],
    )
    def test_thinking_budget_tracker_init_guard(
        self,
        monkeypatch: pytest.MonkeyPatch,
        pp_is_last: bool,
        runner_type: str,
        expect_tracker: bool,
    ):
        """TPUModelRunner.__init__ builds ThinkingBudgetTracker only on the
        last PP stage of a non-pooling model."""
        from vllm_torchtpu.runner.thinking_budget_tracker import (
            ThinkingBudgetTracker,
        )
        from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
            InputBatch as GPUInputBatch,
        )

        self.runner.dtype = torch.bfloat16
        self.runner.parallel_config = self.runner.vllm_config.parallel_config
        self.runner.uses_mrope = False
        self.runner.supports_mm_inputs = False
        self.runner.vllm_config.compilation_config.compile_sizes = [16, 2048]
        self.runner._make_buffer = GPUModelRunner._make_buffer.__get__(self.runner)
        self.runner.input_batch = SimpleNamespace()
        self.runner._thinking_budget = None
        monkeypatch.setattr(self.runner.model_config, "runner_type", runner_type)
        # Restore the class-level monkeypatch made by __init__ for pooling models.
        monkeypatch.setattr(
            GPUInputBatch,
            "get_pooling_metadata",
            GPUInputBatch.get_pooling_metadata,
        )
        for name in (
            "_init_token_buckets_and_host_buffers",
            "_backbone_token_paddings",
        ):
            setattr(
                self.runner, name, getattr(TPUModelRunner, name).__get__(self.runner)
            )

        with (
            patch.object(GPUModelRunner, "__init__", return_value=None),
            patch(
                "vllm_torchtpu.runner.tpu_runner._torch_tpu_wrapper",
                side_effect=lambda: contextlib.nullcontext(),
            ),
            patch("vllm_torchtpu.runner.tpu_runner._validate_libtpu_version"),
            patch(
                "vllm_torchtpu.runner.tpu_runner.pp_rank_flags",
                return_value=(True, pp_is_last),
            ),
            patch("vllm_torchtpu.runner.tpu_pooling.install_tpu_pooling_patches"),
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

        if expect_tracker:
            assert isinstance(self.runner._thinking_budget, ThinkingBudgetTracker)
        else:
            assert self.runner._thinking_budget is None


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
        runner.pcp_manager = None
        runner.position_ids = torch.full((8,), 42, dtype=torch.int32)
        runner._unfenced_h2d_sources = []
        runner._free_h2d_sources = {}
        runner._registered_h2d_sources = set()

        block_tables = []
        for gid in range(num_groups):
            bt = MagicMock()
            bt.max_num_blocks_per_req = max_num_blocks_per_req
            bt.blocks_per_kv_block = 1
            bt.get_cpu_tensor.return_value = (
                torch.arange(
                    max_num_reqs * max_num_blocks_per_req, dtype=torch.int32
                ).reshape(max_num_reqs, max_num_blocks_per_req)
                + gid * 100
            )
            block_tables.append(bt)
        runner.input_batch.block_table = block_tables
        default_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=16384,
        )
        runner.kv_cache_config = KVCacheConfig(
            num_blocks=max_num_blocks_per_req,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names=[f"attn.{gid}"], kv_cache_spec=default_spec
                )
                for gid in range(num_groups)
            ],
        )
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
        runner.kv_cache_config.kv_cache_groups[kv_cache_group_id] = KVCacheGroupSpec(
            layer_names=["attn.0"], kv_cache_spec=spec
        )
        config = MagicMock()
        config.parallel_config.decode_context_parallel_size = 1
        return AttentionMetadataBuilder(
            kv_cache_spec=spec,
            layer_names=["attn.0"],
            vllm_config=config,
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
        runner.requests = {rid: object() for rid in req_ids}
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

    @pytest.mark.parametrize("stride", [1, 4])
    def test_unscheduled_request_keeps_state_at_full_capacity(self, stride):
        runner = self._make_runner(max_num_reqs=2, slot_stride=stride)
        runner._init_mamba_slot_pool(1 + 2 * stride)
        owners = {rid: object() for rid in ("a", "b")}
        state = torch.zeros(1 + 2 * stride)
        for step, (rid, value) in enumerate([("a", 11), ("b", 22), ("a", 11)]):
            self._set_batch(runner, [rid])
            runner.requests = owners
            slot = int(runner._build_mamba_state_indices(0, 1, 2)[0])
            if step == 2:
                assert state[slot] == value
            state[slot] = value
        assert len(runner._mamba_slot_by_req_id) == 2
        assert runner._free_mamba_slots == []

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

    def test_static_verify_windows_lead_verify_segment(self):
        """With a static verify length (DeepSeek-V4, 1 + K), full-length
        windows lead the verify segment and are counted; a short window
        (fewer drafts scheduled) stays behind them."""
        runner = self._make_runner()
        runner._static_verify_q_len = 4
        self._batch(runner, ["pf", "short", "dc", "full", "full2"])
        sched = self._sched(
            {"pf": 16, "short": 2, "dc": 1, "full": 4, "full2": 4},
            spec_reqs=("short", "full", "full2"),
        )
        num_decode, num_windowed = runner._reorder_batch_for_rpa(sched)
        assert (num_decode, num_windowed) == (1, 4)
        assert runner._num_static_verify_reqs == 2
        ids = runner.input_batch.req_ids
        assert ids[0] == "dc"
        assert set(ids[1:3]) == {"full", "full2"}
        assert ids[3] == "short"
        assert ids[4] == "pf"

    def test_no_static_verify_without_static_length(self):
        runner = self._make_runner()
        self._batch(runner, ["vr", "dc"])
        sched = self._sched({"vr": 4, "dc": 1}, spec_reqs=("vr",))
        assert runner._reorder_batch_for_rpa(sched) == (1, 2)
        assert runner._num_static_verify_reqs == 0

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
    to 1. A tp=1 draft under a tp=1 target keeps the target's kernel and its
    K+1-wide tile on a seq-along-lane or block-major pool, which the local
    kernel refuses when it is built, and whenever its tile is K+1 wide."""

    def _make_runner(
        self,
        widths,
        draft_names=(),
        draft_tp=2,
        target_tp=8,
        pp=1,
        block_major=False,
        seq_along_lane=False,
        is_eagle=False,
    ):
        from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl

        runner = MagicMock(spec=TPUModelRunner)
        runner._attention_kernels_initialized = False
        runner.model = None
        runner.mesh = MagicMock()
        runner.vllm_config = MagicMock()
        runner.parallel_config = SimpleNamespace(
            tensor_parallel_size=target_tp, pipeline_parallel_size=pp
        )
        runner.reorder_batch_threshold = 1
        if is_eagle:
            from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

            runner.drafter = MagicMock(
                spec=Eagle3Proposer, _draft_attn_layer_names=set(draft_names)
            )
        else:
            runner.drafter = SimpleNamespace(_draft_attn_layer_names=set(draft_names))
        runner.speculative_config = SimpleNamespace(draft_tensor_parallel_size=draft_tp)
        # verify_prefill_stage.stage_len reads these; head_dim 128 keeps MIXED.
        runner._static_verify_q_len = None
        runner._static_verify_from_stage = False
        runner._verify_prefill_stage_refused = False
        runner.pcp_manager = None
        runner._megakernel = None
        runner._initialize_attention_kernels = (
            TPUModelRunner._initialize_attention_kernels.__get__(runner)
        )
        layers = {}
        for name, width in widths.items():
            impl = MagicMock(spec=PallasAttentionBackendImpl)
            impl.head_size = 128
            impl.decode_query_size = width
            # The pool layout the impl resolved at construction.
            impl._bm_kernel = block_major
            impl._pool_is_seq_along_lane = seq_along_lane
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

    @pytest.mark.parametrize("pp", [1, 8])
    @pytest.mark.parametrize(
        "width,is_eagle,uses_local",
        [(1, True, True), (4, True, False), (4, False, True)],
    )
    def test_draft_under_a_tp1_target_on_a_flat_pool(
        self, pp, width, is_eagle, uses_local
    ):
        """Under a tp=1 target on a flat pool, only a K+1-wide Eagle/MTP draft
        keeps the target kernel; 1-wide and non-Eagle (DFlash/DSpark) drafts
        use the local kernel."""
        runner, layers = self._make_runner(
            {"target": width, "draft": width},
            draft_names=("draft",),
            draft_tp=1,
            target_tp=1,
            pp=pp,
            is_eagle=is_eagle,
        )
        self._run(runner, layers)
        expected_w = 1 if uses_local else width
        assert layers["draft"].impl.decode_query_size == expected_w
        assert ("_kernel_entry" in vars(layers["draft"].impl)) is uses_local
        assert runner.reorder_batch_threshold == expected_w

    @pytest.mark.parametrize("pp", [1, 8])
    @pytest.mark.parametrize(
        "pool", [dict(block_major=True), dict(seq_along_lane=True)]
    )
    def test_draft_on_a_pool_the_local_kernel_refuses_keeps_the_target_kernel(
        self, pool, pp
    ):
        """A tp=1 target with a block-major or seq-along-lane (HND) pool: the
        local kernel takes no block_major or kv_layout and refuses that pool
        when it is built, so the draft keeps the target's kernel, which reads
        it. A PP8 x TP1 prefill leg with `--attention-backend CUSTOM` and
        `VLLM_KV_CACHE_LAYOUT=HND` is the seq-along-lane case at pp=8."""
        runner, layers = self._make_runner(
            {"target": 4, "draft": 4},
            draft_names=("draft",),
            draft_tp=1,
            target_tp=1,
            pp=pp,
            **pool,
        )
        self._run(runner, layers)
        assert layers["draft"].impl.decode_query_size == 4
        assert "_kernel_entry" not in vars(layers["draft"].impl)
        assert runner.reorder_batch_threshold == 4

    @pytest.mark.parametrize("pp", [1, 8])
    def test_draft_under_a_sharded_target_takes_the_local_kernel(self, pp):
        """Under a sharded target a tp=1 draft is replicated and moves to the
        local kernel, as on main, on one stage and on a pipeline stage."""
        runner, layers = self._make_runner(
            {"target": 4, "draft": 4},
            draft_names=("draft",),
            draft_tp=1,
            target_tp=2,
            pp=pp,
        )
        self._run(runner, layers)
        assert layers["draft"].impl.decode_query_size == 1
        assert "_kernel_entry" in vars(layers["draft"].impl)
        assert runner.reorder_batch_threshold == 1

    def test_draft_under_a_sharded_target_on_hnd_still_takes_the_local_kernel(
        self,
    ):
        """Only a tp=1 target keeps the draft on its kernel. Under a sharded
        target a tp=1 draft on a seq-along-lane (HND) pool moves to the local
        kernel, which then refuses that pool when it is built: such an engine
        fails at start, as on main."""
        runner, layers = self._make_runner(
            {"target": 4, "draft": 4},
            draft_names=("draft",),
            draft_tp=1,
            target_tp=2,
            seq_along_lane=True,
        )
        self._run(runner, layers)
        assert layers["draft"].impl.decode_query_size == 1
        assert "_kernel_entry" in vars(layers["draft"].impl)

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


class TestVerifyWindowsPrefillStage:
    """`_initialize_attention_kernels` gives a head_dim 64 target's attention
    kernels a PREFILL stage of 1 + K queries and routes full verify windows to
    it (`verify_prefill_stage`) only when every kernel reading the target's
    request distribution has that stage; otherwise it rebuilds the target
    kernels without one.

    The `fixed_length_stage` stub reports the stage the impl was built with;
    the real method is tested in tests/layers/adapter/test_attention_pcp.py.
    """

    K = 7

    def _make_runner(
        self,
        layer_specs,
        *,
        static_verify_q_len=None,
        pp=1,
        pcp_manager=None,
        head_size=64,
    ):
        """`layer_specs`: name -> (is_draft, decode_query_size, built stage
        length, or "non-pallas")."""
        from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl

        runner = MagicMock(spec=TPUModelRunner)
        runner._attention_kernels_initialized = False
        runner.model = None
        runner.mesh = MagicMock()
        runner.vllm_config = MagicMock()
        runner.parallel_config = SimpleNamespace(
            tensor_parallel_size=2, pipeline_parallel_size=pp
        )
        runner.reorder_batch_threshold = 1
        draft_names = {name for name, spec in layer_specs.items() if spec[0]}
        runner.drafter = SimpleNamespace(_draft_attn_layer_names=draft_names)
        runner.speculative_config = SimpleNamespace(
            draft_tensor_parallel_size=2, num_speculative_tokens=self.K
        )
        runner._static_verify_q_len = static_verify_q_len
        runner._static_verify_from_stage = False
        runner._verify_prefill_stage_refused = False
        runner.pcp_manager = pcp_manager
        runner._megakernel = None
        runner._initialize_attention_kernels = (
            TPUModelRunner._initialize_attention_kernels.__get__(runner)
        )
        layers = {}
        for name, (_, width, stage_len) in layer_specs.items():
            if stage_len == "non-pallas":
                layers[name] = SimpleNamespace(impl=MagicMock())
                continue
            impl = MagicMock(spec=PallasAttentionBackendImpl)
            impl.head_size = head_size
            impl.decode_query_size = width
            impl._bm_kernel = False
            impl._pool_is_seq_along_lane = False
            impl.chunk_prefill_size = stage_len

            def stage(q_len, impl=impl):
                return "prefill" if impl.chunk_prefill_size == q_len else None

            impl.fixed_length_stage.side_effect = stage
            layers[name] = SimpleNamespace(impl=impl)
        return runner, layers

    def _run(self, runner, layers, force=False, chip=None):
        from jax.experimental.pallas import tpu as pltpu

        with (
            patch(
                "vllm_torchtpu.runner.tpu_runner.get_layers_from_vllm_config",
                return_value=layers,
            ),
            patch("vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context"),
            patch(
                "vllm_torchtpu.runner.verify_prefill_stage.pltpu.get_tpu_info",
                return_value=SimpleNamespace(
                    chip_version=chip or pltpu.ChipVersion.TPU_7X
                ),
            ),
        ):
            runner._initialize_attention_kernels(force=force)

    def _dflash_on_hd64(self, draft_stage=K + 1, **kwargs):
        # gpt-oss + DFlash: 1-wide target and draft tiles, and a draft built
        # with a PREFILL stage of one draft block.
        return self._make_runner(
            {
                "t0": (False, 1, None),
                "t1": (False, 1, None),
                "d0": (True, 1, draft_stage),
            },
            **kwargs,
        )

    def test_dflash_on_hd64_routes_verify_windows_to_prefill(self):
        runner, layers = self._dflash_on_hd64()
        self._run(runner, layers)
        assert runner._static_verify_q_len == self.K + 1
        assert runner._static_verify_from_stage
        for name in ("t0", "t1"):
            assert layers[name].impl.chunk_prefill_size == self.K + 1
            layers[name].impl.initialize_kernel.assert_called_once()

    def test_forced_rebuild_keeps_the_stage(self):
        runner, layers = self._dflash_on_hd64()
        self._run(runner, layers)
        runner._attention_kernels_initialized = True
        self._run(runner, layers, force=True)
        assert runner._static_verify_q_len == self.K + 1
        assert layers["t0"].impl.chunk_prefill_size == self.K + 1
        assert layers["t0"].impl.initialize_kernel.call_count == 2

    def test_forced_rebuild_checks_the_draft_again(self):
        """A forced rebuild re-checks every kernel: here the draft comes back
        without the stage, so the target drops it too."""
        runner, layers = self._dflash_on_hd64()
        self._run(runner, layers)
        assert runner._static_verify_q_len == self.K + 1
        layers["d0"].impl.chunk_prefill_size = self.K
        runner._attention_kernels_initialized = True
        self._run(runner, layers, force=True)
        assert runner._static_verify_q_len is None
        assert layers["t0"].impl.chunk_prefill_size is None

    def test_megakernel_created_after_the_first_build_drops_the_stage(self):
        """`load_model` builds the kernels before it creates the megakernel,
        whose steps build their own request distributions."""
        runner, layers = self._dflash_on_hd64()
        self._run(runner, layers)
        assert runner._static_verify_q_len == self.K + 1
        runner._megakernel = object()
        runner._attention_kernels_initialized = True
        self._run(runner, layers, force=True)
        assert runner._static_verify_q_len is None
        assert not runner._static_verify_from_stage
        assert layers["t0"].impl.chunk_prefill_size is None

    def test_draft_without_the_stage_keeps_mixed(self):
        """Dense-layout DSpark's draft block is K, not K + 1: its kernel would
        skip verify windows routed to PREFILL, so the target is rebuilt
        without the stage, once."""
        runner, layers = self._dflash_on_hd64(draft_stage=self.K)
        self._run(runner, layers)
        assert runner._static_verify_q_len is None
        for name in ("t0", "t1"):
            assert layers[name].impl.chunk_prefill_size is None
            assert layers[name].impl.initialize_kernel.call_count == 2
        runner._attention_kernels_initialized = True
        self._run(runner, layers, force=True)
        assert runner._static_verify_q_len is None
        assert layers["t0"].impl.chunk_prefill_size is None
        assert layers["t0"].impl.initialize_kernel.call_count == 3

    def test_wide_decode_tile_keeps_verify_in_decode(self):
        """With a K + 1 wide DECODE tile the windows already run in DECODE."""
        runner, layers = self._make_runner(
            {"t0": (False, self.K + 1, None), "d0": (True, self.K + 1, self.K + 1)}
        )
        self._run(runner, layers)
        assert runner.reorder_batch_threshold == self.K + 1
        assert runner._static_verify_q_len is None
        assert layers["t0"].impl.chunk_prefill_size is None

    def test_length_from_model_ops_is_left_alone(self):
        """DeepSeek-V4 sets the length from its own ops."""
        runner, layers = self._dflash_on_hd64(static_verify_q_len=self.K + 1)
        self._run(runner, layers)
        assert runner._static_verify_q_len == self.K + 1
        assert not runner._static_verify_from_stage
        assert layers["t0"].impl.chunk_prefill_size is None

    @pytest.mark.parametrize(
        "case",
        [
            # RPA v3 launches a separate PREFILL kernel per layer; unmeasured.
            pytest.param(dict(runner=dict(head_size=128)), id="head_dim_128"),
            # Measured on TPU v7x only.
            pytest.param(dict(other_chip=True), id="other_chip"),
            pytest.param(
                dict(layers={"t0": (False, 1, None), "gdn": (False, 1, "non-pallas")}),
                id="non_pallas_layer",
            ),
            pytest.param(dict(runner=dict(pp=2)), id="pp"),
            pytest.param(dict(runner=dict(pcp_manager=MagicMock())), id="pcp"),
            pytest.param(dict(env_off=True), id="env_off"),
        ],
    )
    def test_keeps_mixed(self, case):
        """Each case leaves verify windows in MIXED: the target gets no
        PREFILL stage and is built once."""
        from jax.experimental.pallas import tpu as pltpu

        if "layers" in case:
            runner, layers = self._make_runner(case["layers"])
        else:
            runner, layers = self._dflash_on_hd64(**case.get("runner", {}))
        chip = pltpu.ChipVersion.TPU_V6E if case.get("other_chip") else None
        env_off = (
            patch.object(tpu_runner.envs, "TPU_SPEC_STATIC_VERIFY", False)
            if case.get("env_off")
            else contextlib.nullcontext()
        )
        with env_off:
            self._run(runner, layers, chip=chip)
        assert runner._static_verify_q_len is None
        assert layers["t0"].impl.chunk_prefill_size is None
        layers["t0"].impl.initialize_kernel.assert_called_once()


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
        runner._two_slot_ckpts = False
        runner._bucket_len = TPUModelRunner._bucket_len
        runner._pad_to_bucket = TPUModelRunner._pad_to_bucket
        for name in (
            "_pad_dev_to_bucket",
            "_expand_pool_split",
            "_spec_seed_sources",
            "_spec_seed_copies",
            "_mamba_column_stride",
        ):
            setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
        # The collector strides the mamba block tables by the mamba groups'
        # spec block size (times the cp world), not by the attention block
        # size; with cp=1 the two coincide here.
        runner._mamba_state_block_size = block_size
        runner.device = torch.device("cpu")
        runner.mamba_slot_read_offsets = torch.zeros(16, dtype=torch.int32)
        runner._mamba_state_pos = {}
        runner.scheduler_config = SimpleNamespace(async_scheduling=False)
        runner.speculative_config = None
        runner._pre_async_results = None
        runner._pool_block_split = 1
        runner._pending_mamba_state_copies = []
        runner._unfenced_h2d_sources = []
        runner._registered_h2d_sources = set()
        raw = torch.zeros(16, 2)
        runner._mamba_copy_plan = [(0, [raw])]
        runner.input_batch = MagicMock()
        req_ids = [f"r{i}" for i in range(len(computed))]
        runner.requests = {rid: object() for rid in req_ids}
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


@pytest.mark.tpu_test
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


def _dummy_run_stand_in(monkeypatch, forward_model):
    """A runner stand-in that `TPUModelRunner._dummy_run` can drive on CPU:
    attention metadata and input staging run for real, the forward is
    `forward_model`, and `compute_selected_logits` returns its input."""
    _FakeTpuEvent.instances.clear()
    monkeypatch.setattr(
        torch, "tpu", SimpleNamespace(Event=_FakeTpuEvent), raising=False
    )
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **kw: None)
    for name in ("set_forward_context", "set_vllm_model_wrapper_context"):
        monkeypatch.setattr(tpu_runner, name, lambda *a, **kw: contextlib.nullcontext())

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        model_adapter=None,
        max_model_len=64,
        max_num_tokens=64,
        max_num_reqs=4,
        max_num_blocks_per_req=4,
        most_model_len=None,
        block_size=16,
        uses_mrope=False,
        supports_mm_inputs=False,
        _pp_is_first=True,
        _pp_handoff=None,
        _pp_topk_buffer=None,
        _kv_cache_bundle=None,
        lora_config=None,
        vllm_config=MagicMock(),
        mesh=MagicMock(),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
        _has_mamba_state=False,
        mamba_slot_read_offsets=None,
        _mamba_ckpt_window=1,
        _two_slot_ckpts=False,
        _prefill_ckpt_units=None,
        _unified_kv_layout=False,
        empty_slot_mappings={},
        position_ids=torch.zeros(64, dtype=torch.int32),
        _input_staging_fence=None,
        _unfenced_h2d_sources=[],
        _fenced_h2d_sources=[],
        _free_h2d_sources={},
        _registered_h2d_sources=set(),
        _token_padding_state=None,
        _needs_host_schedule=False,
        _token_lookback=None,
        pcp_manager=None,
        maybe_select_dummy_loras=lambda *a, **kw: contextlib.nullcontext(),
        _dp_num_tokens_across_dp=lambda n: None,
        forward_model=forward_model,
        compute_selected_logits=lambda out, idx: out,
        _dp_vocab_logits=False,
    )
    for name in (
        "_build_attention_metadata",
        "_record_input_staging_fence",
        "_wait_input_staging_fence",
        "_pp_take_topk_indices",
        "_prompt_logprob_rows_per_call",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    bt = MagicMock()
    bt.max_num_blocks_per_req = 4
    bt.get_cpu_tensor.return_value = torch.zeros((4, 4), dtype=torch.int32)
    runner.input_batch = SimpleNamespace(block_table=[bt])
    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.bfloat16,
        page_size_padded=16384,
    )
    runner.kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=["attn.0"], kv_cache_spec=spec)],
    )
    builder = AttentionMetadataBuilder(
        kv_cache_spec=spec,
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

    return runner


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

    def test_dummy_run_forward_runs_with_the_megakernel_suppressed(self, monkeypatch):
        """A dummy run (warmup, idle DP) runs the stock forward: the megakernel
        is suppressed inside `forward_model` and released after `_dummy_run`."""
        from vllm_torchtpu.megakernel import adapter as megakernel_adapter

        seen = []

        def forward_model(**kw):
            seen.append(megakernel_adapter.is_suppressed(runner))
            return torch.zeros((4, 8), dtype=torch.float32), None

        runner = _dummy_run_stand_in(monkeypatch, forward_model)
        assert not megakernel_adapter.is_suppressed(runner)
        TPUModelRunner._dummy_run(runner, num_tokens=16, num_reqs=4, num_blocks=4)
        assert seen == [True]
        assert not megakernel_adapter.is_suppressed(runner)

    @pytest.mark.parametrize("uses_mrope", [False, True])
    def test_dummy_run_inputs_reach_device_without_blocking(
        self, monkeypatch, h2d_copies, uses_mrope
    ):
        """Idle EP-DP engines run a dummy forward every step: its host-built
        inputs and logits index reach the device without blocking, so the host
        does not wait for the device's queued work."""
        runner = _dummy_run_stand_in(
            monkeypatch, lambda **kw: (torch.zeros((4, 8)), None)
        )
        runner.uses_mrope = uses_mrope
        runner._has_mamba_state = True
        runner.mamba_slot_read_offsets = torch.zeros(4, dtype=torch.int32)
        copies = h2d_copies("vllm_torchtpu/runner/tpu_runner.py")
        TPUModelRunner._dummy_run(
            runner, num_tokens=16, num_reqs=4, num_blocks=4, dp_lockstep=True
        )
        assert copies.blocking == []
        assert copies.non_blocking == []
        assert copies.staged

    def test_dummy_run_fences_its_uploads_before_the_forward(self, monkeypatch):
        """Warmup and idle-DP dummy runs stage block tables too: each run must
        release the previous run's host sources and fence its own before the
        forward, so repeated runs neither accumulate buffers nor make the next
        wait block on a dummy forward."""

        def forward_model(**kw):
            # The fence must already cover this run's uploads.
            assert runner._input_staging_fence is _FakeTpuEvent.instances[-1]
            assert runner._unfenced_h2d_sources == []
            return torch.zeros((4, 8), dtype=torch.float32), None

        runner = _dummy_run_stand_in(monkeypatch, forward_model)

        held = []
        for dp_lockstep in (False, True, False):
            left_over = len(runner._unfenced_h2d_sources)
            TPUModelRunner._dummy_run(
                runner, num_tokens=16, num_reqs=4, num_blocks=4, dp_lockstep=dp_lockstep
            )
            # This run's inputs, and an upload left over from the run before,
            # are held by its own fence; an idle-DP run's logits index,
            # uploaded after the forward, waits for the next fence.
            assert len(runner._unfenced_h2d_sources) == int(dp_lockstep)
            held.append(len(runner._fenced_h2d_sources) - left_over)
            assert runner._input_staging_fence is _FakeTpuEvent.instances[-1]
        # Each run releases the sources of the run before.
        assert held[0] == held[2] > 0
        assert len(_FakeTpuEvent.instances) == 3
        assert all(fence.synchronized == 1 for fence in _FakeTpuEvent.instances[:-1])

        # With through_handoff=True, the fence must be recorded before
        # _pp_handoff.start_forward so the next wait never blocks on the receive.
        handoff_checked = []

        def start_forward(n):
            assert runner._input_staging_fence is _FakeTpuEvent.instances[-1]
            assert runner._unfenced_h2d_sources == []
            handoff_checked.append(n)
            return None

        runner._pp_handoff = SimpleNamespace(
            start_forward=start_forward,
            end_forward=lambda *a: None,
        )
        TPUModelRunner._dummy_run(
            runner, num_tokens=16, num_reqs=4, num_blocks=4, through_handoff=True
        )
        assert handoff_checked == [16]

    def test_dp_token_counts_are_persistent_host_tensors(self, monkeypatch):
        """The platform copies the per-forward DP token counts to the device
        without blocking, so the runner keeps one host tensor per token count
        and never rewrites it; vLLM's DPMetadata hands that tensor itself to the
        platform."""
        from vllm.forward_context import DPMetadata

        from vllm_torchtpu.layers.core.attention_metadata import (
            is_persistent_h2d_source,
        )

        monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
        runner = SimpleNamespace(
            _dp_lockstep_enabled=lambda: True,
            parallel_config=SimpleNamespace(data_parallel_size=2),
            _dp_token_counts={},
        )
        counts = TPUModelRunner._dp_num_tokens_across_dp(runner, 8)
        assert counts.tolist() == [8, 8]
        assert is_persistent_h2d_source(counts)
        assert TPUModelRunner._dp_num_tokens_across_dp(runner, 8) is counts
        other = TPUModelRunner._dp_num_tokens_across_dp(runner, 16)
        assert other.tolist() == [16, 16] and counts.tolist() == [8, 8]
        parallel_config = SimpleNamespace(
            data_parallel_size=2,
            use_sequence_parallel_moe=False,
            is_moe_model=True,
            data_parallel_rank=1,
        )
        dp_metadata = DPMetadata.make(parallel_config, 8, counts)
        assert dp_metadata.num_tokens_across_dp_cpu is counts
        assert counts.tolist() == [8, 8]

        # Sequence-parallel MoE at DP1 has vLLM build DP metadata as well.
        sp_runner = SimpleNamespace(
            _dp_lockstep_enabled=lambda: False,
            parallel_config=SimpleNamespace(
                data_parallel_size=1,
                use_sequence_parallel_moe=True,
                is_moe_model=True,
                data_parallel_rank=0,
            ),
            _dp_token_counts={},
        )
        sp_counts = TPUModelRunner._dp_num_tokens_across_dp(sp_runner, 8)
        assert sp_counts.tolist() == [8]
        assert is_persistent_h2d_source(sp_counts)
        assert TPUModelRunner._dp_num_tokens_across_dp(sp_runner, 8) is sp_counts
        sp_metadata = DPMetadata.make(sp_runner.parallel_config, 8, sp_counts)
        assert sp_metadata.num_tokens_across_dp_cpu is sp_counts
        # Uncoupled engines without sequence-parallel MoE leave the counts to vLLM.
        sp_runner.parallel_config.use_sequence_parallel_moe = False
        assert TPUModelRunner._dp_num_tokens_across_dp(sp_runner, 16) is None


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


@pytest.mark.tpu_test
def test_upload_unless_unchanged_reuses_only_identical_values(device):
    """Spec steps reuse the previous upload of a small tensor while its values
    repeat. New values, dtype or shape upload again, and slots never share an
    entry."""
    runner = SimpleNamespace(device=device, _h2d_reuse={})

    def upload(slot, host):
        return TPUModelRunner._upload_unless_unchanged(runner, slot, host)

    a = upload("qsl", torch.tensor([0, 4, 8, 8], dtype=torch.int32))
    assert upload("qsl", torch.tensor([0, 4, 8, 8], dtype=torch.int32)) is a
    b = upload("qsl", torch.tensor([0, 4, 8, 12], dtype=torch.int32))
    assert b is not a
    assert torch.equal(b.cpu(), torch.tensor([0, 4, 8, 12], dtype=torch.int32))
    assert upload("idx", torch.tensor([0, 4, 8, 12], dtype=torch.int32)) is not b

    # Same bytes, different dtype or shape: not a match.
    z = upload("z", torch.zeros(4, dtype=torch.int32))
    zf = upload("z", torch.zeros(4, dtype=torch.float32))
    assert zf is not z and zf.dtype == torch.float32
    z22 = upload("z", torch.zeros(2, 2, dtype=torch.float32))
    assert z22 is not zf and tuple(z22.shape) == (2, 2)


def test_upload_unless_unchanged_can_copy_synchronously():
    """Code after the input-staging fence (``sample_tokens()``) asks for a
    synchronous copy; repeated values still reuse the previous upload."""
    runner = SimpleNamespace(device=torch.device("cpu"), _h2d_reuse={})
    host = MagicMock()
    host.dtype, host.shape = torch.int32, (2,)
    host.numpy.return_value.tobytes.return_value = b"\x01"
    dev = TPUModelRunner._upload_unless_unchanged(runner, "k", host, non_blocking=False)
    host.to.assert_called_once_with(runner.device, non_blocking=False)
    again = TPUModelRunner._upload_unless_unchanged(
        runner, "k", host, non_blocking=False
    )
    assert again is dev and host.to.call_count == 1


def test_relayout_tables_reaches_the_draft_model(monkeypatch):
    """The draft shares the target's cached Pallas ops, which are traced
    against the target's relayouted tables; the draft's own tables must get
    the same layout (a column-major draft rope cache fails the shared op
    with RuntimeProgramInputMismatch while precompiling the draft buckets).
    """
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "TPU_ROPE_CACHE_TRUNCATE", True)
    monkeypatch.setattr(envs, "TPU_ROPE_CACHE_ROW_MAJOR", True)
    monkeypatch.setattr(envs, "TPU_MOE_HASH_TABLE_ROW_MAJOR", True)
    seen = []
    monkeypatch.setattr(
        runner_utils_module,
        "relayout_rope_caches",
        lambda model: seen.append(("rope", model)),
    )
    monkeypatch.setattr(
        runner_utils_module,
        "relayout_hash_tables",
        lambda model: seen.append(("hash", model)),
    )
    runner = MagicMock(spec=TPUModelRunner)
    runner._truncate_rope_caches.side_effect = lambda model: seen.append(
        ("truncate", model)
    )
    draft_model = object()

    TPUModelRunner._relayout_tables(runner, draft_model)
    assert seen == [
        ("truncate", draft_model),
        ("rope", draft_model),
        ("hash", draft_model),
    ]

    # No draft (ngram) or flags off: nothing to relayout.
    seen.clear()
    TPUModelRunner._relayout_tables(runner, None)
    monkeypatch.setattr(envs, "TPU_ROPE_CACHE_TRUNCATE", False)
    monkeypatch.setattr(envs, "TPU_ROPE_CACHE_ROW_MAJOR", False)
    monkeypatch.setattr(envs, "TPU_MOE_HASH_TABLE_ROW_MAJOR", False)
    TPUModelRunner._relayout_tables(runner, draft_model)
    assert seen == []


def test_patch_rope_in_graph_skips_none_and_counts_shared_tier1_once(
    monkeypatch, caplog
):
    import logging

    from vllm_torchtpu import rope_patch

    seen: list[torch.nn.Module] = []

    def fake_patch(model: torch.nn.Module, *, allow_table_recovery: bool) -> int:
        # Serving converts only classes with a spec, never recovered tables.
        assert allow_table_recovery is False
        seen.append(model)
        return 1

    monkeypatch.setattr(rope_patch, "patch_in_graph_rotary_embedding", fake_patch)
    runner = MagicMock(spec=TPUModelRunner)
    shared_tier1 = torch.nn.Module()
    shared_tier1._tpu_in_graph_tier1 = True
    target_model = torch.nn.ModuleDict({"shared": shared_tier1})
    draft_model = torch.nn.ModuleDict({"shared": shared_tier1})

    with caplog.at_level(logging.INFO, logger="vllm.vllm_torchtpu.runner.tpu_runner"):
        TPUModelRunner._patch_rope_in_graph(runner, target_model, None, draft_model)

    assert seen == [target_model, draft_model]
    assert "1 Tier-1 and 2 Tier-2 rotary module(s)" in caplog.text

    seen.clear()
    TPUModelRunner._patch_rope_in_graph(runner, None)
    assert seen == []


def test_torch_tpu_wrapper_accelerator_aliases(monkeypatch):
    from vllm_torchtpu.runner.tpu_runner import _torch_tpu_wrapper

    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 42)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda d: f"set_{d}")
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 8)
    fake_stream = object()
    monkeypatch.setattr(
        torch.accelerator, "current_stream", lambda dev=None: fake_stream
    )
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda s: f"set_stream_{s}")
    monkeypatch.setattr(
        torch.accelerator, "synchronize", lambda dev=None: "synchronized"
    )

    with _torch_tpu_wrapper():
        assert torch.cuda.current_device() == 42
        assert torch.cuda.set_device(0) == "set_0"
        assert torch.cuda.is_available() is True
        assert torch.cuda.device_count() == 8
        assert torch.cuda.current_stream() is fake_stream
        assert torch.cuda.set_stream(fake_stream) == "set_stream_" + str(fake_stream)
        assert torch.cuda.synchronize() == "synchronized"


@pytest.mark.parametrize(
    "prev_req, cur_req, committed, mapped, output, row",
    [
        # A partial prefill chunk: nothing committed, nothing to roll back.
        ("req-prefill", "req-prefill", False, {}, [-1], [0, 0, 0, 0]),
        # The previous request left: unmapped, but its req_state is still rolled
        # back (vLLM v0.34 does not resend its tokens if it returns), and the
        # new request's row is untouched.
        ("req-done", "req-new", True, {}, [7], [0, 0, 0, 0]),
        # Continued: stays mapped and is rolled back, row included.
        ("req-a", "req-a", True, {"req-a": 0}, [7], [7, 0, 0, 0]),
    ],
    ids=["committed_nothing", "left_the_batch", "continues"],
)
def test_unmap_keeps_async_results_until_sample_tokens_waits(
    prev_req, cur_req, committed, mapped, output, row
):
    """The previous step's D2H copy may still be in flight.

    On TP ranks other than the executor's output rank, vLLM may drop the
    AsyncTPUModelRunnerOutput when the RPC returns, so _pre_async_results is
    the copy's only owner. execute_model() must neither free it before the
    copy is waited on nor block on it ahead of the forward; only a request this
    step continues stays mapped. sample_tokens() waits on the copy in
    _modify_prev_results() and rolls back every committed request.
    """
    events = []

    class FakeCopyState:
        sampled_token_ids_cpu = torch.tensor([[7]], dtype=torch.int32)

        def wait(self):
            events.append("wait")

    req_state = SimpleNamespace(output_token_ids=[-1])  # the optimistic placeholder
    copy_state = FakeCopyState()
    weakref.finalize(copy_state, events.append, "freed")
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=1,
            req_ids=[cur_req],
            req_id_to_index={cur_req: 0},
            num_tokens_no_spec=np.ones(1, dtype=np.int64),
            token_ids_cpu=np.zeros((1, 4), dtype=np.int32),
        ),
        _pre_async_results=AsyncPreResults(
            req_ids=[prev_req],
            next_tokens_tpu=torch.tensor([7], dtype=torch.int32),
            request_seq_lens=[(0, req_state, 1, prev_req)] if committed else [],
            discard_sampled_tokens_req_indices=[] if committed else [0],
            req_id_to_index_copy={prev_req: 0} if committed else {},
            copy_state=copy_state,
        ),
    )
    del copy_state  # The runner now holds the only reference.

    # execute_model(): neither wait on the copy nor free it.
    TPUModelRunner._unmap_disjoint_async_results(runner)
    assert events == []
    assert runner._pre_async_results.req_id_to_index_copy == mapped

    # sample_tokens(): wait on the copy, then roll back.
    TPUModelRunner._modify_prev_results(runner)
    assert events == ["wait"]
    assert req_state.output_token_ids == output
    assert runner.input_batch.token_ids_cpu[0].tolist() == row


@pytest.mark.parametrize("has_kv_transfer", [False, True])
def test_zero_token_step_settles_async_results(has_kv_transfer):
    """No sample_tokens() follows a zero-token step, so execute_model() waits
    on the previous step's copy, settles the requests it committed (all
    outside the batch now) and drops the results."""
    events = []

    class FakeCopyState:
        sampled_token_ids_cpu = torch.tensor([[7]], dtype=torch.int32)

        def wait(self):
            events.append("wait")

    req_state = SimpleNamespace(output_token_ids=[5, 0])  # 0: the placeholder
    runner = SimpleNamespace(
        execute_model_state=None,
        _adaptive_verification=None,
        _mtp_prefill_only=False,
        _update_states=lambda _so: None,
        _routed_experts=None,
        scheduler_config=SimpleNamespace(async_scheduling=True),
        # The step left every request out of the batch.
        input_batch=SimpleNamespace(num_reqs=0, req_ids=[], req_id_to_index={}),
        _pre_async_results=AsyncPreResults(
            req_ids=["req-a"],
            next_tokens_tpu=torch.tensor([7], dtype=torch.int32),
            request_seq_lens=[(0, req_state, 2, "req-a")],
            discard_sampled_tokens_req_indices=[],
            req_id_to_index_copy={"req-a": 0},
            copy_state=FakeCopyState(),
        ),
        kv_connector_no_forward=lambda _so, _config: "no-forward",
        vllm_config=None,
    )
    runner._unmap_disjoint_async_results = (
        lambda: TPUModelRunner._unmap_disjoint_async_results(runner)
    )
    runner._modify_prev_results = lambda: TPUModelRunner._modify_prev_results(runner)
    runner._settle_prev_async_results = (
        TPUModelRunner._settle_prev_async_results.__get__(runner)
    )

    with patch.object(
        tpu_runner, "has_kv_transfer_group", return_value=has_kv_transfer
    ):
        output = TPUModelRunner.execute_model(
            runner, SimpleNamespace(total_num_scheduled_tokens=0)
        )

    if has_kv_transfer:
        assert output == "no-forward"
    else:
        assert output is tpu_runner.EMPTY_MODEL_RUNNER_OUTPUT
    assert events == ["wait"]
    assert req_state.output_token_ids == [5, 7]
    assert runner._pre_async_results is None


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
    runner._apply_temperature = TPUModelRunner._apply_temperature.__get__(runner)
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


def _recording_sampler(record):
    """A `sample_from_logits_func` stand-in that calls
    `record(u, (all_greedy, topk_candidates, apply_topk_topp))`, an omitted
    argument taking `TPUModelRunner.sample_from_logits`'s default."""
    signature = inspect.signature(TPUModelRunner.sample_from_logits)

    def sample_from_logits(*args, **kwargs):
        call = signature.bind(None, *args, **kwargs)
        call.apply_defaults()
        arg = call.arguments
        record(
            arg["u"],
            (arg["all_greedy"], arg["topk_candidates"], arg["apply_topk_topp"]),
        )
        return torch.zeros((arg["logits"].shape[0], 1), dtype=torch.int32)

    return sample_from_logits


# A real vocabulary size: 1,940 whole CANDIDATE_BLOCKs.
_VOCAB_SIZE = 248320


def _precompile_runner(
    record, speculative_config=None, candidate_blocks=0, num_reqs_paddings=(2,)
):
    """A runner stand-in for `_precompile_sample_from_logits` that samples
    through `_recording_sampler(record)`. `candidate_blocks` stands for
    TPU_SAMPLER_TOPK_CANDIDATES, gated on `_VOCAB_SIZE`."""
    return SimpleNamespace(
        num_reqs_paddings=list(num_reqs_paddings),
        _hidden_states_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        _dummy_logits=lambda n: torch.zeros((n, 16), dtype=torch.bfloat16),
        _topk_candidate_blocks=lambda: topk_candidate_blocks(
            candidate_blocks, _VOCAB_SIZE
        ),
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        sample_from_logits_func=_recording_sampler(record),
        speculative_config=speculative_config,
    )


@pytest.mark.parametrize("speculative_config", [None, SimpleNamespace()])
def test_sampler_applies_topk_topp_only_when_a_request_sets_them(
    speculative_config,
):
    """The no-top-k/top-p graph is used whenever no running request sets top-k
    or top-p, with or without speculative decoding."""
    for no_top_k, no_top_p, expected in (
        (True, True, False),
        (False, True, True),
        (True, False, True),
        (False, False, True),
    ):
        runner = SimpleNamespace(
            speculative_config=speculative_config,
            input_batch=SimpleNamespace(no_top_k=no_top_k, no_top_p=no_top_p),
        )
        assert TPUModelRunner._sampler_applies_topk_topp(runner) is expected


@pytest.mark.parametrize("candidate_blocks", [0, 8])
@pytest.mark.parametrize("speculative_config", [None, SimpleNamespace()])
def test_every_runtime_sampler_variant_is_precompiled(
    speculative_config, candidate_blocks
):
    """Every (all_greedy, topk_candidates, apply_topk_topp) graph that
    sampling picks at runtime, random or all-greedy, is one the precompile
    warms in every num_reqs bucket, so serving compiles no sampler graph after
    warmup. The random path picks from random_sampler_variants, which both
    precompiles warm."""
    num_blocks = topk_candidate_blocks(candidate_blocks, _VOCAB_SIZE)
    num_reqs_paddings = (2, 4)
    # (num_reqs, (all_greedy, topk_candidates, apply_topk_topp))
    warmed = set()
    TPUModelRunner._precompile_sample_from_logits(
        _precompile_runner(
            lambda u, variant: warmed.add((u.shape[0], variant)),
            speculative_config,
            candidate_blocks,
            num_reqs_paddings,
        )
    )
    variants = {(False, *variant) for variant in random_sampler_variants(num_blocks)}
    assert {(n, v) for n in num_reqs_paddings for v in variants} <= warmed

    # vLLM's InputBatch stores vocab_size as the top_k of a request that does
    # not set it.
    unset = _VOCAB_SIZE
    for top_k, top_p in (
        ([unset, unset], [1.0, 1.0]),
        ([unset, unset], [0.9, 1.0]),
        ([2, 2], [1.0, 1.0]),
        ([2, unset], [1.0, 1.0]),
        ([100, 2], [0.9, 0.9]),
    ):
        runner = SimpleNamespace(
            speculative_config=speculative_config,
            _topk_candidate_blocks=lambda: num_blocks,
            input_batch=SimpleNamespace(
                top_k_cpu_tensor=torch.tensor(top_k, dtype=torch.int32),
                no_top_k=all(k == unset for k in top_k),
                no_top_p=all(p == 1.0 for p in top_p),
            ),
        )
        for grammar_output in (None, object()):
            variant = (
                False,
                TPUModelRunner._sampler_topk_candidates(runner, 0, 2, grammar_output),
                TPUModelRunner._sampler_applies_topk_topp(runner),
            )
            assert variant in variants, (top_k, top_p, grammar_output, variant)

    # All-greedy batches sample through _greedy_sample.
    greedy = []
    TPUModelRunner._greedy_sample(
        SimpleNamespace(
            sample_from_logits_func=_recording_sampler(
                lambda _u, variant: greedy.append(variant)
            )
        ),
        torch.zeros((2, 16), dtype=torch.bfloat16),
    )
    assert len(greedy) == 1, greedy
    assert {(n, greedy[0]) for n in num_reqs_paddings} <= warmed, greedy


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_skipping_topk_topp_is_exact_at_the_default_sampling_params(dtype):
    """At top_k == 0 and top_p == 1.0 (RL rollouts sample with top_k=-1 and
    top_p=1) the no-top-k/top-p path samples exactly the tokens of the full
    path; with top-k set, skipping would change them (negative control)."""
    gen = torch.Generator().manual_seed(0)
    runner = SimpleNamespace()
    runner._apply_temperature = TPUModelRunner._apply_temperature.__get__(runner)
    sample_fn = TPUModelRunner.sample_from_logits.__wrapped__
    num_reqs, vocab = 16, 4096
    logits = (torch.randn(num_reqs, vocab, generator=gen) * 4).to(dtype)
    # Greedy rows (0.0) keep their argmax either way; the others sample at
    # unit and non-unit temperatures.
    temperatures = torch.tensor(
        [[0.0], [0.7], [1.0], [1.3]] * (num_reqs // 4), dtype=dtype
    )
    top_k = torch.zeros((num_reqs, 1), dtype=torch.int32)
    top_p = torch.ones((num_reqs, 1), dtype=torch.float32)

    scaled = runner._apply_temperature(logits, temperatures)
    assert torch.equal(apply_top_k_top_p(scaled, top_k, top_p, 0), scaled)
    for _ in range(4):
        u = torch.rand((num_reqs, vocab), dtype=torch.float32, generator=gen)
        full = sample_fn(runner, logits, temperatures, u, top_k, top_p)
        skip = sample_fn(
            runner, logits, temperatures, u, top_k, top_p, apply_topk_topp=False
        )
        assert torch.equal(full, skip)

    flat_logits = (torch.randn(num_reqs, vocab, generator=gen) * 0.1).to(dtype)
    top_5 = torch.full((num_reqs, 1), 5, dtype=torch.int32)
    u = torch.rand((num_reqs, vocab), dtype=torch.float32, generator=gen)
    ones = torch.ones((num_reqs, 1), dtype=dtype)
    # Ties at the 5th value are allowed too.
    fifth = flat_logits.float().topk(5, dim=-1).values[:, -1:]
    full = sample_fn(runner, flat_logits, ones, u, top_5, top_p)
    skip = sample_fn(runner, flat_logits, ones, u, top_5, top_p, apply_topk_topp=False)
    assert (flat_logits.float().gather(-1, full.long()) >= fifth).all()
    assert not (flat_logits.float().gather(-1, skip.long()) >= fifth).all()


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("max_logprobs", [None, 0, 3])
def test_sample_tokens_deferred_logprobs_match_the_blocking_copy(
    monkeypatch, max_logprobs, async_scheduling
):
    """Each decode chunk's gathered logprobs ride the async output copy as one
    chunk with a row per real request, in chunk order, and the step's
    logprobs equal what the former blocking per-step copy built from the same
    device tensors, for two decode chunks with padded rows and a discarded
    request. Without logprobs requested, nothing is gathered and the output's
    logprobs stay None. With async scheduling, sample_tokens returns before
    anything waits on the copy, and get_output() then returns the tokens and
    logprobs of the synchronous step."""
    monkeypatch.setattr(
        torch, "tpu", SimpleNamespace(Event=_FakeTpuEvent), raising=False
    )
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(
        tpu_runner, "has_kv_transfer_group", lambda: False, raising=False
    )
    captured = []
    from_device_chunks = tpu_runner.AsyncTPUCopyState.from_device_chunks

    def capture_from_device_chunks(*args, **kwargs):
        captured.append(kwargs.get("logprobs"))
        return from_device_chunks(*args, **kwargs)

    monkeypatch.setattr(
        tpu_runner.AsyncTPUCopyState,
        "from_device_chunks",
        capture_from_device_chunks,
    )
    g = torch.Generator().manual_seed(0)
    logits_list = [torch.randn(4, 64, generator=g), torch.randn(4, 64, generator=g)]
    num_reqs_list = [4, 2]

    gathered = []

    def run(async_scheduling):
        captured.clear()
        gathered.clear()
        runner = _sample_tokens_runner(
            logits_list,
            num_reqs_list,
            scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
            model_config=SimpleNamespace(
                max_logprobs=5 if max_logprobs == 0 else max_logprobs
            ),
            # Temperature 0: every row samples its argmax, whatever the noise.
            _build_padded_sampling_params=lambda start, end, logits: (
                torch.zeros((logits.shape[0], 1)),
                torch.zeros((logits.shape[0], 1), dtype=torch.int32),
                torch.ones((logits.shape[0], 1)),
            ),
            _sampler_topk_candidates=lambda start, end, grammar: 0,
            _sampler_applies_topk_topp=lambda: False,
        )
        runner.input_batch.max_num_logprobs = max_logprobs
        runner.input_batch.all_greedy = False
        # A partial prefill: its token is discarded.
        runner.requests["r1"].num_tokens = 2
        runner._apply_temperature = TPUModelRunner._apply_temperature.__get__(runner)
        runner.sample_from_logits_func = (
            TPUModelRunner.sample_from_logits.__wrapped__.__get__(runner)
        )

        def recording(gather):
            def record(*args, **kwargs):
                gathered.append(gather(*args, **kwargs))
                return gathered[-1]

            return record

        for name in ("gather_logprobs", "gather_sampled_token_logprobs"):
            gather = getattr(TPUModelRunner, name).__wrapped__.__get__(runner)
            setattr(runner, name, recording(gather))
        return TPUModelRunner.sample_tokens(runner, None)

    deferred = run(async_scheduling)
    if async_scheduling:
        # Nothing has waited on the copy yet; get_output() does.
        assert isinstance(deferred, AsyncTPUModelRunnerOutput)
        copy_state = deferred.copy_state
        assert not copy_state.completed
        assert copy_state.copy_ready_event.synchronized == 0
        deferred = deferred.get_output()
        assert copy_state.completed
        assert copy_state.copy_ready_event.synchronized == 1
    argmax = [
        [int(t)]
        for logits, n in zip(logits_list, num_reqs_list)
        for t in logits[:n].argmax(dim=-1)
    ]
    argmax[1] = []  # r1's token is discarded.
    assert deferred.sampled_token_ids == argmax
    (chunks,) = captured
    if max_logprobs is None:
        assert chunks == [] and gathered == []
        assert deferred.logprobs is None
    else:
        # The copied chunks are the gathered device tensors, with one row
        # start per real request, in chunk order.
        assert len(chunks) == len(gathered) == len(num_reqs_list)
        for chunk, tensors, n in zip(chunks, gathered, num_reqs_list):
            assert chunk.tensors is tensors
            assert np.array_equal(chunk.row_starts, np.arange(n))
        assert deferred.logprobs.logprob_token_ids.shape == (6, max_logprobs + 1)
        _assert_same_logprobs_lists(
            deferred.logprobs, _blocking_logprobs_lists(zip(gathered, num_reqs_list))
        )
    if async_scheduling:
        synchronous = run(async_scheduling=False)
        assert deferred.sampled_token_ids == synchronous.sampled_token_ids
        if max_logprobs is None:
            assert synchronous.logprobs is None
        else:
            _assert_same_logprobs_lists(deferred.logprobs, synchronous.logprobs)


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

    def record_u_dtype(u, _variant):
        seen_u_dtypes.append(u.dtype)

    fake_sample_from_logits = _recording_sampler(record_u_dtype)

    bf16_logits = torch.zeros((2, 16), dtype=torch.bfloat16)
    sampling_params = (
        torch.ones((2, 1), dtype=torch.bfloat16),
        torch.zeros((2, 1), dtype=torch.int32),
        torch.ones((2, 1), dtype=torch.float32),
    )

    # 1. _precompile_sample_from_logits: the full graph, the no-top-k/top-p
    # graph and the greedy graph.
    TPUModelRunner._precompile_sample_from_logits(_precompile_runner(record_u_dtype))
    assert seen_u_dtypes == [torch.float32] * 3
    seen_u_dtypes.clear()

    # 2. _sample_spec_verify_chunk (bonus_u and recover_u)
    seen_recover_dtypes: list[torch.dtype] = []

    def fake_rejection_sampler(**kwargs):
        seen_recover_dtypes.append(kwargs["recover_u"].dtype)
        return torch.zeros((2, 2), dtype=torch.int32)

    spec_runner = SimpleNamespace(
        spec_gather_bonus_and_target_logits=lambda logits, b_idx, t_idx: (
            bf16_logits,
            bf16_logits,
        ),
        _build_padded_sampling_params=lambda start, end, logits: sampling_params,
        _sampler_topk_candidates=lambda start, end, grammar: 0,
        _sampler_applies_topk_topp=lambda: True,
        _gather_spec_draft_probs=lambda md, start, end: None,
        sample_from_logits_func=fake_sample_from_logits,
        speculative_config=SimpleNamespace(num_speculative_tokens=1),
    )
    spec_runner._sample_chunk_logits = TPUModelRunner._sample_chunk_logits.__get__(
        spec_runner
    )
    spec_runner.rejection_sampler = MagicMock(side_effect=fake_rejection_sampler)
    spec_runner.rejection_sampler.synthetic_mode = False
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
    assert seen_u_dtypes == [torch.float32]
    assert seen_recover_dtypes == [torch.float32]
    seen_u_dtypes.clear()

    # 3 & 4. sample_tokens (both non-speculative and speculative non-verify chunk)
    for spec_method in (None, "ngram"):
        runner = _sample_tokens_runner(
            [bf16_logits],
            [2],
            speculative_config=(
                None
                if spec_method is None
                else SimpleNamespace(method=spec_method, num_speculative_tokens=1)
            ),
            _build_padded_sampling_params=lambda start, end, logits: sampling_params,
            _sampler_topk_candidates=lambda start, end, grammar: 0,
            _sampler_applies_topk_topp=lambda: True,
            sample_from_logits_func=fake_sample_from_logits,
        )
        runner.input_batch.all_greedy = False

        TPUModelRunner.sample_tokens(runner, None)

    assert seen_u_dtypes == [torch.float32, torch.float32]


def test_decode_metadata_cache_hit_updates_request_distribution_cpu():
    from runner_input_test_utils import (
        _make_runner,
        _scheduler_output,
    )

    runner = _make_runner(
        num_computed_tokens=[10, 10, 10, 10],
        prompt_tokens=[10, 10, 10, 10],
        scheduled_tokens=[1, 1, 1, 1],
        token_paddings=[4, 8, 16],
        max_num_reqs=4,
        pcp_size=1,
    )
    scheduler_output = _scheduler_output([1, 1, 1, 1])

    # First call: cache miss, initializes cache and sets distribution.
    TPUModelRunner._prepare_inputs(
        runner, scheduler_output, start_index=0, num_decode_reqs=4
    )
    assert torch.equal(
        runner._request_distribution_cpu,
        torch.tensor([4, 4, 4], dtype=torch.int32),
    )

    # Simulate stale CPU request distribution from intervening prefill/mixed step.
    runner._request_distribution_cpu.copy_(torch.tensor([0, 0, 4], dtype=torch.int32))

    # Second call: cache hit. Must refresh _request_distribution_cpu to [4, 4, 4].
    TPUModelRunner._prepare_inputs(
        runner, scheduler_output, start_index=0, num_decode_reqs=4
    )
    assert torch.equal(
        runner._request_distribution_cpu,
        torch.tensor([4, 4, 4], dtype=torch.int32),
    )


def _bare_rope(cls, rows: int) -> torch.nn.Module:
    """A `cls` instance holding only a `[rows, 8]` cos_sin_cache buffer;
    `_truncate_rope_caches` dispatches on the type and reads only the buffer."""
    module = cls.__new__(cls)
    torch.nn.Module.__init__(module)
    module.register_buffer("cos_sin_cache", torch.zeros(rows, 8), persistent=False)
    return module


def test_truncate_rope_caches_covers_deepseek_scaling(monkeypatch):
    """TPU_ROPE_CACHE_TRUNCATE also truncates DeepSeek-scaling caches (MLA
    YaRN and DeepSeek-V4), preserves shared buffers across both truncation and
    row-major relayout, and reaches the draft model via `_relayout_tables`."""
    from vllm.model_executor.layers.rotary_embedding import (
        DeepseekScalingRotaryEmbedding,
        RotaryEmbedding,
    )
    from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
        DeepseekV4ScalingRotaryEmbedding,
    )

    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmDeepseekScalingRotaryEmbedding,
    )

    max_len = 32
    shared_buf = torch.arange(128 * 8, dtype=torch.float32).reshape(128, 8)
    shared_a = _bare_rope(DeepseekV4ScalingRotaryEmbedding, 128)
    shared_b = _bare_rope(DeepseekV4ScalingRotaryEmbedding, 128)
    shared_a.cos_sin_cache = shared_buf
    shared_b.cos_sin_cache = shared_buf
    # Distinct sole-owner buffers stay distinct after truncation + relayout.
    sole_a = _bare_rope(DeepseekV4ScalingRotaryEmbedding, 128)
    sole_a.cos_sin_cache.fill_(1.0)
    sole_b = _bare_rope(DeepseekV4ScalingRotaryEmbedding, 128)
    sole_b.cos_sin_cache.fill_(2.0)
    model = torch.nn.ModuleDict(
        {
            "rope": _bare_rope(RotaryEmbedding, 128),
            "deepseek": _bare_rope(DeepseekScalingRotaryEmbedding, 128),
            "tpu_deepseek": _bare_rope(VllmDeepseekScalingRotaryEmbedding, 128),
            "deepseek_v4": _bare_rope(DeepseekV4ScalingRotaryEmbedding, 128),
            "sole_a": sole_a,
            "sole_b": sole_b,
            "shared_a": shared_a,
            "shared_b": shared_b,
            "short": _bare_rope(DeepseekScalingRotaryEmbedding, 16),
        }
    )
    other = torch.nn.Module()
    other.register_buffer("cos_sin_cache", torch.zeros(128, 8), persistent=False)
    model["other"] = other

    draft_shared_buf = torch.ones(128, 8)
    draft_shared_a = _bare_rope(DeepseekV4ScalingRotaryEmbedding, 128)
    draft_shared_b = _bare_rope(DeepseekV4ScalingRotaryEmbedding, 128)
    draft_shared_a.cos_sin_cache = draft_shared_buf
    draft_shared_b.cos_sin_cache = draft_shared_buf
    draft_model = torch.nn.ModuleDict(
        {
            "draft_rope": _bare_rope(DeepseekV4ScalingRotaryEmbedding, 128),
            "shared_a": draft_shared_a,
            "shared_b": draft_shared_b,
        }
    )

    relayout_calls = 0

    def fake_to_row_major(t: torch.Tensor) -> torch.Tensor:
        nonlocal relayout_calls
        relayout_calls += 1
        return t.clone()

    monkeypatch.setattr(envs, "TPU_ROPE_CACHE_TRUNCATE", True)
    monkeypatch.setattr(envs, "TPU_ROPE_CACHE_ROW_MAJOR", True)
    monkeypatch.setattr(envs, "TPU_MOE_HASH_TABLE_ROW_MAJOR", False)
    monkeypatch.setattr(runner_utils_module, "_to_row_major", fake_to_row_major)
    monkeypatch.setattr(runner_utils_module, "_install_entry_layout_pin", lambda: None)

    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.model = model
    runner.speculative_config = None
    runner.model_config = SimpleNamespace(
        is_multimodal_model=False, multimodal_config=None, max_model_len=max_len
    )

    runner._truncate_rope_caches(model)
    runner_utils_module.relayout_rope_caches(model)
    runner._relayout_tables(draft_model)

    for name in (
        "rope",
        "deepseek",
        "tpu_deepseek",
        "deepseek_v4",
        "sole_a",
        "sole_b",
        "shared_a",
        "shared_b",
    ):
        assert model[name].cos_sin_cache.shape == (max_len, 8), name
    assert model["sole_a"].cos_sin_cache is not model["sole_b"].cos_sin_cache
    assert torch.all(model["sole_a"].cos_sin_cache == 1.0)
    assert torch.all(model["sole_b"].cos_sin_cache == 2.0)
    assert model["shared_a"].cos_sin_cache is model["shared_b"].cos_sin_cache
    assert model["short"].cos_sin_cache.shape == (16, 8)
    assert model["other"].cos_sin_cache.shape == (128, 8)
    assert draft_model["draft_rope"].cos_sin_cache.shape == (max_len, 8)
    assert draft_model["shared_a"].cos_sin_cache.shape == (max_len, 8)
    assert (
        draft_model["shared_a"].cos_sin_cache is draft_model["shared_b"].cos_sin_cache
    )
    # 8 unique RoPE buffers in `model` (shared_a/shared_b share 1, plus short)
    # + 2 unique RoPE buffers in `draft_model` (draft_rope + shared_a/shared_b).
    assert relayout_calls == 10


def test_truncate_rope_caches_keeps_speculative_slack(monkeypatch):
    """Under MTP K > 1, un-clamped draft positions at the end of context reach
    `max_model_len - 2 + (K - 1) >= max_model_len`; both target and draft RoPE
    caches keep 8-row-aligned speculative slack so those rows stay in bounds."""
    from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
        DeepseekV4ScalingRotaryEmbedding,
    )

    from vllm_torchtpu import envs

    max_len = 32
    spec_k = 3
    # cdiv(32 + 3, 8) * 8 == 40 rows.
    expected_rows = 40
    untruncated = torch.arange(128 * 8, dtype=torch.float32).reshape(128, 8)

    target_rope = _bare_rope(DeepseekV4ScalingRotaryEmbedding, 128)
    target_rope.cos_sin_cache = untruncated.clone()
    model = torch.nn.ModuleDict({"rope": target_rope})

    draft_rope = _bare_rope(DeepseekV4ScalingRotaryEmbedding, 128)
    draft_rope.cos_sin_cache = untruncated.clone()
    draft_model = torch.nn.ModuleDict({"draft_rope": draft_rope})

    monkeypatch.setattr(envs, "TPU_ROPE_CACHE_TRUNCATE", True)
    monkeypatch.setattr(envs, "TPU_ROPE_CACHE_ROW_MAJOR", False)
    monkeypatch.setattr(envs, "TPU_MOE_HASH_TABLE_ROW_MAJOR", False)

    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.model = model
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=spec_k)
    runner.model_config = SimpleNamespace(
        is_multimodal_model=False, multimodal_config=None, max_model_len=max_len
    )

    runner._truncate_rope_caches(model)
    runner._relayout_tables(draft_model)

    assert model["rope"].cos_sin_cache.shape == (expected_rows, 8)
    assert draft_model["draft_rope"].cos_sin_cache.shape == (expected_rows, 8)

    # End-of-context request whose last accepted token is at max_model_len - 2:
    # K = 3 draft steps advance positions [30, 31, 32] (reaching max_model_len).
    draft_positions = torch.tensor(
        [max_len - 2 + step for step in range(spec_k)], dtype=torch.long
    )
    assert int(draft_positions.max().item()) == max_len
    torch.testing.assert_close(
        draft_model["draft_rope"].cos_sin_cache[draft_positions],
        untruncated[draft_positions],
    )


def test_precompile_timed_and_sample_tokens_share_dynamo_trace():
    """A graph traced inside _precompile_timed is reused by sample_tokens.

    Both run under no_grad even when the caller has grad enabled, so Dynamo's
    grad mode guard matches and the graph is not traced again.
    """
    from torch._dynamo.testing import CompileCounter

    counter = CompileCounter()
    compiled_add = torch.compile(lambda x: x + 1, backend=counter, fullgraph=True)
    x = torch.zeros(4)
    grad_states = []
    runner = SimpleNamespace(
        execute_model_state=None,
        _pp_is_last=False,
        _sample_tokens_pp_intermediate_stage=lambda: (
            grad_states.append(torch.is_grad_enabled()),
            compiled_add(x),
        )[-1],
        _update_num_xla_graphs=lambda _name: None,
    )
    with torch.enable_grad():
        with TPUModelRunner._precompile_timed(runner, "test_pass"):
            assert not torch.is_grad_enabled()
            compiled_add(x)
        TPUModelRunner.sample_tokens(runner, None)
        assert torch.is_grad_enabled()
    assert grad_states == [False]
    assert counter.frame_count == 1


@pytest.mark.parametrize(
    ("method_name", "use_greedy_owner"),
    [
        ("_precompile_compute_selected_logits", False),
        ("_precompile_compute_top_tokens", True),
    ],
)
def test_precompile_selected_logits_includes_spec_verify_rows(
    monkeypatch, method_name: str, use_greedy_owner: bool
):
    """Selected-logits precompile warms verify token buckets alongside req buckets."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda _out: None)

    def _run(
        *,
        num_spec_tokens: int,
        max_num_reqs: int,
        num_reqs_paddings: list[int],
        num_tokens_paddings: list[int],
        mtp_prefill_only: bool = False,
    ) -> list[tuple[int, int]]:
        seen: list[tuple[int, int]] = []

        def _capture(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            seen.append((h.shape[0], idx.shape[0]))
            return torch.zeros((idx.shape[0], 4), dtype=h.dtype)

        runner = SimpleNamespace(
            model_config=SimpleNamespace(get_hidden_size=lambda: 16),
            speculative_config=(
                SimpleNamespace(num_speculative_tokens=num_spec_tokens)
                if num_spec_tokens > 0
                else None
            ),
            _mtp_prefill_only=mtp_prefill_only,
            max_num_reqs=max_num_reqs,
            num_reqs_paddings=num_reqs_paddings,
            num_tokens_paddings=num_tokens_paddings,
            _hidden_states_dtype=torch.bfloat16,
            device=torch.device("cpu"),
            _precompile_timed=lambda _name: contextlib.nullcontext(),
            _greedy_head_owner=SimpleNamespace() if use_greedy_owner else None,
            pcp_manager=None,
            compute_selected_logits=_capture,
            compute_selected_top_tokens=_capture,
        )
        if num_spec_tokens > 0 and not mtp_prefill_only:
            max_target_rows = tpu_runner._get_padded_token_len(
                num_tokens_paddings,
                min(max_num_reqs * (num_spec_tokens + 1), num_tokens_paddings[-1]),
            )
            runner.structured_decoding_manager = SimpleNamespace(
                target_grammar_bitmask_cpu=torch.zeros((max_target_rows, 1))
            )
        runner._verify_logits_paddings = TPUModelRunner._verify_logits_paddings.__get__(
            runner
        )
        getattr(TPUModelRunner, method_name)(runner)
        return seen

    seen_nospec = _run(
        num_spec_tokens=0,
        max_num_reqs=128,
        num_reqs_paddings=[8, 16, 32, 64, 128],
        num_tokens_paddings=[128, 512],
    )
    assert max(r for _, r in seen_nospec) == 128
    assert (512, 256) not in seen_nospec
    assert (512, 512) not in seen_nospec

    seen_prefill_only = _run(
        num_spec_tokens=2,
        max_num_reqs=128,
        num_reqs_paddings=[8, 16, 32, 64, 128],
        num_tokens_paddings=[128, 512],
        mtp_prefill_only=True,
    )
    assert max(r for _, r in seen_prefill_only) == 128
    assert (512, 512) not in seen_prefill_only

    # K=2 with 128 max_num_reqs caps verify logits at 384 -> padded to 512.
    seen_k2 = _run(
        num_spec_tokens=2,
        max_num_reqs=128,
        num_reqs_paddings=[8, 16, 32, 64, 128],
        num_tokens_paddings=[128, 512],
    )
    assert (128, 128) in seen_k2
    assert max(r for t, r in seen_k2 if t == 128) == 128
    assert (512, 512) in seen_k2
    assert (512, 256) not in seen_k2

    # Non-power-of-2 max_num_reqs and token bucket (100, 384): K=2 -> 300 -> 384.
    seen_non_pow2 = _run(
        num_spec_tokens=2,
        max_num_reqs=100,
        num_reqs_paddings=[8, 16, 32, 64, 100],
        num_tokens_paddings=[128, 384, 512],
    )
    assert (128, 100) in seen_non_pow2
    assert (128, 128) in seen_non_pow2
    assert max(r for t, r in seen_non_pow2 if t == 128) == 128
    assert (384, 384) in seen_non_pow2
    assert (512, 384) in seen_non_pow2
    assert (512, 512) not in seen_non_pow2

    # Non-power-of-two token bucket below max_num_reqs absent from req paddings
    # must warm both verify rows (384) and the covering req bucket (512).
    seen_below_max_reqs = _run(
        num_spec_tokens=2,
        max_num_reqs=512,
        num_reqs_paddings=[8, 16, 32, 64, 128, 256, 512],
        num_tokens_paddings=[128, 384, 512],
    )
    assert (384, 384) in seen_below_max_reqs
    assert (384, 512) in seen_below_max_reqs

    # Token bucket below MIN_NUM_SEQS (< 8) must warm both verify rows (4)
    # and the smallest request bucket (8). Bucket 1 is never a verify logits
    # length (needs at least one draft plus its bonus), so (t, 1) is skipped.
    seen_below_min_seqs = _run(
        num_spec_tokens=2,
        max_num_reqs=128,
        num_reqs_paddings=[8, 16, 32, 64, 128],
        num_tokens_paddings=[1, 4, 128, 512],
    )
    assert (4, 4) in seen_below_min_seqs
    assert (4, 8) in seen_below_min_seqs
    assert all(r != 1 for _, r in seen_below_min_seqs)


def test_precompile_substitute_placeholder_token_matches_2d_sampled_tokens(monkeypatch):
    """_precompile_substitute_placeholder_token warms [num_reqs, 1] int64
    next_tokens matching selected_token_ids parked by non-spec sample_tokens,
    so _apply_async_token_substitution reuses the trace with no view or recompile.
    """
    from torch._dynamo.testing import CompileCounter

    from vllm_torchtpu.runner import tpu_runner as tpu_runner_mod

    counter = CompileCounter()
    orig_fn = tpu_runner_mod._substitute_placeholder_token._torchdynamo_orig_callable
    compiled_sub = torch.compile(
        orig_fn, backend=counter, fullgraph=True, dynamic=False
    )
    monkeypatch.setattr(tpu_runner_mod, "_substitute_placeholder_token", compiled_sub)
    monkeypatch.setattr(tpu_runner_mod, "synchronize_tensors", lambda _out: None)

    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True),
        num_reqs_paddings=[8],
        num_tokens_paddings=[16],
        _is_async_drafter=False,
        speculative_config=None,
        max_num_reqs=8,
        device=torch.device("cpu"),
        _fast_token_substitution=False,
        _update_num_xla_graphs=lambda _name: None,
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
    )
    runner._precompile_timed = TPUModelRunner._precompile_timed.__get__(runner)

    with torch.enable_grad():
        TPUModelRunner._precompile_substitute_placeholder_token(runner)
        assert counter.frame_count == 1

        selected = torch.tensor(
            [[101], [202], [0], [0], [0], [0], [0], [0]], dtype=torch.int64
        )
        runner._pre_async_results = SimpleNamespace(next_tokens_tpu=selected)
        input_ids = torch.zeros(16, dtype=torch.int32)
        input_ids[0] = -1
        input_ids[5] = -1
        with torch.no_grad():
            out = TPUModelRunner._apply_async_token_substitution(
                runner,
                input_ids,
                np.array([0, 5], dtype=np.int32),
                np.array([0, 1], dtype=np.int32),
            )

    assert counter.frame_count == 1
    assert int(out[0].item()) == 101
    assert int(out[5].item()) == 202


def test_load_model_eagerly_initializes_sampling_generator_before_transfers(
    monkeypatch,
):
    """load_model allocates and seeds _sampling_generator before weight loading
    so Step 0's sample_tokens never calls THPGenerator_pynew while async H2D
    transfers from _prepare_inputs are in flight.
    """
    from vllm_torchtpu.runner import tpu_runner as tpu_runner_mod

    events: list[str] = []
    real_device = torch.device

    # CPU-only CI runs without torch_tpu registering the "tpu" device backend.
    monkeypatch.setattr(
        torch,
        "device",
        lambda dev, *args, **kwargs: (
            real_device("cpu") if dev == "tpu" else real_device(dev, *args, **kwargs)
        ),
    )

    class _StopAfterModelLoad(RuntimeError):
        pass

    def spy_get_sampling_generator(self):
        events.append("init_sampling_generator")
        return TPUModelRunner._get_sampling_generator(self)

    def fake_get_tpu_quantization_config(_vllm_config):
        events.append("get_tpu_quantization_config")
        raise _StopAfterModelLoad

    monkeypatch.setattr(
        tpu_runner_mod,
        "get_tpu_quantization_config",
        fake_get_tpu_quantization_config,
    )

    runner = SimpleNamespace(
        device_config=SimpleNamespace(device=real_device("cpu")),
        device=real_device("cpu"),
        vllm_config=SimpleNamespace(device_config=None, quant_config=None),
        model_config=SimpleNamespace(quantization=None, seed=42, architecture=None),
        parallel_config=SimpleNamespace(data_parallel_index=0),
        kv_cache_manager=SimpleNamespace(),
        is_pooling_model=False,
        _sampling_generator=None,
    )
    runner._get_sampling_generator = spy_get_sampling_generator.__get__(runner)

    with pytest.raises(_StopAfterModelLoad):
        TPUModelRunner.load_model(runner)

    assert events == ["init_sampling_generator", "get_tpu_quantization_config"]
    assert isinstance(runner._sampling_generator, torch.Generator)
    assert runner._sampling_generator.initial_seed() == 42
    assert TPUModelRunner._get_sampling_generator(runner) is runner._sampling_generator


def _sampling_generator_runner(
    *,
    seed: int | None,
    data_parallel_index: int,
    rank: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        device=torch.device("cpu"),
        model_config=SimpleNamespace(seed=seed),
        parallel_config=SimpleNamespace(
            data_parallel_index=data_parallel_index,
            rank=rank,
        ),
        _sampling_generator=None,
    )


def _upstream_dp_seed(
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
    data_parallel_index: int,
) -> int:
    """Capture the seed upstream vLLM's set_random_seed derives without
    mutating process-global RNG state."""
    from vllm.platforms import current_platform
    from vllm.utils import torch_utils as vllm_torch_utils

    captured_seeds: list[int] = []
    with monkeypatch.context() as patch_ctx:
        patch_ctx.setattr(vllm_torch_utils.random, "seed", lambda _val: None)
        patch_ctx.setattr(vllm_torch_utils.np.random, "seed", lambda _val: None)
        patch_ctx.setattr(
            vllm_torch_utils.torch,
            "manual_seed",
            lambda val: captured_seeds.append(int(val)),
        )
        patch_ctx.setattr(current_platform, "manual_seed_all", lambda _val: None)
        vllm_torch_utils.set_random_seed(seed, data_parallel_index)
    assert len(captured_seeds) == 1
    return captured_seeds[0]


@pytest.mark.parametrize("base_seed", [None, 0, 42, 2**32 - 1])
def test_sampling_generator_seed_varies_across_data_parallel_indices(
    monkeypatch: pytest.MonkeyPatch,
    base_seed: int | None,
):
    """Distinct DP ranks mix data_parallel_index into the sampling seed
    matching upstream set_random_seed so DP engines do not draw identical noise."""
    normalized_seed = int(base_seed or 0)
    dp_indices = (0, 1, 2, 3)
    seeds: list[int] = []
    draws: list[torch.Tensor] = []

    for data_parallel_index in dp_indices:
        expected_seed = _upstream_dp_seed(
            monkeypatch, normalized_seed, data_parallel_index
        )
        runner = _sampling_generator_runner(
            seed=base_seed,
            data_parallel_index=data_parallel_index,
        )
        generator = TPUModelRunner._get_sampling_generator(runner)
        assert generator.initial_seed() == expected_seed
        seeds.append(generator.initial_seed())
        draws.append(torch.rand((8,), generator=generator))

    assert len(set(seeds)) == len(dp_indices)
    for first_idx in range(len(draws)):
        for second_idx in range(first_idx + 1, len(draws)):
            assert not torch.equal(draws[first_idx], draws[second_idx])


def test_sampling_generator_seed_matches_across_tp_ranks_in_same_dp_rank():
    """TP ranks within the same DP rank share data_parallel_index and stay in
    lockstep on the same sampling stream."""
    tp_rank_zero = _sampling_generator_runner(seed=42, data_parallel_index=2, rank=0)
    tp_rank_one = _sampling_generator_runner(seed=42, data_parallel_index=2, rank=1)

    gen_zero = TPUModelRunner._get_sampling_generator(tp_rank_zero)
    gen_one = TPUModelRunner._get_sampling_generator(tp_rank_one)

    assert gen_zero.initial_seed() == gen_one.initial_seed()
    assert torch.equal(
        torch.rand((8,), generator=gen_zero),
        torch.rand((8,), generator=gen_one),
    )


def test_truncate_rope_caches_suppresses_warning_when_in_graph_enabled(
    monkeypatch, caplog
):
    """When `tpu_rope_in_graph` removes raw tensor caches, skip the warning."""
    import logging

    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

    from vllm_torchtpu import rope_in_graph

    rope = _bare_rope(RotaryEmbedding, 128)
    rope._buffers.pop("cos_sin_cache", None)
    rope.cos_sin_cache = rope_in_graph.InGraphCosSinCache(
        [rope_in_graph.CosSinSegment(0, 128, (1.0, 0.5, 0.25, 0.125))],
        torch.float32,
        128,
        8,
    )
    model = torch.nn.ModuleDict({"rope": rope})

    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.model = model
    runner.speculative_config = None
    runner.model_config = SimpleNamespace(
        is_multimodal_model=False, multimodal_config=None, max_model_len=32
    )

    runner.vllm_config = SimpleNamespace(additional_config={"tpu_rope_in_graph": True})
    with caplog.at_level(
        logging.WARNING, logger="vllm.vllm_torchtpu.runner.tpu_runner"
    ):
        runner._truncate_rope_caches(model)
    assert "no position-indexed rope cache" not in caplog.text

    # Off by default: the table path expects a raw cache and warns without one.
    caplog.clear()
    runner.vllm_config = SimpleNamespace(additional_config={})
    with caplog.at_level(
        logging.WARNING, logger="vllm.vllm_torchtpu.runner.tpu_runner"
    ):
        runner._truncate_rope_caches(model)
    assert "no position-indexed rope cache" in caplog.text


def test_iter_unique_modules_visits_shared_modules_once():
    shared = torch.nn.Linear(2, 2, bias=False)
    a = torch.nn.ModuleDict({"shared": shared, "only_a": torch.nn.Identity()})
    b = torch.nn.ModuleDict({"shared": shared, "only_b": torch.nn.Identity()})

    visited = list(runner_utils_module.iter_unique_modules(a, b))
    ids = [id(mod) for _, mod in visited]
    assert len(ids) == len(set(ids))
    assert id(shared) in ids
    assert id(a["only_a"]) in ids
    assert id(b["only_b"]) in ids


class TestLogitsAtDpVocabRows:
    """TPU_DP_VOCAB_PARALLEL: every logits batch reaches the compiled logits
    program at the step's DP-wide request bucket, padded and sliced outside
    it."""

    @staticmethod
    def _runner(on, step_max_reqs=3, max_num_reqs=32):
        """A runner whose compute_selected_logits records the indices it gets
        and returns their rows of `hidden * 10`."""
        runner = SimpleNamespace(
            _dp_vocab_logits=on,
            _dp_step_max_reqs=step_max_reqs,
            max_num_reqs=max_num_reqs,
            seen=[],
        )
        runner._dp_vocab_logits_rows = TPUModelRunner._dp_vocab_logits_rows.__get__(
            runner
        )

        def compute_selected_logits(hidden, indices):
            runner.seen.append(indices)
            return hidden[indices] * 10

        runner.compute_selected_logits = compute_selected_logits
        return runner

    def test_off_passes_straight_through(self):
        runner = self._runner(False)
        hidden, indices = torch.arange(16.0).reshape(16, 1), torch.tensor([3, 7, 9])
        got = TPUModelRunner._logits_at_dp_vocab_rows(runner, hidden, indices)
        assert runner.seen == [indices]
        assert got.flatten().tolist() == [30.0, 70.0, 90.0]

    @pytest.mark.parametrize(
        "step_max_reqs, rows", [(0, 8), (3, 8), (9, 16), (17, 32), (40, 32)]
    )
    def test_rows_are_the_bucket_of_the_dp_wide_largest_chunk(
        self, step_max_reqs, rows
    ):
        """Busy and idle ranks read the same all-reduced request count, so
        they pad to the same bucket; a light step pays only for its bucket."""
        runner = self._runner(True, step_max_reqs=step_max_reqs)
        assert TPUModelRunner._dp_vocab_logits_rows(runner) == rows

    @pytest.mark.parametrize("step_max_reqs, rows", [(3, 8), (9, 16)])
    def test_pads_indices_and_slices_the_rows_back(self, step_max_reqs, rows):
        """This rank samples 3 rows; it enters the logits program at the step's
        bucket, which another rank's larger chunk (9 requests) can raise."""
        runner = self._runner(True, step_max_reqs=step_max_reqs)
        hidden = torch.arange(16.0).reshape(16, 1)
        indices = torch.tensor([3, 7, 9], dtype=torch.int32)
        got = TPUModelRunner._logits_at_dp_vocab_rows(runner, hidden, indices)
        assert runner.seen[0].tolist() == [3, 7, 9] + [0] * (rows - 3)
        assert got.flatten().tolist() == [30.0, 70.0, 90.0]

    def test_full_bucket_needs_no_pad(self):
        runner = self._runner(True, step_max_reqs=8)
        hidden, indices = torch.arange(16.0).reshape(16, 1), torch.arange(8)
        got = TPUModelRunner._logits_at_dp_vocab_rows(runner, hidden, indices)
        assert runner.seen[0] is indices
        assert got.shape == (8, 1)

    @pytest.mark.parametrize("dp_vocab, rows", [(True, 32), (False, 16)])
    def test_idle_dummy_chunk_enters_logits_at_the_dp_vocab_rows(
        self, monkeypatch, dp_vocab, rows
    ):
        """An idle DP engine's dummy chunk must enter the logits program at the
        row count busy engines pad to (`_dp_vocab_logits_rows`, the bucket
        checked above), or the lm_head's cross-engine collectives see different
        shapes and hang. Without the flag it uses the precompiled request
        bucket for the token chunk (`_prompt_logprob_rows_per_call`) rather
        than the raw `num_reqs`."""
        seen = []
        runner = _dummy_run_stand_in(
            monkeypatch, lambda **kw: (torch.zeros((16, 8)), None)
        )
        runner.max_num_reqs = 32
        runner.compute_selected_logits = lambda out, idx: seen.append(idx.shape[0])
        runner._dp_vocab_logits = dp_vocab
        runner._dp_vocab_logits_rows = lambda: 32
        TPUModelRunner._dummy_run(
            runner, num_tokens=16, num_reqs=24, num_blocks=4, dp_lockstep=True
        )
        assert seen == [rows]

    def test_rejects_a_batch_above_the_row_count(self):
        runner = self._runner(True, step_max_reqs=4)
        with pytest.raises(ValueError, match="exceeds"):
            TPUModelRunner._logits_at_dp_vocab_rows(
                runner, torch.zeros(9, 2), torch.arange(9)
            )


def _step_embeds(rows, outputs):
    """`rows` as a step's multimodal embeddings: the tensor (0 outputs), or two
    row handles splitting them, built by `concat_embeds`, into one encoder
    output or one each of two."""
    from vllm_torchtpu.runner.mm_encoder_rows import EncoderRows, concat_embeds

    if not outputs:
        return rows
    n, pad = len(rows), torch.full_like(rows, -1.0)
    # Each output with `rows` at its own offset.
    sources = [(torch.cat([pad, rows]), n), (torch.cat([rows, pad]), 0)]
    items = [
        EncoderRows(sources[i % outputs][0], part + sources[i % outputs][1])
        for i, part in enumerate(np.array_split(np.arange(n), 2))
    ]
    return concat_embeds(items, upload=lambda host: host)


def _materialize(embeds):
    """A step's embeddings as one tensor, gathered as the runner merges them."""
    if isinstance(embeds, torch.Tensor):
        return embeds
    return embeds.gather(len(embeds), len(embeds), upload=lambda host: host)


@pytest.mark.parametrize("outputs", [0, 1, 2])
def test_model_inputs_keep_the_host_multimodal_mask_alive_until_the_fence(
    monkeypatch, outputs
):
    """Models may upload `is_multimodal` with `non_blocking=True`, and TorchTPU
    does not hold the host source of an async copy, so the padded host mask
    stays registered until the next input-staging fence. Row handles reach
    the real merge gathered at the token bucket, each output's index staged
    for upload too."""
    from vllm_torchtpu.layers.adapter.multimodal_utils import (
        merge_multimodal_embeddings,
    )
    from vllm_torchtpu.runner import mm_encoder_rows

    monkeypatch.setattr(mm_encoder_rows, "synchronize_tensors", Mock())
    runner = object.__new__(TPUModelRunner)
    runner.supports_mm_inputs = True
    runner.device = torch.device("cpu")
    runner.max_num_tokens = 16
    runner._registered_h2d_sources = set()
    runner._unfenced_h2d_sources = []
    seen = {}

    def embed_input_ids(input_ids, multimodal_embeddings=None, *, is_multimodal=None):
        seen["mask"] = is_multimodal
        embeds = torch.zeros(input_ids.shape[0], 4)
        return merge_multimodal_embeddings(embeds, multimodal_embeddings, is_multimodal)

    runner.model = SimpleNamespace(embed_input_ids=embed_input_ids)
    mask = torch.tensor([False, True, True, False, False])
    input_ids = torch.zeros(8, dtype=torch.int32)
    rows = torch.arange(1.0, 9.0).reshape(2, 4)
    _, got = runner._get_model_inputs(input_ids, ([_step_embeds(rows, outputs)], mask))

    assert seen["mask"].device.type == "cpu"
    assert seen["mask"].tolist() == [False, True, True] + [False] * 5
    assert torch.equal(got[1:3], rows)
    assert not got[[0, *range(3, 8)]].any()
    # Each output's row index, the padded host mask, then the merge's staged
    # gather indices and reshaped mask.
    sources = [source for source, _ in runner._unfenced_h2d_sources]
    assert len(sources) == outputs + 3
    assert sources[outputs] is seen["mask"]
    assert sources[outputs + 1].shape == (8,)
    assert sources[outputs + 1].dtype == torch.int64
    assert sources[outputs + 1].is_contiguous()
    assert sources[outputs + 2].shape == (8, 1)
    assert sources[outputs + 2].dtype == torch.bool
    assert sources[outputs + 2].is_contiguous()
    assert torch.equal(sources[outputs + 2].reshape(-1), seen["mask"])


def test_model_inputs_merge_uploads_are_staged_without_blocking(h2d_copies):
    """On torch_tpu 0.2.1 and 0.3.0, blocking H2D copies drain all queued
    device work. `_get_model_inputs` stages the merge's gather indices and host
    mask through `stage_h2d_upload` with no blocking copy in
    `multimodal_utils.py`."""
    from vllm_torchtpu.layers.adapter.multimodal_utils import (
        merge_multimodal_embeddings,
    )

    runner = object.__new__(TPUModelRunner)
    runner.supports_mm_inputs = True
    runner.device = torch.device("meta")
    runner.max_num_tokens = 16
    runner._registered_h2d_sources = set()
    runner._unfenced_h2d_sources = []

    def embed_input_ids(input_ids, multimodal_embeddings=None, *, is_multimodal=None):
        embeds = torch.empty(input_ids.shape[0], 4, device="meta")
        return merge_multimodal_embeddings(embeds, multimodal_embeddings, is_multimodal)

    runner.model = SimpleNamespace(embed_input_ids=embed_input_ids)
    mask = torch.tensor([False, True, True, False, False])
    input_ids = torch.empty(8, dtype=torch.int32, device="meta")
    rows = torch.empty(2, 4, device="meta")

    merge_copies = h2d_copies("vllm_torchtpu/layers/adapter/multimodal_utils.py")
    runner._get_model_inputs(input_ids, ([rows], mask))
    assert merge_copies.blocking == []
    assert merge_copies.non_blocking == []

    runner._unfenced_h2d_sources.clear()
    runner_copies = h2d_copies("vllm_torchtpu/runner/tpu_runner.py")
    runner._get_model_inputs(input_ids, ([rows], mask))
    assert runner_copies.blocking == []
    assert runner_copies.non_blocking == []
    assert runner_copies.staged == [(8,), (8, 1)]


@pytest.mark.parametrize("outputs", [0, 1, 2])
@pytest.mark.parametrize(
    ("tokens", "want"),
    [
        ((0, 2), None),  # a decode chunk: no embeddings, no mask upload
        ((6, 7), None),  # text after the embeddings
        ((3, 7), (slice(1, 3), slice(3, 7))),
        ((0, 7), (slice(0, 3), slice(0, 7))),
        ((3, 5), (slice(1, 2), slice(3, 5))),  # an interior chunk
    ],
)
def test_chunk_mm_inputs_skip_chunks_without_embeddings(
    monkeypatch, tokens, want, outputs
):
    """A chunk gets the embeddings and mask of its own tokens, and none when
    it has no embeddings; row handles slice on the host."""
    from vllm_torchtpu.runner import mm_encoder_rows
    from vllm_torchtpu.runner.tpu_runner import _chunk_mm_inputs

    monkeypatch.setattr(mm_encoder_rows, "synchronize_tensors", Mock())
    mask = torch.tensor([False, False, True, False, True, True, False])
    embeds = torch.arange(6.0).reshape(3, 2)
    cumsum = np.concatenate([[0], np.cumsum(mask.numpy())])
    got = _chunk_mm_inputs(_step_embeds(embeds, outputs), mask, cumsum, *tokens)
    if want is None:
        assert got is None
    else:
        assert got is not None
        (chunk_embeds,), chunk_mask = got
        assert torch.equal(_materialize(chunk_embeds), embeds[want[0]])
        assert torch.equal(chunk_mask, mask[want[1]])


@pytest.mark.parametrize("row_handles", [True, False])
def test_row_handle_warmup_merges_fit_each_token_bucket(monkeypatch, row_handles):
    """Warm-up copies items into each smaller output size and merges row
    handles through the real merge at every encoder budget and token bucket,
    two outputs only where two placeholders fit, and only where the encoder
    keeps row handles; each merge ends with the model's warm-up hook."""
    from vllm_torchtpu.layers.adapter.multimodal_utils import (
        merge_multimodal_embeddings,
    )
    from vllm_torchtpu.runner import mm_encoder_manager, mm_encoder_rows
    from vllm_torchtpu.runner.mm_encoder_manager import MMEncoderManager

    manager = object.__new__(MMEncoderManager)
    manager.row_handles = row_handles
    manager.output_rows = {4: 4, 8: 8}
    manager.upload = lambda host: host
    manager.config = SimpleNamespace(out_hidden_size=2)
    manager.dtype = torch.float32
    merges, gathered = [], []
    gather = mm_encoder_rows.EncoderEmbeds.gather

    def record_gather(self, *args, **kwargs):
        gathered.append([part.source.shape[0] for part in self.parts])
        return gather(self, *args, **kwargs)

    monkeypatch.setattr(mm_encoder_rows.EncoderEmbeds, "gather", record_gather)

    def embed_input_ids(input_ids, multimodal_embeddings=None, *, is_multimodal=None):
        merges.append((input_ids.shape[0], int(is_multimodal.sum())))
        embeds = torch.ones(input_ids.shape[0], 2)
        return merge_multimodal_embeddings(embeds, multimodal_embeddings, is_multimodal)

    runner = object.__new__(TPUModelRunner)
    runner.encoder_cudagraph_manager = manager
    finish = Mock()
    runner.model = SimpleNamespace(
        embed_input_ids=embed_input_ids, finish_warmup_merge=finish
    )
    runner.supports_mm_inputs = True
    runner.num_tokens_paddings = [1, 8, 16]
    runner.max_num_tokens = 16
    runner.device = torch.device("cpu")
    runner._registered_h2d_sources = set()
    runner._unfenced_h2d_sources = []
    runner._wait_input_staging_fence = runner._record_input_staging_fence = Mock()
    monkeypatch.setattr(mm_encoder_rows, "synchronize_tensors", Mock())
    copies = Mock()  # `own_rows` flushes each copy alone.
    monkeypatch.setattr(mm_encoder_manager, "synchronize_tensors", copies)
    mm_encoder_rows.precompile(runner)
    per_output = [(1, 1), (8, 1), (16, 1), (8, 2)]
    assert merges == (per_output * 2 + [(16, 2)] if row_handles else [])
    # The output rows each merge reads: every budget's own, then the smallest.
    sources = [[4]] * 3 + [[4, 4]] + [[8]] * 3 + [[8, 8]] + [[4, 4]]
    assert gathered == (sources if row_handles else [])
    assert [args for args, _ in finish.call_args_list] == [(n,) for n, _ in merges]
    shapes = {args[0][0].shape for args, _ in copies.call_args_list}
    assert shapes == ({(4, 2)} if row_handles else set())


@pytest.mark.parametrize("fatal", [False, True])
def test_spec_warmup_failure_hook_decides_whether_to_raise(fatal):
    spec = FullAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    cleaned = []
    seen = []

    def execute_model(so):
        raise RuntimeError("warmup step failed")

    class Hooks(ModelHooks):
        def warmup_failure_is_fatal(self, runner, exc, *, will_retry=False):
            seen.append(exc)
            return fatal

    runner = SimpleNamespace(
        max_model_len=40960,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        kv_cache_config=SimpleNamespace(
            num_blocks=4096, kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
        execute_model=execute_model,
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda rids: cleaned.append(rids) or True,
        model_hooks=Hooks(),
        requests=_warmup_requests(),
    )
    if fatal:
        with pytest.raises(RuntimeError, match="warmup step failed"):
            TPUModelRunner._warmup_one_spec_request(runner, 256, idx=0)
    else:
        assert not TPUModelRunner._warmup_one_spec_request(runner, 256, idx=0)
    assert len(seen) == 1 and isinstance(seen[0], RuntimeError)
    assert len(cleaned) == 1  # torn down either way


@pytest.mark.parametrize("fatal", [False, True])
def test_spec_batch_warmup_failure_hook_decides_whether_to_raise(fatal):
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    cleaned = []
    seen = []

    def execute_model(so):
        raise RuntimeError("batched warmup step failed")

    class Hooks(ModelHooks):
        def warmup_failure_is_fatal(self, runner, exc, *, will_retry=False):
            seen.append(exc)
            return fatal

    runner = SimpleNamespace(
        max_model_len=256,
        max_num_tokens=256,
        num_tokens_paddings=[16, 32, 64, 128, 256],
        max_num_reqs=tpu_runner.MIN_NUM_SEQS,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
        kv_cache_config=SimpleNamespace(
            num_blocks=4096, kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
        execute_model=execute_model,
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda rids: cleaned.append(rids) or True,
        model_hooks=Hooks(),
        requests=_warmup_requests(),
    )
    if fatal:
        with pytest.raises(RuntimeError, match="batched warmup step failed"):
            TPUModelRunner._warmup_spec_batch(runner, 2, 16, short=True, mixed=True)
    else:
        TPUModelRunner._warmup_spec_batch(runner, 2, 16, short=True, mixed=True)
    assert len(seen) == 1 and isinstance(seen[0], RuntimeError)
    assert len(cleaned) == 1  # torn down either way


def test_spec_warmup_failure_is_not_fatal_by_default():
    assert ModelHooks().warmup_failure_is_fatal(object(), RuntimeError()) is False


@pytest.mark.parametrize("fatal_on", ["never", "last", "always"])
def test_spec_warmup_failure_hook_sees_the_retry(monkeypatch, fatal_on):
    """`_warmup_spec_decode` retries a failed one-request warmup once: the
    hook hears will_retry=True on the first attempt and False on the retry,
    so a model that is fatal only on the last attempt keeps the retry."""
    import contextlib

    spec = FullAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    seen = []

    def execute_model(so):
        raise RuntimeError("warmup step failed")

    class Hooks(ModelHooks):
        def warmup_failure_is_fatal(self, runner, exc, *, will_retry=False):
            seen.append(will_retry)
            return fatal_on == "always" or (fatal_on == "last" and not will_retry)

    monkeypatch.setattr(tpu_runner.envs, "SPEC_WARMUP", True)
    runner = SimpleNamespace(
        enforce_eager=False,
        _is_async_drafter=True,
        input_batch=SimpleNamespace(num_reqs=0),
        num_xla_graphs=0,
        _precompile_timed=lambda name: contextlib.nullcontext(),
        num_tokens_paddings=[256],
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        max_model_len=40960,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        kv_cache_config=SimpleNamespace(
            num_blocks=4096, kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
        execute_model=execute_model,
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda rids: True,
        model_hooks=Hooks(),
        requests=_warmup_requests(),
        _candidate_head=None,
    )
    runner._warmup_one_spec_request = TPUModelRunner._warmup_one_spec_request.__get__(
        runner
    )
    if fatal_on == "never":
        TPUModelRunner._warmup_spec_decode(runner)
        # Greedy and sampling, each a first attempt and its retry.
        assert seen == [True, False, True, False]
    else:
        with pytest.raises(RuntimeError, match="warmup step failed"):
            TPUModelRunner._warmup_spec_decode(runner)
        assert seen == ([True] if fatal_on == "always" else [True, False])


# A K=7 drafter at max_num_seqs 48: the served token
# buckets, a 8192-token budget.
SERVED_PADDINGS = [4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 384, 512]
SERVED_PADDINGS += [1024, 2048, 3072, 4096, 8192]


def _glue_runner(
    chunk_reqs: int = 48,
    max_seqs: int = 48,
    K: int = 7,
    num_tokens_paddings: list[int] = SERVED_PADDINGS,
):
    runner = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        scheduler_config=SimpleNamespace(max_num_seqs=max_seqs, async_scheduling=True),
        _is_async_drafter=True,
        max_num_reqs=max(max_seqs, tpu_runner.MIN_NUM_SEQS),
        num_reqs_max_model_len=chunk_reqs,
        num_reqs_most_model_len=None,
        most_model_len=None,
        num_tokens_paddings=num_tokens_paddings,
        uses_mrope=False,
        device=torch.device("cpu"),
        _precompile_timed=lambda name: contextlib.nullcontext(),
        _mtp_prefill_only=False,
        _token_lookback=None,
        drafter=None,
    )
    # StructuredDecodingManager's verify target rows: max_num_reqs * (1 + K)
    # padded to a token bucket.
    max_target_rows = tpu_runner._get_padded_token_len(
        num_tokens_paddings,
        min(runner.max_num_reqs * (1 + K), num_tokens_paddings[-1]),
    )
    runner.structured_decoding_manager = SimpleNamespace(
        target_grammar_bitmask_cpu=torch.zeros((max_target_rows, 1))
    )
    for name in (
        "_chunk_request_capacities",
        "_async_spec_source_rows",
        "_async_spec_glue_shapes",
        "_park_async_spec_source",
        "_verify_logits_paddings",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    return runner


def _shapes(*tensors: torch.Tensor) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
    """(shape, dtype) of each input: the compiled glue is keyed on both."""
    return tuple((tuple(t.shape), t.dtype) for t in tensors)


def _record_glue(monkeypatch) -> tuple[set, set]:
    """Record the inputs the precompile hands the compiled glue."""
    warmed_subtract: set = set()
    warmed_extract: set = set()

    def record_subtract(*args):
        warmed_subtract.add(_shapes(*args))
        return args[0], args[1]

    def record_packed(packed, num_seq, *args):
        # Non-mrope steps: seq_lens and positions packed in one input.
        warmed_subtract.add(("packed", *_shapes(packed), num_seq, *_shapes(*args)))
        return packed[:num_seq], packed[num_seq:]

    def record_extract(input_ids, logits_indices, target_logits_indices, skipped_id):
        # `skipped_id` is the drafter's token id or None, a static argument:
        # each value compiles its own program.
        shapes = _shapes(input_ids, logits_indices, target_logits_indices)
        warmed_extract.add((*shapes, skipped_id))
        return logits_indices

    monkeypatch.setattr(
        tpu_runner, "compiled_subtract_num_rejected_tokens", record_subtract
    )
    monkeypatch.setattr(tpu_runner, "compiled_subtract_rejected_packed", record_packed)
    monkeypatch.setattr(tpu_runner, "compiled_extract_draft_token_ids", record_extract)
    return warmed_subtract, warmed_extract


def test_skipped_draft_token_id_is_the_dflash_drafters():
    """Only a `DFlashProposer` declares a token for the drafts it skips: the
    runner reads it there, and reads none without one."""
    drafter = DFlashProposer.__new__(DFlashProposer)
    runner = SimpleNamespace(drafter=drafter)
    assert skipped_draft_token_id(runner) is None
    drafter.skipped_draft_token_id = 7
    assert skipped_draft_token_id(runner) == 7
    for other in (None, Eagle3Proposer.__new__(Eagle3Proposer)):
        runner = SimpleNamespace(drafter=other)
        assert skipped_draft_token_id(runner) is None


@pytest.mark.parametrize("defer", [False, True])
def test_host_drafts_read_the_skipped_mark_as_no_draft(defer):
    """With sync scheduling (or a chunk with nothing substituted) the drafts
    come from `input_ids_cpu`: the drafter's skipped mark becomes -1 there
    too, on the first and on the cached call."""
    from runner_input_test_utils import _fresh_metadata_manager

    # Two requests of 1 + 2 tokens: bonus, then two drafts each; 7 is the mark.
    input_ids = torch.tensor([5, 7, 9, 6, 8, 7], dtype=torch.int32)
    manager = _fresh_metadata_manager(torch.device("cpu"), input_ids)
    drafter = DFlashProposer.__new__(DFlashProposer)
    drafter.skipped_draft_token_id = 7
    manager.runner.drafter = drafter
    for _ in range(2):
        md = manager.get_spec_decode_metadata(
            num_draft_tokens=np.array([2, 2], dtype=np.int32),
            cu_num_scheduled_tokens=np.array([3, 6], dtype=np.int32),
            padded_num_reqs=2,
            defer_draft_token_ids=defer,
        )
        drafts = (
            md.deferred_draft_token_ids_cpu
            if defer
            else md.draft_token_ids.cpu().numpy()
        )
        np.testing.assert_array_equal(drafts[:4], [-1, 9, 8, -1])


def test_async_spec_glue_precompile_covers_every_step(monkeypatch):
    """Every step a served batch can take -- any verify request count next to
    a prefill chunk landing in any token bucket -- hands the subtract and
    extract glue a shape the precompile warmed. The real spec-decode warmup
    pairs large token buckets with one request only (a serving run compiled
    tt_jit_sub / tt_jit_index mid-serving)."""
    from runner_input_test_utils import _fresh_metadata_manager

    runner = _glue_runner()
    K = runner.speculative_config.num_speculative_tokens
    pads = runner.num_tokens_paddings
    warmed_subtract, warmed_extract = _record_glue(monkeypatch)
    TPUModelRunner._precompile_async_spec_glue(runner)

    manager = _fresh_metadata_manager(
        torch.device("cpu"), torch.zeros(pads[-1], dtype=torch.int32), pads
    )

    rows = runner._async_spec_source_rows()
    chunk_reqs = runner.num_reqs_max_model_len
    counts = [11, 15, *range(20, 32), 34, 35, *range(38, 49), 1, 8, 33]
    for num_verify in counts:
        verify_tokens = num_verify * (1 + K)
        # Decode-only, then a prefill chunk filling each larger token bucket.
        totals = [verify_tokens] + [t for t in pads if t > verify_tokens]
        for total in totals:
            num_tokens = tpu_runner._get_padded_token_len(pads, total)
            num_reqs = num_verify + (total > verify_tokens)
            if num_reqs > runner.scheduler_config.max_num_seqs:
                continue
            # `_prepare_inputs` hands every request of the chunk: a prefill
            # request has no drafts and adds its own logits row.
            drafts = [K] * num_verify
            scheduled = [1 + K] * num_verify
            if total > verify_tokens:
                drafts.append(0)
                scheduled.append(total - verify_tokens)
            md = manager.get_spec_decode_metadata(
                num_draft_tokens=np.array(drafts, dtype=np.int32),
                cu_num_scheduled_tokens=np.cumsum(np.array(scheduled, dtype=np.int32)),
                padded_num_reqs=tpu_runner._get_padded_num_reqs_with_upper_limit(
                    num_reqs, runner.max_num_reqs
                ),
            )
            final, target = md.final_logits_indices, md.target_logits_indices
            assert final.shape == target.shape
            input_ids = ((num_tokens,), torch.int32)
            # No drafter here, so serving passes no skipped mark (None).
            key = (input_ids, *_shapes(final, target), None)
            assert key in warmed_extract, (num_verify, total)
            int32 = torch.int32
            # `_stage_seq_lens_positions`: seq_lens then positions.
            assert (
                "packed",
                ((chunk_reqs + num_tokens,), int32),
                chunk_reqs,
                ((rows,), int32),
                ((chunk_reqs,), int32),
                ((num_tokens,), int32),
            ) in warmed_subtract, (num_verify, total)


@pytest.mark.parametrize(
    ("method_name", "use_greedy_owner"),
    [
        ("_precompile_compute_selected_logits", False),
        ("_precompile_compute_top_tokens", True),
    ],
)
def test_selected_logits_precompile_covers_every_spec_step(
    monkeypatch, method_name: str, use_greedy_owner: bool
):
    """Every step a served spec-decode batch can take hands selected-logits
    and top-tokens a (num_tokens, final_logits_indices.shape[0]) pair that
    precompile warmed, verified against real `get_spec_decode_metadata`."""
    from runner_input_test_utils import _fresh_metadata_manager

    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda _out: None)

    runner = _glue_runner()
    K = runner.speculative_config.num_speculative_tokens
    pads = runner.num_tokens_paddings
    warmed: set[tuple[int, int]] = set()

    def _capture(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        warmed.add((h.shape[0], idx.shape[0]))
        return torch.zeros((idx.shape[0], 4), dtype=h.dtype)

    runner.model_config = SimpleNamespace(get_hidden_size=lambda: 16)
    runner.num_reqs_paddings = tpu_runner._get_req_paddings(
        tpu_runner.MIN_NUM_SEQS, runner.max_num_reqs
    )
    runner._hidden_states_dtype = torch.bfloat16
    runner._greedy_head_owner = SimpleNamespace() if use_greedy_owner else None
    runner.pcp_manager = None
    runner.compute_selected_logits = _capture
    runner.compute_selected_top_tokens = _capture

    getattr(TPUModelRunner, method_name)(runner)

    manager = _fresh_metadata_manager(
        torch.device("cpu"), torch.zeros(pads[-1], dtype=torch.int32), pads
    )
    counts = [11, 15, *range(20, 32), 34, 35, *range(38, 49), 1, 8, 33]
    for num_verify in counts:
        verify_tokens = num_verify * (1 + K)
        totals = [verify_tokens] + [t for t in pads if t > verify_tokens]
        for total in totals:
            num_tokens = tpu_runner._get_padded_token_len(pads, total)
            num_reqs = num_verify + (total > verify_tokens)
            if num_reqs > runner.scheduler_config.max_num_seqs:
                continue
            drafts = [K] * num_verify
            scheduled = [1 + K] * num_verify
            if total > verify_tokens:
                drafts.append(0)
                scheduled.append(total - verify_tokens)
            md = manager.get_spec_decode_metadata(
                num_draft_tokens=np.array(drafts, dtype=np.int32),
                cu_num_scheduled_tokens=np.cumsum(np.array(scheduled, dtype=np.int32)),
                padded_num_reqs=tpu_runner._get_padded_num_reqs_with_upper_limit(
                    num_reqs, runner.max_num_reqs
                ),
            )
            num_rows = md.final_logits_indices.shape[0]
            assert (num_tokens, num_rows) in warmed, (
                method_name,
                num_verify,
                total,
                num_tokens,
                num_rows,
            )


def test_async_spec_glue_precompile_skips_single_logits_row(monkeypatch):
    """A token bucket of 1 (`compile_sizes` can hold 1) is never a verify
    logits length: a verify step has at least two logits rows, and the extract
    reads `target_logits_indices + 1`, past a length-1 input."""
    runner = _glue_runner(num_tokens_paddings=[1, *SERVED_PADDINGS])
    _, extract = runner._async_spec_glue_shapes()
    assert (1, 1) not in extract and all(length >= 2 for _, length in extract)
    # The logits lengths are the verify logits paddings, nothing else.
    verify = set(runner._verify_logits_paddings())
    assert {length for _, length in extract} == verify - {1}
    assert any(t == 1 for t, _ in runner._async_spec_glue_shapes()[0])
    _, warmed_extract = _record_glue(monkeypatch)
    TPUModelRunner._precompile_async_spec_glue(runner)
    assert all(shapes[1][0][0] >= 2 for shapes in warmed_extract)


@pytest.mark.parametrize("chunk_reqs", [48, 33, 20, 9])
def test_async_spec_source_rows_hold_every_chunk_split(chunk_reqs):
    """The parked substitution source and rejected counts are padded to one
    row count; it must hold every chunk split's padded rows, or a split step
    parks an odd length and the next step compiles the glue mid-serving."""
    runner = _glue_runner(chunk_reqs=chunk_reqs)
    rows = runner._async_spec_source_rows()
    max_seqs = runner.scheduler_config.max_num_seqs
    for num_reqs in range(1, max_seqs + 1):
        full, rest = divmod(num_reqs, chunk_reqs)
        chunks = [chunk_reqs] * full + ([rest] if rest else [])
        parked = sum(
            tpu_runner._get_padded_num_reqs_with_upper_limit(n, runner.max_num_reqs)
            for n in chunks
        )
        assert parked <= rows, (num_reqs, chunks)


@pytest.mark.parametrize("chunk_reqs", [48, 20, 9])
def test_park_async_spec_source_has_one_length(chunk_reqs):
    """`sample_tokens` parks the substitution source and the rejected counts
    at one length whatever chunks the step had: single chunk, several chunks,
    and a full single chunk (whose source is a flattened view, copied into a
    fresh buffer so the next step reads a plain tensor like the precompile's).
    The real values stay in front; the tail is padding."""
    runner = _glue_runner(chunk_reqs=chunk_reqs)
    K = runner.speculative_config.num_speculative_tokens
    rows = runner._async_spec_source_rows()
    bound = rows * (1 + K)
    sources = {"single_chunk": [torch.arange(8 * (1 + K), dtype=torch.int32)]}
    if chunk_reqs < runner.scheduler_config.max_num_seqs:
        # A full chunk, then the remaining requests in a second chunk.
        sources["multi_chunk"] = [
            torch.arange(n * (1 + K), dtype=torch.int32) for n in (chunk_reqs, 8)
        ]
    for name, chunks in sources.items():
        source = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
        num_rejected = torch.ones(sum(c.shape[0] for c in chunks) // (1 + K))
        parked, parked_rejected = runner._park_async_spec_source(source, num_rejected)
        assert parked.shape == (bound,), name
        assert parked_rejected.shape == (rows,), name
        assert torch.equal(parked[: source.shape[0]], source), name
        assert torch.equal(parked_rejected[: num_rejected.shape[0]], num_rejected)
    # A full chunk: already `bound` long, a view of the [rows, 1 + K] source.
    full = torch.arange(bound, dtype=torch.int32).view(rows, 1 + K).flatten()
    assert full._base is not None
    parked, parked_rejected = runner._park_async_spec_source(full, torch.ones(rows))
    assert parked.shape == (bound,) and parked._base is None
    assert torch.equal(parked, full)
    assert parked_rejected.shape == (rows,)


@pytest.mark.parametrize(
    "speculative, over_dp, drafter_cls, replayed, raises",
    [
        pytest.param(True, True, Eagle3Proposer, True, False, id="eagle_replayed"),
        pytest.param(True, True, DFlashProposer, True, False, id="dflash_replayed"),
        pytest.param(True, True, Eagle3Proposer, False, True, id="not_replayed"),
        # Any other drafter is refused, whatever it reports.
        pytest.param(True, True, NgramProposer, True, True, id="ngram"),
        pytest.param(True, True, None, None, True, id="no_drafter"),
        pytest.param(True, False, Eagle3Proposer, False, False, id="embedding_on_tp"),
        # Without speculative decoding there is no draft to check, and the
        # lm_head shards over DP with the embedding.
        pytest.param(False, True, None, None, False, id="no_speculation"),
    ],
)
def test_load_model_checks_the_draft_replays_dp_embedding_lookups(
    monkeypatch, speculative, over_dp, drafter_cls, replayed, raises
):
    """Once the draft has loaded, an embedding sharded over DP under
    speculative decoding needs an EAGLE/MTP or DFlash drafter whose forwards
    idle DP engines replay (`_dp_lockstep_sharded`), or its lookups would
    block every engine. The DP-wide logits rows follow only a sharded
    lm_head, which speculative decoding keeps on the TP group."""
    from tests.runner.test_model_hooks import patch_load_model_deps
    from vllm_torchtpu.layers.adapter import dp_vocab_parallel

    events: list = []
    patch_load_model_deps(monkeypatch, torch.nn.Linear(1, 1), events)
    monkeypatch.setattr(
        dp_vocab_parallel, "check_layers_sharded_over_dp", lambda m: over_dp
    )
    drafter = None if drafter_cls is None else object.__new__(drafter_cls)
    if drafter is not None:
        drafter._dp_lockstep_sharded = lambda: replayed
    is_async = drafter_cls in (Eagle3Proposer, DFlashProposer)
    spec = (
        SimpleNamespace(method="mtp", num_speculative_tokens=2) if speculative else None
    )
    runner = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="ToyDpVocabForCausalLM", quantization=None
        ),
        kv_cache_manager=SimpleNamespace(),
        device_config=SimpleNamespace(),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
            additional_config={},
            speculative_config=spec,
        ),
        speculative_config=spec,
        pcp_manager=None,
        load_config=None,
        mesh=None,
        lora_config=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        is_pooling_model=True,
        max_num_tokens=8,
        drafter=drafter,
        _async_drafter=drafter,
        _pp_is_last=True,
        _two_slot_ckpts=False,
        _is_async_drafter=is_async,
        _load_async_drafter=lambda: events.append("draft"),
        _relayout_tables=lambda draft_model: None,
        _resolve_bf16_moe_skip_policy=lambda: None,
        _prompt_logprobs_unsupported_reason=lambda: None,
        _resolve_static_pooler=lambda: None,
        _init_token_lookback=lambda: None,
        _initialize_pallas_kernels=lambda: None,
        _install_model_all_reduce=lambda: None,
        _arm_hier_reduce_scatter=lambda: None,
        _update_num_xla_graphs=lambda case: events.append(case),
    )

    loaded = ["load", "draft"] if is_async else ["load"]
    if raises:
        with pytest.raises(RuntimeError, match="idle DP engines replay"):
            TPUModelRunner.load_model(runner)
        assert events == loaded
    else:
        TPUModelRunner.load_model(runner)
        assert events == [*loaded, "load_model"]
        assert runner._dp_vocab_logits is (over_dp and not speculative)


def test_async_spec_glue_precompile_passes_the_drafters_skipped_mark(monkeypatch):
    """The extract glue compiles per skipped-mark value, so the precompile
    warms it with the drafter's mark, the value serving passes."""
    runner = _glue_runner()
    drafter = DFlashProposer.__new__(DFlashProposer)
    drafter.skipped_draft_token_id = 7
    runner.drafter = drafter
    _, warmed_extract = _record_glue(monkeypatch)
    TPUModelRunner._precompile_async_spec_glue(runner)
    assert warmed_extract
    assert {key[-1] for key in warmed_extract} == {7}


def test_strip_prefill_only_padding_returns_shallow_copy_without_mutating():
    """`strip_prefill_only_padding` trims all-`-1` placeholder rows crossing a
    prompt boundary for `scheduled_new_reqs` (including `prompt_embeds` with
    `prompt_token_ids=None`), leaving cached requests, non-`-1` drafts,
    decode/verify steps, intermediate/exact-end prefill chunks, and the
    original SchedulerOutput untouched."""

    @dataclasses.dataclass
    class _FakeSchedulerOutput:
        scheduled_new_reqs: list
        scheduled_cached_reqs: object
        num_scheduled_tokens: dict[str, int]
        total_num_scheduled_tokens: int
        scheduled_spec_decode_tokens: dict[str, list[int]]

    new_reqs = [
        SimpleNamespace(
            req_id="r_new",
            num_computed_tokens=0,
            prompt_len=4,
            prompt_token_ids=[1, 2, 3, 4],
        ),
        SimpleNamespace(
            req_id="r_embeds",
            num_computed_tokens=7,
            prompt_len=8,
            prompt_token_ids=None,
        ),
        SimpleNamespace(
            req_id="r_resumed",
            num_computed_tokens=9,
            prompt_len=10,
            prompt_token_ids=list(range(10)),
        ),
        SimpleNamespace(
            req_id="r_skip",
            num_computed_tokens=10,
            prompt_len=10,
            prompt_token_ids=list(range(10)),
        ),
        SimpleNamespace(
            req_id="r_real_draft",
            num_computed_tokens=9,
            prompt_len=10,
            prompt_token_ids=list(range(10)),
        ),
        SimpleNamespace(
            req_id="r_decode",
            num_computed_tokens=10,
            prompt_len=10,
            prompt_token_ids=list(range(10)),
        ),
        SimpleNamespace(
            req_id="r_mid_prefill",
            num_computed_tokens=0,
            prompt_len=10,
            prompt_token_ids=list(range(10)),
        ),
        SimpleNamespace(
            req_id="r_exact_end",
            num_computed_tokens=6,
            prompt_len=10,
            prompt_token_ids=list(range(10)),
        ),
    ]
    cached = SimpleNamespace(
        req_ids=["r_cached"],
        num_computed_tokens=[9],
    )
    orig_num = {
        "r_new": 6,
        "r_embeds": 3,
        "r_resumed": 4,
        "r_skip": 3,
        "r_real_draft": 4,
        "r_decode": 4,
        "r_mid_prefill": 4,
        "r_exact_end": 4,
        "r_cached": 4,
    }
    orig_spec = {
        "r_new": [-1, -1],
        "r_embeds": [-1, -1],
        "r_resumed": [-1, -1, -1],
        "r_skip": [-1, -1, -1],
        "r_real_draft": [42, -1, -1],
        "r_decode": [-1, -1, -1],
        "r_mid_prefill": [-1],
        "r_exact_end": [-1],
        "r_cached": [-1, -1, -1],
    }
    sched = _FakeSchedulerOutput(
        scheduled_new_reqs=new_reqs,
        scheduled_cached_reqs=cached,
        num_scheduled_tokens=dict(orig_num),
        total_num_scheduled_tokens=36,
        scheduled_spec_decode_tokens=dict(orig_spec),
    )

    out = strip_prefill_only_padding(sched)
    assert out is not sched
    # Original SchedulerOutput is untouched.
    assert sched.num_scheduled_tokens == orig_num
    assert sched.total_num_scheduled_tokens == 36
    assert sched.scheduled_spec_decode_tokens == orig_spec
    # Trimmed: r_new (0+6>4, 0+6-2<=4), r_embeds (7+3>8, 7+3-2<=8 with
    # prompt_token_ids=None), and r_resumed (9+4>10, 9+4-3<=10).
    # Kept: r_skip (n == len(drafts)), r_real_draft (non--1 draft),
    # r_decode (10+4-3=11 > 10), r_mid_prefill (0+4=4 <= 10),
    # r_exact_end (6+4==10), and r_cached (not in scheduled_new_reqs).
    assert out.num_scheduled_tokens == {
        "r_new": 4,
        "r_embeds": 1,
        "r_resumed": 1,
        "r_skip": 3,
        "r_real_draft": 4,
        "r_decode": 4,
        "r_mid_prefill": 4,
        "r_exact_end": 4,
        "r_cached": 4,
    }
    assert out.total_num_scheduled_tokens == 29
    assert set(out.scheduled_spec_decode_tokens) == {
        "r_skip",
        "r_real_draft",
        "r_decode",
        "r_mid_prefill",
        "r_exact_end",
        "r_cached",
    }
    assert out.scheduled_spec_decode_tokens["r_skip"] == [-1, -1, -1]
    assert out.scheduled_spec_decode_tokens["r_real_draft"] == [42, -1, -1]
    assert out.scheduled_spec_decode_tokens["r_decode"] == [-1, -1, -1]
    assert out.scheduled_spec_decode_tokens["r_mid_prefill"] == [-1]
    assert out.scheduled_spec_decode_tokens["r_exact_end"] == [-1]
    assert out.scheduled_spec_decode_tokens["r_cached"] == [-1, -1, -1]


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


@pytest.fixture(scope="module")
def _scheduler_model_config(tmp_path_factory):
    return _local_model_config(tmp_path_factory, config_dict=_GLM4_MOE_MTP)


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_strip_prefill_only_padding_real_scheduler_rollback(
    _scheduler_model_config, async_scheduling
):
    """Strip a real padded step emitted by `Scheduler` / `AsyncScheduler` and
    verify `update_from_output` rolls `num_computed_tokens` back to the prompt
    length and clears `num_output_placeholders`."""
    num_spec_tokens = 2
    scheduler, hasher = _build_real_scheduler(
        _scheduler_model_config,
        scheduler_cls=AsyncScheduler if async_scheduling else Scheduler,
        num_blocks=64,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        async_scheduling=async_scheduling,
        speculative_config=SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=num_spec_tokens,
            target_model_config=_scheduler_model_config,
            target_parallel_config=ParallelConfig(),
            disable_eagle_block_drop=True,
        ),
    )
    shared = list(range(500, 548))
    seed = _make_real_request("seed", 48, hasher, shared_prefix=shared)
    scheduler.add_request(seed)
    scheduler.schedule()
    assert seed.num_computed_tokens == 48
    scheduler.finish_requests("seed", RequestStatus.FINISHED_ABORTED)

    req = _make_real_request("req1", 49, hasher, shared_prefix=shared)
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
    assert req.num_computed_tokens == 49
    assert req.num_output_placeholders == 0
    assert list(req.output_token_ids) == [99]
