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
"""Two-slot GDN checkpoints on the runner side: when the mode is on, what
startup refuses, and what each verify chunk's read code update gets."""

import contextlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from model_features_test_utils import turn_on
from runner_output_test_utils import plain_step_runner, run_sample_tokens

from vllm_torchtpu.runner import chunk_sampling, gdn_two_slot, tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner


def _runner_built_by_init(monkeypatch, num_spec: int) -> TPUModelRunner:
    """A runner built by the real `TPUModelRunner.__init__` on CPU, over
    stand-in configs on the unified pool with ``num_spec`` draft tokens;
    vLLM's own `__init__` and the drafter are left out."""
    parallel_config = SimpleNamespace(
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        cp_kv_cache_interleave_size=16,
        is_moe_model=False,
        enable_expert_parallel=False,
    )
    model_config = SimpleNamespace(
        architecture="LlamaForCausalLM",
        runner_type="generate",
        enforce_eager=True,
        enable_trace_replay=False,
        quantization=None,
        get_sliding_window=lambda: None,
        get_num_layers_by_block_type=lambda _pc, _bt: 1,
        get_num_kv_heads=lambda _pc: 1,
        get_head_size=lambda: 64,
        get_vocab_size=lambda: 128,
    )
    config = SimpleNamespace(
        parallel_config=parallel_config,
        speculative_config=SimpleNamespace(
            num_speculative_tokens=num_spec, method="mtp"
        ),
        reasoning_config=None,
        kv_transfer_config=None,
        quant_config=None,
        load_config=SimpleNamespace(),
        profiler_config=SimpleNamespace(torch_profiler_dir=""),
        device_config=SimpleNamespace(device=torch.device("cpu")),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[],
            cudagraph_mode=None,
            compile_sizes=[16],
            static_forward_context={},
        ),
        model_config=model_config,
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=16),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        additional_config={},
    )

    def gpu_init(self: Any, cfg: SimpleNamespace, device: torch.device) -> None:
        self.vllm_config = cfg
        self.model_config = cfg.model_config
        self.cache_config = cfg.cache_config
        self.parallel_config = cfg.parallel_config
        self.scheduler_config = cfg.scheduler_config
        self.load_config = cfg.load_config
        self.device = device
        self.dtype = torch.bfloat16
        self.max_model_len = 64
        self.max_num_reqs = 4
        self.max_num_tokens = 16
        self.block_size = 16
        self.vocab_size = 128
        self.speculative_config = None
        self.uses_mrope = False
        self.supports_mm_inputs = False
        self.sample_from_logits = None
        self.requests = {}
        self.mesh = None
        self.drafter = None
        self.lookback_token_ids = None
        self.input_batch = SimpleNamespace(block_table=[], _tpu_spec_room_guard=True)

    monkeypatch.setattr(GPUModelRunner, "__init__", gpu_init)
    for name in ("_validate_libtpu_version", "RunnerStageTiming"):
        monkeypatch.setattr(tpu_runner, name, lambda *_a: None)
    monkeypatch.setattr(
        tpu_runner, "_torch_tpu_wrapper", lambda *_a, **_kw: contextlib.nullcontext()
    )
    for method in (
        "_update_num_xla_graphs",
        "_create_mesh_for_parallelism",
        "_init_speculative_decoding",
    ):
        monkeypatch.setattr(TPUModelRunner, method, lambda *_a: None)
    for module in (tpu_runner, gdn_two_slot):
        monkeypatch.setattr(module, "unified_kv_layout_enabled", lambda _cfg: True)
    return TPUModelRunner(
        config, torch.device("cpu"), profiler_rank=0, profiler_world_size=1
    )


@pytest.mark.parametrize("two_slot", [True, False])
def test_init_sizes_the_checkpoint_group_by_the_shared_feature(monkeypatch, two_slot):
    """`TPUModelRunner.__init__` keeps two state blocks per request under the
    shared feature `gdn_two_slot_ckpts` (3 draft tokens), else one per verify
    window position: the slot stride and the checkpoint window of the unified
    pool."""
    turn_on(monkeypatch, gdn_two_slot_ckpts=two_slot)
    runner = _runner_built_by_init(monkeypatch, num_spec=3)
    want = 2 if two_slot else 3 + 1
    assert runner._two_slot_ckpts is two_slot
    assert runner._mamba_slot_stride == want
    assert runner._mamba_ckpt_window == want


@pytest.mark.parametrize("unified", [True, False])
def test_two_slot_checkpoints_need_only_the_unified_pool(monkeypatch, unified):
    monkeypatch.setattr(gdn_two_slot, "unified_kv_layout_enabled", lambda _: unified)
    if unified:
        gdn_two_slot.check_supported(SimpleNamespace())
    else:
        with pytest.raises(ValueError, match="gdn_two_slot_ckpts"):
            gdn_two_slot.check_supported(SimpleNamespace())


@pytest.mark.parametrize(
    "setting,num_spec,on,warned",
    [
        (False, 3, False, False),
        (True, 3, True, False),
        (True, 2, True, False),
        (True, 1, False, True),
        (True, 0, False, True),
    ],
)
def test_the_mode_needs_two_drafts_and_says_when_the_setting_does_nothing(
    monkeypatch, setting, num_spec, on, warned
):
    turn_on(monkeypatch, gdn_two_slot_ckpts=setting)
    monkeypatch.setattr(gdn_two_slot, "unified_kv_layout_enabled", lambda _: True)
    warning = MagicMock()
    monkeypatch.setattr(gdn_two_slot.logger, "warning_once", warning)
    assert gdn_two_slot.enabled(SimpleNamespace(), num_spec) is on
    assert warning.called is warned
    if warned:
        assert "gdn_two_slot_ckpts" in warning.call_args.args[0]
        assert warning.call_args.args[1] == num_spec


def test_the_mode_is_refused_without_the_unified_pool(monkeypatch):
    turn_on(monkeypatch, gdn_two_slot_ckpts=True)
    monkeypatch.setattr(gdn_two_slot, "unified_kv_layout_enabled", lambda _: False)
    with pytest.raises(ValueError, match="unified KV pool"):
        gdn_two_slot.enabled(SimpleNamespace(), 3)


def test_the_megakernel_is_refused():
    gdn_two_slot.check_megakernel(None)
    with pytest.raises(ValueError, match="megakernel"):
        gdn_two_slot.check_megakernel(object())


@pytest.mark.parametrize("two_slot", [False, True])
def test_sample_tokens_hands_each_verify_chunk_its_drafts_and_boundaries(
    monkeypatch, two_slot
):
    """Two verify chunks: under two-slot checkpoints each chunk's read code
    update gets its own chunk's draft counts and window boundary positions
    and the checkpoint-position update never runs; otherwise each chunk gets
    the checkpoint-position update."""
    runner = plain_step_runner(torch.zeros(1, 8))
    st = runner.execute_model_state
    st.scheduler_output.num_scheduled_tokens = {"r0": 2, "r1": 2}
    st.logits_list = [torch.zeros(2, 8), torch.zeros(2, 8)]
    st.num_reqs_list = [1, 1]
    st.spec_decode_metadata_list = [
        SimpleNamespace(draft_lengths=torch.tensor([drafts])) for drafts in (1, 0)
    ]
    st.mamba_state_indices_list = [[torch.tensor([block])] for block in (1, 3)]
    st.mamba_window_boundaries = [torch.tensor([pos]) for pos in (1, -1)]
    batch = runner.input_batch
    batch.num_reqs, batch.req_ids = 2, ["r0", "r1"]
    batch.req_id_to_index = {"r0": 0, "r1": 1}
    batch.num_tokens_no_spec = [1, 1]
    batch.token_ids_cpu = np.zeros((2, 8), dtype=np.int32)
    runner.requests["r1"] = SimpleNamespace(
        num_computed_tokens=0, num_tokens=1, output_token_ids=[]
    )
    runner.speculative_config = SimpleNamespace(
        method="ngram", num_speculative_tokens=1
    )
    monkeypatch.setattr(
        chunk_sampling,
        "sample_spec_verify_chunk",
        lambda *_args: torch.tensor([[7, -1]]),
    )
    runner._two_slot_ckpts = two_slot
    updates, codes = [], []
    runner._update_mamba_slot_read_offsets = lambda *args: updates.append(args)
    monkeypatch.setattr(
        gdn_two_slot, "update_read_codes", lambda *args: codes.append(args)
    )

    run_sample_tokens(runner)

    assert len(codes if two_slot else updates) == 2
    assert not (updates if two_slot else codes)
    for args, indices, md, boundary in zip(
        codes or updates,
        st.mamba_state_indices_list,
        st.spec_decode_metadata_list,
        st.mamba_window_boundaries,
        strict=True,
    ):
        if two_slot:
            assert args[0] is runner and args[1] is indices and args[3] == 1
            assert args[4] is md.draft_lengths and args[5] is boundary
        else:
            assert len(args) == 3
            assert args[0] is indices and args[2] == 1


@pytest.mark.parametrize("two_slot", [False, True])
def test_hook_read_offsets_are_refused_under_two_slot_checkpoints(
    monkeypatch, two_slot
):
    """A sample_verify_chunk hook that also wrote the read offsets replaces the
    runner's update, except under two-slot checkpoints: the buffer then holds
    read codes, which the hook's checkpoint positions would corrupt."""
    runner = plain_step_runner(torch.zeros(1, 8))
    st = runner.execute_model_state
    st.scheduler_output.num_scheduled_tokens = {"r0": 2}
    st.logits_list = [torch.zeros(2, 8)]
    st.spec_decode_metadata_list = [SimpleNamespace(draft_lengths=torch.tensor([1]))]
    st.mamba_state_indices_list = [[torch.tensor([1])]]
    st.mamba_window_boundaries = [torch.tensor([-1])]
    runner.speculative_config = SimpleNamespace(
        method="ngram", num_speculative_tokens=1
    )
    owned = torch.tensor([0], dtype=torch.int32)
    monkeypatch.setattr(
        chunk_sampling,
        "sample_spec_verify_chunk",
        lambda *_args: (torch.tensor([[7, -1]]), owned),
    )
    runner._two_slot_ckpts = two_slot
    updates = []
    runner._update_mamba_slot_read_offsets = lambda *args: updates.append(args)

    if two_slot:
        with pytest.raises(RuntimeError, match="sample_verify_chunk hook"):
            run_sample_tokens(runner)
    else:
        run_sample_tokens(runner)
    assert updates == []


def _offsets_runner(num_blocks):
    return SimpleNamespace(
        mamba_slot_read_offsets=torch.zeros(num_blocks, dtype=torch.int32)
    )


def test_read_codes_after_a_verify_chunk():
    """Two-slot codes `start + 2 * pending` after a verify chunk: all
    drafts accepted -> the other block starts the next window; otherwise
    the start block does, with accepted + 1 tokens pending; requests
    without drafts committed to block 0."""
    runner = _offsets_runner(16)
    group0 = torch.tensor([1, 2, 3, 4, 5, 6, 7, 0], dtype=torch.int32)
    group1 = group0 + 8 * (group0 > 0)
    # Previous codes: start block 0, 1, 1 (+2 pending), 0, 0, 0 (+3),
    # 1 (+1).
    for group in (group0, group1):
        for i, code in enumerate((0, 1, 1 + 2 * 2, 0, 0, 2 * 3, 1 + 2 * 1)):
            runner.mamba_slot_read_offsets[int(group[i])] = code
    bad = INVALID_TOKEN_ID
    next_tokens = torch.tensor(
        [
            [1, 2, 3, 4],  # 3 drafts, all accepted
            [1, 2, 3, 4],  # 3 drafts, all accepted, from block 1
            [1, 2, bad, bad],  # 3 drafts, 1 accepted
            [1, bad, bad, bad],  # 3 drafts, none accepted
            [1, 2, bad, bad],  # 1 draft, accepted
            [1, bad, bad, bad],  # no drafts (one-token window)
            [1, 2, 3, bad],  # 3 drafts, 2 accepted (only the last rejected)
            [bad, bad, bad, bad],  # padding
        ]
    )
    drafts = torch.tensor([3, 3, 3, 3, 1, 0, 3, 0])
    no_boundary = torch.full((8,), -1)
    gdn_two_slot.update_read_codes(
        runner, [group0, group1], next_tokens, 7, drafts, no_boundary
    )
    expected = (1, 0, 1 + 2 * 2, 0 + 2 * 1, 1, 0, 1 + 2 * 3)
    for group in (group0, group1):
        got = [int(runner.mamba_slot_read_offsets[int(b)]) for b in group[:7]]
        assert got == list(expected)
    assert int(runner.mamba_slot_read_offsets[0]) == 0


def test_read_codes_when_the_window_completes_a_block():
    """A window whose last token completes a mamba block wrote its last
    state to block 0 and its start state to block 1: all drafts accepted
    -> block 0 starts the next window; otherwise block 1 does, with
    accepted + 1 tokens pending. A boundary inside the window or a
    one-token window leaves the rule unchanged."""
    runner = _offsets_runner(16)
    group0 = torch.tensor([1, 2, 3, 4, 5, 6, 7, 0], dtype=torch.int32)
    for i, code in enumerate((0, 1, 2 * 2, 1, 0, 0, 1 + 2 * 3)):
        runner.mamba_slot_read_offsets[int(group0[i])] = code
    bad = INVALID_TOKEN_ID
    next_tokens = torch.tensor(
        [
            [1, 2, 3, 4],  # all accepted, start was block 0
            [1, 2, 3, 4],  # all accepted, start was block 1
            [1, 2, bad, bad],  # 1 accepted
            [1, bad, bad, bad],  # none accepted
            [1, 2, 3, 4],  # all accepted, boundary at position 1
            [1, 2, 3, 4],  # all accepted, boundary at position 2
            [1, bad, bad, bad],  # one-token window completing a block
            [bad, bad, bad, bad],  # padding
        ]
    )
    drafts = torch.tensor([3, 3, 3, 3, 3, 3, 0, 0])
    boundary = torch.tensor([3, 3, 3, 3, 1, 2, 0, -1])
    gdn_two_slot.update_read_codes(runner, [group0], next_tokens, 7, drafts, boundary)
    expected = (0, 0, 1 + 2 * 2, 1 + 2 * 1, 1, 1, 0)
    got = [int(runner.mamba_slot_read_offsets[int(b)]) for b in group0[:7]]
    assert got == list(expected)


def test_read_codes_need_the_buffer_and_mamba_groups():
    """Like the checkpoint-position update, a no-op without the read-offset
    buffer or mamba groups."""
    next_tokens = torch.tensor([[1, 2]])
    drafts, boundary = torch.tensor([1]), torch.tensor([-1])
    gdn_two_slot.update_read_codes(
        SimpleNamespace(mamba_slot_read_offsets=None),
        [torch.tensor([1])],
        next_tokens,
        1,
        drafts,
        boundary,
    )
    runner = _offsets_runner(4)
    gdn_two_slot.update_read_codes(runner, [], next_tokens, 1, drafts, boundary)
    assert int(runner.mamba_slot_read_offsets.sum()) == 0
