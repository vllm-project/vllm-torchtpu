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
"""Runner, config, and adapter unit tests for FlashNucleus sampling."""

from __future__ import annotations

import contextlib
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.sample import flash_nucleus as flash_nucleus_ops
from vllm_torchtpu.runner import distributed_sampling
from vllm_torchtpu.runner import flash_nucleus as flash_nucleus_runner
from vllm_torchtpu.runner.tpu_runner import ExecuteModelState, TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    AsyncTPUCopyState,
    LogprobsChunk,
    logprobs_lists,
)
from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY

Config = distributed_sampling.VocabParallelSamplingConfig
Mode = flash_nucleus_ops.FlashNucleusMode


class _HeadShard(torch.nn.Module):
    def __init__(
        self,
        vocab_shard: int,
        hidden: int,
        tp_size: int,
        *,
        transposed: bool = False,
        bias: torch.Tensor | None = None,
        quantized: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_embeddings_per_partition = vocab_shard
        self.tp_size = tp_size
        shape = (hidden, vocab_shard) if transposed else (vocab_shard, hidden)
        self.weight = torch.nn.Parameter(torch.zeros(shape, dtype=dtype), False)
        if transposed:
            setattr(self, WEIGHT_FLIPPED_ATTR, True)
        self.bias = bias
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=0,
            num_org_vocab_padding=0,
            num_added_elements=0,
        )
        self.register_buffer(
            "org_vocab_start_index", torch.tensor(0, dtype=torch.int32), False
        )
        self.register_buffer(
            "num_org_vocab_padding", torch.tensor(0, dtype=torch.int32), False
        )
        self.quant_method = (
            SimpleNamespace(apply=lambda *_a: None)
            if quantized
            else UnquantizedEmbeddingMethod()
        )


class _Owner(torch.nn.Module):
    def __init__(
        self,
        head: torch.nn.Module,
        vocab_size: int,
        *,
        scale: float = 1.0,
        head_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.lm_head = head
        model_cfg = (
            None if head_dtype is None else SimpleNamespace(head_dtype=head_dtype)
        )
        with patch.object(
            lp_module,
            "get_current_vllm_config",
            return_value=SimpleNamespace(model_config=model_cfg),
        ):
            self.logits_processor = LogitsProcessor(vocab_size, scale=scale)


def _make_batch(
    *params: SamplingParams,
    vocab_size: int = 100000,
    max_num_logprobs: int | None = None,
):
    n = len(params)
    temps = torch.tensor([p.temperature for p in params], dtype=torch.float32)
    top_k = torch.tensor(
        [p.top_k if p.top_k > 0 else vocab_size for p in params], dtype=torch.int32
    )
    top_p = torch.tensor([p.top_p for p in params], dtype=torch.float32)
    return SimpleNamespace(
        num_reqs=n,
        req_ids=[f"r{i}" for i in range(n)],
        all_greedy=all(p.temperature <= 1e-5 for p in params),
        max_num_logprobs=max_num_logprobs,
        temperature_cpu_tensor=temps,
        top_k_cpu_tensor=top_k,
        top_p_cpu_tensor=top_p,
    )


def test_config_and_eligibility():
    cfg = SimpleNamespace(
        additional_config={VOCAB_PARALLEL_SAMPLING_KEY: "flash_nucleus"}
    )
    assert distributed_sampling.get_vocab_parallel_sampling_config(cfg) is (
        Config.FLASH_NUCLEUS
    )

    tp1_owner = _Owner(_HeadShard(1024, 256, tp_size=1), 1024)
    tp4_owner = _Owner(_HeadShard(1024, 256, tp_size=4), 4096)
    # FlashNucleus admits TP=1, DP+EP with TP=1, and TP>1, but rejects DP+EP with TP>1
    # and speculative decoding (for both TP=1 and TP>1).
    assert (
        distributed_sampling.resolve_flash_nucleus_owner(tp1_owner, dp_lockstep=False)
        is tp1_owner
    )
    assert (
        distributed_sampling.resolve_flash_nucleus_owner(tp1_owner, dp_lockstep=True)
        is tp1_owner
    )
    assert (
        distributed_sampling.resolve_flash_nucleus_owner(tp4_owner, dp_lockstep=False)
        is tp4_owner
    )
    assert (
        distributed_sampling.resolve_flash_nucleus_owner(tp4_owner, dp_lockstep=True)
        is None
    )
    assert (
        distributed_sampling.resolve_flash_nucleus_owner(
            tp1_owner, dp_lockstep=False, speculative=True
        )
        is None
    )
    assert (
        distributed_sampling.resolve_flash_nucleus_owner(
            tp4_owner, dp_lockstep=False, speculative=True
        )
        is None
    )


def test_inspect_head_spec_pallas_head_dtype_and_quantized_gating():
    spec_ok = flash_nucleus_ops.inspect_head_spec(
        _Owner(_HeadShard(2048, 256, tp_size=4, transposed=True), 8192, scale=0.8),
        hidden_dtype=torch.bfloat16,
    )
    assert spec_ok.can_use_direct_weight
    assert spec_ok.use_pallas
    assert spec_ok.weight_transposed
    assert spec_ok.send_candidates == 128
    assert spec_ok.merged_candidates == 512

    # Narrow shard_vocab (< 512 multiple) disables Pallas but keeps direct XLA monoid.
    spec_narrow = flash_nucleus_ops.inspect_head_spec(
        _Owner(_HeadShard(256, 256, tp_size=2), 512)
    )
    assert spec_narrow.can_use_direct_weight
    assert not spec_narrow.use_pallas

    # Quantized, biased, or mismatched head_dtype/hidden_dtype heads disable
    # the direct weight path.
    spec_quant = flash_nucleus_ops.inspect_head_spec(
        _Owner(_HeadShard(2048, 256, tp_size=2, quantized=True), 4096)
    )
    assert not spec_quant.can_use_direct_weight
    assert not spec_quant.use_pallas

    spec_bias = flash_nucleus_ops.inspect_head_spec(
        _Owner(_HeadShard(2048, 256, tp_size=2, bias=torch.zeros(2048)), 4096)
    )
    assert not spec_bias.can_use_direct_weight
    assert not spec_bias.use_pallas

    spec_fp32_head = flash_nucleus_ops.inspect_head_spec(
        _Owner(
            _HeadShard(2048, 256, tp_size=1, dtype=torch.float32),
            2048,
            head_dtype=torch.float32,
        ),
        hidden_dtype=torch.bfloat16,
    )
    assert spec_fp32_head.can_use_direct_weight
    assert spec_fp32_head.use_pallas
    assert spec_fp32_head.keep_fp32_logits

    spec_bf16_w_fp32_logits = flash_nucleus_ops.inspect_head_spec(
        _Owner(
            _HeadShard(2048, 256, tp_size=1, dtype=torch.bfloat16),
            2048,
            head_dtype=torch.float32,
        ),
        hidden_dtype=torch.bfloat16,
    )
    assert spec_bf16_w_fp32_logits.can_use_direct_weight
    assert spec_bf16_w_fp32_logits.use_pallas
    assert spec_bf16_w_fp32_logits.keep_fp32_logits
    assert not spec_ok.keep_fp32_logits

    spec_bad_fp16 = flash_nucleus_ops.inspect_head_spec(
        _Owner(
            _HeadShard(2048, 256, tp_size=1, dtype=torch.bfloat16),
            2048,
            head_dtype=torch.float16,
        ),
        hidden_dtype=torch.bfloat16,
    )
    assert not spec_bad_fp16.can_use_direct_weight
    assert not spec_bad_fp16.use_pallas

    spec_bad_downcast = flash_nucleus_ops.inspect_head_spec(
        _Owner(
            _HeadShard(2048, 256, tp_size=1, dtype=torch.float32),
            2048,
            head_dtype=torch.bfloat16,
        ),
        hidden_dtype=torch.bfloat16,
    )
    assert not spec_bad_downcast.can_use_direct_weight
    assert not spec_bad_downcast.use_pallas


def test_maybe_init_flash_nucleus_reports_prebuilt_reason(caplog):
    owner = _Owner(_HeadShard(1024, 16, tp_size=1), 1024)
    runner = SimpleNamespace(
        model=owner,
        _dp_lockstep_enabled=lambda: False,
        speculative_config=None,
        _hidden_states_dtype=torch.bfloat16,
        _distributed_sampling_owner=None,
        _flash_nucleus_spec=None,
    )
    with caplog.at_level(logging.WARNING):
        flash_nucleus_runner.maybe_init_flash_nucleus(runner)
    assert runner._distributed_sampling_owner is None
    assert runner._flash_nucleus_spec is None
    assert any("not TPU" in rec.getMessage() for rec in caplog.records)


def test_select_flash_nucleus_chunk_mode_routing_and_cap():
    ib_p = _make_batch(SamplingParams(temperature=0.8, top_k=-1, top_p=0.95))
    assert (
        distributed_sampling.select_flash_nucleus_chunk_mode(
            ib_p, 0, 1, 100000, max_topk=512
        )
        is Mode.FAST
    )

    ib_pure = _make_batch(
        SamplingParams(temperature=0.8, top_k=-1, top_p=0.95),
        SamplingParams(temperature=1.0, top_k=-1, top_p=1.0),
    )
    assert (
        distributed_sampling.select_flash_nucleus_chunk_mode(
            ib_pure, 0, 2, 100000, max_topk=512
        )
        is Mode.PURE_TEMP
    )

    ib_wide = _make_batch(SamplingParams(temperature=1.0, top_k=600, top_p=0.95))
    assert (
        distributed_sampling.select_flash_nucleus_chunk_mode(
            ib_wide, 0, 1, 100000, max_topk=512
        )
        is None
    )


def test_unpack_flash_nucleus_rng_full_32bit_seeds():
    u_all = torch.zeros((2, 12), dtype=torch.float32)
    u_all[0, -4:] = torch.tensor([0.5, 0.25, 0.75, 0.125])
    u_cand, s0, s1 = flash_nucleus_runner.unpack_rng(u_all)
    assert u_cand.shape == (2, 8)
    assert int(s0[0]) == ((0x8000 << 16) | 0x4000) - (1 << 32)
    assert int(s1[0]) == ((0xC000 << 16) | 0x2000) - (1 << 32)


def test_flash_nucleus_step_eligible_logprobs_zero():
    def _reqs(n: int, *, structured: bool = False):
        return {
            f"r{i}": SimpleNamespace(
                sampling_params=SimpleNamespace(
                    structured_outputs=object() if (structured and i == 0) else None
                )
            )
            for i in range(n)
        }

    # Unit temperature and greedy with logprobs=0 are eligible.
    ib_unit = _make_batch(
        SamplingParams(temperature=1.0, top_k=64, top_p=0.95),
        SamplingParams(temperature=0.0),
        max_num_logprobs=0,
    )
    assert distributed_sampling.flash_nucleus_step_eligible(
        ib_unit, _reqs(2), vocab_size=100000, max_topk=512
    )
    # All-greedy with logprobs=0 is also eligible (greedy_top_tokens skips logprobs).
    ib_greedy = _make_batch(SamplingParams(temperature=0.0), max_num_logprobs=0)
    assert distributed_sampling.flash_nucleus_step_eligible(
        ib_greedy, _reqs(1), vocab_size=100000, max_topk=512
    )
    # Non-unit temperature with logprobs=0 falls back to preserve raw_logprobs parity.
    ib_scaled = _make_batch(
        SamplingParams(temperature=0.8, top_p=0.95), max_num_logprobs=0
    )
    assert not distributed_sampling.flash_nucleus_step_eligible(
        ib_scaled, _reqs(1), vocab_size=100000, max_topk=512
    )
    # top_k > max_topk with logprobs=0 rejects the step so chunk widths never mix.
    ib_wide = _make_batch(
        SamplingParams(temperature=1.0, top_k=600), max_num_logprobs=0
    )
    assert not distributed_sampling.flash_nucleus_step_eligible(
        ib_wide, _reqs(1), vocab_size=100000, max_topk=512
    )
    # logprobs > 0 and structured outputs stay on full logits.
    ib_topk_lp = _make_batch(SamplingParams(temperature=1.0), max_num_logprobs=1)
    assert not distributed_sampling.flash_nucleus_step_eligible(
        ib_topk_lp, _reqs(1), vocab_size=100000, max_topk=512
    )
    assert not distributed_sampling.flash_nucleus_step_eligible(
        ib_unit, _reqs(2, structured=True), vocab_size=100000, max_topk=512
    )


@pytest.mark.parametrize("mode", list(Mode))
def test_runner_sample_flash_nucleus_pads_inactive_rows_as_greedy(mode):
    owner = _Owner(_HeadShard(1024, 16, tp_size=1), 1024)
    spec = flash_nucleus_ops.inspect_head_spec(owner)
    ib = _make_batch(
        SamplingParams(temperature=1.0, top_k=-1, top_p=0.95),
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.0, top_k=-1, top_p=0.9),
        vocab_size=1024,
    )
    ib.req_ids = ["__warmup_0__", "__warmup_1__", "__warmup_2__", None]

    seen: dict[str, tuple[torch.Tensor, tuple[int, ...], torch.Tensor]] = {}

    def _rec(name: str):
        def _fn(h, temps, _k, _p, u_all, need_rank):
            rows = h.shape[0]
            seen[name] = (temps, tuple(u_all.shape), need_rank)
            return (
                torch.full((rows, 1), 7, dtype=torch.int64),
                torch.full((rows, 1), 7, dtype=torch.int32),
                torch.full((rows, 1), -0.5, dtype=torch.float32),
                torch.full((rows,), 2, dtype=torch.int32),
            )

        return _fn

    runner = object.__new__(TPUModelRunner)
    runner._distributed_sampling_owner = owner
    runner._flash_nucleus_spec = spec
    runner.input_batch = ib
    runner.vocab_size = 1024
    runner.sample_flash_nucleus_fast = _rec("fast")
    runner.sample_flash_nucleus_pure = _rec("pure")

    out = runner._sample_distributed(
        torch.zeros((4, 16), dtype=torch.bfloat16), mode, 0, 1, None
    )
    key = "pure" if mode is Mode.PURE_TEMP else "fast"
    temps, u_shape, need_rank = seen[key]
    assert out.shape == (4, 1)
    assert u_shape == (4, flash_nucleus_runner.rng_width(spec))
    # Active row keeps 1.0; padded rows [1..3] are 0.0 (greedy) and need_rank=False.
    np.testing.assert_allclose(temps.squeeze(-1).numpy(), [1.0, 0.0, 0.0, 0.0])
    assert need_rank.tolist() == [False, False, False, False]

    tok_lp, lp_tensors = flash_nucleus_runner.sample_flash_nucleus_step(
        runner,
        torch.zeros((4, 16), dtype=torch.bfloat16),
        mode,
        0,
        1,
        None,
        needs_logprobs=True,
    )
    _, _, need_rank_lp = seen[key]
    assert need_rank_lp.tolist() == [True, False, False, False]
    assert tok_lp.shape == (4, 1)
    assert lp_tensors is not None
    assert lp_tensors.logprob_token_ids.shape == (4, 1)
    assert lp_tensors.logprob_token_ids.dtype == torch.int32
    assert lp_tensors.logprobs.shape == (4, 1)
    assert lp_tensors.selected_token_ranks.shape == (4,)
    lists = logprobs_lists([LogprobsChunk(lp_tensors, np.arange(1))], None)
    assert lists.logprob_token_ids.tolist() == [[7]]
    np.testing.assert_allclose(lists.logprobs, [[-0.5]])
    assert lists.sampled_token_ranks.tolist() == [2]

    # Non-zero cur_start_idx must still mark local chunk rows [0 : end - start].
    flash_nucleus_runner.sample_flash_nucleus_step(
        runner,
        torch.zeros((4, 16), dtype=torch.bfloat16),
        mode,
        2,
        3,
        None,
        needs_logprobs=True,
    )
    temps_off, _, need_rank_off = seen[key]
    np.testing.assert_allclose(temps_off.squeeze(-1).numpy(), [1.0, 0.0, 0.0, 0.0])
    assert need_rank_off.tolist() == [True, False, False, False]


def test_runner_sample_tokens_flash_nucleus_logprobs_zero_bypasses_gather():
    """Real TPUModelRunner.sample_tokens consumes FlashNucleus LogprobsTensors
    across multiple chunks without invoking gather_logprobs."""
    owner = _Owner(_HeadShard(1024, 16, tp_size=1), 1024)
    spec = flash_nucleus_ops.inspect_head_spec(owner)
    ib = _make_batch(
        SamplingParams(temperature=1.0, top_p=0.95, logprobs=0),
        SamplingParams(temperature=0.0, logprobs=0),
        vocab_size=1024,
        max_num_logprobs=0,
    )
    ib.req_id_to_index = {"r0": 0, "r1": 1}
    ib.num_tokens_no_spec = np.zeros(2, dtype=np.int32)
    ib.token_ids_cpu = np.zeros((2, 4), dtype=np.int32)
    requests = {
        "r0": SimpleNamespace(num_computed_tokens=1, num_tokens=2, output_token_ids=[]),
        "r1": SimpleNamespace(num_computed_tokens=1, num_tokens=2, output_token_ids=[]),
    }
    sched_out = SimpleNamespace(num_scheduled_tokens={"r0": 1, "r1": 1})

    recorded_need_ranks: list[list[bool]] = []

    def _fake_compiled(tok_val: int, lp_val: float, rk_val: int):
        def _fn(h, _t, _k, _p, _u, nr):
            recorded_need_ranks.append(nr.tolist())
            rows = h.shape[0]
            return (
                torch.full((rows, 1), tok_val, dtype=torch.int64),
                torch.full((rows, 1), tok_val, dtype=torch.int32),
                torch.full((rows, 1), lp_val, dtype=torch.float32),
                torch.full((rows,), rk_val, dtype=torch.int32),
            )

        return _fn

    runner = SimpleNamespace(
        _distributed_sampling_owner=owner,
        _flash_nucleus_spec=spec,
        input_batch=ib,
        requests=requests,
        num_prompt_logprobs={},
        vocab_size=1024,
        is_pooling_model=False,
        _is_async_drafter=False,
        _is_dspark_pd_producer=False,
        _adaptive_verification=None,
        _fence_spec_kv_under_token_copy=False,
        _routed_experts=None,
        _dp_step_other_decode=False,
        _pp_is_last=True,
        _thinking_budget=None,
        _pre_async_results=None,
        _min_tokens=SimpleNamespace(
            begin_step=lambda *_a, **_kw: None, any_in=lambda _idx: False
        ),
        _min_tokens_batch_state=lambda: {},
        _repetition_penalty=SimpleNamespace(
            begin_step=lambda *_a, **_kw: False, active=lambda _ib: False
        ),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        speculative_config=None,
        _stage_timing=MagicMock(),
        _get_sampling_generator=lambda: None,
        _update_mamba_slot_read_offsets=lambda *_a: None,
        _update_num_xla_graphs=lambda *_a: None,
        maybe_wait_for_kv_save=lambda *_a: None,
        get_finished_kv_transfers=lambda *_a: (None, None),
        _build_kv_connector_output=lambda *_a: None,
        gather_logprobs=lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("gather_logprobs must not run for FlashNucleus logprobs=0")
        ),
        sample_flash_nucleus_fast=_fake_compiled(19, -0.25, 1),
        sample_flash_nucleus_pure=_fake_compiled(23, -1.5, 4),
        execute_model_state=ExecuteModelState(
            scheduler_output=sched_out,
            logits_list=[
                torch.zeros((2, 16), dtype=torch.bfloat16),
                torch.zeros((2, 16), dtype=torch.bfloat16),
            ],
            pooler_output_list=[],
            num_reqs_list=[1, 1],
            spec_decode_metadata_list=[None, None],
            top_tokens=False,
            distributed_sampling_modes=[Mode.FAST, Mode.PURE_TEMP],
        ),
    )
    runner._stage_timing.stage.return_value = contextlib.nullcontext()
    runner._stage_timing.take_samples.return_value = ([], [])
    runner._build_padded_sampling_params = (
        TPUModelRunner._build_padded_sampling_params.__get__(runner)
    )
    runner.sample_tokens = TPUModelRunner.sample_tokens.__get__(runner)
    runner._sample_tokens_pp_intermediate_stage = (
        TPUModelRunner._sample_tokens_pp_intermediate_stage.__get__(runner)
    )

    def _host_copy(chunks_tpu, chunk_real_lens, logprobs=None):
        return AsyncTPUCopyState(
            chunks_cpu=[t.cpu() for t in chunks_tpu],
            chunk_real_lens=list(chunk_real_lens),
            copy_ready_event=SimpleNamespace(synchronize=lambda: None),
            logprobs=logprobs or None,
        )

    with patch.object(AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy):
        out = runner.sample_tokens(None)

    assert out.sampled_token_ids == [[19], [23]]
    assert out.logprobs is not None
    assert out.logprobs.logprob_token_ids.tolist() == [[19], [23]]
    np.testing.assert_allclose(out.logprobs.logprobs, [[-0.25], [-1.5]])
    assert out.logprobs.sampled_token_ranks.tolist() == [1, 4]
    assert recorded_need_ranks == [[True, False], [True, False]]


def test_precompile_flash_nucleus_warms_fast_and_pure(monkeypatch):
    monkeypatch.setattr(
        flash_nucleus_runner, "synchronize_tensors", lambda *a, **k: None
    )
    owner = _Owner(_HeadShard(1024, 16, tp_size=2), 2048)
    spec = flash_nucleus_ops.inspect_head_spec(owner)
    calls: list[tuple[str, int, int, int]] = []

    def _dummy_out(rows: int):
        return (
            torch.zeros((rows, 1), dtype=torch.int64),
            torch.zeros((rows, 1), dtype=torch.int32),
            torch.zeros((rows, 1), dtype=torch.float32),
            torch.ones((rows,), dtype=torch.int32),
        )

    @contextlib.contextmanager
    def _timed(_name: str):
        with torch.no_grad():
            yield

    runner = SimpleNamespace(
        _distributed_sampling_owner=owner,
        _flash_nucleus_spec=spec,
        get_pcp_planner=lambda: SimpleNamespace(
            uses_selected_logits_hidden_states=True
        ),
        model_config=SimpleNamespace(get_hidden_size=lambda: 16),
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.bfloat16,
        num_tokens_paddings=[8],
        num_reqs_paddings=[4, 8],
        max_num_reqs=8,
        _precompile_timed=_timed,
        sample_flash_nucleus_fast=lambda h, _t, _k, _p, u, nr: (
            calls.append(("fast", h.shape[0], u.shape[1], nr.shape[0]))
            or _dummy_out(h.shape[0])
        ),
        sample_flash_nucleus_pure=lambda h, _t, _k, _p, u, nr: (
            calls.append(("pure", h.shape[0], u.shape[1], nr.shape[0]))
            or _dummy_out(h.shape[0])
        ),
    )
    TPUModelRunner._precompile_distributed_sampling(runner)
    expected_w = flash_nucleus_runner.rng_width(spec)
    assert calls == [
        ("fast", 4, expected_w, 4),
        ("pure", 4, expected_w, 4),
        ("fast", 8, expected_w, 8),
        ("pure", 8, expected_w, 8),
    ]


@pytest.mark.tpu_test
@pytest.mark.parametrize("with_gumbel", [False, True])
@pytest.mark.parametrize(
    ("weight_dtype", "head_dtype"),
    [
        (torch.bfloat16, None),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
    ],
)
def test_sample_flash_nucleus_single_shard_compiled_on_tpu(
    with_gumbel, weight_dtype, head_dtype
):
    import torch.nn.functional as F  # noqa: PLC0415
    import torch_tpu  # noqa: F401, PLC0415

    dev = torch.device("tpu")
    head = _HeadShard(1024, 256, tp_size=1, dtype=weight_dtype)
    gen = torch.Generator().manual_seed(7)
    w = (torch.randn((1024, 256), generator=gen) * 0.5).to(weight_dtype)
    w[42, :] = 4.0
    head.weight = torch.nn.Parameter(w, False)
    owner = _Owner(head, 1024, head_dtype=head_dtype).to(dev)

    spec = flash_nucleus_ops.prebuild_for_owner(owner, hidden_dtype=torch.bfloat16)
    assert spec.ops_prebuilt
    assert spec.keep_fp32_logits is (head_dtype == torch.float32)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _run(h, t, k, p, u_all, nr):
        u_cand, s0, s1 = flash_nucleus_runner.unpack_rng(u_all)
        return flash_nucleus_ops.sample_flash_nucleus_outputs(
            owner,
            spec,
            h,
            t,
            k,
            p,
            u_cand,
            s0,
            s1,
            with_gumbel=with_gumbel,
            need_rank=nr,
        )

    h_cpu = torch.randn((8, 256), generator=gen, dtype=torch.bfloat16) * 0.4
    h_cpu[0::2] = 1.0
    t_cpu = torch.tensor([[0.0], [1.0]] * 4, dtype=torch.float32)
    h = h_cpu.to(dev)
    t = t_cpu.to(dev)
    k = torch.zeros((8, 1), dtype=torch.int32, device=dev)
    p = torch.full((8, 1), 0.95, dtype=torch.float32, device=dev)
    u_all = torch.rand(
        (8, flash_nucleus_runner.rng_width(spec)),
        dtype=torch.float32,
        device=dev,
    )
    nr = torch.ones((8,), dtype=torch.bool, device=dev)
    out_tok, out_tok_i32, out_lp, out_ranks = _run(h, t, k, p, u_all, nr)
    out_tok = out_tok.cpu()
    out_tok_i32 = out_tok_i32.cpu()
    out_lp = out_lp.cpu()
    out_ranks = out_ranks.cpu()
    assert out_tok.shape == (8, 1)
    assert out_tok.dtype == torch.int64
    assert out_tok_i32.dtype == torch.int32
    assert torch.equal(out_tok_i32.long(), out_tok)
    assert out_lp.shape == (8, 1)
    assert out_lp.dtype == torch.float32
    assert out_ranks.shape == (8,)
    assert out_ranks.dtype == torch.int32
    assert all(int(out_tok[i, 0]) == 42 for i in range(0, 8, 2))
    assert bool(((out_tok >= 0) & (out_tok < 1024)).all())

    raw_logits = h_cpu.float() @ w.float().T
    if head_dtype != torch.float32:
        raw_logits = raw_logits.to(torch.bfloat16).float()
    ref_lp = F.log_softmax(raw_logits, dim=-1).gather(-1, out_tok)
    ref_ranks = (raw_logits >= raw_logits.gather(-1, out_tok)).sum(
        dim=-1, dtype=torch.int32
    )
    np.testing.assert_allclose(out_lp.numpy(), ref_lp.numpy(), atol=1e-4)
    assert torch.equal(out_ranks, ref_ranks)
