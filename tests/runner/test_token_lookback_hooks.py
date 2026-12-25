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
"""Spec tests for TokenLookbackModel mixin and host-staged token lookback."""

import contextlib
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from runner_input_test_utils import (
    _FakeTpuEvent,
    _make_runner,
    _make_update_states_runner,
    _scheduler_output,
)

from vllm_torchtpu import utils
from vllm_torchtpu.runner.token_lookback import (
    LOOKBACK_PAD_TOKEN_ID,
    TokenLookbackBuffer,
    fill_lookback_token_ids,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncPreResults
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner


class _DummyLookbackModel(torch.nn.Module, utils.TokenLookbackModel):
    def __init__(self, *, depth: int = 3) -> None:
        super().__init__()
        self.token_lookback_depth = depth
        self.last_kwargs: dict[str, object] = {}

    def forward(
        self,
        *,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        self.last_kwargs = dict(kwargs)
        assert input_ids is not None
        return input_ids.float()


class _DummyPlainModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.last_kwargs: dict[str, object] = {}

    def forward(
        self,
        *,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        self.last_kwargs = dict(kwargs)
        assert input_ids is not None
        return input_ids.float()


def _make_batch(
    *,
    token_rows: list[list[int]],
    num_computed: list[int],
    num_prompt: list[int],
    req_ids: list[str] | None = None,
) -> SimpleNamespace:
    width = max(len(row) for row in token_rows)
    tokens = np.zeros((len(token_rows), width), dtype=np.int32)
    for row_idx, row in enumerate(token_rows):
        tokens[row_idx, : len(row)] = row
    return SimpleNamespace(
        num_reqs=len(token_rows),
        req_ids=req_ids or [f"req_{i}" for i in range(len(token_rows))],
        token_ids_cpu=tokens,
        num_computed_tokens_cpu=np.array(num_computed, dtype=np.int32),
        num_prompt_tokens=np.array(num_prompt, dtype=np.int32),
    )


def _configure_dummy_run_stubs(
    runner: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    *,
    forward_model,
    synced: list[list[torch.Tensor]] | None = None,
) -> None:
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.set_forward_context",
        lambda *_a, **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context",
        lambda *_a, **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.synchronize_tensors",
        lambda tensors=None, **_kw: (
            synced.append(list(tensors))
            if synced is not None and tensors is not None
            else None
        ),
    )
    runner.maybe_select_dummy_loras = lambda *_a, **_kw: contextlib.nullcontext()
    runner.dp_size = 1
    runner.dp_rank = 0
    runner._dp_vocab_logits = False
    runner.parallel_config.data_parallel_size = 1
    runner.parallel_config.enable_expert_parallel = False
    runner.vllm_config.compilation_config.fast_moe_cold_start = False
    runner._dp_lockstep_enabled = lambda: False
    runner._dp_num_tokens_across_dp = lambda _n: None
    runner.compute_selected_logits = lambda out, _idx: out
    runner._profile_inputs = {}
    runner.vocab_size = 128
    runner._pp_topk_buffer = None
    runner._profile_input = MethodType(TPUModelRunner._profile_input, runner)
    runner.forward_model = forward_model


def test_token_lookback_model_mixin_defaults_to_zero() -> None:
    assert utils.TokenLookbackModel.token_lookback_depth == 0


@pytest.mark.parametrize(
    ("is_mixin", "depth", "async_scheduling", "spec_k", "expected_cols"),
    [
        (True, 3, False, 0, 3),
        (True, 3, False, 3, 3),
        (True, 3, True, 3, 6),
        (True, 0, True, 3, 0),
        (False, 0, True, 3, 0),
    ],
)
def test_should_configure_lookback_staging_via_init_token_lookback(
    is_mixin: bool,
    depth: int,
    async_scheduling: bool,
    spec_k: int,
    expected_cols: int,
) -> None:
    runner = object.__new__(TPUModelRunner)
    runner.model = _DummyLookbackModel(depth=depth) if is_mixin else _DummyPlainModel()
    runner.max_num_reqs = 16
    # Large max_model_len confirms staging width depends only on depth + K.
    runner.max_model_len = 65536
    runner.device = torch.device("cpu")
    runner.vllm_config = None
    runner.scheduler_config = SimpleNamespace(async_scheduling=async_scheduling)
    runner.speculative_config = (
        SimpleNamespace(num_speculative_tokens=spec_k, method="mtp")
        if spec_k > 0
        else None
    )
    runner._pcp_enabled = False
    runner.pcp_manager = None

    TPUModelRunner._init_token_lookback(runner)
    buf = runner._token_lookback

    if expected_cols > 0:
        assert isinstance(buf, TokenLookbackBuffer)
        assert buf.depth == depth
        assert buf.cpu.shape == (16, expected_cols)
        assert buf.cpu.dtype == torch.int32
        assert buf.cpu.device.type == "cpu"
        assert torch.all(buf.cpu == LOOKBACK_PAD_TOKEN_ID)
        assert buf.dummy.shape == (16, depth)
        assert buf.dummy.dtype == torch.int32
        assert buf.dummy.device == runner.device
        assert torch.all(buf.dummy == LOOKBACK_PAD_TOKEN_ID)
        assert buf.current is None
    else:
        assert buf is None


@pytest.mark.parametrize(
    ("pcp_enabled", "has_pcp_manager"),
    [(True, False), (False, True), (True, True)],
)
def test_should_reject_token_lookback_when_pcp_enabled(
    pcp_enabled: bool,
    has_pcp_manager: bool,
) -> None:
    runner = object.__new__(TPUModelRunner)
    runner.model = _DummyLookbackModel(depth=3)
    runner.max_num_reqs = 16
    runner.device = torch.device("cpu")
    runner.scheduler_config = SimpleNamespace(async_scheduling=False)
    runner.speculative_config = None
    runner._pcp_enabled = pcp_enabled
    runner.pcp_manager = (
        SimpleNamespace(local_reqs_per_req=2) if has_pcp_manager else None
    )

    with pytest.raises(NotImplementedError, match="PCP"):
        TPUModelRunner._init_token_lookback(runner)

    # Non-lookback models (and depth=0) remain unaffected under PCP.
    for model in (_DummyPlainModel(), _DummyLookbackModel(depth=0)):
        runner.model = model
        TPUModelRunner._init_token_lookback(runner)
        assert runner._token_lookback is None


def test_should_skip_runner_config_lookups_when_model_has_no_lookback() -> None:
    """Non-lookback models (and depth=0) return before reading scheduler_config
    or PCP flags on minimal load_model test harnesses."""
    for model in (_DummyPlainModel(), _DummyLookbackModel(depth=0)):
        runner = object.__new__(TPUModelRunner)
        runner.model = model
        TPUModelRunner._init_token_lookback(runner)
        assert runner._token_lookback is None


def test_should_fill_lookback_tokens_for_prefix_chunked_and_decode() -> None:
    staging = np.zeros((4, 3), dtype=np.int32)
    batch = _make_batch(
        token_rows=[
            [10, 11, 12, 13, 14, 15],  # computed=0 -> all -1
            [20, 21, 22, 23, 24, 25],  # computed=2 -> [21, 20, -1]
            [30, 31, 32, 33, 34, 35],  # computed=4, prompt=6 -> [33, 32, 31]
            [40, 41, 42, 43, 99, 98],  # computed=6, prompt=4 -> [-1, -1, 43]
        ],
        num_computed=[0, 2, 4, 6],
        num_prompt=[6, 6, 6, 4],
    )
    assert fill_lookback_token_ids(staging, batch, num_reqs=4) is True
    assert staging.tolist() == [
        [-1, -1, -1],
        [21, 20, -1],
        [33, 32, 31],
        [-1, -1, 43],
    ]

    steady_decode = _make_batch(
        token_rows=[
            list(range(10, 20)),  # computed=8, prompt=4 -> [7, 6, 5] all >= 4
            list(range(20, 30)),  # computed=9, prompt=4 -> [8, 7, 6] all >= 4
        ],
        num_computed=[8, 9],
        num_prompt=[4, 4],
    )
    assert fill_lookback_token_ids(staging, steady_decode, num_reqs=2) is False
    assert staging.tolist() == [[-1, -1, -1]] * 4


def test_should_lift_lookback_limit_to_replay_start_across_replay_steps() -> None:
    runner = _make_update_states_runner()
    sched_out = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=None,
        kv_cache_block_copies=None,
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="resumed_step0",
                replay_start=7,
                num_computed_tokens=7,
                sampling_params=None,
                prompt_token_ids=[0] * 5,
                prefill_token_ids=[0] * 11,
                prompt_len=5,
            ),
            SimpleNamespace(
                req_id="resumed_step1",
                replay_start=7,
                num_computed_tokens=7,
                sampling_params=None,
                prompt_token_ids=[0] * 5,
                prefill_token_ids=[0] * 11,
                prompt_len=5,
            ),
            SimpleNamespace(
                req_id="resumed_past_depth",
                replay_start=7,
                num_computed_tokens=7,
                sampling_params=None,
                prompt_token_ids=[0] * 5,
                prefill_token_ids=[0] * 11,
                prompt_len=5,
            ),
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            num_computed_tokens=[],
        ),
    )
    with patch.object(GPUModelRunner, "_update_states", return_value=True):
        runner._update_states(sched_out)
    assert runner._bounded_replay is not None

    batch = _make_batch(
        token_rows=[
            list(range(10, 21)),  # resumed_step0: starts=7 == replay_start=7
            list(range(20, 31)),  # resumed_step1: starts=8 > replay_start=7
            list(range(30, 41)),  # resumed_past_depth: starts=10 >= replay_start+3
            list(range(40, 51)),  # plain_decode: no replay entry
        ],
        num_computed=[7, 8, 10, 7],
        num_prompt=[5, 5, 5, 5],
        req_ids=[
            "resumed_step0",
            "resumed_step1",
            "resumed_past_depth",
            "plain_decode",
        ],
    )
    staging = np.zeros((5, 3), dtype=np.int32)
    replay_starts = runner._bounded_replay.build_replay_starts(batch.req_ids, 0, 4, 4)
    assert (
        fill_lookback_token_ids(
            staging,
            batch,
            num_reqs=4,
            replay_starts=replay_starts,
        )
        is True
    )
    assert staging.tolist() == [
        [16, 15, 14],  # limit=max(5, 7)=7 -> pos [6, 5, 4] all visible
        [-1, 26, 25],  # pos 7 written by replay (-1); pos 6, 5 (< 7) stay visible
        [-1, -1, -1],  # starts=10 -> pos [9, 8, 7] all >= max(prompt, replay_start)=7
        [-1, -1, 44],  # plain decode -> only pos 4 (< prompt=5) visible
        [-1, -1, -1],  # inactive padded row
    ]


def test_should_lift_lookback_on_bounded_replay_through_prepare_inputs() -> None:
    """Runner-level _prepare_inputs threads BoundedReplayTracker.build_replay_starts
    into fill_lookback_token_ids so pre-replay tokens stay visible across chunks."""
    runner = _make_runner(
        num_computed_tokens=[7, 8, 10, 7],
        prompt_tokens=[5, 5, 5, 5],
        scheduled_tokens=[1, 1, 1, 1],
        token_paddings=[16],
        pcp_size=1,
        max_num_reqs=5,
    )
    runner.input_batch.token_ids_cpu = np.array(
        [
            list(range(10, 21)),  # req0: starts=7 == replay_start=7
            list(range(20, 31)),  # req1: starts=8, next chunk of replay
            list(range(30, 41)),  # req2: starts=10 >= replay_start + depth
            list(range(40, 51)),  # req3: plain decode
        ],
        dtype=np.int32,
    )
    runner._bounded_replay.replay_starts["req0"] = 7
    runner._bounded_replay.replay_starts["req1"] = 7
    runner._bounded_replay.replay_starts["req2"] = 7
    buf = TokenLookbackBuffer(max_num_reqs=5, depth=3, device=runner.device)
    runner._token_lookback = buf

    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1, 1]), 0, 4, 4)
    assert buf.current is not None
    assert buf.current.tolist() == [
        [16, 15, 14],
        [-1, 26, 25],
        [-1, -1, -1],
        [-1, -1, 44],
        [-1, -1, -1],
    ]

    # Non-zero start_index aligns build_replay_starts with [req1, req2, req3].
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1, 1]), 1, 4, 4)
    assert buf.current is not None
    assert buf.current.tolist() == [
        [-1, 26, 25],
        [-1, -1, -1],
        [-1, -1, 44],
        [-1, -1, -1],
        [-1, -1, -1],
    ]


@pytest.mark.parametrize("extra_spec_cols", [0, 3])
def test_should_return_dummy_without_upload_or_shift_on_steady_decode(
    monkeypatch: pytest.MonkeyPatch,
    extra_spec_cols: int,
) -> None:
    """When every lookback position is -1 (steady decode), prepare() returns
    the cached dummy device tensor without uploading or running shift/slice."""
    buf = TokenLookbackBuffer(
        max_num_reqs=4,
        depth=3,
        device=torch.device("cpu"),
        extra_spec_cols=extra_spec_cols,
    )
    batch = _make_batch(
        token_rows=[list(range(100, 120)), list(range(200, 220))],
        num_computed=[12, 15],  # >= prompt(4) + depth(3) + extra_spec_cols(3)
        num_prompt=[4, 4],
    )

    class _NoUploadCpuTensor:
        def __init__(self, inner: torch.Tensor) -> None:
            self._inner = inner

        def numpy(self) -> np.ndarray:
            return self._inner.numpy()

        def to(self, *_args: object, **_kwargs: object) -> torch.Tensor:
            pytest.fail("buf.cpu.to() should not run on all-pad fill")

    monkeypatch.setattr(buf, "cpu", _NoUploadCpuTensor(buf.cpu))
    monkeypatch.setattr(
        "vllm_torchtpu.runner.token_lookback.compiled_shift_lookback_token_ids",
        lambda *_a, **_kw: pytest.fail("compiled_shift should not run on all-pad fill"),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.runner.token_lookback.compiled_slice_lookback_token_ids",
        lambda *_a, **_kw: pytest.fail("compiled_slice should not run on all-pad fill"),
    )

    out_plain = buf.prepare(batch, num_reqs=2)
    assert out_plain is buf.dummy
    assert buf.current is buf.dummy

    out_with_spec = buf.prepare(
        batch,
        num_reqs=2,
        num_rejected=torch.tensor([1, 2], dtype=torch.int32),
        rejected_seq_idx=torch.tensor([0, 1], dtype=torch.int32),
    )
    assert out_with_spec is buf.dummy
    assert buf.current is buf.dummy


def test_should_not_short_circuit_when_only_extra_spec_cols_are_valid() -> None:
    """Under async spec decode, valid tokens residing solely in the extra K
    staging columns must NOT trigger the all-pad dummy fast path, because a
    rejection shift brings them into the final depth-wide window."""
    buf = TokenLookbackBuffer(
        max_num_reqs=4,
        depth=3,
        device=torch.device("cpu"),
        extra_spec_cols=3,
    )
    # opt_start=14, prompt=10 -> first depth=3 cols [13, 12, 11] are all -1,
    # while extra K=3 cols [10, 9, 8] contain valid prompt tokens [209, 208].
    batch = _make_batch(
        token_rows=[list(range(200, 216))],
        num_computed=[14],
        num_prompt=[10],
    )
    out = buf.prepare(
        batch,
        num_reqs=1,
        num_rejected=torch.tensor([3], dtype=torch.int32),
        rejected_seq_idx=torch.tensor([0], dtype=torch.int32),
    )
    assert out is not buf.dummy
    assert buf.current is out
    assert out.shape == (4, 3)
    assert out.dtype == torch.int32
    assert out.tolist() == [
        [-1, 209, 208],
        [-1, -1, -1],
        [-1, -1, -1],
        [-1, -1, -1],
    ]


def test_should_shift_lookback_for_async_spec_rejections_through_prepare_inputs() -> (
    None
):
    """Under async spec decode, _prepare_inputs stages depth+K columns and
    shifts each row on-device by the previous step's num_rejected count."""
    runner = _make_runner(
        num_computed_tokens=[12, 14, 14, 2],
        prompt_tokens=[10, 10, 10, 6],
        scheduled_tokens=[1, 1, 1, 1],
        token_paddings=[16],
        pcp_size=1,
        max_num_reqs=6,
    )
    # Exercise target_num_reqs < max_num_reqs padding in shift_lookback_token_ids.
    runner.num_reqs_max_model_len = 4
    runner.scheduler_config.async_scheduling = True
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    runner.input_batch.token_ids_cpu = np.array(
        [
            list(range(100, 116)),  # req0: P=10, opt_start=12, rejected=1 -> real=11
            list(range(200, 216)),  # req1: P=10, opt_start=14, rejected=3 -> real=11
            list(range(300, 316)),  # req2: P=10, opt_start=14, rejected=0 -> real=14
            list(range(400, 416)),  # req3: P=6, start=2, new req (idx=-1) -> shift=0
        ],
        dtype=np.int32,
    )
    runner.input_batch.num_tokens_no_spec = np.array([15, 15, 15, 6], dtype=np.int32)
    buf = TokenLookbackBuffer(
        max_num_reqs=6, depth=3, device=runner.device, extra_spec_cols=3
    )
    runner._token_lookback = buf
    # Non-identity req_id -> prev-step index mapping so indexing num_rejected
    # by batch row instead of rejected_seq_idx would fail every row.
    runner._pre_async_results = AsyncPreResults(
        req_ids=["req1", "req2", "req0"],
        next_tokens_tpu=torch.zeros((3, 4), dtype=torch.int32),
        request_seq_lens=[],
        discard_sampled_tokens_req_indices=[],
        req_id_to_index_copy={"req0": 2, "req1": 0, "req2": 1},
        spec_decode_num_rejected_tokens=torch.tensor([3, 0, 1], dtype=torch.int32),
    )

    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1, 1]), 0, 4, 4)
    shifted = buf.current
    assert shifted is not None
    assert shifted.shape == (6, 3)
    assert shifted.dtype == torch.int32
    assert shifted.tolist() == [
        [-1, 109, 108],  # real_start=11 -> [pos10(gen), pos9(p9), pos8(p8)]
        [-1, 209, 208],  # real_start=11 -> [pos10(gen), pos9(p9), pos8(p8)]
        [-1, -1, -1],  # real_start=14 -> all >= P=10
        [401, 400, -1],  # new req (rejected_seq_idx=-1) -> shift=0
        [-1, -1, -1],  # inactive row >= target_num_reqs
        [-1, -1, -1],  # inactive row >= target_num_reqs
    ]

    # Non-zero start_index maps chunk rows [req1, req2, req3] via permuted indices.
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1, 1]), 1, 4, 4)
    shifted_chunk1 = buf.current
    assert shifted_chunk1 is not None
    assert shifted_chunk1.tolist() == [
        [-1, 209, 208],  # req1 (idx 0 -> rejected=3)
        [-1, -1, -1],  # req2 (idx 1 -> rejected=0)
        [401, 400, -1],  # req3 (idx -1 -> shift=0)
        [-1, -1, -1],
        [-1, -1, -1],
        [-1, -1, -1],
    ]

    # Without pending async rejections, _prepare_inputs slices the first depth cols.
    runner._pre_async_results = None
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1, 1]), 0, 4, 4)
    unshifted = buf.current
    assert unshifted is not None
    assert unshifted.shape == (6, 3)
    assert unshifted.tolist() == [
        [-1, -1, 109],  # unshifted start=12 -> [pos11, pos10, pos9(p9)]
        [-1, -1, -1],
        [-1, -1, -1],
        [401, 400, -1],
        [-1, -1, -1],
        [-1, -1, -1],
    ]


def test_should_forward_lookback_kwarg_only_when_staged() -> None:
    model = _DummyLookbackModel(depth=2)
    lookback = torch.tensor([[10, 11], [-1, -1]], dtype=torch.int32)
    buf = TokenLookbackBuffer(max_num_reqs=2, depth=2, device=torch.device("cpu"))
    buf.current = lookback
    runner = SimpleNamespace(model=model, _megakernel=None, _token_lookback=buf)
    ids = torch.tensor([1, 2], dtype=torch.int32)
    pos = torch.tensor([0, 1], dtype=torch.int32)

    out, aux = TPUModelRunner.forward_model(runner, ids, pos)
    assert aux is None
    assert torch.equal(out, ids.float())
    assert model.last_kwargs["lookback_token_ids"] is lookback

    buf.current = None
    TPUModelRunner.forward_model(runner, ids, pos)
    assert "lookback_token_ids" not in model.last_kwargs

    runner._token_lookback = None
    TPUModelRunner.forward_model(runner, ids, pos)
    assert "lookback_token_ids" not in model.last_kwargs


def test_should_stage_chunked_lookback_and_fence_across_chunks_and_dummy_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two chunks with async_scheduling=False share the runner's input staging
    fence, and _dummy_run reuses a cached all-pad tensor without touching the
    CPU staging buffer."""
    _FakeTpuEvent.instances.clear()
    monkeypatch.setattr(
        torch, "tpu", SimpleNamespace(Event=_FakeTpuEvent), raising=False
    )
    runner = _make_runner(
        num_computed_tokens=[2, 4, 3],
        prompt_tokens=[6, 6, 6],
        scheduled_tokens=[1, 1, 1],
        token_paddings=[16],
        pcp_size=1,
        max_num_reqs=4,
    )
    runner.scheduler_config.async_scheduling = False
    runner._input_staging_fence = None
    runner._wait_input_staging_fence = MethodType(
        TPUModelRunner._wait_input_staging_fence, runner
    )
    runner._record_input_staging_fence = MethodType(
        TPUModelRunner._record_input_staging_fence, runner
    )
    runner.input_batch.token_ids_cpu = np.array(
        [
            [10, 11, 12, 13, 14, 15],
            [20, 21, 22, 23, 24, 25],
            [30, 31, 32, 33, 34, 35],
        ],
        dtype=np.int32,
    )
    runner.input_batch.num_tokens_no_spec = np.array([6, 6, 6], dtype=np.int32)
    buf = TokenLookbackBuffer(max_num_reqs=4, depth=3, device=runner.device)
    runner._token_lookback = buf

    # Chunk 0 (start_index=0): all 3 requests [0, 1, 2] staged and fenced.
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1]), 0, 3, 3)
    assert buf.current is not None
    chunk0_tensor = buf.current.clone()
    assert chunk0_tensor.tolist() == [
        [11, 10, -1],
        [23, 22, 21],
        [32, 31, 30],
        [-1, -1, -1],
    ]
    TPUModelRunner._record_input_staging_fence(runner)
    assert len(_FakeTpuEvent.instances) == 1
    assert _FakeTpuEvent.instances[0].synchronized == 0

    # Chunk 1 (start_index=1): waits on chunk 0's fence before rewriting CPU buffer.
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1]), 1, 3, 3)
    assert _FakeTpuEvent.instances[0].synchronized == 1
    chunk1_tensor = buf.current
    assert chunk1_tensor is not None
    assert chunk1_tensor.tolist() == [
        [23, 22, 21],
        [32, 31, 30],
        [-1, -1, -1],
        [-1, -1, -1],
    ]
    assert chunk0_tensor.tolist()[0] == [11, 10, -1]
    TPUModelRunner._record_input_staging_fence(runner)

    # Dummy run (profiling=True): reuses cached all-pad device tensor without
    # modifying buf.cpu, records fence before forward_model, and includes
    # buf.current in synchronize_tensors.
    synced: list[list[torch.Tensor]] = []
    seen_dummy_lb: list[torch.Tensor | None] = []
    chunk1_cpu_snapshot = buf.cpu.clone()

    def _capture_forward(*, positions, **_kw):
        assert runner._input_staging_fence is _FakeTpuEvent.instances[-1]
        seen_dummy_lb.append(buf.current)
        return torch.zeros((positions.shape[-1], 4), dtype=torch.float32), None

    _configure_dummy_run_stubs(
        runner, monkeypatch, forward_model=_capture_forward, synced=synced
    )
    TPUModelRunner._dummy_run(runner, 8, 4, 2, use_max_model_len=True, profile_prefix=0)
    assert _FakeTpuEvent.instances[1].synchronized == 1
    assert len(_FakeTpuEvent.instances) == 3
    dummy_lb = seen_dummy_lb[0]
    assert isinstance(dummy_lb, torch.Tensor)
    assert dummy_lb is buf.dummy
    assert dummy_lb.shape == (4, 3)
    assert torch.all(dummy_lb == LOOKBACK_PAD_TOKEN_ID)
    assert torch.equal(buf.cpu, chunk1_cpu_snapshot)
    assert any(any(t is dummy_lb for t in group) for group in synced)

    # A second dummy run reuses the exact cached device tensor object.
    TPUModelRunner._dummy_run(runner, 8, 4, 2, use_max_model_len=True, profile_prefix=0)
    assert seen_dummy_lb[1] is dummy_lb


@pytest.mark.tpu_test
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_should_stage_fenced_lookback_on_tpu(async_scheduling: bool) -> None:
    import torch_tpu  # noqa: F401

    dev = torch.device("tpu:0")
    runner = _make_runner(
        num_computed_tokens=[2, 4],
        prompt_tokens=[6, 6],
        scheduled_tokens=[1, 1],
        token_paddings=[16],
        pcp_size=1,
        max_num_reqs=4,
    )
    runner.device = dev
    runner.scheduler_config.async_scheduling = async_scheduling
    runner._input_staging_fence = None
    runner._wait_input_staging_fence = MethodType(
        TPUModelRunner._wait_input_staging_fence, runner
    )
    runner._record_input_staging_fence = MethodType(
        TPUModelRunner._record_input_staging_fence, runner
    )
    runner.input_batch.token_ids_cpu = np.array(
        [[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25]],
        dtype=np.int32,
    )
    runner.input_batch.num_tokens_no_spec = np.array([6, 6], dtype=np.int32)
    buf = TokenLookbackBuffer(max_num_reqs=4, depth=3, device=dev)
    runner._token_lookback = buf

    # Chunk 0 (start_index=0) uploaded to TPU and fenced via real torch.tpu.Event.
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1]), 0, 2, 2)
    first_tpu = buf.current
    assert first_tpu is not None
    assert first_tpu.device.type == "tpu"
    TPUModelRunner._record_input_staging_fence(runner)
    assert runner._input_staging_fence is not None

    # Chunk 1 (start_index=1) waits on chunk 0's TPU event, writes row 1, and
    # produces a separate TPU tensor without corrupting chunk 0's TPU tensor.
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1]), 1, 2, 2)
    second_tpu = buf.current
    assert second_tpu is not None
    assert second_tpu.device.type == "tpu"
    TPUModelRunner._record_input_staging_fence(runner)
    TPUModelRunner._wait_input_staging_fence(runner)

    assert first_tpu.cpu().tolist() == [
        [11, 10, -1],
        [23, 22, 21],
        [-1, -1, -1],
        [-1, -1, -1],
    ]
    assert second_tpu.cpu().tolist() == [
        [23, 22, 21],
        [-1, -1, -1],
        [-1, -1, -1],
        [-1, -1, -1],
    ]


@pytest.mark.tpu_test
def test_should_shift_lookback_for_async_spec_rejections_on_tpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch_tpu  # noqa: F401

    from vllm_torchtpu.runner import token_lookback as tl_mod

    compiled_calls: list[str] = []
    orig_shift_tpu = tl_mod._shift_lookback_token_ids_tpu
    orig_slice_tpu = tl_mod._slice_lookback_token_ids_tpu

    def _spy_shift_tpu(*args):
        compiled_calls.append("shift")
        return orig_shift_tpu(*args)

    def _spy_slice_tpu(*args):
        compiled_calls.append("slice")
        return orig_slice_tpu(*args)

    monkeypatch.setattr(tl_mod, "_shift_lookback_token_ids_tpu", _spy_shift_tpu)
    monkeypatch.setattr(tl_mod, "_slice_lookback_token_ids_tpu", _spy_slice_tpu)

    dev = torch.device("tpu:0")
    runner = _make_runner(
        num_computed_tokens=[12, 14, 14, 2],
        prompt_tokens=[10, 10, 10, 6],
        scheduled_tokens=[1, 1, 1, 1],
        token_paddings=[16],
        pcp_size=1,
        max_num_reqs=6,
    )
    runner.device = dev
    runner.num_reqs_max_model_len = 4
    runner.scheduler_config.async_scheduling = True
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    runner.input_batch.token_ids_cpu = np.array(
        [
            list(range(100, 116)),
            list(range(200, 216)),
            list(range(300, 316)),
            list(range(400, 416)),
        ],
        dtype=np.int32,
    )
    runner.input_batch.num_tokens_no_spec = np.array([15, 15, 15, 6], dtype=np.int32)
    buf = TokenLookbackBuffer(max_num_reqs=6, depth=3, device=dev, extra_spec_cols=3)
    runner._token_lookback = buf
    runner._pre_async_results = AsyncPreResults(
        req_ids=["req1", "req2", "req0"],
        next_tokens_tpu=torch.zeros((3, 4), dtype=torch.int32, device=dev),
        request_seq_lens=[],
        discard_sampled_tokens_req_indices=[],
        req_id_to_index_copy={"req0": 2, "req1": 0, "req2": 1},
        spec_decode_num_rejected_tokens=torch.tensor(
            [3, 0, 1], dtype=torch.int32, device=dev
        ),
    )

    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1, 1]), 0, 4, 4)
    shifted = buf.current
    assert shifted is not None
    assert shifted.device.type == "tpu"
    assert shifted.dtype == torch.int32
    assert shifted.shape == (6, 3)
    assert shifted.cpu().tolist() == [
        [-1, 109, 108],
        [-1, 209, 208],
        [-1, -1, -1],
        [401, 400, -1],
        [-1, -1, -1],
        [-1, -1, -1],
    ]

    # Without pending async rejections, _prepare_inputs runs the compiled TPU slice.
    runner._pre_async_results = None
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1, 1]), 0, 4, 4)
    unshifted = buf.current
    assert unshifted is not None
    assert unshifted.device.type == "tpu"
    assert unshifted.dtype == torch.int32
    assert unshifted.shape == (6, 3)
    assert unshifted.cpu().tolist() == [
        [-1, -1, 109],
        [-1, -1, -1],
        [-1, -1, -1],
        [401, 400, -1],
        [-1, -1, -1],
        [-1, -1, -1],
    ]
    assert compiled_calls == ["shift", "slice"]


def test_should_precompile_lookback_shift_and_slice_in_async_spec_glue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_precompile_async_spec_glue warms lookback shift for each chunk capacity
    and the unshifted slice when extra_spec_cols > 0, and skips otherwise."""
    warmed_shifts: list[
        tuple[
            tuple[tuple[int, ...], torch.dtype],
            int,
            tuple[tuple[int, ...], torch.dtype],
            tuple[tuple[int, ...], torch.dtype],
        ]
    ] = []
    warmed_slices: list[tuple[tuple[tuple[int, ...], torch.dtype], int]] = []

    def _record_shift(staged, depth, num_rejected, seq_idx):
        warmed_shifts.append(
            (
                (tuple(staged.shape), staged.dtype),
                depth,
                (tuple(num_rejected.shape), num_rejected.dtype),
                (tuple(seq_idx.shape), seq_idx.dtype),
            )
        )
        return staged[:, :depth]

    def _record_slice(staged, depth):
        warmed_slices.append(((tuple(staged.shape), staged.dtype), depth))
        return staged[:, :depth]

    monkeypatch.setattr(
        "vllm_torchtpu.runner.token_lookback.compiled_shift_lookback_token_ids",
        _record_shift,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.runner.token_lookback.compiled_slice_lookback_token_ids",
        _record_slice,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.synchronize_tensors",
        lambda *_a, **_kw: None,
    )

    device = torch.device("cpu")
    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True),
        _is_async_drafter=True,
        _async_spec_glue_shapes=lambda: ([], []),
        _async_spec_source_rows=lambda: 48,
        _chunk_request_capacities=lambda: [16, 32],
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        max_num_reqs=32,
        device=device,
        uses_mrope=False,
        _token_lookback=TokenLookbackBuffer(
            max_num_reqs=32, depth=3, device=device, extra_spec_cols=5
        ),
    )

    TPUModelRunner._precompile_async_spec_glue(runner)
    assert warmed_shifts == [
        (((32, 8), torch.int32), 3, ((48,), torch.int32), ((16,), torch.int32)),
        (((32, 8), torch.int32), 3, ((48,), torch.int32), ((32,), torch.int32)),
    ]
    assert warmed_slices == [(((32, 8), torch.int32), 3)]

    warmed_shifts.clear()
    warmed_slices.clear()
    runner._token_lookback = None
    TPUModelRunner._precompile_async_spec_glue(runner)
    assert warmed_shifts == []
    assert warmed_slices == []
