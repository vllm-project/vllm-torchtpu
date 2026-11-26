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
    _make_runner,
    _scheduler_output,
    init_cpu_runner,
    make_swa_kv_config,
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


class _FakeTpuEvent:
    """Minimal stand-in for torch.tpu.Event tracking record/synchronize."""

    instances: list["_FakeTpuEvent"] = []

    def __init__(self) -> None:
        self.recorded = 0
        self.synchronized = 0
        self.instances.append(self)

    def record(self) -> None:
        self.recorded += 1

    def synchronize(self) -> None:
        self.synchronized += 1


def _make_batch(
    *,
    token_rows: list[list[int]],
    num_computed: list[int],
    num_prompt: list[int],
    num_tokens_no_spec: list[int] | None = None,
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
        num_tokens_no_spec=np.array(num_tokens_no_spec or num_prompt, dtype=np.int32),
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
    runner._dp_vocab_logits = False  # noqa: SLF001 -- stub dp vocab logits state
    runner.parallel_config.data_parallel_size = 1
    runner.parallel_config.enable_expert_parallel = False
    runner.vllm_config.compilation_config.fast_moe_cold_start = False
    runner._dp_lockstep_enabled = lambda: False  # noqa: SLF001 -- stub dp lockstep state
    runner._dp_num_tokens_across_dp = lambda _n: None  # noqa: SLF001 -- stub dp allreduce
    runner.compute_selected_logits = lambda out, _idx: out
    runner._profile_inputs = {}  # noqa: SLF001 -- initialize profile cache
    runner.vocab_size = 128
    runner._pp_topk_buffer = None  # noqa: SLF001 -- disable pp topk buffer
    runner._profile_input = MethodType(TPUModelRunner._profile_input, runner)  # noqa: SLF001 -- bind profile helper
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
def test_should_configure_lookback_staging_on_model_load(
    is_mixin: bool,
    depth: int,
    async_scheduling: bool,
    spec_k: int,
    expected_cols: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Use a large max_model_len (65536) to verify the staging tensor scales only
    # with (max_num_reqs, depth + extra_spec_cols), independent of max_model_len.
    runner = init_cpu_runner(
        monkeypatch, max_num_reqs=16, max_num_tokens=64, max_model_len=65536
    )
    runner.scheduler_config.async_scheduling = async_scheduling
    runner.speculative_config = (
        SimpleNamespace(num_speculative_tokens=spec_k, method="ngram")
        if spec_k > 0
        else None
    )
    assert runner._token_lookback is None  # noqa: SLF001 -- verify initial state
    runner._pp_is_last = False  # noqa: SLF001 -- disable greedy top-k setup
    runner._initialize_pallas_kernels = lambda: None  # noqa: SLF001 -- stub kernel compile
    model = _DummyLookbackModel(depth=depth) if is_mixin else _DummyPlainModel()

    for flag in (
        "TPU_ROPE_CACHE_TRUNCATE",
        "TPU_ROPE_CACHE_ROW_MAJOR",
        "TPU_MOE_HASH_TABLE_ROW_MAJOR",
        "FUSED_MOE_DECODE_KERNEL",
        "TPU_MOE_SKIP_PADDED_TOKENS",
        "USE_MOE_TP_DECODE_KERNEL",
    ):
        monkeypatch.setattr(f"vllm_torchtpu.runner.tpu_runner.envs.{flag}", False)
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.get_model_loader",
        lambda _cfg: SimpleNamespace(load_model=lambda **_kw: model),
    )

    orig_device = torch.device
    with monkeypatch.context() as mp:
        mp.setattr(
            "vllm_torchtpu.runner.tpu_runner.torch.device",
            lambda dev: orig_device("cpu") if dev == "tpu" else orig_device(dev),
        )
        runner.load_model()

    if expected_cols > 0:
        buf = runner._token_lookback  # noqa: SLF001 -- inspect configured lookback buffer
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
        assert runner._token_lookback is None  # noqa: SLF001 -- verify disabled when depth == 0 or plain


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
        num_tokens_no_spec=[6, 6, 6, 6],
    )
    fill_lookback_token_ids(staging, batch, num_reqs=4)
    assert staging.tolist() == [
        [-1, -1, -1],
        [21, 20, -1],
        [33, 32, 31],
        [-1, -1, 43],
    ]


def test_should_lift_lookback_limit_only_on_matching_bounded_replay_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = init_cpu_runner(monkeypatch)
    runner.kv_cache_config = make_swa_kv_config()
    sched_out = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=None,
        kv_cache_block_copies=None,
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="resumed_match",
                replay_start=7,
                num_computed_tokens=7,
                sampling_params=None,
                prompt_token_ids=[0] * 5,
                prefill_token_ids=[0] * 9,
                prompt_len=5,
            ),
            SimpleNamespace(
                req_id="resumed_stale",
                replay_start=7,
                num_computed_tokens=7,
                sampling_params=None,
                prompt_token_ids=[0] * 5,
                prefill_token_ids=[0] * 9,
                prompt_len=5,
            ),
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            num_computed_tokens=[],
        ),
    )
    with patch.object(GPUModelRunner, "_update_states", return_value=True):
        runner._update_states(sched_out)  # noqa: SLF001 -- populate replay_starts via _update_states
    assert runner._bounded_replay is not None  # noqa: SLF001 -- verify tracker initialized

    batch = _make_batch(
        token_rows=[
            [10, 11, 12, 13, 14, 15, 16, 17, 18],  # resumed_match: starts=7 == 7
            [20, 21, 22, 23, 24, 25, 26, 27, 28],  # resumed_stale: starts=8 != 7
            [30, 31, 32, 33, 34, 35, 36, 37, 38],  # plain_decode: no replay entry
        ],
        num_computed=[7, 8, 7],
        num_prompt=[5, 5, 5],
        num_tokens_no_spec=[9, 9, 9],
        req_ids=["resumed_match", "resumed_stale", "plain_decode"],
    )
    staging = np.zeros((4, 3), dtype=np.int32)
    fill_lookback_token_ids(
        staging,
        batch,
        num_reqs=3,
        replay_starts=runner._bounded_replay.replay_starts,  # noqa: SLF001 -- pass runner replay starts
    )
    assert staging.tolist() == [
        [16, 15, 14],  # lifted to num_tokens_no_spec=9
        [-1, -1, -1],  # starts=8 != replay_start=7 -> prompt-only limit=5
        [-1, -1, 34],  # plain decode -> only pos 4 (< prompt=5) visible
        [-1, -1, -1],  # inactive padded row
    ]


def test_should_lift_lookback_on_bounded_replay_through_prepare_inputs() -> None:
    """Runner-level _prepare_inputs threads _bounded_replay.replay_starts into
    fill_lookback_token_ids so pre-replay generated tokens remain visible."""
    runner = _make_runner(
        num_computed_tokens=[7, 8, 7],
        prompt_tokens=[5, 5, 5],
        scheduled_tokens=[1, 1, 1],
        token_paddings=[16],
        pcp_size=1,
        max_num_reqs=4,
    )
    runner.input_batch.token_ids_cpu = np.array(
        [
            [10, 11, 12, 13, 14, 15, 16, 17, 18],  # req0: starts=7 == replay_start
            [20, 21, 22, 23, 24, 25, 26, 27, 28],  # req1: starts=8 != replay_start
            [30, 31, 32, 33, 34, 35, 36, 37, 38],  # req2: plain decode
        ],
        dtype=np.int32,
    )
    runner.input_batch.num_tokens_no_spec = np.array([9, 9, 9], dtype=np.int32)
    runner._bounded_replay.replay_starts["req0"] = 7  # noqa: SLF001 -- seed matching replay start
    runner._bounded_replay.replay_starts["req1"] = 7  # noqa: SLF001 -- seed stale replay start
    buf = TokenLookbackBuffer(max_num_reqs=4, depth=3, device=runner.device)
    runner._token_lookback = buf  # noqa: SLF001 -- attach lookback buffer

    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1]), 0, 3, 3)  # noqa: SLF001 -- exercise runner replay wiring
    assert buf.current is not None
    assert buf.current.tolist() == [
        [16, 15, 14],
        [-1, -1, -1],
        [-1, -1, 34],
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
    runner._token_lookback = buf  # noqa: SLF001 -- depth+K = 3+3
    runner._pre_async_results = AsyncPreResults(  # noqa: SLF001 -- simulate previous async spec verify step
        req_ids=["req0", "req1", "req2"],
        next_tokens_tpu=torch.zeros((3, 4), dtype=torch.int32),
        request_seq_lens=[],
        discard_sampled_tokens_req_indices=[],
        req_id_to_index_copy={"req0": 0, "req1": 1, "req2": 2},
        spec_decode_num_rejected_tokens=torch.tensor([1, 3, 0], dtype=torch.int32),
    )

    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1, 1]), 0, 4, 4)  # noqa: SLF001 -- run async spec _prepare_inputs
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

    # Without pending async rejections, _prepare_inputs slices the first depth cols.
    runner._pre_async_results = None  # noqa: SLF001 -- clear async results
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1, 1]), 0, 4, 4)  # noqa: SLF001 -- verify unshifted slice path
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
    runner = SimpleNamespace(model=model, _token_lookback=buf)
    ids = torch.tensor([1, 2], dtype=torch.int32)
    pos = torch.tensor([0, 1], dtype=torch.int32)

    out, aux = TPUModelRunner.forward_model(runner, ids, pos)
    assert aux is None
    assert torch.equal(out, ids.float())
    assert model.last_kwargs["lookback_token_ids"] is lookback

    buf.current = None
    TPUModelRunner.forward_model(runner, ids, pos)
    assert "lookback_token_ids" not in model.last_kwargs

    runner._token_lookback = None  # noqa: SLF001 -- verify disabled runner omits kwarg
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
    runner._input_staging_fence = None  # noqa: SLF001 -- enable real fence hooks
    runner._wait_input_staging_fence = MethodType(  # noqa: SLF001 -- bind real wait hook
        TPUModelRunner._wait_input_staging_fence, runner
    )
    runner._record_input_staging_fence = MethodType(  # noqa: SLF001 -- bind real record hook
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
    runner._token_lookback = buf  # noqa: SLF001 -- attach reusable lookback buffer

    # Chunk 0 (start_index=0): all 3 requests [0, 1, 2] staged and fenced.
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1]), 0, 3, 3)  # noqa: SLF001 -- stage chunk 0
    assert buf.current is not None
    chunk0_tensor = buf.current.clone()
    assert chunk0_tensor.tolist() == [
        [11, 10, -1],
        [23, 22, 21],
        [32, 31, 30],
        [-1, -1, -1],
    ]
    TPUModelRunner._record_input_staging_fence(runner)  # noqa: SLF001 -- record chunk 0 fence
    assert len(_FakeTpuEvent.instances) == 1
    assert _FakeTpuEvent.instances[0].synchronized == 0

    # Chunk 1 (start_index=1): waits on chunk 0's fence before rewriting CPU buffer.
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1]), 1, 3, 3)  # noqa: SLF001 -- stage chunk 1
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
    TPUModelRunner._record_input_staging_fence(runner)  # noqa: SLF001 -- record chunk 1 fence

    # Dummy run (profiling=True): reuses cached all-pad device tensor without
    # modifying buf.cpu, records fence before forward_model, and includes
    # buf.current in synchronize_tensors.
    synced: list[list[torch.Tensor]] = []
    seen_dummy_lb: list[torch.Tensor | None] = []
    chunk1_cpu_snapshot = buf.cpu.clone()

    def _capture_forward(*, positions, **_kw):
        assert runner._input_staging_fence is _FakeTpuEvent.instances[-1]  # noqa: SLF001 -- fence recorded before forward
        seen_dummy_lb.append(buf.current)
        return torch.zeros((positions.shape[-1], 4), dtype=torch.float32), None

    _configure_dummy_run_stubs(
        runner, monkeypatch, forward_model=_capture_forward, synced=synced
    )
    TPUModelRunner._dummy_run(  # noqa: SLF001 -- exercise _dummy_run staging & sync
        runner, 8, 4, 2, use_max_model_len=True, profile_prefix=0
    )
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
    TPUModelRunner._dummy_run(  # noqa: SLF001 -- verify cached dummy tensor reuse
        runner, 8, 4, 2, use_max_model_len=True, profile_prefix=0
    )
    assert seen_dummy_lb[1] is dummy_lb


@pytest.mark.tpu_test
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_should_stage_fenced_lookback_on_tpu(async_scheduling: bool) -> None:
    import torch_tpu  # noqa: F401, PLC0415 -- TPU-only runtime extension imported inside tpu_test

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
    runner._input_staging_fence = None  # noqa: SLF001 -- enable real TPU event fencing
    runner._wait_input_staging_fence = MethodType(  # noqa: SLF001 -- bind real wait hook
        TPUModelRunner._wait_input_staging_fence, runner
    )
    runner._record_input_staging_fence = MethodType(  # noqa: SLF001 -- bind real record hook
        TPUModelRunner._record_input_staging_fence, runner
    )
    runner.input_batch.token_ids_cpu = np.array(
        [[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25]],
        dtype=np.int32,
    )
    runner.input_batch.num_tokens_no_spec = np.array([6, 6], dtype=np.int32)
    buf = TokenLookbackBuffer(max_num_reqs=4, depth=3, device=dev)
    runner._token_lookback = buf  # noqa: SLF001 -- attach TPU lookback buffer

    # Chunk 0 (start_index=0) uploaded to TPU and fenced via real torch.tpu.Event.
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1]), 0, 2, 2)  # noqa: SLF001 -- stage chunk 0 on TPU
    first_tpu = buf.current
    assert first_tpu is not None
    assert first_tpu.device.type == "tpu"
    TPUModelRunner._record_input_staging_fence(runner)  # noqa: SLF001 -- record real TPU event
    assert runner._input_staging_fence is not None  # noqa: SLF001 -- fence active

    # Chunk 1 (start_index=1) waits on chunk 0's TPU event, writes row 1, and
    # produces a separate TPU tensor without corrupting chunk 0's TPU tensor.
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1]), 1, 2, 2)  # noqa: SLF001 -- stage chunk 1 on TPU
    second_tpu = buf.current
    assert second_tpu is not None
    assert second_tpu.device.type == "tpu"
    TPUModelRunner._record_input_staging_fence(runner)  # noqa: SLF001 -- record second TPU event
    TPUModelRunner._wait_input_staging_fence(runner)  # noqa: SLF001 -- drain fence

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
def test_should_shift_lookback_for_async_spec_rejections_on_tpu() -> None:
    import torch_tpu  # noqa: F401, PLC0415 -- TPU-only runtime extension imported inside tpu_test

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
    runner._token_lookback = buf  # noqa: SLF001 -- depth+K = 3+3
    runner._pre_async_results = AsyncPreResults(  # noqa: SLF001 -- simulate previous async spec verify step on TPU
        req_ids=["req0", "req1", "req2"],
        next_tokens_tpu=torch.zeros((3, 4), dtype=torch.int32, device=dev),
        request_seq_lens=[],
        discard_sampled_tokens_req_indices=[],
        req_id_to_index_copy={"req0": 0, "req1": 1, "req2": 2},
        spec_decode_num_rejected_tokens=torch.tensor(
            [1, 3, 0], dtype=torch.int32, device=dev
        ),
    )

    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1, 1]), 0, 4, 4)  # noqa: SLF001 -- shift lookback on TPU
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
