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
"""Generic runner hook points (`ModelHooks`): no-op defaults leave the
runner's path unchanged; each registered hook runs at its call site."""

from collections import defaultdict
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_torchtpu.runner import model_adapters, tpu_runner
from vllm_torchtpu.runner.model_adapters import (
    NO_HOOKS,
    ModelHooks,
    model_hooks,
    register_model_adapter,
    run_model_setup,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.dspark import DSparkProposer

ARCH = "ToyHooksForCausalLM"


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setattr(model_adapters, "_FACTORIES", {})
    monkeypatch.setattr(model_adapters, "_SETUPS", {})


class _Recorder(ModelHooks):
    def __init__(self, runner=None, owned=None):
        self.calls = []
        self.owned = owned

    def on_load(self, runner):
        self.calls.append("on_load")

    def before_capture(self, runner):
        self.calls.append("before_capture")

    def after_warmup(self, runner):
        self.calls.append("after_warmup")

    def try_forward(self, runner, inputs):
        self.calls.append(("try_forward", inputs.input_ids))
        return self.owned

    def on_kv_cache_config(self, runner, kv_cache_config):
        self.calls.append(("on_kv_cache_config", kv_cache_config))

    def sample_verify_chunk(self, runner, chunk):
        self.calls.append(("sample_verify_chunk", chunk.cur_start_idx))
        return self.owned

    def precompile(self, runner):
        self.calls.append("precompile")


def test_defaults_are_no_ops():
    hooks = ModelHooks()
    runner = object()
    assert hooks.on_load(runner) is None
    assert hooks.before_capture(runner) is None
    assert hooks.after_warmup(runner) is None
    assert hooks.try_forward(runner, MagicMock()) is None
    assert hooks.on_kv_cache_config(runner, object()) is None
    assert hooks.kv_cache_budget(runner, 123) == 123
    assert hooks.connector_kv_caches(runner) == {}
    assert hooks.sample_verify_chunk(runner, MagicMock()) is None
    assert hooks.verify_logits(runner, None, torch.zeros(1), torch.zeros(1)) is None
    assert hooks.precompile(runner) is None
    assert hooks.get_model_all_reduce(runner) is None
    exc = RuntimeError()
    assert hooks.warmup_failure_is_fatal(runner, exc) is False
    assert hooks.warmup_failure_is_fatal(runner, exc, will_retry=True) is False


def test_model_hooks_falls_back_for_partial_runners():
    assert model_hooks(NS()) is NO_HOOKS
    assert model_hooks(MagicMock()) is NO_HOOKS
    hooks = _Recorder()
    assert model_hooks(NS(model_hooks=hooks)) is hooks


def test_setup_runs_for_its_architecture_only():
    seen = []
    register_model_adapter([ARCH], lambda runner: None, setup=seen.append)
    config = NS(model_config=NS(architecture=ARCH))
    run_model_setup(config)
    run_model_setup(NS(model_config=NS(architecture="OtherForCausalLM")))
    run_model_setup(None)
    assert seen == [config]
    # A later registration without setup drops it.
    register_model_adapter([ARCH], lambda runner: None)
    run_model_setup(config)
    assert seen == [config]


@pytest.mark.parametrize(
    ("architectures", "factory", "setup", "error"),
    [
        (ARCH, lambda runner: None, None, TypeError),  # a bare str
        ([], lambda runner: None, None, ValueError),
        ([""], lambda runner: None, None, ValueError),
        ([ARCH, 1], lambda runner: None, None, TypeError),
        ([ARCH], "not callable", None, TypeError),
        ([ARCH], lambda runner: None, "not callable", TypeError),
    ],
)
def test_register_rejects_malformed_registrations(architectures, factory, setup, error):
    with pytest.raises(error):
        register_model_adapter(architectures, factory, setup=setup)
    assert model_adapters._FACTORIES == {}
    assert model_adapters._SETUPS == {}


def test_register_accepts_any_collection_of_names():
    archs = (ARCH, "OtherForCausalLM")
    register_model_adapter(iter(archs), _Recorder, setup=lambda config: None)
    assert set(model_adapters._FACTORIES) == set(archs)
    assert set(model_adapters._SETUPS) == set(archs)


def _select(factory, monkeypatch):
    """`load_model`'s selection, stopped right after it."""

    class _Stop(Exception):
        pass

    def stop(*args):
        raise _Stop

    runner = NS(
        model_config=NS(architecture=ARCH),
        _check_model_adapter_support=stop,
        kv_cache_manager=NS(),
        device_config=NS(),
        vllm_config=NS(),
        is_pooling_model=True,
    )
    if factory is not None:
        register_model_adapter([ARCH], factory)
    monkeypatch.setattr(tpu_runner.torch, "device", stop)
    with pytest.raises(_Stop):
        TPUModelRunner.load_model(runner)
    return runner


def test_selection_without_registration(monkeypatch):
    runner = _select(None, monkeypatch)
    assert runner.model_adapter is None
    assert type(runner.model_hooks) is ModelHooks


def test_bare_hooks_leave_the_runner_inputs_alone(monkeypatch):
    runner = _select(_Recorder, monkeypatch)
    assert runner.model_adapter is None
    assert isinstance(runner.model_hooks, _Recorder)


class _FatalWarmup(ModelHooks):
    """Fatal for one exception type only; records what it was asked."""

    def __init__(self, runner=None):
        self.seen = []

    def warmup_failure_is_fatal(self, runner, exc, *, will_retry=False):
        self.seen.append((type(exc), will_retry))
        return isinstance(exc, ValueError)


@pytest.mark.parametrize(("error", "fatal"), [(ValueError, True), (KeyError, False)])
def test_registered_warmup_failure_hook_runs_at_its_call_site(
    monkeypatch, error, fatal
):
    """An override registered through `register_model_adapter` and selected
    by `load_model` decides whether `_warmup_one_spec_request` re-raises."""
    hooks = _select(_FatalWarmup, monkeypatch).model_hooks
    assert isinstance(hooks, _FatalWarmup)
    cleaned = []

    def execute_model(so):
        raise error("warmup step failed")

    spec = FullAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    runner = NS(
        max_model_len=40960,
        speculative_config=NS(num_speculative_tokens=3),
        kv_cache_config=NS(num_blocks=4096, kv_cache_groups=[NS(kv_cache_spec=spec)]),
        vllm_config=NS(parallel_config=NS(decode_context_parallel_size=1)),
        execute_model=execute_model,
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda rids: cleaned.append(rids) or True,
        model_hooks=hooks,
        requests=defaultdict(lambda: NS(output_token_ids=[])),
    )
    if fatal:
        with pytest.raises(error):
            TPUModelRunner._warmup_one_spec_request(runner, 256, idx=0)
    else:
        assert not TPUModelRunner._warmup_one_spec_request(runner, 256, idx=0)
    assert hooks.seen == [(error, False)]
    assert len(cleaned) == 1  # torn down either way


def _forward_runner(hooks):
    model = MagicMock(return_value=torch.ones(2, 3))
    runner = NS(model=model, model_hooks=hooks, _megakernel=None, _token_lookback=None)
    runner._forward_model_with_kwargs = (
        TPUModelRunner._forward_model_with_kwargs.__get__(runner)
    )
    return runner


def test_try_forward_runs_first_and_can_take_the_forward():
    hidden = (torch.zeros(1), None)
    hooks = _Recorder(owned=hidden)
    runner = _forward_runner(hooks)
    ids = torch.arange(2)
    assert TPUModelRunner.forward_model(runner, ids, ids) is hidden
    runner.model.assert_not_called()
    declined = _forward_runner(_Recorder())
    out, aux = TPUModelRunner.forward_model(declined, ids, ids)
    assert torch.equal(out, torch.ones(2, 3)) and aux is None
    assert declined.model_hooks.calls == [("try_forward", ids)]


def test_chunk_start_index_is_unset_before_the_first_chunk():
    # `try_forward` hooks read the chunk's input-batch row from the runner;
    # before `_prepare_inputs` has run there is none.
    runner = object.__new__(TPUModelRunner)
    assert runner.chunk_start_index is None
    assert runner.chunk_spec_decode_metadata is None


def test_prepare_inputs_sets_the_chunk_start_index():
    """A second chunk, from input-batch row 1, gives its own start."""
    from runner_input_test_utils import _make_runner, _scheduler_output

    runner = _make_runner(
        num_computed_tokens=[2, 3, 6],
        prompt_tokens=[10, 20, 30],
        scheduled_tokens=[1, 1, 1],
        token_paddings=[16],
        pcp_size=1,
        max_num_reqs=4,
    )
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1]), 1, 3, 3)
    assert runner.chunk_start_index == 1


def test_try_forward_reads_each_chunks_start_and_spec_metadata():
    """Inside each chunk's forward, where `try_forward` runs, the runner
    holds that chunk's start row and spec decode metadata."""
    seen = []

    def setup(runner):
        stock = runner._prepare_inputs

        def prepare_inputs(so, start_index, *args):
            runner.chunk_start_index = start_index  # as `_prepare_inputs` does
            return stock(so, start_index, *args)

        runner._prepare_inputs = prepare_inputs
        forward = runner.forward_model

        def record(*args, **kwargs):
            seen.append((runner.chunk_start_index, runner.chunk_spec_decode_metadata))
            return forward(*args, **kwargs)

        runner.forward_model = record

    _, _, mds = _verify_step(_VerifyLogitsRecorder(None), setup=setup)
    assert seen == [(0, mds[0]), (1, mds[1])]


def test_dummy_run_clears_the_chunk_state(monkeypatch):
    """A dummy run after a serving chunk (a DP dummy chunk, an idle pairing
    step) shows `try_forward` no chunk, as before the first one."""
    import contextlib

    from runner_input_test_utils import _make_runner, _scheduler_output

    runner = _make_runner(
        num_computed_tokens=[4, 0],
        prompt_tokens=[8, 6],
        scheduled_tokens=[2, 6],
        token_paddings=[16],
        pcp_size=1,
        max_num_reqs=4,
    )
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([2, 6]), 0, 0, 0)
    runner.chunk_start_index = 1
    runner.chunk_spec_decode_metadata = object()
    for name in ("set_forward_context", "set_vllm_model_wrapper_context"):
        monkeypatch.setattr(
            f"vllm_torchtpu.runner.tpu_runner.{name}",
            lambda *_a, **_kw: contextlib.nullcontext(),
        )
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.synchronize_tensors", lambda *_a, **_kw: None
    )
    runner.dp_size = 1
    runner._dp_vocab_logits = False
    runner.parallel_config.data_parallel_size = 1
    runner.parallel_config.enable_expert_parallel = False
    runner.vllm_config.compilation_config.fast_moe_cold_start = False
    runner.maybe_select_dummy_loras = lambda *_a, **_kw: contextlib.nullcontext()
    runner._record_input_staging_fence = lambda: None
    runner._dp_lockstep_enabled = lambda: False
    runner._dp_num_tokens_across_dp = lambda _n: None
    runner.compute_selected_logits = lambda out, _idx: out
    runner._pp_topk_buffer = None
    seen = []

    def forward(*, positions, **_kw):
        seen.append((runner.chunk_start_index, runner.chunk_spec_decode_metadata))
        return torch.zeros((positions.shape[-1], 4), dtype=torch.float32), None

    runner.forward_model = forward
    TPUModelRunner._dummy_run(runner, 8, 4, 2, use_max_model_len=True)
    assert seen == [(None, None)]


def test_sample_verify_chunk_can_own_the_chunk():
    owned = torch.zeros(2, 3)
    runner = NS(model_hooks=_Recorder(owned=owned))
    out = TPUModelRunner._sample_spec_verify_chunk(
        runner, torch.zeros(4, 8), NS(), None, NS(), 0, 2, False, None
    )
    assert out is owned
    assert runner.model_hooks.calls == [("sample_verify_chunk", 0)]


def test_capture_model_eager_still_brackets():
    hooks = _Recorder()
    runner = NS(
        model_hooks=hooks,
        _add_pipeline_chunk_buckets=lambda: hooks.calls.append("buckets"),
        parallel_config=NS(pipeline_parallel_size=1),
        enforce_eager=True,
        _megakernel=None,
    )
    TPUModelRunner.capture_model(runner)
    assert hooks.calls == ["buckets", "before_capture", "after_warmup"]


class _GradRecorder(_Recorder):
    def precompile(self, runner):
        self.calls.append(("precompile", torch.is_grad_enabled()))


@pytest.mark.parametrize("async_drafter", [False, True])
def test_capture_model_runs_precompile_under_no_grad(monkeypatch, async_drafter):
    """The `precompile` hook runs once per capture, inside `_precompile_timed`
    (no_grad, as serving): after the stock spec-decode precompiles with an
    async drafter, else after the stock passes."""
    import contextlib

    hooks = _GradRecorder()
    monkeypatch.setattr(tpu_runner, "maybe_create_mm_encoder_manager", lambda *a: None)

    def step(name):
        return lambda *a, **k: hooks.calls.append(name)

    runner = NS(
        model_hooks=hooks,
        _add_pipeline_chunk_buckets=step("buckets"),
        parallel_config=NS(pipeline_parallel_size=1),
        enforce_eager=False,
        _megakernel=None,
        lora_config=None,
        maybe_setup_dummy_loras=lambda cfg: contextlib.nullcontext(),
        _update_num_xla_graphs=lambda name: None,
        model_adapter=None,
        vllm_config=NS(),
        device=torch.device("cpu"),
        model=NS(),
        _mtp_prefill_only=False,
        _is_async_drafter=async_drafter,
        _async_drafter=NS(precompile=step("drafter")),
        _candidate_head=None,
        _adaptive_verification=None,
        _warmup_spec_decode=step("warmup_spec_decode"),
    )
    for name in (
        "_precompile_backbone",
        "_precompile_sampling_subgraphs",
        "_precompile_pooler_subgraphs",
        "_precompile_mamba_rollback_helpers",
        "_precompile_spec_boundary_copies",
        "_precompile_sampling_copies",
        "_precompile_rejection_sampler",
        "_precompile_verify",
        "_precompile_spec_logprobs",
        "_precompile_async_spec_glue",
    ):
        setattr(runner, name, step(name))
    runner._precompile_timed = TPUModelRunner._precompile_timed.__get__(runner)
    with torch.enable_grad():
        TPUModelRunner.capture_model(runner)
    calls = hooks.calls
    assert calls[:2] == ["buckets", "before_capture"]
    assert calls[-1] == "after_warmup"
    assert calls.count(("precompile", False)) == 1
    assert ("precompile", True) not in calls
    at = calls.index(("precompile", False))
    if async_drafter:
        assert calls.index("_precompile_spec_logprobs") < at
        assert calls[at + 1] == "warmup_spec_decode"
    else:
        assert calls.index("_precompile_spec_boundary_copies") < at
        assert "drafter" not in calls


def test_sample_verify_chunk_gets_the_chunk_context_and_can_own_offsets():
    """sample_tokens' verify loop hands the hook the chunk's mamba slot
    groups, request count and drafter chunk; a (tokens, read_offsets) return
    replaces the runner's own read-offset update."""
    from runner_input_test_utils import _make_sample_runner
    from test_thinking_budget import (
        _reasoning_config,
        _request_state,
        _run_sample_tokens,
        _set_exec_state,
        _verify_md,
    )
    from vllm import SamplingParams

    reqs = {
        f"r{i}": _request_state(f"r{i}", [1, 2], SamplingParams(temperature=0.0))
        for i in range(2)
    }
    runner = _make_sample_runner(
        _reasoning_config(None, None, enabled=False),
        ["r0", "r1"],
        reqs,
        all_greedy=True,
        spec_k=2,
    )
    drafts = [[5, 6], [7, 8]]
    _set_exec_state(
        runner,
        [torch.zeros(8, 256)],
        {"r0": 3, "r1": 3},
        md_list=[_verify_md(drafts, pad_tokens=8)],
        spec_tokens={"r0": drafts[0], "r1": drafts[1]},
    )
    slots, draft_chunk = [torch.arange(4)], object()
    runner.execute_model_state.mamba_state_indices_list = [slots]
    runner.execute_model_state.draft_chunks = [draft_chunk]
    offsets = torch.tensor([1, 0, 0, 0])
    tokens = torch.tensor([[5, 6, 9], [7, 3, -1]])
    seen = []

    class _OwnsVerify(ModelHooks):
        def sample_verify_chunk(self, runner, chunk):
            seen.append((chunk.mamba_indices, chunk.num_reqs, chunk.draft_chunk))
            return tokens, offsets

    def no_runner_update(*_args):
        raise AssertionError("the model wrote the read offsets")

    runner.model_hooks = _OwnsVerify()
    runner._update_mamba_slot_read_offsets = no_runner_update
    out = _run_sample_tokens(runner)
    assert seen == [(slots, 2, draft_chunk)]
    assert out.sampled_token_ids == [[5, 6, 9], [7, 3]]


class _VerifyLogitsRecorder(ModelHooks):
    """Records each `verify_logits` call; owns the second chunk's logits."""

    def __init__(self, owned):
        self.calls = []
        self.owned = owned

    def verify_logits(self, runner, scheduler_output, hidden_states, indices, **kw):
        # The base hook takes every keyword `execute_model` passes.
        assert (
            super().verify_logits(
                runner, scheduler_output, hidden_states, indices, **kw
            )
            is None
        )
        self.calls.append((scheduler_output, hidden_states.shape[0], indices, kw))
        return self.owned if len(self.calls) == 2 else None


def _verify_step(
    hooks, max_num_logprobs=None, cur_input_indices=None, setup=None, **overrides
):
    """Two spec-verify chunks (r0, r1; 3 tokens each) through the real
    `execute_model`; returns the runner, the step's scheduler output and
    each chunk's spec-decode metadata."""
    import contextlib
    from unittest.mock import patch

    from runner_output_test_utils import step_runner

    mds = [
        NS(
            draft_token_ids=torch.zeros(2),
            draft_lengths=None,
            final_logits_indices=torch.arange(3),
            target_logits_indices=torch.arange(2),
        )
        for _ in range(2)
    ]
    runner = step_runner(
        [[("r0", 3)], [("r1", 3)]],
        4,
        MagicMock(side_effect=[(torch.ones(4, 2) * i, None) for i in (1, 2)]),
        model_hooks=hooks,
        _finalize_hidden_states=lambda hs: hs,
        _logits_at_dp_vocab_rows=lambda hs, idx: ("stock", hs[idx]),
        **overrides,
    )
    runner.input_batch.max_num_logprobs = max_num_logprobs
    if setup is not None:
        setup(runner)
    stock_prepare = runner._prepare_inputs

    def prepare_inputs(so, start_index, *args):
        out = list(stock_prepare(so, start_index, *args))
        out[7] = mds[start_index]
        if cur_input_indices is not None:
            out[5] = out[6] = cur_input_indices
        return tuple(out)

    runner._prepare_inputs = prepare_inputs
    scheduler_output = NS(
        total_num_scheduled_tokens=6,
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r0": 3, "r1": 3},
        finished_req_ids=set(),
        has_structured_output_requests=False,
    )
    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group", return_value=False
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_forward_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
    ):
        assert runner.execute_model(scheduler_output) is None
    return runner, scheduler_output, mds


def test_execute_model_asks_verify_logits_for_each_verify_chunk():
    owned = object()
    hooks = _VerifyLogitsRecorder(owned)
    runner, scheduler_output, mds = _verify_step(hooks)
    # Each chunk's spec-decode metadata and input-batch rows.
    assert [kw for _, _, _, kw in hooks.calls] == [
        dict(md=mds[0], cur_start_idx=0, cur_end_idx=1),
        dict(md=mds[1], cur_start_idx=1, cur_end_idx=2),
    ]
    assert [(so, n) for so, n, _, _ in hooks.calls] == [
        (scheduler_output, 4),
        (scheduler_output, 4),
    ]
    assert [idx.tolist() for _, _, idx, _ in hooks.calls] == [[2], [2]]
    first, second = runner.execute_model_state.logits_list
    assert first[0] == "stock"  # declined: the stock logits
    assert second is owned


def test_execute_model_skips_verify_logits_when_a_request_wants_logprobs():
    """`gather_logprobs` reads the chunk's logits, so a step with a logprobs
    request keeps the stock logits."""
    hooks = _VerifyLogitsRecorder(object())
    runner, _so, _mds = _verify_step(hooks, max_num_logprobs=1)
    assert hooks.calls == []
    assert all(lg[0] == "stock" for lg in runner.execute_model_state.logits_list)


def test_initialize_kv_cache_calls_on_kv_cache_config(monkeypatch):
    """After the prefill checkpoint units, before the cache is allocated."""
    import contextlib

    monkeypatch.setattr(
        tpu_runner, "set_current_vllm_config", lambda cfg: contextlib.nullcontext()
    )
    hooks = _Recorder()
    config = object()
    runner = NS(
        model_hooks=hooks,
        _init_prefill_checkpoint_units=lambda cfg: hooks.calls.append(("units", cfg)),
        kv_cache_manager=NS(
            initialize_kv_cache=lambda cfg: hooks.calls.append(("allocate", cfg))
        ),
        vllm_config=NS(aux_output_config=NS(enabled=False)),
        pcp_manager=None,
    )
    TPUModelRunner.initialize_kv_cache(runner, config)
    assert hooks.calls == [
        ("units", config),
        ("on_kv_cache_config", config),
        ("allocate", config),
    ]


def patch_load_model_deps(
    monkeypatch, model, events, *, skip_padded_tokens: bool = False
) -> None:
    """Stub external dependencies so `TPUModelRunner.load_model` runs on CPU."""
    import contextlib

    from vllm_torchtpu import model_loader_patches, rope_in_graph_flag
    from vllm_torchtpu.layers.adapter import (
        dp_vocab_parallel,
        expert_placement,
        moe_skip_policy,
    )
    from vllm_torchtpu.runner import distributed_sampling

    nullctx = lambda *a, **k: contextlib.nullcontext()  # noqa: E731
    real_device = torch.device
    monkeypatch.setattr(
        tpu_runner.torch,
        "device",
        lambda dev, *a, **k: real_device("cpu" if dev == "tpu" else dev, *a, **k),
    )
    monkeypatch.setattr(tpu_runner, "get_tpu_quantization_config", lambda cfg: None)
    monkeypatch.setattr(tpu_runner, "set_vllm_model_wrapper_context", nullctx)
    monkeypatch.setattr(tpu_runner, "set_current_vllm_config", nullctx)
    monkeypatch.setattr(moe_skip_policy, "bf16_policy_scope", nullctx)
    monkeypatch.setattr(expert_placement, "reset_model_state", lambda: None)
    monkeypatch.setattr(expert_placement, "check_routers_permuted", lambda: None)
    monkeypatch.setattr(
        tpu_runner,
        "get_model_loader",
        lambda cfg: NS(load_model=lambda **kw: events.append("load") or model),
    )
    monkeypatch.setattr(tpu_runner, "validate_online_fp8", lambda *a: None)
    monkeypatch.setattr(
        dp_vocab_parallel, "check_layers_sharded_over_dp", lambda m: False
    )
    monkeypatch.setattr(
        distributed_sampling, "get_vocab_parallel_sampling_config", lambda c: None
    )
    monkeypatch.setattr(rope_in_graph_flag, "in_graph_enabled", lambda c: False)
    monkeypatch.setattr(
        model_loader_patches, "evict_loaded_weights_page_cache", lambda: None
    )
    for flag in (
        "TPU_ROPE_CACHE_TRUNCATE",
        "TPU_ROPE_CACHE_ROW_MAJOR",
        "TPU_MOE_HASH_TABLE_ROW_MAJOR",
        "FUSED_MOE_DECODE_KERNEL",
        "USE_MOE_TP_DECODE_KERNEL",
    ):
        monkeypatch.setattr(tpu_runner.envs, flag, False)
    monkeypatch.setattr(
        tpu_runner.envs, "TPU_MOE_SKIP_PADDED_TOKENS", skip_padded_tokens
    )


@pytest.mark.parametrize("counting", [False, True])
def test_load_model_ends_with_on_load(monkeypatch, tmp_path, counting):
    """A registered `on_load` runs through `TPUModelRunner.load_model`, once
    the model is loaded and every later step of `load_model` has run. With a
    routing counts directory, the MoE layers get their counts once the padding
    mask exists and the MoE kernels are armed."""
    from vllm_torchtpu.additional_config_flags import MOE_ROUTING_COUNTS_DIR_KEY
    from vllm_torchtpu.layers.adapter import (
        moe_routing_counts,
        moe_tp_decode,
        token_padding,
    )

    events = []
    model = torch.nn.Linear(1, 1)

    class _LoadRecorder(_Recorder):
        def on_load(self, runner):
            assert runner.model is model
            events.append("on_load")

    register_model_adapter([ARCH], _LoadRecorder)
    patch_load_model_deps(monkeypatch, model, events)
    # On only to check that counting is set up after `arm`.
    monkeypatch.setattr(tpu_runner.envs, "USE_MOE_TP_DECODE_KERNEL", counting)
    counts_dir = str(tmp_path) if counting else ""
    monkeypatch.setattr(token_padding, "_padding_state", None)
    monkeypatch.setattr(moe_tp_decode, "arm", lambda m, draft: events.append("arm"))

    def setup_counts(m, device, setup_dir):
        assert m is model and device == runner.device and setup_dir == counts_dir
        # Counting leaves padded rows out by the runner's padding mask.
        padding = token_padding.get_padding_mask_for_tokens(1, is_local_tensor=True)
        events.append(("routing_counts", padding is not None))

    monkeypatch.setattr(moe_routing_counts, "setup", setup_counts)

    runner = NS(
        model_config=NS(architecture=ARCH, quantization=None),
        kv_cache_manager=NS(),
        device_config=NS(),
        vllm_config=NS(
            parallel_config=NS(use_sequence_parallel_moe=False),
            additional_config={MOE_ROUTING_COUNTS_DIR_KEY: counts_dir},
        ),
        load_config=None,
        mesh=None,
        lora_config=None,
        parallel_config=NS(pipeline_parallel_size=1),
        is_pooling_model=True,
        max_num_tokens=8,
        drafter=None,
        _pp_is_last=True,
        _is_async_drafter=False,
        _two_slot_ckpts=False,
        _resolve_bf16_moe_skip_policy=lambda: None,
        _prompt_logprobs_unsupported_reason=lambda: None,
        _resolve_static_pooler=lambda: events.append("pooler"),
        _init_token_lookback=lambda: None,
        _initialize_pallas_kernels=lambda: events.append("kernels"),
        _install_model_all_reduce=lambda: events.append("all_reduce"),
        _arm_hier_reduce_scatter=lambda: events.append("hier_rs"),
        _update_num_xla_graphs=lambda case: events.append(case),
    )
    TPUModelRunner.load_model(runner)
    assert isinstance(runner.model_hooks, _LoadRecorder)
    assert runner.model is model
    assert events == [
        "load",
        "pooler",
        "kernels",
        *(["arm"] if counting else []),
        ("routing_counts", counting),
        "all_reduce",
        "hier_rs",
        "load_model",
        "on_load",
    ]


# --- spec_verify_inputs: a model's non-greedy verify through
# sample_verify_chunk. A real runner verify: two requests with drafts of 3
# and 1 over a vocabulary of 8. Request 0 has 2 outputs, min_tokens 4 and stop
# token 1, so its draft positions 0-1 are below min_tokens; every row prefers
# token 1.
_SV_K = 3
_SV_VOCAB = 8
_SV_MIN_TOKS = {0: (4, 2, (1,), False)}
_SV_STOP = 1


def _sv_md(padded_num_reqs=2):
    import numpy as np

    draft_lengths = [3, 1] + [0] * (padded_num_reqs - 2)
    return NS(
        draft_token_ids=torch.tensor([1, 1, 1, 2], dtype=torch.int32),
        draft_lengths=torch.tensor(draft_lengths, dtype=torch.int32),
        draft_lengths_cpu=np.array(draft_lengths),
        target_logits_indices=torch.tensor([0, 1, 2, 4], dtype=torch.int32),
        bonus_logits_indices=torch.tensor(
            [3, 5] + [0] * (padded_num_reqs - 2), dtype=torch.int32
        ),
        segment_ids=torch.tensor([0, 0, 0, 1], dtype=torch.int64),
        group_indices=torch.tensor([0, 1, 2, 0], dtype=torch.int32),
    )


def _sv_logits(seed=0):
    # Flat enough that the draws decide most tokens; the stop token leads.
    logits = torch.randn((6, _SV_VOCAB), generator=torch.Generator().manual_seed(seed))
    logits[:, _SV_STOP] += 1.0
    return logits


def _sv_runner(hooks=None, *, no_top_k=True):
    """The runner's own verify programs on CPU, at temperature 1 (request 1
    at 0.5 with top-k 5 unless `no_top_k`), with `hooks` as its model
    hooks."""
    from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
        RejectionSampler,
    )

    runner = object.__new__(TPUModelRunner)
    runner.model_hooks = hooks if hooks is not None else ModelHooks()
    runner.input_batch = NS(
        temperature_cpu_tensor=torch.tensor([1.0, 1.0 if no_top_k else 0.5]),
        top_k_cpu_tensor=torch.tensor([_SV_VOCAB, _SV_VOCAB if no_top_k else 5]),
        top_p_cpu_tensor=torch.tensor([1.0, 1.0]),
        no_top_k=no_top_k,
        no_top_p=True,
    )
    runner.vocab_size = _SV_VOCAB
    spec_config = NS(
        num_speculative_tokens=_SV_K,
        rejection_sample_method="strict",
        synthetic_acceptance_rates=None,
    )
    runner.speculative_config = spec_config
    runner.rejection_sampler = RejectionSampler(spec_config, torch.device("cpu"))
    runner.sample_from_logits_func = runner.sample_from_logits
    runner._sampler_topk_candidates = lambda *_args: 0
    runner.device = torch.device("cpu")
    runner._unfenced_h2d_sources = []
    runner._registered_h2d_sources = set()
    runner._hidden_states_dtype = torch.bfloat16
    # Greedy drafting: the verify takes no q (draft_probs).
    runner.drafter = None
    return runner


def _sv_sampling_drafter(runner, q):
    """Make `runner`'s drafter sample its drafts, from the distributions q
    [num_tokens, vocab], which its verify then takes as draft_probs. Each q
    gather's arguments are recorded in `drafter.gathers`."""
    drafter = object.__new__(DSparkProposer)
    drafter.probabilistic = True
    drafter.gathers = []

    def gather_draft_probs(*args):
        drafter.gathers.append(args)
        return q

    drafter.gather_draft_probs = gather_draft_probs
    runner.drafter = drafter
    runner.input_batch.req_ids = ["r0", "r1"]
    return runner


def _sv_q(seed=0):
    # Not one-hot, so accepting x at p(x)/q(x) differs from p(x).
    noise = torch.randn((4, _SV_VOCAB), generator=torch.Generator().manual_seed(seed))
    return torch.softmax(noise, dim=-1)


def _sv_verify(runner, logits, *, grammar_output=None, all_greedy=False, seed=0):
    with torch.compiler.set_stance("force_eager"):
        return TPUModelRunner._sample_spec_verify_chunk(
            runner,
            logits,
            _sv_md(),
            grammar_output,
            NS(scheduled_spec_decode_tokens={}),
            0,
            2,
            all_greedy,
            torch.Generator().manual_seed(seed),
            False,
            _SV_MIN_TOKS,
        )


class _ReferenceVerify(ModelHooks):
    """A model's `sample_verify_chunk` over `verify_inputs`, sampling with the
    runner's own programs (the bonus sample and the rejection sampler of its
    non-greedy branch). A fused verify computes the same math."""

    def __init__(self):
        self.inputs = []

    def sample_verify_chunk(self, runner, chunk):
        from vllm_torchtpu.runner.spec_verify_inputs import verify_inputs

        inputs = verify_inputs(runner, chunk)
        if inputs is None:
            return None
        self.inputs.append(inputs)
        bonus_logits, target_logits = runner.spec_gather_bonus_and_target_logits(
            inputs.logits, inputs.bonus_logits_indices, inputs.target_logits_indices
        )
        bonus = runner.sample_from_logits_func(
            bonus_logits,
            inputs.temperatures,
            inputs.bonus_u,
            inputs.top_k,
            inputs.top_p,
            all_greedy=False,
            topk_candidates=inputs.topk_candidates,
            apply_topk_topp=inputs.apply_topk_topp,
        )
        seg = inputs.segment_ids
        return runner.rejection_sampler(
            draft_token_ids=inputs.draft_token_ids,
            num_draft_tokens=inputs.num_draft_tokens,
            target_logits=target_logits,
            bonus_token_ids=bonus.view(-1),
            segment_ids=seg,
            group_indices=inputs.group_indices,
            max_draft_tokens=inputs.max_draft_tokens,
            temperatures=inputs.temperatures[seg],
            top_k=inputs.top_k[seg],
            top_p=inputs.top_p[seg],
            accept_u=inputs.accept_u,
            recover_u=inputs.recover_u,
            do_sampling=True,
            topk_candidates=inputs.topk_candidates,
            apply_topk_topp=inputs.apply_topk_topp,
            draft_probs=inputs.draft_probs,
        )


@pytest.mark.parametrize("no_top_k", [True, False])
@pytest.mark.parametrize("seed", range(6))
def test_verify_inputs_reproduce_the_stock_non_greedy_verify(seed, no_top_k):
    """A hook that samples from `verify_inputs` with the runner's programs
    returns the stock verify's tokens for the same seed, with request 0 below
    min_tokens. A change to the draws, their order, the parameters or the
    min_tokens mask on either side fails this."""
    logits = _sv_logits(seed)
    want = _sv_verify(_sv_runner(no_top_k=no_top_k), logits, seed=seed)
    hooks = _ReferenceVerify()
    got = _sv_verify(_sv_runner(hooks, no_top_k=no_top_k), logits, seed=seed)
    assert len(hooks.inputs) == 1
    assert torch.equal(got, want)
    # The stop token is never selected below min_tokens (positions 0-1).
    assert _SV_STOP not in want[0, :2].tolist()


def test_verify_inputs_carry_q_from_a_sampling_drafter():
    """Under a drafter that samples its drafts, the stock verify takes q;
    `verify_inputs` carries the same q, so a hook that passes it to the
    rejection sampler returns the stock verify's tokens. Verifying the
    drafts as one-hot instead accepts them at p(x), not p(x)/q(x), which
    changes some of these seeds' tokens."""
    changed = 0
    for seed in range(6):
        logits, q = _sv_logits(seed), _sv_q(100 + seed)
        want = _sv_verify(_sv_sampling_drafter(_sv_runner(), q), logits, seed=seed)
        hooks = _ReferenceVerify()
        runner = _sv_sampling_drafter(_sv_runner(hooks), q)
        got = _sv_verify(runner, logits, seed=seed)
        assert len(hooks.inputs) == 1 and hooks.inputs[0].draft_probs is q
        assert torch.equal(got, want), seed
        # q is gathered once, for the chunk's requests and drafts.
        md = _sv_md()
        ((req_ids, draft_lengths, segment_ids, group_indices),) = runner.drafter.gathers
        assert req_ids == ["r0", "r1"]
        assert list(draft_lengths) == list(md.draft_lengths_cpu)
        assert torch.equal(segment_ids, md.segment_ids)
        assert torch.equal(group_indices, md.group_indices)
        one_hot = _sv_verify(_sv_runner(), logits, seed=seed)
        changed += not torch.equal(want, one_hot)
    # Else a verify that dropped q on both sides would pass the loop.
    assert changed


def test_verify_inputs_hold_the_runner_draws_and_params():
    """Bonus, accept and recover draws in the stock order; per-request params
    padded to the chunk's request bucket; min_tokens stops masked on the full
    logits (only request 0's draft rows 0-1)."""
    from vllm_torchtpu.runner.spec_verify_inputs import verify_inputs

    runner = _sv_runner(no_top_k=False)
    logits = _sv_logits()
    md = _sv_md(padded_num_reqs=4)
    chunk = model_adapters.VerifyChunk(
        logits=logits,
        md=md,
        grammar_output=None,
        scheduler_output=NS(),
        cur_start_idx=0,
        cur_end_idx=2,
        all_greedy=False,
        sampling_generator=torch.Generator().manual_seed(3),
        min_toks=_SV_MIN_TOKS,
    )
    with torch.compiler.set_stance("force_eager"):
        inputs = verify_inputs(runner, chunk)
    g = torch.Generator().manual_seed(3)
    assert torch.equal(inputs.bonus_u, torch.rand((4, _SV_VOCAB), generator=g))
    assert torch.equal(inputs.accept_u, torch.rand((4,), generator=g))
    assert torch.equal(inputs.recover_u, torch.rand((4, _SV_VOCAB), generator=g))
    assert inputs.temperatures.view(-1).tolist() == [1.0, 0.5, 1.0, 1.0]
    assert inputs.top_k.view(-1).tolist() == [0, 5, 0, 0]
    assert inputs.top_p.view(-1).tolist() == [1.0] * 4
    assert inputs.any_top_k is True
    assert inputs.max_draft_tokens == _SV_K and inputs.synthetic_mode is False
    assert inputs.topk_candidates == 0 and inputs.apply_topk_topp is True
    assert inputs.draft_token_ids is md.draft_token_ids
    assert inputs.num_draft_tokens is md.draft_lengths
    assert (inputs.logits[:2, _SV_STOP] < -1e30).all()
    assert torch.equal(inputs.logits[2:], logits[2:])
    assert torch.equal(inputs.logits[:2, :_SV_STOP], logits[:2, :_SV_STOP])


def test_verify_inputs_of_a_later_chunk_use_its_request_range():
    """A later chunk of a step (requests 1-2 of three): the per-request
    params, the min_tokens rows and the top-k candidates come from requests
    [1, 3), with chunk-local draft lengths. Request 0 is below min_tokens but
    outside the chunk, so it masks nothing; request 1 has 3 draft positions
    below min_tokens, so rows 0-2 are masked."""
    from vllm_torchtpu.runner.spec_verify_inputs import verify_inputs

    runner = _sv_runner(no_top_k=False)
    runner.input_batch.temperature_cpu_tensor = torch.tensor([0.7, 1.0, 0.5])
    runner.input_batch.top_k_cpu_tensor = torch.tensor([3, _SV_VOCAB, 5])
    runner.input_batch.top_p_cpu_tensor = torch.tensor([0.9, 1.0, 1.0])
    topk_calls = []

    def topk_candidates(*args):
        topk_calls.append(args)
        return 2

    runner._sampler_topk_candidates = topk_candidates
    logits = _sv_logits()
    chunk = model_adapters.VerifyChunk(
        logits=logits,
        md=_sv_md(),
        grammar_output=None,
        scheduler_output=NS(),
        cur_start_idx=1,
        cur_end_idx=3,
        all_greedy=False,
        sampling_generator=torch.Generator().manual_seed(3),
        min_toks={0: (4, 0, (_SV_STOP,), False), 1: (4, 1, (_SV_STOP,), False)},
    )
    with torch.compiler.set_stance("force_eager"):
        inputs = verify_inputs(runner, chunk)
    assert inputs.temperatures.view(-1).tolist() == [1.0, 0.5]
    assert inputs.top_k.view(-1).tolist() == [0, 5]
    assert inputs.top_p.view(-1).tolist() == [1.0, 1.0]
    assert topk_calls == [(1, 3, None)]
    assert inputs.topk_candidates == 2
    assert (inputs.logits[:3, _SV_STOP] < -1e30).all()
    assert torch.equal(inputs.logits[3:], logits[3:])
    assert torch.equal(inputs.logits[:3, :_SV_STOP], logits[:3, :_SV_STOP])


@pytest.mark.parametrize("case", ["greedy", "grammar", "top_tokens", "processors"])
def test_verify_inputs_leave_other_chunks_to_the_runner(case):
    """Greedy, grammar, top-tokens and chunk-processor chunks get None and
    take no draw, so the hook declines and the stock verify runs unchanged."""
    from vllm_torchtpu.runner.spec_verify_inputs import verify_inputs

    generator = torch.Generator().manual_seed(0)
    chunk = model_adapters.VerifyChunk(
        logits=_sv_logits(),
        md=_sv_md(),
        grammar_output=object() if case == "grammar" else None,
        scheduler_output=NS(),
        cur_start_idx=0,
        cur_end_idx=2,
        all_greedy=case == "greedy",
        sampling_generator=generator,
        top_tokens=case == "top_tokens",
        processors=(object(),) if case == "processors" else (),
    )
    state = generator.get_state()
    assert verify_inputs(_sv_runner(), chunk) is None
    assert torch.equal(generator.get_state(), state)
    if case in ("greedy", "grammar"):
        manager = NS(
            mask_spec_logits=lambda target, bonus, *_args: (target, bonus),
            mask_invalid_draft_tokens=lambda drafts, *_args, **_kwargs: drafts,
        )
        grammar = chunk.grammar_output
        hooks = _ReferenceVerify()
        runner = _sv_runner(hooks)
        runner.structured_decoding_manager = manager
        control = _sv_runner()
        control.structured_decoding_manager = manager
        kwargs = dict(grammar_output=grammar, all_greedy=case == "greedy")
        got = _sv_verify(runner, _sv_logits(), **kwargs)
        assert not hooks.inputs
        assert torch.equal(got, _sv_verify(control, _sv_logits(), **kwargs))


@pytest.mark.parametrize("live_q", [False, True])
def test_warm_verify_inputs_match_the_live_inputs(live_q):
    """The warm-up inputs have the live inputs' shapes and dtypes at the same
    bucket, so a program the model warms with them is the one serving runs.
    A live chunk drafted by a sampling drafter takes q, which
    `with_draft_probs` warms."""
    import dataclasses

    from vllm_torchtpu.runner.spec_verify_inputs import (
        verify_inputs,
        warm_verify_inputs,
    )

    runner = _sv_runner()
    if live_q:
        _sv_sampling_drafter(runner, _sv_q())
    md = _sv_md(padded_num_reqs=2)
    # A verify bucket (padded logits length 4, padded request count 2):
    # logits rows and draft slots are padded to the logits length, the
    # per-request tensors to the request count. The two differ, so a tensor
    # shaped by the wrong one fails.
    live = verify_inputs(
        runner,
        model_adapters.VerifyChunk(
            logits=_sv_logits()[:4].to(torch.bfloat16),
            md=md,
            grammar_output=None,
            scheduler_output=NS(),
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=False,
            sampling_generator=torch.Generator().manual_seed(0),
        ),
    )
    warm = warm_verify_inputs(runner, 4, 2, with_draft_probs=live_q)
    for field in dataclasses.fields(live):
        a, b = getattr(live, field.name), getattr(warm, field.name)
        if isinstance(a, torch.Tensor):
            assert (b.shape, b.dtype) == (a.shape, a.dtype), field.name
    assert (live.draft_probs is not None) == (warm.draft_probs is not None) == live_q
    # A sampling drafter's chunk can also verify without q, which the
    # default warms.
    assert warm_verify_inputs(runner, 4, 2).draft_probs is None
    assert warm.temperatures.view(-1).tolist() == [1.0] * 2
    assert warm.top_p.view(-1).tolist() == [1.0] * 2
    assert (warm.topk_candidates, warm.apply_topk_topp, warm.any_top_k) == (
        0,
        True,
        True,
    )
