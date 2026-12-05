# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The megakernel runner: the model's family builds and binds the program,
each step runs the stock forward on prompt rows and the program on the rest,
and asynchronous responses preserve worker state.

Ported from Inferact/google-vllm-torchtpu-agentx (k31p-agentx)
``tests/megakernel/test_runner.py``, with the family tests added and the
pipeline-stage and Kimi-K3.1 index-cache tests left out."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.config import LoadConfig

from vllm_torchtpu.megakernel import bridge, runner
from vllm_torchtpu.megakernel.program import KVGroup
from vllm_torchtpu.megakernel.runner import MegakernelModelRunner, MegakernelStepState
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState

from .megakernel_fakes import FAMILY, FakeProgram, register, vllm_config

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _fake_family(monkeypatch):
    register(monkeypatch)


@pytest.fixture(autouse=True)
def installs(monkeypatch):
    """``bridge.install`` calls, recorded instead of overriding torch_tpu and
    JAX for the rest of the session."""
    calls: list[str] = []
    monkeypatch.setattr(bridge, "install", lambda: calls.append("install"))
    return calls


def _bare_runner(config) -> MegakernelModelRunner:
    """A runner without ``TPUModelRunner.__init__`` (no device)."""
    instance = MegakernelModelRunner.__new__(MegakernelModelRunner)
    instance.vllm_config = config
    instance._capabilities = FAMILY.capabilities(None)
    instance._prefills = False
    instance._prefill_fence = None
    instance._stock_view = False
    instance._stock_released = False
    instance._context_drafter = None
    instance._planned_kv = None
    return instance


def test_load_model_loads_the_stock_model_and_builds_the_program(monkeypatch, installs):
    loaded = []
    build = type(FAMILY).build
    monkeypatch.setattr(
        type(FAMILY),
        "build",
        lambda self, *args: installs.append("build") or build(self, *args),
    )

    def stock_load_model(self):
        loaded.append(
            (self.load_config.load_format, self.load_config.model_loader_extra_config)
        )
        self.model = "stock model"

    monkeypatch.setattr(TPUModelRunner, "load_model", stock_load_model)
    monkeypatch.setattr(runner, "get_tensor_model_parallel_rank", lambda: 3)
    captured = []
    monkeypatch.setattr(
        TPUModelRunner, "capture_model", lambda self: captured.append("stock")
    )
    config = vllm_config(extra={"fake_option": 7})
    config.load_config = LoadConfig(
        load_format="megakernel", model_loader_extra_config={"fake_option": 7}
    )
    instance = _bare_runner(config)
    instance.mesh, instance.load_config = None, config.load_config
    instance._program_eager_mode = _Nothing
    instance.load_model()
    # The pinned-host operand support goes in before the program builds.
    assert installs == ["install", "build"]
    # The stock model through the loader options' load format (default auto).
    assert loaded == [("auto", {})]
    assert instance.load_config is config.load_config
    assert instance._extra_kv_layers == ("draft layers of", config)
    program = instance.program
    assert isinstance(program, FakeProgram) and program.rank == 3
    assert program.config.loader_options == {"fake_option": 7}
    assert program.calls == [("share_weights", "stock model")]
    instance.capture_model()
    assert captured == ["stock"]
    assert program.calls == [("share_weights", "stock model"), "warmup"]


def test_the_family_shapes_the_kv_specs_and_the_bound_caches(monkeypatch):
    monkeypatch.setattr(
        TPUModelRunner, "get_kv_cache_spec", lambda self: {"layers.0.attn": "spec"}
    )
    config = vllm_config()
    layer = SimpleNamespace(kv_cache="pool")
    config.compilation_config = SimpleNamespace(
        static_forward_context={"layers.0.attn": layer, "norm": SimpleNamespace()}
    )
    instance = _bare_runner(config)
    assert instance.get_kv_cache_spec() == {"layers.0.attn": ("allocated", "spec")}

    instance.program = FakeProgram(None, 0)
    instance.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=["layers.0.attn"])]
    )
    builder = SimpleNamespace(kv_cache_group_id=0, target_block_size=256)
    instance.attn_groups = [
        [SimpleNamespace(metadata_builders=[builder], layer_names=["layers.0.attn"])]
    ]
    table = SimpleNamespace(get_cpu_tensor=lambda: torch.zeros(4, 33))
    instance.input_batch = SimpleNamespace(block_table=[table])
    instance._bind_program()
    assert instance.program.caches == {"layers.0.attn": ("bound", "pool")}
    assert instance.program.groups == [KVGroup(("layers.0.attn",), 256, 33)]


def test_the_batch_writes_no_device_sampling_metadata(monkeypatch):
    """Requests with a temperature make vLLM's metadata refresh write device
    tensors the program never reads (each one a new executable of the
    program's next op): the batch keeps only the batch-update bookkeeping."""
    monkeypatch.setattr(TPUModelRunner, "initialize_kv_cache", lambda self, c: None)
    instance = _bare_runner(vllm_config())
    resets = []
    builder = SimpleNamespace(get_and_reset=resets.append)
    instance.input_batch = SimpleNamespace(
        num_reqs=3, batch_update_builder=builder, refresh_metadata=None
    )
    instance._bind_program = lambda: None
    instance.initialize_kv_cache(None)
    instance.input_batch.refresh_metadata()
    assert resets == [3]


def _step_runner(config, program):
    """A runner over a two-request persistent batch, one decode token each."""
    instance = _bare_runner(config)
    instance.program = program
    instance.execute_model_state = None
    instance._finished_req_ids_pending = set()
    instance.speculative_config = None
    instance.scheduler_config = config.scheduler_config
    instance.kv_cache_config = SimpleNamespace(kv_cache_groups=[object()])
    tables = torch.arange(8, dtype=torch.int32).reshape(2, 4)
    instance.input_batch = SimpleNamespace(
        num_reqs=2,
        req_ids=["a", "b"],
        token_ids_cpu=np.arange(20, dtype=np.int32).reshape(2, 10),
        block_table=[SimpleNamespace(get_cpu_tensor=lambda: tables)],
    )
    instance.requests = {
        req_id: SimpleNamespace(
            num_computed_tokens=5,
            num_tokens=6,
            num_prompt_tokens=4,
            sampling_params=SimpleNamespace(
                temperature=0.0, top_p=1.0, top_k=0, seed=None
            ),
        )
        for req_id in ("a", "b")
    }
    instance._update_states = lambda scheduler_output: None
    instance._replay_starts = {"b": 2}
    instance._flush_disjoint_async_results = lambda: None
    instance._program_eager_mode = _Nothing
    return instance


def test_a_step_hands_the_batch_to_the_program():
    program = FakeProgram(None, 0)
    instance = _step_runner(vllm_config(), program)
    instance._finished_req_ids_pending = {"earlier"}
    scheduled = SimpleNamespace(
        finished_req_ids={"done"},
        preempted_req_ids=None,
        total_num_scheduled_tokens=2,
        num_scheduled_tokens={"a": 1, "b": 1},
        scheduled_spec_decode_tokens={"b": [7, 8]},
    )
    assert MegakernelModelRunner.execute_model(instance, scheduled) is None
    (step_input,) = program.steps
    assert set(step_input.finished) == {"earlier", "done"}
    first, second = step_input.requests
    assert (first.req_id, first.computed, first.scheduled) == ("a", 5, 1)
    assert first.token_ids.tolist() == list(range(10))
    assert second.block_tables[0].tolist() == [4, 5, 6, 7]
    assert (first.replay_start, second.replay_start) == (-1, 2)
    assert second.sampling.temperature == 0.0
    state = instance.execute_model_state
    assert state.tokens.tolist() == [[0], [1]]
    assert state.num_draft_per_req == {0: 0, 1: 2}
    assert instance._finished_req_ids_pending == set()


class _Nothing:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _StageTiming:
    def __init__(self):
        self.taken = 0

    def take_samples(self):
        self.taken += 1
        return [], []


def test_async_sample_tokens_preserves_local_state(monkeypatch):
    tokens = torch.tensor([[101], [202]], dtype=torch.int32)
    copy_state = AsyncTPUCopyState(
        chunks_cpu=[tokens],
        chunk_real_lens=[2],
        copy_ready_event=None,
        completed=True,
    )
    monkeypatch.setattr(
        AsyncTPUCopyState, "from_device_chunks", lambda *args: copy_state
    )
    scheduled = SimpleNamespace(num_scheduled_tokens={"a": 1, "b": 1})
    instance = SimpleNamespace(
        execute_model_state=MegakernelStepState(scheduled, tokens, {0: 0, 1: 0}),
        input_batch=SimpleNamespace(
            num_reqs=2, req_ids=["a", "b"], req_id_to_index={"a": 0, "b": 1}
        ),
        requests={
            request_id: SimpleNamespace(num_computed_tokens=10, num_tokens=11)
            for request_id in ("a", "b")
        },
        scheduler_config=SimpleNamespace(async_scheduling=True),
        _prefills=False,
        _prefill_fence=None,
        _stage_timing=_StageTiming(),
        _modify_prev_results=lambda: None,
        _update_placeholder=lambda *args: {"a": 0, "b": 1},
    )
    result = MegakernelModelRunner.sample_tokens(instance).get_output()
    assert result.kv_connector_output is None
    # The stock forward's stage samples do not pile up.
    assert instance._stage_timing.taken == 1
    assert instance._pre_async_results.req_ids == ["a", "b"]
    assert instance._pre_async_results.copy_state is copy_state
    assert copy_state.sampled_token_ids_cpu.tolist() == [[101], [202]]
    assert result.req_ids == ["a", "b"]
    assert result.sampled_token_ids == [[101], [202]]


def test_a_tokenless_prefill_step_leaves_the_next_step_unblocked(monkeypatch):
    """Prefill steps whose rows are all partial prompt chunks: no copy for the
    next step to wait on; each waits the previous such step's copy instead."""
    copies = []

    class Copy:
        def __init__(self):
            self.waited = False

        def wait(self):
            self.waited = True

    monkeypatch.setattr(
        AsyncTPUCopyState,
        "from_device_chunks",
        lambda *args: copies.append(Copy()) or copies[-1],
    )
    tokens = torch.full((1, 1), -1, dtype=torch.int32)
    instance = SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=1, req_ids=["a"], req_id_to_index={"a": 0}
        ),
        requests={"a": SimpleNamespace(num_computed_tokens=0, num_tokens=10000)},
        scheduler_config=SimpleNamespace(async_scheduling=True),
        _prefills=True,
        _prefill_fence=None,
        _stage_timing=_StageTiming(),
        _modify_prev_results=lambda: None,
        _update_placeholder=lambda *args: {},
    )
    for step in range(3):
        scheduled = SimpleNamespace(num_scheduled_tokens={"a": 2048})
        instance.execute_model_state = MegakernelStepState(scheduled, tokens, {0: 0})
        result = MegakernelModelRunner.sample_tokens(instance)
        assert result.copy_state is None
        assert instance._pre_async_results.copy_state is None
        assert result.get_output().sampled_token_ids == [[]]
        instance.requests["a"].num_computed_tokens += 2048
        assert [c.waited for c in copies] == [True] * step + [False]
    # A step that emits a token copies its tokens for the next step again,
    # without waiting the last token-less step's copy: a decode row beside a
    # partial prompt chunk gets its token as before.
    instance.input_batch = SimpleNamespace(
        num_reqs=2, req_ids=["a", "b"], req_id_to_index={"a": 0, "b": 1}
    )
    instance.requests["b"] = SimpleNamespace(num_computed_tokens=4, num_tokens=5)
    scheduled = SimpleNamespace(num_scheduled_tokens={"a": 2048, "b": 1})
    both = torch.tensor([[-1], [7]], dtype=torch.int32)
    instance.execute_model_state = MegakernelStepState(scheduled, both, {0: 0, 1: 0})
    result = MegakernelModelRunner.sample_tokens(instance)
    assert result.copy_state is copies[-1] and instance._prefill_fence is None
    assert instance._pre_async_results.copy_state is copies[-1]
    assert [c.waited for c in copies] == [True, True, False, False]


def test_preempted_requests_reach_the_program_with_finished_ones():
    instance = _bare_runner(vllm_config())
    instance.execute_model_state = None
    instance._update_states = lambda scheduler_output: None
    instance._finished_req_ids_pending = set()
    instance.scheduler_config = SimpleNamespace(async_scheduling=False)
    # A zero-token step: the program runs on a later one.
    scheduled = SimpleNamespace(
        finished_req_ids={"done"},
        preempted_req_ids={"preempted"},
        total_num_scheduled_tokens=0,
    )
    MegakernelModelRunner.execute_model(instance, scheduled)
    assert instance._finished_req_ids_pending == {"done", "preempted"}


def test_other_speculation_is_refused():
    config = vllm_config(speculative={"method": "eagle3"})
    with pytest.raises(NotImplementedError, match="drafts with dspark, not"):
        MegakernelModelRunner(config, "tpu:0")


def test_a_prefilling_program_leaves_no_stock_graph(monkeypatch):
    def stock(*args, **kwargs):
        raise AssertionError("the stock runner compiled or ran its model")

    for name in ("profile_run", "capture_model", "_dummy_run"):
        monkeypatch.setattr(TPUModelRunner, name, stock)
    program = FakeProgram(None, 0)
    instance = _bare_runner(vllm_config())
    instance.program = program
    instance._prefills = True
    instance._program_eager_mode = _Nothing
    instance.profile_run(2048)
    instance.capture_model()
    assert program.calls == ["warmup"]
    with pytest.raises(RuntimeError, match="prefills"):
        instance._dummy_run(2048)
    with pytest.raises(RuntimeError, match="prefills"):
        instance._warm_context_drafter()


@pytest.mark.parametrize(
    ("computed", "scheduled", "num_tokens", "stock", "program"),
    [
        (9, 1, 10, 0, (9, 1)),  # a decode
        (9, 6, 10, 0, (9, 6)),  # a verify (async: drafts beyond the known)
        (0, 8, 20, 8, None),  # a partial prompt chunk
        (0, 19, 20, 19, None),  # up to the next-to-last token
        (16, 4, 20, 3, (19, 1)),  # the last chunk: its last token decodes
        (19, 1, 20, 0, (19, 1)),  # the last token alone (a prefix hit)
        (5, 0, 20, 0, None),  # not scheduled
    ],
)
def test_split_row(computed, scheduled, num_tokens, stock, program):
    assert runner.split_row(computed, scheduled, num_tokens) == (stock, program)


class _Batch:
    """A persistent batch: rows by index, ``num_reqs`` from the index."""

    def __init__(self, req_ids):
        self._req_ids = list(req_ids)
        self.req_id_to_index = {r: i for i, r in enumerate(req_ids)}
        self.token_ids_cpu = np.arange(4 * 40, dtype=np.int32).reshape(4, 40)
        self.rows = list(range(len(req_ids)))  # each row's original index
        tables = [torch.arange(16, dtype=torch.int32).reshape(4, 4)]
        self.block_table = [SimpleNamespace(get_cpu_tensor=lambda: tables[0])]

    @property
    def req_ids(self):
        return self._req_ids

    @property
    def num_reqs(self):
        return len(self.req_id_to_index)

    def swap_states(self, i, j):
        a, b = self._req_ids[i], self._req_ids[j]
        self._req_ids[i], self._req_ids[j] = b, a
        self.req_id_to_index[a], self.req_id_to_index[b] = j, i
        self.rows[i], self.rows[j] = self.rows[j], self.rows[i]
        self.token_ids_cpu[[i, j]] = self.token_ids_cpu[[j, i]]


def test_a_split_step_runs_the_stock_on_prompt_rows_then_the_program(monkeypatch):
    from vllm.v1.core.sched.output import SchedulerOutput

    seen = []

    def stock(self, view, intermediate_tensors=None):
        batch = self.input_batch
        seen.append(
            (
                dict(view.num_scheduled_tokens),
                view.total_num_scheduled_tokens,
                batch.num_reqs,
                set(batch.req_ids[: batch.num_reqs]),
                self._stock_view,
            )
        )
        self.execute_model_state = "stock logits"

    monkeypatch.setattr(TPUModelRunner, "execute_model", stock)
    program = FakeProgram(None, 0)
    instance = _step_runner(vllm_config(), program)
    instance.input_batch = _Batch(["d", "p", "f", "l"])
    state = {"d": (9, 10), "p": (0, 20), "f": (16, 20), "l": (29, 30)}
    instance.requests = {
        r: SimpleNamespace(
            num_computed_tokens=c,
            num_tokens=n,
            num_prompt_tokens=n if r != "d" else 4,
            sampling_params=SimpleNamespace(
                temperature=0.0, top_p=1.0, top_k=0, seed=None
            ),
        )
        for r, (c, n) in state.items()
    }
    scheduled = SchedulerOutput.make_empty()
    scheduled.num_scheduled_tokens = {"d": 1, "p": 8, "f": 4, "l": 1}
    scheduled.total_num_scheduled_tokens = 14
    MegakernelModelRunner.execute_model(instance, scheduled)
    assert seen == [({"p": 8, "f": 3}, 11, 2, {"p", "f"}, True)]
    assert not instance._stock_view
    batch = instance.input_batch
    assert batch.req_id_to_index == {r: i for i, r in enumerate(batch.req_ids)}
    (step_input,) = program.steps
    rows = [(r.req_id, r.computed, r.scheduled) for r in step_input.requests]
    assert sorted(rows[:3]) == [("d", 9, 1), ("f", 19, 1), ("l", 29, 1)]
    assert rows[3] == ("p", 0, 0)
    for i, request in enumerate(step_input.requests):
        assert request.token_ids.tolist() == batch.token_ids_cpu[i].tolist()
    assert isinstance(instance.execute_model_state, MegakernelStepState)


def test_a_prefilling_program_takes_a_split_steps_prompt_rows(monkeypatch):
    from vllm.v1.core.sched.output import SchedulerOutput

    def stock(self, view, intermediate_tensors=None):
        raise AssertionError("the stock forward ran")

    monkeypatch.setattr(TPUModelRunner, "execute_model", stock)
    program = FakeProgram(None, 0)
    instance = _step_runner(vllm_config(), program)
    instance._prefills = True
    instance._replay_starts = {}
    instance.input_batch = _Batch(["d", "p", "f"])
    state = {"d": (9, 10), "p": (0, 20), "f": (16, 20)}
    instance.requests = {
        r: SimpleNamespace(
            num_computed_tokens=c,
            num_tokens=n,
            num_prompt_tokens=n if r != "d" else 4,
            sampling_params=SimpleNamespace(
                temperature=0.0, top_p=1.0, top_k=0, seed=None
            ),
        )
        for r, (c, n) in state.items()
    }
    scheduled = SchedulerOutput.make_empty()
    scheduled.num_scheduled_tokens = {"d": 1, "p": 8, "f": 4}
    scheduled.total_num_scheduled_tokens = 13
    MegakernelModelRunner.execute_model(instance, scheduled)
    (prompt,) = program.prefills
    rows = sorted((r.req_id, r.computed, r.scheduled) for r in prompt)
    assert rows == [("f", 16, 3), ("p", 0, 8)]
    # Each row's block table at its batch row when the step began.
    for request in prompt:
        i = {"p": 1, "f": 2}[request.req_id]
        assert request.block_tables[0].tolist() == list(range(4 * i, 4 * i + 4))
    (step_input,) = program.steps
    rows = sorted((r.req_id, r.computed, r.scheduled) for r in step_input.requests)
    assert rows[:2] == [("d", 9, 1), ("f", 19, 1)]


def test_the_stock_forward_of_a_split_step_keeps_the_batch_states(monkeypatch):
    monkeypatch.setattr(TPUModelRunner, "_update_states", lambda self, out: "updated")
    instance = _bare_runner(vllm_config())
    instance._stock_view = True
    assert instance._update_states(SimpleNamespace()) is None
    instance._stock_view = False
    scheduled = SimpleNamespace(scheduled_new_reqs=[], kv_cache_block_copies=["copy"])
    assert instance._update_states(scheduled) == "updated"
    assert scheduled.kv_cache_block_copies == ["copy"]  # the stock runner's


def test_admission_refuses_sampling_the_program_does_not_implement(monkeypatch):
    """A request the front end let through with parameters the ops do not
    implement fails at admission instead of being sampled wrong."""
    from vllm.sampling_params import SamplingParams

    monkeypatch.setattr(TPUModelRunner, "_update_states", lambda self, out: "updated")
    instance = _bare_runner(vllm_config())

    def admit(**params):
        new = SimpleNamespace(req_id="r1", sampling_params=SamplingParams(**params))
        return instance._update_states(SimpleNamespace(scheduled_new_reqs=[new]))

    assert admit(temperature=0.7) == "updated"
    with pytest.raises(ValueError, match="request r1: .*does not support top_p"):
        admit(temperature=0.7, top_p=0.9)
    with pytest.raises(ValueError, match="does not support seed"):
        admit(temperature=0.7, seed=3)


def test_a_prefilling_program_plans_the_kv_pool_its_programs_fit_beside(
    monkeypatch,
):
    """The pool shrinks by the bytes the program's ops reloaded on a second
    warm run, until none reload; vLLM's same config then reuses that pool."""
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.kv_cache_interface import KVCacheTensor

    instance = _bare_runner(vllm_config())
    instance._prefills = True
    instance.vllm_config.cache_config.kv_cache_layout = "NHD"
    reloads = [3 << 30, 0]
    events = []

    class Program:
        def warmup(self, strict=True):
            assert not strict
            return reloads.pop(0)

    def configs(vllm_config, specs, available):
        (size,) = available
        return [
            SimpleNamespace(
                num_blocks=size // 1024,
                kv_cache_tensors=[
                    KVCacheTensor(
                        size=size, layers=["l"], layer_stride=0, block_stride=0
                    )
                ],
            )
        ]

    instance.program = Program()
    monkeypatch.setattr(kv_cache_utils, "get_kv_cache_configs", configs)
    monkeypatch.setattr(MegakernelModelRunner, "get_kv_cache_spec", lambda self: {})
    monkeypatch.setattr(
        TPUModelRunner,
        "initialize_kv_cache",
        lambda self, c: events.append(c.num_blocks),
    )
    monkeypatch.setattr(
        runner.MegakernelModelRunner, "_bind_program", lambda self: None
    )
    monkeypatch.setattr(
        runner.MegakernelModelRunner, "_skip_device_sampling_metadata", lambda s: None
    )
    monkeypatch.setattr(
        runner.MegakernelModelRunner,
        "_release_kv_cache",
        lambda self, pool: events.append("release"),
    )
    monkeypatch.setattr(
        runner.MegakernelModelRunner, "_program_eager_mode", lambda self: _nothing()
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda t, op, group: None)
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "get_tp_group", lambda: SimpleNamespace(cpu_group=None)
    )
    monkeypatch.setattr(runner, "_in_use", lambda: 0)
    # The first shrink takes half the reloaded bytes (an upper bound).
    available = instance.plan_kv_cache(10 << 30, lambda a: a)
    assert available == (10 << 30) - (3 << 29) - runner._PLAN_SLACK
    first, second = 10 << 20, available // 1024
    assert events == [first, "release", second]
    # vLLM's config for the planned bytes: the warmed pool, not allocated again.
    instance.initialize_kv_cache(configs(None, None, [available])[0])
    assert events == [first, "release", second]


def _nothing():
    import contextlib

    return contextlib.nullcontext()


def test_a_program_that_prefills_releases_the_stock_arrays(monkeypatch):
    released = []
    monkeypatch.setattr(
        type(FAMILY),
        "release_stock",
        lambda self, program, models: released.append(list(models)),
    )
    monkeypatch.setattr(
        TPUModelRunner,
        "load_model",
        lambda self: setattr(self, "model", "stock model"),
    )
    kernels = []
    monkeypatch.setattr(
        TPUModelRunner,
        "_initialize_attention_kernels",
        lambda self, force=False: kernels.append(force),
    )
    monkeypatch.setattr(runner, "get_tensor_model_parallel_rank", lambda: 0)
    for prefills in (False, True):
        config = vllm_config()
        config.load_config = LoadConfig(
            load_format="megakernel", model_loader_extra_config={}
        )
        instance = _bare_runner(config)
        instance._prefills = prefills
        instance.mesh, instance.load_config = None, config.load_config
        instance.load_model()
        instance._initialize_attention_kernels(True)
    assert released == [["stock model"]]
    assert kernels == [True]
