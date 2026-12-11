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
"""The batch-1 host trims (``runner.host_trims``): the rule that turns them
on, the AOT guard skip for draft programs, the connector predicate cache,
the connector stats cadence, the DP-size cache and the process-wide
``tpu_runner`` settings. CPU only: compiled functions use the eager backend.
"""

from __future__ import annotations

import contextlib
import gc
import sys
import types

import pytest
import torch

from vllm_torchtpu import utils as vu
from vllm_torchtpu.compilation import fast_dispatch as fd
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.runner import fast_forward_context as ffc
from vllm_torchtpu.runner import host_trims, runner_options


class _AOTFn:
    def __init__(self):
        self._guard_check_enabled = True

    def disable_guard_check(self):
        self._guard_check_enabled = False


def _draft_config(evaluate_guards):
    # Built through vLLM's own constructors, so a renamed field fails here:
    # they refuse an unknown keyword, while assigning an unknown attribute to
    # an instance would just add it.
    from vllm.config.compilation import CompilationConfig, DynamicShapesConfig

    cc = CompilationConfig(
        dynamic_shapes_config=DynamicShapesConfig(evaluate_guards=evaluate_guards)
    )
    return types.SimpleNamespace(compilation_config=cc)


def _compiled_module():
    return types.SimpleNamespace(aot_compiled_fn=_AOTFn())


def test_aot_skip_guards_matches_vllm_load_policy(monkeypatch):
    host_trims._reset_for_tests()
    monkeypatch.setattr(host_trims, "AOT_SKIP_GUARDS", True)
    m = _compiled_module()
    assert host_trims.maybe_skip_aot_guards(m, _draft_config(False)) is True
    assert m.aot_compiled_fn._guard_check_enabled is False
    # Once per module.
    assert host_trims.maybe_skip_aot_guards(m, _draft_config(False)) is False
    keep = _compiled_module()
    assert host_trims.maybe_skip_aot_guards(keep, _draft_config(True)) is False
    assert keep.aot_compiled_fn._guard_check_enabled is True


def test_aot_skip_guards_fails_on_a_config_without_evaluate_guards(monkeypatch):
    # A renamed evaluate_guards must fail, not read as "keep the guards".
    host_trims._reset_for_tests()
    monkeypatch.setattr(host_trims, "AOT_SKIP_GUARDS", True)
    renamed = types.SimpleNamespace(
        compilation_config=types.SimpleNamespace(
            dynamic_shapes_config=types.SimpleNamespace()
        )
    )
    m = _compiled_module()
    with pytest.raises(AttributeError, match="evaluate_guards"):
        host_trims.maybe_skip_aot_guards(m, renamed)
    assert m.aot_compiled_fn._guard_check_enabled is True


def test_aot_skip_guards_off_by_default(monkeypatch):
    host_trims._reset_for_tests()
    monkeypatch.setattr(host_trims, "AOT_SKIP_GUARDS", False)
    m = _compiled_module()
    assert host_trims.maybe_skip_aot_guards(m, _draft_config(False)) is False
    assert m.aot_compiled_fn._guard_check_enabled is True


def test_aot_skip_guards_waits_for_compiled_fn(monkeypatch):
    host_trims._reset_for_tests()
    monkeypatch.setattr(host_trims, "AOT_SKIP_GUARDS", True)
    m = types.SimpleNamespace()
    cfg = _draft_config(False)
    assert host_trims.maybe_skip_aot_guards(m, cfg) is False  # not compiled yet
    m.aot_compiled_fn = _AOTFn()
    assert host_trims.maybe_skip_aot_guards(m, cfg) is True


def test_connector_env_cache(monkeypatch):
    monkeypatch.setattr(tc, "_env_predicate_cache", {})
    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
    monkeypatch.setattr(host_trims, "ENABLED", False)
    assert tc._use_raiden_stage3_transport() is True
    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "zmq")
    assert tc._use_raiden_stage3_transport() is False  # off: follows env
    monkeypatch.setattr(host_trims, "ENABLED", True)
    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
    assert tc._use_raiden_stage3_transport() is True
    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "zmq")
    assert tc._use_raiden_stage3_transport() is True  # on: first answer kept
    glm = tc._use_raiden_glm_admission()
    assert tc._use_raiden_glm_admission() is glm
    assert set(tc._env_predicate_cache) == {"stage3", "glm"}


# --- KV connector stats cadence ----------------------------------------------


def _get_finished(monkeypatch, every, samples=((), ())):
    from vllm_torchtpu.runner import tpu_runner as tr

    calls = {"stats": 0}

    class Conn:
        def get_transfer_results(self, finished):
            return types.SimpleNamespace(
                finished_sending=set(), finished_recving=set(), failed_recving=set()
            )

        def get_block_ids_with_load_errors(self):
            return set()

        def build_connector_worker_meta(self):
            return None

        def get_kv_connector_stats(self):
            calls["stats"] += 1
            return {"n": calls["stats"]}

        def clear_connector_metadata(self):
            pass

    conn = Conn()
    monkeypatch.setattr(tr, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(tr, "get_kv_transfer_group", lambda: conn)
    monkeypatch.setattr(host_trims, "CONN_STATS_EVERY", every)
    runner = types.SimpleNamespace(
        _stage_timing=types.SimpleNamespace(take_samples=lambda: samples),
        kv_cache_config=types.SimpleNamespace(kv_cache_groups=[1]),
        _conn_stats_step=0,
    )
    so = types.SimpleNamespace(finished_req_ids=set())
    outs = [
        tr.TPUModelRunner.get_finished_kv_transfers(runner, so)[6] for _ in range(8)
    ]
    return outs, calls["stats"]


def test_conn_stats_every_step_by_default(monkeypatch):
    outs, n = _get_finished(monkeypatch, 1)
    assert n == 8 and all(o is not None for o in outs)


def test_conn_stats_throttled(monkeypatch):
    outs, n = _get_finished(monkeypatch, 4)
    assert n == 2
    assert [o is not None for o in outs] == [False, False, False, True] * 2


def test_conn_stats_polled_when_runner_timings_pending(monkeypatch):
    outs, n = _get_finished(monkeypatch, 4, samples=([1.0], []))
    assert n == 8 and all(o is not None for o in outs)


# --- process-wide tpu_runner settings ------------------------------------------


def test_switch_interval_applied_from_the_first_step(monkeypatch):
    orig = sys.getswitchinterval()
    monkeypatch.setattr(host_trims, "SWITCH_US", 200)
    monkeypatch.setattr(host_trims, "GC_FREEZE", False)
    monkeypatch.setattr(
        host_trims, "_hook", {"n": 0, "applied": False, "frozen": False}
    )
    try:
        host_trims.on_step()
        assert abs(sys.getswitchinterval() - 200e-6) < 1e-9
        host_trims.on_step()
        assert abs(sys.getswitchinterval() - 200e-6) < 1e-9
    finally:
        sys.setswitchinterval(orig)


def test_gc_freeze_after_n_steps(monkeypatch):
    orig = gc.get_threshold()
    monkeypatch.setattr(host_trims, "SWITCH_US", 0)
    monkeypatch.setattr(host_trims, "GC_FREEZE", True)
    monkeypatch.setattr(host_trims, "GC_FREEZE_AFTER_STEPS", 3)
    monkeypatch.setattr(host_trims, "GC_FREEZE_GEN0_THRESHOLD", 12345)
    monkeypatch.setattr(
        host_trims, "_hook", {"n": 0, "applied": False, "frozen": False}
    )
    try:
        host_trims.on_step()
        host_trims.on_step()
        assert gc.get_threshold()[0] == orig[0] and not host_trims._hook["frozen"]
        host_trims.on_step()
        assert host_trims._hook["frozen"] and gc.get_threshold()[0] == 12345
        assert gc.get_freeze_count() > 0
    finally:
        gc.unfreeze()
        gc.set_threshold(*orig)


def test_dp_size_cache(monkeypatch):
    pc1 = types.SimpleNamespace(data_parallel_size=4)
    pc2 = types.SimpleNamespace(data_parallel_size=2)
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
    monkeypatch.setattr(vu, "_dp_size_cache_on", False)
    monkeypatch.setattr(vu, "_dp_size_config", None)
    monkeypatch.setattr(vu, "_dp_size_value", 0)
    assert vu.get_dp_size(pc1) == 4
    vu.cache_dp_size(True)
    assert vu.get_dp_size(pc1) == 4
    pc1.data_parallel_size = 8  # cached for the same config object
    assert vu.get_dp_size(pc1) == 4
    assert vu.get_dp_size(pc2) == 2  # another config object refreshes
    monkeypatch.setenv("TORCH_TPU_DP_SIZE", "3")
    assert vu.get_dp_size(types.SimpleNamespace(data_parallel_size=1)) == 3


# --- the batch-1 rule ------------------------------------------------------------


def _config(max_num_seqs, kv_role=None, runner=None):
    kv = None
    if kv_role is not None:
        kv = types.SimpleNamespace(
            is_kv_producer=kv_role in ("kv_producer", "kv_both"),
            is_kv_consumer=kv_role in ("kv_consumer", "kv_both"),
        )
    additional = {} if runner is None else {"tpu_runner": runner}
    return types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=max_num_seqs),
        kv_transfer_config=kv,
        additional_config=additional,
    )


@pytest.fixture
def restore_trims():
    yield
    host_trims.configure(_config(256))
    host_trims._configured = False


@pytest.mark.parametrize(
    "max_num_seqs, kv_role, expected",
    [
        (1, None, True),
        (1, "kv_consumer", True),
        (1, "kv_both", True),
        (1, "kv_producer", False),
        (2, None, False),
        (2, "kv_consumer", False),
        (256, None, False),
    ],
)
def test_rule_is_batch1_decode(max_num_seqs, kv_role, expected):
    assert host_trims.rule(_config(max_num_seqs, kv_role)) is expected


def test_rule_reads_vllms_config_fields():
    # vLLM's own config objects, so a renamed field fails here.
    from vllm.config import KVTransferConfig, SchedulerConfig

    def cfg(kv_role):
        return types.SimpleNamespace(
            scheduler_config=SchedulerConfig(
                max_num_seqs=1, max_model_len=4096, is_encoder_decoder=False
            ),
            kv_transfer_config=KVTransferConfig(
                kv_connector="TPURaidenConnector", kv_role=kv_role
            ),
        )

    assert host_trims.rule(cfg("kv_consumer")) is True
    assert host_trims.rule(cfg("kv_both")) is True
    assert host_trims.rule(cfg("kv_producer")) is False


def test_rule_fails_on_a_config_without_its_fields():
    # A KV config without is_kv_producer (say, renamed upstream) must not
    # read as "not a producer" and turn the trims on for a prefill engine.
    renamed = _config(1)
    renamed.kv_transfer_config = types.SimpleNamespace(is_kv_consumer=False)
    with pytest.raises(AttributeError, match="is_kv_producer"):
        host_trims.rule(renamed)
    with pytest.raises(AttributeError, match="scheduler_config"):
        host_trims.rule(types.SimpleNamespace(kv_transfer_config=None))


def test_configure_turns_every_trim_on_and_off(restore_trims):
    host_trims.configure(_config(1, "kv_consumer"))
    assert host_trims.ENABLED and host_trims.AOT_SKIP_GUARDS
    assert host_trims.CONN_STATS_EVERY == host_trims.CONN_STATS_EVERY_ON == 16
    assert ffc.enabled() and vu._dp_size_cache_on
    host_trims.configure(_config(2, "kv_consumer"))
    assert not host_trims.ENABLED and not host_trims.AOT_SKIP_GUARDS
    assert host_trims.CONN_STATS_EVERY == 1
    assert not ffc.enabled() and not vu._dp_size_cache_on


_FACTOR = 2


def _fn_global(x):
    # The program bakes in the module global: Dynamo guards on its value.
    return x * _FACTOR


def test_the_rule_keeps_every_guard_check(monkeypatch, restore_trims):
    """Under the batch-1 rule, with tpu_compile.fast_compiled_call on, each
    direct dispatch still runs the cache entry's whole guard check: once a
    module global the program reads changes, the next call with the same
    arguments runs a program compiled for the new value."""
    host_trims.configure(_config(1))
    assert host_trims.ENABLED
    torch._dynamo.reset()
    fd.configure(fast=True)
    try:
        compiled = torch.compile(
            _fn_global, backend="eager", fullgraph=True, dynamic=False
        )
        wrapped = fd.wrap(compiled, _fn_global)
        x = torch.arange(4.0)
        monkeypatch.setattr(sys.modules[__name__], "_FACTOR", 2)
        fast_before = fd._STATS[0]
        for _ in range(3):
            assert torch.equal(wrapped(x), x * 2)
        assert fd._STATS[0] - fast_before == 2  # the direct dispatch ran
        monkeypatch.setattr(sys.modules[__name__], "_FACTOR", 3)
        assert torch.equal(wrapped(x), x * 3)
    finally:
        fd.configure(fast=False)
        torch._dynamo.reset()


def test_process_settings_come_from_the_tpu_runner_section(restore_trims):
    host_trims.configure(_config(1))
    assert host_trims.SWITCH_US == 0 and not host_trims.GC_FREEZE
    assert not host_trims.STEP_HOOK
    host_trims.configure(_config(4, runner={"switch_interval_us": 200}))
    assert host_trims.SWITCH_US == 200 and host_trims.STEP_HOOK
    assert not host_trims.ENABLED  # the settings do not depend on the rule
    host_trims.configure(_config(4, runner={"gc_freeze": True}))
    assert host_trims.GC_FREEZE and host_trims.STEP_HOOK


@pytest.mark.parametrize(
    "raw, match",
    [
        ({"switch_interval_us": 200.0}, "must be a int"),
        ({"switch_interval_us": True}, "must be a int"),
        ({"switch_interval_us": -1}, ">= 0"),
        ({"gc_freeze": 1}, "must be a bool"),
    ],
)
def test_process_settings_parse_strictly(raw, match):
    with pytest.raises(ValueError, match=match):
        runner_options.parse(raw)
    # The engine reads the section through get(), which must refuse it too.
    with pytest.raises(ValueError, match=match):
        runner_options.get(types.SimpleNamespace(additional_config={"tpu_runner": raw}))


def test_scheduler_step_configures_its_process_once(monkeypatch, restore_trims):
    calls = []
    monkeypatch.setattr(host_trims, "_configured", False)
    real = host_trims.configure
    monkeypatch.setattr(
        host_trims, "configure", lambda cfg: (calls.append(cfg), real(cfg))
    )
    steps = []
    monkeypatch.setattr(host_trims, "on_step", lambda: steps.append(1))
    cfg = _config(4, runner={"switch_interval_us": 200})
    host_trims.on_scheduler_step(cfg)
    host_trims.on_scheduler_step(cfg)
    assert calls == [cfg] and len(steps) == 2


def test_the_runner_applies_the_rule_when_it_is_built():
    # No CPU test can build a TPUModelRunner (its __init__ needs a TPU), so
    # check the parsed __init__: host_trims.configure(self.vllm_config) must
    # be an unconditional statement of its body (not in a branch, a nested
    # function or a comment), so every runner applies the rule.
    import ast
    import inspect
    import textwrap

    from vllm_torchtpu.runner import tpu_runner as tr

    init = ast.parse(textwrap.dedent(inspect.getsource(tr.TPUModelRunner.__init__)))
    body = init.body[0].body
    calls = [
        stmt.value
        for stmt in body
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
    ]
    assert any(
        ast.unparse(call.func) == "host_trims.configure"
        and [ast.unparse(a) for a in call.args] == ["self.vllm_config"]
        for call in calls
    )


# --- The MTP drafter's calls under the rule -----------------------------------


class _Program:
    """A draft program stand-in that records its calls into `events`."""

    def __init__(self, name, events):
        self.name, self.events = name, events

    def __call__(self, *args, **kwargs):
        self.events.append(("run", self.name))
        return torch.zeros(1)


def _drafter_calls(monkeypatch, rule_on, fused):
    """Run Eagle3Proposer's per-step draft forward (or its fused loop) on a
    stand-in proposer; returns the recorded events in order."""
    from vllm_torchtpu.spec_decode import eagle3

    events = []

    def recording(kind):
        def make(attn_metadata, vllm_config, *, num_tokens, num_tokens_across_dp):
            events.append((kind, vllm_config, num_tokens, num_tokens_across_dp))
            return contextlib.nullcontext()

        return make

    monkeypatch.setattr(eagle3, "set_forward_context", recording("stock"))
    monkeypatch.setattr(ffc, "fast_set_forward_context", recording("cached"))
    monkeypatch.setattr(ffc, "enabled", lambda: rule_on)
    monkeypatch.setattr(host_trims, "AOT_SKIP_GUARDS", rule_on)
    monkeypatch.setattr(
        host_trims,
        "maybe_skip_aot_guards",
        lambda module, vllm_config: events.append(
            ("skip_guards", module.name, vllm_config)
        ),
    )
    monkeypatch.setattr(
        eagle3, "set_vllm_model_wrapper_context", lambda **_: contextlib.nullcontext()
    )
    monkeypatch.setattr(eagle3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    draft_config = object()
    seq_lens = torch.zeros(2, dtype=torch.int32)
    proposer = types.SimpleNamespace(
        draft_vllm_config=draft_config,
        runner=types.SimpleNamespace(
            mesh=None,
            max_num_reqs=8,
            _dp_num_tokens_across_dp=lambda n: ("across_dp", n),
        ),
        speculative_config=types.SimpleNamespace(method="mtp"),
        _build_draft_attn_metadata=lambda **_: {
            "layer": types.SimpleNamespace(seq_lens=seq_lens)
        },
        _draft_moe_ctx=contextlib.nullcontext,
        _unwrap_model_out=lambda out: out,
        _draft_md_cache={},
        _loop_bucket=lambda num_reqs: 8,
    )
    input_ids = torch.zeros(3, dtype=torch.int32)
    positions = torch.arange(3, dtype=torch.int32)
    if fused:
        proposer._mtp_fused_loop = _Program("fused_loop", events)
        proposer._mtp_fused_loop_warm = False
        eagle3.Eagle3Proposer._run_mtp_fused_loop(
            proposer, None, input_ids, positions, None, None, None, None, None
        )
    else:
        step = _Program("loop_step", events)
        proposer._mtp_loop_model = step
        proposer._mtp_loop_model_warm = False
        proposer._draft_model_for_step = lambda _idx: step
        eagle3.Eagle3Proposer._forward_draft(
            proposer,
            None,
            input_ids,
            positions,
            None,
            step_idx=1,
            seq_lens_delta=1,
            num_rejected_np=None,
        )
    return events, draft_config


@pytest.mark.parametrize("fused", [False, True], ids=["draft_step", "fused_loop"])
def test_the_drafter_takes_the_cached_context_and_skips_guards_after_the_run(
    monkeypatch, fused
):
    events, draft_config = _drafter_calls(monkeypatch, rule_on=True, fused=fused)
    name = "fused_loop" if fused else "loop_step"
    # The first call traces and compiles, the repeat runs compiled; the guard
    # skip comes only after both, on the program that ran.
    assert events == [
        ("cached", draft_config, 3, ("across_dp", 3)),
        ("run", name),
        ("run", name),
        ("skip_guards", name, draft_config),
    ]


@pytest.mark.parametrize("fused", [False, True], ids=["draft_step", "fused_loop"])
def test_without_the_rule_the_drafter_keeps_vllms_context_and_guards(
    monkeypatch, fused
):
    events, draft_config = _drafter_calls(monkeypatch, rule_on=False, fused=fused)
    name = "fused_loop" if fused else "loop_step"
    assert events == [
        ("stock", draft_config, 3, ("across_dp", 3)),
        ("run", name),
        ("run", name),
    ]
