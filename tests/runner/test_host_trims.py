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
on, the ``envs`` cache after warm-up, the connector stats cadence, the
process-wide ``tpu_runner`` settings and the drafter's cached forward
context. CPU only: compiled functions use the eager backend.
"""

from __future__ import annotations

import contextlib
import gc
import math
import sys
import threading
import time
import types

import pytest
import torch
from vllm.config import ParallelConfig
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from vllm_torchtpu.compilation import fast_dispatch as fd
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.runner import fast_forward_context as ffc
from vllm_torchtpu.runner import host_trims, runner_options, tpu_runner


def _config(max_num_seqs, kv_role=None, runner=None):
    """What the rule and the process settings read of an engine config."""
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
def restore_envs_cache(monkeypatch):
    """Put back vllm_torchtpu.envs' uncached __getattr__ after the test."""
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "__getattr__", envs.__getattr__)
    yield


@pytest.fixture
def restore_process_settings():
    """Put back the switch interval and the GC thresholds after the test."""
    interval, threshold = sys.getswitchinterval(), gc.get_threshold()
    yield
    sys.setswitchinterval(interval)
    gc.set_threshold(*threshold)


@pytest.fixture
def restore_trims():
    """Leave the rule off after the test, as for an engine of 256 sequences."""
    yield
    host_trims.configure(_config(256))


@pytest.mark.parametrize("rule_on", [False, True], ids=["off", "rule"])
def test_after_warm_up_caches_envs_under_the_rule(
    monkeypatch, restore_envs_cache, restore_process_settings, rule_on
):
    from vllm_torchtpu import envs

    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
    host_trims.after_warm_up(_config(1 if rule_on else 2))
    assert tc._use_raiden_stage3_transport() is True
    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "zmq")
    # Off the rule each read follows the environment; under it, the
    # connector's transport check keeps the value read at warm-up.
    assert tc._use_raiden_stage3_transport() is rule_on
    assert hasattr(envs.__getattr__, "cache_info") is rule_on
    if rule_on:
        cached = envs.__getattr__
        host_trims.after_warm_up(_config(1))
        assert envs.__getattr__ is cached  # wrapped once


def test_a_malformed_variable_does_not_stop_warm_up(
    monkeypatch, restore_envs_cache, restore_process_settings
):
    # enable_envs_cache() reads every variable. One the engine never reads may
    # be malformed: warm-up goes on, and the variable raises when read, as it
    # did before the cache.
    from vllm_torchtpu import envs

    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "not-a-transport")
    host_trims.after_warm_up(_config(1))
    assert hasattr(envs.__getattr__, "cache_info")
    with pytest.raises(ValueError, match="TPU_KV_RESHARD_TRANSPORT"):
        envs.TPU_KV_RESHARD_TRANSPORT  # noqa: B018


# --- KV connector stats cadence ----------------------------------------------


def _get_finished(monkeypatch, every, samples=((), ()), finish_at=None):
    """Eight steps of get_finished_kv_transfers on a stand-in runner and
    connector; finish_at maps a step index to what finishes in it ("sending",
    "recving" or "request"). Returns each step's stats and the poll count."""
    from vllm_torchtpu.runner import tpu_runner as tr

    calls = {"stats": 0}
    finish_at = finish_at or {}
    step = {"i": 0}

    def finished(kind):
        return {"req-1"} if finish_at.get(step["i"]) == kind else set()

    class Conn:
        def get_transfer_results(self, finished_req_ids):
            return types.SimpleNamespace(
                finished_sending=finished("sending"),
                finished_recving=finished("recving"),
                failed_recving=set(),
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
    outs = []
    for i in range(8):
        step["i"] = i
        so = types.SimpleNamespace(finished_req_ids=finished("request"))
        outs.append(tr.TPUModelRunner.get_finished_kv_transfers(runner, so)[6])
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


@pytest.mark.parametrize("what", ["sending", "recving", "request"])
def test_conn_stats_polled_on_a_step_that_finishes_something(monkeypatch, what):
    # A step that finishes a send, a receive or a request polls at once, so
    # an engine that goes idle after its last request has flushed its stats;
    # the every-4 cadence carries on.
    outs, n = _get_finished(monkeypatch, 4, finish_at={1: what})
    assert [o is not None for o in outs] == [
        False,
        True,
        False,
        True,
        False,
        False,
        False,
        True,
    ]
    assert n == 3


# --- process-wide tpu_runner settings ------------------------------------------


def test_process_settings_default_to_pythons(restore_process_settings):
    interval, threshold = sys.getswitchinterval(), gc.get_threshold()
    host_trims.apply_process_settings(_config(1))
    assert sys.getswitchinterval() == interval
    assert gc.get_threshold() == threshold


def test_process_settings_come_from_the_tpu_runner_section(
    restore_process_settings,
):
    gen1, gen2 = gc.get_threshold()[1:]
    host_trims.apply_process_settings(
        _config(4, runner={"switch_interval_us": 200, "gc_gen0_threshold": 12345})
    )
    assert abs(sys.getswitchinterval() - 200e-6) < 1e-9
    # Only generation 0's threshold changes.
    assert gc.get_threshold() == (12345, gen1, gen2)


def test_after_warm_up_applies_the_process_settings(
    restore_process_settings, restore_trims
):
    # The settings do not depend on the batch-1 rule.
    host_trims.configure(_config(4))
    host_trims.after_warm_up(_config(4, runner={"gc_gen0_threshold": 23456}))
    assert gc.get_threshold()[0] == 23456


@pytest.mark.parametrize("max_num_seqs", [1, 4], ids=["rule", "off"])
def test_building_the_runner_leaves_the_process_settings_alone(
    restore_envs_cache, restore_process_settings, restore_trims, max_num_seqs
):
    # configure() runs when the runner is built, before warm-up and the heap
    # freeze; the settings wait for after_warm_up(), with the rule or without.
    config = _config(
        max_num_seqs, runner={"switch_interval_us": 400, "gc_gen0_threshold": 45678}
    )
    interval, threshold = sys.getswitchinterval(), gc.get_threshold()
    host_trims.configure(config)
    assert sys.getswitchinterval() == interval
    assert gc.get_threshold() == threshold
    host_trims.after_warm_up(config)
    assert abs(sys.getswitchinterval() - 400e-6) < 1e-9
    assert gc.get_threshold() == (45678, threshold[1], threshold[2])


def test_the_largest_gc_threshold_is_the_one_python_takes(restore_process_settings):
    # The startup check's bound is gc.set_threshold's own: the largest value
    # it allows applies, and one more raises in gc and changes nothing.
    largest = runner_options.GC_THRESHOLD_MAX
    gen1, gen2 = gc.get_threshold()[1:]
    host_trims.apply_process_settings(_config(4, runner={"gc_gen0_threshold": largest}))
    assert gc.get_threshold() == (largest, gen1, gen2)
    with pytest.raises(OverflowError):
        gc.set_threshold(largest + 1, gen1, gen2)
    assert gc.get_threshold() == (largest, gen1, gen2)


def _gil_wait_s(hold_s=1.0):
    """Seconds this thread waits for the GIL while another thread runs Python
    code for hold_s, under the current switch interval. A pure-Python loop
    gives the GIL up only when a waiting thread's timed wait for it ends."""
    started = threading.Event()
    set_at = []

    def hold():
        end = time.perf_counter() + hold_s
        set_at.append(time.perf_counter())
        started.set()
        while time.perf_counter() < end:
            pass

    holder = threading.Thread(target=hold)
    holder.start()
    started.wait()
    waited = time.perf_counter() - set_at[0]
    holder.join()
    return waited


def test_the_largest_switch_interval_is_the_one_python_takes(
    restore_process_settings,
):
    # The startup check's bound is sys.setswitchinterval's own: the largest
    # value applies as a long interval (the holder keeps the GIL for its whole
    # run), and one more microsecond is stored as 2**63, which the GIL's timed
    # wait reads as a negative count, so the waiter takes the GIL at once.
    largest = runner_options.SWITCH_INTERVAL_US_MAX
    host_trims.apply_process_settings(
        _config(4, runner={"switch_interval_us": largest})
    )
    assert math.isclose(sys.getswitchinterval(), largest / 1e6, rel_tol=1e-12)
    assert _gil_wait_s() > 0.5
    sys.setswitchinterval((largest + 1) / 1e6)
    assert _gil_wait_s() < 0.5


# --- the batch-1 rule ------------------------------------------------------------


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
    assert host_trims.CONN_STATS_EVERY == host_trims.CONN_STATS_EVERY_ON == 16
    assert ffc.enabled()
    host_trims.configure(_config(2, "kv_consumer"))
    assert host_trims.CONN_STATS_EVERY == 1
    assert not ffc.enabled()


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
    assert ffc.enabled()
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


@pytest.mark.parametrize(
    "raw, match",
    [
        ({"switch_interval_us": 200.0}, "must be a int"),
        ({"switch_interval_us": True}, "must be a int"),
        ({"switch_interval_us": -1}, ">= 0"),
        ({"gc_gen0_threshold": True}, "must be a int"),
        ({"gc_gen0_threshold": 1.0}, "must be a int"),
        ({"gc_gen0_threshold": -1}, ">= 0"),
        ({"gc_gen0_threshold": 2**31}, "must be <= 2147483647"),
        ({"switch_interval_us": 2**63}, "must be <= 9223372036854774272"),
        ({"gc_freeze": True}, "unknown keys"),
    ],
)
def test_process_settings_parse_strictly(raw, match):
    with pytest.raises(ValueError, match=match):
        runner_options.parse(raw)
    # The engine reads the section through get(), which must refuse it too.
    with pytest.raises(ValueError, match=match):
        runner_options.get(types.SimpleNamespace(additional_config={"tpu_runner": raw}))


@pytest.mark.parametrize("max_num_seqs", [1, 4], ids=["rule", "off"])
def test_the_runner_applies_the_rule_when_it_is_built(
    monkeypatch, restore_trims, max_num_seqs
):
    """Building a TPUModelRunner applies the batch-1 rule for its config. The
    real __init__ runs up to the libtpu check, which ends the run; vLLM's
    GPUModelRunner.__init__ is a stand-in that sets the config attributes."""

    class _Stop(Exception):
        pass

    def vllm_init(self, vllm_config, device):
        self.vllm_config = vllm_config
        self.parallel_config = vllm_config.parallel_config

    def validate_libtpu_version():
        raise _Stop

    rule_on = max_num_seqs == 1
    # The opposite state first, so that only building the runner can set it.
    host_trims.configure(_config(4 if rule_on else 1))
    monkeypatch.delenv("USE_TPU_PCP_MANAGER", raising=False)
    monkeypatch.setattr(GPUModelRunner, "__init__", vllm_init)
    monkeypatch.setattr(tpu_runner.TPUModelRunner, "_settle_dp", lambda self: None)
    monkeypatch.setattr(tpu_runner, "_validate_libtpu_version", validate_libtpu_version)
    monkeypatch.setattr(tpu_runner, "_torch_tpu_wrapper", contextlib.nullcontext)
    config = _config(max_num_seqs)
    config.parallel_config = ParallelConfig()
    config.scheduler_config.async_scheduling = False
    config.speculative_config = None
    config.compilation_config = types.SimpleNamespace()
    runner = tpu_runner.TPUModelRunner.__new__(tpu_runner.TPUModelRunner)
    with pytest.raises(_Stop):
        tpu_runner.TPUModelRunner.__init__(
            runner,
            config,
            torch.device("cpu"),
            profiler_rank=0,
            profiler_world_size=1,
        )
    stats_every = host_trims.CONN_STATS_EVERY
    assert ffc.enabled() is rule_on
    assert stats_every == (host_trims.CONN_STATS_EVERY_ON if rule_on else 1)
    assert runner._conn_stats_step == 0


# --- The MTP drafter's calls under the rule -----------------------------------


class _AOTFn:
    """vLLM's AOT-compiled function of a draft program, as far as its guard
    switch goes; records a disable_guard_check() call into `events`."""

    def __init__(self, name, events):
        self.name, self.events = name, events
        self._guard_check_enabled = True

    def disable_guard_check(self):
        self._guard_check_enabled = False
        self.events.append(("disable_guard_check", self.name))


class _Program:
    """A draft program stand-in that records its calls into `events`; its
    AOT-compiled function exists from the first call, as vLLM's does."""

    def __init__(self, name, events):
        self.name, self.events = name, events
        self.aot_compiled_fn = _AOTFn(name, events)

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
    # The rule as the runner applies it, with the context switch then pinned
    # to the rule (configure() would turn the real cached context on).
    host_trims.configure(_config(1 if rule_on else 2))
    assert ffc.enabled() is rule_on
    monkeypatch.setattr(ffc, "enabled", lambda: rule_on)
    monkeypatch.setattr(
        eagle3, "set_vllm_model_wrapper_context", lambda **_: contextlib.nullcontext()
    )
    monkeypatch.setattr(eagle3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    draft_config = types.SimpleNamespace()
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
def test_the_drafter_takes_the_cached_context_and_leaves_guards_alone(
    monkeypatch, restore_trims, fused
):
    events, draft_config = _drafter_calls(monkeypatch, rule_on=True, fused=fused)
    name = "fused_loop" if fused else "loop_step"
    # The first call traces and compiles, the repeat runs compiled. Under the
    # rule the drafter takes the cached context and never turns off the
    # program's AOT guard check itself.
    assert events == [
        ("cached", draft_config, 3, ("across_dp", 3)),
        ("run", name),
        ("run", name),
    ]


@pytest.mark.parametrize("fused", [False, True], ids=["draft_step", "fused_loop"])
def test_without_the_rule_the_drafter_keeps_vllms_context_and_guards(
    monkeypatch, restore_trims, fused
):
    events, draft_config = _drafter_calls(monkeypatch, rule_on=False, fused=fused)
    name = "fused_loop" if fused else "loop_step"
    assert events == [
        ("stock", draft_config, 3, ("across_dp", 3)),
        ("run", name),
        ("run", name),
    ]
