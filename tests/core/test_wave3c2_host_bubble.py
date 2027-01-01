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
"""Unit tests for Wave 3C-2 host-bubble and engine-core optimizations."""

from __future__ import annotations

import contextlib
import gc
import sys
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vllm_torchtpu
from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import compact_prompt_tokens as cpt
from vllm_torchtpu.core import (
    engine_gc,
    engine_switch_interval,
    intake_gate,
    prompt_hash_reuse,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
)
from vllm_torchtpu.runner.utils import (
    HASH_IGNORED_ADDITIONAL_CONFIG_KEYS,
    WORKER_GC_KEY,
)
from vllm_torchtpu.spec_decode import dflash
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer


@pytest.fixture(autouse=True)
def _clean_envs():
    before = set(vars(envs))
    yield
    envs.unfreeze_envs()
    for k in list(vars(envs)):
        if k not in before and k in envs.environment_variables:
            delattr(envs, k)


def test_engine_switch_interval(monkeypatch):
    orig = sys.getswitchinterval()
    try:
        called: list[float] = []
        monkeypatch.setenv("VLLM_TPU_ENGINE_SWITCH_INTERVAL_US", "0")
        with monkeypatch.context() as mp:
            mp.setattr(sys, "setswitchinterval", called.append)
            assert engine_switch_interval.set_engine_switch_interval() is None
        assert called == []
        assert sys.getswitchinterval() == orig

        monkeypatch.setenv("VLLM_TPU_ENGINE_SWITCH_INTERVAL_US", "500")
        assert engine_switch_interval.set_engine_switch_interval() is None
        assert sys.getswitchinterval() == pytest.approx(500e-6)
    finally:
        sys.setswitchinterval(orig)


def test_intake_gate_blocks_input_thread_while_loop_runs_and_watch_closes_on_error(
    monkeypatch,
):
    gate = intake_gate.IntakeGate(hand_over_s=0.0005)
    # Mark current thread as busy loop and close gate.
    gate.loop_waits()
    gate.loop_runs()
    # Loop thread itself never blocks on checkpoint.
    gate.checkpoint()

    unblocked = threading.Event()
    entered = threading.Event()

    def worker():
        entered.set()
        gate.checkpoint()
        unblocked.set()

    t = threading.Thread(target=worker)
    t.start()
    assert entered.wait(1.0)
    time.sleep(0.003)
    assert not unblocked.is_set()
    gate.loop_waits()
    assert unblocked.wait(1.0)
    t.join(timeout=1.0)

    # _GatedFuture opens on result() entry and closes even when inner raises.
    monkeypatch.setattr(intake_gate, "_gate", gate)
    fut: Future[int] = Future()
    fut.set_exception(RuntimeError("boom"))
    wrapped = intake_gate.watch(fut)
    assert isinstance(wrapped, intake_gate._GatedFuture)
    with pytest.raises(RuntimeError, match="boom"):
        wrapped.result()
    assert not gate._open.is_set()

    # Non-future or gate off returns object unchanged.
    assert intake_gate.watch("raw") == "raw"
    monkeypatch.setattr(intake_gate, "_gate", None)
    fut2: Future[int] = Future()
    assert intake_gate.watch(fut2) is fut2
    monkeypatch.setenv("VLLM_TPU_ENGINE_INTAKE_GATE", "0")
    assert intake_gate.install_engine_core() is None

    # Outlier wait clamping and bounded idle wake in before_decode().
    idle_gate = intake_gate.IntakeGate(hand_over_s=0.0005)
    idle_gate._opened_at = time.monotonic() - 10.0
    idle_gate.loop_runs()
    assert idle_gate._wait_s < 0.25
    idle_gate._wait_s = 1.0  # Simulate large wait estimate on idle closed gate.
    idle_gate._closed_at = time.monotonic()
    elapsed: list[float] = []

    def idle_decode():
        t0 = time.monotonic()
        idle_gate.before_decode(1 << 20)
        elapsed.append(time.monotonic() - t0)

    t2 = threading.Thread(target=idle_decode)
    t2.start()
    t2.join(timeout=1.0)
    assert not t2.is_alive()
    assert elapsed and elapsed[0] < 0.15


def test_compact_prompt_between_slices_and_to_list(monkeypatch):
    calls = [0]
    monkeypatch.setattr(
        cpt, "between_slices", lambda: calls.__setitem__(0, calls[0] + 1)
    )
    ids = list(range(2 * cpt._SLICE_TOKENS + 7))
    arr = cpt.to_compact(ids, 4096)
    assert arr is not None
    assert calls[0] == 2  # 3 slices -> 2 yields between them
    calls[0] = 0
    out = cpt.to_list(arr)
    assert out == ids
    assert calls[0] == 2
    assert cpt.wire_prompt_ids(SimpleNamespace(tpu_prompt_ids_np=arr)) is None


def test_prompt_hash_reuse_prefix_seeded_and_reusable():
    a = np.arange(10000, dtype=np.int32)
    b = a.copy()
    b[6000] = -1
    assert prompt_hash_reuse.shared_prefix_length(a, b) == 6000
    assert prompt_hash_reuse.shared_prefix_length(a, a) == 10000

    recent = prompt_hash_reuse.RecentPromptHashes(max_prompts=2)
    block_size = 64
    h_a = [f"h{i}" for i in range(len(a) // block_size)]
    p_a = prompt_hash_reuse._Prompt(a, h_a, salt="s1")
    recent.add(p_a, None)

    # Matching salt reuses floor(6000 / 64) = 93 blocks.
    best, blocks = recent.longest_prefix(b, "s1", block_size)
    assert best is p_a and blocks == 6000 // block_size
    # Different salt does not match.
    assert recent.longest_prefix(b, "s2", block_size) == (None, 0)

    # seeded_block_hasher seeds prefix once and restores request.block_hashes.
    req = SimpleNamespace(block_hashes=["pre"])
    seen_inside: list[list[str]] = []

    def fake_hasher(r):
        seen_inside.append(list(r.block_hashes))
        return ["tail0", "tail1"]

    seeded = prompt_hash_reuse.seeded_block_hasher(fake_hasher, ["p0", "p1"])
    assert seeded(req) == ["p0", "p1", "tail0", "tail1"]
    assert seen_inside == [["pre", "p0", "p1"]]
    assert req.block_hashes == ["pre"]
    # Second call delegates directly to underlying hasher.
    assert seeded(req) == ["tail0", "tail1"]

    # _reusable rejects multimodal, LoRA, and prompt embeddings.
    ok_req = SimpleNamespace(mm_features=[], lora_request=None, prompt_embeds=None)
    assert prompt_hash_reuse._reusable(ok_req)
    assert not prompt_hash_reuse._reusable(
        SimpleNamespace(mm_features=["img"], lora_request=None, prompt_embeds=None)
    )
    assert not prompt_hash_reuse._reusable(
        SimpleNamespace(mm_features=[], lora_request=object(), prompt_embeds=None)
    )
    assert not prompt_hash_reuse._reusable(
        SimpleNamespace(mm_features=[], lora_request=None, prompt_embeds=object())
    )


def test_worker_gc_thresholds_collect_gen_and_hash_ignored(monkeypatch):
    assert WORKER_GC_KEY == engine_gc.WORKER_GC_KEY
    assert WORKER_GC_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

    # worker_gc rejects untrack_tokens and apply_to_workers; bad collect_gen rejected.
    with pytest.raises(ValueError, match="Unknown worker_gc"):
        engine_gc.parse_config({"worker_gc": {"untrack_tokens": True}}, WORKER_GC_KEY)
    with pytest.raises(ValueError, match="Unknown worker_gc"):
        engine_gc.parse_config(
            {"worker_gc": {"apply_to_workers": False}}, WORKER_GC_KEY
        )
    with pytest.raises(ValueError, match="Unknown worker_gc"):
        engine_gc.patch_engine_core_for_engine_gc(
            SimpleNamespace(additional_config={"worker_gc": {"bogus": 1}})
        )
    for bad in (-2, 3, True):
        with pytest.raises(ValueError, match="freeze_collect_gen"):
            engine_gc.parse_config({"engine_gc": {"freeze_collect_gen": bad}})

    # UniProcExecutor case: even if _INSTALLED was set by worker_gc first,
    # install() still arms untrack_tokens for engine_gc.
    untrack_calls = [0]
    with monkeypatch.context() as mp:
        mp.setattr(engine_gc, "_INSTALLED", True)
        mp.setattr(
            engine_gc,
            "_install_untrack_tokens",
            lambda: untrack_calls.__setitem__(0, untrack_calls[0] + 1),
        )
        untrack_cfg = SimpleNamespace(
            additional_config={"engine_gc": {"untrack_tokens": True}}
        )
        assert engine_gc.install(untrack_cfg) is None
    assert untrack_calls == [1]

    # effective_thresholds auto-raises gen0/gen1 when freezes or gen2_threshold > 0.
    cfg = engine_gc.EngineGCConfig(freeze_every_s=60.0, gen2_threshold=200)
    assert engine_gc.effective_thresholds(cfg, (700, 10, 10)) == (
        engine_gc.DEFAULT_GEN0_THRESHOLD,
        engine_gc.DEFAULT_GEN1_THRESHOLD,
        200,
    )
    cfg_noop = engine_gc.EngineGCConfig(log_s=30.0)
    assert engine_gc.effective_thresholds(cfg_noop, (700, 10, 10)) == (700, 10, 10)

    # freeze_now(collect_gen=-1) skips gc.collect completely.
    collect_calls: list[int] = []
    freeze_calls = [0]
    monkeypatch.setattr(gc, "collect", lambda g=2: collect_calls.append(g) or 0)
    monkeypatch.setattr(
        gc, "freeze", lambda: freeze_calls.__setitem__(0, freeze_calls[0] + 1)
    )
    engine_gc.freeze_now(collect_gen=-1)
    assert collect_calls == [] and freeze_calls[0] == 1
    engine_gc.freeze_now(collect_gen=0)
    assert collect_calls == [0] and freeze_calls[0] == 2

    # install_worker falls back to engine_gc thresholds when apply_to_workers=True
    # and skips when apply_to_workers=False.
    old = gc.get_threshold()
    try:
        gc.set_threshold(700, 10, 10)
        cfg_off = SimpleNamespace(
            additional_config={
                "engine_gc": {"gen2_threshold": 300, "apply_to_workers": False}
            }
        )
        assert engine_gc.install_worker(cfg_off, rank=0) is None
        assert gc.get_threshold() == (700, 10, 10)

        cfg_on = SimpleNamespace(
            additional_config={"engine_gc": {"gen2_threshold": 300}}
        )
        assert engine_gc.install_worker(cfg_on, rank=0) is not None
        assert gc.get_threshold() == (
            engine_gc.DEFAULT_GEN0_THRESHOLD,
            engine_gc.DEFAULT_GEN1_THRESHOLD,
            300,
        )
    finally:
        gc.set_threshold(*old)


def test_envs_freeze_and_compile_env_ignored(monkeypatch):
    monkeypatch.setenv("TPU_HOST_DEFER_PREV_RESULTS", "1")
    envs.unfreeze_envs()
    assert envs.TPU_HOST_DEFER_PREV_RESULTS is True
    envs.freeze_envs()
    assert envs.TPU_HOST_DEFER_PREV_RESULTS is True
    assert "TPU_HOST_DEFER_PREV_RESULTS" in vars(envs)
    monkeypatch.setenv("TPU_HOST_DEFER_PREV_RESULTS", "0")
    assert envs.TPU_HOST_DEFER_PREV_RESULTS is True
    envs.unfreeze_envs()
    assert envs.TPU_HOST_DEFER_PREV_RESULTS is False

    for k in (
        "VLLM_TPU_ENGINE_SWITCH_INTERVAL_US",
        "VLLM_TPU_ENGINE_INTAKE_GATE",
        "TPU_COMPACT_PROMPT_WIRE",
        "TPU_REUSE_PROMPT_BLOCK_HASHES",
        "TPU_ASYNC_DRAFT_BEFORE_CONNECTOR_DRAIN",
        "TPU_HOST_DEFER_PREV_RESULTS",
        "TPU_HOST_ASYNC_PARSE_ONCE",
        "TPU_HOST_ENVS_FREEZE",
        "TPU_HOST_DFLASH_CACHES",
        "TPU_HOST_PIECEWISE_SHAPE_CACHE",
    ):
        assert k in tpu_compiler._TPU_COMPILE_ENV_IGNORED


def test_async_parse_once_matches_legacy_and_isolates_caller_mutation(monkeypatch):
    raw = torch.tensor(
        [[10, 11, INVALID_TOKEN_ID, INVALID_TOKEN_ID], [20, 21, 22, 23]],
        dtype=torch.int32,
    )
    cs = AsyncTPUCopyState(
        chunks_cpu=[raw],
        chunk_real_lens=[2],
        copy_ready_event=SimpleNamespace(synchronize=lambda: None),
        completed=True,
    )
    rows1, lens1 = cs.parse_valid_token_ids()
    assert rows1 == [[10, 11], [20, 21, 22, 23]]
    assert lens1 == [2, 4]
    rows1[0].clear()
    rows2, lens2 = cs.parse_valid_token_ids(limit=1)
    assert rows2 == [[10, 11]] and lens2 == [2]

    monkeypatch.setenv("TPU_HOST_ASYNC_PARSE_ONCE", "1")
    mro = SimpleNamespace(sampled_token_ids=[], logprobs=[])
    out = AsyncTPUModelRunnerOutput(mro, cs, discard_sampled_tokens_req_indices=[1])
    assert out.get_output().sampled_token_ids == [[10, 11], []]


def test_dflash_caches_and_piecewise_shape_cache(monkeypatch):
    # DFlash paddings cache and bisect_left parity.
    proposer = object.__new__(DFlashProposer)
    proposer.speculative_config = SimpleNamespace(num_speculative_tokens=7)
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[8, 16, 32, 64],
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=None,
    )
    monkeypatch.setenv("TPU_HOST_DFLASH_CACHES", "0")
    ref_paddings = proposer._draft_token_paddings()
    ref_lens = [proposer._get_padded_len(n) for n in (1, 8, 9, 32, 65, 128)]
    monkeypatch.setenv("TPU_HOST_DFLASH_CACHES", "1")
    got_paddings = proposer._draft_token_paddings()
    assert got_paddings == ref_paddings
    assert proposer._draft_token_paddings() is got_paddings
    assert [proposer._get_padded_len(n) for n in (1, 8, 9, 32, 65, 128)] == ref_lens
    with pytest.raises(RuntimeError, match="exceeds the largest draft bucket"):
        proposer._get_padded_len(1024)
    # _kv_transfer_imports caches when flag on and bypasses cache when flag off.
    sentinel = ("s1", "s2", "s3", "s4")
    monkeypatch.setattr(dflash, "_KV_TRANSFER_IMPORTS", sentinel)
    monkeypatch.setenv("TPU_HOST_DFLASH_CACHES", "1")
    assert dflash._kv_transfer_imports() is sentinel
    monkeypatch.setenv("TPU_HOST_DFLASH_CACHES", "0")
    fresh = dflash._kv_transfer_imports()
    assert fresh is not sentinel and len(fresh) == 4
    monkeypatch.setattr(dflash, "_KV_TRANSFER_IMPORTS", None)

    # _zero_draft_lengths caches helper when flag on and bypasses when flag off.
    proposer._zero_draft_lengths_cache = {}
    proposer.runner.max_num_reqs = 16
    proposer.runner.device = torch.device("cpu")
    monkeypatch.setattr(dflash, "_GET_PADDED_NUM_REQS", lambda _n, _m: 12)
    monkeypatch.setenv("TPU_HOST_DFLASH_CACHES", "1")
    assert proposer._zero_draft_lengths(1).shape == (12,)
    monkeypatch.setenv("TPU_HOST_DFLASH_CACHES", "0")
    assert proposer._zero_draft_lengths(1).shape != (12,)
    monkeypatch.setattr(dflash, "_GET_PADDED_NUM_REQS", None)

    # Piecewise shape cache: caches compiled non-deferred entries, skips deferred.
    cached_call = vllm_torchtpu._piecewise_cached_call(torch)
    lookups = [0]
    e8 = SimpleNamespace(compiled=True, runnable=lambda x: x + 8, compile_range=(8, 8))
    e16 = SimpleNamespace(
        compiled=True,
        runnable=lambda x: x + 16,
        compile_range=(16, 16),
        _tpu_deferred="compile",
    )

    class FakeBackend:
        sym_shape_indices = []
        compile_sizes = [8, 16]
        compile_ranges = [(8, 8), (16, 16)]
        range_entries = {(8, 8): e8, (16, 16): e16}

        def _find_range_for_shape(self, s):
            lookups[0] += 1
            return e8 if s == 8 else e16

    fb = FakeBackend()
    t8 = torch.zeros((8, 2))
    assert torch.equal(cached_call(fb, t8), t8 + 8)
    assert lookups[0] == 1
    assert torch.equal(cached_call(fb, t8), t8 + 8)
    assert lookups[0] == 1  # cache hit
    t16 = torch.zeros((16, 2))
    assert torch.equal(cached_call(fb, t16), t16 + 16)
    assert lookups[0] == 2
    assert torch.equal(cached_call(fb, t16), t16 + 16)
    assert lookups[0] == 3  # deferred never cached
    vllm_torchtpu._clear_piecewise_dispatch_cache(fb)
    assert "_tpu_shape_cache" not in fb.__dict__


@pytest.mark.parametrize(
    "early_draft,defer_prev,dflash_drafter,expected_order",
    [
        (
            False,
            False,
            True,
            ["drain", "modify_prev", "draft", "kv_poll", "placeholder"],
        ),
        (
            True,
            False,
            True,
            ["draft", "drain", "modify_prev", "kv_poll", "placeholder"],
        ),
        (
            True,
            True,
            True,
            ["draft", "drain", "kv_poll", "modify_prev", "placeholder"],
        ),
        (
            True,
            True,
            False,
            ["drain", "draft", "kv_poll", "modify_prev", "placeholder"],
        ),
    ],
)
def test_sample_tokens_early_draft_and_defer_prev_ordering(
    monkeypatch, early_draft, defer_prev, dflash_drafter, expected_order
):
    """Verify exact execution order of draft_propose, connector drain,
    _modify_prev_results, KV transfer poll, and _update_placeholder."""
    events: list[str] = []
    monkeypatch.setenv(
        "TPU_ASYNC_DRAFT_BEFORE_CONNECTOR_DRAIN", "1" if early_draft else "0"
    )
    monkeypatch.setenv("TPU_HOST_DEFER_PREV_RESULTS", "1" if defer_prev else "0")

    class _FakeStageTiming:
        def stage(self, _name):
            return contextlib.nullcontext()

        def host_stage(self, _name):
            return contextlib.nullcontext()

    fake_drafter = (
        object.__new__(DFlashProposer)
        if dflash_drafter
        else object.__new__(Eagle3Proposer)
    )
    fake_drafter.draft_chunks = None

    runner = object.__new__(TPUModelRunner)
    runner.scheduler_config = SimpleNamespace(async_scheduling=True)
    runner.speculative_config = SimpleNamespace(
        num_speculative_tokens=7,
        method="dflash" if dflash_drafter else "eagle3",
        use_eagle=lambda: not dflash_drafter,
    )
    runner.max_num_reqs = 4
    runner.is_pooling_model = False
    runner._pp_is_last = True
    runner.drafter = fake_drafter
    runner._is_dspark_pd_producer = False
    runner.vllm_config = SimpleNamespace(kv_transfer_config=None)
    runner._mtp_prefill_only = False
    runner._token_copy_handoff = None
    runner._dp_step_other_decode = False
    runner._stage_timing = _FakeStageTiming()
    runner._min_tokens_batch_state = lambda: None
    runner._get_sampling_generator = lambda: None
    runner._update_mamba_slot_read_offsets = lambda *a, **kw: None
    runner._greedy_sample = lambda logits: torch.zeros(
        (logits.shape[0],), dtype=torch.int32
    )
    runner.input_batch = SimpleNamespace(
        max_num_logprobs=None,
        num_reqs=1,
        req_ids=["r0"],
        all_greedy=True,
        req_id_to_index={"r0": 0},
        generators={},
    )
    runner.requests = {"r0": SimpleNamespace(num_computed_tokens=1, num_tokens=2)}
    runner._update_num_xla_graphs = lambda *a, **kw: None
    runner.maybe_overlap_kv_connector_drain = lambda _so: events.append("drain")
    runner._modify_prev_results = lambda: events.append("modify_prev")
    runner.maybe_wait_for_kv_save = lambda _nc: None
    runner.get_finished_kv_transfers = lambda _so: (
        events.append("kv_poll") or (None, None, set(), None, set(), None, None)
    )
    runner._sync_replicated_drafts_across_tp = lambda d: d
    runner._assemble_async_prefill_bootstrap = lambda d, t, lens: (
        [torch.zeros((8,), dtype=torch.int32)],
        {0: 0},
        torch.zeros((1,), dtype=torch.int32),
        {0: 7},
    )
    runner._update_placeholder = lambda *a, **kw: events.append("placeholder") or {}
    runner.spec_decode_manager = SimpleNamespace(
        propose_draft_token_ids=lambda **kw: (
            events.append("draft") or torch.zeros((1, 7), dtype=torch.int32)
        )
    )
    monkeypatch.setattr(
        AsyncTPUCopyState,
        "from_device_chunks",
        classmethod(lambda cls, *a, **kw: SimpleNamespace()),
    )
    runner.execute_model_state = SimpleNamespace(
        scheduler_output=SimpleNamespace(
            has_structured_output_requests=False,
            finished_req_ids=set(),
            kv_connector_metadata=None,
            num_scheduled_tokens={"r0": 1},
        ),
        top_tokens=None,
        logits_list=[torch.zeros((1, 8))],
        num_reqs_list=[1],
        spec_decode_metadata_list=[None],
        mamba_state_indices_list=None,
        draft_chunks=[],
        kv_save_nan_check=None,
        pooler_output_list=[],
    )
    runner._sample_tokens(None)
    assert events == expected_order
