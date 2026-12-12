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
"""Unit tests for TPU static bucket padding telemetry and token-keyed IPC."""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_torchtpu.telemetry import ipc
from vllm_torchtpu.telemetry.padding_metrics import (
    TpuPaddingCounterTracker,
    TpuPaddingService,
    finish_tpu_padding_warmup,
    install_tpu_padding_metrics,
    record_tpu_round_padding,
    register_tpu_padding_collector,
    reset_padding_service,
)


def _make_fake_runner(
    *,
    rank: int = 0,
    dp_rank: int = 0,
    dp_size: int = 1,
    dp_index: int | None = None,
) -> SimpleNamespace:
    pc = SimpleNamespace(
        rank=rank,
        data_parallel_rank=dp_rank,
        data_parallel_size=dp_size,
        data_parallel_index=dp_index,
    )
    return SimpleNamespace(
        parallel_config=pc,
        _agentic_padding_ready=False,
        _agentic_padding_service=None,
    )


def test_padding_counter_tracker_accumulates_prompt_and_reply() -> None:
    tracker = TpuPaddingCounterTracker()
    tracker.record_round(100, 128, is_prompt_round=True)
    tracker.record_round(12, 16, is_prompt_round=False)
    tracker.record_round(0, 16, is_prompt_round=True)
    tracker.record_round(16, 0, is_prompt_round=False)

    assert tracker.as_dict() == {
        "prompt_rounds": 1,
        "prompt_real_tokens": 100,
        "prompt_filler_tokens": 28,
        "reply_rounds": 1,
        "reply_real_tokens": 12,
        "reply_filler_tokens": 4,
    }


def test_warmup_gating_and_prompt_vs_reply_classification(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    svc = TpuPaddingService(
        replica_id="rep-classify",
        server_token="tok-classify",
        sync_interval_s=0.0,
        shm_dir=str(tmp_path),
    )
    runner = _make_fake_runner(rank=0)
    try:
        # Before warmup finishes, rounds are ignored.
        record_tpu_round_padding(
            runner,
            end_index=4,
            num_decode_reqs=2,
            num_windowed_reqs=2,
            real_tokens=100,
            padded_tokens=128,
            service=svc,
        )
        assert svc.padding_tracker.prompt_rounds == 0

        finish_tpu_padding_warmup(runner, service=svc)

        # Pure decode chunk: end_index <= num_decode_reqs -> reply.
        record_tpu_round_padding(
            runner,
            end_index=2,
            num_decode_reqs=2,
            num_windowed_reqs=2,
            real_tokens=2,
            padded_tokens=16,
            service=svc,
        )
        # Spec-decode verify chunk: end_index <= num_windowed_reqs -> reply.
        record_tpu_round_padding(
            runner,
            end_index=5,
            num_decode_reqs=2,
            num_windowed_reqs=5,
            real_tokens=12,
            padded_tokens=16,
            service=svc,
        )
        # Prefill / mixed chunk: end_index > num_windowed_reqs -> prompt.
        record_tpu_round_padding(
            runner,
            end_index=6,
            num_decode_reqs=2,
            num_windowed_reqs=5,
            real_tokens=300,
            padded_tokens=512,
            service=svc,
        )
        # Prefill chunk when num_windowed_reqs is None (falls back to num_decode_reqs).
        record_tpu_round_padding(
            runner,
            end_index=3,
            num_decode_reqs=1,
            num_windowed_reqs=None,
            real_tokens=400,
            padded_tokens=512,
            service=svc,
        )

        assert svc.padding_tracker.as_dict() == {
            "prompt_rounds": 2,
            "prompt_real_tokens": 700,
            "prompt_filler_tokens": 324,
            "reply_rounds": 2,
            "reply_real_tokens": 14,
            "reply_filler_tokens": 18,
        }
    finally:
        svc.close()


def test_token_keyed_ipc_works_under_pid1_and_isolates_sibling_servers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Server-token scoping needs no /proc ancestry, works for PID 1, and
    never leaks snapshots between sibling servers sharing the same hostname."""
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    ipc.reset_server_token_for_tests(None)
    try:
        # Child processes inherit the parent's token from VLLM_TPU_AGENTIC_SERVER_TOKEN.
        monkeypatch.setenv(ipc.SERVER_TOKEN_ENV, "inherited-parent-token")
        assert ipc.ensure_server_token() == "inherited-parent-token"
        monkeypatch.delenv(ipc.SERVER_TOKEN_ENV, raising=False)
        ipc.reset_server_token_for_tests(None)

        token_a = ipc.ensure_server_token()
        assert os.environ[ipc.SERVER_TOKEN_ENV] == token_a
        assert ipc.ensure_server_token() == token_a

        # Two distinct servers on the exact same hostname ("shared-host").
        svc_a_worker = TpuPaddingService(
            replica_id="shared-host",
            server_token=token_a,
            sync_interval_s=0.0,
            shm_dir=str(tmp_path),
        )
        svc_a_api = TpuPaddingService(
            replica_id="shared-host",
            server_token=token_a,
            sync_interval_s=0.0,
            shm_dir=str(tmp_path),
        )
        svc_b_worker = TpuPaddingService(
            replica_id="shared-host",
            server_token="other-server-token",
            sync_interval_s=0.0,
            shm_dir=str(tmp_path),
        )
        try:
            svc_a_worker.init_padding_sync_writer(dp_rank=0, dp_size=1)
            svc_a_worker.on_tpu_round_padded(
                50, 64, is_prompt_round=True, sync_ipc=True, dp_rank=0, dp_size=1
            )
            svc_a_worker.flush()

            svc_b_worker.init_padding_sync_writer(dp_rank=0, dp_size=1)
            svc_b_worker.on_tpu_round_padded(
                999, 1024, is_prompt_round=True, sync_ipc=True, dp_rank=0, dp_size=1
            )
            svc_b_worker.flush()

            # Simulate API server running as PID 1 (ppid 0): reading still
            # succeeds for token_a and ignores sibling server B.
            monkeypatch.setattr(os, "getpid", lambda: 1)
            monkeypatch.setattr(os, "getppid", lambda: 0)
            counts_a = svc_a_api.sync_padding_state()
            assert counts_a["prompt_rounds"] == 1
            assert counts_a["prompt_real_tokens"] == 50
            assert counts_a["prompt_filler_tokens"] == 14
        finally:
            svc_a_worker.close()
            svc_a_api.close()
            svc_b_worker.close()
    finally:
        ipc.reset_server_token_for_tests(None)


@pytest.mark.parametrize("export_dp_size_env", [True, False])
def test_dense_dp_preserves_all_replicas_when_parallel_config_collapsed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, export_dp_size_env: bool
) -> None:
    """Under dense DP, TPUWorker collapses data_parallel_size=1 and
    data_parallel_rank=0 while keeping data_parallel_index=0..N-1."""
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    if export_dp_size_env:
        monkeypatch.setenv("TORCH_TPU_DP_SIZE", "3")
    else:
        monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)

    token = "dense-dp-tok"
    workers: list[TpuPaddingService] = []
    api_reader = TpuPaddingService(
        replica_id="dense-host",
        server_token=token,
        sync_interval_s=0.0,
        shm_dir=str(tmp_path),
    )
    try:
        for dp_idx in range(3):
            w_svc = TpuPaddingService(
                replica_id="dense-host",
                server_token=token,
                sync_interval_s=0.0,
                shm_dir=str(tmp_path),
            )
            workers.append(w_svc)
            # Collapsed ParallelConfig as set by TPUWorker.init_device():
            runner = _make_fake_runner(rank=0, dp_rank=0, dp_size=1, dp_index=dp_idx)
            finish_tpu_padding_warmup(runner, service=w_svc)
            record_tpu_round_padding(
                runner,
                end_index=4,
                num_decode_reqs=0,
                num_windowed_reqs=0,
                real_tokens=100 * (dp_idx + 1),
                padded_tokens=128 * (dp_idx + 1),
                service=w_svc,
            )
            w_svc.flush()

        # Non-rank-0 TP worker must not publish IPC files or alter merged totals.
        files_before = set(os.listdir(tmp_path))
        tp_rank1 = _make_fake_runner(rank=1, dp_rank=0, dp_size=1, dp_index=0)
        tp_rank1_svc = TpuPaddingService(
            replica_id="dense-host",
            server_token=token,
            sync_interval_s=0.0,
            shm_dir=str(tmp_path),
        )
        workers.append(tp_rank1_svc)
        finish_tpu_padding_warmup(tp_rank1, service=tp_rank1_svc)
        record_tpu_round_padding(
            tp_rank1,
            end_index=4,
            num_decode_reqs=0,
            num_windowed_reqs=0,
            real_tokens=999,
            padded_tokens=1024,
            service=tp_rank1_svc,
        )
        tp_rank1_svc.flush()
        assert set(os.listdir(tmp_path)) == files_before

        merged = api_reader.sync_padding_state()
        assert merged == {
            "prompt_rounds": 3,
            "prompt_real_tokens": 600,
            "prompt_filler_tokens": 168,
            "reply_rounds": 0,
            "reply_real_tokens": 0,
            "reply_filler_tokens": 0,
        }
    finally:
        for w_svc in workers:
            w_svc.close()
        api_reader.close()


def test_sync_padding_state_distinct_pid_tiebreak_and_shrunk_dp_filter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise both per-rank `started_at` tie-break and `rank >= newest_dp_size`
    filtering using distinct live writer PIDs without pre-pruning."""
    token = "tiebreak-tok"
    rep = "tiebreak-host"
    prefix = ipc.scoped_prefix("padding", rep, token)

    # Mark all fake PIDs alive except dead PID 99999.
    alive_pids = {1001, 1002, 1003, 1004, 2001, 2002}
    monkeypatch.setattr(ipc, "is_pid_alive", lambda pid: pid in alive_pids)

    def _seed(
        dp_rank: int, pid: int, started_at: float, dp_size: int, rounds: int
    ) -> None:
        path = tmp_path / f"{prefix}_dp{dp_rank}_{pid}.json"
        path.write_text(
            json.dumps(
                {
                    "replica_id": rep,
                    "server_token": token,
                    "pid": pid,
                    "dp_rank": dp_rank,
                    "dp_size": dp_size,
                    "started_at": started_at,
                    "counts": {
                        "prompt_rounds": rounds,
                        "prompt_real_tokens": rounds * 10,
                        "prompt_filler_tokens": rounds * 2,
                        "reply_rounds": 0,
                        "reply_real_tokens": 0,
                        "reply_filler_tokens": 0,
                    },
                }
            ),
            encoding="utf-8",
        )

    # Older 4-way DP run (started_at=100.0) across distinct PIDs 1001..1004.
    _seed(0, 1001, 100.0, 4, 10)
    _seed(1, 1002, 100.0, 4, 10)
    _seed(2, 1003, 100.0, 4, 10)
    _seed(3, 1004, 100.0, 4, 10)
    # Dead process snapshot should be unlinked and ignored.
    _seed(0, 99999, 500.0, 4, 999)
    # Newer shrunk 2-way DP run (started_at=200.0) across PIDs 2001..2002.
    _seed(0, 2001, 200.0, 2, 3)
    _seed(1, 2002, 200.0, 2, 4)

    reader = TpuPaddingService(
        replica_id=rep, server_token=token, shm_dir=str(tmp_path)
    )
    try:
        totals = reader.sync_padding_state()
        # Ranks 0 & 1 pick started_at=200.0 (3 + 4 = 7); ranks 2 & 3 dropped.
        assert totals["prompt_rounds"] == 7
        assert totals["prompt_real_tokens"] == 70
        assert totals["prompt_filler_tokens"] == 14
        assert not (tmp_path / f"{prefix}_dp0_99999.json").exists()
    finally:
        reader.close()


def test_async_padding_flusher_does_not_starve_under_continuous_rounds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Continuous rapid rounds must still flush on schedule without starvation."""
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    writer = TpuPaddingService(
        replica_id="stream-host",
        server_token="stream-tok",
        sync_interval_s=0.05,
        shm_dir=str(tmp_path),
    )
    reader = TpuPaddingService(
        replica_id="stream-host",
        server_token="stream-tok",
        sync_interval_s=0.05,
        shm_dir=str(tmp_path),
    )
    try:
        writer.init_padding_sync_writer(dp_rank=0, dp_size=1)
        # Complete the initial unthrottled flush so _last_sync_ts > 0 with 0 rounds
        # on disk before the rate-limited streaming loop begins.
        assert writer.flush() is True
        assert reader.sync_padding_state()["reply_rounds"] == 0
        min_stream_end = time.monotonic() + 0.25
        max_stream_end = time.monotonic() + 2.0
        sent = 0
        saw_mid_stream_flush = False
        while time.monotonic() < max_stream_end:
            writer.on_tpu_round_padded(
                10, 16, is_prompt_round=False, sync_ipc=True, dp_rank=0, dp_size=1
            )
            sent += 1
            if (
                not saw_mid_stream_flush
                and sent % 5 == 0
                and reader.sync_padding_state()["reply_rounds"] > 0
            ):
                saw_mid_stream_flush = True
            if saw_mid_stream_flush and time.monotonic() >= min_stream_end:
                break
            time.sleep(0.005)
        assert saw_mid_stream_flush, "flusher did not write during continuous rounds"

        # Poll until the trailing rounds flush automatically (no manual flush()).
        poll_deadline = time.monotonic() + 5.0
        synced = reader.sync_padding_state()
        while synced["reply_rounds"] < sent and time.monotonic() < poll_deadline:
            time.sleep(0.02)
            synced = reader.sync_padding_state()
        assert synced["reply_rounds"] == sent
        assert synced["reply_real_tokens"] == sent * 10
        assert synced["reply_filler_tokens"] == sent * 6
    finally:
        writer.close()
        reader.close()


def test_prometheus_collector_uses_isolated_registry_without_global_leak(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import prometheus_client

    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    svc = TpuPaddingService(
        replica_id="prom-host",
        server_token="prom-tok",
        sync_interval_s=0.0,
        shm_dir=str(tmp_path),
    )

    class _LocalMultiProcessCollector:
        def collect(self):
            return iter(())

    reg = prometheus_client.CollectorRegistry()
    try:
        svc.on_tpu_round_padded(
            64, 128, is_prompt_round=True, sync_ipc=True, dp_rank=0, dp_size=1
        )
        svc.flush()
        register_tpu_padding_collector(
            service=svc,
            prometheus_registry=reg,
            multiprocess_cls=_LocalMultiProcessCollector,
        )
        # Second registration is idempotent.
        register_tpu_padding_collector(
            service=svc,
            prometheus_registry=reg,
            multiprocess_cls=_LocalMultiProcessCollector,
        )
        samples = {
            (s.name, tuple(sorted(s.labels.items()))): s.value
            for mf in reg.collect()
            for s in mf.samples
        }
        assert (
            samples[
                (
                    "vllm:tpu_padding_rounds_total",
                    (("phase", "prompt"), ("replica_id", "prom-host")),
                )
            ]
            == 1.0
        )
        assert (
            samples[
                (
                    "vllm:tpu_padding_tokens_total",
                    (
                        ("kind", "filler"),
                        ("phase", "prompt"),
                        ("replica_id", "prom-host"),
                    ),
                )
            ]
            == 64.0
        )
        mp_names = {mf.name for mf in _LocalMultiProcessCollector().collect()}
        assert (
            "vllm:tpu_padding_rounds" in mp_names
            or "vllm:tpu_padding_rounds_total" in mp_names
        )
        # Global REGISTRY must remain untouched.
        global_names = {mf.name for mf in prometheus_client.REGISTRY.collect()}
        assert "vllm:tpu_padding_rounds" not in global_names
        assert "vllm:tpu_padding_rounds_total" not in global_names
    finally:
        svc.close()


def test_install_tpu_padding_metrics_is_strict_noop_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "0")
    ipc.reset_server_token_for_tests(None)
    called = False

    def _fail_register(*_args: object, **_kwargs: object) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(
        "vllm_torchtpu.telemetry.padding_metrics.register_tpu_padding_collector",
        _fail_register,
    )
    install_tpu_padding_metrics()
    assert not called
    assert ipc.SERVER_TOKEN_ENV not in os.environ


def test_install_tpu_padding_metrics_enabled_exports_token_and_registers_collector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    ipc.reset_server_token_for_tests(None)
    calls: list[int] = []

    def _fake_register(*_args: object, **_kwargs: object) -> None:
        calls.append(1)

    monkeypatch.setattr(
        "vllm_torchtpu.telemetry.padding_metrics.register_tpu_padding_collector",
        _fake_register,
    )
    try:
        install_tpu_padding_metrics()
        assert len(calls) == 1
        token = os.environ.get(ipc.SERVER_TOKEN_ENV, "")
        assert len(token) == 32
    finally:
        ipc.reset_server_token_for_tests(None)


def test_atomic_write_json_cleans_temp_file_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "snapshot.json"

    def _fail_replace(_src: str, _dst: str) -> None:
        raise OSError("simulated /dev/shm full")

    monkeypatch.setattr(os, "replace", _fail_replace)
    with pytest.raises(OSError, match="simulated /dev/shm full"):
        ipc.atomic_write_json(str(target), {"ok": True})
    assert list(tmp_path.iterdir()) == []


def test_real_tpu_model_runner_capture_model_and_prepare_inputs_wiring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise the real TPUModelRunner.capture_model and _prepare_inputs hooks."""
    pytest.importorskip("torch")
    from vllm_torchtpu.runner import tpu_runner as tr_mod
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    monkeypatch.setenv("VLLM_TPU_AGENTIC_TELEMETRY", "1")
    svc = TpuPaddingService(
        replica_id="real-runner-host",
        server_token="real-runner-tok",
        sync_interval_s=0.0,
        shm_dir=str(tmp_path),
    )
    reset_padding_service(svc)
    try:
        # 1. Compiled capture_model path: recorder must stay None during warmup
        #    and attach only after warmup completes.
        runner = object.__new__(TPUModelRunner)
        runner.parallel_config = SimpleNamespace(
            rank=0,
            pipeline_parallel_size=1,
            data_parallel_rank=0,
            data_parallel_size=1,
            data_parallel_index=None,
        )
        runner.enforce_eager = False
        runner.lora_config = None
        runner.model_adapter = None
        runner.vllm_config = None
        runner.device = None
        runner.model = None
        runner.speculative_config = None
        runner._pp_is_last = True
        runner._mtp_prefill_only = False
        runner._pp_handoff = None
        runner._add_pipeline_chunk_buckets = lambda: None
        runner.maybe_setup_dummy_loras = lambda _cfg: contextlib.nullcontext()
        recorder_during_warmup: list[object] = []

        def _precompile_backbone() -> None:
            recorder_during_warmup.append(runner._agentic_padding_recorder)

        @contextlib.contextmanager
        def _precompile_timed(name: str):
            del name
            yield

        runner._precompile_backbone = _precompile_backbone
        runner._precompile_timed = _precompile_timed
        runner._precompile_sampling_subgraphs = lambda: None
        runner._precompile_pooler_subgraphs = lambda: None
        runner._precompile_mamba_rollback_helpers = lambda: None
        runner._precompile_spec_boundary_copies = lambda: None
        monkeypatch.setattr(
            tr_mod, "maybe_create_mm_encoder_manager", lambda *_a, **_kw: None
        )
        fake_hooks = SimpleNamespace(
            before_capture=lambda _r: None,
            precompile=lambda _r: None,
            after_warmup=lambda _r: None,
        )
        monkeypatch.setattr(tr_mod, "model_hooks", lambda _r: fake_hooks)

        TPUModelRunner.capture_model(runner)
        assert recorder_during_warmup == [None]
        assert runner._agentic_padding_recorder is record_tpu_round_padding
        assert getattr(runner, "_agentic_padding_ready", False) is True

        # 2. Eager capture_model path also enables padding telemetry after warmup.
        eager_runner = object.__new__(TPUModelRunner)
        eager_runner.parallel_config = runner.parallel_config
        eager_runner.enforce_eager = True
        eager_runner._pp_handoff = None
        eager_runner._add_pipeline_chunk_buckets = lambda: None
        TPUModelRunner.capture_model(eager_runner)
        assert eager_runner._agentic_padding_recorder is record_tpu_round_padding

        # 3. Real TPUModelRunner._prepare_inputs call with PCP=2 and distinct
        #    num_decode_reqs != num_windowed_reqs proves _prepare_inputs passes
        #    global_num_tokens (not chunk-local) and unswapped req counts.
        import importlib.util

        helper_path = (
            Path(__file__).resolve().parents[1]
            / "runner"
            / "runner_input_test_utils.py"
        )
        spec = importlib.util.spec_from_file_location(
            "_padding_runner_input_test_utils", helper_path
        )
        assert spec is not None and spec.loader is not None
        helper_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper_mod)

        pcp_mod = "vllm_torchtpu.layers.core.pcp_sequence_layout"
        monkeypatch.setattr(f"{pcp_mod}._get_native_pcp_rank", lambda: 0)
        monkeypatch.setattr(f"{pcp_mod}._get_native_pcp_world_size", lambda: 2)

        # Schedule 12 + 10 = 22 tokens (> block_size=16) with pcp_size=2 and
        # token_paddings=[32] so rank-0 local (16 real / 32 padded) differs from
        # global (22 real / 64 padded -> 42 filler) and neither span crosses its
        # prompt boundary.
        prep_runner = helper_mod._make_runner(
            num_computed_tokens=[0, 0],
            prompt_tokens=[12, 10],
            scheduled_tokens=[12, 10],
            token_paddings=[32],
            pcp_size=2,
            max_num_reqs=4,
        )
        prep_runner.parallel_config.rank = 0
        prep_runner.parallel_config.data_parallel_rank = 0
        prep_runner.parallel_config.data_parallel_size = 1
        prep_runner.parallel_config.data_parallel_index = None
        finish_tpu_padding_warmup(prep_runner, service=svc)
        prep_runner._agentic_padding_recorder = record_tpu_round_padding

        # end_index=2, num_decode_reqs=0, num_windowed_reqs=2 -> reply round
        # (swapping num_decode_reqs and num_windowed_reqs would misclassify as prompt).
        TPUModelRunner._prepare_inputs(
            prep_runner,
            helper_mod._scheduler_output([12, 10]),
            start_index=0,
            num_decode_reqs=0,
            num_windowed_reqs=2,
        )
        # end_index=2, num_decode_reqs=0, num_windowed_reqs=1 -> prompt round.
        TPUModelRunner._prepare_inputs(
            prep_runner,
            helper_mod._scheduler_output([12, 10]),
            start_index=0,
            num_decode_reqs=0,
            num_windowed_reqs=1,
        )
        counts = svc.padding_tracker.as_dict()
        assert counts["reply_rounds"] == 1
        assert counts["prompt_rounds"] == 1
        # Global tokens = 12 + 10 = 22 (rank-0 local = 16);
        # global padded = 32 * 2 = 64 (rank-0 local padded = 32) -> filler = 42.
        assert counts["reply_real_tokens"] == 22
        assert counts["prompt_real_tokens"] == 22
        assert counts["reply_filler_tokens"] == 42
        assert counts["prompt_filler_tokens"] == 42
    finally:
        reset_padding_service(None)


def test_atexit_lifo_cleanup_removes_snapshot_even_with_pending_dirty_round(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cleanup must register before close() so LIFO exit leaves no /dev/shm file."""
    import atexit as atexit_mod

    registered: list[object] = []
    monkeypatch.setattr(atexit_mod, "register", lambda fn: registered.append(fn))
    monkeypatch.setattr(ipc, "_atexit_registered", False)
    monkeypatch.setattr(ipc, "_owned_paths", set())

    # Long sync interval ensures a dirty round is still pending at exit time.
    svc = TpuPaddingService(
        replica_id="lifo-host",
        server_token="lifo-tok",
        sync_interval_s=60.0,
        shm_dir=str(tmp_path),
    )
    svc.init_padding_sync_writer(dp_rank=0, dp_size=1)
    # Wait for initial snapshot so the file exists, then queue a dirty round.
    deadline = time.monotonic() + 5.0
    while not list(tmp_path.glob("*.json")) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(list(tmp_path.glob("*.json"))) == 1

    svc.on_tpu_round_padded(10, 16, is_prompt_round=True, sync_ipc=True, dp_rank=0)
    assert len(registered) == 2
    assert registered[0] is ipc._cleanup_owned_paths
    assert registered[1] == svc.close

    # Simulate Python's LIFO atexit order: close() stops thread first, cleanup second.
    for handler in reversed(registered):
        handler()  # type: ignore[operator]
    assert list(tmp_path.glob("*.json")) == []
