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
"""Pure-CPU unit tests for cross-rank-safe Exos prefetch cleanup."""

from __future__ import annotations

import ast
import os
import pathlib
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.worker.exos_prefetch_cleanup import (
    EXOS_PREFETCH_ENV_VAR,
    cleanup_exos_prefetch_after_load,
    is_safe_exos_prefetch_dir,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_default_off_does_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_TPU_UNLINK_EXOS_PREFETCH_AFTER_LOAD", raising=False)
    assert envs.VLLM_TPU_UNLINK_EXOS_PREFETCH_AFTER_LOAD is False

    pf = tmp_path / "exos-model-prefetch-prefill"
    pf.mkdir()
    shard = pf / "model-00001.safetensors"
    shard.write_bytes(b"weights")

    monkeypatch.setenv(EXOS_PREFETCH_ENV_VAR, str(pf))
    heap_calls: list[int] = []
    removed = cleanup_exos_prefetch_after_load(
        local_rank=0,
        use_dist_barrier=False,
        release_heap_fn=lambda: heap_calls.append(1),
        _allowed_prefix=str(tmp_path / "exos-model-prefetch"),
    )
    assert removed is False
    assert shard.is_file()
    assert heap_calls == []


def test_unsafe_paths_are_never_deleted(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_TPU_UNLINK_EXOS_PREFETCH_AFTER_LOAD", "1")
    victim = tmp_path / "important_dir"
    victim.mkdir()
    sentinel = victim / "keep.bin"
    sentinel.write_bytes(b"keep")

    symlink_escape = tmp_path / "exos-model-prefetch-escape"
    symlink_escape.symlink_to(victim)

    # Production default prefix strictly rejects anything outside /dev/shm/exos-model-prefetch*
    assert is_safe_exos_prefetch_dir("") is False
    assert is_safe_exos_prefetch_dir("exos-model-prefetch-prefill") is False
    assert is_safe_exos_prefetch_dir("/dev/shm") is False
    assert is_safe_exos_prefetch_dir("/dev/shm/compile-cache") is False
    assert is_safe_exos_prefetch_dir("/dev/shm/exos-model-prefetch/../compile-cache") is False
    assert is_safe_exos_prefetch_dir(str(victim)) is False
    assert is_safe_exos_prefetch_dir("/dev/shm/exos-model-prefetch-prefill") is True
    assert is_safe_exos_prefetch_dir("/dev/shm/exos-model-prefetch-decode") is True

    # Symlink escape rejected even under overridden test prefix
    prefix = str(tmp_path / "exos-model-prefetch")
    assert is_safe_exos_prefetch_dir(str(symlink_escape), _allowed_prefix=prefix) is False

    for bad_path in (
        str(victim),
        str(symlink_escape),
        f"{prefix}/../important_dir",
        "/tmp/not-exos-prefetch",
    ):
        monkeypatch.setenv(EXOS_PREFETCH_ENV_VAR, bad_path)
        assert (
            cleanup_exos_prefetch_after_load(
                local_rank=0,
                use_dist_barrier=False,
                _allowed_prefix=prefix,
            )
            is False
        )
    assert sentinel.is_file()


def test_multirank_pp8_barrier_prevents_premature_unlink(tmp_path, monkeypatch):
    """Rank 0 finishing early must NOT unlink while PP rank 7 is still reading."""
    monkeypatch.setenv("VLLM_TPU_UNLINK_EXOS_PREFETCH_AFTER_LOAD", "1")
    prefix = str(tmp_path / "exos-model-prefetch")
    pf = tmp_path / "exos-model-prefetch-prefill"
    pf.mkdir()
    shard = pf / "model-00144.safetensors"
    shard.write_bytes(b"draft-and-pp7-weights")
    monkeypatch.setenv(EXOS_PREFETCH_ENV_VAR, str(pf))

    n_ranks = 8
    barrier = threading.Barrier(n_ranks, timeout=5.0)
    errors: list[Exception] = []
    removed_by_rank: dict[int, bool] = {}
    dir_exists_after: dict[int, bool] = {}
    heap_released: list[int] = []
    lock = threading.Lock()

    def _run_rank(rank: int) -> None:
        try:
            if rank == 7:
                # Simulate PP7 taking longer (e.g. loading draft model) while rank 0 waits.
                time.sleep(0.12)
                assert shard.read_bytes() == b"draft-and-pp7-weights"
            res = cleanup_exos_prefetch_after_load(
                local_rank=rank,
                barrier_fn=barrier.wait,
                release_heap_fn=lambda: lock.acquire()
                and (heap_released.append(rank), lock.release()),
                _allowed_prefix=prefix,
            )
            with lock:
                removed_by_rank[rank] = res
                dir_exists_after[rank] = pf.exists()
        except Exception as exc:  # pragma: no cover - surfaced by assert below
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(n_ranks)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert errors == []
    assert removed_by_rank == {0: True, 1: False, 2: False, 3: False, 4: False, 5: False, 6: False, 7: False}
    # Every rank observes tmpfs freed strictly before proceeding to KV allocation.
    assert all(exists is False for exists in dir_exists_after.values())
    assert sorted(heap_released) == list(range(n_ranks))
    assert not pf.exists()


def test_executor_then_worker_idempotent_cleanup_and_heap_release(tmp_path, monkeypatch):
    """TpuMultiprocExecutor removes prefetch first; workers stay no-op on fs & still trim heap."""
    monkeypatch.setenv("VLLM_TPU_UNLINK_EXOS_PREFETCH_AFTER_LOAD", "1")
    prefix = str(tmp_path / "exos-model-prefetch")
    pf = tmp_path / "exos-model-prefetch-prefill"
    pf.mkdir()
    (pf / "shard.safetensors").write_bytes(b"data")
    monkeypatch.setenv(EXOS_PREFETCH_ENV_VAR, str(pf))

    heap_calls: list[str] = []
    # Phase 1: EngineCore (TpuMultiprocExecutor) after collective_rpc("load_model")
    assert (
        cleanup_exos_prefetch_after_load(
            local_rank=0,
            use_dist_barrier=False,
            release_heap_fn=lambda: heap_calls.append("engine_core"),
            _allowed_prefix=prefix,
        )
        is True
    )
    assert not pf.exists()

    # Phase 2: Worker rank 0 & rank 1 in determine_available_memory()
    barrier = threading.Barrier(2, timeout=5.0)
    results: list[bool] = []
    lock = threading.Lock()

    def _worker(r: int) -> None:
        res = cleanup_exos_prefetch_after_load(
            local_rank=r,
            barrier_fn=barrier.wait,
            release_heap_fn=lambda: lock.acquire()
            and (heap_calls.append(f"worker_{r}"), lock.release()),
            _allowed_prefix=prefix,
        )
        with lock:
            results.append(res)

    t0 = threading.Thread(target=_worker, args=(0,))
    t1 = threading.Thread(target=_worker, args=(1,))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)

    assert results == [False, False]
    assert sorted(heap_calls) == ["engine_core", "worker_0", "worker_1"]


def test_worker_and_executor_wire_cleanup_before_kv_allocation():
    """AST check: cleanup_exos_prefetch_after_load is the first call in determine_available_memory."""
    for rel_path, cls_name in (
        ("src/vllm_torchtpu/worker/tpu_worker.py", "TPUWorker"),
        ("src/vllm_torchtpu/executors/tpu_multiproc_executor.py", "TpuMultiprocExecutor"),
    ):
        tree = ast.parse((REPO_ROOT / rel_path).read_text())
        cls_node = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name
        )
        dam = next(
            n
            for n in cls_node.body
            if isinstance(n, ast.FunctionDef) and n.name == "determine_available_memory"
        )
        first_stmt = dam.body[0]
        assert isinstance(first_stmt, ast.Expr)
        assert isinstance(first_stmt.value, ast.Call)
        assert isinstance(first_stmt.value.func, ast.Name)
        assert first_stmt.value.func.id == "cleanup_exos_prefetch_after_load"


def test_moe_decode_padding_mask_requires_skip_padded_tokens(monkeypatch):
    """Verify moe_decode._padding_mask_declined() gates cleanly on TPU_MOE_SKIP_PADDED_TOKENS=1."""
    # Parse and evaluate _padding_mask_declined with minimal stubs so pure-CPU runs without vllm.
    moe_decode_path = (
        REPO_ROOT / "src/vllm_torchtpu/models/qwen4_exp/experimental/moe_decode.py"
    )
    tree = ast.parse(moe_decode_path.read_text())
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_padding_mask_declined"
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)

    fake_ps = ModuleType("vllm.distributed.parallel_state")
    fake_ps.get_dp_group = lambda: SimpleNamespace(world_size=1)
    fake_pcp = ModuleType("vllm_torchtpu.distributed.pcp")
    fake_pcp.get_pcp_group = lambda: SimpleNamespace(world_size=1)

    ns = {
        "envs": SimpleNamespace(FUSED_MOE_DECODE_KERNEL_FOLD="on"),
        "shared_envs": envs,
        "token_padding": SimpleNamespace(_padding_state=object()),
    }
    exec(compile(mod, str(moe_decode_path), "exec"), ns)
    declined_fn = ns["_padding_mask_declined"]

    with patch.dict(
        sys.modules,
        {
            "vllm": ModuleType("vllm"),
            "vllm.distributed": ModuleType("vllm.distributed"),
            "vllm.distributed.parallel_state": fake_ps,
            "vllm_torchtpu.distributed.pcp": fake_pcp,
        },
    ):
        monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "0")
        reason = declined_fn()
        assert reason is not None and "TPU_MOE_SKIP_PADDED_TOKENS=1" in reason

        monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1")
        assert declined_fn() is None


def test_exos_prefetch_logs_mem_available_before_and_after(
    monkeypatch, tmp_path, caplog
):
    """Verify local_rank 0 logs MemAvailable at INFO level both before and after unlink."""
    import logging
    from vllm_torchtpu.worker import exos_prefetch_cleanup as epc

    base_prefix = str(tmp_path / "exos-model-prefetch")
    prefetch_dir = f"{base_prefix}-prefill"
    os.makedirs(prefetch_dir, exist_ok=True)
    with open(os.path.join(prefetch_dir, "shard.safetensors"), "wb") as f:
        f.write(b"x" * 1024)

    monkeypatch.setenv("VLLM_TPU_UNLINK_EXOS_PREFETCH_AFTER_LOAD", "1")
    monkeypatch.setenv("EXOS_MODEL_PREFETCH_DIR", prefetch_dir)
    samples = iter([120000.0, 305600.0])
    monkeypatch.setattr(epc, "_read_mem_available_mb", lambda: next(samples))

    with caplog.at_level(logging.INFO, logger=epc.__name__):
        removed = epc.cleanup_exos_prefetch_after_load(
            local_rank=0,
            use_dist_barrier=False,
            release_heap_fn=lambda: None,
            _allowed_prefix=base_prefix,
        )

    assert removed is True
    msgs = "\n".join(r.getMessage() for r in caplog.records)
    assert "pre-unlink MemAvailable=120000.0 MiB" in msgs
    assert "post-unlink MemAvailable=305600.0 MiB" in msgs
    assert "delta=+185600.0 MiB" in msgs


def test_load_gc_trim_default_off_and_dual_pd_connector(monkeypatch):
    """Verify VLLM_TPU_LOAD_GC_TRIM default-OFF registration and dual pd_connector shim."""
    monkeypatch.delenv("VLLM_TPU_LOAD_GC_TRIM", raising=False)
    assert "VLLM_TPU_LOAD_GC_TRIM" in envs.environment_variables
    assert envs.environment_variables["VLLM_TPU_LOAD_GC_TRIM"]() is False

    worker_src = (REPO_ROOT / "src/vllm_torchtpu/worker/tpu_worker.py").read_text()
    assert "if envs.VLLM_TPU_LOAD_GC_TRIM:" in worker_src

    shim_path = (
        REPO_ROOT / "src/vllm_torchtpu/models/vllm/qwen4_exp/pd_connector.py"
    )
    outer_path = REPO_ROOT / "src/vllm_torchtpu/models/qwen4_exp/pd_connector.py"
    exp_path = (
        REPO_ROOT
        / "src/vllm_torchtpu/models/qwen4_exp/experimental/pd_connector.py"
    )
    assert shim_path.is_file() and outer_path.is_file() and exp_path.is_file()

    fake_vllm_models = ModuleType("vllm_torchtpu.models.vllm")
    fake_vllm_models.__path__ = [
        str(REPO_ROOT / "src/vllm_torchtpu/models/vllm")
    ]
    fake_exp = ModuleType("vllm_torchtpu.models.qwen4_exp.experimental.pd_connector")
    sentinel_cls = type("Qwen4ExpRaidenConnector", (), {})
    fake_exp.Qwen4ExpRaidenConnector = sentinel_cls
    fake_exp_pkg = ModuleType("vllm_torchtpu.models.qwen4_exp.experimental")
    fake_exp_pkg.pd_connector = fake_exp
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.models.vllm", fake_vllm_models)
    monkeypatch.setitem(
        sys.modules,
        "vllm_torchtpu.models.qwen4_exp.experimental",
        fake_exp_pkg,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_torchtpu.models.qwen4_exp.experimental.pd_connector",
        fake_exp,
    )
    from vllm_torchtpu.models.vllm.qwen4_exp.pd_connector import (
        Qwen4ExpRaidenConnector,
    )

    assert Qwen4ExpRaidenConnector is sentinel_cls
