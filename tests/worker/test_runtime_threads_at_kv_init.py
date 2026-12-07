# SPDX-License-Identifier: Apache-2.0
"""Spec configs: KV-init precompiles (Raiden staging pack/unpack, mamba state
copies) run under the serving thread count, so serving does not recompile
them on first use."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.worker import tpu_worker


@pytest.fixture
def restore_threads():
    n = torch.get_num_threads()
    torch._dynamo.reset()
    yield
    torch.set_num_threads(n)
    torch._dynamo.reset()


def _counting_compile():
    compiles = []

    def backend(gm, example_inputs):
        compiles.append(1)
        return gm.forward

    @torch.compile(backend=backend, fullgraph=True, dynamic=False)
    def f(x):
        return x * 2 + 1

    return f, compiles


def test_thread_count_change_recompiles(restore_threads):
    """The served failure mode: compile, then change the thread count."""
    f, compiles = _counting_compile()
    torch.set_num_threads(2)
    f(torch.ones(8))
    torch.set_num_threads(1)
    f(torch.ones(8))
    assert len(compiles) == 2


def test_thread_count_set_first_no_recompile(restore_threads):
    f, compiles = _counting_compile()
    torch.set_num_threads(1)
    f(torch.ones(8))
    f(torch.ones(8))
    assert len(compiles) == 1


def _worker(spec):
    calls = []
    w = tpu_worker.TPUWorker.__new__(tpu_worker.TPUWorker)
    w.speculative_config = object() if spec else None
    w.vllm_config = object()
    w.cache_config = SimpleNamespace(num_gpu_blocks=None)
    w.model_runner = SimpleNamespace(
        initialize_kv_cache=lambda cfg: calls.append(("kv_init", cfg))
    )
    return w, calls


@pytest.mark.parametrize("spec", [True, False])
def test_initialize_from_config_sets_threads_first(monkeypatch, spec):
    expect = spec
    w, calls = _worker(spec)
    monkeypatch.setattr(
        tpu_worker, "set_torch_threads_for_runtime", lambda: calls.append(("threads",))
    )
    monkeypatch.setattr(
        tpu_worker, "ensure_kv_transfer_initialized", lambda *a: calls.append(("kvt",))
    )
    cfg = SimpleNamespace(num_blocks=7)
    w.initialize_from_config(cfg)
    assert w.cache_config.num_gpu_blocks == 7
    if expect:
        assert calls == [("threads",), ("kvt",), ("kv_init", cfg)]
    else:
        assert calls == [("kvt",), ("kv_init", cfg)]
