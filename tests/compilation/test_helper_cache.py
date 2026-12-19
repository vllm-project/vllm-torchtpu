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
"""Tests for the runner helpers' persistent compile cache."""

import gc
import os
from types import SimpleNamespace

import pytest
import torch

from tests.compilation.test_tpu_compiler import _install_fake_backend
from vllm_torchtpu.compilation import helper_cache, tpu_compiler


def _make_config(
    *,
    rank: int = 0,
    dp_index: int = 0,
    dp_rank: int = 0,
    config_hash: str = "cfg1",
    tpu_hash: str = "tpu1",
    cache_dir: str | None = None,
    num_gpu_blocks: int | None = None,
    gpu_memory_utilization: float = 0.9,
):
    return SimpleNamespace(
        tpu_hash=tpu_hash,
        compute_hash=lambda: f"{config_hash}-{tpu_hash}",
        compile_factors=lambda: [f"{config_hash}-{tpu_hash}"],
        model_config=SimpleNamespace(compute_hash=lambda: config_hash),
        parallel_config=SimpleNamespace(
            rank=rank,
            data_parallel_rank=dp_rank,
            data_parallel_index=dp_index,
            compute_hash=lambda: "p1",
        ),
        compilation_config=SimpleNamespace(
            cache_dir=cache_dir,
            compute_hash=lambda: "cc1",
        ),
        cache_config=SimpleNamespace(
            num_gpu_blocks=num_gpu_blocks,
            gpu_memory_utilization=gpu_memory_utilization,
        ),
        quant_config=None,
    )


@pytest.fixture
def helpers(tmp_path, monkeypatch):
    """Helper backend over `_install_fake_backend` recording compiles and replays."""
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "vllm"))
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
    monkeypatch.setattr(
        tpu_compiler,
        "compute_tpu_compilation_hash",
        lambda config, *, include_kv=True: (
            f"{config.tpu_hash}-kv{config.cache_config.num_gpu_blocks}"
            if include_kv
            else config.tpu_hash
        ),
    )
    fake = _install_fake_backend(monkeypatch)
    plain = []
    monkeypatch.setattr(
        torch._dynamo,
        "lookup_backend",
        lambda name: lambda graph, inputs: plain.append(graph) or (lambda *a: "plain"),
    )

    def run(
        rank=0,
        dp_index=0,
        dp_rank=0,
        config_hash="cfg1",
        tpu_hash="tpu1",
        cache_dir=None,
        num_gpu_blocks=None,
        gpu_memory_utilization=0.9,
        graph=None,
        inputs=None,
        name="sample",
        configure=True,
    ):
        helper_cache.reset()
        fake.set_tag(rank)
        if configure:
            helper_cache.configure(
                _make_config(
                    rank=rank,
                    dp_index=dp_index,
                    dp_rank=dp_rank,
                    config_hash=config_hash,
                    tpu_hash=tpu_hash,
                    cache_dir=cache_dir,
                    num_gpu_blocks=num_gpu_blocks,
                    gpu_memory_utilization=gpu_memory_utilization,
                )
            )
        if graph is None:
            graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)
        if inputs is None:
            inputs = [torch.zeros(4, 8)]
        return helper_cache.backend(name)(graph, inputs)

    yield (
        run,
        fake.compiled,
        fake.replayed,
        plain,
        tmp_path / "vllm" / "tpu_helper_cache",
    )
    helper_cache.reset()


def test_unconfigured_uses_the_plain_tpu_backend(helpers):
    run, compiled, replayed, plain, root = helpers
    assert run(configure=False)() == "plain"
    assert len(plain) == 1
    assert compiled == []
    assert not root.exists()


def test_a_later_start_replays_the_saved_helper_graph(helpers):
    run, compiled, replayed, plain, root = helpers
    first = run()
    assert len(compiled) == 1
    assert replayed == []

    second = run()
    assert len(compiled) == 1
    assert len(replayed) == 1
    assert second() == replayed[-1]
    (digest,) = os.listdir(root)
    assert len(os.listdir(root / digest / "rank_0_0" / "sample")) == 1
    assert first() == 0
    assert plain == []


@pytest.mark.parametrize("change", ["config_hash", "tpu_hash", "inputs", "graph"])
def test_anything_that_decides_the_graph_compiles_again(helpers, change):
    run, compiled, replayed, plain, root = helpers
    run()
    changed = {
        "config_hash": {"config_hash": "cfg2"},
        "tpu_hash": {"tpu_hash": "tpu2"},
        "inputs": {"inputs": [torch.zeros(8, 8)]},
        "graph": {"graph": torch.fx.symbolic_trace(lambda x: x * 3 + 1)},
    }[change]
    run(**changed)

    assert len(compiled) == 2


def test_kv_cache_size_does_not_change_helper_digest(helpers):
    run, compiled, replayed, plain, root = helpers
    run(num_gpu_blocks=None, gpu_memory_utilization=0.9)
    run(num_gpu_blocks=128, gpu_memory_utilization=0.95)

    assert len(compiled) == 1
    assert len(replayed) == 1


def test_dense_dp_replicas_use_data_parallel_index(helpers):
    """Dense DP workers have data_parallel_rank=0 on every replica; using
    data_parallel_index keeps their helper caches separate."""
    run, compiled, replayed, plain, root = helpers
    run(rank=0, dp_rank=0, dp_index=0)
    run(rank=0, dp_rank=0, dp_index=1)

    assert len(compiled) == 2
    hashes = os.listdir(root)
    assert len(hashes) == 1
    assert sorted(os.listdir(os.path.join(root, hashes[0]))) == [
        "rank_0_0",
        "rank_0_1",
    ]


def test_helpers_keep_separate_directories(helpers):
    run, compiled, replayed, plain, root = helpers
    run(name="sample")
    run(name="gather")

    assert len(compiled) == 2
    (digest,) = os.listdir(root)
    assert sorted(os.listdir(root / digest / "rank_0_0")) == ["gather", "sample"]


def test_a_rank_replays_a_helper_graph_a_peer_saved(helpers, monkeypatch):
    run, compiled, replayed, plain, root = helpers
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "1")
    run(rank=0)
    compiled_before = len(compiled)
    run(rank=1)

    assert len(compiled) == compiled_before
    (digest,) = os.listdir(root)
    assert sorted(os.listdir(root / digest)) == ["rank_0_0", "rank_1_0"]


def test_a_graph_without_a_fingerprint_uses_the_plain_backend(helpers, monkeypatch):
    run, compiled, replayed, plain, root = helpers
    monkeypatch.setattr(
        "vllm_torchtpu.compilation.graph_fingerprint._graph_fingerprint",
        lambda graph: None,
    )
    assert run()() == "plain"
    assert compiled == []


def test_helper_compile_decorator_replays_bound_method_across_starts(
    tmp_path, monkeypatch
):
    """Decorating a module method with helper_compile produces the same key
    across two simulated starts when compilation_config.cache_dir is set."""
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
    monkeypatch.setattr(
        tpu_compiler,
        "compute_tpu_compilation_hash",
        lambda config, *, include_kv=True: "tpu1",
    )
    fake = _install_fake_backend(monkeypatch)
    custom_cache = str(tmp_path / "custom_cache")

    class HelperModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.ones(4))

        @helper_cache.helper_compile("bound_add")
        def add_one(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.bias

    x = torch.zeros(2, 4)

    helper_cache.reset()
    helper_cache.configure(_make_config(cache_dir=custom_cache))
    torch._dynamo.reset()
    HelperModule().add_one(x)
    assert len(fake.compiled) == 1
    assert len(fake.replayed) == 0

    helper_cache.reset()
    helper_cache.configure(_make_config(cache_dir=custom_cache))
    torch._dynamo.reset()
    mod2 = HelperModule()
    mod2.add_one(x)
    assert len(fake.compiled) == 1
    assert len(fake.replayed) == 1
    # A grad-mode change (like logits sweep -> execute_model) re-traces in Dynamo
    # but reuses the in-process runnable without calling _replay a second time.
    with torch.no_grad():
        mod2.add_one(x)
    assert len(fake.compiled) == 1
    assert len(fake.replayed) == 1
    assert (tmp_path / "custom_cache" / "tpu_helper_cache").exists()
    helper_cache.reset()


def test_cached_helpers_keep_fast_dispatch_across_starts(tmp_path, monkeypatch):
    """helper_compile compiles with tpu_compile. With the tpu_compile option
    fast_compiled_call armed, a cached helper is called directly once Dynamo
    has its entry, and a later start replays the graph the first one saved
    under the same key, then calls it directly again."""
    from vllm_torchtpu.compilation import fast_dispatch

    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
    monkeypatch.setattr(
        tpu_compiler,
        "compute_tpu_compilation_hash",
        lambda config, *, include_kv=True: "tpu1",
    )
    fake = _install_fake_backend(monkeypatch)
    custom_cache = tmp_path / "custom_cache"

    @helper_cache.helper_compile("scale")
    def scale(x: torch.Tensor) -> torch.Tensor:
        return x * 2 + 1

    assert not scale._fast_dispatch_state["disabled"]
    x = torch.zeros(2, 4)

    def start():
        helper_cache.reset()
        helper_cache.configure(_make_config(cache_dir=str(custom_cache)))
        torch._dynamo.reset()
        before = list(fast_dispatch._STATS)
        outs = [scale(x) for _ in range(3)]
        fast, slow = (a - b for a, b in zip(fast_dispatch._STATS, before))
        assert outs[1] == outs[0] and outs[2] == outs[0]
        return fast, slow

    fast_dispatch.configure(fast=True)
    try:
        # The first call goes through Dynamo, which compiles and saves the
        # graph through the helper cache without replaying it back in-process;
        # the next two run it directly.
        assert start() == (2, 1)
        assert len(fake.compiled) == 1
        assert len(fake.replayed) == 0
        # A later start replays the saved graph instead of compiling it.
        assert start() == (2, 1)
        assert len(fake.compiled) == 1
        assert len(fake.replayed) == 1
        (digest,) = os.listdir(custom_cache / "tpu_helper_cache")
        saved = custom_cache / "tpu_helper_cache" / digest / "rank_0_0" / "scale"
        assert len(os.listdir(saved)) == 1
    finally:
        fast_dispatch.configure(fast=False)
        helper_cache.reset()


def test_helper_compile_cache_switch_and_worker_gate(monkeypatch):
    """additional_config.helper_compile_cache defaults to False, rejects non-bools,
    and gates helper_cache.configure alongside VLLM_DISABLE_COMPILE_CACHE."""
    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    assert (
        helper_cache.helper_compile_cache_enabled(SimpleNamespace(additional_config={}))
        is False
    )
    assert (
        helper_cache.helper_compile_cache_enabled(
            SimpleNamespace(additional_config={"helper_compile_cache": True})
        )
        is True
    )
    with pytest.raises(ValueError, match="helper_compile_cache"):
        helper_cache.helper_compile_cache_enabled(
            SimpleNamespace(additional_config={"helper_compile_cache": "yes"})
        )

    configured = []
    monkeypatch.setattr(helper_cache, "configure", lambda cfg: configured.append(cfg))

    for enabled, disable_cache, expected in (
        (False, False, False),
        (False, True, False),
        (True, True, False),
        (True, False, True),
    ):
        configured.clear()
        monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1" if disable_cache else "0")
        cfg = SimpleNamespace(additional_config={"helper_compile_cache": enabled})
        assert helper_cache.configure_if_enabled(cfg) is expected
        assert len(configured) == (1 if expected else 0)

    events = []
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")
    monkeypatch.setattr(
        helper_cache,
        "configure_if_enabled",
        lambda cfg: events.append(("configure", cfg)) or True,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.worker.tpu_worker.ensure_kv_transfer_initialized",
        lambda *args: events.append(("kv_transfer",)),
    )
    cfg = SimpleNamespace(additional_config={"helper_compile_cache": True})
    worker = SimpleNamespace(
        vllm_config=cfg,
        cache_config=SimpleNamespace(num_gpu_blocks=None),
        model_runner=SimpleNamespace(
            initialize_kv_cache=lambda kc: events.append(("init_kv", kc.num_blocks))
        ),
    )
    TPUWorker.initialize_from_config(worker, SimpleNamespace(num_blocks=64))
    assert events == [("configure", cfg), ("kv_transfer",), ("init_kv", 64)]


def test_compile_keyed_skips_post_save_replay_while_compile_and_load_keep_it(
    tmp_path, monkeypatch
):
    """Cold `compile_keyed` persists without replaying or invoking gc.collect(),
    whereas `compile()` and `load()` self-heal still replay after save."""
    from vllm.config.utils import Range

    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
    monkeypatch.setenv("VLLM_TPU_RELOAD_COMPILED_EXECUTABLE", "0")
    fake = _install_fake_backend(monkeypatch)
    gc_calls = []
    monkeypatch.setattr(gc, "collect", lambda *args, **kwargs: gc_calls.append(1) or 0)

    graph = torch.fx.symbolic_trace(lambda x: x * 2 + 1)
    inputs = [torch.zeros(4, 8)]

    helper_cache.reset()
    try:
        keyed_dir = tmp_path / "keyed"
        adaptor = tpu_compiler.TpuCompilerAdaptor()
        adaptor.initialize_cache(cache_dir=str(keyed_dir))

        cold_fn = adaptor.compile_keyed(graph, inputs, "helper_k")
        assert cold_fn() == 0
        assert (keyed_dir / "helper_k").exists()
        assert len(fake.compiled) == 1
        assert fake.replayed == []
        assert gc_calls == []

        # A subsequent process replays the saved helper artifact once.
        tpu_compiler._KEYED_RUNNABLES.clear()
        warm_adaptor = tpu_compiler.TpuCompilerAdaptor()
        warm_adaptor.initialize_cache(cache_dir=str(keyed_dir))
        warm_fn = warm_adaptor.compile_keyed(graph, inputs, "helper_k")
        assert warm_fn() == fake.replayed[-1]
        assert len(fake.compiled) == 1
        assert len(fake.replayed) == 1
        assert gc_calls == []

        # Regular compile() still replays + collects after save for HBM parity.
        model_dir = tmp_path / "model"
        model_adaptor = tpu_compiler.TpuCompilerAdaptor()
        model_adaptor.initialize_cache(cache_dir=str(model_dir))
        _, handle = model_adaptor.compile(
            graph, inputs, {}, Range(start=4, end=4), key="bucket_4"
        )
        assert handle is not None
        assert len(fake.compiled) == 2
        assert len(fake.replayed) == 2
        assert len(gc_calls) == 1

        # load() self-heal (when the artifact is missing) also keeps replay + gc.
        missing_handle = ("bucket_4_load", str(model_dir / "bucket_4_load"), False)
        model_adaptor.load(missing_handle, graph, inputs, 0, Range(start=4, end=4))
        assert (model_dir / "bucket_4_load").exists()
        assert len(fake.compiled) == 3
        assert len(fake.replayed) == 3
        assert len(gc_calls) == 2
    finally:
        helper_cache.reset()
