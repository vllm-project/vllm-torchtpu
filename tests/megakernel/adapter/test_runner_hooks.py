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
"""The runner and worker call sites, run with small stand-ins: the megakernel
step inside `forward_model`, the weight-update guard in `sync_weights`, the
bind in `capture_model` and the post-warmup hook in `compile_or_warm_up_model`.
The dummy-run suppression scope is run in `tests/runner/test_tpu_runner.py`
(`_dummy_run` needs the runner's staging helpers)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest


class _FakeIntermediateTensors(list):
    """Stands in for vLLM's `IntermediateTensors` in `forward_model`'s module
    namespace. A one-element list, so only the `IntermediateTensors` branch
    returns it whole: the list unwrapping after it would return its element."""


def _runner_forward_model(name: str = "forward_model") -> Any:
    """`TPUModelRunner.forward_model` (or `_forward_model_with_kwargs`, which it
    delegates to); compiled from source without torch_tpu."""
    try:
        from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
    except ImportError:
        pass
    else:
        return getattr(TPUModelRunner, name)
    import ast
    import textwrap
    from pathlib import Path

    import vllm_torchtpu
    from vllm_torchtpu.megakernel import adapter as megakernel_adapter

    path = Path(vllm_torchtpu.__file__).parent / "runner" / "tpu_runner.py"
    src = path.read_text(encoding="utf-8")
    ns: dict[str, Any] = {
        "Any": Any,
        "megakernel_adapter": megakernel_adapter,
        "IntermediateTensors": _FakeIntermediateTensors,
        # No registered model hooks: `try_forward` leaves every forward alone.
        "model_hooks": lambda runner: SimpleNamespace(
            try_forward=lambda runner, inputs: None
        ),
        "ForwardInputs": SimpleNamespace,
    }
    for fn_name in ("forward_model", "_forward_model_with_kwargs"):
        fn = next(
            n
            for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        fn_src = textwrap.dedent(ast.get_source_segment(src, fn) or "")
        exec(compile(fn_src, str(path), "exec"), ns)
    ns["TPUModelRunner"] = SimpleNamespace(
        forward_model=ns["forward_model"],
        _forward_model_with_kwargs=ns["_forward_model_with_kwargs"],
    )
    return ns[name]


def _raw_outputs() -> list[Any]:
    import torch

    h = torch.arange(6.0).reshape(3, 2)
    aux = [torch.ones(3, 2)]
    return [h, [h], (h,), (h, aux), [h, aux], _FakeIntermediateTensors([h])]


@pytest.mark.parametrize("raw_idx", range(6))
def test_runner_normalizes_megakernel_output_like_stock(
    raw_idx: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A megakernel step's output goes through the stock normalization."""
    from types import SimpleNamespace

    import torch

    forward_model = _runner_forward_model()
    # The name `forward_model` checks against, whether it's the real runner
    # (vLLM's class) or compiled from source.
    monkeypatch.setitem(
        forward_model.__globals__, "IntermediateTensors", _FakeIntermediateTensors
    )
    raw = _raw_outputs()[raw_idx]
    stock_calls: list[dict[str, Any]] = []

    def model(**kw: Any) -> Any:
        stock_calls.append(kw)
        return raw

    class _Driver:
        def __init__(self, hit: bool) -> None:
            self.hit, self.ctx = hit, None

        def try_forward(self, runner: Any, ctx: Any) -> tuple[bool, Any]:
            self.ctx = ctx
            return (True, raw) if self.hit else (False, None)

    ids = torch.zeros((3,), dtype=torch.int32)
    pos = torch.zeros((3,), dtype=torch.int32)
    stock = forward_model(SimpleNamespace(_megakernel=None, model=model), ids, pos)
    assert len(stock_calls) == 1
    drv = _Driver(hit=True)
    mk = forward_model(SimpleNamespace(_megakernel=drv, model=model), ids, pos)
    assert len(stock_calls) == 1, "a megakernel hit must not run the stock model"
    assert drv.ctx.input_ids is ids and drv.ctx.positions is pos
    assert drv.ctx.inputs_embeds is None
    emb = torch.zeros(3, 2)
    forward_model(
        SimpleNamespace(_megakernel=drv, model=model),
        None,
        pos,
        inputs_embeds=emb,
    )
    assert drv.ctx.input_ids is None and drv.ctx.inputs_embeds is emb
    assert type(mk) is type(stock) and len(mk) == len(stock) == 2
    assert mk[0] is stock[0]
    assert mk[1] is stock[1]
    if isinstance(raw, _FakeIntermediateTensors):
        # A stage before the last: the intermediate tensors, whole.
        assert stock[0] is raw and stock[1] is None


def test_runner_declined_step_runs_the_stock_forward_unchanged() -> None:
    """A declined step calls the stock model exactly as without a megakernel:
    the runner passes no extra model kwargs (`StepContext.model_kwargs` stays
    `None`), only the intermediate tensors."""
    import inspect
    from types import SimpleNamespace

    import torch

    forward_model = _runner_forward_model()
    assert "model_kwargs" not in inspect.signature(forward_model).parameters
    stock_calls: list[dict[str, Any]] = []
    h = torch.zeros(2, 2)

    def model(**kw: Any) -> Any:
        stock_calls.append(kw)
        return h

    class _Decline:
        ctx: Any = None

        def try_forward(self, runner: Any, ctx: Any) -> tuple[bool, Any]:
            self.ctx = ctx
            return False, None

    drv = _Decline()
    runner = SimpleNamespace(_megakernel=drv, model=model)
    ids = torch.zeros((2,), dtype=torch.int32)
    pos = torch.zeros((2,), dtype=torch.int32)
    it = object()
    out = forward_model(runner, ids, pos, intermediate_tensors=it)
    assert out[0] is h and out[1] is None
    assert drv.ctx.model_kwargs is None
    assert drv.ctx.intermediate_tensors is it
    assert stock_calls == [
        dict(input_ids=ids, positions=pos, inputs_embeds=None, intermediate_tensors=it)
    ]


def test_runner_passes_model_adapter_kwargs_to_the_megakernel_and_stock() -> None:
    """Model-adapter kwargs reach the megakernel as `StepContext.model_kwargs`
    (so it can decline them) and, on a declined step, the stock model."""
    import torch

    fwd = _runner_forward_model("_forward_model_with_kwargs")
    stock_calls: list[dict[str, Any]] = []
    h = torch.zeros(2, 2)

    def model(**kw: Any) -> Any:
        stock_calls.append(kw)
        return h

    class _Decline:
        ctx: Any = None

        def try_forward(self, runner: Any, ctx: Any) -> tuple[bool, Any]:
            self.ctx = ctx
            return False, None

    drv = _Decline()
    runner = SimpleNamespace(_megakernel=drv, model=model)
    ids = torch.zeros((2,), dtype=torch.int32)
    pos = torch.zeros((2,), dtype=torch.int32)
    extra = {"adapter_state": object()}
    out = fwd(runner, ids, pos, None, None, extra)
    assert out[0] is h and out[1] is None
    assert drv.ctx.model_kwargs == extra
    assert stock_calls == [
        dict(input_ids=ids, positions=pos, inputs_embeds=None, **extra)
    ]

    class _Hit:
        def try_forward(self, runner: Any, ctx: Any) -> tuple[bool, Any]:
            return True, h

    hit = fwd(
        SimpleNamespace(_megakernel=_Hit(), model=model), ids, pos, None, None, extra
    )
    assert hit[0] is h and len(stock_calls) == 1, "a hit never runs the stock model"


def _source_function(rel_path: str, name: str, ns: dict[str, Any]) -> Any:
    """The function (or method) `name` in `vllm_torchtpu/<rel_path>`, compiled
    from source into `ns`: the runner and worker modules need torch_tpu and
    vLLM to import, and only the names a test runs must be in `ns`."""
    import ast
    import textwrap
    from pathlib import Path

    import vllm_torchtpu

    path = Path(vllm_torchtpu.__file__).parent / rel_path
    src = path.read_text(encoding="utf-8")
    fn = next(
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    fn_src = textwrap.dedent(ast.get_source_segment(src, fn) or "")
    exec(compile(fn_src, str(path), "exec"), ns)
    return ns[name]


def _worker_sync_weights() -> Any:
    """`TPUWorker.sync_weights` (from source without torch_tpu)."""
    try:
        from vllm_torchtpu.worker.tpu_worker import TPUWorker
    except ImportError:
        from vllm_torchtpu.megakernel import adapter as megakernel_adapter

        ns: dict[str, Any] = {"megakernel_adapter": megakernel_adapter}
        return _source_function("worker/tpu_worker.py", "sync_weights", ns)
    return TPUWorker.sync_weights


@pytest.mark.parametrize("serving", [True, False])
def test_worker_sync_weights_runs_the_weight_update_guard(serving: bool) -> None:
    """`TPUWorker.sync_weights` refuses while a megakernel serves (its packed
    weights would go stale) before syncing anything, and syncs without one."""
    from types import SimpleNamespace

    from vllm_torchtpu.megakernel.adapter import MegakernelUnsupported

    synced: list[dict[str, Any]] = []
    runner = SimpleNamespace(
        _megakernel=SimpleNamespace(serving=True) if serving else None,
        _sync_weights=lambda **kw: synced.append(kw),
    )
    worker = SimpleNamespace(model_runner=runner)
    args = dict(updated_weights={"w": 1}, mappings={}, transpose_keys={})
    if serving:
        with pytest.raises(MegakernelUnsupported):
            _worker_sync_weights()(worker, **args)
        assert synced == []
    else:
        _worker_sync_weights()(worker, **args)
        assert synced == [{**args, "reshard_fn": None}]


def _runner_capture_model() -> Any:
    """`TPUModelRunner.capture_model` (from source without torch_tpu)."""
    try:
        from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
    except ImportError:
        # No registered model hooks: `before_capture` / `after_warmup` no-ops.
        no_hooks = SimpleNamespace(
            before_capture=lambda runner: None, after_warmup=lambda runner: None
        )
        return _source_function(
            "runner/tpu_runner.py",
            "capture_model",
            {"model_hooks": lambda runner: no_hooks},
        )
    return TPUModelRunner.capture_model


@pytest.mark.parametrize("with_megakernel", [True, False])
def test_capture_model_binds_and_warms_up_the_megakernel(
    with_megakernel: bool,
) -> None:
    """`TPUModelRunner.capture_model` binds and warms up the megakernel once,
    before the stock precompile (an eager runner stops right after it)."""
    from types import SimpleNamespace

    events: list[Any] = []
    runner = SimpleNamespace(
        _add_pipeline_chunk_buckets=lambda: events.append("buckets"),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        _pp_handoff=None,
        enforce_eager=True,
    )
    runner._megakernel = (
        SimpleNamespace(bind_and_warmup=lambda r: events.append(("bind", r)))
        if with_megakernel
        else None
    )
    _runner_capture_model()(runner)
    want = ["buckets", ("bind", runner)] if with_megakernel else ["buckets"]
    assert events == want


def _worker_compile_or_warm_up_model() -> Any:
    """`TPUWorker.compile_or_warm_up_model`; compiled from source with stand-ins
    for the thread, cache and GC helpers it calls."""
    import ast
    import textwrap
    import time
    from pathlib import Path
    from types import SimpleNamespace

    import vllm_torchtpu

    path = Path(vllm_torchtpu.__file__).parent / "worker" / "tpu_worker.py"
    src = path.read_text(encoding="utf-8")
    fn = next(
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef) and n.name == "compile_or_warm_up_model"
    )
    fn_src = textwrap.dedent(ast.get_source_segment(src, fn) or "")
    ns: dict[str, Any] = {
        "time": time,
        "CompilationTimes": lambda **kw: SimpleNamespace(**kw),
        "CacheArtifactManager": SimpleNamespace(clear=lambda: None),
        "set_torch_threads_for_runtime": lambda: None,
        "_drop_traced_module_refs": lambda: None,
        "freeze_gc_heap": lambda: None,
        "maybe_attach_gc_debug_callback": lambda: None,
        "_release_free_host_heap": lambda: None,
        "cpu_pinning": SimpleNamespace(enabled=lambda _cfg: False),
    }
    exec(compile(fn_src, str(path), "exec"), ns)
    return ns["compile_or_warm_up_model"]


@pytest.mark.parametrize("with_megakernel", [False, True])
def test_worker_warmup_calls_on_warmup_done_after_capture_model(
    with_megakernel: bool,
) -> None:
    """`TPUWorker.compile_or_warm_up_model` calls the megakernel's
    `on_warmup_done(runner)` once, after `capture_model()`."""
    from types import SimpleNamespace

    events: list[Any] = []
    runner = SimpleNamespace(capture_model=lambda: events.append("capture"))
    runner._megakernel = (
        SimpleNamespace(on_warmup_done=lambda r: events.append(("done", r)))
        if with_megakernel
        else None
    )
    worker = SimpleNamespace(
        model_runner=runner,
        compilation_config=SimpleNamespace(compilation_time=0.0),
        speculative_config=None,
        vllm_config=SimpleNamespace(additional_config={}),
    )

    _worker_compile_or_warm_up_model()(worker)

    assert events == (["capture", ("done", runner)] if with_megakernel else ["capture"])
