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
"""The runner call sites, run on the real `TPUModelRunner` methods with small
stand-ins: the megakernel step inside `forward_model`, the bind in
`capture_model`, and the startup decline of a runner subclass whose
`forward_model` never reaches the megakernel. The worker's post-warmup hook is
run in `tests/worker/test_tpu_worker.py`, the dummy-run suppression scope in
`tests/runner/test_tpu_runner.py` and the weight-update guard in
`tests/worker/test_tpu_worker_weight_conversion.py`."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_torchtpu.megakernel.adapter import guards, testing

tpu_runner = pytest.importorskip(
    "vllm_torchtpu.runner.tpu_runner", reason="needs vLLM and torch_tpu"
)
TPUModelRunner = tpu_runner.TPUModelRunner


class _FakeIntermediateTensors(list):
    """Stands in for vLLM's `IntermediateTensors` in `forward_model`'s module
    namespace. A one-element list, so only the `IntermediateTensors` branch
    returns it whole: the list unwrapping after it would return its element."""


def _raw_outputs() -> list[Any]:
    h = torch.arange(6.0).reshape(3, 2)
    aux = [torch.ones(3, 2)]
    return [h, [h], (h,), (h, aux), [h, aux], _FakeIntermediateTensors([h])]


@pytest.mark.parametrize("raw_idx", range(6))
def test_runner_normalizes_megakernel_output_like_stock(
    raw_idx: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A megakernel step's output goes through the stock normalization."""
    forward_model = TPUModelRunner.forward_model
    # The name `forward_model` checks against.
    monkeypatch.setattr(tpu_runner, "IntermediateTensors", _FakeIntermediateTensors)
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
    forward_model = TPUModelRunner.forward_model
    # Before the runner change forward_model has no model_kwargs parameter; from
    # then on it takes model_kwargs=None. The declined-step contract below is
    # checked either way; the signature itself is pinned by the next change.
    params = inspect.signature(forward_model).parameters
    takes_kwargs = "model_kwargs" in params
    if takes_kwargs:
        assert params["model_kwargs"].default is None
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
    extra = {"model_kwargs": None} if takes_kwargs else {}
    out = forward_model(runner, ids, pos, intermediate_tensors=it, **extra)
    assert out[0] is h and out[1] is None
    assert drv.ctx.model_kwargs is None
    assert drv.ctx.intermediate_tensors is it
    assert stock_calls == [
        dict(input_ids=ids, positions=pos, inputs_embeds=None, intermediate_tensors=it)
    ]


def test_runner_passes_model_adapter_kwargs_to_the_megakernel_and_stock() -> None:
    """Model-adapter kwargs reach the megakernel as `StepContext.model_kwargs`
    (so it can decline them) and, on a declined step, the stock model."""
    fwd = TPUModelRunner._forward_model_with_kwargs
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


@pytest.mark.parametrize("with_megakernel", [True, False])
def test_capture_model_binds_and_warms_up_the_megakernel(
    with_megakernel: bool,
) -> None:
    """`TPUModelRunner.capture_model` binds and warms up the megakernel once,
    before the stock precompile (an eager runner stops right after it)."""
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
    TPUModelRunner.capture_model(runner)
    want = ["buckets", ("bind", runner)] if with_megakernel else ["buckets"]
    assert events == want


def test_runner_overriding_forward_model_declines_the_megakernel() -> None:
    """`megakernel_forward` is derived from the class: a runner subclass that
    overrides `forward_model` (so never calls `try_forward`) declines at
    startup with `runner_forward_unsupported`; one that inherits it doesn't."""

    class _OwnForward(TPUModelRunner):
        def forward_model(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("not called")

    class _Inherits(TPUModelRunner):
        pass

    assert object.__new__(TPUModelRunner).megakernel_forward is True
    assert object.__new__(_Inherits).megakernel_forward is True
    own = object.__new__(_OwnForward)
    assert own.megakernel_forward is False
    runner = testing.fake_runner(megakernel_forward=own.megakernel_forward)
    res = guards.check_runner_features(runner, frozenset())
    assert res is not None and res.code == "runner_forward_unsupported"
    assert guards.check_runner_features(testing.fake_runner(), frozenset()) is None
