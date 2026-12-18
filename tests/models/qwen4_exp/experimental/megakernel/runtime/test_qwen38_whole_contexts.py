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
"""VLLM_TPU_PREFLAT_FWD_ARGS: the whole-step call's contexts, resolved once,
set the same model tag and vLLM config as `_contexts(runner, "model_mk_whole")`."""

from types import SimpleNamespace

from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
    qwen38_driver as drv,
)


def _seen(ctx_manager):
    import vllm.compilation.backends as backends
    from vllm.config import get_current_vllm_config

    with ctx_manager:
        return backends.model_tag, get_current_vllm_config()


def test_whole_contexts_match_per_step_contexts(monkeypatch):
    from vllm.config import DeviceConfig, VllmConfig

    whole_cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    d = drv.Qwen38SegmentDriver.__new__(drv.Qwen38SegmentDriver)
    d.whole_cfg, d.cfg = whole_cfg, cfg
    runner = SimpleNamespace(
        vllm_config=VllmConfig(device_config=DeviceConfig(device="cpu"))
    )
    ref = _seen(d._contexts(runner, "model_mk_whole"))
    monkeypatch.setattr(envs, "VLLM_TPU_PREFLAT_FWD_ARGS", True, raising=False)
    first = d._whole_contexts(runner)
    assert isinstance(first, drv._StackedContexts)
    assert _seen(first) == ref
    assert _seen(d._whole_contexts(runner)) == ref  # reused factories
    assert ref[0] == "model_mk_whole" and ref[1] is whole_cfg
    monkeypatch.setattr(envs, "VLLM_TPU_PREFLAT_FWD_ARGS", False, raising=False)
    assert not isinstance(d._whole_contexts(runner), drv._StackedContexts)


def test_whole_above_seg_retains_segments_on_driver_construction(monkeypatch):
    """`whole=1,wholeabove=seg` must not pass `whole_only=True` to `Qwen38Segments`."""
    captured: list[tuple[bool, bool]] = []

    def fake_init(self, runner, buckets, head=True, whole=False, whole_only=None):
        captured.append((whole, whole if whole_only is None else whole_only))
        self.buckets = buckets
        self.segments = SimpleNamespace(head_groups=())
        self.whole_above = "stock"
        self.check_left = 0

    monkeypatch.setattr(drv.Qwen38SegmentDriver, "__init__", fake_init)
    monkeypatch.setattr(drv, "_resolve_tp_size", lambda _r: 8)
    runner = SimpleNamespace(
        model=SimpleNamespace(model=SimpleNamespace(host_ple_index=None)),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hidden_size=2560,
                num_hidden_layers=48,
                hc_count=4,
            )
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=8)
        ),
    )

    monkeypatch.setenv("VLLM_TPU_MEGAKERNEL", "whole=1,wholeabove=seg,wholerows=16")
    d_seg = drv.Qwen38SegmentDriver.maybe_create(runner)
    assert d_seg is not None
    assert d_seg.whole_above == "seg"
    assert captured[-1] == (True, False)

    monkeypatch.setenv("VLLM_TPU_MEGAKERNEL", "whole=1,wholeabove=stock,wholerows=16")
    d_stock = drv.Qwen38SegmentDriver.maybe_create(runner)
    assert d_stock is not None
    assert d_stock.whole_above == "stock"
    assert captured[-1] == (True, True)
