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

import pytest

# TODO(DRZDONG): drop this guard once #2608, #2627 are on main. Until then the shared
# code this module needs is missing there and the module is skipped.
try:
    from vllm_torchtpu.compilation.graph_fingerprint import (
        mark_rank_dependent,  # noqa: F401
    )
    from vllm_torchtpu.worker import cpu_pinning  # noqa: F401
except ImportError:
    pytest.skip(
        "needs #2608, #2627 (not on main yet)",
        allow_module_level=True,
    )

from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
    qwen38_driver as drv,
)


def _seen(ctx_manager):
    import vllm.compilation.backends as backends
    from vllm.config import get_current_vllm_config

    with ctx_manager:
        return backends.model_tag, get_current_vllm_config()


def test_whole_contexts_match_per_step_contexts(monkeypatch):
    from vllm.config import VllmConfig

    whole_cfg, cfg = VllmConfig(), VllmConfig()
    d = drv.Qwen38SegmentDriver.__new__(drv.Qwen38SegmentDriver)
    d.whole_cfg, d.cfg = whole_cfg, cfg
    runner = SimpleNamespace(vllm_config=VllmConfig())
    ref = _seen(d._contexts(runner, "model_mk_whole"))
    set_features(monkeypatch, VLLM_TPU_PREFLAT_FWD_ARGS=True)
    first = d._whole_contexts(runner)
    assert isinstance(first, drv._StackedContexts)
    assert _seen(first) == ref
    assert _seen(d._whole_contexts(runner)) == ref  # reused factories
    assert ref[0] == "model_mk_whole" and ref[1] is whole_cfg
    set_features(monkeypatch, VLLM_TPU_PREFLAT_FWD_ARGS=False)
    assert not isinstance(d._whole_contexts(runner), drv._StackedContexts)
