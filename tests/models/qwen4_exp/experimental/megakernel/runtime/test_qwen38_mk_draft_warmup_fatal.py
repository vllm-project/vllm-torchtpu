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
"""An MK draft program failure in the spec-decode warmup is fatal unless
VLLM_TPU_MK_ALLOW_FALLBACK=1.

A served run: qwen38_mk_draft_t1 failed to compile (partitionId), the warmup logged
"failed; continuing", and the server then failed every request.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.errors import (
    MegakernelConfigError,
    MegakernelSetupError,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
    qwen38_driver as drv,
)
from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import RunnerSteps
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode import eagle3
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


@pytest.fixture
def fallback(monkeypatch):
    def set_(on):
        set_features(monkeypatch, VLLM_TPU_MK_ALLOW_FALLBACK=on)

    set_(False)
    return set_


def _boom(exc):
    def fn(*_a, **_k):
        raise exc

    return fn


def test_driver_reexports_the_shared_error():
    assert drv.MegakernelSetupError is MegakernelSetupError


def test_mk_program_wraps_compile_failures(fallback):
    err = NotImplementedError("partitionId instruction is not supported")
    with pytest.raises(MegakernelSetupError, match="fused draft loop failed") as info:
        eagle3._mk_program(_boom(err), "fused draft loop")()
    assert info.value.__cause__ is err
    for exc in (MegakernelConfigError("budget"), MegakernelSetupError("x")):
        with pytest.raises(type(exc)) as info:
            eagle3._mk_program(_boom(exc), "step-0 program")()
        assert info.value is exc
    assert eagle3._mk_program(lambda a, b=0: a + b, "x")(1, b=2) == 3


def _runner(exc):
    import torch
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

    r = TPUModelRunner.__new__(TPUModelRunner)
    r.model_hooks = RunnerSteps()
    group = KVCacheGroup.from_layers(
        {
            "layer": FullAttentionManager.layer_config(
                AttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.bfloat16,
                )
            )
        }
    )
    r.__dict__.update(
        speculative_config=SimpleNamespace(num_speculative_tokens=1),
        kv_cache_config=SimpleNamespace(num_blocks=64, kv_cache_groups=[group]),
        max_model_len=256,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=256),
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        ),
        cleaned=[],
    )
    r.execute_model = _boom(exc)
    r._warmup_spec_decode_cleanup = r.cleaned.append
    return r


@pytest.mark.parametrize(
    "exc", [MegakernelSetupError("mk"), MegakernelConfigError("vmem")]
)
def test_warmup_reraises_mk_failure(fallback, exc):
    r = _runner(exc)
    for quiet in (True, False):
        with pytest.raises(type(exc)):
            r._warmup_one_spec_request(8, 0, quiet=quiet)
    assert len(r.cleaned) == 2  # the request is still torn down


def test_warmup_mk_failure_continues_with_fallback(fallback):
    fallback(True)
    assert _runner(MegakernelSetupError("mk"))._warmup_one_spec_request(8, 0) is False


def test_fallback_is_decided_by_the_warmup_not_by_mk_program(fallback):
    """VLLM_TPU_MK_ALLOW_FALLBACK=1 does not change `_mk_program`: it still
    raises `MegakernelSetupError`, and `RunnerSteps.warmup_failure_is_fatal`
    alone turns that into "continue" in the warmup."""
    fallback(True)
    err = NotImplementedError("partitionId instruction is not supported")
    wrapped = eagle3._mk_program(_boom(err), "fused draft loop")
    with pytest.raises(MegakernelSetupError, match="fused draft loop failed") as info:
        wrapped()
    assert info.value.__cause__ is err
    r = _runner(err)
    r.execute_model = wrapped
    assert r._warmup_one_spec_request(8, 0) is False
    assert len(r.cleaned) == 1


def test_warmup_other_failures_still_continue(fallback):
    assert _runner(RuntimeError("symint"))._warmup_one_spec_request(8, 0) is False
