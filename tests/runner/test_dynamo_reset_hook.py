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
"""ModelHooks.on_dynamo_reset runs right after profile_run's dynamo reset;
the default hook does nothing."""

import contextlib
from types import SimpleNamespace
from unittest import mock

import torch

from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.model_adapters import ModelHooks
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _runner(calls, hooks=None):
    runner = TPUModelRunner.__new__(TPUModelRunner)
    if hooks is not None:
        runner.model_hooks = hooks
    runner.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cache_dir="c", local_cache_dir="l", compile_sizes=[1, 2]
        )
    )
    runner.model = object()
    runner.enforce_eager = True
    runner.num_reqs_max_model_len = 1
    runner.max_num_blocks_per_req = 1
    runner._initialize_attention_kernels = lambda: None
    runner._backbone_token_paddings = lambda: [16]
    runner._profile_isolated_cache = contextlib.nullcontext
    runner._dummy_run = lambda *a: calls.append("dummy_run")
    return runner


def _profile(runner, calls):
    with (
        mock.patch("vllm.compilation.wrapper.reset_compile_wrapper"),
        mock.patch.object(
            torch._dynamo, "reset", side_effect=lambda: calls.append("reset")
        ),
        mock.patch.object(
            tpu_runner, "synchronize_device", side_effect=lambda: calls.append("sync")
        ),
        mock.patch.object(tpu_runner, "set_current_vllm_config"),
    ):
        TPUModelRunner.profile_run(runner, 16)


def test_default_hook_does_nothing():
    calls = []
    _profile(_runner(calls), calls)
    assert calls == ["dummy_run", "reset", "sync"]
    _profile(_runner(calls := [], ModelHooks()), calls)
    assert calls == ["dummy_run", "reset", "sync"]


def test_registered_hook_runs_right_after_the_reset():
    calls = []

    class Hooks(ModelHooks):
        def on_dynamo_reset(self, runner):
            calls.append("hook")

    _profile(_runner(calls, Hooks()), calls)
    assert calls == ["dummy_run", "reset", "hook", "sync"]
