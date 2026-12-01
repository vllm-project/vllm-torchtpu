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
import logging

import torch

from vllm_torchtpu.runner import compile_watch


def test_post_warmup_compile_logs_one_warning(caplog, monkeypatch):
    monkeypatch.setattr(compile_watch, "_installed", False)
    monkeypatch.setenv("VLLM_TPU_LOG_POST_WARMUP_COMPILES", "1")
    compile_watch.install_post_warmup_compile_log()

    @torch.compile(backend="eager", fullgraph=True, dynamic=False)
    def f(x):
        return x + 1

    with caplog.at_level(logging.WARNING):
        f(torch.ones(3))
        f(torch.ones(3))  # cached: no second compile
        f(torch.ones(5))  # new shape: a recompile
    lines = [
        r.getMessage()
        for r in caplog.records
        if "Post-warmup compile" in r.getMessage()
    ]
    assert len(lines) == 2, lines
    assert "#1" in lines[0] and "#2" in lines[1]
