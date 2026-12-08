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
"""VLLM_TPU_DRAFT_SEED_WARM_ALL: a prefill-only drafter warms the draft seed
program at every request count, so its device_seed bootstrap at a real count
compiles nothing after warm-up; off, warm-up compiles the same keys as
without the knob, and the compile cache key never includes it."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode import eagle3

ENV = "VLLM_TPU_DRAFT_SEED_WARM_ALL"
TOKENS = [16, 32, 64]
REQS = [8, 14]
MAX_REQS = 14


@pytest.fixture
def seen(monkeypatch):
    """Counts the seed program's compiles."""
    torch._dynamo.reset()
    # The runner's limits (TPUModelRunner.__init__).
    with torch._dynamo.config.patch(
        cache_size_limit=1024, accumulated_recompile_limit=1024
    ):
        monkeypatch.delenv(ENV, raising=False)
        compiles = []

        def backend(gm, example_inputs):
            compiles.append(1)
            return gm.forward

        monkeypatch.setattr(
            eagle3.Eagle3Proposer,
            "_draft_seed_input_ids",
            eagle3._static_shape_args(
                torch.compile(
                    eagle3.Eagle3Proposer._draft_seed_input_ids_impl,
                    backend=backend,
                    fullgraph=True,
                    dynamic=False,
                )
            ),
        )
        monkeypatch.setattr(eagle3, "synchronize_tensors", lambda *a, **k: None)
        yield compiles
    torch._dynamo.reset()


def _proposer(prefill_only):
    p = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    p.runner = SimpleNamespace(
        num_tokens_paddings=TOKENS,
        num_reqs_paddings=REQS,
        max_num_reqs=MAX_REQS,
        _mtp_prefill_only=prefill_only,
        device=torch.device("cpu"),
        _precompile_timed=lambda name: contextlib.nullcontext(),
    )
    return p


def _seed(p, T, n):
    p._draft_seed_input_ids(
        torch.zeros(T, dtype=torch.int32),
        torch.zeros(n, dtype=torch.int64),
        torch.zeros(n, dtype=torch.int32),
    )


def test_prefill_draft_seed_is_warmed_for_every_request_count(seen, monkeypatch):
    monkeypatch.setenv(ENV, "1")
    p = _proposer(prefill_only=True)
    # capture_model and sample_tokens (propose) both run with grad on.
    with torch.enable_grad():
        p._precompile_draft_seed()
        warmed = len(seen)
        for T in TOKENS:
            for n in range(1, min(T, MAX_REQS) + 1):
                _seed(p, T, n)
    assert warmed > 0 and len(seen) == warmed


@pytest.mark.parametrize("env,prefill_only", [(None, True), ("1", False)])
def test_other_cases_warm_the_stock_keys(seen, monkeypatch, env, prefill_only):
    if env is not None:
        monkeypatch.setenv(ENV, env)
    with torch.enable_grad():
        _proposer(prefill_only)._precompile_draft_seed()
    # The stock (T, p) keys: p in the request buckets and the token buckets up
    # to the loop bucket pad(max_num_reqs) = 16, with p <= T.
    stock = {(T, p) for T in TOKENS for p in {8, 14, 16} if p <= T}
    assert len(seen) == len(stock)


def test_never_in_the_compile_key(monkeypatch):
    assert ENV in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    monkeypatch.delenv(ENV, raising=False)
    off = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv(ENV, "1")
    assert tpu_compiler._tpu_compile_env_factors() == off
