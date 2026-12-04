# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_GDN_DECODE_BATCHED_ONLY: the runner rejects the steps it cannot compute."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _runner(req_ids, warmup=None):
    runner = object.__new__(TPUModelRunner)
    runner.input_batch = SimpleNamespace(num_reqs=len(req_ids), req_ids=list(req_ids))
    if warmup is not None:
        runner.in_spec_warmup = warmup
    return runner


def _step(tokens):
    return SimpleNamespace(num_scheduled_tokens=dict(tokens))


def test_decode_and_verify_steps_pass():
    runner = _runner(["a", "b", "c"])
    runner._check_gdn_batched_only(_step({"a": 1, "b": 4, "c": 4}), 3)


def test_prefill_or_mixed_step_raises():
    runner = _runner(["a", "b", "c"])
    with pytest.raises(RuntimeError, match=r"1 prefill/mixed request\(s\) of 3"):
        runner._check_gdn_batched_only(_step({"a": 1, "b": 4, "c": 900}), 2)


def test_spec_warmup_steps_pass():
    runner = _runner(["a", "b"], warmup=True)
    runner._check_gdn_batched_only(_step({"a": 1, "b": 512}), 1)
    runner.in_spec_warmup = False
    with pytest.raises(RuntimeError, match="'b': 512 tokens"):
        runner._check_gdn_batched_only(_step({"a": 1, "b": 512}), 1)
