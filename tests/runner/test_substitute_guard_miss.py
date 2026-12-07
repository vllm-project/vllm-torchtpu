# SPDX-License-Identifier: Apache-2.0
"""Async placeholder substitution under TPU_HOST_SKIP_GUARD_EVAL_AFTER_STEPS.

c16 perf crash (mnbt 8192 + HOLD_HORIZON 3, and an earlier v10c run): after
the stance armed, `_substitute_placeholder_token` missed every cache entry in
`_apply_async_token_substitution` and the engine died ("Recompilation
triggered with skip_guard_eval_unsafe stance"). The call now goes through
`_compiled_call`: a miss under the armed stance disarms it, logs what Dynamo
guards on, and compiles the graph with the same values."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import host_path
from vllm_torchtpu.runner import tpu_runner as T

N = 16  # bucketed input length
NEXT = 8  # next_tokens length from the previous async step


def _eager_impl():
    fn = T._substitute_placeholder_token
    return getattr(fn, "_torchdynamo_orig_callable", fn)


@pytest.fixture
def dynamo(monkeypatch):
    torch._dynamo.reset()
    old = (
        torch._dynamo.config.cache_size_limit,
        torch._dynamo.config.accumulated_recompile_limit,
    )
    torch._dynamo.config.cache_size_limit = 1024
    torch._dynamo.config.accumulated_recompile_limit = 1024
    compiled = torch.compile(
        _eager_impl(), backend="eager", fullgraph=True, dynamic=False
    )
    monkeypatch.setattr(T, "_substitute_placeholder_token", compiled)
    try:
        yield compiled
    finally:
        torch.compiler.set_stance("default", skip_guard_eval_unsafe=False)
        (
            torch._dynamo.config.cache_size_limit,
            torch._dynamo.config.accumulated_recompile_limit,
        ) = old
        torch._dynamo.reset()


def _runner(next_tokens):
    r = object.__new__(T.TPUModelRunner)
    r._pre_async_results = SimpleNamespace(next_tokens_tpu=next_tokens)
    r._fast_token_substitution = False
    r.device = torch.device("cpu")
    return r


def _armed_skipper():
    skipper = host_path.GuardEvalSkipper(1)
    torch.compiler.set_stance("default", skip_guard_eval_unsafe=True)
    skipper.armed = True
    return skipper


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, 1000, (N,), generator=g, dtype=torch.int32)
    next_tokens = torch.randint(1000, 2000, (NEXT,), generator=g, dtype=torch.int64)
    cur = np.array([1, 4, 9], dtype=np.int32)
    pre = np.array([0, 3, 7], dtype=np.int32)
    return input_ids, next_tokens, cur, pre


def _expected(input_ids, next_tokens, cur, pre):
    out = input_ids.clone()
    out[torch.from_numpy(cur).long()] = next_tokens[torch.from_numpy(pre).long()].to(
        out.dtype
    )
    return out


def _warm(next_tokens):
    """The precompile's call: every slot a -1 sentinel."""
    T._substitute_placeholder_token(
        torch.zeros(N, dtype=torch.int32),
        torch.zeros(N, dtype=torch.int32),
        torch.full((N,), -1, dtype=torch.int32),
        torch.zeros_like(next_tokens),
    )


def test_substitute_miss_compiles_instead_of_killing_the_engine(dynamo):
    """Warm under one global state (no_grad), arm the stance, then serve
    under another (grad on): the miss is caught, the stance disarmed, and
    the substitution matches the eager result."""
    input_ids, next_tokens, cur, pre = _inputs()
    with torch.no_grad():
        _warm(next_tokens)
    r = _runner(next_tokens)
    skipper = r._guard_eval_skipper = _armed_skipper()
    out = r._apply_async_token_substitution(input_ids.clone(), cur, pre)
    assert not skipper.armed
    assert torch.equal(out, _expected(input_ids, next_tokens, cur, pre))


def test_substitute_hit_keeps_the_stance_armed(dynamo):
    """Same global state as the warm-up: a cache hit, nothing disarmed."""
    input_ids, next_tokens, cur, pre = _inputs(seed=1)
    _warm(next_tokens)
    r = _runner(next_tokens)
    skipper = r._guard_eval_skipper = _armed_skipper()
    out = r._apply_async_token_substitution(input_ids.clone(), cur, pre)
    assert skipper.armed
    assert torch.equal(out, _expected(input_ids, next_tokens, cur, pre))


def test_substitute_goes_through_the_guard(monkeypatch):
    """`_apply_async_token_substitution` calls the compiled program through
    `_compiled_call`, by name."""
    input_ids, next_tokens, cur, pre = _inputs(seed=2)
    r = _runner(next_tokens)
    seen = []

    class Spy:
        def call(self, name, fn, *args):
            seen.append(name)
            return _eager_impl()(*args)

    r._guard_eval_skipper = Spy()
    out = r._apply_async_token_substitution(input_ids.clone(), cur, pre)
    assert seen == ["substitute_placeholder_token"]
    assert torch.equal(out, _expected(input_ids, next_tokens, cur, pre))


def test_substitute_without_skipper_runs_plain(dynamo):
    """No skipper (stance env unset): the call runs as before."""
    input_ids, next_tokens, cur, pre = _inputs(seed=3)
    r = _runner(next_tokens)
    out = r._apply_async_token_substitution(input_ids.clone(), cur, pre)
    assert torch.equal(out, _expected(input_ids, next_tokens, cur, pre))
