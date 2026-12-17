# SPDX-License-Identifier: Apache-2.0
"""dynamo_direct.direct_function on CPU: a module-level torch.compile'd
function called through its cached entry gives Dynamo's results (omitted
trailing arguments take their defaults), skips Dynamo's frame evaluation on a
hit, and runs ``fallback`` on a miss or a guard failure."""

import torch

from vllm_torchtpu.runner import dynamo_direct as D

COMPILES = []
OFFSET = 1.0  # a global the compiled body reads (guarded by Dynamo)


def _backend(gm, example_inputs):
    COMPILES.append(gm)
    return gm.forward


def _impl(x: torch.Tensor, rows: int, scale: float = 2.0, extra: tuple = ()):
    y = x[:rows] * scale + OFFSET
    for e in extra:
        y = y + e
    return y, y.sum()


compiled = torch.compile(backend=_backend, fullgraph=True, dynamic=False)(_impl)


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def test_direct_hits_match_dynamo_and_skip_its_frame(monkeypatch):
    global OFFSET
    D._FUNCTION_CALLS.clear()
    for k in D.COUNTS:
        D.COUNTS[k] = 0
    fallbacks = []

    def fallback(*args):
        fallbacks.append(len(args))
        return compiled(*args)

    x8, x16 = torch.randn(8, 4), torch.randn(16, 4)
    want8, want16 = _impl(x8, 8), _impl(x16, 16, 3.0)
    dc = D.direct_function(compiled, fallback)
    # First calls per key go through the fallback (compiles), then hit.
    assert _same(dc(x8, 8), want8)
    assert _same(dc(x16, 16, 3.0), want16)
    n_fallback = len(fallbacks)
    for _ in range(3):
        assert _same(dc(x8, 8), want8)
        assert _same(dc(x16, 16, 3.0), want16)
    assert len(fallbacks) == n_fallback, "hits must not run the fallback"
    assert D.COUNTS["direct"] == 6
    # Defaults were filled: the fallback saw all four arguments.
    assert set(fallbacks) == {4}

    # A hit does not enter Dynamo's frame path.
    def boom(*_a, **_k):
        raise AssertionError("Dynamo path taken on a hit")

    monkeypatch.setattr(dc, "fallback", boom)
    assert _same(dc(x8, 8), want8)

    # Negative control: a guarded global changes -> guard failure -> fallback,
    # and the result follows the new global (no stale direct call).
    monkeypatch.setattr(dc, "fallback", fallback)
    OFFSET = 5.0
    try:
        got = dc(x8, 8)
        assert D.COUNTS["guard_fail"] == 1
        assert len(fallbacks) == n_fallback + 1
        assert _same(got, _impl(x8, 8))
        assert not _same(got, want8)
    finally:
        OFFSET = 1.0


def test_direct_function_is_cached_per_function():
    D._FUNCTION_CALLS.clear()
    a = D.direct_function(compiled)
    assert D.direct_function(compiled) is a
    assert a.fallback is compiled
