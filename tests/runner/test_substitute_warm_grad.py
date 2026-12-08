# SPDX-License-Identifier: Apache-2.0
"""`_precompile_substitute_placeholder_token` warms under serving's grad mode.

c16 served runs (TPU_HOST_SKIP_GUARD_EVAL_AFTER_STEPS): ~5 min into serving
every worker missed `_substitute_placeholder_token` at
args=[T(8) int32 x3, T(128) int64], a shape the precompile had warmed (its
log lists num_tokens 8 x next_len 128), and the guard skipper disarmed the
stance for the rest of the run. The precompile runs from initialize_kv_cache
with grad enabled; serving calls the program under execute_model's no_grad,
and Dynamo guards the grad mode (a GLOBAL_STATE guard), so no precompiled
entry could ever hit. Shapes the warm-up batches also reach were recompiled
there under no_grad; the rest missed in serving.

Here Dynamo on CPU (a counting backend): the precompile with grad enabled
(as at init), then serving's calls under no_grad at every warmed shape:
0 new graphs. The program and its values are unchanged (bitwise)."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.runner import tpu_runner as T

K = 7
MAX_REQS = 16
TOKEN_PADS = [4, 8, 16, 24, 32, 64, 128]
REQ_PADS = [8, 16]


class _Counter:
    def __init__(self):
        self.graphs = 0

    def __call__(self, gm, example_inputs):
        self.graphs += 1
        return gm.forward


class _Runner(T.TPUModelRunner):
    _is_async_drafter = True


def _runner():
    r = object.__new__(_Runner)
    r.scheduler_config = SimpleNamespace(async_scheduling=True)
    r.speculative_config = SimpleNamespace(num_speculative_tokens=K)
    r.num_reqs_paddings = list(REQ_PADS)
    r.num_tokens_paddings = list(TOKEN_PADS)
    r.max_num_reqs = MAX_REQS
    r.device = torch.device("cpu")
    r._update_num_xla_graphs = lambda name: None
    return r


def _orig(fn):
    return getattr(fn, "_torchdynamo_orig_callable", fn)


@pytest.fixture
def counted(monkeypatch):
    torch._dynamo.reset()
    old = (
        torch._dynamo.config.cache_size_limit,
        torch._dynamo.config.accumulated_recompile_limit,
    )
    torch._dynamo.config.cache_size_limit = 1024
    torch._dynamo.config.accumulated_recompile_limit = 1024
    counter = _Counter()
    monkeypatch.setattr(T, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(
        T,
        "_substitute_placeholder_token",
        torch.compile(
            _orig(T._substitute_placeholder_token),
            backend=counter,
            fullgraph=True,
            dynamic=False,
        ),
    )
    try:
        yield counter
    finally:
        (
            torch._dynamo.config.cache_size_limit,
            torch._dynamo.config.accumulated_recompile_limit,
        ) = old
        torch._dynamo.reset()


def _serving_args(num_tokens, next_len, seed=0):
    """`_apply_async_token_substitution`'s call: int32 input ids and index
    tensors of the step's token bucket, the previous step's int64 tokens."""
    g = torch.Generator().manual_seed(seed + num_tokens + next_len)
    n = min(num_tokens, next_len) // 2
    input_ids = torch.randint(0, 1000, (num_tokens,), generator=g, dtype=torch.int32)
    real = torch.randperm(num_tokens, generator=g)[:n].to(torch.int32)
    rest = torch.tensor(
        sorted(set(range(num_tokens)) - set(real.tolist())), dtype=torch.int32
    )
    cur = torch.cat([real, rest])
    pre = torch.full((num_tokens,), -1, dtype=torch.int32)
    pre[:n] = torch.randperm(next_len, generator=g)[:n].to(torch.int32)
    next_tokens = torch.randint(0, 1000, (next_len,), generator=g, dtype=torch.int64)
    return input_ids, cur, pre, next_tokens


def _next_lens():
    return REQ_PADS + [MAX_REQS * (1 + K)]


def test_serving_under_no_grad_hits_the_precompiled_graphs(counted):
    """The precompile as at init (grad enabled), then serving's calls under
    no_grad at every warmed shape, the c16 miss (8, 128) included: 0 new
    graphs. Before the fix each one compiled again."""
    assert torch.is_grad_enabled()
    _runner()._precompile_substitute_placeholder_token()
    warmed = counted.graphs
    assert warmed == len(TOKEN_PADS) * len(_next_lens())
    with torch.no_grad():
        for num_tokens in TOKEN_PADS:
            for next_len in _next_lens():
                T._substitute_placeholder_token(*_serving_args(num_tokens, next_len))
    assert counted.graphs == warmed, (
        f"{counted.graphs - warmed} graphs compiled after the precompile"
    )


def test_precompile_leaves_the_grad_mode_alone(counted):
    _runner()._precompile_substitute_placeholder_token()
    assert torch.is_grad_enabled()


@pytest.mark.parametrize("num_tokens,next_len", [(8, 128), (8, 8), (128, 16)])
def test_substitution_values_are_unchanged(num_tokens, next_len):
    """The grad mode changes no value: the compiled program under no_grad
    equals the eager one with grad enabled, bit for bit."""
    torch._dynamo.reset()
    try:
        compiled = torch.compile(
            _orig(T._substitute_placeholder_token),
            backend="eager",
            fullgraph=True,
            dynamic=False,
        )
        args = _serving_args(num_tokens, next_len, seed=3)
        want = _orig(T._substitute_placeholder_token)(*(a.clone() for a in args))
        with torch.no_grad():
            got = compiled(*(a.clone() for a in args))
    finally:
        torch._dynamo.reset()
    assert got.dtype == want.dtype and torch.equal(got, want)
    assert not torch.equal(want, args[0])  # some slots were substituted
