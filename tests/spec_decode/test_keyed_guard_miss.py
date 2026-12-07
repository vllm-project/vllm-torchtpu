# SPDX-License-Identifier: Apache-2.0
"""The split-head keyed verify under TPU_HOST_SKIP_GUARD_EVAL_AFTER_STEPS.

c16 perf crash: after the stance armed, a decode-only step of 9 requests x 8
rows (72 tokens, the (80, 16) verify bucket) missed every cache entry of
`random_rejection_sample_keyed` and the engine died ("Recompilation triggered
with skip_guard_eval_unsafe stance"). The precompile and serving build the
same arguments for that shape (checked here for every decode-only count and
sampler variant), so the miss comes from what Dynamo guards beyond the
arguments, e.g. the global state, which is a guard the stance still checks.

Here: a miss under the armed stance recompiles the graph with the same values
instead of raising, and the precompile takes the head's own bonus rows and
serving's temperature dtype."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner import host_path
from vllm_torchtpu.runner import tpu_runner as T

TP = 8
V = 256
ENV = {
    "TPU_SPEC_VERIFY_ROW_SPLIT_HEAD": "1",
    "TPU_SAMPLER_KEYED_RNG": "1",
    "TPU_SAMPLER_KEYED_ROW_SPLIT": "1",
    "TPU_SPEC_VERIFY_ROW_SPLIT_BONUS": "1",
    "TPU_SPEC_VERIFY_ROW_SPLIT": "1",
    "TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS": "32",
    "TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER": "1",
    "TPU_HOST_SAMPLING_PARAMS_REUSE": "1",
}
PADS = (4, 8, 16, 24, 32, 40, 48, 64, 80, 96, 128)
# (temperature, top_k, top_p) per request: the three sampler variants.
VARIANTS = {
    "no_topk_topp": (0.7, 0, 1.0),
    "full": (0.7, 20, 0.95),
    "top_p": (1.0, 0, 0.95),
}


@pytest.fixture
def env(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(T, "synchronize_tensors", lambda *a, **k: None)
    yield monkeypatch


def _runner(n, variant, hidden_dtype=torch.bfloat16):
    temp, top_k, top_p = VARIANTS[variant]
    r = object.__new__(T.TPUModelRunner)
    r.rejection_sampler = rs.RejectionSampler.__new__(rs.RejectionSampler)
    r.rejection_sampler.verify_row_split = (torch.tensor([0], dtype=torch.int32), TP)
    r.rejection_sampler.synthetic_conditional_rates = torch.full((7,), 0.5)
    r.rejection_sampler.synthetic_mode = True
    r.speculative_config = SimpleNamespace(num_speculative_tokens=7)
    r._hidden_states_dtype = hidden_dtype
    r.device = torch.device("cpu")
    r.vocab_size = V
    r._sampling_params_reuse = None
    r._synthetic_rng_counter = None
    r._spec_glue_logged = set()
    r.model_config = SimpleNamespace(seed=0)
    r.input_batch = SimpleNamespace(
        temperature_cpu_tensor=torch.full((n,), temp),
        top_k_cpu_tensor=torch.full((n,), top_k, dtype=torch.int32),
        top_p_cpu_tensor=torch.full((n,), top_p),
        no_top_k=top_k == 0,
        no_top_p=top_p >= 1.0,
    )
    return r


def _shape(n):
    """(verify rows, padded requests) of a decode-only step of n requests."""
    rows = next(p for p in PADS if p >= n * 8)
    return rows, T._get_padded_num_reqs_with_upper_limit(n, 16)


def _head(rows, reqs, dtype=torch.bfloat16, seed=0):
    """compute_verify_logits_split's split-bonus outputs on rank 0: views of
    one block, the bonus rows after the target rows."""
    pt, pb = rows // TP, reqs // TP
    g = torch.Generator().manual_seed(seed)
    block = torch.randn(pt + pb, V, generator=g).to(dtype)
    return block[pt:], block[:pt]


def _md(n, rows, reqs):
    draft = torch.zeros(rows, dtype=torch.int32)
    draft[: n * 7] = torch.arange(n * 7, dtype=torch.int32) % V
    seg = torch.full((rows,), n, dtype=torch.int64)
    seg[: n * 7] = torch.arange(n).repeat_interleave(7)
    grp = torch.zeros(rows, dtype=torch.int32)
    grp[: n * 7] = torch.arange(7, dtype=torch.int32).repeat(n)
    lengths = torch.zeros(reqs, dtype=torch.int32)
    lengths[:n] = 7
    return SimpleNamespace(
        draft_token_ids=draft,
        draft_lengths=lengths,
        segment_ids=seg,
        group_indices=grp,
        target_logits_indices=torch.zeros(rows, dtype=torch.int32),
        bonus_logits_indices=torch.zeros(reqs, dtype=torch.int32),
    )


def _warm(r, rows, reqs, head):
    """`_precompile_split_verify` at (rows, reqs), the split head replaced by
    ``head`` (its rank-0 outputs)."""
    z = torch.zeros
    r.model_config = SimpleNamespace(seed=0, get_hidden_size=lambda: 4)
    r.compute_verify_logits_split = lambda *a: head
    r._precompile_split_verify(
        rows,
        reqs,
        7,
        z(rows, dtype=torch.int32),
        z(rows, dtype=torch.int32),
        z(reqs, dtype=torch.int32),
        z(rows, dtype=torch.int64),
        z(rows, dtype=torch.int32),
        z(reqs, dtype=torch.int32),
        z(rows),
        z(rows, 1),
        z(rows, 1, dtype=torch.int32),
        z(rows, 1),
        z(rows, V),
    )


def _sig(a):
    if isinstance(a, torch.Tensor):
        return ("T", tuple(a.shape), a.stride(), a.dtype)
    return ("V", a)


class _Recorder:
    """Stands in for random_rejection_sample_keyed: records each call's
    static signature (what a dynamic=False graph is keyed on)."""

    def __init__(self):
        self.calls = []
        self.args = []

    def __call__(self, *args):
        self.calls.append(tuple(_sig(a) for a in args))
        self.args.append(args)
        return torch.zeros(1), args[10]


@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("n", range(4, 17))
def test_split_keyed_signature_is_warmed(env, n, variant):
    """Every decode-only count of 4..16 requests (the crash: 9 x 8 = 72
    tokens, the (80, 16) bucket) and every sampler variant: serving's keyed
    call has the signature of one of the precompile's calls."""
    rows, reqs = _shape(n)
    r = _runner(n, variant)
    if not r._verify_rows_split(rows) or not r._verify_bonus_split(reqs):
        pytest.skip("not a split-head shape")
    rec = _Recorder()
    env.setattr(T, "random_rejection_sample_keyed", rec)
    _warm(r, rows, reqs, _head(rows, reqs))
    warmed = set(rec.calls)
    rec.calls.clear()
    r._sample_split_verify(
        T._SplitVerifyLogits(*_head(rows, reqs)), _md(n, rows, reqs), 0, n, None
    )
    assert rec.calls[0] in warmed


def test_keyed_warmup_takes_serving_temperature_dtype(env):
    """A head whose logits dtype is not the hidden states' (an f32 head on
    a bf16 model): the precompile's temperatures follow the bonus logits as
    serving's do, else every warmed graph is keyed on the other dtype."""
    n = 9
    rows, reqs = _shape(n)
    r = _runner(n, "top_p", hidden_dtype=torch.bfloat16)
    rec = _Recorder()
    env.setattr(T, "random_rejection_sample_keyed", rec)
    _warm(r, rows, reqs, _head(rows, reqs, dtype=torch.float32))
    warm_temps = {c[7] for c in rec.calls}
    rec.calls.clear()
    r._sample_split_verify(
        T._SplitVerifyLogits(*_head(rows, reqs, dtype=torch.float32)),
        _md(n, rows, reqs),
        0,
        n,
        None,
    )
    assert rec.calls[0][7][3] is torch.float32
    assert rec.calls[0][7] in warm_temps


def test_keyed_warmup_uses_the_heads_bonus_rows(env):
    """`_precompile_split_verify` warms the keyed program on the head's own
    bonus block (a view of the head's output, like serving's), not on a
    fresh tensor."""
    n = 9
    rows, reqs = _shape(n)
    r = _runner(n, "full")
    rec = _Recorder()
    env.setattr(T, "random_rejection_sample_keyed", rec)
    head = _head(rows, reqs)
    _warm(r, rows, reqs, head)
    assert len(rec.args) == 3
    assert all(args[2] is head[0] for args in rec.args)


def _compiled_keyed():
    return torch.compile(
        rs._random_rejection_sample_keyed_impl,
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )


def _gather_stub(x, dim=0):
    return torch.cat([x] * TP, dim=dim)


@pytest.fixture
def dynamo(env):
    torch._dynamo.reset()
    old = (
        torch._dynamo.config.cache_size_limit,
        torch._dynamo.config.accumulated_recompile_limit,
    )
    torch._dynamo.config.cache_size_limit = 1024
    torch._dynamo.config.accumulated_recompile_limit = 1024
    env.setattr(pallas_all_reduce, "tp_all_gather", _gather_stub)
    env.setattr(T, "random_rejection_sample_keyed", _compiled_keyed())
    try:
        yield
    finally:
        torch.compiler.set_stance("default", skip_guard_eval_unsafe=False)
        (
            torch._dynamo.config.cache_size_limit,
            torch._dynamo.config.accumulated_recompile_limit,
        ) = old
        torch._dynamo.reset()


def _armed_skipper():
    skipper = host_path.GuardEvalSkipper(1)
    torch.compiler.set_stance("default", skip_guard_eval_unsafe=True)
    skipper.armed = True
    return skipper


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_crash_shape_hits_the_warmed_graph_under_the_stance(dynamo, variant):
    """Dynamo on CPU: the precompile's three variants at (80, 16), then the
    armed stance, then serving's 9 x 8 decode-only step in each variant,
    under the same global state: a cache hit, no miss."""
    n = 9
    rows, reqs = _shape(n)
    for v in sorted(VARIANTS):
        _warm(_runner(n, v), rows, reqs, _head(rows, reqs))
    r = _runner(n, variant)
    r._guard_eval_skipper = _armed_skipper()
    r._sample_split_verify(
        T._SplitVerifyLogits(*_head(rows, reqs)), _md(n, rows, reqs), 0, n, None
    )
    assert r._guard_eval_skipper.armed  # no miss, nothing disarmed


def test_guard_miss_compiles_instead_of_killing_the_engine(dynamo):
    """The c16 crash on CPU: the graphs warmed under one global state (here
    no_grad), the stance armed, then serving's 9 x 8 step under another. On
    eca363d8f510 the miss raised and killed the engine; now the stance is
    disarmed and the same call compiles, with the tokens and the counter of
    the eager program."""
    n = 9
    rows, reqs = _shape(n)
    with torch.no_grad():
        for v in sorted(VARIANTS):
            _warm(_runner(n, v), rows, reqs, _head(rows, reqs))
    r = _runner(n, "top_p")
    skipper = r._guard_eval_skipper = _armed_skipper()
    head = _head(rows, reqs, seed=3)
    md = _md(n, rows, reqs)
    counter0 = r._get_synthetic_rng_counter().clone()
    out = r._sample_split_verify(T._SplitVerifyLogits(*head), md, 0, n, None)
    assert not skipper.armed
    assert int(r._synthetic_rng_counter) == int(counter0) + 1
    # The eager program on the same arguments.
    temps, top_k, top_p = r._padded_sampling_params(0, n, reqs, head[0].dtype, "cpu")
    expected, _ = rs._random_rejection_sample_keyed_impl(
        md.draft_token_ids,
        head[1],
        head[0],
        md.draft_lengths,
        md.segment_ids,
        md.group_indices,
        7,
        temps,
        top_k,
        top_p,
        counter0,
        r.rejection_sampler.synthetic_conditional_rates,
        True,
        0,
        r._sampler_applies_topk_topp(),
        r._sampler_applies_top_k(),
        *r.rejection_sampler.verify_row_split,
    )
    assert torch.equal(out, expected)


def test_guard_miss_unarmed_still_raises():
    """Without the armed stance the error is not a stance miss: it
    propagates unchanged."""
    skipper = host_path.GuardEvalSkipper(1)

    def fn():
        raise RuntimeError(host_path.SKIP_GUARD_MISS)

    with pytest.raises(RuntimeError):
        skipper.call("fn", fn)


def test_other_errors_propagate_when_armed():
    skipper = host_path.GuardEvalSkipper(1)
    skipper.armed = True
    calls = []

    def fn():
        calls.append(1)
        raise RuntimeError("some other failure")

    with pytest.raises(RuntimeError, match="some other failure"):
        skipper.call("fn", fn)
    assert calls == [1] and skipper.armed
    skipper.armed = False


def test_describe_call_names_what_dynamo_guards():
    text = host_path.describe_call(
        (torch.zeros(2, 3, dtype=torch.bfloat16), 7, True, None, object())
    )
    assert "T(2, 3)/(3, 1)/torch.bfloat16" in text
    assert "7" in text and "True" in text and "None" in text
    assert "grad=" in text and "threads=" in text and "inference_mode=" in text


def test_split_head_call_is_guarded(env):
    """`_verify_split_logits` runs the split head through the same guard
    (the first c16 crash was a head miss)."""
    r = _runner(9, "full")
    seen = []

    class Skipper:
        def call(self, name, fn, *args):
            seen.append(name)
            return fn(*args)

    r._guard_eval_skipper = Skipper()
    rows, reqs = _shape(9)
    r.compute_verify_logits_split = lambda *a: _head(rows, reqs)
    md = _md(9, rows, reqs)
    r._verify_split_logits(torch.zeros(rows, 4), md.target_logits_indices, md)
    assert seen == ["compute_verify_logits_split"]

