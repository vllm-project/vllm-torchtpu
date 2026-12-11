# SPDX-License-Identifier: Apache-2.0
"""The unkeyed split-head verify: serving hits the graphs warm-up compiled.

c32 served run with TPU_SPEC_VERIFY_ROW_SPLIT_HEAD=1 and the keyed sampler
off: after the server was ready, `_random_rejection_sample_with_segment_impl`
(via `_split_verify_rows` -> `_verify_rows_block`) recompiled on every rank at
the decode buckets (target block rows, verify rows, padded requests) =
(4, 32, 8), (6, 48, 8), (12, 96, 16), (16, 128, 16), (20, 160, 32). The guard
that failed on the warmed entry of each shape: ``bonus_token_ids`` dtype,
expected Int (`_precompile_split_verify` warmed with int32 zeros), actual Long
(serving's bonus sample is an argmax, int64). The temperatures had the same
trap: warmed in the hidden-states dtype, served in the head's logits dtype.

Here: Dynamo on CPU (a counting backend) runs `_precompile_split_verify` at
the five decode buckets in every sampler variant, then `_sample_split_verify`
replays serving's calls at the same buckets: no new graph."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner import tpu_runner as T

TP = 8
V = 256
K = 7
ENV = {
    "TPU_SPEC_VERIFY_ROW_SPLIT_HEAD": "1",
    "TPU_SPEC_VERIFY_ROW_SPLIT": "1",
    "TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS": "32",
    "TPU_SAMPLER_KEYED_RNG": "0",
    "TPU_SAMPLER_KEYED_ROW_SPLIT": "0",
    "TPU_SPEC_VERIFY_ROW_SPLIT_BONUS": "0",
    "TPU_HOST_SAMPLING_PARAMS_REUSE": "1",
}
# (verify rows, padded requests): the c32 decode buckets that recompiled.
SERVING = ((32, 8), (48, 8), (96, 16), (128, 16), (160, 32))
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


def _gather_stub(x, dim=0):
    return torch.cat([x] * TP, dim=dim)


class _Counter:
    """A Dynamo backend that counts the graphs it is handed (one per new
    cache entry, i.e. per compile or recompile)."""

    def __init__(self):
        self.graphs = 0

    def __call__(self, gm, example_inputs):
        self.graphs += 1
        return gm.forward


@pytest.fixture
def dynamo(env):
    torch._dynamo.reset()
    old = (
        torch._dynamo.config.cache_size_limit,
        torch._dynamo.config.accumulated_recompile_limit,
    )
    torch._dynamo.config.cache_size_limit = 1024
    torch._dynamo.config.accumulated_recompile_limit = 1024
    counter = _Counter()
    env.setattr(pallas_all_reduce, "tp_all_gather", _gather_stub)
    env.setattr(
        rs,
        "_random_rejection_sample_with_segment",
        torch.compile(
            rs._random_rejection_sample_with_segment_impl,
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


def _eager(fn):
    return getattr(fn, "_torchdynamo_orig_callable", fn)


def _runner(n, variant, hidden_dtype=torch.bfloat16):
    temp, top_k, top_p = VARIANTS[variant]
    r = object.__new__(T.TPUModelRunner)
    r.rejection_sampler = rs.RejectionSampler.__new__(rs.RejectionSampler)
    r.rejection_sampler.verify_row_split = (torch.tensor([0], dtype=torch.int32), TP)
    r.rejection_sampler.synthetic_conditional_rates = None
    r.rejection_sampler.synthetic_mode = False
    r.speculative_config = SimpleNamespace(num_speculative_tokens=K)
    r._hidden_states_dtype = hidden_dtype
    r.device = torch.device("cpu")
    r.vocab_size = V
    r._sampling_params_reuse = None
    r._spec_glue_logged = set()
    r.model_config = SimpleNamespace(seed=0, get_hidden_size=lambda: 4)
    # The bonus sampler eagerly (serving compiles it on the TPU backend).
    r.sample_from_logits_func = _eager(T.TPUModelRunner.sample_from_logits).__get__(r)
    r.input_batch = SimpleNamespace(
        temperature_cpu_tensor=torch.full((n,), temp),
        top_k_cpu_tensor=torch.full((n,), top_k, dtype=torch.int32),
        top_p_cpu_tensor=torch.full((n,), top_p),
        no_top_k=top_k == 0,
        no_top_p=top_p >= 1.0,
    )
    return r


def _head(rows, reqs, dtype=torch.bfloat16, seed=0):
    """compute_verify_logits_split's unsplit-bonus outputs on rank 0: every
    bonus row (its own tensor) and a view of this rank's target block."""
    g = torch.Generator().manual_seed(seed)
    bonus = torch.randn(reqs, V, generator=g).to(dtype)
    recv = torch.randn(TP, rows // TP, V, generator=g).to(dtype)
    block = recv.permute(1, 0, 2).reshape(rows // TP, TP * V)[:, :V]
    return bonus, block


def _n(rows, reqs):
    """Live requests of a decode-only step in the (rows, reqs) bucket."""
    return min(reqs - 1, rows // (K + 1))


def _md(n, rows, reqs, seed=0):
    g = torch.Generator().manual_seed(seed)
    draft = torch.zeros(rows, dtype=torch.int32)
    draft[: n * K] = torch.randint(0, V, (n * K,), generator=g, dtype=torch.int32)
    seg = torch.full((rows,), n, dtype=torch.int64)
    seg[: n * K] = torch.arange(n).repeat_interleave(K)
    grp = torch.zeros(rows, dtype=torch.int32)
    grp[: n * K] = torch.arange(K, dtype=torch.int32).repeat(n)
    lengths = torch.zeros(reqs, dtype=torch.int32)
    lengths[:n] = K
    return SimpleNamespace(
        draft_token_ids=draft,
        draft_lengths=lengths,
        segment_ids=seg,
        group_indices=grp,
        target_logits_indices=torch.zeros(rows, dtype=torch.int32),
        bonus_logits_indices=torch.zeros(reqs, dtype=torch.int32),
    )


def _warm(r, rows, reqs, head, hidden_dtype=torch.bfloat16):
    """`_precompile_split_verify` at (rows, reqs) with the warm-up loop's
    own inputs (`_precompile_rejection_sampler`), the split head replaced by
    ``head``."""
    z = torch.zeros
    r.compute_verify_logits_split = lambda *a: head
    r._precompile_split_verify(
        rows,
        reqs,
        K,
        z(rows, dtype=torch.int32),
        z(rows, dtype=torch.int32),
        z(reqs, dtype=torch.int32),
        z(rows, dtype=torch.int64),
        z(rows, dtype=torch.int32),
        z(reqs, dtype=torch.int32),
        z(rows),
        z(rows, 1, dtype=hidden_dtype),
        z(rows, 1, dtype=torch.int32),
        z(rows, 1),
        z(rows, V),
    )


def _serve(r, rows, reqs, head, seed=0):
    n = _n(rows, reqs)
    return r._sample_split_verify(
        T._SplitVerifyLogits(*head), _md(n, rows, reqs, seed), 0, n, None
    )


@pytest.mark.parametrize("head_dtype", [torch.bfloat16, torch.float32])
def test_serving_tuples_hit_the_warmed_graphs(dynamo, head_dtype):
    """Warm-up at the five c32 decode buckets, then serving's split-block
    calls at those buckets in every sampler variant: 0 new Dynamo graphs.
    Before the fix every replay compiled a new graph (bonus int64 vs the
    warmed int32; with an f32 head also the temperatures' dtype)."""
    for rows, reqs in SERVING:
        _warm(_runner(_n(rows, reqs), "full"), rows, reqs, _head(rows, reqs, head_dtype))
    warmed = dynamo.graphs
    assert warmed > 0
    for rows, reqs in SERVING:
        for variant in sorted(VARIANTS):
            r = _runner(_n(rows, reqs), variant)
            _serve(r, rows, reqs, _head(rows, reqs, head_dtype, seed=1))
    assert dynamo.graphs == warmed, (
        f"{dynamo.graphs - warmed} graphs compiled after warm-up"
    )


def test_warmup_compiles_one_graph_per_variant(dynamo):
    """The fix adds no programs: one graph per (bucket, variant)."""
    rows, reqs = 96, 16
    _warm(_runner(_n(rows, reqs), "full"), rows, reqs, _head(rows, reqs))
    assert dynamo.graphs == 3  # full, no_topk_topp, top_p (no candidates)


def test_warmup_matches_serving_signature(env):
    """The precompile's rejection-sampler calls carry serving's dtypes:
    int64 bonus ids (an argmax), temperatures in the head's logits dtype."""
    rows, reqs = 48, 8
    calls = []

    class Rec:
        verify_row_split = (torch.tensor([0], dtype=torch.int32), TP)
        synthetic_mode = False

        def __call__(self, **kw):
            calls.append(kw)
            return torch.zeros(1)

    for head_dtype in (torch.bfloat16, torch.float32):
        calls.clear()
        r = _runner(_n(rows, reqs), "top_p")
        r.rejection_sampler = Rec()
        _warm(r, rows, reqs, _head(rows, reqs, head_dtype))
        warm = [(c["bonus_token_ids"].dtype, c["temperatures"].dtype) for c in calls]
        calls.clear()
        _serve(r, rows, reqs, _head(rows, reqs, head_dtype))
        served = (calls[0]["bonus_token_ids"].dtype, calls[0]["temperatures"].dtype)
        assert served == (torch.int64, head_dtype)
        assert served in warm


@pytest.mark.parametrize("rows,reqs", SERVING)
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_bonus_dtype_is_bitwise_neutral(env, rows, reqs, variant):
    """Old warm-up (int32 bonus) vs new (int64): the program casts the bonus
    ids to int32, so the selected tokens are bit for bit the same, and equal
    the eager program's."""
    env.setattr(pallas_all_reduce, "tp_all_gather", _gather_stub)
    n = _n(rows, reqs)
    temp, top_k, top_p = VARIANTS[variant]
    r = _runner(n, variant)
    bonus_logits, block = _head(rows, reqs, seed=5)
    md = _md(n, rows, reqs, seed=5)
    temps, ks, ps = r._padded_sampling_params(0, n, reqs, block.dtype, "cpu")
    g = torch.Generator().manual_seed(9)
    bonus = torch.randint(0, V, (reqs,), generator=g)
    args = dict(
        draft_token_ids=md.draft_token_ids,
        target_logits=block,
        num_draft_tokens=md.draft_lengths,
        segment_ids=md.segment_ids,
        group_indices=md.group_indices,
        max_draft_tokens=K,
        temperatures=temps[md.segment_ids],
        top_k=ks[md.segment_ids],
        top_p=ps[md.segment_ids],
        accept_u=torch.rand(rows, generator=g),
        recover_u=torch.rand(rows, V, generator=g),
        synthetic_conditional_rates=None,
        synthetic_mode=False,
        topk_candidates=0,
        apply_topk_topp=r._sampler_applies_topk_topp(),
        draft_probs=None,
        apply_top_k=r._sampler_applies_top_k(),
        row_split_rank=r.rejection_sampler.verify_row_split[0],
        row_split_tp=TP,
    )
    impl = rs._random_rejection_sample_with_segment_impl
    compiled = torch.compile(impl, backend="eager", fullgraph=True, dynamic=False)
    try:
        old = compiled(bonus_token_ids=bonus.to(torch.int32), **args)
        new = compiled(bonus_token_ids=bonus.to(torch.int64), **args)
        eager = impl(bonus_token_ids=bonus.to(torch.int64), **args)
    finally:
        torch._dynamo.reset()
    assert torch.equal(old, new)
    assert torch.equal(new, eager)
