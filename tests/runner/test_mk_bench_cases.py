# SPDX-License-Identifier: Apache-2.0
"""Decode cases with per-request contexts: the context list, the nested
prompts and the prompts file the capture writes."""

import io
import itertools

import numpy as np
import pytest

from vllm_torchtpu.runner import mk_bench


def _counter():
    """A tokens(n) whose draws are distinct and record their sizes."""
    it = itertools.count(10_000)
    sizes = []

    def tokens(n):
        sizes.append(n)
        return [next(it) for _ in range(n)]

    tokens.sizes = sizes
    return tokens


def test_parse_ctx_list():
    assert mk_bench.parse_ctx_list("798713/40454/131073", 3) == [798713, 40454, 131073]
    with pytest.raises(ValueError):
        mk_bench.parse_ctx_list("100/200", 3)
    with pytest.raises(ValueError):
        mk_bench.parse_ctx_list("100/0/5", 3)


def test_nested_prompts_lengths_and_shared_parts():
    suffix = 4096
    ctxs = [798713, 712012, 40454, 4096, 3000, 131073]
    master = list(range(max(ctxs) - suffix))
    tokens = _counter()
    prompts, shared = mk_bench.nested_prompts(ctxs, suffix, master, tokens)
    assert [len(p) for p in prompts] == ctxs
    assert shared == [max(0, c - suffix) for c in ctxs]
    for p, n in zip(prompts, shared):
        assert p[:n] == master[:n]
        # the request's own tokens are fresh draws, none from the master
        assert all(t >= 10_000 for t in p[n:])
    # one draw a request, in request order, of its own length
    assert tokens.sizes == [c - n for c, n in zip(ctxs, shared)]
    own = [tuple(p[n:]) for p, n in zip(prompts, shared)]
    assert len(set(own)) == len(own)


def test_nested_prompts_block_hits():
    """Every full block inside a request's shared part equals the master's block
    at the same position, so a prefill of the master leaves those blocks in the
    prefix cache for every request."""
    block, suffix = 1024, 4096
    ctxs = [70_000, 9_000, 33_333]
    master = list(range(max(ctxs) - suffix))
    prompts, shared = mk_bench.nested_prompts(ctxs, suffix, master, _counter())
    for p, n in zip(prompts, shared):
        for b in range(n // block):
            assert p[b * block : (b + 1) * block] == master[b * block : (b + 1) * block]


def test_nested_prompts_one_context_is_the_shared_prefix_form():
    suffix, ctx, reqs = 16, 100, 4
    master = list(range(ctx - suffix))
    prompts, shared = mk_bench.nested_prompts([ctx] * reqs, suffix, master, _counter())
    assert shared == [ctx - suffix] * reqs
    assert all(p[: ctx - suffix] == master and len(p) == ctx for p in prompts)


def _load(data):
    with np.load(io.BytesIO(data)) as z:
        return {k: z[k] for k in z.files}


def test_prompts_npz_equal_own_lengths():
    prefix = list(range(50))
    own = [[1, 2, 3], [4, 5, 6]]
    out = {"a": [7, 8], "b": [9]}
    z = _load(mk_bench.prompts_npz(prefix, own, [50, 20], ["a", "b"], out))
    assert z["prefix"].tolist() == prefix
    assert z["suffix"].tolist() == own
    assert z["prefix_len"].tolist() == [50, 20]
    assert z["req_ids"].tolist() == ["a", "b"]
    assert z["out_len"].tolist() == [2, 1]
    assert z["out_tokens"].tolist() == [7, 8, 9]
    assert "suffix_len" not in z


def test_prompts_npz_unequal_own_lengths():
    own = [[1, 2, 3], [4]]
    z = _load(mk_bench.prompts_npz([5, 6], own, [2, 0], ["a", "b"], {}))
    assert z["suffix"].tolist() == [1, 2, 3, 4]
    assert z["suffix_len"].tolist() == [3, 1]
    assert z["out_tokens"].size == 0
