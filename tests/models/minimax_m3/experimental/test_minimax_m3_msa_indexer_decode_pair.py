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
"""indexer_decode_opt item ``pair`` (two work items per grid step, the
4-chunk bodies of two items as one region with both page waits first): the
decode block_scores tiles give the same bits as without it (Pallas interpret
mode), on 128- and 256-page groups; and mutants of the pair path (another
item's slot or queries, a dropped item) are caught."""

import functools
import importlib
import inspect
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa,
    msa_fp4,
    msa_indexer,
)

S, D = 128, 128

# The decode items pair builds on (256-page groups) and the same on the
# default 128-page groups.
ST = "noclamp,defer,lanes,ds,spread,pages256,unpair,pp3,oneclass,vout,nb,cs34568"
ST128 = "noclamp,defer,lanes,ds,spread,unpair,pp3,oneclass,vout,nb,cs34568"


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


def _case(seed, ctx, max_num_seqs, pages_per_seq):
    rng = np.random.default_rng(seed)
    num = len(ctx)
    pool = max_num_seqs * pages_per_seq + 8
    bt = rng.permutation(pool)[: max_num_seqs * pages_per_seq].astype(np.int32)
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[:num] = ctx
    cu = np.zeros(max_num_seqs + 1, np.int32)
    cu[1 : num + 1] = np.cumsum([8] * num)
    cu[num + 1 :] = cu[num]
    key = jax.random.PRNGKey(seed)
    nib = jax.random.randint(key, (pool, S, D), 0, 16, jnp.int32).astype(jnp.uint8)
    scl = jax.random.uniform(
        jax.random.fold_in(key, 1), (pool, D), jnp.float32, 0.01, 0.03
    )
    cache = msa_fp4.pack_rows(nib, scl)
    q = jax.random.normal(jax.random.fold_in(key, 2), (int(cu[num]), 1, D), jnp.float32)
    args = (
        q.astype(jnp.bfloat16),
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(bt),
        jnp.asarray(cu),
        jnp.asarray(num, jnp.int32),
    )
    return args, cu


def _run(monkeypatch, spec, args, module=msa_indexer, lower=False):
    model_plan.pin_value("indexer_decode_opt", spec, monkeypatch)
    jax.clear_caches()
    opts = msa.block_score_options(1)
    f = jax.jit(
        functools.partial(
            module.block_scores.__wrapped__, interpret=True, fp8_q=False, **opts
        )
    )
    if lower:
        return f.lower(*args).as_text()
    return np.asarray(f(*args), np.float32)


def _valid(out, cu, ctx):
    return [out[cu[i] : cu[i + 1], 0, : -(-int(c) // S)] for i, c in enumerate(ctx)]


def _same(a, b):
    for x, y in zip(a, b):
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(y, x)


# 97-128 pages: a 4-chunk body on both group widths (joint pairs); 90 pages:
# 3 chunks (the per-item path); 200 / 300 pages: two groups of 128 (a 4-chunk
# group, then a 3-chunk body) or one 256-page group of 7 chunks (an ahead
# group past the joint bound); an odd number of work items leaves a last
# step of one item.
PAIR_CTX = [
    [128 * 100, 128 * 120 + 5, 128 * 97 + 1, 128 * 128, 128 * 110, 128 * 125],
    [128 * 100, 128 * 120 + 5, 128 * 97 + 1, 128 * 128, 128 * 110],
    [128 * 100, 128 * 90 + 3, 128 * 120, 128 * 200, 128 * 125, 128 * 33 + 1],
    [128 * 300 + 7, 128 * 101, 128 * 126, 128 * 64, 128 * 99, 128 * 127, 128 * 112],
    [128 * 105],
]


@pytest.mark.parametrize("extra", [",pair", ",pair345"])
@pytest.mark.parametrize("ctx", PAIR_CTX)
def test_decode_opt_pair_same_bits(monkeypatch, extra, ctx):
    args, cu = _case(7, ctx, 8, 512)
    base = _valid(_run(monkeypatch, ST, args), cu, ctx)
    _same(base, _valid(_run(monkeypatch, ST + extra, args), cu, ctx))


@pytest.mark.parametrize("ctx", PAIR_CTX[1:4])
def test_decode_opt_pair_with_even_half_same_bits(monkeypatch, ctx):
    # The full -ixp spec (pmin384 keeps these small calls on 128-page
    # groups, pairt768 is dropped so they pair) next to `even` and `half`.
    args, cu = _case(7, ctx, 8, 512)
    base = _valid(_run(monkeypatch, "", args), cu, ctx)
    spec = ST + ",pair345,even,half"
    _same(base, _valid(_run(monkeypatch, spec, args), cu, ctx))
    _same(base, _valid(_run(monkeypatch, ST + ",pmin384,pair345", args), cu, ctx))


@pytest.mark.parametrize("ctx", PAIR_CTX[2:4])
def test_decode_opt_pair_128_page_groups_same_bits(monkeypatch, ctx):
    args, cu = _case(7, ctx, 8, 512)
    base = _valid(_run(monkeypatch, ST128, args), cu, ctx)
    _same(base, _valid(_run(monkeypatch, ST128 + ",pair345", args), cu, ctx))


def test_decode_opt_pair_reaches_kernel(monkeypatch):
    args, _ = _case(7, PAIR_CTX[0], 8, 512)
    assert _run(monkeypatch, ST + ",pair", args, lower=True) != _run(
        monkeypatch, ST, args, lower=True
    )
    model_plan.pin_value("indexer_decode_opt", ST + ",pair", monkeypatch)
    assert msa_indexer.decode_opt().pair == (4,)
    model_plan.pin_value("indexer_decode_opt", ST + ",pair543", monkeypatch)
    assert msa_indexer.decode_opt().pair == (3, 4, 5)


def test_decode_opt_pair_min_rows(monkeypatch):
    # pairt<N>: steps below N rows keep the one-item program, others pair.
    args, _ = _case(7, PAIR_CTX[0], 8, 512)
    one = _run(monkeypatch, ST, args, lower=True)
    two = _run(monkeypatch, ST + ",pair345", args, lower=True)
    assert _run(monkeypatch, ST + ",pair345,pairt1048576", args, lower=True) == one
    assert _run(monkeypatch, ST + ",pair345,pairt1", args, lower=True) == two
    model_plan.pin_value("indexer_decode_opt", ST + ",pair345,pairt768", monkeypatch)
    assert msa_indexer.decode_opt().pair_min_rows == 768


def test_decode_opt_pair_needs_defer(monkeypatch):
    # Without defer / vout / nb the item is not taken: same program.
    args, _ = _case(7, PAIR_CTX[0], 8, 512)
    spec = "noclamp,lanes,ds,spread,pages256,nb,cs34568"
    assert _run(monkeypatch, spec + ",pair", args, lower=True) == _run(
        monkeypatch, spec, args, lower=True
    )


def _mutant(old, new):
    """msa_indexer with `old` replaced by `new` in its source (once)."""
    src = inspect.getsource(msa_indexer)
    assert src.count(old) == 1, old
    mod = types.ModuleType(msa_indexer.__name__ + "_mutant")
    mod.__package__ = msa_indexer.__package__
    mod.__file__ = msa_indexer.__file__
    exec(compile(src.replace(old, new), msa_indexer.__file__, "exec"), mod.__dict__)
    importlib.invalidate_caches()
    return mod


@pytest.mark.parametrize(
    "old,new",
    [
        # The second body scores the first item's pages.
        (
            "body_b(slot_b, n, (0, bound * chunk), wait=False)",
            "body_b(slot_a, n, (0, bound * chunk), wait=False)",
        ),
        # Both items read the first item's queries.
        (
            "row = tile_seq_ref[work_ref[v] >> _TILE_SHIFT] >> _ROW_SHIFT",
            "row = tile_seq_ref[work_ref[v - v % 2] >> _TILE_SHIFT] >> _ROW_SHIFT",
        ),
        # A step off the joint path runs only its first item.
        (
            "        jax.lax.fori_loop(0, n_here, one, 0)\n",
            "        jax.lax.fori_loop(0, 1, one, 0)\n",
        ),
    ],
)
def test_decode_opt_pair_mutants_caught(monkeypatch, old, new):
    ctx = PAIR_CTX[2]
    args, cu = _case(7, ctx, 8, 512)
    base = _valid(_run(monkeypatch, ST, args), cu, ctx)
    got = _valid(
        _run(monkeypatch, ST + ",pair345", args, module=_mutant(old, new)), cu, ctx
    )
    assert any(not np.array_equal(b, g) for b, g in zip(base, got))
