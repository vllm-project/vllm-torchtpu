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
"""Candidate verify sampling against the full-vocabulary torch sampler.

Both paths get the same uniform per (row, token): the candidate path reads the
full-vocabulary draws at its merged candidates' ids, and the in-program
fallback gets them in place of ``full_vocab_uniforms``. The vocab-parallel
ranks are emulated with ``jax.vmap`` over a named axis; ``verify_gathered``
runs as one rank does on the gathered logits. Bonus tokens and the rejection
sampler's output must match bitwise, at both candidate widths. torch on CPU
sums bfloat16 in float32, so the program gets that sum here; the TPU tests
compare its own sum, torch_tpu's, with the served sampler.
"""

import collections
import contextlib
import functools
import logging
import types
from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.layers.adapter.sample.distributed_sampling import (
    CANDIDATES_PER_SHARD,
    MAX_DISTRIBUTED_TOPK,
)
from vllm_torchtpu.layers.core import candidate_sampling as cs
from vllm_torchtpu.runner import min_tokens
from vllm_torchtpu.runner.candidate_sampling import (
    CANDIDATE_WIDTHS,
    NARROW_CANDIDATES,
)
from vllm_torchtpu.runner.model_adapters import ModelHooks

K = 3
# The widest candidate width: the narrowest vocab shard the path admits is 128
# chunks of 16 columns, which every width's selection takes.
KC = CANDIDATES_PER_SHARD
MIN_SHARD = 16 * KC
# Candidates per shard of each program, narrow then wide.
KCS = [kc for kc, _ in CANDIDATE_WIDTHS]


def _eager(fn):
    return getattr(fn, "_torchdynamo_orig_callable", fn)


def _staging_state():
    """The runner state that `stage_h2d_upload` uses for the min_tokens stop
    table."""
    return dict(
        device=torch.device("cpu"),
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
    )


def _reference_bonus(logits, temps, u, top_k, top_p):
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    runner = types.SimpleNamespace(
        _apply_temperature=functools.partial(TPUModelRunner._apply_temperature, None)
    )
    out = _eager(TPUModelRunner.sample_from_logits)(
        runner, logits, temps, u, top_k, top_p, all_greedy=False
    )
    return out.view(-1)


def _to_jax(t):
    if t.dtype == torch.bfloat16:
        return jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)
    return jnp.asarray(t.numpy())


_PROGRAM_SUM = cs._sum


def _torch_cpu_sum(x, axis=-1):
    """``torch.sum`` on CPU: bfloat16 accumulated in float32, rounded once.
    The program sums bfloat16 in bfloat16, as torch_tpu does, so on CPU a
    top-p mass within a bfloat16 step of p could round to the other side of
    it than the reference's."""
    if x.dtype != jnp.bfloat16:
        return _PROGRAM_SUM(x, axis)
    return jnp.sum(x.astype(jnp.float32), axis=axis).astype(jnp.bfloat16)


def test_cpu_sum_stand_in_is_torch_sum():
    """On a bonus row's top 9 probabilities whose float32 mass (0.7981) is
    below top_p 0.8 once rounded, `_torch_cpu_sum` gives torch's sum."""
    probs = torch.tensor(
        [0.3203125, 0.11083984375, 0.076171875, 0.059326171875, 0.059326171875]
        + [0.05224609375, 0.040771484375, 0.040771484375, 0.038330078125],
        dtype=torch.bfloat16,
    )
    want = probs.sum()
    assert float(want) == 0.796875
    got = _torch_cpu_sum(_to_jax(probs))
    assert got.dtype == jnp.bfloat16 and float(got) == float(want)


@functools.partial(jax.jit, static_argnums=2)
def _merged_candidates(shard_rows, bounds, kc):
    """The program's merged candidates (vals, ids) [rows, kc] of shard_rows
    [tp, rows, shard]: each rank's ``shard_candidates``, rank-major, merged."""
    select = jax.vmap(lambda x, b: cs.shard_candidates(x, b, kc)[1:3])
    vals, ids = select(shard_rows, bounds)
    rows = shard_rows.shape[1]
    return cs.merge_candidates(
        vals.transpose(1, 0, 2).reshape(rows, -1),
        ids.transpose(1, 0, 2).reshape(rows, -1),
        kc,
    )


def _merged_ids(shard_rows, bounds, kc):
    ids = np.asarray(_merged_candidates(shard_rows, bounds, kc)[1])
    return torch.from_numpy(ids.astype(np.int64))


def _case(
    seed,
    *,
    kc=KC,
    tp=4,
    shard=MIN_SHARD,
    num_reqs=6,
    temp=0.7,
    top_k=20,
    top_p=0.8,
    greedy_frac=0.0,
    ties=0,
    tie_shards=1,
    tie_rows=None,
    synthetic=False,
    force_full=False,
    bonus_u_dtype=torch.float32,
    vocab_pad=0,
    gathered=False,
    stop=False,
    peak=None,
):
    """The reference outputs, then the program's at ``kc`` candidates per
    shard: ``verify_local`` on the emulated ranks, or ``verify_gathered`` on
    the whole rows (``gathered``).
    The last ``vocab_pad`` columns of the last shard are vocabulary padding.
    ``ties`` logits tie just below the largest, split over the first
    ``tie_shards`` shards, in the rows ``tie_rows`` (default: every row).
    ``stop``: both run on the logits min_tokens masks,
    after the drafts are drawn. ``peak`` = (d, m): every row's largest logit,
    then m logits d below it."""
    rng = np.random.default_rng(seed)
    vocab = tp * shard - vocab_pad
    rows = num_reqs * (K + 1) + 2  # padded logits length
    logits = torch.from_numpy(
        (rng.normal(size=(rows, vocab)) * 3).astype(np.float32)
    ).to(torch.bfloat16)
    if ties:
        tie = float(logits.max()) - 0.5
        tied = slice(None) if tie_rows is None else list(tie_rows)
        for s in range(tie_shards):
            logits[tied, s * shard : s * shard + ties // tie_shards] = tie
    if peak is not None:
        d, m = peak
        logits[:, 0] = 20.0
        logits[:, 1 : 1 + m] = 20.0 - d
    bonus_idx = torch.arange(num_reqs, dtype=torch.int32) * (K + 1) + K
    target_idx = torch.arange(rows, dtype=torch.int32)
    draft = torch.from_numpy(rng.integers(0, vocab, rows).astype(np.int32))
    greedy_ids = logits.argmax(-1).to(torch.int32)
    draft = torch.where(torch.from_numpy(rng.random(rows) < 0.5), greedy_ids, draft)
    draft[-1] = -1
    if stop:
        # On the verify rows (K + 1 per request, the bonus last): request 0
        # below min_tokens at every row, its bonus included, request 1 at its
        # first two draft positions only, its last draft and its bonus past
        # it. Stop ids: the request's row maxima, which half the drafts copy,
        # and the last token.
        state = {}
        for r, n in ((0, K + 1), (1, 2)):
            maxima = greedy_ids[r * (K + 1) : (r + 1) * (K + 1)].tolist()
            state[r] = (n, 0, tuple(sorted({*maxima, vocab - 1})), False)
        verify_rows = min_tokens.verify_logits_rows(state, 0, [K] * num_reqs)
        table = min_tokens.build_stop_table(state, verify_rows, rows)
        assert table is not None
        with torch.compiler.set_stance("force_eager"):
            logits = min_tokens.apply_stop_table(
                types.SimpleNamespace(**_staging_state()), logits, *table
            )
        masked_rows = torch.isneginf(logits).any(-1).nonzero().view(-1).tolist()
        assert masked_rows == [*range(K + 1), K + 1, K + 2]
    temps = torch.full((num_reqs, 1), temp, dtype=torch.bfloat16)
    temps[torch.from_numpy(rng.random(num_reqs) < greedy_frac)] = 0.0
    top_k_r = torch.full((num_reqs, 1), top_k, dtype=torch.int32)
    top_p_r = torch.full((num_reqs, 1), top_p, dtype=torch.float32)
    segment = torch.cat(
        [
            torch.repeat_interleave(torch.arange(num_reqs), K),
            torch.full((rows - num_reqs * K,), num_reqs),
        ]
    )
    seg = segment.clamp(max=num_reqs - 1)
    group = torch.cat(
        [
            torch.arange(K, dtype=torch.int32).repeat(num_reqs),
            torch.zeros(rows - num_reqs * K, dtype=torch.int32),
        ]
    )
    num_draft = torch.full((num_reqs,), K, dtype=torch.int32)
    gen = torch.Generator().manual_seed(seed)
    u_b = torch.rand((num_reqs, vocab), generator=gen).to(bonus_u_dtype)
    u_r = torch.rand((rows, vocab), generator=gen)
    accept_u = torch.rand((rows,), generator=gen)
    rates = torch.tensor([0.832, 0.692 / 0.832, 0.576 / 0.692])
    rates_t = rates[group.long()]

    ref_bonus = _reference_bonus(logits[bonus_idx], temps, u_b, top_k_r, top_p_r)
    ref_out = _eager(rs._random_rejection_sample_with_segment)(
        draft,
        logits[target_idx],
        num_draft,
        ref_bonus,
        segment,
        group,
        K,
        temps[seg],
        top_k_r[seg],
        top_p_r[seg],
        accept_u,
        u_r,
        rates if synthetic else None,
        synthetic,
    )

    def shards(rows):
        padded = jnp.pad(_to_jax(rows), ((0, 0), (0, vocab_pad)))
        return padded.reshape(rows.shape[0], tp, shard).transpose(1, 0, 2)

    bounds = jnp.asarray(
        [[r * shard, min((r + 1) * shard, vocab)] for r in range(tp)], jnp.int32
    )
    run = jax.jit(
        jax.vmap(
            functools.partial(
                cs.verify_local, axis="tp", kc=kc, vocab_size=vocab, synthetic=synthetic
            ),
            axis_name="tp",
        )
    )

    # Every candidate gets the uniform the full-vocabulary path draws for its
    # token.
    bonus_u = torch.gather(u_b, 1, _merged_ids(shards(logits[bonus_idx]), bounds, kc))
    # The step's seed, which the fallback must draw its uniforms from.
    step_seed = torch.tensor([seed + 11, 5], dtype=torch.int32)
    drawn_dtypes = []

    def full_vocab_uniforms(got_seed, _num_bonus, _num_targets, _vocab, bonus_dtype):
        """The reference's uniforms for the step's seed, NaN for any other
        seed; records the bonus dtype asked for."""
        drawn_dtypes.append(jnp.dtype(bonus_dtype))
        same = jnp.all(got_seed == _to_jax(step_seed))
        ub, ur = _to_jax(u_b), _to_jax(u_r)
        return (
            jnp.where(same, ub, jnp.nan).astype(ub.dtype),
            jnp.where(same, ur, jnp.nan).astype(ur.dtype),
        )

    recover_u = torch.gather(
        u_r, 1, _merged_ids(shards(logits[target_idx]), bounds, kc)
    )
    replicated = [
        draft,
        temps,
        top_k_r,
        top_p_r,
        temps[seg],
        top_k_r[seg],
        top_p_r[seg],
        bonus_u,
        accept_u,
        recover_u,
        rates_t,
        step_seed,
    ]

    def rep(t):
        return jnp.broadcast_to(_to_jax(t)[None], (tp, *t.shape))

    operands = [shards(logits), rep(bonus_idx), rep(target_idx), bounds]
    operands += [rep(t) for t in replicated]
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(cs, "_sum", _torch_cpu_sum))
        stack.enter_context(
            patch.object(cs, "full_vocab_uniforms", full_vocab_uniforms)
        )
        if force_full:
            stack.enter_context(
                patch.object(
                    cs,
                    "rows_exact",
                    lambda _b, is_greedy, *_: jnp.zeros_like(is_greedy),
                )
            )
        if gathered:
            outs = jax.jit(
                functools.partial(
                    cs.verify_gathered,
                    num_shards=tp,
                    shard_width=shard,
                    kc=kc,
                    vocab_size=vocab,
                    synthetic=synthetic,
                )
            )(
                _to_jax(logits),
                _to_jax(bonus_idx),
                _to_jax(target_idx),
                *(_to_jax(t) for t in replicated),
            )
            bonus, accepted, recovered, exact = (np.asarray(o) for o in outs)
        else:
            outs = [np.asarray(o) for o in run(*operands)]
            for r in range(1, tp):  # every rank decides the same
                assert np.array_equal(outs[0][r], outs[0][0])
                assert np.array_equal(outs[2][r], outs[2][0])
            bonus, accepted, recovered, exact = (o[0] for o in outs)
    # The fallback asks for bonus uniforms of the candidates' dtype.
    assert drawn_dtypes and set(drawn_dtypes) == {jnp.dtype(_to_jax(bonus_u).dtype)}
    bonus = torch.from_numpy(bonus.copy())
    out = rs.assemble_rejection_output(
        draft.long(),
        torch.from_numpy(accepted.copy()) != 0,
        torch.from_numpy(recovered.copy()),
        num_draft,
        bonus,
        segment,
        group,
        K,
    )
    return ref_bonus, ref_out, bonus, out, int(exact)


def _parity_cases(kc, cap):
    """(kwargs, exact) of the program at ``kc`` candidates per shard, which
    serves top_k <= ``cap``."""
    return [
        (dict(), 1),  # temperature 0.7, top_p 0.8, top_k 20
        (dict(temp=0.6, top_p=0.95), 1),
        (dict(top_p=1.0), 1),
        (dict(top_k=1), 1),
        (dict(top_k=cap), 1),
        (dict(temp=0.05, top_p=0.5, top_k=5), 1),
        (dict(greedy_frac=0.5), 1),  # mixed greedy / sampled requests
        (dict(synthetic=True), 1),
        # Ties at the cutoff that fit the merged candidates, in one shard or
        # two; ties that fill shard 0's candidates; ties that fit each
        # shard's candidates but not the merged ones.
        (dict(ties=kc - 28), 1),
        (dict(ties=kc - 28, tie_shards=2), 1),
        (dict(ties=kc + 2), 0),
        (dict(ties=kc + 12, tie_shards=2), 0),
        # Ties that fill shard 0's candidates in one verified row (row 0, no
        # bonus row) only: the bonus rows stay exact, the step does not.
        (dict(ties=kc + 2, tie_rows=(0,)), 0),
        (dict(top_k=0), 0),  # no top-k: the full-vocabulary path
        (dict(force_full=True, temp=0.6, top_p=0.95), 0),
        (dict(force_full=True, temp=1.0, top_p=1.0, top_k=0), 0),
        (dict(bonus_u_dtype=torch.bfloat16), 1),  # bonus noise in bf16
        # kc chunks of 16 columns, the last one short.
        (dict(shard=16 * kc - 8), 1),
        (dict(shard=16 * kc - 8, force_full=True), 0),
        # Chunks of 32, 64 and 128 columns at the selection's first level.
        (dict(shard=32 * kc + 8), 1),
        (dict(shard=64 * kc + 64, top_k=cap), 1),
        (dict(tp=2, shard=128 * kc - 64), 1),
        (dict(tp=8), 1),
        (dict(force_full=True, bonus_u_dtype=torch.bfloat16), 0),
        # The bf16 probabilities of a bonus row's top 12 sum to 0.996 < top_p
        # in any summation order: no top-p threshold is one of its values.
        (dict(temp=1.0, top_k=12, top_p=0.999, peak=(1.125, 11)), 0),
    ]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(
    "kc,kwargs,exact",
    [
        (kc, kwargs, exact)
        for kc, cap in CANDIDATE_WIDTHS
        for kwargs, exact in _parity_cases(kc, cap)
    ]
    # The wide program at a top_k the narrow one does not serve.
    + [(KC, dict(top_k=64), 1)],
)
def test_candidates_match_full_vocabulary_sampler(seed, kc, kwargs, exact):
    ref_bonus, ref_out, bonus, out, got_exact = _case(seed, kc=kc, **kwargs)
    assert got_exact == exact
    torch.testing.assert_close(bonus.long(), ref_bonus.long(), rtol=0, atol=0)
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)


def _gathered_cases(kc, cap):
    """(kwargs, exact) of ``verify_gathered`` at ``kc`` candidates per shard,
    which serves top_k <= ``cap``."""
    return [
        (dict(), 1),
        (dict(top_k=cap, top_p=0.95), 1),
        (dict(greedy_frac=0.5), 1),
        (dict(synthetic=True), 1),
        (dict(ties=kc + 2), 0),  # ties that fill shard 0's candidates
        (dict(ties=kc + 12, tie_shards=2), 0),  # more ties than merged candidates
        (dict(ties=kc + 2, tie_rows=(0,)), 0),  # in a verified row only
        (dict(force_full=True, temp=0.6, top_p=0.95), 0),
        (dict(shard=16 * kc - 8), 1),  # not a multiple of 16 columns
        (dict(shard=64 * kc + 64), 1),  # chunks of 64 columns
        (dict(tp=8), 1),
        (dict(vocab_pad=5), 1),  # the last shard ends before its width
        (dict(vocab_pad=5, force_full=True), 0),
        (dict(stop=True), 1),  # stop tokens below min_tokens at -inf
        (dict(stop=True, top_k=cap, top_p=0.95), 1),
        (dict(stop=True, force_full=True), 0),
    ]


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize(
    "kc,kwargs,exact",
    [
        (kc, kwargs, exact)
        for kc, cap in CANDIDATE_WIDTHS
        for kwargs, exact in _gathered_cases(kc, cap)
    ],
)
def test_gathered_logits_decide_as_the_rank_shards(seed, kc, kwargs, exact):
    """``verify_gathered`` on the gathered rows (a TP group smaller than the
    world) takes the candidates, draws and branch of ``verify_local`` on the
    ranks' shards, and matches the full-vocabulary sampler, also on logits
    with stop tokens masked below min_tokens."""
    ref_bonus, ref_out, bonus, out, got_exact = _case(
        seed, kc=kc, gathered=True, **kwargs
    )
    _, _, shard_bonus, shard_out, shard_exact = _case(seed, kc=kc, **kwargs)
    assert got_exact == shard_exact == exact
    torch.testing.assert_close(bonus, shard_bonus, rtol=0, atol=0)
    torch.testing.assert_close(out, shard_out, rtol=0, atol=0)
    torch.testing.assert_close(bonus.long(), ref_bonus.long(), rtol=0, atol=0)
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)


# Primitives that communicate over a named mesh or vmap axis.
_COLLECTIVES = {
    "all_gather",
    "all_to_all",
    "axis_index",
    "pbroadcast",
    "pmax",
    "pmin",
    "ppermute",
    "psum",
    "psum2",
    "psum_invariant",
    "reduce_scatter",
}


def _collectives(jaxpr, in_cond=False) -> collections.Counter:
    """Counts of (name, inside a cond) of the collectives in a jaxpr, its
    sub-jaxprs (cond branches, shard_map and jit bodies) included."""
    found = collections.Counter()
    for eqn in jaxpr.eqns:
        if eqn.primitive.name in _COLLECTIVES:
            found[(eqn.primitive.name, in_cond)] += 1
        for param in eqn.params.values():
            for sub in param if isinstance(param, (list, tuple)) else (param,):
                sub = getattr(sub, "jaxpr", sub)
                if hasattr(sub, "eqns"):
                    found += _collectives(sub, in_cond or eqn.primitive.name == "cond")
    return found


@pytest.mark.parametrize("kc", KCS)
def test_gathered_program_has_no_collective(kc):
    """Under DP the program, fallback branch included, communicates with no
    rank, so a candidate step issues only the full path's collectives (its
    logits all-gather) and DP engines need not agree on the path or the
    candidate width. The mesh program (the control) all-gathers every rank's
    packed candidate records once and, in the fallback branch, the logits."""
    tp, rows, num_bonus = 2, 8, 2
    shard = MIN_SHARD
    vocab = tp * shard
    f32, i32 = jnp.float32, jnp.int32
    replicated = [
        jnp.zeros((rows,), i32),  # draft
        jnp.ones((num_bonus, 1), jnp.bfloat16),
        jnp.ones((num_bonus, 1), i32),
        jnp.ones((num_bonus, 1), f32),
        jnp.ones((rows, 1), jnp.bfloat16),
        jnp.ones((rows, 1), i32),
        jnp.ones((rows, 1), f32),
        jnp.zeros((num_bonus, kc), f32),  # bonus_u
        jnp.zeros((rows,), f32),
        jnp.zeros((rows, kc), f32),  # recover_u
        jnp.zeros((rows,), f32),
        jnp.zeros((2,), i32),
    ]
    indices = [jnp.zeros((num_bonus,), i32), jnp.zeros((rows,), i32)]
    gathered = jax.make_jaxpr(
        functools.partial(
            cs.verify_gathered,
            num_shards=tp,
            shard_width=shard,
            kc=kc,
            vocab_size=vocab,
            synthetic=False,
        )
    )(jnp.zeros((rows, vocab), jnp.bfloat16), *indices, *replicated)
    assert "cond" in {eqn.primitive.name for eqn in gathered.jaxpr.eqns}
    assert not _collectives(gathered.jaxpr)

    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("tp",))
    control = jax.make_jaxpr(
        functools.partial(
            cs.candidate_verify,
            mesh=mesh,
            axis="tp",
            kc=kc,
            vocab_size=shard,
            synthetic=False,
        )
    )(
        jnp.zeros((1, rows, shard), jnp.bfloat16),
        *(a[None] for a in indices),
        jnp.asarray([[0, shard]], i32),
        *(a[None] for a in replicated),
    )
    found = _collectives(control.jaxpr)
    assert found[("all_gather", False)] == 1
    assert found[("all_gather", True)] == 1


def test_jax_mirror_uses_the_torch_samplers_constants():
    from vllm_torchtpu.layers.adapter.sample import top_k_top_p

    assert cs.MASKED_LOGIT_VALUE == top_k_top_p.MASKED_LOGIT_VALUE
    assert cs.SAMPLING_EPS == top_k_top_p.SAMPLING_EPS
    assert cs.TEMPERATURE_EPS == rs.TEMPERATURE_EPS


def test_full_vocab_uniforms_draw_both_rows_from_the_seed():
    """The fallback's draws: [B, V] in the bonus noise dtype and [T, V]
    float32, in [0, 1), from two keys split off both words of the seed."""
    seed = jnp.asarray([3, 5], jnp.int32)
    u_b, u_r = cs.full_vocab_uniforms(seed, 2, 3, 256, jnp.bfloat16)
    assert u_b.shape == (2, 256) and u_b.dtype == jnp.bfloat16
    assert u_r.shape == (3, 256) and u_r.dtype == jnp.float32
    for u in (u_b, u_r):
        u = np.asarray(u.astype(jnp.float32))
        assert u.min() >= 0.0 and u.max() < 1.0
    # One key per draw.
    same_b, same_r = cs.full_vocab_uniforms(seed, 3, 3, 256, jnp.float32)
    assert not np.array_equal(np.asarray(same_b), np.asarray(same_r))
    # Each seed word changes the draws.
    for other in ([4, 5], [3, 6]):
        _, other_r = cs.full_vocab_uniforms(
            jnp.asarray(other, jnp.int32), 2, 3, 256, jnp.bfloat16
        )
        assert not np.array_equal(np.asarray(other_r), np.asarray(u_r))


def test_rows_exact_needs_the_smallest_candidate_below_cutoff():
    cutoff = jnp.asarray([1.0, 1.0, 1.0, 1.0])
    scaled_boundary = jnp.asarray([[0.5], [1.0], [0.5], [2.0]], jnp.float32)
    is_greedy = jnp.asarray([False, False, False, True])
    top_k = jnp.asarray([[20], [20], [0], [20]], jnp.int32)
    got = cs.rows_exact(scaled_boundary, is_greedy, top_k, cutoff)
    assert np.asarray(got).tolist() == [True, False, False, True]
    # A sampled row whose top-p threshold is not one of its values falls back;
    # a greedy row does not read it.
    topp_ok = jnp.asarray([False, True, False, False])
    got = cs.rows_exact(scaled_boundary, is_greedy, top_k, cutoff, topp_ok)
    assert np.asarray(got).tolist() == [False, False, False, True]


@pytest.mark.parametrize(
    "kc,width,lanes",
    [
        (128, 248320 // 4, 128),
        (128, 248320 // 8, 128),
        (128, 127 * 128 + 1, 128),
        (128, 127 * 128, 64),
        (128, 248320 // 16, 64),
        (128, 128256 // 16, 32),
        (128, 248320 // 32, 32),
        (128, 128 * 16, 16),
        (128, 128 * 16 - 15, 16),
        (128, 128 * 16 - 16, 0),
        (64, 248320 // 4, 128),
        (64, 248320 // 8, 128),
        (64, 248320 // 16, 128),
        (64, 63 * 128 + 1, 128),
        (64, 63 * 128, 64),
        (64, 128256 // 16, 64),
        (64, 248320 // 32, 64),
        (64, 64 * 16, 16),
        (64, 64 * 16 - 15, 16),
        (64, 64 * 16 - 16, 0),
    ],
)
def test_small_vocab_shards_take_narrower_chunks(kc, width, lanes):
    """The selection's first level cuts a shard into at least kc chunks of
    128 columns, else of 64, 32 or 16: Qwen3.x's 248320-token vocabulary is
    admitted up to TP32 at both widths, and the narrowest shard a width takes
    is kc chunks of 16 (the wide one's binds the admission)."""
    from vllm_torchtpu.layers.adapter.sample import candidate_sampling as adapter

    assert kc in KCS
    assert cs.level1_lanes(width, kc) == lanes
    assert adapter.shard_width_supported(width, kc) is (lanes > 0)


@pytest.mark.parametrize("kc", KCS)
def test_merged_candidates_are_the_largest_of_every_shards(kc):
    """The kc largest of the shards' candidates (as a multiset), in the order
    the shards gave them, the first of equal ones at the kc-th value."""
    rng = np.random.default_rng(3)
    rows, n = 4, 3
    vals = rng.integers(-40, 40, size=(rows, n * kc)).astype(np.float32)
    ids = np.arange(rows * n * kc, dtype=np.int32).reshape(rows, -1)
    got_vals, got_ids = jax.jit(functools.partial(cs.merge_candidates, kc=kc))(
        jnp.asarray(vals).astype(jnp.bfloat16), jnp.asarray(ids)
    )
    got_vals, got_ids = np.asarray(got_vals.astype(jnp.float32)), np.asarray(got_ids)
    for r in range(rows):
        kth = np.sort(vals[r])[::-1][kc - 1]
        above = np.flatnonzero(vals[r] > kth)
        tied = np.flatnonzero(vals[r] == kth)[: kc - above.size]
        want = np.sort(np.concatenate([above, tied]))
        np.testing.assert_array_equal(got_ids[r], ids[r, want])
        np.testing.assert_array_equal(got_vals[r], vals[r, want])


@pytest.mark.parametrize(
    "lanes,extra", [(128, 0), (128, -64), (64, 64), (32, 8), (16, 0), (16, -8)]
)
@pytest.mark.parametrize("kind", ["normal", "integers", "flat", "stop"])
@pytest.mark.parametrize("kc", KCS)
def test_shard_candidates_are_the_shard_top_kc(kc, kind, lanes, extra):
    """The candidates are kc of the shard's largest logits (as a multiset),
    no logit left out exceeds the smallest one, and ids point at them; a
    shard width that is not a multiple of the chunk width is padded inside,
    at every chunk width of the first level (``lanes`` x kc + ``extra``
    columns). Stop tokens masked to -inf below min_tokens are never
    candidates and stay -inf in the shard the full-vocabulary fallback
    reads."""
    width = lanes * kc + extra
    assert cs.level1_lanes(width, kc) == lanes
    rng = np.random.default_rng(7)
    rows, start = 6, 1000
    if kind == "normal":
        x = rng.normal(size=(rows, width)) * 3
    elif kind == "integers":  # heavy ties everywhere
        x = rng.integers(-20, 20, size=(rows, width)).astype(np.float64)
    elif kind == "stop":  # a few masked ids, each row's maximum among them
        x = rng.normal(size=(rows, width)) * 3
        x[:, rng.choice(width - 5, 40, replace=False)] = -np.inf
        x[np.arange(rows), np.argmax(x[:, : width - 5], axis=-1)] = -np.inf
    else:  # one value
        x = np.zeros((rows, width))
    logits = jnp.asarray(x, jnp.float32).astype(jnp.bfloat16)
    bounds = jnp.asarray([start, start + width - 5], jnp.int32)  # 5 padding columns
    masked, vals, ids, top, first = jax.jit(
        functools.partial(cs.shard_candidates, kc=kc)
    )(logits, bounds)
    assert masked.shape == (rows, width)
    xs = np.asarray(logits.astype(jnp.float32))[:, : width - 5]
    if kind == "stop":
        shard = np.asarray(masked.astype(jnp.float32))[:, : width - 5]
        np.testing.assert_array_equal(np.isneginf(shard), np.isneginf(xs))
    vals = np.asarray(vals.astype(jnp.float32))
    ids = np.asarray(ids)
    for r in range(rows):
        want = np.sort(xs[r])[::-1][:kc]
        np.testing.assert_array_equal(np.sort(vals[r])[::-1], want)
        assert len(set(ids[r].tolist())) == kc
        np.testing.assert_array_equal(xs[r, ids[r] - start], vals[r])
        rest = np.delete(xs[r], ids[r] - start)
        assert rest.max() <= vals[r].min()
        assert int(first[r]) - start == int(np.argmax(xs[r]))
        assert float(top[r]) == xs[r].max()


@pytest.mark.parametrize("width", [128 * 72, 128 * 72 - 64])
@pytest.mark.parametrize("kc", KCS)
def test_a_shard_of_minus_inf_logits_keeps_its_ids_on_its_columns(kc, width):
    """A row whose logits are -inf across the shard: its maximum is -inf at
    the shard's first column, not a padding column past the shard's end, and
    its candidates are shard columns at the floor (finite after the one-hot
    gathers)."""
    rows, start = 3, 1000
    end = start + width - 5  # 5 padding columns
    logits = jnp.full((rows, width), -jnp.inf, jnp.bfloat16)
    _, vals, ids, top, first = jax.jit(functools.partial(cs.shard_candidates, kc=kc))(
        logits, jnp.asarray([start, end], jnp.int32)
    )
    assert np.isneginf(np.asarray(top.astype(jnp.float32))).all()
    assert np.asarray(first).tolist() == [start] * rows
    ids = np.asarray(ids)
    assert ((ids >= start) & (ids < end)).all()
    floor = float(jnp.finfo(jnp.bfloat16).min)
    np.testing.assert_array_equal(np.asarray(vals.astype(jnp.float32)), floor)


def _greedy_rows_program(logits, tp, shard, vocab, gathered, kc):
    """Every row of ``logits`` [n, vocab] as a greedy bonus row and a
    verified row whose draft is token 0, on the emulated ranks' shards or on
    the gathered rows, at ``kc`` candidates per shard: the bonus, accepted,
    recovered and exact results."""
    n = logits.shape[0]
    idx = jnp.arange(n, dtype=jnp.int32)
    draft = jnp.zeros((n,), jnp.int32)
    temps = jnp.zeros((n, 1), jnp.bfloat16)  # greedy
    top_k = jnp.full((n, 1), 20, jnp.int32)
    top_p = jnp.ones((n, 1), jnp.float32)
    u = jnp.full((n, kc), 0.5, jnp.float32)
    half = jnp.full((n,), 0.5, jnp.float32)
    seed = jnp.zeros((2,), jnp.int32)
    replicated = [draft, temps, top_k, top_p, temps, top_k, top_p]
    replicated += [u, half, u, half, seed]
    if gathered:
        outs = jax.jit(
            functools.partial(
                cs.verify_gathered,
                num_shards=tp,
                shard_width=shard,
                kc=kc,
                vocab_size=vocab,
                synthetic=False,
            )
        )(logits, idx, idx, *replicated)
        return [np.asarray(o) for o in outs]
    pad = tp * shard - vocab
    shards = (
        jnp.pad(logits, ((0, 0), (0, pad))).reshape(n, tp, shard).transpose(1, 0, 2)
    )
    bounds = jnp.asarray(
        [[r * shard, min((r + 1) * shard, vocab)] for r in range(tp)], jnp.int32
    )
    run = jax.jit(
        jax.vmap(
            functools.partial(
                cs.verify_local, axis="tp", kc=kc, vocab_size=vocab, synthetic=False
            ),
            axis_name="tp",
        )
    )

    def rep(a):
        return jnp.broadcast_to(a[None], (tp, *a.shape))

    operands = [shards, rep(idx), rep(idx), bounds] + [rep(a) for a in replicated]
    return [np.asarray(o)[0] for o in run(*operands)]


@pytest.mark.parametrize("gathered", [False, True])
@pytest.mark.parametrize("kc", KCS)
def test_rows_of_minus_inf_logits_take_ids_in_the_vocabulary(kc, gathered):
    """Greedy rows whose logits are -inf across the padded last shard take
    their argmax over the vocabulary, token 0 when every logit is -inf (as
    torch.argmax does), never a padding column past the vocabulary end; on
    the emulated ranks' shards and on the gathered rows alike."""
    tp, shard, pad = 2, MIN_SHARD, 5
    vocab = tp * shard - pad
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, vocab)).astype(np.float32)
    x[0] = -np.inf  # every logit masked
    x[1, shard:] = -np.inf  # the last shard's logits
    logits = jnp.asarray(x).astype(jnp.bfloat16)
    want = np.argmax(np.asarray(logits.astype(jnp.float32)), axis=-1)
    assert want[0] == 0 and want[1] < shard
    bonus, accepted, recovered, exact = _greedy_rows_program(
        logits, tp, shard, vocab, gathered, kc
    )
    assert int(exact) == 1
    assert bonus.tolist() == recovered.tolist() == want.tolist()
    assert accepted.tolist() == (want == 0).astype(np.int32).tolist()


def test_argmax_breaks_ties_by_lowest_token_id():
    values = jnp.asarray([[5.0, 5.0, 1.0], [3.0, 3.0, 2.0]], jnp.float32)
    ids = jnp.asarray([[42, 7, 1], [100, 12, 9]], jnp.int32)
    assert np.asarray(cs.argmax_lowest_id(values, ids)).tolist() == [7, 12]


@pytest.mark.parametrize("gathered", [False, True])
@pytest.mark.parametrize("kc", KCS)
def test_greedy_rows_take_the_lowest_id_of_tied_maxima(kc, gathered):
    """A greedy row whose maximum repeats within a shard and across shards
    takes the lowest token id holding it, as torch.argmax does: shard 0's
    over shard 1's, and in a shard its first column."""
    tp, shard = 2, MIN_SHARD
    vocab = tp * shard
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, vocab)).astype(np.float32)
    x[0, [shard + 3, 5, shard + 1]] = 30.0  # in both shards
    x[1, [2 * shard - 1, shard + 2]] = 30.0  # in shard 1 only
    x[2, [shard - 1, shard]] = 30.0  # either side of the shard edge
    x[3, [7, 9, 4]] = 30.0  # in shard 0 only
    logits = jnp.asarray(x).astype(jnp.bfloat16)
    want = [5, shard + 2, shard - 1, 4]
    assert np.argmax(np.asarray(logits.astype(jnp.float32)), axis=-1).tolist() == want
    bonus, _, recovered, exact = _greedy_rows_program(
        logits, tp, shard, vocab, gathered, kc
    )
    assert int(exact) == 1
    assert bonus.tolist() == recovered.tolist() == want


@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("mode", ["off", "greedy", "all"])
def test_load_model_arms_candidate_verify_under_all_with_spec_decode(
    monkeypatch, mode, speculative
):
    """tpu_vocab_parallel_sampling="all" arms distributed sampling and, under
    speculative decoding, candidate verify; "greedy" arms the greedy head
    alone, and "off" nothing."""
    from tests.runner.test_model_hooks import patch_load_model_deps
    from vllm_torchtpu.runner import candidate_sampling, distributed_sampling
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    class DraftLoads(Exception):
        pass

    def stop_at_draft():
        raise DraftLoads

    events = []
    patch_load_model_deps(monkeypatch, torch.nn.Linear(1, 1), events)
    config = distributed_sampling.VocabParallelSamplingConfig(mode)
    monkeypatch.setattr(
        distributed_sampling, "get_vocab_parallel_sampling_config", lambda _c: config
    )
    monkeypatch.delenv("TPU_GREEDY_TOP_TOKENS", raising=False)
    monkeypatch.setattr(
        distributed_sampling,
        "resolve_greedy_head_owner",
        lambda _model, _lockstep, cfg: events.append(("greedy", cfg)) or "greedy",
    )
    monkeypatch.setattr(
        distributed_sampling,
        "resolve_head_owner",
        lambda _model, _lockstep, *, has_spec_decode=False: (
            events.append(("distributed", has_spec_decode)) or "distributed"
        ),
    )
    monkeypatch.setattr(
        candidate_sampling,
        "resolve",
        lambda _runner: events.append("candidates") or "candidates",
    )
    runner = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            architecture="ToyCandidateForCausalLM", quantization=None
        ),
        kv_cache_manager=types.SimpleNamespace(),
        device_config=types.SimpleNamespace(),
        vllm_config=types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(use_sequence_parallel_moe=False),
            additional_config={},
        ),
        speculative_config=(
            types.SimpleNamespace(num_speculative_tokens=2) if speculative else None
        ),
        pcp_manager=None,
        load_config=None,
        mesh=None,
        lora_config=None,
        parallel_config=types.SimpleNamespace(pipeline_parallel_size=1),
        is_pooling_model=False,
        _pp_is_last=True,
        _get_sampling_generator=lambda: None,
        _resolve_bf16_moe_skip_policy=lambda: None,
        _prompt_logprobs_unsupported_reason=lambda: None,
        _init_token_lookback=lambda: None,
        _dp_lockstep_enabled=lambda: False,
        _greedy_head_owner=None,
        _distributed_sampling_owner=None,
        _candidate_head=None,
        # The draft loads right after the heads resolve: stop there.
        _is_async_drafter=True,
        _load_async_drafter=stop_at_draft,
    )
    with pytest.raises(DraftLoads):
        TPUModelRunner.load_model(runner)
    greedy = mode != "off"
    candidates = mode == "all" and speculative
    distributed = mode == "all"
    assert events == [
        "load",
        *([("greedy", config)] if greedy else []),
        *([("distributed", speculative)] if distributed else []),
        *(["candidates"] if candidates else []),
    ]
    assert runner._greedy_head_owner == ("greedy" if greedy else None)
    assert runner._candidate_head == ("candidates" if candidates else None)
    assert runner._distributed_sampling_owner == (
        "distributed" if distributed else None
    )


@pytest.mark.parametrize(
    "change,expected",
    [
        (None, 64),  # every request keeps top_k 20
        # A greedy request with top_k unset (the vocabulary size) next to
        # sampled ones; the unused slot holds a large top_k.
        ("mixed_greedy", 64),
        ("top_k_48", 64),
        ("top_k_49", 128),
        ("top_k_100", 128),
        ("all_greedy", None),
        ("no_top_k", None),
        ("top_k_0", None),
        ("top_k_101", None),
        ("logprobs", None),
        # The sampled token's logprob alone, which the distributed sampling
        # path serves without speculative decoding.
        ("logprobs_0", None),
        ("logprob_token_ids", None),
        ("structured", None),
    ],
)
def test_step_width_is_the_narrowest_that_holds_every_top_k(change, expected):
    """A step whose sampled requests all keep top_k <= 48 takes 64 candidates
    per shard, one with a top_k in 49..100 takes 128; one with a sampled
    request without top_k or with top_k > 100 samples the full vocabulary,
    and logs that. Greedy requests and unused slots do not count."""
    import vllm.logger as vllm_logger

    from tests.log_capture import captured_records
    from vllm_torchtpu.runner import candidate_sampling

    temps = torch.tensor([0.7, 0.7, 0.7, 0.7])  # the last slot is unused (stale)
    top_k = torch.tensor([20, 20, 20, 1000], dtype=torch.int32)
    if change == "mixed_greedy":
        temps[1], top_k[1] = 0.0, 151936
    elif change == "top_k_48":
        top_k[2] = 48
    elif change == "top_k_49":
        top_k[2] = 49
    elif change == "top_k_100":
        top_k[2] = 100
    elif change == "no_top_k":  # the batch stores the vocabulary size
        top_k[2] = 151936
    elif change == "top_k_0":
        top_k[2] = 0
    elif change == "top_k_101":
        top_k[2] = 101
    input_batch = types.SimpleNamespace(
        all_greedy=change == "all_greedy",
        max_num_logprobs={"logprobs": 5, "logprobs_0": 0}.get(change),
        logprob_token_ids={"r0": [7]} if change == "logprob_token_ids" else {},
        num_reqs=3,
        req_ids=["r0", "r1", "r2", None],
        temperature_cpu_tensor=temps,
        top_k_cpu_tensor=top_k,
    )
    grammar = object() if change == "structured" else None
    requests = {
        req_id: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                structured_outputs=grammar if req_id == "r1" else None
            )
        )
        for req_id in ("r0", "r1", "r2")
    }
    vllm_logger._print_info_once.cache_clear()
    with captured_records(candidate_sampling.logger) as records:
        assert candidate_sampling.step_width(input_batch, requests) == expected
    full_vocab = [
        r.getMessage() for r in records if "full vocabulary" in r.getMessage()
    ]
    assert full_vocab == (
        [
            "tpu_vocab_parallel_sampling: verify steps with a sampled request "
            f"without top_k or with top_k > {MAX_DISTRIBUTED_TOPK} sample the "
            "full vocabulary"
        ]
        if change in ("no_top_k", "top_k_0", "top_k_101")
        else []
    )
    if change in ("no_top_k", "top_k_0", "top_k_101"):
        vllm_logger._print_info_once.cache_clear()
        with captured_records(candidate_sampling.logger) as dist_records:
            assert (
                candidate_sampling.step_width(
                    input_batch, requests, has_distributed_verify=True
                )
                is None
            )
        dist_msgs = [r.getMessage() for r in dist_records]
        assert any("sharded spec verify" in m for m in dist_msgs)
        assert not any("full vocabulary" in m for m in dist_msgs)


def test_spec_warmups_run_every_candidate_width():
    """The real spec-decode warmups' candidate arms (`spec_warmup_sampling`)
    give steps of every width `step_width` picks, the narrow one first."""
    from vllm_torchtpu.runner import candidate_sampling
    from vllm_torchtpu.runner.spec_warmup import spec_warmup_sampling

    arms = spec_warmup_sampling(types.SimpleNamespace(_candidate_head=object()))
    widths = []
    for arm in arms:
        if "top_k" not in arm:
            continue
        assert arm["greedy"] is False
        input_batch = types.SimpleNamespace(
            all_greedy=False,
            max_num_logprobs=None,
            logprob_token_ids={},
            num_reqs=2,
            req_ids=["r0", "r1"],
            temperature_cpu_tensor=torch.tensor([1.0, 1.0]),
            top_k_cpu_tensor=torch.tensor([arm["top_k"]] * 2, dtype=torch.int32),
        )
        requests = {
            r: types.SimpleNamespace(
                sampling_params=types.SimpleNamespace(structured_outputs=None)
            )
            for r in ("r0", "r1")
        }
        widths.append(candidate_sampling.step_width(input_batch, requests))
    assert widths == [NARROW_CANDIDATES, CANDIDATES_PER_SHARD] == KCS


@pytest.mark.parametrize("gathered_logits", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        None,
        "unarmed",
        "min_tokens",
        "rep_pen",
        "min_tokens+rep_pen",
        "thinking",
        "trace",
    ],
)
def test_runner_keeps_full_logits_for_steps_that_read_them(
    monkeypatch, case, gathered_logits
):
    """Steps whose requests read the full logits keep them, but min_tokens
    alone does not under DP: a gathered-logits head masks its stop tokens on
    the full path's logits. A rank's vocab shard cannot."""
    from vllm_torchtpu.runner import candidate_sampling
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    monkeypatch.setattr(candidate_sampling, "step_width", lambda *_args, **_kw: 128)
    runner = types.SimpleNamespace(
        _candidate_head=None
        if case == "unarmed"
        else candidate_sampling.CandidateHead(
            owner=object(), bounds=torch.zeros(2), gathered_logits=gathered_logits
        ),
        _distributed_sampling_owner=None,
        input_batch=types.SimpleNamespace(req_id_to_index={"r0": 0}),
        requests={},
        _min_tokens=types.SimpleNamespace(
            any_in=lambda _ids: case in ("min_tokens", "min_tokens+rep_pen")
        ),
        _repetition_penalty=types.SimpleNamespace(
            active=lambda _batch: case in ("rep_pen", "min_tokens+rep_pen")
        ),
        _thinking_budget=(
            types.SimpleNamespace(requests={"r0"}) if case == "thinking" else None
        ),
        _trace_replay=(
            types.SimpleNamespace(active_in=lambda _ids: True)
            if case == "trace"
            else None
        ),
    )
    width = TPUModelRunner._candidate_sampling_step_width(runner)
    takes = case is None or (case == "min_tokens" and gathered_logits)
    assert width == (128 if takes else None)


def test_candidate_logits_take_the_candidate_verify(monkeypatch):
    """A chunk whose logits `chunk_logits` kept never reaches the model hook
    or the full-logits rejection sampler."""
    from vllm_torchtpu.layers.adapter.sample.candidate_sampling import (
        CandidateLogits,
    )
    from vllm_torchtpu.runner import candidate_sampling
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    calls = []
    monkeypatch.setattr(
        candidate_sampling,
        "sample_verify_chunk",
        lambda *args: calls.append(args) or "tokens",
    )
    runner, md, gen = object(), object(), object()
    chunk = CandidateLogits(torch.zeros(2, 3), NARROW_CANDIDATES)
    min_toks = {1: (4, 0, (2,), False)}
    out = TPUModelRunner._sample_spec_verify_chunk(
        runner,
        chunk,
        md,
        None,
        None,
        1,
        3,
        False,
        gen,
        False,
        min_toks,
    )
    assert out == "tokens"
    assert calls == [(runner, chunk, md, 1, 3, gen, min_toks)]


@pytest.mark.parametrize("width", KCS)
def test_step_takes_candidate_logits_for_verify_chunks_only(monkeypatch, width):
    """The real `execute_model` and `sample_tokens` with a candidate head, on
    a step of a verify chunk (r0, two drafts) and a plain chunk (r1): the
    verify chunk keeps `chunk_logits` (this rank's shard) with the step's
    candidate width once the model's `verify_logits` hook declines it, and
    samples from candidates at that width; the plain chunk keeps the full
    logits and samples them. The head counts one step of that width."""
    from tests.runner.runner_output_test_utils import _host_copy_state, step_runner
    from vllm_torchtpu.layers.adapter.sample.candidate_sampling import (
        CandidateLogits,
    )
    from vllm_torchtpu.runner import candidate_sampling
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
    from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState

    events = []

    class DecliningHooks(ModelHooks):
        def verify_logits(
            self,
            runner,
            scheduler_output,
            hidden_states,
            logits_indices,
            md=None,
            cur_start_idx=0,
            cur_end_idx=0,
        ):
            events.append(("verify_logits", cur_start_idx))
            return None

    def record(name, out):
        def fn(*args):
            events.append((name, *args))
            return out

        return fn

    shard, full = torch.zeros(3, 4), torch.zeros(1, 8)
    verify_tokens = torch.tensor([[11, 12, rs.PLACEHOLDER_TOKEN_ID]])
    monkeypatch.setattr(candidate_sampling, "step_width", lambda *_args, **_kw: width)
    monkeypatch.setattr(
        candidate_sampling,
        "sample_verify_chunk",
        record("sample_verify_chunk", verify_tokens),
    )
    md = types.SimpleNamespace(
        draft_token_ids=torch.tensor([3, 4], dtype=torch.int32),
        draft_lengths=torch.tensor([2], dtype=torch.int32),
        final_logits_indices=torch.arange(3, dtype=torch.int32),
        target_logits_indices=torch.arange(2, dtype=torch.int32),
    )
    hidden = [torch.full((4, 2), float(i)) for i in (1, 2)]
    runner = step_runner(
        [[("r0", 3)], [("r1", 1)]],
        4,
        MagicMock(side_effect=[(h, None) for h in hidden]),
        model_hooks=DecliningHooks(),
        speculative_config=types.SimpleNamespace(
            method="mtp", num_speculative_tokens=2
        ),
        _candidate_head=candidate_sampling.CandidateHead(
            owner=object(), bounds=torch.zeros(2)
        ),
        _min_tokens=types.SimpleNamespace(any_in=lambda _ids: False),
        _repetition_penalty=types.SimpleNamespace(
            begin_step=lambda _batch: False, active=lambda _batch: False
        ),
        compute_selected_shard_logits=record("shard", shard),
        _logits_at_dp_vocab_rows=record("full", full),
        _greedy_sample=record("greedy", torch.full((1,), 7)),
    )
    for name in ("_candidate_sampling_step_width", "_sample_spec_verify_chunk"):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    stock_prepare = runner._prepare_inputs

    def prepare_inputs(so, start_index, *args):
        out = list(stock_prepare(so, start_index, *args))
        out[7] = md if start_index == 0 else None
        return tuple(out)

    runner._prepare_inputs = prepare_inputs
    scheduler_output = types.SimpleNamespace(
        total_num_scheduled_tokens=4,
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r0": 3, "r1": 1},
        finished_req_ids=set(),
        has_structured_output_requests=False,
        scheduled_spec_decode_tokens={"r0": [3, 4]},
    )
    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group", return_value=False
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_forward_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy_state
        ),
    ):
        assert runner.execute_model(scheduler_output) is None
        first, second = runner.execute_model_state.logits_list
        output = runner.sample_tokens(None)

    assert isinstance(first, CandidateLogits)
    assert first.logits is shard and first.width == width
    assert second is full
    assert [e[0] for e in events] == [
        "verify_logits",
        "shard",
        "full",
        "sample_verify_chunk",
        "greedy",
    ]
    _, (_, hs0, _), (_, hs1, _), verify, (_, sampled) = events
    assert hs0 is hidden[0] and hs1 is hidden[1]
    assert verify[1:] == (runner, first, md, 0, 1, None, {})
    assert sampled is full
    assert output.sampled_token_ids == [[11, 12], [7]]
    counts = runner._candidate_head.counts
    assert counts.candidates == {kc: int(kc == width) for kc in KCS}
    assert counts.full_logits == 0


def test_gathered_verify_masks_min_tokens_as_the_full_path(monkeypatch):
    """Under DP the candidate program gets the logits the full path's verify
    gathers its bonus and target rows from: min_tokens' stop tokens masked
    at the chunk's own rows (draft positions, then the bonus) of a chunk
    after two decode rows. A rank's vocab shard refuses them."""
    from vllm_torchtpu.layers.adapter.sample.candidate_sampling import (
        CandidateLogits,
    )
    from vllm_torchtpu.runner import candidate_sampling
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    class Taken(Exception):
        pass

    seen = {}

    def take(name):
        def fn(logits, *_args, **_kwargs):
            seen[name] = logits
            raise Taken

        return fn

    monkeypatch.setattr(
        candidate_sampling, "gathered_verify_decisions", take("candidate")
    )
    start, num_bonus, rows = 2, 4, 10  # 3 + 1 + 4 = 8 verify rows, padded
    min_toks = {
        0: (9, 0, (1,), False),  # a decode row before the chunk
        2: (2, 0, (3, 7), False),  # two drafts below; its bonus reaches it
        4: (9, 1, (5,), False),  # every row, the bonus included
    }
    md = types.SimpleNamespace(
        draft_token_ids=torch.zeros(rows, dtype=torch.int32),
        draft_lengths_cpu=np.asarray([2, 0, 3]),
        bonus_logits_indices=torch.zeros(num_bonus, dtype=torch.int32),
        target_logits_indices=torch.zeros(rows, dtype=torch.int32),
        segment_ids=torch.zeros(rows, dtype=torch.int64),
        group_indices=torch.zeros(rows, dtype=torch.int32),
    )
    owner = types.SimpleNamespace(
        lm_head=types.SimpleNamespace(
            tp_size=2, org_vocab_size=32, num_embeddings_per_partition=16
        )
    )
    runner = types.SimpleNamespace(
        _candidate_head=candidate_sampling.CandidateHead(
            owner=owner, bounds=torch.zeros(2), gathered_logits=True
        ),
        rejection_sampler=types.SimpleNamespace(synthetic_mode=False),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=3),
        _build_padded_sampling_params=lambda *_args, **_kwargs: (
            torch.ones((num_bonus, 1)),
            torch.ones((num_bonus, 1), dtype=torch.int32),
            torch.ones((num_bonus, 1)),
        ),
        spec_gather_bonus_and_target_logits=take("full"),
        **_staging_state(),
    )
    runner._mask_min_tokens = functools.partial(TPUModelRunner._mask_min_tokens, runner)
    logits = torch.randn((rows, 32), generator=torch.Generator().manual_seed(0))
    logits = logits.to(torch.bfloat16)
    for chunk_logits in (logits, CandidateLogits(logits, NARROW_CANDIDATES)):
        with torch.compiler.set_stance("force_eager"), pytest.raises(Taken):
            TPUModelRunner._sample_spec_verify_chunk(
                runner,
                chunk_logits,
                md,
                None,
                types.SimpleNamespace(),
                start,
                start + 3,
                False,
                None,
                False,
                min_toks,
            )
    assert torch.equal(seen["candidate"], seen["full"])
    assert torch.isneginf(seen["candidate"]).nonzero().tolist() == [
        [0, 3],
        [0, 7],
        [1, 3],
        [1, 7],
        *([r, 5] for r in range(4, 8)),
    ]

    runner._candidate_head = candidate_sampling.CandidateHead(
        owner=owner, bounds=torch.zeros(2), gathered_logits=False
    )
    with pytest.raises(AssertionError, match="vocab shard"):
        candidate_sampling.sample_verify_chunk(
            runner,
            CandidateLogits(logits, NARROW_CANDIDATES),
            md,
            start,
            start + 3,
            None,
            min_toks,
        )


@pytest.mark.parametrize("gathered_logits", [False, True])
def test_chunk_logits_keep_the_shard_or_the_full_paths_logits(gathered_logits):
    """A rank keeps its vocab shard; under DP a gathered-logits head keeps
    the full path's logits: `compute_selected_logits`, whose TP all-gather
    an idle DP lockstep engine's `_dummy_run` issues too, and nothing else."""
    from vllm_torchtpu.layers.adapter.sample.candidate_sampling import (
        CandidateLogits,
    )
    from vllm_torchtpu.runner import candidate_sampling
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    calls = []
    hidden, indices = torch.zeros(8, 2), torch.zeros(4, dtype=torch.int32)
    runner = types.SimpleNamespace(
        _candidate_head=candidate_sampling.CandidateHead(
            owner=object(), bounds=torch.zeros(2), gathered_logits=gathered_logits
        ),
        _dp_vocab_logits=False,
        compute_selected_logits=lambda h, i: calls.append(("full", h, i)) or "full",
        compute_selected_shard_logits=(
            lambda h, i: calls.append(("local", h, i)) or "local"
        ),
    )
    runner._logits_at_dp_vocab_rows = functools.partial(
        TPUModelRunner._logits_at_dp_vocab_rows, runner
    )
    got = candidate_sampling.chunk_logits(runner, hidden, indices, CANDIDATES_PER_SHARD)
    kind = "full" if gathered_logits else "local"
    assert got == CandidateLogits(kind, CANDIDATES_PER_SHARD)
    assert calls == [(kind, hidden, indices)]


@pytest.mark.parametrize("synthetic", [False, True])
@pytest.mark.parametrize(
    "gathered_logits,stop", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("kc", KCS)
def test_sample_verify_chunk_runs_the_program_on_the_rank_shard(
    monkeypatch, kc, gathered_logits, stop, synthetic
):
    """`runner/candidate_sampling.sample_verify_chunk` with the runner's
    padded sampling params, the adapter's operand packing, the program at the
    chunk's candidate width ``kc`` (the shard_map entry on a one-device mesh,
    or under DP ``verify_gathered`` on the full logits of two shards) and
    `candidate_rejection_output`. Every
    request is greedy or keeps top_k = 1, so each draw is decided and the
    tokens equal the full-logits sampler's for any uniforms. ``stop``: under
    DP, requests below min_tokens get the full sampler's tokens on the
    logits with their stop tokens masked. ``synthetic``: the rejection
    sampler's conditional rates by draft position, 1 then 0, accept every
    first draft and reject every second. No step falls back."""
    from vllm_torchtpu.layers.adapter.sample import candidate_sampling as adapter
    from vllm_torchtpu.runner import candidate_sampling, tpu_runner
    from vllm_torchtpu.runner.speculative_decoding_manager import SpecDecodeMetadata
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    tp = 2 if gathered_logits else 1
    vocab, k, num_reqs, num_bonus, rows = tp * MIN_SHARD, 2, 3, 4, 16
    num_drafts = num_reqs * k
    rng = np.random.default_rng(0)
    logits = torch.from_numpy((rng.normal(size=(rows, vocab)) * 3).astype(np.float32))
    # One clear maximum per row, in the first half of the vocabulary, and a
    # clear runner-up in the second: no ties for the noise to break, with or
    # without the maxima masked.
    top_ids = torch.from_numpy(rng.integers(0, vocab // 2, rows))
    runner_up = torch.from_numpy(rng.integers(vocab // 2, vocab, rows))
    logits[torch.arange(rows), top_ids] = 30.0
    logits[torch.arange(rows), runner_up] = 20.0
    logits = logits.to(torch.bfloat16)
    bonus_idx = torch.zeros(num_bonus, dtype=torch.int32)
    bonus_idx[:num_reqs] = torch.arange(num_reqs, dtype=torch.int32) * (k + 1) + k
    target_idx = torch.zeros(rows, dtype=torch.int32)
    target_idx[:num_drafts] = (
        torch.arange(num_reqs)[:, None] * (k + 1) + torch.arange(k)
    ).reshape(-1)
    argmax = logits.argmax(-1).to(torch.int32)
    draft = torch.zeros(rows, dtype=torch.int32)
    draft[:num_drafts] = torch.where(
        torch.from_numpy(rng.random(num_drafts) < 0.6),
        argmax[target_idx[:num_drafts].long()],
        torch.from_numpy(rng.integers(0, vocab, num_drafts).astype(np.int32)),
    )
    segment = torch.full((rows,), num_reqs, dtype=torch.int64)
    segment[:num_drafts] = torch.arange(num_reqs).repeat_interleave(k)
    group = torch.zeros(rows, dtype=torch.int32)
    group[:num_drafts] = torch.arange(k, dtype=torch.int32).repeat(num_reqs)
    md = SpecDecodeMetadata(
        draft_token_ids=draft,
        draft_lengths=torch.tensor([k] * num_reqs + [0], dtype=torch.int32),
        draft_lengths_cpu=np.full(num_reqs, k, dtype=np.int32),
        target_logits_indices=target_idx,
        bonus_logits_indices=bonus_idx,
        final_logits_indices=torch.arange(rows, dtype=torch.int32),
        segment_ids=segment,
        group_indices=group,
    )

    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("tp",))
    ops = []

    def get_op(vocab_size, op_kc, synthetic):
        assert op_kc == kc
        run = jax.jit(
            functools.partial(
                cs.candidate_verify,
                mesh=mesh,
                axis="tp",
                kc=op_kc,
                vocab_size=vocab_size,
                synthetic=synthetic,
            )
        )

        def op(*operands):
            ops.append([tuple(t.shape) for t in operands])
            outs = run(*(_to_jax(t) for t in operands))
            assert len(outs) == adapter.NUM_RESULTS
            # Every row, padding included, is greedy or keeps top_k = 1, so
            # the candidates are exact and the candidate branch runs.
            assert int(np.asarray(outs[3]).min()) == 1
            return [torch.from_numpy(np.asarray(o).copy()) for o in outs]

        return op

    def get_gathered_op(vocab_size, num_shards, shard_width, op_kc, synthetic):
        assert op_kc == kc
        run = jax.jit(
            functools.partial(
                cs.verify_gathered,
                num_shards=num_shards,
                shard_width=shard_width,
                kc=op_kc,
                vocab_size=vocab_size,
                synthetic=synthetic,
            )
        )

        def op(*operands):
            ops.append([tuple(t.shape) for t in operands])
            outs = run(*(_to_jax(t) for t in operands))
            assert len(outs) == adapter.NUM_RESULTS
            # Every row, padding included, is greedy or keeps top_k = 1, so
            # the candidates are exact and the candidate branch runs.
            assert int(np.asarray(outs[3]).min()) == 1
            return [torch.from_numpy(np.asarray(o).copy()) for o in outs]

        return op

    monkeypatch.setattr(adapter, "_get_op", get_op)
    monkeypatch.setattr(adapter, "_get_gathered_op", get_gathered_op)
    monkeypatch.setattr(tpu_runner, "stage_h2d_upload", lambda _runner, t: t)
    monkeypatch.setattr(
        candidate_sampling,
        "candidate_rejection_output",
        _eager(rs.candidate_rejection_output),
    )
    head = types.SimpleNamespace(
        tp_size=tp, org_vocab_size=vocab, num_embeddings_per_partition=vocab // tp
    )
    rates = torch.tensor([1.0, 0.0]) if synthetic else None
    runner = types.SimpleNamespace(
        _candidate_head=candidate_sampling.CandidateHead(
            owner=types.SimpleNamespace(lm_head=head),
            bounds=torch.tensor([0, vocab], dtype=torch.int32),
            gathered_logits=gathered_logits,
        ),
        rejection_sampler=types.SimpleNamespace(
            synthetic_mode=synthetic, synthetic_conditional_rates=rates
        ),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=k),
        vocab_size=vocab,
        input_batch=types.SimpleNamespace(
            # A sampled request, a greedy one (top_k unset) and another sampled.
            temperature_cpu_tensor=torch.tensor([0.7, 0.0, 0.9]),
            top_k_cpu_tensor=torch.tensor([1, vocab, 1], dtype=torch.int32),
            top_p_cpu_tensor=torch.tensor([0.8, 1.0, 0.5]),
        ),
        **_staging_state(),
    )
    runner._build_padded_sampling_params = functools.partial(
        TPUModelRunner._build_padded_sampling_params, runner
    )
    min_toks = None
    ref_logits = logits
    if stop:
        # Request 0 below min_tokens at every row, its bonus included, and
        # request 2 at its first draft position only; the stop ids are each
        # one's row maxima, which the drafts often copy.
        min_toks = {}
        for r, n in ((0, k + 1), (2, 1)):
            maxima = top_ids[r * (k + 1) : (r + 1) * (k + 1)].tolist()
            min_toks[r] = (n, 0, tuple(sorted(set(maxima))), False)
        runner._mask_min_tokens = functools.partial(
            TPUModelRunner._mask_min_tokens, runner
        )
        verify_rows = min_tokens.verify_logits_rows(min_toks, 0, [k] * num_reqs)
        table = min_tokens.build_stop_table(min_toks, verify_rows, rows)
        assert table is not None
        with torch.compiler.set_stance("force_eager"):
            ref_logits = min_tokens.apply_stop_table(runner, logits, *table)

    with torch.compiler.set_stance("force_eager"):
        out = candidate_sampling.sample_verify_chunk(
            runner, adapter.CandidateLogits(logits, kc), md, 0, num_reqs, None, min_toks
        )

    width = kc
    sampling = [
        (rows,),
        *[(num_bonus, 1)] * 3,
        *[(rows, 1)] * 3,
        (num_bonus, width),
        (rows,),
        (rows, width),
        (rows,),
        (2,),
    ]
    if gathered_logits:
        # The full rows and the indices of the bonus and verified rows.
        assert ops == [[(rows, vocab), (num_bonus,), (rows,), *sampling]]
    else:
        # This rank's shard of the rows, the indices, and the shard bounds.
        rank = [(1, rows, vocab), (1, num_bonus), (1, rows), (1, 2)]
        assert ops == [rank + [(1, *shape) for shape in sampling]]
    assert int(runner._candidate_head.counts.fallbacks) == 0
    temps, top_k, top_p = runner._build_padded_sampling_params(
        0, num_reqs, logits, padded_num_reqs=num_bonus, pad_temperature=0.0
    )
    gen = torch.Generator().manual_seed(1)
    ref_bonus = _reference_bonus(
        ref_logits[bonus_idx.long()],
        temps,
        torch.rand((num_bonus, vocab), generator=gen),
        top_k,
        top_p,
    )
    ref_out = _eager(rs._random_rejection_sample_with_segment)(
        draft,
        ref_logits[target_idx.long()],
        md.draft_lengths,
        ref_bonus,
        segment,
        group,
        k,
        temps[segment],
        top_k[segment],
        top_p[segment],
        torch.rand((rows,), generator=gen),
        torch.rand((rows, vocab), generator=gen),
        rates,
        synthetic,
    )
    torch.testing.assert_close(out.long(), ref_out.long(), rtol=0, atol=0)
    if synthetic:
        # Each request keeps its first draft and stops at its second.
        assert out[:num_reqs, 0].tolist() == draft[:num_drafts:k].tolist()
        assert out[:num_reqs, k].tolist() == [rs.PLACEHOLDER_TOKEN_ID] * num_reqs
    elif stop:
        # The first tokens of requests 0 and 2 are their masked rows'
        # runners-up.
        assert out[[0, 2], 0].tolist() == runner_up[[0, 2 * (k + 1)]].tolist()


@pytest.mark.parametrize("start", [0, 2])
@pytest.mark.parametrize("full_bucket", [False, True])
@pytest.mark.parametrize("synthetic", [False, True])
@pytest.mark.parametrize("gathered_logits", [False, True])
@pytest.mark.parametrize("kc", KCS)
def test_sample_verify_chunk_forwards_its_draws_and_sampling_params(
    monkeypatch, kc, gathered_logits, synthetic, full_bucket, start
):
    """`sample_verify_chunk` hands the program its chunk's candidate width,
    each request's temperature, top_k and top_p (per request, then per draft
    row) and the uniforms (one per candidate) and seed it draws from the
    sampling generator in the full path's order: bonus, accept and recovery
    uniforms, then the seed. The rates are the
    accept uniforms, or in synthetic mode each draft position's conditional
    rate. Padding rows and padding draft slots are greedy; a ``full_bucket``
    has no padding row, and its padding slots' segment id (the request
    count) is past the tables. A chunk that starts at request ``start``
    takes its own requests' parameters, not the earlier ones'."""
    from vllm_torchtpu.layers.adapter.sample import candidate_sampling as adapter
    from vllm_torchtpu.runner import candidate_sampling, tpu_runner
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    class Taken(Exception):
        pass

    seen = {}

    def take(*args, **kwargs):
        seen.update(args=args, kwargs=kwargs)
        raise Taken

    monkeypatch.setattr(candidate_sampling, "candidate_verify_decisions", take)
    monkeypatch.setattr(candidate_sampling, "gathered_verify_decisions", take)
    monkeypatch.setattr(tpu_runner, "stage_h2d_upload", lambda _runner, t: t)
    tp, shard, k, num_reqs = 2, MIN_SHARD, 2, 3
    num_bonus = num_reqs if full_bucket else num_reqs + 1
    vocab, rows = tp * shard, num_reqs * k + 2  # two padding slots
    segment = torch.tensor([0, 0, 1, 1, 2, 2, num_reqs, num_reqs])
    group = torch.tensor([0, 1, 0, 1, 0, 1, 0, 0], dtype=torch.int32)
    md = types.SimpleNamespace(
        draft_token_ids=torch.arange(rows, dtype=torch.int32) + 5,
        bonus_logits_indices=torch.arange(num_bonus, dtype=torch.int32),
        target_logits_indices=torch.arange(rows, dtype=torch.int32),
        segment_ids=segment,
        group_indices=group,
    )
    rates = torch.tensor([0.25, 0.75])
    bounds = torch.tensor([0, shard], dtype=torch.int32)
    head = types.SimpleNamespace(
        tp_size=tp, org_vocab_size=vocab, num_embeddings_per_partition=shard
    )
    runner = types.SimpleNamespace(
        _candidate_head=candidate_sampling.CandidateHead(
            owner=types.SimpleNamespace(lm_head=head),
            bounds=bounds,
            gathered_logits=gathered_logits,
        ),
        rejection_sampler=types.SimpleNamespace(
            synthetic_mode=synthetic, synthetic_conditional_rates=rates
        ),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=k),
        vocab_size=vocab,
        input_batch=types.SimpleNamespace(
            # Requests of earlier chunks (``start`` of them), then the chunk's:
            # sampled with top_k and top_p, greedy (top_k unset), sampled.
            temperature_cpu_tensor=torch.tensor([0.9, 0.3][:start] + [0.5, 0.0, 1.5]),
            top_k_cpu_tensor=torch.tensor(
                [11, 13][:start] + [3, vocab, 7], dtype=torch.int32
            ),
            top_p_cpu_tensor=torch.tensor([0.6, 0.9][:start] + [0.75, 1.0, 0.5]),
        ),
        **_staging_state(),
    )
    runner._build_padded_sampling_params = functools.partial(
        TPUModelRunner._build_padded_sampling_params, runner
    )
    width = vocab if gathered_logits else shard
    logits = torch.randn((rows, width)).to(torch.bfloat16)
    with pytest.raises(Taken):
        candidate_sampling.sample_verify_chunk(
            runner,
            adapter.CandidateLogits(logits, kc),
            md,
            start,
            start + num_reqs,
            torch.Generator().manual_seed(7),
            None,
        )

    ref = torch.Generator().manual_seed(7)
    bonus_u = torch.rand((num_bonus, kc), generator=ref)
    accept_u = torch.rand((rows,), generator=ref)
    recover_u = torch.rand((rows, kc), generator=ref)
    seed = (torch.rand(2, generator=ref) * (1 << 24)).to(torch.int32)
    # The padding request: temperature 0, top_k 0, top_p 1.
    temps = torch.tensor([[0.5], [0.0], [1.5], [0.0]], dtype=torch.bfloat16)
    top_k = torch.tensor([[3], [0], [7], [0]], dtype=torch.int32)
    top_p = torch.tensor([[0.75], [1.0], [0.5], [1.0]])
    temps, top_k, top_p = temps[:num_bonus], top_k[:num_bonus], top_p[:num_bonus]
    # The padding slots read the last row, at temperature 0.
    slots = [0, 0, 1, 1, 2, 2, num_bonus - 1, num_bonus - 1]
    slot_temps = torch.tensor(
        [[0.5], [0.5], [0.0], [0.0], [1.5], [1.5], [0.0], [0.0]],
        dtype=torch.bfloat16,
    )
    expected = (
        md.draft_token_ids,
        temps,
        top_k,
        top_p,
        slot_temps,
        top_k[slots],
        top_p[slots],
        bonus_u,
        accept_u,
        recover_u,
        rates[group.long()] if synthetic else accept_u,
        seed,
    )
    args, kwargs = seen["args"], seen["kwargs"]
    # The chunk's logits and the indices of its bonus and verified rows, then
    # (on a rank's shard) the shard bounds.
    assert args[0] is logits
    assert args[1] is md.bonus_logits_indices
    assert args[2] is md.target_logits_indices
    if gathered_logits:
        assert kwargs == dict(
            vocab_size=vocab,
            num_shards=tp,
            shard_width=shard,
            kc=kc,
            synthetic=synthetic,
        )
    else:
        assert args[3] is bounds
        assert kwargs == dict(vocab_size=vocab, kc=kc, synthetic=synthetic)
    sampling = args[3:] if gathered_logits else args[4:]
    assert len(sampling) == len(expected)
    for got, want in zip(sampling, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_selected_shard_logits_keep_the_rank_shard():
    """`compute_selected_shard_logits` projects the selected rows with the
    candidate head's processor and skips its vocabulary gather."""
    from vllm_torchtpu.runner import candidate_sampling
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    seen = {}

    def processor(head, hidden_states, bias, skip_gather=False):
        seen.update(head=head, bias=bias, skip_gather=skip_gather)
        return hidden_states * 2

    head = types.SimpleNamespace(bias=None)
    runner = types.SimpleNamespace(
        _candidate_head=candidate_sampling.CandidateHead(
            owner=types.SimpleNamespace(lm_head=head, logits_processor=processor),
            bounds=torch.zeros(2, dtype=torch.int32),
        )
    )
    hidden = torch.arange(12.0).reshape(6, 2)
    out = _eager(TPUModelRunner.compute_selected_shard_logits)(
        runner, hidden, torch.tensor([4, 1], dtype=torch.int32)
    )
    assert torch.equal(out, hidden[[4, 1]] * 2)
    assert seen == {"head": head, "bias": None, "skip_gather": True}


@pytest.mark.parametrize("gathered_logits", [False, True])
def test_local_logits_are_warmed_at_every_verify_logits_length(
    monkeypatch, gathered_logits
):
    """Only verify chunks compute local logits, on final_logits_indices, whose
    length reaches max_num_reqs x (K + 1) rows (32 requests x 4 positions =
    128 here), past every request padding. A gathered-logits head computes
    none."""
    from vllm_torchtpu.runner import candidate_sampling
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    calls = []
    runner = types.SimpleNamespace(
        _candidate_head=candidate_sampling.CandidateHead(
            owner=object(), bounds=torch.zeros(2), gathered_logits=gathered_logits
        ),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=3),
        num_tokens_paddings=[16, 32, 64, 128, 256, 512],
        num_reqs_paddings=[8, 16, 32],
        max_num_reqs=32,
        model_config=types.SimpleNamespace(get_hidden_size=lambda: 4),
        _hidden_states_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        compute_selected_shard_logits=lambda h, i: calls.append(
            (h.shape[0], i.shape[0])
        ),
    )
    for name in (
        "_max_spec_verify_len",
        "_spec_verify_warm_pairs",
        "_spec_verify_bucket_reachable",
    ):
        setattr(runner, name, functools.partial(getattr(TPUModelRunner, name), runner))
    monkeypatch.setattr(candidate_sampling, "synchronize_tensors", lambda _t: None)
    candidate_sampling.precompile_local_logits(runner)
    lengths = (16, 32, 64, 128)
    assert calls == [
        (t, n)
        for t in runner.num_tokens_paddings
        for n in lengths
        if n <= t and not gathered_logits
    ]


@pytest.mark.parametrize("gathered_logits", [False, True])
def test_verify_warms_every_candidate_width_at_every_shape(
    monkeypatch, gathered_logits
):
    """The verify warms both candidate widths at every verify shape, on
    logits as wide as `chunk_logits` keeps them: this rank's shard, or under
    DP the vocabulary."""
    from vllm_torchtpu.runner import candidate_sampling

    seen = []
    head = types.SimpleNamespace(
        org_vocab_size=4 * 8192, num_embeddings_per_partition=8192
    )
    runner = types.SimpleNamespace(
        _candidate_head=candidate_sampling.CandidateHead(
            owner=types.SimpleNamespace(lm_head=head),
            bounds=torch.zeros(2),
            gathered_logits=gathered_logits,
        ),
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.bfloat16,
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        _spec_verify_warm_pairs=lambda: [(16, 8), (32, 8)],
        _get_sampling_generator=lambda: None,
    )
    monkeypatch.setattr(
        candidate_sampling,
        "sample_verify_chunk",
        lambda _runner, chunk, md, *_args: seen.append(
            (
                tuple(chunk.logits.shape),
                chunk.logits.dtype,
                md.bonus_logits_indices.shape[0],
                chunk.width,
            )
        ),
    )
    monkeypatch.setattr(candidate_sampling, "synchronize_tensors", lambda _t: None)
    candidate_sampling.precompile_verify(runner)
    width = 4 * 8192 if gathered_logits else 8192
    assert seen == [
        ((n, width), torch.bfloat16, 8, kc) for n in (16, 32) for kc in (64, 128)
    ]


def test_padding_rows_take_pad_temperature(monkeypatch):
    from vllm_torchtpu.runner import tpu_runner

    monkeypatch.setattr(tpu_runner, "stage_h2d_upload", lambda _runner, t: t)
    runner = types.SimpleNamespace(
        vocab_size=100,
        input_batch=types.SimpleNamespace(
            temperature_cpu_tensor=torch.tensor([0.7, 0.0]),
            top_k_cpu_tensor=torch.tensor([20, 100], dtype=torch.int32),
            top_p_cpu_tensor=torch.tensor([0.9, 1.0]),
        ),
    )
    logits = torch.zeros((1, 8), dtype=torch.bfloat16)
    temps, top_k, top_p = tpu_runner.TPUModelRunner._build_padded_sampling_params(
        runner, 0, 2, logits, padded_num_reqs=4, pad_temperature=0.0
    )
    # Padding rows take temperature 0; an unset top_k (the vocabulary size)
    # stays 0.
    assert temps.dtype == torch.bfloat16 and temps.shape == (4, 1)
    assert temps.view(-1).tolist()[1:] == [0.0, 0.0, 0.0]
    assert top_k.view(-1).tolist() == [20, 0, 0, 0]
    assert top_p.view(-1).tolist()[2:] == [1.0, 1.0]


class _VerifyHooks(ModelHooks):
    def sample_verify_chunk(self, runner, chunk):
        return None


class _VerifyLogitsHooks(ModelHooks):
    def verify_logits(
        self,
        runner,
        scheduler_output,
        hidden_states,
        logits_indices,
        md=None,
        cur_start_idx=0,
        cur_end_idx=0,
    ):
        return None


class _OtherHooks(ModelHooks):
    def on_load(self, runner):
        pass


@pytest.mark.parametrize(
    "change",
    [
        None,
        "other_hooks",
        "dp",
        "greedy_drafts",
        "tp32",
        "sampled_drafts",
        "verify_hooks",
        "verify_logits_hooks",
        "pp",
        "dcp",
        "refused",
        "processor_vocab",
        "small_shard",
        "end_not_buffer",
        "fp32",
        "fp16_model",
    ],
)
def test_resolve_arms_only_heads_the_program_supports(monkeypatch, change):
    """A model whose hooks compute or sample its verify chunks keeps them;
    hooks that leave verify alone do not turn the path off. DP8 x TP4 with
    EP lockstep (a world of 32 ranks) arms with the gathered logits, and
    the head admission is not asked to refuse lockstep; pipeline, prefill or
    decode context parallelism keeps the path off, and so does a DSpark
    drafter that samples its drafts (draft_sample_method="probabilistic"),
    whose verify reads their distribution q. Qwen3.x's vocabulary arms at
    TP32 (7760-column shards). A shard the narrow width's selection takes but
    the wide one's does not (``small_shard``) keeps the path off."""
    from vllm_torchtpu.runner import candidate_sampling, distributed_sampling
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    tp, width = 4, MIN_SHARD
    if change == "small_shard":
        width = MIN_SHARD - 16
        assert cs.level1_lanes(width, NARROW_CANDIDATES) > 0
    elif change == "tp32":
        tp, width = 32, 248320 // 32
    head = types.SimpleNamespace(
        num_embeddings_per_partition=width,
        tp_rank=1,
        tp_size=tp,
        org_vocab_size=tp * width,
        org_vocab_start_index=torch.tensor(width),
        org_vocab_end_index=(
            2 * width if change == "end_not_buffer" else torch.tensor(2 * width)
        ),
    )
    owner = types.SimpleNamespace(
        lm_head=head,
        logits_processor=types.SimpleNamespace(
            head_dtype=torch.float32 if change == "fp32" else None,
            org_vocab_size=tp * width - (8 if change == "processor_vocab" else 0),
        ),
    )

    def vocab_shard_head_owner(_model, dp_lockstep):
        if dp_lockstep:
            return None, "expert-parallel data parallelism is enabled"
        return (None, "refused") if change == "refused" else (owner, None)

    monkeypatch.setattr(
        distributed_sampling, "vocab_shard_head_owner", vocab_shard_head_owner
    )
    drafter = None
    if change in ("greedy_drafts", "sampled_drafts"):
        drafter = object.__new__(DSparkProposer)
        drafter.probabilistic = change == "sampled_drafts"
    runner = types.SimpleNamespace(
        speculative_config=object(),
        drafter=drafter,
        _distributed_sampling_owner=None,
        parallel_config=types.SimpleNamespace(
            data_parallel_size=8 if change == "dp" else 1,
            # TP x PP x PCP: a stage of a pipeline (or context) of two.
            world_size=2 * tp if change == "pp" else tp,
            tensor_parallel_size=tp,
            # DCP reuses the TP ranks: world_size stays TP x PP x PCP.
            decode_context_parallel_size=2 if change == "dcp" else 1,
            enable_expert_parallel=change == "dp",
        ),
        model=object(),
        _dp_lockstep_enabled=lambda: change == "dp",
        model_config=types.SimpleNamespace(
            dtype=torch.float16 if change == "fp16_model" else torch.bfloat16
        ),
    )
    hooks = {
        "other_hooks": _OtherHooks,
        "verify_hooks": _VerifyHooks,
        "verify_logits_hooks": _VerifyLogitsHooks,
    }.get(change or "")
    if hooks is not None:
        runner.model_hooks = hooks()
    warnings = []
    monkeypatch.setattr(
        candidate_sampling.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args),
    )
    got = candidate_sampling.resolve(runner)
    if change in (None, "other_hooks", "dp", "greedy_drafts", "tp32"):
        assert got is not None and got.owner is owner
        assert got.gathered_logits is (change == "dp")
        assert got.bounds.dtype == torch.int32
        assert got.bounds.tolist() == [width, 2 * width]
        assert not warnings
    else:
        assert got is None
        # The warning names the setting it ignores.
        assert len(warnings) == 1
        assert "tpu_vocab_parallel_sampling=all for speculative verify" in warnings[0]
        if change in ("fp32", "fp16_model"):
            assert "logits are not bfloat16" in warnings[0]
            # With distributed spec verify armed, refusal notes that other
            # non-greedy modes still use sharded spec verify.
            warnings.clear()
            runner._distributed_sampling_owner = object()
            assert candidate_sampling.resolve(runner) is None
            assert len(warnings) == 1
            assert "sharded spec verify" in warnings[0]


@pytest.mark.parametrize("tail", [0, 100])
def test_resolve_refuses_an_empty_last_shard_on_every_rank(monkeypatch, tail):
    """A vocabulary of at most (tp - 1) shards leaves the last shard empty
    (vLLM clamps its start to the vocabulary size). Every rank refuses, those
    whose shard starts at rank x width included, so the TP group agrees on
    the verify path. ``tail``: 0 fills three of four shards, else the third
    holds ``tail`` tokens."""
    from vllm_torchtpu.runner import candidate_sampling, distributed_sampling

    tp, width = 4, 64 * 128
    vocab = (2 if tail else 3) * width + tail
    owners = []
    for rank in range(tp):
        start, end = min(rank * width, vocab), min((rank + 1) * width, vocab)
        head = types.SimpleNamespace(
            num_embeddings_per_partition=width,
            tp_rank=rank,
            tp_size=tp,
            org_vocab_size=vocab,
            org_vocab_start_index=torch.tensor(start),
            org_vocab_end_index=torch.tensor(end),
        )
        processor = types.SimpleNamespace(head_dtype=None, org_vocab_size=vocab)
        owners.append(types.SimpleNamespace(lm_head=head, logits_processor=processor))
    warnings = []
    monkeypatch.setattr(
        candidate_sampling.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args),
    )
    for owner in owners:
        monkeypatch.setattr(
            distributed_sampling,
            "vocab_shard_head_owner",
            lambda _model, dp_lockstep, owner=owner: (owner, None),
        )
        runner = types.SimpleNamespace(
            speculative_config=object(),
            drafter=None,
            _distributed_sampling_owner=None,
            parallel_config=types.SimpleNamespace(
                data_parallel_size=1,
                world_size=tp,
                tensor_parallel_size=tp,
                decode_context_parallel_size=1,
            ),
            model=object(),
            model_config=types.SimpleNamespace(dtype=torch.bfloat16),
        )
        assert candidate_sampling.resolve(runner) is None
    assert len(warnings) == tp
    assert all("the last vocab shard is empty" in w for w in warnings)


class _HeadShard(torch.nn.Module):
    """Rank 1 of a TP2 LM head as the TPU VocabParallelEmbedding patch
    registers it: [shard, hidden] rows, or [hidden, shard] (``transposed``,
    as an FP8 head stores them), and its bounds as buffers."""

    def __init__(self, shard, hidden=8, *, transposed=False, num_added=0):
        super().__init__()
        self.tp_rank, self.tp_size = 1, 2
        self.num_embeddings = self.org_vocab_size = 2 * shard
        self.num_embeddings_per_partition = shard
        weight = torch.zeros(shard, hidden, dtype=torch.bfloat16)
        self.weight = weight.T.contiguous() if transposed else weight
        self.bias = None
        self.shard_indices = types.SimpleNamespace(
            org_vocab_start_index=shard,
            num_org_vocab_padding=0,
            num_added_elements=num_added,
        )
        self.register_buffer("org_vocab_start_index", torch.tensor(shard))
        self.register_buffer("org_vocab_end_index", torch.tensor(2 * shard))
        self.register_buffer("num_org_vocab_padding", torch.tensor(0))
        self.quant_method = types.SimpleNamespace(
            apply=lambda layer, x, bias=None: x @ layer.weight.T
        )


class _HeadOwner(torch.nn.Module):
    """A model whose compute_logits is the plain logits processor call."""

    def __init__(self, head, *, logits_as_input=False):
        super().__init__()
        from vllm.model_executor.layers import logits_processor as lp_module

        self.lm_head = head
        with patch.object(
            lp_module,
            "get_current_vllm_config",
            return_value=types.SimpleNamespace(model_config=None),
        ):
            self.logits_processor = lp_module.LogitsProcessor(
                head.org_vocab_size, logits_as_input=logits_as_input
            )

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)


@pytest.mark.parametrize(
    "case,reason",
    [
        (None, None),
        # An FP8 head stores [hidden, shard]: the shard width is
        # num_embeddings_per_partition, not the weight's first dimension.
        ("transposed", None),
        ("logits_as_input", "logits_as_input=True"),
        ("added_vocab", "added vocabulary"),
        ("start_not_buffer", "not registered as buffers"),
        ("end_not_buffer", "not registered as buffers"),
    ],
)
def test_resolve_refuses_heads_the_shard_admission_refuses(monkeypatch, case, reason):
    """The head admission `tpu_vocab_parallel_sampling` shares, on a real
    logits processor: heads whose logits or shard bounds a rank cannot take
    from its own shard keep the full logits, with the reason logged."""
    from vllm_torchtpu.runner import candidate_sampling

    head = _HeadShard(
        MIN_SHARD,
        transposed=case == "transposed",
        num_added=4 if case == "added_vocab" else 0,
    )
    for name in ("start", "end"):
        if case == f"{name}_not_buffer":
            buffer = f"org_vocab_{name}_index"
            value = int(getattr(head, buffer))
            del head._buffers[buffer]
            setattr(head, buffer, value)
    owner = _HeadOwner(head, logits_as_input=case == "logits_as_input")
    warnings = []
    monkeypatch.setattr(
        candidate_sampling.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args),
    )
    runner = types.SimpleNamespace(
        drafter=None,
        _distributed_sampling_owner=None,
        parallel_config=types.SimpleNamespace(
            data_parallel_size=1,
            world_size=2,
            tensor_parallel_size=2,
            decode_context_parallel_size=1,
        ),
        model=owner,
        model_config=types.SimpleNamespace(dtype=torch.bfloat16),
    )
    got = candidate_sampling.resolve(runner)
    if reason is None:
        assert got is not None and got.owner is owner
        assert got.bounds.tolist() == [MIN_SHARD, 2 * MIN_SHARD]
        assert not warnings
    else:
        assert got is None
        assert len(warnings) == 1 and reason in warnings[0]


def test_candidate_rejection_output_counts_chunks_that_fell_back():
    """The candidate verify's rejection output: the assembled tokens, and the
    fallback count plus one when the program's candidates were not exact."""
    args = (
        torch.tensor([3, 4], dtype=torch.int32),  # drafts
        torch.tensor([1, 0], dtype=torch.int32),  # the second rejected
        torch.tensor([8, 9], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32),
        torch.tensor([5], dtype=torch.int32),
        torch.tensor([0, 0]),
        torch.tensor([0, 1], dtype=torch.int32),
    )
    fallbacks = torch.tensor(2, dtype=torch.int32)
    run = _eager(rs.candidate_rejection_output)
    for exact, count in ((1, 2), (0, 3)):
        tokens, got = run(*args, torch.tensor(exact, dtype=torch.int32), fallbacks, 2)
        assert tokens.tolist() == [[3, 9, rs.PLACEHOLDER_TOKEN_ID]]
        assert got.dtype == torch.int32 and int(got) == count


@contextlib.contextmanager
def _records_at(logger, level):
    """The records `logger` emits with its level set to `level` (vLLM's
    loggers do not propagate to pytest's caplog handler)."""
    records = []
    handler = logging.Handler(logging.DEBUG)
    handler.emit = records.append
    old_level, old_disable = logger.level, logging.root.manager.disable
    logger.addHandler(handler)
    logger.setLevel(level)
    logging.disable(logging.NOTSET)
    try:
        yield records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logging.disable(old_disable)


@pytest.mark.parametrize("level", [logging.INFO, logging.DEBUG])
def test_step_counts_are_logged_every_interval(monkeypatch, level):
    """Candidate steps by width and full-logits steps are counted (all-greedy
    steps are neither) and logged every COUNT_LOG_STEPS counted steps; the
    chunks that fell back are read from the device only at DEBUG."""
    from vllm_torchtpu.runner import candidate_sampling

    monkeypatch.setattr(candidate_sampling, "COUNT_LOG_STEPS", 4)
    reads = []
    head = candidate_sampling.CandidateHead(owner=object(), bounds=torch.zeros(2))
    head.counts.fallbacks = types.SimpleNamespace(item=lambda: reads.append(1) or 1)
    runner = types.SimpleNamespace(
        _candidate_head=head,
        input_batch=types.SimpleNamespace(all_greedy=False),
    )
    with _records_at(candidate_sampling.logger, level) as records:
        for width, all_greedy, sharded_verify in (
            (64, False, False),
            (None, True, False),  # all greedy: not counted
            (None, False, True),  # distributed spec verify: not full_logits
            (None, False, False),
            (128, False, False),
            (64, False, False),
        ):
            runner.input_batch.all_greedy = all_greedy
            candidate_sampling.count_step(runner, width, sharded_verify=sharded_verify)
    assert head.counts.candidates == {64: 2, 128: 1}
    assert head.counts.sharded_verify == 1
    assert head.counts.full_logits == 1
    lines = [r.getMessage() for r in records if "spec steps" in r.getMessage()]
    counts = "candidates_k64=1 candidates_k128=1 sharded_verify=1 full_logits=1"
    if level == logging.DEBUG:
        assert lines == [
            f"Candidate sampling | non-greedy spec steps: {counts}, verify chunks "
            "that fell back: 1"
        ]
        assert reads == [1]
    else:
        assert lines == [f"Candidate sampling | non-greedy spec steps: {counts}"]
        assert not reads


@pytest.mark.parametrize("gathered", [False, True])
def test_each_candidate_width_is_a_program_of_its_own(monkeypatch, gathered):
    """The mesh and the gathered ops are named by their candidate width, so
    the narrow and the wide programs take their own compile cache keys."""
    from vllm_torchtpu.layers.adapter.sample import candidate_sampling as adapter

    names = []
    monkeypatch.setattr(
        adapter,
        "pallas",
        types.SimpleNamespace(jax_op=lambda name, *_a, **_kw: names.append(name)),
    )
    monkeypatch.setattr(adapter, "get_tp_mesh", lambda: types.SimpleNamespace(size=4))
    for kc in KCS:
        if gathered:
            adapter._get_gathered_op.__wrapped__(248320, 4, 62080, kc, False)
        else:
            adapter._get_op.__wrapped__(248320, kc, False)
    prefix = (
        "pallas::candidate_verify_gathered_v248320_n4_w62080"
        if gathered
        else "pallas::candidate_verify_v248320_tp4"
    )
    assert names == [f"{prefix}_k64_s0", f"{prefix}_k128_s0"]
