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
full-vocabulary draws at its candidate ids, and the in-program fallback gets
them in place of ``full_vocab_uniforms``. The vocab-parallel ranks are
emulated with ``jax.vmap`` over a named axis, so the gather and the in-program
fallback run as on the TP group; ``verify_gathered`` runs as one rank does on
the gathered logits. Bonus tokens and the rejection sampler's output must match
bitwise.
"""

import contextlib
import functools
import types
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.layers.core import candidate_sampling as cs
from vllm_torchtpu.runner import min_tokens
from vllm_torchtpu.runner.model_adapters import ModelHooks

K = 3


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


def _case(
    seed,
    *,
    tp=4,
    shard=64 * 128,  # the narrowest multiple of 128 shard_width_supported admits
    num_reqs=6,
    temp=0.7,
    top_k=20,
    top_p=0.8,
    greedy_frac=0.0,
    ties=0,
    synthetic=False,
    force_full=False,
    bonus_u_dtype=torch.float32,
    vocab_pad=0,
    gathered=False,
    stop=False,
    peak=None,
):
    """The reference outputs, then the program's: ``verify_local`` on the
    emulated ranks, or ``verify_gathered`` on the whole rows (``gathered``).
    The last ``vocab_pad`` columns of the last shard are vocabulary padding.
    ``stop``: both run on the logits min_tokens masks, after the drafts are
    drawn. ``peak`` = (d, m): every row's largest logit, then m logits d
    below it."""
    rng = np.random.default_rng(seed)
    vocab = tp * shard - vocab_pad
    rows = num_reqs * (K + 1) + 2  # padded logits length
    logits = torch.from_numpy(
        (rng.normal(size=(rows, vocab)) * 3).astype(np.float32)
    ).to(torch.bfloat16)
    if ties:
        logits[:, :ties] = float(logits.max()) - 0.5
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

    kc = 64
    width = kc * tp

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
    select = jax.jit(
        jax.vmap(lambda x, b: cs.shard_candidates(x, b, kc)[2], in_axes=(0, 0))
    )

    def candidate_ids(rows):
        """The program's candidate ids [rows, kc x tp]: each rank's
        ``shard_candidates`` ids, shard-major."""
        ids = np.asarray(select(shards(rows), bounds)).transpose(1, 0, 2)
        return torch.from_numpy(ids.reshape(rows.shape[0], width).astype(np.int64))

    # Every candidate gets the uniform the full-vocabulary path draws for its
    # token.
    bonus_u = torch.gather(u_b, 1, candidate_ids(logits[bonus_idx]))
    recover_u = torch.gather(u_r, 1, candidate_ids(logits[target_idx]))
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
        torch.zeros(2, dtype=torch.int32),
    ]
    operands = [shards(logits[bonus_idx]), shards(logits[target_idx]), bounds]
    operands += [jnp.broadcast_to(_to_jax(t)[None], (tp, *t.shape)) for t in replicated]
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(
                cs,
                "full_vocab_uniforms",
                lambda *_args: (_to_jax(u_b), _to_jax(u_r)),
            )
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
    bonus = torch.from_numpy(bonus.copy())
    out = rs.assemble_rejection_output(
        torch.from_numpy(accepted.copy()) != 0,
        torch.from_numpy(recovered.copy()),
        draft,
        num_draft,
        bonus,
        segment,
        group,
        K,
    )
    return ref_bonus, ref_out, bonus, out, int(exact)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(
    "kwargs,exact",
    [
        (dict(), 1),  # temperature 0.7, top_p 0.8, top_k 20
        (dict(temp=0.6, top_p=0.95), 1),
        (dict(top_p=1.0), 1),
        (dict(top_k=1), 1),
        (dict(top_k=48), 1),
        (dict(temp=0.05, top_p=0.5, top_k=5), 1),
        (dict(greedy_frac=0.5), 1),  # mixed greedy / sampled requests
        (dict(synthetic=True), 1),
        (dict(ties=30), 1),  # ties at the cutoff that fit the candidates
        (dict(ties=70), 0),  # ties that fill shard 0's candidates
        (dict(top_k=0), 0),  # no top-k: the full-vocabulary path
        (dict(force_full=True, temp=0.6, top_p=0.95), 0),
        (dict(force_full=True, temp=1.0, top_p=1.0, top_k=0), 0),
        (dict(bonus_u_dtype=torch.bfloat16), 1),  # bonus noise in bf16
        (dict(shard=64 * 128 - 64), 1),  # not a multiple of 128 columns
        (dict(shard=64 * 128 - 64, force_full=True), 0),
        (dict(force_full=True, bonus_u_dtype=torch.bfloat16), 0),
        # The bf16 probabilities of a bonus row's top 12 sum to 0.996 < top_p
        # in any summation order: no top-p threshold is one of its values.
        (dict(temp=1.0, top_k=12, top_p=0.999, peak=(1.125, 11)), 0),
    ],
)
def test_candidates_match_full_vocabulary_sampler(seed, kwargs, exact):
    ref_bonus, ref_out, bonus, out, got_exact = _case(seed, **kwargs)
    assert got_exact == exact
    torch.testing.assert_close(bonus.long(), ref_bonus.long(), rtol=0, atol=0)
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize(
    "kwargs,exact",
    [
        (dict(), 1),
        (dict(top_k=48, top_p=0.95), 1),
        (dict(greedy_frac=0.5), 1),
        (dict(synthetic=True), 1),
        (dict(ties=70), 0),  # ties that fill shard 0's candidates
        (dict(force_full=True, temp=0.6, top_p=0.95), 0),
        (dict(shard=64 * 128 - 64), 1),  # not a multiple of 128 columns
        (dict(vocab_pad=5), 1),  # the last shard ends before its width
        (dict(vocab_pad=5, force_full=True), 0),
        (dict(stop=True), 1),  # stop tokens below min_tokens at -inf
        (dict(stop=True, top_k=48, top_p=0.95), 1),
        (dict(stop=True, force_full=True), 0),
    ],
)
def test_gathered_logits_decide_as_the_rank_shards(seed, kwargs, exact):
    """``verify_gathered`` on the gathered rows (a TP group smaller than the
    world) takes the candidates, draws and branch of ``verify_local`` on the
    ranks' shards, and matches the full-vocabulary sampler, also on logits
    with stop tokens masked below min_tokens."""
    ref_bonus, ref_out, bonus, out, got_exact = _case(seed, gathered=True, **kwargs)
    _, _, shard_bonus, shard_out, shard_exact = _case(seed, **kwargs)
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


def _collectives(jaxpr, in_cond=False) -> set[tuple[str, bool]]:
    """(name, inside a cond) of every collective in a jaxpr, its sub-jaxprs
    (cond branches, shard_map and jit bodies) included."""
    found = set()
    for eqn in jaxpr.eqns:
        if eqn.primitive.name in _COLLECTIVES:
            found.add((eqn.primitive.name, in_cond))
        for param in eqn.params.values():
            for sub in param if isinstance(param, (list, tuple)) else (param,):
                sub = getattr(sub, "jaxpr", sub)
                if hasattr(sub, "eqns"):
                    found |= _collectives(sub, in_cond or eqn.primitive.name == "cond")
    return found


def test_gathered_program_has_no_collective():
    """Under DP the program, fallback branch included, communicates with no
    rank, so a candidate step issues only the full path's collectives (its
    logits all-gather) and DP engines need not agree on the path. The mesh
    program (the control) all-gathers the candidates and, in the fallback
    branch, the logits."""
    vocab, tp, rows, num_bonus = 2 * 64 * 128, 2, 8, 2
    f32, i32 = jnp.float32, jnp.int32
    replicated = [
        jnp.zeros((rows,), i32),  # draft
        jnp.ones((num_bonus, 1), jnp.bfloat16),
        jnp.ones((num_bonus, 1), i32),
        jnp.ones((num_bonus, 1), f32),
        jnp.ones((rows, 1), jnp.bfloat16),
        jnp.ones((rows, 1), i32),
        jnp.ones((rows, 1), f32),
        jnp.zeros((num_bonus, 64 * tp), f32),  # bonus_u
        jnp.zeros((rows,), f32),
        jnp.zeros((rows, 64 * tp), f32),  # recover_u
        jnp.zeros((rows,), f32),
        jnp.zeros((2,), i32),
    ]
    gathered = jax.make_jaxpr(
        functools.partial(
            cs.verify_gathered,
            num_shards=tp,
            shard_width=vocab // tp,
            kc=64,
            vocab_size=vocab,
            synthetic=False,
        )
    )(
        jnp.zeros((rows, vocab), jnp.bfloat16),
        jnp.zeros((num_bonus,), i32),
        jnp.zeros((rows,), i32),
        *replicated,
    )
    assert "cond" in {eqn.primitive.name for eqn in gathered.jaxpr.eqns}
    assert _collectives(gathered.jaxpr) == set()

    shard = vocab // tp
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("tp",))
    local_draws = {7: (num_bonus, 64), 9: (rows, 64)}  # one shard's candidates
    control = jax.make_jaxpr(
        functools.partial(
            cs.candidate_verify,
            mesh=mesh,
            axis="tp",
            kc=64,
            vocab_size=shard,
            synthetic=False,
        )
    )(
        jnp.zeros((1, num_bonus, shard), jnp.bfloat16),
        jnp.zeros((1, rows, shard), jnp.bfloat16),
        jnp.asarray([[0, shard]], i32),
        *(
            jnp.zeros((1, *local_draws[n]), f32) if n in local_draws else a[None]
            for n, a in enumerate(replicated)
        ),
    )
    assert {("all_gather", False), ("all_gather", True)} <= _collectives(control.jaxpr)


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


def test_rows_exact_needs_every_shard_boundary_below_cutoff():
    cutoff = jnp.asarray([1.0, 1.0, 1.0, 1.0])
    scaled_boundary = jnp.asarray(
        [[0.5, 0.9], [1.0, 0.5], [0.5, 0.5], [2.0, 2.0]], jnp.float32
    )
    is_greedy = jnp.asarray([False, False, False, True])
    top_k = jnp.asarray([[20], [20], [0], [20]], jnp.int32)
    got = cs.rows_exact(scaled_boundary, is_greedy, top_k, cutoff)
    assert np.asarray(got).tolist() == [True, False, False, True]
    # A sampled row whose top-p threshold is not one of its values falls back;
    # a greedy row does not read it.
    topp_ok = jnp.asarray([False, True, False, False])
    got = cs.rows_exact(scaled_boundary, is_greedy, top_k, cutoff, topp_ok)
    assert np.asarray(got).tolist() == [False, False, False, True]


@pytest.mark.parametrize("width", [128 * 72, 128 * 72 - 64])
@pytest.mark.parametrize("kind", ["normal", "integers", "flat", "stop"])
def test_shard_candidates_are_the_shard_top_kc(kind, width):
    """The candidates are kc of the shard's largest logits (as a multiset),
    no logit left out exceeds the smallest one, and ids point at them; a
    shard width that is not a multiple of 128 is padded inside. Stop tokens
    masked to -inf below min_tokens are never candidates and stay -inf in
    the shard the full-vocabulary fallback reads."""
    rng = np.random.default_rng(7)
    rows, kc, start = 6, 64, 1000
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
    masked, vals, ids, boundary, top, first = jax.jit(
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
        assert rest.max() <= vals[r].min() == float(boundary[r])
        assert int(first[r]) - start == int(np.argmax(xs[r]))
        assert float(top[r]) == xs[r].max()


@pytest.mark.parametrize("width", [128 * 72, 128 * 72 - 64])
def test_a_shard_of_minus_inf_logits_keeps_its_ids_on_its_columns(width):
    """A row whose logits are -inf across the shard: its maximum is -inf at
    the shard's first column, not a padding column past the shard's end, and
    its candidates are shard columns at the floor (finite after the one-hot
    gathers)."""
    rows, kc, start = 3, 64, 1000
    end = start + width - 5  # 5 padding columns
    logits = jnp.full((rows, width), -jnp.inf, jnp.bfloat16)
    _, vals, ids, boundary, top, first = jax.jit(
        functools.partial(cs.shard_candidates, kc=kc)
    )(logits, jnp.asarray([start, end], jnp.int32))
    assert np.isneginf(np.asarray(top.astype(jnp.float32))).all()
    assert np.asarray(first).tolist() == [start] * rows
    ids = np.asarray(ids)
    assert ((ids >= start) & (ids < end)).all()
    floor = float(jnp.finfo(jnp.bfloat16).min)
    np.testing.assert_array_equal(np.asarray(vals.astype(jnp.float32)), floor)
    np.testing.assert_array_equal(np.asarray(boundary.astype(jnp.float32)), floor)


@pytest.mark.parametrize("gathered", [False, True])
def test_rows_of_minus_inf_logits_take_ids_in_the_vocabulary(gathered):
    """Greedy rows whose logits are -inf across the padded last shard take
    their argmax over the vocabulary, token 0 when every logit is -inf (as
    torch.argmax does), never a padding column past the vocabulary end; on
    the emulated ranks' shards and on the gathered rows alike."""
    tp, shard, pad, kc = 2, 64 * 128, 5, 64
    vocab = tp * shard - pad
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, vocab)).astype(np.float32)
    x[0] = -np.inf  # every logit masked
    x[1, shard:] = -np.inf  # the last shard's logits
    logits = jnp.asarray(x).astype(jnp.bfloat16)
    want = np.argmax(np.asarray(logits.astype(jnp.float32)), axis=-1)
    assert want[0] == 0 and want[1] < shard
    n = x.shape[0]
    idx = jnp.arange(n, dtype=jnp.int32)
    draft = jnp.zeros((n,), jnp.int32)
    temps = jnp.zeros((n, 1), jnp.bfloat16)  # greedy
    top_k = jnp.full((n, 1), 20, jnp.int32)
    top_p = jnp.ones((n, 1), jnp.float32)
    u = jnp.full((n, kc * tp), 0.5, jnp.float32)
    half = jnp.full((n,), 0.5, jnp.float32)
    seed = jnp.zeros((2,), jnp.int32)
    # Every logits row is a bonus row and a verified row.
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
        bonus, accepted, recovered, exact = (np.asarray(o) for o in outs)
    else:
        shards = (
            jnp.pad(logits, ((0, 0), (0, pad))).reshape(n, tp, shard).transpose(1, 0, 2)
        )
        bounds = jnp.asarray([[0, shard], [shard, vocab]], jnp.int32)
        run = jax.jit(
            jax.vmap(
                functools.partial(
                    cs.verify_local,
                    axis="tp",
                    kc=kc,
                    vocab_size=vocab,
                    synthetic=False,
                ),
                axis_name="tp",
            )
        )
        operands = [shards, shards, bounds]
        operands += [jnp.broadcast_to(a[None], (tp, *a.shape)) for a in replicated]
        bonus, accepted, recovered, exact = (np.asarray(o)[0] for o in run(*operands))
    assert int(exact) == 1
    assert bonus.tolist() == recovered.tolist() == want.tolist()
    assert accepted.tolist() == (want == 0).astype(np.int32).tolist()


def test_packed_ag_matches_unpacked_bitwise():
    """Verify packed 1-AG verify_local matches the 5-AG path bitwise,
    including -inf rows whose padded candidates produce id == -1."""
    tp, kc, shard, pad, n = 2, 8, 128 * 8, 37, 6
    vocab = tp * shard - pad
    rng = np.random.default_rng(11)
    logits = rng.standard_normal((n, vocab), dtype=np.float32) * 3.0
    logits[0, :] = -np.inf  # all -inf row exercises -1 padded candidate ids
    logits[1, :5] = 20.0  # exact ties across first columns
    logits = jnp.asarray(logits, jnp.bfloat16)
    shards = (
        jnp.pad(logits, ((0, 0), (0, pad))).reshape(n, tp, shard).transpose(1, 0, 2)
    )
    bounds = jnp.asarray([[0, shard], [shard, vocab]], jnp.int32)
    draft = jnp.zeros((n,), jnp.int32)
    temps = jnp.array([0.0, 0.0, 1.0, 0.7, 1.2, 0.8], jnp.float32)[:, None]
    top_k = jnp.full((n, 1), 20, jnp.int32)
    top_p = jnp.full((n, 1), 0.95, jnp.float32)
    u = jnp.asarray(rng.uniform(size=(n, kc * tp)).astype(np.float32))
    acc_u = jnp.asarray(rng.uniform(size=(n,)).astype(np.float32))
    rates = jnp.full((n,), 0.5, jnp.float32)
    seed = jnp.array([3, 7], jnp.int32)
    replicated = [
        draft,
        temps,
        top_k,
        top_p,
        temps,
        top_k,
        top_p,
        u,
        acc_u,
        u,
        rates,
        seed,
    ]
    operands = [shards, shards, bounds] + [
        jnp.broadcast_to(a[None], (tp, *a.shape)) for a in replicated
    ]

    def run(packed):
        fn = jax.jit(
            jax.vmap(
                functools.partial(
                    cs.verify_local,
                    axis="tp",
                    kc=kc,
                    vocab_size=vocab,
                    synthetic=False,
                    packed_ag=packed,
                ),
                axis_name="tp",
            )
        )
        return tuple(np.asarray(o) for o in fn(*operands))

    want = run(False)
    got = run(True)
    for w, g in zip(want, got):
        np.testing.assert_array_equal(g, w)


@pytest.mark.parametrize("value,enabled", [(None, False), ("1", True), ("0", False)])
def test_candidate_sampling_is_off_unless_switched_on(monkeypatch, value, enabled):
    from vllm_torchtpu import envs

    if value is None:
        monkeypatch.delenv("TPU_CANDIDATE_SAMPLING", raising=False)
    else:
        monkeypatch.setenv("TPU_CANDIDATE_SAMPLING", value)
    assert envs.environment_variables["TPU_CANDIDATE_SAMPLING"]() is enabled


@pytest.mark.parametrize(
    "change,expected",
    [
        (None, True),  # every request keeps top_k 20
        ("mixed_greedy", True),  # greedy requests need no top_k
        ("top_k_max", True),
        ("all_greedy", False),
        ("no_top_k", False),
        ("top_k_above_max", False),
        ("logprobs", False),
        ("logprob_token_ids", False),
        ("structured", False),
    ],
)
def test_candidates_only_when_every_request_keeps_few_tokens(change, expected):
    from vllm_torchtpu.layers.adapter.sample.candidate_sampling import MAX_TOP_K
    from vllm_torchtpu.runner import candidate_sampling

    temps = torch.tensor([0.7, 0.7, 0.7, 0.0])  # the last slot is unused
    top_k = torch.tensor([20, 20, 20, 0], dtype=torch.int32)
    if change == "mixed_greedy":
        temps[1], top_k[1] = 0.0, 0
    elif change == "top_k_max":
        top_k[2] = MAX_TOP_K
    elif change == "no_top_k":  # the batch stores the vocabulary size
        top_k[2] = 151936
    elif change == "top_k_above_max":
        top_k[2] = MAX_TOP_K + 1
    input_batch = types.SimpleNamespace(
        all_greedy=change == "all_greedy",
        max_num_logprobs=5 if change == "logprobs" else None,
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
    assert candidate_sampling.step_eligible(input_batch, requests) is expected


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

    monkeypatch.setattr(candidate_sampling, "step_eligible", lambda *_args: True)
    runner = types.SimpleNamespace(
        _candidate_head=None
        if case == "unarmed"
        else candidate_sampling.CandidateHead(
            owner=object(), bounds=torch.zeros(2), gathered_logits=gathered_logits
        ),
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
    eligible = TPUModelRunner._candidate_sampling_step_eligible(runner)
    assert eligible is (case is None or (case == "min_tokens" and gathered_logits))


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
    runner, local, md, gen = object(), torch.zeros(2, 3), object(), object()
    min_toks = {1: (4, 0, (2,), False)}
    out = TPUModelRunner._sample_spec_verify_chunk(
        runner,
        CandidateLogits(local),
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
    assert calls == [(runner, local, md, 1, 3, gen, min_toks)]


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
        _min_tokens_shared_stop_where=False,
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
    for chunk_logits in (logits, CandidateLogits(logits)):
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
            runner, logits, md, start, start + 3, None, min_toks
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
    got = candidate_sampling.chunk_logits(runner, hidden, indices)
    kind = "full" if gathered_logits else "local"
    assert got == CandidateLogits(kind)
    assert calls == [(kind, hidden, indices)]


@pytest.mark.parametrize("synthetic", [False, True])
@pytest.mark.parametrize(
    "gathered_logits,stop", [(False, False), (True, False), (True, True)]
)
def test_sample_verify_chunk_runs_the_program_on_the_rank_shard(
    monkeypatch, gathered_logits, stop, synthetic
):
    """`runner/candidate_sampling.sample_verify_chunk` with the runner's
    padded sampling params, the adapter's operand packing, the program (the
    shard_map entry on a one-device mesh, or under DP ``verify_gathered`` on
    the full logits of two shards) and `candidate_rejection_output`. Every
    request is greedy or keeps top_k = 1, so each draw is decided and the
    tokens equal the full-logits sampler's for any uniforms. ``stop``: under
    DP, requests below min_tokens get the full sampler's tokens on the
    logits with their stop tokens masked. ``synthetic``: the rejection
    sampler's conditional rates by draft position, 1 then 0, accept every
    first draft and reject every second."""
    from vllm_torchtpu.layers.adapter.sample import candidate_sampling as adapter
    from vllm_torchtpu.runner import candidate_sampling, tpu_runner
    from vllm_torchtpu.runner.speculative_decoding_manager import SpecDecodeMetadata
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    tp = 2 if gathered_logits else 1
    vocab, k, num_reqs, num_bonus, rows = tp * 64 * 128, 2, 3, 4, 16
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

    def get_op(vocab_size, synthetic):
        run = jax.jit(
            functools.partial(
                cs.candidate_verify,
                mesh=mesh,
                axis="tp",
                kc=adapter.CANDIDATES_PER_SHARD,
                vocab_size=vocab_size,
                synthetic=synthetic,
            )
        )

        def op(*operands):
            ops.append([tuple(t.shape) for t in operands])
            outs = run(*(_to_jax(t) for t in operands))
            assert len(outs) == adapter.NUM_RESULTS
            return [torch.from_numpy(np.asarray(o).copy()) for o in outs]

        return op

    def get_gathered_op(vocab_size, num_shards, shard_width, synthetic):
        run = jax.jit(
            functools.partial(
                cs.verify_gathered,
                num_shards=num_shards,
                shard_width=shard_width,
                kc=adapter.CANDIDATES_PER_SHARD,
                vocab_size=vocab_size,
                synthetic=synthetic,
            )
        )

        def op(*operands):
            ops.append([tuple(t.shape) for t in operands])
            outs = run(*(_to_jax(t) for t in operands))
            assert len(outs) == adapter.NUM_RESULTS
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
    runner.spec_gather_bonus_and_target_logits = functools.partial(
        _eager(TPUModelRunner.spec_gather_bonus_and_target_logits), runner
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
            runner, logits, md, 0, num_reqs, None, min_toks
        )

    width = adapter.candidate_width(tp)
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
        rank = [(1, num_bonus, vocab), (1, rows, vocab), (1, 2)]
        assert ops == [rank + [(1, *shape) for shape in sampling]]
    temps, top_k, top_p = runner._build_padded_sampling_params(
        0, num_reqs, logits, padded_num_reqs=num_bonus, pad_top_k=1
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
def test_verify_is_warmed_at_the_width_chunk_logits_keep(monkeypatch, gathered_logits):
    """The verify warms on logits as wide as `chunk_logits` keeps them: this
    rank's shard, or under DP the vocabulary."""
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
        lambda _runner, logits, md, *_args: seen.append(
            (tuple(logits.shape), logits.dtype, md.bonus_logits_indices.shape[0])
        ),
    )
    monkeypatch.setattr(candidate_sampling, "synchronize_tensors", lambda _t: None)
    candidate_sampling.precompile_verify(runner)
    width = 4 * 8192 if gathered_logits else 8192
    assert seen == [((n, width), torch.bfloat16, 8) for n in (16, 32)]


def test_padding_rows_take_pad_top_k(monkeypatch):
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
        runner, 0, 2, logits, padded_num_reqs=4, pad_top_k=1
    )
    # An unset top_k (the vocabulary size) stays 0; padding rows take 1.
    assert top_k.view(-1).tolist() == [20, 0, 1, 1]
    assert temps.dtype == torch.bfloat16 and temps.shape == (4, 1)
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
        "no_spec",
        "sampled_drafts",
        "verify_hooks",
        "verify_logits_hooks",
        "pp",
        "refused",
        "offset",
        "processor_vocab",
        "narrow",
        "fp32",
    ],
)
def test_resolve_arms_only_heads_the_program_supports(monkeypatch, change):
    """A model whose hooks compute or sample its verify chunks keeps them;
    hooks that leave verify alone do not turn the path off. DP8 x TP4 with
    EP lockstep (a world of 32 ranks) arms with the gathered logits, and
    the head admission is not asked to refuse lockstep; pipeline or context
    parallelism keeps the path off, and so does a DSpark drafter that samples
    its drafts (draft_sample_method="probabilistic"), whose verify reads
    their distribution q."""
    from vllm_torchtpu.runner import candidate_sampling, distributed_sampling
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    width = 63 if change == "narrow" else 64 * 128
    head = types.SimpleNamespace(
        shard_indices=types.SimpleNamespace(
            org_vocab_start_index=width + (64 if change == "offset" else 0)
        ),
        num_embeddings_per_partition=width,
        tp_rank=1,
        tp_size=4,
        org_vocab_size=4 * width,
        org_vocab_start_index=torch.tensor(width),
        org_vocab_end_index=torch.tensor(2 * width),
    )
    owner = types.SimpleNamespace(
        lm_head=head,
        logits_processor=types.SimpleNamespace(
            head_dtype=torch.float32 if change == "fp32" else None,
            org_vocab_size=4 * width - (8 if change == "processor_vocab" else 0),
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
        speculative_config=None if change == "no_spec" else object(),
        drafter=drafter,
        parallel_config=types.SimpleNamespace(
            data_parallel_size=8 if change == "dp" else 1,
            # TP x PP x PCP: a stage of a pipeline (or context) of two.
            world_size=8 if change == "pp" else 4,
            tensor_parallel_size=4,
            enable_expert_parallel=change == "dp",
        ),
        model=object(),
        _dp_lockstep_enabled=lambda: change == "dp",
        model_config=types.SimpleNamespace(dtype=torch.bfloat16),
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
    if change in (None, "other_hooks", "dp", "greedy_drafts"):
        assert got is not None and got.owner is owner
        assert got.gathered_logits is (change == "dp")
        assert got.bounds.dtype == torch.int32
        assert got.bounds.tolist() == [width, 2 * width]
        assert not warnings
    else:
        assert got is None
        # The switched-on path names the setting it ignores.
        assert len(warnings) == 1 and "TPU_CANDIDATE_SAMPLING" in warnings[0]


def test_switch_reaches_ray_workers():
    # Every TP rank must take the same verify path.
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    assert "TPU_CANDIDATE_SAMPLING" in TpuPlatform.additional_env_vars


@pytest.mark.parametrize(
    "tp,shard_width",
    [(8, 31040), (16, 15520), (32, 7760)],
)
def test_shard_candidates_supports_tp8_tp16_tp32_widths(tp, shard_width):
    """Unaligned / narrow shards (e.g. vocab=248320 over TP=32 -> 7760 cols,
    61 chunks < kc=64) pad to >= kc*128 with padding masked to -1 and never
    chosen, matching exact top-kc logits and tie-breaking."""
    from vllm_torchtpu.layers.adapter.sample.candidate_sampling import (
        CANDIDATES_PER_SHARD,
        shard_width_supported,
    )

    kc = CANDIDATES_PER_SHARD
    assert shard_width_supported(shard_width) is True
    assert shard_width_supported(kc - 1) is False
    assert shard_width_supported(kc) is True

    rng = np.random.default_rng(100 + tp)
    rows = 4
    logits_np = (rng.normal(size=(rows, shard_width)) * 2.0).astype(np.float32)
    # Row 0: peak in the unaligned tail beyond the last full 128-lane chunk.
    tail_col = shard_width - 3
    logits_np[0, tail_col] = 50.0
    # Row 1: exact ties spanning aligned and tail chunks past kc.
    logits_np[1, :40] = 12.0
    logits_np[1, shard_width - 40 :] = 12.0
    # Row 2: fewer than kc finite logits (rest -inf) to test -1 padding mask.
    logits_np[2, :] = -np.inf
    logits_np[2, :10] = np.arange(10, dtype=np.float32)
    # Row 3: all -inf.
    logits_np[3, :] = -np.inf

    logits_bf16 = jnp.asarray(logits_np).astype(jnp.bfloat16)
    start = shard_width  # non-zero rank offset to verify bounds masking
    end = start + shard_width
    bounds = jnp.asarray([start, end], dtype=jnp.int32)
    x_ret, vals, ids, kth, top, first = cs.shard_candidates(logits_bf16, bounds, kc)

    assert x_ret.shape == (rows, shard_width)
    assert vals.shape == (rows, kc)
    assert ids.shape == (rows, kc)

    # Never emit an out-of-range id (only valid [start, end) or -1 mask).
    ids_np = np.asarray(ids)
    valid_mask = (ids_np >= start) & (ids_np < end)
    assert np.all(valid_mask | (ids_np == -1))

    # Row 0 must retain the tail peak and exact max/argmax.
    assert int(first[0]) == start + tail_col
    assert float(top[0]) == 50.0
    assert (start + tail_col) in ids_np[0]

    # Row 1 must retain kc valid tied candidates at 12.0 with no duplicates.
    row1_ids = ids_np[1]
    assert np.all((row1_ids >= start) & (row1_ids < end))
    assert len(set(row1_ids.tolist())) == kc
    assert np.all(np.asarray(vals[1], dtype=np.float32) == 12.0)

    # Row 2 has only 10 finite logits (rest are in-range -inf mapped to floor):
    # all 10 finite IDs must be retained, and every other slot is either an
    # in-range -inf column or -1 padding (never out-of-range).
    row2_ids = ids_np[2]
    row2_vals = np.asarray(vals[2], dtype=np.float32)
    finite_set = set(range(start, start + 10))
    assert finite_set.issubset(set(row2_ids.tolist()))
    floor_val = float(jnp.finfo(jnp.bfloat16).min)
    for tid, val in zip(row2_ids.tolist(), row2_vals.tolist()):
        if tid not in finite_set:
            assert tid == -1 or (start <= tid < end)
            assert val == floor_val

    # Row 3 (all -inf): first falls back to shard start, top is -inf.
    assert int(first[3]) == start
    assert np.isneginf(float(top[3]))

    # kth matches the minimum returned candidate value.
    assert np.array_equal(np.asarray(kth), np.min(np.asarray(vals), axis=-1))
