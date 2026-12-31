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
full-vocabulary draws at its candidate ids. The vocab-parallel ranks are
emulated with ``jax.vmap`` over a named axis, so the gather and the in-program
fallback run as on the TP group. Bonus tokens and the rejection sampler's
output must match bitwise.
"""

import functools
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm import SamplingParams

from vllm_torchtpu.models.qwen4_exp.experimental.kernels import candidate_sampling as cs
from vllm_torchtpu.models.qwen4_exp.experimental.sample import rejection_sampler as rs
from vllm_torchtpu.runner.min_tokens import MinTokensTracker

K = 3


def _eager(fn):
    return getattr(fn, "_torchdynamo_orig_callable", fn)


def _reference_bonus(logits, temps, u, top_k, top_p):
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    runner = types.SimpleNamespace()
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
    shard=512,
    num_reqs=6,
    temp=0.7,
    top_k=20,
    top_p=0.8,
    greedy_frac=0.0,
    ties=0,
    synthetic=False,
    force_full=False,
):
    rng = np.random.default_rng(seed)
    vocab = tp * shard
    rows = num_reqs * (K + 1) + 2  # padded logits length
    logits = torch.from_numpy(
        (rng.normal(size=(rows, vocab)) * 3).astype(np.float32)
    ).to(torch.bfloat16)
    if ties:
        logits[:, :ties] = float(logits.max()) - 0.5
    bonus_idx = torch.arange(num_reqs, dtype=torch.int32) * (K + 1) + K
    target_idx = torch.arange(rows, dtype=torch.int32)
    draft = torch.from_numpy(rng.integers(0, vocab, rows).astype(np.int32))
    greedy_ids = logits.argmax(-1).to(torch.int32)
    draft = torch.where(torch.from_numpy(rng.random(rows) < 0.5), greedy_ids, draft)
    draft[-1] = -1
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
    u_b = torch.rand((num_reqs, vocab), generator=gen).to(torch.bfloat16)
    u_r = torch.rand((rows, vocab), generator=gen)
    accept_u = torch.rand((rows,), generator=gen)
    rates = torch.tensor([0.832, 0.692 / 0.832, 0.576 / 0.692])
    rates_t = rates[group.long()]

    ref_bonus = _reference_bonus(logits[bonus_idx], temps, u_b, top_k_r, top_p_r)
    ref_out = rs._random_rejection_sample_impl(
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
        return _to_jax(rows).reshape(rows.shape[0], tp, shard).transpose(1, 0, 2)

    bounds = jnp.asarray([[r * shard, (r + 1) * shard] for r in range(tp)], jnp.int32)
    local = functools.partial(
        cs.verify_local,
        axis="tp",
        kc=kc,
        vocab_size=vocab,
        synthetic=synthetic,
        force_full=force_full,
        full_uniforms=(_to_jax(u_b), _to_jax(u_r)),
    )
    run = jax.jit(jax.vmap(local, axis_name="tp"))

    def call(bonus_u, recover_u):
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

        def rep(t):
            return jnp.broadcast_to(_to_jax(t)[None], (tp, *t.shape))

        operands = [shards(logits), rep(bonus_idx), rep(target_idx), bounds]
        operands += [rep(t) for t in replicated]
        return run(*operands)

    # The candidate ids come first; then every candidate gets the uniform the
    # full-vocabulary path draws for its token.
    *_, ids_b, ids_t = call(
        torch.zeros((num_reqs, width), dtype=torch.bfloat16), torch.zeros((rows, width))
    )
    ids_b = torch.from_numpy(np.asarray(ids_b[0]).astype(np.int64))
    ids_t = torch.from_numpy(np.asarray(ids_t[0]).astype(np.int64))
    bonus, accepted, recovered, exact, _, _ = call(
        torch.gather(u_b, 1, ids_b), torch.gather(u_r, 1, ids_t)
    )
    for r in range(1, tp):  # every rank decides the same
        assert np.array_equal(np.asarray(bonus[r]), np.asarray(bonus[0]))
        assert np.array_equal(np.asarray(recovered[r]), np.asarray(recovered[0]))
    bonus = torch.from_numpy(np.asarray(bonus[0]).copy())
    out = rs.assemble_rejection_output(
        torch.from_numpy(np.asarray(accepted[0]).copy()) != 0,
        torch.from_numpy(np.asarray(recovered[0]).copy()),
        draft,
        num_draft,
        bonus,
        segment,
        group,
        K,
    )
    return ref_bonus, ref_out, bonus, out, int(exact[0])


@pytest.mark.cpu_test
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
    ],
)
def test_candidates_match_full_vocabulary_sampler(seed, kwargs, exact):
    ref_bonus, ref_out, bonus, out, got_exact = _case(seed, **kwargs)
    assert got_exact == exact
    torch.testing.assert_close(bonus.long(), ref_bonus.long(), rtol=0, atol=0)
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)


@pytest.mark.cpu_test
def test_rows_exact_needs_every_shard_boundary_below_cutoff():
    cutoff = jnp.asarray([1.0, 1.0, 1.0, 1.0])
    scaled_boundary = jnp.asarray(
        [[0.5, 0.9], [1.0, 0.5], [0.5, 0.5], [2.0, 2.0]], jnp.float32
    )
    is_greedy = jnp.asarray([False, False, False, True])
    top_k = jnp.asarray([[20], [20], [0], [20]], jnp.int32)
    got = cs.rows_exact(scaled_boundary, is_greedy, top_k, cutoff)
    assert np.asarray(got).tolist() == [True, False, False, True]


def _division_dtypes(jaxpr):
    """The operand dtypes of each division in a jaxpr, nested ones too."""
    seen = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "div":
            seen.append(tuple(str(v.aval.dtype) for v in eqn.invars))
        for param in eqn.params.values():
            # A param holds a nested jaxpr as a jaxpr, a closed jaxpr or a
            # tuple of them (lax.cond's branches).
            subs = param if isinstance(param, (tuple, list)) else (param,)
            for sub in subs:
                sub = getattr(sub, "jaxpr", sub)
                if hasattr(sub, "eqns"):
                    seen += _division_dtypes(sub)
    return seen


@pytest.mark.cpu_test
def test_bonus_scale_divides_in_float32_and_rounds_once():
    """The bonus rows' tempered logits are the float32 quotient rounded once
    to bf16, as in sampler_math.apply_temperature. Two logits one bf16 ulp
    apart at temperature 1.3 (bf16 1.296875): 7.8125 / 1.296875 = 6.024...
    rounds to 6.03125 and 7.78125 / 1.296875 is exactly 6.0, so top_k=1 keeps
    only the first, with draws that would pick the second. On CPU a bf16
    division gives the same values, so the test also checks the division's
    operand dtypes: compiled TPU programs do not all round a bf16 division
    the same way. The shard boundary check scales with the same function."""
    vals = jnp.asarray([[7.8125, 7.78125]], jnp.bfloat16)
    temps = jnp.asarray([[1.3]], jnp.bfloat16)
    assert float(temps[0, 0]) == 1.296875
    jaxpr = jax.make_jaxpr(cs._bonus_scale)(vals, temps).jaxpr
    assert _division_dtypes(jaxpr) == [("float32", "float32")]
    scaled = cs._bonus_scale(vals, temps)
    quotient = vals.astype(jnp.float32) / temps.astype(jnp.float32)
    assert scaled.dtype == jnp.bfloat16
    assert np.asarray(scaled.astype(jnp.float32)).tolist() == [[6.03125, 6.0]]
    np.testing.assert_array_equal(
        np.asarray(scaled.astype(jnp.float32)),
        np.asarray(quotient.astype(jnp.bfloat16).astype(jnp.float32)),
    )
    ids = jnp.asarray([[0, 1]], jnp.int32)
    top_k = jnp.asarray([[1]], jnp.int32)
    top_p = jnp.asarray([[1.0]], jnp.float32)
    # Draws that would sample the second token if the cut kept it.
    u = jnp.asarray([[0.01, 0.99]], jnp.bfloat16)
    for pairwise in (False, True):
        masked, cutoff, _ = cs.apply_top_k_top_p(scaled, top_k, top_p, pairwise)
        assert float(cutoff[0]) == 6.03125
        kept = np.asarray(masked.astype(jnp.float32)) > cs.MASKED_LOGIT_VALUE / 2
        assert kept.tolist() == [[True, False]]
        token, _, _ = cs.sample_bonus(
            vals, ids, ids[:, 0], temps, top_k, top_p, u, pairwise
        )
        assert int(token[0]) == 0
        # A shard whose smallest candidate is the second logit lies below
        # the cut, so the row's candidates are exact.
        boundary = cs._bonus_scale(vals[:, 1:], temps)
        exact = cs.rows_exact(boundary, jnp.asarray([False]), top_k, cutoff)
        assert np.asarray(exact).tolist() == [True]


@pytest.mark.cpu_test
@pytest.mark.parametrize("width", [128 * 40, 128 * 40 - 64])
@pytest.mark.parametrize("kind", ["normal", "integers", "flat", "masked"])
def test_shard_candidates_are_the_shard_top_kc(kind, width):
    """The candidates are kc of the shard's largest logits (as a multiset),
    no logit left out exceeds the smallest one, and ids point at them; a
    shard width that is not a multiple of 128 is padded inside. -inf logits
    are never candidates and stay -inf in the shard the full-vocabulary
    fallback reads."""
    rng = np.random.default_rng(7)
    rows, kc, start = 6, 64, 1000
    if kind == "normal":
        x = rng.normal(size=(rows, width)) * 3
    elif kind == "integers":  # heavy ties everywhere
        x = rng.integers(-20, 20, size=(rows, width)).astype(np.float64)
    elif kind == "masked":  # a few -inf logits, each row's maximum among them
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
    if kind == "masked":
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


@pytest.mark.cpu_test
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


@pytest.mark.cpu_test
def test_rows_of_minus_inf_logits_take_ids_in_the_vocabulary():
    """Greedy rows whose logits are -inf across the padded last shard take
    their argmax over the vocabulary, token 0 when every logit is -inf (as
    torch.argmax does), never a padding column past the vocabulary end."""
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
    replicated = [draft, temps, top_k, top_p, temps, top_k, top_p]
    replicated += [u, half, u, half, seed]
    shards = (
        jnp.pad(logits, ((0, 0), (0, pad))).reshape(n, tp, shard).transpose(1, 0, 2)
    )
    bounds = jnp.asarray([[0, shard], [shard, vocab]], jnp.int32)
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

    # Every logits row is a bonus row and a verified row.
    operands = [shards, rep(idx), rep(idx), bounds]
    operands += [rep(a) for a in replicated]
    bonus, accepted, recovered, exact, _, _ = (np.asarray(o)[0] for o in run(*operands))
    assert int(exact) == 1
    assert bonus.tolist() == recovered.tolist() == want.tolist()
    assert accepted.tolist() == (want == 0).astype(np.int32).tolist()


@pytest.mark.cpu_test
@pytest.mark.parametrize("kind", ["uniform", "ties", "extremes"])
def test_select_top_picks_the_k_largest_keys_in_position_order(kind):
    """The digit search finds the k-th largest key, and the one-hot holds the
    k largest keys (ties to the lowest positions) in position order."""
    rng = np.random.default_rng(3)
    for n in (7, 243, 1024):
        if kind == "uniform":
            keys = rng.integers(-(1 << 15), 1 << 15, (4, n))
        elif kind == "ties":
            keys = rng.integers(-3, 3, (4, n))
        else:
            keys = rng.choice([-(1 << 15), (1 << 15) - 1, 0, -1], (4, n))
        for k in sorted({1, min(64, n), n}):
            got = np.asarray(cs._kth_largest_key(jnp.asarray(keys, jnp.int32), k))
            np.testing.assert_array_equal(got, -np.sort(-keys, axis=1)[:, k - 1])
            onehot = np.asarray(cs._select_top(jnp.asarray(keys, jnp.int32), k))
            for r in range(keys.shape[0]):
                chosen = np.sort(np.argsort(-keys[r], kind="stable")[:k])
                want = np.zeros((k, n), bool)
                want[np.arange(k), chosen] = True
                np.testing.assert_array_equal(onehot[r], want)


@pytest.mark.cpu_test
def test_gather_candidates_matches_one_gather_per_array():
    tp, rows, kc = 4, 5, 8
    rng = np.random.default_rng(5)
    vals = jnp.asarray(rng.normal(size=(tp, rows, kc)), jnp.bfloat16)
    vals = vals.at[0, 0, 0].set(-0.0)  # a bit pattern a float compare would miss
    ids = jnp.asarray(rng.integers(0, 1 << 20, (tp, rows, kc)), jnp.int32)
    boundary = jnp.asarray(rng.normal(size=(tp, rows)), jnp.bfloat16)
    top = jnp.asarray(rng.normal(size=(tp, rows)), jnp.bfloat16)
    first = jnp.asarray(rng.integers(0, 1 << 20, (tp, rows)), jnp.int32)
    # Each picked logits row, some twice and one not at all.
    row_index = jnp.asarray([4, 0, 0, 2, 1, 4], jnp.int32)

    def separate(v, i, b, t, f):
        def gather(a):
            return jax.lax.all_gather(a, "tp", axis=1, tiled=True)[row_index]

        return (
            gather(v),
            gather(i),
            gather(b[:, None]),
            gather(t[:, None]),
            gather(f[:, None]),
        )

    def packed(v, i, b, t, f):
        return cs._gather_candidates(v, i, b, t, f, "tp", row_index)

    args = (vals, ids, boundary, top, first)
    want = jax.vmap(separate, axis_name="tp")(*args)
    got = jax.vmap(packed, axis_name="tp")(*args)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and g.shape == w.shape
        if g.dtype == jnp.bfloat16:
            g, w = (jax.lax.bitcast_convert_type(a, jnp.int16) for a in (g, w))
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w))


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "profile,enabled",
    [
        (None, False),
        ("agentx-c1", True),
        ("agentx-c4", True),
        ("agentx-c8", True),
        ("agentx-c16", True),
        ("agentx-c32", True),
        # The served reference config ran c48 without candidate sampling.
        ("agentx-c48", False),
    ],
)
def test_candidate_sampling_is_off_unless_the_profile_serves_it(profile, enabled):
    from types import SimpleNamespace

    from vllm_torchtpu.models.qwen4_exp.experimental import plan

    try:
        if profile is not None:
            plan.bind(
                SimpleNamespace(additional_config={"model_plan": {"profile": profile}})
            )
        assert plan.value("VLLM_TPU_CANDIDATE_SAMPLING") is enabled
    finally:
        plan.unbind()


@pytest.mark.cpu_test
def test_candidate_sampling_arms_on_the_qwen4_exp_lm_head(monkeypatch):
    """`Qwen4ExpForCausalLM.compute_logits` is a plain
    `logits_processor(lm_head, hidden_states)`, so the shared
    `resolve_head_owner` accepts it and `_init_candidate_sampling` arms
    (VLLM_TPU_CANDIDATE_SAMPLING: on) instead of logging it off."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from vllm.model_executor.layers import logits_processor as lp_module
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    from vllm_torchtpu.models.qwen4_exp.experimental.model import (
        Qwen4ExpForCausalLM,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import (
        RunnerSteps,
    )
    from vllm_torchtpu.runner import greedy_top_tokens

    vocab, tp_size, tp_rank = 1024, 8, 3
    width = vocab // tp_size

    class _Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_parameter("bias", None)
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.num_embeddings = vocab
            self.org_vocab_size = vocab
            self.num_embeddings_per_partition = width
            self.shard_indices = SimpleNamespace(
                org_vocab_start_index=tp_rank * width,
                org_vocab_end_index=(tp_rank + 1) * width,
            )

    class _Model(torch.nn.Module):
        compute_logits = Qwen4ExpForCausalLM.compute_logits

        def __init__(self):
            super().__init__()
            self.lm_head = _Head()
            with patch.object(
                lp_module,
                "get_current_vllm_config",
                return_value=SimpleNamespace(model_config=None),
            ):
                self.logits_processor = LogitsProcessor(vocab)

    model = _Model()
    assert greedy_top_tokens.resolve_head_owner(model, dp_lockstep=False) is model

    steps = SimpleNamespace(
        runner=SimpleNamespace(
            speculative_config=object(),
            lora_config=None,
            model=model,
            _dp_lockstep_enabled=lambda: False,
            device="cpu",
        ),
        _candidate_head=None,
        _candidate_bounds=None,
    )
    RunnerSteps._init_candidate_sampling(steps)
    assert steps._candidate_head is model.lm_head
    assert steps._candidate_bounds.tolist() == [tp_rank * width, (tp_rank + 1) * width]


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "change,expected",
    [
        (None, True),  # every request keeps top_k 20
        ("mixed_greedy", True),  # greedy requests need no top_k
        ("top_k_max", True),
        ("no_bounds", False),  # switched off or no vocab-parallel head
        ("all_greedy", False),
        ("no_top_k", False),
        ("top_k_above_max", False),
        ("logprobs", False),
        ("token_id_logprobs", False),  # logprob_token_ids without logprobs
        ("min_tokens", False),  # the candidate path applies no min_tokens mask
        ("min_tokens_elsewhere", True),  # a min_tokens request outside the batch
        ("thinking_budget", False),  # nor the thinking-budget processor
        ("structured", False),
    ],
)
def test_candidates_only_when_every_request_keeps_few_tokens(change, expected):
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import (
        RunnerSteps as TPUModelRunner,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.sample.candidate_sampling import (
        MAX_TOP_K,
    )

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
    req_id_to_index = {"a": 0, "b": 1, "c": 2}
    min_toks = MinTokensTracker()
    if change in ("min_tokens", "min_tokens_elsewhere"):
        min_toks.add(
            "b" if change == "min_tokens" else "gone",
            SamplingParams(min_tokens=8, stop_token_ids=[7]),
        )
    runner = types.SimpleNamespace(
        _candidate_bounds=None if change == "no_bounds" else torch.tensor([0, 64]),
        _min_tokens=min_toks,
        # The runner's ThinkingBudgetTracker: `requests` maps each request
        # with an active budget to it.
        _thinking_budget=types.SimpleNamespace(
            requests={"c": 16} if change == "thinking_budget" else {}
        ),
        input_batch=types.SimpleNamespace(
            all_greedy=change == "all_greedy",
            max_num_logprobs=5 if change == "logprobs" else None,
            logprob_token_ids=(
                {"a": [3, 4]} if change == "token_id_logprobs" else {"a": []}
            ),
            req_id_to_index=req_id_to_index,
            num_reqs=3,
            temperature_cpu=temps.numpy(),  # InputBatch's numpy views
            top_k_cpu=top_k.numpy(),
        ),
    )
    scheduler_output = types.SimpleNamespace(
        has_structured_output_requests=change == "structured"
    )
    assert (
        _steps_call(TPUModelRunner._samples_candidates, runner, scheduler_output)
        is expected
    )


@pytest.mark.parametrize("pad", [0, 2])
@pytest.mark.parametrize("synthetic", [False, True])
def test_runner_operands_and_output_match_separate_ops(synthetic, pad):
    """The runner's candidate verify program builds the op's operands and the
    rejection output (_candidate_verify_operands / _candidate_verify_tokens)
    exactly as the separate draws, gathers and candidate_rejection_output do,
    from the same flat uniform draw. `pad` padded target slots (segment ==
    num_reqs, as a padded verify batch carries them) read the last request's
    row, as the TPU gather clamps the index."""
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import candidate as tr
    from vllm_torchtpu.models.qwen4_exp.experimental.sample.candidate_sampling import (
        NUM_OPERANDS,
    )

    g = torch.Generator().manual_seed(0)
    num_reqs, k, shard, width = 4, 3, 96, 64 * 2
    rows = num_reqs * (k + 1) + pad
    logits = torch.randn(rows, shard, generator=g).to(torch.bfloat16)
    bonus_idx = torch.arange(num_reqs) * (k + 1) + k
    target_idx = torch.cat(
        [
            (torch.arange(num_reqs)[:, None] * (k + 1) + torch.arange(k)).flatten(),
            torch.arange(num_reqs * (k + 1), rows),
        ]
    )
    slots = num_reqs * k + pad
    draft = torch.randint(0, 2 * shard, (slots,), generator=g, dtype=torch.int32)
    segment = torch.cat(
        [
            torch.arange(num_reqs).repeat_interleave(k),
            torch.full((pad,), num_reqs),
        ]
    )
    seg = segment.clamp(max=num_reqs - 1)
    group = torch.cat(
        [
            torch.arange(k, dtype=torch.int32).repeat(num_reqs),
            torch.zeros(pad, dtype=torch.int32),
        ]
    )
    temps = torch.rand(num_reqs, 1, generator=g).to(torch.bfloat16)
    top_k = torch.randint(1, 48, (num_reqs, 1), generator=g, dtype=torch.int32)
    top_p = torch.rand(num_reqs, 1, generator=g)
    bounds = torch.tensor([shard, 2 * shard], dtype=torch.int32)
    rates_table = torch.rand(k, generator=g) if synthetic else None
    n = tr._candidate_uniforms_count(num_reqs, draft.numel(), target_idx.numel(), width)
    u = torch.rand(n, generator=g)

    ops = tr._candidate_verify_operands(
        logits,
        bonus_idx,
        target_idx,
        bounds,
        draft,
        temps,
        top_k,
        top_p,
        segment,
        group,
        rates_table,
        u,
        width,
    )
    nb, na = num_reqs * width, num_reqs * width + draft.numel()
    nr = na + target_idx.numel() * width
    accept_u = u[nb:na]
    expected = (
        logits,
        bonus_idx.to(torch.int32),
        target_idx.to(torch.int32),
        bounds,
        draft,
        temps,
        top_k,
        top_p,
        temps[seg],
        top_k[seg],
        top_p[seg],
        u[:nb].reshape(num_reqs, width).to(torch.bfloat16),
        accept_u,
        u[na:nr].reshape(-1, width),
        rates_table[group.long()] if synthetic else accept_u,
        (u[nr:] * (1 << 24)).to(torch.int32),
    )
    assert len(ops) == len(expected) == NUM_OPERANDS
    for got, want in zip(ops, expected):
        assert got.shape == (1, *want.shape) and got.dtype == want.dtype
        assert torch.equal(got[0], want)

    accepted = torch.randint(0, 2, (1, draft.numel()), generator=g, dtype=torch.int32)
    recovered = torch.randint(
        0, 2 * shard, (1, draft.numel()), generator=g, dtype=torch.int32
    )
    bonus = torch.randint(0, 2 * shard, (1, num_reqs), generator=g, dtype=torch.int32)
    num_draft = torch.full((num_reqs,), k, dtype=torch.int32)
    out = tr._candidate_verify_tokens(
        (bonus, accepted, recovered), draft, num_draft, segment, group, k
    )
    ref = _eager(rs.candidate_rejection_output)(
        accepted[0], recovered[0], draft, num_draft, bonus[0], segment, group, k
    )
    assert torch.equal(out, ref)


def test_candidate_verify_fused_program_folds_neighbours(monkeypatch):
    """The fused program runs the verify on the LM head projection of
    `hidden[indices]` (VLLM_TPU_CANDIDATE_VERIFY_LOGITS) and leaves the read
    offsets as `_update_read_offsets_impl` does (VLLM_TPU_CANDIDATE_VERIFY_RO)."""
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import candidate as tr

    next_tokens = torch.tensor(
        [[5, 6, -1, -1], [7, -1, -1, -1], [1, 2, 3, 4]], dtype=torch.int32
    )
    seen = []

    def tokens(outs, *rest):
        return next_tokens

    monkeypatch.setattr(tr, "_tpu_compile", lambda fn: fn)
    monkeypatch.setattr(tr, "candidate_verify_op", lambda *a: lambda *ops: ops)
    monkeypatch.setattr(
        tr, "_candidate_verify_operands", lambda logits, *a: seen.append(logits) or ()
    )
    monkeypatch.setattr(tr, "_candidate_verify_tokens", tokens)
    tr._candidate_verify_fn.cache_clear()
    tr._candidate_verify_fused_program.cache_clear()
    try:
        weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        head = types.SimpleNamespace(
            quant_method=types.SimpleNamespace(
                apply=lambda layer, x, bias=None: x @ weight.T
            )
        )
        hidden = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        indices = torch.tensor([4, 0, 2], dtype=torch.int32)
        groups = [
            torch.tensor([3, 1, 0, 0], dtype=torch.int32),
            torch.tensor([6, 2, 0, 0], dtype=torch.int32),
        ]
        got = torch.full((8,), 9, dtype=torch.int32)
        want = got.clone()
        num_reqs = torch.tensor(2)
        args = (None,) * 13 + (2, 3)
        program = tr._candidate_verify_fused_program(100, False)
        no_seed = (None,) * 6
        out, offsets = program(
            got, groups, num_reqs, head, hidden, indices, *no_seed, *args
        )
        assert out is next_tokens
        assert torch.equal(seen[-1], hidden[indices.long()] @ weight.T)
        # This directory's scatter also returns the per-row offsets.
        want_offsets = tr._update_read_offsets_impl(want, groups, next_tokens, num_reqs)
        assert torch.equal(got, want)
        assert torch.equal(offsets, want_offsets)
        # Rows 0 and 1 keep 2 and 1 tokens; rows past num_reqs take 0.
        assert offsets.tolist() == [1, 0, 0, 0]
        assert got.tolist() == [0, 0, 0, 1, 9, 9, 1, 9]
        local = torch.ones(3, 3)
        none3 = (None,) * 3
        assert program(*none3, *none3, *no_seed, local, *args[1:]) is next_tokens
        assert seen[-1] is local
        # VLLM_TPU_CANDIDATE_VERIFY_SEED: the drafter's fused seed on the
        # verify output, reading the verify's draft lengths.
        from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
            _async_seed_inputs_impl,
        )

        draft_lengths = torch.tensor([3, 3, 3], dtype=torch.int32)
        seed = (
            torch.tensor([0, 4, 8, 12], dtype=torch.int32),
            torch.tensor(2),
            torch.arange(12, dtype=torch.int32),
            4,
            0,
            None,
        )
        verify_args = (local, *args[1:5], draft_lengths, *args[6:])
        out = program(*none3, *none3, *seed, *verify_args)
        want_seed = _async_seed_inputs_impl(next_tokens, draft_lengths, *seed)
        assert out[0] is next_tokens and len(out) == 1 + len(want_seed)
        for a, b in zip(out[1:], want_seed):
            assert torch.equal(a, b)
    finally:
        tr._candidate_verify_fn.cache_clear()
        tr._candidate_verify_fused_program.cache_clear()


def test_candidate_verify_fused_program_has_a_plain_signature(monkeypatch):
    """The fused program takes `_candidate_verify_fn`'s parameters by name (no
    `*args`), so `tpu_compile`'s direct dispatch stays enabled for it, and it
    hands every verify argument to the same op and output stages, in the same
    positions, as the plain verify program; the seed reads the verify's
    `draft_lengths` and the seed override."""
    import inspect

    from vllm_torchtpu.compilation import fast_dispatch
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import candidate as tr
    from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
        _async_seed_inputs_impl,
    )

    next_tokens = torch.tensor(
        [[5, 6, -1, -1], [7, -1, -1, -1], [1, 2, 3, 4]], dtype=torch.int32
    )
    compiled, op_args, token_args = [], [], []

    def compile_stub(fn):
        compiled.append(fn)
        return fn

    def tokens(outs, *rest):
        token_args.append(rest)
        return next_tokens

    monkeypatch.setattr(tr, "_tpu_compile", compile_stub)
    monkeypatch.setattr(tr, "candidate_verify_op", lambda *a: lambda *ops: ops)
    monkeypatch.setattr(
        tr, "_candidate_verify_operands", lambda *a: op_args.append(a) or ()
    )
    monkeypatch.setattr(tr, "_candidate_verify_tokens", tokens)
    tr._candidate_verify_fn.cache_clear()
    tr._candidate_verify_fused_program.cache_clear()
    try:
        program = tr._candidate_verify_fused_program(100, False)
        fn = compiled[-1]
        flags = fn.__code__.co_flags
        assert not flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)
        state = fast_dispatch.wrap(
            types.SimpleNamespace(_isolate_recompiles_id=0), fn
        )._fast_dispatch_state
        assert state["disabled"] is False
        verify = tr._candidate_verify_fn(100, False)
        verify_params = list(inspect.signature(verify).parameters)
        assert list(inspect.signature(fn).parameters)[12:] == verify_params

        # One distinct object per verify argument.
        args = tuple(torch.tensor([i]) for i in range(13)) + (2, 3)
        none3 = (None,) * 3
        no_seed = (None,) * 6
        assert program(*none3, *none3, *no_seed, *args) is next_tokens
        assert verify(*args) is next_tokens
        fused_ops, plain_ops = op_args[-2:]
        fused_tokens, plain_tokens = token_args[-2:]
        assert len(fused_ops) == len(plain_ops) == 13
        assert all(a is b for a, b in zip(fused_ops, plain_ops))
        assert len(fused_tokens) == len(plain_tokens) == 5
        assert all(a is b for a, b in zip(fused_tokens, plain_tokens))
        assert fused_tokens[1] is args[5]  # draft_lengths

        draft_lengths = torch.tensor([3, 3, 3], dtype=torch.int32)
        seed = (
            torch.tensor([0, 4, 8, 12], dtype=torch.int32),
            torch.tensor(2),
            torch.arange(12, dtype=torch.int32),
            4,
            3,
            torch.tensor([-1, 42, -1], dtype=torch.int32),
        )
        verify_args = (*args[:5], draft_lengths, *args[6:])
        out = program(*none3, *none3, *seed, *verify_args)
        want_seed = _async_seed_inputs_impl(next_tokens, draft_lengths, *seed)
        assert out[0] is next_tokens and len(out) == 1 + len(want_seed) == 6
        for a, b in zip(out[1:], want_seed):
            assert torch.equal(a, b)
        no_override = _async_seed_inputs_impl(next_tokens, draft_lengths, *seed[:5])
        assert not torch.equal(out[1], no_override[0])
    finally:
        tr._candidate_verify_fn.cache_clear()
        tr._candidate_verify_fused_program.cache_clear()


def test_update_read_offsets_impl_truncates_rows_and_clamps_empty_rows():
    """`_update_read_offsets_impl` with more sampler rows than slots (rows
    past the width are dropped) and an active row with no valid token (its
    offset clamps to 0), over two slot groups."""
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import candidate as tr

    next_tokens = torch.tensor([[-1, -1, -1], [4, 5, -1], [7, 8, 9]], dtype=torch.int32)
    groups = [
        torch.tensor([5, 3], dtype=torch.int32),
        torch.tensor([1, 0], dtype=torch.int32),
    ]
    read_offsets = torch.full((6,), 9, dtype=torch.int32)
    offsets = tr._update_read_offsets_impl(
        read_offsets, groups, next_tokens, torch.tensor(2)
    )
    assert offsets.tolist() == [0, 1]
    assert read_offsets.tolist() == [1, 0, 9, 1, 9, 0]
    # num_reqs 1: the second slot takes offset 0.
    read_offsets.fill_(9)
    offsets = tr._update_read_offsets_impl(
        read_offsets, groups, next_tokens, torch.tensor(1)
    )
    assert offsets.tolist() == [0, 0]
    assert read_offsets.tolist() == [0, 0, 9, 0, 9, 0]


def _bind_candidate_chunk(runner, runner_cls):
    """The runner steps dispatch a candidate chunk through
    `_sample_spec_verify_candidate_chunk`. The stub stands for both the
    steps object and its runner."""
    runner.runner = runner
    runner._sample_spec_verify_candidate_chunk = functools.partial(
        runner_cls._sample_spec_verify_candidate_chunk, runner
    )


def _steps_call(fn, runner, *args):
    """`fn` (a RunnerSteps method) on a stub that stands for both the steps
    object and its runner."""
    runner.runner = runner
    return fn(runner, *args)


def _verify_chunk(
    runner,
    logits,
    md,
    grammar_output,
    scheduler_output,
    start,
    end,
    all_greedy,
    generator,
):
    """`RunnerSteps.sample_verify_chunk`'s dispatch for one chunk."""
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import (
        RunnerSteps,
    )
    from vllm_torchtpu.runner.model_adapters import VerifyChunk

    runner.runner = runner
    return RunnerSteps._sample_owned_verify_chunk(
        runner,
        VerifyChunk(
            logits=logits,
            md=md,
            grammar_output=grammar_output,
            scheduler_output=scheduler_output,
            cur_start_idx=start,
            cur_end_idx=end,
            all_greedy=all_greedy,
            sampling_generator=generator,
        ),
    )


def test_candidate_chunk_folds_read_offsets_only_when_switched_on(monkeypatch):
    """The verify chunk hands the read offsets to the candidate program (and
    marks them applied) only with VLLM_TPU_CANDIDATE_VERIFY_RO, a device
    offset buffer and slot groups; otherwise the separate scatter runs."""
    from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import (
        RunnerSteps as TPUModelRunner,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.sample.candidate_sampling import (
        VocabShardLogits,
    )

    tpu_buffer = types.SimpleNamespace(device=types.SimpleNamespace(type="tpu"))
    cpu_buffer = types.SimpleNamespace(device=types.SimpleNamespace(type="cpu"))
    passed = []
    md = types.SimpleNamespace(draft_token_ids=object())
    groups_ = [torch.zeros(4, dtype=torch.int32)]
    cases = [
        (False, tpu_buffer, groups_, None),
        (True, cpu_buffer, groups_, None),
        (True, tpu_buffer, None, None),
        (True, tpu_buffer, groups_, (tpu_buffer, groups_, 2)),
    ]
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import main_features

    monkeypatch.setattr(
        main_features,
        "_current",
        main_features.SharedFeatures(fused_read_offset_update=True),
    )
    for flag, buffer, groups, expected in cases:
        set_features(monkeypatch, VLLM_TPU_CANDIDATE_VERIFY_RO=flag)
        runner = types.SimpleNamespace(
            mamba_slot_read_offsets=buffer,
            _fused_read_offsets=(groups, 2),
            _fused_read_offsets_applied=False,
            _fused_row_offsets=None,
        )
        runner._candidate_read_offsets = functools.partial(
            TPUModelRunner._candidate_read_offsets, runner
        )
        # With the fold the program also returns the per-row offsets.
        runner._sample_spec_verify_candidates = lambda *a: (
            passed.append(a[5]) or ("tokens" if a[5] is None else ("tokens", "offsets"))
        )
        _bind_candidate_chunk(runner, TPUModelRunner)
        out = _verify_chunk(
            runner, VocabShardLogits(local="L"), md, None, None, 0, 2, False, None
        )
        assert out == "tokens"
        assert passed[-1] == expected
        assert runner._fused_read_offsets_applied is (expected is not None)
        # The boundary state copies read the program's per-row offsets.
        assert runner._fused_row_offsets == (
            "offsets" if expected is not None else None
        )


def test_candidate_chunk_hands_hidden_rows_when_logits_deferred():
    """A VocabShardLogits without `local` reaches the verify as
    (hidden, indices) for the in-program projection."""
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import (
        RunnerSteps as TPUModelRunner,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.sample.candidate_sampling import (
        VocabShardLogits,
    )

    passed = []
    runner = types.SimpleNamespace(
        _candidate_read_offsets=lambda: None, _candidate_seed_args=lambda *a: None
    )
    runner._sample_spec_verify_candidates = lambda *a: passed.append(a) or "tokens"
    _bind_candidate_chunk(runner, TPUModelRunner)
    md = types.SimpleNamespace(draft_token_ids=object())
    hidden, indices = object(), object()
    deferred = VocabShardLogits(None, hidden, indices)
    _verify_chunk(runner, deferred, md, None, None, 0, 2, False, None)
    assert passed[-1][0] is None and passed[-1][6] == (hidden, indices)
    _verify_chunk(runner, VocabShardLogits("L"), md, None, None, 0, 2, False, None)
    assert passed[-1][0] == "L" and passed[-1][6] is None


@pytest.mark.parametrize(
    "flag, rows, device, expected",
    [
        (False, 8, "tpu", False),
        (True, 8, "tpu", True),
        (True, 8192, "tpu", False),
        (True, 8, "cpu", False),
    ],
)
def test_verify_projects_logits_only_on_verify_shaped_chunks(
    monkeypatch, flag, rows, device, expected
):
    from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import (
        RunnerSteps as TPUModelRunner,
    )

    set_features(monkeypatch, VLLM_TPU_CANDIDATE_VERIFY_LOGITS=flag)
    hidden = types.SimpleNamespace(
        shape=(rows, 2560), device=types.SimpleNamespace(type=device)
    )
    indices = types.SimpleNamespace(shape=(8,))
    assert TPUModelRunner._verify_projects_logits(hidden, indices) is expected


@pytest.mark.tpu_test
@pytest.mark.parametrize("rows", [8, 16, 32, 64])
def test_tpu_projection_in_verify_program_is_bitwise(rows):
    """VLLM_TPU_CANDIDATE_VERIFY_LOGITS: the LM head projection compiled into
    the program that builds the candidate operands gives the operands the
    separate projection program gives, bit for bit (served shard shapes:
    2560 hidden, 248320 / 8 vocab rows, bf16)."""
    import torch_tpu  # noqa: F401

    from vllm_torchtpu.models.qwen4_exp.experimental.runner import candidate as tr
    from vllm_torchtpu.models.qwen4_exp.experimental.sample.candidate_sampling import (
        candidate_width,
    )

    dev = torch.device("tpu")
    g = torch.Generator().manual_seed(rows)
    k, width = 3, candidate_width(8)
    num_reqs = rows // (k + 1)
    hidden = (torch.randn(rows, 2560, generator=g) * 0.5).to(torch.bfloat16).to(dev)
    weight = (torch.randn(31040, 2560, generator=g) * 0.02).to(torch.bfloat16).to(dev)
    indices = torch.randperm(rows, generator=g).to(torch.int32).to(dev)
    bonus_idx = (torch.arange(num_reqs) * (k + 1) + k).to(torch.int32).to(dev)
    target_idx = (
        (torch.arange(num_reqs)[:, None] * (k + 1) + torch.arange(k))
        .flatten()
        .to(torch.int32)
        .to(dev)
    )
    draft = torch.randint(0, 62080, (num_reqs * k,), generator=g, dtype=torch.int32)
    segment = torch.arange(num_reqs).repeat_interleave(k)
    group = torch.arange(k, dtype=torch.int32).repeat(num_reqs)
    temps = torch.rand(num_reqs, 1, generator=g).to(torch.bfloat16)
    top_k = torch.randint(1, 48, (num_reqs, 1), generator=g, dtype=torch.int32)
    top_p = torch.rand(num_reqs, 1, generator=g)
    bounds = torch.tensor([31040, 62080], dtype=torch.int32)
    n = tr._candidate_uniforms_count(num_reqs, draft.numel(), target_idx.numel(), width)
    u = torch.rand(n, generator=g)
    rest = [t.to(dev) for t in (bounds, draft, temps, top_k, top_p, segment, group)]
    u = u.to(dev)

    def operands(local):
        return tr._candidate_verify_operands(
            local, bonus_idx, target_idx, *rest, None, u, width
        )

    def project(hidden, indices, weight):
        selected = torch.index_select(hidden, 0, indices)
        return torch.nn.functional.linear(selected, weight)

    compile_ = functools.partial(
        torch.compile, backend="tpu", fullgraph=True, dynamic=False
    )
    separate = compile_(operands)(compile_(project)(hidden, indices, weight))
    fused = compile_(lambda h, i, w: operands(project(h, i, w)))(
        hidden, indices, weight
    )
    for a, b in zip(separate, fused):
        assert a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())


@pytest.mark.parametrize("read_offsets", [None, ("ro",)])
def test_candidate_chunk_stashes_the_folded_seed_for_the_drafter(
    monkeypatch, read_offsets
):
    """With seed arguments the verify returns (tokens, *seed outputs); the
    chunk returns the tokens and hands the seed to the drafter for the chunk
    whose draft inputs sample_tokens named. With the read-offset fold too the
    per-row offsets come first: they go to the boundary state copies, not to
    the drafter."""
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import (
        RunnerSteps as TPUModelRunner,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.sample.candidate_sampling import (
        VocabShardLogits,
    )

    stashed = []
    chunk = object()
    runner = types.SimpleNamespace(
        _candidate_read_offsets=lambda: read_offsets,
        _candidate_seed_args=lambda md, so: ("seed args",),
        _verify_seed_chunk=chunk,
        _fused_row_offsets=None,
        _fused_read_offsets_applied=False,
        _async_drafter=types.SimpleNamespace(
            stash_verify_seed=lambda *a: stashed.append(a)
        ),
    )
    offsets = () if read_offsets is None else ("offsets",)
    runner._sample_spec_verify_candidates = lambda *a: (
        "tokens",
        *offsets,
        "ids",
        "gather",
    )
    _bind_candidate_chunk(runner, TPUModelRunner)
    md = types.SimpleNamespace(draft_token_ids=object())
    out = _verify_chunk(
        runner,
        VocabShardLogits(None, "H", "I"),
        md,
        None,
        None,
        0,
        2,
        False,
        None,
    )
    assert out == "tokens"
    assert stashed == [(chunk, "tokens", ("ids", "gather"))]
    assert runner._fused_row_offsets == (None if read_offsets is None else "offsets")
    assert runner._fused_read_offsets_applied is (read_offsets is not None)


@pytest.mark.parametrize(
    "fused, partial_flag, discard, expected",
    [
        (False, False, [], None),
        (True, False, [], ("args", "lengths", None)),
        (True, False, [1], None),
        (True, False, [5], ("args", "lengths", None)),
        (True, True, [1], ("args", "lengths", ("override", (0,)))),
    ],
)
def test_verify_seed_args_follow_the_drafter_seed_rules(
    monkeypatch, fused, partial_flag, discard, expected
):
    """The drafter hands the verify the fused seed arguments only where
    `_prepare_draft_inputs` takes the fused seed: both seed flags on, and no
    partial-prefill row in the chunk unless VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL
    supplies the override."""
    from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
    from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
        Eagle3Proposer,
    )

    set_features(monkeypatch, VLLM_TPU_FUSED_ASYNC_DRAFT_SEED=True)
    set_features(monkeypatch, VLLM_TPU_DRAFT_SEED_FUSED=fused)
    set_features(monkeypatch, VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL=partial_flag)
    req = types.SimpleNamespace(num_computed_tokens=4, get_token_id=lambda n: 7)
    proposer = types.SimpleNamespace(
        runner=types.SimpleNamespace(
            input_batch=types.SimpleNamespace(req_ids=["a", "b", "c", "d"]),
            requests={r: req for r in "abcd"},
        ),
        _fused_seed_args=lambda chunk, num_draft, override: (
            "args",
            num_draft,
            override,
        ),
        # The branch's override takes {row: token} (rows in the chunk).
        _seed_override=lambda overrides, width: ("override", tuple(overrides)),
    )
    chunk = types.SimpleNamespace(draft_lengths="lengths", num_reqs=2, start_index=1)
    so = types.SimpleNamespace(num_scheduled_tokens=dict.fromkeys("abcd", 1))
    got = Eagle3Proposer.verify_seed_args(proposer, chunk, 2, discard, so)
    assert got == expected


def test_verify_seed_stash_keeps_only_this_steps_chunks():
    from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
        Eagle3Proposer,
    )

    old, cur = object(), object()
    proposer = types.SimpleNamespace(
        _verify_seeds={id(old): (old, "nt0", ())}, draft_chunks=[cur]
    )
    Eagle3Proposer.stash_verify_seed(proposer, cur, "nt1", ("seed",))
    assert proposer._verify_seeds == {id(cur): (cur, "nt1", ("seed",))}


@pytest.mark.parametrize("stacked", [False])  # no stacked walk on this branch
def test_ro_slot_group_shapes_cover_each_capacity(monkeypatch, stacked):
    """The read-offset fold is warmed at one [capacity] slot group per mamba
    KV group (deduplicated), for both request capacities, plus any recorded
    set; the stacked walk hands stacks instead, so only recorded sets."""
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import (
        RunnerSteps as TPUModelRunner,
    )

    # VLLM_TPU_STAGED_WALK_STACKED is not served (not ported): the runner
    # always hands slot groups.

    def group(gid, mamba):
        builder = types.SimpleNamespace(kv_cache_group_id=gid, is_mamba_group=mamba)
        return types.SimpleNamespace(metadata_builders=[builder])

    runner = types.SimpleNamespace(
        _unified_kv_layout=True,
        attn_groups=[
            [group(0, False)],
            [group(1, True), group(1, True)],
            [group(2, True)],
        ],
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=8,
        _ro_group_shapes={16: {((16,), (16,), (16,))}},
    )
    shapes = _steps_call(TPUModelRunner._ro_slot_group_shapes, runner)
    expected = {((16,), (16,), (16,))}
    if not stacked:
        expected |= {((16,), (16,)), ((8,), (8,))}
    assert shapes == expected
    runner.attn_groups = [[group(0, False)]]
    runner._ro_group_shapes = {}
    assert _steps_call(TPUModelRunner._ro_slot_group_shapes, runner) == set()


@pytest.mark.cpu_test
@pytest.mark.parametrize("seed", range(6))
def test_dense_rejection_output_matches_scatter_assembly(seed):
    """assemble_rejection_output_dense (the candidate verify program's
    assembly) gives assemble_rejection_output's tokens on spec-decode
    metadata: per-request draft counts 0..K, padded slots with the batch
    size as segment, any accept / recover pattern."""
    g = torch.Generator().manual_seed(seed)
    k = 3
    for batch in (1, 2, 4, 8):
        num_draft = torch.randint(0, k + 1, (batch,), generator=g, dtype=torch.int32)
        if seed % 2:
            num_draft[:] = k  # steady decode: every request has K drafts
        slots = int(num_draft.sum())
        padded = slots + int(torch.randint(0, 5, (1,), generator=g))
        if padded == 0:
            padded = 1
        segment = torch.full((padded,), batch, dtype=torch.int64)
        group = torch.zeros(padded, dtype=torch.int32)
        segment[:slots] = torch.repeat_interleave(torch.arange(batch), num_draft.long())
        if slots:
            group[:slots] = torch.cat([torch.arange(int(n)) for n in num_draft])
        draft = torch.randint(0, 1000, (padded,), generator=g, dtype=torch.int32)
        recovered = torch.randint(0, 1000, (padded,), generator=g, dtype=torch.int32)
        bonus = torch.randint(0, 1000, (batch,), generator=g, dtype=torch.int32)
        accepted = torch.rand(padded, generator=g) < 0.6
        args = (accepted, recovered, draft, num_draft, bonus, segment, group, k)
        want = rs.assemble_rejection_output(*args)
        got = rs.assemble_rejection_output_dense(*args)
        assert got.dtype == want.dtype
        assert torch.equal(got, want), (batch, num_draft, accepted)


def test_candidate_sampling_params_pad_top_k_one(monkeypatch):
    """The candidate verify's sampling parameters: the requests' values, and
    top_k 1 (not the shared helper's 0) on the padding rows; with the memo on,
    unchanged requests get the previous tensors back."""
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import main_features
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import (
        RunnerSteps,
    )

    temps = np.array([0.5, 0.7], dtype=np.float32)
    top_k = np.array([5, 200], dtype=np.int32)  # 200 >= vocab: no cutoff (0)
    top_p = np.array([0.9, 1.0], dtype=np.float32)
    batch = types.SimpleNamespace(
        temperature_cpu=temps,
        top_k_cpu=top_k,
        top_p_cpu=top_p,
        temperature_cpu_tensor=torch.from_numpy(temps),
        top_k_cpu_tensor=torch.from_numpy(top_k),
        top_p_cpu_tensor=torch.from_numpy(top_p),
    )
    runner = types.SimpleNamespace(
        input_batch=batch,
        vocab_size=100,
        device=torch.device("cpu"),
        _unfenced_h2d_sources=[],
    )
    steps = types.SimpleNamespace(runner=runner)
    cpu = torch.device("cpu")
    for memo in (False, True):
        monkeypatch.setattr(
            main_features,
            "_current",
            main_features.SharedFeatures(sampling_params_memo=memo),
        )
        runner._unfenced_h2d_sources.clear()
        t, k, p = RunnerSteps._candidate_sampling_params(
            steps, 0, 2, 4, torch.float32, cpu
        )
        # The runner holds each host source until its staging fence: the
        # non-blocking copies may still read them after the call returns.
        held = [host for host, _ in runner._unfenced_h2d_sources]
        assert [h.tolist() for h in held] == [t.tolist(), k.tolist(), p.tolist()]
        assert t.squeeze(1).tolist() == pytest.approx([0.5, 0.7, 1.0, 1.0])
        assert k.squeeze(1).tolist() == [5, 0, 1, 1]
        assert p.squeeze(1).tolist() == pytest.approx([0.9, 1.0, 1.0, 1.0])
        again = RunnerSteps._candidate_sampling_params(
            steps, 0, 2, 4, torch.float32, cpu
        )
        assert (again[1] is k) is memo
        assert len(runner._unfenced_h2d_sources) == (3 if memo else 6)


@pytest.mark.parametrize("synthetic", [False, True])
@pytest.mark.parametrize("fold", [None, "read_offsets", "hidden_rows", "seed"])
def test_sample_spec_verify_candidates_assembles_the_program_call(
    monkeypatch, fold, synthetic
):
    """`RunnerSteps._sample_spec_verify_candidates` hands the candidate
    program the verify operands in its parameter order, one flat uniform
    draw of `_candidate_uniforms_count` values, and, on the fused program,
    the read-offset, LM head and drafter-seed arguments in their slots."""
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import candidate as tr
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import (
        RunnerSteps,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.sample.candidate_sampling import (
        candidate_width,
    )

    calls = []

    def program(kind):
        def build(vocab_size, synth):
            def run(*args):
                calls.append((kind, vocab_size, synth, args))
                return "tokens"

            return run

        return build

    monkeypatch.setattr(tr, "_candidate_verify_program", program("plain"))
    monkeypatch.setattr(tr, "_candidate_verify_fused_program", program("fused"))
    num_reqs, k, tp = 3, 2, 2
    rates = torch.rand(k)
    params = (torch.ones(num_reqs, 1), torch.ones(num_reqs, 1), torch.ones(1))
    head = types.SimpleNamespace(tp_size=tp, org_vocab_size=100)
    steps = types.SimpleNamespace(
        rejection_sampler=types.SimpleNamespace(
            synthetic_mode=synthetic, synthetic_conditional_rates=rates
        ),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=k),
        _candidate_bounds=torch.tensor([0, 50], dtype=torch.int32),
        _candidate_head=head,
        _candidate_sampling_params=lambda *a: params,
        _num_reqs_tensor=lambda n: torch.tensor(n),
    )
    steps.runner = steps
    md = types.SimpleNamespace(
        draft_token_ids=torch.zeros(num_reqs * k, dtype=torch.int32),
        draft_lengths=torch.full((num_reqs,), k, dtype=torch.int32),
        bonus_logits_indices=torch.arange(num_reqs),
        target_logits_indices=torch.arange(num_reqs * k),
        segment_ids=torch.arange(num_reqs).repeat_interleave(k),
        group_indices=torch.arange(k).repeat(num_reqs),
    )
    local = torch.zeros(num_reqs * (k + 1), 50, dtype=torch.bfloat16)
    hidden = torch.zeros(num_reqs * (k + 1), 8, dtype=torch.bfloat16)
    indices = torch.arange(num_reqs * (k + 1), dtype=torch.int32)
    buffer, groups = torch.zeros(8, dtype=torch.int32), (torch.zeros(4),)
    seed = (md.draft_lengths, *(object() for _ in range(6)))
    kwargs = {
        None: {},
        "read_offsets": {"read_offsets": (buffer, groups, num_reqs)},
        "hidden_rows": {"hidden_rows": (hidden, indices)},
        "seed": {"seed_args": seed},
    }[fold]
    logits = None if fold == "hidden_rows" else local
    out = RunnerSteps._sample_spec_verify_candidates(
        steps, logits, md, 0, num_reqs, torch.Generator().manual_seed(0), **kwargs
    )
    assert out == "tokens"
    ((kind, vocab, synth, args),) = calls
    assert (kind, vocab, synth) == (
        "plain" if fold is None else "fused",
        100,
        synthetic,
    )
    width = candidate_width(tp)
    verify_args = args[-15:]
    assert verify_args[0] is logits
    for got, want in zip(
        verify_args[1:12],
        (
            md.bonus_logits_indices,
            md.target_logits_indices,
            steps._candidate_bounds,
            md.draft_token_ids,
            md.draft_lengths,
            *params,
            md.segment_ids,
            md.group_indices,
            rates if synthetic else None,
        ),
    ):
        assert got is want
    u = verify_args[12]
    assert u.dtype == torch.float32 and u.shape == (
        tr._candidate_uniforms_count(num_reqs, num_reqs * k, num_reqs * k, width),
    )
    assert verify_args[13:] == (width, k)
    if fold is None:
        assert len(args) == 15
        return
    ro, logits_args, seed_args = args[:3], args[3:6], args[6:12]
    if fold == "read_offsets":
        assert ro[0] is buffer and ro[1] == list(groups) and int(ro[2]) == num_reqs
    else:
        assert ro == (None, None, None)
    if fold == "hidden_rows":
        assert logits_args[0] is head
        assert logits_args[1] is hidden and logits_args[2] is indices
    else:
        assert logits_args == (None, None, None)
    # The drafter's seed reads the verify's draft lengths: seed_args[0] is
    # not passed twice.
    assert seed_args == (seed[1:] if fold == "seed" else (None,) * 6)
