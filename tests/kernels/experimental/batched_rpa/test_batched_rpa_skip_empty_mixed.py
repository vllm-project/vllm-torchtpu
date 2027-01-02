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
"""The kernel calls the batched RPA wrapper traces: DECODE and MIXED, nothing
conditional, by default; with ``skip_empty_mixed``, DECODE alone for a call of
decode size and otherwise MIXED under a ``lax.cond`` on its sequence range.
"""

import jax
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.experimental.batched_rpa.batched_rpa_test_utils import (
    _sub_jaxprs,
    on_chip,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

# Qwen2.5-1.5B-shaped layer: 12 q heads, 2 KV heads, head_dim 128; 8
# sequences of 16 pages of 128 tokens.
_Q_HEADS, _KV_HEADS, _HEAD_DIM = 12, 2, 128
_SEQS, _PAGES_PER_SEQ, _PAGE = 8, 16, 128
_LAYOUT = configs.KVLayout.HEAD_ALONG_SUBLANE


def _kernel_calls(jaxpr):
    """(pallas_calls outside any cond, [pallas_calls per branch of each cond]).
    Kernel bodies are not entered."""
    outside = 0
    conds = []

    def count(j):
        n = 0
        for eqn in j.eqns:
            if eqn.primitive.name == "pallas_call":
                n += 1
            else:
                for sub in _sub_jaxprs(eqn):
                    n += count(sub)
        return n

    def walk(j):
        nonlocal outside
        for eqn in j.eqns:
            name = eqn.primitive.name
            if name == "pallas_call":
                outside += 1
            elif name == "cond":
                conds.append([count(b.jaxpr) for b in eqn.params["branches"]])
            else:
                for sub in _sub_jaxprs(eqn):
                    walk(sub)

    walk(jaxpr)
    return outside, conds


def _trace(tokens, **kwargs):
    """The wrapper's jaxpr for one new sequence of `tokens` tokens (a 10-token
    cache) in a `tokens`-token bucket."""
    return _traced(tokens, **kwargs)[0].jaxpr


def _traced(
    tokens,
    *,
    decode_query_size=1,
    kv_layout=_LAYOUT,
    dtype_kv=jnp.bfloat16,
    distribution=(0, 1, 1),
    **kwargs,
):
    """(The wrapper's closed jaxpr, traced on TPU7x, and the arguments) for
    _trace's call, whose sequence `distribution` places."""
    rng = np.random.default_rng(0)
    q = jnp.asarray(rng.standard_normal((tokens, _Q_HEADS, _HEAD_DIM)), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((tokens, _KV_HEADS, _HEAD_DIM)), dtype_kv)
    v = jnp.asarray(rng.standard_normal((tokens, _KV_HEADS, _HEAD_DIM)), dtype_kv)
    kv_cache = jnp.zeros(
        wrapper.get_kv_cache_shape(
            _SEQS * _PAGES_PER_SEQ + 4,
            _PAGE,
            _KV_HEADS,
            _HEAD_DIM,
            dtype_kv,
            kv_layout=kv_layout,
        ),
        dtype_kv,
    )
    kv_lens = np.zeros(_SEQS, np.int32)
    kv_lens[0] = 10 + tokens
    cu_q_lens = np.zeros(_SEQS + 1, np.int32)
    cu_q_lens[1:] = tokens
    page_indices = np.zeros(_SEQS * _PAGES_PER_SEQ, np.int32)
    distribution = np.array(distribution, np.int32)

    def call(*args):
        return wrapper.ragged_paged_attention(
            *args,
            sm_scale=_HEAD_DIM**-0.5,
            kv_layout=kv_layout,
            decode_query_size=decode_query_size,
            **kwargs,
        )

    args = (
        q,
        k,
        v,
        kv_cache,
        jnp.asarray(kv_lens),
        jnp.asarray(page_indices),
        jnp.asarray(cu_q_lens),
        jnp.asarray(distribution),
    )
    with on_chip():
        specs = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in args]
        return jax.make_jaxpr(call)(*specs), args


# (tokens, decode_query_size): a 16-token prefill bucket, and a call no larger
# than decode_query_size (MTP K=3), where skip_empty_mixed runs DECODE alone.
_CALLS = [(16, 1), (4, 4)]


@pytest.mark.parametrize("tuned_tiles", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize(("tokens", "decode_query_size"), _CALLS)
def test_by_default_decode_and_mixed_always_run(
    tokens, decode_query_size, return_lse, tuned_tiles
):
    # The tuned tiles take only an fp8 SEQ_ALONG_LANE cache.
    tuned = (
        dict(
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            dtype_kv=jnp.float8_e4m3fn,
            k_scale=1.0,
            v_scale=1.0,
            tile_options=configs.TileOptions(tuned_tiles=True),
        )
        if tuned_tiles
        else {}
    )
    jaxpr = _trace(
        tokens, decode_query_size=decode_query_size, return_lse=return_lse, **tuned
    )
    # Schedule + DECODE, schedule + MIXED; nothing conditional.
    assert _kernel_calls(jaxpr) == (4, [])


@pytest.mark.parametrize("return_lse", [False, True])
def test_skip_empty_mixed_puts_mixed_under_a_cond(return_lse):
    jaxpr = _trace(16, skip_empty_mixed=True, return_lse=return_lse)
    # Schedule + DECODE always; schedule + MIXED in the cond's true branch
    # (branches are ordered false, true), and the false branch passes through.
    assert _kernel_calls(jaxpr) == (2, [[0, 2]])


@pytest.mark.parametrize("return_lse", [False, True])
def test_skip_empty_mixed_runs_decode_alone_on_a_call_of_decode_size(return_lse):
    jaxpr = _trace(4, decode_query_size=4, skip_empty_mixed=True, return_lse=return_lse)
    assert _kernel_calls(jaxpr) == (2, [])


@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize(
    "guard",
    [
        "decode-bq-below-tokens",
        "decode-query-size-below-tokens",
        "context-parallel",
    ],
)
def test_a_call_of_decode_size_past_a_guard_runs_mixed_under_the_cond(
    guard, return_lse
):
    decode_query_size = 4
    if guard == "decode-bq-below-tokens":
        # More tokens than the DECODE bq_sz,
        past_the_guard = dict(
            decode_block_sizes=configs.BlockSizes(
                bq_sz=2, bq_c_sz=2, bkv_sz=256, batch_size=8
            )
        )
    elif guard == "decode-query-size-below-tokens":
        # more than decode_query_size, under a DECODE bq_sz that holds them,
        decode_query_size = 2
        past_the_guard = dict(
            decode_block_sizes=configs.BlockSizes(
                bq_sz=4, bq_c_sz=4, bkv_sz=256, batch_size=8
            )
        )
    else:
        # or context parallelism (a DCP pass). The rank is built here, not at
        # import: an array at collection would start a JAX backend.
        past_the_guard = dict(
            cp_group_size=2,
            cp_rank=jnp.array([0], jnp.int32),
            attention_scope=configs.AttentionScope.NEW_TOKENS_ONLY,
        )
    jaxpr = _trace(
        4,
        decode_query_size=decode_query_size,
        skip_empty_mixed=True,
        return_lse=return_lse,
        **past_the_guard,
    )
    assert _kernel_calls(jaxpr) == (2, [[0, 2]])


@pytest.mark.parametrize(
    "distribution", [(0, 0, 1, 1), ((0,), (0,), (1,))], ids=["shape-4", "shape-3x1"]
)
def test_decode_alone_checks_the_callers_distribution(distribution):
    # DECODE alone schedules over a relabelled (3,) distribution; the caller's
    # own distribution must still be (3,).
    with pytest.raises(ValueError, match="distribution.shape"):
        _trace(4, decode_query_size=4, skip_empty_mixed=True, distribution=distribution)


def _has_cond(jaxpr):
    """Whether `jaxpr` holds a cond outside any kernel body."""
    return any(
        eqn.primitive.name == "cond"
        or (
            eqn.primitive.name != "pallas_call"
            and any(_has_cond(sub) for sub in _sub_jaxprs(eqn))
        )
        for eqn in jaxpr.eqns
    )


def _evaluate(jaxpr, known, atom):
    """`atom`'s value in `jaxpr`, running only the equations it depends on;
    `known` maps variables to values and gains the ones computed."""
    if isinstance(atom, jax.extend.core.Literal):
        return atom.val
    if atom not in known:
        eqn = next(e for e in jaxpr.eqns if atom in e.outvars)
        args = [_evaluate(jaxpr, known, a) for a in eqn.invars]
        out = eqn.primitive.bind(*args, **eqn.params)
        known.update(zip(eqn.outvars, out if eqn.primitive.multiple_results else [out]))
    return known[atom]


def _cond_branch(closed, args):
    """The branch the traced call's cond takes for `args`, and the kernel
    calls in each of its branches. Only the equations its predicate depends
    on are run, so no kernel runs: the branch comes from the call's own
    predicate, not a copy of it."""
    jaxpr = closed.jaxpr
    known = dict(zip(jaxpr.constvars, closed.consts))
    known.update(zip(jaxpr.invars, args))
    while True:
        conds = [eqn for eqn in jaxpr.eqns if eqn.primitive.name == "cond"]
        if conds:
            (cond,) = conds
            kernels = [_kernel_calls(b.jaxpr)[0] for b in cond.params["branches"]]
            return int(_evaluate(jaxpr, known, cond.invars[0])), kernels
        # Enter the equation (the wrapper's jit) whose body holds the cond.
        ((eqn, body),) = [
            (eqn, body)
            for eqn in jaxpr.eqns
            if eqn.primitive.name != "pallas_call"
            for body in eqn.params.values()
            if hasattr(body, "consts") and _has_cond(body.jaxpr)
        ]
        values = [_evaluate(jaxpr, known, a) for a in eqn.invars]
        jaxpr = body.jaxpr
        known = dict(zip(jaxpr.constvars, body.consts))
        known.update(zip(jaxpr.invars, values))


@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize(
    ("distribution", "mixed_runs"),
    [
        # [decode end, prefill-only end, mixed end] for the call's one sequence.
        # MIXED runs the prefill-only segment, where the runner puts static
        # speculative verify windows,
        ((0, 1, 1), True),
        # and the mixed one;
        ((0, 0, 1), True),
        # its range is empty when the sequence decodes, or with no sequence.
        ((1, 1, 1), False),
        ((0, 0, 0), False),
    ],
)
def test_skip_empty_mixed_runs_mixed_whenever_its_range_holds_a_sequence(
    distribution, mixed_runs, return_lse
):
    """The cond around MIXED takes the branch that runs it exactly when
    [distribution[0], distribution[2]) holds a sequence, in either segment.
    The TPU tests check the outputs (correctness_test.py's
    test_ragged_paged_attention_skip_empty_mixed_cond)."""
    closed, args = _traced(
        16, skip_empty_mixed=True, return_lse=return_lse, distribution=distribution
    )
    branch, kernels = _cond_branch(closed, args)
    assert kernels == [0, 2]
    assert kernels[branch] == (2 if mixed_runs else 0)
