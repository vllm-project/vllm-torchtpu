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
"""Candidate verify sampling on TPU at the served Qwen3.x shape, run on a TPU
host with at least 4 cores: `PYTHONPATH=src python -m pytest -v -s <this file>`.

Vocabulary 248320 over 4 shards, 16 requests, 64 verify rows, at every
candidate width that serves the case's top_k. Given the same uniform per (row,
token), the mesh program (4 cores), the in-program full-vocabulary path, the
served torch sampler and, on one core from the gathered logits (also with stop
tokens masked, and for TP16 and TP32 shards), ``verify_gathered`` and its torch
op must decide bitwise alike.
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
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.layers.adapter.sample import candidate_sampling as adapter_cs
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.layers.adapter.sample.distributed_sampling import (
    MAX_DISTRIBUTED_TOPK,
)
from vllm_torchtpu.layers.core import candidate_sampling as cs
from vllm_torchtpu.runner.candidate_sampling import CANDIDATE_WIDTHS
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

VOCAB = 248320
TP = 4
SHARD = VOCAB // TP
ACTIVE = 15  # requests; one padding row in the 16-row request bucket
NUM_REQS = 16
ROWS = 64  # padded logits length
K = 3
NUM_DRAFTS = ACTIVE * K


def _devices():
    devices = [d for d in jax.devices() if d.platform == "tpu"]
    if len(devices) < TP:
        pytest.skip(f"needs {TP} TPU cores, found {len(devices)}")
    return devices[:TP]


def _inputs(seed, kind, temp, top_k, top_p, greedy_frac=0.0):
    """One verify chunk laid out as get_spec_decode_metadata pads it."""
    rng = np.random.default_rng(seed)
    if kind == "normal":
        logits = rng.normal(size=(ROWS, VOCAB)) * 3
    else:
        # A peaked, LM-like row: strong tokens over a flat bulk, 40 anywhere
        # or ("concentrated") 120 among the first shard's ids.
        logits = rng.normal(size=(ROWS, VOCAB)) * 1.5
        hot_ids, num_hot = (SHARD, 120) if kind == "concentrated" else (VOCAB, 40)
        for r in range(ROWS):
            hot = rng.choice(hot_ids, num_hot, replace=False)
            logits[r, hot] += rng.uniform(4, 12, size=num_hot)
    logits = jnp.asarray(logits, jnp.float32).astype(jnp.bfloat16)
    reqs = np.arange(ACTIVE)
    bonus_idx = np.zeros(NUM_REQS, np.int32)
    bonus_idx[:ACTIVE] = reqs * (K + 1) + K
    target_idx = np.zeros(ROWS, np.int32)
    target_idx[:NUM_DRAFTS] = (reqs[:, None] * (K + 1) + np.arange(K)).reshape(-1)
    segment = np.full(ROWS, ACTIVE, np.int64)  # padding: sentinel num_reqs
    segment[:NUM_DRAFTS] = np.repeat(reqs, K)
    group = np.zeros(ROWS, np.int32)
    group[:NUM_DRAFTS] = np.tile(np.arange(K), ACTIVE)
    greedy = np.asarray(jnp.argmax(logits, axis=-1))[target_idx]
    draft = np.zeros(ROWS, np.int32)
    real = np.where(
        rng.random(NUM_DRAFTS) < 0.5,
        greedy[:NUM_DRAFTS],
        rng.integers(0, VOCAB, NUM_DRAFTS),
    )
    draft[:NUM_DRAFTS] = real
    temps = np.ones((NUM_REQS, 1), np.float32)
    temps[:ACTIVE] = temp
    temps[:ACTIVE][rng.random(ACTIVE) < greedy_frac] = 0.0
    top_p_r = np.ones((NUM_REQS, 1), np.float32)
    top_p_r[:ACTIVE] = top_p
    key = jax.random.key(seed)
    k_b, k_r, k_a = jax.random.split(key, 3)
    return dict(
        logits=logits,
        bonus_idx=jnp.asarray(bonus_idx),
        target_idx=jnp.asarray(target_idx),
        draft=jnp.asarray(draft),
        temps_b=jnp.asarray(temps).astype(jnp.bfloat16),
        top_k=top_k,
        top_p_b=jnp.asarray(top_p_r),
        segment=segment,
        group=jnp.asarray(group),
        u_b=jax.random.uniform(k_b, (NUM_REQS, VOCAB), dtype=jnp.float32),
        u_r=jax.random.uniform(k_r, (ROWS, VOCAB), dtype=jnp.float32),
        accept_u=jax.random.uniform(k_a, (ROWS,), dtype=jnp.float32),
    )


def _mask_stop_tokens(logits, seed=1):
    """``logits`` as the min_tokens mask leaves them: -inf at a few stop ids
    on the first half of the rows, each row's maximum among them (the drafts
    that copied a maximum now propose a stop token)."""
    rng = np.random.default_rng(seed)
    x = np.array(logits.astype(jnp.float32))
    rows = np.arange(ROWS // 2)
    x[rows[:, None], rng.choice(VOCAB, 6, replace=False)] = -np.inf
    x[rows, np.argmax(x[rows], axis=-1)] = -np.inf
    return jnp.asarray(x).astype(jnp.bfloat16)


def _top_k(x, pad):
    """The request bucket's top_k with `pad` in the padding row."""
    top_k = np.full((NUM_REQS, 1), pad, np.int32)
    top_k[:ACTIVE] = x["top_k"]
    return jnp.asarray(top_k)


def _shards(rows, tp=TP):
    return rows.reshape(rows.shape[0], tp, VOCAB // tp).transpose(1, 0, 2)


def _bounds(tp=TP):
    shard = VOCAB // tp
    return jnp.asarray([[r * shard, (r + 1) * shard] for r in range(tp)], jnp.int32)


@functools.partial(jax.jit, static_argnums=(1, 2))
def _candidate_ids(rows, tp, kc):
    """The merged candidate ids [rows, kc] the program draws for: each of
    ``tp`` shards' ``shard_candidates``, rank-major, merged."""
    select = jax.vmap(lambda r, b: cs.shard_candidates(r, b, kc)[1:3])
    vals, ids = select(_shards(rows, tp), _bounds(tp))
    n = rows.shape[0]
    _, merged = cs.merge_candidates(
        vals.transpose(1, 0, 2).reshape(n, -1),
        ids.transpose(1, 0, 2).reshape(n, -1),
        kc,
    )
    return merged


def _replicated(x, kc, tp=TP):
    """The operands every rank gets: drafts, sampling params, and each of the
    ``kc`` merged candidates of ``tp`` shards given the uniform the
    full-vocabulary path draws for its token."""
    seg = jnp.asarray(x["segment"])
    top_k_b = _top_k(x, pad=1)  # as runner/candidate_sampling.sample_verify_chunk pads
    bonus_rows = x["logits"][x["bonus_idx"]]
    target_rows = x["logits"][x["target_idx"]]
    return [
        x["draft"],
        x["temps_b"],
        top_k_b,
        x["top_p_b"],
        x["temps_b"][seg],
        top_k_b[seg],
        x["top_p_b"][seg],
        jnp.take_along_axis(x["u_b"], _candidate_ids(bonus_rows, tp, kc), axis=-1),
        x["accept_u"],
        jnp.take_along_axis(x["u_r"], _candidate_ids(target_rows, tp, kc), axis=-1),
        x["accept_u"],
        jnp.zeros((2,), jnp.int32),
    ]


@contextlib.contextmanager
def _full_path_draws(x, *, force_full):
    """The fallback given the full draws in place of ``full_vocab_uniforms``;
    ``force_full`` takes the fallback."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(cs, "full_vocab_uniforms", lambda *_a: (x["u_b"], x["u_r"]))
        )
        if force_full:
            stack.enter_context(
                patch.object(
                    cs,
                    "rows_exact",
                    lambda _b, is_greedy, *_: jnp.zeros_like(is_greedy),
                )
            )
        yield


def _run_candidates(x, kc, *, force_full):
    """The program at ``kc`` candidates per shard on a 4-core mesh, every
    rank given its shard of the chunk's logits and the rows of its bonus
    tokens and verified slots."""
    mesh = Mesh(np.asarray(_devices()), ("tp",))
    local = functools.partial(
        cs.verify_local, axis="tp", kc=kc, vocab_size=VOCAB, synthetic=False
    )
    spec = P("tp")
    fn = jax.jit(
        jax.shard_map(
            lambda *a: tuple(o[None] for o in local(*(t[0] for t in a))),
            mesh=mesh,
            in_specs=(spec,) * adapter_cs.NUM_OPERANDS,
            out_specs=(spec,) * cs.NUM_RESULTS,
            check_vma=False,
        )
    )

    def rep(a):
        return jnp.broadcast_to(a[None], (TP, *a.shape))

    operands = [
        _shards(x["logits"]),
        rep(x["bonus_idx"]),
        rep(x["target_idx"]),
        _bounds(),
    ] + [rep(a) for a in _replicated(x, kc)]
    with _full_path_draws(x, force_full=force_full):
        bonus, accepted, recovered, exact = (np.asarray(o) for o in fn(*operands))
    for r in range(1, TP):
        assert np.array_equal(bonus[r], bonus[0])
        assert np.array_equal(accepted[r], accepted[0])
        assert np.array_equal(recovered[r], recovered[0])
    return bonus[0], accepted[0], recovered[0], int(exact[0])


def _gathered_program(kc, tp=TP):
    """``verify_gathered`` under jax.jit at this file's shape, ``tp`` shards
    of ``kc`` candidates."""
    return jax.jit(
        functools.partial(
            cs.verify_gathered,
            num_shards=tp,
            shard_width=VOCAB // tp,
            kc=kc,
            vocab_size=VOCAB,
            synthetic=False,
        )
    )


def _gathered_operands(x, kc, tp=TP):
    return [x["logits"], x["bonus_idx"], x["target_idx"], *_replicated(x, kc, tp)]


def _run_gathered(x, kc, *, force_full, tp=TP):
    """The program for a TP group smaller than the world (data parallelism):
    one core, the chunk's logits gathered over ``tp`` shards."""
    fn = _gathered_program(kc, tp)
    device = _devices()[0]
    operands = _gathered_operands(x, kc, tp)
    with _full_path_draws(x, force_full=force_full):
        outs = fn(*(jax.device_put(a, device) for a in operands))
    bonus, accepted, recovered, exact = (np.asarray(o) for o in outs)
    return bonus, accepted, recovered, int(exact)


def _on_tpu(a):
    """A JAX array as a torch tensor of the same dtype on the TPU."""
    if a.dtype == jnp.bfloat16:
        t = torch.from_numpy(np.array(a.astype(jnp.float32))).to(torch.bfloat16)
    else:
        t = torch.from_numpy(np.array(a))
    return t.to("tpu")


CASES = [
    ("normal", 0.7, 20, 0.8, 0.0),
    ("peaked", 0.7, 20, 0.8, 0.0),
    ("peaked", 0.6, 20, 0.95, 0.0),
    ("peaked", 1.0, 20, 1.0, 0.0),
    ("peaked", 0.7, 20, 0.8, 0.5),
    ("peaked", 0.7, 64, 0.95, 0.0),
    ("normal", 0.7, MAX_DISTRIBUTED_TOPK, 0.95, 0.0),
    # Most of the kept tokens in one shard.
    ("concentrated", 1.0, MAX_DISTRIBUTED_TOPK, 1.0, 0.0),
]


def _width_cases(cases):
    """(kc, *case) for every candidate width whose top_k cap holds the
    case's top_k."""
    return [
        (kc, *case) for case in cases for kc, cap in CANDIDATE_WIDTHS if case[2] <= cap
    ]


@pytest.mark.multichip
@pytest.mark.parametrize("kc,kind,temp,top_k,top_p,greedy_frac", _width_cases(CASES))
def test_candidates_match_full_path_on_tpu(kc, kind, temp, top_k, top_p, greedy_frac):
    x = _inputs(0, kind, temp, top_k, top_p, greedy_frac)
    cand = _run_candidates(x, kc, force_full=False)
    full = _run_candidates(x, kc, force_full=True)
    assert cand[3] == 1 and full[3] == 0
    for a, b in zip(cand[:3], full[:3]):
        np.testing.assert_array_equal(a, b)


@pytest.mark.multichip
@pytest.mark.parametrize("kc,kind,temp,top_k,top_p,greedy_frac", _width_cases(CASES))
def test_gathered_logits_match_the_mesh_program_on_tpu(
    kc, kind, temp, top_k, top_p, greedy_frac
):
    """Under DP each rank takes every shard's candidates from the gathered
    logits on its own: the same decisions as the mesh program, on both
    branches."""
    x = _inputs(0, kind, temp, top_k, top_p, greedy_frac)
    for force_full in (False, True):
        mesh_out = _run_candidates(x, kc, force_full=force_full)
        gathered = _run_gathered(x, kc, force_full=force_full)
        assert gathered[3] == mesh_out[3] == int(not force_full)
        for a, b in zip(gathered[:3], mesh_out[:3]):
            np.testing.assert_array_equal(a, b)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "kc,kind,temp,top_k,top_p,greedy_frac", _width_cases([CASES[1], CASES[4]])
)
def test_gathered_torch_op_matches_the_program_on_tpu(
    kc, kind, temp, top_k, top_p, greedy_frac
):
    """`gathered_verify_decisions`, the torch op each rank runs under DP,
    returns what `verify_gathered` does under jax.jit on the same operands."""
    if jax.default_backend() != "tpu":
        pytest.skip("needs a TPU")
    x = _inputs(0, kind, temp, top_k, top_p, greedy_frac)
    operands = _gathered_operands(x, kc)
    expected = [np.asarray(o) for o in _gathered_program(kc)(*operands)]
    outs = adapter_cs.gathered_verify_decisions(
        *(_on_tpu(a) for a in operands),
        vocab_size=VOCAB,
        num_shards=TP,
        shard_width=SHARD,
        kc=kc,
        synthetic=False,
    )
    got = [o.cpu().numpy() for o in outs]
    assert len(got) == len(expected) == cs.NUM_RESULTS
    for a, b in zip(got, expected):
        assert a.shape == b.shape
        np.testing.assert_array_equal(a, b)


@pytest.mark.multichip
@pytest.mark.parametrize(
    "kc,kind,temp,top_k,top_p,greedy_frac", _width_cases([CASES[1], CASES[4]])
)
def test_gathered_logits_with_stop_tokens_masked_on_tpu(
    kc, kind, temp, top_k, top_p, greedy_frac
):
    """Under DP the min_tokens mask runs on the gathered logits before the
    program: with stop tokens at -inf, the candidates (none of them -inf),
    the full-vocabulary branch, which reads them, and the served torch
    sampler decide the same."""
    x = _inputs(0, kind, temp, top_k, top_p, greedy_frac)
    x["logits"] = _mask_stop_tokens(x["logits"])
    cand = _run_gathered(x, kc, force_full=False)
    full = _run_gathered(x, kc, force_full=True)
    assert cand[3] == 1 and full[3] == 0
    for a, b in zip(cand[:3], full[:3]):
        np.testing.assert_array_equal(a, b)
    _assert_served_torch_sampler(x, *cand[:3])


@pytest.mark.multichip
@pytest.mark.parametrize("tp", [16, 32])
@pytest.mark.parametrize(
    "kc,kind,temp,top_k,top_p,greedy_frac", _width_cases([CASES[1], CASES[6]])
)
def test_small_vocab_shards_match_the_full_path_on_tpu(
    tp, kc, kind, temp, top_k, top_p, greedy_frac
):
    """TP16 and TP32 shards of the vocabulary (15520 and 7760 columns, taken
    in chunks of 64 and 32 by 128 candidates, of 128 and 64 by 64): the
    candidates decide as the full-vocabulary branch and the served torch
    sampler."""
    x = _inputs(0, kind, temp, top_k, top_p, greedy_frac)
    cand = _run_gathered(x, kc, force_full=False, tp=tp)
    full = _run_gathered(x, kc, force_full=True, tp=tp)
    assert cand[3] == 1 and full[3] == 0
    for a, b in zip(cand[:3], full[:3]):
        np.testing.assert_array_equal(a, b)
    _assert_served_torch_sampler(x, *cand[:3])


@pytest.mark.multichip
@pytest.mark.parametrize("kc,kind,temp,top_k,top_p,greedy_frac", _width_cases(CASES))
def test_candidates_match_served_torch_sampler(
    kc, kind, temp, top_k, top_p, greedy_frac
):
    x = _inputs(0, kind, temp, top_k, top_p, greedy_frac)
    bonus, accepted, recovered, exact = _run_candidates(x, kc, force_full=False)
    assert exact == 1
    _assert_served_torch_sampler(x, bonus, accepted, recovered)


def _assert_served_torch_sampler(x, bonus, accepted, recovered):
    """The program's tokens equal ``sample_from_logits`` and
    ``_random_rejection_sample_with_segment`` on the same logits and
    uniforms."""

    def to_torch(a, dtype=None):
        a = np.asarray(jnp.asarray(a).astype(jnp.float32)) if dtype else np.asarray(a)
        t = torch.from_numpy(a.copy())
        return (t.to(dtype) if dtype else t).to("tpu")

    logits = to_torch(x["logits"], torch.bfloat16)
    temps = to_torch(x["temps_b"], torch.bfloat16)
    top_k_r = to_torch(np.asarray(_top_k(x, pad=0)))  # as the served path pads
    top_p_r = to_torch(x["top_p_b"])
    seg = to_torch(np.asarray(x["segment"], np.int64))
    bidx = to_torch(np.asarray(x["bonus_idx"]).astype(np.int64))
    runner = types.SimpleNamespace(
        _apply_temperature=functools.partial(TPUModelRunner._apply_temperature, None)
    )
    ref_bonus = TPUModelRunner.sample_from_logits(
        runner,
        logits[bidx],
        temps,
        to_torch(x["u_b"]),
        top_k_r,
        top_p_r,
        all_greedy=False,
    ).view(-1)
    num_draft = torch.zeros(NUM_REQS, dtype=torch.int32)
    num_draft[:ACTIVE] = K
    num_draft = num_draft.to("tpu")
    tidx = to_torch(np.asarray(x["target_idx"]).astype(np.int64))
    draft = to_torch(x["draft"])
    group = to_torch(x["group"])
    ref_out = rs._random_rejection_sample_with_segment(
        draft,
        logits[tidx],
        num_draft,
        ref_bonus,
        seg,
        group,
        K,
        temps[seg],
        top_k_r[seg],
        top_p_r[seg],
        to_torch(x["accept_u"]),
        to_torch(x["u_r"]),
        None,
        False,
    )
    out, _ = rs.candidate_rejection_output(
        draft,
        to_torch(accepted),
        to_torch(recovered),
        num_draft,
        to_torch(bonus),
        seg,
        group,
        to_torch(np.ones((), np.int32)),
        to_torch(np.zeros((), np.int32)),
        K,
    )
    # The padding request's row differs by design (top_k 1 vs 0).
    ref_bonus = ref_bonus.cpu().numpy()[:ACTIVE]
    ref_out, out = ref_out.cpu().numpy()[:ACTIVE], out.cpu().numpy()[:ACTIVE]
    np.testing.assert_array_equal(bonus[:ACTIVE], ref_bonus)
    np.testing.assert_array_equal(out, ref_out)
