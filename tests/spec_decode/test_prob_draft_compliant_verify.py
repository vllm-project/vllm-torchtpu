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
"""The compliant PD decode verify with probabilistic DSpark drafts.

Served config: MTP K=7, synthetic acceptance length 4.04, the full verify
sampler (TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER=1, no one-row shortcut), q
passed to the sampler (draft_sample_method=probabilistic), the verify rows
split over the TP ranks (TPU_SPEC_VERIFY_ROW_SPLIT, q split with them, or
already split by the TPU_MINIMAX_M3_DSPARK_VP_Q all-to-all), in-bounds row
gathers (TPU_SPEC_GATHER_IN_BOUNDS) and padding requests marked top_p = 2.0
(TPU_SAMPLER_TOP_P_SKIP_PAD). Every variant must give the plain unsplit
tokens bit for bit, and the synthetic schedule must still give AL 4.04.

Runs the eager impl on CPU with the TP all-gather emulated."""

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.config.speculative import SpeculativeConfig
from vllm.v1.spec_decode.utils import unconditional_to_conditional_rates

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs

K = 7
AL = 4.04
VOCAB = 256
PAD_TOP_P = 2.0  # tpu_runner._PAD_TOP_P / kernels.top_p_sample.PAD_TOP_P


def _rates() -> torch.Tensor:
    rates = SpeculativeConfig._acceptance_length_to_rates(AL, K)
    return torch.tensor(unconditional_to_conditional_rates(rates), dtype=torch.float32)


def _batch(seed: int, real_reqs: int = 3, pad_reqs: int = 1, pad_top_p: float = PAD_TOP_P):
    """``real_reqs`` sampled requests (T 1.0, top_p 0.95, the served config,
    plus one T 0.7 / top-k row set) and ``pad_reqs`` padding requests (T 1.0,
    top_p ``pad_top_p``, placeholder drafts), K rows each. Drafts are
    sampled from q; returns the batch and the [rows, V] logits it gathers
    its target rows from (bonus rows interleaved, as the runner's layout)."""
    g = torch.Generator().manual_seed(seed)
    reqs = real_reqs + pad_reqs
    rows = reqs * K
    segment_ids = torch.arange(reqs, dtype=torch.int64).repeat_interleave(K)
    group_indices = torch.arange(K, dtype=torch.int32).repeat(reqs)
    # The runner's logits rows: per request K target rows then 1 bonus row.
    all_logits = (torch.randn(reqs * (K + 1), VOCAB, generator=g) * 3).to(torch.bfloat16)
    target_idx = torch.tensor(
        [r * (K + 1) + j for r in range(reqs) for j in range(K)], dtype=torch.int32
    )
    bonus_idx = torch.tensor([r * (K + 1) + K for r in range(reqs)], dtype=torch.int32)
    q_logits = torch.randn(rows, VOCAB, generator=g) * 2
    q = torch.softmax(q_logits, dim=-1)
    draft = torch.multinomial(q, 1, generator=g).view(-1).to(torch.int32)
    temps = torch.ones(rows)
    top_k = torch.zeros(rows, dtype=torch.int32)
    top_p = torch.full((rows,), 0.95)
    temps[K : 2 * K] = 0.7
    top_k[K : 2 * K] = 5
    top_p[K : 2 * K] = 1.0
    pad = slice(real_reqs * K, rows)
    draft[pad] = -1
    top_p[pad] = pad_top_p
    q[pad] = 0.0  # the drafter has no q for a padding request
    num_draft = torch.full((reqs,), K, dtype=torch.int32)
    num_draft[real_reqs:] = 0
    batch = dict(
        draft_token_ids=draft,
        num_draft_tokens=num_draft,
        bonus_token_ids=torch.randint(0, VOCAB, (reqs,), generator=g, dtype=torch.int32),
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=K,
        temperatures=temps.view(-1, 1).to(torch.bfloat16),
        top_k=top_k.view(-1, 1),
        top_p=top_p.view(-1, 1),
        accept_u=torch.rand(rows, generator=g),
        recover_u=torch.rand(rows, VOCAB, generator=g),
        synthetic_conditional_rates=_rates(),
        synthetic_mode=True,
        draft_probs=q,
    )
    return batch, all_logits, target_idx, bonus_idx


def _sharp_q(target_logits: torch.Tensor) -> torch.Tensor:
    """A q concentrated on each row's top target tokens (T = 1/4)."""
    return torch.softmax(target_logits.float() * 4, dim=-1)


def _gather_index_select(all_logits, target_idx):
    return torch.index_select(all_logits, 0, target_idx)


def _gather_in_bounds(all_logits, target_idx):
    """`tpu_runner._spec_row_gather_op`'s ``logits[idx]`` (JAX, CPU)."""
    x = jnp.asarray(all_logits.float().numpy()).astype(jnp.bfloat16)
    with jax.default_device(jax.devices("cpu")[0]):
        out = np.asarray(x[jnp.asarray(target_idx.numpy())].astype(jnp.float32))
    return torch.from_numpy(out).to(torch.bfloat16)


def _unsplit(batch, target_logits):
    return rs._random_rejection_sample_with_segment_impl(
        target_logits=target_logits, **batch
    )


def _split(batch, target_logits, tp, q_pre_split=False):
    """Every rank's output under TPU_SPEC_VERIFY_ROW_SPLIT (gather emulated).
    ``q_pre_split``: each rank gets only its row block of q
    (draft_probs_split, the vp_q all-to-all's output)."""
    words = {}
    current = {}

    def record(x, dim=0):
        words[current["rank"]] = x.clone()
        return torch.cat([x] * tp, dim=dim)

    def gather(x, dim=0):
        return torch.cat([words[r] for r in range(tp)], dim=dim)

    rows = target_logits.shape[0]
    per = rows // tp
    outs = []
    for stub in (record, gather):
        outs = []
        with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
            for r in range(tp):
                current["rank"] = r
                kw = dict(batch)
                if q_pre_split:
                    kw["draft_probs"] = batch["draft_probs"][r * per : (r + 1) * per]
                outs.append(
                    rs._random_rejection_sample_with_segment_impl(
                        target_logits=target_logits,
                        **kw,
                        row_split_rank=torch.tensor([r], dtype=torch.int32),
                        row_split_tp=tp,
                        draft_probs_split=q_pre_split,
                    )
                )
    return outs, words


@pytest.fixture
def full_verify(monkeypatch):
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY", "0")


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("q_pre_split", [False, True], ids=["q_split_in_sampler", "vp_q_a2a"])
@pytest.mark.parametrize("in_bounds", [False, True], ids=["index_select", "gather_in_bounds"])
def test_compliant_verify_bitwise(full_verify, seed, tp, q_pre_split, in_bounds):
    # 3 real + 5 padding requests: 56 rows, 7 per rank at TP8.
    batch, all_logits, target_idx, _ = _batch(seed, real_reqs=3, pad_reqs=5)
    want = _unsplit(batch, _gather_index_select(all_logits, target_idx))
    gather = _gather_in_bounds if in_bounds else _gather_index_select
    target = gather(all_logits, target_idx)
    assert torch.equal(target, _gather_index_select(all_logits, target_idx))
    outs, words = _split(batch, target, tp, q_pre_split=q_pre_split)
    for out in outs:
        assert torch.equal(out, want)
    # q(x) rides as the fourth per-row word: the split computed with q.
    assert all(w.shape[1] == 4 for w in words.values())


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_q_reaches_the_recovery(full_verify, seed):
    """Positive control: the full verify reads q (recovery from
    max(0, p - q)); dropping q changes some recovered token."""
    batch, all_logits, target_idx, _ = _batch(seed, real_reqs=4, pad_reqs=0)
    target = _gather_index_select(all_logits, target_idx)
    # q sharper than p on p's top tokens, so max(0, p - q) drops them.
    batch["draft_probs"] = _sharp_q(target)
    with_q = _unsplit(batch, target)
    batch["draft_probs"] = None
    without_q = _unsplit(batch, target)
    assert not torch.equal(with_q, without_q)


def test_split_fault_is_caught(full_verify):
    """Positive control: a rank given the wrong q block differs."""
    batch, all_logits, target_idx, _ = _batch(5, real_reqs=4, pad_reqs=0)
    target = _gather_index_select(all_logits, target_idx)
    batch["draft_probs"] = _sharp_q(target)
    want = _unsplit(batch, target)
    batch_bad = dict(batch)
    batch_bad["draft_probs"] = torch.roll(batch["draft_probs"], K, dims=0)
    outs, _ = _split(batch_bad, target, 4, q_pre_split=True)
    assert any(not torch.equal(o, want) for o in outs)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_top_p_skip_pad_marks_change_no_token(full_verify, seed):
    """TPU_SAMPLER_TOP_P_SKIP_PAD: padding requests carry top_p 2.0 instead
    of 1.0; every output token (real and padding rows) is the same, with
    and without the row split."""
    a, all_logits, target_idx, _ = _batch(seed, real_reqs=3, pad_reqs=5, pad_top_p=1.0)
    b, _, _, _ = _batch(seed, real_reqs=3, pad_reqs=5, pad_top_p=PAD_TOP_P)
    target = _gather_index_select(all_logits, target_idx)
    want = _unsplit(a, target)
    assert torch.equal(_unsplit(b, target), want)
    outs, _ = _split(b, target, 8)
    for out in outs:
        assert torch.equal(out, want)


def test_synthetic_al_4_04_with_q(full_verify):
    """The synthetic schedule alone decides acceptance with q passed and
    the full verify on: the mean emitted tokens per request (accepted + 1)
    is AL 4.04 (Monte Carlo, 6000 requests)."""
    torch.manual_seed(0)
    reqs = 6000
    rows = reqs * K
    g = torch.Generator().manual_seed(11)
    vocab = 128
    q = torch.softmax(torch.randn(rows, vocab, generator=g), dim=-1)
    draft = torch.multinomial(q, 1, generator=g).view(-1).to(torch.int32)
    out = rs._random_rejection_sample_with_segment_impl(
        draft_token_ids=draft,
        target_logits=torch.randn(rows, vocab, generator=g).to(torch.bfloat16),
        num_draft_tokens=torch.full((reqs,), K, dtype=torch.int32),
        bonus_token_ids=torch.randint(0, vocab, (reqs,), generator=g, dtype=torch.int32),
        segment_ids=torch.arange(reqs, dtype=torch.int64).repeat_interleave(K),
        group_indices=torch.arange(K, dtype=torch.int32).repeat(reqs),
        max_draft_tokens=K,
        temperatures=torch.ones(rows, 1, dtype=torch.bfloat16),
        top_k=torch.zeros(rows, 1, dtype=torch.int32),
        top_p=torch.full((rows, 1), 0.95),
        accept_u=torch.rand(rows, generator=g),
        recover_u=torch.rand(rows, vocab, generator=g),
        synthetic_conditional_rates=_rates(),
        synthetic_mode=True,
        draft_probs=q,
    )
    emitted = (out >= 0).sum(dim=-1).float()
    assert abs(float(emitted.mean()) - AL) < 0.06, float(emitted.mean())
