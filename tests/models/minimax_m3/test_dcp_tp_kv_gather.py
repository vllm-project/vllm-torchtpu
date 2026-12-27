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
"""The index split's one TP gather of the replica-split ``[k | v | index_q]``
rows (several KV heads per DCP group, e.g. TP 8 / DCP 4) gives every head's
index queries and the DCP group's K/V bit for bit as the TP gather of the index
queries plus the group K/V gather (CPU, stand-in collectives)."""

import types

import pytest

from tests.models.minimax_m3.test_dcp_hp_balance import _gathered


def _tp_gather_all(monkeypatch, msa_ops, per_rank_fn, tp):
    """per_rank_fn(r) for every TP rank r with all_gather_small standing in
    for the Pallas all-gather: phase one records each rank's input, phase two
    returns them concatenated in rank order."""
    import torch

    recorded = []
    monkeypatch.setattr(
        msa_ops, "get_tp_group", lambda: types.SimpleNamespace(ranks=tuple(range(tp)))
    )

    def record(ranks, x):
        recorded.append(x.clone())
        return torch.cat([x] * len(ranks))

    monkeypatch.setattr(msa_ops.pallas_all_reduce, "all_gather_small", record)
    for r in range(tp):
        per_rank_fn(r)
    monkeypatch.setattr(
        msa_ops.pallas_all_reduce,
        "all_gather_small",
        lambda ranks, x: torch.cat(recorded),
    )
    return [per_rank_fn(r) for r in range(tp)]


@pytest.mark.parametrize(
    "tp,dcp,reps,num_tokens",
    [(8, 4, 2, 96), (8, 4, 2, 192), (8, 8, 2, 64), (8, 4, 1, 64)],
)
def test_tp_gather_is_bitwise(monkeypatch, tp, dcp, reps, num_tokens):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_tpu")
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    d, g = 128, dcp // reps
    gen = torch.Generator().manual_seed(tp * 100 + dcp * 10 + num_tokens)

    def rows():
        # TP rank r holds KV head r // reps; its replicas hold the same rows.
        heads = [
            torch.randn(num_tokens, 1, d, generator=gen).bfloat16()
            for _ in range(tp // reps)
        ]
        return [heads[r // reps] for r in range(tp)]

    ks, vs, iqs = rows(), rows(), rows()
    lane_of = lambda r: torch.tensor([r // dcp], dtype=torch.int32)  # noqa: E731

    def new_rank(r):
        dcp_rank = torch.tensor([r % dcp])
        return msa_ops.gather_tp_kv_head_major(ks[r], vs[r], iqs[r], reps, dcp_rank)

    kvqs = _tp_gather_all(monkeypatch, msa_ops, new_rank, tp)
    for lane in range(tp // dcp):
        group = range(lane * dcp, (lane + 1) * dcp)
        old_kv = _gathered(
            msa_ops.gather_group_kv,
            [ks[r] for r in group],
            [vs[r] for r in group],
            [iqs[r] for r in group],
            dcp,
            reps,
        )
        for i, r in enumerate(group):
            kvq = kvqs[r]
            assert kvq.shape == (tp // reps, num_tokens, 3 * d)
            # The TP gather of every rank's index queries, one replica per head.
            want_iq = torch.cat(iqs, dim=1)[:, ::reps]
            assert torch.equal(kvq[:, :, 2 * d :].transpose(0, 1), want_iq)
            k, v = msa_ops.lane_group_kv(kvq, lane_of(r), g, d)
            assert k.shape == v.shape == (num_tokens, g, d) and k.is_contiguous()
            assert torch.equal(k, old_kv[i][0]) and torch.equal(v, old_kv[i][1])


def test_odd_tokens_keep_the_two_gathers():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_tpu")
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    x = torch.zeros(7, 1, 128, dtype=torch.bfloat16)
    assert msa_ops.gather_tp_kv_head_major(x, x, x, 2, torch.tensor([0])) is None
