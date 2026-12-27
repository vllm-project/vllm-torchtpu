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
"""dcp_fused_comms op wiring on the 4-bit DCP op over several
KV heads (DCP 8, 2 replicas, 3 query heads a rank, pre-rotated queries, the
served gathers and owner write), on a stub group under ``FakeTensorMode``:
the builder makes every op the forward needs (no jax_op is built under the
traced call), the query heads ride the K/V rows' call (the rows gather or,
from 64 tokens, the owner write) on the env's steps outside the "kvq" route
(and only there), and the output is bf16 [T, Hl, D]. Nothing lowers or
runs."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan

pytest.importorskip("torch_tpu")

SCALE = 128**-0.5 * 1.6181640625  # unique op names in this file (torch's op registry)
HEAD_DIM, TOPK, DCP, REPS, HL = 128, 16, 8, 2, 3
G = DCP // REPS
PAGES, PPS = 64, 512
I32, BF16 = torch.int32, torch.bfloat16
FUSED = "dcp_fused_comms"
KNOBS = {
    "dcp_pallas_gather": (
        "rows=1-512,shared=1-512,cand=1-512,q=1-48,kvq=1-48,skvq=1-96"
    ),
    "dcp_cand_exchange": "128-512",
    "dcp_kv_owner_write": "64-512",
    FUSED: "1-256",
}


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


class _Group:
    def __init__(self, world_size):
        self.world_size = world_size

    def all_gather(self, x, dim):
        return torch.cat([x] * self.world_size, dim=dim)


class _Metadata:
    def __init__(self, seq_lens, block_tables, query_start_loc, distribution):
        self.seq_lens = seq_lens
        self.block_tables = block_tables
        self.query_start_loc = query_start_loc
        self.request_distribution = distribution


_KEEP: dict = {}
CALLS: list = []


@pytest.fixture
def envs(monkeypatch):
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch, **KNOBS)
    return monkeypatch


def _build(monkeypatch):
    """The op, built once (torch's op registry keeps its names); its rows
    gather and owner write ops log ``(kind, with_q)`` to `CALLS`."""
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: _Group(DCP))
    CALLS.clear()
    if "op" in _KEEP:
        return _KEEP["op"]
    calls = CALLS
    real_rows = msa_ops._get_dcp_rows_gather_op
    real_owner = msa_ops._get_dcp_owner_write_op

    def spy_rows(dcp, with_q=False):
        op = real_rows(dcp, with_q)

        def call(*args):
            calls.append(("rows", with_q))
            return op(*args)

        return call

    def spy_owner(dcp, reps, row0, full, with_q):
        op = real_owner(dcp, reps, row0, full, with_q)

        def call(*args):
            calls.append(("owner", with_q))
            return op(*args)

        return call

    monkeypatch.setattr(msa_ops, "_get_dcp_rows_gather_op", spy_rows)
    monkeypatch.setattr(msa_ops, "_get_dcp_owner_write_op", spy_owner)
    building = [True]
    real_jax_op = msa_ops.pallas.jax_op

    def jax_op(*a, **k):
        assert building[0], "a jax_op built under the forward"
        return real_jax_op(*a, **k)

    monkeypatch.setattr(msa_ops.pallas, "jax_op", jax_op)
    op = msa_ops._get_msa_dcp_fp4_op(
        SCALE, TOPK, 0, 1, DCP, REPS, 8, queries_prerotated=True
    )
    building[0] = False
    _KEEP["op"] = op
    return op


@pytest.mark.parametrize(
    "tokens,fused,riding",
    [
        (16, "1-256", True),  # the "kvq" route rides anyway
        (64, "1-256", True),  # owner write carries the heads
        (96, "1-256", True),
        (256, "1-256", True),
        (512, "1-256", False),  # outside the interval
        (64, "", False),  # the env off at trace time: the base path
    ],
)
def test_full_layer_heads_ride(envs, tokens, fused, riding):
    op = _build(envs)
    model_plan.pin_value(FUSED, fused, envs)
    seqs = tokens // 8
    with FakeTensorMode():
        e = lambda shape, dt=BF16: torch.empty(shape, dtype=dt)  # noqa: E731
        meta = _Metadata(
            e((seqs,), I32), e((seqs * PPS,), I32), e((seqs + 1,), I32), e((3,), I32)
        )
        out = op(
            e((tokens, HL, HEAD_DIM)),
            *(e((tokens, 1, HEAD_DIM)) for _ in range(3)),
            e((tokens, HEAD_DIM)),
            e((PAGES, 16, 4, 2 * G * HEAD_DIM), torch.uint8),
            e((PAGES, 17, 4, HEAD_DIM), torch.uint8),
            meta,
            dcp_rank=e((1,), I32),
            scale_cache=e((PAGES, 8, 128), torch.float32),
            hadamard=e((HEAD_DIM, HEAD_DIM)),
        )
    out = out[0] if isinstance(out, tuple) else out
    assert out.shape == (tokens, HL, HEAD_DIM) and out.dtype == BF16
    assert len(CALLS) == 1, CALLS  # one rows call (gather or owner write)
    assert CALLS[0][1] == riding, CALLS
