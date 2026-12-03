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
"""TPU_MINIMAX_M3_ACTQ_FUSE_MAX_TOKENS keeps the compiled subgraphs' input
lists: Dynamo ``fullgraph=True`` traces of the 4-bit MSA DCP ops at the c4 /
c16 decode buckets T=4/8/24, flag off vs on, compared with
tests/utils/placeholder_signature.py (the shape-variant warmup hands a
bucket's executable between traces only when these lists match).

The flag is read inside the ops' JAX bodies (`kernels.msa.write_fp4`), so the
torch graph must not see it; this pins that down for the Shared layer's write
op and for a whole Full-layer DCP decode op. Meta tensors: nothing lowers.
"""

import pytest
import torch

from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

pytest.importorskip("torch_tpu")

FLAG = "TPU_MINIMAX_M3_ACTQ_FUSE_MAX_TOKENS"
BUCKETS = (4, 8, 24)
D, SEQS, PPS, PAGES, HEADS, TOPK = 128, 4, 64, 64, 8, 16
I32, BF16 = torch.int32, torch.bfloat16

# torch_tpu registers each jax_op by name; build each op once per process.
_KEEP: dict = {}


def _keep(key, build):
    if key not in _KEEP:
        _KEEP[key] = build()
    return _KEEP[key]


def _m(shape, dtype):
    return torch.empty(shape, dtype=dtype, device="meta")


def _caches():
    return (
        _m((PAGES, D // 8, 4, 2 * D), torch.uint8),
        _m((PAGES, D // 8 + 1, 4, D), torch.uint8),
        _m((PAGES, 8, D), torch.float32),
    )


def _step_meta():
    return _m((SEQS,), I32), _m((SEQS * PPS,), I32), _m((SEQS + 1,), I32)


def test_write_op_keeps_placeholders(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    op = _keep("write", lambda: msa_ops._get_msa_dcp_write_op(2, "actq_ph", True))
    kv, index, scale = _caches()
    seq_lens, tables, qsl = _step_meta()
    rank = _m((1,), I32)

    def fn(k, v, ik, q):
        kv2, idx2, sc2, q2 = op(k, v, ik, kv, index, scale, seq_lens, tables, qsl, rank, q)
        return kv2, idx2, sc2, q2 * 2

    def make_args(t):
        return (
            _m((t, 1, D), BF16),
            _m((t, 1, D), BF16),
            _m((t, D), BF16),
            _m((t, HEADS, D), BF16),
        )

    assert_flag_keeps_placeholders(
        fn, make_args, FLAG, monkeypatch, BUCKETS, values=(0, 96)
    )


class _Group:
    world_size = 2

    def all_gather(self, x, dim):
        return torch.cat([x] * self.world_size, dim=dim)

    def reduce_scatter(self, x, dim):
        return x.chunk(self.world_size, dim=dim)[0].clone()


class _Metadata:
    def __init__(self, seq_lens, block_tables, query_start_loc, distribution):
        self.seq_lens = seq_lens
        self.block_tables = block_tables
        self.query_start_loc = query_start_loc
        self.request_distribution = distribution


def test_dcp_decode_op_keeps_placeholders(monkeypatch):
    """A Full layer's 4-bit DCP 2 decode op (one KV head per group, the c4 /
    c16 layout), whose score program writes the step's keys."""
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: _Group())

    def build():
        op = msa_ops.get_msa_dcp_op(
            128**-0.5 / 3, TOPK, 0, 1, 2, 4, fp4=True, decode_rows=4
        )
        msa_ops.get_msa_dcp_op.cache_clear()
        return op

    op = _keep("dcp", build)
    kv, index, scale = _caches()
    seq_lens, tables, qsl = _step_meta()
    dist = _m((3,), I32)
    rank = _m((1,), I32)
    hadamard = _m((D, D), BF16)

    def fn(q, k, v, iq, ik):
        meta = _Metadata(seq_lens, tables, qsl, dist)
        # Head-major q ([heads, T, D]); built token-major so that only the
        # token dim is marked dynamic (8 heads = the T8 bucket).
        return op(
            q.transpose(0, 1), k, v, iq, ik, kv, index, meta,
            dcp_rank=rank, scale_cache=scale, hadamard=hadamard,
        )  # fmt: skip

    def make_args(t):
        return (
            _m((t, HEADS, D), BF16),
            _m((t, 1, D), BF16),
            _m((t, 1, D), BF16),
            _m((t, 1, D), BF16),
            _m((t, D), BF16),
        )

    assert_flag_keeps_placeholders(
        fn, make_args, FLAG, monkeypatch, BUCKETS, values=(0, 96)
    )


def test_negative_control_flag_reorders_first_use(monkeypatch):
    """The check can fail: a flag read in the torch graph that moves one
    buffer's first use ahead of another's (the warmup-crash pattern) is
    reported."""
    from vllm_torchtpu import envs

    kv, index, scale = _caches()

    def fn(x):
        if getattr(envs, FLAG):
            return x * 2 + scale.sum() + kv.sum()
        return x * 2 + kv.sum() + scale.sum()

    with pytest.raises(AssertionError, match="placeholder lists differ"):
        assert_flag_keeps_placeholders(
            fn, lambda t: (_m((t, D), BF16),), FLAG, monkeypatch, BUCKETS,
            values=(0, 96),
        )  # fmt: skip
