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
"""TPU_MINIMAX_M3_DCP_GROUP_KV_PROJ (CPU): every rank's qkv_proj loads the
K/V/index-query rows of all KV heads of its DCP group, and the group gathers
then hand those rows on with no collective, equal to what the all-gathers
bring each rank."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_tpu")

from tests.models.minimax_m3.test_dcp_hp_balance import _gathered  # noqa: E402


def test_env_default_off(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_MINIMAX_M3_DCP_GROUP_KV_PROJ", raising=False)
    assert envs.TPU_MINIMAX_M3_DCP_GROUP_KV_PROJ is False
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_GROUP_KV_PROJ", "1")
    assert envs.TPU_MINIMAX_M3_DCP_GROUP_KV_PROJ is True


class _NoCollective:
    def all_gather(self, x, dim):
        raise AssertionError("projected group rows must not be gathered")


@pytest.mark.parametrize("dcp,reps", [(4, 2), (8, 2), (8, 4)])
def test_projected_rows_equal_gathered_rows(dcp, reps):
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    num_tokens, d, g = 24, 128, dcp // reps
    gen = torch.Generator().manual_seed(dcp + reps)

    def heads():
        return [
            torch.randn(num_tokens, 1, d, generator=gen).bfloat16() for _ in range(g)
        ]

    k, v, iq = heads(), heads(), heads()
    # Rank r projects only KV head r // reps without the flag, all g with it.
    own = [[x[r // reps] for r in range(dcp)] for x in (k, v, iq)]
    group_rows = [torch.cat(x, dim=1) for x in (k, v, iq)]
    for fn in (msa_ops.gather_group_kv, msa_ops.gather_group_kv_head_major):
        want = _gathered(fn, *own, dcp, reps)
        for r in range(dcp):
            got = fn(*group_rows, _NoCollective(), dcp, reps, torch.tensor([r]))
            if isinstance(got, tuple):
                for a, b in zip(want[r], got):
                    assert torch.equal(a, b)
            else:
                assert got.is_contiguous() and torch.equal(want[r], got)
    got = msa_ops._gather_group_rows(
        tuple(group_rows[:2]), _NoCollective(), dcp, reps, torch.tensor([0])
    )
    assert all(torch.equal(a, b) for a, b in zip(group_rows[:2], got))


def _linear(monkeypatch, cls, tp, rank, *args):
    import vllm.model_executor.layers.linear as vllm_linear
    import vllm.model_executor.parameter as vllm_param

    from vllm_torchtpu.models.minimax_m3 import attention

    for mod in (vllm_linear, vllm_param, attention):
        monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: tp)
    for mod in (vllm_linear, vllm_param):
        monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: rank)
    return cls(*args)


@pytest.mark.parametrize("v2", [False, True])
@pytest.mark.parametrize("tp,dcp", [(8, 4), (8, 8), (16, 8)])
def test_group_qkv_loads_the_group_heads(monkeypatch, tp, dcp, v2):
    from vllm.model_executor.layers.linear import MinimaxM3QKVParallelLinearWithIndexer
    from vllm.model_executor.parameter import ModelWeightParameter

    from vllm_torchtpu.models.minimax_m3.attention import (
        MinimaxM3GroupKVQKVParallelLinear,
    )

    hidden, d, heads, kv_heads = 64, 16, 32, 4
    reps = tp // kv_heads
    g = dcp // reps
    gen = torch.Generator().manual_seed(tp + dcp)
    full = {
        "q": torch.randn(heads * d, hidden, generator=gen),
        "k": torch.randn(kv_heads * d, hidden, generator=gen),
        "v": torch.randn(kv_heads * d, hidden, generator=gen),
        "index_q": torch.randn(kv_heads * d, hidden, generator=gen),
        "index_k": torch.randn(d, hidden, generator=gen),
    }

    def loaded(layer):
        if not v2:
            for shard, w in full.items():
                layer.weight_loader(layer.weight, w, shard)
            return layer.weight.data
        param = ModelWeightParameter(
            data=torch.empty_like(layer.weight.data),
            input_dim=1,
            output_dim=0,
            weight_loader=layer.weight_loader_v2,
        )
        for shard, w in full.items():
            param.weight_loader(param, w, shard)
        return param.data

    for rank in range(tp):
        group = _linear(
            monkeypatch,
            MinimaxM3GroupKVQKVParallelLinear,
            tp,
            rank,
            hidden,
            d,
            heads,
            kv_heads,
            g,
            None,
            "qkv_proj",
        )
        base = _linear(
            monkeypatch,
            MinimaxM3QKVParallelLinearWithIndexer,
            tp,
            rank,
            hidden,
            d,
            heads,
            kv_heads,
            kv_heads,
            d,
        )
        w, w0 = loaded(group), loaded(base)
        nq = heads // tp * d
        assert w.shape == (nq + 3 * g * d + d, hidden)
        lane = rank // dcp
        assert torch.equal(w[:nq], w0[:nq])
        for i, shard in enumerate(("k", "v", "index_q")):
            got = w[nq + i * g * d : nq + (i + 1) * g * d]
            assert torch.equal(got, full[shard][lane * g * d : (lane + 1) * g * d])
            # The rank's own KV head is head (rank % dcp) // reps of its group.
            own = (rank % dcp) // reps
            assert torch.equal(
                got[own * d : (own + 1) * d], w0[nq + i * d : nq + (i + 1) * d]
            )
        assert torch.equal(w[-d:], w0[-d:])


# The served DCP4 4-bit op (two KV heads per group): a decode step (12 x 8
# rows) and a head-parallel step trace under Dynamo with the group's rows
# projected, and gather none of them.
_TRACE_ENVS = {
    "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER": "1",
    "TPU_MINIMAX_M3_K29_GLUE": "unrot2d+rs8+kvhm",
    "TPU_MINIMAX_M3_DCP_HEADS_QCAND_GATHER_MAX_TOKENS": "96",
    "TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS": "96",
}


@pytest.mark.parametrize("num_tokens,seqs", [(96, 12), (4096, 13)])
def test_projected_rows_trace_without_kv_gather(monkeypatch, num_tokens, seqs):
    from tests.models.minimax_m3 import test_msa_index_reuse_fake_tracing as ft
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    shape = dict(ft.SERVED["c64"], dcp=4, g=2, seqs=seqs)
    for k, v in _TRACE_ENVS.items():
        monkeypatch.setenv(k, v)

    class Group(ft._Group):
        def all_gather(self, x, dim):
            # K/V/index-query rows: [.., 3, D] or [.., 3 * D].
            d = ft.HEAD_DIM
            assert x.shape[-1] != 3 * d and tuple(x.shape[-2:]) != (3, d), x.shape
            return super().all_gather(x, dim)

    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: Group(shape["dcp"]))
    # A scale of its own: one op name per configuration in this process.
    op = msa_ops.get_msa_dcp_op(
        ft.SCALE * 3.125, ft.TOPK, 0, 1, 4, shape["reps"], fp4=True, decode_rows=8
    )
    meta = ft._Metadata(
        *[t.to("meta") for t in ft._meta(shape)], ft._empty((3,), ft.I32).to("meta")
    )
    g, d = shape["g"], ft.HEAD_DIM
    args = [
        ft._empty((num_tokens, shape["heads"], d), ft.BF16),
        *(ft._empty((num_tokens, g, d), ft.BF16) for _ in range(3)),
        ft._empty((num_tokens, d), ft.BF16),
    ]
    args = [a.to("meta") for a in args]
    caches = [ft._kv(shape).to("meta"), ft._index(shape).to("meta")]
    extra = dict(
        dcp_rank=ft._empty((1,), ft.I32).to("meta"),
        scale_cache=ft._scale(shape).to("meta"),
        hadamard=ft._empty((d, d), ft.BF16).to("meta"),
    )
    torch._dynamo.reset()

    def fn(q, k, v, iq, ik):
        return op(q, k, v, iq, ik, *caches, meta, **extra) + 1

    out = torch.compile(fn, backend="eager", fullgraph=True)(*args)
    assert out.shape[0] == num_tokens


def test_projected_rows_keep_placeholders_across_buckets(monkeypatch):
    """A decode bucket and a head-parallel bucket give the compiled region the
    same inputs in the same order (tests/utils/placeholder_signature.py): the
    warmup hands one trace's executable to the other."""
    from tests.models.minimax_m3 import test_msa_index_reuse_fake_tracing as ft
    from tests.utils.placeholder_signature import assert_same_placeholders
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    shape = dict(ft.SERVED["c64"], dcp=4, g=2, seqs=48)
    for k, v in _TRACE_ENVS.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: ft._Group(shape["dcp"]))
    op = msa_ops.get_msa_dcp_op(
        ft.SCALE * 3.625, ft.TOPK, 0, 1, 4, shape["reps"], fp4=True, decode_rows=8
    )
    meta = ft._Metadata(
        *[t.to("meta") for t in ft._meta(shape)], ft._empty((3,), ft.I32).to("meta")
    )
    caches = [ft._kv(shape).to("meta"), ft._index(shape).to("meta")]
    extra = dict(
        dcp_rank=ft._empty((1,), ft.I32).to("meta"),
        scale_cache=ft._scale(shape).to("meta"),
        hadamard=ft._empty((ft.HEAD_DIM, ft.HEAD_DIM), ft.BF16).to("meta"),
    )
    g, d = shape["g"], ft.HEAD_DIM

    def make_args(t):
        return [
            ft._empty((t, shape["heads"], d), ft.BF16).to("meta"),
            *(ft._empty((t, g, d), ft.BF16).to("meta") for _ in range(3)),
            ft._empty((t, d), ft.BF16).to("meta"),
        ]

    def fn(q, k, v, iq, ik):
        return op(q, k, v, iq, ik, *caches, meta, **extra)

    assert_same_placeholders(
        {"group_kv": fn}, make_args, (16, 96, 192, 384, 1024, 4096, 8192)
    )


# The TP8 / DCP8 decode leg (four KV heads per group, pre-rotated queries,
# fp8 decode QK): its steps route the K/V to their owners
# (TPU_MINIMAX_M3_DCP_KV_OWNER_WRITE) or let the query heads ride the K/V
# gather; projected rows take neither and gather no K/V.
_DCP8_DECODE_ENVS = {
    "TPU_MINIMAX_M3_MSA_DECODE_QK8_MIN_TOKENS": "16",
    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": (
        "noclamp+defer+lanes+ds+spread+pages256+even+oneclass+vout+half"
    ),
}


@pytest.mark.parametrize("num_tokens", [32, 128, 512])
def test_dcp8_decode_projected_rows_route_no_kv_collective(monkeypatch, num_tokens):
    from tests.models.minimax_m3 import test_msa_index_reuse_fake_tracing as ft
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    shape = dict(ft.SERVED["c64"], seqs=num_tokens // 8)
    assert (shape["dcp"], shape["reps"], shape["g"]) == (8, 2, 4)
    for k, v in _DCP8_DECODE_ENVS.items():
        monkeypatch.setenv(k, v)

    class Group(ft._Group):
        def all_gather(self, x, dim):
            d = ft.HEAD_DIM
            assert x.shape[-1] % (2 * d) and tuple(x.shape[-2:]) != (3, d), x.shape
            return super().all_gather(x, dim)

    def refused(name):
        def factory(*args, **kwargs):
            def op(*a, **kw):
                raise AssertionError(f"{name} called with projected group rows")

            return op

        return factory

    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: Group(shape["dcp"]))
    monkeypatch.setattr(
        msa_ops, "_get_dcp_owner_write_op", refused("the owner exchange")
    )
    monkeypatch.setattr(msa_ops, "_get_dcp_rows_gather_op", refused("the rows gather"))
    op = msa_ops.get_msa_dcp_op(
        ft.SCALE * 2.875, ft.TOPK, 0, 1, 8, shape["reps"], fp4=True, decode_rows=8,
        queries_prerotated=True,
    )  # fmt: skip
    meta = ft._Metadata(
        *[t.to("meta") for t in ft._meta(shape)], ft._empty((3,), ft.I32).to("meta")
    )
    g, d = shape["g"], ft.HEAD_DIM
    args = [
        ft._empty((num_tokens, shape["heads"], d), ft.BF16),
        *(ft._empty((num_tokens, g, d), ft.BF16) for _ in range(3)),
        ft._empty((num_tokens, d), ft.BF16),
    ]
    args = [a.to("meta") for a in args]
    caches = [ft._kv(shape).to("meta"), ft._index(shape).to("meta")]
    extra = dict(
        dcp_rank=ft._empty((1,), ft.I32).to("meta"),
        scale_cache=ft._scale(shape).to("meta"),
        hadamard=ft._empty((d, d), ft.BF16).to("meta"),
    )
    torch._dynamo.reset()

    def fn(q, k, v, iq, ik):
        return op(q, k, v, iq, ik, *caches, meta, **extra) + 1

    out = torch.compile(fn, backend="eager", fullgraph=True)(*args)
    assert out.shape[0] == num_tokens
