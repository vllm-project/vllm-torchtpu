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
"""model_plan dcp_group_kv_proj (CPU): every rank's qkv_proj loads the
K/V/index-query rows of all KV heads of its DCP group, and the group gathers
then hand those rows on with no collective, equal to what the all-gathers
bring each rank."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_tpu")

from tests.models.minimax_m3.experimental.test_dcp_hp_balance import (  # noqa: E402
    _gathered,
)
from vllm_torchtpu.models.minimax_m3.experimental import (  # noqa: E402
    plan as model_plan,
)
from vllm_torchtpu.models.minimax_m3.experimental import profiles  # noqa: E402


def test_knob_default_off_and_dk_profile():
    from vllm_torchtpu.models.minimax_m3.experimental.variants import KNOBS

    assert KNOBS["dcp_group_kv_proj"].default is False
    for name, slots in profiles.PROFILES.items():
        if not (
            name.startswith("agentx-disagg-decode-s18c2-dk")
            or name == "agentx-disagg-decode-s18c2-gkv"
            or name.startswith("agentx-disagg-decode-s18c2-v11")
            or name.startswith("agentx-disagg-decode-s18c2-v12")
        ):
            assert slots["dcp_group_kv_proj"] == ("off",), name
    base = profiles.PROFILES["agentx-disagg-decode-s18c2"]
    dk = profiles.PROFILES["agentx-disagg-decode-s18c2-dk"]
    changed = {slot: dk[slot] for slot in dk if dk[slot] != base[slot]}
    assert changed == {
        "dcp_group_kv_proj": ("on",),
        "spec_verify_row_scoped_logits": ("on",),
    }
    # The old code refused the index split's exchange with group rows.
    assert dk["msa_index_split_max_tokens"] == ("0",)
    assert dk["nvfp4_dense"] == ("off",)


class _NoCollective:
    def all_gather(self, x, dim):
        raise AssertionError("projected group rows must not be gathered")


@pytest.mark.parametrize("dcp,reps", [(4, 2), (8, 2), (8, 4)])
def test_projected_rows_equal_gathered_rows(dcp, reps):
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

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

    from vllm_torchtpu.models.minimax_m3.experimental import attention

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

    from vllm_torchtpu.models.minimax_m3.experimental.attention import (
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
_TRACE_KNOBS = {
    "hp_exchange_overlap_indexer": "1",
    "k29_glue": "unrot2d+rs8+kvhm",
    "dcp_heads_merge_a2a_max_tokens": "96",
}


@pytest.mark.parametrize("num_tokens,seqs", [(96, 12), (4096, 13)])
def test_projected_rows_trace_without_kv_gather(monkeypatch, num_tokens, seqs):
    from tests.models.minimax_m3.experimental import (
        test_msa_index_reuse_fake_tracing as ft,
    )
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

    shape = dict(ft.SERVED["c64"], dcp=4, g=2, seqs=seqs)
    for k, v in _TRACE_KNOBS.items():
        model_plan.pin_value(k, v, monkeypatch)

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
    from tests.models.minimax_m3.experimental import (
        test_msa_index_reuse_fake_tracing as ft,
    )
    from tests.utils.placeholder_signature import assert_same_placeholders
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

    shape = dict(ft.SERVED["c64"], dcp=4, g=2, seqs=48)
    for k, v in _TRACE_KNOBS.items():
        model_plan.pin_value(k, v, monkeypatch)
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
# (dcp_kv_owner_write) or let the query heads ride the K/V gather;
# projected rows take neither and gather no K/V.
_DCP8_DECODE_KNOBS = {
    "msa_decode_qk8_min_tokens": "16",
    "indexer_decode_opt": (
        "noclamp+defer+lanes+ds+spread+pages256+even+oneclass+vout+half"
    ),
    "dcp_kv_owner_write": "64-512",
    "dcp_pallas_gather": (
        "rows=1-512,shared=1-512,cand=1-512,q=1-48,kvq=1-48,skvq=1-96"
    ),
}


@pytest.mark.parametrize("num_tokens", [32, 128, 512])
def test_dcp8_decode_projected_rows_route_no_kv_collective(monkeypatch, num_tokens):
    from tests.models.minimax_m3.experimental import (
        test_msa_index_reuse_fake_tracing as ft,
    )
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa as msa_ops

    shape = dict(ft.SERVED["c64"], seqs=num_tokens // 8)
    assert (shape["dcp"], shape["reps"], shape["g"]) == (8, 2, 4)
    for k, v in _DCP8_DECODE_KNOBS.items():
        model_plan.pin_value(k, v, monkeypatch)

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


def test_one_lever_profiles():
    base = profiles.PROFILES["agentx-disagg-decode-s18c2"]
    for name, slot in (
        ("agentx-disagg-decode-s18c2-gkv", "dcp_group_kv_proj"),
        ("agentx-disagg-decode-s18c2-rsl", "spec_verify_row_scoped_logits"),
    ):
        prof = profiles.PROFILES[name]
        changed = {s: prof[s] for s in prof if prof[s] != base[s]}
        assert changed == {slot: ("on",)}, name


def test_low_batch_dk_profiles():
    base = profiles.PROFILES["agentx-disagg-decode-s18c2-dk"]
    fc = {"dcp_fused_comms": ("1-512",)}
    fp4 = {"nvfp4_dense": ("on",), "nvfp4_dense_max_rows": ("256",)}
    for name, want in (
        ("agentx-disagg-decode-s18c2-dk-fc", fc),
        ("agentx-disagg-decode-s18c2-dk-fp4", fp4),
        ("agentx-disagg-decode-s18c2-dk-lc", {**fc, **fp4}),
        ("agentx-disagg-decode-s18c2-dk-c", {"fused_residual_ar_selftest_nonflat_tol": ("on",)}),
        ("agentx-disagg-decode-s18c2-dk-svlr", {"spec_verify_logit_rows": ("on",)}),
        ("agentx-disagg-decode-s18c2-dk-e", {"ar_norm_min_rows": ("96",)}),
        (
            "agentx-disagg-decode-s18c2-dk-w8",
            {"fp8_w8a8_min_rows": ("256",), "fp8_w8a8_max_rows": ("512",)},
        ),
        (
            "agentx-disagg-decode-s18c2-dk-c512",
            {
                "fp8_widen_linears": (
                    "qkv_proj@97-512;o_proj@97-512;shared_experts.gate_up_proj@64-512;"
                    "mlp.gate_up_proj@97-192;mlp.down_proj@97-448",
                ),
                "fp8_widen_row_split": ("on",),
                "sampler_mask_row_chunk": ("48",),
            },
        ),
        (
            "agentx-disagg-decode-s18c2-dk-lb2",
            {"dcp_fused_comms": ("1-48",), "nvfp4_dense": ("on",), "nvfp4_dense_max_rows": ("64",)},
        ),
        (
            "agentx-disagg-decode-s18c2-v11a",
            {
                "dcp_fused_comms": ("1-48",),
                "nvfp4_dense": ("on",),
                "nvfp4_dense_max_rows": ("64",),
                "fp8_widen_linears": (
                    "qkv_proj@97-512;o_proj@97-512;shared_experts.gate_up_proj@64-512;"
                    "mlp.gate_up_proj@97-192;mlp.down_proj@97-448",
                ),
                "fp8_widen_row_split": ("on",),
                "sampler_mask_row_chunk": ("48",),
            },
        ),
        (
            "agentx-disagg-decode-s18c2-v11a-fa",
            {
                "dcp_fused_comms": ("1-48",),
                "nvfp4_dense": ("on",),
                "nvfp4_dense_max_rows": ("64",),
                "fp8_widen_linears": (
                    "qkv_proj@97-512;o_proj@97-512;shared_experts.gate_up_proj@64-512;"
                    "mlp.gate_up_proj@97-192;mlp.down_proj@97-448",
                ),
                "fp8_widen_row_split": ("on",),
                "sampler_mask_row_chunk": ("48",),
                # dcp_cand_q_one_gather is on in the s18c2 base already.
            },
        ),
        (
            "agentx-disagg-decode-s18c2-dk-ce",
            {"fused_residual_ar_selftest_nonflat_tol": ("on",), "ar_norm_min_rows": ("96",)},
        ),
        (
            "agentx-disagg-decode-s18c2-dk-lb",
            {
                "ar_norm_min_rows": ("96",),
                "dcp_fused_comms": ("1-48",),
                "nvfp4_dense": ("on",),
                "nvfp4_dense_max_rows": ("64",),
            },
        ),
        (
            "agentx-disagg-decode-s18c2-dk-c-svlr",
            {"fused_residual_ar_selftest_nonflat_tol": ("on",), "spec_verify_logit_rows": ("on",)},
        ),
    ):
        prof = profiles.PROFILES[name]
        changed = {s: prof[s] for s in prof if prof[s] != base[s]}
        assert changed == want, name


def test_v12_profiles():
    """v12 = s18c2 + the 12-22 decode kernel set; v12-v11a adds the v11a
    levers; -os adds the one-shot all-reduce range."""
    base = profiles.PROFILES["agentx-disagg-decode-s18c2"]
    v12 = profiles.PROFILES["agentx-disagg-decode-s18c2-v12"]
    assert base["dcp_cand_q_one_gather"] == ("on",)
    changed = {s: v12[s] for s in v12 if v12[s] != base[s]}
    assert changed == {s: (v,) for s, v in profiles.D_DECODE_V12.items()}
    v11a = profiles.PROFILES["agentx-disagg-decode-s18c2-v12-v11a"]
    assert {s for s in v11a if v11a[s] != v12[s]} == {
        "dcp_fused_comms", "nvfp4_dense", "nvfp4_dense_max_rows",
        "fp8_widen_linears", "fp8_widen_row_split", "sampler_mask_row_chunk",
    }
    os_ = profiles.PROFILES["agentx-disagg-decode-s18c2-v12-v11a-os"]
    assert {s: os_[s] for s in os_ if os_[s] != v11a[s]} == {
        "tp_ar_oneshot_rows": ("40-64",)
    }
