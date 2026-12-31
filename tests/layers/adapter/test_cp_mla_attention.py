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
"""The MLA DCP head gather and log-sum-exp merge (`cp_mla_attention`), the
position-ownership rule the indexer's return leg and the KV write agree on, and
the kernel `return_lse` flag the merge is built on."""

import concurrent.futures
import math
import threading
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from absl.testing import parameterized

from vllm_torchtpu.distributed import dcp_comm
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    cp_global_to_local,
    cp_owner_rank,
)
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla_kernel
from vllm_torchtpu.layers.adapter import cp_mla_attention as cp_mla
from vllm_torchtpu.layers.core import attention_interface


class _FakeTpuTensor:
    """Minimal TPU-tagged tensor wrapper for CPU dispatch tests."""

    def __init__(self, inner: torch.Tensor):
        self._t = inner
        self.shape = inner.shape
        self.dtype = inner.dtype
        self.device = SimpleNamespace(type="tpu")

    def transpose(self, d0: int, d1: int):
        return self._t.transpose(d0, d1)


class _FakeGroup:
    """Serves `all_gather`/`reduce_scatter` from a full stack of rank partials"""

    def __init__(self, outputs, lses, rank):
        self.world_size = len(lses)
        self.rank_in_group = rank
        self._outputs = outputs  # [D, T, N, V] f32
        self._lses = lses  # [D, T, N] f32

    def all_gather(self, tensor, dim=0):
        assert dim == 0 and tensor.shape[0] == 1
        return self._lses.clone()

    def _reduced(self, dtype):
        total = None
        for rank in range(self.world_size):
            peer = _FakeGroup(self._outputs, self._lses, rank)
            peer.reduce_scatter = lambda tensor, dim: tensor
            term = dcp_comm.cp_lse_ag_out_rs(
                self._outputs[rank], self._lses[rank], peer
            )
            total = term if total is None else total + term
        return total.to(dtype)

    def reduce_scatter(self, tensor, dim=-1):
        total = self._reduced(tensor.dtype)
        width = total.shape[dim] // self.world_size
        return total.narrow(dim, self.rank_in_group * width, width)


def _merge_as_rank(outputs, lses, rank, monkeypatch):
    """The merge as rank `r` sees it: its own head block of the whole answer"""
    group = _FakeGroup(outputs, lses, rank)
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: group)
    return cp_mla.merge_lse_partials_scatter_heads(outputs[rank], lses[rank])


def _merge_whole(outputs, lses, monkeypatch):
    """The full merged tensor, reassembled from every rank's scatter block"""
    return torch.cat(
        [
            _merge_as_rank(outputs, lses, rank, monkeypatch)
            for rank in range(outputs.shape[0])
        ],
        dim=1,
    )


def _reference_merge(outputs, lses):
    """`o = sum_r softmax_r(lse) * o_r` in f64 numpy"""
    out = outputs.numpy().astype(np.float64)
    lse = lses.numpy().astype(np.float64)
    shift = np.where(np.isfinite(lse), lse, -np.inf).max(axis=0)
    shift = np.where(np.isfinite(shift), shift, 0.0)
    weights = np.where(np.isfinite(lse), np.exp(lse - shift[None]), 0.0)
    denom = weights.sum(axis=0)
    weights = weights / np.where(denom > 0.0, denom, 1.0)
    return (out * weights[..., None]).sum(axis=0)


def _partials(rng, dcp_size, tokens=8, local_heads=2, vdim=16, empty=()):
    """Per-rank partials"""
    heads = dcp_size * local_heads
    outputs = torch.from_numpy(
        rng.standard_normal((dcp_size, tokens, heads, vdim)).astype(np.float32)
    )
    lses = torch.from_numpy(
        (rng.standard_normal((dcp_size, tokens, heads)) * 4).astype(np.float32)
    )
    for rank, token in empty:
        lses[rank, token] = float("-inf")
    return outputs, lses


@pytest.mark.parametrize("dcp_size", [2, 4, 8, 16])
def test_torch_merge_matches_the_reference(dcp_size, monkeypatch):
    outputs, lses = _partials(np.random.default_rng(20260907), dcp_size)
    got = _merge_whole(outputs, lses, monkeypatch).numpy()
    np.testing.assert_allclose(
        got, _reference_merge(outputs, lses), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_rs_bf16_flag_sets_the_reduce_scatter_dtype(enabled, monkeypatch):
    """TPU_DCP_RS_OUT_PRECISION rounds the terms to the output dtype before the
    reduce-scatter; off, they cross in f32. The result keeps the output dtype."""
    monkeypatch.setattr(
        cp_mla.envs,
        "TPU_DCP_RS_OUT_PRECISION",
        enabled,
        raising=False,
    )
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A", False)
    outputs, lses = _partials(np.random.default_rng(5), 4)
    outputs = outputs.to(torch.bfloat16)
    group = _FakeGroup(outputs, lses, 0)
    seen = []
    inner = group.reduce_scatter

    def spy(tensor, dim=-1):
        seen.append(tensor.dtype)
        return inner(tensor, dim)

    group.reduce_scatter = spy
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: group)
    got = cp_mla.merge_lse_partials_scatter_heads(outputs[0], lses[0])
    assert seen == [torch.bfloat16 if enabled else torch.float32]
    assert got.dtype == torch.bfloat16


def test_rs_bf16_flag_leaves_the_drafter_in_f32(monkeypatch):
    """The MTP drafter (is_backbone=False) keeps the f32 reduce-scatter even
    with TPU_DCP_RS_OUT_PRECISION on."""
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_RS_OUT_PRECISION", True, raising=False)
    outputs, lses = _partials(np.random.default_rng(6), 4)
    outputs = outputs.to(torch.bfloat16)
    group = _FakeGroup(outputs, lses, 0)
    seen = []
    inner = group.reduce_scatter

    def spy(tensor, dim=-1):
        seen.append(tensor.dtype)
        return inner(tensor, dim)

    group.reduce_scatter = spy
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: group)
    got = cp_mla.merge_lse_partials_scatter_heads(
        outputs[0], lses[0], is_backbone=False
    )
    assert seen == [torch.float32]
    assert got.dtype == torch.bfloat16


def test_glm52_fp8_default_reduce_scatters_in_bf16(monkeypatch):
    """GLM-5.2-FP8 (bf16 activations, 64 heads, kv_lora_rank 512) at DCP=16:
    with the flag at its default, the merge passes rs_dtype=bf16."""
    monkeypatch.delenv("TPU_DCP_RS_OUT_PRECISION", raising=False)
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A", False)
    dcp, heads, kv_lora_rank = 16, 64, 512
    outputs, lses = _partials(
        np.random.default_rng(52),
        dcp,
        tokens=4,
        local_heads=heads // dcp,
        vdim=kv_lora_rank,
    )
    outputs = outputs.to(torch.bfloat16)
    group = _FakeGroup(outputs, lses, 3)
    seen = []
    real = cp_mla.cp_lse_ag_out_rs

    def spy(output, lse, grp, **kwargs):
        seen.append(kwargs.get("rs_dtype"))
        return real(output, lse, grp, **kwargs)

    monkeypatch.setattr(cp_mla, "cp_lse_ag_out_rs", spy)
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: group)
    got = cp_mla.merge_lse_partials_scatter_heads(outputs[3], lses[3])
    assert seen == [torch.bfloat16]
    assert got.dtype == torch.bfloat16
    assert tuple(got.shape) == (4, heads // dcp, kv_lora_rank)
    np.testing.assert_allclose(
        got.float().numpy(),
        _reference_merge(outputs.float(), lses)[:, 12:16],
        rtol=2e-2,
        atol=2e-2,
    )


@pytest.mark.parametrize("dcp_size", [2, 8])
def test_projecting_before_the_merge_and_narrow_scale(dcp_size, monkeypatch):
    rng = np.random.default_rng(20261009)
    outputs, lses = _partials(rng, dcp_size, empty=((0, 1), (dcp_size - 1, 5)))
    heads, vdim = outputs.shape[2], outputs.shape[3]
    w_uv = torch.from_numpy(
        (rng.standard_normal((heads, vdim, 8)) / 8).astype(np.float32)
    )
    projected = torch.stack(
        [cp_mla.project_uv_heads(outputs[r], w_uv, None) for r in range(dcp_size)]
    )
    got = _merge_whole(projected, lses, monkeypatch).numpy()
    want = np.einsum(
        "thv,hvd->thd", _reference_merge(outputs, lses), w_uv.double().numpy()
    )
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)

    p_bf16, w_bf16 = outputs[0].to(torch.bfloat16), w_uv.to(torch.bfloat16)
    exact64 = cp_mla.project_uv_heads(p_bf16, w_bf16, None).double().numpy()
    narrow = cp_mla.project_uv_heads(p_bf16, w_bf16, None, out_dtype=torch.bfloat16)
    assert narrow.dtype == torch.bfloat16
    assert (
        np.abs(narrow.double().numpy() - exact64) <= 2.0**-8 * np.abs(exact64) + 1e-6
    ).all()

    scale = torch.from_numpy(rng.uniform(0.5, 2.0, (heads, 1, 8)).astype(np.float32))
    np.testing.assert_allclose(
        cp_mla.project_uv_heads(outputs[0], w_uv, scale).numpy(),
        cp_mla.project_uv_heads(outputs[0], w_uv * scale, None).numpy(),
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        cp_mla.project_uv_heads(p_bf16, w_bf16, scale, out_dtype=torch.bfloat16),
        cp_mla.project_uv_heads(p_bf16, w_bf16, scale).to(torch.bfloat16),
    )


@pytest.mark.parametrize("use_head_major_rescale", [False, True])
@pytest.mark.parametrize(
    "rs_bf16, is_backbone, want",
    [
        (True, True, torch.bfloat16),
        (True, False, torch.float32),
        (False, True, torch.float32),
    ],
)
def test_a_projected_partial_crosses_in_the_wire_dtype(
    rs_bf16, is_backbone, want, use_head_major_rescale, monkeypatch
):
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_RS_OUT_PRECISION", rs_bf16)
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A", False)
    outputs, lses = _partials(np.random.default_rng(12), 4)
    group = _FakeGroup(outputs, lses, 0)
    seen, inner = [], group.reduce_scatter
    group.reduce_scatter = lambda t, dim=-1: seen.append(t.dtype) or inner(t, dim)
    seen_head_major: list[bool | None] = []
    real_ag_rs = cp_mla.cp_lse_ag_out_rs

    def spy_ag_rs(output, lse, grp, **kwargs):
        seen_head_major.append(kwargs.get("use_head_major_rescale"))
        return real_ag_rs(output, lse, grp, **kwargs)

    monkeypatch.setattr(cp_mla, "cp_lse_ag_out_rs", spy_ag_rs)
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: group)
    got = cp_mla.merge_lse_partials_scatter_heads(
        outputs[0],
        lses[0],
        is_backbone=is_backbone,
        wire_dtype=torch.bfloat16,
        use_head_major_rescale=use_head_major_rescale,
    )
    assert seen == [want] and got.dtype == torch.float32
    assert seen_head_major == [use_head_major_rescale]


@pytest.mark.parametrize("chunk,dcp_size", [(3, 2), (8, 8)])
def test_unscattered_terms_sum_to_the_merge(dcp_size, chunk, monkeypatch):
    outputs, lses = _partials(np.random.default_rng(20261017), dcp_size, empty=[(0, 1)])
    outputs[0, 1] = float("nan")
    total = torch.zeros(())
    for rank in range(dcp_size):
        monkeypatch.setattr(
            cp_mla, "get_dcp_group", lambda r=rank: _FakeGroup(outputs, lses, r)
        )
        pieces = cp_mla.weight_lse_partials(
            outputs[rank], lses[rank], torch.float8_e4m3fn, chunk
        )
        assert [q.shape[0] for q, _ in pieces] == [
            len(c) for c in torch.arange(outputs.shape[1]).split(chunk)
        ]
        total = total + torch.cat([q.float() * s for q, s in pieces]).view(
            outputs.shape[1:]
        )
    want = _reference_merge(outputs.nan_to_num(0.0), lses)
    peak = outputs.nan_to_num(0.0).abs().amax(dim=(0, 2, 3)).numpy()
    np.testing.assert_array_less(
        np.abs(total.numpy() - want),
        np.broadcast_to(dcp_size * peak[:, None, None] / 16, want.shape),
    )


def test_weight_lse_partials_tpu_wrapper_args_and_fake(monkeypatch):
    """Pin the TPU dispatch wrapper (`transpose(0, 1)`, `c * chunk`, dtype, fake)."""
    tokens, heads, dim, chunk = 1152, 8, 128, 512
    outputs, lses = _partials(
        np.random.default_rng(20261222),
        2,
        tokens=tokens,
        local_heads=heads // 2,
        vdim=dim,
    )
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: _FakeGroup(outputs, lses, 0))

    calls: list[tuple[tuple[int, ...], tuple[int, ...], int, str]] = []

    def fake_op(head_major, own, merged, start, dtype):
        calls.append((tuple(head_major.shape), tuple(own.shape), start, dtype))
        return cp_mla._fake_lse_rescale_quantize(head_major, own, merged, start, dtype)

    monkeypatch.setattr(cp_mla, "_lse_rescale_quantize", fake_op)
    pieces = cp_mla.weight_lse_partials(
        _FakeTpuTensor(outputs[0]), lses[0], torch.float8_e4m3fn, chunk
    )
    assert calls == [
        ((heads, tokens, dim), (512, heads), 0, "float8_e4m3fn"),
        ((heads, tokens, dim), (512, heads), 512, "float8_e4m3fn"),
        ((heads, tokens, dim), (128, heads), 1024, "float8_e4m3fn"),
    ]
    assert [(q.shape, q.dtype, s.shape, s.dtype) for q, s in pieces] == [
        ((512, heads * dim), torch.float8_e4m3fn, (512, 1), torch.float32),
        ((512, heads * dim), torch.float8_e4m3fn, (512, 1), torch.float32),
        ((128, heads * dim), torch.float8_e4m3fn, (128, 1), torch.float32),
    ]


@pytest.mark.tpu_test
def test_weight_lse_partials_tpu_matches_cpu_reference(monkeypatch):
    """Run the TPU `weight_lse_partials` branch with T > chunk and `-inf` LSE rows."""
    if jax.default_backend() != "tpu":
        pytest.skip("weight_lse_partials TPU branch requires a TPU")
    tokens, heads, dim, chunk = 1024, 8, 128, 512
    outputs, lses = _partials(
        np.random.default_rng(20261223),
        2,
        tokens=tokens,
        local_heads=heads // 2,
        vdim=dim,
        empty=[(0, 0), (0, 513)],
    )
    outputs = outputs.to(torch.bfloat16)
    outputs[0, 0] = float("nan")
    outputs[0, 513] = float("nan")

    cpu_group = _FakeGroup(outputs, lses, 0)
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: cpu_group)
    cpu_pieces = cp_mla.weight_lse_partials(
        outputs[0], lses[0], torch.float8_e4m3fn, chunk
    )

    tpu_group = SimpleNamespace(
        world_size=2,
        all_gather=lambda t, dim=0: lses.to(t.device),
    )
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: tpu_group)
    tpu_pieces = cp_mla.weight_lse_partials(
        outputs[0].to("tpu"), lses[0].to("tpu"), torch.float8_e4m3fn, chunk
    )
    assert len(tpu_pieces) == len(cpu_pieces) == 2
    for (tq, ts), (cq, cs) in zip(tpu_pieces, cpu_pieces):
        tq_cpu = tq.cpu()
        ts_np = ts.cpu().numpy()
        cs_np = cs.numpy()
        got = (tq_cpu.float() * ts.cpu()).numpy()
        want = (cq.float() * cs).numpy()
        assert not np.isnan(got).any()
        nonzero = cs_np > 0
        assert nonzero.any() and not nonzero.all()
        np.testing.assert_allclose(ts_np[nonzero], cs_np[nonzero], rtol=1e-5, atol=1e-6)
        assert (tq_cpu.float().numpy()[(cs_np == 0).squeeze(-1)] == 0).all()
        np.testing.assert_array_less(
            np.abs(got - want), np.abs(want) / 8 + cs_np / 256 + 1e-6
        )


def test_cp_lse_ag_out_rs_default_uses_weight_by_lse(monkeypatch):
    """Default TPU DCP merge keeps `weight_by_lse`; Pallas rescale is opt-in."""

    called: list[str] = []

    def fake_pallas(out, lse, merged, out_dtype):
        called.append(f"pallas:{out_dtype}")
        weight = torch.exp(lse - merged).unsqueeze(-1)
        weighted = out._t.to(torch.float32) * weight
        weighted = torch.where(weight > 0, weighted, torch.zeros_like(weighted))
        return weighted.to(getattr(torch, out_dtype)).transpose(0, 1).contiguous()

    orig_weight = dcp_comm.weight_by_lse

    def tracked_weight(out, lse, group):
        called.append("weight_by_lse")
        return orig_weight(out._t, lse, group)

    monkeypatch.setattr(dcp_comm, "_lse_rescale_head_major", fake_pallas)
    monkeypatch.setattr(dcp_comm, "weight_by_lse", tracked_weight)

    # Use tokens=3 != local_heads=4 so wrong reduce_scatter dim or missing
    # transpose fails shape/value checks.
    tokens, local_heads, dim = 3, 4, 128
    outputs, lses = _partials(
        np.random.default_rng(20261224),
        2,
        tokens=tokens,
        local_heads=local_heads,
        vdim=dim,
        empty=[(0, 1)],
    )
    outputs = outputs.to(torch.bfloat16)
    outputs[0, 1] = float("nan")
    expected_merged_lse = torch.logsumexp(lses, dim=0)

    def peer_weighted(peer_rank: int, dtype: torch.dtype) -> torch.Tensor:
        w = torch.exp(lses[peer_rank] - expected_merged_lse).unsqueeze(-1)
        term = outputs[peer_rank].to(torch.float32) * w
        return torch.where(w > 0, term, torch.zeros_like(term)).to(dtype)

    def make_group(rank: int):
        peer = 1 - rank

        def all_gather(t: torch.Tensor, dim: int = 0) -> torch.Tensor:
            assert dim == 0 and t.shape == (1, tokens, local_heads * 2)
            slices = [t[0] if i == rank else lses[i] for i in range(2)]
            return torch.stack(slices, dim=0)

        def reduce_scatter(t: torch.Tensor, dim: int = 1) -> torch.Tensor:
            other = peer_weighted(peer, t.dtype)
            if dim == 0:
                other = other.transpose(0, 1).contiguous()
            else:
                assert dim == 1
            assert t.shape == other.shape
            return (t + other).chunk(2, dim=dim)[rank]

        return SimpleNamespace(
            world_size=2,
            rank_in_group=rank,
            all_gather=all_gather,
            reduce_scatter=reduce_scatter,
        )

    # Raw env flag alone must not switch callers that keep the default.
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_DUPLICATE_O_PROJ", True)
    ref_results = []
    for rank in range(2):
        called.clear()
        ref_out, ref_lse = dcp_comm.cp_lse_ag_out_rs(
            _FakeTpuTensor(outputs[rank]),
            lses[rank],
            make_group(rank),
            return_lse=True,
            rs_dtype=torch.bfloat16,
        )
        assert called == ["weight_by_lse"]
        ref_results.append((ref_out, ref_lse))

    # Opt-in with ineligible head count (4, 128) or dim (8, 64) -> falls back
    # to weight_by_lse so shape[1] >= 8 and shape[2] % 128 == 0 are tested apart.
    small_grp = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        all_gather=lambda t, dim=0: torch.cat([t, t], dim=dim),
        reduce_scatter=lambda t, dim=1: t.chunk(2, dim=dim)[0],
    )
    for bad_heads, bad_dim in ((4, 128), (8, 64)):
        called.clear()
        out_small = _FakeTpuTensor(
            torch.ones((tokens, bad_heads, bad_dim), dtype=torch.bfloat16)
        )
        lse_small = torch.zeros((tokens, bad_heads), dtype=torch.float32)
        dcp_comm.cp_lse_ag_out_rs(
            out_small, lse_small, small_grp, use_head_major_rescale=True
        )
        assert called == ["weight_by_lse"]

    # Opt-in with (8, 128) on TPU -> dispatches Pallas head-major kernel and
    # matches weight_by_lse for both merged output and merged LSE on each rank.
    for rank in range(2):
        called.clear()
        got_out, got_lse = dcp_comm.cp_lse_ag_out_rs(
            _FakeTpuTensor(outputs[rank]),
            lses[rank],
            make_group(rank),
            return_lse=True,
            rs_dtype=torch.bfloat16,
            use_head_major_rescale=True,
        )
        assert called == ["pallas:bfloat16"]
        ref_out, ref_lse = ref_results[rank]
        assert got_out.shape == (tokens, local_heads, dim)
        assert got_out.dtype == torch.bfloat16
        assert got_lse.shape == (tokens, local_heads)
        torch.testing.assert_close(got_out, ref_out, rtol=0, atol=0)
        torch.testing.assert_close(got_lse, ref_lse, rtol=0, atol=0)
        torch.testing.assert_close(
            got_lse,
            expected_merged_lse[:, rank * local_heads : (rank + 1) * local_heads],
        )


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_each_rank_gets_its_own_block_of_one_answer(rank, monkeypatch):
    """The rank index must only select which head block comes back -- never
    change the arithmetic that produced it."""
    local_heads = 3
    outputs, lses = _partials(np.random.default_rng(11), 4, local_heads=local_heads)
    got = _merge_as_rank(outputs, lses, rank, monkeypatch).numpy()
    reference = _reference_merge(outputs, lses)
    np.testing.assert_allclose(
        got,
        reference[:, rank * local_heads : (rank + 1) * local_heads],
        rtol=1e-5,
        atol=1e-5,
    )


def test_ranks_owning_nothing_are_excluded(monkeypatch):
    """A `-inf` rank must contribute nothing -- not a small weight."""
    rng = np.random.default_rng(5)
    outputs, lses = _partials(rng, 4, empty=[(1, 3), (2, 3), (3, 3)])
    got = _merge_whole(outputs, lses, monkeypatch).numpy()
    # Token 3 is owned by rank 0 alone, so the merge must return rank 0's
    # output there verbatim.
    np.testing.assert_allclose(got[3], outputs[0, 3].numpy(), rtol=1e-6, atol=1e-6)


def test_a_token_no_rank_owns_is_zero_not_nan(monkeypatch):
    """Padding rows are `-inf` everywhere; `inf - inf` must not leak out."""
    rng = np.random.default_rng(6)
    outputs, lses = _partials(rng, 4, empty=[(r, 7) for r in range(4)])
    got = _merge_whole(outputs, lses, monkeypatch).numpy()
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(got[7], np.zeros_like(got[7]))


class _HeadGatherGroup:
    """Serves only `all_gather(dim=1)`, from a stack of per-rank head slices."""

    def __init__(self, per_rank, rank):
        self.world_size = len(per_rank)
        self.rank_in_group = rank
        self._per_rank = per_rank

    def all_gather(self, tensor, dim=0):
        assert dim == 1
        assert tensor.shape == self._per_rank[self.rank_in_group].shape
        return torch.cat(list(self._per_rank), dim=1)


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_head_gather_puts_this_ranks_heads_in_its_own_block(rank, monkeypatch):
    """The gather/scatter pair only lines up if block `r` belongs to rank `r`.

    `merge_lse_partials_scatter_heads` hands block `r` back to rank `r`, and
    `W_UV` downstream is that rank's TP head slice, so anything else silently
    applies the wrong up-projection.
    """
    rng = np.random.default_rng(31)
    per_rank = torch.from_numpy(rng.standard_normal((4, 6, 3, 8)).astype(np.float32))
    monkeypatch.setattr(
        cp_mla, "get_dcp_group", lambda: _HeadGatherGroup(per_rank, rank)
    )

    got = cp_mla.all_gather_heads(per_rank[rank])
    assert got.shape == (6, 12, 8)
    np.testing.assert_array_equal(
        got[:, rank * 3 : (rank + 1) * 3].numpy(), per_rank[rank].numpy()
    )

    nope_dcp, pe_dcp = cp_mla.all_gather_q_nope_pe_heads(
        per_rank[rank][..., :5], per_rank[rank][..., 5:], 5
    )
    np.testing.assert_array_equal(nope_dcp.numpy(), got[..., :5].numpy())
    np.testing.assert_array_equal(pe_dcp.numpy(), got[..., 5:].numpy())


def test_head_gather_is_a_noop_without_a_group(monkeypatch):
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: None)
    q = torch.ones(2, 3, 4)
    assert cp_mla.all_gather_heads(q) is q
    q_pe = torch.ones(2, 3, 2)
    nope_out, pe_out = cp_mla.all_gather_q_nope_pe_heads(q, q_pe, 4)
    assert nope_out is q
    assert pe_out is q_pe


def test_scatter_merge_is_a_noop_without_a_group(monkeypatch):
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: None)
    out = torch.ones(2, 3, 4)
    assert cp_mla.merge_lse_partials_scatter_heads(out, torch.zeros(2, 3)) is out


def test_merge_reproduces_an_unsplit_softmax(monkeypatch):
    rng = np.random.default_rng(99)
    dcp_size, tokens, local_heads, vdim, keys = 4, 6, 3, 8, 40
    heads = dcp_size * local_heads
    q = rng.standard_normal((tokens, heads, vdim))
    k = rng.standard_normal((keys, vdim))
    v = rng.standard_normal((keys, vdim))
    scores = np.einsum("tnd,kd->tnk", q, k)

    whole = np.exp(scores - scores.max(-1, keepdims=True))
    whole /= whole.sum(-1, keepdims=True)
    expected = np.einsum("tnk,kd->tnd", whole, v)

    outs = np.zeros((dcp_size, tokens, heads, vdim))
    lses = np.zeros((dcp_size, tokens, heads))
    for r in range(dcp_size):
        s = scores[..., r::dcp_size]
        m = s.max(-1)
        e = np.exp(s - m[..., None])
        lses[r] = m + np.log(e.sum(-1))
        outs[r] = np.einsum("tnk,kd->tnd", e / e.sum(-1, keepdims=True), v[r::dcp_size])

    got = _merge_whole(
        torch.from_numpy(outs).float(), torch.from_numpy(lses).float(), monkeypatch
    ).numpy()
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


# ===================================================================== #
# The all-to-all merge (`TPU_DCP_LSE_MERGE_A2A`).
# ===================================================================== #


class _ExchangeHub:
    """A lockstep all-to-all between threads, one thread per DCP rank."""

    def __init__(self, world, wrong_destination=False):
        self.world = world
        self.slots = [None] * world
        self.barrier = threading.Barrier(world)
        # Fault injection: rank `r` is handed the block meant for rank `r+1`.
        self.wrong_destination = wrong_destination


class _A2AGroup:
    def __init__(self, hub, rank):
        self.world_size = hub.world
        self.rank_in_group = rank
        self.device_group = None
        self._hub = hub

    def all_to_all(self, x):
        hub = self._hub
        hub.slots[self.rank_in_group] = x
        hub.barrier.wait()
        dest = (self.rank_in_group + int(hub.wrong_destination)) % hub.world
        recv = torch.stack([hub.slots[src][dest] for src in range(hub.world)])
        hub.barrier.wait()
        return recv


def _a2a_merge_whole(
    outputs, lses, monkeypatch, wrong_destination=False, send_dtype=None, sent=None
):
    """Every rank's all-to-all merge, run in lockstep, reassembled over heads."""

    def exchange(x, group):
        if sent is not None:
            sent.append(x.dtype)
        return group.all_to_all(x)

    monkeypatch.setattr(cp_mla, "all_to_all", exchange)
    world = outputs.shape[0]
    hub = _ExchangeHub(world, wrong_destination)

    def run(rank):
        return cp_mla.merge_lse_partials_all_to_all(
            outputs[rank], lses[rank], _A2AGroup(hub, rank), send_dtype=send_dtype
        )

    with concurrent.futures.ThreadPoolExecutor(world) as pool:
        blocks = list(pool.map(run, range(world)))
    return torch.cat(blocks, dim=1)


def _hard_partials(rng, dcp_size, tokens=12, local_heads=4, vdim=64):
    """bf16 partials (the kernel's output dtype) with f32 lse that exercise
    every merge rule: large lse (a merge without the max shift overflows exp),
    tokens one rank owns alone, a token no rank owns, a rank owning nothing."""
    heads = dcp_size * local_heads
    outputs = torch.from_numpy(
        rng.standard_normal((dcp_size, tokens, heads, vdim)).astype(np.float32)
    ).to(torch.bfloat16)
    lses = torch.from_numpy(
        (rng.standard_normal((dcp_size, tokens, heads)) * 4).astype(np.float32)
    )
    lses[:, 0] += 200.0  # exp(200) overflows f32: only the shift saves it
    lses[:, 1] -= 200.0  # exp(-200) underflows f32 to 0: only the shift saves it
    lses[1:, 2] = float("-inf")  # rank 0 owns token 2 alone
    lses[:, 3] = float("-inf")  # nobody owns token 3 (a padding row)
    lses[dcp_size - 1] = float("-inf")  # the last rank owns nothing at all
    lses[0, 4, :local_heads] = float("-inf")  # a mixed row, per head
    return outputs, lses


def _bf16_close(got, reference):
    """Within bf16 rounding of the f64 answer: one bf16 ulp (2^-8 relative,
    since the bf16 mantissa has 8 bits with the implicit one) plus a floor."""
    got = got.to(torch.float32).numpy().astype(np.float64)
    return bool(
        np.isfinite(got).all()
        and (np.abs(got - reference) <= 2.0**-8 * np.abs(reference) + 1e-6).all()
    )


@pytest.mark.parametrize("dcp_size", [2, 4, 8, 16])
def test_all_to_all_merge_matches_the_f64_reference(dcp_size, monkeypatch):
    outputs, lses = _hard_partials(np.random.default_rng(20261002), dcp_size)
    got = _a2a_merge_whole(outputs, lses, monkeypatch)
    assert got.dtype == torch.bfloat16
    assert got.shape == outputs.shape[1:]
    reference = _reference_merge(outputs.float(), lses)
    assert _bf16_close(got, reference)
    # The `-inf` rules, stated exactly: a lone owner comes back verbatim and a
    # token nobody owns is zero, not NaN.
    torch.testing.assert_close(got[2], outputs[0, 2], rtol=0, atol=0)
    assert (got[3] == 0).all()


def test_all_to_all_merge_agrees_with_the_reduce_scatter_merge(monkeypatch):
    """Compare both paths to the reference."""
    outputs, lses = _hard_partials(np.random.default_rng(7), 8)
    reference = _reference_merge(outputs.float(), lses)
    a2a_result = _a2a_merge_whole(outputs, lses, monkeypatch)
    ag_rs_result = _merge_whole(outputs.float(), lses, monkeypatch).to(torch.bfloat16)
    assert _bf16_close(a2a_result, reference)
    assert _bf16_close(ag_rs_result, reference)


def test_positive_control_wrong_head_slice_is_caught(monkeypatch):
    """The reference check must fail when a rank merges another rank's heads."""
    outputs, lses = _hard_partials(np.random.default_rng(13), 4)
    got = _a2a_merge_whole(outputs, lses, monkeypatch, wrong_destination=True)
    assert not _bf16_close(got, _reference_merge(outputs.float(), lses))


def test_positive_control_dropped_lse_shift_is_caught(monkeypatch):
    """The reference check must fail when the merge skips the max shift."""

    def unshifted(o_recv, l_recv):
        weights = torch.where(
            torch.isfinite(l_recv), torch.exp(l_recv), torch.zeros_like(l_recv)
        )
        denom = weights.sum(dim=0)
        weights = weights / torch.where(denom > 0, denom, torch.ones_like(denom))
        return (o_recv.to(torch.float32) * weights.unsqueeze(-1)).sum(dim=0)

    outputs, lses = _hard_partials(np.random.default_rng(17), 4)
    monkeypatch.setattr(cp_mla, "_merge_received", unshifted)
    got = _a2a_merge_whole(outputs, lses, monkeypatch)
    assert not _bf16_close(got, _reference_merge(outputs.float(), lses))


@pytest.mark.parametrize(
    "enabled,tokens,is_backbone,rs_bf16,wire_dtype,expect_a2a,want_send_dtype",
    [
        (False, 8, True, True, torch.bfloat16, False, None),
        (True, 8, True, True, None, True, None),
        (True, 8, True, True, torch.bfloat16, True, torch.bfloat16),
        (True, 8, True, False, torch.bfloat16, True, None),
        (True, 256, True, True, torch.bfloat16, True, torch.bfloat16),
        (True, 257, True, True, torch.bfloat16, False, None),
        # The MTP drafter, traced once for every bucket, keeps the
        # reduce-scatter at every size.
        (True, 8, False, True, torch.bfloat16, False, None),
        (True, 257, False, True, torch.bfloat16, False, None),
        (False, 257, False, True, torch.bfloat16, False, None),
    ],
)
def test_merge_picks_the_all_to_all(
    enabled,
    tokens,
    is_backbone,
    rs_bf16,
    wire_dtype,
    expect_a2a,
    want_send_dtype,
    monkeypatch,
):
    calls = []
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A", enabled, raising=False)
    monkeypatch.setattr(
        cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS", 256, raising=False
    )
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_RS_OUT_PRECISION", rs_bf16, raising=False)
    monkeypatch.setattr(
        cp_mla,
        "merge_lse_partials_all_to_all",
        lambda o, lse, g, send_dtype=None: calls.append((o.shape[0], send_dtype))
        or o[:, :2],
    )
    outputs, lses = _partials(np.random.default_rng(3), 2, tokens=tokens, vdim=4)
    group = _FakeGroup(outputs, lses, 0)
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: group)
    cp_mla.merge_lse_partials_scatter_heads(
        outputs[0], lses[0], is_backbone=is_backbone, wire_dtype=wire_dtype
    )
    assert calls == ([(tokens, want_send_dtype)] if expect_a2a else [])


@pytest.mark.parametrize("dcp_size", [2, 8])
def test_a_projected_all_to_all_merge_in_bf16_matches_the_reference(
    dcp_size, monkeypatch
):
    rng = np.random.default_rng(20261015)
    outputs, lses = _hard_partials(rng, dcp_size, vdim=32)
    w_uv = torch.from_numpy(
        (rng.standard_normal((outputs.shape[2], 32, 16)) / 32**0.5).astype(np.float32)
    )
    projected = torch.stack(
        [cp_mla.project_uv_heads(outputs[r], w_uv, None) for r in range(dcp_size)]
    )
    reference = _reference_merge(projected.double(), lses)
    sent = []
    got = _a2a_merge_whole(
        projected, lses, monkeypatch, send_dtype=torch.bfloat16, sent=sent
    )
    assert got.dtype == torch.float32 and set(sent) == {torch.bfloat16, torch.float32}
    err = np.abs(got.double().numpy() - reference)
    assert (err <= 2.0**-8 * projected.double().abs().amax(dim=0).numpy() + 1e-6).all()
    assert (got[3] == 0).all()


# ===================================================================== #
# DCP spanning TP x PCP (the PCP manager).
# ===================================================================== #


class _LockstepHub:
    """Collectives between threads, one thread per DCP rank: every rank posts
    its tensor and reads its peers'."""

    def __init__(self, world):
        self.slots = [None] * world
        self.barrier = threading.Barrier(world)

    def exchange(self, rank, x):
        self.slots[rank] = x
        self.barrier.wait()
        got = list(self.slots)
        self.barrier.wait()
        return got


class _SubGroup:
    """`members` (DCP ranks, in group order) of a `_LockstepHub`."""

    def __init__(self, hub, members, rank):
        self.world_size = len(members)
        self.rank_in_group = members.index(rank)
        self._hub, self._members, self._rank = hub, members, rank

    def _peers(self, x):
        got = self._hub.exchange(self._rank, x)
        return [got[m] for m in self._members]

    def all_gather(self, tensor, dim=0):
        return torch.cat(self._peers(tensor), dim=dim)

    def reduce_scatter(self, tensor, dim=-1):
        total = sum(self._peers(tensor))
        width = total.shape[dim] // self.world_size
        return total.narrow(dim, self.rank_in_group * width, width)

    def all_reduce(self, tensor):
        return sum(self._peers(tensor))


@pytest.mark.parametrize("a2a", [False, True])
@pytest.mark.parametrize("pcp_size,tp_size", [(2, 2), (2, 4), (4, 1)])
def test_merge_spanning_pcp_matches_the_reference(pcp_size, tp_size, a2a, monkeypatch):
    """DCP rank (p, t) holds TP lane t's heads of PCP position p: the merge
    weights over every DCP rank and returns lane t's head block. The
    all-to-all merge assumes distinct heads per DCP rank, so it is skipped."""
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A", a2a, raising=False)
    monkeypatch.setattr(
        cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS", 256, raising=False
    )
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_RS_OUT_PRECISION", False, raising=False)
    world, local_heads = pcp_size * tp_size, 3
    rng = np.random.default_rng(pcp_size * 10 + tp_size)
    outputs = torch.from_numpy(
        rng.standard_normal((world, 8, tp_size * local_heads, 16)).astype(np.float32)
    )
    lses = torch.from_numpy(
        (rng.standard_normal((world, 8, tp_size * local_heads)) * 4).astype(np.float32)
    )
    lses[1, 5] = float("-inf")
    hub = _LockstepHub(world)
    groups = threading.local()
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: groups.dcp)
    monkeypatch.setattr(cp_mla, "get_tp_group_or_none", lambda: groups.tp)
    monkeypatch.setattr(cp_mla, "get_pcp_group", lambda: groups.pcp)

    def run(rank):
        p, t = divmod(rank, tp_size)
        groups.dcp = _SubGroup(hub, list(range(world)), rank)
        groups.tp = _SubGroup(hub, [p * tp_size + i for i in range(tp_size)], rank)
        groups.pcp = _SubGroup(hub, [i * tp_size + t for i in range(pcp_size)], rank)
        return cp_mla.merge_lse_partials_scatter_heads(
            outputs[rank], lses[rank], spans_pcp=True
        )

    with concurrent.futures.ThreadPoolExecutor(world) as pool:
        got = list(pool.map(run, range(world)))
    reference = _reference_merge(outputs, lses)
    for rank, block in enumerate(got):
        t = rank % tp_size
        np.testing.assert_allclose(
            block.numpy(),
            reference[:, t * local_heads : (t + 1) * local_heads],
            rtol=1e-5,
            atol=1e-5,
            err_msg=f"DCP rank {rank}",
        )


@pytest.mark.parametrize("lane", [0, 1])
def test_head_gather_spanning_pcp_uses_the_tp_group(lane, monkeypatch):
    """Only TP lanes hold distinct heads, so the gather is over TP, never
    over the DCP group."""
    rng = np.random.default_rng(41)
    per_lane = torch.from_numpy(rng.standard_normal((2, 6, 3, 8)).astype(np.float32))
    monkeypatch.setattr(
        cp_mla, "get_tp_group_or_none", lambda: _HeadGatherGroup(per_lane, lane)
    )
    monkeypatch.setattr(
        cp_mla, "get_dcp_group", lambda: pytest.fail("used the DCP group")
    )

    got = cp_mla.all_gather_heads(per_lane[lane], spans_pcp=True)
    np.testing.assert_array_equal(got.numpy(), torch.cat(list(per_lane), 1).numpy())
    nope, pe = cp_mla.all_gather_q_nope_pe_heads(
        per_lane[lane][..., :5], per_lane[lane][..., 5:], 5, spans_pcp=True
    )
    np.testing.assert_array_equal(nope.numpy(), got[..., :5].numpy())
    np.testing.assert_array_equal(pe.numpy(), got[..., 5:].numpy())


# ===================================================================== #
# Position ownership tests.
# ===================================================================== #

_OWNERSHIP = [(d, c) for d in (2, 4, 8, 16) for c in (1, 4, 64)]


@pytest.mark.parametrize("dcp_size,interleave_c", _OWNERSHIP)
def test_ownership_is_a_partition_of_the_positions(dcp_size, interleave_c):
    """Every position has exactly one owner, and every rank is an owner."""
    n = 5 * dcp_size * interleave_c + 3
    owners = np.asarray(
        cp_owner_rank(jnp.arange(n, dtype=jnp.int32), dcp_size, interleave_c)
    )
    assert owners.min() >= 0 and owners.max() < dcp_size
    assert set(owners.tolist()) == set(range(dcp_size))


@pytest.mark.parametrize("dcp_size,interleave_c", _OWNERSHIP)
def test_owner_counts_are_balanced_over_a_whole_cycle(dcp_size, interleave_c):
    """Over a whole interleave cycle the shards are exactly equal.

    Which is why mean per-rank occupancy of a `k`-wide top-k is `k / dcp_size`
    as an identity, not an estimate -- the spread around it comes only from
    where the winners cluster inside the cycle.
    """
    cycle = dcp_size * interleave_c
    owners = np.asarray(
        cp_owner_rank(jnp.arange(3 * cycle, dtype=jnp.int32), dcp_size, interleave_c)
    )
    counts = np.bincount(owners, minlength=dcp_size)
    assert (counts == 3 * interleave_c).all()


@pytest.mark.parametrize("dcp_size,interleave_c", _OWNERSHIP)
def test_local_indices_stay_inside_the_shard(dcp_size, interleave_c):
    """A rank is only ever handed an index into its own cache shard."""
    n = 5 * dcp_size * interleave_c
    gs = jnp.arange(n, dtype=jnp.int32)
    locals_ = np.asarray(cp_global_to_local(gs, dcp_size, interleave_c))
    assert locals_.min() >= 0
    assert locals_.max() < n // dcp_size


# =====================================================================
# `return_lse` on the sparse MLA kernel and the cross-shard merge it exists
# to enable.
# =====================================================================

LKV_DIM = 512
ROPE_DIM = 64
NUM_HEADS = 16
PAGE_SIZE = 32
PAGES_PER_SEQ = 4
TOTAL_PAGES = 16

KV_PACKING = sparse_mla_kernel.get_dtype_packing(jnp.float8_e4m3fn)
NOPE_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.NOPE,
    KVCacheLayout.TENSORCORE,
    TOTAL_PAGES,
    PAGE_SIZE,
    LKV_DIM,
    KV_PACKING,
)
ROPE_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.ROPE,
    KVCacheLayout.TENSORCORE,
    TOTAL_PAGES,
    PAGE_SIZE,
    ROPE_DIM,
    KV_PACKING,
)

DCP_TOKENS = 64  # multiple of TOKEN_PAD, fits PAGES_PER_SEQ * PAGE_SIZE
DCP_TOPK = 64
# The DCP shard rule from streamindex_topk.cp_local_to_global: compressed
# position `p` is owned by rank `(p // interleave_c) % dcp_size`. Anything
# below `kv_cache_utils.WORD_BYTES` would split a rope tile across ranks.
DCP_INTERLEAVE_C = 4


def _empty_pair():
    """Zeroed (nope, rope) caches in dsa_gather's native tiled layouts."""
    return (
        jnp.zeros(NOPE_SPEC.shape, NOPE_SPEC.jax_dtype),
        jnp.zeros(ROPE_SPEC.shape, ROPE_SPEC.jax_dtype),
    )


def _quantize_fp8(x: np.ndarray, k_scale: float) -> jax.Array:
    return jnp.asarray(x / k_scale).astype(jnp.float8_e4m3fn)


def _dequantize(x: jax.Array, k_scale: float) -> np.ndarray:
    return np.asarray(x.astype(jnp.float32)) * k_scale


def _causal_topk(positions: list[int], topk: int) -> np.ndarray:
    """topk_indices row per token: [0..pos] then -1 padding."""
    rows = np.full((len(positions), topk), -1, np.int32)
    for i, pos in enumerate(positions):
        assert pos + 1 <= topk
        rows[i, : pos + 1] = np.arange(pos + 1)
    return rows


def _shard_topk_by_owner(topk_rows: np.ndarray, dcp_size: int, interleave_c: int):
    """Partition each token's top-k list by the position's owning DCP rank"""
    num_tokens, topk = topk_rows.shape
    shards = np.full((dcp_size, num_tokens, topk), -1, np.int32)
    counts = np.zeros((dcp_size, num_tokens), np.int32)
    for t in range(num_tokens):
        row = topk_rows[t][topk_rows[t] >= 0]
        for r in range(dcp_size):
            sel = row[(row // interleave_c) % dcp_size == r]
            counts[r, t] = sel.size
            shards[r, t, : sel.size] = sel
            if sel.size == 0:
                shards[r, t, 0] = 0  # dummy; masked by `counts` at merge time
    return shards, counts


def _merge_partials(
    outs: np.ndarray, lses: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    """`o = sum_r softmax_r(lse) * o_r` over the DCP axis, in f32"""
    lses = np.where(counts[:, :, None] > 0, lses, -np.inf)
    shift = lses.max(0, keepdims=True)
    # A token no shard owns would give 0/0; it cannot occur for a real top-k
    # list but the guard keeps the failure a zero rather than a NaN.
    all_empty = ~np.isfinite(shift)
    shift = np.where(all_empty, 0.0, shift)
    weights = np.exp(lses - shift[0])  # [D, T, N]
    denom = weights.sum(0)
    weights = np.where(
        denom[None] > 0, weights / np.where(denom == 0, 1, denom)[None], 0.0
    )
    return (weights[..., None] * outs).sum(0)


@pytest.mark.tpu_test
class SparseMlaLseTest(parameterized.TestCase):
    """`return_lse` and the KV-sharded merge it exists to enable. Tolerances
    are set by the kernel's bf16 output, not the merge, which is exact in f32."""

    def setUp(self):
        super().setUp()
        self.rng = np.random.default_rng(20260906)
        self.k_scale = 1.5
        self.sm_scale = 1.0 / math.sqrt(LKV_DIM + ROPE_DIM)
        if jax.devices()[0].platform != "tpu":
            self.skipTest("sparse MLA kernel requires a TPU (SparseCore).")

    def _prefilled(self):
        """One prefilled sequence: populated caches plus kernel-ready inputs."""
        kv_c = self.rng.standard_normal((DCP_TOKENS, LKV_DIM)).astype(np.float32)
        k_pe = self.rng.standard_normal((DCP_TOKENS, ROPE_DIM)).astype(np.float32)
        kv_c_fp8 = _quantize_fp8(kv_c, self.k_scale)
        k_pe_fp8 = _quantize_fp8(k_pe, self.k_scale)
        ql_nope = jnp.asarray(
            self.rng.standard_normal((DCP_TOKENS, NUM_HEADS, LKV_DIM)).astype(
                np.float32
            ),
            dtype=jnp.bfloat16,
        )
        q_pe = jnp.asarray(
            self.rng.standard_normal((DCP_TOKENS, NUM_HEADS, ROPE_DIM)).astype(
                np.float32
            ),
            dtype=jnp.bfloat16,
        )
        topk_rows = _causal_topk(list(range(DCP_TOKENS)), DCP_TOPK)
        block_tables = jnp.asarray(
            self.rng.permutation(TOTAL_PAGES)[:PAGES_PER_SEQ], dtype=jnp.int32
        )
        mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("x",))

        # Run the layer once purely to insert this step's rows into the caches;
        # every assertion below then drives the kernel directly, because
        # `return_lse` is a kernel-level flag.
        nope_cache, rope_cache, _ = attention_interface.sparse_mla_attention(
            ql_nope,
            q_pe,
            kv_c_fp8,
            k_pe_fp8,
            *_empty_pair(),
            jnp.asarray(topk_rows, jnp.int32),
            jnp.asarray([DCP_TOKENS], jnp.int32),
            block_tables,
            jnp.asarray([0, DCP_TOKENS], jnp.int32),
            jnp.asarray([0, 1, 1], jnp.int32),
            mesh,
            NOPE_SPEC,
            ROPE_SPEC,
            sm_scale=self.sm_scale,
            k_scale=self.k_scale,
        )

        return dict(
            q=jnp.concatenate([ql_nope, q_pe], axis=-1),
            nope_cache=nope_cache,
            rope_cache=rope_cache,
            topk_rows=topk_rows,
            block_tables=block_tables,
            cu_q_lens=jnp.asarray([0, DCP_TOKENS], jnp.int32),
            distribution=jnp.asarray([0, 1, 1], jnp.int32),
            kv_c_deq=_dequantize(kv_c_fp8, self.k_scale),
            k_pe_deq=_dequantize(k_pe_fp8, self.k_scale),
        )

    def _attend(self, inp, topk_rows, return_lse):
        return sparse_mla_kernel.sparse_ragged_paged_attention(
            inp["q"],
            inp["nope_cache"],
            inp["rope_cache"],
            jnp.asarray(topk_rows, jnp.int32),
            inp["block_tables"],
            inp["cu_q_lens"],
            inp["distribution"],
            sm_scale=self.sm_scale,
            k_scale=self.k_scale,
            return_lse=return_lse,
        )

    def test_return_lse_does_not_perturb_the_output(self):
        """The flag is additive: the attention result must be bit-identical."""
        inp = self._prefilled()
        base = self._attend(inp, inp["topk_rows"], False)
        out, lse = self._attend(inp, inp["topk_rows"], True)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(base))
        self.assertEqual(lse.dtype, jnp.float32)
        self.assertEqual(lse.shape, (DCP_TOKENS, NUM_HEADS))

    def test_lse_matches_a_reference_logsumexp(self):
        inp = self._prefilled()
        _, lse = self._attend(inp, inp["topk_rows"], True)

        keys = np.concatenate([inp["kv_c_deq"], inp["k_pe_deq"]], -1)
        q = np.asarray(inp["q"].astype(jnp.float32))
        expected = np.zeros((DCP_TOKENS, NUM_HEADS), np.float32)
        for t in range(DCP_TOKENS):
            sel = inp["topk_rows"][t][inp["topk_rows"][t] >= 0]
            scores = q[t] @ keys[sel].T * self.sm_scale  # [N, n]
            m = scores.max(-1)
            expected[t] = m + np.log(np.exp(scores - m[:, None]).sum(-1))

        np.testing.assert_allclose(np.asarray(lse), expected, rtol=2e-2, atol=2e-2)

    @parameterized.named_parameters(
        dict(testcase_name="d2", dcp_size=2),
        dict(testcase_name="d4", dcp_size=4),
        dict(testcase_name="d8", dcp_size=8),
    )
    def test_merging_position_sharded_partials_reproduces_the_whole(self, dcp_size):
        """The core DCP claim, at the kernel boundary.

        Splitting a token's top-k across ranks by KV *position* and merging the
        per-rank `(output, lse)` pairs must reproduce the unsplit result. With
        `_causal_topk` the early tokens own fewer entries than there are ranks,
        so the empty-shard path is exercised too.
        """
        inp = self._prefilled()
        whole = np.asarray(
            self._attend(inp, inp["topk_rows"], False).astype(jnp.float32)
        )

        shards, counts = _shard_topk_by_owner(
            inp["topk_rows"], dcp_size, DCP_INTERLEAVE_C
        )
        self.assertTrue(
            (counts.sum(0) == (inp["topk_rows"] >= 0).sum(-1)).all(),
            "the shard split must partition the top-k list exactly",
        )

        outs, lses = [], []
        for r in range(dcp_size):
            out_r, lse_r = self._attend(inp, shards[r], True)
            outs.append(np.asarray(out_r.astype(jnp.float32)))
            lses.append(np.asarray(lse_r))

        merged = _merge_partials(np.stack(outs), np.stack(lses), counts)
        np.testing.assert_allclose(merged, whole, rtol=2e-2, atol=2e-2)

    def test_an_empty_shard_contributes_nothing(self):
        """A rank owning none of a token's top-k must not shift the merge.

        Its `lse` is meaningless (the kernel was handed a dummy entry), so the
        merge has to drop it on `counts`, not on the value of `lse`.
        """
        inp = self._prefilled()
        whole = np.asarray(
            self._attend(inp, inp["topk_rows"], False).astype(jnp.float32)
        )
        out, lse = self._attend(inp, inp["topk_rows"], True)

        # Two shards: one holds the entire list, the other holds nothing.
        empty_rows = np.full_like(inp["topk_rows"], -1)
        empty_rows[:, 0] = 0
        out_e, lse_e = self._attend(inp, empty_rows, True)
        counts = np.stack(
            [(inp["topk_rows"] >= 0).sum(-1), np.zeros(DCP_TOKENS, np.int32)]
        )

        merged = _merge_partials(
            np.stack(
                [
                    np.asarray(out.astype(jnp.float32)),
                    np.asarray(out_e.astype(jnp.float32)),
                ]
            ),
            np.stack([np.asarray(lse), np.asarray(lse_e)]),
            counts,
        )
        np.testing.assert_allclose(merged, whole, rtol=2e-2, atol=2e-2)
