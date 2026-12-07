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
    # The reduce-scatter merge; the all-to-all one (on by default) is below.
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A", False, raising=False)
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


@pytest.mark.parametrize("dcp_size", [2, 4, 8, 16])
def test_projecting_before_the_merge_matches_projecting_after(dcp_size, monkeypatch):
    """W_UV is linear per head and the merge weights are per (token, head), so
    merging the projected partials is the projected merge."""
    rng = np.random.default_rng(20261009)
    outputs, lses = _partials(rng, dcp_size, empty=((0, 1), (dcp_size - 1, 5)))
    heads, vdim = outputs.shape[2], outputs.shape[3]
    w_uv = torch.from_numpy(rng.standard_normal((heads, vdim, 8)).astype(np.float32))
    projected = torch.stack(
        [cp_mla.project_uv_heads(outputs[r], w_uv, None) for r in range(dcp_size)]
    )
    assert projected.dtype == torch.float32

    got = _merge_whole(projected, lses, monkeypatch).numpy()
    want = np.einsum(
        "thv,hvd->thd",
        _reference_merge(outputs, lses),
        w_uv.numpy().astype(np.float64),
    )
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "rs_bf16, is_backbone, want",
    [
        (True, True, torch.bfloat16),
        (True, False, torch.float32),
        (False, True, torch.float32),
    ],
)
def test_a_projected_partial_crosses_in_the_wire_dtype(
    rs_bf16, is_backbone, want, monkeypatch
):
    """A W_UV-projected partial is f32, but the backbone's bf16 reduce-scatter
    must stay bf16: the caller names the wire dtype. The drafter stays f32."""
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_RS_OUT_PRECISION", rs_bf16)
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A", False)
    outputs, lses = _partials(np.random.default_rng(12), 4)
    group = _FakeGroup(outputs, lses, 0)
    seen = []
    inner = group.reduce_scatter

    def spy(tensor, dim=-1):
        seen.append(tensor.dtype)
        return inner(tensor, dim)

    group.reduce_scatter = spy
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: group)
    got = cp_mla.merge_lse_partials_scatter_heads(
        outputs[0], lses[0], is_backbone=is_backbone, wire_dtype=torch.bfloat16
    )
    assert seen == [want]
    assert got.dtype == torch.float32


def test_a_narrow_projection_is_the_f32_projection_rounded_once():
    """bf16 out is one rounding of the exact projection, not a bf16 dot of
    rounded operands; the scaled path still projects in f32 first."""
    rng = np.random.default_rng(23)
    partial = torch.from_numpy(rng.standard_normal((5, 4, 64)).astype(np.float32))
    partial = partial.to(torch.bfloat16)
    w_uv = torch.from_numpy(
        (rng.standard_normal((4, 64, 16)) / 8).astype(np.float32)
    ).to(torch.bfloat16)
    exact = cp_mla.project_uv_heads(partial, w_uv, None)
    narrow = cp_mla.project_uv_heads(partial, w_uv, None, out_dtype=torch.bfloat16)
    assert exact.dtype == torch.float32 and narrow.dtype == torch.bfloat16
    exact64 = exact.double().numpy()
    err = np.abs(narrow.double().numpy() - exact64)
    assert (err <= 2.0**-8 * np.abs(exact64) + 1e-6).all()

    scale = torch.from_numpy(rng.uniform(0.5, 2.0, (4, 1, 16)).astype(np.float32))
    scaled = cp_mla.project_uv_heads(partial, w_uv, scale, out_dtype=torch.bfloat16)
    assert scaled.dtype == torch.bfloat16
    torch.testing.assert_close(
        scaled, cp_mla.project_uv_heads(partial, w_uv, scale).to(torch.bfloat16)
    )


def test_projection_applies_the_per_head_output_scale():
    rng = np.random.default_rng(11)
    partial = torch.from_numpy(rng.standard_normal((3, 4, 16)).astype(np.float32))
    w_uv = torch.from_numpy(rng.standard_normal((4, 16, 8)).astype(np.float32))
    scale = torch.from_numpy(rng.uniform(0.5, 2.0, (4, 1, 8)).astype(np.float32))
    np.testing.assert_allclose(
        cp_mla.project_uv_heads(partial, w_uv, scale).numpy(),
        cp_mla.project_uv_heads(partial, w_uv * scale, None).numpy(),
        rtol=1e-5,
        atol=1e-5,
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


@pytest.mark.parametrize("chunk", [3, 8])
@pytest.mark.parametrize("dcp_size", [2, 8])
def test_unscattered_terms_sum_to_the_merge(dcp_size, chunk, monkeypatch):
    """TPU_DCP_MLA_OPROJ_ALL_REDUCE: o_proj's all-reduce sums these terms."""
    rng = np.random.default_rng(20261017)
    outputs, lses = _partials(rng, dcp_size, empty=[(0, 1)])
    outputs[0, 1] = float("nan")  # a zero-weight partial must not leak
    total = torch.zeros(())
    for rank in range(dcp_size):
        group = _FakeGroup(outputs, lses, rank)
        monkeypatch.setattr(cp_mla, "get_dcp_group", lambda g=group: g)
        pieces = cp_mla.weight_lse_partials(
            outputs[rank], lses[rank], torch.float8_e4m3fn, chunk
        )
        assert [q.shape[0] for q, _ in pieces] == [
            len(c) for c in torch.arange(outputs.shape[1]).split(chunk)
        ]
        terms = torch.cat([q.float() * scale for q, scale in pieces])
        total = total + terms.view(outputs.shape[1:])
    want = _reference_merge(outputs.nan_to_num(0.0), lses)
    # Each term rounds to FP8 against its token's max, and e4m3 keeps 3
    # mantissa bits: half an ulp is 1/16 of a value.
    peak = outputs.nan_to_num(0.0).abs().amax(dim=(0, 2, 3)).numpy()
    bound = np.broadcast_to(dcp_size * peak[:, None, None] / 16, want.shape)
    np.testing.assert_array_less(np.abs(total.numpy() - want), bound)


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


@pytest.mark.parametrize(
    "dcp_size,tokens,local_heads,vdim",
    [(2, 12, 4, 64), (8, 16, 4, 512), (16, 16, 4, 512), (8, 64, 8, 512), (4, 5, 3, 64)],
)
def test_packed_all_to_all_merge_is_bitwise_the_two_exchange_merge(
    dcp_size, tokens, local_heads, vdim, monkeypatch
):
    """`TPU_DCP_LSE_MERGE_A2A_PACK`: one exchange carrying the lse bits after
    the partial's rows returns the two-exchange merge bit for bit, including
    the shapes whose lse words do not fill a whole row."""
    outputs, lses = _hard_partials(
        np.random.default_rng(29), dcp_size, tokens, local_heads, vdim
    )
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A_PACK", False, raising=False)
    two = _a2a_merge_whole(outputs, lses, monkeypatch)
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A_PACK", True, raising=False)
    calls = []
    real = cp_mla._all_to_all_packed
    monkeypatch.setattr(
        cp_mla,
        "_all_to_all_packed",
        lambda o, lse, g, *rest: calls.append(1) or real(o, lse, g, *rest),
    )
    one = _a2a_merge_whole(outputs, lses, monkeypatch)
    assert len(calls) == dcp_size  # every rank took the packed exchange
    assert torch.equal(one.view(torch.int16), two.view(torch.int16))
    assert _bf16_close(one, _reference_merge(outputs.float(), lses))


def test_positive_control_packed_lse_rows_from_the_wrong_rank_are_caught(
    monkeypatch,
):
    """The packed merge's check must fail when the lse rows (only) come from
    the neighbouring source rank."""
    outputs, lses = _hard_partials(np.random.default_rng(31), 4, 16, 4, 512)
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A_PACK", True, raising=False)
    rows = 16 * 4

    def exchange(x, group):
        r = group.all_to_all(x)
        return torch.cat([r[:, :rows], torch.roll(r[:, rows:], 1, 0)], 1)

    world = 4
    hub = _ExchangeHub(world)
    monkeypatch.setattr(cp_mla, "all_to_all", exchange)

    def run(rank):
        return cp_mla.merge_lse_partials_all_to_all(
            outputs[rank], lses[rank], _A2AGroup(hub, rank)
        )

    with concurrent.futures.ThreadPoolExecutor(world) as pool:
        got = torch.cat(list(pool.map(run, range(world))), dim=1)
    assert not _bf16_close(got, _reference_merge(outputs.float(), lses))


def _ragged_stand_in(hub, calls=None, short_by=0):
    """`cp_mla._ragged_all_to_all` over the lockstep hub: rank `d` receives
    the first `rows` rows of every source's block `d`, zeros after."""

    def exchange(x, rows, group):
        n = int(rows.reshape(-1)[0]) - short_by
        if calls is not None and group.rank_in_group == 0:
            calls.append(int(rows.reshape(-1)[0]))
        recv = group.all_to_all(x)
        out = torch.zeros_like(recv)
        out[:, :n] = recv[:, :n]
        return out

    return exchange


def _merge_real_rows(outputs, lses, monkeypatch, real, calls=None, short_by=0):
    """Every rank's packed a2a merge with TPU_DCP_LSE_MERGE_A2A_REAL_ROWS and a
    step of `real` real tokens (query_start_loc [0, real])."""
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A_PACK", True, raising=False)
    monkeypatch.setattr(
        cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A_REAL_ROWS", True, raising=False
    )
    world = outputs.shape[0]
    hub = _ExchangeHub(world)
    monkeypatch.setattr(
        cp_mla, "_ragged_all_to_all", _ragged_stand_in(hub, calls, short_by)
    )
    monkeypatch.setattr(cp_mla, "all_to_all", lambda x, group: group.all_to_all(x))
    qsl = torch.tensor([0, real], dtype=torch.int32)

    def run(rank):
        return cp_mla.merge_lse_partials_all_to_all(
            outputs[rank], lses[rank], _A2AGroup(hub, rank), query_start_loc=qsl
        )

    with concurrent.futures.ThreadPoolExecutor(world) as pool:
        return torch.cat(list(pool.map(run, range(world))), dim=1)


def _merge_packed(outputs, lses, monkeypatch):
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A_PACK", True, raising=False)
    monkeypatch.setattr(
        cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A_REAL_ROWS", False, raising=False
    )
    return _a2a_merge_whole(outputs, lses, monkeypatch)


@pytest.mark.parametrize(
    "dcp_size,tokens,local_heads,vdim,real",
    [
        (16, 16, 4, 512, 4),  # mirror decode b1: 4 real rows of 16
        (16, 16, 4, 512, 8),  # b2
        (16, 16, 4, 512, 16),  # b4: every row real
        (8, 32, 4, 512, 12),
        (4, 16, 4, 512, 1),
        (2, 12, 4, 64, 0),  # a step with no real token
    ],
)
def test_real_rows_merge_is_bitwise_the_packed_merge_on_real_rows(
    dcp_size, tokens, local_heads, vdim, real, monkeypatch
):
    """`TPU_DCP_LSE_MERGE_A2A_REAL_ROWS`: sending only the real tokens' rows
    returns the packed merge bit for bit on every real row (hard partials:
    `-inf`/overflowing lse, a rank owning nothing, NaN partials of weight 0),
    and zero on the padding rows; the exchange is sized `extra + real * local`."""
    outputs, lses = _hard_partials(
        np.random.default_rng(37), dcp_size, tokens, local_heads, vdim
    )
    outputs = _nan_where_unowned(outputs, lses)
    want = _merge_packed(outputs, lses, monkeypatch)
    calls = []
    got = _merge_real_rows(outputs, lses, monkeypatch, real, calls)
    extra = -(-2 * tokens * local_heads // vdim)
    assert calls == [extra + real * local_heads]
    assert got.shape == want.shape and got.dtype == want.dtype
    assert torch.equal(got[:real].view(torch.int16), want[:real].view(torch.int16))
    assert (got[real:] == 0).all() and torch.isfinite(got.float()).all()


def test_real_rows_merge_without_query_start_loc_keeps_every_row(monkeypatch):
    """No query_start_loc (the drafter, eager callers): the full packed exchange."""
    outputs, lses = _hard_partials(np.random.default_rng(41), 4, 16, 4, 512)
    want = _merge_packed(outputs, lses, monkeypatch)
    monkeypatch.setattr(
        cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A_REAL_ROWS", True, raising=False
    )
    monkeypatch.setattr(
        cp_mla,
        "_ragged_all_to_all",
        lambda *a: (_ for _ in ()).throw(AssertionError("ragged without qsl")),
    )
    got = _a2a_merge_whole(outputs, lses, monkeypatch)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_positive_control_real_rows_short_by_one_is_caught(monkeypatch):
    """The real-rows check must fail when the exchange drops the last real
    row (an off-by-one in the row count)."""
    outputs, lses = _hard_partials(np.random.default_rng(43), 16, 16, 4, 512)
    real = 5  # the dropped row (token 4's last head) is owned by most ranks
    want = _merge_packed(outputs, lses, monkeypatch)
    got = _merge_real_rows(outputs, lses, monkeypatch, real, short_by=1)
    assert not torch.equal(got[:real].view(torch.int16), want[:real].view(torch.int16))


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


def _nan_where_unowned(outputs, lses):
    """The partials a rank returns for rows it owns no position of: the kernel ran
    on a dummy key and its output there may be NaN (mla-dec `edge_short_rank5`)."""
    poisoned = outputs.clone()
    poisoned[~torch.isfinite(lses)] = float("nan")
    return poisoned


@pytest.mark.parametrize("dcp_size", [2, 8])
def test_all_to_all_merge_ignores_nan_zero_weight_partials(dcp_size, monkeypatch):
    """A NaN partial of weight 0 changes nothing: the merge equals, bit for bit,
    the merge of the same partials with finite values there."""
    outputs, lses = _hard_partials(np.random.default_rng(20261010), dcp_size)
    clean = _a2a_merge_whole(outputs, lses, monkeypatch)
    got = _a2a_merge_whole(_nan_where_unowned(outputs, lses), lses, monkeypatch)
    assert torch.isfinite(got.float()).all()
    assert torch.equal(got.view(torch.int16), clean.view(torch.int16))
    assert _bf16_close(got, _reference_merge(outputs.float(), lses))
    assert (got[3] == 0).all()


def test_positive_control_unguarded_merge_is_poisoned_by_nan(monkeypatch):
    """Without the guard the same input comes back NaN (the a2a bug)."""
    outputs, lses = _hard_partials(np.random.default_rng(20261010), 8)
    monkeypatch.setattr(cp_mla, "_zero_nan", lambda o: o)
    got = _a2a_merge_whole(_nan_where_unowned(outputs, lses), lses, monkeypatch)
    assert not torch.isfinite(got.float()).all()
    assert not _bf16_close(got, _reference_merge(outputs.float(), lses))


@pytest.mark.parametrize("seed", [7, 13, 20261002])
def test_nan_guard_is_bit_identical_on_finite_partials(seed, monkeypatch):
    """On finite partials the guard changes no bit of any row some rank owns,
    including the partly `-inf` and underflowing-weight rows. A row nobody owns
    is zero either way; only the sign of that zero may differ (the unguarded sum
    of `o * 0` is -0 where every partial is negative)."""
    outputs, lses = _hard_partials(np.random.default_rng(seed), 8)
    got = _a2a_merge_whole(outputs, lses, monkeypatch)
    monkeypatch.setattr(cp_mla, "_zero_nan", lambda o: o)
    old = _a2a_merge_whole(outputs, lses, monkeypatch)
    owned = torch.isfinite(lses).any(dim=0)  # [T, H]
    assert owned.any() and not owned.all()
    assert torch.equal(got[owned].view(torch.int16), old[owned].view(torch.int16))
    assert (got[~owned] == 0).all() and (old[~owned] == 0).all()


@pytest.mark.parametrize(
    "enabled,tokens,is_backbone,expect_a2a",
    [
        (False, 8, True, False),
        (True, 8, True, True),
        (True, 256, True, True),
        (True, 257, True, False),
        # The MTP drafter, traced once for every bucket, keeps the
        # reduce-scatter at every size.
        (True, 8, False, False),
        (True, 257, False, False),
        (False, 257, False, False),
    ],
)
def test_merge_picks_the_all_to_all(
    enabled, tokens, is_backbone, expect_a2a, monkeypatch
):
    calls = []
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A", enabled, raising=False)
    monkeypatch.setattr(
        cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS", 256, raising=False
    )
    monkeypatch.setattr(
        cp_mla,
        "merge_lse_partials_all_to_all",
        lambda o, lse, g, **kw: calls.append(o.shape[0]) or o[:, :2],
    )
    outputs, lses = _partials(np.random.default_rng(3), 2, tokens=tokens, vdim=4)
    group = _FakeGroup(outputs, lses, 0)
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: group)
    cp_mla.merge_lse_partials_scatter_heads(
        outputs[0], lses[0], is_backbone=is_backbone
    )
    assert calls == ([tokens] if expect_a2a else [])


@pytest.mark.parametrize(
    "rs_bf16, is_backbone, want",
    [
        (True, True, torch.bfloat16),
        (False, True, None),
    ],
)
def test_the_all_to_all_takes_the_wire_dtype(rs_bf16, is_backbone, want, monkeypatch):
    """With the all-to-all on, a W_UV-projected f32 partial crosses in the
    attention dtype exactly when the reduce-scatter would."""
    seen = []
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A", True)
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_RS_OUT_PRECISION", rs_bf16)
    monkeypatch.setattr(
        cp_mla,
        "merge_lse_partials_all_to_all",
        lambda o, lse, g, send_dtype=None, **kw: seen.append(send_dtype) or o[:, :2],
    )
    outputs, lses = _partials(np.random.default_rng(21), 2, tokens=8, vdim=4)
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: _FakeGroup(outputs, lses, 0))
    cp_mla.merge_lse_partials_scatter_heads(
        outputs[0], lses[0], is_backbone=is_backbone, wire_dtype=torch.bfloat16
    )
    assert seen == [want]


@pytest.mark.parametrize("dcp_size", [2, 4, 8, 16])
def test_a_projected_all_to_all_merge_in_bf16_matches_the_reference(
    dcp_size, monkeypatch
):
    """bf16 on the wire rounds each projected partial once, so the merge stays
    within half a bf16 ulp of the largest term; f32 on the wire stays exact."""
    rng = np.random.default_rng(20261015)
    outputs, lses = _hard_partials(rng, dcp_size, vdim=32)
    heads = outputs.shape[2]
    w_uv = torch.from_numpy(
        (rng.standard_normal((heads, 32, 16)) / 32**0.5).astype(np.float32)
    )
    projected = torch.stack(
        [cp_mla.project_uv_heads(outputs[r], w_uv, None) for r in range(dcp_size)]
    )
    reference = _reference_merge(projected.double(), lses)
    term_max = projected.double().abs().amax(dim=0).numpy()

    sent = []
    got = _a2a_merge_whole(
        projected, lses, monkeypatch, send_dtype=torch.bfloat16, sent=sent
    )
    assert got.dtype == torch.float32
    assert set(sent) == {torch.bfloat16, torch.float32}  # partial bf16, lse f32
    err = np.abs(got.double().numpy() - reference)
    assert (err <= 2.0**-8 * term_max + 1e-6).all()
    assert (got[3] == 0).all()

    exact = _a2a_merge_whole(projected, lses, monkeypatch)
    np.testing.assert_allclose(exact.double().numpy(), reference, rtol=1e-5, atol=1e-5)


# ===================================================================== #
# The token-chunked reduce-scatter merge (`TPU_DCP_MERGE_CHUNKED`).
# ===================================================================== #


class _CollectiveGroup:
    """Lockstep `all_gather`/`reduce_scatter` between threads, one per rank,
    over whatever tensor each rank actually passes. The reduce-scatter sums in
    rank order, so two merges that hand it the same terms agree bitwise."""

    def __init__(self, hub, rank):
        self.world_size = hub.world
        self.rank_in_group = rank
        self._hub = hub

    def _exchange(self, x):
        hub = self._hub
        hub.slots[self.rank_in_group] = x
        hub.barrier.wait()
        got = list(hub.slots)
        hub.barrier.wait()
        return got

    def all_gather(self, tensor, dim=0):
        return torch.cat(self._exchange(tensor), dim=dim)

    def reduce_scatter(self, tensor, dim=-1):
        terms = self._exchange(tensor)
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        width = total.shape[dim] // self.world_size
        return total.narrow(dim, self.rank_in_group * width, width).contiguous()

    def all_to_all_blocks(self, x):
        """Block `d` of `x`'s leading axis to rank `d` (`cp_mla._all_to_all`)."""
        terms = self._exchange(x)
        return torch.stack([t[self.rank_in_group] for t in terms])


def _rs_merge_whole(outputs, lses, monkeypatch, **env):
    """Every rank's reduce-scatter merge under `env`, run in lockstep,
    reassembled over heads."""
    defaults = {
        "TPU_DCP_LSE_MERGE_A2A": False,
        "TPU_DCP_MERGE_CHUNKED": 0,
        "TPU_DCP_MERGE_CHUNKED_MIN_TOKENS": 0,
        "TPU_DCP_MERGE_CHUNKED_LSE_AG": False,
        "TPU_DCP_MERGE_CHUNKED_LSE_AG_MAX_TOKENS": 0,
        "TPU_DCP_MERGE_LSE_AG_BY_PIECE": 0,
        "TPU_DCP_MERGE_LSE_ROW_PAIRS": False,
        "TPU_DCP_MERGE_RS_BF16": 0,
        # f32 reduce-scatter wire, the reference these checks compare against
        # (#1808 narrows it to bf16 by default; test_rs_out_precision_* below).
        "TPU_DCP_RS_OUT_PRECISION": False,
        "TPU_DCP_MLA_MERGE_PIECES": 0,
        "TPU_DCP_MLA_MERGE_PIECES_MIN_TOKENS": 0,
        "TPU_DCP_MERGE_WEIGHTED_HM": False,
        "TPU_DCP_MERGE_WEIGHTED_HM_MIN_TOKENS": 0,
        "TPU_DCP_MERGE_CHUNKED_SMALL": 0,
    }
    for name, value in {**defaults, **env}.items():
        monkeypatch.setattr(cp_mla.envs, name, value, raising=False)
    world = outputs.shape[0]
    hub = _ExchangeHub(world)
    groups = [_CollectiveGroup(hub, rank) for rank in range(world)]
    monkeypatch.setattr(
        cp_mla,
        "get_dcp_group",
        lambda: groups[int(threading.current_thread().name.rsplit("_", 1)[-1])],
    )
    monkeypatch.setattr(cp_mla, "all_to_all", lambda x, g: g.all_to_all_blocks(x))

    def run(rank):
        threading.current_thread().name = f"dcp_rank_{rank}"
        return cp_mla.merge_lse_partials_scatter_heads(outputs[rank], lses[rank])

    with concurrent.futures.ThreadPoolExecutor(world) as pool:
        blocks = list(pool.map(run, range(world)))
    return torch.cat(blocks, dim=1)


@pytest.mark.parametrize("dcp_size", [2, 4, 8, 16])
@pytest.mark.parametrize("chunks", [2, 4])
def test_chunked_merge_is_bitwise_the_unchunked_merge(dcp_size, chunks, monkeypatch):
    """Chunking the token axis changes no per-row arithmetic, so it returns
    the unchunked merge bit for bit -- and that merge meets the f64
    reference, `-inf` rules included."""
    outputs, lses = _hard_partials(np.random.default_rng(31), dcp_size, tokens=32)
    calls = []
    real = cp_mla._merge_chunked
    monkeypatch.setattr(
        cp_mla,
        "_merge_chunked",
        lambda *a, **kw: calls.append(a[-1]) or real(*a, **kw),
    )
    today = _rs_merge_whole(outputs, lses, monkeypatch)
    assert calls == []
    got = _rs_merge_whole(outputs, lses, monkeypatch, TPU_DCP_MERGE_CHUNKED=chunks)
    assert calls == [chunks] * dcp_size
    assert got.dtype == torch.bfloat16 and got.shape == outputs.shape[1:]
    torch.testing.assert_close(got, today, rtol=0, atol=0)
    assert _bf16_close(got, _reference_merge(outputs.float(), lses))
    torch.testing.assert_close(got[2], outputs[0, 2], rtol=0, atol=0)
    assert (got[3] == 0).all()


def test_positive_control_misaligned_chunk_weights_are_caught(monkeypatch):
    """The checks above must fail when a chunk is weighted with lse rows that
    are not its own (lse shifted by one row inside every chunk)."""
    real = cp_mla.cp_lse_ag_out_rs
    monkeypatch.setattr(
        cp_mla,
        "cp_lse_ag_out_rs",
        lambda o, lse, g, **kw: real(o, torch.roll(lse, 1, dims=0), g, **kw),
    )
    outputs, lses = _hard_partials(np.random.default_rng(37), 4, tokens=32)
    got = _rs_merge_whole(outputs, lses, monkeypatch, TPU_DCP_MERGE_CHUNKED=4)
    assert not _bf16_close(got, _reference_merge(outputs.float(), lses))


@pytest.mark.parametrize("dcp_size", [2, 4, 8, 16])
@pytest.mark.parametrize("chunks", [2, 4])
def test_collapsed_lse_gather_is_bitwise_the_chunked_merge(
    dcp_size, chunks, monkeypatch
):
    """`TPU_DCP_MERGE_CHUNKED_LSE_AG` gathers the lse of every chunk in one
    call instead of one per chunk; it returns the per-chunk-gather merge (and
    so the unchunked one) bit for bit."""
    outputs, lses = _hard_partials(np.random.default_rng(41), dcp_size, tokens=32)
    calls = []
    real = cp_mla._gather_lse
    monkeypatch.setattr(
        cp_mla, "_gather_lse", lambda x, g: calls.append(x.shape[0]) or real(x, g)
    )
    today = _rs_merge_whole(outputs, lses, monkeypatch, TPU_DCP_MERGE_CHUNKED=chunks)
    assert calls == []
    got = _rs_merge_whole(
        outputs,
        lses,
        monkeypatch,
        TPU_DCP_MERGE_CHUNKED=chunks,
        TPU_DCP_MERGE_CHUNKED_LSE_AG=True,
    )
    assert len(calls) == dcp_size
    assert sum(calls) == 32 * dcp_size  # every row gathered exactly once
    assert got.dtype == torch.bfloat16 and got.shape == outputs.shape[1:]
    torch.testing.assert_close(got, today, rtol=0, atol=0)
    unchunked = _rs_merge_whole(outputs, lses, monkeypatch)
    torch.testing.assert_close(got, unchunked, rtol=0, atol=0)
    assert _bf16_close(got, _reference_merge(outputs.float(), lses))


@pytest.mark.parametrize("dcp_size", [2, 8, 16])
@pytest.mark.parametrize("chunks", [2, 4])
def test_head_split_lse_gather_is_bitwise_the_collapsed_gather(
    dcp_size, chunks, monkeypatch
):
    """`TPU_DCP_MLA_MERGE_PIECES=2` gathers chunk 0's lse rows alone and the
    rest in one call; every row is still gathered exactly once and the merge
    is the collapsed-gather merge bit for bit."""
    outputs, lses = _hard_partials(np.random.default_rng(47), dcp_size, tokens=32)
    on = dict(TPU_DCP_MERGE_CHUNKED=chunks, TPU_DCP_MERGE_CHUNKED_LSE_AG=True)
    today = _rs_merge_whole(outputs, lses, monkeypatch, **on)
    calls = []
    real = cp_mla._gather_lse
    monkeypatch.setattr(
        cp_mla, "_gather_lse", lambda x, g: calls.append(x.shape[0]) or real(x, g)
    )
    got = _rs_merge_whole(outputs, lses, monkeypatch, TPU_DCP_MLA_MERGE_PIECES=2, **on)
    step = 32 // chunks
    assert calls == [step, 32 - step] * dcp_size or sorted(calls) == sorted(
        [step, 32 - step] * dcp_size
    )
    torch.testing.assert_close(got, today, rtol=0, atol=0)
    assert _bf16_close(got, _reference_merge(outputs.float(), lses))
    # MERGE_PIECES=1 leaves the merge (and its one gather) alone.
    calls.clear()
    one = _rs_merge_whole(outputs, lses, monkeypatch, TPU_DCP_MLA_MERGE_PIECES=1, **on)
    assert calls == [32] * dcp_size
    torch.testing.assert_close(one, today, rtol=0, atol=0)


@pytest.mark.parametrize("dcp_size", [2, 8, 16])
@pytest.mark.parametrize("lse_ag", [False, True])
def test_weighted_heads_major_is_bitwise_the_chunked_merge(
    dcp_size, lse_ag, monkeypatch
):
    """`TPU_DCP_MERGE_WEIGHTED_HM` builds the weighted operand heads-major and
    reduce-scatters dim 0: the chunked merge bit for bit, per-chunk gathers
    and the collapsed gather alike."""
    outputs, lses = _hard_partials(np.random.default_rng(61), dcp_size, tokens=32)
    on = dict(TPU_DCP_MERGE_CHUNKED=4, TPU_DCP_MERGE_CHUNKED_LSE_AG=lse_ag)
    today = _rs_merge_whole(outputs, lses, monkeypatch, **on)
    calls = []
    real = cp_mla._weighted_reduce_scatter_heads_major
    monkeypatch.setattr(
        cp_mla,
        "_weighted_reduce_scatter_heads_major",
        lambda o, *rest: calls.append(o.shape[0]) or real(o, *rest),
    )
    got = _rs_merge_whole(
        outputs, lses, monkeypatch, TPU_DCP_MERGE_WEIGHTED_HM=True, **on
    )
    assert calls == [8] * 4 * dcp_size
    assert got.dtype == torch.bfloat16 and got.shape == outputs.shape[1:]
    torch.testing.assert_close(got, today, rtol=0, atol=0)
    assert _bf16_close(got, _reference_merge(outputs.float(), lses))


def test_positive_control_reshaped_heads_major_operand_is_caught(monkeypatch):
    """The check above must fail when the heads-major operand is a reshape of
    the tokens-major one instead of a transpose."""

    def _reshaped(o, lse_f32, merged_lse, g, rs_dtype=None):
        t, h, d = o.shape
        w = torch.exp(lse_f32 - merged_lse)
        w_hm = w.reshape(h, t).unsqueeze(-1)
        x = o.reshape(h, t, d).to(torch.float32) * w_hm
        x = torch.where(w_hm > 0, x, torch.zeros_like(x))
        return g.reduce_scatter(x.contiguous(), dim=0).transpose(0, 1).to(o.dtype)

    monkeypatch.setattr(cp_mla, "_weighted_reduce_scatter_heads_major", _reshaped)
    outputs, lses = _hard_partials(np.random.default_rng(67), 4, tokens=32)
    got = _rs_merge_whole(
        outputs,
        lses,
        monkeypatch,
        TPU_DCP_MERGE_CHUNKED=4,
        TPU_DCP_MERGE_WEIGHTED_HM=True,
    )
    assert not _bf16_close(got, _reference_merge(outputs.float(), lses))


def test_positive_control_head_split_rest_misaligned_is_caught(monkeypatch):
    """The check above must fail when the rest gather hands chunks 1.. rows
    that are not their own (rest rows shifted by one)."""
    real = cp_mla._gather_lse
    monkeypatch.setattr(
        cp_mla,
        "_gather_lse",
        lambda x, g: real(x, g) if x.shape[0] == 8 else torch.roll(real(x, g), 1, 1),
    )
    outputs, lses = _hard_partials(np.random.default_rng(53), 4, tokens=32)
    got = _rs_merge_whole(
        outputs,
        lses,
        monkeypatch,
        TPU_DCP_MERGE_CHUNKED=4,
        TPU_DCP_MERGE_CHUNKED_LSE_AG=True,
        TPU_DCP_MLA_MERGE_PIECES=2,
    )
    assert not _bf16_close(got, _reference_merge(outputs.float(), lses))


def test_positive_control_misaligned_collapsed_lse_gather_is_caught(monkeypatch):
    """The checks above must fail when the collapsed gather hands a chunk lse
    rows that are not its own (gathered rows shifted by one)."""
    real = cp_mla._gather_lse
    monkeypatch.setattr(
        cp_mla, "_gather_lse", lambda x, g: torch.roll(real(x, g), 1, dims=1)
    )
    outputs, lses = _hard_partials(np.random.default_rng(43), 4, tokens=32)
    got = _rs_merge_whole(
        outputs,
        lses,
        monkeypatch,
        TPU_DCP_MERGE_CHUNKED=4,
        TPU_DCP_MERGE_CHUNKED_LSE_AG=True,
    )
    assert not _bf16_close(got, _reference_merge(outputs.float(), lses))


@pytest.mark.parametrize(
    "flag,cap,tokens,expect",
    [
        (False, 0, 4096, False),
        (True, 0, 4096, True),
        (True, 2048, 2048, True),
        (True, 2048, 4096, False),  # above the cap: per-chunk gathers
    ],
)
def test_collapsed_lse_gather_per_bucket(flag, cap, tokens, expect, monkeypatch):
    monkeypatch.setattr(
        cp_mla.envs, "TPU_DCP_MERGE_CHUNKED_LSE_AG", flag, raising=False
    )
    monkeypatch.setattr(
        cp_mla.envs, "TPU_DCP_MERGE_CHUNKED_LSE_AG_MAX_TOKENS", cap, raising=False
    )
    assert cp_mla._lse_gathered_once(tokens) is expect


@pytest.mark.parametrize(
    "chunks,min_tokens,tokens,is_backbone,expect",
    [
        (0, 0, 4096, True, 1),
        (1, 0, 4096, True, 1),
        (4, 1024, 4096, True, 4),
        (4, 1024, 1024, True, 4),
        (4, 1024, 512, True, 1),  # below the bucket floor
        (4, 0, 48, True, 1),  # 12-row chunks: not a multiple of 8
        (2, 0, 48, True, 2),
        (4, 1024, 4096, False, 1),  # single-trace caller (the MTP drafter)
    ],
)
def test_merge_chunks_per_bucket(
    chunks, min_tokens, tokens, is_backbone, expect, monkeypatch
):
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_LSE_MERGE_A2A", False, raising=False)
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_MERGE_CHUNKED", chunks, raising=False)
    monkeypatch.setattr(
        cp_mla.envs, "TPU_DCP_MERGE_CHUNKED_MIN_TOKENS", min_tokens, raising=False
    )
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_MERGE_CHUNKED_SMALL", 0, raising=False)
    calls = []
    monkeypatch.setattr(
        cp_mla,
        "_merge_chunked",
        lambda o, lse, g, n, **kw: calls.append(n) or o[:, :2],
    )
    outputs, lses = _partials(np.random.default_rng(3), 2, tokens=tokens, vdim=4)
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: _FakeGroup(outputs, lses, 0))
    cp_mla.merge_lse_partials_scatter_heads(
        outputs[0], lses[0], is_backbone=is_backbone
    )
    assert calls == ([expect] if expect > 1 else [])


# ===================================================================== #
# bf16 wire for the chunked merge (`TPU_DCP_MERGE_RS_BF16`). Not bitwise:
# bounded in bf16 ulps of the merge's condition scale sum_r w_r |o_r|.
# ===================================================================== #

# Max error bounds, in bf16 ulps of sum_r w_r |o_r|. f32 today: one final
# rounding (0.5). Mode 2 (bf16 terms, f32 sum): each term rounds by at most
# 2^-8 of itself, so all of them by at most one ulp of the scale, plus the
# final rounding: 1.5, a proof, not a fit. Mode 1 (bf16 accumulation in the
# collective; the lockstep stand-in sums in rank order, the worst ring
# order): no tight proof (dcp_size - 1 roundings of a partial sum); the bound
# is 1.5x the worst seen in a 16-rank CPU emulation (4.6 ulp max).
_RS_BF16_MAX_ULP = {0: 0.5 + 1e-3, 2: 1.5, 1: 7.0}


def _spread_partials(rng, dcp_size, tokens, local_heads, vdim, spread):
    heads = dcp_size * local_heads
    outputs = torch.from_numpy(
        rng.standard_normal((dcp_size, tokens, heads, vdim)).astype(np.float32)
    ).to(torch.bfloat16)
    lses = torch.from_numpy(
        (rng.standard_normal((dcp_size, tokens, heads)) * spread + 3).astype(np.float32)
    )
    return outputs, lses


def _scale_ulp_errors(got, outputs, lses):
    """|got - f64 reference| in bf16 ulps of sum_r w_r |o_r| (0 where no rank
    owns the row, which must then be exactly 0)."""
    out = outputs.float().numpy().astype(np.float64)
    lse = lses.numpy().astype(np.float64)
    fin = np.isfinite(lse)
    shift = np.where(fin, lse, -np.inf).max(axis=0)
    shift = np.where(np.isfinite(shift), shift, 0.0)
    w = np.where(fin, np.exp(lse - shift[None]), 0.0)
    den = w.sum(axis=0)
    w = w / np.where(den > 0.0, den, 1.0)
    ref = (out * w[..., None]).sum(axis=0)
    scale = (np.abs(out) * w[..., None]).sum(axis=0)
    g = got.to(torch.float32).numpy().astype(np.float64)
    err = np.abs(g - ref)
    ulp = np.exp2(np.floor(np.log2(np.where(scale > 0, scale, 1.0))) - 7)
    e = np.where(scale > 0, err / ulp, np.where(err == 0, 0.0, np.inf))
    return {
        "max": float(e.max()),
        "mean": float(e.mean()),
        "frac_over_1ulp": float((e > 1.0).mean()),
    }


# (tokens, chunks, collapsed lse gather): the served c1k / c2k / c8k chunked
# buckets (the lse gather is collapsed up to 2048 tokens on the stack).
_MIXED_SHAPES = [(1024, 8, True), (2048, 8, True), (8192, 8, False)]


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("dcp_size", [8, 16])
@pytest.mark.parametrize("tokens,chunks,lse_ag", _MIXED_SHAPES)
@pytest.mark.parametrize("spread", [0.5, 4.0])
def test_bf16_wire_merge_is_within_its_bound(
    mode, dcp_size, tokens, chunks, lse_ag, spread, monkeypatch
):
    """The bf16-wire chunked merge vs the f64 reference and the f32 merge, at
    the served mixed-bucket shapes."""
    outputs, lses = _spread_partials(
        np.random.default_rng(97 + dcp_size + tokens), dcp_size, tokens, 1, 16, spread
    )
    env = dict(TPU_DCP_MERGE_CHUNKED=chunks, TPU_DCP_MERGE_CHUNKED_LSE_AG=lse_ag)
    f32 = _rs_merge_whole(outputs, lses, monkeypatch, **env)
    got = _rs_merge_whole(outputs, lses, monkeypatch, TPU_DCP_MERGE_RS_BF16=mode, **env)
    assert got.dtype == torch.bfloat16 and got.shape == outputs.shape[1:]
    e_f32 = _scale_ulp_errors(f32, outputs, lses)
    e_got = _scale_ulp_errors(got, outputs, lses)
    print(
        f"RS_BF16 mode={mode} dcp={dcp_size} T={tokens} s={spread}: "
        f"f32 {e_f32} got {e_got}"
    )
    assert e_f32["max"] <= _RS_BF16_MAX_ULP[0], e_f32
    assert e_got["max"] <= _RS_BF16_MAX_ULP[mode], e_got
    assert not torch.equal(got.view(torch.int16), f32.view(torch.int16))  # really bf16


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("dcp_size", [8, 16])
@pytest.mark.parametrize("lse_ag", [False, True])
def test_bf16_wire_merge_keeps_the_merge_rules(mode, dcp_size, lse_ag, monkeypatch):
    """`-inf` rules and exp range under the bf16 wire: a lone owner verbatim,
    a row nobody owns exactly zero, +-200 lse finite and within the bound."""
    outputs, lses = _hard_partials(np.random.default_rng(53), dcp_size, tokens=32)
    got = _rs_merge_whole(
        outputs,
        lses,
        monkeypatch,
        TPU_DCP_MERGE_CHUNKED=4,
        TPU_DCP_MERGE_CHUNKED_LSE_AG=lse_ag,
        TPU_DCP_MERGE_RS_BF16=mode,
    )
    assert torch.isfinite(got.float()).all()
    torch.testing.assert_close(got[2], outputs[0, 2], rtol=0, atol=0)
    assert (got[3] == 0).all()
    assert _scale_ulp_errors(got, outputs, lses)["max"] <= _RS_BF16_MAX_ULP[mode]


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("lse_ag", [False, True])
def test_positive_control_wrong_weight_exceeds_the_bf16_bound(
    mode, lse_ag, monkeypatch
):
    """The bound above must fail when one rank weighs its partial 25 % too
    heavily (its own lse raised by log 1.25, the merged lse left alone)."""
    real = cp_mla._weighted_reduce_scatter

    def wrong(output, lse_f32, lses, group, *args, **kw):  # + rs_dtype, after
        if group.rank_in_group == 1:
            lse_f32 = lse_f32 + math.log(1.25)
        return real(output, lse_f32, lses, group, *args, **kw)

    monkeypatch.setattr(cp_mla, "_weighted_reduce_scatter", wrong)
    outputs, lses = _spread_partials(np.random.default_rng(59), 16, 1024, 1, 16, 4.0)
    got = _rs_merge_whole(
        outputs,
        lses,
        monkeypatch,
        TPU_DCP_MERGE_CHUNKED=8,
        TPU_DCP_MERGE_CHUNKED_LSE_AG=lse_ag,
        TPU_DCP_MERGE_RS_BF16=mode,
    )
    assert _scale_ulp_errors(got, outputs, lses)["max"] > _RS_BF16_MAX_ULP[mode]


def test_bf16_wire_off_is_bitwise_the_chunked_merge(monkeypatch):
    """`TPU_DCP_MERGE_RS_BF16=0` leaves the f32 chunked merge as it was."""
    outputs, lses = _hard_partials(np.random.default_rng(61), 8, tokens=32)
    for lse_ag in (False, True):
        env = dict(TPU_DCP_MERGE_CHUNKED=4, TPU_DCP_MERGE_CHUNKED_LSE_AG=lse_ag)
        a = _rs_merge_whole(outputs, lses, monkeypatch, **env)
        b = _rs_merge_whole(outputs, lses, monkeypatch, TPU_DCP_MERGE_RS_BF16=0, **env)
        unchunked = _rs_merge_whole(outputs, lses, monkeypatch)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(a, unchunked, rtol=0, atol=0)


def test_bf16_wire_leaves_unchunked_buckets_alone(monkeypatch):
    """Only the chunked merge changes: an unchunked bucket (and the MTP
    drafter, which never chunks) keeps the f32 reduce-scatter bit for bit."""
    outputs, lses = _hard_partials(np.random.default_rng(67), 8, tokens=32)
    a = _rs_merge_whole(outputs, lses, monkeypatch)
    b = _rs_merge_whole(outputs, lses, monkeypatch, TPU_DCP_MERGE_RS_BF16=1)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


# ===================================================================== #
# Trial-4 stack: the heads-major operand (TPU_DCP_MERGE_WEIGHTED_HM) and the
# merge pieces' lse split (TPU_DCP_MLA_MERGE_PIECES=2) under the bf16 wire.
# ===================================================================== #


@pytest.mark.parametrize("dcp_size", [8, 16])
@pytest.mark.parametrize("lse_ag", [False, True])
@pytest.mark.parametrize("pieces", [0, 2])
def test_weighted_heads_major_bf16_wire_is_bitwise_the_bf16_wire_merge(
    dcp_size, lse_ag, pieces, monkeypatch
):
    """RS_BF16=1 with the heads-major operand (and the pieces' lse split)
    rounds the same f32 products once to bf16 and reduce-scatters them in
    bf16: the RS_BF16=1 merge bit for bit, through the heads-major path."""
    outputs, lses = _spread_partials(
        np.random.default_rng(113 + dcp_size), dcp_size, 64, 1, 16, 4.0
    )
    env = dict(
        TPU_DCP_MERGE_CHUNKED=8,
        TPU_DCP_MERGE_CHUNKED_LSE_AG=lse_ag,
        TPU_DCP_MERGE_RS_BF16=1,
    )
    want = _rs_merge_whole(outputs, lses, monkeypatch, **env)
    f32_hm = _rs_merge_whole(
        outputs,
        lses,
        monkeypatch,
        TPU_DCP_MERGE_WEIGHTED_HM=True,
        **dict(env, TPU_DCP_MERGE_RS_BF16=0),
    )
    calls = []
    real = cp_mla._weighted_reduce_scatter_heads_major
    monkeypatch.setattr(
        cp_mla,
        "_weighted_reduce_scatter_heads_major",
        lambda o, *rest: calls.append(o.shape[0]) or real(o, *rest),
    )
    got = _rs_merge_whole(
        outputs,
        lses,
        monkeypatch,
        TPU_DCP_MERGE_WEIGHTED_HM=True,
        TPU_DCP_MLA_MERGE_PIECES=pieces,
        **env,
    )
    assert calls == [8] * 8 * dcp_size
    assert got.dtype == torch.bfloat16 and got.shape == outputs.shape[1:]
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert _scale_ulp_errors(got, outputs, lses)["max"] <= _RS_BF16_MAX_ULP[1]
    # Wiring: the bf16 wire really applies on the heads-major path.
    assert not torch.equal(got.view(torch.int16), f32_hm.view(torch.int16))


def test_weighted_heads_major_leaves_the_bf16_all_to_all_alone(monkeypatch):
    """RS_BF16=2 (bf16 all-to-all + f32 sum) keeps the tokens-major operand:
    WEIGHTED_HM is inert there, bit for bit."""
    outputs, lses = _spread_partials(np.random.default_rng(127), 8, 64, 1, 16, 4.0)
    env = dict(TPU_DCP_MERGE_CHUNKED=8, TPU_DCP_MERGE_RS_BF16=2)
    want = _rs_merge_whole(outputs, lses, monkeypatch, **env)
    calls = []
    monkeypatch.setattr(
        cp_mla,
        "_weighted_reduce_scatter_heads_major",
        lambda *a: calls.append(1),
    )
    got = _rs_merge_whole(
        outputs, lses, monkeypatch, TPU_DCP_MERGE_WEIGHTED_HM=True, **env
    )
    assert not calls
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_positive_control_bf16_heads_major_wrong_weight_is_caught(monkeypatch):
    """The bf16 heads-major merge must fail the bound when one rank weighs its
    partial 25 % too heavily."""
    real = cp_mla._weighted_reduce_scatter_heads_major

    def wrong(output, lse_f32, merged_lse, group, *rest):
        # The weight is exp(lse - merged): raise this rank's lse by log 1.25.
        if group.rank_in_group == 1:
            lse_f32 = lse_f32 + math.log(1.25)
        return real(output, lse_f32, merged_lse, group, *rest)

    monkeypatch.setattr(cp_mla, "_weighted_reduce_scatter_heads_major", wrong)
    outputs, lses = _spread_partials(np.random.default_rng(59), 16, 1024, 1, 16, 4.0)
    got = _rs_merge_whole(
        outputs,
        lses,
        monkeypatch,
        TPU_DCP_MERGE_CHUNKED=8,
        TPU_DCP_MERGE_CHUNKED_LSE_AG=True,
        TPU_DCP_MERGE_RS_BF16=1,
        TPU_DCP_MERGE_WEIGHTED_HM=True,
        TPU_DCP_MLA_MERGE_PIECES=2,
    )
    assert _scale_ulp_errors(got, outputs, lses)["max"] > _RS_BF16_MAX_ULP[1]


@pytest.mark.parametrize("min_tokens,want", [(0, [4, 8, 16]), (8, [8, 16]), (16, [16])])
def test_send_layout_min_tokens_gates_small_buckets(min_tokens, want, monkeypatch):
    """TPU_DCP_MLA_SEND_LAYOUT_MIN_TOKENS: buckets below it keep the packed
    a2a merge (send_layout_applies is False); larger ones are unchanged."""
    from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel

    group = type("G", (), {"world_size": 16})()
    monkeypatch.setattr(cp_mla, "get_dcp_group", lambda: group)
    monkeypatch.setattr(sparse_kernel, "send_layout_supported", lambda *a: True)
    for name, value in dict(
        TPU_DCP_MLA_SEND_LAYOUT=True,
        TPU_DCP_LSE_MERGE_A2A=True,
        TPU_DCP_LSE_MERGE_A2A_PACK=True,
        TPU_DCP_LSE_MERGE_A2A_REAL_ROWS=True,
        TPU_MLA_SPARSE_SPLIT_Q=True,
        TPU_DCP_MLA_MASK_IN_KERNEL=True,
        TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS=64,
        TPU_DCP_MLA_SEND_LAYOUT_MIN_TOKENS=min_tokens,
    ).items():
        monkeypatch.setattr(cp_mla.envs, name, value, raising=False)
    got = [
        t
        for t in (4, 8, 16)
        if cp_mla.send_layout_applies(t, 64, 512, torch.bfloat16, True)
    ]
    assert got == want
    assert not cp_mla.send_layout_applies(16, 64, 512, torch.bfloat16, False)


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


@pytest.mark.parametrize("dcp_size", [2, 4, 8])
@pytest.mark.parametrize("lse_ag", [False, True])
def test_rs_out_precision_chunked_merge_is_bitwise_the_unchunked_merge(
    dcp_size, lse_ag, monkeypatch
):
    """With TPU_DCP_RS_OUT_PRECISION (#1808, bf16 reduce-scatter wire) the
    chunked merge, with or without the collapsed lse gather, still matches the
    unchunked merge bit for bit: every path narrows the same weighted terms."""
    outputs, lses = _hard_partials(np.random.default_rng(53), dcp_size, tokens=32)
    on = {"TPU_DCP_RS_OUT_PRECISION": True}
    today = _rs_merge_whole(outputs, lses, monkeypatch, **on)
    got = _rs_merge_whole(
        outputs,
        lses,
        monkeypatch,
        TPU_DCP_MERGE_CHUNKED=4,
        TPU_DCP_MERGE_CHUNKED_LSE_AG=lse_ag,
        **on,
    )
    assert torch.equal(got.view(torch.int16), today.view(torch.int16))
    if dcp_size > 2:
        # Positive control: the bf16 wire is really on (differs from the f32
        # wire). Two ranks' terms round to the same bits on this data.
        f32 = _rs_merge_whole(outputs, lses, monkeypatch)
        assert not torch.equal(today.view(torch.int16), f32.view(torch.int16))


def test_merge_chunked_small_max_tokens_preserves_large_bucket_chunks_and_bits(
    monkeypatch,
):
    """TPU_DCP_MERGE_CHUNKED_SMALL_MAX_TOKENS keeps the full chunk count above
    its cap while still gathering lse once up to LSE_AG_MAX_TOKENS, bit-for-bit
    equal to the unchunked merge."""
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_MERGE_CHUNKED", 8)
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_MERGE_CHUNKED_MIN_TOKENS", 1024)
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_MERGE_CHUNKED_LSE_AG", True)
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_MERGE_CHUNKED_LSE_AG_MAX_TOKENS", 4096)
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_MERGE_CHUNKED_SMALL", 2)
    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_MERGE_CHUNKED_SMALL_MAX_TOKENS", 0)
    assert cp_mla._merge_chunks(4096) == 2

    monkeypatch.setattr(cp_mla.envs, "TPU_DCP_MERGE_CHUNKED_SMALL_MAX_TOKENS", 2048)
    assert cp_mla._merge_chunks(1024) == 2
    assert cp_mla._merge_chunks(2048) == 2
    assert cp_mla._merge_chunks(4096) == 8
    assert cp_mla._lse_gathered_once(4096) is True

    outputs, lses = _hard_partials(np.random.default_rng(77), 4, tokens=64)
    ref = _rs_merge_whole(outputs, lses, monkeypatch)
    got = _rs_merge_whole(
        outputs,
        lses,
        monkeypatch,
        TPU_DCP_MERGE_CHUNKED=4,
        TPU_DCP_MERGE_CHUNKED_MIN_TOKENS=16,
        TPU_DCP_MERGE_CHUNKED_LSE_AG=True,
        TPU_DCP_MERGE_CHUNKED_LSE_AG_MAX_TOKENS=64,
        TPU_DCP_MERGE_CHUNKED_SMALL=2,
        TPU_DCP_MERGE_CHUNKED_SMALL_MAX_TOKENS=32,
    )
    assert torch.equal(got.view(torch.int32), ref.view(torch.int32))


# ===================================================================== #
# Piece-aligned / chunk-grouped LSE all-gather (`TPU_DCP_MERGE_LSE_AG_BY_PIECE`).
# ===================================================================== #


@pytest.mark.parametrize(
    "by_piece,merge_pieces,chunks,expect",
    [
        (0, 2, 8, 8),
        (1, 0, 8, 1),
        (1, 1, 8, 1),
        (1, 2, 8, 2),
        (1, 3, 8, 2),
        (2, 1, 8, 2),
        (4, 2, 8, 4),
        (3, 2, 8, 8),  # non-divisor falls back to per-chunk gathers
        (8, 2, 8, 8),
        (16, 2, 8, 8),
    ],
)
def test_lse_ag_groups_resolution(by_piece, merge_pieces, chunks, expect, monkeypatch):
    monkeypatch.setattr(
        cp_mla.envs, "TPU_DCP_MERGE_LSE_AG_BY_PIECE", by_piece, raising=False
    )
    monkeypatch.setattr(
        cp_mla.envs, "TPU_DCP_MLA_MERGE_PIECES", merge_pieces, raising=False
    )
    assert cp_mla._lse_ag_groups(chunks) == expect


def test_lse_ag_by_piece_is_part_of_compile_cache_key():
    from vllm_torchtpu import envs as tpu_envs
    from vllm_torchtpu.compilation import tpu_compiler

    assert "TPU_DCP_MERGE_LSE_AG_BY_PIECE" in tpu_envs.environment_variables
    assert tpu_envs.environment_variables["TPU_DCP_MERGE_LSE_AG_BY_PIECE"]() == 0
    assert "TPU_DCP_MERGE_LSE_AG_BY_PIECE" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED


@pytest.mark.parametrize("tokens", [512, 2048, 4096])
@pytest.mark.parametrize("merge_pieces", [1, 2])
@pytest.mark.parametrize("by_piece", [1, 2, 4])
def test_lse_ag_by_piece_latent_merge_is_bitwise_identical_across_buckets(
    tokens, merge_pieces, by_piece, monkeypatch
):
    """Across served prefill buckets (`T=512, 2048, 4096`) and `MERGE_PIECES=1, 2`,
    grouping LSE all-gathers under the production chunking config (`CHUNKED=8`,
    `MIN_TOKENS=1024`, `LSE_AG=True` capped at `2048`, `SMALL=2` capped at `2048`)
    matches `TPU_DCP_MERGE_LSE_AG_BY_PIECE=0` bit for bit and issues the expected
    all-gather count."""
    dcp_size = 4
    local_heads = 2
    vdim = 8
    rng = np.random.default_rng(701 + tokens + 10 * merge_pieces + by_piece)
    outputs, lses = _spread_partials(rng, dcp_size, tokens, local_heads, vdim, 3.5)
    # Inject unowned `-inf` LSE entries and NaN zero-weight partials.
    lses[0, 3::127, :] = float("-inf")
    outputs[0, 3::127, :, :] = float("nan")
    lses[:, 5::257, 0] = float("-inf")
    outputs[:, 5::257, 0, :] = float("nan")

    recipe_env = dict(
        TPU_DCP_MERGE_CHUNKED=8,
        TPU_DCP_MERGE_CHUNKED_MIN_TOKENS=1024,
        TPU_DCP_MERGE_CHUNKED_LSE_AG=True,
        TPU_DCP_MERGE_CHUNKED_LSE_AG_MAX_TOKENS=2048,
        TPU_DCP_MERGE_CHUNKED_SMALL=2,
        TPU_DCP_MERGE_CHUNKED_SMALL_MAX_TOKENS=2048,
        TPU_DCP_MLA_MERGE_PIECES=merge_pieces,
        TPU_DCP_MERGE_RS_BF16=1,
    )
    ref_lse_slices: list[torch.Tensor] = []
    got_lse_slices: list[torch.Tensor] = []
    real_wrs = cp_mla._weighted_reduce_scatter

    def record_ref(o, lse_f32, gathered_lses, group, *a, **kw):
        if group.rank_in_group == 0:
            ref_lse_slices.append(gathered_lses.clone())
        return real_wrs(o, lse_f32, gathered_lses, group, *a, **kw)

    monkeypatch.setattr(cp_mla, "_weighted_reduce_scatter", record_ref)
    want = _rs_merge_whole(
        outputs, lses, monkeypatch, TPU_DCP_MERGE_LSE_AG_BY_PIECE=0, **recipe_env
    )

    ag_rows_rank0: list[int] = []
    real_gather = cp_mla._gather_lse

    def count_gather(x, group):
        if group.rank_in_group == 0:
            ag_rows_rank0.append(x.shape[0])
        return real_gather(x, group)

    def record_got(o, lse_f32, gathered_lses, group, *a, **kw):
        if group.rank_in_group == 0:
            got_lse_slices.append(gathered_lses.clone())
        return real_wrs(o, lse_f32, gathered_lses, group, *a, **kw)

    monkeypatch.setattr(cp_mla, "_gather_lse", count_gather)
    monkeypatch.setattr(cp_mla, "_weighted_reduce_scatter", record_got)
    got = _rs_merge_whole(
        outputs,
        lses,
        monkeypatch,
        TPU_DCP_MERGE_LSE_AG_BY_PIECE=by_piece,
        **recipe_env,
    )

    assert torch.isfinite(got.float()).all()
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert len(got_lse_slices) == len(ref_lse_slices)
    for g_slice, r_slice in zip(got_lse_slices, ref_lse_slices):
        assert g_slice.dtype == torch.float32
        assert torch.equal(g_slice.view(torch.int32), r_slice.view(torch.int32))

    if tokens == 512:
        # Unchunked (`cp_lse_ag_out_rs` directly).
        assert ag_rows_rank0 == []
    elif tokens == 2048:
        # Below LSE_AG_MAX_TOKENS=2048 (`_merge_chunked_lse_gathered`, chunks=2).
        expect_rows = [1024, 1024] if merge_pieces >= 2 else [2048]
        assert ag_rows_rank0 == expect_rows
    else:
        # T=4096: above LSE_AG_MAX_TOKENS=2048 (`chunks=8`), grouped by piece!
        expect_groups = (2 if merge_pieces >= 2 else 1) if by_piece == 1 else by_piece
        assert ag_rows_rank0 == [tokens // expect_groups] * expect_groups


@pytest.mark.parametrize("row_pairs", [False, True])
@pytest.mark.parametrize(
    "by_piece,merge_pieces,expect_groups",
    [(1, 1, 1), (1, 2, 2), (4, 2, 4)],
)
def test_lse_ag_by_piece_vspace_and_row_pairs_is_bitwise_identical(
    row_pairs, by_piece, merge_pieces, expect_groups, monkeypatch
):
    """V-space fused chunked merge at `T=4096, chunks=8` with both `_gather_lse`
    and `_gather_lse_row_pairs` matches the 8-gather merge bit for bit."""
    dcp_size, tokens, chunks = 4, 4096, 8
    heads, latent, vdim = 8, 16, 8
    g = torch.Generator().manual_seed(909 + int(row_pairs) + 10 * expect_groups)
    outputs = torch.randn(dcp_size, tokens, heads, latent, generator=g).to(
        torch.bfloat16
    )
    lses = torch.randn(dcp_size, tokens, heads, generator=g) * 3.0 + 2.0
    lses[0, 7::199, :] = float("-inf")
    outputs[0, 7::199, :, :] = float("nan")
    w_uv = (torch.randn(heads, latent, vdim, generator=g) * 0.1).to(torch.bfloat16)

    base_env = {
        "TPU_DCP_MERGE_VSPACE_FUSED": True,
        "TPU_DCP_LSE_MERGE_A2A": False,
        "TPU_DCP_MERGE_CHUNKED": chunks,
        "TPU_DCP_MERGE_CHUNKED_MIN_TOKENS": 1024,
        "TPU_DCP_MERGE_CHUNKED_SMALL": 2,
        "TPU_DCP_MERGE_CHUNKED_SMALL_MAX_TOKENS": 2048,
        "TPU_DCP_MERGE_CHUNKED_LSE_AG": True,
        "TPU_DCP_MERGE_CHUNKED_LSE_AG_MAX_TOKENS": 2048,
        "TPU_DCP_MLA_MERGE_PIECES": merge_pieces,
        "TPU_DCP_MERGE_LSE_ROW_PAIRS": row_pairs,
        "TPU_DCP_MERGE_RS_BF16": 1,
        "TPU_DCP_RS_OUT_PRECISION": True,
    }

    def run_vspace(piece_cfg: int):
        for k, v in {**base_env, "TPU_DCP_MERGE_LSE_AG_BY_PIECE": piece_cfg}.items():
            monkeypatch.setattr(cp_mla.envs, k, v, raising=False)
        hub = _ExchangeHub(dcp_size)
        groups = [_CollectiveGroup(hub, r) for r in range(dcp_size)]
        shard_shapes: list[tuple[int, ...]] = []
        orig_ag = groups[0].all_gather

        def tracked_ag(tensor, dim=0):
            shard_shapes.append(tuple(tensor.shape))
            return orig_ag(tensor, dim=dim)

        groups[0].all_gather = tracked_ag
        monkeypatch.setattr(
            cp_mla,
            "get_dcp_group",
            lambda: groups[int(threading.current_thread().name.rsplit("_", 1)[-1])],
        )

        def worker(rank: int):
            threading.current_thread().name = f"dcp_vspace_{rank}"
            return cp_mla.merge_lse_partials_scatter_heads_vspace(
                outputs[rank], lses[rank], w_uv, None
            )

        with concurrent.futures.ThreadPoolExecutor(dcp_size) as pool:
            parts = list(pool.map(worker, range(dcp_size)))
        return torch.cat(parts, dim=1), shard_shapes

    want, want_shards = run_vspace(0)
    got, got_shards = run_vspace(by_piece)

    assert len(want_shards) == chunks
    assert len(got_shards) == expect_groups
    expect_rows = tokens // expect_groups
    expect_shape = (
        (1, expect_rows // 2, 2 * heads) if row_pairs else (1, expect_rows, heads)
    )
    assert got_shards == [expect_shape] * expect_groups
    assert torch.isfinite(got.float()).all()
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_positive_control_lse_ag_by_piece_misaligned_slice_is_caught(monkeypatch):
    """Shifting a grouped LSE gather's rows by 1 must fail the reference check."""
    real = cp_mla._gather_lse
    monkeypatch.setattr(
        cp_mla, "_gather_lse", lambda x, g: torch.roll(real(x, g), 1, dims=1)
    )
    outputs, lses = _hard_partials(np.random.default_rng(83), 4, tokens=64)
    got = _rs_merge_whole(
        outputs,
        lses,
        monkeypatch,
        TPU_DCP_MERGE_CHUNKED=8,
        TPU_DCP_MERGE_CHUNKED_LSE_AG=False,
        TPU_DCP_MLA_MERGE_PIECES=2,
        TPU_DCP_MERGE_LSE_AG_BY_PIECE=1,
    )
    assert not _bf16_close(got, _reference_merge(outputs.float(), lses))
