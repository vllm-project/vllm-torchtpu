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
"""TPU_SPEC_VERIFY_GLUE_TRIM: the verify program's per-request -> per-row
expansions as `small_take` (compare-select-sum on the bits) give the same
tokens as the gathers they replace, eager and under torch.compile
fullgraph."""

import pytest
import torch

from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs

VOCAB = 512


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.int32, torch.int64, torch.bool]
)
@pytest.mark.parametrize("shape", [(5,), (5, 1), (5, 3)])
def test_small_take_is_index_select_bitwise(dtype, shape):
    g = torch.Generator().manual_seed(1)
    if dtype == torch.bool:
        v = torch.rand(shape, generator=g) < 0.5
    elif dtype.is_floating_point:
        v = torch.randn(shape, generator=g).to(dtype)
        v.view(-1)[0] = -0.0
        v.view(-1)[1] = float("nan")
    else:
        v = torch.randint(-1000, 1000, shape, generator=g, dtype=dtype)
    idx = torch.tensor([4, 0, 0, 3, 1, 2, 4, 4], dtype=torch.int32)
    got, want = rs.small_take(v, idx), v.index_select(0, idx.to(torch.int64))
    assert got.dtype == want.dtype and got.shape == want.shape
    if dtype.is_floating_point:
        bits = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[dtype]
        assert torch.equal(got.view(bits), want.view(bits))
    else:
        assert torch.equal(got, want)


def test_segment_take_clamps_like_the_tpu_gather(monkeypatch):
    monkeypatch.setenv("TPU_SPEC_VERIFY_GLUE_TRIM", "1")
    temps = torch.tensor([[0.5], [0.7], [0.9]])
    seg = torch.tensor([0, 1, 2, 3, -1])  # padding ids out of range
    (got,) = rs._segment_take(seg, temps)
    assert torch.equal(got, temps[seg.clamp(0, 2)])
    monkeypatch.setenv("TPU_SPEC_VERIFY_GLUE_TRIM", "0")
    (plain,) = rs._segment_take(seg[:3], temps)
    assert torch.equal(plain, temps[seg[:3]])


def _inputs(num_reqs=4, k=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    total = num_reqs * k
    tl = torch.randn(total, VOCAB, generator=g) * 2
    bl = torch.randn(num_reqs, VOCAB, generator=g) * 2
    draft = torch.where(
        torch.rand(total, generator=g) < 0.6,
        tl.argmax(-1),
        torch.randint(0, VOCAB, (total,), generator=g),
    )
    nd = torch.full((num_reqs,), k, dtype=torch.int32)
    seg = torch.arange(num_reqs).repeat_interleave(k)
    grp = torch.arange(k).repeat(num_reqs).to(torch.int32)
    temps = torch.tensor([0.0, 0.8, 1.0, 1.2][:num_reqs]).view(-1, 1)
    top_k = torch.tensor([0, 5, 0, 50][:num_reqs], dtype=torch.int32).view(-1, 1)
    top_p = torch.tensor([1.0, 0.9, 0.95, 0.7][:num_reqs]).view(-1, 1)
    return draft, tl, bl, nd, seg, grp, k, temps, top_k, top_p


def _keyed(args, counter):
    draft, tl, bl, nd, seg, grp, k, temps, top_k, top_p = args
    return rs._random_rejection_sample_keyed_impl(
        draft,
        tl,
        bl,
        nd,
        seg,
        grp,
        k,
        temps,
        top_k,
        top_p,
        counter,
        None,
        False,
        0,
        True,
        True,
    )[0]


@pytest.mark.parametrize("seed", range(4))
def test_keyed_verify_same_tokens(monkeypatch, seed):
    args = _inputs(seed=seed)
    for c in range(3):
        counter = torch.tensor(c + 7, dtype=torch.int32)
        monkeypatch.setenv("TPU_SPEC_VERIFY_GLUE_TRIM", "0")
        want = _keyed(args, counter)
        monkeypatch.setenv("TPU_SPEC_VERIFY_GLUE_TRIM", "1")
        assert torch.equal(_keyed(args, counter), want)


def test_unkeyed_verify_same_tokens(monkeypatch):
    draft, tl, bl, nd, seg, grp, k, temps, top_k, top_p = _inputs(seed=3)
    g = torch.Generator().manual_seed(5)
    au, ru = torch.rand(tl.shape[0], generator=g), torch.rand(tl.shape, generator=g)
    bonus = torch.randint(0, VOCAB, (nd.shape[0],), generator=g)

    def run():
        return rs._random_rejection_sample_with_segment_impl(
            draft,
            tl,
            nd,
            bonus,
            seg,
            grp,
            k,
            temps[seg],
            top_k[seg],
            top_p[seg],
            au,
            ru,
            None,
            False,
            0,
            True,
            None,
            True,
        )

    monkeypatch.setenv("TPU_SPEC_VERIFY_GLUE_TRIM", "0")
    want = run()
    monkeypatch.setenv("TPU_SPEC_VERIFY_GLUE_TRIM", "1")
    assert torch.equal(run(), want)


def test_keyed_verify_fullgraph_compile(monkeypatch):
    """The trimmed program traces with fullgraph (no graph breaks)."""
    monkeypatch.setenv("TPU_SPEC_VERIFY_GLUE_TRIM", "1")
    torch._dynamo.reset()
    args = _inputs(seed=1)
    counter = torch.tensor(11, dtype=torch.int32)
    fn = torch.compile(
        rs._random_rejection_sample_keyed_impl,
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )
    draft, tl, bl, nd, seg, grp, k, temps, top_k, top_p = args
    got = fn(
        draft,
        tl,
        bl,
        nd,
        seg,
        grp,
        k,
        temps,
        top_k,
        top_p,
        counter,
        None,
        False,
        0,
        True,
        True,
    )[0]
    monkeypatch.setenv("TPU_SPEC_VERIFY_GLUE_TRIM", "0")
    assert torch.equal(got, _keyed(args, counter))
    torch._dynamo.reset()
