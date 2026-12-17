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
"""q38 W0: the engine's tensors by checkpoint name for the weight packer
(runner/w0_weights.py): fused members by the module's partition sizes,
flipped dense weights read back, FP8 weights dequantized by their blocks,
other ranks gathered, and the QSA fold's member order against the engine's
own group q rows."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.runner import w0_weights as ww

H = 6


class _Linear(nn.Module):
    """A linear module as the engine holds it after load: ``weight`` in
    checkpoint [n_out, n_in] or flipped to [n_in, n_out]."""

    def __init__(self, w, *, flip=False, sizes=None, scale=None, block=None):
        super().__init__()
        self.quant_method = object()
        self.weight = nn.Parameter(w.T.contiguous() if flip else w, requires_grad=False)
        if flip:
            setattr(self, WEIGHT_FLIPPED_ATTR, True)
        if sizes is not None:
            self.output_partition_sizes = sizes
        if scale is not None:
            self.weight_scale = nn.Parameter(scale, requires_grad=False)
            self.weight_block_size = block


def _model(rank=0, fp8=False):
    g = torch.Generator().manual_seed(rank)
    m = nn.Module()
    m.model = nn.Module()
    layer = nn.Module()
    m.model.layers = nn.ModuleList([layer])
    qkvz = torch.randn(4 + 4 + 2 + 3, H, generator=g)
    layer.linear_attn = nn.Module()
    layer.linear_attn.in_proj_qkvz = _Linear(qkvz, sizes=[4, 4, 2, 3])
    layer.linear_attn.in_proj_ba = _Linear(
        torch.randn(4, H, generator=g), flip=True, sizes=[2, 2]
    )
    layer.linear_attn.A_log = nn.Parameter(torch.randn(3, generator=g))
    out = torch.randn(H, 5, generator=g)
    if fp8:
        scale = torch.rand(3, 2, generator=g) + 0.5
        layer.linear_attn.out_proj = _Linear(
            out.to(torch.float8_e4m3fn), flip=True, scale=scale, block=(2, 3)
        )
    else:
        layer.linear_attn.out_proj = _Linear(out, flip=True)
    layer.mlp = nn.Module()
    layer.mlp.shared_expert = nn.Module()
    layer.mlp.shared_expert.gate_up_proj = _Linear(
        torch.randn(8, H, generator=g), flip=True, sizes=[4, 4]
    )
    return m, qkvz, out


def test_fused_members_by_partition_sizes():
    m, qkvz, _ = _model()
    t = ww.EngineTensors(m)
    p = "model.layers.0.linear_attn."
    assert np.array_equal(t.get(p + "in_proj_qkv.weight", 0), qkvz[:10].numpy())
    assert np.array_equal(t.get(p + "in_proj_z.weight", 0), qkvz[10:].numpy())
    ba = m.model.layers[0].linear_attn.in_proj_ba.weight.T
    assert np.array_equal(t.get(p + "in_proj_b.weight", 0), ba[:2].numpy())
    assert np.array_equal(t.get(p + "in_proj_a.weight", 0), ba[2:].numpy())
    gu = m.model.layers[0].mlp.shared_expert.gate_up_proj.weight.T
    s = "model.layers.0.mlp.shared_expert."
    assert np.array_equal(t.get(s + "gate_proj.weight", 0), gu[:4].numpy())
    assert np.array_equal(t.get(s + "up_proj.weight", 0), gu[4:].numpy())
    assert t.counts["fused"] == 6


def test_flipped_dense_read_back_and_plain_parameters():
    m, _, out = _model()
    t = ww.EngineTensors(m)
    got = t.get("model.layers.0.linear_attn.out_proj.weight", 0)
    assert got.shape == (H, 5) and np.array_equal(got, out.numpy())
    a = t.get("model.layers.0.linear_attn.A_log", 0)
    assert np.array_equal(a, m.model.layers[0].linear_attn.A_log.detach().numpy())
    with pytest.raises(ww.W0WeightError, match="no engine parameter"):
        t.get("model.layers.0.linear_attn.dt_bias", 0)


def test_fp8_dense_dequantized_by_its_blocks():
    m, _, out = _model(fp8=True)
    t = ww.EngineTensors(m)
    got = t.get("model.layers.0.linear_attn.out_proj.weight", 0)
    mod = m.model.layers[0].linear_attn.out_proj
    q = mod.weight.detach().float().T  # [n_out, n_in] of the e4m3 values
    s = mod.weight_scale.detach()
    full = s.repeat_interleave(2, 0)[:H].repeat_interleave(3, 1)[:, :5]
    assert np.allclose(got, (q * full).numpy())
    assert t.counts["dequant"] == 1
    # A scale laid transposed or flat reads the same; one that does not cover
    # the weight fails.
    assert np.allclose(ww.dequant(q, s.T.contiguous(), (2, 3)).numpy(), got)
    assert np.allclose(ww.dequant(q, s.reshape(-1), (2, 3)).numpy(), got)
    with pytest.raises(ww.W0WeightError, match="cover"):
        ww.dequant(q, torch.ones(2, 2), (2, 3))


def test_other_ranks_gathered_once_per_name():
    calls = []
    models = [_model(rank=r)[0] for r in range(4)]

    def gather(a):
        calls.append(a.shape)
        return [
            ww.EngineTensors(mm).local("model.layers.0.linear_attn.out_proj.weight")
            for mm in models
        ]

    tp = SimpleNamespace(rank_in_group=1, world_size=4, cpu_group=None)
    t = ww.EngineTensors(models[1], tp, gather=gather)
    name = "model.layers.0.linear_attn.out_proj.weight"
    for r in (0, 2, 3, 0):
        want = ww.EngineTensors(models[r]).local(name)
        assert np.array_equal(t.get(name, r), want)
    assert len(calls) == 1
    assert np.array_equal(t.get(name, 1), ww.EngineTensors(models[1]).local(name))
    with pytest.raises(ww.W0WeightError, match="outside"):
        t.get(name, 4)
    assert t.members(2) == (1, [0, 1]) and t.info()["gathered_names"] == 1


def _qsa_models(world, dcp, heads=2, hd=3, swap=False):
    """Per-rank QSA layers: q_proj [2 heads hd, H] flipped as the engine holds
    it, and q_proj_group_weight the DCP group's rows in member order (the
    engine loader's ``first = rank // dcp * span``)."""
    g = torch.Generator().manual_seed(7)
    full = torch.randn(world * 2 * heads * hd, H, generator=g)
    span = 2 * heads * hd
    models = []
    for r in range(world):
        m = nn.Module()
        m.model = nn.Module()
        layers = nn.ModuleList([nn.Module() for _ in range(4)])
        m.model.layers = layers
        attn = nn.Module()
        attn.q_proj = _Linear(full[r * span : (r + 1) * span], flip=True)
        first = r // dcp * dcp * span
        group = full[first : first + dcp * span].clone()
        if swap:
            group = torch.cat([group[span : 2 * span], group[:span], group[2 * span :]])
        attn.q_proj_group_weight = group
        layers[3].self_attn = attn
        models.append(m)
    return models


@pytest.mark.parametrize("rank", [0, 3, 5])
def test_member_order_matches_the_engines_group_rows(rank):
    world, dcp = 8, 4
    models = _qsa_models(world, dcp)
    name = "model.layers.3.self_attn.q_proj.weight"

    def gather(a):
        return [ww.EngineTensors(mm).local(name) for mm in models]

    tp = SimpleNamespace(rank_in_group=rank, world_size=world, cpu_group=None)
    t = ww.EngineTensors(models[rank], tp, gather=gather)
    attn = {3: models[rank].model.layers[3].self_attn}
    assert ww.check_members(t, attn, dcp) == 1


def test_member_order_catches_two_members_swapped():
    world, dcp = 8, 4
    models = _qsa_models(world, dcp, swap=True)
    name = "model.layers.3.self_attn.q_proj.weight"

    def gather(a):
        return [ww.EngineTensors(mm).local(name) for mm in models]

    tp = SimpleNamespace(rank_in_group=2, world_size=world, cpu_group=None)
    t = ww.EngineTensors(models[2], tp, gather=gather)
    with pytest.raises(ww.W0WeightError, match="member order"):
        ww.check_members(t, {3: models[2].model.layers[3].self_attn}, dcp)


def _tile(w, tk, tn):
    """Compare's rowstream.tile_operand on numpy (its rule, for the test)."""
    k, n = w.shape
    kb, nb = k // tk, n // tn
    return w.reshape(kb, tk, nb, tn).transpose(2, 0, 1, 3).reshape(nb * kb, tk, tn)


def test_untile_inverts_the_tile_order():
    w = np.arange(8 * 12, dtype=np.float32).reshape(8, 12)
    for tk, tn in ((8, 4), (4, 3), (2, 6)):
        assert np.array_equal(ww.untile(_tile(w, tk, tn), 8), w)


def _run_slabs(w, runs, tk, tn):
    """Compare's DenseC.operand under col_slabs on numpy (its rule, for the
    test): N-block g holds columns ``runs[g]`` padded to tn, as K-slabs of
    tk, K-block inner."""
    k = w.shape[0]
    return np.concatenate(
        [
            np.pad(w[:, c : c + n], ((0, 0), (0, tn - n))).reshape(k // tk, tk, tn)
            for c, n in runs
        ]
    )


def test_raw_columns_reads_each_block_at_its_column_run():
    w = np.arange(8 * 14, dtype=np.float32).reshape(8, 14)
    runs = ((8, 4), (4, 4), (0, 4), (12, 2))
    for tk in (8, 4):
        assert np.array_equal(ww.raw_columns(_run_slabs(w, runs, tk, 4), 8, runs), w)
    in_order = ((0, 4), (4, 4), (8, 4), (12, 2))
    t = _run_slabs(w, in_order, 4, 4)
    assert np.array_equal(ww.raw_columns(t, 8, in_order), ww.untile(t, 8)[:, :14])
    # Control: the same operand read in column order is another matrix.
    assert not np.array_equal(ww.untile(_run_slabs(w, runs, 8, 4), 8)[:, :14], w)
    with pytest.raises(ww.W0WeightError, match="does not hold the column runs"):
        ww.raw_columns(_run_slabs(w, runs, 8, 4)[:3], 8, runs)
    with pytest.raises(ww.W0WeightError, match="does not hold the column runs"):
        ww.raw_columns(_run_slabs(w, runs, 8, 4), 8, ((0, 5), (5, 4), (9, 4), (13, 1)))


HEADS, HD, HW = 2, 4, 8


def _win_columns(p, world=4):
    """Compare's qsa_win_columns layout for a kind without index heads (its
    rule, for the test): q, g, k, v, then member s's gates for s != p."""
    out = [
        ("q", 0, HW, ("q_proj", "own", "query")),
        ("g", HW, HW, ("q_proj", "own", "gate")),
        ("k", 2 * HW, HD, ("k_proj", "own", "kv head")),
        ("v", 2 * HW + HD, HD, ("v_proj", "own", "kv head")),
    ]
    go0 = 2 * HW + 2 * HD
    for s in range(world):
        if s != p:
            out.append(
                (f"gate{s}", go0 + (s - (s > p)) * HW, HW, ("q_proj", s, "gate"))
            )
    return out


def _qsa_engine(rank, world=4, dcp=4):
    """One QSA layer per rank: q_proj [2 heads hd, H] (a head's query then
    gate), k_proj, v_proj, and q_proj_group_weight (the group's q rows)."""
    g = torch.Generator().manual_seed(3)
    q_all = torch.randn(world * 2 * HW, H, generator=g).to(torch.bfloat16).float()
    k = torch.randn(HD, H, generator=g).to(torch.bfloat16).float()
    v = torch.randn(HD, H, generator=g).to(torch.bfloat16).float()
    m = nn.Module()
    m.model = nn.Module()
    m.model.layers = nn.ModuleList([nn.Module() for _ in range(4)])
    attn = nn.Module()
    span = 2 * HW
    attn.q_proj = _Linear(q_all[rank * span : (rank + 1) * span], flip=True)
    attn.k_proj = _Linear(k, flip=True)
    attn.v_proj = _Linear(v, flip=True)
    first = rank // dcp * dcp * span
    attn.q_proj_group_weight = q_all[first : first + dcp * span].clone()
    m.model.layers[3].self_attn = attn
    return m, q_all, k, v


def _packed_win(rank, q_all, k, v, swap=None):
    """The raw win of the rank as the fold lays it, tiled: own q, g, k, v,
    then each other member's gates in member order (two members' gate blocks
    exchanged with ``swap``)."""
    span = 2 * HW
    gates = [
        q_all[s * span : (s + 1) * span].reshape(HEADS, 2, HD, H)[:, 1].reshape(HW, H)
        for s in range(4)
    ]
    own = q_all[rank * span : (rank + 1) * span].reshape(HEADS, 2, HD, H)
    members = [s for s in range(4) if s != rank]
    if swap:
        i, j = (members.index(x) for x in swap)
        members[i], members[j] = members[j], members[i]
    cols = [own[:, 0].reshape(HW, H), own[:, 1].reshape(HW, H), k, v]
    cols += [gates[s] for s in members]
    raw = torch.cat(cols, 0).T.numpy()  # [H, N]
    return _tile(raw, H, 8)


@pytest.mark.parametrize("rank", [0, 2])
def test_win_gate_columns_match_the_engines_rows(rank):
    m, q_all, k, v = _qsa_engine(rank)
    tp = SimpleNamespace(rank_in_group=rank, world_size=4, cpu_group=None)
    t = ww.EngineTensors(m, tp, gather=lambda a: None)
    attn = m.model.layers[3].self_attn
    rows = ww.win_sources(t, attn, 3, [0, 1, 2, 3], HEADS, HD)
    win = _packed_win(rank, q_all, k, v)
    assert ww.check_win_columns(win, _win_columns(rank), rows, H, 3) == 7


def test_win_gate_columns_catch_two_members_swapped():
    m, q_all, k, v = _qsa_engine(0)
    tp = SimpleNamespace(rank_in_group=0, world_size=4, cpu_group=None)
    t = ww.EngineTensors(m, tp, gather=lambda a: None)
    rows = ww.win_sources(t, m.model.layers[3].self_attn, 3, [0, 1, 2, 3], HEADS, HD)
    win = _packed_win(0, q_all, k, v, swap=(1, 3))
    with pytest.raises(ww.W0WeightError, match=r"gate1, from \('q_proj', 1, 'gate'\)"):
        ww.check_win_columns(win, _win_columns(0), rows, H, 3)
