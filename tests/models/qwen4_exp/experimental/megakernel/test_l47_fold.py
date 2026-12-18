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
"""Tests for VLLM_TPU_MK_L47_FOLD (L1-L47F layer-47 fold with MTP sink export)."""

from __future__ import annotations

import dataclasses
import types

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import qwen38
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
    qwen38_l47fold as l47fold,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
    qsa_full_l47f as l47f,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
    qsa_full_twin as twin,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.spec import (
    wholestep_spec,
)

_TILES = Tiles(bank=1 << 20, nbd=10, nbe=8, ebank=512 << 10, vmem_mib=64)
G4 = dataclasses.replace(qwen38.TINY, NH=24, NKV=1)

SERVED = dict(
    max_groups=1024,
    pages_per_seq=64,
    carrier="bf16",
    chunk_pages=8,
    n_layers=2,
    hbm_tables=True,
    per_request_scores=True,
    bounded_chunks=True,
    shard_index=True,
    union_attn=True,
    loop_requests=True,
    dcp=4,
    union_bounded=True,
    union_lean=True,
    slot_batch=True,
    radix_bits=2,
    union_qsplit=1,
    table_prefetch=True,
    qx_early=True,
    select_owned=1,
)


def _qsa_block(indexed: dict, *, L: int = 5, R: int = 8):
    spec = wholestep_spec(
        G4, R, L=L, first="qsa", qsa=dict(budget=64), step=True, indexed=indexed
    )
    return spec.layer_type.slots[0].branches[0].inner


def test_l47_fold_env_default_off_and_hashed(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_MK_L47_FOLD", raising=False)
    assert envs.VLLM_TPU_MK_L47_FOLD is False
    assert "VLLM_TPU_MK_L47_FOLD" in envs.compile_key_factors()["mk_env"]
    assert l47fold.l47f_options(45, 4) == {}
    monkeypatch.setenv("VLLM_TPU_MK_L47_FOLD", "1")
    assert envs.VLLM_TPU_MK_L47_FOLD is True
    assert l47fold.l47f_options(45, 4) == {"l47_sink": True}
    with pytest.raises(AssertionError, match="end on layer 47"):
        l47fold.l47f_options(44, 4)


def test_block_layers_counts_partial_last_cycle():
    sp44 = types.SimpleNamespace(
        L=44, period=4, branch_counts=(1, 3), module_branch_idx={"qsa": 0, "gdn": 1}
    )
    sp45 = types.SimpleNamespace(
        L=45, period=4, branch_counts=(1, 3), module_branch_idx={"qsa": 0, "gdn": 1}
    )
    assert l47f.block_layers(sp44, "qsa") == 11
    assert l47f.block_layers(sp44, "gdn") == 33
    assert l47f.block_layers(sp45, "qsa") == 12
    assert l47f.block_layers(sp45, "gdn") == 33


def test_l47_sink_block_routing_and_twin_composition():
    # Flag off: unchanged block class and no SINK_IDS output.
    off_blk = _qsa_block(SERVED)
    assert not getattr(off_blk, "l47_sink", False)
    ex16 = ExecSpec(R=8, B=16, T=4, ctx=128, interpret=True, tiles=_TILES)
    ex64 = ExecSpec(R=8, B=64, T=4, ctx=128, interpret=True, tiles=_TILES)
    assert all(d.name != l47f.SINK_IDS for d in off_blk.outputs(G4.inner(8, 5), ex64))

    # Lean + IDX + QX + select_owned + l47_sink.
    on_blk = _qsa_block(dict(SERVED, l47_sink=True))
    assert type(on_blk) is l47f.QSAFullStepGroupL47FIdxQxBlock
    assert on_blk.l47_sink is True
    assert on_blk.select_owned == 1
    assert on_blk.qx_early is True
    outs64 = {d.name: d for d in on_blk.outputs(G4.inner(8, 5), ex64)}
    assert outs64[l47f.SINK_IDS].shape == (8, 1, 64)
    assert outs64[l47f.SINK_IDS].per_layer is False
    scr_names = {s.name for s in on_blk.scratch(G4.inner(8, 5), ex64, None)}
    assert {"qs_row", "qs_sem"} <= scr_names

    # Twin + QX + select_owned + l47_sink: at B=16 (4 <= R/2 reqs) each twin exports
    # T/2 = 2 rows; at B=64 (16 > R/2 reqs) twin is inert and exports npr * T = 8 rows.
    tw_blk = _qsa_block(dict(SERVED, twin_split=1, l47_sink=True))
    assert type(tw_blk) is twin.QSAFullStepGroupL47FTwinQxBlock
    assert tw_blk.l47_sink is True
    assert tw_blk.sink_rows(ex16) == 2
    assert tw_blk.sink_rows(ex64) == 8

    # Non-lean block refuses l47_sink.
    plain = {
        k: v
        for k, v in SERVED.items()
        if k
        not in (
            "union_bounded",
            "union_lean",
            "slot_batch",
            "radix_bits",
            "union_qsplit",
            "table_prefetch",
            "qx_early",
            "select_owned",
        )
    }
    with pytest.raises(ValueError, match="D08 S1 lean block"):
        _qsa_block(dict(plain, l47_sink=True))


def test_sink_rows_matches_stock_selected_tokens():
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.qsa_rpa import (
        selected_tokens,
    )

    B, budget, ratio = 8, 4, 4
    assert l47fold.sink_width(budget, ratio) == 19
    # Two requests of 4 verify tokens each: prior context lengths 18 and 6.
    starts = jnp.array([0, 4, 8], dtype=jnp.int32)
    context = jnp.array([18, 6], dtype=jnp.int32)
    # Row lengths: req0 -> [19, 20, 21, 22], req1 -> [7, 8, 9, 10].
    ids = jnp.array(
        [
            [0, 1, 2, 3],
            [0, 2, 3, 4],
            [1, 2, 3, 4],
            [0, 1, 3, 4],
            [0, 9, 9, 9],  # len=7 -> 1 group (slot 0 only; trailing 9s masked to -1)
            [0, 1, 9, 9],  # len=8 -> 2 groups
            [0, 1, 9, 9],  # len=9 -> 2 groups + 1 partial token
            [0, 1, 9, 9],  # len=10 -> 2 groups + 2 partial tokens
        ],
        dtype=jnp.int32,
    )
    got = np.asarray(l47fold.sink_rows(ids, starts, context, B=B, budget=budget))
    expected_lengths = jnp.array([19, 20, 21, 22, 7, 8, 9, 10], dtype=jnp.int32)
    counts = jnp.minimum(expected_lengths // ratio, budget)
    expected_blocks = jnp.where(
        jnp.arange(budget)[None, :] < counts[:, None], ids, -1
    )
    ref = np.asarray(
        selected_tokens(expected_blocks, expected_lengths, budget * ratio, ratio)
    )
    np.testing.assert_array_equal(got, ref)


def test_wrap_call_operand_tail_indexing():
    import jax
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()[:1]), ("tp",))
    B, budget, n_att, dcp = 8, 4, 12, 4
    starts = jnp.array([0, 4, 8], dtype=jnp.int32)
    context = jnp.array([18, 6], dtype=jnp.int32)
    ids = jnp.zeros((B, 1, budget), dtype=jnp.int32)
    tp = P("tp")

    def fake_call(*args):
        return (jnp.zeros((B, 4)), jnp.zeros((2,)), ids)

    wrapped, _, out_specs, _ = l47fold.wrap_call(
        fake_call,
        (),
        (tp, tp, tp),
        (1,),
        mesh=mesh,
        B=B,
        n_att=n_att,
        dcp=dcp,
        gather=False,
        budget=budget,
    )
    assert out_specs == (tp, tp, tp)
    # Tail layout: positions, starts, context, trig, 2*n_att norms, dcp_rank.
    tail = (
        [jnp.zeros(B, jnp.int32), starts, context, jnp.zeros(1)]
        + [jnp.zeros(1)] * (2 * n_att)
        + [jnp.zeros(1, jnp.int32)]
    )
    _, _, sel = wrapped(jnp.zeros((B, 4)), *tail)
    ref = l47fold.sink_rows(ids[:, 0, :], starts, context, B=B, budget=budget)
    np.testing.assert_array_equal(np.asarray(sel), np.asarray(ref))


def test_write_sink_updates_and_pads(monkeypatch):
    writes = []
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen4_exp.experimental.ops.rows_update_op.update_rows_",
        lambda sink, vals: writes.append((sink, vals)),
    )
    no_sink = types.SimpleNamespace()
    assert l47fold.write_sink(no_sink, torch.zeros((4, 19), dtype=torch.int32)) is False

    # Same width (HXG_SINK_LAYOUT off): no padding.
    sink19 = torch.zeros((8, 19), dtype=torch.int32)
    attn = types.SimpleNamespace(_selection_sink=sink19)
    sel = torch.arange(4 * 19, dtype=torch.int32).reshape(4, 19)
    assert l47fold.write_sink(attn, sel) is True
    assert len(writes) == 1 and writes[0][0] is sink19
    assert torch.equal(writes[0][1], sel)

    # Widened sink (HXG_SINK_LAYOUT=1): padded with -1 to sink width.
    monkeypatch.setenv("VLLM_TPU_HXG_SINK_LAYOUT", "1")
    sink32 = torch.zeros((8, 32), dtype=torch.int32)
    attn2 = types.SimpleNamespace(_selection_sink=sink32)
    assert l47fold.write_sink(attn2, sel) is True
    assert writes[1][1].shape == (4, 32)
    assert torch.equal(writes[1][1][:, :19], sel)
    assert torch.all(writes[1][1][:, 19:] == -1)
