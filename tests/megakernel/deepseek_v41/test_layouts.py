# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP8-layout numerics (rank-local row maxima, BF16 wires) and the mesh form."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from vllm_torchtpu.megakernel.deepseek_v41.kernels import caches, numerics
from vllm_torchtpu.megakernel.deepseek_v41.kernels import weights as weight_formats

from . import dummy_checkpoint
from .references import step as reference

pytestmark = pytest.mark.cpu_test


def _np(array):
    return np.asarray(array.astype(jnp.float32))


def _x(cfg, seed, width=None):
    shape = (6, width or cfg.hidden)
    return numerics.bf16(jax.random.normal(jax.random.PRNGKey(seed), shape) * 0.3)


def test_rank_partials_are_what_each_rank_computes(cfg, stock):
    """The layout partials equal each rank's products on its own shard."""
    p, e = "layers.11.ffn.", 5
    x = _x(cfg, 0)
    hidden = numerics.swiglu_bf16(
        *jnp.split(
            numerics.fp8_linear(
                x,
                stock[p + "shared_experts.gate_up.weight"],
                stock[p + "shared_experts.gate_up.weight_scale"],
            ),
            2,
            axis=-1,
        ),
        cfg.swiglu_limit,
    )
    shared = numerics.fp8_linear_ranks(
        hidden,
        stock[p + "shared_experts.down.weight"],
        stock[p + "shared_experts.down.weight_scale"],
        cfg.layout.ranks,
    )
    names = [
        f"{p}experts.{n}"
        for n in ("w13.weight", "w13.weight_scale", "w2.weight", "w2.weight_scale")
    ]
    routed = reference.routed_expert_ranks(cfg, x, *(stock[n][e] for n in names))
    columns, inter = cfg.layout.expert_columns, cfg.expert_hidden
    full_hidden = reference._expert_hidden(
        cfg, x, stock[names[0]][e], stock[names[1]][e]
    )
    for rank in range(cfg.layout.ranks):
        local = weight_formats.shard(
            {k: v for k, v in stock.items() if k.startswith(p)}, cfg, rank, "etp"
        )
        width = cfg.layout.shared_columns
        piece = hidden[:, rank * width : (rank + 1) * width]
        expected = numerics.fp8_linear_ranks(
            piece,
            local[p + "shared_experts.down.weight"],
            stock[p + "shared_experts.down.weight_scale"],
            1,
        )[0]
        assert np.array_equal(_np(shared[rank]), _np(expected))
        start, stop = rank * columns, min((rank + 1) * columns, inter)
        if start >= stop:
            assert not np.any(_np(routed[rank]))
            continue
        hq, mid_scale = numerics.rowquant_fp8(full_hidden[:, start:stop])
        first, _ = weight_formats.etp_w2_blocks(cfg, rank)
        w2 = local[names[2]][e][: stop - start]
        scale = local[names[3]][e]
        total = None
        for b in range(start // cfg.w2_block, -(-stop // cfg.w2_block)):
            lo, hi = max(start, b * cfg.w2_block), min(stop, (b + 1) * cfg.w2_block)
            part = (
                jnp.einsum(
                    "tk,kn->tn",
                    hq[:, lo - start : hi - start].astype(jnp.bfloat16),
                    w2[lo - start : hi - start].astype(jnp.bfloat16),
                    preferred_element_type=jnp.float32,
                )
                * scale[b - first]
            )
            total = part if total is None else total + part
        assert np.array_equal(_np(routed[rank]), _np(total * mid_scale))


@pytest.mark.parametrize("layout", ["ep", "etp"])
def test_layouts_stay_close_to_stock(cfg, stock, layout):
    x = _x(cfg, 1)
    stock_y, _, _ = reference.moe(cfg, stock, "layers.12.ffn.", x, None)
    layout_y, _, _ = reference.moe(cfg, stock, "layers.12.ffn.", x, layout)
    error = np.linalg.norm(_np(layout_y) - _np(stock_y)) / np.linalg.norm(_np(stock_y))
    # Two FP8 row quantizations of the same intermediate differ by a few percent.
    assert 0 < error < 6e-2


def test_mesh_form_changes_no_value(cfg, rope, token_map):
    devices = jax.devices()
    count = max(d for d in range(1, 9) if cfg.experts % d == 0 and len(devices) >= d)
    mesh = Mesh(np.array(devices[:count]), ("ranks",))
    placed = dummy_checkpoint.dummy_stock_weights(cfg, seed=4, mesh=mesh)
    context = caches.build_context(cfg, placed, rope, [9, 300], seed=2, rows=1)
    step = reference.StepInput(
        jnp.asarray([[3], [4]], jnp.int32),
        context.positions,
        context.history,
        context.tables,
    )
    plain = jax.jit(functools.partial(reference.reference_step, cfg))(
        placed, rope, token_map, context.caches, step
    )
    meshed = reference.make_step(cfg, mesh)(
        placed, rope, token_map, context.caches, step
    )
    assert np.array_equal(np.asarray(plain.logits), np.asarray(meshed.logits))
    assert np.array_equal(np.asarray(plain.tokens), np.asarray(meshed.tokens))


def test_dummy_stock_weights_match_the_conversion(cfg, stock):
    dummy = dummy_checkpoint.dummy_stock_weights(cfg, seed=0)
    assert set(dummy) == set(stock)
    for name, value in stock.items():
        if ".engram.embed." in name:
            assert dummy[name].shape[0] >= value.shape[0]
            assert dummy[name].shape[1:] == value.shape[1:]
        else:
            assert dummy[name].shape == value.shape, name
        assert dummy[name].dtype == value.dtype, name
    w13 = _np(dummy["layers.0.ffn.experts.w13.weight"])
    inter, padded = cfg.expert_hidden, cfg.expert_padded
    assert not np.any(w13[..., inter:padded]) and np.any(w13[..., :inter])
