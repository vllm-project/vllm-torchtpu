# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1's stock weights: the program takes the stock model's arrays
by name per layer, only in the per-rank layout it reads, and the program
refuses a stock MoE path other than gmm, whose expert layout it reads."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_torchtpu.megakernel.deepseek_v41 import program, stock_weights

pytestmark = pytest.mark.cpu_test

TP = 8
TEXT = SimpleNamespace(
    hidden_size=1024,
    num_attention_heads=16,
    head_dim=64,
    q_lora_rank=128,
    o_groups=8,
    o_lora_rank=64,
    n_routed_experts=16,
    moe_intermediate_size=384,  # padded to 512
    vocab_size=1000,
)


def _module(arrays):
    """A module tree holding ``arrays`` (meta tensors) at their dotted names."""
    root = nn.Module()
    for name, (shape, dtype) in arrays.items():
        *path, leaf = name.split(".")
        node = root
        for part in path:
            if not hasattr(node, part):
                node.add_module(part, nn.Module())
            node = getattr(node, part)
        node.register_parameter(
            leaf,
            nn.Parameter(torch.empty(shape, dtype=dtype, device="meta"), False),
        )
    return root


def _model(layers=2, **changed):
    layout = stock_weights.layer_layout(TEXT, TP)
    language = _module(stock_weights.top_layout(TEXT, TP))
    language.model.layers = nn.ModuleList(
        _module({**layout, **(changed if index == 1 else {})})
        for index in range(layers)
    )
    return language


def test_collect_takes_each_layers_arrays_by_relative_name():
    model = _model()
    weights = stock_weights.collect(model, TEXT, TP)
    assert len(weights.layers) == 2
    w13 = weights.layers[1]["ffn.experts.routed_experts.w13_weight"]
    assert w13 is model.model.layers[1].ffn.experts.routed_experts.w13_weight
    assert tuple(w13.shape) == (2, 512, 1024) and w13.dtype == torch.uint8
    assert tuple(weights.layers[0]["attn.wq_b.weight"].shape) == (128, 128)
    assert set(weights.top) == {"model.embed_tokens.weight", "lm_head.weight"}
    assert tuple(weights.top["lm_head.weight"].shape) == (125, 1024)


def test_collect_refuses_another_expert_layout():
    # The fused EP form: FP4 pairs along the output columns.
    fused = {
        "ffn.experts.routed_experts.w13_weight": (
            (2, 1024, 512),
            torch.float4_e2m1fn_x2,
        )
    }
    with pytest.raises(NotImplementedError, match=r"layers\.1\.ffn\.experts"):
        stock_weights.collect(_model(**fused), TEXT, TP)


def test_collect_refuses_a_missing_array():
    model = _model()
    del model.model.layers[0].attn.wo_b.weight_scale
    with pytest.raises(NotImplementedError, match=r"layers\.0\.attn\.wo_b.*missing"):
        stock_weights.collect(model, TEXT, TP)


@pytest.mark.parametrize("moe", ["fused_ep_w4a8", "gmm"])
def test_the_program_runs_beside_the_gmm_stock_moe_only(moe):
    config = SimpleNamespace(additional_config={"deepseek_v41": {"moe": moe}})
    if moe == "gmm":
        program.check_stock_moe(config)
    else:
        with pytest.raises(NotImplementedError, match='"moe": "gmm"'):
            program.check_stock_moe(config)


def test_release_empties_what_the_program_does_not_read():
    tied = torch.nn.Parameter(torch.ones(8, device="meta"), requires_grad=False)
    model = torch.nn.Module()
    model.inner = torch.nn.Module()
    model.inner.weight, model.tied = tied, tied
    model.inner.register_buffer("table", torch.ones(4, 2, device="meta"))
    model.inner.derived = torch.ones(16, device="meta")
    model.experts = torch.nn.Parameter(torch.ones(6, device="meta"))
    model.host = torch.ones(5)
    released = stock_weights.release([model], [model.experts])
    assert released >= 4 * (8 + 8 + 16)
    assert tied.numel() == model.inner.weight.numel() == 0
    assert model.inner.table.numel() == model.inner.derived.numel() == 0
    assert model.experts.numel() == 6 and model.host.numel() == 5
