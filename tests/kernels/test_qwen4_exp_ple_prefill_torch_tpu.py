# SPDX-License-Identifier: Apache-2.0
"""The PLE prefill gate op against the served torch code, both compiled by torch_tpu.

The stock side is the upstream ``GroupedGemmaRMSNorm`` modules and the lines of
``Qwen4ExpPLELayer.gated_values`` (models/vllm/qwen4_exp/ple.py), compiled with
the TPU backend as the engine compiles them; the other side is the op
``build_prefill_gate_op`` registers. Prints the share of (token, stream) rows
that differ and the largest difference in bf16 steps (PLEPF-TORCH line).
"""

import json
import math

import numpy as np
import pytest
import torch

TPU = pytest.mark.tpu_test
HC, H, EPS = 4, 2560, 1e-6


def _steps(a, b):
    def ordered(t):
        s = t.view(torch.int16).numpy().astype(np.int32) & 0xFFFF
        return np.where(s & 0x8000, 0x8000 - (s & 0x7FFF), 0x8000 + s)

    return np.abs(ordered(a) - ordered(b))


@TPU
@pytest.mark.parametrize("tokens", [6400])
def test_prefill_gate_op_matches_served_torch_code(tokens):
    from torch_tpu._internal import compile as tpu_compile
    from torch_tpu._internal import sync
    from vllm.models.qwen4_exp.common.hyperconnection import GroupedGemmaRMSNorm
    from vllm_torchtpu.kernels.qwen4_exp.ple_prefill import gate_tile

    from vllm_torchtpu.layers.adapter.custom_ops.ple_op import build_prefill_gate_op

    generator = torch.Generator(device="cpu").manual_seed(7)
    hidden = torch.randn(tokens, HC * H, generator=generator).bfloat16()
    key = (torch.randn(tokens, HC * H, generator=generator) * 3).bfloat16()
    value = torch.randn(tokens, H, generator=generator).bfloat16()
    weights = (torch.randn(3, HC * H, generator=generator) * 0.1).bfloat16()
    norms = []
    for w in weights:
        norm = GroupedGemmaRMSNorm(HC * H, EPS, H, torch.bfloat16)
        norm.weight.data.copy_(w)
        norms.append(norm.to("tpu"))

    def stock(hidden, key, value):
        streams = (HC, H)
        k = norms[1](key).unflatten(-1, streams)
        q = norms[0](hidden).unflatten(-1, streams)
        dot = (k * q).float().sum(dim=-1, keepdim=True).to(k.dtype)
        gate = dot / math.sqrt(H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        return gated, norms[2](gated)

    op = build_prefill_gate_op(EPS, gate_tile(tokens, HC * H, H))
    backend = tpu_compile.TpuBackend()
    run_stock = torch.compile(stock, backend=backend, fullgraph=True, dynamic=False)
    run_op = torch.compile(op, backend=backend, fullgraph=True, dynamic=False)
    args = [t.to("tpu") for t in (hidden, key, value)]
    want = run_stock(*args)
    got = run_op(*args, weights.to("tpu"))
    sync.synchronize([*want, *got], wait=True)
    rec = {"tokens": tokens}
    for name, g, w in zip(("gated", "normed"), got, want):
        steps = _steps(g.cpu(), w.cpu()).reshape(tokens, HC, H)
        rec[name] = {
            "elements_differing": round(float(np.mean(steps > 0)), 5),
            "rows_differing": round(float(np.mean(steps.max(-1) > 0)), 5),
            "max_steps": int(steps.max()),
        }
    print("PLEPF-TORCH " + json.dumps(rec), flush=True)
    # Measured on tpu7x (torch_tpu 0.2.0, libtpu 0.0.50): gated 8e-5 of rows,
    # normed 1.3% of rows and 3e-5 of elements, at most 2 bf16 steps.
    assert rec["gated"]["rows_differing"] < 0.01 and rec["gated"]["max_steps"] <= 2
    assert rec["normed"]["elements_differing"] < 0.001
    assert rec["normed"]["max_steps"] <= 2
