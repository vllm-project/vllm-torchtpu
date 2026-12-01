# SPDX-License-Identifier: Apache-2.0
"""Kernel A wiring: its Python-side bookkeeping must trace under Dynamo fullgraph.

A logger call inside the traced decoder forward broke warmup on TPU (Dynamo:
"logging.Logger method not supported"); this guards that class of bug.
"""
import torch

from vllm_torchtpu.models.minimax_m3 import mega_moe


def test_note_use_traces_fullgraph_with_dynamic_size():
    mega_moe._TRACED.clear()

    def f(x):
        mega_moe._note_use(x)
        return x * 2

    g = torch.compile(f, backend="eager", fullgraph=True, dynamic=True)
    for t in (4, 8, 16):
        out = g(torch.ones(t, 8))
        assert out.shape == (t, 8)
    # Nothing was recorded while compiled; an eager call records its size.
    assert not mega_moe._TRACED
    mega_moe._note_use(torch.ones(8, 8))
    assert mega_moe._TRACED == {8}
