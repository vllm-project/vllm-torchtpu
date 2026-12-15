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
"""Tests for the TPU-traceable DFlash2 drafter layers.

The references restate upstream's Triton kernels (vLLM v0.34.0
``vllm/model_executor/models/qwen3_dflash2.py``) one row or one program at a
time, with the kernels' rounding points. Every case runs through one table: on
CPU against its reference (eager and compiled), on TPU against CPU.
"""

import functools

import pytest
import torch
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.models import qwen3_dflash2 as upstream_dflash2

from vllm_torchtpu.spec_decode.dflash2_layers import (
    CandidateSelector,
    DFlashGroupedConv,
    grouped_conv,
    score_edges,
)

BF16, FP32 = torch.bfloat16, torch.float32
CHANNELS, NUM_REQS, VOCAB, RANK, TOP_K, STEPS = 64, 3, 1000, 256, 16, 4
CONV_KW = dict(hidden_size=CHANNELS, taps=2, group_size=16, block_size=8)
SEL_KW = dict(hidden_size=CHANNELS, vocab_size=VOCAB, rank=RANK, top_k=TOP_K)


def _randn(gen, *shape, dtype=BF16, scale=1.0):
    return (torch.randn(*shape, generator=gen) * scale).to(dtype)


def _randomize_(module, gen):
    for param in module.parameters():
        param.copy_(_randn(gen, *param.shape, dtype=param.dtype, scale=0.1))
    return module


def _signature(module):
    return {
        k: (v.shape, v.dtype, v.requires_grad) for k, v in module.named_parameters()
    }


def _ref_grouped_conv(x, delta, base, block_size, group_size):
    """``_dflash2_grouped_conv_kernel``, one row at a time."""
    groups = torch.arange(x.shape[1]) // group_size
    out = torch.empty(x.shape)
    for row in range(x.shape[0]):
        acc = (base[0].float() + delta[row, 0, groups].float()) * x[row].float()
        for tap in range(1, base.shape[0]):
            if row % block_size >= tap:
                coeff = base[tap].float() + delta[row, tap, groups].float()
                acc = acc + coeff * x[row - tap].float()
        out[row] = acc
    return out.to(x.dtype)


def _ref_score_edges(pred_table, succ_table, candidate_ids, unary, hidden, anchors):
    """``_dflash2_score_edges_kernel``, one (request, step) matmul at a time."""
    num_reqs, steps, top_k = candidate_ids.shape
    out = torch.empty(num_reqs, steps, top_k, top_k)
    for r in range(num_reqs):
        anchor = min(max(0, int(anchors[r])), pred_table.shape[0] - 1)
        for s in range(steps):
            pred_ids = [anchor] * top_k if s == 0 else candidate_ids[r, s - 1].tolist()
            weighted = pred_table[pred_ids].float() * hidden[r, s].float()
            weighted = weighted.to(succ_table.dtype).float()
            edges = weighted @ succ_table[candidate_ids[r, s]].float().T
            out[r, s] = unary[r, s].float()[None, :] + edges
    return out


def _conv_inputs(gen, block_size, taps, group_size, rows=None):
    if rows is None:
        rows = NUM_REQS * block_size
    return (
        _randn(gen, rows, CHANNELS),
        _randn(gen, rows, taps, CHANNELS // group_size),
        _randn(gen, taps, CHANNELS),
    )


def _edges_inputs(gen, steps=STEPS, hidden=BF16, table=BF16, ids=torch.int64):
    # Strided like the proposer's input_ids[::block_size]; two clamped anchors.
    anchors = torch.randint(VOCAB, (2 * NUM_REQS,), generator=gen, dtype=ids)[::2]
    anchors[0], anchors[-1] = -3, VOCAB + 17
    return (
        _randn(gen, VOCAB, RANK, dtype=table),
        _randn(gen, VOCAB, RANK, dtype=table),
        torch.randint(VOCAB, (NUM_REQS, steps, TOP_K), generator=gen, dtype=ids),
        _randn(gen, NUM_REQS, steps, TOP_K, dtype=FP32, scale=5.0),
        _randn(gen, NUM_REQS, steps, RANK, dtype=hidden),
        anchors,
    )


# Each builder returns (fn, args, reference output).
def _conv_case(block_size, taps, group_size, rows=None):
    def build(gen):
        args = _conv_inputs(gen, block_size, taps, group_size, rows)
        fn = functools.partial(
            grouped_conv, block_size=block_size, group_size=group_size
        )
        return fn, args, _ref_grouped_conv(*args, block_size, group_size)

    return build


def _edges_case(**dtypes):
    def build(gen):
        args = _edges_inputs(gen, **dtypes)
        return score_edges, args, _ref_score_edges(*args)

    return build


def _conv_roundtrip(conv, x):
    return conv.finish(*conv.prepare(x))


def _small_ints(gen, *shape):
    """Values in {-1, 0, 1}: a projection of them is exact in any sum order, so
    module cases match on TPU as tightly as the ops they wrap."""
    return torch.randint(-1, 2, shape, generator=gen).to(BF16)


def _conv_module_case(gen):
    conv = _randomize_(DFlashGroupedConv(**CONV_KW, params_dtype=BF16, prefix="c"), gen)
    conv.kernel_projection.weight.copy_(
        _small_ints(gen, *conv.kernel_projection.weight.shape)
    )
    x = _small_ints(gen, NUM_REQS * conv.block_size, CHANNELS)
    coeff = conv.kernel_projection(x).view(x.shape[0], 2, conv.taps, conv.num_groups)
    ref = functools.partial(
        _ref_grouped_conv, block_size=conv.block_size, group_size=conv.group_size
    )
    prepared = ref(x, coeff[:, 0], conv.base_kernel[0])
    return _conv_roundtrip, (conv, x), ref(prepared, coeff[:, 1], conv.base_kernel[1])


def _selector_module_case(gen):
    no_compile = CompilationConfig(mode=CompilationMode.NONE)
    with set_current_vllm_config(
        VllmConfig(device_config=DeviceConfig("cpu"), compilation_config=no_compile)
    ):
        sel = _randomize_(
            CandidateSelector(**SEL_KW, params_dtype=BF16, prefix="s"), gen
        )
    sel.hidden_projection.weight.copy_(
        _small_ints(gen, *sel.hidden_projection.weight.shape)
    )
    _, _, ids, unary, _, anchors = _edges_inputs(gen)
    h = _small_ints(gen, NUM_REQS, STEPS, CHANNELS)
    ref = _ref_score_edges(
        sel.predecessor_codebook,
        sel.successor_codebook,
        ids,
        unary,
        sel.hidden_projection(h),
        anchors,
    )
    return CandidateSelector.forward, (sel, ids, unary, h, anchors), ref


# (builder, CPU-vs-TPU atol). Conv is elementwise, so TPU matches exactly; edges
# differ only in FP32 accumulation order (measured max diff: 1.9e-5 on TPU v7x).
EDGES_TOL = 1e-4
CASES = [
    pytest.param(_conv_case(4, 1, 16), 0, id="conv-b4-t1"),
    pytest.param(_conv_case(8, 2, 16), 0, id="conv-b8-t2"),
    pytest.param(_conv_case(8, 3, 16), 0, id="conv-b8-t3"),
    pytest.param(_conv_case(16, 2, 8), 0, id="conv-b16-g8"),
    pytest.param(_conv_case(5, 3, 32), 0, id="conv-b5-t3"),
    pytest.param(_conv_case(8, 2, CHANNELS), 0, id="conv-one-group"),
    pytest.param(_conv_case(8, 2, 16, rows=19), 0, id="conv-partial-block"),
    pytest.param(_conv_case(8, 2, 16, rows=0), 0, id="conv-empty"),
    pytest.param(_edges_case(), EDGES_TOL, id="edges"),
    pytest.param(_edges_case(steps=1), EDGES_TOL, id="edges-one-step"),
    pytest.param(_edges_case(hidden=FP32), EDGES_TOL, id="edges-fp32-hidden"),
    pytest.param(_edges_case(table=FP32), None, id="edges-fp32-tables"),
    pytest.param(_edges_case(ids=torch.int32), EDGES_TOL, id="edges-int32-ids"),
    pytest.param(_conv_module_case, 0, id="conv-module"),
    pytest.param(_selector_module_case, EDGES_TOL, id="selector-module"),
]


def _to_device(arg, device):
    """Moves an op argument, keeping a tensor view's strides."""
    if isinstance(arg, torch.nn.Module):
        return arg.to(device)
    if not isinstance(arg, torch.Tensor):
        return arg
    base = arg if arg._base is None else arg._base
    return base.to(device).as_strided(arg.size(), arg.stride(), arg.storage_offset())


def _run(fn, args, device=None, backend=None):
    if device is not None:
        args = tuple(_to_device(arg, device) for arg in args)
    if backend is not None:
        torch._dynamo.reset()
        fn = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
    return fn(*args).cpu()


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize(("build", "tpu_tol"), CASES)
@torch.no_grad()
def test_matches_kernel_reference(build, tpu_tol, compiled, tensor_parallel_group):
    fn, args, expected = build(torch.Generator().manual_seed(0))
    actual = _run(fn, args, backend="eager" if compiled else None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.tpu_test
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize(
    ("build", "tpu_tol"), [c for c in CASES if c.values[1] is not None]
)
@torch.no_grad()
def test_tpu_matches_cpu(build, tpu_tol, compiled, device, tensor_parallel_group):
    fn, args, _ = build(torch.Generator().manual_seed(0))
    expected = _run(fn, args)
    actual = _run(fn, args, device, backend="tpu" if compiled else None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=tpu_tol)


@torch.no_grad()
def test_grouped_conv_keeps_requests_apart():
    """Perturbing a middle block changes no earlier or later block's output."""
    gen = torch.Generator().manual_seed(0)
    x, delta, base = _conv_inputs(gen, 8, 2, 16)
    out = grouped_conv(x, delta, base, 8, 16)
    x[8:16] = _randn(gen, 8, CHANNELS, scale=100.0)
    x[15] = float("inf")
    changed = grouped_conv(x, delta, base, 8, 16)
    assert not torch.equal(changed[8:16], out[8:16])
    assert torch.equal(changed[:8], out[:8])
    assert torch.equal(changed[16:], out[16:])


@torch.no_grad()
def test_grouped_conv_matches_upstream(tensor_parallel_group):
    """Upstream weights load; output within BF16 rounding of upstream's fallback."""
    # Guard against an upstream _convolve rename falling back to BF16.
    assert (
        DFlashGroupedConv._convolve is not upstream_dflash2.DFlashGroupedConv._convolve
    )
    gen = torch.Generator().manual_seed(0)
    kw = dict(CONV_KW, params_dtype=BF16, prefix="c")
    upstream = _randomize_(upstream_dflash2.DFlashGroupedConv(**kw), gen)
    conv = DFlashGroupedConv(**kw)
    assert _signature(conv) == _signature(upstream)
    assert conv.kernel_projection.prefix == "c.kernel_projection"
    conv.load_state_dict(upstream.state_dict())
    x = _randn(gen, NUM_REQS * 8, CHANNELS)
    torch.testing.assert_close(
        _conv_roundtrip(conv, x), _conv_roundtrip(upstream, x), rtol=5e-2, atol=5e-2
    )


@torch.no_grad()
def test_candidate_selector_matches_upstream(tensor_parallel_group):
    """Upstream weights load; output within BF16 rounding of upstream's fallback."""
    gen = torch.Generator().manual_seed(0)
    kw = dict(SEL_KW, params_dtype=BF16, prefix="s")
    no_compile = CompilationConfig(mode=CompilationMode.NONE)
    with set_current_vllm_config(
        VllmConfig(device_config=DeviceConfig("cpu"), compilation_config=no_compile)
    ):
        upstream = _randomize_(upstream_dflash2.CandidateSelector(**kw), gen)
        sel = CandidateSelector(**kw)
    assert _signature(sel) == _signature(upstream)
    assert sel.hidden_projection.prefix == "s.hidden_projection"
    sel.load_state_dict(upstream.state_dict())
    _, _, ids, unary, _, anchors = _edges_inputs(gen)
    args = (ids, unary, _randn(gen, NUM_REQS, STEPS, CHANNELS), anchors)
    torch.testing.assert_close(
        sel(*args), upstream(*args).float(), rtol=2e-2, atol=5e-2
    )


@torch.no_grad()
def test_candidate_selector_ignores_standalone_compile(
    monkeypatch, tensor_parallel_group
):
    """Under VLLM_COMPILE, CandidateSelector runs eager and traces fullgraph."""

    def _fail(*args, **kwargs):
        raise AssertionError("aot_compile should not run with @ignore_torch_compile")

    monkeypatch.setattr(TorchCompileWithNoGuardsWrapper, "aot_compile", _fail)
    gen = torch.Generator().manual_seed(0)
    vllm_compile = CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    with set_current_vllm_config(
        VllmConfig(device_config=DeviceConfig("cpu"), compilation_config=vllm_compile)
    ):
        sel = _randomize_(
            CandidateSelector(**SEL_KW, params_dtype=BF16, prefix="s"), gen
        )
    _, _, ids, unary, _, anchors = _edges_inputs(gen)
    args = (ids, unary, _randn(gen, NUM_REQS, STEPS, CHANNELS), anchors)
    expected = sel(*args)
    compiled = torch.compile(sel, backend="eager", fullgraph=True, dynamic=False)
    torch.testing.assert_close(compiled(*args), expected, rtol=0, atol=0)
