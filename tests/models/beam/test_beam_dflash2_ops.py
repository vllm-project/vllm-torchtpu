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
"""Parity and trace tests of ``conv_residual_norm`` in ``beam/dflash2.py``.

The reference restates ``_conv_residual_norm_kernel`` in upstream
``vllm/models/beam/nvidia/dflash2_conv_ops.py`` (vLLM v0.34.0) one row at a
time, with the kernel's rounding points (unfused mul+add; CUDA uses ``tl.fma``
for taps >= 1).
"""

import pytest
import torch

from tests.models.beam.test_beam import (
    BF16,
    EPS,
    _randn,
    _ref_rms,
    _strided,
    _to_device,
)
from tests.spec_decode.test_dflash2_layers import _ref_grouped_conv
from vllm_torchtpu.models.beam.dflash2 import conv_residual_norm

GROUP_SIZE, CHANNELS, NUM_REQS = 16, 64, 3
CONV_CASES = [
    pytest.param(8, 2, False, id="block8-taps2"),
    pytest.param(16, 2, False, id="block16-taps2"),
    pytest.param(5, 3, False, id="block5-taps3"),
    pytest.param(8, 2, True, id="strided"),
]


def _make_args(block_size, taps, strided):
    gen = torch.Generator().manual_seed(0)
    rows = NUM_REQS * block_size
    alloc = _strided if strided else _randn
    delta = _randn(gen, rows, taps, CHANNELS // GROUP_SIZE + int(strided))
    return (
        alloc(gen, rows, CHANNELS),
        delta[..., :-1] if strided else delta,
        _randn(gen, taps, CHANNELS),
        alloc(gen, rows, CHANNELS),
        _randn(gen, CHANNELS),
    )


def _run_conv(args, block_size, *, backend=None, device=None):
    def fn(x, d, b, r, w):
        return conv_residual_norm(x, d, b, r, w, EPS, block_size, GROUP_SIZE)

    run_args = tuple(_to_device(a, device) for a in args) if device else args
    if backend is not None:
        torch._dynamo.reset()
        fn = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
    return tuple(out.cpu() for out in fn(*run_args))


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize(("block_size", "taps", "strided"), CONV_CASES)
@torch.no_grad()
def test_conv_residual_norm_matches_reference(block_size, taps, strided, compiled):
    """Matches kernel reference bit-exact without mutating residual."""
    args = _make_args(block_size, taps, strided)
    x, delta, base, residual, weight = args
    conv = _ref_grouped_conv(x, delta, base, block_size, GROUP_SIZE)
    new_residual = (conv.float() + residual.float()).to(BF16)
    expected = (_ref_rms(new_residual, weight), new_residual)
    residual_before = residual.clone()
    actual = _run_conv(args, block_size, backend="eager" if compiled else None)
    for value, ref in zip(actual, expected, strict=True):
        assert value.dtype == ref.dtype and value.shape == ref.shape
        torch.testing.assert_close(value, ref, rtol=0, atol=0)
    assert torch.equal(residual, residual_before)


@torch.no_grad()
def test_conv_residual_norm_keeps_blocks_apart():
    """Perturbing one block changes no other block's normalized or residual out."""
    args = _make_args(8, 2, False)
    norm_out, res_out = _run_conv(args, 8)
    middle = slice(8, 16)
    args[0][middle] = _randn(torch.Generator().manual_seed(1), 8, CHANNELS, scale=100.0)
    changed_norm, changed_res = conv_residual_norm(*args, EPS, 8, GROUP_SIZE)
    for orig, changed in ((norm_out, changed_norm), (res_out, changed_res)):
        assert not torch.equal(changed[middle], orig[middle])
        assert torch.equal(changed[:8], orig[:8])
        assert torch.equal(changed[16:], orig[16:])


@pytest.mark.tpu_test
@pytest.mark.parametrize(("block_size", "taps", "strided"), CONV_CASES)
@torch.no_grad()
def test_conv_residual_norm_on_tpu_matches_cpu(block_size, taps, strided):
    """Compiled on TPU, residual is bit-exact and norm stays within BF16 op tol."""
    args = _make_args(block_size, taps, strided)
    norm_exp, res_exp = _run_conv(args, block_size)
    norm_act, res_act = _run_conv(args, block_size, backend="tpu", device="tpu")
    assert norm_act.shape == norm_exp.shape and norm_act.dtype == norm_exp.dtype
    assert res_act.shape == res_exp.shape and res_act.dtype == res_exp.dtype
    torch.testing.assert_close(res_act, res_exp, rtol=0, atol=0)
    # beam_rms_norm's FP32 reduction order on TPU can leave a 1-ULP BF16 diff.
    error = (norm_act.float() - norm_exp.float()).norm() / norm_exp.float().norm()
    assert error.item() <= 5e-4
