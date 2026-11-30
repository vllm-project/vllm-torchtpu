# SPDX-License-Identifier: Apache-2.0
"""FP32 scalar gates must retain their precision between BF16 boundaries."""

import pytest
import torch

from vllm_torchtpu.models.qwen4_exp.exp.kernels.vllm_adapter import (
    build_gated_residual_op,
)


@pytest.mark.parametrize(
    "branches,hidden,tile", [(0, 128, 128), (4, 129, 128), (4, 128, 64)]
)
def test_invalid_geometry(branches, hidden, tile):
    with pytest.raises(ValueError):
        build_gated_residual_op(branches, hidden, tile)


TPU = pytest.mark.tpu_test


@TPU
@pytest.mark.parametrize(
    "branches,hidden,tokens,tile",
    [(2, 128, 256, 128), (4, 256, 512, 256), (4, 2560, 512, 256), (4, 2560, 8192, 256)],
)
def test_materialized_operands_match_fp32_reference(branches, hidden, tokens, tile):
    from torch_tpu._internal import compile as tpu_compile
    from torch_tpu._internal import sync

    generator = torch.Generator(device="cpu").manual_seed(913)
    x = torch.randn(
        tokens, branches * hidden, generator=generator, device="cpu"
    ).bfloat16()
    block = torch.randn(tokens, hidden, generator=generator, device="cpu").bfloat16()
    gates = torch.rand(tokens, branches, generator=generator, device="cpu") * 2
    # Independent broadcast reference, including negative and zero gates.
    gates[0] = torch.arange(branches, device="cpu") - 1
    expected = (
        (
            x.reshape(tokens, branches, hidden).float()
            + block.float()[:, None, :] * gates[:, :, None]
        )
        .bfloat16()
        .flatten(1)
    )
    op = build_gated_residual_op(branches, hidden, tile)
    run = torch.compile(
        op, backend=tpu_compile.TpuBackend(), fullgraph=True, dynamic=False
    )
    actual = run(x.to("tpu"), block.to("tpu"), gates.to("tpu"))
    sync.synchronize([actual], wait=True)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@TPU
def test_gate_precision_and_zero_identity():
    from torch_tpu._internal import compile as tpu_compile
    from torch_tpu._internal import sync

    x = torch.full((256, 4 * 128), -1, dtype=torch.bfloat16, device="cpu")
    block = torch.ones((256, 128), dtype=torch.bfloat16, device="cpu")
    gates = torch.tensor([0, 1, 1 + 2**-10, 2], device="cpu").repeat(256, 1)
    expected = torch.tensor([-1, 0, 2**-10, 1], device="cpu").bfloat16()
    expected = expected.repeat_interleave(128).repeat(256, 1)
    op = build_gated_residual_op(4, 128, 128)
    run = torch.compile(
        op, backend=tpu_compile.TpuBackend(), fullgraph=True, dynamic=False
    )
    actual = run(x.to("tpu"), block.to("tpu"), gates.to("tpu"))
    sync.synchronize([actual], wait=True)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
