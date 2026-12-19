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
"""`quantized_matmul` and `quantized_matmul_fp4` under a full-graph compile."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from vllm_torchtpu.layers.adapter import linear_common

# Runs in a fresh interpreter so nothing has called the op before the trace.
_COLD_TRACE = textwrap.dedent(
    """
    import torch

    from vllm_torchtpu.layers.adapter import linear_common

    x = torch.empty(8, 256, dtype=torch.bfloat16, device="meta")
    w_q = torch.empty(256, 128, dtype=torch.float8_e4m3fn, device="meta")
    w_s = torch.empty(128, dtype=torch.float32, device="meta")
    compiled = torch.compile(
        linear_common.quantized_matmul, fullgraph=True, backend="eager"
    )
    out = compiled(x, w_q, w_s, 0)
    assert out.shape == (8, 128) and out.dtype == torch.bfloat16, out

    # NVFP4: K-major fp4 weight packed 2 per byte, fused block scale.
    w_fp4 = torch.empty(256, 64, dtype=torch.float4_e2m1fn_x2, device="meta")
    w_fp4_s = torch.empty(1, 16, 1, 128, dtype=torch.float32, device="meta")
    compiled_fp4 = torch.compile(
        linear_common.quantized_matmul_fp4, fullgraph=True, backend="eager"
    )
    out = compiled_fp4(x, w_fp4, w_fp4_s)
    assert out.shape == (8, 128) and out.dtype == torch.bfloat16, out
    print("traced")
    """
)


def test_cold_full_graph_traces_need_no_eager_call():
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    result = subprocess.run(
        [sys.executable, "-c", _COLD_TRACE],
        cwd=Path(__file__).resolve().parents[3],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "traced" in result.stdout


@pytest.mark.tpu_test
@pytest.mark.parametrize("w8a16_max_rows", [0, 64])
@torch.inference_mode()
def test_compiled_matches_eager_on_tpu(w8a16_max_rows):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(16, 256, generator=generator).bfloat16().to("tpu")
    w_q = (torch.randn(256, 128, generator=generator) * 64).to(torch.float8_e4m3fn)
    w_s = torch.rand(128, generator=generator) / 64 + 1e-3
    w_q, w_s = w_q.to("tpu"), w_s.to("tpu")

    # Compiled first: the trace must not depend on an earlier eager call.
    compiled = torch.compile(
        linear_common.quantized_matmul, backend="tpu", fullgraph=True
    )
    actual = compiled(x, w_q, w_s, w8a16_max_rows).cpu()
    expected = linear_common.quantized_matmul(x, w_q, w_s, w8a16_max_rows).cpu()

    assert torch.isfinite(actual.float()).all()
    assert actual.any()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
