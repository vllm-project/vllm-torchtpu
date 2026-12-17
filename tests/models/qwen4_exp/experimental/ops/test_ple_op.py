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
"""The model-owned PLE gate dot: the Torch path, the fused dispatch (its kernel
run in Pallas interpret mode on CPU), the fake and the CPU error path."""

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.models.qwen4_exp.common.hyperconnection import GroupedGemmaRMSNorm

from vllm_torchtpu.models.qwen4_exp.experimental.kernels.ple_gate import (
    normalized_gate_dot,
)
from vllm_torchtpu.models.qwen4_exp.experimental.ops import ple_op

# Hidden spans one full reduction block (all four lanes) plus a partial
# second; tokens span one full token tile plus a partial tail.
_STREAMS, _HIDDEN, _TOKENS = 4, 640, 13


def _operands(seed=0):
    g = torch.Generator().manual_seed(seed)
    channels = _STREAMS * _HIDDEN
    key = torch.randn(_TOKENS, channels, generator=g).to(torch.bfloat16)
    query = torch.randn(_TOKENS, channels, generator=g).to(torch.bfloat16)
    norms = []
    for _ in range(2):
        norm = GroupedGemmaRMSNorm(channels, 1e-6, _HIDDEN, torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(torch.randn(channels, generator=g) * 0.1)
        norms.append(norm)
    return key, query, *norms


def _interpret_op(streams):
    """`build_normalized_gate_dot_op` with the Pallas kernel interpreted on CPU."""

    def op(*args):
        jargs = [jnp.asarray(a.detach().float().numpy()) for a in args]
        for i in (0, 1, 4, 5):
            jargs[i] = jargs[i].astype(jnp.bfloat16)
        out = normalized_gate_dot(*jargs, streams=streams, interpret=True)
        return torch.from_numpy(np.asarray(out.astype(jnp.float32))).to(torch.bfloat16)

    return op


def test_configure_rejects_unknown_options():
    with pytest.raises(ValueError, match="unknown options"):
        ple_op.configure(NO_SUCH_OPTION=True)


def test_default_dispatch_is_the_torch_gate_dot(monkeypatch):
    monkeypatch.setitem(ple_op._OPTIONS, "VLLM_TPU_PLE_FUSED_GATE", False)
    key, query, norm_key, norm_query = _operands()
    got = ple_op.build_normalized_gate_dot_dispatch(_STREAMS, _HIDDEN)(
        key, query, norm_key, norm_query
    )
    nk = norm_key(key).unflatten(-1, (_STREAMS, _HIDDEN))
    nq = norm_query(query).unflatten(-1, (_STREAMS, _HIDDEN))
    want = (nk * nq).float().sum(-1, keepdim=True).to(torch.bfloat16)
    assert got.shape == (_TOKENS, _STREAMS, 1) and got.dtype == torch.bfloat16
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_fused_dispatch_matches_the_torch_path(monkeypatch):
    key, query, norm_key, norm_query = _operands(seed=1)
    monkeypatch.setitem(ple_op._OPTIONS, "VLLM_TPU_PLE_FUSED_GATE", False)
    want = ple_op.build_normalized_gate_dot_dispatch(_STREAMS, _HIDDEN)(
        key, query, norm_key, norm_query
    )
    monkeypatch.setitem(ple_op._OPTIONS, "VLLM_TPU_PLE_FUSED_GATE", True)
    ran = []

    def recording_op(streams):
        op = _interpret_op(streams)
        return lambda *args: ran.append(streams) or op(*args)

    monkeypatch.setattr(ple_op, "build_normalized_gate_dot_op", recording_op)
    got = ple_op.build_normalized_gate_dot_dispatch(_STREAMS, _HIDDEN)(
        key, query, norm_key, norm_query
    )
    assert ran == [_STREAMS]  # the fused kernel ran, not the Torch dot
    assert got.shape == want.shape and got.dtype == want.dtype
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=0.25)


def test_gate_dot_op_fake_and_cpu_error():
    op = ple_op.build_normalized_gate_dot_op(_STREAMS)
    key, query, norm_key, _ = _operands()
    inv = torch.ones(_TOKENS, _STREAMS)
    args = (key, query, inv, inv, norm_key.weight.data, norm_key.weight.data)
    with pytest.raises(NotImplementedError, match="requires TPU tensors"):
        op(*args)
    with FakeTensorMode() as mode:
        out = op(*(mode.from_tensor(a) for a in args))
    assert out.shape == (_TOKENS, _STREAMS) and out.dtype == torch.bfloat16
