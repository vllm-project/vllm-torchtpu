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
"""TPU_HBM_PIN_OPERANDS leaves the compiled draft step's inputs unchanged.

The pins live inside the JAX bodies of the Pallas ops (kernels/hbm_pin.py),
so the Dynamo graph around them must not move: the Markov draft op is traced
with the flag off and on and its subgraph placeholder lists compared.
"""

import pytest
import torch

from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

markov_op = pytest.importorskip("vllm_torchtpu.spec_decode.markov_kernel_op")

_lib = torch.library.Library("hbm_pin_placeholder_test", "DEF")
_lib.define(
    "markov(Tensor logits, Tensor prev0, Tensor w1, Tensor w2p, Tensor rank, "
    "Tensor start) -> Tensor"
)


@torch.library.impl(_lib, "markov", "CompositeExplicitAutograd")
def _fake_markov(logits, prev0, w1, w2p, rank, start):
    return logits.new_zeros(logits.shape[:2], dtype=torch.int32)


def test_markov_draft_keeps_placeholders(monkeypatch):
    vs, r, k = 64, 8, 3
    fused = markov_op.FusedMarkov(
        op=torch.ops.hbm_pin_placeholder_test.markov,
        rank=torch.zeros(1, 1, dtype=torch.int32),
        start=torch.zeros(1, 1, dtype=torch.int32),
        w1=torch.nn.Parameter(torch.ones(8 * vs, r, dtype=torch.bfloat16), requires_grad=False),
        w2p=torch.nn.Parameter(torch.ones(vs, r, dtype=torch.bfloat16), requires_grad=False),
        vs=vs,
    )
    assert_flag_keeps_placeholders(
        lambda logits, prev0: fused.draft(logits, prev0),
        lambda t: (torch.ones(t, k, vs, dtype=torch.bfloat16), torch.zeros(t, dtype=torch.int64)),
        "TPU_HBM_PIN_OPERANDS",
        monkeypatch,
        num_tokens=(4, 8),
    )
