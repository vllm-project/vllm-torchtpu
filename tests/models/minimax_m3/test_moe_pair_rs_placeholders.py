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
"""TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS keeps the compiled region's placeholder
lists (tests/utils/placeholder_signature.py): model.py
`_reduce_scatter_col_blocks` with the last of 4 column blocks on the armed
pair reduce-scatter gives every bucket the same inputs; unarmed, the knob's
call raises instead of falling back."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

pytest.importorskip("torch_tpu")
jax = pytest.importorskip("jax")

from jax.sharding import Mesh  # noqa: E402

from tests.utils.placeholder_signature import (  # noqa: E402
    compare,
    trace_placeholders,
)

N = 8
NUM_TOKENS = (4096, 8192)


class _Group:
    ranks = list(range(N))
    world_size = N


def test_moe_pair_rs_keeps_placeholders(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.models.minimax_m3 import model

    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    monkeypatch.setattr(model, "get_tp_group", lambda: _Group())
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_QRS", False)
    monkeypatch.setattr(envs, "TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES", 0)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS", 1)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MOE_RS_PAIR_MIN_TOKENS", 0)
    rank = torch.zeros((1, 1), dtype=torch.int32, device="meta")
    monkeypatch.setattr(
        par,
        "_ARMED",
        par._Armed(
            ranks=tuple(range(N)),
            op=None,
            rank=rank,
            rank_ordered=True,
            pair_rs_op=par._make_rs_op(mesh, 1, pair_wire="bf16", tag="_moe"),
            mesh=mesh,
        ),
    )
    traces = trace_placeholders(
        lambda x: model._reduce_scatter_col_blocks(x * 2, 4),
        lambda t: (torch.empty((t, 6144), dtype=torch.bfloat16, device="meta"),),
        NUM_TOKENS,
        label="MOE_RS_PAIR_BLOCKS=1",
    )
    problems = [p for p in (compare(traces[0], t) for t in traces[1:]) if p]
    assert not problems, "placeholder lists differ:\n" + "\n".join(problems)


def test_moe_pair_rs_unarmed_raises(monkeypatch):
    from vllm_torchtpu.distributed import pallas_all_reduce as par

    monkeypatch.setattr(par, "_ARMED", None)
    with pytest.raises(RuntimeError, match="TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS"):
        par.moe_pair_reduce_scatter(list(range(N)), torch.zeros((64, 1536)))
