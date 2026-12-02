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
"""TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES keeps the compiled region's
placeholder lists (tests/utils/placeholder_signature.py).

Against the unarmed path (vLLM's reduce-scatter) the flag legitimately adds
one input, the armed op's rank tensor, as TPU_MINIMAX_M3_SP_QRS does. So the
reference is the served row reduce-scatter op (SP_QRS's): model.py
`_reduce_scatter_rows` with the pair op armed must give every bucket the same
inputs as with the qar op armed, and the same across buckets (the op picks the
kernel per static size inside)."""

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


def test_pair_rs_keeps_placeholders(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.models.minimax_m3 import model

    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    monkeypatch.setattr(model, "get_tp_group", lambda: _Group())
    rank = torch.zeros((1, 1), dtype=torch.int32, device="meta")

    def armed(rs_op):
        return par._Armed(
            ranks=tuple(range(N)),
            op=None,
            rank=rank,
            rank_ordered=True,
            rs_op=rs_op,
            mesh=mesh,
        )

    variants = {
        "SP_QRS": (
            dict(TPU_MINIMAX_M3_SP_QRS=True, TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES=0),
            armed(par._make_rs_op(mesh, 2048)),
        ),
        "PAIR_RS": (
            dict(
                TPU_MINIMAX_M3_SP_QRS=False,
                TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES=4 << 20,
            ),
            armed(par._make_rs_op(mesh, 4 << 20, pair_wire="int8")),
        ),
    }
    traces = []
    for label, (flags, rec) in variants.items():
        for k, v in flags.items():
            monkeypatch.setattr(envs, k, v)
        monkeypatch.setattr(par, "_ARMED", rec)
        traces += trace_placeholders(
            lambda x: model._reduce_scatter_rows(x * 2),
            lambda t: (torch.empty((t, 6144), dtype=torch.bfloat16, device="meta"),),
            NUM_TOKENS,
            label=label,
        )
    problems = [p for p in (compare(traces[0], t) for t in traces[1:]) if p]
    assert not problems, "placeholder lists differ:\n" + "\n".join(problems)
