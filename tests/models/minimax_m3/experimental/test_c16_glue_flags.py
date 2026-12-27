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
"""The c16 decode glue flags keep the compiled regions' placeholder lists
(tests/utils/placeholder_signature.py), and the residual-AR self-test's
choice of exact vs tolerance comparison:

  TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS (read in the all-reduce op's body),
  TPU_MOE_DECODE_STREAM_ZERO_TAIL (read in the fused MoE op's body),
  fused_residual_ar_selftest_nonflat_tol (read at arm time
  only; the armed forward is the same)."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

pytest.importorskip("torch_tpu")
jax = pytest.importorskip("jax")

from jax.sharding import Mesh  # noqa: E402

from tests.utils.placeholder_signature import (  # noqa: E402
    assert_flag_keeps_placeholders,
)
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan

N = 8
META = dict(dtype=torch.bfloat16, device="meta")


def _mesh():
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    return Mesh(np.array(jax.devices()[:N]), ("x",))


def test_ar_cost_min_rows_keeps_placeholders(monkeypatch):
    from vllm_torchtpu.distributed import pallas_all_reduce as par

    op = par._make_op(_mesh(), 1 << 22, 8)
    rank = torch.zeros((1, 1), dtype=torch.int32, device="meta")
    assert_flag_keeps_placeholders(
        lambda x: op(x, rank),
        lambda t: (torch.empty((t, 1024), **META),),
        flag="TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS",
        monkeypatch=monkeypatch,
        num_tokens=(24, 40),
        values=(0, 24),
    )


@pytest.mark.parametrize(
    "flag",
    [
        "TPU_MOE_DECODE_STREAM_ZERO_TAIL",
        "TPU_MOE_DECODE_STREAM_ROW_MASK",
        "TPU_MOE_ROUTE_PREP",
    ],
)
def test_zero_tail_keeps_placeholders(monkeypatch, flag):
    from vllm_torchtpu.layers.adapter import fused_moe as A

    g, k, f = 16, 256, 128
    w1 = torch.empty((g, k, 2 * f), **META)
    w2 = torch.empty((g, f, k), **META)
    s1 = torch.empty((g, k // 128, 1, 2 * f), dtype=torch.float32, device="meta")
    s2 = torch.empty((g, f // 128, 1, k), dtype=torch.float32, device="meta")
    start = torch.zeros((), dtype=torch.int32, device="meta")
    op = A._get_fused_moe_custom_op(topk=4, activation="swigluoai", use_ep=True)
    assert_flag_keeps_placeholders(
        lambda x, w, ids: op(x, w1, w2, s1, s2, None, None, w, ids, start),
        lambda t: (
            torch.empty((t, k), **META),
            torch.empty((t, 4), **META),
            torch.empty((t, 4), dtype=torch.int32, device="meta"),
        ),
        flag=flag,
        monkeypatch=monkeypatch,
        num_tokens=(24, 40),
    )


def test_selftest_nonflat_tol_keeps_placeholders(monkeypatch):
    from tests.models.minimax_m3.experimental import test_residual_ar_placeholders as R

    ops = R._ops(monkeypatch)
    layers = [R._Layer(ops), R._Layer(ops)]
    assert_flag_keeps_placeholders(
        R._forward(layers),
        R._args,
        flag="fused_residual_ar_selftest_nonflat_tol",
        monkeypatch=monkeypatch,
        set_flag=lambda v: model_plan.pin_value(
            "fused_residual_ar_selftest_nonflat_tol", v, monkeypatch
        ),
        num_tokens=R.NUM_TOKENS,
    )


class _M:
    size = N


def _c16_env(monkeypatch, hier_mode="full"):
    """The c16 decode all-reduce env (j-5acdb61b)."""
    for key, val in dict(
        TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS="32",
        TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS="64",
        TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE=hier_mode,
        TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS="64",
        TPU_TP_PALLAS_ALL_REDUCE_RH_MODE="bf16",
        TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS="0",
    ).items():
        monkeypatch.setenv(key, val)


def test_flat_sums_c16_env(monkeypatch):
    from vllm_torchtpu.distributed import pallas_all_reduce as par

    _c16_env(monkeypatch)
    args = (_M(), 589824, 8, 0, 0, object(), object())
    sums = {r: par.flat_sums(args, r, 6144) for r in (8, 24, 40, 48, 64, 96)}
    # flat below HIER_MIN_ROWS; hier full at 32..48; RH from 64; psum past the cap.
    assert sums == {8: True, 24: True, 40: False, 48: False, 64: False, 96: False}
    _c16_env(monkeypatch, hier_mode="ag")
    assert par.flat_sums(args, 48, 6144)  # mode ag reduce-scatters as flat
    assert not par.flat_sums((_M(), 589824, 8, 0, 24, None, None), 48, 6144)  # qar


def test_selftest_exactness_follows_the_kernel(monkeypatch):
    """Off: exact wherever the bytes fit the flat cap (fails at 48 rows under
    hier full, the served c16 refusal). On: exact only where flat sums."""
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.models.minimax_m3.experimental import residual_ar

    class _G:
        ranks = list(range(N))
        world_size = N

    _c16_env(monkeypatch)
    armed = par._Armed(
        ranks=tuple(range(N)), op=None, rank=None, mesh=_M(), max_bytes=589824,
        op_args=(_M(), 589824, 8, 0, 0, object(), object()),
    )
    monkeypatch.setattr(residual_ar, "get_tp_group", lambda: _G())
    monkeypatch.setattr(par, "armed_for", lambda ranks: armed)
    model_plan.pin_value("fused_residual_ar_selftest_nonflat_tol", False, monkeypatch)
    assert residual_ar._pallas_sums(48, 6144)
    model_plan.pin_value("fused_residual_ar_selftest_nonflat_tol", True, monkeypatch)
    assert not residual_ar._pallas_sums(48, 6144)
    assert residual_ar._pallas_sums(24, 6144)
