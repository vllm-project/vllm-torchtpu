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
"""CPU unit tests for the opt-in 16-core small all-reduce op and kernel."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import jax.numpy as jnp
import pytest
import torch
import torch.distributed as dist
import vllm.distributed.parallel_state as parallel_state
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.distributed import small_all_reduce_op as op
from vllm_torchtpu.distributed.chip_topology import ChipTopology
from vllm_torchtpu.kernels.collectives import small_all_reduce as ar

CORES = 16
RANKS = tuple(range(CORES))
HIDDEN = 8192
MAX_ROWS = 128


@pytest.fixture
def armed(monkeypatch):
    ar_mock = Mock(name="all_reduce_op", side_effect=lambda block, rank: block + 1)
    state = op._Armed(
        op=ar_mock,
        rank=torch.tensor([3], dtype=torch.int32),
        num_cores=CORES,
        ranks=RANKS,
        max_rows=MAX_ROWS,
    )
    monkeypatch.setattr(op, "_armed", state)
    monkeypatch.setattr(op, "_refused", None)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(op.shape_variants, "aot_cache_tag", lambda: "trace0")
    return ar_mock


def _block(rows, hidden=HIDDEN, dtype=torch.bfloat16):
    return torch.randn(rows, hidden).to(dtype)


def _fallback(x):
    return x * 2


def test_default_off_prebuild_is_noop(monkeypatch):
    monkeypatch.delenv("TPU_SMALL_ALL_REDUCE_MAX_ROWS", raising=False)
    build = Mock()
    monkeypatch.setattr(op, "build_ep_mesh", build)
    monkeypatch.setattr(op, "_armed", None)
    monkeypatch.setattr(op, "_refused", None)
    assert op.is_enabled() is False
    assert op.prebuild() is False
    build.assert_not_called()
    assert op._armed is None


@pytest.mark.parametrize("rows", [1, 2, 9, 18, 72, MAX_ROWS])
def test_small_blocks_take_kernel(armed, rows):
    x = _block(rows)
    out = op.all_reduce_or(x, RANKS, _fallback)
    torch.testing.assert_close(out, x + 1, rtol=0, atol=0)
    (block, rank), _ = armed.call_args
    assert op._armed is not None
    assert block is x and rank is op._armed.rank


@pytest.mark.parametrize("tokens", [1, MAX_ROWS // 2])
def test_stacked_blocks_fold_into_rows(armed, tokens):
    x = _block(2 * tokens).reshape(2, tokens, HIDDEN)
    out = op.all_reduce_or(x, RANKS, _fallback)
    assert out.shape == x.shape
    torch.testing.assert_close(out, x + 1, rtol=0, atol=0)
    (block, _), _ = armed.call_args
    assert block.shape == (2 * tokens, HIDDEN)


def test_stacked_rows_count_against_max_rows(armed):
    x = _block(MAX_ROWS + 2).reshape(2, MAX_ROWS // 2 + 1, HIDDEN)
    out = op.all_reduce_or(x, RANKS, _fallback)
    torch.testing.assert_close(out, _fallback(x), rtol=0, atol=0)
    armed.assert_not_called()


def test_large_block_falls_back_and_retains_rank(armed, monkeypatch):
    x = _block(MAX_ROWS + 1)
    out = op.all_reduce_or(x, RANKS, _fallback)
    torch.testing.assert_close(out, _fallback(x), rtol=0, atol=0)
    armed.assert_not_called()

    assert op._armed is not None
    monkeypatch.setattr(
        op, "_armed", op._armed._replace(rank=torch.tensor([float("nan")]))
    )
    poisoned = op.all_reduce_or(_block(MAX_ROWS + 1), RANKS, _fallback)
    assert torch.isnan(poisoned).all()


@pytest.mark.parametrize(
    "x,ranks",
    [
        (_block(9, dtype=torch.float32), RANKS),
        (_block(9, hidden=HIDDEN + 128), RANKS),
        (_block(9)[:, 0], RANKS),
        (_block(0), RANKS),
        (_block(0).reshape(2, 0, HIDDEN), RANKS),
        (_block(9), (0, 1, 2, 3)),
    ],
    ids=["fp32", "width", "1d", "empty", "empty_3d", "group"],
)
def test_ineligible_all_reduce_falls_back(armed, x, ranks):
    fallback = Mock(return_value=object())
    assert op.all_reduce_or(x, ranks, fallback) is fallback.return_value
    fallback.assert_called_once_with(x)
    armed.assert_not_called()


@pytest.mark.parametrize("outside", ["not_compiling", "no_warmup"])
def test_outside_warmup_falls_back(armed, monkeypatch, outside):
    if outside == "not_compiling":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    else:
        monkeypatch.setattr(op.shape_variants, "aot_cache_tag", lambda: None)
    x = _block(9)
    fallback = Mock(return_value=object())
    assert op.all_reduce_or(x, RANKS, fallback) is fallback.return_value
    armed.assert_not_called()


def test_select_form_and_admission():
    assert ar.select_form(1, HIDDEN, 2) is ar.AllReduceForm.ONESHOT
    assert ar.select_form(2, HIDDEN, 2) is ar.AllReduceForm.ONESHOT
    assert ar.select_form(3, HIDDEN, 2) is ar.AllReduceForm.HIER_2STAGE
    assert ar.select_form(128, HIDDEN, 2) is ar.AllReduceForm.HIER_2STAGE

    rank = jnp.zeros((1,), dtype=jnp.int32)
    with pytest.raises(ValueError, match="bfloat16"):
        ar.small_all_reduce(
            jnp.zeros((1, HIDDEN), jnp.float32), rank, num_cores=16, axis="d"
        )
    with pytest.raises(ValueError, match="divisible"):
        ar.small_all_reduce(
            jnp.zeros((1, 128), jnp.bfloat16), rank, num_cores=16, axis="d"
        )
    with pytest.raises(ValueError, match="even num_cores >= 4"):
        ar.small_all_reduce(
            jnp.zeros((1, HIDDEN), jnp.bfloat16),
            rank,
            num_cores=2,
            axis="d",
            form=ar.AllReduceForm.HIER_2STAGE,
        )


def _mock_prebuild_env(
    monkeypatch,
    *,
    cores=CORES,
    device_ids=None,
    cores_per_chip=2,
    chip=pltpu.ChipVersion.TPU_7X,
    tp_ranks=None,
    agreed_override=None,
):
    ids = list(range(cores)) if device_ids is None else list(device_ids)
    mesh = SimpleNamespace(
        shape={op.EP_AXIS_NAME: cores},
        devices=SimpleNamespace(flat=[SimpleNamespace(id=i) for i in ids]),
    )
    chips = [
        list(range(i, i + cores_per_chip)) for i in range(0, cores, cores_per_chip)
    ]
    topology = ChipTopology(chips, list(range(cores)))
    ranks = list(range(cores))
    ep_group = SimpleNamespace(ranks=ranks, world_size=cores)
    tp_group = SimpleNamespace(ranks=ranks if tp_ranks is None else list(tp_ranks))
    built = Mock(name="built_op")

    monkeypatch.setenv("TPU_SMALL_ALL_REDUCE_MAX_ROWS", str(MAX_ROWS))
    monkeypatch.setattr(op, "_armed", None)
    monkeypatch.setattr(op, "_refused", None)
    monkeypatch.setattr(op, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(op, "get_chip_topology", lambda: topology)
    monkeypatch.setattr(op, "_chip_version", lambda: chip)
    monkeypatch.setattr(
        op,
        "_agreed_reason",
        (lambda r: r) if agreed_override is None else (lambda _r: agreed_override),
    )
    monkeypatch.setattr(op, "build_ep_mesh", lambda axis_name=op.EP_AXIS_NAME: mesh)
    monkeypatch.setattr(op, "ep_mesh_index", lambda: 3)
    monkeypatch.setattr(op, "_build_all_reduce", lambda m, max_rows: built)
    monkeypatch.setattr(dist, "get_world_size", lambda: cores)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp_group)
    real_tensor = torch.tensor
    monkeypatch.setattr(
        torch, "tensor", lambda *a, device=None, **k: real_tensor(*a, **k)
    )
    return built


@pytest.mark.parametrize(
    "device_ids",
    [
        list(range(16)),
        # Rank-ordered TPU v7x mesh under DCP > 1 keeps (2k, 2k + 1) on one chip.
        [0, 1, 4, 5, 6, 7, 2, 3, 8, 9, 12, 13, 14, 15, 10, 11],
    ],
    ids=["ascending", "dcp_rank_order"],
)
def test_prebuild_arms_paired_16_core_v7x(monkeypatch, device_ids):
    built = _mock_prebuild_env(monkeypatch, device_ids=device_ids)
    try:
        assert op.prebuild() is True
        assert op._armed is not None
        assert op._armed.op is built
        assert op._armed.num_cores == 16
        assert op._armed.max_rows == MAX_ROWS
    finally:
        op.reset()


@pytest.mark.parametrize(
    "overrides",
    [
        {"cores": 8},
        {"cores": 32},
        {"cores_per_chip": 1},
        {"chip": pltpu.ChipVersion.TPU_V6E},
        {"tp_ranks": list(range(8))},
        {"agreed_override": "ranks disagree"},
        {"device_ids": [0, 2, 1, 3, *range(4, 16)]},
    ],
    ids=[
        "8_cores",
        "32_cores",
        "1_core_per_chip",
        "v6e",
        "tp_ne_ep",
        "rank_disagree",
        "unpaired_mesh",
    ],
)
def test_prebuild_refuses_unsupported_configs(monkeypatch, overrides):
    _mock_prebuild_env(monkeypatch, **overrides)
    try:
        assert op.prebuild() is False
        assert op._armed is None
    finally:
        op.reset()


@pytest.mark.parametrize(
    "form,rows",
    [
        ("oneshot", "1"),
        ("hier_2stage", "9"),
    ],
)
def test_small_all_reduce_forms_interpret(form, rows):
    """Run Pallas kernels in TPU interpret mode on 16 host CPU devices."""
    script = Path(__file__).with_name("small_ar_interpret_check.py")
    env = dict(os.environ, JAX_PLATFORMS="cpu", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env.pop("XLA_FLAGS", None)
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--cores",
            "16",
            "--forms",
            form,
            "--rows",
            rows,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, (proc.stdout[-3000:], proc.stderr[-3000:])
    lines = [json.loads(s) for s in proc.stdout.splitlines() if s.startswith("{")]
    assert len(lines) == 1
    assert lines[0]["ok"] and lines[0]["det"] and lines[0]["same_all_cores"]
