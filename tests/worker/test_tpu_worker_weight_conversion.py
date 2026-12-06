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
"""CPU unit tests for TPUWorker RL weight conversion RPCs."""

from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

from tests.weight_sync._fakes import Qwen2ForCausalLM
from vllm_torchtpu.weight_sync.weight_conversion import (
    SCHEMA_VERSION,
    validate_manifest,
)
from vllm_torchtpu.weight_sync.weight_installer import (
    ShardingCoords,
    extract_sharding_map,
    slice_tensor_for_shard,
    stage_converted_weights,
)
from vllm_torchtpu.worker import tpu_worker as _TW_MOD
from vllm_torchtpu.worker.tpu_worker import TPUWorker


@contextmanager
def _mock_parallel_state(
    *,
    tp_size: int = 1,
    tp_rank: int = 0,
    dp_size: int = 1,
    dp_rank: int = 0,
    ep_size: int = 1,
    ep_rank: int = 0,
):
    """Patch vLLM parallel_state accessors on ``_TW_MOD`` for unit tests."""
    dp_group = SimpleNamespace(world_size=dp_size, rank_in_group=dp_rank)
    ep_group = SimpleNamespace(world_size=ep_size, rank_in_group=ep_rank)
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                _TW_MOD, "get_tensor_model_parallel_world_size", return_value=tp_size
            )
        )
        stack.enter_context(
            patch.object(
                _TW_MOD, "get_tensor_model_parallel_rank", return_value=tp_rank
            )
        )
        stack.enter_context(
            patch.object(_TW_MOD, "get_dp_group", return_value=dp_group)
        )
        stack.enter_context(
            patch.object(_TW_MOD, "get_ep_group", return_value=ep_group)
        )
        yield


class _SimpleParamModel(nn.Module):
    def __init__(self, params: dict[str, torch.Tensor]):
        super().__init__()
        for name, tensor in params.items():
            self.register_parameter(name, nn.Parameter(tensor.clone()))


def _make_worker(
    model: nn.Module,
    *,
    rank: int = 0,
    tp_size: int = 1,
    dp_size: int = 1,
    dp_rank: int | None = None,
    enable_ep: bool = False,
    ep_size: int = 0,
    model_config: object | None = None,
) -> TPUWorker:
    worker = TPUWorker.__new__(TPUWorker)
    worker.rank = rank
    worker.local_rank = rank
    worker._dp_rank = dp_rank or 0
    worker._dp_size = dp_size
    worker.parallel_config = SimpleNamespace(
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        data_parallel_size=dp_size,
        data_parallel_rank=dp_rank,
        enable_expert_parallel=enable_ep,
        expert_parallel_size=ep_size,
    )
    worker.model_config = model_config
    worker.vllm_config = None
    worker.model_runner = MagicMock()
    worker.model_runner.get_model.return_value = model
    return worker


def _manifest_json(
    rules: list[dict],
    *,
    stripes: dict[str, int] | None = None,
    tied_keys: list[list[str]] | None = None,
) -> str:
    return json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "expert_axis_grouped": False,
            "stripes": stripes or {},
            "tied_keys": tied_keys or [],
            "dropped_keys": [],
            "rules": rules,
        }
    )


def test_get_weight_mapping_manifest_returns_valid_json() -> None:
    model = Qwen2ForCausalLM(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_heads=4,
        num_kv_heads=2,
        tp_size=1,
    )
    manifest = json.loads(_make_worker(model, tp_size=1).get_weight_mapping_manifest())
    validate_manifest(manifest)
    assert ["model.embed_tokens.weight", "lm_head.weight"] in manifest["tied_keys"]
    targets = {k for r in manifest["rules"] for k in r["target_keys"]}
    assert {
        "model.layers.0.self_attn.qkv_proj.weight",
        "model.layers.0.mlp.gate_up_proj.weight",
    } <= targets


def test_apply_converted_weights_replicated_preserves_buffer_identity() -> None:
    model = _SimpleParamModel({"w": torch.zeros(4, 8, dtype=torch.bfloat16)})
    ptr_before = model.w.data.data_ptr()
    m = _manifest_json(
        [
            {
                "source_keys": ["w"],
                "target_keys": ["w"],
                "ops": [],
                "sharding": [None, None],
            }
        ]
    )
    new_w = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    with _mock_parallel_state():
        _make_worker(model).apply_converted_weights({"w": new_w}, manifest_json=m)
    assert model.w.data.data_ptr() == ptr_before
    assert torch.equal(model.w.data, new_w)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_apply_converted_weights_tp_multi_rank(tp_size: int) -> None:
    g_w = torch.arange(tp_size * 4 * 8, dtype=torch.bfloat16).reshape(tp_size * 4, 8)
    m = _manifest_json(
        [
            {
                "source_keys": ["w"],
                "target_keys": ["w"],
                "ops": [],
                "sharding": ["tp", None],
            }
        ],
        stripes={"tp_size": tp_size},
    )
    for r in range(tp_size):
        model = _SimpleParamModel({"w": torch.zeros(4, 8, dtype=torch.bfloat16)})
        with _mock_parallel_state(tp_size=tp_size, tp_rank=r):
            _make_worker(model, rank=r, tp_size=tp_size).apply_converted_weights(
                {"w": g_w}, manifest_json=m
            )
        assert torch.equal(model.w.data, g_w[r * 4 : (r + 1) * 4])


def test_apply_converted_weights_ep_and_moe_tp_axes() -> None:
    ep_size, moe_tp_size = 2, 2
    g_w = torch.arange(4 * 8 * 6, dtype=torch.bfloat16).reshape(4, 8, 6)
    m = _manifest_json(
        [
            {
                "source_keys": ["e"],
                "target_keys": ["e"],
                "ops": [],
                "sharding": ["ep", "moe_tp", None],
            }
        ],
        stripes={"tp_size": 2, "ep_size": ep_size, "moe_tp_size": moe_tp_size},
    )
    for g_rank in range(ep_size * moe_tp_size):
        ep_r, mtp_r = divmod(g_rank, moe_tp_size)
        model = _SimpleParamModel({"e": torch.zeros(2, 4, 6, dtype=torch.bfloat16)})
        w = _make_worker(
            model,
            rank=g_rank,
            tp_size=2,
            dp_size=2,
            dp_rank=ep_r,
            enable_ep=True,
            ep_size=ep_size,
        )
        with _mock_parallel_state(
            tp_size=2,
            tp_rank=mtp_r,
            dp_size=2,
            dp_rank=ep_r,
            ep_size=ep_size,
            ep_rank=ep_r,
        ):
            w.apply_converted_weights({"e": g_w}, manifest_json=m)
        assert torch.equal(
            model.e.data, g_w[ep_r * 2 : (ep_r + 1) * 2, mtp_r * 4 : (mtp_r + 1) * 4]
        )


def test_tied_keys_dedup_canonical_order_and_mismatch() -> None:
    model = nn.Module()
    shared = nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    model.a = shared
    model.b = shared
    m = _manifest_json(
        [
            {
                "source_keys": ["a"],
                "target_keys": ["a"],
                "ops": [],
                "sharding": [None, None],
            }
        ],
        tied_keys=[["a", "b"]],
    )
    t1 = torch.ones(4, 4, dtype=torch.bfloat16)
    staged = stage_converted_weights(
        model, {"a": t1, "b": t1.clone()}, m, ShardingCoords()
    )
    assert len(staged) == 1 and torch.equal(staged[0][1], t1)

    # Alias mismatch raises ValueError
    with pytest.raises(ValueError, match="Tied parameter"):
        stage_converted_weights(model, {"a": t1, "b": t1 * 2}, m, ShardingCoords())

    # Direct weight_installer helpers
    smap = extract_sharding_map(json.loads(m))
    assert smap["a"] == [None, None]
    assert torch.equal(
        slice_tensor_for_shard("a", t1, [None, None], ShardingCoords()), t1
    )


def test_apply_converted_weights_error_checks() -> None:
    model = _SimpleParamModel({"w": torch.zeros(4, 8, dtype=torch.bfloat16)})
    m = _manifest_json(
        [
            {
                "source_keys": ["w"],
                "target_keys": ["w"],
                "ops": [],
                "sharding": [None, None],
            }
        ]
    )
    worker = _make_worker(model)
    with _mock_parallel_state():
        with pytest.raises(ValueError, match="missing="):
            worker.apply_converted_weights({}, manifest_json=m)
        with pytest.raises(ValueError, match="unexpected="):
            worker.apply_converted_weights(
                {"w": torch.zeros(4, 8, dtype=torch.bfloat16), "extra": torch.zeros(1)},
                manifest_json=m,
            )
        with pytest.raises(ValueError, match="Shape mismatch"):
            worker.apply_converted_weights(
                {"w": torch.zeros(2, 8, dtype=torch.bfloat16)}, manifest_json=m
            )
        with pytest.raises(ValueError, match="Dtype mismatch"):
            worker.apply_converted_weights(
                {"w": torch.zeros(4, 8, dtype=torch.float32)}, manifest_json=m
            )

        m_bad_ax = _manifest_json(
            [
                {
                    "source_keys": ["w"],
                    "target_keys": ["w"],
                    "ops": [],
                    "sharding": ["bogus", None],
                }
            ]
        )
        with pytest.raises(ValueError, match="Unsupported sharding axis"):
            worker.apply_converted_weights(
                {"w": torch.zeros(4, 8, dtype=torch.bfloat16)}, manifest_json=m_bad_ax
            )

    m_indiv = _manifest_json(
        [
            {
                "source_keys": ["w"],
                "target_keys": ["w"],
                "ops": [],
                "sharding": ["tp", None],
            }
        ],
        stripes={"tp_size": 3},
    )
    with (
        _mock_parallel_state(tp_size=3, tp_rank=0),
        pytest.raises(ValueError, match="not divisible"),
    ):
        _make_worker(model, tp_size=3).apply_converted_weights(
            {"w": torch.zeros(4, 8, dtype=torch.bfloat16)}, manifest_json=m_indiv
        )


def test_apply_converted_weights_tpu_sync_and_fresh_buffer() -> None:
    model = _SimpleParamModel({"w": torch.zeros(4, 8, dtype=torch.bfloat16)})
    m = _manifest_json(
        [
            {
                "source_keys": ["w"],
                "target_keys": ["w"],
                "ops": [],
                "sharding": [None, None],
            }
        ]
    )
    with (
        _mock_parallel_state(),
        patch.object(_TW_MOD.utils, "synchronize_tensors") as mock_sync,
    ):
        _make_worker(model).apply_converted_weights(
            {"w": torch.ones(4, 8, dtype=torch.bfloat16)}, manifest_json=m
        )
        mock_sync.assert_not_called()

    # Fake TPU shard + TPU param.data triggers fresh_buffer AND synchronize_tensors
    fake_shard = MagicMock(spec=torch.Tensor)
    fake_shard.device = SimpleNamespace(type="tpu")
    fresh = torch.ones(4, 8, dtype=torch.bfloat16)
    fake_param_data = MagicMock(spec=torch.Tensor)
    fake_param_data.device = SimpleNamespace(type="tpu")
    fake_param = SimpleNamespace(data=fake_param_data)
    with (
        _mock_parallel_state(),
        patch(
            "vllm_torchtpu.weight_sync.weight_installer.stage_converted_weights",
            return_value=[(fake_param, fake_shard)],
        ),
        patch.object(_TW_MOD.utils, "fresh_buffer", return_value=fresh) as mock_fb,
        patch.object(_TW_MOD.utils, "synchronize_tensors") as mock_sync,
    ):
        _make_worker(model).apply_converted_weights({"w": fresh}, manifest_json=m)
        mock_fb.assert_called_once_with(fake_shard)
        fake_param_data.copy_.assert_called_once_with(fresh)
        mock_sync.assert_called_once_with([fake_param_data], wait=True)

    # Real RPC path: non-contiguous CPU shard -> TPU param.data skips
    # fresh_buffer, copies contiguous CPU tensor, and still syncs TPU param.
    cpu_shard = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4).t()
    assert not cpu_shard.is_contiguous()
    fake_tpu_param_data = MagicMock(spec=torch.Tensor)
    fake_tpu_param_data.device = SimpleNamespace(type="tpu")
    fake_tpu_param = SimpleNamespace(data=fake_tpu_param_data)
    with (
        _mock_parallel_state(),
        patch(
            "vllm_torchtpu.weight_sync.weight_installer.stage_converted_weights",
            return_value=[(fake_tpu_param, cpu_shard)],
        ),
        patch.object(_TW_MOD.utils, "fresh_buffer") as mock_fb,
        patch.object(_TW_MOD.utils, "synchronize_tensors") as mock_sync,
    ):
        _make_worker(model).apply_converted_weights({"w": cpu_shard}, manifest_json=m)
        mock_fb.assert_not_called()
        fake_tpu_param_data.copy_.assert_called_once()
        copied = fake_tpu_param_data.copy_.call_args.args[0]
        assert copied.is_contiguous()
        assert torch.equal(copied, cpu_shard)
        mock_sync.assert_called_once_with([fake_tpu_param_data], wait=True)


def test_resolve_sharding_coords_uses_binding_and_validates_ep() -> None:
    """Uses init_device DP binding directly and rejects dense-EP / dp_group drift."""
    worker = _make_worker(nn.Module(), tp_size=2, dp_size=2, dp_rank=1, enable_ep=False)
    with _mock_parallel_state(tp_size=2, tp_rank=1):
        coords = _TW_MOD._resolve_sharding_coords(worker)
    assert coords == ShardingCoords(
        tp_rank=1,
        tp_size=2,
        dp_rank=1,
        dp_size=2,
        ep_rank=0,
        ep_size=1,
        moe_tp_rank=1,
        moe_tp_size=2,
    )

    dense_ep = _make_worker(
        nn.Module(),
        tp_size=2,
        enable_ep=True,
        ep_size=2,
        model_config=SimpleNamespace(is_moe=False),
    )
    with (
        _mock_parallel_state(tp_size=2, tp_rank=0),
        pytest.raises(ValueError, match="not supported for dense models"),
    ):
        _TW_MOD._resolve_sharding_coords(dense_ep)

    bad_dp = _make_worker(
        nn.Module(), tp_size=2, dp_size=2, dp_rank=0, enable_ep=True, ep_size=4
    )
    with (
        _mock_parallel_state(
            tp_size=2, tp_rank=0, dp_size=2, dp_rank=1, ep_size=4, ep_rank=2
        ),
        pytest.raises(ValueError, match="does not match dp_group"),
    ):
        _TW_MOD._resolve_sharding_coords(bad_dp)


@pytest.mark.parametrize(
    ("tp_size", "dp_size", "ep_size"),
    [(2, 4, 2), (2, 2, 4)],
)
def test_resolve_sharding_coords_bijective(
    tp_size: int, dp_size: int, ep_size: int
) -> None:
    world_size = tp_size * dp_size
    moe_tp_size = world_size // ep_size
    seen = set()
    for g_rank in range(world_size):
        tp_rank = g_rank % tp_size
        dp_rank = g_rank // tp_size
        ep_rank = g_rank // moe_tp_size
        worker = _make_worker(
            nn.Module(),
            rank=g_rank,
            tp_size=tp_size,
            dp_size=dp_size,
            dp_rank=dp_rank,
            enable_ep=True,
            ep_size=ep_size,
        )
        with _mock_parallel_state(
            tp_size=tp_size,
            tp_rank=tp_rank,
            dp_size=dp_size,
            dp_rank=dp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
        ):
            coords = _TW_MOD._resolve_sharding_coords(worker)
            assert coords.ep_rank == ep_rank
            assert coords.moe_tp_rank == g_rank % moe_tp_size
            assert coords.dp_rank == dp_rank and coords.dp_size == dp_size
            seen.add((coords.ep_rank, coords.moe_tp_rank))
            assert coords.ep_size == ep_size and coords.moe_tp_size == moe_tp_size
    assert len(seen) == world_size
