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
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import GemmaRMSNorm

from tests.weight_sync._fakes import Qwen2ForCausalLM
from vllm_torchtpu.additional_config_flags import FOLD_GEMMA_RMSNORM_WEIGHT_KEY
from vllm_torchtpu.distributed.sequence_parallel import SequenceParallelLinear
from vllm_torchtpu.layers.adapter.layernorm import TpuGemmaRMSNorm
from vllm_torchtpu.megakernel.adapter import MegakernelUnsupported
from vllm_torchtpu.weight_sync.weight_conversion import (
    SCHEMA_VERSION,
    validate_manifest,
)
from vllm_torchtpu.weight_sync.weight_installer import (
    ShardingCoords,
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


def _write_safetensors(
    tmp_path: Path, tensors: dict[str, torch.Tensor], name: str = "weights.safetensors"
) -> str:
    path = tmp_path / name
    seen_storages: set[int] = set()
    serializable: dict[str, torch.Tensor] = {}
    for k, t in tensors.items():
        ct = t.detach().cpu().contiguous()
        ptr = ct.untyped_storage().data_ptr()
        if ct.nbytes > 0 and ptr in seen_storages:
            ct = ct.clone()
        seen_storages.add(ct.untyped_storage().data_ptr())
        serializable[k] = ct
    save_file(serializable, str(path))
    return str(path)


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


def test_apply_converted_weights_replicated_preserves_buffer_identity(
    tmp_path: Path,
) -> None:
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
    weights_path = _write_safetensors(tmp_path, {"w": new_w})
    with _mock_parallel_state():
        _make_worker(model).apply_converted_weights(weights_path, manifest_json=m)
    assert model.w.data.data_ptr() == ptr_before
    assert torch.equal(model.w.data, new_w)


def test_apply_converted_weights_generates_manifest_when_omitted(
    tmp_path: Path,
) -> None:
    model = Qwen2ForCausalLM(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_heads=4,
        num_kv_heads=2,
        tp_size=1,
    )
    worker = _make_worker(model, tp_size=1)
    with torch.no_grad():
        for _, param in model.named_parameters():
            param.zero_()
    ref_model = Qwen2ForCausalLM(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_heads=4,
        num_kv_heads=2,
        tp_size=1,
    )
    with torch.no_grad():
        for idx, (_, p) in enumerate(ref_model.named_parameters()):
            p.fill_(float(idx + 1))
    converted = {name: p.detach().clone() for name, p in ref_model.named_parameters()}
    weights_path = _write_safetensors(tmp_path, converted)
    with _mock_parallel_state(tp_size=1, tp_rank=0):
        worker.apply_converted_weights(weights_path)
    for name, ref_p in ref_model.named_parameters():
        assert torch.equal(dict(model.named_parameters())[name].data, ref_p.data)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_apply_converted_weights_tp_multi_rank(tmp_path: Path, tp_size: int) -> None:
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
    weights_path = _write_safetensors(tmp_path, {"w": g_w})
    for r in range(tp_size):
        model = _SimpleParamModel({"w": torch.zeros(4, 8, dtype=torch.bfloat16)})
        with _mock_parallel_state(tp_size=tp_size, tp_rank=r):
            _make_worker(model, rank=r, tp_size=tp_size).apply_converted_weights(
                weights_path, manifest_json=m
            )
        assert torch.equal(model.w.data, g_w[r * 4 : (r + 1) * 4])


def test_apply_converted_weights_ep_and_moe_tp_axes(tmp_path: Path) -> None:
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
    weights_path = _write_safetensors(tmp_path, {"e": g_w})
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
            w.apply_converted_weights(weights_path, manifest_json=m)
        assert torch.equal(
            model.e.data, g_w[ep_r * 2 : (ep_r + 1) * 2, mtp_r * 4 : (mtp_r + 1) * 4]
        )


def test_apply_converted_weights_error_checks(tmp_path: Path) -> None:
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
    empty_path = _write_safetensors(tmp_path, {}, "empty.safetensors")
    extra_path = _write_safetensors(
        tmp_path,
        {"w": torch.zeros(4, 8, dtype=torch.bfloat16), "extra": torch.zeros(1)},
        "extra.safetensors",
    )
    bad_shape_path = _write_safetensors(
        tmp_path, {"w": torch.zeros(2, 8, dtype=torch.bfloat16)}, "shape.safetensors"
    )
    bad_dtype_path = _write_safetensors(
        tmp_path, {"w": torch.zeros(4, 8, dtype=torch.float32)}, "dtype.safetensors"
    )
    ok_path = _write_safetensors(
        tmp_path, {"w": torch.zeros(4, 8, dtype=torch.bfloat16)}, "ok.safetensors"
    )

    with _mock_parallel_state():
        with pytest.raises(ValueError, match="missing="):
            worker.apply_converted_weights(empty_path, manifest_json=m)
        with pytest.raises(ValueError, match="unexpected="):
            worker.apply_converted_weights(extra_path, manifest_json=m)
        with pytest.raises(ValueError, match="Shape mismatch"):
            worker.apply_converted_weights(bad_shape_path, manifest_json=m)
        with pytest.raises(ValueError, match="Dtype mismatch"):
            worker.apply_converted_weights(bad_dtype_path, manifest_json=m)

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
            worker.apply_converted_weights(ok_path, manifest_json=m_bad_ax)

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
            ok_path, manifest_json=m_indiv
        )


def test_apply_converted_weights_guards_megakernel_and_syncs_per_param(
    tmp_path: Path,
) -> None:
    model = _SimpleParamModel(
        {
            "w1": torch.zeros(4, 8, dtype=torch.bfloat16),
            "w2": torch.zeros(4, 8, dtype=torch.bfloat16),
        }
    )
    m = _manifest_json(
        [
            {
                "source_keys": ["w1"],
                "target_keys": ["w1"],
                "ops": [],
                "sharding": [None, None],
            },
            {
                "source_keys": ["w2"],
                "target_keys": ["w2"],
                "ops": [],
                "sharding": [None, None],
            },
        ]
    )
    t1 = torch.ones(4, 8, dtype=torch.bfloat16)
    t2 = torch.full((4, 8), 2.0, dtype=torch.bfloat16)
    weights_path = _write_safetensors(tmp_path, {"w1": t1, "w2": t2})

    # Active megakernel raises before reading or mutating any weights.
    mk_worker = _make_worker(model)
    mk_worker.model_runner._megakernel = SimpleNamespace(serving=True)
    with _mock_parallel_state(), pytest.raises(MegakernelUnsupported):
        mk_worker.apply_converted_weights(weights_path, manifest_json=m)
    assert torch.equal(model.w1.data, torch.zeros(4, 8, dtype=torch.bfloat16))

    # So do sequence-parallel linears, whose replicas of the other ranks'
    # shards the update would leave stale.
    sp_linear = SequenceParallelLinear.__new__(SequenceParallelLinear)
    nn.Module.__init__(sp_linear)
    sp_worker = _make_worker(nn.Sequential(model, sp_linear))
    with _mock_parallel_state(), pytest.raises(NotImplementedError, match="stale"):
        sp_worker.apply_converted_weights(weights_path, manifest_json=m)
    assert torch.equal(model.w1.data, torch.zeros(4, 8, dtype=torch.bfloat16))

    # CPU params do not invoke synchronize_tensors.
    with (
        _mock_parallel_state(),
        patch.object(_TW_MOD.utils, "synchronize_tensors") as mock_sync,
    ):
        _make_worker(model).apply_converted_weights(weights_path, manifest_json=m)
        mock_sync.assert_not_called()

    # Non-contiguous CPU shard -> TPU param.data syncs each parameter in loop.
    cpu_shard = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4).t()
    assert not cpu_shard.is_contiguous()
    events: list[str] = []
    p1_data = MagicMock(spec=torch.Tensor)
    p1_data.device = SimpleNamespace(type="tpu")
    p2_data = MagicMock(spec=torch.Tensor)
    p2_data.device = SimpleNamespace(type="tpu")
    p1_data.copy_.side_effect = lambda _src: events.append("copy:p1")
    p2_data.copy_.side_effect = lambda _src: events.append("copy:p2")

    def _record_sync(tensors: list[object], *, wait: bool = False) -> None:
        assert wait is True
        assert len(tensors) == 1
        tag = "p1" if tensors[0] is p1_data else "p2"
        events.append(f"sync:{tag}")

    with (
        _mock_parallel_state(),
        patch(
            "vllm_torchtpu.weight_sync.weight_installer.stage_converted_weights",
            return_value=[
                (SimpleNamespace(data=p1_data), cpu_shard),
                (SimpleNamespace(data=p2_data), t2),
            ],
        ),
        patch.object(_TW_MOD.utils, "synchronize_tensors", side_effect=_record_sync),
    ):
        _make_worker(model).apply_converted_weights(weights_path, manifest_json=m)
        assert p1_data.copy_.call_args.args[0].is_contiguous()
        assert torch.equal(p1_data.copy_.call_args.args[0], cpu_shard)
        assert events == ["copy:p1", "sync:p1", "copy:p2", "sync:p2"]


def test_resolve_sharding_coords_uses_binding_and_ep_dp_group() -> None:
    """Uses binding DP without EP and get_dp_group() under EP (permuted Ray)."""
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

    # Under EP, Ray may permute worker._dp_rank relative to get_dp_group();
    # _resolve_sharding_coords must read dp_size/dp_rank from get_dp_group().
    permuted_dp = _make_worker(
        nn.Module(), tp_size=2, dp_size=2, dp_rank=0, enable_ep=True, ep_size=4
    )
    with _mock_parallel_state(
        tp_size=2, tp_rank=0, dp_size=2, dp_rank=1, ep_size=4, ep_rank=2
    ):
        ep_coords = _TW_MOD._resolve_sharding_coords(permuted_dp)
    assert ep_coords == ShardingCoords(
        tp_rank=0,
        tp_size=2,
        dp_rank=1,
        dp_size=2,
        ep_rank=2,
        ep_size=4,
        moe_tp_rank=0,
        moe_tp_size=1,
    )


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


def test_apply_converted_weights_rejects_folded_gemma_rmsnorm_with_external_manifest(
    tmp_path: Path,
) -> None:
    """Caller-supplied manifests bypass manifest generation, so weight install
    must still fail closed on pre-folded TpuGemmaRMSNorm layers."""
    m = _manifest_json(
        [
            {
                "source_keys": ["norm.weight"],
                "target_keys": ["norm.weight"],
                "ops": [],
                "sharding": [None],
            }
        ]
    )
    new_weight = torch.full((16,), 0.75, dtype=torch.bfloat16)
    weights_path = _write_safetensors(tmp_path, {"norm.weight": new_weight})

    with set_current_vllm_config(
        VllmConfig(
            device_config=DeviceConfig("cpu"),
            additional_config={FOLD_GEMMA_RMSNORM_WEIGHT_KEY: True},
        )
    ):
        norm = GemmaRMSNorm(16).to(torch.bfloat16)
    assert isinstance(norm, TpuGemmaRMSNorm)
    with torch.no_grad():
        norm.weight.fill_(0.25)
    norm.process_weights_after_loading()
    assert norm._folded_weight is not None
    orig_weight = norm.weight.detach().clone()
    orig_folded = norm._folded_weight.detach().clone()

    folded_model = nn.Module()
    folded_model.norm = norm
    # Install guard fails closed before opening/reading any safetensors file.
    with (
        _mock_parallel_state(),
        pytest.raises(NotImplementedError, match=FOLD_GEMMA_RMSNORM_WEIGHT_KEY),
    ):
        _make_worker(folded_model).apply_converted_weights(
            str(tmp_path / "missing.safetensors"), manifest_json=m
        )
    with (
        _mock_parallel_state(),
        pytest.raises(NotImplementedError, match=FOLD_GEMMA_RMSNORM_WEIGHT_KEY),
    ):
        _make_worker(folded_model).apply_converted_weights(
            weights_path, manifest_json=m
        )
    assert torch.equal(norm.weight, orig_weight)
    assert torch.equal(norm._folded_weight, orig_folded)

    # Direct stage_converted_weights() and TpuGemmaRMSNorm subclasses also fail closed.
    with pytest.raises(NotImplementedError, match=FOLD_GEMMA_RMSNORM_WEIGHT_KEY):
        stage_converted_weights(
            folded_model, {"norm.weight": new_weight}, m, ShardingCoords()
        )

    class _SubNorm(TpuGemmaRMSNorm):
        pass

    with set_current_vllm_config(
        VllmConfig(
            device_config=DeviceConfig("cpu"),
            additional_config={FOLD_GEMMA_RMSNORM_WEIGHT_KEY: True},
        )
    ):
        sub_norm = _SubNorm(16).to(torch.bfloat16)
    sub_model = nn.Module()
    sub_model.norm = sub_norm
    with pytest.raises(NotImplementedError, match=FOLD_GEMMA_RMSNORM_WEIGHT_KEY):
        stage_converted_weights(
            sub_model, {"norm.weight": new_weight}, m, ShardingCoords()
        )

    # Negative control: unfolded TpuGemmaRMSNorm still installs in place.
    with set_current_vllm_config(
        VllmConfig(
            device_config=DeviceConfig("cpu"),
            additional_config={FOLD_GEMMA_RMSNORM_WEIGHT_KEY: False},
        )
    ):
        unfolded_norm = GemmaRMSNorm(16).to(torch.bfloat16)
    assert isinstance(unfolded_norm, TpuGemmaRMSNorm)
    unfolded_norm.process_weights_after_loading()
    assert unfolded_norm._folded_weight is None
    unfolded_model = nn.Module()
    unfolded_model.norm = unfolded_norm
    with _mock_parallel_state():
        _make_worker(unfolded_model).apply_converted_weights(
            weights_path, manifest_json=m
        )
    assert torch.equal(unfolded_norm.weight, new_weight)
