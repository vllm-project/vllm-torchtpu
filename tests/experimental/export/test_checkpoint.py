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

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import portpicker
import pytest
import torch
import torch.nn as nn
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import GateLinear

from vllm_torchtpu.experimental.export import checkpoint, tpu_lowering
from vllm_torchtpu.layers.adapter.gate_linear import (
    BF16X3_WEIGHT_BUFFER,
    TpuGateLinear,
)

_TP2 = {"data": 1, "model": 2}


def _spec(
    name: str, shape: list[int], dtype: str, sharding: list[Any]
) -> dict[str, Any]:
    return {"name": name, "shape": shape, "dtype": dtype, "sharding": sharding}


def test_shard_shape_divides_sharded_dims() -> None:
    spec = _spec("w", [8, 6], "bf16", ["model", None])
    assert checkpoint.shard_shape(spec, _TP2) == [4, 6]
    assert checkpoint.shard_shape(_spec("s", [], "i64", []), _TP2) == []


def test_local_tensors_ties_lm_head_to_the_embedding() -> None:
    model = nn.Module()
    model.register_parameter("w", nn.Parameter(torch.zeros(2)))
    model.register_buffer("b", torch.ones(1))
    tensors = checkpoint.local_tensors(model)
    assert set(tensors) == {"w", "b"}

    tied = nn.Module()
    tied.model = nn.Module()
    tied.model.embed_tokens = nn.Embedding(4, 2)
    tensors = checkpoint.local_tensors(tied)
    assert tensors["lm_head.weight"] is tensors["model.embed_tokens.weight"]


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2, torch.int64]
)
def test_to_numpy_keeps_the_bytes(dtype: torch.dtype) -> None:
    t = torch.arange(6, dtype=torch.float32).reshape(2, 3).to(dtype)
    array = checkpoint.to_numpy(t)
    assert array.shape == (2, 3)
    assert array.tobytes() == t.contiguous().view(torch.uint8).numpy().tobytes()


def test_checkpoint_shards_reshapes_per_device_constants() -> None:
    inputs = [
        _spec("w", [8, 6], "bf16", ["model", None]),
        _spec("start", [2], "i64", ["model"]),
        _spec("pad", [], "i64", []),
    ]
    tensors = {
        "w": torch.ones(4, 6, dtype=torch.bfloat16),
        "start": torch.tensor(75968, dtype=torch.int64),
        "pad": torch.tensor(0, dtype=torch.int64),
    }
    shards = checkpoint.checkpoint_shards(inputs, tensors, _TP2)
    assert [s.shape for s in shards] == [(4, 6), (1,), ()]
    assert shards[1].tolist() == [75968]


def test_checkpoint_shards_rejects_mismatches() -> None:
    inputs = [_spec("w", [8, 6], "bf16", ["model", None])]
    with pytest.raises(KeyError, match="not in the loaded model"):
        checkpoint.checkpoint_shards(inputs, {}, _TP2)
    with pytest.raises(ValueError, match="dtype f32"):
        checkpoint.checkpoint_shards(inputs, {"w": torch.ones(4, 6)}, _TP2)
    with pytest.raises(ValueError, match="shard shape"):
        checkpoint.checkpoint_shards(
            inputs, {"w": torch.ones(8, 6, dtype=torch.bfloat16)}, _TP2
        )


def _load(gate: TpuGateLinear, weight: torch.Tensor) -> TpuGateLinear:
    gate.weight.weight_loader(gate.weight, weight)
    gate.quant_method.process_weights_after_loading(gate)
    return gate


@pytest.mark.usefixtures("tensor_parallel_group")
@pytest.mark.parametrize("weight_values", ["bf16-values", "non-finite"])
def test_a_gate_loaded_without_a_split_gets_one_built_from_its_weight(
    weight_values: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gate loaded with these weights builds no split, but the artifact traced
    with dummy weights reads one: the checkpoint saves `bf16(W)` as its first
    term and two zero terms, which sum back to W."""
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        gate = GateLinear(
            256, 32, bias=False, params_dtype=torch.float32,
            out_dtype=torch.float32, prefix="gate",
        )  # fmt: skip
    assert type(gate) is TpuGateLinear
    name = f"gate.{BF16X3_WEIGHT_BUFFER}"
    model = nn.Module()
    # The dummy-weight load the artifact is traced with builds the split.
    generator = torch.Generator().manual_seed(0)
    model.gate = _load(
        gate, torch.empty(32, 256).uniform_(-1e-3, 1e-3, generator=generator)
    )
    split = checkpoint.local_tensors(model)[name]
    spec = _spec(
        name, list(split.shape), tpu_lowering.dtype_name(split.dtype),
        [None, None, None],
    )  # fmt: skip
    inputs = [dict(spec, arg_index=0)]
    meta = {
        "functions": {"abstract_params": {"default": {"inputs": inputs}}},
        "mesh": {"axis_names": list(_TP2), "mesh_shape": list(_TP2.values())},
    }
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    weight = torch.randn(32, 256, generator=generator).bfloat16().float()
    if weight_values == "non-finite":
        weight[3, 7] = float("inf")
    _load(gate, weight)
    assert name not in checkpoint.local_tensors(model)
    saved = []
    monkeypatch.setattr(
        checkpoint,
        "save_checkpoint",
        lambda inputs, shards, sizes, data_dir: saved.extend(shards),
    )

    checkpoint.save_model_checkpoint(
        checkpoint.local_tensors(model), str(tmp_path), str(tmp_path / "data")
    )

    [terms] = [torch.from_numpy(shard.astype(np.float32)) for shard in saved]
    assert torch.equal(terms[0], weight)
    assert not terms[1:].any()
    assert torch.equal(terms.sum(0), weight)


def test_a_router_split_the_model_has_is_kept() -> None:
    name = f"gate.{BF16X3_WEIGHT_BUFFER}"
    inputs = [_spec(name, [3, 4, 8], "bf16", [None, None, None])]
    split = torch.ones(3, 4, 8, dtype=torch.bfloat16)
    assert checkpoint.fill_router_splits(inputs, {name: split})[name] is split


def test_a_missing_router_split_is_built_from_an_fp32_weight() -> None:
    name = f"gate.{BF16X3_WEIGHT_BUFFER}"
    inputs = [_spec(name, [3, 4, 8], "bf16", [None, None, None])]
    weight = torch.randn(4, 8, generator=torch.Generator().manual_seed(0))
    tensors = checkpoint.fill_router_splits(inputs, {"gate.weight": weight})
    assert torch.equal(tensors[name].double().sum(0), weight.double())


_WEIGHT = torch.randn(4, 8, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize(
    "loaded",
    [{}, {"gate.weight": _WEIGHT.bfloat16()}, {"gate.weight": _WEIGHT.T}],
    ids=["missing", "bf16", "transposed"],
)
def test_a_router_split_without_an_fp32_weight_is_rejected(
    loaded: dict[str, torch.Tensor],
) -> None:
    inputs = [_spec(f"gate.{BF16X3_WEIGHT_BUFFER}", [3, 4, 8], "bf16", [None] * 3)]
    with pytest.raises(ValueError, match=r"no fp32 \[4, 8\] gate.weight"):
        checkpoint.fill_router_splits(inputs, loaded)


def test_abstract_params_inputs_are_in_argument_order(tmp_path: Path) -> None:
    inputs = [
        dict(_spec("b", [2], "f32", [None]), arg_index=1),
        dict(_spec("a", [2], "f32", [None]), arg_index=0),
    ]
    meta = {"functions": {"abstract_params": {"default": {"inputs": inputs}}}}
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    names = [t["name"] for t in checkpoint.abstract_params_inputs(str(tmp_path))]
    assert names == ["a", "b"]


def test_check_replicas_rejects_per_rank_values_declared_replicated() -> None:
    dp2_tp2 = {"data": 2, "model": 2}
    inputs = [
        _spec("norm", [4], "bf16", [None]),
        _spec("a_log", [4], "bf16", [None]),
        _spec("wq", [8, 4], "bf16", ["model", None]),
    ]
    # Processes 0..3 sit at (data, model) = (0,0), (0,1), (1,0), (1,1).
    same = [[7, 1, 10], [7, 1, 11], [7, 1, 10], [7, 1, 11]]
    checkpoint.check_replicas(inputs, same, dp2_tp2)

    per_rank = [[7, 1, 10], [7, 2, 11], [7, 3, 10], [7, 4, 11]]
    with pytest.raises(ValueError, match=r"^1 tensors .*: a_log \[None\]$"):
        checkpoint.check_replicas(inputs, per_rank, dp2_tp2)
    # A tensor sharded over `model` is copied across `data` only.
    both = [[7, 1, 10], [7, 2, 11], [7, 3, 12], [7, 4, 11]]
    two = r"^2 tensors .*: a_log \[None\], wq \['model', None\]$"
    with pytest.raises(ValueError, match=two):
        checkpoint.check_replicas(inputs, both, dp2_tp2)


@pytest.mark.parametrize(
    "name,shape",
    [
        ("language_model.model.layers.0.linear_attn.A_log", [8]),
        ("model.layers.0.self_attn.o_proj.weight_scale", [2048]),
        ("model.layers.0.linear_attn.out_proj.weight_scale", [2048]),
        ("model.layers.0.mlp.shared_expert.down_proj.weight_scale", [1, 2048]),
    ],
)
def test_per_rank_tensors_are_sharded_over_tensor_parallel_ranks(
    name: str, shape: list[int]
) -> None:
    from vllm_torchtpu.experimental.export import weight_mapper

    sharding = weight_mapper.infer_weight_sharding(name, shape, tp_size_hint=4)
    assert sharding == ["tp"] + [None] * (len(shape) - 1)


@pytest.mark.parametrize(
    "name,shape,expected",
    [
        # The MTP predictor's fc is column-parallel; FP8 requantization drops the
        # attributes that say so, so the name has to.
        ("model.fc.weight", [4096, 2048], [None, "tp"]),
        ("model.fc.weight_scale", [2048], ["tp"]),
        ("model.layers.0.mlp.fc1.weight", [4096, 2048], [None, None]),
    ],
)
def test_the_mtp_fc_is_sharded_like_a_column_parallel_layer(
    name: str, shape: list[int], expected: list[str | None]
) -> None:
    from vllm_torchtpu.experimental.export import weight_mapper

    assert weight_mapper.infer_weight_sharding(name, shape, tp_size_hint=2) == expected


@pytest.mark.parametrize(
    "name,expected",
    [
        # Muse Spark's MoE projects to and from the expert width with column- and
        # row-parallel layers whose shard attributes processing drops.
        ("model.language_model.layers.0.mlp.pre_expert_proj.weight", [None, "tp"]),
        ("model.language_model.layers.0.mlp.post_expert_proj.weight", ["tp", None]),
    ],
)
def test_muse_expert_projections_are_sharded_like_their_parallel_layers(
    name: str, expected: list[str | None]
) -> None:
    from vllm_torchtpu.experimental.export import weight_mapper

    sharding = weight_mapper.infer_weight_sharding(name, [8192, 4096], tp_size_hint=8)
    assert sharding == expected


def test_qkvz_kernel_layout_is_rejected_without_model_when_tensor_parallel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without `model`, the mapper cannot tell whether PCP kept [n_out, n_in]."""
    from vllm_torchtpu.experimental.export import weight_mapper

    name = "model.layers.0.linear_attn.in_proj_qkvz.weight"
    monkeypatch.delenv("TPU_GDN_QKVZ_KERNEL_LAYOUT", raising=False)
    sharding = weight_mapper.infer_weight_sharding(name, [4608, 2048], tp_size_hint=4)
    assert sharding == ["tp", None]

    monkeypatch.setenv("TPU_GDN_QKVZ_KERNEL_LAYOUT", "1")
    # Nothing is sharded at TP = 1, so the layout does not matter.
    sharding = weight_mapper.infer_weight_sharding(name, [2048, 18432])
    assert sharding == [None, None]
    # Rank-2 scale tensors stay [n_out_blocks, n_in_blocks] regardless of weight flip.
    scale_name = "model.layers.0.linear_attn.in_proj_qkvz.weight_scale_inv"
    assert weight_mapper.infer_weight_sharding(
        scale_name, [36, 16], tp_size_hint=4
    ) == ["tp", None]
    with pytest.raises(NotImplementedError, match="TPU_GDN_QKVZ_KERNEL_LAYOUT"):
        weight_mapper.infer_weight_sharding(name, [2048, 4608], tp_size_hint=4)


@pytest.mark.parametrize("has_param_attr", [False, True])
def test_qkvz_sharding_reads_layer_layout_marker(
    monkeypatch: pytest.MonkeyPatch, has_param_attr: bool
) -> None:
    """With `model`, sharding follows KEEP_VLLM_LAYOUT_ATTR on both BF16 and FP8."""
    from types import SimpleNamespace

    from vllm_torchtpu.experimental.export import api, exporter, weight_mapper

    class ColumnParallelLinear(nn.Module):
        tp_size = 4

    def _build_gdn_tree(keep_layout: bool, local_shape: tuple[int, int]) -> nn.Module:
        root = nn.Module()
        root.model = nn.Module()
        layer0 = nn.Module()
        layer0.linear_attn = nn.Module()
        proj = ColumnParallelLinear()
        param = nn.Parameter(torch.empty(local_shape), requires_grad=False)
        if has_param_attr:
            param.output_dim = 0  # type: ignore[attr-defined]
            param.input_dim = 1  # type: ignore[attr-defined]
        proj.register_parameter("weight", param)
        if keep_layout:
            setattr(proj, weight_mapper.KEEP_VLLM_LAYOUT_ATTR, True)
        layer0.linear_attn.in_proj_qkvz = proj
        root.model.layers = nn.ModuleList([layer0])
        return root

    name = "model.layers.0.linear_attn.in_proj_qkvz.weight"
    monkeypatch.setenv("TPU_GDN_QKVZ_KERNEL_LAYOUT", "1")

    # Flipped to (k, n): TP shards dim 1.
    flipped = _build_gdn_tree(keep_layout=False, local_shape=(2048, 4608))
    assert weight_mapper.infer_weight_sharding(
        name, [2048, 4608], model=flipped, tp_size_hint=4
    ) == [None, "tp"]

    # Kept as [n_out, n_in] (default or PCP override): TP shards dim 0.
    kept = _build_gdn_tree(keep_layout=True, local_shape=(4608, 2048))
    assert weight_mapper.infer_weight_sharding(
        name, [4608, 2048], model=kept, tp_size_hint=4
    ) == ["tp", None]

    # Exporter `_tensor_layouts` unwraps `ExportableTextOnlyLLM.model` and
    # resolves `_export_mtp_draft` when `spec.sharding` is omitted.
    object.__setattr__(flipped, weight_mapper.MTP_DRAFT_ATTR, kept)
    wrapper: Any = SimpleNamespace(model=flipped)
    mtp_name = "mtp.layers.0.linear_attn.in_proj_qkvz.weight"
    params = {
        name: api.ShapeDtypeStruct((2048, 4608), "f8E4M3FN"),
        mtp_name: api.ShapeDtypeStruct((4608, 2048), "bf16"),
    }
    layouts = exporter._tensor_layouts(
        wrapper, params, frozenset(), {"data": 1, "model": 4}
    )
    assert layouts[name] == exporter._TensorLayout(
        shape=[2048, 18432], sharding=[None, "model"], lowered_shape=(2048, 4608)
    )
    assert layouts[mtp_name] == exporter._TensorLayout(
        shape=[18432, 2048], sharding=["model", None], lowered_shape=(4608, 2048)
    )


@pytest.mark.parametrize("has_param_attr", [False, True])
def test_vllm_dual_attr_parameters_and_block_scales_sharding(
    has_param_attr: bool,
) -> None:
    """vLLM v0.33.0 keeps (output_dim=0, input_dim=1) on linears and 4-D scales."""
    from vllm_torchtpu.experimental.export import weight_mapper

    class ColumnParallelLinear(nn.Module):
        tp_size = 4

    class RowParallelLinear(nn.Module):
        tp_size = 4

    class ReplicatedLinear(nn.Module):
        tp_size = 4

    class ParallelLMHead(nn.Module):
        tp_size = 4
        num_embeddings = 151936

    def _dual_param(shape: tuple[int, ...]) -> nn.Parameter:
        param = nn.Parameter(torch.empty(shape), requires_grad=False)
        if has_param_attr:
            param.output_dim = 0  # type: ignore[attr-defined]
            param.input_dim = 1  # type: ignore[attr-defined]
        return param

    root = nn.Module()
    root.language_model = nn.Module()
    root.language_model.model = nn.Module()
    layer0 = nn.Module()
    layer0.linear_attn = nn.Module()

    qkvz = ColumnParallelLinear()
    qkvz.register_parameter("weight", _dual_param((2048, 4608)))
    qkvz.register_parameter("weight_scale", _dual_param((1, 16, 1, 4608)))
    layer0.linear_attn.in_proj_qkvz = qkvz

    out_proj = RowParallelLinear()
    out_proj.register_parameter("weight", _dual_param((2048, 4096)))
    out_proj.register_parameter("weight_scale", _dual_param((1, 16, 1, 4096)))
    layer0.linear_attn.out_proj = out_proj

    o_proj_per_channel = RowParallelLinear()
    o_proj_per_channel.register_parameter("weight", _dual_param((2048, 4096)))
    o_proj_per_channel.register_parameter("weight_scale", _dual_param((4096,)))
    layer0.o_proj = o_proj_per_channel

    gate = ReplicatedLinear()
    gate.register_parameter("weight", _dual_param((2048, 256)))
    layer0.gate = gate

    disabled_tp = RowParallelLinear()
    disabled_tp.tp_size = 1
    disabled_tp.disable_tp = True  # type: ignore[attr-defined]
    disabled_tp.register_parameter("weight", _dual_param((2048, 4096)))
    layer0.disabled_tp = disabled_tp

    root.language_model.model.layers = nn.ModuleList([layer0])

    lm_head = ParallelLMHead()
    lm_head.register_parameter("weight", _dual_param((2048, 37984)))
    setattr(lm_head, weight_mapper.WEIGHT_FLIPPED_ATTR, True)
    root.language_model.lm_head = lm_head

    # `nn.Module` wrapper holding `self.model` + root `mtp.*` resolution.
    draft_root = ColumnParallelLinear()
    draft_root.register_parameter("weight", _dual_param((2048, 1024)))
    object.__setattr__(root, weight_mapper.MTP_DRAFT_ATTR, draft_root)
    module_wrapper = nn.Module()
    module_wrapper.model = root

    prefix = "language_model.model.layers.0"
    assert weight_mapper.infer_weight_sharding(
        f"{prefix}.linear_attn.in_proj_qkvz.weight",
        [2048, 4608],
        model=module_wrapper,
        tp_size_hint=4,
    ) == [None, "tp"]
    assert weight_mapper.infer_weight_sharding(
        f"{prefix}.linear_attn.in_proj_qkvz.weight_scale",
        [1, 16, 1, 4608],
        model=module_wrapper,
        tp_size_hint=4,
    ) == [None, None, None, "tp"]
    assert weight_mapper.infer_weight_sharding(
        f"{prefix}.linear_attn.out_proj.weight",
        [2048, 4096],
        model=module_wrapper,
        tp_size_hint=4,
    ) == ["tp", None]
    assert weight_mapper.infer_weight_sharding(
        f"{prefix}.linear_attn.out_proj.weight_scale",
        [1, 16, 1, 4096],
        model=module_wrapper,
        tp_size_hint=4,
    ) == [None, "tp", None, None]
    assert weight_mapper.infer_weight_sharding(
        f"{prefix}.o_proj.weight_scale",
        [4096],
        model=module_wrapper,
        tp_size_hint=4,
    ) == ["tp"]
    assert weight_mapper.infer_weight_sharding(
        f"{prefix}.gate.weight",
        [2048, 256],
        model=module_wrapper,
        tp_size_hint=4,
    ) == [None, None]
    assert weight_mapper.infer_weight_sharding(
        f"{prefix}.disabled_tp.weight",
        [2048, 4096],
        model=module_wrapper,
        tp_size_hint=4,
    ) == [None, None]
    assert weight_mapper.infer_weight_sharding(
        "language_model.lm_head.weight",
        [2048, 37984],
        model=module_wrapper,
        tp_size_hint=4,
    ) == [None, "tp"]
    assert weight_mapper.infer_weight_sharding(
        "mtp.weight",
        [2048, 1024],
        model=module_wrapper,
        tp_size_hint=4,
    ) == [None, "tp"]


def _ocdbt(data_dir: Path) -> dict[str, Any]:
    """The TensorStore kvstore spec of the OCDBT database in `data_dir`."""
    return {"driver": "ocdbt", "base": f"file://{data_dir}"}


def _zarray(ts: Any, data_dir: Path, i: int) -> dict[str, Any]:
    kv = ts.KvStore.open(_ocdbt(data_dir)).result()
    return json.loads(kv.read(f"array_{i}/.zarray").result().value)


def _read_array(ts: Any, data_dir: Path, i: int) -> np.ndarray:
    spec = {"driver": "zarr", "kvstore": {**_ocdbt(data_dir), "path": f"array_{i}/"}}
    return np.asarray(ts.open(spec).result().read().result())


def test_save_checkpoint_writes_zarr_v2_arrays_in_an_ocdbt_database(
    tmp_path: Path,
) -> None:
    pytest.importorskip("orbax.checkpoint")
    ts = pytest.importorskip("tensorstore")
    import jax

    x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        _save_and_check(tmp_path, ts)
    finally:
        jax.config.update("jax_enable_x64", x64)


def _save_and_check(tmp_path: Path, ts: Any) -> None:
    single = {"data": 1, "model": 1}
    inputs = [
        _spec("w", [2, 3], "bf16", [None, None]),
        _spec("q", [4], "f8E4M3FN", [None]),
        _spec("i", [], "i64", []),
    ]
    tensors = {
        "w": torch.arange(6, dtype=torch.float32).reshape(2, 3).to(torch.bfloat16),
        "q": torch.tensor([1.0, 2.0, 0.5, -4.0]).to(torch.float8_e4m3fn),
        "i": torch.tensor(151936, dtype=torch.int64),
    }
    shards = checkpoint.checkpoint_shards(inputs, tensors, single)
    data_dir = tmp_path / "serving_checkpoint" / "data"
    checkpoint.save_checkpoint(inputs, shards, single, str(data_dir))

    # The format the artifact declares (serving_config.checkpoint_config).
    assert checkpoint.CHECKPOINT_FORMAT == "zarr2_ocdbt"
    assert (data_dir / "_CHECKPOINT_METADATA").is_file()
    assert (data_dir / "manifest.ocdbt").is_file()
    assert not (data_dir / "array_0").exists(), "chunks live in the database"
    for i, (spec, shard) in enumerate(zip(inputs, shards, strict=True)):
        header = _zarray(ts, data_dir, i)
        assert header["zarr_format"] == 2 and header["shape"] == spec["shape"]
        assert header["compressor"]["id"] == "zstd"
        value = _read_array(ts, data_dir, i)
        assert value.tobytes() == shard.tobytes(), spec["name"]
    dtypes = [_zarray(ts, data_dir, i)["dtype"] for i in range(3)]
    assert dtypes == ["bfloat16", "float8_e4m3fn", "<i8"]


def test_declare_checkpoint_format_updates_only_checkpoint_config(
    tmp_path: Path,
) -> None:
    # `--export-mode checkpoint` fills an artifact exported earlier, possibly before
    # it declared a format; the artifact must then declare what was written.
    meta = {"format_version": 2, "serving_config": {"vocab_size": 32}, "functions": {}}
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    checkpoint.declare_checkpoint_format(str(tmp_path))
    updated = json.loads((tmp_path / "metadata.json").read_text())
    assert updated["serving_config"] == {
        "vocab_size": 32,
        "checkpoint_config": {"format": "zarr2_ocdbt"},
    }
    assert {k: v for k, v in updated.items() if k != "serving_config"} == {
        "format_version": 2,
        "functions": {},
    }


# One tensor-parallel rank of a two-process save (see the test below).
_TWO_RANK_SAVE = r"""
import sys

import numpy as np

from vllm_torchtpu.experimental.export import checkpoint

rank, coordinator, data_dir = int(sys.argv[1]), sys.argv[2], sys.argv[3]
checkpoint.init_jax(rank, 2, coordinator)
norm = np.arange(16, dtype=np.float32).reshape(2, 8)
weight = np.arange(256, dtype=np.float32).reshape(4, 64) * 0.5
bias = np.arange(6, dtype=np.float32)
scale = np.arange(512, dtype=np.float32)
inputs = [
    {"name": "norm", "shape": [2, 8], "dtype": "f32", "sharding": ["model", None]},
    {"name": "weight", "shape": [4, 64], "dtype": "f32", "sharding": [None, "model"]},
    {"name": "bias", "shape": [6], "dtype": "f32", "sharding": [None]},
    {"name": "scale", "shape": [512], "dtype": "f32", "sharding": [None]},
]
shards = [norm[rank : rank + 1], weight[:, 32 * rank : 32 * rank + 32], bias, scale]
checkpoint.save_checkpoint(
    inputs, shards, {"data": 1, "model": 2}, data_dir, small_array_bytes=512
)
"""


def _wait_all_or_kill(
    procs: list[subprocess.Popen[bytes]], timeout: float = 120
) -> list[int]:
    try:
        return [proc.wait(timeout=timeout) for proc in procs]
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def test_wait_all_or_kill_stops_remaining_ranks_on_failure() -> None:
    procs = [
        subprocess.Popen([sys.executable, "-c", "raise SystemExit(1)"]),
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]),
    ]
    assert _wait_all_or_kill([procs[0]]) == [1]
    with pytest.raises(subprocess.TimeoutExpired):
        _wait_all_or_kill(procs, timeout=0.05)
    assert all(proc.poll() is not None for proc in procs)


def test_small_sharded_arrays_are_saved_as_one_chunk(tmp_path: Path) -> None:
    """Two ranks save small arrays as one chunk; larger ones as before.

    Orbax writes one chunk per shard and splits a replicated array among its
    replicas; both apply only above `small_array_bytes` (512 here).
    """
    pytest.importorskip("orbax.checkpoint")
    ts = pytest.importorskip("tensorstore")

    data_dir = tmp_path / "serving_checkpoint" / "data"
    coordinator = f"localhost:{portpicker.pick_unused_port()}"
    env = dict(os.environ, **checkpoint.CPU_ENV)
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _TWO_RANK_SAVE, str(r), coordinator, str(data_dir)],
            env=env,
        )
        for r in range(2)
    ]
    assert _wait_all_or_kill(procs) == [0, 0]

    keys = [
        k.decode() for k in ts.KvStore.open(_ocdbt(data_dir)).result().list().result()
    ]

    def chunks(i: int) -> list[str]:
        prefix = f"array_{i}/"
        return sorted(
            k[len(prefix) :]
            for k in keys
            if k.startswith(prefix) and not k[len(prefix) :].startswith(".")
        )

    def read(i: int) -> np.ndarray:
        return _read_array(ts, data_dir, i)

    # 64 bytes in all: one chunk. 1 KiB, over the limit: one chunk per shard.
    assert chunks(0) == ["0.0"]
    assert chunks(1) == ["0.0", "0.1"]
    # Replicated, 24 bytes: one chunk, not one per replica. 2 KiB: split as before.
    assert chunks(2) == ["0"]
    assert chunks(3) == ["0", "1"]
    np.testing.assert_array_equal(
        read(0), np.arange(16, dtype=np.float32).reshape(2, 8)
    )
    np.testing.assert_array_equal(
        read(1), np.arange(256, dtype=np.float32).reshape(4, 64) * 0.5
    )
    np.testing.assert_array_equal(read(2), np.arange(6, dtype=np.float32))
    np.testing.assert_array_equal(read(3), np.arange(512, dtype=np.float32))


def test_the_cpu_load_worker_configures_model_features_before_the_patches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The export worker collects the model directory's features before the
    activation patches, like the TPU platform, so it does not read defaults."""
    from vllm_torchtpu import model_features, patch_registry
    from vllm_torchtpu.experimental.export import universal_adapter

    vllm_config = SimpleNamespace(model_config=object(), parallel_config=None)
    calls: list[tuple[str, Any]] = []

    class _Stop(Exception):
        pass

    def stop(parallel_config: Any) -> None:
        raise _Stop

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(checkpoint, "init_jax", lambda *args: None)
    monkeypatch.setattr(
        universal_adapter, "create_export_vllm_config", lambda args: vllm_config
    )
    monkeypatch.setattr(
        model_features, "configure", lambda cfg: calls.append(("configure", cfg))
    )
    monkeypatch.setattr(
        patch_registry, "apply", lambda stage, **kw: calls.append(("apply", stage))
    )
    monkeypatch.setattr(universal_adapter, "check_supported_parallelism", stop)

    with pytest.raises(_Stop):
        checkpoint.run_cpu_load_worker(argparse.Namespace(jax_coordinator=None))

    assert calls == [("configure", vllm_config), ("apply", "platform_activation")]
