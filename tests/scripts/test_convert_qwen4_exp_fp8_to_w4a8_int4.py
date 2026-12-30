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
"""Tests for scripts/convert_qwen4_exp_fp8_to_w4a8_int4.py."""

import importlib.util
import json
import os
import pathlib
import signal
import subprocess
import sys

import pytest
import torch
from compressed_tensors.compressors.pack_quantized.helpers import (
    pack_to_int32,
    unpack_from_int32,
)
from safetensors import safe_open
from safetensors.torch import save_file

from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    VllmCompressedTensorsConfig,
)

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "convert_qwen4_exp_fp8_to_w4a8_int4.py"
)
_spec = importlib.util.spec_from_file_location("convert_int4", _SCRIPT)
convert = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(convert)

_FP8 = torch.float8_e4m3fn
_EXPERT = "model.language_model.layers.0.mlp.experts.0"
_MTP_EXPERT = "mtp.layers.0.mlp.experts.0"
# The script imports torch and starts two workers; this is far above both.
_CLI_TIMEOUT_SECONDS = 180


def _fp8_weight(out_dim: int, in_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A random FP8 [N, K] weight and its block-128 scales."""
    weight = torch.randn(out_dim, in_dim).to(_FP8)
    scale = torch.rand(out_dim // 128, in_dim // 128) * 0.01 + 0.001
    return weight, scale


def _group_scales(weight: torch.Tensor, group: int) -> torch.Tensor:
    """The scale of each group of `group` inputs: its largest magnitude over 7."""
    out_dim, in_dim = weight.shape
    return weight.reshape(out_dim, in_dim // group, group).abs().amax(dim=-1) / 7.0


def _assert_nearest_int4(
    weight: torch.Tensor, q: torch.Tensor, scale: torch.Tensor, group: int
) -> None:
    """Every weight is within half a step of its INT4 value times its group's
    scale. At an exact tie both neighbors are nearest, so this does not pin one."""
    step = scale.repeat_interleave(group, dim=1)
    assert q.abs().max() <= 7
    # 1e-5 of a step covers the float32 rounding of weight / scale.
    assert ((weight - q.float() * step).abs() <= step * (0.5 + 1e-5)).all()


def test_dequantize_fp8_block128_scales_each_block():
    torch.manual_seed(0)
    weight, scale = _fp8_weight(256, 384)
    got = convert.dequantize_fp8_block128(weight, scale)
    assert got.dtype == torch.float32
    for bn in range(2):
        for bk in range(3):
            rows, cols = (
                slice(bn * 128, (bn + 1) * 128),
                slice(bk * 128, (bk + 1) * 128),
            )
            want = weight[rows, cols].float() * scale[bn, bk]
            torch.testing.assert_close(got[rows, cols], want, rtol=0, atol=0)


def test_dequantize_fp8_block128_rejects_wrong_shapes():
    weight, scale = _fp8_weight(256, 256)
    with pytest.raises(ValueError, match="not a multiple of 128"):
        convert.dequantize_fp8_block128(weight[:, :200], scale)
    with pytest.raises(ValueError, match="Scale shape"):
        convert.dequantize_fp8_block128(weight, scale[:1])


@pytest.mark.parametrize("group_size", [16, None], ids=["group_16", "per_channel"])
def test_quantize_and_pack_matches_the_compressed_tensors_format(group_size):
    """Weights that are INT4 values times a power-of-two scale come back as
    those values and scales, in the words compressed-tensors' own packer writes
    for them."""
    torch.manual_seed(0)
    group = 64 if group_size is None else group_size
    want_q = torch.randint(-7, 8, (6, 64), dtype=torch.int8)
    # A 7 or a -7 in every group makes the group's scale equal to its step.
    want_q[:, ::group] = 7
    want_q[::2, ::group] = -7
    want_scale = 2.0 ** -torch.randint(1, 9, (6, 64 // group)).float()
    weight = want_q.float() * want_scale.repeat_interleave(group, dim=1)

    packed, scale, shape = convert.quantize_and_pack_int4_rtn(weight, group_size)
    assert packed.dtype == torch.int32
    assert packed.shape == (6, 8)
    assert shape.dtype == torch.int64
    assert shape.tolist() == [6, 64]
    assert scale.dtype == torch.float32
    assert torch.equal(scale, want_scale)
    assert torch.equal(packed, pack_to_int32(want_q, num_bits=4))
    unpacked = unpack_from_int32(packed, num_bits=4, shape=torch.Size([6, 64]))
    assert torch.equal(unpacked, want_q)


@pytest.mark.parametrize("group_size", [16, None], ids=["group_16", "per_channel"])
def test_quantize_and_pack_rounds_each_weight_to_the_nearest_int4(group_size):
    torch.manual_seed(0)
    group = 64 if group_size is None else group_size
    weight = torch.randn(6, 64) * 0.1
    packed, scale, _ = convert.quantize_and_pack_int4_rtn(weight, group_size)
    assert torch.equal(scale, _group_scales(weight, group))
    q = unpack_from_int32(packed, num_bits=4, shape=torch.Size([6, 64]))
    _assert_nearest_int4(weight, q, scale, group)


def test_quantize_and_pack_gives_an_all_zero_group_a_zero_scale():
    weight = torch.randn(2, 16)
    weight[1] = 0.0
    packed, scale, _ = convert.quantize_and_pack_int4_rtn(weight, None)
    assert scale[1].item() == 0.0
    # Every nibble holds the offset-8 code of zero.
    assert packed[1].tolist() == [-0x77777778, -0x77777778]


def test_quantize_and_pack_rejects_a_group_that_does_not_divide_the_inputs():
    with pytest.raises(ValueError, match="does not fit groups of 48"):
        convert.quantize_and_pack_int4_rtn(torch.zeros(2, 64), 48)


def _write_source_checkpoint(
    src: pathlib.Path, gate_dtype: torch.dtype = _FP8
) -> dict[str, torch.Tensor]:
    """A two-shard FP8 checkpoint: one language-model expert, whose gate_proj
    scale sits in the other shard, one MTP expert, and one BF16 weight."""
    torch.manual_seed(0)
    gate_w, gate_s = _fp8_weight(128, 256)
    gate_w = gate_w.to(gate_dtype)
    down_w, down_s = _fp8_weight(256, 128)
    mtp_w, mtp_s = _fp8_weight(128, 256)
    shards = {
        "model-00001-of-00002.safetensors": {
            f"{_EXPERT}.gate_proj.weight": gate_w,
            f"{_EXPERT}.down_proj.weight": down_w,
            f"{_EXPERT}.down_proj.weight_scale_inv": down_s,
            "model.language_model.norm.weight": torch.randn(8, dtype=torch.bfloat16),
        },
        "model-00002-of-00002.safetensors": {
            f"{_EXPERT}.gate_proj.weight_scale_inv": gate_s,
            f"{_MTP_EXPERT}.gate_proj.weight": mtp_w,
            f"{_MTP_EXPERT}.gate_proj.weight_scale_inv": mtp_s,
        },
    }
    src.mkdir()
    tensors: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    for name, shard in shards.items():
        save_file(shard, str(src / name), metadata={"format": "pt"})
        tensors.update(shard)
        weight_map.update(dict.fromkeys(shard, name))
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    (src / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 256}}))
    (src / "tokenizer.json").write_text("{}")
    return tensors


def _read_checkpoint(dst: pathlib.Path) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for path in sorted(dst.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as sf:
            for key in sf.keys():  # noqa: SIM118 - safe_open is not a dict
                tensors[key] = sf.get_tensor(key)
    return tensors


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Runs the script in its own process group, and stops the whole group,
    workers included, if it has not ended by the timeout."""
    process = subprocess.Popen(
        [sys.executable, str(_SCRIPT), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=_CLI_TIMEOUT_SECONDS)
    finally:
        if process.returncode is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    return subprocess.CompletedProcess(process.args, process.returncode, output, "")


def test_convert_checkpoint_end_to_end(tmp_path):
    src, dst = tmp_path / "fp8", tmp_path / "int4"
    source = _write_source_checkpoint(src)
    index = convert.convert_checkpoint(
        src, dst, w13_group_size=64, workers=1, threads_per_worker=1
    )
    got = _read_checkpoint(dst)

    # Language-model experts: INT4 triples replace the FP8 weight and scale.
    assert f"{_EXPERT}.gate_proj.weight" not in got
    assert f"{_EXPERT}.gate_proj.weight_scale_inv" not in got
    # gate_proj has four groups of 64 inputs a row; down_proj has one scale a row.
    for proj, out_dim, in_dim, group in (
        ("gate_proj", 128, 256, 64),
        ("down_proj", 256, 128, 128),
    ):
        prefix = f"{_EXPERT}.{proj}"
        original = convert.dequantize_fp8_block128(
            source[f"{prefix}.weight"], source[f"{prefix}.weight_scale_inv"]
        )
        scale = got[f"{prefix}.weight_scale"]
        assert got[f"{prefix}.weight_shape"].tolist() == [out_dim, in_dim]
        assert torch.equal(scale, _group_scales(original, group))
        q = unpack_from_int32(
            got[f"{prefix}.weight_packed"],
            num_bits=4,
            shape=torch.Size([out_dim, in_dim]),
        )
        _assert_nearest_int4(original, q, scale, group)

    # The MTP expert stays FP8; only its scale is renamed.
    mtp = f"{_MTP_EXPERT}.gate_proj"
    assert f"{mtp}.weight_scale_inv" not in got
    assert torch.equal(got[f"{mtp}.weight_scale"], source[f"{mtp}.weight_scale_inv"])
    assert got[f"{mtp}.weight"].dtype == _FP8
    assert torch.equal(
        got[f"{mtp}.weight"].view(torch.uint8),
        source[f"{mtp}.weight"].view(torch.uint8),
    )
    norm = "model.language_model.norm.weight"
    assert torch.equal(got[norm], source[norm])

    # Index: every tensor, in the shard that holds it, and the total size.
    assert set(index["weight_map"]) == set(got)
    assert index["weight_map"][f"{_EXPERT}.gate_proj.weight_packed"] == (
        "model-00001-of-00002.safetensors"
    )
    assert index["weight_map"][f"{mtp}.weight_scale"] == (
        "model-00002-of-00002.safetensors"
    )
    assert index["metadata"]["total_size"] == sum(
        t.numel() * t.element_size() for t in got.values()
    )
    assert json.loads((dst / "model.safetensors.index.json").read_text()) == index

    # Config: the source fields stay, and the quantization config is one the
    # loader's compressed-tensors parser accepts.
    cfg = json.loads((dst / "config.json").read_text())
    assert cfg["text_config"] == {
        "hidden_size": 256,
        "ple_embedding_dtype": "float8_e4m3fn",
    }
    groups = cfg["quantization_config"]["config_groups"]
    assert groups["group_0"]["weights"]["strategy"] == "group"
    assert groups["group_0"]["weights"]["group_size"] == 64
    assert groups["group_1"]["weights"]["strategy"] == "channel"
    assert groups["group_2"]["weights"]["type"] == "float"
    VllmCompressedTensorsConfig.from_config(cfg["quantization_config"])
    assert (dst / "tokenizer.json").read_text() == "{}"


def test_convert_checkpoint_keeps_shards_already_written(tmp_path):
    src, dst = tmp_path / "fp8", tmp_path / "int4"
    _write_source_checkpoint(src)
    kwargs = dict(w13_group_size=128, workers=1, threads_per_worker=1)
    first = convert.convert_checkpoint(src, dst, **kwargs)
    stamps = {p.name: p.stat().st_mtime_ns for p in dst.glob("*.safetensors")}
    second = convert.convert_checkpoint(src, dst, **kwargs)
    assert second == first
    assert stamps == {p.name: p.stat().st_mtime_ns for p in dst.glob("*.safetensors")}


def test_cli_with_a_worker_pool_writes_the_same_checkpoint(tmp_path):
    """The command line, converting shards in worker processes, writes the
    files the in-process conversion writes."""
    src = tmp_path / "fp8"
    _write_source_checkpoint(src)
    in_process, pooled = tmp_path / "in_process", tmp_path / "pooled"
    convert.convert_checkpoint(src, in_process, w13_group_size=128, workers=1)
    result = _run_cli(
        *("--src", str(src), "--dst", str(pooled)),
        *("--w13-group-size", "128", "--workers", "2", "--threads-per-worker", "1"),
    )
    assert result.returncode == 0, result.stdout

    want, got = _read_checkpoint(in_process), _read_checkpoint(pooled)
    assert set(got) == set(want)
    for key, tensor in want.items():
        assert _same_bytes(got[key], tensor), key
    for name in ("config.json", "model.safetensors.index.json", "tokenizer.json"):
        assert (pooled / name).read_text() == (in_process / name).read_text()


def test_convert_checkpoint_rejects_a_destination_from_other_options(tmp_path):
    src, dst = tmp_path / "fp8", tmp_path / "int4"
    _write_source_checkpoint(src)
    convert.convert_checkpoint(src, dst, w13_group_size=128, workers=1)
    stamps = {p.name: p.stat().st_mtime_ns for p in dst.iterdir()}
    with pytest.raises(ValueError, match="conversion with other options"):
        convert.convert_checkpoint(src, dst, w13_group_size=256, workers=1)
    assert stamps == {p.name: p.stat().st_mtime_ns for p in dst.iterdir()}


def _remove_config(src: pathlib.Path) -> None:
    (src / "config.json").unlink()


def _remove_text_config(src: pathlib.Path) -> None:
    (src / "config.json").write_text("{}")


def _remove_language_model_experts(src: pathlib.Path) -> None:
    index_path = src / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"] = {
        key: shard
        for key, shard in index["weight_map"].items()
        if not key.startswith(_EXPERT)
    }
    index_path.write_text(json.dumps(index))


@pytest.mark.parametrize(
    ("break_source", "error", "match"),
    [
        (_remove_config, FileNotFoundError, r"has no .*config\.json"),
        (_remove_text_config, ValueError, "has no text_config"),
        (_remove_language_model_experts, ValueError, "no language-model MoE expert"),
    ],
    ids=["no_config", "no_text_config", "no_language_model_experts"],
)
def test_convert_checkpoint_rejects_a_source_before_writing_anything(
    tmp_path, break_source, error, match
):
    src, dst = tmp_path / "fp8", tmp_path / "int4"
    _write_source_checkpoint(src)
    break_source(src)
    with pytest.raises(error, match=match):
        convert.convert_checkpoint(src, dst, w13_group_size=128, workers=1)
    assert not dst.exists()


def test_convert_checkpoint_rejects_an_expert_weight_that_is_not_fp8(tmp_path):
    src, dst = tmp_path / "bf16", tmp_path / "int4"
    _write_source_checkpoint(src, gate_dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=r"gate_proj\.weight in .* not FP8"):
        convert.convert_checkpoint(src, dst, w13_group_size=128, workers=1)
    assert not (dst / "model-00001-of-00002.safetensors").exists()
    assert not (dst / "model.safetensors.index.json").exists()
