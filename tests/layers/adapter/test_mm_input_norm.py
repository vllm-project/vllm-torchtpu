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
import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm

from vllm_torchtpu.layers.adapter.mm_input_norm import TpuFusedMMInputNorm

# Gemma 4's processor only rescales (do_normalize=False): the same weight and
# bias for every channel.
_GEMMA4 = ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 1 / 255)
# A processor that normalizes each channel differently.
_PER_CHANNEL = ([0.5, 0.4, 0.3], [0.5, 0.25, 0.2], 1 / 255)
# The same std on every channel but per-channel means: a uniform weight with a
# per-channel bias, so the scalar path must not apply.
_SHARED_STD = ([0.5, 0.4, 0.3], [0.5, 0.5, 0.5], 1 / 255)
# The same mean on every channel but per-channel stds: a uniform bias with a
# per-channel weight, so the scalar path must not apply either.
_SHARED_MEAN = ([0.0, 0.0, 0.0], [0.5, 0.25, 0.125], 1 / 255)
_PARAMS = [_GEMMA4, _SHARED_STD, _SHARED_MEAN, _PER_CHANNEL]
_IDS = ["gemma4", "shared_std", "shared_mean", "per_ch"]


@pytest.fixture(autouse=True)
def _vllm_config():
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


def _make(params, layout="pcl"):
    mean, std, rescale = params
    return TpuFusedMMInputNorm(mean, std, rescale, channel=3, layout=layout)


def _reference(m, x, dtype):
    return FusedMMInputNorm.forward_native(m, x, dtype)


def test_registered_as_oot():
    m = FusedMMInputNorm(*_GEMMA4[:2], _GEMMA4[2], channel=3)
    assert isinstance(m, TpuFusedMMInputNorm)


def test_uniform_channels_detected():
    assert _make(_GEMMA4).uniform
    assert not _make(_SHARED_STD).uniform
    assert not _make(_SHARED_MEAN).uniform
    assert not _make(_PER_CHANNEL).uniform


@pytest.mark.parametrize("params", _PARAMS, ids=_IDS)
@pytest.mark.parametrize(
    "shape",
    [
        (2 * 2520 * 256, 3),  # Gemma 4: channel-last pixels, 2 images
        (10, 3),
        (64, 3 * 196),  # channel-major patches (L > 1)
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_matches_upstream_bitwise(params, shape, dtype):
    m = _make(params)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)
    want = _reference(m, x, dtype)
    got = m.forward_oot(x, dtype)
    assert got.dtype == dtype and got.shape == x.shape
    assert torch.equal(got, want)
    assert torch.equal(m.forward_native(x, dtype), want)


def test_uniform_channels_skip_upstream_broadcast(monkeypatch):
    """Gemma 4's pixels never take upstream's per-channel broadcast."""
    m = _make(_GEMMA4)
    x = torch.randint(0, 256, (256, 3), dtype=torch.uint8)
    want = _reference(m, x, torch.bfloat16)

    def fail(*args, **kwargs):
        raise AssertionError("upstream path")

    monkeypatch.setattr(FusedMMInputNorm, "forward_native", fail)
    assert torch.equal(m.forward_oot(x, torch.bfloat16), want)
    assert torch.equal(m.forward_native(x, torch.bfloat16), want)
    assert torch.equal(m(x, torch.bfloat16), want)


@pytest.mark.parametrize("params", _PARAMS, ids=_IDS)
@pytest.mark.parametrize("method", ["forward_native", "forward_oot"])
def test_compiles_as_one_graph(params, method):
    """Both entry points trace with fullgraph=True and match upstream."""
    torch._dynamo.reset()
    m = _make(params)
    x = torch.randint(0, 256, (512, 3), dtype=torch.uint8)
    compiled = torch.compile(getattr(m, method), backend="eager", fullgraph=True)
    assert torch.equal(compiled(x, torch.bfloat16), _reference(m, x, torch.bfloat16))
    torch._dynamo.reset()


@pytest.mark.parametrize(
    ("layout", "shape"), [("pcl", (10, 4)), ("pcl", (2, 3, 4)), ("bchw", (2, 4, 8, 8))]
)
def test_uniform_path_rejects_bad_shapes_like_upstream(layout, shape):
    m = _make(_GEMMA4, layout=layout)
    x = torch.zeros(shape, dtype=torch.uint8)
    with pytest.raises(AssertionError):
        _reference(m, x, torch.bfloat16)
    with pytest.raises(AssertionError):
        m.forward_oot(x, torch.bfloat16)


@pytest.mark.parametrize("params", _PARAMS, ids=_IDS)
def test_bchw_matches_upstream(params):
    m = _make(params, layout="bchw")
    x = torch.randint(0, 256, (2, 3, 8, 8), dtype=torch.uint8)
    assert torch.equal(
        m.forward_oot(x, torch.bfloat16), _reference(m, x, torch.bfloat16)
    )
