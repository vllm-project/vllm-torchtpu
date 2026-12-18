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
"""CPU unit tests for the 5 armed HIX switches on Qwen4Exp experimental."""

from __future__ import annotations

import importlib
import sys
import types

import pytest
import torch

from vllm_torchtpu.models.qwen4_exp.experimental import envs as exp_envs
from vllm_torchtpu.models.qwen4_exp.experimental import hixglue
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs as mk_envs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
    qwen38_k8,
    qwen38_kern,
)

ALL_HIX_ENVS = (
    "VLLM_TPU_HXG_SINK_LAYOUT",
    "VLLM_TPU_HXG_GDN_META",
    "VLLM_TPU_HXG_PLE_ONE",
    "VLLM_TPU_MK_KERN_ROUTE_VEC",
    "VLLM_TPU_MK_KERN_REC_SKIP",
)


def _clear_hix_envs(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ALL_HIX_ENVS:
        monkeypatch.delenv(key, raising=False)


def _import_wholestep_call(monkeypatch: pytest.MonkeyPatch):
    mod_name = (
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime."
        "qwen38_wholestep_call"
    )
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    try:
        return importlib.import_module(mod_name)
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] != "vllm":
            raise
        # Lightweight CPU venv without vllm: stub pool_layout and vllm.envs.
        vllm_stub = types.ModuleType("vllm")
        vllm_envs_stub = types.ModuleType("vllm.envs")
        vllm_envs_stub.VLLM_KV_CACHE_LAYOUT = "NHD"  # type: ignore[attr-defined]
        vllm_stub.envs = vllm_envs_stub  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm", vllm_stub)
        monkeypatch.setitem(sys.modules, "vllm.envs", vllm_envs_stub)
        pool_layout_stub = types.ModuleType(
            "vllm_torchtpu.models.qwen4_exp.experimental.pool_layout"
        )
        pool_layout_stub.main_kv_dcp = lambda: 1  # type: ignore[attr-defined]
        monkeypatch.setitem(
            sys.modules,
            "vllm_torchtpu.models.qwen4_exp.experimental.pool_layout",
            pool_layout_stub,
        )
        return importlib.import_module(mod_name)


def test_all_five_hix_flags_default_off_and_hashed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_hix_envs(monkeypatch)
    for key in hixglue.KEYS:
        assert not hixglue.on(key)
        assert getattr(exp_envs, key) == "0"
        assert getattr(mk_envs, key) == "0"
    assert not qwen38_kern.route_vec_on()
    assert not qwen38_k8.rec_skip_on()
    assert mk_envs.VLLM_TPU_MK_KERN_ROUTE_VEC is False
    assert mk_envs.VLLM_TPU_MK_KERN_REC_SKIP is False

    factors = mk_envs.compile_key_factors()["mk_env"]
    for key in ALL_HIX_ENVS:
        assert key in factors, f"{key} missing from mk_envs.compile_key_factors()"


def test_hixglue_sink_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hix_envs(monkeypatch)
    assert hixglue.sink_alloc_width(2051) == 2051
    x = torch.arange(6, dtype=torch.int32).reshape(2, 3)
    assert hixglue.pad_cols(x, 3) is x
    assert hixglue.logical_cols(x, 3) is x

    monkeypatch.setenv("VLLM_TPU_HXG_SINK_LAYOUT", "1")
    assert hixglue.sink_alloc_width(2051) == 2176
    assert hixglue.sink_alloc_width(256) == 256
    padded = hixglue.pad_cols(x, 8, fill=-1)
    assert padded.shape == (2, 8)
    assert torch.equal(padded[:, :3], x)
    assert torch.all(padded[:, 3:] == -1)
    sliced = hixglue.logical_cols(padded, 3)
    assert torch.equal(sliced, x)

    monkeypatch.setenv("VLLM_TPU_HXG_SINK_LAYOUT", "2")
    with pytest.raises(ValueError):
        hixglue.on("VLLM_TPU_HXG_SINK_LAYOUT")


def test_hixglue_gdn_meta(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hix_envs(monkeypatch)
    qwen38_wholestep_call = _import_wholestep_call(monkeypatch)
    monkeypatch.setenv("VLLM_TPU_MK_GDN_META_DEDUP", "1")
    monkeypatch.setenv("VLLM_TPU_MK_GDN_META_DEDUP_MIN_ROWS", "32")
    assert not qwen38_wholestep_call.gdn_meta_shared(16)
    assert qwen38_wholestep_call.gdn_meta_shared(32)

    monkeypatch.setenv("VLLM_TPU_HXG_GDN_META", "1")
    assert qwen38_wholestep_call.gdn_meta_shared(16)

    with pytest.raises(ValueError, match="VLLM_TPU_MK_GDN_META_DEDUP=1"):
        qwen38_wholestep_call.gm_bind_line(0, "main", False, [16, 32])
    msg = qwen38_wholestep_call.gm_bind_line(0, "main", True, [16, 32])
    assert "VLLM_TPU_HXG_GDN_META bound rank 0:" in msg


def test_hixglue_ple_one(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hix_envs(monkeypatch)
    assert hixglue.ple_min_rows(80, 8, 0) == 80

    monkeypatch.setenv("VLLM_TPU_HXG_PLE_ONE", "1")
    with pytest.raises(ValueError, match="VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS >= 64"):
        hixglue.ple_min_rows(80, 8, 0)
    assert hixglue.ple_min_rows(80, 512, 0) == 0


def test_qwen38_kern_and_k8_bind(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_hix_envs(monkeypatch)
    assert qwen38_kern.kern_bind_line(0) == "q38 HIX-KERN bind rank=0: route_vec=0"
    assert (
        qwen38_k8.k8_bind_line(0)
        == "q38 HIX-KERN K8 bind rank=0: rec_skip=0 live_rows_mode=0 gdn_ink=0"
    )

    monkeypatch.setenv("VLLM_TPU_MK_KERN_ROUTE_VEC", "1")
    assert qwen38_kern.route_vec_on()
    assert qwen38_kern.kern_bind_line(3) == "q38 HIX-KERN bind rank=3: route_vec=1"

    monkeypatch.setenv("VLLM_TPU_MK_KERN_REC_SKIP", "1")
    assert qwen38_k8.rec_skip_on()
    with pytest.raises(ValueError, match="live_rows_mode=0"):
        qwen38_k8.k8_bind_line(0)
