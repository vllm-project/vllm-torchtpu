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
"""TPU smoke test for the model.py-owned compute of DeepSeek-V4.1 (local, not upstream).

Compiles the delayed-mHC layer loop of ``DeepseekV41Model`` for a real TPU with
the Pallas mHC post op, and compares it with the CPU eager reference. Attention
and MoE are the pure-torch stubs of ``test_model.py``, so only code that lives in
``model.py`` (layer wiring, ``mhc_post``, ``collapse``, ``_mean_hc_streams``, stage
entry points, aux capture) is exercised on the device.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest
import torch
from jax.sharding import Mesh

from vllm_torchtpu.models.vllm.deepseek_v41 import model as model_mod
from vllm_torchtpu.models.vllm.deepseek_v41.model import (
    DeepseekV41FullStage,
    DeepseekV41Model,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)

_NUM_TOKENS = 8
# bf16 mHC post on device vs. the torch reference: loose, the point is wiring.
_ATOL = 5e-2
_RTOL = 5e-2


def _load_test_model_helpers() -> Any:
    name = "_dsv41_test_model_helpers"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name("test_model.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _report(label: str, tpu_out: torch.Tensor, cpu_ref: torch.Tensor) -> None:
    got = tpu_out.detach().float().cpu()
    ref = cpu_ref.detach().float()
    assert got.shape == ref.shape, (label, got.shape, ref.shape)
    assert torch.isfinite(got).all(), label
    max_abs = (got - ref).abs().max().item()
    print(f"[tpu-smoke] {label}: shape={tuple(got.shape)} max_abs_diff={max_abs:.3e}")
    torch.testing.assert_close(got, ref, atol=_ATOL, rtol=_RTOL, msg=label)


@pytest.mark.tpu_test
@pytest.mark.parametrize("aux_layers", [(), (2, 4)], ids=["no_aux", "aux_2_and_end"])
def test_tpu_delayed_mhc_stages_match_cpu_reference(
    monkeypatch: pytest.MonkeyPatch, aux_layers: tuple[int, ...]
) -> None:
    import torch_tpu  # noqa: F401, PLC0415 -- TPU-only test

    helpers = _load_test_model_helpers()
    real_get_mhc_post_op = model_mod.get_mhc_post_op
    helpers._install_stub_submodules(monkeypatch)  # CPU reference uses mhc_post_torch
    cfg = helpers._make_stub_config(engram_layer_ids=())
    model = DeepseekV41Model(vllm_config=cfg, prefix="model")
    helpers._seed_deterministic(model, seed=101)
    model.finalize_mhc_broadcast_weights()
    model.aux_hidden_state_layers = aux_layers
    assert model._ced_enabled and model._ced_boundary == 2
    full_stage = DeepseekV41FullStage(owner=model, stage_prefix="model.full_stage")

    ids = (torch.arange(_NUM_TOKENS, dtype=torch.int32) % 30) + 1
    pos = torch.arange(_NUM_TOKENS, dtype=torch.int32)

    def _split(out: Any) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return out if isinstance(out, tuple) else (out, [])

    # CPU eager reference (torch mHC post).
    with torch.no_grad():
        ref_hidden, ref_pre_mix, ref_enc_aux = model.encoder_stage.forward(
            ids, pos, None, None, None, None
        )
        ref_dec, ref_dec_aux = _split(
            model.decoder_stage.forward(ids, pos, ref_hidden, ref_pre_mix)
        )
        ref_full, ref_full_aux = _split(
            full_stage.forward(ids, pos, None, None, None, None)
        )
    # Two-stage CED and single-stage must agree on CPU before going to the device.
    torch.testing.assert_close(ref_dec, ref_full, atol=1e-5, rtol=1e-5)

    # Device run: real Pallas mHC post op, torch.compile(backend="tpu").
    monkeypatch.setattr(model_mod, "get_mhc_post_op", real_get_mhc_post_op)
    device = torch.device("tpu")
    model.to(device)
    ids_d, pos_d = ids.to(device), pos.to(device)
    single_mesh = Mesh(np.array([jax.devices()[0]]), ("data",))
    with set_vllm_model_wrapper_context(mesh=single_mesh), torch.no_grad():
        _ = model.mhc_post_op  # prebuild under the active mesh, as the runner does
        torch.compiler.reset()
        compiled_enc = torch.compile(
            model.encoder_stage.forward, backend="tpu", fullgraph=True, dynamic=False
        )
        compiled_dec = torch.compile(
            model.decoder_stage.forward, backend="tpu", fullgraph=True, dynamic=False
        )
        compiled_full = torch.compile(
            full_stage.forward, backend="tpu", fullgraph=True, dynamic=False
        )
        hidden, pre_mix, enc_aux = compiled_enc(ids_d, pos_d, None, None, None, None)
        dec, dec_aux = _split(compiled_dec(ids_d, pos_d, hidden, pre_mix))
        full, full_aux = _split(compiled_full(ids_d, pos_d, None, None, None, None))

    assert hidden.device.type == "tpu" and dec.device.type == "tpu"
    _report("encoder.hidden", hidden, ref_hidden)
    _report("encoder.pre_mix", pre_mix, ref_pre_mix)
    _report("decoder.out", dec, ref_dec)
    _report("full.out", full, ref_full)
    assert len(enc_aux) == len(ref_enc_aux)
    assert len(dec_aux) == len(ref_dec_aux)
    assert len(full_aux) == len(ref_full_aux) == len(aux_layers)
    for idx, (got, ref) in enumerate(zip(dec_aux, ref_dec_aux, strict=True)):
        _report(f"decoder.aux[{idx}]", got, ref)
    for idx, (got, ref) in enumerate(zip(full_aux, ref_full_aux, strict=True)):
        _report(f"full.aux[{idx}]", got, ref)
