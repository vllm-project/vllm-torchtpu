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
"""A DFlash/DSpark drafter's attention KV under DCP: whole on every rank."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackendImpl,
    PallasBatchedRPAAttentionBackendImpl,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.runner.kv_cache_manager import dcp_replicated_page_tokens
from vllm_torchtpu.spec_decode import dflash as dflash_module
from vllm_torchtpu.spec_decode.dflash import DFlashProposer

BF16 = torch.bfloat16
NUM_HEADS, NUM_KV_HEADS, HEAD_SIZE, Q_LEN = 4, 1, 128, 3


@pytest.fixture
def cpu_vllm_config():
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield


def _impl() -> PallasAttentionBackendImpl:
    return PallasAttentionBackendImpl(
        num_heads=NUM_HEADS,
        head_size=HEAD_SIZE,
        scale=1.0,
        num_kv_heads=NUM_KV_HEADS,
        alibi_slopes=None,
        sliding_window=64,
        kv_cache_dtype="bf16",
        kv_cache_quantized_dtype=None,
    )


def _layer() -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.register_buffer("_k_scale", torch.ones(()))
    return layer


def test_off_by_default(cpu_vllm_config):
    impl = _impl()
    assert not impl.kv_replicated_over_dcp


def _vllm_config(dcp: int):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp)
    )


def test_page_tokens_whole_vs_sharded(cpu_vllm_config):
    impl = _impl()
    module = MagicMock(spec=Attention)
    module.impl = impl
    assert dcp_replicated_page_tokens(module, 16, _vllm_config(2)) == 16
    impl.kv_replicated_over_dcp = True
    assert dcp_replicated_page_tokens(module, 16, _vllm_config(2)) == 32
    assert dcp_replicated_page_tokens(module, 16, _vllm_config(1)) == 16


def _proposer(draft_model) -> DFlashProposer:
    proposer = object.__new__(DFlashProposer)
    proposer.draft_model = draft_model
    proposer.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=8)
    )
    proposer.speculative_config = SimpleNamespace(
        num_speculative_tokens=7,
        draft_model_config=SimpleNamespace(get_total_num_kv_heads=lambda: 2),
    )
    return proposer


def _run_load_model(monkeypatch, draft, dcp: int, replicated: bool = False) -> list:
    """Run `DFlashProposer.load_model` on `draft` at `dcp` on CPU (a tp=1
    draft if `replicated`); returns the impls whose kernels it initialized,
    in order."""
    proposer = _proposer(draft)
    proposer.vllm_config.parallel_config.decode_context_parallel_size = dcp
    proposer._target_layer_ids = [0]
    proposer._draft_tp_matches_target = True
    proposer._draft_replicated = replicated
    proposer._force_share_target_embeddings = True
    proposer.runner = SimpleNamespace(mesh=SimpleNamespace())
    proposer._load_draft_model = lambda: None
    monkeypatch.setattr(dflash_module, "get_layers_from_vllm_config", lambda *_a: {})
    monkeypatch.setattr(dflash_module, "maybe_share_embeddings", lambda *a, **k: None)
    monkeypatch.setattr(dflash_module, "maybe_share_lm_head", lambda *a, **k: None)
    initialized = []
    monkeypatch.setattr(
        PallasAttentionBackendImpl,
        "initialize_kernel",
        lambda self, layer: initialized.append(self),
    )
    proposer.load_model(SimpleNamespace(set_aux_hidden_state_layers=lambda _: None))
    return initialized


@pytest.mark.parametrize("dcp", [1, 2])
def test_load_model_wires_draft_layers_under_dcp(cpu_vllm_config, monkeypatch, dcp):
    """load_model keeps every draft layer's KV whole under DCP and leaves the
    layers untouched without DCP."""

    class Draft:
        owns_context_kv = True

        def __init__(self):
            self.model = SimpleNamespace(layers=[])

        def get_draft_attn_causal(self):
            return [False, False]

        def precompute_and_store_context_kv(self, *args):
            pass

    draft = Draft()
    impls = []
    for window in (64, None):
        impl = _impl()
        impl.sliding_window = window
        attn = _layer()
        attn.impl = impl
        impls.append(impl)
        draft.model.layers.append(SimpleNamespace(self_attn=SimpleNamespace(attn=attn)))

    initialized = _run_load_model(monkeypatch, draft, dcp)

    assert initialized == impls
    assert [impl.use_causal_mask for impl in impls] == [False, False]
    assert [impl.kv_replicated_over_dcp for impl in impls] == [dcp > 1] * 2


@pytest.mark.parametrize("replicated", [False, True])
def test_initialize_kernel_skips_dcp_kernels_for_whole_draft_kv(
    cpu_vllm_config, monkeypatch, replicated
):
    """A layer kept whole on every DCP rank builds the plain kernel (which
    applies its causal flag), not the DCP kernels."""
    from vllm_torchtpu.layers.adapter import attention as attention_module

    impl = _impl()
    impl.kv_replicated_over_dcp = replicated
    built = []
    monkeypatch.setattr(
        attention_module,
        "_build_dcp_kernels",
        lambda **_kw: built.append("dcp") or (None, None),
    )
    monkeypatch.setattr(
        attention_module,
        "_get_dcp_group",
        lambda: SimpleNamespace(world_size=2, rank_in_group=0),
    )
    monkeypatch.setattr(
        PallasAttentionBackendImpl,
        "_build_rpa_kernel",
        lambda self, *a, **kw: built.append("plain"),
    )
    vllm_config = SimpleNamespace(
        model_config=None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=2
        ),
    )
    with set_vllm_model_wrapper_context(
        mesh=SimpleNamespace(), vllm_config=vllm_config
    ):
        impl.initialize_kernel(_layer())
    assert built == (["plain"] if replicated else ["dcp"])


def _batched_impl(head_size: int) -> PallasBatchedRPAAttentionBackendImpl:
    return PallasBatchedRPAAttentionBackendImpl(
        num_heads=NUM_HEADS,
        head_size=head_size,
        scale=1.0,
        num_kv_heads=NUM_KV_HEADS,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="bf16",
        kv_cache_quantized_dtype=None,
    )


@pytest.mark.parametrize(
    ("batched", "head_size", "causal", "bad"),
    [
        (True, 128, False, True),  # batched kernel only supports causal
        (True, 128, True, False),
        (True, 64, False, False),  # head_size 64 runs the hd64 kernel
        (False, 128, False, False),  # the plain kernel takes the mask
    ],
)
def test_reject_non_causal_on_batched_kernel(
    cpu_vllm_config, batched, head_size, causal, bad
):
    impl = _batched_impl(head_size) if batched else _impl()
    impl.head_size = head_size
    impl.use_causal_mask = causal
    impl.layer_idx = 3
    if bad:
        with pytest.raises(NotImplementedError, match="Draft layer 3 is non-causal"):
            DFlashProposer._reject_non_causal_on_batched_kernel(impl)
    else:
        DFlashProposer._reject_non_causal_on_batched_kernel(impl)


@pytest.mark.parametrize("dcp", [1, 2])
def test_load_model_rejects_non_causal_draft_layer_on_batched_kernel(
    cpu_vllm_config, monkeypatch, dcp
):
    """Raised at load, with or without DCP, for a layer kept whole."""

    class Draft:
        owns_context_kv = True

        def __init__(self):
            attn = _layer()
            attn.impl = _batched_impl(HEAD_SIZE)
            self.model = SimpleNamespace(
                layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=attn))]
            )

        def get_draft_attn_causal(self):
            return [False]

    with pytest.raises(NotImplementedError, match="only supports causal"):
        _run_load_model(monkeypatch, Draft(), dcp)


@pytest.mark.parametrize("dcp", [1, 2])
def test_load_model_accepts_non_causal_tp1_draft_on_batched_kernel(
    cpu_vllm_config, monkeypatch, dcp
):
    """A tp=1 draft runs the LOCAL kernel, which applies the causal flag, so
    load_model keeps (as on main) its non-causal layers on the CUSTOM
    backend."""
    attn = _layer()
    attn.impl = _batched_impl(HEAD_SIZE)

    class Draft:
        owns_context_kv = True
        model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=attn))]
        )

        def get_draft_attn_causal(self):
            return [False]

    initialized = _run_load_model(monkeypatch, Draft(), dcp, replicated=True)
    assert initialized == [attn.impl]
    assert attn.impl.use_causal_mask is False
