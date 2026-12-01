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
"""The Qwen3.5 fused q/k norm + rope: the fused projection against vLLM's eager
``Qwen3NextAttention._project_qkv_gate`` on real norm and rope modules, and the
op's row fork. The torch<->JAX op bridge runs the kernel in the Pallas
interpreter on the host."""

from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import vllm.model_executor.custom_op as custom_op_mod
from torch._subclasses.fake_tensor import FakeTensorMode
from torch_tpu._internal import pallas
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

from vllm_torchtpu.models.qwen3_5 import hooks
from vllm_torchtpu.models.qwen3_5.ops import fused_qk_norm_rope as fused

pytestmark = pytest.mark.cpu_test

HEADS, KV_HEADS, HEAD_DIM, ROT = 4, 1, 256, 64

_TO_JAX = {torch.bfloat16: jnp.bfloat16, torch.float32: jnp.float32}
_TO_TORCH = {jnp.dtype(v): k for k, v in _TO_JAX.items()}


class _HostOp:
    """`pallas.jax_op` stand-in that runs the JAX function on CPU arrays."""

    calls: list = []
    kernel_calls: list = []
    reference_calls: list = []

    def __init__(self, name, fn):
        self.fn = fn

    def register_fake(self, fake):
        pass

    def __call__(self, *args):
        _HostOp.calls.append(args)
        arrays = [
            jnp.asarray(a.detach().float().numpy(), dtype=_TO_JAX[a.dtype])
            for a in args
        ]
        return tuple(
            torch.from_numpy(np.asarray(a, np.float32)).to(_TO_TORCH[a.dtype])
            for a in self.fn(*arrays)
        )


@pytest.fixture(autouse=True)
def host_ops(monkeypatch):
    # Only this module's binding: a module first imported during a test (one
    # that builds a pallas op at import) must keep the real jax_op.
    monkeypatch.setattr(fused, "pallas", SimpleNamespace(jax_op=_HostOp))
    monkeypatch.setattr(fused, "_ops", {})
    orig_kernel = fused.qk_norm_rope_gate
    orig_ref = fused.qk_norm_rope_gate_reference

    def _tracked_kernel(*args, **kwargs):
        _HostOp.kernel_calls.append(args[0].shape[0])
        return orig_kernel(*args, **kwargs, interpret=True)

    def _tracked_ref(*args, **kwargs):
        _HostOp.reference_calls.append(args[0].shape[0])
        return orig_ref(*args, **kwargs)

    monkeypatch.setattr(fused, "qk_norm_rope_gate", _tracked_kernel)
    monkeypatch.setattr(fused, "qk_norm_rope_gate_reference", _tracked_ref)
    _HostOp.calls = []
    _HostOp.kernel_calls = []
    _HostOp.reference_calls = []
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def _custom_ops_native():
    compilation_config = CompilationConfig(
        mode=CompilationMode.NONE, custom_ops=["none"]
    )
    return patch.object(
        custom_op_mod, "get_cached_compilation_config", lambda: compilation_config
    )


def _layer(fused_qk_norm_rope=True, is_neox_style=True, heads=HEADS, kv_heads=KV_HEADS):
    """The attributes `_project_qkv_gate` reads, on real norm and rope modules."""
    generator = torch.Generator().manual_seed(0)
    with _custom_ops_native():
        q_norm = GemmaRMSNorm(HEAD_DIM, eps=1e-6)
        k_norm = GemmaRMSNorm(HEAD_DIM, eps=1e-6)
        rotary_emb = RotaryEmbedding(
            head_size=HEAD_DIM,
            rotary_dim=ROT,
            max_position_embeddings=4096,
            base=10000.0,
            is_neox_style=is_neox_style,
            dtype=torch.bfloat16,
        )
    for norm in (q_norm, k_norm):
        norm.weight.data.copy_(0.1 * torch.randn(HEAD_DIM, generator=generator))
    layer = SimpleNamespace(
        attn_output_gate=True,
        use_fused_qk_norm_rope_gate=False,
        fused_qk_norm_rope=fused_qk_norm_rope,
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=HEAD_DIM,
        q_size=heads * HEAD_DIM,
        kv_size=kv_heads * HEAD_DIM,
        q_norm=q_norm,
        k_norm=k_norm,
        rotary_emb=rotary_emb,
    )
    if fused_qk_norm_rope:
        fused._build_op(fused._op_key(layer))
    return layer


def _inputs(rows, seed=1):
    generator = torch.Generator().manual_seed(seed)
    width = (2 * HEADS + 2 * KV_HEADS) * HEAD_DIM
    qkv = torch.randn(rows, width, generator=generator).to(torch.bfloat16)
    positions = torch.randint(0, 4096, (rows,), generator=generator)
    return qkv, positions


@pytest.mark.parametrize("rows", [1, 13, 64])
def test_fused_projection_matches_the_eager_path(rows):
    layer = _layer()
    qkv, positions = _inputs(rows)
    want = Qwen3NextAttention._project_qkv_gate(layer, qkv, positions)
    got = fused.project_qkv_gate(layer, qkv, positions)
    assert got[2] is not None
    for name, a, b in zip(("q", "k", "v", "gate"), got, want):
        assert a.shape == b.shape and a.dtype == b.dtype, name
        # The eager path rounds the normed q/k to bf16 before the rope.
        torch.testing.assert_close(a, b, atol=3e-2, rtol=3e-2, msg=name)


def test_text_only_mrope_positions_take_the_first_row():
    """M-RoPE positions arrive as [3, rows]; with text only the three rows
    agree, and the fused projection equals the one on 1D positions."""
    layer = _layer()
    qkv, positions = _inputs(13)
    want = fused.project_qkv_gate(layer, qkv, positions)
    got = fused.project_qkv_gate(layer, qkv, positions.expand(3, -1).contiguous())
    for name, a, b in zip(("q", "k", "v", "gate"), got, want):
        torch.testing.assert_close(a, b, atol=0, rtol=0, msg=name)
    first, second = _HostOp.calls
    torch.testing.assert_close(second[4], first[4], atol=0, rtol=0)


def test_the_op_registers_with_the_real_bridge_and_its_fake_gives_the_shapes(
    monkeypatch,
):
    """The real ``pallas.jax_op`` (not the host stand-in) accepts the op, and
    its fake gives the outputs' shapes and dtypes under FakeTensorMode."""
    monkeypatch.setattr(fused, "pallas", pallas)
    # _build_op names an op by how many it holds (qk_norm_rope_gate_{len(_ops)})
    # and torch's op registry lasts the whole session; the other tests start
    # from an empty dict, so 901 placeholders give this one a name they never
    # reach.
    monkeypatch.setattr(fused, "_ops", {("unused", i): None for i in range(901)})
    key = (HEADS, KV_HEADS, HEAD_DIM, ROT, 1e-6)
    fused._build_op(key)
    op = fused._ops[key]
    rows = 24
    with FakeTensorMode():
        q, k, gate = op(
            torch.empty(rows, HEADS * 2 * HEAD_DIM, dtype=torch.bfloat16),
            torch.empty(rows, KV_HEADS * HEAD_DIM, dtype=torch.bfloat16),
            torch.empty(HEAD_DIM, dtype=torch.float32),
            torch.empty(HEAD_DIM, dtype=torch.float32),
            torch.empty(rows, ROT, dtype=torch.bfloat16),
        )
    assert (tuple(q.shape), q.dtype) == ((rows, HEADS * HEAD_DIM), torch.bfloat16)
    assert (tuple(k.shape), k.dtype) == ((rows, KV_HEADS * HEAD_DIM), torch.bfloat16)
    assert (tuple(gate.shape), gate.dtype) == ((rows, HEADS * HEAD_DIM), torch.bfloat16)


def test_the_norm_weights_loaded_after_construction_reach_the_kernel():
    """A layer arms the fused path when it is built, before the loader fills
    its norm weights: the kernel must get (1 + w) of the loaded weights, not
    of the initial ones."""
    layer = _layer(fused_qk_norm_rope=False)
    for norm in (layer.q_norm, layer.k_norm):
        norm.weight.data.zero_()  # GemmaRMSNorm's initial weight
    with set_current_vllm_config(_vllm_config(16, 0)):
        assert fused._prebuild(layer, model_config=None)
    generator = torch.Generator().manual_seed(7)
    loaded = [0.1 * torch.randn(HEAD_DIM, generator=generator) for _ in range(2)]
    for norm, weight in zip((layer.q_norm, layer.k_norm), loaded):
        norm.weight.data.copy_(weight)  # what weight loading does
    qkv, positions = _inputs(8)
    got = fused.project_qkv_gate(layer, qkv, positions)
    (args,) = _HostOp.calls
    for arg, weight in zip(args[2:4], loaded):
        torch.testing.assert_close(arg, weight.float() + 1.0, atol=0, rtol=0)
    want = Qwen3NextAttention._project_qkv_gate(layer, qkv, positions)
    for name, a, b in zip(("q", "k", "v", "gate"), got, want):
        torch.testing.assert_close(a, b, atol=3e-2, rtol=3e-2, msg=name)


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(Qwen3NextAttention, "__init__", Qwen3NextAttention.__init__)
    monkeypatch.setattr(
        Qwen3NextAttention,
        "_project_qkv_gate",
        Qwen3NextAttention._project_qkv_gate,
    )
    fused.install()


@pytest.mark.parametrize(
    "rows, min_rows, max_rows, enabled, uses_op, uses_kernel",
    [
        (64, 0, 64, True, True, True),
        (128, 0, 64, True, True, False),
        (4, 16, 64, True, True, False),
        (8, 0, 64, False, False, False),
    ],
)
def test_patch_forks_on_the_token_bucket(
    patched, monkeypatch, rows, min_rows, max_rows, enabled, uses_op, uses_kernel
):
    monkeypatch.setattr(fused, "MIN_ROWS", min_rows)
    monkeypatch.setattr(fused, "MAX_ROWS", max_rows)
    layer = _layer(fused_qk_norm_rope=enabled)
    q, k, v, gate = Qwen3NextAttention._project_qkv_gate(layer, *_inputs(rows))
    assert q.shape == (rows, HEADS * HEAD_DIM) and gate.shape == q.shape
    assert len(_HostOp.calls) == int(uses_op)
    assert len(_HostOp.kernel_calls) == int(uses_kernel)
    assert len(_HostOp.reference_calls) == int(uses_op and not uses_kernel)


@pytest.mark.parametrize("rows, uses_kernel", [(16384, True), (16385, False)])
def test_buckets_up_to_16384_rows_take_the_kernel(rows, uses_kernel):
    """A 16384-row bucket (MAX_ROWS) runs the kernel and a 16385-row bucket
    the JAX reference. The op is traced for its shapes only."""
    layer = _layer()
    fn = fused._ops[fused._op_key(layer)].fn
    jax.eval_shape(
        fn,
        jax.ShapeDtypeStruct((rows, 2 * HEADS * HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, KV_HEADS * HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((HEAD_DIM,), jnp.float32),
        jax.ShapeDtypeStruct((HEAD_DIM,), jnp.float32),
        jax.ShapeDtypeStruct((rows, ROT), jnp.float32),
    )
    assert _HostOp.kernel_calls == ([rows] if uses_kernel else [])
    assert _HostOp.reference_calls == ([] if uses_kernel else [rows])


@pytest.fixture
def restore_attention(monkeypatch):
    """Undo whatever a test installs on Qwen3NextAttention, and the GDN
    routing the Qwen3.5 rule wraps around vLLM's loader post-processing."""
    from vllm.model_executor.model_loader import base_loader

    monkeypatch.setattr(
        base_loader,
        "process_weights_after_loading",
        base_loader.process_weights_after_loading,
    )
    monkeypatch.setattr(Qwen3NextAttention, "__init__", Qwen3NextAttention.__init__)
    monkeypatch.setattr(
        Qwen3NextAttention,
        "_project_qkv_gate",
        Qwen3NextAttention._project_qkv_gate,
    )


QWEN35 = ["Qwen3_5MoeForConditionalGeneration"]
# The text config of the checkpoint the kernel was measured on
# (Qwen3.5-397B-A17B), and of main's CI model (Qwen3.5-35B-A3B).
SHAPE_397B = {"num_experts": 512, "hidden_size": 4096, "num_hidden_layers": 60}
SHAPE_35B = {"num_experts": 256, "hidden_size": 2048, "num_hidden_layers": 40}


def _model_config(architectures, shape=None):
    text = SimpleNamespace(**(shape or {}))
    return SimpleNamespace(architectures=architectures, hf_text_config=text)


@pytest.mark.parametrize(
    "case, installs",
    [
        ("none", False),
        # A stand-in without architectures, as the patch registry's tests pass.
        ("no-architectures", False),
        ("qwen3-next", False),
        ("35b", True),
        ("397b", True),
    ],
)
def test_the_patch_installs_for_qwen3_5_engines_only(restore_attention, case, installs):
    """Every Qwen3.5 engine gets the wrapper (each layer then follows the
    engine's rule, ``hooks.fused_qk_norm_rope``); any other model, Qwen3-Next
    among them, keeps vLLM's own attention methods."""
    original_init = Qwen3NextAttention.__init__
    original_project = Qwen3NextAttention._project_qkv_gate
    model_config = {
        "none": None,
        "no-architectures": SimpleNamespace(
            hf_config=SimpleNamespace(model_type="llama")
        ),
        "qwen3-next": _model_config(["Qwen3NextForCausalLM"], SHAPE_397B),
        "35b": _model_config(QWEN35, SHAPE_35B),
        "397b": _model_config(QWEN35, SHAPE_397B),
    }[case]
    result = hooks.maybe_install_fused_qk_norm_rope(model_config)
    # False keeps the patch eligible for the next lifecycle stage.
    assert result is (None if installs else False)
    assert (Qwen3NextAttention._project_qkv_gate is not original_project) is installs
    assert (Qwen3NextAttention.__init__ is not original_init) is installs


def test_main_ci_model_computes_mains_projection_bit_for_bit(
    restore_attention, monkeypatch
):
    """On main's CI model (Qwen3.5-35B-A3B), whose engine the rule leaves off,
    a layer keeps vLLM's own projection, so its outputs equal main's
    exactly."""
    monkeypatch.setattr(hooks, "_chip_family", lambda: "7x")
    original_project = Qwen3NextAttention._project_qkv_gate
    assert (
        hooks.maybe_install_fused_qk_norm_rope(_model_config(QWEN35, SHAPE_35B)) is None
    )
    layer = _layer(fused_qk_norm_rope=False)
    with set_current_vllm_config(_vllm_config(16, 0, setting=None, shape=SHAPE_35B)):
        layer.fused_qk_norm_rope = fused._prebuild(layer, model_config=None)
    assert layer.fused_qk_norm_rope is False
    qkv, positions = _inputs(13)
    got = Qwen3NextAttention._project_qkv_gate(layer, qkv, positions)
    want = original_project(layer, qkv, positions)
    assert not _HostOp.calls
    for a, b in zip(got, want):
        assert torch.equal(a, b)


@pytest.mark.parametrize(
    "heads, kv_heads",
    [
        # Qwen3.5-397B-A17B at TP1 (prefill legs), TP2 and TP8 (decode legs).
        (32, 2),
        (16, 1),
        (4, 1),
        # The 397B at TP4, and Qwen3.5-35B-A3B at TP1 and TP2.
        (8, 1),
        (16, 2),
    ],
)
def test_prebuild_arms_any_head_count_when_the_setting_is_on(heads, kv_heads):
    """``fused_qk_norm_rope: true`` runs the kernel at any head count it can
    compute, not only the validation entries'."""
    layer = _layer(fused_qk_norm_rope=False, heads=heads, kv_heads=kv_heads)
    with set_current_vllm_config(_vllm_config(16, 0)):
        assert fused._prebuild(layer, model_config=None)
    assert bool(fused._ops)


@pytest.mark.parametrize(
    "setting, kv_role, tp, dcp, arms",
    [
        # Unset: on at a validation entry's decode leg (TP8 + DCP4), off on
        # main's C1 (TP1, no KV transfer).
        (None, "kv_consumer", 8, 4, True),
        (None, None, 1, 1, False),
        (False, "kv_consumer", 8, 4, False),
        (True, None, 1, 1, True),
    ],
)
def test_prebuild_follows_the_engines_rule(
    monkeypatch, setting, kv_role, tp, dcp, arms
):
    """A layer reads the rule from the engine config it is built under."""
    monkeypatch.setattr(hooks, "_chip_family", lambda: "7x")
    config = _vllm_config(16, 0, setting=setting)
    config.kv_transfer_config = (
        None if kv_role is None else SimpleNamespace(kv_role=kv_role)
    )
    config.parallel_config.tensor_parallel_size = tp
    config.parallel_config.decode_context_parallel_size = dcp
    layer = _layer(fused_qk_norm_rope=False)
    with set_current_vllm_config(config):
        assert fused._prebuild(layer, model_config=None) is arms
    assert bool(fused._ops) is arms


def test_install_wraps_the_attention_once(restore_attention):
    fused.install()
    project = Qwen3NextAttention._project_qkv_gate
    init = Qwen3NextAttention.__init__
    fused.install()
    assert Qwen3NextAttention._project_qkv_gate is project
    assert Qwen3NextAttention.__init__ is init


def _vllm_config(max_num_seqs, num_speculative_tokens, setting=True, shape=None):
    """An engine config for a Qwen3.5 model (the 397B's checkpoint shape by
    default) with ``fused_qk_norm_rope`` set to ``setting`` (None: unset)."""
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    config.model_config = _model_config(QWEN35, SHAPE_397B if shape is None else shape)
    config.additional_config = (
        {} if setting is None else {"qwen3_5": {"fused_qk_norm_rope": setting}}
    )
    config.scheduler_config.max_num_seqs = max_num_seqs
    if num_speculative_tokens:
        config.speculative_config = SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens
        )
    return config


@pytest.mark.parametrize(
    "max_num_seqs, k, armed",
    [(16, 3, "kernel"), (fused.MAX_ROWS // 2, 3, "JAX reference"), (64, 0, "kernel")],
)
def test_prebuild_logs_which_path_decode_takes(monkeypatch, max_num_seqs, k, armed):
    messages = []
    monkeypatch.setattr(
        fused.logger, "info_once", lambda msg, *args: messages.append(msg % args)
    )
    layer = _layer(fused_qk_norm_rope=False)
    with set_current_vllm_config(_vllm_config(max_num_seqs, k)):
        assert fused._prebuild(layer, model_config=None)
    assert len(fused._ops) == 1
    (message,) = messages
    assert message.endswith(f"runs the {armed}.")
    assert f"<= {fused.MAX_ROWS // (1 + k)} requests" in message


@pytest.mark.parametrize(
    "is_neox_style, multimodal, reason",
    [
        (False, None, "not NeoX"),
        (True, SimpleNamespace(language_model_only=False), "--language-model-only"),
    ],
)
def test_prebuild_declines_what_the_kernel_cannot_compute(
    monkeypatch, is_neox_style, multimodal, reason
):
    warnings = []
    monkeypatch.setattr(
        fused.logger, "warning_once", lambda msg, *args: warnings.append(msg % args)
    )
    model_config = SimpleNamespace(multimodal_config=multimodal)
    layer = _layer(fused_qk_norm_rope=False, is_neox_style=is_neox_style)
    with set_current_vllm_config(_vllm_config(16, 0)):
        assert not fused._prebuild(layer, model_config)
    assert not fused._ops
    assert reason in warnings[0]


def test_prebuild_declines_a_compacted_rope_cache(monkeypatch):
    """A NeoX cache whose trailing angle pairs were compacted away holds fewer
    columns than the rotary dims the kernel reads."""
    warnings = []
    monkeypatch.setattr(
        fused.logger, "warning_once", lambda msg, *args: warnings.append(msg % args)
    )
    layer = _layer(fused_qk_norm_rope=False)
    rope = layer.rotary_emb
    half = ROT // 2
    compact = torch.cat(
        (rope.cos_sin_cache[:, : half - 4], rope.cos_sin_cache[:, half : ROT - 4]), -1
    )
    rope.register_buffer("cos_sin_cache", compact, persistent=False)
    with set_current_vllm_config(_vllm_config(16, 0)):
        assert not fused._prebuild(layer, SimpleNamespace(multimodal_config=None))
    assert not fused._ops
    assert f"holds {ROT - 8} of the {ROT} rotary columns" in warnings[0]


def test_prebuild_declines_an_odd_rotary_width(monkeypatch):
    """The kernel rotates [cos | sin] halves, so an odd rotary width is
    declined with its value named, not asserted."""
    warnings = []
    monkeypatch.setattr(
        fused.logger, "warning_once", lambda msg, *args: warnings.append(msg % args)
    )
    layer = _layer(fused_qk_norm_rope=False)
    rope = layer.rotary_emb
    rope.rotary_dim = ROT - 1
    rope.register_buffer(
        "cos_sin_cache", rope.cos_sin_cache[:, : ROT - 1].clone(), persistent=False
    )
    with set_current_vllm_config(_vllm_config(16, 0)):
        assert not fused._prebuild(layer, SimpleNamespace(multimodal_config=None))
    assert not fused._ops
    assert f"rotary_dim {ROT - 1} is not an even width" in warnings[0]


def test_prebuild_arms_both_backbone_and_eagle_head_graphs():
    """Because the row-count fork lives inside the lowered JAX op rather than
    in Python during Dynamo tracing, both 'backbone' and 'eagle_head' arm."""
    from vllm.compilation import backends

    layer = _layer(fused_qk_norm_rope=False)
    assert backends.model_tag == "backbone"
    with set_current_vllm_config(_vllm_config(16, 3)):
        assert fused._prebuild(layer, model_config=None)
        with backends.set_model_tag("eagle_head"):
            assert fused._prebuild(layer, model_config=None)
    assert len(fused._ops) == 1
