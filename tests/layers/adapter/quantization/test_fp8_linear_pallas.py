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
"""Checks of the TPU_FP8_LINEAR_PALLAS_SITES wiring: site selection, load-time
padding, the routing of `apply`, the call of the kernel for at most 16 rows, and
the XLA path for more rows (XLA on the stored weight). The kernel itself is tested
in tests/kernels/test_fp8_skinny_matmul.py.

Only `test_small_rows_call_the_kernel` and `test_torch_op_matches_jax` run the
Mosaic kernel, so only they are marked `tpu_test`. The other tests run in the CPU
lane."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.distributed import parallel_state
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.model_loader.utils import process_weights_after_loading

from vllm_torchtpu.kernels.quantized_matmul import fp8_skinny
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul
from vllm_torchtpu.layers.adapter.linear_common import (
    FP8_PALLAS_N_ATTR,
    WEIGHT_FLIPPED_ATTR,
    _fp8_linear_pallas_jax,
    quantized_matmul_pallas,
)
from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod
from vllm_torchtpu.layers.adapter.quantization.online_fp8 import attach_online_fp8
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

# A list of three sites, used by the selection tests.
THREE_SITES = "fused_qkv_a_proj,q_b_proj,self_attn.o_proj"


@pytest.mark.parametrize(
    "prefix,expected",
    [
        ("model.layers.3.self_attn.fused_qkv_a_proj", True),
        ("model.layers.3.self_attn.q_b_proj", True),
        ("model.layers.3.self_attn.o_proj", True),
        ("model.layers.0.mlp.gate_up_proj", False),  # not in the list
        ("model.layers.5.mlp.shared_experts.gate_up_proj", False),
        ("model.layers.5.self_attn.indexer.wq_b", False),
        ("model.layers.0.mlp.down_proj", False),
        ("model.layers.3.self_attn.xq_b_proj", False),  # "."-bounded suffix
        ("", False),
    ],
)
def test_site_selection(monkeypatch, prefix, expected):
    monkeypatch.setenv("TPU_FP8_LINEAR_PALLAS_SITES", THREE_SITES)
    assert fp8_mod._fp8_linear_pallas_selected(prefix) is expected


@pytest.mark.parametrize("value", [None, "", " , "])
def test_site_selection_off_by_default(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("TPU_FP8_LINEAR_PALLAS_SITES", raising=False)
    else:
        monkeypatch.setenv("TPU_FP8_LINEAR_PALLAS_SITES", value)
    assert not fp8_mod._fp8_linear_pallas_selected("model.layers.3.self_attn.o_proj")
    assert not fp8_mod._fp8_linear_pallas_selected("self_attn.o_proj")


def test_site_selection_custom_list(monkeypatch):
    monkeypatch.setenv("TPU_FP8_LINEAR_PALLAS_SITES", " q_b_proj , ")
    assert fp8_mod._fp8_linear_pallas_selected("a.q_b_proj")
    assert not fp8_mod._fp8_linear_pallas_selected("a.self_attn.o_proj")
    monkeypatch.setenv("TPU_FP8_LINEAR_PALLAS_SITES", "mlp.gate_up_proj")
    assert fp8_mod._fp8_linear_pallas_selected("model.layers.0.mlp.gate_up_proj")


def test_sites_reach_remote_workers():
    """Each worker reads the setting in its post-load hook, so the platform passes
    it to remote workers."""
    assert "TPU_FP8_LINEAR_PALLAS_SITES" in TpuPlatform.additional_env_vars


def test_padded_n():
    assert fp8_skinny.padded_n(2624) == 2688
    assert fp8_skinny.padded_n(6144) == 6144
    assert fp8_skinny.padded_n(1) == 128


def _fp8_layer(n_in, n_out, seed=0):
    g = torch.Generator().manual_seed(seed)
    layer = torch.nn.Module()
    w = (torch.randn(n_in, n_out, generator=g) * 10).to(torch.float8_e4m3fn)
    s = torch.rand(n_out, generator=g, dtype=torch.float32) + 0.5
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(s, requires_grad=False)
    return layer


def test_padded_kernel_copy_moves_bytes(monkeypatch):
    synced = []
    monkeypatch.setattr(fp8_mod, "_sync_on_tpu", synced.append)
    layer = _fp8_layer(64, 200)
    fp8_mod._set_fp8_pallas_copy(layer)
    wp, sp = layer.weight_pallas, layer.weight_scale_pallas
    assert wp.shape == (64, 256) and wp.dtype == torch.float8_e4m3fn
    assert torch.equal(wp[:, :200].view(torch.uint8), layer.weight.view(torch.uint8))
    assert torch.all(wp[:, 200:].view(torch.uint8) == 0)
    assert torch.equal(sp[:200], layer.weight_scale) and torch.all(sp[200:] == 1.0)
    # the original weight is untouched (the M > 16 path keeps reading it)
    assert layer.weight.shape == (64, 200)
    # rebuilding (the reload path) replaces, not duplicates, the copy
    fp8_mod._set_fp8_pallas_copy(layer)
    # every build, the first and the reload, syncs the copy it made
    assert len(synced) == 2
    assert synced[-1][0] is layer.weight_pallas
    assert synced[-1][1] is layer.weight_scale_pallas
    assert sorted(n for n, _ in layer.named_parameters()) == [
        "weight",
        "weight_pallas",
        "weight_scale",
        "weight_scale_pallas",
    ]


# (k, logical n) of two fp8_skinny.TUNED shapes; 2624 has a padded kernel copy.
FALLBACK_SHAPES = [(6144, 2624), (1024, 6144)]


@pytest.mark.parametrize("k,n", FALLBACK_SHAPES)
@pytest.mark.parametrize("m", [17, 32])
def test_fallback_path_reads_the_original_weight(monkeypatch, k, n, m):
    """M > 16 stays on XLA and reads the original (unpadded) weight, so it is the
    incumbent's computation exactly, with or without a padded kernel copy. The
    shapes are tuned, so only the row count keeps these calls off the kernel.

    The kernel copy here holds zero weights and unit scales, values that differ
    from `(w, s)`. A fallback that read the kernel copy would return zeros, so the
    compare with `ref` fails for it."""
    monkeypatch.setattr(fp8_skinny, "_on_tuned_generation", lambda: True)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((m, k), dtype=np.float32), jnp.bfloat16)
    w = np.clip(rng.standard_normal((k, n)) * 50, -448, 448)
    w = jnp.asarray(w, jnp.float8_e4m3fn)
    s = jnp.asarray(rng.random(n) + 0.5, jnp.float32)
    n_pad = fp8_skinny.padded_n(n)
    wp = jnp.zeros((k, n_pad), jnp.float8_e4m3fn)
    sp = jnp.ones((n_pad,), jnp.float32)
    # Control: the kernel takes this weight at 16 rows but not at m rows.
    assert fp8_skinny.supports(x[:16], wp, sp) and not fp8_skinny.supports(x, wp, sp)
    ref = np.asarray(jax.jit(xla_quantized_matmul)(x, w, s), np.float32)
    assert np.any(ref != 0)
    y1 = jax.jit(_fp8_linear_pallas_jax)(x, w, s, wp, sp)
    y0 = jax.jit(_fp8_linear_pallas_jax)(x, w, s)
    np.testing.assert_array_equal(np.asarray(y1, np.float32), ref)
    np.testing.assert_array_equal(np.asarray(y0, np.float32), ref)


@pytest.mark.parametrize("n_out,copy", [(16, True), (128, False)])
def test_post_load_hook_selects_and_pads(monkeypatch, n_out, copy):
    """End to end through vLLM's post-load pass (online FP8 on a BF16 checkpoint, as
    tests/layers/adapter/quantization/test_online_fp8.py does): a selected layer is
    marked, a non-lane-multiple width gets the padded kernel copy, and the original
    weight keeps the incumbent's flipped layout. A second pass changes nothing,
    because online FP8 returns before the reload branch.
    `test_reload_rebuilds_the_padded_copy` covers that branch."""
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=1)
    )
    monkeypatch.setenv("TPU_FP8_LINEAR_PALLAS_SITES", "proj")
    # only measured (K, N) shapes on a tuned TPU are routed; register this toy one
    monkeypatch.setitem(fp8_skinny.TUNED, (32, 128), ("n", 128, 1))
    monkeypatch.setattr(fp8_skinny, "_on_tuned_generation", lambda: True)
    config = fp8_mod.VllmFp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["proj"],
        }
    )
    attach_online_fp8(
        config,
        SimpleNamespace(
            additional_config={
                "tpu_online_fp8": {
                    "enabled": True,
                    "targets": ["proj"],
                    "weight_scheme": "per_channel",
                }
            }
        ),
    )
    layer = ReplicatedLinear(
        32,
        n_out,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix="proj",
        disable_tp=True,
    )
    model = torch.nn.Module()
    model.add_module("proj", layer)
    src = torch.linspace(-3, 3, n_out * 32).reshape(n_out, 32).to(torch.bfloat16)
    layer.weight.weight_loader(layer.weight, src)
    model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        quantization=None,
        word_embeddings_untied_by_checkpoint=False,
    )
    process_weights_after_loading(model, model_config, torch.device("cpu"))
    assert getattr(layer, FP8_PALLAS_N_ATTR) == n_out
    assert getattr(layer, WEIGHT_FLIPPED_ATTR)
    assert layer.weight.shape == (32, n_out)
    assert hasattr(layer, "weight_pallas") is copy
    monkeypatch.delitem(fp8_skinny.TUNED, (32, 128))
    other = ReplicatedLinear(
        32,
        n_out,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix="proj",
        disable_tp=True,
    )
    other.weight.weight_loader(other.weight, src)
    other.quant_method.process_weights_after_loading(other)
    assert not hasattr(other, FP8_PALLAS_N_ATTR), "untuned shapes stay on XLA"
    monkeypatch.setitem(fp8_skinny.TUNED, (32, 128), ("n", 128, 1))
    # A TPU generation TUNED was not measured on: the load-time check refuses the
    # layer as supports() would at call time, so no padded copy is built.
    monkeypatch.setattr(fp8_skinny, "_on_tuned_generation", lambda: False)
    off_gen = ReplicatedLinear(
        32,
        n_out,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix="proj",
        disable_tp=True,
    )
    off_gen.weight.weight_loader(off_gen.weight, src)
    off_gen.quant_method.process_weights_after_loading(off_gen)
    assert not hasattr(off_gen, FP8_PALLAS_N_ATTR), "untuned TPU stays on XLA"
    assert not hasattr(off_gen, "weight_pallas")
    monkeypatch.setattr(fp8_skinny, "_on_tuned_generation", lambda: True)
    if copy:
        assert layer.weight_pallas.shape == (32, 128)
        raw = layer.weight_pallas.view(torch.uint8)
        assert torch.equal(raw[:, :n_out], layer.weight.view(torch.uint8))
    before = {n: p.detach().clone() for n, p in layer.named_parameters()}
    process_weights_after_loading(model, model_config, torch.device("cpu"))
    after = dict(layer.named_parameters())
    assert sorted(before) == sorted(after)
    for n, p in before.items():
        assert torch.equal(p.view(torch.uint8), after[n].detach().view(torch.uint8))


def _serialized_fp8_layer(monkeypatch, g):
    """Builds a `ReplicatedLinear(32, 16)` with prefix "proj" on an FP8-serialized
    per-channel config, selected by `TPU_FP8_LINEAR_PALLAS_SITES`, and loads a
    random checkpoint weight `[16, 32]` with scale `[16, 1]` into it. The shape
    `(32, padded_n(16))` is registered in `TUNED` for the test, so the layer gets
    a padded kernel copy when the post-load hook runs."""
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=1)
    )
    monkeypatch.setenv("TPU_FP8_LINEAR_PALLAS_SITES", "proj")
    monkeypatch.setitem(fp8_skinny.TUNED, (32, 128), ("n", 128, 1))
    monkeypatch.setattr(fp8_skinny, "_on_tuned_generation", lambda: True)
    config = fp8_mod.VllmFp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=None,
    )
    config.is_channel_quant = True
    layer = ReplicatedLinear(
        32,
        16,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix="proj",
        disable_tp=True,
    )
    assert isinstance(layer.quant_method, fp8_mod.VllmFp8LinearMethodTPU)
    # Checkpoint layout: weight [n_out, n_in], scale [n_out, 1].
    layer.weight.data.copy_(
        (torch.randn(16, 32, generator=g) * 10).to(torch.float8_e4m3fn)
    )
    layer.weight_scale.data.copy_(torch.rand(16, 1, generator=g) + 0.5)
    return layer


def test_reload_rebuilds_the_padded_copy(monkeypatch):
    """A reload of an FP8-serialized checkpoint writes new bytes into the flipped
    weight and runs the post-load hook again. The hook must rebuild the padded
    kernel copy from the new bytes, or calls of at most 16 rows would read the old
    weight."""
    g = torch.Generator().manual_seed(0)
    layer = _serialized_fp8_layer(monkeypatch, g)
    layer.quant_method.process_weights_after_loading(layer)
    assert getattr(layer, WEIGHT_FLIPPED_ATTR) and layer.weight.shape == (32, 16)
    assert getattr(layer, FP8_PALLAS_N_ATTR) == 16
    assert layer.weight_pallas.shape == (32, 128)
    old_bytes = layer.weight_pallas.view(torch.uint8).clone()

    new = (torch.randn(32, 16, generator=g) * 10).to(torch.float8_e4m3fn)
    layer.weight.data.copy_(new)
    layer.quant_method.process_weights_after_loading(layer)
    raw = layer.weight_pallas.view(torch.uint8)
    assert not torch.equal(raw, old_bytes)
    assert raw.shape == (32, 128)
    assert torch.equal(raw[:, :16], new.view(torch.uint8))
    assert torch.all(raw[:, 16:] == 0)


def test_selected_layer_with_w8a16_warns(monkeypatch):
    """A selected layer with a W8A16 row limit above 0 still takes the kernel
    path, and the load logs that W8A16 does not apply to it."""
    warnings = []
    monkeypatch.setattr(
        fp8_mod.logger,
        "warning_once",
        lambda msg, *a, **kw: warnings.append(msg % a),
    )
    layer = _serialized_fp8_layer(monkeypatch, torch.Generator().manual_seed(1))
    layer.quant_method.w8a16_max_rows = 8
    layer.quant_method.process_weights_after_loading(layer)
    assert getattr(layer, FP8_PALLAS_N_ATTR) == 16
    w8a16 = [w for w in warnings if "W8A16" in w]
    assert len(w8a16) == 1 and "here 8" in w8a16[0]


# A layer of n_in=1024, n_out=6144 (a TUNED shape), as (weight, scale) pairs the
# kernel cannot take, with the part of the refusal reason each one gives.
REFUSED_WEIGHTS = {
    "blockwise scale": (
        torch.zeros(1024, 6144, dtype=torch.float8_e4m3fn),
        torch.ones(1, 8, 1, 6144),
        "not one value per output column",
    ),
    "per-tensor scale": (
        torch.zeros(1024, 6144, dtype=torch.float8_e4m3fn),
        torch.ones(1),
        "not one value per output column",
    ),
    "e5m2 weight": (
        torch.zeros(1024, 6144, dtype=torch.float8_e5m2),
        torch.ones(6144),
        "is not float8_e4m3fn",
    ),
    "int8 weight": (
        torch.zeros(1024, 6144, dtype=torch.int8),
        torch.ones(6144),
        "is not float8_e4m3fn",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSED_WEIGHTS))
def test_refusal_reasons(monkeypatch, case):
    """Each weight or scale the kernel cannot read is refused at load, on a TUNED
    shape and a tuned TPU, so only the checked property causes the refusal."""
    monkeypatch.setattr(fp8_skinny, "_on_tuned_generation", lambda: True)
    weight, scale, reason_part = REFUSED_WEIGHTS[case]
    reason = fp8_mod._fp8_linear_pallas_refusal(False, weight, scale, 1024, 6144)
    assert reason is not None and reason_part in reason
    # Control: the same shape with a per-channel E4M3 weight is accepted.
    ok_weight = torch.zeros(1024, 6144, dtype=torch.float8_e4m3fn)
    assert (
        fp8_mod._fp8_linear_pallas_refusal(
            False, ok_weight, torch.ones(6144), 1024, 6144
        )
        is None
    )


def test_refusal_keep_vllm_layout():
    """A layer that keeps vLLM's [n_out, n_in] weight layout is refused before any
    shape check, because the kernel reads a K-major weight."""
    layer = _fp8_layer(64, 200)
    reason = fp8_mod._fp8_linear_pallas_refusal(
        True, layer.weight, layer.weight_scale, 64, 200
    )
    assert reason is not None and "[n_out, n_in]" in reason


class _Recorder:
    """Stands in for a matmul entry point: records its positional args (and its
    keyword args in `kwargs`), returns a fixed output."""

    def __init__(self, out):
        self.out, self.calls, self.kwargs = out, [], []

    def __call__(self, *args, **kwargs):
        self.calls.append(args)
        self.kwargs.append(kwargs)
        return self.out


def _apply(monkeypatch, layer, x, bias=None):
    """Run `VllmFp8LinearMethodTPU.apply` with both matmul paths recorded."""
    out_xla, out_pallas = torch.full((4, 200), 1.0), torch.full((4, 200), 2.0)
    xla, pallas = _Recorder(out_xla), _Recorder(out_pallas)
    monkeypatch.setattr(fp8_mod, "quantized_matmul", xla)
    monkeypatch.setattr(fp8_mod, "quantized_matmul_pallas", pallas)
    # apply() reads one attribute of the method: the W8A16 row limit, 0 = off.
    method = object.__new__(fp8_mod.VllmFp8LinearMethodTPU)
    method.w8a16_max_rows = 0
    y = method.apply(layer, x, bias)
    return y, xla, pallas


def _same(got, want):
    return all(a is b for a, b in zip(got, want, strict=True))


def test_apply_unmarked_layer_takes_xla(monkeypatch):
    layer, x = _fp8_layer(64, 200), torch.randn(4, 64)
    y, xla, pallas = _apply(monkeypatch, layer, x)
    assert pallas.calls == [] and len(xla.calls) == 1
    assert _same(xla.calls[0], (x, layer.weight, layer.weight_scale))
    assert xla.kwargs[0] == {"w8a16_max_rows": 0}
    assert y is xla.out


def test_apply_marker_none_is_unmarked(monkeypatch):
    layer = _fp8_layer(64, 200)
    setattr(layer, fp8_mod.FP8_PALLAS_N_ATTR, None)
    _, xla, pallas = _apply(monkeypatch, layer, torch.randn(4, 64))
    assert pallas.calls == [] and len(xla.calls) == 1


def test_apply_marked_layer_takes_pallas(monkeypatch):
    layer, x = _fp8_layer(64, 256), torch.randn(4, 64)
    setattr(layer, fp8_mod.FP8_PALLAS_N_ATTR, 256)
    y, xla, pallas = _apply(monkeypatch, layer, x)
    assert xla.calls == [] and len(pallas.calls) == 1
    assert _same(pallas.calls[0][:3], (x, layer.weight, layer.weight_scale))
    assert pallas.calls[0][3:] == (None, None)  # lane-aligned: no padded copy
    assert y is pallas.out


def test_apply_marked_layer_passes_padded_copy(monkeypatch):
    layer, x = _fp8_layer(64, 200), torch.randn(4, 64)
    setattr(layer, fp8_mod.FP8_PALLAS_N_ATTR, 200)
    fp8_mod._set_fp8_pallas_copy(layer)
    _, xla, pallas = _apply(monkeypatch, layer, x)
    assert xla.calls == [] and len(pallas.calls) == 1
    want = (x, layer.weight, layer.weight_scale)
    want += (layer.weight_pallas, layer.weight_scale_pallas)
    assert _same(pallas.calls[0], want)


@pytest.mark.parametrize("marked", [False, True])
def test_apply_adds_bias_on_both_paths(monkeypatch, marked):
    layer = _fp8_layer(64, 200)
    if marked:
        setattr(layer, fp8_mod.FP8_PALLAS_N_ATTR, 200)
    bias = torch.arange(200, dtype=torch.float32)
    y, xla, pallas = _apply(monkeypatch, layer, torch.randn(4, 64), bias)
    taken = pallas if marked else xla
    assert torch.equal(y, taken.out + bias)


def test_apply_keep_vllm_layout_transposes_for_xla(monkeypatch):
    """A raw-layout [n_out, n_in] weight reaches XLA as its (k, n) view."""
    layer = _fp8_layer(200, 64)
    setattr(layer, fp8_mod.KEEP_VLLM_LAYOUT_ATTR, True)
    _, xla, _ = _apply(monkeypatch, layer, torch.randn(4, 64))
    w = xla.calls[0][1]
    assert w.shape == (64, 200)
    assert torch.equal(
        w.view(torch.uint8), layer.weight.transpose(0, 1).view(torch.uint8)
    )


# (k, logical n) of three fp8_skinny.TUNED shapes; 2624 runs on the padded copy.
KERNEL_SHAPES = [(6144, 2624), (2048, 16384), (1024, 6144)]


@pytest.mark.tpu_test
@pytest.mark.parametrize("k,n", KERNEL_SHAPES)
@pytest.mark.parametrize("m", [1, 4, 16])
def test_small_rows_call_the_kernel(k, n, m):
    """At most 16 rows, `_fp8_linear_pallas_jax` gives bit for bit the kernel on the
    kernel's weight (the padded copy when there is one), cut back to n columns."""
    rng = np.random.default_rng(k + n + m)
    x = jnp.asarray(rng.standard_normal((m, k), dtype=np.float32), jnp.bfloat16)
    w = np.clip(rng.standard_normal((k, n)) * 50, -448, 448)
    w = jnp.asarray(w, jnp.float8_e4m3fn)
    s = jnp.asarray(rng.random(n) + 0.5, jnp.float32)
    n_pad = fp8_skinny.padded_n(n)
    if n_pad == n:
        y = jax.jit(_fp8_linear_pallas_jax)(x, w, s)
        wk, sk = w, s
    else:
        wk = jnp.pad(w.astype(jnp.float32), ((0, 0), (0, n_pad - n)))
        wk = wk.astype(jnp.float8_e4m3fn)
        sk = jnp.pad(s, (0, n_pad - n), constant_values=1.0)
        y = jax.jit(_fp8_linear_pallas_jax)(x, w, s, wk, sk)
    assert fp8_skinny.supports(x, wk, sk)
    want = jax.jit(lambda a, b, c: fp8_skinny.fp8_skinny_matmul(a, b, c)[:, :n])(
        x, wk, sk
    )
    assert y.shape == (m, n)
    np.testing.assert_array_equal(
        np.asarray(y, np.float32), np.asarray(want, np.float32)
    )


def _to_tpu(a: jax.Array) -> torch.Tensor:
    """Copies a JAX array to a torch tensor on the TPU with the same bytes."""
    a = np.array(a)
    if a.dtype == jnp.float8_e4m3fn:
        return torch.from_numpy(a.view(np.uint8)).view(torch.float8_e4m3fn).to("tpu")
    return torch.from_numpy(a).to("tpu")


# (k, logical n) of two fp8_skinny.TUNED shapes: 2624 has a padded kernel copy,
# 6144 has none.
OP_SHAPES = [(6144, 2624), (1024, 6144)]


@pytest.mark.tpu_test
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("k,n", OP_SHAPES)
@pytest.mark.parametrize("rows", [4, 32])
def test_torch_op_matches_jax(k, n, rows, compiled):
    """`quantized_matmul_pallas` on a 3-D activation `[2, rows / 2, k]` gives bit
    for bit `_fp8_linear_pallas_jax` on the flattened `[rows, k]` input.

    This runs the registered torch op: the unpadded op with three arguments, the
    padded op with five. The compiled case traces it with
    `torch.compile(fullgraph=True)`, so the reshape back to 3-D runs on the fake's
    output shape. At 4 rows the kernel runs; at 32 rows XLA runs.
    """
    rng = np.random.default_rng(k + n + rows)
    x32 = rng.standard_normal((2, rows // 2, k), dtype=np.float32)
    w = np.clip(rng.standard_normal((k, n)) * 50, -448, 448)
    w = jnp.asarray(w, jnp.float8_e4m3fn)
    s = jnp.asarray(rng.random(n) + 0.5, jnp.float32)
    n_pad = fp8_skinny.padded_n(n)
    if n_pad == n:
        args, wk, sk = (w, s), w, s
    else:
        wk = jnp.pad(w.astype(jnp.float32), ((0, 0), (0, n_pad - n)))
        wk = wk.astype(jnp.float8_e4m3fn)
        sk = jnp.pad(s, (0, n_pad - n), constant_values=1.0)
        args = (w, s, wk, sk)
    x_flat = jnp.asarray(x32.reshape(rows, k), jnp.bfloat16)
    # Control: the kernel takes the call at 4 rows and not at 32 rows.
    assert bool(fp8_skinny.supports(x_flat, wk, sk)) == (rows <= 16)
    want = np.asarray(jax.jit(_fp8_linear_pallas_jax)(x_flat, *args), np.float32)

    x = torch.from_numpy(x32).to(torch.bfloat16).to("tpu")
    targs = [_to_tpu(a) for a in args]
    # An eager call builds the op outside Dynamo: building takes a Lock.
    got = quantized_matmul_pallas(x, *targs)
    if compiled:
        torch._dynamo.reset()
        fn = torch.compile(quantized_matmul_pallas, backend="eager", fullgraph=True)
        got = fn(x, *targs)
    assert got.shape == (2, rows // 2, n) and got.dtype == torch.bfloat16
    np.testing.assert_array_equal(got.cpu().float().numpy().reshape(rows, n), want)
