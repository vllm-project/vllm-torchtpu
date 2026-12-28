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
"""Parity and trace tests of DFlash2 Beam ops (``conv_residual_norm``, ``context_kv``).

References restate ``_conv_residual_norm_kernel`` in upstream
``vllm/models/beam/nvidia/dflash2_conv_ops.py`` and ``_context_kv_kernel`` in
``vllm/models/beam/nvidia/dflash2_context_ops.py`` (vLLM v0.34.0) with their
FP32 math and rounding points (unfused mul+add; CUDA uses ``tl.fma``).
"""

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

from tests.models.beam.test_beam import (
    BF16,
    EPS,
    _randn,
    _ref_rms,
    _strided,
    _to_device,
)
from tests.spec_decode.test_dflash2_layers import _ref_grouped_conv
from vllm_torchtpu import rope_in_graph_flag, rope_patch
from vllm_torchtpu.models.beam import ops
from vllm_torchtpu.models.beam.dflash2 import conv_residual_norm

GROUP_SIZE, CHANNELS, NUM_REQS = 16, 64, 3
CONV_CASES = [
    pytest.param(8, 2, False, id="block8-taps2"),
    pytest.param(16, 2, False, id="block16-taps2"),
    pytest.param(5, 3, False, id="block5-taps3"),
    pytest.param(8, 2, True, id="strided"),
]


def _make_args(block_size, taps, strided):
    gen = torch.Generator().manual_seed(0)
    rows = NUM_REQS * block_size
    alloc = _strided if strided else _randn
    delta = _randn(gen, rows, taps, CHANNELS // GROUP_SIZE + int(strided))
    return (
        alloc(gen, rows, CHANNELS),
        delta[..., :-1] if strided else delta,
        _randn(gen, taps, CHANNELS),
        alloc(gen, rows, CHANNELS),
        _randn(gen, CHANNELS),
    )


def _run_conv(args, block_size, *, backend=None, device=None):
    def fn(x, d, b, r, w):
        return conv_residual_norm(x, d, b, r, w, EPS, block_size, GROUP_SIZE)

    run_args = tuple(_to_device(a, device) for a in args) if device else args
    if backend is not None:
        torch._dynamo.reset()
        fn = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
    return tuple(out.cpu() for out in fn(*run_args))


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize(("block_size", "taps", "strided"), CONV_CASES)
@torch.no_grad()
def test_conv_residual_norm_matches_reference(block_size, taps, strided, compiled):
    """Matches kernel reference bit-exact without mutating residual."""
    args = _make_args(block_size, taps, strided)
    x, delta, base, residual, weight = args
    conv = _ref_grouped_conv(x, delta, base, block_size, GROUP_SIZE)
    new_residual = (conv.float() + residual.float()).to(BF16)
    expected = (_ref_rms(new_residual, weight), new_residual)
    residual_before = residual.clone()
    actual = _run_conv(args, block_size, backend="eager" if compiled else None)
    for value, ref in zip(actual, expected, strict=True):
        assert value.dtype == ref.dtype and value.shape == ref.shape
        torch.testing.assert_close(value, ref, rtol=0, atol=0)
    assert torch.equal(residual, residual_before)


@torch.no_grad()
def test_conv_residual_norm_keeps_blocks_apart():
    """Perturbing one block changes no other block's normalized or residual out."""
    args = _make_args(8, 2, False)
    norm_out, res_out = _run_conv(args, 8)
    middle = slice(8, 16)
    args[0][middle] = _randn(torch.Generator().manual_seed(1), 8, CHANNELS, scale=100.0)
    changed_norm, changed_res = conv_residual_norm(*args, EPS, 8, GROUP_SIZE)
    for orig, changed in ((norm_out, changed_norm), (res_out, changed_res)):
        assert not torch.equal(changed[middle], orig[middle])
        assert torch.equal(changed[:8], orig[:8])
        assert torch.equal(changed[16:], orig[16:])


@pytest.mark.tpu_test
@pytest.mark.parametrize(("block_size", "taps", "strided"), CONV_CASES)
@torch.no_grad()
def test_conv_residual_norm_on_tpu_matches_cpu(block_size, taps, strided):
    """Compiled on TPU, residual is bit-exact and norm stays within BF16 op tol."""
    args = _make_args(block_size, taps, strided)
    norm_exp, res_exp = _run_conv(args, block_size)
    norm_act, res_act = _run_conv(args, block_size, backend="tpu", device="tpu")
    assert norm_act.shape == norm_exp.shape and norm_act.dtype == norm_exp.dtype
    assert res_act.shape == res_exp.shape and res_act.dtype == res_exp.dtype
    torch.testing.assert_close(res_act, res_exp, rtol=0, atol=0)
    # beam_rms_norm's FP32 reduction order on TPU can leave a 1-ULP BF16 diff.
    error = (norm_act.float() - norm_exp.float()).norm() / norm_exp.float().norm()
    assert error.item() <= 5e-4


def _make_context_kv_args(
    monkeypatch, max_position=256, *, strided=False, in_graph=False, device="cpu"
):
    from vllm.model_executor.layers import rotary_embedding as rope_mod

    import vllm_torchtpu.layers.adapter.rotary_embedding  # noqa: F401

    gen = torch.Generator().manual_seed(0)
    tokens, layers, heads, head_dim = 9, 5, 2, 16
    if strided:
        padded = _randn(gen, tokens, layers, 2, heads, head_dim + 4)
        kv = padded[..., :head_dim]
    else:
        kv = _randn(gen, tokens, layers, 2, heads, head_dim)
    k_norm_weight = _randn(gen, layers, head_dim)
    positions = torch.randint(max_position, (tokens,), generator=gen, dtype=torch.int32)
    monkeypatch.setattr(rope_mod, "_ROPE_DICT", {})
    cfg = VllmConfig(
        device_config=DeviceConfig("cpu"),
        additional_config={rope_in_graph_flag.KEY: in_graph},
    )
    with set_current_vllm_config(cfg), torch.device(device):
        rope = rope_mod.get_rope(
            head_dim,
            max_position=max_position,
            is_neox_style=True,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            dtype=BF16,
        )
    return kv, k_norm_weight, positions, rope


def _ref_context_kv(kv, k_norm_weight, positions, rope):
    cos, sin = rope.cos_sin_cache[positions].float()[:, None].chunk(2, -1)
    k_ref = []
    for layer in range(kv.shape[1]):
        k = _ref_rms(kv[:, layer, 0], k_norm_weight[layer]).float()
        k1, k2 = k.chunk(2, -1)
        k_ref.append(torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), -1))
    return torch.stack(k_ref).to(BF16), kv[:, :, 1].transpose(0, 1)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("rope_mode", ["table", "tier1", "tier2"])
@torch.no_grad()
def test_context_kv_matches_reference(monkeypatch, compiled, rope_mode):
    """Matches _context_kv_kernel bit-exact across table, Tier-1, and Tier-2 RoPE."""
    from vllm_torchtpu import rope_in_graph

    kv, k_norm_weight, positions, ref_rope = _make_context_kv_args(
        monkeypatch, strided=True, in_graph=False
    )
    expected = _ref_context_kv(kv, k_norm_weight, positions, ref_rope)
    if rope_mode == "tier1":
        _, _, _, rope = _make_context_kv_args(monkeypatch, strided=True, in_graph=True)
        assert isinstance(rope.cos_sin_cache, rope_in_graph.InGraphCosSinCache)
    elif rope_mode == "tier2":
        rope = ref_rope
        assert (
            rope_patch.patch_in_graph_rotary_embedding(rope, allow_table_recovery=False)
            == 1
        )
        assert not hasattr(rope, "cos_sin_cache")
    else:
        rope = ref_rope

    def fn(kv_, w_, pos_):
        return ops.context_kv(kv_, w_, eps=EPS, positions=pos_, rotary_emb=rope)

    if compiled:
        torch._dynamo.reset()
        fn = torch.compile(fn, backend="eager", fullgraph=True, dynamic=False)
    actual = fn(kv, k_norm_weight, positions)
    for value, ref in zip(actual, expected, strict=True):
        assert value.shape == ref.shape and value.dtype == ref.dtype
        torch.testing.assert_close(value, ref, rtol=0, atol=0)
    if rope_mode == "table":
        assert rope.cos_sin_cache.dtype == BF16
    elif rope_mode == "tier1":
        assert isinstance(rope.cos_sin_cache, rope_in_graph.InGraphCosSinCache)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("non-neox", "NeoX"),
        ("partial-rotary", r"\(16, 8, 16\)"),
        ("kv-shape", ", 1,"),
        ("fp32-kv", "float32"),
        ("k-norm-shape", r"\[4, 16\]"),
    ],
)
def test_context_kv_rejects_invalid_inputs(monkeypatch, case, match):
    kv, k_norm_weight, positions, rope = _make_context_kv_args(monkeypatch)
    if case == "non-neox":
        monkeypatch.setattr(rope, "is_neox_style", False)
    elif case == "partial-rotary":
        monkeypatch.setattr(rope, "rotary_dim", 8)
    elif case == "fp32-kv":
        kv = kv.float()
    elif case == "k-norm-shape":
        k_norm_weight = k_norm_weight[:-1]
    else:
        kv = kv[:, :, :1]
    with pytest.raises(AssertionError, match=match):
        ops.context_kv(kv, k_norm_weight, eps=EPS, positions=positions, rotary_emb=rope)


@pytest.mark.tpu_test
@pytest.mark.parametrize("in_graph", [False, True], ids=["table", "tier1"])
@torch.no_grad()
def test_context_kv_on_tpu_matches_cpu(monkeypatch, in_graph):
    """Compiled on TPU, V is bit-exact and K stays within RoPE BF16 tolerance."""
    from vllm_torchtpu import rope_in_graph

    kv, k_norm_weight, positions, ref_rope = _make_context_kv_args(
        monkeypatch, strided=True, in_graph=False
    )
    k_exp, v_exp = _ref_context_kv(kv, k_norm_weight, positions, ref_rope)
    if in_graph:
        _, _, _, rope_tpu = _make_context_kv_args(
            monkeypatch, strided=True, in_graph=True, device="tpu"
        )
        assert isinstance(rope_tpu.cos_sin_cache, rope_in_graph.InGraphCosSinCache)
    else:
        rope_tpu = ref_rope.to("tpu")
    tpu_args = tuple(_to_device(t, "tpu") for t in (kv, k_norm_weight, positions))
    torch._dynamo.reset()
    compiled = torch.compile(
        lambda kv_, w_, pos_: ops.context_kv(
            kv_, w_, eps=EPS, positions=pos_, rotary_emb=rope_tpu
        ),
        backend="tpu",
        fullgraph=True,
        dynamic=False,
    )
    k_act, v_act = (t.cpu() for t in compiled(*tpu_args))
    assert k_act.shape == k_exp.shape and k_act.dtype == k_exp.dtype
    assert v_act.shape == v_exp.shape and v_act.dtype == v_exp.dtype
    torch.testing.assert_close(v_act, v_exp, rtol=0, atol=0)
    # TPU's RoPE can leave 1-ULP BF16 differences (~4e-6), as in test_beam.py.
    error = (k_act.float() - k_exp.float()).norm() / k_exp.float().norm()
    assert error.item() <= 5e-4
