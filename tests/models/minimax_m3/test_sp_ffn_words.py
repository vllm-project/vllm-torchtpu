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
"""TPU_MINIMAX_M3_SP_FFN_WORDS on CPU: the SP FFN input's e4m3 rows gathered as
int32 words.

- The fused norm kernel's words (interpret mode) hold exactly its e4m3 rows
  (`words_to_rows`), and its other outputs keep their bits.
- The ragged gather of words (`rows_dtype`) gives the rows of the e4m3 array.
- The words gate_up kernel (interpret mode) equals quant._e4m3_rows_matmul
  bit for bit on exact sums (sparse ternary weight); words one row off are
  caught.
- Placeholders: with the real jax_ops on meta tensors, the steps that gather
  words read the layer's inputs in the order of the steps that gather e4m3
  rows (shape_variants' bucket hand-over); a gate_up that reads its scale
  first is caught.
"""

import os
import types

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

pytest.importorskip("torch_tpu")
jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402

from tests.utils.placeholder_signature import compare, trace_placeholders  # noqa: E402
from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.distributed import pallas_all_reduce as par  # noqa: E402
from vllm_torchtpu.kernels.sparse_core import ragged_gather_v2 as rg  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import model as mm  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import moe as moe_mod  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import quant  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import (  # noqa: E402
    e4m3_words_matmul,
    sp_norm,
)

E4M3 = jnp.float8_e4m3fn


@pytest.fixture
def tpu7x(monkeypatch):
    # Mosaic tiling queries the TPU generation even in interpret mode.
    from jax._src import tpu_info

    monkeypatch.setattr(tpu_info, "get_device_kind", lambda: "TPU7x")
    monkeypatch.setattr(tpu_info, "get_num_device_cores", lambda: 1)


def _bits(a):
    return np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint8))


def test_norm_words_hold_its_rows(tpu7x):
    rng = np.random.default_rng(0)
    shard = jnp.asarray(rng.standard_normal((256, 512)) * 3, jnp.bfloat16)
    update = jnp.asarray(rng.standard_normal((256, 512)), jnp.bfloat16)
    weight = jnp.asarray(1 + 0.3 * rng.standard_normal(512), jnp.float32)
    kw = dict(eps=1e-6, interpret=True)
    res, q, scale = sp_norm.add_norm_quant(shard, update, weight, **kw)
    res_w, q_w, scale_w, words = sp_norm.add_norm_quant(
        shard, update, weight, words=True, **kw
    )
    assert words.shape == (64, 512) and words.dtype == jnp.int32
    np.testing.assert_array_equal(_bits(rg.words_to_rows(words, E4M3)), _bits(q))
    np.testing.assert_array_equal(_bits(q_w), _bits(q))
    np.testing.assert_array_equal(np.asarray(res_w), np.asarray(res))
    np.testing.assert_array_equal(np.asarray(scale_w), np.asarray(scale))


def test_words_to_rows_packing():
    """Word row i holds rows 4i..4i+3, row 4i+j in byte j."""
    rows = jnp.arange(8 * 3, dtype=jnp.uint8).reshape(8, 3)
    words = jnp.zeros((2, 3), jnp.uint32)
    for j in range(4):
        words = words | (rows[j::4].astype(jnp.uint32) << (8 * j))
    got = rg.words_to_rows(jax.lax.bitcast_convert_type(words, jnp.int32), jnp.uint8)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(rows))


def test_ragged_gather_words_cpu():
    """Off the SparseCore the words take `words_to_rows` then the take: the
    same rows as the e4m3 array's gather."""
    rng = np.random.default_rng(1)
    q = jnp.asarray(np.clip(rng.standard_normal((64, 256)) * 64, -448, 448), E4M3)
    words = jax.lax.bitcast_convert_type(
        jax.lax.bitcast_convert_type(q, jnp.uint8).reshape(16, 4, 256).swapaxes(1, 2),
        jnp.int32,
    )
    idx = jnp.asarray(rng.integers(0, 64, 96), jnp.int32)
    zero, end = jnp.array([0], jnp.int32), jnp.array([96], jnp.int32)
    want = rg.ragged_gather_v2(q, idx, zero, end)
    got = rg.ragged_gather_v2(words, idx, zero, end, rows_dtype=E4M3)
    np.testing.assert_array_equal(_bits(got), _bits(want))
    with pytest.raises(ValueError):
        rg.ragged_gather_v2(q, idx, zero, end, rows_dtype=E4M3)


@pytest.mark.parametrize(
    "rows,k,n", [(1024, 256, 768), (512, 384, 256), (64, 128, 128)]
)
def test_words_matmul_bitexact(tpu7x, rows, k, n):
    rng = np.random.default_rng(rows + k + n)
    q = jnp.asarray(np.clip(rng.standard_normal((rows, k)) * 64, -448, 448), E4M3)
    s = jnp.asarray(np.exp(rng.standard_normal((rows, 1))) / 448, jnp.float32)
    w = rng.integers(-1, 2, (k, n)) * (rng.random((k, n)) < 0.1)
    w = jnp.asarray(w, E4M3)
    ws = jnp.asarray(np.exp2(rng.integers(-12, -6, n)), jnp.bfloat16)
    words = jax.lax.bitcast_convert_type(
        jax.lax.bitcast_convert_type(q, jnp.uint8)
        .reshape(rows // 4, 4, k)
        .swapaxes(1, 2),
        jnp.int32,
    )
    want = quant._e4m3_rows_matmul(q, s, w, ws)
    f = e4m3_words_matmul.words_rows_matmul
    got = f(words, s, w, ws, interpret=True)
    np.testing.assert_array_equal(
        np.asarray(got.view(jnp.uint16)), np.asarray(want.view(jnp.uint16))
    )
    bad = f(jnp.roll(words, 1, axis=0), s, w, ws, interpret=True)
    assert not np.array_equal(np.asarray(bad), np.asarray(want))


# ---------------------------------------------------------- placeholders
TP, H, N_GU = 8, 6144, 768

_lib = torch.library.Library("sp_ffn_words_test", "DEF")
_lib.define("all_gather(Tensor x) -> Tensor")
_lib.define("route(Tensor x, Tensor logits, Tensor bias) -> Tensor")
torch.library.impl(_lib, "all_gather", "CompositeExplicitAutograd")(
    lambda x: x.repeat(TP, *([1] * (x.dim() - 1)))
)
torch.library.register_fake("sp_ffn_words_test::all_gather")(
    lambda x: x.new_empty((x.shape[0] * TP, *x.shape[1:]))
)
torch.library.impl(_lib, "route", "CompositeExplicitAutograd")(
    lambda x, logits, bias: (logits + bias).topk(2, dim=-1)[1].to(torch.int32)
)
torch.library.register_fake("sp_ffn_words_test::route")(
    lambda x, logits, bias: logits.new_empty((logits.shape[0], 2), dtype=torch.int32)
)


class _Group:
    ranks = list(range(TP))
    world_size = TP


def _p(*shape, dtype=torch.float32):
    return nn.Parameter(
        torch.empty(*shape, dtype=dtype, device="meta"), requires_grad=False
    )


class _Routed(nn.Module):
    """The routed experts' routing decision (`route_select`): reads its
    correction bias."""

    def __init__(self):
        super().__init__()
        self.bias = _p(16)
        self.quant_method = self
        self.rows_ready = True

    def route_select(self, layer, x, logits):
        return torch.ops.sp_ffn_words_test.route(x, logits, self.bias)

    def e4m3_rows_ready(self, layer, hidden_size):
        return self.rows_ready


def _meta_layer(gate_up_scale_first=False):
    """An SP MoE layer's FFN input path over meta parameters: the post-attention
    norm (fused SP norm ops), the router, and the shared expert's e4m3 gate_up
    (MXFP8 method)."""
    from vllm_torchtpu.models.minimax_m3.ops.sp_norm import get_add_norm_quant_op

    layer = object.__new__(mm.MiniMaxM3DecoderLayer)
    nn.Module.__init__(layer)
    layer.tp_size = TP
    layer.is_moe_layer = True
    layer.post_attention_layernorm = nn.Module()
    layer.post_attention_layernorm.weight = _p(H, dtype=torch.bfloat16)
    layer._add_norm_quant = get_add_norm_quant_op(1e-6)
    layer._add_norm_quant_words = get_add_norm_quant_op(1e-6, words=True)
    moe = object.__new__(moe_mod.MiniMaxM3MoE)
    nn.Module.__init__(moe)
    moe.gate = nn.Module()
    moe.gate.weight = _p(16, H)
    moe.gate.forward = lambda x: (
        torch.nn.functional.linear(x.float(), moe.gate.weight),
        None,
    )
    moe.experts = nn.Module()
    moe.experts.routed_experts = _Routed()
    moe.experts.moe_config = types.SimpleNamespace(experts_per_token=4)
    shared = object.__new__(moe_mod.MiniMaxM3MLP)
    nn.Module.__init__(shared)
    gate_up = nn.Module()
    gate_up.weight = _p(H, N_GU, dtype=torch.float8_e4m3fn)
    gate_up.weight_scale = _p(N_GU, dtype=torch.bfloat16)
    gate_up.input_size = H
    gate_up.output_size_per_partition = N_GU
    method = quant.MiniMaxM3Mxfp8LinearMethod(True)
    if gate_up_scale_first:
        real = method.apply_e4m3_words

        def scale_first(layer_, words, row_scale):
            _ = layer_.weight_scale * 1  # a read of the scale ahead of the weight
            return real(layer_, words, row_scale) + _.sum() * 0

        method.apply_e4m3_words = scale_first
    gate_up.quant_method = method
    shared.gate_up_proj = gate_up
    shared.act_fn = lambda gu: gu[:, : N_GU // 2] * gu[:, N_GU // 2 :]
    moe.shared_experts = shared
    moe.local_route_applies = lambda num_tokens: True
    layer.block_sparse_moe = moe
    return layer


def _forward(layer):
    """The SP MoE layer's reads from its FFN input to the shared activation
    and the routing decision, as `_ffn_sp` makes them."""

    def fn(x, u):
        rows = x.shape[0] // TP
        shard, upd = x[:rows], u[:rows]
        words = layer._ffn_words(shard, upd)
        shard, gathered, routing = layer._norm_gather_route(shard, upd, words)
        act = layer.block_sparse_moe.shared_experts.activation(gathered)
        return shard, act, gathered[1]

    return fn


def _args(t):
    return (
        torch.empty((t, H), dtype=torch.bfloat16, device="meta"),
        torch.empty((t, H), dtype=torch.bfloat16, device="meta"),
    )


@pytest.fixture
def armed(monkeypatch):
    if len(jax.devices()) < TP:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    mesh = Mesh(np.array(jax.devices()[:TP]), ("x",))
    monkeypatch.setattr(mm, "get_tp_group", lambda: _Group())
    monkeypatch.setattr(
        mm,
        "tensor_model_parallel_all_gather",
        lambda x, dim: torch.ops.sp_ffn_words_test.all_gather(x),
    )
    rank = torch.zeros((1, 1), dtype=torch.int32, device="meta")
    rec = par._Armed(
        ranks=tuple(range(TP)),
        op=None,
        rank=rank,
        rank_ordered=True,
        gather_op=par._make_gather_op(mesh),
        mesh=mesh,
    )
    monkeypatch.setattr(par, "_ARMED", rec)
    for key, value in dict(
        TPU_MINIMAX_M3_SP_FUSED_NORM=True,
        TPU_MINIMAX_M3_SP_E4M3_SHARED=True,
        TPU_MOE_SP_E4M3_LHS=True,
        TPU_TP_PALLAS_SMALL_ALL_GATHER=True,
        USE_MOE_SPARSE_CORE=True,
        ONEHOT_MOE_PERMUTE_THRESHOLD=2048,
    ).items():
        monkeypatch.setattr(envs, key, value, raising=False)
    return rec


def _traces(monkeypatch, layer, num_tokens=(4096, 8192)):
    traces = []
    for label, on in (("off", False), ("on", True)):
        monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_FFN_WORDS", on, raising=False)
        traces += trace_placeholders(_forward(layer), _args, num_tokens, label=label)
    return traces


def test_words_keep_placeholders(monkeypatch, armed):
    layer = _meta_layer()
    traces = _traces(monkeypatch, layer)
    problems = [p for p in (compare(traces[0], t) for t in traces[1:]) if p]
    assert not problems, "placeholder lists differ:\n" + "\n".join(problems)
    shard = torch.empty((1024, H), dtype=torch.bfloat16, device="meta")
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_FFN_WORDS", True, raising=False)
    assert layer._ffn_words(shard, shard)
    assert not layer._ffn_words(shard, None)  # no update pending: no fused norm
    monkeypatch.setattr(envs, "USE_MOE_SPARSE_CORE", False, raising=False)
    assert not layer._ffn_words(shard, shard)  # the routed experts' permute
    monkeypatch.setattr(envs, "USE_MOE_SPARSE_CORE", True, raising=False)
    monkeypatch.setattr(envs, "ONEHOT_MOE_PERMUTE_THRESHOLD", 4 * 8192, raising=False)
    assert not layer._ffn_words(shard, shard)  # a one-hot permute step
    monkeypatch.setattr(envs, "ONEHOT_MOE_PERMUTE_THRESHOLD", 2048, raising=False)
    routed = layer.block_sparse_moe.experts.routed_experts
    routed.rows_ready = False
    assert not layer._ffn_words(shard, shard)  # the routed layer takes bf16 rows
    routed.rows_ready = True
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_FFN_WORDS", False, raising=False)
    assert not layer._ffn_words(shard, shard)


def test_reordered_read_is_caught(monkeypatch, armed):
    traces = _traces(monkeypatch, _meta_layer(gate_up_scale_first=True), (4096,))
    assert compare(traces[0], traces[1]) is not None


def test_nvfp4_e4m3_rows_ready(monkeypatch):
    """The routed method's layer conditions for e4m3 rows: EP, the e4m3-rows
    op prebuilt, native fp4 weights over unpadded hidden rows."""
    from vllm_torchtpu.layers.adapter.quantization import nvfp4

    method = object.__new__(nvfp4.VllmNvfp4MoEMethod)
    method._tpu_activation_str = "swigluoai"
    prebuilt = {"ready": True}
    monkeypatch.setattr(
        nvfp4, "fused_moe_shared_e4m3_ready", lambda **kw: prebuilt["ready"]
    )
    fp4 = torch.float4_e2m1fn_x2

    def layer(**kw):
        attrs = dict(
            _experts_start=torch.zeros((), dtype=torch.int32),
            moe_config=types.SimpleNamespace(experts_per_token=4),
            w13_weight=torch.empty((2, 256, 64), dtype=fp4),
            w2_weight=torch.empty((2, 32, 128), dtype=fp4),
            w13_weight_scale=None,
            w2_weight_scale=None,
        )
        attrs.update(kw)
        return types.SimpleNamespace(**attrs)

    assert method.e4m3_rows_ready(layer(), 256)
    assert not method.e4m3_rows_ready(layer(), 512)  # padded hidden rows
    assert not method.e4m3_rows_ready(layer(_experts_start=None), 256)  # no EP
    bad = torch.empty((2, 256, 64), dtype=torch.uint8)
    assert not method.e4m3_rows_ready(layer(w13_weight=bad), 256)  # packed carrier
    prebuilt["ready"] = False
    assert not method.e4m3_rows_ready(layer(), 256)
