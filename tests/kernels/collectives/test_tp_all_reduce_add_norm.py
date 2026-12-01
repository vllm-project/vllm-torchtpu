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
"""TPU_TP_AR_NORM_FUSED_MAX_ROWS: the fused TP all-reduce + residual add +
Gemma RMSNorm kernel (interpret mode over 8 CPU devices), its dispatch inside
the all-reduce op, and the MiniMax M3 layer loop that defers each all-reduce
into the next norm."""

import functools
import types

import numpy as np
import pytest

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat  # noqa: E402

N = 8
EPS = 1e-6


@pytest.fixture
def interpret(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setattr(
        flat.pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    flat._call.cache_clear()
    flat._norm_call.cache_clear()
    yield
    flat._call.cache_clear()
    flat._norm_call.cache_clear()


def _bf16(a):
    return np.array(jnp.asarray(a, jnp.bfloat16).astype(jnp.float32))


def _inputs(rows, hidden, seed):
    rng = np.random.default_rng(seed)
    parts = _bf16(rng.standard_normal((N, rows, hidden)))
    res = _bf16(4 * rng.standard_normal((N, rows, hidden)))
    # Every rank holds the same residual, as in the model.
    res[:] = res[0]
    w = (1 + 0.1 * rng.standard_normal(hidden)).astype(np.float32)
    return parts, res, w


def _shard(fn, n_in, n_out):
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    out_specs = P("x") if n_out == 1 else (P("x"),) * n_out
    return jax.jit(
        jax.shard_map(fn, mesh=mesh, in_specs=(P("x"),) * n_in, out_specs=out_specs,
                      check_vma=False)
    )


def _fused(parts, res, w, direct_rows=0, owner_add=True):
    rows, hidden = parts.shape[1:]
    x = jnp.asarray(parts.reshape(N * rows, hidden), jnp.bfloat16)
    r = jnp.asarray(res.reshape(N * rows, hidden), jnp.bfloat16)
    wt = jnp.asarray(np.tile(w[None], (N, 1)), jnp.float32)
    ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)
    f = _shard(lambda x, r, w, k: flat.all_reduce_add_norm(x, r, w, k, N, EPS, owner_add), 4, 2)
    normed, rnew = f(x, r, wt, ranks)
    return (np.asarray(normed.astype(jnp.float32)).reshape(N, rows, hidden),
            np.asarray(rnew.astype(jnp.float32)).reshape(N, rows, hidden))


def _unfused(parts, res, w, direct_rows=0):
    """The plain kernel, then the XLA add + norm (what the model runs today)."""
    rows, hidden = parts.shape[1:]
    x = jnp.asarray(parts.reshape(N * rows, hidden), jnp.bfloat16)
    r = jnp.asarray(res.reshape(N * rows, hidden), jnp.bfloat16)
    wt = jnp.asarray(np.tile(w[None], (N, 1)), jnp.float32)
    ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)

    def fn(x, r, w, k):
        return flat.add_rms_norm_ref(flat.all_reduce(x, k, N, direct_rows), r, w, EPS)

    normed, rnew = _shard(fn, 4, 2)(x, r, wt, ranks)
    return (np.asarray(normed.astype(jnp.float32)).reshape(N, rows, hidden),
            np.asarray(rnew.astype(jnp.float32)).reshape(N, rows, hidden))


def _torch_ref(total, res, w):
    """vLLM's `tpu` IR provider fused_add_rms_norm (ir_ops.py), in torch."""
    x = torch.from_numpy(total).to(torch.bfloat16)
    rr = torch.from_numpy(res).to(torch.bfloat16)
    r = (x.float() + rr.float()).to(torch.bfloat16)
    rf = r.float()
    out = rf * torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + EPS)
    out = out * torch.from_numpy(w)
    return out.to(torch.bfloat16).float().numpy(), r.float().numpy()


@pytest.mark.parametrize("owner_add", [True, False])
@pytest.mark.parametrize("rows", [8, 16, 24, 32, 48])
def test_fused_matches_unfused(interpret, rows, owner_add):
    """New residual bit for bit; normed rows bit for bit on CPU (the in-kernel
    mean is jnp.mean, as in the XLA reference); every rank agrees."""
    hidden = 2048
    parts, res, w = _inputs(rows, hidden, seed=rows)
    n_f, r_f = _fused(parts, res, w, owner_add=owner_add)
    n_u, r_u = _unfused(parts, res, w)
    for i in range(N):
        np.testing.assert_array_equal(r_f[i], r_f[0])
        np.testing.assert_array_equal(n_f[i], n_f[0])
    np.testing.assert_array_equal(r_f[0], r_u[0])
    np.testing.assert_array_equal(n_f[0], n_u[0])


def test_unfused_view_layout_same_bits(interpret):
    """The fused kernel always runs on x's own layout; the plain op's [16, w]
    view (DIRECT_ROWS=0, the served setting) sums every element in the same
    order, so the bits match it too."""
    parts, res, w = _inputs(32, 6144, seed=3)
    n_f, r_f = _fused(parts, res, w)
    n_u, r_u = _unfused(parts, res, w, direct_rows=0)
    n_d, r_d = _unfused(parts, res, w, direct_rows=8)
    np.testing.assert_array_equal(r_f[0], r_u[0])
    np.testing.assert_array_equal(r_f[0], r_d[0])
    np.testing.assert_array_equal(n_f[0], n_u[0])


@pytest.mark.parametrize("rows", [8, 16, 24, 32])
def test_served_c4_geometry_same_bits(interpret, rows):
    """Served c4 env (DIRECT_ROWS=16): T8/T24 take the [16, w] view, T16/T32
    the direct layout. The fused kernel's sum (and so the new residual) is
    bitwise both ways, at the real hidden size."""
    parts, res, w = _inputs(rows, 6144, seed=100 + rows)
    n_f, r_f = _fused(parts, res, w)
    n_u, r_u = _unfused(parts, res, w, direct_rows=16)
    for i in range(N):
        np.testing.assert_array_equal(r_f[i], r_u[0])
    np.testing.assert_array_equal(n_f[0], n_u[0])


def test_matches_torch_ir_provider(interpret):
    """Rounding points of the `tpu` IR provider: the residual exactly, the
    normed rows within one bf16 step (torch CPU reduces in another order)."""
    rows, hidden = 16, 2048
    parts, res, w = _inputs(rows, hidden, seed=11)
    n_f, r_f = _fused(parts, res, w)
    # The kernel sums in f32 in rank order and rounds once.
    acc = parts[0].astype(np.float32)
    for s in range(1, N):
        acc = acc + parts[s].astype(np.float32)
    total = _bf16(acc)
    n_t, r_t = _torch_ref(total, res[0], w)
    np.testing.assert_array_equal(r_f[0], r_t)
    ulp = np.abs(n_t) * 2.0**-7
    assert np.all(np.abs(n_f[0] - n_t) <= ulp + 1e-30)
    assert np.mean(n_f[0] != n_t) < 0.01


def test_integer_partials(interpret):
    """Integer partials: every chunk lands in its place (r = exact sum + res)."""
    rows, hidden = 24, 2048
    d = np.arange(N)[:, None, None]
    r = np.arange(rows)[None, :, None]
    c = np.arange(hidden)[None, None, :] // 128
    parts = (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(np.float32)
    res = np.broadcast_to((r * 2 - c) % 5, (N, rows, hidden)).astype(np.float32)
    w = np.ones(hidden, np.float32)
    _, r_f = _fused(parts, res, w)
    for i in range(N):
        np.testing.assert_array_equal(r_f[i], parts.sum(0) + res[0])


def test_add_norm_ok():
    assert flat.add_norm_ok(32, 6144, N)
    assert flat.add_norm_ok(160, 6144, N)
    assert not flat.add_norm_ok(176, 6144, N)  # over NORM_MAX_BYTES
    assert not flat.add_norm_ok(12, 6144, N)
    assert not flat.add_norm_ok(32, 6144 + 128, N)


@pytest.mark.parametrize(
    "rows,max_rows,hier_mode,want",
    [
        (8, 32, "ag", "fused"),
        (24, 32, "ag", "fused"),
        (32, 32, "ag", "fused"),
        (40, 32, "ag", "hier+ref"),  # above TPU_TP_AR_NORM_FUSED_MAX_ROWS
        (8, 0, "ag", "pallas+ref"),  # off
        (64, 64, "ag", "psum+ref"),  # above the 589824 B cap: the op's psum
        (12, 32, "ag", "pallas+ref"),  # not 8-row blocks
        (384, 512, "ag", "qar+ref"),  # qar first
        (24, 32, "full", "fused"),  # below HIER_MIN_ROWS: the flat sum
        (32, 32, "full", "hier+ref"),  # two-level full rounds: not fused
    ],
)
def test_norm_routing(monkeypatch, rows, max_rows, hier_mode, want):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier

    calls = []
    monkeypatch.setattr(par.kernel, "all_reduce", lambda x, r, n, d=0: calls.append("pallas") or x)
    monkeypatch.setattr(par.kernel, "all_reduce_add_norm",
                        lambda x, res, w, r, n, e: calls.append("fused") or (x, x))
    monkeypatch.setattr(par.kernel, "add_rms_norm_ref",
                        lambda x, res, w, e: calls.append("ref") or (x, x))
    monkeypatch.setattr(par.hier_ar, "all_reduce",
                        lambda x, r, t, d=0, m="ag": calls.append("hier") or x)
    monkeypatch.setattr(par.qar, "all_reduce_v2", lambda x, r, t: calls.append("qar") or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: calls.append("psum") or x)
    devs = [types.SimpleNamespace(id=i, coords=((i // 2) % 2, i // 4, 0), core_on_chip=i % 2)
            for i in range(N)]
    tab = hier.layout_table(devs)
    # Served c4: DIRECT_ROWS=16, HIER_ROWS=64, HIER_MIN_ROWS=32.
    body = par._body(N, 589824, "x", direct_rows=16, qar_min_rows=320, qar_tab=object(),
                     hier_rows=64, hier_tab=tab, hier_mode=hier_mode, hier_min_rows=32,
                     norm_eps=EPS, norm_max_rows=max_rows)
    x = np.zeros((rows, 6144), np.float32)
    body(x, x, np.ones((1, 6144), np.float32), None)
    assert "+".join(calls) == want
    assert body.applies(rows, 6144) == (want == "fused")


def test_flag_default_off(monkeypatch):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.delenv("TPU_TP_AR_NORM_FUSED_MAX_ROWS", raising=False)
    assert par.envs.TPU_TP_AR_NORM_FUSED_MAX_ROWS == 0
    monkeypatch.setattr(par, "_ARMED", None)
    x = torch.zeros(8, 256, dtype=torch.bfloat16)
    assert par.all_reduce_add_norm((0, 1), x, x, torch.ones(256), EPS) is None
    assert not par.norm_fusion_armed((0, 1))
    assert not par.norm_fusion_applies((0, 1), 8, 256)


@pytest.mark.parametrize(
    "flag,rows,applies,want",
    [
        ("0", 8, True, False),  # off: the plain loop even if armed
        ("32", 8, True, True),
        ("32", 32, True, True),
        ("32", 40, True, False),  # above the cap
        ("32", 16, False, False),  # the op would not fuse this bucket
    ],
)
def test_model_fusion_gate(monkeypatch, flag, rows, applies, want):
    from vllm_torchtpu.models.minimax_m3 import model as mm

    monkeypatch.setenv("TPU_TP_AR_NORM_FUSED_MAX_ROWS", flag)
    monkeypatch.setattr(mm, "get_tp_group", lambda: types.SimpleNamespace(ranks=tuple(range(N))))
    seen = []
    monkeypatch.setattr(mm.pallas_all_reduce, "norm_fusion_applies",
                        lambda ranks, r, h: seen.append((r, h)) or applies)
    assert mm._ar_norm_fusion(N, rows, 6144) is want
    assert mm._ar_norm_fusion(1, rows, 6144) is False


# ---- MiniMax M3 layer loop: deferred all-reduces give the same bits --------


class _Norm:
    """GemmaRMSNorm with the `tpu` IR provider's rounding points."""

    def __init__(self, hidden, seed):
        g = torch.Generator().manual_seed(seed)
        self.weight = 0.1 * torch.randn(hidden, generator=g)
        self.variance_epsilon = EPS

    def __call__(self, x, residual=None):
        w = self.weight.float() + 1.0
        if residual is not None:
            residual = (x.float() + residual.float()).to(x.dtype)
            x = residual
        xf = x.float()
        out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w).to(x.dtype)
        return out if residual is None else (out, residual)


def _fake_ar(x):
    # Stands in for the TP sum: a missing or doubled reduction changes bits.
    return (x.float() * 3.0).to(x.dtype)


class _Linear:
    def __init__(self, hidden, seed):
        g = torch.Generator().manual_seed(seed)
        self.w = (torch.randn(hidden, hidden, generator=g) / hidden**0.5).to(torch.bfloat16)
        self.reduce_results = True

    def __call__(self, x):
        out = x @ self.w
        return _fake_ar(out) if self.reduce_results else out


def _stub_layer(hidden, seed):
    from vllm_torchtpu.models.minimax_m3 import model as mm

    layer = types.SimpleNamespace()
    o_proj = _Linear(hidden, seed)
    down = _Linear(hidden, seed + 1)

    class _Attn:
        def __init__(self):
            self.o_proj = o_proj

        def __call__(self, positions, h, index_reuse=None):
            return self.o_proj(torch.tanh(h.float()).to(h.dtype))

    class _MLP:
        def __init__(self):
            self.down_proj = down

        def __call__(self, h):
            return self.down_proj(torch.sigmoid(h.float()).to(h.dtype))

    layer.self_attn = _Attn()
    layer.mlp = _MLP()
    layer.is_moe_layer = False
    layer.input_layernorm = _Norm(hidden, seed + 2)
    layer.post_attention_layernorm = _Norm(hidden, seed + 3)
    cls = mm.MiniMaxM3DecoderLayer
    for name in ("forward", "forward_ar_norm", "_forward_reduced_input",
                 "_attn_ffn_partial", "_layer_owned_reductions"):
        setattr(layer, name, types.MethodType(getattr(cls, name), layer))
    return layer


@pytest.mark.parametrize("aux", [(), (2,), (1, 3)])
def test_layer_loop_same_bits(monkeypatch, aux):
    from vllm_torchtpu.models.minimax_m3 import model as mm

    monkeypatch.setattr(mm, "tensor_model_parallel_all_reduce", _fake_ar)
    # Not armed: ar_add_norm takes the all-reduce + norm fallback.
    monkeypatch.setattr(mm, "get_tp_group", lambda: types.SimpleNamespace(ranks=(0, 1)))
    hidden, rows, n_layers = 256, 8, 4
    layers = [_stub_layer(hidden, 10 * i) for i in range(n_layers)]
    model = types.SimpleNamespace(layers=layers, aux_hidden_state_layers=aux,
                                  norm=_Norm(hidden, 99))
    g = torch.Generator().manual_seed(0)
    x = torch.randn(rows, hidden, generator=g).to(torch.bfloat16)

    # Base loop (MiniMaxM3Model.forward, non-SP branch).
    h, res, aux_base = x, None, []
    for idx, layer in enumerate(layers):
        h, res = layer.forward(None, h, res)
        if idx + 1 in aux:
            aux_base.append(h + res)
    want, _ = model.norm(h, res)

    aux_fused = []
    got = mm.MiniMaxM3Model._forward_ar_norm(model, None, x, aux_fused)
    assert torch.equal(got, want)
    assert len(aux_fused) == len(aux_base)
    for a, b in zip(aux_fused, aux_base):
        assert torch.equal(a, b)
    # The reductions owned by the layer are restored after each call.
    assert all(lay.self_attn.o_proj.reduce_results for lay in layers)
    assert all(lay.mlp.down_proj.reduce_results for lay in layers)
