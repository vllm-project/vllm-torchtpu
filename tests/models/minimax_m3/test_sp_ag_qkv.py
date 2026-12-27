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
"""TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS (models/minimax_m3/sp_ag_qkv.py), on CPU.

- Same bits: 8 TP ranks as threads (test_sp_mode's harness) run the real
  attention-input path of an SP layer (`_attn_norm_gather`, the fused SP
  norm in interpret mode, the small scale all-gather, attention `_qkv`)
  with and without the flag; the fused op is the real ag_matmul_e4m3
  kernel (interpret mode, one shard_map over 8 CPU devices). The qkv
  weight is sparse ternary, so every f32 partial sum is exact and the two
  dots must agree bit for bit whatever their summation order; a misplaced
  row block or scale does not.
- Placeholders: with the real jax_ops on meta tensors, the fused buckets
  give the compiled region the inputs of the base buckets in the same order
  (shape_variants' bucket hand-over), and a reordered read is caught.
"""

import dataclasses
import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

pytest.importorskip("torch_tpu")
jax = pytest.importorskip("jax")

from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from tests.models.minimax_m3 import test_sp_mode as base  # noqa: E402
from tests.utils.placeholder_signature import compare, trace_placeholders  # noqa: E402
from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.distributed import pallas_all_reduce as par  # noqa: E402
from vllm_torchtpu.kernels.collectives import ag_matmul_e4m3 as agm  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import attention as attn_mod  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import local_index_q, quant, sp_ag_qkv  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import model as mm  # noqa: E402

TP = 8
E4M3 = torch.float8_e4m3fn


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


def _devices(order=tuple(range(TP))):
    """tpu7x id layout (id = 2 * chip + core, chips x-major), in mesh order."""
    return [_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in order]


def _mesh():
    if len(jax.devices()) < TP:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    return Mesh(np.array(jax.devices()[:TP]), ("x",))


@pytest.fixture
def tpu7x(monkeypatch):
    # Mosaic tiling queries the TPU generation even in interpret mode.
    from jax._src import tpu_info

    monkeypatch.setattr(tpu_info, "get_device_kind", lambda: "TPU7x")
    monkeypatch.setattr(tpu_info, "get_num_device_cores", lambda: 1)


def _set_flags(monkeypatch, min_tokens, fused_norm=True):
    flags = dict(
        TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS=min_tokens,
        TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER=True,
        TPU_MINIMAX_M3_SP_E4M3_QKV=True,
        TPU_MINIMAX_M3_SP_FUSED_NORM=fused_norm,
        TPU_TP_PALLAS_SMALL_ALL_GATHER=True,
    )
    for key, value in flags.items():
        monkeypatch.setattr(envs, key, value, raising=False)


# ------------------------------------------------------------- same bits
T, H, N = 2048, base.H, 384  # 256 rows per rank: two row chunks per half shard


class _KernelOp:
    """The fused op over the harness's thread ranks: every rank's operands
    go to one shard_map of the real kernel (interpret mode) over 8 CPU
    devices; each rank gets its block of the output."""

    def __init__(self, tp, tab):
        self.tp, self.tab, self.calls, self.out = tp, tab, 0, None

    def __call__(self, q, scales, w, w_scale, rank):
        tp = self.tp
        seen = tp._exchange((q, scales, w, w_scale, rank))
        if tp.rank == 0:
            self.calls += 1
            self.out = self._run(seen)
        tp.barrier.wait()
        return self.out[tp.rank]

    def _run(self, seen):
        tab = self.tab

        def body(q, s, w, ws, rk):
            return agm.ag_matmul(
                q, s, w, ws, rk.reshape(-1)[0], tab, interpret=pltpu.InterpretParams()
            )

        f = jax.jit(
            jax.shard_map(
                body,
                mesh=_mesh(),
                in_specs=(P("x"),) * 5,
                out_specs=P("x"),
                check_vma=False,
            )
        )
        args = [torch.cat([s[i] for s in seen]) for i in range(5)]
        rank = jax.numpy.asarray(args.pop().numpy())
        out = f(*[base._jnp(a) for a in args], rank)
        return base._torch(out).chunk(TP)


def _layer(rank):
    """An SP decoder layer's attention input path: the input norm and an
    attention whose qkv_proj is a sparse ternary e4m3 linear."""
    layer = object.__new__(mm.MiniMaxM3DecoderLayer)
    nn.Module.__init__(layer)
    layer.tp_size = TP
    layer.input_layernorm = base._Norm(("in",))
    layer._add_norm_quant = base._fused_norm_op
    attn = object.__new__(attn_mod.MiniMaxM3SparseAttention)
    nn.Module.__init__(attn)
    qkv = base._Linear(H, N, ("qkv", rank))
    g = base._gen("qkv", rank)
    ternary = torch.randint(-1, 2, (H, N), generator=g)
    keep = torch.rand((H, N), generator=g) < 0.1
    qkv.weight = (ternary * keep).float().to(E4M3)
    attn.qkv_proj = qkv
    layer.self_attn = attn
    return layer


@pytest.fixture(name="tp")
def tp_fixture(monkeypatch, tpu7x):
    monkeypatch.setattr(base, "TP", TP)
    tp = base._install_tp(monkeypatch)
    monkeypatch.setattr(mm, "get_tp_group", tp.group)
    monkeypatch.setattr(sp_ag_qkv, "get_tp_group", tp.group)
    monkeypatch.setattr(
        par, "all_gather_small", lambda ranks, x: torch.cat(tp._exchange(x), 0)
    )
    monkeypatch.setattr(sp_ag_qkv, "_OPS", {})
    return tp


def _qkv_outputs(tp, monkeypatch, min_tokens, num_tokens=T, scales_fault=False):
    _set_flags(monkeypatch, min_tokens)
    shard = base._randn((num_tokens, H), ("shard",), 1.0).to(torch.bfloat16)
    update = base._randn((num_tokens, H), ("update",), 0.5).to(torch.bfloat16)

    def run(r):
        layer = _layer(r)
        rows = slice(r * num_tokens // TP, (r + 1) * num_tokens // TP)
        _, normed = layer._attn_norm_gather(shard[rows], update[rows])
        if scales_fault and isinstance(normed, sp_ag_qkv.ShardRows):
            normed = normed._replace(scales=normed.scales.roll(1, 0))
        return type(normed).__name__, layer.self_attn._qkv(normed)

    return tp.run(run)


def test_fused_qkv_same_bits(tp, monkeypatch):
    want = _qkv_outputs(tp, monkeypatch, 0)
    op = _KernelOp(tp, agm.layout_table(_devices()))
    sp_ag_qkv._OPS[N] = op
    got = _qkv_outputs(tp, monkeypatch, T)
    assert op.calls == 1
    assert {name for name, _ in want} == {"tuple"}
    assert {name for name, _ in got} == {"ShardRows"}
    for (_, g), (_, w) in zip(got, want):
        assert g.shape == (T, N) and g.dtype == torch.bfloat16
        assert torch.equal(g.view(torch.int16), w.view(torch.int16))


def test_fused_qkv_faults_are_caught(tp, monkeypatch):
    want = _qkv_outputs(tp, monkeypatch, 0)
    # Two ring positions' owners swapped: their row blocks land in each
    # other's place.
    tab = agm.layout_table(_devices())
    tab[agm.OWNER, [0, 2]] = tab[agm.OWNER, [2, 0]]
    sp_ag_qkv._OPS[N] = _KernelOp(tp, tab)
    got = _qkv_outputs(tp, monkeypatch, T)
    assert not all(torch.equal(g, w) for (_, g), (_, w) in zip(got, want))
    # Row scales one row off.
    sp_ag_qkv._OPS[N] = _KernelOp(tp, agm.layout_table(_devices()))
    got = _qkv_outputs(tp, monkeypatch, T, scales_fault=True)
    assert not any(torch.equal(g, w) for (_, g), (_, w) in zip(got, want))


def test_below_min_tokens_keeps_the_gather(tp, monkeypatch):
    op = _KernelOp(tp, agm.layout_table(_devices()))
    sp_ag_qkv._OPS[N] = op
    got = _qkv_outputs(tp, monkeypatch, 2 * T)
    assert op.calls == 0 and {name for name, _ in got} == {"tuple"}


def test_startup_selftest_is_bitexact(tp):
    """`arm`'s self-test passes the kernel on every rank and fails a table
    with two ring positions' owners swapped."""
    tab = agm.layout_table(_devices())
    bad = tab.copy()
    bad[agm.OWNER, [0, 2]] = bad[agm.OWNER, [2, 0]]
    for table, want in ((tab, [True] * TP), (bad, None)):
        op = _KernelOp(tp, table)
        seen = tp.run(
            lambda r, op=op: sp_ag_qkv._selftest(
                op, torch.tensor([[r]], dtype=torch.int32), TP, H, N
            )
        )
        assert seen == want if want else not all(seen)


def test_applies_gates(monkeypatch):
    tp = base._TP(TP)
    tp.local.rank = 0
    monkeypatch.setattr(sp_ag_qkv, "get_tp_group", tp.group)
    attn = _layer(0).self_attn
    monkeypatch.setattr(sp_ag_qkv, "_OPS", {})
    _set_flags(monkeypatch, 1024)
    assert not sp_ag_qkv.applies(attn, 8192)  # not armed
    sp_ag_qkv._OPS[N] = object()
    assert sp_ag_qkv.applies(attn, 8192) and sp_ag_qkv.applies(attn, 1024)
    assert not sp_ag_qkv.applies(attn, 512)  # below the minimum
    assert not sp_ag_qkv.applies(attn, 1032)  # 129 rows per rank: not tiled
    _set_flags(monkeypatch, 0)
    assert not sp_ag_qkv.applies(attn, 8192)  # off
    _set_flags(monkeypatch, 1024)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_E4M3_QKV", False)
    assert not sp_ag_qkv.applies(attn, 8192)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_E4M3_QKV", True)
    monkeypatch.setattr(sp_ag_qkv, "_OPS", {N + 128: object()})
    assert not sp_ag_qkv.applies(attn, 8192)  # no op of this width


# ---------------------------------------------------------- placeholders
K_SERVED, N_SERVED = 6144, 1536  # MiniMax-M3.1-Flash qkv_proj per TP8 rank

_lib = torch.library.Library("sp_ag_qkv_test", "DEF")
_lib.define("all_gather(Tensor x) -> Tensor")
torch.library.impl(_lib, "all_gather", "CompositeExplicitAutograd")(
    lambda x: x.repeat(TP, *([1] * (x.dim() - 1)))
)
torch.library.register_fake("sp_ag_qkv_test::all_gather")(
    lambda x: x.new_empty((x.shape[0] * TP, *x.shape[1:]))
)


class _Group:
    ranks = list(range(TP))
    world_size = TP


def _p(*shape, dtype=torch.float32):
    return nn.Parameter(
        torch.empty(*shape, dtype=dtype, device="meta"), requires_grad=False
    )


def _meta_layer():
    """An SP layer's attention input path over meta parameters: the input
    norm (fused SP norm op), qkv_proj (e4m3, MXFP8 method) and its
    index_q companion (TPU_MINIMAX_M3_MSA_INDEX_SPLIT_LOCAL_Q)."""
    from vllm_torchtpu.models.minimax_m3.ops.sp_norm import get_add_norm_quant_op

    layer = object.__new__(mm.MiniMaxM3DecoderLayer)
    nn.Module.__init__(layer)
    layer.tp_size = TP
    layer.input_layernorm = nn.Module()
    layer.input_layernorm.weight = _p(K_SERVED, dtype=torch.bfloat16)
    layer._add_norm_quant = get_add_norm_quant_op(1e-6)
    attn = object.__new__(attn_mod.MiniMaxM3SparseAttention)
    nn.Module.__init__(attn)
    qkv = nn.Module()
    qkv.weight = _p(K_SERVED, N_SERVED, dtype=E4M3)
    qkv.weight_scale = _p(N_SERVED, dtype=torch.bfloat16)
    qkv.quant_method = quant.MiniMaxM3Mxfp8LinearMethod(True)
    ext = nn.Module()
    ext.weight = _p(K_SERVED, 512, dtype=E4M3)
    ext.weight_scale = _p(512, dtype=torch.bfloat16)
    qkv.add_module(local_index_q.EXT, ext)
    attn.qkv_proj = qkv
    layer.self_attn = attn
    return layer


def _forward(layer):
    """The SP layer's reads from the attention input to qkv_proj's output, as
    `_forward_sp` and attention `forward` make them on an SP step (whose
    rows never take the index_q companion: `local_index_q.touch`)."""

    def fn(x, u):
        # The shard's row count is the step's token count / TP, as in the model.
        rows = x.shape[0] // TP
        shard, normed = layer._attn_norm_gather(x[:rows], u[:rows])
        qkv = layer.self_attn._qkv(normed)
        lane = local_index_q.touch(local_index_q.ext_linear(layer.self_attn.qkv_proj))
        return shard, qkv, lane

    return fn


def _args(t):
    return (
        torch.empty((t, K_SERVED), dtype=torch.bfloat16, device="meta"),
        torch.empty((t, K_SERVED), dtype=torch.bfloat16, device="meta"),
    )


@pytest.fixture
def armed(monkeypatch):
    mesh = _mesh()
    monkeypatch.setattr(mm, "get_tp_group", lambda: _Group())
    monkeypatch.setattr(sp_ag_qkv, "get_tp_group", lambda: _Group())
    monkeypatch.setattr(
        mm,
        "tensor_model_parallel_all_gather",
        lambda x, dim: torch.ops.sp_ag_qkv_test.all_gather(x),
    )
    rank = torch.zeros((1, 1), dtype=torch.int32, device="meta")
    rec = par._Armed(
        ranks=tuple(range(TP)),
        op=None,
        rank=rank,
        rank_ordered=True,
        gather_op=par._make_gather_op(mesh),
        mesh=mesh,
        qrs_tab=agm.layout_table(_devices()),
    )
    monkeypatch.setattr(par, "_ARMED", rec)
    monkeypatch.setattr(
        sp_ag_qkv, "_OPS", {N_SERVED: sp_ag_qkv._make_op(mesh, N_SERVED, rec.qrs_tab)}
    )
    return rec


def _traces(monkeypatch, layer, variants, num_tokens):
    traces = []
    for label, min_tokens in variants.items():
        _set_flags(monkeypatch, min_tokens)
        traces += trace_placeholders(_forward(layer), _args, num_tokens, label=label)
    return traces


def test_fused_path_keeps_placeholders(monkeypatch, armed):
    layer = _meta_layer()
    # "on": 2048 tokens keep the gather, 4096 and 8192 take the fused op.
    traces = _traces(monkeypatch, layer, {"off": 0, "on": 4096}, (2048, 4096, 8192))
    problems = [p for p in (compare(traces[0], t) for t in traces[1:]) if p]
    assert not problems, "placeholder lists differ:\n" + "\n".join(problems)
    attn = layer.self_attn
    assert [sp_ag_qkv.applies(attn, t) for t in (2048, 4096, 8192)] == [
        False,
        True,
        True,
    ]


def test_reordered_read_is_caught(monkeypatch, armed):
    """Negative control: the row scales gathered inside the fused op (its rank
    operand then first read after qkv_proj's weight) change the input order,
    and the check sees it."""
    layer = _meta_layer()
    gather = mm._gather_row_scales

    def local_scales(scale):
        # Only the fused buckets' scales stay local (gathered in the op).
        if envs.TPU_MINIMAX_M3_SP_AG_QKV_MIN_TOKENS and scale.shape[0] * TP >= 4096:
            return scale
        return gather(scale)

    monkeypatch.setattr(mm, "_gather_row_scales", local_scales)
    traces = _traces(monkeypatch, layer, {"off": 0, "on": 4096}, (2048, 4096))
    assert compare(traces[0], traces[2]) is None  # "on", 2048: the gather
    assert compare(traces[0], traces[3]) is not None
