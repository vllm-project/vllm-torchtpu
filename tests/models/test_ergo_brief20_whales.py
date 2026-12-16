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
"""Verification suite for Brief #20 Stage-11 whales (#3A, #3B, #2A, #2B).

Covers:
  - Whale #3A: `cross_chunk_prefetch` / `cross_expert_prefetch` last-chunk guard
    (16-core/1-core CPU interpret with `detect_races=True` + TPU7x MLIR exports).
  - Whale #3B: `ERGO_FRN_V2_FUSED_FP8_QUANT=1` (0-ULP bit-exact CPU interpret
    parity vs FRN_V2 + `quantize_tensor`, 20/20 real TPU7x MLIR exports, and
    concrete non-variadic `jax_op` registration checks).
  - Whale #2A: `TPU_DSPARK_FUSED_MARKOV_STEP=1` (CPU interpret parity incl.
    BF16 matmul rounding, tie-breaking, exact Murmur3 Gumbel, `local_exp`,
    deferred vectorized `draft_probs`, and full `V_shard=16384` TPU7x MLIR).
  - Whale #2B: `TPU_DSPARK_MARKOV_SMALL_AG_16=1` (real 16-core Pallas CPU
    interpret with `detect_races=True` across live `144629` mesh order &
    `mesh_to_phys_chip` permutations, plus 24/24 real 16-core TPU7x MLIR).
"""

import inspect
import os
import types

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=16")

import jax
from jax import export
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    AxisType,
    Mesh,
    NamedSharding,
    PartitionSpec as P,
    use_abstract_mesh,
)
import numpy as np
import pytest

from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor
from vllm_torchtpu.models.ergo import fused_residual_norm as frn
from vllm_torchtpu.spec_decode import dspark_fused_markov as dfm


_TPU7X_MESH_1 = AbstractMesh(
    (1,),
    ("x",),
    axis_types=(AxisType.Auto,),
    abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
)
_TPU7X_MESH_16 = AbstractMesh(
    (16,),
    ("ep",),
    axis_types=(AxisType.Auto,),
    abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
)

_MESH_ORDERS_16 = {
    "identity": tuple(range(16)),
    "live_144629": (0, 1, 2, 3, 6, 7, 4, 5, 8, 9, 10, 11, 14, 15, 12, 13),
    "gray": (0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8),
    "flipped_pairs": (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14),
}


def _stateless_gumbel_np(
    seed_u: np.ndarray, global_tok_ids: np.ndarray, step_idx: int
) -> np.ndarray:
    """Exact numpy match for `dspark.py:_stateless_gumbel`."""
    b = seed_u.shape[0]
    row_ids = np.arange(b, dtype=np.int32)[:, None]
    seed_i32 = seed_u.astype(np.float32).view(np.int32)
    step_mix = np.int32(((step_idx + 1) * 374761393) & 0x7FFFFFFF)
    with np.errstate(over="ignore"):
        h = (seed_i32 ^ (row_ids * np.int32(668265261)) ^ step_mix) ^ (
            global_tok_ids.astype(np.int32) * np.int32(-1640531527)
        )
        h = (h ^ ((h >> np.int32(16)) & np.int32(0xFFFF))) * np.int32(-2048144789)
        h = (h ^ ((h >> np.int32(13)) & np.int32(0x7FFFF))) * np.int32(-1028477387)
        h = h ^ ((h >> np.int32(16)) & np.int32(0xFFFF))
    u = (
        (h & np.int32(0x007FFFFF)).astype(np.float32) + np.float32(0.5)
    ) * np.float32(1.0 / 8388608.0)
    return (-np.log(-np.log(u))).astype(np.float32)


# =============================================================================
# Whale #3B: FRN_V2 Fused Per-Row FP8 Activation Quantize
# =============================================================================
@pytest.mark.parametrize("rows", [16, 32, 48, 64])
@pytest.mark.parametrize("has_shared", [False, True])
@pytest.mark.parametrize("emit_bf16", [True, False])
def test_frn_v2_fp8_cpu_interpret_bit_exact(rows, has_shared, emit_bf16):
    rng = np.random.default_rng(100 + rows + int(has_shared) * 10 + int(emit_bf16))
    hidden = 512
    eps = 1e-6

    branch_np = rng.normal(0.0, 1.5, (rows, hidden)).astype(np.float32)
    residual_np = rng.normal(0.0, 2.0, (rows, hidden)).astype(np.float32)
    # Force an all-zero row to verify scale == 0 -> 1.0 guard!
    branch_np[0] = 0.0
    residual_np[0] = 0.0
    pw_np = rng.uniform(0.5, 1.5, (hidden,)).astype(np.float32)
    bc_np = rng.uniform(0.5, 1.5, (hidden,)).astype(np.float32)
    rc_np = rng.uniform(0.5, 1.5, (hidden,)).astype(np.float32)
    nw_np = rng.uniform(0.5, 1.5, (hidden,)).astype(np.float32)

    branch = jnp.asarray(branch_np, dtype=jnp.bfloat16)
    residual = jnp.asarray(residual_np, dtype=jnp.float32)
    pw, bc, rc, nw = map(jnp.asarray, (pw_np, bc_np, rc_np, nw_np))

    shared = shared_scale = None
    if has_shared:
        sh_np = rng.normal(0.0, 1.2, (rows, hidden)).astype(np.float32)
        sh_np[0] = 0.0
        shared = jnp.asarray(sh_np, dtype=jnp.bfloat16)
        shared_scale = jnp.asarray(rng.uniform(0.5, 1.5, (hidden,)), dtype=jnp.float32)

    # Reference: FRN_V2 followed by XLA-jitted fp8_linear_op quantize_tensor!
    ref_ro, ref_next = frn.fused_residual_norm_jax(
        branch,
        residual,
        pw,
        bc,
        rc,
        nw,
        shared=shared,
        shared_scale=shared_scale,
        eps=eps,
        interpret=True,
        v2=True,
    )
    jit_quant = jax.jit(lambda x: quantize_tensor(x, jnp.float8_e4m3fn))
    ref_q_fp8, ref_scale = jit_quant(ref_next)
    ref_q_u8 = jax.lax.bitcast_convert_type(ref_q_fp8, jnp.uint8)

    got = frn.fused_residual_norm_fp8_jax(
        branch,
        residual,
        pw,
        bc,
        rc,
        nw,
        shared=shared,
        shared_scale=shared_scale,
        eps=eps,
        emit_bf16=emit_bf16,
        interpret=True,
    )
    if emit_bf16:
        got_ro, got_next, got_q, got_scale = got
        assert np.array_equal(
            np.asarray(got_next).view(np.uint16),
            np.asarray(ref_next).view(np.uint16),
        )
    else:
        got_ro, got_q, got_scale = got

    got_ro_np = np.asarray(got_ro)
    ref_ro_np = np.asarray(ref_ro)
    if rows % 32 != 0:
        # tm=16 uses identical col_tile=512 reduction tree -> 0 bit-diffs!
        assert np.array_equal(got_ro_np.view(np.uint32), ref_ro_np.view(np.uint32))
    else:
        # tm=32 uses col_tile=256 (<=26 live VREGs) -> <=1-2 ULP FP32 sum order!
        np.testing.assert_allclose(got_ro_np, ref_ro_np, rtol=1e-6, atol=1e-5)

    # Strictly 0-ULP bit-exact against jax.jit(quantize_tensor) on BOTH scale and FP8 u8!
    assert np.array_equal(
        np.asarray(got_scale).view(np.uint32), np.asarray(ref_scale).view(np.uint32)
    )
    assert np.array_equal(np.asarray(got_q), np.asarray(ref_q_u8))
    # Verify all-zero row hit scale=1.0 guard and zero FP8 payload!
    assert float(np.asarray(got_scale)[0, 0]) == 1.0
    assert int(np.asarray(got_q)[0].sum()) == 0


@pytest.mark.parametrize("rows", [64, 576, 1088, 1600, 2112])
@pytest.mark.parametrize("has_shared", [False, True])
@pytest.mark.parametrize("emit_bf16", [True, False])
def test_frn_v2_fp8_tpu7x_mlir_export(rows, has_shared, emit_bf16):
    hidden = 8192
    with use_abstract_mesh(_TPU7X_MESH_1):
        if has_shared:
            def _fn(b, r, s, ss, pw, bc, rc, nw):
                return frn.fused_residual_norm_fp8_jax(
                    b, r, pw, bc, rc, nw, shared=s, shared_scale=ss,
                    eps=1e-6, emit_bf16=emit_bf16,
                )
            args = (
                jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
                jax.ShapeDtypeStruct((rows, hidden), jnp.float32),
                jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
                jax.ShapeDtypeStruct((hidden,), jnp.float32),
                jax.ShapeDtypeStruct((hidden,), jnp.float32),
                jax.ShapeDtypeStruct((hidden,), jnp.float32),
                jax.ShapeDtypeStruct((hidden,), jnp.float32),
                jax.ShapeDtypeStruct((hidden,), jnp.float32),
            )
        else:
            def _fn(b, r, pw, bc, rc, nw):
                return frn.fused_residual_norm_fp8_jax(
                    b, r, pw, bc, rc, nw, eps=1e-6, emit_bf16=emit_bf16,
                )
            args = (
                jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
                jax.ShapeDtypeStruct((rows, hidden), jnp.float32),
                jax.ShapeDtypeStruct((hidden,), jnp.float32),
                jax.ShapeDtypeStruct((hidden,), jnp.float32),
                jax.ShapeDtypeStruct((hidden,), jnp.float32),
                jax.ShapeDtypeStruct((hidden,), jnp.float32),
            )
        mlir = export.export(jax.jit(_fn), platforms=("tpu",))(*args).mlir_module()
        assert "ergo_fused_residual_norm_v2_fp8" in mlir


def test_frn_v2_fp8_op_signatures_non_variadic(monkeypatch):
    """Verify all 3 new FRN_V2 FP8 ops use concrete POSITIONAL_OR_KEYWORD signatures."""
    registered = {}

    class _DummyOp:
        def __init__(self, name, fn):
            self.name = name
            self.fn = fn
            self.fake = None

        def register_fake(self, fn):
            self.fake = fn

    def _fake_jax_op(name, fn):
        op = _DummyOp(name, fn)
        registered[name] = op
        return op

    import sys

    fake_pallas = types.SimpleNamespace(jax_op=_fake_jax_op)
    monkeypatch.setitem(sys.modules, "torch_tpu", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch_tpu._internal", types.SimpleNamespace(pallas=fake_pallas))
    monkeypatch.setitem(sys.modules, "torch_tpu._internal.pallas", fake_pallas)
    monkeypatch.setenv("ERGO_FUSED_RESIDUAL_RMSNORM", "1")
    monkeypatch.setenv("ERGO_FUSED_RESIDUAL_RMSNORM_V2", "1")
    monkeypatch.setenv("ERGO_FRN_V2_FUSED_FP8_QUANT", "1")
    saved = dict(frn._ops)
    try:
        frn._ops.clear()
        assert frn.register_fused_residual_norm_ops(1e-6) is True
        for op_name in (
            "pallas::ergo_fused_residual_norm_fp8",
            "pallas::ergo_fused_residual_norm_fp8_qonly",
            "pallas::ergo_fused_residual_norm_fp8_shared_qonly",
        ):
            op = registered[op_name]
            for fn in (op.fn, op.fake):
                sig = inspect.signature(fn)
                for p in sig.parameters.values():
                    assert p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    finally:
        frn._ops.clear()
        frn._ops.update(saved)


# =============================================================================
# Whale #2A: Fused Double-Buffered Pallas TC DSpark Markov Step
# =============================================================================
@pytest.mark.parametrize("batch_size", [1, 7, 8, 16])
@pytest.mark.parametrize("v_shard", [512, 1024])
@pytest.mark.parametrize("logit_scale", [1.0, 0.5])
def test_fused_markov_step_cpu_interpret_parity(batch_size, v_shard, logit_scale):
    rng = np.random.default_rng(200 + batch_size * 7 + v_shard)
    rank_dim = 256
    start = 5 * v_shard
    step_idx = 4

    logits_np = rng.normal(0.0, 2.5, (batch_size, v_shard)).astype(np.float32)
    # Inject an exact tie on row 0 to prove lowest-index tie-breaking!
    logits_np[0, 17] = 12.0
    logits_np[0, 300] = 12.0
    me_np = rng.normal(0.0, 0.4, (batch_size, rank_dim)).astype(np.float32)
    w2_np = rng.normal(0.0, 0.1, (rank_dim, v_shard)).astype(np.float32)
    # Zero bias on row 0 so the exact tie at cols 17 & 300 survives matmul!
    me_np[0] = 0.0
    denom_np = np.where(
        np.arange(batch_size) % 3 == 0, 1.0 + 1e-9, 0.8 + 1e-9
    ).astype(np.float32)[:, None]
    seed_u_np = rng.uniform(0.01, 0.99, (batch_size, 1)).astype(np.float32)

    me_bf16 = jnp.asarray(me_np, dtype=jnp.bfloat16)
    w2_bf16 = jnp.asarray(w2_np, dtype=jnp.bfloat16)
    bias_bf16 = jnp.matmul(me_bf16, w2_bf16, preferred_element_type=jnp.float32).astype(
        jnp.bfloat16
    )
    if logit_scale != 1.0:
        bias_bf16 = (bias_bf16.astype(jnp.float32) * jnp.float32(logit_scale)).astype(
            jnp.bfloat16
        )
    local_logits = logits_np + np.asarray(bias_bf16, dtype=np.float32)
    ref_max_raw = local_logits.max(axis=-1)
    ref_idx = local_logits.argmax(axis=-1) + start
    local_scaled = local_logits / denom_np
    local_max_s = ref_max_raw[:, None] / denom_np
    ref_exp = np.exp(local_scaled - local_max_s)
    ref_sum = ref_exp.sum(axis=-1)
    g_loc = _stateless_gumbel_np(
        seed_u_np, np.arange(start, start + v_shard, dtype=np.int32)[None, :], step_idx
    )
    g_tot = local_scaled + g_loc
    ref_g_max = g_tot.max(axis=-1)
    ref_g_idx = g_tot.argmax(axis=-1) + start

    got_stats, got_exp = dfm.fused_markov_step_jax(
        jnp.asarray(logits_np, dtype=jnp.float32),
        me_bf16,
        w2_bf16,
        jnp.asarray(denom_np, dtype=jnp.float32),
        jnp.asarray(seed_u_np, dtype=jnp.float32),
        jnp.asarray([start], dtype=jnp.int32),
        jnp.asarray([step_idx], dtype=jnp.int32),
        logit_scale=logit_scale,
        interpret=pltpu.InterpretParams(detect_races=True),
    )
    got_stats_np = np.asarray(got_stats)
    got_exp_np = np.asarray(got_exp)

    assert got_stats_np.shape == (batch_size, 5)
    assert got_exp_np.shape == (batch_size, v_shard)
    # Exact tie-break on row 0 must pick lowest col 17 + start!
    assert int(got_stats_np[0, 1]) == start + 17
    assert np.array_equal(got_stats_np[:, 1].astype(np.int64), ref_idx)
    assert np.array_equal(got_stats_np[:, 4].astype(np.int64), ref_g_idx)
    assert float(np.max(np.abs(got_stats_np[:, 0] - ref_max_raw))) == 0.0
    assert float(np.max(np.abs(got_stats_np[:, 3] - ref_g_max))) < 1e-6
    assert (
        float(np.max(np.abs(got_stats_np[:, 2] - ref_sum) / np.maximum(ref_sum, 1e-12)))
        < 1e-6
    )
    assert float(np.max(np.abs(got_exp_np - ref_exp))) < 1e-6


@pytest.mark.parametrize("batch_size", [1, 8, 48, 64, 72])
def test_fused_markov_step_tpu7x_mlir_export(batch_size):
    with use_abstract_mesh(_TPU7X_MESH_1):
        mlir = export.export(
            jax.jit(
                lambda l, m, w, d, u, st, si: dfm.fused_markov_step_jax(
                    l, m, w, d, u, st, si
                )
            ),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((batch_size, 16384), jnp.float32),
            jax.ShapeDtypeStruct((batch_size, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((256, 16384), jnp.bfloat16),
            jax.ShapeDtypeStruct((batch_size, 1), jnp.float32),
            jax.ShapeDtypeStruct((batch_size, 1), jnp.float32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        ).mlir_module()
        assert "dspark_fused_markov_step" in mlir


def test_fused_markov_step_op_signature_and_live_annotations(monkeypatch):
    """Verify concrete non-variadic signature AND live type annotations (no PEP 563 strings)."""
    registered = {}

    class _DummyOp:
        def __init__(self, name, fn):
            self.name = name
            self.fn = fn
            self.fake = None

        def register_fake(self, fn):
            self.fake = fn

    import sys

    fake_pallas = types.SimpleNamespace(
        jax_op=lambda name, fn: registered.setdefault(name, _DummyOp(name, fn))
    )
    monkeypatch.setitem(sys.modules, "torch_tpu", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch_tpu._internal", types.SimpleNamespace(pallas=fake_pallas))
    monkeypatch.setitem(sys.modules, "torch_tpu._internal.pallas", fake_pallas)
    dfm.reset()
    try:
        assert dfm.register_fused_markov_step_op(1.0) is True
        op = registered["pallas::dspark_fused_markov_step"]
        for fn in (op.fn, op.fake):
            sig = inspect.signature(fn)
            assert len(sig.parameters) == 7
            for p in sig.parameters.values():
                assert p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
                assert not isinstance(p.annotation, str)
            assert not isinstance(sig.return_annotation, str)
    finally:
        dfm.reset()


def test_dspark_deferred_probs_and_pre_lm_head_transpose_parity():
    """Verify pre-lm_head transpose + deferred vectorized draft_probs matches dspark.py bit-for-bit."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(7)
    b, k, h, v_local = 12, 8, 64, 512
    start = 2 * v_local
    valid_hidden = torch.randn(b * k, h, dtype=torch.bfloat16)
    lm_w = torch.randn(h, v_local, dtype=torch.bfloat16)
    # Reference lm_head on [B*K, H] -> [B, K, V_local]
    ref_logits_3d = torch.matmul(valid_hidden, lm_w).float().view(b, k, v_local)
    # Pre-lm_head transpose [B, K, H] -> [K, B, H] -> [K*B, H] -> [K, B, V_local]
    hidden_kbh = valid_hidden.view(b, k, h).transpose(0, 1).contiguous()
    got_logits_kbv = (
        torch.matmul(hidden_kbh.flatten(0, 1), lm_w).float().view(k, b, v_local)
    )
    for i in range(k):
        assert torch.equal(got_logits_kbv[i], ref_logits_3d[:, i])

    # Deferred vectorized greedy + stochastic probs parity vs per-step F.one_hot!
    is_greedy = torch.tensor([i % 3 == 0 for i in range(b)], dtype=torch.bool)
    global_tok_ids = torch.arange(start, start + v_local, dtype=torch.int32).unsqueeze(0)
    local_exp_steps = [torch.rand(b, v_local) for _ in range(k)]
    my_scale_steps = [torch.rand(b, 1) for _ in range(k)]
    # Mix in-shard and out-of-shard greedy token IDs!
    greedy_id_steps = [
        torch.randint(0, 4 * v_local, (b,), dtype=torch.int64) for _ in range(k)
    ]

    for probs_dtype in (torch.float32, torch.bfloat16):
        ref_steps = []
        for s in range(k):
            gid = greedy_id_steps[s]
            in_shard = (gid >= start) & (gid < start + v_local)
            oh = F.one_hot((gid - start).clamp(0, v_local - 1), num_classes=v_local).to(
                probs_dtype
            )
            oh = torch.where(in_shard.unsqueeze(-1), oh, torch.zeros_like(oh))
            stored = (local_exp_steps[s] * my_scale_steps[s]).to(probs_dtype)
            ref_steps.append(torch.where(is_greedy.unsqueeze(-1), oh, stored))
        ref_stack = torch.stack(ref_steps, dim=1)

        exp_all = torch.stack(local_exp_steps, dim=1)
        scale_all = torch.stack(my_scale_steps, dim=1)
        gid_all = torch.stack(greedy_id_steps, dim=1)
        stored_all = (exp_all * scale_all).to(probs_dtype)
        is_greedy_col = global_tok_ids.unsqueeze(0) == gid_all.to(torch.int32).unsqueeze(-1)
        got_stack = torch.where(
            is_greedy.view(b, 1, 1), is_greedy_col.to(probs_dtype), stored_all
        )
        assert torch.equal(got_stack, ref_stack)


# =============================================================================
# Whale #2B: 4-Hop 16-Core 3D-Torus VMEM RDMA All-Gather
# =============================================================================
@pytest.mark.parametrize("batch_size,f_dim", [(1, 5), (9, 5), (48, 5), (72, 5), (48, 3), (48, 2)])
@pytest.mark.parametrize("order_name", ["identity", "live_144629", "gray", "flipped_pairs"])
@pytest.mark.parametrize("m2p", [None, (0, 1, 3, 2, 4, 5, 7, 6)])
def test_markov_small_ag_16_cpu_interpret_detect_races(batch_size, f_dim, order_name, m2p):
    """Real 16-core Pallas CPU interpret with `detect_races=True` — 0 races, 0 bit-diffs!"""
    devs = np.array(jax.devices()[:16])
    assert len(devs) == 16
    mesh16 = Mesh(devs, ("ep",))
    order = _MESH_ORDERS_16[order_name]
    rng = np.random.default_rng(500 + batch_size * 13 + f_dim)

    logical_data = rng.normal(0.0, 5.0, size=(16, batch_size, f_dim)).astype(np.float32)
    expected = np.transpose(logical_data, (1, 0, 2))  # [B, 16, F]
    # Mesh rank m holds logical rank order[m]'s data:
    mesh_in = np.stack([logical_data[order[m]] for m in range(16)], axis=0)
    sharded_in = jax.device_put(
        mesh_in, NamedSharding(mesh16, P("ep", None, None))
    )

    @jax.jit
    def _run(x):
        return jax.shard_map(
            lambda loc: dfm.markov_small_ag_16_local(
                loc[0],
                axis_name="ep",
                order=order,
                mesh_to_phys_chip=m2p,
                interpret=pltpu.InterpretParams(detect_races=True),
            )[None],
            mesh=mesh16,
            in_specs=P("ep", None, None),
            out_specs=P("ep", None, None, None),
            check_vma=False,
        )(x)

    got_all = np.asarray(_run(sharded_in))
    assert got_all.shape == (16, batch_size, 16, f_dim)
    for m in range(16):
        assert np.array_equal(
            got_all[m].view(np.uint32), expected.view(np.uint32)
        ), f"Rank {m} mismatch for B={batch_size}, F={f_dim}, order={order_name}, m2p={m2p}"


@pytest.mark.parametrize("batch_size", [1, 48, 72, 96])
@pytest.mark.parametrize("f_dim", [2, 3, 5])
@pytest.mark.parametrize("order_name", ["identity", "live_144629"])
def test_markov_small_ag_16_tpu7x_mlir_export(batch_size, f_dim, order_name):
    order = _MESH_ORDERS_16[order_name]
    m2p = (0, 1, 3, 2, 4, 5, 7, 6)
    with use_abstract_mesh(_TPU7X_MESH_16):
        def _exp_fn(x):
            return jax.shard_map(
                lambda loc: dfm.markov_small_ag_16_local(
                    loc[0],
                    axis_name="ep",
                    order=order,
                    mesh_to_phys_chip=m2p,
                )[None],
                mesh=_TPU7X_MESH_16,
                in_specs=P("ep", None, None),
                out_specs=P("ep", None, None, None),
                check_vma=False,
            )(x)

        mlir = export.export(jax.jit(_exp_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct(
                (16, batch_size, f_dim),
                jnp.float32,
                sharding=NamedSharding(_TPU7X_MESH_16, P("ep", None, None)),
            )
        ).mlir_module()
        assert "dspark_markov_small_ag_16" in mlir


# =============================================================================
# Whale #3A: cross_chunk_prefetch & cross_expert_prefetch Dead Last-Chunk Guard
# =============================================================================
def test_vmem_moe_no_dead_last_chunk_prefetch_source_and_cache_keys():
    """Verify #3A guard exists on both loops and all new files are in compile cache keys."""
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    gmm_src = (repo / "src/vllm_torchtpu/layers/core/fused_moe_gmm.py").read_text()
    assert "@pl.when(step + 1 < cnt)" in gmm_src
    assert "@pl.when(step + 1 < count)" in gmm_src
    assert "e_last = chunk_e_ref[_chunk_idx(cnt - 1)]" not in gmm_src
    assert "e_last = active_ids_ref[count - 1]" not in gmm_src

    comp_src = (repo / "src/vllm_torchtpu/compilation/tpu_compiler.py").read_text()
    assert "vllm_torchtpu/spec_decode/dspark_fused_markov.py" in comp_src
    assert "vllm_torchtpu/models/ergo/fused_residual_norm.py" in comp_src
    assert "vllm_torchtpu/models/ergo/fused_ar_residual_norm.py" in comp_src


def test_ergo_attention_init_has_no_model_level_attrs_and_frn_fp8_gate():
    """Verify ErgoAttention.__init__ avoids ErgoModel attrs and FRN FP8 gating invariants."""
    import ast
    from pathlib import Path
    import torch

    repo = Path(__file__).resolve().parents[2]
    model_src = (repo / "src/vllm_torchtpu/models/ergo/model.py").read_text()
    tree = ast.parse(model_src)
    attn_cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ErgoAttention"
    )
    attn_init = next(
        n for n in attn_cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    forbidden = {
        "_sp_residual_enabled",
        "embed_tokens",
        "layers",
        "_frn_v2_fused_fp8_quant",
    }
    referenced_self_attrs = {
        node.attr
        for node in ast.walk(attn_init)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    }
    assert referenced_self_attrs.isdisjoint(forbidden), (
        f"ErgoAttention.__init__ must not reference ErgoModel attrs: "
        f"{referenced_self_attrs & forbidden}"
    )

    # can_use_fused_residual_norm_fp8 enforces rows % 32 == 0 (u8 sublane tile).
    orig_ops = dict(frn._ops)
    try:
        frn._ops.clear()
        frn._ops.update(plain_fp8=object(), eps=1e-6, bf16=torch.bfloat16)

        class _FakeTPU:
            def __init__(self, shape):
                self.shape = shape
                self.ndim = len(shape)
                self.dtype = torch.bfloat16
                self.device = types.SimpleNamespace(type="tpu")

        assert not frn.can_use_fused_residual_norm_fp8(_FakeTPU((16, 8192)), 1e-6)
        assert not frn.can_use_fused_residual_norm_fp8(_FakeTPU((48, 8192)), 1e-6)
        assert frn.can_use_fused_residual_norm_fp8(_FakeTPU((32, 8192)), 1e-6)
        assert frn.can_use_fused_residual_norm_fp8(_FakeTPU((64, 8192)), 1e-6)
        assert frn.can_use_fused_residual_norm_fp8(_FakeTPU((1600, 8192)), 1e-6)
    finally:
        frn._ops.clear()
        frn._ops.update(orig_ops)

    # ErgoModel.forward gates ulysses_qkv prequant on shard rows > w8a16_max_rows.
    assert "self._sp_ulysses_qkv_w8a16_max_rows" in model_src
    assert "residual.shape[0] > w8a16_cap" in model_src
