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
"""CPU parity and gating tests for Ergo EP All-to-All."""

import os
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.distributed as dist

import vllm_torchtpu.compilation.tpu_compiler as tpu_compiler
import vllm_torchtpu.envs as envs
from tests.models.ergo.test_ergo import (
    _build,
    _checkpoint,
    _load_moe,
    _mxfp4_checkpoint,
    _tiny_config,
)
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed
from vllm_torchtpu.models.ergo import moe as moe_module
from vllm_torchtpu.models.ergo.ops import ep_all_to_all as a2a_ops

_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"


def _moe_checkpoint(config, dtype: torch.dtype, seed: int, quantization: str | None):
    if quantization == "mxfp4":
        ckpt, _ = _mxfp4_checkpoint(config, dtype, seed=seed)
    else:
        ckpt = _checkpoint(config, dtype, seed=seed)
    prefix = "layers.1.feed_forward."
    return {k.removeprefix(prefix): v for k, v in ckpt.items() if k.startswith(prefix)}


def _make_rank_moe(
    monkeypatch,
    config,
    tensors,
    *,
    tp: int,
    dp: int,
    tp_rank: int,
    dp_rank: int,
    quantization: str | None,
):
    from vllm.distributed import parallel_state

    tp_group = SimpleNamespace(world_size=tp, rank_in_group=tp_rank)
    dp_group = SimpleNamespace(world_size=dp, rank_in_group=dp_rank)
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_rank", lambda: tp_rank)
    monkeypatch.setattr(moe_module, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(moe_module, "get_tp_group", lambda: tp_group)

    moe = _build(
        moe_module.ErgoMoE,
        torch.bfloat16,
        config,
        torch.bfloat16,
        "layers.1.feed_forward",
        use_ep=tp * dp > 1,
        quantization=quantization,
    )
    holder = torch.nn.Module()
    holder.layer = torch.nn.Module()
    holder.layer.feed_forward = moe
    _load_moe(holder, tensors)
    return moe, tp_group, dp_group


def _semantic_ragged_all_to_all(
    operand,
    output,
    input_offsets,
    send_sizes,
    output_offsets,
    recv_sizes,
    *,
    axis_name,
    axis_index_groups=None,
):
    """Pure-JAX semantic reference for ``jax.lax.ragged_all_to_all`` on CPU."""
    del recv_sizes
    assert axis_index_groups is None
    axis_size = jax.lax.axis_size(axis_name)
    slices_per_dev = len(input_offsets) // axis_size
    assert len(input_offsets) == axis_size * slices_per_dev

    all_ops = jax.lax.all_gather(operand, axis_name=axis_name, axis=0, tiled=False)
    all_in_off = jax.lax.all_gather(
        input_offsets, axis_name=axis_name, axis=0, tiled=False
    )
    all_send = jax.lax.all_gather(send_sizes, axis_name=axis_name, axis=0, tiled=False)
    all_out_off = jax.lax.all_gather(
        output_offsets, axis_name=axis_name, axis=0, tiled=False
    )

    me = jax.lax.axis_index(axis_name)
    sz = jax.lax.dynamic_slice(
        all_send, (0, me * slices_per_dev), (axis_size, slices_per_dev)
    )
    in_s = jax.lax.dynamic_slice(
        all_in_off, (0, me * slices_per_dev), (axis_size, slices_per_dev)
    )
    out_s = jax.lax.dynamic_slice(
        all_out_off, (0, me * slices_per_dev), (axis_size, slices_per_dev)
    )
    row_offsets = jnp.arange(operand.shape[0], dtype=jnp.int32)

    def body(k, buf):
        src = k // slices_per_dev
        s = k % slices_per_dev
        active = row_offsets < sz[src, s]
        src_rows = jnp.clip(in_s[src, s] + row_offsets, 0, operand.shape[0] - 1)
        dst_rows = jnp.where(active, out_s[src, s] + row_offsets, output.shape[0])
        return buf.at[dst_rows].set(all_ops[src, src_rows], mode="drop")

    return jax.lax.fori_loop(0, axis_size * slices_per_dev, body, output)


def _semantic_gmm_wrapper(
    lhs,
    rhs,
    rhs_scale,
    rhs_bias,
    group_sizes,
    group_offset,
    zero_initialize=False,
    fuse_act=None,
    preferred_element_type=None,
    rhs_quant_dtype=None,
    tile_info=None,
    rhs_scale_buffer_count=2,
):
    """Pure-JAX grouped matmul matching ``gmm_wrapper`` semantics on CPU."""
    del (
        rhs_bias,
        group_offset,
        zero_initialize,
        rhs_quant_dtype,
        tile_info,
        rhs_scale_buffer_count,
    )
    if rhs_scale is not None:
        e_local, k_dim, n_dim = rhs.shape
        blocks = rhs_scale.shape[1]
        block_size = k_dim // blocks
        rhs_f = rhs.astype(jnp.float32).reshape(e_local, blocks, block_size, n_dim)
        rhs_f = (rhs_f * rhs_scale.astype(jnp.float32)).reshape(e_local, k_dim, n_dim)
    else:
        rhs_f = rhs.astype(jnp.float32)

    m_rows = lhs.shape[0]
    n_dim = rhs_f.shape[-1]
    out_dtype = preferred_element_type or lhs.dtype
    row_idx = jnp.arange(m_rows, dtype=jnp.int32)
    valid_count = group_sizes.sum(dtype=jnp.int32)
    ends = jnp.cumsum(group_sizes, dtype=jnp.int32)
    e_local = group_sizes.shape[0]
    exp_id = jnp.minimum((row_idx[:, None] >= ends[None, :]).sum(axis=1), e_local - 1)
    selected = rhs_f[exp_id]  # [M, K, N]
    acc = jnp.einsum("mk,mkn->mn", lhs.astype(jnp.float32), selected)
    if fuse_act == "relu2":
        acc = jnp.square(jax.nn.relu(acc))
    elif fuse_act is not None:
        raise NotImplementedError(f"Unsupported fuse_act in mock: {fuse_act!r}")
    return jnp.where(row_idx[:, None] < valid_count, acc.astype(out_dtype), 0)


def test_env_flag_defaults_false_and_preserves_ag_rs(monkeypatch):
    """Default ``VLLM_TPU_ERGO_EP_ALL_TO_ALL`` is False and leaves ag_rs untouched."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", raising=False)
    assert envs.environment_variables["VLLM_TPU_ERGO_EP_ALL_TO_ALL"]() is False

    config = _tiny_config(shared_intermediate_size=24, num_experts=8)
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=11, quantization=None)
    moe, _, dp_group = _make_rank_moe(
        monkeypatch,
        config,
        tensors,
        tp=2,
        dp=2,
        tp_rank=0,
        dp_rank=0,
        quantization=None,
    )
    assert moe.use_ep_all_to_all is False

    # Even on TPU weight post-processing, disabled flag must never build EP mesh.
    called = []
    with (
        patch.object(
            moe_module,
            "prebuild_ergo_ep_all_to_all",
            side_effect=lambda **_kw: called.append(True),
        ),
        patch.object(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", False),
    ):
        # Verify disabled flag leaves EP mesh unbuilt across post-loading.
        moe.experts.process_weights_after_loading()
    assert not called


def test_prebuild_ergo_ep_all_to_all_wires_mesh_and_rank(monkeypatch):
    """``prebuild_ergo_ep_all_to_all`` resolves ep_mesh and caches op by config."""
    fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})
    captured = {}

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        captured["name"] = name
        captured["fn"] = fn
        captured["mesh"] = mesh
        captured["in_specs"] = input_partition_specs
        captured["out_spec"] = output_partition_specs

        class _FakeOp:
            def register_fake(self, fake_fn):
                captured["fake_fn"] = fake_fn

        return _FakeOp()

    monkeypatch.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
    monkeypatch.setattr(a2a_ops, "ep_mesh_index", lambda: 2)
    monkeypatch.setattr(a2a_ops, "ep_rank_order", lambda: (0, 2, 1, 3))
    monkeypatch.setattr(a2a_ops, "jax_op", fake_jax_op)
    monkeypatch.setattr(a2a_ops, "_OPS", {})
    monkeypatch.setattr(a2a_ops, "_RANK_BUFFERS", {})

    built = a2a_ops.prebuild_ergo_ep_all_to_all(
        num_experts=16,
        topk=4,
        activation="relu2_no_mul",
        rhs_quant_dtype=None,
        topk_weights_float32=False,
        expert_output_norm_eps=1e-6,
        has_scales=False,
        device=torch.device("cpu"),
    )
    assert built is not None
    op, rank_buf = built
    assert rank_buf.tolist() == [[2]]
    assert captured["mesh"] is fake_mesh
    assert len(captured["in_specs"]) == 7
    fake_out = captured["fake_fn"](torch.empty((3, 32), dtype=torch.bfloat16))
    assert fake_out.shape == (3, 32) and fake_out.dtype == torch.bfloat16

    # Verify permuted slot map routes EP rank 1 (at mesh index 2) to slots [8..11].
    slot_map = a2a_ops.build_expert_to_slot_map(4, 16, (0, 2, 1, 3))
    assert slot_map[4:8] == (8, 9, 10, 11)
    assert slot_map[8:12] == (4, 5, 6, 7)


@pytest.mark.parametrize(
    ("tp", "dp", "num_experts", "tokens", "quantization"),
    [
        (2, 1, 8, 6, None),
        (1, 2, 8, 5, "mxfp4"),
        (2, 2, 16, 7, None),
        (2, 2, 16, 4, "mxfp4"),
        (8, 4, 256, 8, None),
        (4, 8, 256, 3, "mxfp4"),
        (8, 32, 256, 5, None),
        (8, 32, 256, 3, "mxfp4"),
    ],
    ids=[
        "ep2_tp2x1_bf16",
        "ep2_tp1x2_mxfp4",
        "ep4_tp2x2_nondiv_bf16",
        "ep4_tp2x2_mxfp4",
        "ep32_tp8x4_bf16",
        "ep32_tp4x8_smalltok_mxfp4",
        "ep256_tp8x32_bf16",
        "ep256_tp8x32_smalltok_mxfp4",
    ],
)
@torch.inference_mode()
def test_ergo_moe_ep_all_to_all_parity_with_ag_rs(
    monkeypatch,
    tp: int,
    dp: int,
    num_experts: int,
    tokens: int,
    quantization: str | None,
):
    """End-to-end ``ErgoMoE`` A2A path matches ``ag_rs`` across EP=2, 4, 32, 256."""
    hidden = 32
    config = _tiny_config(
        hidden_size=hidden,
        moe_intermediate_size=32,
        shared_intermediate_size=24,
        num_experts=num_experts,
        num_experts_per_tok=8 if num_experts >= 8 else 2,
    )
    tensors = _moe_checkpoint(
        config, torch.bfloat16, seed=201 + tp * 10 + dp, quantization=quantization
    )
    rng = torch.Generator().manual_seed(301 + tokens)
    inputs = torch.randn(dp, tokens, hidden, generator=rng).bfloat16()
    if dp > 1:
        # Exercise idle padded DP rank as in serving.
        inputs[-1] = 0

    # Baseline: ag_rs single-rank reference across the full global batch.
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", False)
    single, _, _ = _make_rank_moe(
        monkeypatch,
        config,
        tensors,
        tp=1,
        dp=1,
        tp_rank=0,
        dp_rank=0,
        quantization=quantization,
    )
    expected = single(inputs.flatten(0, 1)).reshape(dp, tokens, hidden)

    # Build all ep = tp * dp ranks with VLLM_TPU_ERGO_EP_ALL_TO_ALL=True.
    ep = tp * dp
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", True)
    rank_modules: list[tuple[moe_module.ErgoMoE, object, object]] = []
    for dp_rank in range(dp):
        for tp_rank in range(tp):
            moe, tp_group, dp_group = _make_rank_moe(
                monkeypatch,
                config,
                tensors,
                tp=tp,
                dp=dp,
                tp_rank=tp_rank,
                dp_rank=dp_rank,
                quantization=quantization,
            )
            assert moe.use_ep_all_to_all is True
            rank_modules.append((moe, tp_group, dp_group))

    # Run a synchronized two-phase CPU A2A simulation over all ep ranks while
    # exercising ErgoMoE._ep_all_to_all_forward's TP slice, route, mask,
    # experts, expert_output_norm, TP all_gather, and shared_expert.
    e_local = num_experts // ep
    staged_shards: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    for r_idx, (moe, _, _) in enumerate(rank_modules):
        dp_rank = r_idx // tp
        x = inputs[dp_rank]
        if tp > 1:
            t_shard = (tokens + tp - 1) // tp
            pad_rows = t_shard * tp - tokens
            x_padded = (
                torch.nn.functional.pad(x, (0, 0, 0, pad_rows)) if pad_rows else x
            )
            x_shard = (
                x_padded.reshape(tp, t_shard, -1)
                .index_select(0, moe.tp_rank_buf)
                .squeeze(0)
            )
            w, ids = moe.route(x_shard)
            if pad_rows:
                valid_tok = (
                    (torch.arange(t_shard * tp, dtype=torch.int32) < tokens)
                    .reshape(tp, t_shard)
                    .index_select(0, moe.tp_rank_buf)
                    .squeeze(0)
                )
                w = torch.where(valid_tok[:, None], w, torch.zeros_like(w))
                ids = torch.where(valid_tok[:, None], ids, torch.full_like(ids, -1))
        else:
            x_shard = x
            w, ids = moe.route(x_shard)
        staged_shards.append((x_shard, w, ids))

    # Phase 1: Dispatch rows to owner EP rank.
    inboxes_x: list[list[torch.Tensor]] = [[] for _ in range(ep)]
    inboxes_ids: list[list[torch.Tensor]] = [[] for _ in range(ep)]
    send_meta: list[tuple[torch.Tensor, torch.Tensor, list[int], int, int]] = []
    for src, (x_shard, w, ids) in enumerate(staged_shards):
        t_shard = x_shard.shape[0]
        n_routes = t_shard * config.num_experts_per_tok
        flat_ids = ids.long().reshape(-1)
        valid = (flat_ids >= 0) & (flat_ids < num_experts)
        dst = torch.where(
            valid,
            torch.div(
                flat_ids.clamp(0, num_experts - 1), e_local, rounding_mode="floor"
            ),
            ep,
        )
        perm = torch.argsort(dst, stable=True)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(n_routes)
        counts = torch.bincount(dst[perm], minlength=ep + 1)[:ep]
        total_send = int(counts.sum().item())
        pair_tok = torch.arange(n_routes) // config.num_experts_per_tok
        offset = 0
        for d in range(ep):
            cnt = int(counts[d].item())
            if cnt > 0:
                sl = perm[offset : offset + cnt]
                inboxes_x[d].append(x_shard[pair_tok[sl]])
                inboxes_ids[d].append(flat_ids[sl].to(torch.int32))
            offset += cnt
        send_meta.append((inv_perm, valid, counts.tolist(), total_send, t_shard))

    # Phase 2: Local expert MLP + ErgoExpertOutputNorm on each EP rank -> combine back.
    outboxes: list[list[torch.Tensor]] = [[] for _ in range(ep)]
    for dst, (moe, _, _) in enumerate(rank_modules):
        if inboxes_x[dst]:
            rx = torch.cat(inboxes_x[dst], dim=0)
            rids = torch.cat(inboxes_ids[dst], dim=0)
            rows = moe.experts(rx, torch.ones((rx.shape[0], 1)), rids[:, None])
            normed = moe.expert_output_norm(rows, rids[:, None]).squeeze(1)
            outboxes[dst] = list(
                torch.split(normed, [t.shape[0] for t in inboxes_x[dst]])
            )

    # Phase 3: Reconstruct combine outputs, verify _ep_all_to_all_forward parity.
    inbox_cursors = [0] * ep
    routed_shards: list[torch.Tensor] = []
    for src, (moe, _, _) in enumerate(rank_modules):
        _, w, _ = staged_shards[src]
        inv_perm, valid, counts, total_send, t_shard = send_meta[src]
        n_routes = t_shard * config.num_experts_per_tok
        chunks = []
        for d, cnt in enumerate(counts):
            if cnt > 0:
                chunks.append(outboxes[d][inbox_cursors[d]])
                inbox_cursors[d] += 1
        combined_full = torch.zeros((n_routes, hidden), dtype=torch.bfloat16)
        if chunks:
            combined_full[:total_send] = torch.cat(chunks, dim=0)
        unperm = combined_full[inv_perm].reshape(
            t_shard, config.num_experts_per_tok, hidden
        )
        valid_2d = valid.reshape(t_shard, config.num_experts_per_tok)
        unperm = unperm.masked_fill(~valid_2d[..., None], 0)
        w_eff = w.to(torch.bfloat16).masked_fill(~valid_2d, 0)
        routed_shards.append(
            (unperm * w_eff.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        )

    # Finally run actual ErgoMoE.forward on representative ranks with _cpu_ep_all_to_all
    # and tp_group.all_gather returning the exchanged routed_shards and TP slices.
    shared_sums = {}
    for dp_rank in range(dp):
        acc = torch.zeros(tokens, hidden, dtype=torch.float32)
        for tp_rank in range(tp):
            moe, _, _ = rank_modules[dp_rank * tp + tp_rank]
            acc += moe._shared_expert_partial(inputs[dp_rank]).float()
        shared_sums[dp_rank] = acc.to(inputs.dtype)

    checked_ranks = sorted({0, ep // 2, ep - 1})
    for r_idx in checked_ranks:
        dp_rank, tp_rank = divmod(r_idx, tp)
        moe, tp_group, dp_group = rank_modules[r_idx]
        # ag_rs collectives must NOT be called on the A2A path.
        dp_group.all_gather = lambda *_a, **_k: pytest.fail(
            "A2A must not call dp all_gather"
        )
        dp_group.reduce_scatter = lambda *_a, **_k: pytest.fail(
            "A2A must not call dp reduce_scatter"
        )
        gathered_tp = torch.cat(routed_shards[dp_rank * tp : (dp_rank + 1) * tp], dim=0)
        tp_group.all_gather = lambda val, dim, g=gathered_tp, rs=routed_shards[r_idx]: (
            torch.testing.assert_close(val, rs, rtol=0, atol=0) or g
        )
        monkeypatch.setattr(
            moe, "_cpu_ep_all_to_all", lambda *_a, rs=routed_shards[r_idx]: rs
        )
        monkeypatch.setattr(
            moe_module,
            "tensor_model_parallel_all_reduce",
            lambda _v, s=shared_sums[dp_rank]: s,
        )
        monkeypatch.setattr(moe_module, "get_tp_group", lambda tg=tp_group: tg)
        actual = moe(inputs[dp_rank])
        torch.testing.assert_close(actual, expected[dp_rank], rtol=0, atol=2**-4)


def _run_jax_shard_map_case(
    ep: int,
    num_experts: int,
    t_shard: int,
    topk: int,
    mesh_order: tuple[int, ...] | None,
    use_mxfp4: bool,
):
    devices = jax.devices("cpu")
    if len(devices) < ep:
        flags = [
            f
            for f in os.environ.get("XLA_FLAGS", "").split()
            if not f.startswith(_DEVICE_COUNT_FLAG)
        ]
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
        py_paths = [repo_root, os.path.join(repo_root, "src")]
        if existing_pp := os.environ.get("PYTHONPATH"):
            py_paths.append(existing_pp)
        env = dict(
            os.environ,
            JAX_PLATFORMS="cpu",
            PYTHONPATH=os.pathsep.join(py_paths),
            XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}={ep}"]),
        )
        order_arg = "none" if mesh_order is None else ",".join(map(str, mesh_order))
        proc = subprocess.run(
            [
                sys.executable,
                __file__,
                str(ep),
                str(num_experts),
                str(t_shard),
                str(topk),
                order_arg,
                str(int(use_mxfp4)),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
        return

    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    hidden, inter = 32, 32
    e_local = num_experts // ep
    rng = torch.Generator().manual_seed(400 + ep + int(use_mxfp4))

    x_all = (torch.randn(ep, t_shard, hidden, generator=rng) / 2).bfloat16()
    # Select distinct experts per token, plus leave one masked token on last rank.
    scores = torch.rand(ep, t_shard, num_experts, generator=rng)
    topk_vals, topk_ids = torch.topk(scores, topk, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).bfloat16().float()
    if t_shard > 1:
        topk_ids[-1, -1] = -1
        topk_weights[-1, -1] = 0.0

    expert_scale = (1.0 + 0.1 * torch.randn(num_experts, hidden, generator=rng)).float()
    if use_mxfp4:
        config = _tiny_config(
            hidden_size=hidden,
            moe_intermediate_size=inter,
            shared_intermediate_size=24,
            num_experts=num_experts,
            num_experts_per_tok=topk,
        )
        ckpt = _moe_checkpoint(
            config, torch.bfloat16, seed=500 + ep, quantization="mxfp4"
        )
        up_deq = dequantize_mxfp4_packed(
            ckpt["up_proj"], ckpt["up_proj_scale"], axis=-1, out_dtype=torch.bfloat16
        ).transpose(1, 2)
        down_deq = dequantize_mxfp4_packed(
            ckpt["down_proj"],
            ckpt["down_proj_scale"],
            axis=-1,
            out_dtype=torch.bfloat16,
        ).transpose(1, 2)
        w1_ref_torch, w2_ref_torch = up_deq, down_deq
        w1_s_torch = moe_module._mxfp4_to_kernel_scale(ckpt["up_proj_scale"])
        w2_s_torch = moe_module._mxfp4_to_kernel_scale(ckpt["down_proj_scale"])
    else:
        w1_ref_torch = (
            torch.randn(num_experts, hidden, inter, generator=rng) / 8
        ).bfloat16()
        w2_ref_torch = (
            torch.randn(num_experts, inter, hidden, generator=rng) / 8
        ).bfloat16()
        w1_s_torch = w2_s_torch = None

    expected = moe_module.reference_compact_norm_moe(
        x_all.reshape(ep * t_shard, hidden),
        topk_weights.reshape(ep * t_shard, topk),
        topk_ids.reshape(ep * t_shard, topk),
        w1_ref_torch,
        w2_ref_torch,
        0,
        expert_scale,
        1e-6,
    ).reshape(ep, t_shard, hidden)

    order = tuple(range(ep)) if mesh_order is None else mesh_order
    # Arrange weights in mesh index order: mesh idx m owns EP rank order[m].
    perm_e = torch.tensor(
        [ep_r * e_local + le for ep_r in order for le in range(e_local)],
        dtype=torch.long,
    )
    expert_to_slot = a2a_ops.build_expert_to_slot_map(ep, num_experts, order)
    mesh = Mesh(np.array(devices[:ep]), (a2a_ops.EP_AXIS_NAME,))
    sharding = NamedSharding(mesh, P(a2a_ops.EP_AXIS_NAME))

    def to_sharded(t: torch.Tensor, j_dtype):
        arr = jnp.asarray(
            t.float().numpy() if t.dtype == torch.bfloat16 else t.numpy(), dtype=j_dtype
        )
        return jax.device_put(arr, sharding)

    x_j = to_sharded(x_all.reshape(ep * t_shard, hidden), jnp.bfloat16)
    if use_mxfp4:
        w1_j = jax.device_put(
            fused_moe_gmm.unpack_fp4_to_e2m1(
                jnp.asarray(ckpt["up_proj"][perm_e].numpy(), dtype=jnp.uint8)
            ),
            sharding,
        )
        w2_j = jax.device_put(
            fused_moe_gmm.unpack_fp4_to_e2m1(
                jnp.asarray(ckpt["down_proj"][perm_e].numpy(), dtype=jnp.uint8)
            ),
            sharding,
        )
    else:
        w1_j = to_sharded(w1_ref_torch[perm_e], jnp.bfloat16)
        w2_j = to_sharded(w2_ref_torch[perm_e], jnp.bfloat16)
    w1s_j = (
        to_sharded(w1_s_torch[perm_e], jnp.float32) if w1_s_torch is not None else None
    )
    w2s_j = (
        to_sharded(w2_s_torch[perm_e], jnp.float32) if w2_s_torch is not None else None
    )
    tw_j = to_sharded(topk_weights.reshape(ep * t_shard, topk), jnp.float32)
    ti_j = to_sharded(topk_ids.reshape(ep * t_shard, topk), jnp.int32)
    eos_j = to_sharded(expert_scale[perm_e], jnp.float32)
    rank_j = jax.device_put(jnp.arange(ep, dtype=jnp.int32).reshape(ep, 1), sharding)

    with (
        patch.object(jax.lax, "ragged_all_to_all", _semantic_ragged_all_to_all),
        patch.object(fused_moe_gmm, "gmm_wrapper", _semantic_gmm_wrapper),
    ):
        actual_j = jax.jit(
            lambda *a: a2a_ops.ergo_ep_all_to_all(
                *a,
                mesh=mesh,
                ep_size=ep,
                num_experts=num_experts,
                topk=topk,
                activation="relu2_no_mul",
                expert_to_slot=expert_to_slot,
                rhs_quant_dtype=jnp.float4_e2m1fn if use_mxfp4 else None,
                topk_weights_float32=False,
                expert_output_norm_eps=1e-6,
            )
        )(x_j, w1_j, w2_j, w1s_j, w2s_j, tw_j, ti_j, eos_j, rank_j)
        actual_np = np.asarray(jax.device_get(actual_j), dtype=np.float32)

    actual = torch.from_numpy(actual_np).to(torch.bfloat16).reshape(ep, t_shard, hidden)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2**-4)


@pytest.mark.parametrize(
    ("ep", "num_experts", "t_shard", "topk", "mesh_order", "use_mxfp4"),
    [
        (2, 8, 3, 2, None, False),
        (2, 8, 3, 2, (1, 0), True),
        (4, 16, 2, 4, (2, 0, 3, 1), False),
        (
            32,
            32,
            2,
            4,
            tuple(reversed(range(32))),
            False,
        ),  # E_local=1 + reversed mesh
        (32, 256, 2, 8, None, True),
    ],
    ids=[
        "jax_ep2_bf16",
        "jax_ep2_permuted_mxfp4",
        "jax_ep4_permuted_bf16",
        "jax_ep32_elocal1_reversed_bf16",
        "jax_ep32_e256_mxfp4",
    ],
)
def test_jax_shard_map_ergo_ep_all_to_all_parity(
    ep: int,
    num_experts: int,
    t_shard: int,
    topk: int,
    mesh_order: tuple[int, ...] | None,
    use_mxfp4: bool,
):
    """Real JAX ``shard_map`` A2A + permuted mesh + E_local=1 matches reference."""
    _run_jax_shard_map_case(ep, num_experts, t_shard, topk, mesh_order, use_mxfp4)


@pytest.mark.parametrize("m_rows", [512, 1024])
@pytest.mark.parametrize("valid_count", [0, 1, 64, 65, 130, 512])
@pytest.mark.parametrize("e_local", [1, 8])
def test_tiled_prefix_relu2_and_norm_match_full_and_ignore_poisoned_tail(
    m_rows: int, valid_count: int, e_local: int
):
    """Prefix helpers skip tiling at ``m<=512`` and match on ``[0:valid_count)``."""
    cols = 32
    rng = np.random.default_rng(700 + m_rows + valid_count + e_local)
    raw = jnp.asarray(
        rng.normal(0.0, 1.0, size=(m_rows, cols)).astype(np.float32)
    ).astype(jnp.bfloat16)
    # Poison unused tail rows [valid_count:] with NaNs like zero_initialize=False.
    tail_mask = jnp.arange(m_rows)[:, None] < valid_count
    poisoned = jnp.where(tail_mask, raw, jnp.nan)

    act_out = jax.jit(a2a_ops._apply_relu2_prefix)(poisoned, jnp.int32(valid_count))
    act_ref = jnp.square(jax.nn.relu(raw.astype(jnp.float32))).astype(jnp.bfloat16)
    if valid_count > 0:
        np.testing.assert_array_equal(
            np.asarray(act_out[:valid_count].astype(jnp.float32)),
            np.asarray(act_ref[:valid_count].astype(jnp.float32)),
        )

    counts = np.zeros((e_local,), dtype=np.int32)
    if valid_count > 0:
        base, rem = divmod(valid_count, e_local)
        counts[:] = base
        counts[:rem] += 1
    group_sizes = jnp.asarray(counts, dtype=jnp.int32)
    scale = jnp.asarray(
        (1.0 + 0.1 * rng.normal(size=(e_local, cols))).astype(np.float32)
    )

    norm_out = jax.jit(
        lambda r, gs, s: a2a_ops._apply_expert_output_norm(
            r, gs, s, eps=1e-6, out_dtype=jnp.bfloat16
        )
    )(poisoned, group_sizes, scale)
    ends = jnp.cumsum(group_sizes, dtype=jnp.int32) if e_local > 1 else None
    norm_ref = a2a_ops._norm_prefix_rows(
        raw,
        0,
        jnp.int32(valid_count),
        ends,
        scale,
        e_local,
        eps=1e-6,
        out_dtype=jnp.bfloat16,
    )
    if valid_count > 0:
        np.testing.assert_array_equal(
            np.asarray(norm_out[:valid_count].astype(jnp.float32)),
            np.asarray(norm_ref[:valid_count].astype(jnp.float32)),
        )
    # Check padded slots inside the last active tile are zeroed (not NaN).
    tile_m = 64 if (m_rows <= 512 and valid_count <= 64) else 128
    active_tiles_end = ((valid_count + tile_m - 1) // tile_m) * tile_m
    if active_tiles_end > valid_count:
        tail = np.asarray(norm_out[valid_count:active_tiles_end].astype(jnp.float32))
        assert np.all(tail == 0.0)


def test_prefix_threshold_tpu_export_gates_while_loop():
    """``m<=512`` emits flat/cond ops; ``m>512`` (T>=32) emits ``stablehlo.while``."""
    for m_rows, expect_while in [(512, False), (1024, True)]:
        exp_relu = jax.export.export(a2a_ops._apply_relu2_prefix, platforms=["tpu"])(
            jax.ShapeDtypeStruct((m_rows, 32), jnp.bfloat16),
            jax.ShapeDtypeStruct((), jnp.int32),
        )
        exp_norm = jax.export.export(
            jax.jit(
                lambda r, gs, s: a2a_ops._apply_expert_output_norm(
                    r, gs, s, eps=1e-6, out_dtype=jnp.bfloat16
                )
            ),
            platforms=["tpu"],
        )(
            jax.ShapeDtypeStruct((m_rows, 32), jnp.bfloat16),
            jax.ShapeDtypeStruct((8,), jnp.int32),
            jax.ShapeDtypeStruct((8, 32), jnp.float32),
        )
        assert ("stablehlo.while" in exp_relu.mlir_module()) is expect_while
        assert ("stablehlo.while" in exp_norm.mlir_module()) is expect_while

    # Verify Ergo hidden_size=8192 uses 64-row while retile at m=512 (128-row at
    # m=1024) and emits 64/128/full switch for norm at m=512 (while at m=1024).
    for m_rows, expect_while in [(512, False), (1024, True)]:
        retile_tile_m = 64 if not expect_while else 128
        exp_retile_8k = jax.export.export(
            a2a_ops._retile_dispatch_prefix, platforms=["tpu"]
        )(
            jax.ShapeDtypeStruct((m_rows, 2, 4096), jnp.bfloat16),
            jax.ShapeDtypeStruct((), jnp.int32),
        )
        retile_mlir = exp_retile_8k.mlir_module()
        assert f"tensor<{m_rows}x8192xbf16>" in retile_mlir
        assert f"tensor<{retile_tile_m}x8192xbf16>" in retile_mlir
        assert "stablehlo.while" in retile_mlir
        assert "stablehlo.case" not in retile_mlir

        exp_norm_8k = jax.export.export(
            jax.jit(
                lambda r, gs, s: a2a_ops._apply_expert_output_norm(
                    r, gs, s, eps=1e-6, out_dtype=jnp.bfloat16
                )
            ),
            platforms=["tpu"],
        )(
            jax.ShapeDtypeStruct((m_rows, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((8,), jnp.int32),
            jax.ShapeDtypeStruct((8, 8192), jnp.float32),
        )
        mlir = exp_norm_8k.mlir_module()
        assert f"tensor<{m_rows}x2x4096xbf16>" in mlir
        assert ("stablehlo.while" in mlir) is expect_while
        assert ("stablehlo.case" in mlir) is (not expect_while)
        if not expect_while:
            assert "tensor<64x8192xbf16>" in mlir
            assert "tensor<128x8192xbf16>" in mlir


def test_prefix_large_m_uses_512_tile_and_matches_reference():
    """``m >= 4096`` widens prefix ``while`` loops from 128 to 512 rows."""
    m_rows, valid_count, cols, e_local = 4096, 513, 256, 4
    exp_relu = jax.export.export(a2a_ops._apply_relu2_prefix, platforms=["tpu"])(
        jax.ShapeDtypeStruct((m_rows, cols), jnp.bfloat16),
        jax.ShapeDtypeStruct((), jnp.int32),
    ).mlir_module()
    exp_retile = jax.export.export(a2a_ops._retile_dispatch_prefix, platforms=["tpu"])(
        jax.ShapeDtypeStruct((m_rows, 2, 4096), jnp.bfloat16),
        jax.ShapeDtypeStruct((), jnp.int32),
    ).mlir_module()
    exp_norm = jax.export.export(
        jax.jit(
            lambda r, gs, s: a2a_ops._apply_expert_output_norm(
                r, gs, s, eps=1e-6, out_dtype=jnp.bfloat16
            )
        ),
        platforms=["tpu"],
    )(
        jax.ShapeDtypeStruct((m_rows, 8192), jnp.bfloat16),
        jax.ShapeDtypeStruct((8,), jnp.int32),
        jax.ShapeDtypeStruct((8, 8192), jnp.float32),
    ).mlir_module()
    assert f"tensor<512x{cols}xbf16>" in exp_relu
    assert "tensor<512x8192xbf16>" in exp_retile
    assert "tensor<512x8192xbf16>" in exp_norm
    assert "tensor<512x2x4096xbf16>" in exp_norm

    exp_norm_small_tile = jax.export.export(
        jax.jit(
            lambda r, gs, s: a2a_ops._apply_expert_output_norm(
                r,
                gs,
                s,
                eps=1e-6,
                out_dtype=jnp.bfloat16,
                use_large_prefix_tile=False,
            )
        ),
        platforms=["tpu"],
    )(
        jax.ShapeDtypeStruct((m_rows, 8192), jnp.bfloat16),
        jax.ShapeDtypeStruct((8,), jnp.int32),
        jax.ShapeDtypeStruct((8, 8192), jnp.float32),
    ).mlir_module()
    assert "tensor<128x8192xbf16>" in exp_norm_small_tile
    assert "tensor<512x8192xbf16>" not in exp_norm_small_tile

    rng = np.random.default_rng(4096)
    raw = jnp.asarray(
        rng.normal(0.0, 1.0, size=(m_rows, cols)).astype(np.float32)
    ).astype(jnp.bfloat16)
    poisoned = jnp.where(jnp.arange(m_rows)[:, None] < valid_count, raw, jnp.nan)
    raw_3d = raw.reshape((m_rows, 2, cols // 2))
    poisoned_3d = jnp.where(
        jnp.arange(m_rows)[:, None, None] < valid_count, raw_3d, jnp.nan
    )
    retile_out = jax.jit(a2a_ops._retile_dispatch_prefix)(
        poisoned_3d, jnp.int32(valid_count)
    )
    np.testing.assert_array_equal(
        np.asarray(retile_out[:valid_count].astype(jnp.float32)),
        np.asarray(raw[:valid_count].astype(jnp.float32)),
    )
    act_out = jax.jit(a2a_ops._apply_relu2_prefix)(poisoned, jnp.int32(valid_count))
    act_ref = jnp.square(jax.nn.relu(raw.astype(jnp.float32))).astype(jnp.bfloat16)
    np.testing.assert_array_equal(
        np.asarray(act_out[:valid_count].astype(jnp.float32)),
        np.asarray(act_ref[:valid_count].astype(jnp.float32)),
    )

    counts = np.array([129, 128, 128, 128], dtype=np.int32)
    group_sizes = jnp.asarray(counts, dtype=jnp.int32)
    scale = jnp.asarray(
        (1.0 + 0.1 * rng.normal(size=(e_local, cols))).astype(np.float32)
    )
    norm_out = jax.jit(
        lambda r, gs, s: a2a_ops._apply_expert_output_norm(
            r, gs, s, eps=1e-6, out_dtype=jnp.bfloat16
        )
    )(poisoned, group_sizes, scale)
    ends = jnp.cumsum(group_sizes, dtype=jnp.int32)
    norm_ref = a2a_ops._norm_prefix_rows(
        raw,
        0,
        jnp.int32(valid_count),
        ends,
        scale,
        e_local,
        eps=1e-6,
        out_dtype=jnp.bfloat16,
    )
    np.testing.assert_array_equal(
        np.asarray(norm_out[:valid_count].astype(jnp.float32)),
        np.asarray(norm_ref[:valid_count].astype(jnp.float32)),
    )
    assert np.all(np.asarray(norm_out[valid_count:1024].astype(jnp.float32)) == 0.0)


@pytest.mark.parametrize("m_rows", [512, 1024])
@pytest.mark.parametrize("valid_count", [0, 1, 64, 65, 128, 130])
def test_dispatch_retile_matches_reference_at_8192(m_rows: int, valid_count: int):
    """Dispatch ``(m, 2, 4096)`` prefix re-tile matches flat ``[0:valid_count)``."""
    cols = 8192
    rng = np.random.default_rng(800 + m_rows + valid_count)
    raw = jnp.asarray(
        rng.normal(0.0, 1.0, size=(m_rows, 2, cols // 2)).astype(np.float32)
    ).astype(jnp.bfloat16)
    tail_mask = jnp.arange(m_rows)[:, None, None] < valid_count
    poisoned = jnp.where(tail_mask, raw, jnp.nan)

    out = jax.jit(a2a_ops._retile_dispatch_prefix)(poisoned, jnp.int32(valid_count))
    assert out.shape == (m_rows, cols)
    if valid_count > 0:
        np.testing.assert_array_equal(
            np.asarray(out[:valid_count].astype(jnp.float32)),
            np.asarray(raw.reshape((m_rows, cols))[:valid_count].astype(jnp.float32)),
        )


@pytest.mark.parametrize("m_rows", [512, 1024])
@pytest.mark.parametrize("valid_count", [0, 1, 64, 65, 128, 130])
@pytest.mark.parametrize("e_local", [1, 8])
def test_combine_chunked_norm_matches_reference_at_8192(
    m_rows: int, valid_count: int, e_local: int
):
    """8192-wide norm emits ``(m, 2, 4096)`` matching flat ref with zeroed tile tail."""
    cols = 8192
    rng = np.random.default_rng(900 + m_rows + valid_count + e_local)
    raw = jnp.asarray(
        rng.normal(0.0, 1.0, size=(m_rows, cols)).astype(np.float32)
    ).astype(jnp.bfloat16)
    tail_mask = jnp.arange(m_rows)[:, None] < valid_count
    poisoned = jnp.where(tail_mask, raw, jnp.nan)

    counts = np.zeros((e_local,), dtype=np.int32)
    if valid_count > 0:
        base, rem = divmod(valid_count, e_local)
        counts[:] = base
        counts[:rem] += 1
    group_sizes = jnp.asarray(counts, dtype=jnp.int32)
    scale = jnp.asarray(
        (1.0 + 0.1 * rng.normal(size=(e_local, cols))).astype(np.float32)
    )

    norm_out = jax.jit(
        lambda r, gs, s: a2a_ops._apply_expert_output_norm(
            r, gs, s, eps=1e-6, out_dtype=jnp.bfloat16
        )
    )(poisoned, group_sizes, scale)
    assert norm_out.shape == (m_rows, 2, 4096)

    ends = jnp.cumsum(group_sizes, dtype=jnp.int32) if e_local > 1 else None
    norm_ref = a2a_ops._norm_prefix_rows(
        raw,
        0,
        jnp.int32(valid_count),
        ends,
        scale,
        e_local,
        eps=1e-6,
        out_dtype=jnp.bfloat16,
    )
    flat_out = norm_out.reshape((m_rows, cols))
    if valid_count > 0:
        np.testing.assert_array_equal(
            np.asarray(flat_out[:valid_count].astype(jnp.float32)),
            np.asarray(norm_ref[:valid_count].astype(jnp.float32)),
        )
    tile_m = 64 if (m_rows <= 512 and valid_count <= 64) else 128
    active_tiles_end = ((valid_count + tile_m - 1) // tile_m) * tile_m
    if active_tiles_end > valid_count:
        tail = np.asarray(flat_out[valid_count:active_tiles_end].astype(jnp.float32))
        assert np.all(tail == 0.0)


def test_tiered_mx_tiling_caps_buckets():
    """Tiered MXFP4 tiling keeps ``tm=64`` for small M and ``tm=128`` for mid M."""
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.megablox import gmm_v2

    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    vmem_limit = int(info.vmem_capacity_bytes * 0.9)
    lhs_cfgs = gmm_v2.InputConfigs(
        quant_dtype=None, quant_block_size=1, dtype=jnp.bfloat16
    )
    rhs_cfgs = gmm_v2.InputConfigs(
        quant_dtype=jnp.float4_e2m1fn,
        quant_block_size=32,
        dtype=jnp.uint8,
        has_scale=True,
        has_compact_scale=False,
    )
    with patch.object(pltpu, "get_tpu_info", return_value=info):
        gmm1_dims = gmm_v2.Dimensions(
            size_m=512,
            size_k=8192,
            size_n=4096,
            size_group=8,
            size_lhs_group=8,
            size_lhs_sublane=4,
        )
        default1 = gmm_v2.calculate_tiling(gmm1_dims, lhs_cfgs, rhs_cfgs, vmem_limit)
        small1 = a2a_ops._small_m_mx_tiling(gmm1_dims, lhs_cfgs, rhs_cfgs, vmem_limit)
        assert (default1.tile_m, default1.bucket_base) == (256, 64)
        assert small1 == gmm_v2.TileSizes(
            tile_m=64, tile_k=default1.tile_k, tile_n=default1.tile_n, bucket_base=64
        )

        gmm2_dims = gmm_v2.Dimensions(
            size_m=4096,
            size_k=4096,
            size_n=8192,
            size_group=8,
            size_lhs_group=8,
            size_lhs_sublane=4,
        )
        default2 = gmm_v2.calculate_tiling(gmm2_dims, lhs_cfgs, rhs_cfgs, vmem_limit)
        mid2 = a2a_ops._mid_m_mx_tiling(gmm2_dims, lhs_cfgs, rhs_cfgs, vmem_limit)
        assert (default2.tile_m, default2.bucket_base) == (256, 64)
        assert mid2 == gmm_v2.TileSizes(
            tile_m=128, tile_k=default2.tile_k, tile_n=default2.tile_n, bucket_base=64
        )

        tiny_dims = gmm_v2.Dimensions(
            size_m=32,
            size_k=4096,
            size_n=8192,
            size_group=8,
            size_lhs_group=8,
            size_lhs_sublane=4,
        )
        tiny = a2a_ops._small_m_mx_tiling(tiny_dims, lhs_cfgs, rhs_cfgs, vmem_limit)
        assert (tiny.tile_m, tiny.bucket_base) == (32, 32)


@pytest.mark.parametrize(
    ("ep_size", "t_shard", "rhs_quant_dtype", "expected_tile_infos"),
    [
        (32, 2, jnp.float4_e2m1fn, [a2a_ops._small_m_mx_tiling] * 2),  # m=512 -> tm=64
        (
            32,
            4,
            jnp.float4_e2m1fn,
            [a2a_ops._small_m_mx_tiling] * 2,
        ),  # m=1024 -> tm=64
        (
            32,
            8,
            jnp.float4_e2m1fn,
            [a2a_ops._mid_m_mx_tiling] * 2 + [a2a_ops._small_m_mx_tiling] * 2,
        ),  # m=2048 -> lax.cond(tm=64, tm=128)
        (
            32,
            16,
            jnp.float4_e2m1fn,
            [a2a_ops._mid_m_mx_tiling] * 2 + [a2a_ops._small_m_mx_tiling] * 2,
        ),  # m=4096 -> lax.cond(tm=64, tm=128)
        (
            32,
            32,
            jnp.float4_e2m1fn,
            [a2a_ops._small_m_mx_tiling] * 6
            + [a2a_ops._mid_m_mx_tiling] * 2
            + [None, None],
        ),  # tiered (512, 1024, 4096, 8192)
        (32, 2, None, [None, None]),  # BF16 keeps default tiling
        (32, 32, None, [None] * 8),  # BF16 tiered keeps default tiling across 4 tiers
    ],
)
def test_ergo_ep_all_to_all_local_gmm_tiling_policy(
    ep_size: int,
    t_shard: int,
    rhs_quant_dtype: jnp.dtype | None,
    expected_tile_infos: list[object],
):
    """Wire tiered static/dynamic ``tile_info`` by ``recv_capacity`` and dtype."""
    num_experts = 256
    e_local = num_experts // ep_size
    topk = 8
    hidden = 64
    inter = 32
    seen_tile_infos: list[object] = []

    def _recording_gmm(lhs, rhs, *args, tile_info=None, **kwargs):
        del args, kwargs
        seen_tile_infos.append(tile_info)
        return jnp.zeros((lhs.shape[0], rhs.shape[-1]), dtype=lhs.dtype)

    x_s = jax.ShapeDtypeStruct((t_shard, hidden), jnp.bfloat16)
    if rhs_quant_dtype is not None:
        w1_s = jax.ShapeDtypeStruct((e_local, hidden // 2, inter), jnp.uint8)
        w2_s = jax.ShapeDtypeStruct((e_local, inter // 2, hidden), jnp.uint8)
        w1_sc = jax.ShapeDtypeStruct((e_local, hidden // 32, inter), jnp.float8_e8m0fnu)
        w2_sc = jax.ShapeDtypeStruct((e_local, inter // 32, hidden), jnp.float8_e8m0fnu)
    else:
        w1_s = jax.ShapeDtypeStruct((e_local, hidden, inter), jnp.bfloat16)
        w2_s = jax.ShapeDtypeStruct((e_local, inter, hidden), jnp.bfloat16)
        w1_sc = None
        w2_sc = None
    tw_s = jax.ShapeDtypeStruct((t_shard, topk), jnp.float32)
    ti_s = jax.ShapeDtypeStruct((t_shard, topk), jnp.int32)
    eos_s = jax.ShapeDtypeStruct((e_local, hidden), jnp.float32)
    rank_s = jax.ShapeDtypeStruct((1, 1), jnp.int32)

    with (
        patch.object(jax.lax, "ragged_all_to_all", lambda x, out, *a, **kw: out),
        patch.object(fused_moe_gmm, "gmm_wrapper", _recording_gmm),
    ):
        jax.eval_shape(
            lambda x, w1, w2, w1sc, w2sc, tw, ti, eos, rk: (
                a2a_ops.ergo_ep_all_to_all_local(
                    x,
                    w1,
                    w2,
                    w1sc,
                    w2sc,
                    tw,
                    ti,
                    eos,
                    rk,
                    ep_size=ep_size,
                    num_experts=num_experts,
                    topk=topk,
                    activation="relu2_no_mul",
                    expert_to_slot=tuple(range(num_experts)),
                    rhs_quant_dtype=rhs_quant_dtype,
                    topk_weights_float32=True,
                    expert_output_norm_eps=1e-6,
                )
            ),
            x_s,
            w1_s,
            w2_s,
            w1_sc,
            w2_sc,
            tw_s,
            ti_s,
            eos_s,
            rank_s,
        )

    assert sorted(
        seen_tile_infos, key=lambda fn: "" if fn is None else str(fn)
    ) == sorted(expected_tile_infos, key=lambda fn: "" if fn is None else str(fn))
    assert len(seen_tile_infos) == len(expected_tile_infos)


def test_mid_m_dynamic_gmm_cond_selects_branch_and_matches_reference():
    """Mid-M ``lax.cond`` emits ``stablehlo.case`` and matches reference."""
    e_local, hidden, inter = 8, 32, 16
    m_mid = 2048
    with patch.object(fused_moe_gmm, "gmm_wrapper", _semantic_gmm_wrapper):
        for recv_cap, rhs_q, expect_case in [
            (512, jnp.float4_e2m1fn, False),
            (2048, jnp.float4_e2m1fn, True),
            (4096, jnp.float4_e2m1fn, True),
            (8192, jnp.float4_e2m1fn, False),
            (2048, None, False),
        ]:
            # Use small runtime-free shapes matching recv_cap only conceptually in cond
            exp = jax.export.export(
                jax.jit(
                    lambda g_in, w1, w1s, w2, w2s, gs, go, vc, rc=recv_cap, rq=rhs_q: (
                        a2a_ops._run_moe_gmm_ffn(
                            (g_in, w1, w1s, w2, w2s, gs, go, vc),
                            recv_capacity=rc,
                            out_dtype=jnp.bfloat16,
                            rhs_quant_dtype=rq,
                        )
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((64, hidden), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_local, hidden, inter), jnp.bfloat16),
                None,
                jax.ShapeDtypeStruct((e_local, inter, hidden), jnp.bfloat16),
                None,
                jax.ShapeDtypeStruct((e_local,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((), jnp.int32),
            )
            mlir = exp.mlir_module()
            assert ("stablehlo.case" in mlir) is expect_case

        rng = np.random.default_rng(1205)
        g_in = jnp.asarray(rng.normal(0.0, 0.5, size=(160, hidden)), dtype=jnp.bfloat16)
        w1 = jnp.asarray(
            rng.normal(0.0, 0.3, size=(e_local, hidden, inter)), dtype=jnp.bfloat16
        )
        w2 = jnp.asarray(
            rng.normal(0.0, 0.3, size=(e_local, inter, hidden)), dtype=jnp.bfloat16
        )
        go = jnp.array([0], dtype=jnp.int32)
        fn = jax.jit(
            lambda x, gs, vc: a2a_ops._run_moe_gmm_ffn(
                (x, w1, None, w2, None, gs, go, vc),
                recv_capacity=m_mid,
                out_dtype=jnp.bfloat16,
                rhs_quant_dtype=jnp.float4_e2m1fn,
            )
        )
        for max_group in (64, 65):
            gs = jnp.array([max_group, 10, 5, 0, 0, 0, 0, 0], dtype=jnp.int32)
            vc = gs.sum(dtype=jnp.int32)
            actual = fn(g_in, gs, vc)
            expected = a2a_ops._run_moe_gmm_pair(
                (g_in, w1, None, w2, None, gs, go, vc),
                out_dtype=jnp.bfloat16,
                rhs_quant_dtype=jnp.float4_e2m1fn,
                tile_info=None,
            )
            np.testing.assert_array_equal(
                np.asarray(actual[: int(vc)].astype(jnp.float32)),
                np.asarray(expected[: int(vc)].astype(jnp.float32)),
            )


def test_jax_shard_map_combine_chunked_3d_parity(monkeypatch):
    """End-to-end A2A parity when norm splits combine into ``(M, 2, H//2)``."""
    monkeypatch.setattr(a2a_ops, "_RAGGED_A2A_CHUNK_COLS", 16)
    _run_jax_shard_map_case(
        ep=4, num_experts=16, t_shard=2, topk=4, mesh_order=(2, 0, 3, 1), use_mxfp4=True
    )


def test_jax_shard_map_dispatch_and_combine_chunked_3d_parity(monkeypatch):
    """End-to-end A2A parity with both 3D dispatch prefix retile and 3D combine."""
    monkeypatch.setattr(a2a_ops, "_RAGGED_A2A_CHUNK_COLS", 16)
    monkeypatch.setattr(a2a_ops, "_PREFIX_MIN_ROWS", 16)
    monkeypatch.setattr(a2a_ops, "_PREFIX_TILE_M", 8)
    _run_jax_shard_map_case(
        ep=4, num_experts=16, t_shard=3, topk=4, mesh_order=(2, 0, 3, 1), use_mxfp4=True
    )


def test_select_recv_capacity_tiers_and_chunk_rows():
    """Capacity tiers activate above ``_MID_GMM_MAX_ROWS`` and bound min/max."""
    assert a2a_ops._select_recv_capacity_tiers(512, min_cap=128) == (512,)
    assert a2a_ops._select_recv_capacity_tiers(4096, min_cap=128) == (4096,)
    assert a2a_ops._select_recv_capacity_tiers(8192, min_cap=128) == (
        512,
        1024,
        4096,
        8192,
    )
    assert a2a_ops._select_recv_capacity_tiers(32768, min_cap=128) == (
        512,
        1024,
        4096,
        8192,
        32768,
    )
    tiers_64k = a2a_ops._select_recv_capacity_tiers(65536, min_cap=128)
    assert tiers_64k == (512, 1024, 4096, 8192, 65536)
    tiers_64k_2048 = a2a_ops._select_recv_capacity_tiers(
        65536, min_cap=128, include_2048=True
    )
    assert tiers_64k_2048 == (512, 1024, 2048, 4096, 8192, 65536)
    assert a2a_ops._select_recv_capacity_tiers(
        4096, min_cap=128, include_2048=True
    ) == (4096,)
    assert int(a2a_ops._select_tier_branch_idx(jnp.int32(2048), tiers_64k_2048)) == 2
    assert int(a2a_ops._select_tier_branch_idx(jnp.int32(2049), tiers_64k_2048)) == 3

    expected_idx = [
        (0, 0),
        (512, 0),
        (513, 1),
        (1024, 1),
        (1025, 2),
        (4096, 2),
        (4097, 3),
        (8192, 3),
        (8193, 4),
        (65536, 4),
    ]
    for val, idx in expected_idx:
        got = int(a2a_ops._select_tier_branch_idx(jnp.int32(val), tiers_64k))
        assert got == idx, f"max_recv={val}: expected {idx}, got {got}"

    # Verify end-to-end branch selection inside ergo_ep_all_to_all_local (not
    # just StableHLO emission): masked routes select tier 0 (512).
    ep_size, num_experts, t_shard, topk = 32, 256, 256, 8
    e_local = num_experts // ep_size
    hidden, inter = 64, 32
    seen_caps: list[int] = []
    real_switch = jax.lax.switch

    def _recording_switch(index, branches, operand):
        if operand is None and not isinstance(index, jax.core.Tracer):
            seen_caps.append(int(index))
        return real_switch(index, branches, operand)

    with (
        patch.object(jax.lax, "switch", _recording_switch),
        patch.object(jax.lax, "ragged_all_to_all", lambda x, out, *a, **kw: out),
        patch.object(
            fused_moe_gmm,
            "gmm_wrapper",
            lambda lhs, rhs, *a, **kw: jnp.zeros(
                (lhs.shape[0], rhs.shape[-1]), dtype=lhs.dtype
            ),
        ),
    ):
        a2a_ops.ergo_ep_all_to_all_local(
            jnp.zeros((t_shard, hidden), jnp.bfloat16),
            jnp.zeros((e_local, hidden, inter), jnp.bfloat16),
            jnp.zeros((e_local, inter, hidden), jnp.bfloat16),
            None,
            None,
            jnp.zeros((t_shard, topk), jnp.float32),
            jnp.full((t_shard, topk), -1, jnp.int32),
            jnp.ones((e_local, hidden), jnp.float32),
            jnp.zeros((1, 1), jnp.int32),
            ep_size=ep_size,
            num_experts=num_experts,
            topk=topk,
            activation="relu2_no_mul",
            expert_to_slot=tuple(range(num_experts)),
            rhs_quant_dtype=None,
            topk_weights_float32=True,
            expert_output_norm_eps=1e-6,
        )
    assert seen_caps == [0]


def test_ergo_ep_all_to_all_local_tiered_switch_emits_case():
    """Large ``recv_capacity`` emits ``stablehlo.case`` with 512..full tiers."""
    ep_size, num_experts, t_shard, topk = 32, 256, 256, 8
    e_local = num_experts // ep_size
    hidden, inter = 8192, 4096
    seen_r2a_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _recording_r2a(x, out, *a, **kw):
        del a, kw
        seen_r2a_shapes.append((x.shape, out.shape))
        return out + x[:1].sum().astype(out.dtype) * 0

    def _recording_gmm(lhs, rhs, *a, **kw):
        del a, kw
        return jnp.zeros((lhs.shape[0], rhs.shape[-1]), dtype=lhs.dtype) + (
            lhs[:, :1].astype(lhs.dtype) * 0
        )

    with (
        patch.object(jax.lax, "ragged_all_to_all", _recording_r2a),
        patch.object(fused_moe_gmm, "gmm_wrapper", _recording_gmm),
    ):
        exp = jax.export.export(
            jax.jit(
                lambda x, w1, w2, w1s, w2s, tw, ti, eos, rk: (
                    a2a_ops.ergo_ep_all_to_all_local(
                        x,
                        w1,
                        w2,
                        w1s,
                        w2s,
                        tw,
                        ti,
                        eos,
                        rk,
                        ep_size=ep_size,
                        num_experts=num_experts,
                        topk=topk,
                        activation="relu2_no_mul",
                        expert_to_slot=tuple(range(num_experts)),
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        topk_weights_float32=True,
                        expert_output_norm_eps=1e-6,
                    )
                )
            ),
            platforms=["tpu"],
        )(
            jax.ShapeDtypeStruct((t_shard, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((e_local, hidden, inter), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_local, inter, hidden), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_local, hidden // 32, 1, inter), jnp.float32),
            jax.ShapeDtypeStruct((e_local, inter // 32, 1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((t_shard, topk), jnp.float32),
            jax.ShapeDtypeStruct((t_shard, topk), jnp.int32),
            jax.ShapeDtypeStruct((e_local, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, 1), jnp.int32),
        )
    assert [
        out_s[0] for x_s, out_s in seen_r2a_shapes if len(out_s) == 3 and x_s[0] == 2048
    ] == [512, 1024, 4096, 8192, 65536]
    mlir = exp.mlir_module()
    assert "stablehlo.case" in mlir
    for cap in (512, 1024, 4096, 8192, 65536):
        assert f"tensor<{cap}x2x4096xbf16>" in mlir
    # Combine stays in (2, 4096) until the post-reduction reshape to hidden=8192.
    assert "tensor<2048x8192xbf16>" not in mlir


def test_recv_tier_2048_env_default_off_prebuild_key_and_mlir_case(monkeypatch):
    """``VLLM_TPU_ERGO_EP_RECV_TIER_2048`` is default-off, hashed, and emits 2048."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_RECV_TIER_2048", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_RECV_TIER_2048 is False
    assert (
        "VLLM_TPU_ERGO_EP_RECV_TIER_2048" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_RECV_TIER_2048"]
        is False
    )
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_RECV_TIER_2048", "1")
    assert envs.VLLM_TPU_ERGO_EP_RECV_TIER_2048 is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_RECV_TIER_2048"]
        is True
    )

    built_ops: list[tuple[str, object]] = []
    with monkeypatch.context() as mp:
        fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})

        def fake_jax_op(
            name,
            fn,
            *,
            mesh,
            input_partition_specs,
            output_partition_specs,
        ):
            del mesh, input_partition_specs, output_partition_specs
            built_ops.append((name, fn))
            return SimpleNamespace(fn=fn, register_fake=lambda _f: None)

        mp.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
        mp.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
        mp.setattr(a2a_ops, "ep_rank_order", lambda: (0, 1, 2, 3))
        mp.setattr(a2a_ops, "jax_op", fake_jax_op)
        mp.setattr(a2a_ops, "_OPS", {})
        mp.setattr(a2a_ops, "_RANK_BUFFERS", {})

        base_kw = dict(
            num_experts=16,
            topk=4,
            activation="relu2_no_mul",
            rhs_quant_dtype=None,
            topk_weights_float32=True,
            expert_output_norm_eps=1e-6,
            has_scales=False,
            device=torch.device("cpu"),
        )
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_RECV_TIER_2048", False)
        op_off = a2a_ops.prebuild_ergo_ep_all_to_all(**base_kw)
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_RECV_TIER_2048", True)
        op_on = a2a_ops.prebuild_ergo_ep_all_to_all(**base_kw)
        assert op_off is not None and op_on is not None
        assert op_off[0] is not op_on[0]
        assert len(built_ops) == 2

    ep_size, num_experts, t_shard, topk = 32, 256, 256, 4
    e_local = num_experts // ep_size
    hidden, inter = 8192, 4096
    seen_r2a_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _recording_r2a(x, out, *a, **kw):
        del a, kw
        seen_r2a_shapes.append((x.shape, out.shape))
        return out + x[:1].sum().astype(out.dtype) * 0

    def _recording_gmm(lhs, rhs, *a, **kw):
        del a, kw
        return jnp.zeros((lhs.shape[0], rhs.shape[-1]), dtype=lhs.dtype) + (
            lhs[:, :1].astype(lhs.dtype) * 0
        )

    with (
        patch.object(jax.lax, "ragged_all_to_all", _recording_r2a),
        patch.object(fused_moe_gmm, "gmm_wrapper", _recording_gmm),
    ):
        exp = jax.export.export(
            jax.jit(
                lambda x, w1, w2, w1s, w2s, tw, ti, eos, rk: (
                    a2a_ops.ergo_ep_all_to_all_local(
                        x,
                        w1,
                        w2,
                        w1s,
                        w2s,
                        tw,
                        ti,
                        eos,
                        rk,
                        ep_size=ep_size,
                        num_experts=num_experts,
                        topk=topk,
                        activation="relu2_no_mul",
                        expert_to_slot=tuple(range(num_experts)),
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        topk_weights_float32=True,
                        expert_output_norm_eps=1e-6,
                        recv_tier_2048=True,
                    )
                )
            ),
            platforms=["tpu"],
        )(
            jax.ShapeDtypeStruct((t_shard, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((e_local, hidden, inter), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_local, inter, hidden), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_local, hidden // 32, 1, inter), jnp.float32),
            jax.ShapeDtypeStruct((e_local, inter // 32, 1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((t_shard, topk), jnp.float32),
            jax.ShapeDtypeStruct((t_shard, topk), jnp.int32),
            jax.ShapeDtypeStruct((e_local, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, 1), jnp.int32),
        )
    assert sorted(
        {
            out_s[0]
            for x_s, out_s in seen_r2a_shapes
            if len(out_s) == 3 and x_s[0] == 1024
        }
    ) == [512, 1024, 2048, 4096, 8192, 32768]
    mlir = exp.mlir_module()
    assert "stablehlo.case" in mlir
    for cap in (512, 1024, 2048, 4096, 8192, 32768):
        assert f"tensor<{cap}x2x4096xbf16>" in mlir


def test_combine_t_chunk_256_env_default_off_prebuild_key_and_parity(monkeypatch):
    """``VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256`` defaults off, hashes, uses 1 chunk."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256 is False
    assert (
        "VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256"
        not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256"]
        is False
    )
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256", "1")
    assert envs.VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256 is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256"]
        is True
    )

    built_ops: list[tuple[str, object]] = []
    with monkeypatch.context() as mp:
        fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})

        def fake_jax_op(
            name,
            fn,
            *,
            mesh,
            input_partition_specs,
            output_partition_specs,
        ):
            del mesh, input_partition_specs, output_partition_specs
            built_ops.append((name, fn))
            return SimpleNamespace(fn=fn, register_fake=lambda _f: None)

        mp.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
        mp.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
        mp.setattr(a2a_ops, "ep_rank_order", lambda: (0, 1, 2, 3))
        mp.setattr(a2a_ops, "jax_op", fake_jax_op)
        mp.setattr(a2a_ops, "_OPS", {})
        mp.setattr(a2a_ops, "_RANK_BUFFERS", {})

        base_kw = dict(
            num_experts=16,
            topk=4,
            activation="relu2_no_mul",
            rhs_quant_dtype=None,
            topk_weights_float32=True,
            expert_output_norm_eps=1e-6,
            has_scales=False,
            device=torch.device("cpu"),
        )
        # Shared when fuse_combine_reduce=False, distinct when True.
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256", False)
        op_unfused_off = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, fuse_combine_reduce=False
        )
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256", True)
        op_unfused_on = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, fuse_combine_reduce=False
        )
        assert op_unfused_off is not None and op_unfused_on is not None
        assert op_unfused_off[0] is op_unfused_on[0]

        mp.setattr(envs, "VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256", False)
        op_fused_off = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, fuse_combine_reduce=True
        )
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256", True)
        op_fused_on = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, fuse_combine_reduce=True
        )
        assert op_fused_off is not None and op_fused_on is not None
        assert op_fused_off[0] is not op_fused_on[0]
        assert len(built_ops) == 3

    rng = np.random.default_rng(7)
    seen_t_pads: list[int] = []
    orig_run = a2a_ops._run_pallas_combine_chunk

    def _recording_run(*args, t_pad: int, **kwargs):
        seen_t_pads.append(t_pad)
        return orig_run(*args, t_pad=t_pad, **kwargs)

    for t_shard, expected_off, expected_on in [
        (256, [128, 128], [256]),
        (250, [128, 128], [256]),
    ]:
        topk, hidden = 4, 256
        n_routes = t_shard * topk
        combine_out = jnp.asarray(
            rng.standard_normal((n_routes, hidden)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        inv_perm = jnp.asarray(
            rng.permutation(n_routes).reshape((t_shard, topk)).astype(np.int32)
        )
        valid_2d = jnp.asarray(rng.random((t_shard, topk)) > 0.15)
        topk_weights = jnp.asarray(rng.random((t_shard, topk)).astype(np.float32))
        seen_t_pads.clear()

        with patch.object(a2a_ops, "_run_pallas_combine_chunk", _recording_run):
            out_128 = a2a_ops._reduce_combine_outputs(
                combine_out,
                inv_perm.reshape((-1,)),
                valid_2d,
                topk_weights,
                t_shard=t_shard,
                topk=topk,
                hidden_size=hidden,
                topk_weights_float32=True,
                out_dtype=jnp.float32,
                fuse_combine_reduce=True,
                combine_t_chunk_256=False,
            )
            assert seen_t_pads == expected_off
            seen_t_pads.clear()
            out_256 = a2a_ops._reduce_combine_outputs(
                combine_out,
                inv_perm.reshape((-1,)),
                valid_2d,
                topk_weights,
                t_shard=t_shard,
                topk=topk,
                hidden_size=hidden,
                topk_weights_float32=True,
                out_dtype=jnp.float32,
                fuse_combine_reduce=True,
                combine_t_chunk_256=True,
            )
            assert seen_t_pads == expected_on

        np.testing.assert_array_equal(np.asarray(out_128), np.asarray(out_256))


def test_combine_fast_env_default_off_prebuild_key_and_parity(monkeypatch):
    """``VLLM_TPU_ERGO_EP_COMBINE_FAST`` defaults off, hashes, and preserves parity."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_COMBINE_FAST", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_COMBINE_FAST is False
    assert "VLLM_TPU_ERGO_EP_COMBINE_FAST" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_COMBINE_FAST"]
        is False
    )
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_COMBINE_FAST", "1")
    assert envs.VLLM_TPU_ERGO_EP_COMBINE_FAST is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_COMBINE_FAST"] is True
    )

    built_ops: list[tuple[str, object]] = []
    with monkeypatch.context() as mp:
        fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})

        def fake_jax_op(
            name,
            fn,
            *,
            mesh,
            input_partition_specs,
            output_partition_specs,
        ):
            del mesh, input_partition_specs, output_partition_specs
            built_ops.append((name, fn))
            return SimpleNamespace(fn=fn, register_fake=lambda _f: None)

        mp.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
        mp.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
        mp.setattr(a2a_ops, "ep_rank_order", lambda: (0, 1, 2, 3))
        mp.setattr(a2a_ops, "jax_op", fake_jax_op)
        mp.setattr(a2a_ops, "_OPS", {})
        mp.setattr(a2a_ops, "_RANK_BUFFERS", {})

        base_kw = dict(
            num_experts=16,
            topk=4,
            activation="relu2_no_mul",
            rhs_quant_dtype=None,
            topk_weights_float32=True,
            expert_output_norm_eps=1e-6,
            has_scales=False,
            device=torch.device("cpu"),
        )
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_COMBINE_FAST", False)
        op_unfused_off = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, fuse_combine_reduce=False
        )
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_COMBINE_FAST", True)
        op_unfused_on = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, fuse_combine_reduce=False
        )
        assert op_unfused_off is not None and op_unfused_on is not None
        assert op_unfused_off[0] is op_unfused_on[0]

        mp.setattr(envs, "VLLM_TPU_ERGO_EP_COMBINE_FAST", False)
        op_fused_off = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, fuse_combine_reduce=True
        )
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_COMBINE_FAST", True)
        op_fused_on = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, fuse_combine_reduce=True
        )
        assert op_fused_off is not None and op_fused_on is not None
        assert op_fused_off[0] is not op_fused_on[0]
        assert len(built_ops) == 3

    fake_v7x_info = SimpleNamespace(vmem_capacity_bytes=64 * 1024 * 1024)
    assert a2a_ops._select_combine_fast_tiles(
        t_pad=256,
        r_pad=2048,
        minor_cols=3072,
        n_sel=3,
        out_dtype=jnp.bfloat16,
        tpu_info=fake_v7x_info,
    ) == (2048, 1536)
    assert a2a_ops._select_combine_fast_tiles(
        t_pad=256,
        r_pad=2048,
        minor_cols=8192,
        n_sel=3,
        out_dtype=jnp.bfloat16,
        tpu_info=fake_v7x_info,
    ) == (2048, 2048)
    assert a2a_ops._select_combine_fast_tiles(
        t_pad=256,
        r_pad=2048,
        minor_cols=4096,
        n_sel=3,
        out_dtype=jnp.float32,
        tpu_info=fake_v7x_info,
        is_split_3d=True,
    ) == (2048, 1024)
    # Single-selector 3-D combine keeps (2048, 2048) for n_r=1 (mb=2048) and
    # t_pad=128, but trims n_r>1 at t_pad=256 (mb=4096) to avoid scoped VMEM OOM.
    assert a2a_ops._select_combine_fast_tiles(
        t_pad=256,
        r_pad=2048,
        minor_cols=4096,
        n_sel=1,
        out_dtype=jnp.dtype(jnp.float32),
        tpu_info=fake_v7x_info,
        is_split_3d=True,
    ) == (2048, 2048)
    assert a2a_ops._select_combine_fast_tiles(
        t_pad=256,
        r_pad=4096,
        minor_cols=4096,
        n_sel=1,
        out_dtype=jnp.dtype(jnp.float32),
        tpu_info=fake_v7x_info,
        is_split_3d=True,
    ) == (2048, 1024)
    assert a2a_ops._select_combine_fast_tiles(
        t_pad=128,
        r_pad=4096,
        minor_cols=4096,
        n_sel=1,
        out_dtype=jnp.dtype(jnp.float32),
        tpu_info=fake_v7x_info,
        is_split_3d=True,
    ) == (2048, 2048)

    rng = np.random.default_rng(17)
    for t_shard, topk, hidden, is_3d, w_f32, out_dt in [
        (250, 4, 256, False, True, jnp.bfloat16),
        (256, 8, 256, False, True, jnp.float32),
        (256, 12, 256, False, False, jnp.float32),
        (16, 4, 512, True, True, jnp.bfloat16),
        (16, 4, 512, True, True, jnp.float32),
        (256, 12, 256, True, True, jnp.float32),
    ]:
        n_routes = t_shard * topk
        inv_perm = rng.permutation(n_routes).reshape((t_shard, topk)).astype(np.int32)
        valid_np = rng.random((t_shard, topk)) > 0.2
        c_shape = (n_routes, 2, hidden // 2) if is_3d else (n_routes, hidden)
        c_np = rng.standard_normal(c_shape).astype(np.float32)
        # Inject NaNs into invalid routed slots to verify VMEM masking holds.
        invalid_slots = inv_perm[~valid_np]
        if is_3d:
            c_np[invalid_slots, :, :] = np.nan
        else:
            c_np[invalid_slots, :] = np.nan
        combine_out = jnp.asarray(c_np, dtype=jnp.bfloat16)
        valid_2d = jnp.asarray(valid_np)
        topk_weights = jnp.asarray(rng.random((t_shard, topk)).astype(np.float32))

        out_base = a2a_ops._reduce_combine_outputs(
            combine_out,
            jnp.asarray(inv_perm.reshape((-1,))),
            valid_2d,
            topk_weights,
            t_shard=t_shard,
            topk=topk,
            hidden_size=hidden,
            topk_weights_float32=w_f32,
            out_dtype=out_dt,
            fuse_combine_reduce=True,
            combine_t_chunk_256=True,
            combine_fast=False,
        )
        out_fast = a2a_ops._reduce_combine_outputs(
            combine_out,
            jnp.asarray(inv_perm.reshape((-1,))),
            valid_2d,
            topk_weights,
            t_shard=t_shard,
            topk=topk,
            hidden_size=hidden,
            topk_weights_float32=w_f32,
            out_dtype=out_dt,
            fuse_combine_reduce=True,
            combine_t_chunk_256=True,
            combine_fast=True,
        )
        base_np = np.asarray(out_base, dtype=np.float32)
        fast_np = np.asarray(out_fast, dtype=np.float32)
        assert np.all(np.isfinite(fast_np))
        atol = 1e-2 if out_dt == jnp.bfloat16 else 1e-5
        np.testing.assert_allclose(fast_np, base_np, atol=atol, rtol=atol)


@pytest.mark.parametrize("chunk_rows", [5, 8])
def test_jax_shard_map_tiered_and_chunked_gather_parity(monkeypatch, chunk_rows: int):
    """Tiered ``lax.switch`` + non-divisible chunked gather/reduce matches ref."""
    monkeypatch.setattr(a2a_ops, "_RAGGED_A2A_CHUNK_COLS", 16)
    monkeypatch.setattr(a2a_ops, "_PREFIX_MIN_ROWS", 16)
    monkeypatch.setattr(a2a_ops, "_PREFIX_TILE_M", 8)
    monkeypatch.setattr(a2a_ops, "_MID_GMM_MAX_ROWS", 16)
    monkeypatch.setattr(a2a_ops, "_RECV_CAPACITY_TIERS", (12, 24))
    # chunk_rows=5 -> n_routes=12 (5+5+2); chunk_rows=8 -> chunk_tok=2 (2+1 tokens).
    monkeypatch.setattr(a2a_ops, "_GATHER_CHUNK_ROWS", chunk_rows)
    _run_jax_shard_map_case(
        ep=4, num_experts=16, t_shard=3, topk=4, mesh_order=(2, 0, 3, 1), use_mxfp4=True
    )


@pytest.mark.parametrize(
    ("tp", "dp", "tp_rank", "tokens", "num_valid"),
    [(1, 2, 0, 6, 2), (2, 1, 0, 8, 3), (2, 1, 0, 7, 3), (2, 1, 1, 7, 5)],
)
@torch.inference_mode()
def test_ergo_moe_token_padding_mask_clears_padded_routes(
    monkeypatch, tp: int, dp: int, tp_rank: int, tokens: int, num_valid: int
):
    """Active ``TokenPaddingState`` masks padded rows before EP A2A dispatch."""
    from vllm_torchtpu.layers.adapter import token_padding

    hidden = 32
    config = _tiny_config(
        hidden_size=hidden,
        moe_intermediate_size=32,
        shared_intermediate_size=24,
        num_experts=8,
        num_experts_per_tok=2,
    )
    tensors = _moe_checkpoint(
        config, torch.bfloat16, seed=911 + tp + dp, quantization=None
    )
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", True)
    moe, tp_group, _ = _make_rank_moe(
        monkeypatch,
        config,
        tensors,
        tp=tp,
        dp=dp,
        tp_rank=tp_rank,
        dp_rank=0,
        quantization=None,
    )
    x = torch.randn(
        tokens, hidden, generator=torch.Generator().manual_seed(912)
    ).bfloat16()
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _capture_a2a(x_shard, weights, ids):
        seen.append((weights.clone(), ids.clone()))
        return torch.zeros_like(x_shard)

    monkeypatch.setattr(moe, "_cpu_ep_all_to_all", _capture_a2a)
    monkeypatch.setattr(moe_module, "tensor_model_parallel_all_reduce", lambda v: v)
    tp_group.all_gather = lambda val, dim: val.repeat(tp, 1)

    state = token_padding.TokenPaddingState.create(16, torch.device("cpu"))
    state.update(num_valid, tokens)
    token_padding.set_padding_state(state)
    try:
        moe(x)
    finally:
        token_padding.set_padding_state(None)

    assert len(seen) == 1
    w_seen, ids_seen = seen[0]
    t_shard = (tokens + tp - 1) // tp
    for row in range(t_shard):
        global_idx = tp_rank * t_shard + row
        if global_idx < num_valid:
            assert (ids_seen[row] >= 0).all()
            assert (w_seen[row] > 0).all()
        else:
            assert (ids_seen[row] == -1).all()
            assert (w_seen[row] == 0).all()


def test_cpu_ep_all_to_all_gloo_multiprocessing(tmp_path):
    """Real multi-process ``dist.all_to_all_single`` parity over Gloo at EP=2."""
    store_file = str(tmp_path / "gloo_init")
    config = _tiny_config(
        shared_intermediate_size=24, num_experts=8, num_experts_per_tok=2
    )
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=77, quantization=None)
    x = torch.randn(
        2, 5, config.hidden_size, generator=torch.Generator().manual_seed(78)
    ).bfloat16()

    single_holder = torch.nn.Module()
    with patch.dict(os.environ, {"VLLM_TPU_ERGO_EP_ALL_TO_ALL": "0"}):
        from vllm.distributed import parallel_state

        tp_g = SimpleNamespace(world_size=1, rank_in_group=0)
        dp_g = SimpleNamespace(world_size=1, rank_in_group=0)
        with (
            patch.object(parallel_state, "_TP", tp_g),
            patch.object(moe_module, "get_tensor_model_parallel_world_size", lambda: 1),
            patch.object(moe_module, "get_tensor_model_parallel_rank", lambda: 0),
            patch.object(moe_module, "get_dp_group", lambda: dp_g),
        ):
            single = _build(
                moe_module.ErgoMoE,
                torch.bfloat16,
                config,
                torch.bfloat16,
                "layers.1.feed_forward",
                use_ep=False,
            )
            single_holder.layer = torch.nn.Module()
            single_holder.layer.feed_forward = single
            _load_moe(single_holder, tensors)
            expected = single(x.flatten(0, 1)).reshape(2, 5, config.hidden_size)

    out_q = torch.multiprocessing.get_context("spawn").Queue()
    ctx = torch.multiprocessing.spawn(
        _gloo_worker,
        args=(store_file, config, tensors, x, out_q),
        nprocs=2,
        join=False,
    )
    results = dict([out_q.get(), out_q.get()])
    assert ctx is not None
    while not ctx.join():
        pass
    for r in range(2):
        torch.testing.assert_close(
            torch.tensor(results[r], dtype=expected.dtype),
            expected[r],
            rtol=0,
            atol=2**-4,
        )


def _gloo_worker(rank: int, store_file: str, config, tensors, x, out_q):
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import ep_mesh

    os.environ["VLLM_TPU_ERGO_EP_ALL_TO_ALL"] = "1"
    dist.init_process_group(
        "gloo", init_method=f"file://{store_file}", rank=rank, world_size=2
    )
    try:
        ep_pg = SimpleNamespace(world_size=2, ranks=[0, 1], cpu_group=dist.group.WORLD)
        tp_pg = SimpleNamespace(world_size=1, rank_in_group=0)
        dp_pg = SimpleNamespace(
            world_size=2, rank_in_group=rank, cpu_group=dist.group.WORLD
        )
        with (
            patch.object(parallel_state, "_TP", tp_pg),
            patch.object(moe_module, "get_tensor_model_parallel_world_size", lambda: 1),
            patch.object(moe_module, "get_tensor_model_parallel_rank", lambda: 0),
            patch.object(moe_module, "get_dp_group", lambda: dp_pg),
            patch.object(ep_mesh, "get_ep_group", lambda: ep_pg),
        ):
            moe = _build(
                moe_module.ErgoMoE,
                torch.bfloat16,
                config,
                torch.bfloat16,
                "layers.1.feed_forward",
                use_ep=True,
            )
            holder = torch.nn.Module()
            holder.layer = torch.nn.Module()
            holder.layer.feed_forward = moe
            _load_moe(holder, tensors)
            out = moe(x[rank])
            out_q.put((rank, out.cpu().float().tolist()))
    finally:
        dist.destroy_process_group()


def test_a2a_sequence_parallel_matches_tp1_with_padding(monkeypatch):
    """A2A SP skips MoE all-gather and respects TokenPaddingState."""
    from tests.tp_collective_test_utils import TPCollectiveMock
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel, token_padding

    monkeypatch.setenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", "1")
    tp, dp = 2, 1
    tokens, num_valid = 8, 5
    t_shard = tokens // tp
    config = _tiny_config(
        shared_intermediate_size=24, num_experts=8, num_experts_per_tok=2
    )
    hidden = config.hidden_size
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=913, quantization=None)
    x = torch.randn(
        tokens, hidden, generator=torch.Generator().manual_seed(914)
    ).bfloat16()

    single, _, _ = _make_rank_moe(
        monkeypatch,
        config,
        tensors,
        tp=1,
        dp=1,
        tp_rank=0,
        dp_rank=0,
        quantization=None,
    )
    state = token_padding.TokenPaddingState.create(tokens, torch.device("cpu"))
    state.update(num_valid, tokens)
    expected = single(x)
    # Routed output is zeroed on padded rows (>= num_valid); shared expert still runs.
    expected[num_valid:] = single.shared_expert(x[num_valid:])

    rank_moes = [
        _make_rank_moe(
            monkeypatch,
            config,
            tensors,
            tp=tp,
            dp=dp,
            tp_rank=r,
            dp_rank=0,
            quantization=None,
        )
        for r in range(tp)
    ]

    mock = TPCollectiveMock(tp)
    monkeypatch.setattr(moe_module, "tensor_model_parallel_all_reduce", mock.all_reduce)
    monkeypatch.setattr(
        moe_module, "tensor_model_parallel_reduce_scatter", mock.reduce_scatter
    )
    monkeypatch.setattr(
        dense_sequence_parallel, "tensor_model_parallel_all_gather", mock.all_gather
    )

    a2a_barrier = threading.Barrier(tp)
    shared_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [
        None
    ] * tp
    seen: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * tp

    for rank, (moe, tp_group, _dp_group) in enumerate(rank_moes):
        tp_group.all_gather = lambda *_a, **_k: pytest.fail(
            "SP A2A must not call MoE all_gather"
        )

        def fake_a2a(
            x_shard,
            weights,
            ids,
            *,
            r=rank,
            moe_ref=moe,
        ):
            seen[r] = (weights.clone(), ids.clone())
            shared_inputs[r] = (x_shard.clone(), weights.clone(), ids.clone())
            a2a_barrier.wait(timeout=10.0)
            all_x = torch.cat(
                [s[0] for s in shared_inputs],
                dim=0,  # type: ignore[index]
            )
            all_w = torch.cat(
                [s[1] for s in shared_inputs],
                dim=0,  # type: ignore[index]
            )
            all_ids = torch.cat(
                [s[2] for s in shared_inputs],
                dim=0,  # type: ignore[index]
            )
            rows = moe_ref.experts(all_x, all_w, all_ids)
            normed = moe_ref.expert_output_norm(rows, all_ids)
            local_full = (normed.float() * all_w.unsqueeze(-1)).sum(dim=1)
            a2a_barrier.wait(timeout=10.0)
            return local_full.to(x_shard.dtype)

        monkeypatch.setattr(moe, "_cpu_ep_all_to_all", fake_a2a)

    # Combine per-rank routed partials after barrier via shared sum; run each rank's
    # SP shard and verify padded mask + collective counts cleanly.
    routed_lock = threading.Lock()
    routed_total = torch.zeros(tokens, hidden, dtype=torch.float32)

    for rank, (moe, _tp_group, _dp_group) in enumerate(rank_moes):
        orig_fake = moe._cpu_ep_all_to_all

        def combined_a2a(x_shard, weights, ids, *, r=rank, fn=orig_fake):
            part = fn(x_shard, weights, ids)
            with routed_lock:
                routed_total.add_(part.float())
            a2a_barrier.wait(timeout=10.0)
            out_slice = routed_total[r * t_shard : (r + 1) * t_shard].to(x_shard.dtype)
            a2a_barrier.wait(timeout=10.0)
            return out_slice

        monkeypatch.setattr(moe, "_cpu_ep_all_to_all", combined_a2a)

    outputs: list[torch.Tensor | None] = [None] * tp
    errors: list[Exception | None] = [None] * tp

    def worker(rank: int) -> None:
        try:
            mock.rank.value = rank
            moe, _tp_g, _ = rank_moes[rank]
            shard = x[rank * t_shard : (rank + 1) * t_shard]
            outputs[rank] = moe(shard, sequence_parallel=True, num_tokens=tokens)
        except Exception as exc:
            errors[rank] = exc
            mock.barrier.abort()
            a2a_barrier.abort()

    token_padding.set_padding_state(state)
    try:
        threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)
            assert not thread.is_alive()
    finally:
        token_padding.set_padding_state(None)

    if any(errors):
        raise next(e for e in errors if e is not None)

    assert mock.calls == {"all_reduce": 0, "all_gather": 1, "reduce_scatter": 1}
    for rank in range(tp):
        torch.testing.assert_close(
            outputs[rank],
            expected[rank * t_shard : (rank + 1) * t_shard],
            rtol=0,
            atol=2**-4,
        )
        w_seen, ids_seen = seen[rank]  # type: ignore[misc]
        for row in range(t_shard):
            global_idx = rank * t_shard + row
            if global_idx < num_valid:
                assert (ids_seen[row] >= 0).all()
                assert (w_seen[row] > 0).all()
            else:
                assert (ids_seen[row] == -1).all()
                assert (w_seen[row] == 0).all()


def test_a2a_sequence_parallel_trace_signatures_match(monkeypatch):
    """A2A ErgoMoE shares one graph signature across SP and non-SP buckets."""
    from vllm_torchtpu.compilation import graph_fingerprint, shape_variants
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel, token_padding

    tp = 2
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", "1")
    monkeypatch.setattr(dense_sequence_parallel, "MIN_TOKENS_PER_RANK", 4)
    config = _tiny_config(
        shared_intermediate_size=24, num_experts=8, num_experts_per_tok=2
    )
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=915, quantization=None)
    state = token_padding.TokenPaddingState.create(16, torch.device("cpu"))
    state.update(4, 16)
    token_padding.set_padding_state(state)

    class _Wrapper(torch.nn.Module):
        def __init__(self, rank: int):
            super().__init__()
            moe, tp_group, _ = _make_rank_moe(
                monkeypatch,
                config,
                tensors,
                tp=tp,
                dp=1,
                tp_rank=rank,
                dp_rank=0,
                quantization=None,
            )
            tp_group.all_gather = lambda val, dim=0: val.repeat(tp, 1)
            moe._cpu_ep_all_to_all = lambda x_shard, _w, _i: x_shard.clone()
            self.moe = moe
            self.tp_size = tp
            self.register_buffer(
                "_tp_rank_buf",
                torch.tensor([rank], dtype=torch.int32),
                persistent=False,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            num_tokens = x.shape[0]
            sp = dense_sequence_parallel.use_sequence_parallel(num_tokens, self.tp_size)
            tp_rank = self._tp_rank_buf
            x_in = (
                dense_sequence_parallel.slice_token_shard(
                    x, num_tokens, tp_rank, self.tp_size
                )
                if sp
                else dense_sequence_parallel.replicated_tokens(x, num_tokens, tp_rank)
            )
            out = self.moe(x_in, sequence_parallel=sp, num_tokens=num_tokens)
            return (
                dense_sequence_parallel.all_gather_tokens(out, num_tokens)
                if sp
                else out
            )

    monkeypatch.setattr(moe_module, "tensor_model_parallel_all_reduce", lambda v: v)
    monkeypatch.setattr(
        moe_module,
        "tensor_model_parallel_reduce_scatter",
        lambda v, dim=0: v.narrow(dim, 0, v.shape[dim] // tp),
    )
    monkeypatch.setattr(
        dense_sequence_parallel,
        "tensor_model_parallel_all_gather",
        lambda v, dim=0: v.repeat(tp, 1),
    )

    def trace_rank(rank: int):
        signatures: list[tuple[object, ...]] = []
        fingerprints: list[str | None] = []
        mod = _Wrapper(rank)

        def capture_backend(gm: torch.fx.GraphModule, _example_inputs: object):
            signatures.append(shape_variants.graph_signature(gm))
            fingerprints.append(graph_fingerprint._graph_fingerprint(gm))
            return lambda *_args: torch.zeros(
                1, config.hidden_size, dtype=torch.bfloat16
            )

        with shape_variants.warmup():
            for num_tokens in (4, 8, 10):
                torch._dynamo.reset()
                compiled = torch.compile(mod, backend=capture_backend, fullgraph=True)
                x = torch.zeros(num_tokens, config.hidden_size, dtype=torch.bfloat16)
                torch._dynamo.mark_dynamic(x, 0)
                compiled(x)
        return signatures, fingerprints

    try:
        signatures, fingerprints = trace_rank(0)
        assert len(signatures) == 3
        assert signatures[0] == signatures[1] == signatures[2]
        assert all(fp is not None for fp in fingerprints)
        assert trace_rank(1) == (signatures, fingerprints)
    finally:
        token_padding.set_padding_state(None)


def test_fuse_output_norm_env_default_off_and_hashed(monkeypatch):
    """``VLLM_TPU_ERGO_EP_FUSE_OUTPUT_NORM`` is default-off and compile-hashed."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_FUSE_OUTPUT_NORM", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_FUSE_OUTPUT_NORM is False
    assert (
        "VLLM_TPU_ERGO_EP_FUSE_OUTPUT_NORM" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_FUSE_OUTPUT_NORM"]
        is False
    )
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_FUSE_OUTPUT_NORM", "1")
    assert envs.VLLM_TPU_ERGO_EP_FUSE_OUTPUT_NORM is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_FUSE_OUTPUT_NORM"]
        is True
    )


def test_prebuild_ergo_ep_all_to_all_keys_fuse_output_norm_flag(monkeypatch):
    """``prebuild_ergo_ep_all_to_all`` reads env default and caches by norm flag."""
    fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})
    built_ops: list[tuple[str, object]] = []

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        del mesh, input_partition_specs, output_partition_specs
        built_ops.append((name, fn))

        class _FakeOp:
            def register_fake(self, _fake_fn):
                return None

        return _FakeOp()

    monkeypatch.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
    monkeypatch.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(a2a_ops, "ep_rank_order", lambda: (0, 1, 2, 3))
    monkeypatch.setattr(a2a_ops, "jax_op", fake_jax_op)
    monkeypatch.setattr(a2a_ops, "_OPS", {})
    monkeypatch.setattr(a2a_ops, "_RANK_BUFFERS", {})

    kw = dict(
        num_experts=16,
        topk=4,
        activation="relu2_no_mul",
        rhs_quant_dtype=None,
        topk_weights_float32=True,
        expert_output_norm_eps=1e-6,
        has_scales=False,
        device=torch.device("cpu"),
    )

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_FUSE_OUTPUT_NORM", False)
    built_off = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    built_off_again = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    assert built_off is not None and built_off_again is not None
    assert built_off[0] is built_off_again[0]
    assert len(built_ops) == 1

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_FUSE_OUTPUT_NORM", True)
    built_on = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    assert built_on is not None
    assert built_on[0] is not built_off[0]
    assert len(built_ops) == 2


def _assert_bf16_max_ulp(
    actual: jax.Array, desired: jax.Array, max_ulp: int = 1
) -> None:
    """Assert finite ``bfloat16`` parity within ``max_ulp`` ULPs."""
    actual_bf16 = np.asarray(actual.astype(jnp.bfloat16))
    desired_bf16 = np.asarray(desired.astype(jnp.bfloat16))
    assert np.all(np.isfinite(actual_bf16.astype(np.float32)))
    actual_u16 = actual_bf16.view(np.uint16).astype(np.int32)
    desired_u16 = desired_bf16.view(np.uint16).astype(np.int32)
    assert int(np.max(np.abs(actual_u16 - desired_u16))) <= max_ulp


@pytest.mark.parametrize("valid_count", [0, 1, 128, 130, 513])
@pytest.mark.parametrize("e_local", [1, 8, 9])
@pytest.mark.parametrize("split_combine", [True, False], ids=["3d", "2d"])
def test_pallas_output_norm_matches_reference_and_suppresses_nans(
    valid_count: int, e_local: int, split_combine: bool
):
    """Fused Pallas norm matches FP32 reference within <=1 bf16 ULP across 3D/2D."""
    m_rows, cols = 1024, 256
    chunk_cols = 128 if split_combine else 256
    rng = np.random.default_rng(7000 + valid_count + e_local * 31 + int(split_combine))
    raw = jnp.asarray(
        rng.normal(0.0, 1.0, size=(m_rows, cols)).astype(np.float32)
    ).astype(jnp.bfloat16)
    poisoned = jnp.where(jnp.arange(m_rows)[:, None] < valid_count, raw, jnp.nan)

    counts = np.zeros((e_local,), dtype=np.int32)
    if valid_count > 0:
        base, rem = divmod(valid_count, e_local)
        counts[:] = base
        counts[:rem] += 1
    group_sizes = jnp.asarray(counts, dtype=np.int32)
    scale = jnp.asarray(
        (1.0 + 0.1 * rng.normal(size=(e_local, cols))).astype(np.float32)
    )

    out = jax.jit(
        lambda r, gs, s: a2a_ops._apply_expert_output_norm(
            r,
            gs,
            s,
            eps=1e-6,
            out_dtype=jnp.bfloat16,
            combine_chunk_cols=chunk_cols,
            fuse_output_norm=True,
        )
    )(poisoned, group_sizes, scale)
    expected_shape = (m_rows, 2, cols // 2) if split_combine else (m_rows, cols)
    assert out.shape == expected_shape

    flat_out = out.reshape((m_rows, cols))
    if valid_count > 0:
        ends = jnp.cumsum(group_sizes, dtype=jnp.int32) if e_local > 1 else None
        norm_ref = a2a_ops._norm_prefix_rows(
            raw,
            0,
            jnp.int32(valid_count),
            ends,
            scale,
            e_local,
            eps=1e-6,
            out_dtype=jnp.bfloat16,
        )
        _assert_bf16_max_ulp(flat_out[:valid_count], norm_ref[:valid_count], max_ulp=1)
    tile_m = a2a_ops._OUTPUT_NORM_TILE_M
    active_tiles_end = ((valid_count + tile_m - 1) // tile_m) * tile_m
    if active_tiles_end > valid_count:
        tail = np.asarray(flat_out[valid_count:active_tiles_end].astype(jnp.float32))
        assert np.all(tail == 0.0)


@pytest.mark.parametrize(
    "counts",
    [
        [0, 2, 0, 3, 0, 2, 0, 1, 0],
        [30, 5, 0, 20, 1, 0, 0, 40, 0],
    ],
    ids=["dense_empty_experts", "tile_and_sublane_straddle"],
)
def test_pallas_output_norm_boundary_empty_experts_and_8k_cols(counts: list[int]):
    """Boundary 8-row sublane blocks, empty experts, and 8192-col chunking match ref."""
    m_rows, cols = 128, 8192
    e_local = len(counts)
    valid_count = sum(counts)
    rng = np.random.default_rng(9100 + valid_count)
    raw = jnp.asarray(
        rng.normal(0.0, 1.0, size=(m_rows, cols)).astype(np.float32)
    ).astype(jnp.bfloat16)
    poisoned = jnp.where(jnp.arange(m_rows)[:, None] < valid_count, raw, jnp.nan)
    group_sizes = jnp.asarray(counts, dtype=np.int32)
    scale = jnp.asarray(
        (1.0 + 0.1 * rng.normal(size=(e_local, cols))).astype(np.float32)
    )

    out = jax.jit(
        lambda r, gs, s: a2a_ops._apply_expert_output_norm(
            r,
            gs,
            s,
            eps=1e-6,
            out_dtype=jnp.bfloat16,
            combine_chunk_cols=4096,
            fuse_output_norm=True,
        )
    )(poisoned, group_sizes, scale)
    assert out.shape == (m_rows, 2, cols // 2)
    flat_out = out.reshape((m_rows, cols))
    ends = jnp.cumsum(group_sizes, dtype=jnp.int32)
    norm_ref = a2a_ops._norm_prefix_rows(
        raw,
        0,
        jnp.int32(valid_count),
        ends,
        scale,
        e_local,
        eps=1e-6,
        out_dtype=jnp.bfloat16,
    )
    _assert_bf16_max_ulp(flat_out[:valid_count], norm_ref[:valid_count], max_ulp=1)
    tile_m = a2a_ops._OUTPUT_NORM_TILE_M
    active_tiles_end = ((valid_count + tile_m - 1) // tile_m) * tile_m
    if active_tiles_end > valid_count:
        tail = np.asarray(flat_out[valid_count:active_tiles_end].astype(jnp.float32))
        assert np.all(tail == 0.0)


def test_pallas_output_norm_tpu_export_eliminates_hbm_gathers_and_dus():
    """Fused Pallas norm emits a single ``tpu_custom_call`` without gathers or DUS."""
    abstract_mesh = jax.sharding.AbstractMesh(
        (),
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(abstract_mesh):
        exp_norm = jax.export.export(
            jax.jit(
                lambda r, gs, s: a2a_ops._apply_expert_output_norm(
                    r,
                    gs,
                    s,
                    eps=1e-6,
                    out_dtype=jnp.bfloat16,
                    fuse_output_norm=True,
                )
            ),
            platforms=["tpu"],
        )(
            jax.ShapeDtypeStruct((4096, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((9,), jnp.int32),
            jax.ShapeDtypeStruct((9, 8192), jnp.float32),
        )
    mlir = exp_norm.mlir_module()
    assert "tpu_custom_call" in mlir
    assert "tensor<4096x2x4096xbf16>" in mlir
    assert "stablehlo.while" not in mlir
    assert "stablehlo.gather" not in mlir
    assert "stablehlo.dynamic_update_slice" not in mlir


def test_fuse_dispatch_gather_env_default_off_and_hashed(monkeypatch):
    """``VLLM_TPU_ERGO_EP_FUSE_DISPATCH_GATHER`` is default-off and compile-hashed."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_FUSE_DISPATCH_GATHER", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_FUSE_DISPATCH_GATHER is False
    assert (
        "VLLM_TPU_ERGO_EP_FUSE_DISPATCH_GATHER"
        not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_FUSE_DISPATCH_GATHER"]
        is False
    )
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_FUSE_DISPATCH_GATHER", "1")
    assert envs.VLLM_TPU_ERGO_EP_FUSE_DISPATCH_GATHER is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_FUSE_DISPATCH_GATHER"]
        is True
    )


def test_prebuild_ergo_ep_all_to_all_keys_fuse_dispatch_gather_flag(monkeypatch):
    """``prebuild_ergo_ep_all_to_all`` reads env default and keys dispatch flag."""
    fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})
    built_ops: list[tuple[str, object]] = []

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        del mesh, input_partition_specs, output_partition_specs
        built_ops.append((name, fn))

        class _FakeOp:
            def register_fake(self, _fake_fn):
                return None

        return _FakeOp()

    monkeypatch.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
    monkeypatch.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(a2a_ops, "ep_rank_order", lambda: (0, 1, 2, 3))
    monkeypatch.setattr(a2a_ops, "jax_op", fake_jax_op)
    monkeypatch.setattr(a2a_ops, "_OPS", {})
    monkeypatch.setattr(a2a_ops, "_RANK_BUFFERS", {})

    kw = dict(
        num_experts=16,
        topk=4,
        activation="relu2_no_mul",
        rhs_quant_dtype=None,
        topk_weights_float32=True,
        expert_output_norm_eps=1e-6,
        has_scales=False,
        device=torch.device("cpu"),
    )

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_FUSE_DISPATCH_GATHER", False)
    built_off = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    built_off_again = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    assert built_off is not None and built_off_again is not None
    assert built_off[0] is built_off_again[0]
    assert len(built_ops) == 1

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_FUSE_DISPATCH_GATHER", True)
    built_on = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    assert built_on is not None
    assert built_on[0] is not built_off[0]
    assert len(built_ops) == 2


@pytest.mark.parametrize(
    ("t_shard", "topk"),
    [(16, 8), (64, 8), (128, 8), (256, 4)],
    ids=["t16_k8", "t64_k8", "t128_k8", "t256_k4"],
)
@pytest.mark.parametrize("split_dispatch", [True, False], ids=["3d", "2d"])
def test_pallas_dispatch_gather_matches_reference_and_suppresses_nans(
    t_shard: int, topk: int, split_dispatch: bool
):
    """Pallas dispatch gather matches stock bit-for-bit and isolates NaNs."""
    cols = 256
    n_routes = t_shard * topk
    rng = np.random.default_rng(8000 + t_shard * 17 + topk + int(split_dispatch))
    x_raw = jnp.asarray(
        rng.normal(0.0, 1.0, size=(t_shard, cols)).astype(np.float32)
    ).astype(jnp.bfloat16)
    x_poison = x_raw.at[t_shard - 1].set(jnp.nan)
    tok_idx = jnp.asarray(
        rng.integers(0, t_shard - 1, size=(n_routes,), dtype=np.int32)
    )

    out = jax.jit(
        lambda x, idx: a2a_ops._prepare_dispatch_buffer(
            x, idx, split_dispatch=split_dispatch, fuse_dispatch_gather=True
        )
    )(x_poison, tok_idx)
    ref = jax.jit(
        lambda x, idx: a2a_ops._prepare_dispatch_buffer(
            x, idx, split_dispatch=split_dispatch, fuse_dispatch_gather=False
        )
    )(x_raw, tok_idx)
    assert out.shape == ref.shape
    np.testing.assert_array_equal(
        np.asarray(out.astype(jnp.float32)),
        np.asarray(ref.astype(jnp.float32)),
    )


def test_pallas_dispatch_gather_tpu_export_eliminates_hbm_gather():
    """Pallas dispatch gather emits ``tpu_custom_call`` with no ``stablehlo.gather``."""
    abstract_mesh = jax.sharding.AbstractMesh(
        (),
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(abstract_mesh):
        exp_disp = jax.export.export(
            jax.jit(
                lambda x, idx: a2a_ops._prepare_dispatch_buffer(
                    x, idx, split_dispatch=True, fuse_dispatch_gather=True
                )
            ),
            platforms=["tpu"],
        )(
            jax.ShapeDtypeStruct((128, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((1024,), jnp.int32),
        )
    mlir = exp_disp.mlir_module()
    assert "tpu_custom_call" in mlir
    assert "tensor<1024x2x4096xbf16>" in mlir
    assert "stablehlo.gather" not in mlir


def test_fuse_retile_prefix_env_default_off_and_hashed(monkeypatch):
    """``VLLM_TPU_ERGO_EP_FUSE_RETILE_PREFIX`` is default-off and compile-hashed."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_FUSE_RETILE_PREFIX", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_FUSE_RETILE_PREFIX is False
    assert (
        "VLLM_TPU_ERGO_EP_FUSE_RETILE_PREFIX"
        not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_FUSE_RETILE_PREFIX"]
        is False
    )
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_FUSE_RETILE_PREFIX", "1")
    assert envs.VLLM_TPU_ERGO_EP_FUSE_RETILE_PREFIX is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_FUSE_RETILE_PREFIX"]
        is True
    )


def test_overlap_shared_expert_env_flag_default_off_and_compile_hashed(monkeypatch):
    """``VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT`` is default-off and hashed."""
    from vllm_torchtpu.compilation import tpu_compiler

    monkeypatch.delenv("VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT is False
    assert (
        "VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT"
        not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )
    assert (
        tpu_compiler._tpu_compile_env_factors()[
            "VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT"
        ]
        is False
    )
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT", "1")
    assert envs.VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT is True
    assert (
        tpu_compiler._tpu_compile_env_factors()[
            "VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT"
        ]
        is True
    )


def test_prebuild_ergo_ep_all_to_all_keys_fuse_retile_prefix_flag(monkeypatch):
    """``prebuild_ergo_ep_all_to_all`` reads env default and keys retile flag."""
    fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})
    built_ops: list[tuple[str, object]] = []

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        del mesh, input_partition_specs, output_partition_specs
        built_ops.append((name, fn))

        class _FakeOp:
            def register_fake(self, _fake_fn):
                return None

        return _FakeOp()

    monkeypatch.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
    monkeypatch.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(a2a_ops, "ep_rank_order", lambda: (0, 1, 2, 3))
    monkeypatch.setattr(a2a_ops, "jax_op", fake_jax_op)
    monkeypatch.setattr(a2a_ops, "_OPS", {})
    monkeypatch.setattr(a2a_ops, "_RANK_BUFFERS", {})

    kw = dict(
        num_experts=16,
        topk=4,
        activation="relu2_no_mul",
        rhs_quant_dtype=None,
        topk_weights_float32=True,
        expert_output_norm_eps=1e-6,
        has_scales=False,
        device=torch.device("cpu"),
    )

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_FUSE_RETILE_PREFIX", False)
    built_off = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    built_off_again = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    assert built_off is not None and built_off_again is not None
    assert built_off[0] is built_off_again[0]
    assert len(built_ops) == 1

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_FUSE_RETILE_PREFIX", True)
    built_on = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    assert built_on is not None
    assert built_on[0] is not built_off[0]
    assert len(built_ops) == 2


@pytest.mark.parametrize(
    ("m_rows", "valid_count", "use_large_prefix_tile"),
    [
        (512, 0, False),
        (512, 65, False),
        (1024, 129, False),
        (4096, 128, False),
        (4096, 513, True),
    ],
    ids=[
        "m512_vc0",
        "m512_vc65",
        "m1024_vc129",
        "m4096_vc128_small",
        "m4096_vc513_large",
    ],
)
def test_pallas_retile_dispatch_matches_reference_and_isolates_nans(
    m_rows: int, valid_count: int, use_large_prefix_tile: bool
):
    """Pallas retile matches stock ``(m, 2, 4096) -> (m, 8192)`` bit-for-bit."""
    cols = 256
    rng = np.random.default_rng(
        9000 + m_rows + valid_count * 7 + int(use_large_prefix_tile)
    )
    raw = jnp.asarray(
        rng.normal(0.0, 1.0, size=(m_rows, 2, cols // 2)).astype(np.float32)
    ).astype(jnp.bfloat16)
    poisoned = jnp.where(jnp.arange(m_rows)[:, None, None] < valid_count, raw, jnp.nan)
    out = jax.jit(
        lambda r, vc: a2a_ops._retile_dispatch_prefix(
            r,
            vc,
            use_large_prefix_tile=use_large_prefix_tile,
            fuse_retile_prefix=True,
        )
    )(poisoned, jnp.int32(valid_count))
    assert out.shape == (m_rows, cols)
    if valid_count > 0:
        np.testing.assert_array_equal(
            np.asarray(out[:valid_count].astype(jnp.float32)),
            np.asarray(raw.reshape((m_rows, cols))[:valid_count].astype(jnp.float32)),
        )


def test_pallas_retile_dispatch_tpu_export_eliminates_while_and_dus():
    """Pallas retile emits ``tpu_custom_call`` with no ``while``, ``DUS``, or ``DS``."""
    abstract_mesh = jax.sharding.AbstractMesh(
        (),
        (),
        (),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(abstract_mesh):
        for use_large in (False, True):
            exp_retile = jax.export.export(
                jax.jit(
                    lambda r, vc, _large=use_large: a2a_ops._retile_dispatch_prefix(
                        r,
                        vc,
                        use_large_prefix_tile=_large,
                        fuse_retile_prefix=True,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((4096, 2, 4096), jnp.bfloat16),
                jax.ShapeDtypeStruct((), jnp.int32),
            )
            mlir = exp_retile.mlir_module()
            assert "tpu_custom_call" in mlir
            assert "tensor<4096x8192xbf16>" in mlir
            assert "stablehlo.while" not in mlir
            assert "stablehlo.dynamic_update_slice" not in mlir
            assert "stablehlo.dynamic_slice" not in mlir


def test_prebuild_ergo_ep_all_to_all_overlap_shared_cache_key(monkeypatch):
    """``include_shared_expert=True`` caches separately and registers 2-output op."""
    from jax.sharding import PartitionSpec

    mesh = jax.sharding.Mesh(np.array(jax.devices("cpu")[:1]), (a2a_ops.EP_AXIS_NAME,))
    built_specs: list[tuple[object, object]] = []

    def _fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        del fn, mesh
        built_specs.append((input_partition_specs, output_partition_specs))

        class _FakeOp:
            def __init__(self, op_name: str) -> None:
                self.name = op_name
                self.fake_fn = lambda *a, **kw: None

            def register_fake(self, f) -> None:
                self.fake_fn = f

        return _FakeOp(name)

    monkeypatch.setattr(a2a_ops, "_OPS", {})
    monkeypatch.setattr(a2a_ops, "_RANK_BUFFERS", {})
    monkeypatch.setattr(a2a_ops, "build_ep_mesh", lambda: mesh)
    monkeypatch.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(a2a_ops, "ep_rank_order", lambda: (0,))
    monkeypatch.setattr(a2a_ops, "jax_op", _fake_jax_op)

    kw = dict(
        num_experts=8,
        topk=2,
        activation="relu2_no_mul",
        rhs_quant_dtype=jnp.float4_e2m1fn,
        topk_weights_float32=True,
        expert_output_norm_eps=1e-6,
        has_scales=True,
        device=torch.device("cpu"),
    )
    base = a2a_ops.prebuild_ergo_ep_all_to_all(**kw, include_shared_expert=False)
    shared = a2a_ops.prebuild_ergo_ep_all_to_all(**kw, include_shared_expert=True)
    shared_again = a2a_ops.prebuild_ergo_ep_all_to_all(**kw, include_shared_expert=True)
    assert base is not None and shared is not None and shared_again is not None
    assert shared[0] is shared_again[0]
    assert shared[0] is not base[0]
    spec = PartitionSpec(a2a_ops.EP_AXIS_NAME)
    assert built_specs[0] == ((spec,) * 9, spec)
    assert built_specs[1] == ((spec,) * 12, (spec, spec))

    x_shard = torch.empty((4, 32), dtype=torch.bfloat16)
    x_full = torch.empty((8, 32), dtype=torch.bfloat16)
    fake_routed, fake_shared = shared[0].fake_fn(
        x_shard,
        *(torch.empty((1,)) for _ in range(8)),
        x_full,
        torch.empty((32, 16)),
        torch.empty((16, 32)),
    )
    assert fake_routed.shape == x_shard.shape
    assert fake_shared.shape == x_full.shape


def test_ergo_ep_all_to_all_local_overlap_shared_cpu_parity(monkeypatch):
    """Tiered CPU ``shard_map`` with shared partial matches standalone baseline."""
    monkeypatch.setattr(a2a_ops, "_MID_GMM_MAX_ROWS", 4)
    monkeypatch.setattr(a2a_ops, "_RECV_CAPACITY_TIERS", (4,))

    ep = min(4, len(jax.devices("cpu")))
    num_experts, t_shard, topk, hidden, shared_inter = ep * 4, 4, 2, 32, 24
    inter = 32
    e_local = num_experts // ep
    rng = np.random.default_rng(7712)
    x_s = jnp.asarray(rng.normal(0.0, 0.5, (ep, t_shard, hidden))).astype(jnp.bfloat16)
    w1_s = jnp.asarray(rng.normal(0.0, 0.3, (ep * e_local, hidden, inter))).astype(
        jnp.bfloat16
    )
    w2_s = jnp.asarray(rng.normal(0.0, 0.3, (ep * e_local, inter, hidden))).astype(
        jnp.bfloat16
    )
    tw_s = jnp.asarray(rng.uniform(0.1, 1.0, (ep, t_shard, topk)), dtype=jnp.float32)
    ti_s = jnp.asarray(
        rng.integers(0, num_experts, size=(ep, t_shard, topk)), dtype=jnp.int32
    )
    eos_s = jnp.asarray(
        rng.uniform(0.5, 1.5, (ep * e_local, hidden)), dtype=jnp.float32
    )
    rank_s = jnp.arange(ep, dtype=jnp.int32).reshape(ep, 1, 1)
    x_full_s = jnp.asarray(rng.normal(0.0, 0.5, (ep, t_shard * 2, hidden))).astype(
        jnp.bfloat16
    )
    sh_up_s = jnp.asarray(rng.normal(0.0, 0.2, (ep, hidden, shared_inter))).astype(
        jnp.bfloat16
    )
    sh_dn_s = jnp.asarray(rng.normal(0.0, 0.2, (ep, shared_inter, hidden))).astype(
        jnp.bfloat16
    )

    mesh = jax.sharding.Mesh(np.array(jax.devices("cpu")[:ep]), (a2a_ops.EP_AXIS_NAME,))
    spec = jax.sharding.PartitionSpec(a2a_ops.EP_AXIS_NAME)
    kw = dict(
        ep_size=ep,
        num_experts=num_experts,
        topk=topk,
        activation="relu2_no_mul",
        expert_to_slot=tuple(range(num_experts)),
        rhs_quant_dtype=None,
        topk_weights_float32=True,
        expert_output_norm_eps=1e-6,
    )
    with (
        patch.object(jax.lax, "ragged_all_to_all", _semantic_ragged_all_to_all),
        patch.object(fused_moe_gmm, "gmm_wrapper", _semantic_gmm_wrapper),
    ):
        ref_routed = jax.jit(
            jax.shard_map(
                lambda x, w1, w2, tw, ti, eos, rk: a2a_ops.ergo_ep_all_to_all_local(
                    x[0],
                    w1,
                    w2,
                    None,
                    None,
                    tw[0],
                    ti[0],
                    eos,
                    rk[0],
                    **kw,
                ),
                mesh=mesh,
                in_specs=(spec,) * 7,
                out_specs=spec,
                check_vma=False,
            )
        )(x_s, w1_s, w2_s, tw_s, ti_s, eos_s, rank_s)
        ovl_routed, ovl_shared = jax.jit(
            jax.shard_map(
                lambda x, w1, w2, tw, ti, eos, rk, xf, shu, shd: (
                    a2a_ops.ergo_ep_all_to_all_local(
                        x[0],
                        w1,
                        w2,
                        None,
                        None,
                        tw[0],
                        ti[0],
                        eos,
                        rk[0],
                        x_full=xf[0],
                        shared_up_w=shu[0],
                        shared_down_w=shd[0],
                        **kw,
                    )
                ),
                mesh=mesh,
                in_specs=(spec,) * 10,
                out_specs=(spec, spec),
                check_vma=False,
            )
        )(x_s, w1_s, w2_s, tw_s, ti_s, eos_s, rank_s, x_full_s, sh_up_s, sh_dn_s)

        with pytest.raises(ValueError, match="must all be provided together"):
            a2a_ops.ergo_ep_all_to_all_local(
                x_s[0],
                w1_s[:e_local],
                w2_s[:e_local],
                None,
                None,
                tw_s[0],
                ti_s[0],
                eos_s[:e_local],
                rank_s[0],
                x_full=x_full_s[0],
                **kw,
            )

    np.testing.assert_array_equal(
        np.asarray(ovl_routed.astype(jnp.float32)),
        np.asarray(ref_routed.astype(jnp.float32)),
    )
    full_len = t_shard * 2
    for r in range(ep):
        ref_sh = a2a_ops._shared_expert_partial(x_full_s[r], sh_up_s[r], sh_dn_s[r])
        np.testing.assert_allclose(
            np.asarray(
                ovl_shared[r * full_len : (r + 1) * full_len].astype(jnp.float32)
            ),
            np.asarray(ref_sh.astype(jnp.float32)),
            rtol=0,
            atol=1e-2,
        )


def test_incond_shared_rs_env_default_off_prebuild_key_and_fake(monkeypatch):
    """``VLLM_TPU_ERGO_EP_INCOND_SHARED_RS`` is default-off, hashed, and keyed."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_INCOND_SHARED_RS", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_INCOND_SHARED_RS is False
    assert (
        "VLLM_TPU_ERGO_EP_INCOND_SHARED_RS" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_INCOND_SHARED_RS"]
        is False
    )
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_INCOND_SHARED_RS", "1")
    assert envs.VLLM_TPU_ERGO_EP_INCOND_SHARED_RS is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_INCOND_SHARED_RS"]
        is True
    )

    assert a2a_ops.build_tp_peer_groups(4, 2, (2, 0, 3, 1)) == ((1, 3), (0, 2))
    assert a2a_ops.build_tp_peer_groups(4, 1, (2, 0, 3, 1)) == ((1, 3, 0, 2),)
    with pytest.raises(ValueError, match="tp_size"):
        a2a_ops.build_tp_peer_groups(4, 4, None)

    fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})
    built_ops: list[tuple[str, object]] = []

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        del mesh, input_partition_specs, output_partition_specs

        class _FakeOp:
            def __init__(self) -> None:
                self.fake_fn = None
                self.fn = fn

            def register_fake(self, fake_fn):
                self.fake_fn = fake_fn

        op = _FakeOp()
        built_ops.append((name, op))
        return op

    with monkeypatch.context() as mp:
        mp.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
        mp.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
        mp.setattr(a2a_ops, "ep_rank_order", lambda: (2, 0, 3, 1))
        mp.setattr(a2a_ops, "jax_op", fake_jax_op)
        mp.setattr(a2a_ops, "_OPS", {})
        mp.setattr(a2a_ops, "_RANK_BUFFERS", {})

        base_kw = dict(
            num_experts=16,
            topk=4,
            activation="relu2_no_mul",
            rhs_quant_dtype=None,
            topk_weights_float32=True,
            expert_output_norm_eps=1e-6,
            has_scales=False,
            dp_size=2,
            device=torch.device("cpu"),
        )
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_INCOND_SHARED_RS", False)
        no_sh_off = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, include_shared_expert=False
        )
        sh_off = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, include_shared_expert=True
        )
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_INCOND_SHARED_RS", True)
        no_sh_on = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, include_shared_expert=False
        )
        sh_on = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, include_shared_expert=True
        )
        assert no_sh_off is not None and no_sh_on is not None
        assert sh_off is not None and sh_on is not None
        assert no_sh_off[0] is no_sh_on[0]
        assert sh_off[0] is not sh_on[0]
        assert len(built_ops) == 3

        x_shard = torch.empty((4, 32), dtype=torch.bfloat16)
        x_full = torch.empty((8, 32), dtype=torch.bfloat16)
        fake_args = (
            x_shard,
            *(torch.empty((1,)) for _ in range(6)),
            x_full,
            torch.empty((32, 16)),
            torch.empty((16, 32)),
        )
        assert sh_off[0].fake_fn(*fake_args)[1].shape == x_full.shape
        assert sh_on[0].fake_fn(*fake_args)[1].shape == x_shard.shape


def test_moe_incond_shared_rs_skips_external_rs_on_tpu(monkeypatch):
    """On TPU, ``VLLM_TPU_ERGO_EP_INCOND_SHARED_RS`` skips external TP RS."""
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel, token_padding

    monkeypatch.setenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", "1")
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT", True)
    config = _tiny_config(
        shared_intermediate_size=24, num_experts=8, num_experts_per_tok=2
    )
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=917, quantization=None)
    moe, tp_group, _ = _make_rank_moe(
        monkeypatch,
        config,
        tensors,
        tp=2,
        dp=1,
        tp_rank=0,
        dp_rank=0,
        quantization=None,
    )
    tp_group.all_gather = lambda val, dim=0: val.repeat(2, 1)
    monkeypatch.setattr(moe_module, "tensor_model_parallel_all_reduce", lambda v: v)
    monkeypatch.setattr(
        dense_sequence_parallel,
        "all_gather_tokens",
        lambda val, _tokens: x_cpu.repeat(2, 1),
    )

    x_cpu = torch.randn(4, config.hidden_size).bfloat16()
    tpu_like = SimpleNamespace(
        shape=x_cpu.shape,
        dtype=x_cpu.dtype,
        device=SimpleNamespace(type="tpu"),
        to=lambda dt: x_cpu.to(dt),
    )
    captured_rs = []

    def _spy_rs(val, dim=0):
        captured_rs.append((val.shape, dim))
        return val.narrow(dim, 0, x_cpu.shape[0])

    monkeypatch.setattr(moe_module, "tensor_model_parallel_reduce_scatter", _spy_rs)
    monkeypatch.setattr(
        moe,
        "route",
        lambda _x: (torch.ones(4, 2), torch.zeros(4, 2, dtype=torch.int32)),
    )

    def _fake_call_op(xs, w, i, *, shared_inputs=None):
        del w, i
        assert shared_inputs is not None
        x_full, _, _ = shared_inputs
        return (
            torch.zeros(xs.shape, dtype=xs.dtype),
            torch.ones(
                xs.shape if envs.VLLM_TPU_ERGO_EP_INCOND_SHARED_RS else x_full.shape,
                dtype=xs.dtype,
            ),
        )

    monkeypatch.setattr(moe, "_call_ep_a2a_op", _fake_call_op)
    state = token_padding.TokenPaddingState.create(8, torch.device("cpu"))
    state.update(8, 8)
    token_padding.set_padding_state(state)
    try:
        monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_INCOND_SHARED_RS", False)
        moe._ep_all_to_all_forward(tpu_like, sequence_parallel=True, num_tokens=8)
        assert len(captured_rs) == 1
        assert captured_rs[0][0] == (8, config.hidden_size)

        captured_rs.clear()
        monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_INCOND_SHARED_RS", True)
        out = moe._ep_all_to_all_forward(tpu_like, sequence_parallel=True, num_tokens=8)
        assert captured_rs == []
        assert out.shape == x_cpu.shape
    finally:
        token_padding.set_padding_state(None)


def _run_incond_shared_rs_shard_map_parity(use_es2: bool) -> None:
    """Verify 4-device CPU ``shard_map`` parity for in-cond RS with permuted mesh."""
    ep, dp, tp = 4, 2, 2
    order = (2, 0, 3, 1)
    devices = jax.devices("cpu")
    if len(devices) < ep:
        flags = [
            f
            for f in os.environ.get("XLA_FLAGS", "").split()
            if not f.startswith(_DEVICE_COUNT_FLAG)
        ]
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
        py_paths = [repo_root, os.path.join(repo_root, "src")]
        if existing_pp := os.environ.get("PYTHONPATH"):
            py_paths.append(existing_pp)
        env = dict(
            os.environ,
            JAX_PLATFORMS="cpu",
            PYTHONPATH=os.pathsep.join(py_paths),
            XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}={ep}"]),
        )
        proc = subprocess.run(
            [sys.executable, __file__, "incond_rs_parity", str(int(use_es2))],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
        return

    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    num_experts, t_shard, topk, hidden, inter, sh_inter = 16, 4, 2, 256, 128, 64
    e_local = num_experts // ep
    rng = torch.Generator().manual_seed(985 + int(use_es2))
    # Build per-DP full activations so both TP ranks in each DP replica match.
    x_full_dp = (torch.randn(dp, tp * t_shard, hidden, generator=rng) / 2).bfloat16()
    scores = torch.rand(ep, t_shard, num_experts, generator=rng)
    topk_vals, topk_ids_ep = torch.topk(scores, topk, dim=-1)
    topk_w_ep = torch.softmax(topk_vals, dim=-1).bfloat16().float()
    sh_up_ep = (torch.randn(ep, hidden, sh_inter, generator=rng) / 4).bfloat16()
    sh_dn_ep = (torch.randn(ep, sh_inter, hidden, generator=rng) / 4).bfloat16()
    w1_ep = (torch.randn(ep, e_local, hidden, inter, generator=rng) / 8).bfloat16()
    w2_ep = (torch.randn(ep, e_local, inter, hidden, generator=rng) / 8).bfloat16()
    eos_ep = (1.0 + 0.1 * torch.randn(ep, e_local, hidden, generator=rng)).float()

    x_shard_m = torch.stack(
        [
            x_full_dp[ep_r // tp, (ep_r % tp) * t_shard : ((ep_r % tp) + 1) * t_shard]
            for ep_r in order
        ]
    )
    x_full_m = torch.stack([x_full_dp[ep_r // tp] for ep_r in order])
    order_idx = torch.tensor(order, dtype=torch.long)
    mesh = Mesh(np.array(devices[:ep]), (a2a_ops.EP_AXIS_NAME,))
    sharding = NamedSharding(mesh, P(a2a_ops.EP_AXIS_NAME))

    def to_sh(t: torch.Tensor, dt):
        arr = jnp.asarray(
            t.float().numpy() if t.dtype == torch.bfloat16 else t.numpy(), dtype=dt
        )
        return jax.device_put(arr, sharding)

    expert_to_slot = a2a_ops.build_expert_to_slot_map(ep, num_experts, order)
    dp_groups = a2a_ops.build_dp_peer_groups(ep, dp, order)
    tp_groups = a2a_ops.build_tp_peer_groups(ep, dp, order)
    args = (
        to_sh(x_shard_m.reshape(ep * t_shard, hidden), jnp.bfloat16),
        to_sh(w1_ep[order_idx].reshape(ep * e_local, hidden, inter), jnp.bfloat16),
        to_sh(w2_ep[order_idx].reshape(ep * e_local, inter, hidden), jnp.bfloat16),
        None,
        None,
        to_sh(topk_w_ep[order_idx].reshape(ep * t_shard, topk), jnp.float32),
        to_sh(topk_ids_ep[order_idx].reshape(ep * t_shard, topk), jnp.int32),
        to_sh(eos_ep[order_idx].reshape(ep * e_local, hidden), jnp.float32),
        jax.device_put(jnp.arange(ep, dtype=jnp.int32).reshape(ep, 1), sharding),
    )
    xf_j = to_sh(x_full_m.reshape(ep * tp * t_shard, hidden), jnp.bfloat16)
    shu_j = to_sh(sh_up_ep[order_idx].reshape(ep * hidden, sh_inter), jnp.bfloat16)
    shd_j = to_sh(sh_dn_ep[order_idx].reshape(ep * sh_inter, hidden), jnp.bfloat16)

    orig_tiers = a2a_ops._RECV_CAPACITY_TIERS
    a2a_ops._RECV_CAPACITY_TIERS = (16, 32)
    try:
        with (
            patch.object(jax.lax, "ragged_all_to_all", _semantic_ragged_all_to_all),
            patch.object(fused_moe_gmm, "gmm_wrapper", _semantic_gmm_wrapper),
        ):
            call = jax.jit(
                lambda incond, *a: a2a_ops.ergo_ep_all_to_all(
                    *a[:9],
                    mesh=mesh,
                    ep_size=ep,
                    num_experts=num_experts,
                    topk=topk,
                    activation="relu2_no_mul",
                    expert_to_slot=expert_to_slot,
                    rhs_quant_dtype=None,
                    topk_weights_float32=True,
                    expert_output_norm_eps=1e-6,
                    dp_groups=dp_groups,
                    dp_interleave_min_t_shard=2,
                    tp_groups=tp_groups if incond else None,
                    incond_shared_rs=incond,
                    fuse_combine_reduce=True,
                    combine_fast=True,
                    fuse_output_norm=True,
                    fuse_dispatch_gather=True,
                    fuse_retile_prefix=True,
                    expert_split2=use_es2,
                    expert_split2_min_t_shard=4,
                    x_full=a[9],
                    shared_up_w=a[10],
                    shared_down_w=a[11],
                ),
                static_argnums=(0,),
            )
            routed_in, shared_in = call(True, *args, xf_j, shu_j, shd_j)
            routed_off, shared_partial = call(False, *args, xf_j, shu_j, shd_j)
            ext_spec = P(a2a_ops.EP_AXIS_NAME)
            shared_ext = jax.jit(
                jax.shard_map(
                    lambda s: jax.lax.psum_scatter(
                        s,
                        axis_name=a2a_ops.EP_AXIS_NAME,
                        scatter_dimension=0,
                        tiled=True,
                        axis_index_groups=tp_groups,
                    ),
                    mesh=mesh,
                    in_specs=ext_spec,
                    out_specs=ext_spec,
                    check_vma=False,
                )
            )(shared_partial)
    finally:
        a2a_ops._RECV_CAPACITY_TIERS = orig_tiers

    assert shared_in.shape == (ep * t_shard, hidden)
    assert shared_partial.shape == (ep * tp * t_shard, hidden)
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(routed_in), dtype=np.float32),
        np.asarray(jax.device_get(routed_off), dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(shared_in), dtype=np.float32),
        np.asarray(jax.device_get(shared_ext), dtype=np.float32),
    )


@pytest.mark.parametrize("use_es2", [False, True], ids=["non_es2", "es2"])
def test_jax_shard_map_incond_shared_rs_parity(use_es2: bool):
    """In-conditional TP reduce-scatter matches external ``psum_scatter``."""
    _run_incond_shared_rs_shard_map_parity(use_es2)


def test_a2a_overlap_shared_expert_matches_default_sp(monkeypatch):
    """``VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT`` preserves exact SP outputs."""
    from tests.tp_collective_test_utils import TPCollectiveMock
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel, token_padding

    monkeypatch.setenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", "1")
    tp, dp, tokens, num_valid = 2, 1, 8, 5
    t_shard = tokens // tp
    config = _tiny_config(
        shared_intermediate_size=24, num_experts=8, num_experts_per_tok=2
    )
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=915, quantization=None)
    x = torch.randn(
        tokens, config.hidden_size, generator=torch.Generator().manual_seed(916)
    ).bfloat16()

    state = token_padding.TokenPaddingState.create(tokens, torch.device("cpu"))
    state.update(num_valid, tokens)
    rank_moes = [
        _make_rank_moe(
            monkeypatch,
            config,
            tensors,
            tp=tp,
            dp=dp,
            tp_rank=r,
            dp_rank=0,
            quantization=None,
        )[0]
        for r in range(tp)
    ]
    assert moe_module._linear_kn_weight(rank_moes[0].shared_up_proj).shape == (
        config.hidden_size,
        config.shared_intermediate_size // tp,
    )
    assert moe_module._linear_kn_weight(rank_moes[0].shared_down_proj).shape == (
        config.shared_intermediate_size // tp,
        config.hidden_size,
    )
    mock = TPCollectiveMock(tp)
    monkeypatch.setattr(moe_module, "tensor_model_parallel_all_reduce", mock.all_reduce)
    monkeypatch.setattr(
        moe_module, "tensor_model_parallel_reduce_scatter", mock.reduce_scatter
    )
    monkeypatch.setattr(
        dense_sequence_parallel, "tensor_model_parallel_all_gather", mock.all_gather
    )

    def _run(overlap: bool) -> list[torch.Tensor]:
        monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT", overlap)
        barrier = threading.Barrier(tp)
        outs: list[torch.Tensor | None] = [None] * tp

        def _worker(r: int) -> None:
            mock.rank.value = r

            def _stub_a2a(x_s, weights, ids):
                del weights, ids
                barrier.wait(timeout=5)
                return x_s * 0.25

            with patch.object(rank_moes[r], "_cpu_ep_all_to_all", _stub_a2a):
                token_padding.set_padding_state(state)
                try:
                    outs[r] = rank_moes[r](
                        x[r * t_shard : (r + 1) * t_shard],
                        sequence_parallel=True,
                        num_tokens=tokens,
                    )
                finally:
                    token_padding.set_padding_state(None)

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(tp)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
            assert not t.is_alive()
        return [o for o in outs if o is not None]

    baseline = _run(False)
    overlapped = _run(True)
    assert len(baseline) == tp and len(overlapped) == tp
    for r in range(tp):
        torch.testing.assert_close(overlapped[r], baseline[r], rtol=0, atol=0)


def test_a2a_overlap_shared_expert_trace_signatures_match(monkeypatch):
    """Overlap-shared ErgoMoE matches graph_signature across non-SP and SP."""
    from vllm_torchtpu.compilation import graph_fingerprint, shape_variants
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel, token_padding

    tp = 2
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", "1")
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT", True)
    monkeypatch.setattr(dense_sequence_parallel, "MIN_TOKENS_PER_RANK", 4)
    config = _tiny_config(
        hidden_size=32,
        moe_intermediate_size=32,
        shared_intermediate_size=24,
        num_experts=8,
        num_experts_per_tok=2,
    )
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=915, quantization=None)
    state = token_padding.TokenPaddingState.create(16, torch.device("cpu"))
    state.update(4, 16)
    token_padding.set_padding_state(state)

    class _Wrapper(torch.nn.Module):
        def __init__(self, rank: int):
            super().__init__()
            moe, tp_group, _ = _make_rank_moe(
                monkeypatch,
                config,
                tensors,
                tp=tp,
                dp=1,
                tp_rank=rank,
                dp_rank=0,
                quantization=None,
            )
            tp_group.all_gather = lambda val, dim=0: val.repeat(tp, 1)
            rank_buf = torch.tensor([[rank]], dtype=torch.int32)
            slot_map = torch.arange(config.num_experts, dtype=torch.int32)[None, :]
            moe.experts._ep_a2a_rank = rank_buf
            moe.experts._ep_a2a_slot_map = slot_map

            def _touch_experts(x_shard, _w, _i):
                # Touch routed tensors in _call_ep_a2a_op order so Dynamo lifts
                # them before/after shared_expert deterministically.
                bias = (
                    moe.experts.up_proj.sum()
                    + moe.experts.down_proj.sum()
                    + moe.expert_output_norm.scale.sum()
                    + rank_buf.sum()
                    + slot_map.sum()
                ).to(x_shard.dtype) * 0
                return x_shard + bias

            moe._cpu_ep_all_to_all = _touch_experts
            self.moe = moe
            self.tp_size = tp
            self.register_buffer(
                "_tp_rank_buf",
                torch.tensor([rank], dtype=torch.int32),
                persistent=False,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            num_tokens = x.shape[0]
            sp = dense_sequence_parallel.use_sequence_parallel(num_tokens, self.tp_size)
            tp_rank = self._tp_rank_buf
            x_in = (
                dense_sequence_parallel.slice_token_shard(
                    x, num_tokens, tp_rank, self.tp_size
                )
                if sp
                else dense_sequence_parallel.replicated_tokens(x, num_tokens, tp_rank)
            )
            out = self.moe(x_in, sequence_parallel=sp, num_tokens=num_tokens)
            return (
                dense_sequence_parallel.all_gather_tokens(out, num_tokens)
                if sp
                else out
            )

    monkeypatch.setattr(moe_module, "tensor_model_parallel_all_reduce", lambda v: v)
    monkeypatch.setattr(
        moe_module,
        "tensor_model_parallel_reduce_scatter",
        lambda v, dim=0: v.narrow(dim, 0, v.shape[dim] // tp),
    )
    monkeypatch.setattr(
        dense_sequence_parallel,
        "tensor_model_parallel_all_gather",
        lambda v, dim=0: v.repeat(tp, 1),
    )

    def trace_rank(rank: int):
        signatures: list[tuple[object, ...]] = []
        fingerprints: list[str | None] = []
        mod = _Wrapper(rank)

        def capture_backend(gm: torch.fx.GraphModule, _example_inputs: object):
            signatures.append(shape_variants.graph_signature(gm))
            fingerprints.append(graph_fingerprint._graph_fingerprint(gm))
            return lambda *_args: torch.zeros(
                1, config.hidden_size, dtype=torch.bfloat16
            )

        with shape_variants.warmup():
            for num_tokens in (4, 8, 10):
                torch._dynamo.reset()
                compiled = torch.compile(mod, backend=capture_backend, fullgraph=True)
                x = torch.zeros(num_tokens, config.hidden_size, dtype=torch.bfloat16)
                torch._dynamo.mark_dynamic(x, 0)
                compiled(x)
        return signatures, fingerprints

    try:
        signatures, fingerprints = trace_rank(0)
        assert len(signatures) == 3
        assert signatures[0] == signatures[1] == signatures[2]
        assert all(fp is not None for fp in fingerprints)
        assert trace_rank(1) == (signatures, fingerprints)
    finally:
        token_padding.set_padding_state(None)


@pytest.mark.parametrize("quantization", [None, "mxfp4"])
@pytest.mark.parametrize("use_slot_map", [False, True])
def test_call_ep_a2a_op_shared_inputs_wiring(monkeypatch, quantization, use_slot_map):
    """``_call_ep_a2a_op(..., shared_inputs=...)`` targets ``_ep_a2a_shared_op``."""
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", "1")
    config = _tiny_config(
        hidden_size=32,
        moe_intermediate_size=32,
        shared_intermediate_size=24,
        num_experts=8,
        num_experts_per_tok=2,
    )
    tensors = _moe_checkpoint(
        config, torch.bfloat16, seed=917, quantization=quantization
    )
    moe, _, _ = _make_rank_moe(
        monkeypatch,
        config,
        tensors,
        tp=2,
        dp=1,
        tp_rank=0,
        dp_rank=0,
        quantization=quantization,
    )
    recorded: list[tuple[str, tuple[torch.Tensor, ...]]] = []

    def _spy(tag: str):
        def _fn(*args: torch.Tensor):
            recorded.append((tag, args))
            return (args[0], args[-3]) if tag == "shared" else args[0]

        return _fn

    rank_buf = torch.zeros((1, 1), dtype=torch.int32)
    slot_map = (
        torch.arange(config.num_experts, dtype=torch.int32)[None, :]
        if use_slot_map
        else None
    )
    moe.experts._ep_a2a_op = _spy("plain")
    moe.experts._ep_a2a_shared_op = _spy("shared")
    moe.experts._ep_a2a_rank = rank_buf
    moe.experts._ep_a2a_slot_map = slot_map

    x_shard = torch.zeros(4, config.hidden_size, dtype=torch.bfloat16)
    x_full = torch.ones(8, config.hidden_size, dtype=torch.bfloat16)
    weights = torch.ones(4, config.num_experts_per_tok, dtype=torch.float32)
    ids = torch.zeros(4, config.num_experts_per_tok, dtype=torch.int32)
    sh_up = moe_module._linear_kn_weight(moe.shared_up_proj)
    sh_dn = moe_module._linear_kn_weight(moe.shared_down_proj)

    out_routed, out_shared = moe._call_ep_a2a_op(
        x_shard, weights, ids, shared_inputs=(x_full, sh_up, sh_dn)
    )
    assert out_routed is x_shard and out_shared is x_full
    assert len(recorded) == 1
    tag, args = recorded[0]
    assert tag == "shared"
    expected_tail = (
        (slot_map, x_full, sh_up, sh_dn)
        if slot_map is not None
        else (x_full, sh_up, sh_dn)
    )
    if quantization == "mxfp4":
        assert args == (
            x_shard,
            moe.experts.up_proj,
            moe.experts.down_proj,
            moe.experts.up_proj_scale,
            moe.experts.down_proj_scale,
            weights,
            ids,
            moe.expert_output_norm.scale,
            rank_buf,
            *expected_tail,
        )
    else:
        assert args == (
            x_shard,
            moe.experts.up_proj,
            moe.experts.down_proj,
            weights,
            ids,
            moe.expert_output_norm.scale,
            rank_buf,
            *expected_tail,
        )


def test_expert_split2_env_default_off_and_hashed(monkeypatch):
    """``VLLM_TPU_ERGO_EP_EXPERT_SPLIT2`` is default-off and compile-hashed."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_EXPERT_SPLIT2", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_EXPERT_SPLIT2 is False
    assert "VLLM_TPU_ERGO_EP_EXPERT_SPLIT2" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_EXPERT_SPLIT2"]
        is False
    )
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_EXPERT_SPLIT2", "1")
    assert envs.VLLM_TPU_ERGO_EP_EXPERT_SPLIT2 is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_EXPERT_SPLIT2"]
        is True
    )


def test_prebuild_ergo_ep_all_to_all_keys_expert_split2_flag(monkeypatch):
    """``prebuild_ergo_ep_all_to_all`` reads env default and keys es2 flag."""
    fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})
    built_ops: list[tuple[str, object]] = []

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        del mesh, input_partition_specs, output_partition_specs
        built_ops.append((name, fn))

        class _FakeOp:
            def register_fake(self, _fake_fn):
                return None

        return _FakeOp()

    monkeypatch.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
    monkeypatch.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(a2a_ops, "ep_rank_order", lambda: (0, 1, 2, 3))
    monkeypatch.setattr(a2a_ops, "jax_op", fake_jax_op)
    monkeypatch.setattr(a2a_ops, "_OPS", {})
    monkeypatch.setattr(a2a_ops, "_RANK_BUFFERS", {})

    kw = dict(
        num_experts=16,
        topk=4,
        activation="relu2_no_mul",
        rhs_quant_dtype=None,
        topk_weights_float32=True,
        expert_output_norm_eps=1e-6,
        has_scales=False,
        device=torch.device("cpu"),
    )

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_EXPERT_SPLIT2", False)
    built_off = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    built_off_again = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    assert built_off is not None and built_off_again is not None
    assert built_off[0] is built_off_again[0]
    assert len(built_ops) == 1

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_EXPERT_SPLIT2", True)
    built_on = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    assert built_on is not None
    assert built_on[0] is not built_off[0]
    assert len(built_ops) == 2


def test_expert_split2_export_splits_only_above_min_t_shard(monkeypatch):
    """``VLLM_TPU_ERGO_EP_EXPERT_SPLIT2=1`` splits only when ``t_shard>=64 & e>=2``."""
    ep_size, num_experts, topk, hidden, inter = 32, 256, 8, 8192, 4096
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_EXPERT_SPLIT2", "1")

    def _trace(t_shard: int, *, num_slots: int, with_shared: bool):
        e_local = num_slots // ep_size
        seen_r2a: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

        def _rec_r2a(x, out, *a, **kw):
            del a, kw
            seen_r2a.append((x.shape, out.shape))
            return out + x[:1].sum().astype(out.dtype) * 0

        def _rec_gmm(lhs, rhs, *a, **kw):
            del a, kw
            return jnp.zeros((lhs.shape[0], rhs.shape[-1]), dtype=lhs.dtype) + (
                lhs[:, :1].astype(lhs.dtype) * 0
            )

        def _body(x, w1, w2, w1s, w2s, tw, ti, eos, rk, xf=None, shu=None, shd=None):
            return a2a_ops.ergo_ep_all_to_all_local(
                x,
                w1,
                w2,
                w1s,
                w2s,
                tw,
                ti,
                eos,
                rk,
                ep_size=ep_size,
                num_experts=num_experts,
                num_slots=num_slots,
                topk=topk,
                activation="relu2_no_mul",
                expert_to_slot=tuple(range(num_experts)),
                rhs_quant_dtype=jnp.float4_e2m1fn,
                topk_weights_float32=True,
                expert_output_norm_eps=1e-6,
                x_full=xf,
                shared_up_w=shu,
                shared_down_w=shd,
            )

        base_args = [
            jax.ShapeDtypeStruct((t_shard, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((e_local, hidden, inter), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_local, inter, hidden), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_local, hidden // 32, 1, inter), jnp.float32),
            jax.ShapeDtypeStruct((e_local, inter // 32, 1, hidden), jnp.float32),
            jax.ShapeDtypeStruct((t_shard, topk), jnp.float32),
            jax.ShapeDtypeStruct((t_shard, topk), jnp.int32),
            jax.ShapeDtypeStruct((e_local, hidden), jnp.float32),
            jax.ShapeDtypeStruct((1, 1), jnp.int32),
        ]
        if with_shared:
            base_args.extend(
                [
                    jax.ShapeDtypeStruct((t_shard * 2, hidden), jnp.bfloat16),
                    jax.ShapeDtypeStruct((hidden, 512), jnp.bfloat16),
                    jax.ShapeDtypeStruct((512, hidden), jnp.bfloat16),
                ]
            )
        with (
            patch.object(jax.lax, "ragged_all_to_all", _rec_r2a),
            patch.object(fused_moe_gmm, "gmm_wrapper", _rec_gmm),
        ):
            exp = jax.export.export(jax.jit(_body), platforms=["tpu"])(*base_args)
        payload_r2a = [s for s in seen_r2a if len(s[0]) == 3]
        return exp.mlir_module(), payload_r2a

    # t_shard=32 < 64 stays single-batch: 4 tiers * 2 r2a = 8.
    mlir_32, r2a_32 = _trace(32, num_slots=288, with_shared=False)
    assert "stablehlo.case" in mlir_32
    assert len(r2a_32) == 8

    # t_shard=64 >= 64 with e_local=9 (e0=5, e1=4): caps 512,1024,4096,8192,10240.
    mlir_64, r2a_64 = _trace(64, num_slots=288, with_shared=True)
    assert "stablehlo.case" in mlir_64
    assert len(r2a_64) == 20
    disp_64 = [r2a_64[4 * t + j][1][0] for t in range(5) for j in (0, 1)]
    assert disp_64 == [512, 512, 1024, 1024, 4096, 4096, 8192, 8192, 10240, 8192]

    # e_local=1 stays single-batch even at t_shard=64 (full_cap=2048 -> 2 r2a).
    _, r2a_e1 = _trace(64, num_slots=32, with_shared=False)
    assert len(r2a_e1) == 2


def _run_es2_shard_map_parity(mode: str) -> None:
    ep, num_experts, num_slots, t_shard, topk = 4, 16, 36, 8, 4
    devices = jax.devices("cpu")
    if len(devices) < ep:
        flags = [
            f
            for f in os.environ.get("XLA_FLAGS", "").split()
            if not f.startswith(_DEVICE_COUNT_FLAG)
        ]
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
        py_paths = [repo_root, os.path.join(repo_root, "src")]
        if existing_pp := os.environ.get("PYTHONPATH"):
            py_paths.append(existing_pp)
        env = dict(
            os.environ,
            JAX_PLATFORMS="cpu",
            PYTHONPATH=os.pathsep.join(py_paths),
            XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}={ep}"]),
            VLLM_TPU_ERGO_EP_DP_INTERLEAVE="1",
            VLLM_TPU_ERGO_EP_EXPERT_SPLIT2="1",
        )
        proc = subprocess.run(
            [sys.executable, __file__, "es2_parity", mode],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
        return

    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    e_local = num_slots // ep
    hidden, inter, sh_inter = 256, 128, 64
    has_shared = mode == "with_shared"
    rng = torch.Generator().manual_seed(960 + sum(map(ord, mode)))
    x_all = (torch.randn(ep, t_shard, hidden, generator=rng) / 2).bfloat16()
    scores = torch.rand(ep, t_shard, num_experts, generator=rng)
    topk_vals, topk_ids = torch.topk(scores, topk, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).bfloat16().float()
    if mode == "empty_e1":
        # Route every token strictly into E0 slots (local_slot 0 on each rank).
        topk_ids = (
            torch.arange(topk, dtype=torch.int32).repeat(ep, t_shard, 1) * e_local
        )
    elif mode == "empty_e0":
        # Route every token strictly into E1 slots (local_slot 1 on each rank).
        topk_ids = (
            torch.arange(topk, dtype=torch.int32).repeat(ep, t_shard, 1) * e_local + 1
        )
    else:
        topk_ids[0, :3] = -1
        topk_weights[0, :3] = 0.0
        topk_ids[3, :] = -1
        topk_weights[3, :] = 0.0

    w1_t = (torch.randn(ep * e_local, hidden, inter, generator=rng) / 8).bfloat16()
    w2_t = (torch.randn(ep * e_local, inter, hidden, generator=rng) / 8).bfloat16()
    eos_t = (1.0 + 0.1 * torch.randn(ep * e_local, hidden, generator=rng)).float()

    # Build 2-copy slot map covering both E0/E1 and multiple local slots.
    if mode in ("empty_e0", "empty_e1"):
        c0 = [i * e_local + (1 if mode == "empty_e0" else 0) for i in range(4)] * 4
        c1 = list(c0)
    else:
        c0 = list(range(num_experts))
        c1 = [(i * 7 + 3) % num_slots for i in range(num_experts)]
    sm_arr = torch.tensor([[c0, c1]] * ep, dtype=torch.int32)

    mesh = Mesh(np.array(devices[:ep]), (a2a_ops.EP_AXIS_NAME,))
    sharding = NamedSharding(mesh, P(a2a_ops.EP_AXIS_NAME))

    def to_sh(t: torch.Tensor, dt):
        arr = jnp.asarray(
            t.float().numpy() if t.dtype == torch.bfloat16 else t.numpy(), dtype=dt
        )
        return jax.device_put(arr, sharding)

    peers = a2a_ops.build_dp_peer_groups(ep, 2, None)
    args = [
        to_sh(x_all.reshape(ep * t_shard, hidden), jnp.bfloat16),
        to_sh(w1_t, jnp.bfloat16),
        to_sh(w2_t, jnp.bfloat16),
        None,
        None,
        to_sh(topk_weights.reshape(ep * t_shard, topk), jnp.float32),
        to_sh(topk_ids.reshape(ep * t_shard, topk), jnp.int32),
        to_sh(eos_t, jnp.float32),
        jax.device_put(jnp.arange(ep, dtype=jnp.int32).reshape(ep, 1), sharding),
    ]
    sm_j = to_sh(sm_arr, jnp.int32)
    shared_kw: dict[str, jax.Array | None] = {
        "x_full": None,
        "shared_up_w": None,
        "shared_down_w": None,
    }
    if has_shared:
        x_full_t = (torch.randn(ep, t_shard * 2, hidden, generator=rng) / 2).bfloat16()
        sh_up_t = (torch.randn(ep, hidden, sh_inter, generator=rng) / 4).bfloat16()
        sh_dn_t = (torch.randn(ep, sh_inter, hidden, generator=rng) / 4).bfloat16()
        shared_kw = {
            "x_full": to_sh(x_full_t.reshape(ep * t_shard * 2, hidden), jnp.bfloat16),
            "shared_up_w": to_sh(sh_up_t.reshape(ep * hidden, sh_inter), jnp.bfloat16),
            "shared_down_w": to_sh(
                sh_dn_t.reshape(ep * sh_inter, hidden), jnp.bfloat16
            ),
        }

    orig_tiers = a2a_ops._RECV_CAPACITY_TIERS
    a2a_ops._RECV_CAPACITY_TIERS = (32, 64)
    try:
        with (
            patch.object(jax.lax, "ragged_all_to_all", _semantic_ragged_all_to_all),
            patch.object(fused_moe_gmm, "gmm_wrapper", _semantic_gmm_wrapper),
        ):
            call = jax.jit(
                lambda es2, *a: a2a_ops.ergo_ep_all_to_all(
                    *a,
                    mesh=mesh,
                    ep_size=ep,
                    num_experts=num_experts,
                    num_slots=num_slots,
                    topk=topk,
                    activation="relu2_no_mul",
                    expert_to_slot=tuple(range(num_experts)),
                    rhs_quant_dtype=None,
                    topk_weights_float32=False,
                    expert_output_norm_eps=1e-6,
                    slot_map_override=sm_j,
                    dp_groups=peers,
                    dp_interleave_min_t_shard=2,
                    fuse_combine_reduce=True,
                    fuse_output_norm=True,
                    fuse_dispatch_gather=True,
                    fuse_retile_prefix=True,
                    expert_split2=es2,
                    expert_split2_min_t_shard=4,
                    **shared_kw,
                ),
                static_argnums=(0,),
            )
            res_on = call(None, *args)
            res_off = call(False, *args)
    finally:
        a2a_ops._RECV_CAPACITY_TIERS = orig_tiers

    if has_shared:
        routed_on, shared_on = res_on
        routed_off, shared_off = res_off
        np.testing.assert_array_equal(
            np.asarray(jax.device_get(shared_on), dtype=np.float32),
            np.asarray(jax.device_get(shared_off), dtype=np.float32),
        )
    else:
        routed_on, routed_off = res_on, res_off

    routed_on_np = np.asarray(jax.device_get(routed_on), dtype=np.float32)
    routed_off_np = np.asarray(jax.device_get(routed_off), dtype=np.float32)
    np.testing.assert_array_equal(routed_on_np, routed_off_np)
    assert np.all(np.isfinite(routed_on_np))
    if mode == "routed":
        assert np.all(routed_on_np.reshape(ep, t_shard, hidden)[3] == 0.0)


@pytest.mark.parametrize("mode", ["routed", "with_shared", "empty_e1", "empty_e0"])
def test_jax_shard_map_expert_split2_parity(mode: str):
    """``ES2`` matches single-batch bit-for-bit with 4 fusions + 2-copy slot_map."""
    _run_es2_shard_map_parity(mode)


if __name__ == "__main__":
    if sys.argv[1] == "es2_parity":
        _run_es2_shard_map_parity(sys.argv[2])
    elif sys.argv[1] == "incond_rs_parity":
        _run_incond_shared_rs_shard_map_parity(bool(int(sys.argv[2])))
    else:
        ep_arg = int(sys.argv[1])
        n_exp_arg = int(sys.argv[2])
        t_arg = int(sys.argv[3])
        k_arg = int(sys.argv[4])
        order_arg = (
            None if sys.argv[5] == "none" else tuple(map(int, sys.argv[5].split(",")))
        )
        mxfp4_arg = bool(int(sys.argv[6]))
        _run_jax_shard_map_case(ep_arg, n_exp_arg, t_arg, k_arg, order_arg, mxfp4_arg)
