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
"""Ergo FP32 norms, norm-preserving gated residual, and MoE finalize helpers.

Matches the exact numerical formulas and BF16 rounding boundaries of upstream
``vllm/models/ergo/nvidia/{norm.py,ops/norm.py}`` and
``vllm/model_executor/layers/fused_moe/post_expert_norm.py`` (vLLM PR #71117),
expressed as pure PyTorch ops for XLA fusion on TPU.
"""

from __future__ import annotations

import faulthandler
import json
import os
from pathlib import Path
from typing import Any

import jax
import torch
from torch import nn
from torch.nn import functional as F

from vllm_torchtpu.layers.core.quantization import (
    dequantize_mxfp4_packed,
    dequantize_tensor,
    e8m0_to_fp32_bits,
    quantize_tensor,
)
from vllm_torchtpu.models.ergo import fused_residual_norm as _frn

try:
    from vllm.distributed import (
        tensor_model_parallel_all_gather as _tp_all_gather,
    )
except ImportError:  # CPU unit tests without vllm installed
    _tp_all_gather = None


class ErgoRMSNorm(nn.Module):
    """FP32 RMSNorm with explicit FP32 variance accumulation."""

    def __init__(self, hidden_size: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self.weight = nn.Parameter(
            torch.ones(hidden_size, dtype=torch.float32), requires_grad=False
        )

    def forward(
        self,
        x: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        x_f32 = x.float()
        rstd = torch.rsqrt(
            x_f32.square().mean(dim=-1, keepdim=True) + self.variance_epsilon
        )
        y = x_f32 * rstd * self.weight.float()
        return y.to(out_dtype or x.dtype)


class ErgoNormScale(nn.Module):
    """A norm weight stored under the checkpoint's ``<name>.scale``."""

    def __init__(self, *shape: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(
            torch.ones(shape, dtype=torch.float32), requires_grad=False
        )


class ErgoResidual(nn.Module):
    """Coefficients of ``sigmoid(s) * branch + sqrt(1 - sigmoid(s)^2) * residual``."""

    branch_coefficient: torch.Tensor
    residual_coefficient: torch.Tensor

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(
            torch.zeros(hidden_size, dtype=torch.float32), requires_grad=False
        )
        self.register_buffer(
            "branch_coefficient",
            torch.full((hidden_size,), 0.5, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "residual_coefficient",
            torch.full((hidden_size,), 0.75**0.5, dtype=torch.float32),
            persistent=False,
        )

    def process_weights_after_loading(self) -> None:
        scale = self.scale.data.float()
        sigmoid = torch.sigmoid(scale)
        self.branch_coefficient = sigmoid
        # The large-scale form avoids cancellation in 1 - sigmoid^2.
        self.residual_coefficient = torch.where(
            scale < 1.0,
            torch.sqrt(1.0 - sigmoid * sigmoid),
            sigmoid * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
        )


def ergo_residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor | None,
    eps: float,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One Ergo sublayer boundary in FP32, matching upstream ``ops/norm.py``:

    1. Optional shared expert:
       ``shared = bf16(shared / rms(shared) * shared_scale)``
       ``branch = bf16(branch + shared)``
    2. Post-sublayer RMSNorm:
       ``branch = rms_norm_f32(branch) * post_weight``
    3. Gated FP32 residual mix:
       ``residual_out = branch_coef * branch + residual_coef * residual``
    4. Optional next sublayer input norm (omitted at PP stage handoff when
       ``next_weight is None``, returning ``(residual_out, residual_out)``):
       ``next_input = bf16(rms_norm_f32(residual_out) * next_weight)``

    Returns:
        ``(residual_out_fp32, next_input_in_branch_dtype_or_residual)``.
    """
    if next_weight is not None and _frn.can_use_fused_residual_norm(branch, eps):
        # Opt-in R-5 (ERGO_FUSED_RESIDUAL_RMSNORM=1): one Pallas pass per row block.
        if shared is not None:
            assert shared_scale is not None
        return _frn.fused_residual_norm(
            branch,
            residual,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            shared=shared,
            shared_scale=shared_scale,
        )
    branch_dtype = branch.dtype
    b = branch.float()
    if shared is not None:
        assert shared_scale is not None
        s = shared.float()
        s_rms = torch.sqrt(s.square().mean(dim=-1, keepdim=True) + eps)
        s = (s / s_rms * shared_scale.float()).to(branch_dtype).float()
        b = (b + s).to(branch_dtype).float()

    b_rstd = torch.rsqrt(b.square().mean(dim=-1, keepdim=True) + eps)
    b = b * b_rstd * post_weight.float()

    residual_out = (
        branch_coef.float() * b + residual_coef.float() * residual.float()
    )
    if next_weight is None:
        return residual_out, residual_out
    next_rstd = torch.rsqrt(residual_out.square().mean(dim=-1, keepdim=True) + eps)
    next_input = (residual_out * next_rstd * next_weight.float()).to(branch_dtype)
    return residual_out, next_input


def ergo_post_expert_finalize(
    rows: torch.Tensor,
    expert_output_norm_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    eps: float,
    *,
    experts_start: torch.Tensor | None = None,
    round_routes: bool = True,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Per-expert RMSNorm + top-k weighted sum over ``rows [T, K, H]``.

    Matches upstream ``fused_post_expert_finalize(..., round_routes=True)``.
    When ``experts_start`` is provided (EP), routes pointing to remote experts
    are masked to zero so only locally owned experts contribute to this rank's
    partial sum.
    """
    local_num_experts = expert_output_norm_scale.shape[0]
    if experts_start is not None:
        local_ids = topk_ids - experts_start
        local_mask = (local_ids >= 0) & (local_ids < local_num_experts)
        safe_ids = local_ids.clamp(0, local_num_experts - 1)
    else:
        local_mask = None
        safe_ids = topk_ids

    scale = expert_output_norm_scale[safe_ids.long()].float()
    x = rows.float()
    rstd = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    y = x * rstd * scale
    if round_routes:
        y = y.to(rows.dtype).float()
    if local_mask is not None:
        y = torch.where(local_mask.unsqueeze(-1), y, torch.zeros_like(y))
    acc = (y * topk_weights.float().unsqueeze(-1)).sum(dim=1)
    return acc if out_dtype is None else acc.to(out_dtype)


def pack_ergo_dp_moe_inputs(
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
) -> torch.Tensor:
    """Pack ``(x, fp32 weights, int32 ids)`` into one ``bfloat16`` tensor for a
    single DP ``all_gather``.

    Uses exact 3-part BF16 residual expansion for FP32 weights (full 24-bit
    mantissa accuracy) and byte-valued BF16 lanes for signed 16-bit expert IDs,
    avoiding bitcasts and NaN/subnormal bit patterns across XLA collectives.
    """
    w_f32 = weights.float()
    w0 = w_f32.to(torch.bfloat16)
    rem1 = w_f32 - w0.float()
    w1 = rem1.to(torch.bfloat16)
    w2 = (rem1 - w1.float()).to(torch.bfloat16)
    ids_i32 = ids.to(torch.int32)
    id_lo = (ids_i32 & 255).to(torch.bfloat16)
    id_hi = ((ids_i32 >> 8) & 255).to(torch.bfloat16)
    return torch.cat([x, w0, w1, w2, id_lo, id_hi], dim=-1).contiguous()


def unpack_ergo_dp_moe_inputs(
    packed: torch.Tensor,
    hidden_size: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse of ``pack_ergo_dp_moe_inputs`` after DP ``all_gather``."""
    x = packed[:, :hidden_size].contiguous()
    w0 = packed[:, hidden_size : hidden_size + top_k].float()
    w1 = packed[:, hidden_size + top_k : hidden_size + 2 * top_k].float()
    w2 = packed[:, hidden_size + 2 * top_k : hidden_size + 3 * top_k].float()
    weights = w0 + w1 + w2
    id_lo = packed[:, hidden_size + 3 * top_k : hidden_size + 4 * top_k].to(torch.int32)
    id_hi = packed[:, hidden_size + 4 * top_k : hidden_size + 5 * top_k].to(torch.int32)
    ids = ((id_hi * 256 + id_lo) << 16) >> 16
    return x, weights, ids


def pack_ergo_dp_moe_inputs_fp8(
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x`` to block-wise FP8 (as ``int8``) and pack scales + routing.

    Reduces DP ``all_gather`` wire volume by ~49% (8,400 vs 16,464 B/tok at
    ``H=8192, top_k=8, block_size=128``) while isolating outlier channels to
    128-element blocks and keeping exact FP32 routing weights + int16 IDs.
    """
    x_fp8, x_scale = quantize_tensor(
        x,
        quant_dtype=torch.float8_e4m3fn,
        axis=-1,
        block_size=block_size,
    )
    meta_bf16 = pack_ergo_dp_moe_inputs(x_scale.to(torch.bfloat16), weights, ids)
    return x_fp8.view(torch.int8), meta_bf16


def unpack_ergo_dp_moe_inputs_fp8(
    x_i8: torch.Tensor,
    meta_bf16: torch.Tensor,
    hidden_size: int,
    top_k: int,
    out_dtype: torch.dtype,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse of ``pack_ergo_dp_moe_inputs_fp8`` after DP ``all_gather``."""
    num_blocks = hidden_size // block_size
    x_scale_bf16, weights, ids = unpack_ergo_dp_moe_inputs(
        meta_bf16, num_blocks, top_k
    )
    x = dequantize_tensor(
        x_i8.view(torch.float8_e4m3fn),
        x_scale_bf16,
        axis=-1,
        out_dtype=out_dtype,
    )
    return x, weights, ids


def selected_ergo_expert_outputs_cpu(
    x: torch.Tensor,
    ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    *,
    is_mxfp4_packed: bool = False,
) -> torch.Tensor:
    """CPU reference for non-gated ReLU² expert rows ``[T, K, H]``.

    Supports BF16 weights (K-major ``[E, K, N]`` or checkpoint ``[E, N, K]``),
    MXFP8 (``[E, K, N]`` FP8 + ``[E, K//B, 1, N]`` FP32 scale, or checkpoint
    ``[E, N, K]`` + ``[E, N, K//32]`` UE8M0), and packed MXFP4.
    """
    tokens, top_k = ids.shape
    flat_ids = ids.reshape(-1).long()
    inputs = x[:, None, :].expand(-1, top_k, -1).reshape(-1, 1, x.shape[-1])

    def _materialize_kmajor(
        w: torch.Tensor, s: torch.Tensor | None, in_dim: int
    ) -> torch.Tensor:
        if is_mxfp4_packed:
            assert s is not None
            w_f = dequantize_mxfp4_packed(w, s, axis=-1, out_dtype=x.dtype)
            return w_f.transpose(1, 2).contiguous()
        if s is not None:
            if s.dtype == torch.uint8:
                s_f = e8m0_to_fp32_bits(s)
                if w.shape[1] == in_dim:
                    # Compact K-major layout: w [E, K, N], s [E, num_blocks, N]
                    return dequantize_tensor(w, s_f, axis=1, out_dtype=x.dtype)
                w_f = dequantize_tensor(w, s_f, axis=-1, out_dtype=x.dtype)
                return w_f.transpose(1, 2).contiguous()
            # Processed K-major layout: w [E, K, N], s [E, num_blocks, 1, N]
            s_3d = s.squeeze(2) if s.ndim == 4 else s
            return dequantize_tensor(w, s_3d, axis=1, out_dtype=x.dtype)
        # Unquantized: K-major has shape[1] == in_dim.
        if w.shape[1] == in_dim:
            return w.to(x.dtype)
        return w.transpose(1, 2).to(x.dtype).contiguous()

    w1_mat = _materialize_kmajor(w1, w1_scale, x.shape[-1])
    inter = w1_mat.shape[-1]
    w2_mat = _materialize_kmajor(w2, w2_scale, inter)

    up = torch.bmm(inputs, w1_mat.index_select(0, flat_ids))
    activated = F.relu(up.float()).square().to(x.dtype)
    rows = torch.bmm(activated, w2_mat.index_select(0, flat_ids))
    return rows.reshape(tokens, top_k, x.shape[-1])


_ERGO_PLACEMENT_CACHE: dict[str, Any] = {}


def resolve_ergo_expert_placement(
    num_experts: int,
    ep_size: int,
    layer_id: int,
    spec: str | None = None,
) -> tuple[int, ...] | None:
    """Return a global ``slot_order`` permutation of length ``num_experts``, or None.

    Entry ``s = ep_rank * local_n + j`` is the original checkpoint expert ID
    placed in local slot ``j`` on EP rank ``ep_rank``. Supports:
    - ``""`` / ``"linear"``: returns ``None`` (contiguous default).
    - ``"strided"`` / ``"round_robin"``: rank ``r`` holds
      ``[r, r + ep_size, r + 2 * ep_size, ...]`` to spread contiguous hot
      expert clusters across all EP ranks.
    - ``<path.json>`` or ``gs://...``: static placement table in
      ``layers/adapter/expert_placement.py`` JSON schema.
    """
    if ep_size <= 1 or num_experts % ep_size != 0:
        return None
    raw = (
        os.environ.get("ERGO_EXPERT_PLACEMENT", "") if spec is None else spec
    ).strip()
    if not raw or raw.lower() == "linear":
        return None
    local_n = num_experts // ep_size
    if raw.lower() in ("strided", "round_robin"):
        return tuple(j * ep_size + r for r in range(ep_size) for j in range(local_n))

    placement = _ERGO_PLACEMENT_CACHE.get(raw)
    if placement is None:
        from vllm_torchtpu.layers.adapter import expert_placement

        if raw.startswith("gs://"):
            import subprocess

            text = subprocess.check_output(
                ["gcloud", "storage", "cat", raw], text=True, timeout=120
            )
            table = json.loads(text)
        else:
            table = json.loads(Path(raw).read_text())
        placement = expert_placement.parse(table, source=raw)
        _ERGO_PLACEMENT_CACHE[raw] = placement

    if placement.experts != num_experts or placement.shards != ep_size:
        raise ValueError(
            f"ERGO_EXPERT_PLACEMENT={raw} expects experts={placement.experts}, "
            f"shards={placement.shards}; model has experts={num_experts}, ep_size={ep_size}."
        )
    if placement.ranks(layer_id) is None:
        return None
    return placement.slot_order(layer_id)


class ErgoDirectTPAllReduce:
    """Optional row-folded direct VMEM RDMA TP all-reduce for small decode batches.

    Wraps ``kernels/experimental/moe_tp_decode/all_reduce.standalone`` over the
    1-D EP/TP mesh (``DP=1``) for ``T <= max_rows`` BF16 activations, with a
    mandatory startup self-test on exact known partials. Gated behind
    ``ERGO_DIRECT_TP_AR=1`` (default off).
    """

    def __init__(self, hidden_size: int, max_rows: int = 32) -> None:
        self.hidden_size = hidden_size
        self.max_rows = max_rows
        self.armed = False
        self._ops: dict[int, Any] = {}
        self._rank_tensor: torch.Tensor | None = None
        self._tile_rows = 16

    def arm(self, device: torch.device) -> bool:
        """Build 1-D mesh ops and run exact startup self-test. Collective over TP."""
        if self.armed or device.type != "tpu":
            return self.armed
        if not torch.distributed.is_initialized():
            return False
        from vllm.distributed import parallel_state

        from vllm_torchtpu.distributed.ep_mesh import (
            build_ep_mesh,
            ep_mesh_index,
            get_ep_group,
        )
        from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce

        tp = parallel_state.get_tp_group()
        ep = get_ep_group()
        if ep is None:
            return False
        tp_ranks = tuple(int(r) for r in tp.ranks)
        ep_ranks = tuple(int(r) for r in ep.ranks)
        world = torch.distributed.get_world_size()
        if tp_ranks != ep_ranks or len(tp_ranks) != world or len(tp_ranks) < 2:
            return False

        import jax
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import NamedSharding
        from jax.sharding import PartitionSpec as P
        from torch_tpu._internal import pallas

        info = pltpu.get_tpu_info()
        n_ranks = len(tp_ranks)
        self._tile_rows = info.get_sublane_tiling(jnp.bfloat16)
        buckets = sorted({self._tile_rows, max(self._tile_rows, self.max_rows)})
        for m in buckets:
            if not all_reduce.supported(n_ranks, m, self.hidden_size, info):
                return False

        mesh = build_ep_mesh()
        mesh_index = ep_mesh_index()
        assert mesh is not None and mesh_index is not None
        axis = mesh.axis_names[0]
        specs = (P(axis), P(axis), P())
        rank_t = torch.tensor([[mesh_index]], dtype=torch.int32, device=device)

        ops: dict[int, Any] = {}
        calls: dict[int, Any] = {}
        for m in buckets:
            spec = all_reduce.make_spec(n_ranks, m, self.hidden_size)
            call = all_reduce.standalone(spec)
            calls[m] = call

            def _make_fn(_call=call):
                def body(x, rank, n_valid):
                    meta = jnp.stack([n_valid.reshape(()), rank.reshape(())]).astype(
                        jnp.int32
                    )
                    return _call(meta, x)

                sharded = jax.shard_map(
                    body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
                )

                def fn(x: jax.Array, rank: jax.Array, n_valid: jax.Array) -> jax.Array:
                    return sharded(
                        *(
                            jax.device_put(a, NamedSharding(mesh, s))
                            for a, s in zip((x, rank, n_valid), specs)
                        )
                    )

                return fn

            op = pallas.jax_op(
                f"pallas::ergo_direct_tp_ar_n{n_ranks}_m{m}_h{self.hidden_size}",
                _make_fn(),
                mesh=mesh,
                input_partition_specs=specs,
                output_partition_specs=P(axis),
            )
            op.register_fake(lambda x, *args, **kwargs: torch.empty_like(x))
            ops[m] = (spec, op)

        # Collective startup self-test on exact integer partials (fail-loud on mismatch).
        failures: list[tuple[int, int]] = []
        faulthandler.dump_traceback_later(300, exit=True)
        try:
            for m, (spec, op) in ops.items():
                x_all = all_reduce.selftest_inputs(spec)
                mine = torch.from_numpy(x_all[mesh_index]).to(torch.bfloat16).to(device)
                for nv in all_reduce.selftest_row_counts(spec):
                    nv_t = torch.tensor([nv], dtype=torch.int32, device=device)
                    out = op(mine, rank_t, nv_t).to(torch.float32).cpu().numpy()
                    if not all_reduce.selftest_ok(spec, x_all, out, nv):
                        failures.append((m, nv))
        finally:
            faulthandler.cancel_dump_traceback_later()

        seen = [None] * tp.world_size
        torch.distributed.all_gather_object(
            seen, {"rank": mesh_index, "failures": failures}, group=tp.cpu_group
        )
        if any(s["failures"] for s in seen):
            raise RuntimeError(f"ErgoDirectTPAllReduce selftest failed: {seen}")

        # Single shape-uniform op for torch.compile: bucket dispatch, padding,
        # and >max_rows XLA psum fallback happen inside JAX on concrete rows so
        # Dynamo never hits ShapeSpecializationError across compile_sizes.
        tile_rows = self._tile_rows
        max_rows = max(buckets)
        dispatch_specs = (P(axis), P(axis))

        def _dispatch_body(x: jax.Array, rank: jax.Array) -> jax.Array:
            rows = x.shape[0]
            if rows > max_rows:
                return jax.lax.psum(x, axis)
            bucket = tile_rows if rows <= tile_rows else max_rows
            x_in = jnp.pad(x, ((0, bucket - rows), (0, 0))) if rows < bucket else x
            meta = jnp.stack(
                [jnp.int32(rows), rank.reshape(()).astype(jnp.int32)]
            )
            out = calls[bucket](meta, x_in)
            return out[:rows] if rows < bucket else out

        sharded_dispatch = jax.shard_map(
            _dispatch_body,
            mesh=mesh,
            in_specs=dispatch_specs,
            out_specs=P(axis),
            check_vma=False,
        )

        def _dispatch_fn(x: jax.Array, rank: jax.Array) -> jax.Array:
            return sharded_dispatch(
                jax.device_put(x, NamedSharding(mesh, P(axis))),
                jax.device_put(rank, NamedSharding(mesh, P(axis))),
            )

        dispatch_op = pallas.jax_op(
            f"pallas::ergo_direct_tp_ar_dispatch_n{n_ranks}_m{max_rows}_h{self.hidden_size}",
            _dispatch_fn,
            mesh=mesh,
            input_partition_specs=dispatch_specs,
            output_partition_specs=P(axis),
        )
        dispatch_op.register_fake(lambda x, rank: torch.empty_like(x))

        self._ops = {m: op for m, (_, op) in ops.items()}
        self._dispatch_op = dispatch_op
        self._rank_tensor = rank_t
        self.armed = True
        return True

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from vllm.distributed import tensor_model_parallel_all_reduce

        if (
            not self.armed
            or x.device.type != "tpu"
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[1] != self.hidden_size
        ):
            return tensor_model_parallel_all_reduce(x.contiguous())

        assert self._rank_tensor is not None
        return self._dispatch_op(x.contiguous(), self._rank_tensor)


_SP_HIERRS_OP_CACHE: dict[tuple[Any, ...], Any] = {}
_SP_HIERRS_HIDDEN_FITS_CACHE: dict[int, bool] = {}
_SP_HIERRS_16_HIDDEN_FITS_CACHE: dict[int, bool] = {}


def _sp_hierrs_16_enabled() -> bool:
    return os.environ.get("ERGO_SP_HIERRS_TC_16", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _sp_hierrs_stream_row_block() -> int:
    from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream import (
        _NUM_DEVICES,
        _ROW_BLOCK,
    )

    return _NUM_DEVICES * _ROW_BLOCK


def _sp_hierrs_hidden_fits(hidden: int) -> bool:
    cached = _SP_HIERRS_HIDDEN_FITS_CACHE.get(hidden)
    if cached is not None:
        return cached
    from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream import (
        _VMEM_HEADROOM_BYTES,
        _VMEM_LIMIT_BYTES,
        scratch_bytes,
    )

    vmem_cap = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    fits = scratch_bytes(hidden, 2) <= vmem_cap or (
        hidden % 2 == 0 and scratch_bytes(hidden // 2, 2) <= vmem_cap
    )
    _SP_HIERRS_HIDDEN_FITS_CACHE[hidden] = fits
    return fits


def _sp_hierrs_16_hidden_fits(hidden: int) -> bool:
    cached = _SP_HIERRS_16_HIDDEN_FITS_CACHE.get(hidden)
    if cached is not None:
        return cached
    from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream_16 import (
        _LANE_ALIGN,
        _NUM_DIMS,
        _SUBLANE_ALIGN,
        _VMEM_HEADROOM_BYTES,
        _VMEM_LIMIT_BYTES,
        scratch_bytes_16,
    )

    if hidden < _NUM_DIMS * _LANE_ALIGN or hidden % _LANE_ALIGN != 0:
        fits = False
    else:
        vmem_cap = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
        fits = scratch_bytes_16(hidden, 2, _SUBLANE_ALIGN) <= vmem_cap
    _SP_HIERRS_16_HIDDEN_FITS_CACHE[hidden] = fits
    return fits


def _sp_hierrs_fp8_mode() -> str:
    """Lossy FP8 wire mode for ``ErgoSPHierReduceScatter`` (default off).

    - ``"0"`` / ``"off"``: BF16 wire everywhere (default).
    - ``"routed"``: static FP8 wire only on routed MoE reduce-scatter (attn/shared BF16).
    - ``"routed_shared_dyn"`` / ``"shared_dyn"``: static FP8 on routed MoE + in-band
      E8M0 per-row dynamic FP8 on shared-expert reduce-scatter (dense/embed BF16).
    - ``"all_dyn"`` / ``"dynamic"`` / ``"dyn"``: in-band E8M0 per-row dynamic FP8
      wire on all 16-core ``hierrs_tc`` reduce-scatters (zero static-scale clipping).
    - ``"1"`` / ``"all"``: static FP8 wire on all ``hierrs_tc`` reduce-scatters.
    """
    raw = os.environ.get("ERGO_SP_HIERRS_FP8", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw == "routed":
        return "routed"
    if raw in ("routed_shared_dyn", "shared_dyn"):
        return "routed_shared_dyn"
    if raw in ("all_dyn", "dynamic", "dyn"):
        return "all_dyn"
    return "all"


def _sp_hierrs_fp8_scale() -> float:
    return float(os.environ.get("ERGO_SP_HIERRS_FP8_SCALE", "16.0"))


class ErgoSPHierReduceScatter:
    """Opt-in Pallas hierarchical reduce-scatter for Ergo SP prefill.

    - 8-core single-host TPU v7x (``4C_PAIR``: ``DP=1, TP=8, EP=8``): gated
      behind ``ERGO_SP_HIERRS_TC=1`` (default off). Replaces XLA RS at BF16
      ``T >= 1024`` (``% 1024 == 0``) with split-``H``
      ``reduce_scatter_stream_local``.
    - 16-core 2-host TPU v7x (``2x2x2``: ``DP=1, TP=16, EP=16``, including
      ``DCP=2`` Gray-code rank-ordered meshes): gated behind
      ``ERGO_SP_HIERRS_TC_16=1`` (default off). Replaces XLA RS at BF16
      ``T >= 512`` (``% 128 == 0``) with zero-pad 4-slot 3D streaming
      ``reduce_scatter_stream_16_local``.
    """

    def __init__(self) -> None:
        self.armed = False
        self._op: Any = None
        self._op_routed: Any = None
        self._op_shared: Any = None
        self._num_devices = 8

    @staticmethod
    def is_eligible(x: torch.Tensor, num_devices: int = 8) -> bool:
        from vllm_torchtpu.compilation import shape_variants

        if x.ndim != 2 or x.dtype != torch.bfloat16:
            return False
        hidden = x.shape[1]
        if not isinstance(hidden, int) or hidden <= 0:
            return False
        # Check VMEM fit on static hidden width first; avoid divmod() so
        # TorchDynamo traces rows symbolically without graph breaks.
        if num_devices == 16:
            if not _sp_hierrs_16_hidden_fits(hidden):
                return False
            if (
                torch.compiler.is_compiling()
                and not shape_variants.can_branch_on_token_count()
            ):
                return False
            rows = x.shape[0]
            return bool(rows >= 512 and rows % 128 == 0)

        if not _sp_hierrs_hidden_fits(hidden):
            return False
        if torch.compiler.is_compiling() and not shape_variants.can_branch_on_token_count():
            return False
        rows = x.shape[0]
        row_block = _sp_hierrs_stream_row_block()  # 1024 on 8-core TPU v7x
        return bool(rows >= row_block and rows % row_block == 0)

    @staticmethod
    def make_local_fn(
        order: tuple[int, ...],
        axis_name: str,
        mesh_to_phys_chip: tuple[int, ...] | None = None,
        *,
        fp8_comm: bool = False,
        fp8_dynamic: bool = False,
        fp8_static_scale: float = 16.0,
    ):
        """Build the ``shard_map`` local body (8c split-H or 16c 3D stream RS)."""
        import jax.numpy as jnp

        order_t = tuple(int(r) for r in order)
        num_devices = len(order_t)

        if num_devices == 16:
            from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream_16 import (
                reduce_scatter_stream_16_local,
                supports_stream_16,
            )

            dyn = bool(fp8_comm and fp8_dynamic)

            def _local_16(part: jax.Array) -> jax.Array:
                rows, hidden = part.shape
                itemsize = part.dtype.itemsize
                if supports_stream_16(
                    rows, hidden, itemsize, fp8_comm=fp8_comm, fp8_dynamic=dyn
                ):
                    return reduce_scatter_stream_16_local(
                        part,
                        axis_name=axis_name,
                        fp8_comm=fp8_comm,
                        fp8_dynamic=dyn,
                        fp8_static_scale=fp8_static_scale,
                        order=order_t,
                        mesh_to_phys_chip=mesh_to_phys_chip,
                    )
                sharded = jnp.concatenate(
                    [
                        part.reshape(num_devices, rows // num_devices, hidden)[r]
                        for r in order_t
                    ],
                    axis=0,
                )
                return jax.lax.psum_scatter(
                    sharded, axis_name, scatter_dimension=0, tiled=True
                )

            return _local_16

        from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream import (
            reduce_scatter_stream_local,
            supports_stream,
        )

        def _local(part: jax.Array) -> jax.Array:
            rows, hidden = part.shape
            itemsize = part.dtype.itemsize
            if supports_stream(rows, hidden, itemsize):
                return reduce_scatter_stream_local(
                    part,
                    axis_name=axis_name,
                    fp8_comm=fp8_comm,
                    fp8_static_scale=fp8_static_scale,
                    order=order_t,
                )
            if hidden % 2 == 0 and supports_stream(rows, hidden // 2, itemsize):
                half = hidden // 2
                out0 = reduce_scatter_stream_local(
                    part[:, :half],
                    axis_name=axis_name,
                    fp8_comm=fp8_comm,
                    fp8_static_scale=fp8_static_scale,
                    order=order_t,
                )
                out1 = reduce_scatter_stream_local(
                    part[:, half:],
                    axis_name=axis_name,
                    fp8_comm=fp8_comm,
                    fp8_static_scale=fp8_static_scale,
                    order=order_t,
                )
                return jnp.concatenate([out0, out1], axis=-1)
            sharded = jnp.concatenate(
                [
                    part.reshape(num_devices, rows // num_devices, hidden)[r]
                    for r in order_t
                ],
                axis=0,
            )
            return jax.lax.psum_scatter(
                sharded, axis_name, scatter_dimension=0, tiled=True
            )

        return _local

    def arm(self, device: torch.device) -> bool:
        """Build/reuse ``pallas::ergo_sp_hierrs_tc`` op. Collective over TP."""
        if self.armed or device.type != "tpu":
            return self.armed
        if not torch.distributed.is_initialized():
            return False

        from vllm.distributed import parallel_state

        from vllm_torchtpu.distributed.chip_topology import get_chip_topology
        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_rank_order,
            get_ep_group,
        )
        from vllm_torchtpu.kernels.collectives.hierrs_tc.wrapper import (
            mesh_to_phys_chip_from_device_ids,
            supports_chip_topology,
            supports_num_devices,
        )
        from vllm_torchtpu.logger import init_logger

        logger = init_logger(__name__)
        allow_16 = _sp_hierrs_16_enabled()
        tp = parallel_state.get_tp_group()
        dp = parallel_state.get_dp_group()
        ep = get_ep_group()
        reason: str | None = None
        if int(dp.world_size) != 1:
            reason = f"DP world_size={dp.world_size} != 1"
        elif ep is None:
            reason = "expert parallelism is off"
        elif not supports_num_devices(int(tp.world_size), allow_16=allow_16):
            reason = f"TP world_size={tp.world_size} unsupported (allow_16={allow_16})"
        elif tuple(int(r) for r in tp.ranks) != tuple(int(r) for r in ep.ranks):
            reason = "TP ranks differ from EP ranks"
        elif int(tp.world_size) != int(torch.distributed.get_world_size()):
            reason = "TP/EP group does not span world"
        else:
            topo = get_chip_topology()
            if topo is None:
                reason = "chip topology unknown"
            elif not supports_chip_topology(
                topo.num_chips, topo.cores_per_chip, allow_16=allow_16
            ):
                reason = (
                    f"topology {topo.num_chips}x{topo.cores_per_chip} unsupported "
                    f"(allow_16={allow_16})"
                )
            else:
                from jax.experimental.pallas import tpu as pltpu

                chip = pltpu.get_tpu_info().chip_version
                if chip != pltpu.ChipVersion.TPU_7X:
                    reason = f"chip version {chip} != TPU_7X"

        seen_reasons: list[str | None] = [None] * int(tp.world_size)
        torch.distributed.all_gather_object(seen_reasons, reason, group=tp.cpu_group)
        if any(r is not None for r in seen_reasons):
            logger.info("ERGO_SP_HIERRS_TC skipped: %s", seen_reasons)
            return False

        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        assert mesh is not None and order is not None
        ids = tuple(int(d.id) for d in mesh.devices.flat)
        num_devices = len(ids)
        m2p: tuple[int, ...] | None = None
        if num_devices == 16:
            try:
                m2p = mesh_to_phys_chip_from_device_ids(ids)
            except ValueError as exc:
                logger.warning(
                    "ERGO_SP_HIERRS_TC_16=1 skipped: invalid chip-paired mesh ids %s (%s)",
                    ids,
                    exc,
                )
                return False
        elif list(ids) != sorted(ids):
            logger.warning("ERGO_SP_HIERRS_TC=1 skipped: unsorted mesh ids %s", ids)
            return False

        tp_ranks = tuple(int(r) for r in tp.ranks)
        order_t = tuple(int(r) for r in order)
        fp8_mode = _sp_hierrs_fp8_mode()
        fp8_scale = _sp_hierrs_fp8_scale()

        def _get_or_build(fp8_flag: bool, *, fp8_dynamic: bool = False) -> Any:
            dyn = bool(fp8_flag and fp8_dynamic and num_devices == 16)
            cache_key = (
                tp_ranks,
                order_t,
                ids,
                fp8_flag,
                dyn,
                0.0 if (not fp8_flag or dyn) else fp8_scale,
            )
            cached_op = _SP_HIERRS_OP_CACHE.get(cache_key)
            if cached_op is not None:
                return cached_op
            from jax.sharding import PartitionSpec as P
            from torch_tpu._internal import pallas

            spec = P(EP_AXIS_NAME, None)
            local_fn = self.make_local_fn(
                order_t,
                EP_AXIS_NAME,
                mesh_to_phys_chip=m2p,
                fp8_comm=fp8_flag,
                fp8_dynamic=dyn,
                fp8_static_scale=fp8_scale,
            )

            def _fn(x: jax.Array) -> jax.Array:
                return jax.shard_map(
                    local_fn,
                    mesh=mesh,
                    in_specs=spec,
                    out_specs=spec,
                    check_vma=False,
                )(x)

            op_name = (
                "pallas::ergo_sp_hierrs_tc_16"
                if num_devices == 16
                else "pallas::ergo_sp_hierrs_tc"
            )
            if dyn:
                op_name = f"{op_name}_fp8_dyn"
            elif fp8_flag:
                op_name = f"{op_name}_fp8"
            built_op = pallas.jax_op(
                op_name,
                _fn,
                mesh=mesh,
                input_partition_specs=(spec,),
                output_partition_specs=(spec,),
            )
            built_op.register_fake(
                lambda x: x.new_empty((x.shape[0] // num_devices, x.shape[1]))
            )
            _SP_HIERRS_OP_CACHE[cache_key] = built_op
            return built_op

        if fp8_mode == "all":
            self._op = _get_or_build(True)
            self._op_routed = None
            self._op_shared = None
        elif fp8_mode == "all_dyn":
            self._op = _get_or_build(num_devices == 16, fp8_dynamic=True)
            self._op_routed = None
            self._op_shared = None
        elif fp8_mode == "routed_shared_dyn":
            self._op = _get_or_build(False)
            self._op_routed = _get_or_build(True)
            self._op_shared = (
                _get_or_build(True, fp8_dynamic=True) if num_devices == 16 else None
            )
        elif fp8_mode == "routed":
            self._op = _get_or_build(False)
            self._op_routed = _get_or_build(True)
            self._op_shared = None
        else:
            self._op = _get_or_build(False)
            self._op_routed = None
            self._op_shared = None
        self._num_devices = num_devices
        self.armed = True
        if num_devices == 16:
            logger.info_once(
                "ERGO_SP_HIERRS_TC_16 armed: 16c TPU v7x 3D kernel_stream_16 "
                "(order=%s, m2p=%s, fp8_mode=%s, fp8_scale=%.1f)",
                order_t,
                m2p,
                fp8_mode,
                fp8_scale,
            )
        else:
            logger.info_once(
                "ERGO_SP_HIERRS_TC armed: 8c TPU v7x split-H hierrs_tc stream "
                "(order=%s, fp8_mode=%s, fp8_scale=%.1f)",
                order_t,
                fp8_mode,
                fp8_scale,
            )
        return True

    def __call__(
        self, x: torch.Tensor, *, routed: bool = False, shared: bool = False
    ) -> torch.Tensor:
        from vllm.distributed import tensor_model_parallel_reduce_scatter

        x_c = x.contiguous()
        if routed and self._op_routed is not None:
            op = self._op_routed
        elif shared and self._op_shared is not None:
            op = self._op_shared
        else:
            op = self._op
        if (
            not self.armed
            or op is None
            or x_c.device.type != "tpu"
            or not self.is_eligible(x_c, num_devices=self._num_devices)
        ):
            return tensor_model_parallel_reduce_scatter(x_c, 0)
        return op(x_c)


_SP_ULYSSES_OP_CACHE: dict[tuple[Any, ...], Any] = {}
_SP_ULYSSES_FP8_OUT_OP_CACHE: dict[tuple[Any, ...], Any] = {}
_SP_ULYSSES_FP8_OUT_RAW4D_OP_CACHE: dict[tuple[Any, ...], Any] = {}
_SP_ULYSSES_QKV_OP_CACHE: dict[tuple[Any, ...], Any] = {}
_SP_ULYSSES_QKV_FSDP_OP_CACHE: dict[tuple[Any, ...], Any] = {}
_SP_ULYSSES_QKV_OWN_IS_K_TENSOR: torch.Tensor | None = None
_SP_OPT_BARRIER_QUAD_OP: Any = None


def _get_or_create_own_is_k_tensor(
    tp_rank: int, device: torch.device
) -> torch.Tensor:
    """Shared 1-element ``int32`` TP-rank parity tensor (0 ``partition_id``)."""
    global _SP_ULYSSES_QKV_OWN_IS_K_TENSOR
    if (
        _SP_ULYSSES_QKV_OWN_IS_K_TENSOR is None
        or _SP_ULYSSES_QKV_OWN_IS_K_TENSOR.device != device
    ):
        _SP_ULYSSES_QKV_OWN_IS_K_TENSOR = torch.tensor(
            [1 if int(tp_rank) % 2 == 0 else 0],
            dtype=torch.int32,
            device=device,
        )
    return _SP_ULYSSES_QKV_OWN_IS_K_TENSOR


def _get_sp_opt_barrier_quad_op() -> Any:
    """Lazily register ``pallas::ergo_sp_opt_barrier_quad`` custom op."""
    global _SP_OPT_BARRIER_QUAD_OP
    if _SP_OPT_BARRIER_QUAD_OP is None:
        from torch_tpu._internal import pallas
        from vllm_torchtpu.kernels.collectives.ulysses_fsdp_attn import (
            ulysses_fsdp_barrier_quad,
        )

        op = pallas.jax_op(
            "pallas::ergo_sp_opt_barrier_quad", ulysses_fsdp_barrier_quad
        )
        op.register_fake(
            lambda x0, x1, x2, x3: (
                torch.empty_like(x0),
                torch.empty_like(x1),
                torch.empty_like(x2),
                torch.empty_like(x3),
            )
        )
        _SP_OPT_BARRIER_QUAD_OP = op
    return _SP_OPT_BARRIER_QUAD_OP


def prebuild_sp_opt_barrier_quad() -> None:
    """Eagerly register ``pallas::ergo_sp_opt_barrier_quad`` outside ``torch.compile``."""
    _get_sp_opt_barrier_quad_op()


def sp_optimization_barrier_quad(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Atomic 4-tensor zero-copy ``lax.optimization_barrier`` for Barrier 3 + Wqkv FSDP."""
    if a.device.type != "tpu":
        return a, b, c, d
    return _get_sp_opt_barrier_quad_op()(a, b, c, d)


def sp_ulysses_qkv_fsdp_ag_enabled() -> bool:
    """``ERGO_PREFILL_ULYSSES_QKV_FSDP_AG`` (default off): 0-GB transient FSDP Weight-AG Ulysses Wqkv."""
    return os.environ.get(
        "ERGO_PREFILL_ULYSSES_QKV_FSDP_AG", "0"
    ).strip().lower() not in ("", "0", "false", "no", "off")


def sp_ulysses_qkv_fsdp_overlap_enabled() -> bool:
    """``ERGO_PREFILL_ULYSSES_QKV_FSDP_OVERLAP`` (default on when QKV FSDP AG is on)."""
    return os.environ.get(
        "ERGO_PREFILL_ULYSSES_QKV_FSDP_OVERLAP", "1"
    ).strip().lower() not in ("", "0", "false", "no", "off")


def sp_ulysses_wo_enabled() -> bool:
    """``ERGO_PREFILL_ULYSSES_WO`` (default off), read at model init."""
    return os.environ.get("ERGO_PREFILL_ULYSSES_WO", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def sp_replicated_shared_enabled() -> bool:
    """``ERGO_PREFILL_REPLICATED_SHARED`` (default off), read at model init.

    Replicates ``shared_up_proj`` and ``shared_down_proj`` on SP prefill so each
    rank runs the shared expert directly on its token shard ``x_sp [T/TP, H]``
    with zero ``shared_partial`` reduce-scatter and 16x smaller activations.
    """
    return os.environ.get("ERGO_PREFILL_REPLICATED_SHARED", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def sp_ulysses_wo_fp8_enabled() -> bool:
    """``ERGO_PREFILL_ULYSSES_WO_FP8`` (default off): per-row FP8 wire on Ulysses A2A."""
    return os.environ.get("ERGO_PREFILL_ULYSSES_WO_FP8", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def sp_ulysses_qkv_mode() -> str:
    """``ERGO_PREFILL_ULYSSES_QKV`` (default off): ``'off'``, ``'bf16'``, or ``'fp8'``."""
    raw = os.environ.get("ERGO_PREFILL_ULYSSES_QKV", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw in ("bf16", "1", "true", "yes", "on"):
        return "bf16"
    if raw == "fp8":
        return "fp8"
    raise ValueError(
        f"Unsupported ERGO_PREFILL_ULYSSES_QKV={raw!r}; expected off|bf16|fp8"
    )


def sp_ulysses_fast_permute_enabled() -> bool:
    """``ERGO_PREFILL_ULYSSES_FAST_PERMUTE`` (default off): Pallas DMA permute + mesh-ordered wo_rep."""
    return os.environ.get(
        "ERGO_PREFILL_ULYSSES_FAST_PERMUTE", "0"
    ).strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def sp_ulysses_cube3d_a2a_16_enabled() -> bool:
    """``ERGO_ULYSSES_CUBE3D_A2A_16`` (default off): 0-ULP 6-stage 4D-hypercube 16c Ulysses A2A."""
    return os.environ.get(
        "ERGO_ULYSSES_CUBE3D_A2A_16", "0"
    ).strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _resolve_ulysses_cube3d_m2p(
    ids: tuple[int, ...],
    tp: Any,
    logger: Any,
    tag: str,
) -> tuple[bool, tuple[int, ...] | None]:
    """Validate 16-core TPU7x 8x2 topology and ``mesh_to_phys_chip`` for Cube3D Ulysses."""
    from vllm_torchtpu.distributed.chip_topology import get_chip_topology
    from vllm_torchtpu.kernels.collectives.hierrs_tc.wrapper import (
        mesh_to_phys_chip_from_device_ids,
    )

    reason: str | None = None
    m2p: tuple[int, ...] | None = None
    if len(ids) != 16:
        reason = f"num_devices={len(ids)} != 16"
    else:
        topo = get_chip_topology()
        if topo is None:
            reason = "chip topology unknown"
        elif not (topo.num_chips == 8 and topo.cores_per_chip == 2):
            reason = f"topology {topo.num_chips}x{topo.cores_per_chip} != 8x2"
        else:
            from jax.experimental.pallas import tpu as pltpu

            chip = pltpu.get_tpu_info().chip_version
            if chip != pltpu.ChipVersion.TPU_7X:
                reason = f"chip version {chip} != TPU_7X"
            else:
                try:
                    m2p = mesh_to_phys_chip_from_device_ids(ids)
                except ValueError as exc:
                    reason = f"invalid chip-paired mesh ids {ids} ({exc})"
    seen: list[str | None] = [None] * int(tp.world_size)
    torch.distributed.all_gather_object(seen, reason, group=tp.cpu_group)
    if any(r is not None for r in seen):
        logger.info(
            "ERGO_ULYSSES_CUBE3D_A2A_16 (%s) fallback to XLA all_to_all: %s",
            tag,
            seen,
        )
        return False, None
    return True, m2p


def sp_prefill_halfcube_tp8_shared_enabled() -> bool:
    """``ERGO_PREFILL_HALFCUBE_TP8_SHARED`` (default off), read at model init.

    Opt-in R=2 Half-Cube TP=8 shared expert for SP prefill: stores a
    TP=8 shard (`shared_intermediate_size // 8 = 1024`, only `0.984 GiB/core`
    in FP8 vs `7.88 GiB/core` for full replication) replicated across the two
    physical Z-planes (`Host 0: ranks 0..7`, `Host 1: ranks 8..15`), unlocking
    zero-Z-RDMA `ERGO_R2_HALFCUBE_PREFILL_EP8=1` + `ERGO_HIERRS_8IN16_V3=1`
    with zero FSDP and zero `@pl.loop` compute kernels.
    """
    return os.environ.get(
        "ERGO_PREFILL_HALFCUBE_TP8_SHARED", "0"
    ).strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


class ErgoSPUlyssesA2A:
    """Opt-in P-ULYSSES-wo head->token all-to-all for Ergo SP prefill.

    Gated behind ``ERGO_PREFILL_ULYSSES_WO=1`` (default off). Turns the
    head-sharded attention output ``[T, num_heads * head_dim / N]`` into this
    rank's token shard with every head ``[T / N, num_heads * head_dim]`` (column
    blocks in TP-rank order), so a replicated ``wo`` replaces RowParallel ``wo``
    + reduce-scatter. Token ownership matches ``ErgoSPHierReduceScatter``.
    """

    def __init__(self) -> None:
        self.armed = False
        self._op: Any = None
        self._op_fp8_out: Any = None
        self._op_fp8_out_raw4d: Any = None
        self._num_devices = 8
        self.order: tuple[int, ...] = ()
        self.weight_in_mesh_order = False

    @property
    def num_devices(self) -> int:
        return self._num_devices

    def is_eligible(self, x: torch.Tensor) -> bool:
        from vllm_torchtpu.compilation import shape_variants

        if not self.armed or x.ndim != 2 or x.dtype != torch.bfloat16:
            return False
        if x.device.type != "tpu":
            return False
        if torch.compiler.is_compiling() and not shape_variants.can_branch_on_token_count():
            return False
        rows = x.shape[0]
        return bool(rows >= self._num_devices and rows % self._num_devices == 0)

    def can_forward_fp8(self, x: torch.Tensor) -> bool:
        """True iff fused E8M0-requant FP8 output is armed & shape-eligible."""
        if self._op_fp8_out is None or not self.is_eligible(x):
            return False
        rows = int(x.shape[0])
        width = int(x.shape[1])
        ts = rows // self._num_devices
        return bool(
            self._num_devices == 16
            and ts >= 128
            and ts % 32 == 0
            and width >= 128
            and width % 128 == 0
            and (width // 128) <= 8
        )

    def can_forward_fp8_raw4d(self, qkv: torch.Tensor, q_size: int) -> bool:
        """True iff raw-4D Ulysses WO FP8-out is armed & shape-eligible."""
        if self._op_fp8_out_raw4d is None or not self.is_eligible(qkv):
            return False
        rows = int(qkv.shape[0])
        width = int(q_size)
        ts = rows // self._num_devices
        return bool(
            self._num_devices == 16
            and ts >= 128
            and ts % 32 == 0
            and width >= 256
            and width % 256 == 0
            and (width // 128) <= 8
        )

    def arm(self, device: torch.device) -> bool:
        """Build/reuse ``pallas::ergo_sp_ulysses_a2a_*``. Collective over TP."""
        if self.armed or device.type != "tpu":
            return self.armed
        if not torch.distributed.is_initialized():
            return False

        from vllm.distributed import parallel_state

        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_rank_order,
            get_ep_group,
        )
        from vllm_torchtpu.kernels.collectives.ulysses_a2a import (
            make_ulysses_heads_to_tokens,
        )
        from vllm_torchtpu.logger import init_logger

        logger = init_logger(__name__)
        tp = parallel_state.get_tp_group()
        dp = parallel_state.get_dp_group()
        ep = get_ep_group()
        reason: str | None = None
        if int(dp.world_size) != 1:
            reason = f"DP world_size={dp.world_size} != 1"
        elif ep is None:
            reason = "expert parallelism is off"
        elif int(tp.world_size) not in (8, 16):
            reason = f"TP world_size={tp.world_size} not in (8, 16)"
        elif tuple(int(r) for r in tp.ranks) != tuple(int(r) for r in ep.ranks):
            reason = "TP ranks differ from EP ranks"
        elif int(tp.world_size) != int(torch.distributed.get_world_size()):
            reason = "TP/EP group does not span world"
        seen: list[str | None] = [None] * int(tp.world_size)
        torch.distributed.all_gather_object(seen, reason, group=tp.cpu_group)
        if any(r is not None for r in seen):
            logger.info("ERGO_PREFILL_ULYSSES_WO skipped: %s", seen)
            return False

        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        assert mesh is not None and order is not None
        ids = tuple(int(d.id) for d in mesh.devices.flat)
        num_devices = len(ids)
        order_t = tuple(int(r) for r in order)
        from vllm_torchtpu.kernels.collectives.ulysses_cube3d_16 import (
            ulysses_cube3d_fp8_wire_enabled,
            ulysses_cube3d_heads_to_tokens_16_fp8_out,
            ulysses_cube3d_heads_to_tokens_16_fp8_out_raw4d,
            ulysses_wo_fp8_out_enabled,
            ulysses_wo_raw_5d_enabled,
        )

        fp8_wire = sp_ulysses_wo_fp8_enabled()
        fast_permute = sp_ulysses_fast_permute_enabled()
        weight_in_mesh_order = fast_permute
        cube3d_16 = False
        cube3d_fp8_wire = False
        m2p: tuple[int, ...] | None = None
        if sp_ulysses_cube3d_a2a_16_enabled():
            want_cube3d_fp8 = ulysses_cube3d_fp8_wire_enabled(is_qkv=False)
            if fp8_wire and not want_cube3d_fp8:
                logger.info_once(
                    "ERGO_ULYSSES_CUBE3D_A2A_16 (WO) skipped because "
                    "ERGO_PREFILL_ULYSSES_WO_FP8=1 explicitly selects XLA FP8 wire "
                    "(set ERGO_ULYSSES_CUBE3D_FP8_WIRE=wo|all for Cube3D FP8 wire, "
                    "or ERGO_PREFILL_ULYSSES_WO_FP8=0 for 0-ULP BF16 Cube3D)"
                )
            else:
                cube3d_16, m2p = _resolve_ulysses_cube3d_m2p(
                    ids, tp, logger, "WO"
                )
                cube3d_fp8_wire = bool(cube3d_16 and want_cube3d_fp8)
        cache_key = (
            tuple(int(r) for r in tp.ranks),
            order_t,
            ids,
            fp8_wire,
            fast_permute,
            weight_in_mesh_order,
            cube3d_16,
            cube3d_fp8_wire,
            m2p,
        )
        op = _SP_ULYSSES_OP_CACHE.get(cache_key)
        if op is None:
            from jax.sharding import PartitionSpec as P
            from torch_tpu._internal import pallas

            spec = P(EP_AXIS_NAME, None)
            local_fn = make_ulysses_heads_to_tokens(
                order_t,
                EP_AXIS_NAME,
                fp8_wire=fp8_wire,
                fast_permute=fast_permute,
                weight_in_mesh_order=weight_in_mesh_order,
                cube3d_16=cube3d_16,
                cube3d_fp8_wire=cube3d_fp8_wire,
                mesh_to_phys_chip=m2p,
            )

            def _fn(x: jax.Array) -> jax.Array:
                return jax.shard_map(
                    local_fn, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False
                )(x)

            if cube3d_16:
                suffix = "_cube3d_fp8" if cube3d_fp8_wire else "_cube3d"
            else:
                suffix = "_fast" if fast_permute else ""
            op_name = (
                f"pallas::ergo_sp_ulysses_a2a_{num_devices}c_fp8{suffix}"
                if (fp8_wire and not cube3d_16)
                else f"pallas::ergo_sp_ulysses_a2a_{num_devices}c{suffix}"
            )
            op = pallas.jax_op(
                op_name,
                _fn,
                mesh=mesh,
                input_partition_specs=(spec,),
                output_partition_specs=(spec,),
            )
            op.register_fake(
                lambda x: x.new_empty(
                    (x.shape[0] // num_devices, x.shape[1] * num_devices)
                )
            )
            _SP_ULYSSES_OP_CACHE[cache_key] = op
        self._op = op
        self._op_fp8_out = None
        if cube3d_fp8_wire and num_devices == 16 and ulysses_wo_fp8_out_enabled():
            fp8_out_key = (
                tuple(int(r) for r in tp.ranks),
                order_t,
                ids,
                weight_in_mesh_order,
                m2p,
            )
            op_fp8 = _SP_ULYSSES_FP8_OUT_OP_CACHE.get(fp8_out_key)
            if op_fp8 is None:
                from jax.sharding import PartitionSpec as P
                from torch_tpu._internal import pallas

                spec = P(EP_AXIS_NAME, None)

                def _fn_fp8_out(x: jax.Array) -> tuple[jax.Array, jax.Array]:
                    return jax.shard_map(
                        lambda lx: ulysses_cube3d_heads_to_tokens_16_fp8_out(
                            lx,
                            order=order_t,
                            axis_name=EP_AXIS_NAME,
                            mesh_to_phys_chip=m2p,
                            weight_in_mesh_order=weight_in_mesh_order,
                        ),
                        mesh=mesh,
                        in_specs=spec,
                        out_specs=(spec, spec),
                        check_vma=False,
                    )(x)

                op_fp8 = pallas.jax_op(
                    f"pallas::ergo_sp_ulysses_a2a_{num_devices}c_cube3d_fp8_out",
                    _fn_fp8_out,
                    mesh=mesh,
                    input_partition_specs=(spec,),
                    output_partition_specs=(spec, spec),
                )
                op_fp8.register_fake(
                    lambda x: (
                        x.new_empty(
                            (x.shape[0] // num_devices, x.shape[1] * num_devices),
                            dtype=torch.uint8,
                        ),
                        x.new_empty(
                            (x.shape[0] // num_devices, 1),
                            dtype=torch.float32,
                        ),
                    )
                )
                _SP_ULYSSES_FP8_OUT_OP_CACHE[fp8_out_key] = op_fp8
            self._op_fp8_out = op_fp8
            if ulysses_wo_raw_5d_enabled():
                op_fp8_raw4d = _SP_ULYSSES_FP8_OUT_RAW4D_OP_CACHE.get(fp8_out_key)
                if op_fp8_raw4d is None:
                    from jax.sharding import PartitionSpec as P
                    from torch_tpu._internal import pallas

                    spec_in_4d = P(EP_AXIS_NAME, None, None, None)
                    spec_out_2d = P(EP_AXIS_NAME, None)

                    def _fn_fp8_out_raw4d(
                        x_4d: jax.Array,
                    ) -> tuple[jax.Array, jax.Array]:
                        return jax.shard_map(
                            lambda lx: ulysses_cube3d_heads_to_tokens_16_fp8_out_raw4d(
                                lx,
                                order=order_t,
                                axis_name=EP_AXIS_NAME,
                                mesh_to_phys_chip=m2p,
                                weight_in_mesh_order=weight_in_mesh_order,
                            ),
                            mesh=mesh,
                            in_specs=spec_in_4d,
                            out_specs=(spec_out_2d, spec_out_2d),
                            check_vma=False,
                        )(x_4d)

                    op_fp8_raw4d = pallas.jax_op(
                        f"pallas::ergo_sp_ulysses_a2a_{num_devices}c_cube3d_fp8_out_raw4d",
                        _fn_fp8_out_raw4d,
                        mesh=mesh,
                        input_partition_specs=(spec_in_4d,),
                        output_partition_specs=(spec_out_2d, spec_out_2d),
                    )
                    op_fp8_raw4d.register_fake(
                        lambda x: (
                            x.new_empty(
                                (
                                    x.shape[0] // num_devices,
                                    x.shape[1] * x.shape[2] * x.shape[3] * num_devices,
                                ),
                                dtype=torch.uint8,
                            ),
                            x.new_empty(
                                (x.shape[0] // num_devices, 1),
                                dtype=torch.float32,
                            ),
                        )
                    )
                    _SP_ULYSSES_FP8_OUT_RAW4D_OP_CACHE[fp8_out_key] = op_fp8_raw4d
                self._op_fp8_out_raw4d = op_fp8_raw4d
        self._num_devices = num_devices
        self.order = order_t
        self.weight_in_mesh_order = weight_in_mesh_order
        self.armed = True
        logger.info_once(
            "ERGO_PREFILL_ULYSSES_WO armed: %dc head->token all-to-all "
            "(order=%s, fp8_wire=%s, fast_permute=%s, weight_in_mesh_order=%s, "
            "cube3d_16=%s, cube3d_fp8_wire=%s, fp8_out=%s, m2p=%s)",
            num_devices,
            order_t,
            fp8_wire,
            fast_permute,
            weight_in_mesh_order,
            cube3d_16,
            cube3d_fp8_wire,
            self._op_fp8_out is not None,
            m2p,
        )
        return True

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        assert self.armed and self._op is not None
        return self._op(x.contiguous())

    def forward_fp8(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.armed and self._op_fp8_out is not None
        return self._op_fp8_out(x.contiguous())

    def forward_fp8_raw4d(self, x_4d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.armed and self._op_fp8_out_raw4d is not None
        return self._op_fp8_out_raw4d(x_4d)


class ErgoSPUlyssesQKVA2A:
    """Opt-in token->head QKV all-to-all + intra-chip K<->V ppermute for Ergo SP prefill.

    Gated behind ``ERGO_PREFILL_ULYSSES_QKV=bf16|fp8`` (default off). Replaces
    the 64x SP input all-gather + duplicated-KV ``QKVParallelLinear`` with a
    replicated zero-duplicate ``wqkv_rep`` on each rank's SP token shard
    ``[T/N, H] -> [T/N, N*(q+kv)]``, followed by a single uniform all-to-all
    and an intra-chip ``ppermute`` exchanging K and V between adjacent same-chip
    ranks sharing a KV head.
    """

    def __init__(
        self,
        total_num_heads: int,
        total_num_kv_heads: int,
        head_dim: int,
        mode: str,
    ) -> None:
        self.armed = False
        self._op: Any = None
        self._own_is_k: torch.Tensor | None = None
        self._total_num_heads = int(total_num_heads)
        self._total_num_kv_heads = int(total_num_kv_heads)
        self._head_dim = int(head_dim)
        self.mode = mode
        self._num_devices = 16
        self.order: tuple[int, ...] = ()
        self.q_per_rank = 0
        self.kv_per_rank = 0

    @property
    def num_devices(self) -> int:
        return self._num_devices

    def arm(self, device: torch.device) -> bool:
        """Build/reuse ``pallas::ergo_sp_ulysses_qkv_a2a_*``. Collective over TP."""
        if self.armed or device.type != "tpu" or self.mode == "off":
            return self.armed
        if not torch.distributed.is_initialized():
            return False

        from vllm.distributed import parallel_state

        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_rank_order,
            get_ep_group,
        )
        from vllm_torchtpu.kernels.collectives.ulysses_a2a import (
            make_ulysses_tokens_to_qkv_2rep,
            validate_ulysses_qkv_2rep_order,
        )
        from vllm_torchtpu.logger import init_logger

        logger = init_logger(__name__)
        tp = parallel_state.get_tp_group()
        dp = parallel_state.get_dp_group()
        ep = get_ep_group()
        tp_size = int(tp.world_size)
        reason: str | None = None
        if int(dp.world_size) != 1:
            reason = f"DP world_size={dp.world_size} != 1"
        elif ep is None:
            reason = "expert parallelism is off"
        elif tp_size not in (8, 16):
            reason = f"TP world_size={tp_size} not in (8, 16)"
        elif tuple(int(r) for r in tp.ranks) != tuple(int(r) for r in ep.ranks):
            reason = "TP ranks differ from EP ranks"
        elif tp_size != int(torch.distributed.get_world_size()):
            reason = "TP/EP group does not span world"
        elif self._total_num_heads % tp_size != 0:
            reason = (
                f"num_attention_heads={self._total_num_heads} not divisible by "
                f"tp_size={tp_size}"
            )
        elif tp_size != 2 * self._total_num_kv_heads:
            reason = (
                f"requires 2x KV replication (tp_size={tp_size} != "
                f"2 * num_kv_heads={2 * self._total_num_kv_heads})"
            )
        seen: list[str | None] = [None] * tp_size
        torch.distributed.all_gather_object(seen, reason, group=tp.cpu_group)
        if any(r is not None for r in seen):
            logger.info("ERGO_PREFILL_ULYSSES_QKV skipped: %s", seen)
            return False

        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        assert mesh is not None and order is not None
        ids = tuple(int(d.id) for d in mesh.devices.flat)
        num_devices = len(ids)
        order_t = tuple(int(r) for r in order)
        pair_ok = (
            num_devices == tp_size
            and validate_ulysses_qkv_2rep_order(order_t)
        )
        pair_seen: list[bool] = [False] * tp_size
        torch.distributed.all_gather_object(pair_seen, pair_ok, group=tp.cpu_group)
        if not all(pair_seen):
            logger.info(
                "ERGO_PREFILL_ULYSSES_QKV skipped: order=%s pairs do not match "
                "intra-chip (2k, 2k+1) KV partners",
                order_t,
            )
            return False

        from vllm_torchtpu.kernels.collectives.ulysses_cube3d_16 import (
            ulysses_cube3d_fp8_wire_enabled,
        )

        q_per_rank = (self._total_num_heads // num_devices) * self._head_dim
        kv_per_rank = self._head_dim
        fp8_wire = self.mode == "fp8"
        fast_permute = sp_ulysses_fast_permute_enabled()
        cube3d_16 = False
        cube3d_fp8_wire = False
        m2p: tuple[int, ...] | None = None
        if sp_ulysses_cube3d_a2a_16_enabled():
            want_cube3d_fp8 = ulysses_cube3d_fp8_wire_enabled(is_qkv=True)
            if fp8_wire and not want_cube3d_fp8:
                logger.info_once(
                    "ERGO_ULYSSES_CUBE3D_A2A_16 (QKV) skipped because "
                    "ERGO_PREFILL_ULYSSES_QKV=fp8 explicitly selects XLA FP8 wire "
                    "(set ERGO_ULYSSES_CUBE3D_FP8_WIRE=all for Cube3D FP8 wire, "
                    "or ERGO_PREFILL_ULYSSES_QKV=bf16 for 0-ULP BF16 Cube3D)"
                )
            else:
                cube3d_16, m2p = _resolve_ulysses_cube3d_m2p(
                    ids, tp, logger, "QKV"
                )
                cube3d_fp8_wire = bool(cube3d_16 and want_cube3d_fp8)
        cache_key = (
            tuple(int(r) for r in tp.ranks),
            order_t,
            ids,
            q_per_rank,
            kv_per_rank,
            fp8_wire,
            fast_permute,
            cube3d_16,
            cube3d_fp8_wire,
            m2p,
        )
        op = _SP_ULYSSES_QKV_OP_CACHE.get(cache_key)
        if op is None:
            from jax.sharding import PartitionSpec as P
            from torch_tpu._internal import pallas

            spec = P(EP_AXIS_NAME, None)
            flag_spec = P(EP_AXIS_NAME)
            local_fn = make_ulysses_tokens_to_qkv_2rep(
                order_t,
                EP_AXIS_NAME,
                q_per_rank,
                kv_per_rank,
                fp8_wire=fp8_wire,
                weight_in_mesh_order=True,
                fast_permute=fast_permute,
                cube3d_16=cube3d_16,
                cube3d_fp8_wire=cube3d_fp8_wire,
                mesh_to_phys_chip=m2p,
            )

            def _fn(x: jax.Array, own_is_k_1d: jax.Array) -> jax.Array:
                return jax.shard_map(
                    local_fn,
                    mesh=mesh,
                    in_specs=(spec, flag_spec),
                    out_specs=spec,
                    check_vma=False,
                )(x, own_is_k_1d)

            if cube3d_16:
                suffix = "_cube3d_fp8" if cube3d_fp8_wire else "_cube3d"
            else:
                suffix = "_fast" if fast_permute else ""
            op_name = (
                f"pallas::ergo_sp_ulysses_qkv_a2a_{num_devices}c_{self.mode}{suffix}"
            )
            out_cols = q_per_rank + 2 * kv_per_rank
            op = pallas.jax_op(
                op_name,
                _fn,
                mesh=mesh,
                input_partition_specs=(spec, flag_spec),
                output_partition_specs=(spec,),
            )
            op.register_fake(
                lambda x, own_is_k_1d, n=num_devices, oc=out_cols: x.new_empty(
                    (x.shape[0] * n, oc)
                )
            )
            _SP_ULYSSES_QKV_OP_CACHE[cache_key] = op
        self._own_is_k = _get_or_create_own_is_k_tensor(tp.rank_in_group, device)
        self._op = op
        self._num_devices = num_devices
        self.order = order_t
        self.q_per_rank = q_per_rank
        self.kv_per_rank = kv_per_rank
        self.armed = True
        logger.info_once(
            "ERGO_PREFILL_ULYSSES_QKV armed: %dc token->qkv all-to-all + "
            "intra-chip ppermute (mode=%s, fast_permute=%s, cube3d_16=%s, "
            "cube3d_fp8_wire=%s, m2p=%s, q=%d, kv=%d, order=%s)",
            num_devices,
            self.mode,
            fast_permute,
            cube3d_16,
            cube3d_fp8_wire,
            m2p,
            q_per_rank,
            kv_per_rank,
            order_t,
        )
        return True

    def retain(self, out: torch.Tensor) -> torch.Tensor:
        """Keep ``_own_is_k`` lifted at identical FX placeholder order across
        SP and decode ``shape_variants`` traces at zero runtime cost."""
        if self._own_is_k is None:
            return out
        v = self._own_is_k[0]
        return out + (v - v).to(out.dtype)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        assert self.armed and self._op is not None and self._own_is_k is not None
        return self._op(x.contiguous(), self._own_is_k)


class ErgoSPUlyssesQKVFSDP:
    """0-GB Permanent-HBM Transient FSDP Weight-AG Ulysses ``Wqkv``.

    Gated behind ``ERGO_PREFILL_ULYSSES_QKV_FSDP_AG=1`` (default off). All-gathers
    local TP-sharded ``self.wqkv.weight`` ``(H, q+2*kv) f8e4m3fn`` + ``weight_scale``
    into transient mesh-ordered ``(H, N*(q+kv)) u8`` (80 MiB) + ``(N*(q+kv),) f32``,
    deleting 64x permanent ``wqkv_rep`` (5.08 GiB/core).
    """

    def __init__(
        self,
        total_num_heads: int,
        total_num_kv_heads: int,
        head_dim: int,
    ) -> None:
        self.armed = False
        self.overlap_armed = False
        self._op_ag_weights: Any = None
        self._op_compute_prequant: Any = None
        self._op_compute_bf16_w8a16: Any = None
        self._op_compute_bf16_fp8: Any = None
        self._own_is_k: torch.Tensor | None = None
        self._total_num_heads = int(total_num_heads)
        self._total_num_kv_heads = int(total_num_kv_heads)
        self._head_dim = int(head_dim)
        self._num_devices = 16
        self.q_per_rank = 0
        self.kv_per_rank = 0

    @property
    def num_devices(self) -> int:
        return self._num_devices

    def arm(self, device: torch.device) -> bool:
        if self.armed or device.type != "tpu":
            return self.armed
        if not torch.distributed.is_initialized():
            return False

        from vllm.distributed import parallel_state

        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_rank_order,
            get_ep_group,
        )
        from vllm_torchtpu.kernels.collectives.shared_fsdp_mlp import (
            fsdp_weight_ag_s32_enabled,
        )
        from vllm_torchtpu.kernels.collectives.ulysses_a2a import (
            validate_ulysses_qkv_2rep_order,
        )
        from vllm_torchtpu.kernels.collectives.ulysses_fsdp_attn import (
            make_ulysses_wqkv_fsdp_ag,
            ulysses_wqkv_compute_bf16,
            ulysses_wqkv_compute_prequant,
            wqkv_fsdp_single_ag_dma_slice_enabled,
        )
        from vllm_torchtpu.logger import init_logger

        logger = init_logger(__name__)
        tp = parallel_state.get_tp_group()
        dp = parallel_state.get_dp_group()
        ep = get_ep_group()
        tp_size = int(tp.world_size)
        reason: str | None = None
        if int(dp.world_size) != 1:
            reason = f"DP world_size={dp.world_size} != 1"
        elif ep is None:
            reason = "expert parallelism is off"
        elif tp_size not in (8, 16):
            reason = f"TP world_size={tp_size} not in (8, 16)"
        elif tuple(int(r) for r in tp.ranks) != tuple(int(r) for r in ep.ranks):
            reason = "TP ranks differ from EP ranks"
        elif tp_size != int(torch.distributed.get_world_size()):
            reason = "TP/EP group does not span world"
        elif self._total_num_heads % tp_size != 0:
            reason = (
                f"num_attention_heads={self._total_num_heads} not divisible by "
                f"tp_size={tp_size}"
            )
        elif tp_size != 2 * self._total_num_kv_heads:
            reason = (
                f"requires 2x KV replication (tp_size={tp_size} != "
                f"2 * num_kv_heads={2 * self._total_num_kv_heads})"
            )
        seen: list[str | None] = [None] * tp_size
        torch.distributed.all_gather_object(seen, reason, group=tp.cpu_group)
        if any(r is not None for r in seen):
            logger.info("ERGO_PREFILL_ULYSSES_QKV_FSDP_AG skipped: %s", seen)
            return False

        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        assert mesh is not None and order is not None
        ids = tuple(int(d.id) for d in mesh.devices.flat)
        num_devices = len(ids)
        order_t = tuple(int(r) for r in order)
        pair_ok = num_devices == tp_size and validate_ulysses_qkv_2rep_order(order_t)
        pair_seen: list[bool] = [False] * tp_size
        torch.distributed.all_gather_object(pair_seen, pair_ok, group=tp.cpu_group)
        if not all(pair_seen):
            logger.info(
                "ERGO_PREFILL_ULYSSES_QKV_FSDP_AG skipped: invalid KV pair order=%s",
                order_t,
            )
            return False

        q_per_rank = (self._total_num_heads // num_devices) * self._head_dim
        kv_per_rank = self._head_dim
        use_overlap = sp_ulysses_qkv_fsdp_overlap_enabled()
        use_s32 = fsdp_weight_ag_s32_enabled()
        single_ag_dma = bool(use_s32 and wqkv_fsdp_single_ag_dma_slice_enabled())
        cache_key = (
            tuple(int(r) for r in tp.ranks),
            ids,
            q_per_rank,
            kv_per_rank,
            use_s32,
            single_ag_dma,
        )
        cached = _SP_ULYSSES_QKV_FSDP_OP_CACHE.get(cache_key)
        if cached is None:
            from jax.sharding import PartitionSpec as P
            from torch_tpu._internal import pallas

            spec2 = P(EP_AXIS_NAME, None)
            spec1 = P(EP_AXIS_NAME)
            rep2 = P(None, None)
            rep1 = P(None)
            # own_is_k_1d is LAST so Layer 0 lifts (wqkv.weight, wqkv.weight_scale,
            # _own_is_k) in the exact same FX placeholder order as decode.
            ag_in_specs = (spec1, spec2, spec1, spec1)
            ag_out_specs = (rep2, rep1)
            local_ag = make_ulysses_wqkv_fsdp_ag(
                EP_AXIS_NAME,
                q_per_rank=q_per_rank,
                kv_per_rank=kv_per_rank,
                use_s32=use_s32,
                single_ag_dma_slice=single_ag_dma,
            )
            sharded_ag = jax.shard_map(
                local_ag,
                mesh=mesh,
                in_specs=ag_in_specs,
                out_specs=ag_out_specs,
                check_vma=False,
            )

            def _fn_ag(
                ag_gate: jax.Array,
                w_qkv: jax.Array,
                s_qkv: jax.Array,
                own_is_k_1d: jax.Array,
            ) -> tuple[jax.Array, jax.Array]:
                return sharded_ag(ag_gate, w_qkv, s_qkv, own_is_k_1d)

            s32_tag = (
                "_s32_sdma"
                if single_ag_dma
                else ("_s32" if use_s32 else "")
            )
            full_cols = num_devices * (q_per_rank + kv_per_rank)
            op_ag = pallas.jax_op(
                f"pallas::ergo_sp_ulysses_wqkv_fsdp_ag_{num_devices}c{s32_tag}",
                _fn_ag,
                mesh=mesh,
                input_partition_specs=ag_in_specs,
                output_partition_specs=ag_out_specs,
            )
            op_ag.register_fake(
                lambda ag_gate, w_qkv, s_qkv, own_is_k_1d, fc=full_cols, s32=use_s32, sdma=single_ag_dma: (
                    w_qkv.new_empty(
                        (
                            (w_qkv.shape[0] // 4 + 8)
                            if sdma
                            else (w_qkv.shape[0] // 4 if s32 else w_qkv.shape[0]),
                            fc,
                        ),
                        dtype=torch.int32 if s32 else torch.uint8,
                    ),
                    s_qkv.new_empty((fc,), dtype=s_qkv.dtype),
                )
            )

            op_preq = pallas.jax_op(
                f"pallas::ergo_sp_ulysses_wqkv_fsdp_compute_prequant{s32_tag}",
                ulysses_wqkv_compute_prequant,
            )
            op_preq.register_fake(
                lambda x_q, x_s, w_u8, s_f: x_q.new_empty(
                    (x_q.shape[0], w_u8.shape[1]), dtype=torch.bfloat16
                )
            )

            def _fn_bf16_w8a16(
                x: jax.Array, w_u8: jax.Array, s_f: jax.Array
            ) -> jax.Array:
                return ulysses_wqkv_compute_bf16(
                    x, w_u8, s_f, quantize_activation=False
                )

            op_bf16_w8a16 = pallas.jax_op(
                f"pallas::ergo_sp_ulysses_wqkv_fsdp_compute_bf16_w8a16{s32_tag}",
                _fn_bf16_w8a16,
            )
            op_bf16_w8a16.register_fake(
                lambda x, w_u8, s_f: x.new_empty(
                    (x.shape[0], w_u8.shape[1]), dtype=x.dtype
                )
            )

            def _fn_bf16_fp8(
                x: jax.Array, w_u8: jax.Array, s_f: jax.Array
            ) -> jax.Array:
                return ulysses_wqkv_compute_bf16(
                    x, w_u8, s_f, quantize_activation=True
                )

            op_bf16_fp8 = pallas.jax_op(
                f"pallas::ergo_sp_ulysses_wqkv_fsdp_compute_bf16_fp8{s32_tag}",
                _fn_bf16_fp8,
            )
            op_bf16_fp8.register_fake(
                lambda x, w_u8, s_f: x.new_empty(
                    (x.shape[0], w_u8.shape[1]), dtype=x.dtype
                )
            )

            cached = (op_ag, op_preq, op_bf16_w8a16, op_bf16_fp8)
            _SP_ULYSSES_QKV_FSDP_OP_CACHE[cache_key] = cached

        (
            self._op_ag_weights,
            self._op_compute_prequant,
            self._op_compute_bf16_w8a16,
            self._op_compute_bf16_fp8,
        ) = cached
        self._own_is_k = _get_or_create_own_is_k_tensor(tp.rank_in_group, device)
        self._num_devices = num_devices
        self.q_per_rank = q_per_rank
        self.kv_per_rank = kv_per_rank
        self.armed = True
        self.overlap_armed = bool(use_overlap)
        if self.overlap_armed:
            prebuild_sp_opt_barrier_quad()
        logger.info_once(
            "ERGO_PREFILL_ULYSSES_QKV_FSDP_AG armed: %dc transient FP8 weight-AG "
            "Ulysses Wqkv (overlap=%s, q=%d, kv=%d, 0 GB perm HBM, 80 MiB transient)",
            num_devices,
            self.overlap_armed,
            q_per_rank,
            kv_per_rank,
        )
        return True

    def ag_weights(
        self,
        ag_gate: torch.Tensor,
        w_qkv: torch.Tensor,
        s_qkv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert (
            self.armed
            and self._op_ag_weights is not None
            and self._own_is_k is not None
        )
        return self._op_ag_weights(
            ag_gate.contiguous(), w_qkv, s_qkv, self._own_is_k
        )

    def compute_prequant(
        self,
        x_q_sp: torch.Tensor,
        x_scale_sp: torch.Tensor,
        w_full_u8: torch.Tensor,
        s_full: torch.Tensor,
    ) -> torch.Tensor:
        assert self.armed and self._op_compute_prequant is not None
        return self._op_compute_prequant(
            x_q_sp.contiguous(), x_scale_sp.contiguous(), w_full_u8, s_full
        )

    def compute_bf16(
        self,
        x_sp: torch.Tensor,
        w_full_u8: torch.Tensor,
        s_full: torch.Tensor,
        *,
        quantize_activation: bool = False,
    ) -> torch.Tensor:
        op = (
            self._op_compute_bf16_fp8
            if quantize_activation
            else self._op_compute_bf16_w8a16
        )
        assert self.armed and op is not None
        return op(x_sp.contiguous(), w_full_u8, s_full)


_SP_HIDDEN_EMBED_OP_CACHE: dict[tuple[Any, ...], Any] = {}


def hidden_sharded_embed_enabled() -> bool:
    """``ERGO_HIDDEN_SHARDED_EMBED`` (default off): hidden-dim sharded ``embed_tokens``."""
    return os.environ.get("ERGO_HIDDEN_SHARDED_EMBED", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


class ErgoSPHiddenEmbedA2A:
    """Opt-in lossless hidden->token all-to-all for ``ERGO_HIDDEN_SHARDED_EMBED=1``.

    Reuses ``make_ulysses_heads_to_tokens(order, EP_AXIS_NAME, fp8_wire=False)``
    to turn each TP rank's ``[T, H / N]`` local hidden-sharded embedding into
    its SP token shard ``[T / N, H]`` with column blocks restored to exact
    TP-rank order (even on non-identity live TPU7x ``ep_rank_order`` meshes).
    Supports both BF16 (``ERGO_SP_EMBED_RS=bf16``) and FP32 (0-ULP FP32).
    """

    def __init__(self) -> None:
        self.armed = False
        self._op_bf16: Any = None
        self._op_f32: Any = None
        self._num_devices = 16
        self.order: tuple[int, ...] = ()

    @property
    def num_devices(self) -> int:
        return self._num_devices

    def arm(self, device: torch.device) -> bool:
        """Build/reuse ``pallas::ergo_sp_hidden_embed_a2a_*``. Collective over TP."""
        if self.armed or device.type != "tpu":
            return self.armed
        if not torch.distributed.is_initialized():
            return False

        from vllm.distributed import parallel_state

        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_rank_order,
            get_ep_group,
        )
        from vllm_torchtpu.kernels.collectives.ulysses_a2a import (
            make_ulysses_heads_to_tokens,
        )
        from vllm_torchtpu.logger import init_logger

        logger = init_logger(__name__)
        tp = parallel_state.get_tp_group()
        dp = parallel_state.get_dp_group()
        ep = get_ep_group()
        reason: str | None = None
        if int(dp.world_size) != 1:
            reason = f"DP world_size={dp.world_size} != 1"
        elif ep is None:
            reason = "expert parallelism is off"
        elif int(tp.world_size) not in (8, 16):
            reason = f"TP world_size={tp.world_size} not in (8, 16)"
        elif tuple(int(r) for r in tp.ranks) != tuple(int(r) for r in ep.ranks):
            reason = "TP ranks differ from EP ranks"
        elif int(tp.world_size) != int(torch.distributed.get_world_size()):
            reason = "TP/EP group does not span world"
        seen: list[str | None] = [None] * int(tp.world_size)
        torch.distributed.all_gather_object(seen, reason, group=tp.cpu_group)
        if any(r is not None for r in seen):
            logger.info("ERGO_HIDDEN_SHARDED_EMBED SP A2A skipped: %s", seen)
            return False

        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        assert mesh is not None and order is not None
        ids = tuple(int(d.id) for d in mesh.devices.flat)
        num_devices = len(ids)
        order_t = tuple(int(r) for r in order)
        tp_ranks = tuple(int(r) for r in tp.ranks)

        cube3d_bf16 = False
        m2p_embed: tuple[int, ...] | None = None
        if sp_ulysses_cube3d_a2a_16_enabled():
            cube3d_bf16, m2p_embed = _resolve_ulysses_cube3d_m2p(
                ids, tp, logger, "EMBED"
            )

        def _get_or_build(dtype_tag: str) -> Any:
            use_cube3d = bool(cube3d_bf16 and dtype_tag == "bf16")
            cache_key = (
                tp_ranks,
                order_t,
                ids,
                dtype_tag,
                use_cube3d,
                m2p_embed if use_cube3d else None,
            )
            op = _SP_HIDDEN_EMBED_OP_CACHE.get(cache_key)
            if op is not None:
                return op
            from jax.sharding import PartitionSpec as P
            from torch_tpu._internal import pallas

            spec = P(EP_AXIS_NAME, None)
            local_fn = make_ulysses_heads_to_tokens(
                order_t,
                EP_AXIS_NAME,
                fp8_wire=False,
                weight_in_mesh_order=False,
                cube3d_16=use_cube3d,
                cube3d_fp8_wire=False,
                mesh_to_phys_chip=m2p_embed if use_cube3d else None,
            )

            def _fn(x: jax.Array) -> jax.Array:
                return jax.shard_map(
                    local_fn, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False
                )(x)

            suffix = "_cube3d" if use_cube3d else ""
            op = pallas.jax_op(
                f"pallas::ergo_sp_hidden_embed_a2a_{num_devices}c_{dtype_tag}{suffix}",
                _fn,
                mesh=mesh,
                input_partition_specs=(spec,),
                output_partition_specs=(spec,),
            )
            op.register_fake(
                lambda x, n=num_devices: x.new_empty(
                    (x.shape[0] // n, x.shape[1] * n)
                )
            )
            _SP_HIDDEN_EMBED_OP_CACHE[cache_key] = op
            return op

        self._op_bf16 = _get_or_build("bf16")
        self._op_f32 = _get_or_build("f32")
        self._num_devices = num_devices
        self.order = order_t
        self.armed = True
        logger.info_once(
            "ERGO_HIDDEN_SHARDED_EMBED SP A2A armed: %dc hidden->token all-to-all (order=%s)",
            num_devices,
            order_t,
        )
        return True

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        assert self.armed
        op = self._op_bf16 if x.dtype == torch.bfloat16 else self._op_f32
        assert op is not None
        return op(x.contiguous())


class ErgoHiddenShardedEmbedding(nn.Module):
    """Hidden-dim TP-sharded token embedding (``ERGO_HIDDEN_SHARDED_EMBED=1``).

    Shards ``[vocab_size, hidden_size]`` along ``dim=1`` into
    ``[vocab_size, hidden_size // tp_size]`` (identical HBM footprint to
    ``VocabParallelEmbedding``, 0 extra HBM). Every rank gathers the exact same
    token IDs (eliminating BPE vocab-skew across ranks and cutting gather volume
    by ``tp_size``x):
    - ``forward(input_ids)`` returns full replicated ``[..., hidden_size]`` via
      ``tensor_model_parallel_all_gather(dim=-1)`` so both target decode AND
      shared DSpark draft ``embed_tokens`` stay 0-ULP bit-exact.
    - ``forward_local(input_ids)`` returns ``[..., hidden_size // tp_size]`` so
      SP prefill can run a single lossless ``ErgoSPHiddenEmbedA2A`` all-to-all
      directly into ``[T / tp_size, hidden_size]`` (~0.40 ms vs 6.35 ms @ 25.6K).
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        params_dtype: torch.dtype = torch.float32,
        prefix: str = "",
    ) -> None:
        super().__init__()
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )
        from vllm.model_executor.utils import set_weight_attrs

        self.prefix = prefix
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.tp_rank = int(get_tensor_model_parallel_rank())
        self.tp_size = int(get_tensor_model_parallel_world_size())
        if self.embedding_dim % self.tp_size != 0:
            raise ValueError(
                f"embedding_dim={self.embedding_dim} must be divisible by "
                f"tp_size={self.tp_size}"
            )
        self.local_hidden_size = self.embedding_dim // self.tp_size
        self.col_start = self.tp_rank * self.local_hidden_size
        self.weight = nn.Parameter(
            torch.empty(
                self.num_embeddings, self.local_hidden_size, dtype=params_dtype
            ),
            requires_grad=False,
        )
        set_weight_attrs(self.weight, {"weight_loader": self.weight_loader})

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        rows = int(loaded_weight.shape[0])
        if rows > self.num_embeddings:
            raise ValueError(
                f"Loaded embed_tokens rows={rows} > num_embeddings={self.num_embeddings}"
            )
        shard = loaded_weight.narrow(1, self.col_start, self.local_hidden_size)
        if rows < self.num_embeddings:
            param.data.zero_()
            param.data[:rows].copy_(shard)
        else:
            assert param.size() == shard.size(), (
                f"embed_tokens shard shape mismatch: param={param.size()} vs shard={shard.size()}"
            )
            param.data.copy_(shard)

    def forward_local(self, input_ids: torch.Tensor) -> torch.Tensor:
        invalid = (input_ids < 0) | (input_ids >= self.num_embeddings)
        safe_ids = input_ids.masked_fill(invalid, 0)
        local = F.embedding(safe_ids, self.weight)
        return local.masked_fill(invalid.unsqueeze(-1), 0)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        local = self.forward_local(input_ids)
        if self.tp_size == 1:
            return local
        assert _tp_all_gather is not None, "vllm.distributed is required for tp_size > 1"
        return _tp_all_gather(local.contiguous(), dim=-1)


_SP_HIERAG_OP_CACHE: dict[tuple[Any, ...], dict[Any, Any]] = {}


def sp_hierag_fused_dequant_enabled() -> bool:
    """``ERGO_SP_HIERAG_FUSED_DEQUANT`` (default off): 0-ULP fused FP8->BF16 dequant in hier_ag."""
    return os.environ.get("ERGO_SP_HIERAG_FUSED_DEQUANT", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


class ErgoSPHierAllGather:
    """Opt-in 0-ULP bit-exact 16-core 3D VMEM streaming All-Gather for SP prefill.

    Gated strictly behind ``ERGO_SP_HIERAG_TC_16=1`` (default OFF). Replaces
    XLA ``all_gather`` on 16-device ``2x2x2`` TPU v7x meshes for both BF16 MoE
    SP gathers (``[T/16, 8192] -> [T, 8192]``) and U8/FP8 attention/dense-MLP
    SP gathers, using ``kernel_ag_stream_16`` with exact physical ``m2p`` 1-hop
    ICI routing and zero external padding. Falls back to XLA ``all_gather`` for
    ineligible shapes (e.g. ``[T/16, 1]`` FP8 row scales or ``T < 512``).
    """

    def __init__(self) -> None:
        self.armed = False
        self._op_bf16: Any = None
        self._op_u8: Any = None
        self._op_fp8: Any = None
        self._op_u8_dequant: Any = None
        self._num_devices = 16

    @staticmethod
    def is_eligible(x: torch.Tensor) -> bool:
        """Whether ``x`` can use 16-core ``kernel_ag_stream_16``."""
        from vllm_torchtpu.compilation import shape_variants

        if x.ndim != 2 or x.dtype not in (
            torch.bfloat16,
            torch.uint8,
            torch.float8_e4m3fn,
        ):
            return False
        hidden = int(x.shape[1])
        if not _sp_hierrs_16_hidden_fits(hidden):
            return False
        if (
            torch.compiler.is_compiling()
            and not shape_variants.can_branch_on_token_count()
        ):
            return False
        chunk_rows = x.shape[0]
        return bool(chunk_rows >= 32 and chunk_rows % 8 == 0)

    @staticmethod
    def is_dequant_eligible(x_u8: torch.Tensor, x_scale: torch.Tensor) -> bool:
        """Whether ``(x_u8, x_scale)`` can use dual-output fused-dequant AG."""
        from vllm_torchtpu.compilation import shape_variants
        from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_ag_stream_16 import (
            supports_ag_dequant_16,
        )

        if (
            x_u8.ndim != 2
            or x_u8.dtype != torch.uint8
            or x_scale.ndim != 2
            or x_scale.dtype != torch.float32
            or x_scale.shape != (x_u8.shape[0], 1)
        ):
            return False
        hidden = int(x_u8.shape[1])
        if not _sp_hierrs_16_hidden_fits(hidden):
            return False
        if (
            torch.compiler.is_compiling()
            and not shape_variants.can_branch_on_token_count()
        ):
            return False
        chunk_rows = x_u8.shape[0]
        if isinstance(chunk_rows, torch.SymInt):
            return bool(
                chunk_rows >= 32 and chunk_rows % 32 == 0 and chunk_rows <= 4096
            )
        return bool(chunk_rows >= 32 and supports_ag_dequant_16(int(chunk_rows), hidden))

    @staticmethod
    def make_dequant_local_fn(
        order: tuple[int, ...],
        axis_name: str,
        mesh_to_phys_chip: tuple[int, ...] | None = None,
    ):
        """Build the ``shard_map`` local body for 0-ULP fused-dequant 16c AG."""
        import jax.numpy as jnp

        from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_ag_stream_16 import (
            all_gather_stream_16_dequant_local,
            supports_ag_dequant_16,
        )

        order_t = tuple(int(r) for r in order)
        num_devices = len(order_t)
        assert num_devices == 16, f"Expected 16 devices, got {num_devices}"
        order_id = tuple(range(16))

        def _local_deq_16(
            part_u8: jax.Array, part_scale: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            chunk_rows, hidden = part_u8.shape
            if supports_ag_dequant_16(chunk_rows, hidden):
                return all_gather_stream_16_dequant_local(
                    part_u8,
                    part_scale,
                    axis_name=axis_name,
                    order=order_t,
                    mesh_to_phys_chip=mesh_to_phys_chip,
                )
            out_u8 = jax.lax.all_gather(part_u8, axis_name, axis=0, tiled=True)
            out_s = jax.lax.all_gather(
                part_scale.astype(jnp.float32), axis_name, axis=0, tiled=True
            )
            if order_t != order_id:
                inv = [0] * 16
                for src_m, dst_b in enumerate(order_t):
                    inv[dst_b] = src_m
                inv_arr = jnp.asarray(inv)
                out_u8 = out_u8.reshape(16, chunk_rows, hidden)[inv_arr].reshape(
                    16 * chunk_rows, hidden
                )
                out_s = out_s.reshape(16, chunk_rows, 1)[inv_arr].reshape(
                    16 * chunk_rows, 1
                )
            out_fp8 = jax.lax.bitcast_convert_type(out_u8, jnp.float8_e4m3fn)
            out_bf16 = (out_fp8.astype(jnp.float32) * out_s).astype(jnp.bfloat16)
            return out_u8, out_bf16

        return _local_deq_16

    @staticmethod
    def make_local_fn(
        order: tuple[int, ...],
        axis_name: str,
        mesh_to_phys_chip: tuple[int, ...] | None = None,
    ):
        """Build the ``shard_map`` local body for 16-core 3D streaming AG."""
        import jax.numpy as jnp

        from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_ag_stream_16 import (
            all_gather_stream_16_local,
            supports_ag_stream_16,
        )

        order_t = tuple(int(r) for r in order)
        num_devices = len(order_t)
        assert num_devices == 16, f"Expected 16 devices, got {num_devices}"
        order_id = tuple(range(16))

        def _local_16(part: jax.Array) -> jax.Array:
            chunk_rows, hidden = part.shape
            itemsize = part.dtype.itemsize
            if supports_ag_stream_16(chunk_rows, hidden, itemsize):
                return all_gather_stream_16_local(
                    part,
                    axis_name=axis_name,
                    order=order_t,
                    mesh_to_phys_chip=mesh_to_phys_chip,
                )
            out = jax.lax.all_gather(part, axis_name, axis=0, tiled=True)
            if order_t != order_id:
                inv = [0] * 16
                for src_m, dst_b in enumerate(order_t):
                    inv[dst_b] = src_m
                out = out.reshape(16, chunk_rows, hidden)[
                    jnp.asarray(inv)
                ].reshape(16 * chunk_rows, hidden)
            return out

        return _local_16

    def arm(self, device: torch.device) -> bool:
        """Build/reuse ``pallas::ergo_sp_hierag_tc_16_*`` ops. Collective over TP."""
        if self.armed or device.type != "tpu":
            return self.armed
        if not torch.distributed.is_initialized():
            return False

        from vllm.distributed import parallel_state

        from vllm_torchtpu.distributed.chip_topology import get_chip_topology
        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_rank_order,
            get_ep_group,
        )
        from vllm_torchtpu.kernels.collectives.hierrs_tc.wrapper import (
            mesh_to_phys_chip_from_device_ids,
        )
        from vllm_torchtpu.logger import init_logger

        logger = init_logger(__name__)
        tp = parallel_state.get_tp_group()
        dp = parallel_state.get_dp_group()
        ep = get_ep_group()
        reason: str | None = None
        if int(dp.world_size) != 1:
            reason = f"DP world_size={dp.world_size} != 1"
        elif ep is None:
            reason = "expert parallelism is off"
        elif int(tp.world_size) != 16:
            reason = f"TP world_size={tp.world_size} != 16"
        elif tuple(int(r) for r in tp.ranks) != tuple(int(r) for r in ep.ranks):
            reason = "TP ranks differ from EP ranks"
        elif int(tp.world_size) != int(torch.distributed.get_world_size()):
            reason = "TP/EP group does not span world"
        else:
            topo = get_chip_topology()
            if topo is None:
                reason = "chip topology unknown"
            elif not (topo.num_chips == 8 and topo.cores_per_chip == 2):
                reason = (
                    f"topology {topo.num_chips}x{topo.cores_per_chip} != 8x2"
                )
            else:
                from jax.experimental.pallas import tpu as pltpu

                chip = pltpu.get_tpu_info().chip_version
                if chip != pltpu.ChipVersion.TPU_7X:
                    reason = f"chip version {chip} != TPU_7X"

        seen_reasons: list[str | None] = [None] * int(tp.world_size)
        torch.distributed.all_gather_object(seen_reasons, reason, group=tp.cpu_group)
        if any(r is not None for r in seen_reasons):
            logger.info("ERGO_SP_HIERAG_TC_16 skipped: %s", seen_reasons)
            return False

        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        assert mesh is not None and order is not None
        ids = tuple(int(d.id) for d in mesh.devices.flat)
        if len(ids) != 16:
            logger.warning("ERGO_SP_HIERAG_TC_16 skipped: mesh len %d != 16", len(ids))
            return False
        try:
            m2p = mesh_to_phys_chip_from_device_ids(ids)
        except ValueError as exc:
            logger.warning(
                "ERGO_SP_HIERAG_TC_16=1 skipped: invalid chip-paired mesh ids %s (%s)",
                ids,
                exc,
            )
            return False

        tp_ranks = tuple(int(r) for r in tp.ranks)
        order_t = tuple(int(r) for r in order)
        cache_key = (tp_ranks, order_t, ids)
        ops = _SP_HIERAG_OP_CACHE.get(cache_key)
        if ops is None:
            from jax.sharding import PartitionSpec as P
            from torch_tpu._internal import pallas

            spec = P(EP_AXIS_NAME, None)
            local_fn = self.make_local_fn(
                order_t, EP_AXIS_NAME, mesh_to_phys_chip=m2p
            )

            def _fn(x: jax.Array) -> jax.Array:
                return jax.shard_map(
                    local_fn,
                    mesh=mesh,
                    in_specs=spec,
                    out_specs=spec,
                    check_vma=False,
                )(x)

            ops = {}
            for dt, suffix in (
                (torch.bfloat16, "bf16"),
                (torch.uint8, "u8"),
                (torch.float8_e4m3fn, "fp8"),
            ):
                op = pallas.jax_op(
                    f"pallas::ergo_sp_hierag_tc_16_{suffix}",
                    _fn,
                    mesh=mesh,
                    input_partition_specs=(spec,),
                    output_partition_specs=(spec,),
                )
                op.register_fake(
                    lambda x: x.new_empty((x.shape[0] * 16, x.shape[1]))
                )
                ops[dt] = op

            deq_local_fn = self.make_dequant_local_fn(
                order_t, EP_AXIS_NAME, mesh_to_phys_chip=m2p
            )

            def _fn_deq(
                x_u8: jax.Array, x_scale: jax.Array
            ) -> tuple[jax.Array, jax.Array]:
                return jax.shard_map(
                    deq_local_fn,
                    mesh=mesh,
                    in_specs=(spec, spec),
                    out_specs=(spec, spec),
                    check_vma=False,
                )(x_u8, x_scale)

            op_deq = pallas.jax_op(
                "pallas::ergo_sp_hierag_tc_16_u8_dequant",
                _fn_deq,
                mesh=mesh,
                input_partition_specs=(spec, spec),
                output_partition_specs=(spec, spec),
            )
            op_deq.register_fake(
                lambda x_u8, x_scale: (
                    x_u8.new_empty(
                        (x_u8.shape[0] * 16, x_u8.shape[1]), dtype=torch.uint8
                    ),
                    x_u8.new_empty(
                        (x_u8.shape[0] * 16, x_u8.shape[1]), dtype=torch.bfloat16
                    ),
                )
            )
            ops["u8_dequant"] = op_deq
            _SP_HIERAG_OP_CACHE[cache_key] = ops

        self._op_bf16 = ops[torch.bfloat16]
        self._op_u8 = ops[torch.uint8]
        self._op_fp8 = ops[torch.float8_e4m3fn]
        self._op_u8_dequant = ops["u8_dequant"]
        self.armed = True
        logger.info_once(
            "ERGO_SP_HIERAG_TC_16 armed: 16c TPU v7x 3D kernel_ag_stream_16 "
            "(order=%s, m2p=%s)",
            order_t,
            m2p,
        )
        return True

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from vllm.distributed import tensor_model_parallel_all_gather

        x_c = x.contiguous()
        if x_c.dtype == torch.bfloat16:
            op = self._op_bf16
        elif x_c.dtype == torch.uint8:
            op = self._op_u8
        elif x_c.dtype == torch.float8_e4m3fn:
            op = self._op_fp8
        else:
            op = None
        if (
            not self.armed
            or op is None
            or x_c.device.type != "tpu"
            or not self.is_eligible(x_c)
        ):
            return tensor_model_parallel_all_gather(x_c, 0)
        return op(x_c)

    def all_gather_dequant(
        self, x_u8: torch.Tensor, x_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """0-ULP dual-output ``(x_q_full [T, H] u8, x_bf16_full [T, H] bf16)``."""
        assert self.armed and self._op_u8_dequant is not None
        return self._op_u8_dequant(x_u8.contiguous(), x_scale.float().contiguous())


def replicate_ergo_moe_weights_over_ep(
    moe_modules: list[nn.Module],
    num_replicas: int,
) -> float:
    """Replicate post-processed EP MoE weights over TPU ICI via ``jax.lax.ppermute``.

    Each EP rank initially holds its ``n_prim = num_experts // ep_size`` primary
    experts loaded via fast EP-sharded GCS streaming. After
    ``quant_method.process_weights_after_loading`` finishes, this appends
    ``num_replicas - 1`` orthogonal replica copies along dim 0 so rank ``r``'s
    slot ``k * n_prim + j`` holds primary slot ``j`` from EP rank
    ``(r - shift[k][j]) % ep_size``.

    Includes a fail-loud exact ``int32`` expert-ID self-test across all EP ranks
    before replacing any layer parameters. Processes one tensor at a time to
    keep peak transient HBM to a single weight tensor (~280 MB on MXFP4).
    """
    if num_replicas <= 1 or not moe_modules:
        return 0.0
    import time

    import jax.numpy as jnp
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        build_ep_mesh,
        ep_mesh_index,
        ep_rank_order,
        get_ep_group,
    )
    from vllm_torchtpu.layers.core.fused_moe_gmm import (
        build_ergo_replica_owners,
        build_ergo_replica_owners_inv,
    )
    from vllm_torchtpu.utils import synchronize_tensors

    t0 = time.perf_counter()
    ep = get_ep_group()
    mesh = build_ep_mesh()
    order = ep_rank_order()
    mesh_index = ep_mesh_index()
    if ep is None or mesh is None or order is None or mesh_index is None:
        raise RuntimeError(
            "ERGO_EXPERT_REPLICAS > 1 requires an initialized TPU EP mesh."
        )
    ep_size = len(order)
    my_ep_rank = int(order[mesh_index])
    ep_to_mesh = [0] * ep_size
    for m_idx, ep_r in enumerate(order):
        ep_to_mesh[ep_r] = m_idx

    first_experts = moe_modules[0].experts
    n_prim = int(first_experts.w13_weight.shape[0])
    num_experts = n_prim * ep_size
    owners = build_ergo_replica_owners(num_experts, ep_size, num_replicas)
    owners_inv = build_ergo_replica_owners_inv(num_experts, ep_size, num_replicas)
    device = first_experts.w13_weight.device
    spec = P(EP_AXIS_NAME)

    perms_by_kj: list[list[list[tuple[int, int]]]] = [[]]
    for k in range(1, num_replicas):
        row_perms: list[list[tuple[int, int]]] = []
        for j in range(n_prim):
            row_perms.append(
                [
                    (ep_to_mesh[src], ep_to_mesh[owners[src * n_prim + j][k]])
                    for src in range(ep_size)
                ]
            )
        perms_by_kj.append(row_perms)

    def _ppermute_one(arr: jax.Array, perm: list[tuple[int, int]]) -> jax.Array:
        if jax.dtypes.itemsize_bits(arr.dtype) == 4:
            orig_shape = arr.shape
            orig_dtype = arr.dtype
            packed = jax.lax.bitcast_convert_type(
                arr.reshape(*orig_shape[:-1], orig_shape[-1] // 2, 2), jnp.uint8
            )
            moved = jax.lax.ppermute(packed, axis_name=EP_AXIS_NAME, perm=perm)
            return jax.lax.bitcast_convert_type(moved, orig_dtype).reshape(orig_shape)
        return jax.lax.ppermute(arr, axis_name=EP_AXIS_NAME, perm=perm)

    op_cache: dict[str, Any] = {}

    def _get_rep_op(tag: str) -> Any:
        op = op_cache.get(tag)
        if op is not None:
            return op

        def _body(t: jax.Array) -> jax.Array:
            chunks = [t]
            for k in range(1, num_replicas):
                rep_slots = [
                    _ppermute_one(t[j : j + 1], perms_by_kj[k][j])
                    for j in range(n_prim)
                ]
                chunks.append(jnp.concatenate(rep_slots, axis=0))
            return jnp.concatenate(chunks, axis=0)

        sharded = jax.shard_map(
            _body, mesh=mesh, in_specs=(spec,), out_specs=spec, check_vma=False
        )

        def _fn(t: jax.Array) -> jax.Array:
            return sharded(jax.device_put(t, NamedSharding(mesh, spec)))

        op = pallas.jax_op(
            f"pallas::ergo_rep_weights_ep{ep_size}_np{n_prim}_r{num_replicas}_{tag}",
            _fn,
            mesh=mesh,
            input_partition_specs=(spec,),
            output_partition_specs=spec,
        )
        op.register_fake(
            lambda t: t.new_empty((t.shape[0] * num_replicas, *t.shape[1:]))
        )
        op_cache[tag] = op
        return op

    # Fail-loud exact expert-ID permutation self-test across all EP ranks.
    id_op = _get_rep_op("selftest_i32")
    my_ids = torch.arange(
        my_ep_rank * n_prim, (my_ep_rank + 1) * n_prim, dtype=torch.int32, device=device
    ).unsqueeze(-1)
    rep_ids = id_op(my_ids).squeeze(-1).cpu().tolist()
    expected = list(owners_inv[my_ep_rank])
    local_ok = rep_ids == expected
    checks = [None] * ep.world_size
    torch.distributed.all_gather_object(
        checks, {"rank": my_ep_rank, "ok": local_ok}, group=ep.cpu_group
    )
    if not all(c["ok"] for c in checks):
        raise RuntimeError(
            f"ERGO_EXPERT_REPLICAS self-test failed on rank {my_ep_rank}: "
            f"got {rep_ids}, expected {expected}; summary={checks}"
        )

    def _replicate_param(holder: nn.Module, attr: str, tag: str) -> torch.Tensor:
        old_p = getattr(holder, attr)
        op = _get_rep_op(tag)
        new_t = op(old_p.data)
        synchronize_tensors([new_t])
        setattr(holder, attr, nn.Parameter(new_t, requires_grad=False))
        del old_p
        return new_t

    for moe in moe_modules:
        layer = moe.experts
        if int(layer.w13_weight.shape[0]) == n_prim * num_replicas:
            continue
        _replicate_param(layer, "w13_weight", "w13")
        _replicate_param(layer, "w2_weight", "w2")
        if getattr(layer, "w13_weight_scale", None) is not None:
            _replicate_param(layer, "w13_weight_scale", "s13")
        if getattr(layer, "w2_weight_scale", None) is not None:
            _replicate_param(layer, "w2_weight_scale", "s2")
        _replicate_param(moe.expert_output_norm, "scale", "norm")

    return (time.perf_counter() - t0) * 1000.0


def maybe_enable_shared_expert_w8a16(
    shared_up_proj: nn.Module,
    shared_down_proj: nn.Module,
    *,
    local_intermediate_size: int,
    env_val: str | None = None,
    allow_wide: bool = False,
) -> int:
    """Opt-in W8A16 override for narrow TP-sharded Ergo shared-expert linears.

    When ``ERGO_SHARED_EXPERT_W8A16`` is enabled (default ``0`` = OFF) and
    ``local_intermediate_size <= 512`` (or ``allow_wide=True`` for replicated SP
    prefill shared-expert linears), raises ``w8a16_max_rows`` on
    ``shared_up_proj`` and ``shared_down_proj``'s per-layer ``quant_method`` so
    prefill buckets use higher-precision BF16 activations (preserving ReLU^2
    dynamic range on ``shared_down`` and avoiding 2-pass FP8 activation quant).
    Accepts ``"1"``/``"true"`` (sets ``max_rows=4096``) or an explicit positive
    integer (e.g. ``"8192"``). Returns the applied ``w8a16_max_rows`` (0 if
    inactive).
    """
    raw = (
        os.environ.get("ERGO_SHARED_EXPERT_W8A16", "0")
        if env_val is None
        else env_val
    ).strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return 0
    if raw in ("1", "true", "yes", "on"):
        target_rows = 4096
    else:
        try:
            target_rows = int(raw)
        except ValueError:
            return 0
    if target_rows <= 0 or (not allow_wide and local_intermediate_size > 512):
        return 0

    applied = 0
    for proj in (shared_up_proj, shared_down_proj):
        qm = getattr(proj, "quant_method", None)
        if qm is not None and hasattr(qm, "w8a16_max_rows"):
            new_val = max(int(getattr(qm, "w8a16_max_rows", 0) or 0), target_rows)
            qm.w8a16_max_rows = new_val
            applied = max(applied, new_val)

    if applied > 0:
        from vllm_torchtpu.logger import init_logger

        init_logger(__name__).info_once(
            "ERGO_SHARED_EXPERT_W8A16 armed: shared_up/shared_down "
            "w8a16_max_rows=%d (local_intermediate_size=%d)",
            applied,
            local_intermediate_size,
        )
    return applied


def sp_r2_halfcube_prefill_ep8_enabled() -> bool:
    """``ERGO_R2_HALFCUBE_PREFILL_EP8`` (default off), read at model init.

    Opt-in: runs SP prefill MoE as two independent intra-host `2x2x1` Half-Cube
    EP=8 replicas (`Host 0: ranks 0..7`, `Host 1: ranks 8..15`) using zero-Z-RDMA
    8-in-16 AG/RS collectives and zero-diffusion `R_eff = 1` local LUTs (requires
    `ERGO_EXPERT_REPLICAS=2`, `ERGO_EP_SUBMESH_R2=ortho|1`, and
    `ERGO_PREFILL_HALFCUBE_TP8_SHARED=1`).
    """
    return os.environ.get(
        "ERGO_R2_HALFCUBE_PREFILL_EP8", "0"
    ).strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _sp_halfcube_rs_fp8_enabled() -> bool:
    """FP8 wire toggle for Half-Cube 8-in-16 RS V2 (defaults to ERGO_SP_HIERRS_FP8)."""
    raw = os.environ.get("ERGO_R2_HALFCUBE_RS_FP8", "").strip().lower()
    if raw:
        return raw not in ("0", "false", "no", "off")
    return _sp_hierrs_fp8_mode() != "off"


_SP_HALFCUBE_MOE_OP_CACHE: dict[tuple[Any, ...], dict[Any, Any]] = {}


class ErgoSPHalfCubeMoE:
    """Opt-in 8-in-16 physical Half-Cube (2x2x1 intra-host) MoE SP collectives.

    Gated strictly behind ``ERGO_R2_HALFCUBE_PREFILL_EP8=1`` (default off).
    Replaces 16-core 3D MoE input AG + metadata AG + routed RS with 8-in-16
    2D-plane (X, Y) + intra-chip partner D2D collectives crossing ZERO Z-axis
    RDMA links and cutting MoE activation/combine tensor rows by 2x (`T -> T/2`).
    """

    def __init__(self) -> None:
        self.armed = False
        self._op_ag_bf16: Any = None
        self._op_ag_u8: Any = None
        self._op_ag_u8_dequant: Any = None
        self._op_ag_meta: Any = None
        self._op_rs: Any = None
        self._fp8_wire_mode = True
        self._num_devices = 16

    @property
    def fp8_wire_mode(self) -> bool:
        return self._fp8_wire_mode

    @staticmethod
    def is_eligible(x_sp: torch.Tensor) -> bool:
        from vllm_torchtpu.compilation import shape_variants

        if x_sp.ndim != 2 or x_sp.device.type != "tpu":
            return False
        if (
            torch.compiler.is_compiling()
            and not shape_variants.can_branch_on_token_count()
        ):
            return False
        hidden = x_sp.shape[1]
        if not isinstance(hidden, int) or hidden < 512 or hidden % 256 != 0:
            return False
        ts = x_sp.shape[0]
        # Require ts % 32 == 0 so 1-byte uint8/FP8 Half-Cube AG paths always
        # satisfy TPU7x T(32, 128)(4, 1) HBM alignment.
        return bool(ts >= 32 and ts % 32 == 0)

    @staticmethod
    def is_dequant_eligible(x_u8: torch.Tensor, x_scale: torch.Tensor) -> bool:
        from vllm_torchtpu.compilation import shape_variants
        from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_ag_stream_8in16 import (
            supports_ag_dequant_8in16,
        )

        if (
            x_u8.ndim != 2
            or x_u8.dtype != torch.uint8
            or x_u8.device.type != "tpu"
            or x_scale.ndim != 2
            or x_scale.dtype != torch.float32
            or x_scale.shape != (x_u8.shape[0], 1)
        ):
            return False
        if (
            torch.compiler.is_compiling()
            and not shape_variants.can_branch_on_token_count()
        ):
            return False
        hidden = x_u8.shape[1]
        if not isinstance(hidden, int) or hidden < 512 or hidden % 256 != 0:
            return False
        ts = x_u8.shape[0]
        if isinstance(ts, torch.SymInt):
            return bool(ts >= 32 and ts % 32 == 0 and ts <= 8192)
        return supports_ag_dequant_8in16(int(ts), hidden)

    def arm(self, device: torch.device) -> bool:
        """Validate physical Z-planes and build 8-in-16 AG/RS ops. Collective over TP."""
        if self.armed or device.type != "tpu":
            return self.armed
        if not torch.distributed.is_initialized():
            return False

        from vllm.distributed import parallel_state

        from vllm_torchtpu.distributed.chip_topology import get_chip_topology
        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_rank_order,
            get_ep_group,
        )
        from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_ag_stream_8in16 import (
            all_gather_halfcube_meta_local,
            all_gather_stream_8in16_dequant_local,
            all_gather_stream_8in16_local,
            validate_halfcube_planes,
        )
        from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream_8in16 import (
            reduce_scatter_stream_8in16_v3_local,
        )
        from vllm_torchtpu.kernels.collectives.hierrs_tc.wrapper import (
            mesh_to_phys_chip_from_device_ids,
        )
        from vllm_torchtpu.layers.core.fused_moe_gmm import (
            _env_ergo_ep_submesh_r2_mode,
        )
        from vllm_torchtpu.logger import init_logger

        logger = init_logger(__name__)
        tp = parallel_state.get_tp_group()
        dp = parallel_state.get_dp_group()
        ep = get_ep_group()
        submesh_mode = _env_ergo_ep_submesh_r2_mode()
        reason: str | None = None
        if int(dp.world_size) != 1:
            reason = f"DP world_size={dp.world_size} != 1"
        elif ep is None:
            reason = "expert parallelism is off"
        elif int(tp.world_size) != 16:
            reason = f"TP world_size={tp.world_size} != 16"
        elif tuple(int(r) for r in tp.ranks) != tuple(int(r) for r in ep.ranks):
            reason = "TP ranks differ from EP ranks"
        elif int(tp.world_size) != int(torch.distributed.get_world_size()):
            reason = "TP/EP group does not span world"
        elif submesh_mode not in ("ortho", "mirror"):
            reason = (
                f"ERGO_EP_SUBMESH_R2={submesh_mode!r} (requires 'ortho' or '1'/'mirror')"
            )
        else:
            topo = get_chip_topology()
            if topo is None:
                reason = "chip topology unknown"
            elif not (topo.num_chips == 8 and topo.cores_per_chip == 2):
                reason = f"topology {topo.num_chips}x{topo.cores_per_chip} != 8x2"
            else:
                from jax.experimental.pallas import tpu as pltpu

                chip = pltpu.get_tpu_info().chip_version
                if chip != pltpu.ChipVersion.TPU_7X:
                    reason = f"chip version {chip} != TPU_7X"

        seen_reasons: list[str | None] = [None] * int(tp.world_size)
        torch.distributed.all_gather_object(seen_reasons, reason, group=tp.cpu_group)
        if any(r is not None for r in seen_reasons):
            logger.info("ERGO_R2_HALFCUBE_PREFILL_EP8 skipped: %s", seen_reasons)
            return False

        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        assert mesh is not None and order is not None
        ids = tuple(int(d.id) for d in mesh.devices.flat)
        if len(ids) != 16:
            logger.warning(
                "ERGO_R2_HALFCUBE_PREFILL_EP8 skipped: mesh len %d != 16",
                len(ids),
            )
            return False
        try:
            m2p = mesh_to_phys_chip_from_device_ids(ids)
        except ValueError as exc:
            logger.warning(
                "ERGO_R2_HALFCUBE_PREFILL_EP8 skipped: invalid chip-paired mesh ids %s (%s)",
                ids,
                exc,
            )
            return False

        order_t = tuple(int(r) for r in order)
        if not validate_halfcube_planes(order_t, m2p):
            logger.warning(
                "ERGO_R2_HALFCUBE_PREFILL_EP8 skipped: physical Z-planes do not "
                "partition EP ranks into {0..7} and {8..15} (order=%s, m2p=%s)",
                order_t,
                m2p,
            )
            return False

        tp_ranks = tuple(int(r) for r in tp.ranks)
        fp8_wire_mode = _sp_halfcube_rs_fp8_enabled()
        cache_key = (tp_ranks, order_t, ids, fp8_wire_mode)
        ops = _SP_HALFCUBE_MOE_OP_CACHE.get(cache_key)
        if ops is None:
            from jax.sharding import PartitionSpec as P
            from torch_tpu._internal import pallas

            spec = P(EP_AXIS_NAME, None)

            def _ag_local(x: jax.Array) -> jax.Array:
                return all_gather_stream_8in16_local(
                    x,
                    axis_name=EP_AXIS_NAME,
                    order=order_t,
                    mesh_to_phys_chip=m2p,
                )

            def _fn_ag(x: jax.Array) -> jax.Array:
                return jax.shard_map(
                    _ag_local,
                    mesh=mesh,
                    in_specs=spec,
                    out_specs=spec,
                    check_vma=False,
                )(x)

            def _ag_dequant_local(
                x_u8: jax.Array, x_scale: jax.Array
            ) -> tuple[jax.Array, jax.Array]:
                return all_gather_stream_8in16_dequant_local(
                    x_u8,
                    x_scale,
                    axis_name=EP_AXIS_NAME,
                    order=order_t,
                    mesh_to_phys_chip=m2p,
                )

            def _fn_ag_dequant(
                x_u8: jax.Array, x_scale: jax.Array
            ) -> tuple[jax.Array, jax.Array]:
                return jax.shard_map(
                    _ag_dequant_local,
                    mesh=mesh,
                    in_specs=(spec, spec),
                    out_specs=(spec, spec),
                    check_vma=False,
                )(x_u8, x_scale)

            def _ag_meta_local(meta: jax.Array) -> jax.Array:
                return all_gather_halfcube_meta_local(
                    meta,
                    axis_name=EP_AXIS_NAME,
                    order=order_t,
                    mesh_to_phys_chip=m2p,
                )

            def _fn_ag_meta(meta: jax.Array) -> jax.Array:
                return jax.shard_map(
                    _ag_meta_local,
                    mesh=mesh,
                    in_specs=spec,
                    out_specs=spec,
                    check_vma=False,
                )(meta)

            def _rs_local(part: jax.Array) -> jax.Array:
                return reduce_scatter_stream_8in16_v3_local(
                    part,
                    axis_name=EP_AXIS_NAME,
                    order=order_t,
                    mesh_to_phys_chip=m2p,
                    fp8_wire_mode=fp8_wire_mode,
                )

            def _fn_rs(part: jax.Array) -> jax.Array:
                return jax.shard_map(
                    _rs_local,
                    mesh=mesh,
                    in_specs=spec,
                    out_specs=spec,
                    check_vma=False,
                )(part)

            ops = {}
            for dt, suffix in (
                (torch.bfloat16, "bf16"),
                (torch.uint8, "u8"),
            ):
                op = pallas.jax_op(
                    f"pallas::ergo_sp_halfcube_ag_8in16_{suffix}",
                    _fn_ag,
                    mesh=mesh,
                    input_partition_specs=(spec,),
                    output_partition_specs=(spec,),
                )
                op.register_fake(
                    lambda x: x.new_empty((x.shape[0] * 8, x.shape[1]))
                )
                ops[dt] = op

            op_dq = pallas.jax_op(
                "pallas::ergo_sp_halfcube_ag_8in16_u8_dequant",
                _fn_ag_dequant,
                mesh=mesh,
                input_partition_specs=(spec, spec),
                output_partition_specs=(spec, spec),
            )
            op_dq.register_fake(
                lambda x_u8, x_scale: (
                    x_u8.new_empty((x_u8.shape[0] * 8, x_u8.shape[1]), dtype=torch.uint8),
                    x_u8.new_empty(
                        (x_u8.shape[0] * 8, x_u8.shape[1]), dtype=torch.bfloat16
                    ),
                )
            )
            ops["u8_dequant"] = op_dq

            op_meta = pallas.jax_op(
                "pallas::ergo_sp_halfcube_ag_8in16_meta",
                _fn_ag_meta,
                mesh=mesh,
                input_partition_specs=(spec,),
                output_partition_specs=(spec,),
            )
            op_meta.register_fake(
                lambda m: m.new_empty((m.shape[0] * 8, m.shape[1]))
            )
            ops["meta"] = op_meta

            rs_tag = "fp8dyn" if fp8_wire_mode else "bf16"
            op_rs = pallas.jax_op(
                f"pallas::ergo_sp_halfcube_rs_8in16_v3_{rs_tag}",
                _fn_rs,
                mesh=mesh,
                input_partition_specs=(spec,),
                output_partition_specs=(spec,),
            )
            op_rs.register_fake(
                lambda p: p.new_empty((p.shape[0] // 8, p.shape[1]))
            )
            ops["rs"] = op_rs
            _SP_HALFCUBE_MOE_OP_CACHE[cache_key] = ops

        self._op_ag_bf16 = ops[torch.bfloat16]
        self._op_ag_u8 = ops[torch.uint8]
        self._op_ag_u8_dequant = ops["u8_dequant"]
        self._op_ag_meta = ops["meta"]
        self._op_rs = ops["rs"]
        self._fp8_wire_mode = fp8_wire_mode
        self.armed = True
        logger.info_once(
            "ERGO_R2_HALFCUBE_PREFILL_EP8 armed: 8-in-16 2x2x1 intra-host MoE "
            "(0 Z-RDMA, submesh=%s, rs_fp8=%s, order=%s, m2p=%s)",
            submesh_mode,
            fp8_wire_mode,
            order_t,
            m2p,
        )
        return True

    def all_gather_bf16(self, x_sp: torch.Tensor) -> torch.Tensor:
        assert self._op_ag_bf16 is not None
        return self._op_ag_bf16(x_sp.contiguous())

    def all_gather_u8(self, x_u8: torch.Tensor) -> torch.Tensor:
        assert self._op_ag_u8 is not None
        return self._op_ag_u8(x_u8.contiguous())

    def all_gather_dequant(
        self, x_u8: torch.Tensor, x_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._op_ag_u8_dequant is not None
        return self._op_ag_u8_dequant(x_u8.contiguous(), x_scale.contiguous())

    def all_gather_meta(self, meta_sp: torch.Tensor) -> torch.Tensor:
        assert self._op_ag_meta is not None
        return self._op_ag_meta(meta_sp.contiguous())

    def reduce_scatter(self, part_half: torch.Tensor) -> torch.Tensor:
        assert self._op_rs is not None
        return self._op_rs(part_half.contiguous())
