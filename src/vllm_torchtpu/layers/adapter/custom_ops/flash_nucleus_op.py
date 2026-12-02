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
"""TorchTPU ``pallas.jax_op`` bridges for FlashNucleus sampling kernels.

Ops are built once eagerly at model load time via
``prebuild_flash_nucleus_ops`` so Dynamo never invokes ``pallas.jax_op`` inside
``torch.compile`` tracing.
"""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax.sharding import PartitionSpec as P
from jax.typing import DTypeLike

from vllm_torchtpu.kernels.flash_nucleus import (
    DEFAULT_K_LANE,
    flash_nucleus_exact,
    is_pallas_supported,
)

TP_AXIS_NAME = "tp"

_TORCH_TO_JAX_DTYPE: dict[torch.dtype, DTypeLike] = {
    torch.bfloat16: jnp.bfloat16,
    torch.float16: jnp.float16,
    torch.float32: jnp.float32,
}

_single_shard_ops: dict[tuple[Any, ...], Any] = {}
_tp_exact_ops: dict[tuple[Any, ...], Any] = {}


def _fmt_float_tag(v: float | None) -> str:
    if v is None:
        return "none"
    return float(v).hex().replace("-", "m").replace("+", "p").replace(".", "_")


def _op_tag(
    *,
    wt: bool,
    keep_fp32_logits: bool,
    k_lane: int,
    scale: float,
    soft_cap: float | None,
    with_gumbel: bool,
    tp_size: int,
    k_send: int,
    use_pallas: bool,
    vmem_spill_threshold_bytes: int,
) -> str:
    parts = [
        f"kl{k_lane}",
        f"g{int(with_gumbel)}",
        f"wt{int(wt)}",
        f"pl{int(use_pallas)}",
        f"vsp{vmem_spill_threshold_bytes}",
    ]
    if keep_fp32_logits:
        parts.append("fp32")
    if tp_size > 1:
        parts.extend([f"tp{tp_size}", f"ks{k_send}"])
    if scale != 1.0:
        parts.append(f"sc{_fmt_float_tag(scale)}")
    if soft_cap is not None:
        parts.append(f"cap{_fmt_float_tag(soft_cap)}")
    return "_".join(parts)


def is_pallas_head_supported(
    hidden_size: int,
    shard_vocab: int,
    weight_dtype: torch.dtype,
    *,
    x_dtype: torch.dtype | None = None,
    has_bias: bool = False,
) -> bool:
    """Whether this LM-head shard satisfies the Pallas kernel envelope."""
    if has_bias:
        return False
    jax_dtype = _TORCH_TO_JAX_DTYPE.get(weight_dtype)
    if jax_dtype is None:
        return False
    jax_x_dtype: DTypeLike | None = None
    if x_dtype is not None:
        jax_x_dtype = _TORCH_TO_JAX_DTYPE.get(x_dtype)
        if jax_x_dtype is None:
            return False
    return is_pallas_supported(hidden_size, shard_vocab, jax_dtype, x_dtype=jax_x_dtype)


def try_build_tp_mesh(tp_size: int) -> Any | None:
    """Builds a rank-aligned 1D TP JAX mesh when the distributed world matches TP.

    Returns ``None`` when ``tp_size <= 1`` or when the ``torch.distributed``
    world spans extra non-TP axes (e.g., pipeline parallelism).
    """
    if tp_size <= 1 or not torch.distributed.is_initialized():
        return None
    world_size = int(torch.distributed.get_world_size())
    if world_size != tp_size:
        return None
    from vllm.distributed.parallel_state import get_tp_group  # noqa: PLC0415

    tp_group = get_tp_group()
    if int(tp_group.world_size) != tp_size:
        return None
    if tuple(int(r) for r in tp_group.ranks) != tuple(range(tp_size)):
        return None
    from torch.tpu.pallas import get_pallas_mesh  # noqa: PLC0415

    return get_pallas_mesh(axis_names=(TP_AXIS_NAME,))


def _make_single_shard_fn(
    *,
    weight_transposed: bool,
    keep_fp32_logits: bool,
    use_pallas: bool,
    vmem_spill_threshold_bytes: int,
    k_lane: int,
    scale: float,
    soft_cap: float | None,
    with_gumbel: bool,
):
    def _single_fn(
        x: jax.Array,
        weight: jax.Array,
        temperatures: jax.Array,
        top_k: jax.Array,
        top_p: jax.Array,
        u_cand: jax.Array,
        seed0: jax.Array,
        seed1: jax.Array,
        num_padding: jax.Array,
        need_rank: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return flash_nucleus_exact(
            x,
            weight,
            temperatures,
            top_k,
            top_p,
            u_cand,
            seed0.astype(jnp.uint32),
            seed1.astype(jnp.uint32),
            jnp.int32(0),
            num_padding,
            weight_transposed=weight_transposed,
            keep_fp32_logits=keep_fp32_logits,
            use_pallas=use_pallas,
            vmem_spill_threshold_bytes=vmem_spill_threshold_bytes,
            k_lane=k_lane,
            scale=scale,
            soft_cap=soft_cap,
            with_gumbel=with_gumbel,
            need_rank=need_rank,
        )

    return _single_fn


def _make_tp_exact_fn(
    *,
    mesh: Any,
    in_specs: tuple[P, ...],
    out_specs: tuple[P, P, P, P],
    tp_size: int,
    k_send: int,
    weight_transposed: bool,
    keep_fp32_logits: bool,
    use_pallas: bool,
    vmem_spill_threshold_bytes: int,
    k_lane: int,
    scale: float,
    soft_cap: float | None,
    with_gumbel: bool,
):
    def _per_shard(
        x: jax.Array,
        weight: jax.Array,
        temperatures: jax.Array,
        top_k: jax.Array,
        top_p: jax.Array,
        u_cand: jax.Array,
        seed0: jax.Array,
        seed1: jax.Array,
        vocab_start: jax.Array,
        num_padding: jax.Array,
        need_rank: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return flash_nucleus_exact(
            x,
            weight,
            temperatures,
            top_k,
            top_p,
            u_cand,
            seed0.astype(jnp.uint32),
            seed1.astype(jnp.uint32),
            vocab_start,
            num_padding,
            tp_axis_name=TP_AXIS_NAME,
            tp_size=tp_size,
            k_send=k_send,
            weight_transposed=weight_transposed,
            keep_fp32_logits=keep_fp32_logits,
            use_pallas=use_pallas,
            vmem_spill_threshold_bytes=vmem_spill_threshold_bytes,
            k_lane=k_lane,
            scale=scale,
            soft_cap=soft_cap,
            with_gumbel=with_gumbel,
            need_rank=need_rank,
        )

    mapped = jax.shard_map(
        _per_shard,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )

    def _tp_fn(
        x: jax.Array,
        weight: jax.Array,
        temperatures: jax.Array,
        top_k: jax.Array,
        top_p: jax.Array,
        u_cand: jax.Array,
        seed0: jax.Array,
        seed1: jax.Array,
        vocab_start: jax.Array,
        num_padding: jax.Array,
        need_rank: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return mapped(
            x,
            weight,
            temperatures,
            top_k,
            top_p,
            u_cand,
            seed0,
            seed1,
            vocab_start,
            num_padding,
            need_rank,
        )

    return _tp_fn


def _fake_outputs(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    return (
        torch.empty((rows,), device=x.device, dtype=torch.int32),
        torch.empty((rows,), device=x.device, dtype=torch.bool),
        torch.empty((rows,), device=x.device, dtype=torch.float32),
        torch.empty((rows,), device=x.device, dtype=torch.int32),
    )


def prebuild_flash_nucleus_ops(
    *,
    tp_size: int,
    k_send: int,
    weight_transposed: bool,
    keep_fp32_logits: bool = False,
    k_lane: int = DEFAULT_K_LANE,
    scale: float = 1.0,
    soft_cap: float | None = None,
    use_pallas: bool = True,
    can_use_direct_weight: bool = True,
    vmem_spill_threshold_bytes: int = 0,
) -> tuple[bool, str | None]:
    """Eagerly builds TorchTPU custom-op handles outside ``torch.compile`` tracing.

    Returns ``(True, None)`` when registered, or ``(False, reason)`` otherwise.
    """
    if not can_use_direct_weight:
        return (
            False,
            "lm_head must be unquantized, unbiased, and use supported "
            "hidden/weight/head dtypes",
        )
    from torch_tpu._internal import pallas  # noqa: PLC0415

    if tp_size == 1:
        for with_gumbel in (False, True):
            s_key = (
                weight_transposed,
                keep_fp32_logits,
                use_pallas,
                vmem_spill_threshold_bytes,
                k_lane,
                scale,
                soft_cap,
                with_gumbel,
            )
            if s_key in _single_shard_ops:
                continue
            tag = _op_tag(
                wt=weight_transposed,
                keep_fp32_logits=keep_fp32_logits,
                k_lane=k_lane,
                scale=scale,
                soft_cap=soft_cap,
                with_gumbel=with_gumbel,
                tp_size=1,
                k_send=0,
                use_pallas=use_pallas,
                vmem_spill_threshold_bytes=vmem_spill_threshold_bytes,
            )
            op = pallas.jax_op(
                f"pallas::flash_nucleus_single_{tag}",
                _make_single_shard_fn(
                    weight_transposed=weight_transposed,
                    keep_fp32_logits=keep_fp32_logits,
                    use_pallas=use_pallas,
                    vmem_spill_threshold_bytes=vmem_spill_threshold_bytes,
                    k_lane=k_lane,
                    scale=scale,
                    soft_cap=soft_cap,
                    with_gumbel=with_gumbel,
                ),
            )
            op.register_fake(
                lambda x, _w, _t, _k, _p, _u, _s0, _s1, _np, _nr: _fake_outputs(x)
            )
            _single_shard_ops[s_key] = op
        return True, None

    tp_mesh = try_build_tp_mesh(tp_size)
    if tp_mesh is None:
        return (
            False,
            f"cannot build a rank-aligned 1D TP mesh for tp_size={tp_size}",
        )

    w_spec = P(None, TP_AXIS_NAME) if weight_transposed else P(TP_AXIS_NAME, None)
    in_specs = (
        P(),
        w_spec,
        P(),
        P(),
        P(),
        P(),
        P(),
        P(),
        P(TP_AXIS_NAME),
        P(TP_AXIS_NAME),
        P(),
    )
    out_specs = (P(), P(), P(), P())
    for with_gumbel in (False, True):
        t_key = (
            tp_size,
            k_send,
            weight_transposed,
            keep_fp32_logits,
            use_pallas,
            vmem_spill_threshold_bytes,
            k_lane,
            scale,
            soft_cap,
            with_gumbel,
        )
        if t_key in _tp_exact_ops:
            continue
        tag = _op_tag(
            wt=weight_transposed,
            keep_fp32_logits=keep_fp32_logits,
            k_lane=k_lane,
            scale=scale,
            soft_cap=soft_cap,
            with_gumbel=with_gumbel,
            tp_size=tp_size,
            k_send=k_send,
            use_pallas=use_pallas,
            vmem_spill_threshold_bytes=vmem_spill_threshold_bytes,
        )
        op = pallas.jax_op(
            f"pallas::flash_nucleus_tp_{tag}",
            _make_tp_exact_fn(
                mesh=tp_mesh,
                in_specs=in_specs,
                out_specs=out_specs,
                tp_size=tp_size,
                k_send=k_send,
                weight_transposed=weight_transposed,
                keep_fp32_logits=keep_fp32_logits,
                use_pallas=use_pallas,
                vmem_spill_threshold_bytes=vmem_spill_threshold_bytes,
                k_lane=k_lane,
                scale=scale,
                soft_cap=soft_cap,
                with_gumbel=with_gumbel,
            ),
            mesh=tp_mesh,
            input_partition_specs=cast(Any, in_specs),
            output_partition_specs=cast(Any, out_specs),
        )
        op.register_fake(
            lambda x, _w, _t, _k, _p, _u, _s0, _s1, _vs, _np, _nr: _fake_outputs(x)
        )
        _tp_exact_ops[t_key] = op
    return True, None


def flash_nucleus_single_shard_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u_cand: torch.Tensor,
    seed0: torch.Tensor,
    seed1: torch.Tensor,
    num_padding: torch.Tensor,
    *,
    weight_transposed: bool,
    keep_fp32_logits: bool = False,
    use_pallas: bool = True,
    vmem_spill_threshold_bytes: int = 0,
    k_lane: int = DEFAULT_K_LANE,
    scale: float = 1.0,
    soft_cap: float | None = None,
    with_gumbel: bool = False,
    need_rank: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invokes the prebuilt TP=1 FlashNucleus custom op."""
    key = (
        weight_transposed,
        keep_fp32_logits,
        use_pallas,
        vmem_spill_threshold_bytes,
        k_lane,
        scale,
        soft_cap,
        with_gumbel,
    )
    nr = (
        torch.zeros((x.shape[0],), device=x.device, dtype=torch.bool)
        if need_rank is None
        else need_rank.to(torch.bool)
    )
    return _single_shard_ops[key](
        x,
        weight,
        temperatures,
        top_k,
        top_p,
        u_cand,
        seed0,
        seed1,
        num_padding.reshape(1).to(torch.int32),
        nr,
    )


def flash_nucleus_tp_exact_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u_cand: torch.Tensor,
    seed0: torch.Tensor,
    seed1: torch.Tensor,
    vocab_start: torch.Tensor,
    num_padding: torch.Tensor,
    *,
    tp_size: int,
    k_send: int,
    weight_transposed: bool,
    keep_fp32_logits: bool = False,
    use_pallas: bool,
    vmem_spill_threshold_bytes: int,
    k_lane: int = DEFAULT_K_LANE,
    scale: float = 1.0,
    soft_cap: float | None = None,
    with_gumbel: bool = False,
    need_rank: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invokes the prebuilt SPMD TP > 1 FlashNucleus custom op."""
    key = (
        tp_size,
        k_send,
        weight_transposed,
        keep_fp32_logits,
        use_pallas,
        vmem_spill_threshold_bytes,
        k_lane,
        scale,
        soft_cap,
        with_gumbel,
    )
    nr = (
        torch.zeros((x.shape[0],), device=x.device, dtype=torch.bool)
        if need_rank is None
        else need_rank.to(torch.bool)
    )
    return _tp_exact_ops[key](
        x,
        weight,
        temperatures,
        top_k,
        top_p,
        u_cand,
        seed0,
        seed1,
        vocab_start.reshape(1).to(torch.int32),
        num_padding.reshape(1).to(torch.int32),
        nr,
    )
