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
"""DeepSeek-V4 mHC Pallas kernels.

Drop-in replacements for vLLM's ``mhc_pre_torch`` / ``mhc_post_torch``, plus
the fused seam op that runs one layer's post together with the next layer's
pre as a single kernel. The gated variants (``get_mhc_gated_ops``) also run
the gates, the Sinkhorn and the sublayer's input RMSNorm in that kernel, on
weights prepared once at load (``prepare_mhc_weights``).
"""

import functools
from typing import Any, NamedTuple

import jax
import torch
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas

from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_group_is_tp_group,
)
from vllm_torchtpu.distributed.row_chunked_all_reduce import all_reduce_rows_then
from vllm_torchtpu.kernels.deepseek_v4.mhc import (
    fused_post_pre_kernel,
    post_kernel,
    pre_kernel,
)
from vllm_torchtpu.kernels.deepseek_v4.mhc import utils as mhc_utils
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_pallas_op_mesh,
)

# Every mHC tensor is token-major, so its leading axis is the attention-DP
# token axis. As in the other DeepSeek-V4 ops, the mesh carries no such axis
# today, so it resolves to None.
ATTN_DATA_AXIS = None

_mhc_op_cache: dict[str, Any] = {}


def _name_float(value: float) -> str:
    """A float rendered so it is safe inside a torch op name."""
    return f"{value:.6g}".replace(".", "p").replace("-", "m").replace("+", "")


def _gate_suffix(
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> str:
    """The gate constants are baked into the traced op, so they name it."""
    return (
        f"_r{_name_float(rms_eps)}_p{_name_float(hc_pre_eps)}"
        f"_s{_name_float(hc_sinkhorn_eps)}"
        f"_a{_name_float(hc_post_mult_value)}_i{sinkhorn_repeat}"
    )


# Module-level so `pallas.jax_op` can trace and register them as torch ops.
def _mhc_pre_jax(
    residual: jax.Array,
    fn: jax.Array,
    hc_scale: jax.Array,
    hc_base: jax.Array,
    *,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Mix GEMM + stream collapse in Pallas, gates/Sinkhorn in XLA."""
    return pre_kernel.mhc_pre(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )


def _mhc_post_jax(
    x: jax.Array,
    residual: jax.Array,
    post_layer_mix: jax.Array,
    comb_res_mix: jax.Array,
) -> jax.Array:
    """Recombine the sublayer output into the mHC residual streams."""
    return post_kernel.mhc_post(x, residual, post_layer_mix, comb_res_mix)


def _mhc_fused_post_pre_jax(
    x: jax.Array,
    residual: jax.Array,
    post_layer_mix: jax.Array,
    comb_res_mix: jax.Array,
    fn: jax.Array,
    hc_scale: jax.Array,
    hc_base: jax.Array,
    *,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """One layer's post and the next layer's pre as a single kernel."""
    return fused_post_pre_kernel.mhc_fused_post_pre(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )


def _mhc_pre_gated_jax(
    residual: jax.Array,
    fn_stack: jax.Array,
    gate_table: jax.Array,
    norm_weight: jax.Array,
    *,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The whole pre, its output RMS-normalized, as one kernel."""
    return pre_kernel.mhc_pre_gated(
        residual,
        fn_stack,
        gate_table,
        norm_weight,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_eps,
    )


def _mhc_start_gated_jax(
    hidden_states: jax.Array,
    fn_stack: jax.Array,
    gate_table: jax.Array,
    norm_weight: jax.Array,
    *,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The chain start: the streams, hc_mult copies of `hidden_states` laid
    out flat as the kernels read them (``pre_kernel.repeat_streams_2d``),
    and their gated pre."""
    tokens, hidden_size = hidden_states.shape
    hc_mult = fn_stack.shape[1] // hidden_size
    residual = pre_kernel.repeat_streams_2d(hidden_states, hc_mult).reshape(
        tokens, hc_mult, hidden_size
    )
    post, comb, layer = pre_kernel.mhc_pre_gated(
        residual,
        fn_stack,
        gate_table,
        norm_weight,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_eps,
    )
    return residual, post, comb, layer


def _mhc_fused_gated_jax(
    x: jax.Array,
    residual: jax.Array,
    post_layer_mix: jax.Array,
    comb_res_mix: jax.Array,
    fn_stack: jax.Array,
    gate_table: jax.Array,
    norm_weight: jax.Array,
    *,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
    operands_in_hbm: bool = False,
    streams_in_hbm: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The whole seam (post, pre, gates, RMSNorm) as one kernel."""
    return fused_post_pre_kernel.mhc_fused_post_pre_gated(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn_stack,
        gate_table,
        norm_weight,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_eps,
        operands_in_hbm=operands_in_hbm,
        streams_in_hbm=streams_in_hbm,
    )


def _fake_pre_outputs(
    residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(post_mix, comb_mix, layer_input) placeholders for Dynamo tracing."""
    outer_shape = residual.shape[:-2]
    hc_mult, hidden_size = residual.shape[-2:]
    return (
        torch.empty(
            (*outer_shape, hc_mult, 1), dtype=torch.float32, device=residual.device
        ),
        torch.empty(
            (*outer_shape, hc_mult, hc_mult),
            dtype=torch.float32,
            device=residual.device,
        ),
        torch.empty(
            (*outer_shape, hidden_size), dtype=residual.dtype, device=residual.device
        ),
    )


def _fake_mhc_pre(residual, fn, hc_scale, hc_base, *args, **kwargs):
    """Abstract implementation for PyTorch Dynamo graph tracing."""
    return _fake_pre_outputs(residual)


def _fake_mhc_post(x, residual, post_layer_mix, comb_res_mix, *args, **kwargs):
    """Abstract implementation for PyTorch Dynamo graph tracing."""
    return torch.empty_like(residual)


def _fake_mhc_fused_post_pre(
    x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, *args, **kwargs
):
    """Abstract implementation for PyTorch Dynamo graph tracing."""
    return (torch.empty_like(residual), *_fake_pre_outputs(residual))


def _fake_mhc_pre_gated(residual, *args, **kwargs):
    """Abstract implementation for PyTorch Dynamo graph tracing."""
    return _fake_pre_outputs(residual)


def _fake_mhc_start_gated(hidden_states, fn_stack, *args, **kwargs):
    """Abstract implementation for PyTorch Dynamo graph tracing."""
    tokens, hidden_size = hidden_states.shape
    residual = hidden_states.new_empty(
        (tokens, fn_stack.shape[1] // hidden_size, hidden_size)
    )
    return (residual, *_fake_pre_outputs(residual)[:2], torch.empty_like(hidden_states))


def _fake_mhc_fused_gated(x, residual, *args, **kwargs):
    """Abstract implementation for PyTorch Dynamo graph tracing."""
    return (torch.empty_like(residual), *_fake_pre_outputs(residual))


def _mhc_pre_op(
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
):
    op_name = "pallas::deepseek_v4_mhc_pre_v1" + _gate_suffix(
        rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat
    )
    op = _mhc_op_cache.get(op_name)
    if op is None:
        op = pallas.jax_op(
            op_name,
            functools.partial(
                _mhc_pre_jax,
                rms_eps=rms_eps,
                hc_pre_eps=hc_pre_eps,
                hc_sinkhorn_eps=hc_sinkhorn_eps,
                hc_post_mult_value=hc_post_mult_value,
                sinkhorn_repeat=sinkhorn_repeat,
            ),
            mesh=get_pallas_op_mesh(),
            input_partition_specs=(
                P(ATTN_DATA_AXIS, None, None),  # residual
                P(),  # fn
                P(),  # hc_scale
                P(),  # hc_base
            ),
        )
        op.register_fake(_fake_mhc_pre)
        _mhc_op_cache[op_name] = op
    return op


def get_mhc_post_op():
    """The ``post`` op alone, for callers that settle a deferred post.

    ``post`` takes no gate constants, so this needs none. Same
    outside-the-trace requirement as ``get_mhc_ops``.
    """
    op_name = "pallas::deepseek_v4_mhc_post_v1"
    op = _mhc_op_cache.get(op_name)
    if op is None:
        op = pallas.jax_op(
            op_name,
            _mhc_post_jax,
            mesh=get_pallas_op_mesh(),
            input_partition_specs=(
                P(ATTN_DATA_AXIS, None),  # x
                P(ATTN_DATA_AXIS, None, None),  # residual
                P(ATTN_DATA_AXIS, None, None),  # post_layer_mix
                P(ATTN_DATA_AXIS, None, None),  # comb_res_mix
            ),
        )
        op.register_fake(_fake_mhc_post)
        _mhc_op_cache[op_name] = op
    return op


def _mhc_fused_post_pre_op(
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
):
    op_name = "pallas::deepseek_v4_mhc_fused_post_pre_v1" + _gate_suffix(
        rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat
    )
    op = _mhc_op_cache.get(op_name)
    if op is None:
        op = pallas.jax_op(
            op_name,
            functools.partial(
                _mhc_fused_post_pre_jax,
                rms_eps=rms_eps,
                hc_pre_eps=hc_pre_eps,
                hc_sinkhorn_eps=hc_sinkhorn_eps,
                hc_post_mult_value=hc_post_mult_value,
                sinkhorn_repeat=sinkhorn_repeat,
            ),
            mesh=get_pallas_op_mesh(),
            input_partition_specs=(
                P(ATTN_DATA_AXIS, None),  # x
                P(ATTN_DATA_AXIS, None, None),  # residual
                P(ATTN_DATA_AXIS, None, None),  # post_layer_mix
                P(ATTN_DATA_AXIS, None, None),  # comb_res_mix
                P(),  # fn
                P(),  # hc_scale
                P(),  # hc_base
            ),
        )
        op.register_fake(_fake_mhc_fused_post_pre)
        _mhc_op_cache[op_name] = op
    return op


class MHCOps(NamedTuple):
    """The three registered mHC ops for one set of gate constants.

    ``pre`` and ``post`` match vLLM's ``mhc_pre_torch`` / ``mhc_post_torch``
    contracts; ``fused`` is the seam op, equivalent to ``post`` followed by
    ``pre`` on its output but sharing one pass over the residual streams.

    ``pre(residual, fn, hc_scale, hc_base)``
        residual (..., hc_mult, hidden_size) bf16 in; post_mix
        (..., hc_mult, 1) f32, comb_mix (..., hc_mult, hc_mult) f32,
        layer_input (..., hidden_size) bf16 out.
    ``post(x, residual, post_layer_mix, comb_res_mix)``
        (..., hc_mult, hidden_size) bf16 out.
    ``fused(x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base)``
        residual_cur -- the ``post`` output -- then ``pre``'s three outputs
        computed from it.
    """

    pre: Any
    fused: Any
    post: Any


def get_mhc_ops(
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> MHCOps:
    """Build (or fetch) every mHC op for these gate constants.

    Must be called outside the compiled region: the builders construct jax
    ``PartitionSpec``s, which Dynamo cannot trace, so a cold cache inside a
    compiled forward is a hard error rather than a graph break. Callers hold
    the returned ops and invoke them directly, keeping the op lookup out of
    the traced graph entirely.
    """
    return MHCOps(
        pre=_mhc_pre_op(
            rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat
        ),
        fused=_mhc_fused_post_pre_op(
            rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat
        ),
        post=get_mhc_post_op(),
    )


class MHCPreparedWeights(NamedTuple):
    """One mHC site's weights in the gated kernels' layout (``prepare_mhc_weights``)."""

    fn_stack: torch.Tensor  # (3 * hc_mult3, hc_mult * hidden_size) bf16
    gate_table: torch.Tensor  # utils.GATE_TABLE_SHAPE f32


def prepare_mhc_weights(
    fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor
) -> MHCPreparedWeights:
    """``utils.stack_fn3(fn)`` and ``utils.gate_table(hc_scale, hc_base)``, once.

    Runs on the host CPU, where every f32 -> bf16 cast is a separate
    round-to-nearest-even (no compiler can fold the round trip), and returns
    tensors on ``fn``'s device. ``mhc_test.py`` checks both against the JAX
    definitions bit for bit.
    """
    device = fn.device
    fn_f32 = fn.detach().to("cpu", torch.float32)
    fn_hi = fn_f32.to(torch.bfloat16)
    rem = fn_f32 - fn_hi.to(torch.float32)
    fn_mid = rem.to(torch.bfloat16)
    fn_lo = (rem - fn_mid.to(torch.float32)).to(torch.bfloat16)

    hc_mult3 = fn.shape[0]
    hc_mult = next(m for m in range(1, 64) if m * (m + 2) == hc_mult3)
    group = torch.tensor([0] * hc_mult + [1] * hc_mult + [2] * (hc_mult * hc_mult))
    table = torch.zeros(mhc_utils.GATE_TABLE_SHAPE, dtype=torch.float32)
    table[mhc_utils.GATE_TABLE_SCALE_ROW, :hc_mult3] = hc_scale.detach().to(
        "cpu", torch.float32
    )[group]
    table[mhc_utils.GATE_TABLE_BASE_ROW, :hc_mult3] = hc_base.detach().to(
        "cpu", torch.float32
    )
    chunks = (fn_hi, fn_mid, fn_lo)
    fn_stack = torch.cat(
        [c[2 * hc_mult :] for c in chunks] + [c[: 2 * hc_mult] for c in chunks], dim=0
    )
    return MHCPreparedWeights(*(t.contiguous().to(device) for t in (fn_stack, table)))


def _gated_suffix(
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
) -> str:
    return (
        _gate_suffix(
            rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat
        )
        + f"_n{_name_float(norm_eps)}"
    )


_WEIGHT_SPECS = (P(), P(), P())  # fn_stack, gate_table, norm


def _mhc_pre_gated_op(*consts: Any):
    op_name = "pallas::deepseek_v4_mhc_pre_gated_v2" + _gated_suffix(*consts)
    op = _mhc_op_cache.get(op_name)
    if op is None:
        op = pallas.jax_op(
            op_name,
            functools.partial(_mhc_pre_gated_jax, **_gated_kwargs(*consts)),
            mesh=get_pallas_op_mesh(),
            input_partition_specs=(
                P(ATTN_DATA_AXIS, None, None),  # residual
                *_WEIGHT_SPECS,
            ),
        )
        op.register_fake(_fake_mhc_pre_gated)
        _mhc_op_cache[op_name] = op
    return op


def _mhc_start_gated_op(*consts: Any):
    op_name = "pallas::deepseek_v4_mhc_start_gated_v1" + _gated_suffix(*consts)
    op = _mhc_op_cache.get(op_name)
    if op is None:
        op = pallas.jax_op(
            op_name,
            functools.partial(_mhc_start_gated_jax, **_gated_kwargs(*consts)),
            mesh=get_pallas_op_mesh(),
            input_partition_specs=(
                P(ATTN_DATA_AXIS, None),  # hidden_states
                *_WEIGHT_SPECS,
            ),
        )
        op.register_fake(_fake_mhc_start_gated)
        _mhc_op_cache[op_name] = op
    return op


def _mhc_fused_gated_op(
    *consts: Any,
    operands_in_hbm: bool = False,
    streams_in_hbm: bool = False,
):
    op_name = "pallas::deepseek_v4_mhc_fused_gated_v2" + _gated_suffix(*consts)
    if operands_in_hbm:
        op_name += "_hbm"
    if streams_in_hbm:
        op_name += "_shbm"
    op = _mhc_op_cache.get(op_name)
    if op is None:
        op = pallas.jax_op(
            op_name,
            functools.partial(
                _mhc_fused_gated_jax,
                **_gated_kwargs(*consts),
                operands_in_hbm=operands_in_hbm,
                streams_in_hbm=streams_in_hbm,
            ),
            mesh=get_pallas_op_mesh(),
            input_partition_specs=(
                P(ATTN_DATA_AXIS, None),  # x
                P(ATTN_DATA_AXIS, None, None),  # residual
                P(ATTN_DATA_AXIS, None, None),  # post_layer_mix
                P(ATTN_DATA_AXIS, None, None),  # comb_res_mix
                *_WEIGHT_SPECS,
            ),
        )
        op.register_fake(_fake_mhc_fused_gated)
        _mhc_op_cache[op_name] = op
    return op


def _gated_kwargs(
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
) -> dict[str, Any]:
    return dict(
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        norm_eps=norm_eps,
    )


def _ep_mesh_for_tp_collectives() -> Any:
    mesh = build_ep_mesh()  # collective: every rank builds the op or none does
    if mesh is None or not ep_group_is_tp_group():
        raise ValueError(
            "The mHC seam reduces its sublayer's TP-partial output over the EP "
            "mesh, so the EP group must be the TP group."
        )
    return mesh


def _fake_mhc_reduce_post_mean(x, residual, *args, **kwargs):
    """Abstract implementation for PyTorch Dynamo graph tracing."""
    return residual.new_empty(x.shape)


def _mhc_reduce_post_mean_op():
    """``post`` on the TP all-reduce of `x`, then the mean over the streams:
    the chain end (the backbone's output before its final norm). `x` is
    reduced inside the op in row chunks, each chunk's post and mean beside
    the next chunk's reduction (`distributed/row_chunked_all_reduce.py`), as
    in ``_mhc_reduce_fused_gated_op``. Runs over the EP mesh, so the EP group
    must be the TP group."""
    mesh = _ep_mesh_for_tp_collectives()
    op_name = "pallas::deepseek_v4_mhc_reduce_post_mean_v1"
    op = _mhc_op_cache.get(op_name)
    if op is not None:
        return op
    rows = P(EP_AXIS_NAME)

    def per_rank(x, residual, post_layer_mix, comb_res_mix):
        hc_mult, hidden_size = residual.shape[-2:]

        def post_mean_chunk(k, n, xr, res, post, comb, carry):
            streams = post_kernel.mhc_post_2d(
                xr, res.reshape(-1, hc_mult * hidden_size), post, comb
            )
            return (post_kernel.stream_mean_2d(streams, hc_mult),), carry

        (mean,), _ = all_reduce_rows_then(
            x, EP_AXIS_NAME, post_mean_chunk, residual, post_layer_mix, comb_res_mix
        )
        return mean

    # torch_tpu infers static arguments from annotations: every operand is a
    # jax.Array.
    def fn(
        x: jax.Array,
        residual: jax.Array,
        post_layer_mix: jax.Array,
        comb_res_mix: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            per_rank,
            mesh=mesh,
            in_specs=(rows,) * 4,
            out_specs=rows,
            check_vma=False,
        )(x, residual, post_layer_mix, comb_res_mix)

    op = pallas.jax_op(
        op_name,
        fn,
        mesh=mesh,
        input_partition_specs=(rows,) * 4,
        output_partition_specs=rows,
    )
    op.register_fake(_fake_mhc_reduce_post_mean)
    _mhc_op_cache[op_name] = op
    return op


def _mhc_reduce_fused_gated_op(
    *consts: Any, layer_in_chunks: bool = False, parts_first: bool = False
):
    """``fused`` on the TP all-reduce of `x`, reduced inside the op in row
    chunks, each chunk's seam beside the next chunk's reduction
    (`distributed/row_chunked_all_reduce.py`). Runs over the EP mesh, so the
    EP group must be the TP group. Takes no `operands_in_hbm`: it runs only
    on steps of at least two 256-row chunks, never on the decode seams that
    flag is for.

    The chunks write the layer input into one buffer in place; with
    `layer_in_chunks` it is their outputs concatenated instead, so a consumer
    that takes it in the same row chunks (`project_in_row_chunks`) reads each
    chunk as soon as its seam ends, beside the later chunks' reductions.
    `parts_first` is `all_reduce_rows_then`'s."""
    mesh = _ep_mesh_for_tp_collectives()
    op_name = "pallas::deepseek_v4_mhc_reduce_fused_gated_v2" + _gated_suffix(*consts)
    if layer_in_chunks:
        op_name += "_chunks"
    if parts_first:
        op_name += "_parts_first"
    op = _mhc_op_cache.get(op_name)
    if op is not None:
        return op
    seam = functools.partial(
        fused_post_pre_kernel.mhc_fused_post_pre_gated, **_gated_kwargs(*consts)
    )
    rows = P(EP_AXIS_NAME)

    def per_rank(x, residual, post_layer_mix, comb_res_mix, *weights):
        tokens = x.shape[0]

        def seam_chunk(k, n, xr, r, p, c, layer):
            if layer_in_chunks:
                return tuple(seam(xr, r, p, c, *weights)), None
            # Each chunk's layer input goes into one buffer, in place.
            *streams, layer = seam(
                xr,
                r,
                p,
                c,
                *weights,
                layer_out=layer,
                layer_out_tokens=tokens,
                layer_out_offset=k * tokens // n,
            )
            return tuple(streams), layer

        outs, layer = all_reduce_rows_then(
            x,
            EP_AXIS_NAME,
            seam_chunk,
            residual,
            post_layer_mix,
            comb_res_mix,
            parts_first=parts_first,
        )
        if layer_in_chunks:
            return outs
        return (*outs, layer)

    # torch_tpu infers static arguments from annotations: every operand is a
    # jax.Array.
    def fn(
        x: jax.Array,
        residual: jax.Array,
        post_layer_mix: jax.Array,
        comb_res_mix: jax.Array,
        fn_stack: jax.Array,
        gate_table: jax.Array,
        norm_weight: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return jax.shard_map(
            per_rank,
            mesh=mesh,
            in_specs=(rows,) * 4 + _WEIGHT_SPECS,
            out_specs=(rows,) * 4,
            check_vma=False,
        )(
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            fn_stack,
            gate_table,
            norm_weight,
        )

    op = pallas.jax_op(
        op_name,
        fn,
        mesh=mesh,
        input_partition_specs=(rows,) * 4 + _WEIGHT_SPECS,
        output_partition_specs=(rows,) * 4,
    )
    op.register_fake(_fake_mhc_fused_gated)
    _mhc_op_cache[op_name] = op
    return op


class MHCGatedOps(NamedTuple):
    """The gated mHC ops: each site's gates, Sinkhorn and sublayer-input
    RMSNorm run inside its kernel, on ``MHCPreparedWeights``.

    ``pre(residual, fn_stack, gate_table, norm_weight)``
        ``MHCOps.pre``'s outputs, the layer input RMS-normalized by
        ``norm_weight`` (hidden_size,) f32.
    ``start(hidden_states, fn_stack, gate_table, norm_weight)``, with
        ``reduce_fused``: the chain start of a row-chunked step, the streams
        (`hidden_states` in every slot) and ``pre``'s outputs on them; else
        None.
    ``fused(x, residual, post_layer_mix, comb_res_mix, fn_stack, gate_table,
    norm_weight)``
        ``MHCOps.fused``'s outputs, the layer input normalized likewise.
    ``post`` is ``MHCOps.post``.
    ``reduce_fused``, when asked for: ``fused`` with `x` the sublayer's
        TP-partial output, all-reduced inside the op
        (``_mhc_reduce_fused_gated_op``); else None.
    ``reduce_post_mean(x, residual, post_layer_mix, comb_res_mix)``, with
        ``reduce_fused``: the chain end, ``post`` on the all-reduce of a
        TP-partial `x`, then the streams' mean (``_mhc_reduce_post_mean_op``);
        else None.
    """

    pre: Any
    fused: Any
    post: Any
    start: Any = None
    reduce_fused: Any = None
    reduce_post_mean: Any = None


def get_mhc_gated_ops(
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
    reduce_fused: bool = False,
    *,
    operands_in_hbm: bool = False,
    streams_in_hbm: bool = False,
    layer_in_chunks: bool = False,
    reduce_parts_first: bool = False,
) -> MHCGatedOps:
    """Build (or fetch) the gated mHC ops; same outside-the-trace
    requirement as ``get_mhc_ops``, and with `reduce_fused` every rank must
    build them (its mesh comes from a collective). ``operands_in_hbm`` and
    ``streams_in_hbm`` are the fused seam's flags of those names
    (``fused_post_pre_kernel.fused_post_pre_gated``), ``layer_in_chunks``
    and ``reduce_parts_first`` the reduce seam's (``layer_in_chunks`` and
    ``parts_first`` of ``_mhc_reduce_fused_gated_op``)."""
    consts = (
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_eps,
    )
    return MHCGatedOps(
        pre=_mhc_pre_gated_op(*consts),
        fused=_mhc_fused_gated_op(
            *consts,
            operands_in_hbm=operands_in_hbm,
            streams_in_hbm=streams_in_hbm,
        ),
        post=get_mhc_post_op(),
        reduce_fused=(
            _mhc_reduce_fused_gated_op(
                *consts,
                layer_in_chunks=layer_in_chunks,
                parts_first=reduce_parts_first,
            )
            if reduce_fused
            else None
        ),
        reduce_post_mean=_mhc_reduce_post_mean_op() if reduce_fused else None,
        start=_mhc_start_gated_op(*consts) if reduce_fused else None,
    )
